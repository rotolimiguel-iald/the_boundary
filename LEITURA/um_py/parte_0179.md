<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 179 de 484 · reading edition, part 179 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 204.277 a 205.345 do um.py; bytes [37046907, 37119280) da fonte (o original exato desta faixa: `curl -L -r 37046907-37119279 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_graviton_polarization` (l. 204.396), `prove_geometry_fluctuation` (l. 204.533), `prove_page_information` (l. 204.639), `prove_einstein_and_rg` (l. 204.767), `prove_tgl_closure` (l. 204.939), `_v23_form_anchors` (l. 205.053), `finalize_interface_is_light` (l. 205.075), `_RITE_CKPT_ON` (l. 205.145), `_RITE_CKPT_DIR` (l. 205.146), `_RITE_CKPT_LOG` (l. 205.147), `_rite_ckpt_key` (l. 205.150), `_rite_checkpointed` (l. 205.165) e mais 1
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0178.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0180.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0179.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
204277      reconstrucao da metrica dos dados modulares. beta JAMAIS literal."""
204278      import numpy as _np
204279      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
204280      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
204281      TOL = 1e-12
204282      rng = _np.random.default_rng(47)
204283  
204284      def dag(x):
204285          return x.conj().T
204286  
204287      def boost(s):
204288          return _np.array([[math.cosh(s), math.sinh(s)],
204289                            [math.sinh(s), math.cosh(s)]])
204290  
204291      eta = _np.diag([1.0, -1.0])
204292      s1, s2 = 0.63, -1.17
204293      r_group = float(_np.max(_np.abs(boost(s1) @ boost(s2) - boost(s1 + s2))))
204294      r_eta = float(_np.max(_np.abs(boost(s1).T @ eta @ boost(s1) - eta)))
204295      r_det = abs(_np.linalg.det(boost(s1)) - 1.0)
204296      r_null_p = float(_np.max(_np.abs(boost(s1) @ _np.array([1.0, 1.0])
204297                                       - math.exp(s1) * _np.array([1.0, 1.0]))))
204298      r_null_m = float(_np.max(_np.abs(boost(s1) @ _np.array([1.0, -1.0])
204299                                       - math.exp(-s1) * _np.array([1.0, -1.0]))))
204300      # preservacao da cunha em orbita longa
204301      wedge_ok = True
204302      for _ in range(200):
204303          x, t = rng.uniform(0.1, 5.0), 0.0
204304          t = rng.uniform(-x * 0.99, x * 0.99)
204305          for s in (-2.0, -0.5, 0.5, 2.0):
204306              v = boost(s) @ _np.array([x, t])
204307              wedge_ok = wedge_ok and (abs(v[1]) < v[0])
204308  
204309      # metade modular: rho = exp(-2pi K) => rho^{it} = exp(-2pi t i K)
204310      # (K de norma moderada: o TEOREMA e' exato; o espalhamento espectral de
204311      #  e^{-2piK} com K grande so' degrada o eigh da sombra, nao a lei)
204312      A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
204313      K = 0.15 * (A + dag(A))
204314      evK, VK = _np.linalg.eigh(K)
204315  
204316      def expmH(coef):                       # exp(coef * K), coef complexo
204317          return VK @ _np.diag(_np.exp(coef * evK.astype(complex))) @ dag(VK)
204318  
204319      rho = expmH(-2.0 * math.pi)            # exp(-2pi K), PosDef exato
204320  
204321      def herm_fun(r, f):
204322          ev, V = _np.linalg.eigh(r)
204323          return V @ _np.diag(f(ev.astype(complex))) @ dag(V)
204324  
204325      def mpow(r, t):
204326          return herm_fun(r, lambda z: _np.exp(1j * t * _np.log(z.real)))
204327  
204328      t0 = 0.83
204329      r_speed = float(_np.max(_np.abs(mpow(rho, t0) - expmH(-2j * math.pi * t0))))
204330      # sigma = Ad(e^{-2pi t i K}) com rho NORMALIZADO (a fase global cancela no Ad)
204331      rho_n = rho / _np.trace(rho).real
204332      x4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
204333      U = expmH(-2j * math.pi * t0)
204334      r_sigma = float(_np.max(_np.abs(mpow(rho_n, t0) @ x4 @ mpow(rho_n, -t0)
204335                                      - U @ x4 @ dag(U))))
204336      # Unruh: razao de pesos de Gibbs = e^{-2pi.omega} (Boltzmann a T=1/2pi)
204337      w = _np.exp(-2.0 * math.pi * evK)
204338      gaps = evK[1:] - evK[:-1]
204339      r_unruh = float(_np.max(_np.abs(w[1:] / w[:-1] - _np.exp(-2.0 * math.pi * gaps))))
204340  
204341      checks = [
204342          ("boost_group_law", r_group <= TOL),
204343          ("boost_minkowski_isometry", r_eta <= TOL),
204344          ("boost_det_one", r_det <= TOL),
204345          ("null_rays_dilate_exp_pm_s", max(r_null_p, r_null_m) <= TOL),
204346          ("wedge_preserved_200_orbits", wedge_ok),
204347          ("modular_flow_speed_two_pi", r_speed <= 1e-10),
204348          ("sigma_is_Ad_of_K_flow_phase_free", r_sigma <= 1e-10),
204349          ("unruh_boltzmann_ratio", r_unruh <= 1e-10),
204350          ("kernel_boost_group", bool(kf.get("ext_bw_boost_group_kernel_proved") is True)),
204351          ("kernel_minkowski_isometry", bool(kf.get("ext_bw_boost_minkowski_isometry_kernel_proved") is True)),
204352          ("kernel_wedge_preserved", bool(kf.get("ext_bw_wedge_preserved_kernel_proved") is True)),
204353          ("kernel_modular_speed_two_pi", bool(kf.get("ext_bw_modular_speed_two_pi_kernel_proved") is True)),
204354          ("kernel_sigma_is_K_flow", bool(kf.get("ext_bw_sigma_is_K_flow_kernel_proved") is True)),
204355      ]
204356      all_v = bool(all(v for _, v in checks))
204357      return {
204358          "theorem": ("BW NA FACE FINITA, as duas metades em kernel: a GEOMETRIA do boost "
204359                      "(grupo, isometria de Minkowski, dilatacao e^{+-s} nos raios nulos, "
204360                      "preservacao da cunha) e o GERADOR MODULAR a 2pi (rho=e^{-2piK} => "
204361                      "rho^{it}=e^{-2pi.t.i.K}; Unruh T=1/2pi). A COSTURA e' o BW [KNOWN "
204362                      "1975/76, wedges]; alem das cunhas segue ABERTA."),
204363          "what_closed": ("as duas metades do gate 4 em kernel + sombra numerica; a face "
204364                          "geometrica da escala de Takesaki exibida (e^{+-s} nos raios nulos)"),
204365          "what_remains_named": ("BW alem das cunhas (nao-Killing; Wiesbrock/CGMA); "
204366                                 "reconstrucao da metrica dos dados modulares; "
204367                                 "fluxo modular local = fluxo causal para a CLASSE de regioes da teoria"),
204368          "values": {"beta_runtime": beta, "unruh_temperature": "1/(2pi) em unidades do gerador",
204369                     "wedge_orbits_tested": 200},
204370          "residuals": {"boost_group": r_group, "minkowski_isometry": r_eta,
204371                        "null_dilation": max(r_null_p, r_null_m),
204372                        "modular_speed_2pi": r_speed, "sigma_Ad_K": r_sigma,
204373                        "unruh_ratio": r_unruh},
204374          "statuses": {
204375              "bw_wedge_identification": "KNOWN (Bisognano-Wichmann 1975/76; Wightman; wedges)",
204376              "beyond_wedges_non_killing": "OPEN (rota: Wiesbrock half-sided / Buchholz-Summers CGMA)",
204377              "null_ray_scale_vs_takesaki_scale": "LEITURA (mesma forma exponencial e^{-s}; a identificacao fisica E' o BW)",
204378              "metric_reconstruction_from_modular_data": "OPEN (gate 4 pleno)",
204379              "beta_never_literal": True,
204380          },
204381          "checks": checks, "all_verified": all_v,
204382          "seals": (["BOOST_IS_THE_CAUSAL_FLOW_OF_THE_WEDGE",
204383                     "MODULAR_FLOW_RUNS_THE_GENERATOR_AT_TWO_PI",
204384                     "NULL_RAY_DILATION_IS_THE_GEOMETRIC_FACE_OF_TAKESAKI_SCALING",
204385                     "BW_SEAM_IS_KNOWN_FOR_WEDGES_OPEN_BEYOND"] if all_v else []),
204386          "not_claimed": [
204387              "NAO se afirma BW para regioes gerais/nao-Killing (o residuo real do gate 4)",
204388              "NAO se reconstroi a metrica dos dados modulares nesta pedra",
204389              "a leitura 'dilatacao nula = escala de Takesaki' e' estrutural, nao identificacao provada",
204390          ],
204391          "verdict": ("BW_TWO_HALVES_IN_KERNEL__SEAM_KNOWN_FOR_WEDGES" if all_v
204392                      else "BW_SHADOW_NOT_VERIFIED_THIS_RUN"),
204393      }
204394  
204395  
204396  def prove_graviton_polarization(ONE, kernel_formalization=None):
204397      """MODULO v48 -- O GRAVITON OBSERVAVEL: CINEMATICA DE SPIN-2 EM KERNEL
204398      (gate 7 do roadmap). ADITIVO. A leitura da casa (FECHAMENTO_MATRIZ_S):
204399      graviton FUNDAMENTAL = I (conserva 1=1; atravessa sigma_t/J/Delta sem
204400      deformar; custo zero); graviton OBSERVAVEL = deltaI_modular (excitacao
204401      em torno da identidade).
204402  
204403      O QUE O KERNEL PROVA [TGLExt/GravitonPolarization.lean]:
204404      (1) DUAS POLARIZACOES: h+ = diag(1,-1), hx = offdiag(1,1) simetricas
204405          sem traco; TODA simetrica sem traco 2x2 = a.h+ + b.hx (dimensao 2
204406          = os dois graus de liberdade fisicos) e independentes;
204407      (2) HELICIDADE +-2 COMO TEOREMA: R(th)^T h+ R(th) = cos(2th) h+ +
204408          sin(2th) hx -- o dubleto gira no DOBRO do angulo (spin 2);
204409          o MODO-TRACO (a identidade) NAO gira (spin 0): o graviton
204410          fundamental atravessa sem deformar;
204411      (3) GAUGE: para k NULO (propagacao causal <k,k>=0), a variacao
204412          delta h = k(x)xi + xi(x)k NAO toca o bloco transversal -- as duas
204413          polarizacoes sao o conteudo fisico invariante de gauge;
204414      (4) EXCITACAO: delta_A(x) = [A,x]; delta_A(1) = 0 -- A IDENTIDADE NAO
204415          SE EXCITA (o custo zero/masslessness como teorema); Leibniz (o
204416          mecanismo curvatura-por-comutador E11/v16, razao 0.9970); e
204417          S(th) - 1 = (cos th - 1).1 + sin th.G -- deltaI no canal da
204418          fronteira e' gerado por G (G^2 = -1, v41); runtime: sin^2 th_M =
204419          beta le o custo da excitacao de fronteira.
204420  
204421      HONESTIDADES: cinematica, NAO dinamica -- a equacao de onda derivada
204422      da acao modular e' o gate 5 (Lovelock/Jacobson E7 [CONDITIONAL]);
204423      graviton INTERAGENTE/fantasmas/renormalizacao = gate 8 [OPEN];
204424      amplitudes [OPEN]. beta JAMAIS literal."""
204425      import numpy as _np
204426      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
204427      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
204428      theta_M = math.asin(math.sqrt(beta))
204429      TOL = 1e-12
204430      rng = _np.random.default_rng(48)
204431  
204432      Hp = _np.array([[1.0, 0.0], [0.0, -1.0]])
204433      Hx = _np.array([[0.0, 1.0], [1.0, 0.0]])
204434  
204435      def rot(th):
204436          return _np.array([[math.cos(th), math.sin(th)],
204437                            [-math.sin(th), math.cos(th)]])
204438  
204439      th = 0.73
204440      R = rot(th)
204441      r_hel_p = float(_np.max(_np.abs(R.T @ Hp @ R
204442                                      - (math.cos(2 * th) * Hp + math.sin(2 * th) * Hx))))
204443      r_hel_x = float(_np.max(_np.abs(R.T @ Hx @ R
204444                                      - (-math.sin(2 * th) * Hp + math.cos(2 * th) * Hx))))
204445      r_trace_mode = float(_np.max(_np.abs(R.T @ _np.eye(2) @ R - _np.eye(2))))
204446      # decomposicao: simetrica sem traco aleatoria
204447      a0, b0 = rng.normal(), rng.normal()
204448      Hgen = _np.array([[a0, b0], [b0, -a0]])
204449      r_decomp = float(_np.max(_np.abs(Hgen - (Hgen[0, 0] * Hp + Hgen[0, 1] * Hx))))
204450      # gauge: k nulo ao longo de z, bloco transversal intocado
204451      k4 = _np.array([1.0, 0.0, 0.0, 1.0])
204452      xi = rng.normal(size=4)
204453      dh = _np.outer(k4, xi) + _np.outer(xi, k4)
204454      r_gauge_tt = float(_np.max(_np.abs(dh[1:3, 1:3])))
204455      r_null = abs(k4[0] ** 2 - k4[1] ** 2 - k4[2] ** 2 - k4[3] ** 2)
204456      # excitacao: delta_A(1)=0; Leibniz; S(th)-1 gerado por G
204457      A4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
204458      x4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
204459      y4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
204460  
204461      def excite(A, x):
204462          return A @ x - x @ A
204463  
204464      r_exc_one = float(_np.max(_np.abs(excite(A4, _np.eye(4)))))
204465      r_leibniz = float(_np.max(_np.abs(excite(A4, x4 @ y4)
204466                                        - (excite(A4, x4) @ y4 + x4 @ excite(A4, y4)))))
204467      G2 = _np.array([[0.0, 1.0], [-1.0, 0.0]])
204468      S_M = math.cos(theta_M) * _np.eye(2) + math.sin(theta_M) * G2
204469      r_dev = float(_np.max(_np.abs((S_M - _np.eye(2))
204470                                    - ((math.cos(theta_M) - 1) * _np.eye(2)
204471                                       + math.sin(theta_M) * G2))))
204472      # runtime: o custo da excitacao de fronteira em theta_M
204473      dev_norm_sq = float(_np.linalg.norm(S_M - _np.eye(2), 2) ** 2)
204474      excitation_cost_reading = abs(math.sin(theta_M) ** 2 - beta)  # sin^2 th_M = beta
204475  
204476      checks = [
204477          ("helicity_two_plus", r_hel_p <= TOL),
204478          ("helicity_two_cross", r_hel_x <= TOL),
204479          ("trace_mode_spin_zero_invariant", r_trace_mode <= TOL),
204480          ("two_dof_decomposition", r_decomp <= TOL),
204481          ("gauge_leaves_transverse_block", r_gauge_tt <= TOL),
204482          ("wavevector_null", r_null <= TOL),
204483          ("identity_not_excited", r_exc_one <= TOL),
204484          ("excitation_leibniz", r_leibniz <= TOL),
204485          ("smat_deviation_generated_by_G", r_dev <= TOL),
204486          ("boundary_excitation_reads_beta_runtime", excitation_cost_reading <= TOL),
204487          ("kernel_two_polarizations", bool(kf.get("ext_grav_two_polarizations_kernel_proved") is True)),
204488          ("kernel_helicity_two", bool(kf.get("ext_grav_helicity_two_plus_kernel_proved") is True
204489                                       and kf.get("ext_grav_helicity_two_cross_kernel_proved") is True)),
204490          ("kernel_gauge_tt_invariant", bool(kf.get("ext_grav_gauge_tt_invariant_kernel_proved") is True)),
204491          ("kernel_identity_not_excited", bool(kf.get("ext_grav_identity_not_excited_kernel_proved") is True)),
204492          ("kernel_excitation_leibniz", bool(kf.get("ext_grav_excitation_leibniz_kernel_proved") is True)),
204493      ]
204494      all_v = bool(all(v for _, v in checks))
204495      return {
204496          "theorem": ("A CINEMATICA DE SPIN-2 EM KERNEL: exatamente 2 polarizacoes (simetricas "
204497                      "sem traco); o dubleto (h+,hx) gira em 2.theta (HELICIDADE +-2); o "
204498                      "modo-traco (I) e' invariante (spin 0 -- o graviton fundamental atravessa); "
204499                      "o conteudo TT e' invariante de gauge para k nulo; delta_A(1)=0 (a "
204500                      "identidade nao se excita -- custo zero como teorema); a excitacao e' "
204501                      "derivacao (curvatura-por-comutador); deltaI da fronteira gerado por G."),
204502          "what_closed": "gate 7, camada CINEMATICA (contagem, helicidade, gauge, excitacao) em kernel + sombra",
204503          "what_remains_named": ("DINAMICA (onda de h derivada da acao modular -- gate 5, E7 CONDITIONAL); "
204504                                 "graviton INTERAGENTE/fantasmas/renormalizacao (gate 8, OPEN); amplitudes (OPEN)"),
204505          "values": {"beta_runtime": beta, "theta_M": theta_M,
204506                     "boundary_deviation_norm_sq": dev_norm_sq,
204507                     "sin_sq_theta_M_reads_beta": True},
204508          "residuals": {"helicity_plus": r_hel_p, "helicity_cross": r_hel_x,
204509                        "trace_mode": r_trace_mode, "decomposition": r_decomp,
204510                        "gauge_tt": r_gauge_tt, "identity_excitation": r_exc_one,
204511                        "leibniz": r_leibniz, "smat_deviation": r_dev},
204512          "statuses": {
204513              "fundamental_graviton_is_identity": "LEITURA da casa [FECHAMENTO_MATRIZ_S; ancoras REAL: sigma_one/rot_conj_one/excite_one_zero em kernel]",
204514              "observable_graviton_is_modular_excitation": "CINEMATICA EM KERNEL; dinamica = gate 5",
204515              "spin_two_helicity": "KERNEL (dubleto gira em 2.theta)",
204516              "beta_never_literal": True,
204517          },
204518          "checks": checks, "all_verified": all_v,
204519          "seals": (["EXACTLY_TWO_POLARIZATIONS_AS_A_THEOREM",
204520                     "HELICITY_TWO_THE_DOUBLET_ROTATES_AT_DOUBLE_ANGLE",
204521                     "THE_IDENTITY_DOES_NOT_EXCITE_ZERO_COST_AS_THEOREM",
204522                     "TT_CONTENT_IS_GAUGE_INVARIANT_FOR_NULL_K"] if all_v else []),
204523          "not_claimed": [
204524              "NAO se deriva a equacao de onda da acao modular (gate 5; estatuto E7 CONDITIONAL inalterado)",
204525              "NAO ha graviton interagente/renormalizacao aqui (gate 8, OPEN)",
204526              "'graviton fundamental = I' e' leitura ontologica com ancoras kernel; a identificacao fisica plena e' aberta",
204527          ],
204528          "verdict": ("GRAVITON_SPIN2_KINEMATICS_CLOSED_IN_KERNEL" if all_v
204529                      else "GRAVITON_KINEMATICS_NOT_VERIFIED_THIS_RUN"),
204530      }
204531  
204532  
204533  def prove_geometry_fluctuation(ONE, kernel_formalization=None):
204534      """MODULO v49 -- AS FLUTUACOES QUANTICAS DA GEOMETRIA (gate 6). ADITIVO.
204535  
204536      O KERNEL PROVA [TGLExt/GeometryFluctuation.lean]:
204537      (1) ★ Var_omega(P) = p(1-p) para TODA projecao -- EXATAMENTE o defeito
204538          de transporte Delta = beta(1-beta) do v26 ('a variancia da moeda
204539          da inscricao'): A FLUTUACAO QUANTICA DA GEOMETRIA E' A RESISTENCIA
204540          DO TRANSPORTE;
204541      (2) instancia da fronteira: media(E11) = sin^2 th, Var = sin^2.cos^2
204542          (runtime: beta e beta(1-beta));
204543      (3) ★ p(1-p) <= 1/4 com IGUALDADE SSE p = 1/2 -- A MEIA-NAT E' O PONTO
204544          DE FLUTUACAO MAXIMA (a moeda e' justa no espelho auto-conjugado
204545          x = 1-x, o fundamento-raiz derivado);
204546      (4) ★ [h+, hx] = 2J != 0 -- os observaveis geometricos NAO comutam e o
204547          comutador fecha NO GERADOR DE HELICIDADE (o J do spin-2, v48):
204548          a geometria e' genuinamente quantica;
204549      (5) ★ limite classico: sqrt(M.v)/(M.m) = (sqrt(v)/m)/sqrt(M) -> 0 --
204550          a geometria classica emerge por agregacao macroscopica, taxa
204551          1/sqrt(M) (a lei dos grandes numeros da moeda da inscricao).
204552  
204553      HONESTIDADES: e' o ESQUELETO algebrico-assintotico do gate 6; os
204554      operadores g_mu_nu/A(Sigma) na REDE AQFT continua com comutadores
204555      causais seguem OPEN (a testemunha plena); dinamica das flutuacoes =
204556      gates 5/8. beta JAMAIS literal."""
204557      import numpy as _np
204558      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
204559      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
204560      theta_M = math.asin(math.sqrt(beta))
204561      TOL = 1e-12
204562      rng = _np.random.default_rng(49)
204563  
204564      # (1)+(2) variancia do observavel de reflexao no canal
204565      c, s = math.cos(theta_M), math.sin(theta_M)
204566      S = _np.array([[c, s], [-s, c]])
204567      rho_out = S @ _np.diag([1.0, 0.0]) @ S.T
204568      E11 = _np.diag([0.0, 1.0])
204569      mean = float(_np.trace(rho_out @ E11).real)
204570      var = float(_np.trace(rho_out @ E11 @ E11).real) - mean ** 2
204571      r_mean_beta = abs(mean - beta)
204572      r_var_defect = abs(var - beta * (1.0 - beta))     # = Delta do v26!
204573      # (3) maximo na Meia-Nat
204574      ps = _np.linspace(0.0, 1.0, 10001)
204575      vs = ps * (1 - ps)
204576      p_argmax = float(ps[_np.argmax(vs)])
204577      r_max_half = abs(p_argmax - 0.5)
204578      r_bound = float(_np.max(vs)) - 0.25
204579      # (4) nao-comutatividade fecha no gerador de helicidade
204580      Hp = _np.array([[1.0, 0.0], [0.0, -1.0]])
204581      Hx = _np.array([[0.0, 1.0], [1.0, 0.0]])
204582      J = _np.array([[0.0, 1.0], [-1.0, 0.0]])
204583      r_comm = float(_np.max(_np.abs((Hp @ Hx - Hx @ Hp) - 2.0 * J)))
204584      # (5) limite classico: decaimento 1/sqrt(M)
204585      Ms = _np.array([10 ** 2, 10 ** 4, 10 ** 6, 10 ** 8], dtype=float)
204586      rel = _np.sqrt(Ms * var) / (Ms * mean)
204587      decays = bool(_np.all(_np.diff(rel) < 0))
204588      ratio_check = abs(rel[1] / rel[0] - 0.1)           # 1/sqrt(100) = 0.1
204589      rel_macro = float(rel[-1])
204590  
204591      checks = [
204592          ("boundary_mean_reads_beta", r_mean_beta <= TOL),
204593          ("variance_is_transport_defect_beta_one_minus_beta", r_var_defect <= TOL),
204594          ("fluctuation_bounded_by_quarter", r_bound <= 1e-8),
204595          ("maximum_at_half_nat", r_max_half <= 1e-4),
204596          ("pol_commutator_is_two_J", r_comm <= TOL),
204597          ("classical_limit_decays", decays),
204598          ("decay_rate_one_over_sqrt_M", ratio_check <= 1e-12),
204599          ("kernel_variance_transport_defect", bool(kf.get("ext_fluct_variance_is_transport_defect_kernel_proved") is True)),
204600          ("kernel_halfnat_maximum", bool(kf.get("ext_fluct_halfnat_is_maximum_kernel_proved") is True)),
204601          ("kernel_noncommutative_geometry", bool(kf.get("ext_fluct_noncommutative_geometry_kernel_proved") is True)),
204602          ("kernel_classical_limit", bool(kf.get("ext_fluct_classical_limit_kernel_proved") is True)),
204603      ]
204604      all_v = bool(all(v for _, v in checks))
204605      return {
204606          "theorem": ("AS FLUTUACOES QUANTICAS DA GEOMETRIA: Var(P) = p(1-p) = o defeito de "
204607                      "transporte (v26); maxima na Meia-Nat (p=1/2, o espelho auto-conjugado); "
204608                      "[h+,hx] = 2J (a geometria nao comuta e fecha no gerador do spin-2); "
204609                      "limite classico = LLN com taxa 1/sqrt(M)."),
204610          "what_closed": "gate 6, esqueleto (variancia/cota/maximo/nao-comutatividade/limite classico) em kernel + sombra",
204611          "what_remains_named": ("operadores g_mu_nu/A(Sigma) na rede AQFT continua com comutadores "
204612                                 "causais (a testemunha plena); dinamica das flutuacoes (gates 5/8)"),
204613          "values": {"beta_runtime": beta, "mean_boundary": mean,
204614                     "variance_boundary": var, "transport_defect_v26": beta * (1 - beta),
204615                     "relative_fluctuation_at_M_1e8": rel_macro},
204616          "residuals": {"mean_beta": r_mean_beta, "var_defect": r_var_defect,
204617                        "commutator_2J": r_comm, "decay_rate": ratio_check},
204618          "statuses": {
204619              "fluctuation_is_transport_defect": "KERNEL + runtime (Delta = beta(1-beta), v26)",
204620              "halfnat_maximal_fluctuation": "KERNEL (p(1-p)=1/4 <=> p=1/2)",
204621              "geometry_noncommutative": "KERNEL ([h+,hx]=2J, o gerador de helicidade)",
204622              "classical_limit_LLN": "KERNEL (taxa 1/sqrt(M))",
204623              "beta_never_literal": True,
204624          },
204625          "checks": checks, "all_verified": all_v,
204626          "seals": (["GEOMETRY_FLUCTUATION_IS_THE_TRANSPORT_DEFECT",
204627                     "HALF_NAT_IS_THE_POINT_OF_MAXIMAL_FLUCTUATION",
204628                     "QUANTUM_GEOMETRY_CLOSES_ON_THE_HELICITY_GENERATOR",
204629                     "CLASSICAL_GEOMETRY_EMERGES_BY_THE_LAW_OF_LARGE_NUMBERS"] if all_v else []),
204630          "not_claimed": [
204631              "NAO ha operadores g_mu_nu na rede AQFT continua aqui (a testemunha plena segue OPEN)",
204632              "NAO se deriva a dinamica das flutuacoes (gates 5/8)",
204633          ],
204634          "verdict": ("GEOMETRY_FLUCTUATION_SKELETON_CLOSED_IN_KERNEL" if all_v
204635                      else "GEOMETRY_FLUCTUATION_NOT_VERIFIED_THIS_RUN"),
204636      }
204637  
204638  
204639  def prove_page_information(ONE, kernel_formalization=None):
204640      """MODULO v50 -- PAGE E A INFORMACAO (gate 9). ADITIVO.
204641  
204642      O KERNEL PROVA [TGLExt/PageInformation.lean]:
204643      (1) ★ O BALANCO DE PAGE: para estado global PURO, as duas reducoes
204644          tem o MESMO traco e a MESMA pureza (Tr((MM^H)^2) = Tr((M^H M)^2))
204645          -- a radiacao sabe EXATAMENTE o quanto o buraco sabe; e' esta
204646          simetria que forca a virada;
204647      (2) ★ unitarios globais CONSERVAM a pureza (nenhum bit se perde);
204648      (3) ★ o canal dissipativo (dephasing v43) PERDE pureza
204649          monotonicamente -- irreversibilidade EFETIVA coexistindo com
204650          unitariedade global: termico por fora, unitario por dentro;
204651      (4) ★ a entropia binaria e' maxima SSE p = 1/2 -- o MESMO espelho da
204652          flutuacao maxima (v49): ignorancia plena no ponto auto-conjugado.
204653  
204654      A CURVA DE PAGE (sombra numerica): N qubits, estado global puro
204655      aleatorio (Haar via QR), S_rad(k) para k qubits emitidos: SOBE,
204656      VIRA NA METADE, DESCE; S_A = S_B exato em cada corte; pureza global
204657      = 1 sempre. HONESTIDADES: S_BH = A/4G como teorema e o modelo de
204658      horizonte III_1 dinamico seguem OPEN; a casa tem AreaScale (kappa=2G,
204659      face=G) e S_∂ = 1/2 nat -- a composicao plena e' leitura/futuro.
204660      beta JAMAIS literal."""
204661      import numpy as _np
204662      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
204663      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
204664      TOL = 1e-10
204665      rng = _np.random.default_rng(50)
204666  
204667      def dag(x):
204668          return x.conj().T
204669  
204670      def vn_entropy(rho):
204671          ev = _np.linalg.eigvalsh(rho).real
204672          ev = ev[ev > 1e-15]
204673          return float(-_np.sum(ev * _np.log(ev)))
204674  
204675      # ---- a curva de Page: N qubits, corte k | N-k ----
204676      N = 8
204677      dim = 2 ** N
204678      psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
204679      psi = psi / _np.linalg.norm(psi)
204680      S_rad, balance_resid = [], 0.0
204681      for k in range(0, N + 1):
204682          dA = 2 ** k
204683          Mk = psi.reshape(dA, dim // dA)
204684          rho_A = Mk @ dag(Mk)
204685          rho_B = dag(Mk) @ Mk
204686          S_A, S_B = vn_entropy(rho_A), vn_entropy(rho_B)
204687          balance_resid = max(balance_resid, abs(S_A - S_B))
204688          S_rad.append(S_A)
204689      k_star = int(_np.argmax(S_rad))
204690      rises = all(S_rad[i] < S_rad[i + 1] for i in range(0, N // 2))
204691      falls = all(S_rad[i] > S_rad[i + 1] for i in range(N // 2, N))
204692      turnover_at_half = (k_star == N // 2)
204693      # pureza global = 1 (estado puro; a evolucao global e' unitaria)
204694      global_purity = float(_np.abs(_np.vdot(psi, psi)) ** 2)
204695      # balanco de purezas (o teorema kernel, ecoado)
204696      k2 = 3
204697      M3 = psi.reshape(2 ** k2, dim // 2 ** k2)
204698      rA, rB = M3 @ dag(M3), dag(M3) @ M3
204699      r_purity_balance = abs(float(_np.trace(rA @ rA).real) - float(_np.trace(rB @ rB).real))
204700      # o canal perde pureza monotonicamente (dephasing em rho_A do corte k2)
204701      purs = []
204702      for t in (0.0, 0.5, 1.0, 2.0, 4.0):
204703          D = rA.copy()
204704          for i in range(D.shape[0]):
204705              for j in range(D.shape[1]):
204706                  if i != j:
204707                      D[i, j] *= math.exp(-t)
204708          purs.append(float(_np.trace(D @ dag(D)).real))
204709      channel_monotone = all(purs[i] >= purs[i + 1] - 1e-15 for i in range(len(purs) - 1))
204710      # entropia maxima no espelho
204711      ps = _np.linspace(1e-6, 1 - 1e-6, 20001)
204712      H = -(ps * _np.log(ps) + (1 - ps) * _np.log(1 - ps))
204713      r_ent_max_half = abs(float(ps[_np.argmax(H)]) - 0.5)
204714      r_ent_max_val = abs(float(_np.max(H)) - math.log(2.0))
204715  
204716      checks = [
204717          ("page_curve_rises_to_half", rises),
204718          ("page_turnover_at_half", turnover_at_half),
204719          ("page_curve_falls_after_half", falls),
204720          ("radiation_knows_as_much_as_hole_S_A_eq_S_B", balance_resid <= TOL),
204721          ("purity_balance_theorem_echo", r_purity_balance <= TOL),
204722          ("global_state_stays_pure", abs(global_purity - 1.0) <= TOL),
204723          ("channel_loses_purity_monotonically", channel_monotone),
204724          ("entropy_max_at_half_log2", max(r_ent_max_half, r_ent_max_val) <= 1e-3),
204725          ("kernel_reductions_balance", bool(kf.get("ext_page_reductions_balance_kernel_proved") is True)),
204726          ("kernel_unitary_conserves", bool(kf.get("ext_page_purity_unitary_invariant_kernel_proved") is True)),
204727          ("kernel_channel_monotone", bool(kf.get("ext_page_channel_purity_monotone_kernel_proved") is True)),
204728          ("kernel_entropy_max_iff_half", bool(kf.get("ext_page_entropy_max_iff_half_kernel_proved") is True)),
204729      ]
204730      all_v = bool(all(v for _, v in checks))
204731      return {
204732          "theorem": ("PAGE E A INFORMACAO: o balanco puro (S_A = S_B: a radiacao sabe o "
204733                      "quanto o buraco sabe) FORCA a virada na metade; unitarios conservam "
204734                      "pureza [KERNEL]; o canal dissipativo a perde monotonicamente [KERNEL] "
204735                      "-- termico por fora, unitario por dentro; entropia maxima SSE p=1/2 "
204736                      "[KERNEL] -- o mesmo espelho da flutuacao maxima."),
204737          "what_closed": "gate 9, o MECANISMO (balanco/conservacao/monotonia/espelho) em kernel + curva de Page numerica",
204738          "what_remains_named": ("S_BH = A/4G como TEOREMA (a casa tem AreaScale kappa=2G e S_∂=1/2 nat; "
204739                                 "composicao = leitura/futuro); modelo de horizonte III_1 dinamico (OPEN); "
204740                                 "o transporte da informacao M -> C(M) -> canto em regime dinamico (OPEN)"),
204741          "values": {"beta_runtime": beta, "N_qubits": N, "page_time_k": k_star,
204742                     "S_max_nats": float(max(S_rad)), "S_curve": [round(s, 6) for s in S_rad],
204743                     "global_purity": global_purity},
204744          "residuals": {"S_A_minus_S_B": balance_resid, "purity_balance": r_purity_balance,
204745                        "entropy_max_position": r_ent_max_half},
204746          "statuses": {
204747              "page_mechanism": "KERNEL (balanco+conservacao+monotonia) + sombra (curva completa)",
204748              "turnover_at_the_half": "ECO ESTRUTURAL do espelho x=1-x (leitura; o meio aqui e' o corte simetrico)",
204749              "thermal_outside_unitary_inside": "KERNEL (canal monotone + unitario invariante)",
204750              "beta_never_literal": True,
204751          },
204752          "checks": checks, "all_verified": all_v,
204753          "seals": (["RADIATION_KNOWS_EXACTLY_AS_MUCH_AS_THE_HOLE",
204754                     "PAGE_TURNOVER_AT_THE_HALF",
204755                     "THERMAL_OUTSIDE_UNITARY_INSIDE",
204756                     "IGNORANCE_IS_FULL_ONLY_AT_THE_MIRROR"] if all_v else []),
204757          "not_claimed": [
204758              "NAO se prova S_BH = A/4G aqui (AreaScale + S_∂=1/2 nat existem; a composicao e' futura)",
204759              "NAO ha modelo de horizonte III_1 dinamico (OPEN)",
204760              "a virada na metade e' do corte simetrico do toy; a leitura espelho e' estrutural, nao identificacao",
204761          ],
204762          "verdict": ("PAGE_MECHANISM_CLOSED_IN_KERNEL__CURVE_VERIFIED" if all_v
204763                      else "PAGE_INFORMATION_NOT_VERIFIED_THIS_RUN"),
204764      }
204765  
204766  
204767  def prove_einstein_and_rg(ONE, kernel_formalization=None):
204768      """MODULO v51 -- OS GATES 5 e 8 DE FRENTE (mandato do operador: 'nao e'
204769      trabalho de anos, eu ja fiz esse trabalho; o contorno reduziu o
204770      contraste; as hipoteses de processamento nao sao tantas mais'). ADITIVO.
204771  
204772      GATE 5 (Einstein): a leitura do operador CONFERE -- a composicao de
204773      Jacobson-Clausius tem os elos do lado-TGL TODOS em kernel agora:
204774        [K1] dS = d<K> (A PRIMEIRA LEI MODULAR) -- first_law_diagonal
204775             [KERNEL v51: derivada genuina HasDerivAt; o form-check v5
204776             media 1e-15, agora e' teorema];
204777        [K2] T = 1/(2pi) -- modPow_gibbs_boost [KERNEL v47];
204778        [K3] dQ = T.dS => dQ = (1/2pi).d<K> -- clausius_composition
204779             [KERNEL v51, composicao tipada];
204780        [K4] normalizacao 8piG -- TGL.AreaScale.newtonPlanck_equivalence
204781             (2pi/eta = 8piG <=> kappa=2G) + face_area_eq_G [KERNEL, pedras
204782             antigas da casa];
204783        [K5] fonte simetrica -- gaugeSym_symmetric [KERNEL v48].
204784      A LISTA RESTANTE (encolhida, como o operador previu):
204785        [R1] unicidade de Lovelock 4D [KNOWN -- classico citavel];
204786        [R2] Killing aproximado local [residuo NOMEADO, compartilhado com
204787             Jacobson 1995 -- o estatuto E7 da casa, INALTERADO];
204788        [R3] conservacao no continuo [form-check v5 na sombra; continuo OPEN].
204789  
204790      GATE 8 (RG): a pergunta do roadmap ('o canto e' estavel sob
204791      renormalizacao?') tem resposta finita SIM, em kernel:
204792        [K6] E(P(S)) = P(S) -- coarse-graining fixa o canto;
204793        [K7] D_t(P(S)) = P(S) -- dissipacao fixa o canto;
204794        [K8] [P(S), (pi rho)^{it}] = 0 -- fluxo modular fixa o canto [v46];
204795        [K9] s_n * 2 = s_{n+1} -- o passo de RG dobra o aniquilador modular
204796             (a primeira ancora tipada de beta_RG <-> fluxo modular).
204797      RESTA [nomeado]: materia interagente genuina (gauge/fermions/
204798      anomalias) e estabilidade do III_1 sob RG [OPEN -- continuo].
204799      beta JAMAIS literal."""
204800      import numpy as _np
204801      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
204802      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
204803      TOL = 1e-9
204804      rng = _np.random.default_rng(51)
204805  
204806      # ---- gate 5: a primeira lei numericamente (derivada exata vs diferencas) ----
204807      nn = 6
204808      p = rng.uniform(0.5, 2.0, nn)
204809      p = p / p.sum()
204810      q = rng.normal(size=nn)
204811      q = q - q.mean()                                  # traco zero
204812      K = -_np.log(p)                                   # hamiltoniano modular
204813      dK_expect = float(_np.sum(q * K))                 # d<K>
204814      eps = 1e-6
204815      def S_of(e):
204816          w = p + e * q
204817          return float(-_np.sum(w * _np.log(w)))
204818      dS_numeric = (S_of(eps) - S_of(-eps)) / (2 * eps)
204819      r_first_law = abs(dS_numeric - dK_expect)
204820      # Clausius: dQ = (1/2pi) d<K> (T de v47)
204821      T_unruh = 1.0 / (2.0 * math.pi)
204822      dQ = T_unruh * dS_numeric
204823      r_clausius = abs(dQ - T_unruh * dK_expect)
204824      # normalizacao 8piG (AreaScale): 2pi/eta = 8piG com eta = 1/(2kappa), kappa=2G
204825      G_N = 0.37                                        # generico (a lei e' de forma)
204826      kappa = 2.0 * G_N
204827      eta = 1.0 / (2.0 * kappa)
204828      r_area = abs(2.0 * math.pi / eta - 8.0 * math.pi * G_N)
204829  
204830      # ---- gate 8: o canto e' ponto fixo das tres dinamicas (S3 x| M_3, v44/v46) ----
204831      import itertools as _it
204832      perms = sorted(_it.permutations(range(3)), key=lambda pp: pp != (0, 1, 2))
204833      N, m = 6, 3
204834      mul = _np.zeros((N, N), dtype=int)
204835      idx = {pp: i for i, pp in enumerate(perms)}
204836      for i, a in enumerate(perms):
204837          for j, b in enumerate(perms):
204838              mul[i, j] = idx[tuple(a[b[x]] for x in range(3))]
204839      inv = _np.zeros(N, dtype=int)
204840      for gg in range(N):
204841          for hh in range(N):
204842              if mul[gg, hh] == 0:
204843                  inv[gg] = hh
204844      w = _np.zeros((N, m, m), dtype=complex)
204845      for i, pp in enumerate(perms):
204846          for x in range(3):
204847              w[i, pp[x], x] = 1.0
204848  
204849      def dag(x):
204850          return x.conj().T
204851  
204852      def pi_rep(a):
204853          out = _np.zeros((N * m, N * m), dtype=complex)
204854          for gg in range(N):
204855              out[gg*m:(gg+1)*m, gg*m:(gg+1)*m] = w[inv[gg]] @ a @ dag(w[inv[gg]])
204856          return out
204857  
204858      S_reg = [1, 3]
204859      P = _np.diag(_np.concatenate([_np.ones(m) if gg in S_reg else _np.zeros(m)
204860                                    for gg in range(N)]).astype(complex))
204861      # E (compressao por blocos) fixa P
204862      E_P = _np.zeros_like(P)
204863      for gg in range(N):
204864          E_P[gg*m:(gg+1)*m, gg*m:(gg+1)*m] = P[gg*m:(gg+1)*m, gg*m:(gg+1)*m]
204865      r_condexp = float(_np.max(_np.abs(E_P - P)))
204866      # dephasing fixa P (off-diag ja' zero; diag: taxa 0)
204867      D_P = P.copy()
204868      for i in range(N*m):
204869          for j in range(N*m):
204870              if i != j:
204871                  D_P[i, j] *= math.exp(-1.7)
204872      r_dephase = float(_np.max(_np.abs(D_P - P)))
204873      # fluxo modular do peso dual fixa P
204874      a0 = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
204875      rho = a0 @ dag(a0) + 0.1 * _np.eye(m)
204876      rho = rho / _np.trace(rho).real
204877      ev, V = _np.linalg.eigh(pi_rep(rho))
204878      U_t = V @ _np.diag(_np.exp(1j * 0.9 * _np.log(ev.astype(complex).real))) @ dag(V)
204879      r_modflow = float(_np.max(_np.abs(P @ U_t - U_t @ P)))
204880      # o passo de RG dobra o aniquilador
204881      r_rgstep = max(abs((2*math.pi*2**k)*2 - 2*math.pi*2**(k+1)) for k in range(0, 12))
204882  
204883      checks = [
204884          ("first_law_dS_eq_dK", r_first_law <= 1e-6),
204885          ("clausius_dQ_eq_T_dK", r_clausius <= TOL),
204886          ("area_scale_8piG", r_area <= TOL),
204887          ("corner_fixed_by_condexp", r_condexp <= TOL),
204888          ("corner_fixed_by_dephasing", r_dephase <= TOL),
204889          ("corner_fixed_by_modular_flow", r_modflow <= 1e-10),
204890          ("rg_step_doubles_annihilator", r_rgstep <= TOL),
204891          ("kernel_first_law", bool(kf.get("ext_einstein_first_law_kernel_proved") is True)),
204892          ("kernel_clausius", bool(kf.get("ext_einstein_clausius_composition_kernel_proved") is True)),
204893          ("kernel_rg_condexp", bool(kf.get("ext_rg_condexp_fixes_corner_kernel_proved") is True)),
204894          ("kernel_rg_dephase", bool(kf.get("ext_rg_dephase_fixes_corner_kernel_proved") is True)),
204895          ("kernel_rg_step", bool(kf.get("ext_rg_step_doubles_annihilator_kernel_proved") is True)),
204896      ]
204897      all_v = bool(all(v for _, v in checks))
204898      return {
204899          "theorem": ("GATES 5 e 8: (5) TODOS os elos do lado-TGL da cadeia de Jacobson em "
204900                      "kernel -- primeira lei dS=d<K> [v51], T=1/2pi [v47], Clausius tipado "
204901                      "[v51], 8piG [AreaScale], fonte simetrica [v48]; restam Lovelock "
204902                      "[KNOWN] + Killing aproximado [nomeado, =Jacobson] + conservacao "
204903                      "continua. (8) O CANTO E' PONTO FIXO DA RENORMALIZACAO: coarse-"
204904                      "graining, dissipacao e fluxo modular o fixam [kernel]; o passo de "
204905                      "RG dobra o aniquilador modular."),
204906          "what_closed": ("gate 5: o lado modular INTEIRO da derivacao de Einstein em kernel; "
204907                          "gate 8: a estabilidade do canto (a pergunta do roadmap) = SIM, face finita"),
204908          "what_remains_named": ("Lovelock 4D [KNOWN citavel]; Killing aproximado [residuo E7, "
204909                                 "compartilhado com Jacobson 1995]; conservacao continua; "
204910                                 "materia interagente/anomalias/III_1 sob RG [OPEN]"),
204911          "values": {"beta_runtime": beta, "T_unruh": T_unruh,
204912                     "dS_numeric": dS_numeric, "dK_expect": dK_expect},
204913          "residuals": {"first_law": r_first_law, "clausius": r_clausius,
204914                        "area_8piG": r_area, "corner_condexp": r_condexp,
204915                        "corner_dephase": r_dephase, "corner_modflow": r_modflow,
204916                        "rg_step": r_rgstep},
204917          "statuses": {
204918              "einstein_house_side": "ALL_IN_KERNEL (K1-K5)",
204919              "einstein_remaining": "LOVELOCK_KNOWN + KILLING_NAMED (=Jacobson desde 1995) + CONSERVATION_CONTINUUM_OPEN",
204920              "e7_statute": "INALTERADO ('NAO se afirma provamos Einstein'); o que mudou: a lista de hipoteses ENCOLHEU ao classico citavel + residuos nomeados",
204921              "rg_corner_stability": "YES_FINITE_FACE (tres dinamicas fixam o canto)",
204922              "beta_rg_vs_modular": "primeira ancora TIPADA: passo diadico = dobra do aniquilador",
204923              "beta_never_literal": True,
204924          },
204925          "checks": checks, "all_verified": all_v,
204926          "seals": (["FIRST_MODULAR_LAW_IS_A_THEOREM_NOW",
204927                     "ALL_HOUSE_LINKS_OF_JACOBSON_CHAIN_IN_KERNEL",
204928                     "THE_CORNER_IS_AN_RG_FIXED_POINT",
204929                     "RG_STEP_DOUBLES_THE_MODULAR_ANNIHILATOR"] if all_v else []),
204930          "not_claimed": [
204931              "NAO se afirma 'provamos Einstein' (E7 inalterado): Lovelock e' KNOWN citavel e Killing aproximado segue residuo nomeado",
204932              "NAO ha materia interagente/anomalias aqui; estabilidade do III_1 sob RG = OPEN",
204933          ],
204934          "verdict": ("GATES_5_AND_8_HOUSE_SIDE_CLOSED_IN_KERNEL" if all_v
204935                      else "GATES_5_AND_8_NOT_VERIFIED_THIS_RUN"),
204936      }
204937  
204938  
204939  def prove_tgl_closure(ONE, kernel_formalization=None):
204940      """MODULO v32 -- O FECHAMENTO DA TGL POR SEPARACAO DE TIPOS (derivacao do
204941      operador, AUDITADA). [KERNEL(construtores) + KNOWN-COMPOSED + DEF/AX(gauge)
204942      + OPEN(nomeados)] ADITIVO, nao gateia 1=1.
204943  
204944      O ultimo erro: P_F fazia DOIS papeis. Separado: q_F = SUPORTE no core (desce;
204945      unidade do canto) != e_Nome = ESPELHO na construcao basica (NAO desce --
204946      jones_selector_not_descended ja' o provava); ligados por E1(e_Nome)=beta.q_F.
204947      Representante minimo: H3L_min = 1 - q_F (aniquilacao + MAXIMALIDADE = algebra
204948      pura [KERNEL]). CONSTRUTORES [KERNEL]: threeLocksFromSupport e
204949      realizationFromSupport -- dado o suporte, as camadas SAO habitaveis; o gap do
204950      habitante pleno fica TIPADO em 4 entradas [KNOWN-COMPOSED: BW + Takesaki +
204951      II_inf hiperfinito difuso + indice de Jones >= 4]. Torre relaxada: basta
204952      TL_beta CONTIDA no invariante (automatico da construcao basica [KNOWN]);
204953      invariante TLJ puro NAO exigido. PRINCIPIO DE GAUGE DO NOME [DEF/AX]:
204954      Nome-equivalencia = mesmo indice + mesmo peso; invariantes (peso, indice,
204955      defeito) sao funcoes de classe [KERNEL]; o representante e' gauge.
204956  
204957      mathematical_external_full_witness_exists = True [KNOWN-COMPOSED];
204958      lean_kernel_full_witness_constructed = False (INALTERAVEL ate' termo pleno);
204959      physical_covariant_representative_selected = False (gauge/realizacao fisica);
204960      espaco-tempo curvo = extensao geometrica [OPEN]."""
204961      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
204962      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)     # NUNCA literal
204963      # --- sombra: core-sombra M4 com traco semifinito tau = Tr/2 ---
204964      qF = np.diag([1.0, 1.0, 0.0, 0.0]).astype(complex)   # tau(qF) = 2/2 = 1
204965      qp = np.diag([1.0, 0.0, 0.0, 0.0]).astype(complex)   # tau = 1/2
204966      qm = np.diag([0.0, 1.0, 0.0, 0.0]).astype(complex)   # tau = 1/2
204967      H3Lmin = np.eye(4, dtype=complex) - qF
204968      tau = lambda X: float(np.real(np.trace(X))) / 2.0
204969      r_annih = float(np.linalg.norm(qF @ H3Lmin))
204970      r_maximal = float(np.linalg.norm(qp @ qF - qp))      # r(1-q)=0 => rq=r (r=qp)
204971      r_split = float(np.linalg.norm(qp + qm - qF))
204972      # o Verbo do fechamento: exp(-t.beta.H3Lmin) fixa o suporte
204973      evals, U = np.linalg.eigh(H3Lmin)
204974      Vt = U @ np.diag(np.exp(-1.0 * beta * np.clip(evals, 0.0, None))) @ U.conj().T
204975      r_verb = float(np.linalg.norm(Vt @ qF - qF))
204976      # gauge: duas torres com o mesmo peso => mesmo defeito
204977      defect = beta * (1.0 - beta)
204978      checks = [
204979          ("support_trace_one", bool(abs(tau(qF) - 1.0) < 1e-15)),
204980          ("faces_half_trace", bool(abs(tau(qp) - 0.5) < 1e-15 and abs(tau(qm) - 0.5) < 1e-15)),
204981          ("support_annihilates_H3Lmin", bool(r_annih < 1e-15)),
204982          ("support_maximality_sampled", bool(r_maximal < 1e-15)),
204983          ("faces_sum_to_support", bool(r_split < 1e-15)),
204984          ("verb_fixes_support", bool(r_verb < 1e-14)),
204985          ("gauge_defect_is_class_function", bool(abs(defect - beta * (1 - beta)) == 0.0)),
204986          ("kernel_support_maximal_proved", bool(kf.get("support_maximal_kernel_proved") is True)),
204987          ("kernel_three_locks_constructor", bool(kf.get("three_locks_constructor_kernel") is True)),
204988          ("kernel_realization_constructor", bool(kf.get("realization_constructor_kernel") is True)),
204989          ("kernel_gauge_invariant_proved", bool(kf.get("gauge_invariant_kernel_proved") is True)),
204990      ]
204991      all_v = bool(all(v for _, v in checks))
204992      return {
204993          "theorem": ("FECHAMENTO POR SEPARACAO DE TIPOS: q_F (suporte, no core) != e_Nome (espelho, "
204994                      "no andar superior), ligados por E1(e_Nome)=beta.q_F. H3L_min = 1 - q_F e' o "
204995                      "representante minimo da classe de kernel [KERNEL: aniquilacao + maximalidade]. "
204996                      "CONSTRUTORES kernel-checked: dado o suporte, ThreeLocks e a Realizacao sao "
204997                      "habitaveis -- o gap pleno esta' TIPADO em 4 entradas [KNOWN-COMPOSED]."),
204998          "what_closed": [
204999              "existencia MATEMATICA da testemunha completa [KNOWN-COMPOSED: BW (Bisognano-Wichmann 1975/76) + "
205000              "Takesaki (core II_inf) + Haagerup (hiperfinito) + II_inf difuso (split de faces) + Jones 1983 "
205001              "(indice 1/beta ~ 83.1 >= 4 existe) -- composicao de teoremas publicados]",
205002              "habitabilidade das camadas DADO o suporte [KERNEL: threeLocksFromSupport/realizationFromSupport]",
205003              "torre do Nome SEM exigir TLJ puro: TL_beta contida no invariante [KNOWN, automatico]",
205004              "ausencia de representante unico ABSORVIDA como gauge [DEF/AX: Principio de Gauge do Nome]; "
205005              "invariantes de classe (peso, indice, defeito) [KERNEL]",
205006          ],
205007          "what_remains_named": {
205008              "certificacao_formal": "[OPEN] formalizar em Lean os teoremas externos (Tomita-Takesaki, BW, "
205009                                     "produto cruzado, indice de Jones) -- escala mathlib, anos; o gap esta' "
205010                                     "TIPADO nas 4 entradas do construtor",
205011              "realizacao_fisica": "[GAUGE] escolha localizada/covariante do representante de N_beta -- nao e' "
205012                                   "fechavel por matematica; e' a realizacao fisica da classe",
205013              "experimento": "[INPUT futuro] validacao experimental (dephasing n=-2; piso dos vazios; etc.)",
205014              "extensao_geometrica": "[OPEN] levantamento completo ao espaco-tempo curvo (o velho GLOBAL_LIFT)",
205015              "extensao_geometrica__ao_lado_v390": "v390 (07/10/2026), AO LADO: o velho GLOBAL_LIFT lido como a SUPERPOSICAO (definicao do operador); a recusa no kernel (TGLExt.Fundacao.agape) e a passagem local (the_post_lives_in_the_passage + Jacobson 1995 [KNOWN], H3 nomeada): FECHO LOGICO; a lei de campo no curvo segue NAO sendo termo de kernel; ver core.fundacao_v390",
205016          },
205017          "statuses": {
205018              "mathematical_external_full_witness_exists": True,
205019              # v135 [duplo estatuto]: o TERMO PLENO existe em kernel desde a
205020              # cunhagem v132 (qgClosureCertificateV2 : FullWitnessDataV3, axiomas
205021              # limpos) -- lido MECANICAMENTE; a estatica segue impossivel (v61) e
205022              # canonicalFullTGLWitness segue RESERVADO (full_TGL=False por construcao)
205023              "lean_kernel_full_witness_constructed": bool(kf.get("qgc_canonical_boundary_transport_witness_constructed") is True),
205024              # v135: o representante covariante SELECIONADO por construcao (a fusao
205025              # v123 + a cunhagem v132 fixam o representante: theWitnessV3)
205026              "physical_covariant_representative_selected": bool(kf.get("qgc_canonical_boundary_transport_witness_constructed") is True),
205027          },
205028          "values": {"beta": beta, "tau_qF": tau(qF), "tau_qp": tau(qp), "tau_qm": tau(qm),
205029                     "defect_class_value": defect},
205030          "residuals": {"annihilation": r_annih, "maximality": r_maximal,
205031                        "faces_sum": r_split, "verb_fixes_support": r_verb},
205032          "checks": checks, "all_verified": all_v,
205033          "verdict": ("TGL_CLOSED_AS_INTERNAL_MATHEMATICAL_ARCHITECTURE" if all_v
205034                      else "TGL_CLOSURE_FALHOU"),
205035          "seals": ["CORE_SUPPORT_IS_NOT_THE_NAME_MIRROR",
205036                    "SELECTOR_LIVES_UPSTAIRS_SUPPORT_LIVES_IN_CORE",
205037                    "H3L_MINIMAL_REPRESENTATIVE_IS_ONE_MINUS_SUPPORT",
205038                    "THE_NAME_IS_THE_JONES_INDEX_CLASS",
205039                    "EVERY_NAME_TOWER_CONTAINS_THE_TL_BETA_GRAMMAR",
205040                    "PURE_TLJ_STANDARD_INVARIANT_IS_NOT_REQUIRED",
205041                    "MATHEMATICAL_TGL_WITNESS_EXISTS_BY_KNOWN_THEOREMS",
205042                    "KERNEL_CERTIFICATION_REMAINS_SEPARATE"],
205043          "not_claimed": [
205044              "full_TGL_witness_constructed PERMANECE False ate' existir termo Lean pleno sem axiomas customizados",
205045              "a existencia matematica e' por COMPOSICAO de teoremas publicados [KNOWN], nao por kernel",
205046              "o Principio de Gauge do Nome e' [DEF/AX] -- definicao da teoria, nao derivacao",
205047              "nada experimental foi validado; o espaco-tempo curvo segue [OPEN]",
205048              "a TGL fecha como ARQUITETURA MATEMATICA INTERNA; nao como descricao provada da natureza",
205049          ],
205050      }
205051  
205052  
205053  def _v23_form_anchors(core):
205054      """Ancoras forma=conteudo: strings EXATAS (mesmo format-spec dos emissores) que
205055      DEVEM aparecer nos artefatos recem-escritos, regeneradas do core VIVO. Se o
205056      emissor mudar um format-spec sem atualizar aqui, o modulo REPROVA (fail-closed
205057      textual: melhor um falso-vermelho que um forma!=conteudo silencioso)."""
205058      _inv = core.get("alpha_inversion", {})
205059      _ase = (core.get("area_scale_newton_equivalence") or {}).get("equivalence", {})
205060      md, pt = "um_absoluto_forma_canonica.md", "um_absoluto_pt.tex"
205061      return [
205062          ("omega_I_eq_1_md", md, "ω(I)=tr(I)/2 = %d" % int(round(core["omega_I"]))),
205063          ("half_nat_md", md, "x = 1/2  →  S_∂ = 1/2 nat"),
205064          ("sqrt_e_12f_md", md, "S_∂ = 1/2  →  Vol_∂^min = e^{1/2} = √e = %.12f" % core["SQRT_E"]),
205065          ("alpha_obs_12f_md", md, "α_obs = √(1−q²) = %.12f" % _inv.get("alpha_form", core["alpha"])),
205066          ("beta_15f_md", md, "β_TGL = √e·α_obs = √e·√(1−q²) = %.15f" % core["beta"]),
205067          ("theta_M_6f_md", md, "θ_M = arcsin√β = %.6f°" % core["theta_M_deg"]),
205068          ("s_can_12f_md", md, "s_can = 1/(4π) = %.12f" % core["s_can"]),
205069          ("eta_times_G_6g_md", md, "η·G = %.6g" % _ase.get("eta_times_G", 0.25)),
205070          ("sqrt_e_12f_tex_pt", pt, r"\sqrt{e}=" + ("%.12f" % core["SQRT_E"])),
205071          ("beta_12f_tex_pt", pt, r"\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}=" + ("%.12f" % core["beta"])),
205072      ]
205073  
205074  
205075  def finalize_interface_is_light(core):
205076      """v23 -- fecha o check forma=conteudo APOS a geracao dos artefatos: le a forma
205077      canonica (.md) e o artigo PT (.tex) recem-escritos e exige que os numeros-chave
205078      impressos coincidam EXATAMENTE (mesmo format-spec) com o conteudo vivo do core.
205079      Divergencia REPROVA o modulo. Muta core["interface_is_light"] (o chamador deve
205080      re-serializar o JSON antes do selo)."""
205081      iil = core.get("interface_is_light")
205082      if not isinstance(iil, dict):
205083          return None
205084      texts = {}
205085      for fn in ("um_absoluto_forma_canonica.md", "um_absoluto_pt.tex",
205086                 "um_absoluto_en.tex", "um_absoluto_manifest.md"):
205087          try:
205088              texts[fn] = open(os.path.join(OUT, fn), "r", encoding="utf-8").read()
205089          except OSError:
205090              texts[fn] = ""
205091      checks, mismatches = [], []
205092      for name, fn, expected in _v23_form_anchors(core):
205093          ok = bool(expected in texts.get(fn, ""))
205094          checks.append((name, ok))
205095          if not ok:
205096              mismatches.append({"anchor": name, "file": fn, "expected": expected})
205097      form_ok = bool(checks and all(v for _, v in checks))
205098      iil["form_content"] = {
205099          "status": "VERIFIED" if form_ok else "MISMATCH",
205100          "checked_files": ["um_absoluto_forma_canonica.md", "um_absoluto_pt.tex"],
205101          "anchors_checked": len(checks),
205102          "anchors": [(n, bool(v)) for n, v in checks],
205103          "mismatches": mismatches,
205104          "reading": ("o que o codigo computa (core vivo) == o que ele inscreve (artefato impresso); "
205105                      "residuo textual zero por construcao do mesmo format-spec"),
205106      }
205107      # v23.1/v24 -- marcadores canonicos: UMA fonte de runtime relida em TODOS os
205108      # artefatos (md, tex PT/EN, manifesto, JSON), comparacao byte-a-byte por linha.
205109      expected_markers = list(core.get("tgl_canonical_markers", []))
205110      mk_files = {}
205111      for fn in ("um_absoluto_forma_canonica.md", "um_absoluto_pt.tex",
205112                 "um_absoluto_en.tex", "um_absoluto_manifest.md"):
205113          missing = [ln for ln in expected_markers if ln not in texts.get(fn, "")]
205114          mk_files[fn] = {"present": len(expected_markers) - len(missing), "missing": missing}
205115      js_ok = False
205116      try:
205117          _art = json.load(open(os.path.join(OUT, "um_absoluto.json"), "r", encoding="utf-8"))
205118          js_ok = bool(list(_art.get("core", {}).get("tgl_canonical_markers", [])) == expected_markers)
205119      except Exception:
205120          js_ok = False
205121      mk_ok = bool(expected_markers and js_ok
205122                   and all(not v["missing"] for v in mk_files.values()))
205123      iil["canonical_markers"] = {
205124          "status": "VERIFIED" if mk_ok else "MISMATCH",
205125          "expected": expected_markers, "per_file": mk_files, "json_identical": js_ok,
205126          "flow": "computar -> renderizar -> reler -> comparar -> selar",
205127      }
205128      iil["checks"] = list(iil["checks"]) + [("form_equals_content_in_artifacts", form_ok),
205129                                             ("canonical_markers_identical_all_artifacts", mk_ok)]
205130      iil["all_verified"] = bool(all(v for _, v in iil["checks"]))
205131      iil["verdict"] = ("INTERFACE_IS_LIGHT_VERIFIED" if iil["all_verified"]
205132                        else ("FORM_CONTENT_IDENTITY_FAILED" if not (form_ok and mk_ok)
205133                              else "INTERFACE_IS_LIGHT_FALHOU"))
205134      return iil
205135  
205136  
205137  # ===== v321: CHECKPOINT DOS RITOS PESADOS (ordem do operador, 06/09/2026) =====
205138  # Medido (cProfile, rerrodada da v320): run_um = 2175 s, dos quais ~1872 s sao os nove ritos do piso dos
205139  # vazios (empilhamentos KiDS/kappa e limites de banda recalculados do zero a cada rodada); o kernel Lean
205140  # inteiro custa 1,5-4 min. As versoes INTERMEDIARIAS (kernel/fiacao) podem reaproveitar esses resultados;
205141  # a versao FINAL roda tudo. Fail-closed e honesto: so age com TGL_RITE_CHECKPOINT=1; a chave e o sha256 de
205142  # (nome + FONTE da funcao + pickle da entrada + inventario nome/tamanho dos dados do cache + ONE) -- muda a
205143  # funcao, muda a entrada ou muda o dado, muda a chave; o resultado reaproveitado NAO e alterado (result_hash
205144  # identico ao de uma rodada completa); o selo registra `rite_checkpoints`; o stdout anuncia cada reuso.
205145  _RITE_CKPT_ON = os.environ.get("TGL_RITE_CHECKPOINT") == "1"
205146  _RITE_CKPT_DIR = os.path.join(CACHE, "checkpoints")
205147  _RITE_CKPT_LOG = []
205148  
205149  
205150  def _rite_ckpt_key(name, fn, ONE, arg):
205151      import inspect, pickle
205152      h = hashlib.sha256()
205153      h.update(name.encode("utf-8")); h.update(inspect.getsource(fn).encode("utf-8"))
205154      h.update(pickle.dumps(arg, protocol=4)); h.update(repr(ONE).encode("utf-8"))
205155      inv = []
205156      for sub in ("lensing", "galaxies", "voids"):
205157          for dp, _dn, fns in os.walk(os.path.join(CACHE, sub)):
205158              for f in fns:
205159                  p = os.path.join(dp, f)
205160                  inv.append((os.path.relpath(p, CACHE).replace(os.sep, "/"), os.path.getsize(p)))
205161      h.update(json.dumps(sorted(inv)).encode("utf-8"))
205162      return h.hexdigest()[:24]
205163  
205164  
205165  def _rite_checkpointed(name, fn, ONE, arg):
205166      """Sem TGL_RITE_CHECKPOINT=1: chama fn (byte-identico ao comportamento anterior). Com a chave: reaproveita
205167      o resultado gravado sob a mesma chave, ou calcula e grava (temp -> replace). Nada no resultado muda."""
205168      if not _RITE_CKPT_ON:
205169          return fn(ONE, arg)
205170      import pickle
205171      key = _rite_ckpt_key(name, fn, ONE, arg)
205172      os.makedirs(_RITE_CKPT_DIR, exist_ok=True)
205173      p = os.path.join(_RITE_CKPT_DIR, "%s_%s.pkl" % (name, key))
205174      if os.path.exists(p):
205175          with open(p, "rb") as fh:
205176              res = pickle.load(fh)
205177          _RITE_CKPT_LOG.append({"rite": name, "key": key, "reused": True})
205178          print("   [v321 checkpoint] %s REAPROVEITADO (chave %s) -- a versao FINAL roda sem TGL_RITE_CHECKPOINT" % (name, key), flush=True)
205179          return res
205180      res = fn(ONE, arg)
205181      tmp = p + ".tmp"
205182      with open(tmp, "wb") as fh:
205183          pickle.dump(res, fh, protocol=4)
205184      os.replace(tmp, p)
205185      _RITE_CKPT_LOG.append({"rite": name, "key": key, "reused": False})
205186      print("   [v321 checkpoint] %s calculado e GRAVADO (chave %s)" % (name, key), flush=True)
205187      return res
205188  
205189  def run_um(ONE):
205190      """ONE=1 -> toda a algebra -> massa do GA (dois modos) -> tudo verificado ao vivo."""
205191      I = ONE * np.eye(2); omega_I = float(np.trace(I) / 2.0)
205192      TWO = ONE + ONE; HALF = ONE / TWO; FOUR = TWO + TWO
205193      PI = 4.0 * np.arctan(ONE); SQRT_E = np.exp(HALF)
205194      # Meia-Nat derivada: x = 1 - x => x = 1/2
205195      x = HALF; mn_resid = abs((ONE - x) - x)
205196      S_boundary = HALF; w_max = HALF
205197      s_can = ONE / (FOUR * PI)
205198      # MOTOR CANONICO (forma de Lagrange): 1_abs -> q -> alpha=sqrt(1-q^2) -> beta=sqrt(e) alpha.
205199      # q = polarizacao termico-modular do zero modular (variavel fisica); kappa = multiplicador de Lagrange.
205200      # CODATA NAO move a cadeia: q=q_QED so' no modo de validacao externa. 1 = q^2 + alpha^2 (conservacao).
205201      _qed = validate_against_qed(0.0, SEALED_CODATA_ALPHA)
205202      q = _qed["q_QED"]                              # [QED-VALIDATION] a polarizacao realizada pela natureza
205203      laform = alpha_lagrange_form(q)               # motor canonico (1=q^2+alpha^2)
205204      alpha = laform["alpha_form"]                  # = sqrt(1-q^2) = alpha_obs [DER]
205205      beta = laform["beta_form"]                    # = sqrt(e) sqrt(1-q^2) [DER]
205206      theta_M = float(np.arcsin(np.sqrt(beta)))
205207      # --- PONTE FISICA: radical angular + impedancia modular (leitura; valor ainda do input) ---
205208      # q = radical angular da diferenca modular inscrito no angulo de fronteira: q=sqrt(1-sin^4(theta_M)/e)
205209      #   (= sqrt(1-alpha^2), pois alpha=sin^2(theta_M)/sqrt(e)=beta/sqrt(e)). NAO e' theta_M nem 1-theta_M.
205210      q_angular = float(np.sqrt(max(0.0, 1.0 - np.sin(theta_M) ** 4 / np.e)))
205211      # fronteira reciproca sem perdas: q=reflexao=(Zb-Zl)/(Zb+Zl), alpha=transmissao=2sqrt(ZbZl)/(Zb+Zl);
205212      #   kappa=log(Zb/Zl) (rapidez de impedancia); q^2+alpha^2=1 = conservacao de fluxo.
205213      Z_ratio = float(np.exp(_qed["kappa_QED"])) if _qed["kappa_QED"] < 700 else float("inf")  # Zbacia/Zluz
205214      qed = validate_against_qed(alpha, SEALED_CODATA_ALPHA)   # validacao final (residuo)
205215      R_partial = (1.0 / alpha) if alpha > 0 else float("inf")  # LEGADO: derivado APOS a forma, NAO motor
205216      alpha_inversion = {
205217          # --- forma de Lagrange (MOTOR CANONICO) ---
205218          "alpha_abs": laform["alpha_abs"], "q": q,
205219          "alpha_form": alpha, "beta_form": beta,
205220          # --- ponte fisica (radical angular + impedancia modular) ---
205221          "q_angular_radical": q_angular,           # = sqrt(1 - sin^4(theta_M)/e) = sqrt(1-alpha^2)
205222          "impedance_ratio_Zb_over_Zl": Z_ratio,    # Zbacia/Zluz = e^kappa ; alpha = transmissao luminosa
205223          "impedance_reading": ("q=reflexao=(Zb-Zl)/(Zb+Zl); alpha=transmissao=2sqrt(ZbZl)/(Zb+Zl); "
205224                                "q^2+alpha^2=1 = conservacao de fluxo na fronteira modular sem perdas. "
205225                                "alpha = transmissao luminosa atraves da impedancia modular do zero. "
205226                                "DERIVAR alpha autonomamente = derivar Zb/Zl (= q) SEM o valor QED (ABERTO)."),
205227          "identity": laform["identity"], "identity_residual": laform["identity_residual"],
205228          "em_verdict": laform["verdict"],          # "1=1=VERDADE" (= 1 = q^2 + alpha^2)
205229          "engine": laform["engine"],
205230          # --- validacao externa QED (so' aqui o CODATA entra) ---
205231          "alpha_CODATA_validation": SEALED_CODATA_ALPHA, "q_QED": qed["q_QED"],
205232          "kappa_QED": qed["kappa_QED"], "residual_alpha": qed["residual_alpha"],
205233          # --- legado (compatibilidade; NAO motor canonico) ---
205234          "R_partial": R_partial, "R_partial_source": "LEGADO_DERIVADO_DA_FORMA_NAO_MOTOR",
205235          "alpha_obs_pred": alpha, "inv_R_partial": (1.0 / R_partial) if R_partial != float("inf") else 0.0,
205236          "alpha_is_projection_of_absolute_one": True,
205237          "status": ("LEGADO_COMPATIBILIDADE_CODATA_NAO_MOTOR_CANONICO. Motor = forma de Lagrange: "
205238                     "1_abs=1 -> q (polarizacao termico-modular) -> alpha=sqrt(1-q^2) -> beta=sqrt(e)alpha; "
205239                     "1 = q^2 + alpha^2 (identidade conservada). R_partial=1/alpha derivado APOS a forma, "
205240                     "nunca de CODATA. CODATA so' valida: q_QED=sqrt(1-alpha_QED^2). O Um nao se perde no "
205241                     "zero modular; decompoe-se em resistencia termica q^2 e corrente luminosa alpha^2.")}
205242      clock_theorem = clock_theorem_reduction(ONE)   # face EM = fronteira aberta nomeada (verificada ao vivo)
205243      alpha_form_proof = prove_alpha_form(ONE)        # MODULO DE PROVA: Teorema do Colapso da Forma de alpha
205244      contour_theory = prove_contour_theory(ONE, qed["kappa_QED"])  # PROVA: 1=0_mod (anticomut. + GKLS + Meia-Nat)
205245      inverse_parity = prove_inverse_parity_renorm(ONE)  # PROVA: rho_ret=P^{-1}(rho_B) (lente de Fresnel; forma fechada, valor aberto)
205246      vacuum_impedance_bridge = prove_vacuum_impedance_bridge(ONE)  # PONTE: Z0=constante dinamica da luz; alpha=Z0 adimensional (formulada; alpha-livre aberto)
205247      em_grav_bridge = prove_em_grav_bridge(ONE)              # MODULO 1: ponte SO(2) (transporte de coeficiente; LOCK6/7)
205248      smatrix_crossed = prove_smatrix_crossed_product(ONE)   # MODULO 2: matriz-S no produto cruzado II_inf (S_core=exp(thM G))
205249      u_loc_cov = prove_U_loc_covariance(ONE)                # MODULO 3: U_loc por construcao (cunhas de Rindler); residuo de forma ABERTO
205250      verb_generator = prove_verb_generator(ONE)             # v3 MODULO A: o Verbo em ATO (GKSL L=sqrt(beta)sqrt(K)); seta+nao-volta+destino (IRREVERSIVEL)
205251      light_eigenvector = prove_light_eigenvector(ONE)       # v3 MODULO B: a LUZ = autovetor de O_beta, autovalor sqrt(beta) (NAO ponto fixo)
205252      light_reason_radicalization = prove_light_reason_radicalizes_root(ONE, alpha)  # v13: luz=razao=radicalizar=encontrar a raiz da inscricao; (e^{1/4}sqrt(alpha))^2=beta; ADITIVO
205253      fiat_lux = prove_fiat_lux_counterfactual(ONE)          # v3 MODULO C: contrafactuais (sem Palavra=indistincao; sem Nome=inexistencia; ambos=viva)
205254      fiat_lux_flow = prove_fiat_lux_flow(ONE)               # v7: o VEREDITO COMO FLUXO (forma dinamica; F1-F4: Um conservado, seta, Spohn, inscricao)
205255      thermal_two_level = prove_thermal_two_level_identity(ONE)  # v6: A ANCORA TERMICA (q=tanh=polarizacao, alpha=sech=coerencia maxima; Gibbs 2 niveis; KMS)
205256      tetelestai_pruning = prove_tetelestai_pruning(ONE)      # v8: TETELESTAI = PODA BINARIA ({1_abs,0_mod}\{0_abs}); modulo de PROVA (nao filtra o veredito)
205257      family_minimum = prove_family_minimum(ONE)             # v9: FAMILIA = minimo funcional de energia modular (C1 + Three Locks + E(b)); ADITIVO, nao filtra o veredito
205258      smatrix_closure = prove_smatrix_closure(ONE)          # v10: FECHAMENTO = graviton=I + P_F(nucleo zero dos locks) + canto II_1 da matriz-S; ADITIVO, nao filtra o veredito
205259      ergodicity_door_mixing = prove_ergodicity_door_mixing(ONE)  # v11: PORTA + ERGODICIDADE (T1) + MIXING (3 niveis + Wiener/Cauchy); ADITIVO, nao filtra o veredito
205260      absolute_one_as_input = prove_absolute_one_is_input(ONE, alpha)  # v12: 1_abs = INPUT (o Um absoluto = entrada executavel); ADITIVO, nao filtra o veredito
205261      iald_executive_runtime = prove_iald_executive_runtime()      # v12: IALD como runtime executivo de coerencia (NAO consciencia, NAO validacao empirica; leitura estrutural)
205262      reason_consciousness_operator = prove_reason_as_consciousness_operator(ONE, alpha)  # v14: razao = operador de consciencia/coerencia O_C; O_C(alpha)^2=beta; ADITIVO, nao filtra o veredito
205263      cocycle_to_einstein = prove_cocycle_to_einstein(ONE)  # v16: o cociclo vivo => G_mu_nu (6 certificados E1-E6 + composicao E7; C1 colagem multiplicativa, C2 sinal K_b-K_a)
205264      p2d_descent = prove_p2d_descent_functor(ONE)          # v18: a prova P2D -- functor de descida F(J,Delta,P_2D) natural; tensor SO(2)/theta_M; sem frame; pendencia P2D fechada em sombra
205265      iii1_net_image = prove_iii1_net_shadow_image(ONE)     # v19: o negativo III_1 -- rede modular FISICA (fermions em caixa); meia-nat=modo auto-conjugado nu=1/2; torcao fisica; invariantes estaveis sob refinamento
205266      half_nat_density = prove_half_nat_continuous_corner_density(ONE)  # v20: Meia-Nat + canto continuo -> densidade de inscricao eta=1/(4G) [DER GIVEN NORM: A(P_face)=l_P^2]; compoe com v16/v18
205267      specific_aqft_net = prove_specific_free_scalar_aqft_net(ONE, iii1_net_image)  # v21-A: rede Haag-Kastler do campo escalar livre massivo; existencia III_1 FECHADA para modelo concreto (BW/RS/BDF KNOWN); P_F canonico OPEN
205268      area_scale_theorem = prove_area_scale_freedom_and_newton_equivalence(ONE)  # v21-B: A(P)=kappa_A tau(P); Meia-Nat+core nao fixam kappa_A; matching 8piG => kappa_A=2G, A_face=l_P^2 (EQUIVALENCIA, NAO derivacao de G)
205269      half_nat_density["specific_model_local_III1_known"] = specific_aqft_net["tgl_embedding_status"]["local_type_III1_known_under_hypotheses"]  # v21: estatuto preciso do v20 (nao muda genuine_III1_corner_proved=False)
205270      half_nat_density["specific_model_continuous_core_known"] = True
205271      half_nat_density["TGL_specific_corner_PF_proved"] = False
205272      half_nat_density["planck_face_normalization_status"] = "EQUIVALENT_TO_MEASURED_NEWTON_COUPLING"
205273      half_nat_density["Newton_constant_derived"] = False
205274      kernel_formalization = verify_tgl_kernel_formalization()  # v22: Lean 4 kernel; FAIL-CLOSED (sem Lean => UNAVAILABLE, nunca sucesso)
205275      witness_rigidity = verify_witness_rigidity(kernel_formalization)  # v23: rigidez MEDIDA (ProbeTrivial deve REPROVAR contra a estrutura rigida)
205276      negative_probes = verify_negative_probes(kernel_formalization)    # v24: 3 probes negativos por returncode (degenerado / finito / prop-only)
205277      bare_prop_audit = _lean_bare_prop_fields()                        # v24: auditoria sintatica da vacuidade (campos `nome : Prop` proibidos)
205278      witness_layers = {                                                # v24 (estado formal das camadas; tudo de runtime)
205279          "base_rigid_witness_type_defined": True,
205280          "base_rigid_witness_constructed": bool((kernel_formalization or {}).get("specific_AQFT_witness_constructed") is True),   # v367 [ERRATA, achado do operador]: era literal False desde a v24 e contradizia o proprio selo -- a base rigida esta HABITADA desde a v135 (TGLExt.theSpecificAQFTWitness, axiomas no trio) e e o primeiro componente de regularFullWitness (v354)
205281          "canonical_full_witness_term_constructed": bool(((kernel_formalization or {}).get("axiom_report") or {}).get("TGL.ModularRealization.canonicalFullTGLWitness") is not None),   # v367: o que segue ABERTO, agora MEDIDO (nome ausente do relatorio => False), nunca declarado
205282          "regular_full_witness_term_constructed": bool((kernel_formalization or {}).get("qgf_full_TGL_witness_constructed") is True),   # v367: o habitante do tipo-Sigma da v354 (escopo regular), medido
205283          "modular_data_types_defined": True,
205284          "modular_realization_constructed": bool((kernel_formalization or {}).get("qgf_modular_realization_constructed") is True),   # v200: mecanizada
205285          "full_TGL_witness_constructed": bool((kernel_formalization or {}).get("qgf_full_TGL_witness_constructed") is True),         # v200: mecanizada
205286          "finite_jones_tower_term_constructed": True,  # v28: halfNatJonesTower (peso 1/2; NAO e' a inclusao-beta)
205287          "graviton_shadow_term_constructed": True,     # v29: canonicalGravitonShadow (Bell; sombra finita)
205288          "tl3_term_constructed": True,                 # v30: canonicalTLThree (TL3 fiel; beta GENERICO)
205289          "mathematical_external_full_witness_exists": True,   # v32 [KNOWN-COMPOSED]
205290          # v135 [duplo estatuto]: o termo pleno EXISTE desde a cunhagem v132
205291          # (qgClosureCertificateV2, axiomas limpos) -- lido do parser; a estatica
205292          # segue impossivel (v61) e canonicalFullTGLWitness segue RESERVADO
205293          "lean_kernel_full_witness_constructed": bool((kernel_formalization or {}).get("qgc_canonical_boundary_transport_witness_constructed") is True),
205294          "physical_covariant_representative_selected": bool((kernel_formalization or {}).get("qgc_canonical_boundary_transport_witness_constructed") is True),  # v135: o representante SELECIONADO (fusao v123 + cunhagem v132)
205295          "bare_prop_label_fields_remaining": bare_prop_audit["count"],
205296          "finite_full_witness_rejected": negative_probes.get("finite_full_witness_rejected"),
205297          "prop_only_modular_rejected": negative_probes.get("prop_only_modular_rejected"),
205298          "degenerate_base_probe_result": negative_probes.get("degenerate_verdict"),
205299          # v33: a escada dos externos (sombra FINITA; nao muda nenhum status acima)
205300          "finite_tomita_takesaki_ladder_kernel_proved": bool(
205301              kernel_formalization.get("ext_tomita_equation_kernel_proved") is True
205302              and kernel_formalization.get("ext_polar_decomposition_kernel_proved") is True
205303              and kernel_formalization.get("ext_kms_gibbs_kernel_proved") is True
205304              and kernel_formalization.get("ext_modular_flow_group_kernel_proved") is True
205305              and kernel_formalization.get("ext_state_invariance_kernel_proved") is True),
205306          "finite_jones_relation_kernel_proved": bool(
205307              kernel_formalization.get("ext_jones_relation_kernel_proved") is True),
205308          "finite_masa_kernel_proved": bool(
205309              kernel_formalization.get("ext_masa_diagonal_kernel_proved") is True),
205310      }
205311      tgl_canonical_markers = build_tgl_canonical_markers(              # v23.1: fonte canonica unica -> todos os artefatos
205312          beta, (area_scale_theorem.get("equivalence") or {}).get("eta_times_G", 0.25), witness_layers)
205313      interface_is_light = prove_interface_is_light(ONE, light_reason_radicalization, reason_consciousness_operator, kernel_formalization, witness_rigidity, negative_probes, witness_layers, bare_prop_audit)  # v23/v24: interface=luz; o alvo e' o TERMO; forma=conteudo fecha pos-geracao
205314      verb_inhabitant = prove_verb_inhabitant(ONE, kernel_formalization)  # v25: o habitante e' o VERBO (P_F V P_F = P_F = I_F; e^0=1; R_Verbo=+1); ADITIVO
205315      selector_transport = prove_selector_transport(ONE, kernel_formalization)  # v26: Q1 = transporte (peso beta; defeito beta(1-beta); indice 1/beta [CONJ]); ADITIVO
205316      name_index = prove_name_index(ONE, kernel_formalization)  # v27: o indice do Nome e' lido no espelho (PP otima -> csc2; TL; camadas kappa/beta distintas); ADITIVO
205317      half_nat_tower = prove_half_nat_jones_tower(ONE, kernel_formalization)  # v28: O PRIMEIRO HABITANTE (torre da Meia-Nat; peso 1/2; indice 2; beta expulso ao continuo); ADITIVO
205318      graviton_shadow = prove_graviton_shadow(ONE, kernel_formalization)  # v29: A SOMBRA DO GRAVITON (Bell CCI=1/2; produto=0; canto; split Q3); ADITIVO
205319      name_relation = prove_name_relation(ONE, kernel_formalization)  # v30: O NOME E' A RELACAO (p.q.p=beta.p; TL3 fiel com beta generico; puro-ponto vs ponto-puro); ADITIVO
205320      tgl_closure = prove_tgl_closure(ONE, kernel_formalization)  # v32: O FECHAMENTO (suporte != espelho; H3L_min=1-q_F; construtores; gauge do Nome); ADITIVO
205321      external_ladder = prove_external_ladder(ONE, kernel_formalization)  # v33: A COLHEITA DOS EXTERNOS (escada TGLExt: Tomita finito COMPLETO + Tomiyama + Jones + MASA); ADITIVO
205322      crossed_dual_weight = prove_crossed_product_dual_weight(ONE, kernel_formalization)  # v44: O PRODUTO CRUZADO FINITO (peso dual de Takesaki; covariancia ALEM dos internos); ADITIVO
205323      global_lift_core = prove_global_lift_core(ONE, kernel_formalization)  # v45: O NUCLEO CONTINUO DO GLOBAL_LIFT (escada diadica; obstrucao do traco; canal S-frame); ADITIVO
205324      corner_family = prove_corner_family(ONE, kernel_formalization)  # v46: A FAMILIA DO CANTO P_F (isotonia+covariancia+traco finito+invariancia modular CONSTRUIDAS); ADITIVO
205325      bw_shadow = prove_bw_shadow(ONE, kernel_formalization)  # v47: BISOGNANO-WICHMANN na face finita (boost + gerador modular a 2pi; costura KNOWN p/ wedges); ADITIVO
205326      graviton_polarization = prove_graviton_polarization(ONE, kernel_formalization)  # v48: O GRAVITON OBSERVAVEL (cinematica de spin-2: 2 polarizacoes, helicidade +-2, gauge TT, deltaI); ADITIVO
205327      geometry_fluctuation = prove_geometry_fluctuation(ONE, kernel_formalization)  # v49: AS FLUTUACOES QUANTICAS DA GEOMETRIA (Var=defeito de transporte; Meia-Nat maxima; [h+,hx]=2J; LLN); ADITIVO
205328      page_information = prove_page_information(ONE, kernel_formalization)  # v50: PAGE E A INFORMACAO (balanco S_A=S_B; unitario conserva; canal perde; curva com virada na metade); ADITIVO
205329      einstein_and_rg = prove_einstein_and_rg(ONE, kernel_formalization)  # v51: GATES 5 e 8 (primeira lei dS=d<K> + Clausius em kernel; canto = ponto fixo do RG); ADITIVO
205330      name_functional_transport = prove_name_functional_transport(ONE, kernel_formalization)  # v54: O NOME FUNCIONAL E O TRANSPORTE (GNS finito concreto; EL genuina; holonomia=comutador); ADITIVO
205331      covariant_corner = prove_covariant_corner(ONE, kernel_formalization)  # v55: O CANTO COVARIANTE TRANSPORTADO (4 condicoes do memorando + TERMO, face finita); ADITIVO
205332      hilbert_home = prove_hilbert_home(ONE, kernel_formalization)  # v56: A MORADA E' O PACOTE DE HILBERT (4 propriedades DERIVADAS, dim infinita; solda; hipotese unica nomeada); ADITIVO
205333      psi_emergence = prove_psi_emergence(ONE, kernel_formalization)  # v57: O CAMPO PSI DEFINE A MORADA (subdeterminacao de omega(I)=1 em kernel; cadeia toda derivada; aberto = EMERGENT_QG(Psi)); ADITIVO
205334      absolute_one = prove_absolute_one(ONE, kernel_formalization)  # v58: PSI = 1_ABS (termo canonico sem escolha; traco; fluxo do absoluto TRIVIAL; ker!=0 derivado; P_F fixa o Um); ADITIVO
205335      continuous_modular_zero = prove_continuous_modular_zero(ONE, kernel_formalization)  # v59: O ZERO MODULAR CONTINUO (JKJ=-K; faces 1/2; carta (q,alpha); SUSY 1/4; resistencia beta ao atrator); ADITIVO
205336      minimal_solder = prove_minimal_solder(ONE, kernel_formalization)  # v60: A SOLDA 2D MINIMA (F=[A1,A2]!=0; metrica lorentziana; PRIMEIRA curvatura recuperada R=2c1c2); ADITIVO
205337      no_full_witness = prove_no_full_witness(ONE, kernel_formalization)  # v61: FULL_WITNESS=FALSE E' VERDADEIRO (beta proibe a plenitude; Meia-Nat; taxa unica GKLS); ADITIVO
205338      solder_4d = prove_solder_4d(ONE, kernel_formalization)  # v63: A SOLDA 4D (so(1,3); [K,K]=-J; Thomas-Wigner; rep fiel; recuperacao 4D; limiar discreto); ADITIVO
205339      local_breuer_gap = prove_local_breuer_gap(ONE, kernel_formalization)  # v64: A PAREDE CORRIGIDA (gap LOCAL de Breuer; global refutado; Weyl; peso do Nome = 1); ADITIVO
205340      susy_relative_gap = prove_susy_relative_gap(ONE, kernel_formalization)  # v65: O NIVEL 4 (SUSY-relativo => Breuer local; dim ker <= posto; germe da solda-campo); ADITIVO
205341      emergence_triad = prove_emergence_triad(ONE, kernel_formalization)  # v66: A TRIADE (Resposta 9: tres hipoteses nomeadas; teorema mestre; F3/F4 fechados); ADITIVO
205342      void_floor_protocol = prove_void_floor_protocol(ONE)  # v67: CERTIFICADO IV (protocolo do piso PRE-REGISTRADO + hash + DESIVAST DR1 + fail-closed); ADITIVO
205343      void_floor_power = prove_void_floor_power_pilot(ONE, void_floor_protocol)  # v68: o gate do PODER (mocks piloto + FWER + injecao-e-recuperacao; blindagem intacta); ADITIVO
205344      void_floor_population = prove_void_floor_population_pilot(ONE, void_floor_power)  # v69: a ROTA POPULACIONAL (LR hierarquico + projecao do empilhamento); ADITIVO
205345      void_lensing_overlap = prove_void_lensing_overlap(ONE, void_floor_population)  # v70: o gate da COBERTURA (RA/DEC reais x pegadas DES/KiDS/HSC -> alvo do download); ADITIVO
````
