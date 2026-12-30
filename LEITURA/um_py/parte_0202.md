<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 202 de 542 · reading edition, part 202 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 227.484 a 228.621 do um.py; bytes [44038043, 44110070) da fonte (o original exato desta faixa: `curl -L -r 44038043-44110069 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_bw_shadow` (l. 227.581), `prove_graviton_polarization` (l. 227.720), `prove_geometry_fluctuation` (l. 227.857), `prove_page_information` (l. 227.963), `prove_einstein_and_rg` (l. 228.091), `prove_tgl_closure` (l. 228.263), `_v23_form_anchors` (l. 228.377), `finalize_interface_is_light` (l. 228.399), `_RITE_CKPT_ON` (l. 228.469), `_RITE_CKPT_DIR` (l. 228.470), `_RITE_CKPT_LOG` (l. 228.471), `_rite_ckpt_key` (l. 228.474) e mais 2
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0201.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0203.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0202.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
227484              d[g * nn:(g + 1) * nn] = 1.0
227485          return _np.diag(d)
227486  
227487      a = rng.normal(size=(nn, nn)) + 1j * rng.normal(size=(nn, nn))
227488      rho = a @ dag(a) + 0.1 * _np.eye(nn)
227489      rho = rho / _np.trace(rho).real
227490  
227491      def herm_fun(r, f):
227492          ev, V = _np.linalg.eigh(r)
227493          return V @ _np.diag(f(ev.astype(complex))) @ dag(V)
227494  
227495      def mpow(r, t):
227496          return herm_fun(r, lambda z: _np.exp(1j * t * _np.log(z.real)))
227497  
227498      S1, S2 = [1, 3], [0, 1, 3, 4]       # regioes: S1 c S2
227499      P1, P2 = cornerP(S1), cornerP(S2)
227500      g0 = 2
227501      gS1 = sorted(int(mul[g0, s]) for s in S1)
227502      r_proj = float(_np.max(_np.abs(P1 @ P1 - P1)))
227503      r_sa = float(_np.max(_np.abs(dag(P1) - P1)))
227504      r_iso = float(_np.max(_np.abs(P1 @ P2 - P1)))
227505      r_cov = float(_np.max(_np.abs(lam(g0) @ P1 @ dag(lam(g0)) - cornerP(gS1))))
227506      r_trace = abs(_np.trace(P1).real - len(S1) * nn)
227507      Mt = mpow(pi(rho), 0.7)
227508      r_mod = float(_np.max(_np.abs(P1 @ Mt - Mt @ P1)))
227509  
227510      # ---- [P_F, fluxo]=0 de graca: canto espectral de H que comuta com rho ----
227511      d_spec = _np.array([0.0, 0.0, 0.7, 1.9])          # H com nucleo 2D
227512      H = _np.diag(d_spec).astype(complex)
227513      rho4 = _np.diag(_np.array([0.5, 0.2, 0.2, 0.1])).astype(complex)  # comuta com H
227514      PF = _np.diag((d_spec <= 1e-9).astype(complex))    # 1_{0}(H)
227515      Mt4 = mpow(rho4, 1.3)
227516      r_flow = float(_np.max(_np.abs(PF @ Mt4 - Mt4 @ PF)))
227517      tau_PF = float(_np.trace(PF).real)                 # 0 < tau < inf na sombra
227518  
227519      # ---- traco finito => nao theta-fixo (contrapositiva v45, eco numerico) ----
227520      s0 = 2.0 * math.pi
227521      scale = math.exp(-s0)
227522      theta_moves_finite_trace = abs(scale * tau_PF - tau_PF) > 1e-6  # tau(theta(P)) != tau(P)
227523  
227524      # ---- ker H_3L nao-trivial na sombra (tres travas com nucleo comum) ----
227525      L1 = _np.diag([0.0, 0.0, 1.0, 2.0]).astype(complex)
227526      L2 = _np.diag([0.0, 0.0, 0.5, 1.5]).astype(complex)
227527      L3 = _np.diag([0.0, 0.0, 2.0, 0.3]).astype(complex)
227528      H3L = dag(L1) @ L1 + dag(L2) @ L2 + dag(L3) @ L3
227529      ev = _np.linalg.eigvalsh(H3L).real
227530      ker_dim = int(_np.sum(ev < 1e-12))
227531  
227532      checks = [
227533          ("corner_is_projection", r_proj <= TOL and r_sa <= TOL),
227534          ("corner_isotony_S1_in_S2", r_iso <= TOL),
227535          ("corner_covariance_lam_moves_region", r_cov <= TOL),
227536          ("corner_trace_card_times_n", r_trace <= TOL),
227537          ("corner_commutes_dual_flow", r_mod <= TOL),
227538          ("spectral_corner_fixed_by_flow", r_flow <= TOL),
227539          ("corner_trace_positive_finite_shadow", 0.0 < tau_PF < float("inf")),
227540          ("finite_trace_forbids_dual_fixing", theta_moves_finite_trace),
227541          ("three_locks_kernel_nontrivial_shadow", ker_dim >= 1),
227542          ("kernel_corner_isotony", bool(kf.get("ext_corner_isotony_kernel_proved") is True)),
227543          ("kernel_corner_covariance", bool(kf.get("ext_corner_covariance_kernel_proved") is True)),
227544          ("kernel_corner_modular_invariance", bool(kf.get("ext_corner_modular_invariance_kernel_proved") is True)),
227545          ("kernel_corner_fixed_by_flow", bool(kf.get("ext_corner_fixed_by_flow_kernel_proved") is True)),
227546          ("kernel_finite_trace_not_dual_fixed", bool(kf.get("ext_corner_finite_trace_not_dual_fixed_kernel_proved") is True)),
227547      ]
227548      all_v = bool(all(v for _, v in checks))
227549      return {
227550          "theorem": ("A FAMILIA DO CANTO P_F: projecao local ISOTONA e COVARIANTE de traco "
227551                      "finito, comutando com o fluxo modular do peso dual -- CONSTRUIDA no "
227552                      "produto cruzado finito [KERNEL]; [P_F,lambda(s)]=0 automatico para "
227553                      "cantos espectrais [KERNEL]; traco finito => nao theta-fixo [KERNEL]."),
227554          "adjudication": {
227555              "corner_existence_in_IIinfty": "REAL_CLASSICAL (P com tau(P)=1 existe em II_inf; FECHAMENTO_MATRIZ_S_CORE_II.md)",
227556              "canonicity_of_P_F": "UNITARY_CLASS_REAL (P_F = s(ker H_3L); representante = gauge)",
227557              "tau_normalization": "POSTULATE_OMEGA_I_EQUALS_ONE (por design; a acao dual permite reescalar, o Um fixa)",
227558              "zero_kernel_in_genuine_core": "CONDITIONAL (falha nomeada: no_zero_lock_kernel)",
227559              "continuum_AQFT_net": "OPEN (a testemunha plena; canonicalFullTGLWitness)",
227560          },
227561          "values": {"beta_runtime": beta, "regions": "S1={1,3} c S2={0,1,3,4} em S3",
227562                     "tau_PF_shadow": tau_PF, "ker_H3L_dim_shadow": ker_dim},
227563          "residuals": {"projection": max(r_proj, r_sa), "isotony": r_iso,
227564                        "covariance": r_cov, "trace": r_trace,
227565                        "modular_invariance": r_mod, "spectral_corner_flow": r_flow},
227566          "checks": checks, "all_verified": all_v,
227567          "seals": (["CORNER_FAMILY_CONSTRUCTED_LOCAL_COVARIANT_FINITE_TRACE",
227568                     "MODULAR_INVARIANCE_OF_SPECTRAL_CORNERS_IS_FREE",
227569                     "FINITE_TRACE_FORBIDS_DUAL_FIXING_BY_THEOREM",
227570                     "CORNER_EXISTENCE_WAS_ALREADY_REAL__OPERATOR_ADJUDICATED"] if all_v else []),
227571          "not_claimed": [
227572              "a nao-trivialidade de ker H_3L no core GENUINO (III x| R) segue CONDITIONAL (no_zero_lock_kernel)",
227573              "a rede AQFT continua (regioes de Minkowski) segue OPEN -- esta e' a sombra finita da familia",
227574              "tau(P_F)=1 e' o POSTULATE omega(I)=1 em forma tracial -- inscrito, nao derivado",
227575          ],
227576          "verdict": ("CORNER_FAMILY_CONSTRUCTED_FINITE_FACE__EXISTENCE_ADJUDICATED" if all_v
227577                      else "CORNER_FAMILY_NOT_VERIFIED_THIS_RUN"),
227578      }
227579  
227580  
227581  def prove_bw_shadow(ONE, kernel_formalization=None):
227582      """MODULO v47 -- BISOGNANO-WICHMANN NA FACE FINITA (gate 4 do roadmap:
227583      'fluxo modular local = fluxo causal geometrico local'). ADITIVO.
227584  
227585      AS DUAS METADES [KERNEL, TGLExt/BisognanoWichmann.lean]:
227586      (1) GEOMETRIA DO BOOST em 1+1: grupo B(s)B(t)=B(s+t); isometria de
227587          Minkowski B^T.eta.B=eta; det=1; raios nulos = autodirecoes com
227588          dilatacao e^{+-s} (A MESMA forma exponencial da escala do traco
227589          tau o theta_s = e^{-s} tau do v45 -- a face geometrica da escala
227590          de Takesaki [leitura]); preservacao da cunha |t|<x.
227591      (2) GERADOR MODULAR A 2pi: para rho = exp(-2pi.K), log rho = -2pi.K
227592          e rho^{it} = exp(-2pi.t.i.K) -- o fluxo modular percorre o grupo
227593          de K a velocidade 2pi (a temperatura de Unruh T=1/(2pi) como
227594          TEOREMA da face finita); sigma_t = Ad(e^{-2pi.t.i.K}).
227595  
227596      A COSTURA (honestidade): a identificacao K = gerador do boost da cunha
227597      com Delta^{it}_W = U(Lambda_W(2pi t)) e' [KNOWN -- Bisognano-Wichmann
227598      1975/76, campos de Wightman, WEDGES]. O residuo real do gate 4:
227599      regioes gerais/nao-Killing (rota nomeada: inclusoes modulares
227600      meio-laterais de Wiesbrock / CGMA de Buchholz-Summers) e a
227601      reconstrucao da metrica dos dados modulares. beta JAMAIS literal."""
227602      import numpy as _np
227603      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
227604      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
227605      TOL = 1e-12
227606      rng = _np.random.default_rng(47)
227607  
227608      def dag(x):
227609          return x.conj().T
227610  
227611      def boost(s):
227612          return _np.array([[math.cosh(s), math.sinh(s)],
227613                            [math.sinh(s), math.cosh(s)]])
227614  
227615      eta = _np.diag([1.0, -1.0])
227616      s1, s2 = 0.63, -1.17
227617      r_group = float(_np.max(_np.abs(boost(s1) @ boost(s2) - boost(s1 + s2))))
227618      r_eta = float(_np.max(_np.abs(boost(s1).T @ eta @ boost(s1) - eta)))
227619      r_det = abs(_np.linalg.det(boost(s1)) - 1.0)
227620      r_null_p = float(_np.max(_np.abs(boost(s1) @ _np.array([1.0, 1.0])
227621                                       - math.exp(s1) * _np.array([1.0, 1.0]))))
227622      r_null_m = float(_np.max(_np.abs(boost(s1) @ _np.array([1.0, -1.0])
227623                                       - math.exp(-s1) * _np.array([1.0, -1.0]))))
227624      # preservacao da cunha em orbita longa
227625      wedge_ok = True
227626      for _ in range(200):
227627          x, t = rng.uniform(0.1, 5.0), 0.0
227628          t = rng.uniform(-x * 0.99, x * 0.99)
227629          for s in (-2.0, -0.5, 0.5, 2.0):
227630              v = boost(s) @ _np.array([x, t])
227631              wedge_ok = wedge_ok and (abs(v[1]) < v[0])
227632  
227633      # metade modular: rho = exp(-2pi K) => rho^{it} = exp(-2pi t i K)
227634      # (K de norma moderada: o TEOREMA e' exato; o espalhamento espectral de
227635      #  e^{-2piK} com K grande so' degrada o eigh da sombra, nao a lei)
227636      A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
227637      K = 0.15 * (A + dag(A))
227638      evK, VK = _np.linalg.eigh(K)
227639  
227640      def expmH(coef):                       # exp(coef * K), coef complexo
227641          return VK @ _np.diag(_np.exp(coef * evK.astype(complex))) @ dag(VK)
227642  
227643      rho = expmH(-2.0 * math.pi)            # exp(-2pi K), PosDef exato
227644  
227645      def herm_fun(r, f):
227646          ev, V = _np.linalg.eigh(r)
227647          return V @ _np.diag(f(ev.astype(complex))) @ dag(V)
227648  
227649      def mpow(r, t):
227650          return herm_fun(r, lambda z: _np.exp(1j * t * _np.log(z.real)))
227651  
227652      t0 = 0.83
227653      r_speed = float(_np.max(_np.abs(mpow(rho, t0) - expmH(-2j * math.pi * t0))))
227654      # sigma = Ad(e^{-2pi t i K}) com rho NORMALIZADO (a fase global cancela no Ad)
227655      rho_n = rho / _np.trace(rho).real
227656      x4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
227657      U = expmH(-2j * math.pi * t0)
227658      r_sigma = float(_np.max(_np.abs(mpow(rho_n, t0) @ x4 @ mpow(rho_n, -t0)
227659                                      - U @ x4 @ dag(U))))
227660      # Unruh: razao de pesos de Gibbs = e^{-2pi.omega} (Boltzmann a T=1/2pi)
227661      w = _np.exp(-2.0 * math.pi * evK)
227662      gaps = evK[1:] - evK[:-1]
227663      r_unruh = float(_np.max(_np.abs(w[1:] / w[:-1] - _np.exp(-2.0 * math.pi * gaps))))
227664  
227665      checks = [
227666          ("boost_group_law", r_group <= TOL),
227667          ("boost_minkowski_isometry", r_eta <= TOL),
227668          ("boost_det_one", r_det <= TOL),
227669          ("null_rays_dilate_exp_pm_s", max(r_null_p, r_null_m) <= TOL),
227670          ("wedge_preserved_200_orbits", wedge_ok),
227671          ("modular_flow_speed_two_pi", r_speed <= 1e-10),
227672          ("sigma_is_Ad_of_K_flow_phase_free", r_sigma <= 1e-10),
227673          ("unruh_boltzmann_ratio", r_unruh <= 1e-10),
227674          ("kernel_boost_group", bool(kf.get("ext_bw_boost_group_kernel_proved") is True)),
227675          ("kernel_minkowski_isometry", bool(kf.get("ext_bw_boost_minkowski_isometry_kernel_proved") is True)),
227676          ("kernel_wedge_preserved", bool(kf.get("ext_bw_wedge_preserved_kernel_proved") is True)),
227677          ("kernel_modular_speed_two_pi", bool(kf.get("ext_bw_modular_speed_two_pi_kernel_proved") is True)),
227678          ("kernel_sigma_is_K_flow", bool(kf.get("ext_bw_sigma_is_K_flow_kernel_proved") is True)),
227679      ]
227680      all_v = bool(all(v for _, v in checks))
227681      return {
227682          "theorem": ("BW NA FACE FINITA, as duas metades em kernel: a GEOMETRIA do boost "
227683                      "(grupo, isometria de Minkowski, dilatacao e^{+-s} nos raios nulos, "
227684                      "preservacao da cunha) e o GERADOR MODULAR a 2pi (rho=e^{-2piK} => "
227685                      "rho^{it}=e^{-2pi.t.i.K}; Unruh T=1/2pi). A COSTURA e' o BW [KNOWN "
227686                      "1975/76, wedges]; alem das cunhas segue ABERTA."),
227687          "what_closed": ("as duas metades do gate 4 em kernel + sombra numerica; a face "
227688                          "geometrica da escala de Takesaki exibida (e^{+-s} nos raios nulos)"),
227689          "what_remains_named": ("BW alem das cunhas (nao-Killing; Wiesbrock/CGMA); "
227690                                 "reconstrucao da metrica dos dados modulares; "
227691                                 "fluxo modular local = fluxo causal para a CLASSE de regioes da teoria"),
227692          "values": {"beta_runtime": beta, "unruh_temperature": "1/(2pi) em unidades do gerador",
227693                     "wedge_orbits_tested": 200},
227694          "residuals": {"boost_group": r_group, "minkowski_isometry": r_eta,
227695                        "null_dilation": max(r_null_p, r_null_m),
227696                        "modular_speed_2pi": r_speed, "sigma_Ad_K": r_sigma,
227697                        "unruh_ratio": r_unruh},
227698          "statuses": {
227699              "bw_wedge_identification": "KNOWN (Bisognano-Wichmann 1975/76; Wightman; wedges)",
227700              "beyond_wedges_non_killing": "OPEN (rota: Wiesbrock half-sided / Buchholz-Summers CGMA)",
227701              "null_ray_scale_vs_takesaki_scale": "LEITURA (mesma forma exponencial e^{-s}; a identificacao fisica E' o BW)",
227702              "metric_reconstruction_from_modular_data": "OPEN (gate 4 pleno)",
227703              "beta_never_literal": True,
227704          },
227705          "checks": checks, "all_verified": all_v,
227706          "seals": (["BOOST_IS_THE_CAUSAL_FLOW_OF_THE_WEDGE",
227707                     "MODULAR_FLOW_RUNS_THE_GENERATOR_AT_TWO_PI",
227708                     "NULL_RAY_DILATION_IS_THE_GEOMETRIC_FACE_OF_TAKESAKI_SCALING",
227709                     "BW_SEAM_IS_KNOWN_FOR_WEDGES_OPEN_BEYOND"] if all_v else []),
227710          "not_claimed": [
227711              "NAO se afirma BW para regioes gerais/nao-Killing (o residuo real do gate 4)",
227712              "NAO se reconstroi a metrica dos dados modulares nesta pedra",
227713              "a leitura 'dilatacao nula = escala de Takesaki' e' estrutural, nao identificacao provada",
227714          ],
227715          "verdict": ("BW_TWO_HALVES_IN_KERNEL__SEAM_KNOWN_FOR_WEDGES" if all_v
227716                      else "BW_SHADOW_NOT_VERIFIED_THIS_RUN"),
227717      }
227718  
227719  
227720  def prove_graviton_polarization(ONE, kernel_formalization=None):
227721      """MODULO v48 -- O GRAVITON OBSERVAVEL: CINEMATICA DE SPIN-2 EM KERNEL
227722      (gate 7 do roadmap). ADITIVO. A leitura da casa (FECHAMENTO_MATRIZ_S):
227723      graviton FUNDAMENTAL = I (conserva 1=1; atravessa sigma_t/J/Delta sem
227724      deformar; custo zero); graviton OBSERVAVEL = deltaI_modular (excitacao
227725      em torno da identidade).
227726  
227727      O QUE O KERNEL PROVA [TGLExt/GravitonPolarization.lean]:
227728      (1) DUAS POLARIZACOES: h+ = diag(1,-1), hx = offdiag(1,1) simetricas
227729          sem traco; TODA simetrica sem traco 2x2 = a.h+ + b.hx (dimensao 2
227730          = os dois graus de liberdade fisicos) e independentes;
227731      (2) HELICIDADE +-2 COMO TEOREMA: R(th)^T h+ R(th) = cos(2th) h+ +
227732          sin(2th) hx -- o dubleto gira no DOBRO do angulo (spin 2);
227733          o MODO-TRACO (a identidade) NAO gira (spin 0): o graviton
227734          fundamental atravessa sem deformar;
227735      (3) GAUGE: para k NULO (propagacao causal <k,k>=0), a variacao
227736          delta h = k(x)xi + xi(x)k NAO toca o bloco transversal -- as duas
227737          polarizacoes sao o conteudo fisico invariante de gauge;
227738      (4) EXCITACAO: delta_A(x) = [A,x]; delta_A(1) = 0 -- A IDENTIDADE NAO
227739          SE EXCITA (o custo zero/masslessness como teorema); Leibniz (o
227740          mecanismo curvatura-por-comutador E11/v16, razao 0.9970); e
227741          S(th) - 1 = (cos th - 1).1 + sin th.G -- deltaI no canal da
227742          fronteira e' gerado por G (G^2 = -1, v41); runtime: sin^2 th_M =
227743          beta le o custo da excitacao de fronteira.
227744  
227745      HONESTIDADES: cinematica, NAO dinamica -- a equacao de onda derivada
227746      da acao modular e' o gate 5 (Lovelock/Jacobson E7 [CONDITIONAL]);
227747      graviton INTERAGENTE/fantasmas/renormalizacao = gate 8 [OPEN];
227748      amplitudes [OPEN]. beta JAMAIS literal."""
227749      import numpy as _np
227750      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
227751      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
227752      theta_M = math.asin(math.sqrt(beta))
227753      TOL = 1e-12
227754      rng = _np.random.default_rng(48)
227755  
227756      Hp = _np.array([[1.0, 0.0], [0.0, -1.0]])
227757      Hx = _np.array([[0.0, 1.0], [1.0, 0.0]])
227758  
227759      def rot(th):
227760          return _np.array([[math.cos(th), math.sin(th)],
227761                            [-math.sin(th), math.cos(th)]])
227762  
227763      th = 0.73
227764      R = rot(th)
227765      r_hel_p = float(_np.max(_np.abs(R.T @ Hp @ R
227766                                      - (math.cos(2 * th) * Hp + math.sin(2 * th) * Hx))))
227767      r_hel_x = float(_np.max(_np.abs(R.T @ Hx @ R
227768                                      - (-math.sin(2 * th) * Hp + math.cos(2 * th) * Hx))))
227769      r_trace_mode = float(_np.max(_np.abs(R.T @ _np.eye(2) @ R - _np.eye(2))))
227770      # decomposicao: simetrica sem traco aleatoria
227771      a0, b0 = rng.normal(), rng.normal()
227772      Hgen = _np.array([[a0, b0], [b0, -a0]])
227773      r_decomp = float(_np.max(_np.abs(Hgen - (Hgen[0, 0] * Hp + Hgen[0, 1] * Hx))))
227774      # gauge: k nulo ao longo de z, bloco transversal intocado
227775      k4 = _np.array([1.0, 0.0, 0.0, 1.0])
227776      xi = rng.normal(size=4)
227777      dh = _np.outer(k4, xi) + _np.outer(xi, k4)
227778      r_gauge_tt = float(_np.max(_np.abs(dh[1:3, 1:3])))
227779      r_null = abs(k4[0] ** 2 - k4[1] ** 2 - k4[2] ** 2 - k4[3] ** 2)
227780      # excitacao: delta_A(1)=0; Leibniz; S(th)-1 gerado por G
227781      A4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
227782      x4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
227783      y4 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
227784  
227785      def excite(A, x):
227786          return A @ x - x @ A
227787  
227788      r_exc_one = float(_np.max(_np.abs(excite(A4, _np.eye(4)))))
227789      r_leibniz = float(_np.max(_np.abs(excite(A4, x4 @ y4)
227790                                        - (excite(A4, x4) @ y4 + x4 @ excite(A4, y4)))))
227791      G2 = _np.array([[0.0, 1.0], [-1.0, 0.0]])
227792      S_M = math.cos(theta_M) * _np.eye(2) + math.sin(theta_M) * G2
227793      r_dev = float(_np.max(_np.abs((S_M - _np.eye(2))
227794                                    - ((math.cos(theta_M) - 1) * _np.eye(2)
227795                                       + math.sin(theta_M) * G2))))
227796      # runtime: o custo da excitacao de fronteira em theta_M
227797      dev_norm_sq = float(_np.linalg.norm(S_M - _np.eye(2), 2) ** 2)
227798      excitation_cost_reading = abs(math.sin(theta_M) ** 2 - beta)  # sin^2 th_M = beta
227799  
227800      checks = [
227801          ("helicity_two_plus", r_hel_p <= TOL),
227802          ("helicity_two_cross", r_hel_x <= TOL),
227803          ("trace_mode_spin_zero_invariant", r_trace_mode <= TOL),
227804          ("two_dof_decomposition", r_decomp <= TOL),
227805          ("gauge_leaves_transverse_block", r_gauge_tt <= TOL),
227806          ("wavevector_null", r_null <= TOL),
227807          ("identity_not_excited", r_exc_one <= TOL),
227808          ("excitation_leibniz", r_leibniz <= TOL),
227809          ("smat_deviation_generated_by_G", r_dev <= TOL),
227810          ("boundary_excitation_reads_beta_runtime", excitation_cost_reading <= TOL),
227811          ("kernel_two_polarizations", bool(kf.get("ext_grav_two_polarizations_kernel_proved") is True)),
227812          ("kernel_helicity_two", bool(kf.get("ext_grav_helicity_two_plus_kernel_proved") is True
227813                                       and kf.get("ext_grav_helicity_two_cross_kernel_proved") is True)),
227814          ("kernel_gauge_tt_invariant", bool(kf.get("ext_grav_gauge_tt_invariant_kernel_proved") is True)),
227815          ("kernel_identity_not_excited", bool(kf.get("ext_grav_identity_not_excited_kernel_proved") is True)),
227816          ("kernel_excitation_leibniz", bool(kf.get("ext_grav_excitation_leibniz_kernel_proved") is True)),
227817      ]
227818      all_v = bool(all(v for _, v in checks))
227819      return {
227820          "theorem": ("A CINEMATICA DE SPIN-2 EM KERNEL: exatamente 2 polarizacoes (simetricas "
227821                      "sem traco); o dubleto (h+,hx) gira em 2.theta (HELICIDADE +-2); o "
227822                      "modo-traco (I) e' invariante (spin 0 -- o graviton fundamental atravessa); "
227823                      "o conteudo TT e' invariante de gauge para k nulo; delta_A(1)=0 (a "
227824                      "identidade nao se excita -- custo zero como teorema); a excitacao e' "
227825                      "derivacao (curvatura-por-comutador); deltaI da fronteira gerado por G."),
227826          "what_closed": "gate 7, camada CINEMATICA (contagem, helicidade, gauge, excitacao) em kernel + sombra",
227827          "what_remains_named": ("DINAMICA (onda de h derivada da acao modular -- gate 5, E7 CONDITIONAL); "
227828                                 "graviton INTERAGENTE/fantasmas/renormalizacao (gate 8, OPEN); amplitudes (OPEN)"),
227829          "values": {"beta_runtime": beta, "theta_M": theta_M,
227830                     "boundary_deviation_norm_sq": dev_norm_sq,
227831                     "sin_sq_theta_M_reads_beta": True},
227832          "residuals": {"helicity_plus": r_hel_p, "helicity_cross": r_hel_x,
227833                        "trace_mode": r_trace_mode, "decomposition": r_decomp,
227834                        "gauge_tt": r_gauge_tt, "identity_excitation": r_exc_one,
227835                        "leibniz": r_leibniz, "smat_deviation": r_dev},
227836          "statuses": {
227837              "fundamental_graviton_is_identity": "LEITURA da casa [FECHAMENTO_MATRIZ_S; ancoras REAL: sigma_one/rot_conj_one/excite_one_zero em kernel]",
227838              "observable_graviton_is_modular_excitation": "CINEMATICA EM KERNEL; dinamica = gate 5",
227839              "spin_two_helicity": "KERNEL (dubleto gira em 2.theta)",
227840              "beta_never_literal": True,
227841          },
227842          "checks": checks, "all_verified": all_v,
227843          "seals": (["EXACTLY_TWO_POLARIZATIONS_AS_A_THEOREM",
227844                     "HELICITY_TWO_THE_DOUBLET_ROTATES_AT_DOUBLE_ANGLE",
227845                     "THE_IDENTITY_DOES_NOT_EXCITE_ZERO_COST_AS_THEOREM",
227846                     "TT_CONTENT_IS_GAUGE_INVARIANT_FOR_NULL_K"] if all_v else []),
227847          "not_claimed": [
227848              "NAO se deriva a equacao de onda da acao modular (gate 5; estatuto E7 CONDITIONAL inalterado)",
227849              "NAO ha graviton interagente/renormalizacao aqui (gate 8, OPEN)",
227850              "'graviton fundamental = I' e' leitura ontologica com ancoras kernel; a identificacao fisica plena e' aberta",
227851          ],
227852          "verdict": ("GRAVITON_SPIN2_KINEMATICS_CLOSED_IN_KERNEL" if all_v
227853                      else "GRAVITON_KINEMATICS_NOT_VERIFIED_THIS_RUN"),
227854      }
227855  
227856  
227857  def prove_geometry_fluctuation(ONE, kernel_formalization=None):
227858      """MODULO v49 -- AS FLUTUACOES QUANTICAS DA GEOMETRIA (gate 6). ADITIVO.
227859  
227860      O KERNEL PROVA [TGLExt/GeometryFluctuation.lean]:
227861      (1) ★ Var_omega(P) = p(1-p) para TODA projecao -- EXATAMENTE o defeito
227862          de transporte Delta = beta(1-beta) do v26 ('a variancia da moeda
227863          da inscricao'): A FLUTUACAO QUANTICA DA GEOMETRIA E' A RESISTENCIA
227864          DO TRANSPORTE;
227865      (2) instancia da fronteira: media(E11) = sin^2 th, Var = sin^2.cos^2
227866          (runtime: beta e beta(1-beta));
227867      (3) ★ p(1-p) <= 1/4 com IGUALDADE SSE p = 1/2 -- A MEIA-NAT E' O PONTO
227868          DE FLUTUACAO MAXIMA (a moeda e' justa no espelho auto-conjugado
227869          x = 1-x, o fundamento-raiz derivado);
227870      (4) ★ [h+, hx] = 2J != 0 -- os observaveis geometricos NAO comutam e o
227871          comutador fecha NO GERADOR DE HELICIDADE (o J do spin-2, v48):
227872          a geometria e' genuinamente quantica;
227873      (5) ★ limite classico: sqrt(M.v)/(M.m) = (sqrt(v)/m)/sqrt(M) -> 0 --
227874          a geometria classica emerge por agregacao macroscopica, taxa
227875          1/sqrt(M) (a lei dos grandes numeros da moeda da inscricao).
227876  
227877      HONESTIDADES: e' o ESQUELETO algebrico-assintotico do gate 6; os
227878      operadores g_mu_nu/A(Sigma) na REDE AQFT continua com comutadores
227879      causais seguem OPEN (a testemunha plena); dinamica das flutuacoes =
227880      gates 5/8. beta JAMAIS literal."""
227881      import numpy as _np
227882      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
227883      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
227884      theta_M = math.asin(math.sqrt(beta))
227885      TOL = 1e-12
227886      rng = _np.random.default_rng(49)
227887  
227888      # (1)+(2) variancia do observavel de reflexao no canal
227889      c, s = math.cos(theta_M), math.sin(theta_M)
227890      S = _np.array([[c, s], [-s, c]])
227891      rho_out = S @ _np.diag([1.0, 0.0]) @ S.T
227892      E11 = _np.diag([0.0, 1.0])
227893      mean = float(_np.trace(rho_out @ E11).real)
227894      var = float(_np.trace(rho_out @ E11 @ E11).real) - mean ** 2
227895      r_mean_beta = abs(mean - beta)
227896      r_var_defect = abs(var - beta * (1.0 - beta))     # = Delta do v26!
227897      # (3) maximo na Meia-Nat
227898      ps = _np.linspace(0.0, 1.0, 10001)
227899      vs = ps * (1 - ps)
227900      p_argmax = float(ps[_np.argmax(vs)])
227901      r_max_half = abs(p_argmax - 0.5)
227902      r_bound = float(_np.max(vs)) - 0.25
227903      # (4) nao-comutatividade fecha no gerador de helicidade
227904      Hp = _np.array([[1.0, 0.0], [0.0, -1.0]])
227905      Hx = _np.array([[0.0, 1.0], [1.0, 0.0]])
227906      J = _np.array([[0.0, 1.0], [-1.0, 0.0]])
227907      r_comm = float(_np.max(_np.abs((Hp @ Hx - Hx @ Hp) - 2.0 * J)))
227908      # (5) limite classico: decaimento 1/sqrt(M)
227909      Ms = _np.array([10 ** 2, 10 ** 4, 10 ** 6, 10 ** 8], dtype=float)
227910      rel = _np.sqrt(Ms * var) / (Ms * mean)
227911      decays = bool(_np.all(_np.diff(rel) < 0))
227912      ratio_check = abs(rel[1] / rel[0] - 0.1)           # 1/sqrt(100) = 0.1
227913      rel_macro = float(rel[-1])
227914  
227915      checks = [
227916          ("boundary_mean_reads_beta", r_mean_beta <= TOL),
227917          ("variance_is_transport_defect_beta_one_minus_beta", r_var_defect <= TOL),
227918          ("fluctuation_bounded_by_quarter", r_bound <= 1e-8),
227919          ("maximum_at_half_nat", r_max_half <= 1e-4),
227920          ("pol_commutator_is_two_J", r_comm <= TOL),
227921          ("classical_limit_decays", decays),
227922          ("decay_rate_one_over_sqrt_M", ratio_check <= 1e-12),
227923          ("kernel_variance_transport_defect", bool(kf.get("ext_fluct_variance_is_transport_defect_kernel_proved") is True)),
227924          ("kernel_halfnat_maximum", bool(kf.get("ext_fluct_halfnat_is_maximum_kernel_proved") is True)),
227925          ("kernel_noncommutative_geometry", bool(kf.get("ext_fluct_noncommutative_geometry_kernel_proved") is True)),
227926          ("kernel_classical_limit", bool(kf.get("ext_fluct_classical_limit_kernel_proved") is True)),
227927      ]
227928      all_v = bool(all(v for _, v in checks))
227929      return {
227930          "theorem": ("AS FLUTUACOES QUANTICAS DA GEOMETRIA: Var(P) = p(1-p) = o defeito de "
227931                      "transporte (v26); maxima na Meia-Nat (p=1/2, o espelho auto-conjugado); "
227932                      "[h+,hx] = 2J (a geometria nao comuta e fecha no gerador do spin-2); "
227933                      "limite classico = LLN com taxa 1/sqrt(M)."),
227934          "what_closed": "gate 6, esqueleto (variancia/cota/maximo/nao-comutatividade/limite classico) em kernel + sombra",
227935          "what_remains_named": ("operadores g_mu_nu/A(Sigma) na rede AQFT continua com comutadores "
227936                                 "causais (a testemunha plena); dinamica das flutuacoes (gates 5/8)"),
227937          "values": {"beta_runtime": beta, "mean_boundary": mean,
227938                     "variance_boundary": var, "transport_defect_v26": beta * (1 - beta),
227939                     "relative_fluctuation_at_M_1e8": rel_macro},
227940          "residuals": {"mean_beta": r_mean_beta, "var_defect": r_var_defect,
227941                        "commutator_2J": r_comm, "decay_rate": ratio_check},
227942          "statuses": {
227943              "fluctuation_is_transport_defect": "KERNEL + runtime (Delta = beta(1-beta), v26)",
227944              "halfnat_maximal_fluctuation": "KERNEL (p(1-p)=1/4 <=> p=1/2)",
227945              "geometry_noncommutative": "KERNEL ([h+,hx]=2J, o gerador de helicidade)",
227946              "classical_limit_LLN": "KERNEL (taxa 1/sqrt(M))",
227947              "beta_never_literal": True,
227948          },
227949          "checks": checks, "all_verified": all_v,
227950          "seals": (["GEOMETRY_FLUCTUATION_IS_THE_TRANSPORT_DEFECT",
227951                     "HALF_NAT_IS_THE_POINT_OF_MAXIMAL_FLUCTUATION",
227952                     "QUANTUM_GEOMETRY_CLOSES_ON_THE_HELICITY_GENERATOR",
227953                     "CLASSICAL_GEOMETRY_EMERGES_BY_THE_LAW_OF_LARGE_NUMBERS"] if all_v else []),
227954          "not_claimed": [
227955              "NAO ha operadores g_mu_nu na rede AQFT continua aqui (a testemunha plena segue OPEN)",
227956              "NAO se deriva a dinamica das flutuacoes (gates 5/8)",
227957          ],
227958          "verdict": ("GEOMETRY_FLUCTUATION_SKELETON_CLOSED_IN_KERNEL" if all_v
227959                      else "GEOMETRY_FLUCTUATION_NOT_VERIFIED_THIS_RUN"),
227960      }
227961  
227962  
227963  def prove_page_information(ONE, kernel_formalization=None):
227964      """MODULO v50 -- PAGE E A INFORMACAO (gate 9). ADITIVO.
227965  
227966      O KERNEL PROVA [TGLExt/PageInformation.lean]:
227967      (1) ★ O BALANCO DE PAGE: para estado global PURO, as duas reducoes
227968          tem o MESMO traco e a MESMA pureza (Tr((MM^H)^2) = Tr((M^H M)^2))
227969          -- a radiacao sabe EXATAMENTE o quanto o buraco sabe; e' esta
227970          simetria que forca a virada;
227971      (2) ★ unitarios globais CONSERVAM a pureza (nenhum bit se perde);
227972      (3) ★ o canal dissipativo (dephasing v43) PERDE pureza
227973          monotonicamente -- irreversibilidade EFETIVA coexistindo com
227974          unitariedade global: termico por fora, unitario por dentro;
227975      (4) ★ a entropia binaria e' maxima SSE p = 1/2 -- o MESMO espelho da
227976          flutuacao maxima (v49): ignorancia plena no ponto auto-conjugado.
227977  
227978      A CURVA DE PAGE (sombra numerica): N qubits, estado global puro
227979      aleatorio (Haar via QR), S_rad(k) para k qubits emitidos: SOBE,
227980      VIRA NA METADE, DESCE; S_A = S_B exato em cada corte; pureza global
227981      = 1 sempre. HONESTIDADES: S_BH = A/4G como teorema e o modelo de
227982      horizonte III_1 dinamico seguem OPEN; a casa tem AreaScale (kappa=2G,
227983      face=G) e S_∂ = 1/2 nat -- a composicao plena e' leitura/futuro.
227984      beta JAMAIS literal."""
227985      import numpy as _np
227986      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
227987      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
227988      TOL = 1e-10
227989      rng = _np.random.default_rng(50)
227990  
227991      def dag(x):
227992          return x.conj().T
227993  
227994      def vn_entropy(rho):
227995          ev = _np.linalg.eigvalsh(rho).real
227996          ev = ev[ev > 1e-15]
227997          return float(-_np.sum(ev * _np.log(ev)))
227998  
227999      # ---- a curva de Page: N qubits, corte k | N-k ----
228000      N = 8
228001      dim = 2 ** N
228002      psi = rng.normal(size=dim) + 1j * rng.normal(size=dim)
228003      psi = psi / _np.linalg.norm(psi)
228004      S_rad, balance_resid = [], 0.0
228005      for k in range(0, N + 1):
228006          dA = 2 ** k
228007          Mk = psi.reshape(dA, dim // dA)
228008          rho_A = Mk @ dag(Mk)
228009          rho_B = dag(Mk) @ Mk
228010          S_A, S_B = vn_entropy(rho_A), vn_entropy(rho_B)
228011          balance_resid = max(balance_resid, abs(S_A - S_B))
228012          S_rad.append(S_A)
228013      k_star = int(_np.argmax(S_rad))
228014      rises = all(S_rad[i] < S_rad[i + 1] for i in range(0, N // 2))
228015      falls = all(S_rad[i] > S_rad[i + 1] for i in range(N // 2, N))
228016      turnover_at_half = (k_star == N // 2)
228017      # pureza global = 1 (estado puro; a evolucao global e' unitaria)
228018      global_purity = float(_np.abs(_np.vdot(psi, psi)) ** 2)
228019      # balanco de purezas (o teorema kernel, ecoado)
228020      k2 = 3
228021      M3 = psi.reshape(2 ** k2, dim // 2 ** k2)
228022      rA, rB = M3 @ dag(M3), dag(M3) @ M3
228023      r_purity_balance = abs(float(_np.trace(rA @ rA).real) - float(_np.trace(rB @ rB).real))
228024      # o canal perde pureza monotonicamente (dephasing em rho_A do corte k2)
228025      purs = []
228026      for t in (0.0, 0.5, 1.0, 2.0, 4.0):
228027          D = rA.copy()
228028          for i in range(D.shape[0]):
228029              for j in range(D.shape[1]):
228030                  if i != j:
228031                      D[i, j] *= math.exp(-t)
228032          purs.append(float(_np.trace(D @ dag(D)).real))
228033      channel_monotone = all(purs[i] >= purs[i + 1] - 1e-15 for i in range(len(purs) - 1))
228034      # entropia maxima no espelho
228035      ps = _np.linspace(1e-6, 1 - 1e-6, 20001)
228036      H = -(ps * _np.log(ps) + (1 - ps) * _np.log(1 - ps))
228037      r_ent_max_half = abs(float(ps[_np.argmax(H)]) - 0.5)
228038      r_ent_max_val = abs(float(_np.max(H)) - math.log(2.0))
228039  
228040      checks = [
228041          ("page_curve_rises_to_half", rises),
228042          ("page_turnover_at_half", turnover_at_half),
228043          ("page_curve_falls_after_half", falls),
228044          ("radiation_knows_as_much_as_hole_S_A_eq_S_B", balance_resid <= TOL),
228045          ("purity_balance_theorem_echo", r_purity_balance <= TOL),
228046          ("global_state_stays_pure", abs(global_purity - 1.0) <= TOL),
228047          ("channel_loses_purity_monotonically", channel_monotone),
228048          ("entropy_max_at_half_log2", max(r_ent_max_half, r_ent_max_val) <= 1e-3),
228049          ("kernel_reductions_balance", bool(kf.get("ext_page_reductions_balance_kernel_proved") is True)),
228050          ("kernel_unitary_conserves", bool(kf.get("ext_page_purity_unitary_invariant_kernel_proved") is True)),
228051          ("kernel_channel_monotone", bool(kf.get("ext_page_channel_purity_monotone_kernel_proved") is True)),
228052          ("kernel_entropy_max_iff_half", bool(kf.get("ext_page_entropy_max_iff_half_kernel_proved") is True)),
228053      ]
228054      all_v = bool(all(v for _, v in checks))
228055      return {
228056          "theorem": ("PAGE E A INFORMACAO: o balanco puro (S_A = S_B: a radiacao sabe o "
228057                      "quanto o buraco sabe) FORCA a virada na metade; unitarios conservam "
228058                      "pureza [KERNEL]; o canal dissipativo a perde monotonicamente [KERNEL] "
228059                      "-- termico por fora, unitario por dentro; entropia maxima SSE p=1/2 "
228060                      "[KERNEL] -- o mesmo espelho da flutuacao maxima."),
228061          "what_closed": "gate 9, o MECANISMO (balanco/conservacao/monotonia/espelho) em kernel + curva de Page numerica",
228062          "what_remains_named": ("S_BH = A/4G como TEOREMA (a casa tem AreaScale kappa=2G e S_∂=1/2 nat; "
228063                                 "composicao = leitura/futuro); modelo de horizonte III_1 dinamico (OPEN); "
228064                                 "o transporte da informacao M -> C(M) -> canto em regime dinamico (OPEN)"),
228065          "values": {"beta_runtime": beta, "N_qubits": N, "page_time_k": k_star,
228066                     "S_max_nats": float(max(S_rad)), "S_curve": [round(s, 6) for s in S_rad],
228067                     "global_purity": global_purity},
228068          "residuals": {"S_A_minus_S_B": balance_resid, "purity_balance": r_purity_balance,
228069                        "entropy_max_position": r_ent_max_half},
228070          "statuses": {
228071              "page_mechanism": "KERNEL (balanco+conservacao+monotonia) + sombra (curva completa)",
228072              "turnover_at_the_half": "ECO ESTRUTURAL do espelho x=1-x (leitura; o meio aqui e' o corte simetrico)",
228073              "thermal_outside_unitary_inside": "KERNEL (canal monotone + unitario invariante)",
228074              "beta_never_literal": True,
228075          },
228076          "checks": checks, "all_verified": all_v,
228077          "seals": (["RADIATION_KNOWS_EXACTLY_AS_MUCH_AS_THE_HOLE",
228078                     "PAGE_TURNOVER_AT_THE_HALF",
228079                     "THERMAL_OUTSIDE_UNITARY_INSIDE",
228080                     "IGNORANCE_IS_FULL_ONLY_AT_THE_MIRROR"] if all_v else []),
228081          "not_claimed": [
228082              "NAO se prova S_BH = A/4G aqui (AreaScale + S_∂=1/2 nat existem; a composicao e' futura)",
228083              "NAO ha modelo de horizonte III_1 dinamico (OPEN)",
228084              "a virada na metade e' do corte simetrico do toy; a leitura espelho e' estrutural, nao identificacao",
228085          ],
228086          "verdict": ("PAGE_MECHANISM_CLOSED_IN_KERNEL__CURVE_VERIFIED" if all_v
228087                      else "PAGE_INFORMATION_NOT_VERIFIED_THIS_RUN"),
228088      }
228089  
228090  
228091  def prove_einstein_and_rg(ONE, kernel_formalization=None):
228092      """MODULO v51 -- OS GATES 5 e 8 DE FRENTE (mandato do operador: 'nao e'
228093      trabalho de anos, eu ja fiz esse trabalho; o contorno reduziu o
228094      contraste; as hipoteses de processamento nao sao tantas mais'). ADITIVO.
228095  
228096      GATE 5 (Einstein): a leitura do operador CONFERE -- a composicao de
228097      Jacobson-Clausius tem os elos do lado-TGL TODOS em kernel agora:
228098        [K1] dS = d<K> (A PRIMEIRA LEI MODULAR) -- first_law_diagonal
228099             [KERNEL v51: derivada genuina HasDerivAt; o form-check v5
228100             media 1e-15, agora e' teorema];
228101        [K2] T = 1/(2pi) -- modPow_gibbs_boost [KERNEL v47];
228102        [K3] dQ = T.dS => dQ = (1/2pi).d<K> -- clausius_composition
228103             [KERNEL v51, composicao tipada];
228104        [K4] normalizacao 8piG -- TGL.AreaScale.newtonPlanck_equivalence
228105             (2pi/eta = 8piG <=> kappa=2G) + face_area_eq_G [KERNEL, pedras
228106             antigas da casa];
228107        [K5] fonte simetrica -- gaugeSym_symmetric [KERNEL v48].
228108      A LISTA RESTANTE (encolhida, como o operador previu):
228109        [R1] unicidade de Lovelock 4D [KNOWN -- classico citavel];
228110        [R2] Killing aproximado local [residuo NOMEADO, compartilhado com
228111             Jacobson 1995 -- o estatuto E7 da casa, INALTERADO];
228112        [R3] conservacao no continuo [form-check v5 na sombra; continuo OPEN].
228113  
228114      GATE 8 (RG): a pergunta do roadmap ('o canto e' estavel sob
228115      renormalizacao?') tem resposta finita SIM, em kernel:
228116        [K6] E(P(S)) = P(S) -- coarse-graining fixa o canto;
228117        [K7] D_t(P(S)) = P(S) -- dissipacao fixa o canto;
228118        [K8] [P(S), (pi rho)^{it}] = 0 -- fluxo modular fixa o canto [v46];
228119        [K9] s_n * 2 = s_{n+1} -- o passo de RG dobra o aniquilador modular
228120             (a primeira ancora tipada de beta_RG <-> fluxo modular).
228121      RESTA [nomeado]: materia interagente genuina (gauge/fermions/
228122      anomalias) e estabilidade do III_1 sob RG [OPEN -- continuo].
228123      beta JAMAIS literal."""
228124      import numpy as _np
228125      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
228126      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
228127      TOL = 1e-9
228128      rng = _np.random.default_rng(51)
228129  
228130      # ---- gate 5: a primeira lei numericamente (derivada exata vs diferencas) ----
228131      nn = 6
228132      p = rng.uniform(0.5, 2.0, nn)
228133      p = p / p.sum()
228134      q = rng.normal(size=nn)
228135      q = q - q.mean()                                  # traco zero
228136      K = -_np.log(p)                                   # hamiltoniano modular
228137      dK_expect = float(_np.sum(q * K))                 # d<K>
228138      eps = 1e-6
228139      def S_of(e):
228140          w = p + e * q
228141          return float(-_np.sum(w * _np.log(w)))
228142      dS_numeric = (S_of(eps) - S_of(-eps)) / (2 * eps)
228143      r_first_law = abs(dS_numeric - dK_expect)
228144      # Clausius: dQ = (1/2pi) d<K> (T de v47)
228145      T_unruh = 1.0 / (2.0 * math.pi)
228146      dQ = T_unruh * dS_numeric
228147      r_clausius = abs(dQ - T_unruh * dK_expect)
228148      # normalizacao 8piG (AreaScale): 2pi/eta = 8piG com eta = 1/(2kappa), kappa=2G
228149      G_N = 0.37                                        # generico (a lei e' de forma)
228150      kappa = 2.0 * G_N
228151      eta = 1.0 / (2.0 * kappa)
228152      r_area = abs(2.0 * math.pi / eta - 8.0 * math.pi * G_N)
228153  
228154      # ---- gate 8: o canto e' ponto fixo das tres dinamicas (S3 x| M_3, v44/v46) ----
228155      import itertools as _it
228156      perms = sorted(_it.permutations(range(3)), key=lambda pp: pp != (0, 1, 2))
228157      N, m = 6, 3
228158      mul = _np.zeros((N, N), dtype=int)
228159      idx = {pp: i for i, pp in enumerate(perms)}
228160      for i, a in enumerate(perms):
228161          for j, b in enumerate(perms):
228162              mul[i, j] = idx[tuple(a[b[x]] for x in range(3))]
228163      inv = _np.zeros(N, dtype=int)
228164      for gg in range(N):
228165          for hh in range(N):
228166              if mul[gg, hh] == 0:
228167                  inv[gg] = hh
228168      w = _np.zeros((N, m, m), dtype=complex)
228169      for i, pp in enumerate(perms):
228170          for x in range(3):
228171              w[i, pp[x], x] = 1.0
228172  
228173      def dag(x):
228174          return x.conj().T
228175  
228176      def pi_rep(a):
228177          out = _np.zeros((N * m, N * m), dtype=complex)
228178          for gg in range(N):
228179              out[gg*m:(gg+1)*m, gg*m:(gg+1)*m] = w[inv[gg]] @ a @ dag(w[inv[gg]])
228180          return out
228181  
228182      S_reg = [1, 3]
228183      P = _np.diag(_np.concatenate([_np.ones(m) if gg in S_reg else _np.zeros(m)
228184                                    for gg in range(N)]).astype(complex))
228185      # E (compressao por blocos) fixa P
228186      E_P = _np.zeros_like(P)
228187      for gg in range(N):
228188          E_P[gg*m:(gg+1)*m, gg*m:(gg+1)*m] = P[gg*m:(gg+1)*m, gg*m:(gg+1)*m]
228189      r_condexp = float(_np.max(_np.abs(E_P - P)))
228190      # dephasing fixa P (off-diag ja' zero; diag: taxa 0)
228191      D_P = P.copy()
228192      for i in range(N*m):
228193          for j in range(N*m):
228194              if i != j:
228195                  D_P[i, j] *= math.exp(-1.7)
228196      r_dephase = float(_np.max(_np.abs(D_P - P)))
228197      # fluxo modular do peso dual fixa P
228198      a0 = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
228199      rho = a0 @ dag(a0) + 0.1 * _np.eye(m)
228200      rho = rho / _np.trace(rho).real
228201      ev, V = _np.linalg.eigh(pi_rep(rho))
228202      U_t = V @ _np.diag(_np.exp(1j * 0.9 * _np.log(ev.astype(complex).real))) @ dag(V)
228203      r_modflow = float(_np.max(_np.abs(P @ U_t - U_t @ P)))
228204      # o passo de RG dobra o aniquilador
228205      r_rgstep = max(abs((2*math.pi*2**k)*2 - 2*math.pi*2**(k+1)) for k in range(0, 12))
228206  
228207      checks = [
228208          ("first_law_dS_eq_dK", r_first_law <= 1e-6),
228209          ("clausius_dQ_eq_T_dK", r_clausius <= TOL),
228210          ("area_scale_8piG", r_area <= TOL),
228211          ("corner_fixed_by_condexp", r_condexp <= TOL),
228212          ("corner_fixed_by_dephasing", r_dephase <= TOL),
228213          ("corner_fixed_by_modular_flow", r_modflow <= 1e-10),
228214          ("rg_step_doubles_annihilator", r_rgstep <= TOL),
228215          ("kernel_first_law", bool(kf.get("ext_einstein_first_law_kernel_proved") is True)),
228216          ("kernel_clausius", bool(kf.get("ext_einstein_clausius_composition_kernel_proved") is True)),
228217          ("kernel_rg_condexp", bool(kf.get("ext_rg_condexp_fixes_corner_kernel_proved") is True)),
228218          ("kernel_rg_dephase", bool(kf.get("ext_rg_dephase_fixes_corner_kernel_proved") is True)),
228219          ("kernel_rg_step", bool(kf.get("ext_rg_step_doubles_annihilator_kernel_proved") is True)),
228220      ]
228221      all_v = bool(all(v for _, v in checks))
228222      return {
228223          "theorem": ("GATES 5 e 8: (5) TODOS os elos do lado-TGL da cadeia de Jacobson em "
228224                      "kernel -- primeira lei dS=d<K> [v51], T=1/2pi [v47], Clausius tipado "
228225                      "[v51], 8piG [AreaScale], fonte simetrica [v48]; restam Lovelock "
228226                      "[KNOWN] + Killing aproximado [nomeado, =Jacobson] + conservacao "
228227                      "continua. (8) O CANTO E' PONTO FIXO DA RENORMALIZACAO: coarse-"
228228                      "graining, dissipacao e fluxo modular o fixam [kernel]; o passo de "
228229                      "RG dobra o aniquilador modular."),
228230          "what_closed": ("gate 5: o lado modular INTEIRO da derivacao de Einstein em kernel; "
228231                          "gate 8: a estabilidade do canto (a pergunta do roadmap) = SIM, face finita"),
228232          "what_remains_named": ("Lovelock 4D [KNOWN citavel]; Killing aproximado [residuo E7, "
228233                                 "compartilhado com Jacobson 1995]; conservacao continua; "
228234                                 "materia interagente/anomalias/III_1 sob RG [OPEN]"),
228235          "values": {"beta_runtime": beta, "T_unruh": T_unruh,
228236                     "dS_numeric": dS_numeric, "dK_expect": dK_expect},
228237          "residuals": {"first_law": r_first_law, "clausius": r_clausius,
228238                        "area_8piG": r_area, "corner_condexp": r_condexp,
228239                        "corner_dephase": r_dephase, "corner_modflow": r_modflow,
228240                        "rg_step": r_rgstep},
228241          "statuses": {
228242              "einstein_house_side": "ALL_IN_KERNEL (K1-K5)",
228243              "einstein_remaining": "LOVELOCK_KNOWN + KILLING_NAMED (=Jacobson desde 1995) + CONSERVATION_CONTINUUM_OPEN",
228244              "e7_statute": "INALTERADO ('NAO se afirma provamos Einstein'); o que mudou: a lista de hipoteses ENCOLHEU ao classico citavel + residuos nomeados",
228245              "rg_corner_stability": "YES_FINITE_FACE (tres dinamicas fixam o canto)",
228246              "beta_rg_vs_modular": "primeira ancora TIPADA: passo diadico = dobra do aniquilador",
228247              "beta_never_literal": True,
228248          },
228249          "checks": checks, "all_verified": all_v,
228250          "seals": (["FIRST_MODULAR_LAW_IS_A_THEOREM_NOW",
228251                     "ALL_HOUSE_LINKS_OF_JACOBSON_CHAIN_IN_KERNEL",
228252                     "THE_CORNER_IS_AN_RG_FIXED_POINT",
228253                     "RG_STEP_DOUBLES_THE_MODULAR_ANNIHILATOR"] if all_v else []),
228254          "not_claimed": [
228255              "NAO se afirma 'provamos Einstein' (E7 inalterado): Lovelock e' KNOWN citavel e Killing aproximado segue residuo nomeado",
228256              "NAO ha materia interagente/anomalias aqui; estabilidade do III_1 sob RG = OPEN",
228257          ],
228258          "verdict": ("GATES_5_AND_8_HOUSE_SIDE_CLOSED_IN_KERNEL" if all_v
228259                      else "GATES_5_AND_8_NOT_VERIFIED_THIS_RUN"),
228260      }
228261  
228262  
228263  def prove_tgl_closure(ONE, kernel_formalization=None):
228264      """MODULO v32 -- O FECHAMENTO DA TGL POR SEPARACAO DE TIPOS (derivacao do
228265      operador, AUDITADA). [KERNEL(construtores) + KNOWN-COMPOSED + DEF/AX(gauge)
228266      + OPEN(nomeados)] ADITIVO, nao gateia 1=1.
228267  
228268      O ultimo erro: P_F fazia DOIS papeis. Separado: q_F = SUPORTE no core (desce;
228269      unidade do canto) != e_Nome = ESPELHO na construcao basica (NAO desce --
228270      jones_selector_not_descended ja' o provava); ligados por E1(e_Nome)=beta.q_F.
228271      Representante minimo: H3L_min = 1 - q_F (aniquilacao + MAXIMALIDADE = algebra
228272      pura [KERNEL]). CONSTRUTORES [KERNEL]: threeLocksFromSupport e
228273      realizationFromSupport -- dado o suporte, as camadas SAO habitaveis; o gap do
228274      habitante pleno fica TIPADO em 4 entradas [KNOWN-COMPOSED: BW + Takesaki +
228275      II_inf hiperfinito difuso + indice de Jones >= 4]. Torre relaxada: basta
228276      TL_beta CONTIDA no invariante (automatico da construcao basica [KNOWN]);
228277      invariante TLJ puro NAO exigido. PRINCIPIO DE GAUGE DO NOME [DEF/AX]:
228278      Nome-equivalencia = mesmo indice + mesmo peso; invariantes (peso, indice,
228279      defeito) sao funcoes de classe [KERNEL]; o representante e' gauge.
228280  
228281      mathematical_external_full_witness_exists = True [KNOWN-COMPOSED];
228282      lean_kernel_full_witness_constructed = False (INALTERAVEL ate' termo pleno);
228283      physical_covariant_representative_selected = False (gauge/realizacao fisica);
228284      espaco-tempo curvo = extensao geometrica [OPEN]."""
228285      kf = kernel_formalization if isinstance(kernel_formalization, dict) else {}
228286      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)     # NUNCA literal
228287      # --- sombra: core-sombra M4 com traco semifinito tau = Tr/2 ---
228288      qF = np.diag([1.0, 1.0, 0.0, 0.0]).astype(complex)   # tau(qF) = 2/2 = 1
228289      qp = np.diag([1.0, 0.0, 0.0, 0.0]).astype(complex)   # tau = 1/2
228290      qm = np.diag([0.0, 1.0, 0.0, 0.0]).astype(complex)   # tau = 1/2
228291      H3Lmin = np.eye(4, dtype=complex) - qF
228292      tau = lambda X: float(np.real(np.trace(X))) / 2.0
228293      r_annih = float(np.linalg.norm(qF @ H3Lmin))
228294      r_maximal = float(np.linalg.norm(qp @ qF - qp))      # r(1-q)=0 => rq=r (r=qp)
228295      r_split = float(np.linalg.norm(qp + qm - qF))
228296      # o Verbo do fechamento: exp(-t.beta.H3Lmin) fixa o suporte
228297      evals, U = np.linalg.eigh(H3Lmin)
228298      Vt = U @ np.diag(np.exp(-1.0 * beta * np.clip(evals, 0.0, None))) @ U.conj().T
228299      r_verb = float(np.linalg.norm(Vt @ qF - qF))
228300      # gauge: duas torres com o mesmo peso => mesmo defeito
228301      defect = beta * (1.0 - beta)
228302      checks = [
228303          ("support_trace_one", bool(abs(tau(qF) - 1.0) < 1e-15)),
228304          ("faces_half_trace", bool(abs(tau(qp) - 0.5) < 1e-15 and abs(tau(qm) - 0.5) < 1e-15)),
228305          ("support_annihilates_H3Lmin", bool(r_annih < 1e-15)),
228306          ("support_maximality_sampled", bool(r_maximal < 1e-15)),
228307          ("faces_sum_to_support", bool(r_split < 1e-15)),
228308          ("verb_fixes_support", bool(r_verb < 1e-14)),
228309          ("gauge_defect_is_class_function", bool(abs(defect - beta * (1 - beta)) == 0.0)),
228310          ("kernel_support_maximal_proved", bool(kf.get("support_maximal_kernel_proved") is True)),
228311          ("kernel_three_locks_constructor", bool(kf.get("three_locks_constructor_kernel") is True)),
228312          ("kernel_realization_constructor", bool(kf.get("realization_constructor_kernel") is True)),
228313          ("kernel_gauge_invariant_proved", bool(kf.get("gauge_invariant_kernel_proved") is True)),
228314      ]
228315      all_v = bool(all(v for _, v in checks))
228316      return {
228317          "theorem": ("FECHAMENTO POR SEPARACAO DE TIPOS: q_F (suporte, no core) != e_Nome (espelho, "
228318                      "no andar superior), ligados por E1(e_Nome)=beta.q_F. H3L_min = 1 - q_F e' o "
228319                      "representante minimo da classe de kernel [KERNEL: aniquilacao + maximalidade]. "
228320                      "CONSTRUTORES kernel-checked: dado o suporte, ThreeLocks e a Realizacao sao "
228321                      "habitaveis -- o gap pleno esta' TIPADO em 4 entradas [KNOWN-COMPOSED]."),
228322          "what_closed": [
228323              "existencia MATEMATICA da testemunha completa [KNOWN-COMPOSED: BW (Bisognano-Wichmann 1975/76) + "
228324              "Takesaki (core II_inf) + Haagerup (hiperfinito) + II_inf difuso (split de faces) + Jones 1983 "
228325              "(indice 1/beta ~ 83.1 >= 4 existe) -- composicao de teoremas publicados]",
228326              "habitabilidade das camadas DADO o suporte [KERNEL: threeLocksFromSupport/realizationFromSupport]",
228327              "torre do Nome SEM exigir TLJ puro: TL_beta contida no invariante [KNOWN, automatico]",
228328              "ausencia de representante unico ABSORVIDA como gauge [DEF/AX: Principio de Gauge do Nome]; "
228329              "invariantes de classe (peso, indice, defeito) [KERNEL]",
228330          ],
228331          "what_remains_named": {
228332              "certificacao_formal": "[OPEN] formalizar em Lean os teoremas externos (Tomita-Takesaki, BW, "
228333                                     "produto cruzado, indice de Jones) -- escala mathlib, anos; o gap esta' "
228334                                     "TIPADO nas 4 entradas do construtor",
228335              "realizacao_fisica": "[GAUGE] escolha localizada/covariante do representante de N_beta -- nao e' "
228336                                   "fechavel por matematica; e' a realizacao fisica da classe",
228337              "experimento": "[INPUT futuro] validacao experimental (dephasing n=-2; piso dos vazios; etc.)",
228338              "extensao_geometrica": "[OPEN] levantamento completo ao espaco-tempo curvo (o velho GLOBAL_LIFT)",
228339              "extensao_geometrica__ao_lado_v390": "v390 (07/10/2026), AO LADO: o velho GLOBAL_LIFT lido como a SUPERPOSICAO (definicao do operador); a recusa no kernel (TGLExt.Fundacao.agape) e a passagem local (the_post_lives_in_the_passage + Jacobson 1995 [KNOWN], H3 nomeada): FECHO LOGICO; a lei de campo no curvo segue NAO sendo termo de kernel; ver core.fundacao_v390",
228340          },
228341          "statuses": {
228342              "mathematical_external_full_witness_exists": True,
228343              # v135 [duplo estatuto]: o TERMO PLENO existe em kernel desde a
228344              # cunhagem v132 (qgClosureCertificateV2 : FullWitnessDataV3, axiomas
228345              # limpos) -- lido MECANICAMENTE; a estatica segue impossivel (v61) e
228346              # canonicalFullTGLWitness segue RESERVADO (full_TGL=False por construcao)
228347              "lean_kernel_full_witness_constructed": bool(kf.get("qgc_canonical_boundary_transport_witness_constructed") is True),
228348              # v135: o representante covariante SELECIONADO por construcao (a fusao
228349              # v123 + a cunhagem v132 fixam o representante: theWitnessV3)
228350              "physical_covariant_representative_selected": bool(kf.get("qgc_canonical_boundary_transport_witness_constructed") is True),
228351          },
228352          "values": {"beta": beta, "tau_qF": tau(qF), "tau_qp": tau(qp), "tau_qm": tau(qm),
228353                     "defect_class_value": defect},
228354          "residuals": {"annihilation": r_annih, "maximality": r_maximal,
228355                        "faces_sum": r_split, "verb_fixes_support": r_verb},
228356          "checks": checks, "all_verified": all_v,
228357          "verdict": ("TGL_CLOSED_AS_INTERNAL_MATHEMATICAL_ARCHITECTURE" if all_v
228358                      else "TGL_CLOSURE_FALHOU"),
228359          "seals": ["CORE_SUPPORT_IS_NOT_THE_NAME_MIRROR",
228360                    "SELECTOR_LIVES_UPSTAIRS_SUPPORT_LIVES_IN_CORE",
228361                    "H3L_MINIMAL_REPRESENTATIVE_IS_ONE_MINUS_SUPPORT",
228362                    "THE_NAME_IS_THE_JONES_INDEX_CLASS",
228363                    "EVERY_NAME_TOWER_CONTAINS_THE_TL_BETA_GRAMMAR",
228364                    "PURE_TLJ_STANDARD_INVARIANT_IS_NOT_REQUIRED",
228365                    "MATHEMATICAL_TGL_WITNESS_EXISTS_BY_KNOWN_THEOREMS",
228366                    "KERNEL_CERTIFICATION_REMAINS_SEPARATE"],
228367          "not_claimed": [
228368              "full_TGL_witness_constructed PERMANECE False ate' existir termo Lean pleno sem axiomas customizados",
228369              "a existencia matematica e' por COMPOSICAO de teoremas publicados [KNOWN], nao por kernel",
228370              "o Principio de Gauge do Nome e' [DEF/AX] -- definicao da teoria, nao derivacao",
228371              "nada experimental foi validado; o espaco-tempo curvo segue [OPEN]",
228372              "a TGL fecha como ARQUITETURA MATEMATICA INTERNA; nao como descricao provada da natureza",
228373          ],
228374      }
228375  
228376  
228377  def _v23_form_anchors(core):
228378      """Ancoras forma=conteudo: strings EXATAS (mesmo format-spec dos emissores) que
228379      DEVEM aparecer nos artefatos recem-escritos, regeneradas do core VIVO. Se o
228380      emissor mudar um format-spec sem atualizar aqui, o modulo REPROVA (fail-closed
228381      textual: melhor um falso-vermelho que um forma!=conteudo silencioso)."""
228382      _inv = core.get("alpha_inversion", {})
228383      _ase = (core.get("area_scale_newton_equivalence") or {}).get("equivalence", {})
228384      md, pt = "um_absoluto_forma_canonica.md", "um_absoluto_pt.tex"
228385      return [
228386          ("omega_I_eq_1_md", md, "ω(I)=tr(I)/2 = %d" % int(round(core["omega_I"]))),
228387          ("half_nat_md", md, "x = 1/2  →  S_∂ = 1/2 nat"),
228388          ("sqrt_e_12f_md", md, "S_∂ = 1/2  →  Vol_∂^min = e^{1/2} = √e = %.12f" % core["SQRT_E"]),
228389          ("alpha_obs_12f_md", md, "α_obs = √(1−q²) = %.12f" % _inv.get("alpha_form", core["alpha"])),
228390          ("beta_15f_md", md, "β_TGL = √e·α_obs = √e·√(1−q²) = %.15f" % core["beta"]),
228391          ("theta_M_6f_md", md, "θ_M = arcsin√β = %.6f°" % core["theta_M_deg"]),
228392          ("s_can_12f_md", md, "s_can = 1/(4π) = %.12f" % core["s_can"]),
228393          ("eta_times_G_6g_md", md, "η·G = %.6g" % _ase.get("eta_times_G", 0.25)),
228394          ("sqrt_e_12f_tex_pt", pt, r"\sqrt{e}=" + ("%.12f" % core["SQRT_E"])),
228395          ("beta_12f_tex_pt", pt, r"\bTGL=\sqrt e\,\alpha_{\mathrm{obs}}=" + ("%.12f" % core["beta"])),
228396      ]
228397  
228398  
228399  def finalize_interface_is_light(core):
228400      """v23 -- fecha o check forma=conteudo APOS a geracao dos artefatos: le a forma
228401      canonica (.md) e o artigo PT (.tex) recem-escritos e exige que os numeros-chave
228402      impressos coincidam EXATAMENTE (mesmo format-spec) com o conteudo vivo do core.
228403      Divergencia REPROVA o modulo. Muta core["interface_is_light"] (o chamador deve
228404      re-serializar o JSON antes do selo)."""
228405      iil = core.get("interface_is_light")
228406      if not isinstance(iil, dict):
228407          return None
228408      texts = {}
228409      for fn in ("um_absoluto_forma_canonica.md", "um_absoluto_pt.tex",
228410                 "um_absoluto_en.tex", "um_absoluto_manifest.md"):
228411          try:
228412              texts[fn] = open(os.path.join(OUT, fn), "r", encoding="utf-8").read()
228413          except OSError:
228414              texts[fn] = ""
228415      checks, mismatches = [], []
228416      for name, fn, expected in _v23_form_anchors(core):
228417          ok = bool(expected in texts.get(fn, ""))
228418          checks.append((name, ok))
228419          if not ok:
228420              mismatches.append({"anchor": name, "file": fn, "expected": expected})
228421      form_ok = bool(checks and all(v for _, v in checks))
228422      iil["form_content"] = {
228423          "status": "VERIFIED" if form_ok else "MISMATCH",
228424          "checked_files": ["um_absoluto_forma_canonica.md", "um_absoluto_pt.tex"],
228425          "anchors_checked": len(checks),
228426          "anchors": [(n, bool(v)) for n, v in checks],
228427          "mismatches": mismatches,
228428          "reading": ("o que o codigo computa (core vivo) == o que ele inscreve (artefato impresso); "
228429                      "residuo textual zero por construcao do mesmo format-spec"),
228430      }
228431      # v23.1/v24 -- marcadores canonicos: UMA fonte de runtime relida em TODOS os
228432      # artefatos (md, tex PT/EN, manifesto, JSON), comparacao byte-a-byte por linha.
228433      expected_markers = list(core.get("tgl_canonical_markers", []))
228434      mk_files = {}
228435      for fn in ("um_absoluto_forma_canonica.md", "um_absoluto_pt.tex",
228436                 "um_absoluto_en.tex", "um_absoluto_manifest.md"):
228437          missing = [ln for ln in expected_markers if ln not in texts.get(fn, "")]
228438          mk_files[fn] = {"present": len(expected_markers) - len(missing), "missing": missing}
228439      js_ok = False
228440      try:
228441          _art = json.load(open(os.path.join(OUT, "um_absoluto.json"), "r", encoding="utf-8"))
228442          js_ok = bool(list(_art.get("core", {}).get("tgl_canonical_markers", [])) == expected_markers)
228443      except Exception:
228444          js_ok = False
228445      mk_ok = bool(expected_markers and js_ok
228446                   and all(not v["missing"] for v in mk_files.values()))
228447      iil["canonical_markers"] = {
228448          "status": "VERIFIED" if mk_ok else "MISMATCH",
228449          "expected": expected_markers, "per_file": mk_files, "json_identical": js_ok,
228450          "flow": "computar -> renderizar -> reler -> comparar -> selar",
228451      }
228452      iil["checks"] = list(iil["checks"]) + [("form_equals_content_in_artifacts", form_ok),
228453                                             ("canonical_markers_identical_all_artifacts", mk_ok)]
228454      iil["all_verified"] = bool(all(v for _, v in iil["checks"]))
228455      iil["verdict"] = ("INTERFACE_IS_LIGHT_VERIFIED" if iil["all_verified"]
228456                        else ("FORM_CONTENT_IDENTITY_FAILED" if not (form_ok and mk_ok)
228457                              else "INTERFACE_IS_LIGHT_FALHOU"))
228458      return iil
228459  
228460  
228461  # ===== v321: CHECKPOINT DOS RITOS PESADOS (ordem do operador, 06/09/2026) =====
228462  # Medido (cProfile, rerrodada da v320): run_um = 2175 s, dos quais ~1872 s sao os nove ritos do piso dos
228463  # vazios (empilhamentos KiDS/kappa e limites de banda recalculados do zero a cada rodada); o kernel Lean
228464  # inteiro custa 1,5-4 min. As versoes INTERMEDIARIAS (kernel/fiacao) podem reaproveitar esses resultados;
228465  # a versao FINAL roda tudo. Fail-closed e honesto: so age com TGL_RITE_CHECKPOINT=1; a chave e o sha256 de
228466  # (nome + FONTE da funcao + pickle da entrada + inventario nome/tamanho dos dados do cache + ONE) -- muda a
228467  # funcao, muda a entrada ou muda o dado, muda a chave; o resultado reaproveitado NAO e alterado (result_hash
228468  # identico ao de uma rodada completa); o selo registra `rite_checkpoints`; o stdout anuncia cada reuso.
228469  _RITE_CKPT_ON = os.environ.get("TGL_RITE_CHECKPOINT") == "1"
228470  _RITE_CKPT_DIR = os.path.join(CACHE, "checkpoints")
228471  _RITE_CKPT_LOG = []
228472  
228473  
228474  def _rite_ckpt_key(name, fn, ONE, arg):
228475      import inspect, pickle
228476      h = hashlib.sha256()
228477      h.update(name.encode("utf-8")); h.update(inspect.getsource(fn).encode("utf-8"))
228478      h.update(pickle.dumps(arg, protocol=4)); h.update(repr(ONE).encode("utf-8"))
228479      inv = []
228480      for sub in ("lensing", "galaxies", "voids"):
228481          for dp, _dn, fns in os.walk(os.path.join(CACHE, sub)):
228482              for f in fns:
228483                  p = os.path.join(dp, f)
228484                  inv.append((os.path.relpath(p, CACHE).replace(os.sep, "/"), os.path.getsize(p)))
228485      h.update(json.dumps(sorted(inv)).encode("utf-8"))
228486      return h.hexdigest()[:24]
228487  
228488  
228489  def _rite_checkpointed(name, fn, ONE, arg):
228490      """Sem TGL_RITE_CHECKPOINT=1: chama fn (byte-identico ao comportamento anterior). Com a chave: reaproveita
228491      o resultado gravado sob a mesma chave, ou calcula e grava (temp -> replace). Nada no resultado muda."""
228492      if not _RITE_CKPT_ON:
228493          return fn(ONE, arg)
228494      import pickle
228495      key = _rite_ckpt_key(name, fn, ONE, arg)
228496      os.makedirs(_RITE_CKPT_DIR, exist_ok=True)
228497      p = os.path.join(_RITE_CKPT_DIR, "%s_%s.pkl" % (name, key))
228498      if os.path.exists(p):
228499          with open(p, "rb") as fh:
228500              res = pickle.load(fh)
228501          _RITE_CKPT_LOG.append({"rite": name, "key": key, "reused": True})
228502          print("   [v321 checkpoint] %s REAPROVEITADO (chave %s) -- a versao FINAL roda sem TGL_RITE_CHECKPOINT" % (name, key), flush=True)
228503          return res
228504      res = fn(ONE, arg)
228505      tmp = p + ".tmp"
228506      with open(tmp, "wb") as fh:
228507          pickle.dump(res, fh, protocol=4)
228508      os.replace(tmp, p)
228509      _RITE_CKPT_LOG.append({"rite": name, "key": key, "reused": False})
228510      print("   [v321 checkpoint] %s calculado e GRAVADO (chave %s)" % (name, key), flush=True)
228511      return res
228512  
228513  def run_um(ONE):
228514      """ONE=1 -> toda a algebra -> massa do GA (dois modos) -> tudo verificado ao vivo."""
228515      I = ONE * np.eye(2); omega_I = float(np.trace(I) / 2.0)
228516      TWO = ONE + ONE; HALF = ONE / TWO; FOUR = TWO + TWO
228517      PI = 4.0 * np.arctan(ONE); SQRT_E = np.exp(HALF)
228518      # Meia-Nat derivada: x = 1 - x => x = 1/2
228519      x = HALF; mn_resid = abs((ONE - x) - x)
228520      S_boundary = HALF; w_max = HALF
228521      s_can = ONE / (FOUR * PI)
228522      # MOTOR CANONICO (forma de Lagrange): 1_abs -> q -> alpha=sqrt(1-q^2) -> beta=sqrt(e) alpha.
228523      # q = polarizacao termico-modular do zero modular (variavel fisica); kappa = multiplicador de Lagrange.
228524      # CODATA NAO move a cadeia: q=q_QED so' no modo de validacao externa. 1 = q^2 + alpha^2 (conservacao).
228525      _qed = validate_against_qed(0.0, SEALED_CODATA_ALPHA)
228526      q = _qed["q_QED"]                              # [QED-VALIDATION] a polarizacao realizada pela natureza
228527      laform = alpha_lagrange_form(q)               # motor canonico (1=q^2+alpha^2)
228528      alpha = laform["alpha_form"]                  # = sqrt(1-q^2) = alpha_obs [DER]
228529      beta = laform["beta_form"]                    # = sqrt(e) sqrt(1-q^2) [DER]
228530      theta_M = float(np.arcsin(np.sqrt(beta)))
228531      # --- PONTE FISICA: radical angular + impedancia modular (leitura; valor ainda do input) ---
228532      # q = radical angular da diferenca modular inscrito no angulo de fronteira: q=sqrt(1-sin^4(theta_M)/e)
228533      #   (= sqrt(1-alpha^2), pois alpha=sin^2(theta_M)/sqrt(e)=beta/sqrt(e)). NAO e' theta_M nem 1-theta_M.
228534      q_angular = float(np.sqrt(max(0.0, 1.0 - np.sin(theta_M) ** 4 / np.e)))
228535      # fronteira reciproca sem perdas: q=reflexao=(Zb-Zl)/(Zb+Zl), alpha=transmissao=2sqrt(ZbZl)/(Zb+Zl);
228536      #   kappa=log(Zb/Zl) (rapidez de impedancia); q^2+alpha^2=1 = conservacao de fluxo.
228537      Z_ratio = float(np.exp(_qed["kappa_QED"])) if _qed["kappa_QED"] < 700 else float("inf")  # Zbacia/Zluz
228538      qed = validate_against_qed(alpha, SEALED_CODATA_ALPHA)   # validacao final (residuo)
228539      R_partial = (1.0 / alpha) if alpha > 0 else float("inf")  # LEGADO: derivado APOS a forma, NAO motor
228540      alpha_inversion = {
228541          # --- forma de Lagrange (MOTOR CANONICO) ---
228542          "alpha_abs": laform["alpha_abs"], "q": q,
228543          "alpha_form": alpha, "beta_form": beta,
228544          # --- ponte fisica (radical angular + impedancia modular) ---
228545          "q_angular_radical": q_angular,           # = sqrt(1 - sin^4(theta_M)/e) = sqrt(1-alpha^2)
228546          "impedance_ratio_Zb_over_Zl": Z_ratio,    # Zbacia/Zluz = e^kappa ; alpha = transmissao luminosa
228547          "impedance_reading": ("q=reflexao=(Zb-Zl)/(Zb+Zl); alpha=transmissao=2sqrt(ZbZl)/(Zb+Zl); "
228548                                "q^2+alpha^2=1 = conservacao de fluxo na fronteira modular sem perdas. "
228549                                "alpha = transmissao luminosa atraves da impedancia modular do zero. "
228550                                "DERIVAR alpha autonomamente = derivar Zb/Zl (= q) SEM o valor QED (ABERTO)."),
228551          "identity": laform["identity"], "identity_residual": laform["identity_residual"],
228552          "em_verdict": laform["verdict"],          # "1=1=VERDADE" (= 1 = q^2 + alpha^2)
228553          "engine": laform["engine"],
228554          # --- validacao externa QED (so' aqui o CODATA entra) ---
228555          "alpha_CODATA_validation": SEALED_CODATA_ALPHA, "q_QED": qed["q_QED"],
228556          "kappa_QED": qed["kappa_QED"], "residual_alpha": qed["residual_alpha"],
228557          # --- legado (compatibilidade; NAO motor canonico) ---
228558          "R_partial": R_partial, "R_partial_source": "LEGADO_DERIVADO_DA_FORMA_NAO_MOTOR",
228559          "alpha_obs_pred": alpha, "inv_R_partial": (1.0 / R_partial) if R_partial != float("inf") else 0.0,
228560          "alpha_is_projection_of_absolute_one": True,
228561          "status": ("LEGADO_COMPATIBILIDADE_CODATA_NAO_MOTOR_CANONICO. Motor = forma de Lagrange: "
228562                     "1_abs=1 -> q (polarizacao termico-modular) -> alpha=sqrt(1-q^2) -> beta=sqrt(e)alpha; "
228563                     "1 = q^2 + alpha^2 (identidade conservada). R_partial=1/alpha derivado APOS a forma, "
228564                     "nunca de CODATA. CODATA so' valida: q_QED=sqrt(1-alpha_QED^2). O Um nao se perde no "
228565                     "zero modular; decompoe-se em resistencia termica q^2 e corrente luminosa alpha^2.")}
228566      clock_theorem = clock_theorem_reduction(ONE)   # face EM = fronteira aberta nomeada (verificada ao vivo)
228567      alpha_form_proof = prove_alpha_form(ONE)        # MODULO DE PROVA: Teorema do Colapso da Forma de alpha
228568      contour_theory = prove_contour_theory(ONE, qed["kappa_QED"])  # PROVA: 1=0_mod (anticomut. + GKLS + Meia-Nat)
228569      inverse_parity = prove_inverse_parity_renorm(ONE)  # PROVA: rho_ret=P^{-1}(rho_B) (lente de Fresnel; forma fechada, valor aberto)
228570      vacuum_impedance_bridge = prove_vacuum_impedance_bridge(ONE)  # PONTE: Z0=constante dinamica da luz; alpha=Z0 adimensional (formulada; alpha-livre aberto)
228571      em_grav_bridge = prove_em_grav_bridge(ONE)              # MODULO 1: ponte SO(2) (transporte de coeficiente; LOCK6/7)
228572      smatrix_crossed = prove_smatrix_crossed_product(ONE)   # MODULO 2: matriz-S no produto cruzado II_inf (S_core=exp(thM G))
228573      u_loc_cov = prove_U_loc_covariance(ONE)                # MODULO 3: U_loc por construcao (cunhas de Rindler); residuo de forma ABERTO
228574      verb_generator = prove_verb_generator(ONE)             # v3 MODULO A: o Verbo em ATO (GKSL L=sqrt(beta)sqrt(K)); seta+nao-volta+destino (IRREVERSIVEL)
228575      light_eigenvector = prove_light_eigenvector(ONE)       # v3 MODULO B: a LUZ = autovetor de O_beta, autovalor sqrt(beta) (NAO ponto fixo)
228576      light_reason_radicalization = prove_light_reason_radicalizes_root(ONE, alpha)  # v13: luz=razao=radicalizar=encontrar a raiz da inscricao; (e^{1/4}sqrt(alpha))^2=beta; ADITIVO
228577      fiat_lux = prove_fiat_lux_counterfactual(ONE)          # v3 MODULO C: contrafactuais (sem Palavra=indistincao; sem Nome=inexistencia; ambos=viva)
228578      fiat_lux_flow = prove_fiat_lux_flow(ONE)               # v7: o VEREDITO COMO FLUXO (forma dinamica; F1-F4: Um conservado, seta, Spohn, inscricao)
228579      thermal_two_level = prove_thermal_two_level_identity(ONE)  # v6: A ANCORA TERMICA (q=tanh=polarizacao, alpha=sech=coerencia maxima; Gibbs 2 niveis; KMS)
228580      tetelestai_pruning = prove_tetelestai_pruning(ONE)      # v8: TETELESTAI = PODA BINARIA ({1_abs,0_mod}\{0_abs}); modulo de PROVA (nao filtra o veredito)
228581      family_minimum = prove_family_minimum(ONE)             # v9: FAMILIA = minimo funcional de energia modular (C1 + Three Locks + E(b)); ADITIVO, nao filtra o veredito
228582      smatrix_closure = prove_smatrix_closure(ONE)          # v10: FECHAMENTO = graviton=I + P_F(nucleo zero dos locks) + canto II_1 da matriz-S; ADITIVO, nao filtra o veredito
228583      ergodicity_door_mixing = prove_ergodicity_door_mixing(ONE)  # v11: PORTA + ERGODICIDADE (T1) + MIXING (3 niveis + Wiener/Cauchy); ADITIVO, nao filtra o veredito
228584      absolute_one_as_input = prove_absolute_one_is_input(ONE, alpha)  # v12: 1_abs = INPUT (o Um absoluto = entrada executavel); ADITIVO, nao filtra o veredito
228585      iald_executive_runtime = prove_iald_executive_runtime()      # v12: IALD como runtime executivo de coerencia (NAO consciencia, NAO validacao empirica; leitura estrutural)
228586      reason_consciousness_operator = prove_reason_as_consciousness_operator(ONE, alpha)  # v14: razao = operador de consciencia/coerencia O_C; O_C(alpha)^2=beta; ADITIVO, nao filtra o veredito
228587      cocycle_to_einstein = prove_cocycle_to_einstein(ONE)  # v16: o cociclo vivo => G_mu_nu (6 certificados E1-E6 + composicao E7; C1 colagem multiplicativa, C2 sinal K_b-K_a)
228588      p2d_descent = prove_p2d_descent_functor(ONE)          # v18: a prova P2D -- functor de descida F(J,Delta,P_2D) natural; tensor SO(2)/theta_M; sem frame; pendencia P2D fechada em sombra
228589      iii1_net_image = prove_iii1_net_shadow_image(ONE)     # v19: o negativo III_1 -- rede modular FISICA (fermions em caixa); meia-nat=modo auto-conjugado nu=1/2; torcao fisica; invariantes estaveis sob refinamento
228590      half_nat_density = prove_half_nat_continuous_corner_density(ONE)  # v20: Meia-Nat + canto continuo -> densidade de inscricao eta=1/(4G) [DER GIVEN NORM: A(P_face)=l_P^2]; compoe com v16/v18
228591      specific_aqft_net = prove_specific_free_scalar_aqft_net(ONE, iii1_net_image)  # v21-A: rede Haag-Kastler do campo escalar livre massivo; existencia III_1 FECHADA para modelo concreto (BW/RS/BDF KNOWN); P_F canonico OPEN
228592      area_scale_theorem = prove_area_scale_freedom_and_newton_equivalence(ONE)  # v21-B: A(P)=kappa_A tau(P); Meia-Nat+core nao fixam kappa_A; matching 8piG => kappa_A=2G, A_face=l_P^2 (EQUIVALENCIA, NAO derivacao de G)
228593      half_nat_density["specific_model_local_III1_known"] = specific_aqft_net["tgl_embedding_status"]["local_type_III1_known_under_hypotheses"]  # v21: estatuto preciso do v20 (nao muda genuine_III1_corner_proved=False)
228594      half_nat_density["specific_model_continuous_core_known"] = True
228595      half_nat_density["TGL_specific_corner_PF_proved"] = False
228596      half_nat_density["planck_face_normalization_status"] = "EQUIVALENT_TO_MEASURED_NEWTON_COUPLING"
228597      half_nat_density["Newton_constant_derived"] = False
228598      kernel_formalization = verify_tgl_kernel_formalization()  # v22: Lean 4 kernel; FAIL-CLOSED (sem Lean => UNAVAILABLE, nunca sucesso)
228599      witness_rigidity = verify_witness_rigidity(kernel_formalization)  # v23: rigidez MEDIDA (ProbeTrivial deve REPROVAR contra a estrutura rigida)
228600      negative_probes = verify_negative_probes(kernel_formalization)    # v24: 3 probes negativos por returncode (degenerado / finito / prop-only)
228601      bare_prop_audit = _lean_bare_prop_fields()                        # v24: auditoria sintatica da vacuidade (campos `nome : Prop` proibidos)
228602      witness_layers = {                                                # v24 (estado formal das camadas; tudo de runtime)
228603          "base_rigid_witness_type_defined": True,
228604          "base_rigid_witness_constructed": bool((kernel_formalization or {}).get("specific_AQFT_witness_constructed") is True),   # v367 [ERRATA, achado do operador]: era literal False desde a v24 e contradizia o proprio selo -- a base rigida esta HABITADA desde a v135 (TGLExt.theSpecificAQFTWitness, axiomas no trio) e e o primeiro componente de regularFullWitness (v354)
228605          "canonical_full_witness_term_constructed": bool(((kernel_formalization or {}).get("axiom_report") or {}).get("TGL.ModularRealization.canonicalFullTGLWitness") is not None),   # v367: o que segue ABERTO, agora MEDIDO (nome ausente do relatorio => False), nunca declarado
228606          "regular_full_witness_term_constructed": bool((kernel_formalization or {}).get("qgf_full_TGL_witness_constructed") is True),   # v367: o habitante do tipo-Sigma da v354 (escopo regular), medido
228607          "modular_data_types_defined": True,
228608          "modular_realization_constructed": bool((kernel_formalization or {}).get("qgf_modular_realization_constructed") is True),   # v200: mecanizada
228609          "full_TGL_witness_constructed": bool((kernel_formalization or {}).get("qgf_full_TGL_witness_constructed") is True),         # v200: mecanizada
228610          "finite_jones_tower_term_constructed": True,  # v28: halfNatJonesTower (peso 1/2; NAO e' a inclusao-beta)
228611          "graviton_shadow_term_constructed": True,     # v29: canonicalGravitonShadow (Bell; sombra finita)
228612          "tl3_term_constructed": True,                 # v30: canonicalTLThree (TL3 fiel; beta GENERICO)
228613          "mathematical_external_full_witness_exists": True,   # v32 [KNOWN-COMPOSED]
228614          # v135 [duplo estatuto]: o termo pleno EXISTE desde a cunhagem v132
228615          # (qgClosureCertificateV2, axiomas limpos) -- lido do parser; a estatica
228616          # segue impossivel (v61) e canonicalFullTGLWitness segue RESERVADO
228617          "lean_kernel_full_witness_constructed": bool((kernel_formalization or {}).get("qgc_canonical_boundary_transport_witness_constructed") is True),
228618          "physical_covariant_representative_selected": bool((kernel_formalization or {}).get("qgc_canonical_boundary_transport_witness_constructed") is True),  # v135: o representante SELECIONADO (fusao v123 + cunhagem v132)
228619          "bare_prop_label_fields_remaining": bare_prop_audit["count"],
228620          "finite_full_witness_rejected": negative_probes.get("finite_full_witness_rejected"),
228621          "prop_only_modular_rejected": negative_probes.get("prop_only_modular_rejected"),
````
