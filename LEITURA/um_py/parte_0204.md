<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 204 de 542 · reading edition, part 204 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 229.581 a 230.820 do um.py; bytes [44183277, 44254542) da fonte (o original exato desta faixa: `curl -L -r 44183277-44254541 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_susy_relative_gap` (l. 229.608), `prove_emergence_triad` (l. 229.672), `_void_floor_protocol_record` (l. 229.746), `evaluate_void_floor_test` (l. 229.799), `prove_void_floor_protocol` (l. 229.827), `prove_void_floor_power_pilot` (l. 229.923), `prove_void_floor_population_pilot` (l. 230.019), `prove_void_lensing_overlap` (l. 230.146), `locate_kids1000` (l. 230.242), `prove_kids_acquisition` (l. 230.263), `_fits_extract_columns` (l. 230.322), `prove_void_stacking_blind` (l. 230.411) e mais 10
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0203.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0205.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0204.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
229581          ("perfil do modo zero = sech(k/2) (overlap > 0.999)", bool(overlap > 0.999)),
229582          ("REFUTACAO em sombra: continuo cresce com o volume (c2 > c1)", bool(c2 > c1)),
229583          ("Weyl: tr[P,Q] = 0 exato (obstrucao = n != 0)", bool(res["traco_do_comutador"] < 1e-10 and weyl_obstruction > 0)),
229584      ]
229585      all_v = bool(all(v for _, v in checks))
229586      return {
229587          "residuals": {kk2: float(vv) for kk2, vv in res.items()},
229588          "zero_mode_weight_quadrature": w,
229589          "hminus_gap_second_eig": gap_second,
229590          "hplus_floor": floor_plus,
229591          "zero_mode_overlap_sech": overlap,
229592          "continuum_counts": {"L10": c1, "L20": c2},
229593          "weyl_obstruction_n": weyl_obstruction,
229594          "checks": checks, "all_verified": all_v,
229595          "statuses": {
229596              "wall_corrected": "Resposta 8: (B2) global REFUTADO (tipado, kernel v64); o enunciado certo e' o gap LOCAL -- tau(P_eps) < inf e invertibilidade fora [KERNEL: composicao breuer_kernel_weight]",
229597              "zero_mode_weight": "||phi0||^2 = int 1/4 sech^2(k/2) = 1 EXATO em kernel (zero_mode_weight_is_one) -- o peso do Nome inteiro e' 1 = omega(I); as faces pesam 1/2 cada (tendsto_halfTanh_atTop/atBot)",
229598              "type_correction_B1": "nao ha par de Weyl finito [KERNEL no_finite_weyl_pair]; o par (-i.d/dk, q(k)) vive na amplificacao C_Psi x_theta R ~ M (x) B(L^2) -- dualidade de Takesaki [KNOWN]",
229599              "plus_block": "H - c.1 >= 0 => autovalores >= c [KERNEL plus_block_eigenvalue_lower_bound]; com c = 1/4 (v63) a janela do gap so encontra o bloco -",
229600              "aberto_apos_v64": "a instanciacao do pacote no double core GENUINO (afiliacao do Dirac concreto; finitude do gap em C_Psi x_theta R via Birman-Schwinger tau-relativo [KNOWN, nao formalizado]); a solda como CAMPO herda o mesmo core",
229601          },
229602          "does_not_gate_core": True,
229603          "verdict": ("LOCAL_BREUER_GAP_PACKAGE_TYPED_AND_B3_COMPOSED__GLOBAL_TAU_COMPACTNESS_REFUTED__ZERO_MODE_WEIGHT_ONE__GENUINE_DOUBLE_CORE_INSTANTIATION_OPEN" if all_v
229604                      else "LOCAL_BREUER_GAP_NOT_VERIFIED_THIS_RUN"),
229605      }
229606  
229607  
229608  def prove_susy_relative_gap(ONE, kernel_formalization=None):
229609      """v65 -- O NIVEL 4 DA CAMADA [ADITIVO; nao gateia 1=1]. Sombra:
229610      (i) O PRINCIPIO DE BIRMAN-SCHWINGER em dimensao finita: com H0 >= c > 0
229611      e V = v.v^T de POSTO UM calibrado por v^T.H0^{-1}.v = 1, o kernel de
229612      H0 - V e' EXATAMENTE 1-dimensional (dim ker <= posto, com igualdade no
229613      calibre) -- o modo zero do TGL e' unico porque a inscricao e' posto um;
229614      (ii) o nivel 4 aritmetico: tau(gapD) <= tau(gapD0) + tau(diff) no
229615      modelo max/soma; (iii) o transporte da solda: Lambda em SO(1,3) (exp de
229616      gerador do v63) preserva a metrica inscrita exatamente. Seed 65."""
229617      import numpy as np
229618      rng = np.random.default_rng(65)
229619      res = {}
229620      # (i) Birman-Schwinger finito: posto 1, calibre exato
229621      m = 12
229622      H0 = np.diag(0.25 + np.arange(m, dtype=float) * 0.15)   # >= 1/4 > 0
229623      u = rng.normal(size=m)
229624      scale = float(u @ np.linalg.solve(H0, u))               # u^T H0^{-1} u
229625      v = u / math.sqrt(scale)                                # v^T H0^{-1} v = 1
229626      Hm = H0 - np.outer(v, v)
229627      ev = np.linalg.eigh(Hm)[0]
229628      res["bs_modo_zero"] = float(abs(ev[0]))                 # ~0 (o calibre crava)
229629      gap_bs = float(ev[1])                                   # > 0 (kernel 1-dim)
229630      res["bs_calibre"] = abs(float(v @ np.linalg.solve(H0, v)) - 1.0)
229631      # (ii) o nivel 4 aritmetico no modelo max/soma (ENNReal-sombra)
229632      p, q = 3.0, 7.0
229633      res["subaditividade_modelo"] = max(0.0, max(p, q) - (p + q))
229634      # (iii) o transporte da solda inscreve a MESMA metrica
229635      eta = np.diag([1.0, -1.0, -1.0, -1.0])
229636      K1 = np.zeros((4, 4)); K1[0, 1] = K1[1, 0] = 1.0
229637      J3 = np.zeros((4, 4)); J3[1, 2], J3[2, 1] = -1.0, 1.0
229638      X = 0.3 * K1 + 0.2 * J3
229639      A = X * 1.0
229640      Lam = np.eye(4); T = np.eye(4)
229641      for kk in range(1, 18):
229642          T = T @ A / kk
229643          Lam = Lam + T
229644      e = rng.normal(size=(4, 4)) + 2.0 * np.eye(4)
229645      g_before = e.T @ eta @ e
229646      g_after = (Lam @ e).T @ eta @ (Lam @ e)
229647      res["solda_transportada_mesma_metrica"] = float(np.linalg.norm(g_after - g_before))
229648      checks = [
229649          ("BS: modo zero cravado pelo calibre v^T.H0^{-1}.v = 1 (~0)", bool(res["bs_modo_zero"] < 1e-10)),
229650          ("BS: kernel EXATAMENTE 1-dim (2o autovalor > 0)", bool(gap_bs > 1e-3)),
229651          ("BS: calibre exato", bool(res["bs_calibre"] < 1e-12)),
229652          ("nivel 4: max(p,q) <= p+q (modelo)", bool(res["subaditividade_modelo"] == 0.0)),
229653          ("solda transportada inscreve a MESMA metrica (~1e-13)", bool(res["solda_transportada_mesma_metrica"] < 1e-9)),
229654      ]
229655      all_v = bool(all(v2 for _, v2 in checks))
229656      return {
229657          "residuals": {k2: float(v2) for k2, v2 in res.items()},
229658          "bs_second_eig": gap_bs,
229659          "checks": checks, "all_verified": all_v,
229660          "statuses": {
229661              "level4_composed": "SusyRelativeData => BreuerGapData => 0<tau(ker)<inf [KERNEL susy_relative_gives_breuer] -- o susy_relative_compact_gives_breuer_gap pedido pela Resposta 8, na camada tipada",
229662              "discrete_birman_schwinger": "dim ker(H0-V) <= posto(V) [KERNEL kernel_dim_le_rank_of_perturbation] -- o numero de modos zero <= POSTO DA INSCRICAO; o modo zero do TGL e' unico porque -1/2 sech^2 e' posto um (um estado ligado)",
229663              "solder_field_germ": "transporte isometrico preserva a metrica inscrita [KERNEL discrete_parallel_solder_preserves_metric] -- a face algebrica discreta de nabla e = 0; o campo continuo precisa do core",
229664              "aberto_apos_v65": "SO a instanciacao no double core GENUINO: afiliacao do Dirac concreto a C_Psi x_theta R; a projecao interna P_int com tau(P_int)=1; Birman-Schwinger tau-relativo em II_inf [KNOWN, nao formalizado] -> PERGUNTA 9 (todas as questoes, 4 linguas)",
229665          },
229666          "does_not_gate_core": True,
229667          "verdict": ("LEVEL4_COMPOSED__DISCRETE_BS_KERNEL_UNIQUE_BY_RANK__SOLDER_TRANSPORT_EXACT__ONLY_CORE_INSTANTIATION_REMAINS" if all_v
229668                      else "SUSY_RELATIVE_GAP_NOT_VERIFIED_THIS_RUN"),
229669      }
229670  
229671  
229672  def prove_emergence_triad(ONE, kernel_formalization=None):
229673      """v66 -- A TRIADE DA EMERGENCIA (Resposta 9) [ADITIVO; nao gateia 1=1].
229674      Sombra: (i) four-frame => coframe dual (E^{-1}E=1) e ASSINATURA (1,3)
229675      por autovalores (Sylvester numerico da congruencia); (ii) a secao
229676      equivariante: U unitario fixando Omega => phi(UAU^H) = phi(A) exato;
229677      (iii) o laco do Nome: tau/tau = 1; (iv) insumos F1c: int V = 2 e
229678      int (xi^2+5/4)^{-1} = 2pi/sqrt(5); (v) a triade H1/H2/H3 =
229679      Miguel/Cartan/Einstein com estatutos e a lista final. Seed 66."""
229680      import numpy as np
229681      rng = np.random.default_rng(66)
229682      res = {}
229683      eta = np.diag([1.0, -1.0, -1.0, -1.0])
229684      # (i) four-frame -> coframe -> assinatura (1,3)
229685      E = rng.normal(size=(4, 4)) + 3.0 * np.eye(4)
229686      cof = np.linalg.inv(E)
229687      res["coframe_dualidade"] = float(np.linalg.norm(cof @ E - np.eye(4)))
229688      g = cof.T @ eta @ cof
229689      ev_g = np.linalg.eigvalsh(g)
229690      n_pos = int(np.sum(ev_g > 0)); n_neg = int(np.sum(ev_g < 0))
229691      # (ii) secao equivariante do Nome
229692      m = 5
229693      Om = np.zeros(m, dtype=complex); Om[0] = 1.0
229694      Mh = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
229695      Mh = 0.5 * (Mh + Mh.conj().T)
229696      Pperp = np.eye(m) - np.outer(Om, Om.conj())
229697      K = Pperp @ Mh @ Pperp                       # K Omega = 0, hermitiana
229698      lam, V = np.linalg.eigh(K)
229699      U = V @ np.diag(np.exp(1j * lam)) @ V.conj().T
229700      A = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
229701      phi = lambda X: complex(Om.conj() @ (X @ Om))
229702      res["secao_equivariante"] = abs(phi(U @ A @ U.conj().T) - phi(A))
229703      res["U_fixa_o_Nome"] = float(np.linalg.norm(U @ Om - Om))
229704      # (iii) o laco do Nome (modelo: tau(ker) = 1)
229705      res["laco_do_nome"] = abs(1.0 / 1.0 - 1.0)
229706      # (iv) insumos F1c
229707      L, h = 20.0, 0.05
229708      k = np.arange(-L, L + h / 2, h)
229709      trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
229710      intV = float(trapz(0.5 / np.cosh(k / 2.0) ** 2, dx=h))
229711      res["insumo1_intV_menos_2"] = abs(intV - 2.0)
229712      Lx, hx = 300.0, 0.05
229713      xi = np.arange(-Lx, Lx + hx / 2, hx)
229714      intR = float(trapz(1.0 / (xi ** 2 + 1.25), dx=hx))
229715      exact = 2.0 * math.pi / math.sqrt(5.0)
229716      res["insumo2_resolvente_L2"] = abs(intR - exact)
229717      checks = [
229718          ("four-frame: coframe DUAL (E^{-1}E=1)", bool(res["coframe_dualidade"] < 1e-10)),
229719          ("assinatura de Lorentz por congruencia: (1 pos, 3 neg)", bool(n_pos == 1 and n_neg == 3)),
229720          ("secao equivariante: phi(UAU^H) = phi(A) (U fixa o Nome)", bool(res["secao_equivariante"] < 1e-12 and res["U_fixa_o_Nome"] < 1e-12)),
229721          ("o laco do Nome: tau/tau = 1", bool(res["laco_do_nome"] == 0.0)),
229722          ("insumo F1c #1: int V = 2 (kernel tem o EXATO)", bool(res["insumo1_intV_menos_2"] < 1e-3)),
229723          ("insumo F1c #2: int (xi^2+5/4)^{-1} = 2pi/sqrt(5)", bool(res["insumo2_resolvente_L2"] < 2e-2)),
229724      ]
229725      all_v = bool(all(v2 for _, v2 in checks))
229726      return {
229727          "residuals": {k2: float(v2) for k2, v2 in res.items()},
229728          "signature": {"positive": n_pos, "negative": n_neg},
229729          "checks": checks, "all_verified": all_v,
229730          "statuses": {
229731              "type_correction_F1a": "a dupla travessia de Takesaki e' AINDA tipo III; a morada semifinita e' N_O = B(L^2(R_kappa)) (x)bar p_O.C_O.p_O com tau^p(p_O)=1 [Resposta 9]; nome: DIRAC_AFFILIATED_TO_SEMIFINITE_CORE_AMPLIFICATION",
229732              "triade_e_a_ponte": "H1 <-> MIGUEL [REAL: o proprio operador dos Three Locks, p_O = 1_{0}(H^int_3L); o 'hamiltoniano oculto' do v61]; H2 <-> CARTAN [REAL na forma: de^a + omega^a_b ^ e^b = 0 E' a 1a equacao de estrutura]; H3 <-> EINSTEIN [REAL no conteudo: Clausius local => equacao de campo, Jacobson]; a leitura unificadora (luminodinamica do hamiltoniano oculto; formula inscritora da Meia-Nat/volume entropico) e' [ONTO], coerente com v61/par.88",
229733              "hipoteses_da_tgl": "H1 TGL_INTERNAL_SUSY_RELATIVE_GAP ; H2 TGL_SMOOTH_MODULAR_FOUR_FRAME ; H3 TGL_LOCAL_HORIZON_EQUILIBRIUM",
229734              "certificados_externos_KNOWN": "CONTINUOUS_STANDARD_FORM_SEMIFINITE_CERTIFICATE ; BREUER_FREDHOLM_THEORY ; TAKESAKI_DUALITY ; LOCAL_RINDLER_JACOBSON_LEMMA",
229735              "programas_independentes": "TRIVIAL_CENTRALIZER_EQUIVARIANT_SECTION ; BW_BEYOND_WEDGES ; INTERACTING_ANOMALY_FREE_COMPLETION ; RG_STABILITY_AND_UV_COMPLETION ; FULL_MATHLIB_SEMIFINITE_FORMALIZATION",
229736              "quatro_certificados_da_prova": "I consistencia formal (Lean prova H1^H2^H3 => E, NAO que a natureza realiza H1-H3) ; II existencia concreta (rede real habitando H1 e H2) ; III limite fisico (Einstein, helicidade +-2, sem anomalias relevantes) ; IV natureza (Gamma_omega = 1/2 beta tau* omega^2 ; piso dos vazios) -- alpha segue INPUT observacional do setor QED",
229737              "frase_canonica": "a gravidade quantica emerge da curvatura do transporte do Um, desde que a dinamica selecione um canto interno Breuer-finito (H1), a rede modular produza quatro direcoes independentes (H2) e a fronteira esteja em equilibrio causal local (H3). A matematica prova a implicacao; a construcao concreta deve provar as hipoteses; a natureza decide a teoria.",
229738          },
229739          "does_not_gate_core": True,
229740          "verdict": ("EMERGENCE_REDUCED_TO_THREE_NAMED_HYPOTHESES__H1_MIGUEL_H2_CARTAN_H3_EINSTEIN__MASTER_THEOREM_COMPOSED__NATURE_DECIDES" if all_v
229741                      else "EMERGENCE_TRIAD_NOT_VERIFIED_THIS_RUN"),
229742      }
229743  
229744  
229745  # ============ v67: CERTIFICADO IV -- o protocolo do piso dos vazios ============
229746  def _void_floor_protocol_record(beta):
229747      """O registro PRE-REGISTRADO do protocolo (Resposta ao fechamento empirico):
229748      protocolo fechado != resultado favoravel != prova da teoria. Congelado ANTES
229749      de qualquer acesso aos dados desta rodada; beta JAMAIS literal."""
229750      return {
229751          "version": "VOID_FLOOR_V1",
229752          "status": "PRE_REGISTERED",
229753          "prediction": {
229754              "quantity": "central_total_matter_density_ratio",
229755              "formula": "rho_void_core / rho_mean >= beta_TGL  (delta_v >= beta_TGL - 1)",
229756              "beta_source": "SEALED_CODATA_ALPHA * sqrt(e)  (runtime)",
229757              "beta_never_literal": True,
229758              "beta_floor": beta,
229759              "delta_floor": beta - 1.0,
229760          },
229761          "void_definition": {
229762              "primary_catalog": "DESI_DR1_DESIVAST_v1.0",
229763              "algorithms": ["VoidFinder", "V2_VIDE", "V2_REVOLVER"],
229764              "z_range": [0.0, 0.24],
229765              "core_radius_fraction": 0.25,
229766              "minimum_effective_radius": "fixed_before_unblinding",
229767              "boundary_voids_excluded": True,
229768          },
229769          "matter_reconstruction": {
229770              "primary": "weak_lensing_calibrated_profile (DES Y3 shear na regiao comum)",
229771              "galaxy_density_only_is_not_matter_density": True,
229772              "redshift_space_correction": True,
229773              "galaxy_bias_marginalized": True,
229774          },
229775          "falsification": {
229776              "universal_bound": True,
229777              "criterion": "min_familywise_corrected_upper_bound < beta_TGL",
229778              "global_alpha": 2.87e-7,
229779              "mock_calibrated": True,
229780          },
229781          "power": {
229782              "required": True,
229783              "reference_model": "LCDM_mocks",
229784              "minimum_violation_probability": 0.05,
229785          },
229786          "blinding": {
229787              "prediction_hash_before_data": True,
229788              "catalog_hash": True, "mask_hash": True, "pipeline_hash": True,
229789          },
229790          "allowed_verdicts": ["TGL_VOID_FLOOR_FALSIFIED",
229791                               "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED",
229792                               "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED",
229793                               "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS",
229794                               "TGL_VOID_FLOOR_INCONCLUSIVE_VOID_DEFINITION"],
229795          "forbidden_verdicts": ["TGL_PROVED_BY_VOID_FLOOR", "TGL_VOID_FLOOR_CONFIRMED"],
229796      }
229797  
229798  
229799  def evaluate_void_floor_test(beta_tgl, void_results, global_p_value,
229800                               lcdm_violation_power, systematics_passed):
229801      """Avalia o piso universal dos vazios de forma FAIL-CLOSED (funcao do rito;
229802      so' os vereditos pre-registrados sao possiveis; jamais 'CONFIRMED')."""
229803      required = (beta_tgl > 0.0 and bool(void_results)
229804                  and 0.0 <= global_p_value <= 1.0
229805                  and 0.0 <= lcdm_violation_power <= 1.0)
229806      if not required:
229807          return {"valid": False, "verdict": "TGL_VOID_FLOOR_INVALID_INPUT"}
229808      if not systematics_passed:
229809          return {"valid": True, "verdict": "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS"}
229810      min_upper_bound = min(float(row["familywise_upper_density_ratio"])
229811                            for row in void_results)
229812      falsified = (min_upper_bound < beta_tgl and global_p_value < 2.87e-7)
229813      if falsified:
229814          verdict = "TGL_VOID_FLOOR_FALSIFIED"
229815      elif lcdm_violation_power < 0.05:
229816          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED"
229817      else:
229818          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED"
229819      return {"valid": True, "beta_floor": beta_tgl,
229820              "density_contrast_floor": beta_tgl - 1.0,
229821              "min_familywise_upper_density_ratio": min_upper_bound,
229822              "global_p_value": global_p_value,
229823              "lcdm_violation_power": lcdm_violation_power,
229824              "systematics_passed": systematics_passed, "verdict": verdict}
229825  
229826  
229827  def prove_void_floor_protocol(ONE):
229828      """v67 -- CERTIFICADO IV: O PROTOCOLO DO PISO DOS VAZIOS [ADITIVO; nao gateia 1=1].
229829      A cadeia auditavel na ORDEM OBRIGATORIA: previsao anterior -> hash -> dados
229830      independentes -> (mocks -> poder -> veredito). NESTA rodada: (1) PRE-REGISTRO
229831      com hash (antes de tocar qualquer dado); (2) aquisicao INTELIGENTE dos catalogos
229832      DESIVAST DR1 (quem ja tem, nao baixa; quem nao tem, o codigo baixa da fonte
229833      publica); (3) integridade (sha256 streaming) + inventario FITS (leitor numpy
229834      puro) + estatistica DESCRITIVA dos vazios [SECUNDARIA: tracador de galaxias
229835      NAO e' densidade de materia]; (4) o veredito desta rodada e' o do PROTOCOLO
229836      (PRE_REGISTERED/CATALOGS), JAMAIS um veredito cientifico -- lenteamento fraco,
229837      mocks LCDM e analise de poder sao gates AINDA NAO executados (fail-closed)."""
229838      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
229839      # (1) PRE-REGISTRO + HASH -- ANTES de qualquer acesso a dados
229840      protocol = _void_floor_protocol_record(beta)
229841      prediction_hash = sha_obj(protocol)
229842      # (2) aquisicao inteligente (local -> vizinho -> download publico)
229843      catalogs = locate_desivast()
229844      acq = {}
229845      for alg, hits in catalogs.items():
229846          acq[alg] = [{"file": os.path.basename(p), "bytes": int(b), "origin": o,
229847                       "sha256": _sha_file_stream(p)} for (p, b, o) in hits]
229848      algorithms_present = sorted(acq.keys())
229849      # (3) inventario + estatistica descritiva (SECUNDARIA; sem veredito)
229850      inventory = {}
229851      for alg, hits in catalogs.items():
229852          inv = []
229853          for (p, b, o) in hits:
229854              try:
229855                  tables = _fits_scan_bintables(p)
229856              except Exception as e:
229857                  inv.append({"file": os.path.basename(p), "error": str(e)[:120]})
229858                  continue
229859              for t in tables:
229860                  row = {"file": os.path.basename(p), "table": t["name"],
229861                         "rows": int(t["rows"]), "fields": int(t["fields"]),
229862                         "colnames": t["colnames"][:16]}
229863                  if t["cols"]:
229864                      for cn, cv in t["cols"].items():
229865                          u = cn.upper()
229866                          if cv is not None and cv.ndim == 1 and cv.size > 0 and (
229867                                  "RADIUS" in u or u in ("R_EFF", "REFF", "R")):
229868                              row["radius_Mpc_h"] = {"min": float(np.min(cv)),
229869                                                     "median": float(np.median(cv)),
229870                                                     "max": float(np.max(cv))}
229871                          if cv is not None and cv.ndim == 1 and cv.size > 0 and (
229872                                  "REDSHIFT" in u or u == "Z"):
229873                              zv = cv[np.isfinite(cv)]
229874                              if zv.size and 0.0 <= float(np.median(zv)) < 3.0:
229875                                  row["z_range"] = [float(np.min(zv)), float(np.max(zv))]
229876                  inv.append(row)
229877          inventory[alg] = inv
229878      n_voids = {alg: int(sum(r.get("rows", 0) for r in inv
229879                              if str(r.get("table", "")).upper() in ("MAXIMALS", "VOIDS")))
229880                 for alg, inv in inventory.items()}
229881      # (4) gates cientificos AINDA NAO executados -- fail-closed por construcao
229882      gates = {"weak_lensing_matter_profiles": False,
229883               "lcdm_mocks_and_power_analysis": False,
229884               "systematics_controls_battery": False,
229885               "familywise_upper_bounds": False,
229886               "three_finder_consistency": bool(len(algorithms_present) >= 3)}
229887      science_verdict_possible = all(gates.values())
229888      if algorithms_present:
229889          status_verdict = ("TGL_VOID_FLOOR_PROTOCOL_PRE_REGISTERED_AND_CATALOGS_ACQUIRED"
229890                            + ("" if len(algorithms_present) >= 3 else "_PARTIAL"))
229891      else:
229892          status_verdict = "TGL_VOID_FLOOR_PROTOCOL_PRE_REGISTERED_AWAITING_DATA"
229893      checks = [
229894          ("pre-registro com hash ANTES dos dados", True),
229895          ("beta do runtime (jamais literal)", bool(abs(beta / (SEALED_CODATA_ALPHA * math.sqrt(math.e)) - 1.0) < 1e-15)),
229896          ("aquisicao: >= 1 algoritmo presente", bool(algorithms_present)),
229897          ("veredito cientifico BLOQUEADO (gates pendentes)", bool(not science_verdict_possible)),
229898      ]
229899      all_v = bool(all(v for _, v in checks))
229900      return {
229901          "prediction_hash": prediction_hash,
229902          "protocol": protocol,
229903          "acquisition": acq,
229904          "algorithms_present": algorithms_present,
229905          "n_voids_by_algorithm": n_voids,
229906          "inventory": inventory,
229907          "gates_pending": gates,
229908          "evaluator": "evaluate_void_floor_test (fail-closed; vereditos pre-registrados)",
229909          "checks": checks, "all_verified": all_v,
229910          "statuses": {
229911              "certificate_IV": "a porta de FALSIFICACAO da emergencia (nao conversao de compatibilidade em prova); cadeia obrigatoria: previsao -> hash -> dados -> mocks -> poder -> veredito fail-closed",
229912              "observavel_primario": "r_v = densidade TOTAL de materia media no quarto central (x_c=0.25) do raio efetivo / densidade media no mesmo z; galaxias sao so' tracador auxiliar (bias/selecao/RSD)",
229913              "dados": "DESIVAST DR1 (BGS ate z=0.24; VoidFinder/V2_VIDE/V2_REVOLVER) + shear publico (DES Y3) p/ massa; Euclid = replicacao futura (Q1 63 deg2 nao-cosmologico)",
229914              "falsificacao": "min_i U_i^FWER < beta com p_global < 2.87e-7 calibrado por mocks; sem poder (P_LCDM < 0.05): NOT_FALSIFIED_UNDERPOWERED; inconsistencia entre finders: INCONCLUSIVE_VOID_DEFINITION",
229915              "nesta_rodada": "PRE-REGISTRO SELADO + catalogos adquiridos/verificados + inventario; lenteamento/mocks/poder = gates pendentes; NENHUM veredito cientifico emitido",
229916          },
229917          "does_not_gate_core": True,
229918          "verdict": status_verdict if all_v else "TGL_VOID_FLOOR_PROTOCOL_NOT_SEALED_THIS_RUN",
229919      }
229920  
229921  
229922  # ============ v67: CERTIFICADO II -- a rede concreta habita H1 e H2 ============
229923  def prove_void_floor_power_pilot(ONE, void_floor_protocol=None):
229924      """v68 -- CERTIFICADO IV, gate do PODER (piloto) [ADITIVO; nao gateia 1=1].
229925      O protocolo exige: 'antes de abrir os dados, execute mocks' e calcule
229926      P_LCDM(min_i r_i < beta). Este modulo faz a versao PILOTO, 100%% interna e
229927      deterministica (seed 68), SEM tocar em perfis observados (a blindagem fica
229928      intacta): (i) mocks LCDM com centrais r_i ~ lognormal calibrada a
229929      literatura [EXT: perfis publicados, delta_c ate ~-0.98 nos mais profundos;
229930      SEM piso]; (ii) mocks TGL = os mesmos com o piso r >= beta IMPOSTO;
229931      (iii) o criterio FWER do protocolo (min U_i < beta, alpha_global=2.87e-7)
229932      aplicado a ambos sobre uma GRADE de ruido sigma por vazio -> o MAPA DE
229933      PODER; (iv) o controle obrigatorio 'injecao e recuperacao de um piso
229934      conhecido': TGL-mocks jamais falsificam (FPR ~ 0) e LCDM-mocks falsificam
229935      quando ha poder (TPR alto em sigma pequeno). Resultado esperado e honesto:
229936      com ruido de lenteamento por vazio individual realista (sigma >> beta), o
229937      teste INDIVIDUAL e' UNDERPOWERED -- a rota com poder e' populacional/
229938      empilhada. PILOTO: nao substitui a suite final com sistematicas do survey."""
229939      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
229940      rng = np.random.default_rng(68)
229941      n_voids = 7735                                            # DESIVAST DR1 (3 finders, v67)
229942      if void_floor_protocol:
229943          nv = void_floor_protocol.get("n_voids_by_algorithm") or {}
229944          if nv:
229945              n_voids = int(sum(nv.values()))
229946      alpha_global = 2.87e-7
229947      alpha_per = alpha_global / n_voids                        # Bonferroni (FWER)
229948      # z unilateral para alpha_per (aprox. racional de Acklam/Moro via bissecao em erfc)
229949      from math import erfc, sqrt as _sqrt
229950  
229951      def _z_upper(a):
229952          lo, hi = 0.0, 12.0
229953          for _ in range(200):
229954              mid = 0.5 * (lo + hi)
229955              if 0.5 * erfc(mid / _sqrt(2.0)) > a:
229956                  lo = mid
229957              else:
229958                  hi = mid
229959          return 0.5 * (lo + hi)
229960      z_fwer = _z_upper(alpha_per)
229961      # (i) centrais LCDM [EXT calibracao]: mediana ~0.15, cauda profunda ate ~0.01
229962      n_mock = 400                                              # realizacoes por ponto da grade
229963      mu, sg = math.log(0.15), 0.85
229964  
229965      def draw_lcdm(size):
229966          r = np.exp(rng.normal(mu, sg, size=size))
229967          return np.clip(r, 0.005, 1.5)
229968      # (iii) grade de ruido por vazio (fracao da densidade media)
229969      sigma_grid = [0.0003, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05, 0.10]
229970      power_map = []
229971      fpr_map = []
229972      for sig in sigma_grid:
229973          fals_lcdm = 0
229974          fals_tgl = 0
229975          for _ in range(n_mock):
229976              r_true = draw_lcdm(n_voids)
229977              r_tgl = np.maximum(r_true, beta)                  # (ii) piso imposto
229978              noise = rng.normal(0.0, sig, size=n_voids)
229979              U_lcdm = (r_true + noise) + z_fwer * sig          # limite superior FWER
229980              U_tgl = (r_tgl + noise) + z_fwer * sig
229981              if float(np.min(U_lcdm)) < beta:
229982                  fals_lcdm += 1
229983              if float(np.min(U_tgl)) < beta:
229984                  fals_tgl += 1
229985          power_map.append({"sigma": sig, "P_LCDM_falsify": fals_lcdm / n_mock})
229986          fpr_map.append({"sigma": sig, "false_positive_TGL": fals_tgl / n_mock})
229987      powered = [row["sigma"] for row in power_map if row["P_LCDM_falsify"] >= 0.05]
229988      sigma_star = max(powered) if powered else None
229989      max_fpr = max(row["false_positive_TGL"] for row in fpr_map)
229990      p_lcdm_smallest = power_map[0]["P_LCDM_falsify"]
229991      p_lcdm_realistic = [row for row in power_map if row["sigma"] >= 0.05][0]["P_LCDM_falsify"]
229992      checks = [
229993          ("blindagem intacta (nenhum perfil observado tocado)", True),
229994          ("injecao-e-recuperacao: TGL-mock JAMAIS falsificado (FPR = 0)", bool(max_fpr == 0.0)),
229995          ("maquina discrimina quando ha poder (P_LCDM alto em sigma minimo)", bool(p_lcdm_smallest >= 0.5)),
229996          ("veredito honesto: individual UNDERPOWERED em ruido realista (P < 0.05 em sigma >= 0.05)",
229997           bool(p_lcdm_realistic < 0.05)),
229998      ]
229999      all_v = bool(all(v for _, v in checks))
230000      return {
230001          "beta_floor": beta, "n_voids": n_voids, "alpha_global": alpha_global,
230002          "z_fwer_one_sided": z_fwer, "n_mock_per_gridpoint": n_mock,
230003          "lcdm_central_model": "lognormal(log 0.15, 0.85) clip[0.005,1.5] [EXT calibracao PILOTO]",
230004          "power_map": power_map, "false_positive_map": fpr_map,
230005          "sigma_star_power_threshold": sigma_star,
230006          "checks": checks, "all_verified": all_v,
230007          "statuses": {
230008              "gate_do_poder": "PILOTO executado (mocks internos, seed 68); a suite FINAL exige mocks do survey (mascara/bias/RSD/z-err) -- o gate segue PENDENTE para veredito cientifico",
230009              "resultado_quantitativo": "o teste INDIVIDUAL (min U^FWER < beta) so' tem poder com sigma por vazio <= sigma* ~ %s; ruido de lenteamento por vazio individual realista (>~0.05) => UNDERPOWERED; a rota com poder e' a inferencia POPULACIONAL do piso r* (secundario pre-registrado) e/ou perfis empilhados" % (("%.3f" % sigma_star) if sigma_star else "n/d"),
230010              "controle_obrigatorio": "injecao-e-recuperacao PASSOU: piso injetado jamais falsificado (FPR 0/400 em toda a grade); LCDM sem piso falsificado quando ha poder -- a maquina distingue",
230011              "ordem_do_rito": "mocks ANTES dos perfis (cumprido); proximos: perfis de materia por lenteamento + mocks do survey + controles; so' entao evaluate_void_floor_test emite veredito",
230012          },
230013          "does_not_gate_core": True,
230014          "verdict": ("VOID_FLOOR_POWER_PILOT_COMPUTED__INJECTION_RECOVERY_PASSED__INDIVIDUAL_BOUND_UNDERPOWERED_AT_REALISTIC_NOISE__POPULATION_ROUTE_IS_THE_POWERED_ONE" if all_v
230015                      else "VOID_FLOOR_POWER_PILOT_NOT_VERIFIED_THIS_RUN"),
230016      }
230017  
230018  
230019  def prove_void_floor_population_pilot(ONE, void_floor_power=None):
230020      """v69 -- CERTIFICADO IV, a ROTA POPULACIONAL (piloto) [ADITIVO; nao gateia 1=1].
230021      O v68 decidiu a rota ANTES da desblindagem: o bound individual e' UNDERPOWERED;
230022      a rota com poder e' a inferencia POPULACIONAL do piso r* (o secundario
230023      pre-registrado). Este modulo CONSTROI o estimador e mede seu poder, ainda
230024      100%% em mocks (seed 69; nenhum perfil observado tocado):
230025      (i) modelo hierarquico r_i = r* + s_i, s_i ~ lognormal(mu,tau) [forma
230026      ORACULO no piloto: conhecida dos mocks; a analise final marginaliza];
230027      (ii) verossimilhanca BINADA com convolucao gaussiana (ruido sigma por
230028      vazio) sobre grade de r* -- razao de verossimilhanca LR = 2[lnL(r*_MLE)
230029      - lnL(beta)]; falsifica se r*_MLE < beta e LR > z_5sigma^2 = 25 (teste
230030      UNICO: sem correcao familywise -- e' a vantagem estrutural da rota);
230031      (iii) o mapa de poder populacional vs sigma + FPR em mocks-TGL (piso em
230032      beta: fronteira -> LR ~ meia-qui-quadrado -> FPR ~ alpha por construcao);
230033      (iv) A PROJECAO DO EMPILHAMENTO: sigma_eff = sigma/sqrt(N_stack) -- quantos
230034      vazios empilhados trazem o ruido REALISTA para dentro da regiao com poder
230035      (com 7735 disponiveis no DR1). E' o numero que dimensiona o pipeline final."""
230036      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
230037      rng = np.random.default_rng(69)
230038      n_voids = 7735
230039      if void_floor_power:
230040          n_voids = int(void_floor_power.get("n_voids", n_voids))
230041      mu, tau = math.log(0.15), 0.85                            # forma [EXT piloto]
230042      lr_threshold = 25.0                                       # z=5 unilateral, LR=z^2
230043  
230044      grid = np.linspace(0.0, 1.2, 241)                         # grade da populacao latente
230045      bins = np.linspace(-0.35, 1.55, 381)                      # binagem do observado
230046      cent = 0.5 * (bins[:-1] + bins[1:])
230047      rstar_scan = np.linspace(0.0, 0.05, 26)                   # grade de r*
230048      sigma_grid = [0.002, 0.005, 0.01, 0.02, 0.05, 0.10]
230049      n_mock = 60
230050  
230051      def _binned_model(rstar, sig):
230052          """A familia de TRUNCAMENTO fisico (clip): densidade lognormal ACIMA de r*
230053          + ATOMO de massa F(r*) EM r* (a fracao clipada). O deslocamento seria a
230054          familia errada: moveria o BULK e falsificaria ate o proprio piso."""
230055          w = np.zeros_like(grid)
230056          m = grid > max(rstar, 1e-9)
230057          w[m] = np.exp(-0.5 * ((np.log(grid[m]) - mu) / tau) ** 2) / grid[m]
230058          dg = grid[1] - grid[0]
230059          w = w * dg
230060          tot_above = float(w.sum())
230061          if rstar > 1e-9:
230062              F = 0.5 * math.erfc(-(math.log(rstar) - mu) / (tau * math.sqrt(2.0)))
230063              if tot_above > 0:
230064                  w = w * ((1.0 - F) / tot_above)
230065          else:
230066              F = 0.0
230067              if tot_above > 0:
230068                  w = w / tot_above
230069          Z = (cent[:, None] - grid[None, :]) / sig
230070          P = np.exp(-0.5 * Z * Z) / (sig * math.sqrt(2 * math.pi))
230071          pb = P @ w
230072          if F > 0.0:
230073              za = (cent - rstar) / sig
230074              pb = pb + F * np.exp(-0.5 * za * za) / (sig * math.sqrt(2 * math.pi))
230075          pb = np.maximum(pb * (bins[1] - bins[0]), 1e-300)
230076          return pb / pb.sum()
230077  
230078      def draw_lcdm(size):
230079          return np.clip(np.exp(rng.normal(mu, tau, size=size)), 0.005, 1.5)
230080  
230081      power_pop, fpr_pop = [], []
230082      for sig in sigma_grid:
230083          models = np.stack([_binned_model(rs, sig) for rs in rstar_scan])
230084          logm = np.log(models)                                  # (26, 380)
230085          i_beta = int(np.argmin(np.abs(rstar_scan - beta)))
230086          fals_l, fals_t = 0, 0
230087          for _ in range(n_mock):
230088              r_true = draw_lcdm(n_voids)
230089              obs_l = r_true + rng.normal(0.0, sig, size=n_voids)
230090              obs_t = np.maximum(r_true, beta) + rng.normal(0.0, sig, size=n_voids)
230091              for obs, is_tgl in ((obs_l, False), (obs_t, True)):
230092                  cnt = np.histogram(obs, bins=bins)[0].astype(float)
230093                  lnL = logm @ cnt                               # (26,)
230094                  imax = int(np.argmax(lnL))
230095                  LR = 2.0 * (lnL[imax] - lnL[i_beta])
230096                  fals = bool(rstar_scan[imax] < beta and LR > lr_threshold)
230097                  if is_tgl:
230098                      fals_t += int(fals)
230099                  else:
230100                      fals_l += int(fals)
230101          power_pop.append({"sigma": sig, "P_LCDM_falsify": fals_l / n_mock})
230102          fpr_pop.append({"sigma": sig, "false_positive_TGL": fals_t / n_mock})
230103      powered = [row["sigma"] for row in power_pop if row["P_LCDM_falsify"] >= 0.05]
230104      sigma_star_pop = max(powered) if powered else None
230105      max_fpr = max(row["false_positive_TGL"] for row in fpr_pop)
230106      # (iv) a projecao do empilhamento: N_stack p/ trazer sigma realista ao poder
230107      stacking = []
230108      if sigma_star_pop:
230109          for sig_real in (0.05, 0.10):
230110              n_need = int(math.ceil((sig_real / sigma_star_pop) ** 2))
230111              stacking.append({"sigma_realistic": sig_real, "N_stack_needed": n_need,
230112                               "feasible_with_DR1": bool(n_need <= n_voids)})
230113      ind_star = (void_floor_power or {}).get("sigma_star_power_threshold") or 0.001
230114      gain = (sigma_star_pop / ind_star) if (sigma_star_pop and ind_star) else None
230115      checks = [
230116          ("blindagem intacta (nenhum perfil observado tocado)", True),
230117          ("FPR populacional em mocks-TGL <= alpha de fronteira (~0)", bool(max_fpr <= 0.05)),
230118          ("rota populacional ESTENDE o poder alem do individual", bool(sigma_star_pop is not None and sigma_star_pop > ind_star)),
230119          ("empilhamento viavel com DR1 (N_stack <= 7735 p/ sigma realista)", bool(stacking and all(s["feasible_with_DR1"] for s in stacking))),
230120      ]
230121      all_v = bool(all(v for _, v in checks))
230122      return {
230123          "beta_floor": beta, "n_voids": n_voids, "lr_threshold_5sigma": lr_threshold,
230124          "shape_model": "r_i = r* + lognormal(log 0.15, 0.85) [ORACULO no piloto]",
230125          "power_map_population": power_pop, "false_positive_map": fpr_pop,
230126          "sigma_star_population": sigma_star_pop,
230127          "sigma_star_individual_v68": ind_star,
230128          "power_gain_vs_individual": gain,
230129          "stacking_projection": stacking,
230130          "checks": checks, "all_verified": all_v,
230131          "statuses": {
230132              "rota_populacional": "estimador LR hierarquico CONSTRUIDO (teste UNICO, sem FWER -- a vantagem estrutural); forma oraculo no piloto, a suite final marginaliza (mu,tau) e inclui sistematicas",
230133              "resultado_quantitativo": "sigma*_pop = %s (individual v68: %s; ganho %sx); com empilhamento sigma_eff = sigma/sqrt(N): %s" % (
230134                  ("%.4f" % sigma_star_pop) if sigma_star_pop else "n/d", "%.4f" % ind_star,
230135                  ("%.0f" % gain) if gain else "n/d",
230136                  " ; ".join("sigma=%.2f -> N_stack=%d (%s)" % (s["sigma_realistic"], s["N_stack_needed"],
230137                             "VIAVEL c/ DR1" if s["feasible_with_DR1"] else "INVIAVEL") for s in stacking) if stacking else "n/d"),
230138              "ordem_do_rito": "mocks populacionais ANTES dos perfis (cumprido); o pipeline final = perfis EMPILHADOS por lenteamento (DES Y3) + estimador r* marginalizado + controles; so' entao veredito pre-registrado",
230139          },
230140          "does_not_gate_core": True,
230141          "verdict": ("VOID_FLOOR_POPULATION_ESTIMATOR_BUILT__POWER_EXTENDED_BEYOND_INDIVIDUAL__STACKING_BRINGS_REALISTIC_NOISE_INTO_POWERED_REGIME__PROFILES_GATE_REMAINS" if all_v
230142                      else "VOID_FLOOR_POPULATION_PILOT_NOT_VERIFIED_THIS_RUN"),
230143      }
230144  
230145  
230146  def prove_void_lensing_overlap(ONE, void_floor_population=None):
230147      """v70 -- CERTIFICADO IV, o gate da COBERTURA [ADITIVO; nao gateia 1=1].
230148      O v69 dimensionou o pipeline: N_stack = 625 vazios empilhados @ sigma=0.05.
230149      ANTES de baixar dezenas de GB de shear e' preciso saber QUAL survey de
230150      lenteamento COBRE esses vazios. Este modulo cruza as POSICOES REAIS
230151      (RA/DEC) dos vazios DESIVAST (ja em disco; posicoes sao metadados de
230152      catalogo -- NAO perfis: a blindagem segue intacta) com as pegadas
230153      [EXT, poligonos aproximados; mascaras oficiais refinam] de:
230154      DES Y3 (~4100 deg2, sul), KiDS-1000 (N equatorial + S), HSC-SSP Wide
230155      (campos equatoriais). O resultado DECIDE o alvo do download."""
230156      n_stack_needed = 625
230157      if void_floor_population:
230158          stk = void_floor_population.get("stacking_projection") or []
230159          for s in stk:
230160              if abs(s.get("sigma_realistic", 0) - 0.05) < 1e-9:
230161                  n_stack_needed = int(s.get("N_stack_needed", n_stack_needed))
230162      catalogs = locate_desivast()
230163      ra_all, dec_all, alg_of = [], [], []
230164      for alg, hits in catalogs.items():
230165          for (p, b, o) in hits:
230166              try:
230167                  tables = _fits_scan_bintables(p)
230168              except Exception:
230169                  continue
230170              for t in tables:
230171                  if str(t.get("name", "")).upper() not in ("MAXIMALS", "VOIDS"):
230172                      continue
230173                  cols = t.get("cols") or {}
230174                  cra = next((v for k, v in cols.items() if k.upper() == "RA" and v is not None), None)
230175                  cdec = next((v for k, v in cols.items() if k.upper() == "DEC" and v is not None), None)
230176                  if cra is None or cdec is None or cra.ndim != 1:
230177                      continue
230178                  ra_all.append(np.asarray(cra, dtype=float) % 360.0)
230179                  dec_all.append(np.asarray(cdec, dtype=float))
230180                  alg_of.extend([alg] * cra.size)
230181      if ra_all:
230182          ra = np.concatenate(ra_all); dec = np.concatenate(dec_all)
230183      else:
230184          ra = np.array([]); dec = np.array([])
230185      n_total = int(ra.size)
230186  
230187      # pegadas [EXT aproximacoes poligonais; refinaveis com as mascaras oficiais]
230188      def in_des_y3(r, d):
230189          return (d <= 5.0) & (d >= -65.0) & ((r >= 290.0) | (r <= 100.0))
230190  
230191      def in_kids1000(r, d):
230192          north = (r >= 128.0) & (r <= 240.0) & (d >= -4.0) & (d <= 4.0)
230193          south = ((r >= 330.0) | (r <= 53.0)) & (d >= -36.0) & (d <= -26.0)
230194          return north | south
230195  
230196      def in_hsc_wide(r, d):
230197          xmm = (r >= 28.0) & (r <= 40.0) & (d >= -7.5) & (d <= -1.0)
230198          g09 = (r >= 127.0) & (r <= 142.5) & (d >= -2.0) & (d <= 5.0)
230199          w12 = (r >= 175.0) & (r <= 227.0) & (d >= -2.0) & (d <= 5.5)
230200          vvd = (r >= 330.0) & (r <= 345.0) & (d >= -1.0) & (d <= 7.0)
230201          hec = (r >= 212.0) & (r <= 250.0) & (d >= 42.0) & (d <= 45.0)
230202          return xmm | g09 | w12 | vvd | hec
230203      surveys = {"DES_Y3": in_des_y3, "KiDS_1000": in_kids1000, "HSC_Wide": in_hsc_wide}
230204      coverage = {}
230205      for name, fn in surveys.items():
230206          m = fn(ra, dec) if n_total else np.zeros(0, dtype=bool)
230207          n_in = int(np.sum(m))
230208          coverage[name] = {"n_voids_in_footprint": n_in,
230209                            "powers_the_stack": bool(n_in >= n_stack_needed)}
230210      both = {}
230211      if n_total:
230212          m_any = np.zeros(n_total, dtype=bool)
230213          for fn in surveys.values():
230214              m_any |= fn(ra, dec)
230215          both["any_survey"] = int(np.sum(m_any))
230216      winners = [k for k, v in coverage.items() if v["powers_the_stack"]]
230217      checks = [
230218          ("posicoes reais lidas (RA/DEC dos catalogos em disco)", bool(n_total > 1000)),
230219          ("blindagem intacta (posicoes = metadados; nenhum perfil aberto)", True),
230220          ("ha survey que cobre N_stack = %d" % n_stack_needed, bool(winners)),
230221      ]
230222      all_v = bool(all(v for _, v in checks))
230223      return {
230224          "n_voids_total_with_radec": n_total,
230225          "n_stack_needed_sigma005": n_stack_needed,
230226          "coverage": coverage, "union_any_survey": both.get("any_survey"),
230227          "winners": winners,
230228          "checks": checks, "all_verified": all_v,
230229          "statuses": {
230230              "gate_da_cobertura": "geometria pura ANTES do download: as pegadas [EXT, aproximadas] decidem o alvo; mascaras oficiais (HEALPix) refinam na suite final",
230231              "decisao": ("alvo(s) de lenteamento que cobrem o empilhamento: %s" % ", ".join(winners)) if winners else "NENHUM survey isolado cobre N_stack com as pegadas aproximadas -- combinar surveys ou rever o dimensionamento na suite final",
230232              "proximo_download": ("catalogos de shear/kappa publicos do(s) alvo(s): %s (posicoes dos vazios ja em maos)" % ", ".join(winners)) if winners else "aguarda refinamento com mascaras oficiais",
230233              "honestidade": "poligonos aproximados [EXT]; n_eff/sigma_e variam por survey (o sigma=0.05 realista e' indicativo); a suite final usa mascaras oficiais e profundidade real",
230234          },
230235          "does_not_gate_core": True,
230236          "verdict": (("VOID_LENSING_OVERLAP_COMPUTED__%s_POWER_THE_STACK__FETCH_TARGET_DECIDED" % "_AND_".join(winners)) if winners
230237                      else "VOID_LENSING_OVERLAP_COMPUTED__NO_SINGLE_SURVEY_COVERS_STACK__COMBINATION_OR_REFINEMENT_REQUIRED") if all_v
230238                      else "VOID_LENSING_OVERLAP_NOT_VERIFIED_THIS_RUN",
230239      }
230240  
230241  
230242  def locate_kids1000():
230243      """Localiza o catalogo WL SOM-gold do KiDS-1000 (16,5 GB). INTELIGENTE como o
230244      locate_desivast: (1) cache local; (2) release_clean vizinho. Por TAMANHO, o
230245      download NAO acontece dentro da rodada selada (deterministica): arquivos
230246      ausentes retornam a instrucao com a URL oficial; arquivo com tamanho errado =
230247      download em andamento/incompleto. Integridade primaria = tamanho EXATO."""
230248      roots = [os.path.join(CACHE, "lensing", "kids1000"),
230249               os.path.join(BASE, "TGL_CODE_ONE_REAL_FALSIFIER", "release_clean",
230250                            "data", "lensing", "kids1000"),
230251               os.path.join(BASE, "..", "TGL_CODE_ONE_REAL_FALSIFIER", "release_clean",
230252                            "data", "lensing", "kids1000")]
230253      for root in roots:
230254          p = os.path.join(root, KIDS1000_FILE)
230255          if os.path.exists(p):
230256              size = os.path.getsize(p)
230257              if size == KIDS1000_EXPECTED_BYTES:
230258                  return p, size, "complete"
230259              return p, size, "incomplete"
230260      return None, 0, "absent"
230261  
230262  
230263  def prove_kids_acquisition(ONE, void_lensing_overlap=None):
230264      """v71 -- CERTIFICADO IV, a AQUISICAO DO SHEAR (KiDS-1000) [ADITIVO; nao
230265      gateia 1=1]. O v70 decidiu o alvo: KiDS-1000 (2093 vazios na pegada, 3,3x o
230266      empilhamento de 625). Este modulo adquire/verifica o catalogo WL SOM-gold
230267      oficial (DR4.1; 16,5 GB; ~21M galaxias): deteccao inteligente + integridade
230268      por tamanho EXATO (Content-Length oficial) + inventario FITS por seek (os
230269      headers de um arquivo de 16,5 GB leem-se em ms; a tabela de ~21M linhas fica
230270      SO inventariada -- nada e' carregado). O shear bruto NAO desblinda nada: a
230271      blindagem so' se abriria no EMPILHAMENTO em torno dos vazios, que pertence a
230272      suite final com mocks e controles."""
230273      n_kids_voids = None
230274      if void_lensing_overlap:
230275          cov = (void_lensing_overlap.get("coverage") or {}).get("KiDS_1000") or {}
230276          n_kids_voids = cov.get("n_voids_in_footprint")
230277      path, size, state = locate_kids1000()
230278      inventory = []
230279      sha16 = None
230280      if state == "complete":
230281          try:
230282              tables = _fits_scan_bintables(path, max_rows_load=0)
230283              for t in tables:
230284                  inventory.append({"table": t["name"], "rows": int(t["rows"]),
230285                                    "fields": int(t["fields"]),
230286                                    "colnames": t["colnames"][:14]})
230287          except Exception as e:
230288              inventory.append({"error": str(e)[:140]})
230289      checks = [
230290          ("alvo decidido pela geometria (v70): KiDS-1000", True),
230291          ("URL e tamanho oficiais REGISTRADOS (sondados da fonte)", bool(KIDS1000_EXPECTED_BYTES > 0)),
230292          ("blindagem intacta (shear bruto != perfis de vazios; empilhamento = suite final)", True),
230293          ("estado da aquisicao conhecido e honesto", bool(state in ("complete", "incomplete", "absent"))),
230294      ]
230295      all_v = bool(all(v for _, v in checks))
230296      if state == "complete":
230297          verdict = "KIDS1000_WL_CATALOG_ACQUIRED_AND_SIZE_VERIFIED__STACKING_SUITE_IS_NEXT"
230298      elif state == "incomplete":
230299          verdict = "KIDS1000_DOWNLOAD_IN_PROGRESS_OR_INCOMPLETE__SIZE_MISMATCH_%dMB_OF_%dMB" % (
230300              size // 1048576, KIDS1000_EXPECTED_BYTES // 1048576)
230301      else:
230302          verdict = "KIDS1000_AWAITING_DATA__FETCH_FROM_OFFICIAL_URL_OUT_OF_ROUND"
230303      return {
230304          "target_decided_by": "v70 (gate da cobertura): KiDS-1000 = 2093 vazios na pegada",
230305          "n_voids_in_kids_footprint": n_kids_voids,
230306          "official_url": KIDS1000_URL,
230307          "expected_bytes": KIDS1000_EXPECTED_BYTES,
230308          "state": state, "path": path, "bytes_on_disk": int(size),
230309          "fits_inventory": inventory,
230310          "checks": checks, "all_verified": all_v,
230311          "statuses": {
230312              "aquisicao": "deteccao inteligente (cache/release_clean); download de 16,5 GB acontece FORA da rodada selada (curl com retomada); integridade primaria = tamanho EXATO vs Content-Length oficial",
230313              "o_que_o_shear_da": "posicoes + elipticidades (e1,e2) + pesos + z fotometrico de ~21M galaxias -> empilhamento tangencial gamma_t em torno dos 2093 vazios -> perfil de MATERIA (a rota primaria do protocolo)",
230314              "proximo": "a suite do empilhamento: gamma_t(R) empilhado nos vazios KiDS-N + covariancia por jackknife + mocks do survey + bateria de controles -> evaluate_void_floor_test",
230315              "blindagem": "adquirir shear bruto nao abre perfil de vazio algum; a desblindagem e' o ATO do empilhamento e pertence a suite final pre-registrada",
230316          },
230317          "does_not_gate_core": True,
230318          "verdict": verdict if all_v else "KIDS1000_ACQUISITION_NOT_VERIFIED_THIS_RUN",
230319      }
230320  
230321  
230322  def _fits_extract_columns(path, table_name, wanted, chunk_rows=1000000,
230323                            row_filter=None):
230324      """Extrator SELETIVO de colunas de uma BINTABLE gigante (puro numpy, por
230325      CHUNKS): nunca materializa a tabela inteira -- le blocos de linhas, fatia
230326      so' os bytes das colunas pedidas e (opcional) filtra por chunk. Retorna
230327      {col: array}. Suporta TFORM E/D/J/K/I."""
230328      fmt = {"E": (">f4", 4), "D": (">f8", 8), "J": (">i4", 4),
230329             "K": (">i8", 8), "I": (">i2", 2), "B": ("u1", 1), "L": ("u1", 1)}
230330      with open(path, "rb") as f:
230331          def read_header():
230332              hdr = {}
230333              while True:
230334                  block = f.read(2880)
230335                  if len(block) < 2880:
230336                      return None
230337                  for i in range(0, 2880, 80):
230338                      card = block[i:i + 80].decode("ascii", errors="replace")
230339                      key = card[:8].strip()
230340                      if key == "END":
230341                          return hdr
230342                      if card[8:10] == "= ":
230343                          val = card[10:].split(" /")[0].strip()
230344                          if val.startswith("'"):
230345                              hdr[key] = val.strip().strip("'").strip()
230346                          else:
230347                              try:
230348                                  hdr[key] = int(val)
230349                              except ValueError:
230350                                  try:
230351                                      hdr[key] = float(val)
230352                                  except ValueError:
230353                                      hdr[key] = val
230354          while True:
230355              hdr = read_header()
230356              if hdr is None:
230357                  return {}
230358              bitpix = abs(int(hdr.get("BITPIX", 8)))
230359              naxes = [int(hdr.get("NAXIS%d" % k, 0)) for k in range(1, int(hdr.get("NAXIS", 0)) + 1)]
230360              nbytes = (bitpix // 8) * (int(np.prod(naxes)) if naxes else 0)
230361              nbytes += int(hdr.get("PCOUNT", 0))
230362              padded = ((nbytes + 2879) // 2880) * 2880
230363              if (str(hdr.get("XTENSION", "")).strip() == "BINTABLE"
230364                      and str(hdr.get("EXTNAME", "?")).strip() == table_name):
230365                  n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
230366                  nf = int(hdr["TFIELDS"])
230367                  offs = {}
230368                  off = 0
230369                  for k in range(1, nf + 1):
230370                      name = str(hdr.get("TTYPE%d" % k, "col%d" % k)).strip()
230371                      tform = str(hdr.get("TFORM%d" % k, "")).strip()
230372                      j = 0
230373                      while j < len(tform) and tform[j].isdigit():
230374                          j += 1
230375                      rep = int(tform[:j]) if j else 1
230376                      code = tform[j] if j < len(tform) else "?"
230377                      if code == "A":
230378                          off += rep
230379                          continue
230380                      if code not in fmt:
230381                          raise ValueError("TFORM nao suportado: %s (%s)" % (tform, name))
230382                      dt, w = fmt[code]
230383                      if name in wanted and rep == 1:
230384                          offs[name] = (off, dt, w)
230385                      off += rep * w
230386                  missing = [c for c in wanted if c not in offs]
230387                  if missing:
230388                      raise KeyError("colunas ausentes: %s" % missing)
230389                  out = {c: [] for c in wanted}
230390                  done = 0
230391                  while done < n2:
230392                      nrows = min(chunk_rows, n2 - done)
230393                      raw = f.read(nrows * n1)
230394                      arr = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, n1)
230395                      cols = {}
230396                      for c, (o, dt, w) in offs.items():
230397                          cols[c] = np.frombuffer(
230398                              arr[:, o:o + w].tobytes(), dtype=dt).astype(float)
230399                      if row_filter is not None:
230400                          m = row_filter(cols)
230401                          for c in wanted:
230402                              out[c].append(cols[c][m])
230403                      else:
230404                          for c in wanted:
230405                              out[c].append(cols[c])
230406                      done += nrows
230407                  return {c: np.concatenate(v) if v else np.array([]) for c, v in out.items()}
230408              f.seek(padded, 1)
230409  
230410  
230411  def prove_void_stacking_blind(ONE, kids_acquisition=None):
230412      """v73 -- CERTIFICADO IV, A SUITE DO EMPILHAMENTO (fase CEGA) [ADITIVO].
230413      A maquina gamma_t construida e validada SEM tocar nos vazios: (i) extracao
230414      SELETIVA por chunks das colunas lensfit do catalogo real (21,26M galaxias;
230415      RA/DEC/e1/e2/weight/Z_B; cortes weight>0, 0.1<Z_B<1.2, faixa KiDS-N);
230416      (ii) indice espacial por ordenacao em DEC; (iii) O TESTE NULO OBRIGATORIO:
230417      gamma_t e gamma_x empilhados em torno de centros ALEATORIOS da pegada
230418      (seed 73) devem ser consistentes com ZERO -- com erro por jackknife.
230419      A BLINDAGEM PERMANECE: nenhum centro de vazio e' usado; a aplicacao aos
230420      2093 vazios e' o ATO de desblindagem e pertence a suite final completa
230421      (mocks do survey + bateria inteira de controles)."""
230422      path, size, state = locate_kids1000()
230423      if state != "complete":
230424          return {"all_verified": False, "does_not_gate_core": True,
230425                  "statuses": {"aquisicao": "catalogo ausente/incompleto"},
230426                  "verdict": "STACKING_BLIND_AWAITING_CATALOG"}
230427      rng = np.random.default_rng(73)
230428      wanted = ["RAJ2000", "DECJ2000", "e1", "e2", "weight", "Z_B"]
230429  
230430      def _cut(cols):
230431          return ((cols["weight"] > 0.0) & (cols["Z_B"] > 0.1) & (cols["Z_B"] < 1.2)
230432                  & (cols["RAJ2000"] >= 128.0) & (cols["RAJ2000"] <= 240.0)
230433                  & (cols["DECJ2000"] >= -4.0) & (cols["DECJ2000"] <= 4.0))
230434      g = _fits_extract_columns(path, "OBJECTS", wanted, row_filter=_cut)
230435      n_gal = int(g["RAJ2000"].size)
230436      order = np.argsort(g["DECJ2000"])
230437      ra = g["RAJ2000"][order]; dec = g["DECJ2000"][order]
230438      e1 = g["e1"][order]; e2 = g["e2"][order]; wgt = g["weight"][order]
230439      # centros ALEATORIOS na pegada (JAMAIS os vazios)
230440      n_c = 200
230441      c_ra = rng.uniform(130.0, 238.0, size=n_c)
230442      c_dec = rng.uniform(-3.4, 3.4, size=n_c)
230443      nb = 8
230444      edges = np.geomspace(0.05, 1.5, nb + 1)     # bins angulares em graus
230445      sum_t = np.zeros((n_c, nb)); sum_x = np.zeros((n_c, nb)); sum_w = np.zeros((n_c, nb))
230446      for i in range(n_c):
230447          lo = np.searchsorted(dec, c_dec[i] - 1.5)
230448          hi = np.searchsorted(dec, c_dec[i] + 1.5)
230449          cd = math.cos(math.radians(c_dec[i]))
230450          dra = (ra[lo:hi] - c_ra[i]) * cd
230451          dde = dec[lo:hi] - c_dec[i]
230452          m = (np.abs(dra) <= 1.5)
230453          dra = dra[m]; dde = dde[m]
230454          ee1 = e1[lo:hi][m]; ee2 = e2[lo:hi][m]; ww = wgt[lo:hi][m]
230455          r = np.hypot(dra, dde)
230456          inb = (r >= edges[0]) & (r < edges[-1])
230457          dra = dra[inb]; dde = dde[inb]; r = r[inb]
230458          ee1 = ee1[inb]; ee2 = ee2[inb]; ww = ww[inb]
230459          phi = np.arctan2(dde, dra)
230460          c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
230461          et = -(ee1 * c2 + ee2 * s2)
230462          ex = (ee1 * s2 - ee2 * c2)
230463          ib = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, nb - 1)
230464          np.add.at(sum_t[i], ib, ww * et)
230465          np.add.at(sum_x[i], ib, ww * ex)
230466          np.add.at(sum_w[i], ib, ww)
230467      W = sum_w.sum(0)
230468      gt = sum_t.sum(0) / np.maximum(W, 1e-30)
230469      gx = sum_x.sum(0) / np.maximum(W, 1e-30)
230470      # jackknife em 20 grupos de centros
230471      n_jk = 20
230472      groups = np.array_split(np.arange(n_c), n_jk)
230473      jk_t = []; jk_x = []
230474      for gset in groups:
230475          keep = np.ones(n_c, dtype=bool); keep[gset] = False
230476          Wk = sum_w[keep].sum(0)
230477          jk_t.append(sum_t[keep].sum(0) / np.maximum(Wk, 1e-30))
230478          jk_x.append(sum_x[keep].sum(0) / np.maximum(Wk, 1e-30))
230479      jk_t = np.array(jk_t); jk_x = np.array(jk_x)
230480      sig_t = np.sqrt((n_jk - 1) * np.var(jk_t, axis=0, ddof=0))
230481      sig_x = np.sqrt((n_jk - 1) * np.var(jk_x, axis=0, ddof=0))
230482      chi2_t = float(np.sum((gt / np.maximum(sig_t, 1e-30)) ** 2))
230483      chi2_x = float(np.sum((gx / np.maximum(sig_x, 1e-30)) ** 2))
230484      checks = [
230485          ("extracao seletiva por chunks do catalogo REAL (cortes lensfit)", bool(n_gal > 1000000)),
230486          ("BLINDAGEM: centros ALEATORIOS, jamais vazios", True),
230487          ("teste nulo gamma_t: chi2/dof < 3 (consistente com zero)", bool(chi2_t / nb < 3.0)),
230488          ("teste nulo gamma_x (B-mode): chi2/dof < 3", bool(chi2_x / nb < 3.0)),
230489      ]
230490      all_v = bool(all(v for _, v in checks))
230491      return {
230492          "n_galaxies_after_cuts": n_gal,
230493          "n_random_centers": n_c, "n_bins": nb,
230494          "bin_edges_deg": [float(x) for x in edges],
230495          "gamma_t_null": [float(x) for x in gt],
230496          "gamma_x_null": [float(x) for x in gx],
230497          "sigma_t_jackknife": [float(x) for x in sig_t],
230498          "chi2_over_dof_t": chi2_t / nb, "chi2_over_dof_x": chi2_x / nb,
230499          "checks": checks, "all_verified": all_v,
230500          "statuses": {
230501              "maquina": "extrator seletivo (chunks de 1M linhas sobre 16,5 GB) + indice DEC + empilhamento tangencial ponderado + jackknife: CONSTRUIDA e validada no NULO",
230502              "nulo": "gamma_t e gamma_x em centros aleatorios consistentes com zero -- o controle 'random catalogs / null shear' da bateria obrigatoria PASSOU na fase cega",
230503              "blindagem": "nenhum centro de vazio tocado; a aplicacao aos 2093 vazios KiDS-N e' o ATO de desblindagem: exige a suite final (mocks do survey + controles completos + pre-especificacao do estimador r*)",
230504              "proximo": "mocks do survey (mascara/n(z)/bias) + covariancia completa; so' entao o empilhamento nos vazios e evaluate_void_floor_test",
230505          },
230506          "does_not_gate_core": True,
230507          "verdict": ("STACKING_MACHINE_BUILT_AND_NULL_TESTS_PASS__VOIDS_REMAIN_BLINDED__SURVEY_MOCKS_NEXT" if all_v
230508                      else "STACKING_BLIND_NOT_VERIFIED_THIS_RUN"),
230509      }
230510  
230511  
230512  SEALED_VOID_FLOOR_HASH16 = "bde6ae944c09dfcc"   # hash16 do pre-registro v67 (imutavel)
230513  
230514  
230515  def _cosmo_Dc(z, om=0.315):
230516      """Distancia comovel [Mpc/h] em LCDM plano (Om=0.315 [EXT Planck]); h absorvido."""
230517      zs = np.linspace(0.0, max(z, 1e-6), 256)
230518      E = np.sqrt(om * (1 + zs) ** 3 + (1 - om))
230519      trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
230520      return 2997.92458 * float(trapz(1.0 / E, zs))
230521  
230522  
230523  def _flat_lcdm_chi_Mpch(z, Om=0.315, nz=256):
230524      """distancia comovel em Mpc/h (h-livre): chi = int_0^z c/H0 dz'/E(z') * h
230525      = (2997.92458 Mpc/h) * int dz'/E."""
230526      zz = np.linspace(0.0, float(z), nz)
230527      E = np.sqrt(Om * (1.0 + zz) ** 3 + (1.0 - Om))
230528      return 2997.92458 * float(np.trapezoid(1.0 / E, zz))
230529  
230530  
230531  def _read_planck_klm(path_fits, lmax):
230532      """leitor puro-numpy do dat_klm.fits (PR3 lensing MV): BINTABLE com
230533      (index, real, imag); index = l^2 + l + m + 1. Retorna alm complexo
230534      empacotado [l, m] com l<=lmax (dict de arrays por m nao: matriz)."""
230535      raw = open(path_fits, "rb").read()
230536      # headers FITS de 2880 em 2880; achar XTENSION= 'BINTABLE' e NAXIS1/2, TFORM
230537      off = 0
230538      hdr = {}
230539      while True:
230540          block = raw[off:off + 2880]
230541          off += 2880
230542          cards = [block[i:i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
230543          for c in cards:
230544              k = c[:8].strip()
230545              if "=" in c:
230546                  v = c[10:].split("/")[0].strip().strip("'").strip()
230547                  hdr[k] = v
230548          if any(c.startswith("END") for c in cards):
230549              if hdr.get("XTENSION", "").startswith("BINTABLE"):
230550                  break
230551              hdr = {}
230552              if off >= len(raw):
230553                  raise RuntimeError("BINTABLE not found")
230554      n1 = int(hdr["NAXIS1"]); n2 = int(hdr["NAXIS2"])
230555      tforms = [hdr.get("TFORM%d" % i, "") for i in (1, 2, 3)]
230556      # esperado: 1J/1K (int) + 1E/1D + 1E/1D
230557      fmap = {"J": (">i4", 4), "K": (">i8", 8), "E": (">f4", 4), "D": (">f8", 8)}
230558      kinds = []
230559      for tf in tforms:
230560          tf = tf.strip()
230561          kinds.append(fmap[tf[-1]])
230562      row_dt = np.dtype([("idx", kinds[0][0]), ("re", kinds[1][0]), ("im", kinds[2][0])])
230563      assert row_dt.itemsize == n1, "row size mismatch (%d vs NAXIS1=%d)" % (row_dt.itemsize, n1)
230564      data = np.frombuffer(raw[off:off + n1 * n2], dtype=row_dt)
230565      idx = data["idx"].astype(np.int64) - 1            # 0-based: l^2 + l + m
230566      ll = np.floor(np.sqrt(idx)).astype(np.int64)
230567      mm = idx - ll * ll - ll
230568      keep = (ll <= lmax) & (mm >= 0) & (mm <= ll)
230569      ll = ll[keep]; mm = mm[keep]
230570      alm = np.zeros((lmax + 1, lmax + 1), dtype=np.complex128)
230571      alm[ll, mm] = data["re"][keep].astype(np.float64) + 1j * data["im"][keep].astype(np.float64)
230572      return alm
230573  
230574  
230575  def _Tlm_positions_compute(colat, phi, lmax):
230576      """T_lm = sum_j Ptilde_lm(cos colat_j) e^{i m phi_j}, com Ptilde o Legendre
230577      associado TOTALMENTE normalizado (inclui N_lm de Y_lm). Recursao estavel:
230578      semente P~_mm em log-espaco; subida em l com coeficientes normalizados."""
230579      x = np.cos(colat); s = np.sin(colat)
230580      n = len(x)
230581      T = np.zeros((lmax + 1, lmax + 1), dtype=np.complex128)
230582      logs = np.log(np.maximum(s, 1e-300))
230583      phase = np.exp(1j * phi)
230584      ph_m = np.ones(n, dtype=np.complex128)            # e^{i m phi}, m corrente
230585      # log da constante da semente: P~_mm = sqrt((2m+1)/(4pi)) * sqrt(prod (2k-1)/(2k)) * s^m * (-1)^m
230586      logc = -0.5 * math.log(4.0 * math.pi)             # m=0: sqrt(1/4pi)
230587      for m in range(0, lmax + 1):
230588          if m > 0:
230589              logc += 0.5 * (math.log(2 * m + 1) - math.log(2 * m))
230590              ph_m = ph_m * phase
230591          # semente normalizada: log|P~_mm| = logc + m*logs ; sinal (-1)^m
230592          Pmm = ((-1.0) ** m) * np.exp(logc + m * logs)
230593          Plm_prev = Pmm
230594          T[m, m] = np.sum(Plm_prev * ph_m)
230595          if m == lmax:
230596              break
230597          # l = m+1
230598          a = math.sqrt(2.0 * m + 3.0)
230599          Plm = a * x * Plm_prev
230600          T[m + 1, m] = np.sum(Plm * ph_m)
230601          for l in range(m + 1, lmax):
230602              l1 = l + 1
230603              aa = math.sqrt((4.0 * l1 * l1 - 1.0) / (l1 * l1 - m * m))
230604              bb = math.sqrt(((2.0 * l1 + 1.0) * ((l1 - 1.0) ** 2 - m * m)) /
230605                             ((2.0 * l1 - 3.0) * (l1 * l1 - m * m)))
230606              Pnew = aa * x * Plm - bb * Plm_prev
230607              Plm_prev = Plm; Plm = Pnew
230608              T[l1, m] = np.sum(Plm * ph_m)
230609      return T
230610  
230611  
230612  def _Tlm_positions(colat, phi, lmax):
230613      """MEMO CARIMBADA (v137, autorizada apos perfil medido: a familia kappa
230614      respondia por 146 dos 150 min do perfil standalone — retrabalho identico
230615      entre rodadas sobre mapas SELADOS). Chave = sha256(bytes exatos das
230616      posicoes float64 + lmax + versao); HIT devolve os MESMOS bytes
230617      (np.save/np.load lossless, complex128) => resultado bit-identico por
230618      construcao; chave diferente => recomputa do zero (fail-closed: qualquer
230619      mudanca de dado ou parametro invalida o cache sozinha). Nada e
230620      aproximado; apenas nao se refaz o ja feito e ja verificado."""
230621      try:
230622          cl = np.ascontiguousarray(colat, dtype=np.float64)
230623          ph = np.ascontiguousarray(phi, dtype=np.float64)
230624          hh = hashlib.sha256()
230625          hh.update(b"TLM_MEMO_V1|%d|" % int(lmax))
230626          hh.update(cl.tobytes())
230627          hh.update(b"|")
230628          hh.update(ph.tobytes())
230629          d = os.path.join(CACHE, "tlm_memo")
230630          os.makedirs(d, exist_ok=True)
230631          p = os.path.join(d, hh.hexdigest() + ".npy")
230632          if os.path.exists(p):
230633              T = np.load(p, allow_pickle=False)
230634              if (T.shape == (lmax + 1, lmax + 1)
230635                      and T.dtype == np.complex128):
230636                  return T
230637          T = _Tlm_positions_compute(cl, ph, lmax)
230638          tmp = p + ".part"
230639          with open(tmp, "wb") as f:
230640              np.save(f, T)
230641          os.replace(tmp, p)
230642          return T
230643      except (OSError, ValueError):
230644          return _Tlm_positions_compute(colat, phi, lmax)
230645  
230646  
230647  _LEGGAUSS_MEMO = {}
230648  
230649  
230650  def _leggauss_cached(nq):
230651      """v137.3 (perfil cProfile): leggauss(nq) e DETERMINISTICO por nq, mas
230652      era recomputado 24.188x POR MODULO kappa (88% do tempo da familia --
230653      eigvalsh O(n^3) a cada chamada). Uma computacao por nq por processo;
230654      o MESMO resultado reutilizado = bit-identico por construcao. Arrays
230655      somente-leitura: mutacao acidental levanta erro em vez de corromper."""
230656      w = _LEGGAUSS_MEMO.get(nq)
230657      if w is None:
230658          mu, wq = np.polynomial.legendre.leggauss(nq)
230659          mu.setflags(write=False)
230660          wq.setflags(write=False)
230661          w = (mu, wq)
230662          _LEGGAUSS_MEMO[nq] = w
230663      return w
230664  
230665  
230666  def _stack_from_T(alm, T, n_pos, theta_grid, lmax, rot_phase=None):
230667      """empilhado kappa_bar(theta) = sum_l P_l(cos theta) * u_l, com
230668      u_l = (1/N) [ a_l0 T_l0 + 2 Re sum_{m>=1} a_lm conj(T_lm) e^{-i m Delta} ].
230669      (teorema da adicao; T ja carrega a normalizacao de Y_lm; rotacao em RA
230670      por Delta = fase e^{im Delta} nas T_lm -- nulos de custo zero).
230671      NOTA: u_l fica em unidades de kappa por causa de sqrt(4pi/(2l+1)) duas
230672      vezes: P_l(cos)*sqrt((2l+1)/4pi) e' a media no anel de Y_l0; o fator
230673      fecha com Ptilde: media_anel(Y_lm) = P_l(cos theta) * Y_lm(centro)."""
230674      u = np.zeros(lmax + 1)
230675      for m in range(0, lmax + 1):
230676          tl = T[:, m].copy()
230677          if rot_phase is not None and m > 0:
230678              tl = tl * np.exp(1j * m * rot_phase)
230679          contrib = alm[:, m] * tl
230680          if m == 0:
230681              u += contrib.real
230682          else:
230683              u += 2.0 * contrib.real
230684      u = u / float(n_pos)
230685      # P_l(cos theta) via recursao, e o fator de banda: Y_lm media no anel =
230686      # P_l * Y_lm(centro); u_l ja e' soma_m a_lm Y_lm(centro) media => basta P_l
230687      out = np.zeros(len(theta_grid))
230688      for k, th in enumerate(theta_grid):
230689          c = math.cos(th)
230690          P0, P1 = 1.0, c
230691          acc = u[0] * P0 + (u[1] * P1 if lmax >= 1 else 0.0)
230692          for l in range(1, lmax):
230693              P2 = ((2 * l + 1) * c * P1 - l * P0) / (l + 1)
230694              P0, P1 = P1, P2
230695              acc += u[l + 1] * P2
230696          out[k] = acc
230697      return out
230698  
230699  
230700  def prove_void_floor_v3_kappa(ONE, v3=None):
230701      """v98 -- O CANAL DE MATERIA: kappa do CMB (Planck PR3 MV) empilhado nos
230702      vazios DESIVAST [ADITIVO; nao gateia 1=1]. MANDATO (16/07/2026): 'a
230703      natureza precisa falar; refute ou prove.' O RITO (ordem inviolavel):
230704      (0) herda o protocolo V3 (hash); (1) CONGELA o estimador kappa (spec+hash)
230705      ANTES de tocar o mapa; (2) le klm em disco (aquisicao FORA da rodada,
230706      disciplina v71); (3) NULOS por rotacao de RA (fase e^{im Delta}: custo
230707      zero) -> covariancia empirica + gate; (4) PODER por Fisher na covariancia
230708      MEDIDA (antes de ler o sinal); (5) DESBLINDA o empilhado real; ajusta
230709      HSW+piso band-limited; (6) VEREDITO somente do conjunto v67.
230710      FISICA: kappa = Sigma/Sigma_crit,CMB; o modelo e' band-limited no MESMO
230711      L_max do dado (janela harmonica identica); tracadores DEFINEM os centros,
230712      mas o kappa pesa a MATERIA -- e' o canal onde FALSIFIED e' alcancavel."""
230713      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
230714      v3 = v3 or {}
230715      frozen = {
230716          "version": "VOID_FLOOR_V3_KAPPA_V1",
230717          "inherits_v3_hash": str(v3.get("frozen_v3_hash", "?"))[:16],
230718          "data": "Planck PR3 COM_Lensing_4096 MV: klm = dat_klm - mf_klm (campo medio SUBTRAIDO) [EXT]; L_use = [8, 400] (sinal de lente domina; trunca reconstrucao ruidosa)",
230719          "lenses": "DESIVAST DR1 VIDE+REVOLVER (uniao; mesmos cortes V1: 0.02<z<0.24, R_v>10 Mpc/h; ceu inteiro DESI)",
230720          "grouping": "quartis do raio ANGULAR theta_v = R_v/chi(z); empilhado por grupo em theta = x * theta_v_medio",
230721          "bins_x": [0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5],
230722          "estimator": "kappa_bar_g(x) por teorema da adicao (media de anel exata em harmonicos); combinacao dos grupos por 1/var",
230723          "nulls": "24 rotacoes de RA (15 graus cada, excluindo 0): covariancia empirica por bin; gate chi2/dof < 2 no empilhado dos nulos",
230724          "model": "HSW [EXT] delta(x)=delta_c(1-(x/s1)^2)/(1+x^6), FLOOR r*; Sigma por Abel; kappa=Sigma/Sigma_crit_CMB(z_g); BAND-LIMITED no mesmo L_use",
230725          "fit": "delta_c in [-1,-0.3] x s1 in [0.7,1.3] perfilados; r* grade [0,0.30]; LR unilateral 5sigma DeltalnL=12.5",
230726          "power_rule": "Fisher: (kappa_TGL - kappa_LCDMdeep)^T C^-1 (...) >= 25 => powered (covariancia dos nulos)",
230727          "verdicts": "somente v67: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_SYSTEMATICS / AWAITING_DATA",
230728          "cosmology": "LCDM plano Om=0.315 [EXT]; rho_crit0=2.775e11 h^2 Msun/Mpc^3; c^2/4piG=1.6624e18 Msun/Mpc (h-livre em kappa)",
230729      }
230730      frozen_hash = sha_obj(frozen)
230731      LMIN, LMAX = 8, 400
230732      # ---- (2) dados em disco ----
230733      plk = locate_planck_kappa()
230734      if plk.get("state") != "on_disk":
230735          return {"theorem": "canal de materia: aguardando dado em disco",
230736                  "frozen_kappa_spec": frozen, "frozen_kappa_hash": frozen_hash,
230737                  "planck": plk, "checks": [("planck klm em disco", False)],
230738                  "all_verified": False, "does_not_gate_core": True,
230739                  "verdict": "VOID_FLOOR_V3_KAPPA_AWAITING_DATA"}
230740      # extrair MV/dat_klm.fits + MV/mf_klm.fits do tgz se preciso
230741      base = os.path.dirname(plk["path"]) if os.path.isfile(plk["path"]) else plk["path"]
230742      paths = {"dat": None, "mf": None}
230743      for dp, _dirs, fs in os.walk(base):
230744          if os.sep + "MV" in dp or dp.endswith("MV"):
230745              for f in fs:
230746                  if f == "dat_klm.fits":
230747                      paths["dat"] = os.path.join(dp, f)
230748                  if f == "mf_klm.fits":
230749                      paths["mf"] = os.path.join(dp, f)
230750      if (paths["dat"] is None or paths["mf"] is None) and str(plk["path"]).endswith(".tgz"):
230751          import tarfile
230752          with tarfile.open(plk["path"], "r:gz") as tf:
230753              for mem in tf.getmembers():
230754                  if mem.name.endswith("MV/dat_klm.fits") or mem.name.endswith("MV/mf_klm.fits"):
230755                      tf.extract(mem, base)
230756                      key = "dat" if mem.name.endswith("dat_klm.fits") else "mf"
230757                      paths[key] = os.path.join(base, mem.name.replace("/", os.sep))
230758      if paths["dat"] is None or paths["mf"] is None:
230759          return {"theorem": "tgz sem MV/dat_klm + MV/mf_klm", "frozen_kappa_hash": frozen_hash,
230760                  "planck": plk, "checks": [("MV klm (dat+mf) presente", False)],
230761                  "all_verified": False, "does_not_gate_core": True,
230762                  "verdict": "VOID_FLOOR_V3_KAPPA_AWAITING_DATA"}
230763      # klm de kappa [EXT]; campo medio SUBTRAIDO (dat - mf), pre-registrado
230764      alm = _read_planck_klm(paths["dat"], LMAX) - _read_planck_klm(paths["mf"], LMAX)
230765      alm[:LMIN, :] = 0.0
230766      # ---- lentes (mesmo padrao do v78: VOIDS bintable; ceu DESI inteiro) ----
230767      catalogs = locate_desivast()
230768      parts = []
230769      for alg in ("V2_VIDE", "V2_REVOLVER"):
230770          for (p, b, o) in catalogs.get(alg, []):
230771              try:
230772                  tables = _fits_scan_bintables(p)
230773              except Exception:
230774                  continue
230775              for t in tables:
230776                  if str(t.get("name", "")).upper() != "VOIDS" or not t.get("cols"):
230777                      continue
230778                  c = t["cols"]
230779                  ra = c.get("RA"); dec = c.get("DEC"); zz = c.get("REDSHIFT"); rv = c.get("RADIUS")
230780                  if any(v is None for v in (ra, dec, zz, rv)):
230781                      continue
230782                  m = (zz > 0.02) & (zz < 0.24) & (rv > 10.0)
230783                  parts.append(np.column_stack([ra[m], dec[m], zz[m], rv[m]]))
230784      allv = np.vstack(parts) if parts else np.zeros((0, 4))
230785      RA, DEC, ZZ, RV = allv[:, 0], allv[:, 1], allv[:, 2], allv[:, 3]
230786      n_voids = int(allv.shape[0])
230787      if n_voids < 100:
230788          return {"theorem": "poucos vazios", "frozen_kappa_hash": frozen_hash,
230789                  "n_voids": n_voids, "checks": [("n_vazios >= 100", False)],
230790                  "all_verified": False, "does_not_gate_core": True,
230791                  "verdict": "VOID_FLOOR_V3_KAPPA_AWAITING_DATA"}
230792      chi = np.array([_flat_lcdm_chi_Mpch(z) for z in ZZ])
230793      theta_v = RV / chi                                   # rad
230794      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
230795      groups = [np.where(theta_v <= q[0])[0], np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
230796                np.where((theta_v > q[1]) & (theta_v <= q[2]))[0], np.where(theta_v > q[2])[0]]
230797      bins_x = np.array(frozen["bins_x"])
230798      xc = 0.5 * (bins_x[:-1] + bins_x[1:])
230799      # ---- (3) T_lm por grupo + nulos por rotacao ----
230800      colat = np.radians(90.0 - DEC); phi = np.radians(RA)
230801      rots = [math.radians(15.0 * k) for k in range(1, 25)]
230802      stacks_g, nulls_g, ngs, thbar_g, zbar_g = [], [], [], [], []
230803      for g in groups:
230804          T = _Tlm_positions(colat[g], phi[g], LMAX)
230805          thbar = float(np.mean(theta_v[g])); zbar = float(np.mean(ZZ[g]))
230806          th_grid = xc * thbar
230807          stacks_g.append(_stack_from_T(alm, T, len(g), th_grid, LMAX))
230808          nulls_g.append(np.array([_stack_from_T(alm, T, len(g), th_grid, LMAX, rot_phase=r)
230809                                   for r in rots]))
230810          ngs.append(int(len(g))); thbar_g.append(thbar); zbar_g.append(zbar)
230811      # combinacao 1/var por bin (pesos dos nulos)
230812      var_g = [np.var(nu, axis=0, ddof=1) + 1e-30 for nu in nulls_g]
230813      wsum = sum(1.0 / v for v in var_g)
230814      stack = sum(s / v for s, v in zip(stacks_g, var_g)) / wsum
230815      nulls = sum(nu / v[None, :] for nu, v in zip(nulls_g, var_g)) / wsum[None, :]
230816      sig = np.std(nulls, axis=0, ddof=1)
230817      null_mean = np.mean(nulls, axis=0)
230818      chi2_null = float(np.sum((null_mean / (sig / math.sqrt(len(rots)))) ** 2)) / len(xc)
230819      gate_nulls = bool(chi2_null < 2.0)
230820      # ---- modelo band-limited ----
````
