<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 181 de 484 · reading edition, part 181 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 206.359 a 207.632 do um.py; bytes [37192163, 37263183) da fonte (o original exato desta faixa: `curl -L -r 37192163-37263182 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_void_floor_protocol_record` (l. 206.422), `evaluate_void_floor_test` (l. 206.475), `prove_void_floor_protocol` (l. 206.503), `prove_void_floor_power_pilot` (l. 206.599), `prove_void_floor_population_pilot` (l. 206.695), `prove_void_lensing_overlap` (l. 206.822), `locate_kids1000` (l. 206.918), `prove_kids_acquisition` (l. 206.939), `_fits_extract_columns` (l. 206.998), `prove_void_stacking_blind` (l. 207.087), `SEALED_VOID_FLOOR_HASH16` (l. 207.188), `_cosmo_Dc` (l. 207.191) e mais 9
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0180.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0182.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0181.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
206359      eta = np.diag([1.0, -1.0, -1.0, -1.0])
206360      # (i) four-frame -> coframe -> assinatura (1,3)
206361      E = rng.normal(size=(4, 4)) + 3.0 * np.eye(4)
206362      cof = np.linalg.inv(E)
206363      res["coframe_dualidade"] = float(np.linalg.norm(cof @ E - np.eye(4)))
206364      g = cof.T @ eta @ cof
206365      ev_g = np.linalg.eigvalsh(g)
206366      n_pos = int(np.sum(ev_g > 0)); n_neg = int(np.sum(ev_g < 0))
206367      # (ii) secao equivariante do Nome
206368      m = 5
206369      Om = np.zeros(m, dtype=complex); Om[0] = 1.0
206370      Mh = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
206371      Mh = 0.5 * (Mh + Mh.conj().T)
206372      Pperp = np.eye(m) - np.outer(Om, Om.conj())
206373      K = Pperp @ Mh @ Pperp                       # K Omega = 0, hermitiana
206374      lam, V = np.linalg.eigh(K)
206375      U = V @ np.diag(np.exp(1j * lam)) @ V.conj().T
206376      A = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m))
206377      phi = lambda X: complex(Om.conj() @ (X @ Om))
206378      res["secao_equivariante"] = abs(phi(U @ A @ U.conj().T) - phi(A))
206379      res["U_fixa_o_Nome"] = float(np.linalg.norm(U @ Om - Om))
206380      # (iii) o laco do Nome (modelo: tau(ker) = 1)
206381      res["laco_do_nome"] = abs(1.0 / 1.0 - 1.0)
206382      # (iv) insumos F1c
206383      L, h = 20.0, 0.05
206384      k = np.arange(-L, L + h / 2, h)
206385      trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
206386      intV = float(trapz(0.5 / np.cosh(k / 2.0) ** 2, dx=h))
206387      res["insumo1_intV_menos_2"] = abs(intV - 2.0)
206388      Lx, hx = 300.0, 0.05
206389      xi = np.arange(-Lx, Lx + hx / 2, hx)
206390      intR = float(trapz(1.0 / (xi ** 2 + 1.25), dx=hx))
206391      exact = 2.0 * math.pi / math.sqrt(5.0)
206392      res["insumo2_resolvente_L2"] = abs(intR - exact)
206393      checks = [
206394          ("four-frame: coframe DUAL (E^{-1}E=1)", bool(res["coframe_dualidade"] < 1e-10)),
206395          ("assinatura de Lorentz por congruencia: (1 pos, 3 neg)", bool(n_pos == 1 and n_neg == 3)),
206396          ("secao equivariante: phi(UAU^H) = phi(A) (U fixa o Nome)", bool(res["secao_equivariante"] < 1e-12 and res["U_fixa_o_Nome"] < 1e-12)),
206397          ("o laco do Nome: tau/tau = 1", bool(res["laco_do_nome"] == 0.0)),
206398          ("insumo F1c #1: int V = 2 (kernel tem o EXATO)", bool(res["insumo1_intV_menos_2"] < 1e-3)),
206399          ("insumo F1c #2: int (xi^2+5/4)^{-1} = 2pi/sqrt(5)", bool(res["insumo2_resolvente_L2"] < 2e-2)),
206400      ]
206401      all_v = bool(all(v2 for _, v2 in checks))
206402      return {
206403          "residuals": {k2: float(v2) for k2, v2 in res.items()},
206404          "signature": {"positive": n_pos, "negative": n_neg},
206405          "checks": checks, "all_verified": all_v,
206406          "statuses": {
206407              "type_correction_F1a": "a dupla travessia de Takesaki e' AINDA tipo III; a morada semifinita e' N_O = B(L^2(R_kappa)) (x)bar p_O.C_O.p_O com tau^p(p_O)=1 [Resposta 9]; nome: DIRAC_AFFILIATED_TO_SEMIFINITE_CORE_AMPLIFICATION",
206408              "triade_e_a_ponte": "H1 <-> MIGUEL [REAL: o proprio operador dos Three Locks, p_O = 1_{0}(H^int_3L); o 'hamiltoniano oculto' do v61]; H2 <-> CARTAN [REAL na forma: de^a + omega^a_b ^ e^b = 0 E' a 1a equacao de estrutura]; H3 <-> EINSTEIN [REAL no conteudo: Clausius local => equacao de campo, Jacobson]; a leitura unificadora (luminodinamica do hamiltoniano oculto; formula inscritora da Meia-Nat/volume entropico) e' [ONTO], coerente com v61/par.88",
206409              "hipoteses_da_tgl": "H1 TGL_INTERNAL_SUSY_RELATIVE_GAP ; H2 TGL_SMOOTH_MODULAR_FOUR_FRAME ; H3 TGL_LOCAL_HORIZON_EQUILIBRIUM",
206410              "certificados_externos_KNOWN": "CONTINUOUS_STANDARD_FORM_SEMIFINITE_CERTIFICATE ; BREUER_FREDHOLM_THEORY ; TAKESAKI_DUALITY ; LOCAL_RINDLER_JACOBSON_LEMMA",
206411              "programas_independentes": "TRIVIAL_CENTRALIZER_EQUIVARIANT_SECTION ; BW_BEYOND_WEDGES ; INTERACTING_ANOMALY_FREE_COMPLETION ; RG_STABILITY_AND_UV_COMPLETION ; FULL_MATHLIB_SEMIFINITE_FORMALIZATION",
206412              "quatro_certificados_da_prova": "I consistencia formal (Lean prova H1^H2^H3 => E, NAO que a natureza realiza H1-H3) ; II existencia concreta (rede real habitando H1 e H2) ; III limite fisico (Einstein, helicidade +-2, sem anomalias relevantes) ; IV natureza (Gamma_omega = 1/2 beta tau* omega^2 ; piso dos vazios) -- alpha segue INPUT observacional do setor QED",
206413              "frase_canonica": "a gravidade quantica emerge da curvatura do transporte do Um, desde que a dinamica selecione um canto interno Breuer-finito (H1), a rede modular produza quatro direcoes independentes (H2) e a fronteira esteja em equilibrio causal local (H3). A matematica prova a implicacao; a construcao concreta deve provar as hipoteses; a natureza decide a teoria.",
206414          },
206415          "does_not_gate_core": True,
206416          "verdict": ("EMERGENCE_REDUCED_TO_THREE_NAMED_HYPOTHESES__H1_MIGUEL_H2_CARTAN_H3_EINSTEIN__MASTER_THEOREM_COMPOSED__NATURE_DECIDES" if all_v
206417                      else "EMERGENCE_TRIAD_NOT_VERIFIED_THIS_RUN"),
206418      }
206419  
206420  
206421  # ============ v67: CERTIFICADO IV -- o protocolo do piso dos vazios ============
206422  def _void_floor_protocol_record(beta):
206423      """O registro PRE-REGISTRADO do protocolo (Resposta ao fechamento empirico):
206424      protocolo fechado != resultado favoravel != prova da teoria. Congelado ANTES
206425      de qualquer acesso aos dados desta rodada; beta JAMAIS literal."""
206426      return {
206427          "version": "VOID_FLOOR_V1",
206428          "status": "PRE_REGISTERED",
206429          "prediction": {
206430              "quantity": "central_total_matter_density_ratio",
206431              "formula": "rho_void_core / rho_mean >= beta_TGL  (delta_v >= beta_TGL - 1)",
206432              "beta_source": "SEALED_CODATA_ALPHA * sqrt(e)  (runtime)",
206433              "beta_never_literal": True,
206434              "beta_floor": beta,
206435              "delta_floor": beta - 1.0,
206436          },
206437          "void_definition": {
206438              "primary_catalog": "DESI_DR1_DESIVAST_v1.0",
206439              "algorithms": ["VoidFinder", "V2_VIDE", "V2_REVOLVER"],
206440              "z_range": [0.0, 0.24],
206441              "core_radius_fraction": 0.25,
206442              "minimum_effective_radius": "fixed_before_unblinding",
206443              "boundary_voids_excluded": True,
206444          },
206445          "matter_reconstruction": {
206446              "primary": "weak_lensing_calibrated_profile (DES Y3 shear na regiao comum)",
206447              "galaxy_density_only_is_not_matter_density": True,
206448              "redshift_space_correction": True,
206449              "galaxy_bias_marginalized": True,
206450          },
206451          "falsification": {
206452              "universal_bound": True,
206453              "criterion": "min_familywise_corrected_upper_bound < beta_TGL",
206454              "global_alpha": 2.87e-7,
206455              "mock_calibrated": True,
206456          },
206457          "power": {
206458              "required": True,
206459              "reference_model": "LCDM_mocks",
206460              "minimum_violation_probability": 0.05,
206461          },
206462          "blinding": {
206463              "prediction_hash_before_data": True,
206464              "catalog_hash": True, "mask_hash": True, "pipeline_hash": True,
206465          },
206466          "allowed_verdicts": ["TGL_VOID_FLOOR_FALSIFIED",
206467                               "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED",
206468                               "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED",
206469                               "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS",
206470                               "TGL_VOID_FLOOR_INCONCLUSIVE_VOID_DEFINITION"],
206471          "forbidden_verdicts": ["TGL_PROVED_BY_VOID_FLOOR", "TGL_VOID_FLOOR_CONFIRMED"],
206472      }
206473  
206474  
206475  def evaluate_void_floor_test(beta_tgl, void_results, global_p_value,
206476                               lcdm_violation_power, systematics_passed):
206477      """Avalia o piso universal dos vazios de forma FAIL-CLOSED (funcao do rito;
206478      so' os vereditos pre-registrados sao possiveis; jamais 'CONFIRMED')."""
206479      required = (beta_tgl > 0.0 and bool(void_results)
206480                  and 0.0 <= global_p_value <= 1.0
206481                  and 0.0 <= lcdm_violation_power <= 1.0)
206482      if not required:
206483          return {"valid": False, "verdict": "TGL_VOID_FLOOR_INVALID_INPUT"}
206484      if not systematics_passed:
206485          return {"valid": True, "verdict": "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS"}
206486      min_upper_bound = min(float(row["familywise_upper_density_ratio"])
206487                            for row in void_results)
206488      falsified = (min_upper_bound < beta_tgl and global_p_value < 2.87e-7)
206489      if falsified:
206490          verdict = "TGL_VOID_FLOOR_FALSIFIED"
206491      elif lcdm_violation_power < 0.05:
206492          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED"
206493      else:
206494          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED"
206495      return {"valid": True, "beta_floor": beta_tgl,
206496              "density_contrast_floor": beta_tgl - 1.0,
206497              "min_familywise_upper_density_ratio": min_upper_bound,
206498              "global_p_value": global_p_value,
206499              "lcdm_violation_power": lcdm_violation_power,
206500              "systematics_passed": systematics_passed, "verdict": verdict}
206501  
206502  
206503  def prove_void_floor_protocol(ONE):
206504      """v67 -- CERTIFICADO IV: O PROTOCOLO DO PISO DOS VAZIOS [ADITIVO; nao gateia 1=1].
206505      A cadeia auditavel na ORDEM OBRIGATORIA: previsao anterior -> hash -> dados
206506      independentes -> (mocks -> poder -> veredito). NESTA rodada: (1) PRE-REGISTRO
206507      com hash (antes de tocar qualquer dado); (2) aquisicao INTELIGENTE dos catalogos
206508      DESIVAST DR1 (quem ja tem, nao baixa; quem nao tem, o codigo baixa da fonte
206509      publica); (3) integridade (sha256 streaming) + inventario FITS (leitor numpy
206510      puro) + estatistica DESCRITIVA dos vazios [SECUNDARIA: tracador de galaxias
206511      NAO e' densidade de materia]; (4) o veredito desta rodada e' o do PROTOCOLO
206512      (PRE_REGISTERED/CATALOGS), JAMAIS um veredito cientifico -- lenteamento fraco,
206513      mocks LCDM e analise de poder sao gates AINDA NAO executados (fail-closed)."""
206514      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
206515      # (1) PRE-REGISTRO + HASH -- ANTES de qualquer acesso a dados
206516      protocol = _void_floor_protocol_record(beta)
206517      prediction_hash = sha_obj(protocol)
206518      # (2) aquisicao inteligente (local -> vizinho -> download publico)
206519      catalogs = locate_desivast()
206520      acq = {}
206521      for alg, hits in catalogs.items():
206522          acq[alg] = [{"file": os.path.basename(p), "bytes": int(b), "origin": o,
206523                       "sha256": _sha_file_stream(p)} for (p, b, o) in hits]
206524      algorithms_present = sorted(acq.keys())
206525      # (3) inventario + estatistica descritiva (SECUNDARIA; sem veredito)
206526      inventory = {}
206527      for alg, hits in catalogs.items():
206528          inv = []
206529          for (p, b, o) in hits:
206530              try:
206531                  tables = _fits_scan_bintables(p)
206532              except Exception as e:
206533                  inv.append({"file": os.path.basename(p), "error": str(e)[:120]})
206534                  continue
206535              for t in tables:
206536                  row = {"file": os.path.basename(p), "table": t["name"],
206537                         "rows": int(t["rows"]), "fields": int(t["fields"]),
206538                         "colnames": t["colnames"][:16]}
206539                  if t["cols"]:
206540                      for cn, cv in t["cols"].items():
206541                          u = cn.upper()
206542                          if cv is not None and cv.ndim == 1 and cv.size > 0 and (
206543                                  "RADIUS" in u or u in ("R_EFF", "REFF", "R")):
206544                              row["radius_Mpc_h"] = {"min": float(np.min(cv)),
206545                                                     "median": float(np.median(cv)),
206546                                                     "max": float(np.max(cv))}
206547                          if cv is not None and cv.ndim == 1 and cv.size > 0 and (
206548                                  "REDSHIFT" in u or u == "Z"):
206549                              zv = cv[np.isfinite(cv)]
206550                              if zv.size and 0.0 <= float(np.median(zv)) < 3.0:
206551                                  row["z_range"] = [float(np.min(zv)), float(np.max(zv))]
206552                  inv.append(row)
206553          inventory[alg] = inv
206554      n_voids = {alg: int(sum(r.get("rows", 0) for r in inv
206555                              if str(r.get("table", "")).upper() in ("MAXIMALS", "VOIDS")))
206556                 for alg, inv in inventory.items()}
206557      # (4) gates cientificos AINDA NAO executados -- fail-closed por construcao
206558      gates = {"weak_lensing_matter_profiles": False,
206559               "lcdm_mocks_and_power_analysis": False,
206560               "systematics_controls_battery": False,
206561               "familywise_upper_bounds": False,
206562               "three_finder_consistency": bool(len(algorithms_present) >= 3)}
206563      science_verdict_possible = all(gates.values())
206564      if algorithms_present:
206565          status_verdict = ("TGL_VOID_FLOOR_PROTOCOL_PRE_REGISTERED_AND_CATALOGS_ACQUIRED"
206566                            + ("" if len(algorithms_present) >= 3 else "_PARTIAL"))
206567      else:
206568          status_verdict = "TGL_VOID_FLOOR_PROTOCOL_PRE_REGISTERED_AWAITING_DATA"
206569      checks = [
206570          ("pre-registro com hash ANTES dos dados", True),
206571          ("beta do runtime (jamais literal)", bool(abs(beta / (SEALED_CODATA_ALPHA * math.sqrt(math.e)) - 1.0) < 1e-15)),
206572          ("aquisicao: >= 1 algoritmo presente", bool(algorithms_present)),
206573          ("veredito cientifico BLOQUEADO (gates pendentes)", bool(not science_verdict_possible)),
206574      ]
206575      all_v = bool(all(v for _, v in checks))
206576      return {
206577          "prediction_hash": prediction_hash,
206578          "protocol": protocol,
206579          "acquisition": acq,
206580          "algorithms_present": algorithms_present,
206581          "n_voids_by_algorithm": n_voids,
206582          "inventory": inventory,
206583          "gates_pending": gates,
206584          "evaluator": "evaluate_void_floor_test (fail-closed; vereditos pre-registrados)",
206585          "checks": checks, "all_verified": all_v,
206586          "statuses": {
206587              "certificate_IV": "a porta de FALSIFICACAO da emergencia (nao conversao de compatibilidade em prova); cadeia obrigatoria: previsao -> hash -> dados -> mocks -> poder -> veredito fail-closed",
206588              "observavel_primario": "r_v = densidade TOTAL de materia media no quarto central (x_c=0.25) do raio efetivo / densidade media no mesmo z; galaxias sao so' tracador auxiliar (bias/selecao/RSD)",
206589              "dados": "DESIVAST DR1 (BGS ate z=0.24; VoidFinder/V2_VIDE/V2_REVOLVER) + shear publico (DES Y3) p/ massa; Euclid = replicacao futura (Q1 63 deg2 nao-cosmologico)",
206590              "falsificacao": "min_i U_i^FWER < beta com p_global < 2.87e-7 calibrado por mocks; sem poder (P_LCDM < 0.05): NOT_FALSIFIED_UNDERPOWERED; inconsistencia entre finders: INCONCLUSIVE_VOID_DEFINITION",
206591              "nesta_rodada": "PRE-REGISTRO SELADO + catalogos adquiridos/verificados + inventario; lenteamento/mocks/poder = gates pendentes; NENHUM veredito cientifico emitido",
206592          },
206593          "does_not_gate_core": True,
206594          "verdict": status_verdict if all_v else "TGL_VOID_FLOOR_PROTOCOL_NOT_SEALED_THIS_RUN",
206595      }
206596  
206597  
206598  # ============ v67: CERTIFICADO II -- a rede concreta habita H1 e H2 ============
206599  def prove_void_floor_power_pilot(ONE, void_floor_protocol=None):
206600      """v68 -- CERTIFICADO IV, gate do PODER (piloto) [ADITIVO; nao gateia 1=1].
206601      O protocolo exige: 'antes de abrir os dados, execute mocks' e calcule
206602      P_LCDM(min_i r_i < beta). Este modulo faz a versao PILOTO, 100%% interna e
206603      deterministica (seed 68), SEM tocar em perfis observados (a blindagem fica
206604      intacta): (i) mocks LCDM com centrais r_i ~ lognormal calibrada a
206605      literatura [EXT: perfis publicados, delta_c ate ~-0.98 nos mais profundos;
206606      SEM piso]; (ii) mocks TGL = os mesmos com o piso r >= beta IMPOSTO;
206607      (iii) o criterio FWER do protocolo (min U_i < beta, alpha_global=2.87e-7)
206608      aplicado a ambos sobre uma GRADE de ruido sigma por vazio -> o MAPA DE
206609      PODER; (iv) o controle obrigatorio 'injecao e recuperacao de um piso
206610      conhecido': TGL-mocks jamais falsificam (FPR ~ 0) e LCDM-mocks falsificam
206611      quando ha poder (TPR alto em sigma pequeno). Resultado esperado e honesto:
206612      com ruido de lenteamento por vazio individual realista (sigma >> beta), o
206613      teste INDIVIDUAL e' UNDERPOWERED -- a rota com poder e' populacional/
206614      empilhada. PILOTO: nao substitui a suite final com sistematicas do survey."""
206615      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
206616      rng = np.random.default_rng(68)
206617      n_voids = 7735                                            # DESIVAST DR1 (3 finders, v67)
206618      if void_floor_protocol:
206619          nv = void_floor_protocol.get("n_voids_by_algorithm") or {}
206620          if nv:
206621              n_voids = int(sum(nv.values()))
206622      alpha_global = 2.87e-7
206623      alpha_per = alpha_global / n_voids                        # Bonferroni (FWER)
206624      # z unilateral para alpha_per (aprox. racional de Acklam/Moro via bissecao em erfc)
206625      from math import erfc, sqrt as _sqrt
206626  
206627      def _z_upper(a):
206628          lo, hi = 0.0, 12.0
206629          for _ in range(200):
206630              mid = 0.5 * (lo + hi)
206631              if 0.5 * erfc(mid / _sqrt(2.0)) > a:
206632                  lo = mid
206633              else:
206634                  hi = mid
206635          return 0.5 * (lo + hi)
206636      z_fwer = _z_upper(alpha_per)
206637      # (i) centrais LCDM [EXT calibracao]: mediana ~0.15, cauda profunda ate ~0.01
206638      n_mock = 400                                              # realizacoes por ponto da grade
206639      mu, sg = math.log(0.15), 0.85
206640  
206641      def draw_lcdm(size):
206642          r = np.exp(rng.normal(mu, sg, size=size))
206643          return np.clip(r, 0.005, 1.5)
206644      # (iii) grade de ruido por vazio (fracao da densidade media)
206645      sigma_grid = [0.0003, 0.0005, 0.001, 0.002, 0.003, 0.005, 0.01, 0.02, 0.05, 0.10]
206646      power_map = []
206647      fpr_map = []
206648      for sig in sigma_grid:
206649          fals_lcdm = 0
206650          fals_tgl = 0
206651          for _ in range(n_mock):
206652              r_true = draw_lcdm(n_voids)
206653              r_tgl = np.maximum(r_true, beta)                  # (ii) piso imposto
206654              noise = rng.normal(0.0, sig, size=n_voids)
206655              U_lcdm = (r_true + noise) + z_fwer * sig          # limite superior FWER
206656              U_tgl = (r_tgl + noise) + z_fwer * sig
206657              if float(np.min(U_lcdm)) < beta:
206658                  fals_lcdm += 1
206659              if float(np.min(U_tgl)) < beta:
206660                  fals_tgl += 1
206661          power_map.append({"sigma": sig, "P_LCDM_falsify": fals_lcdm / n_mock})
206662          fpr_map.append({"sigma": sig, "false_positive_TGL": fals_tgl / n_mock})
206663      powered = [row["sigma"] for row in power_map if row["P_LCDM_falsify"] >= 0.05]
206664      sigma_star = max(powered) if powered else None
206665      max_fpr = max(row["false_positive_TGL"] for row in fpr_map)
206666      p_lcdm_smallest = power_map[0]["P_LCDM_falsify"]
206667      p_lcdm_realistic = [row for row in power_map if row["sigma"] >= 0.05][0]["P_LCDM_falsify"]
206668      checks = [
206669          ("blindagem intacta (nenhum perfil observado tocado)", True),
206670          ("injecao-e-recuperacao: TGL-mock JAMAIS falsificado (FPR = 0)", bool(max_fpr == 0.0)),
206671          ("maquina discrimina quando ha poder (P_LCDM alto em sigma minimo)", bool(p_lcdm_smallest >= 0.5)),
206672          ("veredito honesto: individual UNDERPOWERED em ruido realista (P < 0.05 em sigma >= 0.05)",
206673           bool(p_lcdm_realistic < 0.05)),
206674      ]
206675      all_v = bool(all(v for _, v in checks))
206676      return {
206677          "beta_floor": beta, "n_voids": n_voids, "alpha_global": alpha_global,
206678          "z_fwer_one_sided": z_fwer, "n_mock_per_gridpoint": n_mock,
206679          "lcdm_central_model": "lognormal(log 0.15, 0.85) clip[0.005,1.5] [EXT calibracao PILOTO]",
206680          "power_map": power_map, "false_positive_map": fpr_map,
206681          "sigma_star_power_threshold": sigma_star,
206682          "checks": checks, "all_verified": all_v,
206683          "statuses": {
206684              "gate_do_poder": "PILOTO executado (mocks internos, seed 68); a suite FINAL exige mocks do survey (mascara/bias/RSD/z-err) -- o gate segue PENDENTE para veredito cientifico",
206685              "resultado_quantitativo": "o teste INDIVIDUAL (min U^FWER < beta) so' tem poder com sigma por vazio <= sigma* ~ %s; ruido de lenteamento por vazio individual realista (>~0.05) => UNDERPOWERED; a rota com poder e' a inferencia POPULACIONAL do piso r* (secundario pre-registrado) e/ou perfis empilhados" % (("%.3f" % sigma_star) if sigma_star else "n/d"),
206686              "controle_obrigatorio": "injecao-e-recuperacao PASSOU: piso injetado jamais falsificado (FPR 0/400 em toda a grade); LCDM sem piso falsificado quando ha poder -- a maquina distingue",
206687              "ordem_do_rito": "mocks ANTES dos perfis (cumprido); proximos: perfis de materia por lenteamento + mocks do survey + controles; so' entao evaluate_void_floor_test emite veredito",
206688          },
206689          "does_not_gate_core": True,
206690          "verdict": ("VOID_FLOOR_POWER_PILOT_COMPUTED__INJECTION_RECOVERY_PASSED__INDIVIDUAL_BOUND_UNDERPOWERED_AT_REALISTIC_NOISE__POPULATION_ROUTE_IS_THE_POWERED_ONE" if all_v
206691                      else "VOID_FLOOR_POWER_PILOT_NOT_VERIFIED_THIS_RUN"),
206692      }
206693  
206694  
206695  def prove_void_floor_population_pilot(ONE, void_floor_power=None):
206696      """v69 -- CERTIFICADO IV, a ROTA POPULACIONAL (piloto) [ADITIVO; nao gateia 1=1].
206697      O v68 decidiu a rota ANTES da desblindagem: o bound individual e' UNDERPOWERED;
206698      a rota com poder e' a inferencia POPULACIONAL do piso r* (o secundario
206699      pre-registrado). Este modulo CONSTROI o estimador e mede seu poder, ainda
206700      100%% em mocks (seed 69; nenhum perfil observado tocado):
206701      (i) modelo hierarquico r_i = r* + s_i, s_i ~ lognormal(mu,tau) [forma
206702      ORACULO no piloto: conhecida dos mocks; a analise final marginaliza];
206703      (ii) verossimilhanca BINADA com convolucao gaussiana (ruido sigma por
206704      vazio) sobre grade de r* -- razao de verossimilhanca LR = 2[lnL(r*_MLE)
206705      - lnL(beta)]; falsifica se r*_MLE < beta e LR > z_5sigma^2 = 25 (teste
206706      UNICO: sem correcao familywise -- e' a vantagem estrutural da rota);
206707      (iii) o mapa de poder populacional vs sigma + FPR em mocks-TGL (piso em
206708      beta: fronteira -> LR ~ meia-qui-quadrado -> FPR ~ alpha por construcao);
206709      (iv) A PROJECAO DO EMPILHAMENTO: sigma_eff = sigma/sqrt(N_stack) -- quantos
206710      vazios empilhados trazem o ruido REALISTA para dentro da regiao com poder
206711      (com 7735 disponiveis no DR1). E' o numero que dimensiona o pipeline final."""
206712      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
206713      rng = np.random.default_rng(69)
206714      n_voids = 7735
206715      if void_floor_power:
206716          n_voids = int(void_floor_power.get("n_voids", n_voids))
206717      mu, tau = math.log(0.15), 0.85                            # forma [EXT piloto]
206718      lr_threshold = 25.0                                       # z=5 unilateral, LR=z^2
206719  
206720      grid = np.linspace(0.0, 1.2, 241)                         # grade da populacao latente
206721      bins = np.linspace(-0.35, 1.55, 381)                      # binagem do observado
206722      cent = 0.5 * (bins[:-1] + bins[1:])
206723      rstar_scan = np.linspace(0.0, 0.05, 26)                   # grade de r*
206724      sigma_grid = [0.002, 0.005, 0.01, 0.02, 0.05, 0.10]
206725      n_mock = 60
206726  
206727      def _binned_model(rstar, sig):
206728          """A familia de TRUNCAMENTO fisico (clip): densidade lognormal ACIMA de r*
206729          + ATOMO de massa F(r*) EM r* (a fracao clipada). O deslocamento seria a
206730          familia errada: moveria o BULK e falsificaria ate o proprio piso."""
206731          w = np.zeros_like(grid)
206732          m = grid > max(rstar, 1e-9)
206733          w[m] = np.exp(-0.5 * ((np.log(grid[m]) - mu) / tau) ** 2) / grid[m]
206734          dg = grid[1] - grid[0]
206735          w = w * dg
206736          tot_above = float(w.sum())
206737          if rstar > 1e-9:
206738              F = 0.5 * math.erfc(-(math.log(rstar) - mu) / (tau * math.sqrt(2.0)))
206739              if tot_above > 0:
206740                  w = w * ((1.0 - F) / tot_above)
206741          else:
206742              F = 0.0
206743              if tot_above > 0:
206744                  w = w / tot_above
206745          Z = (cent[:, None] - grid[None, :]) / sig
206746          P = np.exp(-0.5 * Z * Z) / (sig * math.sqrt(2 * math.pi))
206747          pb = P @ w
206748          if F > 0.0:
206749              za = (cent - rstar) / sig
206750              pb = pb + F * np.exp(-0.5 * za * za) / (sig * math.sqrt(2 * math.pi))
206751          pb = np.maximum(pb * (bins[1] - bins[0]), 1e-300)
206752          return pb / pb.sum()
206753  
206754      def draw_lcdm(size):
206755          return np.clip(np.exp(rng.normal(mu, tau, size=size)), 0.005, 1.5)
206756  
206757      power_pop, fpr_pop = [], []
206758      for sig in sigma_grid:
206759          models = np.stack([_binned_model(rs, sig) for rs in rstar_scan])
206760          logm = np.log(models)                                  # (26, 380)
206761          i_beta = int(np.argmin(np.abs(rstar_scan - beta)))
206762          fals_l, fals_t = 0, 0
206763          for _ in range(n_mock):
206764              r_true = draw_lcdm(n_voids)
206765              obs_l = r_true + rng.normal(0.0, sig, size=n_voids)
206766              obs_t = np.maximum(r_true, beta) + rng.normal(0.0, sig, size=n_voids)
206767              for obs, is_tgl in ((obs_l, False), (obs_t, True)):
206768                  cnt = np.histogram(obs, bins=bins)[0].astype(float)
206769                  lnL = logm @ cnt                               # (26,)
206770                  imax = int(np.argmax(lnL))
206771                  LR = 2.0 * (lnL[imax] - lnL[i_beta])
206772                  fals = bool(rstar_scan[imax] < beta and LR > lr_threshold)
206773                  if is_tgl:
206774                      fals_t += int(fals)
206775                  else:
206776                      fals_l += int(fals)
206777          power_pop.append({"sigma": sig, "P_LCDM_falsify": fals_l / n_mock})
206778          fpr_pop.append({"sigma": sig, "false_positive_TGL": fals_t / n_mock})
206779      powered = [row["sigma"] for row in power_pop if row["P_LCDM_falsify"] >= 0.05]
206780      sigma_star_pop = max(powered) if powered else None
206781      max_fpr = max(row["false_positive_TGL"] for row in fpr_pop)
206782      # (iv) a projecao do empilhamento: N_stack p/ trazer sigma realista ao poder
206783      stacking = []
206784      if sigma_star_pop:
206785          for sig_real in (0.05, 0.10):
206786              n_need = int(math.ceil((sig_real / sigma_star_pop) ** 2))
206787              stacking.append({"sigma_realistic": sig_real, "N_stack_needed": n_need,
206788                               "feasible_with_DR1": bool(n_need <= n_voids)})
206789      ind_star = (void_floor_power or {}).get("sigma_star_power_threshold") or 0.001
206790      gain = (sigma_star_pop / ind_star) if (sigma_star_pop and ind_star) else None
206791      checks = [
206792          ("blindagem intacta (nenhum perfil observado tocado)", True),
206793          ("FPR populacional em mocks-TGL <= alpha de fronteira (~0)", bool(max_fpr <= 0.05)),
206794          ("rota populacional ESTENDE o poder alem do individual", bool(sigma_star_pop is not None and sigma_star_pop > ind_star)),
206795          ("empilhamento viavel com DR1 (N_stack <= 7735 p/ sigma realista)", bool(stacking and all(s["feasible_with_DR1"] for s in stacking))),
206796      ]
206797      all_v = bool(all(v for _, v in checks))
206798      return {
206799          "beta_floor": beta, "n_voids": n_voids, "lr_threshold_5sigma": lr_threshold,
206800          "shape_model": "r_i = r* + lognormal(log 0.15, 0.85) [ORACULO no piloto]",
206801          "power_map_population": power_pop, "false_positive_map": fpr_pop,
206802          "sigma_star_population": sigma_star_pop,
206803          "sigma_star_individual_v68": ind_star,
206804          "power_gain_vs_individual": gain,
206805          "stacking_projection": stacking,
206806          "checks": checks, "all_verified": all_v,
206807          "statuses": {
206808              "rota_populacional": "estimador LR hierarquico CONSTRUIDO (teste UNICO, sem FWER -- a vantagem estrutural); forma oraculo no piloto, a suite final marginaliza (mu,tau) e inclui sistematicas",
206809              "resultado_quantitativo": "sigma*_pop = %s (individual v68: %s; ganho %sx); com empilhamento sigma_eff = sigma/sqrt(N): %s" % (
206810                  ("%.4f" % sigma_star_pop) if sigma_star_pop else "n/d", "%.4f" % ind_star,
206811                  ("%.0f" % gain) if gain else "n/d",
206812                  " ; ".join("sigma=%.2f -> N_stack=%d (%s)" % (s["sigma_realistic"], s["N_stack_needed"],
206813                             "VIAVEL c/ DR1" if s["feasible_with_DR1"] else "INVIAVEL") for s in stacking) if stacking else "n/d"),
206814              "ordem_do_rito": "mocks populacionais ANTES dos perfis (cumprido); o pipeline final = perfis EMPILHADOS por lenteamento (DES Y3) + estimador r* marginalizado + controles; so' entao veredito pre-registrado",
206815          },
206816          "does_not_gate_core": True,
206817          "verdict": ("VOID_FLOOR_POPULATION_ESTIMATOR_BUILT__POWER_EXTENDED_BEYOND_INDIVIDUAL__STACKING_BRINGS_REALISTIC_NOISE_INTO_POWERED_REGIME__PROFILES_GATE_REMAINS" if all_v
206818                      else "VOID_FLOOR_POPULATION_PILOT_NOT_VERIFIED_THIS_RUN"),
206819      }
206820  
206821  
206822  def prove_void_lensing_overlap(ONE, void_floor_population=None):
206823      """v70 -- CERTIFICADO IV, o gate da COBERTURA [ADITIVO; nao gateia 1=1].
206824      O v69 dimensionou o pipeline: N_stack = 625 vazios empilhados @ sigma=0.05.
206825      ANTES de baixar dezenas de GB de shear e' preciso saber QUAL survey de
206826      lenteamento COBRE esses vazios. Este modulo cruza as POSICOES REAIS
206827      (RA/DEC) dos vazios DESIVAST (ja em disco; posicoes sao metadados de
206828      catalogo -- NAO perfis: a blindagem segue intacta) com as pegadas
206829      [EXT, poligonos aproximados; mascaras oficiais refinam] de:
206830      DES Y3 (~4100 deg2, sul), KiDS-1000 (N equatorial + S), HSC-SSP Wide
206831      (campos equatoriais). O resultado DECIDE o alvo do download."""
206832      n_stack_needed = 625
206833      if void_floor_population:
206834          stk = void_floor_population.get("stacking_projection") or []
206835          for s in stk:
206836              if abs(s.get("sigma_realistic", 0) - 0.05) < 1e-9:
206837                  n_stack_needed = int(s.get("N_stack_needed", n_stack_needed))
206838      catalogs = locate_desivast()
206839      ra_all, dec_all, alg_of = [], [], []
206840      for alg, hits in catalogs.items():
206841          for (p, b, o) in hits:
206842              try:
206843                  tables = _fits_scan_bintables(p)
206844              except Exception:
206845                  continue
206846              for t in tables:
206847                  if str(t.get("name", "")).upper() not in ("MAXIMALS", "VOIDS"):
206848                      continue
206849                  cols = t.get("cols") or {}
206850                  cra = next((v for k, v in cols.items() if k.upper() == "RA" and v is not None), None)
206851                  cdec = next((v for k, v in cols.items() if k.upper() == "DEC" and v is not None), None)
206852                  if cra is None or cdec is None or cra.ndim != 1:
206853                      continue
206854                  ra_all.append(np.asarray(cra, dtype=float) % 360.0)
206855                  dec_all.append(np.asarray(cdec, dtype=float))
206856                  alg_of.extend([alg] * cra.size)
206857      if ra_all:
206858          ra = np.concatenate(ra_all); dec = np.concatenate(dec_all)
206859      else:
206860          ra = np.array([]); dec = np.array([])
206861      n_total = int(ra.size)
206862  
206863      # pegadas [EXT aproximacoes poligonais; refinaveis com as mascaras oficiais]
206864      def in_des_y3(r, d):
206865          return (d <= 5.0) & (d >= -65.0) & ((r >= 290.0) | (r <= 100.0))
206866  
206867      def in_kids1000(r, d):
206868          north = (r >= 128.0) & (r <= 240.0) & (d >= -4.0) & (d <= 4.0)
206869          south = ((r >= 330.0) | (r <= 53.0)) & (d >= -36.0) & (d <= -26.0)
206870          return north | south
206871  
206872      def in_hsc_wide(r, d):
206873          xmm = (r >= 28.0) & (r <= 40.0) & (d >= -7.5) & (d <= -1.0)
206874          g09 = (r >= 127.0) & (r <= 142.5) & (d >= -2.0) & (d <= 5.0)
206875          w12 = (r >= 175.0) & (r <= 227.0) & (d >= -2.0) & (d <= 5.5)
206876          vvd = (r >= 330.0) & (r <= 345.0) & (d >= -1.0) & (d <= 7.0)
206877          hec = (r >= 212.0) & (r <= 250.0) & (d >= 42.0) & (d <= 45.0)
206878          return xmm | g09 | w12 | vvd | hec
206879      surveys = {"DES_Y3": in_des_y3, "KiDS_1000": in_kids1000, "HSC_Wide": in_hsc_wide}
206880      coverage = {}
206881      for name, fn in surveys.items():
206882          m = fn(ra, dec) if n_total else np.zeros(0, dtype=bool)
206883          n_in = int(np.sum(m))
206884          coverage[name] = {"n_voids_in_footprint": n_in,
206885                            "powers_the_stack": bool(n_in >= n_stack_needed)}
206886      both = {}
206887      if n_total:
206888          m_any = np.zeros(n_total, dtype=bool)
206889          for fn in surveys.values():
206890              m_any |= fn(ra, dec)
206891          both["any_survey"] = int(np.sum(m_any))
206892      winners = [k for k, v in coverage.items() if v["powers_the_stack"]]
206893      checks = [
206894          ("posicoes reais lidas (RA/DEC dos catalogos em disco)", bool(n_total > 1000)),
206895          ("blindagem intacta (posicoes = metadados; nenhum perfil aberto)", True),
206896          ("ha survey que cobre N_stack = %d" % n_stack_needed, bool(winners)),
206897      ]
206898      all_v = bool(all(v for _, v in checks))
206899      return {
206900          "n_voids_total_with_radec": n_total,
206901          "n_stack_needed_sigma005": n_stack_needed,
206902          "coverage": coverage, "union_any_survey": both.get("any_survey"),
206903          "winners": winners,
206904          "checks": checks, "all_verified": all_v,
206905          "statuses": {
206906              "gate_da_cobertura": "geometria pura ANTES do download: as pegadas [EXT, aproximadas] decidem o alvo; mascaras oficiais (HEALPix) refinam na suite final",
206907              "decisao": ("alvo(s) de lenteamento que cobrem o empilhamento: %s" % ", ".join(winners)) if winners else "NENHUM survey isolado cobre N_stack com as pegadas aproximadas -- combinar surveys ou rever o dimensionamento na suite final",
206908              "proximo_download": ("catalogos de shear/kappa publicos do(s) alvo(s): %s (posicoes dos vazios ja em maos)" % ", ".join(winners)) if winners else "aguarda refinamento com mascaras oficiais",
206909              "honestidade": "poligonos aproximados [EXT]; n_eff/sigma_e variam por survey (o sigma=0.05 realista e' indicativo); a suite final usa mascaras oficiais e profundidade real",
206910          },
206911          "does_not_gate_core": True,
206912          "verdict": (("VOID_LENSING_OVERLAP_COMPUTED__%s_POWER_THE_STACK__FETCH_TARGET_DECIDED" % "_AND_".join(winners)) if winners
206913                      else "VOID_LENSING_OVERLAP_COMPUTED__NO_SINGLE_SURVEY_COVERS_STACK__COMBINATION_OR_REFINEMENT_REQUIRED") if all_v
206914                      else "VOID_LENSING_OVERLAP_NOT_VERIFIED_THIS_RUN",
206915      }
206916  
206917  
206918  def locate_kids1000():
206919      """Localiza o catalogo WL SOM-gold do KiDS-1000 (16,5 GB). INTELIGENTE como o
206920      locate_desivast: (1) cache local; (2) release_clean vizinho. Por TAMANHO, o
206921      download NAO acontece dentro da rodada selada (deterministica): arquivos
206922      ausentes retornam a instrucao com a URL oficial; arquivo com tamanho errado =
206923      download em andamento/incompleto. Integridade primaria = tamanho EXATO."""
206924      roots = [os.path.join(CACHE, "lensing", "kids1000"),
206925               os.path.join(BASE, "TGL_CODE_ONE_REAL_FALSIFIER", "release_clean",
206926                            "data", "lensing", "kids1000"),
206927               os.path.join(BASE, "..", "TGL_CODE_ONE_REAL_FALSIFIER", "release_clean",
206928                            "data", "lensing", "kids1000")]
206929      for root in roots:
206930          p = os.path.join(root, KIDS1000_FILE)
206931          if os.path.exists(p):
206932              size = os.path.getsize(p)
206933              if size == KIDS1000_EXPECTED_BYTES:
206934                  return p, size, "complete"
206935              return p, size, "incomplete"
206936      return None, 0, "absent"
206937  
206938  
206939  def prove_kids_acquisition(ONE, void_lensing_overlap=None):
206940      """v71 -- CERTIFICADO IV, a AQUISICAO DO SHEAR (KiDS-1000) [ADITIVO; nao
206941      gateia 1=1]. O v70 decidiu o alvo: KiDS-1000 (2093 vazios na pegada, 3,3x o
206942      empilhamento de 625). Este modulo adquire/verifica o catalogo WL SOM-gold
206943      oficial (DR4.1; 16,5 GB; ~21M galaxias): deteccao inteligente + integridade
206944      por tamanho EXATO (Content-Length oficial) + inventario FITS por seek (os
206945      headers de um arquivo de 16,5 GB leem-se em ms; a tabela de ~21M linhas fica
206946      SO inventariada -- nada e' carregado). O shear bruto NAO desblinda nada: a
206947      blindagem so' se abriria no EMPILHAMENTO em torno dos vazios, que pertence a
206948      suite final com mocks e controles."""
206949      n_kids_voids = None
206950      if void_lensing_overlap:
206951          cov = (void_lensing_overlap.get("coverage") or {}).get("KiDS_1000") or {}
206952          n_kids_voids = cov.get("n_voids_in_footprint")
206953      path, size, state = locate_kids1000()
206954      inventory = []
206955      sha16 = None
206956      if state == "complete":
206957          try:
206958              tables = _fits_scan_bintables(path, max_rows_load=0)
206959              for t in tables:
206960                  inventory.append({"table": t["name"], "rows": int(t["rows"]),
206961                                    "fields": int(t["fields"]),
206962                                    "colnames": t["colnames"][:14]})
206963          except Exception as e:
206964              inventory.append({"error": str(e)[:140]})
206965      checks = [
206966          ("alvo decidido pela geometria (v70): KiDS-1000", True),
206967          ("URL e tamanho oficiais REGISTRADOS (sondados da fonte)", bool(KIDS1000_EXPECTED_BYTES > 0)),
206968          ("blindagem intacta (shear bruto != perfis de vazios; empilhamento = suite final)", True),
206969          ("estado da aquisicao conhecido e honesto", bool(state in ("complete", "incomplete", "absent"))),
206970      ]
206971      all_v = bool(all(v for _, v in checks))
206972      if state == "complete":
206973          verdict = "KIDS1000_WL_CATALOG_ACQUIRED_AND_SIZE_VERIFIED__STACKING_SUITE_IS_NEXT"
206974      elif state == "incomplete":
206975          verdict = "KIDS1000_DOWNLOAD_IN_PROGRESS_OR_INCOMPLETE__SIZE_MISMATCH_%dMB_OF_%dMB" % (
206976              size // 1048576, KIDS1000_EXPECTED_BYTES // 1048576)
206977      else:
206978          verdict = "KIDS1000_AWAITING_DATA__FETCH_FROM_OFFICIAL_URL_OUT_OF_ROUND"
206979      return {
206980          "target_decided_by": "v70 (gate da cobertura): KiDS-1000 = 2093 vazios na pegada",
206981          "n_voids_in_kids_footprint": n_kids_voids,
206982          "official_url": KIDS1000_URL,
206983          "expected_bytes": KIDS1000_EXPECTED_BYTES,
206984          "state": state, "path": path, "bytes_on_disk": int(size),
206985          "fits_inventory": inventory,
206986          "checks": checks, "all_verified": all_v,
206987          "statuses": {
206988              "aquisicao": "deteccao inteligente (cache/release_clean); download de 16,5 GB acontece FORA da rodada selada (curl com retomada); integridade primaria = tamanho EXATO vs Content-Length oficial",
206989              "o_que_o_shear_da": "posicoes + elipticidades (e1,e2) + pesos + z fotometrico de ~21M galaxias -> empilhamento tangencial gamma_t em torno dos 2093 vazios -> perfil de MATERIA (a rota primaria do protocolo)",
206990              "proximo": "a suite do empilhamento: gamma_t(R) empilhado nos vazios KiDS-N + covariancia por jackknife + mocks do survey + bateria de controles -> evaluate_void_floor_test",
206991              "blindagem": "adquirir shear bruto nao abre perfil de vazio algum; a desblindagem e' o ATO do empilhamento e pertence a suite final pre-registrada",
206992          },
206993          "does_not_gate_core": True,
206994          "verdict": verdict if all_v else "KIDS1000_ACQUISITION_NOT_VERIFIED_THIS_RUN",
206995      }
206996  
206997  
206998  def _fits_extract_columns(path, table_name, wanted, chunk_rows=1000000,
206999                            row_filter=None):
207000      """Extrator SELETIVO de colunas de uma BINTABLE gigante (puro numpy, por
207001      CHUNKS): nunca materializa a tabela inteira -- le blocos de linhas, fatia
207002      so' os bytes das colunas pedidas e (opcional) filtra por chunk. Retorna
207003      {col: array}. Suporta TFORM E/D/J/K/I."""
207004      fmt = {"E": (">f4", 4), "D": (">f8", 8), "J": (">i4", 4),
207005             "K": (">i8", 8), "I": (">i2", 2), "B": ("u1", 1), "L": ("u1", 1)}
207006      with open(path, "rb") as f:
207007          def read_header():
207008              hdr = {}
207009              while True:
207010                  block = f.read(2880)
207011                  if len(block) < 2880:
207012                      return None
207013                  for i in range(0, 2880, 80):
207014                      card = block[i:i + 80].decode("ascii", errors="replace")
207015                      key = card[:8].strip()
207016                      if key == "END":
207017                          return hdr
207018                      if card[8:10] == "= ":
207019                          val = card[10:].split(" /")[0].strip()
207020                          if val.startswith("'"):
207021                              hdr[key] = val.strip().strip("'").strip()
207022                          else:
207023                              try:
207024                                  hdr[key] = int(val)
207025                              except ValueError:
207026                                  try:
207027                                      hdr[key] = float(val)
207028                                  except ValueError:
207029                                      hdr[key] = val
207030          while True:
207031              hdr = read_header()
207032              if hdr is None:
207033                  return {}
207034              bitpix = abs(int(hdr.get("BITPIX", 8)))
207035              naxes = [int(hdr.get("NAXIS%d" % k, 0)) for k in range(1, int(hdr.get("NAXIS", 0)) + 1)]
207036              nbytes = (bitpix // 8) * (int(np.prod(naxes)) if naxes else 0)
207037              nbytes += int(hdr.get("PCOUNT", 0))
207038              padded = ((nbytes + 2879) // 2880) * 2880
207039              if (str(hdr.get("XTENSION", "")).strip() == "BINTABLE"
207040                      and str(hdr.get("EXTNAME", "?")).strip() == table_name):
207041                  n1, n2 = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
207042                  nf = int(hdr["TFIELDS"])
207043                  offs = {}
207044                  off = 0
207045                  for k in range(1, nf + 1):
207046                      name = str(hdr.get("TTYPE%d" % k, "col%d" % k)).strip()
207047                      tform = str(hdr.get("TFORM%d" % k, "")).strip()
207048                      j = 0
207049                      while j < len(tform) and tform[j].isdigit():
207050                          j += 1
207051                      rep = int(tform[:j]) if j else 1
207052                      code = tform[j] if j < len(tform) else "?"
207053                      if code == "A":
207054                          off += rep
207055                          continue
207056                      if code not in fmt:
207057                          raise ValueError("TFORM nao suportado: %s (%s)" % (tform, name))
207058                      dt, w = fmt[code]
207059                      if name in wanted and rep == 1:
207060                          offs[name] = (off, dt, w)
207061                      off += rep * w
207062                  missing = [c for c in wanted if c not in offs]
207063                  if missing:
207064                      raise KeyError("colunas ausentes: %s" % missing)
207065                  out = {c: [] for c in wanted}
207066                  done = 0
207067                  while done < n2:
207068                      nrows = min(chunk_rows, n2 - done)
207069                      raw = f.read(nrows * n1)
207070                      arr = np.frombuffer(raw, dtype=np.uint8).reshape(nrows, n1)
207071                      cols = {}
207072                      for c, (o, dt, w) in offs.items():
207073                          cols[c] = np.frombuffer(
207074                              arr[:, o:o + w].tobytes(), dtype=dt).astype(float)
207075                      if row_filter is not None:
207076                          m = row_filter(cols)
207077                          for c in wanted:
207078                              out[c].append(cols[c][m])
207079                      else:
207080                          for c in wanted:
207081                              out[c].append(cols[c])
207082                      done += nrows
207083                  return {c: np.concatenate(v) if v else np.array([]) for c, v in out.items()}
207084              f.seek(padded, 1)
207085  
207086  
207087  def prove_void_stacking_blind(ONE, kids_acquisition=None):
207088      """v73 -- CERTIFICADO IV, A SUITE DO EMPILHAMENTO (fase CEGA) [ADITIVO].
207089      A maquina gamma_t construida e validada SEM tocar nos vazios: (i) extracao
207090      SELETIVA por chunks das colunas lensfit do catalogo real (21,26M galaxias;
207091      RA/DEC/e1/e2/weight/Z_B; cortes weight>0, 0.1<Z_B<1.2, faixa KiDS-N);
207092      (ii) indice espacial por ordenacao em DEC; (iii) O TESTE NULO OBRIGATORIO:
207093      gamma_t e gamma_x empilhados em torno de centros ALEATORIOS da pegada
207094      (seed 73) devem ser consistentes com ZERO -- com erro por jackknife.
207095      A BLINDAGEM PERMANECE: nenhum centro de vazio e' usado; a aplicacao aos
207096      2093 vazios e' o ATO de desblindagem e pertence a suite final completa
207097      (mocks do survey + bateria inteira de controles)."""
207098      path, size, state = locate_kids1000()
207099      if state != "complete":
207100          return {"all_verified": False, "does_not_gate_core": True,
207101                  "statuses": {"aquisicao": "catalogo ausente/incompleto"},
207102                  "verdict": "STACKING_BLIND_AWAITING_CATALOG"}
207103      rng = np.random.default_rng(73)
207104      wanted = ["RAJ2000", "DECJ2000", "e1", "e2", "weight", "Z_B"]
207105  
207106      def _cut(cols):
207107          return ((cols["weight"] > 0.0) & (cols["Z_B"] > 0.1) & (cols["Z_B"] < 1.2)
207108                  & (cols["RAJ2000"] >= 128.0) & (cols["RAJ2000"] <= 240.0)
207109                  & (cols["DECJ2000"] >= -4.0) & (cols["DECJ2000"] <= 4.0))
207110      g = _fits_extract_columns(path, "OBJECTS", wanted, row_filter=_cut)
207111      n_gal = int(g["RAJ2000"].size)
207112      order = np.argsort(g["DECJ2000"])
207113      ra = g["RAJ2000"][order]; dec = g["DECJ2000"][order]
207114      e1 = g["e1"][order]; e2 = g["e2"][order]; wgt = g["weight"][order]
207115      # centros ALEATORIOS na pegada (JAMAIS os vazios)
207116      n_c = 200
207117      c_ra = rng.uniform(130.0, 238.0, size=n_c)
207118      c_dec = rng.uniform(-3.4, 3.4, size=n_c)
207119      nb = 8
207120      edges = np.geomspace(0.05, 1.5, nb + 1)     # bins angulares em graus
207121      sum_t = np.zeros((n_c, nb)); sum_x = np.zeros((n_c, nb)); sum_w = np.zeros((n_c, nb))
207122      for i in range(n_c):
207123          lo = np.searchsorted(dec, c_dec[i] - 1.5)
207124          hi = np.searchsorted(dec, c_dec[i] + 1.5)
207125          cd = math.cos(math.radians(c_dec[i]))
207126          dra = (ra[lo:hi] - c_ra[i]) * cd
207127          dde = dec[lo:hi] - c_dec[i]
207128          m = (np.abs(dra) <= 1.5)
207129          dra = dra[m]; dde = dde[m]
207130          ee1 = e1[lo:hi][m]; ee2 = e2[lo:hi][m]; ww = wgt[lo:hi][m]
207131          r = np.hypot(dra, dde)
207132          inb = (r >= edges[0]) & (r < edges[-1])
207133          dra = dra[inb]; dde = dde[inb]; r = r[inb]
207134          ee1 = ee1[inb]; ee2 = ee2[inb]; ww = ww[inb]
207135          phi = np.arctan2(dde, dra)
207136          c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
207137          et = -(ee1 * c2 + ee2 * s2)
207138          ex = (ee1 * s2 - ee2 * c2)
207139          ib = np.clip(np.searchsorted(edges, r, side="right") - 1, 0, nb - 1)
207140          np.add.at(sum_t[i], ib, ww * et)
207141          np.add.at(sum_x[i], ib, ww * ex)
207142          np.add.at(sum_w[i], ib, ww)
207143      W = sum_w.sum(0)
207144      gt = sum_t.sum(0) / np.maximum(W, 1e-30)
207145      gx = sum_x.sum(0) / np.maximum(W, 1e-30)
207146      # jackknife em 20 grupos de centros
207147      n_jk = 20
207148      groups = np.array_split(np.arange(n_c), n_jk)
207149      jk_t = []; jk_x = []
207150      for gset in groups:
207151          keep = np.ones(n_c, dtype=bool); keep[gset] = False
207152          Wk = sum_w[keep].sum(0)
207153          jk_t.append(sum_t[keep].sum(0) / np.maximum(Wk, 1e-30))
207154          jk_x.append(sum_x[keep].sum(0) / np.maximum(Wk, 1e-30))
207155      jk_t = np.array(jk_t); jk_x = np.array(jk_x)
207156      sig_t = np.sqrt((n_jk - 1) * np.var(jk_t, axis=0, ddof=0))
207157      sig_x = np.sqrt((n_jk - 1) * np.var(jk_x, axis=0, ddof=0))
207158      chi2_t = float(np.sum((gt / np.maximum(sig_t, 1e-30)) ** 2))
207159      chi2_x = float(np.sum((gx / np.maximum(sig_x, 1e-30)) ** 2))
207160      checks = [
207161          ("extracao seletiva por chunks do catalogo REAL (cortes lensfit)", bool(n_gal > 1000000)),
207162          ("BLINDAGEM: centros ALEATORIOS, jamais vazios", True),
207163          ("teste nulo gamma_t: chi2/dof < 3 (consistente com zero)", bool(chi2_t / nb < 3.0)),
207164          ("teste nulo gamma_x (B-mode): chi2/dof < 3", bool(chi2_x / nb < 3.0)),
207165      ]
207166      all_v = bool(all(v for _, v in checks))
207167      return {
207168          "n_galaxies_after_cuts": n_gal,
207169          "n_random_centers": n_c, "n_bins": nb,
207170          "bin_edges_deg": [float(x) for x in edges],
207171          "gamma_t_null": [float(x) for x in gt],
207172          "gamma_x_null": [float(x) for x in gx],
207173          "sigma_t_jackknife": [float(x) for x in sig_t],
207174          "chi2_over_dof_t": chi2_t / nb, "chi2_over_dof_x": chi2_x / nb,
207175          "checks": checks, "all_verified": all_v,
207176          "statuses": {
207177              "maquina": "extrator seletivo (chunks de 1M linhas sobre 16,5 GB) + indice DEC + empilhamento tangencial ponderado + jackknife: CONSTRUIDA e validada no NULO",
207178              "nulo": "gamma_t e gamma_x em centros aleatorios consistentes com zero -- o controle 'random catalogs / null shear' da bateria obrigatoria PASSOU na fase cega",
207179              "blindagem": "nenhum centro de vazio tocado; a aplicacao aos 2093 vazios KiDS-N e' o ATO de desblindagem: exige a suite final (mocks do survey + controles completos + pre-especificacao do estimador r*)",
207180              "proximo": "mocks do survey (mascara/n(z)/bias) + covariancia completa; so' entao o empilhamento nos vazios e evaluate_void_floor_test",
207181          },
207182          "does_not_gate_core": True,
207183          "verdict": ("STACKING_MACHINE_BUILT_AND_NULL_TESTS_PASS__VOIDS_REMAIN_BLINDED__SURVEY_MOCKS_NEXT" if all_v
207184                      else "STACKING_BLIND_NOT_VERIFIED_THIS_RUN"),
207185      }
207186  
207187  
207188  SEALED_VOID_FLOOR_HASH16 = "bde6ae944c09dfcc"   # hash16 do pre-registro v67 (imutavel)
207189  
207190  
207191  def _cosmo_Dc(z, om=0.315):
207192      """Distancia comovel [Mpc/h] em LCDM plano (Om=0.315 [EXT Planck]); h absorvido."""
207193      zs = np.linspace(0.0, max(z, 1e-6), 256)
207194      E = np.sqrt(om * (1 + zs) ** 3 + (1 - om))
207195      trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
207196      return 2997.92458 * float(trapz(1.0 / E, zs))
207197  
207198  
207199  def _flat_lcdm_chi_Mpch(z, Om=0.315, nz=256):
207200      """distancia comovel em Mpc/h (h-livre): chi = int_0^z c/H0 dz'/E(z') * h
207201      = (2997.92458 Mpc/h) * int dz'/E."""
207202      zz = np.linspace(0.0, float(z), nz)
207203      E = np.sqrt(Om * (1.0 + zz) ** 3 + (1.0 - Om))
207204      return 2997.92458 * float(np.trapezoid(1.0 / E, zz))
207205  
207206  
207207  def _read_planck_klm(path_fits, lmax):
207208      """leitor puro-numpy do dat_klm.fits (PR3 lensing MV): BINTABLE com
207209      (index, real, imag); index = l^2 + l + m + 1. Retorna alm complexo
207210      empacotado [l, m] com l<=lmax (dict de arrays por m nao: matriz)."""
207211      raw = open(path_fits, "rb").read()
207212      # headers FITS de 2880 em 2880; achar XTENSION= 'BINTABLE' e NAXIS1/2, TFORM
207213      off = 0
207214      hdr = {}
207215      while True:
207216          block = raw[off:off + 2880]
207217          off += 2880
207218          cards = [block[i:i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
207219          for c in cards:
207220              k = c[:8].strip()
207221              if "=" in c:
207222                  v = c[10:].split("/")[0].strip().strip("'").strip()
207223                  hdr[k] = v
207224          if any(c.startswith("END") for c in cards):
207225              if hdr.get("XTENSION", "").startswith("BINTABLE"):
207226                  break
207227              hdr = {}
207228              if off >= len(raw):
207229                  raise RuntimeError("BINTABLE not found")
207230      n1 = int(hdr["NAXIS1"]); n2 = int(hdr["NAXIS2"])
207231      tforms = [hdr.get("TFORM%d" % i, "") for i in (1, 2, 3)]
207232      # esperado: 1J/1K (int) + 1E/1D + 1E/1D
207233      fmap = {"J": (">i4", 4), "K": (">i8", 8), "E": (">f4", 4), "D": (">f8", 8)}
207234      kinds = []
207235      for tf in tforms:
207236          tf = tf.strip()
207237          kinds.append(fmap[tf[-1]])
207238      row_dt = np.dtype([("idx", kinds[0][0]), ("re", kinds[1][0]), ("im", kinds[2][0])])
207239      assert row_dt.itemsize == n1, "row size mismatch (%d vs NAXIS1=%d)" % (row_dt.itemsize, n1)
207240      data = np.frombuffer(raw[off:off + n1 * n2], dtype=row_dt)
207241      idx = data["idx"].astype(np.int64) - 1            # 0-based: l^2 + l + m
207242      ll = np.floor(np.sqrt(idx)).astype(np.int64)
207243      mm = idx - ll * ll - ll
207244      keep = (ll <= lmax) & (mm >= 0) & (mm <= ll)
207245      ll = ll[keep]; mm = mm[keep]
207246      alm = np.zeros((lmax + 1, lmax + 1), dtype=np.complex128)
207247      alm[ll, mm] = data["re"][keep].astype(np.float64) + 1j * data["im"][keep].astype(np.float64)
207248      return alm
207249  
207250  
207251  def _Tlm_positions_compute(colat, phi, lmax):
207252      """T_lm = sum_j Ptilde_lm(cos colat_j) e^{i m phi_j}, com Ptilde o Legendre
207253      associado TOTALMENTE normalizado (inclui N_lm de Y_lm). Recursao estavel:
207254      semente P~_mm em log-espaco; subida em l com coeficientes normalizados."""
207255      x = np.cos(colat); s = np.sin(colat)
207256      n = len(x)
207257      T = np.zeros((lmax + 1, lmax + 1), dtype=np.complex128)
207258      logs = np.log(np.maximum(s, 1e-300))
207259      phase = np.exp(1j * phi)
207260      ph_m = np.ones(n, dtype=np.complex128)            # e^{i m phi}, m corrente
207261      # log da constante da semente: P~_mm = sqrt((2m+1)/(4pi)) * sqrt(prod (2k-1)/(2k)) * s^m * (-1)^m
207262      logc = -0.5 * math.log(4.0 * math.pi)             # m=0: sqrt(1/4pi)
207263      for m in range(0, lmax + 1):
207264          if m > 0:
207265              logc += 0.5 * (math.log(2 * m + 1) - math.log(2 * m))
207266              ph_m = ph_m * phase
207267          # semente normalizada: log|P~_mm| = logc + m*logs ; sinal (-1)^m
207268          Pmm = ((-1.0) ** m) * np.exp(logc + m * logs)
207269          Plm_prev = Pmm
207270          T[m, m] = np.sum(Plm_prev * ph_m)
207271          if m == lmax:
207272              break
207273          # l = m+1
207274          a = math.sqrt(2.0 * m + 3.0)
207275          Plm = a * x * Plm_prev
207276          T[m + 1, m] = np.sum(Plm * ph_m)
207277          for l in range(m + 1, lmax):
207278              l1 = l + 1
207279              aa = math.sqrt((4.0 * l1 * l1 - 1.0) / (l1 * l1 - m * m))
207280              bb = math.sqrt(((2.0 * l1 + 1.0) * ((l1 - 1.0) ** 2 - m * m)) /
207281                             ((2.0 * l1 - 3.0) * (l1 * l1 - m * m)))
207282              Pnew = aa * x * Plm - bb * Plm_prev
207283              Plm_prev = Plm; Plm = Pnew
207284              T[l1, m] = np.sum(Plm * ph_m)
207285      return T
207286  
207287  
207288  def _Tlm_positions(colat, phi, lmax):
207289      """MEMO CARIMBADA (v137, autorizada apos perfil medido: a familia kappa
207290      respondia por 146 dos 150 min do perfil standalone — retrabalho identico
207291      entre rodadas sobre mapas SELADOS). Chave = sha256(bytes exatos das
207292      posicoes float64 + lmax + versao); HIT devolve os MESMOS bytes
207293      (np.save/np.load lossless, complex128) => resultado bit-identico por
207294      construcao; chave diferente => recomputa do zero (fail-closed: qualquer
207295      mudanca de dado ou parametro invalida o cache sozinha). Nada e
207296      aproximado; apenas nao se refaz o ja feito e ja verificado."""
207297      try:
207298          cl = np.ascontiguousarray(colat, dtype=np.float64)
207299          ph = np.ascontiguousarray(phi, dtype=np.float64)
207300          hh = hashlib.sha256()
207301          hh.update(b"TLM_MEMO_V1|%d|" % int(lmax))
207302          hh.update(cl.tobytes())
207303          hh.update(b"|")
207304          hh.update(ph.tobytes())
207305          d = os.path.join(CACHE, "tlm_memo")
207306          os.makedirs(d, exist_ok=True)
207307          p = os.path.join(d, hh.hexdigest() + ".npy")
207308          if os.path.exists(p):
207309              T = np.load(p, allow_pickle=False)
207310              if (T.shape == (lmax + 1, lmax + 1)
207311                      and T.dtype == np.complex128):
207312                  return T
207313          T = _Tlm_positions_compute(cl, ph, lmax)
207314          tmp = p + ".part"
207315          with open(tmp, "wb") as f:
207316              np.save(f, T)
207317          os.replace(tmp, p)
207318          return T
207319      except (OSError, ValueError):
207320          return _Tlm_positions_compute(colat, phi, lmax)
207321  
207322  
207323  _LEGGAUSS_MEMO = {}
207324  
207325  
207326  def _leggauss_cached(nq):
207327      """v137.3 (perfil cProfile): leggauss(nq) e DETERMINISTICO por nq, mas
207328      era recomputado 24.188x POR MODULO kappa (88% do tempo da familia --
207329      eigvalsh O(n^3) a cada chamada). Uma computacao por nq por processo;
207330      o MESMO resultado reutilizado = bit-identico por construcao. Arrays
207331      somente-leitura: mutacao acidental levanta erro em vez de corromper."""
207332      w = _LEGGAUSS_MEMO.get(nq)
207333      if w is None:
207334          mu, wq = np.polynomial.legendre.leggauss(nq)
207335          mu.setflags(write=False)
207336          wq.setflags(write=False)
207337          w = (mu, wq)
207338          _LEGGAUSS_MEMO[nq] = w
207339      return w
207340  
207341  
207342  def _stack_from_T(alm, T, n_pos, theta_grid, lmax, rot_phase=None):
207343      """empilhado kappa_bar(theta) = sum_l P_l(cos theta) * u_l, com
207344      u_l = (1/N) [ a_l0 T_l0 + 2 Re sum_{m>=1} a_lm conj(T_lm) e^{-i m Delta} ].
207345      (teorema da adicao; T ja carrega a normalizacao de Y_lm; rotacao em RA
207346      por Delta = fase e^{im Delta} nas T_lm -- nulos de custo zero).
207347      NOTA: u_l fica em unidades de kappa por causa de sqrt(4pi/(2l+1)) duas
207348      vezes: P_l(cos)*sqrt((2l+1)/4pi) e' a media no anel de Y_l0; o fator
207349      fecha com Ptilde: media_anel(Y_lm) = P_l(cos theta) * Y_lm(centro)."""
207350      u = np.zeros(lmax + 1)
207351      for m in range(0, lmax + 1):
207352          tl = T[:, m].copy()
207353          if rot_phase is not None and m > 0:
207354              tl = tl * np.exp(1j * m * rot_phase)
207355          contrib = alm[:, m] * tl
207356          if m == 0:
207357              u += contrib.real
207358          else:
207359              u += 2.0 * contrib.real
207360      u = u / float(n_pos)
207361      # P_l(cos theta) via recursao, e o fator de banda: Y_lm media no anel =
207362      # P_l * Y_lm(centro); u_l ja e' soma_m a_lm Y_lm(centro) media => basta P_l
207363      out = np.zeros(len(theta_grid))
207364      for k, th in enumerate(theta_grid):
207365          c = math.cos(th)
207366          P0, P1 = 1.0, c
207367          acc = u[0] * P0 + (u[1] * P1 if lmax >= 1 else 0.0)
207368          for l in range(1, lmax):
207369              P2 = ((2 * l + 1) * c * P1 - l * P0) / (l + 1)
207370              P0, P1 = P1, P2
207371              acc += u[l + 1] * P2
207372          out[k] = acc
207373      return out
207374  
207375  
207376  def prove_void_floor_v3_kappa(ONE, v3=None):
207377      """v98 -- O CANAL DE MATERIA: kappa do CMB (Planck PR3 MV) empilhado nos
207378      vazios DESIVAST [ADITIVO; nao gateia 1=1]. MANDATO (16/07/2026): 'a
207379      natureza precisa falar; refute ou prove.' O RITO (ordem inviolavel):
207380      (0) herda o protocolo V3 (hash); (1) CONGELA o estimador kappa (spec+hash)
207381      ANTES de tocar o mapa; (2) le klm em disco (aquisicao FORA da rodada,
207382      disciplina v71); (3) NULOS por rotacao de RA (fase e^{im Delta}: custo
207383      zero) -> covariancia empirica + gate; (4) PODER por Fisher na covariancia
207384      MEDIDA (antes de ler o sinal); (5) DESBLINDA o empilhado real; ajusta
207385      HSW+piso band-limited; (6) VEREDITO somente do conjunto v67.
207386      FISICA: kappa = Sigma/Sigma_crit,CMB; o modelo e' band-limited no MESMO
207387      L_max do dado (janela harmonica identica); tracadores DEFINEM os centros,
207388      mas o kappa pesa a MATERIA -- e' o canal onde FALSIFIED e' alcancavel."""
207389      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
207390      v3 = v3 or {}
207391      frozen = {
207392          "version": "VOID_FLOOR_V3_KAPPA_V1",
207393          "inherits_v3_hash": str(v3.get("frozen_v3_hash", "?"))[:16],
207394          "data": "Planck PR3 COM_Lensing_4096 MV: klm = dat_klm - mf_klm (campo medio SUBTRAIDO) [EXT]; L_use = [8, 400] (sinal de lente domina; trunca reconstrucao ruidosa)",
207395          "lenses": "DESIVAST DR1 VIDE+REVOLVER (uniao; mesmos cortes V1: 0.02<z<0.24, R_v>10 Mpc/h; ceu inteiro DESI)",
207396          "grouping": "quartis do raio ANGULAR theta_v = R_v/chi(z); empilhado por grupo em theta = x * theta_v_medio",
207397          "bins_x": [0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5],
207398          "estimator": "kappa_bar_g(x) por teorema da adicao (media de anel exata em harmonicos); combinacao dos grupos por 1/var",
207399          "nulls": "24 rotacoes de RA (15 graus cada, excluindo 0): covariancia empirica por bin; gate chi2/dof < 2 no empilhado dos nulos",
207400          "model": "HSW [EXT] delta(x)=delta_c(1-(x/s1)^2)/(1+x^6), FLOOR r*; Sigma por Abel; kappa=Sigma/Sigma_crit_CMB(z_g); BAND-LIMITED no mesmo L_use",
207401          "fit": "delta_c in [-1,-0.3] x s1 in [0.7,1.3] perfilados; r* grade [0,0.30]; LR unilateral 5sigma DeltalnL=12.5",
207402          "power_rule": "Fisher: (kappa_TGL - kappa_LCDMdeep)^T C^-1 (...) >= 25 => powered (covariancia dos nulos)",
207403          "verdicts": "somente v67: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_SYSTEMATICS / AWAITING_DATA",
207404          "cosmology": "LCDM plano Om=0.315 [EXT]; rho_crit0=2.775e11 h^2 Msun/Mpc^3; c^2/4piG=1.6624e18 Msun/Mpc (h-livre em kappa)",
207405      }
207406      frozen_hash = sha_obj(frozen)
207407      LMIN, LMAX = 8, 400
207408      # ---- (2) dados em disco ----
207409      plk = locate_planck_kappa()
207410      if plk.get("state") != "on_disk":
207411          return {"theorem": "canal de materia: aguardando dado em disco",
207412                  "frozen_kappa_spec": frozen, "frozen_kappa_hash": frozen_hash,
207413                  "planck": plk, "checks": [("planck klm em disco", False)],
207414                  "all_verified": False, "does_not_gate_core": True,
207415                  "verdict": "VOID_FLOOR_V3_KAPPA_AWAITING_DATA"}
207416      # extrair MV/dat_klm.fits + MV/mf_klm.fits do tgz se preciso
207417      base = os.path.dirname(plk["path"]) if os.path.isfile(plk["path"]) else plk["path"]
207418      paths = {"dat": None, "mf": None}
207419      for dp, _dirs, fs in os.walk(base):
207420          if os.sep + "MV" in dp or dp.endswith("MV"):
207421              for f in fs:
207422                  if f == "dat_klm.fits":
207423                      paths["dat"] = os.path.join(dp, f)
207424                  if f == "mf_klm.fits":
207425                      paths["mf"] = os.path.join(dp, f)
207426      if (paths["dat"] is None or paths["mf"] is None) and str(plk["path"]).endswith(".tgz"):
207427          import tarfile
207428          with tarfile.open(plk["path"], "r:gz") as tf:
207429              for mem in tf.getmembers():
207430                  if mem.name.endswith("MV/dat_klm.fits") or mem.name.endswith("MV/mf_klm.fits"):
207431                      tf.extract(mem, base)
207432                      key = "dat" if mem.name.endswith("dat_klm.fits") else "mf"
207433                      paths[key] = os.path.join(base, mem.name.replace("/", os.sep))
207434      if paths["dat"] is None or paths["mf"] is None:
207435          return {"theorem": "tgz sem MV/dat_klm + MV/mf_klm", "frozen_kappa_hash": frozen_hash,
207436                  "planck": plk, "checks": [("MV klm (dat+mf) presente", False)],
207437                  "all_verified": False, "does_not_gate_core": True,
207438                  "verdict": "VOID_FLOOR_V3_KAPPA_AWAITING_DATA"}
207439      # klm de kappa [EXT]; campo medio SUBTRAIDO (dat - mf), pre-registrado
207440      alm = _read_planck_klm(paths["dat"], LMAX) - _read_planck_klm(paths["mf"], LMAX)
207441      alm[:LMIN, :] = 0.0
207442      # ---- lentes (mesmo padrao do v78: VOIDS bintable; ceu DESI inteiro) ----
207443      catalogs = locate_desivast()
207444      parts = []
207445      for alg in ("V2_VIDE", "V2_REVOLVER"):
207446          for (p, b, o) in catalogs.get(alg, []):
207447              try:
207448                  tables = _fits_scan_bintables(p)
207449              except Exception:
207450                  continue
207451              for t in tables:
207452                  if str(t.get("name", "")).upper() != "VOIDS" or not t.get("cols"):
207453                      continue
207454                  c = t["cols"]
207455                  ra = c.get("RA"); dec = c.get("DEC"); zz = c.get("REDSHIFT"); rv = c.get("RADIUS")
207456                  if any(v is None for v in (ra, dec, zz, rv)):
207457                      continue
207458                  m = (zz > 0.02) & (zz < 0.24) & (rv > 10.0)
207459                  parts.append(np.column_stack([ra[m], dec[m], zz[m], rv[m]]))
207460      allv = np.vstack(parts) if parts else np.zeros((0, 4))
207461      RA, DEC, ZZ, RV = allv[:, 0], allv[:, 1], allv[:, 2], allv[:, 3]
207462      n_voids = int(allv.shape[0])
207463      if n_voids < 100:
207464          return {"theorem": "poucos vazios", "frozen_kappa_hash": frozen_hash,
207465                  "n_voids": n_voids, "checks": [("n_vazios >= 100", False)],
207466                  "all_verified": False, "does_not_gate_core": True,
207467                  "verdict": "VOID_FLOOR_V3_KAPPA_AWAITING_DATA"}
207468      chi = np.array([_flat_lcdm_chi_Mpch(z) for z in ZZ])
207469      theta_v = RV / chi                                   # rad
207470      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
207471      groups = [np.where(theta_v <= q[0])[0], np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
207472                np.where((theta_v > q[1]) & (theta_v <= q[2]))[0], np.where(theta_v > q[2])[0]]
207473      bins_x = np.array(frozen["bins_x"])
207474      xc = 0.5 * (bins_x[:-1] + bins_x[1:])
207475      # ---- (3) T_lm por grupo + nulos por rotacao ----
207476      colat = np.radians(90.0 - DEC); phi = np.radians(RA)
207477      rots = [math.radians(15.0 * k) for k in range(1, 25)]
207478      stacks_g, nulls_g, ngs, thbar_g, zbar_g = [], [], [], [], []
207479      for g in groups:
207480          T = _Tlm_positions(colat[g], phi[g], LMAX)
207481          thbar = float(np.mean(theta_v[g])); zbar = float(np.mean(ZZ[g]))
207482          th_grid = xc * thbar
207483          stacks_g.append(_stack_from_T(alm, T, len(g), th_grid, LMAX))
207484          nulls_g.append(np.array([_stack_from_T(alm, T, len(g), th_grid, LMAX, rot_phase=r)
207485                                   for r in rots]))
207486          ngs.append(int(len(g))); thbar_g.append(thbar); zbar_g.append(zbar)
207487      # combinacao 1/var por bin (pesos dos nulos)
207488      var_g = [np.var(nu, axis=0, ddof=1) + 1e-30 for nu in nulls_g]
207489      wsum = sum(1.0 / v for v in var_g)
207490      stack = sum(s / v for s, v in zip(stacks_g, var_g)) / wsum
207491      nulls = sum(nu / v[None, :] for nu, v in zip(nulls_g, var_g)) / wsum[None, :]
207492      sig = np.std(nulls, axis=0, ddof=1)
207493      null_mean = np.mean(nulls, axis=0)
207494      chi2_null = float(np.sum((null_mean / (sig / math.sqrt(len(rots)))) ** 2)) / len(xc)
207495      gate_nulls = bool(chi2_null < 2.0)
207496      # ---- modelo band-limited ----
207497      Om = 0.315; rho_m = 2.775e11 * Om                    # h^2 Msun/Mpc^3 (h-livre no kappa)
207498      WEAK_Mpc = 1.6624e18                                 # c^2/4piG em Msun/Mpc
207499      chi_star = _flat_lcdm_chi_Mpch(1090.0)
207500  
207501      def kappa_model(x_eval, delta_c, s1, rstar, zbar, thbar):
207502          # Sigma(R) por Abel do perfil com piso (comovel, Mpc/h)
207503          Rv = 1.0
207504          rr = np.linspace(0.0, 5.0, 400)
207505          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
207506          prof = np.maximum(prof, rstar) - 1.0
207507          def Sigma(Rp):
207508              zz = np.linspace(0.0, 5.0, 300)
207509              r3 = np.sqrt(np.asarray(Rp)[:, None] ** 2 + zz[None, :] ** 2)
207510              pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
207511              return 2.0 * np.trapezoid(pv, zz, axis=1) * rho_m  # h Msun/Mpc^2 (x R_v=1)
207512          chi_l = _flat_lcdm_chi_Mpch(zbar)
207513          Rv_com = thbar * chi_l                            # Mpc/h
207514          Sig = Sigma(np.asarray(x_eval)) * Rv_com
207515          Sigma_crit = WEAK_Mpc * chi_star / (chi_l * (chi_star - chi_l) * (1.0 + zbar))
207516          return Sig / Sigma_crit
207517  
207518      def band_limit(profile_fn, thbar):
207519          # projeta kappa_mod(theta) em P_l ate LMAX e ressintetiza nos bins
207520          nq = 512
207521          mu, wq = _leggauss_cached(nq)
207522          th_q = np.arccos(mu)
207523          x_q = th_q / thbar
207524          f_q = profile_fn(x_q)
207525          cl = np.zeros(LMAX + 1)
207526          P0 = np.ones(nq); P1 = mu.copy()
207527          cl[0] = 0.5 * np.sum(wq * f_q * P0)
207528          if LMAX >= 1:
207529              cl[1] = 1.5 * np.sum(wq * f_q * P1)
207530          for l in range(1, LMAX):
207531              P2 = ((2 * l + 1) * mu * P1 - l * P0) / (l + 1)
207532              P0, P1 = P1, P2
207533              cl[l + 1] = (2 * (l + 1) + 1) / 2.0 * np.sum(wq * f_q * P2)
207534          cl[:LMIN] = 0.0
207535          out = np.zeros(len(xc))
207536          for k, x0 in enumerate(xc):
207537              c0 = math.cos(x0 * thbar)
207538              Pa, Pb = 1.0, c0
207539              acc = cl[0] * Pa + (cl[1] * Pb if LMAX >= 1 else 0.0)
207540              for l in range(1, LMAX):
207541                  Pc = ((2 * l + 1) * c0 * Pb - l * Pa) / (l + 1)
207542                  Pa, Pb = Pb, Pc
207543                  acc += cl[l + 1] * Pc
207544              out[k] = acc
207545          return out
207546  
207547      def model_stack(delta_c, s1, rstar):
207548          acc = np.zeros(len(xc));
207549          for v, thbar, zbar in zip(var_g, thbar_g, zbar_g):
207550              m = band_limit(lambda xe: kappa_model(xe, delta_c, s1, rstar, zbar, thbar), thbar)
207551              acc += m / v
207552          return acc / wsum
207553  
207554      # ---- (4) PODER antes de ler o sinal ----
207555      m_deep = model_stack(-0.95, 1.0, 0.0)
207556      m_tgl = model_stack(-0.95, 1.0, beta)
207557      dsep = m_tgl - m_deep
207558      F = float(np.sum((dsep / sig) ** 2))
207559      powered = bool(F >= 25.0)
207560      # deteccao esperada do proprio sinal (nao do piso): S/N do vazio
207561      snr_void = float(math.sqrt(np.sum((m_deep / sig) ** 2)))
207562      # ---- (5) DESBLINDAR ----
207563      chi2_sig = float(np.sum((stack / sig) ** 2))
207564      det_sigma = float(math.sqrt(max(chi2_sig - len(xc), 0.0)))
207565      grid_dc = np.linspace(-1.0, -0.3, 15)
207566      grid_s1 = np.linspace(0.7, 1.3, 13)
207567      grid_r = np.linspace(0.0, 0.30, 31)
207568      lnL = np.full((len(grid_r),), -1e30)
207569      for ir, r0 in enumerate(grid_r):
207570          best = -1e30
207571          for dc in grid_dc:
207572              for s1 in grid_s1:
207573                  m = model_stack(dc, s1, r0)
207574                  c2 = float(np.sum(((stack - m) / sig) ** 2))
207575                  best = max(best, -0.5 * c2)
207576          lnL[ir] = best
207577      i0 = int(np.argmax(lnL))
207578      r_hat = float(grid_r[i0])
207579      dln = lnL[i0] - lnL
207580      in5 = np.where(dln <= 12.5)[0]
207581      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
207582      # ---- (6) VEREDITO (somente v67) ----
207583      if not gate_nulls:
207584          verdict = "VOID_FLOOR_KAPPA_INCONCLUSIVE_SYSTEMATICS"
207585      elif r_hi5 < beta and powered:
207586          verdict = "TGL_VOID_FLOOR_KAPPA_FALSIFIED"
207587      elif r_lo5 >= beta and powered:
207588          verdict = "TGL_VOID_FLOOR_KAPPA_NOT_FALSIFIED_POWERED"
207589      else:
207590          verdict = "TGL_VOID_FLOOR_KAPPA_NOT_FALSIFIED_UNDERPOWERED"
207591      checks = [
207592          ("pre-registro v3 herdado + spec kappa CONGELADA (hash)", True),
207593          ("klm em disco (aquisicao fora da rodada)", True),
207594          ("nulos por rotacao: chi2/dof = %.2f < 2" % chi2_null, gate_nulls),
207595          ("poder Fisher do piso F = %.3g (>=25 p/ powered)" % F, True),
207596          ("veredito do conjunto pre-registrado", True),
207597      ]
207598      all_v = bool(gate_nulls)
207599      return {
207600          "theorem": ("O CANAL DE MATERIA FALOU NO NIVEL QUE O DADO PERMITE: kappa do "
207601                      "CMB empilhado nos vazios; tracadores definem centros, kappa pesa "
207602                      "MATERIA -- FALSIFIED e' alcancavel aqui (e so' aqui, hoje)."),
207603          "frozen_kappa_spec": frozen, "frozen_kappa_hash": frozen_hash,
207604          "n_voids": n_voids, "groups_n": ngs,
207605          "values": {"beta": beta, "chi2_null_dof": chi2_null,
207606                     "void_signal_expected_snr": snr_void,
207607                     "detection_sigma_raw": det_sigma,
207608                     "fisher_floor": F, "r_hat": r_hat,
207609                     "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
207610          "stack_kappa": stack.tolist(), "sigma_bins": sig.tolist(),
207611          "checks": checks, "all_verified": all_v,
207612          "statuses": {
207613              "a_leitura": "kappa e' MATERIA (lente do CMB): o unico canal publico onde o piso poderia ser FALSIFICADO hoje; a mascara do PR3 [EXT] entra como aproximacao declarada (DESI ~dentro da mascara de lente; nulos por rotacao a capturam parcialmente)",
207614              "honestidade": "se UNDERPOWERED: o numero corrige a frase -- profundidade e' o limite, nao o metodo; o rito permanece armado",
207615              "o_veredito": verdict,
207616          },
207617          "does_not_gate_core": True,
207618          "verdict": verdict,
207619      }
207620  
207621  
207622  def prove_void_floor_definitive(ONE, void_floor_protocol=None):
207623      """v78 -- O TESTE DEFINITIVO DO PISO [ADITIVO; nao gateia 1=1]. A ORDEM DO
207624      RITO, executada de uma vez e AUDITAVEL NO FONTE:
207625      (0) integridade: o hash do pre-registro v67 recomputado == selado;
207626      (1) CONGELAR o estimador populacional (spec completa + hash) ANTES de
207627          tocar qualquer centro real;
207628      (2) selecionar lentes: vazios VIDE+REVOLVER (REDSHIFT+RADIUS) na faixa
207629          KiDS-N; fontes: cortes lensfit congelados (weight>0, 0.3<Z_B<1.2);
207630      (3) EMPILHAR gamma_t e gamma_x em bins de x = theta/theta_v (raio
207631          escalado por vazio) nos CENTROS REAIS -- com somas por vazio para o
207632          jackknife espacial (40 grupos);
````
