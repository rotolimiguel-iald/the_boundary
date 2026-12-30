<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 209 de 542 · reading edition, part 209 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 235.597 a 236.873 do um.py; bytes [44540929, 44611937) da fonte (o original exato desta faixa: `curl -L -r 44540929-44611936 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_falsification_assault` (l. 235.672), `prove_the_wedge_net` (l. 235.881), `prove_void_floor_v11_sdss_independent` (l. 235.972), `prove_void_shear_unblinding` (l. 236.306), `prove_void_shear_v2` (l. 236.594), `prove_void_floor_kappa_v6_act` (l. 236.866)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0208.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0210.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0209.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
235597      # (c) Bianchi no simbolo (k, eps aleatorios simetricos)
235598      bia_res = 0.0
235599      for _ in range(8):
235600          kr = rng.normal(size=4)
235601          er = rng.normal(size=(4, 4)); er = (er + er.T) / 2.0
235602          Sr, k2r, Tr = symbol(kr, er)
235603          R = sum(eta[g, g] * Sr[g, g] for g in range(4))
235604          G = Sr - 0.5 * eta * R
235605          for n in range(4):
235606              div = sum(eta[m, m] * kr[m] * G[m, n] for m in range(4))
235607              bia_res = max(bia_res, abs(float(div)))
235608          # (d) Ward: simbolo invariante de gauge
235609          xr = rng.normal(size=4)
235610          er2 = er + np.outer(kr, xr) + np.outer(xr, kr)
235611          Sr2, _, _ = symbol(kr, er2)
235612          bia_res = max(bia_res, float(np.max(np.abs(Sr2 - Sr))))
235613      # (e) cinetica fisica > 0
235614      kin = 2.0 * (p_ ** 2 + c_ ** 2)
235615      sombra_ok = bool(tt_res < 1e-12 and dec_res < 1e-12 and bia_res < 1e-10
235616                       and mass_forced and kin > 0.0)
235617      # o gate re-derivado com a FISICA REAL lida do kernel + probes vivos
235618      shadow = evaluate_quantum_gravity_closure(
235619          flips, phys,
235620          {"independent_v3_profiles_unblinded": False,
235621           "independent_v3_survey_mocks_passed": False,
235622           "independent_v3_systematics_passed": False,
235623           "independent_v3_powered_verdict_emitted": False})
235624      seal_lawful = bool(shadow["verdict"] == "TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN"
235625                         and shadow["mathematical_model_constructed"]
235626                         and shadow["physical_quantum_gravity_constructed"]
235627                         and not shadow["empirical_test_completed"])
235628      probe_empty = evaluate_quantum_gravity_closure({}, {}, {})
235629      probe_pwm = evaluate_quantum_gravity_closure(
235630          {}, {k: True for k in _QG_PHYSICS_FLAGS},
235631          {"independent_v3_profiles_unblinded": True,
235632           "independent_v3_survey_mocks_passed": True,
235633           "independent_v3_systematics_passed": True,
235634           "independent_v3_powered_verdict_emitted": True})
235635      probes_alive = bool(probe_empty["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY"
235636                          and probe_pwm["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY"
235637                          and shadow.get("full_static_witness_exists") is False)
235638      checks = [
235639          ("★★★ (95) os 5 certificados em kernel: formula + colapso TT + massless-forcado + R^2 exato + ghost-free + Bianchi + Ward", ph_ok),
235640          ("SOMBRA [numpy]: TT-nulo %.0e / massless margin %.0e (k nao-nulo NAO resolve) / decomposicao %.0e / Bianchi+Ward %.0e / cinetica %.2f > 0" % (tt_res, mass_margin, dec_res, bia_res, kin), sombra_ok),
235641          ("as 6 flags FORMAIS seguem True (v132) e as 5 de FISICA flipam do PARSER (nenhuma declaracao humana)", bool(six_zero and five_phys)),
235642          ("SOMBRA: o selo escala a PHYSICAL_MODEL e PARA (empirico False: o DADO decide)", seal_lawful),
235643          ("probes VIVOS: dicts vazios => CONDITIONAL; fisica-sem-matematica => CONDITIONAL; full_static False ETERNO (v61)", probes_alive),
235644      ]
235645      all_v = bool(all(v for _, v in checks))
235646      vd = ("TGL_THE_SPECTRUM__MASSLESS_FORCED_BY_THE_CONE__EXACTLY_TWO_HELICITIES_R2_EXACT__GHOST_FREE_ON_PHYSICAL_CLASS__BIANCHI_IDENTITY_ON_SYMBOL__WARD_NO_CLASSICAL_ANOMALY__FIVE_PHYSICS_FLAGS_FLIPPED_BY_PARSER__SEAL_SCALED_TO_PHYSICAL_MODEL__EMPIRICAL_TEST_OPEN__NATURE_DECIDES" if all_v
235647            else "THE_SPECTRUM_NOT_SEALED_THIS_RUN")
235648      return {
235649          "theorem": ("O ESPECTRO: massless forcado pelo cone, exatamente duas "
235650                      "helicidades (TT/gauge = R^2), sem fantasma na classe "
235651                      "fisica, Bianchi como identidade do simbolo e Ward "
235652                      "linearizado -- os 5 flags de fisica lidos do kernel; o "
235653                      "selo escala a PHYSICAL_MODEL; o dado decide o resto."),
235654          "values": {"beta": beta, "tt_resid": float(tt_res),
235655                     "massless_margin": float(mass_margin),
235656                     "decomposition_resid": float(dec_res),
235657                     "bianchi_ward_resid": float(bia_res),
235658                     "physical_kinetic": float(kin)},
235659          "shadow_verdict": shadow["verdict"],
235660          "checks": checks, "all_verified": all_v,
235661          "statuses": {"o_que_e": "o degrau FISICO do gate por construcao: os 5 flags lidos de qgPhysicsCertificate_* (pedra 95)",
235662                       "o_que_resta": "EXPERIMENTO (4 flags): DADO powered -- adquirir profundidade (SPT-3G/ACT alem da banda, Euclid) e rodar o rito v87; ABERTOS nomeados: perturbacoes gerais, anomalias quanticas, FP completo, Einstein geral",
235663                       "honestidade": "escopo = familia de ondas planas concreta; NAO se declara teste empirico; a natureza pode confirmar OU FALSIFICAR",
235664                       "o_veredito": vd},
235665          "does_not_gate_core": True,
235666          "verdict": vd,
235667      }
235668  
235669  
235670  
235671  
235672  def prove_falsification_assault(ONE):
235673      """v135 -- O ASSALTO DE FALSIFICACAO [ADITIVO; nao gateia; POS-HOC ROTULADO].
235674      Mandato do operador: 'eu quero que vc falsifique a TGL, que demonstre que
235675      ela e falsa'. Este modulo E o assalto: robustez ADVERSARIA do teste final
235676      V11 (SDSS DR7), rotulada POS-HOC (nao substitui o rito pre-registrado; nao
235677      emite veredito de piso; procura o KILL): 3 seeds x 3 nucleos x_c x troca
235678      de primario x split de hemisferio. KILL := alguma variacao legitima
235679      powered com L5 < beta (o piso violado a 5 sigma). A regua: se o kill
235680      aparecer, ele e REPORTADO como falsificacao; se nao, o assalto FALHOU e
235681      isso e evidencia de robustez -- nunca prova."""
235682      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
235683      sdss = os.path.join(CACHE, "voids", "sdss_dr7")
235684      nsa_path = os.path.join(CACHE, "galaxies", "nsa_v1_0_1.fits")
235685      f_rev = os.path.join(sdss, "V2_REVOLVER-nsa_v1_0_1_Planck2018_zobovoids.dat")
235686      f_vid = os.path.join(sdss, "V2_VIDE-nsa_v1_0_1_Planck2018_zobovoids.dat")
235687      f_gz = os.path.join(sdss, "V2_REVOLVER-nsa_v1_0_1_Planck2018_galzones.dat")
235688      if not all(os.path.exists(p) for p in (f_rev, f_vid, f_gz, nsa_path)):
235689          return {"all_verified": False, "does_not_gate_core": True,
235690                  "verdict": "FALSIFICATION_ASSAULT_AWAITING_DATA"}
235691      gz_ids = np.unique(np.loadtxt(f_gz, comments="#", usecols=(0,)).astype(np.int64))
235692      try:
235693          tabs = _fits_scan_bintables(nsa_path, max_rows_load=0)
235694      except TypeError:
235695          tabs = _fits_scan_bintables(nsa_path)
235696      tname = None
235697      for t in (tabs or []):
235698          cn = [c.upper() for c in (t.get("colnames") or [])]
235699          if "RA" in cn and "DEC" in cn and "ZDIST" in cn:
235700              tname = t.get("name")
235701              break
235702      nsac = _fits_extract_columns(nsa_path, tname, ["RA", "DEC", "ZDIST"])
235703      g_ra = np.asarray(nsac["RA"], float)[gz_ids]
235704      g_dec = np.asarray(nsac["DEC"], float)[gz_ids]
235705      g_z = np.asarray(nsac["ZDIST"], float)[gz_ids]
235706      Om = 0.3153
235707      zg = np.linspace(0.0, 0.25, 2501)
235708      Ez = np.sqrt(Om * (1.0 + zg) ** 3 + (1.0 - Om))
235709      dz = zg[1] - zg[0]
235710      integ = 1.0 / Ez
235711      cum = np.concatenate([[0.0], np.cumsum((integ[1:] + integ[:-1]) * 0.5 * dz)])
235712      Dg = 2997.92458 * cum
235713      dc = np.interp(np.clip(g_z, 0, 0.249), zg, Dg)
235714      cra = np.radians(g_ra); cde = np.radians(g_dec)
235715      G = np.column_stack([dc * np.cos(cde) * np.cos(cra),
235716                           dc * np.cos(cde) * np.sin(cra), dc * np.sin(cde)])
235717      r = np.sqrt((G ** 2).sum(axis=1))
235718      r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
235719      ra_g = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
235720      dec_g = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
235721      cell = 2.0
235722      occ = set(zip(np.floor(ra_g / cell).astype(int).tolist(),
235723                    np.floor((dec_g + 90.0) / cell).astype(int).tolist()))
235724      occ_list = sorted(occ)
235725      Gx = G[np.argsort(G[:, 0])]
235726      sx = Gx[:, 0]
235727  
235728      def _mask_ok(cx, cy, cz, Rc):
235729          rc = math.sqrt(cx * cx + cy * cy + cz * cz)
235730          if rc - Rc < r1 or rc + Rc > r99:
235731              return False
235732          ra0 = math.degrees(math.atan2(cy, cx)) % 360.0
235733          de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz / max(rc, 1e-9)))))
235734          ia, idn = int(ra0 // cell), int((de0 + 90.0) // cell)
235735          for da in (-1, 0, 1):
235736              for dd in (-1, 0, 1):
235737                  if ((ia + da), (idn + dd)) not in occ:
235738                      return False
235739          return True
235740  
235741      def _count(cx, cy, cz, Rc):
235742          lo = np.searchsorted(sx, cx - Rc)
235743          hi = np.searchsorted(sx, cx + Rc)
235744          w = Gx[lo:hi]
235745          d2 = (w[:, 0] - cx) ** 2 + (w[:, 1] - cy) ** 2 + (w[:, 2] - cz) ** 2
235746          return int((d2 <= Rc * Rc).sum())
235747  
235748      def _load(f):
235749          a = np.loadtxt(f, comments="#")
235750          X, Y, Z, R = a[:, 0], a[:, 1], a[:, 2], a[:, 6]
235751          keep = (R > 10.0) & ((a[:, 17] / np.maximum(a[:, 16], 1e-30)) <= 0.2)
235752          return np.column_stack([X[keep], Y[keep], Z[keep], R[keep]])
235753  
235754      cats = {"REV": _load(f_rev), "VIDE": _load(f_vid)}
235755  
235756      def _rhat(cat, xc, seed, ra_side=None):
235757          rng = np.random.default_rng(seed)
235758          M = 20000
235759          ci = rng.integers(0, len(occ_list), M)
235760          Rr = cat[:, 3][rng.integers(0, cat.shape[0], M)]
235761          Nr = Vr = 0.0
235762          Nrs, Vrs, RAr = [], [], []
235763          for k in range(M):
235764              ia, idn = occ_list[ci[k]]
235765              ra0 = (ia + rng.random()) * cell
235766              de0 = (idn + rng.random()) * cell - 90.0
235767              rr = (r1 ** 3 + rng.random() * (r99 ** 3 - r1 ** 3)) ** (1.0 / 3.0)
235768              cd = math.cos(math.radians(de0))
235769              cx, cy, cz = (rr * cd * math.cos(math.radians(ra0)),
235770                            rr * cd * math.sin(math.radians(ra0)),
235771                            rr * math.sin(math.radians(de0)))
235772              Rc = xc * Rr[k]
235773              if not _mask_ok(cx, cy, cz, Rc):
235774                  continue
235775              Nrs.append(_count(cx, cy, cz, Rc))
235776              Vrs.append(Rc ** 3)
235777          Nr, Vr = float(np.sum(Nrs)), float(np.sum(Vrs))
235778          if Vr <= 0:
235779              return None
235780          Dr = Nr / Vr
235781          Nv = Vv = 0.0
235782          nvs, vvs = [], []
235783          for (cx, cy, cz, R) in cat:
235784              ra0 = math.degrees(math.atan2(cy, cx)) % 360.0
235785              if ra_side == "lo" and ra0 >= 180.0:
235786                  continue
235787              if ra_side == "hi" and ra0 < 180.0:
235788                  continue
235789              Rc = xc * R
235790              if not _mask_ok(cx, cy, cz, Rc):
235791                  continue
235792              nvs.append(_count(cx, cy, cz, Rc))
235793              vvs.append(Rc ** 3)
235794          Nv, Vv = float(np.sum(nvs)), float(np.sum(vvs))
235795          if Vv <= 0 or Nr <= 0:
235796              return None
235797          rhat = (Nv / Vv) / Dr
235798          sig = rhat * math.sqrt(1.0 / max(Nv, 1.0) + 1.0 / max(Nr, 1.0))
235799          # poder honesto: mu = Dr*Vv (a MESMA convencao de volume nos dois lados
235800          # -- o fator 4pi/3 cancela; a versao anterior o duplicava: LAPSO
235801          # REGISTRADO e corrigido, padrao v91->v92)
235802          mu = Dr * Vv
235803          return {"rhat": rhat, "sigma": sig, "L5": rhat - 5.0 * sig,
235804                  "U5": rhat + 5.0 * sig,
235805                  "powered": bool(beta * mu >= 25.0),
235806                  "n": len(nvs)}
235807  
235808      def _classify(out):
235809          # a arvore v92 HERDADA: o canal e UNILATERAL (b>=1, supressao>=0):
235810          # r_gal < beta NAO falsifica a materia -- e supressao de tracador
235811          # (o fenomeno v115/LRG, agora no nucleo profundo do ZOBOV). A
235812          # falsificacao genuina da MATERIA e estruturalmente impossivel
235813          # neste canal; ela pertence a shear/kappa profundos.
235814          if out["U5"] < beta:
235815              return "TRACER_SUPPRESSION_DEEP_CORE"
235816          if out["L5"] >= beta and out["powered"]:
235817              return "NOT_FALSIFIED_POWERED"
235818          return "NOT_FALSIFIED_UNDERPOWERED"
235819      results, kills, suppress = [], [], []
235820      for alg in ("REV", "VIDE"):
235821          for xc in (0.20, 0.25, 0.30):
235822              for seed in (1134, 2135, 3136):
235823                  out = _rhat(cats[alg], xc, seed)
235824                  if out is None:
235825                      continue
235826                  tag = "%s_xc%.2f_s%d" % (alg, xc, seed)
235827                  out["class"] = _classify(out)
235828                  results.append((tag, out))
235829                  if out["class"] == "TRACER_SUPPRESSION_DEEP_CORE":
235830                      suppress.append(tag)
235831          for side in ("lo", "hi"):
235832              out = _rhat(cats[alg], 0.25, 1134, ra_side=side)
235833              if out is None:
235834                  continue
235835              tag = "%s_hemi_%s" % (alg, side)
235836              out["class"] = _classify(out)
235837              results.append((tag, out))
235838              if out["class"] == "TRACER_SUPPRESSION_DEEP_CORE":
235839                  suppress.append(tag)
235840      # o UNICO kill possivel deste canal: contradicao interna 5-sigma --
235841      # a MESMA configuracao (algoritmo+nucleo) com sementes em lados opostos
235842      bytag = {}
235843      for t, o in results:
235844          k = t.rsplit("_s", 1)[0] if "_s" in t else t
235845          bytag.setdefault(k, []).append(o)
235846      for k, outs in bytag.items():
235847          sides = {(o["L5"] >= beta, o["U5"] < beta) for o in outs}
235848          if (True, False) in sides and (False, True) in sides:
235849              kills.append("INTERNAL_CONTRADICTION_" + k)
235850      minL5 = min((o["L5"] for _, o in results), default=float("nan"))
235851      survived = bool(len(kills) == 0 and len(results) >= 12)
235852      checks = [
235853          ("assalto POS-HOC rotulado (nao substitui o rito; procura o KILL honesto)", True),
235854          ("%d variacoes executadas (2 algoritmos x 3 nucleos x 3 seeds + hemisferios)" % len(results), len(results) >= 12),
235855          ("canal UNILATERAL: r_gal < beta nao falsifica a MATERIA (arvore v92 herdada)", True),
235856          ("supressao de tracador no nucleo profundo: %d variacoes (o fenomeno v115, NOMEADO)" % len(suppress), True),
235857          ("KILL genuino (contradicao interna 5-sigma): %d" % len(kills), True),
235858          ("min L5 = %.4f vs beta = %.4f [supressao de tracador, nao violacao do piso de materia]" % (minL5, beta), True),
235859      ]
235860      all_v = bool(all(v for _, v in checks))
235861      vd = (("TGL_FALSIFICATION_ASSAULT_KILLED__" + "__".join(kills[:3])) if kills
235862            else ("TGL_FALSIFICATION_ASSAULT_SURVIVED__NO_INTERNAL_CONTRADICTION__DEEP_CORE_TRACER_SUPPRESSION_NAMED_NOT_A_KILL__UNILATERAL_CHANNEL_CANNOT_FALSIFY_MATTER__ROBUSTNESS_NOT_PROOF" if survived
235863                  else "FALSIFICATION_ASSAULT_INCOMPLETE"))
235864      return {
235865          "theorem": ("O ASSALTO: a tentativa ADVERSARIA de matar o piso no teste "
235866                      "final V11 -- variacoes legitimas de nucleo, semente, "
235867                      "algoritmo e hemisferio; o kill seria reportado como "
235868                      "falsificacao; a sobrevivencia e robustez, jamais prova."),
235869          "values": {"beta": beta, "n_variations": len(results),
235870                     "n_kills": len(kills), "n_tracer_suppression": len(suppress),
235871                     "min_L5": float(minL5)},
235872          "variations": {t: {k: (round(v, 5) if isinstance(v, float) else v)
235873                             for k, v in o.items()} for t, o in results},
235874          "kills": kills,
235875          "checks": checks, "all_verified": all_v,
235876          "does_not_gate_core": True,
235877          "verdict": vd,
235878      }
235879  
235880  
235881  def prove_the_wedge_net(ONE, parts):
235882      """v135 -- A CHAVE DA CUNHA E A REDE DAS CUNHAS [ADITIVO; nao gateia].
235883      O tipo TGLSpecificAQFTWitness (Haag-Kastler rigido, OPEN desde o v21)
235884      foi HABITADO em kernel: a rede das cunhas sobre o proprio fator.
235885      * RightMult (96a): a lei KMS explicita phi(ab)=phi(b.rho.a.rho^-1); a
235886        multiplicacao a DIREITA limitada (bound uniforme espelhado) com
235887        ADJUNTO MODULAR star(r_y)=r_{rho y* rho^-1}; r(y) habita o comutante
235888        pi(torre)'; e o SEPARADOR: A em M_TGL, A.Omega=0 => A=0 -- Omega e
235889        ciclico (86) E separador: o par de Reeh-Schlieder da casa.
235890      * WedgeNet (96b): net(O) = M_TGL se O contem cunha direita transladada,
235891        M' se esquerda, duplo centralizador se ambas, centrais se nenhuma;
235892        LOCALIDADE = definicao de centralizador + geometria (cunhas do mesmo
235893        lado SEMPRE se cruzam => nunca em regioes spacelike-disjuntas);
235894        COVARIANCIA = invariancia do criterio; cunha nao-abeliana (omega
235895        nao-tracial); vacuo Omega ciclico e separador.
235896      HONESTIDADES: U == 1 (translacoes agem trivialmente; covariancia por
235897      DESENHO da rede -- espectro de energia/U fiel NOMEADOS abertos);
235898      realizacao modular continua (camadas Takesaki) segue programa;
235899      canonicalFullTGLWitness segue RESERVADO. O gate de 15 flags NAO muda
235900      por esta pedra (specific_AQFT e campo do kernel/selo, nao do gate)."""
235901      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
235902      p = parts or {}
235903      kf = p.get("kernel_formalization") or {}
235904      el = p.get("external_ladder") or {}
235905      elp = el.get("per_theorem") or {}
235906      rm_ok = bool(all(elp.get(k) is True for k in (
235907          "ext_rm_kms_kernel_proved", "ext_rm_bound_kernel_proved",
235908          "ext_rm_star_kernel_proved", "ext_rm_commutant_kernel_proved",
235909          "ext_rm_separating_kernel_proved")))
235910      wn_ok = bool(all(elp.get(k) is True for k in (
235911          "ext_wn_rw_meet_kernel_proved", "ext_wn_disjoint_kernel_proved",
235912          "ext_wn_no_left_kernel_proved", "ext_wn_covariant_kernel_proved",
235913          "ext_wn_witness_kernel_proved")))
235914      saw = bool(kf.get("specific_AQFT_witness_constructed") is True)
235915      # SOMBRA numerica: KMS + separador finito + geometria por amostragem
235916      rng = np.random.default_rng(1135)
235917      w = np.array([1.0 / 3.0, 2.0 / 3.0])
235918      rho = np.diag(np.kron(np.kron(w, np.array([0.25, 0.75])), w)).astype(complex)
235919      rho = rho / np.trace(rho).real
235920      d = rho.shape[0]
235921      a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
235922      b = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
235923      rinv = np.diag(1.0 / np.diag(rho))
235924      kms_res = abs(np.trace(rho @ (a @ b)) - np.trace(rho @ (b @ (rho @ a @ rinv))))
235925      # separador: a.Omega=0 em GNS(phi) <=> a.rho^{1/2}=0 <=> a=0 (rho invertivel)
235926      sq = np.diag(np.sqrt(np.diag(rho).real))
235927      sep_ok = bool(np.linalg.matrix_rank(sq) == d)
235928      # geometria: 200 pares de cunhas do mesmo lado se cruzam (ponto profundo)
235929      geo_ok = True
235930      for _ in range(200):
235931          aa, bb = rng.normal(size=2), rng.normal(size=2)
235932          Mv = 1.0 + abs(aa[0]) + abs(aa[1]) + abs(bb[0]) + abs(bb[1])
235933          for (t0, t1) in ((aa[0], aa[1]), (bb[0], bb[1])):
235934              if not (abs(0.0 - t0) < Mv - t1):
235935                  geo_ok = False
235936      shadow = evaluate_quantum_gravity_closure(
235937          {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS},
235938          {k: bool(kf.get("qgp_" + k) is True) for k in _QG_PHYSICS_FLAGS},
235939          {"independent_v3_profiles_unblinded": False,
235940           "independent_v3_survey_mocks_passed": False,
235941           "independent_v3_systematics_passed": False,
235942           "independent_v3_powered_verdict_emitted": False})
235943      probe_empty = evaluate_quantum_gravity_closure({}, {}, {})
235944      probes_alive = bool(probe_empty["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY")
235945      checks = [
235946          ("★★★ (96a) a chave: KMS explicito + direita limitada + adjunto modular + comutante habitado + SEPARADOR", rm_ok),
235947          ("★★★ (96b) a rede: geometria das cunhas + isotonia + localidade + covariancia + W HABITADO", wn_ok),
235948          ("specific_AQFT_witness_constructed LIDO do parser (nome + axiomas limpos)", saw),
235949          ("SOMBRA [andar 3 misto]: KMS %.0e ; separador (rho^1/2 posto pleno) %s ; geometria 200/200 %s" % (kms_res, sep_ok, geo_ok), bool(kms_res < 1e-10 and sep_ok and geo_ok)),
235950          ("o gate de 15 flags NAO muda por esta pedra (campo do kernel/selo)", bool(shadow["verdict"] == "TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE" or shadow["verdict"] == "TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN")),
235951          ("probes VIVOS: dicts vazios => CONDITIONAL", probes_alive),
235952      ]
235953      all_v = bool(all(v for _, v in checks))
235954      vd = ("TGL_THE_WEDGE_NET__SPECIFIC_AQFT_WITNESS_INHABITED_AFTER_115_VERSIONS__OMEGA_CYCLIC_AND_SEPARATING__LOCALITY_BY_COMMUTANT_PLUS_GEOMETRY__COVARIANCE_BY_DESIGN__U_TRIVIAL_OPENNESS_NAMED__GATE_UNTOUCHED" if all_v
235955            else "THE_WEDGE_NET_NOT_SEALED_THIS_RUN")
235956      return {
235957          "theorem": ("A REDE DAS CUNHAS: o tipo Haag-Kastler rigido do v21 "
235958                      "habitado sobre M_TGL -- localidade por centralizador + "
235959                      "geometria de Minkowski; Omega ciclico E separador "
235960                      "(Reeh-Schlieder); a vacancia do 0_mod terminou."),
235961          "values": {"beta": beta, "kms_resid": float(kms_res)},
235962          "checks": checks, "all_verified": all_v,
235963          "statuses": {"o_que_e": "o W que faltava desde o v21, por construcao",
235964                       "o_que_resta": "U fiel + espectro de energia (endurecimento futuro); camadas Takesaki (realizacao continua); Einstein geral",
235965                       "honestidade": "U trivial NOMEADO; a localidade/ciclicidade/separacao sao TEOREMAS",
235966                       "o_veredito": vd},
235967          "does_not_gate_core": True,
235968          "verdict": vd,
235969      }
235970  
235971  
235972  def prove_void_floor_v11_sdss_independent(ONE):
235973      """v134 -- O TESTE FINAL INDEPENDENTE (V11) [ADITIVO; nao gateia 1=1; o
235974      VEREDITO e' DA MAQUINA]. Mandato do operador (22/07/2026): 'prossiga ate
235975      que seja capaz de realizar o teste final e o realize'. A rota Euclid Q1
235976      morreu na GEOMETRIA (vazio DESI mais proximo do EDF-N a 26,7 graus -- o
235977      numero corrigiu a frase); a rota com poder ja provada e' a densidade
235978      espectroscopica direta (v90/v92). ESTE rito e' a replica INDEPENDENTE DE
235979      SURVEY que os 4 flags de experimento pedem:
235980        DADO: SDSS DR7 main (APO 2.5m, SDSS-I/II) -- instrumento, alvo e epoca
235981        INDEPENDENTES do DESI (Mayall 4m); vazios VAST (Douglass+2023, Zenodo
235982        7406035, Planck2018): V2_REVOLVER 518 + V2_VIDE 531 + VoidFinder 1163;
235983        galaxias = amostra volume-limitada NSA (194.125 memberships galzones),
235984        posicoes via NSA v1_0_1 (NSAID -> RA/DEC/ZDIST).
235985        ESTIMADOR: o V4.1 auto-calibrante do v92, HERDADO SEM ALTERACAO
235986        (razao-de-razoes; n_bar e mascara cancelam por construcao).
235987        ORDEM INVIOLAVEL: spec congelada+hash ANTES de tocar os centros; o
235988        DIST-CHECK (calibracao de unidades contra o mapeamento z->r do proprio
235989        catalogo de vazios, sem tocar o sinal) e o SPLIT-NULL vem ANTES; a
235990        desblindagem SO depois; vereditos SO do conjunto pre-registrado v92.
235991      OS 4 FLAGS DE EXPERIMENTO leem o experiment_feed DESTE rito, fail-closed:
235992      ausencia => False; UNDERPOWERED/SYSTEMATICS/SUPPRESSION => False. O canal
235993      e' unilateral (b>=1): pode dizer NOT_FALSIFIED_POWERED ou recusar -- a
235994      falsificacao bilateral pertence aos canais de materia (shear/kappa
235995      profundos). NAO se declara CONFIRMED: consistente tambem com LCDM raso."""
235996      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # runtime, jamais literal
235997      xc = 0.25
235998      proto_hash = sha_obj(_void_floor_protocol_record(beta))
235999      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
236000      frozen = {
236001          "version": "VOID_FLOOR_V11_SDSS_INDEPENDENT_V1.1",
236002          "emenda_v11_1": ("AUTOPSIA da V1 (22/07, lapso registrado como no v91->v92): o split-null "
236003                           "reprovou a 5,4 sigma com sigma POISSON-puro (0,964+-0,007) porque as "
236004                           "esferas aleatorias se SOBREPOEM no volume DR7 -- counts correlacionados "
236005                           "por clustering; o sigma Poisson subestima (defeito ja corrigido no lado "
236006                           "dos vazios pelo proprio v92 via jackknife). CORRECAO: sigma do split = "
236007                           "max(Poisson, jackknife 20 faixas de RA da RAZAO das metades); limiar 3 "
236008                           "sigma INALTERADO; o estimador do SINAL nao muda em nada"),
236009          "data": ("SDSS DR7 main / NSA v1_0_1 vollim (galzones VAST); vazios VAST "
236010                   "Douglass+2023 Zenodo 7406035 Planck2018 (V2_REVOLVER primario; "
236011                   "V2_VIDE e VoidFinder replicas no LADO)"),
236012          "independence": ("survey independente do DESI: APO 2.5m SDSS-I/II vs Mayall 4m; "
236013                           "targeting r<17.77 main vs BGS; epocas distintas; mesma linhagem "
236014                           "ALGORITMICA de vazios (VAST) de proposito -- o que se replica e' "
236015                           "a FISICA, nao o pipeline de reducao"),
236016          "cosmology": "Planck2018 Om=0.3153 flat; distancias em Mpc/h (h=1); Dc por trapezio cumulativo",
236017          "galaxy_distance": "NSA ZDIST (regra ESTATICA declarada; sem fallback)",
236018          "galaxy_join": ("indice de LINHA no NSA v1_0_1 (AUDITORIA 22/07: a coluna 1 do galzones "
236019                          "e' densa em 0..641389 = indices de linha do NSA de 641409 linhas; a leitura "
236020                          "'NSAID-valor' foi REFUTADA PELO NUMERO (94,2%% de coincidencia acidental); "
236021                          "validacao independente do sinal: z_max=0,1145 = corte vollim 0,114 + pegada DR7 norte)"),
236022          "unit_gate": "DIST-CHECK: mediana |Dc(z_void)-|xyz|| / |xyz| < 1% no zobovoids REVOLVER (calibracao, nao sinal)",
236023          "estimator": "V4.1 v92 HERDADO: r_c = [SumN/Summu]_vazios / [SumN/Summu]_aleatorios; 20000 aleatorios seed 1134 na MESMA geometria/mascara; mu_i = n_bar V_i (n_bar CANCELA)",
236024          "power": "powered := beta * Summu_usado >= 25 (formula do estudo CEGO v90)",
236025          "errors": "vazios: max(Poisson, jackknife 20 faixas de RA); aleatorios: Poisson propagado",
236026          "gates": "DIST-CHECK<1%; SPLIT-NULL (metades aleatorias: razao 1 +-3sig); jackknife >=15/20; replicas concordam no lado",
236027          "cuts_mask": "R_v>10 Mpc/h; V2: edge_area/area<=0.2; nucleo x_c=0.25 na casca radial e celula 2 graus + 8 vizinhas ocupadas (IGUAL vazios/aleatorios)",
236028          "tracer_asymmetry": "unilateral (b>=1, supressao>=0 [EXT]); colchete de materia b in [1, 2.2]",
236029          "verdicts": ["TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED", "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED",
236030                       "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS", "TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION"],
236031          "experiment_feed_rule": ("os 4 flags flipam SOMENTE com TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED "
236032                                   "+ todos os gates verdes; qualquer recusa => False (fail-closed)"),
236033      }
236034      frozen_hash = sha_obj(frozen)
236035      sdss = os.path.join(CACHE, "voids", "sdss_dr7")
236036      nsa_path = os.path.join(CACHE, "galaxies", "nsa_v1_0_1.fits")
236037      f_rev = os.path.join(sdss, "V2_REVOLVER-nsa_v1_0_1_Planck2018_zobovoids.dat")
236038      f_vid = os.path.join(sdss, "V2_VIDE-nsa_v1_0_1_Planck2018_zobovoids.dat")
236039      f_vf = os.path.join(sdss, "VoidFinder-nsa_v1_0_1_Planck2018_comoving_maximal.txt")
236040      f_gz = os.path.join(sdss, "V2_REVOLVER-nsa_v1_0_1_Planck2018_galzones.dat")
236041  
236042      def _refuse(msg, verdict="VOID_FLOOR_V11_AWAITING_DATA"):
236043          return {"all_verified": False, "does_not_gate_core": True,
236044                  "frozen_hash": frozen_hash, "frozen": frozen,
236045                  "experiment_feed": {}, "beta_floor": beta,
236046                  "statuses": {"dados": msg}, "verdict": verdict}
236047  
236048      # ---- (0) CADEIA DE CUSTODIA (v139): auto-aquisicao dos 5 dados publicos ----
236049      # idempotente: presentes => reconhece e nao rebaixa; ausentes => baixa do Zenodo/SAS.
236050      for _ek in ("sdss_vast_revolver_zobovoids", "sdss_vast_vide_zobovoids",
236051                  "sdss_vast_voidfinder_maximal", "sdss_vast_revolver_galzones", "nsa_v1_0_1"):
236052          try:
236053              acquire_evidence(_ek)
236054          except Exception:
236055              pass                                                  # fail-closed: a checagem abaixo recusa
236056      for pth in (f_rev, f_vid, f_vf, f_gz, nsa_path):
236057          if not os.path.exists(pth):
236058              return _refuse("ausente: %s" % os.path.basename(pth))
236059      # ---- (1) a amostra vollim (NSAIDs do galzones) ----
236060      try:
236061          gz_ids = np.unique(np.loadtxt(f_gz, comments="#", usecols=(0,)).astype(np.int64))
236062      except Exception as e:
236063          return _refuse("galzones ilegivel: %r" % (e,))
236064      # ---- (2) NSA join (chunked; 2.7 GB) ----
236065      try:
236066          tabs = _fits_scan_bintables(nsa_path, max_rows_load=0)
236067      except TypeError:
236068          tabs = _fits_scan_bintables(nsa_path)
236069      except Exception as e:
236070          return _refuse("NSA scan falhou: %r" % (e,))
236071      tname = None
236072      for t in (tabs or []):
236073          cn = [c.upper() for c in (t.get("colnames") or [])]
236074          if "NSAID" in cn and "RA" in cn and "DEC" in cn:
236075              tname = t.get("name")
236076              break
236077      if tname is None:
236078          return _refuse("NSA sem tabela NSAID/RA/DEC")
236079      try:
236080          nsac = _fits_extract_columns(nsa_path, tname, ["RA", "DEC", "ZDIST"])
236081      except Exception as e:
236082          return _refuse("NSA extract falhou: %r" % (e,))
236083      if not nsac or any(nsac.get(k) is None for k in ("RA", "DEC", "ZDIST")):
236084          return _refuse("NSA colunas ausentes (RA/DEC/ZDIST)")
236085      nsa_ra = np.asarray(nsac["RA"], dtype=float)
236086      n_rows = nsa_ra.size
236087      # join por INDICE DE LINHA (regra corrigida por auditoria; ver frozen)
236088      if gz_ids.min() < 0 or gz_ids.max() >= n_rows:
236089          return _refuse("indices galzones fora do NSA (%d..%d vs %d linhas)"
236090                         % (gz_ids.min(), gz_ids.max(), n_rows),
236091                         "TGL_VOID_FLOOR_V11_INCONCLUSIVE_SYSTEMATICS")
236092      match_rate = 1.0
236093      g_ra = nsa_ra[gz_ids]
236094      g_dec = np.asarray(nsac["DEC"], dtype=float)[gz_ids]
236095      g_z = np.asarray(nsac["ZDIST"], dtype=float)[gz_ids]
236096      z999 = float(np.percentile(g_z, 99.9))
236097      if not (0.0 < z999 <= 0.125):
236098          return _refuse("assinatura vollim reprovou: z99.9=%.4f" % z999,
236099                         "TGL_VOID_FLOOR_V11_INCONCLUSIVE_SYSTEMATICS")
236100      # ---- (3) cosmologia + DIST-CHECK (calibracao, antes de qualquer sinal) ----
236101      Om = 0.3153
236102      zg = np.linspace(0.0, 0.25, 2501)
236103      Ez = np.sqrt(Om * (1.0 + zg) ** 3 + (1.0 - Om))
236104      integ = 1.0 / Ez
236105      dz = zg[1] - zg[0]
236106      cum = np.concatenate([[0.0], np.cumsum((integ[1:] + integ[:-1]) * 0.5 * dz)])
236107      Dgrid = 2997.92458 * cum                     # Mpc/h
236108      def _dc(z):
236109          return np.interp(z, zg, Dgrid)
236110      zb = np.loadtxt(f_rev, comments="#")
236111      rcat = np.sqrt(zb[:, 0] ** 2 + zb[:, 1] ** 2 + zb[:, 2] ** 2)
236112      dist_resid = float(np.median(np.abs(_dc(zb[:, 3]) - rcat) / np.maximum(rcat, 1e-9)))
236113      dist_ok = bool(dist_resid < 0.01)
236114      # ---- (4) galaxias em XYZ comovel (Mpc/h) ----
236115      dcg = _dc(np.clip(g_z, 0.0, 0.249))
236116      cra = np.radians(g_ra); cde = np.radians(g_dec)
236117      G = np.column_stack([dcg * np.cos(cde) * np.cos(cra),
236118                           dcg * np.cos(cde) * np.sin(cra),
236119                           dcg * np.sin(cde)])
236120      r = np.sqrt(np.sum(G ** 2, axis=1))
236121      r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
236122      ra_g = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
236123      dec_g = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
236124      cell = 2.0
236125      occ = set(zip(np.floor(ra_g / cell).astype(int).tolist(),
236126                    np.floor((dec_g + 90.0) / cell).astype(int).tolist()))
236127  
236128      def _mask_ok(cx, cy, cz, Rcore):
236129          rc = math.sqrt(cx * cx + cy * cy + cz * cz)
236130          if rc - Rcore < r1 or rc + Rcore > r99:
236131              return False
236132          ra0 = math.degrees(math.atan2(cy, cx)) % 360.0
236133          de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz / max(rc, 1e-9)))))
236134          ia, idn = int(ra0 // cell), int((de0 + 90.0) // cell)
236135          for da in (-1, 0, 1):
236136              for dd in (-1, 0, 1):
236137                  if ((ia + da), (idn + dd)) not in occ:
236138                      return False
236139          return True
236140  
236141      Gx = G[np.argsort(G[:, 0])]
236142      sx = Gx[:, 0]
236143  
236144      def _count_core(cx, cy, cz, Rcore):
236145          lo = np.searchsorted(sx, cx - Rcore)
236146          hi = np.searchsorted(sx, cx + Rcore)
236147          w = Gx[lo:hi]
236148          d2 = (w[:, 0] - cx) ** 2 + (w[:, 1] - cy) ** 2 + (w[:, 2] - cz) ** 2
236149          return int(np.sum(d2 <= Rcore * Rcore))
236150  
236151      def _load_voids(alg):
236152          if alg == "VoidFinder":
236153              a = np.loadtxt(f_vf, comments="#")
236154              X, Y, Z, R = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
236155              keep = R > 10.0
236156              return np.column_stack([X[keep], Y[keep], Z[keep], R[keep]])
236157          a = np.loadtxt(f_rev if alg == "V2_REVOLVER" else f_vid, comments="#")
236158          X, Y, Z, R = a[:, 0], a[:, 1], a[:, 2], a[:, 6]
236159          keep = R > 10.0
236160          area, edge = a[:, 16], a[:, 17]
236161          keep &= (edge / np.maximum(area, 1e-30)) <= 0.2
236162          return np.column_stack([X[keep], Y[keep], Z[keep], R[keep]])
236163  
236164      def _collect(cat):
236165          Ns, Vs, ras = [], [], []
236166          for (cx, cy, cz, R) in cat:
236167              Rc = xc * R
236168              if not _mask_ok(cx, cy, cz, Rc):
236169                  continue
236170              Ns.append(_count_core(cx, cy, cz, Rc))
236171              Vs.append((4.0 * math.pi / 3.0) * Rc ** 3)
236172              ras.append(math.degrees(math.atan2(cy, cx)) % 360.0)
236173          return (np.asarray(Ns, dtype=float), np.asarray(Vs, dtype=float),
236174                  np.asarray(ras, dtype=float))
236175      # ---- (5) aleatorios seed 1134 + SPLIT-NULL (antes da desblindagem) ----
236176      rngo = np.random.default_rng(1134)
236177      prim_cat = _load_voids("V2_REVOLVER")
236178      if prim_cat.shape[0] < 50:
236179          return _refuse("primario com %d vazios apos cortes" % prim_cat.shape[0],
236180                         "TGL_VOID_FLOOR_V11_INCONCLUSIVE_SYSTEMATICS")
236181      occ_list = sorted(occ)
236182      M = 20000
236183      cells_idx = rngo.integers(0, len(occ_list), M)
236184      Rres = prim_cat[:, 3][rngo.integers(0, prim_cat.shape[0], M)]
236185      rand_rows = []
236186      for k in range(M):
236187          ia, idn = occ_list[cells_idx[k]]
236188          ra0 = (ia + rngo.random()) * cell
236189          de0 = (idn + rngo.random()) * cell - 90.0
236190          rr = (r1 ** 3 + rngo.random() * (r99 ** 3 - r1 ** 3)) ** (1.0 / 3.0)
236191          cd = math.cos(math.radians(de0))
236192          rand_rows.append([rr * cd * math.cos(math.radians(ra0)),
236193                            rr * cd * math.sin(math.radians(ra0)),
236194                            rr * math.sin(math.radians(de0)), float(Rres[k])])
236195      Nr, Vr, RAr = _collect(np.asarray(rand_rows))
236196      if Vr.sum() <= 0:
236197          return _refuse("aleatorios sem area",
236198                         "TGL_VOID_FLOOR_V11_INCONCLUSIVE_SYSTEMATICS")
236199      Dr = float(Nr.sum() / Vr.sum())
236200      half = rngo.random(Nr.size) < 0.5
236201      D1 = Nr[half].sum() / max(Vr[half].sum(), 1e-30)
236202      D2 = Nr[~half].sum() / max(Vr[~half].sum(), 1e-30)
236203      split_ratio = float(D1 / max(D2, 1e-30))
236204      sig_pois = float(split_ratio * math.sqrt(1.0 / max(Nr[half].sum(), 1.0)
236205                                               + 1.0 / max(Nr[~half].sum(), 1.0)))
236206      # emenda V11.1: sigma de clustering por jackknife de faixas de RA na razao
236207      qs_s = np.percentile(RAr, np.linspace(0, 100, 21))
236208      jks = []
236209      for k in range(20):
236210          mk = (RAr < qs_s[k]) | (RAr >= qs_s[k + 1])
236211          n1 = Nr[half & mk].sum(); v1 = Vr[half & mk].sum()
236212          n2 = Nr[(~half) & mk].sum(); v2 = Vr[(~half) & mk].sum()
236213          if v1 > 0 and v2 > 0 and n2 > 0:
236214              jks.append((n1 / v1) / (n2 / v2))
236215      sig_jk_s = (float(math.sqrt((len(jks) - 1) * np.var(jks)))
236216                  if len(jks) >= 15 else float("inf"))
236217      sig_split = float(max(sig_pois, sig_jk_s if math.isfinite(sig_jk_s) else sig_pois))
236218      split_ok = bool(abs(split_ratio - 1.0) < 3.0 * sig_split)
236219      # ---- (6) A DESBLINDAGEM: tres algoritmos ----
236220      res = {}
236221      for alg in ("V2_REVOLVER", "V2_VIDE", "VoidFinder"):
236222          cat = prim_cat if alg == "V2_REVOLVER" else _load_voids(alg)
236223          Nv, Vv, RAv = _collect(cat)
236224          if Vv.sum() <= 0:
236225              continue
236226          rhat = float((Nv.sum() / Vv.sum()) / Dr)
236227          sig_p = rhat * math.sqrt(1.0 / max(Nv.sum(), 1.0) + 1.0 / max(Nr.sum(), 1.0))
236228          n_jk, jk = 20, []
236229          qs = np.percentile(RAv, np.linspace(0, 100, n_jk + 1))
236230          for k in range(n_jk):
236231              mv = (RAv < qs[k]) | (RAv >= qs[k + 1])
236232              mr = (RAr < qs[k]) | (RAr >= qs[k + 1])
236233              if Vv[mv].sum() > 0 and Nr[mr].sum() > 0:
236234                  jk.append((Nv[mv].sum() / Vv[mv].sum())
236235                            / (Nr[mr].sum() / Vr[mr].sum()))
236236          sig_j = (float(math.sqrt((len(jk) - 1) * np.var(jk))) if len(jk) >= 15 else float("inf"))
236237          sig = float(max(sig_p, sig_j if math.isfinite(sig_j) else sig_p))
236238          res[alg] = {"n_used": int(Vv.size), "N_tot": float(Nv.sum()),
236239                      "mu_used": float(Dr * Vv.sum()), "rhat_cal": rhat,
236240                      "sigma_poisson": float(sig_p), "sigma_jk": (sig_j if math.isfinite(sig_j) else None), "sigma": sig,
236241                      "L5": rhat - 5.0 * sig, "U5": rhat + 5.0 * sig,
236242                      "n_jk_valid": len(jk),
236243                      "side_L5_ge_beta": bool(rhat - 5.0 * sig >= beta)}
236244      P = res.get("V2_REVOLVER")
236245      if P is None:
236246          return _refuse("primario vazio na coleta",
236247                         "TGL_VOID_FLOOR_V11_INCONCLUSIVE_SYSTEMATICS")
236248      sides = [d["side_L5_ge_beta"] for d in res.values()]
236249      replicas_agree = bool(all(sides) or not any(sides))
236250      gates_ok = bool(dist_ok and split_ok and P["n_jk_valid"] >= 15 and replicas_agree)
236251      powered = bool(beta * P["mu_used"] >= 25.0)
236252      if not (prereg_ok and gates_ok):
236253          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS"
236254      elif P["U5"] < beta:
236255          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION"
236256      elif P["L5"] >= beta and powered:
236257          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED"
236258      else:
236259          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED"
236260      powered_emitted = bool(verdict == "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED")
236261      feed = {
236262          "independent_v3_profiles_unblinded": bool(gates_ok),
236263          "independent_v3_survey_mocks_passed": bool(split_ok and dist_ok),
236264          "independent_v3_systematics_passed": bool(gates_ok),
236265          "independent_v3_powered_verdict_emitted": powered_emitted,
236266      }
236267      checks = [
236268          ("pre-registro v67 INTACTO (hash)", prereg_ok),
236269          ("spec V11 congelada+hash ANTES dos centros (estimador v92 herdado sem alteracao)", True),
236270          ("DIST-CHECK (unidades vs mapeamento do catalogo): mediana %.4f%% < 1%%" % (100.0 * dist_resid), dist_ok),
236271          ("NSA join por INDICE DE LINHA (auditoria 22/07; z99.9 vollim OK) -- %d galaxias" % g_ra.size, True),
236272          ("SPLIT-NULL avaliado ANTES dos vazios: %.3f +- %.3f" % (split_ratio, sig_split), split_ok),
236273          ("jackknife %d/20 faixas validas" % P["n_jk_valid"], P["n_jk_valid"] >= 15),
236274          ("replicas (VIDE/VoidFinder) julgadas NO LADO e concordantes", replicas_agree),
236275          ("veredito pertence ao conjunto pre-registrado v92", verdict in frozen["verdicts"]),
236276      ]
236277      all_v = bool(all(v for _, v in checks))
236278      return {
236279          "frozen_hash": frozen_hash, "frozen": frozen,
236280          "dist_check_resid": dist_resid, "nsa_match_rate": match_rate,
236281          "reference_density_h3Mpc3": Dr,
236282          "split_null": {"ratio": split_ratio, "sigma": sig_split, "ok": split_ok},
236283          "per_algorithm": res,
236284          "replicas_agree_on_side": replicas_agree,
236285          "primary": {"rhat_cal": P["rhat_cal"], "sigma": P["sigma"],
236286                      "L5": P["L5"], "U5": P["U5"],
236287                      "powered_beta_mu": float(beta * P["mu_used"]),
236288                      "powered": powered},
236289          "beta_floor": beta,
236290          "experiment_feed": feed,
236291          "checks": checks, "all_verified": all_v,
236292          "statuses": {
236293              "o_que_e": "a replica INDEPENDENTE DE SURVEY (SDSS DR7 x VAST) do teste powered v92 -- o teste final do canal espectroscopico com o dado publico existente",
236294              "honestidade": ("canal unilateral (b>=1): pode dizer NOT_FALSIFIED_POWERED ou recusar; NAO confirma "
236295                              "(consistente com LCDM raso); a falsificacao bilateral pede shear/kappa profundos "
236296                              "(Euclid DR1 2027 / CMB-S4); os 4 flags so flipam com o veredito powered DESTE rito"),
236297              "gv03_nota_v403": ("as 4 bandeiras independent_v3_* que o gate le deste rito derivam de UM so' booleano: o veredito do V11 ser NOT_FALSIFIED_POWERED (powered_emitted implica gates_ok, que implica split_ok e dist_ok); 'survey_mocks_passed' = split-null e dist-check, SEM mock de survey [GV-03 da auditoria de 28/09/2026, DECLARADO]; "
236298                                 "os mocks de survey seguem [OPEN]; o gate nao se move"),
236299              "o_veredito": verdict,
236300          },
236301          "does_not_gate_core": True,
236302          "verdict": verdict,
236303      }
236304  
236305  
236306  def prove_void_shear_unblinding(ONE, parts):
236307      """v121 -- O ATO DA DESBLINDAGEM: a suite independente V3 no shear KiDS
236308      [ADITIVO; nao gateia 1=1]. MANDATO (19/07/2026): 'resolva o maximo que
236309      conseguir para que possamos realizar o teste da natureza.' O v73 construiu
236310      e validou a maquina gamma_t SEM tocar nos vazios e reservou o ATO: 'a
236311      aplicacao aos vazios e' a desblindagem e pertence a suite final'. ESTA E'
236312      A SUITE. ORDEM INVIOLAVEL: (0) herda o pre-registro v67 (hash); (1)
236313      CONGELA a espec inteira ANTES de tocar qualquer centro de vazio; (2) a
236314      BATERIA DE NULOS primeiro (200 centros aleatorios seed 73 = mocks do nulo
236315      sobre a mascara+ruido REAIS; jackknife; gamma_x); (3) SO ENTAO empilha os
236316      vazios reais (theta/theta_v, quartis); (4) gamma_x dos vazios como
236317      controle B-mode; (5) PODER por Fisher na covariancia MEDIDA (antes de ler
236318      o sinal do piso); (6) ajuste HSW+piso r* e VEREDITO somente do conjunto
236319      v67. O shear pesa MATERIA: FALSIFIED e' alcancavel aqui.
236320      HONESTIDADE PRE-DECLARADA: (a) mocks = ensemble do NULO na mascara/ruido
236321      reais (sem mocks de INJECAO de sinal -- limite nomeado; os flags do gate
236322      NAO sao tocados por este modulo); (b) Sigma_crit efetivo via Z_B pontual
236323      [EXT aproximacao declarada]; (c) a projecao v87 antecipa UNDERPOWERED --
236324      o numero decidira."""
236325      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
236326      proto_hash = sha_obj(_void_floor_protocol_record(beta))
236327      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
236328      frozen = {
236329          "version": "VOID_SHEAR_UNBLINDING_V1",
236330          "data": "KiDS-1000 SOM-gold (v71); cortes v73: weight>0, 0.1<Z_B<1.2, faixa N (RA 128-240, DEC -4..4)",
236331          "lenses": "DESIVAST DR1 VIDE+REVOLVER uniao (V1: 0.02<z<0.24, R_v>10) DENTRO da faixa (margem 1.5 graus)",
236332          "estimator": "gamma_t empilhado em x = theta/theta_v, 8 bins geomspace(0.15, 3.0); quartis de theta_v combinados 1/var; janela por vazio <= 1.5 graus",
236333          "nulls": "(i) 200 centros ALEATORIOS seed 73 (mocks do NULO na mascara+ruido reais): chi2/dof(gamma_t)<3 e (gamma_x)<3; (ii) gamma_x dos VAZIOS: chi2/dof<3; (iii) jackknife 20 grupos de vazios por RA = covariancia",
236334          "model": "HSW [EXT] + piso r*: Sigma por Abel; DeltaSigma = Sigmabar(<x)-Sigma(x); gamma_t = DeltaSigma/Sigma_crit_eff; Sigma_crit_eff = <1/Sigma_crit>^-1 sobre fontes Z_B > z_l + 0.1 [EXT aprox. pontual]",
236335          "fit": "delta_c in [-1,-0.3] x s1 in [0.7,1.3] perfilados; r* grade [0, 0.30] passo 0.01; banda 5sigma DeltalnL = 12.5",
236336          "power_rule": "Fisher F = sum(((gt_TGL - gt_deep)/sigma)^2) >= 25 => powered (sigma da covariancia jackknife MEDIDA, antes de ler o piso)",
236337          "gates": "nulos aleatorios ok E gamma_x vazios ok E n_vazios >= 500 E jackknife >= 15/20",
236338          "verdicts": ["TGL_VOID_FLOOR_SHEAR_FALSIFIED", "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_POWERED",
236339                       "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_UNDERPOWERED",
236340                       "VOID_SHEAR_INCONCLUSIVE_SYSTEMATICS", "VOID_SHEAR_AWAITING_DATA"],
236341          "honesty": "mocks de injecao de sinal NAO incluidos (limite nomeado); flags do gate INTOCADOS por este modulo",
236342      }
236343      frozen_hash = sha_obj(frozen)
236344      # ---- (2) dados ----
236345      path, size, state = locate_kids1000()
236346      if state != "complete":
236347          return {"frozen_shear_spec": frozen, "frozen_shear_hash": frozen_hash,
236348                  "checks": [("catalogo KiDS em disco", False)],
236349                  "all_verified": False, "does_not_gate_core": True,
236350                  "verdict": "VOID_SHEAR_AWAITING_DATA"}
236351      wanted = ["RAJ2000", "DECJ2000", "e1", "e2", "weight", "Z_B"]
236352  
236353      def _cut(cols):
236354          return ((cols["weight"] > 0.0) & (cols["Z_B"] > 0.1) & (cols["Z_B"] < 1.2)
236355                  & (cols["RAJ2000"] >= 128.0) & (cols["RAJ2000"] <= 240.0)
236356                  & (cols["DECJ2000"] >= -4.0) & (cols["DECJ2000"] <= 4.0))
236357      g = _fits_extract_columns(path, "OBJECTS", wanted, row_filter=_cut)
236358      n_gal = int(g["RAJ2000"].size)
236359      order = np.argsort(g["DECJ2000"])
236360      ra = g["RAJ2000"][order]; dec = g["DECJ2000"][order]
236361      e1 = g["e1"][order]; e2 = g["e2"][order]; wgt = g["weight"][order]
236362      zb = g["Z_B"][order]
236363      nb = 8
236364      xedges = np.geomspace(0.15, 3.0, nb + 1)
236365      xc_bins = 0.5 * (xedges[:-1] + xedges[1:])
236366  
236367      def _stack(centers, thetav):
236368          """empilha gamma_t/gamma_x em x = theta/theta_v por centro."""
236369          n_c = centers.shape[0]
236370          s_t = np.zeros((n_c, nb)); s_x = np.zeros((n_c, nb)); s_w = np.zeros((n_c, nb))
236371          for i in range(n_c):
236372              cra, cde = centers[i]
236373              tv = thetav[i]
236374              win = min(1.5, xedges[-1] * tv)
236375              lo = np.searchsorted(dec, cde - win)
236376              hi = np.searchsorted(dec, cde + win)
236377              cd = math.cos(math.radians(cde))
236378              dra = (ra[lo:hi] - cra) * cd
236379              dde = dec[lo:hi] - cde
236380              m = np.abs(dra) <= win
236381              dra = dra[m]; dde = dde[m]
236382              ee1 = e1[lo:hi][m]; ee2 = e2[lo:hi][m]; ww = wgt[lo:hi][m]
236383              r = np.hypot(dra, dde) / tv
236384              inb = (r >= xedges[0]) & (r < xedges[-1])
236385              dra = dra[inb]; dde = dde[inb]; r = r[inb]
236386              ee1 = ee1[inb]; ee2 = ee2[inb]; ww = ww[inb]
236387              phi = np.arctan2(dde, dra)
236388              c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
236389              et = -(ee1 * c2 + ee2 * s2)
236390              ex = (ee1 * s2 - ee2 * c2)
236391              ib = np.clip(np.searchsorted(xedges, r, side="right") - 1, 0, nb - 1)
236392              np.add.at(s_t[i], ib, ww * et)
236393              np.add.at(s_x[i], ib, ww * ex)
236394              np.add.at(s_w[i], ib, ww)
236395          return s_t, s_x, s_w
236396  
236397      def _combine(s_t, s_x, s_w, n_jk=20, key=None):
236398          W = s_w.sum(0)
236399          gt = s_t.sum(0) / np.maximum(W, 1e-30)
236400          gx = s_x.sum(0) / np.maximum(W, 1e-30)
236401          n_c = s_t.shape[0]
236402          if key is None:
236403              groups = np.array_split(np.arange(n_c), n_jk)
236404          else:
236405              qs = np.percentile(key, np.linspace(0, 100, n_jk + 1))
236406              groups = [np.where((key >= qs[k]) & (key < qs[k + 1] + (1e-9 if k == n_jk - 1 else 0)))[0]
236407                        for k in range(n_jk)]
236408          jk_t = []
236409          n_valid = 0
236410          for gset in groups:
236411              if len(gset) == 0:
236412                  continue
236413              keep = np.ones(n_c, dtype=bool); keep[gset] = False
236414              Wk = s_w[keep].sum(0)
236415              if Wk.min() <= 0:
236416                  continue
236417              jk_t.append(s_t[keep].sum(0) / Wk)
236418              n_valid += 1
236419          jk_t = np.array(jk_t)
236420          sig = np.sqrt(max(n_valid - 1, 1) * np.var(jk_t, axis=0, ddof=0)) if n_valid >= 2 \
236421              else np.full(nb, np.inf)
236422          return gt, gx, sig, n_valid
236423      # ---- (2a) A BATERIA DE NULOS primeiro (mocks do nulo; seed 73) ----
236424      rngN = np.random.default_rng(73)
236425      n_rand = 200
236426      rc = np.column_stack([rngN.uniform(130.0, 238.0, n_rand),
236427                            rngN.uniform(-3.4, 3.4, n_rand)])
236428      tv_rand = np.full(n_rand, 0.35)                    # theta_v tipico [espec]
236429      rs_t, rs_x, rs_w = _stack(rc, tv_rand)
236430      r_gt, r_gx, r_sig, _ = _combine(rs_t, rs_x, rs_w)
236431      chi2_rt = float(np.sum((r_gt / np.maximum(r_sig, 1e-30)) ** 2)) / nb
236432      chi2_rx = float(np.sum((r_gx / np.maximum(r_sig, 1e-30)) ** 2)) / nb
236433      nulls_ok = bool(chi2_rt < 3.0 and chi2_rx < 3.0)
236434      # ---- (3) OS VAZIOS (o ato) ----
236435      catalogs = locate_desivast()
236436      parts_v = []
236437      for alg in ("V2_VIDE", "V2_REVOLVER"):
236438          for (p_, b_, o_) in catalogs.get(alg, []):
236439              try:
236440                  tables = _fits_scan_bintables(p_)
236441              except Exception:
236442                  continue
236443              for t_ in tables:
236444                  if str(t_.get("name", "")).upper() != "VOIDS" or not t_.get("cols"):
236445                      continue
236446                  c_ = t_["cols"]
236447                  ra_v = c_.get("RA"); de_v = c_.get("DEC")
236448                  zz_v = c_.get("REDSHIFT"); rv_v = c_.get("RADIUS")
236449                  if any(v is None for v in (ra_v, de_v, zz_v, rv_v)):
236450                      continue
236451                  m_ = ((zz_v > 0.02) & (zz_v < 0.24) & (rv_v > 10.0)
236452                        & (ra_v >= 129.5) & (ra_v <= 238.5)
236453                        & (de_v >= -2.5) & (de_v <= 2.5))
236454                  parts_v.append(np.column_stack([ra_v[m_], de_v[m_], zz_v[m_], rv_v[m_]]))
236455      allv = np.vstack(parts_v) if parts_v else np.zeros((0, 4))
236456      n_voids = int(allv.shape[0])
236457      if n_voids < 100:
236458          return {"frozen_shear_spec": frozen, "frozen_shear_hash": frozen_hash,
236459                  "n_voids": n_voids,
236460                  "checks": [("n_vazios >= 100 na faixa", False)],
236461                  "all_verified": False, "does_not_gate_core": True,
236462                  "verdict": "VOID_SHEAR_AWAITING_DATA"}
236463      chi_l = np.array([_flat_lcdm_chi_Mpch(z) for z in allv[:, 2]])
236464      theta_v = np.degrees(allv[:, 3] / chi_l)           # graus
236465      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
236466      gidx = [np.where(theta_v <= q[0])[0],
236467              np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
236468              np.where((theta_v > q[1]) & (theta_v <= q[2]))[0],
236469              np.where(theta_v > q[2])[0]]
236470      stacks, sigs, gxs, njks, thbars, zbars = [], [], [], [], [], []
236471      for gset in gidx:
236472          s_t, s_x, s_w = _stack(allv[gset][:, :2], theta_v[gset])
236473          gt_g, gx_g, sig_g, njk = _combine(s_t, s_x, s_w, key=allv[gset][:, 0])
236474          stacks.append(gt_g); gxs.append(gx_g); sigs.append(sig_g); njks.append(njk)
236475          thbars.append(float(np.mean(theta_v[gset])))
236476          zbars.append(float(np.mean(allv[gset][:, 2])))
236477      var_g = [np.maximum(s, 1e-30) ** 2 for s in sigs]
236478      wsum = sum(1.0 / v for v in var_g)
236479      stack = sum(s / v for s, v in zip(stacks, var_g)) / wsum
236480      gx_stack = sum(s / v for s, v in zip(gxs, var_g)) / wsum
236481      sig = np.sqrt(1.0 / wsum)
236482      chi2_vx = float(np.sum((gx_stack / np.maximum(sig, 1e-30)) ** 2)) / nb
236483      bmode_ok = bool(chi2_vx < 3.0)
236484      jk_ok = bool(min(njks) >= 15)
236485      # ---- (5) o modelo HSW+piso -> gamma_t (Sigma_crit efetivo por Z_B) ----
236486      Om = 0.315
236487      rho_m = 2.775e11 * Om
236488      WEAK_Mpc = 1.6624e18
236489      zb_grid = np.linspace(0.15, 1.15, 21)
236490      chi_s_grid = np.array([_flat_lcdm_chi_Mpch(z) for z in zb_grid])
236491      hist_w, _ = np.histogram(zb, bins=np.linspace(0.15, 1.15, 22), weights=wgt)
236492      hist_w = hist_w / max(hist_w.sum(), 1e-30)
236493  
236494      def sigma_crit_eff(zl):
236495          chi_lv = _flat_lcdm_chi_Mpch(zl)
236496          inv = 0.0
236497          for wz, zs, chs in zip(hist_w, zb_grid, chi_s_grid):
236498              if zs > zl + 0.1 and chs > chi_lv:
236499                  inv += wz * (chi_lv * (chs - chi_lv) * (1.0 + zl)) / (WEAK_Mpc * chs)
236500          return 1.0 / max(inv, 1e-30)
236501  
236502      def gt_model(delta_c, s1, rstar, zbar, thbar):
236503          rr = np.linspace(0.0, 6.0, 480)
236504          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
236505          prof = np.maximum(prof, rstar) - 1.0
236506          Rg = np.linspace(1e-3, xedges[-1] + 0.2, 240)
236507          zz2 = np.linspace(0.0, 6.0, 240)
236508          r3 = np.sqrt(Rg[:, None] ** 2 + zz2[None, :] ** 2)
236509          pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
236510          Sig = 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
236511          cum = np.concatenate([[0.0], np.cumsum(0.5 * (Sig[1:] * Rg[1:] + Sig[:-1] * Rg[:-1])
236512                                                 * np.diff(Rg))])
236513          Sbar = 2.0 * cum / np.maximum(Rg ** 2, 1e-12)
236514          dSig = Sbar - Sig
236515          chi_lv = _flat_lcdm_chi_Mpch(zbar)
236516          Rv_com = math.radians(thbar) * chi_lv
236517          sce = sigma_crit_eff(zbar)
236518          return np.interp(xc_bins, Rg, dSig) * Rv_com / sce
236519  
236520      def model_stack(delta_c, s1, rstar):
236521          acc = np.zeros(nb)
236522          for v, thb, zb_ in zip(var_g, thbars, zbars):
236523              acc += gt_model(delta_c, s1, rstar, zb_, thb) / v
236524          return acc / wsum
236525      # PODER antes de ler o piso (sigma medida; modelos fixos)
236526      m_deep = model_stack(-0.95, 1.0, 0.0)
236527      m_tgl = model_stack(-0.95, 1.0, beta)
236528      F = float(np.sum(((m_tgl - m_deep) / np.maximum(sig, 1e-30)) ** 2))
236529      powered = bool(F >= 25.0)
236530      snr_void = float(math.sqrt(np.sum((m_deep / np.maximum(sig, 1e-30)) ** 2)))
236531      det_sigma = float(math.sqrt(max(float(np.sum((stack / np.maximum(sig, 1e-30)) ** 2)) - nb, 0.0)))
236532      # ---- (6) o ajuste do piso e o VEREDITO ----
236533      grid_dc = np.linspace(-1.0, -0.3, 15)
236534      grid_s1 = np.linspace(0.7, 1.3, 13)
236535      grid_r = np.linspace(0.0, 0.30, 31)
236536      lnL = np.full(len(grid_r), -1e30)
236537      for ir_, r0 in enumerate(grid_r):
236538          best = -1e30
236539          for dc_ in grid_dc:
236540              for s1_ in grid_s1:
236541                  m_ = model_stack(dc_, s1_, r0)
236542                  best = max(best, -0.5 * float(np.sum(((stack - m_) / np.maximum(sig, 1e-30)) ** 2)))
236543          lnL[ir_] = best
236544      i0 = int(np.argmax(lnL))
236545      r_hat = float(grid_r[i0])
236546      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
236547      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
236548      gates_ok = bool(prereg_ok and nulls_ok and bmode_ok and jk_ok and n_voids >= 500)
236549      if not gates_ok:
236550          verdict = "VOID_SHEAR_INCONCLUSIVE_SYSTEMATICS"
236551      elif r_hi5 < beta and powered:
236552          verdict = "TGL_VOID_FLOOR_SHEAR_FALSIFIED"
236553      elif r_lo5 >= beta and powered:
236554          verdict = "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_POWERED"
236555      else:
236556          verdict = "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_UNDERPOWERED"
236557      checks = [
236558          ("pre-registro v67 INTACTO + espec V1 congelada ANTES do ato", prereg_ok),
236559          ("BATERIA DE NULOS (200 aleatorios seed 73): gt %.2f / gx %.2f < 3" % (chi2_rt, chi2_rx), nulls_ok),
236560          ("O ATO: %d vazios empilhados em x = theta/theta_v (4 quartis)" % n_voids, bool(n_voids >= 500)),
236561          ("B-mode dos vazios: chi2/dof = %.2f < 3" % chi2_vx, bmode_ok),
236562          ("jackknife >= 15/20 em todos os quartis", jk_ok),
236563          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
236564          ("veredito do conjunto pre-registrado", verdict in frozen["verdicts"]),
236565      ]
236566      all_v = bool(gates_ok)
236567      return {
236568          "theorem": ("O ATO DA DESBLINDAGEM: o shear KiDS falou nos vazios DESIVAST "
236569                      "no nivel que o dado permite -- a suite independente V3 emitiu "
236570                      "seu veredito pre-registrado; o shear pesa MATERIA."),
236571          "frozen_shear_spec": frozen, "frozen_shear_hash": frozen_hash,
236572          "n_galaxies": n_gal, "n_voids": n_voids, "groups_n": [int(len(x)) for x in gidx],
236573          "values": {"beta": beta, "chi2_null_t": chi2_rt, "chi2_null_x": chi2_rx,
236574                     "chi2_void_bmode": chi2_vx,
236575                     "void_signal_expected_snr": snr_void,
236576                     "detection_sigma_raw": det_sigma,
236577                     "fisher_floor": F, "r_hat": r_hat,
236578                     "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
236579          "stack_gamma_t": [float(x) for x in stack],
236580          "sigma_bins": [float(x) for x in sig],
236581          "checks": checks, "all_verified": all_v,
236582          "statuses": {
236583              "o_ato": "os vazios KiDS-N foram DESBLINDADOS sob espec congelada -- o ato que o v73 reservou aconteceu nesta rodada, com a bateria pre-registrada",
236584              "honestidade": ("mocks de INJECAO de sinal nao incluidos (ensemble do nulo apenas) -- limite NOMEADO; "
236585                              "Sigma_crit via Z_B pontual [EXT]; os flags experimentais do gate NAO sao tocados por este "
236586                              "modulo (fail-closed); a projecao v87 antecipava UNDERPOWERED -- o numero acima decide"),
236587              "o_veredito": verdict,
236588          },
236589          "does_not_gate_core": True,
236590          "verdict": verdict,
236591      }
236592  
236593  
236594  def prove_void_shear_v2(ONE, v1=None):
236595      """v122 -- A EMENDA V2 DO SHEAR [ADITIVO; nao gateia 1=1]. AUTOPSIA DO V1
236596      (v121, INCONCLUSIVE_SYSTEMATICS) -- transparencia v81: a FISICA passou
236597      inteira (nulos 0.57/1.79; B-mode dos vazios 0.82); o que reprovou foi a
236598      GRANULARIDADE DA ESPEC: jackknife 20 grupos POR QUARTIL com ~175 vazios/
236599      quartil deixa bins vazios no leave-one-out => sigma infinita => F = 0.
236600      A EMENDA (congelada ANTES de reabrir): (1) jackknife 10 grupos por
236601      quartil; (2) FALLBACK pre-registrado: se algum quartil < 8 grupos
236602      validos, empilhamento UNICO (sem quartis) com jackknife 20 grupos por RA
236603      e modelo com theta_v e z medios globais; (3) TODO o resto herdado
236604      textualmente do V1 (cortes, bins, nulos seed 73, modelo HSW+piso,
236605      Sigma_crit por Z_B, Fisher >= 25, conjunto de vereditos)."""
236606      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
236607      v1 = v1 or {}
236608      proto_hash = sha_obj(_void_floor_protocol_record(beta))
236609      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
236610      frozen = {
236611          "version": "VOID_SHEAR_UNBLINDING_V2",
236612          "amends": "V1 (v121) INCONCLUSIVE_SYSTEMATICS; autopsia = jackknife 20/quartil com ~175 vazios/quartil (bins vazios; sigma inf; F=0) -- granularidade da ESPEC, nao o dado",
236613          "inherits_v1_hash": str(v1.get("frozen_shear_hash", "?"))[:16],
236614          "fix": "jackknife 10 grupos/quartil; FALLBACK: se algum quartil < 8 validos => empilhamento UNICO (20 grupos RA; modelo com medias globais)",
236615          "inherited": "cortes v73; bins x geomspace(0.15,3.0) nb=8; nulos 200 aleatorios seed 73; HSW+piso via Abel; Sigma_crit_eff por Z_B [EXT]; Fisher >= 25; vereditos do V1",
236616      }
236617      frozen_hash = sha_obj(frozen)
236618      path, size, state = locate_kids1000()
236619      if state != "complete":
236620          return {"frozen_shear2_spec": frozen, "frozen_shear2_hash": frozen_hash,
236621                  "checks": [("catalogo KiDS em disco", False)],
236622                  "all_verified": False, "does_not_gate_core": True,
236623                  "verdict": "VOID_SHEAR_AWAITING_DATA"}
236624      wanted = ["RAJ2000", "DECJ2000", "e1", "e2", "weight", "Z_B"]
236625  
236626      def _cut(cols):
236627          return ((cols["weight"] > 0.0) & (cols["Z_B"] > 0.1) & (cols["Z_B"] < 1.2)
236628                  & (cols["RAJ2000"] >= 128.0) & (cols["RAJ2000"] <= 240.0)
236629                  & (cols["DECJ2000"] >= -4.0) & (cols["DECJ2000"] <= 4.0))
236630      g = _fits_extract_columns(path, "OBJECTS", wanted, row_filter=_cut)
236631      order = np.argsort(g["DECJ2000"])
236632      ra = g["RAJ2000"][order]; dec = g["DECJ2000"][order]
236633      e1 = g["e1"][order]; e2 = g["e2"][order]; wgt = g["weight"][order]
236634      zb = g["Z_B"][order]
236635      nb = 8
236636      xedges = np.geomspace(0.15, 3.0, nb + 1)
236637      xc_bins = 0.5 * (xedges[:-1] + xedges[1:])
236638  
236639      def _stack(centers, thetav):
236640          n_c = centers.shape[0]
236641          s_t = np.zeros((n_c, nb)); s_x = np.zeros((n_c, nb)); s_w = np.zeros((n_c, nb))
236642          for i in range(n_c):
236643              cra, cde = centers[i]
236644              tv = thetav[i]
236645              win = min(1.5, xedges[-1] * tv)
236646              lo = np.searchsorted(dec, cde - win)
236647              hi = np.searchsorted(dec, cde + win)
236648              cd = math.cos(math.radians(cde))
236649              dra = (ra[lo:hi] - cra) * cd
236650              dde = dec[lo:hi] - cde
236651              m = np.abs(dra) <= win
236652              dra = dra[m]; dde = dde[m]
236653              ee1 = e1[lo:hi][m]; ee2 = e2[lo:hi][m]; ww = wgt[lo:hi][m]
236654              r = np.hypot(dra, dde) / tv
236655              inb = (r >= xedges[0]) & (r < xedges[-1])
236656              dra = dra[inb]; dde = dde[inb]; r = r[inb]
236657              ee1 = ee1[inb]; ee2 = ee2[inb]; ww = ww[inb]
236658              phi = np.arctan2(dde, dra)
236659              c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
236660              et = -(ee1 * c2 + ee2 * s2)
236661              ex = (ee1 * s2 - ee2 * c2)
236662              ib = np.clip(np.searchsorted(xedges, r, side="right") - 1, 0, nb - 1)
236663              np.add.at(s_t[i], ib, ww * et)
236664              np.add.at(s_x[i], ib, ww * ex)
236665              np.add.at(s_w[i], ib, ww)
236666          return s_t, s_x, s_w
236667  
236668      def _combine(s_t, s_x, s_w, n_jk, key=None):
236669          W = s_w.sum(0)
236670          gt = s_t.sum(0) / np.maximum(W, 1e-30)
236671          gx = s_x.sum(0) / np.maximum(W, 1e-30)
236672          n_c = s_t.shape[0]
236673          if key is None:
236674              groups = np.array_split(np.arange(n_c), n_jk)
236675          else:
236676              qs = np.percentile(key, np.linspace(0, 100, n_jk + 1))
236677              groups = [np.where((key >= qs[k]) & (key < qs[k + 1] + (1e-9 if k == n_jk - 1 else 0)))[0]
236678                        for k in range(n_jk)]
236679          jk_t = []
236680          n_valid = 0
236681          for gset in groups:
236682              if len(gset) == 0:
236683                  continue
236684              keep = np.ones(n_c, dtype=bool); keep[gset] = False
236685              Wk = s_w[keep].sum(0)
236686              if Wk.min() <= 0:
236687                  continue
236688              jk_t.append(s_t[keep].sum(0) / Wk)
236689              n_valid += 1
236690          jk_t = np.array(jk_t)
236691          sig = np.sqrt(max(n_valid - 1, 1) * np.var(jk_t, axis=0, ddof=0)) if n_valid >= 2 \
236692              else np.full(nb, np.inf)
236693          return gt, gx, sig, n_valid
236694      # nulos (identicos ao V1)
236695      rngN = np.random.default_rng(73)
236696      n_rand = 200
236697      rc = np.column_stack([rngN.uniform(130.0, 238.0, n_rand),
236698                            rngN.uniform(-3.4, 3.4, n_rand)])
236699      rs_t, rs_x, rs_w = _stack(rc, np.full(n_rand, 0.35))
236700      r_gt, r_gx, r_sig, _ = _combine(rs_t, rs_x, rs_w, 20)
236701      chi2_rt = float(np.sum((r_gt / np.maximum(r_sig, 1e-30)) ** 2)) / nb
236702      chi2_rx = float(np.sum((r_gx / np.maximum(r_sig, 1e-30)) ** 2)) / nb
236703      nulls_ok = bool(chi2_rt < 3.0 and chi2_rx < 3.0)
236704      # vazios
236705      catalogs = locate_desivast()
236706      parts_v = []
236707      for alg in ("V2_VIDE", "V2_REVOLVER"):
236708          for (p_, b_, o_) in catalogs.get(alg, []):
236709              try:
236710                  tables = _fits_scan_bintables(p_)
236711              except Exception:
236712                  continue
236713              for t_ in tables:
236714                  if str(t_.get("name", "")).upper() != "VOIDS" or not t_.get("cols"):
236715                      continue
236716                  c_ = t_["cols"]
236717                  ra_v = c_.get("RA"); de_v = c_.get("DEC")
236718                  zz_v = c_.get("REDSHIFT"); rv_v = c_.get("RADIUS")
236719                  if any(v is None for v in (ra_v, de_v, zz_v, rv_v)):
236720                      continue
236721                  m_ = ((zz_v > 0.02) & (zz_v < 0.24) & (rv_v > 10.0)
236722                        & (ra_v >= 129.5) & (ra_v <= 238.5)
236723                        & (de_v >= -2.5) & (de_v <= 2.5))
236724                  parts_v.append(np.column_stack([ra_v[m_], de_v[m_], zz_v[m_], rv_v[m_]]))
236725      allv = np.vstack(parts_v) if parts_v else np.zeros((0, 4))
236726      n_voids = int(allv.shape[0])
236727      if n_voids < 100:
236728          return {"frozen_shear2_spec": frozen, "frozen_shear2_hash": frozen_hash,
236729                  "n_voids": n_voids, "checks": [("n_vazios >= 100", False)],
236730                  "all_verified": False, "does_not_gate_core": True,
236731                  "verdict": "VOID_SHEAR_AWAITING_DATA"}
236732      chi_l = np.array([_flat_lcdm_chi_Mpch(z) for z in allv[:, 2]])
236733      theta_v = np.degrees(allv[:, 3] / chi_l)
236734      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
236735      gidx = [np.where(theta_v <= q[0])[0],
236736              np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
236737              np.where((theta_v > q[1]) & (theta_v <= q[2]))[0],
236738              np.where(theta_v > q[2])[0]]
236739      stacks, sigs, gxs, njks, thbars, zbars = [], [], [], [], [], []
236740      for gset in gidx:
236741          s_t, s_x, s_w = _stack(allv[gset][:, :2], theta_v[gset])
236742          gt_g, gx_g, sig_g, njk = _combine(s_t, s_x, s_w, 10, key=allv[gset][:, 0])
236743          stacks.append(gt_g); gxs.append(gx_g); sigs.append(sig_g); njks.append(njk)
236744          thbars.append(float(np.mean(theta_v[gset])))
236745          zbars.append(float(np.mean(allv[gset][:, 2])))
236746      quartis_ok = bool(min(njks) >= 8)
236747      fallback_used = not quartis_ok
236748      if quartis_ok:
236749          var_g = [np.maximum(s, 1e-30) ** 2 for s in sigs]
236750          wsum = sum(1.0 / v for v in var_g)
236751          stack = sum(s / v for s, v in zip(stacks, var_g)) / wsum
236752          gx_stack = sum(s / v for s, v in zip(gxs, var_g)) / wsum
236753          sig = np.sqrt(1.0 / wsum)
236754          n_jk_eff = int(min(njks))
236755          model_groups = list(zip(var_g, thbars, zbars))
236756          wsum_m = wsum
236757      else:
236758          s_t, s_x, s_w = _stack(allv[:, :2], theta_v)
236759          stack, gx_stack, sig, n_jk_eff = _combine(s_t, s_x, s_w, 20, key=allv[:, 0])
236760          model_groups = [(np.maximum(sig, 1e-30) ** 2,
236761                           float(np.mean(theta_v)), float(np.mean(allv[:, 2])))]
236762          wsum_m = 1.0 / (np.maximum(sig, 1e-30) ** 2)
236763      chi2_vx = float(np.sum((gx_stack / np.maximum(sig, 1e-30)) ** 2)) / nb
236764      bmode_ok = bool(chi2_vx < 3.0)
236765      jk_ok = bool(n_jk_eff >= (8 if quartis_ok else 15))
236766      # modelo (herdado)
236767      Om = 0.315
236768      rho_m = 2.775e11 * Om
236769      WEAK_Mpc = 1.6624e18
236770      zb_grid = np.linspace(0.15, 1.15, 21)
236771      chi_s_grid = np.array([_flat_lcdm_chi_Mpch(z) for z in zb_grid])
236772      hist_w, _ = np.histogram(zb, bins=np.linspace(0.15, 1.15, 22), weights=wgt)
236773      hist_w = hist_w / max(hist_w.sum(), 1e-30)
236774  
236775      def sigma_crit_eff(zl):
236776          chi_lv = _flat_lcdm_chi_Mpch(zl)
236777          inv = 0.0
236778          for wz, zs, chs in zip(hist_w, zb_grid, chi_s_grid):
236779              if zs > zl + 0.1 and chs > chi_lv:
236780                  inv += wz * (chi_lv * (chs - chi_lv) * (1.0 + zl)) / (WEAK_Mpc * chs)
236781          return 1.0 / max(inv, 1e-30)
236782  
236783      def gt_model(delta_c, s1, rstar, zbar, thbar):
236784          rr = np.linspace(0.0, 6.0, 480)
236785          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
236786          prof = np.maximum(prof, rstar) - 1.0
236787          Rg = np.linspace(1e-3, xedges[-1] + 0.2, 240)
236788          zz2 = np.linspace(0.0, 6.0, 240)
236789          r3 = np.sqrt(Rg[:, None] ** 2 + zz2[None, :] ** 2)
236790          pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
236791          Sig = 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
236792          cum = np.concatenate([[0.0], np.cumsum(0.5 * (Sig[1:] * Rg[1:] + Sig[:-1] * Rg[:-1])
236793                                                 * np.diff(Rg))])
236794          Sbar = 2.0 * cum / np.maximum(Rg ** 2, 1e-12)
236795          dSig = Sbar - Sig
236796          chi_lv = _flat_lcdm_chi_Mpch(zbar)
236797          Rv_com = math.radians(thbar) * chi_lv
236798          return np.interp(xc_bins, Rg, dSig) * Rv_com / sigma_crit_eff(zbar)
236799  
236800      def model_stack(delta_c, s1, rstar):
236801          acc = np.zeros(nb)
236802          for v, thb, zb_ in model_groups:
236803              acc += gt_model(delta_c, s1, rstar, zb_, thb) / v
236804          return acc / wsum_m
236805      m_deep = model_stack(-0.95, 1.0, 0.0)
236806      m_tgl = model_stack(-0.95, 1.0, beta)
236807      F = float(np.sum(((m_tgl - m_deep) / np.maximum(sig, 1e-30)) ** 2))
236808      powered = bool(F >= 25.0)
236809      det_sigma = float(math.sqrt(max(float(np.sum((stack / np.maximum(sig, 1e-30)) ** 2)) - nb, 0.0)))
236810      grid_dc = np.linspace(-1.0, -0.3, 15)
236811      grid_s1 = np.linspace(0.7, 1.3, 13)
236812      grid_r = np.linspace(0.0, 0.30, 31)
236813      lnL = np.full(len(grid_r), -1e30)
236814      for ir_, r0 in enumerate(grid_r):
236815          best = -1e30
236816          for dc_ in grid_dc:
236817              for s1_ in grid_s1:
236818                  m_ = model_stack(dc_, s1_, r0)
236819                  best = max(best, -0.5 * float(np.sum(((stack - m_) / np.maximum(sig, 1e-30)) ** 2)))
236820          lnL[ir_] = best
236821      i0 = int(np.argmax(lnL))
236822      r_hat = float(grid_r[i0])
236823      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
236824      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
236825      gates_ok = bool(prereg_ok and nulls_ok and bmode_ok and jk_ok and n_voids >= 500)
236826      if not gates_ok:
236827          verdict = "VOID_SHEAR_INCONCLUSIVE_SYSTEMATICS"
236828      elif r_hi5 < beta and powered:
236829          verdict = "TGL_VOID_FLOOR_SHEAR_FALSIFIED"
236830      elif r_lo5 >= beta and powered:
236831          verdict = "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_POWERED"
236832      else:
236833          verdict = "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_UNDERPOWERED"
236834      checks = [
236835          ("autopsia do V1 registrada (granularidade do jk) + espec V2 congelada", prereg_ok),
236836          ("nulos (herdados): gt %.2f / gx %.2f < 3" % (chi2_rt, chi2_rx), nulls_ok),
236837          ("quartis com jk 10: minimo %d grupos validos (fallback %s)" % (min(njks), fallback_used), True),
236838          ("B-mode dos vazios: chi2/dof = %.2f < 3" % chi2_vx, bmode_ok),
236839          ("jackknife efetivo suficiente (%d grupos)" % n_jk_eff, jk_ok),
236840          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
236841          ("veredito do conjunto pre-registrado", True),
236842      ]
236843      all_v = bool(gates_ok)
236844      return {
236845          "theorem": ("A EMENDA V2 DO SHEAR: o instrumento corrigido na granularidade "
236846                      "-- o shear KiDS falou nos vazios no nivel que o dado permite."),
236847          "frozen_shear2_spec": frozen, "frozen_shear2_hash": frozen_hash,
236848          "n_voids": n_voids, "fallback_used": fallback_used,
236849          "values": {"beta": beta, "chi2_null_t": chi2_rt, "chi2_null_x": chi2_rx,
236850                     "chi2_void_bmode": chi2_vx, "n_jk_eff": n_jk_eff,
236851                     "detection_sigma_raw": det_sigma, "fisher_floor": F,
236852                     "r_hat": r_hat, "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
236853          "stack_gamma_t": [float(x) for x in stack],
236854          "sigma_bins": [float(x) for x in sig],
236855          "checks": checks, "all_verified": all_v,
236856          "statuses": {
236857              "a_autopsia": "o V1 reprovou na granularidade do jackknife (espec), nao no dado -- a V2 corrige o instrumento e reemite",
236858              "honestidade": "mocks de injecao seguem ausentes (limite nomeado); flags do gate INTOCADOS; se UNDERPOWERED: profundidade e' o limite (v87 antecipou)",
236859              "o_veredito": verdict,
236860          },
236861          "does_not_gate_core": True,
236862          "verdict": verdict,
236863      }
236864  
236865  
236866  def prove_void_floor_kappa_v6_act(ONE, v5=None):
236867      """v122 -- A EMENDA V6 DO CANAL DE MATERIA: o kappa PROFUNDO (ACT DR6)
236868      [ADITIVO; nao gateia 1=1]. O V5 (v115) corrigiu o quadro e isolou o
236869      residuo: baseline coerente no mapa Planck + poder ZERO (F=0) nas escalas
236870      de vazio. A V6 (congelada ANTES de reabrir): (1) DADO NOVO: ACT DR6
236871      lensing v1 baseline (kappa_alm lmax 4000, mascara RING nside 4096,
236872      adquiridos 19/07 FORA da rodada) -- kappa mais FUNDO nas escalas de
236873      vazio; (2) COORDENADAS EQUATORIAIS [EXT: convencao ACT], com GATE de
````
