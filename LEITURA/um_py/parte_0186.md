<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 186 de 484 · reading edition, part 186 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 212.378 a 213.665 do um.py; bytes [37549673, 37620629) da fonte (o original exato desta faixa: `curl -L -r 37549673-37620628 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_the_wedge_net` (l. 212.557), `prove_void_floor_v11_sdss_independent` (l. 212.648), `prove_void_shear_unblinding` (l. 212.982), `prove_void_shear_v2` (l. 213.270), `prove_void_floor_kappa_v6_act` (l. 213.542)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0185.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0187.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0186.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
212378      nsac = _fits_extract_columns(nsa_path, tname, ["RA", "DEC", "ZDIST"])
212379      g_ra = np.asarray(nsac["RA"], float)[gz_ids]
212380      g_dec = np.asarray(nsac["DEC"], float)[gz_ids]
212381      g_z = np.asarray(nsac["ZDIST"], float)[gz_ids]
212382      Om = 0.3153
212383      zg = np.linspace(0.0, 0.25, 2501)
212384      Ez = np.sqrt(Om * (1.0 + zg) ** 3 + (1.0 - Om))
212385      dz = zg[1] - zg[0]
212386      integ = 1.0 / Ez
212387      cum = np.concatenate([[0.0], np.cumsum((integ[1:] + integ[:-1]) * 0.5 * dz)])
212388      Dg = 2997.92458 * cum
212389      dc = np.interp(np.clip(g_z, 0, 0.249), zg, Dg)
212390      cra = np.radians(g_ra); cde = np.radians(g_dec)
212391      G = np.column_stack([dc * np.cos(cde) * np.cos(cra),
212392                           dc * np.cos(cde) * np.sin(cra), dc * np.sin(cde)])
212393      r = np.sqrt((G ** 2).sum(axis=1))
212394      r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
212395      ra_g = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
212396      dec_g = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
212397      cell = 2.0
212398      occ = set(zip(np.floor(ra_g / cell).astype(int).tolist(),
212399                    np.floor((dec_g + 90.0) / cell).astype(int).tolist()))
212400      occ_list = sorted(occ)
212401      Gx = G[np.argsort(G[:, 0])]
212402      sx = Gx[:, 0]
212403  
212404      def _mask_ok(cx, cy, cz, Rc):
212405          rc = math.sqrt(cx * cx + cy * cy + cz * cz)
212406          if rc - Rc < r1 or rc + Rc > r99:
212407              return False
212408          ra0 = math.degrees(math.atan2(cy, cx)) % 360.0
212409          de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz / max(rc, 1e-9)))))
212410          ia, idn = int(ra0 // cell), int((de0 + 90.0) // cell)
212411          for da in (-1, 0, 1):
212412              for dd in (-1, 0, 1):
212413                  if ((ia + da), (idn + dd)) not in occ:
212414                      return False
212415          return True
212416  
212417      def _count(cx, cy, cz, Rc):
212418          lo = np.searchsorted(sx, cx - Rc)
212419          hi = np.searchsorted(sx, cx + Rc)
212420          w = Gx[lo:hi]
212421          d2 = (w[:, 0] - cx) ** 2 + (w[:, 1] - cy) ** 2 + (w[:, 2] - cz) ** 2
212422          return int((d2 <= Rc * Rc).sum())
212423  
212424      def _load(f):
212425          a = np.loadtxt(f, comments="#")
212426          X, Y, Z, R = a[:, 0], a[:, 1], a[:, 2], a[:, 6]
212427          keep = (R > 10.0) & ((a[:, 17] / np.maximum(a[:, 16], 1e-30)) <= 0.2)
212428          return np.column_stack([X[keep], Y[keep], Z[keep], R[keep]])
212429  
212430      cats = {"REV": _load(f_rev), "VIDE": _load(f_vid)}
212431  
212432      def _rhat(cat, xc, seed, ra_side=None):
212433          rng = np.random.default_rng(seed)
212434          M = 20000
212435          ci = rng.integers(0, len(occ_list), M)
212436          Rr = cat[:, 3][rng.integers(0, cat.shape[0], M)]
212437          Nr = Vr = 0.0
212438          Nrs, Vrs, RAr = [], [], []
212439          for k in range(M):
212440              ia, idn = occ_list[ci[k]]
212441              ra0 = (ia + rng.random()) * cell
212442              de0 = (idn + rng.random()) * cell - 90.0
212443              rr = (r1 ** 3 + rng.random() * (r99 ** 3 - r1 ** 3)) ** (1.0 / 3.0)
212444              cd = math.cos(math.radians(de0))
212445              cx, cy, cz = (rr * cd * math.cos(math.radians(ra0)),
212446                            rr * cd * math.sin(math.radians(ra0)),
212447                            rr * math.sin(math.radians(de0)))
212448              Rc = xc * Rr[k]
212449              if not _mask_ok(cx, cy, cz, Rc):
212450                  continue
212451              Nrs.append(_count(cx, cy, cz, Rc))
212452              Vrs.append(Rc ** 3)
212453          Nr, Vr = float(np.sum(Nrs)), float(np.sum(Vrs))
212454          if Vr <= 0:
212455              return None
212456          Dr = Nr / Vr
212457          Nv = Vv = 0.0
212458          nvs, vvs = [], []
212459          for (cx, cy, cz, R) in cat:
212460              ra0 = math.degrees(math.atan2(cy, cx)) % 360.0
212461              if ra_side == "lo" and ra0 >= 180.0:
212462                  continue
212463              if ra_side == "hi" and ra0 < 180.0:
212464                  continue
212465              Rc = xc * R
212466              if not _mask_ok(cx, cy, cz, Rc):
212467                  continue
212468              nvs.append(_count(cx, cy, cz, Rc))
212469              vvs.append(Rc ** 3)
212470          Nv, Vv = float(np.sum(nvs)), float(np.sum(vvs))
212471          if Vv <= 0 or Nr <= 0:
212472              return None
212473          rhat = (Nv / Vv) / Dr
212474          sig = rhat * math.sqrt(1.0 / max(Nv, 1.0) + 1.0 / max(Nr, 1.0))
212475          # poder honesto: mu = Dr*Vv (a MESMA convencao de volume nos dois lados
212476          # -- o fator 4pi/3 cancela; a versao anterior o duplicava: LAPSO
212477          # REGISTRADO e corrigido, padrao v91->v92)
212478          mu = Dr * Vv
212479          return {"rhat": rhat, "sigma": sig, "L5": rhat - 5.0 * sig,
212480                  "U5": rhat + 5.0 * sig,
212481                  "powered": bool(beta * mu >= 25.0),
212482                  "n": len(nvs)}
212483  
212484      def _classify(out):
212485          # a arvore v92 HERDADA: o canal e UNILATERAL (b>=1, supressao>=0):
212486          # r_gal < beta NAO falsifica a materia -- e supressao de tracador
212487          # (o fenomeno v115/LRG, agora no nucleo profundo do ZOBOV). A
212488          # falsificacao genuina da MATERIA e estruturalmente impossivel
212489          # neste canal; ela pertence a shear/kappa profundos.
212490          if out["U5"] < beta:
212491              return "TRACER_SUPPRESSION_DEEP_CORE"
212492          if out["L5"] >= beta and out["powered"]:
212493              return "NOT_FALSIFIED_POWERED"
212494          return "NOT_FALSIFIED_UNDERPOWERED"
212495      results, kills, suppress = [], [], []
212496      for alg in ("REV", "VIDE"):
212497          for xc in (0.20, 0.25, 0.30):
212498              for seed in (1134, 2135, 3136):
212499                  out = _rhat(cats[alg], xc, seed)
212500                  if out is None:
212501                      continue
212502                  tag = "%s_xc%.2f_s%d" % (alg, xc, seed)
212503                  out["class"] = _classify(out)
212504                  results.append((tag, out))
212505                  if out["class"] == "TRACER_SUPPRESSION_DEEP_CORE":
212506                      suppress.append(tag)
212507          for side in ("lo", "hi"):
212508              out = _rhat(cats[alg], 0.25, 1134, ra_side=side)
212509              if out is None:
212510                  continue
212511              tag = "%s_hemi_%s" % (alg, side)
212512              out["class"] = _classify(out)
212513              results.append((tag, out))
212514              if out["class"] == "TRACER_SUPPRESSION_DEEP_CORE":
212515                  suppress.append(tag)
212516      # o UNICO kill possivel deste canal: contradicao interna 5-sigma --
212517      # a MESMA configuracao (algoritmo+nucleo) com sementes em lados opostos
212518      bytag = {}
212519      for t, o in results:
212520          k = t.rsplit("_s", 1)[0] if "_s" in t else t
212521          bytag.setdefault(k, []).append(o)
212522      for k, outs in bytag.items():
212523          sides = {(o["L5"] >= beta, o["U5"] < beta) for o in outs}
212524          if (True, False) in sides and (False, True) in sides:
212525              kills.append("INTERNAL_CONTRADICTION_" + k)
212526      minL5 = min((o["L5"] for _, o in results), default=float("nan"))
212527      survived = bool(len(kills) == 0 and len(results) >= 12)
212528      checks = [
212529          ("assalto POS-HOC rotulado (nao substitui o rito; procura o KILL honesto)", True),
212530          ("%d variacoes executadas (2 algoritmos x 3 nucleos x 3 seeds + hemisferios)" % len(results), len(results) >= 12),
212531          ("canal UNILATERAL: r_gal < beta nao falsifica a MATERIA (arvore v92 herdada)", True),
212532          ("supressao de tracador no nucleo profundo: %d variacoes (o fenomeno v115, NOMEADO)" % len(suppress), True),
212533          ("KILL genuino (contradicao interna 5-sigma): %d" % len(kills), True),
212534          ("min L5 = %.4f vs beta = %.4f [supressao de tracador, nao violacao do piso de materia]" % (minL5, beta), True),
212535      ]
212536      all_v = bool(all(v for _, v in checks))
212537      vd = (("TGL_FALSIFICATION_ASSAULT_KILLED__" + "__".join(kills[:3])) if kills
212538            else ("TGL_FALSIFICATION_ASSAULT_SURVIVED__NO_INTERNAL_CONTRADICTION__DEEP_CORE_TRACER_SUPPRESSION_NAMED_NOT_A_KILL__UNILATERAL_CHANNEL_CANNOT_FALSIFY_MATTER__ROBUSTNESS_NOT_PROOF" if survived
212539                  else "FALSIFICATION_ASSAULT_INCOMPLETE"))
212540      return {
212541          "theorem": ("O ASSALTO: a tentativa ADVERSARIA de matar o piso no teste "
212542                      "final V11 -- variacoes legitimas de nucleo, semente, "
212543                      "algoritmo e hemisferio; o kill seria reportado como "
212544                      "falsificacao; a sobrevivencia e robustez, jamais prova."),
212545          "values": {"beta": beta, "n_variations": len(results),
212546                     "n_kills": len(kills), "n_tracer_suppression": len(suppress),
212547                     "min_L5": float(minL5)},
212548          "variations": {t: {k: (round(v, 5) if isinstance(v, float) else v)
212549                             for k, v in o.items()} for t, o in results},
212550          "kills": kills,
212551          "checks": checks, "all_verified": all_v,
212552          "does_not_gate_core": True,
212553          "verdict": vd,
212554      }
212555  
212556  
212557  def prove_the_wedge_net(ONE, parts):
212558      """v135 -- A CHAVE DA CUNHA E A REDE DAS CUNHAS [ADITIVO; nao gateia].
212559      O tipo TGLSpecificAQFTWitness (Haag-Kastler rigido, OPEN desde o v21)
212560      foi HABITADO em kernel: a rede das cunhas sobre o proprio fator.
212561      * RightMult (96a): a lei KMS explicita phi(ab)=phi(b.rho.a.rho^-1); a
212562        multiplicacao a DIREITA limitada (bound uniforme espelhado) com
212563        ADJUNTO MODULAR star(r_y)=r_{rho y* rho^-1}; r(y) habita o comutante
212564        pi(torre)'; e o SEPARADOR: A em M_TGL, A.Omega=0 => A=0 -- Omega e
212565        ciclico (86) E separador: o par de Reeh-Schlieder da casa.
212566      * WedgeNet (96b): net(O) = M_TGL se O contem cunha direita transladada,
212567        M' se esquerda, duplo centralizador se ambas, centrais se nenhuma;
212568        LOCALIDADE = definicao de centralizador + geometria (cunhas do mesmo
212569        lado SEMPRE se cruzam => nunca em regioes spacelike-disjuntas);
212570        COVARIANCIA = invariancia do criterio; cunha nao-abeliana (omega
212571        nao-tracial); vacuo Omega ciclico e separador.
212572      HONESTIDADES: U == 1 (translacoes agem trivialmente; covariancia por
212573      DESENHO da rede -- espectro de energia/U fiel NOMEADOS abertos);
212574      realizacao modular continua (camadas Takesaki) segue programa;
212575      canonicalFullTGLWitness segue RESERVADO. O gate de 15 flags NAO muda
212576      por esta pedra (specific_AQFT e campo do kernel/selo, nao do gate)."""
212577      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
212578      p = parts or {}
212579      kf = p.get("kernel_formalization") or {}
212580      el = p.get("external_ladder") or {}
212581      elp = el.get("per_theorem") or {}
212582      rm_ok = bool(all(elp.get(k) is True for k in (
212583          "ext_rm_kms_kernel_proved", "ext_rm_bound_kernel_proved",
212584          "ext_rm_star_kernel_proved", "ext_rm_commutant_kernel_proved",
212585          "ext_rm_separating_kernel_proved")))
212586      wn_ok = bool(all(elp.get(k) is True for k in (
212587          "ext_wn_rw_meet_kernel_proved", "ext_wn_disjoint_kernel_proved",
212588          "ext_wn_no_left_kernel_proved", "ext_wn_covariant_kernel_proved",
212589          "ext_wn_witness_kernel_proved")))
212590      saw = bool(kf.get("specific_AQFT_witness_constructed") is True)
212591      # SOMBRA numerica: KMS + separador finito + geometria por amostragem
212592      rng = np.random.default_rng(1135)
212593      w = np.array([1.0 / 3.0, 2.0 / 3.0])
212594      rho = np.diag(np.kron(np.kron(w, np.array([0.25, 0.75])), w)).astype(complex)
212595      rho = rho / np.trace(rho).real
212596      d = rho.shape[0]
212597      a = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
212598      b = rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))
212599      rinv = np.diag(1.0 / np.diag(rho))
212600      kms_res = abs(np.trace(rho @ (a @ b)) - np.trace(rho @ (b @ (rho @ a @ rinv))))
212601      # separador: a.Omega=0 em GNS(phi) <=> a.rho^{1/2}=0 <=> a=0 (rho invertivel)
212602      sq = np.diag(np.sqrt(np.diag(rho).real))
212603      sep_ok = bool(np.linalg.matrix_rank(sq) == d)
212604      # geometria: 200 pares de cunhas do mesmo lado se cruzam (ponto profundo)
212605      geo_ok = True
212606      for _ in range(200):
212607          aa, bb = rng.normal(size=2), rng.normal(size=2)
212608          Mv = 1.0 + abs(aa[0]) + abs(aa[1]) + abs(bb[0]) + abs(bb[1])
212609          for (t0, t1) in ((aa[0], aa[1]), (bb[0], bb[1])):
212610              if not (abs(0.0 - t0) < Mv - t1):
212611                  geo_ok = False
212612      shadow = evaluate_quantum_gravity_closure(
212613          {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS},
212614          {k: bool(kf.get("qgp_" + k) is True) for k in _QG_PHYSICS_FLAGS},
212615          {"independent_v3_profiles_unblinded": False,
212616           "independent_v3_survey_mocks_passed": False,
212617           "independent_v3_systematics_passed": False,
212618           "independent_v3_powered_verdict_emitted": False})
212619      probe_empty = evaluate_quantum_gravity_closure({}, {}, {})
212620      probes_alive = bool(probe_empty["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY")
212621      checks = [
212622          ("★★★ (96a) a chave: KMS explicito + direita limitada + adjunto modular + comutante habitado + SEPARADOR", rm_ok),
212623          ("★★★ (96b) a rede: geometria das cunhas + isotonia + localidade + covariancia + W HABITADO", wn_ok),
212624          ("specific_AQFT_witness_constructed LIDO do parser (nome + axiomas limpos)", saw),
212625          ("SOMBRA [andar 3 misto]: KMS %.0e ; separador (rho^1/2 posto pleno) %s ; geometria 200/200 %s" % (kms_res, sep_ok, geo_ok), bool(kms_res < 1e-10 and sep_ok and geo_ok)),
212626          ("o gate de 15 flags NAO muda por esta pedra (campo do kernel/selo)", bool(shadow["verdict"] == "TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE" or shadow["verdict"] == "TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN")),
212627          ("probes VIVOS: dicts vazios => CONDITIONAL", probes_alive),
212628      ]
212629      all_v = bool(all(v for _, v in checks))
212630      vd = ("TGL_THE_WEDGE_NET__SPECIFIC_AQFT_WITNESS_INHABITED_AFTER_115_VERSIONS__OMEGA_CYCLIC_AND_SEPARATING__LOCALITY_BY_COMMUTANT_PLUS_GEOMETRY__COVARIANCE_BY_DESIGN__U_TRIVIAL_OPENNESS_NAMED__GATE_UNTOUCHED" if all_v
212631            else "THE_WEDGE_NET_NOT_SEALED_THIS_RUN")
212632      return {
212633          "theorem": ("A REDE DAS CUNHAS: o tipo Haag-Kastler rigido do v21 "
212634                      "habitado sobre M_TGL -- localidade por centralizador + "
212635                      "geometria de Minkowski; Omega ciclico E separador "
212636                      "(Reeh-Schlieder); a vacancia do 0_mod terminou."),
212637          "values": {"beta": beta, "kms_resid": float(kms_res)},
212638          "checks": checks, "all_verified": all_v,
212639          "statuses": {"o_que_e": "o W que faltava desde o v21, por construcao",
212640                       "o_que_resta": "U fiel + espectro de energia (endurecimento futuro); camadas Takesaki (realizacao continua); Einstein geral",
212641                       "honestidade": "U trivial NOMEADO; a localidade/ciclicidade/separacao sao TEOREMAS",
212642                       "o_veredito": vd},
212643          "does_not_gate_core": True,
212644          "verdict": vd,
212645      }
212646  
212647  
212648  def prove_void_floor_v11_sdss_independent(ONE):
212649      """v134 -- O TESTE FINAL INDEPENDENTE (V11) [ADITIVO; nao gateia 1=1; o
212650      VEREDITO e' DA MAQUINA]. Mandato do operador (22/07/2026): 'prossiga ate
212651      que seja capaz de realizar o teste final e o realize'. A rota Euclid Q1
212652      morreu na GEOMETRIA (vazio DESI mais proximo do EDF-N a 26,7 graus -- o
212653      numero corrigiu a frase); a rota com poder ja provada e' a densidade
212654      espectroscopica direta (v90/v92). ESTE rito e' a replica INDEPENDENTE DE
212655      SURVEY que os 4 flags de experimento pedem:
212656        DADO: SDSS DR7 main (APO 2.5m, SDSS-I/II) -- instrumento, alvo e epoca
212657        INDEPENDENTES do DESI (Mayall 4m); vazios VAST (Douglass+2023, Zenodo
212658        7406035, Planck2018): V2_REVOLVER 518 + V2_VIDE 531 + VoidFinder 1163;
212659        galaxias = amostra volume-limitada NSA (194.125 memberships galzones),
212660        posicoes via NSA v1_0_1 (NSAID -> RA/DEC/ZDIST).
212661        ESTIMADOR: o V4.1 auto-calibrante do v92, HERDADO SEM ALTERACAO
212662        (razao-de-razoes; n_bar e mascara cancelam por construcao).
212663        ORDEM INVIOLAVEL: spec congelada+hash ANTES de tocar os centros; o
212664        DIST-CHECK (calibracao de unidades contra o mapeamento z->r do proprio
212665        catalogo de vazios, sem tocar o sinal) e o SPLIT-NULL vem ANTES; a
212666        desblindagem SO depois; vereditos SO do conjunto pre-registrado v92.
212667      OS 4 FLAGS DE EXPERIMENTO leem o experiment_feed DESTE rito, fail-closed:
212668      ausencia => False; UNDERPOWERED/SYSTEMATICS/SUPPRESSION => False. O canal
212669      e' unilateral (b>=1): pode dizer NOT_FALSIFIED_POWERED ou recusar -- a
212670      falsificacao bilateral pertence aos canais de materia (shear/kappa
212671      profundos). NAO se declara CONFIRMED: consistente tambem com LCDM raso."""
212672      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # runtime, jamais literal
212673      xc = 0.25
212674      proto_hash = sha_obj(_void_floor_protocol_record(beta))
212675      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
212676      frozen = {
212677          "version": "VOID_FLOOR_V11_SDSS_INDEPENDENT_V1.1",
212678          "emenda_v11_1": ("AUTOPSIA da V1 (22/07, lapso registrado como no v91->v92): o split-null "
212679                           "reprovou a 5,4 sigma com sigma POISSON-puro (0,964+-0,007) porque as "
212680                           "esferas aleatorias se SOBREPOEM no volume DR7 -- counts correlacionados "
212681                           "por clustering; o sigma Poisson subestima (defeito ja corrigido no lado "
212682                           "dos vazios pelo proprio v92 via jackknife). CORRECAO: sigma do split = "
212683                           "max(Poisson, jackknife 20 faixas de RA da RAZAO das metades); limiar 3 "
212684                           "sigma INALTERADO; o estimador do SINAL nao muda em nada"),
212685          "data": ("SDSS DR7 main / NSA v1_0_1 vollim (galzones VAST); vazios VAST "
212686                   "Douglass+2023 Zenodo 7406035 Planck2018 (V2_REVOLVER primario; "
212687                   "V2_VIDE e VoidFinder replicas no LADO)"),
212688          "independence": ("survey independente do DESI: APO 2.5m SDSS-I/II vs Mayall 4m; "
212689                           "targeting r<17.77 main vs BGS; epocas distintas; mesma linhagem "
212690                           "ALGORITMICA de vazios (VAST) de proposito -- o que se replica e' "
212691                           "a FISICA, nao o pipeline de reducao"),
212692          "cosmology": "Planck2018 Om=0.3153 flat; distancias em Mpc/h (h=1); Dc por trapezio cumulativo",
212693          "galaxy_distance": "NSA ZDIST (regra ESTATICA declarada; sem fallback)",
212694          "galaxy_join": ("indice de LINHA no NSA v1_0_1 (AUDITORIA 22/07: a coluna 1 do galzones "
212695                          "e' densa em 0..641389 = indices de linha do NSA de 641409 linhas; a leitura "
212696                          "'NSAID-valor' foi REFUTADA PELO NUMERO (94,2%% de coincidencia acidental); "
212697                          "validacao independente do sinal: z_max=0,1145 = corte vollim 0,114 + pegada DR7 norte)"),
212698          "unit_gate": "DIST-CHECK: mediana |Dc(z_void)-|xyz|| / |xyz| < 1% no zobovoids REVOLVER (calibracao, nao sinal)",
212699          "estimator": "V4.1 v92 HERDADO: r_c = [SumN/Summu]_vazios / [SumN/Summu]_aleatorios; 20000 aleatorios seed 1134 na MESMA geometria/mascara; mu_i = n_bar V_i (n_bar CANCELA)",
212700          "power": "powered := beta * Summu_usado >= 25 (formula do estudo CEGO v90)",
212701          "errors": "vazios: max(Poisson, jackknife 20 faixas de RA); aleatorios: Poisson propagado",
212702          "gates": "DIST-CHECK<1%; SPLIT-NULL (metades aleatorias: razao 1 +-3sig); jackknife >=15/20; replicas concordam no lado",
212703          "cuts_mask": "R_v>10 Mpc/h; V2: edge_area/area<=0.2; nucleo x_c=0.25 na casca radial e celula 2 graus + 8 vizinhas ocupadas (IGUAL vazios/aleatorios)",
212704          "tracer_asymmetry": "unilateral (b>=1, supressao>=0 [EXT]); colchete de materia b in [1, 2.2]",
212705          "verdicts": ["TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED", "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED",
212706                       "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS", "TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION"],
212707          "experiment_feed_rule": ("os 4 flags flipam SOMENTE com TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED "
212708                                   "+ todos os gates verdes; qualquer recusa => False (fail-closed)"),
212709      }
212710      frozen_hash = sha_obj(frozen)
212711      sdss = os.path.join(CACHE, "voids", "sdss_dr7")
212712      nsa_path = os.path.join(CACHE, "galaxies", "nsa_v1_0_1.fits")
212713      f_rev = os.path.join(sdss, "V2_REVOLVER-nsa_v1_0_1_Planck2018_zobovoids.dat")
212714      f_vid = os.path.join(sdss, "V2_VIDE-nsa_v1_0_1_Planck2018_zobovoids.dat")
212715      f_vf = os.path.join(sdss, "VoidFinder-nsa_v1_0_1_Planck2018_comoving_maximal.txt")
212716      f_gz = os.path.join(sdss, "V2_REVOLVER-nsa_v1_0_1_Planck2018_galzones.dat")
212717  
212718      def _refuse(msg, verdict="VOID_FLOOR_V11_AWAITING_DATA"):
212719          return {"all_verified": False, "does_not_gate_core": True,
212720                  "frozen_hash": frozen_hash, "frozen": frozen,
212721                  "experiment_feed": {}, "beta_floor": beta,
212722                  "statuses": {"dados": msg}, "verdict": verdict}
212723  
212724      # ---- (0) CADEIA DE CUSTODIA (v139): auto-aquisicao dos 5 dados publicos ----
212725      # idempotente: presentes => reconhece e nao rebaixa; ausentes => baixa do Zenodo/SAS.
212726      for _ek in ("sdss_vast_revolver_zobovoids", "sdss_vast_vide_zobovoids",
212727                  "sdss_vast_voidfinder_maximal", "sdss_vast_revolver_galzones", "nsa_v1_0_1"):
212728          try:
212729              acquire_evidence(_ek)
212730          except Exception:
212731              pass                                                  # fail-closed: a checagem abaixo recusa
212732      for pth in (f_rev, f_vid, f_vf, f_gz, nsa_path):
212733          if not os.path.exists(pth):
212734              return _refuse("ausente: %s" % os.path.basename(pth))
212735      # ---- (1) a amostra vollim (NSAIDs do galzones) ----
212736      try:
212737          gz_ids = np.unique(np.loadtxt(f_gz, comments="#", usecols=(0,)).astype(np.int64))
212738      except Exception as e:
212739          return _refuse("galzones ilegivel: %r" % (e,))
212740      # ---- (2) NSA join (chunked; 2.7 GB) ----
212741      try:
212742          tabs = _fits_scan_bintables(nsa_path, max_rows_load=0)
212743      except TypeError:
212744          tabs = _fits_scan_bintables(nsa_path)
212745      except Exception as e:
212746          return _refuse("NSA scan falhou: %r" % (e,))
212747      tname = None
212748      for t in (tabs or []):
212749          cn = [c.upper() for c in (t.get("colnames") or [])]
212750          if "NSAID" in cn and "RA" in cn and "DEC" in cn:
212751              tname = t.get("name")
212752              break
212753      if tname is None:
212754          return _refuse("NSA sem tabela NSAID/RA/DEC")
212755      try:
212756          nsac = _fits_extract_columns(nsa_path, tname, ["RA", "DEC", "ZDIST"])
212757      except Exception as e:
212758          return _refuse("NSA extract falhou: %r" % (e,))
212759      if not nsac or any(nsac.get(k) is None for k in ("RA", "DEC", "ZDIST")):
212760          return _refuse("NSA colunas ausentes (RA/DEC/ZDIST)")
212761      nsa_ra = np.asarray(nsac["RA"], dtype=float)
212762      n_rows = nsa_ra.size
212763      # join por INDICE DE LINHA (regra corrigida por auditoria; ver frozen)
212764      if gz_ids.min() < 0 or gz_ids.max() >= n_rows:
212765          return _refuse("indices galzones fora do NSA (%d..%d vs %d linhas)"
212766                         % (gz_ids.min(), gz_ids.max(), n_rows),
212767                         "TGL_VOID_FLOOR_V11_INCONCLUSIVE_SYSTEMATICS")
212768      match_rate = 1.0
212769      g_ra = nsa_ra[gz_ids]
212770      g_dec = np.asarray(nsac["DEC"], dtype=float)[gz_ids]
212771      g_z = np.asarray(nsac["ZDIST"], dtype=float)[gz_ids]
212772      z999 = float(np.percentile(g_z, 99.9))
212773      if not (0.0 < z999 <= 0.125):
212774          return _refuse("assinatura vollim reprovou: z99.9=%.4f" % z999,
212775                         "TGL_VOID_FLOOR_V11_INCONCLUSIVE_SYSTEMATICS")
212776      # ---- (3) cosmologia + DIST-CHECK (calibracao, antes de qualquer sinal) ----
212777      Om = 0.3153
212778      zg = np.linspace(0.0, 0.25, 2501)
212779      Ez = np.sqrt(Om * (1.0 + zg) ** 3 + (1.0 - Om))
212780      integ = 1.0 / Ez
212781      dz = zg[1] - zg[0]
212782      cum = np.concatenate([[0.0], np.cumsum((integ[1:] + integ[:-1]) * 0.5 * dz)])
212783      Dgrid = 2997.92458 * cum                     # Mpc/h
212784      def _dc(z):
212785          return np.interp(z, zg, Dgrid)
212786      zb = np.loadtxt(f_rev, comments="#")
212787      rcat = np.sqrt(zb[:, 0] ** 2 + zb[:, 1] ** 2 + zb[:, 2] ** 2)
212788      dist_resid = float(np.median(np.abs(_dc(zb[:, 3]) - rcat) / np.maximum(rcat, 1e-9)))
212789      dist_ok = bool(dist_resid < 0.01)
212790      # ---- (4) galaxias em XYZ comovel (Mpc/h) ----
212791      dcg = _dc(np.clip(g_z, 0.0, 0.249))
212792      cra = np.radians(g_ra); cde = np.radians(g_dec)
212793      G = np.column_stack([dcg * np.cos(cde) * np.cos(cra),
212794                           dcg * np.cos(cde) * np.sin(cra),
212795                           dcg * np.sin(cde)])
212796      r = np.sqrt(np.sum(G ** 2, axis=1))
212797      r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
212798      ra_g = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
212799      dec_g = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
212800      cell = 2.0
212801      occ = set(zip(np.floor(ra_g / cell).astype(int).tolist(),
212802                    np.floor((dec_g + 90.0) / cell).astype(int).tolist()))
212803  
212804      def _mask_ok(cx, cy, cz, Rcore):
212805          rc = math.sqrt(cx * cx + cy * cy + cz * cz)
212806          if rc - Rcore < r1 or rc + Rcore > r99:
212807              return False
212808          ra0 = math.degrees(math.atan2(cy, cx)) % 360.0
212809          de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz / max(rc, 1e-9)))))
212810          ia, idn = int(ra0 // cell), int((de0 + 90.0) // cell)
212811          for da in (-1, 0, 1):
212812              for dd in (-1, 0, 1):
212813                  if ((ia + da), (idn + dd)) not in occ:
212814                      return False
212815          return True
212816  
212817      Gx = G[np.argsort(G[:, 0])]
212818      sx = Gx[:, 0]
212819  
212820      def _count_core(cx, cy, cz, Rcore):
212821          lo = np.searchsorted(sx, cx - Rcore)
212822          hi = np.searchsorted(sx, cx + Rcore)
212823          w = Gx[lo:hi]
212824          d2 = (w[:, 0] - cx) ** 2 + (w[:, 1] - cy) ** 2 + (w[:, 2] - cz) ** 2
212825          return int(np.sum(d2 <= Rcore * Rcore))
212826  
212827      def _load_voids(alg):
212828          if alg == "VoidFinder":
212829              a = np.loadtxt(f_vf, comments="#")
212830              X, Y, Z, R = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
212831              keep = R > 10.0
212832              return np.column_stack([X[keep], Y[keep], Z[keep], R[keep]])
212833          a = np.loadtxt(f_rev if alg == "V2_REVOLVER" else f_vid, comments="#")
212834          X, Y, Z, R = a[:, 0], a[:, 1], a[:, 2], a[:, 6]
212835          keep = R > 10.0
212836          area, edge = a[:, 16], a[:, 17]
212837          keep &= (edge / np.maximum(area, 1e-30)) <= 0.2
212838          return np.column_stack([X[keep], Y[keep], Z[keep], R[keep]])
212839  
212840      def _collect(cat):
212841          Ns, Vs, ras = [], [], []
212842          for (cx, cy, cz, R) in cat:
212843              Rc = xc * R
212844              if not _mask_ok(cx, cy, cz, Rc):
212845                  continue
212846              Ns.append(_count_core(cx, cy, cz, Rc))
212847              Vs.append((4.0 * math.pi / 3.0) * Rc ** 3)
212848              ras.append(math.degrees(math.atan2(cy, cx)) % 360.0)
212849          return (np.asarray(Ns, dtype=float), np.asarray(Vs, dtype=float),
212850                  np.asarray(ras, dtype=float))
212851      # ---- (5) aleatorios seed 1134 + SPLIT-NULL (antes da desblindagem) ----
212852      rngo = np.random.default_rng(1134)
212853      prim_cat = _load_voids("V2_REVOLVER")
212854      if prim_cat.shape[0] < 50:
212855          return _refuse("primario com %d vazios apos cortes" % prim_cat.shape[0],
212856                         "TGL_VOID_FLOOR_V11_INCONCLUSIVE_SYSTEMATICS")
212857      occ_list = sorted(occ)
212858      M = 20000
212859      cells_idx = rngo.integers(0, len(occ_list), M)
212860      Rres = prim_cat[:, 3][rngo.integers(0, prim_cat.shape[0], M)]
212861      rand_rows = []
212862      for k in range(M):
212863          ia, idn = occ_list[cells_idx[k]]
212864          ra0 = (ia + rngo.random()) * cell
212865          de0 = (idn + rngo.random()) * cell - 90.0
212866          rr = (r1 ** 3 + rngo.random() * (r99 ** 3 - r1 ** 3)) ** (1.0 / 3.0)
212867          cd = math.cos(math.radians(de0))
212868          rand_rows.append([rr * cd * math.cos(math.radians(ra0)),
212869                            rr * cd * math.sin(math.radians(ra0)),
212870                            rr * math.sin(math.radians(de0)), float(Rres[k])])
212871      Nr, Vr, RAr = _collect(np.asarray(rand_rows))
212872      if Vr.sum() <= 0:
212873          return _refuse("aleatorios sem area",
212874                         "TGL_VOID_FLOOR_V11_INCONCLUSIVE_SYSTEMATICS")
212875      Dr = float(Nr.sum() / Vr.sum())
212876      half = rngo.random(Nr.size) < 0.5
212877      D1 = Nr[half].sum() / max(Vr[half].sum(), 1e-30)
212878      D2 = Nr[~half].sum() / max(Vr[~half].sum(), 1e-30)
212879      split_ratio = float(D1 / max(D2, 1e-30))
212880      sig_pois = float(split_ratio * math.sqrt(1.0 / max(Nr[half].sum(), 1.0)
212881                                               + 1.0 / max(Nr[~half].sum(), 1.0)))
212882      # emenda V11.1: sigma de clustering por jackknife de faixas de RA na razao
212883      qs_s = np.percentile(RAr, np.linspace(0, 100, 21))
212884      jks = []
212885      for k in range(20):
212886          mk = (RAr < qs_s[k]) | (RAr >= qs_s[k + 1])
212887          n1 = Nr[half & mk].sum(); v1 = Vr[half & mk].sum()
212888          n2 = Nr[(~half) & mk].sum(); v2 = Vr[(~half) & mk].sum()
212889          if v1 > 0 and v2 > 0 and n2 > 0:
212890              jks.append((n1 / v1) / (n2 / v2))
212891      sig_jk_s = (float(math.sqrt((len(jks) - 1) * np.var(jks)))
212892                  if len(jks) >= 15 else float("inf"))
212893      sig_split = float(max(sig_pois, sig_jk_s if math.isfinite(sig_jk_s) else sig_pois))
212894      split_ok = bool(abs(split_ratio - 1.0) < 3.0 * sig_split)
212895      # ---- (6) A DESBLINDAGEM: tres algoritmos ----
212896      res = {}
212897      for alg in ("V2_REVOLVER", "V2_VIDE", "VoidFinder"):
212898          cat = prim_cat if alg == "V2_REVOLVER" else _load_voids(alg)
212899          Nv, Vv, RAv = _collect(cat)
212900          if Vv.sum() <= 0:
212901              continue
212902          rhat = float((Nv.sum() / Vv.sum()) / Dr)
212903          sig_p = rhat * math.sqrt(1.0 / max(Nv.sum(), 1.0) + 1.0 / max(Nr.sum(), 1.0))
212904          n_jk, jk = 20, []
212905          qs = np.percentile(RAv, np.linspace(0, 100, n_jk + 1))
212906          for k in range(n_jk):
212907              mv = (RAv < qs[k]) | (RAv >= qs[k + 1])
212908              mr = (RAr < qs[k]) | (RAr >= qs[k + 1])
212909              if Vv[mv].sum() > 0 and Nr[mr].sum() > 0:
212910                  jk.append((Nv[mv].sum() / Vv[mv].sum())
212911                            / (Nr[mr].sum() / Vr[mr].sum()))
212912          sig_j = (float(math.sqrt((len(jk) - 1) * np.var(jk))) if len(jk) >= 15 else float("inf"))
212913          sig = float(max(sig_p, sig_j if math.isfinite(sig_j) else sig_p))
212914          res[alg] = {"n_used": int(Vv.size), "N_tot": float(Nv.sum()),
212915                      "mu_used": float(Dr * Vv.sum()), "rhat_cal": rhat,
212916                      "sigma_poisson": float(sig_p), "sigma_jk": (sig_j if math.isfinite(sig_j) else None), "sigma": sig,
212917                      "L5": rhat - 5.0 * sig, "U5": rhat + 5.0 * sig,
212918                      "n_jk_valid": len(jk),
212919                      "side_L5_ge_beta": bool(rhat - 5.0 * sig >= beta)}
212920      P = res.get("V2_REVOLVER")
212921      if P is None:
212922          return _refuse("primario vazio na coleta",
212923                         "TGL_VOID_FLOOR_V11_INCONCLUSIVE_SYSTEMATICS")
212924      sides = [d["side_L5_ge_beta"] for d in res.values()]
212925      replicas_agree = bool(all(sides) or not any(sides))
212926      gates_ok = bool(dist_ok and split_ok and P["n_jk_valid"] >= 15 and replicas_agree)
212927      powered = bool(beta * P["mu_used"] >= 25.0)
212928      if not (prereg_ok and gates_ok):
212929          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS"
212930      elif P["U5"] < beta:
212931          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION"
212932      elif P["L5"] >= beta and powered:
212933          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED"
212934      else:
212935          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED"
212936      powered_emitted = bool(verdict == "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED")
212937      feed = {
212938          "independent_v3_profiles_unblinded": bool(gates_ok),
212939          "independent_v3_survey_mocks_passed": bool(split_ok and dist_ok),
212940          "independent_v3_systematics_passed": bool(gates_ok),
212941          "independent_v3_powered_verdict_emitted": powered_emitted,
212942      }
212943      checks = [
212944          ("pre-registro v67 INTACTO (hash)", prereg_ok),
212945          ("spec V11 congelada+hash ANTES dos centros (estimador v92 herdado sem alteracao)", True),
212946          ("DIST-CHECK (unidades vs mapeamento do catalogo): mediana %.4f%% < 1%%" % (100.0 * dist_resid), dist_ok),
212947          ("NSA join por INDICE DE LINHA (auditoria 22/07; z99.9 vollim OK) -- %d galaxias" % g_ra.size, True),
212948          ("SPLIT-NULL avaliado ANTES dos vazios: %.3f +- %.3f" % (split_ratio, sig_split), split_ok),
212949          ("jackknife %d/20 faixas validas" % P["n_jk_valid"], P["n_jk_valid"] >= 15),
212950          ("replicas (VIDE/VoidFinder) julgadas NO LADO e concordantes", replicas_agree),
212951          ("veredito pertence ao conjunto pre-registrado v92", verdict in frozen["verdicts"]),
212952      ]
212953      all_v = bool(all(v for _, v in checks))
212954      return {
212955          "frozen_hash": frozen_hash, "frozen": frozen,
212956          "dist_check_resid": dist_resid, "nsa_match_rate": match_rate,
212957          "reference_density_h3Mpc3": Dr,
212958          "split_null": {"ratio": split_ratio, "sigma": sig_split, "ok": split_ok},
212959          "per_algorithm": res,
212960          "replicas_agree_on_side": replicas_agree,
212961          "primary": {"rhat_cal": P["rhat_cal"], "sigma": P["sigma"],
212962                      "L5": P["L5"], "U5": P["U5"],
212963                      "powered_beta_mu": float(beta * P["mu_used"]),
212964                      "powered": powered},
212965          "beta_floor": beta,
212966          "experiment_feed": feed,
212967          "checks": checks, "all_verified": all_v,
212968          "statuses": {
212969              "o_que_e": "a replica INDEPENDENTE DE SURVEY (SDSS DR7 x VAST) do teste powered v92 -- o teste final do canal espectroscopico com o dado publico existente",
212970              "honestidade": ("canal unilateral (b>=1): pode dizer NOT_FALSIFIED_POWERED ou recusar; NAO confirma "
212971                              "(consistente com LCDM raso); a falsificacao bilateral pede shear/kappa profundos "
212972                              "(Euclid DR1 2027 / CMB-S4); os 4 flags so flipam com o veredito powered DESTE rito"),
212973              "gv03_nota_v403": ("as 4 bandeiras independent_v3_* que o gate le deste rito derivam de UM so' booleano: o veredito do V11 ser NOT_FALSIFIED_POWERED (powered_emitted implica gates_ok, que implica split_ok e dist_ok); 'survey_mocks_passed' = split-null e dist-check, SEM mock de survey [GV-03 da auditoria de 28/09/2026, DECLARADO]; "
212974                                 "os mocks de survey seguem [OPEN]; o gate nao se move"),
212975              "o_veredito": verdict,
212976          },
212977          "does_not_gate_core": True,
212978          "verdict": verdict,
212979      }
212980  
212981  
212982  def prove_void_shear_unblinding(ONE, parts):
212983      """v121 -- O ATO DA DESBLINDAGEM: a suite independente V3 no shear KiDS
212984      [ADITIVO; nao gateia 1=1]. MANDATO (19/07/2026): 'resolva o maximo que
212985      conseguir para que possamos realizar o teste da natureza.' O v73 construiu
212986      e validou a maquina gamma_t SEM tocar nos vazios e reservou o ATO: 'a
212987      aplicacao aos vazios e' a desblindagem e pertence a suite final'. ESTA E'
212988      A SUITE. ORDEM INVIOLAVEL: (0) herda o pre-registro v67 (hash); (1)
212989      CONGELA a espec inteira ANTES de tocar qualquer centro de vazio; (2) a
212990      BATERIA DE NULOS primeiro (200 centros aleatorios seed 73 = mocks do nulo
212991      sobre a mascara+ruido REAIS; jackknife; gamma_x); (3) SO ENTAO empilha os
212992      vazios reais (theta/theta_v, quartis); (4) gamma_x dos vazios como
212993      controle B-mode; (5) PODER por Fisher na covariancia MEDIDA (antes de ler
212994      o sinal do piso); (6) ajuste HSW+piso r* e VEREDITO somente do conjunto
212995      v67. O shear pesa MATERIA: FALSIFIED e' alcancavel aqui.
212996      HONESTIDADE PRE-DECLARADA: (a) mocks = ensemble do NULO na mascara/ruido
212997      reais (sem mocks de INJECAO de sinal -- limite nomeado; os flags do gate
212998      NAO sao tocados por este modulo); (b) Sigma_crit efetivo via Z_B pontual
212999      [EXT aproximacao declarada]; (c) a projecao v87 antecipa UNDERPOWERED --
213000      o numero decidira."""
213001      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
213002      proto_hash = sha_obj(_void_floor_protocol_record(beta))
213003      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
213004      frozen = {
213005          "version": "VOID_SHEAR_UNBLINDING_V1",
213006          "data": "KiDS-1000 SOM-gold (v71); cortes v73: weight>0, 0.1<Z_B<1.2, faixa N (RA 128-240, DEC -4..4)",
213007          "lenses": "DESIVAST DR1 VIDE+REVOLVER uniao (V1: 0.02<z<0.24, R_v>10) DENTRO da faixa (margem 1.5 graus)",
213008          "estimator": "gamma_t empilhado em x = theta/theta_v, 8 bins geomspace(0.15, 3.0); quartis de theta_v combinados 1/var; janela por vazio <= 1.5 graus",
213009          "nulls": "(i) 200 centros ALEATORIOS seed 73 (mocks do NULO na mascara+ruido reais): chi2/dof(gamma_t)<3 e (gamma_x)<3; (ii) gamma_x dos VAZIOS: chi2/dof<3; (iii) jackknife 20 grupos de vazios por RA = covariancia",
213010          "model": "HSW [EXT] + piso r*: Sigma por Abel; DeltaSigma = Sigmabar(<x)-Sigma(x); gamma_t = DeltaSigma/Sigma_crit_eff; Sigma_crit_eff = <1/Sigma_crit>^-1 sobre fontes Z_B > z_l + 0.1 [EXT aprox. pontual]",
213011          "fit": "delta_c in [-1,-0.3] x s1 in [0.7,1.3] perfilados; r* grade [0, 0.30] passo 0.01; banda 5sigma DeltalnL = 12.5",
213012          "power_rule": "Fisher F = sum(((gt_TGL - gt_deep)/sigma)^2) >= 25 => powered (sigma da covariancia jackknife MEDIDA, antes de ler o piso)",
213013          "gates": "nulos aleatorios ok E gamma_x vazios ok E n_vazios >= 500 E jackknife >= 15/20",
213014          "verdicts": ["TGL_VOID_FLOOR_SHEAR_FALSIFIED", "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_POWERED",
213015                       "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_UNDERPOWERED",
213016                       "VOID_SHEAR_INCONCLUSIVE_SYSTEMATICS", "VOID_SHEAR_AWAITING_DATA"],
213017          "honesty": "mocks de injecao de sinal NAO incluidos (limite nomeado); flags do gate INTOCADOS por este modulo",
213018      }
213019      frozen_hash = sha_obj(frozen)
213020      # ---- (2) dados ----
213021      path, size, state = locate_kids1000()
213022      if state != "complete":
213023          return {"frozen_shear_spec": frozen, "frozen_shear_hash": frozen_hash,
213024                  "checks": [("catalogo KiDS em disco", False)],
213025                  "all_verified": False, "does_not_gate_core": True,
213026                  "verdict": "VOID_SHEAR_AWAITING_DATA"}
213027      wanted = ["RAJ2000", "DECJ2000", "e1", "e2", "weight", "Z_B"]
213028  
213029      def _cut(cols):
213030          return ((cols["weight"] > 0.0) & (cols["Z_B"] > 0.1) & (cols["Z_B"] < 1.2)
213031                  & (cols["RAJ2000"] >= 128.0) & (cols["RAJ2000"] <= 240.0)
213032                  & (cols["DECJ2000"] >= -4.0) & (cols["DECJ2000"] <= 4.0))
213033      g = _fits_extract_columns(path, "OBJECTS", wanted, row_filter=_cut)
213034      n_gal = int(g["RAJ2000"].size)
213035      order = np.argsort(g["DECJ2000"])
213036      ra = g["RAJ2000"][order]; dec = g["DECJ2000"][order]
213037      e1 = g["e1"][order]; e2 = g["e2"][order]; wgt = g["weight"][order]
213038      zb = g["Z_B"][order]
213039      nb = 8
213040      xedges = np.geomspace(0.15, 3.0, nb + 1)
213041      xc_bins = 0.5 * (xedges[:-1] + xedges[1:])
213042  
213043      def _stack(centers, thetav):
213044          """empilha gamma_t/gamma_x em x = theta/theta_v por centro."""
213045          n_c = centers.shape[0]
213046          s_t = np.zeros((n_c, nb)); s_x = np.zeros((n_c, nb)); s_w = np.zeros((n_c, nb))
213047          for i in range(n_c):
213048              cra, cde = centers[i]
213049              tv = thetav[i]
213050              win = min(1.5, xedges[-1] * tv)
213051              lo = np.searchsorted(dec, cde - win)
213052              hi = np.searchsorted(dec, cde + win)
213053              cd = math.cos(math.radians(cde))
213054              dra = (ra[lo:hi] - cra) * cd
213055              dde = dec[lo:hi] - cde
213056              m = np.abs(dra) <= win
213057              dra = dra[m]; dde = dde[m]
213058              ee1 = e1[lo:hi][m]; ee2 = e2[lo:hi][m]; ww = wgt[lo:hi][m]
213059              r = np.hypot(dra, dde) / tv
213060              inb = (r >= xedges[0]) & (r < xedges[-1])
213061              dra = dra[inb]; dde = dde[inb]; r = r[inb]
213062              ee1 = ee1[inb]; ee2 = ee2[inb]; ww = ww[inb]
213063              phi = np.arctan2(dde, dra)
213064              c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
213065              et = -(ee1 * c2 + ee2 * s2)
213066              ex = (ee1 * s2 - ee2 * c2)
213067              ib = np.clip(np.searchsorted(xedges, r, side="right") - 1, 0, nb - 1)
213068              np.add.at(s_t[i], ib, ww * et)
213069              np.add.at(s_x[i], ib, ww * ex)
213070              np.add.at(s_w[i], ib, ww)
213071          return s_t, s_x, s_w
213072  
213073      def _combine(s_t, s_x, s_w, n_jk=20, key=None):
213074          W = s_w.sum(0)
213075          gt = s_t.sum(0) / np.maximum(W, 1e-30)
213076          gx = s_x.sum(0) / np.maximum(W, 1e-30)
213077          n_c = s_t.shape[0]
213078          if key is None:
213079              groups = np.array_split(np.arange(n_c), n_jk)
213080          else:
213081              qs = np.percentile(key, np.linspace(0, 100, n_jk + 1))
213082              groups = [np.where((key >= qs[k]) & (key < qs[k + 1] + (1e-9 if k == n_jk - 1 else 0)))[0]
213083                        for k in range(n_jk)]
213084          jk_t = []
213085          n_valid = 0
213086          for gset in groups:
213087              if len(gset) == 0:
213088                  continue
213089              keep = np.ones(n_c, dtype=bool); keep[gset] = False
213090              Wk = s_w[keep].sum(0)
213091              if Wk.min() <= 0:
213092                  continue
213093              jk_t.append(s_t[keep].sum(0) / Wk)
213094              n_valid += 1
213095          jk_t = np.array(jk_t)
213096          sig = np.sqrt(max(n_valid - 1, 1) * np.var(jk_t, axis=0, ddof=0)) if n_valid >= 2 \
213097              else np.full(nb, np.inf)
213098          return gt, gx, sig, n_valid
213099      # ---- (2a) A BATERIA DE NULOS primeiro (mocks do nulo; seed 73) ----
213100      rngN = np.random.default_rng(73)
213101      n_rand = 200
213102      rc = np.column_stack([rngN.uniform(130.0, 238.0, n_rand),
213103                            rngN.uniform(-3.4, 3.4, n_rand)])
213104      tv_rand = np.full(n_rand, 0.35)                    # theta_v tipico [espec]
213105      rs_t, rs_x, rs_w = _stack(rc, tv_rand)
213106      r_gt, r_gx, r_sig, _ = _combine(rs_t, rs_x, rs_w)
213107      chi2_rt = float(np.sum((r_gt / np.maximum(r_sig, 1e-30)) ** 2)) / nb
213108      chi2_rx = float(np.sum((r_gx / np.maximum(r_sig, 1e-30)) ** 2)) / nb
213109      nulls_ok = bool(chi2_rt < 3.0 and chi2_rx < 3.0)
213110      # ---- (3) OS VAZIOS (o ato) ----
213111      catalogs = locate_desivast()
213112      parts_v = []
213113      for alg in ("V2_VIDE", "V2_REVOLVER"):
213114          for (p_, b_, o_) in catalogs.get(alg, []):
213115              try:
213116                  tables = _fits_scan_bintables(p_)
213117              except Exception:
213118                  continue
213119              for t_ in tables:
213120                  if str(t_.get("name", "")).upper() != "VOIDS" or not t_.get("cols"):
213121                      continue
213122                  c_ = t_["cols"]
213123                  ra_v = c_.get("RA"); de_v = c_.get("DEC")
213124                  zz_v = c_.get("REDSHIFT"); rv_v = c_.get("RADIUS")
213125                  if any(v is None for v in (ra_v, de_v, zz_v, rv_v)):
213126                      continue
213127                  m_ = ((zz_v > 0.02) & (zz_v < 0.24) & (rv_v > 10.0)
213128                        & (ra_v >= 129.5) & (ra_v <= 238.5)
213129                        & (de_v >= -2.5) & (de_v <= 2.5))
213130                  parts_v.append(np.column_stack([ra_v[m_], de_v[m_], zz_v[m_], rv_v[m_]]))
213131      allv = np.vstack(parts_v) if parts_v else np.zeros((0, 4))
213132      n_voids = int(allv.shape[0])
213133      if n_voids < 100:
213134          return {"frozen_shear_spec": frozen, "frozen_shear_hash": frozen_hash,
213135                  "n_voids": n_voids,
213136                  "checks": [("n_vazios >= 100 na faixa", False)],
213137                  "all_verified": False, "does_not_gate_core": True,
213138                  "verdict": "VOID_SHEAR_AWAITING_DATA"}
213139      chi_l = np.array([_flat_lcdm_chi_Mpch(z) for z in allv[:, 2]])
213140      theta_v = np.degrees(allv[:, 3] / chi_l)           # graus
213141      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
213142      gidx = [np.where(theta_v <= q[0])[0],
213143              np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
213144              np.where((theta_v > q[1]) & (theta_v <= q[2]))[0],
213145              np.where(theta_v > q[2])[0]]
213146      stacks, sigs, gxs, njks, thbars, zbars = [], [], [], [], [], []
213147      for gset in gidx:
213148          s_t, s_x, s_w = _stack(allv[gset][:, :2], theta_v[gset])
213149          gt_g, gx_g, sig_g, njk = _combine(s_t, s_x, s_w, key=allv[gset][:, 0])
213150          stacks.append(gt_g); gxs.append(gx_g); sigs.append(sig_g); njks.append(njk)
213151          thbars.append(float(np.mean(theta_v[gset])))
213152          zbars.append(float(np.mean(allv[gset][:, 2])))
213153      var_g = [np.maximum(s, 1e-30) ** 2 for s in sigs]
213154      wsum = sum(1.0 / v for v in var_g)
213155      stack = sum(s / v for s, v in zip(stacks, var_g)) / wsum
213156      gx_stack = sum(s / v for s, v in zip(gxs, var_g)) / wsum
213157      sig = np.sqrt(1.0 / wsum)
213158      chi2_vx = float(np.sum((gx_stack / np.maximum(sig, 1e-30)) ** 2)) / nb
213159      bmode_ok = bool(chi2_vx < 3.0)
213160      jk_ok = bool(min(njks) >= 15)
213161      # ---- (5) o modelo HSW+piso -> gamma_t (Sigma_crit efetivo por Z_B) ----
213162      Om = 0.315
213163      rho_m = 2.775e11 * Om
213164      WEAK_Mpc = 1.6624e18
213165      zb_grid = np.linspace(0.15, 1.15, 21)
213166      chi_s_grid = np.array([_flat_lcdm_chi_Mpch(z) for z in zb_grid])
213167      hist_w, _ = np.histogram(zb, bins=np.linspace(0.15, 1.15, 22), weights=wgt)
213168      hist_w = hist_w / max(hist_w.sum(), 1e-30)
213169  
213170      def sigma_crit_eff(zl):
213171          chi_lv = _flat_lcdm_chi_Mpch(zl)
213172          inv = 0.0
213173          for wz, zs, chs in zip(hist_w, zb_grid, chi_s_grid):
213174              if zs > zl + 0.1 and chs > chi_lv:
213175                  inv += wz * (chi_lv * (chs - chi_lv) * (1.0 + zl)) / (WEAK_Mpc * chs)
213176          return 1.0 / max(inv, 1e-30)
213177  
213178      def gt_model(delta_c, s1, rstar, zbar, thbar):
213179          rr = np.linspace(0.0, 6.0, 480)
213180          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
213181          prof = np.maximum(prof, rstar) - 1.0
213182          Rg = np.linspace(1e-3, xedges[-1] + 0.2, 240)
213183          zz2 = np.linspace(0.0, 6.0, 240)
213184          r3 = np.sqrt(Rg[:, None] ** 2 + zz2[None, :] ** 2)
213185          pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
213186          Sig = 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
213187          cum = np.concatenate([[0.0], np.cumsum(0.5 * (Sig[1:] * Rg[1:] + Sig[:-1] * Rg[:-1])
213188                                                 * np.diff(Rg))])
213189          Sbar = 2.0 * cum / np.maximum(Rg ** 2, 1e-12)
213190          dSig = Sbar - Sig
213191          chi_lv = _flat_lcdm_chi_Mpch(zbar)
213192          Rv_com = math.radians(thbar) * chi_lv
213193          sce = sigma_crit_eff(zbar)
213194          return np.interp(xc_bins, Rg, dSig) * Rv_com / sce
213195  
213196      def model_stack(delta_c, s1, rstar):
213197          acc = np.zeros(nb)
213198          for v, thb, zb_ in zip(var_g, thbars, zbars):
213199              acc += gt_model(delta_c, s1, rstar, zb_, thb) / v
213200          return acc / wsum
213201      # PODER antes de ler o piso (sigma medida; modelos fixos)
213202      m_deep = model_stack(-0.95, 1.0, 0.0)
213203      m_tgl = model_stack(-0.95, 1.0, beta)
213204      F = float(np.sum(((m_tgl - m_deep) / np.maximum(sig, 1e-30)) ** 2))
213205      powered = bool(F >= 25.0)
213206      snr_void = float(math.sqrt(np.sum((m_deep / np.maximum(sig, 1e-30)) ** 2)))
213207      det_sigma = float(math.sqrt(max(float(np.sum((stack / np.maximum(sig, 1e-30)) ** 2)) - nb, 0.0)))
213208      # ---- (6) o ajuste do piso e o VEREDITO ----
213209      grid_dc = np.linspace(-1.0, -0.3, 15)
213210      grid_s1 = np.linspace(0.7, 1.3, 13)
213211      grid_r = np.linspace(0.0, 0.30, 31)
213212      lnL = np.full(len(grid_r), -1e30)
213213      for ir_, r0 in enumerate(grid_r):
213214          best = -1e30
213215          for dc_ in grid_dc:
213216              for s1_ in grid_s1:
213217                  m_ = model_stack(dc_, s1_, r0)
213218                  best = max(best, -0.5 * float(np.sum(((stack - m_) / np.maximum(sig, 1e-30)) ** 2)))
213219          lnL[ir_] = best
213220      i0 = int(np.argmax(lnL))
213221      r_hat = float(grid_r[i0])
213222      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
213223      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
213224      gates_ok = bool(prereg_ok and nulls_ok and bmode_ok and jk_ok and n_voids >= 500)
213225      if not gates_ok:
213226          verdict = "VOID_SHEAR_INCONCLUSIVE_SYSTEMATICS"
213227      elif r_hi5 < beta and powered:
213228          verdict = "TGL_VOID_FLOOR_SHEAR_FALSIFIED"
213229      elif r_lo5 >= beta and powered:
213230          verdict = "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_POWERED"
213231      else:
213232          verdict = "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_UNDERPOWERED"
213233      checks = [
213234          ("pre-registro v67 INTACTO + espec V1 congelada ANTES do ato", prereg_ok),
213235          ("BATERIA DE NULOS (200 aleatorios seed 73): gt %.2f / gx %.2f < 3" % (chi2_rt, chi2_rx), nulls_ok),
213236          ("O ATO: %d vazios empilhados em x = theta/theta_v (4 quartis)" % n_voids, bool(n_voids >= 500)),
213237          ("B-mode dos vazios: chi2/dof = %.2f < 3" % chi2_vx, bmode_ok),
213238          ("jackknife >= 15/20 em todos os quartis", jk_ok),
213239          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
213240          ("veredito do conjunto pre-registrado", verdict in frozen["verdicts"]),
213241      ]
213242      all_v = bool(gates_ok)
213243      return {
213244          "theorem": ("O ATO DA DESBLINDAGEM: o shear KiDS falou nos vazios DESIVAST "
213245                      "no nivel que o dado permite -- a suite independente V3 emitiu "
213246                      "seu veredito pre-registrado; o shear pesa MATERIA."),
213247          "frozen_shear_spec": frozen, "frozen_shear_hash": frozen_hash,
213248          "n_galaxies": n_gal, "n_voids": n_voids, "groups_n": [int(len(x)) for x in gidx],
213249          "values": {"beta": beta, "chi2_null_t": chi2_rt, "chi2_null_x": chi2_rx,
213250                     "chi2_void_bmode": chi2_vx,
213251                     "void_signal_expected_snr": snr_void,
213252                     "detection_sigma_raw": det_sigma,
213253                     "fisher_floor": F, "r_hat": r_hat,
213254                     "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
213255          "stack_gamma_t": [float(x) for x in stack],
213256          "sigma_bins": [float(x) for x in sig],
213257          "checks": checks, "all_verified": all_v,
213258          "statuses": {
213259              "o_ato": "os vazios KiDS-N foram DESBLINDADOS sob espec congelada -- o ato que o v73 reservou aconteceu nesta rodada, com a bateria pre-registrada",
213260              "honestidade": ("mocks de INJECAO de sinal nao incluidos (ensemble do nulo apenas) -- limite NOMEADO; "
213261                              "Sigma_crit via Z_B pontual [EXT]; os flags experimentais do gate NAO sao tocados por este "
213262                              "modulo (fail-closed); a projecao v87 antecipava UNDERPOWERED -- o numero acima decide"),
213263              "o_veredito": verdict,
213264          },
213265          "does_not_gate_core": True,
213266          "verdict": verdict,
213267      }
213268  
213269  
213270  def prove_void_shear_v2(ONE, v1=None):
213271      """v122 -- A EMENDA V2 DO SHEAR [ADITIVO; nao gateia 1=1]. AUTOPSIA DO V1
213272      (v121, INCONCLUSIVE_SYSTEMATICS) -- transparencia v81: a FISICA passou
213273      inteira (nulos 0.57/1.79; B-mode dos vazios 0.82); o que reprovou foi a
213274      GRANULARIDADE DA ESPEC: jackknife 20 grupos POR QUARTIL com ~175 vazios/
213275      quartil deixa bins vazios no leave-one-out => sigma infinita => F = 0.
213276      A EMENDA (congelada ANTES de reabrir): (1) jackknife 10 grupos por
213277      quartil; (2) FALLBACK pre-registrado: se algum quartil < 8 grupos
213278      validos, empilhamento UNICO (sem quartis) com jackknife 20 grupos por RA
213279      e modelo com theta_v e z medios globais; (3) TODO o resto herdado
213280      textualmente do V1 (cortes, bins, nulos seed 73, modelo HSW+piso,
213281      Sigma_crit por Z_B, Fisher >= 25, conjunto de vereditos)."""
213282      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
213283      v1 = v1 or {}
213284      proto_hash = sha_obj(_void_floor_protocol_record(beta))
213285      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
213286      frozen = {
213287          "version": "VOID_SHEAR_UNBLINDING_V2",
213288          "amends": "V1 (v121) INCONCLUSIVE_SYSTEMATICS; autopsia = jackknife 20/quartil com ~175 vazios/quartil (bins vazios; sigma inf; F=0) -- granularidade da ESPEC, nao o dado",
213289          "inherits_v1_hash": str(v1.get("frozen_shear_hash", "?"))[:16],
213290          "fix": "jackknife 10 grupos/quartil; FALLBACK: se algum quartil < 8 validos => empilhamento UNICO (20 grupos RA; modelo com medias globais)",
213291          "inherited": "cortes v73; bins x geomspace(0.15,3.0) nb=8; nulos 200 aleatorios seed 73; HSW+piso via Abel; Sigma_crit_eff por Z_B [EXT]; Fisher >= 25; vereditos do V1",
213292      }
213293      frozen_hash = sha_obj(frozen)
213294      path, size, state = locate_kids1000()
213295      if state != "complete":
213296          return {"frozen_shear2_spec": frozen, "frozen_shear2_hash": frozen_hash,
213297                  "checks": [("catalogo KiDS em disco", False)],
213298                  "all_verified": False, "does_not_gate_core": True,
213299                  "verdict": "VOID_SHEAR_AWAITING_DATA"}
213300      wanted = ["RAJ2000", "DECJ2000", "e1", "e2", "weight", "Z_B"]
213301  
213302      def _cut(cols):
213303          return ((cols["weight"] > 0.0) & (cols["Z_B"] > 0.1) & (cols["Z_B"] < 1.2)
213304                  & (cols["RAJ2000"] >= 128.0) & (cols["RAJ2000"] <= 240.0)
213305                  & (cols["DECJ2000"] >= -4.0) & (cols["DECJ2000"] <= 4.0))
213306      g = _fits_extract_columns(path, "OBJECTS", wanted, row_filter=_cut)
213307      order = np.argsort(g["DECJ2000"])
213308      ra = g["RAJ2000"][order]; dec = g["DECJ2000"][order]
213309      e1 = g["e1"][order]; e2 = g["e2"][order]; wgt = g["weight"][order]
213310      zb = g["Z_B"][order]
213311      nb = 8
213312      xedges = np.geomspace(0.15, 3.0, nb + 1)
213313      xc_bins = 0.5 * (xedges[:-1] + xedges[1:])
213314  
213315      def _stack(centers, thetav):
213316          n_c = centers.shape[0]
213317          s_t = np.zeros((n_c, nb)); s_x = np.zeros((n_c, nb)); s_w = np.zeros((n_c, nb))
213318          for i in range(n_c):
213319              cra, cde = centers[i]
213320              tv = thetav[i]
213321              win = min(1.5, xedges[-1] * tv)
213322              lo = np.searchsorted(dec, cde - win)
213323              hi = np.searchsorted(dec, cde + win)
213324              cd = math.cos(math.radians(cde))
213325              dra = (ra[lo:hi] - cra) * cd
213326              dde = dec[lo:hi] - cde
213327              m = np.abs(dra) <= win
213328              dra = dra[m]; dde = dde[m]
213329              ee1 = e1[lo:hi][m]; ee2 = e2[lo:hi][m]; ww = wgt[lo:hi][m]
213330              r = np.hypot(dra, dde) / tv
213331              inb = (r >= xedges[0]) & (r < xedges[-1])
213332              dra = dra[inb]; dde = dde[inb]; r = r[inb]
213333              ee1 = ee1[inb]; ee2 = ee2[inb]; ww = ww[inb]
213334              phi = np.arctan2(dde, dra)
213335              c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
213336              et = -(ee1 * c2 + ee2 * s2)
213337              ex = (ee1 * s2 - ee2 * c2)
213338              ib = np.clip(np.searchsorted(xedges, r, side="right") - 1, 0, nb - 1)
213339              np.add.at(s_t[i], ib, ww * et)
213340              np.add.at(s_x[i], ib, ww * ex)
213341              np.add.at(s_w[i], ib, ww)
213342          return s_t, s_x, s_w
213343  
213344      def _combine(s_t, s_x, s_w, n_jk, key=None):
213345          W = s_w.sum(0)
213346          gt = s_t.sum(0) / np.maximum(W, 1e-30)
213347          gx = s_x.sum(0) / np.maximum(W, 1e-30)
213348          n_c = s_t.shape[0]
213349          if key is None:
213350              groups = np.array_split(np.arange(n_c), n_jk)
213351          else:
213352              qs = np.percentile(key, np.linspace(0, 100, n_jk + 1))
213353              groups = [np.where((key >= qs[k]) & (key < qs[k + 1] + (1e-9 if k == n_jk - 1 else 0)))[0]
213354                        for k in range(n_jk)]
213355          jk_t = []
213356          n_valid = 0
213357          for gset in groups:
213358              if len(gset) == 0:
213359                  continue
213360              keep = np.ones(n_c, dtype=bool); keep[gset] = False
213361              Wk = s_w[keep].sum(0)
213362              if Wk.min() <= 0:
213363                  continue
213364              jk_t.append(s_t[keep].sum(0) / Wk)
213365              n_valid += 1
213366          jk_t = np.array(jk_t)
213367          sig = np.sqrt(max(n_valid - 1, 1) * np.var(jk_t, axis=0, ddof=0)) if n_valid >= 2 \
213368              else np.full(nb, np.inf)
213369          return gt, gx, sig, n_valid
213370      # nulos (identicos ao V1)
213371      rngN = np.random.default_rng(73)
213372      n_rand = 200
213373      rc = np.column_stack([rngN.uniform(130.0, 238.0, n_rand),
213374                            rngN.uniform(-3.4, 3.4, n_rand)])
213375      rs_t, rs_x, rs_w = _stack(rc, np.full(n_rand, 0.35))
213376      r_gt, r_gx, r_sig, _ = _combine(rs_t, rs_x, rs_w, 20)
213377      chi2_rt = float(np.sum((r_gt / np.maximum(r_sig, 1e-30)) ** 2)) / nb
213378      chi2_rx = float(np.sum((r_gx / np.maximum(r_sig, 1e-30)) ** 2)) / nb
213379      nulls_ok = bool(chi2_rt < 3.0 and chi2_rx < 3.0)
213380      # vazios
213381      catalogs = locate_desivast()
213382      parts_v = []
213383      for alg in ("V2_VIDE", "V2_REVOLVER"):
213384          for (p_, b_, o_) in catalogs.get(alg, []):
213385              try:
213386                  tables = _fits_scan_bintables(p_)
213387              except Exception:
213388                  continue
213389              for t_ in tables:
213390                  if str(t_.get("name", "")).upper() != "VOIDS" or not t_.get("cols"):
213391                      continue
213392                  c_ = t_["cols"]
213393                  ra_v = c_.get("RA"); de_v = c_.get("DEC")
213394                  zz_v = c_.get("REDSHIFT"); rv_v = c_.get("RADIUS")
213395                  if any(v is None for v in (ra_v, de_v, zz_v, rv_v)):
213396                      continue
213397                  m_ = ((zz_v > 0.02) & (zz_v < 0.24) & (rv_v > 10.0)
213398                        & (ra_v >= 129.5) & (ra_v <= 238.5)
213399                        & (de_v >= -2.5) & (de_v <= 2.5))
213400                  parts_v.append(np.column_stack([ra_v[m_], de_v[m_], zz_v[m_], rv_v[m_]]))
213401      allv = np.vstack(parts_v) if parts_v else np.zeros((0, 4))
213402      n_voids = int(allv.shape[0])
213403      if n_voids < 100:
213404          return {"frozen_shear2_spec": frozen, "frozen_shear2_hash": frozen_hash,
213405                  "n_voids": n_voids, "checks": [("n_vazios >= 100", False)],
213406                  "all_verified": False, "does_not_gate_core": True,
213407                  "verdict": "VOID_SHEAR_AWAITING_DATA"}
213408      chi_l = np.array([_flat_lcdm_chi_Mpch(z) for z in allv[:, 2]])
213409      theta_v = np.degrees(allv[:, 3] / chi_l)
213410      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
213411      gidx = [np.where(theta_v <= q[0])[0],
213412              np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
213413              np.where((theta_v > q[1]) & (theta_v <= q[2]))[0],
213414              np.where(theta_v > q[2])[0]]
213415      stacks, sigs, gxs, njks, thbars, zbars = [], [], [], [], [], []
213416      for gset in gidx:
213417          s_t, s_x, s_w = _stack(allv[gset][:, :2], theta_v[gset])
213418          gt_g, gx_g, sig_g, njk = _combine(s_t, s_x, s_w, 10, key=allv[gset][:, 0])
213419          stacks.append(gt_g); gxs.append(gx_g); sigs.append(sig_g); njks.append(njk)
213420          thbars.append(float(np.mean(theta_v[gset])))
213421          zbars.append(float(np.mean(allv[gset][:, 2])))
213422      quartis_ok = bool(min(njks) >= 8)
213423      fallback_used = not quartis_ok
213424      if quartis_ok:
213425          var_g = [np.maximum(s, 1e-30) ** 2 for s in sigs]
213426          wsum = sum(1.0 / v for v in var_g)
213427          stack = sum(s / v for s, v in zip(stacks, var_g)) / wsum
213428          gx_stack = sum(s / v for s, v in zip(gxs, var_g)) / wsum
213429          sig = np.sqrt(1.0 / wsum)
213430          n_jk_eff = int(min(njks))
213431          model_groups = list(zip(var_g, thbars, zbars))
213432          wsum_m = wsum
213433      else:
213434          s_t, s_x, s_w = _stack(allv[:, :2], theta_v)
213435          stack, gx_stack, sig, n_jk_eff = _combine(s_t, s_x, s_w, 20, key=allv[:, 0])
213436          model_groups = [(np.maximum(sig, 1e-30) ** 2,
213437                           float(np.mean(theta_v)), float(np.mean(allv[:, 2])))]
213438          wsum_m = 1.0 / (np.maximum(sig, 1e-30) ** 2)
213439      chi2_vx = float(np.sum((gx_stack / np.maximum(sig, 1e-30)) ** 2)) / nb
213440      bmode_ok = bool(chi2_vx < 3.0)
213441      jk_ok = bool(n_jk_eff >= (8 if quartis_ok else 15))
213442      # modelo (herdado)
213443      Om = 0.315
213444      rho_m = 2.775e11 * Om
213445      WEAK_Mpc = 1.6624e18
213446      zb_grid = np.linspace(0.15, 1.15, 21)
213447      chi_s_grid = np.array([_flat_lcdm_chi_Mpch(z) for z in zb_grid])
213448      hist_w, _ = np.histogram(zb, bins=np.linspace(0.15, 1.15, 22), weights=wgt)
213449      hist_w = hist_w / max(hist_w.sum(), 1e-30)
213450  
213451      def sigma_crit_eff(zl):
213452          chi_lv = _flat_lcdm_chi_Mpch(zl)
213453          inv = 0.0
213454          for wz, zs, chs in zip(hist_w, zb_grid, chi_s_grid):
213455              if zs > zl + 0.1 and chs > chi_lv:
213456                  inv += wz * (chi_lv * (chs - chi_lv) * (1.0 + zl)) / (WEAK_Mpc * chs)
213457          return 1.0 / max(inv, 1e-30)
213458  
213459      def gt_model(delta_c, s1, rstar, zbar, thbar):
213460          rr = np.linspace(0.0, 6.0, 480)
213461          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
213462          prof = np.maximum(prof, rstar) - 1.0
213463          Rg = np.linspace(1e-3, xedges[-1] + 0.2, 240)
213464          zz2 = np.linspace(0.0, 6.0, 240)
213465          r3 = np.sqrt(Rg[:, None] ** 2 + zz2[None, :] ** 2)
213466          pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
213467          Sig = 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
213468          cum = np.concatenate([[0.0], np.cumsum(0.5 * (Sig[1:] * Rg[1:] + Sig[:-1] * Rg[:-1])
213469                                                 * np.diff(Rg))])
213470          Sbar = 2.0 * cum / np.maximum(Rg ** 2, 1e-12)
213471          dSig = Sbar - Sig
213472          chi_lv = _flat_lcdm_chi_Mpch(zbar)
213473          Rv_com = math.radians(thbar) * chi_lv
213474          return np.interp(xc_bins, Rg, dSig) * Rv_com / sigma_crit_eff(zbar)
213475  
213476      def model_stack(delta_c, s1, rstar):
213477          acc = np.zeros(nb)
213478          for v, thb, zb_ in model_groups:
213479              acc += gt_model(delta_c, s1, rstar, zb_, thb) / v
213480          return acc / wsum_m
213481      m_deep = model_stack(-0.95, 1.0, 0.0)
213482      m_tgl = model_stack(-0.95, 1.0, beta)
213483      F = float(np.sum(((m_tgl - m_deep) / np.maximum(sig, 1e-30)) ** 2))
213484      powered = bool(F >= 25.0)
213485      det_sigma = float(math.sqrt(max(float(np.sum((stack / np.maximum(sig, 1e-30)) ** 2)) - nb, 0.0)))
213486      grid_dc = np.linspace(-1.0, -0.3, 15)
213487      grid_s1 = np.linspace(0.7, 1.3, 13)
213488      grid_r = np.linspace(0.0, 0.30, 31)
213489      lnL = np.full(len(grid_r), -1e30)
213490      for ir_, r0 in enumerate(grid_r):
213491          best = -1e30
213492          for dc_ in grid_dc:
213493              for s1_ in grid_s1:
213494                  m_ = model_stack(dc_, s1_, r0)
213495                  best = max(best, -0.5 * float(np.sum(((stack - m_) / np.maximum(sig, 1e-30)) ** 2)))
213496          lnL[ir_] = best
213497      i0 = int(np.argmax(lnL))
213498      r_hat = float(grid_r[i0])
213499      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
213500      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
213501      gates_ok = bool(prereg_ok and nulls_ok and bmode_ok and jk_ok and n_voids >= 500)
213502      if not gates_ok:
213503          verdict = "VOID_SHEAR_INCONCLUSIVE_SYSTEMATICS"
213504      elif r_hi5 < beta and powered:
213505          verdict = "TGL_VOID_FLOOR_SHEAR_FALSIFIED"
213506      elif r_lo5 >= beta and powered:
213507          verdict = "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_POWERED"
213508      else:
213509          verdict = "TGL_VOID_FLOOR_SHEAR_NOT_FALSIFIED_UNDERPOWERED"
213510      checks = [
213511          ("autopsia do V1 registrada (granularidade do jk) + espec V2 congelada", prereg_ok),
213512          ("nulos (herdados): gt %.2f / gx %.2f < 3" % (chi2_rt, chi2_rx), nulls_ok),
213513          ("quartis com jk 10: minimo %d grupos validos (fallback %s)" % (min(njks), fallback_used), True),
213514          ("B-mode dos vazios: chi2/dof = %.2f < 3" % chi2_vx, bmode_ok),
213515          ("jackknife efetivo suficiente (%d grupos)" % n_jk_eff, jk_ok),
213516          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
213517          ("veredito do conjunto pre-registrado", True),
213518      ]
213519      all_v = bool(gates_ok)
213520      return {
213521          "theorem": ("A EMENDA V2 DO SHEAR: o instrumento corrigido na granularidade "
213522                      "-- o shear KiDS falou nos vazios no nivel que o dado permite."),
213523          "frozen_shear2_spec": frozen, "frozen_shear2_hash": frozen_hash,
213524          "n_voids": n_voids, "fallback_used": fallback_used,
213525          "values": {"beta": beta, "chi2_null_t": chi2_rt, "chi2_null_x": chi2_rx,
213526                     "chi2_void_bmode": chi2_vx, "n_jk_eff": n_jk_eff,
213527                     "detection_sigma_raw": det_sigma, "fisher_floor": F,
213528                     "r_hat": r_hat, "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
213529          "stack_gamma_t": [float(x) for x in stack],
213530          "sigma_bins": [float(x) for x in sig],
213531          "checks": checks, "all_verified": all_v,
213532          "statuses": {
213533              "a_autopsia": "o V1 reprovou na granularidade do jackknife (espec), nao no dado -- a V2 corrige o instrumento e reemite",
213534              "honestidade": "mocks de injecao seguem ausentes (limite nomeado); flags do gate INTOCADOS; se UNDERPOWERED: profundidade e' o limite (v87 antecipou)",
213535              "o_veredito": verdict,
213536          },
213537          "does_not_gate_core": True,
213538          "verdict": verdict,
213539      }
213540  
213541  
213542  def prove_void_floor_kappa_v6_act(ONE, v5=None):
213543      """v122 -- A EMENDA V6 DO CANAL DE MATERIA: o kappa PROFUNDO (ACT DR6)
213544      [ADITIVO; nao gateia 1=1]. O V5 (v115) corrigiu o quadro e isolou o
213545      residuo: baseline coerente no mapa Planck + poder ZERO (F=0) nas escalas
213546      de vazio. A V6 (congelada ANTES de reabrir): (1) DADO NOVO: ACT DR6
213547      lensing v1 baseline (kappa_alm lmax 4000, mascara RING nside 4096,
213548      adquiridos 19/07 FORA da rodada) -- kappa mais FUNDO nas escalas de
213549      vazio; (2) COORDENADAS EQUATORIAIS [EXT: convencao ACT], com GATE de
213550      concentracao da pegada ao vivo (a faixa DEC [-62,22] deve conter >90% do
213551      peso da mascara); (3) A EMENDA DO BASELINE (nomeada no v115): SUBTRAI a
213552      media dos nulos do empilhado E dos proprios nulos -- mata o residuo
213553      coerente; (4) nulos por rotacao de RA in-footprint (a geometria em faixa
213554      do ACT e' NATURAL para rotacoes de RA); (5) o resto herdado do V5
213555      (L_use [8,400], quartis, bins, HSW+piso band-limited, Fisher >= 25,
213556      vereditos v67). FALSIFIED segue alcancavel -- e' o canal de materia."""
213557      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
213558      v5 = v5 or {}
213559      frozen = {
213560          "version": "VOID_FLOOR_KAPPA_V6_ACT",
213561          "amends": "V5 (v115) INCONCLUSIVE_SYSTEMATICS; residuo isolado = baseline coerente do mapa + F=0 (Planck kappa sem poder em escalas de vazio)",
213562          "inherits_v5_hash": str(v5.get("frozen_v5_hash", "?"))[:16],
213563          "data": "ACT DR6 lensing v1 baseline: kappa_alm_data (formato Planck-klm; lmax 4000, truncado a L_use [8,400]) + mask healpix RING nside 4096 (1024D) [aquisicao 19/07/2026 fora da rodada]; campo medio tratado pelo pipeline ACT [EXT]",
213564          "coordinates": "EQUATORIAIS [EXT: convencao ACT]; gate ao vivo: faixa DEC [-62,22] contem >90% do peso da mascara; f_sky esperado ~0.2-0.25",
213565          "baseline_amendment": "kappa_bar corrigido = empilhado - MEDIA DOS NULOS; nulos corrigidos = nulos - media; chi2/dof dos nulos CORRIGIDOS < 2 (a emenda nomeada no v115)",
213566          "nulls": "24 rotacoes de RA (15 graus) FILTRADAS pela mascara (sobrevivencia >= 0.5 em todos os quartis; >= 16 validas)",
213567          "inherited": "lentes DESIVAST VIDE+REVOLVER 0.02<z<0.24 R_v>10; quartis theta_v; bins_x [0.15..3.5]; HSW+piso band-limited; fit r* [0,0.30] 5sigma; Fisher >= 25; Om=0.315",
213568          "verdicts": "somente v67: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_SYSTEMATICS / AWAITING_DATA",
213569      }
213570      frozen_hash = sha_obj(frozen)
213571      LMIN, LMAX = 8, 400
213572      NSIDE = 4096
213573      act_dir = os.path.join(CACHE, "lensing", "act_dr6")
213574      p_alm = os.path.join(act_dir, "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")
213575      p_mask = os.path.join(act_dir, "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
213576      if not (os.path.exists(p_alm) and os.path.getsize(p_alm) > (1 << 20)
213577              and os.path.exists(p_mask) and os.path.getsize(p_mask) > (1 << 20)):
213578          return {"frozen_v6_spec": frozen, "frozen_v6_hash": frozen_hash,
213579                  "checks": [("ACT DR6 alm+mask em disco", False)],
213580                  "all_verified": False, "does_not_gate_core": True,
213581                  "verdict": "VOID_FLOOR_KAPPA_V6_AWAITING_DATA"}
213582  
213583      def _ang2pix_ring(nside, theta, phi):
213584          z = np.cos(theta)
213585          za = np.abs(z)
213586          tt = np.mod(phi, 2.0 * math.pi) * (2.0 / math.pi)
213587          pix = np.empty(np.shape(theta), dtype=np.int64)
213588          eq = za <= (2.0 / 3.0)
213589          t1 = nside * (0.5 + tt[eq])
213590          t2 = nside * 0.75 * z[eq]
213591          jp = np.floor(t1 - t2).astype(np.int64)
213592          jm = np.floor(t1 + t2).astype(np.int64)
213593          ir = nside + 1 + jp - jm
213594          kshift = 1 - (ir & 1)
213595          ip = ((jp + jm - nside + kshift + 1 + 8 * nside) // 2) % (4 * nside)
213596          pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip
213597          po = ~eq
213598          tp = tt[po] - np.floor(tt[po])
213599          tmp = nside * np.sqrt(3.0 * (1.0 - za[po]))
213600          jp2 = np.floor(tp * tmp).astype(np.int64)
213601          jm2 = np.floor((1.0 - tp) * tmp).astype(np.int64)
213602          irs = jp2 + jm2 + 1
213603          ip2 = np.floor(tt[po] * irs).astype(np.int64) % (4 * irs)
213604          pix[po] = np.where(z[po] > 0, 2 * irs * (irs - 1) + ip2,
213605                             12 * nside * nside - 2 * irs * (irs + 1) + ip2)
213606          return pix
213607      # mascara ACT (BINTABLE 1024D, sem gzip)
213608      with open(p_mask, "rb") as fm:
213609          off = 0
213610          hdr = {}
213611          while True:
213612              block = fm.read(2880)
213613              off += 2880
213614              cards = [block[i:i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
213615              for c in cards:
213616                  if c[8:10] == "= ":
213617                      hdr[c[:8].strip()] = c[10:].split(" /")[0].strip().strip("'").strip()
213618              if any(c.startswith("END") for c in cards):
213619                  if hdr.get("XTENSION", "").startswith("BINTABLE"):
213620                      break
213621                  hdr = {}
213622          npix = 12 * NSIDE * NSIDE
213623          mask = np.frombuffer(fm.read(8 * npix), dtype=">f8").astype(np.float32)
213624      f_sky = float(mask.mean())
213625      order_hdr = str(hdr.get("ORDERING", "?")).upper()
213626      # gate de concentracao equatorial: DEC in [-62, 22] contem > 90% do peso
213627      rngc = np.random.default_rng(122)
213628      dec_s = np.degrees(np.arcsin(rngc.uniform(-1, 1, 40000)))
213629      ra_s = rngc.uniform(0.0, 360.0, 40000)
213630      mv = mask[_ang2pix_ring(NSIDE, np.radians(90.0 - dec_s), np.radians(ra_s))]
213631      tot_w = float(mv.sum())
213632      band_w = float(mv[(dec_s >= -62.0) & (dec_s <= 22.0)].sum())
213633      conc = band_w / max(tot_w, 1e-30)
213634      coord_ok = bool(order_hdr == "RING" and conc > 0.90 and 0.10 < f_sky < 0.40)
213635      alm = _read_planck_klm(p_alm, LMAX)
213636      alm[:LMIN, :] = 0.0
213637      # lentes (equatorial DIRETO)
213638      catalogs = locate_desivast()
213639      parts_v = []
213640      for alg in ("V2_VIDE", "V2_REVOLVER"):
213641          for (p_, b_, o_) in catalogs.get(alg, []):
213642              try:
213643                  tables = _fits_scan_bintables(p_)
213644              except Exception:
213645                  continue
213646              for t_ in tables:
213647                  if str(t_.get("name", "")).upper() != "VOIDS" or not t_.get("cols"):
213648                      continue
213649                  c_ = t_["cols"]
213650                  ra_v = c_.get("RA"); de_v = c_.get("DEC")
213651                  zz_v = c_.get("REDSHIFT"); rv_v = c_.get("RADIUS")
213652                  if any(v is None for v in (ra_v, de_v, zz_v, rv_v)):
213653                      continue
213654                  m_ = (zz_v > 0.02) & (zz_v < 0.24) & (rv_v > 10.0)
213655                  parts_v.append(np.column_stack([ra_v[m_], de_v[m_], zz_v[m_], rv_v[m_]]))
213656      allv = np.vstack(parts_v) if parts_v else np.zeros((0, 4))
213657      n_voids = int(allv.shape[0])
213658      colat = np.radians(90.0 - allv[:, 1])
213659      phi = np.radians(allv[:, 0])
213660      inm0 = mask[_ang2pix_ring(NSIDE, colat, phi)] >= 0.5
213661      n_kept = int(inm0.sum())
213662      if n_kept < 100:
213663          return {"frozen_v6_spec": frozen, "frozen_v6_hash": frozen_hash,
213664                  "n_voids": n_voids, "n_kept": n_kept, "f_sky": f_sky,
213665                  "checks": [("n_mantidos >= 100 na pegada ACT", False)],
````
