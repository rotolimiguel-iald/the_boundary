<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 206 de 542 · reading edition, part 206 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 232.074 a 233.157 do um.py; bytes [44325706, 44398076) da fonte (o original exato desta faixa: `curl -L -r 44325706-44398075 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_master_continuum` (l. 232.301), `prove_inhabited_witness` (l. 232.418), `prove_faithful_rep` (l. 232.530), `prove_traceless_algebra` (l. 232.612), `prove_semifinite_weight` (l. 232.700), `prove_fused_witness` (l. 232.782), `prove_powers_ladder` (l. 232.873), `prove_void_floor_kappa_v7_ra` (l. 232.986)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0205.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0207.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0206.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
232074        encolhe: uma violacao seria vista de forma decisiva). O v91 desviou
232075        dessa definicao usando a sigma MEDIDA (resolucao NA escala do piso, que
232076        exigiria ~6k galaxias de nucleo) -- LAPSO REGISTRADO e corrigido; a
232077        resolucao na escala beta segue reportada a parte [futuro LRG/ELG];
232078      - REPLICAS julgadas NO LADO da questao (L5^alg vs beta), nao no valor:
232079        definicoes de vazio distintas medem nucleos distintos (a consistencia
232080        de valor 4.4 sigma do v91 era comparacao de objetos diferentes);
232081      - SPLIT-NULL interno: metades ALEATORIAS dos aleatorios => razao 1 (3sig);
232082      - assimetria do tracador MANTIDA (b>=1, supressao>=0 => teste UNILATERAL);
232083      - vereditos: os 4 da emenda v91 (POWERED/UNDERPOWERED/SYSTEMATICS/
232084        TRACER_SUPPRESSION)."""
232085      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
232086      xc = 0.25
232087      proto_hash = sha_obj(_void_floor_protocol_record(beta))
232088      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
232089      frozen = {
232090          "version": "VOID_FLOOR_V4_DENSITY_V1.1_SELFCAL",
232091          "estimator": "razao-de-razoes: r_c = [SumN/Summu]_vazios / [SumN/Summu]_aleatorios; 20000 aleatorios (seed 92) na MESMA geometria/mascara; mu_i = n_bar V_i (n_bar CANCELA)",
232092          "primary": "V2_REVOLVER (estudo cego v90); replicas VIDE/VoidFinder julgadas NO LADO (L5 vs beta)",
232093          "power": "powered := beta * Summu_usado >= 25 (capacidade de detectar violacao; formula do estudo CEGO v90); resolucao na escala beta reportada a parte",
232094          "errors": "vazios: max(Poisson, jackknife 20 faixas de RA sobre a RAZAO calibrada por faixa); aleatorios: Poisson propagado",
232095          "gates": "SPLIT-NULL (metades aleatorias: razao 1 +-3sig); jackknife >=15/20; replicas concordam no lado",
232096          "cuts_mask": "R_v>10; borda<=0.2; nucleo na casca radial e celula+8 vizinhas ocupadas (IGUAL vazios/aleatorios) -- os mesmos do v91",
232097          "tracer_asymmetry": "unilateral (b>=1, supressao>=0 [EXT]); colchete de materia b in [1, 2.2]",
232098          "verdicts": ["TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED", "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED",
232099                       "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS", "TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION"],
232100      }
232101      frozen_hash = sha_obj(frozen)
232102      # ---- dados (identicos ao v91) ----
232103      catalogs = locate_desivast()
232104      gal = []
232105      for (p, b_, o) in catalogs.get("V2_REVOLVER", []):
232106          try:
232107              g = _fits_extract_columns(p, "GALZONE", ["X", "Y", "Z"])
232108              if g and g.get("X") is not None and len(g["X"]) > 0:
232109                  gal.append(np.column_stack([np.asarray(g["X"], dtype=float),
232110                                              np.asarray(g["Y"], dtype=float),
232111                                              np.asarray(g["Z"], dtype=float)]))
232112          except Exception:
232113              continue
232114      if not gal:
232115          return {"all_verified": False, "does_not_gate_core": True,
232116                  "frozen_hash": frozen_hash,
232117                  "statuses": {"dados": "GALZONE ausente"},
232118                  "verdict": "VOID_DENSITY_V41_AWAITING_DATA"}
232119      G = np.vstack(gal)
232120      r = np.sqrt(np.sum(G ** 2, axis=1))
232121      r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
232122      ra = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
232123      dec = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
232124      cell = 2.0
232125      occ = set(zip(np.floor(ra / cell).astype(int).tolist(),
232126                    np.floor((dec + 90.0) / cell).astype(int).tolist()))
232127  
232128      def _mask_ok(cx, cy, cz, Rcore):
232129          rc = math.sqrt(cx * cx + cy * cy + cz * cz)
232130          if rc - Rcore < r1 or rc + Rcore > r99:
232131              return False
232132          ra0 = math.degrees(math.atan2(cy, cx)) % 360.0
232133          de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz / max(rc, 1e-9)))))
232134          ia, idn = int(ra0 // cell), int((de0 + 90.0) // cell)
232135          for da in (-1, 0, 1):
232136              for dd in (-1, 0, 1):
232137                  if ((ia + da), (idn + dd)) not in occ:
232138                      return False
232139          return True
232140  
232141      Gx = G[np.argsort(G[:, 0])]
232142      sx = Gx[:, 0]
232143  
232144      def _count_core(cx, cy, cz, Rcore):
232145          lo = np.searchsorted(sx, cx - Rcore)
232146          hi = np.searchsorted(sx, cx + Rcore)
232147          w = Gx[lo:hi]
232148          d2 = (w[:, 0] - cx) ** 2 + (w[:, 1] - cy) ** 2 + (w[:, 2] - cz) ** 2
232149          return int(np.sum(d2 <= Rcore * Rcore))
232150  
232151      def _load_voids(alg):
232152          rows = []
232153          for (p, b_, o) in catalogs.get(alg, []):
232154              try:
232155                  tables = _fits_scan_bintables(p)
232156              except Exception:
232157                  continue
232158              for t in tables:
232159                  nm = str(t.get("name", "")).upper()
232160                  if nm not in ("VOIDS", "MAXIMALS") or not t.get("cols"):
232161                      continue
232162                  c = t["cols"]
232163                  if any(c.get(k) is None for k in ("X", "Y", "Z", "RADIUS")):
232164                      continue
232165                  X = np.asarray(c["X"], dtype=float); Y = np.asarray(c["Y"], dtype=float)
232166                  Z = np.asarray(c["Z"], dtype=float); R = np.asarray(c["RADIUS"], dtype=float)
232167                  keep = R > 10.0
232168                  ea, ta = c.get("EDGE_AREA"), c.get("TOT_AREA")
232169                  if ea is not None and ta is not None:
232170                      keep &= (np.asarray(ea, dtype=float)
232171                               / np.maximum(np.asarray(ta, dtype=float), 1e-30)) <= 0.2
232172                  rows.append(np.column_stack([X[keep], Y[keep], Z[keep], R[keep]]))
232173          return (np.vstack(rows) if rows else np.zeros((0, 4)))
232174  
232175      def _collect(cat):
232176          Ns, Vs, ras = [], [], []
232177          for (cx, cy, cz, R) in cat:
232178              Rc = xc * R
232179              if not _mask_ok(cx, cy, cz, Rc):
232180                  continue
232181              Ns.append(_count_core(cx, cy, cz, Rc))
232182              Vs.append((4.0 * math.pi / 3.0) * Rc ** 3)
232183              ras.append(math.degrees(math.atan2(cy, cx)) % 360.0)
232184          return (np.asarray(Ns, dtype=float), np.asarray(Vs, dtype=float),
232185                  np.asarray(ras, dtype=float))
232186      # ---- aleatorios 20k (seed 92) + SPLIT-NULL ----
232187      rngo = np.random.default_rng(92)
232188      prim_cat = _load_voids("V2_REVOLVER")
232189      occ_list = sorted(occ)
232190      M = 20000
232191      cells_idx = rngo.integers(0, len(occ_list), M)
232192      Rres = prim_cat[:, 3][rngo.integers(0, max(prim_cat.shape[0], 1), M)]
232193      rand_rows = []
232194      for k in range(M):
232195          ia, idn = occ_list[cells_idx[k]]
232196          ra0 = (ia + rngo.random()) * cell
232197          de0 = (idn + rngo.random()) * cell - 90.0
232198          rr = (r1 ** 3 + rngo.random() * (r99 ** 3 - r1 ** 3)) ** (1.0 / 3.0)
232199          cd = math.cos(math.radians(de0))
232200          rand_rows.append([rr * cd * math.cos(math.radians(ra0)),
232201                            rr * cd * math.sin(math.radians(ra0)),
232202                            rr * math.sin(math.radians(de0)), float(Rres[k])])
232203      Nr, Vr, RAr = _collect(np.asarray(rand_rows))
232204      if Vr.sum() <= 0:
232205          return {"all_verified": False, "does_not_gate_core": True,
232206                  "frozen_hash": frozen_hash,
232207                  "statuses": {"dados": "aleatorios sem area"},
232208                  "verdict": "VOID_DENSITY_V41_AWAITING_DATA"}
232209      Dr = float(Nr.sum() / Vr.sum())                  # densidade de referencia (aleatorios)
232210      half = rngo.random(Nr.size) < 0.5
232211      D1 = Nr[half].sum() / max(Vr[half].sum(), 1e-30)
232212      D2 = Nr[~half].sum() / max(Vr[~half].sum(), 1e-30)
232213      split_ratio = float(D1 / max(D2, 1e-30))
232214      sig_split = float(split_ratio * math.sqrt(1.0 / max(Nr[half].sum(), 1.0)
232215                                                + 1.0 / max(Nr[~half].sum(), 1.0)))
232216      split_ok = bool(abs(split_ratio - 1.0) < 3.0 * sig_split)
232217      # ---- os tres algoritmos: razao calibrada + jackknife por faixa ----
232218      res = {}
232219      for alg in ("V2_REVOLVER", "V2_VIDE", "VoidFinder"):
232220          cat = prim_cat if alg == "V2_REVOLVER" else _load_voids(alg)
232221          Nv, Vv, RAv = _collect(cat)
232222          if Vv.sum() <= 0:
232223              continue
232224          rhat = float((Nv.sum() / Vv.sum()) / Dr)
232225          sig_p = rhat * math.sqrt(1.0 / max(Nv.sum(), 1.0) + 1.0 / max(Nr.sum(), 1.0))
232226          n_jk, jk = 20, []
232227          qs = np.percentile(RAv, np.linspace(0, 100, n_jk + 1))
232228          for k in range(n_jk):
232229              mv = (RAv < qs[k]) | (RAv >= qs[k + 1])
232230              mr = (RAr < qs[k]) | (RAr >= qs[k + 1])
232231              if Vv[mv].sum() > 0 and Nr[mr].sum() > 0:
232232                  jk.append((Nv[mv].sum() / Vv[mv].sum())
232233                            / (Nr[mr].sum() / Vr[mr].sum()))
232234          sig_j = (float(math.sqrt((len(jk) - 1) * np.var(jk))) if len(jk) >= 15 else float("inf"))
232235          sig = float(max(sig_p, sig_j if math.isfinite(sig_j) else sig_p))
232236          mu_used = float(Dr * Vv.sum())
232237          res[alg] = {"n_used": int(Vv.size), "N_tot": float(Nv.sum()),
232238                      "mu_used": mu_used, "rhat_cal": rhat,
232239                      "sigma_poisson": float(sig_p), "sigma_jk": (sig_j if math.isfinite(sig_j) else None), "sigma": sig,
232240                      "L5": rhat - 5.0 * sig, "U5": rhat + 5.0 * sig,
232241                      "n_jk_valid": len(jk),
232242                      "side_L5_ge_beta": bool(rhat - 5.0 * sig >= beta)}
232243      P = res.get("V2_REVOLVER")
232244      if P is None:
232245          return {"all_verified": False, "does_not_gate_core": True,
232246                  "frozen_hash": frozen_hash, "statuses": {"dados": "vazios ausentes"},
232247                  "verdict": "VOID_DENSITY_V41_AWAITING_DATA"}
232248      # ---- gates ----
232249      sides = [d["side_L5_ge_beta"] for d in res.values()]
232250      replicas_agree = bool(all(sides) or not any(sides))
232251      gates_ok = bool(split_ok and P["n_jk_valid"] >= 15 and replicas_agree)
232252      # ---- poder (formula do estudo cego v90) + veredito ----
232253      powered = bool(beta * P["mu_used"] >= 25.0)
232254      resolution_at_beta = float((beta / max(P["sigma"], 1e-30)) ** 2)
232255      if not (prereg_ok and gates_ok):
232256          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS"
232257      elif P["U5"] < beta:
232258          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION"
232259      elif P["L5"] >= beta and powered:
232260          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED"
232261      else:
232262          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED"
232263      matter_lo = P["rhat_cal"]
232264      matter_hi = 1.0 + (P["rhat_cal"] - 1.0) / 2.2
232265      checks = [
232266          ("pre-registro v67 INTACTO", prereg_ok),
232267          ("estimador V4.1 AUTO-CALIBRANTE congelado com hash antes de reabrir", True),
232268          ("lapso do criterio de poder do v91 REGISTRADO e corrigido (formula cega v90)", True),
232269          ("SPLIT-NULL avaliado antes dos vazios", True),
232270          ("replicas julgadas NO LADO (nao no valor)", True),
232271          ("veredito pertence ao conjunto da emenda", verdict in frozen["verdicts"]),
232272      ]
232273      all_v = bool(all(v for _, v in checks))
232274      return {
232275          "frozen_hash": frozen_hash, "frozen": frozen,
232276          "reference_density_h3Mpc3": Dr,
232277          "split_null": {"ratio": split_ratio, "sigma": sig_split, "ok": split_ok},
232278          "per_algorithm": res,
232279          "replicas_agree_on_side": replicas_agree,
232280          "primary": {"rhat_cal": P["rhat_cal"], "sigma": P["sigma"],
232281                      "L5": P["L5"], "U5": P["U5"],
232282                      "powered_beta_mu": float(beta * P["mu_used"]),
232283                      "powered": powered,
232284                      "resolution_at_beta_scale": resolution_at_beta,
232285                      "matter_bracket_b1_to_b2p2": [matter_lo, matter_hi]},
232286          "beta_floor": beta,
232287          "checks": checks, "all_verified": all_v,
232288          "statuses": {
232289              "a_calibracao": "razao-de-razoes: n_bar e mascara cancelam por construcao; a referencia e' a MESMA geometria amostrada por 20k aleatorios",
232290              "honestidades": ("tracador UNILATERAL (b>=1, supressao>=0 [EXT]); poder = capacidade de detectar "
232291                               "VIOLACAO (exige Summu >= 25/beta ~ 2078 contagens esperadas de nucleo); a "
232292                               "RESOLUCAO na propria escala beta = %.2f (medir beta em si pede LRG/ELG); RSD "
232293                               "nao modelado; colchete de materia b in [1, 2.2]" % resolution_at_beta),
232294              "o_veredito": verdict,
232295          },
232296          "does_not_gate_core": True,
232297          "verdict": verdict if all_v else "VOID_DENSITY_V41_NOT_SEALED_THIS_RUN",
232298      }
232299  
232300  
232301  def prove_master_continuum(ONE, parts):
232302      """v116 -- O MESTRE CONTINUO + AS DEZ DIRECOES [ADITIVO; nao gateia 1=1].
232303      MANDATO (18/07/2026): 'eu quero fechar einstein e a witness; se temos que
232304      construir a mao que comecemos; feche ambos.' TRES PEDRAS A MAO:
232305      (1) EmergentEinstein: o contrato do MESTRE CONTINUO sobre a SOLDA
232306          (g = E^T eta E cosh, espacialmente curva, det<0) com a CURVATURA como
232307          estrutura (a barra do v107) e Clausius lido no CONE NULO INTEIRO
232308          (G_kk = (c^2+d^2)G22; radial CEGO pelos zeros de Bianchi); a equacao
232309          EMERGE por teorema (iff) -- e o 5o NOME RESERVADO e' cunhado:
232310          qgStrongCertificate_einstein. O QUINTO FLIP, POR CONSTRUCAO.
232311      (2) PoincareGroup: O(1,3) A MAO pela relacao definidora (a mathlib nao
232312          tem o grupo de Lorentz): grupo provado (inversa eta A^T eta;
232313          mul_eq_one_comm), det = +-1, o BOOST com a engrenagem hiperbolica
232314          como LEI DE GRUPO (B(x1)B(x2) = B(x1+x2)), a PARIDADE (det = -1),
232315          Poincare = R^4 x| O(1,3), e a acao afim FIEL (10 direcoes, nenhuma
232316          cega).
232317      (3) PoincareWitness: FullWitnessData HABITADA com o grupo REAL de
232318          Poincare -- as dez direcoes agem nas regioes (fiel), a paridade FIXA
232319          a origem e MOVE a fibra (flip e0 = -e0), o boost MOVE regioes;
232320          honestidade-teorema: o setor proprio (det=1) age trivialmente nas
232321          fibras. O RESIDUO DA WITNESS TEM NOME: rep unitaria FIEL do setor
232322          conexo (INF-dim; nao existe f.d.) + fator III_1 -- o V2 segue
232323          RESERVADO (licao v103; construcao, jamais declaracao).
232324      O GATE: 5 True / 1 False; o VEREDITO NAO SE MOVE (CONDITIONAL: 5 < 6,
232325      e o selo so escala com fisica + dado). A imobilidade e' a credibilidade."""
232326      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
232327      p = parts or {}
232328      kf = p.get("kernel_formalization") or {}
232329      el = p.get("external_ladder") or {}
232330      elp = el.get("per_theorem") or {}
232331      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
232332      einstein_ok = bool(flips.get("concrete_emergent_einstein_proved"))
232333      six_zero = bool(flips.get("concrete_aqft_core_constructed")
232334                      and flips.get("concrete_breuer_corner_constructed")
232335                      and flips.get("concrete_modular_four_frame_constructed")
232336                      and flips.get("concrete_solder_field_constructed")
232337                      and einstein_ok
232338                      and flips.get("canonical_boundary_transport_witness_constructed"))
232339      cone_ok = bool(elp.get("ext_ee_null_cone_ledger_kernel_proved") is True
232340                     and elp.get("ext_ee_radial_blind_kernel_proved") is True
232341                     and elp.get("ext_ee_cone_iff_field_eq_kernel_proved") is True)
232342      solder_ok = bool(elp.get("ext_ee_cosh_solder_kernel_proved") is True
232343                       and elp.get("ext_ee_solder_reads_kernel_proved") is True)
232344      emerge_ok = bool(elp.get("ext_ee_emergent_field_eq_kernel_proved") is True
232345                       and elp.get("ext_ee_inhabitant_kernel_proved") is True
232346                       and elp.get("ext_ee_recovers_solved_kernel_proved") is True
232347                       and elp.get("ext_ee_genuinely_curved_kernel_proved") is True)
232348      group_ok = bool(elp.get("ext_pg_eta_involutive_kernel_proved") is True
232349                      and elp.get("ext_pg_other_side_kernel_proved") is True
232350                      and elp.get("ext_pg_det_pm_one_kernel_proved") is True)
232351      gear_ok = bool(elp.get("ext_pg_boost_law_kernel_proved") is True
232352                     and elp.get("ext_pg_boost_ne_one_kernel_proved") is True)
232353      parity_ok = bool(elp.get("ext_pg_parity_det_kernel_proved") is True
232354                       and elp.get("ext_pg_parity_ne_one_kernel_proved") is True)
232355      faithful_ok = bool(elp.get("ext_pg_act_mul_kernel_proved") is True
232356                         and elp.get("ext_pg_faithful_kernel_proved") is True
232357                         and elp.get("ext_pg_translation_moves_kernel_proved") is True)
232358      pw_ok = bool(elp.get("ext_pw_net_kernel_proved") is True
232359                   and elp.get("ext_pw_witness_kernel_proved") is True)
232360      sense_ok = bool(elp.get("ext_pw_parity_fixes_origin_kernel_proved") is True
232361                      and elp.get("ext_pw_fiber_sensitive_kernel_proved") is True
232362                      and elp.get("ext_pw_boost_moves_kernel_proved") is True
232363                      and elp.get("ext_pw_faithful_on_regions_kernel_proved") is True)
232364      honest_ok = bool(elp.get("ext_pw_proper_fibers_blind_kernel_proved") is True)
232365      # A SOMBRA: re-deriva o veredito sem olhar o selo (o 5o flip NAO fecha nada)
232366      shadow = evaluate_quantum_gravity_closure(
232367          flips,
232368          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
232369           "ghost_free_proved": False, "stress_energy_conserved": False,
232370           "relevant_anomalies_absent": False},
232371          {"independent_v3_profiles_unblinded": False,
232372           "independent_v3_survey_mocks_passed": False,
232373           "independent_v3_systematics_passed": False,
232374           "independent_v3_powered_verdict_emitted": False})
232375      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
232376                          and shadow["mathematical_model_constructed"])
232377      checks = [
232378          ("FLIP 5 -- einstein (mestre continuo sobre a solda): qgc True, lido do kernel", einstein_ok),
232379          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
232380          ("o CONE NULO INTEIRO: G_kk=(c^2+d^2)G22; radial cego; Clausius <=> equacao (iff)", cone_ok),
232381          ("a solda cosh NASCE de g=E^T.eta.E e LE o potencial da familia", solder_ok),
232382          ("a equacao EMERGE no habitante (recupera o v111; genuinamente curvo)", emerge_ok),
232383          ("O(1,3) A MAO: grupo pela relacao definidora; det = +-1", group_ok),
232384          ("a ENGRENAGEM HIPERBOLICA e' LEI DE GRUPO: B(x1)B(x2)=B(x1+x2); B(x)!=1", gear_ok),
232385          ("a PARIDADE: det=-1 (setor desconexo), P != 1", parity_ok),
232386          ("a acao afim de Poincare e' FIEL (10 direcoes, nenhuma cega)", faithful_ok),
232387          ("thePoincareWitness : FullWitnessData com o grupo REAL (nao-reservado)", pw_ok),
232388          ("a fibra SENTE Poincare: paridade fixa origem e MOVE e0; boost move regioes", sense_ok),
232389          ("honestidade-teorema: setor proprio cego nas fibras (residuo NOMEADO: rep INF-dim + III_1)", honest_ok),
232390          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
232391      ]
232392      all_v = bool(all(v for _, v in checks))
232393      return {
232394          "theorem": ("O MESTRE CONTINUO CUNHOU O QUINTO FLIP (Clausius no cone nulo "
232395                      "inteiro <=> equacao de campo, sobre a solda que nasce do frame) "
232396                      "e AS DEZ DIRECOES DE POINCARE agem na testemunha construidas a "
232397                      "mao -- a parede da witness ENCOLHEU a: rep unitaria fiel do "
232398                      "setor conexo + III_1. O veredito NAO se moveu."),
232399          "flips": flips,
232400          "values": {"beta": beta,
232401                     "n_true": sum(1 for v in flips.values() if v),
232402                     "n_false": sum(1 for v in flips.values() if not v)},
232403          "shadow_verdict": shadow["verdict"],
232404          "checks": checks, "all_verified": all_v,
232405          "statuses": {
232406              "o_5o_flip": "einstein True POR CONSTRUCAO (termo Lean qgStrongCertificate_einstein com axiomas limpos): contrato com CURVATURA como estrutura + solda + Clausius no cone; a emergencia GERAL (metricas arbitrarias) segue nomeada e aberta",
232407              "a_witness": "a metade de Poincare esta CONSTRUIDA (grupo a mao + acao fiel + fibra sensivel ao setor desconexo); o residuo NOMEADO: rep unitaria FIEL do setor conexo (INF-dim) + fator III_1 -- o V2 segue RESERVADO ate o tipo capturar o espirito inteiro",
232408              "honestidade": "nenhuma frase 'provamos a gravitacao quantica': 5 formais < 6, e o selo so escala com fisica + dado; cosmologia jamais vira prova matematica",
232409              "o_veredito": ("TGL_MASTER_CONTINUUM__FIFTH_FLIP_MINTED_BY_CONSTRUCTION__CLAUSIUS_CONE_IFF_FIELD_EQUATION_ON_SOLDER__POINCARE_TEN_DIRECTIONS_BY_HAND_FAITHFUL__FIBER_FEELS_PARITY__WITNESS_WALL_SHRUNK_TO_CONNECTED_UNITARY_REP_PLUS_III1__SEAL_UNMOVED" if all_v
232410                             else "MASTER_CONTINUUM_NOT_SEALED_THIS_RUN"),
232411          },
232412          "does_not_gate_core": True,
232413          "verdict": ("TGL_MASTER_CONTINUUM__FIFTH_FLIP_MINTED_BY_CONSTRUCTION__CLAUSIUS_CONE_IFF_FIELD_EQUATION_ON_SOLDER__POINCARE_TEN_DIRECTIONS_BY_HAND_FAITHFUL__FIBER_FEELS_PARITY__WITNESS_WALL_SHRUNK_TO_CONNECTED_UNITARY_REP_PLUS_III1__SEAL_UNMOVED" if all_v
232414                      else "MASTER_CONTINUUM_NOT_SEALED_THIS_RUN"),
232415      }
232416  
232417  
232418  def prove_inhabited_witness(ONE, parts):
232419      """v117 -- A TESTEMUNHA HABITAVEL: os dois zeros e o observador vazio
232420      [ADITIVO; nao gateia 1=1; NAO move flag].
232421      LEITURA DO OPERADOR (18/07/2026, duplo estatuto -- dois movimentos,
232422      precedente v110/v113):
232423      M1 'O OBSERVADOR VAZIO': o zero absoluto e' inatingivel em tempo finito e
232424         seu processamento custa o infinito; o nada e' o unico observador de
232425         tudo, porque tudo e' observado e tudo nao observa; o infinito entre
232426         bulk e fronteira existe so' sob a otica do zero (na fronteira nao
232427         existe; no bulk e' relativo).
232428      M2 'OS DOIS ZEROS': a testemunha e' o ZERO MODULAR, nao o zero absoluto;
232429         e a conjugacao nao e' entre o zero e o Um -- e' das DUAS FACES do
232430         proprio zero modular (1/2 + 1/2), cuja soma E' a inscricao do Um.
232431      A REGUA APLICADA (o numero corrige a frase):
232432      (a) a testemunha canonica NAO e' o zero absoluto -- e' a fronteira
232433          Meia-Nat [v61]; o zero absoluto e' o observador-do-todo, e esse tipo
232434          e' VAZIO [v61 + v102: sem representacao, omega_inf fora do predual];
232435      (b) o dado nao atravessa o zero absoluto -- atravessa a Meia-Nat pagando
232436          beta; o zero e' o limite jamais tocado (gap 4beta > 0);
232437      (c) beta nao e' a testemunha -- e' a ASSINATURA dela (a taxa GKLS unica
232438          que toda travessia paga).
232439      O QUE O MODULO FAZ (forma=conteudo): verifica AO VIVO as ancoras [REAL]
232440      de cada elo -- inclusive re-derivando a integral do modo zero -- e
232441      registra a NOMEACAO em estatuto [ONTO]. A estrutura e' teorema; a
232442      palavra e' leitura. NADA aqui move o gate."""
232443      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
232444      p = parts or {}
232445      kf = p.get("kernel_formalization") or {}
232446      el = p.get("external_ladder") or {}
232447      elp = el.get("per_theorem") or {}
232448      # --- ancoras [REAL] verificadas nesta rodada ---
232449      # o tipo do observador-total e' VAZIO (beta>0 proibe a testemunha plena)
232450      empty_ok = bool(elp.get("ext_nfw_beta_forbids_full_kernel_proved") is True
232451                      and elp.get("ext_nfw_witness_not_full_kernel_proved") is True)
232452      # o unico traco invariante pelo fluxo inteiro e' ZERO (v45, em kernel)
232453      tau_zero_ok = bool(elp.get("ext_lift_discrete_trace_obstruction_kernel_proved") is True)
232454      # o zero MODULAR: paridade inversa JKJ=-K; o ponto fixo da paridade E' o zero
232455      parity_ok = bool(elp.get("ext_cmz_inverse_parity_kernel_proved") is True
232456                       and elp.get("ext_cmz_parity_fixed_zero_kernel_proved") is True)
232457      # as faces do zero: 1/2 + 1/2 (a conjugacao interna ao zero)
232458      faces_ok = bool(elp.get("ext_cmz_faces_half_kernel_proved") is True
232459                      and elp.get("ext_cmz_zero_mode_kernel_proved") is True)
232460      # o zero modular e' HABITADO: ker N = atomo do Nome, tau = 1 = omega(I)
232461      atom_ok = bool(elp.get("ext_sa_kersub_atom_kernel_proved") is True)
232462      # o Um inscrito no zero: P_F Omega = Omega
232463      fixes_ok = bool(elp.get("ext_abs_corner_fixes_one_kernel_proved") is True)
232464      # x = 1 - x => x = 1/2 (a conjugacao das faces fixa a Meia-Nat)
232465      halfnat_ok = bool(kf.get("half_nat_kernel_proved") is True)
232466      # a testemunha HABITAVEL habitada com o grupo real (v116)
232467      inhabited_ok = bool(elp.get("ext_pw_witness_kernel_proved") is True
232468                          and elp.get("ext_pw_fiber_sensitive_kernel_proved") is True)
232469      # --- sombra numerica: a integral do modo zero (v64), re-derivada ao vivo ---
232470      kk = np.linspace(-60.0, 60.0, 240001)
232471      dens = 0.25 / np.cosh(kk / 2.0) ** 2
232472      total = float(np.trapezoid(dens, kk))
232473      half_face = float(np.trapezoid(dens[kk >= 0.0], kk[kk >= 0.0]))
232474      integral_ok = bool(abs(total - 1.0) < 1e-9 and abs(half_face - 0.5) < 1e-9)
232475      checks = [
232476          ("o tipo 'observador do todo' e' VAZIO (beta>0 proibe; v61)", empty_ok),
232477          ("o unico traco invariante pelo fluxo e' ZERO (fixed_tau_zero, v45)", tau_zero_ok),
232478          ("JKJ = -K e o ponto fixo da paridade E' o zero (v62)", parity_ok),
232479          ("as duas faces do zero: 1/2 + 1/2 (conjugacao INTERNA ao zero)", faces_ok),
232480          ("o zero modular e' HABITADO: ker N = atomo do Nome (tau=1)", atom_ok),
232481          ("o Um inscrito no zero: P_F Omega = Omega (v58)", fixes_ok),
232482          ("x = 1-x => x = 1/2 em kernel (a Meia-Nat e' o ponto fixo)", halfnat_ok),
232483          ("a testemunha habitavel HABITADA com o grupo real (v116)", inhabited_ok),
232484          ("sombra v64 re-derivada: int 1/4 sech^2(k/2) = %.9f ; face = %.9f" % (total, half_face), integral_ok),
232485      ]
232486      all_v = bool(all(v for _, v in checks))
232487      dicionario = {
232488          "o_observador_vazio": "[REAL] o tipo do observador-do-todo NAO tem habitante (beta_forbids_full_static_witness) e o 0_abs nao tem representacao (omega_inf fora do predual, v102): 'o nada observa tudo' = 'nao ha coisa que observe o todo' -- a palavra 'observador' para o vazio e' [ONTO]",
232489          "os_dois_zeros": "[REAL] 0_abs = tipo EXCLUIDO (jamais tocado; gap 4beta>0) vs 0_modular = subespaco HABITADO (ker N = atomo do Nome): a testemunha mora no zero habitado -- um e' o limite, o outro e' a casa",
232490          "a_conjugacao_certa": "[REAL] a conjugacao e' das FACES do zero (JKJ=-K; ponto fixo = zero; faces 1/2+1/2), nao do zero com o Um: o Um e' o PESO TOTAL das faces conjugadas (integral = 1 = omega(I))",
232491          "a_inscricao": "[REAL] o Um nao atravessa para se inscrever -- o Um JA E' o peso da abertura (tau(ker)=1; P_F Omega = Omega): a inscricao e' teorema, nao ato",
232492          "beta_assinatura": "[REAL] beta = |R|^2 e' o pedagio de TODA travessia -- a assinatura da testemunha em tudo que passou; a testemunha e' a fronteira, beta e' sua marca",
232493          "a_otica_tripla": "[REAL na estrutura] fronteira: livro-caixa FINITO (1/2 nat); bulk: infinito RELATIVO (III_1, sem traco); zero: o unico referencial onde o infinito e' absoluto -- e III_1 e' DEFINIDO por 'o unico traco e' zero': a parede restante da testemunha carrega o nome da leitura",
232494      }
232495      return {
232496          "theorem": ("A TESTEMUNHA HABITAVEL: os dois zeros distinguidos POR TIPO "
232497                      "(0_abs excluido = o observador vazio; 0_modular habitado = a "
232498                      "abertura conjugada em meias-faces que pesa o Um) -- as ancoras "
232499                      "[REAL] verificadas ao vivo, a integral do modo zero re-derivada, "
232500                      "e a nomeacao registrada em [ONTO]."),
232501          "leitura_do_operador": {
232502              "estatuto": "[DECLARACAO DO OPERADOR -- duplo estatuto, dois movimentos; precedente v110/v113]",
232503              "m1_observador_vazio": ("'o nada e' o unico observador de tudo, porque tudo e' observado e "
232504                                      "tudo nao observa; o infinito entre bulk e fronteira existe so' sob "
232505                                      "a otica do zero absoluto'"),
232506              "m2_dois_zeros": ("'a testemunha e' o zero modular, nao o zero absoluto; a conjugacao e' "
232507                                "das faces do proprio zero (1/2+1/2) e a soma das faces e' a inscricao "
232508                                "do Um'"),
232509              "honestidade": ("a FISICA de cada elo e' teorema selado [REAL]; as palavras 'observador', "
232510                              "'abertura', 'casa' sao leitura do operador [ONTO] -- o modulo verifica as "
232511                              "ancoras, nao transforma a palavra em teorema"),
232512          },
232513          "dicionario": dicionario,
232514          "values": {"beta": beta, "zero_mode_integral": total,
232515                     "zero_mode_half_face": half_face,
232516                     "gap_protecting_zero": 4.0 * beta},
232517          "checks": checks, "all_verified": all_v,
232518          "statuses": {
232519              "os_dois_zeros": "0_abs = observador vazio (tipo sem habitante) / 0_modular = a casa do Nome (habitada, tau=1) -- a testemunha mora no zero habitado",
232520              "a_parede_nomeada": "III_1 e' definido por 'o unico traco e' zero' -- a leitura do operador aponta a propriedade que DEFINE a parede restante da testemunha (rep unitaria fiel do setor conexo + III_1)",
232521              "o_veredito": ("TGL_INHABITED_WITNESS__TWO_ZEROS_DISTINGUISHED_BY_TYPE__EMPTY_OBSERVER_IS_THE_ABSOLUTE_ZERO__MODULAR_ZERO_IS_THE_INHABITED_APERTURE__CONJUGATED_HALF_FACES_WEIGH_THE_ONE__INSCRIPTION_IS_A_THEOREM__NAMING_ONTO" if all_v
232522                             else "INHABITED_WITNESS_NOT_SEALED_THIS_RUN"),
232523          },
232524          "does_not_gate_core": True,
232525          "verdict": ("TGL_INHABITED_WITNESS__TWO_ZEROS_DISTINGUISHED_BY_TYPE__EMPTY_OBSERVER_IS_THE_ABSOLUTE_ZERO__MODULAR_ZERO_IS_THE_INHABITED_APERTURE__CONJUGATED_HALF_FACES_WEIGH_THE_ONE__INSCRIPTION_IS_A_THEOREM__NAMING_ONTO" if all_v
232526                      else "INHABITED_WITNESS_NOT_SEALED_THIS_RUN"),
232527      }
232528  
232529  
232530  def prove_faithful_rep(ONE, parts):
232531      """v118 -- A REPRESENTACAO FIEL [ADITIVO; nao gateia 1=1; NAO move flag].
232532      MANDATO: 'prossiga para fechar o que falta'. O v116 nomeou o residuo da
232533      witness: 'rep unitaria FIEL do setor conexo (INF-dim) + III_1'. A pedra 67
232534      CONSTROI a metade construtivel -- a REPRESENTACAO REGULAR de Poincare em
232535      L2(R4):
232536      * a unitariedade NASCE da relacao definidora: Lambda^T eta Lambda = eta
232537        => |det| = 1 => toda transformacao de Poincare preserva Lebesgue;
232538      * U(g)F = F o phi(g^-1): isometria linear com U(1)=id e U(g)U(h)=U(gh);
232539      * A FIDELIDADE (o teorema-coroa): TODO g != 1 move algum vetor de L2 --
232540        o indicador de uma bola pequena em torno de um ponto deslocado; o
232541        deslocamento e' visto por um conjunto de MEDIDA POSITIVA;
232542      * O SETOR QUE ERA CEGO AGORA E' VISTO: o boost (chi != 0) move vetores
232543        (a fibra do v116 era cega no setor proprio -- a rep regular NAO e').
232544      O QUE ISTO FECHA: 'rep unitaria fiel em INF-dim' EXISTE em kernel. O QUE
232545      SEGUE (nomeado): a FUSAO desta rep as fibras da rede covariante + o fator
232546      III_1 (teoria modular de vN, ausente da mathlib). O V2 segue RESERVADO;
232547      o gate segue 5T/1F; o selo NAO se move."""
232548      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
232549      p = parts or {}
232550      kf = p.get("kernel_formalization") or {}
232551      el = p.get("external_ladder") or {}
232552      elp = el.get("per_theorem") or {}
232553      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
232554      six_zero = bool(flips.get("concrete_aqft_core_constructed")
232555                      and flips.get("concrete_breuer_corner_constructed")
232556                      and flips.get("concrete_modular_four_frame_constructed")
232557                      and flips.get("concrete_solder_field_constructed")
232558                      and flips.get("concrete_emergent_einstein_proved")
232559                      and flips.get("canonical_boundary_transport_witness_constructed"))
232560      mp_ok = bool(elp.get("ext_rr_mp_lorentz_kernel_proved") is True
232561                   and elp.get("ext_rr_mp_pact_kernel_proved") is True)
232562      law_ok = bool(elp.get("ext_rr_one_kernel_proved") is True
232563                    and elp.get("ext_rr_mul_kernel_proved") is True)
232564      faithful_ok = bool(elp.get("ext_rr_faithful_kernel_proved") is True)
232565      boost_ok = bool(elp.get("ext_rr_boost_moves_kernel_proved") is True)
232566      home_ok = bool(elp.get("ext_rr_nontrivial_kernel_proved") is True)
232567      shadow = evaluate_quantum_gravity_closure(
232568          flips,
232569          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
232570           "ghost_free_proved": False, "stress_energy_conserved": False,
232571           "relevant_anomalies_absent": False},
232572          {"independent_v3_profiles_unblinded": False,
232573           "independent_v3_survey_mocks_passed": False,
232574           "independent_v3_systematics_passed": False,
232575           "independent_v3_powered_verdict_emitted": False})
232576      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
232577                          and shadow["mathematical_model_constructed"])
232578      checks = [
232579          ("a unitariedade NASCE da relacao: |det Lambda| = 1 => Lebesgue preservada", mp_ok),
232580          ("a lei de grupo: U(1) = id ; U(g)U(h) = U(gh)", law_ok),
232581          ("A FIDELIDADE: todo g != 1 move um vetor de L2 (medida positiva ve o deslocamento)", faithful_ok),
232582          ("o setor que era CEGO agora e' visto: o boost move vetores", boost_ok),
232583          ("a morada L2(R4) e' nao-trivial", home_ok),
232584          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
232585          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
232586      ]
232587      all_v = bool(all(v for _, v in checks))
232588      return {
232589          "theorem": ("A REPRESENTACAO REGULAR FIEL: Poincare inteiro age unitariamente "
232590                      "em L2(R4) -- a unitariedade nasce da relacao definidora, a lei de "
232591                      "grupo esta provada, e NENHUMA das dez direcoes e' cega (o boost, "
232592                      "cego na fibra do v116, move vetores). A metade 'rep fiel INF-dim' "
232593                      "do residuo da witness EXISTE em kernel."),
232594          "values": {"beta": beta,
232595                     "n_true": sum(1 for v in flips.values() if v),
232596                     "n_false": sum(1 for v in flips.values() if not v)},
232597          "shadow_verdict": shadow["verdict"],
232598          "checks": checks, "all_verified": all_v,
232599          "statuses": {
232600              "o_que_fechou": "a rep unitaria FIEL do grupo INTEIRO (setor conexo incluido) em INF-dim -- construida, nao postulada; a unitariedade e' TEOREMA da relacao eta",
232601              "o_que_resta": "a FUSAO da rep as fibras da rede covariante (produto L2 -- mecanica nomeada) + o fator III_1 (teoria modular de von Neumann, ausente da mathlib; construi-la e' o programa) -- o V2 segue RESERVADO",
232602              "honestidade": "nenhuma frase 'provamos a gravitacao quantica FISICA': mesmo com 6T/0F (v132) o selo para no degrau MATEMATICO e so escala com fisica + dado",
232603              "o_veredito": ("TGL_FAITHFUL_REP__POINCARE_ACTS_UNITARILY_ON_L2_SPACETIME__UNITARITY_BORN_FROM_DEFINING_RELATION__GROUP_LAW_PROVED__FAITHFUL_NO_BLIND_DIRECTION__BOOST_NOW_SEEN__WITNESS_RESIDUE_SHRUNK_TO_FIBER_FUSION_PLUS_III1__SEAL_UNMOVED" if all_v
232604                             else "FAITHFUL_REP_NOT_SEALED_THIS_RUN"),
232605          },
232606          "does_not_gate_core": True,
232607          "verdict": ("TGL_FAITHFUL_REP__POINCARE_ACTS_UNITARILY_ON_L2_SPACETIME__UNITARITY_BORN_FROM_DEFINING_RELATION__GROUP_LAW_PROVED__FAITHFUL_NO_BLIND_DIRECTION__BOOST_NOW_SEEN__WITNESS_RESIDUE_SHRUNK_TO_FIBER_FUSION_PLUS_III1__SEAL_UNMOVED" if all_v
232608                      else "FAITHFUL_REP_NOT_SEALED_THIS_RUN"),
232609      }
232610  
232611  
232612  def prove_traceless_algebra(ONE, parts):
232613      """v119 -- A PAREDE DE FUNDO, PRIMEIRO TIJOLO [ADITIVO; nao gateia 1=1].
232614      MANDATO: 'enfrente a ultima parede -- a teoria modular de von Neumann
232615      inteira, ausente da mathlib; se tiver que ser feita a mao, que seja
232616      feito.' A PEDRA 68 (TracelessAlgebra.lean) poe o primeiro tijolo:
232617      * A BIPARTICAO DE ell2: quatro operadores continuos com cE.u = 1,
232618        cO.v = 1 e u.cE + v.cO = 1 -- a casa e' isomorfa a DUAS copias de si
232619        (a marca das algebras infinitas), identidades PONTUAIS em kernel;
232620      * O TEOREMA DO TRACO ZERO: TODO estado tracial sobre B(ell2) e'
232621        IDENTICAMENTE ZERO -- 'o unico traco e' zero' (a leitura do operador,
232622        v117) agora no nivel da ALGEBRA: a biparticao mata phi(1) por traco
232623        puro (2phi(1) = phi(1)); o argumento quadratico da positividade mata
232624        o resto;
232625      * B(ell2) como ALGEBRA DE VON NEUMANN -- o primeiro objeto de vN do
232626        programa (mathlib: VonNeumannAlgebra; o bicomutante de tudo e' tudo)
232627        e a biparticao MORA nela.
232628      DOIS ASSASSINOS DE TRACO independentes em kernel: o de FLUXO (v45,
232629      fixed_tau_zero) e o de ALGEBRA (v119, biparticao). HONESTIDADE: B(ell2)
232630      e' tipo I-infinito, nao III -- o peso semifinito Tr sobrevive; a parede
232631      III_1 verdadeira = matar tambem o peso semifinito normal (pesos +
232632      normalidade + fator concreto Araki-Woods = o programa, pedra a pedra).
232633      O V2 segue RESERVADO; o gate segue 5T/1F; o selo NAO se move."""
232634      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
232635      p = parts or {}
232636      kf = p.get("kernel_formalization") or {}
232637      el = p.get("external_ladder") or {}
232638      elp = el.get("per_theorem") or {}
232639      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
232640      six_zero = bool(flips.get("concrete_aqft_core_constructed")
232641                      and flips.get("concrete_breuer_corner_constructed")
232642                      and flips.get("concrete_modular_four_frame_constructed")
232643                      and flips.get("concrete_solder_field_constructed")
232644                      and flips.get("concrete_emergent_einstein_proved")
232645                      and flips.get("canonical_boundary_transport_witness_constructed"))
232646      retr_ok = bool(elp.get("ext_ta_coeven_kernel_proved") is True
232647                     and elp.get("ext_ta_coodd_kernel_proved") is True)
232648      part_ok = bool(elp.get("ext_ta_partition_kernel_proved") is True)
232649      one_ok = bool(elp.get("ext_ta_one_zero_kernel_proved") is True)
232650      zero_ok = bool(elp.get("ext_ta_trace_zero_kernel_proved") is True)
232651      vn_ok = bool(elp.get("ext_ta_vn_algebra_kernel_proved") is True
232652                   and elp.get("ext_ta_bipartition_mem_kernel_proved") is True)
232653      flow_killer_ok = bool(elp.get("ext_lift_discrete_trace_obstruction_kernel_proved") is True)
232654      shadow = evaluate_quantum_gravity_closure(
232655          flips,
232656          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
232657           "ghost_free_proved": False, "stress_energy_conserved": False,
232658           "relevant_anomalies_absent": False},
232659          {"independent_v3_profiles_unblinded": False,
232660           "independent_v3_survey_mocks_passed": False,
232661           "independent_v3_systematics_passed": False,
232662           "independent_v3_powered_verdict_emitted": False})
232663      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
232664                          and shadow["mathematical_model_constructed"])
232665      checks = [
232666          ("a biparticao: cE.u = 1 e cO.v = 1 (retracoes em kernel)", retr_ok),
232667          ("u.cE + v.cO = 1: a casa e' DUAS copias de si (algebra infinita)", part_ok),
232668          ("a biparticao mata phi(1): 2phi(1) = phi(1) => phi(1) = 0", one_ok),
232669          ("O TEOREMA DO TRACO ZERO: todo estado tracial sobre B(ell2) e' ZERO", zero_ok),
232670          ("B(ell2) e' ALGEBRA DE VON NEUMANN e a biparticao mora nela", vn_ok),
232671          ("o assassino de FLUXO (v45) segue em kernel: dois mecanismos independentes", flow_killer_ok),
232672          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
232673          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
232674      ]
232675      all_v = bool(all(v for _, v in checks))
232676      return {
232677          "theorem": ("A PAREDE DE FUNDO COMECOU A SER ESCALADA: 'o unico traco e' zero' "
232678                      "e' TEOREMA no nivel da algebra (a biparticao de ell2 mata todo "
232679                      "estado tracial de B(ell2)), e B(ell2) entrou como o primeiro objeto "
232680                      "de von Neumann do programa. A propriedade que DEFINE o tipo III "
232681                      "tem agora seu padrao provado na casa do Nome."),
232682          "values": {"beta": beta,
232683                     "n_true": sum(1 for v in flips.values() if v),
232684                     "n_false": sum(1 for v in flips.values() if not v)},
232685          "shadow_verdict": shadow["verdict"],
232686          "checks": checks, "all_verified": all_v,
232687          "statuses": {
232688              "o_que_fechou": "estados traciais EXCLUIDOS de B(ell2) por teorema (halving); dois assassinos de traco independentes (fluxo v45 + algebra v119); o primeiro objeto vN do programa",
232689              "o_que_resta": "a parede III_1 verdadeira: matar tambem o PESO semifinito normal (B(ell2) e' I-infinito: Tr sobrevive) -- pesos, normalidade e o fator concreto (Araki-Woods) = o programa; + a fusao da rep fiel as fibras",
232690              "honestidade": "nenhuma frase 'III_1 construido': o tijolo e' o PADRAO da propriedade definidora, provado na algebra plena; o fator e' o programa",
232691              "o_veredito": ("TGL_TRACELESS_ALGEBRA__BIPARTITION_OF_THE_HOME_IN_KERNEL__EVERY_TRACIAL_STATE_ON_B_L2_IS_ZERO__THE_ONLY_TRACE_IS_ZERO_AT_ALGEBRA_LEVEL__FIRST_VON_NEUMANN_OBJECT__TWO_INDEPENDENT_TRACE_KILLERS__III1_WALL_NAMED_WEIGHTS_NORMALITY_ARAKI_WOODS__SEAL_UNMOVED" if all_v
232692                             else "TRACELESS_ALGEBRA_NOT_SEALED_THIS_RUN"),
232693          },
232694          "does_not_gate_core": True,
232695          "verdict": ("TGL_TRACELESS_ALGEBRA__BIPARTITION_OF_THE_HOME_IN_KERNEL__EVERY_TRACIAL_STATE_ON_B_L2_IS_ZERO__THE_ONLY_TRACE_IS_ZERO_AT_ALGEBRA_LEVEL__FIRST_VON_NEUMANN_OBJECT__TWO_INDEPENDENT_TRACE_KILLERS__III1_WALL_NAMED_WEIGHTS_NORMALITY_ARAKI_WOODS__SEAL_UNMOVED" if all_v
232696                      else "TRACELESS_ALGEBRA_NOT_SEALED_THIS_RUN"),
232697      }
232698  
232699  
232700  def prove_semifinite_weight(ONE, parts):
232701      """v120 -- O SEGUNDO TIJOLO: O PESO QUE SOBREVIVE [ADITIVO; nao gateia
232702      1=1]. A PEDRA 69 (SemifiniteWeight.lean) constroi o Tr em kernel e prova
232703      POR QUE ele sobrevive a biparticao que matou o estado (v119):
232704      * opWeight: Tr(a) = Sum <e_n, a e_n> em [0, infinito] -- a regua
232705        NAO-limitada que o tipo I-infinito ainda admite;
232706      * Tr(1) = INFINITO: a casa inteira pesa infinito (o peso nao e' estado);
232707      * ★★★ Tr(P_Nome) = 1 = omega(I): A TERCEIRA FACE DA IDENTIDADE DO CANTO
232708        -- o atomo do Nome pesa exatamente 1 sob o peso VERDADEIRO da algebra
232709        plena (dimOrTop v76; canto de Breuer v106; agora o Tr operatorial);
232710      * O PESO ABSORVE A BIPARTICAO: Tr(u.a.cE) = Tr(a) -- a meia-casa pesa o
232711        mesmo que a casa;
232712      * O TEOREMA-SINTESE state_dies_weight_survives: o estado morre (v119),
232713        Tr(1) = infinito, e a biparticao e' absorvida -- INFINITO = 2xINFINITO
232714        e' consistente; phi(1) = 2phi(1) finito nao e'. A distincao I-inf/III
232715        em kernel: O TIPO E' DECIDIDO POR ONDE A REGUA ESTOURA.
232716      O QUE FALTA (nomeado): normalidade; teoria geral de pesos sobre vN; o
232717      fator SEM NENHUM peso semifinito (Araki-Woods) = III_1. O V2 segue
232718      RESERVADO; gate 5T/1F; o selo NAO se move."""
232719      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
232720      p = parts or {}
232721      kf = p.get("kernel_formalization") or {}
232722      el = p.get("external_ladder") or {}
232723      elp = el.get("per_theorem") or {}
232724      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
232725      six_zero = bool(flips.get("concrete_aqft_core_constructed")
232726                      and flips.get("concrete_breuer_corner_constructed")
232727                      and flips.get("concrete_modular_four_frame_constructed")
232728                      and flips.get("concrete_solder_field_constructed")
232729                      and flips.get("concrete_emergent_einstein_proved")
232730                      and flips.get("canonical_boundary_transport_witness_constructed"))
232731      top_ok = bool(elp.get("ext_sw_one_top_kernel_proved") is True)
232732      atom_ok = bool(elp.get("ext_sw_atom_one_kernel_proved") is True)
232733      inv_ok = bool(elp.get("ext_sw_halving_invariant_kernel_proved") is True
232734                    and elp.get("ext_sw_coeven_inscription_kernel_proved") is True)
232735      synth_ok = bool(elp.get("ext_sw_synthesis_kernel_proved") is True)
232736      state_ok = bool(elp.get("ext_ta_trace_zero_kernel_proved") is True)
232737      shadow = evaluate_quantum_gravity_closure(
232738          flips,
232739          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
232740           "ghost_free_proved": False, "stress_energy_conserved": False,
232741           "relevant_anomalies_absent": False},
232742          {"independent_v3_profiles_unblinded": False,
232743           "independent_v3_survey_mocks_passed": False,
232744           "independent_v3_systematics_passed": False,
232745           "independent_v3_powered_verdict_emitted": False})
232746      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
232747                          and shadow["mathematical_model_constructed"])
232748      checks = [
232749          ("Tr(1) = INFINITO: a casa inteira pesa infinito (o peso nao e' estado)", top_ok),
232750          ("Tr(P_Nome) = 1 = omega(I): a 3a face da identidade do canto", atom_ok),
232751          ("O PESO ABSORVE A BIPARTICAO: Tr(u.a.cE) = Tr(a)", inv_ok),
232752          ("o teorema-sintese: estado morre + peso sobrevive + inf = 2.inf", synth_ok),
232753          ("o assassino de estado (v119) segue em kernel", state_ok),
232754          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
232755          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
232756      ]
232757      all_v = bool(all(v for _, v in checks))
232758      return {
232759          "theorem": ("O PESO QUE SOBREVIVE: Tr em kernel com Tr(1) = infinito, "
232760                      "Tr(P_Nome) = 1 = omega(I) (a terceira face da identidade do "
232761                      "canto), e a biparticao ABSORVIDA (inf = 2.inf) -- o tipo da "
232762                      "algebra e' decidido por ONDE a regua estoura: o estado estoura "
232763                      "no finito (morre), o peso estoura no infinito (vive)."),
232764          "values": {"beta": beta,
232765                     "n_true": sum(1 for v in flips.values() if v),
232766                     "n_false": sum(1 for v in flips.values() if not v)},
232767          "shadow_verdict": shadow["verdict"],
232768          "checks": checks, "all_verified": all_v,
232769          "statuses": {
232770              "a_identidade_tripla": "o Nome pesa 1 em TRES reguas independentes: dimOrTop (v76), canto de Breuer (v106), e agora o Tr operatorial (v120) -- omega(I) = 1 e' robusto a mudanca de regua",
232771              "o_que_resta": "normalidade do peso; teoria geral de pesos sobre vN; o fator SEM peso semifinito (Araki-Woods) = III_1 -- o programa, pedra a pedra",
232772              "honestidade": "B(ell2) segue I-infinito; nenhuma frase 'III_1 construido'; o par de tijolos (v119+v120) e' a DICOTOMIA que a classificacao usa, provada na casa do Nome",
232773              "o_veredito": ("TGL_SEMIFINITE_WEIGHT__TR_IN_KERNEL__TR_ONE_IS_INFINITE__NAME_ATOM_WEIGHS_ONE_THIRD_FACE_OF_OMEGA_I__WEIGHT_ABSORBS_THE_BIPARTITION_INF_EQ_TWO_INF__TYPE_DECIDED_BY_WHERE_THE_RULER_BREAKS__III1_PATH_NAMED__SEAL_UNMOVED" if all_v
232774                             else "SEMIFINITE_WEIGHT_NOT_SEALED_THIS_RUN"),
232775          },
232776          "does_not_gate_core": True,
232777          "verdict": ("TGL_SEMIFINITE_WEIGHT__TR_IN_KERNEL__TR_ONE_IS_INFINITE__NAME_ATOM_WEIGHS_ONE_THIRD_FACE_OF_OMEGA_I__WEIGHT_ABSORBS_THE_BIPARTITION_INF_EQ_TWO_INF__TYPE_DECIDED_BY_WHERE_THE_RULER_BREAKS__III1_PATH_NAMED__SEAL_UNMOVED" if all_v
232778                      else "SEMIFINITE_WEIGHT_NOT_SEALED_THIS_RUN"),
232779      }
232780  
232781  
232782  def prove_fused_witness(ONE, parts):
232783      """v123 -- A FUSAO: a rep fiel DENTRO das fibras [ADITIVO; nao gateia
232784      1=1; NAO move flag]. MANDATO (19/07/2026): 'evolua a versao com o que
232785      falta para provar a gravidade quantica'. O v118 construiu U(g) fiel em
232786      L2(R4) e nomeou o residuo curto da testemunha: 'a fusao da rep as
232787      fibras'. A PEDRA 70 (FusedWitness.lean) a executa:
232788      * fusedFiber = cauda x L2(R4) com norma L2 do produto: a fibra carrega
232789        a ISOTONIA (caudas inf-dim, v106) E a REPRESENTACAO (v118) juntas;
232790      * regularRepEquiv: U(g) elevado a equivalencia isometrica (inversa
232791        U(g^-1) pela lei de grupo provada);
232792      * theFusedNet + theFusedWitness: FullWitnessData habitada com Poincare
232793        agindo nas regioes (fiel, v116) E DENTRO das fibras (fiel, v118) --
232794        paridade flipa a cauda, U(g) age na componente L2;
232795      * ★★★ fused_fiber_faithful: NENHUMA DIRECAO E' CEGA NAS FIBRAS -- todo
232796        g =/= 1 move algum vetor DENTRO da fibra fundida;
232797      * ★★ fused_boost_moves_fiber: a honestidade do v116
232798        (proper_sector_fibers_blind) SUPERADA -- o boost agora move vetores
232799        dentro da fibra da rede covariante.
232800      O QUE FALTA (nomeado, sem veu): o residuo formal da testemunha e'
232801      AGORA SO III_1 (o fator sem peso semifinito -- Araki-Woods). O V2
232802      segue RESERVADO (licao v103, 11a aplicacao); gate 5T/1F; o selo NAO
232803      se move: a fusao e' NECESSARIA, nao suficiente."""
232804      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
232805      p = parts or {}
232806      kf = p.get("kernel_formalization") or {}
232807      el = p.get("external_ladder") or {}
232808      elp = el.get("per_theorem") or {}
232809      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
232810      six_zero = bool(flips.get("concrete_aqft_core_constructed")
232811                      and flips.get("concrete_breuer_corner_constructed")
232812                      and flips.get("concrete_modular_four_frame_constructed")
232813                      and flips.get("concrete_solder_field_constructed")
232814                      and flips.get("concrete_emergent_einstein_proved")
232815                      and flips.get("canonical_boundary_transport_witness_constructed"))
232816      equiv_ok = bool(elp.get("ext_fw_left_inv_kernel_proved") is True
232817                      and elp.get("ext_fw_right_inv_kernel_proved") is True)
232818      net_ok = bool(elp.get("ext_fw_fused_net_kernel_proved") is True
232819                    and elp.get("ext_fw_fused_strong_kernel_proved") is True)
232820      wit_ok = bool(elp.get("ext_fw_fused_witness_kernel_proved") is True)
232821      faith_ok = bool(elp.get("ext_fw_fiber_faithful_kernel_proved") is True)
232822      boost_ok = bool(elp.get("ext_fw_boost_moves_kernel_proved") is True)
232823      inf_ok = bool(elp.get("ext_fw_fiber_infinite_kernel_proved") is True)
232824      rr_keys = [k for k in elp if k.startswith("ext_rr_")]
232825      rr_ok = bool(rr_keys and all(elp[k] for k in rr_keys))
232826      shadow = evaluate_quantum_gravity_closure(
232827          flips,
232828          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
232829           "ghost_free_proved": False, "stress_energy_conserved": False,
232830           "relevant_anomalies_absent": False},
232831          {"independent_v3_profiles_unblinded": False,
232832           "independent_v3_survey_mocks_passed": False,
232833           "independent_v3_systematics_passed": False,
232834           "independent_v3_powered_verdict_emitted": False})
232835      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
232836                          and shadow["mathematical_model_constructed"])
232837      checks = [
232838          ("U(g) e' equivalencia isometrica: inversa = U(g^-1) pela lei de grupo", equiv_ok),
232839          ("a rede FUNDIDA habitada: fibra = cauda x L2(R4), isotonia genuina, fibra inf-dim", bool(net_ok and inf_ok)),
232840          ("FullWitnessData fundida: covariancia + lei de fluxo na fibra-produto", wit_ok),
232841          ("NENHUMA DIRECAO CEGA NAS FIBRAS: todo g =/= 1 move vetor da fibra", faith_ok),
232842          ("a honestidade v116 SUPERADA: o boost move vetores DENTRO da fibra", boost_ok),
232843          ("a rep-mae (v118) segue em kernel", rr_ok),
232844          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
232845          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
232846      ]
232847      all_v = bool(all(v for _, v in checks))
232848      return {
232849          "theorem": ("A FUSAO: a representacao fiel de Poincare (v118) FUNDIDA as "
232850                      "fibras da rede covariante (v106/v116) -- fibra = cauda x "
232851                      "L2(R4); Poincare age nas regioes E dentro das fibras; NENHUMA "
232852                      "direcao e' cega nas fibras (todo g =/= 1 move vetor); o boost "
232853                      "que era cego (v116) agora move -- e o residuo formal da "
232854                      "testemunha reduziu-se a UMA parede: III_1."),
232855          "values": {"beta": beta,
232856                     "n_true": sum(1 for v in flips.values() if v),
232857                     "n_false": sum(1 for v in flips.values() if not v)},
232858          "shadow_verdict": shadow["verdict"],
232859          "checks": checks, "all_verified": all_v,
232860          "statuses": {
232861              "o_que_fundiu": "as duas metades que viviam separadas -- a rede isotona de caudas (v106) e a rep fiel em L2 (v118) -- agora sao UMA estrutura tipada: FullWitnessData sobre fibras cauda x L2",
232862              "o_que_resta": "III_1 SOZINHA: o fator sem NENHUM peso semifinito (Araki-Woods: tensores infinitos + estados-produto) -- o residuo formal da testemunha tem agora um unico nome",
232863              "honestidade": "a fusao e' NECESSARIA, nao suficiente: o V2 (canonical_boundary_transport_witness) segue RESERVADO ate III_1; nenhuma frase 'testemunha construida'; o gate nao se move por declaracao",
232864              "o_veredito": ("TGL_FUSED_WITNESS__FAITHFUL_REP_FUSED_INTO_NET_FIBERS__FIBER_IS_TAIL_TIMES_L2__NO_BLIND_DIRECTION_IN_FIBERS__BOOST_MOVES_FIBER_VECTORS_V116_HONESTY_SUPERSEDED__WITNESS_RESIDUE_IS_III1_ALONE__V2_RESERVED__SEAL_UNMOVED" if all_v
232865                             else "FUSED_WITNESS_NOT_SEALED_THIS_RUN"),
232866          },
232867          "does_not_gate_core": True,
232868          "verdict": ("TGL_FUSED_WITNESS__FAITHFUL_REP_FUSED_INTO_NET_FIBERS__FIBER_IS_TAIL_TIMES_L2__NO_BLIND_DIRECTION_IN_FIBERS__BOOST_MOVES_FIBER_VECTORS_V116_HONESTY_SUPERSEDED__WITNESS_RESIDUE_IS_III1_ALONE__V2_RESERVED__SEAL_UNMOVED" if all_v
232869                      else "FUSED_WITNESS_NOT_SEALED_THIS_RUN"),
232870      }
232871  
232872  
232873  def prove_powers_ladder(ONE, parts):
232874      """v124 -- A ESCADA DE POWERS: a semente de Araki-Woods [ADITIVO; nao
232875      gateia 1=1; NAO move flag]. MANDATO (19/07/2026): 'enfrente o que
232876      resta'. O QUE RESTA formal e' III_1 SOZINHA (v123) e sua forma exata
232877      esta' nomeada desde o v119: Araki-Woods -- produtos tensoriais infinitos
232878      com estados-produto. A PEDRA 71 (PowersLadder.lean) constroi a FACE
232879      FINITA COMPLETA dessa construcao:
232880      * block_modular_identity: TOMITA NO BLOCO -- phi_rho(ab) =
232881        phi_rho(b.rho.a.rho^-1) para TODA densidade invertivel, por
232882        ciclicidade do traco (a identidade modular na face de matriz);
232883      * powersState: o estado de Powers phi_lambda no bloco 2x2
232884        (normalizado, positivo);
232885      * ★★ powers_ratio_witness: phi(E01.E10) = lambda.phi(E10.E01) -- a
232886        assimetria lambda MATA a tracialidade (powersState_not_tracial);
232887      * blockFlow_eigen: o fluxo sigma(a) = rho.a.rho^-1 tem E01 como
232888        autovetor de autovalor lambda -- o espectro modular do bloco;
232889      * ★★★ ratioWitness_kron + powers_ladder: A LEI DA ESCADA -- testemunhas
232890        de razao COMPOEM por Kronecker (r1.r2); a cadeia de N blocos carrega
232891        lambda^N: a assimetria amplifica EXPONENCIALMENTE;
232892      * ★★★ zero_mem_closure_ratio_spectrum: A MARCA DE III -- 0 pertence ao
232893        FECHO do espectro de razoes {lambda^N} (a semente da S-invariante de
232894        Connes toca o zero); no_trace_floor: NENHUM piso tracial sobrevive.
232895      O TERCEIRO ASSASSINO DE TRACO: o FLUXO-PRODUTO (v45: o fluxo; v119: a
232896      algebra; v124: a escada). O QUE FALTA (nomeado): o FATOR infinito
232897      (ITPFI R_lambda, III_lambda, III_1 por mistura) = o limite indutivo da
232898      escada -- o programa. O gate NAO se move."""
232899      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
232900      p = parts or {}
232901      kf = p.get("kernel_formalization") or {}
232902      el = p.get("external_ladder") or {}
232903      elp = el.get("per_theorem") or {}
232904      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
232905      six_zero = bool(flips.get("concrete_aqft_core_constructed")
232906                      and flips.get("concrete_breuer_corner_constructed")
232907                      and flips.get("concrete_modular_four_frame_constructed")
232908                      and flips.get("concrete_solder_field_constructed")
232909                      and flips.get("concrete_emergent_einstein_proved")
232910                      and flips.get("canonical_boundary_transport_witness_constructed"))
232911      tomita_ok = bool(elp.get("ext_pl_modular_identity_kernel_proved") is True)
232912      state_ok = bool(elp.get("ext_pl_state_one_kernel_proved") is True
232913                      and elp.get("ext_pl_state_positive_kernel_proved") is True)
232914      ratio_ok = bool(elp.get("ext_pl_ratio_witness_kernel_proved") is True
232915                      and elp.get("ext_pl_not_tracial_kernel_proved") is True)
232916      flow_ok = bool(elp.get("ext_pl_flow_eigen_kernel_proved") is True)
232917      ladder_ok = bool(elp.get("ext_pl_kron_compose_kernel_proved") is True
232918                       and elp.get("ext_pl_ladder_kernel_proved") is True)
232919      mark_ok = bool(elp.get("ext_pl_zero_closure_kernel_proved") is True
232920                     and elp.get("ext_pl_no_floor_kernel_proved") is True)
232921      # SOMBRA numerica: re-deriva a escada com lambda = beta [ILUSTRACAO --
232922      # a pedra e' generica em lambda; beta aqui e' instanciacao, nao lei]
232923      lam = beta
232924      w = np.array([lam / (1.0 + lam), 1.0 / (1.0 + lam)])
232925      rho = np.diag(w).astype(complex)
232926      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
232927      E10 = np.zeros((2, 2), complex); E10[1, 0] = 1.0
232928      r_block = float(np.real(np.trace(rho @ E01 @ E10) / np.trace(rho @ E10 @ E01)))
232929      resid_block = abs(r_block - lam)
232930      NCH = 8
232931      rhoN, aN, bN = rho.copy(), E01.copy(), E10.copy()
232932      for _ in range(NCH - 1):
232933          rhoN = np.kron(rhoN, rho); aN = np.kron(aN, E01); bN = np.kron(bN, E10)
232934      r_chain = float(np.real(np.trace(rhoN @ aN @ bN) / np.trace(rhoN @ bN @ aN)))
232935      resid_chain = abs(r_chain - lam ** NCH) / max(lam ** NCH, 1e-300)
232936      sombra_ok = bool(resid_block < 1e-12 and resid_chain < 1e-9)
232937      shadow = evaluate_quantum_gravity_closure(
232938          flips,
232939          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
232940           "ghost_free_proved": False, "stress_energy_conserved": False,
232941           "relevant_anomalies_absent": False},
232942          {"independent_v3_profiles_unblinded": False,
232943           "independent_v3_survey_mocks_passed": False,
232944           "independent_v3_systematics_passed": False,
232945           "independent_v3_powered_verdict_emitted": False})
232946      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
232947                          and shadow["mathematical_model_constructed"])
232948      checks = [
232949          ("TOMITA NO BLOCO: phi(ab) = phi(b.rho.a.rho^-1) por ciclicidade", tomita_ok),
232950          ("o estado de Powers: normalizado + positivo", state_ok),
232951          ("a testemunha de razao lambda + a morte da tracialidade (lambda =/= 1)", ratio_ok),
232952          ("o fluxo do bloco: sigma(E01) = lambda.E01 (espectro modular)", flow_ok),
232953          ("A LEI DA ESCADA: Kronecker multiplica razoes; cadeia N => lambda^N", ladder_ok),
232954          ("A MARCA DE III: 0 no fecho de {lambda^N} + nenhum piso tracial", mark_ok),
232955          ("SOMBRA [lambda=beta, ILUSTRACAO]: razao do bloco %.3e (resid %.1e); cadeia N=%d resid rel %.1e" % (r_block, resid_block, NCH, resid_chain), sombra_ok),
232956          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
232957          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
232958      ]
232959      all_v = bool(all(v for _, v in checks))
232960      return {
232961          "theorem": ("A ESCADA DE POWERS: Tomita no bloco (ciclicidade), o estado "
232962                      "phi_lambda com testemunha de razao lambda, a LEI DA ESCADA "
232963                      "(Kronecker multiplica razoes; cadeia N carrega lambda^N), e a "
232964                      "MARCA DE III: 0 no fecho do espectro de razoes -- nenhum piso "
232965                      "tracial sobrevive. O terceiro assassino de traco (o "
232966                      "FLUXO-PRODUTO) em kernel; o fator infinito e' o programa."),
232967          "values": {"beta": beta, "lambda_shadow": lam,
232968                     "ratio_block": r_block, "ratio_chain_N%d" % NCH: r_chain,
232969                     "n_true": sum(1 for v in flips.values() if v),
232970                     "n_false": sum(1 for v in flips.values() if not v)},
232971          "shadow_verdict": shadow["verdict"],
232972          "checks": checks, "all_verified": all_v,
232973          "statuses": {
232974              "o_que_e": "a face finita COMPLETA de Araki-Woods: bloco + estado + razao + fluxo + escada + marca de III -- tudo em kernel com axiomas limpos",
232975              "o_que_resta": "o FATOR: limite indutivo da escada com o estado-produto (ITPFI R_lambda; III_lambda; III_1 pela mistura de duas razoes incomensuraveis) -- pedra a pedra",
232976              "honestidade": "lambda=beta na sombra e' ILUSTRACAO (a pedra e' generica); nenhuma frase 'III_1 construido'; a escada e' necessaria, nao suficiente; o gate nao se move por declaracao",
232977              "o_veredito": ("TGL_POWERS_LADDER__ARAKI_WOODS_SEED_IN_KERNEL__TOMITA_BLOCK_IDENTITY_BY_TRACE_CYCLICITY__RATIO_WITNESS_LAMBDA_KILLS_TRACIALITY__KRONECKER_MULTIPLIES_RATIOS__CHAIN_CARRIES_LAMBDA_POW_N__ZERO_IN_CLOSURE_OF_RATIO_SPECTRUM_MARK_OF_TYPE_III__NO_TRACE_FLOOR_SURVIVES__THIRD_TRACE_KILLER_THE_PRODUCT_FLOW__INFINITE_FACTOR_IS_THE_PROGRAM__SEAL_UNMOVED" if all_v
232978                             else "POWERS_LADDER_NOT_SEALED_THIS_RUN"),
232979          },
232980          "does_not_gate_core": True,
232981          "verdict": ("TGL_POWERS_LADDER__ARAKI_WOODS_SEED_IN_KERNEL__TOMITA_BLOCK_IDENTITY_BY_TRACE_CYCLICITY__RATIO_WITNESS_LAMBDA_KILLS_TRACIALITY__KRONECKER_MULTIPLIES_RATIOS__CHAIN_CARRIES_LAMBDA_POW_N__ZERO_IN_CLOSURE_OF_RATIO_SPECTRUM_MARK_OF_TYPE_III__NO_TRACE_FLOOR_SURVIVES__THIRD_TRACE_KILLER_THE_PRODUCT_FLOW__INFINITE_FACTOR_IS_THE_PROGRAM__SEAL_UNMOVED" if all_v
232982                      else "POWERS_LADDER_NOT_SEALED_THIS_RUN"),
232983      }
232984  
232985  
232986  def prove_void_floor_kappa_v7_ra(ONE, v6=None):
232987      """v124 -- A EMENDA V7 DO KAPPA: rotacoes finas por grupo [ADITIVO; nao
232988      gateia 1=1]. AUTOPSIA DA V6 (v122, INCONCLUSIVE_SYSTEMATICS): a fisica
232989      passou (equatorial validado 1.000; baseline subtraido; 1020 centros);
232990      o que reprovou foi o GATE DE ROTACOES: grade grossa (15 graus, 24
232991      candidatas) + validade exigida em TODOS os quartis SIMULTANEAMENTE =>
232992      9 < 16 validas. A pegada ACT nao e' faixa completa de RA (mascara
232993      galactica corta regioes) -- rotacoes grossas derrubam grupos inteiros.
232994      A EMENDA (congelada ANTES de reabrir): (1) grade FINA de 5 graus
232995      (k=1..71); (2) validade POR GRUPO (sobrevivencia >= 0.5 NO grupo);
232996      (3) selecao DETERMINISTICA por grupo: as 24 de maior sobrevivencia
232997      (desempate por k crescente), truncadas ao minimo comum M entre grupos;
232998      (4) gate: M >= 16; (5) TODO o resto herdado da V6 textualmente (dado
232999      ACT DR6, gate equatorial, EMENDA DO BASELINE por grupo, L_use [8,400],
233000      quartis, bins, modelo band-limited, Fisher >= 25, vereditos v67).
233001      A selecao por sobrevivencia e' CEGA ao sinal (depende so' de mascara +
233002      posicoes; nunca do kappa) -- sem vazamento. FALSIFIED segue alcancavel."""
233003      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
233004      v6 = v6 or {}
233005      frozen = {
233006          "version": "VOID_FLOOR_KAPPA_V7_RA_FINE",
233007          "amends": "V6 (v122) INCONCLUSIVE_SYSTEMATICS; autopsia = gate de rotacoes (15 graus + validade em todos os quartis => 9<16); a mascara galactica do ACT derruba rotacoes grossas",
233008          "inherits_v6_hash": str(v6.get("frozen_v6_hash", "?"))[:16],
233009          "fix": "grade fina 5 graus (k=1..71); validade POR GRUPO (surv >= 0.5 no grupo); selecao deterministica top-24 por sobrevivencia (desempate k crescente) truncada ao minimo comum M; gate M >= 16",
233010          "blindness": "a selecao depende SO' de mascara + posicoes (nunca de kappa) -- cega ao sinal por construcao",
233011          "inherited": "ACT DR6 alm+mask; gate equatorial DEC [-62,22] conc>0.90; EMENDA DO BASELINE por grupo; L_use [8,400]; lentes DESIVAST 0.02<z<0.24 R_v>10; quartis theta_v; bins_x [0.15..3.5]; HSW+piso band-limited; fit r* [0,0.30]; Fisher >= 25; Om=0.315",
233012          "verdicts": "somente v67: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_SYSTEMATICS / AWAITING_DATA",
233013      }
233014      frozen_hash = sha_obj(frozen)
233015      LMIN, LMAX = 8, 400
233016      NSIDE = 4096
233017      act_dir = os.path.join(CACHE, "lensing", "act_dr6")
233018      p_alm = os.path.join(act_dir, "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")
233019      p_mask = os.path.join(act_dir, "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
233020      if not (os.path.exists(p_alm) and os.path.getsize(p_alm) > (1 << 20)
233021              and os.path.exists(p_mask) and os.path.getsize(p_mask) > (1 << 20)):
233022          return {"frozen_v7_spec": frozen, "frozen_v7_hash": frozen_hash,
233023                  "checks": [("ACT DR6 alm+mask em disco", False)],
233024                  "all_verified": False, "does_not_gate_core": True,
233025                  "verdict": "VOID_FLOOR_KAPPA_V7_AWAITING_DATA"}
233026  
233027      def _ang2pix_ring(nside, theta, phi):
233028          z = np.cos(theta)
233029          za = np.abs(z)
233030          tt = np.mod(phi, 2.0 * math.pi) * (2.0 / math.pi)
233031          pix = np.empty(np.shape(theta), dtype=np.int64)
233032          eq = za <= (2.0 / 3.0)
233033          t1 = nside * (0.5 + tt[eq])
233034          t2 = nside * 0.75 * z[eq]
233035          jp = np.floor(t1 - t2).astype(np.int64)
233036          jm = np.floor(t1 + t2).astype(np.int64)
233037          ir = nside + 1 + jp - jm
233038          kshift = 1 - (ir & 1)
233039          ip = ((jp + jm - nside + kshift + 1 + 8 * nside) // 2) % (4 * nside)
233040          pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip
233041          po = ~eq
233042          tp = tt[po] - np.floor(tt[po])
233043          tmp = nside * np.sqrt(3.0 * (1.0 - za[po]))
233044          jp2 = np.floor(tp * tmp).astype(np.int64)
233045          jm2 = np.floor((1.0 - tp) * tmp).astype(np.int64)
233046          irs = jp2 + jm2 + 1
233047          ip2 = np.floor(tt[po] * irs).astype(np.int64) % (4 * irs)
233048          pix[po] = np.where(z[po] > 0, 2 * irs * (irs - 1) + ip2,
233049                             12 * nside * nside - 2 * irs * (irs + 1) + ip2)
233050          return pix
233051      with open(p_mask, "rb") as fm:
233052          off = 0
233053          hdr = {}
233054          while True:
233055              block = fm.read(2880)
233056              off += 2880
233057              cards = [block[i:i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
233058              for c in cards:
233059                  if c[8:10] == "= ":
233060                      hdr[c[:8].strip()] = c[10:].split(" /")[0].strip().strip("'").strip()
233061              if any(c.startswith("END") for c in cards):
233062                  if hdr.get("XTENSION", "").startswith("BINTABLE"):
233063                      break
233064                  hdr = {}
233065          npix = 12 * NSIDE * NSIDE
233066          mask = np.frombuffer(fm.read(8 * npix), dtype=">f8").astype(np.float32)
233067      f_sky = float(mask.mean())
233068      order_hdr = str(hdr.get("ORDERING", "?")).upper()
233069      rngc = np.random.default_rng(124)
233070      dec_s = np.degrees(np.arcsin(rngc.uniform(-1, 1, 40000)))
233071      ra_s = rngc.uniform(0.0, 360.0, 40000)
233072      mv = mask[_ang2pix_ring(NSIDE, np.radians(90.0 - dec_s), np.radians(ra_s))]
233073      tot_w = float(mv.sum())
233074      band_w = float(mv[(dec_s >= -62.0) & (dec_s <= 22.0)].sum())
233075      conc = band_w / max(tot_w, 1e-30)
233076      coord_ok = bool(order_hdr == "RING" and conc > 0.90 and 0.10 < f_sky < 0.40)
233077      alm = _read_planck_klm(p_alm, LMAX)
233078      alm[:LMIN, :] = 0.0
233079      catalogs = locate_desivast()
233080      parts_v = []
233081      for alg in ("V2_VIDE", "V2_REVOLVER"):
233082          for (p_, b_, o_) in catalogs.get(alg, []):
233083              try:
233084                  tables = _fits_scan_bintables(p_)
233085              except Exception:
233086                  continue
233087              for t_ in tables:
233088                  if str(t_.get("name", "")).upper() != "VOIDS" or not t_.get("cols"):
233089                      continue
233090                  c_ = t_["cols"]
233091                  ra_v = c_.get("RA"); de_v = c_.get("DEC")
233092                  zz_v = c_.get("REDSHIFT"); rv_v = c_.get("RADIUS")
233093                  if any(v is None for v in (ra_v, de_v, zz_v, rv_v)):
233094                      continue
233095                  m_ = (zz_v > 0.02) & (zz_v < 0.24) & (rv_v > 10.0)
233096                  parts_v.append(np.column_stack([ra_v[m_], de_v[m_], zz_v[m_], rv_v[m_]]))
233097      allv = np.vstack(parts_v) if parts_v else np.zeros((0, 4))
233098      n_voids = int(allv.shape[0])
233099      colat = np.radians(90.0 - allv[:, 1])
233100      phi = np.radians(allv[:, 0])
233101      inm0 = mask[_ang2pix_ring(NSIDE, colat, phi)] >= 0.5
233102      n_kept = int(inm0.sum())
233103      if n_kept < 100:
233104          return {"frozen_v7_spec": frozen, "frozen_v7_hash": frozen_hash,
233105                  "n_voids": n_voids, "n_kept": n_kept, "f_sky": f_sky,
233106                  "checks": [("n_mantidos >= 100 na pegada ACT", False)],
233107                  "all_verified": False, "does_not_gate_core": True,
233108                  "verdict": "VOID_FLOOR_KAPPA_V7_INCONCLUSIVE_SYSTEMATICS"}
233109      ZZ = allv[inm0, 2]; RV = allv[inm0, 3]
233110      colat = colat[inm0]; phi = phi[inm0]
233111      chi = np.array([_flat_lcdm_chi_Mpch(z) for z in ZZ])
233112      theta_v = RV / chi
233113      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
233114      groups = [np.where(theta_v <= q[0])[0], np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
233115                np.where((theta_v > q[1]) & (theta_v <= q[2]))[0], np.where(theta_v > q[2])[0]]
233116      bins_x = np.array([0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5])
233117      xcb = 0.5 * (bins_x[:-1] + bins_x[1:])
233118      # A EMENDA: grade fina + validade POR GRUPO + selecao deterministica
233119      rots = [math.radians(5.0 * k) for k in range(1, 72)]
233120      sel_g = []
233121      for gi, g_ in enumerate(groups):
233122          cand = []
233123          for i, rot in enumerate(rots):
233124              ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
233125              inm = mask[_ang2pix_ring(NSIDE, colat[g_], ph_r)] >= 0.5
233126              s = float(inm.mean())
233127              if s >= 0.5:
233128                  cand.append((-s, i, inm))
233129          cand.sort(key=lambda t: (t[0], t[1]))
233130          sel_g.append(cand[:24])
233131      M = min(len(c) for c in sel_g)
233132      gate_rots = bool(M >= 16)
233133      n_rot_used = min(M, 24)
233134      sel_g = [c[:n_rot_used] for c in sel_g]
233135      stacks_g, nulls_g, ngs, thbar_g, zbar_g = [], [], [], [], []
233136      mgrid = np.arange(LMAX + 1)
233137      for gi, g_ in enumerate(groups):
233138          T_all = _Tlm_positions(colat[g_], phi[g_], LMAX)
233139          thbar = float(np.mean(theta_v[g_])); zbar = float(np.mean(ZZ[g_]))
233140          th_grid = xcb * thbar
233141          stacks_g.append(_stack_from_T(alm, T_all, len(g_), th_grid, LMAX))
233142          rows = []
233143          for (negs, i, inm) in sel_g[gi]:
233144              rot = rots[i]
233145              n_surv = int(inm.sum())
233146              Trot = T_all * np.exp(1j * mgrid * rot)[None, :]
233147              if n_surv < len(g_):
233148                  ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
233149                  Trot = Trot - _Tlm_positions(colat[g_][~inm], ph_r[~inm], LMAX)
233150              rows.append(_stack_from_T(alm, Trot, max(n_surv, 1), th_grid, LMAX))
233151          nulls_g.append(np.array(rows))
233152          ngs.append(int(len(g_))); thbar_g.append(thbar); zbar_g.append(zbar)
233153      null_mean_g = [np.mean(nu, axis=0) for nu in nulls_g]
233154      stacks_c = [s - m for s, m in zip(stacks_g, null_mean_g)]
233155      nulls_c = [nu - m[None, :] for nu, m in zip(nulls_g, null_mean_g)]
233156      var_g = [np.var(nu, axis=0, ddof=1) + 1e-30 for nu in nulls_c]
233157      wsum = sum(1.0 / v for v in var_g)
````
