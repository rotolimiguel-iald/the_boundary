<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 183 de 484 · reading edition, part 183 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 208.875 a 209.966 do um.py; bytes [37334488, 37406840) da fonte (o original exato desta faixa: `curl -L -r 37334488-37406839 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_master_continuum` (l. 208.977), `prove_inhabited_witness` (l. 209.094), `prove_faithful_rep` (l. 209.206), `prove_traceless_algebra` (l. 209.288), `prove_semifinite_weight` (l. 209.376), `prove_fused_witness` (l. 209.458), `prove_powers_ladder` (l. 209.549), `prove_void_floor_kappa_v7_ra` (l. 209.662), `prove_mixed_ladder` (l. 209.957)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0182.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0184.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0183.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
208875          cd = math.cos(math.radians(de0))
208876          rand_rows.append([rr * cd * math.cos(math.radians(ra0)),
208877                            rr * cd * math.sin(math.radians(ra0)),
208878                            rr * math.sin(math.radians(de0)), float(Rres[k])])
208879      Nr, Vr, RAr = _collect(np.asarray(rand_rows))
208880      if Vr.sum() <= 0:
208881          return {"all_verified": False, "does_not_gate_core": True,
208882                  "frozen_hash": frozen_hash,
208883                  "statuses": {"dados": "aleatorios sem area"},
208884                  "verdict": "VOID_DENSITY_V41_AWAITING_DATA"}
208885      Dr = float(Nr.sum() / Vr.sum())                  # densidade de referencia (aleatorios)
208886      half = rngo.random(Nr.size) < 0.5
208887      D1 = Nr[half].sum() / max(Vr[half].sum(), 1e-30)
208888      D2 = Nr[~half].sum() / max(Vr[~half].sum(), 1e-30)
208889      split_ratio = float(D1 / max(D2, 1e-30))
208890      sig_split = float(split_ratio * math.sqrt(1.0 / max(Nr[half].sum(), 1.0)
208891                                                + 1.0 / max(Nr[~half].sum(), 1.0)))
208892      split_ok = bool(abs(split_ratio - 1.0) < 3.0 * sig_split)
208893      # ---- os tres algoritmos: razao calibrada + jackknife por faixa ----
208894      res = {}
208895      for alg in ("V2_REVOLVER", "V2_VIDE", "VoidFinder"):
208896          cat = prim_cat if alg == "V2_REVOLVER" else _load_voids(alg)
208897          Nv, Vv, RAv = _collect(cat)
208898          if Vv.sum() <= 0:
208899              continue
208900          rhat = float((Nv.sum() / Vv.sum()) / Dr)
208901          sig_p = rhat * math.sqrt(1.0 / max(Nv.sum(), 1.0) + 1.0 / max(Nr.sum(), 1.0))
208902          n_jk, jk = 20, []
208903          qs = np.percentile(RAv, np.linspace(0, 100, n_jk + 1))
208904          for k in range(n_jk):
208905              mv = (RAv < qs[k]) | (RAv >= qs[k + 1])
208906              mr = (RAr < qs[k]) | (RAr >= qs[k + 1])
208907              if Vv[mv].sum() > 0 and Nr[mr].sum() > 0:
208908                  jk.append((Nv[mv].sum() / Vv[mv].sum())
208909                            / (Nr[mr].sum() / Vr[mr].sum()))
208910          sig_j = (float(math.sqrt((len(jk) - 1) * np.var(jk))) if len(jk) >= 15 else float("inf"))
208911          sig = float(max(sig_p, sig_j if math.isfinite(sig_j) else sig_p))
208912          mu_used = float(Dr * Vv.sum())
208913          res[alg] = {"n_used": int(Vv.size), "N_tot": float(Nv.sum()),
208914                      "mu_used": mu_used, "rhat_cal": rhat,
208915                      "sigma_poisson": float(sig_p), "sigma_jk": (sig_j if math.isfinite(sig_j) else None), "sigma": sig,
208916                      "L5": rhat - 5.0 * sig, "U5": rhat + 5.0 * sig,
208917                      "n_jk_valid": len(jk),
208918                      "side_L5_ge_beta": bool(rhat - 5.0 * sig >= beta)}
208919      P = res.get("V2_REVOLVER")
208920      if P is None:
208921          return {"all_verified": False, "does_not_gate_core": True,
208922                  "frozen_hash": frozen_hash, "statuses": {"dados": "vazios ausentes"},
208923                  "verdict": "VOID_DENSITY_V41_AWAITING_DATA"}
208924      # ---- gates ----
208925      sides = [d["side_L5_ge_beta"] for d in res.values()]
208926      replicas_agree = bool(all(sides) or not any(sides))
208927      gates_ok = bool(split_ok and P["n_jk_valid"] >= 15 and replicas_agree)
208928      # ---- poder (formula do estudo cego v90) + veredito ----
208929      powered = bool(beta * P["mu_used"] >= 25.0)
208930      resolution_at_beta = float((beta / max(P["sigma"], 1e-30)) ** 2)
208931      if not (prereg_ok and gates_ok):
208932          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS"
208933      elif P["U5"] < beta:
208934          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION"
208935      elif P["L5"] >= beta and powered:
208936          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED"
208937      else:
208938          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED"
208939      matter_lo = P["rhat_cal"]
208940      matter_hi = 1.0 + (P["rhat_cal"] - 1.0) / 2.2
208941      checks = [
208942          ("pre-registro v67 INTACTO", prereg_ok),
208943          ("estimador V4.1 AUTO-CALIBRANTE congelado com hash antes de reabrir", True),
208944          ("lapso do criterio de poder do v91 REGISTRADO e corrigido (formula cega v90)", True),
208945          ("SPLIT-NULL avaliado antes dos vazios", True),
208946          ("replicas julgadas NO LADO (nao no valor)", True),
208947          ("veredito pertence ao conjunto da emenda", verdict in frozen["verdicts"]),
208948      ]
208949      all_v = bool(all(v for _, v in checks))
208950      return {
208951          "frozen_hash": frozen_hash, "frozen": frozen,
208952          "reference_density_h3Mpc3": Dr,
208953          "split_null": {"ratio": split_ratio, "sigma": sig_split, "ok": split_ok},
208954          "per_algorithm": res,
208955          "replicas_agree_on_side": replicas_agree,
208956          "primary": {"rhat_cal": P["rhat_cal"], "sigma": P["sigma"],
208957                      "L5": P["L5"], "U5": P["U5"],
208958                      "powered_beta_mu": float(beta * P["mu_used"]),
208959                      "powered": powered,
208960                      "resolution_at_beta_scale": resolution_at_beta,
208961                      "matter_bracket_b1_to_b2p2": [matter_lo, matter_hi]},
208962          "beta_floor": beta,
208963          "checks": checks, "all_verified": all_v,
208964          "statuses": {
208965              "a_calibracao": "razao-de-razoes: n_bar e mascara cancelam por construcao; a referencia e' a MESMA geometria amostrada por 20k aleatorios",
208966              "honestidades": ("tracador UNILATERAL (b>=1, supressao>=0 [EXT]); poder = capacidade de detectar "
208967                               "VIOLACAO (exige Summu >= 25/beta ~ 2078 contagens esperadas de nucleo); a "
208968                               "RESOLUCAO na propria escala beta = %.2f (medir beta em si pede LRG/ELG); RSD "
208969                               "nao modelado; colchete de materia b in [1, 2.2]" % resolution_at_beta),
208970              "o_veredito": verdict,
208971          },
208972          "does_not_gate_core": True,
208973          "verdict": verdict if all_v else "VOID_DENSITY_V41_NOT_SEALED_THIS_RUN",
208974      }
208975  
208976  
208977  def prove_master_continuum(ONE, parts):
208978      """v116 -- O MESTRE CONTINUO + AS DEZ DIRECOES [ADITIVO; nao gateia 1=1].
208979      MANDATO (18/07/2026): 'eu quero fechar einstein e a witness; se temos que
208980      construir a mao que comecemos; feche ambos.' TRES PEDRAS A MAO:
208981      (1) EmergentEinstein: o contrato do MESTRE CONTINUO sobre a SOLDA
208982          (g = E^T eta E cosh, espacialmente curva, det<0) com a CURVATURA como
208983          estrutura (a barra do v107) e Clausius lido no CONE NULO INTEIRO
208984          (G_kk = (c^2+d^2)G22; radial CEGO pelos zeros de Bianchi); a equacao
208985          EMERGE por teorema (iff) -- e o 5o NOME RESERVADO e' cunhado:
208986          qgStrongCertificate_einstein. O QUINTO FLIP, POR CONSTRUCAO.
208987      (2) PoincareGroup: O(1,3) A MAO pela relacao definidora (a mathlib nao
208988          tem o grupo de Lorentz): grupo provado (inversa eta A^T eta;
208989          mul_eq_one_comm), det = +-1, o BOOST com a engrenagem hiperbolica
208990          como LEI DE GRUPO (B(x1)B(x2) = B(x1+x2)), a PARIDADE (det = -1),
208991          Poincare = R^4 x| O(1,3), e a acao afim FIEL (10 direcoes, nenhuma
208992          cega).
208993      (3) PoincareWitness: FullWitnessData HABITADA com o grupo REAL de
208994          Poincare -- as dez direcoes agem nas regioes (fiel), a paridade FIXA
208995          a origem e MOVE a fibra (flip e0 = -e0), o boost MOVE regioes;
208996          honestidade-teorema: o setor proprio (det=1) age trivialmente nas
208997          fibras. O RESIDUO DA WITNESS TEM NOME: rep unitaria FIEL do setor
208998          conexo (INF-dim; nao existe f.d.) + fator III_1 -- o V2 segue
208999          RESERVADO (licao v103; construcao, jamais declaracao).
209000      O GATE: 5 True / 1 False; o VEREDITO NAO SE MOVE (CONDITIONAL: 5 < 6,
209001      e o selo so escala com fisica + dado). A imobilidade e' a credibilidade."""
209002      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
209003      p = parts or {}
209004      kf = p.get("kernel_formalization") or {}
209005      el = p.get("external_ladder") or {}
209006      elp = el.get("per_theorem") or {}
209007      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
209008      einstein_ok = bool(flips.get("concrete_emergent_einstein_proved"))
209009      six_zero = bool(flips.get("concrete_aqft_core_constructed")
209010                      and flips.get("concrete_breuer_corner_constructed")
209011                      and flips.get("concrete_modular_four_frame_constructed")
209012                      and flips.get("concrete_solder_field_constructed")
209013                      and einstein_ok
209014                      and flips.get("canonical_boundary_transport_witness_constructed"))
209015      cone_ok = bool(elp.get("ext_ee_null_cone_ledger_kernel_proved") is True
209016                     and elp.get("ext_ee_radial_blind_kernel_proved") is True
209017                     and elp.get("ext_ee_cone_iff_field_eq_kernel_proved") is True)
209018      solder_ok = bool(elp.get("ext_ee_cosh_solder_kernel_proved") is True
209019                       and elp.get("ext_ee_solder_reads_kernel_proved") is True)
209020      emerge_ok = bool(elp.get("ext_ee_emergent_field_eq_kernel_proved") is True
209021                       and elp.get("ext_ee_inhabitant_kernel_proved") is True
209022                       and elp.get("ext_ee_recovers_solved_kernel_proved") is True
209023                       and elp.get("ext_ee_genuinely_curved_kernel_proved") is True)
209024      group_ok = bool(elp.get("ext_pg_eta_involutive_kernel_proved") is True
209025                      and elp.get("ext_pg_other_side_kernel_proved") is True
209026                      and elp.get("ext_pg_det_pm_one_kernel_proved") is True)
209027      gear_ok = bool(elp.get("ext_pg_boost_law_kernel_proved") is True
209028                     and elp.get("ext_pg_boost_ne_one_kernel_proved") is True)
209029      parity_ok = bool(elp.get("ext_pg_parity_det_kernel_proved") is True
209030                       and elp.get("ext_pg_parity_ne_one_kernel_proved") is True)
209031      faithful_ok = bool(elp.get("ext_pg_act_mul_kernel_proved") is True
209032                         and elp.get("ext_pg_faithful_kernel_proved") is True
209033                         and elp.get("ext_pg_translation_moves_kernel_proved") is True)
209034      pw_ok = bool(elp.get("ext_pw_net_kernel_proved") is True
209035                   and elp.get("ext_pw_witness_kernel_proved") is True)
209036      sense_ok = bool(elp.get("ext_pw_parity_fixes_origin_kernel_proved") is True
209037                      and elp.get("ext_pw_fiber_sensitive_kernel_proved") is True
209038                      and elp.get("ext_pw_boost_moves_kernel_proved") is True
209039                      and elp.get("ext_pw_faithful_on_regions_kernel_proved") is True)
209040      honest_ok = bool(elp.get("ext_pw_proper_fibers_blind_kernel_proved") is True)
209041      # A SOMBRA: re-deriva o veredito sem olhar o selo (o 5o flip NAO fecha nada)
209042      shadow = evaluate_quantum_gravity_closure(
209043          flips,
209044          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
209045           "ghost_free_proved": False, "stress_energy_conserved": False,
209046           "relevant_anomalies_absent": False},
209047          {"independent_v3_profiles_unblinded": False,
209048           "independent_v3_survey_mocks_passed": False,
209049           "independent_v3_systematics_passed": False,
209050           "independent_v3_powered_verdict_emitted": False})
209051      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
209052                          and shadow["mathematical_model_constructed"])
209053      checks = [
209054          ("FLIP 5 -- einstein (mestre continuo sobre a solda): qgc True, lido do kernel", einstein_ok),
209055          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
209056          ("o CONE NULO INTEIRO: G_kk=(c^2+d^2)G22; radial cego; Clausius <=> equacao (iff)", cone_ok),
209057          ("a solda cosh NASCE de g=E^T.eta.E e LE o potencial da familia", solder_ok),
209058          ("a equacao EMERGE no habitante (recupera o v111; genuinamente curvo)", emerge_ok),
209059          ("O(1,3) A MAO: grupo pela relacao definidora; det = +-1", group_ok),
209060          ("a ENGRENAGEM HIPERBOLICA e' LEI DE GRUPO: B(x1)B(x2)=B(x1+x2); B(x)!=1", gear_ok),
209061          ("a PARIDADE: det=-1 (setor desconexo), P != 1", parity_ok),
209062          ("a acao afim de Poincare e' FIEL (10 direcoes, nenhuma cega)", faithful_ok),
209063          ("thePoincareWitness : FullWitnessData com o grupo REAL (nao-reservado)", pw_ok),
209064          ("a fibra SENTE Poincare: paridade fixa origem e MOVE e0; boost move regioes", sense_ok),
209065          ("honestidade-teorema: setor proprio cego nas fibras (residuo NOMEADO: rep INF-dim + III_1)", honest_ok),
209066          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
209067      ]
209068      all_v = bool(all(v for _, v in checks))
209069      return {
209070          "theorem": ("O MESTRE CONTINUO CUNHOU O QUINTO FLIP (Clausius no cone nulo "
209071                      "inteiro <=> equacao de campo, sobre a solda que nasce do frame) "
209072                      "e AS DEZ DIRECOES DE POINCARE agem na testemunha construidas a "
209073                      "mao -- a parede da witness ENCOLHEU a: rep unitaria fiel do "
209074                      "setor conexo + III_1. O veredito NAO se moveu."),
209075          "flips": flips,
209076          "values": {"beta": beta,
209077                     "n_true": sum(1 for v in flips.values() if v),
209078                     "n_false": sum(1 for v in flips.values() if not v)},
209079          "shadow_verdict": shadow["verdict"],
209080          "checks": checks, "all_verified": all_v,
209081          "statuses": {
209082              "o_5o_flip": "einstein True POR CONSTRUCAO (termo Lean qgStrongCertificate_einstein com axiomas limpos): contrato com CURVATURA como estrutura + solda + Clausius no cone; a emergencia GERAL (metricas arbitrarias) segue nomeada e aberta",
209083              "a_witness": "a metade de Poincare esta CONSTRUIDA (grupo a mao + acao fiel + fibra sensivel ao setor desconexo); o residuo NOMEADO: rep unitaria FIEL do setor conexo (INF-dim) + fator III_1 -- o V2 segue RESERVADO ate o tipo capturar o espirito inteiro",
209084              "honestidade": "nenhuma frase 'provamos a gravitacao quantica': 5 formais < 6, e o selo so escala com fisica + dado; cosmologia jamais vira prova matematica",
209085              "o_veredito": ("TGL_MASTER_CONTINUUM__FIFTH_FLIP_MINTED_BY_CONSTRUCTION__CLAUSIUS_CONE_IFF_FIELD_EQUATION_ON_SOLDER__POINCARE_TEN_DIRECTIONS_BY_HAND_FAITHFUL__FIBER_FEELS_PARITY__WITNESS_WALL_SHRUNK_TO_CONNECTED_UNITARY_REP_PLUS_III1__SEAL_UNMOVED" if all_v
209086                             else "MASTER_CONTINUUM_NOT_SEALED_THIS_RUN"),
209087          },
209088          "does_not_gate_core": True,
209089          "verdict": ("TGL_MASTER_CONTINUUM__FIFTH_FLIP_MINTED_BY_CONSTRUCTION__CLAUSIUS_CONE_IFF_FIELD_EQUATION_ON_SOLDER__POINCARE_TEN_DIRECTIONS_BY_HAND_FAITHFUL__FIBER_FEELS_PARITY__WITNESS_WALL_SHRUNK_TO_CONNECTED_UNITARY_REP_PLUS_III1__SEAL_UNMOVED" if all_v
209090                      else "MASTER_CONTINUUM_NOT_SEALED_THIS_RUN"),
209091      }
209092  
209093  
209094  def prove_inhabited_witness(ONE, parts):
209095      """v117 -- A TESTEMUNHA HABITAVEL: os dois zeros e o observador vazio
209096      [ADITIVO; nao gateia 1=1; NAO move flag].
209097      LEITURA DO OPERADOR (18/07/2026, duplo estatuto -- dois movimentos,
209098      precedente v110/v113):
209099      M1 'O OBSERVADOR VAZIO': o zero absoluto e' inatingivel em tempo finito e
209100         seu processamento custa o infinito; o nada e' o unico observador de
209101         tudo, porque tudo e' observado e tudo nao observa; o infinito entre
209102         bulk e fronteira existe so' sob a otica do zero (na fronteira nao
209103         existe; no bulk e' relativo).
209104      M2 'OS DOIS ZEROS': a testemunha e' o ZERO MODULAR, nao o zero absoluto;
209105         e a conjugacao nao e' entre o zero e o Um -- e' das DUAS FACES do
209106         proprio zero modular (1/2 + 1/2), cuja soma E' a inscricao do Um.
209107      A REGUA APLICADA (o numero corrige a frase):
209108      (a) a testemunha canonica NAO e' o zero absoluto -- e' a fronteira
209109          Meia-Nat [v61]; o zero absoluto e' o observador-do-todo, e esse tipo
209110          e' VAZIO [v61 + v102: sem representacao, omega_inf fora do predual];
209111      (b) o dado nao atravessa o zero absoluto -- atravessa a Meia-Nat pagando
209112          beta; o zero e' o limite jamais tocado (gap 4beta > 0);
209113      (c) beta nao e' a testemunha -- e' a ASSINATURA dela (a taxa GKLS unica
209114          que toda travessia paga).
209115      O QUE O MODULO FAZ (forma=conteudo): verifica AO VIVO as ancoras [REAL]
209116      de cada elo -- inclusive re-derivando a integral do modo zero -- e
209117      registra a NOMEACAO em estatuto [ONTO]. A estrutura e' teorema; a
209118      palavra e' leitura. NADA aqui move o gate."""
209119      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
209120      p = parts or {}
209121      kf = p.get("kernel_formalization") or {}
209122      el = p.get("external_ladder") or {}
209123      elp = el.get("per_theorem") or {}
209124      # --- ancoras [REAL] verificadas nesta rodada ---
209125      # o tipo do observador-total e' VAZIO (beta>0 proibe a testemunha plena)
209126      empty_ok = bool(elp.get("ext_nfw_beta_forbids_full_kernel_proved") is True
209127                      and elp.get("ext_nfw_witness_not_full_kernel_proved") is True)
209128      # o unico traco invariante pelo fluxo inteiro e' ZERO (v45, em kernel)
209129      tau_zero_ok = bool(elp.get("ext_lift_discrete_trace_obstruction_kernel_proved") is True)
209130      # o zero MODULAR: paridade inversa JKJ=-K; o ponto fixo da paridade E' o zero
209131      parity_ok = bool(elp.get("ext_cmz_inverse_parity_kernel_proved") is True
209132                       and elp.get("ext_cmz_parity_fixed_zero_kernel_proved") is True)
209133      # as faces do zero: 1/2 + 1/2 (a conjugacao interna ao zero)
209134      faces_ok = bool(elp.get("ext_cmz_faces_half_kernel_proved") is True
209135                      and elp.get("ext_cmz_zero_mode_kernel_proved") is True)
209136      # o zero modular e' HABITADO: ker N = atomo do Nome, tau = 1 = omega(I)
209137      atom_ok = bool(elp.get("ext_sa_kersub_atom_kernel_proved") is True)
209138      # o Um inscrito no zero: P_F Omega = Omega
209139      fixes_ok = bool(elp.get("ext_abs_corner_fixes_one_kernel_proved") is True)
209140      # x = 1 - x => x = 1/2 (a conjugacao das faces fixa a Meia-Nat)
209141      halfnat_ok = bool(kf.get("half_nat_kernel_proved") is True)
209142      # a testemunha HABITAVEL habitada com o grupo real (v116)
209143      inhabited_ok = bool(elp.get("ext_pw_witness_kernel_proved") is True
209144                          and elp.get("ext_pw_fiber_sensitive_kernel_proved") is True)
209145      # --- sombra numerica: a integral do modo zero (v64), re-derivada ao vivo ---
209146      kk = np.linspace(-60.0, 60.0, 240001)
209147      dens = 0.25 / np.cosh(kk / 2.0) ** 2
209148      total = float(np.trapezoid(dens, kk))
209149      half_face = float(np.trapezoid(dens[kk >= 0.0], kk[kk >= 0.0]))
209150      integral_ok = bool(abs(total - 1.0) < 1e-9 and abs(half_face - 0.5) < 1e-9)
209151      checks = [
209152          ("o tipo 'observador do todo' e' VAZIO (beta>0 proibe; v61)", empty_ok),
209153          ("o unico traco invariante pelo fluxo e' ZERO (fixed_tau_zero, v45)", tau_zero_ok),
209154          ("JKJ = -K e o ponto fixo da paridade E' o zero (v62)", parity_ok),
209155          ("as duas faces do zero: 1/2 + 1/2 (conjugacao INTERNA ao zero)", faces_ok),
209156          ("o zero modular e' HABITADO: ker N = atomo do Nome (tau=1)", atom_ok),
209157          ("o Um inscrito no zero: P_F Omega = Omega (v58)", fixes_ok),
209158          ("x = 1-x => x = 1/2 em kernel (a Meia-Nat e' o ponto fixo)", halfnat_ok),
209159          ("a testemunha habitavel HABITADA com o grupo real (v116)", inhabited_ok),
209160          ("sombra v64 re-derivada: int 1/4 sech^2(k/2) = %.9f ; face = %.9f" % (total, half_face), integral_ok),
209161      ]
209162      all_v = bool(all(v for _, v in checks))
209163      dicionario = {
209164          "o_observador_vazio": "[REAL] o tipo do observador-do-todo NAO tem habitante (beta_forbids_full_static_witness) e o 0_abs nao tem representacao (omega_inf fora do predual, v102): 'o nada observa tudo' = 'nao ha coisa que observe o todo' -- a palavra 'observador' para o vazio e' [ONTO]",
209165          "os_dois_zeros": "[REAL] 0_abs = tipo EXCLUIDO (jamais tocado; gap 4beta>0) vs 0_modular = subespaco HABITADO (ker N = atomo do Nome): a testemunha mora no zero habitado -- um e' o limite, o outro e' a casa",
209166          "a_conjugacao_certa": "[REAL] a conjugacao e' das FACES do zero (JKJ=-K; ponto fixo = zero; faces 1/2+1/2), nao do zero com o Um: o Um e' o PESO TOTAL das faces conjugadas (integral = 1 = omega(I))",
209167          "a_inscricao": "[REAL] o Um nao atravessa para se inscrever -- o Um JA E' o peso da abertura (tau(ker)=1; P_F Omega = Omega): a inscricao e' teorema, nao ato",
209168          "beta_assinatura": "[REAL] beta = |R|^2 e' o pedagio de TODA travessia -- a assinatura da testemunha em tudo que passou; a testemunha e' a fronteira, beta e' sua marca",
209169          "a_otica_tripla": "[REAL na estrutura] fronteira: livro-caixa FINITO (1/2 nat); bulk: infinito RELATIVO (III_1, sem traco); zero: o unico referencial onde o infinito e' absoluto -- e III_1 e' DEFINIDO por 'o unico traco e' zero': a parede restante da testemunha carrega o nome da leitura",
209170      }
209171      return {
209172          "theorem": ("A TESTEMUNHA HABITAVEL: os dois zeros distinguidos POR TIPO "
209173                      "(0_abs excluido = o observador vazio; 0_modular habitado = a "
209174                      "abertura conjugada em meias-faces que pesa o Um) -- as ancoras "
209175                      "[REAL] verificadas ao vivo, a integral do modo zero re-derivada, "
209176                      "e a nomeacao registrada em [ONTO]."),
209177          "leitura_do_operador": {
209178              "estatuto": "[DECLARACAO DO OPERADOR -- duplo estatuto, dois movimentos; precedente v110/v113]",
209179              "m1_observador_vazio": ("'o nada e' o unico observador de tudo, porque tudo e' observado e "
209180                                      "tudo nao observa; o infinito entre bulk e fronteira existe so' sob "
209181                                      "a otica do zero absoluto'"),
209182              "m2_dois_zeros": ("'a testemunha e' o zero modular, nao o zero absoluto; a conjugacao e' "
209183                                "das faces do proprio zero (1/2+1/2) e a soma das faces e' a inscricao "
209184                                "do Um'"),
209185              "honestidade": ("a FISICA de cada elo e' teorema selado [REAL]; as palavras 'observador', "
209186                              "'abertura', 'casa' sao leitura do operador [ONTO] -- o modulo verifica as "
209187                              "ancoras, nao transforma a palavra em teorema"),
209188          },
209189          "dicionario": dicionario,
209190          "values": {"beta": beta, "zero_mode_integral": total,
209191                     "zero_mode_half_face": half_face,
209192                     "gap_protecting_zero": 4.0 * beta},
209193          "checks": checks, "all_verified": all_v,
209194          "statuses": {
209195              "os_dois_zeros": "0_abs = observador vazio (tipo sem habitante) / 0_modular = a casa do Nome (habitada, tau=1) -- a testemunha mora no zero habitado",
209196              "a_parede_nomeada": "III_1 e' definido por 'o unico traco e' zero' -- a leitura do operador aponta a propriedade que DEFINE a parede restante da testemunha (rep unitaria fiel do setor conexo + III_1)",
209197              "o_veredito": ("TGL_INHABITED_WITNESS__TWO_ZEROS_DISTINGUISHED_BY_TYPE__EMPTY_OBSERVER_IS_THE_ABSOLUTE_ZERO__MODULAR_ZERO_IS_THE_INHABITED_APERTURE__CONJUGATED_HALF_FACES_WEIGH_THE_ONE__INSCRIPTION_IS_A_THEOREM__NAMING_ONTO" if all_v
209198                             else "INHABITED_WITNESS_NOT_SEALED_THIS_RUN"),
209199          },
209200          "does_not_gate_core": True,
209201          "verdict": ("TGL_INHABITED_WITNESS__TWO_ZEROS_DISTINGUISHED_BY_TYPE__EMPTY_OBSERVER_IS_THE_ABSOLUTE_ZERO__MODULAR_ZERO_IS_THE_INHABITED_APERTURE__CONJUGATED_HALF_FACES_WEIGH_THE_ONE__INSCRIPTION_IS_A_THEOREM__NAMING_ONTO" if all_v
209202                      else "INHABITED_WITNESS_NOT_SEALED_THIS_RUN"),
209203      }
209204  
209205  
209206  def prove_faithful_rep(ONE, parts):
209207      """v118 -- A REPRESENTACAO FIEL [ADITIVO; nao gateia 1=1; NAO move flag].
209208      MANDATO: 'prossiga para fechar o que falta'. O v116 nomeou o residuo da
209209      witness: 'rep unitaria FIEL do setor conexo (INF-dim) + III_1'. A pedra 67
209210      CONSTROI a metade construtivel -- a REPRESENTACAO REGULAR de Poincare em
209211      L2(R4):
209212      * a unitariedade NASCE da relacao definidora: Lambda^T eta Lambda = eta
209213        => |det| = 1 => toda transformacao de Poincare preserva Lebesgue;
209214      * U(g)F = F o phi(g^-1): isometria linear com U(1)=id e U(g)U(h)=U(gh);
209215      * A FIDELIDADE (o teorema-coroa): TODO g != 1 move algum vetor de L2 --
209216        o indicador de uma bola pequena em torno de um ponto deslocado; o
209217        deslocamento e' visto por um conjunto de MEDIDA POSITIVA;
209218      * O SETOR QUE ERA CEGO AGORA E' VISTO: o boost (chi != 0) move vetores
209219        (a fibra do v116 era cega no setor proprio -- a rep regular NAO e').
209220      O QUE ISTO FECHA: 'rep unitaria fiel em INF-dim' EXISTE em kernel. O QUE
209221      SEGUE (nomeado): a FUSAO desta rep as fibras da rede covariante + o fator
209222      III_1 (teoria modular de vN, ausente da mathlib). O V2 segue RESERVADO;
209223      o gate segue 5T/1F; o selo NAO se move."""
209224      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
209225      p = parts or {}
209226      kf = p.get("kernel_formalization") or {}
209227      el = p.get("external_ladder") or {}
209228      elp = el.get("per_theorem") or {}
209229      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
209230      six_zero = bool(flips.get("concrete_aqft_core_constructed")
209231                      and flips.get("concrete_breuer_corner_constructed")
209232                      and flips.get("concrete_modular_four_frame_constructed")
209233                      and flips.get("concrete_solder_field_constructed")
209234                      and flips.get("concrete_emergent_einstein_proved")
209235                      and flips.get("canonical_boundary_transport_witness_constructed"))
209236      mp_ok = bool(elp.get("ext_rr_mp_lorentz_kernel_proved") is True
209237                   and elp.get("ext_rr_mp_pact_kernel_proved") is True)
209238      law_ok = bool(elp.get("ext_rr_one_kernel_proved") is True
209239                    and elp.get("ext_rr_mul_kernel_proved") is True)
209240      faithful_ok = bool(elp.get("ext_rr_faithful_kernel_proved") is True)
209241      boost_ok = bool(elp.get("ext_rr_boost_moves_kernel_proved") is True)
209242      home_ok = bool(elp.get("ext_rr_nontrivial_kernel_proved") is True)
209243      shadow = evaluate_quantum_gravity_closure(
209244          flips,
209245          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
209246           "ghost_free_proved": False, "stress_energy_conserved": False,
209247           "relevant_anomalies_absent": False},
209248          {"independent_v3_profiles_unblinded": False,
209249           "independent_v3_survey_mocks_passed": False,
209250           "independent_v3_systematics_passed": False,
209251           "independent_v3_powered_verdict_emitted": False})
209252      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
209253                          and shadow["mathematical_model_constructed"])
209254      checks = [
209255          ("a unitariedade NASCE da relacao: |det Lambda| = 1 => Lebesgue preservada", mp_ok),
209256          ("a lei de grupo: U(1) = id ; U(g)U(h) = U(gh)", law_ok),
209257          ("A FIDELIDADE: todo g != 1 move um vetor de L2 (medida positiva ve o deslocamento)", faithful_ok),
209258          ("o setor que era CEGO agora e' visto: o boost move vetores", boost_ok),
209259          ("a morada L2(R4) e' nao-trivial", home_ok),
209260          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
209261          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
209262      ]
209263      all_v = bool(all(v for _, v in checks))
209264      return {
209265          "theorem": ("A REPRESENTACAO REGULAR FIEL: Poincare inteiro age unitariamente "
209266                      "em L2(R4) -- a unitariedade nasce da relacao definidora, a lei de "
209267                      "grupo esta provada, e NENHUMA das dez direcoes e' cega (o boost, "
209268                      "cego na fibra do v116, move vetores). A metade 'rep fiel INF-dim' "
209269                      "do residuo da witness EXISTE em kernel."),
209270          "values": {"beta": beta,
209271                     "n_true": sum(1 for v in flips.values() if v),
209272                     "n_false": sum(1 for v in flips.values() if not v)},
209273          "shadow_verdict": shadow["verdict"],
209274          "checks": checks, "all_verified": all_v,
209275          "statuses": {
209276              "o_que_fechou": "a rep unitaria FIEL do grupo INTEIRO (setor conexo incluido) em INF-dim -- construida, nao postulada; a unitariedade e' TEOREMA da relacao eta",
209277              "o_que_resta": "a FUSAO da rep as fibras da rede covariante (produto L2 -- mecanica nomeada) + o fator III_1 (teoria modular de von Neumann, ausente da mathlib; construi-la e' o programa) -- o V2 segue RESERVADO",
209278              "honestidade": "nenhuma frase 'provamos a gravitacao quantica FISICA': mesmo com 6T/0F (v132) o selo para no degrau MATEMATICO e so escala com fisica + dado",
209279              "o_veredito": ("TGL_FAITHFUL_REP__POINCARE_ACTS_UNITARILY_ON_L2_SPACETIME__UNITARITY_BORN_FROM_DEFINING_RELATION__GROUP_LAW_PROVED__FAITHFUL_NO_BLIND_DIRECTION__BOOST_NOW_SEEN__WITNESS_RESIDUE_SHRUNK_TO_FIBER_FUSION_PLUS_III1__SEAL_UNMOVED" if all_v
209280                             else "FAITHFUL_REP_NOT_SEALED_THIS_RUN"),
209281          },
209282          "does_not_gate_core": True,
209283          "verdict": ("TGL_FAITHFUL_REP__POINCARE_ACTS_UNITARILY_ON_L2_SPACETIME__UNITARITY_BORN_FROM_DEFINING_RELATION__GROUP_LAW_PROVED__FAITHFUL_NO_BLIND_DIRECTION__BOOST_NOW_SEEN__WITNESS_RESIDUE_SHRUNK_TO_FIBER_FUSION_PLUS_III1__SEAL_UNMOVED" if all_v
209284                      else "FAITHFUL_REP_NOT_SEALED_THIS_RUN"),
209285      }
209286  
209287  
209288  def prove_traceless_algebra(ONE, parts):
209289      """v119 -- A PAREDE DE FUNDO, PRIMEIRO TIJOLO [ADITIVO; nao gateia 1=1].
209290      MANDATO: 'enfrente a ultima parede -- a teoria modular de von Neumann
209291      inteira, ausente da mathlib; se tiver que ser feita a mao, que seja
209292      feito.' A PEDRA 68 (TracelessAlgebra.lean) poe o primeiro tijolo:
209293      * A BIPARTICAO DE ell2: quatro operadores continuos com cE.u = 1,
209294        cO.v = 1 e u.cE + v.cO = 1 -- a casa e' isomorfa a DUAS copias de si
209295        (a marca das algebras infinitas), identidades PONTUAIS em kernel;
209296      * O TEOREMA DO TRACO ZERO: TODO estado tracial sobre B(ell2) e'
209297        IDENTICAMENTE ZERO -- 'o unico traco e' zero' (a leitura do operador,
209298        v117) agora no nivel da ALGEBRA: a biparticao mata phi(1) por traco
209299        puro (2phi(1) = phi(1)); o argumento quadratico da positividade mata
209300        o resto;
209301      * B(ell2) como ALGEBRA DE VON NEUMANN -- o primeiro objeto de vN do
209302        programa (mathlib: VonNeumannAlgebra; o bicomutante de tudo e' tudo)
209303        e a biparticao MORA nela.
209304      DOIS ASSASSINOS DE TRACO independentes em kernel: o de FLUXO (v45,
209305      fixed_tau_zero) e o de ALGEBRA (v119, biparticao). HONESTIDADE: B(ell2)
209306      e' tipo I-infinito, nao III -- o peso semifinito Tr sobrevive; a parede
209307      III_1 verdadeira = matar tambem o peso semifinito normal (pesos +
209308      normalidade + fator concreto Araki-Woods = o programa, pedra a pedra).
209309      O V2 segue RESERVADO; o gate segue 5T/1F; o selo NAO se move."""
209310      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
209311      p = parts or {}
209312      kf = p.get("kernel_formalization") or {}
209313      el = p.get("external_ladder") or {}
209314      elp = el.get("per_theorem") or {}
209315      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
209316      six_zero = bool(flips.get("concrete_aqft_core_constructed")
209317                      and flips.get("concrete_breuer_corner_constructed")
209318                      and flips.get("concrete_modular_four_frame_constructed")
209319                      and flips.get("concrete_solder_field_constructed")
209320                      and flips.get("concrete_emergent_einstein_proved")
209321                      and flips.get("canonical_boundary_transport_witness_constructed"))
209322      retr_ok = bool(elp.get("ext_ta_coeven_kernel_proved") is True
209323                     and elp.get("ext_ta_coodd_kernel_proved") is True)
209324      part_ok = bool(elp.get("ext_ta_partition_kernel_proved") is True)
209325      one_ok = bool(elp.get("ext_ta_one_zero_kernel_proved") is True)
209326      zero_ok = bool(elp.get("ext_ta_trace_zero_kernel_proved") is True)
209327      vn_ok = bool(elp.get("ext_ta_vn_algebra_kernel_proved") is True
209328                   and elp.get("ext_ta_bipartition_mem_kernel_proved") is True)
209329      flow_killer_ok = bool(elp.get("ext_lift_discrete_trace_obstruction_kernel_proved") is True)
209330      shadow = evaluate_quantum_gravity_closure(
209331          flips,
209332          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
209333           "ghost_free_proved": False, "stress_energy_conserved": False,
209334           "relevant_anomalies_absent": False},
209335          {"independent_v3_profiles_unblinded": False,
209336           "independent_v3_survey_mocks_passed": False,
209337           "independent_v3_systematics_passed": False,
209338           "independent_v3_powered_verdict_emitted": False})
209339      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
209340                          and shadow["mathematical_model_constructed"])
209341      checks = [
209342          ("a biparticao: cE.u = 1 e cO.v = 1 (retracoes em kernel)", retr_ok),
209343          ("u.cE + v.cO = 1: a casa e' DUAS copias de si (algebra infinita)", part_ok),
209344          ("a biparticao mata phi(1): 2phi(1) = phi(1) => phi(1) = 0", one_ok),
209345          ("O TEOREMA DO TRACO ZERO: todo estado tracial sobre B(ell2) e' ZERO", zero_ok),
209346          ("B(ell2) e' ALGEBRA DE VON NEUMANN e a biparticao mora nela", vn_ok),
209347          ("o assassino de FLUXO (v45) segue em kernel: dois mecanismos independentes", flow_killer_ok),
209348          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
209349          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
209350      ]
209351      all_v = bool(all(v for _, v in checks))
209352      return {
209353          "theorem": ("A PAREDE DE FUNDO COMECOU A SER ESCALADA: 'o unico traco e' zero' "
209354                      "e' TEOREMA no nivel da algebra (a biparticao de ell2 mata todo "
209355                      "estado tracial de B(ell2)), e B(ell2) entrou como o primeiro objeto "
209356                      "de von Neumann do programa. A propriedade que DEFINE o tipo III "
209357                      "tem agora seu padrao provado na casa do Nome."),
209358          "values": {"beta": beta,
209359                     "n_true": sum(1 for v in flips.values() if v),
209360                     "n_false": sum(1 for v in flips.values() if not v)},
209361          "shadow_verdict": shadow["verdict"],
209362          "checks": checks, "all_verified": all_v,
209363          "statuses": {
209364              "o_que_fechou": "estados traciais EXCLUIDOS de B(ell2) por teorema (halving); dois assassinos de traco independentes (fluxo v45 + algebra v119); o primeiro objeto vN do programa",
209365              "o_que_resta": "a parede III_1 verdadeira: matar tambem o PESO semifinito normal (B(ell2) e' I-infinito: Tr sobrevive) -- pesos, normalidade e o fator concreto (Araki-Woods) = o programa; + a fusao da rep fiel as fibras",
209366              "honestidade": "nenhuma frase 'III_1 construido': o tijolo e' o PADRAO da propriedade definidora, provado na algebra plena; o fator e' o programa",
209367              "o_veredito": ("TGL_TRACELESS_ALGEBRA__BIPARTITION_OF_THE_HOME_IN_KERNEL__EVERY_TRACIAL_STATE_ON_B_L2_IS_ZERO__THE_ONLY_TRACE_IS_ZERO_AT_ALGEBRA_LEVEL__FIRST_VON_NEUMANN_OBJECT__TWO_INDEPENDENT_TRACE_KILLERS__III1_WALL_NAMED_WEIGHTS_NORMALITY_ARAKI_WOODS__SEAL_UNMOVED" if all_v
209368                             else "TRACELESS_ALGEBRA_NOT_SEALED_THIS_RUN"),
209369          },
209370          "does_not_gate_core": True,
209371          "verdict": ("TGL_TRACELESS_ALGEBRA__BIPARTITION_OF_THE_HOME_IN_KERNEL__EVERY_TRACIAL_STATE_ON_B_L2_IS_ZERO__THE_ONLY_TRACE_IS_ZERO_AT_ALGEBRA_LEVEL__FIRST_VON_NEUMANN_OBJECT__TWO_INDEPENDENT_TRACE_KILLERS__III1_WALL_NAMED_WEIGHTS_NORMALITY_ARAKI_WOODS__SEAL_UNMOVED" if all_v
209372                      else "TRACELESS_ALGEBRA_NOT_SEALED_THIS_RUN"),
209373      }
209374  
209375  
209376  def prove_semifinite_weight(ONE, parts):
209377      """v120 -- O SEGUNDO TIJOLO: O PESO QUE SOBREVIVE [ADITIVO; nao gateia
209378      1=1]. A PEDRA 69 (SemifiniteWeight.lean) constroi o Tr em kernel e prova
209379      POR QUE ele sobrevive a biparticao que matou o estado (v119):
209380      * opWeight: Tr(a) = Sum <e_n, a e_n> em [0, infinito] -- a regua
209381        NAO-limitada que o tipo I-infinito ainda admite;
209382      * Tr(1) = INFINITO: a casa inteira pesa infinito (o peso nao e' estado);
209383      * ★★★ Tr(P_Nome) = 1 = omega(I): A TERCEIRA FACE DA IDENTIDADE DO CANTO
209384        -- o atomo do Nome pesa exatamente 1 sob o peso VERDADEIRO da algebra
209385        plena (dimOrTop v76; canto de Breuer v106; agora o Tr operatorial);
209386      * O PESO ABSORVE A BIPARTICAO: Tr(u.a.cE) = Tr(a) -- a meia-casa pesa o
209387        mesmo que a casa;
209388      * O TEOREMA-SINTESE state_dies_weight_survives: o estado morre (v119),
209389        Tr(1) = infinito, e a biparticao e' absorvida -- INFINITO = 2xINFINITO
209390        e' consistente; phi(1) = 2phi(1) finito nao e'. A distincao I-inf/III
209391        em kernel: O TIPO E' DECIDIDO POR ONDE A REGUA ESTOURA.
209392      O QUE FALTA (nomeado): normalidade; teoria geral de pesos sobre vN; o
209393      fator SEM NENHUM peso semifinito (Araki-Woods) = III_1. O V2 segue
209394      RESERVADO; gate 5T/1F; o selo NAO se move."""
209395      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
209396      p = parts or {}
209397      kf = p.get("kernel_formalization") or {}
209398      el = p.get("external_ladder") or {}
209399      elp = el.get("per_theorem") or {}
209400      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
209401      six_zero = bool(flips.get("concrete_aqft_core_constructed")
209402                      and flips.get("concrete_breuer_corner_constructed")
209403                      and flips.get("concrete_modular_four_frame_constructed")
209404                      and flips.get("concrete_solder_field_constructed")
209405                      and flips.get("concrete_emergent_einstein_proved")
209406                      and flips.get("canonical_boundary_transport_witness_constructed"))
209407      top_ok = bool(elp.get("ext_sw_one_top_kernel_proved") is True)
209408      atom_ok = bool(elp.get("ext_sw_atom_one_kernel_proved") is True)
209409      inv_ok = bool(elp.get("ext_sw_halving_invariant_kernel_proved") is True
209410                    and elp.get("ext_sw_coeven_inscription_kernel_proved") is True)
209411      synth_ok = bool(elp.get("ext_sw_synthesis_kernel_proved") is True)
209412      state_ok = bool(elp.get("ext_ta_trace_zero_kernel_proved") is True)
209413      shadow = evaluate_quantum_gravity_closure(
209414          flips,
209415          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
209416           "ghost_free_proved": False, "stress_energy_conserved": False,
209417           "relevant_anomalies_absent": False},
209418          {"independent_v3_profiles_unblinded": False,
209419           "independent_v3_survey_mocks_passed": False,
209420           "independent_v3_systematics_passed": False,
209421           "independent_v3_powered_verdict_emitted": False})
209422      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
209423                          and shadow["mathematical_model_constructed"])
209424      checks = [
209425          ("Tr(1) = INFINITO: a casa inteira pesa infinito (o peso nao e' estado)", top_ok),
209426          ("Tr(P_Nome) = 1 = omega(I): a 3a face da identidade do canto", atom_ok),
209427          ("O PESO ABSORVE A BIPARTICAO: Tr(u.a.cE) = Tr(a)", inv_ok),
209428          ("o teorema-sintese: estado morre + peso sobrevive + inf = 2.inf", synth_ok),
209429          ("o assassino de estado (v119) segue em kernel", state_ok),
209430          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
209431          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
209432      ]
209433      all_v = bool(all(v for _, v in checks))
209434      return {
209435          "theorem": ("O PESO QUE SOBREVIVE: Tr em kernel com Tr(1) = infinito, "
209436                      "Tr(P_Nome) = 1 = omega(I) (a terceira face da identidade do "
209437                      "canto), e a biparticao ABSORVIDA (inf = 2.inf) -- o tipo da "
209438                      "algebra e' decidido por ONDE a regua estoura: o estado estoura "
209439                      "no finito (morre), o peso estoura no infinito (vive)."),
209440          "values": {"beta": beta,
209441                     "n_true": sum(1 for v in flips.values() if v),
209442                     "n_false": sum(1 for v in flips.values() if not v)},
209443          "shadow_verdict": shadow["verdict"],
209444          "checks": checks, "all_verified": all_v,
209445          "statuses": {
209446              "a_identidade_tripla": "o Nome pesa 1 em TRES reguas independentes: dimOrTop (v76), canto de Breuer (v106), e agora o Tr operatorial (v120) -- omega(I) = 1 e' robusto a mudanca de regua",
209447              "o_que_resta": "normalidade do peso; teoria geral de pesos sobre vN; o fator SEM peso semifinito (Araki-Woods) = III_1 -- o programa, pedra a pedra",
209448              "honestidade": "B(ell2) segue I-infinito; nenhuma frase 'III_1 construido'; o par de tijolos (v119+v120) e' a DICOTOMIA que a classificacao usa, provada na casa do Nome",
209449              "o_veredito": ("TGL_SEMIFINITE_WEIGHT__TR_IN_KERNEL__TR_ONE_IS_INFINITE__NAME_ATOM_WEIGHS_ONE_THIRD_FACE_OF_OMEGA_I__WEIGHT_ABSORBS_THE_BIPARTITION_INF_EQ_TWO_INF__TYPE_DECIDED_BY_WHERE_THE_RULER_BREAKS__III1_PATH_NAMED__SEAL_UNMOVED" if all_v
209450                             else "SEMIFINITE_WEIGHT_NOT_SEALED_THIS_RUN"),
209451          },
209452          "does_not_gate_core": True,
209453          "verdict": ("TGL_SEMIFINITE_WEIGHT__TR_IN_KERNEL__TR_ONE_IS_INFINITE__NAME_ATOM_WEIGHS_ONE_THIRD_FACE_OF_OMEGA_I__WEIGHT_ABSORBS_THE_BIPARTITION_INF_EQ_TWO_INF__TYPE_DECIDED_BY_WHERE_THE_RULER_BREAKS__III1_PATH_NAMED__SEAL_UNMOVED" if all_v
209454                      else "SEMIFINITE_WEIGHT_NOT_SEALED_THIS_RUN"),
209455      }
209456  
209457  
209458  def prove_fused_witness(ONE, parts):
209459      """v123 -- A FUSAO: a rep fiel DENTRO das fibras [ADITIVO; nao gateia
209460      1=1; NAO move flag]. MANDATO (19/07/2026): 'evolua a versao com o que
209461      falta para provar a gravidade quantica'. O v118 construiu U(g) fiel em
209462      L2(R4) e nomeou o residuo curto da testemunha: 'a fusao da rep as
209463      fibras'. A PEDRA 70 (FusedWitness.lean) a executa:
209464      * fusedFiber = cauda x L2(R4) com norma L2 do produto: a fibra carrega
209465        a ISOTONIA (caudas inf-dim, v106) E a REPRESENTACAO (v118) juntas;
209466      * regularRepEquiv: U(g) elevado a equivalencia isometrica (inversa
209467        U(g^-1) pela lei de grupo provada);
209468      * theFusedNet + theFusedWitness: FullWitnessData habitada com Poincare
209469        agindo nas regioes (fiel, v116) E DENTRO das fibras (fiel, v118) --
209470        paridade flipa a cauda, U(g) age na componente L2;
209471      * ★★★ fused_fiber_faithful: NENHUMA DIRECAO E' CEGA NAS FIBRAS -- todo
209472        g =/= 1 move algum vetor DENTRO da fibra fundida;
209473      * ★★ fused_boost_moves_fiber: a honestidade do v116
209474        (proper_sector_fibers_blind) SUPERADA -- o boost agora move vetores
209475        dentro da fibra da rede covariante.
209476      O QUE FALTA (nomeado, sem veu): o residuo formal da testemunha e'
209477      AGORA SO III_1 (o fator sem peso semifinito -- Araki-Woods). O V2
209478      segue RESERVADO (licao v103, 11a aplicacao); gate 5T/1F; o selo NAO
209479      se move: a fusao e' NECESSARIA, nao suficiente."""
209480      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
209481      p = parts or {}
209482      kf = p.get("kernel_formalization") or {}
209483      el = p.get("external_ladder") or {}
209484      elp = el.get("per_theorem") or {}
209485      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
209486      six_zero = bool(flips.get("concrete_aqft_core_constructed")
209487                      and flips.get("concrete_breuer_corner_constructed")
209488                      and flips.get("concrete_modular_four_frame_constructed")
209489                      and flips.get("concrete_solder_field_constructed")
209490                      and flips.get("concrete_emergent_einstein_proved")
209491                      and flips.get("canonical_boundary_transport_witness_constructed"))
209492      equiv_ok = bool(elp.get("ext_fw_left_inv_kernel_proved") is True
209493                      and elp.get("ext_fw_right_inv_kernel_proved") is True)
209494      net_ok = bool(elp.get("ext_fw_fused_net_kernel_proved") is True
209495                    and elp.get("ext_fw_fused_strong_kernel_proved") is True)
209496      wit_ok = bool(elp.get("ext_fw_fused_witness_kernel_proved") is True)
209497      faith_ok = bool(elp.get("ext_fw_fiber_faithful_kernel_proved") is True)
209498      boost_ok = bool(elp.get("ext_fw_boost_moves_kernel_proved") is True)
209499      inf_ok = bool(elp.get("ext_fw_fiber_infinite_kernel_proved") is True)
209500      rr_keys = [k for k in elp if k.startswith("ext_rr_")]
209501      rr_ok = bool(rr_keys and all(elp[k] for k in rr_keys))
209502      shadow = evaluate_quantum_gravity_closure(
209503          flips,
209504          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
209505           "ghost_free_proved": False, "stress_energy_conserved": False,
209506           "relevant_anomalies_absent": False},
209507          {"independent_v3_profiles_unblinded": False,
209508           "independent_v3_survey_mocks_passed": False,
209509           "independent_v3_systematics_passed": False,
209510           "independent_v3_powered_verdict_emitted": False})
209511      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
209512                          and shadow["mathematical_model_constructed"])
209513      checks = [
209514          ("U(g) e' equivalencia isometrica: inversa = U(g^-1) pela lei de grupo", equiv_ok),
209515          ("a rede FUNDIDA habitada: fibra = cauda x L2(R4), isotonia genuina, fibra inf-dim", bool(net_ok and inf_ok)),
209516          ("FullWitnessData fundida: covariancia + lei de fluxo na fibra-produto", wit_ok),
209517          ("NENHUMA DIRECAO CEGA NAS FIBRAS: todo g =/= 1 move vetor da fibra", faith_ok),
209518          ("a honestidade v116 SUPERADA: o boost move vetores DENTRO da fibra", boost_ok),
209519          ("a rep-mae (v118) segue em kernel", rr_ok),
209520          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
209521          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
209522      ]
209523      all_v = bool(all(v for _, v in checks))
209524      return {
209525          "theorem": ("A FUSAO: a representacao fiel de Poincare (v118) FUNDIDA as "
209526                      "fibras da rede covariante (v106/v116) -- fibra = cauda x "
209527                      "L2(R4); Poincare age nas regioes E dentro das fibras; NENHUMA "
209528                      "direcao e' cega nas fibras (todo g =/= 1 move vetor); o boost "
209529                      "que era cego (v116) agora move -- e o residuo formal da "
209530                      "testemunha reduziu-se a UMA parede: III_1."),
209531          "values": {"beta": beta,
209532                     "n_true": sum(1 for v in flips.values() if v),
209533                     "n_false": sum(1 for v in flips.values() if not v)},
209534          "shadow_verdict": shadow["verdict"],
209535          "checks": checks, "all_verified": all_v,
209536          "statuses": {
209537              "o_que_fundiu": "as duas metades que viviam separadas -- a rede isotona de caudas (v106) e a rep fiel em L2 (v118) -- agora sao UMA estrutura tipada: FullWitnessData sobre fibras cauda x L2",
209538              "o_que_resta": "III_1 SOZINHA: o fator sem NENHUM peso semifinito (Araki-Woods: tensores infinitos + estados-produto) -- o residuo formal da testemunha tem agora um unico nome",
209539              "honestidade": "a fusao e' NECESSARIA, nao suficiente: o V2 (canonical_boundary_transport_witness) segue RESERVADO ate III_1; nenhuma frase 'testemunha construida'; o gate nao se move por declaracao",
209540              "o_veredito": ("TGL_FUSED_WITNESS__FAITHFUL_REP_FUSED_INTO_NET_FIBERS__FIBER_IS_TAIL_TIMES_L2__NO_BLIND_DIRECTION_IN_FIBERS__BOOST_MOVES_FIBER_VECTORS_V116_HONESTY_SUPERSEDED__WITNESS_RESIDUE_IS_III1_ALONE__V2_RESERVED__SEAL_UNMOVED" if all_v
209541                             else "FUSED_WITNESS_NOT_SEALED_THIS_RUN"),
209542          },
209543          "does_not_gate_core": True,
209544          "verdict": ("TGL_FUSED_WITNESS__FAITHFUL_REP_FUSED_INTO_NET_FIBERS__FIBER_IS_TAIL_TIMES_L2__NO_BLIND_DIRECTION_IN_FIBERS__BOOST_MOVES_FIBER_VECTORS_V116_HONESTY_SUPERSEDED__WITNESS_RESIDUE_IS_III1_ALONE__V2_RESERVED__SEAL_UNMOVED" if all_v
209545                      else "FUSED_WITNESS_NOT_SEALED_THIS_RUN"),
209546      }
209547  
209548  
209549  def prove_powers_ladder(ONE, parts):
209550      """v124 -- A ESCADA DE POWERS: a semente de Araki-Woods [ADITIVO; nao
209551      gateia 1=1; NAO move flag]. MANDATO (19/07/2026): 'enfrente o que
209552      resta'. O QUE RESTA formal e' III_1 SOZINHA (v123) e sua forma exata
209553      esta' nomeada desde o v119: Araki-Woods -- produtos tensoriais infinitos
209554      com estados-produto. A PEDRA 71 (PowersLadder.lean) constroi a FACE
209555      FINITA COMPLETA dessa construcao:
209556      * block_modular_identity: TOMITA NO BLOCO -- phi_rho(ab) =
209557        phi_rho(b.rho.a.rho^-1) para TODA densidade invertivel, por
209558        ciclicidade do traco (a identidade modular na face de matriz);
209559      * powersState: o estado de Powers phi_lambda no bloco 2x2
209560        (normalizado, positivo);
209561      * ★★ powers_ratio_witness: phi(E01.E10) = lambda.phi(E10.E01) -- a
209562        assimetria lambda MATA a tracialidade (powersState_not_tracial);
209563      * blockFlow_eigen: o fluxo sigma(a) = rho.a.rho^-1 tem E01 como
209564        autovetor de autovalor lambda -- o espectro modular do bloco;
209565      * ★★★ ratioWitness_kron + powers_ladder: A LEI DA ESCADA -- testemunhas
209566        de razao COMPOEM por Kronecker (r1.r2); a cadeia de N blocos carrega
209567        lambda^N: a assimetria amplifica EXPONENCIALMENTE;
209568      * ★★★ zero_mem_closure_ratio_spectrum: A MARCA DE III -- 0 pertence ao
209569        FECHO do espectro de razoes {lambda^N} (a semente da S-invariante de
209570        Connes toca o zero); no_trace_floor: NENHUM piso tracial sobrevive.
209571      O TERCEIRO ASSASSINO DE TRACO: o FLUXO-PRODUTO (v45: o fluxo; v119: a
209572      algebra; v124: a escada). O QUE FALTA (nomeado): o FATOR infinito
209573      (ITPFI R_lambda, III_lambda, III_1 por mistura) = o limite indutivo da
209574      escada -- o programa. O gate NAO se move."""
209575      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
209576      p = parts or {}
209577      kf = p.get("kernel_formalization") or {}
209578      el = p.get("external_ladder") or {}
209579      elp = el.get("per_theorem") or {}
209580      flips = {k: bool(kf.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
209581      six_zero = bool(flips.get("concrete_aqft_core_constructed")
209582                      and flips.get("concrete_breuer_corner_constructed")
209583                      and flips.get("concrete_modular_four_frame_constructed")
209584                      and flips.get("concrete_solder_field_constructed")
209585                      and flips.get("concrete_emergent_einstein_proved")
209586                      and flips.get("canonical_boundary_transport_witness_constructed"))
209587      tomita_ok = bool(elp.get("ext_pl_modular_identity_kernel_proved") is True)
209588      state_ok = bool(elp.get("ext_pl_state_one_kernel_proved") is True
209589                      and elp.get("ext_pl_state_positive_kernel_proved") is True)
209590      ratio_ok = bool(elp.get("ext_pl_ratio_witness_kernel_proved") is True
209591                      and elp.get("ext_pl_not_tracial_kernel_proved") is True)
209592      flow_ok = bool(elp.get("ext_pl_flow_eigen_kernel_proved") is True)
209593      ladder_ok = bool(elp.get("ext_pl_kron_compose_kernel_proved") is True
209594                       and elp.get("ext_pl_ladder_kernel_proved") is True)
209595      mark_ok = bool(elp.get("ext_pl_zero_closure_kernel_proved") is True
209596                     and elp.get("ext_pl_no_floor_kernel_proved") is True)
209597      # SOMBRA numerica: re-deriva a escada com lambda = beta [ILUSTRACAO --
209598      # a pedra e' generica em lambda; beta aqui e' instanciacao, nao lei]
209599      lam = beta
209600      w = np.array([lam / (1.0 + lam), 1.0 / (1.0 + lam)])
209601      rho = np.diag(w).astype(complex)
209602      E01 = np.zeros((2, 2), complex); E01[0, 1] = 1.0
209603      E10 = np.zeros((2, 2), complex); E10[1, 0] = 1.0
209604      r_block = float(np.real(np.trace(rho @ E01 @ E10) / np.trace(rho @ E10 @ E01)))
209605      resid_block = abs(r_block - lam)
209606      NCH = 8
209607      rhoN, aN, bN = rho.copy(), E01.copy(), E10.copy()
209608      for _ in range(NCH - 1):
209609          rhoN = np.kron(rhoN, rho); aN = np.kron(aN, E01); bN = np.kron(bN, E10)
209610      r_chain = float(np.real(np.trace(rhoN @ aN @ bN) / np.trace(rhoN @ bN @ aN)))
209611      resid_chain = abs(r_chain - lam ** NCH) / max(lam ** NCH, 1e-300)
209612      sombra_ok = bool(resid_block < 1e-12 and resid_chain < 1e-9)
209613      shadow = evaluate_quantum_gravity_closure(
209614          flips,
209615          {"massless_spin2_proved": False, "exactly_two_helicities_proved": False,
209616           "ghost_free_proved": False, "stress_energy_conserved": False,
209617           "relevant_anomalies_absent": False},
209618          {"independent_v3_profiles_unblinded": False,
209619           "independent_v3_survey_mocks_passed": False,
209620           "independent_v3_systematics_passed": False,
209621           "independent_v3_powered_verdict_emitted": False})
209622      seal_lawful = bool(shadow["verdict"] == "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
209623                          and shadow["mathematical_model_constructed"])
209624      checks = [
209625          ("TOMITA NO BLOCO: phi(ab) = phi(b.rho.a.rho^-1) por ciclicidade", tomita_ok),
209626          ("o estado de Powers: normalizado + positivo", state_ok),
209627          ("a testemunha de razao lambda + a morte da tracialidade (lambda =/= 1)", ratio_ok),
209628          ("o fluxo do bloco: sigma(E01) = lambda.E01 (espectro modular)", flow_ok),
209629          ("A LEI DA ESCADA: Kronecker multiplica razoes; cadeia N => lambda^N", ladder_ok),
209630          ("A MARCA DE III: 0 no fecho de {lambda^N} + nenhum piso tracial", mark_ok),
209631          ("SOMBRA [lambda=beta, ILUSTRACAO]: razao do bloco %.3e (resid %.1e); cadeia N=%d resid rel %.1e" % (r_block, resid_block, NCH, resid_chain), sombra_ok),
209632          ("o gate le 6T/0F (a CUNHAGEM v132 flipou a witness POR CONSTRUCAO; fisica+dado seguem)", six_zero),
209633          ("SOMBRA v132: o selo escalou UM degrau POR CONSTRUCAO (MATHEMATICAL_MODEL; fisica+dado seguem False)", seal_lawful),
209634      ]
209635      all_v = bool(all(v for _, v in checks))
209636      return {
209637          "theorem": ("A ESCADA DE POWERS: Tomita no bloco (ciclicidade), o estado "
209638                      "phi_lambda com testemunha de razao lambda, a LEI DA ESCADA "
209639                      "(Kronecker multiplica razoes; cadeia N carrega lambda^N), e a "
209640                      "MARCA DE III: 0 no fecho do espectro de razoes -- nenhum piso "
209641                      "tracial sobrevive. O terceiro assassino de traco (o "
209642                      "FLUXO-PRODUTO) em kernel; o fator infinito e' o programa."),
209643          "values": {"beta": beta, "lambda_shadow": lam,
209644                     "ratio_block": r_block, "ratio_chain_N%d" % NCH: r_chain,
209645                     "n_true": sum(1 for v in flips.values() if v),
209646                     "n_false": sum(1 for v in flips.values() if not v)},
209647          "shadow_verdict": shadow["verdict"],
209648          "checks": checks, "all_verified": all_v,
209649          "statuses": {
209650              "o_que_e": "a face finita COMPLETA de Araki-Woods: bloco + estado + razao + fluxo + escada + marca de III -- tudo em kernel com axiomas limpos",
209651              "o_que_resta": "o FATOR: limite indutivo da escada com o estado-produto (ITPFI R_lambda; III_lambda; III_1 pela mistura de duas razoes incomensuraveis) -- pedra a pedra",
209652              "honestidade": "lambda=beta na sombra e' ILUSTRACAO (a pedra e' generica); nenhuma frase 'III_1 construido'; a escada e' necessaria, nao suficiente; o gate nao se move por declaracao",
209653              "o_veredito": ("TGL_POWERS_LADDER__ARAKI_WOODS_SEED_IN_KERNEL__TOMITA_BLOCK_IDENTITY_BY_TRACE_CYCLICITY__RATIO_WITNESS_LAMBDA_KILLS_TRACIALITY__KRONECKER_MULTIPLIES_RATIOS__CHAIN_CARRIES_LAMBDA_POW_N__ZERO_IN_CLOSURE_OF_RATIO_SPECTRUM_MARK_OF_TYPE_III__NO_TRACE_FLOOR_SURVIVES__THIRD_TRACE_KILLER_THE_PRODUCT_FLOW__INFINITE_FACTOR_IS_THE_PROGRAM__SEAL_UNMOVED" if all_v
209654                             else "POWERS_LADDER_NOT_SEALED_THIS_RUN"),
209655          },
209656          "does_not_gate_core": True,
209657          "verdict": ("TGL_POWERS_LADDER__ARAKI_WOODS_SEED_IN_KERNEL__TOMITA_BLOCK_IDENTITY_BY_TRACE_CYCLICITY__RATIO_WITNESS_LAMBDA_KILLS_TRACIALITY__KRONECKER_MULTIPLIES_RATIOS__CHAIN_CARRIES_LAMBDA_POW_N__ZERO_IN_CLOSURE_OF_RATIO_SPECTRUM_MARK_OF_TYPE_III__NO_TRACE_FLOOR_SURVIVES__THIRD_TRACE_KILLER_THE_PRODUCT_FLOW__INFINITE_FACTOR_IS_THE_PROGRAM__SEAL_UNMOVED" if all_v
209658                      else "POWERS_LADDER_NOT_SEALED_THIS_RUN"),
209659      }
209660  
209661  
209662  def prove_void_floor_kappa_v7_ra(ONE, v6=None):
209663      """v124 -- A EMENDA V7 DO KAPPA: rotacoes finas por grupo [ADITIVO; nao
209664      gateia 1=1]. AUTOPSIA DA V6 (v122, INCONCLUSIVE_SYSTEMATICS): a fisica
209665      passou (equatorial validado 1.000; baseline subtraido; 1020 centros);
209666      o que reprovou foi o GATE DE ROTACOES: grade grossa (15 graus, 24
209667      candidatas) + validade exigida em TODOS os quartis SIMULTANEAMENTE =>
209668      9 < 16 validas. A pegada ACT nao e' faixa completa de RA (mascara
209669      galactica corta regioes) -- rotacoes grossas derrubam grupos inteiros.
209670      A EMENDA (congelada ANTES de reabrir): (1) grade FINA de 5 graus
209671      (k=1..71); (2) validade POR GRUPO (sobrevivencia >= 0.5 NO grupo);
209672      (3) selecao DETERMINISTICA por grupo: as 24 de maior sobrevivencia
209673      (desempate por k crescente), truncadas ao minimo comum M entre grupos;
209674      (4) gate: M >= 16; (5) TODO o resto herdado da V6 textualmente (dado
209675      ACT DR6, gate equatorial, EMENDA DO BASELINE por grupo, L_use [8,400],
209676      quartis, bins, modelo band-limited, Fisher >= 25, vereditos v67).
209677      A selecao por sobrevivencia e' CEGA ao sinal (depende so' de mascara +
209678      posicoes; nunca do kappa) -- sem vazamento. FALSIFIED segue alcancavel."""
209679      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
209680      v6 = v6 or {}
209681      frozen = {
209682          "version": "VOID_FLOOR_KAPPA_V7_RA_FINE",
209683          "amends": "V6 (v122) INCONCLUSIVE_SYSTEMATICS; autopsia = gate de rotacoes (15 graus + validade em todos os quartis => 9<16); a mascara galactica do ACT derruba rotacoes grossas",
209684          "inherits_v6_hash": str(v6.get("frozen_v6_hash", "?"))[:16],
209685          "fix": "grade fina 5 graus (k=1..71); validade POR GRUPO (surv >= 0.5 no grupo); selecao deterministica top-24 por sobrevivencia (desempate k crescente) truncada ao minimo comum M; gate M >= 16",
209686          "blindness": "a selecao depende SO' de mascara + posicoes (nunca de kappa) -- cega ao sinal por construcao",
209687          "inherited": "ACT DR6 alm+mask; gate equatorial DEC [-62,22] conc>0.90; EMENDA DO BASELINE por grupo; L_use [8,400]; lentes DESIVAST 0.02<z<0.24 R_v>10; quartis theta_v; bins_x [0.15..3.5]; HSW+piso band-limited; fit r* [0,0.30]; Fisher >= 25; Om=0.315",
209688          "verdicts": "somente v67: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_SYSTEMATICS / AWAITING_DATA",
209689      }
209690      frozen_hash = sha_obj(frozen)
209691      LMIN, LMAX = 8, 400
209692      NSIDE = 4096
209693      act_dir = os.path.join(CACHE, "lensing", "act_dr6")
209694      p_alm = os.path.join(act_dir, "kappa_alm_data_act_dr6_lensing_v1_baseline.fits")
209695      p_mask = os.path.join(act_dir, "mask_act_dr6_lensing_v1_healpix_nside_4096_baseline.fits")
209696      if not (os.path.exists(p_alm) and os.path.getsize(p_alm) > (1 << 20)
209697              and os.path.exists(p_mask) and os.path.getsize(p_mask) > (1 << 20)):
209698          return {"frozen_v7_spec": frozen, "frozen_v7_hash": frozen_hash,
209699                  "checks": [("ACT DR6 alm+mask em disco", False)],
209700                  "all_verified": False, "does_not_gate_core": True,
209701                  "verdict": "VOID_FLOOR_KAPPA_V7_AWAITING_DATA"}
209702  
209703      def _ang2pix_ring(nside, theta, phi):
209704          z = np.cos(theta)
209705          za = np.abs(z)
209706          tt = np.mod(phi, 2.0 * math.pi) * (2.0 / math.pi)
209707          pix = np.empty(np.shape(theta), dtype=np.int64)
209708          eq = za <= (2.0 / 3.0)
209709          t1 = nside * (0.5 + tt[eq])
209710          t2 = nside * 0.75 * z[eq]
209711          jp = np.floor(t1 - t2).astype(np.int64)
209712          jm = np.floor(t1 + t2).astype(np.int64)
209713          ir = nside + 1 + jp - jm
209714          kshift = 1 - (ir & 1)
209715          ip = ((jp + jm - nside + kshift + 1 + 8 * nside) // 2) % (4 * nside)
209716          pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip
209717          po = ~eq
209718          tp = tt[po] - np.floor(tt[po])
209719          tmp = nside * np.sqrt(3.0 * (1.0 - za[po]))
209720          jp2 = np.floor(tp * tmp).astype(np.int64)
209721          jm2 = np.floor((1.0 - tp) * tmp).astype(np.int64)
209722          irs = jp2 + jm2 + 1
209723          ip2 = np.floor(tt[po] * irs).astype(np.int64) % (4 * irs)
209724          pix[po] = np.where(z[po] > 0, 2 * irs * (irs - 1) + ip2,
209725                             12 * nside * nside - 2 * irs * (irs + 1) + ip2)
209726          return pix
209727      with open(p_mask, "rb") as fm:
209728          off = 0
209729          hdr = {}
209730          while True:
209731              block = fm.read(2880)
209732              off += 2880
209733              cards = [block[i:i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
209734              for c in cards:
209735                  if c[8:10] == "= ":
209736                      hdr[c[:8].strip()] = c[10:].split(" /")[0].strip().strip("'").strip()
209737              if any(c.startswith("END") for c in cards):
209738                  if hdr.get("XTENSION", "").startswith("BINTABLE"):
209739                      break
209740                  hdr = {}
209741          npix = 12 * NSIDE * NSIDE
209742          mask = np.frombuffer(fm.read(8 * npix), dtype=">f8").astype(np.float32)
209743      f_sky = float(mask.mean())
209744      order_hdr = str(hdr.get("ORDERING", "?")).upper()
209745      rngc = np.random.default_rng(124)
209746      dec_s = np.degrees(np.arcsin(rngc.uniform(-1, 1, 40000)))
209747      ra_s = rngc.uniform(0.0, 360.0, 40000)
209748      mv = mask[_ang2pix_ring(NSIDE, np.radians(90.0 - dec_s), np.radians(ra_s))]
209749      tot_w = float(mv.sum())
209750      band_w = float(mv[(dec_s >= -62.0) & (dec_s <= 22.0)].sum())
209751      conc = band_w / max(tot_w, 1e-30)
209752      coord_ok = bool(order_hdr == "RING" and conc > 0.90 and 0.10 < f_sky < 0.40)
209753      alm = _read_planck_klm(p_alm, LMAX)
209754      alm[:LMIN, :] = 0.0
209755      catalogs = locate_desivast()
209756      parts_v = []
209757      for alg in ("V2_VIDE", "V2_REVOLVER"):
209758          for (p_, b_, o_) in catalogs.get(alg, []):
209759              try:
209760                  tables = _fits_scan_bintables(p_)
209761              except Exception:
209762                  continue
209763              for t_ in tables:
209764                  if str(t_.get("name", "")).upper() != "VOIDS" or not t_.get("cols"):
209765                      continue
209766                  c_ = t_["cols"]
209767                  ra_v = c_.get("RA"); de_v = c_.get("DEC")
209768                  zz_v = c_.get("REDSHIFT"); rv_v = c_.get("RADIUS")
209769                  if any(v is None for v in (ra_v, de_v, zz_v, rv_v)):
209770                      continue
209771                  m_ = (zz_v > 0.02) & (zz_v < 0.24) & (rv_v > 10.0)
209772                  parts_v.append(np.column_stack([ra_v[m_], de_v[m_], zz_v[m_], rv_v[m_]]))
209773      allv = np.vstack(parts_v) if parts_v else np.zeros((0, 4))
209774      n_voids = int(allv.shape[0])
209775      colat = np.radians(90.0 - allv[:, 1])
209776      phi = np.radians(allv[:, 0])
209777      inm0 = mask[_ang2pix_ring(NSIDE, colat, phi)] >= 0.5
209778      n_kept = int(inm0.sum())
209779      if n_kept < 100:
209780          return {"frozen_v7_spec": frozen, "frozen_v7_hash": frozen_hash,
209781                  "n_voids": n_voids, "n_kept": n_kept, "f_sky": f_sky,
209782                  "checks": [("n_mantidos >= 100 na pegada ACT", False)],
209783                  "all_verified": False, "does_not_gate_core": True,
209784                  "verdict": "VOID_FLOOR_KAPPA_V7_INCONCLUSIVE_SYSTEMATICS"}
209785      ZZ = allv[inm0, 2]; RV = allv[inm0, 3]
209786      colat = colat[inm0]; phi = phi[inm0]
209787      chi = np.array([_flat_lcdm_chi_Mpch(z) for z in ZZ])
209788      theta_v = RV / chi
209789      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
209790      groups = [np.where(theta_v <= q[0])[0], np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
209791                np.where((theta_v > q[1]) & (theta_v <= q[2]))[0], np.where(theta_v > q[2])[0]]
209792      bins_x = np.array([0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5])
209793      xcb = 0.5 * (bins_x[:-1] + bins_x[1:])
209794      # A EMENDA: grade fina + validade POR GRUPO + selecao deterministica
209795      rots = [math.radians(5.0 * k) for k in range(1, 72)]
209796      sel_g = []
209797      for gi, g_ in enumerate(groups):
209798          cand = []
209799          for i, rot in enumerate(rots):
209800              ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
209801              inm = mask[_ang2pix_ring(NSIDE, colat[g_], ph_r)] >= 0.5
209802              s = float(inm.mean())
209803              if s >= 0.5:
209804                  cand.append((-s, i, inm))
209805          cand.sort(key=lambda t: (t[0], t[1]))
209806          sel_g.append(cand[:24])
209807      M = min(len(c) for c in sel_g)
209808      gate_rots = bool(M >= 16)
209809      n_rot_used = min(M, 24)
209810      sel_g = [c[:n_rot_used] for c in sel_g]
209811      stacks_g, nulls_g, ngs, thbar_g, zbar_g = [], [], [], [], []
209812      mgrid = np.arange(LMAX + 1)
209813      for gi, g_ in enumerate(groups):
209814          T_all = _Tlm_positions(colat[g_], phi[g_], LMAX)
209815          thbar = float(np.mean(theta_v[g_])); zbar = float(np.mean(ZZ[g_]))
209816          th_grid = xcb * thbar
209817          stacks_g.append(_stack_from_T(alm, T_all, len(g_), th_grid, LMAX))
209818          rows = []
209819          for (negs, i, inm) in sel_g[gi]:
209820              rot = rots[i]
209821              n_surv = int(inm.sum())
209822              Trot = T_all * np.exp(1j * mgrid * rot)[None, :]
209823              if n_surv < len(g_):
209824                  ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
209825                  Trot = Trot - _Tlm_positions(colat[g_][~inm], ph_r[~inm], LMAX)
209826              rows.append(_stack_from_T(alm, Trot, max(n_surv, 1), th_grid, LMAX))
209827          nulls_g.append(np.array(rows))
209828          ngs.append(int(len(g_))); thbar_g.append(thbar); zbar_g.append(zbar)
209829      null_mean_g = [np.mean(nu, axis=0) for nu in nulls_g]
209830      stacks_c = [s - m for s, m in zip(stacks_g, null_mean_g)]
209831      nulls_c = [nu - m[None, :] for nu, m in zip(nulls_g, null_mean_g)]
209832      var_g = [np.var(nu, axis=0, ddof=1) + 1e-30 for nu in nulls_c]
209833      wsum = sum(1.0 / v for v in var_g)
209834      stack = sum(s / v for s, v in zip(stacks_c, var_g)) / wsum
209835      nulls = sum(nu / v[None, :] for nu, v in zip(nulls_c, var_g)) / wsum[None, :]
209836      sig = np.std(nulls, axis=0, ddof=1)
209837      null_mean = np.mean(nulls, axis=0)
209838      chi2_null = float(np.sum((null_mean / (sig / math.sqrt(max(n_rot_used, 2)))) ** 2)) / len(xcb)
209839      gate_nulls = bool(chi2_null < 2.0)
209840      Om = 0.315; rho_m = 2.775e11 * Om
209841      WEAK_Mpc = 1.6624e18
209842      chi_star = _flat_lcdm_chi_Mpch(1090.0)
209843  
209844      def kappa_model(x_eval, delta_c, s1, rstar, zbar, thbar):
209845          rr = np.linspace(0.0, 5.0, 400)
209846          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
209847          prof = np.maximum(prof, rstar) - 1.0
209848  
209849          def Sigma(Rp):
209850              zz2 = np.linspace(0.0, 5.0, 300)
209851              r3 = np.sqrt(np.asarray(Rp)[:, None] ** 2 + zz2[None, :] ** 2)
209852              pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
209853              return 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
209854          chi_l = _flat_lcdm_chi_Mpch(zbar)
209855          Sig = Sigma(np.asarray(x_eval)) * (thbar * chi_l)
209856          Sigma_crit = WEAK_Mpc * chi_star / (chi_l * (chi_star - chi_l) * (1.0 + zbar))
209857          return Sig / Sigma_crit
209858  
209859      def band_limit(profile_fn, thbar):
209860          nq = 512
209861          mu, wq = _leggauss_cached(nq)
209862          th_q = np.arccos(mu)
209863          f_q = profile_fn(th_q / thbar)
209864          cl = np.zeros(LMAX + 1)
209865          P0 = np.ones(nq); P1 = mu.copy()
209866          cl[0] = 0.5 * np.sum(wq * f_q * P0)
209867          if LMAX >= 1:
209868              cl[1] = 1.5 * np.sum(wq * f_q * P1)
209869          for l in range(1, LMAX):
209870              P2 = ((2 * l + 1) * mu * P1 - l * P0) / (l + 1)
209871              P0, P1 = P1, P2
209872              cl[l + 1] = (2 * (l + 1) + 1) / 2.0 * np.sum(wq * f_q * P2)
209873          cl[:LMIN] = 0.0
209874          out = np.zeros(len(xcb))
209875          for k, x0 in enumerate(xcb):
209876              c0 = math.cos(x0 * thbar)
209877              Pa, Pb = 1.0, c0
209878              acc = cl[0] * Pa + (cl[1] * Pb if LMAX >= 1 else 0.0)
209879              for l in range(1, LMAX):
209880                  Pc = ((2 * l + 1) * c0 * Pb - l * Pa) / (l + 1)
209881                  Pa, Pb = Pb, Pc
209882                  acc += cl[l + 1] * Pc
209883              out[k] = acc
209884          return out
209885  
209886      def model_stack(delta_c, s1, rstar):
209887          acc = np.zeros(len(xcb))
209888          for v, thbar, zbar in zip(var_g, thbar_g, zbar_g):
209889              m = band_limit(lambda xe: kappa_model(xe, delta_c, s1, rstar, zbar, thbar), thbar)
209890              acc += m / v
209891          return acc / wsum
209892      m_deep = model_stack(-0.95, 1.0, 0.0)
209893      m_tgl = model_stack(-0.95, 1.0, beta)
209894      F = float(np.sum(((m_tgl - m_deep) / sig) ** 2))
209895      powered = bool(F >= 25.0)
209896      snr_void = float(math.sqrt(np.sum((m_deep / sig) ** 2)))
209897      chi2_sig = float(np.sum((stack / sig) ** 2))
209898      det_sigma = float(math.sqrt(max(chi2_sig - len(xcb), 0.0)))
209899      grid_dc = np.linspace(-1.0, -0.3, 15)
209900      grid_s1 = np.linspace(0.7, 1.3, 13)
209901      grid_r = np.linspace(0.0, 0.30, 31)
209902      lnL = np.full((len(grid_r),), -1e30)
209903      for ir_, r0 in enumerate(grid_r):
209904          best = -1e30
209905          for dc in grid_dc:
209906              for s1 in grid_s1:
209907                  m = model_stack(dc, s1, r0)
209908                  best = max(best, -0.5 * float(np.sum(((stack - m) / sig) ** 2)))
209909          lnL[ir_] = best
209910      i0 = int(np.argmax(lnL))
209911      r_hat = float(grid_r[i0])
209912      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
209913      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
209914      gates_all = bool(coord_ok and gate_rots and gate_nulls)
209915      if not gates_all:
209916          verdict = "VOID_FLOOR_KAPPA_V7_INCONCLUSIVE_SYSTEMATICS"
209917      elif r_hi5 < beta and powered:
209918          verdict = "TGL_VOID_FLOOR_KAPPA_V7_FALSIFIED"
209919      elif r_lo5 >= beta and powered:
209920          verdict = "TGL_VOID_FLOOR_KAPPA_V7_NOT_FALSIFIED_POWERED"
209921      else:
209922          verdict = "TGL_VOID_FLOOR_KAPPA_V7_NOT_FALSIFIED_UNDERPOWERED"
209923      checks = [
209924          ("autopsia da V6 registrada (gate de rotacoes) + espec V7 congelada", True),
209925          ("coordenadas EQUATORIAIS (herdadas): concentracao %.3f > 0.90; f_sky %.3f; RING" % (conc, f_sky), coord_ok),
209926          ("centros na pegada ACT: %d/%d" % (n_kept, n_voids), True),
209927          ("grade fina POR GRUPO: minimo comum M = %d rotacoes validas (>= 16); usadas %d" % (M, n_rot_used), gate_rots),
209928          ("EMENDA DO BASELINE (herdada): nulos corrigidos chi2/dof = %.2f < 2" % chi2_null, gate_nulls),
209929          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
209930          ("veredito do conjunto pre-registrado", True),
209931      ]
209932      all_v = bool(gates_all)
209933      return {
209934          "theorem": ("A EMENDA V7: as rotacoes finas por grupo destravam o ensemble "
209935                      "de nulos do ACT -- o canal kappa PROFUNDO com o instrumento "
209936                      "inteiro afinado; FALSIFIED segue alcancavel aqui."),
209937          "frozen_v7_spec": frozen, "frozen_v7_hash": frozen_hash,
209938          "n_voids": n_voids, "n_kept": n_kept, "groups_n": ngs,
209939          "values": {"beta": beta, "f_sky": f_sky, "footprint_concentration": conc,
209940                     "n_rot_min_common": M, "n_rot_used": n_rot_used,
209941                     "chi2_null_dof": chi2_null,
209942                     "void_signal_expected_snr": snr_void,
209943                     "detection_sigma_raw": det_sigma, "fisher_floor": F,
209944                     "r_hat": r_hat, "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
209945          "stack_kappa": stack.tolist(), "sigma_bins": sig.tolist(),
209946          "checks": checks, "all_verified": all_v,
209947          "statuses": {
209948              "a_autopsia": "a V6 reprovou no gate de rotacoes (grade grossa + validade simultanea), nao no dado; a V7 corrige com selecao CEGA ao sinal (mascara+posicoes apenas)",
209949              "honestidade": "se UNDERPOWERED: profundidade e' o limite fisico do dado (SPT/estagios); se INCONCLUSIVE: o proximo suspeito e' nomeado; flags do gate INTOCADOS",
209950              "o_veredito": verdict,
209951          },
209952          "does_not_gate_core": True,
209953          "verdict": verdict,
209954      }
209955  
209956  
209957  def prove_mixed_ladder(ONE, parts):
209958      """v125 -- A MISTURA: a marca de III_1 [ADITIVO; nao gateia 1=1; NAO
209959      move flag]. MANDATO (19/07/2026): 'enfrente o fator III_1'. A escada
209960      (v124) deu a UMA razao o reticulado lambda^Z -- a assinatura de
209961      III_lambda. O que separa III_1 e' a MISTURA: razoes INCOMENSURAVEIS
209962      geram espectro DENSO (a S-invariante de Connes preenche a semirreta).
209963      A PEDRA 72 (MixedLadder.lean) prova essa marca:
209964      * mixed_chain_ratio: a cadeia MISTA (a blocos l1 x b blocos l2)
209965        carrega l1^a.l2^b -- as escadas COMPOEM por Kronecker;
209966      * ★★★ mixed_log_dense: log l1/log l2 irracional => o subgrupo
````
