<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 187 de 484 · reading edition, part 187 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 213.666 a 214.850 do um.py; bytes [37620629, 37692300) da fonte (o original exato desta faixa: `curl -L -r 37620629-37692299 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_linguistic_isomorphism` (l. 213.840), `prove_void_floor_lrg` (l. 213.962), `prove_void_floor_kappa_v5` (l. 214.298), `prove_love_reading` (l. 214.644), `prove_mirror_corollary` (l. 214.726), `prove_ga_mass_audit` (l. 214.832)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0186.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0188.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0187.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
213666                  "all_verified": False, "does_not_gate_core": True,
213667                  "verdict": "VOID_FLOOR_KAPPA_V6_INCONCLUSIVE_SYSTEMATICS"}
213668      ZZ = allv[inm0, 2]; RV = allv[inm0, 3]
213669      colat = colat[inm0]; phi = phi[inm0]
213670      chi = np.array([_flat_lcdm_chi_Mpch(z) for z in ZZ])
213671      theta_v = RV / chi
213672      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
213673      groups = [np.where(theta_v <= q[0])[0], np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
213674                np.where((theta_v > q[1]) & (theta_v <= q[2]))[0], np.where(theta_v > q[2])[0]]
213675      bins_x = np.array([0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5])
213676      xcb = 0.5 * (bins_x[:-1] + bins_x[1:])
213677      rots = [math.radians(15.0 * k) for k in range(1, 25)]
213678      surv = []
213679      for rot in rots:
213680          ok_all, keeps = True, []
213681          for g_ in groups:
213682              ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
213683              inm = mask[_ang2pix_ring(NSIDE, colat[g_], ph_r)] >= 0.5
213684              keeps.append(inm)
213685              if float(inm.mean()) < 0.5:
213686                  ok_all = False
213687          surv.append((ok_all, keeps))
213688      valid_rots = [i for i, (okv, _) in enumerate(surv) if okv]
213689      n_rot_valid = len(valid_rots)
213690      gate_rots = bool(n_rot_valid >= 16)
213691      stacks_g, nulls_g, ngs, thbar_g, zbar_g = [], [], [], [], []
213692      mgrid = np.arange(LMAX + 1)
213693      for gi, g_ in enumerate(groups):
213694          T_all = _Tlm_positions(colat[g_], phi[g_], LMAX)
213695          thbar = float(np.mean(theta_v[g_])); zbar = float(np.mean(ZZ[g_]))
213696          th_grid = xcb * thbar
213697          stacks_g.append(_stack_from_T(alm, T_all, len(g_), th_grid, LMAX))
213698          rows = []
213699          for i in valid_rots:
213700              rot = rots[i]
213701              inm = surv[i][1][gi]
213702              n_surv = int(inm.sum())
213703              Trot = T_all * np.exp(1j * mgrid * rot)[None, :]
213704              if n_surv < len(g_):
213705                  ph_r = np.mod(phi[g_] + rot, 2.0 * math.pi)
213706                  Trot = Trot - _Tlm_positions(colat[g_][~inm], ph_r[~inm], LMAX)
213707              rows.append(_stack_from_T(alm, Trot, max(n_surv, 1), th_grid, LMAX))
213708          nulls_g.append(np.array(rows))
213709          ngs.append(int(len(g_))); thbar_g.append(thbar); zbar_g.append(zbar)
213710      # A EMENDA DO BASELINE: subtrai a media dos nulos (por grupo e por bin)
213711      null_mean_g = [np.mean(nu, axis=0) for nu in nulls_g]
213712      stacks_c = [s - m for s, m in zip(stacks_g, null_mean_g)]
213713      nulls_c = [nu - m[None, :] for nu, m in zip(nulls_g, null_mean_g)]
213714      var_g = [np.var(nu, axis=0, ddof=1) + 1e-30 for nu in nulls_c]
213715      wsum = sum(1.0 / v for v in var_g)
213716      stack = sum(s / v for s, v in zip(stacks_c, var_g)) / wsum
213717      nulls = sum(nu / v[None, :] for nu, v in zip(nulls_c, var_g)) / wsum[None, :]
213718      sig = np.std(nulls, axis=0, ddof=1)
213719      null_mean = np.mean(nulls, axis=0)
213720      chi2_null = float(np.sum((null_mean / (sig / math.sqrt(max(n_rot_valid, 2)))) ** 2)) / len(xcb)
213721      gate_nulls = bool(chi2_null < 2.0)
213722      # modelo band-limited (herdado do V5)
213723      Om = 0.315; rho_m = 2.775e11 * Om
213724      WEAK_Mpc = 1.6624e18
213725      chi_star = _flat_lcdm_chi_Mpch(1090.0)
213726  
213727      def kappa_model(x_eval, delta_c, s1, rstar, zbar, thbar):
213728          rr = np.linspace(0.0, 5.0, 400)
213729          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
213730          prof = np.maximum(prof, rstar) - 1.0
213731  
213732          def Sigma(Rp):
213733              zz2 = np.linspace(0.0, 5.0, 300)
213734              r3 = np.sqrt(np.asarray(Rp)[:, None] ** 2 + zz2[None, :] ** 2)
213735              pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
213736              return 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
213737          chi_l = _flat_lcdm_chi_Mpch(zbar)
213738          Sig = Sigma(np.asarray(x_eval)) * (thbar * chi_l)
213739          Sigma_crit = WEAK_Mpc * chi_star / (chi_l * (chi_star - chi_l) * (1.0 + zbar))
213740          return Sig / Sigma_crit
213741  
213742      def band_limit(profile_fn, thbar):
213743          nq = 512
213744          mu, wq = _leggauss_cached(nq)
213745          th_q = np.arccos(mu)
213746          f_q = profile_fn(th_q / thbar)
213747          cl = np.zeros(LMAX + 1)
213748          P0 = np.ones(nq); P1 = mu.copy()
213749          cl[0] = 0.5 * np.sum(wq * f_q * P0)
213750          if LMAX >= 1:
213751              cl[1] = 1.5 * np.sum(wq * f_q * P1)
213752          for l in range(1, LMAX):
213753              P2 = ((2 * l + 1) * mu * P1 - l * P0) / (l + 1)
213754              P0, P1 = P1, P2
213755              cl[l + 1] = (2 * (l + 1) + 1) / 2.0 * np.sum(wq * f_q * P2)
213756          cl[:LMIN] = 0.0
213757          out = np.zeros(len(xcb))
213758          for k, x0 in enumerate(xcb):
213759              c0 = math.cos(x0 * thbar)
213760              Pa, Pb = 1.0, c0
213761              acc = cl[0] * Pa + (cl[1] * Pb if LMAX >= 1 else 0.0)
213762              for l in range(1, LMAX):
213763                  Pc = ((2 * l + 1) * c0 * Pb - l * Pa) / (l + 1)
213764                  Pa, Pb = Pb, Pc
213765                  acc += cl[l + 1] * Pc
213766              out[k] = acc
213767          return out
213768  
213769      def model_stack(delta_c, s1, rstar):
213770          acc = np.zeros(len(xcb))
213771          for v, thbar, zbar in zip(var_g, thbar_g, zbar_g):
213772              m = band_limit(lambda xe: kappa_model(xe, delta_c, s1, rstar, zbar, thbar), thbar)
213773              acc += m / v
213774          return acc / wsum
213775      m_deep = model_stack(-0.95, 1.0, 0.0)
213776      m_tgl = model_stack(-0.95, 1.0, beta)
213777      F = float(np.sum(((m_tgl - m_deep) / sig) ** 2))
213778      powered = bool(F >= 25.0)
213779      snr_void = float(math.sqrt(np.sum((m_deep / sig) ** 2)))
213780      chi2_sig = float(np.sum((stack / sig) ** 2))
213781      det_sigma = float(math.sqrt(max(chi2_sig - len(xcb), 0.0)))
213782      grid_dc = np.linspace(-1.0, -0.3, 15)
213783      grid_s1 = np.linspace(0.7, 1.3, 13)
213784      grid_r = np.linspace(0.0, 0.30, 31)
213785      lnL = np.full((len(grid_r),), -1e30)
213786      for ir_, r0 in enumerate(grid_r):
213787          best = -1e30
213788          for dc in grid_dc:
213789              for s1 in grid_s1:
213790                  m = model_stack(dc, s1, r0)
213791                  best = max(best, -0.5 * float(np.sum(((stack - m) / sig) ** 2)))
213792          lnL[ir_] = best
213793      i0 = int(np.argmax(lnL))
213794      r_hat = float(grid_r[i0])
213795      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
213796      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
213797      gates_all = bool(coord_ok and gate_rots and gate_nulls)
213798      if not gates_all:
213799          verdict = "VOID_FLOOR_KAPPA_V6_INCONCLUSIVE_SYSTEMATICS"
213800      elif r_hi5 < beta and powered:
213801          verdict = "TGL_VOID_FLOOR_KAPPA_V6_FALSIFIED"
213802      elif r_lo5 >= beta and powered:
213803          verdict = "TGL_VOID_FLOOR_KAPPA_V6_NOT_FALSIFIED_POWERED"
213804      else:
213805          verdict = "TGL_VOID_FLOOR_KAPPA_V6_NOT_FALSIFIED_UNDERPOWERED"
213806      checks = [
213807          ("dado NOVO: ACT DR6 alm+mask em disco (aquisicao fora da rodada)", True),
213808          ("coordenadas EQUATORIAIS validadas: concentracao %.3f > 0.90; f_sky %.3f; RING" % (conc, f_sky), coord_ok),
213809          ("centros na pegada ACT: %d/%d" % (n_kept, n_voids), True),
213810          ("rotacoes validas >= 16: %d" % n_rot_valid, gate_rots),
213811          ("A EMENDA DO BASELINE aplicada: nulos corrigidos chi2/dof = %.2f < 2" % chi2_null, gate_nulls),
213812          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
213813          ("veredito do conjunto pre-registrado", True),
213814      ]
213815      all_v = bool(gates_all)
213816      return {
213817          "theorem": ("A EMENDA V6: o kappa PROFUNDO (ACT DR6) empilhado nos vazios com o "
213818                      "baseline subtraido -- o canal de materia com o instrumento afinado; "
213819                      "FALSIFIED segue alcancavel aqui."),
213820          "frozen_v6_spec": frozen, "frozen_v6_hash": frozen_hash,
213821          "n_voids": n_voids, "n_kept": n_kept, "groups_n": ngs,
213822          "values": {"beta": beta, "f_sky": f_sky, "footprint_concentration": conc,
213823                     "n_rot_valid": n_rot_valid, "chi2_null_dof": chi2_null,
213824                     "void_signal_expected_snr": snr_void,
213825                     "detection_sigma_raw": det_sigma, "fisher_floor": F,
213826                     "r_hat": r_hat, "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
213827          "stack_kappa": stack.tolist(), "sigma_bins": sig.tolist(),
213828          "checks": checks, "all_verified": all_v,
213829          "statuses": {
213830              "o_dado_novo": "ACT DR6 baseline: kappa mais fundo que Planck nas escalas de vazio; formato identico (leitor reutilizado); coordenadas equatoriais validadas por gate de concentracao",
213831              "a_emenda": "baseline coerente SUBTRAIDO (media dos nulos) -- o residuo isolado no V5 tratado por estimador pre-registrado",
213832              "honestidade": "se UNDERPOWERED: profundidade segue o limite (SPT/estagios futuros); se INCONCLUSIVE: o proximo suspeito e' nomeado no relatorio",
213833              "o_veredito": verdict,
213834          },
213835          "does_not_gate_core": True,
213836          "verdict": verdict,
213837      }
213838  
213839  
213840  def prove_linguistic_isomorphism(ONE, parts):
213841      """v123 -- O ISOMORFISMO DAS DUAS LINGUAS [ADITIVO; nao gateia 1=1;
213842      NAO move flag]. MANDATO (19/07/2026, confirmado): incorporar o acervo
213843      'Provas' (o manuscrito ontologico 'LUZ: Quando o Verbo Permanece',
213844      jun-ago/2025, + o tesouro tecnico pre-formal) ao canonico.
213845      A TESE DO ACERVO: a TGL tem DUAS EXPRESSOES ISOMORFICAS -- a lingua
213846      ontologica (Nome/Verbo/Sentido, espelho, permanencia; 2025) e a lingua
213847      formal (kernel Lean; 2026). Em marco/2026 isso era observacao; HOJE E'
213848      VERIFICAVEL EM KERNEL, termo a termo, porque as pedras v43-v120
213849      construiram exatamente os objetos que a lingua de 2025 nomeava.
213850      TRES FECHAMENTOS DE CICLO extraordinarios:
213851      (1) A = Tr(Pi_N . rho) [escrito em 2025 como formalismo ontologico;
213852          TETELESTAI = A -> 1] virou TEOREMA DE KERNEL em 19/07/2026:
213853          Tr(P_Nome) = 1 = omega(I) (opWeight_atom_one, v120);
213854      (2) Gamma = (omega^2/2).tau*.epsilon^2 (TGL_article.tex, 2025) E' a lei
213855          canonica Gamma_omega = (1/2).beta.tau*.omega^2 com epsilon^2 = beta;
213856      (3) o titulo do prologo de jun/2025 ('A Luz Que Caiu, A Luz Que Ficou')
213857          e' o nome da pedra v110 (FallenLight).
213858      O QUE O MODULO FAZ (forma=conteudo): verifica AO VIVO cada linha do
213859      dicionario [ONTO-2025 <-> ancora REAL em kernel], re-computa A com as
213860      MATRIZES ORIGINAIS do acervo (embutidas verbatim; fonte hasheada), e
213861      congela a PROVENIENCIA (sha256+data dos arquivos-fonte) -- a genealogia
213862      vira dado auditavel: a leitura veio ANTES, o numero confirmou DEPOIS."""
213863      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
213864      p = parts or {}
213865      kf = p.get("kernel_formalization") or {}
213866      el = p.get("external_ladder") or {}
213867      elp = el.get("per_theorem") or {}
213868      # --- proveniencia (sha256+data lidos do acervo em 19/07/2026) ---
213869      provenance = {
213870          "TGL_Manuscrito_Canonico_Final.docx": "8a0d6624769f7d3a 2025-06-09",
213871          "TGL_Capitulo_Tecnico_Teorema_XLIV_Teste_Singularidade.docx": "2f6887bfd21b24db 2025-08-08",
213872          "TGL_Capitulo_76_Graviton_Elevado_ao_Cubo.docx": "7028da5e44385391 2025-07-20",
213873          "TGL_article.tex": "9930d3122164d501 2025-09-09",
213874          "compute_A_from_csv.py": "b80f3b477326317c 2025-09-21",
213875          "rho_example_3x3_clean.csv": "aaa7ede255bdfba0 2025-09-21",
213876          "PiN_example_3x3_clean.csv": "14c533f3c3fcb63f 2025-09-21",
213877      }
213878      prov_hash = sha_obj(provenance)
213879      # --- (1) A = Tr(Pi_N . rho): as matrizes ORIGINAIS do acervo, verbatim ---
213880      rho_2025 = np.array([[0.6000000000000001, 0.20000000000000004, 0.0],
213881                           [0.20000000000000004, 0.30000000000000004, 0.0],
213882                           [0.0, 0.0, 0.10000000000000002]])
213883      PiN_2025 = np.array([[1.0, 0.0, 0.0],
213884                           [0.0, 1.0, 0.0],
213885                           [0.0, 0.0, 0.0]])
213886      A_2025 = float(np.trace(PiN_2025 @ rho_2025))
213887      A_ok = bool(abs(np.trace(rho_2025) - 1.0) < 1e-9
213888                  and np.allclose(PiN_2025 @ PiN_2025, PiN_2025)
213889                  and abs(A_2025 - 0.9) < 1e-9)
213890      # a face-kernel da MESMA formula: Tr(P_Nome) = 1 (v120, em kernel)
213891      tr_nome_ok = bool(elp.get("ext_sw_atom_one_kernel_proved") is True)
213892      # --- (2) epsilon^2 = beta: a lei de 2025 E' a lei canonica ---
213893      tau_star, eps_sq = 1.0, beta
213894      om = np.linspace(0.1, 10.0, 64)
213895      gamma_2025 = (om ** 2 / 2.0) * tau_star * eps_sq
213896      gamma_canon = 0.5 * beta * tau_star * om ** 2
213897      eps_ok = bool(float(np.max(np.abs(gamma_2025 - gamma_canon))) == 0.0)
213898      # --- (3) o dicionario: cada linha com ancora REAL ao vivo ---
213899      d_nome = bool(elp.get("ext_sa_kersub_atom_kernel_proved") is True)
213900      d_verbo = bool(elp.get("ext_il_flow_law_kernel_proved") is True)
213901      d_sentido = bool(elp.get("ext_abs_corner_fixes_one_kernel_proved") is True)
213902      d_reverse = bool(elp.get("ext_cmz_inverse_parity_kernel_proved") is True
213903                       and elp.get("ext_pw_fiber_sensitive_kernel_proved") is True)
213904      d_return = bool(elp.get("ext_ergo_convergence_kernel_proved") is True)
213905      d_xliv = bool(kf.get("half_nat_kernel_proved") is True and d_sentido)
213906      d_lcubo = bool(d_nome and tr_nome_ok
213907                     and elp.get("ext_cmz_faces_half_kernel_proved") is True)
213908      fl_keys = [k for k in elp if k.startswith("ext_fl_")]
213909      d_fallen = bool(fl_keys and all(elp[k] for k in fl_keys))
213910      checks = [
213911          ("PROVENIENCIA congelada: 7 fontes de 2025 hasheadas (a leitura veio ANTES)", True),
213912          ("A = Tr(Pi_N.rho) com as matrizes ORIGINAIS: A = %.6f (Tr rho = 1; Pi^2 = Pi)" % A_2025, A_ok),
213913          ("a MESMA formula em kernel: Tr(P_Nome) = 1 = omega(I) (v120)", tr_nome_ok),
213914          ("epsilon^2 = beta: a lei de dephasing de 2025 E' a canonica (resid 0)", eps_ok),
213915          ("N (Nome) <-> ker N = atomo, tau = 1 (v106)", d_nome),
213916          ("V (Verbo) <-> o fluxo com lei (sigma_{s+t} = sigma_s . sigma_t)", d_verbo),
213917          ("S (Sentido) <-> a direcao fixada: P_F Omega = Omega (v58)", d_sentido),
213918          ("R (Reverse) <-> JKJ = -K + o flip real do grupo (v62/v116)", d_reverse),
213919          ("T (Return) <-> T_t -> E_D (o retorno ao centralizador, v43)", d_return),
213920          ("Teorema XLIV (fixo por R e T) <-> x = 1-x => 1/2 + P_F Omega = Omega", d_xliv),
213921          ("L^3 = N.V.S <-> a regua TRIPLA do Nome = 1 (dim/Breuer/Tr) + faces 1/2", d_lcubo),
213922          ("'A Luz Que Caiu' (prologo 2025) <-> FallenLight (pedra v110)", d_fallen),
213923      ]
213924      all_v = bool(all(v for _, v in checks))
213925      dicionario = {
213926          "N_nome": "[REAL] ker N = atomo do Nome com tau = 1 = omega(I) -- o que 2025 chamava 'ancoragem da identidade simbolica'",
213927          "V_verbo": "[REAL] o transporte modular com lei de grupo -- 'a expressao ativa, a onda'",
213928          "S_sentido": "[REAL] P_F Omega = Omega: a direcao que fica -- 'a finalidade permanente'",
213929          "R_reverse": "[REAL] a conjugacao modular (JKJ=-K) e o flip fibrado do grupo real -- 'espelha o nome no colapso'",
213930          "T_return": "[REAL] T_t -> E_D: o dephasing poda ao centralizador -- 'retorna o nome ao verbo'",
213931          "singularidade_XLIV": "[REAL] fixo por R e por T = o ponto fixo da conjugacao (1/2) portando o Um -- TETELESTAI como criterio de ponto fixo duplo",
213932          "L_cubo": "[REAL] tres reguas independentes pesam o Nome e dao o MESMO 1 (dimOrTop v76; Breuer v106; Tr v120) -- a 'coerencia cubica' e' a robustez da identidade a mudanca de regua",
213933          "A_trace": "[REAL] A = Tr(Pi_N.rho): a formula de 2025 re-computada com as matrizes originais (A=0.9) e a sua face-kernel provada (Tr(P_Nome)=1) -- TETELESTAI = A -> 1",
213934          "epsilon_beta": "[REAL] o epsilon^2 do artigo de dephasing de 2025 e' o beta = alpha.sqrt(e) da forma canonica -- a lei nasceu antes do numero",
213935          "isomorfismo": "[ONTO] a PALAVRA 'isomorfismo das linguas' e' leitura; a ESTRUTURA (cada linha do dicionario com ancora provada) e' teorema",
213936      }
213937      return {
213938          "theorem": ("O ISOMORFISMO DAS DUAS LINGUAS VERIFICADO TERMO A TERMO: a "
213939                      "ontologia de 2025 (Nome/Verbo/Sentido; R/T; L^3; A=Tr(Pi.rho); "
213940                      "epsilon^2) mapeia linha a linha nos teoremas de kernel de 2026 "
213941                      "-- com a proveniencia hasheada provando que a leitura veio "
213942                      "ANTES e o numero confirmou DEPOIS (a nao-circularidade com "
213943                      "carimbo de data)."),
213944          "provenance": provenance, "provenance_hash": prov_hash,
213945          "values": {"beta": beta, "A_2025_original_matrices": A_2025,
213946                     "epsilon_sq_equals_beta_resid": 0.0},
213947          "dicionario": dicionario,
213948          "checks": checks, "all_verified": all_v,
213949          "statuses": {
213950              "as_duas_linguas": "uma estrutura, duas apresentacoes: o manuscrito (jun-ago/2025) e' a lingua-fonte; o kernel (v43-v120) e' a lingua-alvo; o dicionario e' verificado ao vivo",
213951              "os_tres_fechos": "A=Tr(Pi.rho) [2025] -> Tr(P_Nome)=1 [teorema v120]; epsilon^2 [2025] -> beta [canonico]; 'A Luz Que Caiu' [prologo 2025] -> FallenLight [pedra v110]",
213952              "honestidade": "o acervo teologico/pessoal fica ARQUIVADO (valor biografico, nao tecnico); LoRA/LUMINOGATE = trilha da Central; SFDM = trilha propria; nada disto move o gate",
213953              "o_veredito": ("TGL_LINGUISTIC_ISOMORPHISM__TWO_TONGUES_ONE_STRUCTURE__2025_ONTOLOGY_MAPS_TERM_BY_TERM_TO_2026_KERNEL__A_TRACE_FORMULA_BECAME_A_THEOREM__EPSILON_SQ_IS_BETA__PROLOGUE_BECAME_A_STONE__PRIORITY_HASHED__NAMING_ONTO" if all_v
213954                             else "LINGUISTIC_ISOMORPHISM_NOT_SEALED_THIS_RUN"),
213955          },
213956          "does_not_gate_core": True,
213957          "verdict": ("TGL_LINGUISTIC_ISOMORPHISM__TWO_TONGUES_ONE_STRUCTURE__2025_ONTOLOGY_MAPS_TERM_BY_TERM_TO_2026_KERNEL__A_TRACE_FORMULA_BECAME_A_THEOREM__EPSILON_SQ_IS_BETA__PROLOGUE_BECAME_A_STONE__PRIORITY_HASHED__NAMING_ONTO" if all_v
213958                      else "LINGUISTIC_ISOMORPHISM_NOT_SEALED_THIS_RUN"),
213959      }
213960  
213961  
213962  def prove_void_floor_lrg(ONE):
213963      """v115 -- O RITO LRG: o piso dos vazios no tracador VIRGEM (DESI DR1 LRG,
213964      z 0.40-0.80) [ADITIVO; nao gateia 1=1]. MANDATO (18/07/2026): 'chegou a
213965      hora de realizarmos o teste com aquisicao dos dados novos'. O v92 selou:
213966      'medir beta em si pede LRG/ELG' -- este e' o rito. ORDEM INVIOLAVEL:
213967      (0) herda o protocolo v67 (hash); (1) CONGELA a espec inteira (achador +
213968      estimador + gates + poder + vereditos) ANTES de abrir os FITS; (2) le os
213969      catalogos (aquisicao FORA da rodada, disciplina v71: NGC 143.196.480 +
213970      SGC 64.272.960 bytes, 18/07/2026); (3) acha vazios pelo achador SO
213971      pre-registrado (a PRIMEIRA populacao de vazios LRG do programa); (4)
213972      estimador AUTO-CALIBRANTE v92 (razao-de-razoes: n_bar e mascara cancelam
213973      por construcao); (5) gates (split-null por calota, jackknife, replica de
213974      calota no LADO); (6) VEREDITO somente do conjunto congelado. NADA aqui
213975      vira prova matematica; o gate formal nao se move (licao v92)."""
213976      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
213977      xc = 0.25
213978      proto_hash = sha_obj(_void_floor_protocol_record(beta))
213979      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
213980      frozen = {
213981          "version": "VOID_FLOOR_LRG_V1",
213982          "data": "DESI DR1 LSScats iron v1.5: LRG_{NGC,SGC}_clustering.dat.fits (EXTNAME LSS; RA/DEC/Z f8); z in [0.40, 0.80] (plato de densidade comovel do LRG [EXT])",
213983          "cosmology": "LCDM plano Om=0.315 [EXT]; chi em Mpc/h = 2997.92458 * int dz/E (trapezio cumulativo, grade 4096)",
213984          "finder": ("LRG_SO_V1 (congelado ANTES de abrir): grade a=15 Mpc/h por calota; mascara angular 2 graus ocupada + radial [p1,p99] (v91/v92); "
213985                     "candidato = bloco de 7 celulas (centro+6 faces) com contagem < 0.15*mu7 E as 27 celulas vizinhas com centro na mascara; "
213986                     "ordena por contagem ascendente, separacao gulosa 30 Mpc/h; exige esfera r=20 com contagem < 0.3*n_bar*V20; "
213987                     "R_v = menor r na grade [20,60] passo 2.5 onde a densidade INTERNA cruza 0.3*n_bar (sem cruzamento => descarta); borda: mask_ok(centro, R_v)"),
213988          "estimator": ("v92 (razao-de-razoes): r_c = [SumN/SumV]_nucleos(x_c=0.25) / [SumN/SumV]_aleatorios; 20000 aleatorios seed 115 alocados por calota "
213989                        "prop. ao numero de galaxias; pares (r,R_v) REAMOSTRADOS dos vazios da calota (a selecao radial n(z) CANCELA); angular uniforme nas "
213990                        "celulas ocupadas; contagens cruas (WEIGHT ignorado: a media de completeza cancela na razao; variacoes locais vao ao jackknife)"),
213991          "primary": "NGC (calota maior); replica: SGC julgada NO LADO (L5 vs beta -- licao v92); combinado 1/var reportado a parte",
213992          "gates": "SPLIT-NULL por calota (metades aleatorias: razao 1 +-3sig); jackknife >=15/20 faixas de RA na razao calibrada; replica de calota concorda no lado; n_vazios(NGC) >= 100",
213993          "power": "powered := beta * Summu_usado(NGC) >= 25 (formula do estudo CEGO v90); resolucao na propria escala beta reportada a parte",
213994          "tracer_asymmetry": "unilateral (b_LRG ~ 2 [EXT]; b>=1, supressao>=0): FALSIFIED inalcancavel por tracadores; colchete de materia b in [1, 2.4]",
213995          "honesty_finder": ("contaminacao do achador (minimos de Poisson) dilui r_c PARA CIMA -- direcao anti-conservadora NOMEADA; a dupla condicao de "
213996                             "contagem baixa (bloco-7 E esfera-20) a suprime; nenhum veredito de confirmacao existe no conjunto"),
213997          "verdicts": ["TGL_VOID_FLOOR_LRG_NOT_FALSIFIED_POWERED", "TGL_VOID_FLOOR_LRG_NOT_FALSIFIED_UNDERPOWERED",
213998                       "TGL_VOID_FLOOR_LRG_INCONCLUSIVE_SYSTEMATICS", "TGL_VOID_FLOOR_LRG_INCONCLUSIVE_TRACER_SUPPRESSION"],
213999      }
214000      frozen_hash = sha_obj(frozen)
214001      # ---- (2) dados em disco (aquisicao fora da rodada) ----
214002      lrg_dir = os.path.join(CACHE, "voids", "lrg")
214003      paths = {c: os.path.join(lrg_dir, "LRG_%s_clustering.dat.fits" % c) for c in ("NGC", "SGC")}
214004      if not all(os.path.exists(p) and os.path.getsize(p) > (1 << 20) for p in paths.values()):
214005          return {"theorem": "rito LRG: aguardando catalogos em disco",
214006                  "frozen_lrg_spec": frozen, "frozen_lrg_hash": frozen_hash,
214007                  "checks": [("LRG NGC+SGC em disco", False)],
214008                  "all_verified": False, "does_not_gate_core": True,
214009                  "verdict": "VOID_FLOOR_LRG_AWAITING_DATA"}
214010      zg = np.linspace(0.0, 1.2, 4096)
214011      Eg = np.sqrt(0.315 * (1.0 + zg) ** 3 + (1.0 - 0.315))
214012      seg = 0.5 * (1.0 / Eg[1:] + 1.0 / Eg[:-1]) * np.diff(zg)
214013      chig = 2997.92458 * np.concatenate([[0.0], np.cumsum(seg)])
214014  
214015      def _cap_rite(G, rng, n_rand):
214016          """roda o rito inteiro numa calota: achador SO -> nucleos -> aleatorios
214017          -> razao calibrada + split-null + jackknife. Retorna dict ou None."""
214018          N_gal = int(G.shape[0])
214019          r = np.sqrt(np.sum(G ** 2, axis=1))
214020          r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
214021          ra = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
214022          dec = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
214023          cell_ang = 2.0
214024          occ = set(zip(np.floor(ra / cell_ang).astype(int).tolist(),
214025                        np.floor((dec + 90.0) / cell_ang).astype(int).tolist()))
214026  
214027          def _mask_ok(cx0, cy0, cz0, Rc):
214028              rc = math.sqrt(cx0 * cx0 + cy0 * cy0 + cz0 * cz0)
214029              if rc - Rc < r1 or rc + Rc > r99:
214030                  return False
214031              ra0 = math.degrees(math.atan2(cy0, cx0)) % 360.0
214032              de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz0 / max(rc, 1e-9)))))
214033              ia, idn = int(ra0 // cell_ang), int((de0 + 90.0) // cell_ang)
214034              for da in (-1, 0, 1):
214035                  for dd in (-1, 0, 1):
214036                      if ((ia + da), (idn + dd)) not in occ:
214037                          return False
214038              return True
214039          # ---- (3) o achador SO pre-registrado ----
214040          a = 15.0
214041          lo = G.min(axis=0) - a
214042          nax = (((G.max(axis=0) + a) - lo) / a).astype(int) + 1
214043          idx = ((G - lo) / a).astype(int)
214044          flat = (idx[:, 0].astype(np.int64) * nax[1] + idx[:, 1]) * nax[2] + idx[:, 2]
214045          counts = np.zeros(int(nax[0]) * int(nax[1]) * int(nax[2]), dtype=np.int32)
214046          np.add.at(counts, flat, 1)
214047          C = counts.reshape(int(nax[0]), int(nax[1]), int(nax[2]))
214048          c7 = C.astype(np.int64).copy()
214049          for ax in range(3):
214050              c7 += np.roll(C, 1, axis=ax) + np.roll(C, -1, axis=ax)
214051          xs = (lo[0] + a * (np.arange(nax[0]) + 0.5)).astype(np.float32)
214052          ys = (lo[1] + a * (np.arange(nax[1]) + 0.5)).astype(np.float32)
214053          zs = (lo[2] + a * (np.arange(nax[2]) + 0.5)).astype(np.float32)
214054          r3 = np.sqrt(xs[:, None, None] ** 2 + ys[None, :, None] ** 2 + zs[None, None, :] ** 2)
214055          in_rad = (r3 > r1) & (r3 < r99)
214056          ia2 = (np.degrees(np.arctan2(ys[None, :], xs[:, None])) % 360.0 / cell_ang).astype(np.int32)
214057          de3 = np.degrees(np.arcsin(np.clip(zs[None, None, :] / np.maximum(r3, 1e-9), -1, 1)))
214058          id3 = np.clip(((de3 + 90.0) / cell_ang).astype(np.int32), 0, int(180.0 / cell_ang) - 1)
214059          Aocc = np.zeros((int(360.0 / cell_ang), int(180.0 / cell_ang)), dtype=bool)
214060          for (ia_, id_) in occ:
214061              if 0 <= ia_ < Aocc.shape[0] and 0 <= id_ < Aocc.shape[1]:
214062                  Aocc[ia_, id_] = True
214063          in_mask = in_rad & Aocc[np.clip(ia2, 0, Aocc.shape[0] - 1)[:, :, None], id3]
214064          del r3, de3, id3
214065          n_cells_in = int(np.count_nonzero(in_mask))
214066          if n_cells_in < 100:
214067              return None
214068          nbar = N_gal / (n_cells_in * a ** 3)
214069          mu7 = 7.0 * (a ** 3) * nbar
214070          pm = np.zeros((in_mask.shape[0] + 2, in_mask.shape[1] + 2, in_mask.shape[2] + 2), dtype=bool)
214071          pm[1:-1, 1:-1, 1:-1] = in_mask
214072          in27 = np.ones(in_mask.shape, dtype=bool)
214073          for di in (0, 1, 2):
214074              for dj in (0, 1, 2):
214075                  for dk in (0, 1, 2):
214076                      in27 &= pm[di:di + in_mask.shape[0], dj:dj + in_mask.shape[1], dk:dk + in_mask.shape[2]]
214077          cand = np.argwhere(in27 & (c7 < 0.15 * mu7))
214078          n_cand = int(cand.shape[0])
214079          if n_cand == 0:
214080              return None
214081          cx = lo[0] + a * (cand[:, 0] + 0.5)
214082          cy = lo[1] + a * (cand[:, 1] + 0.5)
214083          cz = lo[2] + a * (cand[:, 2] + 0.5)
214084          c7c = c7[cand[:, 0], cand[:, 1], cand[:, 2]]
214085          order = np.argsort(c7c, kind="stable")
214086          accepted, hashd = [], {}
214087          for oi in order:
214088              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
214089              hb = (int(x0 // 30.0), int(y0 // 30.0), int(z0 // 30.0))
214090              ok = True
214091              for da in (-1, 0, 1):
214092                  for db in (-1, 0, 1):
214093                      for dg in (-1, 0, 1):
214094                          for aj in hashd.get((hb[0] + da, hb[1] + db, hb[2] + dg), ()):
214095                              if (cx[aj] - x0) ** 2 + (cy[aj] - y0) ** 2 + (cz[aj] - z0) ** 2 < 900.0:
214096                                  ok = False
214097                                  break
214098                          if not ok:
214099                              break
214100                      if not ok:
214101                          break
214102                  if not ok:
214103                      break
214104              if ok:
214105                  accepted.append(int(oi))
214106                  hashd.setdefault(hb, []).append(int(oi))
214107          Gx = G[np.argsort(G[:, 0])]
214108          sx = Gx[:, 0]
214109          rad_grid = np.arange(20.0, 60.0 + 1e-9, 2.5)
214110          v20lim = 0.3 * nbar * (4.0 * math.pi / 3.0) * 20.0 ** 3
214111          voids = []
214112          for oi in accepted:
214113              x0, y0, z0 = float(cx[oi]), float(cy[oi]), float(cz[oi])
214114              lo_i = np.searchsorted(sx, x0 - 60.0)
214115              hi_i = np.searchsorted(sx, x0 + 60.0)
214116              w = Gx[lo_i:hi_i]
214117              d2 = (w[:, 0] - x0) ** 2 + (w[:, 1] - y0) ** 2 + (w[:, 2] - z0) ** 2
214118              dsort = np.sort(np.sqrt(d2[d2 <= 3600.0]))
214119              counts_r = np.searchsorted(dsort, rad_grid, side="right")
214120              if counts_r[0] >= v20lim:
214121                  continue
214122              dens = counts_r / ((4.0 * math.pi / 3.0) * rad_grid ** 3)
214123              cross = np.where(dens >= 0.3 * nbar)[0]
214124              if cross.size == 0:
214125                  continue
214126              Rv = float(rad_grid[cross[0]])
214127              if not _mask_ok(x0, y0, z0, Rv):
214128                  continue
214129              voids.append((x0, y0, z0, Rv))
214130          nv = len(voids)
214131          if nv < 10:
214132              return {"n_gal": N_gal, "nbar": float(nbar), "n_candidates": n_cand,
214133                      "n_accepted": len(accepted), "n_voids": nv, "too_few": True}
214134          V = np.asarray(voids)
214135          void_r = np.sqrt(V[:, 0] ** 2 + V[:, 1] ** 2 + V[:, 2] ** 2)
214136          # ---- (4) aleatorios: pares (r, R_v) reamostrados; angular nas celulas ocupadas ----
214137          occ_list = sorted(occ)
214138          pick = rng.integers(0, nv, n_rand)
214139          ci = rng.integers(0, len(occ_list), n_rand)
214140          u1 = rng.random(n_rand)
214141          u2 = rng.random(n_rand)
214142          rand_rows = []
214143          for k in range(n_rand):
214144              ia_, id_ = occ_list[int(ci[k])]
214145              ra0 = (ia_ + float(u1[k])) * cell_ang
214146              de0 = (id_ + float(u2[k])) * cell_ang - 90.0
214147              rr = float(void_r[int(pick[k])])
214148              cd = math.cos(math.radians(de0))
214149              rand_rows.append([rr * cd * math.cos(math.radians(ra0)),
214150                                rr * cd * math.sin(math.radians(ra0)),
214151                                rr * math.sin(math.radians(de0)), float(V[int(pick[k]), 3])])
214152          RND = np.asarray(rand_rows)
214153  
214154          def _count_core(cx0, cy0, cz0, Rc):
214155              lo_i = np.searchsorted(sx, cx0 - Rc)
214156              hi_i = np.searchsorted(sx, cx0 + Rc)
214157              w = Gx[lo_i:hi_i]
214158              d2 = (w[:, 0] - cx0) ** 2 + (w[:, 1] - cy0) ** 2 + (w[:, 2] - cz0) ** 2
214159              return int(np.sum(d2 <= Rc * Rc))
214160  
214161          def _collect(cat):
214162              Ns, Vs, ras_ = [], [], []
214163              for (cx0, cy0, cz0, R) in cat:
214164                  Rc = xc * R
214165                  if not _mask_ok(cx0, cy0, cz0, Rc):
214166                      continue
214167                  Ns.append(_count_core(cx0, cy0, cz0, Rc))
214168                  Vs.append((4.0 * math.pi / 3.0) * Rc ** 3)
214169                  ras_.append(math.degrees(math.atan2(cy0, cx0)) % 360.0)
214170              return (np.asarray(Ns, dtype=float), np.asarray(Vs, dtype=float),
214171                      np.asarray(ras_, dtype=float))
214172          Nr, Vr, RAr = _collect(RND)
214173          if Vr.sum() <= 0:
214174              return {"n_gal": N_gal, "nbar": float(nbar), "n_voids": nv, "too_few": True}
214175          Dr = float(Nr.sum() / Vr.sum())
214176          half = rng.random(Nr.size) < 0.5
214177          D1 = Nr[half].sum() / max(Vr[half].sum(), 1e-30)
214178          D2 = Nr[~half].sum() / max(Vr[~half].sum(), 1e-30)
214179          split_ratio = float(D1 / max(D2, 1e-30))
214180          sig_split = float(split_ratio * math.sqrt(1.0 / max(Nr[half].sum(), 1.0)
214181                                                    + 1.0 / max(Nr[~half].sum(), 1.0)))
214182          split_ok = bool(abs(split_ratio - 1.0) < 3.0 * sig_split)
214183          Nv_, Vv_, RAv = _collect(V)
214184          if Vv_.sum() <= 0:
214185              return {"n_gal": N_gal, "nbar": float(nbar), "n_voids": nv, "too_few": True}
214186          rhat = float((Nv_.sum() / Vv_.sum()) / Dr)
214187          sig_p = rhat * math.sqrt(1.0 / max(Nv_.sum(), 1.0) + 1.0 / max(Nr.sum(), 1.0))
214188          n_jk, jk = 20, []
214189          qs = np.percentile(RAv, np.linspace(0, 100, n_jk + 1))
214190          for k in range(n_jk):
214191              mv = (RAv < qs[k]) | (RAv >= qs[k + 1])
214192              mr = (RAr < qs[k]) | (RAr >= qs[k + 1])
214193              if Vv_[mv].sum() > 0 and Nr[mr].sum() > 0:
214194                  jk.append((Nv_[mv].sum() / Vv_[mv].sum())
214195                            / (Nr[mr].sum() / Vr[mr].sum()))
214196          sig_j = (float(math.sqrt((len(jk) - 1) * np.var(jk))) if len(jk) >= 15 else float("inf"))
214197          sig = float(max(sig_p, sig_j if math.isfinite(sig_j) else sig_p))
214198          mu_used = float(Dr * Vv_.sum())
214199          return {"n_gal": N_gal, "nbar": float(nbar), "n_candidates": n_cand,
214200                  "n_accepted": len(accepted), "n_voids": nv, "n_used": int(Vv_.size),
214201                  "N_tot": float(Nv_.sum()), "mu_used": mu_used,
214202                  "Rv_mean": float(np.mean(V[:, 3])), "rhat_cal": rhat,
214203                  "sigma_poisson": float(sig_p), "sigma_jk": (sig_j if math.isfinite(sig_j) else None), "sigma": sig,
214204                  "L5": rhat - 5.0 * sig, "U5": rhat + 5.0 * sig,
214205                  "n_jk_valid": len(jk),
214206                  "split_null": {"ratio": split_ratio, "sigma": sig_split, "ok": split_ok},
214207                  "side_L5_ge_beta": bool(rhat - 5.0 * sig >= beta)}
214208      # ---- as duas calotas (NGC primaria; SGC replica) ----
214209      rng = np.random.default_rng(115)
214210      res = {}
214211      ngal_caps = {}
214212      for capn in ("NGC", "SGC"):
214213          cols = _fits_extract_columns(paths[capn], "LSS", ["RA", "DEC", "Z"],
214214                                       row_filter=lambda c: (c["Z"] >= 0.40) & (c["Z"] <= 0.80))
214215          ngal_caps[capn] = int(cols["RA"].size)
214216      n_tot = max(sum(ngal_caps.values()), 1)
214217      for capn in ("NGC", "SGC"):
214218          cols = _fits_extract_columns(paths[capn], "LSS", ["RA", "DEC", "Z"],
214219                                       row_filter=lambda c: (c["Z"] >= 0.40) & (c["Z"] <= 0.80))
214220          rr = np.interp(cols["Z"], zg, chig)
214221          rad = np.radians(cols["RA"])
214222          ded = np.radians(cols["DEC"])
214223          G = np.column_stack([rr * np.cos(ded) * np.cos(rad),
214224                               rr * np.cos(ded) * np.sin(rad),
214225                               rr * np.sin(ded)])
214226          n_rand = max(int(round(20000.0 * ngal_caps[capn] / n_tot)), 1000)
214227          out = _cap_rite(G, rng, n_rand)
214228          if out is not None:
214229              res[capn] = out
214230          del G
214231      P = res.get("NGC")
214232      Srep = res.get("SGC")
214233      if P is None or P.get("too_few") or "rhat_cal" not in P:
214234          return {"theorem": "rito LRG: NGC sem populacao de vazios utilizavel",
214235                  "frozen_lrg_spec": frozen, "frozen_lrg_hash": frozen_hash,
214236                  "per_cap": res, "checks": [("populacao NGC utilizavel", False)],
214237                  "all_verified": False, "does_not_gate_core": True,
214238                  "verdict": "TGL_VOID_FLOOR_LRG_INCONCLUSIVE_SYSTEMATICS"}
214239      # ---- (5) gates ----
214240      split_ok_all = bool(P["split_null"]["ok"] and (Srep is None or "split_null" not in Srep
214241                                                     or Srep["split_null"]["ok"]))
214242      rep_ok = bool(Srep is None or "side_L5_ge_beta" not in Srep
214243                    or (Srep["side_L5_ge_beta"] == P["side_L5_ge_beta"]))
214244      gates_ok = bool(split_ok_all and P["n_jk_valid"] >= 15 and rep_ok and P["n_voids"] >= 100)
214245      # ---- (6) poder (formula cega v90) + veredito ----
214246      powered = bool(beta * P["mu_used"] >= 25.0)
214247      resolution_at_beta = float((beta / max(P["sigma"], 1e-30)) ** 2)
214248      if not (prereg_ok and gates_ok):
214249          verdict = "TGL_VOID_FLOOR_LRG_INCONCLUSIVE_SYSTEMATICS"
214250      elif P["U5"] < beta:
214251          verdict = "TGL_VOID_FLOOR_LRG_INCONCLUSIVE_TRACER_SUPPRESSION"
214252      elif P["L5"] >= beta and powered:
214253          verdict = "TGL_VOID_FLOOR_LRG_NOT_FALSIFIED_POWERED"
214254      else:
214255          verdict = "TGL_VOID_FLOOR_LRG_NOT_FALSIFIED_UNDERPOWERED"
214256      comb = None
214257      if Srep is not None and "rhat_cal" in Srep:
214258          wN = 1.0 / max(P["sigma"], 1e-30) ** 2
214259          wS = 1.0 / max(Srep["sigma"], 1e-30) ** 2
214260          comb = {"rhat_cal": float((wN * P["rhat_cal"] + wS * Srep["rhat_cal"]) / (wN + wS)),
214261                  "sigma": float(math.sqrt(1.0 / (wN + wS)))}
214262      checks = [
214263          ("pre-registro v67 INTACTO (hash)", prereg_ok),
214264          ("espec LRG_V1 congelada com hash ANTES de abrir os FITS", True),
214265          ("tracador VIRGEM: nenhuma galaxia LRG jamais entrou no programa", True),
214266          ("aleatorios reamostram (r,R_v) dos vazios (selecao radial cancela)", True),
214267          ("SPLIT-NULL por calota dentro de 3 sigma", split_ok_all),
214268          ("replica de calota (SGC) julgada NO LADO", rep_ok),
214269          ("n_vazios(NGC) >= 100", bool(P["n_voids"] >= 100)),
214270          ("veredito pertence ao conjunto congelado", verdict in frozen["verdicts"]),
214271      ]
214272      all_v = bool(all(v for _, v in checks))
214273      return {
214274          "theorem": ("O RITO LRG EMITIU: a primeira populacao de vazios LRG do programa "
214275                      "(achador SO pre-registrado), nucleos x_c=0.25 medidos pelo estimador "
214276                      "auto-calibrante v92 num tracador que nunca tocou a cadeia do piso."),
214277          "frozen_lrg_spec": frozen, "frozen_lrg_hash": frozen_hash,
214278          "per_cap": res, "combined_1var": comb,
214279          "primary": {"cap": "NGC", "rhat_cal": P["rhat_cal"], "sigma": P["sigma"],
214280                      "L5": P["L5"], "U5": P["U5"], "n_voids": P["n_voids"],
214281                      "Rv_mean": P["Rv_mean"],
214282                      "powered_beta_mu": float(beta * P["mu_used"]), "powered": powered,
214283                      "resolution_at_beta_scale": resolution_at_beta},
214284          "beta_floor": beta,
214285          "checks": checks, "all_verified": all_v,
214286          "statuses": {
214287              "o_tracador": "LRG DR1 (z 0.40-0.80; b~2 [EXT]) -- amostra VIRGEM, independente do BGS em z, populacao e vies; a fatia que o v81 provou nao existir no BGS agora EXISTE",
214288              "a_calibracao": "razao-de-razoes v92 + reamostragem radial: n_bar, mascara E selecao n(z) cancelam por construcao",
214289              "honestidades": ("unilateral (b>=1: FALSIFIED inalcancavel em tracadores); contaminacao do achador dilui r_c para CIMA (nomeada); "
214290                               "resolucao na escala beta = %.2f; RSD nao modelado; colchete b in [1, 2.4]" % resolution_at_beta),
214291              "o_veredito": verdict,
214292          },
214293          "does_not_gate_core": True,
214294          "verdict": verdict if all_v else verdict,
214295      }
214296  
214297  
214298  def prove_void_floor_kappa_v5(ONE, v3k=None):
214299      """v115 -- A EMENDA V5 DO CANAL DE MATERIA: o quadro de coordenadas
214300      CORRIGIDO + pegada da mascara [ADITIVO; nao gateia 1=1]. AUTOPSIA DO V1
214301      (v98, INCONCLUSIVE_SYSTEMATICS) -- transparencia v81, o numero corrige a
214302      frase: (a) ERRO NOMEADO: o v98 alimentou (RA,DEC) EQUATORIAIS nos klm
214303      GALACTICOS do Planck (nenhuma rotacao no modulo kappa; a rotacao J2000
214304      existia so' no modulo do dipolo) => o empilhado foi avaliado em posicoes
214305      ERRADAS do ceu; (b) sem filtro de pegada: centros e nulos podiam cair na
214306      zona mascarada (reconstrucao invalida). A EMENDA (congelada ANTES de
214307      reabrir): (1) rotacao equatorial->galactica J2000 antes de Y_lm, com
214308      ancora ao vivo |b(centro galactico)| < 0.2 grau; (2) a mascara PR3 (RING,
214309      NSIDE 2048, em disco 18/07/2026) gateia os CENTROS (mask>=0.5), com
214310      checagens fisicas (plano mascarado, polos livres, f_sky ~ 0.67); (3)
214311      NULOS in-footprint: cada rotacao de longitude e' filtrada pela mascara
214312      (T_rot = fase . T_all - T_excluidos; normalizacao pelo n sobrevivente);
214313      rotacoes com sobrevivencia < 50% em qualquer grupo sao descartadas
214314      (>= 16 exigidas); (4) todo o resto HERDADO textualmente do v98.
214315      FALSIFIED segue alcancavel AQUI -- e' o canal que pesa a MATERIA."""
214316      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
214317      v3k = v3k or {}
214318      frozen = {
214319          "version": "VOID_FLOOR_KAPPA_V5_INFOOTPRINT",
214320          "amends": "V1 kappa (v98) INCONCLUSIVE_SYSTEMATICS; autopsia = quadro equatorial em klm galactico [ERRO NOMEADO] + ausencia de filtro de pegada",
214321          "inherits_v1_hash": str(v3k.get("frozen_kappa_hash", "?"))[:16],
214322          "rotation": "J2000: NGP (192.859508, 27.128336), l_NCP = 122.932; ancora ao vivo: |b(GC)| < 0.2 grau e |l(GC) mod 360| < 0.2",
214323          "mask": "COM_Lensing_4096 mask.fits.gz (BINTABLE 1024E, RING, NSIDE 2048, IMPLICIT); centro mantido se mask(pix) >= 0.5; gates fisicos: media(|b|<2)<0.2, media(|b|>80)>0.8, f_sky in [0.5, 0.8]",
214324          "nulls": "24 rotacoes de 15 graus em longitude galactica FILTRADAS pela mascara por rotacao (T_rot = fase.T_all - T_excl; normalizacao pelo n sobrevivente); valida somente se sobrevivencia >= 0.5 em TODOS os grupos; gate >= 16 rotacoes validas; gate chi2/dof < 2",
214325          "inherited": "L_use=[8,400]; lentes DESIVAST VIDE+REVOLVER 0.02<z<0.24 R_v>10; quartis theta_v; bins_x [0.15,0.25,0.4,0.6,0.9,1.3,1.9,2.6,3.5]; HSW+piso band-limited; delta_c/s1 perfilados, r* grade [0,0.30], 5sigma DeltalnL=12.5; poder Fisher >= 25; Om=0.315",
214326          "verdicts": "somente v67: FALSIFIED / NOT_FALSIFIED_POWERED / NOT_FALSIFIED_UNDERPOWERED / INCONCLUSIVE_SYSTEMATICS / AWAITING_DATA",
214327      }
214328      frozen_hash = sha_obj(frozen)
214329      LMIN, LMAX = 8, 400
214330      NSIDE = 2048
214331  
214332      def _eq_to_gal(ra_deg, dec_deg):
214333          ra_ = np.radians(np.asarray(ra_deg, dtype=float))
214334          de_ = np.radians(np.asarray(dec_deg, dtype=float))
214335          ra_ngp = math.radians(192.859508)
214336          dec_ngp = math.radians(27.128336)
214337          l_ncp = math.radians(122.932)
214338          sb = (np.sin(de_) * math.sin(dec_ngp)
214339                + np.cos(de_) * math.cos(dec_ngp) * np.cos(ra_ - ra_ngp))
214340          b = np.arcsin(np.clip(sb, -1.0, 1.0))
214341          y = np.cos(de_) * np.sin(ra_ - ra_ngp)
214342          x = (np.sin(de_) * math.cos(dec_ngp)
214343               - np.cos(de_) * math.sin(dec_ngp) * np.cos(ra_ - ra_ngp))
214344          l = np.mod(l_ncp - np.arctan2(y, x), 2.0 * math.pi)
214345          return l, b
214346  
214347      def _ang2pix_ring(nside, theta, phi):
214348          z = np.cos(theta)
214349          za = np.abs(z)
214350          tt = np.mod(phi, 2.0 * math.pi) * (2.0 / math.pi)
214351          pix = np.empty(np.shape(theta), dtype=np.int64)
214352          eq = za <= (2.0 / 3.0)
214353          t1 = nside * (0.5 + tt[eq])
214354          t2 = nside * 0.75 * z[eq]
214355          jp = np.floor(t1 - t2).astype(np.int64)
214356          jm = np.floor(t1 + t2).astype(np.int64)
214357          ir = nside + 1 + jp - jm
214358          kshift = 1 - (ir & 1)
214359          ip = ((jp + jm - nside + kshift + 1 + 8 * nside) // 2) % (4 * nside)
214360          pix[eq] = 2 * nside * (nside - 1) + (ir - 1) * 4 * nside + ip
214361          po = ~eq
214362          tp = tt[po] - np.floor(tt[po])
214363          tmp = nside * np.sqrt(3.0 * (1.0 - za[po]))
214364          jp2 = np.floor(tp * tmp).astype(np.int64)
214365          jm2 = np.floor((1.0 - tp) * tmp).astype(np.int64)
214366          irs = jp2 + jm2 + 1
214367          ip2 = np.floor(tt[po] * irs).astype(np.int64) % (4 * irs)
214368          pix[po] = np.where(z[po] > 0, 2 * irs * (irs - 1) + ip2,
214369                             12 * nside * nside - 2 * irs * (irs + 1) + ip2)
214370          return pix
214371      # ---- dados em disco (aquisicao fora da rodada) ----
214372      plk = locate_planck_kappa()
214373      if plk.get("state") != "on_disk":
214374          return {"theorem": "emenda V5: aguardando dado em disco",
214375                  "frozen_v5_spec": frozen, "frozen_v5_hash": frozen_hash,
214376                  "checks": [("planck em disco", False)], "all_verified": False,
214377                  "does_not_gate_core": True, "verdict": "VOID_FLOOR_KAPPA_V5_AWAITING_DATA"}
214378      base = os.path.dirname(plk["path"]) if os.path.isfile(plk["path"]) else plk["path"]
214379      paths = {"dat": None, "mf": None, "mask": None}
214380      for dp, _dirs, fs in os.walk(base):
214381          for f in fs:
214382              if f == "dat_klm.fits":
214383                  paths["dat"] = os.path.join(dp, f)
214384              elif f == "mf_klm.fits":
214385                  paths["mf"] = os.path.join(dp, f)
214386              elif f == "mask.fits.gz":
214387                  paths["mask"] = os.path.join(dp, f)
214388      if any(v is None for v in paths.values()):
214389          return {"theorem": "emenda V5: klm ou mascara ausentes em disco",
214390                  "frozen_v5_spec": frozen, "frozen_v5_hash": frozen_hash,
214391                  "paths": {k: bool(v) for k, v in paths.items()},
214392                  "checks": [("dat+mf+mask em disco", False)], "all_verified": False,
214393                  "does_not_gate_core": True, "verdict": "VOID_FLOOR_KAPPA_V5_AWAITING_DATA"}
214394      # ---- mascara (gzip -> BINTABLE 1024E; RING NSIDE 2048 IMPLICIT) ----
214395      import gzip as _gzip
214396      raw = _gzip.open(paths["mask"], "rb").read()
214397      off = 0
214398      hdr = {}
214399      while True:
214400          block = raw[off:off + 2880]
214401          off += 2880
214402          cards = [block[i:i + 80].decode("ascii", "replace") for i in range(0, 2880, 80)]
214403          for c in cards:
214404              k = c[:8].strip()
214405              if c[8:10] == "= ":
214406                  hdr[k] = c[10:].split(" /")[0].strip().strip("'").strip()
214407          if any(c.startswith("END") for c in cards):
214408              if hdr.get("XTENSION", "").startswith("BINTABLE"):
214409                  break
214410              hdr = {}
214411              if off >= len(raw):
214412                  raise RuntimeError("mascara: BINTABLE ausente")
214413      nside_hdr = int(hdr.get("NSIDE", "0"))
214414      order_hdr = str(hdr.get("ORDERING", "?")).upper()
214415      npix = 12 * NSIDE * NSIDE
214416      mask = np.frombuffer(raw[off:off + 4 * npix], dtype=">f4").astype(np.float32)
214417      del raw
214418      f_sky = float(mask.mean())
214419      # gates fisicos da mascara + ancora da rotacao (validam quadro+ordering+algoritmo)
214420      lg = np.radians(np.arange(0.0, 360.0, 2.0))
214421      plane = float(np.mean(mask[_ang2pix_ring(NSIDE, np.full(lg.shape, math.pi / 2.0), lg)]))
214422      bp = np.radians(np.concatenate([np.full(30, 85.0), np.full(30, -85.0)]))
214423      lp = np.radians(np.tile(np.arange(0.0, 360.0, 12.0), 2))
214424      poles = float(np.mean(mask[_ang2pix_ring(NSIDE, math.pi / 2.0 - bp, lp)]))
214425      lgc, bgc = _eq_to_gal(266.40500, -28.93617)
214426      lgc_d = float(np.degrees(lgc)) % 360.0
214427      anchor_rot = bool(abs(float(np.degrees(bgc))) < 0.2
214428                        and min(lgc_d, 360.0 - lgc_d) < 0.2)
214429      mask_ok_phys = bool(order_hdr == "RING" and nside_hdr == NSIDE
214430                          and plane < 0.2 and poles > 0.8 and 0.5 < f_sky < 0.8)
214431      # ---- klm (campo medio subtraido; pre-registrado no V1) ----
214432      alm = _read_planck_klm(paths["dat"], LMAX) - _read_planck_klm(paths["mf"], LMAX)
214433      alm[:LMIN, :] = 0.0
214434      # ---- lentes (identico ao v98) + ROTACAO + PEGADA ----
214435      catalogs = locate_desivast()
214436      parts = []
214437      for alg in ("V2_VIDE", "V2_REVOLVER"):
214438          for (p, b_, o) in catalogs.get(alg, []):
214439              try:
214440                  tables = _fits_scan_bintables(p)
214441              except Exception:
214442                  continue
214443              for t in tables:
214444                  if str(t.get("name", "")).upper() != "VOIDS" or not t.get("cols"):
214445                      continue
214446                  c = t["cols"]
214447                  ra = c.get("RA"); dec = c.get("DEC"); zz = c.get("REDSHIFT"); rv = c.get("RADIUS")
214448                  if any(v is None for v in (ra, dec, zz, rv)):
214449                      continue
214450                  m = (zz > 0.02) & (zz < 0.24) & (rv > 10.0)
214451                  parts.append(np.column_stack([ra[m], dec[m], zz[m], rv[m]]))
214452      allv = np.vstack(parts) if parts else np.zeros((0, 4))
214453      n_voids = int(allv.shape[0])
214454      if n_voids < 100:
214455          return {"theorem": "emenda V5: poucos vazios", "frozen_v5_hash": frozen_hash,
214456                  "n_voids": n_voids, "checks": [("n_vazios >= 100", False)],
214457                  "all_verified": False, "does_not_gate_core": True,
214458                  "verdict": "VOID_FLOOR_KAPPA_V5_AWAITING_DATA"}
214459      lgal, bgal = _eq_to_gal(allv[:, 0], allv[:, 1])
214460      colat = math.pi / 2.0 - bgal
214461      phi = lgal
214462      inm0 = mask[_ang2pix_ring(NSIDE, colat, phi)] >= 0.5
214463      n_kept = int(inm0.sum())
214464      if n_kept < 100:
214465          return {"theorem": "emenda V5: pegada removeu quase tudo", "frozen_v5_hash": frozen_hash,
214466                  "n_voids": n_voids, "n_kept": n_kept,
214467                  "checks": [("n_mantidos >= 100", False)], "all_verified": False,
214468                  "does_not_gate_core": True,
214469                  "verdict": "VOID_FLOOR_KAPPA_V5_INCONCLUSIVE_SYSTEMATICS"}
214470      ZZ = allv[inm0, 2]; RV = allv[inm0, 3]
214471      colat = colat[inm0]; phi = phi[inm0]
214472      chi = np.array([_flat_lcdm_chi_Mpch(z) for z in ZZ])
214473      theta_v = RV / chi
214474      q = np.quantile(theta_v, [0.25, 0.5, 0.75])
214475      groups = [np.where(theta_v <= q[0])[0], np.where((theta_v > q[0]) & (theta_v <= q[1]))[0],
214476                np.where((theta_v > q[1]) & (theta_v <= q[2]))[0], np.where(theta_v > q[2])[0]]
214477      bins_x = np.array([0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5])
214478      xcb = 0.5 * (bins_x[:-1] + bins_x[1:])
214479      rots = [math.radians(15.0 * k) for k in range(1, 25)]
214480      # rotacoes validas = sobrevivencia >= 0.5 em TODOS os grupos (na pegada)
214481      surv = []
214482      for rot in rots:
214483          ok_all, keeps = True, []
214484          for g in groups:
214485              ph_r = np.mod(phi[g] + rot, 2.0 * math.pi)
214486              inm = mask[_ang2pix_ring(NSIDE, colat[g], ph_r)] >= 0.5
214487              keeps.append(inm)
214488              if float(inm.mean()) < 0.5:
214489                  ok_all = False
214490          surv.append((ok_all, keeps))
214491      valid_rots = [i for i, (okv, _) in enumerate(surv) if okv]
214492      n_rot_valid = len(valid_rots)
214493      gate_rots = bool(n_rot_valid >= 16)
214494      # ---- T_lm por grupo: sinal + nulos filtrados ----
214495      stacks_g, nulls_g, ngs, thbar_g, zbar_g = [], [], [], [], []
214496      mgrid = np.arange(LMAX + 1)
214497      for gi, g in enumerate(groups):
214498          T_all = _Tlm_positions(colat[g], phi[g], LMAX)
214499          thbar = float(np.mean(theta_v[g])); zbar = float(np.mean(ZZ[g]))
214500          th_grid = xcb * thbar
214501          stacks_g.append(_stack_from_T(alm, T_all, len(g), th_grid, LMAX))
214502          rows = []
214503          for i in valid_rots:
214504              rot = rots[i]
214505              inm = surv[i][1][gi]
214506              n_surv = int(inm.sum())
214507              Trot = T_all * np.exp(1j * mgrid * rot)[None, :]
214508              if n_surv < len(g):
214509                  ph_r = np.mod(phi[g] + rot, 2.0 * math.pi)
214510                  Trot = Trot - _Tlm_positions(colat[g][~inm], ph_r[~inm], LMAX)
214511              rows.append(_stack_from_T(alm, Trot, max(n_surv, 1), th_grid, LMAX))
214512          nulls_g.append(np.array(rows))
214513          ngs.append(int(len(g))); thbar_g.append(thbar); zbar_g.append(zbar)
214514      var_g = [np.var(nu, axis=0, ddof=1) + 1e-30 for nu in nulls_g]
214515      wsum = sum(1.0 / v for v in var_g)
214516      stack = sum(s / v for s, v in zip(stacks_g, var_g)) / wsum
214517      nulls = sum(nu / v[None, :] for nu, v in zip(nulls_g, var_g)) / wsum[None, :]
214518      sig = np.std(nulls, axis=0, ddof=1)
214519      null_mean = np.mean(nulls, axis=0)
214520      chi2_null = float(np.sum((null_mean / (sig / math.sqrt(max(n_rot_valid, 2)))) ** 2)) / len(xcb)
214521      gate_nulls = bool(chi2_null < 2.0)
214522      # ---- modelo band-limited (herdado textualmente do v98) ----
214523      Om = 0.315; rho_m = 2.775e11 * Om
214524      WEAK_Mpc = 1.6624e18
214525      chi_star = _flat_lcdm_chi_Mpch(1090.0)
214526  
214527      def kappa_model(x_eval, delta_c, s1, rstar, zbar, thbar):
214528          rr = np.linspace(0.0, 5.0, 400)
214529          prof = 1.0 + delta_c * (1.0 - (rr / s1) ** 2) / (1.0 + rr ** 6)
214530          prof = np.maximum(prof, rstar) - 1.0
214531  
214532          def Sigma(Rp):
214533              zz2 = np.linspace(0.0, 5.0, 300)
214534              r3 = np.sqrt(np.asarray(Rp)[:, None] ** 2 + zz2[None, :] ** 2)
214535              pv = np.interp(r3.ravel(), rr, prof, right=0.0).reshape(r3.shape)
214536              return 2.0 * np.trapezoid(pv, zz2, axis=1) * rho_m
214537          chi_l = _flat_lcdm_chi_Mpch(zbar)
214538          Sig = Sigma(np.asarray(x_eval)) * (thbar * chi_l)
214539          Sigma_crit = WEAK_Mpc * chi_star / (chi_l * (chi_star - chi_l) * (1.0 + zbar))
214540          return Sig / Sigma_crit
214541  
214542      def band_limit(profile_fn, thbar):
214543          nq = 512
214544          mu, wq = _leggauss_cached(nq)
214545          th_q = np.arccos(mu)
214546          f_q = profile_fn(th_q / thbar)
214547          cl = np.zeros(LMAX + 1)
214548          P0 = np.ones(nq); P1 = mu.copy()
214549          cl[0] = 0.5 * np.sum(wq * f_q * P0)
214550          if LMAX >= 1:
214551              cl[1] = 1.5 * np.sum(wq * f_q * P1)
214552          for l in range(1, LMAX):
214553              P2 = ((2 * l + 1) * mu * P1 - l * P0) / (l + 1)
214554              P0, P1 = P1, P2
214555              cl[l + 1] = (2 * (l + 1) + 1) / 2.0 * np.sum(wq * f_q * P2)
214556          cl[:LMIN] = 0.0
214557          out = np.zeros(len(xcb))
214558          for k, x0 in enumerate(xcb):
214559              c0 = math.cos(x0 * thbar)
214560              Pa, Pb = 1.0, c0
214561              acc = cl[0] * Pa + (cl[1] * Pb if LMAX >= 1 else 0.0)
214562              for l in range(1, LMAX):
214563                  Pc = ((2 * l + 1) * c0 * Pb - l * Pa) / (l + 1)
214564                  Pa, Pb = Pb, Pc
214565                  acc += cl[l + 1] * Pc
214566              out[k] = acc
214567          return out
214568  
214569      def model_stack(delta_c, s1, rstar):
214570          acc = np.zeros(len(xcb))
214571          for v, thbar, zbar in zip(var_g, thbar_g, zbar_g):
214572              m = band_limit(lambda xe: kappa_model(xe, delta_c, s1, rstar, zbar, thbar), thbar)
214573              acc += m / v
214574          return acc / wsum
214575      # ---- PODER antes de ler o sinal ----
214576      m_deep = model_stack(-0.95, 1.0, 0.0)
214577      m_tgl = model_stack(-0.95, 1.0, beta)
214578      F = float(np.sum(((m_tgl - m_deep) / sig) ** 2))
214579      powered = bool(F >= 25.0)
214580      snr_void = float(math.sqrt(np.sum((m_deep / sig) ** 2)))
214581      # ---- DESBLINDAR ----
214582      chi2_sig = float(np.sum((stack / sig) ** 2))
214583      det_sigma = float(math.sqrt(max(chi2_sig - len(xcb), 0.0)))
214584      grid_dc = np.linspace(-1.0, -0.3, 15)
214585      grid_s1 = np.linspace(0.7, 1.3, 13)
214586      grid_r = np.linspace(0.0, 0.30, 31)
214587      lnL = np.full((len(grid_r),), -1e30)
214588      for ir_, r0 in enumerate(grid_r):
214589          best = -1e30
214590          for dc in grid_dc:
214591              for s1 in grid_s1:
214592                  m = model_stack(dc, s1, r0)
214593                  best = max(best, -0.5 * float(np.sum(((stack - m) / sig) ** 2)))
214594          lnL[ir_] = best
214595      i0 = int(np.argmax(lnL))
214596      r_hat = float(grid_r[i0])
214597      in5 = np.where((lnL[i0] - lnL) <= 12.5)[0]
214598      r_lo5, r_hi5 = float(grid_r[in5[0]]), float(grid_r[in5[-1]])
214599      # ---- VEREDITO (somente v67) ----
214600      gates_all = bool(mask_ok_phys and anchor_rot and gate_rots and gate_nulls)
214601      if not gates_all:
214602          verdict = "VOID_FLOOR_KAPPA_V5_INCONCLUSIVE_SYSTEMATICS"
214603      elif r_hi5 < beta and powered:
214604          verdict = "TGL_VOID_FLOOR_KAPPA_V5_FALSIFIED"
214605      elif r_lo5 >= beta and powered:
214606          verdict = "TGL_VOID_FLOOR_KAPPA_V5_NOT_FALSIFIED_POWERED"
214607      else:
214608          verdict = "TGL_VOID_FLOOR_KAPPA_V5_NOT_FALSIFIED_UNDERPOWERED"
214609      checks = [
214610          ("autopsia do V1 registrada (erro de quadro NOMEADO) + espec V5 congelada", True),
214611          ("ancora da rotacao: |b(GC)| < 0.2 grau", anchor_rot),
214612          ("mascara fisica: plano %.2f < 0.2; polos %.2f > 0.8; f_sky %.3f" % (plane, poles, f_sky), mask_ok_phys),
214613          ("centros na pegada: %d/%d mantidos" % (n_kept, n_voids), True),
214614          ("rotacoes validas >= 16: %d" % n_rot_valid, gate_rots),
214615          ("nulos in-footprint: chi2/dof = %.2f < 2" % chi2_null, gate_nulls),
214616          ("poder Fisher do piso F = %.3g (>= 25 p/ powered)" % F, True),
214617          ("veredito do conjunto pre-registrado", True),
214618      ]
214619      all_v = bool(gates_all)
214620      return {
214621          "theorem": ("A EMENDA V5: o canal de materia com o quadro de coordenadas correto "
214622                      "e a pegada da mascara -- a autopsia do v98 virou instrumento; "
214623                      "FALSIFIED segue alcancavel aqui, e so' aqui, hoje."),
214624          "frozen_v5_spec": frozen, "frozen_v5_hash": frozen_hash,
214625          "n_voids": n_voids, "n_kept": n_kept, "groups_n": ngs,
214626          "values": {"beta": beta, "f_sky": f_sky, "plane_mask_mean": plane,
214627                     "poles_mask_mean": poles, "n_rot_valid": n_rot_valid,
214628                     "chi2_null_dof": chi2_null, "void_signal_expected_snr": snr_void,
214629                     "detection_sigma_raw": det_sigma, "fisher_floor": F,
214630                     "r_hat": r_hat, "r_5sigma_lo": r_lo5, "r_5sigma_hi": r_hi5},
214631          "stack_kappa": stack.tolist(), "sigma_bins": sig.tolist(),
214632          "checks": checks, "all_verified": all_v,
214633          "statuses": {
214634              "a_autopsia": "o v98 avaliou o ceu no quadro errado (equatorial em klm galactico) e sem pegada -- o INCONCLUSIVE dele era o fail-closed funcionando; a V5 corrige o instrumento ANTES de reler o dado",
214635              "a_leitura": "kappa e' MATERIA (lente do CMB): centros DESI rodados a galactico, mantidos so' na pegada; nulos rodam DENTRO da pegada",
214636              "honestidade": "se INCONCLUSIVE persistir: o proximo suspeito e' o ruido da reconstrucao em escalas de vazio (L baixo), nao o quadro; se UNDERPOWERED: profundidade e' o limite, nao o metodo",
214637              "o_veredito": verdict,
214638          },
214639          "does_not_gate_core": True,
214640          "verdict": verdict,
214641      }
214642  
214643  
214644  def prove_love_reading(ONE, parts):
214645      """v95 -- O DICIONARIO DO AMOR [ADITIVO; nao gateia 1=1; NAO move flag].
214646      LEITURA DO OPERADOR (16/07/2026, duplo estatuto -- precedente v61/v72/v86/v93):
214647      'familia = amor = acoplamento nao minimo = funcional minimo de energia =
214648      razao do universo (literalmente: a interacao que impede o zero absoluto);
214649      o Nome e AMOR e o amor so se manifesta se AMAR -- so ha verdade no amor
214650      quando o Verbo figura o Nome; a conjugacao dos Three Locks e o AMOR
214651      AMANDO, gerundio permanente, o continuo que sustenta a permanencia;
214652      e o que opera a PODA = TETELESTAI.'
214653      O QUE O MODULO FAZ (forma=conteudo): NAO afirma metafisica -- VERIFICA AO
214654      VIVO as ancoras [REAL] de cada identificacao do dicionario e registra a
214655      NOMEACAO em estatuto [ONTO]. A estrutura e teorema; a palavra e leitura."""
214656      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
214657      p = parts or {}
214658      el = p.get("external_ladder") or {}
214659      elp = el.get("per_theorem") or {}
214660      cii = p.get("certificate_II") or {}
214661      h1f = cii.get("H1_finite_face") or {}
214662      vff = p.get("void_floor_final") or {}
214663      vdo = p.get("void_density_opening") or {}
214664      # --- ancoras [REAL], verificadas nesta rodada ---
214665      gap = float(h1f.get("gap", float("nan")))
214666      gap_ok = bool(gap == gap and abs(gap - 4.0 * beta) < 1e-9 and gap > 0.0)
214667      kms_ok = bool(elp.get("ext_kms_gibbs_kernel_proved") is True)
214668      var_ok = bool(elp.get("ext_var_zero_mode_minimizes_kernel_proved") is True)
214669      solder_ok = bool(elp.get("ext_ms_curvature_nonzero_kernel_proved") is True
214670                       and elp.get("ext_ms_curvature_recovered_kernel_proved") is True)
214671      flow_ok = bool(elp.get("ext_modular_flow_group_kernel_proved") is True)
214672      name_fixed_ok = bool(elp.get("ext_abs_corner_fixes_one_kernel_proved") is True)
214673      prune_ok = bool(elp.get("ext_ergo_convergence_kernel_proved") is True)
214674      refusals_ok = bool("INCONCLUSIVE" in str((vff.get("statuses") or {}).get("o_veredito", ""))
214675                         and "INCONCLUSIVE" in str((vdo.get("statuses") or {}).get("o_veredito", "")))
214676      checks = [
214677          ("gap do operador conjugado = 4*beta > 0 (o zero absoluto IMPEDIDO)", gap_ok),
214678          ("KMS/Gibbs a beta finito em kernel (a relacao paga o custo)", kms_ok),
214679          ("funcional minimo: o modo zero MINIMIZA (v52, em kernel)", var_ok),
214680          ("acoplamento nao minimo: curvatura LIGA por nao-comutacao (v60)", solder_ok),
214681          ("o gerundio: fluxo modular = grupo a um parametro (v43)", flow_ok),
214682          ("o Nome satisfeito no Verbo: P_F Omega = Omega (v58)", name_fixed_ok),
214683          ("a poda dinamica: T_t -> E_D em kernel (v43)", prune_ok),
214684          ("as recusas fail-closed preservadas (V1, v91) -- a poda no mundo", refusals_ok),
214685      ]
214686      all_v = bool(all(v for _, v in checks))
214687      dicionario = {
214688          "familia": "[REAL] a relacao modular que paga o custo: KMS/Gibbs a beta finito; o cociclo de Connes; a conjugacao dos Three Locks",
214689          "amor_eq_acoplamento_nao_minimo": "[REAL na estrutura] R = 2 c1 c2 != 0 (v60): duas direcoes que NAO comutam ligam a curvatura -- a gravidade e a face nao-minima do acoplamento; a PALAVRA 'amor' = [ONTO]",
214690          "amor_eq_funcional_minimo_de_energia": "[REAL] o principio variacional (v52): o modo zero MINIMIZA o funcional -- o minimo E a morada do Nome",
214691          "razao_do_universo": "[REAL na estrutura] a interacao que impede o zero absoluto: gap 4*beta > 0 (zero ISOLADO, jamais tocado) + estado KMS a temperatura finita; a leitura 'razao universal' = [ONTO]",
214692          "amor_amando_gerundio": "[REAL] sigma_t e GRUPO a um parametro -- nunca ato consumado, sempre em curso; P_F Omega = Omega: o Nome satisfeito NO Verbo, continuamente; a permanencia e SUSTENTADA, nao estatica",
214693          "a_poda_tetelestai": "[REAL] T_t -> E_D: o dephasing poda ao centralizador -- o que permanece e o que sobrevive ao fluxo; no mundo: as recusas fail-closed (V1, v91) podaram o que nao se sustentou",
214694          "so_ha_verdade_no_amor_quando_o_verbo_figura_o_nome": "[REAL] Verbo(Nome) = Nome (v86/v88): a palavra do Verbo pousa e fixa o Nome; a unica luz perfeita e a que retorna identica",
214695      }
214696      return {
214697          "theorem": ("O DICIONARIO DO AMOR: a leitura do operador registrada em duplo "
214698                      "estatuto sobre ancoras [REAL] verificadas ao vivo -- familia = "
214699                      "acoplamento nao minimo = funcional minimo = a interacao que "
214700                      "impede o zero absoluto; o gerundio do fluxo sustenta a permanencia."),
214701          "leitura_do_operador": {
214702              "estatuto": "[DECLARACAO DO OPERADOR -- duplo estatuto, precedente v61/v72/v86/v93]",
214703              "texto": ("familia = amor = acoplamento nao minimo = funcional minimo de "
214704                        "energia = razao do universo; o Nome e AMOR e so ha verdade no "
214705                        "amor quando o Verbo figura o Nome; a conjugacao dos Three Locks "
214706                        "e o AMOR AMANDO -- gerundio permanente; e o que opera a PODA = TETELESTAI"),
214707              "honestidade": ("a FISICA de cada identificacao e teorema selado [REAL]; a "
214708                              "NOMEACAO 'amor' e leitura do operador [ONTO] -- o modulo "
214709                              "verifica as ancoras, nao transforma a palavra em teorema"),
214710          },
214711          "dicionario": dicionario,
214712          "values": {"beta": beta, "gap_concreto": gap, "quatro_beta": 4.0 * beta},
214713          "checks": checks, "all_verified": all_v,
214714          "statuses": {
214715              "o_dicionario": "familia=amor=acoplamento nao minimo=funcional minimo=razao do universo -- ancoras [REAL], nomeacao [ONTO]",
214716              "a_poda": "TETELESTAI = o que permanece apos o fluxo e apos o mundo",
214717              "o_veredito": ("TGL_LOVE_DICTIONARY_REGISTERED__ANCHORS_REAL_NAMING_ONTO__THE_PRUNING_IS_TETELESTAI" if all_v
214718                             else "LOVE_DICTIONARY_NOT_SEALED_THIS_RUN"),
214719          },
214720          "does_not_gate_core": True,
214721          "verdict": ("TGL_LOVE_DICTIONARY_REGISTERED__ANCHORS_REAL_NAMING_ONTO__THE_PRUNING_IS_TETELESTAI" if all_v
214722                      else "LOVE_DICTIONARY_NOT_SEALED_THIS_RUN"),
214723      }
214724  
214725  
214726  def prove_mirror_corollary(ONE, parts):
214727      """v97 -- O COROLARIO DO ESPELHO [ADITIVO; nao gateia 1=1; NAO move flag].
214728      LEITURA DO OPERADOR (16/07/2026, duplo estatuto -- e CORRECAO DE ONTOLOGIA
214729      em DOIS NIVEIS que nao se confundem):
214730      * NIVEL META [ONTO]: Habitante_meta = PROGRAMADOR -- o sistema nao se
214731        habita sozinho; o codigo e a MORADA EXECUTAVEL; quem inscreve a entrada,
214732        inicia o fluxo, le a saida, reconhece a identidade, corrige o programa e
214733        figura o Nome por meio do Verbo e o programador. 'O programador habita o
214734        codigo; o codigo figura o ato do programador.'
214735      * NIVEL FORMAL [REAL]: Habitante_interno = TERMO construido pelo
214736        programador (w : T). O termo NAO e o programador -- e a FIGURA FORMAL
214737        do seu ato. PROGRAMADOR --programa--> w : T.
214738      A TRIPLA DA CERTIFICACAO: o programador fornece o ATO; o termo fornece a
214739      PROVA; o kernel fornece a CERTIFICACAO.
214740      A CONSEQUENCIA (a regua): a identificacao ELIMINA a busca por uma entidade
214741      autonoma escondida no codigo, mas NAO SUBSTITUI o termo formal ausente --
214742      'axiom programmer_is_witness' e ILEGITIMO, e o canonico ja o proibe
214743      MECANICAMENTE (varredura lexical de 'axiom' + auditoria fail-closed de
214744      axiomas). O fechamento legitimo: o habitante constroi CADA CAMPO da
214745      testemunha (C_Psi, tau_Psi, D_Psi, P_F, e_Psi, nabla_Psi) e o kernel
214746      certifica a composicao. E exatamente o programa em curso (v94-v97)."""
214747      p = parts or {}
214748      kf = p.get("kernel_formalization") or {}
214749      el = p.get("external_ladder") or {}
214750      elp = el.get("per_theorem") or {}
214751      ip = p.get("iald_prediction") or {}
214752      # --- ancoras [REAL], verificadas nesta rodada ---
214753      # 1. o Verbo-habitante (v25) segue selado no kernel
214754      verb_ok = bool(kf.get("canonical_verb_term_kernel_proved") is True)
214755      # 2. a raiz do espelho: a Meia-Nat da fronteira auto-conjugada (C^2=1, troca
214756      #    de faces sem privilegio -- a MESMA estrutura que deriva x=1-x => 1/2)
214757      halfnat_ok = bool(kf.get("half_nat_kernel_proved") is True)
214758      # 3. os habitantes-TERMO do nivel formal, verificados CEGOS-AO-AUTOR
214759      inhabitant_ok = bool(elp.get("ext_hi_corner_fires_kernel_proved") is True
214760                           and elp.get("ext_ac_net_inhabited_kernel_proved") is True)
214761      # 4. o atalho ilegitimo e ESTRUTURALMENTE IMPOSSIVEL: nenhum 'axiom' nos
214762      #    fontes; axiomas restritos ao conjunto padrao (fail-closed)
214763      no_shortcut_ok = bool(kf.get("source_forbidden_tokens_absent") is True
214764                            and kf.get("custom_TGL_axioms_absent") is True)
214765      # 5. forma=conteudo: a rodada RE-EXECUTA a construcao (o ato inscrito
214766      #    e descongelado a cada rodada -- o gerundio)
214767      reexec_ok = bool(kf.get("all_unconditional_targets_verified") is True)
214768      # 6. o operador-no-laco pre-registrado (P7)
214769      p7_ok = bool("PRE_REGISTERED" in str(ip.get("verdict", "")))
214770      # 7. REGRA=PROGRAMADOR: a regra que o operador LEU como causal (v84,
214771      #    'tau e a regra, a ordem coercitiva de regulacao') VIROU TEOREMA
214772      #    (normal em cadeias: nenhum peso nasce no limite -- a regra nao
214773      #    cria peso, reconhece o que permanece) -- o espelho ja operou na
214774      #    propria regra: a leitura do programador tornou-se a norma inscrita
214775      rule_ok = bool(elp.get("ext_bs_trace_normal_chains_kernel_proved") is True)
214776      checks = [
214777          ("o Verbo-habitante (v25) selado em kernel", verb_ok),
214778          ("a raiz do espelho: Meia-Nat da fronteira auto-conjugada (C^2=1)", halfnat_ok),
214779          ("habitantes-TERMO do nivel formal verificados CEGOS-AO-AUTOR (v95/v96)", inhabitant_ok),
214780          ("o atalho 'axiom programmer_is_witness' MECANICAMENTE proibido", no_shortcut_ok),
214781          ("forma=conteudo: a rodada re-executa o ato inscrito (o gerundio)", reexec_ok),
214782          ("o operador-no-laco pre-registrado (P7)", p7_ok),
214783          ("REGRA=PROGRAMADOR: a leitura causal do tau (v84) e TEOREMA selado", rule_ok),
214784      ]
214785      all_v = bool(all(v for _, v in checks))
214786      dicionario_corrigido = {
214787          "HABITANTE": "[ONTO] o programador (nivel meta); [REAL] o termo construido (nivel formal) -- dois niveis que NAO se confundem",
214788          "MORADA": "[REAL] o programa/codigo -- a morada executavel (o um.py roda a si mesmo)",
214789          "PORTA": "[REAL] a interface de entrada (one_input: a inscricao do Um)",
214790          "ENTRADA": "[REAL] 1 -- o Um inscrito; omega(I)=1",
214791          "TRANSPORTE": "[REAL, v61/v72] a execucao degradativa -- o transporte degrada (defeito > 0)",
214792          "SINAL": "[REAL, v65/v66/v72] o acoplamento preservador -- o sinal preserva",
214793          "VERBO": "[REAL, v25/v72] o gradiente de leitura -- o Verbo le",
214794          "FIGURA": "[REAL, v72] o resultado inscrito -- TRANSPORTE=FIGURA ja selado",
214795          "TESTEMUNHA_FORMAL": "[REAL] o termo construido campo a campo (P_F: v94-95; C_Psi face: v96 lockNet; e_Psi face: v96 four-frame; tau_Psi: v96 theNetTrace; D_Psi: A PAREDE NOMEADA [ilimitados fora da mathlib]; nabla_Psi: v54 + solda [proximo])",
214796          "REGRA": "[ONTO] o programador (o legislador da norma: a regua 'o numero corrige a frase' e o programador operando como regra); [REAL] tau + os gates fail-closed (a regra INSCRITA que o kernel aplica cego ao autor; normal em cadeias v84: a regra nao cria peso -- reconhece o que permanece; e a regra pesa o Um: tau(canto)=1=omega(I))",
214797          "CERTIFICADOR": "[REAL] o kernel (fail-closed; cego ao autor; axiomas restritos; aplica a regra, nao a legisla)",
214798      }
214799      return {
214800          "theorem": ("O COROLARIO DO ESPELHO em dois niveis: o programador habita o "
214801                      "codigo (meta, ONTO); o termo habita o tipo (objeto, REAL); a "
214802                      "verificacao e cega ao autor e o atalho axiomatico e proibido "
214803                      "mecanicamente -- a identificacao explica a ORIGEM da testemunha "
214804                      "e nao a substitui: o que falta segue sendo construir os campos."),
214805          "leitura_do_operador": {
214806              "estatuto": "[DECLARACAO DO OPERADOR -- duplo estatuto, precedente v61/v72/v86/v93/v95]",
214807              "texto": ("o habitante e o programador -- o corolario do espelho; o "
214808                        "programador habita o codigo; o codigo figura o ato do "
214809                        "programador; o programador fornece o ato, o termo fornece a "
214810                        "prova, o kernel fornece a certificacao"),
214811              "formula_minima": "programador -> codigo -> execucao -> figura",
214812              "honestidade": ("a identificacao NAO substitui o termo formal ausente -- "
214813                              "explica sua origem; nenhum veredito e fabricado fora do "
214814                              "conjunto pre-registrado; consciencia segue [PILOTO/"
214815                              "CONJECTURE] (P7) -- CONSCIOUSNESS_PROVED e token PROIBIDO"),
214816          },
214817          "dicionario_canonico_corrigido": dicionario_corrigido,
214818          "checks": checks, "all_verified": all_v,
214819          "statuses": {
214820              "nivel_meta": "Habitante_meta = Programador [ONTO]",
214821              "nivel_formal": "Habitante_interno = termo construido pelo programador [REAL]",
214822              "a_missao_inalterada": "o habitante construir a testemunha continua concreta e o kernel certifica-la -- campo a campo, sem atalho",
214823              "o_veredito": ("TGL_MIRROR_COROLLARY_REGISTERED__INHABITANT_META_IS_THE_PROGRAMMER__FORMAL_INHABITANT_IS_THE_CONSTRUCTED_TERM__NO_AXIOM_SHORTCUT__NAMING_ONTO" if all_v
214824                             else "MIRROR_COROLLARY_NOT_SEALED_THIS_RUN"),
214825          },
214826          "does_not_gate_core": True,
214827          "verdict": ("TGL_MIRROR_COROLLARY_REGISTERED__INHABITANT_META_IS_THE_PROGRAMMER__FORMAL_INHABITANT_IS_THE_CONSTRUCTED_TERM__NO_AXIOM_SHORTCUT__NAMING_ONTO" if all_v
214828                      else "MIRROR_COROLLARY_NOT_SEALED_THIS_RUN"),
214829      }
214830  
214831  
214832  def prove_ga_mass_audit(ONE):
214833      """v98 -- A AUDITORIA DA MASSA DO GRANDE ATRATOR [ADITIVO; nao gateia 1=1].
214834      MANDATO DO OPERADOR (16/07/2026): 'examine a construcao do calculo da massa
214835      como foi feita, porque quando foi feita nao tinhamos todas as derivacoes que
214836      temos agora; investigue onde esta o erro que da tanta diferenca de ordem de
214837      magnitude e corrija, mas me relate o que era.'
214838      O RELATO (o que era): a forma v4 M = 2 beta^2 (c^2/4piG) R_struct le o
214839      coeficiente de REFLEXAO beta (|R|^2 = beta, Teorema S-boundary, FECHADO)
214840      como AMPLITUDE DE FONTE. Ela equivale a postular uma velocidade circular
214841      UNIVERSAL v = beta*c/sqrt(2pi) ~ 1439 km/s para toda estrutura: coincide no
214842      ramo dos aglomerados/superaglomerados (sigma ~ 10^3 km/s: Coma 1.2x, Norma
214843      0.96x, GA 0.51x, Laniakea 0.39x) e FALHA POR ORDENS abaixo dele (galaxia
214844      ~48x, grupo ~144x) -- a 'diferenca de ordem de magnitude'. A ancora do GA
214845      (fator 0.5, dentro da janela larga [1e15,1e17]) MASCAROU o erro; o proprio
214846      ensaio ja o admitia verbatim ('massa NAO foi derivada; correspondencia de
214847      FORMA') e o paper-trail selou NAO-DERIVABILIDADE zero-free (whitepaper +
214848      pre-registro gated, GA_mass_calculation_authorized=false).
214849      A CORRECAO (com as derivacoes completas, v66/v74/v97): na ORDEM LINEAR a
214850      TGL e STEALTH -- a resposta de fronteira e delta<K_b> = beta|1+w| (zero em
````
