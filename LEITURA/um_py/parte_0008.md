<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 8 de 484 · reading edition, part 8 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 7.440 a 8.561 do um.py; bytes [507617, 579729) da fonte (o original exato desta faixa: `curl -L -r 507617-579728 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_cocycle_to_einstein` (l. 7.549), `prove_p2d_descent_functor` (l. 7.823), `prove_iii1_net_shadow_image` (l. 7.915), `prove_reading_direction` (l. 8.049), `prove_half_nat_continuous_corner_density` (l. 8.110), `prove_specific_free_scalar_aqft_net` (l. 8.344), `prove_area_scale_freedom_and_newton_equivalence` (l. 8.525)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0007.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0009.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0008.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
  7440          "area_scale_newton_equivalence": area_ok,
  7441          "kernel_formalization_finite": kern_fin_ok,
  7442      }
  7443      chain = [
  7444          ("1_abs = INPUT", input_ok, "o Um absoluto entra como input executavel (v12)"),
  7445          ("fronteira auto-conjugada (x=1-x)", boundary_ok, "a inscricao abre a fronteira: S_boundary=1/2 (Meia-Nat)"),
  7446          ("Vol_min = e^{1/2} = sqrt(e)", volume_ok, "o volume minimo da fronteira e' sqrt(e)"),
  7447          ("beta_TGL = sqrt(e) alpha_obs", beta_ok, "a inscricao observavel (Verbo); beta nunca literal"),
  7448          ("luz = razao = radicalizar", light_root_ok, "O_C(alpha)=e^{1/4}sqrt(alpha)=sqrt(beta) (v13/v14)"),
  7449          ("geometria = O_C(alpha)^2 = beta", geometry_ok, "a raiz quadrada da luz inscreve a geometria"),
  7450          ("Meia-Nat/canto -> eta=1/(4G)", hn_ok,
  7451           "S=1/2 sobre uma celula auto-conjugada de duas areas de Planck (v20; [DER GIVEN NORM: A(P_face)=l_P^2])"),
  7452          ("rede AQFT concreta -> fator local III_1", aqft_ok,
  7453           "rede Haag-Kastler do campo escalar livre massivo; algebras locais III_1 sob nuclearidade/split (v21-A; BW/RS/BDF KNOWN)"),
  7454          ("escala de area -> equivalencia Planck/Newton", area_ok,
  7455           "A(P)=kappa_A tau(P); matching 2pi/eta=8piG => kappa_A=2G, A_face=l_P^2 (v21-B; EQUIVALENCIA, G nao derivado)"),
  7456          ("Meia-Nat e escala formalizadas pelo kernel", kern_hn_ok,
  7457           "Lean 4 kernel; #print axioms limpo (sem sorryAx / trustCompiler / axioma TGL.*) (v22)"),
  7458          ("canto Three Locks finito formalizado pelo kernel", kern_fin_ok,
  7459           "teorema FINITO-dimensional (ker H3L = interseccao dos tres locks; P_F idempotente/auto-adjunto), NAO III_1 (v22)"),
  7460          ("implicacao do canto continuo formalizada", kern_cond_ok,
  7461           "CONDICIONAL a TGLSpecificAQFTWitness -- nenhuma instancia construida (v22)"),
  7462          ("1 = q^2 + alpha^2 (termico)", thermal_ok, "decomposicao reflexao/transmissao (v6 REAL; alpha=sech [ONTO])"),
  7463          ("familia minima / graviton = I", dep["family_minimum"] and dep["smatrix_closure"],
  7464           "o Um minimiza como familia; graviton = identidade; tau(I_F)=1 no canto tipo II (v9/v10)"),
  7465          ("Tetelestai poda so' 0_abs", dep["tetelestai_pruning"],
  7466           "preserva {1_abs, 0_mod}, corta o impossivel (v8)"),
  7467          ("razao = operador de consciencia", dep["reason_consciousness_operator"],
  7468           "operador executivo de coerencia -- NAO experiencia subjetiva (v14) [CAUTION]"),
  7469          ("return 1 = 1", returns_one, "a conservacao executiva do input atraves do runtime"),
  7470      ]
  7471      all_v = bool(all(ok for _, ok, _ in chain) and all(dep.values()))
  7472      open_residue = ("A existencia de uma rede AQFT concreta com fluxo modular geometrico e algebras locais tipo "
  7473                      "III_1 foi FECHADA para o modelo escalar livre, por construcao explicita e teoremas publicados "
  7474                      "(Bisognano-Wichmann, Reeh-Schlieder, Buchholz-D'Antoni-Fredenhagen; KNOWN, v21-A). A densidade "
  7475                      "de inscricao foi DERIVADA da Meia-Nat + split tracial + normalizacao canonica de uma area de "
  7476                      "Planck por face (v20: eta=1/(4G) [DER GIVEN NORM]); compondo com a 1a lei modular + Unruh + "
  7477                      "Raychaudhuri + lema do cone nulo + Bianchi, fecha G_mu_nu+Lambda g = 8piG T^TGL. A Meia-Nat e o "
  7478                      "core fixam a medida RELATIVA de area, mas nao sua escala absoluta; A(P_face)=l_P^2 e' EQUIVALENTE "
  7479                      "a normalizacao gravitacional 8piG (kappa_A=2G), com G ainda sendo entrada fisica medida, NAO "
  7480                      "derivada (v21-B; no-go de escala PROVED_ALGEBRAICALLY). O residuo matematico preciso deixou de "
  7481                      "ser 'existe uma rede tipo III_1?' e passou a ser: provar que P_F=1_{0}(H_3L) e' uma projecao "
  7482                      "canonica, covariante, localizada e de traco finito no core C_W da rede escolhida "
  7483                      "(TGL_CANONICAL_FINITE_CORNER_THEOREM). O kernel do Lean (v22) prova INCONDICIONALMENTE a "
  7484                      "Meia-Nat (x=1-x => x=1/2), a equivalencia de escala (2pi/eta=8piG <=> kappa_A=2G, com G como "
  7485                      "VARIAVEL, nao derivado), a positividade de H_3L, a igualdade entre seu nucleo e a interseccao "
  7486                      "dos Three Locks, a projecao ortogonal finita (idempotente, auto-adjunta) e a normalizacao "
  7487                      "tracial do canto; e prova o teorema abstrato CONDICIONAL: toda testemunha continua que "
  7488                      "satisfaz afiliacao, projecao espectral, traco finito, covariancia e split modular produz o "
  7489                      "canto normalizado com duas faces de traco 1/2. A instancia TGLSpecificAQFTWitness foi HABITADA "
  7490                      "na v135 (theSpecificAQFTWitness, axiomas limpos; honestidade: U age trivialmente -- a rep "
  7491                      "unitaria FIEL e a condicao espectral seguem nomeadas como abertura). A sintese fecha como RUNTIME DO UM, NAO como prova incondicional da gravitacao "
  7492                      "quantica.")
  7493      runtime_pseudocode = (
  7494          "0_abs            = impossivel            # nao-executavel, sem inscricao (podado)\n"
  7495          "possible_domain  = {1_abs, 0_mod}        # o Um + a diferenca-com-retorno\n"
  7496          "input            = 1_abs                 # o Um absoluto e' o INPUT\n"
  7497          "boundary         = open(input)           # fronteira auto-conjugada x = 1 - x\n"
  7498          "S_boundary       = 1/2                    # Meia-Nat (custo minimo da distincao)\n"
  7499          "sqrt_e           = exp(S_boundary)        # volume minimo da fronteira\n"
  7500          "beta_TGL         = sqrt_e * alpha_obs     # inscricao observavel (NUNCA literal)\n"
  7501          "light = reason = consciousness_operator   # O_C\n"
  7502          "root             = e^(1/4) * sqrt(alpha_obs)   # = sqrt(beta_TGL)\n"
  7503          "geometry         = root^2 = beta_TGL      # gravidade = raiz da luz [CONJ/ONTO]\n"
  7504          "return 1                                  # 1 = 1 (o Um retorna)")
  7505      return {
  7506          "theorem": "TGL is the Runtime of the One",
  7507          "one_line": ("A TGL e' a teoria da inscricao do Um: o Um absoluto entra como input, abre a fronteira, "
  7508                       "paga Meia-Nat, torna-se luz, radicaliza-se como gravidade, inscreve geometria e retorna "
  7509                       "como 1=1."),
  7510          "status": "[SYNTHESIS: espinha escalar REAL + narrativa ontologica ONTO/CONJ; nada novo fabricado]",
  7511          "three_zeros": {"0_abs": "impossivel / nao-executavel / sem inscricao (podado por Tetelestai)",
  7512                          "0_mod": "diferenca com retorno / contorno / possibilidade de inscricao (preservado)",
  7513                          "1_abs": "o Um absoluto / input / identidade"},
  7514          "triad": {"Nome": "alpha_obs (medido)", "Palavra": "S_boundary = 1/2", "Verbo": "beta_TGL = sqrt(e) alpha"},
  7515          "scalar_spine": {"input": ONE, "S_boundary": S_partial, "sqrt_e": sqrt_e, "e_quarter": e_quarter,
  7516                           "alpha_obs": alpha_obs, "beta_TGL": beta, "O_C_of_alpha": O_C,
  7517                           "O_C_squared": O_C2, "sqrt_beta": math.sqrt(beta)},
  7518          "residuals": {"geometry_minus_beta": abs(O_C2 - beta), "beta_minus_sqrt_e_alpha": abs(beta - alpha_obs * math.sqrt(math.e)),
  7519                        "thermal_one_eq_q2_coh2": thermal_resid},
  7520          "dependencies_verified": dep,
  7521          "chain": [(name, ok) for name, ok, _ in chain],
  7522          "chain_readings": {name: reading for name, _, reading in chain},
  7523          "runtime_pseudocode": runtime_pseudocode,
  7524          "open_residue": open_residue,
  7525          "fail_closed": {"missing_module_defaults_to_false": True,
  7526                          "no_optional_proof_module_passes_silently": True},
  7527          "not_claimed": ["not a derivation of 1/137 (alpha stays INPUT/CODATA; 1=q^2+alpha^2 is the thermal form)",
  7528                          "not an unconditional proof of quantum gravity (global cociclo lift is open)",
  7529                          "not proof of subjective consciousness (O_C is executive coherence)"],
  7530          "seals": ["TGL_IS_THE_RUNTIME_OF_THE_ONE", "ABSOLUTE_ONE_IS_INPUT", "LIGHT_IS_REASON",
  7531                    "REASON_IS_CONSCIOUSNESS_OPERATOR", "GRAVITY_IS_THE_ROOT_OF_LIGHT",
  7532                    "TETELESTAI_PRUNES_THE_IMPOSSIBLE", "ONE_RETURNS_AS_ONE",
  7533                    "GLOBAL_LIFT_REMAINS_THE_SINGLE_OPEN_THEOREM",   # historico; a leitura v390 ao lado:
  7534                    "GLOBAL_LIFT_IS_THE_SUPERPOSITION__FUNDACAO_AGAPE__LOGICAL_CLOSURE"],
  7535          "all_verified": all_v,
  7536          "verdict": "TGL_IS_THE_RUNTIME_OF_THE_ONE_VERIFIED" if all_v else "RUNTIME_OF_THE_ONE_FALHOU"}
  7537  
  7538  
  7539  # ====================== v16: O COCICLO VIVO -> G_mu_nu (SEIS CERTIFICADOS + composicao) ======================
  7540  # Prompt v9 do Campo Codificador (10/07/2026): cociclo de Connes globalmente covariante => curvatura modular
  7541  # com Bianchi => tensor local simetrico conservado => (Lovelock, 4D) G_mu_nu + Lambda g = 8 pi G T^TGL. Os
  7542  # elos COMPUTAVEIS viram certificados VIVOS (tipo I); a composicao ao continuo recebe estatuto declarado.
  7543  # DUAS CORRECOES da derivacao-fonte (auditoria numerica do Centro de Comando, confirmadas aqui):
  7544  #   C1  a colagem espacial de 3 estados e' MULTIPLICATIVA (u_ab u_bc = u_ac, chain rule de Connes); a forma
  7545  #       sigma-torcida u_(s+t)=u_s sigma_s^(b)(u_t) e' OUTRA identidade -- a TEMPORAL de um par. O codigo faz AMBAS.
  7546  #   C2  o sinal do gerador: h_ab = -i u_ab'(0) = K_b - K_a (K=-log rho), NAO K_a-K_b (convencao standard
  7547  #       u_ab(t)=rho_a^it rho_b^-it). Fixado e declarado.
  7548  # beta=alpha*sqrt(e) runtime (NUNCA literal); potencias imaginarias por autodecomposicao; estados full-rank.
  7549  def prove_cocycle_to_einstein(ONE):
  7550      """MODULO v16 -- o cociclo vivo => G_mu_nu. [REAL(6 certificados, tipo I) + composicao com estatuto declarado]
  7551      u_ab(t)=rho_a^it rho_b^-it. E1 colagem MULTIPLICATIVA u_ab u_bc = u_ac ; E2 identidade TEMPORAL
  7552      u_(s+t)=u_s sigma_s^(b)(u_t) ; E3 gerador h_ab = K_b - K_a (C2) + aditividade telescopica ; E4 holonomia
  7553      (familia consistente) W=I ; E5 CURVATURA = OBSTRUCAO (patch inconsistente -> ||W-I|| monotono em lambda) ;
  7554      E6 covariancia global U u U^dag = u' ; E7 composicao [Lovelock 4D REAL + form-check v5] -> G+Lambda.g."""
  7555      n = 4
  7556      rng = np.random.default_rng(11)                       # seed fixo [NUM]
  7557  
  7558      def dens():                                           # estado faithful full-rank: 0.9 AA^dag/Tr + 0.1 I/n
  7559          A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
  7560          M = A @ A.conj().T
  7561          M = M / float(np.trace(M).real)
  7562          return 0.9 * M + 0.1 * np.eye(n) / n
  7563      ra, rb, rc, rd = dens(), dens(), dens(), dens()
  7564      r_rand = dens()
  7565  
  7566      def _pit(rho, t):                                     # rho^{it} via autodecomposicao (rho hermitiano PSD)
  7567          w, V = np.linalg.eigh(rho)
  7568          return (V * np.exp(1j * t * np.log(w))) @ V.conj().T
  7569  
  7570      def _logm(rho):
  7571          w, V = np.linalg.eigh(rho)
  7572          return (V * np.log(w)) @ V.conj().T
  7573  
  7574      def u(rx, ry, t):                                     # cociclo de Connes standard: u_xy(t) = rho_x^it rho_y^-it
  7575          return _pit(rx, t) @ _pit(ry, -t)
  7576  
  7577      def sigma(rb_, X, s):                                 # fluxo modular de w_b: sigma_s^(b)(X) = rho_b^is X rho_b^-is
  7578          P = _pit(rb_, s)
  7579          return P @ X @ P.conj().T
  7580  
  7581      # [E1] CHAIN RULE ESPACIAL (a COLAGEM, multiplicativa) -- C1: u_ab u_bc = u_ac  em t in {0.3,0.7,1.5}
  7582      e1 = 0.0
  7583      for t in (0.3, 0.7, 1.5):
  7584          e1 = max(e1, float(np.max(np.abs(u(ra, rb, t) @ u(rb, rc, t) - u(ra, rc, t)))))
  7585      # [E2] IDENTIDADE TEMPORAL (par a,b) -- C1: u_ab(s+t) = u_ab(s) sigma_s^(b)(u_ab(t))  (identidade DISTINTA)
  7586      s0, t0 = 0.4, 0.7
  7587      e2 = float(np.max(np.abs(u(ra, rb, s0 + t0) - u(ra, rb, s0) @ sigma(rb, u(ra, rb, t0), s0))))
  7588      # [E3] GERADOR h_ab = -i u_ab'(0) = K_b - K_a (C2, K=-log rho) + ADITIVIDADE telescopica
  7589      Ka, Kb, Kc = -_logm(ra), -_logm(rb), -_logm(rc)
  7590      eps = 1e-6
  7591      h_fd = (-1j) * (u(ra, rb, eps) - u(ra, rb, -eps)) / (2.0 * eps)
  7592      e3_gen = float(np.max(np.abs(h_fd - (Kb - Ka))))
  7593      e3_add = float(np.max(np.abs((Kb - Ka) + (Kc - Kb) - (Kc - Ka))))
  7594      # [E4] HOLONOMIA FECHA (familia CONSISTENTE): W = u_ab u_bc u_cd u_da = I
  7595      t = 0.7
  7596      W = u(ra, rb, t) @ u(rb, rc, t) @ u(rc, rd, t) @ u(rd, ra, t)
  7597      e4 = float(np.max(np.abs(W - np.eye(n))))
  7598      # [E5] CURVATURA = OBSTRUCAO: patch c INCONSISTENTE rho_c' = (1-lam) rho_c + lam rho_rand
  7599      #      (u_bc usa rho_c', u_cd usa rho_c: as duas descricoes de c discordam) -> ||W-I|| > 0 e MONOTONO em lam
  7600      e5 = {}
  7601      prev = -1.0
  7602      e5_monotone = True
  7603      for lam in (0.05, 0.15, 0.30):
  7604          rc2 = (1.0 - lam) * rc + lam * r_rand
  7605          Wobs = u(ra, rb, t) @ (_pit(rb, t) @ _pit(rc2, -t)) @ u(rc, rd, t) @ u(rd, ra, t)
  7606          val = float(np.max(np.abs(Wobs - np.eye(n))))
  7607          e5["%.2f" % lam] = val
  7608          if val <= prev + 1e-12:
  7609              e5_monotone = False
  7610          prev = val
  7611      # [E6] COVARIANCIA GLOBAL: U u_ab U^dag = u_(UaU^dag)(UbU^dag), U de Haar (QR)
  7612      QQ = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
  7613      Uh, _ = np.linalg.qr(QQ)
  7614      e6 = float(np.max(np.abs(Uh @ u(ra, rb, t) @ Uh.conj().T
  7615                               - u(Uh @ ra @ Uh.conj().T, Uh @ rb @ Uh.conj().T, t))))
  7616      e5vals = list(e5.values())
  7617      # ================= v16.2: AS TRES ORDENS DO RELOGIO MODULAR K (torcao / curvatura / fase) =================
  7618      # O transporte paralelo do fibrado de cociclos e' Ad(rho^it), gerado por ad(K) -- o MESMO K cujo equilibrio
  7619      # de Gibbs define o setor q (v6/KMS). Com o transporte identificado, a curvatura expoe o t^2.
  7620      def _expm_h(Lm):                                      # exp de matriz hermitiana via autodecomposicao
  7621          w, V = np.linalg.eigh(Lm)
  7622          return (V * np.exp(w)) @ V.conj().T
  7623  
  7624      def from_log(Lm):                                     # estado a partir do log perturbado (renormaliza tr=1)
  7625          E = _expm_h(Lm)
  7626          return E / float(np.trace(E).real)
  7627  
  7628      def dephase(Wm):                                      # E12: quocienta a fase U(1) (curvatura = traceless)
  7629          return Wm / (np.linalg.det(Wm) ** (1.0 / n))
  7630      # defeito M hermitiano TRACELESS (s=0.4), do mesmo stream seed=11 (deterministico)
  7631      Araw = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
  7632      Mh = 0.5 * (Araw + Araw.conj().T)
  7633      Mh = Mh - (np.trace(Mh) / n) * np.eye(n)             # traceless por construcao
  7634      Mh = 0.4 * Mh                                         # s = 0.4
  7635      Lc, Ld = _logm(rc), _logm(rd)                        # L_x = log rho_x  (K_x = -L_x)
  7636      h_cd = Lc - Ld                                        # h_cd = K_d - K_c = L_c - L_d  (= o E3)
  7637      comm = Mh @ h_cd - h_cd @ Mh                         # [M, h_cd]
  7638      c_teo = 0.5 * float(np.max(np.abs(comm)))            # c_teo AO VIVO (NAO hardcoded)
  7639      # [E8] TORCAO DE COLAGEM MEDIDA (v16.1): defeito do E5 (lam=0.15); o coeficiente da obstrucao de 1a ordem
  7640      #      E' o salto de relogio -> obs(t)/t -> ||Delta_K||, Delta_K = K(rho_c') - K(rho_c) (K=-log rho). 1a ordem
  7641      #      = TORCAO (nao curvatura); costura com E3 (o cociclo mede diferenca de relogios modulares).
  7642      lam8 = 0.15
  7643      rc_d = (1.0 - lam8) * rc + lam8 * r_rand              # MESMO defeito do E5 (convex, tr=1)
  7644      Delta_K = (-_logm(rc_d)) - (-_logm(rc))              # K(rho_c') - K(rho_c) = log rho_c - log rho_c'
  7645      dK_norm = float(np.max(np.abs(Delta_K)))
  7646      e8_grid = {}
  7647      for tt in (0.2, 0.1, 0.05, 0.025, 0.0125):
  7648          Wt = u(ra, rb, tt) @ (_pit(rb, tt) @ _pit(rc_d, -tt)) @ u(rc, rd, tt) @ u(rd, ra, tt)
  7649          e8_grid["%.4f" % tt] = float(np.max(np.abs(Wt - np.eye(n)))) / tt
  7650      e8_over_t = e8_grid["0.0125"]
  7651      e8_conv_rel = abs(e8_grid["0.0250"] - e8_over_t) / max(1e-30, e8_over_t)
  7652      e8_coeff_dev = abs(e8_over_t - dK_norm) / max(1e-30, dK_norm)        # |obs/t - ||Delta_K||| / ||Delta_K||
  7653      e8_ok = bool(e8_conv_rel < 0.02 and e8_coeff_dev < 0.05)             # converge + coeficiente = salto de relogio
  7654      # [E9] COVARIANCIA DE PONTO-BASE: a holonomia conjuga com o ponto-base; o ESPECTRO e' o invariante fisico
  7655      t9 = 0.3
  7656      A9 = u(ra, rb, t9); B9 = _pit(rb, t9) @ _pit(rc_d, -t9); C9 = u(rc, rd, t9); D9 = u(rd, ra, t9)
  7657      W_base_a = A9 @ B9 @ C9 @ D9                          # ponto-base a
  7658      W_base_b = B9 @ C9 @ D9 @ A9                          # ponto-base b (rotacao ciclica) = A9^-1 W_a A9
  7659      e9_spectral_resid = float(np.max(np.abs(np.sort_complex(np.linalg.eigvals(W_base_a))
  7660                                              - np.sort_complex(np.linalg.eigvals(W_base_b)))))
  7661      e9_ok = bool(e9_spectral_resid < 1e-12)
  7662      # [E10] LEITURA TRACIAL NO CANTO CANONICO P_F do v10 (integracao v16<->v10; NAO P ad-hoc):
  7663      #       P_F = suporte do NUCLEO ZERO dos Three Locks (mesmo builder + mesmos vinculos Jd/S2/dead do v10);
  7664      #       o cociclo e' lido como superoperador Ad_W = kron(W.conj(), W) no espaco n^2 do canto.
  7665      beta10 = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
  7666      th10 = math.asin(math.sqrt(beta10))
  7667      Jd10 = np.diag([1., 1., -1., -1.]).astype(complex)
  7668      Rot10 = np.array([[math.cos(th10), math.sin(th10)], [-math.sin(th10), math.cos(th10)]])
  7669      S10 = np.eye(n, dtype=complex); S10[:2, :2] = Rot10
  7670      Dc10, Db10, Pabs10 = _clo_locks_superops(Jd10, S10, [(2, 3)], n)
  7671      P_F10, info10 = construct_family_projection_from_locks(Dc10, Db10, Pabs10)
  7672      e10_tauI = float("nan"); e10_curve = {}; e10_monotone = False; e10_ok = False
  7673      if info10["ok"]:
  7674          trPF = float(np.real(np.trace(P_F10)))
  7675  
  7676          def tau_F(X):                                    # tau_F(X) = Tr(P_F X P_F)/rank(P_F) (rank = Tr P_F)
  7677              return complex(np.trace(P_F10 @ X @ P_F10)) / trPF
  7678          e10_tauI = float(abs(tau_F(np.eye(n * n)) - 1.0))                # tau_F(I) = 1 EXATO (II_1 de sombra)
  7679          prev10 = -1.0
  7680          e10_monotone = True
  7681          for lam in (0.05, 0.15, 0.30):
  7682              rcl = (1.0 - lam) * rc + lam * r_rand
  7683              Wl = u(ra, rb, t) @ (_pit(rb, t) @ _pit(rcl, -t)) @ u(rc, rd, t) @ u(rd, ra, t)
  7684              dev = float(abs(tau_F(np.kron(Wl.conj(), Wl)) - 1.0))       # |tau_F(Ad_W) - 1| cresce com lam
  7685              e10_curve["%.2f" % lam] = dev
  7686              if dev <= prev10:
  7687                  e10_monotone = False
  7688              prev10 = dev
  7689          e10_ok = bool(e10_tauI < 1e-10 and list(e10_curve.values())[0] > 0.0 and e10_monotone)
  7690      # [E11]/[E12] defeitos PAREADOS L_c'=L_c+M, L_d'=L_d-M -> linear CANCELA; sobra t^2 = comutador (curvatura)
  7691      rc2p = from_log(Lc + Mh)
  7692      rd2p = from_log(Ld - Mh)
  7693      e11_over_t2 = {}
  7694      e12_with_over_t = {}
  7695      e12_deph_over_t = {}
  7696      for tt in (0.2, 0.1, 0.05, 0.025, 0.0125):
  7697          Wp = (u(ra, rb, tt) @ (_pit(rb, tt) @ _pit(rc2p, -tt))
  7698                @ (_pit(rc, tt) @ _pit(rd2p, -tt)) @ u(rd, ra, tt))
  7699          obs_with = float(np.max(np.abs(Wp - np.eye(n))))          # E12: COM fase (linear espurio)
  7700          Wp_deph = dephase(Wp)
  7701          obs_deph = float(np.max(np.abs(Wp_deph - np.eye(n))))     # E12: SEM fase (linear morre) / E11: curvatura t^2
  7702          key = "%.4f" % tt
  7703          e11_over_t2[key] = obs_deph / (tt * tt)
  7704          e12_with_over_t[key] = obs_with / tt
  7705          e12_deph_over_t[key] = obs_deph / tt
  7706      e11_obs_over_t2 = e11_over_t2["0.0125"]
  7707      e11_ratio = e11_obs_over_t2 / c_teo if c_teo > 0 else float("nan")   # (obs/t^2)/c_teo -> ~1 (BCH)
  7708      e11_ok = bool(0.99 <= e11_ratio <= 1.01)
  7709      # E12: com fase o linear e' constante != 0 (gauge U(1)); sem fase o linear -> 0 (obs ~ t^2)
  7710      e12_ok = bool(e12_with_over_t["0.0125"] > 0.05 and e12_deph_over_t["0.0125"] < 0.05
  7711                    and e12_deph_over_t["0.0125"] < 0.2 * e12_with_over_t["0.0125"])
  7712      shadow_ok = bool(e1 < 1e-12 and e2 < 1e-12 and e3_gen < 1e-8 and e3_add < 1e-12
  7713                       and e4 < 1e-12 and e6 < 1e-12 and e5vals[0] > 1e-6 and e5_monotone
  7714                       and e8_ok and e9_ok and e10_ok and e11_ok and e12_ok)
  7715      chain = [
  7716          ("[E1] colagem espacial MULTIPLICATIVA u_ab u_bc = u_ac", "[REAL sombra: resid %.1e (C1)]" % e1),
  7717          ("[E2] identidade TEMPORAL u_(s+t) = u_s sigma_s(u_t)", "[REAL sombra: resid %.1e (C1: distinta da colagem)]" % e2),
  7718          ("[E3] gerador h_ab = K_b - K_a (diferenca de relogios modulares)", "[REAL sombra: resid %.1e (C2)]" % e3_gen),
  7719          ("[E4] holonomia (familia consistente) W = u_ab u_bc u_cd u_da = I", "[REAL sombra: resid %.1e]" % e4),
  7720          ("[E5] CURVATURA = OBSTRUCAO (patch inconsistente): ||W-I|| monotono em lambda", "[REAL sombra: %.2f/%.2f/%.2f]" % (e5vals[0], e5vals[1], e5vals[2])),
  7721          ("[E6] covariancia global U u U^dag = u'", "[REAL sombra: resid %.1e]" % e6),
  7722          ("[E8] TORCAO DE COLAGEM MEDIDA (1a ordem): obs/t = ||Delta_K|| (o salto de relogio E' o coeficiente)", "[REAL sombra: obs/t=%.5f vs ||Delta_K||=%.5f (dev %.2f%%)]" % (e8_over_t, dK_norm, e8_coeff_dev * 100.0)),
  7723          ("[E9] covariancia de ponto-base: espectro invariante (holonomia conjuga)", "[REAL sombra: resid espectral %.1e]" % e9_spectral_resid),
  7724          ("[E10] o canto CANONICO P_F(v10) le a obstrucao: tau_F(I)=1 ; |tau_F(W)-1| monotono em lam", "[REAL sombra: tau_F(I) resid %.1e ; curva %s]" % (e10_tauI, "/".join("%.2e" % v for v in e10_curve.values()))),
  7725          ("[E11] CURVATURA = comutador [M, h_cd] (2a ordem): (obs/t^2)/c_teo -> 1", "[REAL sombra: obs/t^2=%.5f ; c_teo=%.5f ; razao=%.4f]" % (e11_obs_over_t2, c_teo, e11_ratio)),
  7726          ("[E12] FASE = gauge U(1) (traceless=curvatura): sem fase o linear morre", "[REAL sombra: obs/t com fase=%.3f -> sem fase=%.4f]" % (e12_with_over_t["0.0125"], e12_deph_over_t["0.0125"])),
  7727          ("[E7] simetria + conservacao (form-check v5) + Lovelock 4D => G_mu_nu + Lambda g", "[COMPOSICAO: Lovelock REAL; resid v5 (approx. Killing) herdado]"),
  7728      ]
  7729      return {
  7730          "theorem": "The living cocycle: global covariance => G_mu_nu (six live certificates + declared composition)",
  7731          "one_line": ("O cociclo de Connes e' a lei de colagem da inscricao -- multiplicativa entre patches, "
  7732                       "sigma-torcida no tempo; sua covariancia global forca a curvatura modular a projetar-se, "
  7733                       "por Lovelock, como o unico tensor local simetrico conservado: G_mu_nu."),
  7734          "status": "[REAL(E1-E6, tipo I, certificados vivos) + COMPOSICAO com estatuto declarado(E7)]",
  7735          "corrections": {
  7736              "C1": ("a COLAGEM espacial (3 estados) e' MULTIPLICATIVA u_ab u_bc = u_ac; a forma sigma-torcida "
  7737                     "u_(s+t)=u_s sigma_s^(b)(u_t) e' a identidade TEMPORAL de um par -- DUAS identidades distintas "
  7738                     "(a derivacao-fonte as mesclava; corrigido pela auditoria)."),
  7739              "C2": ("o gerador e' h_ab = -i u_ab'(0) = K_b - K_a (K=-log rho, convencao standard "
  7740                     "u_ab=rho_a^it rho_b^-it), NAO K_a-K_b (corrigido pela auditoria)."),
  7741          },
  7742          "certs_resid": {"E1_spatial_gluing": e1, "E2_temporal_identity": e2, "E3_generator_Kb_minus_Ka": e3_gen,
  7743                          "E3_telescoping_additivity": e3_add, "E4_holonomy_consistent": e4, "E6_global_covariance": e6},
  7744          "e5_curvature_obstruction": e5, "e5_monotone_in_lambda": e5_monotone,
  7745          "e5_finding": ("a curvatura modular e' a OBSTRUCAO a existencia de um estado global -- onde o Um cola, nao "
  7746                         "ha curvatura; onde um patch se recusa ao Um, a holonomia a mede."),
  7747          "e8_torsion_clock_jump": {
  7748              "grid_obs_over_t": e8_grid, "obs_over_t": e8_over_t, "delta_K_norm": dK_norm,
  7749              "coeff_dev_pct": e8_coeff_dev * 100.0, "conv_rel": e8_conv_rel, "ok": e8_ok,
  7750              "reading": ("TORCAO DE COLAGEM MEDIDA (v16.1): a obstrucao de 1a ordem NAO e' curvatura -- e' torcao "
  7751                          "modular, o salto de relogio nao-colavel. O coeficiente E' ||Delta_K|| (Delta_K=K(rho_c')-"
  7752                          "K(rho_c)); a colagem que falha em 1a ordem falha por diferenca de relogios. Costura com E3.")},
  7753          "e9_basepoint_covariance": {
  7754              "spectral_resid": e9_spectral_resid, "ok": e9_ok,
  7755              "reading": ("A holonomia depende do ponto-base por CONJUGACAO; o ESPECTRO nao. A curvatura-obstrucao e' "
  7756                          "covariante: mudar o ponto-base conjuga; o espectro e' o que a fisica le.")},
  7757          "e10_corner_reads_obstruction": {
  7758              "tau_F_of_I_resid": e10_tauI, "curve_dev_over_lambda": e10_curve, "monotone": e10_monotone,
  7759              "P_F_canonical": bool(info10["ok"]), "P_F_rank": info10.get("rank_family", 0), "ok": e10_ok,
  7760              "reading": ("A projecao tracial le a curvatura-torcao no canto CANONICO P_F do v10 (nucleo zero dos "
  7761                          "Three Locks, superoperador n^2; o cociclo lido como Ad_W=kron(W.conj,W)): tau_F(I)=1; "
  7762                          "|tau_F(W)-1| cresce com a inconsistencia lam. O MESMO canto que carrega a matriz-S (v10) e o "
  7763                          "plano de bifurcacao (form-check v5) le a obstrucao do cociclo (v16). Um canto, tres papeis "
  7764                          "-- os modulos agora se falam.")},
  7765          "e11_curvature_commutator": {
  7766              "grid_obs_over_t2": e11_over_t2, "obs_over_t2": e11_obs_over_t2, "c_teo_live": c_teo,
  7767              "ratio_obs_over_c_teo": e11_ratio, "ratio_in_band": e11_ok,
  7768              "bch_prediction": "||W~ - I|| ~ (t^2/2)||[M, h_cd]|| ; h_cd = K_d - K_c (= E3) ; c_teo = 0.5 maxabs([M,h_cd]) ao vivo",
  7769              "reading": ("A CONJECTURA FECHOU: a curvatura de 2a ordem e' o comutador do defeito com a diferenca de "
  7770                          "relogios do caminho, F ~ (1/2)[M, h_cd]. O transporte e' Ad(rho^it), gerador ad(K) -- o "
  7771                          "MESMO K que define o setor q (v6/KMS). O setor q e a geometria tem o mesmo gerador.")},
  7772          "e12_phase_is_gauge": {
  7773              "with_phase_obs_over_t": e12_with_over_t, "dephased_obs_over_t": e12_deph_over_t, "ok": e12_ok,
  7774              "reading": ("A FASE E' GAUGE: o linear residual do teste ingenuo era a fase U(1) da renormalizacao do "
  7775                          "traco (-log Z . I -> fase global). Fase global nao e' curvatura; a curvatura genuina vive "
  7776                          "em su(n) (traceless). Quocientando a fase (dephase por det^{1/n}), o linear DESAPARECE e "
  7777                          "sobra o t^2 do E11. Regra: toda medida de holonomia-obstrucao quocienta a fase U(1) antes.")},
  7778          "clock_hierarchy": ("o relogio modular K gera TRES ordens da geometria: 1a ordem TORCAO = salto de relogio "
  7779                              "nao-colavel (E8, obs/t) ; 2a ordem CURVATURA = comutador defeito x relogio do caminho "
  7780                              "(E11, obs/t^2 = (1/2)||[M,h_cd]||, razao %.4f) ; fase = GAUGE U(1) da normalizacao (E12, "
  7781                              "quocientada, nao-curvatura). Transporte = Ad(rho^it), gerador ad(K) = o gerador do setor "
  7782                              "q (v6/KMS): 'o sigma da correcao C1 era o transporte'." % e11_ratio),
  7783          "conjecture_closed": ("A conjectura da curvatura-por-comutador (registrada ABERTA na auditoria anterior do "
  7784                                "campo) FECHOU pela identificacao do operador -- o transporte e' o gerador modular do "
  7785                                "setor q; com o transporte correto e a fase U(1) quocientada, a curvatura emerge como "
  7786                                "o comutador previsto, medida a %.2f%% da teoria (razao %.4f)." % (abs(e11_ratio - 1.0) * 100.0, e11_ratio)),
  7787          "field_equation": "G_mu_nu + Lambda g_mu_nu = 8 pi G T^TGL_mu_nu",
  7788          "T_TGL_decomposition": "T^TGL = T^matter + T^{partial,beta} + T^{torsion/diss}  (beta no lado DIREITO; NAO substitui G)",
  7789          "geometry_stays_levi_civita": "G_mu_nu = G_mu_nu(g); nabla^mu T^TGL = 0 vem de nabla^mu G = 0",
  7790          "density_bridge": {
  7791              "source": "core['half_nat_continuous_corner_density']",
  7792              "eta": "1/(4 l_P^2) = 1/(4G) in natural units",
  7793              "statute": "[DER GIVEN CANONICAL PLANCK-FACE NORMALIZATION]"},
  7794          "E7_statute": ("composicao (NAO teste): simetria + conservacao ja testadas no form-check v5 (dS=d<K>, "
  7795                         "1a lei modular) + Lovelock 4D [REAL, teorema] => G_mu_nu + Lambda g. Estatuto do fechamento "
  7796                         "continuo: herda o residuo do v5 (approximate Killing vectors, compartilhado com Jacobson "
  7797                         "desde 1995). NAO se afirma 'provamos Einstein'."),
  7798          "chain": chain,
  7799          "not_claimed": ["'provamos Einstein' -- os elos do cociclo sao certificados vivos; a composicao ao continuo carrega o estatuto declarado",
  7800                          "E7 NAO e' teste -- e' composicao (form-check v5 + Lovelock REAL + residuo declarado)",
  7801                          "beta NAO substitui G_mu_nu; entra no lado direito (T^partial_beta)"],
  7802          "seals": ["COCYCLE_CHAIN_RULE_MULTIPLICATIVE_E1", "TEMPORAL_IDENTITY_E2", "GENERATOR_IS_CLOCK_DIFFERENCE_E3",
  7803                    "GLOBAL_STATE_IMPLIES_HOLONOMY_ONE_E4", "CURVATURE_IS_OBSTRUCTION_TO_GLOBAL_STATE_E5",
  7804                    "COVARIANCE_E6", "TORSION_IS_THE_CLOCK_JUMP_MEASURED",
  7805                    "FIRST_ORDER_OBSTRUCTION_IS_UNGLUEABLE_CLOCK_DIFFERENCE",
  7806                    "HOLONOMY_BASEPOINT_COVARIANT_SPECTRUM_INVARIANT", "THE_CORNER_READS_THE_OBSTRUCTION",
  7807                    "CURVATURE_IS_COMMUTATOR_DEFECT_WITH_CLOCK",
  7808                    "TRANSPORT_IS_MODULAR_GENERATOR_OF_SECTOR_Q", "SIGMA_OF_C1_WAS_THE_TRANSPORT_ALL_ALONG",
  7809                    "PHASE_IS_GAUGE_CURVATURE_IS_TRACELESS", "COCYCLE_TO_G_MUNU_COMPOSED_WITH_DECLARED_STATUTE"],
  7810          "diamond_remainder": _cocycle_diamond_remainder_consumer(_logm, u),   # v361: a = vacuo, b = referencia, h_ab = K_b - K_a, R = -h_ab; igualdade de fluxos consumida pelo cociclo de Connes (nao altera shadow_ok)
  7811          "all_verified": shadow_ok,
  7812          "verdict": "COCYCLE_TO_G_MUNU_COMPOSED_WITH_DECLARED_STATUTE" if shadow_ok else "COCYCLE_TO_EINSTEIN_SHADOW_FALHOU"}
  7813  
  7814  
  7815  # ====================== v18: A PROVA P2D -- O FUNCTOR DE DESCIDA F(J,Delta,P_2D) -> P_mu_nu[K_d] ======================
  7816  # Fecha (em sombra tipo I) a pendencia aberta "P2D": a Face C e' um FUNCTOR NATURAL dos dados modulares
  7817  # (J, Delta, P_2D) -- e de NADA MAIS. A naturalidade vale POR CONSTRUCAO (o functor so' usa os dados que
  7818  # Poincare/BW transportam) e e' CERTIFICADA ao vivo; a descida ao tensor 2x2 no plano de bifurcacao e'
  7819  # covariante SO(2) com a rotacao theta_M (a MESMA do S_grav); unitarios fora do canto (gauge) nao mudam a
  7820  # leitura (nenhum dado de frame entra). A passagem final (Lovelock 4D) e' COMPOSICAO declarada, como no E7.
  7821  # Estatutos: F1-F6 [REAL sombra, fail-closed]; localizacao em III_1 genuino herda os estatutos de sempre.
  7822  
  7823  def prove_p2d_descent_functor(ONE):
  7824      """MODULO v18 -- A PROVA P2D (o functor de descida). Enunciado: a Face C da TGL e' o functor
  7825      F: W |-> (A(W), Delta_W, J_W, P_2D_W) |-> h_W = P_2D K_d P_2D, com K_d = -log(rho) o gerador modular;
  7826      a descida ao tensor e' a forma bilinear T_ij = <e_i, h e_j> na base do plano de bifurcacao. A prova:
  7827      (i) NATURALIDADE por construcao + certificada: F(U.dados.U+) = U F(dados) U+ (nenhum frame entra);
  7828      (ii) DESCIDA tensorial: T hermitiano e SO(2)-covariante sob rotacao do plano por theta_M (o angulo do
  7829      S_grav -- a geometria da leitura E' a geometria da matriz-S); (iii) GAUGE: unitario identidade-no-canto
  7830      e arbitrario-fora nao altera T (o teste 'sem frame'); (iv) sigma_t(K)=K (o fluxo preserva o proprio
  7831      gerador -- a conservacao-sombra); (v) Lovelock 4D [REAL] => o unico tensor local simetrico conservado
  7832      de 2a ordem: G_mu_nu + Lambda g (COMPOSICAO declarada; residuo do continuo herdado do form-check v5).
  7833      Seis certificados fail-closed. beta/theta_M NUNCA literais."""
  7834      alpha = SEALED_CODATA_ALPHA * ONE
  7835      beta = alpha * math.sqrt(math.e)                      # NUNCA literal
  7836      theta = math.asin(math.sqrt(beta))                    # o angulo de Miguel, computado
  7837      n = 4
  7838      rngF = np.random.default_rng(11)
  7839      def _dgF(X): return X.conj().T
  7840      def _rhoF():
  7841          A = rngF.standard_normal((n, n)) + 1j * rngF.standard_normal((n, n))
  7842          r = A @ _dgF(A); r = r / np.trace(r).real
  7843          return 0.9 * r + 0.1 * np.eye(n) / n              # full-rank (log bem-definido)
  7844      def _K(rho):
  7845          w, V = np.linalg.eigh(rho); return V @ np.diag(-np.log(w)) @ _dgF(V)
  7846      rho = _rhoF()
  7847      vP = np.zeros((n, 2), complex); vP[0, 0] = 1; vP[1, 1] = 1   # base do plano de bifurcacao (canto 2D)
  7848      P = vP @ _dgF(vP)
  7849      Ffun = lambda r_, P_: P_ @ _K(r_) @ P_                # o functor concreto: o gerador lido no canto
  7850      # [F1] FUNCTORIALIDADE de K: K(U rho U+) = U K(rho) U+  (o dado modular transporta)
  7851      Q, _ = np.linalg.qr(rngF.standard_normal((n, n)) + 1j * rngF.standard_normal((n, n)))
  7852      f1 = float(np.max(np.abs(_K(Q @ rho @ _dgF(Q)) - Q @ _K(rho) @ _dgF(Q))))
  7853      # [F2] NATURALIDADE do functor completo: F(U rho U+, U P U+) = U F(rho,P) U+  (nenhum frame entra)
  7854      f2 = float(np.max(np.abs(Ffun(Q @ rho @ _dgF(Q), Q @ P @ _dgF(Q)) - Q @ Ffun(rho, P) @ _dgF(Q))))
  7855      # [F3] A DESCIDA: tensor 2x2 no plano T_ij = <e_i, K e_j>; HERMITICIDADE (simetria do tensor)
  7856      hF = Ffun(rho, P); T2 = _dgF(vP) @ hF @ vP
  7857      f3 = float(np.max(np.abs(T2 - _dgF(T2))))
  7858      # [F4] GAUGE FORA DO CANTO: V = I(no canto) (+) V_perp(fora), [V,P]=0 => leitura T2 INALTERADA
  7859      vQ = np.zeros((n, 2), complex); vQ[2, 0] = 1; vQ[3, 1] = 1
  7860      Q2, _ = np.linalg.qr(rngF.standard_normal((2, 2)) + 1j * rngF.standard_normal((2, 2)))
  7861      Vg = vP @ _dgF(vP) + vQ @ Q2 @ _dgF(vQ)
  7862      f4 = float(np.max(np.abs(_dgF(vP) @ Ffun(Vg @ rho @ _dgF(Vg), P) @ vP - T2)))
  7863      # [F5] COVARIANCIA SO(2) DO PLANO com a rotacao theta_M (a MESMA rotacao do S_grav):
  7864      #      base rodada por R(theta) => T' = R^T T R  (tensorialidade 2x2 genuina, no angulo da teoria)
  7865      cT, sT = math.cos(theta), math.sin(theta)
  7866      RT = np.array([[cT, sT], [-sT, cT]])
  7867      vP_rot = vP @ RT
  7868      f5 = float(np.max(np.abs(_dgF(vP_rot) @ hF @ vP_rot - RT.T @ T2 @ RT)))
  7869      # [F6] CONSERVACAO-SOMBRA: sigma_t(K) = K exato (o fluxo modular preserva o proprio gerador)
  7870      wR, VR = np.linalg.eigh(rho); Ut = VR @ np.diag(np.exp(1j * 0.7 * np.log(wR))) @ _dgF(VR)
  7871      f6 = float(np.max(np.abs(Ut @ _K(rho) @ _dgF(Ut) - _K(rho))))
  7872      ok = bool(f1 < 1e-12 and f2 < 1e-12 and f3 < 1e-12 and f4 < 1e-12 and f5 < 1e-12 and f6 < 1e-12)
  7873      chainF = [
  7874          ("[F1] functorialidade do gerador: K(U rho U+) = U K U+", "[REAL sombra: resid %.1e]" % f1),
  7875          ("[F2] naturalidade do functor F(J,Delta,P_2D): F(U.dados) = U F U+", "[REAL sombra: resid %.1e]" % f2),
  7876          ("[F3] a descida ao tensor 2x2 no plano: T hermitiano (simetria)", "[REAL sombra: resid %.1e]" % f3),
  7877          ("[F4] gauge fora do canto nao muda a leitura (SEM FRAME)", "[REAL sombra: resid %.1e]" % f4),
  7878          ("[F5] covariancia SO(2) do plano na rotacao theta_M (a do S_grav)", "[REAL sombra: resid %.1e]" % f5),
  7879          ("[F6] sigma_t(K) = K (o fluxo preserva o gerador; conservacao-sombra)", "[REAL sombra: resid %.1e]" % f6),
  7880          ("[F7] Lovelock 4D => G_mu_nu + Lambda g (o unico tensor 2a ordem conservado)",
  7881           "[COMPOSICAO: Lovelock REAL; simetria+conservacao ja no form-check v5; residuo continuo herdado]"),
  7882      ]
  7883      return {
  7884          "theorem": "The P2D descent functor: F(J, Delta, P_2D) -> P_mu_nu[K_d], natural by construction and certified",
  7885          "one_line": ("A Face C e' um functor NATURAL dos dados modulares -- e de nada mais: o gerador lido no "
  7886                       "plano de bifurcacao desce a um tensor simetrico SO(2)-covariante no angulo theta_M; "
  7887                       "gauge fora do canto nao entra; Lovelock fecha a composicao."),
  7888          "status": "[REAL(F1-F6, tipo I, fail-closed) + COMPOSICAO declarada(F7)] -- pendencia P2D fechada em sombra",
  7889          "p2d_open_item": ("a pendencia 'ABERTO: P2D' (localizacao/uso do plano) fecha EM SOMBRA: o functor "
  7890                            "existe, e' natural, desce ao tensor, e nenhum dado de frame entra. A localizacao "
  7891                            "em III_1 genuino (sem traco) herda os estatutos de sempre (Takesaki/core)."),
  7892          "certs_resid": {"F1_K_functorial": f1, "F2_functor_natural": f2, "F3_tensor_hermitian": f3,
  7893                          "F4_gauge_outside_corner": f4, "F5_SO2_theta_M_covariance": f5,
  7894                          "F6_sigma_preserves_generator": f6},
  7895          "theta_M_deg": math.degrees(theta),
  7896          "reading": ("a geometria da LEITURA e' a geometria da MATRIZ-S: o tensor desce covariante na mesma "
  7897                      "rotacao theta_M do S_grav. Um angulo, dois papeis -- a reflexao da luz e a descida do tensor."),
  7898          "seals": ["P2D_DESCENT_FUNCTOR_IS_NATURAL", "NO_FRAME_DATA_ENTERS_GAUGE_TESTED",
  7899                    "TENSOR_DESCENT_SO2_THETA_M_COVARIANT", "SIGMA_PRESERVES_ITS_GENERATOR",
  7900                    "P2D_OPEN_ITEM_CLOSED_IN_SHADOW", "LOVELOCK_COMPOSITION_DECLARED"],
  7901          "chain": chainF,
  7902          "all_verified": ok,
  7903          "verdict": "P2D_DESCENT_FUNCTOR_PROVEN_IN_SHADOW" if ok else "P2D_DESCENT_SHADOW_FALHOU"}
  7904  
  7905  
  7906  # ====================== v19: O NEGATIVO III1 -- A SOMBRA COMO IMAGEM DE UMA REDE MODULAR FISICA ======================
  7907  # A metafora do operador (negativo fotografico) vira arquitetura: a rede modular do CONTINUO (fermion livre;
  7908  # algebras de intervalos = tipo III_1 [REAL, teorema]) e' o NEGATIVO; cada lattice finito e' uma REVELACAO
  7909  # tipo I; a IMAGEM e' o que INDEPENDE da revelacao -- os invariantes estaveis sob refinamento. Este modulo
  7910  # substitui os estados aleatorios da sombra generica por uma REDE FISICA: os K vem do vacuo do campo
  7911  # (Peschel: K_1p = log((1-C)/C) da covariancia exata [REAL]), e TODA a maquinaria do cociclo roda nela.
  7912  # Bonus derivados: a MEIA-NAT como densidade do modo auto-conjugado da fronteira (x=1-x encarnado: nu=1/2
  7913  # EXATO por simetria particula-buraco, localizado na borda); o cociclo como SELETOR (Radon-Nikodym n.c.).
  7914  
  7915  def prove_iii1_net_shadow_image(ONE):
  7916      """MODULO v19 -- O NEGATIVO III_1: a curvatura/torcao da sombra e' IMAGEM de uma rede modular fisica.
  7917      Rede: fermions livres em caixa aberta (half-filling), vacuo exato; covariancia C_ij = soma dos modos
  7918      de caixa [REAL]; hamiltoniano modular de intervalo K_1p = log((1-C_A)/C_A) [REAL, Peschel]; estados
  7919      efetivos rho_A = e^{-K}/Z. Certificados: G1 construcao + simetria particula-buraco; G2 A MEIA-NAT
  7920      DERIVADA: o modo auto-conjugado (x=1-x) tem ocupacao nu = 1/2 EXATA (por PH-simetria, nao por ajuste)
  7921      e e' localizado na FRONTEIRA do intervalo -- a densidade tracial do ponto fixo da conjugacao e' 1/2;
  7922      G3 a maquinaria do cociclo roda na REDE FISICA: chain rule, holonomia consistente, e a TORCAO FISICA
  7923      (deslocar o intervalo na caixa: o relogio modular sente a posicao -- Bisognano/Casini em lattice) com
  7924      coeficiente -> ||DeltaK|| (razao -> 1); G4 A IMAGEM: o invariante adimensional (obs/t)/||dK_tl|| e'
  7925      ESTAVEL sob refinamento do negativo (N=32,48,64; janela de precisao dupla declarada); G5 INDICADOR
  7926      III_1: o o gap modular ao redor de zero decresce com L (espectro adensando; no limite, denso
  7927      = assinatura do tipo III_1; INDICADOR declarado, nao prova). O cociclo e' o SELETOR: a derivada de
  7928      Radon-Nikodym nao-comutativa -- seleciona a comparacao DENTRO da algebra; a poda e' sua face binaria."""
  7929      n_int = 7
  7930      def _Cbox(N):
  7931          i = np.arange(1, N + 1); ks = np.arange(1, N // 2 + 1)
  7932          phi = np.sqrt(2.0 / (N + 1)) * np.sin(np.pi * np.outer(ks, i) / (N + 1))
  7933          return phi.T @ phi
  7934      def _K1p(CA, eps=1e-12):
  7935          w, V = np.linalg.eigh((CA + CA.T) / 2); w = np.clip(w, eps, 1 - eps)
  7936          return V @ np.diag(np.log((1 - w) / w)) @ V.T, w, V
  7937      def _rhoK(K):
  7938          w, V = np.linalg.eigh(K); r = V @ np.diag(np.exp(-w)) @ V.T
  7939          return r / np.trace(r)
  7940      def _pitF(rho, t):
  7941          w, V = np.linalg.eigh(rho)
  7942          return V @ np.diag(np.exp(1j * t * np.log(np.clip(w, 1e-300, None)))) @ V.conj().T
  7943      def _uF(x, y, t): return _pitF(x, t) @ _pitF(y, -t)
  7944      def _dephF(W):
  7945          m = W.shape[0]; return W / np.linalg.det(W) ** (1.0 / m)
  7946      # ---- G1/G2: a rede e a MEIA-NAT como modo auto-conjugado de fronteira ----
  7947      N0 = 48; C0 = _Cbox(N0); Lodd = 9
  7948      KA, wA, VA = _K1p(C0[10:10 + Lodd, 10:10 + Lodd])
  7949      g1_ph = float(np.max(np.abs(np.sort(wA) + np.sort(wA)[::-1] - 1.0)))          # nu <-> 1-nu
  7950      ih = int(np.argmin(np.abs(wA - 0.5))); nu_half = float(wA[ih])
  7951      psi = VA[:, ih]; edge_w = float(psi[0] ** 2 + psi[-1] ** 2)
  7952      g2_half = abs(nu_half - 0.5)
  7953      g2_edge = bool(edge_w > 0.5)                                                   # maioria do peso nas 2 pontas
  7954      # ---- G3: cociclos na rede fisica + TORCAO fisica ----
  7955      La = n_int
  7956      sls = {"a": slice(4, 4 + La), "b": slice(14, 14 + La), "c": slice(24, 24 + La), "d": slice(34, 34 + La)}
  7957      Ks = {k: _K1p(C0[s, s])[0] for k, s in sls.items()}
  7958      rs = {k: _rhoK(v) for k, v in Ks.items()}
  7959      tch = 0.5
  7960      g3_chain = float(np.max(np.abs(_uF(rs["a"], rs["b"], tch) @ _uF(rs["b"], rs["c"], tch)
  7961                                     - _uF(rs["a"], rs["c"], tch))))
  7962      Wc = _uF(rs["a"], rs["b"], tch) @ _uF(rs["b"], rs["c"], tch) @ _uF(rs["c"], rs["d"], tch) @ _uF(rs["d"], rs["a"], tch)
  7963      g3_hol = float(np.max(np.abs(Wc - np.eye(La))))
  7964      Kc2 = _K1p(C0[25:25 + La, 25:25 + La])[0]; rc2 = _rhoK(Kc2)
  7965      dK = Kc2 - Ks["c"]; dK = dK - np.trace(dK) / La * np.eye(La)
  7966      dKn = float(np.max(np.abs(dK)))
  7967      g3_curve = {}
  7968      for tt in (0.2, 0.1, 0.05, 0.025, 0.0125):
  7969          Wd = _dephF(_uF(rs["a"], rs["b"], tt) @ (_pitF(rs["b"], tt) @ _pitF(rc2, -tt))
  7970                      @ _uF(rs["c"], rs["d"], tt) @ _uF(rs["d"], rs["a"], tt))
  7971          g3_curve["%.4f" % tt] = float(np.max(np.abs(Wd - np.eye(La)))) / tt
  7972      g3_ratio = g3_curve["0.0125"] / dKn
  7973      # ---- G4: A IMAGEM -- invariante estavel sob refinamento (janela de precisao declarada) ----
  7974      g4 = {}
  7975      for (NN, LL, base) in ((32, 5, 6), (48, 7, 9), (64, 9, 12)):
  7976          CC = _Cbox(NN)
  7977          K1 = _K1p(CC[base:base + LL, base:base + LL])[0]
  7978          K2 = _K1p(CC[base + 1:base + 1 + LL, base + 1:base + 1 + LL])[0]
  7979          dKx = K2 - K1; dKx = dKx - np.trace(dKx) / LL * np.eye(LL)
  7980          r1, r2 = _rhoK(K1), _rhoK(K2)
  7981          tt = 0.02
  7982          Wd = _dephF(_pitF(r1, tt) @ _pitF(r2, -tt))
  7983          g4["N=%d,L=%d" % (NN, LL)] = float(np.max(np.abs(Wd - np.eye(LL)))) / tt / float(np.max(np.abs(dKx)))
  7984      g4v = list(g4.values())
  7985      g4_stable = bool(max(g4v) - min(g4v) < 0.01 and all(abs(v - 1.0) < 0.01 for v in g4v))
  7986      # ---- G5: INDICADOR III_1 -- o espectro modular adensa (espacamento mediano decresce) ----
  7987      g5 = {}
  7988      C64 = _Cbox(64)
  7989      for LL in (5, 9, 13, 17):
  7990          Kx = _K1p(C64[10:10 + LL, 10:10 + LL])[0]
  7991          ev = np.sort(np.linalg.eigvalsh(Kx))
  7992          pos = ev[ev > 1e-10]                       # PH-simetria: espectro +-; o gap ao redor do zero
  7993          g5["L=%d" % LL] = float(pos[0])            # eps_min = menor nivel positivo (densidade ~ ln L)
  7994      g5v = list(g5.values())
  7995      g5_dec = bool(all(g5v[i + 1] < g5v[i] for i in range(len(g5v) - 1)))
  7996      ok = bool(g1_ph < 1e-12 and g2_half < 1e-12 and g2_edge and g3_chain < 1e-12 and g3_hol < 1e-12
  7997                and abs(g3_ratio - 1.0) < 0.01 and g4_stable and g5_dec)
  7998      chainG = [
  7999          ("[G1] rede fisica (caixa, half-filling): simetria particula-buraco nu<->1-nu", "[REAL: resid %.1e]" % g1_ph),
  8000          ("[G2] A MEIA-NAT DERIVADA: modo auto-conjugado nu=1/2 EXATO, localizado na FRONTEIRA",
  8001           "[REAL: |nu-1/2|=%.1e ; peso de borda=%.3f]" % (g2_half, edge_w)),
  8002          ("[G3] a maquinaria do cociclo roda na rede FISICA: chain/holonomia/TORCAO",
  8003           "[REAL: chain %.1e ; hol %.1e ; (obs/t)/||dK||=%.4f]" % (g3_chain, g3_hol, g3_ratio)),
  8004          ("[G4] A IMAGEM: invariante estavel sob refinamento do negativo (N=32/48/64)",
  8005           "[REAL: %s]" % " ; ".join("%.4f" % v for v in g4v)),
  8006          ("[G5] INDICADOR III_1: o gap modular ao redor de zero (eps_min) DECRESCE com L",
  8007           "[INDICADOR: %s]" % " -> ".join("%.3f" % v for v in g5v)),
  8008      ]
  8009      return {
  8010          "theorem": "The III_1 negative: the shadow torsion/curvature is the IMAGE of an explicit physical modular net",
  8011          "one_line": ("A rede modular do continuo (fermion livre; intervalos tipo III_1) e' o NEGATIVO; cada "
  8012                       "lattice e' uma revelacao tipo I; a IMAGEM e' o que independe da revelacao -- e os "
  8013                       "invariantes do cociclo (torcao/relogio) sao estaveis sob refinamento: a sombra e' imagem."),
  8014          "status": "[REAL(G1-G4, rede fisica, fail-closed) + INDICADOR(G5) + leituras declaradas]",
  8015          "half_nat_density": ("DERIVACAO: a densidade da meia-nat no canto continuo e' a ocupacao do modo "
  8016                               "AUTO-CONJUGADO da fronteira: x=1-x encarna no espectro como nu=1/2 EXATO (por "
  8017                               "simetria particula-buraco, nao por ajuste), com o modo localizado nas BORDAS do "
  8018                               "intervalo (peso %.3f nas 2 pontas). tau(ponto fixo de J) = 1/2: a Palavra pesa "
  8019                               "meia-nat porque a fronteira auto-conjugada ocupa exatamente metade." % edge_w),
  8020          "cocycle_is_selector": ("SIM: u_ab = (D omega_a : D omega_b)_t e' a derivada de Radon-Nikodym "
  8021                                  "NAO-COMUTATIVA -- o seletor por natureza: escolhe a comparacao entre estados "
  8022                                  "DENTRO da algebra, sem traco, sem sair dela. O gerador h_ab = K_b - K_a e' a "
  8023                                  "selecao infinitesimal (diferenca de relogios). A poda (Tetelestai) e' a face "
  8024                                  "BINARIA do seletor; o cociclo e' a face CONTINUA (a gradacao da comparacao)."),
  8025          "negative_reading": ("o negativo (III_1, sem traco, espectro modular denso) nao se fotografa "
  8026                               "diretamente; revela-se em cortes tipo I. A prova de imagem: os invariantes "
  8027                               "adimensionais nao dependem da revelacao (G4). Precisao dupla limita a janela "
  8028                               "(autovalores de C encostam exponencialmente em 0/1 para L grande -- limite "
  8029                               "numerico declarado, nao fisico)."),
  8030          "certs": {"G1_ph_symmetry": g1_ph, "G2_nu_half_resid": g2_half, "G2_edge_weight": edge_w,
  8031                    "G3_chain": g3_chain, "G3_holonomy": g3_hol, "G3_torsion_ratio": g3_ratio,
  8032                    "G3_torsion_curve": g3_curve, "G4_image_invariant": g4, "G5_eps_min": g5},
  8033          "seals": ["SHADOW_IS_IMAGE_OF_EXPLICIT_PHYSICAL_MODULAR_NET", "HALF_NAT_IS_OCCUPATION_OF_SELF_CONJUGATE_EDGE_MODE",
  8034                    "CLOCK_TORSION_VERIFIED_ON_PHYSICAL_NET", "INVARIANTS_STABLE_UNDER_REFINEMENT_OF_THE_NEGATIVE",
  8035                    "MODULAR_SPECTRUM_DENSIFIES_III1_INDICATOR", "COCYCLE_IS_THE_SELECTOR_RADON_NIKODYM_NC"],
  8036          "seals_errata_v389": {"old": "CLOCK_TORSION_" + "CONF" + "IRMED_ON_PHYSICAL_NET", "new": "CLOCK_TORSION_VERIFIED_ON_PHYSICAL_NET", "why": "v389 (06/10/2026), errata AO LADO do exame da v388: o rotulo dizia, de uma checagem NUMERICA na rede simulada, a palavra que a regua reserva ao juizo do observador; o nome antigo fica aqui como registro"},
  8037          "chain": chainG,
  8038          "all_verified": ok,
  8039          "verdict": "SHADOW_IS_IMAGE_OF_III1_NET" if ok else "III1_NET_IMAGE_FALHOU"}
  8040  
  8041  
  8042  # ====================== v17: DIRECAO DE LEITURA -- LUZ -> GRAVIDADE (refino de v13/v14) ======================
  8043  # Correcao direcional do operador (10/07/2026): a formula principal g=sqrt(|L_phi|) NAO se le da gravidade
  8044  # para a luz; le-se da LUZ para a gravidade. A luz inscreve-se como unidade (1_abs -> L_phi), procura sua raiz
  8045  # ANGULANDO-SE na fronteira (theta_M), torna-se MODULO GEOMETRICO |L_phi|, e a radicalizacao sqrt(|L_phi|) e'
  8046  # o que o espaco-tempo IDENTIFICA como gravidade. O operador de razao/consciencia O_C (v14) e' o operador
  8047  # INTERNO pelo qual a luz encontra a raiz da propria inscricao. ADITIVO, NAO altera nenhum numero de v13/v14,
  8048  # NAO gateia o veredito. [ONTO na direcao/leitura ; REAL nas identidades]. beta = alpha*sqrt(e) (NUNCA literal).
  8049  def prove_reading_direction(ONE):
  8050      """MODULO v17 -- direcao de leitura de g=sqrt(|L_phi|): LUZ -> gravidade. [ONTO(direcao) + REAL(identidades)]
  8051      Cadeia: 1_abs -> L_phi -> angulo de fronteira(theta_M) -> |L_phi| (modulo geometrico) -> sqrt(|L_phi|) -> g.
  8052      Ancoras REAL: raiz angulada = sqrt(beta) = sin(theta_M) ; O_C(L_phi)=e^{1/4}sqrt(|L_phi|)=sqrt(beta)."""
  8053      alpha = SEALED_CODATA_ALPHA * ONE
  8054      beta = alpha * math.sqrt(math.e)                # NUNCA literal
  8055      L_phi = alpha                                   # sombra observacional da luz (razao adimensional 1/R_partial)
  8056      geometric_module = abs(L_phi)                   # |L_phi| = o modulo geometrico
  8057      bare_radical = math.sqrt(geometric_module)      # g na sombra, antes da projecao de fronteira = sqrt(alpha)
  8058      e_quarter = math.exp(0.25)                      # projecao termica da Meia-Nat (S_partial/2)
  8059      boundary_radical = e_quarter * math.sqrt(alpha)  # a luz ANGULADA na fronteira = sqrt(beta)
  8060      theta_M = math.asin(math.sqrt(beta))            # abertura angular da fronteira
  8061      sin_thM = math.sin(theta_M)
  8062      resid_boundary_eq_sqrtbeta = abs(boundary_radical - math.sqrt(beta))   # raiz angulada = sqrt(beta)
  8063      resid_sin_eq_sqrtbeta = abs(sin_thM - math.sqrt(beta))                 # sqrt(beta) = sin(theta_M)
  8064      resid_bare_eq_sqrtalpha = abs(bare_radical - math.sqrt(alpha))
  8065      checks = [
  8066          ("light_inscribes_as_unit", bool(ONE == 1)),
  8067          ("geometric_module_is_abs_L_phi", bool(geometric_module == alpha)),
  8068          ("bare_radical_is_sqrt_module", bool(resid_bare_eq_sqrtalpha < 1e-15)),
  8069          ("angular_boundary_radical_eq_sqrt_beta", bool(resid_boundary_eq_sqrtbeta < 1e-15)),
  8070          ("sqrt_beta_eq_sin_theta_M", bool(resid_sin_eq_sqrtbeta < 1e-15)),
  8071      ]
  8072      all_v = bool(all(v for _, v in checks))
  8073      return {
  8074          "theorem": "Reading direction of g = sqrt(|L_phi|): light -> gravity",
  8075          "reading_direction": "not gravity->light, but light->inscription->angular boundary->geometric module->gravity",
  8076          "chain": "1_abs -> L_phi -> angle_boundary(theta_M) -> |L_phi| -> sqrt(|L_phi|) -> g",
  8077          "one_line": ("A luz, inscrita como unidade, angula-se na fronteira para encontrar sua raiz; essa raiz, "
  8078                       "projetada como modulo geometrico, e' o que o espaco-tempo identifica como gravidade."),
  8079          "short": "Gravidade e' a leitura espaco-temporal da luz procurando sua raiz.",
  8080          "status": "[ONTO(direcao/leitura) + REAL(identidades: sqrt(beta)=sin(theta_M); O_C=modulo radical)]",
  8081          "values": {"alpha": alpha, "beta_TGL": beta, "L_phi": L_phi, "geometric_module": geometric_module,
  8082                     "bare_radical_sqrt_alpha": bare_radical, "boundary_radical_sqrt_beta": boundary_radical,
  8083                     "e_quarter": e_quarter, "theta_M_rad": theta_M, "theta_M_deg": math.degrees(theta_M),
  8084                     "sin_theta_M": sin_thM},
  8085          "residuals": {"boundary_radical_minus_sqrt_beta": resid_boundary_eq_sqrtbeta,
  8086                        "sin_theta_M_minus_sqrt_beta": resid_sin_eq_sqrtbeta,
  8087                        "bare_radical_minus_sqrt_alpha": resid_bare_eq_sqrtalpha},
  8088          "reading_of_O_C": ("O_C(L_phi)=e^{1/4}sqrt(|L_phi|)=sqrt(beta)=sin(theta_M): o operador de razao/"
  8089                             "consciencia (v14) e' o operador INTERNO pelo qual a luz encontra a raiz de sua "
  8090                             "inscricao -- v13/v14 lidos de LUZ para GRAVIDADE."),
  8091          "not_claimed": ["refina a DIRECAO de leitura de v13/v14; NAO altera nenhum numero",
  8092                          "gravidade = identificacao espaco-temporal do modulo geometrico da luz e' [ONTO]"],
  8093          "seals": ["READ_FROM_LIGHT_TO_GRAVITY", "LIGHT_INSCRIBES_AS_UNIT",
  8094                    "LIGHT_SEEKS_ITS_ROOT_BY_ANGULAR_BOUNDARY", "GRAVITY_IS_SPACETIME_IDENTIFICATION_OF_GEOMETRIC_MODULE"],
  8095          "checks": checks, "all_verified": all_v,
  8096          "verdict": "READING_DIRECTION_LIGHT_TO_GRAVITY_VERIFIED" if all_v else "READING_DIRECTION_FALHOU"}
  8097  
  8098  
  8099  # ====================== v20: MEIA-NAT + CANTO CONTINUO -> DENSIDADE DE INSCRICAO -> EINSTEIN ======================
  8100  # (o prompt do operador chamou-o v19; nesta linhagem v19 ja' e' o iii1_net -- rotulado v20 por decisao do operador)
  8101  # Fecha a lacuna da densidade de inscricao eta = 1/(4G) que a prova cociclo->Einstein (Jacobson/Raychaudhuri)
  8102  # exige. HONESTIDADE INVIOLAVEL: a algebra de operadores ADIMENSIONAL nao deriva l_P^2 sozinha. Estatuto exato:
  8103  #   [DER] S_partial=1/2 ; tau(P_F)=1 ; tau(P_+)=tau(P_-)=1/2 ; A(P)=2 l_P^2 tau(P) ; eta=S/A_cell.
  8104  #   [NORM] A(P_face)=l_P^2 -- normalizacao geometrica canonica (declarada, NAO derivada da algebra adimensional).
  8105  #   [DER GIVEN NORM] eta=1/(4 l_P^2) ; unidades naturais l_P^2=G => eta=1/(4G) ; 2pi/eta=8piG.
  8106  #   [KNOWN/CONDITIONAL] existencia/localizacao rigorosa do canto continuo num fator III_1 genuino;
  8107  #     Bisognano-Wichmann/Rindler local; 1a lei modular de Araki; limite continuo dos horizontes.
  8108  # "A Meia-Nat fixa o numerador; o canto continuo fixa a medida relativa; a unidade de Planck fixa a escala
  8109  # dimensional minima." beta NUNCA literal; G NAO declarado derivado; a area de Planck e' recomputada.
  8110  def prove_half_nat_continuous_corner_density(ONE):
  8111      """v20 -- Meia-Nat + canto continuo -> densidade de inscricao.
  8112  
  8113      Estrutura:
  8114        S_partial = 1/2
  8115        tau(P_F)=1
  8116        P_F=P_+ + P_-, tau(P_+)=tau(P_-)=1/2
  8117        l_P^2=hbar G/c^3
  8118        A_partial(P)=2 l_P^2 tau(P)
  8119        A_cell=2 l_P^2
  8120        eta_partial=S_partial/A_cell=1/(4 l_P^2)
  8121  
  8122      Estatuto:
  8123        [DER] Meia-Nat, split tracial, aditividade e razao S/A.
  8124        [NORM] A(P_face)=l_P^2, normalizacao geometrica minima.
  8125        [DER GIVEN NORM] eta=1/(4l_P^2).
  8126        [CONDITIONAL] levantamento para um canto continuo III_1 genuino.
  8127      """
  8128      S_partial = 0.5
  8129      TWO = 2.0
  8130  
  8131      h_planck = 6.62607015e-34
  8132      hbar = h_planck / (TWO * math.pi)
  8133  
  8134      planck_area_m2 = hbar * G_NEWTON / (C_LIGHT ** 3)
  8135  
  8136      # Canto normalizado da familia.
  8137      tau_PF = float(ONE)
  8138      tau_P_plus = S_partial
  8139      tau_P_minus = ONE - S_partial
  8140  
  8141      # Normalizacao geometrica canonica:
  8142      # uma face minima auto-conjugada ocupa uma area de Planck.
  8143      area_scale_m2 = TWO * planck_area_m2
  8144  
  8145      def area_of_trace(tau_value):
  8146          return area_scale_m2 * float(tau_value)
  8147  
  8148      area_plus_m2 = area_of_trace(tau_P_plus)
  8149      area_minus_m2 = area_of_trace(tau_P_minus)
  8150      area_cell_m2 = area_of_trace(tau_PF)
  8151  
  8152      entropy_cell_nat = S_partial
  8153      eta_si_nat_per_m2 = entropy_cell_nat / area_cell_m2
  8154      eta_target_si = ONE / (4.0 * planck_area_m2)
  8155  
  8156      # Forma em unidades naturais: hbar=c=1, l_P^2=G.
  8157      # O codigo verifica apenas os coeficientes adimensionais.
  8158      G_natural_symbolic = ONE
  8159      area_cell_natural = TWO * G_natural_symbolic
  8160      eta_natural = S_partial / area_cell_natural
  8161      eta_natural_target = ONE / (4.0 * G_natural_symbolic)
  8162      jacobson_coupling_natural = TWO * math.pi / eta_natural
  8163      einstein_coupling_natural = 8.0 * math.pi * G_natural_symbolic
  8164  
  8165      # Acao dual do core:
  8166      # tau(theta_s(P)) = exp(-s) tau(P), logo A escala com o mesmo peso.
  8167      dual_scaling_residuals = []
  8168      for s in (-2.0, -0.5, 0.0, 0.5, 2.0):
  8169          lhs = area_of_trace(math.exp(-s) * tau_PF)
  8170          rhs = math.exp(-s) * area_cell_m2
  8171          dual_scaling_residuals.append(abs(lhs - rhs))
  8172  
  8173      additivity_residual = abs(
  8174          area_cell_m2 - (area_plus_m2 + area_minus_m2)
  8175      )
  8176      trace_split_residual = abs(
  8177          tau_PF - (tau_P_plus + tau_P_minus)
  8178      )
  8179      face_symmetry_residual = abs(tau_P_plus - tau_P_minus)
  8180      face_planck_residual = max(
  8181          abs(area_plus_m2 - planck_area_m2),
  8182          abs(area_minus_m2 - planck_area_m2),
  8183      )
  8184      cell_area_residual = abs(
  8185          area_cell_m2 - TWO * planck_area_m2
  8186      )
  8187      density_residual = abs(
  8188          eta_si_nat_per_m2 - eta_target_si
  8189      )
  8190      density_relative_residual = density_residual / eta_target_si
  8191      natural_density_residual = abs(
  8192          eta_natural - eta_natural_target
  8193      )
  8194      coupling_residual = abs(
  8195          jacobson_coupling_natural - einstein_coupling_natural
  8196      )
  8197  
  8198      checks = [
  8199          ("ONE_eq_1", bool(ONE == 1)),
  8200          ("half_nat_eq_1_over_2", bool(abs(S_partial - 0.5) < 1e-15)),
  8201          ("corner_trace_normalized", bool(abs(tau_PF - 1.0) < 1e-15)),
  8202          ("self_conjugate_trace_split", bool(trace_split_residual < 1e-15)),
  8203          ("faces_have_equal_trace", bool(face_symmetry_residual < 1e-15)),
  8204          ("area_measure_is_additive", bool(additivity_residual < 1e-40)),
  8205          ("each_face_has_one_planck_area_given_normalization",
  8206           bool(face_planck_residual < 1e-85)),
  8207          ("cell_has_two_planck_areas",
  8208           bool(cell_area_residual < 1e-85)),
  8209          ("entropy_density_eq_one_over_4_planck_area",
  8210           bool(density_relative_residual < 1e-15)),
  8211          ("natural_units_eta_eq_one_over_4G",
  8212           bool(natural_density_residual < 1e-15)),
  8213          ("natural_units_2pi_over_eta_eq_8piG",
  8214           bool(coupling_residual < 1e-14)),
  8215          ("dual_action_area_scaling",
  8216           bool(max(dual_scaling_residuals) < 1e-84)),
  8217      ]
  8218  
  8219      all_v = bool(all(v for _, v in checks))
  8220  
  8221      return {
  8222          "theorem": "Half-Nat and Continuous-Corner Inscription Density",
  8223          "claim": (
  8224              "Given the canonical Planck-face normalization of the "
  8225              "trace-normalized self-conjugate corner, the Half-Nat yields "
  8226              "eta_partial = 1/(4 l_P^2), hence eta_partial = 1/(4G) "
  8227              "in natural units."
  8228          ),
  8229          "status": (
  8230              "[DER: S_partial=1/2, trace split, additivity, density algebra] + "
  8231              "[NORM: A(P_face)=l_P^2] + "
  8232              "[DER GIVEN NORM: eta=1/(4l_P^2)] + "
  8233              "[CONDITIONAL: genuine continuous III_1 corner]"
  8234          ),
  8235          "continuous_corner": {
  8236              "algebra": "N_F = P_F (M cross_sigma R) P_F",
  8237              "trace": "tau_F(P_F)=1",
  8238              "self_conjugate_split": "P_F=P_+ + P_-, tau(P_+)=tau(P_-)=1/2",
  8239              "dual_action": "tau(theta_s(P))=e^{-s} tau(P)",
  8240          },
  8241          "normalization": {
  8242              "name": "canonical Planck-face normalization",
  8243              "formula": "A_partial(P_face)=l_P^2",
  8244              "status": "[NORM — not derived by dimensionless operator algebra alone]",
  8245              "reason": (
  8246                  "the continuous trace fixes relative measure; "
  8247                  "l_P^2=hbar G/c^3 supplies the unique gravitational area scale; "
  8248                  "self-conjugation supplies two equal faces"
  8249              ),
  8250          },
  8251          "derivation": [
  8252              "S_partial = 1/2",
  8253              "tau(P_F)=1",
  8254              "tau(P_+)=tau(P_-)=1/2",
  8255              "A(P)=2 l_P^2 tau(P)",
  8256              "A(P_+)=A(P_-)=l_P^2",
  8257              "A_cell=A(P_F)=2 l_P^2",
  8258              "eta_partial=S_partial/A_cell=(1/2)/(2l_P^2)=1/(4l_P^2)",
  8259              "hbar=c=1 => l_P^2=G => eta_partial=1/(4G)",
  8260              "2pi/eta_partial=8piG",
  8261          ],
  8262          "values_SI": {
  8263              "h_planck_J_s": h_planck,
  8264              "hbar_J_s": hbar,
  8265              "planck_area_m2": planck_area_m2,
  8266              "area_face_plus_m2": area_plus_m2,
  8267              "area_face_minus_m2": area_minus_m2,
  8268              "area_cell_m2": area_cell_m2,
  8269              "entropy_cell_nat": entropy_cell_nat,
  8270              "eta_nat_per_m2": eta_si_nat_per_m2,
  8271              "eta_target_one_over_4lp2": eta_target_si,
  8272          },
  8273          "natural_units": {
  8274              "convention": "hbar=c=k_B=1",
  8275              "planck_area": "l_P^2=G",
  8276              "area_cell": "2G",
  8277              "eta_partial": eta_natural,
  8278              "eta_target": eta_natural_target,
  8279              "two_pi_over_eta": jacobson_coupling_natural,
  8280              "eight_pi_G": einstein_coupling_natural,
  8281          },
  8282          "residuals": {
  8283              "trace_split": trace_split_residual,
  8284              "face_symmetry": face_symmetry_residual,
  8285              "area_additivity": additivity_residual,
  8286              "face_planck_area": face_planck_residual,
  8287              "cell_two_planck_areas": cell_area_residual,
  8288              "density_absolute": density_residual,
  8289              "density_relative": density_relative_residual,
  8290              "natural_density": natural_density_residual,
  8291              "einstein_coupling": coupling_residual,
  8292              "dual_action_area_scaling_max": max(dual_scaling_residuals),
  8293          },
  8294          "einstein_bridge": {
  8295              "first_law": "delta S_partial = delta<K_partial>",
  8296              "unruh_clausius": "delta<K_partial> = delta Q/T_Unruh",
  8297              "area_law_derived_given_norm": "delta S_partial = delta A/(4G)",
  8298              "null_projection": (
  8299                  "R_mn k^m k^n = 8piG T_mn^TGL k^m k^n for all null k"
  8300              ),
  8301              "null_cone_lemma": (
  8302                  "X_mn k^m k^n=0 for all null k => X_mn=Phi g_mn"
  8303              ),
  8304              "bianchi_result": (
  8305                  "G_mn + Lambda g_mn = 8piG T_mn^TGL"
  8306              ),
  8307          },
  8308          "not_claimed": [
  8309              "not a derivation of Newton's constant from dimensionless modular data",
  8310              "not a construction of a genuine type III_1 AQFT net",
  8311              "not a kernel-checked proof of Bisognano-Wichmann in the TGL model",
  8312              "not an empirical confirmation of quantum gravity",
  8313          ],
  8314          "checks": checks,
  8315          "all_verified": all_v,
  8316          "verdict": (
  8317              "HALF_NAT_DENSITY_DERIVED_FROM_CANONICAL_CORNER_NORMALIZATION"
  8318              if all_v else
  8319              "HALF_NAT_DENSITY_MODULE_FAILED"
  8320          ),
  8321          "algebraic_density_verified": all_v,
  8322          "canonical_normalization_declared": True,
  8323          "genuine_III1_corner_proved": False,
  8324          "continuum_field_equation_status": "ANALYTIC_IMPLICATION_PROVED_GIVEN_DECLARED_HYPOTHESES",
  8325          "seals": [
  8326              "HALF_NAT_IS_ENTROPY_OF_MINIMAL_SELF_CONJUGATE_CELL",
  8327              "CONTINUOUS_CORNER_TRACE_SPLITS_INTO_TWO_EQUAL_FACES",
  8328              "EACH_MINIMAL_FACE_HAS_ONE_PLANCK_AREA_BY_CANONICAL_NORMALIZATION",
  8329              "AREA_CELL_EQUALS_TWO_PLANCK_AREAS",
  8330              "INSCRIPTION_DENSITY_EQUALS_ONE_OVER_FOUR_PLANCK_AREA",
  8331              "IN_NATURAL_UNITS_ETA_EQUALS_ONE_OVER_FOUR_G",
  8332              "JACOBSON_COUPLING_EQUALS_EIGHT_PI_G",
  8333              "PLANCK_FACE_NORMALIZATION_IS_DECLARED_NOT_HIDDEN",
  8334              "HALF_NAT_OVER_TWO_PLANCK_AREAS_EQUALS_ONE_OVER_FOUR_PLANCK_AREA",
  8335              "CONTINUOUS_CORNER_AREA_MEASURE_EQUALS_TWO_LP2_TIMES_TRACE",
  8336              "INSCRIPTION_DENSITY_EQUALS_ONE_OVER_FOUR_G_IN_NATURAL_UNITS",
  8337              "MODULAR_FIRST_LAW_PLUS_DENSITY_YIELDS_EINSTEIN",
  8338              "PLANCK_FACE_NORMALIZATION_DECLARED_NOT_HIDDEN",
  8339              "GENUINE_TYPE_III1_REALIZATION_REMAINS_FORMAL_FRONTIER",
  8340          ],
  8341      }
  8342  
  8343  
  8344  def prove_specific_free_scalar_aqft_net(ONE, iii1_shadow):
  8345      """v21-A -- Rede AQFT especifica: campo escalar livre massivo.
  8346  
  8347      Esta funcao nao simula uma algebra tipo III_1 em NumPy.
  8348      Ela registra uma construcao matematica explicita, um ledger de teoremas
  8349      publicados e a ligacao com a sombra finito-dimensional ja executada.
  8350  
  8351      Estatutos:
  8352        [DEF] rede de Weyl do campo escalar livre;
  8353        [KNOWN] Haag-Kastler, Reeh-Schlieder, Bisognano-Wichmann;
  8354        [KNOWN UNDER HYPOTHESES] fator hiperinfinito III_1;
  8355        [NUM] sombra existente em iii1_shadow;
  8356        [OPEN] projecao canonica TGL P_F no core.
  8357      """
  8358  
  8359      model = {
  8360          "name": "massive_free_real_scalar_Haag_Kastler_net",
  8361          "spacetime": "Minkowski R^{1,3}",
  8362          "mass_condition": "m > 0",
  8363          "one_particle_space": "H_1 = L^2(H_m^+, dmu_m)",
  8364          "representation": "positive-energy scalar Poincare representation U_1",
  8365          "fock_space": "Gamma_s(H_1)",
  8366          "vacuum": "Omega",
  8367          "right_wedge": "W_R = {x: x^1 > |x^0|}",
  8368          "modular_group": "Delta_W^{it}=U_1(Lambda_W(-2pi t))",
  8369          "modular_conjugation": "J_W = wedge reflection/CPT antiunitary",
  8370          "tomita_operator": "S_W=J_W Delta_W^{1/2}",
  8371          "standard_real_subspace": "K(W)=Fix(S_W)",
  8372          "bounded_region_subspace":
  8373              "K(O)=intersection_{W superset O} K(W)",
  8374          "local_algebra":
  8375              "A_m(O)={Weyl(f): f in K(O)} double-commutant",
  8376      }
  8377  
  8378      theorem_ledger = [
  8379          {
  8380              "id": "HK_ISOTONY_LOCALITY_COVARIANCE",
  8381              "claim":
  8382                  "The free scalar Weyl net satisfies the Haag-Kastler structural axioms.",
  8383              "status": "KNOWN",
  8384              "role": "analytic theorem package, not a floating-point test",
  8385          },
  8386          {
  8387              "id": "REEH_SCHLIEDER",
  8388              "claim":
  8389                  "The vacuum is cyclic and separating for the relevant local algebras.",
  8390              "status": "KNOWN",
  8391              "role": "makes Tomita-Takesaki modular data well-defined",
  8392          },
  8393          {
  8394              "id": "BISOGNANO_WICHMANN",
  8395              "claim":
  8396                  "For wedges, modular flow equals the rescaled Lorentz boost flow.",
  8397              "status": "KNOWN",
  8398              "formula":
  8399                  "Delta_W^{it}=U(Lambda_W(-2pi t))",
  8400          },
  8401          {
  8402              "id": "LOCAL_TYPE_III1",
  8403              "claim":
  8404                  "Under the standard nuclearity/split/scaling hypotheses, "
  8405                  "the bounded local algebras are hyperfinite type III_1 factors.",
  8406              "status": "KNOWN_UNDER_DECLARED_HYPOTHESES",
  8407              "warning":
  8408                  "The isomorphism type of each algebra does not determine the net inclusions.",
  8409          },
  8410      ]
  8411  
  8412      shadow_ok = bool(
  8413          isinstance(iii1_shadow, dict)
  8414          and iii1_shadow.get("all_verified", False)
  8415      )
  8416  
  8417      exact_definition_checks = [
  8418          ("ONE_eq_1", bool(ONE == 1)),
  8419          ("specific_spacetime_named",
  8420           model["spacetime"] == "Minkowski R^{1,3}"),
  8421          ("specific_field_named",
  8422           model["name"] == "massive_free_real_scalar_Haag_Kastler_net"),
  8423          ("wedge_modular_flow_named",
  8424           "Lambda_W" in model["modular_group"]),
  8425          ("bounded_region_net_defined",
  8426           "intersection" in model["bounded_region_subspace"]),
  8427          ("local_von_neumann_algebra_defined",
  8428           "double-commutant" in model["local_algebra"]),
  8429          ("finite_shadow_available", shadow_ok),
  8430      ]
  8431  
  8432      certificate_ok = bool(all(v for _, v in exact_definition_checks))
  8433  
  8434      return {
  8435          "theorem": "Specific AQFT Net Existence Certificate",
  8436          "model": model,
  8437          "construction_chain": [
  8438              "positive-energy Wigner representation",
  8439              "wedge modular data",
  8440              "standard real subspaces K(W)",
  8441              "intersection localization K(O)",
  8442              "bosonic second quantization",
  8443              "Weyl local algebras A_m(O)",
  8444              "Haag-Kastler net O -> A_m(O)",
  8445          ],
  8446          "haag_kastler": {
  8447              "isotony":
  8448                  "O1 subset O2 => K(O1) subset K(O2) => A(O1) subset A(O2)",
  8449              "locality":
  8450                  "spacelike symplectic orthogonality => commuting Weyl algebras",
  8451              "covariance":
  8452                  "U(g)A(O)U(g)^*=A(gO)",
  8453              "spectrum_condition":
  8454                  "joint translation spectrum is in the closed future cone",
  8455              "vacuum":
  8456                  "Omega is invariant, cyclic and separating",
  8457          },
  8458          "theorem_ledger": theorem_ledger,
  8459          "continuous_core": {
  8460              "definition": "C_W=A_m(W) cross_{sigma^Omega} R",
  8461              "known_type": "semifinite type II_infinity for a type III_1 factor",
  8462              "canonical_trace":
  8463                  "Tr_C with dual scaling Tr_C(theta_s(X))=e^{-s}Tr_C(X)",
  8464              "finite_projection_existence":
  8465                  "finite-trace projections exist in the II_infinity core",
  8466              "warning":
  8467                  "existence of a finite projection is not yet the proof that "
  8468                  "the TGL-specific P_F is canonical, localized and finite",
  8469          },
  8470          "tgl_embedding_status": {
  8471              "specific_AQFT_net_exists": True,
  8472              "wedge_BW_known": True,
  8473              "local_type_III1_known_under_hypotheses": True,
  8474              "continuous_core_exists_known": True,
  8475              "finite_shadow_verified": shadow_ok,
  8476              "TGL_specific_corner_PF_proved": False,
  8477              "TGL_net_identified_with_free_scalar_net": False,
  8478          },
  8479          "remaining_corner_theorem": {
  8480              "target":
  8481                  "P_F = 1_{0}(H_3L) belongs to C_W, "
  8482                  "0 < Tr_C(P_F) < infinity",
  8483              "affiliation":
  8484                  "H_3L must be self-adjoint and affiliated with C_W",
  8485              "spectral_requirement":
  8486                  "zero must be an isolated finite-trace spectral sector",
  8487              "covariance":
  8488                  "U_tilde(g) P_{F,W} U_tilde(g)^* = P_{F,gW}",
  8489              "localization":
  8490                  "P_{F,W} must depend naturally only on the wedge modular data",
  8491              "status": "OPEN",
  8492          },
  8493          "checks": exact_definition_checks,
  8494          "all_verified": certificate_ok,
  8495          "all_verified_semantics": "internal module integrity only (construction/ledger/shadow registered); NOT proof of the cited AQFT theorems",
  8496          "status_semantics": {
  8497              "construction_specified": True,
  8498              "literature_ledger_present": True,
  8499              "finite_shadow_verified": shadow_ok,
  8500              "aqft_theorems_formalized_in_kernel": False,
  8501              "TGL_specific_corner_PF_proved": False,
  8502              "tgl_embedding_proved": False,
  8503          },
  8504          "verdict": (
  8505              "SPECIFIC_FREE_SCALAR_AQFT_NET_INSTANTIATED"
  8506              if certificate_ok else
  8507              "SPECIFIC_AQFT_NET_CERTIFICATE_FAILED"
  8508          ),
  8509          "not_claimed": [
  8510              "Python did not numerically construct an infinite type III_1 factor",
  8511              "the free scalar model is not automatically the full TGL",
  8512              "local algebra isomorphism does not identify the full net structure",
  8513              "the canonical TGL corner P_F is not yet proved",
  8514          ],
  8515          "seals": [
  8516              "SPECIFIC_AQFT_NET_IS_THE_FREE_SCALAR_WEYL_NET",
  8517              "WEDGE_MODULAR_FLOW_IS_GEOMETRIC_BY_BW",
  8518              "LOCAL_ALGEBRAS_ARE_III1_UNDER_DECLARED_HYPOTHESES",
  8519              "CONTINUOUS_CORE_EXISTS",
  8520              "TGL_CANONICAL_CORNER_REMAINS_TO_BE_PROVED",
  8521          ],
  8522      }
  8523  
  8524  
  8525  def prove_area_scale_freedom_and_newton_equivalence(ONE):
  8526      """v21-B -- liberdade de escala e equivalencia Planck/Newton.
  8527  
  8528      Prova:
  8529        A(P)=kappa_A tau(P);
  8530        S=1/2, tau(P_F)=1;
  8531        eta=1/(2 kappa_A);
  8532        2pi/eta=4pi kappa_A.
  8533  
  8534      Igualar ao acoplamento 8piG seleciona unicamente:
  8535        kappa_A=2G,
  8536        A(P_face)=G=l_P^2.
  8537  
  8538      Isto e' equivalencia/calibracao relativa a G, nao derivacao independente de G.
  8539      """
  8540      S_partial = 0.5
  8541      tau_PF = float(ONE)
  8542      tau_face = S_partial
  8543  
  8544      # Trabalhar com a razao adimensional:
  8545      # r = kappa_A/l_P^2.
  8546      target_einstein_coefficient_over_G = 8.0 * math.pi
  8547  
  8548      # (2pi/eta)/G = 2pi * r / S_partial.
  8549      r_required = (
  8550          target_einstein_coefficient_over_G
  8551          * S_partial
  8552          / (2.0 * math.pi)
  8553      )
  8554  
  8555      area_cell_over_lp2 = r_required * tau_PF
  8556      area_face_over_lp2 = r_required * tau_face
  8557  
  8558      eta_times_G = S_partial / r_required
  8559      target_eta_times_G = 0.25
  8560  
  8561      coupling_over_G = 2.0 * math.pi / eta_times_G
````
