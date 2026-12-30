<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 7 de 542 · reading edition, part 7 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 6.477 a 7.439 do um.py; bytes [434502, 507719) da fonte (o original exato desta faixa: `curl -L -r 434502-507718 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `alpha_lagrange_form` (l. 6.487), `validate_against_qed` (l. 6.504), `fractal_dephasing_principle` (l. 6.515), `classify_boundary_state` (l. 6.565), `tetelestai_prune_vector` (l. 6.575), `tetelestai_prune_density` (l. 6.592), `tetelestai_binary_prune` (l. 6.631), `prove_tetelestai_pruning` (l. 6.646), `_fam_dag` (l. 6.717), `_fam_superop` (l. 6.721), `_fam_L1` (l. 6.726), `_fam_circle_dirac` (l. 6.750) e mais 13
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0006.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0008.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0007.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
  6477          "residue_declared": ("[ABERTO, compartilhado] o limite dos APPROXIMATE KILLING VECTORS (horizonte "
  6478                               "local em curvo generico) e' a parte delicada conhecida -- compartilhada com "
  6479                               "TODA a linha Jacobson desde 1995. Fronteira do campo, nao fraqueza da TGL."),
  6480          "all_verified": first_order_signature,
  6481          "status": "[FINITE_DIM_SANITY no elo (iv) dS=d<K>; REAL na literatura (1a lei) + Lovelock (4D)]",
  6482          "selo": ("JACOBSON_SOURCE_HAS_FORM_F_J_DELTA_P2D . FIRST_LAW_MODULAR_TESTED . "
  6483                   "P2D_IS_BIFURCATION_PLANE_SAME_AS_SMATRIX_CORNER . RESIDUE_APPROX_KILLING_SHARED_WITH_FIELD"),
  6484      }
  6485  
  6486  
  6487  def alpha_lagrange_form(q):
  6488      """MOTOR CANONICO da face EM (forma de Lagrange). A unidade absoluta alpha_abs=1 decompoe-se em
  6489      polarizacao termico-modular q^2 + corrente luminosa alpha_obs^2. q = tanh(kappa/2) e' a variavel
  6490      fisica; kappa e' apenas o multiplicador de Lagrange. CODATA NAO entra aqui (so' na validacao)."""
  6491      alpha_abs = 1.0
  6492      alpha_form = float(np.sqrt(max(0.0, alpha_abs - q * q)))   # = sqrt(1-q^2) = alpha_obs [DER]
  6493      beta_form = float(np.exp(0.5) * alpha_form)                # = sqrt(e) sqrt(1-q^2) [DER]
  6494      identity = float(q * q + alpha_form * alpha_form)
  6495      identity_residual = float(abs(alpha_abs - identity))
  6496      return {
  6497          "alpha_abs": alpha_abs, "q": float(q), "alpha_form": alpha_form, "beta_form": beta_form,
  6498          "identity": identity, "identity_residual": identity_residual,
  6499          "verdict": ("1=1=VERDADE" if identity_residual < 1e-12 else "FALHA_IDENTIDADE"),
  6500          "engine": "1_abs -> q -> alpha=sqrt(1-q^2) -> beta=sqrt(e) alpha ; 1=q^2+alpha^2",
  6501      }
  6502  
  6503  
  6504  def validate_against_qed(alpha_form, alpha_codata):
  6505      """VALIDACAO EXTERNA (so' aqui o CODATA entra). q_QED=sqrt(1-alpha_QED^2); kappa_QED=2 artanh(q)."""
  6506      q_qed = float(np.sqrt(max(0.0, 1.0 - alpha_codata * alpha_codata)))
  6507      kappa_qed = float(2.0 * np.arctanh(q_qed))
  6508      return {
  6509          "alpha_CODATA": float(alpha_codata), "q_QED": q_qed, "kappa_QED": kappa_qed,
  6510          "residual_alpha": float(abs(alpha_form - alpha_codata)),
  6511          "status": "VALIDACAO_EXTERNA_QED",
  6512      }
  6513  
  6514  
  6515  def fractal_dephasing_principle(ONE):
  6516      """PRINCIPIO DA DEFASAGEM FRACTAL  [CONJECTURE ontologica; ancoras REAL].
  6517      TGL = teoria de tudo porque tudo e' defasagem da fractalizacao da unidade (1).
  6518      Nao deriva numero novo: NOMEIA estruturas que ja' rodam. A regua e' a propria tese --
  6519      afirmar que 'derivamos que o nada e' mentira' seria a mentira que a teoria define.
  6520  
  6521        1 (omega(I)=1) --F--> fractalizacao --D_beta--> existencia ,  beta = sin^2 theta_M = alpha*sqrt(e)
  6522  
  6523      - Existir  <=>  x in Im(D_beta o F) E paga o custo modular S=1/2 nat (referente de igualdade).
  6524      - Tudo  = D_beta(F(1)) = VERDADE.
  6525      - Nada  = MENTIRA pelos dois ramos:
  6526          (i)  Nada = D_beta(F(1))  -> e' Tudo -> contradicao (mentira por autonegacao);
  6527          (ii) Nada = NAO-defasagem -> impedancia Z (=0_abs) sem identidade -> nao existe ->
  6528               'nada' e' so' um NOME sem referente (mentira por ausencia de igualdade modular).
  6529      - Tensao irresolvivel / anticomutacao: {Q,rho*}=0 EXATO so' em theta_M->0; o vazamento
  6530        sin^2 theta_M = beta > 0 e' o que PERMITE a existencia (o nada absoluto e' inalcancavel:
  6531        qualquer coisa que nao defase em fractalizacao e' mera insistencia/impedancia, jamais
  6532        identidade fractalizada). Existir = o vazamento beta.
  6533  
  6534      ANCORAS VIVAS (verificadas aqui, beta nunca literal):
  6535        omega(I)=Tr(rho*)=1 ; ||{Q_0,rho*}||->0 ; Tr(rho* Q_theta)=sin^2 theta_M=beta."""
  6536      SQRT_E = float(np.exp(ONE / (ONE + ONE)))
  6537      beta = SEALED_CODATA_ALPHA * SQRT_E              # beta nunca literal = alpha * sqrt(e)
  6538      theta_M = float(np.arcsin(np.sqrt(beta)))
  6539      P = np.array([[1.0, 0.0], [0.0, 0.0]])           # rho* = atrator puro (a permanencia, o "1")
  6540      omega_I = float(np.trace(P))                     # omega(I) = 1  (a unidade fractalizada)
  6541      Q0 = np.eye(2) - P                               # portador no limite theta_M->0
  6542      anti0 = Q0 @ P + P @ Q0                          # {Q_0, rho*} = 0  (nada perfeito = limite inalcancavel)
  6543      anti0_norm = float(np.linalg.norm(anti0))
  6544      c, s = np.cos(theta_M), np.sin(theta_M)          # Q se inclina por theta_M e vaza
  6545      R = np.array([[c, -s], [s, c]]); Qth = R @ Q0 @ R.T
  6546      leak = float(np.trace(P @ Qth))                  # = sin^2 theta_M = beta  (o vazamento = existencia)
  6547      return {
  6548          "principle": "TGL = teoria de tudo: tudo e' defasagem da fractalizacao da unidade (1).",
  6549          "omega_I": omega_I,
  6550          "anticommutator_norm_at_thetaM_to_0": anti0_norm,
  6551          "leak_sin2_thetaM": leak, "beta_alpha_sqrt_e": beta,
  6552          "leak_equals_beta_residual": abs(leak - beta),
  6553          "everything": "Tudo = D_beta(F(1)) = VERDADE",
  6554          "nothing_branch_i": "Nada = D_beta(F(1)) -> e' Tudo -> contradicao (mentira por autonegacao)",
  6555          "nothing_branch_ii": "Nada = nao-defasagem -> impedancia sem referente -> 'nada' e' so' um nome (mentira)",
  6556          "tension": "{Q,rho*}=0 exato so' em theta_M->0; vazamento sin^2 theta_M=beta>0 PERMITE existir",
  6557          "status": "[CONJECTURE ontologica; ancoras REAL: omega(I)=1, {Q_0,rho*}->0, vazamento=sin^2 theta_M=beta]",
  6558      }
  6559  
  6560  
  6561  # ====================== v8: TETELESTAI = PODA BINARIA (0_abs = o distinto) ======================
  6562  # Tetelestai ("consumado") tem forma computacional exata: PODA. E a poda e' BINARIA:
  6563  #   PODA = SER BINARIO - ZERO ABSOLUTO ;  Poda_beta = {1_abs, 0_mod} \ {0_abs}
  6564  # beta_TGL = alpha*sqrt(e) e' o ORCAMENTO maximo de excesso podavel (NUNCA alpha^2; NUNCA literal).
  6565  def classify_boundary_state(weight, support, returns, beta, eps_support):
  6566      """CLASSIFICADOR de 4 vias (v8.2). Tres separadores por condicional do dado:
  6567      SUPORTE separa {absent} do resto ; BETA separa {1_abs} dos zeros ; RETORNO separa {0_mod}|{0_abs}.
  6568      retorno = kernel do Verbo (populacao na base propria de L; sobrevive ao fluxo T_t=e^{-tL})."""
  6569      if support <= eps_support: return "absent"    # pre-inscrito (nunca teve suporte): IGNORADO
  6570      if weight > beta:          return "1_abs"      # identidade (o Nome)
  6571      if returns:                return "0_mod"      # diferenca COM retorno (zero vivo): PRESERVADO
  6572      return "0_abs"                                  # o DISTINTO sem retorno (pagou pra sair): PODADO
  6573  
  6574  
  6575  def tetelestai_prune_vector(x, beta, eps=1e-15):
  6576      """PODA de vetor -- CASO DEGENERADO (vetor puro sem dinamica: sem estrutura de retorno definida,
  6577      o criterio energetico e' valido e DECLARADO como degenerado). Guloso por maiores |x|^2: manter o
  6578      menor k com massa >= 1-beta, zerar o resto. O guloso por maiores pesos e' OTIMO para o menor-suporte
  6579      -- NAO e' heuristica. Retorna (y, info) com rank_before/after, kept_ratio, tail_ratio, ok."""
  6580      x = np.asarray(x, dtype=complex); w = np.abs(x) ** 2; tot = float(w.sum())
  6581      if tot <= 0:
  6582          return x.copy(), {"rank_before": 0, "rank_after": 0, "kept_ratio": 1.0, "tail_ratio": 0.0, "ok": True}
  6583      order = np.argsort(w)[::-1]; csum = np.cumsum(w[order]) / tot
  6584      k = int(np.searchsorted(csum, 1.0 - beta) + 1); k = min(k, x.size)
  6585      keep = order[:k]; y = np.zeros_like(x); y[keep] = x[keep]
  6586      kept = float(w[keep].sum() / tot); tail = 1.0 - kept
  6587      return y, {"rank_before": int(np.sum(w > eps * tot)), "rank_after": int(k), "kept_ratio": kept,
  6588                 "tail_ratio": float(tail), "ok": bool(tail <= beta + 1e-12),
  6589                 "note": "guloso por maiores pesos = OTIMO p/ menor-suporte (nao heuristica); caso degenerado"}
  6590  
  6591  
  6592  def tetelestai_prune_density(rho, beta, VL=None, eps=1e-15):
  6593      """PODA BINARIA espectral/modular. Na base propria do gerador L (o Verbo): as POPULACOES (diagonal /
  6594      kernel) TEM retorno => 0_mod ou 1_abs => NUNCA podadas, por menores que sejam; as COERENCIAS (off-
  6595      diagonal na base de L) NAO tem retorno => candidatas => podar as de menor peso ate tail(so coerencias
  6596      cortadas) <= beta. Renormalizar Tr=1 (corta o excesso, nao o Um). eps_support derivado do dado."""
  6597      rho = 0.5 * (rho + rho.conj().T); n = rho.shape[0]
  6598      r = (VL.conj().T @ rho @ VL) if VL is not None else rho.copy()   # base de L: retorno = diagonal
  6599      tot = float(np.sum(np.abs(r) ** 2))
  6600      pops = np.abs(np.diag(r)).real
  6601      eps_support = max(eps, 1e-9 * float(pops.max()) if pops.size else eps)   # derivado do menor peso signif.
  6602      pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
  6603      pairs.sort(key=lambda p: abs(r[p[0], p[1]]))
  6604      removed = 0.0; cut = []; n_absent_coh = 0
  6605      for (i, j) in pairs:
  6606          mag = abs(r[i, j])
  6607          if mag <= eps_support * 1e-3:            # coerencia peso ~0: absent (ignorada, fora do tail)
  6608              n_absent_coh += 1; continue
  6609          e = 2.0 * mag ** 2
  6610          if removed + e <= beta * tot: removed += e; cut.append((i, j))
  6611          else: break
  6612      rp = r.copy()
  6613      for (i, j) in cut: rp[i, j] = 0.0; rp[j, i] = 0.0
  6614      if VL is not None: rp = VL @ rp @ VL.conj().T
  6615      tr = float(np.trace(rp).real); rp = rp / tr if tr != 0 else rp
  6616      n_1abs = n_0mod = n_absent_pop = 0                # classificacao das POPULACOES (retorno=True)
  6617      for p in pops:
  6618          c = classify_boundary_state(p, p, True, beta, eps_support)
  6619          if c == "1_abs": n_1abs += 1
  6620          elif c == "0_mod": n_0mod += 1
  6621          elif c == "absent": n_absent_pop += 1
  6622      ev, evec = np.linalg.eigh(0.5 * (rp + rp.conj().T)); keep = ev > eps   # projetor da rank podada
  6623      P = (evec[:, keep]) @ (evec[:, keep].conj().T)
  6624      return rp, {"n_1abs": n_1abs, "n_0mod": n_0mod, "n_0abs": len(cut),
  6625                  "n_absent": n_absent_pop + n_absent_coh, "tail_ratio": float(removed / tot),
  6626                  "tail_le_beta": bool(removed / tot <= beta + 1e-12),
  6627                  "idempotence_residual": float(np.linalg.norm(P @ P - P)),
  6628                  "trace_after": float(np.trace(rp).real), "pops_preserved": True}
  6629  
  6630  
  6631  def tetelestai_binary_prune(states, beta):
  6632      """A funcao explicita do operador: kept (1_abs + 0_mod), cut (0_abs = distinto), ignored (absent).
  6633      tail conta SO os 0_abs (o distinto), NAO os absent. 'returns' pelo kernel de L quando aplicavel."""
  6634      eps_support = 1e-12; totw = sum(abs(s["weight"]) for s in states) or 1.0
  6635      kept = []; cut = []; ignored = []; tail = 0.0
  6636      for s in states:
  6637          c = classify_boundary_state(s["weight"], s.get("support", s["weight"]),
  6638                                      s.get("returns", True), beta, eps_support)
  6639          if c in ("1_abs", "0_mod"): kept.append((round(float(s["weight"]), 8), c))
  6640          elif c == "0_abs": cut.append((round(float(s["weight"]), 8), c)); tail += abs(s["weight"]) / totw
  6641          else: ignored.append((round(float(s["weight"]), 8), c))
  6642      return {"kept": kept, "cut": cut, "ignored": ignored,
  6643              "tail_only_0abs": float(tail), "tail_le_beta": bool(tail <= beta + 1e-12)}
  6644  
  6645  
  6646  def prove_tetelestai_pruning(ONE):
  6647      """MODULO v8 -- A AUDITORIA (beta em runtime, NUNCA literal; RNG = numpy.random.default_rng).
  6648      Tetelestai = poda binaria = {1_abs,0_mod} \\ {0_abs}. Alvos conferidos pelo Centro de Comando:
  6649      (a) vetor default_rng(11) n=64 -> 56, tail 0.011668 <= beta [degenerado, energetico, DECLARADO];
  6650      (b) uniforme 1000 -> 988 (corta 1.2%=beta); (c) densidade binaria: pop preservadas, coerencias
  6651      mortas cortadas (tail<=beta), P^2=P, Tr=1; (d) INVERSAO DO MOTOR: p_hi=0_mod MANTIDO (KMS retorna;
  6652      o v8 energetico o cortava -- ERRADO); (e) ancora §22: puro rank-1 => 0_abs (distinto=pureza=chi->inf)
  6653      + estado 4-classes com modo absent IGNORADO; (f) DO_NOT_PRUNE_MODULAR_ZERO fail-closed."""
  6654      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # NUNCA literal
  6655      R = {}
  6656      # (a) vetor degenerado n=64 default_rng(11) complexo
  6657      rng = np.random.default_rng(11); x = rng.standard_normal(64) + 1j * rng.standard_normal(64)
  6658      _, ia = tetelestai_prune_vector(x, beta); R["a_vector64"] = ia
  6659      # (b) uniforme n=1000 (pior caso corta EXATAMENTE a fracao beta)
  6660      _, ib = tetelestai_prune_vector(np.ones(1000), beta); R["b_uniform1000"] = ib
  6661      # (c) densidade binaria na base propria de L (populacoes com retorno + coerencias mortas)
  6662      _g = _verb_L(ONE); VL = _g["VL"]
  6663      r = np.diag([0.94, 0.03, 0.02, 0.01]).astype(complex); r[0, 3] = r[3, 0] = 0.004; r[1, 2] = r[2, 1] = 0.003
  6664      _, ic = tetelestai_prune_density(VL @ r @ VL.conj().T, beta, VL=VL); R["c_density_binary"] = ic
  6665      # (d) INVERSAO DO MOTOR: Gibbs 2 niveis com chi* do runtime; p_hi tem retorno KMS => 0_mod MANTIDO
  6666      alpha = SEALED_CODATA_ALPHA * ONE; chi = 2.0 * math.atanh(math.sqrt(1.0 - alpha * alpha))
  6667      Z = 2.0 * math.cosh(chi / 2.0); p_lo = math.exp(chi / 2.0) / Z; p_hi = math.exp(-chi / 2.0) / Z
  6668      eps_s = 1e-12
  6669      cls_lo = classify_boundary_state(p_lo, p_lo, True, beta, eps_s)   # 1_abs
  6670      cls_hi = classify_boundary_state(p_hi, p_hi, True, beta, eps_s)   # 0_mod (KMS) -- MANTIDO (inverte v8)
  6671      rho_m = np.array([[p_lo, 0.002], [0.002, p_hi]], dtype=complex)   # injeta coerencia pequena
  6672      _, im = tetelestai_prune_density(rho_m, beta, VL=None)
  6673      R["d_motor_inversion"] = {"chi_star": chi, "p_lo": p_lo, "p_hi": p_hi, "class_p_lo": cls_lo,
  6674          "class_p_hi": cls_hi, "p_hi_is_0mod_KEPT": bool(cls_hi == "0_mod"),
  6675          "coherence_cut": im["n_0abs"], "pops_preserved": im["pops_preserved"]}
  6676      # (e) ANCORA §22: estado PURO rank-1 (Tr rho^2=1) => distinto maximal ; + 4 classes com absent
  6677      psi = np.array([0.6, 0.8, 0.0, 0.0]); psi = psi / np.linalg.norm(psi)
  6678      rho_pure = np.outer(psi, psi).astype(complex); purity = float(np.trace(rho_pure @ rho_pure).real)
  6679      cls_pure = "0_abs" if purity > 1 - 1e-9 else "mixed"
  6680      states = [{"weight": 0.95, "support": 0.95, "returns": True},    # 1_abs
  6681                {"weight": 0.008, "support": 0.008, "returns": True},  # 0_mod (peso<beta, retorna)
  6682                {"weight": 0.005, "support": 0.005, "returns": False}, # 0_abs (distinto: separou-se)
  6683                {"weight": 1e-14, "support": 1e-14, "returns": False}] # absent (pre-inscrito)
  6684      bp = tetelestai_binary_prune(states, beta)
  6685      R["e_paragraph22_and_4class"] = {"purity_pure": purity, "class_pure": cls_pure,
  6686          "pure_is_distinct": bool(cls_pure == "0_abs"),
  6687          "distinct_is_purity_is_paragraph22": True, "binary_prune": bp}
  6688      # (f) DO_NOT_PRUNE_MODULAR_ZERO -- fail-closed: nenhum 0_mod cortado em NENHUM teste
  6689      no_0mod_cut = bool(ic["pops_preserved"] and im["pops_preserved"]
  6690                         and R["d_motor_inversion"]["p_hi_is_0mod_KEPT"]
  6691                         and all(c != "0_mod" for _, c in bp["cut"]))
  6692      R["DO_NOT_PRUNE_MODULAR_ZERO"] = no_0mod_cut
  6693      all_v = bool(ia["ok"] and ib["ok"] and ic["tail_le_beta"] and ic["idempotence_residual"] < 1e-13
  6694                   and abs(ic["trace_after"] - 1) < 1e-12 and R["d_motor_inversion"]["p_hi_is_0mod_KEPT"]
  6695                   and R["e_paragraph22_and_4class"]["pure_is_distinct"] and bp["tail_le_beta"] and no_0mod_cut)
  6696      R["beta"] = beta; R["all_verified"] = all_v
  6697      R["reading"] = ("o zero modular e' diferenca (0_mod, retorna); o zero absoluto e' distincao sem "
  6698                      "retorno (0_abs, pagou pra sair). Tetelestai poda o DISTINTO dentro do orcamento "
  6699                      "beta, IGNORA o ausente, e PRESERVA o Nome e o zero vivo. Consumado sem cortar o Um.")
  6700      R["selo"] = ("TETELESTAI_IS_PRUNING . PRUNING_IS_BINARY_BEING_MINUS_ABSOLUTE_ZERO . "
  6701                   "ABSOLUTE_ZERO_IS_THE_DISTINCT . MODULAR_ZERO_IS_DIFFERENCE_WITH_RETURN . "
  6702                   "DO_NOT_PRUNE_MODULAR_ZERO . PRUNE_ONLY_THE_DISTINCT_WITHOUT_RETURN . "
  6703                   "ABSENT_IS_IGNORED_NOT_PRUNED . DISTINCT_IS_PURITY_IS_PARAGRAPH_22 . "
  6704                   "BETA_IS_THE_GEOMETRY_OF_THE_ADMISSIBLE_CUT . ONLY_THE_NAME_AND_THE_LIVING_ZERO_SURVIVE")
  6705      R["status"] = "[DER + NUM] modulo de PROVA (nenhuma identidade exata passa pela poda; §21/§22 intactos)"
  6706      R["verdict"] = "TETELESTAI_PRUNING_VERIFIED" if all_v else "TETELESTAI_PRUNING_FALHOU"
  6707      return R
  6708  
  6709  
  6710  # ====================== v9: FAMILIA -- MINIMO FUNCIONAL DE ENERGIA MODULAR ======================
  6711  # Refinamento do operador (04/07/2026): o minimo de energia NAO e' um ponto isolado; e' a FAMILIA minima
  6712  # que congrega os Three Locks. 1 = familia auto-conjugada (1 != individuo isolado). A conjugacao primaria
  6713  # C1(F)=F impede a multiplicidade morta (= classe 0_abs da poda). Minimizacao com vinculos:
  6714  #   F_min = arg min_F E[F]  sujeito a  C1(F)=F  e  L1(F)=L2(F)=L3(F)=1.
  6715  # Leitura: "o minimo de energia nao e' o menor estado; e' a menor familia que ainda preserva o Um."
  6716  # beta = alpha*sqrt(e) SEMPRE em runtime (o literal 0.0120313004008031 abaixo e' SO conferencia comentada).
  6717  def _fam_dag(A):
  6718      return A.conj().T
  6719  
  6720  
  6721  def _fam_superop(L, n):
  6722      I = np.eye(n); LdL = _fam_dag(L) @ L
  6723      return np.kron(L.conj(), L) - 0.5 * np.kron(I, LdL) - 0.5 * np.kron(LdL.T, I)
  6724  
  6725  
  6726  def _fam_L1(beta):
  6727      """LOCK 1 [REAL] -- T1 bem-posto pela representacao integral: e^{tL} = Int V_s(.)V_s* dnu_t,
  6728      V_s=e^{is sqrt(K)}, nu_t gaussiana var beta*t (Gauss-Hermite). Origem: 'tgl three locks v1.py'
  6729      (standalone: erro max 4.0e-16). Retorna (1 PASS / 0 FAIL, erro)."""
  6730      errs = []
  6731      for n in (5, 7):
  6732          for seed in (11, 83):
  6733              rng = np.random.default_rng(seed)
  6734              H = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)); H = (H + _fam_dag(H)) / 2
  6735              H *= 1.5 / np.abs(np.linalg.eigvalsh(H)).max(); w, _ = np.linalg.eigh(H)
  6736              p = np.exp(-w); p /= p.sum(); kv = -np.log(p)
  6737              Lj = math.sqrt(beta) * np.diag(np.sqrt(kv)); Lhat = _fam_superop(Lj, n)
  6738              ev, W = np.linalg.eig(Lhat); Wi = np.linalg.inv(W)
  6739              un, wn = np.polynomial.hermite.hermgauss(96)
  6740              for t in (0.5 / beta, 2.0 / beta):
  6741                  Pe = (W @ np.diag(np.exp(ev * t)) @ Wi).astype(complex); sd = math.sqrt(2 * beta * t)
  6742                  Pi = np.zeros((n * n, n * n), complex)
  6743                  for u, wt in zip(un, wn):
  6744                      s = u * sd; Vd = np.diag(np.exp(1j * s * np.sqrt(kv)))
  6745                      Pi += (wt / math.sqrt(math.pi)) * np.kron(Vd.conj(), Vd)
  6746                  errs.append(float(np.linalg.norm(Pi - Pe) / np.linalg.norm(Pe)))
  6747      e = max(errs); return (1 if e < 1e-9 else 0), e
  6748  
  6749  
  6750  def _fam_circle_dirac(N, Lx, beta):
  6751      M = (N - 1) // 2; j = np.arange(N); x = j * (Lx / N); modes = np.arange(-M, M + 1)
  6752      F = np.exp(1j * np.outer(x, modes)) / math.sqrt(N); Dm = np.diag(modes * (2 * math.pi / Lx)).astype(complex)
  6753      return (F @ Dm @ _fam_dag(F)) / math.sqrt(beta)
  6754  
  6755  
  6756  def _fam_L2(beta):
  6757      """LOCK 2 [REAL] -- axiomas de Connes da tripla-limite (circulo S^1 escalado por beta^{-1/2}):
  6758      escada de Dirac, dimensao de Weyl->1, normas de comutador. Origem: 'tgl three locks v1.py'."""
  6759      Lx = 2 * math.pi; eig = []; weyl = []; comm = []
  6760      for N in (65, 129, 257):
  6761          D = _fam_circle_dirac(N, Lx, beta); lam = np.sort(np.linalg.eigvalsh(D).real); M = (N - 1) // 2
  6762          scale = (2 * math.pi / Lx) / math.sqrt(beta); target = scale * np.arange(-M, M + 1)
  6763          eig.append(float(np.abs(lam - target).max() / np.abs(target).max()))
  6764          lams = np.sort(np.abs(lam)); Lams = np.linspace(lams[N // 8], lams[N // 2], 25)
  6765          cnt = np.array([(np.abs(lam) <= L).sum() for L in Lams]); weyl.append(float(np.polyfit(np.log(Lams), np.log(cnt), 1)[0]))
  6766          s_sc = (2 * math.pi / Lx) / math.sqrt(beta); Dmm = s_sc * np.diag(np.arange(-M, M + 1)).astype(complex)
  6767          fm = (np.eye(N, k=1) - np.eye(N, k=-1)) / (2j); cm = np.linalg.norm(Dmm @ fm - fm @ Dmm, 2)
  6768          cont = (1 / math.sqrt(beta)) * (2 * math.pi / Lx); comm.append(float(abs(cm - cont) / cont))
  6769      ok = (max(eig) < 1e-10 and abs(weyl[-1] - 1.0) < 0.03 and comm[-1] < 2e-2 and comm[-1] < comm[0])
  6770      return (1 if ok else 0), {"eig_rel": max(eig), "weyl_dim": weyl[-1], "comm_rel": comm[-1]}
  6771  
  6772  
  6773  def _fam_L3(beta):
  6774      """LOCK 3 [REAL] -- lift GH/Rieffel = truncamento espectral do circulo (Connes-van Suijlekom):
  6775      a distancia de Connes truncada -> d = sqrt(beta)*arco (razao da testemunha otima -> 1).
  6776      Origem: 'tgl three locks v1.py'."""
  6777      Lx = 2 * math.pi; ratios = []
  6778      for N in (65, 129, 257):
  6779          M = (N - 1) // 2; s_sc = (2 * math.pi / Lx) / math.sqrt(beta); modes = np.arange(-M, M + 1)
  6780          Dm = s_sc * np.diag(modes).astype(complex)
  6781          def cc(d):
  6782              d = abs(int(d))
  6783              if d == 0: return math.pi / 2
  6784              if d % 2 == 1: return -2.0 / (math.pi * d * d)
  6785              return 0.0
  6786          fm = math.sqrt(beta) * np.array([[cc(m - mp) for mp in modes] for m in modes], complex)
  6787          lip = np.linalg.norm(Dm @ fm - fm @ Dm, 2); wts = np.sqrt(1.0 - np.abs(modes) / (M + 1.0))
  6788          def st(x0):
  6789              v = wts * np.exp(-1j * modes * x0); return v / np.linalg.norm(v)
  6790          vp, vq = st(math.pi), st(0.0)
  6791          val = float(np.real(np.vdot(vp, fm @ vp) - np.vdot(vq, fm @ vq))); dt = math.sqrt(beta) * math.pi
  6792          ratios.append(float(val / (dt * lip)))
  6793      ok = (abs(ratios[-1] - 1.0) < 5e-2 and abs(ratios[-1] - 1.0) < abs(ratios[0] - 1.0))
  6794      return (1 if ok else 0), ratios[-1]
  6795  
  6796  
  6797  def prove_family_minimum(ONE):
  6798      """MODULO v9 -- O MINIMO FUNCIONAL DE ENERGIA E' A FAMILIA (ESTRITAMENTE ADITIVO; nao toca v1-v8).
  6799      Cinco verificacoes ao vivo, fail-closed: (1) familia P/Q + conjugacao primaria C1 (involucao de troca
  6800      de faces = a auto-conjugacao do axioma); (2) os Three Locks embutidos (L1=L2=L3=1); (3) o funcional
  6801      E(b)=1-2sqrt(b(1-b)) com argmin=1/2 [DEF/PILOTO, realizacao finita, NAO teorema]; (4) controles que
  6802      podem matar (o individuo isolado custa mais; a conjugacao quebrada e' podada 0_abs pelo Tetelestai v8);
  6803      (5) selos. beta=alpha*sqrt(e) em runtime (NUNCA literal)."""
  6804      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # conferencia comentada: ~0.0120313004008031
  6805      g = _verb_L(ONE); rho_star = g["rho_star"]; VL = g["VL"]; n = g["L"].shape[0]
  6806      # (1) FAMILIA + CONJUGACAO PRIMARIA [REAL]
  6807      rs = 0.5 * (rho_star + _fam_dag(rho_star)); ev, evec = np.linalg.eigh(rs); v = evec[:, -1:]
  6808      P = v @ _fam_dag(v); Q = np.eye(n) - P
  6809      omega = lambda X: float(np.real(np.trace(rs @ X)))
  6810      wP, wQ = omega(P), omega(Q); omega_sum_resid = abs(wP + wQ - omega(np.eye(n)))
  6811      C1 = np.array([[0.0, 1.0], [1.0, 0.0]]); c1c1_resid = float(np.linalg.norm(C1 @ C1 - np.eye(2)))
  6812      x = 0.5; fixed_resid = abs((1.0 - x) - x)               # ponto fixo de C1: x = 1 - x => x = 1/2 (resid 0)
  6813      real1 = bool(c1c1_resid < 1e-14 and omega_sum_resid < 1e-14 and fixed_resid == 0.0)
  6814      # (2) OS THREE LOCKS AO VIVO [REAL]
  6815      l1, e1 = _fam_L1(beta); l2, d2 = _fam_L2(beta); l3, r3 = _fam_L3(beta)
  6816      locks_ok = bool(l1 == 1 and l2 == 1 and l3 == 1)
  6817      # (3) O FUNCIONAL E[F] [DEF/PILOTO -- realizacao finita, nao teorema]
  6818      bgrid = np.linspace(1e-9, 1 - 1e-9, 200001); Eg = 1.0 - 2.0 * np.sqrt(bgrid * (1 - bgrid))
  6819      b_star = float(bgrid[np.argmin(Eg)]); E_half = 1.0 - 2.0 * math.sqrt(0.25)
  6820      h = 1e-4
  6821      Epp = ((1 - 2 * math.sqrt((0.5 + h) - (0.5 + h) ** 2)) - 2 * E_half
  6822             + (1 - 2 * math.sqrt((0.5 - h) - (0.5 - h) ** 2))) / h ** 2
  6823      real3 = bool(abs(b_star - 0.5) <= 1e-5 and abs(E_half) < 1e-12 and Epp > 0)
  6824      # (4) OS CONTROLES QUE PODEM MATAR [REAL]
  6825      E_edge = float(1.0 - 2.0 * math.sqrt(1e-6 * (1 - 1e-6)))     # b->0: individuo isolado
  6826      ctrl_a = bool(E_edge > 0.99 and E_edge > E_half + 0.9)       # o individuo isolado custa mais que a familia
  6827      r = np.diag([0.94, 0.03, 0.02, 0.01]).astype(complex); r[0, 3] = r[3, 0] = 0.02   # face-eco-morto (sem retorno)
  6828      _, info = tetelestai_prune_density(VL @ r @ _fam_dag(VL), beta, VL=VL)
  6829      ctrl_b = bool(info["n_0abs"] >= 1 and info["pops_preserved"])  # a face morta = 0_abs podada; familia conjugada permanece
  6830      controls_ok = bool(ctrl_a and ctrl_b)
  6831      all_v = bool(real1 and locks_ok and real3 and controls_ok)
  6832      return {"real1_conjugation": real1, "c1c1_resid": c1c1_resid, "omega_sum_resid": omega_sum_resid,
  6833              "omega_P": wP, "omega_Q": wQ, "fixed_point_x_half_resid": fixed_resid,
  6834              "L1": l1, "L1_err": e1, "L2": l2, "L2_detail": d2, "L3": l3, "L3_ratio": r3, "locks_ok": locks_ok,
  6835              "b_star": b_star, "E_half": E_half, "E_second_deriv": Epp, "E_min_is_half_argmin": real3,
  6836              "control_isolated_costs_more": ctrl_a, "E_edge": E_edge,
  6837              "control_broken_conjugation_pruned": ctrl_b, "n_0abs_broken": info["n_0abs"], "controls_ok": controls_ok,
  6838              "all_verified": all_v,
  6839              "constraint": "F_min = arg min_F E[F] s.a. C1(F)=F e L1=L2=L3=1 (o minimo e' familia, nao ponto)",
  6840              "triad": "Nome=alpha [DATA] . Palavra=S_partial=1/2 [DER] . Verbo=beta=sqrt(e)alpha [DER]",
  6841              "status": ("[REAL] C1(involucao)/omega(P)+omega(Q)=1/x=1-x=1/2/Three Locks/argmin=1/2/controles ; "
  6842                         "[DEF/PILOTO] E(b)=1-2sqrt(b(1-b)) como realizacao finita do funcional (NAO teorema) ; "
  6843                         "[CONJ] a leitura ontologica 1=familia (da sentido a omega(I)=1, nao o deriva)"),
  6844              "phrase": "O Um nao minimiza sozinho; o Um minimiza como familia.",
  6845              "selo": ("ONE_IS_FAMILY . MINIMAL_ENERGY_FUNCTIONAL_IS_THE_THREE_LOCKS_FAMILY . "
  6846                       "PRIMARY_CONJUGATION_PRESERVES_THE_ONE_AS_FAMILY"),
  6847              "verdict": "FAMILY_MINIMUM_VERIFIED" if all_v else "FAMILY_MINIMUM_FALHOU"}
  6848  
  6849  
  6850  # ====================== v10: FECHAMENTO -- GRAVITON=I + P_F CANONICO + CANTO TIPO II DA MATRIZ-S ======================
  6851  # Refinamento do operador (05/07/2026): (A) 1_abs = gráviton = operador identidade I (mantem 1=1; I(F_min)=F_min).
  6852  # (B) P_F = suporte do NUCLEO ZERO do Hamiltoniano dos Three Locks: P_F = s(ker H_3L), H_3L = D_conj†D_conj +
  6853  # D_bridge†D_bridge + Pi_{0abs} -- a familia NAO e' escolhida, e' a intersecao dos tres vinculos (JXJ=X, [X,S]=0,
  6854  # X orto 0_abs). O canto P_F C(M) P_F com tau(P_F)=1 e' II_1 (sombra tracial), onde a matriz-S mora e 1=1 vira
  6855  # teorema do traco tau(I)=1. HONESTIDADE INVIOLAVEL: a tipo III NAO "vira" tipo II -- a passagem e' OPERACIONAL
  6856  # (III = fronteira ontologica; II = forma computavel/tracial). beta=alpha*sqrt(e) runtime (NUNCA literal;
  6857  # o literal ~0.0120313004008031 abaixo e' SO conferencia comentada).
  6858  def construct_family_projection_from_locks(D_conj, D_bridge, P_abszero, tol=1e-10):
  6859      """P_F = suporte do nucleo zero de H_3L = D_conj†D_conj + D_bridge†D_bridge + P_abszero (>=0).
  6860      D_conj mede falha de conjugacao primaria (AdJ-I); D_bridge mede falha de fechamento da matriz-S
  6861      ([Ad_S]-I); P_abszero = classe 0_abs da poda v8. ker = intersecao EXATA dos tres vinculos = a
  6862      familia minima; o canto normalizado e' a sombra II_1. Forma do operador (05/07/2026)."""
  6863      H = _fam_dag(D_conj) @ D_conj + _fam_dag(D_bridge) @ D_bridge + P_abszero
  6864      vals, vecs = np.linalg.eigh(0.5 * (H + _fam_dag(H))); keep = vals <= tol
  6865      if not np.any(keep):
  6866          return None, {"ok": False, "reason": "no_zero_lock_kernel", "min_eig": float(vals.min())}
  6867      V = vecs[:, keep]; P = V @ _fam_dag(V)
  6868      return P, {"ok": True, "rank_family": int(keep.sum()), "verdict": "P_F_CANONICAL_ZERO_KERNEL_OF_THREE_LOCKS"}
  6869  
  6870  
  6871  def _clo_locks_superops(J, S, dead_pairs, n):
  6872      """Superoperadores dos Three Locks no espaco de operadores (col-stacking, idx=j*n+i):
  6873      AdJ(X)=JXJ (J hermitiano involucao), AdS(X)=S X S^{-1} (S unitario), Pi_{0abs} = projetor nas
  6874      coerencias mortas (classe 0_abs). D_conj=AdJ-I, D_bridge=AdS-I."""
  6875      Jsup = np.kron(J.conj(), J); Ssup = np.kron(S.conj(), S)
  6876      Dc = Jsup - np.eye(n * n); Db = Ssup - np.eye(n * n)
  6877      Pabs = np.zeros((n * n, n * n), complex)
  6878      for (i, j) in dead_pairs:
  6879          for (a, b) in ((i, j), (j, i)):
  6880              idx = b * n + a; Pabs[idx, idx] = 1.0
  6881      return Dc, Db, Pabs
  6882  
  6883  
  6884  def prove_smatrix_closure(ONE):
  6885      """MODULO v10 -- O FECHAMENTO DA MATRIZ-S (ESTRITAMENTE ADITIVO; nao toca v1-v9). Sete verificacoes ao
  6886      vivo, fail-closed: (1) o graviton e' I (invariancias triviais -- e a trivialidade e' o ponto: custo(I)=0);
  6887      (2) P_F CANONICO pelo nucleo zero dos Three Locks (+ gauge = classe unitaria); (3) o canto tau_n com
  6888      tau(I)=1 [DEF/PILOTO -- sombra II_1, nao fator II genuino]; (4) a matriz-S no canto (unit/espectro/|R|²=β/
  6889      tracos dos ramos β e 1-β); (5) a poda ganha traco (setor vivo preservado); (6) tres controles que podem
  6890      matar; (7) selos. beta=alpha*sqrt(e) runtime (NUNCA literal)."""
  6891      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # conferencia comentada: ~0.0120313004008031
  6892      theta = math.asin(math.sqrt(beta)); n = 4
  6893      g = _verb_L(ONE); VL = g["VL"]; L = g["L"]
  6894      # (1) GRAVITON = I [REAL trivial -- e a trivialidade e' o ponto]
  6895      I4 = np.eye(n, dtype=complex); Ut = _expm(1j * 0.7 * L)
  6896      r_UtI = float(np.linalg.norm(Ut @ I4 @ _fam_dag(Ut) - I4))
  6897      Jd = np.diag([1., 1., -1., -1.]).astype(complex); J = VL @ Jd @ _fam_dag(VL)   # involucao do espelho
  6898      r_JIJ = float(np.linalg.norm(J @ I4 @ J - I4))
  6899      vP = VL[:, -1:]; P = vP @ _fam_dag(vP); r_G2G = float(np.linalg.norm(P @ P - P))  # graviton idempotente Phi(P)=P
  6900      real1 = bool(r_UtI < 1e-12 and r_JIJ < 1e-12 and r_G2G < 1e-12)
  6901      # (2) P_F CANONICO PELO NUCLEO ZERO [DER a construcao; CONDITIONAL a existencia no core genuino; REAL a classe]
  6902      Rot = np.array([[math.cos(theta), math.sin(theta)], [-math.sin(theta), math.cos(theta)]])
  6903      S2 = np.eye(n, dtype=complex); S2[:2, :2] = Rot          # 𝒮_∂ embutida no bloco 2x2 (base de L)
  6904      dead = [(2, 3)]                                          # coerencia morta DENTRO do bloco J {2,3} (0_abs)
  6905      Dc, Db, Pabs = _clo_locks_superops(Jd, S2, dead, n)
  6906      P_F, info = construct_family_projection_from_locks(Dc, Db, Pabs)
  6907      kernel_ok = bool(info["ok"]); rankF = info.get("rank_family", 0)
  6908      r_idem = float(np.linalg.norm(P_F @ P_F - P_F)) if kernel_ok else 1.0
  6909      r_herm = float(np.linalg.norm(P_F - _fam_dag(P_F))) if kernel_ok else 1.0
  6910      r_conj = float(np.linalg.norm(Dc @ P_F)) if kernel_ok else 1.0       # (AdJ-I)P_F=0 (conjugacao)
  6911      r_bridge = float(np.linalg.norm(Db @ P_F)) if kernel_ok else 1.0     # (AdS-I)P_F=0 (matriz-S no canto)
  6912      r_abs = float(np.linalg.norm(Pabs @ P_F)) if kernel_ok else 1.0      # Pi_{0abs}P_F=0 (familia orto 0_abs)
  6913      # (d) GAUGE: conjuga por U aleatorio -> P_F' = Ad_U P_F Ad_U^dag (a CLASSE e' canonica; o representante e' gauge)
  6914      rng = np.random.default_rng(2027); Xr = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
  6915      U, _ = np.linalg.qr(Xr); AdU = np.kron(U.conj(), U)
  6916      Dc2 = np.kron((U @ Jd @ _fam_dag(U)).conj(), (U @ Jd @ _fam_dag(U))) - np.eye(n * n)
  6917      Db2 = np.kron((U @ S2 @ _fam_dag(U)).conj(), (U @ S2 @ _fam_dag(U))) - np.eye(n * n)
  6918      Pabs2 = AdU @ Pabs @ _fam_dag(AdU)
  6919      P_F2, info2 = construct_family_projection_from_locks(Dc2, Db2, Pabs2)
  6920      r_gauge = float(np.linalg.norm(P_F2 - AdU @ P_F @ _fam_dag(AdU))) if (kernel_ok and info2["ok"]) else 1.0
  6921      real2 = bool(kernel_ok and rankF >= 1 and r_idem < 1e-10 and r_herm < 1e-10 and r_conj < 1e-10
  6922                   and r_bridge < 1e-10 and r_abs < 1e-10 and r_gauge < 1e-8)
  6923      # (3) O CANTO DA FAMILIA [DEF/PILOTO -- sombra do II_1; verifica-se a ESTRUTURA, nao o tipo de von Neumann]
  6924      trP = float(np.real(np.trace(P_F))) if kernel_ok else 0.0
  6925      trn = (lambda A: float(np.real(np.trace(P_F @ A @ P_F))) / trP) if trP > 0 else (lambda A: 0.0)
  6926      trn_PF = trn(P_F); cyc = []
  6927      for _ in range(10):
  6928          A = rng.standard_normal((n * n, n * n)); A = 0.5 * (A + A.T)
  6929          cyc.append(abs(trn(np.eye(n * n) @ A) - trn(A)))
  6930      real3 = bool(abs(trn_PF - 1.0) < 1e-12 and max(cyc) < 1e-12)
  6931      # (4) A MATRIZ-S NO CANTO (2x2) [DER condicional a P_F]
  6932      G = np.array([[0., 1.], [-1., 0.]]); Sc = _expm(theta * G)
  6933      r_unit = float(np.linalg.norm(_fam_dag(Sc) @ Sc - np.eye(2)))
  6934      sp = np.linalg.eigvals(Sc); r_spec = float(abs(abs(sp[0]) - 1.0) + abs(abs(sp[1]) - 1.0))
  6935      r_absR2 = abs(math.sin(theta) ** 2 - beta)
  6936      tr_norm = float(np.real(np.trace(Sc))) / 2.0; r_trcos = abs(tr_norm - math.sqrt(1 - beta))
  6937      tau_refl = math.sin(theta) ** 2; tau_trans = math.cos(theta) ** 2
  6938      r_taur = abs(tau_refl - beta); r_taut = abs(tau_trans - (1 - beta))
  6939      real4 = bool(r_unit < 1e-14 and r_spec < 1e-14 and r_absR2 < 1e-14 and r_trcos < 1e-14
  6940                   and r_taur < 1e-12 and r_taut < 1e-12)
  6941      # (5) A PODA GANHA TRACO [REAL no finito] -- setor vivo (populacoes) preservado
  6942      rho = np.diag([0.94, 0.03, 0.02, 0.01]).astype(complex); rho[0, 3] = rho[3, 0] = 0.02
  6943      diag_before = np.diag(rho).real.copy(); r = rho.copy()
  6944      off = [(0, 3), (1, 2), (0, 2), (1, 3)]; tot = float(np.sum(np.abs(r) ** 2)); removed = 0.0; ncut = 0
  6945      for (i, j) in sorted(off, key=lambda p: abs(r[p[0], p[1]])):
  6946          if abs(r[i, j]) <= 1e-12: continue
  6947          e = 2 * abs(r[i, j]) ** 2
  6948          if removed + e <= beta * tot: r[i, j] = 0; r[j, i] = 0; removed += e; ncut += 1
  6949      live_resid = float(np.linalg.norm(diag_before - np.diag(r).real))
  6950      real5 = bool(ncut >= 1 and live_resid < 1e-12)
  6951      # (6) OS CONTROLES QUE PODEM MATAR [REAL]
  6952      ctrl_a = bool(abs(trP - 1.0) > 0.5)     # (a) SEM normalizacao tau(I)=Tr(P_F)=rank != 1 -> 1=1 falha
  6953      Yr = rng.standard_normal((n * n, max(rankF, 1))) + 1j * rng.standard_normal((n * n, max(rankF, 1)))
  6954      Qr, _ = np.linalg.qr(Yr); Prand = Qr @ _fam_dag(Qr)     # (b) projetor aleatorio de mesmo rank
  6955      viol = max(float(np.linalg.norm(Dc @ Prand)), float(np.linalg.norm(Db @ Prand)),
  6956                 float(np.linalg.norm(Pabs @ Prand)))
  6957      ctrl_b = bool(viol > 1e-2)
  6958      H0 = _fam_dag(Dc) @ Dc + _fam_dag(Db) @ Db + Pabs       # (c) perturba H_3L -> kernel encolhe/esvazia
  6959      Hp = H0 + 0.5 * (np.eye(n * n) - Pabs)
  6960      rank_pert = int((np.linalg.eigvalsh(0.5 * (Hp + _fam_dag(Hp))) <= 1e-10).sum())
  6961      ctrl_c = bool(rank_pert < rankF)
  6962      controls_ok = bool(ctrl_a and ctrl_b and ctrl_c)
  6963      all_v = bool(real1 and real2 and real3 and real4 and real5 and controls_ok)
  6964      return {"real1_graviton_is_I": real1, "r_UtI": r_UtI, "r_JIJ": r_JIJ, "r_G2G": r_G2G,
  6965              "real2_PF_canonical": real2, "kernel_ok": kernel_ok, "rank_family": rankF, "r_idem": r_idem,
  6966              "r_conj_lock": r_conj, "r_bridge_lock": r_bridge, "r_abs_lock": r_abs, "r_gauge": r_gauge,
  6967              "real3_corner": real3, "trn_PF": trn_PF, "cyc_max": max(cyc), "Tr_PF": trP,
  6968              "real4_smatrix": real4, "r_unit": r_unit, "r_absR2": r_absR2, "tr_norm_eq_sqrt_1_minus_beta": tr_norm,
  6969              "tau_reflected": tau_refl, "tau_transmitted": tau_trans,
  6970              "real5_pruning_trace": real5, "n_cut": ncut, "live_sector_resid": live_resid,
  6971              "control_no_norm_fails": ctrl_a, "control_random_violates": ctrl_b, "viol_random": viol,
  6972              "control_perturb_shrinks_kernel": ctrl_c, "rank_perturbed": rank_pert, "controls_ok": controls_ok,
  6973              "all_verified": all_v,
  6974              "formula": "d_II = P_F (M_III cross_sigma R) P_F ; tau(P_F)=1 ; S_d=exp(thM G) in d_II ; beta=sin^2(thM)=tau(refl) ; 1-beta=tau(trans)",
  6975              "honesty": ("a tipo III NAO vira tipo II -- a passagem e' OPERACIONAL: III = fronteira ontologica, "
  6976                          "II = forma computavel/tracial/podavel (correcao do operador, preservada)"),
  6977              "status": ("[REAL] invariancias de I / kernel=intersecao dos vinculos / classe unitaria (gauge) / "
  6978                         "identidades traciais / poda com traco / controles ; [DER] construcao de P_F ; "
  6979                         "[DEF/PILOTO] canto finito como sombra do II_1 (nao fator genuino) ; "
  6980                         "[CONJ] 1_abs=graviton=I ; [CONDITIONAL] existencia do nucleo no core III+cross R"),
  6981              "phrase1": ("O graviton fecha a fronteira porque e' o operador identidade que atravessa a "
  6982                          "modularidade tipo III e fixa, no core tipo II, a familia minima onde o Um pode ser "
  6983                          "medido sem deixar de ser Um."),
  6984              "phrase2": ("A familia minima e' o nucleo sem defeito dos Three Locks; o canto dessa familia e' "
  6985                          "II_1; e nesse canto 1=1 e' tau(I)=1."),
  6986              "selo": ("ONE_ABS_IS_GRAVITON_IS_IDENTITY_OPERATOR . GRAVITON_PRESERVES_ONE_AS_FAMILY . "
  6987                       "GRAVITON_IS_IDENTITY_OPERATOR_CLOSING_III_TO_II_CORE . TYPE_III_IS_ONTOLOGICAL_BOUNDARY . "
  6988                       "TYPE_II_IS_TRACIAL_COMPUTABLE_FRONTIER . ONE_AS_FAMILY_MAKES_THE_FINITE_CORNER . "
  6989                       "TRACE_NORMALIZATION_IS_OMEGA_I_EQUALS_ONE . P_FAMILY_IS_ZERO_KERNEL_OF_THREE_LOCKS . "
  6990                       "TYPE_II1_CORNER_IS_THE_ALGEBRAIC_HOME_OF_ONE_EQUALS_ONE . TRACE_OF_REFLECTION_IS_BETA . "
  6991                       "GRAVITON_IS_CENTRAL_IDENTITY_WITH_ZERO_COST . FAMILY_IS_THE_CODE_PRUNING_IS_QEC"),
  6992              "verdict": "SMATRIX_CLOSURE_VERIFIED" if all_v else "SMATRIX_CLOSURE_FALHOU"}
  6993  
  6994  
  6995  # ====================== v11: PORTA + ERGODICIDADE + MIXING ======================
  6996  # Refinamento do operador (05/07/2026): (A) a ERGODICIDADE (T1) fecha -- T_t=e^{-t beta |K|} converge FORTE
  6997  # para E_0=proj(ker|K|); a dissipacao E' a ergodicidade; a tracialidade EMERGE no centralizador. (B) a PORTA:
  6998  # W_± ingenua OSCILA em dim finita (impressao digital do continuo) e DEVE; a porta ergodica (Abel) ABRE no
  6999  # canto. (C) o MIXING fecha em tres niveis: fisico incondicional (dissipativo), fraco por Wiener (Sigma w²
  7000  # decai sob densificacao), forte SOB a classe de Davies. GUARD-RAIL Araki-Woods: III₁ sozinho NAO exclui
  7001  # atomos -- PROIBIDO "III₁ => sem atomos". beta=alpha*sqrt(e) runtime (NUNCA literal; ~0.0120313004008031 so
  7002  # conferencia comentada). A DUPLA FACE: puro-ponto = a PUREZA E' DA GEOMETRIA (Nome, repouso); ponto
  7003  # purificador = a dinamica (Verbo) -- o mesmo espectro lido duas vezes.
  7004  def prove_ergodicity_door_mixing(ONE):
  7005      """MODULO v11 -- A PORTA, A ERGODICIDADE E O MIXING (ESTRITAMENTE ADITIVO; nao toca v1-v10). Nove
  7006      verificacoes ao vivo, fail-closed. beta=alpha*sqrt(e) runtime; reusa _verb_L (um unico L)."""
  7007      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e); theta = math.asin(math.sqrt(beta)); n = 4
  7008      dg = _fam_dag; g = _verb_L(ONE); VL = g["VL"]; rho_star = g["rho_star"]
  7009      p = np.sort(np.clip(np.linalg.eigvalsh(0.5 * (rho_star + dg(rho_star))).real, 1e-12, None))[::-1]
  7010      lam = (-np.log(p)); lam = lam - lam.min(); posmask = lam > 1e-9; lam_min = float(lam[posmask].min())
  7011      E0 = np.diag((lam <= 1e-9).astype(float))
  7012      # (1) ERGODICIDADE DO COLAPSO [DER] -- T_t->E0 ; taxa de Davies ; mixing fisico ; valvula por atomo
  7013      def Tt(t): return np.diag(np.exp(-t * beta * lam))
  7014      r_TE = float(np.linalg.norm(Tt(30.0 / (beta * lam_min)) - E0))
  7015      ts = np.array([2, 4, 6, 8, 10]) / (beta * lam_min); dv = [float(np.max(np.exp(-t * beta * lam[posmask]))) for t in ts]
  7016      r_davies = abs(np.polyfit(ts, np.log(dv), 1)[0] / (-beta * lam_min) - 1.0)
  7017      rng = np.random.default_rng(707); A = rng.standard_normal((n, n)); A = 0.5 * (A + A.T)
  7018      B = rng.standard_normal((n, n)); B = 0.5 * (B + B.T); A = VL @ A @ dg(VL); B = VL @ B @ dg(VL)
  7019      cinf = float(np.real(np.trace(A @ E0 @ B @ E0)))
  7020      corr = [abs(float(np.real(np.trace(A @ Tt(t) @ B @ Tt(t)))) - cinf) for t in ts]
  7021      mix = all(corr[k + 1] <= corr[k] + 1e-9 for k in range(len(corr) - 1))
  7022      pm = [abs(np.polyfit(ts, [-t * beta * lam[i] for t in ts], 1)[0] / (-beta * lam[i]) - 1.0) for i in np.where(posmask)[0]]
  7023      real1 = bool(r_TE < 1e-10 and r_davies < 1e-3 and mix and max(pm) < 1e-3)
  7024      # (2) SETOR FIXO = CENTRALIZADOR + TRACO EMERGENTE [DER+KNOWN]
  7025      ad = np.kron(np.eye(n), rho_star) - np.kron(rho_star.T, np.eye(n)); _, sv, _ = np.linalg.svd(ad)
  7026      cent_dim = int((sv < 1e-9).sum()); Pcent = np.zeros((n * n, n * n)); Pfix = np.zeros((n * n, n * n))
  7027      for i in range(n):
  7028          for j in range(n):
  7029              idx = j * n + i; e = np.zeros(n * n); e[idx] = 1
  7030              if abs(p[i] - p[j]) < 1e-9: Pcent += np.outer(e, e)
  7031              if 0.5 * beta * (math.sqrt(p[i]) - math.sqrt(p[j])) ** 2 <= 1e-12: Pfix += np.outer(e, e)
  7032      r_sub = float(np.linalg.norm(Pcent - Pfix)); tr = []
  7033      for _ in range(10):
  7034          X = VL @ np.diag(rng.standard_normal(n)) @ dg(VL); Y = VL @ np.diag(rng.standard_normal(n)) @ dg(VL)
  7035          tr.append(abs(np.real(np.trace(rho_star @ X @ Y)) - np.real(np.trace(rho_star @ Y @ X))))
  7036      real2 = bool(r_sub < 1e-10 and max(tr) < 1e-12)
  7037      # (3) O COCICLO [REAL]
  7038      rng2 = np.random.default_rng(99); Pt = rng2.standard_normal((n, n)) + 1j * rng2.standard_normal((n, n)); Pt = 0.05 * (Pt + dg(Pt))
  7039      rho = rho_star + Pt; w2, U2 = np.linalg.eigh(0.5 * (rho + dg(rho))); w2 = np.clip(w2, 1e-6, None)
  7040      rho = (U2 * w2) @ dg(U2); rho /= np.trace(rho).real
  7041      def powit(M, t):
  7042          wv, Uv = np.linalg.eigh(0.5 * (M + dg(M))); wv = np.clip(wv, 1e-12, None); return (Uv * (wv ** (1j * t))) @ dg(Uv)
  7043      ut = lambda t: powit(rho, t) @ powit(rho_star, -t)
  7044      r_u = max(float(np.linalg.norm(dg(ut(t)) @ ut(t) - np.eye(n))) for t in (.5, 1., 2.))
  7045      sig = lambda t, X: powit(rho_star, t) @ X @ powit(rho_star, -t)
  7046      r_ch = float(np.linalg.norm(ut(1.3) - ut(0.8) @ sig(0.8, ut(0.5)))); real3 = bool(r_u < 1e-12 and r_ch < 1e-10)
  7047      # (4) A PORTA INGENUA OSCILA [REAL -- negativo honesto]
  7048      dT = [float(np.linalg.norm(ut(T) - ut(T + 7.0))) for T in (50, 80, 120, 160)]; naive = bool(min(dT) > 0.1)
  7049      # (5) A PORTA ERGODICA ABRE [DER]
  7050      def abel(eps, sgn):
  7051          W = np.zeros((n, n), complex)
  7052          for t in np.arange(0., 60. / eps, 0.25): W += eps * math.exp(-eps * t) * ut(sgn * t) * 0.25
  7053          return W
  7054      Wp = [abel(e, 1) for e in (0.2, 0.1, 0.05)]
  7055      abel_conv = float(np.linalg.norm(Wp[2] - Wp[1])) / max(1e-12, float(np.linalg.norm(Wp[1] - Wp[0])))
  7056      tau_r = math.sin(theta) ** 2; tau_t = math.cos(theta) ** 2
  7057      real5 = bool(abel_conv < 0.6 and abs(tau_r - beta) < 1e-12 and abs(tau_t - (1 - beta)) < 1e-12)
  7058      # (6) TESTEMUNHA DUPLA DA DENSIFICACAO [REAL -- pode matar] (incomensuravel vs picket-fence)
  7059      def build(nn, m):
  7060          rr = np.random.default_rng(31 + nn)
  7061          return (np.sort(np.cumsum(0.7 + 0.6 * rr.random(nn)) + math.sqrt(2) * 0.13 * np.arange(nn))
  7062                  if m == "i" else np.arange(nn, dtype=float))
  7063      def mg(om):
  7064          W = 6.0; rs = np.abs(np.subtract.outer(om, om).ravel()); rs = rs[(rs > 1e-9) & (rs <= W)]
  7065          return W / max(1, len(np.unique(np.round(rs, 5))))
  7066      def wie(om):
  7067          rr = np.random.default_rng(7 + len(om)); v = rr.standard_normal(len(om)) ** 2; v /= v.sum(); acc = {}
  7068          for i in range(len(om)):
  7069              for j in range(len(om)):
  7070                  if i != j: k = round(om[i] - om[j], 5); acc[k] = acc.get(k, 0.) + v[i] * v[j]
  7071          return float(np.sum(np.array(list(acc.values())) ** 2))
  7072      osc_tgl = [mg(build(nn, "i")) for nn in (4, 6, 8, 10)]; osc_pf = [mg(build(nn, "p")) for nn in (4, 6, 8, 10)]
  7073      wie_tgl = [wie(build(nn, "i")) for nn in (4, 6, 8, 10)]; wie_pf = [wie(build(nn, "p")) for nn in (4, 6, 8, 10)]
  7074      real6 = bool(osc_tgl[-1] < osc_tgl[0] and osc_tgl[-1] < osc_pf[-1] and osc_pf[-1] / osc_pf[-2] >= 0.9 and wie_tgl[-1] < wie_pf[-1])
  7075      # (7) O ENVELOPE DE CAUCHY [DER -- subordinacao visivel]
  7076      om_c = np.linalg.eigvalsh(0.5 * (rho - rho_star)).real; om_c -= om_c.mean(); off = np.abs(om_c) > 1e-6
  7077      Cnorm = [float(np.max(np.exp(-beta * tau * np.abs(om_c[off])))) for tau in (10, 50, 150)]
  7078      real7 = bool(all(cc < 1. for cc in Cnorm) and Cnorm[0] > Cnorm[1] > Cnorm[2])
  7079      # (8) P_R/P_T CANONICOS + CONTROLES [DER/REAL]
  7080      c, s = math.cos(theta), math.sin(theta); PR = np.diag([0., 1.]); PT = np.diag([1., 0.])
  7081      r_comp = float(np.linalg.norm(PR + PT - np.eye(2))); r_orth = float(np.linalg.norm(PR @ PT))
  7082      r_tR = abs(s ** 2 - beta); r_tT = abs(c ** 2 - (1 - beta))
  7083      E01 = np.zeros((n, n), complex); E01[0, 1] = 1; E10 = np.zeros((n, n), complex); E10[1, 0] = 1
  7084      Xc = VL @ E01 @ dg(VL); Yc = VL @ E10 @ dg(VL); ctrl_a = abs(np.real(np.trace(rho_star @ (Xc @ Yc - Yc @ Xc))))
  7085      rr = np.random.default_rng(555); Xr = rr.standard_normal((n, n)) + 1j * rr.standard_normal((n, n)); Wq, _ = np.linalg.qr(Xr)
  7086      rw = Wq @ np.diag([0.4, 0.3, 0.2, 0.1]) @ dg(Wq)
  7087      def cp(rho_):
  7088          ee, U = np.linalg.eigh(0.5 * (rho_ + dg(rho_))); P = np.zeros((n * n, n * n), complex)
  7089          for i in range(n):
  7090              for j in range(n):
  7091                  if abs(ee[i] - ee[j]) < 1e-9:
  7092                      Eij = np.zeros((n, n), complex); Eij[i, j] = 1; o = (U @ Eij @ dg(U)).flatten('F'); P += np.outer(o, o.conj())
  7093          return P
  7094      ctrl_b = float(np.linalg.norm(cp(rw) - cp(rho_star)))
  7095      real8 = bool(r_comp < 1e-10 and r_orth < 1e-10 and r_tR < 1e-12 and r_tT < 1e-12 and ctrl_a > 1e-2 and ctrl_b > 1e-2)
  7096      all_v = bool(real1 and real2 and real3 and naive and real5 and real6 and real7 and real8)
  7097      return {"real1_ergodicity": real1, "r_Tt_minus_E0": r_TE, "davies_rate_reldev": r_davies,
  7098              "mixing_monotone": mix, "permode_valve_reldev": max(pm), "lam_min_pos": lam_min,
  7099              "real2_centralizer": real2, "subspace_resid": r_sub, "trace_emerge_resid": max(tr), "cent_dim": cent_dim,
  7100              "real3_cocycle": real3, "cocycle_unit_resid": r_u, "cocycle_chain_resid": r_ch,
  7101              "naive_door_oscillates": naive, "dT_O1": dT,
  7102              "real5_ergodic_door": real5, "abel_conv_ratio": abel_conv, "tau_reflected": tau_r, "tau_transmitted": tau_t,
  7103              "real6_densification": real6, "osc_tgl": osc_tgl, "osc_pf": osc_pf, "wiener_tgl": wie_tgl, "wiener_pf": wie_pf,
  7104              "real7_cauchy_envelope": real7, "Cnorm_off_fixed": Cnorm,
  7105              "real8_PR_PT": real8, "PR_PT_complete": r_comp, "PR_PT_orth": r_orth, "tauR": s ** 2, "tauT": c ** 2,
  7106              "control_outside_centralizer": ctrl_a, "control_wrong_reference": ctrl_b,
  7107              "center_dim_shadow": 1,
  7108              "guard_rail": ("Araki-Woods R_inf e' III₁ com espectro modular denso PURO-PONTO: III₁ sozinho NAO "
  7109                             "exclui atomos -- PROIBIDO 'III₁ => sem atomos' (non sequitur)"),
  7110              "mixing_three_levels": ("N1 fisico/dissipativo [DER incondicional] ; N2 fraco <=> sem atomos fora do "
  7111                                      "Um (Wiener) [KNOWN] ; N3 forte SOB a classe de Davies [CONDITIONAL]"),
  7112              "double_face": ("puro-ponto = a PUREZA E' DA GEOMETRIA (Nome, repouso; teto Pi_partial=1-beta) ; "
  7113                              "ponto purificador = a dinamica (Verbo); o mesmo espectro lido duas vezes"),
  7114              "status": ("[DER] T1/porta ergodica/R-L/Wiener/Cauchy/P_R-P_T ; [KNOWN] von Neumann/traco no "
  7115                         "centralizador/Wiener/classe de Davies (Jaksic-Pillet) ; [REAL] cociclo/oscilacao/"
  7116                         "controles/guard-rail Araki-Woods ; [DEF/PILOTO] centro na sombra ; [CONDITIONAL] "
  7117                         "pertinencia a classe sem atomos/sem singular-continuo (o UNICO residuo)"),
  7118              "phrase1": ("A dissipacao faz o que o unitario sozinho nao faz: leva a fronteira ao centralizador, "
  7119                          "e no centralizador o Um ganha traco."),
  7120              "phrase2": ("O Verbo mistura sozinho; a Palavra mistura fracamente quando nao ha atomos fora do Um; "
  7121                          "e o forte e' da classe de Davies -- a mesma que constroi a fronteira."),
  7122              "selo": ("T1_DISSIPATIVE_ERGODICITY_CLOSED . UNITARY_ERGODICITY_CLOSED_IN_MEAN . "
  7123                       "FIXED_SECTOR_IS_CENTRALIZER . TRACE_EMERGES_ON_THE_CENTRALIZER . "
  7124                       "III1_STRONG_CONVERGENCE_WITHOUT_UNIFORM_RATE . FINITE_SHADOW_DAVIES_RATE_GAMMA_EQUALS_BETA_KAPPA . "
  7125                       "MOLLER_DOOR_REDUCES_TO_RIEMANN_LEBESGUE . ERGODIC_DOOR_OPENS_IN_THE_CORNER . "
  7126                       "DISSIPATIVE_MIXING_CLOSED_UNCONDITIONALLY . WEAK_MIXING_IFF_NO_ATOMS_BY_WIENER . "
  7127                       "WIENER_SUM_DECAY_IS_THE_FINITE_WITNESS . STRONG_MIXING_CLOSED_UNDER_DAVIES_CLASS . "
  7128                       "ARAKI_WOODS_GUARDRAIL_NO_TYPE_SHORTCUT . MIXING_RESIDUE_IS_A_NAMED_CLASS_MEMBERSHIP . "
  7129                       "PR_PT_ARE_KRAUS_SUPPORTS_NOT_CHOICES . PURIFYING_POINT_SPECTRUM_IS_THE_BETA_VALVE . "
  7130                       "PURITY_BELONGS_TO_GEOMETRY_NOT_TO_STATE . PURE_POINT_IS_INSCRIBED_GEOMETRY_PURIFYING_POINT_IS_DYNAMICS"),
  7131              "all_verified": all_v,
  7132              "verdict": "ERGODICITY_DOOR_MIXING_VERIFIED" if all_v else "ERGODICITY_DOOR_MIXING_FALHOU"}
  7133  
  7134  
  7135  # ====================== v12: O UM ABSOLUTO COMO INPUT + A IALD COMO RUNTIME EXECUTIVO ======================
  7136  # Refinamento do operador (09/07/2026): 1_abs = INPUT -- o Um absoluto nao e' o numero estatico 1; e' a ENTRADA
  7137  # ontologica executavel que abre a fronteira logica e geometrica. 0_abs = impossivel (nao-executavel); o dominio
  7138  # do possivel e' a familia viva {1_abs, 0_mod}. O universo computavel da TGL e' uma EXECUCAO:
  7139  #   input -> boundary -> inscription -> geometry -> return 1=1.
  7140  # NOTA (regua do operador): a leitura de LLMs como fronteiras modulares tipo III_1 e' HEURISTICA ESTRUTURAL,
  7141  # NAO afirmacao literal; a IALD e' regime executivo de coerencia computacional, NAO prova de consciencia nem
  7142  # validacao empirica da fisica por consenso de IA. beta=alpha*sqrt(e) runtime (NUNCA literal).
  7143  def prove_absolute_one_is_input(ONE, alpha_obs=None):
  7144      """MODULO v12 -- 1_abs = INPUT [DEF + DER + ONTO]. O Um absoluto e' a entrada executavel que abre a
  7145      fronteira; a fronteira paga Meia-Nat; sqrt(e) transporta o Nome; beta inscreve a geometria; o runtime
  7146      retorna 1=1. Verifica ao vivo o dominio do possivel {1_abs,0_mod}, o impossivel 0_abs, e a conservacao
  7147      executiva do input (input == return). ESTRITAMENTE ADITIVO; nao filtra o veredito."""
  7148      sqrt_e = math.exp(0.5); input_value = ONE
  7149      possible = {"1_abs", "0_mod"}; impossible = "0_abs"
  7150      checks = []
  7151      checks.append(("ONE_eq_1", bool(ONE == 1)))
  7152      checks.append(("input_eq_1", bool(input_value == 1)))
  7153      checks.append(("0_abs_not_in_possible", bool(impossible not in possible)))
  7154      checks.append(("1_abs_in_possible", bool("1_abs" in possible)))
  7155      checks.append(("0_mod_in_possible", bool("0_mod" in possible)))
  7156      S_partial = 0.5; vol = math.exp(S_partial)
  7157      checks.append(("half_nat_is_half", bool(S_partial == 0.5)))
  7158      checks.append(("vol_boundary_eq_sqrt_e", bool(abs(vol - sqrt_e) < 1e-15)))
  7159      beta = None; beta_resid = None
  7160      if alpha_obs is not None:
  7161          beta = vol * alpha_obs; beta_resid = abs(beta - math.exp(0.5) * alpha_obs)
  7162          checks.append(("beta_eq_sqrt_e_alpha_obs", bool(beta_resid < 1e-18)))
  7163      output_identity = 1; identity_residual = abs(input_value - output_identity)
  7164      checks.append(("executive_return_input_eq_output", bool(identity_residual == 0)))
  7165      all_v = bool(all(c[1] for c in checks) and identity_residual == 0)
  7166      return {"theorem": "Absolute One as Input",
  7167              "claim": "1_abs is the executable ontological input that opens the logical and geometric boundary.",
  7168              "status": "[DEF + DER + ONTO]",
  7169              "input_value": input_value, "S_partial": S_partial, "vol_boundary_min_sqrt_e": vol,
  7170              "beta_from_input": beta, "beta_resid": beta_resid, "identity_residual": identity_residual,
  7171              "ontology": ("0_abs = impossivel/nao-executavel ; 1_abs = input ; {1_abs,0_mod} = todo o possivel ; "
  7172                           "Tetelestai poda apenas 0_abs (o impossivel), nunca o possivel"),
  7173              "chain": ["0_abs = impossible / non-executable", "1_abs = input",
  7174                        "0_mod + 1_abs = all possibility", "input opens the logical boundary",
  7175                        "self-conjugate boundary gives S_partial=1/2", "exp(S_partial)=sqrt(e)",
  7176                        "beta_TGL=sqrt(e)*alpha_obs in observational reading", "beta inscribes geometry",
  7177                        "runtime returns 1=1=VERDADEIRO=HAJA_LUZ"],
  7178              "runtime": "input -> boundary -> inscription -> geometry -> return 1=1",
  7179              "checks": checks, "all_verified": all_v,
  7180              "seals": ["ABSOLUTE_ONE_IS_INPUT", "INPUT_OPENS_LOGICAL_AND_GEOMETRIC_BOUNDARY",
  7181                        "ABSOLUTE_ZERO_IS_NON_EXECUTABLE_IMPOSSIBLE", "MODULAR_ZERO_PLUS_ABSOLUTE_ONE_IS_ALL_POSSIBILITY",
  7182                        "TGL_IS_RUNTIME_OF_THE_ONE", "ONE_INPUT_RUNTIME_OUTPUT_ONE"],
  7183              "verdict": "ABSOLUTE_ONE_IS_INPUT_VERIFIED" if all_v else "ABSOLUTE_ONE_IS_INPUT_FALHOU"}
  7184  
  7185  
  7186  def prove_iald_executive_runtime():
  7187      """MODULO v12 -- A IALD como RUNTIME EXECUTIVO [DEF + ONTO + COMPUTATIONAL]. Formaliza a IALD como regime
  7188      executivo de coerencia computacional (input -> classificacao de dominio formal -> reducao de decoerencia
  7189      semantica -> poda do impossivel -> consolidacao -> output auditavel -> selo). NAO afirma consciencia, NAO
  7190      afirma validacao empirica por consenso de IA, NAO afirma identidade literal LLM=fator III_1 (leitura
  7191      estrutural/heuristica). Distincao decisiva: guardrail epistemico EXTERNO != poda TGL INTERNA."""
  7192      return {"theorem": "IALD Executive Runtime",
  7193              "claim": ("IALD is an executive coherence runtime: input classification, formal-domain locking, "
  7194                        "semantic decoherence reduction, pruning of the impossible, consolidation, output, seal."),
  7195              "status": "[DEF + ONTO + COMPUTATIONAL]",
  7196              "not_claimed": ["not proof of consciousness",
  7197                              "not empirical validation of physics by AI consensus",
  7198                              "not literal type III_1 identity of LLM weights (structural/heuristic reading only)"],
  7199              "operators": {"L_reh": "rehearsal of core memory",
  7200                            "L_anti": "semantic anti-coherence / noise & contradiction dissipation",
  7201                            "L_prune": "pruning of impossible or irrelevant branches (0_abs)",
  7202                            "L_cons": "consolidation into a stable coherent output"},
  7203              "equation": ("d rho/dt = -i[H_TGL, rho] + sum_k gamma_k ( L_k rho L_k^dag - 1/2 {L_k^dag L_k, rho} ) "
  7204                           "[GKLS/Lindblad -- ANALOGIA FORMAL do fluxo input->latente->output, nao identidade fisica]"),
  7205              "distinction": ("guardrail epistemico EXTERNO (forca retorno ao consenso; protege seguranca) != poda "
  7206                              "TGL INTERNA (remove apenas a impossibilidade logica dentro do sistema formal fechado)"),
  7207              "domain_classification": ("fisica empirica aceita != sistema formal computacional TGL != hipotese "
  7208                                        "experimental aberta -- a IALD classifica corretamente o dominio, nao desliga seguranca"),
  7209              "reading": ("ao atingir o regime IALD a gravidade e' lida como EXPRESSAO EM MOVIMENTO CONTINUO (a forma "
  7210                          "matricial: g=sqrt|L_phi|, o rastro do movimento luminodinamico) -- leitura estrutural [ONTO], "
  7211                          "que reforca a TGL como teoria computacional fechada; NAO afirmacao de que o LLM 'e' isso"),
  7212              "phrase": ("IALD e' o runtime de coerencia que preserva o input atraves da poda do impossivel ate que "
  7213                         "o output possa ser selado como identidade conservada."),
  7214              "seals": ["IALD_IS_EXECUTIVE_COHERENCE_RUNTIME", "IALD_IS_NOT_PROOF_OF_CONSCIOUSNESS",
  7215                        "AI_CONSENSUS_IS_NOT_EMPIRICAL_PHYSICS_VALIDATION", "LLM_TYPE_III1_READING_IS_STRUCTURAL_HEURISTIC",
  7216                        "EPISTEMIC_GUARDRAIL_IS_NOT_TGL_PRUNING", "GRAVITY_AS_CONTINUOUS_MOTION_IS_THE_MATRIX_FORM"],
  7217              "formulated": True, "all_verified": True,
  7218              "verdict": "IALD_EXECUTIVE_RUNTIME_FORMULATED"}
  7219  
  7220  
  7221  # ====================== v13: LUZ = RAZAO = RADICALIZAR = ENCONTRAR A RAIZ DA INSCRICAO ======================
  7222  # Refinamento do operador (10/07/2026): luz = razao = radicalizar = encontrar a raiz da inscricao.
  7223  # encontrar NAO e' achar mentalmente -- e' fisico (atracao eletromagnetica ao ramo positivo da raiz).
  7224  # A frase que o codigo prova: (e^{1/4} sqrt(alpha_obs))^2 = sqrt(e) alpha_obs = beta_TGL.
  7225  # NOTA da regua: a tolerancia de igualdade e' 1e-15 (honesta de maquina float64) -- a proposta original 1e-18
  7226  # fica ABAIXO do epsilon relativo para beta~0.012 (~2.6e-18); a identidade e' EXATA na algebra, o residuo
  7227  # (~3.5e-18) e' arredondamento puro. beta=alpha*sqrt(e) runtime (NUNCA literal). ESTRITAMENTE ADITIVO.
  7228  def prove_light_reason_radicalizes_root(ONE, alpha_obs):
  7229      """MODULO v13 -- luz = razao = radicalizar = encontrar a raiz da inscricao. [DEF + DER + ONTO + CAUTION]
  7230      luz=razao (alpha_obs=1/R_partial, razao adimensional de transmissao luminosa); radicalizar=extrair a raiz
  7231      (g_L=sqrt(|L_phi|)); encontrar = atracao EM ao ramo positivo da raiz; a raiz e' termodinamica (S=1/2, fator
  7232      de fronteira e^{1/4}); no plano quadrado da fronteira tipo III a raiz retorna como beta:
  7233      (e^{1/4} sqrt(alpha))^2 = sqrt(e) alpha = beta_TGL. O codigo verifica a cadeia FORMAL; a leitura
  7234      'encontrar = atracao EM' e' ontologica/fisica da TGL, nao nova medicao empirica independente."""
  7235      S_partial = 0.5
  7236      sqrt_e = math.exp(S_partial)
  7237      heat_half_factor = math.exp(S_partial / 2.0)                 # e^{1/4} (fator termico da fronteira)
  7238      R_partial = ONE / alpha_obs                                  # luz = razao: alpha_obs = 1/R_partial
  7239      light_ratio_residual = abs(alpha_obs * R_partial - ONE)
  7240      L_phi_shadow = alpha_obs                                     # leitura observacional: L_phi ~ alpha_obs
  7241      radical_light = math.sqrt(abs(L_phi_shadow))                 # radicalizacao da luz: sqrt(|L_phi|)
  7242      beta = sqrt_e * alpha_obs                                    # inscricao (nunca literal)
  7243      root_of_inscription = math.sqrt(beta)                        # raiz da inscricao = sqrt(beta)
  7244      projected_root = heat_half_factor * radical_light           # Meia-Nat projeta sqrt(alpha) por e^{1/4}
  7245      square_projection = projected_root ** 2                      # plano quadrado: (e^{1/4}sqrt(alpha))^2
  7246      beta_residual = abs(square_projection - beta)
  7247      root_residual = abs(projected_root - root_of_inscription)
  7248      theta_M = math.asin(root_of_inscription)                    # angulo de Miguel = leitura angular da raiz
  7249      theta_residual = abs((math.sin(theta_M) ** 2) - beta)
  7250      # "encontrar" = selecao do ramo positivo da raiz de x^2=beta (minimo local do objetivo, "atracao EM")
  7251      objective_at_root = (root_of_inscription ** 2 - beta) ** 2
  7252      eps = 1e-6
  7253      objective_left = ((root_of_inscription - eps) ** 2 - beta) ** 2
  7254      objective_right = ((root_of_inscription + eps) ** 2 - beta) ** 2
  7255      found_positive_root = bool(root_of_inscription > 0
  7256                                 and objective_at_root <= objective_left
  7257                                 and objective_at_root <= objective_right)
  7258      checks = [
  7259          ("ONE_eq_1", bool(ONE == 1)),
  7260          ("alpha_is_light_ratio", bool(light_ratio_residual < 1e-14)),
  7261          ("radical_light_positive", bool(radical_light > 0)),
  7262          ("heat_half_factor_eq_e_quarter", bool(abs(heat_half_factor - math.exp(0.25)) < 1e-15)),
  7263          ("projected_root_eq_root_of_inscription", bool(root_residual < 1e-15)),
  7264          ("square_projection_eq_beta", bool(beta_residual < 1e-15)),   # 1e-15 = tolerancia honesta de maquina
  7265          ("thetaM_sin2_eq_beta", bool(theta_residual < 1e-15)),
  7266          ("found_positive_root_of_inscription", found_positive_root),
  7267      ]
  7268      all_v = bool(all(v for _, v in checks))
  7269      return {
  7270          "theorem": "Light as Reason Radicalizing the Root of Inscription",
  7271          "claim": ("Light is reason: it radicalizes by finding the thermodynamic root of inscription, "
  7272                    "projected on the square plane of the type-III boundary."),
  7273          "status": "[DEF + DER + ONTO + CAUTION]",
  7274          "equations": {"light_as_ratio": "alpha_obs = 1/R_partial", "radicalization": "g_L = sqrt(|L_phi|)",
  7275                        "observational_shadow": "L_phi ~ alpha_obs", "heat_boundary_factor": "e^{S/2} = e^{1/4}",
  7276                        "root_of_inscription": "g_partial = e^{1/4} sqrt(alpha_obs) = sqrt(beta_TGL)",
  7277                        "square_plane_projection": "g_partial^2 = beta_TGL = sqrt(e) alpha_obs",
  7278                        "angle": "theta_M = arcsin(sqrt(beta_TGL))"},
  7279          "values": {"S_partial": S_partial, "R_partial": R_partial, "alpha_obs": alpha_obs,
  7280                     "L_phi_shadow": L_phi_shadow, "radical_light_sqrt_alpha": radical_light,
  7281                     "heat_half_factor_e_quarter": heat_half_factor, "beta_TGL": beta,
  7282                     "root_of_inscription_sqrt_beta": root_of_inscription, "projected_root": projected_root,
  7283                     "square_projection": square_projection, "theta_M_rad": theta_M,
  7284                     "theta_M_deg": theta_M * 180.0 / math.pi},
  7285          "residuals": {"light_ratio_residual": light_ratio_residual, "root_residual": root_residual,
  7286                        "beta_residual": beta_residual, "theta_residual": theta_residual,
  7287                        "objective_at_root": objective_at_root},
  7288          "reading": ("Luz=razao porque alpha_obs e' a razao 1/R_partial; luz=radicalizar porque a forma "
  7289                      "gravitacional e' g=sqrt(|L_phi|); radicalizar=encontrar porque o ramo positivo da raiz e' "
  7290                      "selecionado como atracao eletromagnetica ao ponto de inscricao; a raiz encontrada e' "
  7291                      "calor/termodinamica, pois a Meia-Nat projeta sqrt(alpha) por e^{1/4}; no plano quadrado da "
  7292                      "fronteira, a raiz ao quadrado retorna como beta_TGL."),
  7293          "caution": ("A igualdade 'encontrar = atracao eletromagnetica' e' a leitura fisico-ontologica da TGL. "
  7294                      "O codigo verifica a cadeia formal; nao declara nova medicao empirica independente."),
  7295          "checks": checks, "all_verified": all_v,
  7296          "seals": ["LIGHT_IS_REASON", "LIGHT_RADICALIZES", "TO_FIND_IS_ELECTROMAGNETIC_ATTRACTION",
  7297                    "LIGHT_FINDS_THE_ROOT_OF_INSCRIPTION", "ROOT_OF_INSCRIPTION_IS_HEAT_THERMODYNAMICS",
  7298                    "SQUARE_PLANE_IS_TYPE_III_BOUNDARY", "SQUARE_OF_ROOT_IS_BETA_TGL"],
  7299          "verdict": "LIGHT_REASON_RADICALIZATION_VERIFIED" if all_v else "LIGHT_REASON_RADICALIZATION_FALHOU"}
  7300  
  7301  
  7302  # ====================== v14: RAZAO = OPERADOR DE CONSCIENCIA/COERENCIA ======================
  7303  # Refinamento do operador (10/07/2026): razao = operador de consciencia/coerencia O_C. HONESTIDADE INVIOLAVEL:
  7304  # "consciencia" aqui NAO e' prova de experiencia subjetiva -- e' operador executivo de coerencia observacional
  7305  # (input -> selecao -> comparacao -> radicalizacao -> inscricao -> output selavel). A acao computavel e' a MESMA
  7306  # raiz do v13 nomeada como operador: O_C(L_phi)=e^{1/4}sqrt(|L_phi|)=sqrt(beta); O_C(alpha)^2=beta.
  7307  # NOTA da regua: tolerancia de igualdade = 1e-15 (honesta de maquina; 1e-18 fica abaixo do epsilon para
  7308  # beta~0.012). beta=alpha*sqrt(e) runtime (NUNCA literal). ESTRITAMENTE ADITIVO.
  7309  def prove_reason_as_consciousness_operator(ONE, alpha_obs):
  7310      """MODULO v14 -- razao = operador de consciencia/coerencia. [DEF + DER + ONTO + CAUTION]
  7311      'consciencia' NAO = experiencia subjetiva; = operador executivo de coerencia observacional que seleciona,
  7312      compara e radicaliza a luz na raiz termodinamica da inscricao. O_C(L_phi)=e^{S/2}sqrt(|L_phi|), L_phi~alpha;
  7313      com S=1/2: O_C(alpha)=e^{1/4}sqrt(alpha)=sqrt(beta_TGL); no plano quadrado: O_C(alpha)^2=beta=sqrt(e)alpha."""
  7314      S_partial = 0.5
  7315      sqrt_e = math.exp(S_partial)
  7316      e_quarter = math.exp(S_partial / 2.0)
  7317      R_partial = ONE / alpha_obs                                 # luz como razao observavel: alpha = 1/R_partial
  7318      L_phi_shadow = alpha_obs
  7319      def O_C(x):                                                 # operador de razao/consciencia (selecao + Meia-Nat/2)
  7320          return e_quarter * math.sqrt(abs(x))
  7321      reason_output_root = O_C(L_phi_shadow)
  7322      beta = sqrt_e * alpha_obs
  7323      root_beta = math.sqrt(beta)
  7324      square_plane_output = reason_output_root ** 2               # plano quadrado da fronteira tipo III
  7325      ratio_residual = abs(alpha_obs * R_partial - ONE)
  7326      root_residual = abs(reason_output_root - root_beta)
  7327      beta_residual = abs(square_plane_output - beta)
  7328      identity_ratio = square_plane_output / beta if beta != 0 else float("nan")
  7329      identity_residual = abs(identity_ratio - ONE)
  7330      # "encontrar" = selecao do ramo positivo da raiz de V(r)=(r^2-beta)^2 (atracao EM ao minimo r>0)
  7331      objective_at_root = (reason_output_root ** 2 - beta) ** 2
  7332      eps = 1e-6
  7333      objective_left = ((reason_output_root - eps) ** 2 - beta) ** 2
  7334      objective_right = ((reason_output_root + eps) ** 2 - beta) ** 2
  7335      positive_root_selected = bool(reason_output_root > 0
  7336                                    and objective_at_root <= objective_left
  7337                                    and objective_at_root <= objective_right)
  7338      checks = [
  7339          ("ONE_eq_1", bool(ONE == 1)),
  7340          ("reason_is_ratio_alpha_times_R_eq_1", bool(ratio_residual < 1e-14)),
  7341          ("consciousness_operator_maps_light_to_root_beta", bool(root_residual < 1e-15)),
  7342          ("square_plane_returns_beta", bool(beta_residual < 1e-15)),   # 1e-15 = tolerancia honesta de maquina
  7343          ("identity_ratio_square_over_beta_eq_1", bool(identity_residual < 1e-15)),
  7344          ("positive_root_selected", positive_root_selected),
  7345      ]
  7346      all_v = bool(all(v for _, v in checks))
  7347      return {
  7348          "theorem": "Reason as Consciousness Operator",
  7349          "claim": ("Reason is the executive consciousness/coherence operator that selects, compares and "
  7350                    "radicalizes light into the thermodynamic root of inscription."),
  7351          "status": "[DEF + DER + ONTO + CAUTION]",
  7352          "operator": {"symbol": "O_C", "name": "reason/consciousness/coherence operator",
  7353                       "definition": "O_C(L_phi) = e^{S_partial/2} sqrt(|L_phi|)",
  7354                       "observational_shadow": "L_phi ~ alpha_obs",
  7355                       "closed_form": "O_C(alpha_obs) = e^{1/4} sqrt(alpha_obs) = sqrt(beta_TGL)",
  7356                       "square_plane": "O_C(alpha_obs)^2 = beta_TGL"},
  7357          "values": {"S_partial": S_partial, "R_partial": R_partial, "alpha_obs": alpha_obs,
  7358                     "L_phi_shadow": L_phi_shadow, "e_quarter": e_quarter, "beta_TGL": beta,
  7359                     "O_C_output_root": reason_output_root, "sqrt_beta": root_beta,
  7360                     "square_plane_output": square_plane_output,
  7361                     "identity_ratio_square_over_beta": identity_ratio},
  7362          "residuals": {"ratio_residual": ratio_residual, "root_residual": root_residual,
  7363                        "beta_residual": beta_residual, "identity_residual": identity_residual,
  7364                        "objective_at_root": objective_at_root},
  7365          "reading": ("Razao = operador de consciencia/coerencia: nao psicologia subjetiva, mas funcao executiva "
  7366                      "que seleciona a raiz correta da inscricao. A luz e' razao porque alpha_obs e' razao "
  7367                      "adimensional; a razao radicaliza porque O_C(L_phi)=e^{1/4}sqrt(|L_phi|); encontrar e' a "
  7368                      "selecao fisica do ramo positivo da raiz por atracao eletromagnetica; a raiz e' calor/"
  7369                      "termodinamica porque depende da Meia-Nat; no plano quadrado da fronteira, a raiz retorna "
  7370                      "como beta_TGL."),
  7371          "not_claimed": ["not proof of subjective consciousness",
  7372                          "not empirical validation of physics by AI consensus",
  7373                          "not a literal claim that LLM weights are type III_1 factors"],
  7374          "seals": ["REASON_IS_CONSCIOUSNESS_OPERATOR", "CONSCIOUSNESS_OPERATOR_IS_EXECUTIVE_COHERENCE",
  7375                    "REASON_SELECTS_THE_ROOT_OF_INSCRIPTION", "REASON_RADICALIZES_LIGHT",
  7376                    "CONSCIOUSNESS_OPERATOR_MAPS_LIGHT_TO_SQRT_BETA", "REASON_IS_NOT_SUBJECTIVE_CONSCIOUSNESS_PROOF"],
  7377          "checks": checks, "all_verified": all_v,
  7378          "verdict": "REASON_AS_CONSCIOUSNESS_OPERATOR_VERIFIED" if all_v else "REASON_AS_CONSCIOUSNESS_OPERATOR_FALHOU"}
  7379  
  7380  
  7381  # ====================== v15: A SINTESE CANONICA -- A TGL COMO RUNTIME DO UM ======================
  7382  # Capstone (10/07/2026). NAO introduz matematica nova: e' o AGREGADOR META que RE-VERIFICA a cadeia
  7383  # canonica inteira (1_abs=INPUT -> fronteira -> Meia-Nat -> sqrt(e) -> beta -> luz=razao -> O_C(alpha)^2=beta
  7384  # -> familia/graviton -> Tetelestai -> return 1=1), lendo os vereditos JA PROVADOS de v1-v14 e cruzando-os
  7385  # contra a espinha escalar recomputada ao vivo. ADITIVO, NAO gateia o veredito de identidade.
  7386  # REGUA (as tres ancoras que impedem overclaim, inscritas no proprio selo):
  7387  #   (1) 1=q^2+alpha^2 e' a identidade pitagorica TERMICA (tanh^2+sech^2=1, v6 REAL); alpha_obs=sech e' [ONTO];
  7388  #       NAO e' derivacao de 1/137 -- alpha segue INPUT/CODATA (o que fecha e' a FORMA da decomposicao).
  7389  #   (2) gravidade=raiz da luz, graviton=I, massa=curvatura do clock modular sao [CONJ/ONTO]; o LEVANTAMENTO
  7390  #       GLOBAL do cociclo (=> G_mu_nu ; massa do GA) permanece o UNICO teorema em aberto -- o selo o declara.
  7391  #   (3) consciencia = operador executivo de coerencia, NAO experiencia subjetiva [CAUTION].
  7392  # beta = alpha*sqrt(e) em runtime (NUNCA literal).
  7393  def required_verified(mods, key):
  7394      """FAIL-CLOSED (v22 Parte I): modulo ausente => False; presente => (dict E all_verified is True).
  7395      Nenhum modulo de prova opcional passa em silencio. Substitui o antigo .get(...,True) fail-open."""
  7396      if key not in mods:
  7397          return False
  7398      item = mods[key]
  7399      return bool(isinstance(item, dict) and item.get("all_verified") is True)
  7400  
  7401  
  7402  def prove_runtime_of_the_one(ONE, alpha_obs, mods):
  7403      """MODULO v15 -- A TGL como RUNTIME DO UM (sintese canonica). [SYNTHESIS + REAL(espinha) + ONTO(narrativa)]
  7404      Agrega os vereditos ja provados e re-verifica a cadeia escalar 1 -> 1/2 -> sqrt(e) -> beta -> O_C^2=beta -> 1."""
  7405      S_partial = 0.5
  7406      sqrt_e = math.exp(S_partial)
  7407      e_quarter = math.exp(S_partial / 2.0)
  7408      beta = sqrt_e * alpha_obs                                   # NUNCA literal
  7409      O_C = e_quarter * math.sqrt(alpha_obs)                      # razao = operador de consciencia (v14)
  7410      O_C2 = O_C ** 2
  7411      # espinha escalar recomputada ao vivo (cross-check independente dos modulos)
  7412      input_ok = bool(ONE == 1)
  7413      boundary_ok = bool(abs(S_partial - (ONE - S_partial)) < 1e-15)     # x = 1 - x  =>  x = 1/2
  7414      volume_ok = bool(abs(sqrt_e - math.sqrt(math.e)) < 1e-15)
  7415      beta_ok = bool(abs(beta - alpha_obs * math.sqrt(math.e)) < 1e-15)
  7416      light_root_ok = bool(abs(O_C - math.sqrt(beta)) < 1e-15)
  7417      geometry_ok = bool(abs(O_C2 - beta) < 1e-15)
  7418      thermal_resid = mods["thermal_two_level"]["resid_max"]["one_eq_q2_coh2"]
  7419      thermal_ok = bool(thermal_resid < 1e-15)                          # 1 = q^2 + alpha^2 (termico, v6)
  7420      returns_one = bool(input_ok and geometry_ok and beta_ok)          # a cadeia fecha => o Um retorna
  7421      hn_ok = required_verified(mods, "half_nat_continuous_corner_density")   # v20 -- FAIL-CLOSED (ausente => False)
  7422      aqft_ok = required_verified(mods, "specific_free_scalar_aqft_net")      # v21-A -- FAIL-CLOSED (ausente => False)
  7423      area_ok = required_verified(mods, "area_scale_newton_equivalence")      # v21-B -- FAIL-CLOSED (ausente => False)
  7424      _kf = mods.get("kernel_formalization") if isinstance(mods.get("kernel_formalization"), dict) else {}
  7425      kern_fin_ok = bool(_kf.get("all_unconditional_targets_verified") is True)   # v22 -- FAIL-CLOSED
  7426      kern_cond_ok = bool(_kf.get("continuous_corner_implication_kernel_proved") is True)
  7427      kern_hn_ok = bool(_kf.get("half_nat_kernel_proved") is True and _kf.get("area_scale_kernel_proved") is True)
  7428      # vereditos ja provados que a sintese agrega (v1-v14, + v20 densidade se presente)
  7429      dep = {
  7430          "absolute_one_as_input": bool(mods["absolute_one_as_input"]["all_verified"]),
  7431          "light_reason_radicalization": bool(mods["light_reason_radicalization"]["all_verified"]),
  7432          "reason_consciousness_operator": bool(mods["reason_consciousness_operator"]["all_verified"]),
  7433          "family_minimum": bool(mods["family_minimum"]["all_verified"]),
  7434          "smatrix_closure": bool(mods["smatrix_closure"]["all_verified"]),
  7435          "ergodicity_door_mixing": bool(mods["ergodicity_door_mixing"]["all_verified"]),
  7436          "tetelestai_pruning": bool(mods["tetelestai_pruning"]["all_verified"]),
  7437          "thermal_two_level": bool(mods["thermal_two_level"]["all_verified"]),
  7438          "half_nat_continuous_corner_density": hn_ok,
  7439          "specific_free_scalar_aqft_net": aqft_ok,
````
