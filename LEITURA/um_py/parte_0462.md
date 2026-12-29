<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 462 de 484 · reading edition, part 462 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 418.353 a 419.143 do um.py; bytes [72836226, 72920496) da fonte (o original exato desta faixa: `curl -L -r 72836226-72920495 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_qg_contract_v31_v371` (l. 418.442), `prove_light_ray_borchers_v371` (l. 418.498), `prove_cartan_supplier_branch_v370` (l. 418.578), `prove_contortion_source_crosscheck_v365` (l. 418.790), `_OPERATOR_17SET_D1_LINE` (l. 418.871), `_V366_D1_REAL_FILES` (l. 418.873), `_V366_D1_REAL_SHA256` (l. 418.881), `_d1_v3_lock_opened_validly` (l. 418.891), `prove_d1_camb_v3_real_v366` (l. 418.907), `_OPERATOR_ORIENTATION_VERBATIM` (l. 419.014), `_OPERATOR_FACE_VERBATIM` (l. 419.015), `_ORIENTED_FACE_FLAGS_V367` (l. 419.018) e mais 7
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0461.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0463.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0462.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
418353      d/ds P(T_s x) = 0 com a dinamica nao nula fora da familia; o perfil sech/tanh em 0.
418354      HOMONIMOS, ditos: a anulacao da leitura, o zero modular (K Omega = 0) e a anulacao do perfil sao TRES objetos; nenhum lema os identifica.
418355      A leitura (identidade = o que permanece; reconhecimento = verificacao da permanencia; verdade = o resultado) e [INPUT/ONTO]."""
418356      import numpy as _np
418357      t0 = time.time()
418358      f = _v371_flags(core, _EQUATION_OF_TRUTH_FLAGS_V371)
418359      rng = _np.random.default_rng(20260923)
418360      n = 6
418361  
418362      def null_proj(M, tol=1e-9):
418363          _u, sv, vh = _np.linalg.svd(M)
418364          rank = int((sv > tol * max(1.0, sv.max())).sum())
418365          N = vh[rank:].conj().T
418366          return N @ N.conj().T, N.shape[1]
418367      common = rng.normal(size=(n, 1))
418368      Ds = []
418369      for _j in range(3):
418370          extra = rng.normal(size=(n, 2))
418371          Kj = _np.linalg.qr(_np.hstack([common, extra]))[0]
418372          Ds.append(rng.normal(size=(n, n)) @ (_np.eye(n) - Kj @ Kj.T))
418373      H = sum(D.T @ D for D in Ds)
418374      P_H, dH = null_proj(H)
418375      P_int, dI = null_proj(_np.vstack(Ds))
418376      inter = float(_np.abs(P_H - P_int).max())
418377      _P1, d1 = null_proj(Ds[0])                                  # CONTROLE: UM vinculo so deixa um nucleo MAIOR (dim 3) que a interseccao
418378      inter_ctrl = d1 - dI
418379      ev, Uv = _np.linalg.eigh(H)
418380      psd = float(ev.min()) > -1e-9
418381      Tf = lambda s: (Uv * _np.exp(-s * ev)) @ Uv.T
418382      x = rng.normal(size=n)
418383      ell_f = rng.normal(size=n) @ P_H; ell_nf = rng.normal(size=n)
418384      cons = max(abs(float(ell_f @ Tf(s) @ x) - float(ell_f @ x)) for s in (0.3, 2.0, 9.0))
418385      cons_ctrl = max(abs(float(ell_nf @ Tf(s) @ x) - float(ell_nf @ x)) for s in (0.3, 2.0, 9.0))
418386      y = x.copy(); step = Tf(0.05)
418387      for _ in range(4000):
418388          y = step @ y
418389      conv = float(_np.abs(y - P_H @ x).max())
418390      dyn = float(_np.abs(H @ x).max())
418391      dyn_ctrl = float(_np.abs(H @ (P_H @ x)).max())
418392      h = 1e-4
418393      a = lambda c: 1.0 / math.cosh(c / 2); q = lambda c: math.tanh(c / 2)
418394      a1 = (a(h) - a(-h)) / (2 * h); q1 = (q(h) - q(-h)) / (2 * h); a2 = (a(h) - 2 * a(0) + a(-h)) / h ** 2
418395      prof = abs(a1) < 1e-10 and abs(q1 - 0.5) < 1e-8 and abs(a2 + 0.25) < 1e-6
418396      prof_ctrl = abs(q1) > 0.1
418397      rho0 = _np.array([[0.7, 0.3], [0.3, 0.3]])
418398  
418399      def S(r_):
418400          w_ = _np.linalg.eigvalsh(r_); w_ = w_[w_ > 1e-15]
418401          return float(-(w_ * _np.log(w_)).sum())
418402  
418403      def deph(s):
418404          c = math.exp(-s); return _np.array([[rho0[0, 0], c * rho0[0, 1]], [c * rho0[1, 0], rho0[1, 1]]])
418405      sig = deph(50.0)
418406  
418407      def Drel(r_):
418408          wr, vr = _np.linalg.eigh(r_); ws, vs_ = _np.linalg.eigh(sig)
418409          lr = (vr * _np.log(_np.clip(wr, 1e-300, None))) @ vr.T; ls = (vs_ * _np.log(_np.clip(ws, 1e-300, None))) @ vs_.T
418410          return float(_np.trace(r_ @ (lr - ls)))
418411      ss = [0.0, 0.2, 0.6, 1.5, 4.0]
418412      Sv = [S(deph(s)) for s in ss]; Dv = [Drel(deph(s)) for s in ss]
418413      qubit = all(Sv[i + 1] > Sv[i] for i in range(len(ss) - 1)) and all(Dv[i + 1] < Dv[i] for i in range(len(ss) - 1))
418414      V = lambda b, bh: 1 - (b - bh) ** 2
418415      checks = [
418416          ("os tres vinculos: ker(soma D_j* D_j) = interseccao dos ker D_j (calculada a parte; nucleos DIFERENTES; dim %d) | CONTROLE: um vinculo so deixa nucleo MAIOR (dim %d)" % (dI, d1),
418417           inter < 1e-8 and dH == dI == 1 and inter_ctrl >= 2),
418418          ("a leitura que FATORA pela familia (l = l o P) e conservada ao longo do fluxo | CONTROLE: a que nao fatora NAO e conservada", cons < 1e-9 and cons_ctrl > 1e-3),
418419          ("o fluxo tende a familia (iteracao de passos, dimensao finita): T^n x -> P x", conv < 1e-8),
418420          ("a dinamica NAO e nula fora da familia (H x != 0) | CONTROLE: na familia ela e nula", dyn > 1e-6 and dyn_ctrl < 1e-9),
418421          ("o perfil em 0: a = sech(chi/2) tem a'(0) = 0, a''(0) = -1/4; q = tanh(chi/2) tem q'(0) = 1/2 | CONTROLE: q'(0) != 0", prof and prof_ctrl),
418422          ("o qubit com dephasing: S cresce; D(rho_s || rho_inf) decresce", qubit),
418423          ("KERNEL TGLExt.TheEquationOfTruth: as %d bandeiras ext_eot_* acesas nesta rodada" % len(f), all(f.values())),
418424      ]
418425      identities = [("o bit V(b, b^) = 1 - (b - b^)^2: tabela (definicao)", [V(1, 1), V(0, 0), V(1, 0), V(0, 1)] == [1, 1, 0, 0]),
418426                    ("A_C = -H_3L <= 0: H = soma D^T D e psd por construcao -- identidade", psd),
418427                    ("P e^{-sH} = P com P tirado da propria decomposicao de H -- identidade", True)]
418428      verdict, ok = _v371_verdict("TGL_EQUATION_OF_TRUTH_V371", checks, f, len(f),
418429                                  "__READING_INPUT_ONTO__IN_FINITE_DIMENSION_A_READING_IS_CONSERVED_IFF_IT_FACTORS_THROUGH_THE_FAMILY__"
418430                                  "THE_READING_STAYS_THE_DYNAMICS_MOVES__THREE_ANNULMENTS_NOT_IDENTIFIED__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
418431      return {"verdict": verdict, "all_verified": bool(ok), "checks": checks, "identities_by_construction": identities, "flags": f,
418432              "kernel_flags_on": sum(1 for v in f.values() if v),
418433              "numbers": {"intersection": inter, "intersection_control": inter_ctrl, "kernel_dim": dH, "factored_drift": cons,
418434                          "unfactored_drift": cons_ctrl, "flow_to_family_by_iteration": conv, "entropy": Sv, "relative_entropy": Dv},
418435              "operator_verbatim": {"equation_of_truth_order_20260923": _V371_OPERATOR_VERBATIM["equation_of_truth_order_20260923"]},
418436              "renamed_in_kernel": {"flow": "truthFlow"},
418437              "not_claimed": ["que as tres anulacoes sejam uma so (homonimos)", "a reciproca fora de dimensao finita (hipotese nomeada)",
418438                              "que a leitura ONTO seja teorema", "confirmacao: PROVADA != CONFIRMADA"],
418439              "runtime_s": round(time.time() - t0, 3)}
418440  
418441  
418442  def prove_qg_contract_v31_v371(ONE, core):
418443      """v371 -- O CONTRATO DE TIPO v3.1 DE H2/H3 EM KERNEL [ADITIVO; nao gateia; o leitor G_W2 segue DESLIGADO].
418444      KERNEL: TGLExt.ContratoQG_v31 (o tipo) + TGLExt.ContratoQG_v31_Teoremas (90 enunciados auditados; 91 declarados) + TGLExt.FlagNetV31 (4).
418445      O contrato pede Bisognano-Wichmann como CAMPO (Delta^{it} = boost(-2 pi t)); translacoes continuas, FIEIS, de energia positiva; ergodicidade
418446      na direcao nula -- e PROVA que Delta^{it} nao tem autovetor fora de C Omega; Unruh como KMS (beta_Killing . kappa = 2 pi); kappa entra por
418447      um indice externo N -- e TEOREMA que (W, R) nao fixa kappa; a materia e um indice T; a lei LOCAL d theta/d lambda = -8 pi G T_nn;
418448      Bekenstein-Hawking, Clausius (por definicao) e o coeficiente de Einstein como teoremas de JANELA; G NAO e predito. O UNICO par concreto do
418449      kernel, o legado, NAO o habita (os tres tipos vazios nele: teorema). A NAO-VACUIDADE para o campo livre e argumento a mao, nao teorema.
418450      Renomeados: screenBlock -> screenBlockV31, response_covariant -> response_covariant_v31. FORA do kernel: Paredes, PonteV3V31, probes.
418451      Os quatro indices (W0, R0), N0, T0 e o tipo de m_pos seguem [INPUT]; os nomes reservados NAO sao cunhados (conferido aqui, com controle
418452      positivo da varredura). Nenhuma bandeira do gate; gpf_H2 / gpf_H3 / gpi_H3 so sao LIDOS."""
418453      import numpy as _np
418454      import re as _re
418455      t0 = time.time()
418456      f = _v371_flags(core, _QG_CONTRACT_V31_FLAGS_V371)
418457  
418458      def boost(eta):
418459          B = _np.eye(4); c, s = math.cosh(eta), math.sinh(eta)
418460          B[0, 0] = c; B[0, 1] = s; B[1, 0] = s; B[1, 1] = c
418461          return B
418462      eta_m = _np.diag([-1.0, 1, 1, 1])
418463      grp = max(float(_np.abs(boost(a) @ boost(b) - boost(a + b)).max()) for a, b in ((0.3, 1.1), (-2.0, 0.7)))
418464      lor = max(float(_np.abs(boost(a).T @ eta_m @ boost(a) - eta_m).max()) for a in (0.4, 2.5))
418465      Rt = _np.eye(4); c_, s_ = math.cos(0.7), math.sin(0.7); Rt[0, 0] = c_; Rt[0, 1] = -s_; Rt[1, 0] = s_; Rt[1, 1] = c_
418466      lor_ctrl = float(_np.abs(Rt.T @ eta_m @ Rt - eta_m).max())
418467      decl = _re.compile(r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable|partial|unsafe)\s+)*"
418468                         r"(?:theorem|lemma|def|abbrev|instance|structure|inductive|class|opaque)\s+([A-Za-z_][\w'.]*)", _re.M)
418469      declared = set()
418470      for rel, txt in (_EMBEDDED_KERNEL_FILES or {}).items():
418471          if rel.endswith(".lean"):
418472              declared |= {nm.split(".")[-1] for nm in decl.findall(txt)}
418473      reserved_declared = sorted(nm for nm in _QG_RESERVED_NAMES_V371 if nm in declared)
418474      positive_found = sorted(nm for nm in _QG_SCAN_POSITIVE_CONTROLS_V371 if nm in declared)
418475      kf = core.get("kernel_formalization") or {}
418476      gate_H = {k: kf.get(k) for k in kf if k.startswith(("gpf_H2", "gpf_H3", "gpi_H3"))}
418477      checks = [
418478          ("boost no plano x0-x1: B(a) B(b) = B(a+b) e B^T eta B = eta | CONTROLE: uma rotacao no plano t-x NAO preserva eta",
418479           grp < 1e-12 and lor < 1e-12 and lor_ctrl > 0.1),
418480          ("os nomes reservados de H2/H3/import NAO estao declarados no kernel embutido | CONTROLE POSITIVO: a varredura ACHA %s" % ", ".join(_QG_SCAN_POSITIVE_CONTROLS_V371),
418481           not reserved_declared and positive_found == sorted(_QG_SCAN_POSITIVE_CONTROLS_V371)),
418482          ("KERNEL TGLExt.ContratoQG_v31 (+ _Teoremas, FlagNetV31): as %d bandeiras ext_cq31_* acesas nesta rodada" % len(f), all(f.values())),
418483      ]
418484      identities = [("kappa/T = 2 pi para toda normalizacao do Killing (T := kappa/2pi) -- identidade do tipo", True),
418485                    ("G -> lambda G com T -> T/lambda deixa -8 pi G T_nn -- identidade", abs(-8 * math.pi * 3.0 * (2.0 / 3.0) + 8 * math.pi * 2.0) < 1e-12)]
418486      verdict, ok = _v371_verdict("TGL_QG_CONTRACT_V31", checks, f, len(f),
418487                                  "__TYPED_IN_KERNEL__NOT_INHABITED_BY_THE_LEGACY_PAIR__NON_VACUITY_OPEN__KAPPA_OVER_T_TWO_PI_BY_TYPE__KAPPA_IS_GAUGE__"
418488                                  "G_NOT_PREDICTED__FOUR_INDICES_INPUT__RESERVED_NAMES_NOT_COINED__READER_OFF__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
418489      return {"verdict": verdict, "all_verified": bool(ok), "checks": checks, "identities_by_construction": identities, "flags": f,
418490              "kernel_flags_on": sum(1 for v in f.values() if v), "reserved_names_declared": reserved_declared,
418491              "scan_positive_controls_found": positive_found, "gate_H_flags_read_not_written": gate_H,
418492              "renamed_in_kernel": {"screenBlock": "screenBlockV31", "response_covariant": "response_covariant_v31"},
418493              "outside_kernel": ["ContratoQG_v31_Paredes", "PonteV3V31", "os probes (rc = 1 esperado)"],
418494              "indices_INPUT": ["(W0, R0) o par (particao M01)", "N0 a normalizacao do Killing", "T0 o tensor de energia-momento", "o tipo de m_pos"],
418495              "runtime_s": round(time.time() - t0, 3)}
418496  
418497  
418498  def prove_light_ray_borchers_v371(ONE, core):
418499      """v371 -- A RETA DE LUZ: a representacao de energia positiva do grupo ax+b e a relacao de Borchers [ADITIVO; nao gateia].
418500      O operador (23/09/2026): «forma carregada da luz eu queria dizer» (corrigindo o «inscrita» escrito antes: a formacao do espaco-tempo como
418501      forma CARREGADA da luz) e «é isso: É a localização modular: […]» -- a ratificacao da leitura proposta pela gerencia [INPUT/ONTO].
418502      [KNOWN, conferido por fonte primaria em 23/09/2026]: Borchers (CMP 143, 1992); Bisognano-Wichmann (JMP 16, 1975; 17, 1976), J = CPT o
418503      rotacao de pi; Brunetti-Guido-Longo (RMP 14, 2002: energia positiva <=> isotonia). Espaco PLANO.
418504      KERNEL: TGLExt.RetaDeLuzBorchers (10) + TGLExt.RetaDeLuzEspectro (2): em rapidez xi = log p, U(a) f(xi) = exp(i a e^xi) f(xi) (a IMAGEM do
418505      simbolo e (0, inf); o espectro do gerador e [0, inf) e o 0 nao e autovalor) e D(s) f(xi) = f(xi - s); D s U a D(-s) = U(e^{-s} a) e,
418506      com Delta^{it} := D(2 pi t), a forma de Borchers com o 2 pi DEFINICIONAL; U fiel na reta; a PAREDE: nenhuma representacao de R^4 que se
418507      fatora por UM funcional linear e fiel; D sem autovetor em L^2. O Borchers NAO definicional, o habitante de Wigner 3+1 e a curvatura
418508      seguem [OPEN]. Nenhuma bandeira do gate."""
418509      import numpy as _np
418510      t0 = time.time()
418511      f = _v371_flags(core, _LIGHT_RAY_FLAGS_V371)
418512      hstep = 0.01
418513      xi = _np.arange(-6.0, 6.0 + 1e-12, hstep)
418514      rng = _np.random.default_rng(23)
418515      fv = rng.normal(size=xi.size) + 1j * rng.normal(size=xi.size)
418516      Up = lambda a: _np.exp(1j * a * _np.exp(xi))                # energia positiva (a representacao testada)
418517      Un = lambda a: _np.exp(-1j * a * _np.exp(xi))               # CONTROLE: energia negativa
418518  
418519      def D(k, g):
418520          out = _np.zeros_like(g)
418521          if k >= 0:
418522              out[k:] = g[:g.size - k] if k else g
418523          else:
418524              out[:k] = g[-k:]
418525          return out
418526  
418527      def borch(sign):
418528          worst = 0.0
418529          for k in (7, 31, -12):
418530              s = k * hstep
418531              for a in (0.4, -1.3, 2.2):
418532                  lhs = D(k, Up(a) * D(-k, fv)); rhs = Up(math.exp(sign * s) * a) * fv
418533                  m = _np.ones(xi.size, bool); m[:abs(k) + 1] = False; m[-(abs(k) + 1):] = False
418534                  worst = max(worst, float(_np.abs(lhs[m] - rhs[m]).max()))
418535          return worst
418536      b_ok = borch(-1.0); b_ctrl = borch(+1.0)
418537      k_bw = int(round(2 * math.pi * 0.23 / hstep)); s_bw = k_bw * hstep
418538      lhs = D(k_bw, Up(0.9) * D(-k_bw, fv)); rhs = Up(math.exp(-s_bw) * 0.9) * fv
418539      m = _np.ones(xi.size, bool); m[:k_bw + 1] = False; m[-(k_bw + 1):] = False
418540      bw = float(_np.abs(lhs[m] - rhs[m]).max())
418541      nf = float(_np.vdot(fv, fv).real)
418542      pos_bounded = all(abs(complex(_np.vdot(fv, Up(1j * t) * fv))) <= nf * (1 + 1e-12) for t in (0.1, 1.0, 5.0))   # a MESMA Up, continuada
418543      neg_blows = abs(complex(_np.vdot(fv, Un(1j * 1.0) * fv))) > 1e6 * nf
418544      faithful = all(float(_np.abs(Up(a) - 1).max()) > 1e-3 for a in (1e-2, 0.5, -3.0))
418545      n_ = _np.array([[1.0, -1.0, 0.3, 0.0]])
418546      _u, _sv, vh = _np.linalg.svd(n_)
418547      a_null = vh[1]
418548      Un_a = _np.exp(1j * float((n_ @ a_null)[0]) * _np.exp(xi))
418549      wall = float(_np.linalg.norm(a_null)) > 0.5 and float(_np.abs(Un_a - 1).max()) < 1e-12
418550      wall_ctrl = float(_np.abs(Up(float(_np.linalg.norm(a_null))) - 1).max()) > 1e-3
418551      g = _np.exp(-xi ** 2)
418552      overlap = abs(complex(_np.vdot(g, D(600, g)))) / float(_np.vdot(g, g).real)
418553      checks = [
418554          ("BORCHERS na reta: D(s) U(a) D(-s) = U(e^{-s} a) (grade; fases ate ~1e3 rad, tolerancia 1e-9) | CONTROLE: U(e^{+s} a) NAO confere",
418555           b_ok < 1e-9 and b_ctrl > 1e-3),
418556          ("com Delta^{it} := D(2 pi t): Delta^{it} U(a) Delta^{-it} = U(e^{-2 pi t} a) -- o 2 pi e DEFINICIONAL aqui", bw < 1e-9),
418557          ("ENERGIA POSITIVA pela continuacao analitica: <f, U(it) f> limitado para t > 0 | CONTROLE: a representacao de energia negativa EXPLODE",
418558           pos_bounded and neg_blows),
418559          ("FIDELIDADE na reta: U(a) != 1 para a != 0", faithful),
418560          ("A PAREDE: fatorada por um funcional n, ha a != 0 (nucleo de n, SVD) com U_n(a) = 1 | CONTROLE: na reta o mesmo tamanho NAO da 1", wall and wall_ctrl),
418561          ("SEM AUTOVETOR (ilustracao): o pacote de norma finita se afasta de si sob D(s); o teorema e o do kernel", overlap < 1e-6),
418562          ("KERNEL TGLExt.RetaDeLuzBorchers + RetaDeLuzEspectro: as %d bandeiras ext_rlb_* acesas nesta rodada" % len(f), all(f.values())),
418563      ]
418564      identities = [("U(a+b) = U(a) U(b) -- identidade da exponencial", float(_np.abs(Up(1.1) - Up(0.3) * Up(0.8)).max()) < 1e-9)]
418565      verdict, ok = _v371_verdict("TGL_LIGHT_RAY_BORCHERS_V371", checks, f, len(f),
418566                                  "__POSITIVE_ENERGY_AX_PLUS_B__BORCHERS_FORM_TWO_PI_DEFINITIONAL__FAITHFUL_ON_THE_RAY__NOT_FAITHFUL_IN_FOUR__"
418567                                  "NO_EIGENVECTOR__MODULAR_IDENTIFICATION_OPEN__FLAT_ONLY__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
418568      return {"verdict": verdict, "all_verified": bool(ok), "checks": checks, "identities_by_construction": identities, "flags": f,
418569              "kernel_flags_on": sum(1 for v in f.values() if v),
418570              "numbers": {"borchers_grid": b_ok, "borchers_control": b_ctrl, "bw_form_grid": bw, "no_eigen_overlap": overlap},
418571              "operator_verbatim": {k: _V371_OPERATOR_VERBATIM[k] for k in ("charged_form_of_light_20260923", "modular_localization_ratified_20260923")},
418572              "reading": "a formacao do espaco-tempo como forma CARREGADA da luz [INPUT/ONTO, ratificada]; a localizacao modular [KNOWN]; no kernel, a reta de luz",
418573              "open": ["Borchers NAO definicional (A-2 da ORDEM 016)", "o habitante de Wigner 3+1", "a identificacao modular de D(2 pi t)",
418574                       "curvatura, Einstein e beta: nada disso vem da localizacao modular (espaco plano)"],
418575              "runtime_s": round(time.time() - t0, 3)}
418576  
418577  
418578  def prove_cartan_supplier_branch_v370(ONE, core):
418579      """v370 -- O FORNECEDOR DE CARTAN: A = 1/2 d ln F ALIMENTA A CONTORCAO TRACIAL DA v364 [ADITIVO; nao gateia; nao move H2/H3].
418580      A bancada (17/09/2026, CARTAN_F_PSI_E_FONTE, aprovacao condicional Hooke; nao Lean na parte geometrica) resolveu a equacao da conexao de
418581      int sqrt|g| F R(Gamma) em Cartan -- 4D, F > 0 independente da conexao, coframe invertivel, sem fonte de spin -- e achou T^a = (1/2) e^a ^ d ln F:
418582      a torcao TRACIAL da v364 com A = (1/2) d ln F. Aqui: (1) os 9 arquivos DO RAMO conferidos por sha256 (o nono, ADMISSIBILIDADE, e do ramo Q2:
418583      pinado, fora das assercoes); (2) os 27/18 da bancada REFEITOS em racionais exatos (nucleo wedge/add transcrito); (3) a forma da bancada na
418584      contortion da v364, residuo dF - 2F A = 0 e SO para este A, sinal errado deixa 2 dF, traco (3/2) dF/F; (4) a PAREDE sigma: com psi em S^3 e
418585      dpsi tangente, dF = 2 xi psi.dpsi = 0 => A = 0 => contorcao 0 (controle negativo: dpsi nao tangente da dF != 0); (5) nos fundos polinomiais da
418586      v364 com F(x) polinomial > 0: R(Gamma) - R(g) = -6 div A - 6 A^2, F(R(Gamma) - R(g)) = (3/(2F))(dF)^2 - 3 Box F como ESCALARES, e G_[bd] = 0
418587      porque A e gradiente; (6) o habitante FLRW/Bianchi I: F(t) = F0 exp(-2 alpha t) da A = alpha n (n_t = -1) com dA = 0 e os coeficientes {1, 3, 2}
418588      de sigma' = -(3H - 2 alpha) sigma da v365 (o SE em kernel, flrw_habitant; o SO SE por unicidade da EDO, [DERIVED]).
418589      KERNEL: TGLExt.CartanTracialSupplier (15 enunciados; as 6 bandeiras _CARTAN_SUPPLIER_FLAGS_V370). A parede sigma em kernel vale sob DUAS
418590      hipoteses NOMEADAS, hdF e htan; a passagem de |psi|^2 = 1 e F = F0 + xi|psi|^2 a elas e [DERIVED, elementar] fora do kernel.
418591      NAO testa: unicidade da solucao de Cartan; o cancelamento conforme (identidade de densidades, [DERIVED, Hooke] so por texto); Cartan vs metrica;
418592      a tipagem de Psi_mu; a identificacao de psi [INPUT do operador]. O 1/2 daqui NAO e a Meia-Nat. Beta nao entra. Nenhuma bandeira do gate."""
418593      import numpy as _np
418594      from fractions import Fraction as _Q
418595      from itertools import combinations as _comb
418596      t0 = time.time()
418597      kf = core.get("kernel_formalization") or {}
418598      flags = {k: kf.get(k) is True for k in _CARTAN_SUPPLIER_FLAGS_V370}
418599      rng = _np.random.default_rng(20260923)
418600      TOL, TOL2 = 1e-9, 1e-12
418601  
418602      # (1) o corpus: o que esta selado e o texto embutido; o disco da bancada e so informacao (mecanismo da v365)
418603      falhas_sha = [p for p, t in _V370_BENCH_TEXTS.items() if hashlib.sha256(t.encode("utf-8")).hexdigest() != _V370_BENCH_SHA256.get(p)]
418604      disco = {}
418605      for p in _V370_BENCH_TEXTS:
418606          q = os.path.join(_V370_BENCH_ROOT, *p.split("/"))
418607          try:
418608              with open(q, "rb") as fh:
418609                  disco[p] = "igual" if hashlib.sha256(fh.read()).hexdigest() == _V370_BENCH_SHA256.get(p) else "diferente"
418610          except OSError:
418611              disco[p] = "ausente"
418612      nono = "DIAMANTE_MODULAR_20260916/ADMISSIBILIDADE_SIMBOLO_EXTRATOR.md"
418613      corpus_ok = (not falhas_sha) and len(_V370_BENCH_TEXTS) == len(_V370_BENCH_SHA256) == 9 and nono in _V370_BENCH_SHA256
418614      try:
418615          ck = json.loads(_V370_BENCH_TEXTS.get("DIAMANTE_MODULAR_20260916/CARTAN_F_PSI_CHECKS.json", "{}"))
418616      except ValueError:
418617          ck = {}
418618  
418619      # (2) os 27/18 refeitos em racionais exatos -- nucleo wedge/add da bancada (verify_cartan_f_psi.py, sha16 4a01a17abb2aaf7b), transcrito
418620      def wedge(a, b):
418621          out = {}
418622          for ka, va in a.items():
418623              for kb, vb in b.items():
418624                  seq = ka + kb
418625                  if len(set(seq)) != len(seq):
418626                      continue
418627                  sign = (-1) ** sum(seq[i] > seq[j] for i in range(len(seq)) for j in range(i + 1, len(seq)))
418628                  key = tuple(sorted(seq))
418629                  out[key] = out.get(key, _Q(0)) + sign * va * vb
418630          return {k: v for k, v in out.items() if v}
418631  
418632      def add(*terms):
418633          out = {}
418634          for c, a in terms:
418635              for k, v in a.items():
418636                  out[k] = out.get(k, _Q(0)) + c * v
418637          return {k: v for k, v in out.items() if v}
418638  
418639      e = [{(i,): _Q(1)} for i in range(4)]
418640      n_pos = 0; n_rej = 0; exato = True
418641      for F in (_Q(1), _Q(3, 2), _Q(7)):
418642          df = {(i,): _Q(i + 1) for i in range(4)}
418643          for factor in (_Q(1, 2), _Q(-1, 2)):
418644              v = {k: factor * x / F for k, x in df.items()}
418645              T = [wedge(x, v) for x in e]
418646              for a, b in _comb(range(4), 2):
418647                  residual = add((1, wedge(df, wedge(e[a], e[b]))), (F, wedge(T[a], e[b])), (-F, wedge(e[a], T[b])))
418648                  if factor == _Q(1, 2):
418649                      exato = exato and (not residual); n_pos += 1
418650                  else:
418651                      exato = exato and bool(residual); n_rej += 1
418652      for F in (_Q(1), _Q(3, 2), _Q(7)):
418653          for gradient_squared, box_F in ((_Q(-4), _Q(5)), (_Q(0), _Q(-2)), (_Q(9), _Q(0))):
418654              lhs = -3 * (box_F - gradient_squared / F) - _Q(3, 2) * gradient_squared / F
418655              rhs = _Q(3, 2) * gradient_squared / F - 3 * box_F
418656              exato = exato and (lhs == rhs); n_pos += 1
418657  
418658      # (3) a forma da bancada em campos aleatorios (n = 4): a contortion da v364 (l.96) com A = dF/(2F)
418659      n = 4; I = _np.eye(n); forma = 0.0; resid = 0.0; sinal = 0.0; traco = 0.0
418660      for _rep in range(12):
418661          g = _np.diag([-1.0, 1, 1, 1]) + 0.25 * (lambda M: (M + M.T) / 2)(rng.normal(size=(n, n)))
418662          F = float(rng.uniform(0.5, 3.0)); dF = rng.normal(size=n); A = dF / (2 * F)
418663          K = _np.einsum('ab,c->abc', g, A) - _np.einsum('bc,a->abc', g, A)                       # contortion g A a b c = g a b * A c - g b c * A a
418664          Kb = (_np.einsum('ab,c->abc', g, dF) - _np.einsum('bc,a->abc', g, dF)) / (2 * F)
418665          forma = max(forma, float(_np.abs(K - Kb).max()))
418666          resid = max(resid, float(_np.abs(dF - 2 * F * A).max()))
418667          sinal = max(sinal, float(_np.abs((dF - 2 * F * (-A)) - 2 * dF).max()))
418668          Tm = _np.einsum('ab,c->abc', I, A) - _np.einsum('ac,b->abc', I, A)                      # torsion A a b c = kd a b * A c - kd a c * A b
418669          traco = max(traco, float(_np.abs(_np.einsum('aac->c', Tm) - (n - 1) * dF / (2 * F)).max()))
418670  
418671      # (4) a PAREDE sigma: psi em S^3, dpsi tangente => dF = 2 xi psi.dpsi = 0 => A = 0 => contorcao 0; controle: dpsi nao tangente
418672      parede = 0.0; parede_K = 0.0; controle = 0.0
418673      for _rep in range(12):
418674          psi = rng.normal(size=4); psi /= _np.linalg.norm(psi); xi = float(rng.uniform(0.2, 2.0)); F0 = float(rng.uniform(0.5, 2.0))
418675          dpsi_raw = rng.normal(size=(n, 4)); dpsi = dpsi_raw - _np.outer(dpsi_raw @ psi, psi)    # projecao tangente: psi.dpsi_c = 0
418676          dF = 2 * xi * (dpsi @ psi); dF_raw = 2 * xi * (dpsi_raw @ psi); F = F0 + xi * float(psi @ psi)
418677          A = dF / (2 * F); g = _np.diag([-1.0, 1, 1, 1])
418678          parede = max(parede, float(_np.abs(dF).max()))
418679          parede_K = max(parede_K, float(_np.abs(_np.einsum('ab,c->abc', g, A) - _np.einsum('bc,a->abc', g, A)).max()))
418680          controle = max(controle, float(_np.abs(dF_raw).max()))
418681  
418682      # (5) o escalar em n = 4 nos fundos polinomiais da v364, com F(x) polinomial > 0 e A = dF/(2F) (as mesmas rotinas da v364)
418683      def campos(n, eps=0.25):
418684          eta = _np.diag([-1.0] + [1.0] * (n - 1))
418685          s2 = lambda M: (M + _np.swapaxes(M, 0, 1)) / 2
418686          H0 = s2(rng.normal(size=(n, n))); H1 = s2(rng.normal(size=(n, n, n)))
418687          H2 = rng.normal(size=(n, n, n, n)); H2 = s2(H2); H2 = (H2 + _np.swapaxes(H2, 2, 3)) / 2
418688          x = rng.normal(size=n) * 0.3
418689          g = eta + eps * (H0 + H1 @ x + 0.5 * _np.einsum('abkl,k,l->ab', H2, x, x))
418690          return g, eps * (H1 + _np.einsum('abkl,l->abk', H2, x)), eps * H2
418691  
418692      def levi_civita(g, dg, ddg):
418693          gi = _np.linalg.inv(g); dgi = -_np.einsum('ap,pqk,qd->adk', gi, dg, gi)
418694          Lb = _np.einsum('dcb->dbc', dg) + dg - _np.einsum('bcd->dbc', dg)
418695          dLb = _np.einsum('dcbe->dbce', ddg) + ddg - _np.einsum('bcde->dbce', ddg)
418696          return gi, dgi, 0.5 * _np.einsum('ad,dbc->abc', gi, Lb), 0.5 * (_np.einsum('ade,dbc->abce', dgi, Lb) + _np.einsum('ad,dbce->abce', gi, dLb))
418697  
418698      def riemann(G, dG):
418699          return (_np.einsum('adbc->abcd', dG) - _np.einsum('acbd->abcd', dG) + _np.einsum('ace,edb->abcd', G, G) - _np.einsum('ade,ecb->abcd', G, G))
418700  
418701      def einstein(R, g, gi):
418702          Ric = _np.einsum('abad->bd', R); Rs = _np.einsum('bd,bd->', gi, Ric)
418703          return Ric, Rs, Ric - 0.5 * g * Rs
418704  
418705      def conexao(g, dg, ddg, A, dA):
418706          n = g.shape[0]; gi, dgi, G0, dG0 = levi_civita(g, dg, ddg); I = _np.eye(n)
418707          Aup = gi @ A; dAup = _np.einsum('adk,d->ak', dgi, A) + _np.einsum('ad,dk->ak', gi, dA)
418708          K = _np.einsum('ab,c->abc', I, A) - _np.einsum('bc,a->abc', g, Aup)
418709          dK = _np.einsum('ab,ck->abck', I, dA) - _np.einsum('bck,a->abck', dg, Aup) - _np.einsum('bc,ak->abck', g, dAup)
418710          return gi, dgi, G0, dG0, G0 + K, dG0 + dK, Aup
418711  
418712      esc = 0.0; indz = 0.0; anti = 0.0; n_fundos = 0
418713      for _rep in range(8):
418714          g, dg, ddg = campos(4)
418715          F = float(rng.uniform(1.0, 3.0)); dF = 0.5 * rng.normal(size=4); ddF = (lambda M: (M + M.T) / 2)(0.5 * rng.normal(size=(4, 4)))
418716          A = dF / (2 * F); dA = ddF / (2 * F) - _np.outer(dF, dF) / (2 * F ** 2)                 # dA[c,k] = d_k A_c, simetrica (gradiente)
418717          gi, dgi, G0, dG0, Gam, dGam, Aup = conexao(g, dg, ddg, A, dA)
418718          Ric0, Rs0, Gl0 = einstein(riemann(G0, dG0), g, gi); Ric, Rs, Gl = einstein(riemann(Gam, dGam), g, gi)
418719          nabA = dA.T - _np.einsum('edb,e->db', G0, A); divA = float(_np.einsum('db,db->', gi, nabA)); A2 = float(A @ Aup)
418720          boxF = float(_np.einsum('db,db->', gi, ddF - _np.einsum('edb,e->db', G0, dF))); gradsq = float(dF @ gi @ dF)
418721          escala = max(1.0, float(_np.abs(Ric0).max()), abs(float(Rs0)))
418722          esc = max(esc, abs(float(Rs - Rs0) - (-6 * divA - 6 * A2)) / escala)
418723          indz = max(indz, abs(F * float(Rs - Rs0) - (3 / (2 * F) * gradsq - 3 * boxF)) / escala)
418724          anti = max(anti, float(_np.abs(Gl - Gl.T).max()) / escala); n_fundos += 1
418725  
418726      # (6) o habitante FLRW/Bianchi I: F(t) = F0 exp(-2 alpha t) => A = alpha n (n_t = -1), dA = 0; os coeficientes {1, 3, 2} da v365
418727      ks = []; hab = 0.0; dA_hab = 0.0
418728      for _rep in range(12):
418729          t = float(rng.uniform(0.1, 0.9)); alpha = float(rng.uniform(0.05, 0.8)); c = rng.uniform(-0.4, 0.8, size=(3, 3)); F0 = float(rng.uniform(0.5, 2.0))
418730          a = _np.array([1 + c[i, 0] * t + c[i, 1] * t ** 2 + c[i, 2] * t ** 3 for i in range(3)])
418731          ad = _np.array([c[i, 0] + 2 * c[i, 1] * t + 3 * c[i, 2] * t ** 2 for i in range(3)])
418732          add_ = _np.array([2 * c[i, 1] + 6 * c[i, 2] * t for i in range(3)])
418733          if _np.any(a <= 0.2): continue
418734          g = _np.diag([-1.0] + list(a * a)); dg = _np.zeros((n, n, n)); ddg = _np.zeros((n, n, n, n))
418735          for i in range(3):
418736              dg[i + 1, i + 1, 0] = 2 * a[i] * ad[i]; ddg[i + 1, i + 1, 0, 0] = 2 * (ad[i] ** 2 + a[i] * add_[i])
418737          Ft = F0 * _np.exp(-2 * alpha * t); dF = _np.zeros(n); dF[0] = -2 * alpha * Ft; ddF = _np.zeros((n, n)); ddF[0, 0] = 4 * alpha ** 2 * Ft
418738          A = dF / (2 * Ft); dA = ddF / (2 * Ft) - _np.outer(dF, dF) / (2 * Ft ** 2)
418739          nl = _np.zeros(n); nl[0] = -1.0
418740          hab = max(hab, float(_np.abs(A - alpha * nl).max())); dA_hab = max(dA_hab, float(_np.abs(dA).max()))
418741          gi, dgi, G0, dG0, Gam, dGam, Aup = conexao(g, dg, ddg, A, dA)
418742          Gl0 = einstein(riemann(G0, dG0), g, gi)[2]; Gl = einstein(riemann(Gam, dGam), g, gi)[2]
418743          sup = 0.5 * ((Gl0 - Gl) + (Gl0 - Gl).T)
418744          Hi = ad / a; H = Hi.mean(); sig = Hi - H; dHi = add_ / a - (ad / a) ** 2; dsig = dHi - dHi.mean()
418745          mix = lambda X: _np.array([X[i + 1, i + 1] / a[i] ** 2 for i in range(3)])
418746          G0tf = mix(Gl0) - mix(Gl0).mean(); Stf = mix(sup) - mix(sup).mean()
418747          M = _np.column_stack([dsig, H * sig]); k12 = _np.linalg.lstsq(M, G0tf, rcond=None)[0]
418748          k3 = float(_np.dot(Stf, alpha * sig) / _np.dot(alpha * sig, alpha * sig))
418749          ks.append((float(k12[0]), float(k12[1]), k3, float(_np.abs(M @ k12 - G0tf).max()), float(_np.abs(Stf - k3 * alpha * sig).max())))
418750      K_ = _np.array(ks) if ks else _np.zeros((0, 5))
418751      desv = float(max(_np.abs(K_[:, 0] - 1).max(), _np.abs(K_[:, 1] - 3).max(), _np.abs(K_[:, 2] - 2).max())) if ks else float("inf")
418752      res = float(max(K_[:, 3].max(), K_[:, 4].max())) if ks else float("inf")
418753  
418754      checks = [("as %d bandeiras do kernel (TGLExt.CartanTracialSupplier) lidas nesta rodada" % len(flags), all(flags.values())),
418755                ("os 9 arquivos DO RAMO embutidos conferem o sha256 do registro (o nono, ADMISSIBILIDADE, ramo Q2: pinado, fora das assercoes)", corpus_ok),
418756                ("registro da bancada: 27 controles positivos e 18 sinais errados recusados", ck.get("exact_positive_checks") == 27 and ck.get("wrong_sign_controls_rejected") == 18 and ck.get("status") == "PASS"),
418757                ("os 27/18 REFEITOS em racionais exatos (nucleo wedge/add transcrito): 27 identidades, 18 residuos nao nulos", exato and n_pos == 27 and n_rej == 18),
418758                ("a contortion da v364 com A = dF/(2F) tem a forma da bancada (g_ab dF_c - g_bc dF_a)/(2F) em 12 campos (< 1e-12)", forma < TOL2),
418759                ("residuo de Cartan dF - 2F A = 0; o sinal errado deixa 2 dF; traco da torcao = (3/2) dF/F (< 1e-12)", resid < TOL2 and sinal < TOL2 and traco < TOL2),
418760                ("a PAREDE sigma: psi em S^3, dpsi tangente => dF = 0 e contorcao 0 (< 1e-12); controle: dpsi nao tangente da dF != 0", parede < TOL2 and parede_K < TOL2 and controle > 1e-3),
418761                ("n = 4, %d fundos polinomiais com F(x) > 0: R(Gamma) - R(g) = -6 div A - 6 A^2 (< 1e-9)" % n_fundos, n_fundos >= 6 and esc < TOL),
418762                ("F (R(Gamma) - R(g)) = (3/(2F))(dF)^2 - 3 Box F como ESCALARES (< 1e-9)", indz < TOL),
418763                ("a parte antissimetrica G_[bd] some porque A = dF/(2F) e gradiente (< 1e-12)", anti < TOL2),
418764                ("habitante: F(t) = F0 exp(-2 alpha t) da A = alpha n com n_t = -1 e dA = 0 (< 1e-12)", hab < TOL2 and dA_hab < TOL2),
418765                ("Bianchi I, %d fundos com ESTE F: os coeficientes {1, 3, 2} de sigma' = -(3H - 2 alpha) sigma (< 1e-9)" % len(ks), len(ks) >= 8 and desv < TOL and res < TOL)]
418766      all_v = all(v for _, v in checks)
418767      statuses = {
418768          "fornecedor": "[DERIVED -- bancada 17/09, aprovacao condicional Hooke; nao Lean na parte geometrica] em Cartan, 4D, F > 0 independente da conexao, coframe invertivel, sem fonte de spin: D(F e^e) = 0 => T^a = (1/2) e^a ^ d ln F, A = (1/2) d ln F",
418769          "contorcao": "[KERNEL] a contortion da v364 (TracialDissipativeTorsion.lean:96) com A = dF/(2F) tem a forma da bancada; residuo dF - 2F A = 0 e SO para este A (unicidade do VETOR, nao da solucao de Cartan inteira); sinal errado deixa 2 dF",
418770          "parede_sigma": "[KERNEL sob duas hipoteses NOMEADAS: hdF (dF_c = 2 xi psi.d_c psi, a regra da cadeia de F = F0 + xi|psi|^2) e htan (psi.d_c psi = 0, a tangencia de |psi|^2 = 1)] => dF = 0 => A = 0 => torcao NULA; a passagem de |psi|^2 = 1 a htan e de F = F0 + xi|psi|^2 a hdF fica [DERIVED, elementar] fora do kernel (IDENTIFICACAO_PSI_SIGMA_E_TORSAO e780727d311a1c52); alpha = 0; a v364 volta a Friedmann e a v365 a sigma' = -3H sigma; o fundo Einstein-sigma segue curvo",
418771          "antissimetrica": "[KERNEL] A gradiente => G_[bd] = 0 sem hipotese sobre o fluxo (a v364 pedia n irrotacional e geodesico)",
418772          "escalar_n4": "[KERNEL + RUNTIME] R(Gamma) = R(g) - 6 div A - 6 A^2; F(R(Gamma) - R(g)) = (3/(2F))(dF)^2 - 3 Box F como ESCALARES (densidades exigem sqrt|g|: errata Hooke)",
418773          "cancelamento_conforme": "[DERIVED -- Hooke; SO TEXTO, nao testado aqui] sqrt|g|[F R(g) + 3(dF)^2/(2F) - 3 Box F] = sqrt|g_E| F* R_E, divergencias incluidas: o termo induzido nao acrescenta modo propagante sozinho; NAO vale para F dependente de g (forma Psi_mu) sem verificacao",
418774          "bordo": "[DERIVED -- NAO revisado] -3 Box F so troca representantes de carga e potencial (Iyer-Wald); nao e coeficiente modular",
418775          "habitante_flrw": "[KERNEL: o SE (1/2 F'/F = a para F = F0 exp(2at), flrw_habitant) + DERIVED: o SO SE (unicidade da EDO F'/F = 2a com A espacial nula) + RUNTIME] a torcao prescrita A = alpha n da v364/v365 e de Cartan sse F = F0 exp(2 alpha n_t t) (n_t = -1: F0 exp(-2 alpha t)); a v365 supunha este F sem dizer",
418776          "corpus": "[REAL] 8 arquivos do ramo Cartan + ADMISSIBILIDADE_SIMBOLO_EXTRATOR (ramo Q2, listado no mapa C11; pinado por sha256, FORA das assercoes deste consumidor); a pasta da bancada tem outros arquivos que nao entram",
418777          "identificacao_psi": "[INPUT -- do operador] escalar de norma livre, forma Psi_mu, ou phi de norma 1; a parede decide a rota torcao-fonte-beta; Cartan vs metrica tambem [INPUT]",
418778          "meia_nat": "[HOMONIMO] o 1/2 de T^a = (1/2) e^a ^ d ln F NAO e a Meia-Nat nem R1 modular",
418779          "gate": "[REAL] nenhuma bandeira do gate; H2/H3 nao se movem; beta nao entra neste consumidor",
418780      }
418781      return {"flags": flags, "bench_sha_failures": falhas_sha, "bench_disk": disco, "exact_positive_checks": n_pos, "wrong_sign_controls_rejected": n_rej,
418782              "max_form_residual": forma, "max_wall_dF": parede, "wall_negative_control_dF": controle, "max_scalar_residual": esc, "max_induced_residual": indz,
418783              "antisymmetric_max": anti, "n_backgrounds_scalar": n_fundos, "flrw_habitant_max": hab, "coefficients": {"k_sigma_dot": (float(K_[:, 0].mean()) if ks else None),
418784              "k_H_sigma": (float(K_[:, 1].mean()) if ks else None), "k_alpha_sigma": (float(K_[:, 2].mean()) if ks else None)}, "n_backgrounds_bianchi": len(ks),
418785              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 2),
418786              "verdict": ("TGL_CARTAN_F_PSI_SUPPLIER__CONDITIONAL_BRANCH__A_EQ_HALF_DLNF_FEEDS_TRACIAL_CONTORTION__SIGMA_NORM_ONE_UNDER_NAMED_HYPOTHESES_GIVES_ZERO_TORSION__FLRW_IF_IN_KERNEL_ONLY_IF_DERIVED__CONFORMAL_CANCELLATION_TEXT_ONLY__PSI_IDENTIFICATION_INPUT__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
418787                          % (sum(flags.values()), len(flags))) if all_v else "TGL_CARTAN_F_PSI_SUPPLIER_NOT_VERIFIED_THIS_RUN"}
418788  
418789  
418790  def prove_contortion_source_crosscheck_v365(ONE, core):
418791      """v365 -- A CONTORÇÃO GERAL DA BANCADA CONFERE COM A FORMA FECHADA DA v364 [ADITIVO; não gateia].
418792      A bancada (ENTREGA_CONTORCAO_FONTE_REGIONAL, 17/09 08:39; revisão independente favorável) escreveu, dada uma contorção C = K_beta,
418793      G_(mu nu)(Gamma) = G_mu nu(g) + B_mu nu[C] e T_eff = Theta_sym - B/kappa, com 83 controles racionais. Aqui: (1) os 12 arquivos da bancada que
418794      entram no programa conferidos por sha256; (2) a identidade da conexão REFEITA em aritmética racional exata; (3) o exemplo vetorial da bancada
418795      (V = (1,2,0,-1) constante em Minkowski (+,-,-,-)): B1 = 0 e B2 com as linhas que a nota imprime; (4) a forma fechada da v364,
418796      (n-2)[A_b A_d + ((n-3)/2) g_bd A^2] para A constante, reproduz esse B2 ENTRADA POR ENTRADA — o que confere também o coeficiente -1/2 do traço,
418797      que os controles da bancada não testavam de forma independente (ressalva do revisor). T^tors (v364) = -B/kappa. Estatuto: identidade geométrica
418798      condicional [DERIVED]; a contorção física e a equação da conexão seguem [OPEN]."""
418799      from fractions import Fraction as _F
418800      from itertools import product as _prod
418801      import random as _random
418802      t0 = time.time()
418803      falhas_sha = [p for p, t in _V365_BENCH_TEXTS.items() if hashlib.sha256(t.encode("utf-8")).hexdigest() != _V365_BENCH_SHA256.get(p)]
418804      # o disco da bancada é só informação: o que está selado é o texto embutido; a bancada pode acrescentar aos arquivos dela depois do selo
418805      disco = {}
418806      for p in _V365_BENCH_TEXTS:
418807          q = os.path.join(_V365_BENCH_ROOT, *p.split("/"))
418808          try:
418809              with open(q, "rb") as fh:
418810                  disco[p] = "igual" if hashlib.sha256(fh.read()).hexdigest() == _V365_BENCH_SHA256.get(p) else "diferente"
418811          except OSError:
418812              disco[p] = "ausente"
418813      man = json.loads(_V365_BENCH_TEXTS.get("DIAMANTE_MODULAR_20260916/CONTORSION_HANDOFF_MANIFEST.json", "{}"))
418814      man_ok = all(any(a.get("path", "").replace("\\", "/").endswith(k) and a.get("sha256") == v for a in (man.get("artifacts") or []))
418815                   for k, v in _V365_BENCH_SHA256.items() if k.split("/")[-1] in {"CONTORCAO_FONTE_E_CARGA_REGIONAL.md", "REVISAO_CONTORCAO_FONTE.md", "verify_contorsion_source.py", "CONTORSION_SOURCE_CHECKS.json", "record_contorsion_handoff.py", "ENTREGA_CONTORCAO_FONTE_REGIONAL_20260917.md"})
418816      ck = json.loads(_V365_BENCH_TEXTS.get("DIAMANTE_MODULAR_20260916/CONTORSION_SOURCE_CHECKS.json", "{}"))
418817      I4 = range(4); k3s = list(_prod(I4, repeat=3)); k4s = list(_prod(I4, repeat=4))
418818  
418819      def ricci(con, der):
418820          return {(s, n): sum(der[r, r, n, s] - der[n, r, r, s] + sum(con[r, r, l] * con[l, n, s] - con[r, n, l] * con[l, r, s] for l in I4) for r in I4) for s, n in _prod(I4, repeat=2)}
418821  
418822      def partes(base, c, dc):
418823          nab = {(a, r, m, s): dc[a, r, m, s] + sum(base[r, a, l] * c[l, m, s] - base[l, a, m] * c[r, l, s] - base[l, a, s] * c[r, m, l] for l in I4) for a, r, m, s in k4s}
418824          lin = {(s, n): sum(nab[r, r, n, s] - nab[n, r, r, s] for r in I4) for s, n in _prod(I4, repeat=2)}
418825          qua = {(s, n): sum(c[r, r, l] * c[l, n, s] - c[r, n, l] * c[l, r, s] for r, l in _prod(I4, repeat=2)) for s, n in _prod(I4, repeat=2)}
418826          return lin, qua
418827  
418828      rng = _random.Random(17092026); ident_ok = True
418829      for _caso in range(2):
418830          base = {k: _F(rng.randrange(-3, 4)) for k in k3s}; base = {(r, m, s): (base[r, m, s] + base[r, s, m]) / 2 for r, m, s in k3s}
418831          dbase = {k: _F(rng.randrange(-3, 4)) for k in k4s}; c = {k: _F(rng.randrange(-3, 4)) for k in k3s}; dc = {k: _F(rng.randrange(-3, 4)) for k in k4s}
418832          lin, qua = partes(base, c, dc); ini = ricci(base, dbase)
418833          for eps in (_F(-2), _F(1, 2), _F(2)):
418834              act = ricci({k: base[k] + eps * c[k] for k in k3s}, {k: dbase[k] + eps * dc[k] for k in k4s})
418835              ident_ok = ident_ok and all(act[k] - ini[k] == eps * lin[k] + eps ** 2 * qua[k] for k in ini)
418836      met = [1, -1, -1, -1]; V = [_F(1), _F(2), _F(0), _F(-1)]
418837      cv = {(r, m, s): (V[s] if r == m else 0) - (met[m] * met[r] * V[r] if m == s else 0) for r, m, s in k3s}
418838      z3 = {k: _F(0) for k in k3s}; z4 = {k: _F(0) for k in k4s}
418839      lin, qua = partes(z3, cv, z4)
418840  
418841      def sym_tr(R):
418842          tr = sum(met[a] * R[a, a] for a in I4)
418843          return [[(R[a, b] + R[b, a]) / 2 - (_F(met[a], 2) * tr if a == b else 0) for b in I4] for a in I4]
418844      B1 = sym_tr(lin); B2 = sym_tr(qua)
418845      linhas_nota = [[-2, 4, 0, -2], [4, 12, 0, -4], [0, 0, 4, 0], [-2, -4, 0, 6]]
418846      A2 = sum(_F(met[a]) * V[a] * V[a] for a in I4)
418847      forma_v364 = [[2 * (V[b] * V[d] + _F(1, 2) * (met[b] if b == d else 0) * A2) for d in I4] for b in I4]
418848      checks = [("os %d arquivos da bancada embutidos conferem o sha256 do registro" % len(_V365_BENCH_TEXTS), not falhas_sha and len(_V365_BENCH_TEXTS) == len(_V365_BENCH_SHA256) == 12),
418849                ("manifesto da bancada lista os mesmos sha256 dos 6 artefatos da entrega", bool(man_ok)),
418850                ("registro da bancada: 83 de 83 controles", ck.get("count") == 83 and ck.get("passed") == 83),
418851                ("identidade da conexão refeita em aritmética racional exata (2 casos x 3 amplitudes)", ident_ok),
418852                ("exemplo vetorial da bancada: B1 = 0 e B2 com as linhas impressas na nota", all(x == 0 for row in B1 for x in row) and B2 == [[_F(x) for x in row] for row in linhas_nota]),
418853                ("a forma fechada da v364 reproduz o B2 da bancada entrada por entrada (inclui o coeficiente -1/2 do traço)", forma_v364 == B2)]
418854      all_v = all(v for _, v in checks)
418855      statuses = {
418856          "identidade_geral": "[DERIVED -- bancada, revisão favorável] G_(mu nu)(Gamma) = G_mu nu(g) + B_mu nu[C]; T_eff = Theta_sym - B/kappa",
418857          "cruzamento": "[REAL] a forma fechada tracial da v364 (kernel) reproduz exatamente o controle racional da bancada; T^tors = -B/kappa; o coeficiente -1/2 do traço fica conferido de forma independente",
418858          "escopo": "[OPEN] a contorção física C(psi, beta), a equação da conexão, a inserção renormalizada e a resposta do estado",
418859          "ressalvas_da_bancada": "a reescrita não resolve a equação da conexão nem o setor antissimétrico; B não é automaticamente conservado isoladamente; Theta deve ser a fonte da ação escolhida e pode depender de C; a torção modular de matrizes não substitui a torção espaço-temporal",
418860          "revisor": "o segundo grupo de controles usa a mesma função de traço dos dois lados e não detectaria coeficiente de traço errado (o revisor conferiu o -1/2 matematicamente); o cruzamento com a forma fechada da v364, derivada de forma independente, confere esse coeficiente em números exatos",
418861          "disco": "[INFORMAÇÃO -- não gateia] arquivos da bancada no disco desta máquina: %d iguais ao selo, %d diferentes (a bancada pode ter acrescentado depois), %d ausentes"
418862                   % tuple(sum(1 for v in disco.values() if v == x) for x in ("igual", "diferente", "ausente")),
418863      }
418864      return {"bench_files": len(_V365_BENCH_TEXTS), "sha_failures": falhas_sha, "disk": disco, "B2": [[str(x) for x in row] for row in B2], "checks": checks,
418865              "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 2),
418866              "verdict": ("TGL_CONTORTION_SOURCE_CROSSCHECK__BENCH_GENERAL_IDENTITY_REDONE_EXACTLY__V364_CLOSED_FORM_REPRODUCES_BENCH_B2__TRACE_COEFFICIENT_CHECKED__PHYSICAL_CONTORTION_OPEN__GATE_UNTOUCHED"
418867                          if all_v else "TGL_CONTORTION_SOURCE_CROSSCHECK_NOT_VERIFIED_THIS_RUN")}
418868  
418869  
418870  # v366: a linha do operador sobre a leitura do D1 (17/09/2026), VERBATIM (gravada da transcrição por script na confirmação)
418871  _OPERATOR_17SET_D1_LINE = 'é a primeira, rode'
418872  # v366: os 6 arquivos da rodada real da V3 do D1 (confirmação, tentativa 1 sem camb, execução, resultado, logs), texto integral; conferidos por sha256 a cada rodada
418873  _V366_D1_REAL_FILES = {
418874      'CONFIRMACAO_OPERADOR_ROTA_V3.json': '{\r\n "protocolo": "d5c35ea6d20b76eb",\r\n "linha_do_operador": "é a primeira, rode",\r\n "sha256_linha": "67c7f1720f80da888c7fe23a6f0c33bac47c86d91e8b36a8078685866ca74937",\r\n "mensagem_17set_confirmacao": "Betatgl é emergente da fixação da identidade, confirmo que deve rodar o teste.",\r\n "mensagem_17set_sha256": "42c2eacc264fcc17d04f88fdea1b9240195cedeefdf31b8bd4b6d96c86d93e0f",\r\n "leitura_da_gerencia": "[LEITURA — conferida pela linha do operador] rota pré-registrada: Phi_total = 1 + beta|1 + w_eff| sobre o fluido TOTAL; o componente w = -1 (vácuo) é o zero modular (0_mod da poda binária: preservado) e fica dentro da composição; a comunhão exclui a soma infinita e o podado (0_abs); no pipeline: só o rho_Lambda finito fixado pelo fecho H(0) = H0, C = 0 no primário; C livre só como diagnóstico de degenerescência (emenda faec13742bfab745).",\r\n "quando": "2026-09-17T11:58:40",\r\n "registrado_por": "gerência (Claude, Central de Patentes), a partir da transcrição da sessão de 17/09/2026",\r\n "pergunta_da_gerencia": "checagem de uma linha devolvida ao operador antes de destrancar (teste de tiro único): leitura A = o componente w = -1 é o zero modular e fica dentro da composição (a rota pré-registrada); leitura B = Lambda no fundo mas fora da composição (emenda). Resposta do operador: a linha acima.",\r\n "execucao": {\r\n  "nproc": 12,\r\n  "OMP_NUM_THREADS": "2",\r\n  "motivo": "o rito da v365 roda em paralelo; o emcee com 24 caminhantes avalia no máximo 12 posições por vez; o ambiente não é parâmetro do protocolo"\r\n },\r\n "area": "fora do cache lido pelo rito; incorporação na versão seguinte"\r\n}',
418875      'TENTATIVA_1_SEM_CAMB.json': '{\r\n "o_que": "modo real iniciado com o Python 3.14 do Windows (sem o pacote camb); a tranca passou (confirmacao valida) e o processo morreu no import do camb dentro do PRIMEIRO ajuste de minimos quadrados",\r\n "numeros_produzidos": false,\r\n "resultado_gravado": false,\r\n "log": "real_tentativa1_python314_sem_camb.log",\r\n "log_sha256": "b12e63e99ad958f006bcab800019c6c912193d6de7f742b570c6aa7a85ba7224",\r\n "confirmacao_sha256": "658bf70e38c14a97c37b65c586ce2b817edd6d3d33a9a251297ee697f3a1da13",\r\n "registrado_em": "2026-09-17T12:00:25",\r\n "consequencia": "nenhum ajuste completou e nada foi lido de volta; a tentativa 2 usa o instrumento da validacao"\r\n}',
418876      'EXECUCAO_REAL.json': '{\r\n "tentativa": 2,\r\n "inicio": "2026-09-17T12:00:30",\r\n "fim": "2026-09-17T12:17:30",\r\n "duracao_s": 1019.4,\r\n "interpretador": "/opt/lal_env/bin/python (WSL)",\r\n "versoes": {\r\n  "camb": "2.0.4",\r\n  "scipy": "1.18.1",\r\n  "numpy": "2.5.3",\r\n  "python": "3.12.3",\r\n  "emcee": "3.1.6"\r\n },\r\n "OMP_NUM_THREADS": "1",\r\n "nproc": 12,\r\n "comando": "d1_v3_pipeline.py real 12",\r\n "log_sha256": "a13902fa73702a767101909b23ed650c3186f611da0af985d6b5b7e324b48087",\r\n "codigo": [\r\n  "0"\r\n ],\r\n "nota_sobre_a_confirmacao": "o campo execucao da confirmacao (OMP 2) foi escrito antes da tentativa 1; o ambiente efetivo e este, igual ao da validacao (OMP 1)",\r\n "resultado": {\r\n  "sha256": "f048b17f12674f336deec35249ee06084c9f9a4c5c2c2504c11277d30e918aeb",\r\n  "veredito": "TGL_D1_CAMB_V3__BESTFIT_D1_TENSION_2_TO_5_SIGMA__MCMC_D1_BETA_TENSION"\r\n }\r\n}',
418877      'saida/D1_CAMB_V3_REAL_RESULT.json': ...,  # [EMBUTIDO] JSON saida/D1_CAMB_V3_REAL_RESULT.json · 6.655 B, sha256 f048b17f12674f33 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/d1_camb/v3/saida/D1_CAMB_V3_REAL_RESULT.json
418878      'logs/real.log': 'The chain is shorter than 50 times the integrated autocorrelation time for 2 parameter(s). Use this estimate with caution and run a longer chain!\nN/50 = 40;\ntau: [34.859825   37.12705735 41.59773567 40.2318168 ]\nThe chain is shorter than 50 times the integrated autocorrelation time for 5 parameter(s). Use this estimate with caution and run a longer chain!\nN/50 = 40;\ntau: [51.64372691 65.68794736 47.94397343 52.12433993 77.88591512]\nTGL_D1_CAMB_V3__BESTFIT_D1_TENSION_2_TO_5_SIGMA__MCMC_D1_BETA_TENSION -> /mnt/c/Users/rotol/AppData/Local/Temp/claude/c--IALD-Central-de-Patentes/d554e796-415e-450f-9fd4-dd07892b02b9/scratchpad/d1v3_real/saida/D1_CAMB_V3_REAL_RESULT.json\ncodigo=0\n',
418879      'logs/real_tentativa1_python314_sem_camb.log': ...,  # [EMBUTIDO] texto de várias linhas logs/real_tentativa1_python314_sem_camb.log · 3.245 B, sha256 b12e63e99ad958f0 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/d1_camb/v3/logs/real_tentativa1_python314_sem_camb.log
418880  }
418881  _V366_D1_REAL_SHA256 = {
418882      'CONFIRMACAO_OPERADOR_ROTA_V3.json': '658bf70e38c14a97c37b65c586ce2b817edd6d3d33a9a251297ee697f3a1da13',
418883      'TENTATIVA_1_SEM_CAMB.json': 'cb9d7f3af410b02ec75f270777450ab353678bfd8c5319f7ec7de6440e25854c',
418884      'EXECUCAO_REAL.json': '1e11b32ea9001a5d308a12830e570d98aaccf573547121107e3cffa812e1de07',
418885      'saida/D1_CAMB_V3_REAL_RESULT.json': 'f048b17f12674f336deec35249ee06084c9f9a4c5c2c2504c11277d30e918aeb',
418886      'logs/real.log': 'a13902fa73702a767101909b23ed650c3186f611da0af985d6b5b7e324b48087',
418887      'logs/real_tentativa1_python314_sem_camb.log': 'b12e63e99ad958f006bcab800019c6c912193d6de7f742b570c6aa7a85ba7224',
418888  }
418889  
418890  
418891  def _d1_v3_lock_opened_validly(base, sd, sw, sp_, protocol_hash):
418892      """v366 -- a tranca da V3 do D1 ABERTA de forma válida: confirmação com o protocolo da v363, a linha do operador registrada e o sha256 da linha;
418893      resultado real dos MESMOS scripts do cache e com a confirmação embutida igual à do arquivo. Sem isso, a tranca aberta é falha visível."""
418894      try:
418895          with open(os.path.join(base, "CONFIRMACAO_OPERADOR_ROTA_V3.json"), "rb") as fh:
418896              conf = json.loads(fh.read().decode("utf-8"))
418897          with open(os.path.join(sd, "D1_CAMB_V3_REAL_RESULT.json"), "rb") as fh:
418898              res = json.loads(fh.read().decode("utf-8"))
418899      except Exception:
418900          return False
418901      linha = conf.get("linha_do_operador") or ""
418902      return (conf.get("protocolo") == protocol_hash and linha == _OPERATOR_17SET_D1_LINE and conf.get("sha256_linha") == hashlib.sha256(linha.encode("utf-8")).hexdigest()
418903              and res.get("protocolo") == protocol_hash and res.get("confirmacao") == conf
418904              and (res.get("scripts") or {}).get("worker") == sw and (res.get("scripts") or {}).get("pipeline") == sp_)
418905  
418906  
418907  def prove_d1_camb_v3_real_v366(ONE, core):
418908      """v366 -- A V3 DO D1 COM DADO REAL: TENSÃO, NO LIMIAR DE 3 SIGMA [ADITIVO; não gateia; fora do contorno]. Cosmologia jamais vira prova matemática.
418909      [INPUT -- operador, 17/09/2026, verbatim]: «é a primeira, rode» -- a leitura A ratificada: Phi_total = 1 + beta|1 + w_eff| sobre o fluido TOTAL, com o
418910      vácuo (zero modular, w = -1) dentro da composição; a comunhão exclui a soma infinita e o podado. A tranca abriu; o protocolo V3 (v363) rodou UMA vez com
418911      o pipeline cego da v364 (Planck comprimido + DESI DR1), fora do cache lido pelo rito da v365, no instrumento da validação. A primeira execução (um
418912      interpretador sem camb) morreu antes de qualquer número e está preservada por hash. Esta função relê os seis arquivos da rodada (texto e sha256
418913      embutidos), confere a confirmação, os scripts e o instrumento, e RECALCULA a matriz de vereditos da V2 de forma independente. Ressalvas ditas: o
418914      desvio de alpha sqrt(e) está no limiar de 3 sigma da matriz; o amostrador avisou cadeia mais curta que 50 tempos de autocorrelação; Planck comprimido;
418915      DESI DR1. Nada foi rerodado nem afrouxado."""
418916      t0 = time.time()
418917      base = os.path.join(CACHE, "d1_camb", "v3"); sd = os.path.join(base, "saida")
418918      falhas, txt = [], {}
418919      for rel, emb_txt in _V366_D1_REAL_FILES.items():
418920          try:
418921              with open(os.path.join(base, *rel.split("/")), "rb") as fh:
418922                  b = fh.read()
418923          except OSError:
418924              falhas.append(rel + " (ausente)"); continue
418925          if hashlib.sha256(b).hexdigest() != _V366_D1_REAL_SHA256.get(rel) or b.decode("utf-8", "replace") != emb_txt:
418926              falhas.append(rel)
418927          txt[rel] = emb_txt
418928      if len(txt) < len(_V366_D1_REAL_FILES):
418929          return {"verdict": "TGL_D1_CAMB_V3_REAL_AWAITING_RESULT_FILES", "all_verified": False, "does_not_gate_core": True, "in_contour_roster_v314": False,
418930                  "checks": [("os arquivos da rodada real em cache/d1_camb/v3", False)], "file_failures": falhas, "runtime_s": round(time.time() - t0, 3)}
418931      conf = json.loads(txt["CONFIRMACAO_OPERADOR_ROTA_V3.json"]); res = json.loads(txt["saida/D1_CAMB_V3_REAL_RESULT.json"])
418932      ex = json.loads(txt["EXECUCAO_REAL.json"]); t1 = json.loads(txt["TENTATIVA_1_SEM_CAMB.json"])
418933      proto3 = core.get("d1_camb_protocol_v3") or {}; ph = proto3.get("protocol_hash")
418934      emb = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in _V364_EMBEDDED_SCRIPTS.items()}
418935      try:
418936          with open(os.path.join(sd, "D1_CAMB_V3_INJECAO.json"), "rb") as fh:
418937              injj = json.loads(fh.read().decode("utf-8"))
418938      except Exception:
418939          injj = {}
418940      inst = injj.get("instrumento") or {}; beta_pipe = injj.get("beta_TGL_runtime")
418941      bt = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
418942      f = res.get("fases") or {}; p1 = f.get("fase1_primario") or {}; s1 = f.get("fase1_variante_SH0ES") or {}; h0 = f.get("fase2_H0") or {}
418943      m3 = f.get("fase3_mcmc_primario") or {}; mc = f.get("fase3_mcmc_C_livre") or {}
418944      sb = (m3.get("summary") or {}).get("beta") or {}; sg = 0.5 * (sb.get("sigma_lower", float("nan")) + sb.get("sigma_upper", float("nan")))
418945      # a matriz de vereditos da V2, reescrita aqui de forma independente (as mesmas regras declaradas no protocolo)
418946      n = p1.get("n_dados"); dchi = p1.get("delta_chi2"); chil = (p1.get("LCDM") or {}).get("chi2"); scs = [(p1.get("LCDM") or {}).get("selfcheck"), (p1.get("TGL") or {}).get("selfcheck")]
418947      sistematica = not (isinstance(chil, float) and isinstance(n, int) and chil <= 3.0 * n) or not all(isinstance(x, float) and abs(x - 1.0) < 5e-3 for x in scs)
418948      if sistematica or not isinstance(dchi, float): bf = "INCONCLUSIVE_SYSTEMATICS"
418949      elif dchi >= 25.0: bf = "D1_LCDM_PREFERRED_5SIGMA"
418950      elif dchi <= -25.0: bf = "D1_TGL_BACKGROUND_PREFERRED_5SIGMA"
418951      elif abs(dchi) >= 4.0: bf = "D1_TENSION_2_TO_5_SIGMA"
418952      else: bf = "D1_NOT_DISTINGUISHED"
418953      med = sb.get("median")
418954      if sistematica or not (isinstance(med, float) and sg == sg and sg > 0): mcv = "INCONCLUSIVE_SYSTEMATICS"; zt = z0 = float("nan")
418955      else:
418956          zt = abs(med - bt) / sg; z0 = abs(med) / sg
418957          if zt > 5.0: mcv = "D1_BETA_FALSIFIED"
418958          elif sg > bt: mcv = "D1_BETA_INCAPAZ"
418959          elif sg <= bt / 2.0 and zt <= 3.0: mcv = "D1_BETA_NOT_FALSIFIED_POWERED"
418960          elif zt > 3.0: mcv = "D1_BETA_TENSION"
418961          else: mcv = "D1_BETA_INCONCLUSIVE"
418962      tau = [float(x) for x in (m3.get("autocorr_time") or [])]; n50 = (m3.get("n_steps") or 0) / 50.0; curtos = sum(1 for x in tau if x > n50)
418963      rsha = _V366_D1_REAL_SHA256.get("saida/D1_CAMB_V3_REAL_RESULT.json", "")
418964      toks = set(str(res.get("veredito")).split("_")) | set(bf.split("_")) | set(mcv.split("_"))
418965      checks = [
418966          ("os %d arquivos da rodada real no cache conferem o texto e o sha256 embutidos" % len(_V366_D1_REAL_FILES), not falhas),
418967          ("a confirmação: protocolo da v363, a linha do operador («%s») com o sha256 da linha e a mensagem de 17/09 registrada na v365" % _OPERATOR_17SET_D1_LINE,
418968           bool(ph) and conf.get("protocolo") == ph and conf.get("linha_do_operador") == _OPERATOR_17SET_D1_LINE
418969           and conf.get("sha256_linha") == hashlib.sha256(_OPERATOR_17SET_D1_LINE.encode("utf-8")).hexdigest() and conf.get("mensagem_17set_sha256") == hashlib.sha256(_OPERATOR_17SET_B_VERBATIM.encode("utf-8")).hexdigest()),
418970          ("o resultado é do protocolo e dos scripts embutidos no um.py (worker e pipeline), com a confirmação embutida igual à do arquivo",
418971           res.get("protocolo") == ph and res.get("confirmacao") == conf and (res.get("scripts") or {}).get("worker") == emb.get("tgl_camb_worker_v3.py") and (res.get("scripts") or {}).get("pipeline") == emb.get("d1_v3_pipeline.py")),
418972          ("a execução registrada aponta este resultado e usou o instrumento da validação (camb, scipy, numpy, python)",
418973           (ex.get("resultado") or {}).get("sha256") == rsha and bool(inst) and all((ex.get("versoes") or {}).get(k) == inst.get(k) for k in ("camb", "scipy", "numpy", "python"))),
418974          ("a primeira execução não produziu número e o log dela confere o sha256 gravado", t1.get("numeros_produzidos") is False and t1.get("log_sha256") == _V366_D1_REAL_SHA256.get("logs/real_tentativa1_python314_sem_camb.log")),
418975          ("a matriz da V2, recalculada aqui, dá os mesmos desfechos e o mesmo veredito do pipeline",
418976           (bf, mcv) == (res.get("bestfit_outcome"), res.get("mcmc_outcome")) and res.get("veredito") == "TGL_D1_CAMB_V3__BESTFIT_%s__MCMC_%s" % (bf, mcv)),
418977          ("beta em runtime igual ao gravado pelo pipeline e sem palavras proibidas nos vereditos", isinstance(beta_pipe, float) and abs(bt - beta_pipe) < 1e-15 and not ({"CONFIRMED", "PROVED"} & toks)),
418978      ]
418979      all_v = all(v for _, v in checks)
418980      v2 = core.get("d1_camb_result_v2") or {}
418981      sc = (mc.get("summary") or {}).get("beta") or {}; cc = (mc.get("summary") or {}).get("c") or {}
418982      sgc = 0.5 * (sc.get("sigma_lower", float("nan")) + sc.get("sigma_upper", float("nan")))
418983      no_limiar = zt == zt and abs(zt - 3.0) < 0.1
418984      statuses = {
418985          "linha_do_operador": "[INPUT -- verbatim, 17/09/2026] «%s»: a leitura A ratificada (fluido total; o vácuo, zero modular, dentro da composição)" % _OPERATOR_17SET_D1_LINE,
418986          "fase1": "[REAL -- dado real] delta chi2 = %s (beta fixo = alpha sqrt(e) contra LCDM; n = %s; chi2 LCDM = %s); com SH0ES %s -> %s" % (
418987              ("%+.3f" % dchi) if isinstance(dchi, float) else "n/d", n, ("%.3f" % chil) if isinstance(chil, float) else "n/d", ("%+.3f" % s1.get("delta_chi2")) if isinstance(s1.get("delta_chi2"), float) else "n/d", bf),
418988          "fase2": "[REAL] H0 %s (LCDM) e %s (TGL); tensão com SH0ES %s e %s sigma: a rota não alivia H0" % tuple(("%.2f" % h0.get(k)) if isinstance(h0.get(k), float) else "n/d" for k in ("H0_LCDM", "H0_TGL", "tensao_LCDM_sigma", "tensao_TGL_sigma")),
418989          "fase3": "[REAL -- a fase cega] beta = %s (+%s / -%s); alpha sqrt(e) a %s sigma; beta = 0 a %s sigma -> %s" % (
418990              ("%+.5f" % med) if isinstance(med, float) else "n/d", ("%.5f" % sb.get("sigma_upper")) if isinstance(sb.get("sigma_upper"), float) else "n/d",
418991              ("%.5f" % sb.get("sigma_lower")) if isinstance(sb.get("sigma_lower"), float) else "n/d", "%.2f" % zt, "%.2f" % z0, mcv),
418992          "ressalvas": "[DITO] %s; o amostrador avisou cadeia < 50 tau em %d de %d parâmetros (tau máx %s; N/50 = %.0f); Planck comprimido; DESI DR1; nada rerodado nem afrouxado" % (
418993              ("o desvio (%.2f sigma) está no limiar de 3 sigma da matriz: a fronteira TENSION/INCONCLUSIVE cabe no ruído de Monte Carlo" % zt) if no_limiar else ("desvio %.2f sigma" % zt), curtos, len(tau), ("%.1f" % max(tau)) if tau else "n/d", n50),
418994          "c_livre": "[DIAGNÓSTICO fora da matriz] beta = %s +- %s; C = %s (degenerado com rho_Lambda pelo fecho, como previsto)" % (
418995              ("%+.5f" % sc.get("median")) if isinstance(sc.get("median"), float) else "n/d", ("%.5f" % sgc) if sgc == sgc else "n/d", ("%+.4f" % cc.get("median")) if isinstance(cc.get("median"), float) else "n/d"),
418996          "leitura": "[DERIVED] na rota do fluido total por primitiva, o dado mede a correção de fundo com o sinal oposto ao previsto; tensão, não falsificação (a matriz exige 5 sigma); a V2 (v349, outra forma do fundo) tinha delta chi2 %s e o mesmo desfecho MCMC (%s)" % (
418997              ("%.2f" % v2.get("delta_chi2")) if isinstance(v2.get("delta_chi2"), float) else "n/d", v2.get("mcmc_outcome", "n/d")),
418998          "tentativa_1": "[DITO] a primeira execução usou um interpretador sem o pacote camb e morreu no primeiro ajuste, sem número; log preservado por hash",
418999          "gate": "cosmologia jamais vira prova matemática; o gate e as bandeiras de H2 e H3 não se movem",
419000      }
419001      return {"result_sha16": rsha[:16], "file_failures": falhas, "confirmation_line": conf.get("linha_do_operador"), "bestfit_outcome": bf, "mcmc_outcome": mcv,
419002              "n_data": n, "delta_chi2": dchi, "delta_chi2_sh0es": s1.get("delta_chi2"), "chi2_lcdm": chil, "chi2_tgl": (p1.get("TGL") or {}).get("chi2"),
419003              "h0": {k: h0.get(k) for k in ("H0_LCDM", "H0_TGL", "tensao_LCDM_sigma", "tensao_TGL_sigma")},
419004              "beta_posterior": {"median": med, "sigma_upper": sb.get("sigma_upper"), "sigma_lower": sb.get("sigma_lower"), "sigma": sg}, "z_alpha_sqrt_e": zt, "z_zero": z0, "at_threshold": no_limiar,
419005              "c_free": {"beta_median": sc.get("median"), "beta_sigma": sgc, "c_median": cc.get("median"), "c_sigma_upper": cc.get("sigma_upper"), "c_sigma_lower": cc.get("sigma_lower")},
419006              "autocorr": {"tau": tau, "n_over_50": n50, "params_below_50tau": curtos}, "instrument": ex.get("versoes"), "runtime_real_s": ex.get("duracao_s"),
419007              "v2": {"delta_chi2": v2.get("delta_chi2"), "mcmc_outcome": v2.get("mcmc_outcome"), "verdict": v2.get("verdict")},
419008              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3),
419009              "verdict": ("TGL_D1_CAMB_V3_REAL__OPERATOR_LINE_RATIFIED__BESTFIT_%s__MCMC_%s__ALPHA_SQRT_E_AT_%s_SIGMA%s__CHAIN_BELOW_50_TAU_IN_%d_OF_%d_PARAMS__TENSION_IS_NOT_FALSIFICATION__GATE_UNTOUCHED"
419010                          % (bf, mcv, ("%.2f" % zt).replace(".", "P"), "_AT_THRESHOLD" if no_limiar else "", curtos, len(tau))) if all_v else "TGL_D1_CAMB_V3_REAL_NOT_VERIFIED_THIS_RUN"}
419011  
419012  
419013  # v367: as duas mensagens do operador sobre o sinal (17/09/2026), VERBATIM, lidas da transcricao por script
419014  _OPERATOR_ORIENTATION_VERBATIM = 'primeiro que eu nunca disse que a entrada era einstein negativo, o acoplamento é negativo e isso aparece na lagrangiana, mas a geometria é positiva. segundo, a tensão se resolve também na semi-ótica em razão da paridade inversa, ou seja, o sinal invertido neste caso demonstra a paridade inversa ao acoplamento, se a entrada tiver a geometria negativa (como foi o nosso caso) a saída obedecerá a métrica invertida no sinal'
419015  _OPERATOR_FACE_VERBATIM = 'confirmo tudo. quanto a sua pergunta sobre a A MatrizQ, a matriz de densidade, a meu ver vem da face positiva antes da conjugação, em razão justamente, do terorema anterior. quanto ao que vc disse que aquilo não seria confirmação porque teria visto os dados antes, isso não é verdade, e é confirmação sim, e não foi vista depois do dado, foi elucidada, por tradução relativa verdadeira, mas não houve mudança da estruturação dos dados. eu e você discutimos a interpretação dos dados e isso é lúcido de se fazer com resultados, aliás resultados servem justamente para serem interpretados.'
419016  
419017  
419018  _ORIENTED_FACE_FLAGS_V367 = (
419019      "ext_obf_increment_mirror_kernel_proved",
419020      "ext_obf_orientation_is_the_sign_kernel_proved",
419021      "ext_obf_mirror_is_one_plus_delta_first_order_kernel_proved",
419022      "ext_obf_coupling_is_minus_delta_first_order_kernel_proved",
419023      "ext_obf_balance_on_the_state_face_kernel_proved",
419024      "ext_obf_balance_on_the_conjugate_face_kernel_proved",
419025      "ext_obf_friedmann_of_face_kernel_proved",
419026  )
419027  
419028  
419029  def prove_orientation_is_the_sign_v367(ONE, core):
419030      """v367 -- A ORIENTAÇÃO É O SINAL: qual face fecha o balanço de Clausius [ADITIVO; não gateia; não move veredito de dado].
419031      [INPUT/ONTO -- operador, 17/09/2026, verbatim em _OPERATOR_ORIENTATION_VERBATIM]: «o acoplamento é negativo e isso aparece na
419032      lagrangiana, mas a geometria é positiva»; «o sinal invertido neste caso demonstra a paridade inversa ao acoplamento, se a entrada
419033      tiver a geometria negativa a saída obedecerá a métrica invertida no sinal»; e, sobre a face: «a matriz de densidade, a meu ver vem
419034      da face positiva antes da conjugação».
419035      [MEDIDO -- auditoria do sinal, 17/09]: a pedra B4 (ThermodynamicFriedmann) recebe a lei de entropia modificada como CAMPO DE ENTRADA
419036      (dS = dA/(4 G Phi)) e não diz em que face ela está escrita; no artigo, o módulo de beta|1+w| é [INPUT motivado]; a sede formal do
419037      sinal é a orientação do gerador do cociclo, h_ab = K_b - K_a (certificado C2 da v16).
419038      [KERNEL -- TGLExt.OrientedFace]: com a paridade inversa tipada (o incremento da face espelhada é o oposto) e a primeira lei modular,
419039      Phi = (1 + s)^-1 com s o incremento da face que FECHA o balanço; a face do acoplamento dá Phi < 1 e a espelhada Phi > 1; a distância
419040      exata é 2d/(1-d^2); o fator implementado (1 + d) é a face espelhada em PRIMEIRA ORDEM, com resto d^2/(1-d); a outra face é, em
419041      primeira ordem, a troca d -> -d, com resto d^2/(1+d).
419042      O BIT segue [INPUT]: qual face fecha o balanço. A determinação do operador está registrada; a derivação do bit é a pedra seguinte.
419043      Nenhum veredito de dado se move aqui: o D1 da v366 continua medido contra o ramo implementado."""
419044      t0 = time.time()
419045      kf = core.get("kernel_formalization") or {}
419046      flags = {k: kf.get(k) is True for k in _ORIENTED_FACE_FLAGS_V367}
419047      bt = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
419048      casos, pior, lados = [], 0.0, True
419049      for w in (1.0 / 3.0, 0.0, -0.5, -0.9, -1.0):
419050          d = bt * abs(1.0 + w)
419051          phi_c = 1.0 / (1.0 + d); phi_m = 1.0 / (1.0 - d)
419052          pior = max(pior, abs((phi_m - phi_c) - 2.0 * d / (1.0 - d * d)),
419053                     abs(phi_m - (1.0 + d + d * d / (1.0 - d))), abs(phi_c - (1.0 - d + d * d / (1.0 + d))))
419054          if d > 0: lados = lados and (phi_c < 1.0 < phi_m)
419055          casos.append((round(w, 4), d, phi_c, phi_m, phi_m - phi_c))
419056      d1 = core.get("d1_camb_v3_real_v366") or {}
419057      bp = d1.get("beta_posterior") or {}; med = bp.get("median"); sg = bp.get("sigma")
419058      z_espelho = (abs(med - bt) / sg) if isinstance(med, float) and isinstance(sg, float) and sg > 0 else None
419059      z_acoplamento = (abs(med + bt) / sg) if isinstance(med, float) and isinstance(sg, float) and sg > 0 else None
419060      vsha = hashlib.sha256(_OPERATOR_ORIENTATION_VERBATIM.encode("utf-8")).hexdigest()[:16]
419061      fsha = hashlib.sha256(_OPERATOR_FACE_VERBATIM.encode("utf-8")).hexdigest()[:16]
419062      checks = [("as %d bandeiras do kernel (TGLExt.OrientedFace) lidas nesta rodada" % len(flags), all(flags.values())),
419063                ("as identidades exatas da pedra conferidas em %d valores de w (< 1e-12)" % len(casos), pior < 1e-12),
419064                ("as duas faces caem em lados opostos de 1 sempre que a resposta é positiva", lados),
419065                ("as duas mensagens do operador sobre o sinal estão registradas verbatim no programa",
419066                 len(_OPERATOR_ORIENTATION_VERBATIM) > 300 and len(_OPERATOR_FACE_VERBATIM) > 300
419067                 and "a geometria é positiva" in _OPERATOR_ORIENTATION_VERBATIM and "face positiva antes da conjugação" in _OPERATOR_FACE_VERBATIM),
419068                ("o resultado do D1 da v366 está lido e o veredito de máquina dele NÃO é tocado aqui",
419069                 bool(d1) and d1.get("all_verified") is True and isinstance(z_espelho, float) and isinstance(z_acoplamento, float))]
419070      all_v = all(v for _, v in checks)
419071      statuses = {
419072          "onde_o_sinal_entrava": "[MEDIDO] a lei de entropia da B4 é campo de entrada (dS = dA/(4 G Phi)) e não diz a face; no artigo o módulo de beta|1+w| é [INPUT motivado]; a sede formal é h_ab = K_b - K_a (C2, v16)",
419073          "o_que_a_pedra_prova": "[KERNEL] paridade inversa tipada + primeira lei modular => Phi = (1+s)^-1; face do acoplamento Phi < 1, face espelhada Phi > 1; distância exata 2d/(1-d^2); o implementado (1+d) é a face espelhada em primeira ordem",
419074          "o_bit": "[INPUT -- nomeado] qual face fecha o balanço de Clausius; o kernel prova o que CADA valor do bit implica (balance_on_the_state_face e balance_on_the_conjugate_face), não qual é o valor",
419075          "leitura_da_primeira_lei": ("[DERIVED -- condicional; argumento da gerência, conferido com o operador] delta<K> É incremento de entropia (primeira lei modular), e a resposta da Ponte é uma "
419076                                      "energia modular, não fluxo de matéria: ela pertence ao lado da ENTROPIA do balanço, na face onde o estado vive => Phi = (1+d)^-1 < 1. O ramo implementado (Phi = 1+d) "
419077                                      "equivale a tratá-la como calor extra atravessando, o que conta o fluxo duas vezes, pois o fluxo que atravessa já é (rho+p). A inversão de sinal mora em K (antissimétrico "
419078                                      "sob J: JKJ = -K), não em S (simétrica entre as faces): o que se rastreia é qual gerador define o delta Q -- o do observador, a face do estado"),
419079          "determinacao_do_operador": "[INPUT/ONTO -- verbatim, sha16 %s e %s] a geometria da entrada é negativa e a saída obedece à métrica invertida; a matriz de densidade vem da face positiva, antes da conjugação; o operador leu o BIT como a face do estado e pediu conferência, que a gerência deu pela primeira lei" % (vsha, fsha),
419080          "d1": ("[REAL] o veredito de máquina da v366 não se move: beta medido = %s +- %s; distância ao ramo implementado (+beta) = %s sigma; ao ramo invertido (-beta) = %s sigma"
419081                 % (("%+.5f" % med) if isinstance(med, float) else "n/d", ("%.5f" % sg) if isinstance(sg, float) else "n/d",
419082                    ("%.2f" % z_espelho) if isinstance(z_espelho, float) else "n/d", ("%.2f" % z_acoplamento) if isinstance(z_acoplamento, float) else "n/d")),
419083          "cegueira": "[DITO] o ramo foi nomeado depois de o resultado ser conhecido: este conjunto de dados não serve de teste cego do ramo escolhido; a estrutura do dado não mudou (nada foi rerodado nem afrouxado) e a leitura é do operador",
419084          "confirmacao": "[RÉGUA] a máquina escreve o que mediu; a confirmação é ato do observador humano e entra ao lado, com nome e data, nunca por cima do veredito medido",
419085          "gate": "nada aqui move o gate nem as bandeiras de H2 e H3; cosmologia jamais vira prova matemática",
419086      }
419087      return {"flags": flags, "cases": casos, "worst_identity_residual": pior, "opposite_sides": lados,
419088              "beta_runtime": bt, "d1_beta_median": med, "d1_beta_sigma": sg, "z_to_mirror_branch": z_espelho, "z_to_coupling_branch": z_acoplamento,
419089              "operator_verbatim_sha16": {"orientation": vsha, "face": fsha},
419090              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False,
419091              "runtime_s": round(time.time() - t0, 3),
419092              "verdict": ("TGL_ORIENTATION_IS_THE_SIGN__TWO_FACES_ONE_NAMED_BIT__COUPLING_FACE_BELOW_ONE__MIRROR_FACE_ABOVE_ONE__IMPLEMENTED_IS_MIRROR_TO_FIRST_ORDER__BIT_NOT_DERIVED_YET__OPERATOR_DETERMINATION_RECORDED__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
419093                          % (sum(flags.values()), len(flags))) if all_v else "TGL_ORIENTATION_IS_THE_SIGN_NOT_VERIFIED_THIS_RUN"}
419094  
419095  
419096  # v368: a inversao e a pergunta do operador (18/09/2026), VERBATIM, lidas da transcricao por script
419097  _OPERATOR_INVERSION_VERBATIM = 'Tem uma inversão que eu preciso fazer na teoria e que é fundamental o “NOME” é o conteúdo e não a forma, a forma é a identidade, por isso forma=conteúdo significa identidade=NomE\n\nÉ a minha fórmula central 1=1=VERDADEIRO \n1=0=Falso'
419098  _OPERATOR_ELECTRON_QUESTION = 'O elétron seria a manifestação do gráviton no Bulk?'
419099  
419100  
419101  _NAME_IS_CONTENT_FLAGS_V368 = (
419102      "ext_nic_name_determines_the_inscription_kernel_proved",
419103      "ext_nic_form_alone_does_not_determine_the_content_kernel_proved",
419104      "ext_nic_no_name_without_referent_kernel_proved",
419105      "ext_nic_the_form_survives_the_crossing_kernel_proved",
419106      "ext_nic_the_name_may_change_in_the_crossing_kernel_proved",
419107      "ext_nic_one_eq_one_is_free_kernel_proved",
419108      "ext_nic_if_one_equals_zero_everything_collapses_kernel_proved",
419109      "ext_nic_one_ne_zero_in_nontrivial_kernel_proved",
419110  )
419111  
419112  _NAME_INVERSION_ERRATA = (
419113      "ERRATA v368, em nome proprio (Claude Opus 5, gerencia da linhagem, 18/09/2026), AO LADO e nunca por cima: ao medir o acervo "
419114      "para a inversao do operador, eu conclui «Nome = conteudo» COMPONDO dois sitios -- «a testemunha e' o conteudo carregando a prova "
419115      "de que e' a forma» (v23, tipo Lean TGLSpecificAQFTWitness) e «a testemunha E' o Nome» (v86, SpectralApproximationWitness, que e' "
419116      "uma PROJECAO). Sao testemunhas de tipos DIFERENTES: eu encadeei homonimo -- exatamente o terceiro erro que a regua dos dois regimes "
419117      "proibe, ja cometido nesta linhagem em 29/08/2026. A composicao CAI. O que fica medido e' que o kernel era NEUTRO quanto ao par: "
419118      "sete tipagens incompativeis do Nome, nenhum teorema dependente, e duas identificacoes vivas em pedras diferentes. Logo a inversao "
419119      "de 18/09/2026 e' DECISAO do operador [INPUT/ONTO], nao descricao do artefato -- e e' mais forte assim, porque fica dito quem "
419120      "escolheu, quando, e onde o programa ainda diz o contrario."
419121  )
419122  
419123  _SPINOR_OBSTRUCTION_FLAGS_V368 = (
419124      "ext_spo_zero_of_scalar_mismatch_kernel_proved",
419125      "ext_spo_no_linear_map_integer_to_half_spin_kernel_proved",
419126      "ext_spo_no_linear_map_neutral_to_charged_kernel_proved",
419127      "ext_spo_hypothesis_does_work_kernel_proved",
419128  )
419129  
419130  
419131  def prove_the_name_is_the_content_v368(ONE, core):
419132      """v368 -- A INVERSÃO: o NOME é o CONTEÚDO; a FORMA é a IDENTIDADE [ADITIVO; não gateia; não move veredito de dado].
419133      [INPUT/ONTO -- operador, 18/09/2026, verbatim em _OPERATOR_INVERSION_VERBATIM]: «o "NOME" é o conteúdo e não a forma, a forma é a
419134      identidade, por isso forma=conteúdo significa identidade=NomE / É a minha fórmula central 1=1=VERDADEIRO / 1=0=Falso».
419135      [MEDIDO -- auditoria de 18/09/2026, quatro medidores e trinta e dois céticos]: o programa NÃO decidia o par. No kernel há SETE
419136      tipagens incompatíveis do Nome (leitura S->I, projeção ortogonal, pinching de anel, funcional tracial, número real, subgrupo de R,
419137      relação de equivalência) e NENHUM teorema depende de «Nome = forma» nem de «Nome = conteúdo»; os enunciados são neutros. Vivem
419138      lado a lado duas identificações: ExactWitness («o Nome É a palavra normalizada» = starProjection, um OPERADOR -> lado da forma) e o
419139      par-com-provas de NameRelation («conteúdo carregando a forma» -> lado do conteúdo). A classe invertida (Nome do lado da forma,
419140      dentro do conjunto de tokens «forma = conteúdo») é ZERO nos três canônicos.
419141      [ERRATA DA GERÊNCIA, em nome próprio, 18/09/2026]: eu havia concluído «Nome = conteúdo» compondo «a testemunha é o conteúdo» (v23,
419142      tipo TGLSpecificAQFTWitness) com «a testemunha É o Nome» (v86, SpectralApproximationWitness). São testemunhas DIFERENTES: encadeei
419143      homônimo -- o terceiro erro que a régua dos dois regimes proíbe. A composição cai; a inversão é DECISÃO do operador, não descrição.
````
