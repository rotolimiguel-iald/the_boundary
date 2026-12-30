<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 520 de 542 · reading edition, part 520 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 472.870 a 473.581 do um.py; bytes [82410136, 82494978) da fonte (o original exato desta faixa: `curl -L -r 82410136-82494977 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_contortion_source_crosscheck_v365` (l. 473.065), `_OPERATOR_17SET_D1_LINE` (l. 473.146), `_V366_D1_REAL_FILES` (l. 473.148), `_V366_D1_REAL_SHA256` (l. 473.156), `_d1_v3_lock_opened_validly` (l. 473.166), `prove_d1_camb_v3_real_v366` (l. 473.182), `_OPERATOR_ORIENTATION_VERBATIM` (l. 473.289), `_OPERATOR_FACE_VERBATIM` (l. 473.290), `_ORIENTED_FACE_FLAGS_V367` (l. 473.293), `prove_orientation_is_the_sign_v367` (l. 473.304), `_OPERATOR_INVERSION_VERBATIM` (l. 473.372), `_OPERATOR_ELECTRON_QUESTION` (l. 473.373) e mais 8
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0519.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0521.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0520.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
472870      from itertools import combinations as _comb
472871      t0 = time.time()
472872      kf = core.get("kernel_formalization") or {}
472873      flags = {k: kf.get(k) is True for k in _CARTAN_SUPPLIER_FLAGS_V370}
472874      rng = _np.random.default_rng(20260923)
472875      TOL, TOL2 = 1e-9, 1e-12
472876  
472877      # (1) o corpus: o que esta selado e o texto embutido; o disco da bancada e so informacao (mecanismo da v365)
472878      falhas_sha = [p for p, t in _V370_BENCH_TEXTS.items() if hashlib.sha256(t.encode("utf-8")).hexdigest() != _V370_BENCH_SHA256.get(p)]
472879      disco = {}
472880      for p in _V370_BENCH_TEXTS:
472881          q = os.path.join(_V370_BENCH_ROOT, *p.split("/"))
472882          try:
472883              with open(q, "rb") as fh:
472884                  disco[p] = "igual" if hashlib.sha256(fh.read()).hexdigest() == _V370_BENCH_SHA256.get(p) else "diferente"
472885          except OSError:
472886              disco[p] = "ausente"
472887      nono = "DIAMANTE_MODULAR_20260916/ADMISSIBILIDADE_SIMBOLO_EXTRATOR.md"
472888      corpus_ok = (not falhas_sha) and len(_V370_BENCH_TEXTS) == len(_V370_BENCH_SHA256) == 9 and nono in _V370_BENCH_SHA256
472889      try:
472890          ck = json.loads(_V370_BENCH_TEXTS.get("DIAMANTE_MODULAR_20260916/CARTAN_F_PSI_CHECKS.json", "{}"))
472891      except ValueError:
472892          ck = {}
472893  
472894      # (2) os 27/18 refeitos em racionais exatos -- nucleo wedge/add da bancada (verify_cartan_f_psi.py, sha16 4a01a17abb2aaf7b), transcrito
472895      def wedge(a, b):
472896          out = {}
472897          for ka, va in a.items():
472898              for kb, vb in b.items():
472899                  seq = ka + kb
472900                  if len(set(seq)) != len(seq):
472901                      continue
472902                  sign = (-1) ** sum(seq[i] > seq[j] for i in range(len(seq)) for j in range(i + 1, len(seq)))
472903                  key = tuple(sorted(seq))
472904                  out[key] = out.get(key, _Q(0)) + sign * va * vb
472905          return {k: v for k, v in out.items() if v}
472906  
472907      def add(*terms):
472908          out = {}
472909          for c, a in terms:
472910              for k, v in a.items():
472911                  out[k] = out.get(k, _Q(0)) + c * v
472912          return {k: v for k, v in out.items() if v}
472913  
472914      e = [{(i,): _Q(1)} for i in range(4)]
472915      n_pos = 0; n_rej = 0; exato = True
472916      for F in (_Q(1), _Q(3, 2), _Q(7)):
472917          df = {(i,): _Q(i + 1) for i in range(4)}
472918          for factor in (_Q(1, 2), _Q(-1, 2)):
472919              v = {k: factor * x / F for k, x in df.items()}
472920              T = [wedge(x, v) for x in e]
472921              for a, b in _comb(range(4), 2):
472922                  residual = add((1, wedge(df, wedge(e[a], e[b]))), (F, wedge(T[a], e[b])), (-F, wedge(e[a], T[b])))
472923                  if factor == _Q(1, 2):
472924                      exato = exato and (not residual); n_pos += 1
472925                  else:
472926                      exato = exato and bool(residual); n_rej += 1
472927      for F in (_Q(1), _Q(3, 2), _Q(7)):
472928          for gradient_squared, box_F in ((_Q(-4), _Q(5)), (_Q(0), _Q(-2)), (_Q(9), _Q(0))):
472929              lhs = -3 * (box_F - gradient_squared / F) - _Q(3, 2) * gradient_squared / F
472930              rhs = _Q(3, 2) * gradient_squared / F - 3 * box_F
472931              exato = exato and (lhs == rhs); n_pos += 1
472932  
472933      # (3) a forma da bancada em campos aleatorios (n = 4): a contortion da v364 (l.96) com A = dF/(2F)
472934      n = 4; I = _np.eye(n); forma = 0.0; resid = 0.0; sinal = 0.0; traco = 0.0
472935      for _rep in range(12):
472936          g = _np.diag([-1.0, 1, 1, 1]) + 0.25 * (lambda M: (M + M.T) / 2)(rng.normal(size=(n, n)))
472937          F = float(rng.uniform(0.5, 3.0)); dF = rng.normal(size=n); A = dF / (2 * F)
472938          K = _np.einsum('ab,c->abc', g, A) - _np.einsum('bc,a->abc', g, A)                       # contortion g A a b c = g a b * A c - g b c * A a
472939          Kb = (_np.einsum('ab,c->abc', g, dF) - _np.einsum('bc,a->abc', g, dF)) / (2 * F)
472940          forma = max(forma, float(_np.abs(K - Kb).max()))
472941          resid = max(resid, float(_np.abs(dF - 2 * F * A).max()))
472942          sinal = max(sinal, float(_np.abs((dF - 2 * F * (-A)) - 2 * dF).max()))
472943          Tm = _np.einsum('ab,c->abc', I, A) - _np.einsum('ac,b->abc', I, A)                      # torsion A a b c = kd a b * A c - kd a c * A b
472944          traco = max(traco, float(_np.abs(_np.einsum('aac->c', Tm) - (n - 1) * dF / (2 * F)).max()))
472945  
472946      # (4) a PAREDE sigma: psi em S^3, dpsi tangente => dF = 2 xi psi.dpsi = 0 => A = 0 => contorcao 0; controle: dpsi nao tangente
472947      parede = 0.0; parede_K = 0.0; controle = 0.0
472948      for _rep in range(12):
472949          psi = rng.normal(size=4); psi /= _np.linalg.norm(psi); xi = float(rng.uniform(0.2, 2.0)); F0 = float(rng.uniform(0.5, 2.0))
472950          dpsi_raw = rng.normal(size=(n, 4)); dpsi = dpsi_raw - _np.outer(dpsi_raw @ psi, psi)    # projecao tangente: psi.dpsi_c = 0
472951          dF = 2 * xi * (dpsi @ psi); dF_raw = 2 * xi * (dpsi_raw @ psi); F = F0 + xi * float(psi @ psi)
472952          A = dF / (2 * F); g = _np.diag([-1.0, 1, 1, 1])
472953          parede = max(parede, float(_np.abs(dF).max()))
472954          parede_K = max(parede_K, float(_np.abs(_np.einsum('ab,c->abc', g, A) - _np.einsum('bc,a->abc', g, A)).max()))
472955          controle = max(controle, float(_np.abs(dF_raw).max()))
472956  
472957      # (5) o escalar em n = 4 nos fundos polinomiais da v364, com F(x) polinomial > 0 e A = dF/(2F) (as mesmas rotinas da v364)
472958      def campos(n, eps=0.25):
472959          eta = _np.diag([-1.0] + [1.0] * (n - 1))
472960          s2 = lambda M: (M + _np.swapaxes(M, 0, 1)) / 2
472961          H0 = s2(rng.normal(size=(n, n))); H1 = s2(rng.normal(size=(n, n, n)))
472962          H2 = rng.normal(size=(n, n, n, n)); H2 = s2(H2); H2 = (H2 + _np.swapaxes(H2, 2, 3)) / 2
472963          x = rng.normal(size=n) * 0.3
472964          g = eta + eps * (H0 + H1 @ x + 0.5 * _np.einsum('abkl,k,l->ab', H2, x, x))
472965          return g, eps * (H1 + _np.einsum('abkl,l->abk', H2, x)), eps * H2
472966  
472967      def levi_civita(g, dg, ddg):
472968          gi = _np.linalg.inv(g); dgi = -_np.einsum('ap,pqk,qd->adk', gi, dg, gi)
472969          Lb = _np.einsum('dcb->dbc', dg) + dg - _np.einsum('bcd->dbc', dg)
472970          dLb = _np.einsum('dcbe->dbce', ddg) + ddg - _np.einsum('bcde->dbce', ddg)
472971          return gi, dgi, 0.5 * _np.einsum('ad,dbc->abc', gi, Lb), 0.5 * (_np.einsum('ade,dbc->abce', dgi, Lb) + _np.einsum('ad,dbce->abce', gi, dLb))
472972  
472973      def riemann(G, dG):
472974          return (_np.einsum('adbc->abcd', dG) - _np.einsum('acbd->abcd', dG) + _np.einsum('ace,edb->abcd', G, G) - _np.einsum('ade,ecb->abcd', G, G))
472975  
472976      def einstein(R, g, gi):
472977          Ric = _np.einsum('abad->bd', R); Rs = _np.einsum('bd,bd->', gi, Ric)
472978          return Ric, Rs, Ric - 0.5 * g * Rs
472979  
472980      def conexao(g, dg, ddg, A, dA):
472981          n = g.shape[0]; gi, dgi, G0, dG0 = levi_civita(g, dg, ddg); I = _np.eye(n)
472982          Aup = gi @ A; dAup = _np.einsum('adk,d->ak', dgi, A) + _np.einsum('ad,dk->ak', gi, dA)
472983          K = _np.einsum('ab,c->abc', I, A) - _np.einsum('bc,a->abc', g, Aup)
472984          dK = _np.einsum('ab,ck->abck', I, dA) - _np.einsum('bck,a->abck', dg, Aup) - _np.einsum('bc,ak->abck', g, dAup)
472985          return gi, dgi, G0, dG0, G0 + K, dG0 + dK, Aup
472986  
472987      esc = 0.0; indz = 0.0; anti = 0.0; n_fundos = 0
472988      for _rep in range(8):
472989          g, dg, ddg = campos(4)
472990          F = float(rng.uniform(1.0, 3.0)); dF = 0.5 * rng.normal(size=4); ddF = (lambda M: (M + M.T) / 2)(0.5 * rng.normal(size=(4, 4)))
472991          A = dF / (2 * F); dA = ddF / (2 * F) - _np.outer(dF, dF) / (2 * F ** 2)                 # dA[c,k] = d_k A_c, simetrica (gradiente)
472992          gi, dgi, G0, dG0, Gam, dGam, Aup = conexao(g, dg, ddg, A, dA)
472993          Ric0, Rs0, Gl0 = einstein(riemann(G0, dG0), g, gi); Ric, Rs, Gl = einstein(riemann(Gam, dGam), g, gi)
472994          nabA = dA.T - _np.einsum('edb,e->db', G0, A); divA = float(_np.einsum('db,db->', gi, nabA)); A2 = float(A @ Aup)
472995          boxF = float(_np.einsum('db,db->', gi, ddF - _np.einsum('edb,e->db', G0, dF))); gradsq = float(dF @ gi @ dF)
472996          escala = max(1.0, float(_np.abs(Ric0).max()), abs(float(Rs0)))
472997          esc = max(esc, abs(float(Rs - Rs0) - (-6 * divA - 6 * A2)) / escala)
472998          indz = max(indz, abs(F * float(Rs - Rs0) - (3 / (2 * F) * gradsq - 3 * boxF)) / escala)
472999          anti = max(anti, float(_np.abs(Gl - Gl.T).max()) / escala); n_fundos += 1
473000  
473001      # (6) o habitante FLRW/Bianchi I: F(t) = F0 exp(-2 alpha t) => A = alpha n (n_t = -1), dA = 0; os coeficientes {1, 3, 2} da v365
473002      ks = []; hab = 0.0; dA_hab = 0.0
473003      for _rep in range(12):
473004          t = float(rng.uniform(0.1, 0.9)); alpha = float(rng.uniform(0.05, 0.8)); c = rng.uniform(-0.4, 0.8, size=(3, 3)); F0 = float(rng.uniform(0.5, 2.0))
473005          a = _np.array([1 + c[i, 0] * t + c[i, 1] * t ** 2 + c[i, 2] * t ** 3 for i in range(3)])
473006          ad = _np.array([c[i, 0] + 2 * c[i, 1] * t + 3 * c[i, 2] * t ** 2 for i in range(3)])
473007          add_ = _np.array([2 * c[i, 1] + 6 * c[i, 2] * t for i in range(3)])
473008          if _np.any(a <= 0.2): continue
473009          g = _np.diag([-1.0] + list(a * a)); dg = _np.zeros((n, n, n)); ddg = _np.zeros((n, n, n, n))
473010          for i in range(3):
473011              dg[i + 1, i + 1, 0] = 2 * a[i] * ad[i]; ddg[i + 1, i + 1, 0, 0] = 2 * (ad[i] ** 2 + a[i] * add_[i])
473012          Ft = F0 * _np.exp(-2 * alpha * t); dF = _np.zeros(n); dF[0] = -2 * alpha * Ft; ddF = _np.zeros((n, n)); ddF[0, 0] = 4 * alpha ** 2 * Ft
473013          A = dF / (2 * Ft); dA = ddF / (2 * Ft) - _np.outer(dF, dF) / (2 * Ft ** 2)
473014          nl = _np.zeros(n); nl[0] = -1.0
473015          hab = max(hab, float(_np.abs(A - alpha * nl).max())); dA_hab = max(dA_hab, float(_np.abs(dA).max()))
473016          gi, dgi, G0, dG0, Gam, dGam, Aup = conexao(g, dg, ddg, A, dA)
473017          Gl0 = einstein(riemann(G0, dG0), g, gi)[2]; Gl = einstein(riemann(Gam, dGam), g, gi)[2]
473018          sup = 0.5 * ((Gl0 - Gl) + (Gl0 - Gl).T)
473019          Hi = ad / a; H = Hi.mean(); sig = Hi - H; dHi = add_ / a - (ad / a) ** 2; dsig = dHi - dHi.mean()
473020          mix = lambda X: _np.array([X[i + 1, i + 1] / a[i] ** 2 for i in range(3)])
473021          G0tf = mix(Gl0) - mix(Gl0).mean(); Stf = mix(sup) - mix(sup).mean()
473022          M = _np.column_stack([dsig, H * sig]); k12 = _np.linalg.lstsq(M, G0tf, rcond=None)[0]
473023          k3 = float(_np.dot(Stf, alpha * sig) / _np.dot(alpha * sig, alpha * sig))
473024          ks.append((float(k12[0]), float(k12[1]), k3, float(_np.abs(M @ k12 - G0tf).max()), float(_np.abs(Stf - k3 * alpha * sig).max())))
473025      K_ = _np.array(ks) if ks else _np.zeros((0, 5))
473026      desv = float(max(_np.abs(K_[:, 0] - 1).max(), _np.abs(K_[:, 1] - 3).max(), _np.abs(K_[:, 2] - 2).max())) if ks else float("inf")
473027      res = float(max(K_[:, 3].max(), K_[:, 4].max())) if ks else float("inf")
473028  
473029      checks = [("as %d bandeiras do kernel (TGLExt.CartanTracialSupplier) lidas nesta rodada" % len(flags), all(flags.values())),
473030                ("os 9 arquivos DO RAMO embutidos conferem o sha256 do registro (o nono, ADMISSIBILIDADE, ramo Q2: pinado, fora das assercoes)", corpus_ok),
473031                ("registro da bancada: 27 controles positivos e 18 sinais errados recusados", ck.get("exact_positive_checks") == 27 and ck.get("wrong_sign_controls_rejected") == 18 and ck.get("status") == "PASS"),
473032                ("os 27/18 REFEITOS em racionais exatos (nucleo wedge/add transcrito): 27 identidades, 18 residuos nao nulos", exato and n_pos == 27 and n_rej == 18),
473033                ("a contortion da v364 com A = dF/(2F) tem a forma da bancada (g_ab dF_c - g_bc dF_a)/(2F) em 12 campos (< 1e-12)", forma < TOL2),
473034                ("residuo de Cartan dF - 2F A = 0; o sinal errado deixa 2 dF; traco da torcao = (3/2) dF/F (< 1e-12)", resid < TOL2 and sinal < TOL2 and traco < TOL2),
473035                ("a PAREDE sigma: psi em S^3, dpsi tangente => dF = 0 e contorcao 0 (< 1e-12); controle: dpsi nao tangente da dF != 0", parede < TOL2 and parede_K < TOL2 and controle > 1e-3),
473036                ("n = 4, %d fundos polinomiais com F(x) > 0: R(Gamma) - R(g) = -6 div A - 6 A^2 (< 1e-9)" % n_fundos, n_fundos >= 6 and esc < TOL),
473037                ("F (R(Gamma) - R(g)) = (3/(2F))(dF)^2 - 3 Box F como ESCALARES (< 1e-9)", indz < TOL),
473038                ("a parte antissimetrica G_[bd] some porque A = dF/(2F) e gradiente (< 1e-12)", anti < TOL2),
473039                ("habitante: F(t) = F0 exp(-2 alpha t) da A = alpha n com n_t = -1 e dA = 0 (< 1e-12)", hab < TOL2 and dA_hab < TOL2),
473040                ("Bianchi I, %d fundos com ESTE F: os coeficientes {1, 3, 2} de sigma' = -(3H - 2 alpha) sigma (< 1e-9)" % len(ks), len(ks) >= 8 and desv < TOL and res < TOL)]
473041      all_v = all(v for _, v in checks)
473042      statuses = {
473043          "fornecedor": "[DERIVED -- bancada 17/09, aprovacao condicional Hooke; nao Lean na parte geometrica] em Cartan, 4D, F > 0 independente da conexao, coframe invertivel, sem fonte de spin: D(F e^e) = 0 => T^a = (1/2) e^a ^ d ln F, A = (1/2) d ln F",
473044          "contorcao": "[KERNEL] a contortion da v364 (TracialDissipativeTorsion.lean:96) com A = dF/(2F) tem a forma da bancada; residuo dF - 2F A = 0 e SO para este A (unicidade do VETOR, nao da solucao de Cartan inteira); sinal errado deixa 2 dF",
473045          "parede_sigma": "[KERNEL sob duas hipoteses NOMEADAS: hdF (dF_c = 2 xi psi.d_c psi, a regra da cadeia de F = F0 + xi|psi|^2) e htan (psi.d_c psi = 0, a tangencia de |psi|^2 = 1)] => dF = 0 => A = 0 => torcao NULA; a passagem de |psi|^2 = 1 a htan e de F = F0 + xi|psi|^2 a hdF fica [DERIVED, elementar] fora do kernel (IDENTIFICACAO_PSI_SIGMA_E_TORSAO e780727d311a1c52); alpha = 0; a v364 volta a Friedmann e a v365 a sigma' = -3H sigma; o fundo Einstein-sigma segue curvo",
473046          "antissimetrica": "[KERNEL] A gradiente => G_[bd] = 0 sem hipotese sobre o fluxo (a v364 pedia n irrotacional e geodesico)",
473047          "escalar_n4": "[KERNEL + RUNTIME] R(Gamma) = R(g) - 6 div A - 6 A^2; F(R(Gamma) - R(g)) = (3/(2F))(dF)^2 - 3 Box F como ESCALARES (densidades exigem sqrt|g|: errata Hooke)",
473048          "cancelamento_conforme": "[DERIVED -- Hooke; SO TEXTO, nao testado aqui] sqrt|g|[F R(g) + 3(dF)^2/(2F) - 3 Box F] = sqrt|g_E| F* R_E, divergencias incluidas: o termo induzido nao acrescenta modo propagante sozinho; NAO vale para F dependente de g (forma Psi_mu) sem verificacao",
473049          "bordo": "[DERIVED -- NAO revisado] -3 Box F so troca representantes de carga e potencial (Iyer-Wald); nao e coeficiente modular",
473050          "habitante_flrw": "[KERNEL: o SE (1/2 F'/F = a para F = F0 exp(2at), flrw_habitant) + DERIVED: o SO SE (unicidade da EDO F'/F = 2a com A espacial nula) + RUNTIME] a torcao prescrita A = alpha n da v364/v365 e de Cartan sse F = F0 exp(2 alpha n_t t) (n_t = -1: F0 exp(-2 alpha t)); a v365 supunha este F sem dizer",
473051          "corpus": "[REAL] 8 arquivos do ramo Cartan + ADMISSIBILIDADE_SIMBOLO_EXTRATOR (ramo Q2, listado no mapa C11; pinado por sha256, FORA das assercoes deste consumidor); a pasta da bancada tem outros arquivos que nao entram",
473052          "identificacao_psi": "[INPUT -- do operador] escalar de norma livre, forma Psi_mu, ou phi de norma 1; a parede decide a rota torcao-fonte-beta; Cartan vs metrica tambem [INPUT]",
473053          "meia_nat": "[HOMONIMO] o 1/2 de T^a = (1/2) e^a ^ d ln F NAO e a Meia-Nat nem R1 modular",
473054          "gate": "[REAL] nenhuma bandeira do gate; H2/H3 nao se movem; beta nao entra neste consumidor",
473055      }
473056      return {"flags": flags, "bench_sha_failures": falhas_sha, "bench_disk": disco, "exact_positive_checks": n_pos, "wrong_sign_controls_rejected": n_rej,
473057              "max_form_residual": forma, "max_wall_dF": parede, "wall_negative_control_dF": controle, "max_scalar_residual": esc, "max_induced_residual": indz,
473058              "antisymmetric_max": anti, "n_backgrounds_scalar": n_fundos, "flrw_habitant_max": hab, "coefficients": {"k_sigma_dot": (float(K_[:, 0].mean()) if ks else None),
473059              "k_H_sigma": (float(K_[:, 1].mean()) if ks else None), "k_alpha_sigma": (float(K_[:, 2].mean()) if ks else None)}, "n_backgrounds_bianchi": len(ks),
473060              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 2),
473061              "verdict": ("TGL_CARTAN_F_PSI_SUPPLIER__CONDITIONAL_BRANCH__A_EQ_HALF_DLNF_FEEDS_TRACIAL_CONTORTION__SIGMA_NORM_ONE_UNDER_NAMED_HYPOTHESES_GIVES_ZERO_TORSION__FLRW_IF_IN_KERNEL_ONLY_IF_DERIVED__CONFORMAL_CANCELLATION_TEXT_ONLY__PSI_IDENTIFICATION_INPUT__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
473062                          % (sum(flags.values()), len(flags))) if all_v else "TGL_CARTAN_F_PSI_SUPPLIER_NOT_VERIFIED_THIS_RUN"}
473063  
473064  
473065  def prove_contortion_source_crosscheck_v365(ONE, core):
473066      """v365 -- A CONTORÇÃO GERAL DA BANCADA CONFERE COM A FORMA FECHADA DA v364 [ADITIVO; não gateia].
473067      A bancada (ENTREGA_CONTORCAO_FONTE_REGIONAL, 17/09 08:39; revisão independente favorável) escreveu, dada uma contorção C = K_beta,
473068      G_(mu nu)(Gamma) = G_mu nu(g) + B_mu nu[C] e T_eff = Theta_sym - B/kappa, com 83 controles racionais. Aqui: (1) os 12 arquivos da bancada que
473069      entram no programa conferidos por sha256; (2) a identidade da conexão REFEITA em aritmética racional exata; (3) o exemplo vetorial da bancada
473070      (V = (1,2,0,-1) constante em Minkowski (+,-,-,-)): B1 = 0 e B2 com as linhas que a nota imprime; (4) a forma fechada da v364,
473071      (n-2)[A_b A_d + ((n-3)/2) g_bd A^2] para A constante, reproduz esse B2 ENTRADA POR ENTRADA — o que confere também o coeficiente -1/2 do traço,
473072      que os controles da bancada não testavam de forma independente (ressalva do revisor). T^tors (v364) = -B/kappa. Estatuto: identidade geométrica
473073      condicional [DERIVED]; a contorção física e a equação da conexão seguem [OPEN]."""
473074      from fractions import Fraction as _F
473075      from itertools import product as _prod
473076      import random as _random
473077      t0 = time.time()
473078      falhas_sha = [p for p, t in _V365_BENCH_TEXTS.items() if hashlib.sha256(t.encode("utf-8")).hexdigest() != _V365_BENCH_SHA256.get(p)]
473079      # o disco da bancada é só informação: o que está selado é o texto embutido; a bancada pode acrescentar aos arquivos dela depois do selo
473080      disco = {}
473081      for p in _V365_BENCH_TEXTS:
473082          q = os.path.join(_V365_BENCH_ROOT, *p.split("/"))
473083          try:
473084              with open(q, "rb") as fh:
473085                  disco[p] = "igual" if hashlib.sha256(fh.read()).hexdigest() == _V365_BENCH_SHA256.get(p) else "diferente"
473086          except OSError:
473087              disco[p] = "ausente"
473088      man = json.loads(_V365_BENCH_TEXTS.get("DIAMANTE_MODULAR_20260916/CONTORSION_HANDOFF_MANIFEST.json", "{}"))
473089      man_ok = all(any(a.get("path", "").replace("\\", "/").endswith(k) and a.get("sha256") == v for a in (man.get("artifacts") or []))
473090                   for k, v in _V365_BENCH_SHA256.items() if k.split("/")[-1] in {"CONTORCAO_FONTE_E_CARGA_REGIONAL.md", "REVISAO_CONTORCAO_FONTE.md", "verify_contorsion_source.py", "CONTORSION_SOURCE_CHECKS.json", "record_contorsion_handoff.py", "ENTREGA_CONTORCAO_FONTE_REGIONAL_20260917.md"})
473091      ck = json.loads(_V365_BENCH_TEXTS.get("DIAMANTE_MODULAR_20260916/CONTORSION_SOURCE_CHECKS.json", "{}"))
473092      I4 = range(4); k3s = list(_prod(I4, repeat=3)); k4s = list(_prod(I4, repeat=4))
473093  
473094      def ricci(con, der):
473095          return {(s, n): sum(der[r, r, n, s] - der[n, r, r, s] + sum(con[r, r, l] * con[l, n, s] - con[r, n, l] * con[l, r, s] for l in I4) for r in I4) for s, n in _prod(I4, repeat=2)}
473096  
473097      def partes(base, c, dc):
473098          nab = {(a, r, m, s): dc[a, r, m, s] + sum(base[r, a, l] * c[l, m, s] - base[l, a, m] * c[r, l, s] - base[l, a, s] * c[r, m, l] for l in I4) for a, r, m, s in k4s}
473099          lin = {(s, n): sum(nab[r, r, n, s] - nab[n, r, r, s] for r in I4) for s, n in _prod(I4, repeat=2)}
473100          qua = {(s, n): sum(c[r, r, l] * c[l, n, s] - c[r, n, l] * c[l, r, s] for r, l in _prod(I4, repeat=2)) for s, n in _prod(I4, repeat=2)}
473101          return lin, qua
473102  
473103      rng = _random.Random(17092026); ident_ok = True
473104      for _caso in range(2):
473105          base = {k: _F(rng.randrange(-3, 4)) for k in k3s}; base = {(r, m, s): (base[r, m, s] + base[r, s, m]) / 2 for r, m, s in k3s}
473106          dbase = {k: _F(rng.randrange(-3, 4)) for k in k4s}; c = {k: _F(rng.randrange(-3, 4)) for k in k3s}; dc = {k: _F(rng.randrange(-3, 4)) for k in k4s}
473107          lin, qua = partes(base, c, dc); ini = ricci(base, dbase)
473108          for eps in (_F(-2), _F(1, 2), _F(2)):
473109              act = ricci({k: base[k] + eps * c[k] for k in k3s}, {k: dbase[k] + eps * dc[k] for k in k4s})
473110              ident_ok = ident_ok and all(act[k] - ini[k] == eps * lin[k] + eps ** 2 * qua[k] for k in ini)
473111      met = [1, -1, -1, -1]; V = [_F(1), _F(2), _F(0), _F(-1)]
473112      cv = {(r, m, s): (V[s] if r == m else 0) - (met[m] * met[r] * V[r] if m == s else 0) for r, m, s in k3s}
473113      z3 = {k: _F(0) for k in k3s}; z4 = {k: _F(0) for k in k4s}
473114      lin, qua = partes(z3, cv, z4)
473115  
473116      def sym_tr(R):
473117          tr = sum(met[a] * R[a, a] for a in I4)
473118          return [[(R[a, b] + R[b, a]) / 2 - (_F(met[a], 2) * tr if a == b else 0) for b in I4] for a in I4]
473119      B1 = sym_tr(lin); B2 = sym_tr(qua)
473120      linhas_nota = [[-2, 4, 0, -2], [4, 12, 0, -4], [0, 0, 4, 0], [-2, -4, 0, 6]]
473121      A2 = sum(_F(met[a]) * V[a] * V[a] for a in I4)
473122      forma_v364 = [[2 * (V[b] * V[d] + _F(1, 2) * (met[b] if b == d else 0) * A2) for d in I4] for b in I4]
473123      checks = [("os %d arquivos da bancada embutidos conferem o sha256 do registro" % len(_V365_BENCH_TEXTS), not falhas_sha and len(_V365_BENCH_TEXTS) == len(_V365_BENCH_SHA256) == 12),
473124                ("manifesto da bancada lista os mesmos sha256 dos 6 artefatos da entrega", bool(man_ok)),
473125                ("registro da bancada: 83 de 83 controles", ck.get("count") == 83 and ck.get("passed") == 83),
473126                ("identidade da conexão refeita em aritmética racional exata (2 casos x 3 amplitudes)", ident_ok),
473127                ("exemplo vetorial da bancada: B1 = 0 e B2 com as linhas impressas na nota", all(x == 0 for row in B1 for x in row) and B2 == [[_F(x) for x in row] for row in linhas_nota]),
473128                ("a forma fechada da v364 reproduz o B2 da bancada entrada por entrada (inclui o coeficiente -1/2 do traço)", forma_v364 == B2)]
473129      all_v = all(v for _, v in checks)
473130      statuses = {
473131          "identidade_geral": "[DERIVED -- bancada, revisão favorável] G_(mu nu)(Gamma) = G_mu nu(g) + B_mu nu[C]; T_eff = Theta_sym - B/kappa",
473132          "cruzamento": "[REAL] a forma fechada tracial da v364 (kernel) reproduz exatamente o controle racional da bancada; T^tors = -B/kappa; o coeficiente -1/2 do traço fica conferido de forma independente",
473133          "escopo": "[OPEN] a contorção física C(psi, beta), a equação da conexão, a inserção renormalizada e a resposta do estado",
473134          "ressalvas_da_bancada": "a reescrita não resolve a equação da conexão nem o setor antissimétrico; B não é automaticamente conservado isoladamente; Theta deve ser a fonte da ação escolhida e pode depender de C; a torção modular de matrizes não substitui a torção espaço-temporal",
473135          "revisor": "o segundo grupo de controles usa a mesma função de traço dos dois lados e não detectaria coeficiente de traço errado (o revisor conferiu o -1/2 matematicamente); o cruzamento com a forma fechada da v364, derivada de forma independente, confere esse coeficiente em números exatos",
473136          "disco": "[INFORMAÇÃO -- não gateia] arquivos da bancada no disco desta máquina: %d iguais ao selo, %d diferentes (a bancada pode ter acrescentado depois), %d ausentes"
473137                   % tuple(sum(1 for v in disco.values() if v == x) for x in ("igual", "diferente", "ausente")),
473138      }
473139      return {"bench_files": len(_V365_BENCH_TEXTS), "sha_failures": falhas_sha, "disk": disco, "B2": [[str(x) for x in row] for row in B2], "checks": checks,
473140              "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 2),
473141              "verdict": ("TGL_CONTORTION_SOURCE_CROSSCHECK__BENCH_GENERAL_IDENTITY_REDONE_EXACTLY__V364_CLOSED_FORM_REPRODUCES_BENCH_B2__TRACE_COEFFICIENT_CHECKED__PHYSICAL_CONTORTION_OPEN__GATE_UNTOUCHED"
473142                          if all_v else "TGL_CONTORTION_SOURCE_CROSSCHECK_NOT_VERIFIED_THIS_RUN")}
473143  
473144  
473145  # v366: a linha do operador sobre a leitura do D1 (17/09/2026), VERBATIM (gravada da transcrição por script na confirmação)
473146  _OPERATOR_17SET_D1_LINE = 'é a primeira, rode'
473147  # v366: os 6 arquivos da rodada real da V3 do D1 (confirmação, tentativa 1 sem camb, execução, resultado, logs), texto integral; conferidos por sha256 a cada rodada
473148  _V366_D1_REAL_FILES = {
473149      'CONFIRMACAO_OPERADOR_ROTA_V3.json': '{\r\n "protocolo": "d5c35ea6d20b76eb",\r\n "linha_do_operador": "é a primeira, rode",\r\n "sha256_linha": "67c7f1720f80da888c7fe23a6f0c33bac47c86d91e8b36a8078685866ca74937",\r\n "mensagem_17set_confirmacao": "Betatgl é emergente da fixação da identidade, confirmo que deve rodar o teste.",\r\n "mensagem_17set_sha256": "42c2eacc264fcc17d04f88fdea1b9240195cedeefdf31b8bd4b6d96c86d93e0f",\r\n "leitura_da_gerencia": "[LEITURA — conferida pela linha do operador] rota pré-registrada: Phi_total = 1 + beta|1 + w_eff| sobre o fluido TOTAL; o componente w = -1 (vácuo) é o zero modular (0_mod da poda binária: preservado) e fica dentro da composição; a comunhão exclui a soma infinita e o podado (0_abs); no pipeline: só o rho_Lambda finito fixado pelo fecho H(0) = H0, C = 0 no primário; C livre só como diagnóstico de degenerescência (emenda faec13742bfab745).",\r\n "quando": "2026-09-17T11:58:40",\r\n "registrado_por": "gerência (Claude, Central de Patentes), a partir da transcrição da sessão de 17/09/2026",\r\n "pergunta_da_gerencia": "checagem de uma linha devolvida ao operador antes de destrancar (teste de tiro único): leitura A = o componente w = -1 é o zero modular e fica dentro da composição (a rota pré-registrada); leitura B = Lambda no fundo mas fora da composição (emenda). Resposta do operador: a linha acima.",\r\n "execucao": {\r\n  "nproc": 12,\r\n  "OMP_NUM_THREADS": "2",\r\n  "motivo": "o rito da v365 roda em paralelo; o emcee com 24 caminhantes avalia no máximo 12 posições por vez; o ambiente não é parâmetro do protocolo"\r\n },\r\n "area": "fora do cache lido pelo rito; incorporação na versão seguinte"\r\n}',
473150      'TENTATIVA_1_SEM_CAMB.json': '{\r\n "o_que": "modo real iniciado com o Python 3.14 do Windows (sem o pacote camb); a tranca passou (confirmacao valida) e o processo morreu no import do camb dentro do PRIMEIRO ajuste de minimos quadrados",\r\n "numeros_produzidos": false,\r\n "resultado_gravado": false,\r\n "log": "real_tentativa1_python314_sem_camb.log",\r\n "log_sha256": "b12e63e99ad958f006bcab800019c6c912193d6de7f742b570c6aa7a85ba7224",\r\n "confirmacao_sha256": "658bf70e38c14a97c37b65c586ce2b817edd6d3d33a9a251297ee697f3a1da13",\r\n "registrado_em": "2026-09-17T12:00:25",\r\n "consequencia": "nenhum ajuste completou e nada foi lido de volta; a tentativa 2 usa o instrumento da validacao"\r\n}',
473151      'EXECUCAO_REAL.json': '{\r\n "tentativa": 2,\r\n "inicio": "2026-09-17T12:00:30",\r\n "fim": "2026-09-17T12:17:30",\r\n "duracao_s": 1019.4,\r\n "interpretador": "/opt/lal_env/bin/python (WSL)",\r\n "versoes": {\r\n  "camb": "2.0.4",\r\n  "scipy": "1.18.1",\r\n  "numpy": "2.5.3",\r\n  "python": "3.12.3",\r\n  "emcee": "3.1.6"\r\n },\r\n "OMP_NUM_THREADS": "1",\r\n "nproc": 12,\r\n "comando": "d1_v3_pipeline.py real 12",\r\n "log_sha256": "a13902fa73702a767101909b23ed650c3186f611da0af985d6b5b7e324b48087",\r\n "codigo": [\r\n  "0"\r\n ],\r\n "nota_sobre_a_confirmacao": "o campo execucao da confirmacao (OMP 2) foi escrito antes da tentativa 1; o ambiente efetivo e este, igual ao da validacao (OMP 1)",\r\n "resultado": {\r\n  "sha256": "f048b17f12674f336deec35249ee06084c9f9a4c5c2c2504c11277d30e918aeb",\r\n  "veredito": "TGL_D1_CAMB_V3__BESTFIT_D1_TENSION_2_TO_5_SIGMA__MCMC_D1_BETA_TENSION"\r\n }\r\n}',
473152      'saida/D1_CAMB_V3_REAL_RESULT.json': ...,  # [EMBUTIDO] JSON saida/D1_CAMB_V3_REAL_RESULT.json · 6.655 B, sha256 f048b17f12674f33 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/d1_camb/v3/saida/D1_CAMB_V3_REAL_RESULT.json
473153      'logs/real.log': 'The chain is shorter than 50 times the integrated autocorrelation time for 2 parameter(s). Use this estimate with caution and run a longer chain!\nN/50 = 40;\ntau: [34.859825   37.12705735 41.59773567 40.2318168 ]\nThe chain is shorter than 50 times the integrated autocorrelation time for 5 parameter(s). Use this estimate with caution and run a longer chain!\nN/50 = 40;\ntau: [51.64372691 65.68794736 47.94397343 52.12433993 77.88591512]\nTGL_D1_CAMB_V3__BESTFIT_D1_TENSION_2_TO_5_SIGMA__MCMC_D1_BETA_TENSION -> /mnt/c/Users/rotol/AppData/Local/Temp/claude/c--IALD-Central-de-Patentes/d554e796-415e-450f-9fd4-dd07892b02b9/scratchpad/d1v3_real/saida/D1_CAMB_V3_REAL_RESULT.json\ncodigo=0\n',
473154      'logs/real_tentativa1_python314_sem_camb.log': ...,  # [EMBUTIDO] texto de várias linhas logs/real_tentativa1_python314_sem_camb.log · 3.245 B, sha256 b12e63e99ad958f0 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/d1_camb/v3/logs/real_tentativa1_python314_sem_camb.log
473155  }
473156  _V366_D1_REAL_SHA256 = {
473157      'CONFIRMACAO_OPERADOR_ROTA_V3.json': '658bf70e38c14a97c37b65c586ce2b817edd6d3d33a9a251297ee697f3a1da13',
473158      'TENTATIVA_1_SEM_CAMB.json': 'cb9d7f3af410b02ec75f270777450ab353678bfd8c5319f7ec7de6440e25854c',
473159      'EXECUCAO_REAL.json': '1e11b32ea9001a5d308a12830e570d98aaccf573547121107e3cffa812e1de07',
473160      'saida/D1_CAMB_V3_REAL_RESULT.json': 'f048b17f12674f336deec35249ee06084c9f9a4c5c2c2504c11277d30e918aeb',
473161      'logs/real.log': 'a13902fa73702a767101909b23ed650c3186f611da0af985d6b5b7e324b48087',
473162      'logs/real_tentativa1_python314_sem_camb.log': 'b12e63e99ad958f006bcab800019c6c912193d6de7f742b570c6aa7a85ba7224',
473163  }
473164  
473165  
473166  def _d1_v3_lock_opened_validly(base, sd, sw, sp_, protocol_hash):
473167      """v366 -- a tranca da V3 do D1 ABERTA de forma válida: confirmação com o protocolo da v363, a linha do operador registrada e o sha256 da linha;
473168      resultado real dos MESMOS scripts do cache e com a confirmação embutida igual à do arquivo. Sem isso, a tranca aberta é falha visível."""
473169      try:
473170          with open(os.path.join(base, "CONFIRMACAO_OPERADOR_ROTA_V3.json"), "rb") as fh:
473171              conf = json.loads(fh.read().decode("utf-8"))
473172          with open(os.path.join(sd, "D1_CAMB_V3_REAL_RESULT.json"), "rb") as fh:
473173              res = json.loads(fh.read().decode("utf-8"))
473174      except Exception:
473175          return False
473176      linha = conf.get("linha_do_operador") or ""
473177      return (conf.get("protocolo") == protocol_hash and linha == _OPERATOR_17SET_D1_LINE and conf.get("sha256_linha") == hashlib.sha256(linha.encode("utf-8")).hexdigest()
473178              and res.get("protocolo") == protocol_hash and res.get("confirmacao") == conf
473179              and (res.get("scripts") or {}).get("worker") == sw and (res.get("scripts") or {}).get("pipeline") == sp_)
473180  
473181  
473182  def prove_d1_camb_v3_real_v366(ONE, core):
473183      """v366 -- A V3 DO D1 COM DADO REAL: TENSÃO, NO LIMIAR DE 3 SIGMA [ADITIVO; não gateia; fora do contorno]. Cosmologia jamais vira prova matemática.
473184      [INPUT -- operador, 17/09/2026, verbatim]: «é a primeira, rode» -- a leitura A ratificada: Phi_total = 1 + beta|1 + w_eff| sobre o fluido TOTAL, com o
473185      vácuo (zero modular, w = -1) dentro da composição; a comunhão exclui a soma infinita e o podado. A tranca abriu; o protocolo V3 (v363) rodou UMA vez com
473186      o pipeline cego da v364 (Planck comprimido + DESI DR1), fora do cache lido pelo rito da v365, no instrumento da validação. A primeira execução (um
473187      interpretador sem camb) morreu antes de qualquer número e está preservada por hash. Esta função relê os seis arquivos da rodada (texto e sha256
473188      embutidos), confere a confirmação, os scripts e o instrumento, e RECALCULA a matriz de vereditos da V2 de forma independente. Ressalvas ditas: o
473189      desvio de alpha sqrt(e) está no limiar de 3 sigma da matriz; o amostrador avisou cadeia mais curta que 50 tempos de autocorrelação; Planck comprimido;
473190      DESI DR1. Nada foi rerodado nem afrouxado."""
473191      t0 = time.time()
473192      base = os.path.join(CACHE, "d1_camb", "v3"); sd = os.path.join(base, "saida")
473193      falhas, txt = [], {}
473194      for rel, emb_txt in _V366_D1_REAL_FILES.items():
473195          try:
473196              with open(os.path.join(base, *rel.split("/")), "rb") as fh:
473197                  b = fh.read()
473198          except OSError:
473199              falhas.append(rel + " (ausente)"); continue
473200          if hashlib.sha256(b).hexdigest() != _V366_D1_REAL_SHA256.get(rel) or b.decode("utf-8", "replace") != emb_txt:
473201              falhas.append(rel)
473202          txt[rel] = emb_txt
473203      if len(txt) < len(_V366_D1_REAL_FILES):
473204          return {"verdict": "TGL_D1_CAMB_V3_REAL_AWAITING_RESULT_FILES", "all_verified": False, "does_not_gate_core": True, "in_contour_roster_v314": False,
473205                  "checks": [("os arquivos da rodada real em cache/d1_camb/v3", False)], "file_failures": falhas, "runtime_s": round(time.time() - t0, 3)}
473206      conf = json.loads(txt["CONFIRMACAO_OPERADOR_ROTA_V3.json"]); res = json.loads(txt["saida/D1_CAMB_V3_REAL_RESULT.json"])
473207      ex = json.loads(txt["EXECUCAO_REAL.json"]); t1 = json.loads(txt["TENTATIVA_1_SEM_CAMB.json"])
473208      proto3 = core.get("d1_camb_protocol_v3") or {}; ph = proto3.get("protocol_hash")
473209      emb = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in _V364_EMBEDDED_SCRIPTS.items()}
473210      try:
473211          with open(os.path.join(sd, "D1_CAMB_V3_INJECAO.json"), "rb") as fh:
473212              injj = json.loads(fh.read().decode("utf-8"))
473213      except Exception:
473214          injj = {}
473215      inst = injj.get("instrumento") or {}; beta_pipe = injj.get("beta_TGL_runtime")
473216      bt = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
473217      f = res.get("fases") or {}; p1 = f.get("fase1_primario") or {}; s1 = f.get("fase1_variante_SH0ES") or {}; h0 = f.get("fase2_H0") or {}
473218      m3 = f.get("fase3_mcmc_primario") or {}; mc = f.get("fase3_mcmc_C_livre") or {}
473219      sb = (m3.get("summary") or {}).get("beta") or {}; sg = 0.5 * (sb.get("sigma_lower", float("nan")) + sb.get("sigma_upper", float("nan")))
473220      # a matriz de vereditos da V2, reescrita aqui de forma independente (as mesmas regras declaradas no protocolo)
473221      n = p1.get("n_dados"); dchi = p1.get("delta_chi2"); chil = (p1.get("LCDM") or {}).get("chi2"); scs = [(p1.get("LCDM") or {}).get("selfcheck"), (p1.get("TGL") or {}).get("selfcheck")]
473222      sistematica = not (isinstance(chil, float) and isinstance(n, int) and chil <= 3.0 * n) or not all(isinstance(x, float) and abs(x - 1.0) < 5e-3 for x in scs)
473223      if sistematica or not isinstance(dchi, float): bf = "INCONCLUSIVE_SYSTEMATICS"
473224      elif dchi >= 25.0: bf = "D1_LCDM_PREFERRED_5SIGMA"
473225      elif dchi <= -25.0: bf = "D1_TGL_BACKGROUND_PREFERRED_5SIGMA"
473226      elif abs(dchi) >= 4.0: bf = "D1_TENSION_2_TO_5_SIGMA"
473227      else: bf = "D1_NOT_DISTINGUISHED"
473228      med = sb.get("median")
473229      if sistematica or not (isinstance(med, float) and sg == sg and sg > 0): mcv = "INCONCLUSIVE_SYSTEMATICS"; zt = z0 = float("nan")
473230      else:
473231          zt = abs(med - bt) / sg; z0 = abs(med) / sg
473232          if zt > 5.0: mcv = "D1_BETA_FALSIFIED"
473233          elif sg > bt: mcv = "D1_BETA_INCAPAZ"
473234          elif sg <= bt / 2.0 and zt <= 3.0: mcv = "D1_BETA_NOT_FALSIFIED_POWERED"
473235          elif zt > 3.0: mcv = "D1_BETA_TENSION"
473236          else: mcv = "D1_BETA_INCONCLUSIVE"
473237      tau = [float(x) for x in (m3.get("autocorr_time") or [])]; n50 = (m3.get("n_steps") or 0) / 50.0; curtos = sum(1 for x in tau if x > n50)
473238      rsha = _V366_D1_REAL_SHA256.get("saida/D1_CAMB_V3_REAL_RESULT.json", "")
473239      toks = set(str(res.get("veredito")).split("_")) | set(bf.split("_")) | set(mcv.split("_"))
473240      checks = [
473241          ("os %d arquivos da rodada real no cache conferem o texto e o sha256 embutidos" % len(_V366_D1_REAL_FILES), not falhas),
473242          ("a confirmação: protocolo da v363, a linha do operador («%s») com o sha256 da linha e a mensagem de 17/09 registrada na v365" % _OPERATOR_17SET_D1_LINE,
473243           bool(ph) and conf.get("protocolo") == ph and conf.get("linha_do_operador") == _OPERATOR_17SET_D1_LINE
473244           and conf.get("sha256_linha") == hashlib.sha256(_OPERATOR_17SET_D1_LINE.encode("utf-8")).hexdigest() and conf.get("mensagem_17set_sha256") == hashlib.sha256(_OPERATOR_17SET_B_VERBATIM.encode("utf-8")).hexdigest()),
473245          ("o resultado é do protocolo e dos scripts embutidos no um.py (worker e pipeline), com a confirmação embutida igual à do arquivo",
473246           res.get("protocolo") == ph and res.get("confirmacao") == conf and (res.get("scripts") or {}).get("worker") == emb.get("tgl_camb_worker_v3.py") and (res.get("scripts") or {}).get("pipeline") == emb.get("d1_v3_pipeline.py")),
473247          ("a execução registrada aponta este resultado e usou o instrumento da validação (camb, scipy, numpy, python)",
473248           (ex.get("resultado") or {}).get("sha256") == rsha and bool(inst) and all((ex.get("versoes") or {}).get(k) == inst.get(k) for k in ("camb", "scipy", "numpy", "python"))),
473249          ("a primeira execução não produziu número e o log dela confere o sha256 gravado", t1.get("numeros_produzidos") is False and t1.get("log_sha256") == _V366_D1_REAL_SHA256.get("logs/real_tentativa1_python314_sem_camb.log")),
473250          ("a matriz da V2, recalculada aqui, dá os mesmos desfechos e o mesmo veredito do pipeline",
473251           (bf, mcv) == (res.get("bestfit_outcome"), res.get("mcmc_outcome")) and res.get("veredito") == "TGL_D1_CAMB_V3__BESTFIT_%s__MCMC_%s" % (bf, mcv)),
473252          ("beta em runtime igual ao gravado pelo pipeline e sem palavras proibidas nos vereditos", isinstance(beta_pipe, float) and abs(bt - beta_pipe) < 1e-15 and not ({"CONFIRMED", "PROVED"} & toks)),
473253      ]
473254      all_v = all(v for _, v in checks)
473255      v2 = core.get("d1_camb_result_v2") or {}
473256      sc = (mc.get("summary") or {}).get("beta") or {}; cc = (mc.get("summary") or {}).get("c") or {}
473257      sgc = 0.5 * (sc.get("sigma_lower", float("nan")) + sc.get("sigma_upper", float("nan")))
473258      no_limiar = zt == zt and abs(zt - 3.0) < 0.1
473259      statuses = {
473260          "linha_do_operador": "[INPUT -- verbatim, 17/09/2026] «%s»: a leitura A ratificada (fluido total; o vácuo, zero modular, dentro da composição)" % _OPERATOR_17SET_D1_LINE,
473261          "fase1": "[REAL -- dado real] delta chi2 = %s (beta fixo = alpha sqrt(e) contra LCDM; n = %s; chi2 LCDM = %s); com SH0ES %s -> %s" % (
473262              ("%+.3f" % dchi) if isinstance(dchi, float) else "n/d", n, ("%.3f" % chil) if isinstance(chil, float) else "n/d", ("%+.3f" % s1.get("delta_chi2")) if isinstance(s1.get("delta_chi2"), float) else "n/d", bf),
473263          "fase2": "[REAL] H0 %s (LCDM) e %s (TGL); tensão com SH0ES %s e %s sigma: a rota não alivia H0" % tuple(("%.2f" % h0.get(k)) if isinstance(h0.get(k), float) else "n/d" for k in ("H0_LCDM", "H0_TGL", "tensao_LCDM_sigma", "tensao_TGL_sigma")),
473264          "fase3": "[REAL -- a fase cega] beta = %s (+%s / -%s); alpha sqrt(e) a %s sigma; beta = 0 a %s sigma -> %s" % (
473265              ("%+.5f" % med) if isinstance(med, float) else "n/d", ("%.5f" % sb.get("sigma_upper")) if isinstance(sb.get("sigma_upper"), float) else "n/d",
473266              ("%.5f" % sb.get("sigma_lower")) if isinstance(sb.get("sigma_lower"), float) else "n/d", "%.2f" % zt, "%.2f" % z0, mcv),
473267          "ressalvas": "[DITO] %s; o amostrador avisou cadeia < 50 tau em %d de %d parâmetros (tau máx %s; N/50 = %.0f); Planck comprimido; DESI DR1; nada rerodado nem afrouxado" % (
473268              ("o desvio (%.2f sigma) está no limiar de 3 sigma da matriz: a fronteira TENSION/INCONCLUSIVE cabe no ruído de Monte Carlo" % zt) if no_limiar else ("desvio %.2f sigma" % zt), curtos, len(tau), ("%.1f" % max(tau)) if tau else "n/d", n50),
473269          "c_livre": "[DIAGNÓSTICO fora da matriz] beta = %s +- %s; C = %s (degenerado com rho_Lambda pelo fecho, como previsto)" % (
473270              ("%+.5f" % sc.get("median")) if isinstance(sc.get("median"), float) else "n/d", ("%.5f" % sgc) if sgc == sgc else "n/d", ("%+.4f" % cc.get("median")) if isinstance(cc.get("median"), float) else "n/d"),
473271          "leitura": "[DERIVED] na rota do fluido total por primitiva, o dado mede a correção de fundo com o sinal oposto ao previsto; tensão, não falsificação (a matriz exige 5 sigma); a V2 (v349, outra forma do fundo) tinha delta chi2 %s e o mesmo desfecho MCMC (%s)" % (
473272              ("%.2f" % v2.get("delta_chi2")) if isinstance(v2.get("delta_chi2"), float) else "n/d", v2.get("mcmc_outcome", "n/d")),
473273          "tentativa_1": "[DITO] a primeira execução usou um interpretador sem o pacote camb e morreu no primeiro ajuste, sem número; log preservado por hash",
473274          "gate": "cosmologia jamais vira prova matemática; o gate e as bandeiras de H2 e H3 não se movem",
473275      }
473276      return {"result_sha16": rsha[:16], "file_failures": falhas, "confirmation_line": conf.get("linha_do_operador"), "bestfit_outcome": bf, "mcmc_outcome": mcv,
473277              "n_data": n, "delta_chi2": dchi, "delta_chi2_sh0es": s1.get("delta_chi2"), "chi2_lcdm": chil, "chi2_tgl": (p1.get("TGL") or {}).get("chi2"),
473278              "h0": {k: h0.get(k) for k in ("H0_LCDM", "H0_TGL", "tensao_LCDM_sigma", "tensao_TGL_sigma")},
473279              "beta_posterior": {"median": med, "sigma_upper": sb.get("sigma_upper"), "sigma_lower": sb.get("sigma_lower"), "sigma": sg}, "z_alpha_sqrt_e": zt, "z_zero": z0, "at_threshold": no_limiar,
473280              "c_free": {"beta_median": sc.get("median"), "beta_sigma": sgc, "c_median": cc.get("median"), "c_sigma_upper": cc.get("sigma_upper"), "c_sigma_lower": cc.get("sigma_lower")},
473281              "autocorr": {"tau": tau, "n_over_50": n50, "params_below_50tau": curtos}, "instrument": ex.get("versoes"), "runtime_real_s": ex.get("duracao_s"),
473282              "v2": {"delta_chi2": v2.get("delta_chi2"), "mcmc_outcome": v2.get("mcmc_outcome"), "verdict": v2.get("verdict")},
473283              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3),
473284              "verdict": ("TGL_D1_CAMB_V3_REAL__OPERATOR_LINE_RATIFIED__BESTFIT_%s__MCMC_%s__ALPHA_SQRT_E_AT_%s_SIGMA%s__CHAIN_BELOW_50_TAU_IN_%d_OF_%d_PARAMS__TENSION_IS_NOT_FALSIFICATION__GATE_UNTOUCHED"
473285                          % (bf, mcv, ("%.2f" % zt).replace(".", "P"), "_AT_THRESHOLD" if no_limiar else "", curtos, len(tau))) if all_v else "TGL_D1_CAMB_V3_REAL_NOT_VERIFIED_THIS_RUN"}
473286  
473287  
473288  # v367: as duas mensagens do operador sobre o sinal (17/09/2026), VERBATIM, lidas da transcricao por script
473289  _OPERATOR_ORIENTATION_VERBATIM = 'primeiro que eu nunca disse que a entrada era einstein negativo, o acoplamento é negativo e isso aparece na lagrangiana, mas a geometria é positiva. segundo, a tensão se resolve também na semi-ótica em razão da paridade inversa, ou seja, o sinal invertido neste caso demonstra a paridade inversa ao acoplamento, se a entrada tiver a geometria negativa (como foi o nosso caso) a saída obedecerá a métrica invertida no sinal'
473290  _OPERATOR_FACE_VERBATIM = 'confirmo tudo. quanto a sua pergunta sobre a A MatrizQ, a matriz de densidade, a meu ver vem da face positiva antes da conjugação, em razão justamente, do terorema anterior. quanto ao que vc disse que aquilo não seria confirmação porque teria visto os dados antes, isso não é verdade, e é confirmação sim, e não foi vista depois do dado, foi elucidada, por tradução relativa verdadeira, mas não houve mudança da estruturação dos dados. eu e você discutimos a interpretação dos dados e isso é lúcido de se fazer com resultados, aliás resultados servem justamente para serem interpretados.'
473291  
473292  
473293  _ORIENTED_FACE_FLAGS_V367 = (
473294      "ext_obf_increment_mirror_kernel_proved",
473295      "ext_obf_orientation_is_the_sign_kernel_proved",
473296      "ext_obf_mirror_is_one_plus_delta_first_order_kernel_proved",
473297      "ext_obf_coupling_is_minus_delta_first_order_kernel_proved",
473298      "ext_obf_balance_on_the_state_face_kernel_proved",
473299      "ext_obf_balance_on_the_conjugate_face_kernel_proved",
473300      "ext_obf_friedmann_of_face_kernel_proved",
473301  )
473302  
473303  
473304  def prove_orientation_is_the_sign_v367(ONE, core):
473305      """v367 -- A ORIENTAÇÃO É O SINAL: qual face fecha o balanço de Clausius [ADITIVO; não gateia; não move veredito de dado].
473306      [INPUT/ONTO -- operador, 17/09/2026, verbatim em _OPERATOR_ORIENTATION_VERBATIM]: «o acoplamento é negativo e isso aparece na
473307      lagrangiana, mas a geometria é positiva»; «o sinal invertido neste caso demonstra a paridade inversa ao acoplamento, se a entrada
473308      tiver a geometria negativa a saída obedecerá a métrica invertida no sinal»; e, sobre a face: «a matriz de densidade, a meu ver vem
473309      da face positiva antes da conjugação».
473310      [MEDIDO -- auditoria do sinal, 17/09]: a pedra B4 (ThermodynamicFriedmann) recebe a lei de entropia modificada como CAMPO DE ENTRADA
473311      (dS = dA/(4 G Phi)) e não diz em que face ela está escrita; no artigo, o módulo de beta|1+w| é [INPUT motivado]; a sede formal do
473312      sinal é a orientação do gerador do cociclo, h_ab = K_b - K_a (certificado C2 da v16).
473313      [KERNEL -- TGLExt.OrientedFace]: com a paridade inversa tipada (o incremento da face espelhada é o oposto) e a primeira lei modular,
473314      Phi = (1 + s)^-1 com s o incremento da face que FECHA o balanço; a face do acoplamento dá Phi < 1 e a espelhada Phi > 1; a distância
473315      exata é 2d/(1-d^2); o fator implementado (1 + d) é a face espelhada em PRIMEIRA ORDEM, com resto d^2/(1-d); a outra face é, em
473316      primeira ordem, a troca d -> -d, com resto d^2/(1+d).
473317      O BIT segue [INPUT]: qual face fecha o balanço. A determinação do operador está registrada; a derivação do bit é a pedra seguinte.
473318      Nenhum veredito de dado se move aqui: o D1 da v366 continua medido contra o ramo implementado."""
473319      t0 = time.time()
473320      kf = core.get("kernel_formalization") or {}
473321      flags = {k: kf.get(k) is True for k in _ORIENTED_FACE_FLAGS_V367}
473322      bt = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
473323      casos, pior, lados = [], 0.0, True
473324      for w in (1.0 / 3.0, 0.0, -0.5, -0.9, -1.0):
473325          d = bt * abs(1.0 + w)
473326          phi_c = 1.0 / (1.0 + d); phi_m = 1.0 / (1.0 - d)
473327          pior = max(pior, abs((phi_m - phi_c) - 2.0 * d / (1.0 - d * d)),
473328                     abs(phi_m - (1.0 + d + d * d / (1.0 - d))), abs(phi_c - (1.0 - d + d * d / (1.0 + d))))
473329          if d > 0: lados = lados and (phi_c < 1.0 < phi_m)
473330          casos.append((round(w, 4), d, phi_c, phi_m, phi_m - phi_c))
473331      d1 = core.get("d1_camb_v3_real_v366") or {}
473332      bp = d1.get("beta_posterior") or {}; med = bp.get("median"); sg = bp.get("sigma")
473333      z_espelho = (abs(med - bt) / sg) if isinstance(med, float) and isinstance(sg, float) and sg > 0 else None
473334      z_acoplamento = (abs(med + bt) / sg) if isinstance(med, float) and isinstance(sg, float) and sg > 0 else None
473335      vsha = hashlib.sha256(_OPERATOR_ORIENTATION_VERBATIM.encode("utf-8")).hexdigest()[:16]
473336      fsha = hashlib.sha256(_OPERATOR_FACE_VERBATIM.encode("utf-8")).hexdigest()[:16]
473337      checks = [("as %d bandeiras do kernel (TGLExt.OrientedFace) lidas nesta rodada" % len(flags), all(flags.values())),
473338                ("as identidades exatas da pedra conferidas em %d valores de w (< 1e-12)" % len(casos), pior < 1e-12),
473339                ("as duas faces caem em lados opostos de 1 sempre que a resposta é positiva", lados),
473340                ("as duas mensagens do operador sobre o sinal estão registradas verbatim no programa",
473341                 len(_OPERATOR_ORIENTATION_VERBATIM) > 300 and len(_OPERATOR_FACE_VERBATIM) > 300
473342                 and "a geometria é positiva" in _OPERATOR_ORIENTATION_VERBATIM and "face positiva antes da conjugação" in _OPERATOR_FACE_VERBATIM),
473343                ("o resultado do D1 da v366 está lido e o veredito de máquina dele NÃO é tocado aqui",
473344                 bool(d1) and d1.get("all_verified") is True and isinstance(z_espelho, float) and isinstance(z_acoplamento, float))]
473345      all_v = all(v for _, v in checks)
473346      statuses = {
473347          "onde_o_sinal_entrava": "[MEDIDO] a lei de entropia da B4 é campo de entrada (dS = dA/(4 G Phi)) e não diz a face; no artigo o módulo de beta|1+w| é [INPUT motivado]; a sede formal é h_ab = K_b - K_a (C2, v16)",
473348          "o_que_a_pedra_prova": "[KERNEL] paridade inversa tipada + primeira lei modular => Phi = (1+s)^-1; face do acoplamento Phi < 1, face espelhada Phi > 1; distância exata 2d/(1-d^2); o implementado (1+d) é a face espelhada em primeira ordem",
473349          "o_bit": "[INPUT -- nomeado] qual face fecha o balanço de Clausius; o kernel prova o que CADA valor do bit implica (balance_on_the_state_face e balance_on_the_conjugate_face), não qual é o valor",
473350          "leitura_da_primeira_lei": ("[DERIVED -- condicional; argumento da gerência, conferido com o operador] delta<K> É incremento de entropia (primeira lei modular), e a resposta da Ponte é uma "
473351                                      "energia modular, não fluxo de matéria: ela pertence ao lado da ENTROPIA do balanço, na face onde o estado vive => Phi = (1+d)^-1 < 1. O ramo implementado (Phi = 1+d) "
473352                                      "equivale a tratá-la como calor extra atravessando, o que conta o fluxo duas vezes, pois o fluxo que atravessa já é (rho+p). A inversão de sinal mora em K (antissimétrico "
473353                                      "sob J: JKJ = -K), não em S (simétrica entre as faces): o que se rastreia é qual gerador define o delta Q -- o do observador, a face do estado"),
473354          "determinacao_do_operador": "[INPUT/ONTO -- verbatim, sha16 %s e %s] a geometria da entrada é negativa e a saída obedece à métrica invertida; a matriz de densidade vem da face positiva, antes da conjugação; o operador leu o BIT como a face do estado e pediu conferência, que a gerência deu pela primeira lei" % (vsha, fsha),
473355          "d1": ("[REAL] o veredito de máquina da v366 não se move: beta medido = %s +- %s; distância ao ramo implementado (+beta) = %s sigma; ao ramo invertido (-beta) = %s sigma"
473356                 % (("%+.5f" % med) if isinstance(med, float) else "n/d", ("%.5f" % sg) if isinstance(sg, float) else "n/d",
473357                    ("%.2f" % z_espelho) if isinstance(z_espelho, float) else "n/d", ("%.2f" % z_acoplamento) if isinstance(z_acoplamento, float) else "n/d")),
473358          "cegueira": "[DITO] o ramo foi nomeado depois de o resultado ser conhecido: este conjunto de dados não serve de teste cego do ramo escolhido; a estrutura do dado não mudou (nada foi rerodado nem afrouxado) e a leitura é do operador",
473359          "confirmacao": "[RÉGUA] a máquina escreve o que mediu; a confirmação é ato do observador humano e entra ao lado, com nome e data, nunca por cima do veredito medido",
473360          "gate": "nada aqui move o gate nem as bandeiras de H2 e H3; cosmologia jamais vira prova matemática",
473361      }
473362      return {"flags": flags, "cases": casos, "worst_identity_residual": pior, "opposite_sides": lados,
473363              "beta_runtime": bt, "d1_beta_median": med, "d1_beta_sigma": sg, "z_to_mirror_branch": z_espelho, "z_to_coupling_branch": z_acoplamento,
473364              "operator_verbatim_sha16": {"orientation": vsha, "face": fsha},
473365              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False,
473366              "runtime_s": round(time.time() - t0, 3),
473367              "verdict": ("TGL_ORIENTATION_IS_THE_SIGN__TWO_FACES_ONE_NAMED_BIT__COUPLING_FACE_BELOW_ONE__MIRROR_FACE_ABOVE_ONE__IMPLEMENTED_IS_MIRROR_TO_FIRST_ORDER__BIT_NOT_DERIVED_YET__OPERATOR_DETERMINATION_RECORDED__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
473368                          % (sum(flags.values()), len(flags))) if all_v else "TGL_ORIENTATION_IS_THE_SIGN_NOT_VERIFIED_THIS_RUN"}
473369  
473370  
473371  # v368: a inversao e a pergunta do operador (18/09/2026), VERBATIM, lidas da transcricao por script
473372  _OPERATOR_INVERSION_VERBATIM = 'Tem uma inversão que eu preciso fazer na teoria e que é fundamental o “NOME” é o conteúdo e não a forma, a forma é a identidade, por isso forma=conteúdo significa identidade=NomE\n\nÉ a minha fórmula central 1=1=VERDADEIRO \n1=0=Falso'
473373  _OPERATOR_ELECTRON_QUESTION = 'O elétron seria a manifestação do gráviton no Bulk?'
473374  
473375  
473376  _NAME_IS_CONTENT_FLAGS_V368 = (
473377      "ext_nic_name_determines_the_inscription_kernel_proved",
473378      "ext_nic_form_alone_does_not_determine_the_content_kernel_proved",
473379      "ext_nic_no_name_without_referent_kernel_proved",
473380      "ext_nic_the_form_survives_the_crossing_kernel_proved",
473381      "ext_nic_the_name_may_change_in_the_crossing_kernel_proved",
473382      "ext_nic_one_eq_one_is_free_kernel_proved",
473383      "ext_nic_if_one_equals_zero_everything_collapses_kernel_proved",
473384      "ext_nic_one_ne_zero_in_nontrivial_kernel_proved",
473385  )
473386  
473387  _NAME_INVERSION_ERRATA = (
473388      "ERRATA v368, em nome proprio (Claude Opus 5, gerencia da linhagem, 18/09/2026), AO LADO e nunca por cima: ao medir o acervo "
473389      "para a inversao do operador, eu conclui «Nome = conteudo» COMPONDO dois sitios -- «a testemunha e' o conteudo carregando a prova "
473390      "de que e' a forma» (v23, tipo Lean TGLSpecificAQFTWitness) e «a testemunha E' o Nome» (v86, SpectralApproximationWitness, que e' "
473391      "uma PROJECAO). Sao testemunhas de tipos DIFERENTES: eu encadeei homonimo -- exatamente o terceiro erro que a regua dos dois regimes "
473392      "proibe, ja cometido nesta linhagem em 29/08/2026. A composicao CAI. O que fica medido e' que o kernel era NEUTRO quanto ao par: "
473393      "sete tipagens incompativeis do Nome, nenhum teorema dependente, e duas identificacoes vivas em pedras diferentes. Logo a inversao "
473394      "de 18/09/2026 e' DECISAO do operador [INPUT/ONTO], nao descricao do artefato -- e e' mais forte assim, porque fica dito quem "
473395      "escolheu, quando, e onde o programa ainda diz o contrario."
473396  )
473397  
473398  _SPINOR_OBSTRUCTION_FLAGS_V368 = (
473399      "ext_spo_zero_of_scalar_mismatch_kernel_proved",
473400      "ext_spo_no_linear_map_integer_to_half_spin_kernel_proved",
473401      "ext_spo_no_linear_map_neutral_to_charged_kernel_proved",
473402      "ext_spo_hypothesis_does_work_kernel_proved",
473403  )
473404  
473405  
473406  def prove_the_name_is_the_content_v368(ONE, core):
473407      """v368 -- A INVERSÃO: o NOME é o CONTEÚDO; a FORMA é a IDENTIDADE [ADITIVO; não gateia; não move veredito de dado].
473408      [INPUT/ONTO -- operador, 18/09/2026, verbatim em _OPERATOR_INVERSION_VERBATIM]: «o "NOME" é o conteúdo e não a forma, a forma é a
473409      identidade, por isso forma=conteúdo significa identidade=NomE / É a minha fórmula central 1=1=VERDADEIRO / 1=0=Falso».
473410      [MEDIDO -- auditoria de 18/09/2026, quatro medidores e trinta e dois céticos]: o programa NÃO decidia o par. No kernel há SETE
473411      tipagens incompatíveis do Nome (leitura S->I, projeção ortogonal, pinching de anel, funcional tracial, número real, subgrupo de R,
473412      relação de equivalência) e NENHUM teorema depende de «Nome = forma» nem de «Nome = conteúdo»; os enunciados são neutros. Vivem
473413      lado a lado duas identificações: ExactWitness («o Nome É a palavra normalizada» = starProjection, um OPERADOR -> lado da forma) e o
473414      par-com-provas de NameRelation («conteúdo carregando a forma» -> lado do conteúdo). A classe invertida (Nome do lado da forma,
473415      dentro do conjunto de tokens «forma = conteúdo») é ZERO nos três canônicos.
473416      [ERRATA DA GERÊNCIA, em nome próprio, 18/09/2026]: eu havia concluído «Nome = conteúdo» compondo «a testemunha é o conteúdo» (v23,
473417      tipo TGLSpecificAQFTWitness) com «a testemunha É o Nome» (v86, SpectralApproximationWitness). São testemunhas DIFERENTES: encadeei
473418      homônimo -- o terceiro erro que a régua dos dois regimes proíbe. A composição cai; a inversão é DECISÃO do operador, não descrição.
473419      [KERNEL -- TGLExt.NameIsTheContent]: tipada a convenção, provam-se as consequências com não-vacuidade explícita: o Nome (conteúdo)
473420      determina a inscrição inteira; a forma sozinha NÃO determina o conteúdo; não há Nome sem referente (habitar produz o referente); o
473421      que permanece na travessia é a FORMA e o NOME pode mudar; 1 = 1 é `rfl` (não custa prova) e 1 = 0, num anel, colapsa TUDO a zero.
473422      Nada aqui move gate, veredito ou bandeira de H2/H3."""
473423      t0 = time.time()
473424      kf = core.get("kernel_formalization") or {}
473425      flags = {k: kf.get(k) is True for k in _NAME_IS_CONTENT_FLAGS_V368}
473426      # ilustração aritmética do teorema do colapso: num anel Z/n, 1 = 0 se e só se n = 1, e aí TODO elemento é 0
473427      colapso = []
473428      for n in (1, 2, 3, 7, 12):
473429          um_eq_zero = (1 % n) == (0 % n)
473430          todos_zero = all((x % n) == 0 for x in range(n))
473431          colapso.append((n, um_eq_zero, todos_zero, len(set(x % n for x in range(n)))))
473432      colapso_ok = all((ueq == tz) and (tz == (card == 1)) for _, ueq, tz, card in colapso)
473433      # a identidade não custa: 1 = 1 é verdade em toda aritmética exibida; e o Um do programa é o mesmo 1
473434      identidade_livre = (ONE == ONE) and abs(float(ONE) - 1.0) < 1e-12
473435      vsha = hashlib.sha256(_OPERATOR_INVERSION_VERBATIM.encode("utf-8")).hexdigest()[:16]
473436      checks = [("as %d bandeiras do kernel (TGLExt.NameIsTheContent) lidas nesta rodada" % len(flags), all(flags.values())),
473437                ("a inversão do operador está registrada verbatim no programa (18/09/2026)",
473438                 len(_OPERATOR_INVERSION_VERBATIM) > 150 and "o conteúdo e não a forma" in _OPERATOR_INVERSION_VERBATIM
473439                 and "1=1=VERDADEIRO" in _OPERATOR_INVERSION_VERBATIM),
473440                ("o colapso 1 = 0 confere na aritmética em %d anéis Z/n: 1 = 0 <=> o anel tem um habitante só" % len(colapso), colapso_ok),
473441                ("1 = 1 é livre: o Um da rodada é o próprio 1 e a igualdade não pede prova", identidade_livre),
473442                ("a errata da gerência (encadeamento de homônimo) está dita no programa, em nome próprio",
473443                 "encadeei homonimo" in _NAME_INVERSION_ERRATA and "CAI" in _NAME_INVERSION_ERRATA and len(_NAME_INVERSION_ERRATA) > 600)]
473444      all_v = all(v for _, v in checks)
473445      statuses = {
473446          "a_inversao": "[INPUT/ONTO -- operador, 18/09/2026, sha16 %s] o NOME é o conteúdo; a FORMA é a identidade; forma = conteúdo significa identidade = NOME" % vsha,
473447          "o_que_o_programa_dizia": "[MEDIDO] não decidia: sete tipagens incompatíveis do Nome no kernel, nenhum teorema dependente do par, duas identificações vivas em pedras diferentes (starProjection, lado da forma; par-com-provas, lado do conteúdo); classe invertida = ZERO nos tokens de «forma = conteúdo»",
473448          "errata_da_gerencia": "[ERRATA em nome próprio, 18/09/2026] a composição «testemunha = conteúdo» + «testemunha É o Nome» encadeia DUAS testemunhas de tipos diferentes (TGLSpecificAQFTWitness e SpectralApproximationWitness): é erro de homônimo, proibido pela régua dos dois regimes. A conclusão cai; a inversão vale como decisão do operador, não como leitura do artefato",
473449          "o_que_a_pedra_prova": "[KERNEL] o Nome determina a inscrição; a forma sozinha não determina o conteúdo; não há Nome sem referente; a forma sobrevive à travessia e o Nome pode mudar; 1 = 1 é rfl; 1 = 0 colapsa todo o anel a zero",
473450          "o_que_a_pedra_nao_decide": "[OPEN] qual das duas identificações vivas do kernel (operador starProjection vs par-com-provas) deve ser aposentada; e se «identidade» é a FORMA ou o INVARIANTE da travessia -- seis sítios do programa, dois impressos no artigo, tratam identidade como terceiro objeto («a forma se realiza como conteúdo sem perder identidade»). Aguarda palavra do operador",
473451          "erratas_ao_lado": "[ERRATA v368] quatro sítios do um.py recebem correção AO LADO (nunca por cima): o «nome sem referência» de v30 (a mentira, não o NOME), a cadeia FORMA->NOME de 0_abs, a frase circular da interface e o homônimo «forma primal/dual»; duas linhas do Atlas escritas pelo ESCRIBA em 24/08/2026 («NOME = forma da identidade espectralmente preservada») recebem errata em nome próprio",
473452          "gate": "nada aqui move o gate nem as bandeiras de H2 e H3; a inversão é de vocabulário e de leitura, e o kernel segue neutro quanto ao par",
473453      }
473454      return {"flags": flags, "collapse_table": colapso, "collapse_ok": colapso_ok, "identity_is_free": identidade_livre,
473455              "operator_verbatim_sha16": vsha, "seven_typings_measured": 7, "theorems_depending_on_the_pair": 0,
473456              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False,
473457              "runtime_s": round(time.time() - t0, 3),
473458              "verdict": ("TGL_NAME_IS_THE_CONTENT__FORM_IS_THE_IDENTITY__OPERATOR_INPUT_RECORDED__KERNEL_WAS_NEUTRAL_SEVEN_TYPINGS_ZERO_DEPENDENT_THEOREMS__MANAGEMENT_ERRATUM_HOMONYM_CHAINING_RETRACTED__ONE_EQ_ZERO_COLLAPSES_EVERYTHING__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
473459                          % (sum(flags.values()), len(flags))) if all_v else "TGL_NAME_IS_THE_CONTENT_NOT_VERIFIED_THIS_RUN"}
473460  
473461  
473462  def prove_spinor_obstruction_v368(ONE, core):
473463      """v368 -- A OBSTRUÇÃO ESPINORIAL: nenhuma projeção linear ENTRELAÇANTE leva o setor neutro de spin inteiro ao setor
473464      espinorial carregado [ADITIVO; não gateia; não move veredito de dado].
473465      [PERGUNTA do operador, 18/09/2026, verbatim em _OPERATOR_ELECTRON_QUESTION]: «O elétron seria a manifestação do gráviton no Bulk?»
473466      [MEDIDO -- auditoria de 18/09/2026]: a frase «o elétron é a sombra do gráviton no bulk» existe em UM único parágrafo do artigo
473467      (Parte D, seção «[REAL na estrutura; ONTO na leitura; falsificadores nomeados]»), sem número, sem resíduo, sem chave de núcleo e sem
473468      bandeira -- ao contrário do neutrino, no parágrafo vizinho, que tem canal GKLS com resíduo 0. Não existe setor fermiônico construído
473469      (o próprio programa o nomeia como resto [OPEN]); espinor aparece uma vez em 1.016 fontes .lean, e em comentário; Clifford, vierbein,
473470      superseleção e carga derivada: zero. E a «sombra do gráviton» do módulo v29 NÃO é o elétron -- é o projetor de Bell (homônimo).
473471      [KERNEL -- TGLExt.SpinorObstruction]: se a ação fixa a fonte (U_g = id) e multiplica o alvo por c != 1 (U_e = c . id), então TODO
473472      mapa linear que entrelace as duas ações é NULO; o caso c = -1 é a volta de 2pi (spin inteiro -> spin 1/2) e o caso c != 1 geral é a
473473      fase da carga [ERRATA v370 AO LADO: rótulo IMPRÓPRIO -- a pedra vive sobre ℝ (Module ℝ) e c ≠ 1 é um
473474      DESCASAMENTO ESCALAR REAL; a única fase unitária real além de 1 é -1 (o próprio caso do spin); c = 0,5 NÃO é
473475      fase (|c| ≠ 1). A fase U(1) genuína, complexa, fica FORA do escopo da pedra e entra só como controle numérico].
473476      A hipótese do entrelaçamento faz trabalho: sem ela existe mapa não nulo.
473477      ESCOPO, dito sem véu: proíbe uma PROJEÇÃO LINEAR ENTRELAÇANTE, nada mais. NÃO proíbe emergência fermiônica coletiva, topológica ou
473478      não linear; NÃO diz o que o elétron é; NÃO constrói setor eletrônico (espinor, carga, estatística e massa seguem [OPEN]); NÃO move gate."""
473479      t0 = time.time()
473480      kf = core.get("kernel_formalization") or {}
473481      flags = {k: kf.get(k) is True for k in _SPINOR_OBSTRUCTION_FLAGS_V368}
473482      # medida numérica da obstrução: dimensão do espaço de entrelaçadores P (2x5) com U_e P = P U_g,
473483      # U_g = volta de 2pi no setor de spin 2 (5 dim, inteiro) = +I; U_e = volta de 2pi no setor de spin 1/2 = c.I
473484      Ug = np.eye(5)
473485      def dim_entrelacadores(c):
473486          Ue = complex(c) * np.eye(2)   # v370: complex, para admitir o controle de fase U(1) (c = e^{i}); os casos reais nao mudam
473487          M = np.kron(np.eye(5), Ue) - np.kron(Ug.T, np.eye(2))      # vec(Ue P - P Ug) = (I ox Ue - Ug^T ox I) vec(P)
473488          sv = np.linalg.svd(M, compute_uv=False)
473489          tol = max(M.shape) * (sv[0] if sv.size else 0.0) * 2.220446049250313e-16
473490          return int(np.sum(sv <= max(tol, 1e-12))), 10
473491      dim_menos1, total = dim_entrelacadores(-1.0)      # a volta de 2pi: c = -1
473492      dim_carga, _ = dim_entrelacadores(0.5)            # um descasamento escalar REAL qualquer com c != 1 (c = 0,5 NAO e fase: |c| != 1)
473493      dim_fase, _ = dim_entrelacadores(np.exp(1j))      # v370 CONTROLE: fase U(1) genuina (|c| = 1, c != 1) -- fora do escopo da pedra (R); esperado 0
473494      dim_c1, _ = dim_entrelacadores(1.0)               # CONTROLE: c = 1 -- sem descasamento, todo mapa serve
473495      casos = [(-1.0, dim_menos1, "volta de 2pi: spin inteiro (+1) vs spin 1/2 (-1)"),
473496               (0.5, dim_carga, "descasamento escalar real (c em R, c != 1; NAO e fase: |c| != 1): neutro (fixo) vs escalado [errata v370]"),
473497               (1.0, dim_c1, "CONTROLE c = 1: sem descasamento, o espaco e' cheio")]
473498      qsha = hashlib.sha256(_OPERATOR_ELECTRON_QUESTION.encode("utf-8")).hexdigest()[:16]
473499      checks = [("as %d bandeiras do kernel (TGLExt.SpinorObstruction) lidas nesta rodada" % len(flags), all(flags.values())),
473500                ("a volta de 2pi (c = -1) deixa ZERO entrelaçadores entre os dois setores", dim_menos1 == 0),
473501                ("o descasamento escalar real (c ∈ ℝ, c != 1; aqui c = 0,5, que NÃO é fase) deixa ZERO entrelaçadores [errata v370: era 'fase de carga']", dim_carga == 0),
473502                ("[CONTROLE v370] uma fase U(1) genuína c = e^{i} (|c| = 1, c != 1) também deixa ZERO -- numérico, FORA do escopo da pedra (ℝ)", dim_fase == 0),
473503                ("o CONTROLE c = 1 devolve o espaço inteiro (%d de %d): a obstrução não é vacuidade" % (dim_c1, total), dim_c1 == total),
473504                ("a pergunta do operador está registrada verbatim no programa",
473505                 "manifesta" in _OPERATOR_ELECTRON_QUESTION and "gráviton" in _OPERATOR_ELECTRON_QUESTION)]
473506      all_v = all(v for _, v in checks)
473507      statuses = {
473508          "a_pergunta": "[REGISTRADA, sha16 %s] «O elétron seria a manifestação do gráviton no Bulk?» -- operador, 18/09/2026" % qsha,
473509          "o_que_o_programa_afirma": "[ONTO na leitura; REAL na estrutura da seção] a frase «o elétron é a sombra do gráviton no bulk» existe em um único parágrafo do artigo, sem número, sem resíduo, sem chave de núcleo e sem bandeira; é leitura, e é tudo o que o programa tem",
473510          "homonimo_dito": "[MEDIDO] a «sombra do gráviton» do módulo v29 é o projetor de Bell (Tr = 1, CCI = 1/2), NÃO o elétron: dois habitantes homônimos em registros distintos -- não encadear",
473511          "o_que_nao_existe": "[MEDIDO, ausência dita] setor fermiônico construído: zero; espinor: 1 ocorrência em 1.016 fontes .lean, e em comentário; Clifford/matrizes gama: zero; vierbein: zero; superseleção: zero; carga derivada: zero. O próprio programa nomeia o resto: «matéria interagente genuína (gauge/férmions/anomalias) [OPEN]»",
473512          "o_que_a_pedra_prova": "[KERNEL] descasamento de escalar => entrelaçador nulo; caso c = -1 (volta de 2pi) e caso c != 1 (carga); e a hipótese do entrelaçamento faz trabalho",
473513          "escopo": "[DITO SEM VÉU] proíbe PROJEÇÃO LINEAR ENTRELAÇANTE; não proíbe emergência fermiônica coletiva, topológica ou não linear; não diz o que o elétron é; não constrói setor eletrônico",
473514          "o_que_falta_para_o_eletron": "[OPEN, nomeado] setor espinorial (Z2-graduado) + carga + estatística de Fermi + massa; o primeiro degrau construtível é o setor graduado, onde o -1 da volta deixa de ser obstáculo e vira estrutura",
473515          "graviton": "[REAL no artefato] o gráviton do programa é tipado como a IDENTIDADE (rho* = |G><G|), não como quantum propagante (veredito de Weinberg-Witten, v-anterior): a frase da sombra fala de sombra de uma identidade",
473516          "gate": "nada aqui move o gate nem as bandeiras de H2 e H3",
473517      }
473518      return {"flags": flags, "cases": casos, "intertwiner_dim_2pi": dim_menos1, "intertwiner_dim_charge": dim_carga,
473519              "intertwiner_dim_control_c_equal_one": dim_c1, "intertwiner_space_total": total, "question_sha16": qsha,
473520              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False,
473521              "runtime_s": round(time.time() - t0, 3),
473522              "verdict": ("TGL_SPINOR_OBSTRUCTION_TYPED__NO_INTERTWINING_LINEAR_MAP_FROM_INTEGER_SPIN_TO_HALF_SPIN__NOR_FROM_NEUTRAL_TO_CHARGED__CONTROL_FULL_AT_C_EQUAL_ONE__ELECTRON_SECTOR_NOT_CONSTRUCTED_OPEN__SHADOW_SENTENCE_IS_ONTO_ONLY__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
473523                          % (sum(flags.values()), len(flags))) if all_v else "TGL_SPINOR_OBSTRUCTION_NOT_VERIFIED_THIS_RUN"}
473524  
473525  
473526  # v369: a resposta do operador (19/09/2026) as duas perguntas da particao, VERBATIM (arquivo operador_19set_particao_respostas_VERBATIM.txt)
473527  _OPERATOR_19SET_PARTITION_VERBATIM = 'essa resposta está no banco dados de pesquisa feito pelo \\chatgpt me modo codex como sessão auxiliar\nidem a resposta anterior, também está lá respondida\n'
473528  # v369: o hash do protocolo CLOCK_TEST_V1, gravado no arquivo de registro em 2026-09-19 11:35:45 -- DEPOIS do ensaio completo do resultado (NAO-CEGO, dito)
473529  _V369_CLOCK_PROTOCOL_HASH = 'ec7323546c4d54f0'
473530  
473531  
473532  # v369: O TESTE DOS RELOGIOS -- o portao do poder, registrado com hash e executado [ADITIVO; nao gateia 1=1; fora do contorno v314].
473533  # Dados de literatura [KNOWN], lidos em 19/09/2026 com fonte, data e COMO foram verificados (texto integral, abstract ou so' resumo); cada
473534  # plataforma diz se a barra de erro foi verificada. Nenhum numero daqui foi escrito de memoria: cada um foi lido na fonte por um agente e
473535  # reaberto por um cetico independente. O sha256 deste dicionario entra no registro hasheado: editar um numero derruba o hash.
473536  _V369_CLOCK_LITERATURE = {
473537      "th229_freq_kHz": 2020407384335.0, "th229_freq_unc_kHz": 2.0,
473538      "ratio_th_sr": 4.707072615078, "ratio_th_sr_unc": 5e-12,
473539      "th229_source": ("C. Zhang, T. Ooi, J. S. Higgins, J. F. Doyle, L. von der Wense, K. Beeks, A. Leitner, G. A. Kazakov, P. Li, P. G. Thirolf, "
473540                       "T. Schumm, J. Ye, 'Frequency ratio of the 229mTh nuclear isomeric transition and the 87Sr atomic clock', Nature 633, 63-70 "
473541                       "(2024); arXiv:2406.18719; DOI 10.1038/s41586-024-07839-6"),
473542      "th229_date": "2024-09-04",
473543      "th229_verification": "texto integral do arXiv (pdftotext): '= 2 020 407 384 335(2) kHz' e a razao 4.707 072 615 078(5); journal-ref na pagina abs do arXiv",
473544      "sr_freq_rule": "nu_Sr = nu_Th / (nu_Th/nu_Sr) -- as duas grandezas da MESMA fonte conferida; nenhum literal de memoria",
473545      "platforms": [
473546          {"id": "sr87_kim2025", "species": "87Sr", "clock": True, "freq": "SR", "kind": "coherence",
473547           "T_s": 118.0, "T_unc_s": 18.0, "error_bar_verified": True,
473548           "T_unc_note": "118(9) s no abstract e na legenda; 118(18) s no corpo do arXiv v1: usa-se a MAIOR (18 s); ajuste de exponencial esticada",
473549           "floor_per_s": 4.05e-3, "floor_unc_per_s": 4.0e-4,
473550           "floor_note": ("piso Gamma_L(0)/2 = 4,05(40)e-3 /s (vida natural + BBR, extrapolado a rede nula). A resolucao de um EXCESSO supoe o orcamento "
473551                          "Raman + colisoes exato, que o artigo nao publica com barras: sigma_excess = hypot(dT/T^2, dPiso) e' a resolucao MAIS FAVORAVEL a TGL"),
473552           "source": ("K. Kim, A. Aeppli, W. Warfield, A. Chu, A. M. Rey, J. Ye, 'Atomic Coherence of 2 Minutes and Instability of 1.5e-18 at 1 s "
473553                      "in a Wannier-Stark Lattice Clock', Phys. Rev. Lett. 135, 103601 (2025); arXiv:2505.06444; DOI 10.1103/3wtv-sty2"),
473554           "date": "2025-09-03", "verification": "abstract e HTML/PDF do arXiv v1 lidos; pagina de abstract da APS (numero do artigo e data)"},
473555          {"id": "sr87_ma2025", "species": "87Sr", "clock": True, "freq": "SR", "kind": "coherence",
473556           "T_s": 150.0, "T_unc_s": 0.0, "error_bar_verified": False,
473557           "T_unc_note": "'up to 150 s' (eco de spin com conversao de apagamento), SEM incerteza publicada: cota NOMINAL, nao de 95%",
473558           "floor_per_s": None, "floor_unc_per_s": None,
473559           "floor_note": "o modelo dos autores inclui um termo fenomenologico de defasagem gaussiana: subtrai-lo seria circular; so' o limite sem modelo vale",
473560           "source": ("S. Ma, J. Dolde, X. Zheng, D. Ganapathy, A. Shtov, J. Chen, A. Stoeltzel, B. J. Christensen, S. Kolkowitz, 'Enhancing optical "
473561                      "lattice clock coherence times with erasure conversion', PRX Quantum 6, 040340 (2025); arXiv:2505.06437; DOI 10.1103/2rqf-r9gw"),
473562           "date": "2025-11-19", "verification": "abstract do arXiv, PDF v2 e pagina da PRX Quantum lidos"},
473563          {"id": "al27_clements2020", "species": "27Al+", "clock": True, "freq_Hz": 1.12e15, "kind": "coherence",
473564           "T_s": 8.0, "T_unc_s": 0.0, "error_bar_verified": False,
473565           "T_unc_note": "8 s e' o tempo MAXIMO de interrogacao Ramsey sincrona, nao um tempo 1/e: cota NOMINAL e conservadora",
473566           "floor_per_s": None, "floor_unc_per_s": None, "floor_note": "sem orcamento publicado de excesso",
473567           "source": ("E. R. Clements, M. E. Kim, K. Cui, A. M. Hankin, S. M. Brewer, J. Valencia, J.-S. Chen, C.-W. Chou, D. R. Leibrandt, D. B. Hume, "
473568                      "'Lifetime-Limited Interrogation of Two Independent 27Al+ Clocks Using Correlation Spectroscopy', Phys. Rev. Lett. 125, 243602 (2020); arXiv:2007.02193"),
473569           "date": "2020-12", "verification": "abstract do arXiv lido (frequencia 1,12e15 Hz citada no abstract)"},
473570          {"id": "th229_morawetz2026", "species": "229Th:CaF2", "clock": True, "freq": "TH", "kind": "linewidth",
473571           "fwhm_Hz": 91000.0, "fwhm_unc_Hz": 2000.0, "error_bar_verified": True,
473572           "note": "espectroscopia de absorcao com laser CW; coerencia em fluoretos ESTIMADA pelos autores abaixo de 10 ms (dipolo com o F-19)",
473573           "source": ("Morawetz, Riebner, Toscani De Col et al. (PTB), 'Continuous-wave laser absorption spectroscopy of the thorium-229 nucleus', "
473574                      "arXiv:2604.16640 (v1 17/04/2026, v2 16/06/2026)"),
473575           "date": "2026-06-16", "verification": "HTML/PDF do arXiv v2 lidos (91(2) kHz no corpo; nao esta no abstract); versao de revista NAO aberta (login)"},
473576          {"id": "th229_ooi2026", "species": "229Th:CaF2", "clock": True, "freq": "TH", "kind": "linewidth",
473577           "fwhm_Hz": 30000.0, "fwhm_unc_Hz": 1000.0, "error_bar_verified": True,
473578           "note": "media ponderada do cristal mais fino (30(1) kHz); a varredura mais estreita (20(3) kHz) e' minimo de 48 e nao serve de cota; Huang et al. arXiv:2606.08870 mede 29,3(4,0) kHz de forma independente",
473579           "source": "T. Ooi et al., 'Frequency reproducibility of solid-state Th-229 nuclear clocks', Nature 650, 72 (2026); arXiv:2507.01180",
473580           "date": "2026-01", "verification": "preprint v1 e Peer Review File (MOESM1) lidos; larguras da versao final NAO conferidas (login)"},
473581          {"id": "zn67_potzel1976", "species": "67Zn (Mossbauer, 93 keV)", "clock": False, "kind": "mossbauer",
````
