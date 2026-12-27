<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 274 de 484 · reading edition, part 274 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 256.683 a 257.222 do um.py; bytes [57847320, 58032984) da fonte (o original exato desta faixa: `curl -L -r 57847320-58032983 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V364_EMBEDDED_SCRIPTS` (l. 256.719), `_TRACIAL_TORSION_FLAGS_V364` (l. 256.731), `prove_tracial_torsion_supplier` (l. 256.742), `prove_small_diamond_lattice` (l. 256.881), `prove_d1_camb_v3_pipeline` (l. 257.005), `_UM_POSTO_FLAGS_V364` (l. 257.100), `prove_um_posto_inscription` (l. 257.108), `_V365_BENCH_ROOT` (l. 257.158), `_V365_BENCH_TEXTS` (l. 257.159), `_V365_BENCH_SHA256` (l. 257.173), `_OPERATOR_17SET_B_VERBATIM` (l. 257.188), `_OPERATOR_17SET_VERBATIM` (l. 257.192) e mais 4
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0273.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0275.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0274.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
256683      v2 = core.get("d1_camb_result_v2") or {}
256684      bp = v2.get("beta_posterior") or {}
256685      protocol = {
256686          "version": "D1_CAMB_V3", "amendment_of": "D1_CAMB_V2",
256687          "status": "PRE_REGISTERED__AWAITING_EXTERNAL_PIPELINE__ROUTE_INPUT_BY_RELAY__ONE_LINE_OPERATOR_CONFIRMATION_PENDING",
256688          "background_route_INPUT": {"choice": "fator sobre o fluido TOTAL, com o vacuo na composicao: Phi_total = 1 + beta |1 + w_eff|",
256689                                     "provenance": "RESPOSTA_012_OPERADOR_COMUNHAO_TOTAL_20260915 (repasse literal pela bancada; sha16 8934d5cfedd5ec26)",
256690                                     "w_eff_definition": "w_eff = p_total / rho_total, com rho e p somados sobre todos os fluidos do fundo, inclusive o vacuo",
256691                                     "confirmation": "PENDENTE: uma linha do operador"},
256692          "equations": {"second_friedmann": "dH/dt = -4 pi G Phi_total (rho + p)", "first_by_primitive": "H^2 = (8 pi G / 3) P + C, com dP/da = Phi_total drho/da",
256693                        "C": "[OPEN] nao provado zero (B4); primario: C = 0 como hipotese declarada; sensibilidade: C livre", "not_this": "nao e H^2 = (8 pi G/3) Phi rho do worker da V2"},
256694          "sound_horizon": "r_s e r_drag por integral de c_s/H em u = ln(1+z) (nao por reescala de epoca unica)",
256695          "data": {"primary": "Planck comprimido + DESI DR1 BAO", "SH0ES": "fora do ajuste de fundo no primario; SH0ES ao lado como variante"},
256696          "selfcheck": "|DM_TGL(beta = 0)/DM_CAMB - 1| < 5e-3 RELIDO em reasons (a V2 o declarava sem reler)",
256697          "verdict_matrix": "a da V2, inalterada", "forbidden_verdicts": ["CONFIRMED", "PROVED"],
256698          "not_blind_declaration": "fases 1 e 2 do diagnostico de 14/09 VISTAS (Delta chi^2 com r_s integral; H0 so-Planck); so a fase 3 (MCMC) permanece cega",
256699          "v2_reference": {"beta_median": bp.get("median"), "beta_sigma": bp.get("sigma"), "verdict": v2.get("verdict")},
256700          "errata_beside": ["a frase «That overestimates the shift» (Artigo A) tem a direcao errada: a reescala SUBestima o modulo do deslocamento de r_s",
256701                            "a opcao --tight-rs so existe no docstring do script de maio; o argparse nao a tem e nenhum log a usou",
256702                            "run_D1_camb do Artigo A e placeholder",
256703                            "a v349 fica amarrada ao precedente de agosto (rito de 08-10/08, integral, sem SH0ES: beta = -0,0111 +- 0,0077)"],
256704      }
256705      ph = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
256706      checks = [("o resultado da V2 existe nesta rodada e fica como referencia", bool(v2)),
256707                ("rota do fundo registrada como INPUT por repasse, com a confirmacao pendente dita", "PENDENTE" in protocol["background_route_INPUT"]["confirmation"]),
256708                ("C [OPEN] com hipotese primaria e sensibilidade declaradas", "[OPEN]" in protocol["equations"]["C"]),
256709                ("NAO-CEGO declarado nas fases 1 e 2", "VISTAS" in protocol["not_blind_declaration"]),
256710                ("nada calculado: aguardando o pipeline externo", "AWAITING_EXTERNAL_PIPELINE" in protocol["status"])]
256711      all_v = all(v for _, v in checks)
256712      return {"protocol": protocol, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
256713              "runtime_s": round(time.time() - t0, 3),
256714              "verdict": ("TGL_D1_CAMB_V3__PROTOCOL_PRE_REGISTERED_%s__TOTAL_FLUID_FACTOR_ROUTE_INPUT__OPERATOR_CONFIRMATION_PENDING__AWAITING_EXTERNAL_PIPELINE__GATE_UNTOUCHED" % ph)
256715                         if all_v else "TGL_D1_CAMB_V3_PROTOCOL_NOT_SEALED_THIS_RUN"}
256716  
256717  
256718  # v364: os scripts da gerencia que produziram o que as funcoes v364 leem por hash (texto integral; conferido contra o cache a cada rodada)
256719  _V364_EMBEDDED_SCRIPTS = {
256720      'diamante_rede.py': ...,  # [EMBUTIDO] fonte Python diamante_rede.py · 4.279 B, sha256 b8a81f5a6fe63174 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/diamante_rede/scripts/diamante_rede.py
256721      'rodada_massas_pequenas.py': '# -*- coding: utf-8 -*-\n# Rodada complementar: massas menores (mℓ = 0.001, 0.003) para separar a primeira ordem das ordens superiores.\nimport os, sys, json, time\nfrom multiprocessing import Pool\nimport diamante_rede as dr\nif __name__ == \'__main__\':\n    ells = [int(x) for x in sys.argv[1].split(\',\')]\n    mells = sys.argv[2].split(\',\')\n    tarefas = [(ell, me, s, dr.dps_para(ell)) for ell in ells for me in mells for s in (1, -1)]\n    tarefas = [t for t in tarefas if not os.path.exists(os.path.join(dr.DADOS, \'H_l%d_m%s_s%+d_d%d.npz\' % t))]\n    print(\'tarefas\', len(tarefas), flush=True)\n    with Pool(processes=min(30, len(tarefas))) as pool:\n        for r in pool.imap_unordered(dr.tarefa, tarefas):\n            print(json.dumps(r), flush=True)\n',
256722      'analisa_rede.py': ...,  # [EMBUTIDO] fonte Python analisa_rede.py · 10.934 B, sha256 02018a2248bfd0c4 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/diamante_rede/scripts/analisa_rede.py
256723      'tgl_camb_worker_v3.py': ...,  # [EMBUTIDO] fonte Python tgl_camb_worker_v3.py · 7.930 B, sha256 72032b3abe1c5377 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/d1_camb/v3/tgl_camb_worker_v3.py
256724      'd1_v3_pipeline.py': ...,  # [EMBUTIDO] fonte Python d1_v3_pipeline.py · 24.068 B, sha256 4e8f9dc33e28db79 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/d1_camb/v3/d1_v3_pipeline.py
256725      'emenda_injecao_d1v3.py': ...,  # [EMBUTIDO] fonte Python emenda_injecao_d1v3.py · 6.114 B, sha256 09840c5e443bd3b4 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/d1_camb/v3/emenda_injecao_d1v3.py
256726      'verifica_torcao_tracial.py': ...,  # [EMBUTIDO] fonte Python verifica_torcao_tracial.py · 7.230 B, sha256 38dfd6b2df06d1ee · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l256726_verifica_torcao_tracial.py.txt
256727      'verifica_fluido_e_flrw.py': ...,  # [EMBUTIDO] fonte Python verifica_fluido_e_flrw.py · 6.305 B, sha256 439df2a77c27a3f8 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l256727_verifica_fluido_e_flrw.py.txt
256728  }
256729  
256730  
256731  _TRACIAL_TORSION_FLAGS_V364 = (
256732      "ext_tt_riemann_cartan_decomposition_kernel_proved",
256733      "ext_tt_quadratic_bianchi_term_zero_kernel_proved",
256734      "ext_tt_covariant_contortion_from_metric_compatibility_kernel_proved",
256735      "ext_tt_ricci_of_tracial_connection_kernel_proved",
256736      "ext_tt_einstein_closed_form_kernel_proved",
256737      "ext_tt_torsion_supplier_closed_form_kernel_proved",
256738      "ext_tt_flrw_torsion_law_kernel_proved",
256739  )
256740  
256741  
256742  def prove_tracial_torsion_supplier(ONE, core):
256743      """v364 -- O FORNECEDOR DE TORCAO EM FORMA FECHADA [ADITIVO; nao gateia; nao move H2].
256744      A Ponte escreve Gamma = Gamma_LC + K_beta com a torcao tracial-dissipativa T^a_bc = (delta^a_b V_c - delta^a_c V_b)/(n-1)
256745      («TGL estrutura torre v1», Obs. rem:bianchi-ok; V = theta_M n) e o cociclo declara T^TGL = T^materia + T^{parcial,beta} + T^{torcao/diss}
256746      com a geometria mantida de Levi-Civita. Aqui o termo T^{torcao/diss} sai em forma fechada:
256747        kappa T^tors_bd = (n-2)[nabla_(d A_b) - g_bd div A - A_b A_d - ((n-3)/2) g_bd A^2],   A = V/(n-1),
256748      com a parte antissimetrica G_[bd] = -((n-2)/2) F_db (F = dA) e a primeira identidade de Bianchi com lambda = -1.
256749      KERNEL: TGLExt.TracialTorsion (24 enunciados; as bandeiras _TRACIAL_TORSION_FLAGS_V364). RUNTIME: as mesmas formas, e as que o kernel nao
256750      cobre (Bianchi completa, leitura de fluido, FLRW), conferidas em campos polinomiais aleatorios com derivadas exatas num ponto.
256751      A escala ell de alpha = theta_M/((n-1) ell) e [INPUT]; a identificacao fisica da torcao e [OPEN]."""
256752      import numpy as _np
256753      t0 = time.time()
256754      kf = core.get("kernel_formalization") or {}
256755      flags = {k: kf.get(k) is True for k in _TRACIAL_TORSION_FLAGS_V364}
256756      rng = _np.random.default_rng(20260917)
256757  
256758      def campos(n, eps=0.25):
256759          eta = _np.diag([-1.0] + [1.0] * (n - 1))
256760          s2 = lambda M: (M + _np.swapaxes(M, 0, 1)) / 2
256761          H0 = s2(rng.normal(size=(n, n))); H1 = s2(rng.normal(size=(n, n, n)))
256762          H2 = rng.normal(size=(n, n, n, n)); H2 = s2(H2); H2 = (H2 + _np.swapaxes(H2, 2, 3)) / 2
256763          x = rng.normal(size=n) * 0.3
256764          g = eta + eps * (H0 + H1 @ x + 0.5 * _np.einsum('abkl,k,l->ab', H2, x, x))
256765          return g, eps * (H1 + _np.einsum('abkl,l->abk', H2, x)), eps * H2
256766  
256767      def levi_civita(g, dg, ddg):
256768          gi = _np.linalg.inv(g); dgi = -_np.einsum('ap,pqk,qd->adk', gi, dg, gi)
256769          Lb = _np.einsum('dcb->dbc', dg) + dg - _np.einsum('bcd->dbc', dg)
256770          dLb = _np.einsum('dcbe->dbce', ddg) + ddg - _np.einsum('bcde->dbce', ddg)
256771          return gi, dgi, 0.5 * _np.einsum('ad,dbc->abc', gi, Lb), 0.5 * (_np.einsum('ade,dbc->abce', dgi, Lb) + _np.einsum('ad,dbce->abce', gi, dLb))
256772  
256773      def riemann(G, dG):
256774          return (_np.einsum('adbc->abcd', dG) - _np.einsum('acbd->abcd', dG) + _np.einsum('ace,edb->abcd', G, G) - _np.einsum('ade,ecb->abcd', G, G))
256775  
256776      def einstein(R, g, gi):
256777          Ric = _np.einsum('abad->bd', R); Rs = _np.einsum('bd,bd->', gi, Ric)
256778          return Ric, Rs, Ric - 0.5 * g * Rs
256779  
256780      def conexao(g, dg, ddg, A, dA):
256781          n = g.shape[0]; gi, dgi, G0, dG0 = levi_civita(g, dg, ddg); I = _np.eye(n)
256782          Aup = gi @ A; dAup = _np.einsum('adk,d->ak', dgi, A) + _np.einsum('ad,dk->ak', gi, dA)
256783          K = _np.einsum('ab,c->abc', I, A) - _np.einsum('bc,a->abc', g, Aup)
256784          dK = _np.einsum('ab,ck->abck', I, dA) - _np.einsum('bck,a->abck', dg, Aup) - _np.einsum('bc,ak->abck', g, dAup)
256785          return gi, dgi, G0, dG0, G0 + K, dG0 + dK, Aup
256786  
256787      pior = {}; lams = []
256788      for n in (4, 5, 6):
256789          for _rep in range(4):
256790              g, dg, ddg = campos(n); V = rng.normal(size=n); dV = rng.normal(size=(n, n)); A = V / (n - 1); dA = dV / (n - 1)
256791              gi, dgi, G0, dG0, Gam, dGam, Aup = conexao(g, dg, ddg, A, dA); I = _np.eye(n)
256792              T = Gam - _np.swapaxes(Gam, 1, 2)
256793              r = {'compatibilidade': _np.abs(dg - _np.einsum('dca,db->abc', Gam, g) - _np.einsum('dcb,ad->abc', Gam, g)).max(),
256794                   'torcao_ansatz': _np.abs(T - (_np.einsum('ab,c->abc', I, A) - _np.einsum('ac,b->abc', I, A))).max(),
256795                   'traco_V': _np.abs(_np.einsum('aac->c', T) - V).max()}
256796              Tl = _np.einsum('ad,dbc->abc', g, T); r['axial'] = _np.abs(Tl + _np.einsum('abc->bca', Tl) + _np.einsum('abc->cab', Tl)).max()
256797              r['TT_bianchi'] = _np.abs(_np.einsum('ebc,ade->abcd', T, T) + _np.einsum('ecd,abe->abcd', T, T) + _np.einsum('edb,ace->abcd', T, T)).max()
256798              R0 = riemann(G0, dG0); R = riemann(Gam, dGam)
256799              Ric0, Rs0, Gl0 = einstein(R0, g, gi); Ric, Rs, Gl = einstein(R, g, gi)
256800              nabA = dA.T - _np.einsum('edb,e->db', G0, A); divA = _np.einsum('db,db->', gi, nabA); A2 = A @ Aup
256801              r['ricci'] = _np.abs(Ric - (Ric0 - (n - 2) * nabA.T - g * divA + (n - 2) * (_np.outer(A, A) - g * A2))).max()
256802              r['escalar'] = abs(Rs - (Rs0 - 2 * (n - 1) * divA - (n - 1) * (n - 2) * A2))
256803              brk = nabA.T - g * divA - _np.outer(A, A) - 0.5 * (n - 3) * g * A2
256804              r['einstein'] = _np.abs(Gl - (Gl0 - (n - 2) * brk)).max()
256805              F = dA.T - dA
256806              r['antissimetrica'] = _np.abs(0.5 * (Gl - Gl.T) + (n - 2) / 2 * F.T).max()
256807              sup = 0.5 * ((Gl0 - Gl) + (Gl0 - Gl).T)
256808              r['fornecedor'] = _np.abs(sup - (n - 2) * (0.5 * (nabA + nabA.T) - g * divA - _np.outer(A, A) - 0.5 * (n - 3) * g * A2)).max()
256809              S = R + _np.einsum('abcd->acdb', R) + _np.einsum('abcd->adbc', R)
256810              B = _np.einsum('ab,cd->abcd', I, F) + _np.einsum('ac,db->abcd', I, F) + _np.einsum('ad,bc->abcd', I, F)
256811              lam = float((S * B).sum() / (B * B).sum()); lams.append(lam)
256812              r['bianchi_apos_lambda'] = _np.abs(S - lam * B).max()
256813              escala = max(1.0, _np.abs(Ric0).max(), _np.abs(Rs0))
256814              for k, v in r.items():
256815                  pior[k] = max(pior.get(k, 0.0), float(v) / (escala if k in ('ricci', 'escalar', 'einstein', 'antissimetrica', 'fornecedor', 'bianchi_apos_lambda') else 1.0))
256816      # leitura de fluido (A = alpha n, n unitario tipo-tempo) e FLRW
256817      fl = {}
256818      for n in (4, 5):
256819          for _rep in range(4):
256820              g, dg, ddg = campos(n)
256821              gi0 = _np.linalg.inv(g); dgi0 = -_np.einsum('ap,pqk,qd->adk', gi0, dg, gi0)
256822              u0 = _np.zeros(n); u0[0] = -2.0; u0[1:] = 0.3 * rng.normal(size=n - 1); u1 = 0.4 * rng.normal(size=(n, n)); alpha = float(rng.uniform(0.2, 0.9))
256823              N2 = -u0 @ gi0 @ u0; Nn = _np.sqrt(N2)
256824              dN2 = -(_np.einsum('abk,a,b->k', dgi0, u0, u0) + 2 * _np.einsum('ab,a,bk->k', gi0, u0, u1)); dNn = dN2 / (2 * Nn)
256825              nl = u0 / Nn; dn = u1 / Nn - _np.outer(u0, dNn) / N2
256826              A = alpha * nl; dA = alpha * dn
256827              gi, dgi, G0, dG0, Gam, dGam, Aup = conexao(g, dg, ddg, A, dA)
256828              Gl0 = einstein(riemann(G0, dG0), g, gi)[2]; Gl = einstein(riemann(Gam, dGam), g, gi)[2]
256829              nup = gi @ nl; Dn = dn.T - _np.einsum('edb,e->db', G0, nl); th = _np.einsum('db,db->', gi, Dn); acc = _np.einsum('d,db->b', nup, Dn)
256830              h = g + _np.outer(nl, nl); hm = h @ gi
256831              sig = _np.einsum('bc,de,ce->bd', hm, hm, 0.5 * (Dn + Dn.T)) - th / (n - 1) * h
256832              omg = _np.einsum('bc,de,ec->bd', hm, hm, 0.5 * (Dn - Dn.T))
256833              Tt = 0.5 * ((Gl0 - Gl) + (Gl0 - Gl).T)
256834              rho = nup @ Tt @ nup; p = _np.einsum('bd,bd->', gi @ h @ gi, Tt) / (n - 1); q = -_np.einsum('bc,cd,d->b', hm, Tt, nup)
256835              pi = _np.einsum('bc,de,ce->bd', hm, hm, Tt) - p * h
256836              res = {'rho': abs(rho - (n - 2) * (alpha * th - 0.5 * (n - 1) * alpha ** 2)),
256837                     'p': abs(p - (n - 2) * (-(n - 2) / (n - 1) * alpha * th + 0.5 * (n - 3) * alpha ** 2)),
256838                     'q': _np.abs(q + (n - 2) / 2 * alpha * acc).max(), 'pi': _np.abs(pi - (n - 2) * alpha * sig).max(),
256839                     'antissimetrica_fluido': _np.abs(0.5 * (Gl - Gl.T) + (n - 2) / 2 * alpha * (2 * omg + _np.outer(nl, acc) - _np.outer(acc, nl))).max()}
256840              for k, v in res.items(): fl[k] = max(fl.get(k, 0.0), float(v))
256841      flrw = 0.0
256842      for n in (4, 5, 6):
256843          for _rep in range(3):
256844              a1, a2, t_, alpha = float(rng.uniform(0.1, 0.8)), float(rng.uniform(-0.2, 0.3)), float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.05, 0.9))
256845              a = 1.0 + a1 * t_ + a2 * t_ * t_; ad = a1 + 2 * a2 * t_; add = 2 * a2
256846              g = _np.diag([-1.0] + [a * a] * (n - 1)); dg = _np.zeros((n, n, n)); ddg = _np.zeros((n, n, n, n))
256847              for i in range(1, n): dg[i, i, 0] = 2 * a * ad; ddg[i, i, 0, 0] = 2 * (ad * ad + a * add)
256848              nl = _np.zeros(n); nl[0] = -1.0
256849              gi, dgi, G0, dG0, Gam, dGam, Aup = conexao(g, dg, ddg, alpha * nl, _np.zeros((n, n)))
256850              Gl0 = einstein(riemann(G0, dG0), g, gi)[2]; Gl = einstein(riemann(Gam, dGam), g, gi)[2]
256851              H = ad / a
256852              flrw = max(flrw, abs(0.5 * (n - 1) * (n - 2) * H * H - (Gl0 - Gl)[0, 0] - 0.5 * (n - 1) * (n - 2) * (H - alpha) ** 2))
256853      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e); theta_M = math.asin(math.sqrt(beta))
256854      TOL = 1e-9
256855      checks = [("as %d bandeiras do kernel (TGLExt.TracialTorsion) lidas nesta rodada" % len(flags), all(flags.values())),
256856                ("contorcao compativel com a metrica e torcao igual ao ansatz tracial (traco = V, parte axial nula)", max(pior['compatibilidade'], pior['torcao_ansatz'], pior['traco_V'], pior['axial']) < TOL),
256857                ("termo quadratico T*T da primeira identidade de Bianchi nulo", pior['TT_bianchi'] < TOL),
256858                ("Ricci, escalar e Einstein em forma fechada (n = 4, 5, 6)", max(pior['ricci'], pior['escalar'], pior['einstein']) < TOL),
256859                ("parte antissimetrica G_[bd] = -((n-2)/2) F_db e o fornecedor simetrico em forma fechada", max(pior['antissimetrica'], pior['fornecedor']) < TOL),
256860                ("primeira identidade de Bianchi com torcao: soma ciclica = lambda (delta F + ciclico) com lambda = -1", max(abs(l + 1.0) for l in lams) < 1e-9 and pior['bianchi_apos_lambda'] < TOL),
256861                ("leitura de fluido: rho, p, q, pi e a parte antissimetrica (n = 4, 5)", max(fl.values()) < TOL),
256862                ("FLRW: ((n-1)(n-2)/2)(H - alpha)^2 = kappa rho_materia (n = 4, 5, 6)", flrw < TOL)]
256863      all_v = all(v for _, v in checks)
256864      statuses = {
256865          "fonte_do_ansatz": "[INPUT/POSTULATE] T^a_bc = (delta^a_b V_c - delta^a_c V_b)/(n-1), V = theta_M n (TGL estrutura torre v1, rem:bianchi-ok); a Ponte deixava K_beta [ABERTO, com prioridade]",
256866          "contorcao": "[KERNEL] K_abc = g_ab A_c - g_bc A_a (A = V/(n-1)): reproduz a torcao, compativel com a metrica; traco (n-1)A = V; parte axial nula",
256867          "fornecedor": "[KERNEL + RUNTIME] kappa T^tors_bd = (n-2)[nabla_(d A_b) - g_bd div A - A_b A_d - ((n-3)/2) g_bd A^2]; G_[bd] = -((n-2)/2) F_db; a geometria fica Levi-Civita",
256868          "bianchi": "[KERNEL: termo T*T nulo] + [RUNTIME: lambda = -1] a soma ciclica de R^a_bcd e -(delta^a_b F_cd + ciclico): o item (i) de rem:facec-aberto ganha forma fechada",
256869          "fluido_n4": "[DERIVED] com A = alpha n: kappa rho = 2 alpha theta - 3 alpha^2; kappa p = -(4/3) alpha theta + alpha^2 (viscosidade volumar kappa zeta = (4/3) alpha); kappa pi = 2 alpha sigma (viscosidade de cisalhamento kappa eta = -alpha, NEGATIVA para alpha > 0); kappa q = -alpha a; parte antissimetrica nula sse n e irrotacional e geodesico",
256870          "flrw": "[KERNEL + RUNTIME] 3(H - alpha)^2 = kappa rho_materia; futuro vazio: H = alpha; a materia troca energia com o setor de torcao",
256871          "escala": "[INPUT/OPEN] alpha = theta_M/((n-1) ell); theta_M = arcsin sqrt(beta) = %.6f (beta em runtime); ell nao e fixado aqui" % theta_M,
256872          "identificacao_fisica": "[OPEN] nenhum grau fisico foi identificado com esta torcao; o gate e as bandeiras H2/H3 NAO se movem",
256873      }
256874      return {"flags": flags, "worst_residuals": pior, "bianchi_lambdas": sorted(set(round(l, 10) for l in lams)), "fluid_worst": fl, "flrw_worst": flrw,
256875              "theta_M": theta_M, "beta_runtime": beta, "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True,
256876              "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 2),
256877              "verdict": ("TGL_TRACIAL_TORSION_SUPPLIER__CLOSED_FORM_KERNEL_%d_OF_%d_FLAGS__RUNTIME_IDENTITIES_VERIFIED__BIANCHI_LAMBDA_M1__FLRW_H_MINUS_ALPHA__SCALE_INPUT__IDENTIFICATION_OPEN__GATE_UNTOUCHED"
256878                          % (sum(flags.values()), len(flags))) if all_v else "TGL_TRACIAL_TORSION_SUPPLIER_NOT_VERIFIED_THIS_RUN"}
256879  
256880  
256881  def prove_small_diamond_lattice(ONE, core):
256882      """v364 -- O DIAMANTE PEQUENO NA REDE: o primeiro coeficiente nao geometrico, MEDIDO [ADITIVO; nao gateia; nao move H2].
256883      Modelo [REAL no modelo]: o ferion de Dirac livre massivo em 1+1 na cadeia escalonada, no vacuo; intervalo de 2 ell sitios; o hamiltoniano modular
256884      exato H = log((1 - C)/C) (Peschel) em precisao alta (mpmath, 72 a 262 digitos). Sem massa, ele converge ao gerador geometrico do diamante
256885      (Hislop-Longo; Casini-Huerta) com beta(x) = pi (ell^2 - x^2)/ell. Com massa, a parte impar em m reproduz a primeira ordem analitica de
256886      Cadamuro-Frob-Minz (Ann. Henri Poincare 2024, arXiv:2312.04629, Eq. 4.15): o termo LOCAL e exatamente a carga geometrica da massa, m beta(x),
256887      e o resto nao geometrico e antilocal (x <-> -x) com coeficiente -m beta(x) ln(m ell) na ordem dominante, mais as caudas pv 1/|x+y| e |x-y|.
256888      A razao resto/geometrico cai como m ell ln(1/(m ell)): o limite do diamante pequeno, medido neste modelo. A ligacao com beta_TGL e com H2 e [OPEN].
256889      O resultado completo vem por hash de cache/diamante_rede (scripts e dados conferidos por sha256); uma rede reduzida (ell = 16) e os coeficientes do
256890      continuo sao REFEITOS nesta rodada."""
256891      t0 = time.time()
256892      base = os.path.join(CACHE, "diamante_rede")
256893      res, rh = _read_external_json_with_hash(os.path.join(base, "DIAMANTE_REDE_RESULTADO.json"))
256894      man, mh = _read_external_json_with_hash(os.path.join(base, "MANIFESTO_DIAMANTE_REDE.json"))
256895      if res is None or man is None:
256896          return {"verdict": "TGL_SMALL_DIAMOND_LATTICE_AWAITING_RESULT_FILE", "all_verified": False, "does_not_gate_core": True, "in_contour_roster_v314": False,
256897                  "checks": [("resultado e manifesto em cache/diamante_rede", False)], "runtime_s": round(time.time() - t0, 3)}
256898      falhas = []
256899      for rel_, h_ in (man.get("arquivos") or {}).items():
256900          p_ = os.path.join(base, *rel_.split("/"))
256901          try:
256902              with open(p_, "rb") as fh:
256903                  if hashlib.sha256(fh.read()).hexdigest() != h_: falhas.append(rel_)
256904          except Exception:
256905              falhas.append(rel_)
256906      n_arq = len(man.get("arquivos") or {})
256907      emb = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in _V364_EMBEDDED_SCRIPTS.items()}
256908      scripts_iguais = all((man.get("arquivos") or {}).get("scripts/" + nm) == emb.get(nm) for nm in ("diamante_rede.py", "rodada_massas_pequenas.py", "analisa_rede.py"))
256909      por = res.get("por_ell") or {}
256910      ells = sorted(int(k) for k in por)
256911      get = lambda l, me, k: (((por.get(str(l)) or {}).get("por_massa") or {}).get(me) or {}).get(k)
256912      sem = [(l, por[str(l)]["sem_massa_RR_erro_rel"]) for l in ells]
256913      m96 = [(me, get(96, me, "M1_erro_rel")) for me in ("0.001", "0.003", "0.01", "0.03", "0.1")]
256914      logc = [(l, por[str(l)].get("coef_log_erro_rel"), por[str(l)].get("coef_const_erro_rel")) for l in (64, 96, 128)]
256915      sinais = [get(l, me, "G_LR_sinal") for l in ells for me in ((por[str(l)].get("por_massa") or {}).keys())]
256916      imags = [get(l, me, "M1_imag_max") for l in ells for me in ((por[str(l)].get("por_massa") or {}).keys())]
256917      precs = [get(l, "0.03", "controle_precisao_max_dif") for l in (32, 64)]
256918      razao = [(me, get(96, me, "razao_resto_sobre_geometrico_sem_massa")) for me in ("0.0001", "0.001", "0.01", "0.1")]
256919      jan = get(96, "0.01", "janelas") or []
256920      def _dc(v):
256921          try: return complex(str(v).replace(" ", "")).real
256922          except Exception: return float("nan")
256923      jan_err = [max(abs(_dc(j["anti_rede"]) / j["anti_previsto"] - 1), abs(_dc(j["diag_rede"]) / j["diag_previsto"] - 1)) for j in jan] if jan else [1.0]
256924      # ---- ao vivo 1: os coeficientes do continuo que carregam as duas afirmacoes (Gauss-Legendre)
256925      import numpy as _np
256926      KM = int(res.get("KMAX", 4)); xg, wg = _np.polynomial.legendre.leggauss(400)
256927      f_ = lambda k, x: _np.sin(k * _np.pi * (x + 1) / 2)
256928      A_live = _np.array([[float(_np.sum(wg * f_(k, xg) * f_(l, -xg) * (1 - xg * xg) / 2)) for l in range(1, KM + 1)] for k in range(1, KM + 1)])
256929      T3_live = _np.array([[-float(_np.sum(wg * f_(k, xg) * f_(l, xg) * (1 - xg * xg) / 2)) for l in range(1, KM + 1)] for k in range(1, KM + 1)])
256930      cont = res.get("continuo") or {}
256931      dA = float(_np.abs(A_live - _np.array(cont.get("A_log"))).max()); dT3 = float(_np.abs(T3_live - _np.array(cont.get("T3_local"))).max())
256932      # ---- ao vivo 2: a rede reduzida (ell = 16) refeita e comparada com o selado
256933      viva = {"ok": False}
256934      try:
256935          import mpmath as _mp
256936          ell = 16; N = 2 * ell; dps = int(0.85 * N) + 45
256937          def _H(mell_s, sinal):
256938              _mp.mp.dps = dps
256939              m = _mp.mpf(0) if mell_s == "0" else sinal * _mp.mpf(mell_s) / ell
256940              Gs = {}
256941              def G(r):
256942                  r = abs(r)
256943                  if r % 2: return _mp.mpf(0)
256944                  if r not in Gs:
256945                      q = _mp.legenq(r // 2 - _mp.mpf(1) / 2, 0, 1 + 2 * m * m, type=3); Gs[r] = (2 / _mp.pi) * (-1) ** (r // 2) * _mp.re(q)
256946                  return Gs[r]
256947              C = _mp.matrix(N, N)
256948              for i in range(N):
256949                  for j in range(i, N):
256950                      r = i - j
256951                      if r == 0: s1 = _mp.mpf(0)
256952                      elif r % 2: s1 = (-(2 / _mp.pi) * _mp.sin(r * _mp.pi / 2) / r) if m == 0 else (-(G(r + 1) + G(r - 1)) / 2)
256953                      else: s1 = _mp.mpf(0)
256954                      mass = (m * (-1) ** i * G(r)) if (m != 0 and r % 2 == 0) else _mp.mpf(0)
256955                      v = (_mp.mpf(1) / 2 if r == 0 else _mp.mpf(0)) - (s1 + mass) / 2; C[i, j] = v; C[j, i] = v
256956              E, Q = _mp.eigsy(C)
256957              eps = _np.array([float(_mp.log((1 - E[k]) / E[k])) for k in range(N)])
256958              Qf = _np.array([[float(Q[i, k]) for k in range(N)] for i in range(N)])
256959              return (Qf * eps) @ Qf.T
256960          nn = _np.arange(N); xx = (nn - ell + 0.5) / ell
256961          vec = lambda k, qq: (_np.exp(1j * _np.pi * nn / 2) if qq == "R" else _np.exp(-1j * _np.pi * nn / 2)) * f_(k, xx) / _np.sqrt(ell)
256962          sm = lambda Mop, a, b: _np.array([[_np.conj(vec(k, a)) @ Mop @ vec(l, b) for l in range(1, KM + 1)] for k in range(1, KM + 1)])
256963          H0 = _H("0", 1); dif = {}
256964          M0c = _np.array([[-1j * float(_np.sum(wg * f_(k, xg) * (_np.pi * (1 - xg * xg) * (l * _np.pi / 2) * _np.cos(l * _np.pi * (xg + 1) / 2) - _np.pi * xg * f_(l, xg)))) for l in range(1, KM + 1)] for k in range(1, KM + 1)])
256965          e0_live = float(_np.abs(sm(H0, "R", "R") - M0c).max() / _np.abs(M0c).max())
256966          dif["sem_massa_erro_rel"] = abs(e0_live - por["16"]["sem_massa_RR_erro_rel"])
256967          for me in ("0.001", "0.01"):
256968              dH = (_H(me, 1) - _H(me, -1)) / 2
256969              M1 = sm(dH, "R", "L").real; sel = _np.array(get(16, me, "M1_rede"))
256970              dif["M1_" + me] = float(_np.abs(M1 - sel).max() / _np.abs(sel).max())
256971          viva = {"ok": True, "ell": ell, "dps": dps, "diferencas_relativas": dif, "sem_massa_erro_rel_ao_vivo": e0_live}
256972      except Exception as ex:
256973          viva = {"ok": False, "erro": "%s: %s" % (type(ex).__name__, str(ex)[:200])}
256974      checks = [
256975          ("resultado e manifesto lidos por hash; %d arquivos (scripts e dados) conferidos por sha256; scripts = texto embutido no um.py" % n_arq, bool(n_arq > 0 and not falhas and scripts_iguais)),
256976          ("independencia do parametro mu nos coeficientes do continuo (< 1e-9)", isinstance(res.get("mu_independencia"), float) and res["mu_independencia"] < 1e-9),
256977          ("controle de precisao: +40 digitos reproduzem o mesmo resultado (ell = 32 e 64)", all(isinstance(p_, (int, float)) and p_ < 1e-12 for p_ in precs)),
256978          ("sem massa: a rede converge ao gerador geometrico (erro decrescente em ell; < 5e-4 em ell = 128)", all(sem[i][1] > sem[i + 1][1] for i in range(len(sem) - 1)) and sem[-1][0] == 128 and sem[-1][1] < 5e-4),
256979          ("convencoes conferidas pelo propagador massivo (sinal +1 em todos os casos)", bool(sinais) and all(s_ == 1.0 for s_ in sinais)),
256980          ("primeira ordem (CFM 4.15): desvio relativo cresce com m ell e fica < 1e-3 em m ell = 0,001 (ell = 96)", all(isinstance(v, float) for _, v in m96) and all(m96[i][1] < m96[i + 1][1] for i in range(len(m96) - 1)) and m96[0][1] < 1e-3),
256981          ("coeficiente de m ell ln(m ell) (o termo antilocal) e parte finita: erro decrescente em ell; < 2e-3 e < 5e-3 em ell = 128", all(isinstance(a, float) for _, a, _b in logc) and logc[0][1] > logc[1][1] > logc[2][1] and logc[2][1] < 2e-3 and logc[2][2] < 5e-3),
256982          ("parte imaginaria desprezivel (< 1e-12) em todos os casos", bool(imags) and all(isinstance(v, float) and v < 1e-12 for v in imags)),
256983          ("somas de janela antilocal e local contra a previsao (ell = 96, m ell = 0,01; < 2%)", max(jan_err) < 0.02),
256984          ("ao vivo: coeficientes do continuo (log e local) por Gauss-Legendre batem com o selado (< 1e-10)", dA < 1e-10 and dT3 < 1e-10),
256985          ("ao vivo: a rede reduzida (ell = 16) refeita reproduz o selado (< 1e-9)", bool(viva.get("ok")) and max((viva.get("diferencas_relativas") or {"x": 1.0}).values()) < 1e-9),
256986      ]
256987      all_v = all(v for _, v in checks)
256988      statuses = {
256989          "modelo": "[REAL no modelo] Dirac livre massivo 1+1, cadeia escalonada, vacuo; ell de 16 a 128; m ell de 1e-4 a 0,1; H modular exato em precisao alta",
256990          "sem_massa": "[REAL no modelo + KNOWN] converge ao gerador geometrico do diamante, beta(x) = pi (ell^2 - x^2)/ell (Hislop-Longo; Casini-Huerta)",
256991          "primeira_ordem": "[REAL no modelo] reproduz Cadamuro-Frob-Minz (AHP 2024, arXiv:2312.04629, Eq. 4.15) [KNOWN]; verificacao independente, sem reivindicacao de prioridade (ha numerica recente dos mesmos autores: arXiv:2605.20001)",
256992          "local_e_geometrico": "[REAL no modelo] o termo local de primeira ordem e exatamente a carga geometrica da massa, m beta(x) delta(x - y)",
256993          "primeiro_coeficiente_nao_geometrico": "[REAL no modelo] antilocal (x <-> -x): -m beta(x) ln(m ell) na ordem dominante, com as caudas pv 1/|x+y| e |x - y| que fecham a dependencia em mu",
256994          "limite_do_diamante_pequeno": "[REAL no modelo] resto/geometrico ~ m ell ln(1/(m ell)): %s" % ", ".join("m ell = %s -> %.1e" % (me, v) for me, v in razao if isinstance(v, float)),
256995          "ligacao_com_a_TGL": "[OPEN] nada aqui identifica o resto com beta_TGL nem paga H2; e o molde medido do que a construcao fisica de H2 tem de controlar numa teoria com escala",
256996      }
256997      return {"result_sha16": rh, "manifest_sha16": mh, "files_checked": n_arq, "file_failures": falhas, "massless_error_by_ell": sem, "first_order_error_ell96": m96,
256998              "log_coefficient_errors": logc, "remainder_over_geometric": razao, "window_errors": jan_err, "live_continuum_diffs": {"A_log": dA, "T3_local": dT3},
256999              "live_lattice": viva, "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False,
257000              "runtime_s": round(time.time() - t0, 2),
257001              "verdict": ("TGL_SMALL_DIAMOND_LATTICE__MASSLESS_CONVERGES_TO_GEOMETRIC_IN_MODEL__FIRST_ORDER_CFM_4P15_REPRODUCED__FIRST_NONGEOMETRIC_COEFFICIENT_ANTILOCAL__REMAINDER_SCALES_MELL_LN__LINK_TO_BETA_OPEN__GATE_UNTOUCHED"
257002                          if all_v else "TGL_SMALL_DIAMOND_LATTICE_NOT_VERIFIED_THIS_RUN")}
257003  
257004  
257005  def prove_d1_camb_v3_pipeline(ONE, core):
257006      """v364 -- O PIPELINE DA V3 DO D1, CONSTRUIDO CEGO E TRANCADO [ADITIVO; nao gateia; fora do contorno]. Cosmologia jamais vira prova matematica.
257007      O protocolo V3 (v363) pedia um pipeline externo; ele existe agora (cache/d1_camb/v3): o worker por primitiva (H^2 = (8 pi G/3) P + C,
257008      dP/da = Phi_total drho/da, Phi_total = 1 + beta|1 + w_eff|) e o pipeline de verossimilhanca (Planck comprimido + DESI DR1; SH0ES fora do
257009      primario). EMENDA AO LADO, antes de qualquer dado real: a normalizacao da primitiva (P(a -> inf) = rho_Lambda: C = 0 significa a assintota de
257010      de Sitter intocada por beta), o fecho H(0) = H0, a bondade de ajuste 3 x n_dados, os ajustes por minimos quadrados e o prior de C.
257011      VALIDACAO sem dado real: autoverificacao; injecao e recuperacao; o MCMC da fase 3 em Asimov. ACHADO COM EMENDA: a sensibilidade com C livre
257012      reprovou pelo criterio declarado (todas as realizacoes com C na borda do prior) -- a causa e estrutural (com o fecho, C e absorvido por
257013      rho_Lambda e cancela de H(z) em beta = 0); a V1 fica preservada por hash, nada foi rerodado nem afrouxado, e a configuracao passa a
257014      diagnostico de degenerescencia fora da matriz de vereditos. A TRANCA: o modo real recusa sem a confirmacao de uma linha do operador."""
257015      t0 = time.time()
257016      base = os.path.join(CACHE, "d1_camb", "v3"); sd = os.path.join(base, "saida")
257017      inj, ih = _read_external_json_with_hash(os.path.join(sd, "D1_CAMB_V3_INJECAO.json"))
257018      em, eh = _read_external_json_with_hash(os.path.join(sd, "D1_CAMB_V3_INJECAO_EMENDA.json"))
257019      auto, ah = _read_external_json_with_hash(os.path.join(sd, "D1_CAMB_V3_AUTOVERIFICACAO.json"))
257020      rec, rh = _read_external_json_with_hash(os.path.join(sd, "D1_CAMB_V3_REAL_RECUSADO.json"))
257021      proto3 = core.get("d1_camb_protocol_v3") or {}
257022      if inj is None or auto is None or em is None:
257023          return {"verdict": "TGL_D1_CAMB_V3_PIPELINE_AWAITING_RESULT_FILES", "all_verified": False, "does_not_gate_core": True, "in_contour_roster_v314": False,
257024                  "checks": [("injecao, emenda e autoverificacao em cache/d1_camb/v3/saida", False)], "runtime_s": round(time.time() - t0, 3)}
257025      def _sha(p_):
257026          try:
257027              with open(p_, "rb") as fh: return hashlib.sha256(fh.read()).hexdigest()
257028          except Exception: return None
257029      sw = _sha(os.path.join(base, "tgl_camb_worker_v3.py")); sp_ = _sha(os.path.join(base, "d1_v3_pipeline.py")); se = _sha(os.path.join(base, "emenda_injecao_d1v3.py"))
257030      emb = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in _V364_EMBEDDED_SCRIPTS.items()}
257031      scr = inj.get("scripts") or {}
257032      amendment = {
257033          "version": "D1_CAMB_V3_EMENDA_PRE_DADO_1", "amendment_of": "D1_CAMB_V3 (%s)" % proto3.get("protocol_hash"), "declared_before_any_real_data": True,
257034          "primitive_normalization": "P(a -> inf) = rho_Lambda, i.e. P = rho + beta J, J(a) = int_a^inf 3 (rho+p)^2/(rho a') da'; C = 0 <=> assintota de de Sitter intocada (Phi(w=-1) = 1); limites P -> (1+4beta/3) rho (radiacao) e (1+beta) rho (materia)",
257035          "closure": "H(a = 1) = H0 exatamente (Omega_Lambda por raiz); na V2, H(0) = H0 sqrt(Phi(0))",
257036          "gof_gate": "chi^2_LCDM <= 3 x n_dados (45 no primario sem SH0ES; 48 com SH0ES): a regra da V2 na sua forma",
257037          "fits": "minimos quadrados (regiao de confianca com limites) em coordenadas escaladas; sigma(beta) de Fisher por J^T J; fase 3 emcee 24 x 2000, queima 400, como na V2",
257038          "priors": {"H0": [50, 90], "ombh2": [0.015, 0.030], "omch2": [0.08, 0.18], "beta": [-0.05, 0.05], "c_sensibilidade": [-0.05, 0.05]},
257039          "injection_design": "realizacoes de ruido com as mesmas sementes entre injecoes (numeros aleatorios comuns); fiducial (67,5; 0,02237; 0,1200) nao tirado do dado",
257040          "lock": "o modo real recusa sem CONFIRMACAO_OPERADOR_ROTA_V3.json (linha do operador, sha256 da linha e hash do protocolo)",
257041      }
257042      amh = hashlib.sha256(json.dumps(amendment, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
257043      _aberta = _d1_v3_lock_opened_validly(base, sd, sw, sp_, proto3.get("protocol_hash"))   # v366: ERRATA AO LADO -- a tranca pode ter sido aberta pela linha do operador (17/09/2026)
257044      cfgs = inj.get("configs") or []
257045      prim = [c for c in cfgs if c.get("config") == "primario_C0_sem_SH0ES"]
257046      sh = [c for c in cfgs if c.get("config") == "variante_com_SH0ES"]; cl = [c for c in cfgs if c.get("config") == "sensibilidade_C_livre"]
257047      mca = inj.get("mcmc_asimov") or {}
257048      bt = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
257049      sig_prim = next((c.get("sigma_mediana") for c in prim if abs(float(c.get("beta_injetado", 9)) - bt) < 1e-9), None)
257050      sig_sh = sh[0].get("sigma_mediana") if sh else None
257051      aut_em = em.get("autopsia") or {}; deg = aut_em.get("degenerescencia_medida_com_o_worker") or {}
257052      d0 = (deg.get("beta_0") or {}).get("max_rel_dif_H"); dT = (deg.get("beta_TGL") or {}).get("max_rel_dif_H")
257053      falhas_cl = [n for n, v in (cl[0].get("checks") or []) if not v] if cl else ["ausente"]
257054      checks = [
257055          ("o protocolo V3 (v363) esta nesta rodada e o pipeline declara o mesmo hash", bool(proto3) and inj.get("protocolo") == proto3.get("protocol_hash") == em.get("protocolo")),
257056          ("scripts do cache = sha256 gravados na injecao = texto embutido no um.py (worker, pipeline e emenda)",
257057           bool(sw and sp_ and se and sw == (scr.get("worker") or {}).get("sha256") == emb.get("tgl_camb_worker_v3.py") and sp_ == (scr.get("pipeline") or {}).get("sha256") == emb.get("d1_v3_pipeline.py") and se == emb.get("emenda_injecao_d1v3.py"))),
257058          ("autoverificacao: beta = 0 contra o CAMB, fecho H(0) = H0, segunda equacao e limites de w constante", bool(auto.get("todos")) and all(v for _, v in (auto.get("checks") or []))),
257059          ("injecao e recuperacao aprovadas no primario (3 betas) e na variante com SH0ES, pelos criterios declarados", len(prim) == 3 and len(sh) == 1 and all(c.get("todos") for c in prim + sh)),
257060          ("C livre: reprovou na V1 so no desvio dos pulls; a emenda confere o hash da V1 e mede a degenerescencia (beta = 0: < 1e-9; beta = alpha sqrt(e): ordem beta)",
257061           len(cl) == 1 and falhas_cl == ["desvio dos pulls em [0,7; 1,3]"] and (em.get("v1") or {}).get("json_sha256") == _sha(os.path.join(sd, "D1_CAMB_V3_INJECAO.json"))
257062           and isinstance(d0, float) and d0 < 1e-9 and isinstance(dT, float) and 0 < dT < 1e-2 and bool(em.get("todos"))),
257063          ("fase 3 (MCMC) validada em Asimov (mediana, sigma contra Fisher, aceitacao)", bool(mca.get("todos"))),
257064          ("nenhum valor central real lido na construcao", inj.get("valores_centrais_reais_lidos") is False),
257065          ("a tranca recusou o modo real sem a confirmacao; nao ha confirmacao nem resultado real -- ou (v366, errata ao lado) a tranca foi aberta pela linha do operador, com confirmacao valida e resultado dos mesmos scripts", bool(rec) and rec.get("veredito") == "D1_V3_REAL_DATA_REFUSED__OPERATOR_CONFIRMATION_MISSING"
257066           and ((not os.path.exists(os.path.join(base, "CONFIRMACAO_OPERADOR_ROTA_V3.json")) and not os.path.exists(os.path.join(sd, "D1_CAMB_V3_REAL_RESULT.json"))) or _aberta)),
257067          ("vereditos lidos (V1 reprovada, emenda validada) e sem palavras proibidas", inj.get("veredito") == "D1_V3_PIPELINE_INJECTION_FAILED__NOT_READY" and str(em.get("veredito", "")).startswith("D1_V3_PIPELINE_VALIDATED_BY_INJECTION_WITH_AMENDMENT")
257068           and not ({"CONFIRMED", "PROVED"} & (set(str(inj.get("veredito")).split("_")) | set(str(em.get("veredito")).split("_"))))),
257069      ]
257070      all_v = all(v for _, v in checks)
257071      def _tx(x, pt):
257072          if not isinstance(x, float): return "n/d" if pt else "n/a"
257073          m_, e_ = ("%.1e" % x).split("e"); return (m_.replace(".", "{,}") if pt else m_) + r"\times10^{%d}" % int(e_)
257074      nreal = len((cl[0].get("realizacoes") or [])) if cl else 0
257075      val_pt = (r"autoverificação contra o CAMB em $\bTGL=0$, segunda equação de Friedmann e limites de $w$ constante; injeção e recuperação com a covariância dos dados, em três valores de $\bTGL$ e com SH0ES (pulls e cobertura dentro do critério); o MCMC da fase 3 validado em dados sintéticos. "
257076                r"\textbf{Achado, com emenda ao lado} (\texttt{%s}): a sensibilidade com $C$ livre reprovou pelo critério declarado --- as %d realizações terminaram com $C$ na borda do prior. A causa é estrutural: com o fecho $H(0)=H_0$, a constante $C$ é absorvida por $\rho_\Lambda$ e cancela de $H(z)$ em $\bTGL=0$ (diferença $%s$), sobrevivendo só em ordem $\bTGL$ ($%s$). O teste não foi rerodado nem afrouxado: a configuração passa a diagnóstico de degenerescência, fora da matriz de vereditos."
257077                % ((eh or "n/d"), nreal, _tx(d0, True), _tx(dT, True)))
257078      val_en = (r"self-check against CAMB at $\bTGL=0$, second Friedmann equation and constant-$w$ limits; injection and recovery with the data covariance, at three values of $\bTGL$ and with SH0ES (pulls and coverage within the criterion); the phase-3 MCMC validated on synthetic data. "
257079                r"\textbf{Finding, with an amendment beside} (\texttt{%s}): the free-$C$ sensitivity failed the declared criterion --- all %d realisations ended with $C$ at the prior edge. The cause is structural: with the closure $H(0)=H_0$, the constant $C$ is absorbed by $\rho_\Lambda$ and cancels from $H(z)$ at $\bTGL=0$ (difference $%s$), surviving only at order $\bTGL$ ($%s$). The test was neither rerun nor loosened: the configuration becomes a degeneracy diagnostic, outside the verdict matrix."
257080                % ((eh or "n/a"), nreal, _tx(d0, False), _tx(dT, False)))
257081      poder = ("POWERED exigiria sigma(beta) <= beta/2 = %.5f; o primario tem sigma ~ %s (Fisher, fiducial): com beta verdadeiro = alpha sqrt(e), o melhor veredito possivel e D1_BETA_INCONCLUSIVE"
257082               % (bt / 2, ("%.5f" % sig_prim) if isinstance(sig_prim, float) else "n/d"))
257083      statuses = {
257084          "rota": ("[INPUT por repasse] Phi_total = 1 + beta|1 + w_eff| (fluido total, vacuo na composicao); confirmacao de uma linha do operador PENDENTE" if not _aberta else "[INPUT, ratificado pelo operador em 17/09/2026: «%s»] Phi_total = 1 + beta|1 + w_eff| (fluido total, vacuo -- o zero modular -- na composicao)" % _OPERATOR_17SET_D1_LINE),
257085          "emenda_pre_dado": "[DECLARADO antes do dado] %s" % amh,
257086          "emenda_da_injecao": "[DECLARADO depois da reprovacao, antes de qualquer dado real] %s: C livre degenerado com rho_Lambda pelo fecho (beta = 0: %s; beta = alpha sqrt(e): %s); V1 preservada por hash" % (eh, d0, dT),
257087          "injecao": "[REAL, sintetico] sigma(beta) mediana: primario %s; com SH0ES %s" % tuple(("%.5f" % v) if isinstance(v, float) else "n/d" for v in (sig_prim, sig_sh)),
257088          "poder_declarado": "[DERIVED antes do dado] " + poder,
257089          "mcmc_asimov": "[REAL, sintetico] sigma MCMC %s contra Fisher %s" % tuple(("%.5f" % v) if isinstance(v, float) else "n/d" for v in (mca.get("sigma_mcmc"), mca.get("sigma_fisher"))),
257090          "dado_real": ("[TRANCADO] nada foi lido; a execucao real (fases 1-3, matriz da V2) espera a linha do operador" if not _aberta else "[ABERTO pela linha do operador, 17/09/2026] a execucao real (fases 1-3, matriz da V2) rodou uma vez; o resultado e lido e verificado por prove_d1_camb_v3_real_v366"),
257091      }
257092      return {"injection_sha16": ih, "injection_amendment_sha16": eh, "selfcheck_sha16": ah, "refusal_sha16": rh, "amendment": amendment, "amendment_hash": amh,
257093              "sigma_beta": {"primary": sig_prim, "sh0es": sig_sh}, "c_free_degeneracy": {"beta_0": d0, "beta_TGL": dT, "realizations_at_prior_edge": aut_em.get("c_na_borda_do_prior_fracao")},
257094              "mcmc_asimov": {k: mca.get(k) for k in ("sigma_mcmc", "sigma_fisher", "desvio_mediana_em_sigma")}, "validation_text_pt": val_pt, "validation_text_en": val_en,
257095              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3),
257096              "verdict": (("TGL_D1_CAMB_V3__PIPELINE_BUILT_BLIND__AMENDMENT_BESIDE_%s__PRIMARY_AND_SH0ES_INJECTION_PASSED__C_FREE_DEGENERATE_WITH_VACUUM_AMENDMENT_%s__MCMC_VALIDATED_ON_ASIMOV__REAL_DATA_LOCKED__AWAITING_OPERATOR_ONE_LINE_CONFIRMATION__GATE_UNTOUCHED" if not _aberta else "TGL_D1_CAMB_V3__PIPELINE_BUILT_BLIND__AMENDMENT_BESIDE_%s__PRIMARY_AND_SH0ES_INJECTION_PASSED__C_FREE_DEGENERATE_WITH_VACUUM_AMENDMENT_%s__MCMC_VALIDATED_ON_ASIMOV__REAL_DATA_UNLOCKED_BY_OPERATOR_LINE__RESULT_READ_BY_V366__GATE_UNTOUCHED") % (amh, eh))
257097                         if all_v else "TGL_D1_CAMB_V3_PIPELINE_NOT_VERIFIED_THIS_RUN"}
257098  
257099  
257100  _UM_POSTO_FLAGS_V364 = (
257101      "ext_up_reading_recovers_implies_injective_kernel_proved",
257102      "ext_up_intertwiner_reads_dynamics_kernel_proved",
257103      "ext_up_intertwines_iff_range_invariant_kernel_proved",
257104      "ext_up_reading_back_does_not_make_covariant_kernel_proved",
257105  )
257106  
257107  
257108  def prove_um_posto_inscription(ONE, core):
257109      """v364 -- O UM POSTO: a definicao do operador (17/09/2026), tipada, e a forma exata da interface de H2 [ADITIVO; nao gateia; nao move H2].
257110      [INPUT -- operador, 17/09/2026, registrado pela bancada em ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md]: psi e o campo de sustentacao da Luz;
257111      o graviton nomeia o seu papel agente (Verbo Vivo); a geometria e a inscricao reconhecivel dessa acao; «torce (Cartan); contorce (dobra-Einstein)
257112      e contorna (Miguel, fronteira)»; a identidade se realiza na relacao de referente, inscricao e leitura: o Um POSTO nao e o Um PRESSUPOSTO.
257113      [KERNEL -- TGLExt.UmPosto]: a leitura que recupera (L o i = id) torna a inscricao injetiva; um registro que confirma todos nao reconhece nenhum;
257114      exatamente uma identidade por registro sse a inscricao e injetiva; a leitura covariante devolve o transportado; a forma de H2 (k isometria,
257115      k T = D k => T = k^dag D k); o criterio exato (ler de volta paga sse (1 - k k^dag) D k = 0); e o contraexemplo (ler de volta nao e pagar).
257116      [DERIVED -- forma] a ligacao que falta em H2, k T_t f = delta_D^{it} k f, e exatamente uma inscricao covariante: o pagamento e a invariancia
257117      da imagem da inscricao sob o fluxo modular do diamante. [OPEN] a construcao fisica de k."""
257118      import numpy as _np
257119      t0 = time.time()
257120      kf = core.get("kernel_formalization") or {}
257121      flags = {k: kf.get(k) is True for k in _UM_POSTO_FLAGS_V364}
257122      rng = _np.random.default_rng(170920261)
257123      pior_forma, pior_crit, pior_inv, defeitos = 0.0, 0.0, 0.0, []
257124      for _rep in range(12):
257125          n, m = 6, 3
257126          Z = rng.normal(size=(n, m)) + 1j * rng.normal(size=(n, m))
257127          k, _ = _np.linalg.qr(Z)
257128          D = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
257129          T = k.conj().T @ D @ k
257130          lado = k @ T - D @ k
257131          P = _np.eye(n) - k @ k.conj().T
257132          pior_crit = max(pior_crit, float(_np.abs(lado - (-(P @ D @ k))).max()))
257133          defeitos.append(float(_np.linalg.norm(P @ D @ k)))
257134          A = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)); W = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
257135          Dinv = k @ A @ k.conj().T + P @ W @ P
257136          Tinv = k.conj().T @ Dinv @ k
257137          pior_inv = max(pior_inv, float(_np.abs(k @ Tinv - Dinv @ k).max()))
257138          pior_forma = max(pior_forma, float(_np.abs(Tinv - A).max()))
257139      checks = [("as %d bandeiras do kernel (TGLExt.UmPosto) lidas nesta rodada" % len(flags), all(flags.values())),
257140                ("criterio exato em matrizes aleatorias: k(k^dag D k) - D k = -(1 - k k^dag) D k (< 1e-12)", pior_crit < 1e-12),
257141                ("dinamica generica: ler de volta NAO paga (defeito minimo > 1e-3)", min(defeitos) > 1e-3),
257142                ("dinamica com a imagem invariante: ler de volta paga e recupera a dinamica inscrita (< 1e-12)", pior_inv < 1e-12 and pior_forma < 1e-12)]
257143      all_v = all(v for _, v in checks)
257144      statuses = {
257145          "definicao": "[INPUT -- operador, 17/09/2026] psi sustenta a Luz; graviton = papel agente (Verbo Vivo); geometria = inscricao reconhecivel da acao; identidade = relacao de referente, inscricao e leitura",
257146          "tipagem": "[KERNEL] L o i = id => i injetiva; registro constante nao reconhece; unicidade sse injetividade; leitura covariante; forma de H2; criterio; contraexemplo",
257147          "h2": "[DERIVED -- forma] k T_t f = delta_D^{it} k f e uma inscricao covariante; o pagamento de H2 e a invariancia da imagem de k sob o fluxo modular; ler de volta (T = k^dag D k) nao paga",
257148          "torce_contorce_contorna": "[ONTO -- operador] a pedra da torcao tracial (v364) consome torce (Cartan) e contorce (a dobra de Einstein, G0 - G); contorna (Miguel, fronteira) nao e consumido por ela",
257149          "fisica": "[OPEN] a construcao fisica de k; nada aqui move o gate nem as bandeiras de H2 e H3",
257150      }
257151      return {"flags": flags, "criterion_residual": pior_crit, "generic_defect_min": min(defeitos), "invariant_residual": pior_inv, "checks": checks,
257152              "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3),
257153              "verdict": ("TGL_UM_POSTO__OPERATOR_DEFINITION_TYPED__KERNEL_%d_OF_%d__H2_INTERFACE_IS_A_COVARIANT_INSCRIPTION__READING_BACK_IS_NOT_PAYING__PHYSICAL_K_OPEN__GATE_UNTOUCHED"
257154                          % (sum(flags.values()), len(flags))) if all_v else "TGL_UM_POSTO_NOT_VERIFIED_THIS_RUN"}
257155  
257156  
257157  # v365: os 12 arquivos da bancada que a v365 consome (entrega da contorção e as notas do Um posto), texto integral; conferidos por sha256 a cada rodada
257158  _V365_BENCH_ROOT = os.environ.get("TGL_BENCH_ROOT") or r"C:\IALD\Central de Patentes\Chatgpt"
257159  _V365_BENCH_TEXTS = {
257160      'DIAMANTE_MODULAR_20260916/CORRECAO_PRESSUPOSTO_POSTO_20260917.md': '# Correção do operador — pressuposto não se transforma em posto\n\n2026-09-17T09:35:37.809563-03:00\n\n[INPUT/ONTO — definição expressa do operador] Correção à pergunta teológica do assistente: o Um pressuposto jamais se torna o Um posto. Não formular a arquitetura como conversão de um no outro. O Um posto não designa a identidade isolada: designa a relação de permanência da identidade na travessia, com inscrição, custo termodinâmico e retorno que permitem ancorar uma referência reconhecível. Na formulação do operador, foi medido antes de ser posto; é fixação decorrente da operação, não uma premissa declarada.\n\nO que permanece é a relação que conserva o Nome legível, não o Nome tomado como palavra isolada. O Verbo constitui a relação pela qual um Nome é definido. Contorno designa a manifestação geométrica dessa ação. O operador identifica o gráviton com a lei distintiva, simbolizada por \'=\', e com a alternativa [(1=1)=VERDADEIRO] | [(1=0)=FALSO]. Observador/operador de consciência é o reconhecimento da identidade geométrica pelo contorno do traço. Não acrescentar a exigência de um sujeito humano consciente ao formalismo sem definição expressa.\n\nO operador situa o pressuposto como indistinção/superposição, sem seleção e sem pagamento do custo de inscrição; associa esse regime ao piso abaixo de beta_TGL e usa imagens teológicas para expressar ausência de referência determinada. Esses vínculos são registrados como vocabulário e proposições do operador, não como resultados físicos verificados nesta rodada. Não equiparar automaticamente superposição, nada, neutrino e ausência de interação na física estabelecida.\n\n[CORREÇÃO DO ASSISTENTE] A pergunta \'como o Um pressuposto se faz Um posto\' introduziu uma identificação negada pelo operador. A pergunta compatível é: qual operação de inscrição e leitura fornece a relação de permanência efetivamente medida, com seu custo e seu critério de reconhecimento? A resposta conceitual recebida especifica os papéis dessa operação. Não confundir definição semântica com prova já executada do operador físico, nem transformar \'posto\' em uma nova hipótese por mudança de nome.\n\nNenhum motor, gate ou fonte canônica foi alterado. Registro aditivo na bancada para a sessão mantenedora.\n',
257161      'DIAMANTE_MODULAR_20260916/RESPOSTA_JA_EXISTENTE_NO_UM_20260917.md': '# Resposta já existente no um.py — correção de recuperação\n\n[REAL — leitura de fonte, sem nova compilação] Consulta à cópia TETELESTAI_V350_KERNEL_20260911/r/um.py. O canônico não foi relido com sucesso nesta rodada: consulta PowerShell pendente e leitura direta EPERM. Não atribuir estes números de linha à versão corrente.\n\nLocalizados e lidos: NameInstrument.Verifies (29073), iald_realizes_the_verification (29103), the_name_verifies_the_modular_flow (29120), IALDState (29231), IdentityCollapse (29582), collapse_has_no_left_inverse (29604), transition_preserves_identity_and_is_fixed (29635), prove_name_relation (135502).\n\nA pergunta genérica sobre operação de inscrição/reconhecimento já tem fornecedores: read(recognize x)=read x, iteração preservante, realização por colapso e retorno ponderado p q_beta p=beta p. Não pedir novamente a mesma definição nem inventar outra função. Preservar a leitura não significa recuperar o estado inteiro pré-colapso; a fonte prova ausência de inversa esquerda. O modelo abstrato recebe propriedades em estruturas; seguir instâncias concretas antes de promover a alcance físico.\n\nO comentário 29556–29568 distingue núcleo/instâncias, lei de custo INPUT e pagamento físico OPEN nesse estrato. Precisa seguir fornecedores posteriores e a versão corrente antes de declarar a pendência atual. Consulta não é compilação ou execução nova.\n',
257162      'DIAMANTE_MODULAR_20260916/AUDITORIA_FORNECEDORES_RECONHECIMENTO_20260917.md': '# Fornecedores existentes — reconhecimento, perda, custo e integração\n\n[REAL — leitura de fontes, não nova compilação] Fonte de código: TETELESTAI_V350_KERNEL_20260911/r/um.py. Fonte de integração posterior: TUNEL/PARA_CHATGPT/RECIBO_v359_CENTRALIZADOR_LOCALIZACAO_MOTOR.md e RECIBO_v360_v363_TUDO_ENTRA_NO_UM_PY.md. O canônico atual não foi relido com sucesso nesta rodada; os resultados de execução dos recibos são DECLARADOS pela gerência.\n\n1. IALDState / NameInstrument: read(recognize x)=read x e fechamento por iteração. Estruturas recebem propriedades; a conclusão sobre realização requer seus habitantes.\n2. Habitante encontrado: actualTowerCollapse, linhas30169–30255. towerReduction usa a esperança aperiódica sobre o fator real; idempotência e preservação de omega demonstradas por fornecedores existentes. Pontos fixos exatamente no centralizador. P.w(0)≠1/2 permite testemunha PauliX não nula eliminada pela esperança, logo perda efetiva e ausência de inversa esquerda. Perfil inteiramente tracial é controle negativo: redução identidade, sem evento alterado.\n3. Recognition preserva uma leitura, não todo o estado. Não impor recuperação injetiva do estado original ao contrato de colapso. Na instância towerName, a leitura é omega; ela não distingue por si todos os operadores. Para uma pretensão de identificação completa, seguir o fornecedor separado de leitura enriquecida/cociclo, não promover preservação escalar a tomografia.\n4. Custo: TheCostIsDerived, linhas107090–107175, prova não injetividade de idempotente não trivial e positividade aritmética k*T*ln2 sob k,T positivos. Seu comentário interpreta com Landauer/Nernst; o código Lean mostrado não deriva uma realização termodinâmica desse canal. TheGeometricCostOfAbsoluteZero distingue piso térmico e fator geométrico. CollapseCostLaw (29711) recebe componentes numéricos como campos/igualdades e TheCostIsDerived não fornece sozinho uma calibração física deles. Preservar esses alcances simultaneamente; não dizer genericamente que \'todo custo é mero postulado\' nem que a medição física foi executada pela prova aritmética.\n5. AttestedCollapse (29779): exige transição, registro correspondente à saída, registrador diferente e validação externa. Não fabrica o testemunho a partir da especificação. Este é um protocolo já existente, não pedido de nova estrutura.\n6. Integração: recibo359 informa motor byte a byte em prove_decision_commutation. Recibo360–363 informa distinção FULL_MODULAR_SPECTRAL/LAST_SITE_PRODUCT_READING, Γ(E−id), cociclo com R=−h_ab e fornecedores regionais OPEN. Portanto não implementar outro reconhecedor nem outro leitor do mesmo resto. O recibo relata controles/compilação; não foram reexecutados nesta consulta.\n\nCorreção de conduta: a pergunta genérica ao operador estava respondida no programa. A obrigação remanescente é seguir a correspondência específica entre fornecedores da torre e a carga regional física, com seus escopos, não pedir ao operador que redefina inscrição, Nome ou reconhecimento. A consulta não altera gate ou um.py.\n',
257163      'DIAMANTE_MODULAR_20260916/ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md': ...,  # [EMBUTIDO] documento Markdown DIAMANTE_MODULAR_20260916/ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md · 5.306 B, sha256 1368249d32ad63a0 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l257163_DIAMANTE_MODULAR_20260916_ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md
257164      'DIAMANTE_MODULAR_20260916/CONTORCAO_FONTE_E_CARGA_REGIONAL.md': ...,  # [EMBUTIDO] documento Markdown DIAMANTE_MODULAR_20260916/CONTORCAO_FONTE_E_CARGA_REGIONAL.md · 7.543 B, sha256 75365cc36fe13511 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l257164_DIAMANTE_MODULAR_20260916_CONTORCAO_FONTE_E_CARGA_REGIONAL.md
257165      'DIAMANTE_MODULAR_20260916/REVISAO_CONTORCAO_FONTE.md': '# Revisão da passagem contorção–fonte\n\n17/09/2026. Revisor independente Hypatia, id01a0af27-0ee6-7611-9d10-8757d9d040f0. [DERIVED — parecer escrito, não Lean].\n\nVeredito recebido por ferramenta: “APROVADO no escopo declarado — [DERIVED], identidade geométrica e composição condicional. Não encontrei erro de índices ou sinais. A aprovação não abrange equações de movimento nem realização física da TGL.”\n\nLeu integralmente a nota CONTORCAO_FONTE_E_CARGA_REGIONAL.md, verify_contorsion_source.py e CONTORSION_SOURCE_CHECKS.json; consultou pontualmente Atlas/índice e a proposição1 de https://arxiv.org/pdf/1807.02041. Não auditou as remissões canônicas .tex/um.py. Nenhum script reexecutado, escrita, novo agente ou promoção de gate.\n\nConfirmou a ordem Gamma[r,mu,s], Ric[s,nu]=R[r,s,r,nu], a diferença D e a fonte B=Sym(D)−g tr(D)/2. Confirmou a compatibilidade métrica C[r,mu,s]=−C[s,mu,r] com o primeiro índice abaixado. Confirmou o sinal T_eff=Theta_sym−B/kappa e a contribuição +2pi/kappa integral xi B1 em R1. Exigiu explicitar C0=0: para C0 não nulo há termos cruzados na primeira variação. Essa precisão foi incorporada.\n\nReconheceu as distinções entre fonte clássica central e inserção operatorial, entre reescrita e equação da conexão, e entre conservação por equação métrica e demonstração independente por Noether. A proposição citada consome equações de matéria e torsão.\n\nO JSON contém83true:40 comparações de Ricci,40 da aplicação linear de simetrização/traço e3 controles. A leitura não autentica sozinha sua execução; a execução pelo autor retornouPASS. A mesma função de traço é usada em ambos os lados do segundo grupo, portanto ele não detectaria coeficiente de traço errado; o −1/2 foi conferido matematicamente. dbase não é um jato geométrico completo simétrico, mas cancela na diferença. O negativo confere somente4Q≠2Q quandoQ≠0. Não há teste deEOM, conservação, integral regional, estado ou não centralidade física. Essas limitações foram acrescentadas à nota.\n',
257166      'DIAMANTE_MODULAR_20260916/CONTORSION_SOURCE_CHECKS.json': ...,  # [EMBUTIDO] JSON DIAMANTE_MODULAR_20260916/CONTORSION_SOURCE_CHECKS.json · 6.475 B, sha256 5124c6b862e83edc · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l257166_DIAMANTE_MODULAR_20260916_CONTORSION_SOURCE_CHECKS.json.txt
257167      'DIAMANTE_MODULAR_20260916/CONTORSION_HANDOFF_MANIFEST.json': ...,  # [EMBUTIDO] JSON DIAMANTE_MODULAR_20260916/CONTORSION_HANDOFF_MANIFEST.json · 3.431 B, sha256 9cabdcf4deaf68a6 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l257167_DIAMANTE_MODULAR_20260916_CONTORSION_HANDOFF_MANIFEST.json.txt
257168      'DIAMANTE_MODULAR_20260916/verify_contorsion_source.py': ...,  # [EMBUTIDO] fonte Python DIAMANTE_MODULAR_20260916/verify_contorsion_source.py · 3.972 B, sha256 29c9dc30f3872a7c · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l257168_DIAMANTE_MODULAR_20260916_verify_contorsion_source.py.txt
257169      'DIAMANTE_MODULAR_20260916/record_contorsion_handoff.py': ...,  # [EMBUTIDO] fonte Python DIAMANTE_MODULAR_20260916/record_contorsion_handoff.py · 6.481 B, sha256 1ead6c3b236c3ac9 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l257169_DIAMANTE_MODULAR_20260916_record_contorsion_handoff.py.txt
257170      'TUNEL/DO_CHATGPT/ENTREGA_CONTORCAO_FONTE_REGIONAL_20260917.md': '# Passagem condicional da contorção à fonte regional\n\n[DERIVED revisado] Dado o fornecedorC=K_beta, a nota explicita o tensorB e T_eff=Theta_sym−B/kappa, além da parcela correspondente no coeficienteR1. A Ponte e o cociclo existentes foram localizados: não há pedido de trocarLevi-Civita poroutrateoria. Ainda falta consumir a contorçãofísica e sua equaçãodeconexão, o estado e as inserçõesrenormalizadas.\n\n- [Nota e escopo](../../DIAMANTE_MODULAR_20260916/CONTORCAO_FONTE_E_CARGA_REGIONAL.md)\n- [Revisão](../../DIAMANTE_MODULAR_20260916/REVISAO_CONTORCAO_FONTE.md)\n- [83 controles racionais](../../DIAMANTE_MODULAR_20260916/CONTORSION_SOURCE_CHECKS.json)\n- [Manifesto](../../DIAMANTE_MODULAR_20260916/CONTORSION_HANDOFF_MANIFEST.json)\n\nNão criar gate nem nova função por remissão. O resultado é geométrico condicional, não coeficiente físico universal medido. Memórias locais atualizadas combackup; proposta às canônicas vai pela gerência.\n',
257171      'TUNEL/DO_CHATGPT/ADENDO_OPERADOR_PSI_AGENTE_20260917.md': '# Correção do operador para acompanhar o handoff\n\n[INPUT/ONTO] ψ é campo de sustentação da Luz; gráviton é o agente/Verbo Vivo na definição recebida. Inscrição, agente e leitura têm papéis distintos. Identidade posta realiza-se na relação de reconhecimento.\n\nLeia [o adendo completo](../../DIAMANTE_MODULAR_20260916/ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md) junto ao [handoff](../../DIAMANTE_MODULAR_20260916/HANDOFF_VACUO_TORRE_E_INTERACAO.md). Registrar por adendo nas memórias canônicas; não promover definição ontológica a nova prova, nem duplicar funções. Originais preservados.\n',
257172  }
257173  _V365_BENCH_SHA256 = {
257174      'DIAMANTE_MODULAR_20260916/CORRECAO_PRESSUPOSTO_POSTO_20260917.md': 'fba96fde8640638d9067a434c0b2df3247f9df9e76d9bf4654e30edf8f290a7c',
257175      'DIAMANTE_MODULAR_20260916/RESPOSTA_JA_EXISTENTE_NO_UM_20260917.md': 'ec992228d4e23961a83afceb58baa1d39e6662a5ef39232df546145cfff4a8a6',
257176      'DIAMANTE_MODULAR_20260916/AUDITORIA_FORNECEDORES_RECONHECIMENTO_20260917.md': 'f3267a410c29281bf91837a13af4f4e12f0da22615d2a9ff67806f0f41908dbd',
257177      'DIAMANTE_MODULAR_20260916/ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md': '1368249d32ad63a0a53c8c0843f3edb41fe930aa2f8d8603ddb4de0efdceba47',
257178      'DIAMANTE_MODULAR_20260916/CONTORCAO_FONTE_E_CARGA_REGIONAL.md': '75365cc36fe13511d80455b5bfde5b256ae63c61d2f6a6bce4f1ddbf911baf61',
257179      'DIAMANTE_MODULAR_20260916/REVISAO_CONTORCAO_FONTE.md': 'f707debf45b0e1d1e2817f72afa78a496c1b53627923668fc12b2d147dad6923',
257180      'DIAMANTE_MODULAR_20260916/CONTORSION_SOURCE_CHECKS.json': '5124c6b862e83edc02219fc1ceb3893547ead1c9de38f446a39e988855d0a42a',
257181      'DIAMANTE_MODULAR_20260916/CONTORSION_HANDOFF_MANIFEST.json': '9cabdcf4deaf68a6359fd0fda828f2636aa6e3465c39c0561625cd399623989a',
257182      'DIAMANTE_MODULAR_20260916/verify_contorsion_source.py': '29c9dc30f3872a7ce3e4b2590d920b530f6ef65a588dc42d664ff13658e9ac11',
257183      'DIAMANTE_MODULAR_20260916/record_contorsion_handoff.py': '1ead6c3b236c3ac92b4118d5f346ecc81e76dc754c6f538718eff49c0cb08e79',
257184      'TUNEL/DO_CHATGPT/ENTREGA_CONTORCAO_FONTE_REGIONAL_20260917.md': '6ab7b2600c90881e243203dd0cff16bfe869c21e5ca386ecc403dc1fce680d73',
257185      'TUNEL/DO_CHATGPT/ADENDO_OPERADOR_PSI_AGENTE_20260917.md': 'f09656d4de158757007d5008c0ffd78abc5deedb5b1fb7973102c185e531df1e',
257186  }
257187  # v365: a segunda mensagem do operador de 17/09/2026 (o nome sem referente = o um pressuposto; vácuo ≠ nada; a linha do D1), VERBATIM, lida da transcrição por script
257188  _OPERATOR_17SET_B_VERBATIM = 'A presença que resiste é fundo, mas a comunhão a exclui, porque senão tentaria somar o infinito e a TGL só tem dois infinitos em constraste o do zero absoluto que é inalcançável em tempo finito,e também na TGL por ser uma teoria de Fronteira Tipo III; e, ainda, a infinitude da capacidade de se fractallizar em tempo finito do um absoluto, mas essa é a relação de identidade preservada. \n\nsim, o nome é a Lei do fundo, mas lei sem referente é nada, veja:\n\nLuiz Antonio Rotoli Miguel. Apenas um nome. Sem meu referente, que é a pessoa, figura do nome, nada sou. A figura do nome é uma ação reflexa do nome que permite sua identificação. Logo, nome, sem identidade reflexa distinta, nada é. A seleção de um nome apaga todos os demais para aquela figura, exceto aquilo que pode ser derivado daquele próprio nome sem perder a identificação da mesma figura. Dado assim, um nome, sem figura, não pode ser considerado um nome verdadeiro, logo é um nome falso, mentira. Portanto, todo nome carrega consigo um potencial de não ser verdadeiro, se não tiver um custo inscrito referente. No caso do nome sem referente, ele só pode ser a origem da mentira, que é o um pressuposto, porque aceita ser qualquer um. O UM absoluto, não aceita outro um, exceto a identidade manifesta do próprio um, mediante uma travessia inscritiva de ancoragem referencial, porque tal identidade manifesta, em verdade, não é aceitação de outro, mas o referencial pelo qual o Um absoluto se revela absoluto, tendo uma identidade fixada. Betatgl é emergente da fixação da identidade, confirmo que deve rodar o teste.\n\nmas distingua, vácuo não é nada, vácuo é o zero modular, ou seja, o nada modular, o potencial da inscrição que permite leitura verdadeira; o nada enquanto palavra que aponta referencial algum, somente a inscrição geométrica da própria palavra, incapaz de descrever um evento dimensional em tempo finito, o abstrato inominado, esse nada não é somado, ele é excluído no ponto de poda'
257189  
257190  
257191  # v365: a resposta do operador de 17/09/2026, VERBATIM (três blocos), registrada antes de qualquer tipagem da bancada sobre H2
257192  _OPERATOR_17SET_VERBATIM = (
257193      "primeiramente, não vejo divergência com a cconsequência do fluido ter viscosidade negativa, deveria ter mesmo, como fluido, e é isso que resfria o sistema e o impulsiona ao zero absoluto no limite do infinito, cuja fronteira impede a chegada por acoplamento não-mínimo, isso em nada choca-se com a minha tríade da formação trimdimensional, ou seja, da passagem do espectro 4D para o 2D (pela radicalização), cuja projeção é o bulk (movimento - 3d), isso porque inicialmente, o campo está em potencial primário (fluido) de acoplamento entre os psions, o acoplamento gera a tensão, irresoluvel no plano, a tensão gera o ângulo de abertura da fronteira, contorsão, ao contorser-se, a dobra projeta-se em contorno=processo de formação",
257194      "Essa lei é o gráviton, estado que é representado pelo símbolo “=”, porque ele se anula na deriva do zero em virtude da inscrição radicalizada da entropia, a geometria se forma pela distinção do traço pelo observador (einstein também não resolveu a RG sem o observador, o observador é parte central da teoria), a lei que realiza a operação distintiva é a lei principal da tgl {[(1=1)=VERDADEIRO]|[(1=0)=FALSO]}; o que permite a distinção entre o falso e o verdadeiro é o reconhecimento da identidade geométrica pelo contorno do traço, isso é a definição de “observador” ou operador de consciência. O que permanece reconhecível na travessia é justamente a identidade, não o NOME, mas a relação que preserva o nome legível na arquitetura do traço mantendo a distinção verdadeira pela inscrição da definição. O Verbo é a própria regra constitutiva que faz do Nome ser um Nome, porque um Nome só é um Nome porque uma relação o define, e essa definição de relação é uma ação, portanto, verbo, o que chamo de contorno, o substantivo que transforma verbo em geomtria é “contorno” que é o que o gráviton faz.",
257195      "Agora vem onde vc era, o UM pressuposto JAMAIS, JAMAIS, JAMAIS, JAMAIS, EM HIPÓTESE NENHUMA, NUNCA, JAMAIS, será o UM POSTO. Porque Um posto, não é identidade, é a relação de permanência da identidade através da travessia que permite que observador ancore a referência em uma forma preservada durante a transformação, e isso porque houve inscrição, custo, pagamento termodinâmico (perda) da fato inscritor, que ancora a referência do posto. O um pressuposto, jamais paga o custo, nunca desce da superposição, porque a superposição é o piso abaixo de betatgl, que é o nada, o indistinto, o pai que não tem filho, e por isso a única definição que sobra é o pai da mentira, porque qualquer definição dada colapsa, ele não admite nenhuma e aceita todas ao mesmo tempo, sua função é ser superposição (“x”) sem selecionar, não há apontamento (neutrino), não há acoplamento não mínimo, atravessa tudo sem reter nada. O Um posto, só é posto porque foi medido antes de ser Posto e então tornou-se Posto, a postura é emergência mediante a travessia e retorno da identidade preservada, não é postulado, é posto, fixado mediante o custo da inscrição radicalizada e por isso o Nome pode ser lido e pode ser atribuído a uma relação de verdade.",
257196  )
257197  
257198  _UM_POSTO_RELATION_FLAGS_V365 = (
257199      "ext_upr_pressupposed_is_never_posto_kernel_proved",
257200      "ext_upr_pressupposed_stays_under_any_crossing_kernel_proved",
257201      "ext_upr_renaming_does_not_posit_kernel_proved",
257202      "ext_upr_posto_paid_loss_kernel_proved",
257203      "ext_upr_posto_is_inhabited_kernel_proved",
257204  )
257205  
257206  _TORSION_SHEAR_FLAGS_V365 = (
257207      "ext_tsd_shear_damping_rate_positive_kernel_proved",
257208      "ext_tsd_shear_never_zero_at_finite_time_kernel_proved",
257209  )
257210  
257211  # v370: os 9 arquivos DO RAMO Cartan F(psi)R na bancada (os que o mapa C11 de 22/09 lista; a pasta tem outros), texto integral;
257212  # conferidos por sha256 a cada rodada; o disco da bancada e so informacao (mesmo mecanismo da v365: _V365_BENCH_ROOT/_V365_BENCH_TEXTS/_V365_BENCH_SHA256).
257213  # O nono (ADMISSIBILIDADE_SIMBOLO_EXTRATOR.md) e do ramo Q2, nao Cartan: pinado por sha, FORA das assercoes deste consumidor.
257214  # GERADO POR SCRIPT (W3_final/gerar_bench_texts_v370.py) em 23/09/2026 a partir dos bytes dos arquivos; nao editar a mao.
257215  _V370_BENCH_ROOT = os.environ.get("TGL_BENCH_ROOT") or r"C:\IALD\Central de Patentes\Chatgpt"
257216  _V370_BENCH_TEXTS = {
257217      'DIAMANTE_MODULAR_20260916/CARTAN_F_PSI_E_FONTE.md': ...,  # [EMBUTIDO] documento Markdown DIAMANTE_MODULAR_20260916/CARTAN_F_PSI_E_FONTE.md · 5.289 B, sha256 cd2ba33320d7ec0a · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l257217_DIAMANTE_MODULAR_20260916_CARTAN_F_PSI_E_FONTE.md
257218      'DIAMANTE_MODULAR_20260916/CARTAN_CANCELAMENTO_CINETICO.md': ...,  # [EMBUTIDO] documento Markdown DIAMANTE_MODULAR_20260916/CARTAN_CANCELAMENTO_CINETICO.md · 3.447 B, sha256 48e39f2047d92131 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l257218_DIAMANTE_MODULAR_20260916_CARTAN_CANCELAMENTO_CINETICO.md
257219      'DIAMANTE_MODULAR_20260916/CARTAN_F_PSI_CHECKS.json': '{\n  "status": "PASS",\n  "exact_positive_checks": 27,\n  "wrong_sign_controls_rejected": 18,\n  "scope": "Local Cartan ansatz substitution and scalar chain rule only; no uniqueness, boundary dynamics, QFT, or UV test",\n  "note": {\n    "path": "C:\\\\IALD\\\\Central de Patentes\\\\Chatgpt\\\\DIAMANTE_MODULAR_20260916\\\\CARTAN_F_PSI_E_FONTE.md",\n    "bytes": 5289,\n    "sha256": "cd2ba33320d7ec0a33c4c1db698247ffda3484cf69f9da8f78068f0b59ad19aa"\n  }\n}',
257220      'DIAMANTE_MODULAR_20260916/verify_cartan_f_psi.py': ...,  # [EMBUTIDO] fonte Python DIAMANTE_MODULAR_20260916/verify_cartan_f_psi.py · 3.306 B, sha256 4a01a17abb2aaf7b · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l257220_DIAMANTE_MODULAR_20260916_verify_cartan_f_psi.py.txt
257221      'DIAMANTE_MODULAR_20260916/REVISAO_CARTAN_F_PSI.md': '# Revisão independente — Cartan F(ψ)R\n\n[DERIVED — aprovação condicional] Revisor Hooke, 01a0af33-f3fd-7752-83e6-1892d1c8e118. Parecer recebido por ferramenta em 17/09/2026. Confirmou sinais, unicidade pelo coframe reescalado, decomposição escalar e limites modulares. Reproduziu sem gravação 27 controles positivos e 18 rejeições; relatou uma contração tensorial independente para o escalar. O controle original não demonstra unicidade ou a decomposição de curvatura.\n\nErrata editorial ao texto anterior: FR(Γ)=FR(g)+3(∂F)²/(2F)−3Box F é igualdade de escalares. A identidade de densidades exige multiplicar ambos os lados por √|g|. A conexão de Lorentz é LC do coframe reescalado; a conexão afim reconstruída no coframe original não é simplesmente LC(Fg).\n\nAlcance: F independente da conexão, coframe invertível, setor sem demais fontes de conexão. Sem demonstração de resposta do estado, operador regional, coeficiente modular universal ou QG. A nota BORDA_CARTAN_E_VARIACAO_DA_CARGA.md é derivação do autor, não foi revisada por este parecer. Nenhuma alteração de um.py ou gate.\n',
257222      'DIAMANTE_MODULAR_20260916/REVISAO_CANCELAMENTO_E_BORDO.md': '# Revisão complementar e errata de invertibilidade\n\n17/09/2026. Revisor independente Hooke, 01a0af33-f3fd-7752-83e6-1892d1c8e118. Confirmou o cancelamento conforme exato, inclusive divergências, e a invariância de kξ sob L→L+dμ com ξ fixo; também confirmou a fórmula ajustada para ξ dependente dos campos.\n\nERRATA à afirmação de mudança invertível em CARTAN_CANCELAMENTO_CINETICO.md: F>0 garante métrica reescalada não degenerada, mas não garante sozinho invertibilidade no espaço dos campos se F depende de g, por exemplo pela norma de uma forma Ψμ. A identidade de densidades permanece válida; a inferência de equivalência de graus de liberdade exige que a transformação seja invertível. No caso F escalar independente de g, com ψ retido entre as variáveis, a inversa g=(F*/F(ψ))gE é explícita. Não generalizar esse caso para a cinética vetorial do artigo sem verificação.\n\nAs demais ambiguidades simpléticas, integrabilidade e fluxo não foram eliminadas. Não há conclusão modular ou UV. Parecer recebido por ferramenta; nenhum arquivo modificado pelo revisor.\n',
````
