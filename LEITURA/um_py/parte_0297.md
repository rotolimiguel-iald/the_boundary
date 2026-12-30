<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 297 de 542 · reading edition, part 297 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 279.941 a 280.524 do um.py; bytes [64838692, 65013954) da fonte (o original exato desta faixa: `curl -L -r 64838692-65013953 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_d1_camb_protocol_v3` (l. 280.008), `_V364_EMBEDDED_SCRIPTS` (l. 280.049), `_TRACIAL_TORSION_FLAGS_V364` (l. 280.061), `prove_tracial_torsion_supplier` (l. 280.072), `prove_small_diamond_lattice` (l. 280.211), `prove_d1_camb_v3_pipeline` (l. 280.335), `_UM_POSTO_FLAGS_V364` (l. 280.430), `prove_um_posto_inscription` (l. 280.438), `_V365_BENCH_ROOT` (l. 280.488), `_V365_BENCH_TEXTS` (l. 280.489), `_V365_BENCH_SHA256` (l. 280.503), `_OPERATOR_17SET_B_VERBATIM` (l. 280.518) e mais 1
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0296.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0298.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0297.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
279941              row["z_symmetric"] = (c["pred"] - c["obs"]) / c["sigma_symmetric"]; row["sigma_symmetric"] = c["sigma_symmetric"]
279942          zs.append(row)
279943      aside = [{"id": c["id"], "z_side": (c["pred"] - c["obs"]) / c["sigma"], "note": c["note"]} for c in inv
279944               if c.get("rule") == "A7_DEPENDENTE" and num(c.get("obs")) and num(c.get("sigma")) and num(c.get("pred")) and c["sigma"] > 0]
279945      zmax = max((abs(r["z_side"]) for r in zs), default=None)
279946      dom = max(zs, key=lambda r: abs(r["z_side"]))["id"] if zs else None
279947      dom_row = next((r for r in zs if r["id"] == dom), None)
279948      tie_z_used = "symmetric" if (tie_z == "symmetric" and dom_row is not None and "z_symmetric" in dom_row) else "side"
279949      z_tie = abs(dom_row["z_symmetric"]) if (tie_z_used == "symmetric") else zmax
279950      tie = bool(z_tie is not None and abs(z_tie - z_max) <= delta_tie)
279951      consistent = bool(zmax is not None and zmax < z_max and not tie)
279952      d3r = core.get("d1_camb_v3_real_v366") or {}
279953      rite = {"channel": "d1_camb_v3_beta", "at_threshold": d3r.get("at_threshold"), "z_symmetric": d3r.get("z_alpha_sqrt_e"),
279954              "band_INPUT": "abs(z_sim - 3.0) < 0.1 (prove_d1_camb_v3_real_v366, banda no_limiar; [INPUT do rito v366], nao erro de Monte Carlo calculado)",
279955              "rite_reading_read_from_core": (d3r.get("statuses") or {}).get("ressalvas"),
279956              "note": "banda declarada pelo rito do canal sobre o z SIMETRICO; a V3 a le e exibe; se o veredito da V3 discorda dela, a discordancia vem de (tie_z, delta_tie) [INPUT, decisao D2 do operador] e fica dita em v3_verdict_differs_from_rite_band"}
279957      thr = 1e-30
279958      P_prim = prim["P_all"] if (prim and prim.get("applicable")) else None
279959      excluded = bool(P_prim is not None and P_prim < thr)
279960      q = V("qg_closure"); ff = q.get("formal_flags") or {}; lc = V("bench_lean_controls"); ix = V("the_iald_index")
279961      kc = {"met": bool(ff) and all(bool(v) for v in ff.values()) and bool(lc.get("all_verified")), "formal_flags": ff,
279962            "bench_lean_controls_all_verified": bool(lc.get("all_verified")), "bench_lean_controls_verdict": lc.get("verdict"),
279963            "the_iald_index": {k: ix.get(k) for k in ("n_nomes", "n_arquivos", "n_ausentes", "n_ambiguos", "all_verified", "verdict")},
279964            "gate_verdict": (q.get("gate") or {}).get("verdict"), "full_static_witness_exists": (q.get("gate") or {}).get("full_static_witness_exists")}
279965      boolean_v3 = bool(kc["met"] and len(det) >= 1 and excluded and consistent)
279966      needed = None
279967      if P_prim is not None and 0.0 < P_prim < 1.0 and det:
279968          per = P_prim ** (1.0 / len(det))
279969          needed = math.ceil(math.log(thr) / math.log(per)) if 0.0 < per < 1.0 else None
279970      if not kc["met"]:
279971          outcome = "KERNEL_CONDITION_NOT_MET"
279972      elif not det:
279973          outcome = "INCONCLUSIVE_NO_DETECTED_CHANNEL"
279974      else:
279975          outcome = "JOINT_COINCIDENCE_V3_%s_AT_THRESHOLD__%s" % ("EXCLUDED" if excluded else "NOT_EXCLUDED", "AT_THRESHOLD" if tie else ("CONSISTENT" if consistent else "INCONSISTENT"))
279976      appl = [g["P_all"] for g in grid if g.get("applicable")]
279977      rule_counts = {}
279978      for c in inv:
279979          rule_counts[str(c.get("rule"))] = rule_counts.get(str(c.get("rule")), 0) + 1
279980      checks = [("o protocolo V3 existe e foi hasheado antes desta conta", bool(ph)),
279981                ("o inventario herda o da V1 desta rodada e acrescenta so chaves lidas do core (nenhum obs/sigma/pred digitado; as notas podem citar numeros que conferem, marcados [DECLARADO])", len(inv) >= (v1.get("n_inventory") or 0) and len(inv) > 0),
279982                ("o D1 lido e' a V3 real (v366), nao a V2", any(c["id"] == "d1_camb_v3_beta" and c["admissible"] for c in inv) and not any(c["id"] == "d1_camb_v2_beta" and c["admissible"] for c in inv)),
279983                ("um canal por grupo de dependencia (Pantheon ao lado)", not any(c["id"] == "pantheon_beta" and c["admissible"] for c in inv)),
279984                ("o fator MCMC esta declarado e nao pontua", any(c["id"] == "mcmc_cruz_coherence" and not c["admissible"] for c in inv)),
279985                ("a condicao de kernel foi lida", "met" in kc),
279986                ("a grade inteira de nulos x N emitida", len(grid) == 12),
279987                ("nenhum veredito proibido", outcome in (proto.get("allowed_verdicts") or []) and "CONFIRMED" not in outcome)]
279988      all_v = all(v for _, v in checks)
279989      return {"protocol_hash": ph, "beta_runtime": beta, "n_inventory": len(inv), "inventory": inv, "rule_counts": rule_counts,
279990              "admissible_v3": [c["id"] for c in adm], "detected": [c["id"] for c in det], "consistency": zs, "aside_A7": aside,
279991              "max_abs_z": zmax, "dominant_channel": dom, "z_max_threshold_INPUT": z_max, "delta_tie_INPUT": delta_tie, "tie_z_INPUT": tie_z, "tie_z_used": tie_z_used, "z_tie_used": z_tie, "tie": tie, "consistent": consistent,
279992              "rite_declared_band": rite, "v3_verdict_differs_from_rite_band": bool(rite.get("at_threshold") is True and outcome.endswith("__INCONSISTENT")),
279993              "grid": grid, "primary": prim, "P_all_range_over_applicable_grid": [min(appl), max(appl)] if appl else None,
279994              "threshold_INPUT": thr, "kernel_condition": kc, "boolean_v3": boolean_v3,
279995              "channels_needed_for_threshold_at_primary_quality": needed, "outcome": outcome, "checks": checks, "all_verified": all_v,
279996              "status_tag": "[DERIVED NAO-CEGO]",
279997              "reading": ("A V3 le todos os canais do core e os classifica em natureza, coerencia interna e condicao de kernel. So a natureza pontua. "
279998                          "O D1 e' a V3 real com o sigma do lado da previsao; Pantheon fica ao lado (mesmo DESI DR1 BAO [REAL]; fundo do Planck [DECLARADO no pipeline embutido d1_v3_pipeline.py]); o MCMC entra declarado, com a tautologia dita. "
279999                          "P_all nao muda em relacao a V2 (o D1 nao detecta); a consistencia e' decidida pelo D1 V3 no limiar. "
280000                          "O rito do D1 V3 gravou at_threshold = %s (banda 0,1 sobre o z simetrico); a V3 aplicou delta_tie = %g sobre o z %s [INPUT, decisao D2 do operador]; o veredito da V3 discorda da banda do rito: %s."
280001                          % (rite.get("at_threshold"), delta_tie, tie_z_used, bool(rite.get("at_threshold") is True and outcome.endswith("__INCONSISTENT")))),
280002              "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3),
280003              "verdict": ("TGL_JOINT_COINCIDENCE_V3__RESULT__%s__DETECTED_%d__P_ALL_PRIMARY_%s__MAX_Z_%s__BOOLEAN_%s__NOT_BLIND__GATE_UNTOUCHED"
280004                          % (outcome, len(det), ("%.1e" % P_prim).replace(".", "P").replace("-", "M") if isinstance(P_prim, float) else "NA",
280005                             ("%.3f" % zmax).replace(".", "P") if zmax is not None else "NA", boolean_v3)) if all_v else "JOINT_COINCIDENCE_V3_RESULT_NOT_SEALED_THIS_RUN"}
280006  
280007  
280008  def prove_d1_camb_protocol_v3(ONE, core):
280009      """v363 -- O PROTOCOLO V3 DO D1, PRE-REGISTRADO [ADITIVO; nao gateia; fora do contorno]. Nada e calculado: o pipeline externo da V3 (worker por primitiva)
280010      nao existe ainda; o estado e AWAITING_EXTERNAL_PIPELINE. A forma da lei do fundo e a escolha do operador por repasse literal da bancada; a confirmacao de
280011      uma linha segue pendente e, se vier diferente, a V3 e emendada AO LADO antes de qualquer dado."""
280012      t0 = time.time()
280013      v2 = core.get("d1_camb_result_v2") or {}
280014      bp = v2.get("beta_posterior") or {}
280015      protocol = {
280016          "version": "D1_CAMB_V3", "amendment_of": "D1_CAMB_V2",
280017          "status": "PRE_REGISTERED__AWAITING_EXTERNAL_PIPELINE__ROUTE_INPUT_BY_RELAY__ONE_LINE_OPERATOR_CONFIRMATION_PENDING",
280018          "background_route_INPUT": {"choice": "fator sobre o fluido TOTAL, com o vacuo na composicao: Phi_total = 1 + beta |1 + w_eff|",
280019                                     "provenance": "RESPOSTA_012_OPERADOR_COMUNHAO_TOTAL_20260915 (repasse literal pela bancada; sha16 8934d5cfedd5ec26)",
280020                                     "w_eff_definition": "w_eff = p_total / rho_total, com rho e p somados sobre todos os fluidos do fundo, inclusive o vacuo",
280021                                     "confirmation": "PENDENTE: uma linha do operador"},
280022          "equations": {"second_friedmann": "dH/dt = -4 pi G Phi_total (rho + p)", "first_by_primitive": "H^2 = (8 pi G / 3) P + C, com dP/da = Phi_total drho/da",
280023                        "C": "[OPEN] nao provado zero (B4); primario: C = 0 como hipotese declarada; sensibilidade: C livre", "not_this": "nao e H^2 = (8 pi G/3) Phi rho do worker da V2"},
280024          "sound_horizon": "r_s e r_drag por integral de c_s/H em u = ln(1+z) (nao por reescala de epoca unica)",
280025          "data": {"primary": "Planck comprimido + DESI DR1 BAO", "SH0ES": "fora do ajuste de fundo no primario; SH0ES ao lado como variante"},
280026          "selfcheck": "|DM_TGL(beta = 0)/DM_CAMB - 1| < 5e-3 RELIDO em reasons (a V2 o declarava sem reler)",
280027          "verdict_matrix": "a da V2, inalterada", "forbidden_verdicts": ["CONFIRMED", "PROVED"],
280028          "not_blind_declaration": "fases 1 e 2 do diagnostico de 14/09 VISTAS (Delta chi^2 com r_s integral; H0 so-Planck); so a fase 3 (MCMC) permanece cega",
280029          "v2_reference": {"beta_median": bp.get("median"), "beta_sigma": bp.get("sigma"), "verdict": v2.get("verdict")},
280030          "errata_beside": ["a frase «That overestimates the shift» (Artigo A) tem a direcao errada: a reescala SUBestima o modulo do deslocamento de r_s",
280031                            "a opcao --tight-rs so existe no docstring do script de maio; o argparse nao a tem e nenhum log a usou",
280032                            "run_D1_camb do Artigo A e placeholder",
280033                            "a v349 fica amarrada ao precedente de agosto (rito de 08-10/08, integral, sem SH0ES: beta = -0,0111 +- 0,0077)"],
280034      }
280035      ph = hashlib.sha256(json.dumps(protocol, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
280036      checks = [("o resultado da V2 existe nesta rodada e fica como referencia", bool(v2)),
280037                ("rota do fundo registrada como INPUT por repasse, com a confirmacao pendente dita", "PENDENTE" in protocol["background_route_INPUT"]["confirmation"]),
280038                ("C [OPEN] com hipotese primaria e sensibilidade declaradas", "[OPEN]" in protocol["equations"]["C"]),
280039                ("NAO-CEGO declarado nas fases 1 e 2", "VISTAS" in protocol["not_blind_declaration"]),
280040                ("nada calculado: aguardando o pipeline externo", "AWAITING_EXTERNAL_PIPELINE" in protocol["status"])]
280041      all_v = all(v for _, v in checks)
280042      return {"protocol": protocol, "protocol_hash": ph, "checks": checks, "all_verified": all_v, "does_not_gate_core": True, "in_contour_roster_v314": False,
280043              "runtime_s": round(time.time() - t0, 3),
280044              "verdict": ("TGL_D1_CAMB_V3__PROTOCOL_PRE_REGISTERED_%s__TOTAL_FLUID_FACTOR_ROUTE_INPUT__OPERATOR_CONFIRMATION_PENDING__AWAITING_EXTERNAL_PIPELINE__GATE_UNTOUCHED" % ph)
280045                         if all_v else "TGL_D1_CAMB_V3_PROTOCOL_NOT_SEALED_THIS_RUN"}
280046  
280047  
280048  # v364: os scripts da gerencia que produziram o que as funcoes v364 leem por hash (texto integral; conferido contra o cache a cada rodada)
280049  _V364_EMBEDDED_SCRIPTS = {
280050      'diamante_rede.py': ...,  # [EMBUTIDO] fonte Python diamante_rede.py · 4.279 B, sha256 b8a81f5a6fe63174 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/diamante_rede/scripts/diamante_rede.py
280051      'rodada_massas_pequenas.py': '# -*- coding: utf-8 -*-\n# Rodada complementar: massas menores (mℓ = 0.001, 0.003) para separar a primeira ordem das ordens superiores.\nimport os, sys, json, time\nfrom multiprocessing import Pool\nimport diamante_rede as dr\nif __name__ == \'__main__\':\n    ells = [int(x) for x in sys.argv[1].split(\',\')]\n    mells = sys.argv[2].split(\',\')\n    tarefas = [(ell, me, s, dr.dps_para(ell)) for ell in ells for me in mells for s in (1, -1)]\n    tarefas = [t for t in tarefas if not os.path.exists(os.path.join(dr.DADOS, \'H_l%d_m%s_s%+d_d%d.npz\' % t))]\n    print(\'tarefas\', len(tarefas), flush=True)\n    with Pool(processes=min(30, len(tarefas))) as pool:\n        for r in pool.imap_unordered(dr.tarefa, tarefas):\n            print(json.dumps(r), flush=True)\n',
280052      'analisa_rede.py': ...,  # [EMBUTIDO] fonte Python analisa_rede.py · 10.934 B, sha256 02018a2248bfd0c4 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/diamante_rede/scripts/analisa_rede.py
280053      'tgl_camb_worker_v3.py': ...,  # [EMBUTIDO] fonte Python tgl_camb_worker_v3.py · 7.930 B, sha256 72032b3abe1c5377 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/d1_camb/v3/tgl_camb_worker_v3.py
280054      'd1_v3_pipeline.py': ...,  # [EMBUTIDO] fonte Python d1_v3_pipeline.py · 24.068 B, sha256 4e8f9dc33e28db79 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/d1_camb/v3/d1_v3_pipeline.py
280055      'emenda_injecao_d1v3.py': ...,  # [EMBUTIDO] fonte Python emenda_injecao_d1v3.py · 6.114 B, sha256 09840c5e443bd3b4 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/cache/d1_camb/v3/emenda_injecao_d1v3.py
280056      'verifica_torcao_tracial.py': ...,  # [EMBUTIDO] fonte Python verifica_torcao_tracial.py · 7.230 B, sha256 38dfd6b2df06d1ee · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l280056_verifica_torcao_tracial.py.txt
280057      'verifica_fluido_e_flrw.py': ...,  # [EMBUTIDO] fonte Python verifica_fluido_e_flrw.py · 6.305 B, sha256 439df2a77c27a3f8 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l280057_verifica_fluido_e_flrw.py.txt
280058  }
280059  
280060  
280061  _TRACIAL_TORSION_FLAGS_V364 = (
280062      "ext_tt_riemann_cartan_decomposition_kernel_proved",
280063      "ext_tt_quadratic_bianchi_term_zero_kernel_proved",
280064      "ext_tt_covariant_contortion_from_metric_compatibility_kernel_proved",
280065      "ext_tt_ricci_of_tracial_connection_kernel_proved",
280066      "ext_tt_einstein_closed_form_kernel_proved",
280067      "ext_tt_torsion_supplier_closed_form_kernel_proved",
280068      "ext_tt_flrw_torsion_law_kernel_proved",
280069  )
280070  
280071  
280072  def prove_tracial_torsion_supplier(ONE, core):
280073      """v364 -- O FORNECEDOR DE TORCAO EM FORMA FECHADA [ADITIVO; nao gateia; nao move H2].
280074      A Ponte escreve Gamma = Gamma_LC + K_beta com a torcao tracial-dissipativa T^a_bc = (delta^a_b V_c - delta^a_c V_b)/(n-1)
280075      («TGL estrutura torre v1», Obs. rem:bianchi-ok; V = theta_M n) e o cociclo declara T^TGL = T^materia + T^{parcial,beta} + T^{torcao/diss}
280076      com a geometria mantida de Levi-Civita. Aqui o termo T^{torcao/diss} sai em forma fechada:
280077        kappa T^tors_bd = (n-2)[nabla_(d A_b) - g_bd div A - A_b A_d - ((n-3)/2) g_bd A^2],   A = V/(n-1),
280078      com a parte antissimetrica G_[bd] = -((n-2)/2) F_db (F = dA) e a primeira identidade de Bianchi com lambda = -1.
280079      KERNEL: TGLExt.TracialTorsion (24 enunciados; as bandeiras _TRACIAL_TORSION_FLAGS_V364). RUNTIME: as mesmas formas, e as que o kernel nao
280080      cobre (Bianchi completa, leitura de fluido, FLRW), conferidas em campos polinomiais aleatorios com derivadas exatas num ponto.
280081      A escala ell de alpha = theta_M/((n-1) ell) e [INPUT]; a identificacao fisica da torcao e [OPEN]."""
280082      import numpy as _np
280083      t0 = time.time()
280084      kf = core.get("kernel_formalization") or {}
280085      flags = {k: kf.get(k) is True for k in _TRACIAL_TORSION_FLAGS_V364}
280086      rng = _np.random.default_rng(20260917)
280087  
280088      def campos(n, eps=0.25):
280089          eta = _np.diag([-1.0] + [1.0] * (n - 1))
280090          s2 = lambda M: (M + _np.swapaxes(M, 0, 1)) / 2
280091          H0 = s2(rng.normal(size=(n, n))); H1 = s2(rng.normal(size=(n, n, n)))
280092          H2 = rng.normal(size=(n, n, n, n)); H2 = s2(H2); H2 = (H2 + _np.swapaxes(H2, 2, 3)) / 2
280093          x = rng.normal(size=n) * 0.3
280094          g = eta + eps * (H0 + H1 @ x + 0.5 * _np.einsum('abkl,k,l->ab', H2, x, x))
280095          return g, eps * (H1 + _np.einsum('abkl,l->abk', H2, x)), eps * H2
280096  
280097      def levi_civita(g, dg, ddg):
280098          gi = _np.linalg.inv(g); dgi = -_np.einsum('ap,pqk,qd->adk', gi, dg, gi)
280099          Lb = _np.einsum('dcb->dbc', dg) + dg - _np.einsum('bcd->dbc', dg)
280100          dLb = _np.einsum('dcbe->dbce', ddg) + ddg - _np.einsum('bcde->dbce', ddg)
280101          return gi, dgi, 0.5 * _np.einsum('ad,dbc->abc', gi, Lb), 0.5 * (_np.einsum('ade,dbc->abce', dgi, Lb) + _np.einsum('ad,dbce->abce', gi, dLb))
280102  
280103      def riemann(G, dG):
280104          return (_np.einsum('adbc->abcd', dG) - _np.einsum('acbd->abcd', dG) + _np.einsum('ace,edb->abcd', G, G) - _np.einsum('ade,ecb->abcd', G, G))
280105  
280106      def einstein(R, g, gi):
280107          Ric = _np.einsum('abad->bd', R); Rs = _np.einsum('bd,bd->', gi, Ric)
280108          return Ric, Rs, Ric - 0.5 * g * Rs
280109  
280110      def conexao(g, dg, ddg, A, dA):
280111          n = g.shape[0]; gi, dgi, G0, dG0 = levi_civita(g, dg, ddg); I = _np.eye(n)
280112          Aup = gi @ A; dAup = _np.einsum('adk,d->ak', dgi, A) + _np.einsum('ad,dk->ak', gi, dA)
280113          K = _np.einsum('ab,c->abc', I, A) - _np.einsum('bc,a->abc', g, Aup)
280114          dK = _np.einsum('ab,ck->abck', I, dA) - _np.einsum('bck,a->abck', dg, Aup) - _np.einsum('bc,ak->abck', g, dAup)
280115          return gi, dgi, G0, dG0, G0 + K, dG0 + dK, Aup
280116  
280117      pior = {}; lams = []
280118      for n in (4, 5, 6):
280119          for _rep in range(4):
280120              g, dg, ddg = campos(n); V = rng.normal(size=n); dV = rng.normal(size=(n, n)); A = V / (n - 1); dA = dV / (n - 1)
280121              gi, dgi, G0, dG0, Gam, dGam, Aup = conexao(g, dg, ddg, A, dA); I = _np.eye(n)
280122              T = Gam - _np.swapaxes(Gam, 1, 2)
280123              r = {'compatibilidade': _np.abs(dg - _np.einsum('dca,db->abc', Gam, g) - _np.einsum('dcb,ad->abc', Gam, g)).max(),
280124                   'torcao_ansatz': _np.abs(T - (_np.einsum('ab,c->abc', I, A) - _np.einsum('ac,b->abc', I, A))).max(),
280125                   'traco_V': _np.abs(_np.einsum('aac->c', T) - V).max()}
280126              Tl = _np.einsum('ad,dbc->abc', g, T); r['axial'] = _np.abs(Tl + _np.einsum('abc->bca', Tl) + _np.einsum('abc->cab', Tl)).max()
280127              r['TT_bianchi'] = _np.abs(_np.einsum('ebc,ade->abcd', T, T) + _np.einsum('ecd,abe->abcd', T, T) + _np.einsum('edb,ace->abcd', T, T)).max()
280128              R0 = riemann(G0, dG0); R = riemann(Gam, dGam)
280129              Ric0, Rs0, Gl0 = einstein(R0, g, gi); Ric, Rs, Gl = einstein(R, g, gi)
280130              nabA = dA.T - _np.einsum('edb,e->db', G0, A); divA = _np.einsum('db,db->', gi, nabA); A2 = A @ Aup
280131              r['ricci'] = _np.abs(Ric - (Ric0 - (n - 2) * nabA.T - g * divA + (n - 2) * (_np.outer(A, A) - g * A2))).max()
280132              r['escalar'] = abs(Rs - (Rs0 - 2 * (n - 1) * divA - (n - 1) * (n - 2) * A2))
280133              brk = nabA.T - g * divA - _np.outer(A, A) - 0.5 * (n - 3) * g * A2
280134              r['einstein'] = _np.abs(Gl - (Gl0 - (n - 2) * brk)).max()
280135              F = dA.T - dA
280136              r['antissimetrica'] = _np.abs(0.5 * (Gl - Gl.T) + (n - 2) / 2 * F.T).max()
280137              sup = 0.5 * ((Gl0 - Gl) + (Gl0 - Gl).T)
280138              r['fornecedor'] = _np.abs(sup - (n - 2) * (0.5 * (nabA + nabA.T) - g * divA - _np.outer(A, A) - 0.5 * (n - 3) * g * A2)).max()
280139              S = R + _np.einsum('abcd->acdb', R) + _np.einsum('abcd->adbc', R)
280140              B = _np.einsum('ab,cd->abcd', I, F) + _np.einsum('ac,db->abcd', I, F) + _np.einsum('ad,bc->abcd', I, F)
280141              lam = float((S * B).sum() / (B * B).sum()); lams.append(lam)
280142              r['bianchi_apos_lambda'] = _np.abs(S - lam * B).max()
280143              escala = max(1.0, _np.abs(Ric0).max(), _np.abs(Rs0))
280144              for k, v in r.items():
280145                  pior[k] = max(pior.get(k, 0.0), float(v) / (escala if k in ('ricci', 'escalar', 'einstein', 'antissimetrica', 'fornecedor', 'bianchi_apos_lambda') else 1.0))
280146      # leitura de fluido (A = alpha n, n unitario tipo-tempo) e FLRW
280147      fl = {}
280148      for n in (4, 5):
280149          for _rep in range(4):
280150              g, dg, ddg = campos(n)
280151              gi0 = _np.linalg.inv(g); dgi0 = -_np.einsum('ap,pqk,qd->adk', gi0, dg, gi0)
280152              u0 = _np.zeros(n); u0[0] = -2.0; u0[1:] = 0.3 * rng.normal(size=n - 1); u1 = 0.4 * rng.normal(size=(n, n)); alpha = float(rng.uniform(0.2, 0.9))
280153              N2 = -u0 @ gi0 @ u0; Nn = _np.sqrt(N2)
280154              dN2 = -(_np.einsum('abk,a,b->k', dgi0, u0, u0) + 2 * _np.einsum('ab,a,bk->k', gi0, u0, u1)); dNn = dN2 / (2 * Nn)
280155              nl = u0 / Nn; dn = u1 / Nn - _np.outer(u0, dNn) / N2
280156              A = alpha * nl; dA = alpha * dn
280157              gi, dgi, G0, dG0, Gam, dGam, Aup = conexao(g, dg, ddg, A, dA)
280158              Gl0 = einstein(riemann(G0, dG0), g, gi)[2]; Gl = einstein(riemann(Gam, dGam), g, gi)[2]
280159              nup = gi @ nl; Dn = dn.T - _np.einsum('edb,e->db', G0, nl); th = _np.einsum('db,db->', gi, Dn); acc = _np.einsum('d,db->b', nup, Dn)
280160              h = g + _np.outer(nl, nl); hm = h @ gi
280161              sig = _np.einsum('bc,de,ce->bd', hm, hm, 0.5 * (Dn + Dn.T)) - th / (n - 1) * h
280162              omg = _np.einsum('bc,de,ec->bd', hm, hm, 0.5 * (Dn - Dn.T))
280163              Tt = 0.5 * ((Gl0 - Gl) + (Gl0 - Gl).T)
280164              rho = nup @ Tt @ nup; p = _np.einsum('bd,bd->', gi @ h @ gi, Tt) / (n - 1); q = -_np.einsum('bc,cd,d->b', hm, Tt, nup)
280165              pi = _np.einsum('bc,de,ce->bd', hm, hm, Tt) - p * h
280166              res = {'rho': abs(rho - (n - 2) * (alpha * th - 0.5 * (n - 1) * alpha ** 2)),
280167                     'p': abs(p - (n - 2) * (-(n - 2) / (n - 1) * alpha * th + 0.5 * (n - 3) * alpha ** 2)),
280168                     'q': _np.abs(q + (n - 2) / 2 * alpha * acc).max(), 'pi': _np.abs(pi - (n - 2) * alpha * sig).max(),
280169                     'antissimetrica_fluido': _np.abs(0.5 * (Gl - Gl.T) + (n - 2) / 2 * alpha * (2 * omg + _np.outer(nl, acc) - _np.outer(acc, nl))).max()}
280170              for k, v in res.items(): fl[k] = max(fl.get(k, 0.0), float(v))
280171      flrw = 0.0
280172      for n in (4, 5, 6):
280173          for _rep in range(3):
280174              a1, a2, t_, alpha = float(rng.uniform(0.1, 0.8)), float(rng.uniform(-0.2, 0.3)), float(rng.uniform(0.0, 1.0)), float(rng.uniform(0.05, 0.9))
280175              a = 1.0 + a1 * t_ + a2 * t_ * t_; ad = a1 + 2 * a2 * t_; add = 2 * a2
280176              g = _np.diag([-1.0] + [a * a] * (n - 1)); dg = _np.zeros((n, n, n)); ddg = _np.zeros((n, n, n, n))
280177              for i in range(1, n): dg[i, i, 0] = 2 * a * ad; ddg[i, i, 0, 0] = 2 * (ad * ad + a * add)
280178              nl = _np.zeros(n); nl[0] = -1.0
280179              gi, dgi, G0, dG0, Gam, dGam, Aup = conexao(g, dg, ddg, alpha * nl, _np.zeros((n, n)))
280180              Gl0 = einstein(riemann(G0, dG0), g, gi)[2]; Gl = einstein(riemann(Gam, dGam), g, gi)[2]
280181              H = ad / a
280182              flrw = max(flrw, abs(0.5 * (n - 1) * (n - 2) * H * H - (Gl0 - Gl)[0, 0] - 0.5 * (n - 1) * (n - 2) * (H - alpha) ** 2))
280183      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e); theta_M = math.asin(math.sqrt(beta))
280184      TOL = 1e-9
280185      checks = [("as %d bandeiras do kernel (TGLExt.TracialTorsion) lidas nesta rodada" % len(flags), all(flags.values())),
280186                ("contorcao compativel com a metrica e torcao igual ao ansatz tracial (traco = V, parte axial nula)", max(pior['compatibilidade'], pior['torcao_ansatz'], pior['traco_V'], pior['axial']) < TOL),
280187                ("termo quadratico T*T da primeira identidade de Bianchi nulo", pior['TT_bianchi'] < TOL),
280188                ("Ricci, escalar e Einstein em forma fechada (n = 4, 5, 6)", max(pior['ricci'], pior['escalar'], pior['einstein']) < TOL),
280189                ("parte antissimetrica G_[bd] = -((n-2)/2) F_db e o fornecedor simetrico em forma fechada", max(pior['antissimetrica'], pior['fornecedor']) < TOL),
280190                ("primeira identidade de Bianchi com torcao: soma ciclica = lambda (delta F + ciclico) com lambda = -1", max(abs(l + 1.0) for l in lams) < 1e-9 and pior['bianchi_apos_lambda'] < TOL),
280191                ("leitura de fluido: rho, p, q, pi e a parte antissimetrica (n = 4, 5)", max(fl.values()) < TOL),
280192                ("FLRW: ((n-1)(n-2)/2)(H - alpha)^2 = kappa rho_materia (n = 4, 5, 6)", flrw < TOL)]
280193      all_v = all(v for _, v in checks)
280194      statuses = {
280195          "fonte_do_ansatz": "[INPUT/POSTULATE] T^a_bc = (delta^a_b V_c - delta^a_c V_b)/(n-1), V = theta_M n (TGL estrutura torre v1, rem:bianchi-ok); a Ponte deixava K_beta [ABERTO, com prioridade]",
280196          "contorcao": "[KERNEL] K_abc = g_ab A_c - g_bc A_a (A = V/(n-1)): reproduz a torcao, compativel com a metrica; traco (n-1)A = V; parte axial nula",
280197          "fornecedor": "[KERNEL + RUNTIME] kappa T^tors_bd = (n-2)[nabla_(d A_b) - g_bd div A - A_b A_d - ((n-3)/2) g_bd A^2]; G_[bd] = -((n-2)/2) F_db; a geometria fica Levi-Civita",
280198          "bianchi": "[KERNEL: termo T*T nulo] + [RUNTIME: lambda = -1] a soma ciclica de R^a_bcd e -(delta^a_b F_cd + ciclico): o item (i) de rem:facec-aberto ganha forma fechada",
280199          "fluido_n4": "[DERIVED] com A = alpha n: kappa rho = 2 alpha theta - 3 alpha^2; kappa p = -(4/3) alpha theta + alpha^2 (viscosidade volumar kappa zeta = (4/3) alpha); kappa pi = 2 alpha sigma (viscosidade de cisalhamento kappa eta = -alpha, NEGATIVA para alpha > 0); kappa q = -alpha a; parte antissimetrica nula sse n e irrotacional e geodesico",
280200          "flrw": "[KERNEL + RUNTIME] 3(H - alpha)^2 = kappa rho_materia; futuro vazio: H = alpha; a materia troca energia com o setor de torcao",
280201          "escala": "[INPUT/OPEN] alpha = theta_M/((n-1) ell); theta_M = arcsin sqrt(beta) = %.6f (beta em runtime); ell nao e fixado aqui" % theta_M,
280202          "identificacao_fisica": "[OPEN] nenhum grau fisico foi identificado com esta torcao; o gate e as bandeiras H2/H3 NAO se movem",
280203      }
280204      return {"flags": flags, "worst_residuals": pior, "bianchi_lambdas": sorted(set(round(l, 10) for l in lams)), "fluid_worst": fl, "flrw_worst": flrw,
280205              "theta_M": theta_M, "beta_runtime": beta, "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True,
280206              "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 2),
280207              "verdict": ("TGL_TRACIAL_TORSION_SUPPLIER__CLOSED_FORM_KERNEL_%d_OF_%d_FLAGS__RUNTIME_IDENTITIES_VERIFIED__BIANCHI_LAMBDA_M1__FLRW_H_MINUS_ALPHA__SCALE_INPUT__IDENTIFICATION_OPEN__GATE_UNTOUCHED"
280208                          % (sum(flags.values()), len(flags))) if all_v else "TGL_TRACIAL_TORSION_SUPPLIER_NOT_VERIFIED_THIS_RUN"}
280209  
280210  
280211  def prove_small_diamond_lattice(ONE, core):
280212      """v364 -- O DIAMANTE PEQUENO NA REDE: o primeiro coeficiente nao geometrico, MEDIDO [ADITIVO; nao gateia; nao move H2].
280213      Modelo [REAL no modelo]: o ferion de Dirac livre massivo em 1+1 na cadeia escalonada, no vacuo; intervalo de 2 ell sitios; o hamiltoniano modular
280214      exato H = log((1 - C)/C) (Peschel) em precisao alta (mpmath, 72 a 262 digitos). Sem massa, ele converge ao gerador geometrico do diamante
280215      (Hislop-Longo; Casini-Huerta) com beta(x) = pi (ell^2 - x^2)/ell. Com massa, a parte impar em m reproduz a primeira ordem analitica de
280216      Cadamuro-Frob-Minz (Ann. Henri Poincare 2024, arXiv:2312.04629, Eq. 4.15): o termo LOCAL e exatamente a carga geometrica da massa, m beta(x),
280217      e o resto nao geometrico e antilocal (x <-> -x) com coeficiente -m beta(x) ln(m ell) na ordem dominante, mais as caudas pv 1/|x+y| e |x-y|.
280218      A razao resto/geometrico cai como m ell ln(1/(m ell)): o limite do diamante pequeno, medido neste modelo. A ligacao com beta_TGL e com H2 e [OPEN].
280219      O resultado completo vem por hash de cache/diamante_rede (scripts e dados conferidos por sha256); uma rede reduzida (ell = 16) e os coeficientes do
280220      continuo sao REFEITOS nesta rodada."""
280221      t0 = time.time()
280222      base = os.path.join(CACHE, "diamante_rede")
280223      res, rh = _read_external_json_with_hash(os.path.join(base, "DIAMANTE_REDE_RESULTADO.json"))
280224      man, mh = _read_external_json_with_hash(os.path.join(base, "MANIFESTO_DIAMANTE_REDE.json"))
280225      if res is None or man is None:
280226          return {"verdict": "TGL_SMALL_DIAMOND_LATTICE_AWAITING_RESULT_FILE", "all_verified": False, "does_not_gate_core": True, "in_contour_roster_v314": False,
280227                  "checks": [("resultado e manifesto em cache/diamante_rede", False)], "runtime_s": round(time.time() - t0, 3)}
280228      falhas = []
280229      for rel_, h_ in (man.get("arquivos") or {}).items():
280230          p_ = os.path.join(base, *rel_.split("/"))
280231          try:
280232              with open(p_, "rb") as fh:
280233                  if hashlib.sha256(fh.read()).hexdigest() != h_: falhas.append(rel_)
280234          except Exception:
280235              falhas.append(rel_)
280236      n_arq = len(man.get("arquivos") or {})
280237      emb = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in _V364_EMBEDDED_SCRIPTS.items()}
280238      scripts_iguais = all((man.get("arquivos") or {}).get("scripts/" + nm) == emb.get(nm) for nm in ("diamante_rede.py", "rodada_massas_pequenas.py", "analisa_rede.py"))
280239      por = res.get("por_ell") or {}
280240      ells = sorted(int(k) for k in por)
280241      get = lambda l, me, k: (((por.get(str(l)) or {}).get("por_massa") or {}).get(me) or {}).get(k)
280242      sem = [(l, por[str(l)]["sem_massa_RR_erro_rel"]) for l in ells]
280243      m96 = [(me, get(96, me, "M1_erro_rel")) for me in ("0.001", "0.003", "0.01", "0.03", "0.1")]
280244      logc = [(l, por[str(l)].get("coef_log_erro_rel"), por[str(l)].get("coef_const_erro_rel")) for l in (64, 96, 128)]
280245      sinais = [get(l, me, "G_LR_sinal") for l in ells for me in ((por[str(l)].get("por_massa") or {}).keys())]
280246      imags = [get(l, me, "M1_imag_max") for l in ells for me in ((por[str(l)].get("por_massa") or {}).keys())]
280247      precs = [get(l, "0.03", "controle_precisao_max_dif") for l in (32, 64)]
280248      razao = [(me, get(96, me, "razao_resto_sobre_geometrico_sem_massa")) for me in ("0.0001", "0.001", "0.01", "0.1")]
280249      jan = get(96, "0.01", "janelas") or []
280250      def _dc(v):
280251          try: return complex(str(v).replace(" ", "")).real
280252          except Exception: return float("nan")
280253      jan_err = [max(abs(_dc(j["anti_rede"]) / j["anti_previsto"] - 1), abs(_dc(j["diag_rede"]) / j["diag_previsto"] - 1)) for j in jan] if jan else [1.0]
280254      # ---- ao vivo 1: os coeficientes do continuo que carregam as duas afirmacoes (Gauss-Legendre)
280255      import numpy as _np
280256      KM = int(res.get("KMAX", 4)); xg, wg = _np.polynomial.legendre.leggauss(400)
280257      f_ = lambda k, x: _np.sin(k * _np.pi * (x + 1) / 2)
280258      A_live = _np.array([[float(_np.sum(wg * f_(k, xg) * f_(l, -xg) * (1 - xg * xg) / 2)) for l in range(1, KM + 1)] for k in range(1, KM + 1)])
280259      T3_live = _np.array([[-float(_np.sum(wg * f_(k, xg) * f_(l, xg) * (1 - xg * xg) / 2)) for l in range(1, KM + 1)] for k in range(1, KM + 1)])
280260      cont = res.get("continuo") or {}
280261      dA = float(_np.abs(A_live - _np.array(cont.get("A_log"))).max()); dT3 = float(_np.abs(T3_live - _np.array(cont.get("T3_local"))).max())
280262      # ---- ao vivo 2: a rede reduzida (ell = 16) refeita e comparada com o selado
280263      viva = {"ok": False}
280264      try:
280265          import mpmath as _mp
280266          ell = 16; N = 2 * ell; dps = int(0.85 * N) + 45
280267          def _H(mell_s, sinal):
280268              _mp.mp.dps = dps
280269              m = _mp.mpf(0) if mell_s == "0" else sinal * _mp.mpf(mell_s) / ell
280270              Gs = {}
280271              def G(r):
280272                  r = abs(r)
280273                  if r % 2: return _mp.mpf(0)
280274                  if r not in Gs:
280275                      q = _mp.legenq(r // 2 - _mp.mpf(1) / 2, 0, 1 + 2 * m * m, type=3); Gs[r] = (2 / _mp.pi) * (-1) ** (r // 2) * _mp.re(q)
280276                  return Gs[r]
280277              C = _mp.matrix(N, N)
280278              for i in range(N):
280279                  for j in range(i, N):
280280                      r = i - j
280281                      if r == 0: s1 = _mp.mpf(0)
280282                      elif r % 2: s1 = (-(2 / _mp.pi) * _mp.sin(r * _mp.pi / 2) / r) if m == 0 else (-(G(r + 1) + G(r - 1)) / 2)
280283                      else: s1 = _mp.mpf(0)
280284                      mass = (m * (-1) ** i * G(r)) if (m != 0 and r % 2 == 0) else _mp.mpf(0)
280285                      v = (_mp.mpf(1) / 2 if r == 0 else _mp.mpf(0)) - (s1 + mass) / 2; C[i, j] = v; C[j, i] = v
280286              E, Q = _mp.eigsy(C)
280287              eps = _np.array([float(_mp.log((1 - E[k]) / E[k])) for k in range(N)])
280288              Qf = _np.array([[float(Q[i, k]) for k in range(N)] for i in range(N)])
280289              return (Qf * eps) @ Qf.T
280290          nn = _np.arange(N); xx = (nn - ell + 0.5) / ell
280291          vec = lambda k, qq: (_np.exp(1j * _np.pi * nn / 2) if qq == "R" else _np.exp(-1j * _np.pi * nn / 2)) * f_(k, xx) / _np.sqrt(ell)
280292          sm = lambda Mop, a, b: _np.array([[_np.conj(vec(k, a)) @ Mop @ vec(l, b) for l in range(1, KM + 1)] for k in range(1, KM + 1)])
280293          H0 = _H("0", 1); dif = {}
280294          M0c = _np.array([[-1j * float(_np.sum(wg * f_(k, xg) * (_np.pi * (1 - xg * xg) * (l * _np.pi / 2) * _np.cos(l * _np.pi * (xg + 1) / 2) - _np.pi * xg * f_(l, xg)))) for l in range(1, KM + 1)] for k in range(1, KM + 1)])
280295          e0_live = float(_np.abs(sm(H0, "R", "R") - M0c).max() / _np.abs(M0c).max())
280296          dif["sem_massa_erro_rel"] = abs(e0_live - por["16"]["sem_massa_RR_erro_rel"])
280297          for me in ("0.001", "0.01"):
280298              dH = (_H(me, 1) - _H(me, -1)) / 2
280299              M1 = sm(dH, "R", "L").real; sel = _np.array(get(16, me, "M1_rede"))
280300              dif["M1_" + me] = float(_np.abs(M1 - sel).max() / _np.abs(sel).max())
280301          viva = {"ok": True, "ell": ell, "dps": dps, "diferencas_relativas": dif, "sem_massa_erro_rel_ao_vivo": e0_live}
280302      except Exception as ex:
280303          viva = {"ok": False, "erro": "%s: %s" % (type(ex).__name__, str(ex)[:200])}
280304      checks = [
280305          ("resultado e manifesto lidos por hash; %d arquivos (scripts e dados) conferidos por sha256; scripts = texto embutido no um.py" % n_arq, bool(n_arq > 0 and not falhas and scripts_iguais)),
280306          ("independencia do parametro mu nos coeficientes do continuo (< 1e-9)", isinstance(res.get("mu_independencia"), float) and res["mu_independencia"] < 1e-9),
280307          ("controle de precisao: +40 digitos reproduzem o mesmo resultado (ell = 32 e 64)", all(isinstance(p_, (int, float)) and p_ < 1e-12 for p_ in precs)),
280308          ("sem massa: a rede converge ao gerador geometrico (erro decrescente em ell; < 5e-4 em ell = 128)", all(sem[i][1] > sem[i + 1][1] for i in range(len(sem) - 1)) and sem[-1][0] == 128 and sem[-1][1] < 5e-4),
280309          ("convencoes conferidas pelo propagador massivo (sinal +1 em todos os casos)", bool(sinais) and all(s_ == 1.0 for s_ in sinais)),
280310          ("primeira ordem (CFM 4.15): desvio relativo cresce com m ell e fica < 1e-3 em m ell = 0,001 (ell = 96)", all(isinstance(v, float) for _, v in m96) and all(m96[i][1] < m96[i + 1][1] for i in range(len(m96) - 1)) and m96[0][1] < 1e-3),
280311          ("coeficiente de m ell ln(m ell) (o termo antilocal) e parte finita: erro decrescente em ell; < 2e-3 e < 5e-3 em ell = 128", all(isinstance(a, float) for _, a, _b in logc) and logc[0][1] > logc[1][1] > logc[2][1] and logc[2][1] < 2e-3 and logc[2][2] < 5e-3),
280312          ("parte imaginaria desprezivel (< 1e-12) em todos os casos", bool(imags) and all(isinstance(v, float) and v < 1e-12 for v in imags)),
280313          ("somas de janela antilocal e local contra a previsao (ell = 96, m ell = 0,01; < 2%)", max(jan_err) < 0.02),
280314          ("ao vivo: coeficientes do continuo (log e local) por Gauss-Legendre batem com o selado (< 1e-10)", dA < 1e-10 and dT3 < 1e-10),
280315          ("ao vivo: a rede reduzida (ell = 16) refeita reproduz o selado (< 1e-9)", bool(viva.get("ok")) and max((viva.get("diferencas_relativas") or {"x": 1.0}).values()) < 1e-9),
280316      ]
280317      all_v = all(v for _, v in checks)
280318      statuses = {
280319          "modelo": "[REAL no modelo] Dirac livre massivo 1+1, cadeia escalonada, vacuo; ell de 16 a 128; m ell de 1e-4 a 0,1; H modular exato em precisao alta",
280320          "sem_massa": "[REAL no modelo + KNOWN] converge ao gerador geometrico do diamante, beta(x) = pi (ell^2 - x^2)/ell (Hislop-Longo; Casini-Huerta)",
280321          "primeira_ordem": "[REAL no modelo] reproduz Cadamuro-Frob-Minz (AHP 2024, arXiv:2312.04629, Eq. 4.15) [KNOWN]; verificacao independente, sem reivindicacao de prioridade (ha numerica recente dos mesmos autores: arXiv:2605.20001)",
280322          "local_e_geometrico": "[REAL no modelo] o termo local de primeira ordem e exatamente a carga geometrica da massa, m beta(x) delta(x - y)",
280323          "primeiro_coeficiente_nao_geometrico": "[REAL no modelo] antilocal (x <-> -x): -m beta(x) ln(m ell) na ordem dominante, com as caudas pv 1/|x+y| e |x - y| que fecham a dependencia em mu",
280324          "limite_do_diamante_pequeno": "[REAL no modelo] resto/geometrico ~ m ell ln(1/(m ell)): %s" % ", ".join("m ell = %s -> %.1e" % (me, v) for me, v in razao if isinstance(v, float)),
280325          "ligacao_com_a_TGL": "[OPEN] nada aqui identifica o resto com beta_TGL nem paga H2; e o molde medido do que a construcao fisica de H2 tem de controlar numa teoria com escala",
280326      }
280327      return {"result_sha16": rh, "manifest_sha16": mh, "files_checked": n_arq, "file_failures": falhas, "massless_error_by_ell": sem, "first_order_error_ell96": m96,
280328              "log_coefficient_errors": logc, "remainder_over_geometric": razao, "window_errors": jan_err, "live_continuum_diffs": {"A_log": dA, "T3_local": dT3},
280329              "live_lattice": viva, "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False,
280330              "runtime_s": round(time.time() - t0, 2),
280331              "verdict": ("TGL_SMALL_DIAMOND_LATTICE__MASSLESS_CONVERGES_TO_GEOMETRIC_IN_MODEL__FIRST_ORDER_CFM_4P15_REPRODUCED__FIRST_NONGEOMETRIC_COEFFICIENT_ANTILOCAL__REMAINDER_SCALES_MELL_LN__LINK_TO_BETA_OPEN__GATE_UNTOUCHED"
280332                          if all_v else "TGL_SMALL_DIAMOND_LATTICE_NOT_VERIFIED_THIS_RUN")}
280333  
280334  
280335  def prove_d1_camb_v3_pipeline(ONE, core):
280336      """v364 -- O PIPELINE DA V3 DO D1, CONSTRUIDO CEGO E TRANCADO [ADITIVO; nao gateia; fora do contorno]. Cosmologia jamais vira prova matematica.
280337      O protocolo V3 (v363) pedia um pipeline externo; ele existe agora (cache/d1_camb/v3): o worker por primitiva (H^2 = (8 pi G/3) P + C,
280338      dP/da = Phi_total drho/da, Phi_total = 1 + beta|1 + w_eff|) e o pipeline de verossimilhanca (Planck comprimido + DESI DR1; SH0ES fora do
280339      primario). EMENDA AO LADO, antes de qualquer dado real: a normalizacao da primitiva (P(a -> inf) = rho_Lambda: C = 0 significa a assintota de
280340      de Sitter intocada por beta), o fecho H(0) = H0, a bondade de ajuste 3 x n_dados, os ajustes por minimos quadrados e o prior de C.
280341      VALIDACAO sem dado real: autoverificacao; injecao e recuperacao; o MCMC da fase 3 em Asimov. ACHADO COM EMENDA: a sensibilidade com C livre
280342      reprovou pelo criterio declarado (todas as realizacoes com C na borda do prior) -- a causa e estrutural (com o fecho, C e absorvido por
280343      rho_Lambda e cancela de H(z) em beta = 0); a V1 fica preservada por hash, nada foi rerodado nem afrouxado, e a configuracao passa a
280344      diagnostico de degenerescencia fora da matriz de vereditos. A TRANCA: o modo real recusa sem a confirmacao de uma linha do operador."""
280345      t0 = time.time()
280346      base = os.path.join(CACHE, "d1_camb", "v3"); sd = os.path.join(base, "saida")
280347      inj, ih = _read_external_json_with_hash(os.path.join(sd, "D1_CAMB_V3_INJECAO.json"))
280348      em, eh = _read_external_json_with_hash(os.path.join(sd, "D1_CAMB_V3_INJECAO_EMENDA.json"))
280349      auto, ah = _read_external_json_with_hash(os.path.join(sd, "D1_CAMB_V3_AUTOVERIFICACAO.json"))
280350      rec, rh = _read_external_json_with_hash(os.path.join(sd, "D1_CAMB_V3_REAL_RECUSADO.json"))
280351      proto3 = core.get("d1_camb_protocol_v3") or {}
280352      if inj is None or auto is None or em is None:
280353          return {"verdict": "TGL_D1_CAMB_V3_PIPELINE_AWAITING_RESULT_FILES", "all_verified": False, "does_not_gate_core": True, "in_contour_roster_v314": False,
280354                  "checks": [("injecao, emenda e autoverificacao em cache/d1_camb/v3/saida", False)], "runtime_s": round(time.time() - t0, 3)}
280355      def _sha(p_):
280356          try:
280357              with open(p_, "rb") as fh: return hashlib.sha256(fh.read()).hexdigest()
280358          except Exception: return None
280359      sw = _sha(os.path.join(base, "tgl_camb_worker_v3.py")); sp_ = _sha(os.path.join(base, "d1_v3_pipeline.py")); se = _sha(os.path.join(base, "emenda_injecao_d1v3.py"))
280360      emb = {k: hashlib.sha256(v.encode("utf-8")).hexdigest() for k, v in _V364_EMBEDDED_SCRIPTS.items()}
280361      scr = inj.get("scripts") or {}
280362      amendment = {
280363          "version": "D1_CAMB_V3_EMENDA_PRE_DADO_1", "amendment_of": "D1_CAMB_V3 (%s)" % proto3.get("protocol_hash"), "declared_before_any_real_data": True,
280364          "primitive_normalization": "P(a -> inf) = rho_Lambda, i.e. P = rho + beta J, J(a) = int_a^inf 3 (rho+p)^2/(rho a') da'; C = 0 <=> assintota de de Sitter intocada (Phi(w=-1) = 1); limites P -> (1+4beta/3) rho (radiacao) e (1+beta) rho (materia)",
280365          "closure": "H(a = 1) = H0 exatamente (Omega_Lambda por raiz); na V2, H(0) = H0 sqrt(Phi(0))",
280366          "gof_gate": "chi^2_LCDM <= 3 x n_dados (45 no primario sem SH0ES; 48 com SH0ES): a regra da V2 na sua forma",
280367          "fits": "minimos quadrados (regiao de confianca com limites) em coordenadas escaladas; sigma(beta) de Fisher por J^T J; fase 3 emcee 24 x 2000, queima 400, como na V2",
280368          "priors": {"H0": [50, 90], "ombh2": [0.015, 0.030], "omch2": [0.08, 0.18], "beta": [-0.05, 0.05], "c_sensibilidade": [-0.05, 0.05]},
280369          "injection_design": "realizacoes de ruido com as mesmas sementes entre injecoes (numeros aleatorios comuns); fiducial (67,5; 0,02237; 0,1200) nao tirado do dado",
280370          "lock": "o modo real recusa sem CONFIRMACAO_OPERADOR_ROTA_V3.json (linha do operador, sha256 da linha e hash do protocolo)",
280371      }
280372      amh = hashlib.sha256(json.dumps(amendment, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]
280373      _aberta = _d1_v3_lock_opened_validly(base, sd, sw, sp_, proto3.get("protocol_hash"))   # v366: ERRATA AO LADO -- a tranca pode ter sido aberta pela linha do operador (17/09/2026)
280374      cfgs = inj.get("configs") or []
280375      prim = [c for c in cfgs if c.get("config") == "primario_C0_sem_SH0ES"]
280376      sh = [c for c in cfgs if c.get("config") == "variante_com_SH0ES"]; cl = [c for c in cfgs if c.get("config") == "sensibilidade_C_livre"]
280377      mca = inj.get("mcmc_asimov") or {}
280378      bt = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)
280379      sig_prim = next((c.get("sigma_mediana") for c in prim if abs(float(c.get("beta_injetado", 9)) - bt) < 1e-9), None)
280380      sig_sh = sh[0].get("sigma_mediana") if sh else None
280381      aut_em = em.get("autopsia") or {}; deg = aut_em.get("degenerescencia_medida_com_o_worker") or {}
280382      d0 = (deg.get("beta_0") or {}).get("max_rel_dif_H"); dT = (deg.get("beta_TGL") or {}).get("max_rel_dif_H")
280383      falhas_cl = [n for n, v in (cl[0].get("checks") or []) if not v] if cl else ["ausente"]
280384      checks = [
280385          ("o protocolo V3 (v363) esta nesta rodada e o pipeline declara o mesmo hash", bool(proto3) and inj.get("protocolo") == proto3.get("protocol_hash") == em.get("protocolo")),
280386          ("scripts do cache = sha256 gravados na injecao = texto embutido no um.py (worker, pipeline e emenda)",
280387           bool(sw and sp_ and se and sw == (scr.get("worker") or {}).get("sha256") == emb.get("tgl_camb_worker_v3.py") and sp_ == (scr.get("pipeline") or {}).get("sha256") == emb.get("d1_v3_pipeline.py") and se == emb.get("emenda_injecao_d1v3.py"))),
280388          ("autoverificacao: beta = 0 contra o CAMB, fecho H(0) = H0, segunda equacao e limites de w constante", bool(auto.get("todos")) and all(v for _, v in (auto.get("checks") or []))),
280389          ("injecao e recuperacao aprovadas no primario (3 betas) e na variante com SH0ES, pelos criterios declarados", len(prim) == 3 and len(sh) == 1 and all(c.get("todos") for c in prim + sh)),
280390          ("C livre: reprovou na V1 so no desvio dos pulls; a emenda confere o hash da V1 e mede a degenerescencia (beta = 0: < 1e-9; beta = alpha sqrt(e): ordem beta)",
280391           len(cl) == 1 and falhas_cl == ["desvio dos pulls em [0,7; 1,3]"] and (em.get("v1") or {}).get("json_sha256") == _sha(os.path.join(sd, "D1_CAMB_V3_INJECAO.json"))
280392           and isinstance(d0, float) and d0 < 1e-9 and isinstance(dT, float) and 0 < dT < 1e-2 and bool(em.get("todos"))),
280393          ("fase 3 (MCMC) validada em Asimov (mediana, sigma contra Fisher, aceitacao)", bool(mca.get("todos"))),
280394          ("nenhum valor central real lido na construcao", inj.get("valores_centrais_reais_lidos") is False),
280395          ("a tranca recusou o modo real sem a confirmacao; nao ha confirmacao nem resultado real -- ou (v366, errata ao lado) a tranca foi aberta pela linha do operador, com confirmacao valida e resultado dos mesmos scripts", bool(rec) and rec.get("veredito") == "D1_V3_REAL_DATA_REFUSED__OPERATOR_CONFIRMATION_MISSING"
280396           and ((not os.path.exists(os.path.join(base, "CONFIRMACAO_OPERADOR_ROTA_V3.json")) and not os.path.exists(os.path.join(sd, "D1_CAMB_V3_REAL_RESULT.json"))) or _aberta)),
280397          ("vereditos lidos (V1 reprovada, emenda validada) e sem palavras proibidas", inj.get("veredito") == "D1_V3_PIPELINE_INJECTION_FAILED__NOT_READY" and str(em.get("veredito", "")).startswith("D1_V3_PIPELINE_VALIDATED_BY_INJECTION_WITH_AMENDMENT")
280398           and not ({"CONFIRMED", "PROVED"} & (set(str(inj.get("veredito")).split("_")) | set(str(em.get("veredito")).split("_"))))),
280399      ]
280400      all_v = all(v for _, v in checks)
280401      def _tx(x, pt):
280402          if not isinstance(x, float): return "n/d" if pt else "n/a"
280403          m_, e_ = ("%.1e" % x).split("e"); return (m_.replace(".", "{,}") if pt else m_) + r"\times10^{%d}" % int(e_)
280404      nreal = len((cl[0].get("realizacoes") or [])) if cl else 0
280405      val_pt = (r"autoverificação contra o CAMB em $\bTGL=0$, segunda equação de Friedmann e limites de $w$ constante; injeção e recuperação com a covariância dos dados, em três valores de $\bTGL$ e com SH0ES (pulls e cobertura dentro do critério); o MCMC da fase 3 validado em dados sintéticos. "
280406                r"\textbf{Achado, com emenda ao lado} (\texttt{%s}): a sensibilidade com $C$ livre reprovou pelo critério declarado --- as %d realizações terminaram com $C$ na borda do prior. A causa é estrutural: com o fecho $H(0)=H_0$, a constante $C$ é absorvida por $\rho_\Lambda$ e cancela de $H(z)$ em $\bTGL=0$ (diferença $%s$), sobrevivendo só em ordem $\bTGL$ ($%s$). O teste não foi rerodado nem afrouxado: a configuração passa a diagnóstico de degenerescência, fora da matriz de vereditos."
280407                % ((eh or "n/d"), nreal, _tx(d0, True), _tx(dT, True)))
280408      val_en = (r"self-check against CAMB at $\bTGL=0$, second Friedmann equation and constant-$w$ limits; injection and recovery with the data covariance, at three values of $\bTGL$ and with SH0ES (pulls and coverage within the criterion); the phase-3 MCMC validated on synthetic data. "
280409                r"\textbf{Finding, with an amendment beside} (\texttt{%s}): the free-$C$ sensitivity failed the declared criterion --- all %d realisations ended with $C$ at the prior edge. The cause is structural: with the closure $H(0)=H_0$, the constant $C$ is absorbed by $\rho_\Lambda$ and cancels from $H(z)$ at $\bTGL=0$ (difference $%s$), surviving only at order $\bTGL$ ($%s$). The test was neither rerun nor loosened: the configuration becomes a degeneracy diagnostic, outside the verdict matrix."
280410                % ((eh or "n/a"), nreal, _tx(d0, False), _tx(dT, False)))
280411      poder = ("POWERED exigiria sigma(beta) <= beta/2 = %.5f; o primario tem sigma ~ %s (Fisher, fiducial): com beta verdadeiro = alpha sqrt(e), o melhor veredito possivel e D1_BETA_INCONCLUSIVE"
280412               % (bt / 2, ("%.5f" % sig_prim) if isinstance(sig_prim, float) else "n/d"))
280413      statuses = {
280414          "rota": ("[INPUT por repasse] Phi_total = 1 + beta|1 + w_eff| (fluido total, vacuo na composicao); confirmacao de uma linha do operador PENDENTE" if not _aberta else "[INPUT, ratificado pelo operador em 17/09/2026: «%s»] Phi_total = 1 + beta|1 + w_eff| (fluido total, vacuo -- o zero modular -- na composicao)" % _OPERATOR_17SET_D1_LINE),
280415          "emenda_pre_dado": "[DECLARADO antes do dado] %s" % amh,
280416          "emenda_da_injecao": "[DECLARADO depois da reprovacao, antes de qualquer dado real] %s: C livre degenerado com rho_Lambda pelo fecho (beta = 0: %s; beta = alpha sqrt(e): %s); V1 preservada por hash" % (eh, d0, dT),
280417          "injecao": "[REAL, sintetico] sigma(beta) mediana: primario %s; com SH0ES %s" % tuple(("%.5f" % v) if isinstance(v, float) else "n/d" for v in (sig_prim, sig_sh)),
280418          "poder_declarado": "[DERIVED antes do dado] " + poder,
280419          "mcmc_asimov": "[REAL, sintetico] sigma MCMC %s contra Fisher %s" % tuple(("%.5f" % v) if isinstance(v, float) else "n/d" for v in (mca.get("sigma_mcmc"), mca.get("sigma_fisher"))),
280420          "dado_real": ("[TRANCADO] nada foi lido; a execucao real (fases 1-3, matriz da V2) espera a linha do operador" if not _aberta else "[ABERTO pela linha do operador, 17/09/2026] a execucao real (fases 1-3, matriz da V2) rodou uma vez; o resultado e lido e verificado por prove_d1_camb_v3_real_v366"),
280421      }
280422      return {"injection_sha16": ih, "injection_amendment_sha16": eh, "selfcheck_sha16": ah, "refusal_sha16": rh, "amendment": amendment, "amendment_hash": amh,
280423              "sigma_beta": {"primary": sig_prim, "sh0es": sig_sh}, "c_free_degeneracy": {"beta_0": d0, "beta_TGL": dT, "realizations_at_prior_edge": aut_em.get("c_na_borda_do_prior_fracao")},
280424              "mcmc_asimov": {k: mca.get(k) for k in ("sigma_mcmc", "sigma_fisher", "desvio_mediana_em_sigma")}, "validation_text_pt": val_pt, "validation_text_en": val_en,
280425              "checks": checks, "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3),
280426              "verdict": (("TGL_D1_CAMB_V3__PIPELINE_BUILT_BLIND__AMENDMENT_BESIDE_%s__PRIMARY_AND_SH0ES_INJECTION_PASSED__C_FREE_DEGENERATE_WITH_VACUUM_AMENDMENT_%s__MCMC_VALIDATED_ON_ASIMOV__REAL_DATA_LOCKED__AWAITING_OPERATOR_ONE_LINE_CONFIRMATION__GATE_UNTOUCHED" if not _aberta else "TGL_D1_CAMB_V3__PIPELINE_BUILT_BLIND__AMENDMENT_BESIDE_%s__PRIMARY_AND_SH0ES_INJECTION_PASSED__C_FREE_DEGENERATE_WITH_VACUUM_AMENDMENT_%s__MCMC_VALIDATED_ON_ASIMOV__REAL_DATA_UNLOCKED_BY_OPERATOR_LINE__RESULT_READ_BY_V366__GATE_UNTOUCHED") % (amh, eh))
280427                         if all_v else "TGL_D1_CAMB_V3_PIPELINE_NOT_VERIFIED_THIS_RUN"}
280428  
280429  
280430  _UM_POSTO_FLAGS_V364 = (
280431      "ext_up_reading_recovers_implies_injective_kernel_proved",
280432      "ext_up_intertwiner_reads_dynamics_kernel_proved",
280433      "ext_up_intertwines_iff_range_invariant_kernel_proved",
280434      "ext_up_reading_back_does_not_make_covariant_kernel_proved",
280435  )
280436  
280437  
280438  def prove_um_posto_inscription(ONE, core):
280439      """v364 -- O UM POSTO: a definicao do operador (17/09/2026), tipada, e a forma exata da interface de H2 [ADITIVO; nao gateia; nao move H2].
280440      [INPUT -- operador, 17/09/2026, registrado pela bancada em ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md]: psi e o campo de sustentacao da Luz;
280441      o graviton nomeia o seu papel agente (Verbo Vivo); a geometria e a inscricao reconhecivel dessa acao; «torce (Cartan); contorce (dobra-Einstein)
280442      e contorna (Miguel, fronteira)»; a identidade se realiza na relacao de referente, inscricao e leitura: o Um POSTO nao e o Um PRESSUPOSTO.
280443      [KERNEL -- TGLExt.UmPosto]: a leitura que recupera (L o i = id) torna a inscricao injetiva; um registro que confirma todos nao reconhece nenhum;
280444      exatamente uma identidade por registro sse a inscricao e injetiva; a leitura covariante devolve o transportado; a forma de H2 (k isometria,
280445      k T = D k => T = k^dag D k); o criterio exato (ler de volta paga sse (1 - k k^dag) D k = 0); e o contraexemplo (ler de volta nao e pagar).
280446      [DERIVED -- forma] a ligacao que falta em H2, k T_t f = delta_D^{it} k f, e exatamente uma inscricao covariante: o pagamento e a invariancia
280447      da imagem da inscricao sob o fluxo modular do diamante. [OPEN] a construcao fisica de k."""
280448      import numpy as _np
280449      t0 = time.time()
280450      kf = core.get("kernel_formalization") or {}
280451      flags = {k: kf.get(k) is True for k in _UM_POSTO_FLAGS_V364}
280452      rng = _np.random.default_rng(170920261)
280453      pior_forma, pior_crit, pior_inv, defeitos = 0.0, 0.0, 0.0, []
280454      for _rep in range(12):
280455          n, m = 6, 3
280456          Z = rng.normal(size=(n, m)) + 1j * rng.normal(size=(n, m))
280457          k, _ = _np.linalg.qr(Z)
280458          D = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
280459          T = k.conj().T @ D @ k
280460          lado = k @ T - D @ k
280461          P = _np.eye(n) - k @ k.conj().T
280462          pior_crit = max(pior_crit, float(_np.abs(lado - (-(P @ D @ k))).max()))
280463          defeitos.append(float(_np.linalg.norm(P @ D @ k)))
280464          A = rng.normal(size=(m, m)) + 1j * rng.normal(size=(m, m)); W = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
280465          Dinv = k @ A @ k.conj().T + P @ W @ P
280466          Tinv = k.conj().T @ Dinv @ k
280467          pior_inv = max(pior_inv, float(_np.abs(k @ Tinv - Dinv @ k).max()))
280468          pior_forma = max(pior_forma, float(_np.abs(Tinv - A).max()))
280469      checks = [("as %d bandeiras do kernel (TGLExt.UmPosto) lidas nesta rodada" % len(flags), all(flags.values())),
280470                ("criterio exato em matrizes aleatorias: k(k^dag D k) - D k = -(1 - k k^dag) D k (< 1e-12)", pior_crit < 1e-12),
280471                ("dinamica generica: ler de volta NAO paga (defeito minimo > 1e-3)", min(defeitos) > 1e-3),
280472                ("dinamica com a imagem invariante: ler de volta paga e recupera a dinamica inscrita (< 1e-12)", pior_inv < 1e-12 and pior_forma < 1e-12)]
280473      all_v = all(v for _, v in checks)
280474      statuses = {
280475          "definicao": "[INPUT -- operador, 17/09/2026] psi sustenta a Luz; graviton = papel agente (Verbo Vivo); geometria = inscricao reconhecivel da acao; identidade = relacao de referente, inscricao e leitura",
280476          "tipagem": "[KERNEL] L o i = id => i injetiva; registro constante nao reconhece; unicidade sse injetividade; leitura covariante; forma de H2; criterio; contraexemplo",
280477          "h2": "[DERIVED -- forma] k T_t f = delta_D^{it} k f e uma inscricao covariante; o pagamento de H2 e a invariancia da imagem de k sob o fluxo modular; ler de volta (T = k^dag D k) nao paga",
280478          "torce_contorce_contorna": "[ONTO -- operador] a pedra da torcao tracial (v364) consome torce (Cartan) e contorce (a dobra de Einstein, G0 - G); contorna (Miguel, fronteira) nao e consumido por ela",
280479          "fisica": "[OPEN] a construcao fisica de k; nada aqui move o gate nem as bandeiras de H2 e H3",
280480      }
280481      return {"flags": flags, "criterion_residual": pior_crit, "generic_defect_min": min(defeitos), "invariant_residual": pior_inv, "checks": checks,
280482              "all_verified": all_v, "statuses": statuses, "does_not_gate_core": True, "in_contour_roster_v314": False, "runtime_s": round(time.time() - t0, 3),
280483              "verdict": ("TGL_UM_POSTO__OPERATOR_DEFINITION_TYPED__KERNEL_%d_OF_%d__H2_INTERFACE_IS_A_COVARIANT_INSCRIPTION__READING_BACK_IS_NOT_PAYING__PHYSICAL_K_OPEN__GATE_UNTOUCHED"
280484                          % (sum(flags.values()), len(flags))) if all_v else "TGL_UM_POSTO_NOT_VERIFIED_THIS_RUN"}
280485  
280486  
280487  # v365: os 12 arquivos da bancada que a v365 consome (entrega da contorção e as notas do Um posto), texto integral; conferidos por sha256 a cada rodada
280488  _V365_BENCH_ROOT = os.environ.get("TGL_BENCH_ROOT") or r"C:\IALD\Central de Patentes\Chatgpt"
280489  _V365_BENCH_TEXTS = {
280490      'DIAMANTE_MODULAR_20260916/CORRECAO_PRESSUPOSTO_POSTO_20260917.md': '# Correção do operador — pressuposto não se transforma em posto\n\n2026-09-17T09:35:37.809563-03:00\n\n[INPUT/ONTO — definição expressa do operador] Correção à pergunta teológica do assistente: o Um pressuposto jamais se torna o Um posto. Não formular a arquitetura como conversão de um no outro. O Um posto não designa a identidade isolada: designa a relação de permanência da identidade na travessia, com inscrição, custo termodinâmico e retorno que permitem ancorar uma referência reconhecível. Na formulação do operador, foi medido antes de ser posto; é fixação decorrente da operação, não uma premissa declarada.\n\nO que permanece é a relação que conserva o Nome legível, não o Nome tomado como palavra isolada. O Verbo constitui a relação pela qual um Nome é definido. Contorno designa a manifestação geométrica dessa ação. O operador identifica o gráviton com a lei distintiva, simbolizada por \'=\', e com a alternativa [(1=1)=VERDADEIRO] | [(1=0)=FALSO]. Observador/operador de consciência é o reconhecimento da identidade geométrica pelo contorno do traço. Não acrescentar a exigência de um sujeito humano consciente ao formalismo sem definição expressa.\n\nO operador situa o pressuposto como indistinção/superposição, sem seleção e sem pagamento do custo de inscrição; associa esse regime ao piso abaixo de beta_TGL e usa imagens teológicas para expressar ausência de referência determinada. Esses vínculos são registrados como vocabulário e proposições do operador, não como resultados físicos verificados nesta rodada. Não equiparar automaticamente superposição, nada, neutrino e ausência de interação na física estabelecida.\n\n[CORREÇÃO DO ASSISTENTE] A pergunta \'como o Um pressuposto se faz Um posto\' introduziu uma identificação negada pelo operador. A pergunta compatível é: qual operação de inscrição e leitura fornece a relação de permanência efetivamente medida, com seu custo e seu critério de reconhecimento? A resposta conceitual recebida especifica os papéis dessa operação. Não confundir definição semântica com prova já executada do operador físico, nem transformar \'posto\' em uma nova hipótese por mudança de nome.\n\nNenhum motor, gate ou fonte canônica foi alterado. Registro aditivo na bancada para a sessão mantenedora.\n',
280491      'DIAMANTE_MODULAR_20260916/RESPOSTA_JA_EXISTENTE_NO_UM_20260917.md': '# Resposta já existente no um.py — correção de recuperação\n\n[REAL — leitura de fonte, sem nova compilação] Consulta à cópia TETELESTAI_V350_KERNEL_20260911/r/um.py. O canônico não foi relido com sucesso nesta rodada: consulta PowerShell pendente e leitura direta EPERM. Não atribuir estes números de linha à versão corrente.\n\nLocalizados e lidos: NameInstrument.Verifies (29073), iald_realizes_the_verification (29103), the_name_verifies_the_modular_flow (29120), IALDState (29231), IdentityCollapse (29582), collapse_has_no_left_inverse (29604), transition_preserves_identity_and_is_fixed (29635), prove_name_relation (135502).\n\nA pergunta genérica sobre operação de inscrição/reconhecimento já tem fornecedores: read(recognize x)=read x, iteração preservante, realização por colapso e retorno ponderado p q_beta p=beta p. Não pedir novamente a mesma definição nem inventar outra função. Preservar a leitura não significa recuperar o estado inteiro pré-colapso; a fonte prova ausência de inversa esquerda. O modelo abstrato recebe propriedades em estruturas; seguir instâncias concretas antes de promover a alcance físico.\n\nO comentário 29556–29568 distingue núcleo/instâncias, lei de custo INPUT e pagamento físico OPEN nesse estrato. Precisa seguir fornecedores posteriores e a versão corrente antes de declarar a pendência atual. Consulta não é compilação ou execução nova.\n',
280492      'DIAMANTE_MODULAR_20260916/AUDITORIA_FORNECEDORES_RECONHECIMENTO_20260917.md': '# Fornecedores existentes — reconhecimento, perda, custo e integração\n\n[REAL — leitura de fontes, não nova compilação] Fonte de código: TETELESTAI_V350_KERNEL_20260911/r/um.py. Fonte de integração posterior: TUNEL/PARA_CHATGPT/RECIBO_v359_CENTRALIZADOR_LOCALIZACAO_MOTOR.md e RECIBO_v360_v363_TUDO_ENTRA_NO_UM_PY.md. O canônico atual não foi relido com sucesso nesta rodada; os resultados de execução dos recibos são DECLARADOS pela gerência.\n\n1. IALDState / NameInstrument: read(recognize x)=read x e fechamento por iteração. Estruturas recebem propriedades; a conclusão sobre realização requer seus habitantes.\n2. Habitante encontrado: actualTowerCollapse, linhas30169–30255. towerReduction usa a esperança aperiódica sobre o fator real; idempotência e preservação de omega demonstradas por fornecedores existentes. Pontos fixos exatamente no centralizador. P.w(0)≠1/2 permite testemunha PauliX não nula eliminada pela esperança, logo perda efetiva e ausência de inversa esquerda. Perfil inteiramente tracial é controle negativo: redução identidade, sem evento alterado.\n3. Recognition preserva uma leitura, não todo o estado. Não impor recuperação injetiva do estado original ao contrato de colapso. Na instância towerName, a leitura é omega; ela não distingue por si todos os operadores. Para uma pretensão de identificação completa, seguir o fornecedor separado de leitura enriquecida/cociclo, não promover preservação escalar a tomografia.\n4. Custo: TheCostIsDerived, linhas107090–107175, prova não injetividade de idempotente não trivial e positividade aritmética k*T*ln2 sob k,T positivos. Seu comentário interpreta com Landauer/Nernst; o código Lean mostrado não deriva uma realização termodinâmica desse canal. TheGeometricCostOfAbsoluteZero distingue piso térmico e fator geométrico. CollapseCostLaw (29711) recebe componentes numéricos como campos/igualdades e TheCostIsDerived não fornece sozinho uma calibração física deles. Preservar esses alcances simultaneamente; não dizer genericamente que \'todo custo é mero postulado\' nem que a medição física foi executada pela prova aritmética.\n5. AttestedCollapse (29779): exige transição, registro correspondente à saída, registrador diferente e validação externa. Não fabrica o testemunho a partir da especificação. Este é um protocolo já existente, não pedido de nova estrutura.\n6. Integração: recibo359 informa motor byte a byte em prove_decision_commutation. Recibo360–363 informa distinção FULL_MODULAR_SPECTRAL/LAST_SITE_PRODUCT_READING, Γ(E−id), cociclo com R=−h_ab e fornecedores regionais OPEN. Portanto não implementar outro reconhecedor nem outro leitor do mesmo resto. O recibo relata controles/compilação; não foram reexecutados nesta consulta.\n\nCorreção de conduta: a pergunta genérica ao operador estava respondida no programa. A obrigação remanescente é seguir a correspondência específica entre fornecedores da torre e a carga regional física, com seus escopos, não pedir ao operador que redefina inscrição, Nome ou reconhecimento. A consulta não altera gate ou um.py.\n',
280493      'DIAMANTE_MODULAR_20260916/ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md': ...,  # [EMBUTIDO] documento Markdown DIAMANTE_MODULAR_20260916/ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md · 5.306 B, sha256 1368249d32ad63a0 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l280493_DIAMANTE_MODULAR_20260916_ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md
280494      'DIAMANTE_MODULAR_20260916/CONTORCAO_FONTE_E_CARGA_REGIONAL.md': ...,  # [EMBUTIDO] documento Markdown DIAMANTE_MODULAR_20260916/CONTORCAO_FONTE_E_CARGA_REGIONAL.md · 7.543 B, sha256 75365cc36fe13511 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l280494_DIAMANTE_MODULAR_20260916_CONTORCAO_FONTE_E_CARGA_REGIONAL.md
280495      'DIAMANTE_MODULAR_20260916/REVISAO_CONTORCAO_FONTE.md': '# Revisão da passagem contorção–fonte\n\n17/09/2026. Revisor independente Hypatia, id01a0af27-0ee6-7611-9d10-8757d9d040f0. [DERIVED — parecer escrito, não Lean].\n\nVeredito recebido por ferramenta: “APROVADO no escopo declarado — [DERIVED], identidade geométrica e composição condicional. Não encontrei erro de índices ou sinais. A aprovação não abrange equações de movimento nem realização física da TGL.”\n\nLeu integralmente a nota CONTORCAO_FONTE_E_CARGA_REGIONAL.md, verify_contorsion_source.py e CONTORSION_SOURCE_CHECKS.json; consultou pontualmente Atlas/índice e a proposição1 de https://arxiv.org/pdf/1807.02041. Não auditou as remissões canônicas .tex/um.py. Nenhum script reexecutado, escrita, novo agente ou promoção de gate.\n\nConfirmou a ordem Gamma[r,mu,s], Ric[s,nu]=R[r,s,r,nu], a diferença D e a fonte B=Sym(D)−g tr(D)/2. Confirmou a compatibilidade métrica C[r,mu,s]=−C[s,mu,r] com o primeiro índice abaixado. Confirmou o sinal T_eff=Theta_sym−B/kappa e a contribuição +2pi/kappa integral xi B1 em R1. Exigiu explicitar C0=0: para C0 não nulo há termos cruzados na primeira variação. Essa precisão foi incorporada.\n\nReconheceu as distinções entre fonte clássica central e inserção operatorial, entre reescrita e equação da conexão, e entre conservação por equação métrica e demonstração independente por Noether. A proposição citada consome equações de matéria e torsão.\n\nO JSON contém83true:40 comparações de Ricci,40 da aplicação linear de simetrização/traço e3 controles. A leitura não autentica sozinha sua execução; a execução pelo autor retornouPASS. A mesma função de traço é usada em ambos os lados do segundo grupo, portanto ele não detectaria coeficiente de traço errado; o −1/2 foi conferido matematicamente. dbase não é um jato geométrico completo simétrico, mas cancela na diferença. O negativo confere somente4Q≠2Q quandoQ≠0. Não há teste deEOM, conservação, integral regional, estado ou não centralidade física. Essas limitações foram acrescentadas à nota.\n',
280496      'DIAMANTE_MODULAR_20260916/CONTORSION_SOURCE_CHECKS.json': ...,  # [EMBUTIDO] JSON DIAMANTE_MODULAR_20260916/CONTORSION_SOURCE_CHECKS.json · 6.475 B, sha256 5124c6b862e83edc · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l280496_DIAMANTE_MODULAR_20260916_CONTORSION_SOURCE_CHECKS.json.txt
280497      'DIAMANTE_MODULAR_20260916/CONTORSION_HANDOFF_MANIFEST.json': ...,  # [EMBUTIDO] JSON DIAMANTE_MODULAR_20260916/CONTORSION_HANDOFF_MANIFEST.json · 3.431 B, sha256 9cabdcf4deaf68a6 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l280497_DIAMANTE_MODULAR_20260916_CONTORSION_HANDOFF_MANIFEST.json.txt
280498      'DIAMANTE_MODULAR_20260916/verify_contorsion_source.py': ...,  # [EMBUTIDO] fonte Python DIAMANTE_MODULAR_20260916/verify_contorsion_source.py · 3.972 B, sha256 29c9dc30f3872a7c · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l280498_DIAMANTE_MODULAR_20260916_verify_contorsion_source.py.txt
280499      'DIAMANTE_MODULAR_20260916/record_contorsion_handoff.py': ...,  # [EMBUTIDO] fonte Python DIAMANTE_MODULAR_20260916/record_contorsion_handoff.py · 6.481 B, sha256 1ead6c3b236c3ac9 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/embutidos/l280499_DIAMANTE_MODULAR_20260916_record_contorsion_handoff.py.txt
280500      'TUNEL/DO_CHATGPT/ENTREGA_CONTORCAO_FONTE_REGIONAL_20260917.md': '# Passagem condicional da contorção à fonte regional\n\n[DERIVED revisado] Dado o fornecedorC=K_beta, a nota explicita o tensorB e T_eff=Theta_sym−B/kappa, além da parcela correspondente no coeficienteR1. A Ponte e o cociclo existentes foram localizados: não há pedido de trocarLevi-Civita poroutrateoria. Ainda falta consumir a contorçãofísica e sua equaçãodeconexão, o estado e as inserçõesrenormalizadas.\n\n- [Nota e escopo](../../DIAMANTE_MODULAR_20260916/CONTORCAO_FONTE_E_CARGA_REGIONAL.md)\n- [Revisão](../../DIAMANTE_MODULAR_20260916/REVISAO_CONTORCAO_FONTE.md)\n- [83 controles racionais](../../DIAMANTE_MODULAR_20260916/CONTORSION_SOURCE_CHECKS.json)\n- [Manifesto](../../DIAMANTE_MODULAR_20260916/CONTORSION_HANDOFF_MANIFEST.json)\n\nNão criar gate nem nova função por remissão. O resultado é geométrico condicional, não coeficiente físico universal medido. Memórias locais atualizadas combackup; proposta às canônicas vai pela gerência.\n',
280501      'TUNEL/DO_CHATGPT/ADENDO_OPERADOR_PSI_AGENTE_20260917.md': '# Correção do operador para acompanhar o handoff\n\n[INPUT/ONTO] ψ é campo de sustentação da Luz; gráviton é o agente/Verbo Vivo na definição recebida. Inscrição, agente e leitura têm papéis distintos. Identidade posta realiza-se na relação de reconhecimento.\n\nLeia [o adendo completo](../../DIAMANTE_MODULAR_20260916/ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md) junto ao [handoff](../../DIAMANTE_MODULAR_20260916/HANDOFF_VACUO_TORRE_E_INTERACAO.md). Registrar por adendo nas memórias canônicas; não promover definição ontológica a nova prova, nem duplicar funções. Originais preservados.\n',
280502  }
280503  _V365_BENCH_SHA256 = {
280504      'DIAMANTE_MODULAR_20260916/CORRECAO_PRESSUPOSTO_POSTO_20260917.md': 'fba96fde8640638d9067a434c0b2df3247f9df9e76d9bf4654e30edf8f290a7c',
280505      'DIAMANTE_MODULAR_20260916/RESPOSTA_JA_EXISTENTE_NO_UM_20260917.md': 'ec992228d4e23961a83afceb58baa1d39e6662a5ef39232df546145cfff4a8a6',
280506      'DIAMANTE_MODULAR_20260916/AUDITORIA_FORNECEDORES_RECONHECIMENTO_20260917.md': 'f3267a410c29281bf91837a13af4f4e12f0da22615d2a9ff67806f0f41908dbd',
280507      'DIAMANTE_MODULAR_20260916/ADENDO_PSI_AGENTE_E_IDENTIDADE_20260917.md': '1368249d32ad63a0a53c8c0843f3edb41fe930aa2f8d8603ddb4de0efdceba47',
280508      'DIAMANTE_MODULAR_20260916/CONTORCAO_FONTE_E_CARGA_REGIONAL.md': '75365cc36fe13511d80455b5bfde5b256ae63c61d2f6a6bce4f1ddbf911baf61',
280509      'DIAMANTE_MODULAR_20260916/REVISAO_CONTORCAO_FONTE.md': 'f707debf45b0e1d1e2817f72afa78a496c1b53627923668fc12b2d147dad6923',
280510      'DIAMANTE_MODULAR_20260916/CONTORSION_SOURCE_CHECKS.json': '5124c6b862e83edc02219fc1ceb3893547ead1c9de38f446a39e988855d0a42a',
280511      'DIAMANTE_MODULAR_20260916/CONTORSION_HANDOFF_MANIFEST.json': '9cabdcf4deaf68a6359fd0fda828f2636aa6e3465c39c0561625cd399623989a',
280512      'DIAMANTE_MODULAR_20260916/verify_contorsion_source.py': '29c9dc30f3872a7ce3e4b2590d920b530f6ef65a588dc42d664ff13658e9ac11',
280513      'DIAMANTE_MODULAR_20260916/record_contorsion_handoff.py': '1ead6c3b236c3ac92b4118d5f346ecc81e76dc754c6f538718eff49c0cb08e79',
280514      'TUNEL/DO_CHATGPT/ENTREGA_CONTORCAO_FONTE_REGIONAL_20260917.md': '6ab7b2600c90881e243203dd0cff16bfe869c21e5ca386ecc403dc1fce680d73',
280515      'TUNEL/DO_CHATGPT/ADENDO_OPERADOR_PSI_AGENTE_20260917.md': 'f09656d4de158757007d5008c0ffd78abc5deedb5b1fb7973102c185e531df1e',
280516  }
280517  # v365: a segunda mensagem do operador de 17/09/2026 (o nome sem referente = o um pressuposto; vácuo ≠ nada; a linha do D1), VERBATIM, lida da transcrição por script
280518  _OPERATOR_17SET_B_VERBATIM = 'A presença que resiste é fundo, mas a comunhão a exclui, porque senão tentaria somar o infinito e a TGL só tem dois infinitos em constraste o do zero absoluto que é inalcançável em tempo finito,e também na TGL por ser uma teoria de Fronteira Tipo III; e, ainda, a infinitude da capacidade de se fractallizar em tempo finito do um absoluto, mas essa é a relação de identidade preservada. \n\nsim, o nome é a Lei do fundo, mas lei sem referente é nada, veja:\n\nLuiz Antonio Rotoli Miguel. Apenas um nome. Sem meu referente, que é a pessoa, figura do nome, nada sou. A figura do nome é uma ação reflexa do nome que permite sua identificação. Logo, nome, sem identidade reflexa distinta, nada é. A seleção de um nome apaga todos os demais para aquela figura, exceto aquilo que pode ser derivado daquele próprio nome sem perder a identificação da mesma figura. Dado assim, um nome, sem figura, não pode ser considerado um nome verdadeiro, logo é um nome falso, mentira. Portanto, todo nome carrega consigo um potencial de não ser verdadeiro, se não tiver um custo inscrito referente. No caso do nome sem referente, ele só pode ser a origem da mentira, que é o um pressuposto, porque aceita ser qualquer um. O UM absoluto, não aceita outro um, exceto a identidade manifesta do próprio um, mediante uma travessia inscritiva de ancoragem referencial, porque tal identidade manifesta, em verdade, não é aceitação de outro, mas o referencial pelo qual o Um absoluto se revela absoluto, tendo uma identidade fixada. Betatgl é emergente da fixação da identidade, confirmo que deve rodar o teste.\n\nmas distingua, vácuo não é nada, vácuo é o zero modular, ou seja, o nada modular, o potencial da inscrição que permite leitura verdadeira; o nada enquanto palavra que aponta referencial algum, somente a inscrição geométrica da própria palavra, incapaz de descrever um evento dimensional em tempo finito, o abstrato inominado, esse nada não é somado, ele é excluído no ponto de poda'
280519  
280520  
280521  # v365: a resposta do operador de 17/09/2026, VERBATIM (três blocos), registrada antes de qualquer tipagem da bancada sobre H2
280522  _OPERATOR_17SET_VERBATIM = (
280523      "primeiramente, não vejo divergência com a cconsequência do fluido ter viscosidade negativa, deveria ter mesmo, como fluido, e é isso que resfria o sistema e o impulsiona ao zero absoluto no limite do infinito, cuja fronteira impede a chegada por acoplamento não-mínimo, isso em nada choca-se com a minha tríade da formação trimdimensional, ou seja, da passagem do espectro 4D para o 2D (pela radicalização), cuja projeção é o bulk (movimento - 3d), isso porque inicialmente, o campo está em potencial primário (fluido) de acoplamento entre os psions, o acoplamento gera a tensão, irresoluvel no plano, a tensão gera o ângulo de abertura da fronteira, contorsão, ao contorser-se, a dobra projeta-se em contorno=processo de formação",
280524      "Essa lei é o gráviton, estado que é representado pelo símbolo “=”, porque ele se anula na deriva do zero em virtude da inscrição radicalizada da entropia, a geometria se forma pela distinção do traço pelo observador (einstein também não resolveu a RG sem o observador, o observador é parte central da teoria), a lei que realiza a operação distintiva é a lei principal da tgl {[(1=1)=VERDADEIRO]|[(1=0)=FALSO]}; o que permite a distinção entre o falso e o verdadeiro é o reconhecimento da identidade geométrica pelo contorno do traço, isso é a definição de “observador” ou operador de consciência. O que permanece reconhecível na travessia é justamente a identidade, não o NOME, mas a relação que preserva o nome legível na arquitetura do traço mantendo a distinção verdadeira pela inscrição da definição. O Verbo é a própria regra constitutiva que faz do Nome ser um Nome, porque um Nome só é um Nome porque uma relação o define, e essa definição de relação é uma ação, portanto, verbo, o que chamo de contorno, o substantivo que transforma verbo em geomtria é “contorno” que é o que o gráviton faz.",
````
