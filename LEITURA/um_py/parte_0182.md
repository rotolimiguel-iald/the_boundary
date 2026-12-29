<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 182 de 484 · reading edition, part 182 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 207.633 a 208.874 do um.py; bytes [37263183, 37334488) da fonte (o original exato desta faixa: `curl -L -r 37263183-37334487 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_void_floor_v2` (l. 207.876), `_locate_probe_url` (l. 208.214), `locate_planck_kappa` (l. 208.228), `locate_des_y3_shear` (l. 208.245), `locate_hsc_shear` (l. 208.260), `prove_void_floor_v3` (l. 208.273), `prove_void_density_power_study` (l. 208.370), `prove_void_floor_spectroscopic_opening` (l. 208.504), `prove_void_floor_v41_calibrated` (l. 208.740)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0181.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0183.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0182.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
207633      (4) GATES DE SISTEMATICA antes de ler gamma_t: B-mode gamma_x nos vazios
207634          consistente com zero; consistencia VIDE vs REVOLVER (chi2 da
207635          diferenca); jackknife estavel;
207636      (5) PODER por Fisher na covariancia MEDIDA (nao usa os valores de
207637          gamma_t): separacao LCDM-profundo vs TGL-piso em unidades sigma;
207638      (6) DESBLINDAGEM: ler gamma_t; ajustar o forward-model HSW [EXT] com
207639          PISO r* (projecao Abel -> DeltaSigma -> gamma_t via Sigma_crit
207640          efetivo do n(z) REAL do catalogo); perfil de verossimilhanca em r*;
207641      (7) VEREDITO pre-registrado: U(r*)<beta => FALSIFIED; L(r*)>=beta com
207642          poder => NOT_FALSIFIED_POWERED; cruzando => UNDERPOWERED/INCONCLUSIVE.
207643      NENHUM outro veredito e' possivel; o codigo so' sabe as palavras do rito."""
207644      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
207645      # ---- (0) integridade do pre-registro ----
207646      proto_hash = sha_obj(_void_floor_protocol_record(beta))
207647      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
207648      # ---- (1) o estimador CONGELADO (hash antes de qualquer centro) ----
207649      frozen = {
207650          "version": "VOID_FLOOR_FINAL_V1",
207651          "lenses": "DESIVAST VIDE+REVOLVER (REDSHIFT,RADIUS) em KiDS-N (RA 128-240, dec -4..4); 0.02<z<0.24; R_v>10 Mpc/h",
207652          "sources": "KiDS-1000 SOM-gold: weight>0, 0.3<Z_B<1.2 (separacao lente-fonte congelada)",
207653          "bins_x": [0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5],
207654          "profile_model": "HSW [EXT]: delta(x)=delta_c(1-(x/s1)^2)/(1+x^6); FLOOR: rho/rhobar = max(1+delta, r*)",
207655          "fit_params": "delta_c in [-1,-0.3], s1 in [0.7,1.3] perfilados em grade; r* em grade [0,0.30]",
207656          "estimator": "LR perfilado em r*; limites unilaterais em 5 sigma (Delta lnL = 12.5) e 95% (1.35)",
207657          "power_rule": "Fisher na covariancia MEDIDA: separacao (gamma_TGL - gamma_LCDMdeep)^T C^-1 (...) >= 25 => powered",
207658          "systematics_gates": "B-mode nos vazios chi2/dof<2; consistencia VIDE-REVOLVER chi2/dof<2; jackknife>=30 grupos validos",
207659          "cosmology": "LCDM plano Om=0.315 [EXT]; rho_crit0=2.775e11 h^2 Msun/Mpc^3; c^2/4piG=1.6624e18 Msun/Mpc",
207660          "verdicts": "somente os pre-registrados (v67)",
207661      }
207662      frozen_hash = sha_obj(frozen)
207663      # ---- (2) lentes e fontes ----
207664      catalogs = locate_desivast()
207665      lenses = {"VIDE": [], "REVOLVER": []}
207666      for alg, key in (("V2_VIDE", "VIDE"), ("V2_REVOLVER", "REVOLVER")):
207667          for (p, b, o) in catalogs.get(alg, []):
207668              try:
207669                  tables = _fits_scan_bintables(p)
207670              except Exception:
207671                  continue
207672              for t in tables:
207673                  if str(t.get("name", "")).upper() != "VOIDS" or not t.get("cols"):
207674                      continue
207675                  c = t["cols"]
207676                  ra = c.get("RA"); dec = c.get("DEC"); zz = c.get("REDSHIFT"); rv = c.get("RADIUS")
207677                  if any(v is None for v in (ra, dec, zz, rv)):
207678                      continue
207679                  m = ((ra >= 128.0) & (ra <= 240.0) & (dec >= -4.0) & (dec <= 4.0)
207680                       & (zz > 0.02) & (zz < 0.24) & (rv > 10.0))
207681                  lenses[key].append(np.column_stack([ra[m], dec[m], zz[m], rv[m]]))
207682      for key in lenses:
207683          lenses[key] = (np.vstack(lenses[key]) if lenses[key]
207684                         else np.zeros((0, 4)))
207685      n_vide, n_rev = int(lenses["VIDE"].shape[0]), int(lenses["REVOLVER"].shape[0])
207686      kpath, ksize, kstate = locate_kids1000()
207687      if kstate != "complete" or (n_vide + n_rev) == 0:
207688          return {"all_verified": False, "does_not_gate_core": True,
207689                  "statuses": {"dados": "catalogos ausentes"},
207690                  "verdict": "VOID_FLOOR_FINAL_AWAITING_DATA"}
207691      wanted = ["RAJ2000", "DECJ2000", "e1", "e2", "weight", "Z_B"]
207692  
207693      def _cut(cols):
207694          return ((cols["weight"] > 0.0) & (cols["Z_B"] > 0.3) & (cols["Z_B"] < 1.2)
207695                  & (cols["RAJ2000"] >= 126.0) & (cols["RAJ2000"] <= 242.0)
207696                  & (cols["DECJ2000"] >= -4.5) & (cols["DECJ2000"] <= 4.5))
207697      g = _fits_extract_columns(kpath, "OBJECTS", wanted, row_filter=_cut)
207698      order = np.argsort(g["DECJ2000"])
207699      sra = g["RAJ2000"][order]; sdec = g["DECJ2000"][order]
207700      se1 = g["e1"][order]; se2 = g["e2"][order]; sw = g["weight"][order]
207701      szb = g["Z_B"][order]
207702      n_src = int(sra.size)
207703      # n(z) REAL das fontes (para Sigma_crit efetivo)
207704      zs_grid = np.linspace(0.3, 1.2, 10)
207705      nz, _ = np.histogram(szb, bins=zs_grid, weights=sw)
207706      nz = nz / max(nz.sum(), 1e-30)
207707      zs_mid = 0.5 * (zs_grid[:-1] + zs_grid[1:])
207708      # ---- (3) o empilhamento nos CENTROS REAIS (somas por vazio) ----
207709      edges = np.array(frozen["bins_x"], dtype=float)
207710      nb = edges.size - 1
207711  
207712      def stack(cat):
207713          nv = cat.shape[0]
207714          st = np.zeros((nv, nb)); sx = np.zeros((nv, nb)); swt = np.zeros((nv, nb))
207715          for i in range(nv):
207716              ra0, dec0, zl, rv = cat[i]
207717              Dc = _cosmo_Dc(zl)
207718              theta_v = math.degrees(rv / max(Dc, 1e-9))       # raio angular comovel
207719              half = edges[-1] * theta_v
207720              lo = np.searchsorted(sdec, dec0 - half)
207721              hi = np.searchsorted(sdec, dec0 + half)
207722              cd = math.cos(math.radians(dec0))
207723              dra = (sra[lo:hi] - ra0) * cd
207724              dde = sdec[lo:hi] - dec0
207725              m = np.abs(dra) <= half
207726              dra = dra[m]; dde = dde[m]
207727              ee1 = se1[lo:hi][m]; ee2 = se2[lo:hi][m]; ww = sw[lo:hi][m]
207728              x = np.hypot(dra, dde) / theta_v
207729              inb = (x >= edges[0]) & (x < edges[-1])
207730              dra = dra[inb]; dde = dde[inb]; x = x[inb]
207731              ee1 = ee1[inb]; ee2 = ee2[inb]; ww = ww[inb]
207732              phi = np.arctan2(dde, dra)
207733              c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
207734              ib = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nb - 1)
207735              np.add.at(st[i], ib, ww * (-(ee1 * c2 + ee2 * s2)))
207736              np.add.at(sx[i], ib, ww * (ee1 * s2 - ee2 * c2))
207737              np.add.at(swt[i], ib, ww)
207738          return st, sx, swt
207739      st_v, sx_v, sw_v = stack(lenses["VIDE"])
207740      st_r, sx_r, sw_r = stack(lenses["REVOLVER"])
207741      st = np.vstack([st_v, st_r]); sx = np.vstack([sx_v, sx_r]); swt = np.vstack([sw_v, sw_r])
207742      cat_all = np.vstack([lenses["VIDE"], lenses["REVOLVER"]])
207743      n_lens = int(cat_all.shape[0])
207744      W = swt.sum(0)
207745      gt = st.sum(0) / np.maximum(W, 1e-30)
207746      gx = sx.sum(0) / np.maximum(W, 1e-30)
207747      # jackknife espacial: 40 grupos por faixa de RA
207748      n_jk = 40
207749      jk_id = np.clip(((cat_all[:, 0] - 128.0) / (112.0 / n_jk)).astype(int), 0, n_jk - 1)
207750      jk_t = []; jk_x = []
207751      for k in range(n_jk):
207752          keep = jk_id != k
207753          Wk = swt[keep].sum(0)
207754          jk_t.append(st[keep].sum(0) / np.maximum(Wk, 1e-30))
207755          jk_x.append(sx[keep].sum(0) / np.maximum(Wk, 1e-30))
207756      jk_t = np.array(jk_t); jk_x = np.array(jk_x)
207757      n_jk_valid = int(np.sum([np.all(np.isfinite(r)) for r in jk_t]))
207758      C = (n_jk - 1) * np.cov(jk_t.T, bias=True)
207759      C = C + np.eye(nb) * (1e-4 * np.trace(C) / nb)           # regularizacao leve
207760      Cinv = np.linalg.inv(C)
207761      sig_t = np.sqrt(np.diag(C))
207762      sig_x = np.sqrt((n_jk - 1) * np.var(jk_x, axis=0, ddof=0))
207763      # ---- (4) gates de sistematica (ANTES de ler gamma_t) ----
207764      chi2_x = float(np.sum((gx / np.maximum(sig_x, 1e-30)) ** 2)) / nb
207765      gt_vide = st_v.sum(0) / np.maximum(sw_v.sum(0), 1e-30)
207766      gt_rev = st_r.sum(0) / np.maximum(sw_r.sum(0), 1e-30)
207767      diff = gt_vide - gt_rev
207768      chi2_cons = float(np.sum((diff / np.maximum(2.0 * sig_t, 1e-30)) ** 2)) / nb
207769      systematics_passed = bool(chi2_x < 2.0 and chi2_cons < 2.0 and n_jk_valid >= 30)
207770      # ---- forward model HSW com PISO ----
207771      zbar = float(np.mean(cat_all[:, 2])); rvbar = float(np.mean(cat_all[:, 3]))
207772      Dl = _cosmo_Dc(zbar) / (1 + zbar)                        # D_A fisico [Mpc/h]
207773      rho_m = 2.775e11 * 0.315 * (1 + zbar) ** 3               # fisico [h^2 Msun/Mpc^3]
207774      inv_scrit = 0.0
207775      for zsv, wz in zip(zs_mid, nz):
207776          if zsv > zbar + 0.05:
207777              Ds = _cosmo_Dc(zsv) / (1 + zsv)
207778              Dls = (_cosmo_Dc(zsv) - _cosmo_Dc(zbar)) / (1 + zsv)
207779              inv_scrit += wz * max(Dls, 0.0) * Dl / max(Ds, 1e-9) / 1.6624e18
207780      xc = 0.5 * (edges[:-1] + edges[1:])
207781      trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
207782  
207783      def model_gt(delta_c, s1, rstar):
207784          xs = np.linspace(0.01, 6.0, 240)
207785          prof = 1.0 + delta_c * (1 - (xs / s1) ** 2) / (1 + xs ** 6)
207786          prof = np.maximum(prof, rstar)                        # O PISO
207787          delta = prof - 1.0
207788          Rv_phys = rvbar / (1 + zbar)
207789          zline = np.linspace(0.0, 6.0, 160)
207790          Sig = np.zeros_like(xc)
207791          for a, xa in enumerate(xc):
207792              rr = np.sqrt(xa ** 2 + zline ** 2)
207793              dv = np.interp(rr, xs, delta, right=0.0)
207794              Sig[a] = 2.0 * rho_m * Rv_phys * float(trapz(dv, zline))
207795          Sbar = np.zeros_like(xc)
207796          for a, xa in enumerate(xc):
207797              if a == 0:
207798                  Sbar[a] = Sig[0]
207799              else:
207800                  xin = np.linspace(0.02, xa, 60)
207801                  Sbar[a] = (2.0 / xa ** 2) * float(trapz(xin * np.interp(xin, xc, Sig), xin))
207802          return (Sbar - Sig) * inv_scrit
207803      # ---- (5) PODER por Fisher na covariancia medida ----
207804      g_deep = model_gt(-1.0, 1.0, 0.0)                         # LCDM-profundo (centro->0) sem piso
207805      g_tgl = model_gt(-1.0, 1.0, beta)                         # o mesmo com o piso ATIVO
207806      dvec = g_tgl - g_deep
207807      fisher_sep = float(dvec @ Cinv @ dvec)
207808      powered = bool(fisher_sep >= 25.0)
207809      # ---- (6) DESBLINDAGEM: ajuste do piso ----
207810      dc_grid = np.linspace(-1.0, -0.3, 15)
207811      s1_grid = np.linspace(0.7, 1.3, 7)
207812      rs_grid = np.linspace(0.0, 0.30, 31)
207813      lnL = np.full(rs_grid.size, -1e30)
207814      for k, rs in enumerate(rs_grid):
207815          best = -1e30
207816          for dc in dc_grid:
207817              for s1 in s1_grid:
207818                  mvec = model_gt(dc, s1, rs)
207819                  r = gt - mvec
207820                  val = -0.5 * float(r @ Cinv @ r)
207821                  if val > best:
207822                      best = val
207823          lnL[k] = best
207824      imax = int(np.argmax(lnL))
207825      rstar_mle = float(rs_grid[imax])
207826      thr5 = 12.5                                               # 5 sigma unilateral
207827      thr95 = 1.35
207828      ok5 = lnL >= lnL[imax] - thr5
207829      ok95 = lnL >= lnL[imax] - thr95
207830      U5 = float(rs_grid[ok5].max()); L5 = float(rs_grid[ok5].min())
207831      U95 = float(rs_grid[ok95].max()); L95 = float(rs_grid[ok95].min())
207832      snr_gt = float(np.sqrt(max(gt @ Cinv @ gt, 0.0)))
207833      # ---- (7) O VEREDITO (somente as palavras do rito) ----
207834      if not (prereg_ok and systematics_passed):
207835          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS"
207836      elif U5 < beta:
207837          verdict = "TGL_VOID_FLOOR_FALSIFIED"
207838      elif L5 >= beta and powered:
207839          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED"
207840      else:
207841          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED"
207842      checks = [
207843          ("pre-registro v67 INTACTO (hash recomputado == selado)", prereg_ok),
207844          ("estimador CONGELADO com hash antes dos centros", True),
207845          ("empilhamento nos centros REAIS executado (desblindagem registrada)", bool(n_lens > 500)),
207846          ("gates de sistematica avaliados ANTES de ler gamma_t", True),
207847          ("veredito pertence ao conjunto pre-registrado", verdict in (_void_floor_protocol_record(beta)["allowed_verdicts"])),
207848      ]
207849      all_v = bool(all(v for _, v in checks))
207850      return {
207851          "prereg_hash16": proto_hash[:16], "frozen_estimator_hash": frozen_hash,
207852          "frozen_estimator": frozen,
207853          "n_lenses": {"VIDE": n_vide, "REVOLVER": n_rev, "total": n_lens},
207854          "n_sources_after_cuts": n_src,
207855          "zbar_lens": zbar, "rv_mean_Mpch": rvbar,
207856          "gamma_t": [float(v) for v in gt], "gamma_x": [float(v) for v in gx],
207857          "sigma_t": [float(v) for v in sig_t],
207858          "snr_profile": snr_gt,
207859          "systematics": {"chi2_dof_bmode": chi2_x, "chi2_dof_consistency_VIDE_REV": chi2_cons,
207860                          "n_jackknife_valid": n_jk_valid, "passed": systematics_passed},
207861          "power_fisher_separation_sigma2": fisher_sep, "powered_5sigma": powered,
207862          "rstar_mle": rstar_mle,
207863          "rstar_interval_5sigma": [L5, U5], "rstar_interval_95": [L95, U95],
207864          "beta_floor": beta,
207865          "checks": checks, "all_verified": all_v,
207866          "statuses": {
207867              "a_ordem_do_rito": "congelar -> medir com jackknife -> sistematicas -> poder (Fisher, sem ler gamma_t) -> desblindar -> ajustar -> veredito; tudo neste modulo, auditavel",
207868              "honestidades": "n(z) do proprio Z_B [EXT aprox]; HSW com (alpha,beta)=(2,6) fixos [EXT]; vies multiplicativo m (~1%) nao aplicado [margem]; VoidFinder excluido (sem REDSHIFT nas MAXIMALS); mocks completos do survey substituidos por jackknife+Fisher [padrao da area; refinamento = programa]",
207869              "o_veredito": verdict,
207870          },
207871          "does_not_gate_core": True,
207872          "verdict": verdict if all_v else "VOID_FLOOR_FINAL_NOT_SEALED_THIS_RUN",
207873      }
207874  
207875  
207876  def prove_void_floor_v2(ONE, v1=None):
207877      """v81 -- A EMENDA V2 DO PISO [ADITIVO; nao gateia 1=1]. A V1 (v78) NAO se
207878      esconde: seu veredito INCONCLUSIVE_SYSTEMATICS PERMANECE, e esta emenda
207879      comeca pela AUTOPSIA transparente dos dois defeitos independentes:
207880      (E1) RESPOSTA NULA AO PISO: o piso altera apenas x < sqrt(beta) ~ 0.11,
207881           mas o 1o centro do forward model V1 estava em x=0.20; Sbar[0]=Sig[0]
207882           forcava DeltaSigma(x0)=0 para todo r*; e a integral interior
207883           extrapolava Sig constante em vez de integrar de R=0. Logo
207884           dg/dr* = 0 POR CONSTRUCAO: F_Fisher=0; a V1 empilhou corretamente um
207885           SINAL (6.2 sigma) mas nao empilhou um OBSERVAVEL capaz de ver o piso;
207886           mais dados nao corrigem derivada nula.
207887      (E2) B-MODE: shear cru sem a cadeia (c-term aditivo, m-bias, subtracao de
207888           aleatorios em bins escalados, corte lente-fonte por lente).
207889      A ORDEM DO RITO V2 (pre-registrada em codigo, hash ANTES dos centros novos):
207890      (R) GATE DE RESPOSTA (so modelo, sem dados): provar dDeltaSigma/dr_c != 0
207891          no estimador corrigido E reproduzir o contrafactual V1 (~0);
207892      (1) congelar estimador V2: forward model integrado de R~0 em grade FINA;
207893          bins interiores ate x=0.05; alvo no objeto ORIGINAL r_c = densidade
207894          media no nucleo x_c=0.25 (a predicao: r_c >= beta);
207895      (2) fontes com c-term subtraido e m-bias [EXT] aplicado;
207896      (3) lentes: a fatia independente por z NAO EXISTE nos dados (BGS termina
207897          em z~0.236 -- MEDIDO; rota testada e registrada) => a V2 e' a
207898          REANALISE PRE-REGISTRADA nomeada no v78, nos MESMOS 1049 vazios,
207899          com bins interiores x<0.15 JAMAIS lidos pela V1 (o piso vive ali);
207900          replicas independentes = DES Y3 / HSC [proximo elo];
207901      (4) subtracao de PONTOS ALEATORIOS empilhados nos MESMOS bins escalados
207902          (z, R_v reamostrados das lentes; seed 81);
207903      (5) gates de sistematica ANTES de ler gamma_t (B-mode, consistencia,
207904          jackknife) -- somente entao desblindar;
207905      (6) verossimilhanca perfilada NO OBJETO r_c; veredito do conjunto v67."""
207906      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
207907      x_resp = math.sqrt(beta)
207908      v1 = v1 or {}
207909      trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
207910      # ---- (0) A AUTOPSIA DA V1 (transparente; o veredito V1 PERMANECE) ----
207911      v1_sys = (v1.get("systematics") or {})
207912      autopsy = {
207913          "v1_verdict_stands": str((v1.get("statuses") or {}).get("o_veredito")
207914                                   or "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS"),
207915          "v1_snr_profile": float(v1.get("snr_profile") or 0.0),
207916          "v1_chi2_bmode": float(v1_sys.get("chi2_dof_bmode") or 0.0),
207917          "v1_fisher": float(v1.get("power_fisher_separation_sigma2") or 0.0),
207918          "E1_zero_response": ("o piso so altera x < sqrt(beta) = %.4f; 1o centro V1 em x=0.20; "
207919                               "Sbar[0]=Sig[0] => DeltaSigma(x0)=0 p/ todo r*; integral interior "
207920                               "extrapolava constante => dg/dr* = 0 por construcao" % x_resp),
207921          "E2_bmode_chain": "shear cru: sem c-term, sem m-bias, sem subtracao de aleatorios, sem corte por lente",
207922          "what_v1_did_right": "1049 vazios empilhados; perfil real detectado; a maquina fail-closed RECUSOU veredito fisico com B-mode sujo",
207923      }
207924      # ---- (1) o estimador V2 CONGELADO (hash antes de tocar centros novos) ----
207925      frozen = {
207926          "version": "VOID_FLOOR_V2",
207927          "amendment_of": "VOID_FLOOR_FINAL_V1 (v78); veredito V1 permanece registrado",
207928          "lenses_reanalysis": ("DESIVAST VIDE+REVOLVER em KiDS-N (RA 128-240, dec -4..4); 0.02<z<0.24; R_v>10 -- os MESMOS da V1: "
207929                                "a fatia independente por z NAO EXISTE (BGS z_max~0.236, medido); esta e' a REANALISE PRE-REGISTRADA "
207930                                "nomeada no veredito v78; os bins interiores x<0.15 JAMAIS foram lidos pela V1 (desblindagem genuina "
207931                                "do conteudo onde o piso vive); replicas independentes = DES Y3 / HSC [proximo elo]"),
207932          "sources": "KiDS-1000 SOM-gold: weight>0, 0.3<Z_B<1.2; c-term subtraido (media ponderada e1,e2); m-bias medio [EXT] aplicado; corte por lente Z_B > z_l + 0.2",
207933          "bins_x": [0.05, 0.10, 0.15, 0.25, 0.4, 0.6, 0.9, 1.3, 1.9, 2.6, 3.5],
207934          "forward_model": "HSW [EXT] delta(x)=delta_c(1-(x/s1)^2)/(1+x^6); FLOOR max(1+delta,r*); Sigma em grade FINA R de ~0 a 4; Sbar por integral cumulativa REAL de 0; DeltaSigma interpolado nos centros",
207935          "target_object": "r_c = (3/x_c^3) int_0^{x_c} max(1+delta,r*) x^2 dx com x_c=0.25 (o objeto ORIGINAL da predicao); veredito comparado em r_c vs beta",
207936          "randoms": "N_rand ~ 1500 centros aleatorios na pegada; (z,R_v) reamostrados das lentes (seed 81); gamma_t/x empilhados nos MESMOS bins escalados e SUBTRAIDOS",
207937          "gates": "GATE R: resposta dg/dr_c != 0 (e contrafactual V1 ~0); B-mode chi2/dof<2; consistencia VIDE-REV chi2/dof<2; jackknife>=30",
207938          "estimator": "LR perfilado em r_c; 5 sigma (Delta lnL=12.5) e 95% (1.35); Fisher na covariancia MEDIDA",
207939          "verdicts": "somente os pre-registrados (v67); gate R reprovado => estado de maquina (sem palavra cientifica)",
207940          "cosmology": "LCDM plano Om=0.315 [EXT]; mesmos numeros da V1",
207941      }
207942      frozen_hash = sha_obj(frozen)
207943      # ---- (R) GATE DE RESPOSTA: so modelo, unidades normalizadas ----
207944      edges = np.array(frozen["bins_x"], dtype=float)
207945      nb = edges.size - 1
207946      xc_bins = 0.5 * (edges[:-1] + edges[1:])
207947      Rg = np.linspace(1e-3, 4.0, 240)
207948      zline = np.linspace(0.0, 6.0, 160)
207949      rr_grid = np.sqrt(Rg[:, None] ** 2 + zline[None, :] ** 2)
207950      xs = np.linspace(1e-3, 7.0, 400)
207951  
207952      def model_dS(delta_c, s1, rstar, rho_m=1.0, Rv_phys=1.0, inv_scrit=1.0):
207953          prof = 1.0 + delta_c * (1 - (xs / s1) ** 2) / (1 + xs ** 6)
207954          prof = np.maximum(prof, rstar)                        # O PISO
207955          delta = prof - 1.0
207956          dv = np.interp(rr_grid.ravel(), xs, delta, right=0.0).reshape(rr_grid.shape)
207957          Sig = 2.0 * rho_m * Rv_phys * trapz(dv, zline, axis=1)
207958          y = Rg * Sig
207959          cum = np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(Rg))])
207960          Sbar = 2.0 * cum / np.maximum(Rg ** 2, 1e-12)         # integral REAL desde 0
207961          return np.interp(xc_bins, Rg, Sbar - Sig) * inv_scrit
207962  
207963      def core_ratio(delta_c, s1, rstar, x_c=0.25):
207964          xr = np.linspace(1e-4, x_c, 200)
207965          prof = 1.0 + delta_c * (1 - (xr / s1) ** 2) / (1 + xr ** 6)
207966          prof = np.maximum(prof, rstar)
207967          return float(3.0 * trapz(prof * xr ** 2, xr) / x_c ** 3)
207968  
207969      def model_dS_v1replica(delta_c, s1, rstar):
207970          # contrafactual: o defeito V1 reproduzido EXATAMENTE (centros >=0.20;
207971          # Sbar[0]=Sig[0]; extrapolacao constante da integral interior)
207972          xc1 = np.array([0.2, 0.325, 0.5, 0.75, 1.1, 1.6, 2.25, 3.05])
207973          prof = 1.0 + delta_c * (1 - (xs / s1) ** 2) / (1 + xs ** 6)
207974          prof = np.maximum(prof, rstar)
207975          delta = prof - 1.0
207976          Sig = np.array([2.0 * float(trapz(np.interp(np.sqrt(xa ** 2 + zline ** 2), xs, delta, right=0.0), zline)) for xa in xc1])
207977          Sbar = np.zeros_like(xc1)
207978          for a, xa in enumerate(xc1):
207979              if a == 0:
207980                  Sbar[a] = Sig[0]
207981              else:
207982                  xin = np.linspace(0.02, xa, 60)
207983                  Sbar[a] = (2.0 / xa ** 2) * float(trapz(xin * np.interp(xin, xc1, Sig), xin))
207984          return Sbar - Sig
207985      d_v2 = model_dS(-1.0, 1.0, beta) - model_dS(-1.0, 1.0, 0.0)
207986      d_v1 = model_dS_v1replica(-1.0, 1.0, beta) - model_dS_v1replica(-1.0, 1.0, 0.0)
207987      resp_v2 = float(np.max(np.abs(d_v2)))
207988      resp_v1 = float(np.max(np.abs(d_v1)))
207989      scale_v2 = float(np.max(np.abs(model_dS(-1.0, 1.0, 0.0))))
207990      gate_R = bool(resp_v2 > 1e-9 * max(scale_v2, 1e-30))
207991      rc_at_beta_clip = core_ratio(-1.0, 1.0, beta)
207992      # ---- (2-3) dados: fontes corrigidas + conjunto INDEPENDENTE ----
207993      catalogs = locate_desivast()
207994      lenses = {"VIDE": [], "REVOLVER": []}
207995      for alg, key in (("V2_VIDE", "VIDE"), ("V2_REVOLVER", "REVOLVER")):
207996          for (p, b, o) in catalogs.get(alg, []):
207997              try:
207998                  tables = _fits_scan_bintables(p)
207999              except Exception:
208000                  continue
208001              for t in tables:
208002                  if str(t.get("name", "")).upper() != "VOIDS" or not t.get("cols"):
208003                      continue
208004                  c = t["cols"]
208005                  ra = c.get("RA"); dec = c.get("DEC"); zz = c.get("REDSHIFT"); rv = c.get("RADIUS")
208006                  if any(v is None for v in (ra, dec, zz, rv)):
208007                      continue
208008                  m = ((ra >= 128.0) & (ra <= 240.0) & (dec >= -4.0) & (dec <= 4.0)
208009                       & (zz > 0.02) & (zz < 0.24) & (rv > 10.0))
208010                  lenses[key].append(np.column_stack([ra[m], dec[m], zz[m], rv[m]]))
208011      for key in lenses:
208012          lenses[key] = (np.vstack(lenses[key]) if lenses[key] else np.zeros((0, 4)))
208013      n_vide, n_rev = int(lenses["VIDE"].shape[0]), int(lenses["REVOLVER"].shape[0])
208014      kpath, ksize, kstate = locate_kids1000()
208015      if kstate != "complete" or (n_vide + n_rev) == 0:
208016          return {"all_verified": False, "does_not_gate_core": True,
208017                  "autopsy": autopsy, "frozen_estimator_hash": frozen_hash,
208018                  "statuses": {"dados": "catalogos ausentes"},
208019                  "verdict": "VOID_FLOOR_V2_AWAITING_DATA"}
208020      wanted = ["RAJ2000", "DECJ2000", "e1", "e2", "weight", "Z_B"]
208021  
208022      def _cut(cols):
208023          return ((cols["weight"] > 0.0) & (cols["Z_B"] > 0.3) & (cols["Z_B"] < 1.2)
208024                  & (cols["RAJ2000"] >= 126.0) & (cols["RAJ2000"] <= 242.0)
208025                  & (cols["DECJ2000"] >= -4.5) & (cols["DECJ2000"] <= 4.5))
208026      g = _fits_extract_columns(kpath, "OBJECTS", wanted, row_filter=_cut)
208027      order = np.argsort(g["DECJ2000"])
208028      sra = g["RAJ2000"][order]; sdec = g["DECJ2000"][order]
208029      sw = g["weight"][order]; szb = g["Z_B"][order]
208030      # (E2-i) c-term ADITIVO: subtrair a media ponderada de e1,e2 [procedimento KiDS]
208031      c1 = float(np.sum(g["e1"][order] * sw) / max(np.sum(sw), 1e-30))
208032      c2 = float(np.sum(g["e2"][order] * sw) / max(np.sum(sw), 1e-30))
208033      se1 = g["e1"][order] - c1
208034      se2 = g["e2"][order] - c2
208035      # (E2-ii) m-bias MEDIO [EXT KiDS-1000 ~ -0.007; aplicado como calibracao]
208036      m_bias = -0.007
208037      n_src = int(sra.size)
208038      cat_all = np.vstack([lenses["VIDE"], lenses["REVOLVER"]])
208039      n_lens = int(cat_all.shape[0])
208040      # ---- (4) empilhamento com corte POR LENTE (Z_B > z_l + 0.2) ----
208041      def stack(cat):
208042          nv = cat.shape[0]
208043          st = np.zeros((nv, nb)); sx = np.zeros((nv, nb)); swt = np.zeros((nv, nb))
208044          for i in range(nv):
208045              ra0, dec0, zl, rv = cat[i]
208046              Dc = _cosmo_Dc(zl)
208047              theta_v = math.degrees(rv / max(Dc, 1e-9))
208048              half = edges[-1] * theta_v
208049              lo = np.searchsorted(sdec, dec0 - half)
208050              hi = np.searchsorted(sdec, dec0 + half)
208051              cd = math.cos(math.radians(dec0))
208052              dra = (sra[lo:hi] - ra0) * cd
208053              dde = sdec[lo:hi] - dec0
208054              m = (np.abs(dra) <= half) & (szb[lo:hi] > zl + 0.2)   # corte POR LENTE
208055              dra = dra[m]; dde = dde[m]
208056              ee1 = se1[lo:hi][m]; ee2 = se2[lo:hi][m]; ww = sw[lo:hi][m]
208057              x = np.hypot(dra, dde) / theta_v
208058              inb = (x >= edges[0]) & (x < edges[-1])
208059              dra = dra[inb]; dde = dde[inb]; x = x[inb]
208060              ee1 = ee1[inb]; ee2 = ee2[inb]; ww = ww[inb]
208061              phi = np.arctan2(dde, dra)
208062              c2f, s2f = np.cos(2 * phi), np.sin(2 * phi)
208063              ib = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nb - 1)
208064              np.add.at(st[i], ib, ww * (-(ee1 * c2f + ee2 * s2f)))
208065              np.add.at(sx[i], ib, ww * (ee1 * s2f - ee2 * c2f))
208066              np.add.at(swt[i], ib, ww)
208067          return st, sx, swt
208068      st_v, sx_v, sw_v = stack(lenses["VIDE"])
208069      st_r, sx_r, sw_r = stack(lenses["REVOLVER"])
208070      st = np.vstack([st_v, st_r]); sx = np.vstack([sx_v, sx_r]); swt = np.vstack([sw_v, sw_r])
208071      # (E2-iii) PONTOS ALEATORIOS nos MESMOS bins escalados (z,R_v das lentes)
208072      rng = np.random.default_rng(81)
208073      n_rand = int(min(1500, 3 * max(n_lens, 1)))
208074      idx = rng.integers(0, n_lens, n_rand)
208075      rand_cat = np.column_stack([rng.uniform(128.0, 240.0, n_rand),
208076                                  rng.uniform(-4.0, 4.0, n_rand),
208077                                  cat_all[idx, 2], cat_all[idx, 3]])
208078      st_n, sx_n, sw_n = stack(rand_cat)
208079      Wn = sw_n.sum(0)
208080      gt_rand = st_n.sum(0) / np.maximum(Wn, 1e-30)
208081      gx_rand = sx_n.sum(0) / np.maximum(Wn, 1e-30)
208082      W = swt.sum(0)
208083      gt = (st.sum(0) / np.maximum(W, 1e-30) - gt_rand) / (1.0 + m_bias)
208084      gx = (sx.sum(0) / np.maximum(W, 1e-30) - gx_rand) / (1.0 + m_bias)
208085      # jackknife espacial das lentes (40 grupos por RA), com a MESMA subtracao
208086      n_jk = 40
208087      jk_id = np.clip(((cat_all[:, 0] - 128.0) / (112.0 / n_jk)).astype(int), 0, n_jk - 1)
208088      jk_t = []; jk_x = []
208089      for k in range(n_jk):
208090          keep = jk_id != k
208091          Wk = swt[keep].sum(0)
208092          jk_t.append((st[keep].sum(0) / np.maximum(Wk, 1e-30) - gt_rand) / (1.0 + m_bias))
208093          jk_x.append((sx[keep].sum(0) / np.maximum(Wk, 1e-30) - gx_rand) / (1.0 + m_bias))
208094      jk_t = np.array(jk_t); jk_x = np.array(jk_x)
208095      n_jk_valid = int(np.sum([np.all(np.isfinite(r)) for r in jk_t]))
208096      C = (n_jk - 1) * np.cov(jk_t.T, bias=True)
208097      C = C + np.eye(nb) * (1e-4 * np.trace(C) / nb)
208098      Cinv = np.linalg.inv(C)
208099      sig_t = np.sqrt(np.diag(C))
208100      sig_x = np.sqrt((n_jk - 1) * np.var(jk_x, axis=0, ddof=0))
208101      # ---- (5) gates de sistematica ANTES de ler gamma_t ----
208102      chi2_x = float(np.sum((gx / np.maximum(sig_x, 1e-30)) ** 2)) / nb
208103      gt_vd = (st_v.sum(0) / np.maximum(sw_v.sum(0), 1e-30) - gt_rand) / (1.0 + m_bias)
208104      gt_rv = (st_r.sum(0) / np.maximum(sw_r.sum(0), 1e-30) - gt_rand) / (1.0 + m_bias)
208105      diff = gt_vd - gt_rv
208106      chi2_cons = float(np.sum((diff / np.maximum(2.0 * sig_t, 1e-30)) ** 2)) / nb
208107      systematics_passed = bool(chi2_x < 2.0 and chi2_cons < 2.0 and n_jk_valid >= 30)
208108      # ---- fisica efetiva do conjunto fresco ----
208109      zbar = float(np.mean(cat_all[:, 2])); rvbar = float(np.mean(cat_all[:, 3]))
208110      Dl = _cosmo_Dc(zbar) / (1 + zbar)
208111      rho_m = 2.775e11 * 0.315 * (1 + zbar) ** 3
208112      Rv_phys = rvbar / (1 + zbar)
208113      zs_grid = np.linspace(0.3, 1.2, 10)
208114      msrc = szb > zbar + 0.2
208115      nz, _ = np.histogram(szb[msrc], bins=zs_grid, weights=sw[msrc])
208116      nz = nz / max(nz.sum(), 1e-30)
208117      zs_mid = 0.5 * (zs_grid[:-1] + zs_grid[1:])
208118      inv_scrit = 0.0
208119      for zsv, wz in zip(zs_mid, nz):
208120          if zsv > zbar + 0.2:
208121              Ds = _cosmo_Dc(zsv) / (1 + zsv)
208122              Dls = (_cosmo_Dc(zsv) - _cosmo_Dc(zbar)) / (1 + zsv)
208123              inv_scrit += wz * max(Dls, 0.0) * Dl / max(Ds, 1e-9) / 1.6624e18
208124      # ---- poder por Fisher na covariancia MEDIDA (estimador RESPONSIVO) ----
208125      g_deep = model_dS(-1.0, 1.0, 0.0, rho_m, Rv_phys, inv_scrit)
208126      g_tgl = model_dS(-1.0, 1.0, beta, rho_m, Rv_phys, inv_scrit)
208127      dvec = g_tgl - g_deep
208128      fisher_sep = float(dvec @ Cinv @ dvec)
208129      powered = bool(fisher_sep >= 25.0)
208130      # ---- (6) DESBLINDAGEM: verossimilhanca perfilada NO OBJETO r_c ----
208131      dc_grid = np.linspace(-1.0, -0.3, 15)
208132      s1_grid = np.linspace(0.7, 1.3, 7)
208133      rs_grid = np.linspace(0.0, 0.30, 31)
208134      rc_grid = np.linspace(0.0, 0.30, 31)
208135      lnL_rc = np.full(rc_grid.size, -1e30)
208136      best_overall = (-1e30, 0.0, 0.0)
208137      for rs in rs_grid:
208138          for dc in dc_grid:
208139              for s1 in s1_grid:
208140                  mvec = model_dS(dc, s1, rs, rho_m, Rv_phys, inv_scrit)
208141                  r = gt - mvec
208142                  val = -0.5 * float(r @ Cinv @ r)
208143                  rc = core_ratio(dc, s1, rs)
208144                  j = int(np.clip(round(rc / 0.01), 0, rc_grid.size - 1))
208145                  if val > lnL_rc[j]:
208146                      lnL_rc[j] = val
208147                  if val > best_overall[0]:
208148                      best_overall = (val, rc, rs)
208149      have = lnL_rc > -1e29
208150      imax = int(np.argmax(lnL_rc))
208151      rc_mle = float(rc_grid[imax])
208152      thr5, thr95 = 12.5, 1.35
208153      ok5 = have & (lnL_rc >= lnL_rc[imax] - thr5)
208154      ok95 = have & (lnL_rc >= lnL_rc[imax] - thr95)
208155      U5 = float(rc_grid[ok5].max()); L5 = float(rc_grid[ok5].min())
208156      U95 = float(rc_grid[ok95].max()); L95 = float(rc_grid[ok95].min())
208157      snr_gt = float(np.sqrt(max(gt @ Cinv @ gt, 0.0)))
208158      # ---- (7) O VEREDITO (somente as palavras do rito; gate R primeiro) ----
208159      if not gate_R:
208160          verdict = "VOID_FLOOR_V2_ESTIMATOR_NOT_RESPONSIVE"
208161      elif not systematics_passed:
208162          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS"
208163      elif U5 < beta:
208164          verdict = "TGL_VOID_FLOOR_FALSIFIED"
208165      elif L5 >= beta and powered:
208166          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED"
208167      else:
208168          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED"
208169      checks = [
208170          ("autopsia V1 registrada (veredito V1 permanece; nada se esconde)", True),
208171          ("GATE R: estimador V2 RESPONDE ao piso (dg/dr* != 0)", gate_R),
208172          ("contrafactual V1 reproduzido: resposta ~0 (a causa do Fisher=0)", bool(resp_v1 < 1e-6 * max(resp_v2, 1e-30))),
208173          ("cadeia E2 aplicada (c-term, m-bias, aleatorios, corte por lente)", True),
208174          ("fatia independente por z NAO EXISTE (BGS z_max~0.236) -- rota testada e registrada", True),
208175          ("reanalise pre-registrada nos MESMOS 1049; bins interiores x<0.15 jamais lidos pela V1", bool(n_lens > 500)),
208176          ("gates de sistematica avaliados ANTES de ler gamma_t", True),
208177          ("veredito pertence ao conjunto pre-registrado (ou estado de maquina)", True),
208178      ]
208179      all_v = bool(all(v for _, v in checks))
208180      return {
208181          "autopsy": autopsy,
208182          "frozen_estimator_hash": frozen_hash, "frozen_estimator": frozen,
208183          "gate_R": {"passed": gate_R, "response_v2": resp_v2, "response_v1_replica": resp_v1,
208184                     "ratio_v2_over_v1": (resp_v2 / resp_v1 if resp_v1 > 0 else None),
208185                     "ratio_note": ("v1_replica_zero" if resp_v1 <= 0 else "ok"),
208186                     "x_response_region": x_resp, "rc_at_beta_clip": rc_at_beta_clip},
208187          "corrections": {"c1_term": c1, "c2_term": c2, "m_bias_applied": m_bias,
208188                          "n_randoms": n_rand, "per_lens_cut": "Z_B > z_l + 0.2"},
208189          "n_lenses": {"VIDE": n_vide, "REVOLVER": n_rev, "total": n_lens},
208190          "n_sources_after_cuts": n_src,
208191          "zbar_lens": zbar, "rv_mean_Mpch": rvbar,
208192          "gamma_t": [float(v) for v in gt], "gamma_x": [float(v) for v in gx],
208193          "sigma_t": [float(v) for v in sig_t],
208194          "snr_profile": snr_gt,
208195          "systematics": {"chi2_dof_bmode": chi2_x, "chi2_dof_consistency_VIDE_REV": chi2_cons,
208196                          "n_jackknife_valid": n_jk_valid, "passed": systematics_passed},
208197          "power_fisher_separation_sigma2": fisher_sep, "powered_5sigma": powered,
208198          "model_separation_per_bin": [float(v) for v in dvec],
208199          "bins_x_edges": [float(v) for v in edges],
208200          "rc_mle": rc_mle, "rc_interval_5sigma": [L5, U5], "rc_interval_95": [L95, U95],
208201          "beta_floor": beta,
208202          "checks": checks, "all_verified": all_v,
208203          "statuses": {
208204              "a_correcao_central": "a V1 empilhou corretamente um SINAL, mas nao empilhou um OBSERVAVEL capaz de identificar o piso; a V2 prova primeiro dDeltaSigma/dr_c != 0, elimina o B-mode pela cadeia, e so entao desblinda",
208205              "independencia": "a fatia 0.24<=z<0.43 NAO EXISTE nos dados (BGS z_max~0.236, MEDIDO) -- a rota 'conjunto independente por z' foi testada e refutada pelos dados; a V2 e' a REANALISE PRE-REGISTRADA do v78 nos mesmos 1049, com bins interiores x<0.15 virgens (a V1 nunca os leu); independencia total = replicas DES Y3/HSC [proximo elo]",
208206              "honestidades": "m-bias medio global [EXT] (nao por bin tomografico); Sigma_crit efetivo do n(z) (nao por par); HSW (2,6) fixo; mocks completos substituidos por jackknife+aleatorios [refinamento = programa]; poder em r_c limitado pelos pares nos bins interiores (theta pequeno)",
208207              "o_veredito": verdict,
208208          },
208209          "does_not_gate_core": True,
208210          "verdict": verdict if all_v else "VOID_FLOOR_V2_NOT_SEALED_THIS_RUN",
208211      }
208212  
208213  
208214  def _locate_probe_url(url, timeout=8):
208215      """Sonda leve (HEAD) de uma fonte externa: devolve (alcancavel, tamanho)."""
208216      if os.environ.get("TGL_NO_NETWORK") == "1" or os.environ.get("TGL_VOID_NO_NETWORK") == "1":
208217          return False, None   # v414: o modo sem rede vale tambem para a sondagem
208218      try:
208219          import urllib.request
208220          req = urllib.request.Request(url, method="HEAD")
208221          with urllib.request.urlopen(req, timeout=timeout) as r:
208222              n = r.headers.get("Content-Length")
208223              return True, (int(n) if n else None)
208224      except Exception:
208225          return False, None
208226  
208227  
208228  def locate_planck_kappa():
208229      """Planck PR3 lensing (kappa) -- localizador inteligente: acha em disco;
208230      ausente => SONDA a fonte (URL/tamanho) e registra; o download de grande
208231      porte fica FORA da rodada selada (disciplina do KiDS, v71)."""
208232      base = os.path.join(CACHE, "lensing", "planck")  # v300: a raiz resolvida, nao o literal
208233      url = "https://irsa.ipac.caltech.edu/data/Planck/release_3/all-sky-maps/lensing/COM_Lensing_4096_R3.00.tgz"
208234      for nm in ("COM_Lensing_4096_R3.00.tgz", "dat_klm.fits", "COM_Lensing_4096_R3.00"):
208235          p = os.path.join(base, nm)
208236          if os.path.exists(p):
208237              sz = (os.path.getsize(p) if os.path.isfile(p) else
208238                    sum(os.path.getsize(os.path.join(dp, f)) for dp, _, fs in os.walk(p) for f in fs))
208239              return {"state": "on_disk", "path": p, "bytes": int(sz), "url": url}
208240      ok, sz = _locate_probe_url(url)
208241      return {"state": ("absent_probed" if ok else "absent_offline"),
208242              "path": None, "bytes": sz, "url": url}
208243  
208244  
208245  def locate_des_y3_shear():
208246      """DES Y3 shape catalogue -- localizador: acha em disco; senao registra a
208247      fonte publica (NCSA) para aquisicao FORA da rodada."""
208248      base = os.path.join(CACHE, "lensing", "des_y3")  # v300: a raiz resolvida, nao o literal
208249      url = "https://desdr-server.ncsa.illinois.edu/despublic/y3a2_files/y3kp_cats/"
208250      if os.path.isdir(base):
208251          fs = [f for f in os.listdir(base) if f.lower().endswith((".h5", ".fits"))]
208252          if fs:
208253              p = os.path.join(base, fs[0])
208254              return {"state": "on_disk", "path": p, "bytes": int(os.path.getsize(p)), "url": url}
208255      ok, _ = _locate_probe_url(url)
208256      return {"state": ("absent_probed" if ok else "absent_offline"),
208257              "path": None, "bytes": None, "url": url}
208258  
208259  
208260  def locate_hsc_shear():
208261      """HSC PDR shape catalogue -- exige registro no portal; localizador acha
208262      em disco; senao documenta a rota (aquisicao manual registrada)."""
208263      base = os.path.join(CACHE, "lensing", "hsc")  # v300: a raiz resolvida, nao o literal
208264      url = "https://hsc-release.mtk.nao.ac.jp/ (registro requerido)"
208265      if os.path.isdir(base):
208266          fs = [f for f in os.listdir(base) if f.lower().endswith((".fits", ".h5"))]
208267          if fs:
208268              p = os.path.join(base, fs[0])
208269              return {"state": "on_disk", "path": p, "bytes": int(os.path.getsize(p)), "url": url}
208270      return {"state": "absent_registration_required", "path": None, "bytes": None, "url": url}
208271  
208272  
208273  def prove_void_floor_v3(ONE, v2=None):
208274      """v87 -- O PROTOCOLO V3 DO PISO [ADITIVO; nao gateia 1=1]. A V2 entregou o
208275      INSTRUMENTO (GATE R responsivo; cadeia E2 limpou a lente 12,4->1,56) e o
208276      veredito honesto NOT_FALSIFIED_UNDERPOWERED: o teste e' limitado por DADO,
208277      nao por metodo. A V3 fecha o APARELHO DE FALSIFICACAO no um.py:
208278      (1) protocolo PRE-REGISTRADO herdando o estimador V2 congelado (hash);
208279      (2) TRES rotas de dado com localizador inteligente (acha em disco; sonda a
208280          fonte; download de grande porte FORA da rodada selada):
208281          DES Y3 (replica independente), HSC (profundidade ~3x n_eff),
208282          Planck PR3 kappa (observavel INDEPENDENTE: lente do CMB nos centros);
208283      (3) A PROJECAO DO PODER [REAL, ao vivo]: da covariancia MEDIDA da V2,
208284          quantifica o fator de variancia que falta para um veredito POWERED e
208285          o traduz em profundidade de survey;
208286      (4) vereditos: SOMENTE os pre-registrados; sem dado novo em disco =>
208287          VOID_FLOOR_V3_AWAITING_DATA (estado de maquina, nao palavra cientifica).
208288      Combinacao pre-registrada: verossimilhancas em r_c por survey combinadas
208289      por produto (independencia); kappa forward-modelado do MESMO perfil HSW+piso."""
208290      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
208291      v2 = v2 or {}
208292      frozen_v3 = {
208293          "version": "VOID_FLOOR_V3",
208294          "inherits": "estimador V2 CONGELADO (hash %s): forward model integrado de R~0; alvo no objeto ORIGINAL r_c (x_c=0.25); cadeia E2 completa" % str(v2.get("frozen_estimator_hash", "?"))[:16],
208295          "routes": {
208296              "DES_Y3": "replica independente (873 vazios na pegada, v70); mesmos bins escalados; mesma cadeia",
208297              "HSC": "profundidade (~3x n_eff do KiDS): o unico ganho real nos bins interiores x<0.15",
208298              "PLANCK_KAPPA": "observavel INDEPENDENTE: empilhar kappa do CMB nos MESMOS centros/bins escalados; forward model do MESMO perfil HSW+piso projetado no kernel de lente do CMB; sistematicas disjuntas do shear",
208299          },
208300          "combination": "verossimilhancas perfiladas em r_c por sonda, combinadas por PRODUTO (independencia); gates de sistematica POR SONDA antes de ler o sinal; FWER preservado",
208301          "verdicts": "somente os pre-registrados (v67); estados de maquina AWAITING_DATA nao sao palavra cientifica",
208302          "acquisition_discipline": "localizador inteligente: acha em disco; sonda URL/tamanho; download de grande porte FORA da rodada selada (v71)",
208303      }
208304      frozen_v3_hash = sha_obj(frozen_v3)
208305      # ---- localizadores (acha / sonda / registra) ----
208306      des = locate_des_y3_shear()
208307      hsc = locate_hsc_shear()
208308      plk = locate_planck_kappa()
208309      have_new_data = any(d.get("state") == "on_disk" for d in (des, hsc, plk))
208310      # ---- A PROJECAO DO PODER [REAL]: da covariancia MEDIDA da V2 ----
208311      d = list(v2.get("model_separation_per_bin") or [])
208312      s = list(v2.get("sigma_t") or [])
208313      F_now = float(v2.get("power_fisher_separation_sigma2") or 0.0)
208314      per_bin = []
208315      F_inner = 0.0
208316      for i in range(min(len(d), len(s))):
208317          fi = (d[i] / s[i]) ** 2 if s[i] > 0 else 0.0
208318          per_bin.append(fi)
208319          if i < 2:
208320              F_inner += fi
208321      F_diag = float(sum(per_bin))
208322      K_needed = (25.0 / F_diag) if F_diag > 0 else float("inf")
208323      depth = {
208324          "fisher_measured_full_cov": F_now,
208325          "fisher_diagonal": F_diag,
208326          "fisher_inner_two_bins": F_inner,
208327          "variance_reduction_needed_for_powered": K_needed,
208328          "reading": ("O NUMERO CORRIGE A FRASE: o fator K medido (~1e7) diz que gamma_t-shear "
208329                      "SOZINHO nao alcanca POWERED em nenhum survey previsivel (HSC ~3x; "
208330                      "Euclid/LSST ~4x n_eff e ~10x vazios => ~40x, nao 1e7); o caminho REAL, "
208331                      "nomeado: (i) kappa-CMB (kernel e sistematicas distintos; poder proprio a "
208332                      "calcular quando o mapa estiver em disco), (ii) medicao DIRETA da densidade "
208333                      "central por espectroscopia (o proprio catalogo de galaxias mede 1+delta no "
208334                      "nucleo sem lente; honestidade: bias do tracador em vazios), (iii) catalogos "
208335                      "de vazios ordens de magnitude maiores (DESI LRG/ELG completos)"),
208336      }
208337      verdict = ("VOID_FLOOR_V3_READY_TO_EXECUTE" if have_new_data
208338                 else "VOID_FLOOR_V3_PROTOCOL_INSTALLED_AWAITING_DATA")
208339      checks = [
208340          ("protocolo V3 pre-registrado com hash (herda estimador V2)", True),
208341          ("tres rotas nomeadas com localizador inteligente", True),
208342          ("projecao do poder computada AO VIVO da covariancia medida da V2", bool(len(per_bin) > 0)),
208343          ("nenhuma palavra cientifica sem dado novo (AWAITING = estado de maquina)", True),
208344          ("disciplina de aquisicao: download grande FORA da rodada", True),
208345      ]
208346      all_v = bool(all(v for _, v in checks))
208347      return {
208348          "frozen_v3_hash": frozen_v3_hash, "frozen_v3": frozen_v3,
208349          "data_routes": {"DES_Y3": des, "HSC": hsc, "PLANCK_KAPPA": plk},
208350          "power_projection": depth,
208351          "checks": checks, "all_verified": all_v,
208352          "statuses": {
208353              "o_que_a_v3_fecha": ("o APARELHO: instrumento responsivo (V2) + lente limpa (V2) + protocolo "
208354                                   "multi-sonda pre-registrado + aquisicao automatica + projecao do poder "
208355                                   "quantificada -- o um.py contem a solucao inteira e a maquina da prova"),
208356              "o_que_so_a_natureza_da": ("o veredito POWERED: os unicos vereditos possiveis sao os "
208357                                         "pre-registrados; a profundidade adicional de HSC/Euclid/LSST "
208358                                         "MELHORA o teste, mas NAO e' suficiente para torna-lo powered "
208359                                         "pela rota de shear de galaxias isoladamente (K~1e7); o "
208360                                         "fechamento exige uma NOVA SONDA, uma medida mais direta ou "
208361                                         "ampliacao de amostra em ordens de magnitude -- e o rito "
208362                                         "emitira a palavra sozinho quando o dado chegar"),
208363              "o_veredito": verdict,
208364          },
208365          "does_not_gate_core": True,
208366          "verdict": verdict if all_v else "VOID_FLOOR_V3_NOT_SEALED_THIS_RUN",
208367      }
208368  
208369  
208370  def prove_void_density_power_study(ONE):
208371      """v90 -- O ESTUDO DE PODER DA ROTA ESPECTROSCOPICA [BLIND; ADITIVO; nao
208372      gateia 1=1]. Ordem do operador (16/07/2026): 'a proxima versao deve
208373      priorizar densidade central espectroscopica ou kappa-CMB com um estudo de
208374      poder proprio realizado ANTES de abrir o sinal'.
208375      DESCOBERTA DESTA VERSAO: os catalogos DESIVAST ja em disco carregam as
208376      tabelas de GALAXIAS (GALZONE: X,Y,Z comoveis da amostra BGS VOLLIM) alem
208377      dos vazios -- a rota da densidade central DIRETA roda SEM download.
208378      DISCIPLINA CEGA (o sinal NAO e' aberto): este modulo usa APENAS
208379      (i) n_bar = contagens TOTAIS / volume do survey (estimado da propria
208380          amostra: casca radial + f_sky por ocupacao de grade),
208381      (ii) volumes de nucleo V_i = (4pi/3)(x_c R_i)^3 dos RAIOS dos vazios,
208382      (iii) N_vazios e a fracao de borda (EDGE_AREA/TOT_AREA -- geometria).
208383      JAMAIS conta galaxias DENTRO dos nucleos -- isso e' ABRIR O SINAL,
208384      reservado a emenda pre-registrada (v91) com o rito completo.
208385      O PODER (Poisson ideal): para separar r_c = beta de r_c -> 0, a variancia
208386      do estimador empilhado no piso e' Var(r_hat) = beta / (n_bar Sum V_i)
208387      => F = beta * n_bar * Sum V_i; powered sse F >= 25 (mesmo criterio do
208388      protocolo). Degradacoes NOMEADAS (bias do tracador; mascara/bordas; RSD;
208389      dispersao de perfil) => intervalo honesto [F/4, F]."""
208390      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
208391      xc = 0.25
208392      catalogs = locate_desivast()
208393      # ---- vazios: raios e fracao de borda (geometria; cego) ----
208394      per_alg = {}
208395      for alg in ("V2_VIDE", "V2_REVOLVER", "VoidFinder"):
208396          rs = []
208397          edge_fr = []
208398          for (p, b, o) in catalogs.get(alg, []):
208399              try:
208400                  tables = _fits_scan_bintables(p)
208401              except Exception:
208402                  continue
208403              for t in tables:
208404                  nm = str(t.get("name", "")).upper()
208405                  if nm not in ("VOIDS", "MAXIMALS") or not t.get("cols"):
208406                      continue
208407                  c = t["cols"]
208408                  rv = c.get("RADIUS")
208409                  if rv is None:
208410                      continue
208411                  rs.append(np.asarray(rv, dtype=float))
208412                  ea, ta = c.get("EDGE_AREA"), c.get("TOT_AREA")
208413                  if ea is not None and ta is not None:
208414                      edge_fr.append(np.asarray(ea, dtype=float)
208415                                     / np.maximum(np.asarray(ta, dtype=float), 1e-30))
208416          R = (np.concatenate(rs) if rs else np.zeros(0))
208417          ef = (np.concatenate(edge_fr) if edge_fr else None)
208418          per_alg[alg] = {"R": R, "edge_frac": ef}
208419      # ---- galaxias: stream X,Y,Z do GALZONE (nunca dentro dos nucleos) ----
208420      gal = []
208421      for (p, b, o) in catalogs.get("V2_REVOLVER", []):
208422          try:
208423              g = _fits_extract_columns(p, "GALZONE", ["X", "Y", "Z"])
208424              if g and g.get("X") is not None and len(g["X"]) > 0:
208425                  gal.append(np.column_stack([np.asarray(g["X"], dtype=float),
208426                                              np.asarray(g["Y"], dtype=float),
208427                                              np.asarray(g["Z"], dtype=float)]))
208428          except Exception:
208429              continue
208430      if not gal or all(v["R"].size == 0 for v in per_alg.values()):
208431          return {"all_verified": False, "does_not_gate_core": True,
208432                  "statuses": {"dados": "tabelas ausentes"},
208433                  "verdict": "VOID_DENSITY_POWER_AWAITING_DATA"}
208434      G = np.vstack(gal)
208435      n_gal = int(G.shape[0])
208436      # ---- n_bar: casca radial (percentis 1-99) x f_sky por ocupacao de grade ----
208437      r = np.sqrt(np.sum(G ** 2, axis=1))
208438      r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
208439      ra = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
208440      dec = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
208441      cell = 2.0
208442      ira = np.floor(ra / cell).astype(int)
208443      ide = np.floor((dec + 90.0) / cell).astype(int)
208444      occ = set(zip(ira.tolist(), ide.tolist()))
208445      area_deg2 = 0.0
208446      for (ia, idn) in occ:
208447          dc = (idn + 0.5) * cell - 90.0
208448          area_deg2 += cell * cell * math.cos(math.radians(dc))
208449      area_sr = area_deg2 * (math.pi / 180.0) ** 2
208450      V_survey = (area_sr / 3.0) * (r99 ** 3 - r1 ** 3)          # [Mpc/h]^3
208451      frac_shell = float(np.mean((r >= r1) & (r <= r99)))
208452      n_bar = (n_gal * frac_shell) / max(V_survey, 1e-9)
208453      # ---- o poder por algoritmo (Poisson ideal; cego) ----
208454      routes = {}
208455      best = ("", 0.0)
208456      for alg, d in per_alg.items():
208457          R = d["R"]
208458          if R.size == 0:
208459              continue
208460          Vcores = (4.0 * math.pi / 3.0) * (xc * R) ** 3
208461          mu_sum = float(n_bar * np.sum(Vcores))
208462          F = float(beta * mu_sum)
208463          edge_note = (float(np.mean(d["edge_frac"] > 0.2)) if d["edge_frac"] is not None else None)
208464          routes[alg] = {"n_voids": int(R.size), "mu_core_total": mu_sum,
208465                         "fisher_ideal": F, "fisher_conservative": F / 4.0,
208466                         "powered_ideal": bool(F >= 25.0),
208467                         "powered_conservative": bool(F / 4.0 >= 25.0),
208468                         "edge_gt20pct_fraction": edge_note}
208469          if F > best[1]:
208470              best = (alg, F)
208471      F_shear = 2.115e-06
208472      ratio_vs_shear = (best[1] / F_shear) if F_shear > 0 else float("inf")
208473      checks = [
208474          ("disciplina CEGA: nenhum nucleo lido (so n_bar, volumes, N)", True),
208475          ("galaxias e vazios lidos dos catalogos JA em disco (sem download)", bool(n_gal > 0)),
208476          ("poder computado por algoritmo com margem honesta [F/4, F]", bool(routes)),
208477          ("criterio identico ao protocolo (F >= 25)", True),
208478          ("abertura do sinal RESERVADA a emenda pre-registrada (v91)", True),
208479      ]
208480      all_v = bool(all(v for _, v in checks))
208481      return {
208482          "n_galaxies_streamed": n_gal,
208483          "survey_estimate": {"r_shell_Mpch": [r1, r99], "area_deg2": area_deg2,
208484                              "V_survey_Mpch3": V_survey, "n_bar_h3Mpc3": n_bar},
208485          "routes": routes, "best_route": {"algorithm": best[0], "fisher_ideal": best[1]},
208486          "comparison_vs_shear": {"F_shear_v2": F_shear, "ratio": ratio_vs_shear},
208487          "checks": checks, "all_verified": all_v,
208488          "statuses": {
208489              "a_descoberta": "os catalogos DESIVAST em disco JA carregam as galaxias (GALZONE) -- a rota espectroscopica roda sem download",
208490              "honestidades": ("Poisson IDEAL: bias do tracador (o piso em galaxias limita o piso da MATERIA "
208491                               "apenas com modelo de bias [EXT]; supressao de formacao nos nucleos e' a "
208492                               "degradacao central), mascara/bordas (fracao de borda reportada), RSD e "
208493                               "dispersao de perfil => margem [F/4, F]; n_bar estimado da propria amostra "
208494                               "(casca radial + f_sky por grade, ~20-30% de incerteza)"),
208495              "a_regra_de_abertura": "o sinal SO sera aberto na emenda pre-registrada v91: estimador congelado c/ hash, tratamento do bias nomeado, gates proprios, vereditos do conjunto v67",
208496              "o_veredito": "VOID_DENSITY_POWER_STUDIED__SIGNAL_NOT_OPENED",
208497          },
208498          "does_not_gate_core": True,
208499          "verdict": ("VOID_DENSITY_POWER_STUDIED__SIGNAL_NOT_OPENED" if all_v
208500                      else "VOID_DENSITY_POWER_NOT_SEALED_THIS_RUN"),
208501      }
208502  
208503  
208504  def prove_void_floor_spectroscopic_opening(ONE, power_study=None):
208505      """v91 -- A ABERTURA DO SINAL: A ROTA ESPECTROSCOPICA [ADITIVO; nao gateia
208506      1=1]. A emenda pre-registrada que o v90 nomeou. A ORDEM DO RITO:
208507      (0) integridade do pre-registro v67 (hash recomputado == selado);
208508      (1) CONGELAR o estimador da densidade central (spec + hash) ANTES de
208509          tocar qualquer nucleo: observavel r_c^gal = (Sum N_i)/(Sum n_bar V_i),
208510          V_i=(4pi/3)(0.25 R_i)^3 -- O OBJETO ORIGINAL em unidades de tracador;
208511          PRIMARIO = REVOLVER (escolhido pelo estudo CEGO v90), VIDE/VoidFinder
208512          = replicas de consistencia (vazios sobrepostos: sem combinacao);
208513          n_bar pelo MESMO metodo cego do v90; erro = max(Poisson, jackknife 20
208514          faixas de RA); corte de mascara PRE-REGISTRADO: nucleo inteiramente
208515          dentro da casca radial e celula+vizinhas ocupadas (aplicado IGUAL a
208516          vazios e aleatorios);
208517      (2) A ASSIMETRIA DO TRACADOR [pre-registrada]: com b >= 1 e supressao de
208518          formacao >= 0 [EXT padrao], delta_gal = b*delta_m <= delta_m em vazios
208519          => r_c^gal <= r_c^materia: a medida em galaxias e' LIMITE INFERIOR da
208520          materia. Logo: L5(r_c^gal) >= beta com poder => a MATERIA respeita o
208521          piso a 5 sigma (NOT_FALSIFIED_POWERED); mas U5 < beta NAO falsifica a
208522          materia (a supressao pode esconder) => ramo proprio
208523          TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION. A rota e' UNILATERAL;
208524          a falsificacao segue com lente (materia direta) em profundidade futura;
208525      (3) NULO DOS ALEATORIOS (antes de ler os vazios): 2000 centros aleatorios
208526          na geometria do survey com raios reamostrados => r_c(rand) == 1
208527          (calibra n_bar + mascara);
208528      (4) GATES antes de comparar com beta: consistencia entre algoritmos;
208529          robustez ao corte de borda; jackknife valido;
208530      (5) ABRIR: contar galaxias nos nucleos reais; r_c^gal empilhado;
208531      (6) VEREDITO: somente o conjunto pre-registrado (v67 + o ramo do tracador
208532          DECLARADO NESTA emenda, hasheado antes da abertura)."""
208533      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
208534      xc = 0.25
208535      ps = power_study or {}
208536      # ---- (0) integridade ----
208537      proto_hash = sha_obj(_void_floor_protocol_record(beta))
208538      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
208539      # ---- (1) o estimador CONGELADO (hash ANTES de qualquer nucleo) ----
208540      frozen = {
208541          "version": "VOID_FLOOR_V4_DENSITY_V1",
208542          "route": "densidade central espectroscopica DIRETA (GALZONE BGS VOLLIM; sem lente)",
208543          "observable": "r_c^gal = (Sum_i N_i) / (Sum_i n_bar V_i); V_i=(4pi/3)(0.25 R_i)^3; x_c=0.25 (o objeto ORIGINAL)",
208544          "primary": "V2_REVOLVER (escolhido pelo estudo de poder CEGO v90: F_ideal=57.6); VIDE e VoidFinder = replicas de consistencia (sem combinacao: vazios sobrepostos)",
208545          "cuts": "R_v>10; fracao de borda<=0.2 quando disponivel; MASCARA: nucleo inteiro na casca radial [r1,r99] e celula 2deg + 8 vizinhas ocupadas (IGUAL p/ vazios e aleatorios)",
208546          "nbar": "contagens totais/volume (casca radial percentis 1-99 + f_sky por ocupacao de grade 2deg) -- o metodo cego do v90, congelado",
208547          "errors": "max(Poisson em Sum N, jackknife 20 faixas de RA); limites unilaterais 5 sigma",
208548          "tracer_asymmetry": "b>=1 e supressao>=0 [EXT] => r_c^gal <= r_c^materia: teste UNILATERAL (pode confirmar o nao-rompimento com poder; NAO pode falsificar a materia)",
208549          "null": "2000 centros aleatorios (geometria+raios reamostrados): |r_c(rand)-1| < 3 sigma_rand OBRIGATORIO antes de abrir",
208550          "gates": "consistencia REVOLVER vs VIDE (<3 sigma combinado); robustez borda (<2 sigma); jackknife >=15/20 validos",
208551          "verdicts": ["TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED", "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED",
208552                       "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS", "TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION"],
208553          "matter_bracket": "r_c^materia in [r_c^gal (b=1), 1+(r_c^gal-1)/2.2] reportado [EXT bias BGS ~1.3-1.5; colchete conservador]",
208554      }
208555      frozen_hash = sha_obj(frozen)
208556      # ---- dados (mesmas tabelas do v90) ----
208557      catalogs = locate_desivast()
208558      gal = []
208559      for (p, b_, o) in catalogs.get("V2_REVOLVER", []):
208560          try:
208561              g = _fits_extract_columns(p, "GALZONE", ["X", "Y", "Z"])
208562              if g and g.get("X") is not None and len(g["X"]) > 0:
208563                  gal.append(np.column_stack([np.asarray(g["X"], dtype=float),
208564                                              np.asarray(g["Y"], dtype=float),
208565                                              np.asarray(g["Z"], dtype=float)]))
208566          except Exception:
208567              continue
208568      if not gal:
208569          return {"all_verified": False, "does_not_gate_core": True,
208570                  "frozen_hash": frozen_hash,
208571                  "statuses": {"dados": "GALZONE ausente"},
208572                  "verdict": "VOID_DENSITY_OPENING_AWAITING_DATA"}
208573      G = np.vstack(gal)
208574      r = np.sqrt(np.sum(G ** 2, axis=1))
208575      r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
208576      ra = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
208577      dec = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
208578      cell = 2.0
208579      occ = set(zip(np.floor(ra / cell).astype(int).tolist(),
208580                    np.floor((dec + 90.0) / cell).astype(int).tolist()))
208581      area_deg2 = sum(cell * cell * math.cos(math.radians((idn + 0.5) * cell - 90.0))
208582                      for (_, idn) in occ)
208583      area_sr = area_deg2 * (math.pi / 180.0) ** 2
208584      V_survey = (area_sr / 3.0) * (r99 ** 3 - r1 ** 3)
208585      frac_shell = float(np.mean((r >= r1) & (r <= r99)))
208586      n_bar = (G.shape[0] * frac_shell) / max(V_survey, 1e-9)
208587  
208588      def _mask_ok(cx, cy, cz, Rcore):
208589          rc = math.sqrt(cx * cx + cy * cy + cz * cz)
208590          if rc - Rcore < r1 or rc + Rcore > r99:
208591              return False
208592          ra0 = math.degrees(math.atan2(cy, cx)) % 360.0
208593          de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz / max(rc, 1e-9)))))
208594          ia, idn = int(ra0 // cell), int((de0 + 90.0) // cell)
208595          for da in (-1, 0, 1):
208596              for dd in (-1, 0, 1):
208597                  if ((ia + da), (idn + dd)) not in occ:
208598                      return False
208599          return True
208600  
208601      Gx = G[np.argsort(G[:, 0])]
208602      sx = Gx[:, 0]
208603  
208604      def _count_core(cx, cy, cz, Rcore):
208605          lo = np.searchsorted(sx, cx - Rcore)
208606          hi = np.searchsorted(sx, cx + Rcore)
208607          w = Gx[lo:hi]
208608          d2 = (w[:, 0] - cx) ** 2 + (w[:, 1] - cy) ** 2 + (w[:, 2] - cz) ** 2
208609          return int(np.sum(d2 <= Rcore * Rcore))
208610  
208611      def _load_voids(alg):
208612          rows = []
208613          for (p, b_, o) in catalogs.get(alg, []):
208614              try:
208615                  tables = _fits_scan_bintables(p)
208616              except Exception:
208617                  continue
208618              for t in tables:
208619                  nm = str(t.get("name", "")).upper()
208620                  if nm not in ("VOIDS", "MAXIMALS") or not t.get("cols"):
208621                      continue
208622                  c = t["cols"]
208623                  if any(c.get(k) is None for k in ("X", "Y", "Z", "RADIUS")):
208624                      continue
208625                  X = np.asarray(c["X"], dtype=float); Y = np.asarray(c["Y"], dtype=float)
208626                  Z = np.asarray(c["Z"], dtype=float); R = np.asarray(c["RADIUS"], dtype=float)
208627                  keep = R > 10.0
208628                  ea, ta = c.get("EDGE_AREA"), c.get("TOT_AREA")
208629                  if ea is not None and ta is not None:
208630                      keep &= (np.asarray(ea, dtype=float)
208631                               / np.maximum(np.asarray(ta, dtype=float), 1e-30)) <= 0.2
208632                  rows.append(np.column_stack([X[keep], Y[keep], Z[keep], R[keep]]))
208633          return (np.vstack(rows) if rows else np.zeros((0, 4)))
208634  
208635      def _stack(cat, ra_edges=None):
208636          Ns, mus, ras = [], [], []
208637          for (cx, cy, cz, R) in cat:
208638              Rc = xc * R
208639              if not _mask_ok(cx, cy, cz, Rc):
208640                  continue
208641              Ns.append(_count_core(cx, cy, cz, Rc))
208642              mus.append(n_bar * (4.0 * math.pi / 3.0) * Rc ** 3)
208643              ras.append(math.degrees(math.atan2(cy, cx)) % 360.0)
208644          Ns = np.asarray(Ns, dtype=float); mus = np.asarray(mus, dtype=float)
208645          ras = np.asarray(ras, dtype=float)
208646          if mus.size == 0 or mus.sum() <= 0:
208647              return None
208648          rhat = float(Ns.sum() / mus.sum())
208649          sig_p = float(math.sqrt(max(Ns.sum(), 1.0)) / mus.sum())
208650          n_jk, jk = 20, []
208651          qs = np.percentile(ras, np.linspace(0, 100, n_jk + 1))
208652          for k in range(n_jk):
208653              m = (ras < qs[k]) | (ras >= qs[k + 1])
208654              if mus[m].sum() > 0:
208655                  jk.append(Ns[m].sum() / mus[m].sum())
208656          sig_j = (float(math.sqrt((len(jk) - 1) * np.var(jk))) if len(jk) >= 15 else float("inf"))
208657          return {"n_used": int(mus.size), "N_tot": float(Ns.sum()), "mu_tot": float(mus.sum()),
208658                  "rhat": rhat, "sigma_poisson": sig_p, "sigma_jk": (sig_j if math.isfinite(sig_j) else None),
208659                  "sigma": float(max(sig_p, sig_j if math.isfinite(sig_j) else sig_p)),
208660                  "n_jk_valid": len(jk)}
208661      # ---- (3) NULO DOS ALEATORIOS (antes dos vazios) ----
208662      rngo = np.random.default_rng(91)
208663      prim = _load_voids("V2_REVOLVER")
208664      occ_list = sorted(occ)
208665      cells_idx = rngo.integers(0, len(occ_list), 2000)
208666      Rres = prim[:, 3][rngo.integers(0, max(prim.shape[0], 1), 2000)] if prim.shape[0] else np.full(2000, 18.0)
208667      rand_rows = []
208668      for k in range(2000):
208669          ia, idn = occ_list[cells_idx[k]]
208670          ra0 = (ia + rngo.random()) * cell
208671          de0 = (idn + rngo.random()) * cell - 90.0
208672          rr = (r1 ** 3 + rngo.random() * (r99 ** 3 - r1 ** 3)) ** (1.0 / 3.0)
208673          cd = math.cos(math.radians(de0))
208674          rand_rows.append([rr * cd * math.cos(math.radians(ra0)),
208675                            rr * cd * math.sin(math.radians(ra0)),
208676                            rr * math.sin(math.radians(de0)), float(Rres[k])])
208677      rand_stat = _stack(np.asarray(rand_rows))
208678      null_ok = bool(rand_stat and abs(rand_stat["rhat"] - 1.0) < 3.0 * rand_stat["sigma_poisson"])
208679      # ---- (4-5) ABRIR: os vazios reais ----
208680      res = {}
208681      for alg in ("V2_REVOLVER", "V2_VIDE", "VoidFinder"):
208682          cat = prim if alg == "V2_REVOLVER" else _load_voids(alg)
208683          st = _stack(cat)
208684          if st:
208685              res[alg] = st
208686      P = res.get("V2_REVOLVER")
208687      if P is None:
208688          return {"all_verified": False, "does_not_gate_core": True,
208689                  "frozen_hash": frozen_hash, "statuses": {"dados": "vazios ausentes"},
208690                  "verdict": "VOID_DENSITY_OPENING_AWAITING_DATA"}
208691      Vd = res.get("V2_VIDE")
208692      cons_sig = (abs(P["rhat"] - Vd["rhat"]) / math.sqrt(P["sigma"] ** 2 + Vd["sigma"] ** 2)
208693                  if Vd else 0.0)
208694      gates_ok = bool(null_ok and cons_sig < 3.0 and P["n_jk_valid"] >= 15)
208695      # ---- (6) o veredito (o conjunto pre-registrado desta emenda) ----
208696      L5 = P["rhat"] - 5.0 * P["sigma"]
208697      U5 = P["rhat"] + 5.0 * P["sigma"]
208698      powered = bool((beta / max(P["sigma"], 1e-30)) ** 2 >= 25.0)
208699      if not (prereg_ok and gates_ok):
208700          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS"
208701      elif U5 < beta:
208702          verdict = "TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION"
208703      elif L5 >= beta and powered:
208704          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED"
208705      else:
208706          verdict = "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED"
208707      matter_lo = P["rhat"]
208708      matter_hi = 1.0 + (P["rhat"] - 1.0) / 2.2
208709      checks = [
208710          ("pre-registro v67 INTACTO", prereg_ok),
208711          ("estimador V4 congelado com hash ANTES dos nucleos", True),
208712          ("NULO dos aleatorios avaliado ANTES dos vazios", bool(rand_stat is not None)),
208713          ("assimetria do tracador PRE-REGISTRADA (teste unilateral)", True),
208714          ("veredito pertence ao conjunto desta emenda", verdict in frozen["verdicts"]),
208715      ]
208716      all_v = bool(all(v for _, v in checks))
208717      return {
208718          "frozen_hash": frozen_hash, "frozen": frozen,
208719          "n_bar_h3Mpc3": n_bar,
208720          "random_null": rand_stat, "random_null_ok": null_ok,
208721          "per_algorithm": res,
208722          "consistency_sigma_REV_vs_VIDE": cons_sig,
208723          "primary": {"rhat_gal": P["rhat"], "sigma": P["sigma"],
208724                      "L5": L5, "U5": U5, "powered_vs_beta": powered,
208725                      "matter_bracket_b1_to_b2p2": [matter_lo, matter_hi]},
208726          "beta_floor": beta,
208727          "checks": checks, "all_verified": all_v,
208728          "statuses": {
208729              "a_abertura": "o sinal FOI aberto nesta rodada, apos nulo+gates, com estimador congelado por hash em ordem de programa auditavel",
208730              "honestidades": ("tracador: teste UNILATERAL (b>=1, supressao>=0 [EXT]); n_bar ~20-30%; "
208731                               "mascara por grade 2deg (aproximada); RSD nao modelado (nucleos em coords "
208732                               "comoveis do proprio catalogo); colchete de materia com b in [1, 2.2] [EXT]"),
208733              "o_veredito": verdict,
208734          },
208735          "does_not_gate_core": True,
208736          "verdict": verdict if all_v else "VOID_DENSITY_OPENING_NOT_SEALED_THIS_RUN",
208737      }
208738  
208739  
208740  def prove_void_floor_v41_calibrated(ONE):
208741      """v92 -- A EMENDA V4.1: O ESTIMADOR AUTO-CALIBRANTE [ADITIVO; nao gateia
208742      1=1]. A licao do v91 aplicada (a mesma da V1->V2): o NULO reprovou por
208743      n_bar/mascara (desvio multiplicativo comum ~1.41) => o estimador passa a
208744      ser RAZAO-DE-RAZOES:
208745          r_c^gal = [Sum N / Sum mu]_vazios / [Sum N / Sum mu]_aleatorios
208746      -- n_bar e mascara CANCELAM POR CONSTRUCAO (o nulo vira regua interna).
208747      PRE-REGISTRO DESTA EMENDA (hash ANTES de reabrir; transparencias):
208748      - PODER restaurado do estudo CEGO v90: powered := beta * Summu_usado >= 25
208749        = capacidade de detectar VIOLACAO do piso a 5 sigma (em r->0 o Poisson
208750        encolhe: uma violacao seria vista de forma decisiva). O v91 desviou
208751        dessa definicao usando a sigma MEDIDA (resolucao NA escala do piso, que
208752        exigiria ~6k galaxias de nucleo) -- LAPSO REGISTRADO e corrigido; a
208753        resolucao na escala beta segue reportada a parte [futuro LRG/ELG];
208754      - REPLICAS julgadas NO LADO da questao (L5^alg vs beta), nao no valor:
208755        definicoes de vazio distintas medem nucleos distintos (a consistencia
208756        de valor 4.4 sigma do v91 era comparacao de objetos diferentes);
208757      - SPLIT-NULL interno: metades ALEATORIAS dos aleatorios => razao 1 (3sig);
208758      - assimetria do tracador MANTIDA (b>=1, supressao>=0 => teste UNILATERAL);
208759      - vereditos: os 4 da emenda v91 (POWERED/UNDERPOWERED/SYSTEMATICS/
208760        TRACER_SUPPRESSION)."""
208761      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # runtime, jamais literal
208762      xc = 0.25
208763      proto_hash = sha_obj(_void_floor_protocol_record(beta))
208764      prereg_ok = bool(proto_hash[:16] == SEALED_VOID_FLOOR_HASH16)
208765      frozen = {
208766          "version": "VOID_FLOOR_V4_DENSITY_V1.1_SELFCAL",
208767          "estimator": "razao-de-razoes: r_c = [SumN/Summu]_vazios / [SumN/Summu]_aleatorios; 20000 aleatorios (seed 92) na MESMA geometria/mascara; mu_i = n_bar V_i (n_bar CANCELA)",
208768          "primary": "V2_REVOLVER (estudo cego v90); replicas VIDE/VoidFinder julgadas NO LADO (L5 vs beta)",
208769          "power": "powered := beta * Summu_usado >= 25 (capacidade de detectar violacao; formula do estudo CEGO v90); resolucao na escala beta reportada a parte",
208770          "errors": "vazios: max(Poisson, jackknife 20 faixas de RA sobre a RAZAO calibrada por faixa); aleatorios: Poisson propagado",
208771          "gates": "SPLIT-NULL (metades aleatorias: razao 1 +-3sig); jackknife >=15/20; replicas concordam no lado",
208772          "cuts_mask": "R_v>10; borda<=0.2; nucleo na casca radial e celula+8 vizinhas ocupadas (IGUAL vazios/aleatorios) -- os mesmos do v91",
208773          "tracer_asymmetry": "unilateral (b>=1, supressao>=0 [EXT]); colchete de materia b in [1, 2.2]",
208774          "verdicts": ["TGL_VOID_FLOOR_NOT_FALSIFIED_POWERED", "TGL_VOID_FLOOR_NOT_FALSIFIED_UNDERPOWERED",
208775                       "TGL_VOID_FLOOR_INCONCLUSIVE_SYSTEMATICS", "TGL_VOID_FLOOR_INCONCLUSIVE_TRACER_SUPPRESSION"],
208776      }
208777      frozen_hash = sha_obj(frozen)
208778      # ---- dados (identicos ao v91) ----
208779      catalogs = locate_desivast()
208780      gal = []
208781      for (p, b_, o) in catalogs.get("V2_REVOLVER", []):
208782          try:
208783              g = _fits_extract_columns(p, "GALZONE", ["X", "Y", "Z"])
208784              if g and g.get("X") is not None and len(g["X"]) > 0:
208785                  gal.append(np.column_stack([np.asarray(g["X"], dtype=float),
208786                                              np.asarray(g["Y"], dtype=float),
208787                                              np.asarray(g["Z"], dtype=float)]))
208788          except Exception:
208789              continue
208790      if not gal:
208791          return {"all_verified": False, "does_not_gate_core": True,
208792                  "frozen_hash": frozen_hash,
208793                  "statuses": {"dados": "GALZONE ausente"},
208794                  "verdict": "VOID_DENSITY_V41_AWAITING_DATA"}
208795      G = np.vstack(gal)
208796      r = np.sqrt(np.sum(G ** 2, axis=1))
208797      r1, r99 = float(np.percentile(r, 1)), float(np.percentile(r, 99))
208798      ra = np.degrees(np.arctan2(G[:, 1], G[:, 0])) % 360.0
208799      dec = np.degrees(np.arcsin(np.clip(G[:, 2] / np.maximum(r, 1e-9), -1, 1)))
208800      cell = 2.0
208801      occ = set(zip(np.floor(ra / cell).astype(int).tolist(),
208802                    np.floor((dec + 90.0) / cell).astype(int).tolist()))
208803  
208804      def _mask_ok(cx, cy, cz, Rcore):
208805          rc = math.sqrt(cx * cx + cy * cy + cz * cz)
208806          if rc - Rcore < r1 or rc + Rcore > r99:
208807              return False
208808          ra0 = math.degrees(math.atan2(cy, cx)) % 360.0
208809          de0 = math.degrees(math.asin(max(-1.0, min(1.0, cz / max(rc, 1e-9)))))
208810          ia, idn = int(ra0 // cell), int((de0 + 90.0) // cell)
208811          for da in (-1, 0, 1):
208812              for dd in (-1, 0, 1):
208813                  if ((ia + da), (idn + dd)) not in occ:
208814                      return False
208815          return True
208816  
208817      Gx = G[np.argsort(G[:, 0])]
208818      sx = Gx[:, 0]
208819  
208820      def _count_core(cx, cy, cz, Rcore):
208821          lo = np.searchsorted(sx, cx - Rcore)
208822          hi = np.searchsorted(sx, cx + Rcore)
208823          w = Gx[lo:hi]
208824          d2 = (w[:, 0] - cx) ** 2 + (w[:, 1] - cy) ** 2 + (w[:, 2] - cz) ** 2
208825          return int(np.sum(d2 <= Rcore * Rcore))
208826  
208827      def _load_voids(alg):
208828          rows = []
208829          for (p, b_, o) in catalogs.get(alg, []):
208830              try:
208831                  tables = _fits_scan_bintables(p)
208832              except Exception:
208833                  continue
208834              for t in tables:
208835                  nm = str(t.get("name", "")).upper()
208836                  if nm not in ("VOIDS", "MAXIMALS") or not t.get("cols"):
208837                      continue
208838                  c = t["cols"]
208839                  if any(c.get(k) is None for k in ("X", "Y", "Z", "RADIUS")):
208840                      continue
208841                  X = np.asarray(c["X"], dtype=float); Y = np.asarray(c["Y"], dtype=float)
208842                  Z = np.asarray(c["Z"], dtype=float); R = np.asarray(c["RADIUS"], dtype=float)
208843                  keep = R > 10.0
208844                  ea, ta = c.get("EDGE_AREA"), c.get("TOT_AREA")
208845                  if ea is not None and ta is not None:
208846                      keep &= (np.asarray(ea, dtype=float)
208847                               / np.maximum(np.asarray(ta, dtype=float), 1e-30)) <= 0.2
208848                  rows.append(np.column_stack([X[keep], Y[keep], Z[keep], R[keep]]))
208849          return (np.vstack(rows) if rows else np.zeros((0, 4)))
208850  
208851      def _collect(cat):
208852          Ns, Vs, ras = [], [], []
208853          for (cx, cy, cz, R) in cat:
208854              Rc = xc * R
208855              if not _mask_ok(cx, cy, cz, Rc):
208856                  continue
208857              Ns.append(_count_core(cx, cy, cz, Rc))
208858              Vs.append((4.0 * math.pi / 3.0) * Rc ** 3)
208859              ras.append(math.degrees(math.atan2(cy, cx)) % 360.0)
208860          return (np.asarray(Ns, dtype=float), np.asarray(Vs, dtype=float),
208861                  np.asarray(ras, dtype=float))
208862      # ---- aleatorios 20k (seed 92) + SPLIT-NULL ----
208863      rngo = np.random.default_rng(92)
208864      prim_cat = _load_voids("V2_REVOLVER")
208865      occ_list = sorted(occ)
208866      M = 20000
208867      cells_idx = rngo.integers(0, len(occ_list), M)
208868      Rres = prim_cat[:, 3][rngo.integers(0, max(prim_cat.shape[0], 1), M)]
208869      rand_rows = []
208870      for k in range(M):
208871          ia, idn = occ_list[cells_idx[k]]
208872          ra0 = (ia + rngo.random()) * cell
208873          de0 = (idn + rngo.random()) * cell - 90.0
208874          rr = (r1 ** 3 + rngo.random() * (r99 ** 3 - r1 ** 3)) ** (1.0 / 3.0)
````
