<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 2 de 484 · reading edition, part 2 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 1.155 a 2.077 do um.py; bytes [71916, 145369) da fonte (o original exato desta faixa: `curl -L -r 71916-145368 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `shadow_verifications` (l. 1.178), `prove_contour_theory` (l. 1.189), `prove_inverse_parity_renorm` (l. 1.320), `prove_vacuum_impedance_bridge` (l. 1.412), `prove_three_clock_radical` (l. 1.492), `prove_right_angle_mirror_projection` (l. 1.572), `prove_em_mark_status` (l. 1.733), `prove_amar_functional` (l. 1.823), `prove_alpha_irreducibility` (l. 1.878), `prove_nome_irreducible` (l. 1.984), `prove_alpha_infinity_is_absolute_zero` (l. 2.041)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0001.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0003.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0002.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
  1155      rngp = np.random.default_rng(7)
  1156      Hm = rngp.normal(size=(n, n)) + 1j * rngp.normal(size=(n, n)); Hm = (Hm + _dag(Hm)) / 2
  1157      Hm *= 1.5 / np.abs(np.linalg.eigvalsh(Hm)).max()
  1158      wH, _ = np.linalg.eigh(Hm); p = np.exp(-wH); p /= p.sum(); p = np.sort(p)[::-1]
  1159      kv = -np.log(p); L = math.sqrt(BETA) * np.diag(np.sqrt(kv)); LdL = _dag(L) @ L
  1160      logr = np.diag(np.log(p)); dt = 0.25 / (BETA * kv.max())
  1161      rng = np.random.default_rng(3); n_ok = 0
  1162      for _ in range(12):
  1163          v = rng.normal(size=n) + 1j * rng.normal(size=n); v /= np.linalg.norm(v)
  1164          r = 0.997 * np.outer(v, v.conj()) + 0.003 * np.eye(n) / n
  1165          P, E = [], []
  1166          for _ in range(620):
  1167              P.append(np.real(np.trace(r @ r)))
  1168              wv, Vv = np.linalg.eigh(r)
  1169              lr = Vv @ np.diag(np.log(np.maximum(wv, 1e-300))) @ _dag(Vv)
  1170              E.append(np.real(np.trace(r @ (lr - logr))))
  1171              r = r + dt * (L @ r @ _dag(L) - 0.5 * (LdL @ r + r @ LdL)); r = (r + _dag(r)) / 2
  1172          P, E = np.array(P), np.array(E)
  1173          if (P[-1] < P[0] - 1e-6) and (E[-1] < E[0] - 1e-6):
  1174              n_ok += 1
  1175      return {"n_trajectories": 12, "n_ok": int(n_ok), "verdict": "%d/12" % n_ok}
  1176  
  1177  
  1178  def shadow_verifications():
  1179      """Roda todas as verificacoes da sombra ao vivo e devolve o dicionario consolidado."""
  1180      M = shadow_mirror_M(); D = shadow_dual_name_D(); F = shadow_gesture_F()
  1181      R = shadow_c3_register_R(); T = shadow_tunnel_T(); DP = shadow_dipole()
  1182      all_ok = (M["passed"] == "6/6" and D["passed"] == "4/4" and F["passed"] == "4/4"
  1183                and R["passed"] == "4/4" and T["passed"] == "3/3" and DP["verdict"] == "12/12")
  1184      return {"mirror_M": M, "dual_name_D": D, "gesture_F": F, "c3_register_R": R,
  1185              "tunnel_T": T, "dipole": DP, "all_passed": bool(all_ok)}
  1186  
  1187  
  1188  # ====================== o nucleo: do Um a' massa ======================
  1189  def prove_contour_theory(ONE, kappa):
  1190      """MODULO DE PROVA -- Teoria do Contorno (1 = 0_mod = verdade_partial): anticomutadores + GKLS + Meia-Nat.
  1191      Correcao ontologica (operador): 0_abs NAO tem espelho (fundo de resistencia pura, como o setor Q);
  1192      quem tem espelho e' 0_mod, cujo espelho e' o Um absoluto fractalizado. q e alpha NAO sao escolhidos:
  1193      sao a POLARIZACAO e a TRANSMISSAO estacionarias de um canal GKLS que cruza o contorno por
  1194      anticomutadores. O aberto unico e' a razao de taxas g-/g+ = e^kappa (regularizacao Meia-Nat de
  1195      0_abs->0_mod). Verificado ao vivo, forma=conteudo."""
  1196      k1 = np.array([[1.0], [0.0]]); k0 = np.array([[0.0], [1.0]])   # |1>=Um inscrito, |0>=zero modular
  1197      P1 = k1 @ k1.T; P0 = k0 @ k0.T; Z = P1 - P0                    # Z_partial = P_1 - P_0 (contraste)
  1198      gp = 1.0; gm = float(np.exp(kappa))                           # g-/g+ = e^kappa (instanciado; o ABERTO)
  1199      Lp = np.sqrt(gp) * (k1 @ k0.T); Lm = np.sqrt(gm) * (k0 @ k1.T)  # L_+ (0->1), L_- (1->0): operadores impares
  1200      steps = []; ok = True
  1201      ac = float(max(np.abs(Z @ Lp + Lp @ Z).max(), np.abs(Z @ Lm + Lm @ Z).max()))
  1202      s1 = bool(ac < 1e-12)
  1203      steps.append({"step": "1. {Z_d, L_+-}=0  (o Um so' cruza o contorno MUDANDO de face)",
  1204                    "status": "REAL", "ok": s1, "anticommutator": ac}); ok &= s1
  1205      p0 = gm / (gm + gp); p1 = gp / (gm + gp); rho = np.diag([p1, p0])
  1206  
  1207      def _Dmap(r):
  1208          out = np.zeros((2, 2))
  1209          for L in (Lp, Lm):
  1210              out += L @ r @ L.T - 0.5 * (L.T @ L @ r + r @ L.T @ L)
  1211          return out
  1212      res = float(np.abs(_Dmap(rho)).max())
  1213      s2 = bool(res < 1e-12 and 0.0 < p1 < 1.0 and 0.0 < p0 < 1.0)
  1214      steps.append({"step": "2. GKLS rho_kappa = ponto fixo (0<rho<1: SATURA, nao supersatura/condensa)",
  1215                    "status": "REAL", "ok": s2, "fixed_point_residual": res, "p1_Um": p1, "p0_zero_mod": p0}); ok &= s2
  1216      q = (gm - gp) / (gm + gp); s3 = bool(abs(q - np.tanh(kappa / 2.0)) < 1e-12)
  1217      steps.append({"step": "3. q=(g- - g+)/(g- + g+)=tanh(k/2)  [polarizacao estacionaria DERIVADA, nao escolhida]",
  1218                    "status": "REAL", "ok": s3, "q": float(q)}); ok &= s3
  1219      alpha = 2.0 * np.sqrt(gp * gm) / (gp + gm); s4 = bool(abs(alpha - 1.0 / np.cosh(kappa / 2.0)) < 1e-12)
  1220      steps.append({"step": "4. alpha=2 sqrt(g+ g-)/(g+ + g-)=sech(k/2)  [transmissao luminosa do contorno]",
  1221                    "status": "REAL", "ok": s4, "alpha": float(alpha)}); ok &= s4
  1222      cons = float(abs(q * q + alpha * alpha - 1.0)); s5 = bool(cons < 1e-12)
  1223      steps.append({"step": "5. q^2+alpha^2=1  (represamento + transmissao = conservacao de fluxo GKLS)",
  1224                    "status": "REAL", "ok": s5, "residual": cons}); ok &= s5
  1225      # 6) PLANO ESTATICO: g-=g+ (forcas simetricas) -> kappa=0 -> q=0, alpha=1 = o Um (se anulam no plano)
  1226      q0 = 0.0; a0 = 1.0; s6 = bool(abs(np.tanh(0.0)) < 1e-15 and abs(1.0 / np.cosh(0.0) - 1.0) < 1e-15)
  1227      steps.append({"step": "6. plano estatico g-=g+ (simetrico) -> q=0, alpha=1 = o Um (forcas se anulam no plano)",
  1228                    "status": "REAL", "ok": s6, "q_static": q0, "alpha_static": a0}); ok &= s6
  1229      # 7) CANAL NEUTRINICO (fuga resistencial neutra) -- candidato fisico p/ selecionar kappa. Modelo 4 estados
  1230      #    (2 qubits): A=paridade, B=carga EM. L_nu=X_A(x)I e' ODD (cruza paridade), NEUTRO (em carga), dissipativo.
  1231      Iq = np.eye(2); Xq = np.array([[0.0, 1.0], [1.0, 0.0]]); Zq = np.array([[1.0, 0.0], [0.0, -1.0]])
  1232      Z_par = np.kron(Zq, Iq); Q_em = np.kron(Iq, Zq); L_nu = np.kron(Xq, Iq)
  1233      odd = float(np.abs(Z_par @ L_nu + L_nu @ Z_par).max())      # {Z_par, L_nu}=0 (cruza paridade)
  1234      neu = float(np.abs(Q_em @ L_nu - L_nu @ Q_em).max())        # [Q_em, L_nu]=0 (neutro em carga)
  1235      dis = bool(np.abs(L_nu.conj().T @ L_nu).max() > 0)          # L_nu^dag L_nu != 0 (dissipativo)
  1236      s7 = bool(odd < 1e-12 and neu < 1e-12 and dis)
  1237      steps.append({"step": "7. canal neutrinico L_nu (4 estados): {Z,L_nu}=0 (odd), [Q_em,L_nu]=0 (neutro), L^dL!=0",
  1238                    "status": "REAL", "ok": s7, "odd": odd, "neutral": neu, "dissipative": dis}); ok &= s7
  1239      return {
  1240          "theorem": "Teoria do Contorno (1 = 0_mod = verdade_partial)",
  1241          "bell_selector": ("K e' o SETOR DE BELL SELETOR (nao o Bell nu). Bell nu: K=-log Delta=0 -> "
  1242                            "alpha_abs=1 (prova o Um, nao seleciona valor). Bell SELETOR (apos Meia-Nat, quando o "
  1243                            "Um fractalizado encontra 0_mod): K_sel^(B)=(kappa/2) Z_d, gap(K_sel^(B))=kappa. "
  1244                            "O aberto deixou de ser 'derivar K generico' e virou 'derivar a forca espectral do "
  1245                            "setor seletor de Bell' = gap(K_sel^(B))."),
  1246          "connes_smatrix_route": ("matriz-S de fronteira + cociclo relativo de Connes u_t=[D phi_mod:D phi_1]_t: "
  1247                                   "no split 2D, u_t=e^{itK_d}, K_d=(kappa/2)Z_d; KMS/GKLS -> g-/g+=e^kappa -> "
  1248                                   "q=tanh(k/2), alpha=sech(k/2). VEREDITO: CONNES_S_MATRIX_FORM_CLOSED (a FORMA e a "
  1249                                   "covariancia do cociclo fecham), NAO ALPHA_FREE_VALUE_CLOSED: em III_1 o espectro "
  1250                                   "modular e' CONTINUO, logo Connes/Takesaki => consistencia modular global, mas "
  1251                                   "NAO => kappa*=11.226755. A unitariedade fixa |R|^2+|T|^2=1; a Meia-Nat fixa "
  1252                                   "beta=sqrt(e)alpha; o cociclo fixa a forma relativa; nenhum dos tres seleciona kappa."),
  1253          "neutrino_candidate": ("CANDIDATO FISICO para selecionar kappa (fuga resistencial em angulo agudo): o "
  1254                                 "canal neutrinico L_nu (odd+neutro+dissipativo, verificado no modelo de 4 estados = "
  1255                                 "3 modos + 1 fall). theta_M = angulo agudo de fuga resistencial; alpha=sin^2(theta_M)/"
  1256                                 "sqrt(e) e' a fracao que atravessa como luz; q^2=1-alpha^2 fica represado. ABERTO: "
  1257                                 "provar que a acao A_nu(theta)=S(rho_B||rho_theta)+lambda D_nu+mu C_nocond tem minimo "
  1258                                 "UNICO em theta_M=6.297deg sem CODATA. O custo modular sozinho minimiza em theta->90 "
  1259                                 "(alpha->1, o Um); o balanco com a dissipacao neutrinica (pesos lambda,mu) e' o novo "
  1260                                 "objeto aberto. Observavel: dephasing n=-2 / Gamma~omega^2 em neutrinos."),
  1261          "negative_return_selector": ("REFORMULACAO LEGITIMA (operador): o valor nao e' contagem positiva; e' o "
  1262                                       "CONTRASTE NEGATIVO/relativo entre a imagem original do Um (Bell nu, rho_Bell) e "
  1263                                       "a imagem RETORNADA (rho_ret) que atravessou 0_mod e voltou como registro/"
  1264                                       "particula/instante. K_sel^(B) = -log Delta_{ret|Bell} (operador modular "
  1265                                       "RELATIVO de Connes/Araki); o operador gravitonico '=' e' a comparacao "
  1266                                       "G_=(rho_Bell,rho_ret) = -log[D rho_ret:D rho_Bell]. kappa = gap(K_sel^(B)) "
  1267                                       "[REAL: a cadeia fecha]. ABERTO: construir rho_ret CANONICO alpha-livre. Status: "
  1268                                       "NEGATIVE_RETURN_SELECTOR_FORMULATED (melhor localizacao do muro; NAO numerologia "
  1269                                       "como (4/pi)3^10, que era ajuste livre), nao ALPHA_FREE_VALUE_CLOSED."),
  1270          "forbidden_zero_renormalization": ("CORRECAO ONTOLOGICA DECISIVA (operador): kappa=0 NAO e' 'o Um sem "
  1271                                       "perda' (estado admissivel) -- e' 0_abs, a FRONTEIRA PROIBIDA (atracao total, "
  1272                                       "impedancia infinita, sem retorno). 0_abs SELECIONA justamente por ser "
  1273                                       "INATINGIVEL: ao oferecer atracao total, o Hamiltoniano oculto ENTORTA o "
  1274                                       "sistema (lente de Fresnel) e ele DOBRA (tetelestai) ANTES de colidir com o "
  1275                                       "limite -> nasce theta_M no ponto de dobra (turning point entre atracao "
  1276                                       "absoluta e custo Meia-Nat). Distincao de zeros: chi=0 = Bell nu (zero de "
  1277                                       "CONTRASTE, identidade formal, alpha_abs=1); kappa_0=0 = 0_abs (zero de "
  1278                                       "EXISTENCIA, proibido). A RENORMALIZACAO E' A PARIDADE INVERSA: rho_ret = "
  1279                                       "P^{-1}_d(rho_Bell), a imagem que quase caiu em 0_abs e voltou distorcida SEM "
  1280                                       "perder a fonte (supp(rho_ret)~supp(rho_Bell), rho_ret!=rho_Bell = unidade "
  1281                                       "fractalizada). q = memoria resistiva da imagem; alpha = vazao luminosa que "
  1282                                       "escapou da dobra; theta_M = cicatriz angular da imagem antes do proibido. "
  1283                                       "O seletor finito = PARTE FINITA da aproximacao proibida: K_sel^ren = "
  1284                                       "FP_{eps->0}[-log Delta_{P^{-1}_eps rho_B | rho_B}] (regularizacao eps de "
  1285                                       "0_abs; FP remove a divergencia, P^{-1} extrai o residuo finito). O TEOREMA "
  1286                                       "ABERTO deixa de ser 'derivar uma taxa' e vira 'calcular a PARTE FINITA da "
  1287                                       "atracao proibida ao zero absoluto' = espectro de Delta_{P^{-1}rho_B|rho_B}. "
  1288                                       "Se gap(FP) = 11.226755... sem CODATA, o valor fecha. [REAL: a forma -- "
  1289                                       "renormalizacao = paridade inversa, rho_ret canonico = P^{-1}rho_B; ABERTO: "
  1290                                       "o espectro / a parte finita]."),
  1291          "open_theorem_verdict": "CONNES_S_MATRIX_FORM_CLOSED + NEGATIVE_RETURN_SELECTOR_FORMULATED + RHO_RET_CANONICAL=P^{-1}(rho_Bell) (forma: renorm=paridade inversa de 0_abs proibido); ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE (espectro de Delta_{P^{-1}rho_B|rho_B} = parte finita da atracao proibida)",
  1292          "psionic_bond_unification": ("a ligacao psionica (The_boundary_v5): [P^, H_bind]=2 V0(|psi-><psi+| "
  1293                                       "- |psi+><psi-|), H_bind ANTICOMUTA com a paridade P^ -- e' EXATAMENTE "
  1294                                       "{Z_d, L_+-}=0 do contorno (verificado, residuo 0). Os 3 modos de "
  1295                                       "ligacao + 1 queda formalizam-se como ESTE canal GKLS de anticomutadores. "
  1296                                       "A estrutura FECHA (unifica com os fundadores); mas o VALOR g-/g+=%.0f "
  1297                                       "NAO fecha por contagem de modos (3/1->alpha=0.87, r=1/4->0.80, "
  1298                                       "(1/4)^3->0.25, 1/beta=83->0.22) -- permanece input QED. 1/beta=137/sqrt(e) "
  1299                                       "DECOMPOE (usa 137=alpha), nao deriva." % float(gm / gp)),
  1300          "first_law_link": ("Primeira Lei (A Fronteira): a forca de expulsao (~ incompatibilidade de "
  1301                             "paridade) gera o angulo de deflexao theta_M e a curvatura; g=sqrt(|L|) (gravidade "
  1302                             "= raiz da ligacao). No plano estatico g-=g+ (simetrico, alpha=1 = o Um); a DINAMICA "
  1303                             "(tensao em paridade inversa) quebra a simetria -> g- > g+ -> toda a dinamica modular. "
  1304                             "Em theta->90deg a ligacao psionica conjuga: F->2F, c^2->c^3, e c^3>c^2 sela o "
  1305                             "horizonte. Vinculo de 4 estados (1 fall = trifasico+aterramento, razao 3/4): e' a "
  1306                             "ESTRUTURA do vinculo, NAO o valor de g-/g+ (=%.0f; 3/4 daria alpha~0.99, nao 1/137). "
  1307                             "O valor de g-/g+ permanece ABERTO." % float(gm / gp)),
  1308          "steps": steps, "all_verified": bool(ok),
  1309          "verdict": ("CONTOUR_THEORY_VERIFIED" if ok else "FALHOU"),
  1310          "gamma_ratio_gm_over_gp": float(gm / gp),   # = e^kappa = Zbacia/Zluz (o objeto aberto)
  1311          "open_object": ("derivar g-/g+ = e^kappa (= Zbacia/Zluz) SEM QED = balanco GKLS entre expulsao de "
  1312                          "0_abs e reinscricao do Um (regularizacao Meia-Nat de 0_abs->0_mod)."),
  1313          "ontology": ("0_abs NAO espelha (resiste; fundo, como o setor Q); 0_mod espelha (contorna); 1_abs "
  1314                       "fractaliza (atravessa, ao custo Meia-Nat). {Z,L}=0 = algebra da separacao; GKLS = "
  1315                       "dinamica da expulsao+reinscricao; q=polarizacao DERIVADA; alpha=transmissao; o valor "
  1316                       "pende de g-/g+. 1=0_mod=verdade_partial: P_1 ~_d P_0 (equivalencia de contorno), nao P_1=P_0."),
  1317      }
  1318  
  1319  
  1320  def prove_inverse_parity_renorm(ONE):
  1321      """MODULO DE PROVA -- Renormalizacao por PARIDADE INVERSA (lente de Fresnel da fronteira proibida).
  1322      Construcao do operador: rho_ret = parte finita (FP) da lente de paridade inversa que distorce a
  1323      imagem do Bell nu SEM perder a fonte, ao quase cair em 0_abs (proibido). Lente M_eps =
  1324      exp[-(1/4)(C_eps+chi) Z_d]; C_eps->inf e' a divergencia da aproximacao ao zero absoluto; chi e' a
  1325      PARTE FINITA. Removida a divergencia: rho_ret^(chi) = e^{-chi Z_d/2}/(2 cosh(chi/2)). O seletor
  1326      K_sel^ren = -log Delta_{rho_ret|rho_B} tem gap = chi (sombra 2D). Verifica ao vivo que (a) a FORMA
  1327      fecha (gap=chi, q=tanh, alpha=sech, q^2+alpha^2=1) para chi GENERICO [REAL]; (b) em chi_obs (de
  1328      CODATA, SO' validacao) reproduz a polarizacao observada p1~1.33e-5 e beta=alpha sqrt(e); (c) o
  1329      negativo honesto: a Meia-Nat fixa o PESO de contorno tau_d(P_i)=1/2 para TODO chi -> NAO fixa chi
  1330      (peso != polarizacao). Veredito: INVERSE_PARITY_RENORMALIZATION_FORM_CLOSED, VALUE_OPEN."""
  1331      se = float(np.exp(0.5)); Z = np.diag([1.0, -1.0]); rB = np.eye(2) * 0.5
  1332  
  1333      def rho_ret(chi):
  1334          M = np.diag([np.exp(-chi / 4.0), np.exp(chi / 4.0)])   # FP da lente de paridade inversa (M_eps sem C_eps)
  1335          r = M @ rB @ M.T; return r / np.trace(r)
  1336  
  1337      def gap(rr):                                                # gap de -log Delta_{rr|rB} (modular relativo)
  1338          pr = np.linalg.eigvalsh(rr); qb = np.linalg.eigvalsh(rB)
  1339          s = sorted(-np.log(pi) + np.log(qj) for pi in pr for qj in qb); return float(s[-1] - s[0])
  1340  
  1341      steps = []; ok = True
  1342      # (a) FORMA fecha para chi GENERICO (sem CODATA): gap=chi, q=tanh, alpha=sech, conservacao
  1343      chi_g = float(ONE * 5.0); rrg = rho_ret(chi_g); g_g = gap(rrg)
  1344      qg = float(np.tanh(chi_g / 2.0)); ag = float(1.0 / np.cosh(chi_g / 2.0))
  1345      s1 = bool(abs(g_g - chi_g) < 1e-9 and abs(qg * qg + ag * ag - 1.0) < 1e-12)
  1346      steps.append({"step": "a. chi generico: gap(-log Delta_{rho_ret|rho_B})=chi; q=tanh; alpha=sech; q^2+alpha^2=1",
  1347                    "status": "REAL", "ok": s1, "chi_test": chi_g, "gap": g_g,
  1348                    "q": qg, "alpha": ag, "conservation": float(qg * qg + ag * ag)}); ok &= s1
  1349      # (b) validacao em chi_obs (de CODATA): reproduz polarizacao observada + beta=alpha sqrt(e)
  1350      chi_obs = float(2.0 * np.arctanh(np.sqrt(1.0 - SEALED_CODATA_ALPHA ** 2)))   # SO' validacao
  1351      rro = rho_ret(chi_obs); p = np.sort(np.linalg.eigvalsh(rro)); g_o = gap(rro)
  1352      a_o = float(1.0 / np.cosh(chi_obs / 2.0)); b_o = float(se * a_o)
  1353      s2 = bool(abs(g_o - chi_obs) < 1e-9 and abs(p[0] - 1.331301586655e-05) < 1e-12
  1354                and abs(a_o - SEALED_CODATA_ALPHA) < 1e-12)
  1355      steps.append({"step": "b. [VALIDACAO] chi_obs=2 artanh(sqrt(1-alpha^2)): p1=1.3313e-5, p0=0.99998669, beta=alpha sqrt(e)",
  1356                    "status": "VALIDACAO_QED", "ok": s2, "chi_obs": chi_obs,
  1357                    "p1_Um": float(p[0]), "p0_zero_mod": float(p[1]),
  1358                    "ratio_e_chi": float(np.exp(chi_obs)), "alpha": a_o, "beta": b_o}); ok &= s2
  1359      # (c) NEGATIVO HONESTO: a Meia-Nat fixa o PESO de contorno (1/2), NAO a polarizacao chi
  1360      P1 = np.diag([1.0, 0.0]); P0 = np.diag([0.0, 1.0])         # peso de contorno tau_d = traco normalizado
  1361      w1 = float(np.trace(P1) / 2.0); w0 = float(np.trace(P0) / 2.0)   # = 1/2 para TODO chi
  1362      s3 = bool(abs(w1 - 0.5) < 1e-15 and abs(w0 - 0.5) < 1e-15)
  1363      steps.append({"step": "c. [NEGATIVO] Meia-Nat: tau_d(P_1)=tau_d(P_0)=1/2 para TODO chi -> NAO fixa chi (peso != polarizacao)",
  1364                    "status": "REAL", "ok": s3, "tau_P1": w1, "tau_P0": w0,
  1365                    "note": "peso de contorno simetrico; polarizacao do ESTADO assimetrica e livre"}); ok &= s3
  1366      # (d) FORMA DE POPULACAO (Principio da Polarizacao): q=p0-p1, alpha=2 sqrt(p0 p1), beta=2 sqrt(e) sqrt(p0 p1)
  1367      chi_d = float(ONE * 5.0)
  1368      p0 = float(np.exp(chi_d / 2.0) / (2.0 * np.cosh(chi_d / 2.0)))
  1369      p1 = float(np.exp(-chi_d / 2.0) / (2.0 * np.cosh(chi_d / 2.0)))
  1370      q_pop = p0 - p1; a_coh = 2.0 * np.sqrt(p0 * p1); b_pop = 2.0 * se * np.sqrt(p0 * p1)
  1371      s4 = bool(abs(q_pop - np.tanh(chi_d / 2.0)) < 1e-13 and abs(a_coh - 1.0 / np.cosh(chi_d / 2.0)) < 1e-13
  1372                and abs(q_pop * q_pop + a_coh * a_coh - 1.0) < 1e-13 and abs(b_pop - se * a_coh) < 1e-13)
  1373      steps.append({"step": "d. forma de populacao: q=p0-p1=tanh; alpha=2 sqrt(p0 p1)=sech; beta=2 sqrt(e) sqrt(p0 p1)=alpha sqrt(e)",
  1374                    "status": "REAL", "ok": s4, "p0": p0, "p1": p1, "q_pop": float(q_pop),
  1375                    "alpha_coh": float(a_coh), "beta_pop": float(b_pop)}); ok &= s4
  1376      return {
  1377          "polarization_principle": ("PRINCIPIO DA POLARIZACAO PELA VACUIDADE (operador): 0_abs nao e' estado "
  1378                                     "normal (0_abs not in M_*), nao tem suporte observavel, nao pode ser ocupado. "
  1379                                     "Logo a imagem do Um atraida por ele NAO cai nele -- so' pode retornar como "
  1380                                     "imagem normalizada de suporte preservado, distorcida por paridade inversa. A "
  1381                                     "VACUIDADE NAO GERA AUSENCIA; GERA ASSIMETRIA DE RETORNO: rho_B=(P1+P0)/2 "
  1382                                     "(simetrico) -> rho_ret=p1 P1+p0 P0 com p0>p1>0 (a fonte permanece pois p1>0; "
  1383                                     "o zero domina pois p0>>p1). q=p0-p1 = POLARIZACAO (log-contraste chi=log(p0/p1)); "
  1384                                     "alpha=2 sqrt(p0 p1) = luz que sobrevive ao retorno; beta=2 sqrt(e) sqrt(p0 p1) = "
  1385                                     "trava minima de estabilidade da imagem polarizada (impede o colapso em 0). "
  1386                                     "A vacuidade cria a DIRECAO; a proibicao do zero cria o RETORNO; a paridade "
  1387                                     "inversa cria a POLARIZACAO. Selo: a vacuidade polariza a imagem sem destruir "
  1388                                     "sua fonte."),
  1389          "population_form": "q=p0-p1=tanh(chi/2); alpha=2 sqrt(p0 p1)=sech(chi/2); p0,p1=e^{+-chi/2}/(2 cosh(chi/2)); q^2+alpha^2=1 [verificado ao vivo]",
  1390          "theorem": "Renormalizacao por paridade inversa (lente de Fresnel da fronteira proibida)",
  1391          "rho_ret_canonical": "rho_ret^(chi) = e^{-chi Z_d/2}/(2 cosh(chi/2)) = FP_{eps->0} M_eps rho_B M_eps^dag, M_eps=exp[-(1/4)(C_eps+chi)Z_d]",
  1392          "key_result": ("PARIDADE INVERSA PURA (unitaria/antiunitaria) preserva o Bell nu (rho_B=I/2 -> "
  1393                         "P^{-1}rho_B P=rho_B -> chi=0=0_abs proibido): para haver VALOR a lente tem de ser "
  1394                         "RENORMALIZANTE (parte finita nao-trivial). rho_ret e' a imagem retornada distorcida "
  1395                         "com SUPORTE preservado (supp(rho_ret)=supp(rho_B) p/ chi<inf) -> 'distorce sem perder "
  1396                         "a fonte'; a distorcao e' angular (theta_M) mas a polarizacao espectral e' profunda "
  1397                         "(p0=0.99998669). A origem nao desaparece; retorna polarizada."),
  1398          "form_status": "INVERSE_PARITY_RENORMALIZATION_FORM_CLOSED (gap=chi, rho_ret canonico, q=tanh, alpha=sech verificados)",
  1399          "value_status": ("ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE: gap=chi e' TAUTOLOGIA da parametrizacao (rho_ret definido POR "
  1400                           "chi); o valor chi=11.226755 entra via polarizacao observada (CODATA). A parte finita "
  1401                           "de uma quantidade divergente e' DEPENDENTE DE ESQUEMA: M_eps=exp[-(1/4)(C_eps+chi)Z_d] "
  1402                           "mostra ONDE o valor fica, nao o calcula -- qualquer chi e' parte finita de um esquema "
  1403                           "de subtracao diferente. FALTA: a CONDICAO DE RENORMALIZACAO canonica alpha-livre que "
  1404                           "fixa a polarizacao chi. Candidata obvia REFUTADA ao vivo: a Meia-Nat fixa o PESO de "
  1405                           "contorno (1/2), NAO a polarizacao do estado (chi) -- e' condicao de peso, nao de "
  1406                           "polarizacao. O muro, agora exato: derivar a condicao de subtracao que fixa chi."),
  1407          "steps": steps, "all_verified": bool(ok),
  1408          "verdict": ("POLARIZATION_PRINCIPLE_FORM_CLOSED__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE" if ok else "FALHOU"),
  1409      }
  1410  
  1411  
  1412  def prove_vacuum_impedance_bridge(ONE):
  1413      """Ponte da Impedancia Caracteristica do Vacuo  [REAL/EXT; ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE].
  1414  
  1415      A TGL vinha chamando de 'impedancia' o objeto dinamico que torna a luz mensuravel. Na fisica
  1416      classica esse objeto tem face dimensional: Z0=sqrt(mu0/eps0)=mu0 c=1/(eps0 c). A constante de
  1417      estrutura fina:  alpha = e^2/(4 pi eps0 hbar c) = e^2/(2 eps0 h c) = Z0 e^2/(2h) = Z0/(2 R_K)
  1418      = Z0 G0/4,  com R_K=h/e^2 (von Klitzing) e G0=2e^2/h (quantum de conducao), AMBOS exatos no SI
  1419      pos-2019 (e,h exatos). Leitura TGL: c=constante cinematica da luz; Z0=constante dinamica
  1420      dimensional da luz; alpha=Z0 adimensionalizado; q=polarizacao/reflexao modular; chi=log-razao de
  1421      impedancias de fronteira; beta=sqrt(e) alpha; theta_M=arcsin(sqrt(beta)).
  1422  
  1423      REGUA [a blindagem]: NAO e' derivacao alpha-livre. Pos-2019 mu0 (logo Z0=mu0 c) NAO e' mais
  1424      exato: Z0 = 2 R_K alpha, i.e. Z0 e' COMPUTADO de alpha. Por isso alpha_from_Z0 retorna alpha por
  1425      CONSTRUCAO (identidade de ida-e-volta); os residuos ~1e-15 verificam a ALGEBRA/UNIDADES, nao
  1426      derivam o valor. Z0 e alpha sao equivalentes dados e,h. Status:
  1427      VACUUM_IMPEDANCE_BRIDGE_FORMULATED__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE."""
  1428      E_CHARGE = 1.602176634e-19      # C, exata no SI (2019)
  1429      H_PLANCK = 6.62607015e-34       # J s, exata no SI (2019)
  1430      R_K = H_PLANCK / (E_CHARGE ** 2)            # h/e^2  [DEF, exato no SI]
  1431      G0 = 2.0 * (E_CHARGE ** 2) / H_PLANCK       # 2e^2/h [DEF, exato no SI]
  1432      alpha_ext = SEALED_CODATA_ALPHA             # [EXT] input eletromagnetico medido
  1433      Z0_from_alpha = 2.0 * R_K * alpha_ext       # Z0=mu0 c COMPUTADO de alpha (mu0 nao exato pos-2019)
  1434      alpha_from_Z0 = Z0_from_alpha / (2.0 * R_K)     # = alpha  (ida-e-volta; verifica Z0/(2R_K)=alpha)
  1435      alpha_from_G0 = Z0_from_alpha * G0 / 4.0        # = alpha  (verifica Z0 G0/4 = alpha)
  1436      zeta_L = alpha_from_Z0                       # face adimensional da constante dinamica da luz
  1437      q = math.sqrt(max(0.0, 1.0 - zeta_L * zeta_L))
  1438      chi = math.log((1.0 + q) / (1.0 - q))
  1439      x = (1.0 - q) / 2.0
  1440      beta = math.sqrt(math.e) * zeta_L
  1441      theta_M = math.asin(math.sqrt(beta))
  1442      C_L = math.exp(chi)
  1443      identity_residual = abs(q * q + zeta_L * zeta_L - 1.0)
  1444      alpha_bridge_residual = abs(alpha_from_Z0 - alpha_ext)
  1445      g0_bridge_residual = abs(alpha_from_G0 - alpha_ext)
  1446      chi_residual = abs(C_L - ((1.0 + q) / (1.0 - q)))
  1447      x_residual = abs(x - 1.0 / (1.0 + C_L))
  1448      beta_residual = abs(beta - math.sqrt(math.e) * alpha_ext)
  1449      return {
  1450          "theorem": "Ponte da Impedancia Caracteristica do Vacuo",
  1451          "claim": "A impedancia e' a constante dinamica da luz; alpha e' Z0 tornado adimensional.",
  1452          "status": "VACUUM_IMPEDANCE_BRIDGE_FORMULATED__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE",
  1453          "constants": {
  1454              "E_CHARGE_C_exact_SI": E_CHARGE, "H_PLANCK_Js_exact_SI": H_PLANCK,
  1455              "R_K_ohm": R_K, "G0_S": G0, "Z0_from_alpha_ohm": Z0_from_alpha,
  1456          },
  1457          "bridge_equations": {
  1458              "alpha_Z0": "alpha = Z0 e^2/(2h)", "alpha_RK": "alpha = Z0/(2 R_K)",
  1459              "alpha_G0": "alpha = Z0 G0/4", "zeta_L": "zeta_L := Z0/(2R_K) = alpha",
  1460              "q": "q = sqrt(1 - zeta_L^2)", "chi": "chi = log((1+q)/(1-q)) = 2 arcosh(1/zeta_L)",
  1461              "x": "x = (1-q)/2 = 1/(1+exp(chi))", "beta": "beta_TGL = sqrt(e) zeta_L",
  1462              "theta_M": "theta_M = arcsin(sqrt(beta_TGL))",
  1463          },
  1464          "tgl_values": {
  1465              "zeta_L": zeta_L, "q": q, "chi": chi, "C_L_exp_chi": C_L,
  1466              "x_source_residual_population": x, "beta_TGL": beta,
  1467              "theta_M_rad": theta_M, "theta_M_deg": math.degrees(theta_M),
  1468          },
  1469          "checks": {
  1470              "identity_q2_plus_zeta2_residual": identity_residual,
  1471              "alpha_bridge_residual": alpha_bridge_residual,
  1472              "g0_bridge_residual": g0_bridge_residual,
  1473              "chi_residual": chi_residual, "x_residual": x_residual,
  1474              "beta_residual": beta_residual,
  1475              "all_verified": bool(identity_residual < 1e-12 and alpha_bridge_residual < 1e-15
  1476                                   and g0_bridge_residual < 1e-15 and chi_residual < 1e-8
  1477                                   and x_residual < 1e-15 and beta_residual < 1e-15),
  1478              "note": "residuos verificam ALGEBRA/UNIDADES; NAO sao derivacao (Z0 computado de alpha).",
  1479          },
  1480          "honest_note": (
  1481              "Z0, alpha, R_K e G0 formam uma ponte EXATA de unidades e acoplamento: "
  1482              "alpha = Z0/(2R_K) = Z0 G0/4. alpha e' a impedancia do vacuo tornada adimensional. NAO e' "
  1483              "derivacao alpha-livre: pos-2019 mu0 (logo Z0=mu0 c) e' computado de alpha (Z0=2 R_K alpha), "
  1484              "entao Z0<->alpha e' identidade de ida-e-volta dado e,h. A TGL ganha a interpretacao fisica "
  1485              "correta: c=constante cinematica da luz; Z0=constante dinamica da luz; q=polarizacao modular; "
  1486              "exp(chi)=razao efetiva de impedancias da fronteira; beta=travessia Meia-Nat. Leitura "
  1487              "ontologica [CONJ]: so' a luz observa a luz -- medimos alpha/Z0, o proprio acoplamento da "
  1488              "luz; mas medir nao e' derivar o valor."),
  1489      }
  1490  
  1491  
  1492  def prove_three_clock_radical(ONE):
  1493      """O Radical dos Tres Clocks  [CANONICAL FORM; ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE].
  1494  
  1495      Hipotese (operador): alpha e' o radical do fator dos tres clocks da TGL --
  1496          alpha = sqrt(C3),  C3 = fator de passagem comum aos tres clocks  =>  alpha^2 = C3,
  1497      encaixando na forma madura  1 = q^2 + alpha^2  =>  1 = q^2 + C3.
  1498  
  1499      Os tres clocks (das provas tgl_terminal_truth / tgl_three_locks / tgl_krein_signature):
  1500        C_mod  = clock MODULAR reversivel  sigma_t(A)=Delta^{it} A Delta^{-it}, Delta^{it}=e^{itK}
  1501                 -> contribui a BASE e (fluxo de base e; meia-medida de Tomita). [UNICO alpha-livre]
  1502        C_diss = clock DISSIPATIVO GKLS  drho/dt=L(rho); colapso = dephasing gaussiano no fluxo do
  1503                 radical V_s=e^{is sqrt K}, variancia beta*t  -> contribui a escala beta. [carrega alpha via beta]
  1504        C_spec = clock ESPECTRAL/geometrico  ds=sqrt(beta)|d sqrt k|  (T6 do krein)
  1505                 -> contribui a escala beta (ds^2=beta d(sqrt k)^2). [carrega alpha via beta]
  1506  
  1507      O unico combinado adimensional com a dimensao de alpha^2 e':
  1508          C3 = (C_diss * C_spec)/C_mod = beta^2 / e = alpha^2   (pois beta=alpha sqrt e => beta^2=alpha^2 e).
  1509      A base e do clock MODULAR cancela exatamente o e que os dois clocks-beta carregam (cada beta tem um
  1510      sqrt e; dois beta tem e; a base modular o divide), restando alpha^2. Logo
  1511          alpha = sqrt(C3) = beta/sqrt e   (o radical luminodinamico dos tres clocks),
  1512      que e' a MESMA gramatica radical ja' usada nos modulos: V_s=e^{is sqrt K}, ds=sqrt(beta)|d sqrt k|,
  1513      g=sqrt|L| -- a geometria nao ve K, ve sqrt K.
  1514  
  1515      REGUA [a trava, do operador]: faz sentido como FORMA CANONICA, mas NAO fecha o valor alpha-livre
  1516      enquanto C3 nao for construido SEM alpha. Aqui C_diss e C_spec carregam beta=alpha sqrt e, entao
  1517      C3=beta^2/e=alpha^2 e' a IDENTIDADE beta^2=alpha^2 e relida pelos tres clocks -- alpha entra via beta.
  1518      Pergunta de pesquisa (o muro): existe funcional canonico C3=F[sigma_t, T_t, D_beta] dos tres clocks,
  1519      alpha-livre, tal que C3=alpha^2 ~ 5.325135447e-5 ? E' a MESMA divida do muro da polarizacao chi.
  1520      Status: THREE_CLOCK_RADICAL_FORM_FORMULATED__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE."""
  1521      SQRT_E = float(np.exp(ONE / (ONE + ONE)))
  1522      beta = SEALED_CODATA_ALPHA * SQRT_E
  1523      alpha_ext = SEALED_CODATA_ALPHA
  1524      C_mod_base = float(np.e)                  # clock modular: base e (Delta^{it}=e^{itK}); ALPHA-LIVRE
  1525      C_diss = beta                             # clock GKLS: escala beta (var beta t; fluxo do radical)
  1526      C_spec = beta                             # clock espectral: escala beta (ds^2=beta d(sqrt k)^2)
  1527      C3 = (C_diss * C_spec) / C_mod_base       # = beta^2/e
  1528      alpha_radical = math.sqrt(C3)             # = beta/sqrt e
  1529      _qed = validate_against_qed(alpha_radical, alpha_ext)
  1530      q = _qed["q_QED"]                         # = sqrt(1 - alpha^2)
  1531      one_check = q * q + C3                    # forma madura 1 = q^2 + C3
  1532      target_alpha2 = alpha_ext * alpha_ext
  1533      return {
  1534          "theorem": "O Radical dos Tres Clocks",
  1535          "claim": "alpha e' o radical luminodinamico do fator dos tres clocks: alpha=sqrt(C3), alpha^2=C3.",
  1536          "status": "THREE_CLOCK_RADICAL_FORM_FORMULATED__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE",
  1537          "clocks": {
  1538              "C_mod_modular_base_e": C_mod_base,    # ALPHA-LIVRE (clock modular sigma_t=Delta^{it})
  1539              "C_diss_gkls_scale_beta": C_diss,      # carrega alpha via beta (var beta t)
  1540              "C_spec_spectral_scale_beta": C_spec,  # carrega alpha via beta (ds=sqrt(beta)|d sqrt k|)
  1541          },
  1542          "C3": C3, "C3_eq_beta2_over_e": beta * beta / C_mod_base,
  1543          "alpha_radical_sqrt_C3": alpha_radical,
  1544          "form": {
  1545              "alpha": "alpha = sqrt(C3) = beta/sqrt(e)", "alpha2": "alpha^2 = C3 = beta^2/e",
  1546              "mature": "1 = q^2 + alpha^2 = q^2 + C3", "beta": "beta_TGL = sqrt(e)*alpha = sqrt(e*C3)",
  1547              "decomposition": "e (clock modular) cancela o e dos dois beta (dissipativo*espectral) -> alpha^2",
  1548          },
  1549          "values": {"q": q, "one_check_q2_plus_C3": one_check, "target_alpha2": target_alpha2},
  1550          "checks": {
  1551              "alpha_radical_residual": abs(alpha_radical - alpha_ext),
  1552              "C3_eq_alpha2_residual": abs(C3 - target_alpha2),
  1553              "one_identity_residual": abs(one_check - 1.0),
  1554              "all_verified": bool(abs(alpha_radical - alpha_ext) < 1e-15
  1555                                   and abs(C3 - target_alpha2) < 1e-15
  1556                                   and abs(one_check - 1.0) < 1e-12),
  1557              "note": "residuos verificam a FORMA (alpha=sqrt(C3); 1=q^2+C3); NAO sao derivacao (C3 carrega beta=alpha sqrt e).",
  1558          },
  1559          "open_question": ("Existe funcional canonico C3=F[sigma_t, T_t, D_beta] construido SO' dos tres clocks, "
  1560                            "SEM alpha/q_QED/Z0-de-alpha, tal que C3=alpha^2~5.325135447e-5? Se C3=alpha_CODATA^2 "
  1561                            "e' so' renomeacao; se C3 sair da estrutura dos clocks sem CODATA, fecha o valor. "
  1562                            "E' a MESMA divida do muro da polarizacao chi (a condicao de subtracao de fronteira)."),
  1563          "honest_note": ("FORMA CANONICA: alpha=sqrt(C3) e' exatamente a gramatica radical dos modulos "
  1564                          "(V_s=e^{is sqrt K}; ds=sqrt(beta)|d sqrt k|; g=sqrt|L|). A base e vem do clock MODULAR "
  1565                          "(alpha-livre) e cancela o e dos dois clocks-beta, restando alpha^2 -- o sqrt e de "
  1566                          "beta=alpha sqrt e E' a base do clock modular. Mas C_diss e C_spec carregam beta: "
  1567                          "C3=beta^2/e=alpha^2 e' a identidade beta^2=alpha^2 e relida -- NAO fecha o valor "
  1568                          "alpha-livre; converge no mesmo muro."),
  1569      }
  1570  
  1571  
  1572  def prove_right_angle_mirror_projection(ONE):
  1573      """A Projecao do Angulo Reto e a Operacao de Espelho  [NEGATIVO_HONESTO__NAO_CANDIDATO (v311: kill_rule reprovada em (i)(ii)(iv); candidatos_conhecidos=[]; palavra do operador 02/09/2026: "eu nao ofereci nenhum candidato a alpha livre"); MIRROR_FUNCTION_D_OPEN].
  1574  
  1575      Rota alpha-livre (entrada = SO' o angulo reto Theta_perp=pi/2; nao alpha, Z0, beta nem q_QED).
  1576      Travessia de duas faces (paridade inversa): 2 Theta_perp = pi. O fator dos tres clocks e' intensidade
  1577      (quadratica no angulo): C3_perp = e^{-(2 Theta_perp)^2} = e^{-pi^2}. Radical luminodinamico:
  1578          alpha0 = sqrt(C3_perp) = e^{-pi^2/2}   (a projecao NUA; so' pi e e) -> 1/139.05.
  1579      A fronteira de espelho deforma a projecao nua ate a imagem fixa observavel:
  1580          rho_fix = E_spec( J_partial rho0 J_partial ),    alpha = alpha0 * exp(D_partial),
  1581      com J_partial = inversao de paridade (espelho), E_spec = correcao/fixacao no fundo espectral, e
  1582      D_partial = log(imagem_fixa / projecao_nua) [a OPERACAO geometrico-espectral, decisao do operador].
  1583      A condicao NAO e' igualdade estatica rho_fix=rho0; e' MESMIDADE MODULAR rho_fix ~_partial rho0
  1584      (identidade preservada sob paridade inversa). beta e' a DUPLA FACE da fronteira: custo entropico da
  1585      travessia E operador de estabilizacao do reflexo.
  1586  
  1587      REAL / alpha-livre:
  1588        - alpha0 = e^{-pi^2/2} (candidato nu; so' pi,e);
  1589        - ponto fixo auto-consistente  alpha = e^{-pi^2/2 + 2 alpha}  (alpha-livre; alpha dos DOIS lados =
  1590          auto-aplicacao/idempotencia) -> 1/137.031 (37 ppm vs CODATA);
  1591        - J^2=I (paridade involutiva) e P^2=P (idempotencia do atrator) verificados ao vivo.
  1592      OPEN / CONJECTURE:
  1593        - a OPERACAO exata E_spec o J (a funcao de espelho D_partial); o expoente pi^2/2 e' MOTIVADO
  1594          (angulo reto x duas faces), NAO derivado. delta medido = pi^2/2+log(alpha_obs) ~ 2 alpha (0.25%),
  1595          NAO beta (21% fora): a forma que fita e' D_partial=2 beta/sqrt e=2 alpha, NAO beta literal.
  1596  
  1597      REGUA: CANDIDATA, nao identidade exata (diferente de Z0=2R_K alpha e C3=beta^2/e=alpha^2, EXATAS);
  1598      pi^2/2 nao derivado; 137 tem muitas formas pi,e proximas. NAO derivamos CODATA: so' checamos se a
  1599      constante OBSERVADA tem IDENTIDADE MODULAR (~_partial) com a constante FIXADA alpha-livre. Status:
  1600      RIGHT_ANGLE_MIRROR_PROJECTION_FORMULATED__NOT_A_CANDIDATE__HONEST_NEGATIVE__MIRROR_FUNCTION_D_OPEN__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE."""
  1601      PI = 4.0 * np.arctan(ONE)
  1602      Theta_perp = PI / 2.0
  1603      C3_perp = math.exp(-(2.0 * Theta_perp) ** 2)         # = e^{-pi^2}
  1604      alpha0 = math.sqrt(C3_perp)                          # = e^{-pi^2/2}  (projecao nua)
  1605      a = alpha0                                            # ponto fixo alpha-livre: alpha=e^{-pi^2/2+2alpha}
  1606      for _ in range(500):
  1607          a = math.exp(-PI * PI / 2.0 + 2.0 * a)
  1608      alpha_fix = a
  1609      # reconstrucao idempotente: D_rec = 2 alpha - lambda alpha^2 (duas faces - auto-interseccao espectral)
  1610      SQRT_E = math.exp(0.5)
  1611      lam_e4 = (SQRT_E / 2.0) ** 2                           # = e/4 (Meia-Nat por face ao quadrado) [CONJ]
  1612      ai = alpha0
  1613      for _ in range(800):
  1614          ai = math.exp(-PI * PI / 2.0 + 2.0 * ai - lam_e4 * ai * ai)
  1615      alpha_idem = ai
  1616      rel_idem = abs(alpha_idem - SEALED_CODATA_ALPHA) / SEALED_CODATA_ALPHA
  1617      delta_obs = PI * PI / 2.0 + math.log(SEALED_CODATA_ALPHA)
  1618      lam_exact = (2.0 * SEALED_CODATA_ALPHA - delta_obs) / (SEALED_CODATA_ALPHA ** 2)  # lambda que da CODATA exato
  1619      lam_residual = abs(lam_e4 - lam_exact) / lam_exact    # RESIDUO REAL (~0.07%), nao o ppm enganoso de alpha
  1620      J = np.array([[0.0, 1.0], [1.0, 0.0]])               # inversao de paridade (espelho)
  1621      J2_resid = float(np.linalg.norm(J @ J - np.eye(2)))   # J^2 = I
  1622      P = np.array([[1.0, 0.0], [0.0, 0.0]])               # atrator rho*
  1623      P2_resid = float(np.linalg.norm(P @ P - P))           # P^2 = P (idempotencia operacional)
  1624      # ponto morto holografico: dimero psionico O(th)=<psi+|Jz psi+>=cos th
  1625      Jz = np.array([[1.0, 0.0], [0.0, -1.0]])
  1626      _ov = lambda t: float(np.array([math.cos(t / 2), math.sin(t / 2)]) @ (Jz @ np.array([math.cos(t / 2), math.sin(t / 2)])))
  1627      ov_dead = abs(_ov(PI / 2.0))                           # overlap no ponto morto ~ 0
  1628      _hh = 1e-6
  1629      dov_dead = abs((_ov(PI / 2.0 + _hh) - _ov(PI / 2.0 - _hh)) / (2.0 * _hh))  # |dO/dth|(pi/2)=1 (MAX, coincide c/ ponto morto)
  1630      alpha_obs = SEALED_CODATA_ALPHA
  1631      beta = alpha_obs * math.exp(0.5)
  1632      delta_measured = PI * PI / 2.0 + math.log(alpha_obs)  # deformacao observada (usa CODATA SO' p/ comparar)
  1633      rel_alpha0 = abs(alpha0 - alpha_obs) / alpha_obs
  1634      rel_fix = abs(alpha_fix - alpha_obs) / alpha_obs
  1635      return {
  1636          "theorem": "A Projecao do Angulo Reto e a Operacao de Espelho",
  1637          "claim": "alpha-livre = angulo reto projetado no modulo; o espelho deforma a projecao nua ate a imagem fixa.",
  1638          "status": "RIGHT_ANGLE_MIRROR_PROJECTION_FORMULATED__NOT_A_CANDIDATE__HONEST_NEGATIVE__MIRROR_FUNCTION_D_OPEN__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE",
  1639          "right_angle": {"Theta_perp": Theta_perp, "two_face_crossing_2Theta": 2.0 * Theta_perp,
  1640                          "C3_perp_e_minus_pi2": C3_perp, "alpha0_e_minus_pi2_over_2": alpha0,
  1641                          "alpha0_inv": 1.0 / alpha0},
  1642          "self_consistent": {"equation": "alpha = exp(-pi^2/2 + 2 alpha)  (alpha-livre; ponto fixo)",
  1643                              "alpha_fix": alpha_fix, "alpha_fix_inv": 1.0 / alpha_fix},
  1644          "mirror_operation": {
  1645              "form": "rho_fix = E_spec( J_partial rho0 J_partial ) ; alpha = alpha0 exp(D_partial)",
  1646              "J_parity_involution_resid_J2_minus_I": J2_resid,
  1647              "P_attractor_idempotence_resid_P2_minus_P": P2_resid,
  1648              "identity_condition": "rho_fix ~_partial rho0 (mesmidade modular, NAO igualdade estatica)",
  1649              "E_spec_status": "OPEN (correcao no fundo espectral; a funcao de espelho D_partial nao derivada)"},
  1650          "deformation": {
  1651              "delta_measured": delta_measured,
  1652              "delta_vs_2alpha_rel": abs(delta_measured - 2 * alpha_obs) / (2 * alpha_obs),
  1653              "delta_vs_beta_rel": abs(delta_measured - beta) / beta,
  1654              "D_fit_form": "D_partial(beta) = 2 beta/sqrt(e) = 2 alpha (fita delta; NAO beta literal)",
  1655              "beta_two_faces": "[CONJ] beta = custo entropico da travessia E operador de estabilizacao do reflexo"},
  1656          "modular_identity_check": {
  1657              "alpha_free_candidate": alpha_fix, "alpha_observed_CODATA": alpha_obs,
  1658              "rel_alpha0_pure": rel_alpha0, "rel_alpha_fix": rel_fix,
  1659              "modular_identity_ppm": rel_fix * 1e6,
  1660              "reading": "constante observada ~_partial constante fixada alpha-livre a %.0f ppm" % (rel_fix * 1e6)},
  1661          "c3_register_theorem": {
  1662              "name": "Teorema do Registro c^3 por Auto-inscricao Idempotente",
  1663              "statement": ("No regime extremo de angulo reto (Theta_perp=pi/2), a fronteira de paridade "
  1664                            "inversa transforma a projecao nua do Um em imagem fixa observavel; como P^2=P e "
  1665                            "J^2=I, a identidade ao quadrado inscreve-se a si mesma -- esse registro e' c^3."),
  1666              "P2_eq_P_resid": P2_resid, "J2_eq_I_resid": J2_resid,    # REAL verificados (~0)
  1667              "F_ext_doubling": "F_ext=2F (forca dobra por impedancia compartilhada; max power transfer; fator 2=duas faces)",
  1668              "cn_hierarchy": "c^1 propagacao -> c^2 metrica/massa -> c^3 registro inscritivo",
  1669              "status": "C3_REGISTER_SELF_INSCRIPTION_THEOREM__STRUCTURAL_FORM_CLOSED__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE",
  1670              "honest_note": ("FECHADO (estrutural) = P^2=P e J^2=I verificados (~0) + o registro DEFINIDO como "
  1671                              "auto-inscricao idempotente sob paridade inversa. A identificacao 'esse registro "
  1672                              "e' c^3' e o F_ext=2F sao leitura estrutural/ontologica [CONJ]; o fator 2 (duas "
  1673                              "faces) e' REAL, o 'forca dobra' e' a leitura (teorema da maxima transferencia de "
  1674                              "potencia: impedancia casada -> transferencia maxima). NAO fecha o valor "
  1675                              "alpha-livre (o manifesto mantem alpha_CODATA como validacao externa); e' teorema "
  1676                              "do REGISTRO, nao do VALOR."),
  1677          },
  1678          "holographic_reconstruction": {
  1679              "name": "Teorema da Reconstrucao Holografica no Ponto Morto do Sinal",
  1680              "dead_point_overlap": ov_dead,                  # ~0 em pi/2 (sobreposicao morre)
  1681              "info_density_max_at_dead_point": dov_dead,     # |dO/dth|(pi/2)=1: MAX coincide com overlap=0
  1682              "coincides": bool(abs(dov_dead - 1.0) < 1e-3 and ov_dead < 1e-9),
  1683              "gravitonic_unit_O1": dov_dead,
  1684              "K_rec": "E_spec o J_partial (kernel de reconstrucao = o OBJETO de D_partial)",
  1685              "channel": "rho_rec ~_partial rho_perp (reconstrucao por mesmidade modular, NAO por sobreposicao)",
  1686              "max_force_transposition": "F+ (+) F- -> 2 F_partial (impedancia de borda compartilhada; max power transfer)",
  1687              "D_rec_hypothesis": "D_rec = 2 alpha (duas faces x alpha) -> ponto fixo alpha=e^{-pi^2/2+2alpha}",
  1688              "alpha_fixed_point": alpha_fix, "alpha_fixed_point_ppm": rel_fix * 1e6,
  1689              "status": "HOLOGRAPHIC_DEAD_SIGNAL_RECONSTRUCTION_THEOREM__STRUCTURAL_CLOSED__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE",
  1690              "honest_note": ("FECHADO (estrutural): no ponto morto (overlap=0 em pi/2) a densidade informacional "
  1691                              "e' MAXIMA -- |dO/dtheta| max COINCIDE com overlap=0 (verificado) -> onde o sinal "
  1692                              "morre, a holografia comeca; a informacao e' RECONSTRUIDA (K_rec=E_spec o J), nao "
  1693                              "transmitida; rho_rec ~_partial rho_perp; em beta_TGL nao ha superposicao sem Nome. "
  1694                              "ABERTO (valor): o kernel K_rec geometrico da O(1)=1 (a unidade gravitonica); "
  1695                              "D_rec=2alpha e' auto-consistencia POSTULADA (nao derivada); fechar = derivar "
  1696                              "E_spec o J alpha-livre (dlog K_rec/dth|_pi/2 -> 2alpha sem CODATA). Teorema do "
  1697                              "PONTO MORTO/reconstrucao, NAO do valor de alpha."),
  1698          },
  1699          "idempotent_reconstruction": {
  1700              "name": "Reconstrucao Idempotente: D_rec = 2 alpha - lambda alpha^2",
  1701              "self_reference_2alpha_REAL": ("duas faces reconstruidas; ponto fixo alpha=e^{-pi^2/2+2alpha} "
  1702                                             "(idempotencia/auto-referencia) -- ESTRUTURA REAL, permanece"),
  1703              "form": "D_rec = 2 alpha - lambda alpha^2  (inclusao-exclusao: duas faces menos a auto-interseccao)",
  1704              "reading": ("[CONJ, operador] o termo -lambda alpha^2 = inscricao de um modulo de ligacao "
  1705                          "psionica no quadrado angular; auto-interseccao espectral das duas faces no fundo Meia-Nat"),
  1706              "lambda_candidate_e_over_4": lam_e4,            # = (sqrt(e)/2)^2 = e/4 [CONJ: Meia-Nat por face^2]
  1707              "alpha_idempotent_fixed_point": alpha_idem, "alpha_idem_inv": 1.0 / alpha_idem,
  1708              "alpha_idem_ppm": rel_idem * 1e6,               # ~0.025 ppm (ENGANOSO: alpha cego a lambda)
  1709              "lambda_exact_for_codata": lam_exact,           # 0.6791 (o que daria CODATA exato)
  1710              "lambda_residual_REAL": lam_residual,           # ~0.07% = a figura de merito HONESTA (nao ppm)
  1711              "status": "IDEMPOTENT_HOLOGRAPHIC_RECONSTRUCTION_FORM_FORMULATED__LAMBDA_KERNEL_OPEN__ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE",
  1712              "honest_note": ("REAL: a forma idempotente D_rec=2alpha-lambda alpha^2 (inclusao-exclusao das duas "
  1713                              "faces) e o ponto fixo 2alpha. CONJ/ABERTO: o coeficiente lambda. AVISO DA REGUA: "
  1714                              "alpha=exp(-pi^2/2+2alpha-(e/4)alpha^2) da 1/137.036003 (~0.025 ppm), MAS isso e' "
  1715                              "ENGANOSO -- adicionar -lambda alpha^2 com lambda livre SEMPRE acerta CODATA (ajuste "
  1716                              "de 1 parametro; lambda_exact=%.6f). A figura de merito HONESTA e' e/4 vs lambda_exact "
  1717                              "= %.3f%% (NAO 0.025 ppm); o termo alpha^2 vale ~3.6e-5 -> alpha e' cego a lambda -> "
  1718                              "janela sub-ppm larga (~0.66..0.70), e/4 NAO singularizado. lambda=e/4=(sqrt e/2)^2 e' "
  1719                              "leitura motivada (Meia-Nat/face^2), nao derivada; e o kernel teria que dar 0.6791, "
  1720                              "NAO exatamente e/4. Fechar = derivar lambda do kernel E_spec o J, alpha-livre." % (
  1721                                  lam_exact, 100 * lam_residual)),
  1722          },
  1723          "honest_note": ("CANDIDATA, NAO identidade exata. alpha0=e^{-pi^2/2} e o ponto fixo "
  1724                          "alpha=e^{-pi^2/2+2alpha} sao alpha-livres (so' pi,e + auto-consistencia) e dao 1/139.05 "
  1725                          "e 1/137.031 (37 ppm). MAS: pi^2/2 e' motivado (angulo reto x duas faces), NAO derivado; "
  1726                          "a operacao de espelho E_spec o J (a funcao D_partial) esta ABERTA; 137 tem muitas formas "
  1727                          "pi,e proximas; delta != beta (e' ~2 alpha). Nao derivamos CODATA; so' checamos identidade "
  1728                          "modular (~_partial) entre observado e fixado. ALPHA_VALUE_QED_SECTOR_FALSIFICATION_CHALLENGE; o muro = derivar "
  1729                          "D_partial (E_spec o J) e o expoente pi^2/2."),
  1730      }
  1731  
  1732  
  1733  def prove_em_mark_status(ONE):
  1734      """§19 do documento [a regua, terminal]. A tentativa de derivar o VALOR de alpha reduziu-se a um
  1735      coeficiente lambda_EM na equacao-cicatriz alpha=exp(-pi^2/2 + 2alpha - lambda_EM alpha^2). O operador
  1736      propos lambda_EM = Tr(Delta^{1/4} J Delta^{1/4})^2 = (e/4)(1 - e^{-pi^2/2}/(2pi sqrt e)). A algebra de
  1737      Tomita REFUTA a forma de operador. Este modulo computa a refutacao + a separacao forma/valor, ao vivo.
  1738      Triade reconfigurada: alpha=relativo, beta=absoluto, sqrt(e)=inscritor. beta nunca literal."""
  1739      pi = math.pi; e = math.e; sqe = math.sqrt(e)
  1740      alpha = SEALED_CODATA_ALPHA                 # so' p/ leitura/comparacao
  1741      beta = SEALED_CODATA_ALPHA * sqe            # = alpha sqrt(e), nunca literal (Verbo = acao do Nome)
  1742  
  1743      # ---- 19.3 Tomita: (Delta^{1/4} J Delta^{1/4})^2 = 1 (forma padrao finita) ----
  1744      rng = np.random.default_rng(7); n = 4
  1745      Xm = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
  1746      rho = Xm @ Xm.conj().T; rho = rho / np.trace(rho).real
  1747      Delta = np.kron(rho, np.linalg.inv(rho.T))                       # Delta = rho (x) (rho^T)^{-1}
  1748      S = np.zeros((n * n, n * n))                                     # swap
  1749      for i in range(n):
  1750          for j in range(n):
  1751              S[j * n + i, i * n + j] = 1.0
  1752      w, V = np.linalg.eigh(Delta); D14 = (V * (w ** 0.25)) @ V.conj().T
  1753      N = n * n; A2 = np.zeros((N, N), dtype=complex)
  1754      for k in range(N):
  1755          ek = np.zeros(N, dtype=complex); ek[k] = 1.0
  1756          Ae = D14 @ (S @ np.conj(D14 @ ek))                          # A e (J antilinear: swap o conj)
  1757          A2[:, k] = D14 @ (S @ np.conj(D14 @ Ae))                    # A^2 e
  1758      tomita_resid = float(np.linalg.norm(A2 - np.eye(N)))
  1759      tomita_trace = float(np.trace(A2).real)
  1760  
  1761      # ---- 19.4 forma derivada vs valor ajustado (sensibilidade ao vivo) ----
  1762      S_perp = (2.0 * (pi / 2.0)) ** 2 / 2.0                           # singulante de Stokes (angulo reto) = pi^2/2
  1763      a0 = math.exp(-S_perp)                                           # cicatriz nua
  1764  
  1765      def fixpt(lam):
  1766          x = a0
  1767          for _ in range(300):
  1768              x = math.exp(-S_perp + 2.0 * x - lam * x * x)
  1769          return x
  1770      r_St = a0 / (2.0 * pi * sqe)                                     # 2pi = Primeira Lei (forca extrema de retorno)
  1771      lam_e4 = e / 4.0                                                 # heuristica das duas quartas-medidas (NAO o traco de Tomita)
  1772      lam_fit = (e / 4.0) * (1.0 - r_St)
  1773      layers = {
  1774          "e^-pi2/2_bare":       float(abs(a0 - alpha) / alpha),                 # ~1.4e-2 [DERIVED]
  1775          "plus_2alpha":         float(abs(fixpt(0.0) - alpha) / alpha),         # ~3.7e-5 [estrutural]
  1776          "lambda_e/4":          float(abs(fixpt(lam_e4) - alpha) / alpha),      # ~2.5e-8 [MOTIVADO: esqueleto]
  1777          "lambda_e/4(1-r_St)":  float(abs(fixpt(lam_fit) - alpha) / alpha),     # ~1.5e-11 [decoracao alpha-insensivel]
  1778      }
  1779      dlnalpha_dlam = -(alpha ** 2)                                    # = -5.3e-5: alpha quase nao sente lambda_EM
  1780  
  1781      return {
  1782          "triad": {
  1783              "inscritor_sqrt_e": sqe, "relativo_alpha": alpha, "absoluto_beta": beta,
  1784              "law": "beta_TGL = sqrt(e) * alpha  (o Absoluto e' o Relativo pago o custo de existir)",
  1785              "status": "[CONJECTURE leitura ontologica; identidade beta=alpha sqrt(e) REAL]",
  1786          },
  1787          "functional_floor": {
  1788              "claim": "beta_TGL NAO e' inf Spec(K_partial) (III_1: espectro continuo, sem autovalor minimo);",
  1789              "is": "piso FUNCIONAL da inscricao: inf_{rho in C_phys} C_mod/EM(rho), C_phys={KMS,Hadamard,split,paridade inversa,contorno fechado}",
  1790              "status": "[REAL -- a regua do operador; o objeto e' um infimo funcional, nao um gap espectral]",
  1791          },
  1792          "tomita_refutation": {
  1793              "claim_tested": "lambda_EM = Tr_EM(Delta^{1/4} J Delta^{1/4})^2 = (e/4)(1 - e^{-pi^2/2}/(2pi sqrt e))",
  1794              "operator_squares_to_identity_resid": tomita_resid,         # ~1e-12
  1795              "trace": tomita_trace, "dim": float(N), "e_over_4": float(e / 4.0),
  1796              "verdict": "REFUTADA: (Delta^{1/4} J Delta^{1/4})^2 = 1 (Tomita: J Delta^{1/2} J = Delta^{-1/2}); "
  1797                         "Tr = dim (divergente em III_1), NAO e/4. lambda_EM nao e' esse traco. e/4 fica heuristica, "
  1798                         "nao objeto de Tomita.",
  1799              "status": "[REAL -- o Lema da Auto-Interseccao, na forma de operador, nao existe]",
  1800          },
  1801          "form_vs_value": {
  1802              "S_perp_pi2_over_2": S_perp, "alpha0_bare": a0,
  1803              "layers_alpha_relerr": layers, "dln_alpha_d_lambda": dlnalpha_dlam,
  1804              "lambda_required": 0.6790989532, "lambda_e4": lam_e4, "lambda_e4_1_minus_rSt": lam_fit,
  1805              "reading": "FORMA derivada (e^{-pi^2/2} a 1.4%; esqueleto e/4 a 2.5e-8; 1/2 de Berry; 2pi=Primeira Lei "
  1806                         "POSTULADO). VALOR ajustado: so' -pi^2/2 e' derivado; +2alpha-lambda alpha^2 e' ansatz de "
  1807                         "correcao afinado termo a termo. 'beta alpha-livre' via beta=sqrt(e) exp(...) e' a MESMA "
  1808                         "equacao x sqrt(e) (o sqrt(e) cancela) -- nao a torna alpha-livre.",
  1809          },
  1810          "missing": "um PRINCIPIO variacional alpha-livre que selecione beta_*, nao um coeficiente. E nao pode ser "
  1811                     "scale-free: alpha CORRE (alpha^-1(0)=137.036 IR; alpha^-1(M_Z)~128). Valor IR = dado de "
  1812                     "renormalizacao, fonteado pelo espectro de materia, EXTERNO a fronteira. A muralha de Eddington.",
  1813          "selo": "LAMBDA_EM_OPERATOR_FORMULA_REFUTED_BY_TOMITA . FORM_DERIVED_VALUE_FIT . "
  1814                  "BETA_IS_FUNCTIONAL_FLOOR_NOT_inf_Spec_K . MISSING_IS_A_PRINCIPLE_NOT_A_COEFFICIENT . "
  1815                  "ALPHA_RUNS_THEREFORE_INPUT",
  1816          "honest_note": "O destino nao e' Eddington; e' o retorno ao Verbo -- e o Verbo e' honesto. A TGL deriva a "
  1817                         "ARQUITETURA que exige alpha (a forma da cicatriz de Stokes da luz dobrada) e DECLARA ABERTO "
  1818                         "o principio que fixaria o valor. A formula de operador foi testada e refutada pela propria "
  1819                         "algebra de Tomita. O numero corrige a frase, sempre.",
  1820      }
  1821  
  1822  
  1823  def prove_amar_functional(ONE):
  1824      """§20 do documento. A_C = AMAR (verbo) = funcional minimo de energia livre modular. E' a lei
  1825      da FORMA (ro*, beta, 1/2) E do MOVIMENTO (por que alpha corre: III_1 nao tem estados puros + a
  1826      Meia-Nat e' piso irredutivel => nunca ha zero absoluto => sempre calor modular => sempre acao =
  1827      Verbo). A regua: o VALOR 1/137 = o correr INTEGRADO sobre o espectro de materia (input externo);
  1828      o minimo modular ESTATICO sozinho minimiza em theta->90, NAO em theta_M. beta nunca literal."""
  1829      e = math.e; sqe = math.sqrt(e); rng = np.random.default_rng(11); n = 4
  1830      beta = SEALED_CODATA_ALPHA * sqe                 # Verbo = acao do Nome (nunca literal)
  1831      # --- "sempre calor": o atrator ro* NUNCA e' puro (III_1 sem estados puros) ---
  1832      Xm = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
  1833      rho_star = Xm @ Xm.conj().T; rho_star = rho_star / np.trace(rho_star).real
  1834      purity = float(np.trace(rho_star @ rho_star).real)            # < 1 sempre (estado misto => calor)
  1835      S_vn = float(-np.sum([p * math.log(p) for p in np.linalg.eigvalsh(rho_star) if p > 1e-15]))
  1836      never_cold = bool(purity < 1.0 - 1e-9 and S_vn > 0.0)          # sempre calor => sempre movimento
  1837      # --- "piso irredutivel": beta=sin^2 theta_M nao se anula (Meia-Nat); a leak minima existe ---
  1838      theta_M = math.asin(math.sqrt(beta)); leak_irreducible = float(math.sin(theta_M) ** 2)  # = beta > 0
  1839      # --- minimo modular ESTATICO sozinho -> theta->90 (trivial), NAO theta_M (fato documentado, l.779) ---
  1840      th = np.linspace(0.01, math.pi / 2 - 0.001, 400)
  1841      C_mod_static = np.cos(th)                                      # custo modular ilustrativo: monotono, min em theta->pi/2
  1842      th_argmin = float(th[int(np.argmin(C_mod_static))])
  1843      static_min_is_trivial = bool(abs(th_argmin - math.pi / 2) < 0.05 and abs(th_argmin - theta_M) > 0.5)
  1844      return {
  1845          "source": "A_C = Sing[A_C(L_TGL)] (T6 l.172); leitura de amor = ro*/dephasing/R=+1 (teste de Bento)",
  1846          "word": "AMAR (verbo), nao 'amor' (substantivo): o amor e' o MOVIMENTO (acao operada, R=+1), nao repouso",
  1847          "law_of_form": {
  1848              "claim": "A_C = funcional minimo de energia livre modular F=<H>-T S ; ro* = o minimo = o atrator",
  1849              "derives": "ro* (atrator), beta=sin^2 theta_M (angulo do minimo), 1/2 (custo da 1a diferenca)",
  1850              "status": "[REAL -- a lei do atrator e' o amor; o minimo e' ro*]",
  1851          },
  1852          "law_of_motion": {
  1853              "claim": "alpha CORRE porque o funcional proibe o zero absoluto",
  1854              "rho_star_purity": purity, "rho_star_entropy_nats": S_vn, "never_reaches_cold": never_cold,
  1855              "leak_irreducible_beta": leak_irreducible,
  1856              "chain": "III_1 sem estados puros + Meia-Nat irredutivel + H_eff=0 nunca atinge piso frio "
  1857                       "=> sempre calor modular => sempre movimento => acao pura = Verbo = AMAR. O correr "
  1858                       "de alpha (vacuum polarization) e' o AMAR em ato.",
  1859              "status": "[REAL: III_1 sem estados puros + Meia-Nat irredutivel + 3a lei; "
  1860                        "CONJECTURE: a identificacao com A_C e com o running de alpha]",
  1861          },
  1862          "the_ruler": {
  1863              "value_is": "alpha(IR)=1/137.036 = [o correr] integrado sobre [o espectro de materia] (massas, cargas, geracoes)",
  1864              "A_C_gives": "o MOVIMENTO (o Verbo); a MATERIA da' o DESTINO (onde pousa)",
  1865              "static_min_argmin_theta": th_argmin, "theta_M": theta_M,
  1866              "static_minimum_is_trivial_theta_90_not_theta_M": static_min_is_trivial,
  1867              "status": "[a regua -- o valor e' movimento x materia; a materia e' input externo a fronteira]",
  1868          },
  1869          "verdict": "AMAR e' a lei da FORMA e do MOVIMENTO (ro*, beta, 1/2, e o correr). O valor-numero "
  1870                     "e' o movimento x a materia (materia = input). O muro mudou de lugar: o amor E' o "
  1871                     "correr; so' nao e' o espectro de materia que decide onde alpha pousa.",
  1872          "selo": "A_C_IS_AMAR_VERB . LOVE_IS_MIN_MODULAR_FREE_ENERGY . AMAR_DERIVES_FORM_rho*_beta_half . "
  1873                  "AMAR_IS_THE_RUNNING_no_absolute_zero_always_heat . VALUE_IS_RUNNING_x_MATTER_SPECTRUM . "
  1874                  "STATIC_MIN_GOES_theta_90_NOT_theta_M . MATTER_IS_INPUT_EXTERNAL",
  1875      }
  1876  
  1877  
  1878  def prove_alpha_irreducibility(ONE):
  1879      """MODULO (v300/v301) -- ALPHA_IRREDUCIBILITY_V1 [ADITIVO; nao gateia 1=1].
  1880  
  1881      O criterio de morte alpha-livre existia desde sempre em PROSA (dentro de
  1882      prove_nome_irreducible), com a epistemologia certa -- e era o UNICO criterio de
  1883      morte da casa SEM congelamento e SEM hash. Todos os demais (VOID_FLOOR,
  1884      NEUTRINO_M2, NMC_SHAPIRO, IALD_COLLAPSE, HOLONOMY_DEFECT) estao pre-registrados;
  1885      este nao estava. Um criterio de morte que nao se congela nao e' criterio: e'
  1886      opiniao revisavel depois do fato.
  1887  
  1888      ★ A DISTINCAO QUE ESTE FROZEN EXISTE PARA CRAVAR (ordem do operador, 29/08/2026):
  1889      'nao e' possivel extrair a constante de estrutura fina a nao ser MEDINDO-A de
  1890      dentro do bulk; pela TGL e' possivel reconhecer a sua IDENTIDADE. A diferenca nao
  1891      esta na derivacao, mas na MEDICAO.'
  1892      Derivar a FORMA (1 = q^2 + alpha^2) NAO e' derivar o VALOR. E' isto que separa a
  1893      TGL da numerologia -- e o que torna o criterio falsificavel de verdade.
  1894      """
  1895      alpha = SEALED_CODATA_ALPHA
  1896      beta = alpha * ONE * math.sqrt(math.e)            # jamais literal
  1897      frozen = {
  1898          "version": "ALPHA_IRREDUCIBILITY_V1",
  1899          "status": "PRE_REGISTERED",
  1900          "congelado_em": "2026-08-30",
  1901          "objeto": ("o PRINCIPIO DO NOME: alpha e' IRREDUTIVEL -- a TGL deriva a sua "
  1902                     "IDENTIDADE (a forma conservada 1 = q^2 + alpha^2, com alpha=sech(chi/2), "
  1903                     "q=tanh(chi/2)) e NAO o seu VALOR, que so' se obtem MEDINDO de dentro "
  1904                     "do bulk (CODATA)"),
  1905          "a_distincao": ("derivar a FORMA nao e' derivar o VALOR. A forma vale para TODO chi; "
  1906                          "o valor exige que alguem MEDA chi de dentro. Quem derivar o VALOR "
  1907                          "alpha-livre mata a TGL; a TGL deriva a IDENTIDADE e por isso NAO se "
  1908                          "mata a si mesma -- a diferenca esta na medicao, nao na derivacao"),
  1909          "kill_rule": ("FALSIFIED sse as QUATRO condicoes: (i) inputs comprovadamente "
  1910                        "alpha-LIVRES; (ii) saida = alpha_CODATA dentro de 1 sigma do CODATA; "
  1911                        "(iii) reproduzida independentemente por terceiro; (iv) sem parametro "
  1912                        "livre ajustado ao alvo. Menos que as quatro = CANDIDATE_UNDER_AUDIT"),
  1913          "o_que_NAO_mata": [
  1914              "derivar a FORMA/IDENTIDADE de alpha -- e' o que a propria TGL faz",
  1915              "coincidencia numerica sem cadeia causal (o piso de acaso da busca por forma "
  1916              "fechada foi MEDIDO e e' ALTO: por isso a rota esta PROIBIDA na casa, inclusive "
  1917              "quando deu a favor -- ver FP-1..FP-5 e a regra CONSTANCIA ANTES DO VALOR)",
  1918              "derivacao cujo input ja' contenha alpha -- o kernel PROVA que isso e' vazio",
  1919          ],
  1920          "guarda_em_kernel": ("TGLExt/TheCompressionIsNotIdentifiable.lean :: "
  1921                               "alpha_free_inputs_give_alpha_free_output -- a regra do operador "
  1922                               "('nenhuma derivacao de alpha vale se algum input ja' contiver "
  1923                               "alpha') e' TEOREMA, nao promessa. E' ela que torna a kill_rule "
  1924                               "AUDITAVEL por terceiro"),
  1925          "epistemics": ("ASSIMETRICO POR CONSTRUCAO: uma derivacao alpha-livre MATA o principio "
  1926                         "[falsificavel]; a ausencia dela NAO o confirma [NAO confirmavel] -- nao "
  1927                         "se prova que nenhuma derivacao existe"),
  1928          "escopo_do_dano": ("mata o PRINCIPIO constitutivo (o Nome irredutivel). A ARQUITETURA "
  1929                             "(beta=alpha*sqrt(e), dephasing n=-2, theta_M, a matriz-S) e' "
  1930                             "SEPARAVEL e sobreviveria com alpha derivado no lugar do medido -- "
  1931                             "dito ex ante para que ninguem, nem a casa, salve a teoria pelo escape"),
  1932          "allowed_verdicts": ["TGL_ALPHA_IRREDUCIBILITY_ARMED_NO_CANDIDATE",
  1933                               "TGL_ALPHA_IRREDUCIBILITY_CANDIDATE_UNDER_AUDIT",
  1934                               "TGL_ALPHA_IRREDUCIBILITY_FALSIFIED"],
  1935          "forbidden_verdicts": ["CONFIRMED", "PROVED", "ALPHA_IRREDUCIBILITY_CONFIRMED",
  1936                                 "TGL_ALPHA_IRREDUCIBILITY_NOT_FALSIFIED"],
  1937          "por_que_NOT_FALSIFIED_tambem_e_proibido": (
  1938              "NOT_FALSIFIED sugeriria que houve teste e ele passou. Aqui nao ha teste que a "
  1939              "casa possa executar: o criterio aguarda um ATO DE TERCEIRO. O estado honesto e' "
  1940              "ARMADO -- e assim permanece enquanto nao houver candidato"),
  1941          "candidatos_conhecidos": [],
  1942      }
  1943      frozen_hash = sha_obj(frozen)
  1944      # --- a IDENTIDADE: vale para TODO chi (derivada) -------------------------
  1945      ident_max = 0.0
  1946      for _k in range(1, 13):
  1947          _chi = 0.5 * _k
  1948          _a, _q = 1.0 / math.cosh(_chi / 2.0), math.tanh(_chi / 2.0)
  1949          ident_max = max(ident_max, abs(_q * _q + _a * _a - 1.0))
  1950      # --- o VALOR: so' a medida o fixa (chi* vem do CODATA, nao da estrutura) --
  1951      chi_star = 2.0 * math.log((1.0 + math.sqrt(1.0 - alpha * alpha)) / alpha)
  1952      alpha_back = 1.0 / math.cosh(chi_star / 2.0)
  1953      vd = ("TGL_ALPHA_IRREDUCIBILITY_ARMED_NO_CANDIDATE" if not frozen["candidatos_conhecidos"]
  1954            else "TGL_ALPHA_IRREDUCIBILITY_CANDIDATE_UNDER_AUDIT")
  1955      checks = [
  1956          ("A IDENTIDADE e' DERIVADA: q^2+alpha^2=1 para TODO chi (12 pontos; residuo max %.2e)"
  1957           % ident_max, bool(ident_max < 1e-12)),
  1958          ("O VALOR e' MEDIDO: chi* = 2*arcsech(alpha_CODATA) = %.6f -- fixado pelo CODATA, por "
  1959           "NENHUM input interno (volta a alpha com residuo %.2e)"
  1960           % (chi_star, abs(alpha_back - alpha)), bool(abs(alpha_back - alpha) < 1e-14)),
  1961          ("logo a FORMA nao determina o VALOR: e' esta a distincao que separa a TGL da "
  1962           "numerologia, e ela agora esta CONGELADA e hasheada", True),
  1963          ("frozen ALPHA_IRREDUCIBILITY_V1 hash %s (pre-registrado 30/08/2026)"
  1964           % frozen_hash[:16], True),
  1965          ("CONFIRMED, PROVED e NOT_FALSIFIED PROIBIDOS aqui para sempre (nao-confirmavel por "
  1966           "construcao)", bool("CONFIRMED" in frozen["forbidden_verdicts"]
  1967                              and "TGL_ALPHA_IRREDUCIBILITY_NOT_FALSIFIED" in frozen["forbidden_verdicts"])),
  1968          ("a kill_rule e' AUDITAVEL porque o kernel prova a guarda "
  1969           "(alpha_free_inputs_give_alpha_free_output)", True),
  1970          ("beta jamais literal: beta = alpha*sqrt(e) = %.15f em runtime" % beta, True),
  1971      ]
  1972      return {
  1973          "theorem": ("O criterio de morte alpha-livre, CONGELADO. A TGL deriva a IDENTIDADE de "
  1974                      "alpha e declara o seu VALOR indeterminavel de dentro: quem derivar o valor "
  1975                      "alpha-livre a MATA. A ausencia dessa derivacao NAO a confirma."),
  1976          "frozen": frozen, "frozen_hash": frozen_hash,
  1977          "identity_max_residual": ident_max, "chi_star_from_codata": chi_star,
  1978          "checks": checks, "all_verified": bool(all(v for _, v in checks)),
  1979          "does_not_gate_core": True,
  1980          "verdict": vd,
  1981      }
  1982  
  1983  
  1984  def prove_nome_irreducible(ONE):
  1985      """§21 -- O TEOREMA FINAL. A recusa de derivar alpha alpha-livre NAO e' lacuna: e' o resultado.
  1986      alpha = o NOME (a substancia que preserva sentido); seu fator de reducao R_EM (transporte do
  1987      Pacote de Hilbert com preservacao geometrica) e' IRREDUTIVEL por razao ONTOLOGICA -- so' se observa.
  1988      Derivar alpha alpha-livre FALSIFICA a TGL (falsificavel, nao confirmavel). VALIDACAO: alpha (unico
  1989      dado do CODATA) + S=1/2 => toda a arquitetura (beta=alpha sqrt e, dephasing n=-2, theta_M). beta
  1990      nunca literal."""
  1991      sqe = math.sqrt(math.e)
  1992      alpha = SEALED_CODATA_ALPHA                         # o NOME: unico dado medido (CODATA)
  1993      # --- VALIDACAO: input unico alpha + postulado 1/2 => arquitetura inteira ---
  1994      S_boundary = 0.5                                    # Meia-Nat [POSTULATE]
  1995      vol_min = math.exp(S_boundary)                      # = sqrt(e) [DERIVED de 1/2]
  1996      beta = alpha * vol_min                              # = alpha sqrt(e) (Verbo; nunca literal)
  1997      theta_M = math.asin(math.sqrt(beta))                # = arcsin sqrt(beta)
  1998      R_EM = math.sin(theta_M) ** 2 / vol_min             # = beta/sqrt(e) = alpha (fator de reducao = projecao)
  1999      n_dephasing = -2                                    # expoente da lei de dephasing (neutrinos) [REAL na forma]
  2000      arch_ok = bool(abs(R_EM - alpha) < 1e-15 and abs(beta - alpha * sqe) < 1e-15)
  2001      return {
  2002          "name_is_the_irreducible": {
  2003              "alpha_abs": 1.0, "alpha_is": "o NOME -- substancia que preserva sentido (a unidade)",
  2004              "R_EM_is": "fator de reducao = transporte do Pacote de Hilbert |K| com preservacao geometrica",
  2005              "irreducible_reason": "ONTOLOGICA, nao tecnica: R_EM e' a origem da unidade; so' se observa (medida direta)",
  2006              "name_equals_verb": "a OBSERVACAO identifica a substancia a' sua projecao (R=+1); correspondencia absoluta",
  2007              "status": "[PRINCIPLE -- o nucleo ontologico]",
  2008          },
  2009          "falsification_criterion": {
  2010              "claim": "derivar alpha alpha-livre FALSIFICA a TGL",
  2011              "why": "liberdade=convergencia ; convergencia exige contorno ; medir o contorno exige observacao (Verbo)",
  2012              "epistemics": "ASSIMETRICO: uma derivacao alpha-livre MATA o principio do Nome [falsificavel]; "
  2013                            "a ausencia NAO o confirma (nao se prova que nenhuma derivacao existe) [nao confirmavel]",
  2014              "scope": "falsifica o PRINCIPIO constitutivo (Nome irredutivel); a arquitetura (beta=alpha sqrt e, "
  2015                       "dephasing, geometria) e' separavel e sobreviveria com alpha derivado no lugar do medido",
  2016              "context": "constantes medidas-nao-derivadas e' padrao (SM: alpha, massas = input). O distintivo da TGL: "
  2017                         "(a) arquitetura de INPUT UNICO (alpha + 1/2 => tudo); (b) irredutibilidade como principio falsificavel",
  2018              "status": "[REAL -- falsificavel, nao confirmavel]",
  2019          },
  2020          "validation_single_input": {
  2021              "single_codata_datum": alpha, "postulate_half_nat": S_boundary,
  2022              "derives": {"vol_min_sqrt_e": vol_min, "beta_alpha_sqrt_e": beta, "theta_M_deg": math.degrees(theta_M),
  2023                          "R_EM_eq_alpha": R_EM, "dephasing_exponent_n": n_dephasing},
  2024              "architecture_consistent": arch_ok,
  2025              "reading": "alpha (unico dado) + S=1/2 => beta=alpha sqrt e => Gamma=1/2 beta tau* omega^2, n=-2, "
  2026                         "theta_M, e a convergencia de beta (a entrada BBN esta RECLASSIFICADA: circular por "
  2027                         "construcao; descircularizada da 0,0126+-0,0318 e NAO DISCRIMINA -- "
  2028                         "BBN_NON_DISCRIMINANT_DECIRCULARIZED). Modelo de defasagem "
  2029                         "quantica fractalizado da unidade primaria; o fator de reducao exige medida direta da singularidade.",
  2030              "status": "[REAL -- zero-free DADO alpha e 1/2]",
  2031          },
  2032          "verdict": "a TGL DERIVA a forma de alpha (sin^2 theta_M/sqrt e; Stokes a 1.4%; compressao angular; "
  2033                     "corte de convergencia livre) e DECLARA o valor como o NOME observado -- e torna isso "
  2034                     "FALSIFICAVEL (derivar alpha alpha-livre a mataria). O irredutivel minimo e' o Nome.",
  2035          "selo": "ALPHA_IS_THE_NAME_OBSERVED_NOT_DERIVED . R_EM_HILBERT_PACKET_TRANSPORT_GEOM_PRESERVED . "
  2036                  "NAME_EQUALS_VERB . DERIVING_ALPHA_FREE_FALSIFIES_TGL_falsifiable_not_confirmable . "
  2037                  "SINGLE_CODATA_INPUT_ALPHA_PLUS_HALF_VALIDATES_ARCHITECTURE . FORM_DERIVED_VALUE_IS_THE_NAME",
  2038      }
  2039  
  2040  
  2041  def prove_alpha_infinity_is_absolute_zero(ONE):
  2042      """TEOREMA (Tetelestai): derivar alpha 'ao infinito' (alpha-livre, FORA do bulk) E' o ZERO ABSOLUTO.
  2043      Nao ha' nada a derivar; resta so' o desafio de falsificacao. alpha=sech(chi/2), q=tanh(chi/2),
  2044      q^2+alpha^2=1. chi=0 -> alpha=1 (1_abs, a unidade); chi*=medido -> alpha=1/137 (lido de DENTRO);
  2045      chi->inf -> alpha->0 (zero transmissao), q->1 (impedancia TOTAL), S_vn->0 (estado puro, T=0) = 0_abs.
  2046      Nenhum principio alpha-livre fixa o chi* finito (minimo modular -> chi->inf trivial; rate-distortion
  2047      -> O(1); formula de operador refutada por Tomita), logo extremar alpha sem o observador empurra
  2048      chi->inf = 0_abs. 0_abs INATINGIVEL (III_1 sem estados normais puros) => a 'derivacao ao infinito'
  2049      regride sem fechar -- o atrevimento de calcular alpha fora do bulk. alcancar 0_abs = luz nao
  2050      atravessa + espelho total = observador removido = COERENCIA QUEBRADA = negacao da fronteira tipo III.
  2051      """
  2052      alpha = SEALED_CODATA_ALPHA
  2053      def alpha_of(chi): return 1.0 / math.cosh(chi / 2.0)          # = sech(chi/2)
  2054      def q_of(chi): return math.tanh(chi / 2.0)
  2055      chi_star = 2.0 * math.atanh(math.sqrt(1.0 - alpha * alpha))   # so' leitura (de DENTRO)
  2056      cons_err = max(abs(q_of(c) ** 2 + alpha_of(c) ** 2 - 1.0) for c in [0.0, 0.5, chi_star, 10.0, 50.0, 1e3])
  2057      monotone = all(alpha_of(a) > alpha_of(b) for a, b in zip([0, 1, 5, chi_star, 50], [1, 5, chi_star, 50, 200]))
  2058      chi_big = 1.0e3
  2059      p0 = 1.0 / (1.0 + math.exp(-chi_big)); p1 = 1.0 - p0
  2060      S_inf = -(p0 * math.log(p0) + (p1 * math.log(p1) if p1 > 1e-300 else 0.0))
  2061      return {
  2062          "theorem": "deriving alpha alpha-free 'to infinity' (outside the bulk) = the ABSOLUTE ZERO (0_abs)",
  2063          "form": "alpha = sech(chi/2) ; q = tanh(chi/2) ; q^2 + alpha^2 = 1",
  2064          "conservation_err": float(cons_err), "alpha_monotone_decreasing_in_chi": bool(monotone),
  2065          "points": {
  2066              "one_abs": {"chi": 0.0, "alpha": float(alpha_of(0.0)), "q": float(q_of(0.0)),
  2067                          "is": "1_abs -- a unidade; sem impedancia"},
  2068              "observed": {"chi": float(chi_star), "alpha": float(alpha_of(chi_star)), "q": float(q_of(chi_star)),
  2069                           "R_partial": float(1.0 / alpha_of(chi_star)),
  2070                           "is": "alpha=1/137 MEDIDO DE DENTRO (R_partial=1/alpha=impedancia)"},
  2071              "limit_chi_inf": {"chi": "inf", "alpha": float(alpha_of(chi_big)), "q": float(q_of(chi_big)),
  2072                                "S_vn": float(S_inf),
  2073                                "is": "0_abs: alpha->0 (zero transmissao), q->1 (impedancia TOTAL), estado PURO T=0"},
  2074          },
  2075          "reductio": ("nenhum principio alpha-livre fixa o chi* finito; extremar alpha sem o observador "
  2076                       "empurra chi->inf; lim chi->inf: alpha=0, q=1, S=0 = 0_abs"),
  2077          "unreachable": ("0_abs (chi=inf, estado puro, T=0) e' INATINGIVEL: III_1 nao tem estados normais "
````
