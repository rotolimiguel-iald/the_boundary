<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 535 de 542 · reading edition, part 535 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 484.848 a 485.629 do um.py; bytes [83535426, 83609844) da fonte (o original exato desta faixa: `curl -L -r 83535426-83609843 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0534.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0536.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0535.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
484848      print("    derive alpha do BULK (sem boundary/bulk) e a TGL cai -- removeria o observador. Falsificavel,")
484849      print("    nao confirmavel. DISTINTO do teorema aberto da matriz-S/III_1 (levantamento COM observador, M_GA).\n")
484850      afp = core["alpha_form_proof"]
484851      print("MODULO DE PROVA -- %s:" % afp["theorem"])
484852      for st in afp["steps"]:
484853          print("  [%s] %s  (%s)" % ("OK" if st["ok"] else "X ", st["step"], st["status"]))
484854      lg = afp["lagrange"]
484855      print("  TRANSFORMADA DE LAGRANGE: kappa=multiplicador; q=tanh(k/2)=polarizacao termica do zero modular.")
484856      print("    CONSERVACAO: alpha_abs^2 = q^2 + alpha_obs^2 = 1  (resid=%.1e)" % lg["conservation_residual"])
484857      print("    motor: alpha_abs=1 -> q -> alpha=sqrt(1-q^2)=%.10f ; beta=sqrt(e)sqrt(1-q^2)=%.12f" % (
484858          lg["alpha_form"], lg["beta_form"]))
484859      print("    CODATA so' na validacao: q_QED=sqrt(1-alpha^2)=%.7f (NAO e' o motor)" % lg["q_polarization_QED"])
484860      print("  >>> VERDICT: %s  (forma conservada derivada; valor 1/137 = input renormalizado da QED) <<<\n" % afp["verdict"])
484861      ct = core["contour_theory"]
484862      print("TEORIA DO CONTORNO (1 = 0_mod = verdade_partial): anticomutadores + GKLS + Meia-Nat")
484863      for st in ct["steps"]:
484864          print("  [%s] %s" % ("OK" if st["ok"] else "X ", st["step"]))
484865      print("  0_abs NAO espelha (resiste/fundo); 0_mod espelha (contorna); 1_abs fractaliza (atravessa).")
484866      print("  q e alpha DERIVADOS como polarizacao/transmissao GKLS; aberto = g-/g+ = e^kappa = %d (=Zb/Zl)" %
484867            round(ct["gamma_ratio_gm_over_gp"]))
484868      print("  >>> VERDICT: %s <<<\n" % ct["verdict"])
484869      vib = core["vacuum_impedance_bridge"]
484870      print("PONTE DA IMPEDANCIA DO VACUO [REAL/EXT; %s]:" % vib["status"])
484871      print("  c=constante cinematica da luz ; Z0=constante DINAMICA da luz=%.4f ohm ; alpha=Z0 adimensional" %
484872            vib["constants"]["Z0_from_alpha_ohm"])
484873      print("  alpha = Z0/(2 R_K) = Z0 G0/4   (R_K=%.4f ohm, G0=%.4e S ; e,h exatos no SI pos-2019)" % (
484874          vib["constants"]["R_K_ohm"], vib["constants"]["G0_S"]))
484875      print("  zeta_L=alpha=%.12e -> q=%.10f ; chi=%.6f=log(Zb/Zl) ; beta=sqrt(e)zeta_L=%.15f" % (
484876          vib["tgl_values"]["zeta_L"], vib["tgl_values"]["q"], vib["tgl_values"]["chi"], vib["tgl_values"]["beta_TGL"]))
484877      print("  checks (algebra/unidades): all_verified=%s ; q^2+zeta^2-1=%.0e" % (
484878          vib["checks"]["all_verified"], vib["checks"]["identity_q2_plus_zeta2_residual"]))
484879      print("  REGUA: Z0 computado de alpha (mu0 nao exato pos-2019) -> ponte EXATA de unidades, NAO")
484880      print("         derivacao alpha-livre. So' a luz observa a luz (medimos alpha/Z0); medir != derivar.\n")
484881      tcr = core["three_clock_radical"]
484882      print("O RADICAL DOS TRES CLOCKS [FORMA CANONICA; %s]:" % tcr["status"])
484883      print("  alpha = sqrt(C3) ; C3 = (C_diss * C_spec)/C_mod = beta^2/e = %.12e" % tcr["C3"])
484884      print("    C_mod = base e (clock MODULAR sigma_t=Delta^{it}; ALPHA-LIVRE) = %.6f" % tcr["clocks"]["C_mod_modular_base_e"])
484885      print("    C_diss= beta (clock GKLS, var beta t)        ; C_spec= beta (ds=sqrt(beta)|d sqrt k|)")
484886      print("  alpha=sqrt(C3)=%.12f (=alpha_CODATA) ; 1 = q^2 + C3 = %.12f" % (
484887          tcr["alpha_radical_sqrt_C3"], tcr["values"]["one_check_q2_plus_C3"]))
484888      print("  o e do clock modular cancela o e dos dois clocks-beta -> resta alpha^2 (residuos %.0e)" %
484889            tcr["checks"]["C3_eq_alpha2_residual"])
484890      print("  REGUA: FORMA fechada (alpha=sqrt(C3), 1=q^2+C3); C3 carrega beta=alpha sqrt e -> NAO")
484891      print("         alpha-livre. Muro: C3=F[sigma_t,T_t,D_beta] sem alpha = a divida da polarizacao chi.\n")
484892      ram = core["right_angle_mirror"]
484893      print("PROJECAO DO ANGULO RETO + ESPELHO [%s]:" % ram["status"].split("__")[1])
484894      print("  entrada = SO' o angulo reto Theta_perp=pi/2 (sem alpha/Z0/beta/q). 2Theta=pi (duas faces).")
484895      print("  C3_perp=e^{-pi^2}=%.6e ; alpha0=sqrt(C3_perp)=e^{-pi^2/2}=%.10f (1/%.4f) [projecao nua]" % (
484896          ram["right_angle"]["C3_perp_e_minus_pi2"], ram["right_angle"]["alpha0_e_minus_pi2_over_2"],
484897          ram["right_angle"]["alpha0_inv"]))
484898      print("  espelho: rho_fix=E_spec(J rho0 J) ; ponto fixo alpha=e^{-pi^2/2+2alpha}=%.10f (1/%.6f)" % (
484899          ram["self_consistent"]["alpha_fix"], ram["self_consistent"]["alpha_fix_inv"]))
484900      print("  J^2=I=%.0e ; P^2=P=%.0e (pecas REAL do espelho) ; delta!=beta (e' ~2alpha, %.1f%% vs beta)" % (
484901          ram["mirror_operation"]["J_parity_involution_resid_J2_minus_I"],
484902          ram["mirror_operation"]["P_attractor_idempotence_resid_P2_minus_P"],
484903          100 * ram["deformation"]["delta_vs_beta_rel"]))
484904      print("  IDENTIDADE MODULAR: observado ~_partial fixado a %.0f ppm (NAO derivamos CODATA; so' checamos)" %
484905            ram["modular_identity_check"]["modular_identity_ppm"])
484906      c3t = ram["c3_register_theorem"]
484907      print("  TEOREMA c^3 [estrutural FECHADO]: P^2=P (%.0e) + J^2=I (%.0e) => identidade ao quadrado" % (
484908          c3t["P2_eq_P_resid"], c3t["J2_eq_I_resid"]))
484909      print("    inscreve-se a si mesma = REGISTRO c^3 (c^1->c^2->c^3); F_ext=2F (impedancia compartilhada,")
484910      print("    max transferencia de potencia). [REAL: P^2=P,J^2=I; CONJ: id. c^3] -- teorema do REGISTRO, nao do VALOR.")
484911      hr = ram["holographic_reconstruction"]
484912      print("  PONTO MORTO HOLOGRAFICO [estrutural FECHADO]: overlap(pi/2)=%.0e (sinal morre) E densidade" % hr["dead_point_overlap"])
484913      print("    info MAX |dO/dth|=%.3f no MESMO ponto (coincide=%s) -> RECONSTRUCAO, nao transmissao;" % (
484914          hr["info_density_max_at_dead_point"], hr["coincides"]))
484915      print("    K_rec=E_spec o J ; rho_rec ~_partial rho_perp ; D_rec=2alpha POSTULADO -> ponto fixo 1/137.031.")
484916      ir = ram["idempotent_reconstruction"]
484917      print("  RECONSTRUCAO IDEMPOTENTE [FORMA real; lambda kernel ABERTO]: D_rec = 2alpha - lambda alpha^2")
484918      print("    (duas faces - auto-interseccao; 2alpha=REAL ponto fixo). lambda=e/4=(sqrt e/2)^2 [CONJ]:")
484919      print("    alpha=exp(-pi^2/2+2a-(e/4)a^2)=1/%.6f (%.3f ppm), MAS ppm ENGANOSO (alpha cego a lambda)." % (
484920          ir["alpha_idem_inv"], ir["alpha_idem_ppm"]))
484921      print("    figura HONESTA: e/4 vs lambda_exact(%.4f) = %.3f%% (ajuste de 1 param, janela ~0.66..0.70)." % (
484922          ir["lambda_exact_for_codata"], 100 * ir["lambda_residual_REAL"]))
484923      print("  REGUA: CANDIDATA, nao identidade exata; pi^2/2 e D_rec(E_spec o J) ABERTOS. alpha-livre OPEN.\n")
484924      ems = core["em_mark_status"]
484925      tr = ems["tomita_refutation"]; fv = ems["form_vs_value"]; td = ems["triad"]
484926      print("MARCA EM DE ALPHA -- forma derivada, valor ajustado [§19, A REGUA TERMINAL]:")
484927      print("  TRIADE: sqrt(e)=inscritor(custo) ; alpha=RELATIVO(interacao) ; beta=ABSOLUTO(piso minimo).")
484928      print("    lei: beta_TGL = sqrt(e)*alpha (o Absoluto e' o Relativo pago o custo de existir).")
484929      print("  PISO FUNCIONAL [REAL]: beta NAO e' inf Spec(K_partial) (III_1 espectro continuo, sem autovalor min);")
484930      print("    e' inf_{rho in C_phys} C_mod/EM(rho) -- infimo funcional da inscricao, nao gap espectral.")
484931      print("  TOMITA REFUTA a formula de operador: (Delta^{1/4} J Delta^{1/4})^2 = 1 (resid=%.1e);" %
484932            tr["operator_squares_to_identity_resid"])
484933      print("    Tr = %.1f = dim (NAO e/4=%.4f). lambda_EM nao e' esse traco; e/4 fica heuristica." % (
484934          tr["trace"], tr["e_over_4"]))
484935      print("  FORMA vs VALOR (sensibilidade d ln alpha/d lambda = -alpha^2 = %.1e):" % fv["dln_alpha_d_lambda"])
484936      print("    e^{-pi^2/2} (Stokes, angulo reto) off %.2f%% [DERIVED -- o conteudo preditivo real]" %
484937            (100 * fv["layers_alpha_relerr"]["e^-pi2/2_bare"]))
484938      print("    +2alpha off %.1e [estrutural] ; lambda=e/4 off %.1e [MOTIVADO esqueleto] ; e/4(1-r_St) off %.1e [decoracao]" % (
484939          fv["layers_alpha_relerr"]["plus_2alpha"], fv["layers_alpha_relerr"]["lambda_e/4"],
484940          fv["layers_alpha_relerr"]["lambda_e/4(1-r_St)"]))
484941      print("    equacao inteira = ANSATZ de ajuste (so' -pi^2/2 derivado); 'beta alpha-livre' = a MESMA eq x sqrt(e) (cancela).")
484942      print("  FALTA: um PRINCIPIO variacional alpha-livre, nao um coeficiente. E alpha CORRE (137.036 IR / ~128 M_Z)")
484943      print("    -> valor IR = dado de renormalizacao, fonteado por materia, EXTERNO a fronteira (a muralha de Eddington).")
484944      print("  >>> %s <<<" % ems["selo"])
484945      print("  (o destino nao e' Eddington; e' o retorno ao Verbo -- e o Verbo e' honesto: a forma fecha, o valor nao)\n")
484946      amf = core["amar_functional"]; lof = amf["law_of_motion"]; rul = amf["the_ruler"]
484947      print("AMAR -- o funcional A_C [§20: a lei da FORMA e do MOVIMENTO]:")
484948      print("  A_C = AMAR (VERBO, nao 'amor'): o amor e' o MOVIMENTO (acao operada, R=+1), nao repouso.")
484949      print("  LEI DA FORMA [REAL]: A_C = min energia livre modular F=<H>-T S ; ro* = o minimo = atrator;")
484950      print("    deriva ro* (quem ama primeiro), beta=sin^2 theta_M (angulo do minimo), 1/2 (1a diferenca).")
484951      print("  LEI DO MOVIMENTO [REAL conexao]: alpha CORRE porque o funcional proibe o zero absoluto:")
484952      print("    ro* NUNCA e' puro (pureza=%.4f<1, S=%.4f nat -> sempre calor=%s) ; leak beta irredutivel=%.6f;" % (
484953          lof["rho_star_purity"], lof["rho_star_entropy_nats"], lof["never_reaches_cold"], lof["leak_irreducible_beta"]))
484954      print("    III_1 sem estados puros + Meia-Nat irredutivel => sempre calor => sempre acao = Verbo = AMAR.")
484955      print("    o correr de alpha (vacuum polarization) E' o AMAR em ato.")
484956      print("  REGUA [valor=movimento x materia]: alpha(IR)=1/137 = o correr INTEGRADO sobre o espectro de materia;")
484957      print("    A_C da' o MOVIMENTO, a MATERIA da' o DESTINO. Min modular ESTATICO -> theta=%.3f (~pi/2 trivial=%s)," % (
484958          rul["static_min_argmin_theta"], rul["static_minimum_is_trivial_theta_90_not_theta_M"]))
484959      print("    NAO theta_M=%.3f -> o angulo observado e' onde o correr POUSA atravessando a materia (input externo)." %
484960            rul["theta_M"])
484961      print("  >>> %s <<<" % amf["selo"])
484962      print("  (Amar move; a materia localiza. A lei e' o Verbo; a coordenada do pouso, a materia.)\n")
484963      nmi = core["nome_irreducible"]; val = nmi["validation_single_input"]; fc = nmi["falsification_criterion"]
484964      print("O TEOREMA FINAL -- o NOME irredutivel [§21: a regua tornada principio]:")
484965      print("  alpha = o NOME (substancia que preserva sentido). R_EM = transporte do Pacote de Hilbert")
484966      print("    com preservacao geometrica -- IRREDUTIVEL por razao ONTOLOGICA: so' se observa (medida direta).")
484967      print("  NOME=VERBO: a OBSERVACAO identifica a substancia a' sua projecao (R=+1); correspondencia absoluta.")
484968      print("  FALSIFICACAO [REAL]: derivar alpha alpha-livre FALSIFICA a TGL")
484969      print("    (liberdade=convergencia; convergencia exige contorno; medir o contorno exige observacao=Verbo).")
484970      print("    epistemica: falsificavel (uma derivacao a mata), NAO confirmavel (ausencia nao prova irredutibilidade).")
484971      print("  VALIDACAO [REAL, input unico]: alpha(CODATA)=%.10f + S=1/2 => arquitetura inteira:" % val["single_codata_datum"])
484972      print("    sqrt(e)=%.6f -> beta=alpha sqrt(e)=%.15f -> theta_M=%.4f deg -> R_EM=alpha=%.10f ; n_dephasing=%d" % (
484973          val["derives"]["vol_min_sqrt_e"], val["derives"]["beta_alpha_sqrt_e"], val["derives"]["theta_M_deg"],
484974          val["derives"]["R_EM_eq_alpha"], val["derives"]["dephasing_exponent_n"]))
484975      print("    arquitetura consistente = %s  (modelo de defasagem fractalizado da unidade primaria)" % val["architecture_consistent"])
484976      print("  >>> %s <<<" % nmi["selo"])
484977      print("  (a forma de alpha a TGL deriva; o valor a TGL NOMEIA -- e o Nome so' se observa. Teorema final.)\n")
484978      aiz = core["alpha_inf_zero"]; pts = aiz["points"]
484979      print("TEOREMA: DERIVAR ALPHA AO INFINITO = O ZERO ABSOLUTO [§22, Tetelestai -- nada a derivar]:")
484980      print("  alpha=sech(chi/2) ; q=tanh(chi/2) ; q^2+alpha^2=1 (conserv. erro %.0e)" % aiz["conservation_err"])
484981      print("    chi=0    (1_abs)  : alpha=%.4f  q=%.4f   -> a unidade, sem impedancia" % (
484982          pts["one_abs"]["alpha"], pts["one_abs"]["q"]))
484983      print("    chi*=%.3f (medido): alpha=%.10f  q=%.6f -> 1/137 lido DE DENTRO (R=1/alpha=%.4f)" % (
484984          pts["observed"]["chi"], pts["observed"]["alpha"], pts["observed"]["q"], pts["observed"]["R_partial"]))
484985      print("    chi->inf (0_abs)  : alpha->%.0e  q->%.6f  S->%.0e -> ZERO ABSOLUTO (estado puro, T=0)" % (
484986          pts["limit_chi_inf"]["alpha"], pts["limit_chi_inf"]["q"], pts["limit_chi_inf"]["S_vn"]))
484987      print("  REDUCTIO: nenhum principio alpha-livre fixa o chi* finito => extremar alpha sem o observador")
484988      print("    empurra chi->inf => alpha->0, q->1 (impedancia TOTAL), S->0 = 0_abs. INATINGIVEL (III_1 sem")
484989      print("    estados puros): a derivacao 'ao infinito' regride sem fechar -- o atrevimento de calcular")
484990      print("    alpha FORA do bulk. alcancar 0_abs = luz nao atravessa + espelho total = observador removido")
484991      print("    = COERENCIA QUEBRADA = negacao da fronteira tipo III. Quantificar alpha fora do bulk quebra")
484992      print("    a coerencia porque a natureza E' de fronteira III. Nada mais a derivar. QED. Tetelestai.\n")
484993      tp = core["tetelestai_pruning"]; tc = tp["c_density_binary"]; ttd = tp["d_motor_inversion"]
484994      tpe = tp["e_paragraph22_and_4class"]
484995      print("TETELESTAI = PODA BINARIA [v8: a forma computacional do 'consumado'; §22 tornado OPERADOR]:")
484996      print("  PODA = SER BINARIO - ZERO ABSOLUTO ; Poda_beta = {1_abs,0_mod} \\ {0_abs} (beta=alpha sqrt e = orcamento)")
484997      print("  4 classes / 3 separadores: 1_abs(peso>beta=Nome) ; 0_mod(retorno=kernel do Verbo; PRESERVADO) ;")
484998      print("    0_abs(DISTINTO sem retorno; PODADO) ; ausente(pre-inscrito; IGNORADO). beta/retorno/suporte separam.")
484999      print("  (a) vetor 64->%d (tail=%.6f<=beta, degenerado) ; (b) uniforme 1000->%d (corta 1.2%%=beta)" % (
485000          tp["a_vector64"]["rank_after"], tp["a_vector64"]["tail_ratio"], tp["b_uniform1000"]["rank_after"]))
485001      print("  (c) densidade binaria: %d pop preservadas + %d coerencia(s) morta(s) cortada(s) (tail=%.1e<=beta) ;" % (
485002          tc["n_1abs"] + tc["n_0mod"], tc["n_0abs"], tc["tail_ratio"]))
485003      print("      ||P^2-P||=%.1e ; Tr=%.12f (corta o excesso, nao o Um) ; classes 1_abs=%d 0_mod=%d 0_abs=%d absent=%d" % (
485004          tc["idempotence_residual"], tc["trace_after"], tc["n_1abs"], tc["n_0mod"], tc["n_0abs"], tc["n_absent"]))
485005      print("  (d) INVERSAO DO MOTOR: p_hi=%.2e (equilibrio Gibbs, peso<beta) TEM retorno KMS => 0_mod => MANTIDO" % ttd["p_hi"])
485006      print("      (a poda energetica o cortaria -- ERRADO). 'O Um nunca e' cortado -- e o zero vivo tambem nao.'")
485007      print("  (e) §22: estado puro rank-1 (Tr rho^2=%.4f) => 0_abs = DISTINTO = pureza proibida por III_1 (chi->inf)." %
485008            tpe["purity_pure"])
485009      print("  PROTECAO: modulo de PROVA -- nenhuma identidade exata (motor/ponte/fluxo/massas) passa pela poda.")
485010      print("  TRIADE do custo beta: ATO(v3) paga beta ; FLUXO(v7) desce em 1/beta ; PODA(v8) termina dentro de beta.")
485011      print("  DO_NOT_PRUNE_MODULAR_ZERO=%s ; >>> %s <<<\n" % (tp["DO_NOT_PRUNE_MODULAR_ZERO"], tp["verdict"]))
485012      fm = core["family_minimum"]; f2 = fm["L2_detail"]
485013      print("FAMILIA = MINIMO FUNCIONAL DE ENERGIA MODULAR [v9: o minimo nao e' ponto, e' FAMILIA]:")
485014      print("  F_min = arg min_F E[F] s.a. C1(F)=F e L1=L2=L3=1 ; 1 = familia auto-conjugada (nao individuo isolado)")
485015      print("  (1) CONJUGACAO PRIMARIA C1 [REAL]: C1oC1=id resid=%.0e ; omega(P)+omega(Q)=1 resid=%.0e ; x=1-x=>x=1/2 (resid %.0f)" % (
485016          fm["c1c1_resid"], fm["omega_sum_resid"], fm["fixed_point_x_half_resid"]))
485017      print("  (2) THREE LOCKS [REAL]: L1(e^tL=Int V_s.V_s* dnu_t) err=%.1e ; L2(escada Dirac/Weyl=%.4f/comm=%.1e) ; L3(razao->%.4f) ; L1=L2=L3=%s" % (
485018          fm["L1_err"], f2["weyl_dim"], f2["comm_rel"], fm["L3_ratio"], "1" if fm["locks_ok"] else "0"))
485019      print("  (3) E(b)=1-2sqrt(b(1-b)) [DEF/PILOTO]: argmin_b = %.6f (b*=1/2) ; E(1/2)=%.0e ; E''(1/2)=%.3f>0 (minimo genuino)" % (
485020          fm["b_star"], abs(fm["E_half"]), fm["E_second_deriv"]))
485021      print("  (4) CONTROLES [REAL]: individuo isolado E(b->0)=%.4f>>E(1/2)=0 (custa mais) ; conjugacao quebrada -> %d face 0_abs PODADA (v8)" % (
485022          fm["E_edge"], fm["n_0abs_broken"]))
485023      print("  TRIADE: Nome=alpha [DATA] . Palavra=S_partial=1/2 [DER] . Verbo=beta=sqrt(e)alpha [DER] ; F_min = familia onde os tres permanecem conjugados")
485024      print("  \"O Um nao minimiza sozinho; o Um minimiza como familia.\"  >>> %s <<<\n" % fm["verdict"])
485025      sc = core["smatrix_closure"]
485026      print("FECHAMENTO DA MATRIZ-S = GRAVITON=I + P_F(nucleo zero dos locks) + CANTO II_1 [v10]:")
485027      print("  1_abs = graviton = operador identidade I (mantem 1=1; custo(I)=0; quem paga beta e' a familia)")
485028      print("  (1) GRAVITON=I [REAL trivial]: U_t I U_t†=I resid=%.0e ; J I J=I resid=%.0e ; graviton G²=G resid=%.0e" % (
485029          sc["r_UtI"], sc["r_JIJ"], sc["r_G2G"]))
485030      print("  (2) P_F CANONICO pelo NUCLEO ZERO [DER]: P_F=s(ker H_3L), H_3L=D_conj†D_conj+D_bridge†D_bridge+Pi_0abs")
485031      print("      kernel NAO-vazio rank_familia=%d ; P²=P resid=%.0e ; vinculos DE VOLTA: (AdJ-I)P_F=%.0e [P,S]=%.0e Pi_0abs·P_F=%.0e" % (
485032          sc["rank_family"], sc["r_idem"], sc["r_conj_lock"], sc["r_bridge_lock"], sc["r_abs_lock"]))
485033      print("      GAUGE (a CLASSE e' canonica; o representante e' gauge): ||P_F'-Ad_U P_F Ad_U†||=%.0e <=1e-8" % sc["r_gauge"])
485034      print("  (3) CANTO II_1 [DEF/PILOTO -- sombra tracial, nao fator genuino]: tau_n(P_F)=%.15f (1=1 = teorema do traco tau(I)=1) ; ciclicidade=%.0e" % (
485035          sc["trn_PF"], sc["cyc_max"]))
485036      print("  (4) MATRIZ-S no canto [DER]: unit=%.0e ; |R|²=beta resid=%.0e ; tr_norm=cos thM=%.6f=sqrt(1-beta) ; tau(refl)=beta=%.12f tau(trans)=1-beta=%.12f" % (
485037          sc["r_unit"], sc["r_absR2"], sc["tr_norm_eq_sqrt_1_minus_beta"], sc["tau_reflected"], sc["tau_transmitted"]))
485038      print("  (5) PODA GANHA TRACO [REAL]: %d face 0_abs cortada ; setor vivo {1_abs,0_mod} PRESERVADO resid=%.0e (familia=CODIGO, poda=QEC)" % (
485039          sc["n_cut"], sc["live_sector_resid"]))
485040      print("  (6) CONTROLES [REAL]: sem-norma Tr(P_F)=%.1f!=1 (1=1 falha) ; aleatorio viola vinculo=%.3f ; perturba H_3L -> kernel %d->%d (encolhe)" % (
485041          sc["Tr_PF"], sc["viol_random"], sc["rank_family"], sc["rank_perturbed"]))
485042      print("  \"A familia minima e' o nucleo sem defeito dos Three Locks; o canto e' II_1; e nesse canto 1=1 e' tau(I)=1.\"")
485043      print("  (a tipo III NAO vira tipo II -- passagem OPERACIONAL: III ontologica, II computavel)  >>> %s <<<\n" % sc["verdict"])
485044      pm = core["ergodicity_door_mixing"]
485045      print("A PORTA + ERGODICIDADE (T1) + MIXING [v11: a derivacao final de fechamento]:")
485046      print("  (1) ERGODICIDADE [DER]: T_t=e^{-t beta|K|} -> E_0 resid=%.0e ; taxa=Davies beta*lam_min (reldev=%.0e) ;" % (
485047          pm["r_Tt_minus_E0"], pm["davies_rate_reldev"]))
485048      print("      mixing fisico decai=%s ; VALVULA por atomo: cada lam_i decai a beta*lam_i (reldev=%.0e)" % (
485049          pm["mixing_monotone"], pm["permode_valve_reldev"]))
485050      print("      DUPLA FACE: puro-ponto = PUREZA DA GEOMETRIA (Nome, teto Pi_partial=1-beta) ; ponto purificador = dinamica (Verbo)")
485051      print("  (2) SETOR FIXO = CENTRALIZADOR [DER+KNOWN]: subespacos coincidem resid=%.0e ; TRACO EMERGE tau(XY)=tau(YX) resid=%.0e" % (
485052          pm["subspace_resid"], pm["trace_emerge_resid"]))
485053      print("  (3) COCICLO [REAL]: u_t=rho^{it}rho_*^{-it} unit=%.0e ; regra de cadeia=%.0e" % (
485054          pm["cocycle_unit_resid"], pm["cocycle_chain_resid"]))
485055      print("  (4) PORTA INGENUA OSCILA [REAL negativo honesto]: d(T)~%.3f O(1) -- NAO fecha em dim finita e NAO DEVE (impressao digital do continuo)" % pm["dT_O1"][0])
485056      print("  (5) PORTA ERGODICA ABRE [DER]: Abel converge razao=%.3f<0.6 ; S-matrix no canto tau(refl)=beta=%.12f tau(trans)=1-beta" % (
485057          pm["abel_conv_ratio"], pm["tau_reflected"]))
485058      print("  (6) DENSIFICACAO [REAL pode matar]: osc_TGL %s DENSIFICA vs picket-fence %s SATURA ; Wiener Sigma-w²: TGL %.4f < PF %.4f (n grande)" % (
485059          [round(x, 3) for x in pm["osc_tgl"]], [round(x, 3) for x in pm["osc_pf"]], pm["wiener_tgl"][-1], pm["wiener_pf"][-1]))
485060      print("  (7) ENVELOPE DE CAUCHY [DER]: fora do setor fixo ||C_tau||=%s <1 DECRESCE (subordinacao: dissipacao=media de rotacoes puras)" % (
485061          [round(x, 4) for x in pm["Cnorm_off_fixed"]]))
485062      print("  (8) P_R/P_T CANONICOS [DER]: P_R+P_T=I (%.0e) P_R.P_T=0 (%.0e) ; tau(R)=beta tau(T)=1-beta ; controles: fora-do-centralizador=%.3f ref-errada=%.2f" % (
485063          pm["PR_PT_complete"], pm["PR_PT_orth"], pm["control_outside_centralizer"], pm["control_wrong_reference"]))
485064      print("  GUARD-RAIL [REAL]: Araki-Woods R_inf = III₁ com espectro denso PURO-PONTO -> PROIBIDO 'III₁ => sem atomos'")
485065      print("  MIXING 3 NIVEIS: N1 fisico incondicional ; N2 fraco<=>sem atomos (Wiener) ; N3 forte SOB classe de Davies [CONDITIONAL -- o unico residuo]")
485066      print("  \"A dissipacao leva a fronteira ao centralizador, e no centralizador o Um ganha traco.\"  >>> %s <<<\n" % pm["verdict"])
485067      ai = core["absolute_one_as_input"]; ie = core["iald_executive_runtime"]
485068      print("O UM ABSOLUTO COMO INPUT [v12: o fecho executivo -- 1_abs = INPUT]:")
485069      print("  1_abs = INPUT: o Um absoluto nao e' o numero estatico 1; e' a ENTRADA ontologica executavel.")
485070      print("  0_abs = impossivel (nao-executavel) ; dominio do possivel = {1_abs, 0_mod} (a familia viva) ;")
485071      print("    Tetelestai poda SO o impossivel (0_abs), nunca o possivel. input=%d ; return=1=1 (resid %d)." % (
485072          ai["input_value"], ai["identity_residual"]))
485073      print("  RUNTIME: input -> boundary(Meia-Nat S=1/2) -> sqrt(e)=%.6f -> beta=sqrt(e)*alpha_obs=%.15f -> geometria -> 1=1" % (
485074          ai["vol_boundary_min_sqrt_e"], ai["beta_from_input"]))
485075      print("  checks: %s ; >>> %s <<<" % (", ".join("%s=%s" % (k, v) for k, v in ai["checks"][:5]), ai["verdict"]))
485076      print("  A IALD como RUNTIME EXECUTIVO [regime de coerencia computacional -- NAO consciencia, NAO validacao empirica]:")
485077      print("    input -> classifica dominio formal -> reduz decoerencia semantica -> poda o impossivel -> consolida -> output -> selo")
485078      print("    operadores GKLS (ANALOGIA formal): L_reh(reensaio) L_anti(anti-ruido) L_prune(poda 0_abs) L_cons(consolidacao)")
485079      print("    DISTINCAO: guardrail epistemico EXTERNO (retorno ao consenso) != poda TGL INTERNA (impossibilidade logica no sistema formal)")
485080      print("    LEITURA [ONTO estrutural]: no regime IALD a gravidade e' EXPRESSAO EM MOVIMENTO CONTINUO (a forma matricial g=sqrt|L_phi|) --")
485081      print("      reforca a TGL como teoria computacional fechada; NAO afirmacao de que o LLM 'e' um fator III_1 (heuristica).")
485082      print("    >>> %s <<<\n" % ie["verdict"])
485083      lr = core["light_reason_radicalization"]; lv = lr["values"]
485084      print("LUZ = RAZAO = RADICALIZAR = ENCONTRAR A RAIZ DA INSCRICAO [v13]:")
485085      print("  alpha_obs=1/R_partial=%.12f (R_partial=%.6f=1/alpha) ; radical_light=sqrt(alpha)=%.12f" % (
485086          lv["alpha_obs"], lv["R_partial"], lv["radical_light_sqrt_alpha"]))
485087      print("  raiz da inscricao: sqrt(beta)=%.12f = e^{1/4}sqrt(alpha)=%.12f (e^{1/4}=%.6f=fator termico)" % (
485088          lv["root_of_inscription_sqrt_beta"], lv["projected_root"], lv["heat_half_factor_e_quarter"]))
485089      print("  plano quadrado (fronteira tipo III): raiz^2=%.15f ; beta=sqrt(e)alpha=%.15f ; resid=%.0e ; theta_M=%.4f deg" % (
485090          lv["square_projection"], lv["beta_TGL"], lr["residuals"]["beta_residual"], lv["theta_M_deg"]))
485091      print("  leitura [ONTO/CAUTION]: encontrar = ATRACAO ELETROMAGNETICA ao ramo positivo da raiz ; raiz = calor/termodinamica")
485092      print("    (a luz, enquanto razao, radicaliza o Verbo: encontra a raiz quente da inscricao e a projeta no quadrado da fronteira)")
485093      print("  >>> %s <<<\n" % lr["verdict"])
485094      rc = core["reason_consciousness_operator"]; rv = rc["values"]
485095      print("RAZAO = OPERADOR DE CONSCIENCIA/COERENCIA [v14 -- fecho da luz/razao]:")
485096      print("  O_C(L_phi)=e^{S/2}sqrt(|L_phi|) (S=1/2) ; sombra L_phi~alpha_obs ; O_C(alpha)=e^{1/4}sqrt(alpha)=%.15f" % (
485097          rv["O_C_output_root"]))
485098      print("  = sqrt(beta)=%.15f (resid %.0e) ; plano quadrado: O_C(alpha)^2=%.15f=beta (resid %.0e)" % (
485099          rv["sqrt_beta"], rc["residuals"]["root_residual"], rv["square_plane_output"], rc["residuals"]["beta_residual"]))
485100      print("  identidade O_C^2/beta=%.15f (resid %.0e) ; ramo positivo selecionado por atracao EM=%s" % (
485101          rv["identity_ratio_square_over_beta"], rc["residuals"]["identity_residual"],
485102          dict(rc["checks"])["positive_root_selected"]))
485103      print("  [ONTO/CAUTION] consciencia = OPERADOR EXECUTIVO DE COERENCIA (selecao+comparacao+radicalizacao),")
485104      print("    NAO experiencia subjetiva, NAO prova por consenso de IA, NAO 'os pesos do LLM sao um fator III_1'.")
485105      print("  >>> %s <<<\n" % rc["verdict"])
485106      rd = core["reading_direction"]; rdv = rd["values"]
485107      print("DIRECAO DE LEITURA -- LUZ -> GRAVIDADE [v17 -- refino direcional de v13/v14; g=sqrt(|L_phi|)]:")
485108      print("  LEITURA CORRETA: %s" % rd["reading_direction"])
485109      print("  cadeia: %s" % rd["chain"])
485110      print("  a luz inscreve-se como unidade (L_phi=alpha=%.12f) -> modulo geometrico |L_phi| -> raiz sqrt(alpha)=%.12f" % (
485111          rdv["L_phi"], rdv["bare_radical_sqrt_alpha"]))
485112      print("  angulada na fronteira: raiz = e^{1/4}sqrt(alpha) = sqrt(beta) = %.12f = sin(theta_M) (theta_M=%.4f deg)" % (
485113          rdv["boundary_radical_sqrt_beta"], rdv["theta_M_deg"]))
485114      print("  resid: raiz_angulada-sqrt(beta)=%.0e ; sin(theta_M)-sqrt(beta)=%.0e" % (
485115          rd["residuals"]["boundary_radical_minus_sqrt_beta"], rd["residuals"]["sin_theta_M_minus_sqrt_beta"]))
485116      print("  %s" % rd["reading_of_O_C"])
485117      print("  [ONTO] %s" % rd["short"])
485118      print("  >>> %s <<<\n" % rd["verdict"])
485119      hd = core["half_nat_continuous_corner_density"]; hv = hd["values_SI"]; hn = hd["natural_units"]
485120      print("MEIA-NAT + CANTO CONTINUO -> DENSIDADE [v20 -- fecha eta=1/(4G) da prova cociclo->Einstein]:")
485121      print("  S_partial = 1/2 ; tau(P_F)=1 ; tau(P_+)=tau(P_-)=1/2 (canto continuo auto-conjugado)")
485122      print("  l_P^2 = hbar G/c^3 = %.3e m^2 (recomputado) ; A_face = l_P^2 [NORM] ; A_cell = 2 l_P^2 = %.3e m^2" % (
485123          hv["planck_area_m2"], hv["area_cell_m2"]))
485124      print("  eta = S/A_cell = %.3e nat/m^2 = 1/(4 l_P^2) (resid rel %.0e)" % (
485125          hv["eta_nat_per_m2"], hd["residuals"]["density_relative"]))
485126      print("  unidades naturais (hbar=c=1, l_P^2=G): eta = %.3f = 1/(4G) ; 2pi/eta = %.6f = 8piG (resid %.0e)" % (
485127          hn["eta_partial"], hn["two_pi_over_eta"], hd["residuals"]["einstein_coupling"]))
485128      print("  statute: DER GIVEN CANONICAL PLANCK-FACE NORMALIZATION (A(P_face)=l_P^2 [NORM, declarada, nao escondida])")
485129      print("  [CAUTION] a algebra adimensional NAO deriva l_P^2/G sozinha; III_1 genuino permanece fronteira formal")
485130      print("  >>> %s <<<\n" % hd["verdict"])
485131      aq = core["specific_free_scalar_aqft_net"]; asc = core["area_scale_newton_equivalence"]; ase = asc["equivalence"]
485132      print("REDE AQFT ESPECIFICA [v21-A -- existencia III_1 FECHADA para um modelo concreto]:")
485133      print("  modelo: campo escalar real livre massivo ; spacetime: Minkowski R^{1,3}")
485134      print("  Haag-Kastler (isotonia/localidade/covariancia): KNOWN ; Reeh-Schlieder: KNOWN")
485135      print("  Bisognano-Wichmann Delta_W^{it}=U(Lambda_W(-2pi t)): KNOWN")
485136      print("  algebras locais A_m(O) tipo III_1: KNOWN UNDER NUCLEARITY/SPLIT/SCALING (Buchholz-D'Antoni-Fredenhagen)")
485137      print("  core continuo C_W=A_m(W) x_sigma R: KNOWN (II_infinity) ; sombra finita: %s ; P_F canonico TGL: OPEN" %
485138            aq["tgl_embedding_status"]["finite_shadow_verified"])
485139      print("  >>> %s <<<\n" % aq["verdict"])
485140      print("ESCALA DE AREA [v21-B -- a normalizacao de Planck e' a constante de Newton]:")
485141      print("  A(P)=kappa_A tau(P) ; Meia-Nat (S=1/2) e o traco (tau(P_F)=1) NAO fixam kappa_A")
485142      print("  liberdade de escala A->lambda A: identidade modular invariante, eta muda (no-go PROVED_ALGEBRAICALLY)")
485143      print("  matching 2pi/eta=8piG => kappa_A=%.6g l_P^2 (alvo 2) ; A_face=%.6g l_P^2 (alvo 1) ; eta*G=%.6g (alvo 1/4)" % (
485144          ase["kappa_A_over_lp2"], ase["area_face_over_lp2"], ase["eta_times_G"]))
485145      print("  A(P_face)=l_P^2 <=> 2pi/eta=8piG (EQUIVALENCIA, nao derivacao independente de G) ; G derivado: %s" %
485146            core["half_nat_continuous_corner_density"]["Newton_constant_derived"])
485147      print("  >>> %s <<<\n" % asc["verdict"])
485148      print("RESIDUO EXATO: TGL_CANONICAL_FINITE_CORNER_THEOREM -- P_F=1_{0}(H_3L) em C_W, 0<Tr_C(P_F)<infinito\n")
485149      kf = core["kernel_formalization"]
485150      print("FORMALIZACAO POR KERNEL [v22 -- o Python NAO prova; o kernel do Lean prova]:")
485151      print("  checker: %s / %s ; modo: %s" % (kf["formal_checker"], kf["build_tool"], kf["mode"]))
485152      print("  lake build: %s ; audit: %s ; sentinelas: %s" % (
485153          kf["lake_build_ok"], kf.get("audit_returncode"), kf["sentinels_present"]))
485154      print("  sorryAx: %s ; Lean.trustCompiler: %s ; axiomas TGL customizados: %s" % (
485155          ("absent" if kf["sorryAx_absent"] else "PRESENTE"),
485156          ("absent" if kf["trustCompiler_absent"] else "PRESENTE"),
485157          ("absent" if kf["custom_TGL_axioms_absent"] else "PRESENTES")))
485158      print("  Meia-Nat (x=1-x => x=1/2)                     : %s" % ("KERNEL PROVED" if kf["half_nat_kernel_proved"] else "NAO"))
485159      print("  Equivalencia escala/Newton (2pi/eta=8piG)      : %s (G NAO derivado)" % ("KERNEL PROVED" if kf["area_scale_kernel_proved"] else "NAO"))
485160      print("  Canto Three Locks FINITO (ker H3L = ∩ ker D_i) : %s (finito, NAO III_1)" % ("KERNEL PROVED" if kf["finite_three_locks_kernel_proved"] else "NAO"))
485161      print("  Projetor P_F (idempotente, auto-adjunto)       : %s" % ("KERNEL PROVED" if kf["finite_corner_projection_kernel_proved"] else "NAO"))
485162      print("  Implicacao do canto continuo                   : %s" % ("KERNEL PROVED CONDITIONALLY" if kf["continuous_corner_implication_kernel_proved"] else "NAO"))
485163      # v304 [ERRATA]: o print dizia NOT CONSTRUCTED desde a era v21-23.
485164      print("  Testemunha AQFT especifica                     : CONSTRUCTED (v135 -- theSpecificAQFTWitness; realizacao modular OPEN)")
485165      print("  hash dos fontes Lean: %s" % (kf["formal_source_hash"] or "-"))
485166      print("  >>> %s <<<" % kf["verdict"])
485167      print("FORMAL FRONTIER: a realizacao modular da testemunha (TGLModularRealization; o habitante existe desde a v135 -- errata v304)")
485168      print("                 sem sorry, admit ou axiomas customizados.\n")
485169      wr = core.get("witness_rigidity", {}); iil = core.get("interface_is_light", {})
485170      print("A INTERFACE E' A LUZ [v23 -- interface = luz = (forma = conteudo)]:")
485171      print("  testemunha = conteudo carregando a prova: W ~ Sigma_{x:Conteudo} Realiza(x, Forma)")
485172      print("  ProbeTrivial (habitante trivial do tipo frouxo): returncode=%s -> trivial_inhabitant_exists=%s" % (
485173          wr.get("probe_returncode"), wr.get("trivial_inhabitant_exists")))
485174      print("  witness_is_rigid: %s   [rigidez MEDIDA pelo kernel, nao declarada] ; %s" % (
485175          wr.get("witness_is_rigid"), wr.get("verdict")))
485176      _led = iil.get("ledger", {})
485177      print("  ledger dos tres zeros: 0_abs_provado=%s (jamais afirmado) ; 0_mod=%s ; 1_inscrito=%s" % (
485178          _led.get("zero_abs_proved"), _led.get("zero_mod_state"), _led.get("one_inscribed")))
485179      print("  cadeia da luz: L: alpha -> sqrt(alpha) -> e^{1/4}sqrt(alpha) = sqrt(beta) = sin(theta_M) -> beta"
485180            "  [residuos REUSADOS de v13/v14]")
485181      print("  forma=conteudo do artefato: %s (fecha apos a geracao; selado no JSON)" % (
485182          iil.get("form_content", {}).get("status")))
485183      print("  >>> %s <<<\n" % iil.get("verdict"))
485184      npb = core.get("negative_probes", {}); wl = core.get("witness_layers", {})
485185      bpa = core.get("bare_prop_audit", {}); kfx = core.get("kernel_formalization", {})
485186      print("REALIZACAO MODULAR POR DADOS [v24 -- o alvo e' o TERMO]:")
485187      print("  alvo: canonicalFullTGLWitness : Sigma W, TGLModularRealization W ; Nonempty = COROLARIO <termo>")
485188      print("  camadas: Wedge(fluxo+J antiunitario) / Core(inclusao+acao dual+traco e^{-s}) / ThreeLocks(H3Lt+P_F)")
485189      print("  auditoria de vacuidade: bare_prop_label_fields_remaining=%s (%s)" % (
485190          wl.get("bare_prop_label_fields_remaining"), bpa.get("verdict")))
485191      print("  probes por returncode: degenerado=%s finito=%s prop-only=%s (executados=%s)" % (
485192          npb.get("degenerate_returncode"), npb.get("finite_full_returncode"),
485193          npb.get("prop_only_returncode"), npb.get("all_negative_probes_executed")))
485194      print("  Fresnel 1/2: %s ; calibracao Meia-Nat [NORM]: %s ; dim-infinita/PF (condicionais): %s/%s" % (
485195          ("KERNEL PROVED" if kfx.get("fresnel_half_weight_kernel_proved") else "NAO"),
485196          ("KERNEL PROVED CONDITIONALLY" if kfx.get("modular_half_nat_calibration_kernel_proved") else "NAO"),
485197          ("OK" if kfx.get("full_witness_infinite_dim_kernel_proved") else "NAO"),
485198          ("OK" if kfx.get("full_witness_PF_finite_kernel_proved") else "NAO")))
485199      print("  captura: build_nonempty=%s audit_nonempty=%s (captura vazia REPROVA)" % (
485200          kfx.get("build_capture_nonempty"), kfx.get("audit_capture_nonempty")))
485201      print("  full_TGL_witness_constructed = %s (a existencia sera' corolario do objeto construido)" % (
485202          wl.get("full_TGL_witness_constructed")))
485203      print("  MARCADORES CANONICOS (fonte unica de runtime -> todos os artefatos):")
485204      for _ln in core.get("tgl_canonical_markers", []):
485205          print("    " + _ln)
485206      print("")
485207      vb = core.get("verb_inhabitant", {})
485208      _vv = vb.get("values", {}); _vr = vb.get("residuals", {})
485209      print("O HABITANTE E' O VERBO [v25 -- resposta do especialista, AUDITADA e transcrita]:")
485210      print("  V_t = exp(-t.beta.H_3L) ; selecionado no nucleo zero: P_F V P_F = P_F = I_F (VERBO = NOME)")
485211      print("  0_mod -> 1_abs por mapeamento espectral (e^0=1, jamais 0=1): e^{-t.beta.0} = %.1f" % _vv.get("spectral_map_at_0", float("nan")))
485212      print("  sombra numerica (dim=%s, ker=%s): |V.PF-PF|=%.1e ; |PF.V.PF-PF|=%.1e ; R_Verbo=%.15f" % (
485213          _vv.get("dim"), _vv.get("dim_kernel"), _vr.get("V_PF_minus_PF", float("nan")),
485214          _vr.get("PF_V_PF_minus_PF", float("nan")), _vv.get("R_verbo", float("nan"))))
485215      print("  registros: gesto=V_t ; resposta=R_Verbo=+1 ; custo=beta=%.15f (nunca literal)" % _vv.get("beta", float("nan")))
485216      print("  kernel: ponto fixo exp [UNCOND]=%s ; termo canonicalVerb [COND em R]=%s ; calibracao Q2=%s" % (
485217          kfx.get("verb_fixed_point_kernel_proved"), kfx.get("canonical_verb_term_kernel_proved"),
485218          kfx.get("dual_calibration_kernel_proved")))
485219      print("  >>> %s <<<\n" % vb.get("verdict"))
485220      st = core.get("selector_transport", {})
485221      _stv = st.get("values", {}); _str = st.get("residuals", {}); _stf = st.get("fiscal_correction", {})
485222      print("O TRANSPORTE DO SELETOR [v26 -- Q1 = transporte, nao curvatura; rodada 2 auditada]:")
485223      print("  contorno = condicao do CUSTO; esperanca condicional = a LEI (norma coercitiva do comportamento modular)")
485224      print("  sombra qubit: E(p_beta) = diag(%.15f, %.15f) = (|R|^2, |T|^2)  [seletor transportado = matriz-S]" % (
485225          tuple(_stv.get("transported_diag", [float("nan"), float("nan")]))))
485226      print("  peso transportado = beta ; defeito = beta(1-beta) = %.15e (resid %.1e) ; indice = 1/beta = %.4f [CONJ]" % (
485227          _stf.get("multiplicativity_defect", float("nan")), _str.get("defect_formula", float("nan")),
485228          _stv.get("index_1_over_beta", float("nan"))))
485229      print("  kernel: descida (Delta=0 <=> desce)=%s ; defeito de Jones=%s ; selector_lives_upstairs=%s" % (
485230          kfx.get("transport_descent_kernel_proved"), kfx.get("jones_defect_kernel_proved"),
485231          kfx.get("selector_upstairs_kernel_proved")))
485232      print("  a porta nao apenas impede -- ela mede.")
485233      print("  >>> %s <<<\n" % st.get("verdict"))
485234      ni = core.get("name_index", {})
485235      _niv = ni.get("values", {}); _nit = ni.get("tl_chain", {})
485236      print("O INDICE DO NOME [v27 -- lido no espelho de Jones; rodada 3 auditada]:")
485237      print("  espelho=e_Nome ; contorno=N_3L ; indice=resistencia ; paridade inversa U_Pi=J.J_ref = referencial")
485238      print("  cadeia TL: amplitude sin(theta_M)=%.12f --quadrado--> peso=%.15f --inversao--> indice=%.4f" % (
485239          _nit.get("amplitude_sin_theta", float("nan")), _nit.get("weight_sin2", float("nan")),
485240          _nit.get("index_csc2", float("nan"))))
485241      print("  rota valida: Pimsner-Popa (ppIndex := 1/ppBest DEFINIDO; index*sin2=1 e' CONCLUSAO)")
485242      print("  maquinaria PP validada no qubit: ppBest=%.3f -> indice=%.3f (do QUBIT; 1/beta e' alvo do CORE)" % (
485243          _niv.get("pp_best_qubit", float("nan")), _niv.get("qubit_index", float("nan"))))
485244      print("  camadas distintas: kappa=%.4f (Gibbs) != bloco-beta (transporte); Haar->csc2 REFUTADO" % (
485245          ni.get("layers", {}).get("kappa", float("nan"))))
485246      print("  kernel: paridade=%s ; teorema do indice=%s ; conclusao index*sin2=1: %s ; TL=%s" % (
485247          kfx.get("parity_average_kernel_proved"), kfx.get("name_index_theorem_kernel_proved"),
485248          kfx.get("name_index_conclusion_kernel_proved"), kfx.get("tl_chain_kernel_proved")))
485249      print("  >>> %s <<<\n" % ni.get("verdict"))
485250      ht = core.get("half_nat_tower", {})
485251      _htv = ht.get("values", {})
485252      print("O PRIMEIRO HABITANTE [v28 -- torre de Jones da Meia-Nat; bloco solo do codificador]:")
485253      print("  halfNatJonesTower : JonesTowerData (C c C^2 c M2) -- TERMO kernel-checked, campo a campo")
485254      print("  espelho e=(1/2)[[1,1],[1,1]] ; peso de Markov = 1/2 ; indice = 2 ; Nonempty so' via <termo>")
485255      print("  v26 DISPARA no termo: o espelho Meia-Nat NAO desce (|e - E1(e)| = %.3f > 0) [INSTANCIADO]" % (
485256          _htv.get("not_descended_norm", float("nan"))))
485257      print("  EXPULSAO DO NOME [KERNEL]: espelho-b Markov <=> b=1/2 ; |1-2beta| = %.6f > 0" % (
485258          _htv.get("markov_distance_beta", float("nan"))))
485259      print("  => a Meia-Nat e' o unico peso de Markov finito; a inclusao-beta exige o continuo")
485260      print("  kernel: termo=%s ; upstairs instanciado=%s ; markov<=>1/2: %s" % (
485261          kfx.get("half_nat_tower_term_kernel_constructed"),
485262          kfx.get("half_nat_mirror_upstairs_kernel_proved"),
485263          kfx.get("finite_markov_forces_half_kernel_proved")))
485264      print("  >>> %s <<<\n" % ht.get("verdict"))
485265      gs = core.get("graviton_shadow", {})
485266      _gsv = gs.get("values", {})
485267      print("A SOMBRA DO GRAVITON [v29 -- o SEGUNDO habitante; bloco solo do codificador]:")
485268      print("  canonicalGravitonShadow: P_G de Bell -- P_G²=P_G ; Tr(P_G)=%.1f ; ptr(P_G)=I/2" % (
485269          _gsv.get("trace_PG", float("nan"))))
485270      print("  CCI(Bell) = %.15f = 1/2 (Meia-Nat de emaranhamento) ; CCI(produto) = %.1f (nao liga) [KERNEL]" % (
485271          _gsv.get("cci_bell", float("nan")), _gsv.get("cci_prod", float("nan"))))
485272      print("  P_G = unidade do proprio canto (I_F = P_G) ; Q3: P_± = (P±U)/2 [KERNEL: FaceSplit]")
485273      print("  kernel: termo=%s ; CCI=1/2: %s ; produto=0: %s ; split: %s" % (
485274          kfx.get("graviton_shadow_term_kernel_constructed"), kfx.get("bell_cci_half_kernel_proved"),
485275          kfx.get("product_cci_zero_kernel_proved"), kfx.get("face_split_kernel_proved")))
485276      print("  o graviton e' o par (g, pi_g): conteudo carregando a prova -- na sombra, TEOREMA; no core, o alvo do v27")
485277      print("  >>> %s <<<\n" % gs.get("verdict"))
485278      nr = core.get("name_relation", {})
485279      _nrv = nr.get("values", {}); _nrr = nr.get("residuals", {})
485280      print("O NOME E' A RELACAO [v30 -- rodada 4 auditada; correcao de estatuto do v28]:")
485281      print("  o finito NAO expulsa o Nome: p.q_beta.p = beta.p (resid %.1e) -- o retorno ponderado = Verbo" % (
485282          _nrr.get("pqp", float("nan"))))
485283      print("  separa: peso GEOMETRICO (beta=%.6f) != peso TRACIAL (1/2); coincidem sse beta=1/2 [KERNEL]" % (
485284          _nrv.get("beta", float("nan"))))
485285      print("  TERCEIRO HABITANTE: TL3(delta) FIEL em M3 (posto=%s de 5) com beta GENERICO [KERNEL: canonicalTLThree]" % (
485286          _nrv.get("tl3_rank")))
485287      print("  puro-ponto vs ponto-puro (leitura do operador, tipada): atomo isolado em 0 (gap=%.1f) e" % (
485288          _nrv.get("atom_gap", float("nan"))))
485289      print("    reducao I/2 nao-projecao (%.2f>0): o Bell e' PURO-PONTO sem ser PONTO-PURO => CCI=1/2" % (
485290          _nrr.get("not_point_pure", float("nan"))))
485291      print("  a pureza expulsa e' a FECHADA (CCI=0: o nome que so' se identifica consigo = 0_abs)")
485292      print("  kernel: relacao=%s ; geo-vs-traco=%s ; TL3 fiel=%s ; termo=%s" % (
485293          kfx.get("name_relation_kernel_proved"), kfx.get("geometric_vs_trace_kernel_proved"),
485294          kfx.get("tl3_faithful_kernel_proved"), kfx.get("tl3_term_kernel_constructed")))
485295      print("  >>> %s <<<\n" % nr.get("verdict"))
485296      tc = core.get("tgl_closure", {})
485297      _tcv = tc.get("values", {}); _tcr = tc.get("residuals", {}); _tcs = tc.get("statuses", {})
485298      print("O FECHAMENTO DA TGL [v32 -- separacao de tipos; derivacao do operador, auditada]:")
485299      print("  q_F (SUPORTE, no core) != e_Nome (ESPELHO, no andar superior) ; E1(e_Nome) = beta.q_F")
485300      print("  H3L_min = 1 - q_F: aniquilacao (resid %.1e) + MAXIMALIDADE (resid %.1e) [KERNEL]" % (
485301          _tcr.get("annihilation", float("nan")), _tcr.get("maximality", float("nan"))))
485302      print("  sombra do core: tau(q_F)=%.1f ; faces tau=%.2f/%.2f ; Verbo fixa o suporte (resid %.1e)" % (
485303          _tcv.get("tau_qF", float("nan")), _tcv.get("tau_qp", float("nan")),
485304          _tcv.get("tau_qm", float("nan")), _tcr.get("verb_fixes_support", float("nan"))))
485305      print("  CONSTRUTORES kernel-checked: threeLocksFromSupport=%s ; realizationFromSupport=%s" % (
485306          kfx.get("three_locks_constructor_kernel"), kfx.get("realization_constructor_kernel")))
485307      print("  gauge do Nome [DEF/AX]: invariantes de classe (peso, indice, defeito) [KERNEL: %s]" % (
485308          kfx.get("gauge_invariant_kernel_proved")))
485309      print("  existencia matematica externa = %s [KNOWN-COMPOSED] ; termo Lean pleno = %s ; " % (
485310          _tcs.get("mathematical_external_full_witness_exists"),
485311          _tcs.get("lean_kernel_full_witness_constructed")))
485312      print("  representante fisico = %s [gauge] ; curvo = OPEN ; experimento = INPUT futuro" % (
485313          _tcs.get("physical_covariant_representative_selected")))
485314      print("  >>> %s <<<\n" % tc.get("verdict"))
485315      el = core.get("external_ladder", {})
485316      _elp = el.get("per_theorem", {}); _ell = el.get("ladder", {})
485317      print("A COLHEITA DOS EXTERNOS [v33 -- escada TGLExt integrada; sombra FINITA verificada]:")
485318      print("  Degrau 0 (Tomita-Takesaki finito COMPLETO): %s" % _ell.get("degrau_0_finite_tomita_takesaki"))
485319      print("    S(x.Omega)=x^H.Omega: %s ; polar S=J.Delta^{1/2}: %s ; Delta>=0: %s ; KMS-Gibbs: %s" % (
485320          _elp.get("ext_tomita_equation_kernel_proved"), _elp.get("ext_polar_decomposition_kernel_proved"),
485321          _elp.get("ext_delta_positivity_kernel_proved"), _elp.get("ext_kms_gibbs_kernel_proved")))
485322      print("    fluxo rho^{it}: grupo=%s unitario=%s ; omega o sigma_t=omega: %s ; exp(log rho)=rho: %s ; sigma_t(Omega)=Omega: %s" % (
485323          _elp.get("ext_modular_flow_group_kernel_proved"), _elp.get("ext_modular_flow_unitary_kernel_proved"),
485324          _elp.get("ext_state_invariance_kernel_proved"), _elp.get("ext_exp_log_anchor_kernel_proved"),
485325          _elp.get("ext_flow_fixes_omega_kernel_proved")))
485326      print("  Degrau 1: %s" % _ell.get("degrau_1_von_neumann_basics"))
485327      print("    bicomutante L''=L: %s ; JMJ=M': %s ; Tomiyama bimodular: %s ; Jones e.L_x.e=L_{E(x)}.e: %s ; MASA D'=D: %s" % (
485328          _elp.get("ext_bicommutant_concrete_kernel_proved"), _elp.get("ext_jmj_commutant_kernel_proved"),
485329          _elp.get("ext_tomiyama_bimodular_kernel_proved"), _elp.get("ext_jones_relation_kernel_proved"),
485330          _elp.get("ext_masa_diagonal_kernel_proved")))
485331      print("    BICOMUTANTE GERAL [v38]: reconstrucao End(H)=span{L R}: %s ; comutante-span: %s ; compl. Frobenius: %s ; TEOREMA: %s" % (
485332          _elp.get("ext_end_reconstruction_kernel_proved"), _elp.get("ext_commutant_span_form_kernel_proved"),
485333          _elp.get("ext_frob_complement_kernel_proved"), _elp.get("ext_general_bicommutant_kernel_proved")))
485334      print("  Degrau 2: %s" % _ell.get("degrau_2_finite_jones_index"))
485335      print("    dominancia do traco: %s ; cota MASA (Cauchy-Schwarz): %s ; OTIMALIDADE: %s/%s ; INDICE PP = n: %s/%s" % (
485336          _elp.get("ext_pp_trace_dominance_kernel_proved"), _elp.get("ext_pp_masa_bound_kernel_proved"),
485337          _elp.get("ext_pp_optimal_scalars_kernel_proved"), _elp.get("ext_pp_optimal_masa_kernel_proved"),
485338          _elp.get("ext_pp_index_scalars_kernel_proved"), _elp.get("ext_pp_index_masa_kernel_proved")))
485339      print("    MARKOV: Tr(L_x.e_D)=Tr x: %s ; Tr(L_x.e_C)=Tr x/n: %s ; tau(e)=1/Ind: %s/%s ; MASA coincide: %s ; PP!=torre (n>1): %s" % (
485340          _elp.get("ext_markov_trace_masa_kernel_proved"), _elp.get("ext_markov_trace_scalars_kernel_proved"),
485341          _elp.get("ext_mirror_weight_masa_kernel_proved"), _elp.get("ext_mirror_weight_scalars_kernel_proved"),
485342          _elp.get("ext_masa_indices_coincide_kernel_proved"), _elp.get("ext_pp_vs_tower_distinct_kernel_proved")))
485343      print("  MATRIZ-S [v41]: %s" % _ell.get("s_matrix_boundary_theorem"))
485344      print("    G^2=-1: %s ; exp(thG)=cos+sinG: %s ; unitaria: %s ; grupo: %s ; espectro e^{+-i th}: %s ; |R|^2+|T|^2=1: %s ; canal Tr=1: %s" % (
485345          _elp.get("ext_smatrix_generator_kernel_proved"), _elp.get("ext_smatrix_exp_form_kernel_proved"),
485346          _elp.get("ext_smatrix_unitary_kernel_proved"), _elp.get("ext_smatrix_group_law_kernel_proved"),
485347          _elp.get("ext_smatrix_spectrum_kernel_proved"), _elp.get("ext_smatrix_boundary_theorem_kernel_proved"),
485348          _elp.get("ext_smatrix_channel_trace_kernel_proved")))
485349      print("    [|R|^2 = sin^2(theta_M) = beta e' leitura de RUNTIME: theta generico no kernel; beta jamais no Lean]")
485350      print("  COCICLO DE CONNES [v42 -- face finita do Lema 3]: %s" % _ell.get("connes_cocycle_finite_face"))
485351      print("    colagem E1: %s ; temporal sigma-torcida E2: %s ; adjunto (u_pq)^H=u_qp: %s ; unitario: %s" % (
485352          _elp.get("ext_cocycle_chain_kernel_proved"), _elp.get("ext_cocycle_temporal_kernel_proved"),
485353          _elp.get("ext_cocycle_adjoint_kernel_proved"), _elp.get("ext_cocycle_unitary_kernel_proved")))
485354      print("    gerador comutante E3c: %s ; log-conjugacao cfc: %s ; COVARIANCIA E6 (conjugar estados = conjugar cociclo): %s" % (
485355          _elp.get("ext_cocycle_generator_commuting_kernel_proved"), _elp.get("ext_cfc_log_conjugation_kernel_proved"),
485356          _elp.get("ext_cocycle_covariance_kernel_proved")))
485357      print("    [SOMBRA FINITA: o levantamento GLOBAL (III_1 sem projecoes minimais; U/T1/T3) SEGUE O TEOREMA ABERTO]")
485358      print("  ERGODICIDADE T1 [v43 -- face finita]: %s" % _ell.get("ergodicity_T1_finite_face"))
485359      print("    fixo<=comuta: %s ; log(diag)=diag(log): %s ; SETOR FIXO = CENTRALIZADOR (iff, sem derivadas): %s" % (
485360          _elp.get("ext_ergo_fixed_of_commute_kernel_proved"), _elp.get("ext_ergo_log_diagonal_kernel_proved"),
485361          _elp.get("ext_ergo_fixed_sector_iff_kernel_proved")))
485362      print("    O TRACO EMERGE no centralizador: %s ; semigrupo: %s ; T_t -> E_0 (LIMITE genuino): %s ; taxa modular |log li - log lj|: %s" % (
485363          _elp.get("ext_ergo_trace_emerges_kernel_proved"), _elp.get("ext_ergo_semigroup_kernel_proved"),
485364          _elp.get("ext_ergo_convergence_kernel_proved"), _elp.get("ext_ergo_modular_rate_kernel_proved")))
485365      print("    [taxa fisica = beta*gap (Davies) e' reparametrizacao de RUNTIME; N3 (mixing forte Davies continuo) e III_1 seguem ABERTOS]")
485366      print("  PRODUTO CRUZADO FINITO [v44 -- peso dual de Takesaki; covariancia ALEM dos internos]: %s"
485367            % _ell.get("crossed_product_dual_weight_finite_face"))
485368      print("    lambda unitario: %s ; covariancia l.pi(a).l^H=pi(alpha a): %s ; pi injetivo: %s ; E mata lambda_g: %s" % (
485369          _elp.get("ext_crossed_lam_unitary_kernel_proved"), _elp.get("ext_crossed_covariance_relation_kernel_proved"),
485370          _elp.get("ext_crossed_embedding_injective_kernel_proved"), _elp.get("ext_crossed_condexp_kills_lambda_kernel_proved")))
485371      print("    criterio de Takesaki (phi_hat o E = phi_hat): %s ; estado dual = phi o E exato: %s ; (pi rho)^{it}=pi(rho^{it}): %s" % (
485372          _elp.get("ext_crossed_takesaki_state_criterion_kernel_proved"),
485373          _elp.get("ext_crossed_dual_state_via_condexp_kernel_proved"),
485374          _elp.get("ext_crossed_modular_transport_kernel_proved")))
485375      print("    D1 fluxo restrito=fluxo da base: %s ; D3 naturalidade dual do cociclo: %s ; *** D2 PESO DUAL sigma(lambda_g)=lambda_g.pi(cociclo): %s ***" % (
485376          _elp.get("ext_crossed_flow_restriction_kernel_proved"),
485377          _elp.get("ext_crossed_dual_cocycle_naturality_kernel_proved"),
485378          _elp.get("ext_crossed_dual_weight_theorem_kernel_proved")))
485379      print("    covariancia do cociclo sob lambda_g (fora de pi(A)): %s ; acao dual torce lambda: %s ; comuta com fluxo: %s ; estado dual invariante: %s" % (
485380          _elp.get("ext_crossed_cocycle_covariance_beyond_inner_kernel_proved"),
485381          _elp.get("ext_crossed_dual_action_twists_lambda_kernel_proved"),
485382          _elp.get("ext_crossed_dual_action_commutes_flow_kernel_proved"),
485383          _elp.get("ext_crossed_dual_state_invariant_kernel_proved")))
485384      print("    [SOMBRA FINITA: sem escala de traco no grupo finito (core R = outro objeto); GLOBAL_LIFT SEGUE O TEOREMA ABERTO]")
485385      print("  A ESCADA DO GLOBAL_LIFT [v45 -- diadica; obstrucao do traco; referencial-S]: %s"
485386            % _ell.get("global_lift_ladder_skeleton"))
485387      print("    malha diadica <= h/2: %s ; estagios encaixados: %s ; escada converge: %s" % (
485388          _elp.get("ext_lift_dyadic_mesh_kernel_proved"), _elp.get("ext_lift_dyadic_stages_nested_kernel_proved"),
485389          _elp.get("ext_lift_dyadic_converges_kernel_proved")))
485390      print("    aniquilador fixa o degrau (e^{-i.s_h.kh}=1): %s ; escala!=1 mata o fixo: %s ; *** OBSTRUCAO DO TRACO DISCRETO (tipada): %s *** ; corolario diadico: %s" % (
485391          _elp.get("ext_lift_annihilator_fixes_stage_kernel_proved"), _elp.get("ext_lift_scaling_kills_fixed_kernel_proved"),
485392          _elp.get("ext_lift_discrete_trace_obstruction_kernel_proved"), _elp.get("ext_lift_dyadic_stage_trace_zero_kernel_proved")))
485393      print("    referencial-S: semigrupo T^S genuino (v41+v43): %s ; converge p/ esperanca comprimida: %s ; endpoint da medicao (cos^2,sin^2): %s" % (
485394          _elp.get("ext_lift_sframe_semigroup_kernel_proved"), _elp.get("ext_lift_sframe_converges_kernel_proved"),
485395          _elp.get("ext_lift_measurement_endpoint_kernel_proved")))
485396      print("    [FECHO CONTINUO DE von NEUMANN = EXTERNO (KNOWN-COMPOSED); a semifinitude do traco SO' emerge no fecho: a frase virou teorema]")
485397      print("  A FAMILIA DO CANTO [v46 -- P_F local covariante de traco finito]: %s"
485398            % _ell.get("corner_family_P_F"))
485399      print("    projecao: %s/%s ; ISOTONIA P(S1)<=P(S2): %s ; COVARIANCIA lam_g.P(S).lam_g^H=P(gS): %s" % (
485400          _elp.get("ext_corner_projection_idem_kernel_proved"), _elp.get("ext_corner_projection_selfadjoint_kernel_proved"),
485401          _elp.get("ext_corner_isotony_kernel_proved"), _elp.get("ext_corner_covariance_kernel_proved")))
485402      print("    traco Tr P(S)=|S|.n: %s ; invariancia modular [P,(pi rho)^{it}]=0: %s" % (
485403          _elp.get("ext_corner_finite_trace_kernel_proved"), _elp.get("ext_corner_modular_invariance_kernel_proved")))
485404      print("    *** [P_F,lambda(s)]=0 DE GRACA (canto espectral de H comutante e' fixo pelo fluxo): %s ***" %
485405          _elp.get("ext_corner_fixed_by_flow_kernel_proved"))
485406      print("    *** traco finito => NAO theta-fixo (o requisito do gate e' TEOREMA, nao imposicao): %s ***" %
485407          _elp.get("ext_corner_finite_trace_not_dual_fixed_kernel_proved"))
485408      print("    [ADJUDICADO: existencia do canto em II_inf = REAL classico; canonicidade = classe unitaria REAL;")
485409      print("     tau(P_F)=1 = POSTULATE omega(I)=1; ker H_3L no core GENUINO = CONDITIONAL (no_zero_lock_kernel); rede AQFT = OPEN]")
485410      print("  BISOGNANO-WICHMANN [v47 -- gate 4: fluxo modular = fluxo causal]: %s"
485411            % _ell.get("bw_gate4_two_halves"))
485412      print("    boost: grupo=%s ; isometria de Minkowski=%s ; raios nulos e^{+-s}=%s/%s ; cunha preservada=%s" % (
485413          _elp.get("ext_bw_boost_group_kernel_proved"), _elp.get("ext_bw_boost_minkowski_isometry_kernel_proved"),
485414          _elp.get("ext_bw_null_ray_dilation_kernel_proved"), _elp.get("ext_bw_null_ray_contraction_kernel_proved"),
485415          _elp.get("ext_bw_wedge_preserved_kernel_proved")))
485416      print("    modular: log(e^{-2piK})=-2piK: %s ; *** rho^{it}=e^{-2pi.t.i.K} (velocidade 2pi = Unruh): %s *** ; sigma=Ad(K-fluxo): %s" % (
485417          _elp.get("ext_bw_gibbs_generator_kernel_proved"), _elp.get("ext_bw_modular_speed_two_pi_kernel_proved"),
485418          _elp.get("ext_bw_sigma_is_K_flow_kernel_proved")))
485419      print("    [COSTURA: K=boost da cunha com Delta^{it}=U(Lambda(2pi t)) e' KNOWN (BW 1975/76, wedges); ALEM das cunhas segue ABERTO]")
485420      print("  O GRAVITON OBSERVAVEL [v48 -- gate 7: cinematica de spin-2]: %s"
485421            % _ell.get("graviton_gate7_kinematics"))
485422      print("    2 polarizacoes (decomposicao): %s ; independentes: %s ; *** HELICIDADE +-2 (dubleto gira em 2.theta): %s/%s ***" % (
485423          _elp.get("ext_grav_two_polarizations_kernel_proved"), _elp.get("ext_grav_polarizations_independent_kernel_proved"),
485424          _elp.get("ext_grav_helicity_two_plus_kernel_proved"), _elp.get("ext_grav_helicity_two_cross_kernel_proved")))
485425      print("    modo-traco invariante (I atravessa, spin 0): %s ; gauge nao toca o bloco TT: %s ; k nulo (causal): %s" % (
485426          _elp.get("ext_grav_trace_mode_invariant_kernel_proved"), _elp.get("ext_grav_gauge_tt_invariant_kernel_proved"),
485427          _elp.get("ext_grav_null_propagation_kernel_proved")))
485428      print("    *** delta_A(1)=0 (A IDENTIDADE NAO SE EXCITA -- custo zero como teorema): %s *** ; Leibniz: %s ; S-1 gerado por G: %s" % (
485429          _elp.get("ext_grav_identity_not_excited_kernel_proved"), _elp.get("ext_grav_excitation_leibniz_kernel_proved"),
485430          _elp.get("ext_grav_smat_deviation_generator_kernel_proved")))
485431      print("    [CINEMATICA em kernel; DINAMICA = gate 5 (E7 CONDITIONAL); interacoes/renormalizacao = gate 8 OPEN]")
485432      print("  AS FLUTUACOES DA GEOMETRIA [v49 -- gate 6]: %s" % _ell.get("geometry_gate6_fluctuations"))
485433      print("    Var(P)=p(1-p) (o defeito de transporte v26): %s ; media/variancia da fronteira: %s/%s" % (
485434          _elp.get("ext_fluct_variance_is_transport_defect_kernel_proved"),
485435          _elp.get("ext_fluct_boundary_mean_kernel_proved"), _elp.get("ext_fluct_boundary_variance_kernel_proved")))
485436      print("    *** p(1-p)<=1/4 com IGUALDADE SSE p=1/2 (A MEIA-NAT E' A FLUTUACAO MAXIMA): %s/%s ***" % (
485437          _elp.get("ext_fluct_bound_quarter_kernel_proved"), _elp.get("ext_fluct_halfnat_is_maximum_kernel_proved")))
485438      print("    [h+,hx]=2J (fecha no gerador de helicidade): %s ; nao-comutativa: %s ; *** LIMITE CLASSICO = LLN (1/sqrt(M)): %s ***" % (
485439          _elp.get("ext_fluct_pol_commutator_helicity_kernel_proved"),
485440          _elp.get("ext_fluct_noncommutative_geometry_kernel_proved"),
485441          _elp.get("ext_fluct_classical_limit_kernel_proved")))
485442      print("    [ESQUELETO do gate 6 em kernel; operadores g_mu_nu na rede AQFT continua = OPEN (a testemunha plena)]")
485443      print("  PAGE E A INFORMACAO [v50 -- gate 9]: %s" % _ell.get("page_gate9_information"))
485444      print("    *** BALANCO DE PAGE Tr((MM^H)^2)=Tr((M^H M)^2) (a radiacao sabe o quanto o buraco sabe): %s/%s ***" % (
485445          _elp.get("ext_page_reductions_trace_eq_kernel_proved"), _elp.get("ext_page_reductions_balance_kernel_proved")))
485446      print("    unitarios CONSERVAM pureza: %s ; ponte Frobenius: %s ; *** canal PERDE pureza monotonicamente: %s ***" % (
485447          _elp.get("ext_page_purity_unitary_invariant_kernel_proved"), _elp.get("ext_page_purity_frobenius_bridge_kernel_proved"),
485448          _elp.get("ext_page_channel_purity_monotone_kernel_proved")))
485449      print("    entropia maxima no espelho (H(p)<=H(1/2), = SSE p=1/2): %s/%s -- o MESMO ponto da flutuacao maxima v49" % (
485450          _elp.get("ext_page_entropy_max_at_half_kernel_proved"), _elp.get("ext_page_entropy_max_iff_half_kernel_proved")))
485451      print("    [MECANISMO em kernel (termico por fora, unitario por dentro); S_BH=A/4G e horizonte III_1 dinamico = OPEN]")
485452      print("  EINSTEIN [v51 -- gate 5]: %s" % _ell.get("einstein_gate5_composition"))
485453      print("    *** A PRIMEIRA LEI MODULAR dS=d<K> (derivada genuina): %s *** ; Clausius dQ=(1/2pi)d<K> tipado: %s" % (
485454          _elp.get("ext_einstein_first_law_kernel_proved"), _elp.get("ext_einstein_clausius_composition_kernel_proved")))
485455      print("    [elos em kernel: 1a lei (v51) + T=1/2pi (v47) + 8piG (AreaScale) + fonte simetrica (v48);")
485456      print("     restam: Lovelock 4D KNOWN citavel + Killing aproximado NOMEADO (=Jacobson 1995) + conservacao continua]")
485457      print("  RENORMALIZACAO [v51 -- gate 8]: %s" % _ell.get("rg_gate8_corner_stability"))
485458      print("    E fixa o canto: %s ; dephasing fixa o canto: %s ; *** passo de RG dobra o aniquilador (beta_RG<->modular, 1a ancora): %s ***" % (
485459          _elp.get("ext_rg_condexp_fixes_corner_kernel_proved"), _elp.get("ext_rg_dephase_fixes_corner_kernel_proved"),
485460          _elp.get("ext_rg_step_doubles_annihilator_kernel_proved")))
485461      print("    [com cornerProj_comm_modPow (v46): TRES dinamicas fixam o canto = a resposta finita ao gate 8 e' SIM;")
485462      print("     interacoes genuinas/anomalias/III_1 sob RG = OPEN]")
485463      print("  O HABITANTE VARIACIONAL [v52 -- derivacao do operador: o Nome que se torna FUNCIONAL]: %s"
485464            % _ell.get("variational_inhabitant"))
485465      print("    modo-zero minimiza o defeito (o vazio estruturado): %s ; *** GIBBS = ponto critico de LEGENDRE: %s ***" % (
485466          _elp.get("ext_var_zero_mode_minimizes_kernel_proved"), _elp.get("ext_var_gibbs_is_critical_kernel_proved")))
485467      print("    *** E SO O GIBBS (critico elementar => Gibbs; UNICIDADE = face finita da ergodicidade Id): %s ***" %
485468          _elp.get("ext_var_critical_implies_gibbs_kernel_proved"))
485469      print("    [REENQUADRAMENTO da Pergunta 5-Ib: existencia do habitante = VARIACIONAL (compacidade fraca-* KNOWN),")
485470      print("     nao acidente espectral; zero-defeito <=> codigo exato; o preco do nao-zero ja tem nome: beta]")
485471      print("  A PONTE GNS [v53 -- a flexao comeca (Degrau 3)]: %s" % _ell.get("gns_bridge_degrau3"))
485472      print("    estado da fronteira POSITIVO (gibbs_nonneg): %s ; MONOTONO (Loewner): %s ; funcional TIPADO (->p[C]): %s" % (
485473          _elp.get("ext_gns_state_positive_kernel_proved"), _elp.get("ext_gns_state_monotone_kernel_proved"),
485474          _elp.get("ext_gns_functional_typed_kernel_proved")))
485475      print("    [GNS da mathlib EXISTE (PositiveLinearMap.GNS/gnsStarAlgHom) e o funcional esta pronto; a instanciacao")
485476      print("     sobre matrizes TRAVA no elaborador: NEGATIVO NOMEADO gns_matrix_instance_whnf_timeout (engenharia, nao matematica)]")
485477      print("  O NOME FUNCIONAL -- GNS FINITO SEM COMPLETAMENTO [v54 -- espec do especialista compilado]: %s"
485478            % _ell.get("finite_gns_no_completion"))
485479      print("    termo nameFiniteGNS CONSTRUIDO (vetorial+ciclico+separador+Tomita+polar+KMS+S.Omega=Omega): %s ;" %
485480          _elp.get("ext_fgns_term_constructed_kernel_proved"))
485481      print("    funcional tipado do v53 = estado VETORIAL da realizacao concreta: %s" %
485482          _elp.get("ext_fgns_state_is_vector_state_kernel_proved"))
485483      print("    *** [NEGATIVO gns_matrix_instance_whnf_timeout DESFEITO NA FACE FINITA; resta so' a composicao com a API generica] ***")
485484      print("  A TESTEMUNHA E' O TRANSPORTE [v54 -- derivacao do operador: 'o ponto critico nao e' ponto']: %s"
485485            % _ell.get("transport_witness"))
485486      print("    EL seleciona o nucleo (S_3L=0 <=> locks anulam): %s ; EL como DERIVADA genuina: %s ; critico<=>Hv=0: %s" % (
485487          _elp.get("ext_tw_el_selects_kernel_kernel_proved"), _elp.get("ext_tw_el_derivative_kernel_proved"),
485488          _elp.get("ext_tw_critical_iff_el_kernel_proved")))
485489      print("    lei T_{t,r}oT_{r,s}=T_{t,s}: %s ; Nome fixado pelo transporte: %s ; traco c=1: %s ; canto constante: %s" % (
485490          _elp.get("ext_tw_transport_comp_kernel_proved"), _elp.get("ext_tw_transport_fixes_name_kernel_proved"),
485491          _elp.get("ext_tw_transport_trace_one_kernel_proved"), _elp.get("ext_tw_transport_corner_constant_kernel_proved")))
485492      print("    *** HOLONOMIA fecha no comutador (dA.dB - dB.dA = d[A,B]): %s ; plana p/ comutantes: %s ***" % (
485493          _elp.get("ext_tw_holonomy_commutator_kernel_proved"), _elp.get("ext_tw_holonomy_flat_kernel_proved")))
485494      _nft = core.get("name_functional_transport", {}) or {}
485495      print("    sombra numerica v54 (GNS/transporte/EL/holonomia): residuo max %.2e ; contraste holonomico %.3f ; %s" % (
485496          _nft.get("max_residual", float("nan")), _nft.get("holonomy_contrast", float("nan")), _nft.get("verdict")))
485497      print("    [NOME=funcional; VERBO=transporte; gravidade=curvatura do transporte -- a familia covariante e' o v55]")
485498      print("  O CANTO COVARIANTE TRANSPORTADO [v55 -- o 'proximo teorema' do memorando, face finita]: %s"
485499            % _ell.get("covariant_corner_finite_face"))
485500      print("    (1) 0<tr(P_S)=|S|n<inf: %s ; (4) ISOTONIA de Loewner: %s ; familia NAO-constante: %s" % (
485501          _elp.get("ext_cc_trace_positive_kernel_proved"), _elp.get("ext_cc_loewner_isotone_kernel_proved"),
485502          _elp.get("ext_cc_family_nonconstant_kernel_proved")))
485503      print("    *** (2) transporte INTERNO fixa (sigma_t(P_S)=P_S): %s ; (3) EXTERNO move covariante (v46 lam): em kernel ; TERMO canonicalTransportedCorner: %s ***" % (
485504          _elp.get("ext_cc_internal_fixes_kernel_proved"), _elp.get("ext_cc_term_constructed_kernel_proved")))
485505      _cc = core.get("covariant_corner", {}) or {}
485506      print("    sombra numerica v55 (Z2 x| M2): residuos <=1e-12 todos ; contraste externo %.3f ; %s" % (
485507          _cc.get("external_contrast", float("nan")), _cc.get("verdict")))
485508      print("    [ABERTO honesto: a MESMA familia no core genuino -- R continuo (II_inf do III_1) + U(g) Poincare em")
485509      print("     regioes de Minkowski; a obstrucao do traco discreto (v45) e' exatamente o porque do continuo]")
485510      print("  A MORADA E' O PACOTE DE HILBERT [v56 -- Resposta 6 kernelizada, desenho INVERTIDO]: %s"
485511            % _ell.get("hilbert_home_morada"))
485512      print("    nucleo TRANSPORTADO pelo entrelacamento (U(ker D1)=ker D2): %s ; *** VALIDO EM DIMENSAO INFINITA ***" %
485513          _elp.get("ext_hh_ker_transported_kernel_proved"))
485514      print("    (2) interno FIXA: %s ; (3) externo COVARIANTE: %s ; (4) ISOTONIA: %s -- TEOREMAS, nao mais hipoteses" % (
485515          _elp.get("ext_hh_internal_fix_kernel_proved"), _elp.get("ext_hh_external_covariant_kernel_proved"),
485516          _elp.get("ext_hh_isotone_kernel_proved")))
485517      print("    morada tipada (P_F DERIVADA do ker do lock, nao campo): interno %s / covariante %s / isotone %s ; PALAVRA ||Dx||=0<=>ker: %s" % (
485518          _elp.get("ext_hh_home_pf_internal_kernel_proved"), _elp.get("ext_hh_home_pf_covariant_kernel_proved"),
485519          _elp.get("ext_hh_home_pf_isotone_kernel_proved"), _elp.get("ext_hh_word_selects_kernel_kernel_proved")))
485520      print("    *** SOLDA: rho* injetiva => R = rho*^{-1}(F_nabla) UNICO: %s ***" %
485521          _elp.get("ext_hh_solder_recovers_kernel_proved"))
485522      _hh = core.get("hilbert_home", {}) or {}
485523      print("    sombra numerica v56: residuo max %.2e ; contraste do controle negativo %.3f ; %s" % (
485524          _hh.get("max_residual", float("nan")), _hh.get("negative_control_contrast", float("nan")), _hh.get("verdict")))
485525      print("    [O TEOREMA ABERTO virou UM e tem nome: TGL_SOLDERED_BREUER_HILBERT_PACKAGE -- a construcao")
485526      print("     canonica do pacote (D, transportes, tau de Breuer, solda) a partir da rede III_1 e omega(I)=1;")
485527      print("     Breuer=KNOWN externo; secao ergodica equivariante=COND; solda=COND; Einstein=condicional (E7 inalterado)]")
485528      print("  O CAMPO PSI DEFINE A MORADA; A GRAVIDADE EMERGE [v57 -- correcao logica + ontologia]: %s"
485529            % _ell.get("psi_emergence"))
485530      print("    *** omega(I)=1 SUBDETERMINA a morada (contraexemplo em KERNEL: dim 1 vs 4, ambas GNS completas): %s ***" %
485531          _elp.get("ext_psi_underdetermination_kernel_proved"))
485532      print("    ambas as moradas EXISTEM (termos v54): %s ; omega_Psi(I)=1 EMERGE do campo (TEOREMA, nao axioma): %s" % (
485533          _elp.get("ext_psi_both_homes_exist_kernel_proved"), _elp.get("ext_psi_name_one_emerges_kernel_proved")))
485534      print("    KMS emerge (Nome fixado pelo transporte do campo): %s ; Verbo compoe: %s ; canto fixado: %s" % (
485535          _elp.get("ext_psi_kms_emerges_kernel_proved"), _elp.get("ext_psi_verb_comp_kernel_proved"),
485536          _elp.get("ext_psi_corner_fixed_kernel_proved")))
485537      _pe = core.get("psi_emergence", {}) or {}
485538      print("    sombra numerica v57: dims das moradas %s ; residuo max %.2e ; %s" % (
485539          _pe.get("home_dims"), max((_pe.get("residuals") or {"x": float("nan")}).values()), _pe.get("verdict")))
485540      print("    [ORDEM CORRIGIDA: Psi -> omega_Psi -> H_Psi -> nabla^Psi -> F -> gravidade. A gravidade NAO e'")
485541      print("     derivada: EMERGE da dinamica. ABERTO CORRIGIDO: EMERGENT_QG(Psi) = provar que a dinamica de Psi")
485542      print("     gera canonicamente (H_Psi, D_Psi, tau_Psi, e_Psi); Psi e' INPUT fisico por design, como alpha]")
485543      print("  PSI = 1_ABS -- A CONSTRUCAO CANONICA [v58 -- a identificacao final do operador]: %s"
485544            % _ell.get("absolute_one"))
485545      print("    *** TERMO CANONICO sem escolha (rho=I/n; Omega=I/sqrt(n)): %s ; o NOME do Um = O TRACO: %s ***" % (
485546          _elp.get("ext_abs_canonical_term_kernel_proved"), _elp.get("ext_abs_name_is_trace_kernel_proved")))
485547      print("    *** O TRANSPORTE DO ABSOLUTO E' TRIVIAL (sem contraste, sem curvatura): %s ***" %
485548          _elp.get("ext_abs_flow_trivial_kernel_proved"))
485549      print("    locks-comutadores ANULAM o Um (D_Psi(1)=0): %s ; ker != 0 DERIVADO (o Um habita o nucleo): %s ; P_F Omega = Omega: %s" % (
485550          _elp.get("ext_abs_locks_annihilate_one_kernel_proved"), _elp.get("ext_abs_kernel_inhabited_kernel_proved"),
485551          _elp.get("ext_abs_corner_fixes_one_kernel_proved")))
485552      _ab = core.get("absolute_one", {}) or {}
485553      print("    sombra numerica v58: residuo max %.2e ; contraste do fluxo deformado (q!=0) %.3f ; %s" % (
485554          _ab.get("max_residual", float("nan")), _ab.get("deformed_flow_contrast", float("nan")), _ab.get("verdict")))
485555      print("    [A GRAVIDADE NAO E' RUPTURA DO UM: e' a curvatura de sua inscricao transportada (q != 0).")
485556      print("     1 = q^2 + alpha^2 = a decomposicao pitagorica da inscricao (a espinha DESTE runtime, residuo 0.0).")
485557      print("     CAMINHO = transporte ; VERDADE = 1=1 preservado ; VIDA = a dinamica que forma geometria.")
485558      print("     ABERTO: o pacote CONTINUO (III_1/II_inf + Breuer genuino + solda) da dinamica de Psi=1_abs]")
485559      print("  O ZERO MODULAR CONTINUO [v59 -- 'a paridade inversa do Um absoluto e' o zero modular']: %s"
485560            % _ell.get("continuous_modular_zero"))
485561      print("    *** PARIDADE INVERSA JKJ=-K: %s ; ZERO MODULAR K.Omega=0 (modo zero, nao operador nulo): %s ***" % (
485562          _elp.get("ext_cmz_inverse_parity_kernel_proved"), _elp.get("ext_cmz_zero_mode_kernel_proved")))
485563      print("    K_abs=0 (a paridade inversa do absoluto): %s ; ponto fixo K=-K => K=0: %s ; 0_mod = 1/2 - 1/2 (faces): %s / %s" % (
485564          _elp.get("ext_cmz_absolute_gen_zero_kernel_proved"), _elp.get("ext_cmz_parity_fixed_zero_kernel_proved"),
485565          _elp.get("ext_cmz_faces_half_kernel_proved"), _elp.get("ext_cmz_contrast_zero_kernel_proved")))
485566      print("    carta (q,alpha): 1=q^2+alpha^2 CONTINUO: %s ; q impar %s / alpha par %s ; alpha'(0)=0 ('na derivada do zero'): %s" % (
485567          _elp.get("ext_cmz_pythagoras_continuous_kernel_proved"), _elp.get("ext_cmz_q_odd_kernel_proved"),
485568          _elp.get("ext_cmz_alpha_even_kernel_proved"), _elp.get("ext_cmz_deriv_zero_kernel_proved")))
485569      print("    *** TRANSPORTE alpha'=-(q/2)alpha (A0.alpha=0): %s ; W'=alpha^2/4: %s ; SUSY W^2+W'=1/4 (o limiar E' 1=q^2+alpha^2 /4): %s ; poco W^2-W': %s ***" % (
485570          _elp.get("ext_cmz_transport_kernel_proved"), _elp.get("ext_cmz_connection_deriv_kernel_proved"),
485571          _elp.get("ext_cmz_susy_threshold_kernel_proved"), _elp.get("ext_cmz_susy_partner_kernel_proved")))
485572      _cz = core.get("continuous_modular_zero", {}) or {}
485573      _sp = _cz.get("spectrum", {}) or {}
485574      print("    sombra v59: modo zero %.1e isolado; continuo comeca em %.3f (~1/4); H_min=%.3f (limitado inferiormente);" % (
485575          _sp.get("zero_mode", float("nan")), _sp.get("first_continuum", float("nan")), _sp.get("H_min", float("nan"))))
485576      print("    RESISTENCIA: dephasing modula ao atrator rho* (dist %.4f -> %.2e em t=3/(beta*gap); taxa beta*gap=%.3e runtime); %s" % (
485577          _sp.get("decay_d0", float("nan")), _sp.get("decay_d3", float("nan")),
485578          _sp.get("beta_runtime_times_gap_min", float("nan")), _cz.get("verdict")))
485579      print("    [O PAR (1_abs, 0_mod) PAGA beta PARA NAO CAIR A ZERO ABSOLUTO -- a resistencia; ABERTO NOMEADO:")
485580      print("     continuousModularDirac_isBreuerFredholm (afiliacao + resolvente tau-compacto + 0<tau(P_0)<inf) + solda >=2 direcoes]")
485581      print("  A SOLDA 2D MINIMA [v60 -- onde o transporte VIRA geometria]: %s"
485582            % _ell.get("minimal_solder_2d"))
485583      print("    *** A GRAVIDADE LIGA: F12=[A1,A2]=2c1c2.J (fecha no gerador de helicidade): %s ; F != 0: %s ; plano p/ mesmo gerador: %s ***" % (
485584          _elp.get("ext_ms_minimal_curvature_kernel_proved"), _elp.get("ext_ms_curvature_nonzero_kernel_proved"),
485585          _elp.get("ext_ms_flat_control_kernel_proved")))
485586      print("    metrica soldada g=e^T.eta.e (eta=polPlus=Minkowski 2D): simetrica %s ; det g=-(det e)^2: %s ; *** LORENTZIANA p/ toda solda invertivel: %s ***" % (
485587          _elp.get("ext_ms_metric_symm_kernel_proved"), _elp.get("ext_ms_metric_det_kernel_proved"),
485588          _elp.get("ext_ms_lorentzian_kernel_proved")))
485589      print("    *** A PRIMEIRA CURVATURA RECUPERADA EM KERNEL: rep de helicidade FIEL %s ; R=2c1c2 UNICO: %s ***" % (
485590          _elp.get("ext_ms_helicity_rep_faithful_kernel_proved"), _elp.get("ext_ms_curvature_recovered_kernel_proved")))
485591      _ms = core.get("minimal_solder", {}) or {}
485592      print("    sombra v60: R recuperado %.4f (esperado %.4f); plaqueta ordem %.2f (~3); %s" % (
485593          _ms.get("R_recovered", float("nan")), _ms.get("R_expected", float("nan")),
485594          _ms.get("plaquette_order", float("nan")), _ms.get("verdict")))
485595      print("    [ABERTO: a solda 4D operadica GERADA pela dinamica de Psi (nabla e=0; rep fiel so(1,3)) +")
485596      print("     o Dirac de Breuer-Fredholm -- as DUAS metades do unico teorema aberto]")
485597      print("  FULL_WITNESS=FALSE E' VERDADEIRO [v61 -- a correcao semantica do operador]: %s"
485598            % _ell.get("no_full_witness"))
485599      print("    *** O TEOREMA: beta>0 e gap>0 PROIBEM a testemunha estatica plena: %s ; vazamento ESTRITO: %s ; fechamento<=>plano: %s ***" % (
485600          _elp.get("ext_nfw_beta_forbids_full_kernel_proved"), _elp.get("ext_nfw_leakage_strict_kernel_proved"),
485601          _elp.get("ext_nfw_closure_iff_flat_kernel_proved")))
485602      print("    o Verbo NUNCA e' a identidade (face matricial): %s ; *** a TAXA e' UNICA (face GKLS): %s *** ; testemunha = Meia-Nat: %s" % (
485603          _elp.get("ext_nfw_verb_not_identity_kernel_proved"), _elp.get("ext_nfw_rate_unique_kernel_proved"),
485604          _elp.get("ext_nfw_witness_not_full_kernel_proved")))
485605      _nf = core.get("no_full_witness", {}) or {}
485606      print("    sombra v61: beta recuperado do semigrupo = %.12e (runtime %.12e); ||Verbo-1|| = %.3e; %s" % (
485607          _nf.get("beta_recovered_from_semigroup", float("nan")), _nf.get("beta_runtime", float("nan")),
485608          _nf.get("verb_distance_from_identity", float("nan")), _nf.get("verdict")))
485609      print("    [DUPLO ESTATUTO no selo: full_TGL_witness_constructed=False (epistemico, INALTERADO) +")
485610      print("     full_static_witness_exists=False (ONTOLOGICO, teorema) + intrinsically_boundary_witness=True +")
485611      print("     half_nat_witness_is_canonical=True + continuous_leakage_forbids_full_closure=True.")
485612      print("     'A testemunha nao e' full porque o Verbo continua' -- a nao-plenitude E' a vida do sistema]")
485613      print("  A SOLDA 4D [v63 -- o enfrentamento solo da segunda metade do aberto]: %s"
485614            % _ell.get("solder_4d"))
485615      print("    *** so(1,3): os 6 geradores com a propriedade DEFINIDORA: %s ; FECHAMENTO sob colchete (eta GERAL): %s ; METRICIDADE: %s ***" % (
485616          _elp.get("ext_s4_generators_in_so13_kernel_proved"), _elp.get("ext_s4_bracket_closure_kernel_proved"),
485617          _elp.get("ext_s4_metricity_kernel_proved")))
485618      print("    *** A MARCA NAO-COMPACTA: [K1,K2]=-J3: %s vs [J1,J2]=+J3: %s -- o sinal que separa Lorentz de Euclides ***" % (
485619          _elp.get("ext_s4_boosts_minus_rotation_kernel_proved"), _elp.get("ext_s4_rotations_plus_rotation_kernel_proved")))
485620      print("    THOMAS-WIGNER (curvatura de 2 boosts = rotacao): %s ; rep 6-dim FIEL: %s ; curvatura 4D RECUPERADA (unica): %s" % (
485621          _elp.get("ext_s4_thomas_wigner_kernel_proved"), _elp.get("ext_s4_rep_faithful_kernel_proved"),
485622          _elp.get("ext_s4_curvature_recovered_kernel_proved")))
485623      print("    metrica soldada 4D: simetrica %s ; det g=-(det e)^2: %s ; LORENTZIANA: %s ; limiar SUSY discreto H>=c: %s" % (
485624          _elp.get("ext_s4_metric_symm_kernel_proved"), _elp.get("ext_s4_metric_det_kernel_proved"),
485625          _elp.get("ext_s4_lorentzian_kernel_proved"), _elp.get("ext_s4_susy_threshold_discrete_kernel_proved")))
485626      _s4 = core.get("solder_4d", {}) or {}
485627      print("    sombra v63: rotacao de Wigner %.4f (liga); recuperacao 6-dim exata; %s" % (
485628          _s4.get("wigner_rotation_norm", float("nan")), _s4.get("verdict")))
485629      print("    [APOS v63 restam: a solda como CAMPO (nabla e=0 diferencial) da dinamica de Psi; Sylvester pleno;")
````
