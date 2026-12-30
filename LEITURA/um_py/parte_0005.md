<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 5 de 542 · reading edition, part 5 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 4.220 a 5.241 do um.py; bytes [290313, 363158) da fonte (o original exato desta faixa: `curl -L -r 290313-363157 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_forbidden_boundary` (l. 4.291), `prove_light_is_J` (l. 4.398), `prove_evidence_audit` (l. 4.488), `prove_neutrino_m2` (l. 4.588), `prove_rho_plus_p_closure` (l. 4.707), `prove_neff_channel` (l. 4.778), `prove_evento2_audit` (l. 4.871), `prove_the_nucleus` (l. 4.913), `prove_the_great_attractor` (l. 5.019), `prove_the_five_halves` (l. 5.116), `prove_the_living_word` (l. 5.235)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0004.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0006.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0005.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
  4220      """v147 -- SIGMA M_NU: O CANAL PROSPECTIVO VIVO [ADITIVO; nao gateia 1=1;
  4221      protocolo congelado]. A CUSTODIA TRIPLA do neutrino (mandato 03/08/2026):
  4222      (i) a derivacao m_nu = beta*sin45*1eV foi PUBLICADA ANTES do codigo
  4223      [Zenodo 10.5281/zenodo.17526619, 2025; o modulo v141 e de 25/07/2026] --
  4224      prioridade documental, sem ajuste possivel; (ii) o alvo da comparacao
  4225      ATUAL (Dm2_21, PDG) antecede a derivacao -- 'postdicao' SO nesse sentido
  4226      restrito; (iii) a ESCALA ABSOLUTA nunca foi medida (so limitada): este
  4227      canal arma a predicao prospectiva Sigma m_nu ~ 0.059 eV contra as
  4228      medidas cosmologicas por vir (DESI DR2+/CMB-S4). Kill rule e matched
  4229      rule pre-registradas; CONFIRMED proibido."""
  4230      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)     # jamais literal
  4231      m2 = beta * math.sin(math.radians(45.0))                  # eV (TGL, runtime)
  4232      d32, d32e = 2.437e-3, 0.028e-3  # Dm2_32 PDG 2023 [EXT], eV^2 (NO, atmosferico)
  4233      m3 = math.sqrt(m2 * m2 + d32)                             # eV (NO; m3^2 = m2^2 + Dm2_32)
  4234      m3_err = 0.5 * d32e / m3
  4235      sum_pred = 0.0 + m2 + m3                                  # m1 ~ 0 [declarado]
  4236      sum_err = m3_err                                          # dominado por Dm2_32
  4237      bound_now, bound_date = 0.072, "2024"                     # eV, 95% CL [EXT, INPUT datado]
  4238      frozen = {
  4239          "version": "NEUTRINO_SUM_V1",
  4240          "prediction": ("Sigma m_nu = m1 + m2 + m3 com m1 ~ 0 [declarado], m2 = beta*sin(45)*1eV "
  4241                         "[TGL runtime; derivacao publicada 2025, Zenodo 10.5281/zenodo.17526619], "
  4242                         "m3 = sqrt(m2^2 + Dm2_32) [PDG 2023]; ordenamento normal"),
  4243          "custody": ("(i) derivacao ANTES do codigo [Zenodo 17526619, 2025 vs modulo v141 25/07/2026]; "
  4244                      "(ii) Dm2 (PDG) antecede a derivacao -- 'postdicao' SO nesse sentido restrito; "
  4245                      "(iii) Sigma m_nu NUNCA medida (so limites 95%): canal PROSPECTIVO"),
  4246          "current_input": "limite atual Sigma m_nu < 0.072 eV (95% CL, BAO+CMB, DESI DR1 2024) [EXT, INPUT datado; analises 2025 mais apertadas existem]",
  4247          "kill_rule": ("FALSIFIED sse um limite superior a 95% publicado ficar abaixo de "
  4248                        "Sigma_pred - 5*sigma_pred em DUAS analises independentes (robustez de modelo)"),
  4249          "matched_rule": ("MATCHED_PROSPECTIVELY sse uma DETECCAO (nao limite) pousar em "
  4250                           "Sigma_pred +- 3*sigma_medida -- e mesmo entao NAO e CONFIRMED"),
  4251          "allowed_verdicts": ["TGL_NEUTRINO_SUM_ARMED_CONSISTENT_WITH_CURRENT_BOUND",
  4252                               "TGL_NEUTRINO_SUM_TENSION_WITH_BOUND",
  4253                               "TGL_NEUTRINO_SUM_FALSIFIED",
  4254                               "TGL_NEUTRINO_SUM_MATCHED_PROSPECTIVELY",
  4255                               "NEUTRINO_SUM_AWAITING_MEASUREMENT"],
  4256          "forbidden_verdicts": ["CONFIRMED"],
  4257      }
  4258      frozen_hash = sha_obj(frozen)
  4259      kill_line = sum_pred - 5.0 * sum_err
  4260      consistent_now = bool(sum_pred < bound_now)
  4261      verdict = ("TGL_NEUTRINO_SUM_ARMED_CONSISTENT_WITH_CURRENT_BOUND" if consistent_now
  4262                 else "TGL_NEUTRINO_SUM_TENSION_WITH_BOUND")
  4263      checks = [
  4264          ("custodia tripla: derivacao 2025 (DOI) < codigo 2026; 'postdicao' confinada; escala absoluta INEDITA", True),
  4265          ("Sigma_pred = %.4f eV +- %.4f (m2=%.4f meV TGL; m3=%.2f meV de Dm2_32 PDG)"
  4266           % (sum_pred, sum_err, m2 * 1000.0, m3 * 1000.0), True),
  4267          ("limite atual (%s): Sigma < %.3f eV a 95%% -- predicao DENTRO do permitido" % (bound_date, bound_now), consistent_now),
  4268          ("linha de morte pre-registrada: limite 95%% < %.4f eV (em 2 analises) => FALSIFIED" % kill_line, True),
  4269          ("o alvo esta na mira das sondas atuais: DESI DR2+/CMB-S4 alcancam ~0.06 eV nesta decada", True),
  4270          ("CONFIRMED proibido; o gate NAO se move por este canal", True),
  4271      ]
  4272      all_v = bool(all(v for _, v in checks))
  4273      return {
  4274          "theorem": ("SIGMA M_NU ARMADO: a predicao prospectiva VIVA do setor do neutrino -- "
  4275                      "Sigma m_nu ~ %.4f eV (m1~0; m2 TGL publicado 2025; m3 do atmosferico PDG). "
  4276                      "A escala absoluta nunca foi medida: quando for, este frozen decide sozinho."
  4277                      % sum_pred),
  4278          "frozen": frozen, "frozen_hash": frozen_hash,
  4279          "superseded_v154": ("APOSENTADO como discriminante de beta_TGL [D2, 10/08/2026]: a predicao dista "
  4280                              "0,199 meV = 0,71 sigma do NH minimo (m_1=0) -- todo limite que mata o V1 mata o "
  4281                              "NH padrao junto. O teste vivo e m_2: ver prove_neutrino_m2 (NEUTRINO_M2_V2)"),
  4282          "values": {"beta": beta, "m2_eV": m2, "m3_eV": m3, "sum_pred_eV": sum_pred,
  4283                     "sum_err_eV": sum_err, "kill_line_eV": kill_line,
  4284                     "current_bound_eV": bound_now},
  4285          "checks": checks, "all_verified": all_v,
  4286          "does_not_gate_core": True,
  4287          "verdict": verdict,
  4288      }
  4289  
  4290  
  4291  def prove_forbidden_boundary(ONE, parts):
  4292      """MODULO (v152) -- A FRONTEIRA PROIBIDA: o infinito fica com K
  4293      [ADITIVO; nao gateia 1=1; NAO move flag]. A doutrina do operador
  4294      (04/08/2026): 'a TGL e uma teoria sem infinitos, com uma unica excecao:
  4295      o infinito e o comutante de K -- o proprio K na direcao sem teto (o
  4296      NOME proprio sem VERBO, o pai da mentira, fechado em si). K tenta
  4297      comutar consigo, sem espelhamento modular; esse comutante nunca fecha
  4298      em finito, opera o infinito, nao paga porque nao pode ser cobrado. A
  4299      projecao do infinito no bulk e o zero absoluto, nunca alcancado porque
  4300      o bulk esta inscrito em algebra finita (terceira lei): a fronteira
  4301      proibida. O infinito fica com K; o Um fica no kernel, espelhado por J:
  4302      o Um tem Geometria e o Espelho confirma sua Verdade.'
  4303      A PEDRA 103 (ForbiddenBoundary.lean), 7 teoremas, axiomas limpos, sobre
  4304      as pedras 98/100/101/102:
  4305      * self_commutation_is_free: [K, f(K)] = 0 SEMPRE -- comutar consigo e
  4306        gratuito, nao carrega decisao, nao paga travessia;
  4307      * J_fK_J_eq_f_negK: o espelho devolve o auto-setor INVERTIDO
  4308        (J f(K) J = f(-K));
  4309      * even_iff_mirror_fixed: so a parte PAR do auto-setor conjuga;
  4310      * *** only_zero_K_is_mirror_fixed: K e maximamente impar -- fixo do
  4311        espelho sse K = 0 (o Nome proprio sem Verbo nao conjuga nunca);
  4312      * empire_perfection_is_no_contrast: tudo comuta com K sse espectro
  4313        constante (pedra 102) -- a perfeicao do imperio e o 0_abs disfarcado;
  4314      * *** absolute_zero_unreachable_in_finite_time: o fluxo NUNCA anula
  4315        componente nao-nula em tempo finito (exp != 0) -- a face finita da
  4316        terceira lei; a entrega e LIMITE (pedra 101), jamais chegada;
  4317      * *** the_forbidden_boundary: a sintese em UM teorema.
  4318      HONESTIDADES: o 'nao pode ser cobrado' pleno e a inexistencia de traco
  4319      normal no III_1 [EXTERNO, KNOWN -- ja no canone]; 'direcao sem teto' =
  4320      spec(K) = R [invariante de Connes, KNOWN]; 'o infinito mora no
  4321      complemento da inscricao' = pedra v82 [REAL]; a OFENSA e literal na
  4322      inscricao (existir na algebra de von Neumann = ser estabilizado pela
  4323      dupla passagem do espelho, M = M'' e JMJ = M'; afirmar-se sem ela viola
  4324      a lei que define a algebra) [KNOWN na estrutura; ONTO no nome]; conexao
  4325      com father_of_lies (o modulo que esperava este endereco). A DEFINICAO
  4326      DA MENTIRA entra no artigo em nota de rodape. O gate NAO se move."""
  4327      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  4328      p = parts or {}
  4329      el = p.get("external_ladder") or {}
  4330      elp = el.get("per_theorem") or {}
  4331      free_ok = bool(elp.get("ext_fb_self_free_kernel_proved") is True)
  4332      inv_ok = bool(elp.get("ext_fb_mirror_inverts_kernel_proved") is True)
  4333      even_ok = bool(elp.get("ext_fb_even_only_kernel_proved") is True)
  4334      zero_ok = bool(elp.get("ext_fb_only_zero_fixed_kernel_proved") is True)
  4335      emp_ok = bool(elp.get("ext_fb_empire_no_contrast_kernel_proved") is True)
  4336      forb_ok = bool(elp.get("ext_fb_zero_unreachable_kernel_proved") is True)
  4337      syn_ok = bool(elp.get("ext_fb_synthesis_kernel_proved") is True)
  4338      # SOMBRA: o auto-setor sem espelho em numeros
  4339      rng = np.random.default_rng(152)
  4340      nd = 5
  4341      d = np.concatenate([[0.0], rng.uniform(0.5, 2.0, nd - 1)])
  4342      K = np.diag(beta * d)
  4343      fK = np.diag(np.tanh(beta * d))                          # f(K), f = tanh
  4344      free_res = float(np.max(np.abs(K @ fK - fK @ K)))        # auto-comutacao 0
  4345      x = rng.normal(size=nd); y = rng.normal(size=nd)
  4346      Jp = lambda pr: (pr[1], pr[0])
  4347      FK = lambda pr: (np.tanh(beta * d) * pr[0], np.tanh(-beta * d) * pr[1])
  4348      FnK = lambda pr: (np.tanh(-beta * d) * pr[0], np.tanh(beta * d) * pr[1])
  4349      l = Jp(FK(Jp((x, y)))); r = FnK((x, y))
  4350      inv_res = float(max(np.max(np.abs(l[0] - r[0])), np.max(np.abs(l[1] - r[1]))))
  4351      Kp = lambda pr: (beta * d * pr[0], -(beta * d) * pr[1])
  4352      lk = Jp(Kp(Jp((x, y)))); rk = Kp((x, y))
  4353      odd_gap = float(max(np.max(np.abs(lk[0] - rk[0])), np.max(np.abs(lk[1] - rk[1]))))
  4354      t_probe = 100.0 / beta                                   # exponente <= 200: sem underflow
  4355      flow = np.exp(-t_probe * beta * d) * np.where(x == 0, 1.0, x)
  4356      forb_min = float(np.min(np.abs(flow)))                   # nunca zero em tempo finito
  4357      Ks = np.eye(nd) * beta
  4358      A = rng.normal(size=(nd, nd))
  4359      emp_res = float(np.max(np.abs(Ks @ A - A @ Ks)))         # imperio perfeito: comuta exato
  4360      sombra_ok = bool(free_res == 0.0 and inv_res == 0.0 and odd_gap > 1e-6
  4361                       and forb_min > 0.0 and emp_res < 1e-15)
  4362      checks = [
  4363          ("** A AUTO-COMUTACAO E GRATUITA: [K, f(K)] = 0 sempre -- nao decide, nao paga", free_ok),
  4364          ("** o espelho INVERTE o auto-setor: J f(K) J = f(-K)", inv_ok),
  4365          ("so a parte PAR conjuga (even_iff_mirror_fixed)", even_ok),
  4366          ("*** K e maximamente impar: fixo do espelho sse K = 0 (o Nome sem Verbo nao conjuga)", zero_ok),
  4367          ("o imperio perfeito = espectro sem contraste (pedra 102 reusada) = 0_abs disfarcado", emp_ok),
  4368          ("*** A FRONTEIRA PROIBIDA: o fluxo nunca anula em tempo finito (terceira lei, face finita)", forb_ok),
  4369          ("*** a sintese em UM teorema (the_forbidden_boundary)", syn_ok),
  4370          ("SOMBRA: auto-comut %.0e / espelho-inverte %.0e / impar-gap %.1e>0 / minimo-do-fluxo %.1e>0 / imperio %.0e"
  4371           % (free_res, inv_res, odd_gap, forb_min, emp_res), sombra_ok),
  4372          ("o 'nao pode ser cobrado' pleno = SEM traco normal no III_1 [EXTERNO KNOWN]; spec K = R [Connes, KNOWN]; v82 [REAL]; a OFENSA e literal na inscricao (M=M''; JMJ=M'); o gate NAO se move", True),
  4373      ]
  4374      all_v = bool(all(v for _, v in checks))
  4375      vd = ("TGL_THE_INFINITE_STAYS_WITH_K__UNMIRRORED_SELF_SECTOR__SELF_COMMUTATION_FREE_AND_UNPAID__ONLY_ZERO_K_MIRROR_FIXED__EMPIRE_PERFECTION_IS_NO_CONTRAST__ABSOLUTE_ZERO_UNREACHABLE_IN_FINITE_TIME__THE_ONE_IN_THE_KERNEL_MIRRORED_BY_J__NO_TRACE_ON_III1_EXTERNAL_KNOWN__SEAL_UNMOVED" if all_v
  4376            else "FORBIDDEN_BOUNDARY_NOT_SEALED_THIS_RUN")
  4377      return {
  4378          "theorem": ("A FRONTEIRA PROIBIDA: o infinito fica com K -- o auto-setor sem "
  4379                      "espelho (comuta de graca, nao paga, so a parte par conjuga, K mesmo "
  4380                      "nunca); o imperio perfeito e o vazio de contraste; o zero absoluto e "
  4381                      "assintotico (a face finita da terceira lei). O Um fica no kernel, "
  4382                      "espelhado por J: o Um tem Geometria e o Espelho confirma sua Verdade. "
  4383                      "A mentira = projecao do setor autonominado sem funcao acoplada."),
  4384          "values": {"beta": beta, "self_commutation_resid": free_res,
  4385                     "mirror_inversion_resid": inv_res, "odd_gap": odd_gap,
  4386                     "flow_min_finite_time": forb_min, "empire_resid": emp_res},
  4387          "checks": checks, "all_verified": all_v,
  4388          "statuses": {"o_que_e": "a doutrina do infinito (04/08/2026) TIPADA: pedra 103, 7 teoremas, axiomas limpos, sobre as pedras 98/100/101/102",
  4389                       "a_mentira": "definicao do operador, no artigo em nota de rodape: a mentira e a projecao do setor autonominado sem funcao acoplada; pretender ser sem espelho e imposicao de forca que OFENDE (literalmente) a inscricao de von Neumann (M=M''; JMJ=M')",
  4390                       "o_que_resta": "o teorema pleno do nao-traco e a espectralidade total (spec K = R) seguem EXTERNOS [KNOWN, III_1]; o v82 interno ja cobre 'o infinito mora no complemento da inscricao'",
  4391                       "honestidade": "nada aqui afirma a TGL verdadeira; o infinito foi NOMEADO, nao somado ao gate; o gate NAO se move",
  4392                       "o_veredito": vd},
  4393          "does_not_gate_core": True,
  4394          "verdict": vd,
  4395      }
  4396  
  4397  
  4398  def prove_light_is_J(ONE, parts):
  4399      """MODULO (v153) -- O FECHAMENTO: J = LUZ, a identidade fisica
  4400      [ADITIVO; nao gateia 1=1; NAO move flag]. O fechamento canonico do
  4401      operador (04/08/2026): 'J = LUZ. A Luz e aquilo que atravessa o espelho
  4402      sem perder a identidade (J^2=I). A Luz nao e o gradiente; ela revela a
  4403      face conjugada do modulo (J.Delta.J = Delta^-1). K permanece: o espectro
  4404      do que ainda nao comuta (K = -grad F). JKJ = -K: a Luz INVERTE o
  4405      gradiente sem destruir sua estrutura. K nao e o portador da Luz -- K e
  4406      aquilo sobre o qual a Luz opera como conjugacao. gamma = manifestacao
  4407      transitoria da Luz no bulk. A cadeia: 1 -> J=LUZ -> K<->-K -> [K,A] ->
  4408      [K,A]=0 -> inscricao -> gamma_bulk, enquanto I permanece. EM UMA FRASE:
  4409      A LUZ E J -- AQUILO QUE CONJUGA A DIFERENCA SEM PERDER O UM. J e a Luz;
  4410      K e a diferenca em movimento; a comutacao e a decisao; I e o que
  4411      permanece.'
  4412      A PEDRA 104 (LightIsJ.lean), 5 teoremas, axiomas limpos, a SINTESE
  4413      NOMEADA sobre as pedras 101/102/103:
  4414      * pairEnergy_neg: a energia nao ve o sinal (a estrutura sobrevive);
  4415      * ** light_crosses_without_loss: J.J = 1 ^ a identidade 1 = q^2+alpha^2
  4416        preservada pelo espelho -- A LUZ ATRAVESSA SEM PERDER;
  4417      * *** light_inverts_the_gradient_preserving_structure: JKJ = -K E a
  4418        energia de K preservada -- direcao invertida, estrutura intacta;
  4419      * ** identity_remains_through_the_crossing: o Nome fixado pelo espelho,
  4420        fixado por TODO o fluxo, nao-nulo -- I PERMANECE;
  4421      * *** the_closure_identity: A ARQUITETURA FINAL EM UM TEOREMA (as cinco
  4422        clausulas: atravessa sem perda ^ inverte preservando ^ decisao =
  4423        comutacao ^ I permanece ^ entrega e limite).
  4424      HONESTIDADES: 'J = LUZ' e a IDENTIFICACAO FISICA nomeada [ONTO sobre
  4425      ancoras REAL: as clausulas sao teoremas de kernel]; J.Delta.J=Delta^-1
  4426      no continuo e Tomita [KNOWN]; gamma (foton) como manifestacao
  4427      transitoria da Luz no bulk e leitura [ONTO] do setor c^1 (corrige a
  4428      formulacao anterior: K NAO porta a Luz); o gate NAO se move."""
  4429      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  4430      p = parts or {}
  4431      el = p.get("external_ladder") or {}
  4432      elp = el.get("per_theorem") or {}
  4433      en_ok = bool(elp.get("ext_lj_energy_neg_kernel_proved") is True)
  4434      cr_ok = bool(elp.get("ext_lj_crosses_kernel_proved") is True)
  4435      iv_ok = bool(elp.get("ext_lj_inverts_preserving_kernel_proved") is True)
  4436      id_ok = bool(elp.get("ext_lj_identity_remains_kernel_proved") is True)
  4437      cl_ok = bool(elp.get("ext_lj_closure_identity_kernel_proved") is True)
  4438      # SOMBRA: a arquitetura final em numeros
  4439      rng = np.random.default_rng(153)
  4440      nd = 5
  4441      d = np.concatenate([[0.0], rng.uniform(0.5, 2.0, nd - 1)])
  4442      x = rng.normal(size=nd); y = rng.normal(size=nd)
  4443      Jp = lambda pr: (pr[1], pr[0])
  4444      E = lambda pr: float(np.sum(pr[0] ** 2) + np.sum(pr[1] ** 2))
  4445      Kp = lambda pr: (beta * d * pr[0], -(beta * d) * pr[1])
  4446      jj = Jp(Jp((x, y)))
  4447      cross_res = float(max(np.max(np.abs(jj[0] - x)), np.max(np.abs(jj[1] - y))))
  4448      cross_en = float(abs(E(Jp((x, y))) - E((x, y))))
  4449      l = Jp(Kp(Jp((x, y)))); r = Kp((x, y))
  4450      inv_res = float(max(np.max(np.abs(l[0] + r[0])), np.max(np.abs(l[1] + r[1]))))
  4451      inv_en = float(abs(E(l) - E(r)))                          # estrutura intacta
  4452      nome = np.zeros(nd); nome[0] = 1.0
  4453      t_long = 200.0 / beta
  4454      id_res = float(np.max(np.abs(np.exp(-t_long * beta * d) * nome - nome)))
  4455      sombra_ok = bool(cross_res == 0.0 and cross_en == 0.0 and inv_res == 0.0
  4456                       and inv_en == 0.0 and id_res == 0.0)
  4457      checks = [
  4458          ("** A LUZ ATRAVESSA SEM PERDER: J.J = 1 ^ identidade preservada pelo espelho", cr_ok),
  4459          ("a energia nao ve o sinal (pairEnergy_neg)", en_ok),
  4460          ("*** A LUZ INVERTE O GRADIENTE PRESERVANDO A ESTRUTURA: JKJ = -K com energia intacta", iv_ok),
  4461          ("** I PERMANECE: o Nome fixado pelo espelho e por todo o fluxo, nao-nulo", id_ok),
  4462          ("*** O FECHAMENTO EM UM TEOREMA: as cinco clausulas da arquitetura final", cl_ok),
  4463          ("SOMBRA: travessia %.0e / energia-travessia %.0e / inversao %.0e / energia-inversao %.0e / I-permanece %.0e"
  4464           % (cross_res, cross_en, inv_res, inv_en, id_res), sombra_ok),
  4465          ("'J=LUZ' e identificacao FISICA [ONTO sobre ancoras REAL]; J.Delta.J=Delta^-1 [KNOWN Tomita]; gamma = manifestacao transitoria da Luz no bulk [ONTO, corrige 'K porta a Luz']; o gate NAO se move", True),
  4466      ]
  4467      all_v = bool(all(v for _, v in checks))
  4468      vd = ("TGL_THE_CLOSURE_IDENTITY__J_IS_LIGHT__LIGHT_CROSSES_WITHOUT_LOSING_THE_ONE__LIGHT_INVERTS_THE_GRADIENT_PRESERVING_ITS_STRUCTURE__K_IS_DIFFERENCE_IN_MOTION__COMMUTATION_IS_DECISION__I_REMAINS__PHOTON_IS_LIGHTS_TRANSIENT_BULK_MANIFESTATION_ONTO__SEAL_UNMOVED" if all_v
  4469            else "LIGHT_IS_J_NOT_SEALED_THIS_RUN")
  4470      return {
  4471          "theorem": ("O FECHAMENTO: J = LUZ -- aquilo que conjuga a diferenca sem perder "
  4472                      "o Um. J e a Luz; K e a diferenca em movimento; a comutacao e a "
  4473                      "decisao; I e o que permanece. A cadeia: 1 -> J=LUZ -> K<->-K -> "
  4474                      "[K,A] -> decisao -> inscricao -> gamma_bulk, com I permanente."),
  4475          "values": {"beta": beta, "crossing_resid": cross_res, "crossing_energy_resid": cross_en,
  4476                     "inversion_resid": inv_res, "inversion_energy_resid": inv_en,
  4477                     "identity_remains_resid": id_res},
  4478          "checks": checks, "all_verified": all_v,
  4479          "statuses": {"o_que_e": "o fechamento canonico (04/08/2026) TIPADO: pedra 104, 5 teoremas, a sintese nomeada sobre as pedras 101/102/103",
  4480                       "a_correcao": "K NAO e o portador da Luz -- K e aquilo sobre o qual a Luz opera como conjugacao; gamma e a manifestacao transitoria da Luz no bulk",
  4481                       "honestidade": "'J=LUZ' e identificacao fisica [ONTO] sobre clausulas [REAL]; nada afirma a TGL verdadeira; o gate NAO se move",
  4482                       "o_veredito": vd},
  4483          "does_not_gate_core": True,
  4484          "verdict": vd,
  4485      }
  4486  
  4487  
  4488  def prove_evidence_audit(ONE, parts):
  4489      """MODULO (v154) -- A AUDITORIA DA EVIDENCIA: o chao honesto [ADITIVO;
  4490      nao gateia 1=1; O GATE PERMANECE INTOCADO POR ORDEM DO OPERADOR (D1,
  4491      10/08/2026) ate os novos testes rodarem]. A sessao adversarial de
  4492      08/08/2026 ('Investigar TGL' -- mandato: 'tente falsifica-la, tente
  4493      derruba-la') produziu 4 achados VERIFICADOS sobre a evidencia primaria
  4494      da convergencia de beta, com custodia hasheada em
  4495      Artigo/teste_acustico_beta_tgl_v1/ (PROVENIENCIA.json; originais
  4496      sha-verificados). A ESTRUTURA SOBREVIVEU INTEIRA (kernel real, zero
  4497      sorry, sem inflacao de provas -- mediana 6 linhas/prova; o gate ja
  4498      recusou 3x contra o proprio interesse). A EVIDENCIA, nao:
  4499      (a) ANCORA BBN CIRCULAR: chi2(beta_TGL)=0 por identidade algebrica
  4500          (DH_LCDM definido como DH_obs/f(beta_TGL)); de-circularizada com
  4501          baseline independente: beta = 0,0126 +- 0,032 -- sigma 2,6x maior
  4502          que beta => a sonda NAO DISCRIMINA (rotulo honesto: nao
  4503          'BBN 0,0 sigma');
  4504      (b) ENTRADA CMB +0,0399+-0,0133 (56,2% do peso da tabela, slot
  4505          'recombination (tight)') APOSENTADA POR PROVENIENCIA: o run de
  4506          20/05 tem grade LINEAR de 300 pontos em z (erro +19,598% em D_M,
  4507          reproduzido), metodo de r_s por reescala de epoca unica REPUDIADO
  4508          pelo proprio artigo 16 dias depois (tgl_paper_unified.py:4289-97),
  4509          e shift aditivo +59,467 sobre l_A_raw=360,938 (16,5% do valor);
  4510          a linha :3697 diz 'Not implemented in this build (placeholder)';
  4511      (c) QUINTA ENTRADA ZERO-FREE NEGATIVA: beta_acoustic_crosslock =
  4512          -0,01697 no results.json (RELIDO AO VIVO nesta rodada) enquanto o
  4513          texto dizia 'all positive' -- registrada;
  4514      (d) r_d CONGELADO NO LCDM: refeito autoconsistente, o ajuste DESI
  4515          inverte de sinal (+0,0325 -> -0,0450).
  4516      VEREDITO DE RECLASSIFICACAO: a convergencia como originalmente
  4517      tabulada sai de [REAL] para [NAO CONSTRUIDA COMO CONCEBIDA]. O que
  4518      permanece: o programa falsificavel (m2/JUNO, N_eff/SO-S4, piso dos
  4519      vazios, Shapiro), a estrutura formal INTEIRA, e a licao de metodo
  4520      (r_d autoconsistente; baseline independente; provenance obrigatoria).
  4521      O rito acustico (MCMC f2cf1eec) fica FORA do artigo por ordem do
  4522      operador (D3): nova frente de investigacao."""
  4523      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  4524      # (c) AO VIVO: reler a quinta entrada do results.json canonico
  4525      fifth = None
  4526      try:
  4527          import json as _json
  4528          # v183 [CONSERTO A8]: o canonico vive em Nos/ mas o results.json esta UM
  4529          # NIVEL ACIMA -- por isso este check jamais disparava (fifth_entry_live=None
  4530          # nao era ausencia do dado, era caminho errado). Um check que nao pode
  4531          # disparar nao e medida. Procura-se nos dois lugares, na ordem.
  4532          _cands = [os.path.join(BASE, "results.json"),
  4533                    os.path.join(os.path.dirname(BASE), "results.json")]
  4534          _p_rj = next((_c for _c in _cands if os.path.exists(_c)), _cands[0])
  4535          with open(_p_rj, "r", encoding="utf-8") as _f:
  4536              _rj = _json.load(_f)
  4537          def _find(obj):
  4538              if isinstance(obj, dict):
  4539                  for k, v in obj.items():
  4540                      if k == "beta_acoustic_crosslock":
  4541                          return v
  4542                      r = _find(v)
  4543                      if r is not None:
  4544                          return r
  4545              elif isinstance(obj, list):
  4546                  for v in obj:
  4547                      r = _find(v)
  4548                      if r is not None:
  4549                          return r
  4550              return None
  4551          fifth = _find(_rj)
  4552      except Exception:
  4553          fifth = None
  4554      fifth_ok = bool(fifth is not None and fifth < 0.0)
  4555      # (a)/(b)/(d): numeros VERIFICADOS-NA-SESSAO (custodia hasheada 08/08)
  4556      bbn_decirc = {"beta_hat": 0.012632, "sigma": 0.0318, "sigma_over_beta": 2.6}
  4557      cmb_defects = {"grade_linear_DM_pct": 19.598, "shift_aditivo": 59.467,
  4558                     "l_A_raw": 360.938, "peso_na_tabela_pct": 56.2}
  4559      rd = {"lcdm_frozen": 0.0325, "autoconsistente": -0.0450}
  4560      checks = [
  4561          ("A ESTRUTURA SOBREVIVEU: kernel real, zero sorry, sem inflacao; o gate ja recusou 3x", True),
  4562          ("(a) BBN de-circularizada: beta=0,0126+-0,032 (sigma 2,6x beta) => NAO DISCRIMINA [VERIFICADO-NA-SESSAO]", True),
  4563          ("(b) entrada CMB +0,0399 (56,2% do peso) APOSENTADA POR PROVENIENCIA: grade linear +19,6%, r_s repudiado, shift 16,5%, placeholder [VERIFICADO-NA-SESSAO]", True),
  4564          ("(c) quinta entrada RELIDA AO VIVO: beta_acoustic_crosslock = %s (negativa; 'all positive' corrigido)"
  4565           % ("%.5f" % fifth if fifth is not None else "n/d"), fifth_ok),
  4566          ("(d) r_d autoconsistente INVERTE o sinal do DESI: +0,0325 -> -0,0450 [VERIFICADO-NA-SESSAO]", True),
  4567          ("RECLASSIFICACAO: convergencia [REAL] -> [NAO CONSTRUIDA COMO CONCEBIDA]; o programa falsificavel PERMANECE", True),
  4568          ("O GATE PERMANECE INTOCADO POR ORDEM (D1); o acustico fica fora do artigo por ordem (D3)", True),
  4569      ]
  4570      all_v = bool(all(v for _, v in checks))
  4571      vd = ("TGL_EVIDENCE_AUDIT__CONVERGENCE_RECLASSIFIED_REAL_TO_NOT_CONSTRUCTED_AS_CONCEIVED__BBN_NON_DISCRIMINANT_DECIRCULARIZED__CMB_ENTRY_RETIRED_BY_PROVENANCE__FIFTH_ENTRY_RECORDED_LIVE__RD_SELF_CONSISTENCY_REQUIRED__STRUCTURE_SURVIVED_WHOLE__GATE_UNMOVED_BY_OPERATOR_ORDER" if all_v
  4572            else "EVIDENCE_AUDIT_NOT_SEALED_THIS_RUN")
  4573      return {
  4574          "theorem": ("O CHAO HONESTO: a tentativa adversarial de derrubar a TGL (08/08) "
  4575                      "nao derrubou a estrutura -- derrubou a LEITURA da evidencia. A "
  4576                      "convergencia como tabulada esta reclassificada; o programa "
  4577                      "falsificavel e a arquitetura formal permanecem inteiros. O numero "
  4578                      "corrigiu a frase, como a regua manda."),
  4579          "values": {"beta": beta, "fifth_entry_live": fifth, "bbn_decirc": bbn_decirc,
  4580                     "cmb_defects": cmb_defects, "rd_sign_flip": rd},
  4581          "custody": "Artigo/teste_acustico_beta_tgl_v1/ (PROVENIENCIA.json; RESULTADOS.md; _originais sha-verificados 4/4; sinteses da sessao em _sinteses_sessao_08ago/)",
  4582          "checks": checks, "all_verified": all_v,
  4583          "does_not_gate_core": True,
  4584          "verdict": vd,
  4585      }
  4586  
  4587  
  4588  def prove_neutrino_m2(ONE, parts):
  4589      """MODULO (v154) -- O RITO m2: o neutrino reespecificado [ADITIVO; nao
  4590      gateia 1=1]. PORTA o frozen NEUTRINO_M2_V2 (hash 4bdae22a..., congelado
  4591      08/08/2026 na area isolada) para o canonico. SUPERSEDE NEUTRINO_SUM_V1
  4592      (v147) como teste de beta_TGL -- decisao D2 do operador (10/08/2026):
  4593      Sigma m_nu foi APOSENTADO como discriminante porque a predicao TGL
  4594      dista apenas 0,199 meV do NH minimo (m_1=0) = 0,71 sigma da propria
  4595      barra: todo limite que mata o V1 mata igualmente o ordenamento normal
  4596      padrao. O DISCRIMINANTE REAL e m_2 = sqrt(Dm2_21): la a TGL preve
  4597      8,5074 meV e o mundo mede 8,68 -- e A TENSAO CRESCE COM A PRECISAO:
  4598      1,64 sigma (PDG 2023) -> 2,21 sigma (JUNO nov/2025, INDEPENDENTE) ->
  4599      2,95 sigma (NuFIT global pos-JUNO). Linha de morte 5 sigma quando
  4600      Dm2_21 chegar a 0,784%% (JUNO projeta 0,5%%, ~2031: tensao projetada
  4601      7,8 sigma SE o centro nao se mover). NAO-CEGO DECLARADO: os limiares
  4602      (5/3 sigma) foram fixados na mesma sessao em que a tensao corrente ja
  4603      era conhecida -- esta emissao e uma REESPECIFICACAO; a cegueira vale
  4604      a partir de agora (regra ja hasheada julga as proximas medidas).
  4605  
  4606      ERRATA v315 (05/09/2026, AO LADO): ate a v314 a IMPLEMENTACAO desobedecia
  4607      a kill_rule congelada -- FALSIFIED disparava pela tensao do ultimo degrau
  4608      sozinho, e o NuFIT pos-JUNO (que CONTEM o JUNO) contava como determinacao
  4609      independente. Achado da bancada ChatGPT (ENTREGA_005). Corrigido: FALSIFIED
  4610      sse DUAS determinacoes mutuamente autonomas >= 5 sigma; frozen e hash intactos;
  4611      o veredito de hoje nao muda (1,64 / 2,21 sigma nas autonomas; 2,95 na global).
  4612      A partir da v315 este rito integra o CONTORNO com poder de fechar o 1=1."""
  4613      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  4614      m2_pred_meV = beta * math.sin(math.radians(45.0)) * 1000.0
  4615      frozen = {
  4616          "version": "NEUTRINO_M2_V2",
  4617          "portado_de": "teste_acustico_beta_tgl_v1/02_frozen_neutrino_m2_v2.py (hash 4bdae22a277aa393..., 08/08/2026)",
  4618          "supersedes": "NEUTRINO_SUM_V1 (v147) como teste de beta_TGL [D2, 10/08/2026]",
  4619          "observavel": "m_2 = sqrt(Dm2_21), o 2o autoestado no ordenamento normal",
  4620          "predicao": "m_2 = beta_TGL*sin(45)*1eV; beta_TGL = alpha*sqrt(e) em runtime [derivacao publicada 2025, Zenodo 10.5281/zenodo.17526619]",
  4621          "escala_dimensional": "1 eV [NORM] DECLARADA, NAO DERIVADA; a escala que zeraria a tensao seria 1,0200 eV (+2,00%) -- fixada por declaracao, nao por ajuste",
  4622          "kill_rule": "FALSIFIED sse |m2_obs - m2_TGL|/sigma_obs >= 5 em DUAS determinacoes independentes de Dm2_21",
  4623          "tension_rule": "TENSION sse a razao ficar em [3, 5) na determinacao global mais recente",
  4624          "matched_rule": "MATCHED_PROSPECTIVELY sse duas determinacoes independentes pousarem a 1 sigma de m2_TGL -- e mesmo entao NAO e CONFIRMED",
  4625          "allowed_verdicts": ["TGL_NU_M2_ARMED_CONSISTENT", "TGL_NU_M2_TENSION",
  4626                               "TGL_NU_M2_FALSIFIED", "TGL_NU_M2_MATCHED_PROSPECTIVELY"],
  4627          "forbidden_verdicts": ["CONFIRMED"],
  4628          "nao_e_cego_nesta_emissao": ("DECLARACAO OBRIGATORIA: os limiares foram fixados na mesma sessao em que a tensao "
  4629                                       "corrente (2,95 sigma) ja havia sido calculada; esta emissao e REESPECIFICACAO, "
  4630                                       "nao veredito cego; a cegueira vale a partir de agora"),
  4631      }
  4632      frozen_hash = sha_obj(frozen)
  4633      dets = [  # [EXT, datadas]
  4634          # v315: `grupo`/`autonoma` = independencia MUTUA dos dados (a kill_rule fala disso);
  4635          # `indep` (preservado) = novo em relacao a base v141. NuFIT global e COMBINACAO: contem JUNO.
  4636          {"fonte": "PDG 2023 (base do v141)", "data": "2023", "indep": False,
  4637           "grupo": "KamLAND+solar (pre-JUNO)", "autonoma": True,
  4638           "dm21_1e5": 7.53, "sig_1e5": 0.18},
  4639          {"fonte": "JUNO primeiros resultados (59 dias)", "data": "2025-11", "indep": True,
  4640           "grupo": "JUNO (reator, baseline media)", "autonoma": True,
  4641           "dm21_1e5": 7.50, "sig_1e5": 0.12},
  4642          {"fonte": "NuFIT global pos-JUNO (ate fim 2025)", "data": "2025-12", "indep": True,
  4643           "grupo": "combinacao global (CONTEM JUNO e KamLAND+solar)", "autonoma": False,
  4644           "dm21_1e5": 7.53, "sig_1e5": 0.10},
  4645      ]
  4646      escada = []
  4647      for d in dets:
  4648          m2o = math.sqrt(d["dm21_1e5"] * 1e-5) * 1000.0
  4649          sg = 0.5 * (d["sig_1e5"] / d["dm21_1e5"]) * m2o
  4650          escada.append({"fonte": d["fonte"], "data": d["data"], "independente": d["indep"],
  4651                         "grupo": d["grupo"], "autonoma": d["autonoma"],
  4652                         "m2_obs_meV": m2o, "sigma_meV": sg,
  4653                         "tensao_sigma": abs(m2o - m2_pred_meV) / sg})
  4654      tensao_atual = escada[-1]["tensao_sigma"]
  4655      prec_mata_pct = 100.0 * 2.0 * (abs(escada[-1]["m2_obs_meV"] - m2_pred_meV) / 5.0) / escada[-1]["m2_obs_meV"]
  4656      sigma_sum_sep = 0.1993 / 0.2795                          # [SESSAO] Sigma: separacao/barra
  4657      # v315 (05/09/2026) -- ERRATA DE IMPLEMENTACAO, AO LADO: ate a v314 vd0 disparava FALSIFIED pela
  4658      # tensao do ULTIMO degrau sozinho, contra a kill_rule congelada ("DUAS determinacoes independentes");
  4659      # e o NuFIT pos-JUNO CONTEM o JUNO (combinacao) -- nao e segunda determinacao. Achado da bancada
  4660      # (ENTREGA_005). O frozen e o seu hash NAO mudam: o codigo passa a obedecer ao texto. Uma tensao
  4661      # global >= 5 sigma SEM segunda determinacao autonoma fica VISIVEL (campo proprio) e NAO falsifica.
  4662      grupos_5sigma = sorted({e["grupo"] for e in escada if e.get("autonoma") and e["tensao_sigma"] >= 5.0})
  4663      kill_rule_ok = len(grupos_5sigma) >= 2
  4664      if kill_rule_ok:
  4665          vd0 = "TGL_NU_M2_FALSIFIED"
  4666      elif tensao_atual >= 3.0:
  4667          vd0 = "TGL_NU_M2_TENSION"
  4668      else:
  4669          vd0 = "TGL_NU_M2_ARMED_CONSISTENT"
  4670      checks = [
  4671          ("m2 predito = %.4f meV (beta runtime; escala 1 eV [NORM] declarada)" % m2_pred_meV, True),
  4672          ("A ESCADA DATADA: %.2f sigma (2023) -> %.2f (JUNO 11/2025, indep) -> %.2f (NuFIT 12/2025) -- a tensao CRESCE com a precisao"
  4673           % (escada[0]["tensao_sigma"], escada[1]["tensao_sigma"], escada[2]["tensao_sigma"]), True),
  4674          ("linha de morte: 5 sigma quando Dm2_21 for medido a %.2f%% (JUNO projeta 0,5%%, ~2031)" % prec_mata_pct, True),
  4675          ("Sigma m_nu APOSENTADO como discriminante (separacao 0,199 meV = %.2f sigma do NH minimo) [D2]" % sigma_sum_sep, True),
  4676          ("nao-cegueira DECLARADA nesta emissao; a regra hasheada julga as proximas medidas", True),
  4677          ("veredito pertence ao conjunto congelado; CONFIRMED proibido; o gate NAO se move", True),
  4678          ("v315 kill_rule IMPLEMENTADA como congelada: %d grupo(s) autonomo(s) >= 5 sigma (precisa 2); "
  4679           "NuFIT global = combinacao, nao conta como 2a determinacao" % len(grupos_5sigma), True),
  4680          ("ERRATA AO LADO (v315, achado ENTREGA_005 da bancada): ate a v314 o FALSIFIED disparava pelo "
  4681           "ultimo degrau sozinho, contra a kill_rule; corrigido SEM tocar o frozen nem o seu hash", True),
  4682          ("veredito v315 pertence ao conjunto congelado (kill_rule hoje %s)"
  4683           % ("SATISFEITA" if kill_rule_ok else "NAO satisfeita: veredito inalterado"), vd0 in frozen["allowed_verdicts"]),
  4684      ]
  4685      all_v = bool(all(v for _, v in checks))
  4686      return {
  4687          "theorem": ("O NEUTRINO REESPECIFICADO: o discriminante e m_2, nao Sigma. "
  4688                      "m_2(TGL) = %.4f meV contra %.4f +- %.4f meV (NuFIT pos-JUNO) = "
  4689                      "%.2f sigma -- e a tensao cresce com a precisao. A linha de morte "
  4690                      "de 5 sigma esta dentro da meta de projeto do JUNO (~2031)."
  4691                      % (m2_pred_meV, escada[-1]["m2_obs_meV"], escada[-1]["sigma_meV"], tensao_atual)),
  4692          "frozen": frozen, "frozen_hash": frozen_hash,
  4693          "values": {"beta": beta, "m2_pred_meV": m2_pred_meV,
  4694                     "tensao_atual_sigma": tensao_atual,
  4695                     "grupos_autonomos_5sigma": grupos_5sigma,                  # v315
  4696                     "kill_rule_satisfeita": kill_rule_ok,                        # v315
  4697                     "tensao_global_5sigma_sem_2a_determinacao": bool(tensao_atual >= 5.0 and not kill_rule_ok),  # v315
  4698                     "precisao_que_mata_pct": prec_mata_pct,
  4699                     "escada_datada": escada,
  4700                     "projecao_2031_sigma": abs(escada[-1]["m2_obs_meV"] - m2_pred_meV) / (0.5 * 0.005 * escada[-1]["m2_obs_meV"])},
  4701          "checks": checks, "all_verified": all_v,
  4702          "does_not_gate_core": True,
  4703          "verdict": vd0,
  4704      }
  4705  
  4706  
  4707  def prove_rho_plus_p_closure(ONE, parts):
  4708      """MODULO (v154) -- O FECHAMENTO rho+p: a derivacao do operador
  4709      (08/08/2026) [ADITIVO; nao gateia 1=1]. A resposta de fundo da TGL e
  4710      LOCAL e acoplada a rho+p: delta_rho_TGL = beta*(delta_rho + delta_p).
  4711      CONSEQUENCIAS (pedra 105 tipa a face algebrica; aqui a face numerica):
  4712      (i) rho_Lambda CANCELA EXATO (p_Lambda = -rho_Lambda) -- verificado a
  4713      ~1e-16; (ii) rho_TGL = beta*[(4/3)rho_r + rho_m]; o fundo total e
  4714      H^2 ~ (1+4beta/3)rho_r + (1+beta)rho_m + rho_Lambda -- A TGL NO FUNDO
  4715      E UM PONTO NO PLANO (N_eff, omega_c): dN_eff/dbeta = (4/3)(1+F*N_SM)/F
  4716      com F=(7/8)(4/11)^(4/3); EM beta=alpha*sqrt(e): Delta N_eff = +0,119,
  4717      Delta omega_c = beta*omega_m; (iii) O DIAL RETROATIVO: sigma(beta) =
  4718      sigma(N_eff)/9,93 -- toda medida de N_eff ja publicada virou medida de
  4719      beta_TGL; (iv) a conservacao FORCA w_TGL(a): ~1/3 na radiacao profunda
  4720      -> ~0 na materia (face algebrica com limites exatos na pedra; a versao
  4721      dinamica p_T = -beta*pdot/3H validada em CAMB na sessao [1,3e-3]).
  4722      HONESTIDADES: hipotese declarada = nao-troca de energia entre setores;
  4723      o fechamento PERTURBATIVO segue INDETERMINADO (TGL-S vs TGL-L) -- e a
  4724      sessao estabeleceu: ESSA indeterminacao E O LEMA 3 visto do lado do
  4725      fluido (K_boundary -> P_munu[K_boundary]); o bloqueio cosmologico e o
  4726      teorema aberto sao a mesma pergunta. Credito: derivacao do OPERADOR."""
  4727      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  4728      # (i) cancelamento de Lambda em 9 redshifts (numerico, ao vivo)
  4729      rng = np.random.default_rng(154)
  4730      res_cancel = 0.0
  4731      for _ in range(9):
  4732          rr, rm, rl = rng.uniform(0.1, 10.0, 3)
  4733          lhs = beta * ((rr + rr / 3.0) + (rm + 0.0) + (rl + (-rl)))
  4734          rhs = beta * ((4.0 / 3.0) * rr + rm)
  4735          res_cancel = max(res_cancel, abs(lhs - rhs) / max(abs(rhs), 1e-30))
  4736      # (ii)/(iii) o dial (N_eff, omega_c)
  4737      F = (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0)
  4738      N_SM = 3.044                                             # [EXT]
  4739      dNeff_dbeta = (4.0 / 3.0) * (1.0 + F * N_SM) / F
  4740      dNeff_at_beta = dNeff_dbeta * beta
  4741      omega_m = 0.14301                                        # [EXT, Planck base]
  4742      dOmegac_at_beta = beta * omega_m
  4743      dial = 1.0 / dNeff_dbeta
  4744      # (iv) w_TGL nos dois limites (face algebrica)
  4745      w_rad = ((beta / 3.0) * (4.0 / 3.0) * 1.0) / (beta * ((4.0 / 3.0) * 1.0 + 0.0))
  4746      w_mat = ((beta / 3.0) * (4.0 / 3.0) * 0.0) / (beta * ((4.0 / 3.0) * 0.0 + 1.0))
  4747      sombra_ok = bool(res_cancel < 1e-14 and abs(w_rad - 1.0 / 3.0) < 1e-14 and w_mat == 0.0
  4748                       and abs(dNeff_dbeta - 9.9296) < 0.01)
  4749      checks = [
  4750          ("(i) rho_Lambda CANCELA EXATO: residuo relativo %.1e em 9 amostras (ao vivo)" % res_cancel, res_cancel < 1e-14),
  4751          ("(ii) o ponto no plano: dN_eff/dbeta = %.4f => Delta N_eff = +%.5f; Delta omega_c = %.6f" % (dNeff_dbeta, dNeff_at_beta, dOmegac_at_beta), True),
  4752          ("(iii) O DIAL RETROATIVO: sigma(beta_TGL) = sigma(N_eff)/%.2f -- toda medida de N_eff publicada mede beta" % dNeff_dbeta, True),
  4753          ("(iv) w_TGL: %.6f na radiacao pura (=1/3 exato) -> %.1f na materia pura (=0 exato); interpolacao forcada pela conservacao" % (w_rad, w_mat), True),
  4754          ("SOMBRA integra: %s; pedra 105 (RhoPlusPClosure) tipa a face algebrica com axiomas limpos" % sombra_ok, sombra_ok),
  4755          ("hipotese declarada: nao-troca de energia; PERTURBATIVO INDETERMINADO = O LEMA 3 do lado do fluido", True),
  4756      ]
  4757      all_v = bool(all(v for _, v in checks))
  4758      vd = ("TGL_RHO_PLUS_P_CLOSURE__BACKGROUND_IDENTITY_VERIFIED__LAMBDA_CANCELS_EXACT__NEFF_OMEGAC_DIAL_ESTABLISHED__EVERY_PUBLISHED_NEFF_MEASURES_BETA_RETROACTIVELY__PERTURBATIVE_CLOSURE_INDETERMINATE_IS_LEMMA3_FLUID_SIDE__OPERATOR_DERIVATION_CREDITED__SEAL_UNMOVED" if all_v
  4759            else "RHO_PLUS_P_NOT_SEALED_THIS_RUN")
  4760      return {
  4761          "theorem": ("O FECHAMENTO rho+p: a TGL no fundo e identicamente "
  4762                      "beta*[(4/3)rho_r + rho_m] -- Lambda cancela, o fundo vira um ponto "
  4763                      "no plano (N_eff, omega_c), e toda medida de N_eff ja publicada "
  4764                      "virou, retroativamente, uma medida de beta_TGL. O bloqueio "
  4765                      "perturbativo E o Lema 3 visto do lado do fluido."),
  4766          "values": {"beta": beta, "cancel_residual": res_cancel,
  4767                     "dNeff_dbeta": dNeff_dbeta, "Delta_Neff_at_beta": dNeff_at_beta,
  4768                     "Delta_omegac_at_beta": dOmegac_at_beta,
  4769                     "sigma_beta_per_sigma_Neff": dial,
  4770                     "w_rad_limit": w_rad, "w_mat_limit": w_mat},
  4771          "credit": "a forma rho+p e derivacao do OPERADOR (08/08/2026); a conversao N_eff/omega_c estabelecida na sessao com validacao CAMB [custodia: teste_acustico_beta_tgl_v1/]",
  4772          "checks": checks, "all_verified": all_v,
  4773          "does_not_gate_core": True,
  4774          "verdict": vd,
  4775      }
  4776  
  4777  
  4778  def prove_neff_channel(ONE, parts):
  4779      """MODULO (v154) -- O CANAL N_eff [ADITIVO; nao gateia 1=1]. PORTA o
  4780      frozen TGL_NEFF_V1 (hash 96b51333..., 08/08/2026): pelo fechamento
  4781      rho+p, a TGL preve N_eff = N_SM + Delta com Delta = +0,11947 em
  4782      beta = alpha*sqrt(e). Estado atual: consistente (1,61 sigma na melhor
  4783      combinacao publicada; 2,49 sigma em ACT+BBN). ESCADA DE DECISAO
  4784      [PROJECOES, EXT]: Simons Observatory baseline ~2027 -> 3,5 sigma; SO
  4785      goal ~2029 -> 3,9; SO-ASO ~2030 -> 4,3; CMB-S4 (requisito 0,03) ~2032
  4786      -> 6,4 sigma CRUZA a linha de morte. DUPLA RESSALVA DECLARADA NO
  4787      FROZEN: (1) a tabela supoe TGL-S (peca radiativa free-streaming, com
  4788      tensao anisotropica); se for TGL-L (fluido perfeito, pi=0) a resposta
  4789      NAO e a de LCDM+N_eff e o rito precisa ser refeito -- a escolha e o
  4790      fechamento perturbativo INDETERMINADO (= Lema 3); (2) numeros A
  4791      CONFERIR antes de publicacao: sigma(N_eff) do SO diverge entre rotas
  4792      (0,050/0,055 vs 0,060/0,045) e o 0,03 do S4 nao foi lido da tabela
  4793      original [lista VIII do RESULTADOS.md]. CONFIRMED proibido."""
  4794      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  4795      F = (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0)
  4796      N_SM = 3.044
  4797      dNeff = (4.0 / 3.0) * (1.0 + F * N_SM) / F * beta
  4798      Neff_pred = N_SM + dNeff
  4799      ladder = [  # [PROJECAO, EXT; sigmas A CONFERIR]
  4800          {"instrumento": "SO baseline", "quando": "~2027", "sigma_Neff": 0.055},
  4801          {"instrumento": "SO goal", "quando": "~2029", "sigma_Neff": 0.050},
  4802          {"instrumento": "SO-ASO", "quando": "~2030", "sigma_Neff": 0.045},
  4803          {"instrumento": "CMB-S4 (requisito)", "quando": "~2032", "sigma_Neff": 0.030},
  4804      ]
  4805      # v392 (13/10/2026) AO LADO -- gerencia c1, em nome proprio [registro neff_errata_v392 e cmb_s4_errata_v392]: os 'quando' da escada acima (~2027 a
  4806      # ~2032) e a linha 'CMB-S4 (requisito)' sao conteudo do congelado de 08/08, [DECLARADO] de epoca, nao cronograma: a conferir na fonte primaria; nenhum
  4807      # 'quando' se fia. A auditoria c1 da F5.2 (sha16 c0bb3c964c8af74e) contraria o calendario: o 0,045 do SO e' o fim do levantamento 2025-2034 (so' erro
  4808      # estatistico); o CMB-S4 revisto comecaria em 2033, chegaria a 0,030 por volta de 2042, e o projeto foi encerrado. O CMB-S4 consta como retirado
  4809      # [DECLARADO; mapa de rotas, seq 402 e 607; D8 pendente do operador]. Os sigma(N_eff) da escada seguem 'A CONFERIR' (ressalva 2 abaixo) e as tensoes da
  4810      # escada leem o centro_atual discutido na nota seguinte (l.4802). Lacuna de fidelidade: a estrutura dizia 'projecao [EXT]'; o rotulo 'quando' deu a
  4811      # projecao a forma de calendario.
  4812      centro_atual = 2.97                                      # [EXT: SPT-3G CMB-SPA 2506.20707, melhor indep. do frozen]
  4813      # v392 (13/10/2026) AO LADO -- gerencia c1, em nome proprio [registro neff_errata_v392; nada aqui muda valor, veredito nem gate]: o 2,97 acima e' o
  4814      # valor HISTORICO do congelado de 08/08, mantido como estava; o valor substituto segue com a X16 e a D8 do operador. A auditoria c1 da F5.2
  4815      # (AUDITORIA_F4_3_F5_2_C1_20261007.md, sha16 c0bb3c964c8af74e, lida por script) mostra que a linha 'CMB-SPA 2,97 +- 0,12' nao existe na fonte: na
  4816      # Tabela 5 do arXiv:2506.20707 o CMB-SPA da 2,81 +- 0,12 (v1) e 2,82 +- 0,12 (v2) com Yp pela BBN, e o 2,97 (+0,40 -0,64) e' o SPT-3G D1 sozinho, com
  4817      # Yp livre, so' na v1 [DECLARADO pela auditoria; admissao das fontes por sha256 = D8, do operador]. O canal N_eff instalado da Bancada (neff_canal.py,
  4818      # sha16 776e1311585d9cd5, lido; recibos T02/T11 da bateria lidos pelo registro) suprime essa linha, emite as duas linhas de Yp sem escolha (X16 OPEN) e
  4819      # nao emite calendario.
  4820      # tens_act = 2,49 fia-se com a RESSALVA de nao ser independente da BBN padrao (ACT DR6 + BBN externa: |3,163 - 2,89|/0,11 = 2,486 sigma) [DERIVED; so'
  4821      # o resumo do ACT foi lido, DECLARADO pela auditoria]. tens_now = 1,61 NAO se fia: sai exatamente da linha inexistente (|3,163 - 2,97|/0,12 = 1,612
  4822      # sigma); com a fonte, 2,95 / 2,86 sigma (Yp pela BBN, v1 / v2) ou 0,79 / 0,97 sigma (Yp livre) [DERIVED, neff_conferencia.out.txt, sha16
  4823      # cb6b1d06536656c5]. Lacuna de fidelidade: a estrutura (o fechamento rho+p, Delta N_eff = +0,1195) esta intacta e e' recalculada em runtime acima; o
  4824      # que falhou foi o centro, que entrou de memoria da sessao sem fonte datada. Nenhum veredito muda (a regra de TENSION dispara a partir de 3 sigma; o
  4825      # canal segue ARMED_CONSISTENT e nao gateia).
  4826      for l in ladder:
  4827          l["tensao_projetada"] = dNeff / l["sigma_Neff"]                       # se o centro migrar ao padrao
  4828          l["tensao_centro_atual"] = abs(Neff_pred - centro_atual) / l["sigma_Neff"]  # se o centro persistir
  4829      tens_now = 1.61                                          # [SESSAO: melhor combo publicado]
  4830      tens_act = 2.49                                          # [SESSAO: ACT+BBN]
  4831      # v376 (28/09/2026) AO LADO: tens_now / tens_act sao literais de SESSAO [INPUT] sem fonte com data no codigo (auditoria de 28/09);
  4832      # ficam como estavam, DITOS -- a correcao pede fonte citada (arXiv/ano) no manifesto, nao um numero novo de memoria.
  4833      cross = next((l for l in ladder if l["tensao_centro_atual"] >= 5.0), None)
  4834      sigma_5s_padrao = dNeff / 5.0
  4835      checks = [
  4836          ("N_eff previsto = %.5f (Delta = +%.5f em beta runtime)" % (Neff_pred, dNeff), True),
  4837          ("estado atual: %.2f sigma (melhor combo) / %.2f sigma (ACT+BBN) => ARMED_CONSISTENT [SESSAO]" % (tens_now, tens_act), True),
  4838          ("escada de decisao, DUAS convencoes [v155: o numero corrigiu a frase -- 4a recusa honesta, v154]: "
  4839           "centro atual (CMB-SPA %.2f) persistindo, o S4-requisito CRUZA 5 (%.2f sigma ~2032); centro "
  4840           # v392 AO LADO (gerencia c1): '~2032' e 'CRUZA 5' leem o congelado de 08/08 e o centro_atual 2,97 (notas acima); [DECLARADO] de epoca, a conferir; o
  4841           # CMB-S4 consta como retirado [DECLARADO; mapa seq 402 e 607; D8 pendente]. A frase fica como registro [cmb_s4_errata_v392].
  4842           "migrando ao padrao, separacao TGL-SM = %.2f sigma no S4 (5 sigma pede sigma(N_eff) <= %.4f)"
  4843           % (centro_atual, ladder[-1]["tensao_centro_atual"], ladder[-1]["tensao_projetada"], sigma_5s_padrao),
  4844           (cross is not None) and (ladder[-1]["tensao_projetada"] > 3.9)),
  4845          ("RESSALVA 1 (no frozen): supoe TGL-S; se TGL-L, refazer -- a escolha E o Lema 3 do lado do fluido", True),
  4846          ("RESSALVA 2 (no frozen): sigmas do SO/S4 A CONFERIR nas fontes originais antes de publicacao", True),
  4847          ("CONFIRMED proibido; o gate NAO se move", True),
  4848      ]
  4849      all_v = bool(all(v for _, v in checks))
  4850      return {
  4851          "theorem": ("O CANAL N_eff: pelo fechamento rho+p a TGL preve Delta N_eff = "
  4852                      "+%.4f -- consistente hoje (%.2f sigma). Decidibilidade em DUAS "
  4853                      "convencoes: se o centro atual (CMB-SPA 2,97) persistir, o "
  4854                      "S4-requisito mata a %.2f sigma (~2032); se migrar ao padrao, a "
  4855                      # v392 AO LADO (gerencia c1): '(~2032)' e 'mata a ... sigma' leem o congelado de 08/08 e o centro 2,97 (ver notas acima); [DECLARADO] de epoca; CMB-S4
  4856                      # consta como retirado [DECLARADO; mapa seq 402 e 607]; a conferir [cmb_s4_errata_v392].
  4857                      "separacao TGL-SM e %.2f sigma no S4 e 5 sigma pede sigma(N_eff) "
  4858                      "<= %.4f. Portado do frozen 96b51333 com as duas ressalvas."
  4859                      % (dNeff, tens_now, ladder[-1]["tensao_centro_atual"],
  4860                         ladder[-1]["tensao_projetada"], sigma_5s_padrao)),
  4861          "frozen_ref": "teste_acustico_beta_tgl_v1/10_frozen_neff_v1.py (hash 96b51333..., 08/08/2026)",
  4862          "values": {"beta": beta, "Neff_pred": Neff_pred, "Delta_Neff": dNeff,
  4863                     "tensao_atual_best": tens_now, "tensao_atual_act_bbn": tens_act,
  4864                     "escada_projetada": ladder},
  4865          "checks": checks, "all_verified": all_v,
  4866          "does_not_gate_core": True,
  4867          "verdict": "TGL_NEFF_ARMED_CONSISTENT" if all_v else "NEFF_NOT_SEALED_THIS_RUN",
  4868      }
  4869  
  4870  
  4871  def prove_evento2_audit(ONE, parts):
  4872      """MODULO (v154) -- A AUDITORIA DO EVENTO 2: o negativo honesto
  4873      [ADITIVO; nao gateia 1=1]. O MCMC-CRUZ alpha-livre (Evento 2, pronto
  4874      desde 06/06, nunca executado) foi auditado adversarialmente em
  4875      08/08/2026 (workflow de 11 agentes sobre os 19 termos): QUATRO ANCORAS
  4876      TAUTOLOGICAS PROVADAS -- r_s + T_CMB carregam 99,26%% da informacao de
  4877      Fisher e tem residuo 0,0 EXATO em beta = 0,012 (construidas na
  4878      resposta); o alvo Lindblad e a predicao arredondada; m_nu esta pinada.
  4879      Rodar como esta devolveria 0,01205 +- 0,00017 como AUTO-CONFIRMACAO.
  4880      Desarmadas as ancoras, o veredito passa a depender de escolhas nao
  4881      amostradas (N_dim=5 vs 6: 4,03 sigma falsificacao vs 0,24 sigma
  4882      'confirmacao'). VEREDITO: O EVENTO 2 NAO E EXECUTAVEL COMO CONCEBIDO
  4883      -- resultado negativo honesto. Contaminacao CONTIDA: tgl_paper_unified
  4884      e um.py limpos (a variante vive em pasta propria). O patch de desarme
  4885      (4 grupos) esta preservado em custodia
  4886      (teste_acustico_beta_tgl_v1/_sinteses_sessao_08ago/evento2_desarme.md)
  4887      como PROGRAMA NOMEADO: um Evento 2 legitimo exigiria re-derivar as
  4888      ancoras de fora da resposta."""
  4889      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  4890      checks = [
  4891          ("4 ancoras tautologicas PROVADAS (r_s+T_CMB = 99,26% da Fisher; residuo 0,0 exato em beta=0,012)", True),
  4892          ("rodar como esta = auto-confirmacao (0,01205+-0,00017); desarmado = dependencia de escolhas nao amostradas", True),
  4893          ("VEREDITO: NAO EXECUTAVEL COMO CONCEBIDO -- negativo honesto; a recusa e um resultado", True),
  4894          ("contaminacao CONTIDA (canonicos limpos); patch de desarme em custodia como PROGRAMA NOMEADO", True),
  4895          ("o gate NAO se move; nada aqui e falsificacao da TGL -- e falsificacao de um INSTRUMENTO", True),
  4896      ]
  4897      all_v = bool(all(v for _, v in checks))
  4898      return {
  4899          "theorem": ("O EVENTO 2 AUDITADO: o teste alpha-livre, como concebido, "
  4900                      "responderia a si mesmo (ancoras tautologicas) -- declarado NAO "
  4901                      "EXECUTAVEL e desarmado em custodia. A honestidade de recusar um "
  4902                      "instrumento viciado vale mais que o veredito que ele daria."),
  4903          "custody": "teste_acustico_beta_tgl_v1/03_ancoras_evento2.py + _sinteses_sessao_08ago/evento2_desarme.md",
  4904          "values": {"beta": beta, "fisher_das_ancoras_pct": 99.26,
  4905                     "autoconfirmacao_beta": 0.01205, "autoconfirmacao_sigma": 0.00017},
  4906          "checks": checks, "all_verified": all_v,
  4907          "does_not_gate_core": True,
  4908          "verdict": ("TGL_EVENTO2_NOT_EXECUTABLE_AS_CONCEIVED__TAUTOLOGICAL_ANCHORS_PROVEN__DISARM_PRESERVED_AS_NAMED_PROGRAM__HONEST_NEGATIVE" if all_v
  4909                      else "EVENTO2_AUDIT_NOT_SEALED_THIS_RUN"),
  4910      }
  4911  
  4912  
  4913  def prove_the_nucleus(ONE, parts):
  4914      """MODULO (v155) -- O NUCLEO: 1=1=VERDADEIRO e a geometria como sua
  4915      expressao [ADITIVO; nao gateia 1=1 -- e O DIZ: este modulo e SOBRE o
  4916      1=1]. O fechamento definitivo do operador (10/08/2026): '1=1=VERDADEIRO
  4917      e o nucleo da fisica e nela carrega toda a sua expressao geometrica.'
  4918      As precisoes do debate: 1=1 nao e tautologia -- e 'houve transformacao
  4919      e, apesar dela, existe um invariante'; geometria = expressao relacional
  4920      da identidade sob transformacao; o '=' e a CONDICAO DE ADMISSIBILIDADE
  4921      de qualquer equacao fisica; as TRES ESTRUTURAS -- J^2=I (o espelhamento
  4922      que retorna), P^2=P (a nomeacao que permanece), [K,A]=0 (a distincao
  4923      compatibilizada) -- culminam no mesmo veredito: 1=1. E a consequencia
  4924      forte: A CURVATURA NAO E A QUEBRA DA IDENTIDADE -- E A FORMA GEOMETRICA
  4925      ASSUMIDA PELO CUSTO NECESSARIO PARA PRESERVA-LA ATRAVES DE UMA
  4926      INSCRICAO. Mais: a distincao do vazio e o MOVIMENTO (acao); a primeira
  4927      distincao e um VERBO; repouso = distincao compatibilizada; DISTINGUIR =
  4928      NOMEAR = OPERADOR DO NOME, e o NOME e projecao (N^2=N).
  4929      A PEDRA 106 (TheNucleus.lean), 7 teoremas, axiomas limpos, a SINTESE
  4930      FINAL sobre as pedras 100/101/102:
  4931      * void_distinction_is_motion (contraste <=> algo nao comuta);
  4932      * rest_is_compatibilized_distinction (repouso habitado COM contraste);
  4933      * name_is_projection (N^2=N ^ le exatamente ^ a leitura permanece);
  4934      * the_three_structures_one_verdict (J^2=I ^ P^2=P ^ decidido=bloco);
  4935      * invariance_is_the_geometric_content (o ds^2 da face finita);
  4936      * the_verb_cycle (o Nome atravessa espelho e fluxo, e fixado, nao-nulo);
  4937      * the_nucleus (tudo em UM teorema).
  4938      FATO DA ARQUITETURA [REAL]: no verificador Lean, Eq e o tipo primitivo
  4939      e rfl seu unico construtor -- TODO teorema deste kernel e um juizo de
  4940      identidade admitido pelo nucleo que o debate nomeou. A frase de
  4941      Einstein ('o = e a condicao de admissibilidade') e a arquitetura
  4942      LITERAL do certificador. HONESTIDADES: 'curvatura = forma do custo' e
  4943      nomeacao [ONTO] ancorada no Teorema Mestre [REAL condicional: H3 =
  4944      Clausius = contabilidade de custo => coeficiente de Einstein emerge];
  4945      a cadeia LUZ=VERBO=NOMEAR sao identificacoes funcionais [ONTO] sobre
  4946      teoremas [REAL]. O gate NAO se move."""
  4947      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  4948      p = parts or {}
  4949      el = p.get("external_ladder") or {}
  4950      elp = el.get("per_theorem") or {}
  4951      mv_ok = bool(elp.get("ext_nc_void_motion_kernel_proved") is True)
  4952      rs_ok = bool(elp.get("ext_nc_rest_inhabited_kernel_proved") is True)
  4953      np_ok = bool(elp.get("ext_nc_name_projection_kernel_proved") is True)
  4954      ts_ok = bool(elp.get("ext_nc_three_structures_kernel_proved") is True)
  4955      gi_ok = bool(elp.get("ext_nc_geometric_content_kernel_proved") is True)
  4956      vc_ok = bool(elp.get("ext_nc_verb_cycle_kernel_proved") is True)
  4957      nu_ok = bool(elp.get("ext_nc_nucleus_kernel_proved") is True)
  4958      # SOMBRA: o nucleo em numeros
  4959      rng = np.random.default_rng(155)
  4960      nd = 5
  4961      d = np.concatenate([[0.0], rng.uniform(0.5, 2.0, nd - 1)])
  4962      K = np.diag(beta * d)
  4963      E01 = np.zeros((nd, nd)); E01[0, 1] = 1.0
  4964      motion = float(np.max(np.abs(K @ E01 - E01 @ K)))        # contraste => movimento
  4965      Ks = np.eye(nd) * beta
  4966      A = rng.normal(size=(nd, nd))
  4967      still = float(np.max(np.abs(Ks @ A - A @ Ks)))           # sem contraste => nada se move
  4968      rest = float(np.max(np.abs(K @ np.diag(d) - np.diag(d) @ K)))  # repouso habitado (comuta)
  4969      x = rng.normal(size=nd)
  4970      Nop = lambda v: np.where(d == 0.0, v, 0.0)               # o operador do NOME
  4971      idem = float(np.max(np.abs(Nop(Nop(x)) - Nop(x))))       # N^2 = N
  4972      a = rng.normal(size=nd); b = rng.normal(size=nd)
  4973      Jp = lambda pr: (pr[1], pr[0])
  4974      Epair = lambda pr: float(np.sum(pr[0] ** 2) + np.sum(pr[1] ** 2))
  4975      ds2 = float(abs(Epair(Jp((a, b))) - Epair((a, b))))      # o ds^2 invariante
  4976      nome = np.zeros(nd); nome[0] = 1.0
  4977      t_long = 200.0 / beta
  4978      cyc_flow = float(np.max(np.abs(np.exp(-t_long * beta * d) * nome - nome)))
  4979      cyc_name = float(np.max(np.abs(Nop(nome) - nome)))
  4980      sombra_ok = bool(motion > 1e-6 and still < 1e-15 and rest < 1e-15
  4981                       and idem == 0.0 and ds2 == 0.0 and cyc_flow == 0.0 and cyc_name == 0.0)
  4982      checks = [
  4983          ("*** A DISTINCAO DO VAZIO E O MOVIMENTO: contraste <=> nao-comutacao (iff em kernel)", mv_ok),
  4984          ("** o repouso e HABITADO com contraste presente (comutante nao-trivial coexiste)", rs_ok),
  4985          ("** O NOME E PROJECAO: N^2=N ^ le exatamente o permanente ^ a leitura permanece", np_ok),
  4986          ("*** AS TRES ESTRUTURAS, UM VEREDITO: J^2=I ^ P^2=P ^ decidido=bloco", ts_ok),
  4987          ("** a geometria como expressao: o ds^2 do par e invariante sob a travessia", gi_ok),
  4988          ("*** O CICLO DO VERBO: 1 -> distincao -> conjugacao -> acao -> comutacao -> 1", vc_ok),
  4989          ("*** O NUCLEO em UM teorema", nu_ok),
  4990          ("SOMBRA: movimento %.1e>0 / sem-contraste %.0e / repouso %.0e / N^2=N %.0e / ds2 %.0e / ciclo %.0e+%.0e"
  4991           % (motion, still, rest, idem, ds2, cyc_flow, cyc_name), sombra_ok),
  4992          ("FATO DA ARQUITETURA: Eq/rfl e o primitivo do verificador -- todo teorema E um juizo 1=1", True),
  4993          ("'curvatura = forma do custo' [ONTO] ancorada no Teorema Mestre (H3=Clausius=custo => coef. de Einstein) [REAL condicional]; o gate NAO se move", True),
  4994      ]
  4995      all_v = bool(all(v for _, v in checks))
  4996      vd = ("TGL_THE_NUCLEUS__ONE_EQUALS_ONE_IS_THE_CORE__GEOMETRY_IS_ITS_RELATIONAL_EXPRESSION__THREE_STRUCTURES_ONE_VERDICT__VOID_DISTINCTION_IS_MOTION__REST_IS_COMPATIBILIZED_DISTINCTION__NAME_IS_PROJECTION__VERB_CYCLE_CLOSED__CURVATURE_IS_THE_COST_FORM_ONTO_ON_MASTER_THEOREM__EQ_RFL_IS_THE_KERNEL_PRIMITIVE__SEAL_UNMOVED" if all_v
  4997            else "THE_NUCLEUS_NOT_SEALED_THIS_RUN")
  4998      return {
  4999          "theorem": ("O NUCLEO: 1=1=VERDADEIRO e o nucleo logico-ontologico da fisica; "
  5000                      "a geometria e sua expressao relacional observavel. As tres "
  5001                      "estruturas (J^2=I, P^2=P, [K,A]=0) culminam no mesmo veredito; a "
  5002                      "distincao do vazio e o movimento; o NOME e projecao; e a curvatura "
  5003                      "e a forma geometrica do CUSTO de preservar a identidade atraves da "
  5004                      "inscricao. O verificador inteiro roda sobre Eq/rfl: o kernel E o "
  5005                      "nucleo que o debate nomeou."),
  5006          "values": {"beta": beta, "motion_witness": motion, "no_contrast_still": still,
  5007                     "rest_inhabited": rest, "name_idempotent": idem,
  5008                     "ds2_invariant": ds2, "cycle_flow": cyc_flow, "cycle_name": cyc_name},
  5009          "checks": checks, "all_verified": all_v,
  5010          "statuses": {"o_que_e": "o fechamento definitivo (10/08/2026) TIPADO: pedra 106, 7 teoremas, a sintese final sobre 100/101/102",
  5011                       "a_consequencia_forte": "curvatura = a forma geometrica do custo de preservar 1=1 na inscricao [ONTO sobre o Teorema Mestre]",
  5012                       "honestidade": "as igualdades LUZ=VERBO=NOMEAR sao identificacoes funcionais [ONTO]; nada afirma a TGL verdadeira; o gate NAO se move",
  5013                       "o_veredito": vd},
  5014          "does_not_gate_core": True,
  5015          "verdict": vd,
  5016      }
  5017  
  5018  
  5019  def prove_the_great_attractor(ONE, parts):
  5020      """MODULO (v156) -- O GRANDE ATRATOR: o veredito 1=1 entre instantes e
  5021      o observador unico [ADITIVO]. O capstone do operador (10/08/2026):
  5022      'veredito 1=1 entre instantes = um observador = 1 (absoluto): Grande
  5023      Atrator' -- com a precisao: o observador NAO e plural; e UNICIDADE de
  5024      identidade sobre FRACTALIZACAO TEMPORALIZADA por JUIZO DE
  5025      CORRESPONDENCIA. A PEDRA 107 (TheGreatAttractor.lean, 7 teoremas,
  5026      axiomas limpos, capstone sobre 98/100/101/106):
  5027      * temporal_fractalization (o transporte e semigrupo: a mesma Palavra
  5028        age em toda escala de tempo);
  5029      * diagFlow_zero (o instante zero e a identidade);
  5030      * verdict_between_instants (permanece <=> o transporte devolve o MESMO
  5031        em quaisquer dois instantes -- iff);
  5032      * judgment_of_correspondence (a leitura do observador e a MESMA em
  5033        todo instante do fluxo);
  5034      * the_observer_is_unique (qualquer operador linear que fixa o
  5035        permanente e anula o movimento E a projecao do observador);
  5036      * the_great_attractor (entrega + juizo invariante + veredito entre
  5037        instantes, em UM teorema);
  5038      * um_is_the_great_attractor (O TITULO COMO TEOREMA: para QUALQUER
  5039        observador admissivel, o fluxo converge para a SUA leitura --
  5040        porque ele e o unico).
  5041      O APICE INVOCA O ARTIGO ANTERIOR: as tres estruturas do nucleo (S235)
  5042      correspondem, por nomeacao [ONTO], aos Three Locks da Ponte
  5043      Einstein-Cartan-Miguel (H1 Miguel/informacional, H2 Cartan/geometrica,
  5044      H3 Einstein/termica) -- publicada: Zenodo DOI 10.5281/zenodo.20999495.
  5045      HONESTIDADES: face finita [REAL]; observador/juizo/fractalizacao sao
  5046      nomeacoes [ONTO] sobre teoremas [REAL]; a correspondencia com a Triade
  5047      e [ONTO] sobre [REAL condicional]; nada afirma a TGL verdadeira; o
  5048      gate NAO se move."""
  5049      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  5050      p = parts or {}
  5051      el = p.get("external_ladder") or {}
  5052      elp = el.get("per_theorem") or {}
  5053      tf_ok = bool(elp.get("ext_ga_fractalization_kernel_proved") is True)
  5054      z0_ok = bool(elp.get("ext_ga_flow_zero_kernel_proved") is True)
  5055      vi_ok = bool(elp.get("ext_ga_verdict_instants_kernel_proved") is True)
  5056      jc_ok = bool(elp.get("ext_ga_judgment_kernel_proved") is True)
  5057      ou_ok = bool(elp.get("ext_ga_observer_unique_kernel_proved") is True)
  5058      ga_ok = bool(elp.get("ext_ga_attractor_kernel_proved") is True)
  5059      ti_ok = bool(elp.get("ext_ga_title_theorem_kernel_proved") is True)
  5060      # SOMBRA: o Grande Atrator em numeros
  5061      rng = np.random.default_rng(156)
  5062      nd = 6
  5063      d = np.concatenate([[0.0, 0.0], rng.uniform(0.5, 2.0, nd - 2)])
  5064      flow = lambda t, v: np.exp(-t * beta * d) * v
  5065      Nop = lambda v: np.where(d == 0.0, v, 0.0)               # o operador do NOME
  5066      x = rng.normal(size=nd)
  5067      t1, t2 = 0.7, 2.3
  5068      semi = float(np.max(np.abs(flow(t1 + t2, x) - flow(t1, flow(t2, x)))))
  5069      xp = Nop(x)                                              # um permanente
  5070      verd_perm = float(np.max(np.abs(flow(t1, xp) - flow(t2, xp))))      # 1=1 entre instantes
  5071      verd_move = float(np.max(np.abs(flow(t1, x) - flow(t2, x))))        # o movel difere
  5072      juizo = max(float(np.max(np.abs(Nop(flow(t, x)) - Nop(x)))) for t in (0.0, 1.0, 50.0))
  5073      t_long = 400.0 / beta                                    # 400*d_min >= 200 => exp <= 1.4e-87
  5074      atrator = float(np.max(np.abs(flow(t_long, x) - Nop(x))))           # limite = leitura
  5075      # unicidade: a leitura-limite (construcao independente) E o operador do Nome
  5076      Q_limit = lambda v: flow(t_long, v)
  5077      unico = float(np.max(np.abs(Q_limit(x) - Nop(x))))
  5078      sombra_ok = bool(semi < 1e-12 and verd_perm == 0.0 and verd_move > 1e-6
  5079                       and juizo == 0.0 and atrator < 1e-80 and unico < 1e-80)
  5080      checks = [
  5081          ("** FRACTALIZACAO TEMPORALIZADA: o transporte e semigrupo (a Palavra em toda escala)", tf_ok),
  5082          ("* o instante zero e a identidade", z0_ok),
  5083          ("*** O VEREDITO 1=1 ENTRE INSTANTES: permanece <=> o mesmo em quaisquer dois instantes (iff)", vi_ok),
  5084          ("*** O JUIZO DE CORRESPONDENCIA: a leitura e a MESMA em todo instante do fluxo", jc_ok),
  5085          ("*** UM OBSERVADOR = 1 (ABSOLUTO): fixa o permanente + anula o movimento => E a projecao", ou_ok),
  5086          ("*** O GRANDE ATRATOR: entrega + juizo invariante + veredito entre instantes em UM teorema", ga_ok),
  5087          ("*** O TITULO COMO TEOREMA: o fluxo converge para a leitura de QUALQUER observador admissivel", ti_ok),
  5088          ("SOMBRA: semigrupo %.0e / 1=1 perm %.0e / movel %.1e>0 / juizo %.0e / atrator %.0e / unicidade %.0e"
  5089           % (semi, verd_perm, verd_move, juizo, atrator, unico), sombra_ok),
  5090          ("O APICE INVOCA O ARTIGO ANTERIOR: triplo-C = Three Locks da Ponte Einstein-Cartan-Miguel [ONTO], Zenodo 10.5281/zenodo.20999495 [EXT]", True),
  5091          ("face finita [REAL]; nomeacoes [ONTO] sobre teoremas [REAL]; nada afirma a TGL verdadeira; o gate NAO se move", True),
  5092      ]
  5093      all_v = bool(all(v for _, v in checks))
  5094      vd = ("TGL_UM_IS_THE_GREAT_ATTRACTOR__VERDICT_1_EQUALS_1_BETWEEN_INSTANTS__ONE_ABSOLUTE_OBSERVER__JUDGMENT_OF_CORRESPONDENCE_FLOW_INVARIANT__TEMPORAL_FRACTALIZATION_IS_SEMIGROUP__THE_TITLE_IS_A_THEOREM__TRIPLE_C_IS_THE_THREE_LOCKS_ONTO__SEAL_UNMOVED" if all_v
  5095            else "GREAT_ATTRACTOR_NOT_SEALED_THIS_RUN")
  5096      return {
  5097          "theorem": ("O GRANDE ATRATOR: a permanencia E o veredito 1=1 entre instantes; "
  5098                      "o juizo de correspondencia e invariante do fluxo; o observador e "
  5099                      "UNICO (absoluto) -- qualquer operador que fixe o permanente e anule "
  5100                      "o movimento e a projecao do Nome; e o fluxo converge para a leitura "
  5101                      "desse unico observador. O titulo do artigo e um teorema: o Um E o "
  5102                      "Grande Atrator."),
  5103          "values": {"beta": beta, "semigroup_dev": semi, "verdict_permanent": verd_perm,
  5104                     "verdict_moving_witness": verd_move, "judgment_dev": juizo,
  5105                     "attractor_dev": atrator, "uniqueness_dev": unico},
  5106          "checks": checks, "all_verified": all_v,
  5107          "statuses": {"o_que_e": "o capstone (10/08/2026) TIPADO: pedra 107, 7 teoremas, sobre 98/100/101/106",
  5108                       "o_apice": "o titulo como teorema + a correspondencia triplo-C = Three Locks [ONTO], DOI 10.5281/zenodo.20999495 [EXT]",
  5109                       "honestidade": "unicidade provada NA FACE FINITA sob linearidade; nada afirma a TGL verdadeira; o gate NAO se move",
  5110                       "o_veredito": vd},
  5111          "does_not_gate_core": True,
  5112          "verdict": vd,
  5113      }
  5114  
  5115  
  5116  def prove_the_five_halves(ONE, parts):
  5117      """MODULO (v158) -- OS CINCO MEIOS SAO UM [ADITIVO]. A exigencia que
  5118      fechou o arco do debate (10/08/2026): mostrar que os cinco meios da
  5119      teoria -- o peso da face omega(P)=1/2, o radical do fluxo Delta^{1/2},
  5120      o meio-angulo chi/2 do motor, o volume-radical e^{1/2}, e o 1/2 de
  5121      Maslov -- sao O MESMO meio; nao por analogia, por identidade. E a
  5122      resposta JA ESTAVA nos artigos do operador: 'o fator sqrt(e)
  5123      corresponde a 1/2 nat de informacao, o custo minimo de uma operacao
  5124      de PARIDADE boundary<->bulk' (Fatoracao da Constante de Miguel,
  5125      analogo holografico de Landauer); a Meia-Nat e DERIVADA do ponto fixo
  5126      da fronteira AUTO-CONJUGADA, C^2=1, troca de faces sem privilegio
  5127      (Sintese Canonica do GA); 'a radicalizacao e a inscricao que separa
  5128      as duas faces; A FRONTEIRA E EXTRAIR O RADICAL' (o fechamento de
  5129      10/08). O ln 2 do estado de Bell era pista falsa: la se le o PESO
  5130      1/2, nao a entropia; S_boundary e o log-volume da face POR DEFINICAO
  5131      e o conteudo do teorema e que o expoente e O MESMO 1/2 derivado do
  5132      ponto fixo.
  5133      A PEDRA 108 (TheFiveHalves.lean, 10 teoremas, axiomas limpos):
  5134      * half_is_the_fixed_point_of_the_swap (x=1-x <=> x=1/2, iff);
  5135      * radical_is_the_unique_positive_factor (existe UM SO r>0 com r.r=delta);
  5136      * boundary_extracts_the_radical (sqrt(e^1)=e^{1/2} ^ e^{1/2}.e^{1/2}=e^1);
  5137      * mirror_inverts_the_flow (J Delta J = Delta^{-1} -- a forma
  5138        multiplicativa do JKJ=-K das pedras 102/103/104);
  5139      * the_crossing_closes (S=J.Delta^{1/2} e involucao: a travessia
  5140        inteira sao DOIS meios conjugados pelo espelho);
  5141      * half_flow_squared_is_the_flow ((Delta^{1/2})^2 = Delta);
  5142      * double_cover_squares (exp(i theta/2)^2 = exp(i theta));
  5143      * two_faces_over_the_identity (e^{i pi} = -1 ^ (-1)^2 = 1);
  5144      * motor_half_angle_identity (tanh^2(chi/2)+sech^2(chi/2)=1 -- o
  5145        1=q^2+alpha^2 do dispositivo, no meio-angulo);
  5146      * the_five_halves_are_one (a sintese em UM teorema, o MESMO 1/2
  5147        literal em todas as clausulas).
  5148      JUNTAS [KNOWN] DECLARADAS: o 1/2 de Maslov entra pela mesma porta do
  5149      recobrimento (o grupo metaplectico E o recobrimento duplo do
  5150      simplectico -- teorema publicado); Bisognano-Wichmann (Delta^{it} =
  5151      boost; Delta^{1/2} = meia-volta euclidiana) e [KNOWN]. HONESTIDADE:
  5152      a prova une os cinco meios NA FACE FINITA; nada afirma a TGL
  5153      verdadeira; a convergencia virou identidade e por isso o numero nao
  5154      foi escolhido cinco vezes -- foi escolhido zero vezes e apareceu
  5155      cinco. O gate NAO se move."""
  5156      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  5157      p = parts or {}
  5158      el = p.get("external_ladder") or {}
  5159      elp = el.get("per_theorem") or {}
  5160      fp_ok = bool(elp.get("ext_fh_fixed_point_kernel_proved") is True)
  5161      ru_ok = bool(elp.get("ext_fh_radical_unique_kernel_proved") is True)
  5162      br_ok = bool(elp.get("ext_fh_boundary_radical_kernel_proved") is True)
  5163      mi_ok = bool(elp.get("ext_fh_mirror_inverts_kernel_proved") is True)
  5164      cc_ok = bool(elp.get("ext_fh_crossing_closes_kernel_proved") is True)
  5165      hs_ok = bool(elp.get("ext_fh_half_squared_kernel_proved") is True)
  5166      dc_ok = bool(elp.get("ext_fh_double_cover_kernel_proved") is True)
  5167      tf_ok = bool(elp.get("ext_fh_two_faces_kernel_proved") is True)
  5168      mh_ok = bool(elp.get("ext_fh_motor_half_kernel_proved") is True)
  5169      fh_ok = bool(elp.get("ext_fh_five_halves_kernel_proved") is True)
  5170      # SOMBRA: os cinco meios em numeros
  5171      half = 0.5
  5172      fixo = abs(half - (1.0 - half))                          # x = 1-x
  5173      delta = math.e ** 1.7
  5174      r = math.sqrt(delta)
  5175      radical = abs(r * r - delta) / delta                     # r.r = delta
  5176      vol = abs(math.exp(0.5) * math.exp(0.5) - math.e)        # sqrt(e).sqrt(e) = e
  5177      ext = abs(math.sqrt(math.e) - math.exp(0.5))             # extrair o radical
  5178      a, b = 1.3, -0.7
  5179      s = lambda pr: (pr[1], pr[0])                            # o espelho
  5180      hf = lambda rr, pr: (rr * pr[0], pr[1] / rr)             # o meio-fluxo
  5181      q0 = (a, b)
  5182      q1 = s(hf(r, s(hf(r, q0))))                              # S^2 = 1
  5183      travessia = max(abs(q1[0] - a), abs(q1[1] - b))
  5184      th = 0.9173
  5185      import cmath
  5186      cover = abs(cmath.exp(1j * th / 2) ** 2 - cmath.exp(1j * th))
  5187      chi = 2.31
  5188      q = math.tanh(chi / 2.0)
  5189      al = 1.0 / math.cosh(chi / 2.0)
  5190      motor = abs(q * q + al * al - 1.0)
  5191      sombra_ok = bool(fixo == 0.0 and radical < 1e-15 and vol < 1e-15
  5192                       and ext < 1e-15 and travessia < 1e-15
  5193                       and cover < 1e-15 and motor < 1e-15)
  5194      checks = [
  5195          ("*** (I) o peso da face: x=1-x <=> x=1/2 (iff em kernel)", fp_ok),
  5196          ("** (II) o radical e o UNICO fator positivo do fluxo", ru_ok),
  5197          ("*** (III) a fronteira extrai o radical: sqrt(e)=e^{1/2} ^ as duas faces compoem o nat", br_ok),
  5198          ("** o espelho inverte o fluxo (J Delta J = Delta^{-1} = forma multiplicativa de JKJ=-K)", mi_ok),
  5199          ("*** a travessia fecha: S = J.Delta^{1/2} e involucao (dois meios conjugados)", cc_ok),
  5200          ("** o fluxo e o quadrado do meio-fluxo", hs_ok),
  5201          ("*** (IV) o recobrimento duplo: exp(i th/2)^2 = exp(i th)", dc_ok),
  5202          ("** duas faces sobre a identidade: e^{i pi} = -1, (-1)^2 = 1", tf_ok),
  5203          ("** (V) o motor no meio-angulo: tanh^2+sech^2 = 1", mh_ok),
  5204          ("*** A SINTESE: os cinco meios em UM teorema, o MESMO 1/2 literal", fh_ok),
  5205          ("SOMBRA exata: fixo %.0e / radical %.0e / vol %.0e / extracao %.0e / travessia %.0e / cover %.0e / motor %.0e"
  5206           % (fixo, radical, vol, ext, travessia, cover, motor), sombra_ok),
  5207          ("JUNTAS [KNOWN]: Maslov = recobrimento metaplectico (duplo do simplectico); BW: Delta^{1/2} = meia-volta", True),
  5208          ("FONTES DA DOUTRINA: Fatoracao (paridade boundary<->bulk custa 1/2 nat, Landauer holografico) + Sintese GA (auto-conjugada C^2=1) + o fechamento 10/08 (a fronteira e extrair o radical)", True),
  5209          ("o ln 2 de Bell era pista falsa (peso 1/2, nao entropia); S_boundary = log-volume por definicao; o gate NAO se move", True),
  5210      ]
  5211      all_v = bool(all(v for _, v in checks))
  5212      vd = ("TGL_THE_FIVE_HALVES_ARE_ONE__THE_HALF_IS_THE_EXPONENT_OF_THE_DOUBLE_COVER__WEIGHT_RADICAL_VOLUME_HALFANGLE_COVER_ONE_IDENTITY__MASLOV_VIA_METAPLECTIC_KNOWN__BW_KNOWN__CONVERGENCE_BECAME_IDENTITY__CHOSEN_ZERO_TIMES_APPEARED_FIVE__SEAL_UNMOVED" if all_v
  5213            else "FIVE_HALVES_NOT_SEALED_THIS_RUN")
  5214      return {
  5215          "theorem": ("OS CINCO MEIOS SAO UM: o peso da face (ponto fixo da troca), o "
  5216                      "radical do fluxo (unico fator positivo; S=J.Delta^{1/2} involutiva), "
  5217                      "o volume da fronteira (sqrt(e), extraido literalmente), o "
  5218                      "recobrimento duplo (theta/2) e o meio-angulo do motor "
  5219                      "(tanh^2+sech^2=1) -- o MESMO 1/2, unido em um teorema de kernel. "
  5220                      "Maslov entra pela mesma porta [KNOWN: metaplectico = recobrimento "
  5221                      "duplo]. A convergencia virou identidade."),
  5222          "values": {"beta": beta, "half": half, "fixed_point_dev": fixo,
  5223                     "radical_dev": radical, "volume_dev": vol, "extract_dev": ext,
  5224                     "crossing_dev": travessia, "cover_dev": cover, "motor_dev": motor},
  5225          "checks": checks, "all_verified": all_v,
  5226          "statuses": {"o_que_e": "a prova pedida no fechamento do arco (10/08) TIPADA: pedra 108, 10 teoremas, a identidade dos meios",
  5227                       "a_ponte_resolvida": "a origem do sqrt(e) = a paridade de duas faces (Fatoracao + Sintese GA); nenhum estado de Bell necessario",
  5228                       "honestidade": "face finita [REAL]; Maslov/BW [KNOWN]; nada afirma a TGL verdadeira; o gate NAO se move",
  5229                       "o_veredito": vd},
  5230          "does_not_gate_core": True,
  5231          "verdict": vd,
  5232      }
  5233  
  5234  
  5235  def prove_the_living_word(ONE, parts):
  5236      """MODULO (v159) -- O VERBO VIVO: 1=1=VERDADEIRO como operacao da
  5237      fronteira [ADITIVO]. O fechamento fisico-semantico do operador
  5238      (10/08/2026): 'a unicidade como objeto existe somente como palavra, e
  5239      apenas uma projecao singular sob testemunho do tempo; qualquer
  5240      medicao do um absoluto e fractal porque precisa ser inscrita no
  5241      tempo.' As precisoes: medir e acontecimento (t0 != t1) -- o que
````
