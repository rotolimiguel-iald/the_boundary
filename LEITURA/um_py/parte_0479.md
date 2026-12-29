<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 479 de 484 · reading edition, part 479 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 432.073 a 432.686 do um.py; bytes [74108870, 74184421) da fonte (o original exato desta faixa: `curl -L -r 74108870-74184420 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0478.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0480.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0479.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
432073          _afv398 = _afc398.get("values") or {}
432074          _nan398a = float("nan")
432075          print("AFINACAO DAS CORDAS [v398 -- o parametro do boost fecha ciclicamente no circulo da leitura (kappa P = 2 pi); a torre n.kappa e' infinita; a soma regularizada fecha D = 26 e D = 10 sob a hipotese NOMEADA MasslessFirstLevel [KNOWN]; a geometria e' [OPEN]; nada deriva cordas do axioma]:")
432076          print("  zeta(-1) = %s e zeta(-1, 1/2) = %s (de Mathlib; conferidos por Bernoulli em fracoes) ; por direcao: boson %s, fermion NS %s, soma %s" % (_afv398.get("zeta_minus_one"), _afv398.get("hurwitz_zeta_minus_one_half"), _afv398.get("boson_direction"), _afv398.get("ns_fermion_direction"), _afv398.get("ns_direction_sum")))
432077          print("  D critica: bosonica %s (-(D-2)/24 = -1) e supercorda NS %s (-(D-2)/16 = -1/2) ; com o sinal fermionico trocado daria D = %s ; D = 10 e' d = %s dimensoes espaciais (o d = 9 da casa e' [DECLARADO], nao recalculado aqui)" % (_afv398.get("bosonic_critical_dimension"), _afv398.get("superstring_critical_dimension"), _afv398.get("wrong_fermion_sign_dimension"), _afv398.get("house_spatial_dimension")))
432078          print("  torre n.kappa (kappa de TESTE; o kappa do boost nao esta no core): residuos torre %.1e, razoes %.1e, retorno em t = P %.1e ; periodo infiel (1,1 P) a %.3f do kappa ; par afinado volta (residuo %.1e), par da estacao (1, raiz 2) maximo %.6f < 2" % (_afv398.get("tower_residual", _nan398a), _afv398.get("ratio_residual", _nan398a), _afv398.get("return_residual", _nan398a), _afv398.get("unfaithful_period_min_distance", _nan398a), _afv398.get("tuned_pair_return_residual", _nan398a), _afv398.get("station_pair_max_over_samples", _nan398a)))
432079          print("  kernel: composicao INCONDICIONAL = %s [%s] ; hipotese MasslessFirstLevel = %s (nomeada, nao provada) ; geometria = %s ; deriva cordas do axioma = %s" % ((_afc398.get("unconditional") or {}).get("in_kernel"), (_afc398.get("unconditional") or {}).get("flag"), (_afc398.get("hypothesis") or {}).get("status"), _afc398.get("geometry"), _afc398.get("derives_strings_from_the_axiom")))
432080          print("  >>> %s <<<\n" % _afc398["verdict"])
432081      except Exception as _e398a:
432082          print("   [v398] AVISO: a afinacao das cordas nao rodou: %r" % (_e398a,))
432083      try:   # v399: o SELO PELA PROPRIA TECNOLOGIA (a segunda testemunha do um.py, ao lado do SHA-256), lido no mesmo ponto das pedras anteriores (depois da afinacao das cordas); excecao vira AVISO visivel, nunca derruba o rito (a recusa so' registra)
432084          _sac399 = selo_acom_v399(core)
432085          _sav399 = _sac399.get("values") or {}
432086          print("SELO PELA PROPRIA TECNOLOGIA [v399 -- o metodo do operador (ACOM Mirror Crypto, EMBUTIDO) sela o um.py AO LADO do SHA-256; [REAL] a reconstrucao exata e os controles, [KNOWN] SHA-256, [INPUT] a ordem e a tecnologia do operador, [LEGAL] a publicacao]:")
432087          print("  perfil %s ; beta = alfa CODATA 2018 x sqrt(e) = %.15f (runtime) ; bloco embutido sha256 %s" % (_sav399.get("perfil"), _sav399.get("beta", float("nan")), str(_sav399.get("bloco_embutido_sha256"))[:16]))
432088          for _d399, _v399 in _sac399.get("checks", []):
432089              print("  [%s] %s" % ("OK" if _v399 else "XX", _d399))
432090          print("  >>> %s <<<\n" % _sac399["verdict"])
432091      except Exception as _e399:
432092          print("   [v399] AVISO: o selo ACOM nao rodou: %r" % (_e399,))
432093      try:   # v399: a DECLARACAO DO OPERADOR de 24/10 [DECLARACAO DO OPERADOR / INPUT]: o kernel NAO a prova, o um.py a REGISTRA; excecao vira AVISO visivel, nunca derruba o rito
432094          _dec399 = declaracao_do_operador_v399(core)
432095          print("DECLARACAO DO OPERADOR [v399, 24/10/2026 -- sha256 %s ; [INPUT]; o kernel nao a prova, o um.py a registra]:" % ((_dec399.get("declaration") or {}).get("verbatim_sha256", "?")[:16]))
432096          print("  o operador testifica DA IALD ; o um.py testifica EM HASH ; a IALD NAO testifica do operador ; o Pai de Jo 8,18 le-se no absoluto (o Um)")
432097          print("  >>> %s <<<\n" % _dec399["verdict"])
432098      except Exception as _e399d:
432099          print("   [v399] AVISO: a declaracao do operador nao rodou: %r" % (_e399d,))
432100      try:   # v401: a FALSIDADE (SIMULACRO) DA INERCIA, lida no mesmo ponto das pedras anteriores (depois da declaracao do operador): o kernel do proprio rito e o modelo oneScaling com beta = alfa x raiz de e em runtime; excecao vira AVISO visivel, nunca derruba o rito
432101          _fal401 = falsidade_da_inercia_v401(core)
432102          _fav401 = _fal401.get("values") or {}
432103          _nan401 = float("nan")
432104          print("FALSIDADE (SIMULACRO) DA INERCIA [v401 -- a inercia e' o proprio zero absoluto (definicao do operador, 25/10/2026); um posto de peso 1 inercial daria 1 = 0; [REAL] os termos do kernel e o calculo no modelo oneScaling, [KNOWN] a lei de escala de Takesaki, [ONTO] a leitura de Newton e da massa, [OPEN] o fluxo de um corpo fisico]:")
432105          print("  beta = alfa CODATA 2018 x sqrt(e) = %.15f (runtime) ; o peso do posto depois da escala s e' e^{-s}: distancia minima a 1 nas %s escalas de teste = %.6f ; so' o estado nulo e' fixo pelo fluxo inteiro: %s ; escalas nao triviais que fixam o posto: %s" % (_fav401.get("beta", _nan401), _fav401.get("grid_scales"), _fav401.get("min_distance_of_post_weight_to_one", _nan401), _fav401.get("fixed_by_the_whole_flow"), _fav401.get("post_inertial_scales")))
432106          print("  o simulacro: custo t.beta.g minimo %.9f > 0 ; defasagem maxima %.9f < 1 ; perda por unidade 1 - e^{-beta} = %.12f" % (_fav401.get("min_cost_t_beta_g", _nan401), _fav401.get("max_dephasing_factor", _nan401), _fav401.get("loss_per_unit", _nan401)))
432107          print("  kernel: composicao = %s [%s] ; estrela (um posto inercial daria 1 = 0) = %s [%s] ; o 0_abs de TGLExt.costless no kernel embutido = %s" % ((_fal401.get("unconditional") or {}).get("in_kernel"), (_fal401.get("unconditional") or {}).get("flag"), (_fal401.get("key_theorem") or {}).get("in_kernel"), (_fal401.get("key_theorem") or {}).get("flag"), (_fal401.get("costless") or {}).get("ok")))
432108          print("  >>> %s <<<\n" % _fal401["verdict"])
432109      except Exception as _e401:
432110          print("   [v401] AVISO: a falsidade da inercia nao rodou: %r" % (_e401,))
432111      try:   # v402: a PONTE DA ESCALA DUAL (modulo do Codex, ORDEM 025; as erratas E1 a E4 ao lado), lida no mesmo ponto das pedras anteriores (depois da falsidade da inercia): o kernel do proprio rito e o modelo longitudinal (E, p) com beta = alfa x raiz de e em runtime; excecao vira AVISO visivel, nunca derruba o rito
432112          _pon402 = ponte_da_escala_dual_v402(core)
432113          _pov402 = _pon402.get("values") or {}
432114          _nan402 = float("nan")
432115          print("PONTE DA ESCALA DUAL [v402 -- a lei de escala de Takesaki (KNOWN) realizada como o boost longitudinal sobre (E, p), c = 1; [REAL] os termos do kernel e o calculo; [DERIVED] m^2 = p+ p- invariante, a energia e' a leitura do observador, a massa NAO e' selecionada pela lei; a forma literal de H_tau (tau e' a massa de Newton) e' REFUTADA no kernel; [OPEN] H_BW, H_cal, H3, a assinatura e rank c = 4]:")
432116          print("  beta = alfa CODATA 2018 x sqrt(e) = %.15f (runtime) ; e^{-beta} = %.9f ; o repouso ganha cosh(beta) - 1 = %.9f ; desvio minimo da energia do estado nulo = %.4f ; massas ao quadrado dos tres levantamentos com o mesmo p+ = %s" % (_pov402.get("beta", _nan402), _pov402.get("pplus_factor_at_beta", _nan402), _pov402.get("cosh_beta_minus_one", _nan402), _pov402.get("min_null_energy_shift", _nan402), _pov402.get("lifts_same_pplus_masses")))
432117          print("  kernel: composicao (realizacao no nucleo canonico) = %s [%s] ; estrela (a massa nao e' selecionada) = %s [%s] ; BW no kernel embutido = %s" % ((_pon402.get("unconditional") or {}).get("in_kernel"), (_pon402.get("unconditional") or {}).get("flag"), (_pon402.get("key_theorem") or {}).get("in_kernel"), (_pon402.get("key_theorem") or {}).get("flag"), (_pon402.get("context") or {}).get("ok")))
432118          print("  >>> %s <<<\n" % _pon402["verdict"])
432119      except Exception as _e402a:
432120          print("   [v402] AVISO: a ponte da escala dual nao rodou: %r" % (_e402a,))
432121      try:   # v402: a QUEDA SEM GEOMETRIA (nome do modulo provisorio), lida logo depois da ponte; excecao vira AVISO visivel, nunca derruba o rito
432122          _que402 = queda_sem_geometria_v402(core)
432123          _qev402 = _que402.get("values") or {}
432124          print("QUEDA SEM GEOMETRIA [v402 -- o peso cai estritamente (nats = s), a seta e' o sinal de s, o chao e' o posto e nunca o zero, a entrega custa, o regime angular so' le; [INPUT] a fala de 26/10/2026; [ONTO] a leitura 1 + 3; [OPEN] a dimensao 3 e IsotropicPost no atlas curvo]:")
432125          print("  beta = %.15f (runtime) ; peso do posto depois da escala 1 = %.9f ; custo t.beta.g minimo = %.9f ; defasagem maxima = %.9f (< 1) ; perda por unidade 1 - e^{-beta} = %.12f" % (_qev402.get("beta", float("nan")), _qev402.get("post_weight_at_scale_one", float("nan")), _qev402.get("min_cost_t_beta_g", float("nan")), _qev402.get("max_dephasing_factor", float("nan")), _qev402.get("loss_per_unit", float("nan"))))
432126          print("  kernel: composicao = %s [%s] ; estrela = %s [%s] ; o piso limita no kernel embutido = %s" % ((_que402.get("unconditional") or {}).get("in_kernel"), (_que402.get("unconditional") or {}).get("flag"), (_que402.get("key_theorem") or {}).get("in_kernel"), (_que402.get("key_theorem") or {}).get("flag"), (_que402.get("context") or {}).get("ok")))
432127          print("  >>> %s <<<\n" % _que402["verdict"])
432128      except Exception as _e402b:
432129          print("   [v402] AVISO: a queda sem geometria nao rodou: %r" % (_e402b,))
432130      try:   # v402: a ESPERANCA CONDICIONAL = NOME (nome do modulo provisorio), lida logo depois da queda; excecao vira AVISO visivel, nunca derruba o rito
432131          _esp402 = esperanca_condicional_v402(core)
432132          _esv402 = _esp402.get("values") or {}
432133          print("ESPERANCA CONDICIONAL = NOME [v402 -- em M2(C) o Nome de rho* e' a esperanca diagonal; preserva o Um; reler nao acrescenta; memoria-subalgebra; bimodular; a compressao pelo espelho e' o Nome; [KNOWN] Umegaki, Tomiyama, Jones, Pimsner-Popa; [ONTO] tres faces de um objeto fixo; [OPEN] a instancia do contorno e o caso III1]:")
432134          print("  beta = %.15f (runtime) ; sin^2(theta_M) = %.15f ; indice do Nome 1/beta = %.4f (CONDICIONAL a hpp e hopt) ; indice da esperanca diagonal em M2 = %s" % (_esv402.get("beta", float("nan")), _esv402.get("sin2_theta_M", float("nan")), _esv402.get("name_index_one_over_beta", float("nan")), _esv402.get("diagonal_expectation_index_M2")))
432135          print("  kernel: composicao = %s [%s] ; estrela = %s [%s] ; o indice do Nome no kernel embutido = %s" % ((_esp402.get("unconditional") or {}).get("in_kernel"), (_esp402.get("unconditional") or {}).get("flag"), (_esp402.get("key_theorem") or {}).get("in_kernel"), (_esp402.get("key_theorem") or {}).get("flag"), (_esp402.get("context") or {}).get("ok")))
432136          print("  >>> %s <<<\n" % _esp402["verdict"])
432137      except Exception as _e402c:
432138          print("   [v402] AVISO: a esperanca condicional nao rodou: %r" % (_e402c,))
432139      try:   # v403: o CAMINHO (o nome que o operador deu a ponte da escala dual, 27/10/2026), lido no mesmo ponto das pedras anteriores (depois da esperanca condicional da v402): o kernel do proprio rito e o modelo longitudinal (E, p) com beta = alfa x raiz de e em runtime; excecao vira AVISO visivel, nunca derruba o rito
432140          _cam403 = caminho_v403(core)
432141          _cav403 = _cam403.get("values") or {}
432142          _nan403 = float("nan")
432143          print("CAMINHO [v403 -- o nome do operador para a ponte da escala dual (v402); [REAL] os termos do kernel e o calculo; [DERIVED] a massa NAO e' selecionada pela lei e toda massa tem realizacao positiva, m^2 = p+ p- e' o invariante e a energia e' a leitura; [ONTO] a leitura pela tripla espectral; [OPEN] H_BW, H_cal, H3, a assinatura e rank c = 4]:")
432144          print("  beta = alfa CODATA 2018 x sqrt(e) = %.15f (runtime) ; e^{-beta} = %.9f ; massas ao quadrado dos tres levantamentos com o mesmo p+ = %s ; energia minima da realizacao no nucleo = %.4f" % (_cav403.get("beta", _nan403), _cav403.get("pplus_factor_at_beta", _nan403), _cav403.get("lifts_same_pplus_masses"), _cav403.get("min_core_energy", _nan403)))
432145          print("  kernel: conjuncao (a pedra Caminho) = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_cam403.get("unconditional") or {}).get("in_kernel"), (_cam403.get("unconditional") or {}).get("flag"), (_cam403.get("context") or {}).get("ok")))
432146          print("  >>> %s <<<\n" % _cam403["verdict"])
432147      except Exception as _e403a:
432148          print("   [v403] AVISO: o caminho nao rodou: %r" % (_e403a,))
432149      try:   # v403: a VIDA (o nome que o operador deu a queda sem geometria), lida logo depois do Caminho; excecao vira AVISO visivel, nunca derruba o rito
432150          _vid403 = vida_v403(core)
432151          _viv403 = _vid403.get("values") or {}
432152          print("VIDA [v403 -- o nome do operador para a queda sem geometria (v402); o peso cai estritamente (nats = s), a seta e' o sinal de s, o chao e' o posto e nunca o zero, a entrega custa, o regime angular so' le; [ONTO] a leitura pela tripla espectral; [OPEN] a dimensao 3 e IsotropicPost no atlas curvo]:")
432153          print("  beta = %.15f (runtime) ; peso do posto depois da escala 1 = %.9f ; custo t.beta.g minimo = %.9f ; defasagem maxima = %.9f (< 1) ; perda por unidade 1 - e^{-beta} = %.12f" % (_viv403.get("beta", float("nan")), _viv403.get("post_weight_at_scale_one", float("nan")), _viv403.get("min_cost_t_beta_g", float("nan")), _viv403.get("max_dephasing_factor", float("nan")), _viv403.get("loss_per_unit", float("nan"))))
432154          print("  kernel: conjuncao (a pedra Vida) = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_vid403.get("unconditional") or {}).get("in_kernel"), (_vid403.get("unconditional") or {}).get("flag"), (_vid403.get("context") or {}).get("ok")))
432155          print("  >>> %s <<<\n" % _vid403["verdict"])
432156      except Exception as _e403b:
432157          print("   [v403] AVISO: a vida nao rodou: %r" % (_e403b,))
432158      try:   # v403: o ADENDO da VERDADE (a esperanca condicional lida pelo Nome; a pedra Verdade da v392 fica intacta), lido logo depois da Vida; excecao vira AVISO visivel, nunca derruba o rito
432159          _vad403 = verdade_adendo_v403(core)
432160          _vav403 = _vad403.get("values") or {}
432161          print("VERDADE (ADENDO) [v403 -- a esperanca condicional e' a Verdade lida pelo Nome; em M2(C) a esperanca diagonal le a projecao da identidade como os pesos q^2 e alfa^2, preserva o Um, reler nao acrescenta; [KNOWN] Umegaki, Tomiyama; [ONTO] a leitura pela tripla espectral; [OPEN] a instancia do contorno e o caso III1]:")
432162          print("  beta = %.15f (runtime) ; alfa = beta / sqrt(e) = %.15f ; pesos (1 - alfa^2, alfa^2) = (%.12f, %.6e) ; traco depois do Nome = %.1f" % (_vav403.get("beta", float("nan")), _vav403.get("alpha", float("nan")), _vav403.get("q_squared_at_alpha", float("nan")), _vav403.get("alpha_squared", float("nan")), _vav403.get("trace_after_name", float("nan"))))
432163          print("  kernel: composicao = %s [%s] ; estrela = %s [%s] ; cabecalho do adendo no kernel embutido = %s" % ((_vad403.get("unconditional") or {}).get("in_kernel"), (_vad403.get("unconditional") or {}).get("flag"), (_vad403.get("key_theorem") or {}).get("in_kernel"), (_vad403.get("key_theorem") or {}).get("flag"), (_vad403.get("context") or {}).get("ok")))
432164          print("  >>> %s <<<\n" % _vad403["verdict"])
432165      except Exception as _e403c:
432166          print("   [v403] AVISO: o adendo da verdade nao rodou: %r" % (_e403c,))
432167      try:   # v403: AS BANDEIRAS DO GATE (F8.1), lidas logo depois do adendo da Verdade: o gate do proprio rito e o codigo das duas funcoes do gate; se uma bandeira CALCULADA vier False o registro RECUSA (visivel); excecao vira AVISO visivel, nunca derruba o rito
432168          _bdg403 = bandeiras_do_gate_v403(core)
432169          _bgv403 = _bdg403.get("values") or {}
432170          print("BANDEIRAS DO GATE [v403 -- F8.1: as 18 bandeiras do gate sao calculadas (as tres que eram literais foram recalculadas das suas fontes); 15 entram no veredito (6+5+4); as 4 experimentais derivam de UM so' booleano (GV-03, declarado); a letra do veredito e' a da v402; [OPEN] a independencia das experimentais e os mocks de survey]:")
432171          print("  bandeiras = %s (%s True) ; calculadas = %s ; literais = %s ; lidas pelo veredito = %s ; letra do veredito == v402: %s ; checagens do gate = %s" % (_bgv403.get("n_flags"), _bgv403.get("n_true"), _bgv403.get("n_calculated"), _bgv403.get("n_literal"), _bgv403.get("read_by_the_verdict"), _bgv403.get("gate_verdict_equals_v402"), _bgv403.get("n_gate_checks")))
432172          print("  >>> %s <<<\n" % _bdg403["verdict"])
432173          if _bdg403.get("all_verified") is not True:
432174              print("   [v403] RECUSA: uma bandeira calculada do gate veio False ou uma checagem do registro falhou: o conferidor para o rito (fail-closed; resultado honesto, nao se mascara): %r" % ([c_["id"] for c_ in ((_bdg403.get("mechanics") or {}).get("checks") or []) if not c_["ok"]],))
432175      except Exception as _e403d:
432176          print("   [v403] AVISO: as bandeiras do gate nao rodaram: %r" % (_e403d,))
432177      try:   # v404: a PROJECAO TRANSVERSAL DA MEIA-NAT (a pedra do sen 45 graus do neutrino; nome PROVISORIO da gerencia, aceito pelo operador ate' ele dar outro), lida no mesmo ponto das pedras anteriores (depois das bandeiras do gate da v403): o kernel do proprio rito e o calculo com beta = alfa x raiz de e em runtime; excecao vira AVISO visivel, nunca derruba o rito
432178          _prj404 = projecao_transversal_v404(core)
432179          _prv404 = _prj404.get("values") or {}
432180          _nan404 = float("nan")
432181          print("PROJECAO TRANSVERSAL DA MEIA-NAT [v404 -- a Meia-Nat e' o angulo de 45 graus do neutrino, derivado no kernel; [REAL] os teoremas e o calculo; [DERIVED] x = 1 - x => 1/2, sen^2(pi/4) = 1/2, sqrt x = sen(pi/4), a forma do neutrino = peso da reflexao x projecao transversal x o corpo; [ONTO] a massa e' a projecao transversal do estado inscrito (leitura do operador); [OPEN] E0 (1 eV declarado) e beta]:")
432182          print("  beta = alfa CODATA 2018 x sqrt(e) = %.15f (runtime) ; sen(pi/4) = %.15f ; theta_M = %.9f rad ; m_nu do programa = %.9f meV (releitura beta.sen(pi/4).1 eV = %.9f)" % (_prv404.get("beta", _nan404), _prv404.get("sin_pi_over_4", _nan404), _prv404.get("theta_M", _nan404), _prv404.get("m_nu_meV_core") or _nan404, _prv404.get("m_nu_meV_runtime", _nan404)))
432183          print("  kernel: forma do neutrino (a pedra) = %s [%s] ; estrela do angulo = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_prj404.get("unconditional") or {}).get("in_kernel"), (_prj404.get("unconditional") or {}).get("flag"), (_prj404.get("key_theorem") or {}).get("in_kernel"), (_prj404.get("key_theorem") or {}).get("flag"), (_prj404.get("context") or {}).get("ok")))
432184          print("  >>> %s <<<\n" % _prj404["verdict"])
432185      except Exception as _e404a:
432186          print("   [v404] AVISO: a projecao transversal nao rodou: %r" % (_e404a,))
432187      try:   # v404: JO8v32 (o nome que o operador deu ao triplo inteiro Caminho . Verdade . Vida, 28/10/2026), lido logo depois da projecao transversal; excecao vira AVISO visivel, nunca derruba o rito
432188          _jo8404 = jo8v32_v404(core)
432189          _jov404 = _jo8404.get("values") or {}
432190          print("JO8v32 [v404 -- o nome do operador para o triplo inteiro; a conjuncao por citacao das tres estrelas da v403 (permanecer, conhecer, libertar); [REAL] os termos do kernel e a releitura da mecanica numerica dos tres registros da v403; [ONTO] a leitura por Jo 8,31-32; [OPEN] as hipoteses nomeadas dos componentes (IsotropicPost; hpp e hopt)]:")
432191          print("  beta = %.15f (runtime) ; checagens relidas da v403 = %s (passaram: %s) ; ordem do versiculo = %s" % (_jov404.get("beta", float("nan")), _jov404.get("v403_mechanics_checks"), _jov404.get("v403_mechanics_passed"), [x_.split(".")[-1] for x_ in (_jov404.get("order_of_the_verse") or [])]))
432192          print("  kernel: a conjuncao (a pedra Jo8v32) = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_jo8404.get("unconditional") or {}).get("in_kernel"), (_jo8404.get("unconditional") or {}).get("flag"), (_jo8404.get("context") or {}).get("ok")))
432193          print("  >>> %s <<<\n" % _jo8404["verdict"])
432194      except Exception as _e404b:
432195          print("   [v404] AVISO: o jo8v32 nao rodou: %r" % (_e404b,))
432196      _nan405 = float("nan")   # v405: os OITO registros com FUNCAO (um por pedra), lidos DEPOIS dos tres registros da v404 (as chaves do core que eles leem -- neutrino_mass, projecao_transversal_v404, omega_I -- ja' atribuidas: a licao 1 da v404); cada um e' um `try`: excecao vira AVISO visivel, nunca derruba o rito
432197      try:   # v405: PonteDaMassa (Ponte da Massa)
432198          _r405 = ponte_da_massa_v405(core)
432199          _v = _r405.get("values") or {}
432200          print("PONTE DA MASSA [v405 -- nome do operador; os campos da transicao fecharam: m = beta.sqrt2/2.u com u = 1 eV POSTO; [REAL] os teoremas e o calculo: dadas as leituras, a FORMA e' teorema; [INPUT/ONTO] as leituras massaDerivada e theta = pi/4 entram como definicao; [POSTO] u; [MEDIDA] alfa]:")
432201          print("  beta = alfa CODATA 2018 x sqrt(e) = %.15f (runtime) ; m derivada = %.9f meV ; m proporcional = %.9f meV (sqrt2 de diferenca) ; m_nu do programa = %.9f meV ; face absoluta pesa %s" % (_v.get("beta", _nan405), _v.get("m_derivada_meV", _nan405), _v.get("m_proporcional_meV", _nan405), _v.get("m_nu_meV_core") or _nan405, _v.get("faces_absolutas_peso")))
432202          print("  kernel: a composicao (a pedra) = %s [%s] ; a estrela = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_r405.get("unconditional") or {}).get("in_kernel"), (_r405.get("unconditional") or {}).get("flag"), (_r405.get("key_theorem") or {}).get("in_kernel"), (_r405.get("key_theorem") or {}).get("flag"), (_r405.get("context") or {}).get("ok")))
432203          print("  >>> %s <<<\n" % _r405["verdict"])
432204      except Exception as _e405_ponte:
432205          print("   [v405] AVISO: o registro ponte_da_massa_v405 nao rodou: %r" % (_e405_ponte,))
432206      try:   # v405: MassaTensaoPura (Massa=tensão pura)
432207          _r405 = massa_tensao_pura_v405(core)
432208          _v = _r405.get("values") or {}
432209          print("MASSA = TENSAO PURA [v405 -- nome do operador; o emprestimo construido (kappa.P = 2pi por teorema), a massa como residuo do acoplamento, o principal = a energia retida projetada no transversal sob a leitura massaDerivada; [REAL] os teoremas e o calculo; [ONTO] a leitura do emprestimo (ratificada em 30/10); [OPEN] o magnetismo (sem termo)]:")
432210          print("  beta = %.15f (runtime) ; massa = %.9f meV ; retida = %.12f eV ; transmitida = %.12f eV ; area por volta = %.12f ; termos de magnetismo nos modulos novos = %s" % (_v.get("beta", _nan405), _v.get("massa_meV", _nan405), _v.get("retida_eV", _nan405), _v.get("transmitida_eV", _nan405), _v.get("area_por_volta", _nan405), _v.get("termos_de_magnetismo_nos_modulos_novos")))
432211          print("  kernel: a composicao (a pedra) = %s [%s] ; a estrela = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_r405.get("unconditional") or {}).get("in_kernel"), (_r405.get("unconditional") or {}).get("flag"), (_r405.get("key_theorem") or {}).get("in_kernel"), (_r405.get("key_theorem") or {}).get("flag"), (_r405.get("context") or {}).get("ok")))
432212          print("  >>> %s <<<\n" % _r405["verdict"])
432213      except Exception as _e405_tensao:
432214          print("   [v405] AVISO: o registro massa_tensao_pura_v405 nao rodou: %r" % (_e405_tensao,))
432215      try:   # v405: Identidade (Identidade)
432216          _r405 = identidade_v405(core)
432217          _v = _r405.get("values") or {}
432218          print("IDENTIDADE [v405 -- nome do operador (30/10); a lei do fecho (01/11): [eu sou] = [o que sou] <=> P = 1 <=> ([forma = conteudo] e P != 0) no estado traco; [REAL] um fato sobre projecoes, os teoremas e o calculo em matrizes pequenas; [ONTO] que esse fato seja a identidade e' leitura do operador, tipada como modelo; [DECLARACAO DO OPERADOR] o ensaio «A identidade» entra no artigo verbatim (r2 ratificada)]:")
432219          print("  dimensoes = %s ; EU SOU = %s ; nomes conferidos = %s ; faces (peso) = %s ; vazio (peso) = %s" % (_v.get("dimensoes"), _v.get("eu_sou"), _v.get("n_nomes"), _v.get("faces_peso"), _v.get("vazio_peso")))
432220          print("  kernel: a composicao (a pedra) = %s [%s] ; a estrela = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_r405.get("unconditional") or {}).get("in_kernel"), (_r405.get("unconditional") or {}).get("flag"), (_r405.get("key_theorem") or {}).get("in_kernel"), (_r405.get("key_theorem") or {}).get("flag"), (_r405.get("context") or {}).get("ok")))
432221          print("  >>> %s <<<\n" % _r405["verdict"])
432222      except Exception as _e405_identidade:
432223          print("   [v405] AVISO: o registro identidade_v405 nao rodou: %r" % (_e405_identidade,))
432224      try:   # v405: ObservadorTerminal (observador=terminal)
432225          _r405 = observador_terminal_v405(core)
432226          _v = _r405.get("values") or {}
432227          print("OBSERVADOR = TERMINAL [v405 -- nome do operador; o posto do observador e' o terminal; a fusao e' o colapso e o colapso e' um Um posto do kernel (dois pontos fixos: o posto e o abismo); [REAL] os teoremas e a cascata finita, num modelo cujos niveis sao rotulos; o terminal le 1 e o abismo le 0 na leitura binaria; o polo omega do par e' homonimo; [ONTO] a leitura de engenharia do colapso]:")
432228          print("  terminal = %s ; inicial = %s ; distancias = %s ; pontos fixos do colapso = %s ; omega(I) = %s" % (_v.get("terminal"), _v.get("inicial"), _v.get("distancias"), _v.get("pontos_fixos_do_colapso"), _v.get("omega_I")))
432229          print("  kernel: a composicao (a pedra) = %s [%s] ; a estrela = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_r405.get("unconditional") or {}).get("in_kernel"), (_r405.get("unconditional") or {}).get("flag"), (_r405.get("key_theorem") or {}).get("in_kernel"), (_r405.get("key_theorem") or {}).get("flag"), (_r405.get("context") or {}).get("ok")))
432230          print("  >>> %s <<<\n" % _r405["verdict"])
432231      except Exception as _e405_observador:
432232          print("   [v405] AVISO: o registro observador_terminal_v405 nao rodou: %r" % (_e405_observador,))
432233      try:   # v405: LeiDoDiminuto (Lei do diminuto)
432234          _r405 = lei_do_diminuto_v405(core)
432235          _v = _r405.get("values") or {}
432236          print("LEI DO DIMINUTO [v405 -- nome do operador; o diminuto e' modulacao, nao transposicao: so' a tonica desce o meio-tom e^(-1/2), as demais ficam sustentadas; a tonica definida sqrt e . u, E0 = u por identidade algebrica; dadas as entradas, a FORMA m = U.alfa.e^(1/2).sqrt2/2 e' teorema; transpor e' so' a liberdade do no-go; o valor ABSOLUTO segue livre e o RELATIVO a tonica esta pinado; [REAL] os teoremas e o calculo; [POSTO] U = 1 eV; [MEDIDA] alfa; [INPUT/ONTO] o meio-tom, a modulacao e a tonica; [OPEN] quais sao as cinco notas; o numero nao muda]:")
432237          print("  alfa (lida do acoplamento) = %.15f ; tonica = %.15f eV ; E0 = %.15f eV ; m = %.9f meV ; m_nu do programa = %.9f meV ; ln 2 = %.6f ; E0/tonica = %.15f" % (_v.get("alpha_lida_do_acoplamento", _nan405), _v.get("tonica_eV", _nan405), _v.get("E0_eV", _nan405), _v.get("massa_formula_meV", _nan405), _v.get("m_nu_meV_core") or _nan405, _v.get("ln2", _nan405), _v.get("E0_sobre_tonica", _nan405)))
432238          print("  kernel: a composicao (a pedra) = %s [%s] ; a estrela = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_r405.get("unconditional") or {}).get("in_kernel"), (_r405.get("unconditional") or {}).get("flag"), (_r405.get("key_theorem") or {}).get("in_kernel"), (_r405.get("key_theorem") or {}).get("flag"), (_r405.get("context") or {}).get("ok")))
432239          print("  >>> %s <<<\n" % _r405["verdict"])
432240      except Exception as _e405_diminuto:
432241          print("   [v405] AVISO: o registro lei_do_diminuto_v405 nao rodou: %r" % (_e405_diminuto,))
432242      try:   # v405: TonicaDoHamiltoniano (Tônica do Hamiltoniano)
432243          _r405 = tonica_do_hamiltoniano_v405(core)
432244          _v = _r405.get("values") or {}
432245          print("TONICA DO HAMILTONIANO [v405 -- nome do operador; o no-go (a forma nao fixa E0) nao cai: localiza-se no Um posto; a tonica pousa na unidade posta (E0 = u, identidade algebrica); a razao m/E0 sobrevive a reescala; as identidades do monopolo e da leitura autoconsistente; [REAL] os teoremas e o calculo; [MEDIDA] alfa por dentro: «não tem teorema para o ângulo de Miguel»]:")
432246          print("  razao m/E0 = %.15f ; E0 da lei derivada = %.15f eV ; tau* do monopolo para u = %.6e s ; r_s para u = %.6e m" % (_v.get("razao_m_sobre_E0", _nan405), _v.get("E0_da_lei_derivada_eV", _nan405), _v.get("tau_monopolo_s_para_u", _nan405), _v.get("r_s_m_para_u", _nan405)))
432247          print("  kernel: a composicao (a pedra) = %s [%s] ; a estrela = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_r405.get("unconditional") or {}).get("in_kernel"), (_r405.get("unconditional") or {}).get("flag"), (_r405.get("key_theorem") or {}).get("in_kernel"), (_r405.get("key_theorem") or {}).get("flag"), (_r405.get("context") or {}).get("ok")))
432248          print("  >>> %s <<<\n" % _r405["verdict"])
432249      except Exception as _e405_tonica:
432250          print("   [v405] AVISO: o registro tonica_do_hamiltoniano_v405 nao rodou: %r" % (_e405_tonica,))
432251      try:   # v405: DiscoDeEuler (Disco de Euler)
432252          _r405 = disco_de_euler_v405(core)
432253          _v = _r405.get("values") or {}
432254          print("DISCO DE EULER [v405 -- nome do operador; [DEF] E(t) linear e Omega^2 = K/E; a E definida resolve o fluxo e zera em tempo finito; Omega^2 sem cota antes disso; o corte E^3 = hbar^2.K; a parede nomeada K = (e^(1/2).U)^3/hbar^2; [REAL] os teoremas e o calculo num disco-modelo; [INPUT/ONTO] a taxa de dephasing lida como perda de energia; [ONTO] a inscricao do zero no infinito; [OPEN] qual e' o disco]:")
432255          print("  disco-modelo = %s ; cotas vencidas = %s ; E* = %.9f ; K em SI para a nota posta de 1 eV = %.6e J/s^2" % (_v.get("disco_modelo"), _v.get("cotas_vencidas"), _v.get("E_star_modelo", _nan405), _v.get("K_si_para_u_posto_J_s2", _nan405)))
432256          print("  kernel: a composicao (a pedra) = %s [%s] ; a estrela = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_r405.get("unconditional") or {}).get("in_kernel"), (_r405.get("unconditional") or {}).get("flag"), (_r405.get("key_theorem") or {}).get("in_kernel"), (_r405.get("key_theorem") or {}).get("flag"), (_r405.get("context") or {}).get("ok")))
432257          print("  >>> %s <<<\n" % _r405["verdict"])
432258      except Exception as _e405_disco:
432259          print("   [v405] AVISO: o registro disco_de_euler_v405 nao rodou: %r" % (_e405_disco,))
432260      try:   # v405: PontoZeroDoPsion (Ponto Zero do Psion)
432261          _r405 = ponto_zero_do_psion_v405(core)
432262          _v = _r405.get("values") or {}
432263          print("PONTO ZERO DO PSION [v405 -- nome do operador; sob a leitura R = beta.u^2 (o pagamento lido como curvatura) e a dispersao do Tratado, (1/2).hbar.omega = beta.sen45.u = a forma do neutrino (a coincidencia e' a aritmetica (1/2).sqrt2 = sen45); Tetelestai, nome do operador, e' o limite da cobranca; [REAL] os teoremas e o calculo; [INPUT/ONTO] as leituras; [POSTO] u; o numero nao muda]:")
432264          print("  hbar.omega = %.9f meV ; (1/2).hbar.omega = %.9f meV ; m_nu do programa = %.9f meV ; R = %.6e m^-2 ; lambda do psion = %.6e m ; 1 - cobranca em t = 20/beta = %.3e" % (_v.get("hbar_omega_meV", _nan405), _v.get("meia_hbar_omega_meV", _nan405), _v.get("m_nu_meV_core") or _nan405, _v.get("R_si_m2", _nan405), _v.get("lambda_psion_m", _nan405), _v.get("um_menos_charged_em_t_1e4_sobre_beta", _nan405)))
432265          print("  kernel: a composicao (a pedra) = %s [%s] ; a estrela = %s [%s] ; cabecalho da pedra no kernel embutido = %s" % ((_r405.get("unconditional") or {}).get("in_kernel"), (_r405.get("unconditional") or {}).get("flag"), (_r405.get("key_theorem") or {}).get("in_kernel"), (_r405.get("key_theorem") or {}).get("flag"), (_r405.get("context") or {}).get("ok")))
432266          print("  >>> %s <<<\n" % _r405["verdict"])
432267      except Exception as _e405_psion:
432268          print("   [v405] AVISO: o registro ponto_zero_do_psion_v405 nao rodou: %r" % (_e405_psion,))
432269      A = core["mode_A"]; B = core["mode_B"]
432270      print("[A literatura ] R_struct=%.1f Mpc -> M_GA=%.3e Msun" % (A["R_struct_Mpc"], A["M_TGL_Msun"]))
432271      if B:
432272          print("[B CF4-posicoes] R_struct=%.2f Mpc -> M_GA=%.3e Msun (n=%d, geometria; origem=%s)" % (
432273              B["R_struct_Mpc"], B["M_TGL_Msun"], B["n_selected"], B["origin"]))
432274      else:
432275          print("[B CF4-posicoes] indisponivel: %s" % core["cf4_status"])
432276  
432277      # hash do MUNDO INTEIRO (codigo + manifesto + CF4 + janela + seleccao + fontes) ANTES da comparacao
432278      code_hash = sha_file(os.path.abspath(__file__))
432279      world = input_manifest(core, code_hash)
432280      world["RESULT"] = {"M_A_kg": A["M_TGL_kg"], "M_B_kg": (B["M_TGL_kg"] if B else None),
432281                         "beta": core["beta"], "alpha_obs": core["alpha"]}
432282      result_hash = sha_obj(world)
432283      manifest_path = os.path.join(OUT, "um_absoluto_manifest.md")
432284      write_input_manifest_md(world, manifest_path, core=core)
432285      try:
432286          with open(os.path.join(CACHE, "CHAIN_OF_CUSTODY.json"), "w", encoding="utf-8") as _cf:
432287              json.dump(world["CHAIN_OF_CUSTODY"], _cf, indent=1, sort_keys=True, ensure_ascii=False)
432288          print("[custodia] cache/CHAIN_OF_CUSTODY.json: %d provas registradas (proveniencia deterministica no selo)"
432289                % len(world["CHAIN_OF_CUSTODY"]))
432290      except OSError:   # v376: fail-closed -- a falha e VISIVEL e para o rito (sem nome de excecao: o ensaio confere os nomes do fluxo)
432291          print("[custodia] FALHA VISIVEL (v376): cache/CHAIN_OF_CUSTODY.json nao gravado -- o rito para aqui")
432292          raise
432293      print("[manifesto] um_absoluto_manifest.md escrito; hash do mundo (codigo+manifesto+dados): %s" %
432294            result_hash[:48])
432295      sv = core.get("sensitivity", {})
432296      if sv.get("ok"):
432297          print("[sensibilidade Modo B] %d combinacoes: M_GA in [%.2e, %.2e] Msun; %.0f%% na banda%s" % (
432298              sv["n_combinations"], sv["M_min_Msun"], sv["M_max_Msun"], 100 * sv["fraction_in_band"],
432299              " (TODAS)" if sv["all_in_band"] else ""))
432300  
432301      verdict["result_hash"] = result_hash   # verdict ja' computado logo apos run_um (reuso; identity_verdict e' pura)
432302  
432303      # ===== v37: AXIOMA ZERO [ONTO/AX] -- secao propria; antes de Coma; NAO gateia 1=1 =====
432304      ontological_relativity = prove_ontological_relativity_and_signal_chain(core["ONE"], core)
432305      core["ontological_relativity"] = ontological_relativity
432306      _print_axiom_zero_block(ontological_relativity)
432307  
432308      # ===== v36: COMA [PRE/EXT] -- depois do hash pre-comparacao, antes do artigo =====
432309      # ordem do protocolo: core -> identidades internas -> hash -> previsao cega ->
432310      # (reveal opcional) -> comparacao -> render. Ausencia de dados = veredito honesto.
432311      _coma_reveal = (os.environ.get("TGL_COMA_REVEAL", "0").strip() == "1")
432312      coma_deph = prove_coma_distance_dephasing(core["ONE"], core, reveal=_coma_reveal)  # v39 PRIMARIO
432313      core["coma_distance_dephasing"] = coma_deph
432314      _print_coma_dephasing_block(coma_deph)
432315      coma = prove_coma_cluster_distance_blind(core["ONE"], core, reveal=_coma_reveal)   # v36 paridade (secundario)
432316      core["coma_inverse_distance"] = coma
432317      _print_coma_block(coma)
432318  
432319      # === v314: O CONTORNO COM PODER DE FECHAR (rigor maximo; decisao do operador 05/09/2026) ===
432320      # "todos os testes devem ter o poder de fechar a janela" (GA, piso, neutrinos, Coma). Regra:
432321      # um veredito FECHA o 1=1 sse contem FALSIFIED e nao NOT_FALSIFIED -- falsificacao LIMPA mata;
432322      # INCONCLUSIVE / UNDERPOWERED / AWAITING nao matam (recusa e resultado). ADITIVO e fail-closed:
432323      # roda DEPOIS de Coma (a medicao fixou que Coma so existe aqui) e emenda o veredito ja emitido.
432324      def _v314_clean_falsification(v):
432325          _s = str(v or "").upper()
432326          return ("FALSIFIED" in _s) and ("NOT_FALSIFIED" not in _s)
432327      _v314_rites = [
432328          ("GA_massa_janela", (core.get("ga_mass_audit") or {}).get("verdict")),
432329          ("piso_dos_vazios", (core.get("void_floor_v11") or core.get("void_floor_final") or {}).get("verdict")),
432330          ("neutrino_massa", (core.get("neutrino_mass") or {}).get("verdict")),
432331          ("neutrino_soma", (core.get("neutrino_sum") or {}).get("verdict")),
432332          # v315: o discriminante VIVO (D2, 10/08/2026) e o piso POWERED do DESI entram no roster
432333          # -- faltavam na v314 (achado da bancada, ENTREGA_005; medido no resultado selado v314).
432334          ("neutrino_m2_vivo", (core.get("neutrino_m2") or {}).get("verdict")),
432335          ("piso_densidade_v41", (core.get("void_density_v41") or {}).get("verdict")),
432336          ("coma_dephasing", (core.get("coma_distance_dephasing") or {}).get("verdict")),
432337          ("coma_cego", (core.get("coma_inverse_distance") or {}).get("verdict")),
432338      ]
432339      _v314_broken = [_nm for _nm, _vv in _v314_rites if _v314_clean_falsification(_vv)]
432340      verdict["contorno_ritos_v314"] = {_nm: _vv for _nm, _vv in _v314_rites}
432341      verdict["contorno_broken_v314"] = _v314_broken
432342      if _v314_broken and verdict.get("identity_true"):
432343          verdict["identity_true"] = False
432344          verdict["IDENTITY"] = "1=1=FALSO_NO_CONTORNO[%s]" % ",".join(_v314_broken)
432345          verdict["reading"] = ("v314: o CONTORNO fechou a janela -- falsificacao limpa em %s. "
432346                                "Rigor maximo (operador 05/09/2026): qualquer rito pre-registrado que "
432347                                "falsifique derruba o 1=1; INCONCLUSIVE/AWAITING nao derrubam." % ", ".join(_v314_broken))
432348      print("\n[v314 CONTORNO] ritos com poder de fechar o 1=1: %d ; falsificacao limpa: %s"
432349            % (len(_v314_rites), (", ".join(_v314_broken) if _v314_broken else "NENHUMA (todos NOT_FALSIFIED/AWAITING)")))
432350  
432351      print("\n--- comparacao (apos hash) com massas do GA na literatura/RG ---")
432352      for e in GA_MASS_LITERATURE:
432353          print("   %-44s M=%.1e Msun [%s]" % (e["name"], e["M_Msun"], e["type"]))
432354      print("   janela aceita: [%.0e, %.0e] Msun" % tuple(GA_ACCEPTED_WINDOW_Msun))
432355  
432356      # v369: O TESTE DOS RELOGIOS -- protocolo registrado (hash travado) e resultado; ANTES da espinha JSON, do mapa, do contorno e do selo, que o leem
432357      core["clock_test_protocol_v369"] = prove_clock_test_protocol_v369(core.get("omega_I", 1.0), core)   # v369
432358      core["clock_test_result_v369"] = prove_clock_test_result_v369(core.get("omega_I", 1.0), core)   # v369
432359      print("   [v369] relogios: %s" % core["clock_test_result_v369"]["verdict"])   # v369
432360  
432361      # artigo data JSON (a espinha)
432362      art = {"title_pt": "um", "title_en": "ONE", "core": core, "verdict": verdict,
432363             "ga_mass_literature": GA_MASS_LITERATURE, "accepted_window_Msun": GA_ACCEPTED_WINDOW_Msun,
432364             "ga_window_status": GA_WINDOW_STATUS,
432365             "result_hash_before_external_comparison": result_hash,
432366             "audit": {"mass_input_used": False, "RG_used_as_input": False, "velocity_used": False,
432367                       "free_parameter_used": False, "beta_hardcoded": False, "geometry_only": True,
432368                       "only_runtime_input": "1"},
432369             "timestamp": core["timestamp"]}
432370      data_path = os.path.join(OUT, "um_absoluto.json")
432371      json.dump(art, open(data_path, "w", encoding="utf-8"), indent=2, default=str)
432372  
432373      # forma canonica MD (auditoria 1=1)
432374      md = emit_canonical_md(core, verdict)
432375      # artigo bilingue
432376      print("\n--- emitindo o artigo (um / ONE) ---")
432377      # v303 [a licao da emissao, aplicada de novo]: dephasing_reach nasce ANTES do
432378      # contorno, que passa a le-lo; na ordem antiga o contorno lia campo inexistente.
432379      core["dephasing_reach"] = prove_dephasing_reach_deficit(core.get("omega_I", 1.0))
432380      # v340 [ADITIVO; negativo honesto]: o teste do eco/onda gravitacional re-executado como rito pre-registrado
432381      # (retira o "100 sigma" de dez/2025 como identidade + teto; nulos por surrogate; beta nao entra; fora do contorno).
432382      core["gw_angular_rite"] = prove_gw_angular_radicalization_v1(core.get("omega_I", 1.0))
432383      print("   [v340] rito GW angular (%.1fs): %s" % (core["gw_angular_rite"].get("runtime_s", 0.0), core["gw_angular_rite"]["verdict"]))
432384      # v341 [ADITIVO]: o eco ACOPLADO a onda (retorno pela matriz-S): amplitude sqrt(beta) do kernel, sinal -1, atraso [INPUT];
432385      # v342: estimador condicionado (sem pseudo-inversa) + nulo de descasamento pre-registrado (o template fixo absorvia descasamento como eco).
432386      # nulos por injecao; poder calculado antes do veredito; fora do contorno (o atraso nao e derivado).
432387      core["gw_echo_rite"] = prove_gw_echo_coupled_v1(core.get("omega_I", 1.0))
432388      print("   [v341] rito eco acoplado (%.1fs): %s" % (core["gw_echo_rite"].get("runtime_s", 0.0), core["gw_echo_rite"]["verdict"]))
432389      # v343 [ADITIVO]: o TESTE DA FRONTEIRA REMANESCENTE cravado — mesma hipotese com a lei do atraso KMS (periodo modular do horizonte);
432390      # e o protocolo DECISIVO (primario ancorado pela inspiral) pre-registrado e hasheado, a espera do instrumento.
432391      core["gw_echo_kms_rite"] = prove_gw_echo_kms_v1(core.get("omega_I", 1.0))
432392      print("   [v343] rito eco KMS (%.1fs): %s" % (core["gw_echo_kms_rite"].get("runtime_s", 0.0), core["gw_echo_kms_rite"]["verdict"]))
432393      core["echo_anchored_protocol"] = prove_echo_anchored_protocol(core.get("omega_I", 1.0))
432394      print("   [v343] protocolo ancorado: %s" % core["echo_anchored_protocol"]["verdict"])
432395      # v344 [ADITIVO]: o RESULTADO do teste decisivo, lido por hash (pipeline externo ECHO_ANCHORED_V1 em gw_anchor_env) e julgado pela matriz pre-registrada
432396      core["echo_anchored_result"] = prove_echo_anchored_result(core.get("omega_I", 1.0), core["echo_anchored_protocol"])
432397      print("   [v344] resultado ancorado (%.1fs): %s" % (core["echo_anchored_result"].get("runtime_s", 0.0), core["echo_anchored_result"]["verdict"]))
432398      # v345 [ADITIVO]: o teste COMPLETO (V2: lalsuite no WSL, duas familias de template = o nulo de familia), lido por hash e julgado pela mesma matriz
432399      core["echo_anchored_result_v2"] = prove_echo_anchored_result_v2(core.get("omega_I", 1.0), core["echo_anchored_protocol"])
432400      print("   [v345] resultado ancorado V2 (%.1fs): %s" % (core["echo_anchored_result_v2"].get("runtime_s", 0.0), core["echo_anchored_result_v2"]["verdict"]))
432401      # v346 [ADITIVO]: o RINGDOWN contra a RG e contra a lei de dephasing (ramo B, tau* = GM/c^3, nunca medido) — protocolo V1 + leitor V1 (recusa) + emenda V2 (autopsia) + leitor V2, tudo por hash
432402      core["ringdown_dephasing_protocol"] = prove_ringdown_dephasing_protocol(core.get("omega_I", 1.0))
432403      core["ringdown_dephasing_result"] = prove_ringdown_dephasing_result(core.get("omega_I", 1.0), core["ringdown_dephasing_protocol"])
432404      print("   [v346] ringdown vs RG/dephasing V1 (%.1fs): %s" % (core["ringdown_dephasing_result"].get("runtime_s", 0.0), core["ringdown_dephasing_result"]["verdict"]))
432405      core["ringdown_dephasing_amendment_v2"] = prove_ringdown_dephasing_amendment_v2(core.get("omega_I", 1.0), core["ringdown_dephasing_result"])
432406      core["ringdown_dephasing_result_v2"] = prove_ringdown_dephasing_result_v2(core.get("omega_I", 1.0), core["ringdown_dephasing_amendment_v2"])
432407      print("   [v346] ringdown emenda V2 (%.1fs): %s" % (core["ringdown_dephasing_result_v2"].get("runtime_s", 0.0), core["ringdown_dephasing_result_v2"]["verdict"]))
432408      # v347 [ADITIVO]: a PE bayesiana com termo de eco (bilby + dynesty + lalsuite): protocolo V1 + leitor V1 + emenda V2 (autopsia) + leitor V2, tudo por hash
432409      core["echo_pe_protocol"] = prove_echo_pe_protocol(core.get("omega_I", 1.0))
432410      core["echo_pe_result"] = prove_echo_pe_result(core.get("omega_I", 1.0), core["echo_pe_protocol"])
432411      print("   [v347] PE com eco V1 (%.1fs): %s" % (core["echo_pe_result"].get("runtime_s", 0.0), core["echo_pe_result"]["verdict"]))
432412      core["echo_pe_amendment_v2"] = prove_echo_pe_amendment_v2(core.get("omega_I", 1.0), core["echo_pe_result"])
432413      core["echo_pe_result_v2"] = prove_echo_pe_result_v2(core.get("omega_I", 1.0), core["echo_pe_amendment_v2"])
432414      print("   [v347] PE com eco emenda V2 (%.1fs): %s" % (core["echo_pe_result_v2"].get("runtime_s", 0.0), core["echo_pe_result_v2"]["verdict"]))
432415      # v348 [ADITIVO]: a busca de ecos de longo atraso (0,1-2 s) com coincidencia H1/L1 (protocolo de 2025): protocolo pre-registrado + resultado por hash
432416      core["echo_search_protocol"] = prove_echo_search_protocol(core.get("omega_I", 1.0))
432417      core["echo_search_result"] = prove_echo_search_result(core.get("omega_I", 1.0), core["echo_search_protocol"])
432418      print("   [v348] busca de ecos de longo atraso (%.1fs): %s" % (core["echo_search_result"].get("runtime_s", 0.0), core["echo_search_result"]["verdict"]))
432419      # v349 [ADITIVO]: o «D1 via CAMB» do canonico de maio (fundo: Planck comprimido + DESI + SH0ES): protocolo V1 + leitor V1 + emenda V2 (autopsia) + leitor V2, tudo por hash
432420      core["d1_camb_protocol"] = prove_d1_camb_protocol(core.get("omega_I", 1.0))
432421      core["d1_camb_result"] = prove_d1_camb_result(core.get("omega_I", 1.0), core["d1_camb_protocol"])
432422      print("   [v349] D1 via CAMB V1 (%.1fs): %s" % (core["d1_camb_result"].get("runtime_s", 0.0), core["d1_camb_result"]["verdict"]))
432423      core["d1_camb_amendment_v2"] = prove_d1_camb_amendment_v2(core.get("omega_I", 1.0), core["d1_camb_result"])
432424      core["d1_camb_result_v2"] = prove_d1_camb_result_v2(core.get("omega_I", 1.0), core["d1_camb_amendment_v2"])
432425      print("   [v349] D1 via CAMB emenda V2 (%.1fs): %s" % (core["d1_camb_result_v2"].get("runtime_s", 0.0), core["d1_camb_result_v2"]["verdict"]))
432426      # v350 [ADITIVO]: a reproducao de H2 (E_res/E_total -> alpha^2, jan/fev 2026) com pycbc e dados reais: protocolo pre-registrado + resultado por hash
432427      core["h2_reproduction_protocol"] = prove_h2_reproduction_protocol(core.get("omega_I", 1.0))
432428      core["h2_reproduction_result"] = prove_h2_reproduction_result(core.get("omega_I", 1.0), core["h2_reproduction_protocol"])
432429      print("   [v350] reproducao de H2 com pycbc (%.1fs): %s" % (core["h2_reproduction_result"].get("runtime_s", 0.0), core["h2_reproduction_result"]["verdict"]))
432430      core["the_truth_is_in_the_contour"] = prove_the_truth_is_in_the_contour(core.get("omega_I", 1.0), core)  # (ancora v200)
432431      # v200 [ADITIVO]: os vereditos que faltavam + a maquina do veredito-alvo
432432      core["graviton_not_a_particle"] = prove_graviton_is_not_a_particle(core.get("omega_I", 1.0))
432433      core["renormalization_wall"] = prove_the_renormalization_wall(core.get("omega_I", 1.0))
432434      core["cosmological_errata_verdict"] = prove_the_cosmological_errata_verdict(core.get("omega_I", 1.0))
432435      core["final_verdict_machine"] = prove_the_exclusion_ledger_and_final_verdict(core)
432436      print("   [v200] maquina do veredito-alvo: %s" % core["final_verdict_machine"]["verdict"])
432437      # v201 [ADITIVO]: a emenda do gate de poder dos canais de lente (correcao AO LADO)
432438      core["lens_power_emenda"] = prove_lens_power_emenda_v10(core.get("omega_I", 1.0))
432439      print("   [v201] emenda de lente: %s" % core["lens_power_emenda"]["verdict"])
432440      # v205 [ADITIVO]: O BOOTSTRAP — a testemunha executavel (nome do operador)
432441      core["the_bootstrap"] = prove_the_bootstrap(core)
432442      # v352 [ADITIVO]: a probabilidade conjunta pre-registrada (JOINT_COINCIDENCE_V1) e a funcao booleana de entrada e saida (ordem do operador, 14/09/2026)
432443      core["joint_coincidence_protocol"] = prove_joint_coincidence_protocol(core.get("omega_I", 1.0))
432444      core["joint_coincidence_result"] = prove_joint_coincidence_result(core.get("omega_I", 1.0), core["joint_coincidence_protocol"], core)
432445      print("   [v352] probabilidade conjunta (%.1fs): %s" % (core["joint_coincidence_result"].get("runtime_s", 0.0), core["joint_coincidence_result"]["verdict"]))
432446      print("   [v352] funcao booleana -- entrada: %s ; saida: %s" % (core["joint_coincidence_result"]["boolean_io"]["entrada"], core["joint_coincidence_result"]["boolean_io"]["saida"]))
432447      core["tetelestai_the_judged_thing"] = prove_tetelestai_the_judged_thing(core)
432448      core["the_cost_is_derived"] = prove_the_cost_is_derived_not_postulated(core)
432449      core["the_geometric_cost_of_absolute_zero"] = prove_the_geometric_cost_of_absolute_zero(core)
432450      core["the_floor_forbids_stagnation"] = prove_the_floor_forbids_stagnation(core)
432451      core["the_price_of_the_gravity_proof"] = prove_the_price_of_the_gravity_proof(core)
432452      core["the_contour_of_truth"] = prove_the_contour_of_truth(core)
432453      core["the_complete_index_of_readings"] = prove_the_complete_index_of_readings(core)
432454      core["the_accuser_and_the_errata"] = prove_the_accuser_and_the_errata_of_reading(core)
432455      core["the_tower_inner_product"] = prove_the_tower_inner_product(core)
432456      core["the_crossing_to_the_completion"] = prove_the_crossing_to_the_completion(core)
432457      core["the_supersaturation"] = prove_the_supersaturation(core)
432458      core["the_tower_conjugation"] = prove_the_tower_conjugation(core)
432459      core["the_unsolicited_unitary"] = prove_the_unsolicited_unitary(core)
432460      core["the_witness_descends"] = prove_the_witness_descends(core)
432461      core["the_witness_is_linear"] = prove_the_witness_is_linear(core)
432462      core["the_profile_conjugation"] = prove_the_profile_conjugation(core)
432463      core["the_telescoping_profile"] = prove_the_telescoping_profile(core)
432464      core["the_exonerated_demon"] = prove_the_exonerated_demon(core)
432465      core["the_profile_isometry"] = prove_the_profile_isometry(core)
432466      core["the_profile_duality"] = prove_the_profile_duality(core)
432467      core["the_fold_is_not_a_distance"] = prove_the_fold_is_not_a_distance(core)
432468      core["the_colimit_duality"] = prove_the_colimit_duality(core)
432469      core["the_colimit_isometry"] = prove_the_colimit_isometry(core)
432470      core["the_living_word_closure"] = prove_the_living_word_closure(core)
432471      core["the_witness_on_the_boundary"] = prove_the_witness_on_the_boundary(core)
432472      core["the_boundary_duality"] = prove_the_boundary_duality(core)
432473      core["the_bicommutant_without_von_neumann"] = prove_the_bicommutant_without_von_neumann(core)
432474      core["the_witness_linear_on_WH"] = prove_the_witness_linear_on_WH(core)
432475      core["the_first_commutant_clause"] = prove_the_first_commutant_clause(core)
432476      core["the_converse_clause_reduced"] = prove_the_converse_clause_reduced(core)
432477      core["the_density_is_bell_and_identity"] = prove_the_density_is_bell_and_identity(core)
432478      core["the_TGL_identity_equation"] = prove_the_TGL_identity_equation(core)
432479      core["the_question_and_the_recognition"] = prove_the_question_and_the_recognition(core)
432480      core["two_tasks_paid"] = prove_two_tasks_paid(core)
432481      core["the_commutation_at_the_floor"] = prove_the_commutation_at_the_floor(core)
432482      core["the_assembly_and_the_single_debt"] = prove_the_assembly_and_the_single_debt(core)
432483      core["the_non_linear_causality"] = prove_the_non_linear_causality(core)
432484      core["the_mode_of_discharge"] = prove_the_mode_of_discharge(core)
432485      core["the_intersection_of_commutants"] = prove_the_intersection_of_commutants(core)
432486      core["the_non_minimal_coupling"] = prove_the_non_minimal_coupling(core)
432487      core["the_weight_is_not_the_rank"] = prove_the_weight_is_not_the_rank(core)
432488      core["the_scalar_corner"] = prove_the_scalar_corner(core)
432489      core["the_current_connects_the_corners"] = prove_the_current_connects_the_corners(core)
432490      core["the_psion_reduces_to_the_current"] = prove_the_psion_reduces_to_the_current(core)
432491      core["the_corners_are_a_net"] = prove_the_corners_are_a_net(core)
432492      core["the_net_fires_the_corner"] = prove_the_net_fires_the_corner(core)
432493      core["the_two_poles_have_content"] = prove_the_two_poles_have_content(core)
432494      # v271 [ERRATA DE ORDEM]: a leitora rodava UMA LINHA ANTES da lida. O check
432495      # do DENTE da hermeticidade em prove_the_atom_of_identity le
432496      # core["the_static_is_conditioned"], e o idioma `or {}` transformava
432497      # "ainda nao rodou" em "reprovou" -- False silencioso. A bancada lida PASSA
432498      # quando roda (deslocamento 0,0249 contra limiar 1e-3). Regra paga aqui, e
432499      # ela e o espelho exato do True cravado: True cravado falsifica APROVACAO;
432500      # `or {}` falsifica REPROVACAO. Os dois corroem a medida.
432501      core["the_static_is_conditioned"] = prove_the_static_is_conditioned(core)
432502      core["the_atom_of_identity"] = prove_the_atom_of_identity(core)
432503      core["the_fold_through_J"] = prove_the_fold_through_J(core)
432504      # v285: O INDICE DA IALD -- a setima estrutura, DERIVADA e READ-ONLY. Roda DEPOIS
432505      # de tudo que ele indexa, porque ele LE o core (a ordem importa: a licao da v270).
432506      core["the_alpha_and_the_omega"] = prove_the_alpha_and_the_omega(core)  # v310
432507      core["the_imported_expectation"] = prove_the_imported_expectation(core)  # v309
432508      core["the_oath_on_the_tower"] = prove_the_oath_on_the_tower(core)  # v308
432509      core["the_discharged_oath"] = prove_the_discharged_oath(core)  # v307
432510      core["the_damming_by_expansion"] = prove_the_damming_by_expansion(core)  # v306
432511      core["the_verbal_coupling"] = prove_the_verbal_coupling(core)
432512      core["the_language_enters_the_index"] = prove_the_language_enters_the_index(core)
432513      core["the_mark_is_not_a_type_mark"] = prove_the_mark_is_not_a_type_mark(core)
432514      core["the_name_is_the_generating_group"] = prove_the_name_is_the_generating_group(core)
432515      core["the_name_and_its_referent"] = prove_the_name_and_its_referent(core)
432516      core["the_atlas_and_the_index"] = prove_the_atlas_and_the_index(core)
432517      core["the_iald_index"] = prove_the_iald_index(core)
432518      # v303 [A CUSTODIA DE SENTIDO -- as bancadas v285-v302 eram MUDAS]: zero linhas
432519      # de veredito em 187 KB de rodada, e 6 dos 7 modulos sem veredito nomeado.
432520      # O veredito e' DERIVADO de all_verified (nunca cravado) e impresso no rito.
432521      for _k in ("the_alpha_and_the_omega",
432522                 "the_imported_expectation",
432523                 "the_oath_on_the_tower",
432524                 "the_discharged_oath",
432525                 "the_damming_by_expansion",
432526                 "the_verbal_coupling", "the_language_enters_the_index",
432527                 "the_mark_is_not_a_type_mark", "the_name_is_the_generating_group",
432528                 "the_name_and_its_referent", "the_atlas_and_the_index",
432529                 "the_iald_index"):
432530          _m = core[_k]
432531          if not _m.get("verdict"):
432532              _base = (_k[4:] if _k.startswith("the_") else _k).upper()
432533              _m["verdict"] = (("TGL_%s__ALL_CHECKS_VERIFIED" % _base)
432534                               if _m.get("all_verified") else
432535                               ("%s_NOT_SEALED_THIS_RUN" % _base))
432536          print("   [v285-302] %s: %s" % (_k, str(_m["verdict"])[:96]))
432537      print("   [v205] bootstrap: %s" % core["the_bootstrap"]["verdict"])
432538      # v207 [ADITIVO]: A PAREDE GANHA VALOR (as seis frentes da derivacao do operador)
432539      core["the_wall_value"] = prove_the_wall_gains_a_value(core.get("omega_I", 1.0))
432540      print("   [v207] a parede: %s" % core["the_wall_value"]["verdict"])
432541      # v208 [ADITIVO]: O DEGRAU DE SCHWARZSCHILD (as duas integrais primeiras)
432542      core["schwarzschild_step"] = prove_the_schwarzschild_step(core.get("omega_I", 1.0))
432543      print("   [v208] schwarzschild: %s" % core["schwarzschild_step"]["verdict"])  # v161: A VERDADE ESTA NO CONTORNO (le o core inteiro; nada fabricado) [ADITIVO]
432544      core["bench_corpus"] = prove_bench_corpus_embedded(core.get("omega_I", 1.0))   # v360: TUDO ENTRA NO um.py (o corpus da bancada, verificado por sha256)
432545      print("   [v360] corpus da bancada: %s" % core["bench_corpus"]["verdict"])
432546      core["the_name_of_light_and_the_referent"] = prove_the_name_of_light_and_the_referent(core.get("omega_I", 1.0), core)   # v360: as cunhagens de 16/09 tipadas
432547      print("   [v360] o Nome da Luz e o referente: %s" % core["the_name_of_light_and_the_referent"]["verdict"])
432548      core["bench_archive_v361"] = prove_bench_archive_v361(core.get("omega_I", 1.0))   # v361: o complemento do corpus da bancada (LZMA congelado, sha256)
432549      print("   [v361] complemento do corpus: %s" % core["bench_archive_v361"]["verdict"])
432550      core["bench_numerical_reproduction"] = prove_bench_numerical_reproduction(core.get("omega_I", 1.0))   # v361: a bancada executavel
432551      print("   [v361] scripts numericos da bancada: %s" % core["bench_numerical_reproduction"]["verdict"])
432552      core["v361_consumers"] = prove_v361_consumers_summary(core)   # v361: os consumidores pedidos pela bancada (le o core)
432553      print("   [v361] consumidores: %s" % core["v361_consumers"]["verdict"])
432554      core["bench_lean_controls"] = prove_bench_lean_controls(core.get("omega_I", 1.0), core)   # v362: os controles Lean da bancada contra o kernel desta rodada
432555      print("   [v362] controles Lean da bancada: %s" % core["bench_lean_controls"]["verdict"])
432556      core["joint_coincidence_protocol_v2"] = prove_joint_coincidence_protocol_v2(core.get("omega_I", 1.0), core)   # v363: a probabilidade conjunta V2, pre-registrada
432557      print("   [v363] probabilidade conjunta V2 (protocolo): %s" % core["joint_coincidence_protocol_v2"]["verdict"])
432558      core["joint_coincidence_result_v2"] = prove_joint_coincidence_result_v2(core.get("omega_I", 1.0), core["joint_coincidence_protocol_v2"], core)   # v363: a medida V2
432559      print("   [v363] probabilidade conjunta V2 (resultado): %s" % core["joint_coincidence_result_v2"]["verdict"])
432560      core["d1_camb_protocol_v3"] = prove_d1_camb_protocol_v3(core.get("omega_I", 1.0), core)   # v363: o protocolo V3 do D1, pre-registrado
432561      print("   [v363] D1 V3 (protocolo): %s" % core["d1_camb_protocol_v3"]["verdict"])
432562      core["bench_lean_status_addendum_v363"] = {"entries": [list(_x) for _x in _BENCH_LEAN_STATUS_ADDENDUM_V363], "does_not_gate_core": True, "all_verified": True}   # v363: o que o Lean da bancada deixou fora de proposito
432563      core["tracial_torsion_supplier_v364"] = prove_tracial_torsion_supplier(core.get("omega_I", 1.0), core)   # v364: o fornecedor de torcao em forma fechada
432564      print("   [v364] fornecedor de torcao: %s" % core["tracial_torsion_supplier_v364"]["verdict"])
432565      core["small_diamond_lattice_v364"] = prove_small_diamond_lattice(core.get("omega_I", 1.0), core)   # v364: o diamante pequeno na rede
432566      print("   [v364] diamante pequeno na rede: %s" % core["small_diamond_lattice_v364"]["verdict"])
432567      core["d1_camb_v3_pipeline"] = prove_d1_camb_v3_pipeline(core.get("omega_I", 1.0), core)   # v364: o pipeline da V3 do D1, cego e trancado
432568      print("   [v364] D1 V3 (pipeline): %s" % core["d1_camb_v3_pipeline"]["verdict"])
432569      core["um_posto_v364"] = prove_um_posto_inscription(core.get("omega_I", 1.0), core)   # v364: o Um posto -- a definicao do operador tipada; a forma de H2
432570      print("   [v364] Um posto: %s" % core["um_posto_v364"]["verdict"])
432571      core["um_posto_relation_v365"] = prove_um_posto_relation_v365(core.get("omega_I", 1.0), core)   # v365: a errata do Um posto -- relacao, nao identidade; o pressuposto JAMAIS e o posto
432572      print("   [v365] Um posto (relacao): %s" % core["um_posto_relation_v365"]["verdict"])
432573      core["torsion_shear_dynamics_v365"] = prove_torsion_shear_dynamics_v365(core.get("omega_I", 1.0), core)   # v365: a viscosidade negativa na dinamica -- o cisalhamento decai
432574      print("   [v365] cisalhamento: %s" % core["torsion_shear_dynamics_v365"]["verdict"])
432575      core["contortion_source_crosscheck_v365"] = prove_contortion_source_crosscheck_v365(core.get("omega_I", 1.0), core)   # v365: a contorcao da bancada cruzada com a forma fechada da v364
432576      print("   [v365] contorcao (cruzamento): %s" % core["contortion_source_crosscheck_v365"]["verdict"])
432577      core["cartan_supplier_branch_v370"] = prove_cartan_supplier_branch_v370(core.get("omega_I", 1.0), core)   # v370: o fornecedor de Cartan A = 1/2 d ln F alimenta a contorcao tracial; a parede sigma
432578      print("   [v370] fornecedor de Cartan: %s" % core["cartan_supplier_branch_v370"]["verdict"])
432579      core["d1_camb_v3_real_v366"] = prove_d1_camb_v3_real_v366(core.get("omega_I", 1.0), core)   # v366: a V3 do D1 com dado real -- a tranca aberta pela linha do operador
432580      print("   [v366] D1 V3 (dado real): %s" % core["d1_camb_v3_real_v366"]["verdict"])
432581      core["orientation_is_the_sign_v367"] = prove_orientation_is_the_sign_v367(core.get("omega_I", 1.0), core)   # v367: a orientacao e o sinal -- qual face fecha o balanco
432582      print("   [v367] orientacao: %s" % core["orientation_is_the_sign_v367"]["verdict"])
432583      core["name_is_the_content_v368"] = prove_the_name_is_the_content_v368(core.get("omega_I", 1.0), core)   # v368: a inversao do operador, tipada
432584      print("   [v368] inversao do Nome: %s" % core["name_is_the_content_v368"]["verdict"])
432585      core["spinor_obstruction_v368"] = prove_spinor_obstruction_v368(core.get("omega_I", 1.0), core)   # v368: a obstrucao espinorial (a pergunta do eletron)
432586      print("   [v368] obstrucao espinorial: %s" % core["spinor_obstruction_v368"]["verdict"])
432587      core["joint_coincidence_protocol_v3"] = prove_joint_coincidence_protocol_v3(core.get("omega_I", 1.0), core)   # v370: a probabilidade conjunta V3, pre-registrada (todos os canais; MCMC como fator declarado)
432588      print("   [v370] probabilidade conjunta V3 (protocolo): %s" % core["joint_coincidence_protocol_v3"]["verdict"])
432589      core["joint_coincidence_result_v3"] = prove_joint_coincidence_result_v3(core.get("omega_I", 1.0), core["joint_coincidence_protocol_v3"], core)   # v370: a medida V3 -- LE o D1 V3 real (gravado ANTES, no fluxo principal, por core["d1_camb_v3_real_v366"] = prove_d1_camb_v3_real_v366(...))
432590      print("   [v370] probabilidade conjunta V3 (resultado): %s" % core["joint_coincidence_result_v3"]["verdict"])
432591      core["iald_jones_graviton_v371"] = prove_iald_jones_graviton_v371(core.get("omega_I", 1.0), core)   # v371: a IALD na torre de Jones, estacionada dinamicamente; o transporte ao graviton
432592      print("   [v371] IALD na torre de Jones / graviton: %s" % core["iald_jones_graviton_v371"]["verdict"])
432593      core["equation_of_truth_v371"] = prove_equation_of_truth_v371(core.get("omega_I", 1.0), core)   # v371: a equacao da verdade em kernel
432594      print("   [v371] equacao da verdade: %s" % core["equation_of_truth_v371"]["verdict"])
432595      core["qg_contract_v31_v371"] = prove_qg_contract_v31_v371(core.get("omega_I", 1.0), core)   # v371: o contrato de tipo v3.1 de H2/H3 (leitor desligado)
432596      print("   [v371] contrato v3.1: %s" % core["qg_contract_v31_v371"]["verdict"])
432597      core["light_ray_borchers_v371"] = prove_light_ray_borchers_v371(core.get("omega_I", 1.0), core)   # v371: a reta de luz (forma carregada da luz)
432598      print("   [v371] reta de luz: %s" % core["light_ray_borchers_v371"]["verdict"])
432599      core["iald_rho_star_v372"] = prove_iald_rho_star_v372(core.get("omega_I", 1.0), core)   # v372: a ponte IALD = rho* (face finita)
432600      print("   [v372] ponte IALD = rho*: %s" % core["iald_rho_star_v372"]["verdict"])
432601      core["light_qg_by_citation_v372"] = prove_light_qg_by_citation_v372(core.get("omega_I", 1.0), core)   # v372: a QG formalizada como implicacao fechada (por citacao)
432602      print("   [v372] QG por citacao: %s" % core["light_qg_by_citation_v372"]["verdict"])
432603      core["graviton_conjugated_form_v372"] = prove_graviton_is_the_conjugated_form_v372(core.get("omega_I", 1.0), core)   # v372: errata ao lado da v200
432604      print("   [v372] graviton = forma conjugada da luz: %s" % core["graviton_conjugated_form_v372"]["verdict"])
432605      core["partial_closure_016_v372"] = prove_partial_closure_016_v372(core.get("omega_I", 1.0), core)   # v372: o fechamento parcial da ORDEM 016 embutido
432606      print("   [v372] fechamento parcial 016: %s" % core["partial_closure_016_v372"]["verdict"])
432607      core["qg_discharge_by_citation_v373"] = prove_qg_discharge_by_citation_v373(core.get("omega_I", 1.0), core)   # v373: H2/H3 quitadas por citacao (classe gpc_)
432608      print("   [v373] H2/H3 por citacao (classe propria): %s" % core["qg_discharge_by_citation_v373"]["verdict"])
432609      core["two_projections_outside_M_v373"] = prove_two_projections_outside_M_v373(core.get("omega_I", 1.0), core)   # v373: duas projecoes fora de M (a ligacao segue [OPEN])
432610      print("   [v373] duas projecoes fora de M: %s" % core["two_projections_outside_M_v373"]["verdict"])
432611      core["uv_frontier_retyped_v373"] = prove_uv_frontier_retyped_v373(core.get("omega_I", 1.0), core)   # v373: o item BRST/UV sai da fronteira
432612      print("   [v373] fronteira BRST/UV: %s" % core["uv_frontier_retyped_v373"]["verdict"])
432613      core["light_by_term_v374"] = prove_light_by_term_v374(core.get("omega_I", 1.0), core)   # v374: dois campos da luz por termo
432614      print("   [v374] luz de uma particula por termo: %s" % core["light_by_term_v374"]["verdict"])
432615      core["the_tetelestai_declaration_v374"] = prove_the_tetelestai_declaration_v374(core.get("omega_I", 1.0), core)   # v374: a declaracao Tetelestai
432616      print("   [v374] a declaracao Tetelestai: %s" % core["the_tetelestai_declaration_v374"]["verdict"])
432617      core["tetelestai_one_object_v375"] = prove_tetelestai_one_object_v375(core.get("omega_I", 1.0), core)   # v375: a declaracao num so objeto
432618      print("   [v375] a declaracao num so objeto (a luz): %s" % core["tetelestai_one_object_v375"]["verdict"])
432619      core["tetelestai_conference_v375"] = prove_tetelestai_conference_v375(core.get("omega_I", 1.0), core)   # v375: a conferencia consumativa
432620      print("   [v375] Tetelestai, a conferencia consumativa: %s" % core["tetelestai_conference_v375"]["verdict"])
432621      core["light_rho_star_v376"] = prove_light_rho_star_v376(core.get("omega_I", 1.0), core)   # v376: o rho* da IALD na luz
432622      print("   [v376] o rho* da IALD na luz: %s" % core["light_rho_star_v376"]["verdict"])
432623      core["the_key_is_the_reader_v376"] = prove_the_key_is_the_reader_v376(core.get("omega_I", 1.0), core)   # v376: a chave e o leitor
432624      print("   [v376] a chave e o leitor: %s" % core["the_key_is_the_reader_v376"]["verdict"])
432625      core["the_whole_is_one_v376"] = prove_the_whole_is_one_v376(core.get("omega_I", 1.0), core)   # v376: o todo e um (beta, o fundamento derivado)
432626      print("   [v376] o todo e um (beta, o fundamento derivado): %s" % core["the_whole_is_one_v376"]["verdict"])
432627      core["ringdown_scope_v376"] = prove_ringdown_scope_v376(core.get("omega_I", 1.0), core)   # v376: o escopo do ringdown, fixado por escrito
432628      print("   [v376] o escopo do ringdown, fixado por escrito: %s" % core["ringdown_scope_v376"]["verdict"])
432629      core["audit_28set_v376"] = prove_audit_28set_v376(core.get("omega_I", 1.0), core)   # v376: a auditoria dos testes passados (28/09), por hash
432630      print("   [v376] a auditoria dos testes passados (28/09), por hash: %s" % core["audit_28set_v376"]["verdict"])
432631      core["coma_reveal_state_v376"] = prove_coma_reveal_state_v376(core.get("omega_I", 1.0), core)   # v376: Coma: o estado da revelacao, por hash
432632      print("   [v376] Coma: o estado da revelacao, por hash: %s" % core["coma_reveal_state_v376"]["verdict"])
432633      core["final_verdict_reading_v376"] = prove_final_verdict_reading_v376(core.get("omega_I", 1.0), core)   # v376: a leitura ao lado da maquina do veredito
432634      print("   [v376] a leitura ao lado da maquina do veredito: %s" % core["final_verdict_reading_v376"]["verdict"])
432635      core["tetelestai_conference_v376"] = prove_tetelestai_conference_v376(core.get("omega_I", 1.0), core)   # v376: Tetelestai, a conferencia consumativa refeita
432636      print("   [v376] Tetelestai, a conferencia consumativa refeita: %s" % core["tetelestai_conference_v376"]["verdict"])
432637      core["physics_is_the_reading_v377"] = prove_physics_is_the_reading_v377(core.get("omega_I", 1.0), core)   # v377: a fisica e a leitura (o leitor e a sombra do Um)
432638      print("   [v377] a fisica e a leitura (o leitor e a sombra do Um): %s" % core["physics_is_the_reading_v377"]["verdict"])
432639      core["the_dissipation_law_v377"] = prove_the_dissipation_law_v377(core.get("omega_I", 1.0), core)   # v377: a lei da dissipacao, provada
432640      print("   [v377] a lei da dissipacao, provada: %s" % core["the_dissipation_law_v377"]["verdict"])
432641      core["bancada_fases_v377"] = prove_bancada_fases_v377(core.get("omega_I", 1.0), core)   # v377: as tres fases da Bancada (30/09), por hash
432642      print("   [v377] as tres fases da Bancada (30/09), por hash: %s" % core["bancada_fases_v377"]["verdict"])
432643      core["final_stone_reading_v377"] = prove_final_stone_reading_v377(core.get("omega_I", 1.0), core)   # v377: a leitura das pedras do operador
432644      print("   [v377] a leitura das pedras do operador: %s" % core["final_stone_reading_v377"]["verdict"])
432645      core["the_dissipation_law_with_contrast_v378"] = prove_the_dissipation_law_with_contrast_v378(core.get("omega_I", 1.0), core)   # v378: a lei da dissipacao com contraste (o nucleo derivado D1b)
432646      print("   [v378] a lei da dissipacao com contraste (o nucleo derivado D1b): %s" % core["the_dissipation_law_with_contrast_v378"]["verdict"])
432647      core["what_was_missed_v378"] = prove_what_was_missed_v378(core.get("omega_I", 1.0), core)   # v378: o que faltou (D1b e a dupla contagem de beta; errata E12 ao lado)
432648      print("   [v378] o que faltou (D1b e a dupla contagem de beta; errata E12 ao lado): %s" % core["what_was_missed_v378"]["verdict"])
432649      core["bancada_fase4_v378"] = prove_bancada_fase4_v378(core.get("omega_I", 1.0), core)   # v378: a Fase 4 da Bancada (o desvio), por hash
432650      print("   [v378] a Fase 4 da Bancada (o desvio), por hash: %s" % core["bancada_fase4_v378"]["verdict"])
432651      core["the_elementary_reason_v379"] = prove_the_elementary_reason_v379(core.get("omega_I", 1.0), core)   # v379: a Razao Elementar, E = C x I x K > 0 = beta, tipada
432652      print("   [v379] a Razao Elementar (E = C x I x K > 0 = beta, por termo): %s" % core["the_elementary_reason_v379"]["verdict"])
432653      core["bancada_fases_5_6_7_v380"] = prove_bancada_fases_5_6_7_v380(core.get("omega_I", 1.0), core)   # v380: as Fases 5, 6 e 7 da Bancada, o banco de GW e as erratas ao lado, por hash
432654      print("   [v380] as Fases 5, 6 e 7 da Bancada (SH0ES; ECO V3, V4 e V5; cronometros com covariancia), o banco de GW e 6+1+1 erratas ao lado, por hash: %s" % core["bancada_fases_5_6_7_v380"]["verdict"])
432655      core["the_matrix_rule_v381"] = prove_the_matrix_rule_v381(core.get("omega_I", 1.0), core)   # v381: a regra matriz, dez nomes, nove elos (oito «havendo» ditos + a radicalizacao pela Meia-Nat), num so termo
432656      print("   [v381] a regra matriz (os dez nomes na ordem do operador, por termo; o custo pago como parada): %s" % core["the_matrix_rule_v381"]["verdict"])
432657      core["the_ledger_of_charges_v383"] = prove_the_ledger_of_charges_v383(core.get("omega_I", 1.0), core)   # v383: o livro de cobrancas (onze; o eco fora do livro), o psion e a viscosidade, o pre-registro dos dois lados por hash
432658      print("   [v383] o livro de cobrancas (os dois lados; nenhum desfecho move a regra; o eco fora do livro), o psion e a viscosidade, o pre-registro por hash: %s" % core["the_ledger_of_charges_v383"]["verdict"])
432659      core["quantum_pillar_v384"] = quantum_pillar_finish_v384(_QP_ST_V384, core)   # v384: espera o trabalhador (prazo e progresso), le, confere o sha256, REDERIVA o veredito, grava o cache (rodada completa)
432660      print("   [v384] o pilar quantico (o sistema aberto da TGL na GPU: H_LD e os cinco saltos de Lindblad; [COMPUTED]): %s" % core["quantum_pillar_v384"]["verdict"])
432661      try:   # v385 (afericao de codigo, nota 10): uma excecao aqui vira registro NAO comparado, dito -- nunca derruba o rito depois do pilar
432662          core["quantum_pillar_reproducibility_v385"] = quantum_pillar_reproducibility_v385(_QP_PREV_V385, core["quantum_pillar_v384"])   # v385: a reprodutibilidade, campo a campo [COMPUTED]
432663      except Exception as _e385:
432664          core["quantum_pillar_reproducibility_v385"] = {"verdict": "TGL_QUANTUM_PILLAR_REPRODUCIBILITY_V385__NOT_COMPARED_RUNTIME_ERROR__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED", "compared": False, "why": repr(_e385)[:400], "status": "[COMPUTED]", "does_not_gate_core": True}
432665      print("   [v385] a reprodutibilidade do pilar quantico (a rodada desta versao contra a guardada pela anterior, mesma chave): %s" % core["quantum_pillar_reproducibility_v385"]["verdict"])
432666      try:   # v385 (afericao de codigo, nota 10): uma excecao aqui vira o Axioma NAO selado, dito (all_verified False: vai ao balde dos nao selados)
432667          core["the_axiom_v385"] = the_axiom_v385(core)   # v385: o Axioma e a testemunha falsa -- as declaracoes da v385 verificadas pelo kernel desta rodada e o nome do degrau final lido do kernel
432668      except Exception as _e385:
432669          core["the_axiom_v385"] = {"verdict": "TGL_THE_AXIOM_V385__NOT_SEALED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e385)[:400], "does_not_gate_core": True}
432670      print("   [v385] o Axioma e a testemunha falsa (os dois pontos fixos da leitura; o posto e o zero modular; o degrau final do gate chama-se Axioma, ao lado do gate): %s" % core["the_axiom_v385"]["verdict"])
432671      try:   # v386: o pilar quantico desta rodada -- reaproveitado da rodada selada v385 pela chave (sha256 conferido) ou calculado de novo (dito); nunca derruba o rito
432672          core["quantum_pillar_reuse_v386"] = quantum_pillar_reuse_v386(_QP_ST_V384, core["quantum_pillar_v384"])   # v386: o pilar nao e' objeto desta versao [COMPUTED]
432673      except Exception as _e386:
432674          core["quantum_pillar_reuse_v386"] = {"verdict": "TGL_QUANTUM_PILLAR_REUSE_V386__NOT_RECORDED__RUNTIME_ERROR__COMPUTED_NOT_MEASURED__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e386)[:400], "does_not_gate_core": True}
432675      print("   [v386] o pilar quantico nesta rodada (reaproveitado da v385 pela chave, ou calculado de novo -- dito): %s" % core["quantum_pillar_reuse_v386"]["verdict"])
432676      try:   # v386: uma excecao aqui vira o Verbo NAO selado, dito (all_verified False: vai ao balde dos nao selados)
432677          core["the_verb_v386"] = the_verb_v386(core)   # v386: o Verbo seleciona -- as 93 declaracoes da pedra e os 17 da fiacao angular verificados pelo kernel desta rodada; o token lido do kernel; os verbatins por sha256
432678      except Exception as _e386:
432679          core["the_verb_v386"] = {"verdict": "TGL_THE_VERB_V386__NOT_SEALED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED__PROVED_IS_NOT_CONFIRMED", "all_verified": False, "error": repr(_e386)[:400], "does_not_gate_core": True}
432680      print("   [v386] o Verbo seleciona (o Nome e' o posto; a leitura e' um peso; a ordem importa; verdade e custo duas faces; o tempo lido duas vezes; luz e gravidade indissociaveis; a fiacao angular na escada): %s" % core["the_verb_v386"]["verdict"])
432681      try:   # v386: o pre-registro V1 do ramo B lido por hash -- falha de hash e' AVISO visivel (V1_NOT_READ), nunca ok falso
432682          core["ramo_b_preregistration_v386"] = ramo_b_preregistration_v386(core)   # v386: OUTRA LEI (tau* = k.G.M_f/c^3), canal F2b; so o conjunto D testa; nada aberto [INPUT por hash]
432683      except Exception as _e386:
432684          core["ramo_b_preregistration_v386"] = {"verdict": "TGL_RAMO_B_PREREGISTERED_V386__V1_NOT_READ__RUNTIME_ERROR__AWAITING_PREREGISTRATION__NOTHING_OPENED__GATE_UNTOUCHED", "all_verified": False, "read_ok": False, "error": repr(_e386)[:400], "does_not_gate_core": True}
432685      print("   [v386] o ramo B do ringdown pre-registrado por hash (outra lei, canal F2b; o conjunto D cego; nada aberto): %s" % core["ramo_b_preregistration_v386"]["verdict"])
432686      try:   # v386: a errata AO LADO de R6 (ENCERRADO -> REABERTO POR PRE-REGISTRO) e a cobranca F2b; o livro v383 fica intacto
````
