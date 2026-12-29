<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 478 de 484 · reading edition, part 478 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 431.322 a 432.072 do um.py; bytes [74034149, 74108870) da fonte (o original exato desta faixa: `curl -L -r 74034149-74108869 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0477.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0479.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0478.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
431322      print("  O ASSALTO AS DUAS PAREDES [v112 -- mandato: 'enfrente as paredes']: %s" % _wa.get("verdict"))
431323      print("    P1 EMERGENCIA REDUZIDA (Jacobson na familia): Clausius nulo => equacao de campo, via o ZERO DE BIANCHI; fonte nula => plano; kappa^2 emerge no cosh global")
431324      print("    P2 TESTEMUNHA: FullWitnessData HABITADA (acao geometrica GENUINA: Mult Z translada regioes; covariancia exata; lei do fluxo v102) -- nome NAO-reservado")
431325      for _k, _v in (_wa.get("checks") or []):
431326          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431327      print("    [as paredes ENCOLHERAM a: (i) Raychaudhuri continuo; (ii) Poincare fibro-sensivel + III_1 -- o V2 segue RESERVADO; o UM ABSOLUTO fecha com A NATUREZA (DES/HSC, kappa, LRG/ELG)]")
431328      _gr = core.get("graviton_reading", {}) or {}
431329      print("  A LEITURA DO GRAVITON [v113 -- a 2a derivada do zero; a engrenagem hiperbolica 2:1]: %s" % _gr.get("verdict"))
431330      print("    o par em UM teorema: Gamma_temporal(1) = 1 != 0 com R = 0 (gauge) E R_espacial(1) = -4 != 0 (fisico) -- a 1a derivada nao decide, a 2a decide")
431331      for _k, _v in (_gr.get("checks") or []):
431332          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431333      print("    [g = sqrt|L_phi| deixou de ser so postulado: leitor nos zeros de Bianchi; razao 2:1 (angulo duplo v75); saida cosh sob carga; marcha-re JKJ=-K; spin-2 continuo = parede nomeada]")
431334      _cs = core.get("continuum_shards", {}) or {}
431335      print("  OS ESTILHACOS DO CONTINUO + O TESTE [v114 -- mandato: 'resolva poincare e o continuo; facamos o teste']: %s" % _cs.get("verdict"))
431336      print("    CONTINUO: a EQUACAO DE ONDA do graviton PROVADA (d0^2 h = d1^2 h, qualquer perfil C^2 -- d'Alembert) ; POINCARE: a FIBRA SENTE o grupo (flip e0 = -e0 fixando a regiao)")
431337      for _k, _v in (_cs.get("checks") or []):
431338          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431339      print("    [O TESTE DE BANCADA E' ESTA RODADA: a cadeia de vereditos pre-registrados esta emitida acima (VEREDITO-CADEIA + gate); o dado NOVO da natureza alimentara os ritos v87/v92, que emitem SOZINHOS]")
431340      _vl = core.get("void_floor_lrg", {}) or {}
431341      _vlp = (_vl.get("primary") or {})
431342      print("  O RITO LRG [v115 -- o tracador VIRGEM: DESI DR1 LRG z 0.40-0.80; 'medir beta em si pede LRG/ELG' (v92)]: %s" % _vl.get("verdict"))
431343      print("    NGC: n_vazios=%s ; r_c^cal=%s ; sigma=%s ; L5=%s ; beta=%s ; poder beta*mu=%s ; espec %s" % (
431344          _vlp.get("n_voids"), _vlp.get("rhat_cal"), _vlp.get("sigma"), _vlp.get("L5"),
431345          _vl.get("beta_floor"), _vlp.get("powered_beta_mu"), str(_vl.get("frozen_lrg_hash", "?"))[:16]))
431346      for _k, _v in (_vl.get("checks") or []):
431347          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431348      _k5 = core.get("void_floor_kappa_v5", {}) or {}
431349      _k5v = (_k5.get("values") or {})
431350      print("  A EMENDA V5 DO KAPPA [v115 -- autopsia do v98: quadro eq->gal CORRIGIDO + mascara in-footprint]: %s" % _k5.get("verdict"))
431351      print("    f_sky=%s ; centros na pegada=%s/%s ; rot validas=%s ; chi2/dof nulos=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s] ; espec %s" % (
431352          _k5v.get("f_sky"), _k5.get("n_kept"), _k5.get("n_voids"), _k5v.get("n_rot_valid"),
431353          _k5v.get("chi2_null_dof"), _k5v.get("fisher_floor"), _k5v.get("r_hat"),
431354          _k5v.get("r_5sigma_lo"), _k5v.get("r_5sigma_hi"), str(_k5.get("frozen_v5_hash", "?"))[:16]))
431355      for _k, _v in (_k5.get("checks") or []):
431356          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431357      print("    [O RITO DO FECHAMENTO: vereditos SOMENTE dos conjuntos pre-registrados; CONFIRMED proibido; o gate formal NAO se move com cosmologia]")
431358      _mc = core.get("master_continuum", {}) or {}
431359      print("  O QUINTO FLIP + AS DEZ DIRECOES [v116 -- mandato: 'feche einstein e a witness; construa a mao']: %s" % _mc.get("verdict"))
431360      _mcv = _mc.get("values", {}) or {}
431361      print("    flags True: %s de 6 ; False: %s (v132: a witness FLIPOU POR CONSTRUCAO) ; SOMBRA: %s" % (
431362          _mcv.get("n_true"), _mcv.get("n_false"), _mc.get("shadow_verdict")))
431363      print("    EINSTEIN: qgStrongCertificate_einstein CUNHADO (contrato com CURVATURA + solda g=E^T.eta.E + Clausius no CONE INTEIRO <=> equacao) -- POR CONSTRUCAO, axiomas limpos")
431364      print("    POINCARE: O(1,3) A MAO (relacao definidora; engrenagem hiperbolica = LEI DE GRUPO) ; R^4 x| O(1,3) FIEL nas regioes ; a fibra SENTE a paridade (e0 -> -e0)")
431365      for _k, _v in (_mc.get("checks") or []):
431366          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431367      print("    [a parede da witness ENCOLHEU a: rep unitaria FIEL do setor conexo (INF-dim) + III_1; o V2 segue RESERVADO; o selo NAO se moveu: 5 < 6 + fisica + dado]")
431368      _iw = core.get("inhabited_witness", {}) or {}
431369      print("  A TESTEMUNHA HABITAVEL [v117 -- leitura do operador: os dois zeros + o observador vazio]: %s" % _iw.get("verdict"))
431370      _iwv = _iw.get("values", {}) or {}
431371      print("    0_abs = tipo VAZIO (o observador que nao existe) / 0_modular = HABITADO (ker N = atomo do Nome, tau=1) ; integral do modo zero re-derivada = %s (faces %s)" % (
431372          _iwv.get("zero_mode_integral"), _iwv.get("zero_mode_half_face")))
431373      print("    a conjugacao e' das FACES do zero (JKJ=-K; ponto fixo = zero; 1/2+1/2) e a soma das faces E' a inscricao do Um (P_F Omega = Omega)")
431374      for _k, _v in (_iw.get("checks") or []):
431375          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431376      print("    [estatuto: ancoras [REAL] verificadas ao vivo; as palavras 'observador/abertura/casa' = [ONTO]; III_1 e' DEFINIDO por 'o unico traco e' zero' -- a leitura aponta a propria parede restante]")
431377      _fr = core.get("faithful_rep", {}) or {}
431378      print("  A REPRESENTACAO FIEL [v118 -- Poincare inteiro age unitariamente em L2(R4)]: %s" % _fr.get("verdict"))
431379      print("    a unitariedade NASCE de eta (|det|=1 => Lebesgue preservada) ; U(1)=id ; U(g)U(h)=U(gh) ; FIEL: todo g != 1 move um vetor (medida positiva); o BOOST agora e' visto")
431380      for _k, _v in (_fr.get("checks") or []):
431381          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431382      print("    [o residuo da witness ENCOLHEU a: fusao da rep as fibras (mecanica nomeada) + III_1; o V2 segue RESERVADO; gate 5T/1F; selo IMOVEL]")
431383      _ta = core.get("traceless_algebra", {}) or {}
431384      print("  A PAREDE DE FUNDO, 1o TIJOLO [v119 -- 'o unico traco e' zero' no nivel da ALGEBRA]: %s" % _ta.get("verdict"))
431385      print("    a BIPARTICAO de ell2 (cE.u=1, cO.v=1, u.cE+v.cO=1) mata phi(1) por traco puro; a positividade quadratica mata o resto; B(ell2) = 1o objeto de von Neumann do programa")
431386      for _k, _v in (_ta.get("checks") or []):
431387          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431388      print("    [honestidade: B(ell2) e' I-infinito -- o PESO Tr sobrevive; a parede III_1 = matar tambem o peso (pesos+normalidade+Araki-Woods = o programa); dois assassinos de traco em kernel: fluxo v45 + algebra v119]")
431389      _sw = core.get("semifinite_weight", {}) or {}
431390      print("  O PESO QUE SOBREVIVE [v120 -- Tr em kernel; onde a regua estoura decide o tipo]: %s" % _sw.get("verdict"))
431391      print("    Tr(1) = INFINITO ; Tr(P_Nome) = 1 = omega(I) (a 3a face da identidade do canto) ; Tr(u.a.cE) = Tr(a): a biparticao ABSORVIDA (inf = 2.inf)")
431392      for _k, _v in (_sw.get("checks") or []):
431393          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431394      print("    [o par v119+v120 = a DICOTOMIA da classificacao provada na casa do Nome: o estado estoura no finito (morre), o peso estoura no infinito (vive); III_1 = o fator sem NENHUM peso -- nomeado]")
431395      _su = core.get("void_shear_unblinding", {}) or {}
431396      _suv = _su.get("values", {}) or {}
431397      print("  O ATO DA DESBLINDAGEM [v121 -- a suite independente V3 no shear KiDS; o ato que o v73 reservou]: %s" % _su.get("verdict"))
431398      print("    n_vazios=%s ; nulos(gt/gx)=%s/%s ; B-mode vazios=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s] ; espec %s" % (
431399          _su.get("n_voids"), _suv.get("chi2_null_t"), _suv.get("chi2_null_x"),
431400          _suv.get("chi2_void_bmode"), _suv.get("fisher_floor"), _suv.get("r_hat"),
431401          _suv.get("r_5sigma_lo"), _suv.get("r_5sigma_hi"), str(_su.get("frozen_shear_hash", "?"))[:16]))
431402      for _k, _v in (_su.get("checks") or []):
431403          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431404      print("    [o shear pesa MATERIA (FALSIFIED alcancavel); mocks de injecao = limite NOMEADO; os flags experimentais do gate NAO foram tocados -- fail-closed]")
431405      _s2 = core.get("void_shear_v2", {}) or {}
431406      _s2v = _s2.get("values", {}) or {}
431407      print("  A EMENDA V2 DO SHEAR [v122 -- autopsia: granularidade do jk; fix 10/quartil + fallback]: %s" % _s2.get("verdict"))
431408      print("    n_vazios=%s ; fallback=%s ; jk_eff=%s ; B-mode=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s]" % (
431409          _s2.get("n_voids"), _s2.get("fallback_used"), _s2v.get("n_jk_eff"),
431410          _s2v.get("chi2_void_bmode"), _s2v.get("fisher_floor"), _s2v.get("r_hat"),
431411          _s2v.get("r_5sigma_lo"), _s2v.get("r_5sigma_hi")))
431412      for _k, _v in (_s2.get("checks") or []):
431413          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431414      _k6 = core.get("void_floor_kappa_v6", {}) or {}
431415      _k6v = _k6.get("values", {}) or {}
431416      print("  A EMENDA V6 DO KAPPA [v122 -- ACT DR6 PROFUNDO; equatorial validado; baseline SUBTRAIDO]: %s" % _k6.get("verdict"))
431417      print("    f_sky=%s ; concentracao=%s ; centros na pegada=%s/%s ; rot=%s ; nulos corrigidos chi2/dof=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s]" % (
431418          _k6v.get("f_sky"), _k6v.get("footprint_concentration"), _k6.get("n_kept"), _k6.get("n_voids"),
431419          _k6v.get("n_rot_valid"), _k6v.get("chi2_null_dof"), _k6v.get("fisher_floor"),
431420          _k6v.get("r_hat"), _k6v.get("r_5sigma_lo"), _k6v.get("r_5sigma_hi")))
431421      for _k, _v in (_k6.get("checks") or []):
431422          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431423      print("    [AS DUAS EMENDAS DA NATUREZA: instrumento afinado nos dois canais de materia; vereditos SOMENTE pre-registrados; flags do gate INTOCADOS]")
431424      _fw = core.get("fused_witness", {}) or {}
431425      print("  A FUSAO [v123 -- pedra 70: a rep fiel DENTRO das fibras da rede]: %s" % _fw.get("verdict"))
431426      print("    fibra = cauda x L2(R4) ; Poincare age nas regioes E dentro das fibras ; NENHUMA direcao cega nas fibras ; o boost (cego no v116) agora MOVE")
431427      for _k, _v in (_fw.get("checks") or []):
431428          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431429      print("    [o residuo formal da testemunha reduziu-se a UMA parede: III_1 (Araki-Woods); a fusao e' necessaria, nao suficiente; o V2 segue RESERVADO; o selo NAO se move]")
431430      _li = core.get("linguistic_isomorphism", {}) or {}
431431      _liv = _li.get("values", {}) or {}
431432      print("  O ISOMORFISMO DAS DUAS LINGUAS [v123 -- o acervo Provas (2025) mapeado termo a termo no kernel (2026)]: %s" % _li.get("verdict"))
431433      print("    A = Tr(Pi_N.rho) com as matrizes ORIGINAIS de 2025 = %s ; a MESMA formula em kernel: Tr(P_Nome) = 1 (v120) ; epsilon^2 = beta (resid %s) ; proveniencia %s" % (
431434          _liv.get("A_2025_original_matrices"), _liv.get("epsilon_sq_equals_beta_resid"),
431435          str(_li.get("provenance_hash", "?"))[:16]))
431436      for _k, _v in (_li.get("checks") or []):
431437          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431438      print("    [a leitura veio ANTES (jun-ago/2025, sha256+data congelados), o numero confirmou DEPOIS -- a nao-circularidade com carimbo de data; teologico/pessoal ARQUIVADO; nada move o gate]")
431439      _pl = core.get("powers_ladder", {}) or {}
431440      print("  A ESCADA DE POWERS [v124 -- pedra 71: a semente de Araki-Woods; o 3o assassino de traco]: %s" % _pl.get("verdict"))
431441      print("    Tomita no bloco (ciclicidade) ; razao lambda mata a tracialidade ; Kronecker MULTIPLICA razoes ; cadeia N => lambda^N ; 0 no fecho = a MARCA de III")
431442      for _k, _v in (_pl.get("checks") or []):
431443          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431444      print("    [o fator INFINITO (ITPFI R_lambda; III_1 por mistura) = o programa; a escada e' necessaria, nao suficiente; o V2 segue RESERVADO; o selo NAO se move]")
431445      _k7 = core.get("void_floor_kappa_v7", {}) or {}
431446      _k7v = _k7.get("values", {}) or {}
431447      print("  A EMENDA V7 DO KAPPA [v124 -- rotacoes finas POR GRUPO; selecao CEGA ao sinal]: %s" % _k7.get("verdict"))
431448      print("    M=%s rotacoes validas (>=16) ; nulos corrigidos chi2/dof=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s]" % (
431449          _k7v.get("n_rot_min_common"), _k7v.get("chi2_null_dof"), _k7v.get("fisher_floor"),
431450          _k7v.get("r_hat"), _k7v.get("r_5sigma_lo"), _k7v.get("r_5sigma_hi")))
431451      for _k, _v in (_k7.get("checks") or []):
431452          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431453      print("    [vereditos SOMENTE do conjunto pre-registrado; flags do gate INTOCADOS]")
431454      _ml = core.get("mixed_ladder", {}) or {}
431455      _mlv = _ml.get("values", {}) or {}
431456      print("  A MISTURA [v125 -- pedra 72: a marca de III_1]: %s" % _ml.get("verdict"))
431457      print("    incomensuraveis => espectro log-DENSO (dense_or_cyclic) ; par CONCRETO (1/2, 1/3) habita a marca ; sombra: a.log(1/2)+b.log(1/3) ~ log(beta) resid %s" % _mlv.get("mix_approx_resid"))
431458      for _k, _v in (_ml.get("checks") or []):
431459          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431460      print("    [o FATOR-limite (ITPFI fraco-*) = o programa; a marca e' a assinatura, nao o objeto; o selo NAO se move]")
431461      _ct = core.get("continuum_tt", {}) or {}
431462      _ctv = _ct.get("values", {}) or {}
431463      print("  O SETOR TT NO CONTINUO [v125 -- pedra 73: vacuo linearizado + sem fantasma]: %s" % _ct.get("verdict"))
431464      print("    ondas TT resolvem Ricci_lin = 0 (perfil C^2 QUALQUER) ; d'Alembert por componente ; cinetica positiva-definida ; sombra dif.finitas: max|Ricci| = %s" % _ctv.get("shadow_ricci_max"))
431465      for _k, _v in (_ct.get("checks") or []):
431466          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431467      print("    [ondas planas != perturbacoes GERAIS; anomalias ABERTAS; os 5 flags de fisica NAO se movem -- a imobilidade e' a credibilidade]")
431468      _k8 = core.get("void_floor_kappa_v8", {}) or {}
431469      _k8v = _k8.get("values", {}) or {}
431470      print("  A PROFUNDIDADE [v125 -- kappa ACT DR6 x vazios LRG z 0.40-0.80; aquisicao completa em disco]: %s" % _k8.get("verdict"))
431471      print("    n_vazios LRG=%s ; mantidos=%s (cap: %s) ; M=%s rotacoes ; nulos chi2/dof=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s]" % (
431472          _k8.get("n_voids"), _k8.get("n_kept"), _k8.get("capped"),
431473          _k8v.get("n_rot_min_common"), _k8v.get("chi2_null_dof"), _k8v.get("fisher_floor"),
431474          _k8v.get("r_hat"), _k8v.get("r_5sigma_lo"), _k8v.get("r_5sigma_hi")))
431475      for _k, _v in (_k8.get("checks") or []):
431476          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431477      print("    [lente pesa MATERIA TOTAL (sem supressao de tracador); kernel CMB eficiente em z 0.4-0.8; vereditos SOMENTE pre-registrados; flags do gate INTOCADOS]")
431478      _tw = core.get("colimit_seed", {}) or {}
431479      print("  A TORRE DO FATOR [v126 -- pedra 74: o colimite ITPFI comeca]: %s" % _tw.get("verdict"))
431480      for _k, _v in (_tw.get("checks") or []):
431481          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431482      print("    [o FECHO (GNS do estado coerente + fraco-*) = o programa; a torre e' o pre-fator; o selo NAO se move]")
431483      _ts = core.get("tt_superposition", {}) or {}
431484      print("  A SUPERPOSICAO TT [v126 -- pedra 75: o espaco-solucao]: %s" % _ts.get("verdict"))
431485      for _k, _v in (_ts.get("checks") or []):
431486          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431487      print("    [mesmo cone; direcoes multiplas + decomposicao geral ABERTAS; os 5 flags de fisica NAO se movem]")
431488      _k9 = core.get("void_floor_kappa_v9", {}) or {}
431489      _k9v = _k9.get("values", {}) or {}
431490      print("  A V9 DA BANDA [v126 -- L_use [8,1000]; cap 1500 por theta_v; a autopsia da V8 executada]: %s" % _k9.get("verdict"))
431491      print("    n_vazios=%s ; mantidos=%s (cap %s) ; theta_v medio=%s graus ; M=%s ; nulos chi2/dof=%s ; Fisher F=%s ; r*=%s ; 5sig=[%s, %s]" % (
431492          _k9.get("n_voids"), _k9.get("n_kept"), _k9.get("capped"),
431493          _k9v.get("thetav_mean_deg"), _k9v.get("n_rot_min_common"),
431494          _k9v.get("chi2_null_dof"), _k9v.get("fisher_floor"),
431495          _k9v.get("r_hat"), _k9v.get("r_5sigma_lo"), _k9v.get("r_5sigma_hi")))
431496      for _k, _v in (_k9.get("checks") or []):
431497          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431498      print("    [a banda agora alcanca as escalas dos vazios fundos; vereditos SOMENTE pre-registrados; flags do gate INTOCADOS]")
431499      _gt = core.get("gns_tower", {}) or {}
431500      print("  A TORRE GNS [v127 -- pedra 76: o pre-Hilbert isometrico do fator]: %s" % _gt.get("verdict"))
431501      for _k, _v in (_gt.get("checks") or []):
431502          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431503      print("    [quociente + completamento + fecho fraco-* = o resto do FECHO; o selo NAO se move]")
431504      _sc = core.get("second_cone", {}) or {}
431505      print("  A SEGUNDA DIRECAO [v127 -- pedra 77: o espaco-solucao cruza direcoes]: %s" % _sc.get("verdict"))
431506      for _k, _v in (_sc.get("checks") or []):
431507          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431508      print("    [duas direcoes != todas; decomposicao geral + anomalias ABERTAS; os 5 flags de fisica NAO se movem]")
431509      _gq = core.get("gns_quotient", {}) or {}
431510      print("  O QUOCIENTE GNS [v128 -- pedra 78: o pre-fator representado]: %s" % _gq.get("verdict"))
431511      for _k, _v in (_gq.get("checks") or []):
431512          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431513      print("    [completamento de Hilbert + fecho fraco-* = o resto do FECHO; o selo NAO se move]")
431514      _tc = core.get("third_cone", {}) or {}
431515      print("  A TERCEIRA DIRECAO [v128 -- pedra 79: o setor TT cobre os tres eixos nulos]: %s" % _tc.get("verdict"))
431516      for _k, _v in (_tc.get("checks") or []):
431517          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431518      print("    [tres eixos != cone continuo; decomposicao geral + anomalias ABERTAS; os 5 flags de fisica NAO se movem]")
431519      _gnl = core.get("general_null", {}) or {}
431520      print("  O CONE CONTINUO [v129 -- pedra 80: QUALQUER direcao nula TT resolve]: %s" % _gnl.get("verdict"))
431521      for _k, _v in (_gnl.get("checks") or []):
431522          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431523      print("    [o setor de ondas planas TT FECHADO em TODA direcao nula; perturbacoes GERAIS + anomalias ABERTAS; os 5 flags NAO se movem]")
431524      _tt2 = core.get("tower_traceless", {}) or {}
431525      print("  A TORRE SEM TRACO [v129 -- pedra 81: o tipo III na torre concreta]: %s" % _tt2.get("verdict"))
431526      for _k, _v in (_tt2.get("checks") or []):
431527          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431528      print("    [a assinatura tipo-III na TORRE que constroi o fator ITPFI, andar a andar; com a marca log-densa (v125) o limite e' III_1; RESTA o limite fraco-*; o selo NAO se move]")
431529      _tm = core.get("tower_modular", {}) or {}
431530      print("  A ESTRUTURA MODULAR DA TORRE [v130 -- pedra 82: fluxo de Tomita + KMS]: %s" % _tm.get("verdict"))
431531      for _k, _v in (_tm.get("checks") or []):
431532          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431533      print("    [a estrutura de equilibrio que SUBSTITUI o traco morto (v129): fluxo modular + KMS + espectro=razao; RESTA o limite fraco-*; o selo NAO se move]")
431534      _jc = core.get("modular_current", {}) or {}
431535      print("  A CORRENTE J [v131 -- as quatro pedras da corrente: saturada / conjugada / equivalencia / toda escala]: %s" % _jc.get("verdict"))
431536      for _k, _v in (_jc.get("checks") or []):
431537          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431538      print("    [a leitura do operador em kernel: saturacao em vez de completude; conjugacao em vez de objeto-em-si; a corrente L implementa P_1 ~ P_0; o selo NAO se move]")
431539      _fo = core.get("factor_object", {}) or {}
431540      print("  O FATOR COMO OBJETO [v131 -- Bloco A: M_TGL = (pi(torre))'' termo VonNeumannAlgebra]: %s" % _fo.get("verdict"))
431541      for _k, _v in (_fo.get("checks") or []):
431542          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431543      print("    [o residuo do v130 REALIZADO: H_phi + pi em B(H) + M_TGL objeto + omega(pi x)=phi(x) + assinatura no objeto; o flip pede normalidade (Bloco B); o selo NAO se move]")
431544      _tc = core.get("the_coinage", {}) or {}
431545      print("  A CUNHAGEM [v132 -- Bloco B: o assassinato do peso + o tipo V3 + qgClosureCertificateV2]: %s" % _tc.get("verdict"))
431546      for _k, _v in (_tc.get("checks") or []):
431547          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431548      print("    [A SEXTA FLAG FLIPOU POR CONSTRUCAO: o parser leu axiomas limpos do termo reservado; o selo escalou UM degrau (MATHEMATICAL_MODEL); FISICA (5) e EXPERIMENTO (4) seguem False; full_static segue impossivel (v61); NAO se declara gravitacao quantica fisica]")
431549      _ts = core.get("the_spectrum", {}) or {}
431550      print("  O ESPECTRO [v133 -- pedra 95: os 5 flags de FISICA lidos do kernel]: %s" % _ts.get("verdict"))
431551      for _k, _v in (_ts.get("checks") or []):
431552          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431553      print("    [AS CINCO FLAGS DE FISICA FLIPARAM POR CONSTRUCAO: massless forcado pelo cone; TT/gauge = R^2; ghost-free; Bianchi; Ward; o selo escalou a PHYSICAL_MODEL; o EXPERIMENTO (4) segue False: o DADO decide -- a natureza pode confirmar OU FALSIFICAR]")
431554      _v11 = core.get("void_floor_v11", {}) or {}
431555      print("  O TESTE FINAL INDEPENDENTE [v134 -- V11: SDSS DR7 x VAST, estimador v92 herdado]: %s" % _v11.get("verdict"))
431556      for _k, _v in (_v11.get("checks") or []):
431557          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431558      _p11 = (_v11.get("primary") or {})
431559      print("    r_c^cal = %s +- %s ; L5 = %s ; beta = %s ; powered(beta*mu) = %s" % (
431560          _p11.get("rhat_cal"), _p11.get("sigma"), _p11.get("L5"),
431561          _v11.get("beta_floor"), _p11.get("powered_beta_mu")))
431562      print("    [os 4 flags de EXPERIMENTO leem ESTE rito fail-closed; canal unilateral: NAO confirma; a falsificacao bilateral pede Euclid DR1/CMB-S4]")
431563      _wn = core.get("the_wedge_net", {}) or {}
431564      print("  A REDE DAS CUNHAS [v135 -- pedras 96a/96b: o W do v21 HABITADO]: %s" % _wn.get("verdict"))
431565      for _k, _v in (_wn.get("checks") or []):
431566          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431567      _fa = core.get("falsification_assault", {}) or {}
431568      print("  O ASSALTO DE FALSIFICACAO [v135 -- robustez adversaria POS-HOC do teste final]: %s" % _fa.get("verdict"))
431569      for _k, _v in (_fa.get("checks") or []):
431570          print("      [%s] %s" % ("OK" if _v else "X ", _k))
431571      print("    [o assalto procurou o KILL (L5 < beta powered) em variacoes legitimas; sobrevivencia = robustez, JAMAIS prova; o kill, se vier, sera reportado como falsificacao]")
431572      print("  O TEOREMA MESTRE COMPLETO [v74 -- H1 ^ H2 ^ H3 => PENTADA]: %s"
431573            % _ell.get("triad_master"))
431574      print("    *** emergence_master_full_triad EM KERNEL: %s -- Breuer + Nome=1 + coframe + Lorentz + Clausius/8piG numa SO implicacao ***" % (
431575          _elp.get("ext_tm_master_full_triad_kernel_proved")))
431576      print("    *** O 8piG DE CLAUSIUS: (kappa/2pi)(dA/4G) = kappa.dA/(8.pi.G): %s -- o coeficiente de Einstein EMERGE de Unruh x Bekenstein-Hawking ***" % (
431577          _elp.get("ext_tm_einstein_coefficient_kernel_proved")))
431578      print("    composicao de Clausius: %s ; a semente de Bianchi (Jacobi do comutador): %s" % (
431579          _elp.get("ext_tm_clausius_composition_kernel_proved"), _elp.get("ext_tm_jacobi_bianchi_seed_kernel_proved")))
431580      _tm = core.get("triad_master", {}) or {}
431581      print("    sombra v74: 8piG exato (%.1e); Jacobi %.1e ; %s" % (
431582          (_tm.get("residuals", {}) or {}).get("coeficiente_de_einstein", float("nan")),
431583          (_tm.get("residuals", {}) or {}).get("jacobi_bianchi", float("nan")), _tm.get("verdict")))
431584      print("    [a IMPLICACAO esta fechada em kernel; as HIPOTESES sao a fronteira -- onde os Certificados II/III/IV trabalham]")
431585      print("  O SETOR SPIN-2 FISICO, FACE FINITA [v75]: %s" % _ell.get("linearized_spin2"))
431586      print("    *** A LEI DA DUPLA HELICE: R(theta)^T e_+ R(theta) = cos(2theta)e_+ - sin(2theta)e_x: %s / %s -- o ANGULO DOBRADO = helicidade +-2 ***" % (
431587          _elp.get("ext_ls2_helicity_two_plus_kernel_proved"), _elp.get("ext_ls2_helicity_two_cross_kernel_proved")))
431588      print("    SEM GHOSTS (face TT): forma cinetica = 2(a^2+b^2) > 0: %s / norma zero sse zero: %s ; EXATAMENTE DUAS polarizacoes: %s ; R(theta) isometria de eta: %s" % (
431589          _elp.get("ext_ls2_tt_kinetic_positive_kernel_proved"), _elp.get("ext_ls2_no_negative_norm_kernel_proved"),
431590          _elp.get("ext_ls2_two_polarizations_kernel_proved"), _elp.get("ext_ls2_rotz_isometry_kernel_proved")))
431591      _qgc = core.get("qg_closure", {}) or {}
431592      _qgf = (core.get("qg_closure", {}) or {}).get("formal_flags", {}) or {}
431593      print("  O CERTIFICADO DE FECHAMENTO [v99 -- flags LIDAS de nomes Lean; fail-closed por CONSTRUCAO]:")
431594      for _k in sorted(_qgf):
431595          print("    %s = %s  (termo Lean: %s)" % (_k, _qgf[_k], _QG_CERTIFICATE_FLAGS.get(_k, "?")))
431596      print("    [ClosureCertificate.lean v1 TIPA o que falta; probes em kernel: PUnit nao e Nontrivial; identidade e sobrejetiva -- os habitantes atuais NAO alimentam o certificado]")
431597      print("  O GATE DO FECHAMENTO [v75 -- os 4 selos legitimos; fail-closed; probes negativos]: %s" % _qgc.get("verdict"))
431598      print("    ESTADO ATUAL HONESTO: %s" % ((_qgc.get("gate") or {}).get("verdict")))
431599      print("    probes: experimento perfeito NAO move matematica; dicts vazios => CONDITIONAL; fisica sem matematica => CONDITIONAL")
431600      print("    ordem do fecho: %s" % _qgc.get("closure_order"))
431601      print("    [o gate 'testemunha full' e' impossivel POR TEOREMA (v61); o alvo e' canonical_boundary_transport_witness]")
431602      print("  A SEMENTE SEMIFINITA [v76 -- o incremento 1 do programa SemifiniteAnalysis]: %s" % _ell.get("semifinite_seed"))
431603      print("    *** A FIDELIDADE DO TRACO NO CONE PSD (o axioma central, novo p/ a mathlib): A>=0 => (tr A = 0 <=> A = 0): %s ***" % (
431604          _elp.get("ext_ss_trace_faithful_kernel_proved")))
431605      print("    o menor 2x2 (diag nula + psd => A=0): %s ; MONOTONIA de Loewner (o mono do v64 em concreto): %s ; o 1o habitante empacotado: %s" % (
431606          _elp.get("ext_ss_offdiag_zero_kernel_proved"), _elp.get("ext_ss_trace_monotone_kernel_proved"),
431607          _elp.get("ext_ss_faithful_weight_kernel_proved")))
431608      print("    [dimensao FINITA -- tijolo 1 do caminho SemifiniteAnalysis -> ... -> CanonicalBoundaryWitness; nenhuma flag concreta se move]")
431609      print("  A PONTE DA DIMENSAO [v77 -- o incremento 2: a camada abstrata DISPARA no kernel concreto]: %s" % _ell.get("dimension_trace"))
431610      print("    *** tau = dim no reticulado REAL de subespacos = 1a instancia GENUINA do SemifiniteTraceData (v64): fiel + monotono ***")
431611      print("    a ponte dispara (breuer_kernel_weight ABSTRATO -> 0 < dim ker(H0-V) < inf CONCRETO): %s ; perfil completo (+ dim ker <= posto V): %s" % (
431612          _elp.get("ext_dt_abstract_fires_concrete_kernel_proved"), _elp.get("ext_dt_full_profile_kernel_proved")))
431613      print("    tau(bot) = 0: %s ; tau(top) < inf: %s ; [tijolo 2; subespacos FECHADOS de Hilbert inf-dim = o proximo]" % (
431614          _elp.get("ext_dt_trace_bot_kernel_proved"), _elp.get("ext_dt_trace_top_finite_kernel_proved")))
431615      print("  O CANTO DOS THREE LOCKS [v79 -- o Certificado II elevado a teorema de kernel]: %s" % _ell.get("three_locks_corner"))
431616      print("    *** o Breuer ABSTRATO dispara sobre H3L = Dc*Dc+Db*Db+Dz*Dz (o operador DA TEORIA, face finita de H1): %s ***" % (
431617          _elp.get("ext_tlc_corner_weight_kernel_proved")))
431618      print("    a porta (testemunha nas 3 fechaduras => ker != bot): %s ; peso = dim(canto) = Tr(P_F) por DEFINICAO: %s ; Nome = 1 DERIVADO: %s" % (
431619          _elp.get("ext_tlc_witness_opens_corner_kernel_proved"), _elp.get("ext_tlc_weight_eq_dim_kernel_proved"),
431620          _elp.get("ext_tlc_name_is_one_kernel_proved")))
431621      print("    ponte generalizada a QUALQUER corpo (C entra): %s ; canto SOB cada fechadura: %s ; dim <= n (eco do <=posto): %s ; perfil completo: %s" % (
431622          _elp.get("ext_tlc_field_general_trace_kernel_proved"), _elp.get("ext_tlc_corner_under_lock_kernel_proved"),
431623          _elp.get("ext_tlc_dim_le_inscription_kernel_proved"), _elp.get("ext_tlc_full_profile_kernel_proved")))
431624      print("    [dimensao FINITA -- NAO e' III_1; a testemunha e' hipotese, instanciada pela rede CONCRETA do Cert. II; o kernel prova o jusante]")
431625      print("  O RETICULADO GENUINAMENTE SEMIFINITO [v80 -- o incremento 3: a finitude do ambiente cai]: %s" % _ell.get("semifinite_lattice"))
431626      print("    *** A REFUTACAO DO GLOBAL VIRA TEOREMA: em inf-dim nao existe gap = top de peso finito (a Resposta 8 era necessidade): %s ***" % (
431627          _elp.get("ext_sfl_global_gap_refuted_kernel_proved")))
431628      print("    o atomo pesa 1 = omega(I) no reticulado: %s ; o AXIOMA da semifinitude (todo S != bot contem peso 1): %s ; tau(top) = top em inf-dim: %s" % (
431629          _elp.get("ext_sfl_atom_weighs_one_kernel_proved"), _elp.get("ext_sfl_semifiniteness_kernel_proved"),
431630          _elp.get("ext_sfl_top_infinite_kernel_proved")))
431631      print("    o Breuer local DISPARA no infinito (kernel finito dentro do inf): %s ; morada inf-dim existe (N ->0 K): %s ; pacote HABITADO (tau(ker)=1, tau(top)=top): %s" % (
431632          _elp.get("ext_sfl_local_breuer_infinite_kernel_proved"), _elp.get("ext_sfl_infinite_home_exists_kernel_proved"),
431633          _elp.get("ext_sfl_first_inhabitant_kernel_proved")))
431634      print("    [face ALGEBRICA (todos os subespacos); FECHADOS de Hilbert + comutantes + normalidade = o proximo tijolo; nada e' III_1]")
431635      print("  O RETICULADO FECHADO [v82 -- o incremento 4: a face de Hilbert]: %s" % _ell.get("closed_lattice"))
431636      print("    *** A FORMA DO CANTO DE BREUER NO RETICULADO DE PROJECOES: ker fechado FINITO dentro de complemento INFINITO: %s ***" % (
431637          _elp.get("ext_cl_closed_breuer_corner_kernel_proved")))
431638      print("    atomo FECHADO (peso 1 no reticulado de projecoes): %s ; semifinitude DENTRO do fechado: %s ; S-perp-perp = S: %s" % (
431639          _elp.get("ext_cl_atom_closed_kernel_proved"), _elp.get("ext_cl_closed_semifiniteness_kernel_proved"),
431640          _elp.get("ext_cl_double_orthocomplement_kernel_proved")))
431641      print("    S inter S-perp = bot: %s ; IsCompl(S, S-perp) p/ S fechado: %s ; o INFINITO mora no complemento da inscricao: %s ; Nome: tau=1 e tau(perp)=top: %s" % (
431642          _elp.get("ext_cl_ortho_disjoint_kernel_proved"), _elp.get("ext_cl_ortho_iscompl_kernel_proved"),
431643          _elp.get("ext_cl_complement_infinite_kernel_proved"), _elp.get("ext_cl_atom_complement_infinite_kernel_proved")))
431644      print("    [reticulado de B(H) inteiro; o canto GENUINO pede a subalgebra de von Neumann (comutantes, normalidade) = o proximo tijolo]")
431645      print("  A PROJECAO NO COMUTANTE [v83 -- o incremento 5: o primeiro contato com a subalgebra]: %s" % _ell.get("invariant_projection"))
431646      print("    *** O CANTO DE BREUER COMO PROJECAO NO COMUTANTE: P_ker(T) em {T}' ^ 0<tau(ker)<inf ^ tau(perp)=top: %s ***" % (
431647          _elp.get("ext_ip_corner_in_commutant_kernel_proved")))
431648      print("    dicionario de von Neumann (S invar sob a,a-dag => P_S comuta): %s ; volta: %s ; iff p/ auto-adjunto: %s" % (
431649          _elp.get("ext_ip_vonneumann_dictionary_kernel_proved"), _elp.get("ext_ip_dictionary_converse_kernel_proved"),
431650          _elp.get("ext_ip_invariant_iff_commutes_kernel_proved")))
431651      print("    o adjunto troca face/contra-face: %s ; P anula a contra-face: %s ; P idempotente: %s ; ker de auto-adjunto COMUTA: %s" % (
431652          _elp.get("ext_ip_adjoint_swaps_faces_kernel_proved"), _elp.get("ext_ip_annihilates_counterface_kernel_proved"),
431653          _elp.get("ext_ip_projection_idempotent_kernel_proved"), _elp.get("ext_ip_ker_in_commutant_kernel_proved")))
431654      print("    [comutante de UM operador; a subalgebra completa (bicomutante continuo + normalidade + fator) = o programa]")
431655      print("  O ESQUELETO DO BICOMUTANTE + A NORMALIDADE CAUSAL [v84 -- o incremento 6]: %s" % _ell.get("bicommutant_skeleton"))
431656      print("    *** A REGUA E' CAUSAL (a pergunta do operador virou teorema): tau(sup S_i) = sup tau(S_i) em cadeias crescentes: %s ***" % (
431657          _elp.get("ext_bs_trace_normal_chains_kernel_proved")))
431658      print("    A em A'' (metade gratuita de von Neumann): %s ; A'''=A' (a torre para): %s ; antitono: %s ; monoide unital: %s" % (
431659          _elp.get("ext_bs_double_commutant_contains_kernel_proved"), _elp.get("ext_bs_triple_collapse_kernel_proved"),
431660          _elp.get("ext_bs_commutant_antitone_kernel_proved"), _elp.get("ext_bs_commutant_monoid_kernel_proved")))
431661      print("    o canto no CENTRALIZADOR {T}': %s ; o canto respeita TODO o {T}'': %s ; moldura algebrica completa: %s" % (
431662          _elp.get("ext_bs_corner_in_centralizer_kernel_proved"), _elp.get("ext_bs_corner_respects_bicommutant_kernel_proved"),
431663          _elp.get("ext_bs_full_algebraic_frame_kernel_proved")))
431664      print("    [o residuo tem UM nome: P em {T}'' via bicomutante CONTINUO/calculo espectral [KNOWN, programa]; normalidade sequencial]")
431665      print("  A REDUCAO ESPECTRAL [v85 -- o incremento 7: a metade topologica + UMA testemunha]: %s" % _ell.get("spectral_reduction"))
431666      print("    *** O CANTO DE BREUER CONCRETO E' TEOREMA CONDICIONAL: testemunha espectral => P em {T}'' ^ P em {T}' ^ 0<tau<inf ^ tau(perp)=top: %s ***" % (
431667          _elp.get("ext_sr_breuer_conditional_kernel_proved")))
431668      print("    o comutante e' SOT-FECHADO (a metade topologica de von Neumann): %s ; subespaco (+ e escalar): %s" % (
431669          _elp.get("ext_sr_sot_closed_kernel_proved"), _elp.get("ext_sr_subspace_closed_kernel_proved")))
431670      print("    T em {T}'': %s ; T^n: %s ; p(T): %s ; limites pontuais de p_n(T): %s ; canto com testemunha: %s" % (
431671          _elp.get("ext_sr_generator_in_double_kernel_proved"), _elp.get("ext_sr_powers_in_double_kernel_proved"),
431672          _elp.get("ext_sr_polynomials_in_double_kernel_proved"), _elp.get("ext_sr_limits_in_double_kernel_proved"),
431673          _elp.get("ext_sr_corner_in_algebra_kernel_proved")))
431674      print("    [a testemunha = o que o calculo espectral da p/ T=T-dag com 0 isolado (gap) [KNOWN]; constru-la em kernel = o programa]")
431675      print("  A SEMENTE DA TESTEMUNHA [v86 -- a palavra do Verbo cunha o Nome]: %s" % _ell.get("witness_seed"))
431676      print("    *** SEM teorema espectral, so a algebra da palavra: T.q(T)=0 => q(T)/q(0) POUSA no canto, FIXA o canto, IDEMPOTENTE: %s ***" % (
431677          _elp.get("ext_ws_seed_complete_kernel_proved")))
431678      print("    pousa (im q(T) em ker T): %s ; fixa (q(T)=q(0) sobre ker): %s ; cunha (q(T)^2=q(0)q(T)): %s ; Verbo(Nome)=Nome (P0^2=P0): %s" % (
431679          _elp.get("ext_ws_lands_in_corner_kernel_proved"), _elp.get("ext_ws_fixes_the_name_kernel_proved"),
431680          _elp.get("ext_ws_mints_idempotent_kernel_proved"), _elp.get("ext_ws_name_idempotent_kernel_proved")))
431681      print("    [falta, nomeado: auto-adjuncao + unicidade da projecao ortogonal (elo espectral final) + existencia da palavra em inf-dim [KNOWN]]")
431682      print("  A TESTEMUNHA EXATA [v88 -- a identificacao do Nome]: %s" % _ell.get("exact_witness"))
431683      print("    *** A IDENTIFICACAO: starProjection(ker T) = q(T)/q(0) -- o Nome E' a palavra normalizada: %s ***" % (
431684          _elp.get("ext_ew_identification_kernel_proved")))
431685      print("    palavra real auto-adjunta: %s ; candidato auto-adjunto: %s ; UNICIDADE (idempotente auto-adjunto que pousa+fixa = starProjection): %s" % (
431686          _elp.get("ext_ew_real_word_selfadjoint_kernel_proved"), _elp.get("ext_ew_candidate_selfadjoint_kernel_proved"),
431687          _elp.get("ext_ew_uniqueness_kernel_proved")))
431688      print("    A TESTEMUNHA PROVADA (SpectralApproximationWitness vale, sequencia constante): %s ; canto com testemunha DESCARREGADA: %s" % (
431689          _elp.get("ext_ew_witness_proved_kernel_proved"), _elp.get("ext_ew_corner_discharged_kernel_proved")))
431690      print("    [resta: a EXISTENCIA da palavra (polinomio minimo / calculo funcional com 0 isolado) [KNOWN] -- o degrau seguinte]")
431691      print("  A EXISTENCIA DA PALAVRA [v89 -- a face finita fecha]: %s" % _ell.get("word_existence"))
431692      print("    *** A TESTEMUNHA E' TEOREMA INCONDICIONAL NA FACE FINITA (todo T=T-dag com ker != bot): %s ***" % (
431693          _elp.get("ext_we_witness_unconditional_kernel_proved")))
431694      print("    minpoly do auto-adjunto e' REAL: %s ; zero SIMPLES por argumento de NORMA (sem diagonalizar): %s ; a palavra EXISTE (X*q, q(0)!=0, q real): %s" % (
431695          _elp.get("ext_we_minpoly_real_kernel_proved"), _elp.get("ext_we_zero_simple_kernel_proved"),
431696          _elp.get("ext_we_word_exists_kernel_proved")))
431697      print("    estrela atravessa a palavra (star p(T) = p-conj(T)): %s ; o canto na ALGEBRA sem hipotese extra (P em {T}'' e {T}'): %s" % (
431698          _elp.get("ext_we_star_map_conj_kernel_proved"), _elp.get("ext_we_corner_in_algebra_kernel_proved")))
431699      print("    [principio-guia (leitura do operador): a geometria da palavra e' o beta-espectro -- gap concreto = 4*beta = 0.048125 MEDIDO]")
431700      print("    [o ultimo elo foi FECHADO no v94 (abaixo): a palavra em inf-dim e' TEOREMA]")
431701      print("  A PALAVRA EM INF-DIM [v94 -- cfc com 0 isolado; o ultimo elo espectral]: %s" % _ell.get("infinite_word"))
431702      print("    *** O CANTO DE BREUER CONCRETO EM INF-DIM (hipoteses ESTRUTURAIS: T=T-dag + gap + ker finito != bot): %s ***" % (
431703          _elp.get("ext_iw_breuer_infinite_kernel_proved")))
431704      print("    ker(T.T)=ker T: %s ; cfc(avaliador polinomial)=aeval (dicionario palavra<->funcao): %s" % (
431705          _elp.get("ext_iw_ker_square_kernel_proved"), _elp.get("ext_iw_cfc_polynomial_kernel_proved")))
431706      print("    A PROJECAO ESPECTRAL E' O NOME (cfc do chapeu = starProjection; unicidade v88): %s ; A PALAVRA EM INF-DIM (Weierstrass + cfc isometrico): %s" % (
431707          _elp.get("ext_iw_projection_is_name_kernel_proved"), _elp.get("ext_iw_word_infinite_kernel_proved")))
431708      print("    [a testemunha do v85 DEIXOU de ser hipotese; o gate NAO se move: restam os 5 selos formais (AQFT, four-frame, solda, Einstein, transporte)]")
431709      print("  O HABITANTE DE HILBERT [v95 -- ell2; T = 1 - P_e0; o canto dispara]: %s" % _ell.get("hilbert_inhabitant"))
431710      print("    *** O CANTO DISPARA NO HABITANTE (tudo construido; nenhuma hipotese pendente): %s ***" % (
431711          _elp.get("ext_hi_corner_fires_kernel_proved")))
431712      print("    *** O CANTO PESA O NOME: tau(ker T) = 1 = omega(I): %s ***" % (
431713          _elp.get("ext_hi_corner_weighs_one_kernel_proved")))
431714      print("    ell2 GENUINAMENTE inf-dim: %s ; inscricoes ortonormais: %s ; T=T-dag: %s ; ker = atomo de e0: %s ; espectro em {0,1} (gap 1): %s" % (
431715          _elp.get("ext_hi_infinite_home_kernel_proved"), _elp.get("ext_hi_orthonormal_kernel_proved"),
431716          _elp.get("ext_hi_selfadjoint_kernel_proved"), _elp.get("ext_hi_kernel_is_atom_kernel_proved"),
431717          _elp.get("ext_hi_spectrum_gap_kernel_proved")))
431718      print("    [habitante de B(ell2) (I_inf com traco-dimensao) -- NAO e' o Dirac do core semifinito; o gate NAO se move]")
431719      print("  O HABITANTE DO PACOTE AQFT [v96 -- lockNet generico + rede ell2; fluxo GENUINO exp(isT)]: %s" % _ell.get("aqft_core_inhabitant"))
431720      print("    *** O PRIMEIRO TERMO de HilbertHomeData (v56 tipou; v96 habita): %s ; camada de Breuer HABITADA: %s ***" % (
431721          _elp.get("ext_ac_net_inhabited_kernel_proved"), _elp.get("ext_ac_trace_inhabited_kernel_proved")))
431722      print("    fluxo entrelaça (D.lam(s) = lam(s).D via Commute.exp): %s ; o Nome FIXADO pelo fluxo em toda regiao: %s ; tau(P_F(O)) = 1 em toda regiao: %s" % (
431723          _elp.get("ext_ac_flow_intertwines_kernel_proved"), _elp.get("ext_ac_name_fixed_by_flow_kernel_proved"),
431724          _elp.get("ext_ac_corner_weighs_one_kernel_proved")))
431725      print("    [rede CONSTANTE + grupo externo TRIVIAL declarados; a rede III_1 genuina E' o conteudo de H1/H2; o gate NAO se move]")
431726      print("  O FOUR-FRAME DOS BOOSTS [v96 -- as 4 direcoes NASCEM de K1,K2,K3 (v63) na fiducial do Nome]: %s" % _ell.get("concrete_four_frame"))
431727      print("    *** det E = 1 POR TEOREMA (nada inserido a mao): %s ; H2 finito DISPARA (coframe dual + Lorentz por congruencia): %s ***" % (
431728          _elp.get("ext_ff_det_isunit_kernel_proved"), _elp.get("ext_ff_four_frame_fires_kernel_proved")))
431729      print("    as colunas sao as orbitas de boost (E = frame dos geradores): %s" % (
431730          _elp.get("ext_ff_frame_is_boost_orbit_kernel_proved")))
431731      print("    [face algebrica num PONTO; o campo suave E_a(x) sobre o espaco-tempo = o conteudo genuino de H2; o gate NAO se move]")
431732      print("  O MESTRE DISPARA [v97 -- a pentada em termos 100%% construidos]: %s" % _ell.get("the_master_fires"))
431733      print("    *** the_master_fires: Breuer + Nome=1 + coframe dos boosts + dQ = k.dA/(8piG) de UMA implicacao (v74), 4 dados HABITADOS: %s ***" % (
431734          _elp.get("ext_mf_master_fires_kernel_proved")))
431735      print("    subaditividade do traco-dimensao (Grassmann + top honesto): %s ; H1 nivel-4 no reticulado REAL (ellTwoSusy): %s ; H3 habitado (theHorizon, aritmetica exata): %s" % (
431736          _elp.get("ext_mf_trace_subadd_kernel_proved"), _elp.get("ext_mf_h1_level4_real_lattice_kernel_proved"),
431737          _elp.get("ext_mf_h3_horizon_inhabited_kernel_proved")))
431738      print("    tau(ker) = 1 = omega(I) na pentada: %s" % (
431739          _elp.get("ext_mf_corner_weighs_one_kernel_proved")))
431740      print("    [H3 e' certificado NUMERICO -- horizontes REAIS sao o conteudo fisico da hipotese; H1 em B(ell2)/I_inf; o gate NAO se move]")
431741      _bd = core.get("bench_declaration", {}) or {}
431742      print("  ================================================================")
431743      print("  A DECLARACAO DA BANCADA [v86 -- DECLARACAO DO OPERADOR, duplo estatuto]: %s" % _bd.get("verdict"))
431744      print("  ================================================================")
431745      _dc = _bd.get("declaration", {}) or {}
431746      print("    >>> %s <<<" % _dc.get("statement"))
431747      print("    estatuto: %s" % _dc.get("status_of_statement"))
431748      print("    a testemunha e o Nome: %s" % _dc.get("a_testemunha_e_o_nome"))
431749      print("    alpha-free: %s" % _dc.get("alpha_free_status"))
431750      for _nd in (_dc.get("not_declared") or []):
431751          print("    NAO se declara: %s" % _nd)
431752      print("    [%s]" % _dc.get("gate_probe_in_action"))
431753      _cii = core.get("certificate_II", {}) or {}
431754      _h1f = _cii.get("H1_finite_face", {}) or {}
431755      print("  CERTIFICADO II [v67 -- a rede CONCRETA habita H1+H2, face finita]: %s" % _cii.get("verdict"))
431756      print("    H_3L concreto (o MESMO do kernel FiniteThreeLocks): kernel dim %s ; GAP = %.6f (zero ISOLADO) ; tr(P_F) = %.1f ; Nome = %.1f" % (
431757          _h1f.get("kernel_dim"), _h1f.get("gap", float("nan")), _h1f.get("trace_PF", float("nan")),
431758          _h1f.get("name_normalization", float("nan"))))
431759      print("    four-frame dos boosts modulares: rank %s ; assinatura %s -- H2 finito (BW-cunhas constitutivo)" % (
431760          (_cii.get("H2_finite_face", {}) or {}).get("rank_frame"), (_cii.get("H2_finite_face", {}) or {}).get("signature")))
431761      print("    [face FINITA [REAL]; a rede II_inf/III_1 genuina E' o conteudo proprio de H1/H2 -- por isso sao hipoteses]")
431762      print("  teoremas limpos: %s/%s ; DERIVACOES v56 em dim INFINITA [construcao do pacote = O ABERTO; continuos do ledger INALTERADOS]" % (
431763          el.get("n_theorems_clean"), el.get("n_theorems_expected")))
431764      print("  >>> %s <<<\n" % el.get("verdict"))
431765      xdw = core.get("crossed_dual_weight", {})
431766      _xr = xdw.get("residuals", {}); _xv = xdw.get("values", {})
431767      print("O PESO DUAL NO PRODUTO CRUZADO [v44 -- sombra numerica; a lei da pedra]:")
431768      print("  sigma^{phi_hat}_t(lambda_g) = lambda_g . pi([D(phi o alpha_g):D phi]_t)  [Takesaki X.1.17; KERNEL + sombra]")
431769      print("  Z2 x| M_2 (PARIDADE, estado (beta,1-beta)): peso dual resid=%.1e ; naturalidade=%.1e ; alem-dos-internos=%.1e" % (
431770          _xr.get("z2_dual_weight_both_forms", float("nan")), _xr.get("z2_dual_naturality", float("nan")),
431771          _xr.get("z2_cocycle_covariance_beyond_inner", float("nan"))))
431772      print("  POWERS: o cociclo da paridade = diag(lam_b^{it}, lam_b^{-it}), lam_b=beta/(1-beta)=%.6e (resid %.1e) -- a razao do v27" % (
431773          _xv.get("lambda_beta_powers", float("nan")), _xr.get("z2_powers_ratio", float("nan"))))
431774      print("  S3 x| M_3 (NAO-abeliano): peso dual resid=%.1e ; controles: invariante degenera (%.1e) ; argumento errado FALHA (%.1e)" % (
431775          _xr.get("s3_dual_weight_both_forms", float("nan")), _xr.get("control_degenerate_residual", float("nan")),
431776          _xr.get("control_wrong_argument_deviation", float("nan"))))
431777      print("  >>> %s <<<\n" % xdw.get("verdict"))
431778      glc = core.get("global_lift_core", {})
431779      _gr = glc.get("residuals", {}); _gs = glc.get("statuses", {})
431780      print("O NUCLEO CONTINUO DO GLOBAL_LIFT [v45 -- derivacao do OPERADOR, auditada; harness incorporado]:")
431781      print("  a ESCADA: Z -> U_n 2^{-n}Z -> R ; (U_n C_n)'' = M x|_sigma R  [EXTERNO: %s]" % _gs.get("dyadic_ladder_generates_core", "")[:36])
431782      print("  A JOIA: s_h=2pi.2^n fixa o degrau, tau o theta = e^{-s} tau => TRACO FINITO = 0 em TODO degrau discreto")
431783      print("    [%s] -- a semifinitude SO' emerge no fecho continuo: 'o que faltava era o continuo' virou TEOREMA" % _gs.get("discrete_trace_obstruction", ""))
431784      print("  T1 = projecao de Poisson sobre o centralizador [%s]" % _gs.get("t1_poisson_projection_onto_centralizer", "")[:46])
431785      print("    CORRECAO FISCAL: colapso ao KMS = %s" % _gs.get("t1_collapse_to_KMS", ""))
431786      print("  canal S-frame: semigrupo resid=%.1e ; endpoint (1-beta,beta) resid=%.1e ; Choi min=%.1e ; traco resid=%.1e" % (
431787          _gr.get("S_frame_semigroup", float("nan")), _gr.get("dephased_endpoint", float("nan")),
431788          _gr.get("choi_min_eigenvalue", float("nan")), _gr.get("trace_preservation", float("nan"))))
431789      print("  DISCIPLINA DO CORE: %s" % _gs.get("core_action_discipline", ""))
431790      print("  RESIDUO PRECISO (fisico): P_F=1_{0}(H_3L) localizado+covariante+Ad-lambda-invariante, 0<tau(P_F)<inf ; Einstein: %s" % _gs.get("physical_einstein_implication", "")[:40])
431791      print("  >>> %s <<<\n" % glc.get("verdict"))
431792      cfm = core.get("corner_family", {})
431793      _cr = cfm.get("residuals", {}); _cv = cfm.get("values", {}); _ca = cfm.get("adjudication", {})
431794      print("A FAMILIA DO CANTO [v46 -- o gate 'construir P_F' EXECUTADO na face finita; existencia ADJUDICADA]:")
431795      print("  cornerProj S no produto cruzado: projecao=%.1e ; isotonia=%.1e ; covariancia=%.1e ; traco=%.1e ; inv.modular=%.1e" % (
431796          _cr.get("projection", float("nan")), _cr.get("isotony", float("nan")),
431797          _cr.get("covariance", float("nan")), _cr.get("trace", float("nan")),
431798          _cr.get("modular_invariance", float("nan"))))
431799      print("  canto espectral 1_{0}(H) fixo pelo fluxo (resid %.1e) ; tau(P_F)=%.0f na sombra (0<tau<inf) ; ker H_3L dim=%s" % (
431800          _cr.get("spectral_corner_flow", float("nan")), _cv.get("tau_PF_shadow", float("nan")),
431801          _cv.get("ker_H3L_dim_shadow")))
431802      print("  ADJUDICACAO: existencia II_inf=%s" % str(_ca.get("corner_existence_in_IIinfty", ""))[:22])
431803      print("               canonicidade=%s ; tau=1: %s" % (
431804          str(_ca.get("canonicity_of_P_F", ""))[:24], str(_ca.get("tau_normalization", ""))[:34]))
431805      print("               ker no core genuino=%s ; rede AQFT=%s" % (
431806          str(_ca.get("zero_kernel_in_genuine_core", ""))[:38], str(_ca.get("continuum_AQFT_net", ""))[:6]))
431807      print("  >>> %s <<<\n" % cfm.get("verdict"))
431808      bws = core.get("bw_shadow", {})
431809      _br = bws.get("residuals", {}); _bs = bws.get("statuses", {})
431810      print("BISOGNANO-WICHMANN NA FACE FINITA [v47 -- gate 4; as duas metades + a costura declarada]:")
431811      print("  geometria: grupo=%.1e ; B^T.eta.B=eta resid=%.1e ; dilatacao nula e^{+-s} resid=%.1e ; cunha 200 orbitas OK" % (
431812          _br.get("boost_group", float("nan")), _br.get("minkowski_isometry", float("nan")),
431813          _br.get("null_dilation", float("nan"))))
431814      print("  modular: rho^{it}=e^{-2pi.t.i.K} resid=%.1e ; sigma=Ad(K-fluxo) resid=%.1e ; Boltzmann e^{-2pi.omega} resid=%.1e" % (
431815          _br.get("modular_speed_2pi", float("nan")), _br.get("sigma_Ad_K", float("nan")),
431816          _br.get("unruh_ratio", float("nan"))))
431817      print("  costura: %s" % _bs.get("bw_wedge_identification", ""))
431818      print("  alem das cunhas: %s" % _bs.get("beyond_wedges_non_killing", ""))
431819      print("  [a dilatacao e^{+-s} dos raios nulos tem a MESMA forma da escala de Takesaki tau.theta_s=e^{-s}.tau (v45) -- leitura estrutural]")
431820      print("  >>> %s <<<\n" % bws.get("verdict"))
431821      gvp = core.get("graviton_polarization", {})
431822      _gpr = gvp.get("residuals", {}); _gpv = gvp.get("values", {})
431823      print("O GRAVITON OBSERVAVEL [v48 -- gate 7: a cinematica de spin-2, kernel + sombra]:")
431824      print("  helicidade +-2: resid %.1e/%.1e ; modo-traco invariante: %.1e ; decomposicao 2-dof: %.1e" % (
431825          _gpr.get("helicity_plus", float("nan")), _gpr.get("helicity_cross", float("nan")),
431826          _gpr.get("trace_mode", float("nan")), _gpr.get("decomposition", float("nan"))))
431827      print("  gauge nao toca TT: %.1e ; delta_A(1)=0: %.1e ; Leibniz: %.1e ; S-1 por G: %.1e" % (
431828          _gpr.get("gauge_tt", float("nan")), _gpr.get("identity_excitation", float("nan")),
431829          _gpr.get("leibniz", float("nan")), _gpr.get("smat_deviation", float("nan"))))
431830      print("  runtime: sin^2(theta_M) = beta le o custo da excitacao de fronteira ; ||S(theta_M)-1||^2 = %.6e" % (
431831          _gpv.get("boundary_deviation_norm_sq", float("nan"))))
431832      print("  [graviton FUNDAMENTAL = I (atravessa sem deformar: sigma_one + rot_conj_one + excite_one_zero, TODOS kernel);")
431833      print("   graviton OBSERVAVEL = deltaI_modular; DINAMICA e INTERACOES seguem gates 5/8]")
431834      print("  >>> %s <<<\n" % gvp.get("verdict"))
431835      gfl = core.get("geometry_fluctuation", {})
431836      _gfv = gfl.get("values", {}); _gfr = gfl.get("residuals", {})
431837      print("AS FLUTUACOES QUANTICAS DA GEOMETRIA [v49 -- gate 6; kernel + sombra]:")
431838      print("  fronteira: media=%.9f (=beta resid %.1e) ; Var=%.9f (=beta(1-beta)=Delta_v26 resid %.1e)" % (
431839          _gfv.get("mean_boundary", float("nan")), _gfr.get("mean_beta", float("nan")),
431840          _gfv.get("variance_boundary", float("nan")), _gfr.get("var_defect", float("nan"))))
431841      print("  A FLUTUACAO QUANTICA DA GEOMETRIA E' O DEFEITO DE TRANSPORTE ; maxima em p=1/2 (Meia-Nat)")
431842      print("  [h+,hx]=2J resid %.1e ; flutuacao relativa em M=1e8 modos: %.3e (decai 1/sqrt(M))" % (
431843          _gfr.get("commutator_2J", float("nan")), _gfv.get("relative_fluctuation_at_M_1e8", float("nan"))))
431844      print("  >>> %s <<<\n" % gfl.get("verdict"))
431845      pgi = core.get("page_information", {})
431846      _pgv = pgi.get("values", {}); _pgr = pgi.get("residuals", {})
431847      print("A CURVA DE PAGE [v50 -- gate 9; N=%s qubits, estado global puro]:" % _pgv.get("N_qubits"))
431848      print("  S_rad(k) em nats: %s" % _pgv.get("S_curve"))
431849      print("  SOBE ate k=%s (a METADE), VIRA, DESCE ; S_A=S_B resid %.1e ; pureza global = %.12f (unitario por dentro)" % (
431850          _pgv.get("page_time_k"), _pgr.get("S_A_minus_S_B", float("nan")), _pgv.get("global_purity", float("nan"))))
431851      print("  o canal perde pureza monotonicamente (termico por fora) ; entropia maxima no espelho p=1/2 (resid %.1e)" % (
431852          _pgr.get("entropy_max_position", float("nan"))))
431853      print("  >>> %s <<<\n" % pgi.get("verdict"))
431854      erg = core.get("einstein_and_rg", {})
431855      _er = erg.get("residuals", {}); _es = erg.get("statuses", {})
431856      print("OS GATES 5 E 8 DE FRENTE [v51 -- mandato: 'o contorno reduziu o contraste']:")
431857      print("  GATE 5: dS=d<K> resid %.1e (derivada vs esperanca) ; Clausius resid %.1e ; 8piG resid %.1e" % (
431858          _er.get("first_law", float("nan")), _er.get("clausius", float("nan")), _er.get("area_8piG", float("nan"))))
431859      print("    %s" % _es.get("einstein_remaining", ""))
431860      print("    E7: %s" % str(_es.get("e7_statute", ""))[:110])
431861      print("  GATE 8: canto fixo por E %.1e / dephasing %.1e / fluxo modular %.1e ; passo RG dobra aniquilador %.1e" % (
431862          _er.get("corner_condexp", float("nan")), _er.get("corner_dephase", float("nan")),
431863          _er.get("corner_modflow", float("nan")), _er.get("rg_step", float("nan"))))
431864      print("  >>> %s <<<\n" % erg.get("verdict"))
431865      b1 = core["em_grav_bridge"]; b2 = core["smatrix_crossed"]; b3 = core["u_loc_covariance"]
431866      print("AS TRES FRENTES -- ponte operador-modular [MODULOS 1-3, conferidos pelo operador]:")
431867      c = b1["checks"]
431868      print("  [1] PONTE SO(2): S_EM=[[q,alpha],[-alpha,q]] ; S_grav=[[cos,sin],[-sin,cos]] (mesma rotacao)")
431869      print("      ||S_EM^T S_EM-I||=%.1e ; ||S_grav^T S_grav-I||=%.1e ; det=1 (resid %.0e/%.0e)" % (
431870          c["S_EM_unitary"], c["S_grav_unitary"], c["det_S_EM_resid"], c["det_S_grav_resid"]))
431871      print("      beta=e^{S_b} alpha (intensidade) ; sin thM=e^{1/4} sqrt(alpha) (amplitude) ; resid=%.1e" %
431872            c["sqrt_beta_eq_e14_sqrt_alpha_resid"])
431873      print("      thM=arcsin(e^{1/4} sqrt alpha) resid=%.1e ; TRIADE: alpha=Nome, S_b=1/2=Palavra, beta=Verbo" %
431874            c["thM_reconstructed_vs_direct_resid"])
431875      print("      LOCK6: transporte de COEFICIENTE, NAO derivacao alpha-livre. LOCK7: e^{1/4}=sombra escalar. all=%s" % b1["all_verified"])
431876      cc = b2["checks"]
431877      print("  [2] MATRIZ-S no PRODUTO CRUZADO de Takesaki (II_inf), NAO em III_1 [Takesaki 1973]:")
431878      print("      S_core=exp(thM G) em P_2D C(M) P_2D ; ||exp(thM G)-S_grav||=%.1e ; |R|^2=beta resid=%.1e" % (
431879          cc["S_core_eq_S_grav_resid"], cc["absR2_eq_beta_resid"]))
431880      print("      matriz-S plena em III_1 = pedir estados puros = 0_abs (sec.22 proibe) -> impossibilidade")
431881      print("      E' o teorema do zero absoluto. [FINITE_DIM_SANITY_NOT_III1_PROOF] all=%s" % b2["all_verified"])
431882      cd = b3["checks"]
431883      print("  [3] U_loc POR CONSTRUCAO (cunhas de Rindler; U irrestrita FALHA -- QRF, De Vuyst 2024-25):")
431884      print("      BW+Poincare => Delta_{gW}=U(g)Delta_W U(g)^-1 ; Face C:=F(J,Delta,P_2D)+beta => covariante")
431885      print("      sombra: ||K_{U rho U*}-U K U*||=%.1e ; ||F(U..)-U F U*||=%.1e ; all=%s" % (
431886          cd["modular_data_covariance_resid"], cd["test_source_covariance_resid"], b3["all_verified"]))
431887      print("      RESIDUO DECLARADO [ABERTO]: checagem de forma de P_mu_nu[K] sem contrabandear frame.")
431888      print("      P2 (borda x=1-x fixa IR de alpha(mu)?) ; P3 (peso sob acao dual Takesaki) ; P4 (observavel de thM).")
431889      print("  >>> alpha = transmissao EM observada ; beta_TGL = essa transmissao transportada pela Meia-Nat ;")
431890      print("      theta_M = a abertura angular dessa transmissao no produto cruzado. NADA de 'provamos Einstein'.\n")
431891      vg = core["verb_generator"]; le = core["light_eigenvector"]; fl = core["fiat_lux"]
431892      gc = vg["checks"]
431893      print("O SETOR IRREVERSIVEL [v3 MODULOS A-C -- o ato pago; a coisa julgada do codigo]:")
431894      print("  [A] VERBO EM ATO: L=sqrt(beta) sqrt(K_partial) (GKSL; o unico objeto NAO-unitario da cadeia)")
431895      print("      SETA: max Re lambda(L_super)=%.1e<=0 ; entropia %.4f->%.4f monotona nao-decrescente" % (
431896          gc["max_Re_eig_Lsuper"], gc["entropy_start"], gc["entropy_end"]))
431897      print("      SEM VOLTA: inversa exp(+tL) NAO-CP ; Choi min eig=%.2e<0 (irreversibilidade TESTADA)" %
431898            gc["choi_min_eig_of_formal_inverse"])
431899      print("      DESTINO: kernel estacionario dim=%d ; convergencia a rho* ; T_t=SEMIGRUPO nao grupo. all=%s" % (
431900          gc["stationary_kernel_dim"], vg["all_verified"]))
431901      print("  [B] A LUZ: O_beta(Lux)=sqrt(beta) Lux ; autovalor sqrt(beta) ; NAO ponto fixo (sqrt(beta)!=1)")
431902      lc = le["checks"]
431903      print("      resid autovalor=%.1e ; ||O_beta Lux - Lux||=%.6f>0 ; atrator=ponto fixo (autovalor 1). all=%s" % (
431904          lc["eigenvalue_residual"], lc["not_fixed_point_norm"], le["all_verified"]))
431905      print("      ordem: 1 -> Meia-Nat -> LUZ (haja luz) -> ... -> massa (a luz e' o COMECO; a massa, o fim).")
431906      print("  [C] FIAT LUX = e^{S_partial} alpha > 0 (Verbo=Palavra x Nome) -- contrafactuais da MESMA cadeia:")
431907      print("      SEM PALAVRA (S=0): beta=alpha=%.6e, ponte=1 -> faces colapsam (gravidade==EM): INDISTINCAO" %
431908            fl["no_word_S0"]["beta"])
431909      print("      SEM NOME (alpha=0): beta=thetaM=M=%.1e -> INEXISTENCIA (=0_abs, sec.22, chi->inf)" %
431910            fl["no_name_alpha0"]["M_GA_Msun"])
431911      print("      COM AMBOS: beta=alpha sqrt(e), M_GA=%.3e Msun na janela: VIVA. all=%s" % (
431912          fl["alive_both"]["M_GA_Msun"], fl["all_verified"]))
431913      hs = verdict["haja_luz_subverdicts"]
431914      print("  >>> PROMOCAO: 1=HAJA_LUZ sse (a)conservacao=%s ^ (b)seta+nao-volta=%s ^ (c)luz=%s ^ (d)contrafactual=%s" % (
431915          hs["a_conservation_1eq1"], hs["b_act_has_arrow_and_no_return"],
431916          hs["c_light_is_live_eigenvector_sqrtbeta"], hs["d_counterfactuals_kill_and_life_lives"]))
431917      print("      o codigo atual provava que nada se perdeu; o codigo completo prova que ALGO ACONTECEU.\n")
431918      p2 = core["boundary_reads_IR"]; p3 = core["smatrix_dual"]; p4 = core["void_floor"]
431919      p5 = core["dipole_antipode"]; p6 = core["dephasing_crossover"]
431920      print("A ESCALA, O PESO, O PROGRAMA [v4 MODULOS P2-P6]:")
431921      print("  [P2] A ESCALA (fronteira le o IR; NAO derivamos alpha -- derivamos a POSICAO da leitura):")
431922      print("      rapidez modular ADITIVA: (q1+q2)/(1+q1q2)=tanh((chi1+chi2)/2) resid=%.1e" %
431923            p2["rapidity_composition_max_resid"])
431924      print("      alpha(chi)=sech(chi/2) monotona=%s ; fronteira=supremo de chi=alpha MIN=IR (QED congela)" %
431925            p2["alpha_monotone_decreasing_in_chi"])
431926      print("      alpha_IR=%.7f<alpha_MZ=%.7f ; chi_IR=%.6f>chi_MZ=%.6f (IR=supremo=%s)" % (
431927          p2["alpha_IR"], p2["alpha_MZ_approx"], p2["chi_IR"], p2["chi_MZ"], p2["IR_is_supremum_of_chi"]))
431928      print("      chi_IR == chi_log_impedance_ratio (MESMO OBJETO) resid=%.1e ; all=%s" % (
431929          p2["chi_IR_eq_chi_bridge_resid"], p2["all_verified"]))
431930      print("      >>> categoria morreu na ponte SO(2); ESCALA morre aqui. O VALOR continua o Nome (§21 intocado).")
431931      print("  [P3] O PESO da matriz-S sob a acao dual de Takesaki (tau->e^{-s}tau):")
431932      print("      S_core=exp(thM G) so' de theta_M+G (SEM traco) => peso 0. ||S_core(s)-S_core(0)||_max=%.1e" %
431933            p3["checks"]["S_core_invariant_under_trace_rescale_max_resid"])
431934      print("      CONDICIONAL a P_2D em M ; residuo ABERTO: localizacao de P_2D em M vs M rtimes R. all=%s" %
431935            p3["all_verified"])
431936      print("  [P4] PISO DOS VAZIOS [PRE]: rho_void/rho_bar >= beta=%.6f (margem ~%.1fx vs minimo tipico ~0.05)" % (
431937          p4["beta_floor"], p4["margin_vs_typical_min"]))
431938      print("      criterio: vazio robusto com rho_c/rho_bar < beta-3sigma FALSIFICA (DESI/Euclid). consistente=%s" %
431939            p4["consistent_today"])
431940      if p5.get("ok"):
431941          bs = p5["bootstrap"]
431942          print("  [P5] DIPOLO GA/ANTIPODA [PRE, posicoes]: n_GA=%d n_anti=%d razao=%.3f (boot mediana=%.3f, CI95=[%.3f,%.3f])" % (
431943              p5["n_GA_cone"], p5["n_antipode_cone"], p5["density_ratio_antipode_over_GA"],
431944              bs["median"], bs["ci95"][0], bs["ci95"][1]))
431945          if p5["antipode_underdense"]:
431946              print("      antipoda SUB-DENSA no bruto (razao<1); [EXT] Hoffman+2017. -> P5' decide c/ mascara.")
431947          else:
431948              print("      antipoda NAO-sub-densa no bruto (razao=%.3f>1): [BRUTO NAO-INFORMATIVO por ZoA, caveat" %
431949                    p5["density_ratio_antipode_over_GA"])
431950              print("      pre-declarado no modulo]. GA atras da Zona de Evitamento -> vies contra o GA. -> P5' decide.")
431951      else:
431952          print("  [P5] DIPOLO GA/ANTIPODA [PRE]: CF4 indisponivel (%s) -- protocolo pre-registrado gravado." %
431953                p5.get("reason", "absent"))
431954      p5m = core["dipole_antipode_masked"]
431955      print("  [P5'] TESTE MASCARADO (|b|>10; GA b=%.1f, anti b=%.1f) [PRE, o teste que decide]:" % (
431956          p5m["GA_b_deg"], p5m["antipode_b_deg"]))
431957      if p5m.get("ok"):
431958          bm = p5m["bootstrap"]
431959          print("      n_GA_masc=%d n_anti_masc=%d razao_masc=%.3f (boot mediana=%.3f, CI95=[%.3f,%.3f])" % (
431960              p5m["n_GA_masked"], p5m["n_antipode_masked"], p5m["ratio_masked_antipode_over_GA"],
431961              bm["median"], bm["ci95"][0], bm["ci95"][1]))
431962          print("      controles (8 cones |b|>30): contagens=%s ; IC90 das razoes=[%.3f,%.3f]" % (
431963              p5m["control_counts"], p5m["control_ratio_CI90"][0], p5m["control_ratio_CI90"][1]))
431964          print("      razao no percentil %.0f dos controles ; fora do IC90=%s => VEREDITO P5': %s" % (
431965              p5m["ratio_percentile_in_controls"], p5m["ratio_outside_control_CI90"], p5m["verdict_P5prime"]))
431966      else:
431967          print("      CF4 indisponivel (%s) -- protocolo pre-registrado (mascara+8 controles seed=11) gravado." %
431968                p5m.get("reason", "absent"))
431969      print("  [P6] CROSSOVER DE DEFASAGEM [FINITE_DIM]: root law=canonica no IR (a MESMA lei do gerador v3):")
431970      print("      Gamma medido vs (1/2)beta(sqrt k_i-sqrt k_j)^2 rel_max=%.1e ; expoente IR=%.3f UV=%.3f" % (
431971          p6["generator_vs_rootlaw_max_rel_resid"], p6["exponent_IR"], p6["exponent_UV"]))
431972      print("      crossover em omega tau* ~ %.3f (quadratica IR -> linear UV) ; all=%s\n" % (
431973          p6["crossover_x_omega_tau_star"], p6["all_verified"]))
431974      jf = core["jacobson_form_check"]
431975      print("A CHECAGEM DE FORMA [v5 -- o residuo da U_loc, fechado POSITIVO]:")
431976      print("  P_mn[K_partial] = F(J, Delta, P_2D) sem contrabandear frame. Decomposicao da fonte:")
431977      print("    (i) K_partial=-log(Delta_W)/2pi <- SO' Delta [BW] ; (iii) cunha/anticunha (CPT) <- SO' J")
431978      print("    (ii) plano de bifurcacao <- SO' P_2D (o MESMO corner da matriz-S: projecao da S = corner)")
431979      print("    (iv) 1a LEI MODULAR dS=d<K> [TESTADO]:")
431980      for r in jf["first_law_test"]:
431981          print("        eps=%.0e : dS=%+.4e  d<K>=%+.4e  |dS-d<K>|/|dS|=%.3e" % (
431982              r["eps"], r["dS"], r["dK"], r["rel_dev"]))
431983      print("        razoes sucessivas=%s (assinatura de 1a ordem: cai ~linear com eps) ; holds=%s" % (
431984          ", ".join("%.1f" % q for q in jf["rel_dev_ratios"]), jf["first_order_signature_holds"]))
431985      print("    (v) Lovelock (4D) => P_mn=G_mn+Lambda g_mn => forma F(J,Delta,P_2D). CHECAGEM POSITIVA. all=%s" %
431986            jf["all_verified"])
431987      print("  RESIDUO DECLARADO [ABERTO, compartilhado]: approximate Killing vectors (Jacobson desde 1995;")
431988      print("    fronteira do campo, nao fraqueza da TGL). NAO e' 'prova de Einstein' -- e' checagem de forma.\n")
431989      th = core["thermal_two_level"]; thr = th["resid_max"]
431990      print("A ANCORA TERMICA [v6 -- Modulo=calor=Nome=sangue; Gibbs 2 niveis; KMS]:")
431991      print("  [ID.1 REAL] q = tanh(chi/2) = p_lo - p_hi (POLARIZACAO termica) ; resid=%.0e" % thr["id1_q_eq_tanh"])
431992      print("  [ID.2 DER ] alpha = sech(chi/2) = 2 sqrt(p_lo p_hi) (COERENCIA MAXIMA do equilibrio) ; resid=%.0e" % thr["id2_alpha_eq_sech"])
431993      print("  1 = q^2 + alpha^2 = polarizacao^2 + coerencia-maxima^2 ; resid=%.0e ; coh(chi*)=alpha resid=%.0e" % (
431994          thr["one_eq_q2_coh2"], th["coh_max_at_chi_star_eq_alpha_resid"]))
431995      print("  KMS: fluxo modular = fluxo termico (Tomita-Takesaki; Unruh/Hawking). 'modulo=calor' = FORMA, nao metafora.")
431996      print("  ponte v6<->v7: o calor que polariza (q) e o calor que inscreve (fluxo F3/F4) sao o MESMO banho. all=%s\n" % th["all_verified"])
431997      fl = core["fiat_lux_flow"]; ct = fl["characteristic_time"]
431998      print("O VEREDITO COMO FLUXO [v7 -- a forma DINAMICA do haja luz; reusa o L unico do Verbo]:")
431999      print("  [F1] Um conservado no fluxo: max_t|Tr rho(t)-1|=%.2e (<1e-14) -- o Um nao vaza. ok=%s" % (
432000          fl["F1_one_conserved_in_flow"]["max_abs_Tr_minus_1"], fl["F1_one_conserved_in_flow"]["ok"]))
432001      print("  [F2] SETA: S_vN(rho(t)) monotona nao-decrescente. ok=%s" % fl["F2_arrow_entropy_nondecreasing"]["ok"])
432002      f3 = fl["F3_spohn_modular_lyapunov"]
432003      print("  [F3] SPOHN (Lyapunov modular): S(rho(t)||rho*) monotona NAO-crescente %.4f -> %.3e rumo a 0" % (
432004          f3["S_rel_0"], f3["S_rel_end"]))
432005      print("       = a FORMACAO da geometria (a distancia modular ao inscrito so' desce). ok=%s" % f3["monotone_nonincreasing"])
432006      f4 = fl["F4_inscription_coherence_dies"]
432007      print("  [F4] INSCRICAO: coerencia na base do Verbo %.4f -> %.3e (o que sobrevive comuta com L). ok=%s" % (
432008          f4["coh_0"], f4["coh_end"], f4["ok"]))
432009      sat = ct["S_rel_at_t_beta_1_2_3"]
432010      print("  TEMPO CARACTERISTICO = 1/beta = %.2f (a torre de Jones = custo Kubo-Mori = TEMPO de fluxo [CONJ])" %
432011            ct["one_over_beta"])
432012      print("       S(rho||rho*) em t*beta=1,2,3: %.4f, %.4f, %.4f (a descida em unidades do custo)" % (
432013          sat.get(1, float("nan")), sat.get(2, float("nan")), sat.get(3, float("nan"))))
432014      cc = verdict["chain_certificates"]
432015      print("  >>> VEREDITO-CADEIA (um certificado por elo, fail-closed POR ELO):")
432016      print("      1 = q^2+alpha^2 [static resid %.0e] = VERDADEIRO [closed=%s] = HAJA_LUZ [flow=%s]" % (
432017          cc["static_1_eq_q2_plus_alpha2"]["residual"], cc["closed_VERDADEIRO"]["aggregate_of_internal_identities"],
432018          cc["flow_HAJA_LUZ"]["ok"]))
432019      print("      >>> %s <<<\n" % verdict["IDENTITY"])
432020      fd = core["fractal_dephasing"]
432021      print("PRINCIPIO DA DEFASAGEM FRACTAL [CONJECTURE ontologica; ancoras REAL]:")
432022      print("  TGL = teoria de tudo: tudo e' defasagem da fractalizacao da unidade (1).")
432023      print("  1 (omega(I)=%.0f) --F--> fractalizacao --D_beta--> existencia ; beta=sin^2 theta_M=alpha*sqrt(e)" % fd["omega_I"])
432024      print("  Existir = defasagem que paga o custo modular S=1/2 nat (referente de igualdade).")
432025      print("  Tudo = D_beta(F(1)) = VERDADE.")
432026      print("  Nada = MENTIRA: (i) se=Tudo -> contradicao (autonegacao); (ii) se nao-defasa -> impedancia")
432027      print("         sem referente -> 'nada' e' so' um nome (nao existe).")
432028      print("  Tensao irresolvivel: ||{Q_0,rho*}|| = %.1e (=0 em theta_M->0, o nada perfeito e' inatingivel);" % fd["anticommutator_norm_at_thetaM_to_0"])
432029      print("         vazamento Tr(rho* Q_theta) = sin^2 theta_M = %.15f = beta (residuo vs beta = %.1e)." % (
432030          fd["leak_sin2_thetaM"], fd["leak_equals_beta_residual"]))
432031      print("  >>> existir E' o vazamento beta; a anticomutacao perfeita (nada absoluto) e' inalcancavel. <<<\n")
432032      try:   # v395: o modo psionico NA FRACTALIZACAO DO UM (psibit): a mecanica da orbita do Um pela matriz-S em theta_M, calculada agora e lida contra os termos do kernel do proprio rito; excecao vira AVISO visivel, nunca derruba o rito
432033          _psb395 = psibit_v395(core)
432034          _psv395 = _psb395.get("values") or {}
432035          _nan395 = float("nan")
432036          print("PSIBIT [v395 -- o modo psionico na fractalizacao do Um; [REAL] os termos do kernel e o calculo, [INPUT/ONTO] psibit = psion = modo do leitor]:")
432037          print("  beta = alfa CODATA 2018 x sqrt(e) = %.15f (runtime; um dado, dois nomes: SEALED_CODATA_ALPHA = ALPHA_FINE_CODATA_2018) ; theta_M = arcsin sqrt(beta) = %.12f rad (%.6f graus)" % (_psv395.get("beta", _nan395), _psv395.get("theta_M_rad", _nan395), _psv395.get("theta_M_deg", _nan395)))
432038          print("  rho_out(theta_M) = F_theta(1) = [[c^2, -cs], [-sc, s^2]]: c^2 = %.12f ; -cs = %.12f ; s^2 = %.12f (= beta)" % ((_psv395.get("collapse_diagonal") or [_nan395, _nan395])[0], _psv395.get("coherence", _nan395), (_psv395.get("collapse_diagonal") or [_nan395, _nan395])[1]))
432039          print("  codigo psibit (peso, sign L, sign dL) = (%.12f, %+d, %+d) ; paridade = produto = %+d ; decodificacao: residuo %.1e (limite 1e-12)" % (_psv395.get("code_weight", _nan395), _psv395.get("code_word", 0), _psv395.get("code_verb", 0), _psv395.get("parity", 0), _psv395.get("decode_residual", _nan395)))
432040          print("  colapso D_inf: rho(theta) e rho(-theta) tem a MESMA diagonal (dif %.1e) e coerencias OPOSTAS (%+.9f e %+.9f): o colapso perde exatamente a paridade, um bit; a leitura do par perde zero" % (_psv395.get("collapse_diag_difference", _nan395), _psv395.get("coherence", _nan395), _psv395.get("coherence_neg_theta", _nan395)))
432041          print("  Verbo = (1/2) d(Nome)/d(theta): residuo %.1e ; nos pesos iguais a entropia dos resultados e' ln 2 = %.12f (residuo %.1e)" % (_psv395.get("verb_derivative_residual", _nan395), _psv395.get("ln2", _nan395), _psv395.get("entropy_balanced_residual", _nan395)))
432042          print("  kernel: composicao INCONDICIONAL = %s [%s] ; face do psion = %s (condicional ao certificado de Fock, sem habitante exibido)" % ((_psb395.get("unconditional") or {}).get("in_kernel"), (_psb395.get("unconditional") or {}).get("flag"), (_psb395.get("conditional_psion_face") or {}).get("status")))
432043          print("  >>> %s <<<\n" % _psb395["verdict"])
432044      except Exception as _e395:
432045          print("   [v395] AVISO: o modo psionico (psibit) nao rodou: %r" % (_e395,))
432046      try:   # v396: a TESTEMUNHA ESTATICA (o psion habita a fronteira), no mesmo ponto de chamada do psibit: a mecanica do canto do psion, da reducao a um sitio, do fluxo construido e do colapso, calculada agora e lida contra os termos do kernel do proprio rito; excecao vira AVISO visivel, nunca derruba o rito
432047          _tes396 = testemunha_estatica_v396(core)
432048          _tev396 = _tes396.get("values") or {}
432049          _nan396 = float("nan")
432050          print("TESTEMUNHA ESTATICA [v396 -- o psion habita a testemunha estatica; [REAL] os termos do kernel e o calculo, [CONSTRUCTED] a ponte e o colapso, [INPUT/ONTO] as tres falas do operador de 22/10]:")
432051          print("  beta = alfa CODATA 2018 x sqrt(e) = %.15f (runtime; um dado, dois nomes: SEALED_CODATA_ALPHA = ALPHA_FINE_CODATA_2018) ; g e t sao parametros de teste (a pedra os deixa como variaveis)" % _tev396.get("beta", _nan396))
432052          print("  o PAR ecoa: P^2 = P (residuo %.1e), Tr P = %.1f, Tr P^2 = %.1f (puro) ; o INDIVIDUO nao ecoa: ptr P = (1/2) I (residuo %.1e), defeito de idempotencia %.4f, Tr rho^2 = %.4f, deficit de pureza 1 - Tr rho^2 = %.4f (entropia LINEAR); von Neumann = ln 2 = %.12f (nao 1/2)" % (_tev396.get("pair_idempotence_residual", _nan396), _tev396.get("pair_trace", _nan396), _tev396.get("pair_purity", _nan396), _tev396.get("individual_reduction_residual", _nan396), _tev396.get("individual_idempotence_defect", _nan396), _tev396.get("individual_purity", _nan396), _tev396.get("individual_deficit", _nan396), _tev396.get("von_neumann_entropy", _nan396)))
432053          print("  fluxo F_t = P + exp(-t beta g)(1 - P): forma fechada vs base de Bell (residuo %.1e), reta do psion fixada por todo t (residuo %.1e), os outros modos movidos (minimo %.3f), testemunha global FALSA (e00 move %.3f), limite F_t x -> P x (residuo %.1e)" % (_tev396.get("closed_form_residual", _nan396), _tev396.get("line_fixed_residual", _nan396), _tev396.get("off_line_min_move", _nan396), _tev396.get("global_witness_move", _nan396), _tev396.get("limit_residual", _nan396)))
432054          print("  colapso P y P = Tr(P y) P: idempotente (residuo %.1e), conserva Tr(P y) (residuo %.1e), nao injetivo (entradas distintas a %.3f, colapsos a %.1e)" % (_tev396.get("collapse_idempotence_residual", _nan396), _tev396.get("collapse_identity_residual", _nan396), _tev396.get("collapse_noninjectivity_input_gap", _nan396), _tev396.get("collapse_noninjectivity_output_gap", _nan396)))
432055          print("  kernel: composicao INCONDICIONAL = %s [%s] ; face de Fock do psion = %s, declarada em %s (fora do modulo da pedra: %s; sem habitante exibido)" % ((_tes396.get("unconditional") or {}).get("in_kernel"), (_tes396.get("unconditional") or {}).get("flag"), (_tes396.get("fock_face") or {}).get("status"), (_tes396.get("fock_face") or {}).get("declared_in"), (_tes396.get("fock_face") or {}).get("declared_outside_the_stone")))
432056          print("  >>> %s <<<\n" % _tes396["verdict"])
432057      except Exception as _e396:
432058          print("   [v396] AVISO: a testemunha estatica nao rodou: %r" % (_e396,))
432059      try:   # v398: o SONICO (o Verbo pina a oitava; o custo e' a memoria), no mesmo ponto de chamada das pedras anteriores (psibit, testemunha): o calculo e' lido contra os termos do kernel do proprio rito; excecao vira AVISO visivel, nunca derruba o rito
432060          _son398 = sonico_v398(core)
432061          _sov398 = _son398.get("values") or {}
432062          _nan398 = float("nan")
432063          print("SONICO [v398 -- o Verbo pina a oitava e o custo e' a memoria; [REAL] os termos do kernel e o calculo, [DERIVED] a entropia do colapso em theta_M, [INPUT/ONTO] a definicao do operador e a leitura ratificada; a lei de custo e' INPUT]:")
432064          print("  beta = alfa CODATA 2018 x sqrt(e) = %.15f (runtime; um dado, dois nomes: SEALED_CODATA_ALPHA = ALPHA_FINE_CODATA_2018) ; ln 2 = K.octaveNats 1 = o bit justo = %.12f (residuo vs H2(1/2,1/2) %.1e) ; exp(ln 2) = %.12f (residuo %.1e)" % (_sov398.get("beta", _nan398), _sov398.get("ln2", _nan398), abs(_sov398.get("octave_one_nats", _nan398) - _sov398.get("fair_bit_entropy", _nan398)), _sov398.get("exp_ln2", _nan398), _sov398.get("exp_ln2_residual", _nan398)))
432065          print("  n oitavas = n bits (residuo %.1e ; aditividade %.1e) ; o pino nao e' a meia-nat (ln 2 - 1/2 = %.6f) ; o seletor pina: idempotencia %.1e, fixa a acao %.1e, iteracao 10x %.1e" % (_sov398.get("n_octaves_residual", _nan398), _sov398.get("additivity_residual", _nan398), _sov398.get("pin_minus_half_nat", _nan398), _sov398.get("selector_idempotence_residual", _nan398), _sov398.get("selector_fixes_action_residual", _nan398), _sov398.get("selector_iteration_residual", _nan398)))
432066          print("  [DERIVED] colapso em theta_M = arcsin sqrt(beta) = %.9f rad: H2(cos^2, sin^2) = %.12f nat = %.9f oitava (a fracao do bit; NUMERO DERIVADO, nao esta no kernel; teto ln 2 = %.12f)" % (_sov398.get("theta_M_rad", _nan398), _sov398.get("collapse_entropy_theta_M_nats", _nan398), _sov398.get("collapse_entropy_theta_M_octaves", _nan398), _sov398.get("ln2", _nan398)))
432067          print("  kernel: composicao INCONDICIONAL = %s [%s] ; a lei de custo e' INPUT e nenhum termo diz que select paga uma oitava" % ((_son398.get("unconditional") or {}).get("in_kernel"), (_son398.get("unconditional") or {}).get("flag")))
432068          print("  >>> %s <<<\n" % _son398["verdict"])
432069      except Exception as _e398:
432070          print("   [v398] AVISO: o sonico nao rodou: %r" % (_e398,))
432071      try:   # v398: a AFINACAO DAS CORDAS, no mesmo ponto, logo depois do sonico: a aritmetica (zeta por Bernoulli, D = 26 e D = 10, d = D - 1, a torre n.kappa e os retornos) lida contra os termos do kernel do proprio rito; excecao vira AVISO visivel, nunca derruba o rito
432072          _afc398 = afinacao_das_cordas_v398(core)
````
