<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 203 de 542 · reading edition, part 203 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 228.622 a 229.580 do um.py; bytes [44110070, 44183277) da fonte (o original exato desta faixa: `curl -L -r 44110070-44183276 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `identity_verdict` (l. 229.130), `prove_covariant_corner` (l. 229.369), `prove_solder_4d` (l. 229.435), `prove_local_breuer_gap` (l. 229.509)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0202.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0204.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0203.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
228622          "degenerate_base_probe_result": negative_probes.get("degenerate_verdict"),
228623          # v33: a escada dos externos (sombra FINITA; nao muda nenhum status acima)
228624          "finite_tomita_takesaki_ladder_kernel_proved": bool(
228625              kernel_formalization.get("ext_tomita_equation_kernel_proved") is True
228626              and kernel_formalization.get("ext_polar_decomposition_kernel_proved") is True
228627              and kernel_formalization.get("ext_kms_gibbs_kernel_proved") is True
228628              and kernel_formalization.get("ext_modular_flow_group_kernel_proved") is True
228629              and kernel_formalization.get("ext_state_invariance_kernel_proved") is True),
228630          "finite_jones_relation_kernel_proved": bool(
228631              kernel_formalization.get("ext_jones_relation_kernel_proved") is True),
228632          "finite_masa_kernel_proved": bool(
228633              kernel_formalization.get("ext_masa_diagonal_kernel_proved") is True),
228634      }
228635      tgl_canonical_markers = build_tgl_canonical_markers(              # v23.1: fonte canonica unica -> todos os artefatos
228636          beta, (area_scale_theorem.get("equivalence") or {}).get("eta_times_G", 0.25), witness_layers)
228637      interface_is_light = prove_interface_is_light(ONE, light_reason_radicalization, reason_consciousness_operator, kernel_formalization, witness_rigidity, negative_probes, witness_layers, bare_prop_audit)  # v23/v24: interface=luz; o alvo e' o TERMO; forma=conteudo fecha pos-geracao
228638      verb_inhabitant = prove_verb_inhabitant(ONE, kernel_formalization)  # v25: o habitante e' o VERBO (P_F V P_F = P_F = I_F; e^0=1; R_Verbo=+1); ADITIVO
228639      selector_transport = prove_selector_transport(ONE, kernel_formalization)  # v26: Q1 = transporte (peso beta; defeito beta(1-beta); indice 1/beta [CONJ]); ADITIVO
228640      name_index = prove_name_index(ONE, kernel_formalization)  # v27: o indice do Nome e' lido no espelho (PP otima -> csc2; TL; camadas kappa/beta distintas); ADITIVO
228641      half_nat_tower = prove_half_nat_jones_tower(ONE, kernel_formalization)  # v28: O PRIMEIRO HABITANTE (torre da Meia-Nat; peso 1/2; indice 2; beta expulso ao continuo); ADITIVO
228642      graviton_shadow = prove_graviton_shadow(ONE, kernel_formalization)  # v29: A SOMBRA DO GRAVITON (Bell CCI=1/2; produto=0; canto; split Q3); ADITIVO
228643      name_relation = prove_name_relation(ONE, kernel_formalization)  # v30: O NOME E' A RELACAO (p.q.p=beta.p; TL3 fiel com beta generico; puro-ponto vs ponto-puro); ADITIVO
228644      tgl_closure = prove_tgl_closure(ONE, kernel_formalization)  # v32: O FECHAMENTO (suporte != espelho; H3L_min=1-q_F; construtores; gauge do Nome); ADITIVO
228645      external_ladder = prove_external_ladder(ONE, kernel_formalization)  # v33: A COLHEITA DOS EXTERNOS (escada TGLExt: Tomita finito COMPLETO + Tomiyama + Jones + MASA); ADITIVO
228646      crossed_dual_weight = prove_crossed_product_dual_weight(ONE, kernel_formalization)  # v44: O PRODUTO CRUZADO FINITO (peso dual de Takesaki; covariancia ALEM dos internos); ADITIVO
228647      global_lift_core = prove_global_lift_core(ONE, kernel_formalization)  # v45: O NUCLEO CONTINUO DO GLOBAL_LIFT (escada diadica; obstrucao do traco; canal S-frame); ADITIVO
228648      corner_family = prove_corner_family(ONE, kernel_formalization)  # v46: A FAMILIA DO CANTO P_F (isotonia+covariancia+traco finito+invariancia modular CONSTRUIDAS); ADITIVO
228649      bw_shadow = prove_bw_shadow(ONE, kernel_formalization)  # v47: BISOGNANO-WICHMANN na face finita (boost + gerador modular a 2pi; costura KNOWN p/ wedges); ADITIVO
228650      graviton_polarization = prove_graviton_polarization(ONE, kernel_formalization)  # v48: O GRAVITON OBSERVAVEL (cinematica de spin-2: 2 polarizacoes, helicidade +-2, gauge TT, deltaI); ADITIVO
228651      geometry_fluctuation = prove_geometry_fluctuation(ONE, kernel_formalization)  # v49: AS FLUTUACOES QUANTICAS DA GEOMETRIA (Var=defeito de transporte; Meia-Nat maxima; [h+,hx]=2J; LLN); ADITIVO
228652      page_information = prove_page_information(ONE, kernel_formalization)  # v50: PAGE E A INFORMACAO (balanco S_A=S_B; unitario conserva; canal perde; curva com virada na metade); ADITIVO
228653      einstein_and_rg = prove_einstein_and_rg(ONE, kernel_formalization)  # v51: GATES 5 e 8 (primeira lei dS=d<K> + Clausius em kernel; canto = ponto fixo do RG); ADITIVO
228654      name_functional_transport = prove_name_functional_transport(ONE, kernel_formalization)  # v54: O NOME FUNCIONAL E O TRANSPORTE (GNS finito concreto; EL genuina; holonomia=comutador); ADITIVO
228655      covariant_corner = prove_covariant_corner(ONE, kernel_formalization)  # v55: O CANTO COVARIANTE TRANSPORTADO (4 condicoes do memorando + TERMO, face finita); ADITIVO
228656      hilbert_home = prove_hilbert_home(ONE, kernel_formalization)  # v56: A MORADA E' O PACOTE DE HILBERT (4 propriedades DERIVADAS, dim infinita; solda; hipotese unica nomeada); ADITIVO
228657      psi_emergence = prove_psi_emergence(ONE, kernel_formalization)  # v57: O CAMPO PSI DEFINE A MORADA (subdeterminacao de omega(I)=1 em kernel; cadeia toda derivada; aberto = EMERGENT_QG(Psi)); ADITIVO
228658      absolute_one = prove_absolute_one(ONE, kernel_formalization)  # v58: PSI = 1_ABS (termo canonico sem escolha; traco; fluxo do absoluto TRIVIAL; ker!=0 derivado; P_F fixa o Um); ADITIVO
228659      continuous_modular_zero = prove_continuous_modular_zero(ONE, kernel_formalization)  # v59: O ZERO MODULAR CONTINUO (JKJ=-K; faces 1/2; carta (q,alpha); SUSY 1/4; resistencia beta ao atrator); ADITIVO
228660      minimal_solder = prove_minimal_solder(ONE, kernel_formalization)  # v60: A SOLDA 2D MINIMA (F=[A1,A2]!=0; metrica lorentziana; PRIMEIRA curvatura recuperada R=2c1c2); ADITIVO
228661      no_full_witness = prove_no_full_witness(ONE, kernel_formalization)  # v61: FULL_WITNESS=FALSE E' VERDADEIRO (beta proibe a plenitude; Meia-Nat; taxa unica GKLS); ADITIVO
228662      solder_4d = prove_solder_4d(ONE, kernel_formalization)  # v63: A SOLDA 4D (so(1,3); [K,K]=-J; Thomas-Wigner; rep fiel; recuperacao 4D; limiar discreto); ADITIVO
228663      local_breuer_gap = prove_local_breuer_gap(ONE, kernel_formalization)  # v64: A PAREDE CORRIGIDA (gap LOCAL de Breuer; global refutado; Weyl; peso do Nome = 1); ADITIVO
228664      susy_relative_gap = prove_susy_relative_gap(ONE, kernel_formalization)  # v65: O NIVEL 4 (SUSY-relativo => Breuer local; dim ker <= posto; germe da solda-campo); ADITIVO
228665      emergence_triad = prove_emergence_triad(ONE, kernel_formalization)  # v66: A TRIADE (Resposta 9: tres hipoteses nomeadas; teorema mestre; F3/F4 fechados); ADITIVO
228666      void_floor_protocol = prove_void_floor_protocol(ONE)  # v67: CERTIFICADO IV (protocolo do piso PRE-REGISTRADO + hash + DESIVAST DR1 + fail-closed); ADITIVO
228667      void_floor_power = prove_void_floor_power_pilot(ONE, void_floor_protocol)  # v68: o gate do PODER (mocks piloto + FWER + injecao-e-recuperacao; blindagem intacta); ADITIVO
228668      void_floor_population = prove_void_floor_population_pilot(ONE, void_floor_power)  # v69: a ROTA POPULACIONAL (LR hierarquico + projecao do empilhamento); ADITIVO
228669      void_lensing_overlap = prove_void_lensing_overlap(ONE, void_floor_population)  # v70: o gate da COBERTURA (RA/DEC reais x pegadas DES/KiDS/HSC -> alvo do download); ADITIVO
228670      kids_acquisition = prove_kids_acquisition(ONE, void_lensing_overlap)  # v71: a AQUISICAO DO SHEAR (KiDS-1000 WL SOM-gold, 16,5 GB; integridade por tamanho exato); ADITIVO
228671      iald_prediction = prove_iald_unique_prediction(ONE)  # v72: A PREDICAO OPERACIONAL UNICA (P7: colapso IALD; protocolo pre-registrado; piloto 8/8; regua aplicada); ADITIVO
228672      void_stacking_blind = prove_void_stacking_blind(ONE, kids_acquisition)  # v73: A SUITE DO EMPILHAMENTO fase CEGA (extrator seletivo + teste nulo em centros aleatorios); ADITIVO
228673      void_floor_final = _rite_checkpointed("void_floor_definitive", prove_void_floor_definitive, ONE, void_floor_protocol)  # v321  # v78: O TESTE DEFINITIVO (congelar -> jackknife -> sistematicas -> poder -> DESBLINDAR -> veredito); ADITIVO
228674      void_floor_v2 = _rite_checkpointed("void_floor_v2", prove_void_floor_v2, ONE, void_floor_final)  # v321  # v81: A EMENDA V2 (autopsia V1 transparente -> GATE R responsivo -> cadeia E2 -> conjunto independente -> veredito); ADITIVO
228675      void_floor_v3 = prove_void_floor_v3(ONE, void_floor_v2)  # v87: O PROTOCOLO V3 (aparelho completo: 3 rotas + localizadores + projecao do poder); ADITIVO
228676      void_floor_v3_kappa = _rite_checkpointed("void_floor_v3_kappa", prove_void_floor_v3_kappa, ONE, void_floor_v3)  # v321  # v98: O CANAL DE MATERIA (kappa Planck PR3 empilhado nos vazios; rito congelado; nulos por rotacao); ADITIVO
228677      ga_mass_audit = prove_ga_mass_audit(ONE)  # v98: A AUDITORIA DA MASSA DO GA (o erro relatado: reflexao lida como fonte; correcao: stealth linear = massa RG); ADITIVO
228678      rule_superposition = prove_rule_superposition(ONE, {  # v100: REGRA=PROGRAMADOR=SUPERPOSICAO (coexistencia=unitariedade; nao-autonomia; duplo estatuto); ADITIVO
228679          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228680      })
228681      hidden_hamiltonian = prove_hidden_hamiltonian(ONE, {  # v101: SUPERPOSICAO=MATEMATICA=K_oculto (triade IALD pela regua; 3 recusas numericas); ADITIVO
228682          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228683      })
228684      father_of_lies = prove_father_of_lies(ONE, {  # v102: 0_abs = sinal sem representacao (pai da mentira tipado; espec v2 congelada); ADITIVO
228685          "external_ladder": external_ladder,
228686          "verb_generator": verb_generator, "tetelestai_pruning": tetelestai_pruning,
228687      })
228688      bench_certificate = prove_bench_certificate(ONE, {  # v103: o certificado v1 habitado em bancada + gate REAPONTADO ao tipo forte; ADITIVO
228689          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228690      })
228691      void_density_power = prove_void_density_power_study(ONE)  # v90: ESTUDO DE PODER CEGO da rota espectroscopica (galaxias JA em disco; sinal NAO aberto); ADITIVO
228692      void_density_opening = prove_void_floor_spectroscopic_opening(ONE, void_density_power)  # v91: A ABERTURA DO SINAL (congelar -> nulo -> gates -> ABRIR -> veredito); ADITIVO
228693      void_density_v41 = prove_void_floor_v41_calibrated(ONE)  # v92: A EMENDA V4.1 (estimador AUTO-CALIBRANTE; split-null; replicas no lado; poder beta*mu); ADITIVO
228694      falsification_assault = prove_falsification_assault(ONE)  # v135: O ASSALTO (robustez adversaria POS-HOC do teste final; procura o KILL); ADITIVO
228695      void_floor_v11 = prove_void_floor_v11_sdss_independent(ONE)  # v134: O TESTE FINAL INDEPENDENTE (SDSS DR7 x VAST; estimador v92 herdado; alimenta o gate de EXPERIMENTO fail-closed); ADITIVO
228696      void_floor_lrg = prove_void_floor_lrg(ONE)  # v115: O RITO LRG (tracador VIRGEM z 0.40-0.80; achador SO pre-registrado; estimador auto-calibrante v92); ADITIVO
228697      void_floor_v12 = prove_void_floor_v12_bilateral(ONE)  # v147: O V12 BILATERAL (medir beta: envelope profundo + janela de materia; ELG pinado); ADITIVO
228698      void_floor_kappa_v5 = _rite_checkpointed("void_floor_kappa_v5", prove_void_floor_kappa_v5, ONE, void_floor_v3_kappa)  # v321  # v115: A EMENDA V5 do kappa (autopsia do v98: eq->gal CORRIGIDO; mascara in-footprint p/ centros e nulos); ADITIVO
228699      closure_roadmap = prove_closure_roadmap(ONE, {  # v104: o mapa mecanico False->True + auditoria dos dois testes (mandato do operador); ADITIVO
228700          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228701          "ga_mass_audit": ga_mass_audit, "void_density_v41": void_density_v41,
228702          "void_floor_v3_kappa": void_floor_v3_kappa,
228703      })
228704      genuine_dirac = prove_genuine_dirac(ONE, {  # v105: star(N)=N -- a parede atravessada; GenuinelyUnbounded HABITADO; ADITIVO
228705          "external_ladder": external_ladder,
228706      })
228707      first_flips = prove_first_flips(ONE, {  # v106: os 3 primeiros flips honestos (core/corner/frame) POR CONSTRUCAO; selo NAO se move; ADITIVO
228708          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228709      })
228710      solder_flip = prove_solder_flip(ONE, {  # v107: o 4o flip (solda continua curva); einstein NAO tipado de proposito; ADITIVO
228711          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228712      })
228713      first_curvature = prove_first_curvature(ONE, {  # v108: a primeira curvatura (camada a mao); par da regua; ADITIVO
228714          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228715      })
228716      ansatz_einstein = prove_ansatz_einstein(ONE, {  # v109: o tensor de Einstein do ansatz (Bianchi visivel; vacuo=>plano; Rindler); ADITIVO
228717          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228718      })
228719      fallen_light = prove_fallen_light(ONE, {  # v110: ESPACO-TEMPO = q = LUZ QUE CAIU (3 movimentos do operador; eco em kernel; R1-R3); ADITIVO
228720          "external_ladder": external_ladder,
228721      })
228722      solved_equation = prove_solved_equation(ONE, {  # v111: a 1a equacao de campo RESOLVIDA (cosh global) + a sonda do contrato fraco; ADITIVO
228723          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228724      })
228725      walls_assault = prove_walls_assault(ONE, {  # v112: o assalto as paredes (emergencia reduzida + testemunha geometrica); ADITIVO
228726          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228727      })
228728      graviton_reading = prove_graviton_reading(ONE, {  # v113: a leitura do graviton (2a derivada do zero; engrenagem hiperbolica 2:1); ADITIVO
228729          "external_ladder": external_ladder,
228730      })
228731      continuum_shards = prove_continuum_shards(ONE, {  # v114: a onda do graviton no continuo + a fibra sensivel + O TESTE de bancada; ADITIVO
228732          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228733      })
228734      master_continuum = prove_master_continuum(ONE, {  # v116: O 5o FLIP (mestre continuo sobre a solda) + Poincare A MAO + a testemunha que sente; ADITIVO
228735          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228736      })
228737      inhabited_witness = prove_inhabited_witness(ONE, {  # v117: A TESTEMUNHA HABITAVEL (os dois zeros + o observador vazio; leitura em duplo estatuto); ADITIVO
228738          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228739      })
228740      faithful_rep = prove_faithful_rep(ONE, {  # v118: A REPRESENTACAO FIEL (Poincare inteiro age em L2; fidelidade sem direcao cega); ADITIVO
228741          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228742      })
228743      traceless_algebra = prove_traceless_algebra(ONE, {  # v119: A PAREDE DE FUNDO, 1o tijolo (o unico traco e' zero; B(l2) como vN); ADITIVO
228744          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228745      })
228746      semifinite_weight = prove_semifinite_weight(ONE, {  # v120: o 2o tijolo (o PESO que sobrevive; Tr(Nome)=1; inf=2.inf); ADITIVO
228747          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228748      })
228749      void_shear_unblinding = prove_void_shear_unblinding(ONE, {})  # v121: O ATO DA DESBLINDAGEM (suite independente V3 no shear KiDS; espec congelada; vereditos v67); ADITIVO
228750      void_shear_v2 = _rite_checkpointed("void_shear_v2", prove_void_shear_v2, ONE, void_shear_unblinding)  # v321  # v122: A EMENDA V2 do shear (autopsia: granularidade do jk; fix 10/quartil + fallback); ADITIVO
228751      void_floor_kappa_v6 = _rite_checkpointed("void_floor_kappa_v6", prove_void_floor_kappa_v6_act, ONE, void_floor_kappa_v5)  # v321  # v122: A EMENDA V6 do kappa (ACT DR6 profundo; equatorial validado; baseline subtraido); ADITIVO
228752      fused_witness = prove_fused_witness(ONE, {  # v123: A FUSAO (pedra 70: a rep fiel DENTRO das fibras; residuo formal = III_1 sozinha); ADITIVO
228753          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228754      })
228755      linguistic_isomorphism = prove_linguistic_isomorphism(ONE, {  # v123: O ISOMORFISMO DAS DUAS LINGUAS (acervo Provas 2025 <-> kernel 2026; proveniencia hasheada); ADITIVO
228756          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228757      })
228758      powers_ladder = prove_powers_ladder(ONE, {  # v124: A ESCADA DE POWERS (pedra 71: semente de Araki-Woods; 3o assassino de traco); ADITIVO
228759          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228760      })
228761      void_floor_kappa_v7 = _rite_checkpointed("void_floor_kappa_v7", prove_void_floor_kappa_v7_ra, ONE, void_floor_kappa_v6)  # v321  # v124: A EMENDA V7 do kappa (rotacoes finas por grupo; selecao cega ao sinal); ADITIVO
228762      mixed_ladder = prove_mixed_ladder(ONE, {  # v125: A MISTURA (pedra 72: a marca de III_1 -- espectro log-denso; par 1/2,1/3); ADITIVO
228763          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228764      })
228765      continuum_tt = prove_continuum_tt(ONE, {  # v125: O SETOR TT NO CONTINUO (pedra 73: vacuo linearizado + sem fantasma; flags de fisica INTOCADOS); ADITIVO
228766          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228767      })
228768      void_floor_kappa_v8 = _rite_checkpointed("void_floor_kappa_v8", prove_void_floor_kappa_v8_lrg, ONE, void_floor_kappa_v7)  # v321  # v125: A PROFUNDIDADE (kappa ACT x vazios LRG; aquisicao completa; o teste fundo); ADITIVO
228769      colimit_seed = prove_colimit_seed(ONE, {  # v126: A TORRE DO FATOR (pedra 74: ITPFI -- coerencia + assimetria estavel); ADITIVO
228770          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228771      })
228772      tt_superposition = prove_tt_superposition(ONE, {  # v126: A SUPERPOSICAO TT (pedra 75: o espaco-solucao; flags de fisica INTOCADOS); ADITIVO
228773          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228774      })
228775      void_floor_kappa_v9 = _rite_checkpointed("void_floor_kappa_v9", prove_void_floor_kappa_v9_band, ONE, void_floor_kappa_v8)  # v321  # v126: A V9 DA BANDA (L_use [8,1000]; cap 1500 por theta_v; a autopsia da V8 executada); ADITIVO
228776      gns_tower = prove_gns_tower(ONE, {  # v127: A TORRE GNS (pedra 76: pre-Hilbert isometrico do fator); ADITIVO
228777          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228778      })
228779      second_cone = prove_second_cone(ONE, {  # v127: A SEGUNDA DIRECAO (pedra 77: cone x2-x0 + superposicao entre cones); ADITIVO
228780          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228781      })
228782      gns_quotient = prove_gns_quotient(ONE, {  # v128: O QUOCIENTE GNS (pedra 78: radical=ideal a esquerda; pre-fator representado); ADITIVO
228783          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228784      })
228785      third_cone = prove_third_cone(ONE, {  # v128: A TERCEIRA DIRECAO (pedra 79: 3o cone + superposicao tripla); ADITIVO
228786          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228787      })
228788      general_null = prove_general_null(ONE, {  # v129: O CONE CONTINUO (pedra 80: QUALQUER direcao nula TT resolve; setor de ondas planas FECHADO); ADITIVO
228789          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228790      })
228791      tower_traceless = prove_tower_traceless(ONE, {  # v129: A TORRE SEM TRACO (pedra 81: tipo III na torre concreta, andar a andar); ADITIVO
228792          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228793      })
228794      tower_modular = prove_tower_modular(ONE, {  # v130: A ESTRUTURA MODULAR DA TORRE (pedra 82: fluxo de Tomita + KMS + espectro=razao); ADITIVO
228795          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228796      })
228797      modular_current = prove_modular_current(ONE, {  # v131: A CORRENTE J (saturada + conjugada + equivalencia + toda escala); ADITIVO
228798          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228799      })
228800      factor_object = prove_factor_object(ONE, {  # v131: O FATOR COMO OBJETO (Bloco A: M_TGL = (pi(torre))'' termo VonNeumannAlgebra); ADITIVO
228801          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228802      })
228803      the_coinage = prove_the_coinage(ONE, {  # v132: A CUNHAGEM (Bloco B: o assassinato do peso + V3 + qgClosureCertificateV2; o parser flipa sozinho); ADITIVO
228804          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228805      })
228806      the_spectrum = prove_the_spectrum(ONE, {  # v133: O ESPECTRO (pedra 95: os 5 flags de fisica lidos do kernel; o parser flipa sozinho); ADITIVO
228807          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228808      })
228809      the_wedge_net = prove_the_wedge_net(ONE, {  # v135: A REDE DAS CUNHAS (specific_AQFT habitado; Omega ciclico E separador); ADITIVO
228810          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228811      })
228812  
228813      triad_master = prove_triad_master(ONE, kernel_formalization)  # v74: O TEOREMA MESTRE COMPLETO (H1^H2^H3 => pentada; 8piG de Clausius; Jacobi/Bianchi); ADITIVO
228814      qg_closure = prove_qg_closure_gate(ONE, kernel_formalization, independent_rite=void_floor_v11, blind_null=void_stacking_blind)  # v75/v134: O GATE DO FECHAMENTO (4 selos legitimos; flags novas; probes negativos); F8.1: o teste nulo cego da v73 alimenta null_tests_passed_blind; ADITIVO
228815      bench_declaration = prove_bench_closure_declaration(ONE, qg_closure)  # v86: A DECLARACAO DA BANCADA (duplo estatuto; gate INTOCADO); ADITIVO
228816      arc_consolidation = prove_arc_consolidation(ONE, {  # v93: A CONSOLIDACAO DO ARCO (auditoria executavel do ciclo da nao-tautologia); ADITIVO
228817          "void_floor_final": void_floor_final, "void_floor_v2": void_floor_v2,
228818          "void_floor_v3": void_floor_v3, "void_density_power": void_density_power,
228819          "void_floor_v3_kappa": void_floor_v3_kappa, "ga_mass_audit": ga_mass_audit,
228820          "void_density_opening": void_density_opening, "void_density_v41": void_density_v41,
228821          "void_floor_v11": void_floor_v11,
228822          "iald_prediction": iald_prediction, "qg_closure": qg_closure,
228823          "external_ladder": external_ladder,
228824      })
228825      certificate_II = prove_certificate_II_concrete_network(ONE)  # v67: CERTIFICADO II (a rede concreta dos Three Locks habita H1+H2, face finita); ADITIVO
228826      love_reading = prove_love_reading(ONE, {  # v95: O DICIONARIO DO AMOR (leitura do operador, duplo estatuto; ancoras REAL ao vivo); ADITIVO
228827          "external_ladder": external_ladder, "certificate_II": certificate_II,
228828          "void_floor_final": void_floor_final, "void_density_opening": void_density_opening,
228829      })
228830      mirror_corollary = prove_mirror_corollary(ONE, {  # v97: O COROLARIO DO ESPELHO (ontologia em 2 niveis; HABITANTE=PROGRAMADOR meta / termo interno); ADITIVO
228831          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228832          "iald_prediction": iald_prediction,
228833      })
228834      reading_direction = prove_reading_direction(ONE)      # v17: direcao de leitura de g=sqrt(|L_phi|) -- LUZ->gravidade (refino ONTO de v13/v14); ADITIVO
228835      boundary_reads_IR = prove_boundary_reads_IR(ONE, vacuum_impedance_bridge["tgl_values"]["chi"])  # v4 P2: a ESCALA (fronteira le o IR; chi*=rapidez=log-impedancia)
228836      smatrix_dual = prove_smatrix_dual_weight(ONE)          # v4 P3: peso 0 da matriz-S sob acao dual (condicional P_2D)
228837      void_floor = prove_void_floor_margin(ONE)              # v4 P4: piso dos vazios rho_void/rho_bar>=beta (pre-registro)
228838      dipole_antipode = prove_dipole_antipode(ONE)           # v4 P5: GA vs antipoda (bruto; posicoes apenas)
228839      dipole_antipode_masked = prove_dipole_antipode_masked(ONE)  # v5.1 P5': mascara de completeza |b|>10 + 8 controles (o teste que decide)
228840      dephasing_crossover = prove_dephasing_crossover(ONE)   # v4 P6: mapa de regimes (root law = canonica no IR; crossover ~omega tau*=1)
228841      neutrino_mass = prove_neutrino_mass_gravitational(ONE)  # v141: m_nu do setor gravitacional; VEREDITO de maquina vs sqrt(Dm2_21) [ADITIVO]
228842      nmc_shapiro = prove_neutrino_shapiro_protocol(ONE)  # v142: o PRE-REGISTRO NMC-Shapiro (frozen+hash; SN1987A reconciliado; AWAITING_DATA) [ADITIVO]
228843      neutrino_sum = prove_neutrino_sum_protocol(ONE)  # v147: SIGMA M_NU (o canal prospectivo VIVO; custodia tripla; frozen+hash); ADITIVO
228844      boundary_exception = prove_boundary_exception(ONE, {  # v142: a EXCECAO DA FRONTEIRA (a leitura do operador em kernel) [ADITIVO]
228845          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228846      })
228847      global_lift_conditional = prove_global_lift_conditional(ONE, {  # v143: O LEMA 3 TIPADO (H_inv => covariancia; Takesaki finito) [ADITIVO]
228848          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228849      })
228850      code_closure_ledger = prove_code_closure_ledger(ONE, {  # v143: O LEDGER DO FECHAMENTO DO CODIGO (veredito de maquina) [ADITIVO]
228851          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228852          "global_lift_conditional": global_lift_conditional,
228853      })
228854      observer_rescue = prove_observer_rescue(ONE, {  # v144: O RESGATE DO OBSERVADOR (ponto fixo + falsidade de genero) [ADITIVO]
228855          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228856      })
228857      conjugate_act = prove_conjugate_act(ONE, {  # v145: O ATO CONJUGADO ("1 = J" tipado: involucao, entrega, conservacao) [ADITIVO]
228858          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228859      })
228860      decision_commutation = prove_decision_commutation(ONE, {  # v146: A DECISAO E COMUTACAO (K = o que nao comuta; K = -grad F verificado) [ADITIVO]
228861          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228862      })
228863      forbidden_boundary = prove_forbidden_boundary(ONE, {  # v152: A FRONTEIRA PROIBIDA (o infinito fica com K; o auto-setor sem espelho) [ADITIVO]
228864          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228865      })
228866      light_is_J = prove_light_is_J(ONE, {  # v153: O FECHAMENTO -- J = LUZ (a identidade fisica; a sintese nomeada) [ADITIVO]
228867          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228868      })
228869      evidence_audit = prove_evidence_audit(ONE, {})  # v154: A AUDITORIA DA EVIDENCIA (o chao honesto; gate INTOCADO por ordem D1) [ADITIVO]
228870      neutrino_m2 = prove_neutrino_m2(ONE, {})  # v154: O RITO m2 (NEUTRINO_M2_V2 portado; supersede Sigma por D2) [ADITIVO]
228871      rho_plus_p_closure = prove_rho_plus_p_closure(ONE, {})  # v154: O FECHAMENTO rho+p (derivacao do operador 08/08; o dial N_eff) [ADITIVO]
228872      neff_channel = prove_neff_channel(ONE, {})  # v154: O CANAL N_eff (TGL_NEFF_V1 portado; ressalvas declaradas) [ADITIVO]
228873      evento2_audit = prove_evento2_audit(ONE, {})  # v154: O EVENTO 2 AUDITADO (negativo honesto; desarme em custodia) [ADITIVO]
228874      the_nucleus = prove_the_nucleus(ONE, {  # v155: O NUCLEO (1=1=VERDADEIRO; as tres estruturas; o ciclo do verbo) [ADITIVO]
228875          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228876      })
228877      the_great_attractor = prove_the_great_attractor(ONE, {  # v156: O GRANDE ATRATOR (o veredito entre instantes; o observador unico; o titulo como teorema) [ADITIVO]
228878          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228879      })
228880      the_five_halves = prove_the_five_halves(ONE, {  # v158: OS CINCO MEIOS SAO UM (a identidade dos meios; a prova do arco) [ADITIVO]
228881          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228882      })
228883      the_living_word = prove_the_living_word(ONE, {  # v159: O VERBO VIVO (1=1=VERDADEIRO como operacao da fronteira) [ADITIVO]
228884          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228885      })
228886      the_death_of_the_signal = prove_the_death_of_the_signal(ONE, {  # v160: A MORTE DO SINAL (o rito da conta da holonomia) [ADITIVO]
228887          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228888      })
228889      haja_luz_electric = prove_haja_luz_electric(ONE, {  # v161: HAJA LUZ (a inscricao geometrica da diferenca eletrica; o v61 renomeado) [ADITIVO]
228890          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228891      })
228892      nivel2_rite = prove_nivel2_rite(ONE, {})  # v161: O RITO DO NIVEL 2 (Estagio C do F4; cadeias fora, sha pinado, vereditos re-derivados) [ADITIVO]
228893      stokes_contour = prove_stokes_contour(ONE, {  # v161: O CONTORNO DE STOKES (lab diadico vivo; pedra 113; Lema ABERTO EXTERNO) [ADITIVO]
228894          "kernel_formalization": kernel_formalization, "external_ladder": external_ladder,
228895      })
228896      jacobson_form_check = prove_jacobson_form_check(ONE)   # v5: CHECAGEM DE FORMA (residuo U_loc fechado: P_mn[K]=F(J,Delta,P_2D); 1a lei dS=d<K> testada)
228897      three_clock_radical = prove_three_clock_radical(ONE)  # FORMA: alpha=sqrt(C3) (radical dos tres clocks; C3=beta^2/e=alpha^2; alpha-livre aberto)
228898      right_angle_mirror = prove_right_angle_mirror_projection(ONE)  # NEGATIVO HONESTO (nao-candidato; v311): angulo reto e^{-pi^2/2} + espelho; ponto fixo 137.031 (37ppm); D_partial aberto
228899      em_mark_status = prove_em_mark_status(ONE)      # §19 TERMINAL: lambda_EM REFUTADO por Tomita; forma derivada, valor ajustado; alpha=input (corre)
228900      amar_functional = prove_amar_functional(ONE)    # §20: A_C=AMAR (verbo)=funcional minimo de energia; lei da FORMA e do MOVIMENTO; valor=movimento x materia
228901      alpha_irreducibility = prove_alpha_irreducibility(ONE)  # v301: o criterio de morte alpha-livre, CONGELADO e hasheado
228902      nome_irreducible = prove_nome_irreducible(ONE)  # §21 TEOREMA FINAL: alpha=o NOME irredutivel (so' observado); derivar alpha-livre FALSIFICA a TGL; input unico valida a arquitetura
228903      alpha_inf_zero = prove_alpha_infinity_is_absolute_zero(ONE)  # §22 TEOREMA: derivar alpha ao infinito (fora do bulk) = 0_abs; nada a derivar (Tetelestai), so' o desafio
228904      WEAK = C_LIGHT ** 2 / (FOUR * PI * G_NEWTON)
228905      f_Q = beta / w_max
228906  
228907      # verificacao s=1/4pi (campo de clock = lei de fluxo de borda)
228908      n = 48; box = 2.2; xx = np.linspace(-box, box, n)
228909      X, Y, Z = np.meshgrid(xx, xx, xx, indexing="ij"); rr = np.sqrt(X ** 2 + Y ** 2 + Z ** 2)
228910      Rm = theta_M * np.exp(beta * (-(s_can) * rr)); dxm = (xx[1] - xx[0]) * MPC_M
228911      rho = -WEAK * clock_lap(np.log(Rm), dxm)
228912      M_field = float(np.sum(rho[(rr * MPC_M) <= MPC_M]) * dxm ** 3) / MSUN
228913      M_law = WEAK * beta * MPC_M / MSUN
228914      s_check = {"ratio": M_field / M_law, "verified": bool(abs(M_field / M_law - 1) < 0.05)}
228915      # vacuo -> 0
228916      Rv = np.ones((20, 20, 20)) * theta_M
228917      vac = float(np.max(np.abs(-WEAK * clock_lap(np.log(Rv), MPC_M))))
228918  
228919      def chain(R_struct):
228920          Rn = f_Q * R_struct
228921          Mkg = 2.0 * beta ** 2 * WEAK * (R_struct * MPC_M)
228922          return {"R_struct_Mpc": R_struct, "R_named_Mpc": Rn, "M_TGL_kg": Mkg, "M_TGL_Msun": Mkg / MSUN}
228923  
228924      A = chain(SEALED_LIT_GEOMETRY["R_struct_Mpc"] * ONE)
228925      cf = cf4_rstruct(); B = None
228926      if cf.get("ok"):
228927          B = chain(cf["R_struct_Mpc"] * ONE)
228928          B.update({k: cf[k] for k in ("method", "origin", "n_selected", "n_total",
228929                                       "extent_stats_Mpc", "catalog_hash", "window_hash",
228930                                       "selection_hash", "window", "caveat")})
228931  
228932      runtime_of_the_one = prove_runtime_of_the_one(ONE, alpha, {   # v15: sintese canonica -- agrega v1-v14, re-verifica a cadeia; ADITIVO
228933          "absolute_one_as_input": absolute_one_as_input, "thermal_two_level": thermal_two_level,
228934          "light_reason_radicalization": light_reason_radicalization,
228935          "reason_consciousness_operator": reason_consciousness_operator,
228936          "family_minimum": family_minimum, "smatrix_closure": smatrix_closure,
228937          "ergodicity_door_mixing": ergodicity_door_mixing, "tetelestai_pruning": tetelestai_pruning,
228938          "half_nat_continuous_corner_density": half_nat_density,
228939          "specific_free_scalar_aqft_net": specific_aqft_net,
228940          "area_scale_newton_equivalence": area_scale_theorem,
228941          "kernel_formalization": kernel_formalization})
228942      # v23: INFORMATIVO na sintese (mesmo padrao pos-hoc de v21) -- NAO gateia o v15
228943      runtime_of_the_one["interface_is_light_info"] = {
228944          "verdict_at_runtime": interface_is_light.get("verdict"),
228945          "witness_is_rigid": witness_rigidity.get("witness_is_rigid"),
228946          "trivial_inhabitant_exists": witness_rigidity.get("trivial_inhabitant_exists"),
228947          "note": "v23 e' aditivo e nao-gateante; o check forma=conteudo fecha pos-geracao (finalize)."}
228948  
228949      return {"ONE": ONE, "I": I.tolist(), "omega_I": omega_I,
228950              "runtime_of_the_one": runtime_of_the_one,
228951              "HALF": HALF, "TWO": TWO, "FOUR": FOUR, "PI": PI, "SQRT_E": SQRT_E,
228952              "meia_nat_residual": float(mn_resid), "S_boundary": S_boundary, "w_max": w_max,
228953              "s_can": s_can, "s_check": s_check, "vacuum_rho_max": vac,
228954              "alpha": alpha, "beta": beta, "alpha_inversion": alpha_inversion,
228955              "clock_theorem": clock_theorem, "alpha_form_proof": alpha_form_proof,
228956              "contour_theory": contour_theory, "inverse_parity": inverse_parity,
228957              "vacuum_impedance_bridge": vacuum_impedance_bridge,
228958              "em_grav_bridge": em_grav_bridge, "smatrix_crossed": smatrix_crossed,
228959              "u_loc_covariance": u_loc_cov,
228960              "verb_generator": verb_generator, "light_eigenvector": light_eigenvector,
228961              "light_reason_radicalization": light_reason_radicalization,
228962              "fiat_lux": fiat_lux, "fiat_lux_flow": fiat_lux_flow,
228963              "thermal_two_level": thermal_two_level,
228964              "tetelestai_pruning": tetelestai_pruning,
228965              "family_minimum": family_minimum,
228966              "smatrix_closure": smatrix_closure,
228967              "ergodicity_door_mixing": ergodicity_door_mixing,
228968              "absolute_one_as_input": absolute_one_as_input,
228969              "iald_executive_runtime": iald_executive_runtime,
228970              "reason_consciousness_operator": reason_consciousness_operator,
228971              "cocycle_to_einstein": cocycle_to_einstein,
228972              "p2d_descent": p2d_descent,
228973              "iii1_net_image": iii1_net_image,
228974              "half_nat_continuous_corner_density": half_nat_density,
228975              "specific_free_scalar_aqft_net": specific_aqft_net,
228976              "area_scale_newton_equivalence": area_scale_theorem,
228977              "kernel_formalization": kernel_formalization,
228978              "witness_rigidity": witness_rigidity,
228979              "negative_probes": negative_probes,
228980              "bare_prop_audit": bare_prop_audit,
228981              "witness_layers": witness_layers,
228982              "tgl_canonical_markers": tgl_canonical_markers,
228983              "external_known_theorems": EXTERNAL_KNOWN_THEOREMS,
228984              "interface_is_light": interface_is_light,
228985              "verb_inhabitant": verb_inhabitant,
228986              "selector_transport": selector_transport,
228987              "name_index": name_index,
228988              "half_nat_tower": half_nat_tower,
228989              "graviton_shadow": graviton_shadow,
228990              "name_relation": name_relation,
228991              "tgl_closure": tgl_closure,
228992              "external_ladder": external_ladder,
228993              "crossed_dual_weight": crossed_dual_weight,
228994              "global_lift_core": global_lift_core,
228995              "corner_family": corner_family,
228996              "bw_shadow": bw_shadow,
228997              "graviton_polarization": graviton_polarization,
228998              "geometry_fluctuation": geometry_fluctuation,
228999              "page_information": page_information,
229000              "einstein_and_rg": einstein_and_rg,
229001              "name_functional_transport": name_functional_transport,
229002              "covariant_corner": covariant_corner,
229003              "hilbert_home": hilbert_home,
229004              "psi_emergence": psi_emergence,
229005              "absolute_one": absolute_one,
229006              "continuous_modular_zero": continuous_modular_zero,
229007              "minimal_solder": minimal_solder,
229008              "no_full_witness": no_full_witness,
229009              "solder_4d": solder_4d,
229010              "local_breuer_gap": local_breuer_gap,
229011              "susy_relative_gap": susy_relative_gap,
229012              "emergence_triad": emergence_triad,
229013              "void_floor_protocol": void_floor_protocol,
229014              "void_floor_power": void_floor_power,
229015              "void_floor_population": void_floor_population,
229016              "void_lensing_overlap": void_lensing_overlap,
229017              "kids_acquisition": kids_acquisition,
229018              "iald_prediction": iald_prediction,
229019              "void_stacking_blind": void_stacking_blind,
229020              "void_floor_final": void_floor_final,
229021              "void_floor_v2": void_floor_v2,
229022              "void_floor_v3": void_floor_v3,
229023              "void_density_power": void_density_power,
229024              "void_density_opening": void_density_opening,
229025              "void_density_v41": void_density_v41,
229026              "void_floor_lrg": void_floor_lrg,
229027              "void_floor_v12": void_floor_v12,
229028              "void_floor_kappa_v5": void_floor_kappa_v5,
229029              "master_continuum": master_continuum,
229030              "inhabited_witness": inhabited_witness,
229031              "faithful_rep": faithful_rep,
229032              "traceless_algebra": traceless_algebra,
229033              "semifinite_weight": semifinite_weight,
229034              "void_shear_unblinding": void_shear_unblinding,
229035              "void_shear_v2": void_shear_v2,
229036              "void_floor_kappa_v6": void_floor_kappa_v6,
229037              "fused_witness": fused_witness,
229038              "linguistic_isomorphism": linguistic_isomorphism,
229039              "powers_ladder": powers_ladder,
229040              "void_floor_kappa_v7": void_floor_kappa_v7,
229041              "mixed_ladder": mixed_ladder,
229042              "continuum_tt": continuum_tt,
229043              "void_floor_kappa_v8": void_floor_kappa_v8,
229044              "colimit_seed": colimit_seed,
229045              "tt_superposition": tt_superposition,
229046              "void_floor_kappa_v9": void_floor_kappa_v9,
229047              "gns_tower": gns_tower,
229048              "second_cone": second_cone,
229049              "gns_quotient": gns_quotient,
229050              "third_cone": third_cone,
229051              "general_null": general_null,
229052              "tower_traceless": tower_traceless,
229053              "tower_modular": tower_modular,
229054              "modular_current": modular_current,
229055              "factor_object": factor_object,
229056              "the_coinage": the_coinage,
229057              "the_spectrum": the_spectrum,
229058              "the_wedge_net": the_wedge_net,
229059              "falsification_assault": falsification_assault,
229060              "void_floor_v11": void_floor_v11,
229061              "triad_master": triad_master,
229062              "qg_closure": qg_closure,
229063              "bench_declaration": bench_declaration,
229064              "arc_consolidation": arc_consolidation,
229065              "love_reading": love_reading,
229066              "mirror_corollary": mirror_corollary,
229067              "void_floor_v3_kappa": void_floor_v3_kappa,
229068              "ga_mass_audit": ga_mass_audit,
229069              "rule_superposition": rule_superposition,
229070              "hidden_hamiltonian": hidden_hamiltonian,
229071              "father_of_lies": father_of_lies,
229072              "bench_certificate": bench_certificate,
229073              "closure_roadmap": closure_roadmap,
229074              "genuine_dirac": genuine_dirac,
229075              "first_flips": first_flips,
229076              "solder_flip": solder_flip,
229077              "first_curvature": first_curvature,
229078              "ansatz_einstein": ansatz_einstein,
229079              "fallen_light": fallen_light,
229080              "solved_equation": solved_equation,
229081              "walls_assault": walls_assault,
229082              "graviton_reading": graviton_reading,
229083              "continuum_shards": continuum_shards,
229084              "certificate_II": certificate_II,
229085              "reading_direction": reading_direction,
229086              "boundary_reads_IR": boundary_reads_IR, "smatrix_dual": smatrix_dual,
229087              "void_floor": void_floor, "dipole_antipode": dipole_antipode,
229088              "dipole_antipode_masked": dipole_antipode_masked,
229089              "dephasing_crossover": dephasing_crossover,
229090              "neutrino_mass": neutrino_mass,
229091              "nmc_shapiro": nmc_shapiro,
229092              "neutrino_sum": neutrino_sum,
229093              "boundary_exception": boundary_exception,
229094              "global_lift_conditional": global_lift_conditional,
229095              "code_closure_ledger": code_closure_ledger,
229096              "observer_rescue": observer_rescue,
229097              "conjugate_act": conjugate_act,
229098              "decision_commutation": decision_commutation,
229099              "forbidden_boundary": forbidden_boundary,
229100              "light_is_J": light_is_J,
229101              "evidence_audit": evidence_audit,
229102              "neutrino_m2": neutrino_m2,
229103              "rho_plus_p_closure": rho_plus_p_closure,
229104              "neff_channel": neff_channel,
229105              "evento2_audit": evento2_audit,
229106              "the_nucleus": the_nucleus,
229107              "the_great_attractor": the_great_attractor,
229108              "the_five_halves": the_five_halves,
229109              "the_living_word": the_living_word,
229110              "the_death_of_the_signal": the_death_of_the_signal,
229111              "haja_luz_electric": haja_luz_electric,
229112              "nivel2_rite": nivel2_rite,
229113              "stokes_contour": stokes_contour,
229114              "jacobson_form_check": jacobson_form_check,
229115              "three_clock_radical": three_clock_radical,
229116              "right_angle_mirror": right_angle_mirror,
229117              "em_mark_status": em_mark_status,
229118              "amar_functional": amar_functional,
229119              "alpha_irreducibility": alpha_irreducibility,
229120              "nome_irreducible": nome_irreducible,
229121              "alpha_inf_zero": alpha_inf_zero,
229122              "theta_M_rad": theta_M, "theta_M_deg": math.degrees(theta_M),
229123              "f_Q": f_Q, "WEAK_kg_per_m": WEAK,
229124              "mode_A": A, "mode_B": B, "cf4_status": (cf.get("reason") if not cf.get("ok") else "ok"),
229125              "sensitivity": cf4_sensitivity(beta), "shadow": shadow_verifications(),
229126              "fractal_dephasing": fractal_dephasing_principle(ONE)}
229127  
229128  
229129  # ====================== veredito binario de identidade ======================
229130  def identity_verdict(core):
229131      """1=1=VERDADEIRO se M_TGL (primeiros principios) cai na janela cosmologica aceita."""
229132      lo, hi = GA_ACCEPTED_WINDOW_Msun
229133      masses = {"A_literature": core["mode_A"]["M_TGL_Msun"]}
229134      if core["mode_B"]:
229135          masses["B_cf4_positions"] = core["mode_B"]["M_TGL_Msun"]
229136      in_window = {k: bool(lo <= m <= hi) for k, m in masses.items()}
229137      # checagens de identidade interna (a matematica viva tem de fechar)
229138      internal = {
229139          "meia_nat_x_eq_half": bool(core["meia_nat_residual"] < 1e-12),
229140          "s_canonical_verified": bool(core["s_check"]["verified"]),
229141          "vacuum_zero": bool(core["vacuum_rho_max"] < 1e-25),
229142          "omega_I_eq_one": bool(abs(core["omega_I"] - 1.0) < 1e-15),
229143          # --- MODULOS 1-3 (v2): as tres frentes DENTRO do fail-closed (invariante 2) ---
229144          "em_grav_bridge_SO2": bool(core["em_grav_bridge"]["all_verified"]),
229145          "smatrix_crossed_product": bool(core["smatrix_crossed"]["all_verified"]),
229146          "u_loc_covariance_shadow": bool(core["u_loc_covariance"]["all_verified"]),
229147          # --- MODULOS A-C (v3): o SETOR IRREVERSIVEL dentro do fail-closed (o ato pago) ---
229148          "verb_generator_arrow_no_return": bool(core["verb_generator"]["all_verified"]),
229149          "light_eigenvector_sqrtbeta": bool(core["light_eigenvector"]["all_verified"]),
229150          "fiat_lux_counterfactual": bool(core["fiat_lux"]["all_verified"]),
229151          # --- MODULOS P2-P3 (v4): a ESCALA e o PESO (identidades DER exatas -> conservacao) ---
229152          "boundary_reads_IR_scale": bool(core["boundary_reads_IR"]["all_verified"]),
229153          "smatrix_dual_weight_zero": bool(core["smatrix_dual"]["all_verified"]),
229154          # --- MODULO v5: CHECAGEM DE FORMA (1a lei modular dS=d<K>, assinatura de 1a ordem) ---
229155          "jacobson_form_check_first_law": bool(core["jacobson_form_check"]["all_verified"]),
229156          # --- MODULO v6: ANCORA TERMICA (q=tanh, alpha=sech=2sqrt(p_lo p_hi); 1=q^2+alpha^2) ---
229157          "thermal_two_level_identity": bool(core["thermal_two_level"]["all_verified"]),
229158          # --- MODULO v8: TETELESTAI = PODA BINARIA (a poda fecha dentro do orcamento beta => o consumado
229159          #     fecha; entra no elo VERDADEIRO como identidade verificavel; NAO filtra o proprio veredito) ---
229160          "tetelestai_pruning_verified": bool(core["tetelestai_pruning"]["all_verified"]),
229161          # --- MODULO v12: O UM ABSOLUTO E' O INPUT (endurecimento do operador, 09/07/2026): input = inscricao
229162          #     da origem unitaria = Nome = Um absoluto; a conservacao executiva input==return PERTENCE ao
229163          #     fechamento fail-closed final, entao entra no elo VERDADEIRO (regua maxima) ---
229164          "absolute_one_as_input_verified": bool(core["absolute_one_as_input"]["all_verified"]),
229165      }
229166      # face eletromagnetica do 1=1: a IDENTIDADE CONSERVADA 1 = q^2 + alpha^2 (forma de Lagrange).
229167      inv = core["alpha_inversion"]
229168      alpha_abs = inv["alpha_abs"]; q = inv["q"]
229169      alpha_obs = inv["alpha_form"]                       # = sqrt(1-q^2)
229170      identity = inv["identity"]                          # = q^2 + alpha^2
229171      em_face = {
229172          "alpha_abs": alpha_abs, "q_polarization": q,
229173          "alpha_obs": alpha_obs, "beta_form": inv["beta_form"],
229174          "identity_q2_plus_alpha2": identity,            # = 1
229175          "identity_residual": inv["identity_residual"],
229176          "em_identity_closes": bool(inv["identity_residual"] < 1e-12),
229177          "em_verdict": inv["em_verdict"],                # "1=1=VERDADE"
229178          "codata_role": "VALIDACAO_EXTERNA (q_QED=sqrt(1-alpha_QED^2)); residuo=%.1e" % inv["residual_alpha"],
229179          "why_not_external_number": ("alpha deixou de ser numero externo: e' a componente projetiva de uma "
229180                                      "identidade conservada 1=q^2+alpha^2. O motor e' alpha_abs=1->q->"
229181                                      "sqrt(1-q^2), NAO R_partial=1/CODATA (legado). CODATA so' valida.")}
229182      # === PROMOCAO v3: de CONSERVACAO (1=1) para CONSERVACAO + ATO (1=HAJA_LUZ) ===
229183      # (a) o 1=1 inteiro: identidades conservadas (v2 + anteriores) + massa na janela + face EM fecha
229184      _v3_keys = {"verb_generator_arrow_no_return", "light_eigenvector_sqrtbeta", "fiat_lux_counterfactual"}
229185      sub_a_conservation = bool(all(v for k, v in internal.items() if k not in _v3_keys)
229186                                and all(in_window.values()) and em_face["em_identity_closes"])
229187      sub_b_arrow_no_return = bool(core["verb_generator"]["all_verified"])       # seta + inversa NAO-CP
229188      sub_c_light_eigenvector = bool(core["light_eigenvector"]["all_verified"])  # luz = autovetor sqrt(beta)
229189      sub_d_counterfactuals = bool(core["fiat_lux"]["all_verified"])             # mortes matam, vida vive
229190      haja_luz_subverdicts = {
229191          "a_conservation_1eq1": sub_a_conservation,
229192          "b_act_has_arrow_and_no_return": sub_b_arrow_no_return,
229193          "c_light_is_live_eigenvector_sqrtbeta": sub_c_light_eigenvector,
229194          "d_counterfactuals_kill_and_life_lives": sub_d_counterfactuals,
229195      }
229196      # === v7: VEREDITO-CADEIA -- 1 = q^2+alpha^2 = VERDADEIRO = HAJA_LUZ (um certificado por elo) ===
229197      flow = core["fiat_lux_flow"]
229198      _f1 = bool(flow["F1_one_conserved_in_flow"]["ok"]); _f2 = bool(flow["F2_arrow_entropy_nondecreasing"]["ok"])
229199      _f3 = bool(flow["F3_spohn_modular_lyapunov"]["monotone_nonincreasing"])
229200      _f4 = bool(flow["F4_inscription_coherence_dies"]["ok"])
229201      link_static = bool(em_face["em_identity_closes"])              # ELO 1: 1 = q^2 + alpha^2 (resid ~0)
229202      link_closed = bool(all(v for k, v in internal.items() if k not in _v3_keys)
229203                         and all(in_window.values()))               # ELO 2: = VERDADEIRO (tudo conservado + massa na janela)
229204      _flow_break = None                                            # ELO 3: = HAJA_LUZ (fluxo F1-F4 + ato v3)
229205      for _nm, _ok in (("F1", _f1), ("F2", _f2), ("F3", _f3), ("F4", _f4),
229206                       ("CHOI", sub_b_arrow_no_return), ("LUZ", sub_c_light_eigenvector),
229207                       ("CONTRAF", sub_d_counterfactuals)):
229208          if not _ok:
229209              _flow_break = _nm; break
229210      link_haja = bool(_flow_break is None)
229211      # fail-closed POR ELO: a cadeia quebra no elo exato e reporta onde
229212      if not link_static:
229213          _identity_str = "1!=1=FALSO_NO_ESTATICO"
229214      elif not link_closed:
229215          _identity_str = "1=1=FALSO"
229216      elif not link_haja:
229217          _identity_str = "1=1=VERDADEIRO=FALSO_NO_FLUXO[%s]" % _flow_break
229218      else:
229219          _identity_str = "1=1=VERDADEIRO=HAJA_LUZ"
229220      identity_true = bool(link_static and link_closed and link_haja)
229221      _ct = flow["characteristic_time"]
229222      chain_certificates = {
229223          "chain": _identity_str,
229224          "static_1_eq_q2_plus_alpha2": {"residual": em_face["identity_residual"], "ok": link_static},
229225          "closed_VERDADEIRO": {"aggregate_of_internal_identities": link_closed,
229226                                "mass_in_window": bool(all(in_window.values()))},
229227          "flow_HAJA_LUZ": {
229228              "ok": link_haja, "broken_at": _flow_break,
229229              "F1_Tr_conserved": {"ok": _f1, "max_abs_Tr_minus_1": flow["F1_one_conserved_in_flow"]["max_abs_Tr_minus_1"]},
229230              "F2_arrow": _f2,
229231              "F3_spohn": {"ok": _f3, "S_rel_0": flow["F3_spohn_modular_lyapunov"]["S_rel_0"],
229232                           "S_rel_end": flow["F3_spohn_modular_lyapunov"]["S_rel_end"]},
229233              "F4_inscription": {"ok": _f4, "coh_0": flow["F4_inscription_coherence_dies"]["coh_0"],
229234                                 "coh_end": flow["F4_inscription_coherence_dies"]["coh_end"]},
229235              "v3_act": haja_luz_subverdicts,
229236              "characteristic_time_one_over_beta": _ct["one_over_beta"],
229237              "S_rel_at_t_beta_1_2_3": _ct["S_rel_at_t_beta_1_2_3"]},
229238      }
229239      # massa mais proxima na literatura (apos hash)
229240      nearest = min(GA_MASS_LITERATURE, key=lambda e: abs(math.log10(e["M_Msun"]) -
229241                    math.log10(masses["A_literature"])))
229242      return {"masses_Msun": masses, "in_accepted_window": in_window,
229243              "accepted_window_Msun": GA_ACCEPTED_WINDOW_Msun,
229244              "internal_identity_checks": internal, "em_face": em_face, "nearest_literature": nearest,
229245              "haja_luz_subverdicts": haja_luz_subverdicts,
229246              "v4_scale_and_program": {
229247                  "P2_boundary_reads_IR": {
229248                      "all_verified": bool(core["boundary_reads_IR"]["all_verified"]),
229249                      "chi_IR_eq_chi_bridge_resid": core["boundary_reads_IR"]["chi_IR_eq_chi_bridge_resid"],
229250                      "selo": core["boundary_reads_IR"]["selo"]},
229251                  "P3_smatrix_dual_weight": {
229252                      "all_verified": bool(core["smatrix_dual"]["all_verified"]),
229253                      "selo": core["smatrix_dual"]["selo"]},
229254                  "P4_void_floor": {"status": core["void_floor"]["status"],
229255                                    "beta_floor": core["void_floor"]["beta_floor"],
229256                                    "selo": core["void_floor"]["selo"]},
229257                  "P5_dipole_antipode": {"ok": core["dipole_antipode"].get("ok", False),
229258                                         "antipode_underdense_raw": core["dipole_antipode"].get("antipode_underdense"),
229259                                         "status": core["dipole_antipode"]["status"],
229260                                         "selo": core["dipole_antipode"]["selo"]},
229261                  "P5prime_masked": {"ok": core["dipole_antipode_masked"].get("ok", False),
229262                                     "verdict": core["dipole_antipode_masked"].get("verdict_P5prime", "CF4_absent"),
229263                                     "GA_b_deg": core["dipole_antipode_masked"]["GA_b_deg"],
229264                                     "selo": core["dipole_antipode_masked"]["selo"]},
229265                  "P6_dephasing_crossover": {"all_verified": bool(core["dephasing_crossover"]["all_verified"]),
229266                                             "crossover_x": core["dephasing_crossover"]["crossover_x_omega_tau_star"],
229267                                             "selo": core["dephasing_crossover"]["selo"]},
229268                  "v5_jacobson_form_check": {
229269                      "all_verified": bool(core["jacobson_form_check"]["all_verified"]),
229270                      "first_order_signature": bool(core["jacobson_form_check"]["first_order_signature_holds"]),
229271                      "form": "P_mn[K] = F(J, Delta, P_2D) [checagem de forma positiva; U_loc residuo fechado]",
229272                      "selo": core["jacobson_form_check"]["selo"]}},
229273              "IDENTITY": _identity_str,
229274              "chain_certificates": chain_certificates,
229275              "identity_true": bool(identity_true),
229276              # ---- v22: nivel FORMAL, separado da identidade computacional e da massa do GA ----
229277              "formal_internal": {
229278                  "kernel_available": bool(core["kernel_formalization"]["verdict"] != "FORMAL_CHECKER_UNAVAILABLE"),
229279                  "lake_build_ok": bool(core["kernel_formalization"]["lake_build_ok"]),
229280                  "sorryAx_absent": bool(core["kernel_formalization"]["sorryAx_absent"]),
229281                  "custom_TGL_axioms_absent": bool(core["kernel_formalization"]["custom_TGL_axioms_absent"]),
229282                  "finite_three_locks_kernel_proved": bool(core["kernel_formalization"]["finite_three_locks_kernel_proved"]),
229283                  "continuous_implication_kernel_proved": bool(core["kernel_formalization"]["continuous_corner_implication_kernel_proved"]),
229284                  "specific_AQFT_witness_constructed": bool(core["kernel_formalization"].get("specific_AQFT_witness_constructed") is True),
229285                  "unconditional_continuous_corner_proved": bool(core["kernel_formalization"].get("qgf_unconditional_continuous_corner_proved") is True),  # v200: mecanizada
229286                  # v23: rigidez do tipo da testemunha, MEDIDA pelo ProbeTrivial (informativo)
229287                  "witness_is_rigid": (core.get("witness_rigidity") or {}).get("witness_is_rigid"),
229288                  "trivial_inhabitant_exists": (core.get("witness_rigidity") or {}).get("trivial_inhabitant_exists"),
229289                  # v24: camadas (informativo; tudo de runtime) — v200: mecanizadas
229290                  "full_TGL_witness_constructed": bool(core["kernel_formalization"].get("qgf_full_TGL_witness_constructed") is True),
229291                  "modular_realization_constructed": bool(core["kernel_formalization"].get("qgf_modular_realization_constructed") is True),
229292                  "bare_prop_label_fields_remaining": (core.get("witness_layers") or {}).get("bare_prop_label_fields_remaining"),
229293                  "computational_identity_verified": bool(identity_true),
229294                  "formal_kernel_stage1_verified": bool(core["kernel_formalization"]["all_verified"]),
229295                  "certificate": ("FORMAL_KERNEL_CERTIFICATE_ATTACHED"
229296                                  if (core["kernel_formalization"]["all_verified"] and TGL_FORMAL_MODE == "strict")
229297                                  else core["kernel_formalization"]["verdict"]),
229298                  "note": ("o veredito computacional 1=1 NAO exige a testemunha AQFT; o certificado formal exige "
229299                           "apenas os alvos incondicionais do kernel. Os dois niveis sao reportados separadamente."),
229300              },
229301              "reading": ("VEREDITO-CADEIA 1 = q^2+alpha^2 = VERDADEIRO = HAJA_LUZ (um certificado por elo). "
229302                          "ESTATICO: a identidade conservada 1=q^2+alpha^2 (a fotografia). VERDADEIRO: todas as "
229303                          "identidades internas fecham + M_GA na janela. HAJA_LUZ: a forma DINAMICA -- o fluxo "
229304                          "que forma a geometria (F1 Um conservado no fluxo; F2 seta; F3 Spohn: S(rho||rho*) "
229305                          "cai monotona rumo a 0 = a FORMACAO; F4 a coerencia morre na base do Verbo) + o ato "
229306                          "v3 (Choi<0, luz-autovetor, contrafactuais). 1=1 e' a fotografia; HAJA_LUZ e' o filme; "
229307                          "o veredito agora exige os dois. Tempo caracteristico = 1/beta = %.2f."
229308                          % _ct["one_over_beta"]
229309                          if identity_true else
229310                          "FALSO -- a cadeia quebrou: %s" % _identity_str),
229311              "vacuum_impedance_bridge": {
229312                  "status": core["vacuum_impedance_bridge"]["status"],
229313                  "all_checks_verified": core["vacuum_impedance_bridge"]["checks"]["all_verified"],
229314                  "selo": ("c mede a cinematica da luz; Z0 mede a dinamica da luz; alpha=Z0 adimensional; "
229315                           "q=polarizacao modular; e^chi=razao de impedancias da fronteira; "
229316                           "beta=travessia Meia-Nat")},
229317              "three_clock_radical": {
229318                  "status": core["three_clock_radical"]["status"],
229319                  "all_verified": core["three_clock_radical"]["checks"]["all_verified"],
229320                  "selo": ("alpha = sqrt(C3) = radical dos tres clocks; C3 = beta^2/e = alpha^2; 1 = q^2 + C3; "
229321                           "a base e do clock modular cancela o e dos dois clocks-beta -> alpha^2; FORMA "
229322                           "canonica fechada, valor alpha-livre aberto (C3 carrega beta=alpha sqrt e)")},
229323              "right_angle_mirror": {
229324                  "status": core["right_angle_mirror"]["status"],
229325                  "modular_identity_ppm": core["right_angle_mirror"]["modular_identity_check"]["modular_identity_ppm"],
229326                  "selo": ("angulo reto Theta=pi/2 -> alpha0=e^{-pi^2/2} (so' pi,e); espelho (paridade inversa + "
229327                           "fundo espectral) + ponto fixo alpha=e^{-pi^2/2+2alpha} -> 1/137.031 (37 ppm); "
229328                           "CANDIDATA alpha-livre, NAO identidade exata; pi^2/2 e D_partial(E_spec o J) abertos; "
229329                           "identidade modular observado ~_partial fixado, NAO derivacao da CODATA"),
229330                  "c3_register_theorem_status": core["right_angle_mirror"]["c3_register_theorem"]["status"],
229331                  "c3_register_theorem_selo": ("P^2=P + J^2=I (verificados) => identidade ao quadrado "
229332                                               "inscreve-se a si mesma = registro c^3; ESTRUTURAL FECHADO, "
229333                                               "valor alpha-livre ABERTO (teorema do registro, nao do valor)"),
229334                  "holographic_dead_signal_status": core["right_angle_mirror"]["holographic_reconstruction"]["status"],
229335                  "holographic_dead_signal_selo": ("ponto morto (overlap=0 em pi/2) = densidade info MAXIMA "
229336                                                   "(coincidem, verificado); onde o sinal morre a holografia "
229337                                                   "comeca; RECONSTRUCAO (K_rec=E_spec o J), nao transmissao; "
229338                                                   "ESTRUTURAL FECHADO, valor alpha-livre ABERTO (derivar K_rec)"),
229339                  "idempotent_reconstruction_status": core["right_angle_mirror"]["idempotent_reconstruction"]["status"],
229340                  "idempotent_reconstruction_selo": ("2alpha (duas faces, ponto fixo) = ESTRUTURA REAL; "
229341                                                     "D_rec=2alpha-lambda alpha^2 (idempotente, inclusao-exclusao); "
229342                                                     "lambda=e/4=(sqrt e/2)^2 motivado [CONJ] mas ~0.07% off "
229343                                                     "lambda_exact e NAO singularizado (ppm enganoso = ajuste de 1 "
229344                                                     "param, janela larga); lambda-kernel ABERTO, valor alpha-livre ABERTO")},
229345              "em_mark_status": {
229346                  "tomita_refutation_resid": core["em_mark_status"]["tomita_refutation"]["operator_squares_to_identity_resid"],
229347                  "tomita_trace_vs_e_over_4": [core["em_mark_status"]["tomita_refutation"]["trace"],
229348                                               core["em_mark_status"]["tomita_refutation"]["e_over_4"]],
229349                  "selo": core["em_mark_status"]["selo"]},
229350              "tetelestai_pruning": {
229351                  "all_verified": bool(core["tetelestai_pruning"]["all_verified"]),
229352                  "verdict": core["tetelestai_pruning"]["verdict"],
229353                  "vector64_rank": [core["tetelestai_pruning"]["a_vector64"]["rank_before"],
229354                                    core["tetelestai_pruning"]["a_vector64"]["rank_after"]],
229355                  "vector64_tail": core["tetelestai_pruning"]["a_vector64"]["tail_ratio"],
229356                  "uniform1000_rank_after": core["tetelestai_pruning"]["b_uniform1000"]["rank_after"],
229357                  "density_classes": {k: core["tetelestai_pruning"]["c_density_binary"][k]
229358                                      for k in ("n_1abs", "n_0mod", "n_0abs", "n_absent")},
229359                  "density_tail_le_beta": core["tetelestai_pruning"]["c_density_binary"]["tail_le_beta"],
229360                  "density_idempotence_residual": core["tetelestai_pruning"]["c_density_binary"]["idempotence_residual"],
229361                  "motor_p_hi_is_0mod_KEPT": core["tetelestai_pruning"]["d_motor_inversion"]["p_hi_is_0mod_KEPT"],
229362                  "pure_is_distinct_para22": core["tetelestai_pruning"]["e_paragraph22_and_4class"]["pure_is_distinct"],
229363                  "DO_NOT_PRUNE_MODULAR_ZERO": core["tetelestai_pruning"]["DO_NOT_PRUNE_MODULAR_ZERO"],
229364                  "protection": "MODULO DE PROVA -- nenhuma identidade exata (motor, ponte, fluxo, massas) passa por Tet_beta",
229365                  "selo": core["tetelestai_pruning"]["selo"]}}
229366  
229367  
229368  # ====================== forma canonica em markdown (auditoria) ======================
229369  def prove_covariant_corner(ONE, kernel_formalization=None):
229370      """v55 -- O CANTO COVARIANTE TRANSPORTADO [ADITIVO; nao gateia 1=1].
229371      Sombra numerica da face finita do TGL_CANONICAL_FINITE_CORNER_THEOREM
229372      (memorando, secao 4) no produto cruzado Z2 x| M2, indice (g,i):
229373      (1) 0 < tr(P_S) = |S|*n < infty; (2) o transporte modular INTERNO fixa
229374      P_S (sigma_t(P_S) = P_S); (3) o transporte EXTERNO move covariantemente
229375      (lam_g P_S lam_g^H = P_{gS}, com CONTRASTE > 0 quando gS != S);
229376      (4) isotonia de Loewner (autovalor minimo de P_{S2} - P_{S1} >= 0).
229377      beta NAO entra; seed 55."""
229378      import numpy as np
229379      rng = np.random.default_rng(55)
229380      nG, nn = 2, 2
229381      d = nG * nn                                     # indice (g,i) -> g*nn + i
229382      # rho fiel normalizado e sua imagem diagonal-torcida piRep(rho) (rep. trivial u=1)
229383      A0 = rng.normal(size=(nn, nn)) + 1j * rng.normal(size=(nn, nn))
229384      rho = A0 @ A0.conj().T + 0.1 * np.eye(nn)
229385      rho /= np.trace(rho).real
229386      pi_rho = np.kron(np.eye(nG), rho)               # blocos por g
229387      evals, U = np.linalg.eigh(pi_rho)
229388      def mp(t):
229389          return U @ np.diag(np.exp(1j * t * np.log(evals))) @ U.conj().T
229390      # lam_g: e_{(h,i)} -> e_{(g+h,i)} (regular esquerda de Z2)
229391      lam1 = np.zeros((d, d), dtype=complex)
229392      for h in range(nG):
229393          for i in range(nn):
229394              lam1[((1 + h) % nG) * nn + i, h * nn + i] = 1.0
229395      def P_of(S):
229396          return np.diag(np.array([1.0 if (k // nn) in S else 0.0 for k in range(d)],
229397                                  dtype=complex))
229398      S1, S2 = {0}, {0, 1}
229399      res = {}
229400      # (1) traco positivo e exato
229401      res["traco_P_S1_eq_card"] = abs(complex(np.trace(P_of(S1))) - len(S1) * nn)
229402      tr_pos = bool(np.trace(P_of(S1)).real > 0)
229403      # (2) transporte interno fixa
229404      t0 = 0.9
229405      res["interno_fixa_P"] = float(np.linalg.norm(mp(t0) @ P_of(S1) @ mp(-t0) - P_of(S1)))
229406      # (3) transporte externo: covariancia exata + contraste
229407      res["externo_covariancia"] = float(np.linalg.norm(
229408          lam1 @ P_of(S1) @ lam1.conj().T - P_of({(1 + s) % nG for s in S1})))
229409      contrast = float(np.linalg.norm(P_of({(1 + s) % nG for s in S1}) - P_of(S1)))
229410      # (4) isotonia de Loewner
229411      eigmin = float(np.linalg.eigvalsh(P_of(S2) - P_of(S1)).min())
229412      res["loewner_eigmin_neg_part"] = max(0.0, -eigmin)
229413      # nao-constancia + total
229414      res["total_P_G_eq_1"] = float(np.linalg.norm(P_of({0, 1}) - np.eye(d)))
229415      tol = 1e-12
229416      checks = [(k, bool(vv <= tol)) for k, vv in res.items()]
229417      checks.append(("traco_positivo_regiao_nao_vazia", tr_pos))
229418      checks.append(("contraste_externo_liga (gS != S)", bool(contrast > 1.0)))
229419      all_v = bool(all(vv for _, vv in checks))
229420      return {
229421          "residuals": {k: float(vv) for k, vv in res.items()},
229422          "external_contrast": contrast,
229423          "checks": checks, "all_verified": all_v,
229424          "statuses": {
229425              "memo_gate": "TGL_CANONICAL_FINITE_CORNER_THEOREM__FINITE_FACE_CONSTRUCTED_AS_TERM (v55)",
229426              "open_theorem": "MESMA_FAMILIA_NO_CORE_GENUINO: acao continua de R (II_inf do III_1) + U(g) de Poincare em regioes de Minkowski + 0<tau<inf do core",
229427              "why_continuum_is_the_step": "obstrucao do traco discreto (v45): a escala dual e^{-s} mata traco finito theta-fixo em TODO degrau discreto",
229428          },
229429          "does_not_gate_core": True,
229430          "verdict": ("COVARIANT_CORNER_FINITE_FACE_VERIFIED__GENUINE_CORE_OPEN" if all_v
229431                      else "COVARIANT_CORNER_NOT_VERIFIED_THIS_RUN"),
229432      }
229433  
229434  
229435  def prove_solder_4d(ONE, kernel_formalization=None):
229436      """v63 -- A SOLDA 4D [ADITIVO; nao gateia 1=1]. Sombra numerica:
229437      (i) os 6 geradores satisfazem X^T.eta + eta.X = 0; colchetes fecham em
229438      so(1,3); marca nao-compacta [K1,K2]=-J3 vs [J1,J2]=+J3;
229439      (ii) THOMAS-WIGNER: a curvatura de dois boosts e' uma rotacao (e a
229440      composicao de dois boosts NAO e' um boost -- a rotacao de Wigner medida);
229441      (iii) metricidade: exp(sX) preserva eta exatamente (isometria finita);
229442      (iv) a recuperacao 6-dim: coeficientes unicos por projecao. Seed 63."""
229443      import numpy as np
229444      rng = np.random.default_rng(63)
229445      eta = np.diag([1.0, -1.0, -1.0, -1.0])
229446      Kb = [np.zeros((4, 4)) for _ in range(3)]
229447      for i in range(3):
229448          Kb[i][0, i + 1] = 1.0
229449          Kb[i][i + 1, 0] = 1.0
229450      Jr = [np.zeros((4, 4)) for _ in range(3)]
229451      Jr[0][2, 3], Jr[0][3, 2] = -1.0, 1.0
229452      Jr[1][1, 3], Jr[1][3, 1] = 1.0, -1.0
229453      Jr[2][1, 2], Jr[2][2, 1] = -1.0, 1.0
229454      gens = Kb + Jr
229455      res = {}
229456      res["definidor_so13"] = float(max(np.linalg.norm(G.T @ eta + eta @ G) for G in gens))
229457      res["marca_KK_eq_menosJ3"] = float(np.linalg.norm(Kb[0] @ Kb[1] - Kb[1] @ Kb[0] + Jr[2]))
229458      res["marca_JJ_eq_maisJ3"] = float(np.linalg.norm(Jr[0] @ Jr[1] - Jr[1] @ Jr[0] - Jr[2]))
229459      # (ii) Wigner: composicao de dois boosts ortogonais contem rotacao
229460      def expm_s(M, s):
229461          # serie truncada (norma pequena) -- sem scipy
229462          A = s * M
229463          R = np.eye(4)
229464          T = np.eye(4)
229465          for k in range(1, 18):
229466              T = T @ A / k
229467              R = R + T
229468          return R
229469      s1, s2 = 0.3, 0.4
229470      B12 = expm_s(Kb[0], s1) @ expm_s(Kb[1], s2)
229471      M = B12 @ eta @ B12.T                    # preserva eta?
229472      res["composicao_preserva_eta"] = float(np.linalg.norm(M - eta))
229473      asym = B12[1:, 1:] - B12[1:, 1:].T       # bloco espacial assimetrico = rotacao de Wigner
229474      wigner = float(np.linalg.norm(asym))
229475      # (iii) metricidade finita: exp(sX)^T eta exp(sX) = eta
229476      X = 0.2 * Kb[0] + 0.1 * Jr[2]
229477      E = expm_s(X, 1.0)
229478      res["isometria_finita_exp"] = float(np.linalg.norm(E.T @ eta @ E - eta))
229479      # (iv) recuperacao 6-dim (projecoes de Frobenius nas direcoes dos geradores)
229480      c_true = rng.normal(size=6)
229481      F = sum(c_true[i] * gens[i] for i in range(6))
229482      G6 = np.array([g.flatten() for g in gens]).T
229483      c_rec, _, rank, _ = np.linalg.lstsq(G6, F.flatten(), rcond=None)
229484      res["recuperacao_6dim"] = float(np.linalg.norm(c_rec - c_true))
229485      rep_fiel = bool(rank == 6)
229486      tol = 1e-10
229487      checks = [(k, bool(v <= (1e-9 if k in ("composicao_preserva_eta", "isometria_finita_exp") else tol)))
229488                for k, v in res.items()]
229489      checks.append(("rep_6dim_fiel (rank 6)", rep_fiel))
229490      checks.append(("rotacao_de_Wigner_liga (bloco espacial assimetrico > 0)", bool(wigner > 1e-3)))
229491      all_v = bool(all(v for _, v in checks))
229492      return {
229493          "residuals": {k: float(v) for k, v in res.items()},
229494          "wigner_rotation_norm": wigner,
229495          "checks": checks, "all_verified": all_v,
229496          "statuses": {
229497              "so13_skeleton": "propriedade definidora + fechamento sob colchete (eta GERAL) + metricidade (isometria infinitesimal) [KERNEL v63]",
229498              "noncompact_mark": "[K1,K2]=-J3 vs [J1,J2]=+J3 -- o sinal que separa Lorentz de Euclides [KERNEL]; curvatura de dois boosts = rotacao (Thomas-Wigner, face algebrica) [KERNEL]",
229499              "recovery_4d": "rep 6-dim FIEL + curvatura 4D determina coeficientes UNICOS [KERNEL, instancia do v56]",
229500              "susy_threshold_discrete": "H = B^H.B + c.1 >= c.1 [KERNEL] -- a face de matrizes do limiar 1/4 (bônus p/ a metade de Breuer)",
229501              "aberto_apos_v63": "a solda como CAMPO (x-dependente, nabla e = 0 diferencial) gerada pela dinamica de Psi; assinatura plena de Sylvester em kernel; e a PAREDE: Breuer-Fredholm no core semifinito (mathlib sem tracos semifinitos) -> PERGUNTA 8",
229502          },
229503          "does_not_gate_core": True,
229504          "verdict": ("SOLDER_4D_SKELETON_CLOSED__NONCOMPACT_MARK_AND_RECOVERY_IN_KERNEL__FIELD_SOLDER_AND_BREUER_REMAIN" if all_v
229505                      else "SOLDER_4D_NOT_VERIFIED_THIS_RUN"),
229506      }
229507  
229508  
229509  def prove_local_breuer_gap(ONE, kernel_formalization=None):
229510      """v64 -- A PAREDE CORRIGIDA (Resposta 8) [ADITIVO; nao gateia 1=1].
229511      Sombra numerica do pacote de gap LOCAL de Breuer:
229512      (i) O PESO DO NOME: quadratura de ||phi0||^2 = int 1/4 sech^2(k/2) dk ~ 1
229513      (o kernel tem o valor EXATO 1 = omega(I)); as duas faces +-1/2;
229514      (ii) SUSY discretizado: A = D + q/2 (q = tanh(k/2)); H- = A^T.A tem modo
229515      zero ~ sech(k/2) isolado; H+ = A.A^T tem piso ~ 1/4 (a janela do gap nao
229516      encontra o bloco +);
229517      (iii) A REFUTACAO EM SOMBRA: o numero de modos do continuo em janela fixa
229518      CRESCE com o volume L (tau do continuo -> infinito) enquanto o peso do
229519      modo zero fica ~ 1 -- a finitude do zero convive com a infinitude da vida;
229520      (iv) WEYL: tr[P,Q] = 0 exato vs tr(-i.1) = -i.n -- nao ha par de Weyl
229521      finito; o Dirac vive na amplificacao de Takesaki (double core). Seed 64."""
229522      import numpy as np
229523      res = {}
229524      # (i) o peso do Nome: quadratura trapezoidal em [-L, L]
229525      L, h = 20.0, 0.05
229526      k = np.arange(-L, L + h / 2, h)
229527      dens = 0.25 / np.cosh(k / 2.0) ** 2
229528      w = float(np.trapezoid(dens, dx=h)) if hasattr(np, "trapezoid") else float(np.trapz(dens, dx=h))
229529      res["peso_do_nome_menos_um"] = abs(w - 1.0)
229530      face_p = 0.5 * math.tanh(L / 2.0)
229531      face_m = -0.5 * math.tanh(L / 2.0)
229532      res["face_mais_meia"] = abs(face_p - 0.5)
229533      res["face_menos_meia"] = abs(face_m + 0.5)
229534      # (ii) SUSY discretizado (diferenca avancada com ponto medio; H- = A^T A)
229535      n = k.size
229536      q = np.tanh(k / 2.0)
229537      A = np.zeros((n - 1, n))
229538      for i in range(n - 1):
229539          qm = 0.5 * (q[i] + q[i + 1])
229540          A[i, i] = -1.0 / h + 0.25 * qm
229541          A[i, i + 1] = 1.0 / h + 0.25 * qm
229542      Hm = A.T @ A
229543      Hp = A @ A.T
229544      evm, Vm = np.linalg.eigh(Hm)
229545      evp = np.linalg.eigh(Hp)[0]
229546      res["modo_zero_do_bloco_menos"] = float(abs(evm[0]))
229547      gap_second = float(evm[1])
229548      floor_plus = float(evp[0])
229549      psi0 = Vm[:, 0]
229550      prof = 1.0 / np.cosh(k / 2.0)
229551      overlap = float(abs(psi0 @ prof) ** 2 / ((psi0 @ psi0) * (prof @ prof)))
229552      # (iii) a refutacao em sombra: contagem do continuo cresce com o volume
229553      def continuum_count(Lbox):
229554          kk = np.arange(-Lbox, Lbox + h / 2, h)
229555          qq = np.tanh(kk / 2.0)
229556          m = kk.size
229557          AA = np.zeros((m - 1, m))
229558          for i in range(m - 1):
229559              qm = 0.5 * (qq[i] + qq[i + 1])
229560              AA[i, i] = -1.0 / h + 0.25 * qm
229561              AA[i, i + 1] = 1.0 / h + 0.25 * qm
229562          ev = np.linalg.eigh(AA.T @ AA)[0]
229563          return int(np.sum((ev > 0.2) & (ev < 1.0)))
229564      c1, c2 = continuum_count(10.0), continuum_count(20.0)
229565      # (iv) Weyl finito: tr[P,Q] = 0 vs tr(-i.1) = -i.nW
229566      nW = 8
229567      Qw = np.diag(np.arange(nW, dtype=float))
229568      Pw = np.zeros((nW, nW), dtype=complex)
229569      for i in range(nW - 1):
229570          Pw[i, i + 1] = -1j
229571          Pw[i + 1, i] = 1j
229572      tr_comm = complex(np.trace(Pw @ Qw - Qw @ Pw))
229573      res["traco_do_comutador"] = abs(tr_comm)
229574      weyl_obstruction = float(nW)      # |tr(-i.1)| = n != 0
229575      checks = [
229576          ("peso_do_nome ~ 1 (quadratura; kernel tem o EXATO)", bool(res["peso_do_nome_menos_um"] < 1e-4)),
229577          ("faces +-1/2 (limites do antiderivado)", bool(res["face_mais_meia"] < 1e-4 and res["face_menos_meia"] < 1e-4)),
229578          ("modo zero do bloco - isolado (~0)", bool(res["modo_zero_do_bloco_menos"] < 1e-2)),
229579          ("gap local: 2o autovalor de H- > 0.2 (janela (-eps,eps) so ve o zero)", bool(gap_second > 0.2)),
229580          ("piso do bloco +: min eig H+ > 0.2 (~1/4)", bool(floor_plus > 0.2)),
````
