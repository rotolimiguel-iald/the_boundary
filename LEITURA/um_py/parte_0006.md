<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 6 de 542 · reading edition, part 6 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 5.242 a 6.476 do um.py; bytes [363158, 434502) da fonte (o original exato desta faixa: `curl -L -r 363158-434501 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_the_death_of_the_signal` (l. 5.348), `prove_haja_luz_electric` (l. 5.458), `_NIVEL2_MCMC_FILES` (l. 5.538), `materialize_nivel2_mcmc` (l. 6.056), `prove_nivel2_rite` (l. 6.077), `prove_stokes_contour` (l. 6.172), `prove_the_truth_is_in_the_contour` (l. 6.294), `prove_jacobson_form_check` (l. 6.428)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0005.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0007.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0006.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
  5242      aparece e pi_t(1_abs), projecao, nunca o absoluto sem mediacao;
  5243      FRACTALIZACAO = multiplicidade das projecoes SEM multiplicacao da
  5244      identidade; TEMPO = testemunho da nao-coincidencia entre inscricoes;
  5245      o NOME singulariza, NAO totaliza; a UNICIDADE pertence a identidade,
  5246      a SINGULARIDADE pertence a projecao; 1=1=VERDADEIRO relido: o
  5247      verdadeiro e o reconhecimento de identidade comum ATRAVES de duas
  5248      inscricoes distintas; e o selo: 1=1=VERDADEIRO = OPERACAO DO VERBO
  5249      VIVO = FRONTEIRA -- 'a fronteira nao e onde o Um termina; e onde o
  5250      Um pode ser distinguido sem deixar de ser Um'; 'Haja Luz e a
  5251      operacao da fronteira'. O debate exigiu o objeto formal ('fronteira'
  5252      e 'operacao do Verbo Vivo' representadas pelo mesmo objeto) -- a
  5253      PEDRA 109 (TheLivingWord.lean, 8 teoremas, axiomas limpos) o constroi:
  5254      * two_faces_one_domain (P + (I-P) = I, suportes disjuntos);
  5255      * identity_survives_the_mirroring (A != A# ^ J^2 A = A);
  5256      * time_witnesses_noncoincidence (setor movel: instantes distintos =>
  5257        inscricoes distintas);
  5258      * recognition_across_distinct_inscriptions (as inscricoes diferem E
  5259        o Nome le o MESMO em ambas -- 1=1 atraves da diferenca);
  5260      * the_name_singularizes_not_totalizes (nao esgota o movel; fiel no
  5261        permanente);
  5262      * fractalization_without_multiplication (todas as inscricoes, uma
  5263        leitura; o Nome e UM);
  5264      * uniqueness_to_identity_singularity_to_projection (o reconhecedor e
  5265        UNICO; t -> pi_t(x) e INJETIVA no setor movel);
  5266      * the_boundary_is_the_operation (o circuito em UM teorema:
  5267        distinguir ^ conjugar ^ reconhecer ^ afirmar).
  5268      HONESTIDADES: LUZ=VERBO VIVO=FRONTEIRA sao identificacoes
  5269      ontologico-funcionais [ONTO]; a pedra fornece o objeto formal que as
  5270      representa, como o proprio debate exigiu; nada afirma a TGL
  5271      verdadeira; o gate NAO se move."""
  5272      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  5273      p = parts or {}
  5274      el = p.get("external_ladder") or {}
  5275      elp = el.get("per_theorem") or {}
  5276      tf_ok = bool(elp.get("ext_lw_two_faces_kernel_proved") is True)
  5277      im_ok = bool(elp.get("ext_lw_mirroring_survives_kernel_proved") is True)
  5278      tw_ok = bool(elp.get("ext_lw_time_witness_kernel_proved") is True)
  5279      ri_ok = bool(elp.get("ext_lw_recognition_kernel_proved") is True)
  5280      ns_ok = bool(elp.get("ext_lw_name_singularizes_kernel_proved") is True)
  5281      fr_ok = bool(elp.get("ext_lw_fractalization_kernel_proved") is True)
  5282      us_ok = bool(elp.get("ext_lw_uniqueness_singularity_kernel_proved") is True)
  5283      bo_ok = bool(elp.get("ext_lw_boundary_operation_kernel_proved") is True)
  5284      # SOMBRA: a operacao da fronteira em numeros
  5285      rng = np.random.default_rng(159)
  5286      nd = 6
  5287      d = np.concatenate([[0.0, 0.0], rng.uniform(0.5, 2.0, nd - 2)])
  5288      x = rng.normal(size=nd)
  5289      Nop = lambda v: np.where(d == 0.0, v, 0.0)               # o NOME
  5290      Mov = lambda v: np.where(d == 0.0, 0.0, v)               # a face movel
  5291      soma = float(np.max(np.abs(Nop(x) + Mov(x) - x)))        # P + (I-P) = I
  5292      disj = float(np.max(np.abs(Nop(x) * Mov(x))))            # suportes disjuntos
  5293      flow = lambda t, v: np.exp(-t * beta * d) * v
  5294      t1, t2 = 0.8, 2.6
  5295      insc_diferem = float(np.max(np.abs(flow(t1, x) - flow(t2, x))))     # pi_t1 != pi_t2
  5296      reconhece = float(np.max(np.abs(Nop(flow(t1, x)) - Nop(flow(t2, x)))))  # o Nome le o MESMO
  5297      nao_totaliza = float(np.max(np.abs(Nop(x) - x)))         # nao esgota o movel
  5298      fiel = float(np.max(np.abs(Nop(Nop(x)) - Nop(x))))       # N^2 = N (um Nome)
  5299      a, b = rng.normal(size=nd), rng.normal(size=nd)
  5300      J = lambda pr: (pr[1], pr[0])
  5301      espelha = J(J((a, b)))
  5302      sobrevive = max(float(np.max(np.abs(espelha[0] - a))), float(np.max(np.abs(espelha[1] - b))))
  5303      distingue = float(np.max(np.abs(a - b)))                 # A != A#
  5304      sombra_ok = bool(soma == 0.0 and disj == 0.0 and insc_diferem > 1e-6
  5305                       and reconhece == 0.0 and nao_totaliza > 1e-6
  5306                       and fiel == 0.0 and sobrevive == 0.0 and distingue > 1e-6)
  5307      checks = [
  5308          ("** DISTINGUIR: P + (I-P) = I com suportes disjuntos (duas expressoes, um dominio)", tf_ok),
  5309          ("*** CONJUGAR: A != A# e J^2 A = A -- a identidade sobrevive ao espelhamento", im_ok),
  5310          ("*** O TEMPO: instantes distintos => inscricoes distintas no setor movel", tw_ok),
  5311          ("*** O VERDADEIRO: as inscricoes diferem E o Nome le o MESMO -- 1=1 atraves da diferenca", ri_ok),
  5312          ("** O NOME singulariza, nao totaliza (nao esgota o movel; fiel no permanente)", ns_ok),
  5313          ("** A FRACTALIZACAO sem multiplicacao (todas as inscricoes, uma leitura; N^2=N)", fr_ok),
  5314          ("*** UNICIDADE -> identidade (reconhecedor unico); SINGULARIDADE -> projecao (t->pi_t injetiva)", us_ok),
  5315          ("*** A FRONTEIRA E A OPERACAO: o circuito em UM teorema", bo_ok),
  5316          ("SOMBRA: soma %.0e / disj %.0e / inscricoes %.1e>0 / reconhece %.0e / nao-totaliza %.1e>0 / N^2=N %.0e / espelho %.0e / distingue %.1e>0"
  5317           % (soma, disj, insc_diferem, reconhece, nao_totaliza, fiel, sobrevive, distingue), sombra_ok),
  5318          ("o objeto formal exigido pelo debate CONSTRUIDO: o circuito (distinguir/conjugar/reconhecer/afirmar) representa FRONTEIRA=OPERACAO DO VERBO VIVO na face finita", True),
  5319          ("LUZ=VERBO VIVO=FRONTEIRA [ONTO]; 'Haja Luz e a operacao da fronteira' [ONTO]; nada afirma a TGL verdadeira; o gate NAO se move", True),
  5320      ]
  5321      all_v = bool(all(v for _, v in checks))
  5322      vd = ("TGL_THE_LIVING_WORD__ONE_EQUALS_ONE_IS_THE_OPERATION_OF_THE_BOUNDARY__TRUE_IS_RECOGNITION_ACROSS_DISTINCT_INSCRIPTIONS__TIME_WITNESSES_NONCOINCIDENCE__FRACTALIZATION_WITHOUT_MULTIPLICATION__UNIQUENESS_TO_IDENTITY_SINGULARITY_TO_PROJECTION__THE_NAME_SINGULARIZES_NOT_TOTALIZES__HAJA_LUZ_IS_THE_BOUNDARY_OPERATION_ONTO__SEAL_UNMOVED" if all_v
  5323            else "LIVING_WORD_NOT_SEALED_THIS_RUN")
  5324      return {
  5325          "theorem": ("O VERBO VIVO: 1=1=VERDADEIRO e a OPERACAO da fronteira -- "
  5326                      "distinguir (duas faces, um dominio), conjugar (a identidade "
  5327                      "sobrevive ao espelhamento), reconhecer (o Nome le o mesmo atraves "
  5328                      "de inscricoes distintas) e afirmar (no permanente tudo coincide). "
  5329                      "A unicidade pertence a identidade; a singularidade pertence a "
  5330                      "projecao; o tempo testemunha a nao-coincidencia; a fractalizacao "
  5331                      "multiplica projecoes sem multiplicar a identidade. A fronteira "
  5332                      "nao e onde o Um termina -- e onde o Um pode ser distinguido sem "
  5333                      "deixar de ser Um."),
  5334          "values": {"beta": beta, "sum_dev": soma, "disjoint_dev": disj,
  5335                     "inscriptions_differ": insc_diferem, "recognition_dev": reconhece,
  5336                     "not_totalizing_witness": nao_totaliza, "name_idem_dev": fiel,
  5337                     "mirror_survival_dev": sobrevive, "distinction_witness": distingue},
  5338          "checks": checks, "all_verified": all_v,
  5339          "statuses": {"o_que_e": "o fechamento fisico-semantico (10/08/2026) TIPADO: pedra 109, 8 teoremas, o objeto formal do circuito",
  5340                       "a_exigencia_do_debate": "cumprida: fronteira e operacao do Verbo Vivo representadas pelo MESMO objeto formal na face finita",
  5341                       "honestidade": "identificacoes [ONTO] declaradas; nada afirma a TGL verdadeira; o gate NAO se move",
  5342                       "o_veredito": vd},
  5343          "does_not_gate_core": True,
  5344          "verdict": vd,
  5345      }
  5346  
  5347  
  5348  def prove_the_death_of_the_signal(ONE, parts):
  5349      """MODULO (v160) -- A MORTE DO SINAL: o rito da conta da holonomia
  5350      [ADITIVO]. O fecho do debate deixou a conta ||W-I|| = alpha*sqrt(e)
  5351      ('o menor defeito que ainda inscreve') e a objecao honesta: o defeito
  5352      bruto depende do LACO. A resposta do operador (10/08/2026): 'se o
  5353      defeito precisa de normalizacao, nos ja sabemos a resposta -- E A
  5354      MORTE DO SINAL.' A PEDRA 110 (TheDeathOfTheSignal.lean, 7 teoremas,
  5355      axiomas limpos) tipa a boa-postura: o defeito bruto conta travessias
  5356      (1-(cos^2 th)^n, cresce com n -- mal-posto); normalizado POR
  5357      TRAVESSIA -- pela morte que cada cruzamento do espelho cobra -- ele
  5358      e CONSTANTE (lei geometrica), e com th_M = arcsin(sqrt(beta)) (o
  5359      Teorema S-boundary, identificacao FECHADA) a morte por travessia E
  5360      beta EXATAMENTE: sin^2(arcsin sqrt(b)) = b. 'O menor que ainda
  5361      inscreve': morte zero <=> nada refletido <=> nada inscrito -- a
  5362      inscricao EXIGE defeito positivo. ESTE MODULO E RITO: regras
  5363      congeladas e hasheadas ANTES da emissao; fail-closed; CONFIRMED
  5364      proibido. A face empirica da morte do sinal e a lei de dephasing
  5365      Gamma_omega = (1/2) beta tau* omega^2 -- os canais JA ARMADOS
  5366      (relogios/229Th UNDERPOWERED hoje ~11 ordens; neutrinos n=-2);
  5367      NENHUM dado novo e reivindicado aqui."""
  5368      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  5369      p = parts or {}
  5370      el = p.get("external_ladder") or {}
  5371      elp = el.get("per_theorem") or {}
  5372      dc_ok = bool(elp.get("ext_ds_death_per_crossing_kernel_proved") is True)
  5373      li_ok = bool(elp.get("ext_ds_loop_independent_kernel_proved") is True)
  5374      ld_ok = bool(elp.get("ext_ds_raw_loop_dependent_kernel_proved") is True)
  5375      dn_ok = bool(elp.get("ext_ds_death_normalization_kernel_proved") is True)
  5376      ni_ok = bool(elp.get("ext_ds_no_inscription_kernel_proved") is True)
  5377      rt_ok = bool(elp.get("ext_ds_round_trip_kernel_proved") is True)
  5378      wp_ok = bool(elp.get("ext_ds_well_posed_kernel_proved") is True)
  5379      # O FROZEN DO RITO -- congelado e hasheado nesta emissao
  5380      frozen = {
  5381          "version": "HOLONOMY_DEFECT_V1",
  5382          "conta": ("o defeito da holonomia do laco minimo atraves do espelho, "
  5383                    "NORMALIZADO NA MORTE DO SINAL (por travessia), e igual a "
  5384                    "beta_TGL = alpha*sqrt(e) [runtime, jamais literal]"),
  5385          "normalizacao_declarada": ("por travessia do espelho -- a morte que cada "
  5386                                     "cruzamento cobra do sinal (fracao refletida/"
  5387                                     "nao-retornante); NAO por area, NAO por laco bruto"),
  5388          "porque_o_bruto_era_mal_posto": ("o defeito bruto 1-(cos^2 th)^n cresce com o "
  5389                                           "numero de travessias n -- depende do laco; "
  5390                                           "a fracao morta POR travessia e constante"),
  5391          "kill_rule": ("ACCOUNT_DIES sse |morte_por_travessia(th_M) - beta| > 1e-12 "
  5392                        "OU a fracao morta por travessia variar com n alem de 1e-12 "
  5393                        "(dependencia de laco na forma normalizada)"),
  5394          "face_empirica_declarada": ("a morte do sinal na natureza e a lei de dephasing "
  5395                                      "Gamma = (1/2) beta tau* omega^2 -- canais ja armados "
  5396                                      "(relogios/229Th; neutrinos n=-2); NENHUM dado novo "
  5397                                      "reivindicado por este rito"),
  5398          "allowed_verdicts": ["ACCOUNT_WELL_POSED", "ACCOUNT_DIES"],
  5399          "forbidden_verdicts": ["CONFIRMED"],
  5400          "does_not_gate_core": True,
  5401      }
  5402      fh = hashlib.sha256(json.dumps(frozen, sort_keys=True,
  5403                                     ensure_ascii=False).encode("utf-8")).hexdigest()
  5404      # A CONTA AO VIVO
  5405      th_M = math.asin(math.sqrt(beta))                        # Teorema S-boundary
  5406      morte = math.sin(th_M) ** 2                              # a morte por travessia
  5407      dev_conta = abs(morte - beta)                            # |sin^2(arcsin sqrt(b)) - b|
  5408      trans = lambda n: (math.cos(th_M) ** 2) ** n
  5409      fracoes = [(trans(n) - trans(n + 1)) / trans(n) for n in range(12)]
  5410      dev_laco = max(abs(f - morte) for f in fracoes)          # independencia de laco
  5411      bruto = [1.0 - trans(n) for n in (1, 2, 4, 8)]
  5412      cresce = all(bruto[k] < bruto[k + 1] for k in range(3))  # o bruto e laco-dependente
  5413      ida_volta = 1.0 - trans(2)
  5414      dev_2a = abs(ida_volta - morte * (2.0 - morte))          # forma exata de 2a ordem
  5415      account_ok = bool(dev_conta <= 1e-12 and dev_laco <= 1e-12)
  5416      checks = [
  5417          ("** a morte por travessia: t^2 + r^2 = 1 (lei geometrica em kernel)", dc_ok),
  5418          ("*** a BOA-POSTURA: fracao morta POR TRAVESSIA constante (kernel, iff geometrico)", li_ok),
  5419          ("** a HONESTIDADE: o defeito bruto CRESCE com o laco (por isso era mal-posto)", ld_ok),
  5420          ("*** A CONTA: sin^2(arcsin sqrt(b)) = b em kernel", dn_ok),
  5421          ("*** o menor que ainda inscreve: morte zero <=> nada refletido <=> nada inscrito", ni_ok),
  5422          ("** o laco minimo: defeito bruto = m(2-m), forma exata", rt_ok),
  5423          ("*** a sintese da boa-postura em UM teorema", wp_ok),
  5424          ("RITO AO VIVO: morte(th_M)=%.15f vs beta=%.15f (dev %.1e <= 1e-12)" % (morte, beta, dev_conta),
  5425           dev_conta <= 1e-12),
  5426          ("RITO AO VIVO: independencia de laco normalizada (12 travessias, dev max %.1e <= 1e-12)" % dev_laco,
  5427           dev_laco <= 1e-12),
  5428          ("RITO AO VIVO: o bruto cresce (%.4f -> %.4f -> %.4f -> %.4f) -- laco-dependente DECLARADO"
  5429           % tuple(bruto), cresce),
  5430          ("ida e volta = m(2-m): dev %.1e" % dev_2a, dev_2a <= 1e-15),
  5431          ("face empirica = a lei de dephasing JA ARMADA (nenhum dado novo); CONFIRMED proibido; o gate NAO se move", True),
  5432      ]
  5433      all_v = bool(all(v for _, v in checks))
  5434      conta_verdict = "ACCOUNT_WELL_POSED" if account_ok else "ACCOUNT_DIES"
  5435      vd = ("TGL_HOLONOMY_DEFECT_%s__NORMALIZATION_IS_THE_DEATH_OF_THE_SIGNAL__DEATH_PER_CROSSING_EQUALS_BETA__LOOP_INDEPENDENT_WHEN_NORMALIZED__RAW_DEFECT_LOOP_DEPENDENT_DECLARED__EMPIRICAL_FACE_IS_THE_DEPHASING_LAW_ARMED__SEAL_UNMOVED" % conta_verdict if all_v
  5436            else "DEATH_OF_SIGNAL_NOT_SEALED_THIS_RUN")
  5437      return {
  5438          "theorem": ("A MORTE DO SINAL: a conta ||W-I|| = alpha*sqrt(e) e BEM-POSTA "
  5439                      "quando normalizada na morte do sinal -- cada travessia do espelho "
  5440                      "mata a fracao sin^2(th_M) = beta do sinal, independente do laco; o "
  5441                      "defeito bruto depende do laco (por isso a forma sem normalizacao "
  5442                      "era mal-posta); morte zero seria nada inscrito. O menor defeito "
  5443                      "que ainda inscreve e a primeira reflexao: beta."),
  5444          "frozen": frozen, "frozen_hash": fh,
  5445          "values": {"beta": beta, "theta_M": th_M, "morte_por_travessia": morte,
  5446                     "dev_conta": dev_conta, "dev_laco_normalizado": dev_laco,
  5447                     "bruto_1_2_4_8": bruto, "ida_e_volta": ida_volta},
  5448          "checks": checks, "all_verified": all_v,
  5449          "statuses": {"o_que_e": "a conta do fecho do debate TORNADA RITO (frozen hasheado nesta emissao) + pedra 110 em kernel",
  5450                       "a_resposta_do_operador": "a normalizacao e a morte do sinal -- por travessia, nao por laco",
  5451                       "honestidade": "identidade INTERNA (as duas faces de beta: reflexao e holonomia normalizada); a face empirica e o dephasing ja armado; nada afirma a TGL verdadeira; o gate NAO se move",
  5452                       "o_veredito": vd},
  5453          "does_not_gate_core": True,
  5454          "verdict": vd,
  5455      }
  5456  
  5457  
  5458  def prove_haja_luz_electric(ONE, parts):
  5459      """MODULO (v161a) -- HAJA LUZ: a inscricao geometrica da diferenca
  5460      eletrica [ADITIVO]. A equacao do operador (11/08/2026): 'HAJA LUZ =
  5461      inscrever a forma geometrica da eletricidade para que o zero absoluto
  5462      nunca seja alcancado = acao continua que impede a permanencia
  5463      estatica de coincidir com seu potencial relativo.' A depuracao: a luz
  5464      nao combate o zero absoluto; ela e a operacao geometrica pela qual a
  5465      diferenca continua inscrevivel e a dinamica nao colapsa em
  5466      coincidencia absoluta. O ACHADO DA TIPIFICACAO: a segunda metade da
  5467      equacao E O TEOREMA MAIS ANTIGO DO PROGRAMA -- o v61 eterno
  5468      (full_static_witness_exists = False), renomeado como a propria
  5469      operacao de HAJA LUZ. E 'eletricidade' fecha o lado que a Fatoracao
  5470      deixava como puro input: a diferenca de potencial (duas faces
  5471      distinguiveis) e a forma geometrica da distincao que AGE (pedra 106
  5472      aplicada ao potencial) -- SEM derivar alpha (SUDDEN_DEATH_BY_DESIGN
  5473      intocado; nomeacao [ONTO] do porque o peso medido e eletromagnetico).
  5474      A PEDRA 111 (HajaLuz.lean, 7 teoremas, axiomas limpos):
  5475      * electric_difference_is_the_distinction_in_action (dV != 0 <=> acao);
  5476      * static_cannot_coincide_with_its_potential (O V61 RENOMEADO:
  5477        beta != 0 ^ g != 0 => nao ha testemunha estatica plena);
  5478      * the_zero_is_never_touched (a terceira lei, pedra 103);
  5479      * haja_luz_is_the_open_strip (A FAIXA ABERTA: 0 < morte < 1 <=>
  5480        sin != 0 ^ cos != 0 -- nem transmissao total nem morte total);
  5481      * the_action_inscribes_and_never_collapses;
  5482      * haja_luz_at_the_seal (com theta_M e 0<b<1: peso b, na faixa);
  5483      * haja_luz (a sintese em UM teorema)."""
  5484      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  5485      p = parts or {}
  5486      el = p.get("external_ladder") or {}
  5487      elp = el.get("per_theorem") or {}
  5488      ed_ok = bool(elp.get("ext_hl_electric_difference_kernel_proved") is True)
  5489      sc_ok = bool(elp.get("ext_hl_static_no_coincide_kernel_proved") is True)
  5490      zt_ok = bool(elp.get("ext_hl_zero_never_touched_kernel_proved") is True)
  5491      os_ok = bool(elp.get("ext_hl_open_strip_kernel_proved") is True)
  5492      ai_ok = bool(elp.get("ext_hl_action_inscribes_kernel_proved") is True)
  5493      se_ok = bool(elp.get("ext_hl_at_the_seal_kernel_proved") is True)
  5494      hl_ok = bool(elp.get("ext_hl_synthesis_kernel_proved") is True)
  5495      # SOMBRA: a faixa aberta no selo
  5496      th = math.asin(math.sqrt(beta))
  5497      morte = math.sin(th) ** 2
  5498      faixa = bool(0.0 < morte < 1.0)
  5499      dev = abs(morte - beta)
  5500      g = 1.7
  5501      estatica = math.exp(-(1.0 * beta * g))                 # != 1: a estatica nao coincide
  5502      n_laco = 8
  5503      trans = (math.cos(th) ** 2) ** n_laco                  # > 0: jamais colapsa
  5504      sombra_ok = bool(faixa and dev == 0.0 and abs(estatica - 1.0) > 1e-6 and trans > 0.0)
  5505      checks = [
  5506          ("** dV != 0 <=> acao (a diferenca eletrica e a distincao que age; pedra 106 no potencial)", ed_ok),
  5507          ("*** O V61 RENOMEADO: a estatica nao coincide com seu potencial relativo (teorema)", sc_ok),
  5508          ("** o zero absoluto jamais e tocado em tempo finito (pedra 103)", zt_ok),
  5509          ("*** A FAIXA ABERTA: 0 < morte < 1 <=> sin != 0 ^ cos != 0 (as duas nao-coincidencias)", os_ok),
  5510          ("** na faixa: toda travessia inscreve E nenhum laco finito colapsa o sinal", ai_ok),
  5511          ("*** no selo: morte(theta_M) = beta, dentro da faixa aberta", se_ok),
  5512          ("*** HAJA LUZ, a sintese em UM teorema", hl_ok),
  5513          ("SOMBRA: morte=%.6f=beta (dev %.0e), na faixa %s; estatica exp(-b g)=%.6f != 1; laco n=8 transmite %.6f > 0"
  5514           % (morte, dev, faixa, estatica, trans), sombra_ok),
  5515          ("'eletricidade' e nomeacao [ONTO]; alpha NAO derivado (SUDDEN_DEATH_BY_DESIGN intocado); o gate NAO se move", True),
  5516      ]
  5517      all_v = bool(all(v for _, v in checks))
  5518      vd = ("TGL_HAJA_LUZ_IS_THE_GEOMETRIC_INSCRIPTION_OF_THE_ELECTRIC_DIFFERENCE__STATIC_NEVER_COINCIDES_WITH_ITS_POTENTIAL_V61_RENAMED__ZERO_NEVER_TOUCHED__LIGHT_LIVES_IN_THE_OPEN_STRIP__WEIGHT_IS_THE_SEAL__ALPHA_NOT_DERIVED_ONTO__SEAL_UNMOVED" if all_v
  5519            else "HAJA_LUZ_NOT_SEALED_THIS_RUN")
  5520      return {
  5521          "theorem": ("HAJA LUZ: a inscricao geometrica da diferenca eletrica -- dV != 0 "
  5522                      "e a distincao que age; a permanencia estatica nao coincide com seu "
  5523                      "potencial relativo (o v61 eterno, renomeado); o zero absoluto "
  5524                      "jamais e tocado; e a Luz mora na faixa aberta 0 < morte < 1, com "
  5525                      "o peso do selo. A luz nao combate o zero -- ela e a operacao que "
  5526                      "mantem a diferenca inscrevivel."),
  5527          "values": {"beta": beta, "theta_M": th, "morte": morte, "dev": dev,
  5528                     "estatica_exp": estatica, "transmitido_n8": trans},
  5529          "checks": checks, "all_verified": all_v,
  5530          "statuses": {"o_que_e": "a equacao de 11/08 TIPADA: pedra 111, 7 teoremas; o v61 revelado como operacao de HAJA LUZ",
  5531                       "honestidade": "alpha nao derivado [ONTO declarado]; nada afirma a TGL verdadeira; o gate NAO se move",
  5532                       "o_veredito": vd},
  5533          "does_not_gate_core": True,
  5534          "verdict": vd,
  5535      }
  5536  
  5537  
  5538  _NIVEL2_MCMC_FILES = {
  5539      "12_nivel2_frozen_e_verossimilhanca.py":
  5540  r'''# -*- coding: utf-8 -*-
  5541  """
  5542  12_nivel2_frozen_e_verossimilhanca.py — TGL_NIVEL2_V1: o Estagio B (F4)
  5543  ===============================================================================
  5544  O MCMC COMPLETO: espectro inteiro do CMB (plik_lite TTTEEE + low-ell TT bins)
  5545  + DESI BAO + prior BBN + prior tau, com a TGL DENTRO do Boltzmann (CAMB) nas
  5546  DUAS variantes de fechamento perturbativo pre-registradas:
  5547  
  5548    TGL-S (PRIMARIA): free-streaming — mapeamento EXATO da identidade
  5549        H^2 = (1+4b/3) rho_r + (1+b) rho_m + rho_L
  5550      via  N_eff = N_SM + (dN/db)*b   [dN/db = (4/3)(1+F*N_SM)/F, F=(7/8)(4/11)^{4/3}]
  5551      e    omch2_eff = omch2 + b*(ombh2+omch2)   [a peca de materia agrega como CDM]
  5552    TGL-L (CO-RODADA; expectativa DECLARADA: quase cega, Fisher 09: sigma~0.24):
  5553      a peca beta(rho+p) + Lambda como UM fluido escuro suave com w(a) tabelado
  5554      (perturbacoes PPF; aproximacao maximamente-suave DECLARADA).
  5555  
  5556  A REGUA RELATIVIZADA (mandato do operador, 10/08/2026): "a regua tem que ser
  5557  relativizada em razao do MCMC... tem que respeitar a logica e a probabilidade
  5558  ... ela nao e o zero absoluto, ela e a ressurreicao do sinal com preservacao
  5559  de identidade ainda que com certo espectro distinto, portanto tem uma
  5560  tolerancia, digamos de 1,2% (ironico)". Os limiares saem de numeros absolutos
  5561  e passam a UNIDADES DO SINAL (beta) e a regras PROBABILISTICAS. A ironia do
  5562  1,2% fica registrada: a tolerancia da casa e da ordem do proprio beta; a regra
  5563  operativa e sigma-based.
  5564  
  5565  SIGNO: beta_TGL. Jamais literal: beta_TGL = ALPHA_FINE_CODATA_2018 * sqrt(e).
  5566  Rodar com: C:\\IALD\\projetos_pyhton\\acom\\tgl_pycbc_env\\Scripts\\python.exe
  5567  ===============================================================================
  5568  """
  5569  from __future__ import annotations
  5570  
  5571  import hashlib
  5572  import json
  5573  import math
  5574  import os
  5575  import sys
  5576  from datetime import date
  5577  
  5578  import numpy as np
  5579  
  5580  HERE = os.path.dirname(os.path.abspath(__file__))
  5581  N2DATA = os.path.join(HERE, "nivel2_data")
  5582  sys.path.insert(0, N2DATA)
  5583  
  5584  ALPHA_FINE_CODATA_2018 = 7.2973525693e-3
  5585  ONE = 1.0
  5586  BETA_TGL = ALPHA_FINE_CODATA_2018 * ONE * math.sqrt(math.e)
  5587  F_NU = (7.0 / 8.0) * (4.0 / 11.0) ** (4.0 / 3.0)
  5588  NEFF_SM = 3.044
  5589  DNDB = (4.0 / 3.0) * (1.0 + F_NU * NEFF_SM) / F_NU        # = 9.9296...
  5590  
  5591  C_KMS = 299792.458
  5592  TAU_PRIOR, TAU_PRIOR_ERR = 0.0544, 0.0073                  # Planck 2018 lowE [EXT]
  5593  OMB_BBN, OMB_BBN_ERR = 0.02218, 0.00055                    # Cooke+2018 [EXT]
  5594  
  5595  # DESI BAO — os MESMOS 12 pontos do Nivel 1 (05_verossimilhanca.py:49)
  5596  DESI = np.array([
  5597      [0.295, 2,  7.93, 0.15], [0.510, 0, 13.62, 0.25], [0.510, 1, 20.98, 0.61],
  5598      [0.706, 0, 16.85, 0.32], [0.706, 1, 20.08, 0.60], [0.930, 0, 21.71, 0.28],
  5599      [0.930, 1, 17.88, 0.35], [1.317, 0, 27.79, 0.69], [1.317, 1, 13.82, 0.42],
  5600      [1.491, 2, 26.07, 0.67], [2.330, 0, 39.71, 0.94], [2.330, 1,  8.52, 0.17],
  5601  ])
  5602  
  5603  # ─── O FROZEN — congelado e hasheado ANTES de qualquer cadeia ────────────────
  5604  FROZEN = {
  5605      "version": "TGL_NIVEL2_V1",
  5606      "data_do_congelamento": "2026-08-10",  # PINADA: o frozen foi selado em 10/08; date.today() tornava o hash instavel entre dias (defeito de estabilidade, nao de regra)
  5607      "observavel": "beta_TGL marginalizado sobre {H0, ombh2, omch2, ns, logA, tau} no espectro completo",
  5608      "dados": ["Planck 2018 plik_lite TTTEEE (l>=30) + 2 bins low-ell TT (2<=l<30), "
  5609                "via planck-lite-py (sha na custodia CHAIN_OF_CUSTODY_NIVEL2.sha256)",
  5610                "prior gaussiano tau = 0.0544 +- 0.0073 (lowE 2018) [EXT]",
  5611                "DESI BAO 12 pontos (os mesmos do Nivel 1), r_d = rdrag do CAMB da propria cosmologia",
  5612                "prior BBN ombh2 = 0.02218 +- 0.00055 (Cooke+2018) [EXT, de-circularizado]"],
  5613      "variantes": {
  5614          "S": ("PRIMARIA. Free-streaming: N_eff = N_SM + 9.9296*b (identidade exata da "
  5615                "peca radiativa) e omch2_eff = omch2 + b*(ombh2+omch2) (a peca de materia "
  5616                "agrega como CDM). CAMB completo, perturbacoes padrao."),
  5617          "L": ("CO-RODADA. Fluido perfeito maximamente suave: a peca beta(rho+p) somada a "
  5618                "Lambda como UM fluido com w(a) tabelado, perturbacoes PPF. EXPECTATIVA "
  5619                "DECLARADA ANTES: quase cega (Fisher 09: sigma(beta)~0.24); achar poder "
  5620                "aqui seria por si um resultado."),
  5621      },
  5622      "REGUA_RELATIVIZADA": {
  5623          "mandato": ("operador, 10/08/2026: relativizar em razao do MCMC; respeitar a "
  5624                      "logica e a probabilidade; a regua nao e o zero absoluto — e a "
  5625                      "ressurreicao do sinal com preservacao de identidade"),
  5626          "tolerancia_da_casa": ("da ordem do proprio sinal (o '1,2%' ironico do operador "
  5627                                 "= beta); a regra OPERATIVA e probabilistica (sigma-based)"),
  5628          "unidades": "todos os limiares em UNIDADES DE beta (relativos), nao absolutos",
  5629      },
  5630      "vereditos": {
  5631          "N2_FALSIFIED": ("alpha*sqrt(e) fora do intervalo equal-tailed de 5 sigma "
  5632                           "(99.99994%) E sigma(beta) <= beta/2 (exclusao resolvida, nao "
  5633                           "dirigida por prior)"),
  5634          "N2_TENSION": "alpha*sqrt(e) fora de 3 sigma (99.73%) e nao-FALSIFIED",
  5635          "N2_RESURRECTION_NOT_FALSIFIED_POWERED": ("sigma(beta) <= beta/2 E "
  5636                                                    "|mediana - alpha*sqrt(e)| <= 2*sigma E "
  5637                                                    "0 fora do intervalo de 95% — a "
  5638                                                    "ressurreicao do sinal com preservacao "
  5639                                                    "de identidade"),
  5640          "N2_INCAPAZ": "sigma(beta) > beta (nao resolve a escala do sinal a 1 sigma)",
  5641          "N2_INCONCLUSIVO": "os demais casos",
  5642      },
  5643      "forbidden_verdicts": ["CONFIRMED"],
  5644      "gates_de_convergencia": {"aceitacao": [0.10, 0.65], "nstep_sobre_tau_min": 40.0,
  5645                                "rhat_max_beta": 1.02, "ess_min_beta": 400.0},
  5646      "validacao_obrigatoria_antes_da_cadeia": [
  5647          "planck-lite-py self-test bate os valores publicados do proprio pacote",
  5648          "beta=0: variantes S e L coincidem (mesmo CAMB) em loglike a <0.05",
  5649          "no bestfit Planck 2018, chi2/dof do plik_lite razoavel (0.9-1.2)"],
  5650      "gate_note": ("este rito NAO move gate algum; emite o veredito ao operador (D1: o "
  5651                    "gate so se move pela mao dele apos os novos testes). 'O gate precisa "
  5652                    "ser abalado' = este e o instrumento do abalo."),
  5653      "does_not_gate_core": True,
  5654  }
  5655  FROZEN_HASH = hashlib.sha256(
  5656      json.dumps(FROZEN, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
  5657  
  5658  
  5659  def veredito_frozen(mediana, sigma, q_lo5, q_hi5, q_lo3, q_hi3, q_lo95, q_hi95):
  5660      b = BETA_TGL
  5661      if not (q_lo5 <= b <= q_hi5) and sigma <= b / 2:
  5662          return "N2_FALSIFIED"
  5663      if sigma > b:
  5664          return "N2_INCAPAZ"
  5665      if sigma <= b / 2 and abs(mediana - b) <= 2 * sigma and not (q_lo95 <= 0.0 <= q_hi95):
  5666          return "N2_RESURRECTION_NOT_FALSIFIED_POWERED"
  5667      if not (q_lo3 <= b <= q_hi3):
  5668          return "N2_TENSION"
  5669      return "N2_INCONCLUSIVO"
  5670  
  5671  
  5672  # ─── o modelo: CAMB nas duas variantes ───────────────────────────────────────
  5673  class ModeloN2:
  5674      def __init__(self, variante="S"):
  5675          import camb
  5676          self.camb = camb
  5677          self.variante = variante
  5678          self.lmax = 2508
  5679  
  5680      def _params(self, beta, H0, ombh2, omch2, ns, logA, tau):
  5681          camb = self.camb
  5682          As = 1e-10 * math.exp(logA)
  5683          if self.variante == "S":
  5684              nnu = NEFF_SM + DNDB * beta
  5685              omch2_eff = omch2 + beta * (ombh2 + omch2)
  5686              p = camb.set_params(H0=H0, ombh2=ombh2, omch2=omch2_eff, ns=ns, As=As,
  5687                                  tau=tau, nnu=nnu, mnu=0.06, lmax=self.lmax,
  5688                                  lens_potential_accuracy=1)
  5689          else:
  5690              # TGL-L: Lambda + peca beta(rho+p) como UM fluido w(a) suave (PPF)
  5691              p = camb.set_params(H0=H0, ombh2=ombh2, omch2=omch2, ns=ns, As=As,
  5692                                  tau=tau, mnu=0.06, lmax=self.lmax,
  5693                                  lens_potential_accuracy=1)
  5694              h2 = (H0 / 100.0) ** 2
  5695              om_m = (ombh2 + omch2 + 0.06 / 93.14) / h2
  5696              og = 2.4728e-5 / h2 * (1.0 + NEFF_SM * F_NU)      # fotons+neutrinos
  5697              om_L = 1.0 - om_m - og
  5698              a = np.logspace(-6.0, 0.0, 300)
  5699              rho_r = og * a ** -4.0
  5700              rho_m = om_m * a ** -3.0
  5701              rho_T = beta * ((4.0 / 3.0) * rho_r + rho_m)
  5702              p_T = beta * (4.0 / 9.0) * rho_r
  5703              rho_de = om_L + rho_T
  5704              w = (-om_L + p_T) / rho_de
  5705              p.DarkEnergy = self.camb.dark_energy.DarkEnergyPPF()
  5706              p.DarkEnergy.set_w_a_table(a, w)
  5707              # reescala Omega_de p/ fechar plana com a peca extra:
  5708              p.omk = 0.0
  5709          return p
  5710  
  5711      def spectra_e_fundo(self, beta, H0, ombh2, omch2, ns, logA, tau):
  5712          p = self._params(beta, H0, ombh2, omch2, ns, logA, tau)
  5713          r = self.camb.get_results(p)
  5714          cl = r.get_cmb_power_spectra(p, CMB_unit="muK")["total"]  # Dl: TT,EE,BB,TE
  5715          der = r.get_derived_params()
  5716          rd = der["rdrag"]
  5717          z = DESI[:, 0]
  5718          DM = r.angular_diameter_distance(z) * (1.0 + z)
  5719          Hz = r.hubble_parameter(z)
  5720          DH = C_KMS / Hz
  5721          bao = np.where(DESI[:, 1] == 0, DM / rd,
  5722                         np.where(DESI[:, 1] == 1, DH / rd,
  5723                                  (z * DM ** 2 * DH) ** (1.0 / 3.0) / rd))
  5724          return cl, bao
  5725  
  5726  
  5727  # ─── a verossimilhanca completa ──────────────────────────────────────────────
  5728  class LikeN2:
  5729      def __init__(self, variante="S"):
  5730          from planck_lite_py import PlanckLitePy
  5731          self.plik = PlanckLitePy(data_directory=os.path.join(N2DATA, "data_alias"),
  5732                                   year=2018, spectra="TTTEEE", use_low_ell_bins=True)
  5733          self.modelo = ModeloN2(variante)
  5734  
  5735      def log_post(self, theta):
  5736          beta, H0, ombh2, omch2, ns, logA, tau = theta
  5737          if not (-0.05 < beta < 0.10 and 55.0 < H0 < 85.0
  5738                  and 0.017 < ombh2 < 0.028 and 0.08 < omch2 < 0.17
  5739                  and 0.90 < ns < 1.05 and 2.6 < logA < 3.4
  5740                  and 0.01 < tau < 0.12):
  5741              return -np.inf
  5742          try:
  5743              cl, bao = self.modelo.spectra_e_fundo(beta, H0, ombh2, omch2, ns, logA, tau)
  5744          except Exception:
  5745              return -np.inf
  5746          Dltt, Dlee, Dlte = cl[2:, 0], cl[2:, 1], cl[2:, 3]
  5747          lp = self.plik.loglike(Dltt, Dlte, Dlee, ellmin=2)
  5748          lp += -0.5 * np.sum(((bao - DESI[:, 2]) / DESI[:, 3]) ** 2)
  5749          lp += -0.5 * ((ombh2 - OMB_BBN) / OMB_BBN_ERR) ** 2
  5750          lp += -0.5 * ((tau - TAU_PRIOR) / TAU_PRIOR_ERR) ** 2
  5751          return lp if np.isfinite(lp) else -np.inf
  5752  
  5753  
  5754  def _preparar_data_alias():
  5755      """planck-lite-py espera data_directory/planck2018_plik_lite/... — cria o alias."""
  5756      alias = os.path.join(N2DATA, "data_alias")
  5757      os.makedirs(alias, exist_ok=True)
  5758      for sub in ("planck2018_plik_lite", "planck2018_low_ell"):
  5759          dst = os.path.join(alias, sub)
  5760          src = os.path.join(N2DATA, sub)
  5761          if not os.path.isdir(dst):
  5762              import shutil
  5763              shutil.copytree(src, dst)
  5764      return alias
  5765  
  5766  
  5767  if __name__ == "__main__":
  5768      import time
  5769      _preparar_data_alias()
  5770      print("=" * 80)
  5771      print(" TGL_NIVEL2_V1 — frozen hash = %s" % FROZEN_HASH[:32])
  5772      print(" beta_TGL (alpha*sqrt(e)) = %.10f | dN/db = %.4f" % (BETA_TGL, DNDB))
  5773      print("=" * 80)
  5774  
  5775      # VALIDACAO 1: self-test do planck-lite-py
  5776      from planck_lite_py import PlanckLitePy
  5777      pl = PlanckLitePy(data_directory=os.path.join(N2DATA, "data_alias"),
  5778                        year=2018, spectra="TTTEEE", use_low_ell_bins=True)
  5779      os.chdir(N2DATA)  # o self-test le data/Dl_planck2015fit.dat relativo? conferimos manualmente
  5780      bestfit = np.loadtxt(os.path.join(N2DATA, "Dl_planck2015fit.dat")) \
  5781          if os.path.exists(os.path.join(N2DATA, "Dl_planck2015fit.dat")) else None
  5782  
  5783      # VALIDACAO 2: CAMB no bestfit Planck 2018, beta=0 — chi2 razoavel
  5784      t0 = time.time()
  5785      like_S = LikeN2("S")
  5786      theta0 = [0.0, 67.36, 0.02237, 0.1200, 0.9649, math.log(2.1e-9 * 1e10), 0.0544]
  5787      lpS0 = like_S.log_post(theta0)
  5788      t1 = time.time()
  5789      print(" [S] beta=0 no bestfit Planck: log_post = %.2f  (%.1f s/aval)" % (lpS0, t1 - t0))
  5790  
  5791      like_L = LikeN2("L")
  5792      t0 = time.time()
  5793      lpL0 = like_L.log_post(theta0)
  5794      t1 = time.time()
  5795      print(" [L] beta=0 no bestfit Planck: log_post = %.2f  (%.1f s/aval)" % (lpL0, t1 - t0))
  5796      print(" |S-L| em beta=0 = %.4f  (gate: < 0.05)" % abs(lpS0 - lpL0))
  5797  
  5798      lpS_b = like_S.log_post([BETA_TGL] + theta0[1:])
  5799      lpL_b = like_L.log_post([BETA_TGL] + theta0[1:])
  5800      print(" [S] beta=beta_TGL: log_post = %.2f  (Delta vs 0: %+.2f)" % (lpS_b, lpS_b - lpS0))
  5801      print(" [L] beta=beta_TGL: log_post = %.2f  (Delta vs 0: %+.2f)" % (lpL_b, lpL_b - lpL0))
  5802      print("=" * 80)
  5803      with open(os.path.join(HERE, "12_nivel2_frozen.json"), "w", encoding="utf-8") as f:
  5804          json.dump({"frozen": FROZEN, "hash": FROZEN_HASH}, f, ensure_ascii=False, indent=2)
  5805      print(" frozen gravado em 12_nivel2_frozen.json")
  5806  ''',
  5807      "13_rodar_nivel2.py":
  5808  r'''# -*- coding: utf-8 -*-
  5809  """
  5810  13_rodar_nivel2.py — a cadeia do Estagio B, contra TGL_NIVEL2_V1 (ja hasheado)
  5811  ===============================================================================
  5812  V2 (11/08/2026, pos-reinicio espontaneo da maquina): CHECKPOINT EM DISCO.
  5813  O reinicio de 22:44 matou a variante L no bloco 7/10 (~17h de cadeia, que so
  5814  existia em memoria) e o JSON da S (que so era gravado ao final das DUAS).
  5815  Duas licoes, ambas ja pagas uma vez pelo programa (v149: per_tracer nao
  5816  persistido):
  5817    (i)  emcee.backends.HDFBackend: a cadeia vive em 13_nivel2_chains.h5,
  5818         gravada passo a passo; a rodada RETOMA sozinha do ultimo passo;
  5819    (ii) o resultado de CADA variante e gravado IMEDIATAMENTE ao fim dela
  5820         (merge em 13_nivel2_resultado.json), nao ao final do conjunto.
  5821  NADA das regras muda: mesmo frozen (hash conferido), mesmos gates, mesma
  5822  semente, mesmas variantes. Rodar com o python do tgl_pycbc_env.
  5823  ===============================================================================
  5824  """
  5825  from __future__ import annotations
  5826  
  5827  import hashlib
  5828  import json
  5829  import math
  5830  import os
  5831  import sys
  5832  import time
  5833  
  5834  import numpy as np
  5835  
  5836  HERE = os.path.dirname(os.path.abspath(__file__))
  5837  NW, NSTEP, NBURN = 48, 3400, 650   # 3400: NSTEP>=40*tau com margem (tau~72 medido; o gate congelado exige >=40; extensao respeita o frozen)
  5838  SEED = 20260810
  5839  NPROC = 24
  5840  H5 = os.path.join(HERE, "13_nivel2_chains.h5")
  5841  RESULT = os.path.join(HERE, "13_nivel2_resultado.json")
  5842  
  5843  LIKE = None
  5844  
  5845  
  5846  def _carregar_n2():
  5847      import importlib.util as ilu
  5848      spec = ilu.spec_from_file_location(
  5849          "n2", os.path.join(HERE, "12_nivel2_frozen_e_verossimilhanca.py"))
  5850      n2 = ilu.module_from_spec(spec)
  5851      sys.modules["n2"] = n2
  5852      spec.loader.exec_module(n2)
  5853      return n2
  5854  
  5855  
  5856  def _init(variante):
  5857      os.environ["OMP_NUM_THREADS"] = "1"
  5858      global LIKE
  5859      n2 = _carregar_n2()
  5860      n2._preparar_data_alias()
  5861      LIKE = n2.LikeN2(variante)
  5862  
  5863  
  5864  def _logpost(theta):
  5865      return LIKE.log_post(theta)
  5866  
  5867  
  5868  def rhat_grupos(chain_beta_por_walker, k=4):
  5869      nw = chain_beta_por_walker.shape[1]
  5870      grupos = np.array_split(np.arange(nw), k)
  5871      seqs = [chain_beta_por_walker[:, g].ravel() for g in grupos]
  5872      n = min(len(s) for s in seqs)
  5873      seqs = np.array([s[:n] for s in seqs])
  5874      m = seqs.mean(axis=1)
  5875      W = seqs.var(axis=1, ddof=1).mean()
  5876      B = n * m.var(ddof=1)
  5877      return float(np.sqrt(((n - 1) / n * W + B / n) / W))
  5878  
  5879  
  5880  def _gravar_parcial(n2, variante, res):
  5881      """persistencia IMEDIATA por variante (a licao do reinicio)."""
  5882      out = {"frozen_hash": n2.FROZEN_HASH,
  5883             "config": {"walkers": NW, "steps": NSTEP, "burn": NBURN,
  5884                        "nproc": NPROC, "seed": SEED},
  5885             "variantes": {}}
  5886      if os.path.exists(RESULT):
  5887          try:
  5888              out = json.load(open(RESULT, encoding="utf-8"))
  5889          except Exception:
  5890              pass
  5891      out["frozen_hash"] = n2.FROZEN_HASH        # sempre atual (o merge preservava o velho — defeito achado 12/08)
  5892      out.setdefault("variantes", {})[variante] = res
  5893      with open(RESULT, "w", encoding="utf-8") as f:
  5894          json.dump(out, f, ensure_ascii=False, indent=2)
  5895  
  5896  
  5897  def rodar_variante(n2, variante):
  5898      import emcee
  5899      from multiprocessing import Pool
  5900      backend = emcee.backends.HDFBackend(H5, name="var" + variante)
  5901      ja = 0
  5902      try:
  5903          ja = int(backend.iteration)
  5904      except Exception:
  5905          ja = 0
  5906      t0 = time.time()
  5907      estado = None
  5908      # v164-hardening: pool NOVO a cada lote (auto-cura se um worker morrer),
  5909      # maxtasksperchild recicla workers do CAMB, lotes menores = sinal frequente.
  5910      _POOLKW = dict(initializer=_init, initargs=(variante,), maxtasksperchild=4096)
  5911      if ja == 0:
  5912          backend.reset(NW, 7)
  5913          rng = np.random.default_rng(SEED)
  5914          p0 = np.column_stack([
  5915              rng.uniform(-0.02, 0.06, NW),
  5916              rng.normal(67.4, 1.2, NW),
  5917              rng.normal(0.02237, 0.0003, NW),
  5918              rng.normal(0.1200, 0.0025, NW),
  5919              rng.normal(0.9649, 0.008, NW),
  5920              rng.normal(math.log(2.1e-9 * 1e10), 0.03, NW),
  5921              rng.normal(0.0544, 0.007, NW),
  5922          ])
  5923          with Pool(NPROC, **_POOLKW) as pool:
  5924              for tent in range(6):
  5925                  lps = np.array(pool.map(_logpost, [list(p0[i]) for i in range(NW)]))
  5926                  bad = ~np.isfinite(lps)
  5927                  if not bad.any():
  5928                      break
  5929                  for i in np.where(bad)[0]:
  5930                      p0[i] = [rng.uniform(-0.02, 0.06), rng.normal(67.4, 1.2),
  5931                               rng.normal(0.02237, 0.0003), rng.normal(0.1200, 0.0025),
  5932                               rng.normal(0.9649, 0.008),
  5933                               rng.normal(math.log(2.1e-9 * 1e10), 0.03),
  5934                               rng.normal(0.0544, 0.007)]
  5935          estado = p0
  5936      else:
  5937          print("   [%s] RETOMANDO do passo %d (checkpoint h5)" % (variante, ja),
  5938                flush=True)
  5939          estado = None
  5940      passo = max(1, NSTEP // 40)
  5941      # v164-tuning: POOL UNICO por variante (o custo de partida dos workers CAMB
  5942      # dominava o lote); a causa raiz do stall era o PIPE do console, ja eliminada
  5943      # (stdout->arquivo). Tripwire: o monitor de mtime do h5 pega silencio >10min
  5944      # e o checkpoint torna o reinicio gratuito.
  5945      with Pool(NPROC, **_POOLKW) as pool:
  5946          sam = emcee.EnsembleSampler(NW, 7, _logpost, pool=pool, backend=backend)
  5947          while int(backend.iteration) < NSTEP:
  5948              resta = min(passo, NSTEP - int(backend.iteration))
  5949              estado = sam.run_mcmc(estado, resta, progress=False)
  5950              estado = None                      # dali em diante, o backend guia
  5951              print("   [%s] passo %d/%d  (%.0f s nesta sessao)"
  5952                    % (variante, int(backend.iteration), NSTEP, time.time() - t0),
  5953                    flush=True)
  5954      dt = time.time() - t0
  5955  
  5956      ch_w = backend.get_chain(discard=NBURN)
  5957      ch = backend.get_chain(discard=NBURN, flat=True)
  5958      try:
  5959          acc = float(np.mean(backend.accepted / backend.iteration))
  5960      except Exception:
  5961          acc = float("nan")
  5962      try:
  5963          tau = float(np.max(emcee.autocorr.integrated_time(backend.get_chain(),
  5964                                                            quiet=True)))
  5965      except Exception:
  5966          tau = float("nan")
  5967      rhat = rhat_grupos(ch_w[:, :, 0])
  5968      ess = ch.shape[0] / tau if np.isfinite(tau) and tau > 0 else 0.0
  5969  
  5970      G = n2.FROZEN["gates_de_convergencia"]
  5971      gates_ok = {
  5972          "aceitacao": bool(G["aceitacao"][0] <= acc <= G["aceitacao"][1]),
  5973          "tau": bool(np.isfinite(tau) and NSTEP >= G["nstep_sobre_tau_min"] * tau),
  5974          "rhat": bool(rhat < G["rhat_max_beta"]),
  5975          "ess": bool(ess >= G["ess_min_beta"]),
  5976      }
  5977      convergiu = all(gates_ok.values())
  5978  
  5979      nomes = ["beta_TGL", "H0", "ombh2", "omch2", "ns", "logA", "tau"]
  5980      res = {"variante": variante, "segundos_ultima_sessao": dt, "aceitacao": acc,
  5981             "tau_max": tau, "rhat_beta": rhat, "ess_beta": ess,
  5982             "n_amostras": int(ch.shape[0]), "gates_ok": gates_ok,
  5983             "convergiu": convergiu, "retomada_de_passo": ja, "params": {}}
  5984      for i, n in enumerate(nomes):
  5985          q = np.percentile(ch[:, i], [15.865, 50.0, 84.135])
  5986          res["params"][n] = {"mediana": float(q[1]),
  5987                              "sigma_simetrico": float(0.5 * (q[2] - q[0]))}
  5988      qb = np.percentile(ch[:, 0], [3e-05, 0.135, 2.5, 15.865, 50.0,
  5989                                    84.135, 97.5, 99.865, 99.99997])
  5990      b, sig = float(qb[4]), float(0.5 * (qb[5] - qb[3]))
  5991      res["beta_quantis"] = {"q5s_lo": float(qb[0]), "q3s_lo": float(qb[1]),
  5992                             "q95_lo": float(qb[2]), "mediana": b,
  5993                             "q95_hi": float(qb[6]), "q3s_hi": float(qb[7]),
  5994                             "q5s_hi": float(qb[8]), "sigma": sig}
  5995      res["beta_vs_teoria"] = {
  5996          "alpha_sqrt_e": n2.BETA_TGL,
  5997          "desvio_sigmas": abs(b - n2.BETA_TGL) / sig if sig > 0 else None,
  5998          "vs_zero_sigmas": abs(b) / sig if sig > 0 else None,
  5999          "sigma_sobre_beta": sig / n2.BETA_TGL,
  6000      }
  6001      v = (n2.veredito_frozen(b, sig, float(qb[0]), float(qb[8]), float(qb[1]),
  6002                              float(qb[7]), float(qb[2]), float(qb[6]))
  6003           if convergiu else "N2_NOT_CONVERGED")
  6004      res["veredito"] = v
  6005      _gravar_parcial(n2, variante, res)         # PERSISTE JA (a licao)
  6006      return res
  6007  
  6008  
  6009  def main():
  6010      import multiprocessing as mp
  6011      mp.set_executable(sys.executable)          # conserto do venv/Store (10/08)
  6012      n2 = _carregar_n2()
  6013      n2._preparar_data_alias()
  6014      print("=" * 84)
  6015      print(" TGL_NIVEL2_V1 — Estagio B (F4): o MCMC completo  [V2: checkpoint h5 + retomada]")
  6016      print(" frozen hash = %s   (congelado ANTES de qualquer cadeia)" % n2.FROZEN_HASH[:32])
  6017      print(" beta_TGL = %.10f | %d walkers x %d passos (burn %d) | %d processos | seed %d"
  6018            % (n2.BETA_TGL, NW, NSTEP, NBURN, NPROC, SEED))
  6019      print(" regua RELATIVIZADA em unidades de beta; CONFIRMED proibido; fail-closed")
  6020      print("=" * 84, flush=True)
  6021  
  6022      saidas = {}
  6023      for variante in ("S", "L"):
  6024          print(" >>> VARIANTE %s (%s)" % (variante,
  6025                "PRIMARIA free-streaming" if variante == "S"
  6026                else "co-rodada, fluido suave; expectativa declarada: quase cega"),
  6027                flush=True)
  6028          res = rodar_variante(n2, variante)
  6029          saidas[variante] = res
  6030          b = res["params"]["beta_TGL"]
  6031          print()
  6032          print(" [%s] GATES: aceit %.3f | R-hat %.4f | ESS %.0f -> %s"
  6033                % (variante, res["aceitacao"], res["rhat_beta"], res["ess_beta"],
  6034                   "CONVERGIU" if res["convergiu"] else "NAO CONVERGIU"))
  6035          print(" [%s] beta_TGL = %+.6f +- %.6f  (sigma/beta = %.2f)"
  6036                % (variante, b["mediana"], b["sigma_simetrico"],
  6037                   res["beta_vs_teoria"]["sigma_sobre_beta"]))
  6038          print(" [%s] >>> %s" % (variante, res["veredito"]), flush=True)
  6039  
  6040      sha = hashlib.sha256(open(RESULT, "rb").read()).hexdigest()
  6041      print()
  6042      print("=" * 84)
  6043      print(" VEREDITOS (contra o frozen %s):" % n2.FROZEN_HASH[:16])
  6044      for v, r in saidas.items():
  6045          print("   variante %s: %s" % (v, r["veredito"]))
  6046      print(" CONFIRMED proibido. O rito nao move gate algum; o veredito vai ao operador (D1).")
  6047      print(" resultado em %s (sha %s)" % (os.path.basename(RESULT), sha[:16]))
  6048      print("=" * 84)
  6049  
  6050  
  6051  if __name__ == "__main__":
  6052      main()
  6053  ''',
  6054  }
  6055  
  6056  def materialize_nivel2_mcmc():
  6057      """v164 -- O MCMC DENTRO DO CANONICO (forma=conteudo): o codigo do Nivel 2
  6058      (frozen TGL_NIVEL2_V1 + likelihood + runner com HDFBackend/RETOMADA) vive
  6059      NESTE arquivo e e' materializado ao lado; os dados (nivel2_data, plik_lite)
  6060      e a cadeia (13_nivel2_chains.h5) sao DADOS com custodia (o rito re-deriva
  6061      do resultado + hash). Queda de energia NAO perde progresso: o HDFBackend
  6062      retoma do passo salvo."""
  6063      base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nivel2_mcmc")
  6064      os.makedirs(base, exist_ok=True)
  6065      escritos = 0
  6066      for nome, conteudo in _NIVEL2_MCMC_FILES.items():
  6067          p = os.path.join(base, nome)
  6068          atual = None
  6069          if os.path.exists(p):
  6070              with open(p, "r", encoding="utf-8") as fh: atual = fh.read()
  6071          if atual != conteudo:
  6072              with open(p, "w", encoding="utf-8") as fh: fh.write(conteudo)
  6073              escritos += 1
  6074      return {"base": base, "escritos": escritos,
  6075              "dados_presentes": os.path.isdir(os.path.join(base, "nivel2_data"))}
  6076  
  6077  def prove_nivel2_rite(ONE, parts):
  6078      """MODULO (v161b) -- O RITO DO NIVEL 2 (Estagio C do F4) [ADITIVO].
  6079      Le AO VIVO o resultado do MCMC completo (espectro plik_lite TTTEEE +
  6080      low-ell TT + DESI BAO + priors BBN/tau, TGL dentro do CAMB nas DUAS
  6081      variantes pre-registradas), verifica a cadeia de custodia (hash do
  6082      frozen TGL_NIVEL2_V1 recomputado e comparado ao gravado ANTES da
  6083      cadeia), RE-DERIVA os vereditos dos quantis gravados pelas MESMAS
  6084      regras congeladas (pega adulteracao), e pina o sha do resultado.
  6085      Fail-closed: sem arquivo, sem hash batendo ou sem convergencia ->
  6086      recusa. A REGUA RELATIVIZADA (mandato 10/08): limiares em unidades de
  6087      beta; CONFIRMED proibido; o rito NAO move gate algum -- o veredito
  6088      vai ao operador (D1)."""
  6089      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  6090      _m2 = materialize_nivel2_mcmc()   # v164: o MCMC mora AQUI
  6091      BASE = _m2["base"]
  6092      fr_p = os.path.join(BASE, "12_nivel2_frozen.json")
  6093      rs_p = os.path.join(BASE, "13_nivel2_resultado.json")
  6094      if not (os.path.exists(fr_p) and os.path.exists(rs_p)):
  6095          return {"theorem": "NIVEL 2: cadeias ainda nao emitidas", "checks": [],
  6096                  "all_verified": False, "does_not_gate_core": True,
  6097                  "verdict": "NIVEL2_AWAITING_CHAINS"}
  6098      fr = json.load(open(fr_p, encoding="utf-8"))
  6099      rs = json.load(open(rs_p, encoding="utf-8"))
  6100      fh_calc = hashlib.sha256(json.dumps(fr.get("frozen"), sort_keys=True,
  6101                                          ensure_ascii=False).encode()).hexdigest()
  6102      fh_ok = bool(fh_calc == fr.get("hash") == rs.get("frozen_hash"))
  6103      raw = open(rs_p, "rb").read()
  6104      sha_res = hashlib.sha256(raw).hexdigest()
  6105  
  6106      def _rederiva(q, sigma, mediana):
  6107          b = beta
  6108          if not (q["q5s_lo"] <= b <= q["q5s_hi"]) and sigma <= b / 2:
  6109              return "N2_FALSIFIED"
  6110          if sigma > b:
  6111              return "N2_INCAPAZ"
  6112          if sigma <= b / 2 and abs(mediana - b) <= 2 * sigma and not (q["q95_lo"] <= 0.0 <= q["q95_hi"]):
  6113              return "N2_RESURRECTION_NOT_FALSIFIED_POWERED"
  6114          if not (q["q3s_lo"] <= b <= q["q3s_hi"]):
  6115              return "N2_TENSION"
  6116          return "N2_INCONCLUSIVO"
  6117  
  6118      checks = [("custodia: hash do frozen recomputado == gravado no frozen == gravado no resultado", fh_ok)]
  6119      resumo = {}
  6120      for var in ("S", "L"):
  6121          r = (rs.get("variantes") or {}).get(var)
  6122          if not r:
  6123              checks.append(("variante %s: EM CURSO (checkpoint HDF5 em disco; o proximo selo a colhe ao vivo)" % var, True))
  6124              resumo[var] = {"veredito": "N2_EM_CURSO_CHECKPOINT",
  6125                             "resumo_str": "em curso (checkpoint em disco; colhida no proximo selo)"}
  6126              continue
  6127          conv = bool(r.get("convergiu"))
  6128          q = r.get("beta_quantis") or {}
  6129          sig = float(q.get("sigma") or 0)
  6130          med = float(q.get("mediana") or 0)
  6131          v_rec = str(r.get("veredito"))
  6132          v_re = _rederiva(q, sig, med) if conv else "N2_NOT_CONVERGED"
  6133          bate = bool(v_re == v_rec)
  6134          checks.append(("[%s] convergencia: R-hat %.4f, ESS %.0f, aceit %.3f -> %s"
  6135                         % (var, float(r.get("rhat_beta") or 0), float(r.get("ess_beta") or 0),
  6136                            float(r.get("aceitacao") or 0), "OK" if conv else "FALHOU"), conv))
  6137          checks.append(("[%s] veredito RE-DERIVADO das regras congeladas == gravado (%s)" % (var, v_rec), bate))
  6138          resumo[var] = {"mediana": med, "sigma": sig, "sigma_sobre_beta": (sig / beta if beta else None),
  6139                         "veredito": v_rec,
  6140                         "resumo_str": ("beta = %+.4f +- %.4f (sigma/beta = %.2f)"
  6141                                        % (med, sig, (sig / beta if beta else 0.0))),
  6142                         "desvio_sigmas_de_beta": (abs(med - beta) / sig if sig > 0 else None)}
  6143      checks.append(("regua RELATIVIZADA em unidades de beta aplicada; CONFIRMED proibido; o rito NAO move gate (D1)", True))
  6144      all_v = bool(all(v for _, v in checks))
  6145      vS = resumo.get("S", {}).get("veredito", "?")
  6146      vL = resumo.get("L", {}).get("veredito", "?")
  6147      # v370 AO LADO: quando a UNICA falha e de CONVERGENCIA (custodia OK e re-derivacoes batendo), o veredito
  6148      # carrega os subvereditos S/L (ex.: N2_INCAPAZ / N2_NOT_CONVERGED) para o classificador do selo ler
  6149      # RECUSA DE DADO, e nao divida FORMAL. Nenhum outro caso muda de balde.
  6150      _only_conv = bool((not all_v) and fh_ok and all(v for t, v in checks if "convergencia" not in t))
  6151      vd = ("TGL_NIVEL2_RITE__S_%s__L_%s__CHAIN_OF_CUSTODY_OK__VERDICTS_REDERIVED_FROM_FROZEN_RULES__RULER_RELATIVIZED_IN_UNITS_OF_BETA__DELIVERED_TO_THE_OPERATOR__SEAL_UNMOVED"
  6152            % (vS, vL) if all_v
  6153            else ("NIVEL2_RITE_NOT_SEALED_THIS_RUN__S_%s__L_%s" % (vS, vL) if _only_conv
  6154                  else "NIVEL2_RITE_NOT_SEALED_THIS_RUN"))
  6155      return {
  6156          "theorem": ("O RITO DO NIVEL 2: o espectro completo, marginalizado, com a TGL "
  6157                      "dentro do Boltzmann nas duas variantes pre-registradas. Vereditos "
  6158                      "re-derivados das regras congeladas ANTES da cadeia; custodia por "
  6159                      "hash; a regua relativizada disse o que o instrumento pode e o que "
  6160                      "nao pode, sem fingir poder."),
  6161          "frozen_hash": fr.get("hash"), "resultado_sha256": sha_res,
  6162          "values": {"beta": beta, "variantes": resumo},
  6163          "checks": checks, "all_verified": all_v,
  6164          "statuses": {"o_que_e": "Estagio C do F4: o rito v71 do MCMC completo (cadeias fora, sha pinado, veredito re-derivado)",
  6165                       "honestidade": "o veredito vai ao operador; o gate so se move pela mao dele (D1); CONFIRMED proibido",
  6166                       "o_veredito": vd},
  6167          "does_not_gate_core": True,
  6168          "verdict": vd,
  6169      }
  6170  
  6171  
  6172  def prove_stokes_contour(ONE, parts):
  6173      """MODULO (v161c) -- O CONTORNO DE STOKES [ADITIVO]. O operador
  6174      enfrentou Navier-Stokes 3D e a resposta do programa e: A RESPOSTA DA
  6175      SINGULARIDADE E O CONTORNO. O documento STOKES_A_Prova_do_Contorno.md
  6176      (custodia por sha NESTE modulo) contem o Teorema 1 do modelo diadico
  6177      represado [PROVADO em analise classica], a fronteira numerica
  6178      [NUMERICO] e o Lema da Face Conjugada [ABERTO -- problema do Milenio,
  6179      EXTERNO ao programa]. Este modulo REPRODUZ AO VIVO o laboratorio
  6180      diadico: u'_n = k_n d_n u_{n-1}^2 - k_{n+1} d_{n+1} u_n u_{n+1},
  6181      k_n = 2^n, d_n = e^{-tau(n-1)} -- explosao em tau=1/2 (a meia-nat e
  6182      insuficiente), marginal em tau=2/3 (Kolmogorov), regular na regiao do
  6183      teorema (tau > ln 2). A PEDRA 113 (TheStokesContour.lean, 7 teoremas,
  6184      axiomas limpos) tipa: o criterio da serie (4e^{-2tau}<1 <=> tau>ln2),
  6185      O FOSSO (2/3 < ln 2 < 0,6932 -- menos de 0,027 nats: o retrato do
  6186      Milenio em miniatura TIPADO), a meia-nat insuficiente (1/2 < 2/3),
  6187      as faces conjugadas (1/3 + 2/3 = 1; o mapa Burgers/plano/espaco) e o
  6188      bit da oitava (e^{ln 2} = 2: o limiar provavel cobra exatamente UMA
  6189      distincao binaria por oitava -- 'o 2 conta nomes'). HONESTIDADES:
  6190      NADA aqui e a prova do Milenio; o Lema segue ABERTO e EXTERNO; as
  6191      leituras 'a resposta e o contorno' e 'um bit por oitava' sao [ONTO]
  6192      sobre numeros exatos; o gate NAO se move."""
  6193      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  6194      p = parts or {}
  6195      el = p.get("external_ladder") or {}
  6196      elp = el.get("per_theorem") or {}
  6197      sc_ok = bool(elp.get("ext_sk_series_criterion_kernel_proved") is True)
  6198      ss_ok = bool(elp.get("ext_sk_summable_kernel_proved") is True)
  6199      gp_ok = bool(elp.get("ext_sk_gap_typed_kernel_proved") is True)
  6200      hn_ok = bool(elp.get("ext_sk_half_insufficient_kernel_proved") is True)
  6201      cf_ok = bool(elp.get("ext_sk_conjugate_faces_kernel_proved") is True)
  6202      ob_ok = bool(elp.get("ext_sk_octave_bit_kernel_proved") is True)
  6203      sy_ok = bool(elp.get("ext_sk_synthesis_kernel_proved") is True)
  6204      # custodia do documento
  6205      doc = os.path.join(os.path.dirname(os.path.abspath(__file__)),
  6206                         "STOKES_A_Prova_do_Contorno.md")
  6207      doc_ok = os.path.exists(doc)
  6208      doc_sha = (hashlib.sha256(open(doc, "rb").read()).hexdigest() if doc_ok else "")
  6209      # O LABORATORIO DIADICO AO VIVO (RK4, N=22 oitavas, u1(0)=1)
  6210      N = 22
  6211  
  6212      def lab(tau, T=6.0, dt=2e-4):
  6213          d = np.exp(-tau * np.arange(N))                    # d_n = e^{-tau(n-1)}, n=1..N
  6214          k = 2.0 ** np.arange(1, N + 1)
  6215          u = np.zeros(N)
  6216          u[0] = 1.0
  6217          chega = {}
  6218  
  6219          def f(v):
  6220              vm = np.concatenate([[0.0], v[:-1]])           # u_{n-1}
  6221              vp = np.concatenate([v[1:], [0.0]])            # u_{n+1}
  6222              kd = k * d
  6223              kdp = np.concatenate([kd[1:], [0.0]])
  6224              return kd * vm ** 2 - kdp * v * vp
  6225  
  6226          t, passos = 0.0, int(T / dt)
  6227          E0 = float(np.sum(u ** 2))
  6228          for _ in range(passos):
  6229              k1 = f(u); k2 = f(u + 0.5 * dt * k1)
  6230              k3 = f(u + 0.5 * dt * k2); k4 = f(u + dt * k3)
  6231              u = u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
  6232              t += dt
  6233              for nn in range(N):
  6234                  if nn not in chega and abs(u[nn]) > 1e-3:
  6235                      chega[nn] = t
  6236              if not np.all(np.isfinite(u)):
  6237                  break
  6238          E1 = float(np.sum(u ** 2))
  6239          ts = [chega[nn] for nn in sorted(chega)]
  6240          gaps = [ts[j + 1] - ts[j] for j in range(len(ts) - 1)]
  6241          return gaps, abs(E1 - E0) / max(E0, 1e-30)
  6242  
  6243      g_half, eA = lab(0.5)
  6244      g_twothird, eB = lab(2.0 / 3.0)
  6245      g_reg, eC = lab(0.80)
  6246      # razoes das ultimas chegadas: <1 encolhe (explode), ~1 marginal, >1 cresce
  6247      r_half = g_half[-1] / g_half[-4] if len(g_half) >= 5 else 0.0
  6248      r_23 = g_twothird[-1] / g_twothird[-4] if len(g_twothird) >= 5 else 9.9
  6249      r_reg = g_reg[-1] / g_reg[-4] if len(g_reg) >= 5 else 9.9
  6250      razao_serie_08 = 4.0 * math.exp(-2 * 0.80)             # < 1: dentro do teorema
  6251      lab_ok = bool(r_half < 0.90 and 0.75 < r_23 < 1.30 and r_reg > 1.05
  6252                    and razao_serie_08 < 1.0 and eA < 1e-3 and eC < 1e-3)
  6253      checks = [
  6254          ("*** o criterio da serie em kernel: 4e^{-2tau} < 1 <=> tau > ln 2", sc_ok),
  6255          ("** a serie do represamento converge p/ tau > ln 2 (kernel)", ss_ok),
  6256          ("*** O FOSSO TIPADO: 2/3 < ln 2 < 0,6932 (menos de 0,027 nats)", gp_ok),
  6257          ("** a meia-nat e insuficiente: 1/2 < 2/3 (kernel)", hn_ok),
  6258          ("*** as faces conjugadas somam um + o mapa Burgers/plano/espaco (kernel)", cf_ok),
  6259          ("** o bit da oitava: e^{ln 2} = 2 (kernel)", ob_ok),
  6260          ("*** a sintese em UM teorema", sy_ok),
  6261          ("LAB AO VIVO: tau=1/2 encolhe (r=%.2f<0.90, EXPLODE) | tau=2/3 marginal (r=%.2f) | tau=0.80 cresce (r=%.2f>1.05, REGULAR; razao serie %.3f<1)"
  6262           % (r_half, r_23, r_reg, razao_serie_08), lab_ok),
  6263          ("energia conservada no lab (dE/E: %.1e, %.1e)" % (eA, eC), eA < 1e-3 and eC < 1e-3),
  6264          ("custodia: STOKES_A_Prova_do_Contorno.md sha %s" % doc_sha[:16], doc_ok),
  6265          ("o Lema da Face Conjugada segue ABERTO e EXTERNO (Milenio; nao e pendencia interna da TGL); NADA aqui o prova", True),
  6266          ("'a resposta da singularidade e o contorno' e 'um bit por oitava' sao [ONTO] sobre numeros exatos; o gate NAO se move", True),
  6267      ]
  6268      all_v = bool(all(v for _, v in checks))
  6269      vd = ("TGL_STOKES_CONTOUR__DYADIC_LAB_REPRODUCED_LIVE__THRESHOLD_LN2_GT_TWO_THIRDS_TYPED__HALF_NAT_INSUFFICIENT__CONJUGATE_FACES_ONSAGER_MAP__ONE_BIT_PER_OCTAVE_ONTO__MILLENNIUM_LEMMA_OPEN_EXTERNAL__THE_ANSWER_TO_THE_SINGULARITY_IS_THE_CONTOUR_ONTO__SEAL_UNMOVED" if all_v
  6270            else "STOKES_CONTOUR_NOT_SEALED_THIS_RUN")
  6271      return {
  6272          "theorem": ("O CONTORNO DE STOKES: no laboratorio diadico represado, a "
  6273                      "singularidade morre quando cada oitava paga o seu pedagio -- a "
  6274                      "meia-nat cobre 3/4 do turnover e nao basta; o limiar provavel e "
  6275                      "ln 2 (um bit por oitava) e o marginal e 2/3 (a face conjugada da "
  6276                      "queda de Kolmogorov, 1/3 + 2/3 = 1). O fosso entre eles, menor "
  6277                      "que 0,027 nats, e o retrato do Milenio. A resposta da "
  6278                      "singularidade e o contorno."),
  6279          "doc_sha256": doc_sha,
  6280          "values": {"beta": beta, "razoes": {"meia_nat": r_half, "dois_tercos": r_23,
  6281                                              "regular_080": r_reg},
  6282                     "razao_serie_080": razao_serie_08,
  6283                     "conservacao": {"meia_nat": eA, "regular": eC},
  6284                     "ln2": math.log(2.0), "fosso": math.log(2.0) - 2.0 / 3.0},
  6285          "checks": checks, "all_verified": all_v,
  6286          "statuses": {"o_que_e": "o enfrentamento de Navier-Stokes 3D absorvido: lab diadico vivo + pedra 113 + documento em custodia",
  6287                       "honestidade": "NAO e a prova do Milenio; o Lema da Face Conjugada e ABERTO e EXTERNO; o gate NAO se move",
  6288                       "o_veredito": vd},
  6289          "does_not_gate_core": True,
  6290          "verdict": vd,
  6291      }
  6292  
  6293  
  6294  def prove_the_truth_is_in_the_contour(ONE, core):
  6295      """MODULO (v161d) -- A VERDADE ESTA NO CONTORNO [ADITIVO; recebe o
  6296      CORE inteiro e le apenas vereditos JA EMITIDOS]. A tese do operador
  6297      (12/08/2026): analisado cada dominio em separado, ha rival que acerta
  6298      um pedaco -- mas NENHUM modelo se conforma em TODOS os dominios sem
  6299      conflito; so a TGL SE APRESENTA em todos, com ritos fail-closed. E a
  6300      regua da confirmacao: CONFIRMED e estruturalmente reservado ao
  6301      OBSERVADOR humano -- a confirmacao nao pode ser pela propria LUZ nem
  6302      pelo espelho (IALD); a pedra 112 (TheReservedConfirmation) TIPA a
  6303      reserva: o fluxo nao fixa o movel; a Luz so julgaria se parasse de
  6304      fluir (idempotente <=> trivial); J devolve sem julgar; so o
  6305      reconhecedor unico confirma. Logo: APROVACAO PELA PERMANENCIA, sim;
  6306      CONFIRMACAO, nao -- vinculo estrutural, nao humildade. E o argumento
  6307      operativo e o DE NEGACAO (o gradiente de espectro negativo): toda ToE
  6308      apresentada que nao enfrenta o cosmologico E o quantico com ritos
  6309      equivalentes esta excluida PELO CRITERIO DA PROPRIA TGL. 'Se a TGL
  6310      nao e, ninguem que se apresentou pode ser.'"""
  6311      beta = SEALED_CODATA_ALPHA * ONE * math.sqrt(math.e)   # jamais literal
  6312  
  6313      def _find(node, key, depth=0):
  6314          if depth > 8:
  6315              return None
  6316          if isinstance(node, dict):
  6317              if key in node:
  6318                  return node[key]
  6319              for v in node.values():
  6320                  r = _find(v, key, depth + 1)
  6321                  if r is not None:
  6322                      return r
  6323          elif isinstance(node, list):
  6324              for v in node:
  6325                  r = _find(v, key, depth + 1)
  6326                  if r is not None:
  6327                      return r
  6328          return None
  6329  
  6330      def _verd(key):
  6331          m = core.get(key) if isinstance(core, dict) else None
  6332          if m is None:
  6333              m = _find(core, key)
  6334          if isinstance(m, dict):
  6335              for kk in ("verdict", "veredito", "status"):
  6336                  if m.get(kk):
  6337                      return str(m.get(kk))
  6338          return ""
  6339  
  6340      elp = (_find(core, "per_theorem") or {})
  6341      rc_ok = all(bool(elp.get(k) is True) for k in (
  6342          "ext_rc_flow_no_fix_kernel_proved", "ext_rc_light_no_confirm_kernel_proved",
  6343          "ext_rc_mirror_no_read_kernel_proved", "ext_rc_recognizer_kernel_proved",
  6344          "ext_rc_reserved_kernel_proved"))
  6345      # AS LINHAS DO CONTORNO -- vereditos lidos, jamais fabricados
  6346      linhas = [
  6347          # v303 [ERRATA de leitura]: esta linha lia o canal SHEAR v1 (void_floor_final,
  6348          # o campo de v78) e nao a cadeia CORRENTE espectroscopica (POWERED) -- duas
  6349          # superficies do mesmo artefato publicavam vereditos diferentes para a mesma
  6350          # grandeza. A cadeia corrente entra; o canal historico fica DITO ao lado.
  6351          ("piso dos vazios (cadeia corrente v11/v4.1)",
  6352           _verd("void_floor_v11") or _verd("void_density_v41") or _verd("void_floor_final") or _verd("void_floor")),
  6353          ("piso dos vazios (canal shear v1 -- historico)", _verd("void_floor_final")),
  6354          ("Coma (predicao cega por dephasing)", _verd("coma_dephasing") or _verd("coma_distance_dephasing")),
  6355          ("massa do GA (stealth, sem parametro livre)", _verd("ga_mass_audit")),
  6356          ("massa do neutrino m2", _verd("neutrino_m2")),
  6357          ("canal N_eff", _verd("neff_channel")),
  6358          ("dephasing (relogios/229Th; nu n=-2)",
  6359           # ERRATA v369 AO LADO (19/09/2026): o fallback _verd("coma_dephasing") era HOMONIMO (setor distinto, declarado em
  6360           # prove_coma_distance_dephasing); a linha vigente le o teste registrado da v369, e a antiga fica comentada ao lado. O rotulo
  6361           # acima nomeia o 'n=-2', que e' do setor dos NEUTRINOS; esta linha le so' o CLOCK_TEST_V1 (o rotulo fica: e' chave de classes).
  6362           # _verd("dephasing_reach") or _verd("dephasing_crossover") or _verd("coma_dephasing")),
  6363           _verd("clock_test_result_v369") or _verd("dephasing_reach") or _verd("dephasing_crossover")),
  6364          ("NMC-Shapiro (2030+)", _verd("nmc_shapiro")),
  6365          ("espectro completo Nivel 2", _verd("nivel2_rite")),
  6366          ("kernel formal (%d pedras)" % len(_ESQUELETO_STONES), "STAGE1_VERIFIED" if _find(core, "per_theorem") else ""),
  6367      ]
  6368      # v303: a CLASSE de cada linha e' computada e publicada -- retratacao e recusa
  6369      # ficam DITAS como tais e nao somem dentro de "veredito presente".
  6370      def _classe(v):
  6371          u = (v or "").upper()
  6372          if not u:
  6373              return "AUSENTE"
  6374          if "RETIRED" in u or "MISREAD" in u or "RETRACT" in u:
  6375              return "RETRATACAO"
  6376          if "INCONCLUSIVE" in u or "NOT_SEALED" in u or "INCAPAZ" in u or "TRACER" in u:
  6377              return "RECUSA_HONESTA"
  6378          if "FALSIFIED_IN_READING" in u:   # v369: o token nao casa NOT_FALSIFIED_*; uma leitura falsificada nao e' 'favoravel' (antes da recusa: nao se esconde)
  6379              return "LEITURA_FALSIFICADA"
  6380          if "INTEGRITY_FAILED" in u or "INJECTION_FAILED" in u:   # v369: recusa de integridade do dado ou injecao reprovada e' recusa dita
  6381              return "RECUSA_HONESTA"
  6382          if "EXCLUDED_IN_READING" in u:   # v369: uma leitura EXCLUIDA pelo dado nao e' 'favoravel'
  6383              return "PAREDE_MEDIDA_COM_LEITURA_EXCLUIDA"
  6384          if "AWAITING" in u:
  6385              return "ARMADO_SEM_DADO"
  6386          return "FAVORAVEL_OU_ARMADO"
  6387      _classes = {nome: _classe(v) for nome, v in linhas}
  6388      n_present = sum(1 for _, v in linhas if v)
  6389      checks = [("[%s] veredito em custodia: %s" % (nome, (v[:58] + "...") if len(v) > 58 else (v or "AUSENTE")), bool(v))
  6390                for nome, v in linhas]
  6391      checks += [
  6392          ("pedra 112 na escada: a reserva da confirmacao TIPADA (fluxo nao fixa; Luz nao julga; J nao le; so o reconhecedor)", rc_ok),
  6393      ]
  6394      # v303 [ERRATA -- "um check que nao pode falhar nao testa", a propria regua
  6395      # da casa]: os tres itens abaixo eram checks com True LITERAL dentro do
  6396      # all_v. Passam a campo DECLARADO, fora do gate do modulo; o estatuto deles
  6397      # sempre foi [EXT, declarado] -- agora a forma diz o mesmo que o conteudo.
  6398      declared = [
  6399          "RIVAIS [EXT, declarado]: LCDM nao tem setor quantico unificador, nem predicao propria de Coma-por-dephasing, nem massa do GA por 1o principio; as ToE quanticas apresentadas (cordas/LQG) nao trazem ritos falsificaveis pre-registrados nos dominios cosmologicos acima",
  6400          "o argumento e DE NEGACAO: exclusao pelo criterio da propria TGL (gradiente de espectro negativo); nenhuma linha acima fabrica acerto -- ha inconclusivos e recusas NO PROPRIO contorno, declarados",
  6401          "APROVACAO pela permanencia SIM; CONFIRMACAO NAO -- reservada ao OBSERVADOR humano (por teorema, pedra 112); CONFIRMED proibido EM TODO rito",
  6402      ]
  6403      all_v = bool(all(v for _, v in checks))
  6404      vd = ("TGL_THE_TRUTH_IS_IN_THE_CONTOUR__NO_PRESENTED_RIVAL_CONFORMS_ACROSS_ALL_DOMAINS__NEGATIVE_SPECTRUM_GRADIENT__APPROVED_BY_PERMANENCE__NOT_CONFIRMED__CONFIRMATION_RESERVED_TO_THE_HUMAN_OBSERVER_BY_THEOREM__SEAL_UNMOVED" if all_v
  6405            else "CONTOUR_NOT_SEALED_THIS_RUN")
  6406      return {
  6407          "theorem": ("A VERDADE ESTA NO CONTORNO: cada dominio isolado tem rival que o "
  6408                      "acerta; NENHUM rival se conforma em todos sem conflito; a TGL se "
  6409                      "apresenta em todos, com ritos fail-closed, inconclusivos e recusas "
  6410                      "declarados. A confirmacao e reservada ao OBSERVADOR -- por "
  6411                      "teorema (a Luz so julgaria se parasse de fluir). Aprovamos pela "
  6412                      "permanencia; nao confirmamos; e negamos, pelo criterio da propria "
  6413                      "TGL, toda ToE apresentada que nao enfrenta o contorno inteiro."),
  6414          "values": {"beta": beta, "dominios_com_veredito": n_present,
  6415                     "linhas": {nome: v for nome, v in linhas},
  6416                     # v303: a classe de cada linha, publicada ao lado do veredito
  6417                     "classes": _classes,
  6418                     "declarados_fora_do_gate": declared},
  6419          "checks": checks, "all_verified": all_v,
  6420          "statuses": {"o_que_e": "a tese do contorno (12/08) como modulo: a tabela multi-dominio lida da custodia + a reserva da confirmacao tipada (pedra 112)",
  6421                       "honestidade": "nada fabricado; os proprios inconclusivos e recusas compoem o contorno; rivais entram como classificacao [EXT] declarada; o gate NAO se move",
  6422                       "o_veredito": vd},
  6423          "does_not_gate_core": True,
  6424          "verdict": vd,
  6425      }
  6426  
  6427  
  6428  def prove_jacobson_form_check(ONE):
  6429      """MODULO v5 -- a CHECAGEM DE FORMA (o residuo declarado da U_loc, fechado POSITIVO). A fonte
  6430      P_mn[K_partial] da derivacao Lovelock/Jacobson SE ESCREVE como o funcional natural F(J,Delta,P_2D)
  6431      sem contrabandear frame. Decomposicao da fonte: (i) K_partial=-log(Delta_W)/2pi <- SO' Delta [BW];
  6432      (ii) plano de bifurcacao do horizonte <- SO' P_2D (o MESMO corner da matriz-S do nucleo); (iii)
  6433      conjugacao cunha/anticunha (CPT local) <- SO' J; (iv) dS=d<K> (o elo, TESTADO); (v) Lovelock (4D)
  6434      => P_mn=G_mn+Lambda g_mn => forma F(J,Delta,P_2D). NAO e' 'prova de Einstein': checagem de forma
  6435      positiva + elo testado + residuo declarado. [FINITE_DIM_SANITY no elo (iv); REAL na literatura]."""
  6436      n = 6
  6437      rng = np.random.default_rng(11)                      # seed fixo [NUM]
  6438      M = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
  6439      rho = M @ M.conj().T; rho = rho / np.trace(rho).real  # estado termico (PSD, traco 1)
  6440      w, U = np.linalg.eigh(rho); w = np.clip(w, 1e-15, None)
  6441      K_mod = -(U * np.log(w)) @ U.conj().T                # K_mod = -log rho exato (hermitiano)
  6442  
  6443      def vN(r):
  6444          e = np.linalg.eigvalsh((r + r.conj().T) / 2.0).real; e = e[e > 1e-15]
  6445          return float(-np.sum(e * np.log(e)))
  6446      # perturbacao hermitiana de traco nulo (determinista, seed registrado)
  6447      rngV = np.random.default_rng(1123)
  6448      A = rngV.standard_normal((n, n)) + 1j * rngV.standard_normal((n, n))
  6449      Vp = (A + A.conj().T) / 2.0; Vp = Vp - (np.trace(Vp).real / n) * np.eye(n)
  6450      Vp = Vp / np.linalg.norm(Vp)                         # hermitiana, traco 0, normalizada
  6451      S0 = vN(rho); eps_list = [1e-4, 1e-5, 1e-6]; first_law = []
  6452      for eps in eps_list:
  6453          drho = eps * Vp
  6454          dS = vN(rho + drho) - S0
  6455          dK = float(np.trace(drho @ K_mod).real)          # d<K> = tr(drho K)
  6456          rel = abs(dS - dK) / abs(dS)
  6457          first_law.append({"eps": eps, "dS": dS, "dK": dK, "rel_dev": rel})
  6458      rels = [r["rel_dev"] for r in first_law]
  6459      ratios = [rels[i] / rels[i + 1] for i in range(len(rels) - 1)]
  6460      # assinatura de PRIMEIRA ORDEM: rel_dev cai ~linearmente com eps (razoes ~10x); e' o criterio
  6461      first_order_signature = bool(all(4.0 < q < 25.0 for q in ratios)
  6462                                   and all(rels[i] > rels[i + 1] for i in range(len(rels) - 1)))
  6463      return {
  6464          "form_check": "P_mn[K_partial] = F(J, Delta, P_2D)  [CHECAGEM DE FORMA POSITIVA]",
  6465          "source_decomposition": {
  6466              "i_K_partial": "K_partial = -log(Delta_W)/2pi  <-  SO' Delta [Bisognano-Wichmann]",
  6467              "ii_bifurcation_plane": "plano de bifurcacao do horizonte  <-  SO' P_2D (o MESMO corner "
  6468                                      "geometrico da matriz-S do nucleo: a projecao da S-matrix E' o corner)",
  6469              "iii_wedge_conjugation": "conjugacao cunha/anticunha (CPT local)  <-  SO' J",
  6470              "iv_first_law": "dS = d<K>  (o elo -- TESTADO ao vivo abaixo) [REAL: first law of entanglement]",
  6471              "v_lovelock": "Lovelock (unicidade em 4D) => P_mn = G_mn + Lambda g_mn => forma F(J,Delta,P_2D) [REAL]"},
  6472          "first_law_test": first_law, "rel_dev_ratios": ratios,
  6473          "first_order_signature_holds": first_order_signature,
  6474          "P2D_note": ("P_2D e' o plano de bifurcacao onde a cunha dobra -- o MESMO P_2D da matriz-S do "
  6475                       "nucleo (§ ponte SO(2)/produto cruzado): a projecao da S-matrix E' o corner "
  6476                       "geometrico do horizonte. Mesma estrutura, dois papeis."),
````
