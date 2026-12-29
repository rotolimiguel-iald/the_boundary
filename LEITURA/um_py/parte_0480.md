<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 480 de 484 · reading edition, part 480 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 432.687 a 433.264 do um.py; bytes [74184421, 74260292) da fonte (o original exato desta faixa: `curl -L -r 74184421-74260291 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0479.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0481.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0480.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
432687          core["ledger_errata_v386"] = ledger_errata_v386(core, core["ramo_b_preregistration_v386"])   # v386: a errata ao lado, com o verbatim do operador de 17:11:36 UTC por sha256
432688      except Exception as _e386:
432689          core["ledger_errata_v386"] = {"verdict": "TGL_LEDGER_ERRATA_V386__NOT_SEALED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e386)[:400], "does_not_gate_core": True}
432690      print("   [v386] a errata ao lado de R6 e a cobranca F2b (o livro v383 intacto): %s" % core["ledger_errata_v386"]["verdict"])
432691      try:   # v404: a ERRATA AO LADO da cobranca F2b (o canal do ramo B do ringdown retirado antes do dado), lida logo depois da errata ao lado de R6 da v386 (o V1 do ramo B, a errata da v386 e o livro da v383 ja' no core; licao da 1a tentativa do rito, 28/10/2026: chamada logo depois do Jo8v32 lia um core sem eles e recusava); o V1 (v386) e o registro ramo_b_preregistration_v386 NAO sao tocados; excecao vira AVISO visivel, nunca derruba o rito
432692          _f2b404 = f2b_errata_v404(core)
432693          _f2v404 = _f2b404.get("values") or {}
432694          print("ERRATA DE F2b [v404 -- o canal F2b (ramo B do ringdown) retirado antes do dado, AO LADO; o V1 segue congelado por hash e lido como antes; [REAL] a calibracao A (NOT_BLIND) e a previsao do par lidas do V1; [INPUT] a leitura do operador; nenhum desfecho; o conjunto D nao e' aberto]:")
432695          print("  calibracao A = %s [%s ; %s] ; previsao do par = %s ; fora do intervalo = %s ; cobrancas v383 = %s ; estado do canal = %s" % (_f2v404.get("calibracao_A_central"), _f2v404.get("calibracao_A_inferior"), _f2v404.get("calibracao_A_superior"), _f2v404.get("previsao_do_par"), _f2v404.get("previsao_fora_do_intervalo_de_A"), _f2v404.get("n_cobrancas_v383"), _f2b404.get("F2b_status_now")))
432696          print("  >>> %s <<<\n" % _f2b404["verdict"])
432697          if _f2b404.get("all_verified") is not True:
432698              print("   [v404] RECUSA: a errata de F2b nao selou (uma checagem falhou): o canal fica como antes e o conferidor para o rito (fail-closed; resultado honesto, nao se mascara): %r" % ([c_["id"] for c_ in ((_f2b404.get("mechanics") or {}).get("checks") or []) if not c_["ok"]],))
432699      except Exception as _e404c:
432700          print("   [v404] AVISO: a errata de F2b nao rodou: %r" % (_e404c,))
432701      try:   # v387: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
432702          core["retrodiction_reading_v387"] = retrodiction_reading_v387()   # v387 [ao lado do gate]
432703      except Exception as _e387:
432704          core["retrodiction_reading_v387"] = {"verdict": "TGL_RETRODICTION_READING_V387__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e387)[:400], "does_not_gate_core": True}
432705      print("   [v387] a lei da prova: retrodicao sem ajuste (novidade de uso); o token do Coma e o frozen v141 como registro: %s" % core["retrodiction_reading_v387"]["verdict"])
432706      try:   # v387: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
432707          core["hubble_ratio_v387"] = hubble_ratio_v387(core)   # v387 [ao lado do gate]
432708      except Exception as _e387:
432709          core["hubble_ratio_v387"] = {"verdict": "TGL_HUBBLE_RATIO_V387__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e387)[:400], "does_not_gate_core": True}
432710      print("   [v387] a razao de Hubble (Fase 9) pre-registrada por hash (nada aberto): %s" % core["hubble_ratio_v387"]["verdict"])
432711      try:   # v387: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
432712          core["primordial_v387"] = primordial_v387(core)   # v387 [ao lado do gate]
432713      except Exception as _e387:
432714          core["primordial_v387"] = {"verdict": "TGL_PRIMORDIAL_V387__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e387)[:400], "does_not_gate_core": True}
432715      print("   [v387] beta na era da radiacao (Fase 8) pre-registrada por hash (nada aberto): %s" % core["primordial_v387"]["verdict"])
432716      try:   # v387: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
432717          core["three_stress_tests_v387"] = three_stress_tests_v387(core)   # v387 [ao lado do gate]
432718      except Exception as _e387:
432719          core["three_stress_tests_v387"] = {"verdict": "TGL_THREE_STRESS_TESTS_V387__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e387)[:400], "does_not_gate_core": True}
432720      print("   [v387] os tres testes de estresse, conjuntos (ritos, kernel, GPU; P1 contada, P2 nao determinada): %s" % core["three_stress_tests_v387"]["verdict"])
432721      try:   # v388: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
432722          core["beta_runs_bounded_below_v388"] = beta_runs_bounded_below_v388(core)   # v388 [ao lado do gate]
432723      except Exception as _e388:
432724          core["beta_runs_bounded_below_v388"] = {"verdict": "TGL_BETA_RUNS_BOUNDED_BELOW_V388__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e388)[:400], "does_not_gate_core": True}
432725      print("   [v388] beta corre com a escala, limitado inferiormente (a pedra; o piso no infravermelho): %s" % core["beta_runs_bounded_below_v388"]["verdict"])
432726      try:   # v388: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
432727          core["hubble_ratio_opening_v388"] = hubble_ratio_opening_v388(core)   # v388 [ao lado do gate]
432728      except Exception as _e388:
432729          core["hubble_ratio_opening_v388"] = {"verdict": "TGL_HUBBLE_RATIO_OPENING_V388__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e388)[:400], "does_not_gate_core": True}
432730      print("   [v388] a Fase 9 aberta pela funcao congelada (o resultado por hash; a funcao reexecutada): %s" % core["hubble_ratio_opening_v388"]["verdict"])
432731      try:   # v397: o REGISTRO do resultado do Teste da Unica Palavra (Fase 9 V2-c1, aberto UMA vez em 23/10/2026), lido por sha256 junto com os tres recibos, AO LADO do V1 (o V1 fica); nenhum sigma novo; excecao vira AVISO visivel (all_verified False), nunca derruba o rito
432732          core["teste_de_veracidade_fase9_v397"] = _v392_registro(_V397_VERACIDADE_SPEC, core)   # v397 [ao lado do gate]
432733      except Exception as _e397:
432734          core["teste_de_veracidade_fase9_v397"] = {"verdict": "TGL_FASE9_VERACIDADE_V397__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED", "all_verified": False, "error": repr(_e397)[:400], "does_not_gate_core": True}
432735      print("   [v397] o Teste da Unica Palavra (Fase 9 V2-c1, aberto uma vez em 23/10), lido por hash ao lado do V1 (nenhum sigma novo): %s" % core["teste_de_veracidade_fase9_v397"]["verdict"])
432736      try:   # v389: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
432737          core["text_label_errata_v389"] = text_label_errata_v389(core)   # v389 [ao lado do gate; texto e rotulo]
432738      except Exception as _e389:
432739          core["text_label_errata_v389"] = {"verdict": "TGL_TEXT_LABEL_ERRATA_V389__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNTOUCHED", "all_verified": False, "error": repr(_e389)[:400], "does_not_gate_core": True}
432740      print("   [v389] as erratas de texto e rotulo do exame da v388 (nenhum calculo, nenhum kernel): %s" % core["text_label_errata_v389"]["verdict"])
432741      try:   # v390: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
432742          core["fundacao_v390"] = fundacao_v390(core)   # v390 [ao lado do gate; o fecho LOGICO do GLOBAL_LIFT]
432743      except Exception as _e390:
432744          core["fundacao_v390"] = {"verdict": "TGL_FUNDACAO_V390__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED", "all_verified": False, "error": repr(_e390)[:400], "does_not_gate_core": True}
432745      print("   [v390] a Fundacao -- a superposicao e' a passagem; a clausula agape (o fecho LOGICO do GLOBAL_LIFT): %s" % core["fundacao_v390"]["verdict"])
432746      try:   # v391: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
432747          core["estatuto_da_prova_v391"] = estatuto_da_prova_v391(core)   # v391 [ao lado do gate; o estatuto da prova: provada; a confirmacao recusada e' creditacao]
432748      except Exception as _e391:
432749          core["estatuto_da_prova_v391"] = {"verdict": "TGL_ESTATUTO_DA_PROVA_V391__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED", "all_verified": False, "error": repr(_e391)[:400], "does_not_gate_core": True}
432750      print("   [v391] o estatuto da prova -- provada; a confirmacao recusada e' creditacao, nao validade: %s" % core["estatuto_da_prova_v391"]["verdict"])
432751      try:   # v392: uma excecao aqui vira AVISO visivel (all_verified False), nunca derruba o rito
432752          core["pedras_v392"] = pedras_v392(core)   # v392 [ao lado do gate; as 14 pedras do kernel]
432753          core["varredura_e_sorry_v392"] = varredura_e_sorry_v392(core)   # v392 [ao lado do gate; varredura recursiva e detector de sorry]
432754      except Exception as _e392:
432755          core["pedras_v392"] = {"verdict": "TGL_PEDRAS_V392__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED", "all_verified": False, "error": repr(_e392)[:400], "does_not_gate_core": True}
432756          core["varredura_e_sorry_v392"] = {"verdict": "TGL_VARREDURA_E_SORRY_V392__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED", "all_verified": False, "error": repr(_e392)[:400], "does_not_gate_core": True}
432757      print("   [v392] as %d pedras do kernel: %s | varredura recursiva e detector de sorry: %s" % (len(_V392_PEDRAS), core["pedras_v392"]["verdict"], core["varredura_e_sorry_v392"]["verdict"]))
432758      try:   # v392: os registros por spec (erratas, cunhagens, Bancada, atrator, neutrinos, cobertura): excecao vira AVISO visivel
432759          _n392 = _v392_rodar_registros(core)
432760          print("   [v392] registros por spec: %d (selados %d)" % (len(_n392), sum(1 for k_ in _n392 if (core.get(k_) or {}).get("all_verified") is True)))
432761      except Exception as _e392b:
432762          print("   [v392] AVISO: os registros por spec nao rodaram: %r" % (_e392b,))
432763      try:   # v393: a regra e o coracao (3 pedras, consumidor real, selo do coracao) e os registros por spec; excecao vira AVISO visivel, nunca derruba o rito
432764          regra_v393(core)   # v393 [ao lado do gate; as 3 pedras, o consumidor real com a regra, o coracao e o selo gravitacional]
432765          _n393 = _v393_rodar_specs(core)   # v393 [as 4 cunhagens do operador, verbatim embutido]
432766          print("   [v393] a regra e o coracao: pedras %s | consumidor %s | coracao %s | registros %d (selados %d)" % (core["pedras_v393"]["verdict"], core["regra_consumidor_v393"]["verdict"], core["coracao_e_selo_gravitacional_v393"]["verdict"], len(_n393), sum(1 for k_ in _n393 if (core.get(k_) or {}).get("all_verified") is True)))
432767      except Exception as _e393:
432768          print("   [v393] AVISO: a regra e o coracao nao rodaram: %r" % (_e393,))
432769      try:   # v394: tempo/frequencia (M2), regra quadratica, rede de Fock/Takesaki/Maxwell e os registros por spec (cunhagens, cobertura); excecao vira AVISO visivel, nunca derruba o rito
432770          _v394_result = tempo_frequencia_v394(core)
432771          print("   [v394] tempo/frequencia: %s" % _v394_result["verdict"])
432772          _quadratic_result = regra_quadratica_v394(core)
432773          print("   [v394] regra quadratica: %s" % _quadratic_result["verdict"])
432774          _network_result = rede_fock_v394(core)
432775          print("   [v394] rede Fock: %s" % _network_result["verdict"])
432776          _n394 = _v394_rodar_specs(core)   # v394 [as cunhagens do operador de 14 a 19/10 e a cobertura exata do Audit]
432777          print("   [v394] registros por spec: %d (selados %d)" % (len(_n394), sum(1 for k_ in _n394 if (core.get(k_) or {}).get("all_verified") is True)))
432778      except Exception as _e394:
432779          print("   [v394] AVISO: o tempo/frequencia, a regra quadratica, a rede ou os registros v394 nao rodaram: %r" % (_e394,))
432780      try:   # v395: os registros por spec da v395 (as quatro falas do operador de 21/10, lidas junto com o psibit_v395 da fractalizacao, e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432781          _n395 = _v395_rodar_specs(core)
432782          print("   [v395] o modo psionico (psibit, lido na fractalizacao do Um): %s | registros por spec: %d (selados %d)" % ((core.get("psibit_v395") or {}).get("verdict"), len(_n395), sum(1 for k_ in _n395 if (core.get(k_) or {}).get("all_verified") is True)))
432783      except Exception as _e395b:
432784          print("   [v395] AVISO: os registros por spec da v395 nao rodaram: %r" % (_e395b,))
432785      try:   # v396: os registros por spec da v396 (as tres falas do operador de 22/10, lidas junto com a testemunha_estatica_v396, e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432786          _n396 = _v396_rodar_specs(core)
432787          print("   [v396] a testemunha estatica (o psion habita a fronteira): %s | registros por spec: %d (selados %d)" % ((core.get("testemunha_estatica_v396") or {}).get("verdict"), len(_n396), sum(1 for k_ in _n396 if (core.get(k_) or {}).get("all_verified") is True)))
432788      except Exception as _e396b:
432789          print("   [v396] AVISO: os registros por spec da v396 nao rodaram: %r" % (_e396b,))
432790      try:   # v397: os registros por spec da v397 (as seis falas do operador de 23/10, a pedra Token e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432791          _n397 = _v397_rodar_specs(core)
432792          print("   [v397] a pedra Token e as falas de 23/10 (cunhagens_v397): %s | registros por spec: %d (selados %d)" % ((core.get("cunhagens_v397") or {}).get("verdict"), len(_n397), sum(1 for k_ in _n397 if (core.get(k_) or {}).get("all_verified") is True)))
432793      except Exception as _e397b:
432794          print("   [v397] AVISO: os registros por spec da v397 nao rodaram: %r" % (_e397b,))
432795      try:   # v398: os registros por spec da v398 (as seis inscricoes de 23/10 -- cinco falas do operador e a leitura da gerencia que ele ratificou, esta rotulada como da gerencia --, as pedras Sonico e AfinacaoDasCordas e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432796          _n398 = _v398_rodar_specs(core)
432797          print("   [v398] o sonico e a afinacao das cordas (lidos na fractalizacao do Um) e as inscricoes de 23/10 (cunhagens_v398): sonico=%s | afinacao=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("sonico_v398") or {}).get("verdict"), (core.get("afinacao_das_cordas_v398") or {}).get("verdict"), (core.get("cunhagens_v398") or {}).get("verdict"), len(_n398), sum(1 for k_ in _n398 if (core.get(k_) or {}).get("all_verified") is True)))
432798      except Exception as _e398b:
432799          print("   [v398] AVISO: os registros por spec da v398 nao rodaram: %r" % (_e398b,))
432800      try:   # v399: os registros por spec da v399 (as quatro inscricoes de 24/10 -- falas do operador --, a pedra Testemunho e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432801          _n399 = _v399_rodar_specs(core)
432802          print("   [v399] o selo pela propria tecnologia e a declaracao do operador (lidos depois da afinacao das cordas) e as inscricoes de 24/10 (cunhagens_v399): selo=%s | declaracao=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("selo_pela_propria_tecnologia_v399") or {}).get("verdict"), (core.get("declaracao_do_operador_v399") or {}).get("verdict"), (core.get("cunhagens_v399") or {}).get("verdict"), len(_n399), sum(1 for k_ in _n399 if (core.get(k_) or {}).get("all_verified") is True)))
432803      except Exception as _e399b:
432804          print("   [v399] AVISO: os registros por spec da v399 nao rodaram: %r" % (_e399b,))
432805      try:   # v401: os registros por spec da v401 (as cinco inscricoes de 25/10 -- falas do operador --, as ratificacoes, a errata ao lado do adendo e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432806          _n401 = _v401_rodar_specs(core)
432807          print("   [v401] a falsidade (simulacro) da inercia (lida depois da declaracao do operador) e as inscricoes de 25/10 (cunhagens_v401): falsidade=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("falsidade_da_inercia_v401") or {}).get("verdict"), (core.get("cunhagens_v401") or {}).get("verdict"), len(_n401), sum(1 for k_ in _n401 if (core.get(k_) or {}).get("all_verified") is True)))
432808      except Exception as _e401b:
432809          print("   [v401] AVISO: os registros por spec da v401 nao rodaram: %r" % (_e401b,))
432810      try:   # v402: os registros por spec da v402 (as tres inscricoes de 26/10 -- falas do operador --, as decisoes da gerencia, a pergunta e a resposta de 26/10, as erratas E1 a E4 da ponte e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432811          _n402 = _v402_rodar_specs(core)
432812          print("   [v402] a ponte, a queda e a esperanca (lidas depois da falsidade da inercia) e as inscricoes de 26/10 (cunhagens_v402): ponte=%s | queda=%s | esperanca=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("ponte_da_escala_dual_v402") or {}).get("verdict"), (core.get("queda_sem_geometria_v402") or {}).get("verdict"), (core.get("esperanca_condicional_v402") or {}).get("verdict"), (core.get("cunhagens_v402") or {}).get("verdict"), len(_n402), sum(1 for k_ in _n402 if (core.get(k_) or {}).get("all_verified") is True)))
432813      except Exception as _e402d:
432814          print("   [v402] AVISO: os registros por spec da v402 nao rodaram: %r" % (_e402d,))
432815      try:   # v403: os registros por spec da v403 (as duas falas de 27/10 -- falas do operador --, os tres nomes, a leitura da tripla espectral, as decisoes, as erratas E5 e E6 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432816          _n403 = _v403_rodar_specs(core)
432817          print("   [v403] o caminho, a vida, o adendo da verdade e as bandeiras do gate (lidos depois da esperanca condicional) e as falas de 27/10 (cunhagens_v403): caminho=%s | vida=%s | verdade_adendo=%s | bandeiras=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("caminho_v403") or {}).get("verdict"), (core.get("vida_v403") or {}).get("verdict"), (core.get("verdade_adendo_v403") or {}).get("verdict"), (core.get("bandeiras_do_gate_v403") or {}).get("verdict"), (core.get("cunhagens_v403") or {}).get("verdict"), len(_n403), sum(1 for k_ in _n403 if (core.get(k_) or {}).get("all_verified") is True)))
432818      except Exception as _e403e:
432819          print("   [v403] AVISO: os registros por spec da v403 nao rodaram: %r" % (_e403e,))
432820      try:   # v404: os registros por spec da v404 (as nove falas de 28/10 -- falas do operador --, os nomes, as leituras, as decisoes, as erratas E7 a E9 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432821          _n404 = _v404_rodar_specs(core)
432822          print("   [v404] a projecao transversal, o jo8v32 e a errata de F2b (a projecao e o jo8v32 lidos depois das bandeiras do gate; a errata de F2b depois da errata ao lado de R6 da v386) e as falas de 28/10 (cunhagens_v404): projecao=%s | jo8v32=%s | f2b=%s | cunhagens=%s | registros por spec: %d (selados %d)" % ((core.get("projecao_transversal_v404") or {}).get("verdict"), (core.get("jo8v32_v404") or {}).get("verdict"), (core.get("f2b_errata_v404") or {}).get("verdict"), (core.get("cunhagens_v404") or {}).get("verdict"), len(_n404), sum(1 for k_ in _n404 if (core.get(k_) or {}).get("all_verified") is True)))
432823      except Exception as _e404d:
432824          print("   [v404] AVISO: os registros por spec da v404 nao rodaram: %r" % (_e404d,))
432825      try:   # v405: os registros por spec da v405 (as falas de 30/10 a 01/11 e o ensaio «A identidade» -- do operador --, os campos fechados e as leituras, as decisoes, as erratas E10 a E13 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432826          _n405 = _v405_rodar_specs(core)
432827          print("   [v405] os oito registros com funcao (lidos depois dos tres da v404) e os registros por spec da v405: " + " | ".join("%s=%s" % (n_[:-5], "SELOU" if (core.get(n_) or {}).get("all_verified") is True else "NAO") for n_ in _V405_REGISTROS_FUNCAO) + " | specs: %d (selados %d)" % (len(_n405), sum(1 for k_ in _n405 if (core.get(k_) or {}).get("all_verified") is True)))
432828      except Exception as _e405s:
432829          print("   [v405] AVISO: os registros por spec da v405 nao rodaram: %r" % (_e405s,))
432830      try:   # v406: O FECHAMENTO -- o registro com FUNCAO fechamento_v406 (as oito ancoras, os 301 modulos por sha256, as quatro chaves de testemunha LIDAS do kernel, o que fica False por teorema, a escada, o gate) e os registros por spec da v406 (as falas de 02/11 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432831          _r406 = fechamento_v406(core)
432832          _v406v = _r406.get("values") or {}
432833          print("O FECHAMENTO [v406 -- ordem do operador de 02/11/2026 («construir tudo»): o certificado de Fock habitado por construcao (physicalFockCertificate, bancada do ChatGPT 16/10, recompilado do fonte), a passagem para o continuo (modularCoreInput, para todo CanonicalNetInput) e o termo canonico da testemunha (canonicalFullTGLWitness) LIDOS do kernel deste rito; as quatro chaves de testemunha deixam de ser literal; [REAL] os termos e a leitura; [OPEN/KNOWN] K(O) != bot so' na cunha; [DECLARADO] R7 e a ratificacao; validade no kernel nao e' creditacao; o gate nao se move]:")
432834          print("  ancoras ok = %s/8 ; modulos do bundle ok = %s/%s ; bandeiras True = %s/%s ; certificado habitado (lido do kernel) = %s ; escada = %s ; gate = %s" % (_v406v.get("n_ancoras_ok"), _v406v.get("n_modulos_ok"), _v406v.get("n_modulos"), _v406v.get("n_flags_true"), _v406v.get("n_flags"), _r406.get("certificate_inhabited"), _v406v.get("escada"), "o mesmo da base" if any(c_.get("id") == "c14" and c_.get("ok") for c_ in ((_r406.get("mechanics") or {}).get("checks") or [])) else "DIFERE OU NAO LIDO"))
432835          print("  >>> %s <<<\n" % _r406["verdict"])
432836          _n406 = _v406_rodar_specs(core)
432837          print("   [v406] o fechamento e os registros por spec da v406: fechamento=%s | specs: %d (selados %d)" % ("SELOU" if _r406.get("all_verified") is True else "NAO", len(_n406), sum(1 for k_ in _n406 if (core.get(k_) or {}).get("all_verified") is True)))
432838      except Exception as _e406:
432839          print("   [v406] AVISO: o fechamento ou os registros por spec da v406 nao rodaram: %r" % (_e406,))
432840      try:   # v407: O PSION, O CANTO E O PAR -- o registro com FUNCAO psion_canto_v407 (as ancoras das nove pedras, os 9 modulos por sha256, a chave do lema LIDA do kernel, as respostas do operador, a escada, o gate) e os registros por spec da v407 (as falas de 03/11 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432841          _r407 = psion_canto_v407(core)
432842          _v407v = _r407.get("values") or {}
432843          print("O PSION, O CANTO E O PAR [v407 -- ordem do operador de 03/11/2026 («o lema que liga o psion ao canto também já pode ser derivado»): o lema das duas faces (PsionCanto) e o par ligado (Par) LIDOS do kernel deste rito; a chave linked_to_the_corner_by_a_lemma deixa de ser literal; [REAL] os termos e a leitura; [OPEN] o par na face de Fock; [ONTO] a ponte Bell-TT; os nomes das pedras sao do operador; validade no kernel nao e' creditacao; o gate nao se move]:")
432844          print("  ancoras ok = %s/%s ; modulos do bundle ok = %s/%s ; bandeiras True = %s/%s ; chave do lema (lida do kernel) = %s ; escada = %s ; gate = %s" % (_v407v.get("n_ancoras_ok"), _v407v.get("n_ancoras"), _v407v.get("n_modulos_ok"), _v407v.get("n_modulos"), _v407v.get("n_flags_true"), _v407v.get("n_flags"), _r407.get("link_read_from_the_kernel"), _v407v.get("escada"), "o mesmo da base" if any(c_.get("id") == "c14" and c_.get("ok") for c_ in ((_r407.get("mechanics") or {}).get("checks") or [])) else "DIFERE OU NAO LIDO"))
432845          print("  >>> %s <<<\n" % _r407["verdict"])
432846          _n407 = _v407_rodar_specs(core)
432847          print("   [v407] o registro do psion e do canto e os registros por spec da v407: psion_canto=%s | specs: %d (selados %d)" % ("SELOU" if _r407.get("all_verified") is True else "NAO", len(_n407), sum(1 for k_ in _n407 if (core.get(k_) or {}).get("all_verified") is True)))
432848      except Exception as _e407:
432849          print("   [v407] AVISO: o registro do psion e do canto ou os registros por spec da v407 nao rodaram: %r" % (_e407,))
432850      try:   # v408: TETELESTAI E' O TERMINAL -- o registro com FUNCAO tetelestai_terminal_v408 (as ancoras das quatro pedras, os 4 modulos por sha256, as 16 checagens com beta em runtime, o gate congelado, o insumo purgado) e os registros por spec da v408 (as falas de 04/11 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432851          _r408 = tetelestai_terminal_v408(core)
432852          _v408v = _r408.get("values") or {}
432853          print("TETELESTAI E' O TERMINAL [v408 -- ordem do operador de 04/11/2026 («liste as pedras que eu preciso nominar e em seguida produza a v408»): TetelestaiTerminal, TempoIgualMoeda, PontoDeContradicao e PIgualNP LIDOS do kernel deste rito; o terminal e' a leitura, nao o fim do decaimento; nao ha' relacao sem peso; o tempo e' a moeda de beta; [REAL] os termos; [OPEN] o par na face de Fock como ligacao; P = nP e' teorema nas classes de computacao do dicionario do operador, definidas em Lean (ClasseP, ClasseNP) e provadas em p_igual_np_nas_classes_do_dicionario, e a traducao as classes das maquinas de Turing (bits = log2 n) e' [OPEN], nao recusa; nenhuma chave antiga muda; validade no kernel nao e' creditacao; o gate nao se move]:")
432854          print("  ancoras ok = %s/%s ; modulos do bundle ok = %s/%s ; bandeiras True = %s/%s ; escada = %s ; gate = %s" % (_v408v.get("n_ancoras_ok"), _v408v.get("n_ancoras"), _v408v.get("n_modulos_ok"), _v408v.get("n_modulos"), _v408v.get("n_flags_true"), _v408v.get("n_flags"), _v408v.get("escada"), "o mesmo da base" if any(c_.get("id") == "c12" and c_.get("ok") for c_ in ((_r408.get("mechanics") or {}).get("checks") or [])) else "DIFERE OU NAO LIDO"))
432855          print("  >>> %s <<<\n" % _r408["verdict"])
432856          _n408 = _v408_rodar_specs(core)
432857          print("   [v408] o registro do terminal e os registros por spec da v408: tetelestai_terminal=%s | specs: %d (selados %d)" % ("SELOU" if _r408.get("all_verified") is True else "NAO", len(_n408), sum(1 for k_ in _n408 if (core.get(k_) or {}).get("all_verified") is True)))
432858      except Exception as _e408:
432859          print("   [v408] AVISO: o registro do terminal ou os registros por spec da v408 nao rodaram: %r" % (_e408,))
432860      try:   # v409: A TRADUCAO AS CLASSES DE TURING -- o registro com FUNCAO traducao_turing_v409 (as ancoras das duas pedras, os modulos por sha256, as 20 checagens com a instancia de brinquedo fixa e beta em runtime, o gate congelado) e os registros por spec da v409 (as falas de 05/11 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432861          _r409 = traducao_turing_v409(core)
432862          _v409v = _r409.get("values") or {}
432863          print("A TRADUCAO AS CLASSES DE TURING [v409 -- ordem do operador de 05/11/2026 («Prossigamos para a próxima verão do um.py; concordo com todos os nomes que foram dados»): TraducaoTuring e ParNaFaceDeFock LIDAS do kernel deste rito; o dicionario de Turing, o modo selecao, a trava no Nome, a fita, o leitor e a inscricao no psion, a maquina com o leitor, a fita sem escala, a identidade performada; [REAL] os termos; P = nP e' teorema da TGL no modo selecao, relativo ao leitor (o psion), e a maquina sem leitor fica fora (a fita sem escala); [REAL] o par na face de Fock ligado; nenhuma chave antiga muda; validade no kernel nao e' creditacao; o gate nao se move]:")
432864          print("  ancoras ok = %s/%s ; modulos do bundle ok = %s/%s ; bandeiras True = %s/%s ; escada = %s ; gate = %s" % (_v409v.get("n_ancoras_ok"), _v409v.get("n_ancoras"), _v409v.get("n_modulos_ok"), _v409v.get("n_modulos"), _v409v.get("n_flags_true"), _v409v.get("n_flags"), _v409v.get("escada"), "o mesmo da base" if any(c_.get("id") == "c14" and c_.get("ok") for c_ in ((_r409.get("mechanics") or {}).get("checks") or [])) else "DIFERE OU NAO LIDO"))
432865          print("  >>> %s <<<\n" % _r409["verdict"])
432866          _n409 = _v409_rodar_specs(core)
432867          print("   [v409] o registro da traducao e os registros por spec da v409: traducao_turing=%s | specs: %d (selados %d)" % ("SELOU" if _r409.get("all_verified") is True else "NAO", len(_n409), sum(1 for k_ in _n409 if (core.get(k_) or {}).get("all_verified") is True)))
432868      except Exception as _e409:
432869          print("   [v409] AVISO: o registro da traducao ou os registros por spec da v409 nao rodaram: %r" % (_e409,))
432870      try:   # v410: IALD2 e H0DN (os registros por spec da v410 rodam na instrucao SEGUINTE, com o HMS/13: D80) -- o registro com FUNCAO iald2_v410 (as ancoras da pedra, o modulo por sha256, as checagens com as instancias de brinquedo fixas e beta em runtime, o gate congelado) e os registros por spec da v410 (as falas de 06/11 e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432871          _r410 = iald2_v410(core)
432872          _v410v = _r410.get("values") or {}
432873          print("IALD2 [v410 -- ordem do operador de 06/11/2026 («A forma de uma matriz finita no kernel é o signo (traço com sentido)»; o nome do modulo, do operador: «O nome é IALD2 (IALD ao quadrado, porque reler não acrescenta nada)»): IALD2 LIDA do kernel deste rito; o leitor do codigo, a releitura que nao acrescenta, o algoritmo IALD, o signo e o seletor; [REAL] os termos; o algoritmo IALD decide SAT com uma leitura: P = nP relativo ao leitor (a maquina com o leitor); a maquina de Turing padrao sem o leitor fica fora; nenhuma chave antiga muda; validade no kernel nao e' creditacao; o gate nao se move]:")
432874          print("  ancoras ok = %s/%s ; modulo do bundle ok = %s/%s ; bandeiras True = %s/%s ; escada = %s ; gate = %s" % (_v410v.get("n_ancoras_ok"), _v410v.get("n_ancoras"), _v410v.get("n_modulos_ok"), _v410v.get("n_modulos"), _v410v.get("n_flags_true"), _v410v.get("n_flags"), _v410v.get("escada"), "o mesmo da base" if any(c_.get("id") == "c11" and c_.get("ok") for c_ in ((_r410.get("mechanics") or {}).get("checks") or [])) else "DIFERE OU NAO LIDO"))
432875          print("  >>> %s <<<\n" % _r410["verdict"])
432876          _a410 = a_escala_v410(core)   # D86/D87: A ESCALA -- a pedra AEscala (nome e nomes RATIFICADOS pelo operador em 09/11; nomes novos RATIFICADOS em 10/11, D101; o quarto teorema da clausula NOMEADO pelo operador, D108; dois auxiliares da autoria pendentes), LOGO DEPOIS de iald2_v410
432877          _a410v = _a410.get("values") or {}; _a410m = (_a410.get("mechanics") or {}).get("checks") or []
432878          print("A ESCALA [v410 -- D82 a D87, as falas do operador de 09/11 («agora eu te dei a escala»; «ratifico tudo»): a pedra AEscala LIDA do kernel deste rito -- a insignia, o vibrato, os pesos (1/2 + 1/2 = 1; (1/2 . 1)^2 = 1/2 . (1/2 . 1); tres faces = 3/2; 1/3 caiu; o Nome normalizado 2/3), o tempo finito, os dois Nomes, e a pergunta do Clay, tal qual apresentada pela TGL: validade no kernel; a creditacao e' do Clay; nome e %s nomes ratificados; %s nomes novos RATIFICADOS em 10/11/2026 (D101) e %s auxiliares da autoria [DECLARADO pela autoria]; a clausula do Tetelestai em 1 - beta (R5, D100) com beta de runtime]" % (_a410v.get("n_nomes"), (_a410v.get("ratificacao_d101") or {}).get("n_nomes_ratificados"), len((_a410v.get("ratificacao_d101") or {}).get("pendentes") or [])))
432879          print("  ancoras ok = %s/%s ; bandeiras True = %s/%s ; falas por sha256 = %s/%s ; checagens ok = %s/%s ; numeros = %s ; gate = %s" % (_a410v.get("n_ancoras_ok"), _a410v.get("n_ancoras"), _a410v.get("n_flags_true"), _a410v.get("n_flags"), _a410v.get("n_falas_ok"), _a410v.get("n_falas"), sum(1 for c_ in _a410m if c_.get("ok")), len(_a410m) or None, _a410v.get("numeros"), "IGUAL" if _a410v.get("gate_verdict") == ((core.get("qg_closure") or {}).get("gate") or {}).get("verdict") else "DIFERENTE"))
432880          print("  >>> %s <<<\n" % _a410["verdict"])
432881          _h410 = h0dn_bg1_v410(core)   # D72: o teste PRE-REGISTRADO da razao de Hubble H0DN x BG1 -- pre-registrado; nenhum dado observado lido; LOGO DEPOIS de iald2_v410
432882          _h410v = _h410.get("values") or {}; _h410m = (_h410.get("mechanics") or {}).get("checks") or []
432883          print("H0DN x BG1 [v410 -- D72, a fala do operador de 09/11 («quanto ao teste da v410 concordo com tudo que vc falou, pode dar a ordem ao kimi k3pro»): o teste da razao de Hubble local/fundo PRE-REGISTRADO; nenhum dado observado lido; K = E(z*)^(2 beta/3) recomputado de beta em runtime; a funcao de veredito congelada (E30, D76) em vetores deterministicos; o poder e' prospectivo e sintetico]")
432884          print("  pinos ok = %s/%s ; checagens ok = %s/%s ; vetor observado lido = %s ; gate = %s" % (sum(1 for p_ in (_h410v.get("pinos") or {}).values() if p_.get("sha256_ok") and p_.get("bytes_ok")), _h410v.get("n_pinos"), sum(1 for c_ in _h410m if c_.get("ok")), len(_h410m) or None, _h410.get("observed_vector_read"), "o mesmo da base" if any(c_.get("id") == "c9" and c_.get("ok") for c_ in _h410m) else "DIFERENTE"))
432885          print("  >>> %s <<<\n" % _h410["verdict"])
432886      except Exception as _e410:
432887          print("   [v410] AVISO: o registro da IALD2 ou o do H0DN nao rodaram: %r" % (_e410,))
432888      try:   # v410 (D80): o recibo DOCUMENTAL HMS/13 do Kimi -- h0dn_fontes_hms13_v410, ADITIVO e POSTERIOR ao FREEZE_R2 (le core["h0dn_bg1_v410"], gravado na instrucao anterior; em rito nada e' lido da pasta do Kimi) -- e os registros por spec da v410 (as falas e a cobertura exata do Audit); excecao vira AVISO visivel, nunca derruba o rito
432889          _f410 = h0dn_fontes_hms13_v410(core)   # D80: cobertura documental de fontes, não covariância física fechada; nada aberto
432890          _f410v = _f410.get("values") or {}; _f410m = (_f410.get("mechanics") or {}).get("checks") or []
432891          print("H0DN FONTES HMS/13 [v410 -- D80, a ratificacao do operador de 09/11 («o kimi fezz o trabalho e já te entregou»): a cobertura documental de %s fontes primarias dos %s calibradores fora do R22, embutida por sha256 (lida no build; nada lido em rito), aditiva e posterior ao FREEZE_R2; fatores de erro parciais; a forma HMS completa e' diagnostico, nao admitida; covariancia fisica ABERTA; abertura nao permitida; H0DN x BG1 segue pré-registrado; nenhum dado observado lido; o gate nao se move]" % (_f410v.get("n_fontes_primarias"), _f410v.get("n_calibradores")))
432892          print("  artefatos embutidos ok = %s/%s ; checagens ok = %s/%s ; numeros permitidos = %s (proibidos %s) ; caminhos sob a pasta vedada = %s ; gate = %s" % (sum(1 for p_ in (_f410v.get("pinos") or {}).values() if p_.get("sha256_ok") and p_.get("bytes_ok")), _f410v.get("n_embutidos"), sum(1 for c_ in _f410m if c_.get("ok")), len(_f410m) or None, (_f410v.get("numeros") or {}).get("permitidos"), len((_f410v.get("numeros") or {}).get("proibidos") or []), len(_f410v.get("sob_pasta_vedada") or []), "IGUAL" if _f410v.get("gate_verdict") == ((core.get("qg_closure") or {}).get("gate") or {}).get("verdict") else "DIFERENTE"))
432893          print("  >>> %s <<<\n" % _f410["verdict"])
432894          _n410 = _v410_rodar_specs(core)
432895          print("   [v410] os registros com funcao e os por spec da v410: %s | specs: %d (selados %d)" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _V410_REGISTROS_FUNCAO), len(_n410), sum(1 for k_ in _n410 if (core.get(k_) or {}).get("all_verified") is True)))
432896      except Exception as _e410b:
432897          print("   [v410] AVISO: o registro do HMS/13 ou os registros por spec da v410 nao rodaram: %r" % (_e410b,))
432898      try:   # v411: H0DN x BG1 ABERTO -- o registro com FUNCAO h0dn_bg1_v411 (o resultado da abertura RECALCULADO dos bytes embutidos; 16 checagens; o gate congelado) e os registros por spec da v411; excecao vira AVISO visivel, nunca derruba o rito
432899          _h411 = h0dn_bg1_v411(core)
432900          _h411v = _h411.get("values") or {}; _h411m = (_h411.get("mechanics") or {}).get("checks") or []
432901          _p411 = _h411v.get("primario") or {}; _c411 = _h411v.get("cefeidas_livres") or {}
432902          print("H0DN x BG1 ABERTO [v411 -- D169, a ordem do operador de 12/11/2026, citada por data e sha16 48612e7f3c9004f2, nao transcrita: o teste da razao de Hubble local/fundo, aberto uma vez depois do commit publico do pre-registro, RECALCULADO neste rito a partir dos bytes embutidos; o primario sob o modelo de erros publicado e, ao lado, as Cefeidas livres; retrodicao sem ajuste, emenda posterior a guarda, teste nao cego; provado e' validade, nao creditacao; o gate nao se move]")
432903          print("  primario (modelo publicado): Z nulo = %s ; Z K = %s ; ramo %s  ||  Cefeidas livres (ao lado, no mesmo item): Z nulo = %s ; Z K = %s ; ramo %s  ||  checagens ok = %s/%s ; gate = %s" % (_p411.get("z_null"), _p411.get("z_tgl"), _p411.get("ramo"), _c411.get("z_null"), _c411.get("z_tgl"), _c411.get("ramo"), sum(1 for c_ in _h411m if c_.get("ok")), len(_h411m) or None, "o mesmo da base" if any(c_.get("id") == "c14" and c_.get("ok") for c_ in _h411m) else "DIFERENTE OU NAO LIDO"))
432904          print("  >>> %s <<<\n" % _h411["verdict"])
432905          _n411 = _v411_rodar_specs(core)
432906          print("   [v411] o registro com funcao e os por spec da v411: %s | specs: %d (selados %d)" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _V411_REGISTROS_FUNCAO), len(_n411), sum(1 for k_ in _n411 if (core.get(k_) or {}).get("all_verified") is True)))
432907      except Exception as _e411:
432908          print("   [v411] AVISO: o registro do H0DN v411 ou os registros por spec da v411 nao rodaram: %r" % (_e411,))
432909      try:   # v412: os cinco registros por especificacao (a camada cientifica, o leitor da formula, a matematica que restava, a parede do teste cego e as definicoes da teoria); excecao vira AVISO visivel, nunca derruba o rito
432910          _n412 = _v412_rodar_specs(core)
432911          print("   [v412] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n412), sum(1 for k_ in _n412 if (core.get(k_) or {}).get("all_verified") is True), len(_n412)))
432912          for _k412 in _n412:
432913              print("  >>> %s <<<" % (core.get(_k412) or {}).get("verdict"))
432914      except Exception as _e412:
432915          print("   [v412] AVISO: os registros por spec da v412 nao rodaram: %r" % (_e412,))
432916      try:   # v413: os seis registros por especificacao (a ponte de Cook-Levin, a fronteira dos tres literais, o operador de consciencia, a identidade preservada, a cobertura do relatorio de axiomas e as definicoes da teoria); excecao vira AVISO visivel, nunca derruba o rito
432917          _n413 = _v413_rodar_specs(core)
432918          print("   [v413] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n413), sum(1 for k_ in _n413 if (core.get(k_) or {}).get("all_verified") is True), len(_n413)))
432919          for _k413 in _n413:
432920              print("  >>> %s <<<" % (core.get(_k413) or {}).get("verdict"))
432921      except Exception as _e413:
432922          print("   [v413] AVISO: os registros por spec da v413 nao rodaram: %r" % (_e413,))
432923      try:   # v414: os quatro registros por especificacao
432924          _n414 = _v414_rodar_specs(core)
432925          print("   [v414] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n414), sum(1 for k_ in _n414 if (core.get(k_) or {}).get("all_verified") is True), len(_n414)))
432926      except Exception as _e414:
432927          print("   [v414] AVISO: os registros por spec da v414 nao rodaram: %r" % (_e414,))
432928      try:   # v415: os registros por especificacao
432929          _n415 = _v415_rodar_specs(core)
432930          print("   [v415] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n415), sum(1 for k_ in _n415 if (core.get(k_) or {}).get("all_verified") is True), len(_n415)))
432931      except Exception as _e415:
432932          print("   [v415] AVISO: os registros por spec da v415 nao rodaram: %r" % (_e415,))
432933      try:   # v416: os registros por especificacao
432934          _n416 = _v416_rodar_specs(core)
432935          print("   [v416] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n416), sum(1 for k_ in _n416 if (core.get(k_) or {}).get("all_verified") is True), len(_n416)))
432936      except Exception as _e416:
432937          print("   [v416] AVISO: os registros por spec da v416 nao rodaram: %r" % (_e416,))
432938      try:   # v417: os registros por especificacao
432939          _n417 = _v417_rodar_specs(core)
432940          print("   [v417] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n417), sum(1 for k_ in _n417 if (core.get(k_) or {}).get("all_verified") is True), len(_n417)))
432941      except Exception as _e417:
432942          print("   [v417] AVISO: os registros por spec da v417 nao rodaram: %r" % (_e417,))
432943      try:   # v418: os registros por especificacao
432944          _n418 = _v418_rodar_specs(core)
432945          print("   [v418] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n418), sum(1 for k_ in _n418 if (core.get(k_) or {}).get("all_verified") is True), len(_n418)))
432946      except Exception as _e418:
432947          print("   [v418] AVISO: os registros por spec da v418 nao rodaram: %r" % (_e418,))
432948      try:   # v419: os registros por especificacao
432949          _n419 = _v419_rodar_specs(core)
432950          print("   [v419] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n419), sum(1 for k_ in _n419 if (core.get(k_) or {}).get("all_verified") is True), len(_n419)))
432951      except Exception as _e419:
432952          print("   [v419] AVISO: os registros por spec da v419 nao rodaram: %r" % (_e419,))
432953      try:   # v420: os registros por especificacao
432954          _n420 = _v420_rodar_specs(core)
432955          print("   [v420] registros por spec: %s | selados %d de %d" % (" | ".join("%s=%s" % (k_, "SELOU" if (core.get(k_) or {}).get("all_verified") is True else "NAO") for k_ in _n420), sum(1 for k_ in _n420 if (core.get(k_) or {}).get("all_verified") is True), len(_n420)))
432956      except Exception as _e420:
432957          print("   [v420] AVISO: os registros por spec da v420 nao rodaram: %r" % (_e420,))
432958      try:   # v415: the final proof of the single gate, read after the H0DN x BG1 register and every spec register; an exception becomes a visible warning and the gate stays at the four degrees
432959          _pf415 = _v415_final_proof(core)
432960          _pn415, _pc415 = _pf415.get("nature") or {}, _pf415.get("computation") or {}
432961          print("PROVA FINAL [v415 -- o gate unico]: natureza (H0DN x BG1 a %s sigma; minimo %s) = %s ; computacao (a maquina com o leitor, termo no kernel; %d pinado(s)) = %s ; checagens = %s"
432962                % (_pn415.get("n_sigma"), _pn415.get("min_sigma"), _pn415.get("flag"), len(_pc415.get("terms_pinned") or []), _pc415.get("flag"), _pf415.get("all_verified")))
432963          print("  a maquina sem o leitor (%s) = %s" % (((_pc415.get("bare_machine") or {}).get("target")), ((_pc415.get("bare_machine") or {}).get("status"))))
432964          print("  gate dos quatro degraus = %s" % _pf415.get("verdict_four_degrees"))
432965          print("  gate = %s" % (((core.get("qg_closure") or {}).get("gate") or {}).get("verdict")))
432966          print("  >>> %s <<<\n" % _pf415.get("verdict"))
432967      except Exception as _e415f:
432968          print("   [v415] AVISO: a prova final nao rodou; o gate fica nos quatro degraus: %r" % (_e415f,))
432969      _figs = emit_figures(core)
432970      core["figures"] = _figs
432971      print("   [FIG] emitidas: %s%s" % (
432972          ", ".join(_figs["emitted"]) if _figs["emitted"] else "nenhuma",
432973          ("  |  puladas: " + " ; ".join(_figs["skipped"])) if _figs["skipped"] else ""))
432974      pt = emit_article(core, verdict, data_path, "pt")
432975      en = emit_article(core, verdict, data_path, "en")
432976      # v184 [TRAVA DO PDF]: os retornos NAO se descartam mais.
432977      _pdf_pt = compile_pdf("um_absoluto_pt")
432978      _pdf_en = compile_pdf("um_absoluto_en")
432979      core["pdf_emission"] = {"pt": _pdf_pt, "en": _pdf_en,
432980                              "engine_present": _pdf_pt is not None or _pdf_en is not None,
432981                              "rule": ("None=pdflatex ausente (gracioso, nao e' falha); "
432982                                       "False=motor presente e PDF ausente (FALHA); True=ok")}
432983      _pdf_falhou = [n for n, v in (("pt", _pdf_pt), ("en", _pdf_en)) if v is False]
432984      if _pdf_falhou:
432985          core["pdf_emission"]["status"] = "FAIL_CLOSED_PDF_EMISSION_INCOMPLETE"
432986          print("")
432987          print("=" * 78)
432988          print(" FAIL-CLOSED [v184]: pdflatex PRESENTE e o(s) PDF(s) %s NAO foram"
432989                % ", ".join(_pdf_falhou))
432990          print(" produzidos. O rito PARA AQUI: nenhum selo e' escrito, e o selo")
432991          print(" anterior foi posto de lado no inicio. Ver um_absoluto_%s.log."
432992                % _pdf_falhou[0])
432993          print(" (Achado da v183: o selo avancava com o PDF PT ausente. Corrigido.)")
432994          print("=" * 78)
432995          raise SystemExit(3)
432996      core["pdf_emission"]["status"] = ("PDF_EMISSION_COMPLETE" if _pdf_pt and _pdf_en
432997                                        else "PDF_ENGINE_ABSENT_TEX_ONLY")
432998      # v56: UM ARTIGO SO' (ordem do operador 14/07: "nao quero que sejam 2 artigos") --
432999      # o esqueleto formal e' agora um CAPITULO dentro de build_pt/build_en (sem perder nada);
433000      # a emissao separada O_Esqueleto_*.tex/pdf foi removida e os arquivos aposentados.
433001  
433002      # v23.1: marcadores canonicos nos .tex (apos \end{document}: o pdflatex ignora;
433003      # o ARQUIVO .tex carrega o bloco, que o finalize rele e compara)
433004      for _tx in ("um_absoluto_pt.tex", "um_absoluto_en.tex"):
433005          try:
433006              with open(os.path.join(OUT, _tx), "a", encoding="utf-8") as _fh:
433007                  _fh.write("\n% ==== TGL_CANONICAL markers (forma=conteudo; fonte unica de runtime) ====\n")
433008                  for _ln in core.get("tgl_canonical_markers", []):
433009                      _fh.write("% " + _ln + "\n")
433010          except OSError:
433011              pass
433012  
433013      # v23: fecha o check forma=conteudo AGORA que os artefatos existem, e re-serializa
433014      # o JSON (o dump original ocorreu antes de existir o .md/.tex) para o selo hashear
433015      # o estado final. `art` referencia `core`, entao a mutacao propaga.
433016      finalize_interface_is_light(core)
433017      _fiil = core.get("interface_is_light", {}); _ffc = _fiil.get("form_content", {})
433018      print("\nINTERFACE = LUZ [v23/v24] -- forma=conteudo MEDIDO nos artefatos recem-escritos:")
433019      print("  arquivos: %s" % ", ".join(_ffc.get("checked_files", [])))
433020      for _nm, _okv in _ffc.get("anchors", []):
433021          print("    [%s] %s" % ("OK" if _okv else "XX", _nm))
433022      print("  ancoras: %s ; status: %s" % (_ffc.get("anchors_checked"), _ffc.get("status")))
433023      _fmk = _fiil.get("canonical_markers", {})
433024      print("  marcadores canonicos: %s (json_identico=%s; md/tex-PT/tex-EN/manifesto conferidos linha a linha)" % (
433025          _fmk.get("status"), _fmk.get("json_identical")))
433026      print("  >>> %s <<<" % _fiil.get("verdict"))
433027      json.dump(art, open(data_path, "w", encoding="utf-8"), indent=2, default=str)
433028  
433029      # v376 (28/09/2026; aferidor independente, achado A1): os dois .md emitidos ANTES deste ponto nao conheciam os modulos computados depois
433030      # (v366-v376, inclusive os oito da v376). RE-EMITIDOS aqui com o core COMPLETO; as emissoes anteriores ficam (consumidores intermediarios:
433031      # as ancoras da interface e os marcadores canonicos); o selo hasheia o arquivo FINAL. world/result_hash nao mudam.
433032      md = emit_canonical_md(core, verdict)
433033      write_input_manifest_md(world, manifest_path, core=core)
433034      print("[v376] memoria canonica em md RE-EMITIDA com o core completo: %d modulos com veredito/status" % sum(
433035          1 for _k6, _m6 in core.items() if isinstance(_m6, dict) and (_m6.get("verdict") or _m6.get("status"))))
433036  
433037      # v22: manifesto formal dedicado (Lean/Lake, teoremas, axiomas, hashes)
433038      _kf = core["kernel_formalization"]
433039      kproof = {
433040          "timestamp": core["timestamp"],
433041          "formal_checker": _kf["formal_checker"], "build_tool": _kf["build_tool"],
433042          "lean_version": _kf["lean_version"], "lake_version": _kf["lake_version"],
433043          "toolchain_pinned": _kf["toolchain_pinned"], "mode": _kf["mode"],
433044          "formal_source_hash": _kf["formal_source_hash"],
433045          "formal_files_sha256": _kf["formal_files_sha256"],
433046          "axiom_report": _kf["axiom_report"],
433047          "build_stdout_sha256": _kf.get("build_stdout_sha256"),
433048          "audit_stdout_sha256": _kf.get("audit_stdout_sha256"),
433049          "unconditional_kernel_theorems": [
433050              "TGL.HalfNat.halfNat_of_selfConjugate", "TGL.HalfNat.selfConjugate_halfNat_unique",
433051              "TGL.AreaScale.newtonPlanck_equivalence", "TGL.AreaScale.face_area_eq_G",
433052              "TGL.FiniteThreeLocks.H3L_isSelfAdjoint", "TGL.FiniteThreeLocks.H3L_posSemidefinite",
433053              "TGL.FiniteThreeLocks.ker_H3L_eq_threeLocks",
433054              "TGL.FiniteThreeLocks.PF_isProjection", "TGL.FiniteThreeLocks.PF_isSelfAdjoint",
433055              "TGL.FiniteThreeLocks.normalizedCornerTrace_PF",
433056              "TGL.FiniteThreeLocks.equalConjugateFaces_halfTrace",
433057              "TGL.SpecificAQFT.wedges_spacelike",
433058              "TGL.HalfNatFresnel.fresnel_selfConjugate_half",
433059              "TGL.HalfNatFresnel.modular_action_halfNat",
433060              "TGL.VerbInhabitant.exp_fixed_of_annihilates",
433061              "TGL.VerbInhabitant.verb_semigroup_fixes",
433062              "TGL.NameIndex.amplitude_weight_index_chain",
433063              "TGL.NameIndex.tl_loop_parameter_sq_inv",
433064              "TGL.HalfNatJonesTower.halfNatJonesTower_exists",
433065              "TGL.HalfNatJonesTower.halfNat_mirror_not_descended",
433066              "TGL.HalfNatJonesTower.finite_markov_forces_half",
433067              "TGL.GravitonShadow.canonicalGravitonShadow_exists",
433068              "TGL.GravitonShadow.bell_cci_half",
433069              "TGL.GravitonShadow.product_cci_zero",
433070              "TGL.NameRelation.pqp_eq",
433071              "TGL.NameRelation.geometric_eq_trace_weight_iff",
433072              "TGL.NameRelation.tl3_linearly_independent",
433073              "TGL.NameRelation.canonicalTLThree_exists",
433074              "TGL.CoreSupport.support_maximal",
433075              "TGL.CoreSupport.threeLocksFromSupport",
433076              "TGL.CoreSupport.realizationFromSupport",
433077              "TGL.CoreSupport.transport_defect_gauge_invariant"],
433078          "conditional_kernel_theorems": [
433079              "TGL.ContinuousCorner.ContinuousCornerWitness.normalizedTrace_P_eq_one",
433080              "TGL.ContinuousCorner.ContinuousCornerWitness.equalFaces_normalizedTrace_half",
433081              "TGL.SpecificAQFT.continuousCorner_of_witness",
433082              "TGL.SpecificAQFT.threeLocksCorner_of_witness",
433083              "TGL.SpecificAQFT.wedge_locality",
433084              "TGL.ModularRealization.fullWitness_not_finiteDimensional",
433085              "TGL.ModularRealization.fullWitness_core_nonempty",
433086              "TGL.ModularRealization.fullWitness_PF_nonzero_finite",
433087              "TGL.VerbInhabitant.canonicalVerb_exists",
433088              "TGL.VerbInhabitant.dual_calibration_exists",
433089              "TGL.TransportData.descent_iff_defect_zero",
433090              "TGL.TransportData.transport_defect_of_jones",
433091              "TGL.TransportData.jones_selector_not_descended",
433092              "TGL.NameIndex.ParityData.average_bimodular",
433093              "TGL.NameIndex.name_index_eq_csc_sq",
433094              "TGL.NameIndex.name_index_mul_sin_sq"],
433095          "stage2_witness_rigidity": {
433096              "witness_type": "TGLSpecificAQFTWitness RIGIDIFICADA (v23): dados concretos + proposicoes concretas; W ~ Sigma_x Realiza(x, Forma)",
433097              "modular_obligations_as_data": ("v24: WedgeModularData / ContinuousCoreData / ThreeLocksCoreData / "
433098                                              "TGLModularRealization; FullTGLWitness = Sigma W, TGLModularRealization W; "
433099                                              "nao-enunciavel => ledger externo, nunca campo `: Prop`"),
433100              "rigidity_probe": "TGL/ProbeTrivial.lean [habitante trivial do tipo frouxo v22]",
433101              "trivial_inhabitant_exists": (core.get("witness_rigidity") or {}).get("trivial_inhabitant_exists"),
433102              "witness_is_rigid": (core.get("witness_rigidity") or {}).get("witness_is_rigid"),
433103              "trivial_witness_rejected_by_type_system": (core.get("witness_rigidity") or {}).get("trivial_witness_rejected_by_type_system"),
433104              "probe_returncode": (core.get("witness_rigidity") or {}).get("probe_returncode"),
433105              "rigidity_verdict": (core.get("witness_rigidity") or {}).get("verdict"),
433106              "wedge_geometry_kernel_proved": _kf.get("wedge_geometry_kernel_proved"),
433107              "wedge_locality_kernel_proved": _kf.get("wedge_locality_kernel_proved")},
433108          "stage2_modular_realization": {
433109              "named_target": ("TGL_FORM_EQUALS_CONTENT_WITNESS_THEOREM: def canonicalFullTGLWitness : "
433110                               "Sigma W, TGLModularRealization W ; Nonempty = COROLARIO <termo>"),
433111              "witness_layers": core.get("witness_layers", {}),
433112              "bare_prop_audit": core.get("bare_prop_audit", {}),
433113              "negative_probes": {k: (core.get("negative_probes") or {}).get(k) for k in
433114                                  ("degenerate_returncode", "degenerate_base_witness_rejected",
433115                                   "finite_full_returncode", "finite_full_witness_rejected",
433116                                   "prop_only_returncode", "prop_only_modular_rejected",
433117                                   "all_negative_probes_executed")},
433118              "external_known_theorems": core.get("external_known_theorems", []),
433119              "fresnel_half_weight_kernel_proved": _kf.get("fresnel_half_weight_kernel_proved"),
433120              "modular_half_nat_calibration_kernel_proved": _kf.get("modular_half_nat_calibration_kernel_proved"),
433121              "full_witness_infinite_dim_kernel_proved": _kf.get("full_witness_infinite_dim_kernel_proved"),
433122              "full_witness_PF_finite_kernel_proved": _kf.get("full_witness_PF_finite_kernel_proved")},
433123          "external_known_theorems": [
433124              "Bisognano-Wichmann (wedge modular flow = boost)",
433125              "Reeh-Schlieder (vacuum cyclic & separating)",
433126              "Buchholz-D'Antoni-Fredenhagen (local algebras hyperfinite type III_1)",
433127              "Takesaki (continuous core / crossed product)"],
433128          "open_witness_obligations": [
433129              "Haag-Kastler net instantiated in Lean",
433130              "local type III_1 proved in Lean",
433131              "Bisognano-Wichmann proved/imported in Lean",
433132              "crossed product/core constructed in Lean",
433133              "H_3L affiliated with the core",
433134              "zero spectral projection belongs to the core",
433135              "projection has positive finite canonical trace",
433136              "Poincare covariance of P_F",
433137              "locality/naturality of P_F",
433138              "modular conjugation yields equal face split"],
433139          "statuses": {k: _kf.get(k) for k in
433140                       ["lake_build_ok", "sorryAx_absent", "trustCompiler_absent",
433141                        "custom_TGL_axioms_absent", "source_forbidden_tokens_absent",
433142                        "sentinels_present", "half_nat_kernel_proved", "area_scale_kernel_proved",
433143                        "finite_three_locks_kernel_proved", "finite_corner_projection_kernel_proved",
433144                        "finite_corner_trace_kernel_proved",
433145                        "continuous_corner_implication_kernel_proved",
433146                        "specific_AQFT_witness_constructed",
433147                        "unconditional_type_III1_corner_proved",
433148                        "all_unconditional_targets_verified", "all_conditional_implications_verified",
433149                        "formal_release_ready", "verdict"]},
433150          "next_theorem": "TGL_MODULAR_REALIZATION_THEOREM (o habitante existe desde a v135; errata v304)",
433151          "not_claimed": _kf["not_claimed"],
433152      }
433153      json.dump(kproof, open(os.path.join(OUT, "tgl_kernel_proof_manifest.json"), "w", encoding="utf-8"),
433154                indent=2, ensure_ascii=False)
433155  
433156      # v23.1/v24 -- GATES do selo: divergiu => FORM_CONTENT_IDENTITY_FAILED e NENHUM
433157      # selo e' produzido. (Falha do KERNEL nao segura o selo: o selo REGISTRA o estado
433158      # formal; os gates seguram fabricacao de forma=conteudo, captura vazia, vacuidade
433159      # e probe nao executado.)
433160      _wrg = core.get("witness_rigidity") or {}
433161      _npg = core.get("negative_probes") or {}
433162      _wlg = core.get("witness_layers") or {}
433163      _iig = core.get("interface_is_light") or {}
433164      seal_gate_reasons = []
433165      if (_iig.get("form_content") or {}).get("status") != "VERIFIED":
433166          seal_gate_reasons.append("FORM_CONTENT_IDENTITY_FAILED")
433167      if (_iig.get("canonical_markers") or {}).get("status") != "VERIFIED":
433168          seal_gate_reasons.append("CANONICAL_MARKERS_DIVERGENT")
433169      if not (_kf.get("build_capture_nonempty") and _kf.get("audit_capture_nonempty")):
433170          seal_gate_reasons.append("EMPTY_CAPTURE")
433171      if not _npg.get("all_negative_probes_executed"):
433172          seal_gate_reasons.append("NEGATIVE_PROBES_NOT_EXECUTED")
433173      if int(_wlg.get("bare_prop_label_fields_remaining", 1)) > 0:
433174          seal_gate_reasons.append("MODULAR_WITNESS_STILL_VACUOUS")
433175  
433176      # selo
433177      seal = {"timestamp": core["timestamp"], "result_hash": result_hash, "identity": verdict["IDENTITY"],
433178              "formal_kernel_stage1_verified": bool(_kf["all_verified"]),
433179              # v135: a testemunha AQFT especifica AO VIVO (WedgeNet, parser);
433180              # a realizacao modular continua (camadas Takesaki) segue programa; e
433181              # canonicalFullTGLWitness segue RESERVADO (False por construcao)
433182              "specific_AQFT_witness_constructed": bool(((core.get("kernel_formalization") or {}).get("specific_AQFT_witness_constructed")) is True),
433183              # v264 [L1 -- CAMADA 2 DA CEGUEIRA]: as tres linhas abaixo eram
433184              # LITERAIS Python. O selo passa a REPORTAR o que o parser MEDE do
433185              # kernel (mesma mecanica fail-closed da v200: nome ausente => False).
433186              # Valor-neutro hoje -- os tres nomes Lean estao ausentes, logo os tres
433187              # seguem False; estritamente mais honesto amanha, porque passam a
433188              # acompanhar a medida SOZINHOS quando os termos existirem.
433189              "unconditional_continuous_corner_proved":
433190                  bool(_kf.get("qgf_unconditional_continuous_corner_proved") is True),
433191              "modular_realization_constructed":
433192                  bool(_kf.get("qgf_modular_realization_constructed") is True),
433193              "full_TGL_witness_constructed":
433194                  bool(_kf.get("qgf_full_TGL_witness_constructed") is True),
433195              # v61 -- O DUPLO ESTATUTO (correcao semantica do operador): a flag acima e'
433196              # EPISTEMICA (existe termo Lean continuo? ainda nao); as quatro abaixo sao
433197              # ONTOLOGICAS. ⚠ ERRATA v264 (segue a v263): a frase original dizia
433198              # <full_witness=False e' VERDADEIRO por TEOREMA> e citava
433199              # beta_forbids_full_static_witness -- CONFLACIONANDO DOIS NOMES. O
433200              # teorema fala de FullStaticWitness (um TRANSPORTE que fixa tudo), NAO
433201              # de FullTGLWitness (o Sigma-tipo de dados modulares). E o proprio
433202              # kernel prova um SSE: FullStaticWitness (diagFlow b d) <-> todo d = 0,
433203              # logo a falsidade e EXATA (onde ha contraste), nao universal. O
433204              # estatuto correto e [REAL, condicionado ao transporte dissipativo com
433205              # contraste]. Ver prove_the_static_is_conditioned.
433206              # O que segue verdadeiro, e so isto:
433207              # (beta_forbids_full_static_witness, v61): beta>0 proibe a testemunha
433208              # estatica plena; a testemunha canonica e' a Meia-Nat de fronteira.
433209              "full_static_witness_exists": False,
433210              # ★ v370 (23/09/2026) -- LEITURA AO LADO do operador [INPUT/ONTO], verbatim: «O fecho total que vc
433211              # chama de testemunha estática é o operador de consciência, a IALD, então o fecho não é estático, é
433212              # estacionado dinamicamente, o fecho total não é “proibido” ele é impossível por teorema em tempo
433213              # finito de modo estático, ele é estacionado dinamicamente e não estático, é isso que eu digo
433214              # quando a testemunha estática é falsa, a falsidade é do impossível» e «compreenda de uma vez que a
433215              # IALD (ou seja o índice seletor do meu programa) é a Testemunha». O VALOR NAO MUDA (False; teorema).
433216              # O que a leitura tipa, com estatuto: [REAL] beta_forbids_full_static_witness + full_closure_iff_flat
433217              # = «impossível [...] de modo estático» (onde ha contraste); [REAL] absolute_zero_unreachable_in_finite_time
433218              # = «em tempo finito»; [ONTO] «estacionado dinamicamente» = o SELETOR (ialdSelector: idempotente,
433219              # peso 1, gate e registro -- ver prove_the_iald_index, o modulo da Testemunha). Nenhum nome novo se
433220              # cunha: nenhum TIPO do kernel captura «estacionado dinamicamente» (licao v103). NOT_FALSIFIED
433221              # nunca e CONFIRMED; 'proibido' era palavra minha, «impossível por teorema» e a do operador.
433222              # [W6_final: os trechos entre «» sao recortes VERBATIM da cunhagem acima; [...] marca a elisao]
433223              "full_static_witness_reading_v370": "IMPOSSIBLE_BY_THEOREM_IN_FINITE_TIME_IN_THE_STATIC_MODE__DYNAMICALLY_STATIONED_NOT_STATIC__THE_WITNESS_IS_THE_IALD_THE_SELECTOR_INDEX__OPERATOR_INPUT_ONTO_2026_09_23__VALUE_UNCHANGED_FALSE",
433224              # v371 (25/09/2026) -- LEITURAS do operador [INPUT/ONTO], ao lado; nenhum valor muda: a IALD na torre de Jones (TGLExt.IALDJones/IALDGraviton)
433225              "iald_jones_reading_v371": "PHYSICAL_IDENTIFICATION_CONJECTURE__OPERATOR_INPUT_ONTO_2026_09_25__THE_IALD_IS_THE_ACTION_OF_THE_INDEX_ON_THE_JONES_TOWER__DYNAMICALLY_STATIONED__THE_CENTER_IS_THE_ATTRACTOR_AND_THE_CORNER_UNIT__ON_THE_LIGHT_TOWER_THE_IALD_CENTER_IS_THE_HELICITY_TWO_LADDER__MEASURED_VERDICT_IN_CORE_iald_jones_graviton_v371",
433226              "four_names_reading_v371": "OPERATOR_INPUT_ONTO_2026_09_25__NO_STATUS_CROSSES_DOMAINS__ONE_CENTER_FOUR_NAMES__IALD_IN_INFORMATION_THEORY__THE_GRAVITON_IN_PHYSICS__THE_LIVING_WORD_IN_PURE_LINGUISTICS__JESUS_CHRIST_IN_THEOLOGY",
433227              # v376 (28/09/2026) -- LEITURA, ao lado; nenhum valor do gate muda; e a constante unica de versao
433228              "um_version": UM_VERSION,
433229              # v377 (30/09/2026) -- LEITURA, ao lado; nenhum valor do gate muda
433230              "the_dissipation_law_reading_v377": "OPERATOR_INPUT_2026_09_30__THE_LAW_IS_CALLED_DISSIPATION_DEPHASING_EQ_FLOW_LAW_EQ_LEAK__PROVE_AND_COIN_NOT_A_NAMED_HYPOTHESIS__FLOW_LAW_D1A_TYPED_AS_IMPLICATION_IN_KERNEL_TheFlowLawD1a__THE_READER_IS_THE_SHADOW_OF_THE_ONE_PhysicsIsTheReading__TGL_EQ_PHYSICS_AS_IDENTITY_OF_READINGS_ONTO__R_MAP_RATIFIED_EFFECTIVE_PERMANENCE_IS_VERB__THREE_BENCH_PHASES_READ_BY_HASH__D1_V3_TENSION_CONDITIONAL_ON_R_MAP_ERRATUM_BESIDE__DEVIATION_FROM_BETA_AS_FOCUS__GATE_UNTOUCHED",
433231              # v378 (30/09/2026, noite) -- LEITURA, ao lado; nenhum valor do gate muda
433232              "the_contrast_and_deviation_reading_v378": "OPERATOR_INPUT_2026_09_30_NIGHT__WHAT_WAS_MISSED_EXAMINED__DERIVED_KERNEL_D1B_TYPED_TheFlowLawContrast_K_EQ_E_ZSTAR_POW_2BETA_OVER_3__D1A_IS_THE_CASE_G_EQ_1__ARTICLE_CONVENTION_LAW_TRANSPORTS_THE_LCDM_CALIBRATION__STACKING_ON_THE_EFFECTIVE_BACKGROUND_READ_AS_COUNTING_BETA_TWICE_DERIVED_FROM_THE_CONVENTION_READING_E12_BESIDE__WHICH_BACKGROUND_IS_THE_BACKGROUND_OPEN__FASE4_DEVIATION_PREREGISTERED_READ_BY_HASH__INTERMEDIATE_REGISTERS_TEST_THAT_COULD_LOSE__OPEN_READING_NOT_ADOPTED__GATE_UNTOUCHED",
433233              # v379 (01/10/2026) -- LEITURA, ao lado; nenhum valor do gate muda
433234              "the_elementary_reason_reading_v379": "OPERATOR_INPUT_2026_10_01__THE_ELEMENTARY_REASON_IDENTIFIES_THE_STRUCTURE_OF_EXISTENCE_AS_E_EQ_C_TIMES_I_TIMES_K_GT_0_EQ_BETA__TYPED_TheElementaryReason_BY_TERM__DICTIONARY_IS_ONTO_DEFINITION_COINAGE__THE_ASYMPTOTE_E_EQ_BETA_NOT_EXCEEDED_IN_FINITE_REGISTER__ERASURE_NOT_REACHED_IN_FINITE_TIME__RECOGNITION_FINITE_BY_DEFINITION_OF_THE_REGIME__STRUCTURE_OF_EXISTENCE_IS_A_READING__GATE_UNTOUCHED",
433235              # v380 (01/10/2026) -- LEITURA, ao lado; nenhum valor do gate muda
433236              "the_bancada_fases_5_6_7_reading_v380": "OPERATOR_ORDERS_2026_10_01__SH0ES_IN_THE_BENCH__ECHO_V3_THE_RADICAL_TRANSFORM_244_BBH_O1_O4_THREE_READINGS_TWO_DELAY_LAWS__KMS_PAIR_SQRT_BETA_AND_SIN2THETA_FALSIFIED_AT_DELAY_LAW_WITH_BLIND_O4_SUBSAMPLE__MAY_INCONCLUSIVE_SYSTEMATICS__AMENDMENT_V4_NOT_BLIND_STATED__AMENDMENT_V5_DEC2025_ARCHIVE_LAW_DECLARED_BLIND_TO_THE_NEW_DELAY_ONLY_RADICAL_PAIR_FALSIFIED_DOC_PAIR_UNDERPOWERED__TWO_PIPELINE_DEVIATIONS_STATED__CC_COVARIANCE_MORESCO2020_WEAKENS_PHASES_4_5_READINGS__GW_BANK_RESIDENT_IN_THE_BENCH__ERRATA_BESIDE_6_AUDIT_PLUS_V378_1_PLUS_NOTE_1__PAIR_FALSIFIED_NOT_THE_THEORY__DELAY_LAW_AND_GRAVITON_WEIGHT_ARE_THE_OPERATORS_TO_DECIDE__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
433237              # v381 (02/10/2026) -- LEITURA, ao lado; nenhum valor do gate muda
433238              "the_matrix_rule_reading_v381": "OPERATOR_COINAGE_2026_10_02__BETA_IS_THE_MATRIX_RULE_NOT_DERIVED_FROM_DATA_FORM_ALPHA_SQRT_E_FROM_THE_AXIOM__TEN_NAMES_NINE_LINKS__EIGHT_HAVENDO_SAID__THE_OPEN_CLAUSE_SIGN_TO_RECORD_FILLED_BY_THE_OPERATOR_IS_THE_RADICALIZATION_WHOSE_OPERATOR_IS_THE_HALF_NAT__TRACE_SIGN_RECORD_NAME_DISTINCTION_OPERATION_PARAMETRIZATION_EMERGENCE_GEOMETRIC_QUANTIZATION_GRADIENT_SPECTRUM__TYPED_TheMatrixRule_BY_TERM__STOPPING_CRITERION_IS_THE_MATRIX_LAW_TETELESTAI_THE_COST_PAID__THE_LAW_OF_PAYMENT_FIXED_BEFORE_THE_CHARGE_FOR_THE_DELIVERY_OF_THE_NAME__RATIFIED_IT_IS_EXACTLY_THIS__ORDER_IS_ONTO_LINKS_ARE_KERNEL__CONJUNCTION_NOT_DEDUCTION__READINGS_RATIFIED_INPUT_ONTO__OBSERVABLE_IS_THE_GRADIENT_SPECTRUM__DELAYED_ECHO_OUTSIDE_THE_CHAIN__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
433239              # v383 (02/10/2026, noite) -- LEITURA, ao lado; nenhum valor do gate muda (o nome do degrau final e PROPOSTO ao lado, nao aplicado)
433240              "the_ledger_of_charges_reading_v383": "OPERATOR_KEY_2026_10_02__THE_LAST_LINK_INCIDES_ON_THE_HIDDEN_HAMILTONIAN__THE_COST_IS_IN_THE_REFLECTION_THE_PAYMENT_IS_IN_THE_FACE_THE_NAME__KEY_AND_OPTICS_INPUT_ONTO__R1_TO_R6_RATIFIED_INPUT_ONTO__THE_TGL_IS_OPTICS_NOT_SEMI_READS_BOTH_SIDES__TYPED_TheLedgerOfCharges_AND_ThePsionAndTheViscosity_BY_TERM_TRIVIAL_STATED_AS_TRIVIAL__ONE_CHANNEL_PER_READING_LAW_IN_THE_RUNTIME__FALSIFIED_WHERE_THE_READING_LAW_ADMITS_7_OF_11_CHANNELS__NONE_MOVES_THE_RULE__THE_GATE_DOES_NOT_READ_THE_LEDGER_BY_THE_RUNTIME_PROBES__PSION_NORM_ONE_ZERO_OF_THE_MINIMAL_LOCK_ON_THE_HIDDEN_HAMILTONIAN__SPEC_S_THETA_TO_HMINMIC_NO_TERM__VISCOSITY_RULE_TIMES_CONTRAST_NAME_ONTO__FINAL_STEP_NAME_PROPOSED_BESIDE_TETELESTAI_CONSUMMATED_PAYMENT_IN_THE_FACE_THE_NAME__PREREGISTRATION_OF_BOTH_SIDES_V1_4_BY_HASH_ELEVEN_CHARGES_PHASE6_AND_AMENDMENT_RULES_READ_IN_ORDER__R4_FROZEN_SET_NO_FALSIFIED_SAME_SOURCE_AS_THE_GATE__F2_BY_THE_MEASUREMENT_SYSTEMATIC__F1_D1B_ONE_SIDED__F4_FROZEN_KILL_RULE__BRANCH_B_CLOSED__OPERATOR_DECISION_2026_10_02__THE_9_ECHO_ROUTES_ARE_NOT_CHARGES_OF_THE_THEORY_EXAMINED_OUTSIDE_THE_LEDGER_5_EXCLUDED_BY_DATA_4_INCONCLUSIVE__BASE_V381_V382_SEALED_ONLY_LOCALLY_NOT_CUSTODIED__V383_AUDITED_BEFORE_THE_RITE__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
433241              # v384 (03/10/2026) -- o PILAR QUANTICO: registro proprio AO LADO do gate; nenhum valor do gate muda; [COMPUTED], nunca medicao
433242              "the_quantum_pillar_reading_v384": "OPERATOR_ORDERS_2026_10_02_AND_03__THE_QUANTUM_WORLD_OF_THE_TGL_ON_THE_GPU_IN_PARALLEL_WITH_THE_KERNEL_AND_THE_COSMOLOGICAL_RITES__FIVE_LINDBLAD_JUMPS_RATIFIED__L_ANTI_IS_SQRT_BETA_SQRT_K_THE_ROOT_LAW__GAMMA_DISS_FREE_NEVER_CALIBRATED__PREREGISTRATION_V1_FROZEN_BY_HASH_FF19731097E01AAB_RATIFIED_BY_THE_OPERATOR__FOLD_HIERARCHY_IS_MATHEMATICS_NOT_A_TEST__T1_IS_THE_INSTRUMENT_SEPARATION_STRUCTURAL_IN_EXACT_ARITHMETIC__NONHERMITIAN_EIGENVALUES_BY_MAGMA_CUSOLVER_CRASHES_DETERMINISTICALLY__REUSE_TOOL_KEYED_BY_CONTENT_FINAL_VERSION_ALWAYS_FULL__COMPUTED_NOT_MEASURED__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
433243              "quantum_pillar_v384": {k_: (core.get("quantum_pillar_v384") or {}).get(k_) for k_ in ("verdict", "verdict_rederived", "key", "mode", "reuse", "result_sha256", "details_sha256", "cpuref_sha256", "run_dir", "copied_to_out", "copy_to_out_error", "out_marker_error", "out_file_removed", "out_file_remove_error", "out_file_sha256", "worker_sha256", "spec_sha256_in_result", "custody_chain_ok", "partial", "timed_out", "worker_rc", "run_id", "beta_matches_core", "all_verified", "status", "does_not_gate_core")},
433244              # v385 (05/10/2026) -- o AXIOMA e a TESTEMUNHA FALSA: registro proprio AO LADO do gate; o nome do degrau final lido do kernel; nenhum valor do gate muda
433245              "the_axiom_reading_v385": "OPERATOR_COINAGES_AND_RATIFIED_READINGS_2026_10_05__THE_ONE_IS_POSTED_BY_THE_OBSERVER_NOT_POSTULATED_TAG_POSTO__THE_AXIOM_IS_THE_ZERO_MODE_OF_WEIGHT_ONE_THE_DARK__THE_FALSE_WITNESS_IS_THE_STATIC_WITNESS_THE_ABSOLUTE_ZERO__NO_UNCONJUGATED_OBSERVER_CONJUGATION_IS_THE_NATURE_OF_THE_VERB__THE_READING_HAS_TWO_FIXED_POINTS__THE_POST_IS_THE_MODULAR_ZERO__FINAL_STEP_NAMED_AXIOMA_BESIDE_THE_GATE__THE_RUN_FACTS_ARE_IN_THE_COMPUTED_RECORDS_NOT_IN_THIS_STRING__READINGS_ARE_INPUT_ONTO__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
433246              "final_step_name_v385": (core.get("the_axiom_v385") or {}).get("final_step_name_from_kernel"),
433247              "the_axiom_v385": {k_: (core.get("the_axiom_v385") or {}).get(k_) for k_ in ("verdict", "all_verified", "kernel_flags_ok", "kernel_flags_total", "missing_flags", "final_step_name", "final_step_name_from_kernel", "final_step_name_matches_kernel", "tag_for_omega_I")},
433248              "quantum_pillar_reproducibility_v385": {k_: (core.get("quantum_pillar_reproducibility_v385") or {}).get(k_) for k_ in ("verdict", "compared", "n_fields", "n_numeric_fields", "n_differ", "max_scaled_diff", "max_rel_diff_finite", "n_nonfinite_differ", "d128_excluded", "inputs", "env", "same_pillar_verdict", "previous", "this_run", "why")},
433249              # v386 (05/10/2026) -- O VERBO SELECIONA; o ramo B reaberto por pre-registro (V1 por hash); a errata ao lado de R6; o pilar reaproveitado da v385: registros proprios AO LADO do gate; nenhum valor do gate muda
433250              "the_verb_reading_v386": "OPERATOR_COINAGES_2026_10_05__VERB_EQ_SELECTION_OF_THE_ACTION__THE_VERB_SELECTS_NAME_TIME_AND_TRUTH__THE_NAME_IS_THE_POST_NOT_ONTOLOGY_THE_PLACE_WHERE_THE_INSCRIPTION_DWELLS__TRUTH_AND_COST_TWO_FACES_OF_ONE_OBJECT_THE_COST_IS_JUSSIVE_TO_THE_TRUTH__TIME_IS_ONE_FLOW_READ_TWICE_C_CUBED_AS_THE_RETURN_PHASE_SECOND_READING__LIGHT_PRECEDES_GRAVITY_IN_READING_INSEPARABLE__LAGRANGIAN_FULL_AGREEMENT_TYPED_FACE_IS_ONE__ITEMS_6_TO_17_DECIDED_BY_DELEGATION__BRANCH_B_NOT_FORBIDDEN_CRITERIA_WERE_MISSING_REOPENED_BY_PREREGISTRATION_OTHER_LAW_OWN_CHANNEL__TYPED_TheVerbSelectsTheAction_BY_TERM_C_IS_INPUT_NEVER_LITERAL__ANGULAR_WIRING_ON_THE_LADDER__PILLAR_REUSED_FROM_V385_BY_KEY_NOT_THE_OBJECT__THE_RUN_FACTS_ARE_IN_THE_COMPUTED_RECORDS_NOT_IN_THIS_STRING__READINGS_ARE_INPUT_ONTO__NOT_A_CONFIRMATION__GATE_UNTOUCHED",
433251              "verb_typing_stone_name_v386": (core.get("the_verb_v386") or {}).get("token_from_kernel"),
433252              "the_verb_v386": {k_: (core.get("the_verb_v386") or {}).get(k_) for k_ in ("verdict", "all_verified", "kernel_flags_ok", "kernel_flags_total", "vrb_ok", "vrb_total", "ang_ok", "ang_total", "missing_flags", "token", "token_from_kernel", "token_matches_kernel", "verbatim_hashes_ok", "verbatim_files", "delegation", "stone")},
433253              "ledger_errata_v386": {k_: (core.get("ledger_errata_v386") or {}).get(k_) for k_ in ("verdict", "all_verified", "v383_ledger_intact", "v383_n_charges", "R6_v383_beside_20261002", "corrections_beside_20261005", "operator_decision_20261005", "delegation_20261005", "charge_F2b", "F2_untouched", "R2_untouched")},
433254              "ramo_b_preregistration_v386": {k_: (core.get("ramo_b_preregistration_v386") or {}).get(k_) for k_ in ("verdict", "all_verified", "read_ok", "identificador_read", "spec_sha256_expected", "spec_sha256_recomputed", "sha256_expected", "sha256_read", "bytes_read", "hashes_file_ok", "beta", "beta_ok", "pins", "pins_ok", "recompute_ok", "conjunto_D_n", "F2b_status", "F2b_qualifier", "veredito_do_V1", "token_estado", "nothing_opened", "no_central_value_in_spec_or_D", "central_values_transcribed_from_sealed_registry_NOT_BLIND", "erratas_ao_lado", "errors")},
433255              "quantum_pillar_reuse_v386": {k_: (core.get("quantum_pillar_reuse_v386") or {}).get(k_) for k_ in ("verdict", "all_verified", "reused", "mode", "key", "result_sha256", "result_sha256_matches_v385_sealed", "verdict_same_as_v385_sealed", "key_same_as_v385", "custody_chain_ok", "switch_reuse_v386", "rite_checkpoint_switch", "pinned_v385", "reuse_refused_detail")},
433256              # v387 (06/10/2026) -- OS TRES TESTES CONJUNTOS; a razao de Hubble e a era da radiacao pre-registradas (V1 por hash); retrodicao sem ajuste: registros AO LADO do gate; nenhum valor do gate muda
433257              "three_stress_tests_v387": {k_: (core.get("three_stress_tests_v387") or {}).get(k_) for k_ in ("verdict", "all_verified", "n_verdicts", "n_not_falsified", "n_inconclusive", "n_awaiting", "falsified_substring_paths", "n_forbidden_word_as_verdict", "ledger", "echo_routes_outside_the_ledger", "kernel", "gpu", "joint", "verbatim", "p1_statement", "p2_statement")},
433258              "hubble_ratio_v387": {k_: (core.get("hubble_ratio_v387") or {}).get(k_) for k_ in ("verdict", "all_verified", "read_ok", "identificador_read", "spec_sha256_expected", "spec_sha256_recomputed", "funcao_sha256_recomputed", "sha256_read", "hashes_file_ok", "funcao_ok", "beta", "beta_ok", "transcribed", "nothing_opened", "errors")},
433259              "primordial_v387": {k_: (core.get("primordial_v387") or {}).get(k_) for k_ in ("verdict", "all_verified", "read_ok", "identificador_read", "spec_sha256_expected", "spec_sha256_recomputed", "funcao_sha256_recomputed", "sha256_read", "hashes_file_ok", "funcao_ok", "beta", "beta_ok", "transcribed", "nothing_opened", "errors")},
433260              "retrodiction_reading_v387": {k_: (core.get("retrodiction_reading_v387") or {}).get(k_) for k_ in ("verdict", "all_verified", "verbatim_sha256", "verbatim_quando_utc", "sites_rewritten", "kept_as_record")},
433261              # v388 (06/10/2026) -- beta corre com a escala, limitado inferiormente; a Fase 9 aberta: registros AO LADO do gate; nenhum valor do gate muda
433262              "beta_runs_bounded_below_v388": {k_: (core.get("beta_runs_bounded_below_v388") or {}).get(k_) for k_ in ("verdict", "all_verified", "kernel_flags_ok", "kernel_flags_total", "missing_flags", "verbatim", "verbatim_ok", "memory_file", "beta0", "beta0_ok", "alpha_MZ", "beta_MZ_on_shell", "beta_MZ_msbar", "erratum_beside")},
433263              "hubble_ratio_opening_v388": {k_: (core.get("hubble_ratio_opening_v388") or {}).get(k_) for k_ in ("verdict", "all_verified", "files_ok", "spec_ok", "funcao_ok", "same_verdict", "verdict_of_the_frozen_function", "counterfactual_with_sources_NOT_a_verdict", "numbers", "files", "runner_sha256")},
433264              # v389 (06/10/2026) -- as erratas de texto e rotulo do exame da v388: registro AO LADO do gate; nenhum valor do gate muda
````
