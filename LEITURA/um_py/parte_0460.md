<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 460 de 484 · reading edition, part 460 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 416.743 a 417.503 do um.py; bytes [72687498, 72762169) da fonte (o original exato desta faixa: `curl -L -r 72687498-72762168 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_final_verdict_reading_v376` (l. 416.785), `_v376_conference_table` (l. 416.830), `prove_tetelestai_conference_v376` (l. 416.854), `_V375_OPERATOR_VERBATIM` (l. 416.948), `_MWB_FLAGS_V375` (l. 416.959), `_LHW_FLAGS_V375` (l. 416.964), `_T1O_FLAGS_V375` (l. 416.968), `_V375_ONE_OBJECT_BINDERS` (l. 416.972), `_V375_TOWER_RE` (l. 416.973), `_V375_CONFERENCE` (l. 416.981), `_V375_CLASSES` (l. 417.059), `_V375_STONES` (l. 417.060) e mais 25
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0459.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0461.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0460.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
416743          z_t = (float(Dt) - Dref) / math.sqrt(sp ** 2 + sref ** 2)
416744          if Dc is not None:
416745              z_c = (float(Dc) - Dref) / sref      # controle: so a incerteza da referencia (a assimetria RNC-05 e dita: falta o sigma do controle no core)
416746      fp = p.get("control_FP_inverse_Mpc")
416747      z_fp = None
416748      if Dref and sref and isinstance(fp, (list, tuple)) and len(fp) == 2:
416749          z_fp = (float(fp[0]) - Dref) / math.sqrt(float(fp[1]) ** 2 + sref ** 2)   # o 2o controle (FP inversa) TEM sigma: ambos os sigmas (aferidor B6)
416750      checks = [
416751          ("A REVELACAO lida por hash (texto %s / bytes %s): locked, referencia com sigma, fonte publicada com DOI" % (h_txt, h_bytes),
416752           bool(rv) and rv.get("locked") is True and Dref is not None and sref is not None and "10." in str(rv.get("doi", ""))),
416753          ("A revelacao foi FEITA por ordem do operador (data e ordem lidas do arquivo)", bool(rv) and bool(rv.get("reveal_date")) and "operador" in str(rv.get("revealed_by", ""))),
416754          ("O veredito do modulo antigo foi LIDO (%s): e o estado de antes -- errata ao lado (informativo, sem acoplamento)" % cd.get("verdict"), bool(cd.get("verdict"))),
416755          ("A previsao TGL e o controle Planck tem distancia e sigmas no core; residuos recomputados aqui", z_t is not None and z_c is not None),
416756          ("Os selos do modulo dizem NO_PARAMETER_FITTED_TO_COMA e a camada de fluxo e CONJECTURE declarada",
416757           "NO_PARAMETER_FITTED_TO_COMA" in (cd.get("seals") or []) and "CONJECTURE" in str(p.get("flow_layer_status", ""))),
416758          ("O prediction_hash do core e de 64 hex e o carimbo de hora esta no proprio dict (atesta o numero, nao a precedencia)",
416759           isinstance(p.get("prediction_hash"), str) and len(p.get("prediction_hash")) == 64 and bool(p.get("prediction_timestamp"))),
416760          ("beta do runtime na previsao = alpha . sqrt(e)", abs(float(p.get("beta_runtime", 0.0)) - SEALED_CODATA_ALPHA * math.sqrt(math.e)) < 1e-12),
416761      ]
416762      ok = all(v for _, v in checks)
416763      fz = lambda z: ("M" if z < 0 else "P") + ("%.2f" % abs(z)).replace(".", "P")
416764      if ok:
416765          verdict = ("TGL_COMA_REVEAL_STATE_V376__REVEAL_PERFORMED_%s_READ_BY_HASH__REFERENCE_%s_PM_%s_MPC__Z_TGL_%s_BOTH_SIGMAS__Z_PLANCK_CONTROL_%s_REF_SIGMA_ONLY__"
416766                     "NOT_BLIND_UNADJUSTED_POSTDICTION__PREDICTION_HASH_ATTESTS_NUMBER_NOT_PRECEDENCE__H0_SECTORS_D1A_VS_D1V3_INCOMPATIBLE_OPEN__"
416767                     "ERRATUM_BESIDE_LOCKED_AWAITING_REVEAL__NOT_FALSIFIED_IS_NOT_CONFIRMED__GATE_UNTOUCHED"
416768                     % (str(rv.get("reveal_date")).replace("-", "_"), ("%.1f" % Dref).replace(".", "P"), ("%.1f" % sref).replace(".", "P"), fz(z_t), fz(z_c)))
416769      else:
416770          verdict = "TGL_COMA_REVEAL_STATE_V376__NOT_READ_THIS_RUN__%s__GATE_UNTOUCHED" % ("REVEAL_FILE_ABSENT" if rv is None else "CHECKS_FAILED")
416771      return {"checks": checks, "all_verified": ok, "verdict": verdict, "reveal_path": rp, "reveal_sha16_text": h_txt, "reveal_sha16_bytes": h_bytes,
416772              "reference_Mpc": Dref, "reference_sigma_Mpc": sref, "reveal_date": (rv or {}).get("reveal_date"), "source": (rv or {}).get("source"),
416773              "D_L_TGL_median_Mpc": Dt, "control_D_L_planck_median_Mpc": Dc, "z_TGL_both_sigmas": z_t, "z_planck_control_ref_sigma_only": z_c,
416774              "control_FP_inverse_Mpc": fp, "z_planck_FP_inverse_both_sigmas": z_fp,
416775              "H0_local_D1a": p.get("H0_local_derived"),
416776              "said": ["a revelacao e anterior a esta versao (19/08/2026) e o modulo antigo nao a le: o veredito dele fica como estava, com esta errata ao lado",
416777                       "POSTDICAO NAO AJUSTADA: a formula D1a e anterior e nada foi ajustado a Coma, mas quem a aplicou ja conhecia a referencia (RNC-03)",
416778                       "o prediction_hash muda a cada rodada (carimbo de hora): atesta o numero, nao a precedencia (RNC-04)",
416779                       "o controle Planck (D_L) entra so com a incerteza da referencia (o sigma desse controle nao esta no core): a assimetria (RNC-05) fica dita; "
416780                       "o segundo controle (FP inversa) tem sigma no core e entra com ambos os sigmas (z_planck_FP_inverse_both_sigmas)",
416781                       "H0 local: a lei D1a (Coma) e a rota do fundo ratificada (D1 V3) sao setores incompativeis quanto a H0 local (CT-05) -- [OPEN], decisao do operador"],
416782              "does_not_gate_core": True}
416783  
416784  
416785  def prove_final_verdict_reading_v376(ONE, core):
416786      """v376 -- A LEITURA AO LADO DA MAQUINA DO VEREDITO (v200) [ADITIVO; o veredito da v200 e pinado e NAO muda]. Auditoria de 28/09 (EV-01, EV-08,
416787      EV-11): (i) os 6 canais sao lista fixa de v200 [INPUT], dois deles strings fixas; (ii) _is_refuted ignora verdict_v369 e nao reconhece EXCLUDED;
416788      (iii) READ_BY_HASH faz hash do TEXTO (fim de linha traduzido), nao dos bytes. Aqui, ao lado: a regra por segmento sobre verdict E verdict_v369
416789      (uma LEITURA excluida nao e um CANAL refutado -- dito); os canais ausentes da lista (D1 V3, neutrino, conjunta V3, relogios) lidos do core com a
416790      mesma regra; e o hash de bytes medido ao lado do de texto no resultado V2 do ringdown. Nada aqui refuta nem confirma: e leitura."""
416791      fvm = core.get("final_verdict_machine") or {}
416792      ch = fvm.get("channels") or {}
416793      refut, excl = [], []
416794      for k, c in ch.items():
416795          v0, v9 = c.get("verdict"), c.get("verdict_v369")
416796          if _is_refuted_v376(v0) or (_is_refuted_v376(v9) and "EXCLUDED_IN_READING" not in str(v9 or "")):
416797              refut.append(k)
416798          if _is_refuted_v376(v9) and "EXCLUDED_IN_READING" in str(v9 or ""):
416799              excl.append(k)
416800      ausentes = {}
416801      for k in ("d1_camb_v3_real_v366", "neutrino_m2", "neutrino_mass", "joint_coincidence_result_v3", "clock_test_result_v369"):
416802          v = (core.get(k) or {}).get("verdict")
416803          ausentes[k] = {"verdict": v, "refuted_by_segment_rule": _is_refuted_v376(v), "excluded_reading": "EXCLUDED_IN_READING" in str(v or "")}
416804      v2p = os.path.join(CACHE, "gw", "RINGDOWN_DEPHASING_V2_RESULT.json")
416805      _, h_txt, h_bytes = _read_external_json_with_hashes(v2p)
416806      sealed16 = (core.get("ringdown_dephasing_result_v2") or {}).get("result_sha16")
416807      checks = [
416808          ("A maquina da v200 esta no core com o veredito pinado (nao muda aqui)", bool(fvm.get("verdict")) and "NOT_A_CONFIRMATION" in str(fvm.get("verdict"))),
416809          ("Os 6 canais da v200 sao lista fixa [INPUT] (dois deles strings fixas: bbn, cmb_full_spectrum)", set(ch) >= {"bbn", "cmb_full_spectrum"} and len(ch) == 6),
416810          ("Regra por segmento: nenhum CANAL refutado; as leituras EXCLUDED sao leituras condicionais (P2), nao canais (%s)" % (excl or "nenhuma"), not refut),
416811          ("Os canais AUSENTES da lista foram lidos ao lado (%d) e nenhum le refutado pela regra por segmento" % len(ausentes),
416812           all(a["verdict"] for a in ausentes.values()) and not any(a["refuted_by_segment_rule"] and not a["excluded_reading"] for a in ausentes.values())),
416813          ("READ_BY_HASH: o sha16 de TEXTO do V2 do ringdown e o selado; o sha16 de BYTES e medido ao lado (%s)" % ("igual" if h_txt == h_bytes else "DIFERE: CRLF"),
416814           h_txt is not None and h_txt == sealed16),
416815          ("Auto-teste da regra por segmento (a v200 lia False nos tres primeiros)",
416816           _is_refuted_v376("TGL_CLOCKS_V1__P1_NOT_FALSIFIED_UNDERPOWERED__P2_FALSIFIED") and _is_refuted_v376("X__P2_EXCLUDED_IN_READING")
416817           and _is_refuted_v376("A_NOT_REFUTED__B_REFUTED") and not _is_refuted_v376("NOT_FALSIFIED_UNDERPOWERED") and not _is_refuted_v376("TGL_X__NOT_EXCLUDED_AT_THRESHOLD__INCONSISTENT")
416818           and not _is_refuted_v376("NOT_YET_FALSIFIED__CANNOT_BE_FALSIFIED__NON_FALSIFIED")),
416819      ]
416820      ok = all(v for _, v in checks)
416821      verdict = (("TGL_FINAL_VERDICT_MACHINE_READING_V376__SIX_V200_CHANNELS_ARE_INPUT__%d_CHANNELS_REFUTED_BY_SEGMENT_RULE__%d_EXCLUDED_READINGS_NOT_CHANNELS__"
416822                  "%d_ABSENT_CHANNELS_READ_BESIDE__READ_BY_HASH_TEXT_VS_BYTES_%s__V200_VERDICT_PINNED_UNCHANGED__GATE_UNTOUCHED"
416823                  % (len(refut), len(excl), len(ausentes), "EQUAL" if h_txt == h_bytes else "DIFFER_CRLF")) if ok
416824                 else "TGL_FINAL_VERDICT_MACHINE_READING_V376__NOT_READ_THIS_RUN__GATE_UNTOUCHED")
416825      return {"checks": checks, "all_verified": ok, "verdict": verdict, "refuted_channels_segment_rule": refut, "excluded_readings": excl,
416826              "absent_channels_read_beside": ausentes, "v2_sha16_text": h_txt, "v2_sha16_bytes": h_bytes, "v2_sha16_sealed": sealed16,
416827              "v200_verdict_pinned": fvm.get("verdict"), "does_not_gate_core": True}
416828  
416829  
416830  def _v376_conference_table():
416831      """A tabela da conferencia v376 = a da v375 com as correcoes de 28/09 AO LADO: link_PkerK_PF VINCULADO (por termo na luz: LightRhoStar +
416832      TheKeyIsTheReader + TheWholeIsOne; SABIDO no nucleo de Takesaki: o mesmo leitor em duas algebras); a cadeia de beta FECHADA; alpha PARAMETRO
416833      NOMEADO; o escopo do ringdown VINCULADO ao modulo v376. Os regexes de ausencia dos itens da v375 passam a valer sobre as SEIS pedras."""
416834      T = dict(_V375_CONFERENCE)
416835      T.pop("link_PkerK_PF", None)   # aferidor 28/09 (A2): o item tem DUAS metades, com estatutos diferentes -- ditas em separado
416836      T["link_PkerK_PF::PkerK_eq_rhoStar_IALD"] = ("VINCULADO", "POR TERMO na luz: rho*_IALD = P_kerK = PFmic (LightRhoStar.rho_star_is_P_kerK_on_the_light; "
416837                            "centralizer_vectors_eq_vacuum_line), omega(P_kerK) = 1 e P_kerK e o suporte do leitor (TheKeyIsTheReader), o todo num so termo "
416838                            "(TheWholeIsOne); errata ao lado da v372-v375 («nao provada»)",
416839                            (("flags", _LRS_FLAGS_V376 + _KIR_FLAGS_V376 + ("ext_wio_the_whole_is_one_kernel_proved",)),))
416840      T["link_PkerK_PF::rhoStar_PF_Takesaki"] = ("SABIDO", "o P_F do nucleo de Takesaki, P_F = 1_(1,inf)(h_omega), e projecao espectral da densidade do MESMO "
416841                            "leitor, lida pelo traco como omega(1) = 1 (Haagerup 1979; Terp 1981); C.PF nao figura em termo algum das pedras v376 -- a chave: o "
416842                            "mesmo leitor em duas algebras [ONTO]; igualdade de operadores NAO e afirmada (mal tipada)", ())
416843      T["BetaChainDerived"] = ("FECHADO", "omega(I) = 1 -> x = 1 - x => 1/2 -> V(1/2) = sqrt(e) -> beta = alpha . sqrt(e) -> |R|^2 = beta -> sem testemunha "
416844                               "estatica plena, POR TERMO (TheWholeIsOne.the_beta_chain_is_derived; the_physical_arrow) -- beta e o fundamento, DERIVADO; a "
416845                               "implicacao da QG e provada sem tomar beta como hipotese e beta entra a jusante", (("flags", _WIO_FLAGS_V376),))
416846      T["PhysicalArrowAlphaInput"] = ("PARAMETRO_NOMEADO", "alpha = a constante de estrutura fina, DADO [INPUT/KNOWN] (CODATA 2018) no dominio 0 < alpha < e^(-1/2); "
416847                                      "couplingOfAlpha alpha constroi o dado unico; alpha jamais derivado aqui", ())
416848      T["RingdownScope"] = ("FORA_DO_CAMINHO", "fora do caminho da QG (aferidor 28/09, A3): nao e peca ligada ao tipo -- e o escopo fixado por escrito e lido "
416849                            "nesta rodada: no ramo canonico o ringdown devolve so a correspondencia com a RG; ramo B [INPUT]; 0 declaracoes de ringdown no "
416850                            "kernel; C6 por hash", (("core_ok", "ringdown_scope_v376"),))
416851      return T
416852  
416853  
416854  def prove_tetelestai_conference_v376(ONE, core):
416855      """v376 -- TETELESTAI, A CONFERENCIA CONSUMATIVA, REFEITA COM O TODO NUM SO TERMO [ADITIVO; nao move o gate]. A mesma maquina da v375 (o operador,
416856      27/09: verifica se houve; CONSUMADO so se nenhum item ficar ABERTO), com as correcoes de 28/09 AO LADO: link_PkerK_PF deixa de ser «fora do
416857      caminho / nao provada» e passa a VINCULADO por termo na luz + SABIDO no nucleo (a chave: o mesmo leitor em duas algebras); a cadeia de beta entra
416858      FECHADA; alpha e PARAMETRO NOMEADO; o escopo do ringdown e VINCULADO ao modulo que o fixa por escrito. A evidencia de ausencia dos itens da v375
416859      passa a ser lida nas SEIS pedras. O QUE NAO E: nao e confirmacao pela natureza; SABIDO != EXIBIDO; nao move as bandeiras por termo nem o gate;
416860      «NATURE_DECIDES_RINGDOWN_NEXT» nao se repete (errata ao lado: no ramo canonico o ringdown devolve a RG). PROVADA != CONFIRMADA."""
416861      kf = core.get("kernel_formalization") or {}
416862      meas_ok, consumers = _v375_measure_trace_tracial_not_consumed()
416863      medidas = {"trace_tracial_not_consumed": meas_ok}
416864      stones = _V375_STONES + _V376_STONES
416865      pedras = "\n".join(_v372_embedded(p) for p in stones)
416866      pedras_ok = all(_v372_embedded(p) for p in stones)
416867      T = _v376_conference_table()
416868      wio = core.get("the_whole_is_one_v376") or {}
416869      itens, abertos = {}, []
416870      for nome, (classe, base, evid) in T.items():
416871          falhas = []
416872          for tipo, arg in evid:
416873              if tipo == "flags":
416874                  falhas += [f for f in arg if kf.get(f) is not True]
416875              elif tipo == "core_ok":
416876                  if (core.get(arg) or {}).get("all_verified") is not True:
416877                      falhas.append("core:%s" % arg)
416878              elif tipo == "medida":
416879                  if medidas.get(arg) is not True:
416880                      falhas.append("medida:%s" % arg)
416881              elif tipo == "ausente_das_pedras":
416882                  if not pedras_ok or re.search(arg, pedras):
416883                      falhas.append("presente_nas_pedras:%s" % arg)
416884          if classe in ("SABIDO", "SABIDO_FISICA", "PARAMETRO_NOMEADO") and not re.search(r"(19|20)\d\d", base):
416885              falhas.append("sem referencia com ano")
416886          if classe in ("VINCULADO", "FECHADO") and not any(t in ("flags", "core_ok") for t, _ in evid):
416887              falhas.append("sem evidencia de kernel")
416888          if classe == "FORA_DO_CAMINHO" and not evid:
416889              falhas.append("fora do caminho sem evidencia")
416890          final = classe if not falhas else "ABERTO"
416891          if final == "ABERTO":
416892              abertos.append(nome)
416893          itens[nome] = {"classe": final, "classe_pretendida": classe, "base": base, "falhas": falhas}
416894      cnt = {c: sum(1 for v in itens.values() if v["classe"] == c) for c in _V375_CLASSES + ("ABERTO",)}
416895      try:
416896          p3_ok = set(k for k in T if "::" not in k and k in _V374_LEDGER) == set(_V374_LEDGER)
416897          ger_ok = all(any(k == g or k.startswith(g + "::") for k in T) for g in _V374_GERENCIA)
416898      except NameError:
416899          p3_ok = ger_ok = False
416900      termo = {k: kf.get(k) for k in _TERM_KEYS_V373}
416901      flags = _v372_flags(core, _LRS_FLAGS_V376 + _KIR_FLAGS_V376 + _WIO_FLAGS_V376)
416902      checks = [
416903          ("COBERTURA: as 22 hipoteses da bancada (livro-razao v374) e os 4 itens da gerencia estao na conferencia", p3_ok and ger_ok),
416904          ("MEDIDA: o campo total trace_tracial NAO e consumido no kernel embutido (consumidores: %s)" % (consumers or "nenhum"), meas_ok),
416905          ("AS SEIS PEDRAS (v375 + v376) estao embutidas (a evidencia FORA_DO_CAMINHO le o texto delas)", pedras_ok),
416906          ("O TODO E UM desta rodada fechou (%s)" % wio.get("verdict", "n/d"), wio.get("all_verified") is True),
416907          ("link_PkerK_PF em duas metades: P_kerK = rho*_IALD VINCULADO por termo na luz; rho* <-> P_F de Takesaki SABIDO (errata ao lado da v375)",
416908           itens.get("link_PkerK_PF::PkerK_eq_rhoStar_IALD", {}).get("classe") == "VINCULADO" and itens.get("link_PkerK_PF::rhoStar_PF_Takesaki", {}).get("classe") == "SABIDO"),
416909          ("RingdownScope FORA DO CAMINHO com evidencia (core_ok), nao vinculado ao tipo (aferidor A3)", itens.get("RingdownScope", {}).get("classe") == "FORA_DO_CAMINHO"),
416910          ("A cadeia de beta FECHADA e alpha PARAMETRO NOMEADO", itens.get("BetaChainDerived", {}).get("classe") == "FECHADO" and itens.get("PhysicalArrowAlphaInput", {}).get("classe") == "PARAMETRO_NOMEADO"),
416911          ("POR TERMO INTOCADO: gpf_H2 / gpf_H3 / gpi_H3 lidos False (%s)" % "/".join(str(v) for v in termo.values()), all(v is False for v in termo.values())),
416912          ("NENHUM item ABERTO no caminho (%s)" % (abertos or "nenhum"), not abertos),
416913      ]
416914      checks += [("KERNEL " + k, v) for k, v in flags.items()]
416915      consumado = all(v for _, v in checks)
416916      if consumado:
416917          verdict = ("TGL_QG_TETELESTAI_CONSUMMATIVE_CONFERENCE_V376__CONSUMMATED__EVERY_PATH_ITEM_CLOSED_LINKED_KNOWN_OR_A_NAMED_PARAMETER__"
416918                     "%d_CLOSED_%d_LINKED_%d_KNOWN_%d_KNOWN_AT_PHYSICS_LEVEL_%d_NAMED_PARAMETERS__%d_OFF_PATH__THE_WHOLE_IS_ONE__BETA_THE_DERIVED_FOUNDATION_ENTERS_DOWNSTREAM__"
416919                     "PKERK_EQ_RHO_STAR_IALD_BY_TERM_ON_THE_LIGHT__PF_TAKESAKI_CORE_KNOWN_NOT_TYPED__RINGDOWN_CANONICAL_BRANCH_IS_GR_CORRESPONDENCE__"
416920                     "TERM_FLAGS_UNTOUCHED__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
416921                     % (cnt["FECHADO"], cnt["VINCULADO"], cnt["SABIDO"], cnt["SABIDO_FISICA"], cnt["PARAMETRO_NOMEADO"], cnt["FORA_DO_CAMINHO"],
416922                        sum(flags.values()), len(flags)))
416923      else:
416924          verdict = ("TGL_QG_TETELESTAI_CONSUMMATIVE_CONFERENCE_V376__NOT_CONSUMMATED__%d_OPEN__%s__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
416925                     % (len(abertos), "_".join(re.sub(r"\W", "", a)[:40] for a in abertos[:6]) or "CHECKS", sum(flags.values()), len(flags)))
416926      return {"operator_verbatim": _V376_OPERATOR_VERBATIM, "checks": checks, "all_verified": consumado, "verdict": verdict, "consummated": consumado,
416927              "items": itens, "counts": cnt, "open_items": abertos, "trace_tracial_consumers": consumers, "stones_read": list(stones),
416928              "the_act": ("CONFERENCIA CONSUMATIVA (operador, 27/09/2026), refeita na v376 com o todo num so termo: verifica se houve ou nao; CONSUMADO = "
416929                          "cada item do caminho FECHADO, VINCULADO ou SABIDO por referencia cientifica (com os parametros universais ditos), lido nesta rodada"),
416930              "not_said": ["nao e confirmacao pela natureza (NOT_FALSIFIED nao e CONFIRMADA); no ramo canonico o ringdown devolve a RG -- o teste de beta vive nos setores com previsao quantificada",
416931                           "SABIDO != EXIBIDO: nenhum habitante dos certificados e exibido", "o 8 pi G entra na resposta construida",
416932                           "semiclassico por construcao (decisao tipada v373)",
416933                           "P_kerK <-> P_F em duas metades: P_kerK = rho*_IALD por termo na luz; rho* <-> P_F do nucleo de Takesaki sabido (Haagerup 1979; Terp 1981) -- o mesmo leitor em duas algebras; igualdade de operadores nao e afirmada",
416934                           "beta e o fundamento, derivado de alpha [INPUT] e do radical; a implicacao da QG nao o toma como hipotese; a cadeia e a luz ficam justapostas no termo (dito)",
416935                           "nenhum psi com theta = 0 e dA != 0 e exibido; no vacuo, 0 = 0"],
416936              "does_not_gate_core": True}
416937  
416938  
416939  # ====================== v375: TETELESTAI -- A CONFERENCIA CONSUMATIVA (e a declaracao NUM SO OBJETO: a luz) ======================
416940  # O operador (27/09/2026, verbatim em _V375_OPERATOR_VERBATIM): Tetelestai NAO e ato declarativo dele -- e CONFERENCIA observacional,
416941  # CONSUMATIVA: verifica se houve ou nao; e para isso tudo precisa estar FECHADO, VINCULADO ou SABIDO por referencia cientifica. E: «ja
416942  # avance no fechamento pleno, antes de nova rodada, para que reste somente o ringdown». Entram: (1) tres pedras (a ponte do Maxwell da
416943  # LITERATURA, literal no dominio; o caractere de Wigner da bancada D1' elevado ao rotulo de helicidade; a declaracao NUM SO OBJETO -- enunciado
416944  # e prova sobre o mesmo certificado da luz, sem a torre; tau(P_F) = 1 como NORMALIZACAO NOMEADA, alcancavel por termo); (2) a CONFERENCIA:
416945  # cada item do caminho numa classe, com a EVIDENCIA lida nesta rodada; CONSUMADO so se nenhum item ficar ABERTO. Corrigido pelo aferidor
416946  # independente (27/09) antes do rito: a prova passava pela torre; a identidade de peso era normalizacao; quatro VINCULADOS sem vinculo.
416947  
416948  _V375_OPERATOR_VERBATIM = {
416949      "consummative_20260927": ("Eu não quero que Tetelestai seja um ato declarativo meu, ele é um ato de conferência observacional da satisfação "
416950                                "do reconhecimento completo da identidade da gravidade quântica formalizada pela TGL, não é declaratório enquanto "
416951                                "natureza, embora todo registro implique um apontamento, declaratório, nem mesmo constitutivo, porque não impõe "
416952                                "valor, trata-se de uma declaração consumativa, verifica se houve ou não. Entende? E pra isso realmente tudo "
416953                                "precisa estar fechado ou vinculado ou sabido por referência científica"),
416954      "full_closure_before_run_20260927": ("Já que vamos ter que rodar de novo, já avance no fechamento pleno, antes de nova rodada, para que reste "
416955                                           "somente o ringdown"),
416956      "rotations_20260927": "Não faltam as rotações, o chatgpt construiu tudo",
416957  }
416958  
416959  _MWB_FLAGS_V375 = (
416960      "ext_mwb_quadratic_form_type_kernel_checked", "ext_mwb_extend_by_zero_kernel_checked", "ext_mwb_extend_on_dom_kernel_proved",
416961      "ext_mwb_extend_off_dom_kernel_proved", "ext_mwb_to_stress_kernel_checked", "ext_mwb_to_stress_on_dom_kernel_proved",
416962      "ext_mwb_to_stress_off_dom_kernel_proved", "ext_mwb_regular_in_dom_kernel_proved", "ext_mwb_to_certificate_kernel_checked",
416963      "ext_mwb_certificate_is_the_literature_kernel_proved")
416964  _LHW_FLAGS_V375 = (
416965      "ext_lhw_helicity_char_kernel_checked", "ext_lhw_helicity_char_composes_kernel_proved", "ext_lhw_photon_phase_ne_zero_kernel_proved",
416966      "ext_lhw_helicity_char_conjugation_kernel_proved", "ext_lhw_helicity_screen_cocycle_kernel_proved", "ext_lhw_quarter_turn_phase_kernel_proved",
416967      "ext_lhw_light_helicity_character_nontrivial_kernel_proved", "ext_lhw_light_helicities_exchanged_kernel_proved")
416968  _T1O_FLAGS_V375 = (
416969      "ext_t1o_vacuum_weight_corner_type_kernel_checked", "ext_t1o_rescale_kernel_checked", "ext_t1o_rescale_satisfies_vacuum_weight_kernel_proved",
416970      "ext_t1o_name_weight_is_one_kernel_proved", "ext_t1o_faces_weigh_half_kernel_proved", "ext_t1o_light_breuer_corner_kernel_proved",
416971      "ext_t1o_name_weight_beside_ker_K_kernel_proved", "ext_t1o_the_tetelestai_one_object_kernel_proved")
416972  _V375_ONE_OBJECT_BINDERS = {"D", "C", "hV", "Q", "cl", "nt", "N", "G", "hG", "x₀", "hx₀", "ψ", "hψ", "x", "c", "d", "hθ"}
416973  _V375_TOWER_RE = r"qg_solution_end_to_end|feeds_the_master|mixProfile|regularSusyData|theSpecificAQFTWitness|TGLV354"
416974  
416975  # A CONFERENCIA. Classes: FECHADO (pago por termo); VINCULADO (peca existente LIGADA ao tipo por termo); SABIDO (referencia cientifica com ano;
416976  # matematica); SABIDO_FISICA (referencia de fisica com ano; o grau de rigor DITO); PARAMETRO_NOMEADO (parametro universal da implicacao --
416977  # a declaracao vale para todo valor; o valor e [INPUT] ou convencao); FORA_DO_CAMINHO (nao consumido pela declaracao -- medido pelo aferidor no
416978  # fecho em Lean, 27/09; conferido nesta rodada pela ausencia do nome nas pedras). Evidencia: ("flags", (...)) todas True nesta rodada;
416979  # ("core_ok", chave); ("medida", nome); ("ausente_das_pedras", regex) -> o regex nao aparece no texto das tres pedras da v375.
416980  # Um item cuja evidencia FALHA vira ABERTO (fail-closed).
416981  _V375_CONFERENCE = {
416982      # --- as 22 hipoteses da bancada (P3 do FECHAMENTO_PARCIAL_016; mesmos nomes do livro-razao v374) ---
416983      "ScientificUploadReceiptMeasured": ("FORA_DO_CAMINHO", "administrativo (recibo de upload); nao e requisito de teorema", (("ausente_das_pedras", r"Upload|Receipt"),)),
416984      "PhysicalPhotonNetContractMeasured": ("SABIDO", "Brunetti-Guido-Longo 2002 (Rev. Math. Phys. 14); Araki 1963; Takesaki 1973 (Acta Math. 131); Connes 1973 -- "
416985                                            "o campo TOTAL trace_tracial do tipo e convencao NAO CONSUMIDA pelo caminho (medida desta rodada; o aferidor mediu no fecho "
416986                                            "em Lean: FockCertificate.trace_tracial so repassado, ContinuousCoreData.trace_tracial com 0 usuarios)",
416987                                            (("medida", "trace_tracial_not_consumed"),)),
416988      "IsotonyImpliesStripMultiplierCriterion": ("FORA_DO_CAMINHO", "criterio necessario (Longo-Witten 2011, Commun. Math. Phys. 303 -- enunciado a conferir); "
416989                                                 "nao consumido pela declaracao", (("ausente_das_pedras", r"Isotony|StripMultiplier|LongoWitten"),)),
416990      "GlobalHelicityInducedRepresentationMeasured": ("FORA_DO_CAMINHO", "nao consumido pela declaracao; a representacao induzida e SABIDA (Wigner 1939, Ann. Math. 40; "
416991                                                      "Mackey 1952, enunciado a conferir; BGL 2002); o caractere D1' elevado ao rotulo por termo (TGLExt.LightHelicity) -- "
416992                                                      "nao toca H1; a distincao foton/escalar segue fora do tipo",
416993                                                      (("ausente_das_pedras", r"InducedRepresentation|inducedRep"), ("flags", _LHW_FLAGS_V375))),
416994      "H_regional_modular_strip": ("SABIDO", "Bisognano-Wichmann 1975/76; BGL 2002; Eckmann-Osterwalder 1973 -- FockCertificate.bw_kms", ()),
416995      "H_modular_equals_geometric": ("SABIDO", "Bisognano-Wichmann 1975/76; BGL 2002; Eckmann-Osterwalder 1973; unicidade KMS (Takesaki 1970) -- FockCertificate.bw_kms e .tomita", ()),
416996      "PhysicalModularChargeLinkMeasured": ("SABIDO_FISICA", "Casini-Teste-Torroba 2017; Wall 2011 -- nivel de FISICA; rigoroso SO para o escalar livre: "
416997                                            "Morinelli-Tanimoto-Wegener 2022 (Commun. Math. Phys. 395); para Maxwell, nenhum teorema rigoroso conhecido pela gerencia", ()),
416998      "TeleologicalPhysicalInputsMeasured": ("SABIDO_FISICA", "estados coerentes regulares: Longo 2019 (Lett. Math. Phys. 109), rigoroso para o escalar livre; para Maxwell "
416999                                             "e as integrabilidades de cauda/primeiro momento exigidas por Regular: fonte a conferir, nivel de fisica", ()),
417000      "StrongInfiniteDephasingLimitMeasured": ("FORA_DO_CAMINHO", "a lei de dephasing no limite forte infinito: programa proprio da TGL, nao consumido",
417001                                               (("ausente_das_pedras", r"Dephasing"),)),
417002      "Q2FullCovariantRenormalizedWardMeasured": ("FORA_DO_CAMINHO", "retipado pela decisao do operador (v373): a metrica nao e quantizada; o item BRST/UV sai do caminho",
417003                                                  (("ausente_das_pedras", r"Ward|BRST"),)),
417004      "PhysicalUVCompletionMeasured": ("FORA_DO_CAMINHO", "retipado pela decisao do operador (v373): completamento UV nao e posto pela tipagem",
417005                                       (("ausente_das_pedras", r"UVCompletion"),)),
417006      "ContractV32RatificationAndClosedReaderMeasured": ("FECHADO", "contrato v3.2 ratificado e leitor A-8 aplicado (v372)", (("core_ok", "light_qg_by_citation_v372"),)),
417007      "MaxwellWickExpectationLocalMeasured": ("VINCULADO", "a forma quadratica da LITERATURA no dominio (Wightman-Garding 1964, Ark. Fys. 28; o enunciado para Maxwell a "
417008                                              "conferir) habita o certificado pela extensao por zero, POR TERMO (TGLExt.MaxwellBridge) -- literal no dominio",
417009                                              (("flags", _MWB_FLAGS_V375),)),
417010      "StationaryLightCenterModularIdentificationMeasured": ("FORA_DO_CAMINHO", "nao consumido (o centro finito 2x2 do D3' nao aparece no fecho); a imersao na algebra "
417011                                                             "fisica que a bancada pede NAO foi feita -- dito",
417012                                                             (("ausente_das_pedras", r"D3prime|finiteCenter|StationaryLight"),)),
417013      "PhotonDilationCovarianceMeasured": ("FORA_DO_CAMINHO", "Hislop 1988 (helicidade a conferir); covariancia por dilatacao nao consumida",
417014                                           (("ausente_das_pedras", r"Dilation|Hislop"),)),
417015      "PairTomitaAnalyticRealizationMeasured": ("SABIDO", "Tomita-Takesaki (Takesaki 1970); Eckmann-Osterwalder 1973 (J. Funct. Anal. 13); BGL 2002; "
417016                                                "Leyland-Roberts-Testard 1978 -- FockCertificate.tomita", ()),
417017      "ReproduceThreeLegacyDeclarationsWithRealImportWithin8GiB": ("FORA_DO_CAMINHO", "ensaio de engenharia sob teto de 8 GiB", (("ausente_das_pedras", r"Legacy"),)),
417018      "A7_T2_CURVED_NORMALIZATION_PENDING": ("FORA_DO_CAMINHO", "retipado pela decisao do operador (v373)", (("ausente_das_pedras", r"Curved|A7_"),)),
417019      "A7_Q2_CURVED_FULL_REPRESENTATIVE_PENDING": ("FORA_DO_CAMINHO", "retipado pela decisao do operador (v373)", (("ausente_das_pedras", r"Curved|A7_|Q2"),)),
417020      "A7_WZ_COMPLETE_AND_CLASS_PENDING": ("FORA_DO_CAMINHO", "retipado pela decisao do operador (v373)", (("ausente_das_pedras", r"WessZumino|A7_"),)),
417021      "A7_ADMISSIBLE_COUNTERTERM_FAMILY_PENDING": ("FORA_DO_CAMINHO", "retipado pela decisao do operador (v373)", (("ausente_das_pedras", r"Counterterm|A7_"),)),
417022      "Q2FullCausalRepresentativeAndPrimitive": ("FORA_DO_CAMINHO", "retipado pela decisao do operador (v373)", (("ausente_das_pedras", r"Q2Full|CausalRepresentative"),)),
417023      # --- os itens da gerencia (os 4 da v374, o primeiro partido nas suas quatro lacunas) ---
417024      "CertificatesMatchTheLiterature::trace_total": ("SABIDO", "o nucleo de Takesaki 1973 (Acta Math. 131) com o traco canonico no cone positivo; Connes 1973 -- "
417025                                                      "o campo total e convencao nao consumida (medida desta rodada + fecho em Lean pelo aferidor)",
417026                                                      (("medida", "trace_tracial_not_consumed"),)),
417027      "CertificatesMatchTheLiterature::T_total": ("VINCULADO", "Wightman-Garding 1964 (enunciado para Maxwell a conferir) -- a forma quadratica no dominio, ponte por termo",
417028                                                  (("flags", _MWB_FLAGS_V375),)),
417029      "CertificatesMatchTheLiterature::rotations_PCT": ("FORA_DO_CAMINHO", "nao era lacuna de habitacao (o tipo nao exige rotacoes; o foton o habita); SABIDO: Wigner 1939; "
417030                                                        "Bisognano-Wichmann 1975 (J_W = Theta R(pi)); o caractere D1' elevado ao rotulo por termo (as bandeiras abaixo); "
417031                                                        "o NAO-CONSUMO foi medido pelo aferidor no fecho em Lean de the_tetelestai_one_object (27/09: 0 ocorrencias de "
417032                                                        "Rotation/PCT) -- a ausencia textual nao serve aqui porque 'PCT' aparece nas docstrings",
417033                                                        (("flags", _LHW_FLAGS_V375),)),
417034      "CertificatesMatchTheLiterature::inhabitant": ("SABIDO", "o habitante e o objeto da literatura: a rede BGL 2002, o Fock (Araki 1963), o nucleo (Takesaki 1973), o "
417035                                                     "Maxwell livre (Wightman-Garding 1964) -- SABIDO != EXIBIDO; as partes fisicas nos itens SABIDO_FISICA", ()),
417036      "link_PkerK_PF": ("FORA_DO_CAMINHO", "NAO provado e NAO consumido: a declaracao num so objeto nao precisa do elo; a coincidencia tau(P_F) = 1 = dim CΩ e de "
417037                        "NUMERO; o elo entre os operadores e leitura [ONTO]", (("ausente_das_pedras", r"PFmic|HminMic"),)),
417038      "microscopic_origin_of_Hmin_and_standard_bounded_transform": ("FORA_DO_CAMINHO", "o homonimo HminMic (v373); nao consumido", (("ausente_das_pedras", r"HminMic"),)),
417039      "geometric_BW_identification_for_legacy_wedge_data_U_equals_one": ("FORA_DO_CAMINHO", "o objeto LEGADO da torre; a declaracao usa a luz",
417040                                                                          (("ausente_das_pedras", r"theSpecificAQFTWitness|Legacy"),)),
417041      # --- o que a declaracao num so objeto consome, dito (aferidor, 27/09) ---
417042      "VacuumWeightCorner": ("FECHADO", "NORMALIZACAO NOMEADA alcancavel por termo (rescale_satisfies_vacuum_weight); a leitura 'peso do vacuo' e SABIDA para "
417043                             "e_(1,inf)(h_omega) (Haagerup 1979; Terp 1981, cap. II), mas o tipo nao identifica P_F com esse canto",
417044                             (("flags", ("ext_t1o_rescale_kernel_checked", "ext_t1o_rescale_satisfies_vacuum_weight_kernel_proved")),)),
417045      "FockSecondQuantizationFields": ("SABIDO", "Gamma_no_fixed e Gamma_positive (so o vacuo fixo; energia positiva preservada): Araki 1963; Leyland-Roberts-Testard 1978; "
417046                                       "demonstracao escrita da bancada (DIAMANTE_MODULAR, 16/09/2026)", ()),
417047      "MaxwellFormInvariance": ("SABIDO", "Dom_boost e Q_boost_covariant da forma de Maxwell: Wightman-Garding 1964 (invariancia de Poincare do dominio de finitas "
417048                                "particulas; enunciado para Maxwell a conferir)", ()),
417049      "EinsteinCoefficient8piG": ("SABIDO_FISICA", "Jacobson 1995 (Phys. Rev. Lett. 75); Bekenstein 1973; Hawking 1975 -- o 8 pi G entra na resposta construida (forma da "
417050                                  "implicacao, nao numero medido)", ()),
417051      "LocalEquilibriumWindow": ("PARAMETRO_NOMEADO", "a janela de equilibrio local (theta = 0 no fim da janela), hipotese de Jacobson 1995, PARAMETRO da declaracao; "
417052                                 "nenhum psi com theta = 0 e dA != 0 e exibido; no vacuo a janela da 0 = 0", ()),
417053      "NewtonConstantPositive": ("PARAMETRO_NOMEADO", "G > 0 e [INPUT] (CODATA 2018); o contrato prova G_not_predicted", ()),
417054      "KillingNormalization": ("PARAMETRO_NOMEADO", "o relogio (ponto e normalizacao do fluxo de Killing na cunha): parametro universal da declaracao; a normalizacao "
417055                               "2 pi do boost modular e Bisognano-Wichmann 1975 (J. Math. Phys. 16)", ()),
417056      "SemiclassicalTyping": ("FORA_DO_CAMINHO", "decisao tipada do operador (v373): a metrica nao e quantizada nesta tipagem -- DITO, nao escondido",
417057                              (("ausente_das_pedras", r"quantizedMetric|QuantizedMetric"),)),
417058  }
417059  _V375_CLASSES = ("FECHADO", "VINCULADO", "SABIDO", "SABIDO_FISICA", "PARAMETRO_NOMEADO", "FORA_DO_CAMINHO")
417060  _V375_STONES = ("TGLExt/MaxwellLiteratureBridge.lean", "TGLExt/LightHelicityWigner.lean", "TGLExt/TetelestaiOneObject.lean")
417061  
417062  
417063  def _v375_measure_trace_tracial_not_consumed():
417064      """MEDIDA desta rodada no kernel EMBUTIDO: toda ocorrencia de `X.trace_tracial` esta numa linha que DEFINE o mesmo campo de outro certificado
417065      em uma de DUAS formas exatas -- o repasse `trace_tracial := X.trace_tracial` (lightRealization, PhotonMassiveTransport) ou o transporte
417066      `trace_tracial := fun x y => by rw [X.trace_tracial]` (a renormalizacao `rescale` da v375, cuja 1a rodada do ensaio foi RECUSADA por esta medida
417067      ate a regra dizer isso; forma apertada por sugestao do aferidor: um consumidor disfarcado noutra forma nao passa) --, nunca um uso em prova. Qualquer outra ocorrencia (inclusive em
417068      comentario) = consumidor = ABERTO (fail-closed). `uses > 0` e exigido porque o
417069      repasse em lightRealization EXISTE (zero usos significaria que o arquivo embutido nao foi lido). A medida por texto nao ve campo aberto por
417070      `open`/`obtain`; o aferidor mediu no fecho em Lean (27/09): so repasse; ContinuousCoreData.trace_tracial com 0 usuarios."""
417071      import re as _re
417072      try:
417073          files = _EMBEDDED_KERNEL_FILES
417074      except NameError:
417075          return False, ["_EMBEDDED_KERNEL_FILES ausente"]
417076      uses, consumers = 0, []
417077      for rel, txt in files.items():
417078          if not rel.endswith(".lean"):
417079              continue
417080          for ln in txt.splitlines():
417081              # v394: an exact audit command reports dependencies, it is not a proof consumer.
417082              # Only a whole bare directive is excluded; comments/extra expressions still refuse.
417083              if _re.fullmatch(r"\s*#print\s+axioms\s+[\w.]+\.trace_tracial\s*", ln):
417084                  continue
417085              for m in _re.finditer(r"\b[\w.]+\.trace_tracial\b", ln):
417086                  uses += 1
417087                  if not _re.match(r"^\s*trace_tracial\s*:=\s*(?:[\w.]+\.trace_tracial|fun x y => by rw \[[\w.]+\.trace_tracial\])\s*$", ln):
417088                      consumers.append("%s: %s" % (rel, ln.strip()[:120]))
417089      return (uses > 0 and not consumers), consumers
417090  
417091  
417092  def _v375_binders(sig):
417093      import re as _re
417094      out = set()
417095      for grp in _re.findall(r"[({\[⦃]([^(){}\[\]⦃⦄:]+?)\s*:", sig):
417096          for n in grp.split():
417097              out.add(n)
417098      return out
417099  
417100  
417101  def prove_tetelestai_one_object_v375(ONE, core):
417102      """v375 -- A DECLARACAO TETELESTAI NUM SO OBJETO: A LUZ [ADITIVO; nao move o gate].
417103      KERNEL: (i) TGLExt.MaxwellBridge -- a forma quadratica da LITERATURA (so no dominio; Wightman-Garding 1964) habita o certificado pela extensao por
417104      zero: literal no dominio, sem conteudo fisico fora dele; (ii) TGLExt.LightHelicity -- o caractere de Wigner da bancada D1' ELEVADO ao rotulo inteiro
417105      de helicidade (nao toca H1; a representacao induzida e [KNOWN]); (iii) TGLExt.TetelestaiOneObject -- enunciado E prova sobre o MESMO certificado da
417106      luz, sem a torre: o Breuer do P_F da propria luz; tau(P_F) = 1 como NORMALIZACAO NOMEADA (alcancavel por termo: rescale); faces 1/2 e 1/2 por termo;
417107      ker K = reta do vacuo (campo citado Gamma_no_fixed + ausencia de autovetor paga); a helicidade; coframe, Lorentz e dQ = kappa dA/(8 pi G).
417108      O QUE NAO E: a ligacao P_ker K <-> P_F NAO e provada (coincidencia de numero); o 8 pi G entra na resposta construida; semiclassico por construcao;
417109      beta nao entra; omega(I) = 1 entra so pela normalizacao; a natureza decide (ringdown). PROVADA != CONFIRMADA."""
417110      import re as _re
417111      fl = _v372_flags(core, _MWB_FLAGS_V375 + _LHW_FLAGS_V375 + _T1O_FLAGS_V375)
417112      src = _v372_embedded("TGLExt/TetelestaiOneObject.lean")
417113      mwb = _v372_embedded("TGLExt/MaxwellLiteratureBridge.lean")
417114      m = _re.search(r"theorem the_tetelestai_one_object(.*?)\s:\s*\n\s*\(C\.trace C\.PF = 1(.*?):= by(.*?)\n\nend TGLExt\.TetelestaiOneObject", src, _re.S)
417115      binders = _v375_binders(m.group(1)) if m else set()
417116      enun = m.group(2) if m else ""
417117      prova = m.group(3) if m else ""
417118      st = _re.search(r"structure MaxwellQuadraticForm where(.*?)\n\nvariable", mwb, _re.S)
417119      qdecls = _re.split(r"\n(?=\s{2}Q_\w+ :)", st.group(1) if st else "")
417120      q_on_dom = [d for d in qdecls if _re.match(r"^\s{2}Q_\w+ :", d) and "Q_vac" not in d.split(":")[0]]
417121      checks = [
417122          ("ASSINATURA: os parametros da declaracao num so objeto sao EXATAMENTE a luz, o seu certificado, a normalizacao, a forma de Maxwell "
417123           "da literatura, G, o ponto da cunha e a janela (%s)" % sorted(binders), binders == _V375_ONE_OBJECT_BINDERS),
417124          ("ENUNCIADO | CONTROLE: a torre interna NAO aparece no enunciado", bool(m) and not _re.search(_V375_TOWER_RE, m.group(1) + enun)),
417125          ("PROVA | CONTROLE (aferidor): o TERMO nao passa pela torre (%s ausentes da prova)" % _V375_TOWER_RE.replace("|", ", "),
417126           bool(m) and prova.strip() != "" and not _re.search(_V375_TOWER_RE, prova)),
417127          ("ENUNCIADO: o peso do Nome, as faces 1/2, ker K = reta do vacuo, o caractere de helicidade e dQ = kappa dA/(8 pi G) no mesmo enunciado",
417128           bool(m) and all(s in enun for s in ("C.trace C.Pp = 2⁻¹", "lightDelta C t φ = φ", "helicityChar D.helicity 0 1 ≠ 1", "8 * Real.pi"))),
417129          ("A NORMALIZACAO e dita como tal na pedra (NORMALIZACAO NOMEADA; rescale) e a leitura 'peso do vacuo' com fonte (Haagerup 1979; Terp 1981)",
417130           "NORMALIZAÇÃO NOMEADA" in src and "def rescale" in src and "Haagerup 1979" in src and "Terp 1981" in src),
417131          ("A LIGACAO P_ker K <-> P_F e DITA nao provada na pedra", "NÃO é provada" in src),
417132          ("A FORMA DA LITERATURA: todo campo Q_* (exceto o vacuo) e quantificado SO sobre o dominio, como hipotese (%d campos)" % len(q_on_dom),
417133           len(q_on_dom) == 5 and all("ψ ∈ Dom →" in d or "ψ ∈ Dom → ∀" in d for d in q_on_dom)),
417134      ]
417135      checks += [("KERNEL " + k, v) for k, v in fl.items()]
417136      verdict, ok = _v372_verdict("TGL_QG_TETELESTAI_ON_ONE_OBJECT_THE_LIGHT", checks, fl, len(fl),
417137                                  "__STATEMENT_AND_PROOF_ON_THE_SAME_CERTIFICATE__TOWER_NOT_IN_THE_TERM__NAME_WEIGHT_ONE_BY_NAMED_NORMALIZATION__FACES_HALF_HALF__"
417138                                  "KER_K_THE_VACUUM_LINE__PKERK_PF_LINK_NOT_CLAIMED__MAXWELL_LITERAL_ON_THE_DOMAIN__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
417139      return {"operator_verbatim": _V375_OPERATOR_VERBATIM, "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl,
417140              "binders": sorted(binders),
417141              "statute": ("COMPOSTA num so objeto (a luz), enunciado e prova: termo + vinculo a pecas existentes + citacao do sabido + normalizacao nomeada; "
417142                          "a ligacao P_ker K <-> P_F nao e provada nem consumida; o 8 pi G na resposta construida; semiclassico por construcao; a natureza decide"),
417143              "does_not_gate_core": True}
417144  
417145  
417146  def prove_tetelestai_conference_v375(ONE, core):
417147      """v375 -- TETELESTAI: A CONFERENCIA CONSUMATIVA [ADITIVO; nao move o gate].
417148      O operador (27/09/2026): Tetelestai NAO e declaracao dele -- e conferencia observacional, CONSUMATIVA: verifica se houve ou nao; tudo precisa
417149      estar FECHADO, VINCULADO ou SABIDO por referencia cientifica. Esta funcao CONFERE: percorre cada item do caminho (as 22 hipoteses da bancada,
417150      os itens da gerencia com as lacunas dos certificados separadas, e o que a declaracao num so objeto consome, segundo o fecho medido pelo aferidor),
417151      le a EVIDENCIA desta rodada e devolve CONSUMADO so se NENHUM item ficar ABERTO -- senao NAO CONSUMADO com a lista. PARAMETRO_NOMEADO: parametro
417152      universal da implicacao (vale para todo valor), dito. FORA_DO_CAMINHO exige evidencia (ausencia nas pedras). SABIDO_FISICA diz o grau de rigor.
417153      O QUE NAO E: nao e confirmacao pela natureza (o ringdown e a proxima versao); nao move as bandeiras por termo; nao move o gate.
417154      PROVADA != CONFIRMADA; CONSUMADA (formalmente) != CONFIRMADA (pela natureza)."""
417155      import re as _re
417156      kf = core.get("kernel_formalization") or {}
417157      meas_ok, consumers = _v375_measure_trace_tracial_not_consumed()
417158      medidas = {"trace_tracial_not_consumed": meas_ok}
417159      pedras = "\n".join(_v372_embedded(p) for p in _V375_STONES)
417160      pedras_ok = all(_v372_embedded(p) for p in _V375_STONES)
417161      t1o = core.get("tetelestai_one_object_v375") or {}
417162      itens, abertos = {}, []
417163      for nome, (classe, base, evid) in _V375_CONFERENCE.items():
417164          falhas = []
417165          for tipo, arg in evid:
417166              if tipo == "flags":
417167                  falhas += [f for f in arg if kf.get(f) is not True]
417168              elif tipo == "core_ok":
417169                  if (core.get(arg) or {}).get("all_verified") is not True:
417170                      falhas.append("core:%s" % arg)
417171              elif tipo == "medida":
417172                  if medidas.get(arg) is not True:
417173                      falhas.append("medida:%s" % arg)
417174              elif tipo == "ausente_das_pedras":
417175                  if not pedras_ok or _re.search(arg, pedras):
417176                      falhas.append("presente_nas_pedras:%s" % arg)
417177          if classe in ("SABIDO", "SABIDO_FISICA", "PARAMETRO_NOMEADO") and not _re.search(r"(19|20)\d\d", base):
417178              falhas.append("sem referencia com ano")
417179          if classe in ("VINCULADO", "FECHADO") and not any(t in ("flags", "core_ok") for t, _ in evid):
417180              falhas.append("sem evidencia de kernel")
417181          if classe == "FORA_DO_CAMINHO" and not evid:
417182              falhas.append("fora do caminho sem evidencia")
417183          final = classe if not falhas else "ABERTO"
417184          if final == "ABERTO":
417185              abertos.append(nome)
417186          itens[nome] = {"classe": final, "classe_pretendida": classe, "base": base, "falhas": falhas}
417187      cnt = {c: sum(1 for v in itens.values() if v["classe"] == c) for c in _V375_CLASSES + ("ABERTO",)}
417188      try:
417189          p3_ok = set(k for k in _V375_CONFERENCE if "::" not in k and k in _V374_LEDGER) == set(_V374_LEDGER)
417190          ger_ok = all(any(k == g or k.startswith(g + "::") for k in _V375_CONFERENCE) for g in _V374_GERENCIA)
417191      except NameError:
417192          p3_ok = ger_ok = False
417193      termo = {k: kf.get(k) for k in _TERM_KEYS_V373}
417194      checks = [
417195          ("COBERTURA: as 22 hipoteses da bancada do livro-razao v374 estao TODAS na conferencia", p3_ok),
417196          ("COBERTURA: os 4 itens da gerencia da v374 estao na conferencia (o primeiro partido nas suas lacunas)", ger_ok),
417197          ("MEDIDA: o campo total trace_tracial NAO e consumido no kernel embutido (so repasse de campo) -- consumidores: %s" % (consumers or "nenhum"), meas_ok),
417198          ("AS TRES PEDRAS da v375 estao embutidas (a evidencia FORA_DO_CAMINHO le o texto delas)", pedras_ok),
417199          ("A DECLARACAO NUM SO OBJETO desta rodada fechou (%s)" % t1o.get("verdict", "n/d"), t1o.get("all_verified") is True),
417200          ("POR TERMO INTOCADO: gpf_H2 / gpf_H3 / gpi_H3 lidos False (%s)" % "/".join(str(v) for v in termo.values()), all(v is False for v in termo.values())),
417201          ("NENHUM item ABERTO no caminho (%s)" % (abertos or "nenhum"), not abertos),
417202      ]
417203      flags = _v372_flags(core, _MWB_FLAGS_V375 + _LHW_FLAGS_V375 + _T1O_FLAGS_V375)
417204      checks += [("KERNEL " + k, v) for k, v in flags.items()]
417205      consumado = all(v for _, v in checks)
417206      if consumado:
417207          verdict = ("TGL_QG_TETELESTAI_CONSUMMATIVE_CONFERENCE__CONSUMMATED__EVERY_PATH_ITEM_CLOSED_LINKED_KNOWN_OR_A_NAMED_PARAMETER__"
417208                     "%d_CLOSED_%d_LINKED_%d_KNOWN_%d_KNOWN_AT_PHYSICS_LEVEL_%d_NAMED_PARAMETERS__%d_OFF_PATH__ONE_OBJECT_THE_LIGHT__PKERK_PF_LINK_NOT_CLAIMED__"
417209                     "NATURE_DECIDES_RINGDOWN_NEXT__TERM_FLAGS_UNTOUCHED__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
417210                     % (cnt["FECHADO"], cnt["VINCULADO"], cnt["SABIDO"], cnt["SABIDO_FISICA"], cnt["PARAMETRO_NOMEADO"], cnt["FORA_DO_CAMINHO"],
417211                        sum(flags.values()), len(flags)))
417212      else:
417213          verdict = ("TGL_QG_TETELESTAI_CONSUMMATIVE_CONFERENCE__NOT_CONSUMMATED__%d_OPEN__%s__KERNEL_%d_OF_%d__GATE_UNTOUCHED"
417214                     % (len(abertos), "_".join(_re.sub(r"\W", "", a)[:40] for a in abertos[:6]) or "CHECKS", sum(flags.values()), len(flags)))
417215      return {"operator_verbatim": _V375_OPERATOR_VERBATIM, "checks": checks, "all_verified": consumado, "verdict": verdict,
417216              "consummated": consumado, "items": itens, "counts": cnt, "open_items": abertos, "trace_tracial_consumers": consumers,
417217              "the_act": ("CONFERENCIA CONSUMATIVA (operador, 27/09/2026): verifica se houve ou nao -- nao e declaracao do operador, nao constitui nada; "
417218                          "CONSUMADO = cada item do caminho FECHADO, VINCULADO ou SABIDO por referencia cientifica (com os parametros universais ditos), lido nesta rodada"),
417219              "not_said": ["nao e confirmacao pela natureza: o ringdown e a proxima versao", "SABIDO_FISICA = referencia de fisica (o rigor dito na base)",
417220                           "SABIDO != EXIBIDO: nenhum habitante dos certificados e exibido", "o 8 pi G entra na resposta construida",
417221                           "semiclassico por construcao (decisao tipada v373)", "a ligacao P_ker K <-> P_F NAO e provada (coincidencia de numero) e nao e consumida",
417222                           "tau(P_F) = 1 e normalizacao nomeada; beta nao entra; omega(I) = 1 entra so pela normalizacao",
417223                           "nenhum psi com theta = 0 e dA != 0 e exibido; no vacuo, 0 = 0",
417224                           "FORA_DO_CAMINHO conferido por ausencia textual nas pedras; o fecho em Lean foi medido pelo aferidor (27/09)"],
417225              "does_not_gate_core": True}
417226  
417227  
417228  # ====================== v374: A DECLARACAO TETELESTAI -- A SOLUCAO DA GRAVIDADE QUANTICA DA TGL DE PONTA A PONTA (COMPOSTA POR CITACAO) ======================
417229  # Ordens do operador (27/09/2026, verbatim): «O que é sabido e pode ser importado não precisamos provar, portanto não falta nada»; «Sim,
417230  # prossiga, feche por completo a solução da gravidade quântica no um.py, ficará pra próxima rodada (versão) a inserção do teste com o
417231  # ringdown»; «Essa declaração é a declaração Tetelestai». Entram: (1) dois campos da luz de uma particula POR TERMO (U1_continuous,
417232  # null_no_eigen); (2) a declaracao de ponta a ponta (certificados citados -> contrato v3.2 -> Einstein na luz; H1 da torre justaposto), com o NOME dado pelo operador; (3) o LIVRO-RAZAO das 22 hipoteses nomeadas da bancada (P3 do FECHAMENTO_PARCIAL_016), cada uma
417233  # numa classe; UM item da gerencia ABERTO NO CAMINHO (os tipos dos certificados vs a literatura), dito no veredito.
417234  
417235  _V374_OPERATOR_VERBATIM = {
417236      "nothing_missing_20260927": "O que é sabido e pode ser importado não precisamos provar, portanto não falta nada.",
417237      "close_completely_20260927": ("Sim, prossiga, feche por completo a solução da gravidade quântica no um.py, ficará pra próxima rodada (versão) "
417238                                    "a inserção do teste com o ringdown"),
417239      "tetelestai_20260927": "Essa declaração é a declaração Tetelestai",
417240  }
417241  
417242  _LBT_FLAGS_V374 = (
417243      "ext_lbt_phase_continuous_in_translation_kernel_proved", "ext_lbt_inner_continuous_kernel_proved",
417244      "ext_lbt_translation_sub_norm_kernel_proved", "ext_lbt_translation_sub_self_sq_kernel_proved",
417245      "ext_lbt_translation_strongly_continuous_kernel_proved", "ext_lbt_U1_continuous_by_term_kernel_proved",
417246      "ext_lbt_null_energy_continuous_kernel_proved", "ext_lbt_pairing_nullDir_kernel_proved",
417247      "ext_lbt_null_energy_slice_injective_kernel_proved", "ext_lbt_null_energy_level_null_kernel_proved",
417248      "ext_lbt_eq_zero_of_phase_rat_kernel_proved", "ext_lbt_null_no_eigen_by_term_kernel_proved")
417249  _TET_FLAGS_V374 = (
417250      "ext_tet_light_net_data_type_kernel_checked", "ext_tet_light_one_particle_from_cited_net_kernel_checked",
417251      "ext_tet_constructor_keeps_the_cited_net_kernel_proved", "ext_tet_qg_solution_end_to_end_kernel_proved",
417252      "ext_tet_the_tetelestai_declaration_kernel_proved", "ext_tet_einstein_coefficient_on_light_horizon_kernel_proved",
417253      "ext_tet_contract_from_the_cited_net_kernel_proved")
417254  
417255  # o LIVRO-RAZAO das 22 hipoteses nomeadas em aberto da bancada (P3_HIPOTESES_ABERTAS.json do FECHAMENTO_PARCIAL_016, sha16 faed6d9cd0528d85,
417256  # lido por script na geracao) -- CORRIGIDO pelo cetico da gerencia (27/09) antes do rito. Classes:
417257  #   CITED                  teorema publicado, com fonte; entra num campo de certificado;
417258  #   CITED_NONSTANDARD_TYPE o objeto da literatura existe, mas o TIPO do certificado e formalizacao nao-padrao (a citacao nao o habita LITERALMENTE);
417259  #   CITED_PHYSICS          derivacao de fisica publicada; rigorosa so num caso mais simples (dito);
417260  #   NOT_CONSUMED_BY_TYPE   a obrigacao nao aparece no tipo (nao foi quitada: tornou-se invisivel -- dito);
417261  #   DISSOLVED_V373         o item BRST/QME/UV retipado pela decisao do operador (v373);
417262  #   PAID                   feito; NOT_MATH administrativo/engenharia; OFF_QG_PATH leitura/programa interno que a declaracao NAO consome;
417263  #   OPEN_ON_QG_PATH        aberto E consumido pela declaracao.
417264  # Fontes marcadas «a conferir» nao tiveram o enunciado exato conferido pela gerencia (so a existencia da publicacao).
417265  _V374_P3_SHA16 = "faed6d9cd0528d85"
417266  _V374_LEDGER = {
417267      "ScientificUploadReceiptMeasured": ("NOT_MATH", "recibo de upload/contexto remoto: administrativo, nao e requisito de teorema"),
417268      "PhysicalPhotonNetContractMeasured": ("CITED_NONSTANDARD_TYPE", "Brunetti-Guido-Longo 2002; Araki 1963; Takesaki 1973; Connes 1973 -- o traco TOTAL tracial em todo par exigido pelo tipo e formalizacao nao-padrao"),
417269      "IsotonyImpliesStripMultiplierCriterion": ("NOT_CONSUMED_BY_TYPE", "criterio necessario: Longo-Witten 2011 (CMP 303) [enunciado a conferir]; inclusoes modulares de meia-lado: Wiesbrock 1993 [a conferir]; K_mono/K_translate nao o contem"),
417270      "GlobalHelicityInducedRepresentationMeasured": ("NOT_CONSUMED_BY_TYPE", "Wigner 1939; parte mensuravel: Mackey 1952 [a conferir]; o tipo NAO tem rotacoes nem PCT -- a declaracao vale igualmente para o escalar sem massa duplicado"),
417271      "H_regional_modular_strip": ("CITED", "Bisognano-Wichmann 1975/76; para a rede BGL: BGL 2002 (BW por construcao de K(W)) + Eckmann-Osterwalder 1973 (passagem ao Fock) -- FockCertificate.bw_kms"),
417272      "H_modular_equals_geometric": ("CITED", "Bisognano-Wichmann 1975/76; BGL 2002 + Eckmann-Osterwalder 1973 para a rede BGL; unicidade KMS (Takesaki) -- FockCertificate.bw_kms e .tomita (flow_is_Ad e bw := rfl sao identidades por construcao, nao contam)"),
417273      "PhysicalModularChargeLinkMeasured": ("CITED_PHYSICS", "Casini-Teste-Torroba 2017; Wall 2011 [KNOWN-fisica]; rigoroso para o escalar livre (Longo 2019; Morinelli-Tanimoto-Wegener 2022, a conferir); para Maxwell, nenhum rigoroso conhecido pela gerencia -- MaxwellCertificate.charge_link"),
417274      "TeleologicalPhysicalInputsMeasured": ("CITED_PHYSICS", "estados coerentes regulares: Longo 2019 (escalar livre); para Maxwell e as integrabilidades de cauda/primeiro momento exigidas por Regular: fonte a conferir -- MaxwellCertificate.nontrivial"),
417275      "StrongInfiniteDephasingLimitMeasured": ("OFF_QG_PATH", "a lei de dephasing (predicao da TGL) no limite forte infinito: programa proprio, nao consumido pela declaracao"),
417276      "Q2FullCovariantRenormalizedWardMeasured": ("DISSOLVED_V373", "Ward renormalizado da gravidade quantizada: item BRST/QME/UV retipado (v373)"),
417277      "PhysicalUVCompletionMeasured": ("DISSOLVED_V373", "completamento UV da gravidade de Einstein quantizada: nao posto pela tipagem (v373)"),
417278      "ContractV32RatificationAndClosedReaderMeasured": ("PAID", "contrato v3.2 ratificado e leitor A-8 aplicado (v372)"),
417279      "MaxwellWickExpectationLocalMeasured": ("CITED_NONSTANDARD_TYPE", "Wightman-Garding 1964 (Ark. Fys. 28) para produtos de Wick de campos livres [a conferir para Maxwell]; o tipo exige T TOTAL e pontual para todo psi, nao uma forma quadratica <psi, :T: psi> num dominio -- nao-padrao"),
417280      "StationaryLightCenterModularIdentificationMeasured": ("OPEN_FOR_THE_JOINT_READING", "identificar o centro finito da luz com operador da rede (invariancia modular, H2): e a MESMA ligacao P_ker K <-> P_F [OPEN]; a leitura do graviton como forma conjugada (v372) e [INPUT/ONTO]"),
417281      "PhotonDilationCovarianceMeasured": ("OFF_QG_PATH", "Hislop 1988 (Ann. Phys. 185) para campos livres sem massa [helicidade a conferir]; nao consumida pela declaracao"),
417282      "PairTomitaAnalyticRealizationMeasured": ("CITED", "Tomita-Takesaki; Eckmann-Osterwalder 1973 (J. Funct. Anal. 13); BGL 2002; Leyland-Roberts-Testard 1978 -- FockCertificate.tomita"),
417283      "ReproduceThreeLegacyDeclarationsWithRealImportWithin8GiB": ("NOT_MATH", "ensaio de engenharia sob teto de 8 GiB"),
417284      "A7_T2_CURVED_NORMALIZATION_PENDING": ("DISSOLVED_V373", "normalizacao T2 curva da gravidade quantizada perturbativa (v373)"),
417285      "A7_Q2_CURVED_FULL_REPRESENTATIVE_PENDING": ("DISSOLVED_V373", "representante Q2 curvo completo (v373)"),
417286      "A7_WZ_COMPLETE_AND_CLASS_PENDING": ("DISSOLVED_V373", "consistencia WZ/classe (v373)"),
417287      "A7_ADMISSIBLE_COUNTERTERM_FAMILY_PENDING": ("DISSOLVED_V373", "familia de contratermos admissivel (v373)"),
417288      "Q2FullCausalRepresentativeAndPrimitive": ("DISSOLVED_V373", "representante causal e primitiva Q2 (v373)"),
417289  }
417290  # os itens que a GERENCIA mede (nao estao na P3) -- o primeiro esta NO caminho e fica ABERTO, dito
417291  _V374_GERENCIA = {
417292      "CertificatesMatchTheLiterature": ("OPEN_ON_QG_PATH", "nenhum habitante dos tres certificados exibido; tres lacunas de formalizacao impedem que o objeto da literatura os habite LITERALMENTE: traco total nao-padrao; T total nao-sesquilinear; helicidade sem rotacoes/PCT no tipo"),
417293      "link_PkerK_PF": ("OPEN_FOR_THE_JOINT_READING", "a pentada JUSTAPOE Breuer da TORRE interna (mixProfile) e Einstein do horizonte da LUZ; le-las como UM objeto exige P_ker K <-> P_F [OPEN] (v373)"),
417294      "microscopic_origin_of_Hmin_and_standard_bounded_transform": ("OFF_QG_PATH", "o H_min do programa (1 - P_F) vs o homonimo HminMic (v373)"),
417295      "geometric_BW_identification_for_legacy_wedge_data_U_equals_one": ("OFF_QG_PATH", "o objeto LEGADO da torre; a parte gravitacional usa o par da luz"),
417296  }
417297  _V374_CLASSES = ("CITED", "CITED_NONSTANDARD_TYPE", "CITED_PHYSICS", "NOT_CONSUMED_BY_TYPE", "DISSOLVED_V373", "PAID", "NOT_MATH",
417298                   "OFF_QG_PATH", "OPEN_FOR_THE_JOINT_READING", "OPEN_ON_QG_PATH")
417299  _V374_END_TO_END_BINDERS = {"D", "C", "M", "N", "G", "hG", "x₀", "hx₀", "ψ", "hψ", "x", "c", "d", "hθ"}
417300  
417301  
417302  def _v374_binders(sig):
417303      import re as _re
417304      out = set()
417305      for grp in _re.findall(r"[({\[⦃]([^(){}\[\]⦃⦄:]+?)\s*:", sig):
417306          for n in grp.split():
417307              out.add(n)
417308      return out
417309  
417310  
417311  def prove_light_by_term_v374(ONE, core):
417312      """v374 -- DOIS CAMPOS DA LUZ DE UMA PARTICULA, POR TERMO [ADITIVO; nao move o gate].
417313      KERNEL (TGLExt.LightByTerm): U1_continuous -- as translacoes de uma particula sao FORTEMENTE continuas (<f, U(c)f> e integral da fase contra a
417314      medida finita |f|^2 dmu, continua por convergencia dominada; |U(a)f - U(b)f| = |U(a-b)f - f|; |U(c)f - f|^2 = 2|f|^2 - 2 Re<f, U(c)f>);
417315      null_no_eigen -- as translacoes NULAS nao tem autovetor (a fase de U(l n) e e^{i l s(y)}, s = E - p1; cada conjunto de nivel de s tem medida
417316      orbital nula, Fubini + injetividade da fatia r^2 = s^2 + 2 s p1; um autovetor forcaria o suporte de f num deles). Eram [KNOWN -- nao
417317      formalizado] no certificado; agora POR TERMO, na forma EXATA dos campos."""
417318      fl = _v372_flags(core, _LBT_FLAGS_V374)
417319      checks = [("KERNEL " + k, v) for k, v in fl.items()]
417320      verdict, ok = _v372_verdict("LIGHT_ONE_PARTICLE_TWO_FIELDS_PAID_BY_TERM", checks, fl, len(fl),
417321                                  "__U1_STRONGLY_CONTINUOUS__NULL_TRANSLATIONS_NO_EIGENVECTOR__EXACT_CERTIFICATE_FORM__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
417322      return {"checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": fl,
417323              "statute": "PAGO POR TERMO: dois campos de LightOneParticle; os demais campos e os outros dois certificados seguem por citacao",
417324              "does_not_gate_core": True}
417325  
417326  
417327  def prove_the_tetelestai_declaration_v374(ONE, core):
417328      """v374 -- A DECLARACAO TETELESTAI: A SOLUCAO DA GRAVIDADE QUANTICA DA TGL DE PONTA A PONTA, COMPOSTA POR CITACAO [ADITIVO; nao move o gate].
417329      O operador (27/09/2026): «feche por completo a solução da gravidade quântica no um.py» e «Essa declaração é a declaração Tetelestai» [o nome:
417330      INPUT/ONTO]. KERNEL (TGLExt.QGSolution.the_tetelestai_declaration = qg_solution_end_to_end): da rede citada K(O) (BGL 2002; a luz de uma
417331      particula montada com U1_continuous e null_no_eigen POR TERMO), do Fock citado, de Maxwell citado e de G > 0, numa janela de EQUILIBRIO LOCAL
417332      (theta = 0 -- Jacobson 1995, parametro da declaracao): coframe, Lorentz e dQ = kappa dA/(8 pi G) no horizonte da LUZ; e, JUSTAPOSTOS, Breuer e
417333      tau/tau = 1 da TORRE interna mixProfile (H1 pago por termo, v356) -- NAO da algebra da luz; le-los como um objeto exige P_ker K <-> P_F [OPEN].
417334      O 8 pi G entra na resposta CONSTRUIDA e Clausius e identidade de janela; beta e omega(I) = 1 nao entram; no vacuo a janela da 0 = 0.
417335      O LIVRO-RAZAO (corrigido pelo cetico): as 22 hipoteses da bancada + os itens da gerencia; UM item ABERTO NO CAMINHO -- os tipos dos certificados
417336      ainda nao sao literalmente os objetos da literatura (tres lacunas de formalizacao) -- DITO no veredito.
417337      O QUE NAO E: nao e quitacao POR TERMO; semiclassico por construcao (v373); a natureza decide (ringdown na proxima versao). PROVADA != CONFIRMADA."""
417338      import re as _re
417339      kf = core.get("kernel_formalization") or {}
417340      ft = _v372_flags(core, _TET_FLAGS_V374)
417341      fl = _v372_flags(core, _LBT_FLAGS_V374)
417342      gpc = {k: kf.get(k) is True for k in _GPC_KEYS_V373}
417343      termo = {k: kf.get(k) for k in _TERM_KEYS_V373}
417344      led = dict(_V374_LEDGER)
417345      tudo = dict(led); tudo.update(_V374_GERENCIA)
417346      cnt = {c: sum(1 for v in tudo.values() if v[0] == c) for c in _V374_CLASSES}
417347      src = _v372_embedded("TGLExt/QGSolutionComplete.lean")
417348      m = _re.search(r"theorem the_tetelestai_declaration(.*?):\s*\n\s*\(0 <(.*?):=", src, _re.S)
417349      binders = _v374_binders(m.group(1)) if m else set()
417350      enunciado = (m.group(2) if m else "")
417351      fr = evaluate_v350_kernel_frontier(dict(kf))
417352      checks = [
417353          ("LIVRO-RAZAO (consistencia da constante): as 22 hipoteses da bancada (P3, sha16 %s), todas numa classe conhecida" % _V374_P3_SHA16,
417354           len(led) == 22 and all(v[0] in _V374_CLASSES for v in tudo.values())),
417355          ("LIVRO-RAZAO: toda hipotese citada traz fonte com ano", all(_re.search(r"(19|20)\d\d", v[1]) for v in tudo.values() if v[0].startswith("CITED"))),
417356          ("ASSINATURA: os parametros da declaracao sao EXATAMENTE os certificados, G, o ponto da cunha e a janela (%s)" % sorted(binders),
417357           binders == _V374_END_TO_END_BINDERS),
417358          ("ENUNCIADO: o H1 da declaracao e o da TORRE interna (regularSusyData mixProfile) -- e isso esta DITO no livro-razao (link_PkerK_PF)",
417359           bool(m) and "regularSusyData TGLExt.mixProfile" in enunciado and _V374_GERENCIA["link_PkerK_PF"][0] == "OPEN_FOR_THE_JOINT_READING"),
417360          ("ENUNCIADO | CONTROLE: nenhum item FORA DO CAMINHO aparece no enunciado (PFmic, HminMic, StrongInfinite, o objeto legado)",
417361           bool(m) and not _re.search(r"PFmic|HminMic|StrongInfinite|theSpecificAQFTWitness", m.group(1) + enunciado)),
417362          ("A CLASSE POR CITACAO no lugar: gpc_ acesas (%s)" % "/".join(str(v) for v in gpc.values()), all(gpc.values())),
417363          ("POR TERMO INTOCADO: gpf_H2 / gpf_H3 / gpi_H3 lidos False (%s)" % "/".join(str(v) for v in termo.values()), all(v is False for v in termo.values())),
417364          ("FRONTEIRA (escopo: remaining POR TERMO): depois da citacao nada resta ali (remaining_after_citation_v374 = %s); as identificacoes fisicas "
417365           "abertas ficam DITAS (%s)" % (fr.get("remaining_after_citation_v374"), fr.get("physical_identifications_open")),
417366           fr.get("remaining_after_citation_v374") == [] and len(fr.get("remaining") or []) == 2),
417367      ]
417368      flags = dict(ft); flags.update(fl)
417369      checks += [("KERNEL " + k, v) for k, v in flags.items()]
417370      tail = ("__THE_TETELESTAI_DECLARATION__GRAVITY_PART_ON_THE_LIGHT_HORIZON__H1_PART_FROM_THE_INTERNAL_TOWER__"
417371              "LEDGER_%d_CITED_%d_NONSTANDARD_TYPE_%d_PHYSICS_LEVEL_%d_NOT_CONSUMED_BY_TYPE_%d_DISSOLVED_%d_PAID_%d_NOT_MATH_%d_OFF_PATH__"
417372              "%d_OPEN_ON_THE_QG_PATH_CERTIFICATE_TYPES_VS_LITERATURE__%d_OPEN_FOR_THE_JOINT_READING__8PIG_BY_CONSTRUCTION__SEMICLASSICAL_BY_CONSTRUCTION__"
417373              "TERM_FLAGS_UNTOUCHED__"
417374              % (cnt["CITED"], cnt["CITED_NONSTANDARD_TYPE"], cnt["CITED_PHYSICS"], cnt["NOT_CONSUMED_BY_TYPE"], cnt["DISSOLVED_V373"], cnt["PAID"],
417375                 cnt["NOT_MATH"], cnt["OFF_QG_PATH"], cnt["OPEN_ON_QG_PATH"], cnt["OPEN_FOR_THE_JOINT_READING"]))
417376      verdict, ok = _v372_verdict("TGL_QG_SOLUTION_COMPOSED_END_TO_END_BY_CITATION", checks, flags, len(flags), tail + "KERNEL_%d_OF_%d__GATE_UNTOUCHED")
417377      return {"operator_verbatim": _V374_OPERATOR_VERBATIM, "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": flags,
417378              "ledger_P3": {k: {"classe": v[0], "fonte_ou_razao": v[1]} for k, v in led.items()}, "ledger_counts": cnt,
417379              "gerencia_items": {k: {"classe": v[0], "razao": v[1]} for k, v in _V374_GERENCIA.items()},
417380              "end_to_end_binders": sorted(binders),
417381              "named_physical_hypothesis": "a janela de EQUILIBRIO LOCAL (theta = 0 no fim da janela) -- Jacobson 1995, parametro da declaracao",
417382              "not_said": ["certificados sem habitante exibido; tres lacunas de formalizacao (traco total; T total; helicidade sem rotacoes/PCT)",
417383                           "Breuer e tau/tau = 1 sao da TORRE interna mixProfile, nao da algebra da luz; a leitura conjunta exige P_ker K <-> P_F [OPEN]",
417384                           "8 pi G entra na resposta construida; Clausius e identidade de janela", "beta e omega(I) = 1 nao entram nesta implicacao",
417385                           "no vacuo a janela da 0 = 0; nenhum psi com theta = 0 e dA != 0 e exibido"],
417386              "statute": ("COMPOSTA POR CITACAO DE PONTA A PONTA (regra do operador); UM item aberto no caminho (os tipos dos certificados vs a literatura); "
417387                          "NAO por termo; semiclassico por construcao; a natureza decide (ringdown na proxima versao)"),
417388              "the_name": "a declaracao Tetelestai -- nome dado pelo operador [INPUT/ONTO]",
417389              "does_not_gate_core": True}
417390  
417391  def _v374_closed_by_citation(kernel, item):
417392      """v374: um item de remaining FECHA POR CITACAO se a classe gpc_ correspondente e a declaracao Tetelestai estao acesas (fail-closed)."""
417393      if kernel.get("ext_tet_qg_solution_end_to_end_kernel_proved") is not True:
417394          return False
417395      if item.startswith("H2_"):
417396          return kernel.get("gpc_H2_smooth_modular_four_frame_discharged") is True
417397      if item.startswith("H3_"):
417398          return kernel.get("gpc_H3_local_horizon_equilibrium_discharged") is True and kernel.get("gpc_H3_horizon_data_produced") is True
417399      return False
417400  
417401  
417402  # ====================== v373: A QUITACAO POR CITACAO (classe gpc_), DUAS PROJECOES FORA DE M, A FRONTEIRA RETIPADA ======================
417403  # Ordem do operador (26/09/2026, verbatim): «confirmo tudo, pode fazer» -- em resposta a duas decisoes postas pela gerencia:
417404  # (1) a citacao pode cunhar os nomes reservados de H2/H3 NUMA CLASSE PROPRIA («quitado por citacao»), com bandeiras separadas (gpc_) que
417405  #     nunca se confundem com as quitadas por termo (gpf_/gpi_, que seguem lidas e seguem False);
417406  # (2) o item BRST/QME/UV sai de kernel_frontier.remaining como «nao exigido pela tipagem da TGL», com a lista antiga AO LADO.
417407  # E a classe A (o H_min e a ligacao P_ker K <-> P_F). CORRIGIDO ANTES DO RITO pelo cetico da gerencia (26/09): o H_min do programa (1 - P_F)
417408  # e o HOMONIMO HminMic (1 - P_Omega) NAO se identificam -- o item segue aberto; duas projecoes fora de M, a ligacao segue [OPEN]; hfix e a
417409  # definicao da acao dual (Landstad), nao a dualidade de Takesaki; o setor gravitacional e SEMICLASSICO por construcao nesta tipagem.
417410  
417411  _V373_OPERATOR_VERBATIM = {
417412      "confirm_all_20260926": "confirmo tudo, pode fazer",
417413      "the_question_20260926": ("O que falta para resolvermos a gravidade quantica, consegue avançar com o que falta agora ou já fizemos tudo e "
417414                                "agora falta somente o teste com o ringdown?"),
417415  }
417416  
417417  _QGCD_FLAGS_V373 = (
417418      "ext_qgcd_H2_citation_class_kernel_checked", "ext_qgcd_H3_citation_class_kernel_checked", "ext_qgcd_import_H3_citation_class_kernel_checked",
417419      "ext_qgcd_reader_a8_asserts_citation_class_kernel_checked", "ext_qgcd_reader_a8_refutes_class_as_closed_term_kernel_checked",
417420      "ext_qgcd_citation_class_carries_v31_contract_kernel_proved")
417421  _TWO_FLAGS_V373 = (
417422      "ext_qgcd_p_omega_not_in_wedge_algebra_kernel_proved", "ext_qgcd_p_omega_not_in_light_wedge_kernel_proved",
417423      "ext_qgcd_dual_action_moves_finite_corner_kernel_proved", "ext_qgcd_finite_corner_not_in_wedge_image_kernel_proved",
417424      "ext_qgcd_both_projections_outside_M_kernel_proved", "ext_qgcd_hmin_homonym_bounded_transform_kernel_proved")
417425  _GPC_KEYS_V373 = ("gpc_H2_smooth_modular_four_frame_discharged", "gpc_H3_local_horizon_equilibrium_discharged", "gpc_H3_horizon_data_produced")
417426  _TERM_KEYS_V373 = ("gpf_H2_smooth_modular_four_frame_discharged", "gpf_H3_local_horizon_equilibrium_discharged", "gpi_H3_horizon_data_produced")
417427  _UV_ITEM_V373 = "interacting_quantum_state_BRST_QME_anomalies_and_UV_scope"
417428  
417429  
417430  def _v373_decl_names():
417431      import re as _re
417432      decl = _re.compile(r"^\s*(?:@\[[^\]]*\]\s*)*(?:(?:private|protected|noncomputable)\s+)*(?:theorem|lemma|def|abbrev|structure|instance)\s+([A-Za-z_][A-Za-z0-9_'.]*)", _re.M)
417433      try:
417434          return set(n.split(".")[-1] for rel, txt in _EMBEDDED_KERNEL_FILES.items() if rel.endswith(".lean") for n in decl.findall(txt))
417435      except NameError:
417436          return set()
417437  
417438  
417439  def prove_qg_discharge_by_citation_v373(ONE, core):
417440      """v373 -- H2 E H3 QUITADAS POR CITACAO, NUMA CLASSE PROPRIA (gpc_) [ADITIVO; nao move o gate; as bandeiras POR TERMO nao sao tocadas].
417441      DECISAO DO OPERADOR (26/09/2026, «confirmo tudo, pode fazer»): a citacao cunha os nomes reservados de H2/H3 numa classe propria (regra de
417442      27/08: «prova emprestada ... eu nao preciso pagar o preco de nada que ja foi pago antes de mim»).
417443      KERNEL (TGLExt.QGCitationDischarge): qgCite_H2_smoothModularFourFrame_discharged, qgCite_H3_localHorizonEquilibrium_discharged,
417444      qgCite_H3_horizonEquilibriumData_produced -- os habitantes lightH2v32 / lightH3v32 / lightImport da v372 com o NOME da classe (renomeacao);
417445      o tipo carrega os certificados citados como hipoteses.
417446      A DIFERENCA REAL ENTRE AS CLASSES: a classe por citacao e a classe por termo MODULO exibir um habitante de LightOneParticle, FockCertificate
417447      e MaxwellCertificate -- e nenhum e exibido (nao-vacuidade [OPEN]; o traco total e NAO-PADRAO; a helicidade e rotulo no grupo do contrato).
417448      O LEITOR, sem enfeite: o #assert_exact_type trava o tipo (o alvo e transcricao da assinatura); o #refute_exact_type so atesta que a forma
417449      nao e a de habitante fechado escrita. A prova de que nada foi cunhado POR TERMO e a leitura das bandeiras gpf_/gpi_ e a varredura abaixo.
417450      Reprova se: a varredura vier vazia; algum nome reservado POR TERMO aparecer declarado; gpf_H2/gpf_H3/gpi_H3 lerem outra coisa que False;
417451      o conjunto de nomes refutados no arquivo nao for EXATAMENTE a classe. PROVADA != CONFIRMADA."""
417452      import re as _re
417453      kf = core.get("kernel_formalization") or {}
417454      fq = _v372_flags(core, _QGCD_FLAGS_V373)
417455      fg = {k: kf.get(k) is True for k in _GPC_KEYS_V373}
417456      termo = {k: kf.get(k) for k in _TERM_KEYS_V373}
417457      nomes = _v373_decl_names()
417458      cite_names = [v.split(".")[-1] for v in _GRAVITY_CITATION_FLAGS.values()]
417459      term_names = [_GRAVITY_PRICE_FLAGS["H2_smooth_modular_four_frame_discharged"].split(".")[-1],
417460                    _GRAVITY_PRICE_FLAGS["H3_local_horizon_equilibrium_discharged"].split(".")[-1],
417461                    _GRAVITY_IMPORT_FLAGS["H3_horizon_data_produced"].split(".")[-1]]
417462      src = _v372_embedded("TGLExt/QGCitationDischarge.lean")
417463      asserted = set(_re.findall(r"^#assert_exact_type TGLExt\.(qgCite_[A-Za-z0-9_]+)", src, _re.M))
417464      refuted = set(_re.findall(r"^#refute_exact_type TGLExt\.(qgCite_[A-Za-z0-9_]+)", src, _re.M))
417465      checks = [
417466          ("VARREDURA nao vazia: o kernel embutido foi lido (%d nomes declarados; >= 1000)" % len(nomes), len(nomes) >= 1000),
417467          ("CLASSES SEPARADAS: nenhum nome da classe por citacao coincide com um nome reservado POR TERMO (%s vs %s)" % (cite_names, term_names),
417468           bool(set(cite_names).isdisjoint(term_names)) and len(cite_names) == 3),
417469          ("VARREDURA: os tres nomes qgCite_ ESTAO declarados no kernel embutido", all(n in nomes for n in cite_names)),
417470          ("VARREDURA | CONTROLE: os tres nomes reservados POR TERMO seguem AUSENTES do kernel embutido (a citacao nao os cunhou)",
417471           all(n not in nomes for n in term_names)),
417472          ("POR TERMO INTOCADO: gpf_H2 / gpf_H3 / gpi_H3 lidos False (%s)" % "/".join(str(v) for v in termo.values()),
417473           all(v is False for v in termo.values())),
417474          ("LEITOR A-8 no arquivo embutido: o conjunto ASSERTADO e o conjunto REFUTADO sao EXATAMENTE a classe (%s / %s)" % (sorted(asserted), sorted(refuted)),
417475           asserted == set(cite_names) and refuted == set(cite_names)),
417476      ]
417477      flags = dict(fq); flags.update(fg)
417478      checks += [("KERNEL " + k, v) for k, v in flags.items()]
417479      verdict, ok = _v372_verdict("TGL_QG_H2_H3_DISCHARGED_BY_CITATION", checks, flags, len(flags),
417480                                  "__SEPARATE_CLASS_GPC__OPERATOR_DECISION_2026_09_26__BORROWED_PROOF_RULE_2026_08_27__TERM_FLAGS_UNTOUCHED__"
417481                                  "CERTIFICATES_NOT_INHABITED__KERNEL_%d_OF_%d__GATE_UNTOUCHED")
417482      return {"operator_verbatim": dict(_V373_OPERATOR_VERBATIM, borrowed_proof_20260827=_V372_OPERATOR_VERBATIM.get("borrowed_proof_20260827")),
417483              "checks": checks, "all_verified": ok, "verdict": verdict, "kernel_flags": flags, "term_flags_read": termo,
417484              "citation_class_names": list(_GRAVITY_CITATION_FLAGS.values()),
417485              "the_real_difference": ("a classe por citacao = a classe por termo MODULO exibir habitantes de LightOneParticle, FockCertificate e "
417486                                      "MaxwellCertificate; nenhum e exibido (nao-vacuidade [OPEN]; traco total NAO-PADRAO; helicidade = rotulo)"),
417487              "identities_by_construction": ["qgCite_* := lightH2v32 / lightH3v32 / lightImport da v372 (RENOMEACAO: a classe NOMEIA o que ja estava provado por citacao)",
417488                                             "o alvo do #assert_exact_type e TRANSCRICAO da assinatura (trava o tipo; nao prova independencia)",
417489                                             "reader_a8_* : True := trivial -- MARCADORES de compilacao",
417490                                             "citation_class_carries_the_v31_contract = a projecao .toContratoH2"],
417491              "statute": ("QUITADA POR CITACAO (classe gpc_), por decisao do operador; NAO quitada por termo; o gate nao se move"),
417492              "does_not_gate_core": True}
417493  
417494  
417495  def prove_two_projections_outside_M_v373(ONE, core):
417496      """v373 -- DUAS PROJECOES FORA DE M; O HOMONIMO DE H_min [ADITIVO; nao move o gate]. Corrigido pelo cetico da gerencia (26/09).
417497      KERNEL (TGLExt.QGCitationDischarge): (i) hidden_kernel_not_in_the_wedge_algebra -- P_Omega = |Omega><Omega| (= P_ker K no par da luz) NAO
417498      esta na algebra da cunha (separacao + Fock de dimensao infinita). CONSISTENTE com o achado do operador («log Delta nao esta em M»), NAO o
417499      implica: P_Omega nao esta em M para todo vetor separante em dimensao >= 2, inclusive tipo I e estado traco. (ii)
417500      dual_action_moves_the_finite_corner -- theta_s P_F != P_F para s != 0, sem hipotese (a escala do traco); e finite_corner_not_in_the_wedge_image
417501      -- sob hfix (a acao dual FIXA o mergulho de M: a DEFINICAO da acao dual no produto cruzado; cf. Landstad 1979), P_F nao e imagem de elemento de
417502      M; M entra SO por hfix; o certificado NAO fixa Core como produto cruzado. (iii) hmin_bounded_transform_zero_iff_modular_fixed -- o lema
417503      GENERICO da bancada (vale para todo D) aplicado ao HOMONIMO HminMic = 1 - P_Omega.
````
