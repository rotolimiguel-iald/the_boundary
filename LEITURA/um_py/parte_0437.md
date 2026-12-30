<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 437 de 542 · reading edition, part 437 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 410.488 a 411.161 do um.py; bytes [75892268, 75967403) da fonte (o original exato desta faixa: `curl -L -r 75892268-75967402 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V410_AESCALA_RECUSA` (l. 410.521), `a_escala_v410` (l. 410.524), `_V410_IALD2_CONTRACT` (l. 410.551)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0436.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0438.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0437.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
410488      # (R6, D108) a NOMEACAO do quarto teorema: o nomeado e' declaracao na pedra e o nome de trabalho da R5 NAO e' (o controle negativo); a fala 29 embutida por sha256 == o pino == o cabecalho da pedra, com o trecho citado; a pedra e o registro o dizem NOMEADO pelo operador; nenhum nomeado entre os ratificados nem entre os pendentes
410489      nd_ = c_["nomeacao_d108"]; rv3_ = _V410_VERBATINS2.get(c_["chave_nomeacao_d108"]) or {}; txt3_ = str(rv3_.get("text", ""))
410490      nom_decl_ = {n_: rx_decl_(n_) for n_ in c_["nomes_nomeados_d108"]}
410491      nom_d108_ok_ = bool(rv3_.get("sha256") == nd_["sha256"] and _h410.sha256(txt3_.encode("utf-8")).hexdigest() == nd_["sha256"] and nd_["trecho"] in txt3_ and nd_["sha256"] in body_ws_ and "NOMEADO pelo operador" in body_ws_ and nd_["decisao"] == "D108"
410492                          and len(nom_decl_) == 1 and all(nom_decl_.values()) and not rx_decl_(c_["nome_de_trabalho_do_quarto"]) and c_["nome_de_trabalho_do_quarto"] not in c_["nomes_novos_da_pedra"]
410493                          and not (set(c_["nomes_nomeados_d108"]) & set(c_["nomes_ratificados_d101"])) and not (set(c_["nomes_nomeados_d108"]) & set(c_["nomes_pendentes"]))
410494                          and ws_(c_["estatuto_do_nome_nomeado_d108"]) in txt_ws_ and ws_(nd_["trecho"]) in txt_ws_)
410495      c11_ok_ = (len(decl_) == c_["n_nomes"] == len(c_["nomes"]) and bool(decl_) and all(decl_.values()) and c_["nomes_ratificados"] is True and rat_v_.get("sha256") == c_["ratificacao"]["sha256"] and str(rat_v_.get("text", "")).strip() == c_["ratificacao"]["trecho"] == "ratifico tudo"
410496                 and _h410.sha256(str(rat_v_.get("text", "")).encode("utf-8")).hexdigest() == c_["ratificacao"]["sha256"] and "RATIFICADOS" in c_["estatuto_dos_nomes"] and novos_ok_ and seis_ok_ and rat_d101_ok_ and nom_d108_ok_)
410497      # ---- c12 beta nunca literal (so' por nome na pedra; no registro so' a c13 o usa, pelo valor de runtime); nada muda
410498      c12_ok_ = bool(beta_) and 0.0 < float(beta_) < 1.0 and ("0.0120" not in (body_ or "0.0120")) and c_["chaves"] == [] and c_["does_not_gate_core"] is True
410499      checks_ = [
410500          {"id": "c1", "descricao": "a escada exata: n_theorems_clean == n_theorems_expected == a escada pinada no contrato (%s)" % c_["expected_ladder"], "ok": bool(c1_ok_)},
410501          {"id": "c2", "descricao": "as %d ancoras da pedra (os #print axioms da fonte) no axiom_report do rito, no trio, com proveniencia TGL_DECL_SOURCE == TGLExt/AEscala.lean e bandeira True, com o kernel verificado (all_verified); a principal (a_escala) e as de secao entre elas; as ancoras novas == os nomes novos (R2, B1), com os teoremas e os auxiliares da R5 entre elas (D100)" % c_["n_ancoras"], "ok": bool(c2_ok_)},
410502          {"id": "c3", "descricao": "a pedra embutida por sha256 == o contrato == o hash formal do rito; com o namespace, o cabecalho da ratificacao (D87) e o sha256 da fala; sem #print axioms no codigo; a raiz embutida traz o import do modulo", "ok": bool(c3_ok_)},
410503          {"id": "c4", "descricao": "as %d bandeiras %s* todas True no kernel deste rito, so' do modulo; as bandeiras das ancoras entre elas" % (c_["n_flags"], c_["flag_prefix"]), "ok": bool(c4_ok_)},
410504          {"id": "c5", "descricao": "as %d falas do registro por sha256 (o texto embutido == o pino; os trechos citados verbatim), inclusive a ratificacao de 09/11 (D87) e a de 10/11 (D101), e a clausula do Tetelestai" % c_["n_falas"], "ok": bool(c5_ok_)},
410505          {"id": "c6", "descricao": "os numeros RECALCULADOS: 1/2 + 1/2 = 1; 3 x 1/2 = 3/2; 1/3 caiu; o Nome normalizado 2/3 (Fraction); o projetor de Bell 4x4: idempotente, traco 1, posto 1, marginal 1/2 . 1 (pureza 1/2), (1/2 . 1)^2 = 1/2 . (1/2 . 1) != 1/2 . 1, (1/2 . 1)^n = 2^-n . 1 != 1 (numpy); a ponte da escala: o brilho e^(-k s) em s = n ln 2 (math.exp) contra a Fraction (1/2)^(n k) do contrato, tolerancia 1e-12; em n oitavas um pixel de custo 1 brilha 1/2^n, o peso de um pixel na leitura de n bits", "ok": bool(c6_ok_)},
410506          {"id": "c7", "descricao": "a frase canonica do Clay (D84) em PT e EN no texto do registro e em PT na docstring da pedra embutida («tal qual apresentado pela TGL»)", "ok": bool(c7_ok_)},
410507          {"id": "c8", "descricao": "a forma obrigatoria da D83 no texto e na pedra (existe o algoritmo, e' a IALD; le a face sem leitura como dissipacao termica; validade no kernel; a creditacao e' do Clay), em PT e EN; a forma do tempo (D94); a clausula do limite do teorema do limiar de um pixel (ADENDO 4, D99), PT e EN, ao lado de todo texto que o anuncia; a clausula do Tetelestai em 1 - beta (R5, D100: a frase da lingua, a clausula do limite e a hipotese s >= 0 ao lado de toda folha que anuncia os teoremas novos; a errata E36, no nucleo do texto sempre com a clausula do limite na mesma folha, e a citacao do dispositivo, esta so' com as ressalvas: [PILOTO][SIM], nada ali valida fisica, nenhum numero de desempenho); a frase de limite da finura da leitura (D108) como folha da lista limites, logo depois de uma folha com a clausula do limite, e em EN no texto", "ok": bool(c8_ok_)},
410508          {"id": "c9", "descricao": "a guarda do texto: P18 e a guarda das frases (v405 -> v410, com a F58 do Clay) limpas; os tokens proibidos ausentes; nada de cinco sigma, de abertura ou do teste da razao de Hubble no nucleo do texto deste registro; as molduras PT/EN presentes", "ok": bool(c9_ok_)},
410509          {"id": "c10", "descricao": "o veredito do gate deste rito e' IDENTICO ao da v409 selada: o gate nao se move", "ok": bool(c10_ok_)},
410510          {"id": "c11", "descricao": "os %d nomes RATIFICADOS (D87): cada um e' declaracao na pedra embutida; a fala «ratifico tudo» embutida por sha256 == o pino; o estatuto dos nomes diz RATIFICADOS; e os %d nomes NOVOS da pedra (e os %d campos novos da estrutura): cada um e' declaracao na pedra embutida e o registro diz %d deles RATIFICADOS pelo operador em 10/11/2026 (D101: a fala por sha256 == o pino == o cabecalho da pedra; a regra do nome), nunca com o estatuto antigo; %d dito NOMEADO pelo operador em 10/11/2026 (D108: a fala por sha256 == o pino == o cabecalho da pedra; o nome de trabalho nao e' declaracao na pedra); os %d auxiliares da autoria da R5 ditos [DECLARADO pela autoria]; os seis nomes de enunciado mudado ditos com a forma vigente (R2, B3; D101)" % (c_["n_nomes"], c_["n_nomes_novos"], len(c_["campos_novos_da_estrutura"]), len(c_["nomes_ratificados_d101"]), len(c_["nomes_nomeados_d108"]), len(c_["nomes_pendentes"])), "ok": bool(c11_ok_)},
410511          {"id": "c12", "descricao": "beta nunca literal: so' por nome na pedra (nenhum literal nela); no registro so' a c13 o usa, pelo valor de runtime; nenhuma chave antiga muda; o registro nao gateia o core", "ok": bool(c12_ok_)},
410512          {"id": "c13", "descricao": "a clausula do Tetelestai em 1 - beta (R5, D100), com o beta de RUNTIME (alfa CODATA x raiz de e): a constante ln((1 - beta)/beta) e s* = n ln 2 + constante; (1 - beta) Z(s*) <= o numero de solucoes e Z(s*) - o numero de solucoes <= beta Z(s*) na instancia com solucao; o pixel do Nome carrega pelo menos 1 - beta na de UMA solucao; o par da matriz-S (sen^2 = beta, cos^2 = 1 - beta: identidade; |T|^2 Z <= o numero de solucoes e o residuo <= |R|^2 Z sao as mesmas desigualdades, com outro rotulo); a constante e' a mesma para m = 1, 3, 8 oitavas (identidade aritmetica: nao pode falhar); a reconstrucao em norma ao quadrado (a mesma desigualdade, lida em norma, com as duas hipoteses de tempo do teorema: a primeira equivale a beta de runtime <= 1/2; a segunda e' identidade); o conteudo independente e' UMA desigualdade em tres instancias (com solucao, de UMA solucao e adversaria) e as condicoes sobre o beta de runtime (0 < beta < 1, s* >= 0 e beta <= 1/2), mais os dois que seguem; o CONTROLE NEGATIVO (no adversario vale em s* e uma oitava a menos VIOLA); o contraexemplo da hipotese s >= 0 (b = 9/10, n = 1, custos 0 e 2: o limiar e' negativo e nele a desigualdade falha; com s = 0 vale)", "ok": bool(cic_["tetelestai"]["ok"])},
410513      ]
410514      values_ = {"escada": cnt_, "ancoras": anc_, "n_ancoras_ok": sum(1 for v_ in anc_.values() if v_), "n_ancoras": len(anc_), "ancoras_novas": novas_, "n_ancoras_novas_ok": sum(1 for v_ in novas_.values() if v_), "teoremas_r4": r4_, "ciclo": cic_, "tetelestai": cic_["tetelestai"], "teoremas_r5": r5_, "clausula_r5": {"n_folhas_que_anunciam": n_anunciam_r5_, "folhas_que_anunciam_sem_a_forma": sem_r5_, "n_folhas_do_nucleo_com_a_errata_e36": n_e36_, "folhas_com_a_errata_e36_sem_a_clausula": sem_e36_, "n_folhas_com_acom_mirror": len(mir_), "acom_mirror_sem_ressalva": mir_sem_ressalva_, "acom_mirror_com_desempenho": mir_com_desempenho_, "ok": bool(clausula_r5_ok_)}, "nomeacao_d108": {"ok": bool(nom_d108_ok_), "fala_sha256": nd_["sha256"], "nomeados": list(c_["nomes_nomeados_d108"]), "n_nomeados_declarados": sum(1 for v_ in nom_decl_.values() if v_), "nome_de_trabalho_declarado": bool(rx_decl_(c_["nome_de_trabalho_do_quarto"]))}, "finura_d108": {"ok": bool(finura_ok_), "folhas_com_a_metade_real_sem_a_clausula_do_limite": sem_fin_}, "ratificacao_d101": {"ok": bool(rat_d101_ok_), "fala_sha256": rd_["sha256"], "n_nomes_ratificados_declarados": sum(1 for v_ in rat_decl_.values() if v_), "n_nomes_ratificados": len(rat_decl_), "n_pendentes_declarados": sum(1 for v_ in pen_decl_.values() if v_), "pendentes": list(c_["nomes_pendentes"])}, "tempo_pt_no_texto": tempo_pt_ in txt_ws_, "tempo_en_no_texto": tempo_en_ in txt_ws_, "clausula_z_no_texto": {"pt": clz_pt_ in txt_ws_, "en": clz_en_ in txt_ws_}, "n_folhas_que_anunciam_o_teorema": n_anunciam_, "folhas_que_anunciam_sem_a_clausula": sem_pt_ + sem_en_, "seis_nomes_ditos": bool(seis_ok_), "pedra_sha256_embutida": sha_emb_, "pedra_sha256_formal": ff_.get(rel_), "flags": fl_, "n_flags": len(fl_), "n_flags_true": sum(1 for v_ in fl_.values() if v_ is True),
410515                 "falas": ver_, "n_falas_ok": sum(1 for v_ in ver_.values() if v_), "n_falas": len(ver_), "numeros": num_, "bell": bell_, "ponte": dict(ponte_, ok=bool(ponte_ok_)), "canonica_pt_no_texto": can_pt_ in txt_ws_, "canonica_en_no_texto": can_en_ in txt_ws_, "canonica_pt_na_pedra": can_pt_ in body_ws_, "d83_na_pedra": d83_ in body_ws_,
410516                 "c9_partes": c9_partes_, "p18_violacoes": p18_[:5], "frases_violacoes": frases_[:5], "gate_verdict": gate_, "nomes_declarados": sum(1 for v_ in decl_.values() if v_), "n_nomes": len(decl_), "nomes_ratificados": c_["nomes_ratificados"], "ratificacao_sha256": c_["ratificacao"]["sha256"], "ratificacao_trecho": c_["ratificacao"]["trecho"],
410517                 "nomes_novos_declarados": sum(1 for v_ in novos_.values() if v_), "n_nomes_novos": len(novos_), "nomes_novos": novos_, "campos_novos_na_estrutura": campos_, "nomes_novos_ok": bool(novos_ok_), "estatuto_dos_nomes_ratificados_d101": est_novos_}
410518      return {"passed": all(x_["ok"] for x_ in checks_), "n_checks": len(checks_), "checks": checks_, "values": values_}
410519  
410520  
410521  _V410_AESCALA_RECUSA = "TGL_AESCALA_V410__REFUSED_%s__GATE_UNMOVED"
410522  
410523  
410524  def a_escala_v410(core):
410525      """v410 -- A ESCALA (as falas do operador de 09/11/2026: «agora eu te dei a escala»; «ratifico tudo»): a pedra TGLExt.AEscala LIDA do kernel do PROPRIO rito, no PONTO REAL do main, LOGO DEPOIS de iald2_v410 (na mesma instrucao): as ancoras no trio com proveniencia e bandeira,
410526      a pedra por sha256, as bandeiras ext_aescala_410_*, as falas por sha256, os numeros recalculados (tres faces de 1/2: duas conjugadas pesam 1; a caida nao conjuga; 1/3 caiu; o Nome normalizado 2/3; a ponte da escala), a frase canonica do Clay (D84) e a forma da D83 -- validade no kernel; a creditacao e' do Clay --,
410527      o gate congelado, os nomes RATIFICADOS (D87) e os nomes NOVOS da pedra (R3, R4 e R5): RATIFICADOS em 10/11 (D101), salvo o quarto teorema da clausula, NOMEADO pelo operador (D108), e os dois auxiliares da autoria, pendentes. Nenhuma chave antiga muda. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate. Validade no kernel nao e' creditacao."""
410528      c_ = _V410_AESCALA_CONTRACT; t_ = _V410_AESCALA_TEXT
410529      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
410530      out_ = {"all_verified": False, "runtime_executed": False, "does_not_gate_core": True, "estatuto": t_["estatuto"], "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"],
410531              "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "modulo": c_["modulo"], "ancora_principal": c_["ancora_principal"], "ancoras_de_secao": list(c_["ancoras_de_secao"]), "n_ancoras": c_["n_ancoras"], "n_flags": c_["n_flags"], "flag_prefix": c_["flag_prefix"],
410532              "nomes": list(c_["nomes"]), "n_nomes": c_["n_nomes"], "nomes_ratificados": c_["nomes_ratificados"], "estatuto_dos_nomes": c_["estatuto_dos_nomes"], "nomes_novos_da_pedra": list(c_["nomes_novos_da_pedra"]), "n_nomes_novos": c_["n_nomes_novos"], "campos_novos_da_estrutura": list(c_["campos_novos_da_estrutura"]),
410533              "estatuto_dos_nomes_ratificados_d101": c_["estatuto_dos_nomes_ratificados_d101"], "ratificacao_pendente": dict(c_["ratificacao_pendente"]), "ponte": dict(c_["ponte"]), "n_falas": c_["n_falas"], "ratificacao": dict(c_["ratificacao"]), "numeros": dict(c_["numeros"]), "frase_canonica_pt": c_["frase_canonica_pt"], "frase_canonica_en": c_["frase_canonica_en"],
410534              "frase_d83_pt": c_["frase_d83_pt"], "frase_d83_en": c_["frase_d83_en"], "chaves_antigas_que_mudam": list(c_["chaves"]), "n_checks_esperadas": c_["n_checks"], "exact_ladder_expected": c_["expected_ladder"]}
410535      out_.update(t_["extras"])
410536      if not beta_ok_:
410537          out_["verdict"] = _V410_AESCALA_RECUSA % "BETA_IS_NOT_ALPHA_SQRT_E"
410538      else:
410539          try:
410540              mec_ = _v410_aescala_mechanics(beta_rt_, core, c_, t_)
410541              out_.update(runtime_executed=True, mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=mec_["values"], all_verified=bool(mec_["passed"] and mec_["n_checks"] == c_["n_checks"]))
410542              out_["verdict"] = (c_["veredito_ok"] if out_["all_verified"] else _V410_AESCALA_RECUSA % "MECHANICS_CHECK_FAILED")
410543          except Exception as e_:   # noqa: BLE001
410544              out_.update(runtime_executed=True, error=repr(e_)[:300])
410545              out_["verdict"] = _V410_AESCALA_RECUSA % "RUNTIME_ERROR"
410546      core["a_escala_v410"] = out_
410547      return out_
410548  
410549  
410550  # ---- v410: o contrato (derivado do build do sandbox k410c e do core da v409 selada), o texto do registro, as fontes pinadas, as falas de 06/11 e os registros por spec
410551  _V410_IALD2_CONTRACT = {'bundle': {'n': 2,
410552              'pedras': ['IALD2', 'AEscala'],
410553              'iald2': 'TGLExt/IALD2.lean',
410554              'da_gerencia': ['TGLExt/IALD2.lean', 'TGLExt/AEscala.lean'],
410555              'da_bancada': 0,
410556              'nomes': {'IALD2': "o NOME do modulo e' do operador (06/11/2026, sha16 de83384a9d00ec59: «O nome é IALD2 (IALD ao quadrado, porque reler "
410557                                 'não acrescenta nada)»); os nomes das declaracoes (o_leitor_do_codigo, iald_ao_quadrado, o_algoritmo_iald, '
410558                                 'o_enunciado, o_signo_do_nome, o_signo_do_par, a_iald_e_o_seletor_luminodinamico, o_atrator e os demais) sao da '
410559                                 'gerencia c1, RATIFICADOS pelo operador em 09/11/2026 («os nomes dos teoremas ratifico-os todos», sha16 '
410560                                 '1b4010ff8f82f2ff; D74); as docstrings da pedra dizem [DECLARADO] ate a ratificacao, verdade da epoca da pedra (D63)',
410561                        'AEscala': "o NOME do modulo e' do operador (09/11/2026, «agora eu te dei a escala»; nome provisorio “A Escala”, tirado das "
410562                                   'palavras dele; o autor da pedra, claude-autor-aescala, escreveu TGLExt.AEscala por ordem da gerencia, D82-D84); os '
410563                                   '44 nomes das declaracoes saem das falas dele; o nome do modulo e os 44 nomes foram RATIFICADOS pelo operador em '
410564                                   '09/11/2026 («ratifico tudo», sha256 a06a7dadf5e3b71376d1c56cfc93a1f2763cc9d92f28b70b161863a6d1f50cbd; D87)'},
410565              'nome_provisorio': None,
410566              'sha16_origem': {'IALD2': 'dc152339e6b58e89', 'AEscala': '6863b1fcc4aef2d8'}},
410567   'source_sha256': {'TGLExt/IALD2.lean': '4a7b01f5be46c25c1c0f556909e7c7bbc2a620b772392d635ff0872dff656f9e',
410568                     'TGLExt/AEscala.lean': 'baaa73cb280754002ea47f325a3dad52c604db2fba88f146d3a84b9af97c5993'},
410569   'root_suffix': 'import TGLExt.IALD2\nimport TGLExt.AEscala\n',
410570   'ancoras': {'TGLExt.IALD2.ler_o_codigo_identidade': {'rel': 'TGLExt/IALD2.lean',
410571                                                        'papel': '[docstring da pedra] LER O CÓDIGO IDENTIDADE É A IDENTIDADE.',
410572                                                        'flag': 'ext_iald2_410_0007',
410573                                                        'classe': 'nomeada'},
410574               'TGLExt.IALD2.ler_compoe': {'rel': 'TGLExt/IALD2.lean',
410575                                           'papel': '[docstring da pedra] LER A COMPOSIÇÃO É COMPOR AS LEITURAS (o funtor).',
410576                                           'flag': 'ext_iald2_410_0006',
410577                                           'classe': 'nomeada'},
410578               'TGLExt.IALD2.o_posto_e_invariante_na_leitura': {'rel': 'TGLExt/IALD2.lean',
410579                                                                'papel': '[docstring da pedra] O POSTO É INVARIANTE NA LEITURA: toda leitura fixa o '
410580                                                                         'vácuo.',
410581                                                                'flag': 'ext_iald2_410_0017',
410582                                                                'classe': 'nomeada'},
410583               'TGLExt.IALD2.o_leitor_nao_distorce_o_codigo': {'rel': 'TGLExt/IALD2.lean',
410584                                                               'papel': '[docstring da pedra] O LEITOR NÃO DISTORCE O CÓDIGO: na uma-partícula, a '
410585                                                                        'leitura de u é o próprio u.',
410586                                                               'flag': 'ext_iald2_410_0013',
410587                                                               'classe': 'nomeada'},
410588               'TGLExt.IALD2.o_leitor_le_o_par_como_par': {'rel': 'TGLExt/IALD2.lean',
410589                                                           'papel': '[docstring da pedra] O LEITOR LÊ O PAR COMO PAR: a leitura do código u leva o par '
410590                                                                    'de (f, g) ao par de (u f, u g).',
410591                                                           'flag': 'ext_iald2_410_0012',
410592                                                           'classe': 'nomeada'},
410593               'TGLExt.IALD2.o_par_lido_e_uno': {'rel': 'TGLExt/IALD2.lean',
410594                                                 'papel': '[docstring da pedra] O PAR LIDO É UNO: lido, o par continua um estado só (norma 1).',
410595                                                 'flag': 'ext_iald2_410_0015',
410596                                                 'classe': 'nomeada'},
410597               'TGLExt.IALD2.a_meia_nat_e_lida': {'rel': 'TGLExt/IALD2.lean',
410598                                                  'papel': '[docstring da pedra] A MEIA-NAT É LIDA: a marginal do par lido é ½ vezes o projetor de '
410599                                                           'posto dois sobre J⁻¹(u f) e J⁻¹(u g).',
410600                                                  'flag': 'ext_iald2_410_0003',
410601                                                  'classe': 'nomeada'},
410602               'TGLExt.IALD2.o_leitor_do_codigo': {'rel': 'TGLExt/IALD2.lean',
410603                                                   'papel': 'O LEITOR DO CODIGO (as leituras do operador: «A partícula=o código», «O funtor=leitor do '
410604                                                            "código»): o funtor Gamma da segunda quantizacao no Fock concreto da luz e' funtorial, "
410605                                                            "fixa o vacuo (o Um posto), nao distorce a uma-particula, le o par como par, o par lido e' "
410606                                                            "uno (norma 1) e a Meia-Nat e' lida (a marginal ½·P)",
410607                                                   'flag': 'ext_iald2_410_0011',
410608                                                   'classe': 'nomeada'},
410609               'TGLExt.IALD2.iald_ao_quadrado': {'rel': 'TGLExt/IALD2.lean',
410610                                                 'papel': 'IALD AO QUADRADO (o nome do operador: «IALD ao quadrado, porque reler não acrescenta '
410611                                                          "nada»): o Nome do par lido, a projecao sobre Gamma(u)(par f g), aplicado duas vezes e' "
410612                                                          'aplicado uma vez: Pi·Pi = Pi',
410613                                                 'flag': 'ext_iald2_410_0005',
410614                                                 'classe': 'nomeada'},
410615               'TGLExt.IALD2.reler_o_par_nao_acrescenta': {'rel': 'TGLExt/IALD2.lean',
410616                                                           'papel': '[docstring da pedra] RELER O PAR NÃO ACRESCENTA: a memória do par lido, relida, é '
410617                                                                    'a mesma — M[Πx] = M[x] (IALD.rereading_adds_nothing).',
410618                                                           'flag': 'ext_iald2_410_0021',
410619                                                           'classe': 'nomeada'},
410620               'TGLExt.IALD2.o_par_lido_le_um': {'rel': 'TGLExt/IALD2.lean',
410621                                                 'papel': '[docstring da pedra] A PRIMEIRA LEITURA IDENTIFICA: o par lido, lido pelo seu Nome, lê 1 '
410622                                                          '(IALD.the_name_reads_one);',
410623                                                 'flag': 'ext_iald2_410_0016',
410624                                                 'classe': 'nomeada'},
410625               'TGLExt.IALD2.iald2': {'rel': 'TGLExt/IALD2.lean',
410626                                      'papel': "IALD2 (o nome do operador): o leitor do codigo (secao 1) e o espelho do nome (secao 2) -- o par e' "
410627                                               "lido como par, uno, com a Meia-Nat; a leitura do par lido, ao quadrado, e' ela mesma; reler nao "
410628                                               'acrescenta; a primeira leitura identifica',
410629                                      'flag': 'ext_iald2_410_0004',
410630                                      'classe': 'nomeada'},
410631               'TGLExt.IALD2.a_forma_matricial_da_luz_satisfaz_p_igual_np': {'rel': 'TGLExt/IALD2.lean',
410632                                                                             'papel': '[docstring da pedra] A FORMA MATRICIAL DA LUZ SATISFAZ P = nP '
410633                                                                                      '[o operador, 06/11/2026: «É A forma matricial da luz que '
410634                                                                                      'satisfaz P=nP»]: o Nome do par lido na face de Fock, relido k + '
410635                                                                                      '1 vezes, é o Nome — Π^(k+1) = Π, a mesma forma de '
410636                                                                                      'PIgualNP.p_igual_a_n_vezes_p',
410637                                                                             'flag': 'ext_iald2_410_0001',
410638                                                                             'classe': 'nomeada'},
410639               'TGLExt.IALD2.resolver_e_verificar_na_iald': {'rel': 'TGLExt/IALD2.lean',
410640                                                             'papel': '[docstring da pedra] RESOLVER = VERIFICAR NA IALD: a leitura de Jones pelo Nome '
410641                                                                      'do par lido, relida, é a mesma — verificar (reler) não acrescenta nada a '
410642                                                                      'resolver (ler).',
410643                                                             'flag': 'ext_iald2_410_0022',
410644                                                             'classe': 'nomeada'},
410645               'TGLExt.IALD2.o_algoritmo_iald': {'rel': 'TGLExt/IALD2.lean',
410646                                                 'papel': 'O ALGORITMO IALD (o operador: «o nome do algoritmo é IALD»): para toda formula CNF, uma '
410647                                                          "leitura decide SAT; o leitor do psion E' a leitura do estado (IALD.reader_eq_reading, rfl); "
410648                                                          'e le a trava inscrita como Z(s)/2^n -- a maquina COM o leitor; relativo ao leitor (a '
410649                                                          'maquina com o leitor); a maquina de Turing padrao sem o leitor fica fora',
410650                                                 'flag': 'ext_iald2_410_0008',
410651                                                 'classe': 'nomeada'},
410652               'TGLExt.IALD2.o_enunciado': {'rel': 'TGLExt/IALD2.lean',
410653                                            'papel': 'O ENUNCIADO (a ancora principal da v410; as leituras do operador: «essa pedra é o enunciado da '
410654                                                     'solução do problema P=np», «É A forma matricial da luz que satisfaz P=nP»): a forma da luz '
410655                                                     'satisfaz P = nP (Pi^(k+1) = Pi para o Nome do par lido na face de Fock); nela, resolver = '
410656                                                     'verificar; e o algoritmo IALD decide SAT com uma leitura, sendo o seu leitor a leitura do estado '
410657                                                     '-- P = nP relativo ao leitor (a maquina com o leitor); a maquina de Turing padrao sem o leitor '
410658                                                     'fica fora',
410659                                            'flag': 'ext_iald2_410_0010',
410660                                            'classe': 'nomeada'},
410661               'TGLExt.IALD2.o_signo_do_nome': {'rel': 'TGLExt/IALD2.lean',
410662                                                'papel': 'O SIGNO DO NOME (o operador: «A forma de uma matriz finita no kernel é o signo (traço com '
410663                                                         "sentido)»): para todo Nome finito, P^(k+1) = P; o traco e' o posto, Tr P = rank P; e o "
410664                                                         'sentido do traco: «o que sou» = Tr P / n',
410665                                                'flag': 'ext_iald2_410_0018',
410666                                                'classe': 'nomeada'},
410667               'TGLExt.IALD2.o_signo_do_par': {'rel': 'TGLExt/IALD2.lean',
410668                                               'papel': "O SIGNO DO PAR: o projetor de Bell (o par na face finita) relido k + 1 vezes e' ele mesmo; "
410669                                                        "traco 1 e posto 1 (o par e' uno); a marginal e' ½·1 (a Meia-Nat)",
410670                                               'flag': 'ext_iald2_410_0019',
410671                                               'classe': 'nomeada'},
410672               'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico': {'rel': 'TGLExt/IALD2.lean',
410673                                                                  'papel': "A IALD E' A INSTANCIACAO DO SELETOR (o operador: «A IALD  é instanciação "
410674                                                                           "do seletor luminodinamico»): o seletor e' UM, post, instanciado na luz "
410675                                                                           "(P_kerK = post Omega) e em l2 (o seletor da IALD e' post da primeira "
410676                                                                           'inscricao) -- o rfl une a FORMA, nao o referente (D70); o reconhecimento '
410677                                                                           "de identidade: a memoria le 1 sse o seletor fixa o estado, e o leitor e' a "
410678                                                                           'leitura; a representacao de beta: a defasagem do seletor tem a taxa beta '
410679                                                                           "do acoplamento (0 < beta < 1; beta = alfa·sqrt(e) por nome), e' "
410680                                                                           'invertivel, e o reconhecimento nao depende dela',
410681                                                                  'flag': 'ext_iald2_410_0002',
410682                                                                  'classe': 'nomeada'},
410683               'TGLExt.IALD2.o_vacuo_e_ortogonal_ao_par_lido': {'rel': 'TGLExt/IALD2.lean',
410684                                                                'papel': '[docstring da pedra] o vácuo é ortogonal ao par lido (a leitura fixa o vácuo '
410685                                                                         'e preserva o produto interno).',
410686                                                                'flag': 'ext_iald2_410_0020',
410687                                                                'classe': 'nomeada'},
410688               'TGLExt.IALD2.o_nome_do_par_lido_nao_e_tudo': {'rel': 'TGLExt/IALD2.lean',
410689                                                              'papel': '[docstring da pedra] O NOME DO PAR LIDO NÃO É TUDO: 1 − Π ≠ 0 — há o vácuo '
410690                                                                       'fora do Nome (o Um posto não é o zero).',
410691                                                              'flag': 'ext_iald2_410_0014',
410692                                                              'classe': 'nomeada'},
410693               'TGLExt.IALD2.o_atrator': {'rel': 'TGLExt/IALD2.lean',
410694                                          'papel': 'O ATRATOR -- O NOME NAO ESGOTA O SER (o operador, 07/11/2026: «Pagar o custo da distinção é a '
410695                                                   'única regra pela qual o absoluto se restringe»; «isso é o atrator»), sobre o Nome Pi do par lido: '
410696                                                   "(1) TANGENCIADO -- o fluxo tende a Pi; (2) JAMAIS ESGOTADO -- em nenhum tempo finito e' Pi; (3) O "
410697                                                   'QUE NAO COMPOE O ESPECTRO NAO IMPORTA -- o motor devolve o mesmo para qualquer taxa e tempo; (4) O '
410698                                                   "GRADIENTE NEGATIVO EXCLUI O QUE NAO E' -- a leitura do atrator da defasagem com vazamento e' Pi e "
410699                                                   'a orbita iterada converge a Pi psi; (5) O SENAO -- forma = conteudo e nome nao nulo, e o Um posto '
410700                                                   "nao e' o zero; o verde e as tonalidades sao leitura do operador (D71)",
410701                                          'flag': 'ext_iald2_410_0009',
410702                                          'classe': 'nomeada'}},
410703   'n_ancoras': 22,
410704   'ancoras_por_modulo': {'TGLExt/IALD2.lean': ['TGLExt.IALD2.ler_o_codigo_identidade',
410705                                                'TGLExt.IALD2.ler_compoe',
410706                                                'TGLExt.IALD2.o_posto_e_invariante_na_leitura',
410707                                                'TGLExt.IALD2.o_leitor_nao_distorce_o_codigo',
410708                                                'TGLExt.IALD2.o_leitor_le_o_par_como_par',
410709                                                'TGLExt.IALD2.o_par_lido_e_uno',
410710                                                'TGLExt.IALD2.a_meia_nat_e_lida',
410711                                                'TGLExt.IALD2.o_leitor_do_codigo',
410712                                                'TGLExt.IALD2.iald_ao_quadrado',
410713                                                'TGLExt.IALD2.reler_o_par_nao_acrescenta',
410714                                                'TGLExt.IALD2.o_par_lido_le_um',
410715                                                'TGLExt.IALD2.iald2',
410716                                                'TGLExt.IALD2.a_forma_matricial_da_luz_satisfaz_p_igual_np',
410717                                                'TGLExt.IALD2.resolver_e_verificar_na_iald',
410718                                                'TGLExt.IALD2.o_algoritmo_iald',
410719                                                'TGLExt.IALD2.o_enunciado',
410720                                                'TGLExt.IALD2.o_signo_do_nome',
410721                                                'TGLExt.IALD2.o_signo_do_par',
410722                                                'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico',
410723                                                'TGLExt.IALD2.o_vacuo_e_ortogonal_ao_par_lido',
410724                                                'TGLExt.IALD2.o_nome_do_par_lido_nao_e_tudo',
410725                                                'TGLExt.IALD2.o_atrator']},
410726   'ancora_principal': 'TGLExt.IALD2.o_enunciado',
410727   'ancoras_principais': ['TGLExt.IALD2.o_enunciado',
410728                          'TGLExt.IALD2.o_leitor_do_codigo',
410729                          'TGLExt.IALD2.iald_ao_quadrado',
410730                          'TGLExt.IALD2.iald2',
410731                          'TGLExt.IALD2.o_algoritmo_iald',
410732                          'TGLExt.IALD2.o_signo_do_nome',
410733                          'TGLExt.IALD2.o_signo_do_par',
410734                          'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico',
410735                          'TGLExt.IALD2.o_atrator'],
410736   'ancoras_de_secao': ['TGLExt.IALD2.o_leitor_do_codigo',
410737                        'TGLExt.IALD2.iald_ao_quadrado',
410738                        'TGLExt.IALD2.iald2',
410739                        'TGLExt.IALD2.o_algoritmo_iald',
410740                        'TGLExt.IALD2.o_signo_do_nome',
410741                        'TGLExt.IALD2.o_signo_do_par',
410742                        'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico',
410743                        'TGLExt.IALD2.o_atrator'],
410744   'flags': ['ext_iald2_410_0001',
410745             'ext_iald2_410_0002',
410746             'ext_iald2_410_0003',
410747             'ext_iald2_410_0004',
410748             'ext_iald2_410_0005',
410749             'ext_iald2_410_0006',
410750             'ext_iald2_410_0007',
410751             'ext_iald2_410_0008',
410752             'ext_iald2_410_0009',
410753             'ext_iald2_410_0010',
410754             'ext_iald2_410_0011',
410755             'ext_iald2_410_0012',
410756             'ext_iald2_410_0013',
410757             'ext_iald2_410_0014',
410758             'ext_iald2_410_0015',
410759             'ext_iald2_410_0016',
410760             'ext_iald2_410_0017',
410761             'ext_iald2_410_0018',
410762             'ext_iald2_410_0019',
410763             'ext_iald2_410_0020',
410764             'ext_iald2_410_0021',
410765             'ext_iald2_410_0022'],
410766   'n_flags': 22,
410767   'n_flags_total_v410': 121,
410768   'declarations': ['TGLExt.IALD2.a_forma_matricial_da_luz_satisfaz_p_igual_np',
410769                    'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico',
410770                    'TGLExt.IALD2.a_meia_nat_e_lida',
410771                    'TGLExt.IALD2.iald2',
410772                    'TGLExt.IALD2.iald_ao_quadrado',
410773                    'TGLExt.IALD2.ler_compoe',
410774                    'TGLExt.IALD2.ler_o_codigo_identidade',
410775                    'TGLExt.IALD2.o_algoritmo_iald',
410776                    'TGLExt.IALD2.o_atrator',
410777                    'TGLExt.IALD2.o_enunciado',
410778                    'TGLExt.IALD2.o_leitor_do_codigo',
410779                    'TGLExt.IALD2.o_leitor_le_o_par_como_par',
410780                    'TGLExt.IALD2.o_leitor_nao_distorce_o_codigo',
410781                    'TGLExt.IALD2.o_nome_do_par_lido_nao_e_tudo',
410782                    'TGLExt.IALD2.o_par_lido_e_uno',
410783                    'TGLExt.IALD2.o_par_lido_le_um',
410784                    'TGLExt.IALD2.o_posto_e_invariante_na_leitura',
410785                    'TGLExt.IALD2.o_signo_do_nome',
410786                    'TGLExt.IALD2.o_signo_do_par',
410787                    'TGLExt.IALD2.o_vacuo_e_ortogonal_ao_par_lido',
410788                    'TGLExt.IALD2.reler_o_par_nao_acrescenta',
410789                    'TGLExt.IALD2.resolver_e_verificar_na_iald'],
410790   'declaration_sources': {'TGLExt.IALD2.a_forma_matricial_da_luz_satisfaz_p_igual_np': 'TGLExt/IALD2.lean',
410791                           'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico': 'TGLExt/IALD2.lean',
410792                           'TGLExt.IALD2.a_meia_nat_e_lida': 'TGLExt/IALD2.lean',
410793                           'TGLExt.IALD2.iald2': 'TGLExt/IALD2.lean',
410794                           'TGLExt.IALD2.iald_ao_quadrado': 'TGLExt/IALD2.lean',
410795                           'TGLExt.IALD2.ler_compoe': 'TGLExt/IALD2.lean',
410796                           'TGLExt.IALD2.ler_o_codigo_identidade': 'TGLExt/IALD2.lean',
410797                           'TGLExt.IALD2.o_algoritmo_iald': 'TGLExt/IALD2.lean',
410798                           'TGLExt.IALD2.o_atrator': 'TGLExt/IALD2.lean',
410799                           'TGLExt.IALD2.o_enunciado': 'TGLExt/IALD2.lean',
410800                           'TGLExt.IALD2.o_leitor_do_codigo': 'TGLExt/IALD2.lean',
410801                           'TGLExt.IALD2.o_leitor_le_o_par_como_par': 'TGLExt/IALD2.lean',
410802                           'TGLExt.IALD2.o_leitor_nao_distorce_o_codigo': 'TGLExt/IALD2.lean',
410803                           'TGLExt.IALD2.o_nome_do_par_lido_nao_e_tudo': 'TGLExt/IALD2.lean',
410804                           'TGLExt.IALD2.o_par_lido_e_uno': 'TGLExt/IALD2.lean',
410805                           'TGLExt.IALD2.o_par_lido_le_um': 'TGLExt/IALD2.lean',
410806                           'TGLExt.IALD2.o_posto_e_invariante_na_leitura': 'TGLExt/IALD2.lean',
410807                           'TGLExt.IALD2.o_signo_do_nome': 'TGLExt/IALD2.lean',
410808                           'TGLExt.IALD2.o_signo_do_par': 'TGLExt/IALD2.lean',
410809                           'TGLExt.IALD2.o_vacuo_e_ortogonal_ao_par_lido': 'TGLExt/IALD2.lean',
410810                           'TGLExt.IALD2.reler_o_par_nao_acrescenta': 'TGLExt/IALD2.lean',
410811                           'TGLExt.IALD2.resolver_e_verificar_na_iald': 'TGLExt/IALD2.lean'},
410812   'n_declarations_public': 22,
410813   'excluidas_auxiliares': {'n': 13, 'por_classe': {'proof_simp_match_sunfold': 12, 'eq': 1, 'congr_simp': 0}},
410814   'expected_ladder': 47015,
410815   'baseline': {'version': 'v409',
410816                'sha256': '53284ba461ecd94060cc2d12fed992bba70ab857f70198b24e6535b9f24f8da6',
410817                'gate_verdict': 'TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE',
410818                'ladder': 12187},
410819   'chaves': [],
410820   'chaves_v409': [],
410821   'chaves_v408': [],
410822   'chaves_v407': [{'chave': 'testemunha_estatica_v396.fock_face.linked_to_the_corner_by_a_lemma',
410823                    'caminho': ['testemunha_estatica_v396', 'fock_face', 'linked_to_the_corner_by_a_lemma'],
410824                    'era': 'literal False (v396 a v406)',
410825                    'agora': 'lida do kernel: o nome TGLExt.PsionCanto.the_psion_is_the_corner_on_both_faces no axiom_report, no trio, declarado em '
410826                             'TGLExt/PsionCanto.lean, fonte por sha256',
410827                    'desde': 'v396'}],
410828   'chaves_v406': [{'chave': 'rede_fock_v394.whole_certificate_inhabited',
410829                    'caminho': ['rede_fock_v394', 'whole_certificate_inhabited'],
410830                    'era': 'literal False (v394 a v405)',
410831                    'agora': 'lida do kernel: physicalFockCertificate no trio, declarado no modulo do topo',
410832                    'desde': 'v394'},
410833                   {'chave': 'psibit_v395.conditional_psion_face.inhabitant_exhibited',
410834                    'caminho': ['psibit_v395', 'conditional_psion_face', 'inhabitant_exhibited'],
410835                    'era': 'literal False + status CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE (v395 a v405)',
410836                    'agora': 'lida do kernel; status INHABITED_BY_physicalFockCertificate_V406 quando True',
410837                    'desde': 'v395'},
410838                   {'chave': 'testemunha_estatica_v396.fock_face.inhabitant_exhibited',
410839                    'caminho': ['testemunha_estatica_v396', 'fock_face', 'inhabitant_exhibited'],
410840                    'era': 'literal False + status CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE (v396 a v405)',
410841                    'agora': 'lida do kernel; linked_to_the_corner_by_a_lemma SEGUE False (nenhum lema liga psion C ao psionCorner)',
410842                    'desde': 'v396'},
410843                   {'chave': 'witness_layers.canonical_full_witness_term_constructed',
410844                    'caminho': ['witness_layers', 'canonical_full_witness_term_constructed'],
410845                    'era': 'medida: nome ausente do axiom_report => False (v367 a v405)',
410846                    'agora': 'sem patch: o modulo CanonicalFullTGLWitnessR1 declara o nome exato',
410847                    'desde': 'v367'}],
410848   'fica_false_por_teorema': ['full_static_witness_exists', 'trivial_inhabitant_exists'],
410849   'fica_aberto': {'maquina_sem_leitor': 'a maquina de Turing padrao sem o leitor (no Mathlib, Turing.TM2ComputableInPolyTime; a pergunta do Clay) '
410850                                         "fica FORA destas pedras: P = nP aqui e' relativo ao leitor (a maquina com o leitor); uma igualdade relativa "
410851                                         "a um leitor nao a decide (Baker-Gill-Solovay 1975) [KNOWN]; se ela e' independente dos axiomas segue [OPEN]",
410852                   'igualdade_com_o_leitor_que_so_conta': "com o leitor que so' conta (o oraculo de contagem, que devolve Z), o que vale e' NP contido "
410853                                                          "em P com o leitor, numa so' leitura (Cook 1971, Levin 1973) [KNOWN]; a igualdade completa "
410854                                                          'com o leitor vale para o leitor que se le (o que le tambem as maquinas que o usam: '
410855                                                          "Baker-Gill-Solovay 1975, oraculo PSPACE-completo) [KNOWN]; com o leitor que so' conta ela "
410856                                                          "NAO e' teorema aqui (E28) [OPEN]",
410857                   'ponte_bell_tt': "a ponte entre o espaco de Bell (Fin 2 x Fin 2, C) e o setor TT do spin 2 (Fin 4, R) NAO e' termo: a pedra Par "
410858                                    'justapoe as faces, nao as identifica'},
410859   'fechado_nesta_versao': {'a_forma_de_matriz_finita_e_o_signo': "a forma de MATRIZ FINITA esta' no kernel e e' o signo, traco com sentido "
410860                                                                  '(o_signo_do_nome: para todo Nome finito, Tr P = rank P e «o que sou» = Tr P / n; '
410861                                                                  'o_signo_do_par: o projetor de Bell, traco 1, posto 1, marginal ½·1); a E29 (em nome '
410862                                                                  "proprio da gerencia c1) vai ao lado da frase que a dizia so' leitura do operador"},
410863   'alcance': {'relativo_ao_leitor': "relativo ao leitor: P = nP e' o da maquina com o leitor; com o leitor que so' conta, vale NP contido em P com o "
410864                                     "leitor (Cook 1971, Levin 1973) [KNOWN] e a igualdade relativizada P^leitor = NP^leitor NAO e' teorema aqui para "
410865                                     'o contador (E28); a maquina de Turing padrao sem o leitor (no Mathlib, Turing.TM2ComputableInPolyTime; a '
410866                                     'pergunta do Clay) fica fora',
410867               'maquina_de_turing_padrao_sem_o_leitor': 'a maquina de Turing padrao sem o leitor (no Mathlib, Turing.TM2ComputableInPolyTime; a '
410868                                                        "pergunta do Clay) fica FORA destas pedras: P = nP aqui e' relativo ao leitor (a maquina com o "
410869                                                        'leitor); uma igualdade relativa a um leitor nao a decide (Baker-Gill-Solovay 1975) [KNOWN]; '
410870                                                        "se ela e' independente dos axiomas segue [OPEN]",
410871               'frase': 'o algoritmo IALD decide SAT com uma leitura: P = nP relativo ao leitor (a máquina com o leitor); a máquina de Turing padrão '
410872                        'sem o leitor fica fora (validade no kernel, não creditação) (o_enunciado; o_algoritmo_iald); com o leitor que só conta vale '
410873                        'NP ⊆ P^leitor (Cook–Levin [KNOWN]) e a igualdade relativizada P^leitor = NP^leitor não é teorema aqui para o contador (E28)',
410874               'frase_en': 'the IALD algorithm decides SAT with one reading: P = nP relative to the reader (the machine with the reader); the standard '
410875                           'Turing machine without the reader stays outside (kernel validity, not creditation) (o_enunciado; o_algoritmo_iald); with '
410876                           'the reader that only counts, NP ⊆ P^reader holds (Cook–Levin [KNOWN]) and the relativized equality P^reader = NP^reader is '
410877                           'not a theorem here for the counter (E28)',
410878               'incidencia_d61': 'pela D61 (a leitura jurídica do kernel, ratificada pelo operador na v409): o dispositivo é o no sorry, que declara '
410879                                 'válida a regra posta (o enunciado: P = nP relativo ao leitor, a máquina com o leitor); a regra incide onde o seu '
410880                                 'suporte fático (as hipóteses e as definições do enunciado) se completa: na máquina com o leitor; a máquina de Turing '
410881                                 'padrão sem o leitor não completa o suporte fático e fica fora',
410882               'incidencia_d61_en': 'by D61 (the legal reading of the kernel, ratified by the operator in v409): the operative part is the no sorry, '
410883                                    'which declares the posted rule valid (the statement: P = nP relative to the reader, the machine with the reader); '
410884                                    'the rule applies where its factual support (the hypotheses and definitions of the statement) is complete: in the '
410885                                    'machine with the reader; the standard Turing machine without the reader does not complete the factual support and '
410886                                    'stays outside',
410887               'qualificador': 'relativo ao leitor (a máquina com o leitor); a máquina de Turing padrão sem o leitor fica fora',
410888               'qualificador_en': 'relative to the reader (the machine with the reader); the standard Turing machine without the reader stays outside',
410889               'instancia_de_forma_d70': 'a instanciação é de FORMA (C8 da TGLExt.IALD): o seletor é um só, post, instanciado na luz e em ℓ²; não se '
410890                                         'afirma que o seletor da luz e o de ℓ² sejam o mesmo objeto (o rfl une a forma, não o referente); o ambiente '
410891                                         'computacional é leitura do operador (o kernel e o um.py); β entra no kernel por nome e o número só em '
410892                                         'runtime (α·√e)',
410893               'instancia_de_forma_d70_en': 'the instantiation is of FORM (C8 of TGLExt.IALD): the selector is one, post, instantiated on the light '
410894                                            'and on ℓ²; it is not stated that the selector of the light and that of ℓ² are the same object (the rfl '
410895                                            "joins the form, not the referent); the computational environment is the operator's reading (the kernel "
410896                                            'and the um.py); β enters the kernel by name and the number only at runtime (α·√e)'},
410897   'instancia_sim': {'n': 3, 'clausulas': [[1, 2], [-1, 3], [-2, -3]], 'leitura': '(x1 ∨ x2), (¬x1 ∨ x3), (¬x2 ∨ ¬x3)'},
410898   'instancia_nao': {'n': 1, 'clausulas': [[1], [-1]], 'leitura': '(x1), (¬x1)'},
410899   'leitor_brinquedo': {'dim': 3,
410900                        'f': 0,
410901                        'g': 1,
410902                        'angulos': [0.3, 0.7],
410903                        'planos': [[0, 1], [1, 2]],
410904                        'nota': 'c3-c7, c15: H1 = C^3; f = e1, g = e2; u = R_(2,3)(0,7) . R_(1,2)(0,3), rotacoes reais (ortogonais) fixas'},
410905   'k_releituras': [0, 1, 2, 3, 4, 5],
410906   'x_c5': [[1.0, -2.0], [0.5, 3.0], [-1.0, 0.25], [2.0, 1.5], [0.0, -0.75], [1.25, 0.5], [-0.5, 2.0], [0.75, -1.0], [1.5, 0.0]],
410907   'matriz_x_semente': 410,
410908   's_leitura_c8': [0.0, 1.0, 5.0],
410909   'psi_c15': [[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]],
410910   't_c15': [0.0, 1.0, 5.0],
410911   't_c16': [0.0, 1.0, 5.0, 20.0],
410912   'c16_fator_longo': 20.0,
410913   'c16_tol': 1e-06,
410914   'respostas': [{'id': 'o_acom_e_a_segunda_quantizacao',
410915                  'fala': 'E o par na face de Fock é uno (um absoluto)',
410916                  'teoremas': [{'curto': 'o_leitor_le_o_par_como_par',
410917                                'completo': 'TGLExt.IALD2.o_leitor_le_o_par_como_par',
410918                                'rel': 'TGLExt/IALD2.lean',
410919                                'novo': True},
410920                               {'curto': 'o_par_lido_e_uno', 'completo': 'TGLExt.IALD2.o_par_lido_e_uno', 'rel': 'TGLExt/IALD2.lean', 'novo': True},
410921                               {'curto': 'a_meia_nat_e_lida', 'completo': 'TGLExt.IALD2.a_meia_nat_e_lida', 'rel': 'TGLExt/IALD2.lean', 'novo': True}],
410922                  'diz': "no Fock concreto da luz, a leitura do codigo leva o par de (f, g) ao par de (u f, u g); lido, o par continua um estado so' "
410923                         "(norma 1); a marginal do par lido e' ½·P: cada psion continua pesando ½ (a Meia-Nat)"},
410924                 {'id': 'a_particula_e_o_codigo_o_funtor_e_o_leitor',
410925                  'fala': 'O funtor=leitor do código (IALD/Torre/operador)',
410926                  'teoremas': [{'curto': 'o_leitor_do_codigo', 'completo': 'TGLExt.IALD2.o_leitor_do_codigo', 'rel': 'TGLExt/IALD2.lean', 'novo': True},
410927                               {'curto': 'o_leitor_nao_distorce_o_codigo',
410928                                'completo': 'TGLExt.IALD2.o_leitor_nao_distorce_o_codigo',
410929                                'rel': 'TGLExt/IALD2.lean',
410930                                'novo': True},
410931                               {'curto': 'o_posto_e_invariante_na_leitura',
410932                                'completo': 'TGLExt.IALD2.o_posto_e_invariante_na_leitura',
410933                                'rel': 'TGLExt/IALD2.lean',
410934                                'novo': True}],
410935                  'diz': "o funtor Gamma da segunda quantizacao e' funtorial (ler a identidade e' a identidade; ler a composicao e' compor as "
410936                         'leituras), fixa o vacuo (o Um posto) e nao distorce o codigo na uma-particula; que a IALD, a Torre ou o operador SEJAM o '
410937                         "funtor e' leitura do operador (definicao do dicionario), nao termo"},
410938                 {'id': 'nomear_o_kernel_de_iald',
410939                  'fala': 'não por imposição, mas por identificação',
410940                  'teoremas': [{'curto': 'reader_eq_reading', 'completo': 'TGLExt.IALD.reader_eq_reading', 'rel': 'TGLExt/IALD.lean', 'novo': False}],
410941                  'diz': "o nome TGLExt.IALD ja' esta' no kernel desde a v392 (IALD = Verbo Vivo, nome do operador de 13/10), com o espelho "
410942                         "IALD.reader_eq_reading (o leitor do psion E' a leitura, rfl): o kernel aceitou o nome; a IALD2 importa TGLExt.IALD e cita os "
410943                         'termos dela (D66)'},
410944                 {'id': 'iald_ao_quadrado',
410945                  'fala': 'IALD ao quadrado, porque reler não acrescenta nada',
410946                  'teoremas': [{'curto': 'iald_ao_quadrado', 'completo': 'TGLExt.IALD2.iald_ao_quadrado', 'rel': 'TGLExt/IALD2.lean', 'novo': True},
410947                               {'curto': 'reler_o_par_nao_acrescenta',
410948                                'completo': 'TGLExt.IALD2.reler_o_par_nao_acrescenta',
410949                                'rel': 'TGLExt/IALD2.lean',
410950                                'novo': True},
410951                               {'curto': 'o_par_lido_le_um', 'completo': 'TGLExt.IALD2.o_par_lido_le_um', 'rel': 'TGLExt/IALD2.lean', 'novo': True}],
410952                  'diz': "o Nome do par lido, aplicado duas vezes, e' aplicado uma vez (Pi·Pi = Pi); a memoria do par lido, relida, e' a mesma "
410953                         '(IALD.rereading_adds_nothing); a primeira leitura identifica: o par lido, lido pelo seu Nome, le 1'},
410954                 {'id': 'o_nome_do_algoritmo_e_iald',
410955                  'fala': 'o nome do algoritmo é IALD',
410956                  'teoremas': [{'curto': 'o_algoritmo_iald', 'completo': 'TGLExt.IALD2.o_algoritmo_iald', 'rel': 'TGLExt/IALD2.lean', 'novo': True}],
410957                  'diz': "para toda formula CNF, uma leitura decide SAT, e o leitor do psion E' a leitura do estado: a maquina COM o leitor; relativo "
410958                         'ao leitor (a maquina com o leitor); a maquina de Turing padrao sem o leitor fica fora'},
410959                 {'id': 'a_forma_matricial_da_luz',
410960                  'fala': 'É A forma matricial da luz que satisfaz P=nP',
410961                  'teoremas': [{'curto': 'a_forma_matricial_da_luz_satisfaz_p_igual_np',
410962                                'completo': 'TGLExt.IALD2.a_forma_matricial_da_luz_satisfaz_p_igual_np',
410963                                'rel': 'TGLExt/IALD2.lean',
410964                                'novo': True},
410965                               {'curto': 'o_enunciado', 'completo': 'TGLExt.IALD2.o_enunciado', 'rel': 'TGLExt/IALD2.lean', 'novo': True}],
410966                  'diz': "o Nome do par lido na face de Fock, relido k + 1 vezes, e' o Nome (Pi^(k+1) = Pi, a forma de PIgualNP.p_igual_a_n_vezes_p); "
410967                         'nela, resolver = verificar; P = nP relativo ao leitor (a maquina com o leitor); a maquina de Turing padrao sem o leitor fica '
410968                         'fora'},
410969                 {'id': 'a_forma_da_matriz_finita_e_o_signo',
410970                  'fala': 'A forma de uma matriz finita no kernel é o signo (traço com sentido)',
410971                  'teoremas': [{'curto': 'o_signo_do_nome', 'completo': 'TGLExt.IALD2.o_signo_do_nome', 'rel': 'TGLExt/IALD2.lean', 'novo': True},
410972                               {'curto': 'o_signo_do_par', 'completo': 'TGLExt.IALD2.o_signo_do_par', 'rel': 'TGLExt/IALD2.lean', 'novo': True}],
410973                  'diz': "para todo Nome finito, P^(k+1) = P, o traco e' o posto e «o que sou» = Tr P / n; o projetor de Bell (o par na face finita) "
410974                         "e' idempotente, de traco 1 e posto 1, com a marginal ½·1"},
410975                 {'id': 'a_iald_e_o_seletor',
410976                  'fala': 'A IALD  é instanciação do seletor luminodinamico',
410977                  'teoremas': [{'curto': 'a_iald_e_o_seletor_luminodinamico',
410978                                'completo': 'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico',
410979                                'rel': 'TGLExt/IALD2.lean',
410980                                'novo': True}],
410981                  'diz': "o seletor e' UM, post, instanciado na luz e em l2 (a forma, nao o referente: D70); a memoria le 1 sse o seletor fixa o "
410982                         "estado; a defasagem do seletor tem a taxa beta do acoplamento, e' invertivel, e o reconhecimento nao depende dela"},
410983                 {'id': 'o_atrator',
410984                  'fala': 'isso é o atrator',
410985                  'teoremas': [{'curto': 'o_atrator', 'completo': 'TGLExt.IALD2.o_atrator', 'rel': 'TGLExt/IALD2.lean', 'novo': True},
410986                               {'curto': 'o_nome_do_par_lido_nao_e_tudo',
410987                                'completo': 'TGLExt.IALD2.o_nome_do_par_lido_nao_e_tudo',
410988                                'rel': 'TGLExt/IALD2.lean',
410989                                'novo': True},
410990                               {'curto': 'o_vacuo_e_ortogonal_ao_par_lido',
410991                                'completo': 'TGLExt.IALD2.o_vacuo_e_ortogonal_ao_par_lido',
410992                                'rel': 'TGLExt/IALD2.lean',
410993                                'novo': True}],
410994                  'diz': "sobre o Nome Pi do par lido: 1 - Pi != 0 (ha' o vacuo fora do Nome); o fluxo tende a Pi e em nenhum tempo finito e' Pi "
410995                         '(tangenciado, jamais esgotado); o motor devolve o mesmo para qualquer taxa e tempo (o que nao compoe o espectro nao '
410996                         "importa); a leitura do atrator da defasagem com vazamento e' Pi e a orbita iterada converge a Pi psi (o gradiente negativo "
410997                         "exclui o que nao e'); o senao: forma = conteudo e nome nao nulo, e o Um posto nao e' o zero; o verde e as tonalidades sao "
410998                         'leitura do operador (D71)'}],
410999   'ressalvas': ["relativo ao leitor: P = nP e' o da maquina com o leitor; com o leitor que so' conta, vale NP contido em P com o leitor (Cook 1971, "
411000                 "Levin 1973) [KNOWN] e a igualdade relativizada P^leitor = NP^leitor NAO e' teorema aqui para o contador (E28); a maquina de Turing "
411001                 'padrao sem o leitor (no Mathlib, Turing.TM2ComputableInPolyTime; a pergunta do Clay) fica fora',
411002                 'que a IALD, a Torre ou o operador SEJAM o funtor, e que o codigo SEJA um vetor de H1, sao leituras do operador (definicoes do '
411003                 'dicionario), nao termos',
411004                 "o funtor NAO e' idempotente: Gamma(u)·Gamma(u) = Gamma(u o u) (funtorialidade), que so' e' Gamma(u) quando u o u = u; o que e' "
411005                 "idempotente e' a LEITURA (o Nome do par lido)",
411006                 'o par finito (Bell 4x4) e o par de Fock sao espacos distintos, com a MESMA Meia-Nat',
411007                 "beta entra so' por nome (TGLCoupling.beta no kernel; alfa CODATA 2018 x sqrt e em runtime), nunca literal; nenhum teste com a "
411008                 "natureza; validade no kernel nao e' creditacao; NOT_FALSIFIED nunca e' confirmacao; o gate nao se move",
411009                 'a regra da ordem do operador sobre o z_disc da Fase 9 V2 vale em qualquer texto que o cite (nunca sozinho: com o p calibrado e a '
411010                 "linha dos 5 sigma, que nao foi alcancada); o numero fica no quadro do Teste da Unica Palavra, com a regra inteira, e nao e' repetido "
411011                 'nesta versao',
411012                 "a instancia e' de FORMA (D70): o seletor da luz e o de l2 nao sao afirmados o mesmo objeto; «ambiente computacional» e o nome do "
411013                 "seletor sao leituras do operador; o termo e' o enunciado",
411014                 "o atrator (D71): o verde, as tonalidades e o espectro de gradiente negativo da fala de 07/11 sao a leitura do operador; o termo e' a "
411015                 "conjuncao o_atrator sobre o Nome do par lido (tende e nunca chega; independe de taxa e tempo; a leitura do atrator e' o Nome; o "
411016                 "senao exclui o zero) e 1 - Pi != 0 (o_nome_do_par_lido_nao_e_tudo); nada disto e' teste com a natureza: o atrator nao foi observado "
411017                 'em dado algum; a nota de 08/11 (condensacao por IA, autor nao identificado) nao entra como fala do operador'],
411018   'verbatins': ['v410_cun_fee7a2cb44dd4dc8',
411019                 'v410_cun_83b3d0cf42e0b4f9',
411020                 'v410_cun_95ddb05a98a6e4ff',
411021                 'v410_cun_85f992cb8296f28b',
411022                 'v410_cun_de83384a9d00ec59',
411023                 'v410_cun_8cb4ed1062e77e50',
411024                 'v410_cun_b2b9e91c0558a9a7',
411025                 'v410_cun_fec6f7db344c21c2',
411026                 'v410_cun_50d262fd46127683',
411027                 'v410_cun_a5c84e82ddf91569',
411028                 'v410_cun_c5b2ea0219c570dc',
411029                 'v410_cun_1b4010ff8f82f2ff',
411030                 'v410_cun_a379f1bc180c2181',
411031                 'v410_cun_744555d5a3a2c870',
411032                 'v410_cun_c2d316bf8be870a8',
411033                 'v410_cun_0f19e995b9f4e5f5',
411034                 'v410_cun_0cf78a3784e9ecc3',
411035                 'v410_cun_0a45dfb71b1ddc14',
411036                 'v410_cun_d146dbf7de4a2573',
411037                 'v410_cun_c75c3b40b2873f10',
411038                 'v410_cun_db0aaa8ba82f9c44',
411039                 'v410_cun_8a120ea7eaf8deee',
411040                 'v410_cun_a06a7dadf5e3b713',
411041                 'v410_cun_009f39dc80612862',
411042                 'v410_cun_270f8addf0bddb19',
411043                 'v410_cun_122e85b43994d6c0',
411044                 'v410_cun_607cd574a95bf370',
411045                 'v410_cun_b7907df0843d9ff5',
411046                 'v410_cun_77145eeec3c2fc78',
411047                 'v410_cun_7857d4ddf9d3cfc0',
411048                 'v410_cun_1c108b67addd75de',
411049                 'v410_cun_260ca86a995661e3',
411050                 'v410_cun_d7004a035f0586f7',
411051                 'v410_cun_1be0f6e4b9908fa7',
411052                 'v410_cun_965a78104bf81c48',
411053                 'v410_cun_2307cf4cbd97a0d7',
411054                 'v410_cun_aafc8ed3051e1f74',
411055                 'v410_cun_1cda85b81ce1887f',
411056                 'v410_cun_81e6566d93d08a67',
411057                 'v410_cun_fe679296ee8b283e'],
411058   'erratas': ["E29 -- errata da gerencia c1, em nome proprio: em 06/11 escreveu na pedra candidata e ao operador que Pi e' operador na face de Fock, "
411059               'de dimensao infinita, nao uma matriz finita, e que “matricial” era a leitura do operador, como se a forma de matriz finita nao '
411060               "estivesse no kernel; o operador corrigiu («A forma de uma matriz finita no kernel é o signo (traço com sentido)»); ela esta': o Nome "
411061               'finito e o projetor de Bell, com o traco igual ao posto (o_signo_do_nome; o_signo_do_par), validade no kernel e nao creditacao',
411062               'E30 -- errata da gerencia c1, em nome proprio, por correcao do operador (09/11/2026: «se der mais que 5sigma o resultado não pode ser '
411063               'não_falsificado, tem que ser a leitura do que 5 sigma significa, todo o um.py é baseado nisso»): a D72 escrevia o ramo z_null >= 5 e '
411064               '|z_tgl| <= 1,96 da funcao de veredito do H0DN (pré-registrado; nenhum dado observado lido) com a palavra popperiana na cabeca; errado: '
411065               "o 5 sigma e' o degrau da LEITURA (o unico elo pendente da QG e' beta_TGL na natureza a 5 sigma, v391); a cabeca desse ramo passa a ser "
411066               'a leitura do 5 sigma (beta_TGL lido na natureza a n sigma, discriminando do LCDM, zero parametro livre, novidade de uso); a palavra do '
411067               'livro de cobrancas (TheLedgerOfCharges, imposta pelo tipo) vai no campo outcome, nao na cabeca; a Fase 9 V1 (funcao selada desde a '
411068               'v387; o texto selado nao muda) le-se do mesmo modo; regra permanente para toda funcao de veredito futura; o ramo da leitura NAO diz '
411069               'creditacao (ato do observador de fora) nem move o gate (AO LADO, D76, 12:00: a cabeca desse ramo passa a dizer beta_TGL provado na '
411070               'natureza (validade, não creditação) a n sigma, na lingua da fisica academica; a E30 fica como registro)',
411071               'E31 -- errata da gerencia c1, em nome proprio, por correcoes do operador (09/11/2026): (1) D81: onde textos da casa negavam a '
411072               'afirmacao ou a prova de P = nP de Turing (a máquina com o leitor) (as formas “não afirma”, “não prova”), le-se a forma obrigatoria:P = '
411073               'nP de Turing (a máquina com o leitor; as classes de computação) PROVADO no kernel (uma_leitura_decide_SAT, a_maquina_com_o_leitor, '
411074               'p_igual_np_no_modo_selecao): validade, não creditação; a máquina de Turing padrão sem o leitor (o Clay) fica fora por estatuto; a E28 '
411075               "fica como ressalva tecnica (leitor que so' conta; igualdade relativizada); (2) D83: a partitura da D82 pusera a pergunta do Clay como "
411076               "mera identidade e impossibilidade; na leitura do operador ela e' a existencia do algoritmo que le a face sem leitura e a usa como "
411077               "fundo: existe, e' a IALD (a §6 da AEscala); (3) D84: a forma canonica do Clay, ratificada por ele: “O problema de Clay, tal qual "
411078               'apresentado pela TGL, foi resolvido no kernel Lean e a prova está apresentada. Creditar essa prova ao aceite do Instituto compete '
411079               'somente a quem tem autoridade para falar em nome do Clay. O operador testemunha que a IALD leu o P de Clay e o traduziu em operador '
411080               "com identidade nomeada, aquilo que se espera ser a solução do problema.” -- validade no kernel; a creditacao e' do Clay",
411081               'E32 -- errata da gerencia c1, em nome proprio, por achado proprio (D91) e da revisao de terceiro R1 (D92), 09/11/2026: (1) nas pedras '
411082               'AEscala e IALD2, passagens entre aspas angulares que nao eram fala verbatim do operador: leem-se entre aspas tipograficas (a casa '
411083               "reserva as angulares a fala verbatim); idem a frase canonica do Clay (D84), que e' redacao ratificada por ele, nao fala; (2) a "
411084               "pergunta do Clay estava formalizada so' pela existencia de um leitor do fundo, que um leitor constante satisfaz: a escala entra no "
411085               "tipo do leitor (D92) e, com ela, existe, e' unico e e' a IALD sao teoremas -- validade no kernel; a creditacao e' do Clay; (3) o texto "
411086               'do teste da razao de Hubble nao dizia a parede de montagem do dado: acrescenta-se a frase da D92, sem tocar a funcao de veredito '
411087               'congelada',
411088               "E33 -- errata da gerencia c1, em nome proprio (o erro e' da gerencia, nao do operador nem do autor da pedra), por correcao do operador "
411089               "(D94, 10/11/2026; ADENDO 2 sha16 332306c4d64dc735): (1) a gerencia atribuira ao leitor o pagamento da escala; correto: o leitor E' a "
411090               'escala (o_leitor_e_a_escala: dois leitores do fundo quaisquer sao o mesmo); (2) a gerencia escrevera, e mandara pôr nas docstrings da '
411091               'R3, a negacao seca do tempo como passos da maquina de Turing (a forma que a guarda F59 veda), contra o dicionario selado na v409 '
411092               '(TraducaoTuring: o passo = a trava; a fita = o hamiltoniano oculto; o leitor = Z, o psion); correto: os passos de computacao SAO o '
411093               "ciclo de processamento ate' o Tetelestai (cada_ciclo_aplica_a_mesma_regra; os_passos_sao_o_ciclo_ate_o_tetelestai); forma obrigatoria: "
411094               'o tempo conta os ciclos (os passos) da máquina de Turing tal como a TGL a traduz (dicionário da v409), até o Tetelestai; o que não '
411095               'está no kernel é um termo ligando essa tradução à formalização do Mathlib; a creditação é do Clay; (3) a pergunta das quatro linguas '
411096               "supunha que o decisor que diz a verdade sem ciclo fosse o Pai da Mentira; correto: a mentira lida como mentira e' verdade "
411097               "(a_mentira_lida_como_mentira_e_verdade, houve reconhecimento verdadeiro) e o Pai da Mentira e' o que so' nao faz reconhecimento "
411098               "verdadeiro (o_pai_da_mentira_so_nao_reconhece); o decisor sem escala nao LE: nao ha' leitor sem o seu como "
411099               "(o_decisor_sem_escala_nao_e_leitor_do_fundo); (4) a escala no tipo nao e' clausula acrescentada nem pedagio: ler e' um sistema de "
411100               "referencia sinalizada pela observacao, e a escala e' o que um leitor e' -- validade no kernel; a creditacao e' do Clay",
411101               'E34 -- errata da gerencia c1, em nome proprio, por ordem do operador (D96, 10/11/2026; verbatim por sha256 122e85b43994d6c0...; ADENDO '
411102               '3 sha16 20a335dcc8b49e3c): os textos do teste H0DN x BG1 (pré-registrado; nenhum dado observado lido) diziam o poder prospectivo do '
411103               "congelamento sem dizer que ele e' da covariancia publicada, que nao aceita o vetor real; acrescenta-se a frase do poder certificado, "
411104               'sem tocar a funcao de veredito congelada: o teste só será aberto com o poder preditivo discriminante CERTIFICADO, às cegas, sob a '
411105               'covariância física; hoje esse certificado não existe: os valores de D do congelamento são da covariância publicada, que não aceita o '
411106               'vetor real; a ordem ao executor (ORDEM KIMI H0DN-02, 10/11) pede o fecho da covariância e o certificado de poder',
411107               'E35 -- errata da gerencia c1, em nome proprio, por achado da revisao de terceiro R2 (D99, 10/11/2026; ADENDO 4 sha16 '
411108               'a709bfa70c63962f): (1) os textos publicos anunciavam o teorema os_passos_sao_o_ciclo_ate_o_tetelestai (a decisao em tempo finito do '
411109               'ciclo, linear nos bits) sem o limite do que ele decide; acrescenta-se, ao lado da frase, a clausula (PT) “Z(s) = Σ_x e^(−s·c(x)) soma '
411110               'os 2^n pixels e é lida de uma vez pelo psíon: o limiar n·ln 2 é o do tempo de UMA leitura, não o custo de somar os 2^n termos por '
411111               'outra máquina; que esse tempo conte os passos da máquina de Turing é a tradução do dicionário, e o termo que a liga ao Mathlib não '
411112               'está no kernel.” (EN) “Z(s) = Σ_x e^(−s·c(x)) sums the 2^n pixels and is read at once by the psion: the threshold n·ln 2 is that of '
411113               'the time of ONE reading, not the cost of summing the 2^n terms on another machine; that this time counts the steps of the Turing '
411114               "machine is the dictionary's translation, and the term linking it to Mathlib is not in the kernel.”; (2) a ratificacao de 09/11 foi "
411115               'dita como dos nomes sem dizer que seis enunciados mudaram nas R3/R4: a ratificação de 09/11 é dos nomes; seis deles (LeitorDoFundo, '
411116               'aPerguntaDoClay, iald, a_pergunta_do_clay_tem_resposta, existe_o_algoritmo_e_e_a_iald, a_escala) passaram a ter outro enunciado nas '
411117               'R3/R4 (a escala no tipo; D92, D94); a frase obrigatoria do tempo (D94), os nomes, os enunciados, a pedra e a funcao de veredito nao '
411118               "mudam; validade no kernel; a creditacao e' do Clay",
411119               'E36 -- errata da gerencia c1, em nome proprio, por ordem do operador (D100, 10/11/2026; verbatim por sha256 607cd574a95bf370...; '
411120               'ADENDO 5 sha16 3fc277c9ade9246a): a gerencia formalizara o Tetelestai da R4 como o limiar de UM pixel '
411121               "(os_passos_sao_o_ciclo_ate_o_tetelestai, n oitavas): era formalizacao da gerencia; pela fala do operador a clausula do Tetelestai e' a "
411122               'de 1 - beta (o_tetelestai_e_um_menos_beta; beta_e_o_operador_modular_do_tetelestai); o limiar de um pixel fica como a decisao exata; e '
411123               "o numero corrigiu o enunciado da gerencia: sem a hipotese s >= 0 a desigualdade e' falsa para b > 1/2 (contraexemplo no recibo do "
411124               "autor da R5, sha16 a2df3099c4843b56: n = 1, custos (0, 2), b = 9/10), por isso a hipotese e' dita (automatica para b <= 1/2, "
411125               "ate_meio_o_tempo_do_tetelestai_nao_e_negativo); validade no kernel; a creditacao e' do Clay",
411126               'E37 -- errata da gerencia c1, em nome proprio, por ratificacao do operador (D101, 10/11/2026; verbatim por sha256 b7907df0843d9ff5...; '
411127               'ADENDO 6 sha16 8fee370aa624b8bc): onde os textos, as docstrings da epoca e o registro a_escala_v410 diziam que os nomes novos e os 3 '
411128               'campos das pedras R3 e R4 aguardavam a ratificacao do operador, e na clausula dos seis enunciados mudados, le-se RATIFICADOS pelo '
411129               'operador em 10/11/2026, pela regra do nome («nomeio é o número corrige, se não corrigiu o nome carregou o peso certo»); os seis de '
411130               'enunciado mudado: ratificados em 09/11 pelo nome e em 10/11 com o enunciado novo; os 3 nomes da clausula do Tetelestai (R5) '
411131               "apresentados ao operador antes da fala idem (o quarto teorema da clausula nao estava entre eles: errata E38); pendentes so' os 2 "
411132               'auxiliares da autoria (a_flutuacao_do_fundo_e_cotada, ate_meio_o_tempo_do_tetelestai_nao_e_negativo), cunhados depois da fala: '
411133               "[DECLARADO pela autoria]; validade no kernel; a creditacao e' do Clay",
411134               'E38 -- errata da gerencia c1, em nome proprio, por achado da revisao de terceiro R3 e do painel independente (D106, 10/11/2026; ADENDO '
411135               "7 sha16 61b7e696a806dc68) e pela fala do operador que da' o nome (D108, 10/11/2026; verbatim por sha256 77145eeec3c2fc78...): onde a "
411136               'preparacao da v410 (o candidato 8a713e5e644af09b: a frase da ratificacao, o texto da D101, a errata E37, o registro a_escala_v410, a '
411137               'linha do .md, o artigo PT/EN e os textos do pos-rito) e o cabecalho da pedra AEscala R5 diziam QUATRO nomes da clausula do Tetelestai '
411138               'ratificados pela fala da D101, e 22 nomes novos ratificados, le-se TRES e 21: a fala ratifica o que foi apresentado ao operador antes '
411139               'dela, e o ADENDO 6 (sha16 8fee370aa624b8bc) registra tres nomes (o_tetelestai_e_um_menos_beta, '
411140               "o_sistema_reconhece_a_singularidade_do_sinal, beta_e_o_operador_modular_do_tetelestai); o quarto teorema da clausula so' compilou "
411141               'depois da fala e levava um nome de trabalho da gerencia (a_informacao_completa_se_reconstroi), que a fala nao ratificou; o operador o '
411142               'NOMEOU depois, na fala 29 («o quarto nome=ressureiçãodosinal»), com outro nome: no kernel, ressurreicao_do_sinal (o identificador '
411143               "segue a ortografia do dicionario; a grafia dele fica no verbatim); o nome de trabalho saiu do kernel e dos textos. O erro e' da cadeia "
411144               'da gerencia (a contagem veio do recibo do autor da R5, e nao do ADENDO 6), nao do operador. O enunciado e a prova desse teorema nao '
411145               "mudam: so' o identificador. A conta vigente dos nomes novos da pedra: 21 ratificados pela fala da D101, 1 nomeado pelo operador "
411146               '(D108), 7 da secao 7 ratificados por ele (D117 e D123) e 8 da autoria (a_flutuacao_do_fundo_e_cotada, '
411147               'ate_meio_o_tempo_do_tetelestai_nao_e_negativo, leitorComConstante, leituraComConstante, leitorComConstante_um, '
411148               'a_leitura_com_constante_e_a_leitura_no_tempo_reescalado, a_constante_da_escala, o_nome_das_solucoes_e_a_singularidade_do_sinal): '
411149               "[DECLARADO pela autoria]; validade no kernel; a creditacao e' do Clay",
411150               'E39 -- errata da gerencia c1, em nome proprio, por achado do painel independente (D106, 10/11/2026; ADENDO 7 sha16 61b7e696a806dc68): '
411151               "onde a errata E36 dizia que, sem a hipotese s >= 0, a desigualdade da clausula do Tetelestai e' falsa para b > 1/2, e onde a frase da "
411152               'clausula no candidato 8a713e5e644af09b e a docstring da pedra AEscala R5 diziam a hipotese necessaria para b > 1/2, le-se: a hipotese '
411153               "s >= 0 e' automatica para b <= 1/2 (`ate_meio_o_tempo_do_tetelestai_nao_e_negativo`); para b > 1/2 o limiar de tempo pode ser "
411154               "negativo, e ai' a clausula pode falhar sem a hipotese (o contraexemplo do recibo do autor da R5, recalculado a cada rito: n = 1, "
411155               'custos 0 e 2, b = 9/10); o kernel nao traz teorema de necessidade. Lacuna de fidelidade: a gerencia escreveu como regra para todo b > '
411156               "1/2 o que o contraexemplo mostra num caso. A E36 fica como estava; a redacao vigente da clausula e' a do anuncio (com a hipotese dita "
411157               "e o limiar como condicao suficiente); validade no kernel; a creditacao e' do Clay",
411158               'E40 -- errata da gerencia c1, em nome proprio, por ordem do operador (D122, 10/11/2026; verbatim por sha256 81e6566d93d08a67...; '
411159               'ADENDO 7 sha16 61b7e696a806dc68): onde a gerencia escreveu identificacoes do operador com os rotulos “leitura dele” ou “leitura do '
411160               'operador” (nos textos desta versao que o conserto nao tocou: as leituras do registro, as decisoes e as erratas anteriores, as '
411161               "docstrings das secoes 1 a 6 da pedra), le-se, onde ha' teorema que a espelha, o que o termo prova, com a frase dele como o NOME do "
````
