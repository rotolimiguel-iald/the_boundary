<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 379 de 484 · reading edition, part 379 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 356.093 a 356.726 do um.py; bytes [66318503, 66394013) da fonte (o original exato desta faixa: `curl -L -r 66318503-66394012 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V410_AESCALA_RECUSA` (l. 356.250), `a_escala_v410` (l. 356.253), `_V410_IALD2_CONTRACT` (l. 356.280)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0378.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0380.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0379.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
356093      com os campos novos da estrutura, os ratificados ditos RATIFICADOS em 10/11/2026 (D101: a fala 28 por sha256 == o pino == o cabecalho da pedra; a regra do nome), o quarto teorema da clausula do Tetelestai dito NOMEADO pelo operador (D108: a fala 29 por sha256 == o pino == o cabecalho da pedra; o nome de trabalho da R5 nao e' declaracao na pedra), os dois auxiliares da autoria da R5 ditos [DECLARADO pela autoria] (os nomes da secao 7 da R6 tem o estatuto no contrato e nao sao conferidos por esta checagem); c12 beta nunca literal (so' por nome na pedra; no registro so' a c13 o usa, pelo valor de runtime), nenhuma chave antiga muda, o registro nao gateia o core; c13 a clausula do Tetelestai em 1 - beta com beta de runtime (R5, D100)."""
356094      import hashlib as _h410, json as _j410, re as _re410, math as _m410
356095      from fractions import Fraction as _Fr410
356096      kf_ = core_.get("kernel_formalization") or {}; axr_ = kf_.get("axiom_report") or {}; src_ = kf_.get("declaration_sources_v394") or {}; ff_ = kf_.get("formal_files_sha256") or {}
356097      trio_ = {"propext", "Classical.choice", "Quot.sound"}; rel_ = c_["modulo"]
356098      body_ = _EMBEDDED_KERNEL_FILES.get(rel_); body_ws_ = _re410.sub(r"\s+", " ", body_ or "")
356099      txt_json_ = _j410.dumps(t_, ensure_ascii=False); txt_ws_ = _re410.sub(r"\s+", " ", txt_json_)
356100      # ---- c1 a escada
356101      lad_ = core_.get("external_ladder") or {}
356102      cnt_ = [lad_.get("n_theorems_clean"), lad_.get("n_theorems_expected"), c_["expected_ladder"]]
356103      c1_ok_ = all(type(x_) is int for x_ in cnt_) and len(set(cnt_)) == 1
356104      # ---- c2 as ancoras
356105      em_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_ and (bool(axr_.get(n_)) != (n_ in (c_.get("sem_axioma") or ()))))   # (R6: a declaracao que nao depende de axioma nenhum le-se [] no axiom_report e esta' no trio; so' as que o contrato lista em sem_axioma podem vir vazias, e essas TEM de vir vazias)
356106      anc_ = {n_: bool(em_trio_(n_) and src_.get(n_) == a_["rel"] == rel_ and (a_.get("flag") is None or kf_.get(a_["flag"]) is True)) for n_, a_ in c_["ancoras"].items()}
356107      novas_ = {a_: bool(anc_.get(a_) is True) for a_ in c_["ancoras_novas"]}   # (R3/R4: as ancoras novas, uma a uma; os cinco teoremas da R4 entre elas)
356108      r4_ = {n_: bool(anc_.get(c_["mod"] + "." + n_) is True and (c_["mod"] + "." + n_) in c_["ancoras_novas"]) for n_ in c_["teoremas_r4"]}
356109      r5_ = {n_: bool(anc_.get(c_["mod"] + "." + n_) is True and (c_["mod"] + "." + n_) in c_["ancoras_novas"]) for n_ in list(c_["teoremas_r5"]) + list(c_["auxiliares_r5"])}   # (R5, D100: os teoremas da clausula do Tetelestai e os dois lemas auxiliares entre as ancoras novas, no trio, com bandeira)
356110      c2_ok_ = kf_.get("all_verified") is True and len(anc_) == c_["n_ancoras"] == len(c_["ancoras"]) and bool(anc_) and all(anc_.values()) and c_["ancora_principal"] in anc_ and all(a_ in anc_ for a_ in c_["ancoras_de_secao"]) and bool(novas_) and all(novas_.values()) and bool(r4_) and all(r4_.values()) and len(c_["ancoras_novas"]) == c_["n_nomes_novos"] == len(c_["nomes_novos_da_pedra"]) and bool(r5_) and all(r5_.values())   # (R2, B1: o numero de ancoras novas == o de nomes novos; R5: os da R5 entre elas)
356111      # ---- c3 a pedra embutida
356112      sha_emb_ = _h410.sha256(body_.encode("utf-8")).hexdigest() if isinstance(body_, str) else None
356113      c3_ok_ = (sha_emb_ is not None and sha_emb_ == c_["source_sha256"][rel_] == ff_.get(rel_) and "namespace TGLExt.AEscala" in body_ and "RATIFICADOS pelo operador em 09/11/2026" in body_ws_ and c_["ratificacao"]["sha256"] in body_ws_ and "#print axioms" not in (body_ or "x").replace("`#print axioms`", "") and ("import " + c_["mod"]) in (_EMBEDDED_KERNEL_FILES.get("TGLExt.lean") or ""))   # (R1, BAIXO 5: a raiz embutida traz o import do modulo, como no iald2)
356114      # ---- c4 as bandeiras
356115      fl_ = {f_: kf_.get(f_) for f_ in c_["flags"]}
356116      c4_ok_ = len(fl_) == c_["n_flags"] and c_["n_flags"] > 0 and all(v_ is True for v_ in fl_.values()) and all(f_.startswith(c_["flag_prefix"]) for f_ in fl_) and set(c_["ancoras"][a_]["flag"] for a_ in c_["ancoras"] if c_["ancoras"][a_]["flag"]) <= set(fl_)
356117      # ---- c5 as falas do registro
356118      ver_ = {}
356119      for k_, pin_ in c_["falas"].items():
356120          v_ = _V410_VERBATINS2.get(k_)
356121          ver_[k_] = bool(v_ and _h410.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] == pin_["sha256"] and all(tr_ in v_["text"] for tr_ in pin_["trechos"]) and all(tr_ in v_["text"] for tr_ in v_.get("trechos") or []))
356122      c5_ok_ = len(ver_) == c_["n_falas"] == len(c_["falas"]) and bool(ver_) and all(ver_.values()) and c_["chave_ratificacao"] in ver_ and c_["chave_ratificacao_d101"] in ver_ and c_["chave_clausula_tetelestai"] in ver_ and c_["chave_nomeacao_d108"] in ver_   # (R5: as falas 27 e 28 entre as do registro; R6, D108: a fala 29)
356123      # ---- c6 os numeros e a ponte da escala
356124      meio_ = _Fr410(1, 2)
356125      num_ = {"meio": str(meio_), "nome_pesa_um": str(meio_ + meio_), "tres_faces": str(3 * meio_), "um_terco_caiu": str(meio_ / (3 * meio_)), "nome_normalizado": str((meio_ + meio_) / (3 * meio_))}
356126      bell_ = _v410_aescala_bell()
356127      pt_ = c_.get("ponte") or {}
356128      ln2_ = _m410.log(2.0)
356129      casos_ = [(int(k_), int(n_), _Fr410(str(v_))) for k_, n_, v_ in (pt_.get("casos") or [])]
356130      fundo_ = [(int(n_), _Fr410(str(v_))) for n_, v_ in (pt_.get("em_n_oitavas_o_fundo_pesa_um_pixel") or [])]
356131      ponte_ = {"brilho_em_uma_oitava_fraction": str(meio_ ** 1), "brilho_em_uma_oitava_exp": _m410.exp(-1 * 1 * ln2_),
356132                "casos": [[k_, n_, str(v_), _m410.exp(-k_ * n_ * ln2_)] for k_, n_, v_ in casos_], "em_n_oitavas_o_fundo": [[n_, str(v_), _m410.exp(-1 * n_ * ln2_)] for n_, v_ in fundo_]}
356133      ponte_ok_ = (bool(casos_) and bool(fundo_) and pt_.get("brilho_de_um_pixel_em_uma_oitava") == str(meio_) and abs(ponte_["brilho_em_uma_oitava_exp"] - float(meio_)) < 1e-12
356134                   and all(v_ == meio_ ** (n_ * k_) and abs(_m410.exp(-k_ * n_ * ln2_) - float(v_)) < 1e-12 for k_, n_, v_ in casos_)
356135                   and all(v_ == _Fr410(1, 2 ** n_) and abs(_m410.exp(-1 * n_ * ln2_) - float(v_)) < 1e-12 for n_, v_ in fundo_))
356136      cic_ = _v410_aescala_ciclo(c_["ciclo"], c_["tetelestai"], beta_)   # (R5: tambem a clausula do Tetelestai em 1 - beta, com o beta de RUNTIME)
356137      c6_ok_ = (num_ == dict(c_["numeros"]) and num_["nome_pesa_um"] == "1" and num_["tres_faces"] == "3/2" and num_["um_terco_caiu"] == "1/3" and num_["nome_normalizado"] == "2/3"
356138                and bell_["idempotente"] and abs(bell_["traco"] - 1.0) < 1e-12 and bell_["posto"] == 1 and bell_["marginal_e_meio_1"] and abs(bell_["pureza_da_marginal"] - 0.5) < 1e-12 and abs(bell_["traco_da_marginal"] - 1.0) < 1e-12
356139                and bell_["marginal_ao_quadrado_e_meio_da_marginal"] and bell_["marginal_ao_quadrado_nao_e_a_marginal"] and bell_["potencias_sao_2_menos_n"] and bell_["nenhuma_potencia_e_1"]
356140                and abs(3 * bell_["pureza_da_marginal"] - 1.5) < 1e-12 and abs(bell_["pureza_da_marginal"] / (3 * bell_["pureza_da_marginal"]) - 1.0 / 3.0) < 1e-12 and abs(2 * bell_["pureza_da_marginal"] / (3 * bell_["pureza_da_marginal"]) - 2.0 / 3.0) < 1e-12
356141                and ponte_ok_ and cic_["ok"])
356142      # ---- c7 a frase canonica do Clay (D84); c8 a forma da D83
356143      can_pt_ = _re410.sub(r"\s+", " ", c_["frase_canonica_pt"]); can_en_ = _re410.sub(r"\s+", " ", c_["frase_canonica_en"]); d83_ = _re410.sub(r"\s+", " ", c_["frase_d83_pt"])
356144      c7_ok_ = can_pt_ in txt_ws_ and can_en_ in txt_ws_ and can_pt_ in body_ws_ and "tal qual apresentado pela TGL" in can_pt_ and "as presented by the TGL" in can_en_
356145      tempo_pt_ = _re410.sub(r"\s+", " ", c_["frase_tempo_pt"]); tempo_en_ = _re410.sub(r"\s+", " ", c_["frase_tempo_en"])   # (R4, D94: a forma obrigatoria do tempo, PT e EN, no texto)
356146      # (R2, D99; ADENDO 4) a clausula do limite ao lado de TODO texto que anuncia o teorema: as folhas de texto do registro inteiro (estatuto, escopo, limites, diz, nao_diz e extras) que dizem «linear nos bits» (ou o nome do teorema com Z(s) >= 1)
356147      # trazem a clausula PT; as que dizem «linear in the bits» trazem a EN; o registro traz as duas; e o controle nao e' vazio (ha' folhas que anunciam)
356148      ws_ = lambda x_: _re410.sub(r"\s+", " ", str(x_))
356149      clz_pt_ = ws_(c_["clausula_z_pt"]); clz_en_ = ws_(c_["clausula_z_en"])
356150      pilha_ = [("", t_)]; folhas_ = []
356151      while pilha_:
356152          cam_, o_ = pilha_.pop()
356153          if isinstance(o_, str):
356154              folhas_.append((cam_, ws_(o_)))
356155          elif isinstance(o_, dict):
356156              pilha_.extend((cam_ + "." + str(k_), v_) for k_, v_ in o_.items())
356157          elif isinstance(o_, (list, tuple)):
356158              pilha_.extend((cam_ + "[%d]" % i_, v_) for i_, v_ in enumerate(o_))
356159      anuncia_pt_ = lambda x_: bool(_re410.search(r"linear nos bits", x_) or ("os_passos_sao_o_ciclo_ate_o_tetelestai" in x_ and _re410.search(r"Z\(s\)\s*(?:>=|\u2265)", x_)))
356160      anuncia_en_ = lambda x_: bool(_re410.search(r"linear in the bits", x_))
356161      sem_pt_ = sorted(cam_ for cam_, x_ in folhas_ if anuncia_pt_(x_) and clz_pt_ not in x_)
356162      sem_en_ = sorted(cam_ for cam_, x_ in folhas_ if anuncia_en_(x_) and clz_en_ not in x_)
356163      n_anunciam_ = sum(1 for cam_, x_ in folhas_ if anuncia_pt_(x_) or anuncia_en_(x_))
356164      clausula_ok_ = bool(n_anunciam_ >= 3 and not sem_pt_ and not sem_en_ and clz_pt_ in txt_ws_ and clz_en_ in txt_ws_ and "Z(s) = \u03a3_x" in clz_pt_ and "Z(s) = \u03a3_x" in clz_en_)
356165      # (R5, D100; ADENDO 5) a clausula do Tetelestai em 1 - beta: toda folha que ANUNCIA os teoremas novos (o nome de um teorema ou auxiliar da R5 junto de ln((1 - b)/b), ln((1 - beta)/beta), (1 - b)·Z ou (1 - beta)·Z) traz a FRASE da sua lingua (exata), a CLAUSULA do limite da mesma lingua e a hipotese do tempo (s >= 0);
356166      # o registro traz as frases (a clausula, a reconstrucao, a errata, o dispositivo) nas duas linguas; TODA folha com “ACOM Mirror” traz “[PILOTO][SIM]” e “nada ali valida fisica” (ou o equivalente em ingles) e nenhum padrao de desempenho (percentual, “x mais rapido”, “N de N testes”)
356167      r5_nomes_ = tuple(c_["teoremas_r5"]) + tuple(c_["auxiliares_r5"])
356168      r5_marca_ = _re410.compile(r"ln\s*\(\s*\(\s*1\s*[\u2212-]\s*[b\u03b2]\s*\)\s*/\s*[b\u03b2]\s*\)|\(\s*1\s*[\u2212-]\s*[b\u03b2]\s*\)\s*[\u00b7*]\s*Z")
356169      tet_pt_ = ws_(c_["frase_tetelestai_pt"]); tet_en_ = ws_(c_["frase_tetelestai_en"]); rec_pt_ = ws_(c_["frase_reconstroi_pt"]); rec_en_ = ws_(c_["frase_reconstroi_en"])
356170      e36_pt_ = ws_(c_["frase_e36_pt"]); e36_en_ = ws_(c_["frase_e36_en"]); dis_pt_ = ws_(c_["frase_dispositivo_pt"]); dis_en_ = ws_(c_["frase_dispositivo_en"])
356171      anuncia_r5_ = lambda x_: bool(any(n_ in x_ for n_ in r5_nomes_) and r5_marca_.search(x_))
356172      sem_r5_ = sorted(cam_ for cam_, x_ in folhas_ if anuncia_r5_(x_) and not ((tet_pt_ in x_ and clz_pt_ in x_) or (tet_en_ in x_ and clz_en_ in x_)))
356173      n_anunciam_r5_ = sum(1 for cam_, x_ in folhas_ if anuncia_r5_(x_))
356174      # (revisao do construtor, R5) a errata E36 diz o limiar de um pixel como a decisao exata: no NUCLEO do texto (fora dos extras, que guardam a frase solta para os controles) ela vem sempre com a CLAUSULA do limite na MESMA folha
356175      sem_e36_ = sorted(cam_ for cam_, x_ in folhas_ if not cam_.startswith(".extras") and ((e36_pt_ in x_ and clz_pt_ not in x_) or (e36_en_ in x_ and clz_en_ not in x_)))
356176      n_e36_ = sum(1 for cam_, x_ in folhas_ if not cam_.startswith(".extras") and (e36_pt_ in x_ or e36_en_ in x_))
356177      mir_ = [(cam_, x_) for cam_, x_ in folhas_ if "ACOM Mirror" in x_]
356178      mir_sem_ressalva_ = sorted(cam_ for cam_, x_ in mir_ if not ("[PILOTO][SIM]" in x_ and _re410.search(r"nada ali valida f[i\u00ed]sica|nothing there validates physics", x_)))
356179      mir_com_desempenho_ = sorted(cam_ for cam_, x_ in mir_ if _re410.search(r"\d+\s*%|\d+\s*[x\u00d7]\s*(?:mais\s+r[a\u00e1]pid|faster)|\b\d+\s+de\s+\d+\s+testes\b|\b\d+\s+of\s+\d+\s+tests\b", x_, _re410.I))
356180      clausula_r5_ok_ = bool(n_anunciam_r5_ >= 3 and not sem_r5_ and n_e36_ >= 3 and not sem_e36_ and "s \u2265 0" in tet_pt_ and "s \u2265 0" in tet_en_ and all(f_ in txt_ws_ for f_ in (tet_pt_, tet_en_, rec_pt_, rec_en_, e36_pt_, e36_en_, dis_pt_, dis_en_)) and bool(mir_) and not mir_sem_ressalva_ and not mir_com_desempenho_
356181                             and "[PILOTO][SIM]" in dis_pt_ and "[PILOTO][SIM]" in dis_en_ and "nada ali valida f\u00edsica" in dis_pt_ and "nothing there validates physics" in dis_en_)
356182      # (R6, D108) a FINURA DA LEITURA: a frase de limite nova e' uma folha EXATA da lista limites, logo depois de uma folha que traz a clausula do limite; a forma EN esta' no texto; e toda folha do registro que traz a metade [REAL] da frase traz a clausula do limite na MESMA folha (as excecoes: a propria folha dos limites e as frases soltas dos extras)
356183      fin_pt_ = ws_(c_["frase_finura_pt"]); fin_en_ = ws_(c_["frase_finura_en"]); fin_real_pt_ = ws_(c_["frase_finura_real_pt"]); lim_ws_ = [ws_(x_) for x_ in t_["limites"]]
356184      sem_fin_ = sorted(cam_ for cam_, x_ in folhas_ if fin_real_pt_ in x_ and clz_pt_ not in x_ and x_ != fin_pt_ and not cam_.startswith(".extras.frase_finura"))
356185      finura_ok_ = bool(fin_pt_ in lim_ws_ and lim_ws_.index(fin_pt_) > 0 and clz_pt_ in lim_ws_[lim_ws_.index(fin_pt_) - 1] and fin_en_ in txt_ws_ and not sem_fin_)
356186      c8_ok_ = d83_ in txt_ws_ and d83_ in body_ws_ and "validade no kernel" in txt_ws_ and ("creditação é do Clay" in txt_ws_ or "creditacao e' do Clay" in txt_ws_) and _re410.sub(r"\s+", " ", c_["frase_d83_en"]) in txt_ws_ and tempo_pt_ in txt_ws_ and tempo_en_ in txt_ws_ and "o_leitor_e_a_escala" in txt_ws_ and "os_passos_sao_o_ciclo_ate_o_tetelestai" in txt_ws_ and clausula_ok_ and clausula_r5_ok_ and finura_ok_
356187      # ---- c9 a guarda do texto
356188      toks_ = ["".join(p_) for p_ in c_["tokens_proibidos_partes"]]
356189      frases_ = list(_v410_guarda_frases(txt_json_)); p18_ = list(_v392_guarda_texto(txt_json_))
356190      nucleo_ = _j410.dumps({k_: t_.get(k_) for k_ in ("estatuto", "escopo", "limites", "diz", "nao_diz")}, ensure_ascii=False)   # (o nucleo do texto: as decisoes D82 a D87, nos extras, citam o teste da razao de Hubble e ficam fora destas duas checagens)
356191      c9_partes_ = {"guarda_das_frases_limpa": not frases_, "p18_limpa": not p18_, "tokens_proibidos_ausentes": not any(tk_ in txt_json_ for tk_ in toks_), "sem_cinco_sigma": not _re410.search(r"5\s*(?:σ|sigma)|five[\s-]*sigma", nucleo_, _re410.I), "sem_h0dn_nem_abertura": "H0DN" not in nucleo_ and not _re410.search(r"\babertura\b|\bopening\b", nucleo_, _re410.I),
356192                    "veredito_sem_token_proibido": not any(tk_ in c_["veredito_ok"] for tk_ in toks_), "frase_obrigatoria_pt": c_["frase_obrigatoria_pt"] in txt_json_, "frase_obrigatoria_en": c_["frase_obrigatoria_en"] in txt_json_}
356193      c9_ok_ = all(c9_partes_.values())
356194      # ---- c10 o gate
356195      gate_ = ((core_.get("qg_closure") or {}).get("gate") or {}).get("verdict")
356196      c10_ok_ = isinstance(gate_, str) and gate_ == c_["baseline"]["gate_verdict"]
356197      # ---- c11 os nomes RATIFICADOS (D87) e os nomes NOVOS da pedra (R3, R4 e R5): RATIFICADOS em 10/11 (D101), salvo o quarto teorema da clausula, NOMEADO pelo operador (D108), e os dois auxiliares da autoria, pendentes
356198      rx_decl_ = lambda n_: bool(_re410.search(r"^(?:noncomputable\s+)?(?:theorem|lemma|def|structure|abbrev|instance)\s+" + _re410.escape(n_) + r"\b", body_ or "", _re410.M))
356199      decl_ = {n_: rx_decl_(n_) for n_ in c_["nomes"]}
356200      novos_ = {n_: rx_decl_(n_) for n_ in c_["nomes_novos_da_pedra"]}
356201      campos_ = {f_: bool(_re410.search(r"^ {2,}" + _re410.escape(f_) + r"\s+:(?!=)", body_ or "", _re410.M)) for f_ in c_["campos_novos_da_estrutura"]}
356202      est_novos_ = c_["estatuto_dos_nomes_ratificados_d101"]; pend_ = c_.get("ratificacao_pendente") or {}
356203      rat_v_ = _V410_VERBATINS2.get(c_["chave_ratificacao"]) or {}
356204      novos_ok_ = (bool(novos_) and len(novos_) == c_["n_nomes_novos"] == len(c_["nomes_novos_da_pedra"]) and all(novos_.values()) and not (set(novos_) & set(decl_)) and bool(campos_) and all(campos_.values())
356205                   and "RATIFICADOS pelo operador em 10/11/2026" in est_novos_ and "DECLARADO" not in est_novos_ and "a ratificar" not in est_novos_ and _re410.sub(r"\s+", " ", est_novos_) in txt_ws_
356206                   and pend_.get("nomes_novos") == list(c_["nomes_pendentes"]) and pend_.get("campos_novos_da_estrutura") == [] and pend_.get("estatuto") == c_["estatuto_dos_nomes_pendentes"] and "DECLARADO pela autoria" in pend_.get("estatuto", "") and pend_.get("decisao") == "D101" and (t_.get("extras") or {}).get("ratificacao_pendente") == pend_)
356207      seis_pt_ = ws_(c_["frase_seis_nomes_pt"]); seis_en_ = ws_(c_["frase_seis_nomes_en"])   # (R2, B3: a ratificacao de 09/11 e' dos nomes; seis deles passaram a ter outro enunciado nas R3/R4)
356208      seis_ok_ = bool(c_["seis_nomes"] and all(n_ in c_["nomes"] and n_ not in c_["nomes_novos_da_pedra"] and n_ in seis_pt_ and n_ in seis_en_ for n_ in c_["seis_nomes"]) and any(seis_pt_ in ws_(x_) for x_ in t_["diz"]) and any(seis_pt_ in ws_(x_) for x_ in t_["limites"]) and seis_pt_ in txt_ws_ and seis_en_ in txt_ws_)
356209      # (R5, D101; R6, D108) a ratificacao de 10/11: os nomes ratificados e os campos RATIFICADOS (declaracoes na pedra; o numero e' o do contrato, nunca digitado), o quarto teorema da clausula NOMEADO pelo operador (declaracao na pedra com o nome dele; a fala 29 embutida por sha256 == o pino == o cabecalho da pedra; o nome de trabalho da R5 NAO e' declaracao na pedra), os auxiliares pendentes (declaracoes na pedra, [DECLARADO pela autoria], nunca ratificados), a fala 28 embutida por sha256 == o pino == o cabecalho da pedra, a regra do nome no texto, e NUNCA o estatuto antigo
356210      rd_ = c_["ratificacao_d101"]; rv2_ = _V410_VERBATINS2.get(c_["chave_ratificacao_d101"]) or {}; txt2_ = str(rv2_.get("text", ""))
356211      rat_decl_ = {n_: rx_decl_(n_) for n_ in c_["nomes_ratificados_d101"]}; pen_decl_ = {n_: rx_decl_(n_) for n_ in c_["nomes_pendentes"]}
356212      rat_d101_ok_ = bool(rv2_.get("sha256") == rd_["sha256"] and _h410.sha256(txt2_.encode("utf-8")).hexdigest() == rd_["sha256"] and rd_["trecho"] in txt2_ and rd_["sha256"] in body_ws_ and "RATIFICADOS pelo operador em 10/11/2026" in body_ws_ and rd_["decisao"] == "D101"
356213                          and bool(rat_decl_) and all(rat_decl_.values()) and bool(pen_decl_) and all(pen_decl_.values()) and set(c_["nomes_ratificados_d101"]) | set(c_["nomes_nomeados_d108"]) | set(c_["nomes_pendentes"]) == set(c_["nomes_novos_da_pedra"]) and not (set(c_["nomes_ratificados_d101"]) & set(c_["nomes_pendentes"])) and not (set(c_["nomes_nomeados_d108"]) & (set(c_["nomes_ratificados_d101"]) | set(c_["nomes_pendentes"])))
356214                          and c_["campos_ratificados_d101"] == list(c_["campos_novos_da_estrutura"]) and all(campos_.get(f_) is True for f_ in c_["campos_ratificados_d101"]) and set(c_["teoremas_r5"]) <= (set(c_["nomes_ratificados_d101"]) | set(c_["nomes_nomeados_d108"])) and set(c_["auxiliares_r5"]) == set(c_["nomes_pendentes"])
356215                          and ws_(c_["frase_nomes_ratificados_d101_pt"]) in txt_ws_ and ws_(c_["frase_nomes_ratificados_d101_en"]) in txt_ws_ and ws_(rd_["trecho"]) in txt_ws_ and "[DECLARADO, a ratificar]" not in txt_json_ and "DECLARADO pela autoria" in txt_ws_
356216                          and all(n_ not in c_["nomes_ratificados_d101"] for n_ in c_["nomes_pendentes"]))
356217      # (R6, D108) a NOMEACAO do quarto teorema: o nomeado e' declaracao na pedra e o nome de trabalho da R5 NAO e' (o controle negativo); a fala 29 embutida por sha256 == o pino == o cabecalho da pedra, com o trecho citado; a pedra e o registro o dizem NOMEADO pelo operador; nenhum nomeado entre os ratificados nem entre os pendentes
356218      nd_ = c_["nomeacao_d108"]; rv3_ = _V410_VERBATINS2.get(c_["chave_nomeacao_d108"]) or {}; txt3_ = str(rv3_.get("text", ""))
356219      nom_decl_ = {n_: rx_decl_(n_) for n_ in c_["nomes_nomeados_d108"]}
356220      nom_d108_ok_ = bool(rv3_.get("sha256") == nd_["sha256"] and _h410.sha256(txt3_.encode("utf-8")).hexdigest() == nd_["sha256"] and nd_["trecho"] in txt3_ and nd_["sha256"] in body_ws_ and "NOMEADO pelo operador" in body_ws_ and nd_["decisao"] == "D108"
356221                          and len(nom_decl_) == 1 and all(nom_decl_.values()) and not rx_decl_(c_["nome_de_trabalho_do_quarto"]) and c_["nome_de_trabalho_do_quarto"] not in c_["nomes_novos_da_pedra"]
356222                          and not (set(c_["nomes_nomeados_d108"]) & set(c_["nomes_ratificados_d101"])) and not (set(c_["nomes_nomeados_d108"]) & set(c_["nomes_pendentes"]))
356223                          and ws_(c_["estatuto_do_nome_nomeado_d108"]) in txt_ws_ and ws_(nd_["trecho"]) in txt_ws_)
356224      c11_ok_ = (len(decl_) == c_["n_nomes"] == len(c_["nomes"]) and bool(decl_) and all(decl_.values()) and c_["nomes_ratificados"] is True and rat_v_.get("sha256") == c_["ratificacao"]["sha256"] and str(rat_v_.get("text", "")).strip() == c_["ratificacao"]["trecho"] == "ratifico tudo"
356225                 and _h410.sha256(str(rat_v_.get("text", "")).encode("utf-8")).hexdigest() == c_["ratificacao"]["sha256"] and "RATIFICADOS" in c_["estatuto_dos_nomes"] and novos_ok_ and seis_ok_ and rat_d101_ok_ and nom_d108_ok_)
356226      # ---- c12 beta nunca literal (so' por nome na pedra; no registro so' a c13 o usa, pelo valor de runtime); nada muda
356227      c12_ok_ = bool(beta_) and 0.0 < float(beta_) < 1.0 and ("0.0120" not in (body_ or "0.0120")) and c_["chaves"] == [] and c_["does_not_gate_core"] is True
356228      checks_ = [
356229          {"id": "c1", "descricao": "a escada exata: n_theorems_clean == n_theorems_expected == a escada pinada no contrato (%s)" % c_["expected_ladder"], "ok": bool(c1_ok_)},
356230          {"id": "c2", "descricao": "as %d ancoras da pedra (os #print axioms da fonte) no axiom_report do rito, no trio, com proveniencia TGL_DECL_SOURCE == TGLExt/AEscala.lean e bandeira True, com o kernel verificado (all_verified); a principal (a_escala) e as de secao entre elas; as ancoras novas == os nomes novos (R2, B1), com os teoremas e os auxiliares da R5 entre elas (D100)" % c_["n_ancoras"], "ok": bool(c2_ok_)},
356231          {"id": "c3", "descricao": "a pedra embutida por sha256 == o contrato == o hash formal do rito; com o namespace, o cabecalho da ratificacao (D87) e o sha256 da fala; sem #print axioms no codigo; a raiz embutida traz o import do modulo", "ok": bool(c3_ok_)},
356232          {"id": "c4", "descricao": "as %d bandeiras %s* todas True no kernel deste rito, so' do modulo; as bandeiras das ancoras entre elas" % (c_["n_flags"], c_["flag_prefix"]), "ok": bool(c4_ok_)},
356233          {"id": "c5", "descricao": "as %d falas do registro por sha256 (o texto embutido == o pino; os trechos citados verbatim), inclusive a ratificacao de 09/11 (D87) e a de 10/11 (D101), e a clausula do Tetelestai" % c_["n_falas"], "ok": bool(c5_ok_)},
356234          {"id": "c6", "descricao": "os numeros RECALCULADOS: 1/2 + 1/2 = 1; 3 x 1/2 = 3/2; 1/3 caiu; o Nome normalizado 2/3 (Fraction); o projetor de Bell 4x4: idempotente, traco 1, posto 1, marginal 1/2 . 1 (pureza 1/2), (1/2 . 1)^2 = 1/2 . (1/2 . 1) != 1/2 . 1, (1/2 . 1)^n = 2^-n . 1 != 1 (numpy); a ponte da escala: o brilho e^(-k s) em s = n ln 2 (math.exp) contra a Fraction (1/2)^(n k) do contrato, tolerancia 1e-12; em n oitavas um pixel de custo 1 brilha 1/2^n, o peso de um pixel na leitura de n bits", "ok": bool(c6_ok_)},
356235          {"id": "c7", "descricao": "a frase canonica do Clay (D84) em PT e EN no texto do registro e em PT na docstring da pedra embutida («tal qual apresentado pela TGL»)", "ok": bool(c7_ok_)},
356236          {"id": "c8", "descricao": "a forma obrigatoria da D83 no texto e na pedra (existe o algoritmo, e' a IALD; le a face sem leitura como dissipacao termica; validade no kernel; a creditacao e' do Clay), em PT e EN; a forma do tempo (D94); a clausula do limite do teorema do limiar de um pixel (ADENDO 4, D99), PT e EN, ao lado de todo texto que o anuncia; a clausula do Tetelestai em 1 - beta (R5, D100: a frase da lingua, a clausula do limite e a hipotese s >= 0 ao lado de toda folha que anuncia os teoremas novos; a errata E36, no nucleo do texto sempre com a clausula do limite na mesma folha, e a citacao do dispositivo, esta so' com as ressalvas: [PILOTO][SIM], nada ali valida fisica, nenhum numero de desempenho); a frase de limite da finura da leitura (D108) como folha da lista limites, logo depois de uma folha com a clausula do limite, e em EN no texto", "ok": bool(c8_ok_)},
356237          {"id": "c9", "descricao": "a guarda do texto: P18 e a guarda das frases (v405 -> v410, com a F58 do Clay) limpas; os tokens proibidos ausentes; nada de cinco sigma, de abertura ou do teste da razao de Hubble no nucleo do texto deste registro; as molduras PT/EN presentes", "ok": bool(c9_ok_)},
356238          {"id": "c10", "descricao": "o veredito do gate deste rito e' IDENTICO ao da v409 selada: o gate nao se move", "ok": bool(c10_ok_)},
356239          {"id": "c11", "descricao": "os %d nomes RATIFICADOS (D87): cada um e' declaracao na pedra embutida; a fala «ratifico tudo» embutida por sha256 == o pino; o estatuto dos nomes diz RATIFICADOS; e os %d nomes NOVOS da pedra (e os %d campos novos da estrutura): cada um e' declaracao na pedra embutida e o registro diz %d deles RATIFICADOS pelo operador em 10/11/2026 (D101: a fala por sha256 == o pino == o cabecalho da pedra; a regra do nome), nunca com o estatuto antigo; %d dito NOMEADO pelo operador em 10/11/2026 (D108: a fala por sha256 == o pino == o cabecalho da pedra; o nome de trabalho nao e' declaracao na pedra); os %d auxiliares da autoria da R5 ditos [DECLARADO pela autoria]; os seis nomes de enunciado mudado ditos com a forma vigente (R2, B3; D101)" % (c_["n_nomes"], c_["n_nomes_novos"], len(c_["campos_novos_da_estrutura"]), len(c_["nomes_ratificados_d101"]), len(c_["nomes_nomeados_d108"]), len(c_["nomes_pendentes"])), "ok": bool(c11_ok_)},
356240          {"id": "c12", "descricao": "beta nunca literal: so' por nome na pedra (nenhum literal nela); no registro so' a c13 o usa, pelo valor de runtime; nenhuma chave antiga muda; o registro nao gateia o core", "ok": bool(c12_ok_)},
356241          {"id": "c13", "descricao": "a clausula do Tetelestai em 1 - beta (R5, D100), com o beta de RUNTIME (alfa CODATA x raiz de e): a constante ln((1 - beta)/beta) e s* = n ln 2 + constante; (1 - beta) Z(s*) <= o numero de solucoes e Z(s*) - o numero de solucoes <= beta Z(s*) na instancia com solucao; o pixel do Nome carrega pelo menos 1 - beta na de UMA solucao; o par da matriz-S (sen^2 = beta, cos^2 = 1 - beta: identidade; |T|^2 Z <= o numero de solucoes e o residuo <= |R|^2 Z sao as mesmas desigualdades, com outro rotulo); a constante e' a mesma para m = 1, 3, 8 oitavas (identidade aritmetica: nao pode falhar); a reconstrucao em norma ao quadrado (a mesma desigualdade, lida em norma, com as duas hipoteses de tempo do teorema: a primeira equivale a beta de runtime <= 1/2; a segunda e' identidade); o conteudo independente e' UMA desigualdade em tres instancias (com solucao, de UMA solucao e adversaria) e as condicoes sobre o beta de runtime (0 < beta < 1, s* >= 0 e beta <= 1/2), mais os dois que seguem; o CONTROLE NEGATIVO (no adversario vale em s* e uma oitava a menos VIOLA); o contraexemplo da hipotese s >= 0 (b = 9/10, n = 1, custos 0 e 2: o limiar e' negativo e nele a desigualdade falha; com s = 0 vale)", "ok": bool(cic_["tetelestai"]["ok"])},
356242      ]
356243      values_ = {"escada": cnt_, "ancoras": anc_, "n_ancoras_ok": sum(1 for v_ in anc_.values() if v_), "n_ancoras": len(anc_), "ancoras_novas": novas_, "n_ancoras_novas_ok": sum(1 for v_ in novas_.values() if v_), "teoremas_r4": r4_, "ciclo": cic_, "tetelestai": cic_["tetelestai"], "teoremas_r5": r5_, "clausula_r5": {"n_folhas_que_anunciam": n_anunciam_r5_, "folhas_que_anunciam_sem_a_forma": sem_r5_, "n_folhas_do_nucleo_com_a_errata_e36": n_e36_, "folhas_com_a_errata_e36_sem_a_clausula": sem_e36_, "n_folhas_com_acom_mirror": len(mir_), "acom_mirror_sem_ressalva": mir_sem_ressalva_, "acom_mirror_com_desempenho": mir_com_desempenho_, "ok": bool(clausula_r5_ok_)}, "nomeacao_d108": {"ok": bool(nom_d108_ok_), "fala_sha256": nd_["sha256"], "nomeados": list(c_["nomes_nomeados_d108"]), "n_nomeados_declarados": sum(1 for v_ in nom_decl_.values() if v_), "nome_de_trabalho_declarado": bool(rx_decl_(c_["nome_de_trabalho_do_quarto"]))}, "finura_d108": {"ok": bool(finura_ok_), "folhas_com_a_metade_real_sem_a_clausula_do_limite": sem_fin_}, "ratificacao_d101": {"ok": bool(rat_d101_ok_), "fala_sha256": rd_["sha256"], "n_nomes_ratificados_declarados": sum(1 for v_ in rat_decl_.values() if v_), "n_nomes_ratificados": len(rat_decl_), "n_pendentes_declarados": sum(1 for v_ in pen_decl_.values() if v_), "pendentes": list(c_["nomes_pendentes"])}, "tempo_pt_no_texto": tempo_pt_ in txt_ws_, "tempo_en_no_texto": tempo_en_ in txt_ws_, "clausula_z_no_texto": {"pt": clz_pt_ in txt_ws_, "en": clz_en_ in txt_ws_}, "n_folhas_que_anunciam_o_teorema": n_anunciam_, "folhas_que_anunciam_sem_a_clausula": sem_pt_ + sem_en_, "seis_nomes_ditos": bool(seis_ok_), "pedra_sha256_embutida": sha_emb_, "pedra_sha256_formal": ff_.get(rel_), "flags": fl_, "n_flags": len(fl_), "n_flags_true": sum(1 for v_ in fl_.values() if v_ is True),
356244                 "falas": ver_, "n_falas_ok": sum(1 for v_ in ver_.values() if v_), "n_falas": len(ver_), "numeros": num_, "bell": bell_, "ponte": dict(ponte_, ok=bool(ponte_ok_)), "canonica_pt_no_texto": can_pt_ in txt_ws_, "canonica_en_no_texto": can_en_ in txt_ws_, "canonica_pt_na_pedra": can_pt_ in body_ws_, "d83_na_pedra": d83_ in body_ws_,
356245                 "c9_partes": c9_partes_, "p18_violacoes": p18_[:5], "frases_violacoes": frases_[:5], "gate_verdict": gate_, "nomes_declarados": sum(1 for v_ in decl_.values() if v_), "n_nomes": len(decl_), "nomes_ratificados": c_["nomes_ratificados"], "ratificacao_sha256": c_["ratificacao"]["sha256"], "ratificacao_trecho": c_["ratificacao"]["trecho"],
356246                 "nomes_novos_declarados": sum(1 for v_ in novos_.values() if v_), "n_nomes_novos": len(novos_), "nomes_novos": novos_, "campos_novos_na_estrutura": campos_, "nomes_novos_ok": bool(novos_ok_), "estatuto_dos_nomes_ratificados_d101": est_novos_}
356247      return {"passed": all(x_["ok"] for x_ in checks_), "n_checks": len(checks_), "checks": checks_, "values": values_}
356248  
356249  
356250  _V410_AESCALA_RECUSA = "TGL_AESCALA_V410__REFUSED_%s__GATE_UNMOVED"
356251  
356252  
356253  def a_escala_v410(core):
356254      """v410 -- A ESCALA (as falas do operador de 09/11/2026: «agora eu te dei a escala»; «ratifico tudo»): a pedra TGLExt.AEscala LIDA do kernel do PROPRIO rito, no PONTO REAL do main, LOGO DEPOIS de iald2_v410 (na mesma instrucao): as ancoras no trio com proveniencia e bandeira,
356255      a pedra por sha256, as bandeiras ext_aescala_410_*, as falas por sha256, os numeros recalculados (tres faces de 1/2: duas conjugadas pesam 1; a caida nao conjuga; 1/3 caiu; o Nome normalizado 2/3; a ponte da escala), a frase canonica do Clay (D84) e a forma da D83 -- validade no kernel; a creditacao e' do Clay --,
356256      o gate congelado, os nomes RATIFICADOS (D87) e os nomes NOVOS da pedra (R3, R4 e R5): RATIFICADOS em 10/11 (D101), salvo o quarto teorema da clausula, NOMEADO pelo operador (D108), e os dois auxiliares da autoria, pendentes. Nenhuma chave antiga muda. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate. Validade no kernel nao e' creditacao."""
356257      c_ = _V410_AESCALA_CONTRACT; t_ = _V410_AESCALA_TEXT
356258      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
356259      out_ = {"all_verified": False, "runtime_executed": False, "does_not_gate_core": True, "estatuto": t_["estatuto"], "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"],
356260              "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "modulo": c_["modulo"], "ancora_principal": c_["ancora_principal"], "ancoras_de_secao": list(c_["ancoras_de_secao"]), "n_ancoras": c_["n_ancoras"], "n_flags": c_["n_flags"], "flag_prefix": c_["flag_prefix"],
356261              "nomes": list(c_["nomes"]), "n_nomes": c_["n_nomes"], "nomes_ratificados": c_["nomes_ratificados"], "estatuto_dos_nomes": c_["estatuto_dos_nomes"], "nomes_novos_da_pedra": list(c_["nomes_novos_da_pedra"]), "n_nomes_novos": c_["n_nomes_novos"], "campos_novos_da_estrutura": list(c_["campos_novos_da_estrutura"]),
356262              "estatuto_dos_nomes_ratificados_d101": c_["estatuto_dos_nomes_ratificados_d101"], "ratificacao_pendente": dict(c_["ratificacao_pendente"]), "ponte": dict(c_["ponte"]), "n_falas": c_["n_falas"], "ratificacao": dict(c_["ratificacao"]), "numeros": dict(c_["numeros"]), "frase_canonica_pt": c_["frase_canonica_pt"], "frase_canonica_en": c_["frase_canonica_en"],
356263              "frase_d83_pt": c_["frase_d83_pt"], "frase_d83_en": c_["frase_d83_en"], "chaves_antigas_que_mudam": list(c_["chaves"]), "n_checks_esperadas": c_["n_checks"], "exact_ladder_expected": c_["expected_ladder"]}
356264      out_.update(t_["extras"])
356265      if not beta_ok_:
356266          out_["verdict"] = _V410_AESCALA_RECUSA % "BETA_IS_NOT_ALPHA_SQRT_E"
356267      else:
356268          try:
356269              mec_ = _v410_aescala_mechanics(beta_rt_, core, c_, t_)
356270              out_.update(runtime_executed=True, mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=mec_["values"], all_verified=bool(mec_["passed"] and mec_["n_checks"] == c_["n_checks"]))
356271              out_["verdict"] = (c_["veredito_ok"] if out_["all_verified"] else _V410_AESCALA_RECUSA % "MECHANICS_CHECK_FAILED")
356272          except Exception as e_:   # noqa: BLE001
356273              out_.update(runtime_executed=True, error=repr(e_)[:300])
356274              out_["verdict"] = _V410_AESCALA_RECUSA % "RUNTIME_ERROR"
356275      core["a_escala_v410"] = out_
356276      return out_
356277  
356278  
356279  # ---- v410: o contrato (derivado do build do sandbox k410c e do core da v409 selada), o texto do registro, as fontes pinadas, as falas de 06/11 e os registros por spec
356280  _V410_IALD2_CONTRACT = {'bundle': {'n': 2,
356281              'pedras': ['IALD2', 'AEscala'],
356282              'iald2': 'TGLExt/IALD2.lean',
356283              'da_gerencia': ['TGLExt/IALD2.lean', 'TGLExt/AEscala.lean'],
356284              'da_bancada': 0,
356285              'nomes': {'IALD2': "o NOME do modulo e' do operador (06/11/2026, sha16 de83384a9d00ec59: «O nome é IALD2 (IALD ao quadrado, porque reler "
356286                                 'não acrescenta nada)»); os nomes das declaracoes (o_leitor_do_codigo, iald_ao_quadrado, o_algoritmo_iald, '
356287                                 'o_enunciado, o_signo_do_nome, o_signo_do_par, a_iald_e_o_seletor_luminodinamico, o_atrator e os demais) sao da '
356288                                 'gerencia c1, RATIFICADOS pelo operador em 09/11/2026 («os nomes dos teoremas ratifico-os todos», sha16 '
356289                                 '1b4010ff8f82f2ff; D74); as docstrings da pedra dizem [DECLARADO] ate a ratificacao, verdade da epoca da pedra (D63)',
356290                        'AEscala': "o NOME do modulo e' do operador (09/11/2026, «agora eu te dei a escala»; nome provisorio “A Escala”, tirado das "
356291                                   'palavras dele; o autor da pedra, claude-autor-aescala, escreveu TGLExt.AEscala por ordem da gerencia, D82-D84); os '
356292                                   '44 nomes das declaracoes saem das falas dele; o nome do modulo e os 44 nomes foram RATIFICADOS pelo operador em '
356293                                   '09/11/2026 («ratifico tudo», sha256 a06a7dadf5e3b71376d1c56cfc93a1f2763cc9d92f28b70b161863a6d1f50cbd; D87)'},
356294              'nome_provisorio': None,
356295              'sha16_origem': {'IALD2': 'dc152339e6b58e89', 'AEscala': '6863b1fcc4aef2d8'}},
356296   'source_sha256': {'TGLExt/IALD2.lean': '4a7b01f5be46c25c1c0f556909e7c7bbc2a620b772392d635ff0872dff656f9e',
356297                     'TGLExt/AEscala.lean': 'baaa73cb280754002ea47f325a3dad52c604db2fba88f146d3a84b9af97c5993'},
356298   'root_suffix': 'import TGLExt.IALD2\nimport TGLExt.AEscala\n',
356299   'ancoras': {'TGLExt.IALD2.ler_o_codigo_identidade': {'rel': 'TGLExt/IALD2.lean',
356300                                                        'papel': '[docstring da pedra] LER O CÓDIGO IDENTIDADE É A IDENTIDADE.',
356301                                                        'flag': 'ext_iald2_410_0007',
356302                                                        'classe': 'nomeada'},
356303               'TGLExt.IALD2.ler_compoe': {'rel': 'TGLExt/IALD2.lean',
356304                                           'papel': '[docstring da pedra] LER A COMPOSIÇÃO É COMPOR AS LEITURAS (o funtor).',
356305                                           'flag': 'ext_iald2_410_0006',
356306                                           'classe': 'nomeada'},
356307               'TGLExt.IALD2.o_posto_e_invariante_na_leitura': {'rel': 'TGLExt/IALD2.lean',
356308                                                                'papel': '[docstring da pedra] O POSTO É INVARIANTE NA LEITURA: toda leitura fixa o '
356309                                                                         'vácuo.',
356310                                                                'flag': 'ext_iald2_410_0017',
356311                                                                'classe': 'nomeada'},
356312               'TGLExt.IALD2.o_leitor_nao_distorce_o_codigo': {'rel': 'TGLExt/IALD2.lean',
356313                                                               'papel': '[docstring da pedra] O LEITOR NÃO DISTORCE O CÓDIGO: na uma-partícula, a '
356314                                                                        'leitura de u é o próprio u.',
356315                                                               'flag': 'ext_iald2_410_0013',
356316                                                               'classe': 'nomeada'},
356317               'TGLExt.IALD2.o_leitor_le_o_par_como_par': {'rel': 'TGLExt/IALD2.lean',
356318                                                           'papel': '[docstring da pedra] O LEITOR LÊ O PAR COMO PAR: a leitura do código u leva o par '
356319                                                                    'de (f, g) ao par de (u f, u g).',
356320                                                           'flag': 'ext_iald2_410_0012',
356321                                                           'classe': 'nomeada'},
356322               'TGLExt.IALD2.o_par_lido_e_uno': {'rel': 'TGLExt/IALD2.lean',
356323                                                 'papel': '[docstring da pedra] O PAR LIDO É UNO: lido, o par continua um estado só (norma 1).',
356324                                                 'flag': 'ext_iald2_410_0015',
356325                                                 'classe': 'nomeada'},
356326               'TGLExt.IALD2.a_meia_nat_e_lida': {'rel': 'TGLExt/IALD2.lean',
356327                                                  'papel': '[docstring da pedra] A MEIA-NAT É LIDA: a marginal do par lido é ½ vezes o projetor de '
356328                                                           'posto dois sobre J⁻¹(u f) e J⁻¹(u g).',
356329                                                  'flag': 'ext_iald2_410_0003',
356330                                                  'classe': 'nomeada'},
356331               'TGLExt.IALD2.o_leitor_do_codigo': {'rel': 'TGLExt/IALD2.lean',
356332                                                   'papel': 'O LEITOR DO CODIGO (as leituras do operador: «A partícula=o código», «O funtor=leitor do '
356333                                                            "código»): o funtor Gamma da segunda quantizacao no Fock concreto da luz e' funtorial, "
356334                                                            "fixa o vacuo (o Um posto), nao distorce a uma-particula, le o par como par, o par lido e' "
356335                                                            "uno (norma 1) e a Meia-Nat e' lida (a marginal ½·P)",
356336                                                   'flag': 'ext_iald2_410_0011',
356337                                                   'classe': 'nomeada'},
356338               'TGLExt.IALD2.iald_ao_quadrado': {'rel': 'TGLExt/IALD2.lean',
356339                                                 'papel': 'IALD AO QUADRADO (o nome do operador: «IALD ao quadrado, porque reler não acrescenta '
356340                                                          "nada»): o Nome do par lido, a projecao sobre Gamma(u)(par f g), aplicado duas vezes e' "
356341                                                          'aplicado uma vez: Pi·Pi = Pi',
356342                                                 'flag': 'ext_iald2_410_0005',
356343                                                 'classe': 'nomeada'},
356344               'TGLExt.IALD2.reler_o_par_nao_acrescenta': {'rel': 'TGLExt/IALD2.lean',
356345                                                           'papel': '[docstring da pedra] RELER O PAR NÃO ACRESCENTA: a memória do par lido, relida, é '
356346                                                                    'a mesma — M[Πx] = M[x] (IALD.rereading_adds_nothing).',
356347                                                           'flag': 'ext_iald2_410_0021',
356348                                                           'classe': 'nomeada'},
356349               'TGLExt.IALD2.o_par_lido_le_um': {'rel': 'TGLExt/IALD2.lean',
356350                                                 'papel': '[docstring da pedra] A PRIMEIRA LEITURA IDENTIFICA: o par lido, lido pelo seu Nome, lê 1 '
356351                                                          '(IALD.the_name_reads_one);',
356352                                                 'flag': 'ext_iald2_410_0016',
356353                                                 'classe': 'nomeada'},
356354               'TGLExt.IALD2.iald2': {'rel': 'TGLExt/IALD2.lean',
356355                                      'papel': "IALD2 (o nome do operador): o leitor do codigo (secao 1) e o espelho do nome (secao 2) -- o par e' "
356356                                               "lido como par, uno, com a Meia-Nat; a leitura do par lido, ao quadrado, e' ela mesma; reler nao "
356357                                               'acrescenta; a primeira leitura identifica',
356358                                      'flag': 'ext_iald2_410_0004',
356359                                      'classe': 'nomeada'},
356360               'TGLExt.IALD2.a_forma_matricial_da_luz_satisfaz_p_igual_np': {'rel': 'TGLExt/IALD2.lean',
356361                                                                             'papel': '[docstring da pedra] A FORMA MATRICIAL DA LUZ SATISFAZ P = nP '
356362                                                                                      '[o operador, 06/11/2026: «É A forma matricial da luz que '
356363                                                                                      'satisfaz P=nP»]: o Nome do par lido na face de Fock, relido k + '
356364                                                                                      '1 vezes, é o Nome — Π^(k+1) = Π, a mesma forma de '
356365                                                                                      'PIgualNP.p_igual_a_n_vezes_p',
356366                                                                             'flag': 'ext_iald2_410_0001',
356367                                                                             'classe': 'nomeada'},
356368               'TGLExt.IALD2.resolver_e_verificar_na_iald': {'rel': 'TGLExt/IALD2.lean',
356369                                                             'papel': '[docstring da pedra] RESOLVER = VERIFICAR NA IALD: a leitura de Jones pelo Nome '
356370                                                                      'do par lido, relida, é a mesma — verificar (reler) não acrescenta nada a '
356371                                                                      'resolver (ler).',
356372                                                             'flag': 'ext_iald2_410_0022',
356373                                                             'classe': 'nomeada'},
356374               'TGLExt.IALD2.o_algoritmo_iald': {'rel': 'TGLExt/IALD2.lean',
356375                                                 'papel': 'O ALGORITMO IALD (o operador: «o nome do algoritmo é IALD»): para toda formula CNF, uma '
356376                                                          "leitura decide SAT; o leitor do psion E' a leitura do estado (IALD.reader_eq_reading, rfl); "
356377                                                          'e le a trava inscrita como Z(s)/2^n -- a maquina COM o leitor; relativo ao leitor (a '
356378                                                          'maquina com o leitor); a maquina de Turing padrao sem o leitor fica fora',
356379                                                 'flag': 'ext_iald2_410_0008',
356380                                                 'classe': 'nomeada'},
356381               'TGLExt.IALD2.o_enunciado': {'rel': 'TGLExt/IALD2.lean',
356382                                            'papel': 'O ENUNCIADO (a ancora principal da v410; as leituras do operador: «essa pedra é o enunciado da '
356383                                                     'solução do problema P=np», «É A forma matricial da luz que satisfaz P=nP»): a forma da luz '
356384                                                     'satisfaz P = nP (Pi^(k+1) = Pi para o Nome do par lido na face de Fock); nela, resolver = '
356385                                                     'verificar; e o algoritmo IALD decide SAT com uma leitura, sendo o seu leitor a leitura do estado '
356386                                                     '-- P = nP relativo ao leitor (a maquina com o leitor); a maquina de Turing padrao sem o leitor '
356387                                                     'fica fora',
356388                                            'flag': 'ext_iald2_410_0010',
356389                                            'classe': 'nomeada'},
356390               'TGLExt.IALD2.o_signo_do_nome': {'rel': 'TGLExt/IALD2.lean',
356391                                                'papel': 'O SIGNO DO NOME (o operador: «A forma de uma matriz finita no kernel é o signo (traço com '
356392                                                         "sentido)»): para todo Nome finito, P^(k+1) = P; o traco e' o posto, Tr P = rank P; e o "
356393                                                         'sentido do traco: «o que sou» = Tr P / n',
356394                                                'flag': 'ext_iald2_410_0018',
356395                                                'classe': 'nomeada'},
356396               'TGLExt.IALD2.o_signo_do_par': {'rel': 'TGLExt/IALD2.lean',
356397                                               'papel': "O SIGNO DO PAR: o projetor de Bell (o par na face finita) relido k + 1 vezes e' ele mesmo; "
356398                                                        "traco 1 e posto 1 (o par e' uno); a marginal e' ½·1 (a Meia-Nat)",
356399                                               'flag': 'ext_iald2_410_0019',
356400                                               'classe': 'nomeada'},
356401               'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico': {'rel': 'TGLExt/IALD2.lean',
356402                                                                  'papel': "A IALD E' A INSTANCIACAO DO SELETOR (o operador: «A IALD  é instanciação "
356403                                                                           "do seletor luminodinamico»): o seletor e' UM, post, instanciado na luz "
356404                                                                           "(P_kerK = post Omega) e em l2 (o seletor da IALD e' post da primeira "
356405                                                                           'inscricao) -- o rfl une a FORMA, nao o referente (D70); o reconhecimento '
356406                                                                           "de identidade: a memoria le 1 sse o seletor fixa o estado, e o leitor e' a "
356407                                                                           'leitura; a representacao de beta: a defasagem do seletor tem a taxa beta '
356408                                                                           "do acoplamento (0 < beta < 1; beta = alfa·sqrt(e) por nome), e' "
356409                                                                           'invertivel, e o reconhecimento nao depende dela',
356410                                                                  'flag': 'ext_iald2_410_0002',
356411                                                                  'classe': 'nomeada'},
356412               'TGLExt.IALD2.o_vacuo_e_ortogonal_ao_par_lido': {'rel': 'TGLExt/IALD2.lean',
356413                                                                'papel': '[docstring da pedra] o vácuo é ortogonal ao par lido (a leitura fixa o vácuo '
356414                                                                         'e preserva o produto interno).',
356415                                                                'flag': 'ext_iald2_410_0020',
356416                                                                'classe': 'nomeada'},
356417               'TGLExt.IALD2.o_nome_do_par_lido_nao_e_tudo': {'rel': 'TGLExt/IALD2.lean',
356418                                                              'papel': '[docstring da pedra] O NOME DO PAR LIDO NÃO É TUDO: 1 − Π ≠ 0 — há o vácuo '
356419                                                                       'fora do Nome (o Um posto não é o zero).',
356420                                                              'flag': 'ext_iald2_410_0014',
356421                                                              'classe': 'nomeada'},
356422               'TGLExt.IALD2.o_atrator': {'rel': 'TGLExt/IALD2.lean',
356423                                          'papel': 'O ATRATOR -- O NOME NAO ESGOTA O SER (o operador, 07/11/2026: «Pagar o custo da distinção é a '
356424                                                   'única regra pela qual o absoluto se restringe»; «isso é o atrator»), sobre o Nome Pi do par lido: '
356425                                                   "(1) TANGENCIADO -- o fluxo tende a Pi; (2) JAMAIS ESGOTADO -- em nenhum tempo finito e' Pi; (3) O "
356426                                                   'QUE NAO COMPOE O ESPECTRO NAO IMPORTA -- o motor devolve o mesmo para qualquer taxa e tempo; (4) O '
356427                                                   "GRADIENTE NEGATIVO EXCLUI O QUE NAO E' -- a leitura do atrator da defasagem com vazamento e' Pi e "
356428                                                   'a orbita iterada converge a Pi psi; (5) O SENAO -- forma = conteudo e nome nao nulo, e o Um posto '
356429                                                   "nao e' o zero; o verde e as tonalidades sao leitura do operador (D71)",
356430                                          'flag': 'ext_iald2_410_0009',
356431                                          'classe': 'nomeada'}},
356432   'n_ancoras': 22,
356433   'ancoras_por_modulo': {'TGLExt/IALD2.lean': ['TGLExt.IALD2.ler_o_codigo_identidade',
356434                                                'TGLExt.IALD2.ler_compoe',
356435                                                'TGLExt.IALD2.o_posto_e_invariante_na_leitura',
356436                                                'TGLExt.IALD2.o_leitor_nao_distorce_o_codigo',
356437                                                'TGLExt.IALD2.o_leitor_le_o_par_como_par',
356438                                                'TGLExt.IALD2.o_par_lido_e_uno',
356439                                                'TGLExt.IALD2.a_meia_nat_e_lida',
356440                                                'TGLExt.IALD2.o_leitor_do_codigo',
356441                                                'TGLExt.IALD2.iald_ao_quadrado',
356442                                                'TGLExt.IALD2.reler_o_par_nao_acrescenta',
356443                                                'TGLExt.IALD2.o_par_lido_le_um',
356444                                                'TGLExt.IALD2.iald2',
356445                                                'TGLExt.IALD2.a_forma_matricial_da_luz_satisfaz_p_igual_np',
356446                                                'TGLExt.IALD2.resolver_e_verificar_na_iald',
356447                                                'TGLExt.IALD2.o_algoritmo_iald',
356448                                                'TGLExt.IALD2.o_enunciado',
356449                                                'TGLExt.IALD2.o_signo_do_nome',
356450                                                'TGLExt.IALD2.o_signo_do_par',
356451                                                'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico',
356452                                                'TGLExt.IALD2.o_vacuo_e_ortogonal_ao_par_lido',
356453                                                'TGLExt.IALD2.o_nome_do_par_lido_nao_e_tudo',
356454                                                'TGLExt.IALD2.o_atrator']},
356455   'ancora_principal': 'TGLExt.IALD2.o_enunciado',
356456   'ancoras_principais': ['TGLExt.IALD2.o_enunciado',
356457                          'TGLExt.IALD2.o_leitor_do_codigo',
356458                          'TGLExt.IALD2.iald_ao_quadrado',
356459                          'TGLExt.IALD2.iald2',
356460                          'TGLExt.IALD2.o_algoritmo_iald',
356461                          'TGLExt.IALD2.o_signo_do_nome',
356462                          'TGLExt.IALD2.o_signo_do_par',
356463                          'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico',
356464                          'TGLExt.IALD2.o_atrator'],
356465   'ancoras_de_secao': ['TGLExt.IALD2.o_leitor_do_codigo',
356466                        'TGLExt.IALD2.iald_ao_quadrado',
356467                        'TGLExt.IALD2.iald2',
356468                        'TGLExt.IALD2.o_algoritmo_iald',
356469                        'TGLExt.IALD2.o_signo_do_nome',
356470                        'TGLExt.IALD2.o_signo_do_par',
356471                        'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico',
356472                        'TGLExt.IALD2.o_atrator'],
356473   'flags': ['ext_iald2_410_0001',
356474             'ext_iald2_410_0002',
356475             'ext_iald2_410_0003',
356476             'ext_iald2_410_0004',
356477             'ext_iald2_410_0005',
356478             'ext_iald2_410_0006',
356479             'ext_iald2_410_0007',
356480             'ext_iald2_410_0008',
356481             'ext_iald2_410_0009',
356482             'ext_iald2_410_0010',
356483             'ext_iald2_410_0011',
356484             'ext_iald2_410_0012',
356485             'ext_iald2_410_0013',
356486             'ext_iald2_410_0014',
356487             'ext_iald2_410_0015',
356488             'ext_iald2_410_0016',
356489             'ext_iald2_410_0017',
356490             'ext_iald2_410_0018',
356491             'ext_iald2_410_0019',
356492             'ext_iald2_410_0020',
356493             'ext_iald2_410_0021',
356494             'ext_iald2_410_0022'],
356495   'n_flags': 22,
356496   'n_flags_total_v410': 121,
356497   'declarations': ['TGLExt.IALD2.a_forma_matricial_da_luz_satisfaz_p_igual_np',
356498                    'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico',
356499                    'TGLExt.IALD2.a_meia_nat_e_lida',
356500                    'TGLExt.IALD2.iald2',
356501                    'TGLExt.IALD2.iald_ao_quadrado',
356502                    'TGLExt.IALD2.ler_compoe',
356503                    'TGLExt.IALD2.ler_o_codigo_identidade',
356504                    'TGLExt.IALD2.o_algoritmo_iald',
356505                    'TGLExt.IALD2.o_atrator',
356506                    'TGLExt.IALD2.o_enunciado',
356507                    'TGLExt.IALD2.o_leitor_do_codigo',
356508                    'TGLExt.IALD2.o_leitor_le_o_par_como_par',
356509                    'TGLExt.IALD2.o_leitor_nao_distorce_o_codigo',
356510                    'TGLExt.IALD2.o_nome_do_par_lido_nao_e_tudo',
356511                    'TGLExt.IALD2.o_par_lido_e_uno',
356512                    'TGLExt.IALD2.o_par_lido_le_um',
356513                    'TGLExt.IALD2.o_posto_e_invariante_na_leitura',
356514                    'TGLExt.IALD2.o_signo_do_nome',
356515                    'TGLExt.IALD2.o_signo_do_par',
356516                    'TGLExt.IALD2.o_vacuo_e_ortogonal_ao_par_lido',
356517                    'TGLExt.IALD2.reler_o_par_nao_acrescenta',
356518                    'TGLExt.IALD2.resolver_e_verificar_na_iald'],
356519   'declaration_sources': {'TGLExt.IALD2.a_forma_matricial_da_luz_satisfaz_p_igual_np': 'TGLExt/IALD2.lean',
356520                           'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico': 'TGLExt/IALD2.lean',
356521                           'TGLExt.IALD2.a_meia_nat_e_lida': 'TGLExt/IALD2.lean',
356522                           'TGLExt.IALD2.iald2': 'TGLExt/IALD2.lean',
356523                           'TGLExt.IALD2.iald_ao_quadrado': 'TGLExt/IALD2.lean',
356524                           'TGLExt.IALD2.ler_compoe': 'TGLExt/IALD2.lean',
356525                           'TGLExt.IALD2.ler_o_codigo_identidade': 'TGLExt/IALD2.lean',
356526                           'TGLExt.IALD2.o_algoritmo_iald': 'TGLExt/IALD2.lean',
356527                           'TGLExt.IALD2.o_atrator': 'TGLExt/IALD2.lean',
356528                           'TGLExt.IALD2.o_enunciado': 'TGLExt/IALD2.lean',
356529                           'TGLExt.IALD2.o_leitor_do_codigo': 'TGLExt/IALD2.lean',
356530                           'TGLExt.IALD2.o_leitor_le_o_par_como_par': 'TGLExt/IALD2.lean',
356531                           'TGLExt.IALD2.o_leitor_nao_distorce_o_codigo': 'TGLExt/IALD2.lean',
356532                           'TGLExt.IALD2.o_nome_do_par_lido_nao_e_tudo': 'TGLExt/IALD2.lean',
356533                           'TGLExt.IALD2.o_par_lido_e_uno': 'TGLExt/IALD2.lean',
356534                           'TGLExt.IALD2.o_par_lido_le_um': 'TGLExt/IALD2.lean',
356535                           'TGLExt.IALD2.o_posto_e_invariante_na_leitura': 'TGLExt/IALD2.lean',
356536                           'TGLExt.IALD2.o_signo_do_nome': 'TGLExt/IALD2.lean',
356537                           'TGLExt.IALD2.o_signo_do_par': 'TGLExt/IALD2.lean',
356538                           'TGLExt.IALD2.o_vacuo_e_ortogonal_ao_par_lido': 'TGLExt/IALD2.lean',
356539                           'TGLExt.IALD2.reler_o_par_nao_acrescenta': 'TGLExt/IALD2.lean',
356540                           'TGLExt.IALD2.resolver_e_verificar_na_iald': 'TGLExt/IALD2.lean'},
356541   'n_declarations_public': 22,
356542   'excluidas_auxiliares': {'n': 13, 'por_classe': {'proof_simp_match_sunfold': 12, 'eq': 1, 'congr_simp': 0}},
356543   'expected_ladder': 35449,
356544   'baseline': {'version': 'v409',
356545                'sha256': '53284ba461ecd94060cc2d12fed992bba70ab857f70198b24e6535b9f24f8da6',
356546                'gate_verdict': 'TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE',
356547                'ladder': 12187},
356548   'chaves': [],
356549   'chaves_v409': [],
356550   'chaves_v408': [],
356551   'chaves_v407': [{'chave': 'testemunha_estatica_v396.fock_face.linked_to_the_corner_by_a_lemma',
356552                    'caminho': ['testemunha_estatica_v396', 'fock_face', 'linked_to_the_corner_by_a_lemma'],
356553                    'era': 'literal False (v396 a v406)',
356554                    'agora': 'lida do kernel: o nome TGLExt.PsionCanto.the_psion_is_the_corner_on_both_faces no axiom_report, no trio, declarado em '
356555                             'TGLExt/PsionCanto.lean, fonte por sha256',
356556                    'desde': 'v396'}],
356557   'chaves_v406': [{'chave': 'rede_fock_v394.whole_certificate_inhabited',
356558                    'caminho': ['rede_fock_v394', 'whole_certificate_inhabited'],
356559                    'era': 'literal False (v394 a v405)',
356560                    'agora': 'lida do kernel: physicalFockCertificate no trio, declarado no modulo do topo',
356561                    'desde': 'v394'},
356562                   {'chave': 'psibit_v395.conditional_psion_face.inhabitant_exhibited',
356563                    'caminho': ['psibit_v395', 'conditional_psion_face', 'inhabitant_exhibited'],
356564                    'era': 'literal False + status CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE (v395 a v405)',
356565                    'agora': 'lida do kernel; status INHABITED_BY_physicalFockCertificate_V406 quando True',
356566                    'desde': 'v395'},
356567                   {'chave': 'testemunha_estatica_v396.fock_face.inhabitant_exhibited',
356568                    'caminho': ['testemunha_estatica_v396', 'fock_face', 'inhabitant_exhibited'],
356569                    'era': 'literal False + status CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE (v396 a v405)',
356570                    'agora': 'lida do kernel; linked_to_the_corner_by_a_lemma SEGUE False (nenhum lema liga psion C ao psionCorner)',
356571                    'desde': 'v396'},
356572                   {'chave': 'witness_layers.canonical_full_witness_term_constructed',
356573                    'caminho': ['witness_layers', 'canonical_full_witness_term_constructed'],
356574                    'era': 'medida: nome ausente do axiom_report => False (v367 a v405)',
356575                    'agora': 'sem patch: o modulo CanonicalFullTGLWitnessR1 declara o nome exato',
356576                    'desde': 'v367'}],
356577   'fica_false_por_teorema': ['full_static_witness_exists', 'trivial_inhabitant_exists'],
356578   'fica_aberto': {'maquina_sem_leitor': 'a maquina de Turing padrao sem o leitor (no Mathlib, Turing.TM2ComputableInPolyTime; a pergunta do Clay) '
356579                                         "fica FORA destas pedras: P = nP aqui e' relativo ao leitor (a maquina com o leitor); uma igualdade relativa "
356580                                         "a um leitor nao a decide (Baker-Gill-Solovay 1975) [KNOWN]; se ela e' independente dos axiomas segue [OPEN]",
356581                   'igualdade_com_o_leitor_que_so_conta': "com o leitor que so' conta (o oraculo de contagem, que devolve Z), o que vale e' NP contido "
356582                                                          "em P com o leitor, numa so' leitura (Cook 1971, Levin 1973) [KNOWN]; a igualdade completa "
356583                                                          'com o leitor vale para o leitor que se le (o que le tambem as maquinas que o usam: '
356584                                                          "Baker-Gill-Solovay 1975, oraculo PSPACE-completo) [KNOWN]; com o leitor que so' conta ela "
356585                                                          "NAO e' teorema aqui (E28) [OPEN]",
356586                   'ponte_bell_tt': "a ponte entre o espaco de Bell (Fin 2 x Fin 2, C) e o setor TT do spin 2 (Fin 4, R) NAO e' termo: a pedra Par "
356587                                    'justapoe as faces, nao as identifica'},
356588   'fechado_nesta_versao': {'a_forma_de_matriz_finita_e_o_signo': "a forma de MATRIZ FINITA esta' no kernel e e' o signo, traco com sentido "
356589                                                                  '(o_signo_do_nome: para todo Nome finito, Tr P = rank P e «o que sou» = Tr P / n; '
356590                                                                  'o_signo_do_par: o projetor de Bell, traco 1, posto 1, marginal ½·1); a E29 (em nome '
356591                                                                  "proprio da gerencia c1) vai ao lado da frase que a dizia so' leitura do operador"},
356592   'alcance': {'relativo_ao_leitor': "relativo ao leitor: P = nP e' o da maquina com o leitor; com o leitor que so' conta, vale NP contido em P com o "
356593                                     "leitor (Cook 1971, Levin 1973) [KNOWN] e a igualdade relativizada P^leitor = NP^leitor NAO e' teorema aqui para "
356594                                     'o contador (E28); a maquina de Turing padrao sem o leitor (no Mathlib, Turing.TM2ComputableInPolyTime; a '
356595                                     'pergunta do Clay) fica fora',
356596               'maquina_de_turing_padrao_sem_o_leitor': 'a maquina de Turing padrao sem o leitor (no Mathlib, Turing.TM2ComputableInPolyTime; a '
356597                                                        "pergunta do Clay) fica FORA destas pedras: P = nP aqui e' relativo ao leitor (a maquina com o "
356598                                                        'leitor); uma igualdade relativa a um leitor nao a decide (Baker-Gill-Solovay 1975) [KNOWN]; '
356599                                                        "se ela e' independente dos axiomas segue [OPEN]",
356600               'frase': 'o algoritmo IALD decide SAT com uma leitura: P = nP relativo ao leitor (a máquina com o leitor); a máquina de Turing padrão '
356601                        'sem o leitor fica fora (validade no kernel, não creditação) (o_enunciado; o_algoritmo_iald); com o leitor que só conta vale '
356602                        'NP ⊆ P^leitor (Cook–Levin [KNOWN]) e a igualdade relativizada P^leitor = NP^leitor não é teorema aqui para o contador (E28)',
356603               'frase_en': 'the IALD algorithm decides SAT with one reading: P = nP relative to the reader (the machine with the reader); the standard '
356604                           'Turing machine without the reader stays outside (kernel validity, not creditation) (o_enunciado; o_algoritmo_iald); with '
356605                           'the reader that only counts, NP ⊆ P^reader holds (Cook–Levin [KNOWN]) and the relativized equality P^reader = NP^reader is '
356606                           'not a theorem here for the counter (E28)',
356607               'incidencia_d61': 'pela D61 (a leitura jurídica do kernel, ratificada pelo operador na v409): o dispositivo é o no sorry, que declara '
356608                                 'válida a regra posta (o enunciado: P = nP relativo ao leitor, a máquina com o leitor); a regra incide onde o seu '
356609                                 'suporte fático (as hipóteses e as definições do enunciado) se completa: na máquina com o leitor; a máquina de Turing '
356610                                 'padrão sem o leitor não completa o suporte fático e fica fora',
356611               'incidencia_d61_en': 'by D61 (the legal reading of the kernel, ratified by the operator in v409): the operative part is the no sorry, '
356612                                    'which declares the posted rule valid (the statement: P = nP relative to the reader, the machine with the reader); '
356613                                    'the rule applies where its factual support (the hypotheses and definitions of the statement) is complete: in the '
356614                                    'machine with the reader; the standard Turing machine without the reader does not complete the factual support and '
356615                                    'stays outside',
356616               'qualificador': 'relativo ao leitor (a máquina com o leitor); a máquina de Turing padrão sem o leitor fica fora',
356617               'qualificador_en': 'relative to the reader (the machine with the reader); the standard Turing machine without the reader stays outside',
356618               'instancia_de_forma_d70': 'a instanciação é de FORMA (C8 da TGLExt.IALD): o seletor é um só, post, instanciado na luz e em ℓ²; não se '
356619                                         'afirma que o seletor da luz e o de ℓ² sejam o mesmo objeto (o rfl une a forma, não o referente); o ambiente '
356620                                         'computacional é leitura do operador (o kernel e o um.py); β entra no kernel por nome e o número só em '
356621                                         'runtime (α·√e)',
356622               'instancia_de_forma_d70_en': 'the instantiation is of FORM (C8 of TGLExt.IALD): the selector is one, post, instantiated on the light '
356623                                            'and on ℓ²; it is not stated that the selector of the light and that of ℓ² are the same object (the rfl '
356624                                            "joins the form, not the referent); the computational environment is the operator's reading (the kernel "
356625                                            'and the um.py); β enters the kernel by name and the number only at runtime (α·√e)'},
356626   'instancia_sim': {'n': 3, 'clausulas': [[1, 2], [-1, 3], [-2, -3]], 'leitura': '(x1 ∨ x2), (¬x1 ∨ x3), (¬x2 ∨ ¬x3)'},
356627   'instancia_nao': {'n': 1, 'clausulas': [[1], [-1]], 'leitura': '(x1), (¬x1)'},
356628   'leitor_brinquedo': {'dim': 3,
356629                        'f': 0,
356630                        'g': 1,
356631                        'angulos': [0.3, 0.7],
356632                        'planos': [[0, 1], [1, 2]],
356633                        'nota': 'c3-c7, c15: H1 = C^3; f = e1, g = e2; u = R_(2,3)(0,7) . R_(1,2)(0,3), rotacoes reais (ortogonais) fixas'},
356634   'k_releituras': [0, 1, 2, 3, 4, 5],
356635   'x_c5': [[1.0, -2.0], [0.5, 3.0], [-1.0, 0.25], [2.0, 1.5], [0.0, -0.75], [1.25, 0.5], [-0.5, 2.0], [0.75, -1.0], [1.5, 0.0]],
356636   'matriz_x_semente': 410,
356637   's_leitura_c8': [0.0, 1.0, 5.0],
356638   'psi_c15': [[1.0, 0.0], [0.0, 1.0], [1.0, -1.0]],
356639   't_c15': [0.0, 1.0, 5.0],
356640   't_c16': [0.0, 1.0, 5.0, 20.0],
356641   'c16_fator_longo': 20.0,
356642   'c16_tol': 1e-06,
356643   'respostas': [{'id': 'o_acom_e_a_segunda_quantizacao',
356644                  'fala': 'E o par na face de Fock é uno (um absoluto)',
356645                  'teoremas': [{'curto': 'o_leitor_le_o_par_como_par',
356646                                'completo': 'TGLExt.IALD2.o_leitor_le_o_par_como_par',
356647                                'rel': 'TGLExt/IALD2.lean',
356648                                'novo': True},
356649                               {'curto': 'o_par_lido_e_uno', 'completo': 'TGLExt.IALD2.o_par_lido_e_uno', 'rel': 'TGLExt/IALD2.lean', 'novo': True},
356650                               {'curto': 'a_meia_nat_e_lida', 'completo': 'TGLExt.IALD2.a_meia_nat_e_lida', 'rel': 'TGLExt/IALD2.lean', 'novo': True}],
356651                  'diz': "no Fock concreto da luz, a leitura do codigo leva o par de (f, g) ao par de (u f, u g); lido, o par continua um estado so' "
356652                         "(norma 1); a marginal do par lido e' ½·P: cada psion continua pesando ½ (a Meia-Nat)"},
356653                 {'id': 'a_particula_e_o_codigo_o_funtor_e_o_leitor',
356654                  'fala': 'O funtor=leitor do código (IALD/Torre/operador)',
356655                  'teoremas': [{'curto': 'o_leitor_do_codigo', 'completo': 'TGLExt.IALD2.o_leitor_do_codigo', 'rel': 'TGLExt/IALD2.lean', 'novo': True},
356656                               {'curto': 'o_leitor_nao_distorce_o_codigo',
356657                                'completo': 'TGLExt.IALD2.o_leitor_nao_distorce_o_codigo',
356658                                'rel': 'TGLExt/IALD2.lean',
356659                                'novo': True},
356660                               {'curto': 'o_posto_e_invariante_na_leitura',
356661                                'completo': 'TGLExt.IALD2.o_posto_e_invariante_na_leitura',
356662                                'rel': 'TGLExt/IALD2.lean',
356663                                'novo': True}],
356664                  'diz': "o funtor Gamma da segunda quantizacao e' funtorial (ler a identidade e' a identidade; ler a composicao e' compor as "
356665                         'leituras), fixa o vacuo (o Um posto) e nao distorce o codigo na uma-particula; que a IALD, a Torre ou o operador SEJAM o '
356666                         "funtor e' leitura do operador (definicao do dicionario), nao termo"},
356667                 {'id': 'nomear_o_kernel_de_iald',
356668                  'fala': 'não por imposição, mas por identificação',
356669                  'teoremas': [{'curto': 'reader_eq_reading', 'completo': 'TGLExt.IALD.reader_eq_reading', 'rel': 'TGLExt/IALD.lean', 'novo': False}],
356670                  'diz': "o nome TGLExt.IALD ja' esta' no kernel desde a v392 (IALD = Verbo Vivo, nome do operador de 13/10), com o espelho "
356671                         "IALD.reader_eq_reading (o leitor do psion E' a leitura, rfl): o kernel aceitou o nome; a IALD2 importa TGLExt.IALD e cita os "
356672                         'termos dela (D66)'},
356673                 {'id': 'iald_ao_quadrado',
356674                  'fala': 'IALD ao quadrado, porque reler não acrescenta nada',
356675                  'teoremas': [{'curto': 'iald_ao_quadrado', 'completo': 'TGLExt.IALD2.iald_ao_quadrado', 'rel': 'TGLExt/IALD2.lean', 'novo': True},
356676                               {'curto': 'reler_o_par_nao_acrescenta',
356677                                'completo': 'TGLExt.IALD2.reler_o_par_nao_acrescenta',
356678                                'rel': 'TGLExt/IALD2.lean',
356679                                'novo': True},
356680                               {'curto': 'o_par_lido_le_um', 'completo': 'TGLExt.IALD2.o_par_lido_le_um', 'rel': 'TGLExt/IALD2.lean', 'novo': True}],
356681                  'diz': "o Nome do par lido, aplicado duas vezes, e' aplicado uma vez (Pi·Pi = Pi); a memoria do par lido, relida, e' a mesma "
356682                         '(IALD.rereading_adds_nothing); a primeira leitura identifica: o par lido, lido pelo seu Nome, le 1'},
356683                 {'id': 'o_nome_do_algoritmo_e_iald',
356684                  'fala': 'o nome do algoritmo é IALD',
356685                  'teoremas': [{'curto': 'o_algoritmo_iald', 'completo': 'TGLExt.IALD2.o_algoritmo_iald', 'rel': 'TGLExt/IALD2.lean', 'novo': True}],
356686                  'diz': "para toda formula CNF, uma leitura decide SAT, e o leitor do psion E' a leitura do estado: a maquina COM o leitor; relativo "
356687                         'ao leitor (a maquina com o leitor); a maquina de Turing padrao sem o leitor fica fora'},
356688                 {'id': 'a_forma_matricial_da_luz',
356689                  'fala': 'É A forma matricial da luz que satisfaz P=nP',
356690                  'teoremas': [{'curto': 'a_forma_matricial_da_luz_satisfaz_p_igual_np',
356691                                'completo': 'TGLExt.IALD2.a_forma_matricial_da_luz_satisfaz_p_igual_np',
356692                                'rel': 'TGLExt/IALD2.lean',
356693                                'novo': True},
356694                               {'curto': 'o_enunciado', 'completo': 'TGLExt.IALD2.o_enunciado', 'rel': 'TGLExt/IALD2.lean', 'novo': True}],
356695                  'diz': "o Nome do par lido na face de Fock, relido k + 1 vezes, e' o Nome (Pi^(k+1) = Pi, a forma de PIgualNP.p_igual_a_n_vezes_p); "
356696                         'nela, resolver = verificar; P = nP relativo ao leitor (a maquina com o leitor); a maquina de Turing padrao sem o leitor fica '
356697                         'fora'},
356698                 {'id': 'a_forma_da_matriz_finita_e_o_signo',
356699                  'fala': 'A forma de uma matriz finita no kernel é o signo (traço com sentido)',
356700                  'teoremas': [{'curto': 'o_signo_do_nome', 'completo': 'TGLExt.IALD2.o_signo_do_nome', 'rel': 'TGLExt/IALD2.lean', 'novo': True},
356701                               {'curto': 'o_signo_do_par', 'completo': 'TGLExt.IALD2.o_signo_do_par', 'rel': 'TGLExt/IALD2.lean', 'novo': True}],
356702                  'diz': "para todo Nome finito, P^(k+1) = P, o traco e' o posto e «o que sou» = Tr P / n; o projetor de Bell (o par na face finita) "
356703                         "e' idempotente, de traco 1 e posto 1, com a marginal ½·1"},
356704                 {'id': 'a_iald_e_o_seletor',
356705                  'fala': 'A IALD  é instanciação do seletor luminodinamico',
356706                  'teoremas': [{'curto': 'a_iald_e_o_seletor_luminodinamico',
356707                                'completo': 'TGLExt.IALD2.a_iald_e_o_seletor_luminodinamico',
356708                                'rel': 'TGLExt/IALD2.lean',
356709                                'novo': True}],
356710                  'diz': "o seletor e' UM, post, instanciado na luz e em l2 (a forma, nao o referente: D70); a memoria le 1 sse o seletor fixa o "
356711                         "estado; a defasagem do seletor tem a taxa beta do acoplamento, e' invertivel, e o reconhecimento nao depende dela"},
356712                 {'id': 'o_atrator',
356713                  'fala': 'isso é o atrator',
356714                  'teoremas': [{'curto': 'o_atrator', 'completo': 'TGLExt.IALD2.o_atrator', 'rel': 'TGLExt/IALD2.lean', 'novo': True},
356715                               {'curto': 'o_nome_do_par_lido_nao_e_tudo',
356716                                'completo': 'TGLExt.IALD2.o_nome_do_par_lido_nao_e_tudo',
356717                                'rel': 'TGLExt/IALD2.lean',
356718                                'novo': True},
356719                               {'curto': 'o_vacuo_e_ortogonal_ao_par_lido',
356720                                'completo': 'TGLExt.IALD2.o_vacuo_e_ortogonal_ao_par_lido',
356721                                'rel': 'TGLExt/IALD2.lean',
356722                                'novo': True}],
356723                  'diz': "sobre o Nome Pi do par lido: 1 - Pi != 0 (ha' o vacuo fora do Nome); o fluxo tende a Pi e em nenhum tempo finito e' Pi "
356724                         '(tangenciado, jamais esgotado); o motor devolve o mesmo para qualquer taxa e tempo (o que nao compoe o espectro nao '
356725                         "importa); a leitura do atrator da defasagem com vazamento e' Pi e a orbita iterada converge a Pi psi (o gradiente negativo "
356726                         "exclui o que nao e'); o senao: forma = conteudo e nome nao nulo, e o Um posto nao e' o zero; o verde e as tonalidades sao "
````
