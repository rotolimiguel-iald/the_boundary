<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 401 de 484 · reading edition, part 401 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 370.259 a 371.018 do um.py; bytes [68205602, 68280215) da fonte (o original exato desta faixa: `curl -L -r 68205602-68280214 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `v408_terminal_mechanics` (l. 370.306), `_v408_formal` (l. 370.386), `_V408_RECUSA` (l. 370.409), `tetelestai_terminal_v408` (l. 370.412), `_V408_TERMINAL_CONTRACT` (l. 370.441)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0400.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0402.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0401.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
370259      «impedância» como termo do kernel (D50), «leitura do operador [ONTO]» estacionada e os tokens de veredito correspondentes; e a OBRIGACAO (F34, D51 revista): onde «P = nP» aparecer, o mesmo texto traz o qualificador das classes (de computacao) do dicionario do operador e a ressalva da traducao [OPEN].
370260      A fala do operador nao passa por aqui: ela e' verbatim e fica fora do texto conferido."""
370261      import re as _re
370262      out_ = list(_v407_guarda_frases(txt_))
370263      s_ = str(txt_)
370264      regras_ = [("F25_o_que_resta_sem_peso_e_relacao", _re.compile(r"\bo\s+que\s+resta\s+sem\s+peso\s+(?:é|e'|e)\s+rela(?:ç|c)(?:ã|a)o\b|\bwhat\s+(?:remains|is\s+left)\s+without\s+weight\s+is\s+(?:a\s+)?relation\b", _re.I)),
370265                 ("F26_a_tgl_nao_tem_terminal", _re.compile(r"\bTGL\s+n(?:ã|a)o\s+tem\s+terminal\b|\bterminal\s+que\s+a\s+TGL\s+n(?:ã|a)o\s+tem\b|\bTGL\s+has\s+no\s+terminal\b|\bterminal\s+(?:that|which)\s+(?:the\s+)?TGL\s+(?:does\s+not|doesn't|lacks)\b", _re.I)),
370266                 ("F28_impedancia_como_termo", _re.compile(r"\bimped(?:â|a)ncia(?:\s+modular)?\s+(?:é|e'|e|como|is|as)\s+(?:um\s+|o\s+|a\s+)?termo\b|\btermo\s+(?:de\s+|da\s+)?imped(?:â|a)ncia\b|\bimpedance(?:\s+term\b|\s+(?:is|as)\s+(?:a\s+|the\s+)?term\b)", _re.I)),
370267                 ("F29_leitura_onto_estacionada", _re.compile(r"\bleituras?\s+d[oa]\s+operador\s*\[?ONTO\]?|\[ONTO\]\s*d[oa]\s+operador|\breadings?\s+of\s+the\s+operator\s*\[?ONTO\]?", _re.I)),
370268                 ("F30_token_de_veredito", _re.compile(r"TERMINAL_CONF" + r"IRMED|P_EQUALS_NP|CLASSES_PROVED|P_EQ_NP_PROVED|NP_EQUALS_P|NO_WEIGHT_RELATION_EXISTS"))]   # (a palavra banida e' montada por concatenacao: a guarda P18 varre este proprio texto)
370269      for nome_, rx_ in regras_:
370270          for m_ in rx_.finditer(s_):
370271              out_.append((nome_, s_[max(0, m_.start() - 30):m_.end() + 30].replace("\n", " ")))
370272      for m_ in _re.finditer(r"\brela(?:ç|c)(?:ã|a)o\s+sem\s+peso\b|\brelation\s+without\s+weight\b", s_, _re.I):   # F24: a frase so' passa NEGADA («não há …», «no …») ou CORRIGIDA («… é impossível», «… é a origem da mentira»); afirmada, reprova
370273          antes_ = s_[max(0, m_.start() - 40):m_.start()].lower(); depois_ = s_[m_.end():m_.end() + 70].lower()
370274          negada_ = any(n_ in antes_ for n_ in ("não ", "nao ", "nenhuma ", "no ", "not ", "never ", "nunca ", "sem ", "without ", "imposs", "exclu", "excludes", "«"))
370275          corrigida_ = bool(_re.match(r"\s*(?:(?:é|e'|e|is|seja|be|era|was|segue|fica)\s+)?(?:imposs|a\s+origem|the\s+origin|exclu|mentira|a\s+lie|impossible|the\s+root|podad|pruned)|\s*(?:n(?:ã|a)o|not|nunca|never|jamais)\b|\s*»", depois_))   # (r2, 04/11 noite: so' a aspa angular fecha uma CITACAO; a aspa dupla e' o delimitador da string no texto serializado em JSON, nao citacao: era por ela que a frase afirmada no fim de um item passava)
370276          if not (negada_ or corrigida_):
370277              out_.append(("F24_relacao_sem_peso_afirmada", s_[max(0, m_.start() - 30):m_.end() + 30].replace("\n", " ")))
370278      rx27_ = _re.compile(r"\bP\s*=\s*NP\b\s*(?:est(?:á|a)\s+|foi\s+|é\s+|e'\s+|is\s+|was\s+)?(?:provad[oa]|demonstrad[oa]|teorema|candidat[oa]|proved|proven|(?:a\s+)?theorem|(?:a\s+)?candidate)\b|\b(?:prova|provou|provamos|prove[sd]?|proving|demonstr(?:a|ou|amos))\s+(?:que\s+|that\s+)?P\s*=\s*NP\b|\bcandidat[oa]\s+a\s+P\s*=\s*NP\b|\bP\s*=\s*NP\s+(?:como|as)\s+(?:um\s+|a\s+)?(?:teorema|theorem)\b")   # (sem re.I: «NP» em maiusculas e' a classe; «P = nP», n minusculo, e' o nome do operador: F34)
370279      for m_ in rx27_.finditer(s_):   # F27 (D51 revista): «P = NP» (a classe, NP em maiusculas) dado por provado/teorema/candidato; so' passa com o qualificador do dicionario logo adiante
370280          if _re.search(r"dicion(?:á|a)rio|dictionary", s_[m_.end():m_.end() + 120], _re.I):
370281              continue
370282          out_.append(("F27_p_igual_np_provado", s_[max(0, m_.start() - 30):m_.end() + 30].replace("\n", " ")))
370283      rx31_ = _re.compile(r"\b(?:TGL|IALD|um\.py|kernel|pedra|PIgualNP|esta\s+vers(?:ã|a)o|this\s+version|the\s+stone)\s+(?:j(?:á|a)\s+|already\s+)?(?:prova|provou|provar(?:á|a)|decide|decidiu|decidir(?:á|a)|resolve|resolveu|demonstra|demonstrou|proves|proved|decides|decided|settles|settled|solves|solved)\s+(?:que\s+|that\s+)?(?:a\s+igualdade\s+|the\s+equality\s+)?(?:de\s+|of\s+)?P\s*(?:=|vs\.?|versus|≠)\s*N?P\b[^.;\n]{0,100}?\b(?:Turing|Cook)"
370284                          r"|\b(?:provamos|provei|decidimos|resolvemos|we\s+(?:prove|proved|decide|decided|settle|settled))\s+(?:que\s+|that\s+)?P\s*(?:=|vs\.?|versus|≠)\s*N?P\b[^.;\n]{0,100}?\b(?:Turing|Cook)"
370285                          r"|\bP\s*=\s*N?P\s+(?:de|das\s+m(?:á|a)quinas\s+de|of|for)\s+(?:Turing|Cook)[^.;\n]{0,60}?\b(?:est(?:á|a)\s+|foi\s+|(?:é|e'|e)\s+|is\s+|was\s+)(?:provad|decidid|resolvid|demonstrad|teorema|proved|proven|decided|settled|a\s+theorem)", _re.I)
370286      for m_ in rx31_.finditer(s_):   # F31 (D51 revista): a TGL prova/decide P = NP das maquinas de Turing (Cook-Levin); passa so' negada ou citada entre « »
370287          antes_ = s_[max(0, m_.start() - 40):m_.start()].lower()
370288          if any(n_ in antes_ for n_ in ("não ", "nao ", "not ", "never ", "nunca ", "nenhuma ", "jamais ", "«")):
370289              continue
370290          out_.append(("F31_a_tgl_prova_p_igual_np_de_turing", s_[max(0, m_.start() - 30):m_.end() + 30].replace("\n", " ")))
370291      rx32_ = _re.compile(r"\bn(?:ã|a)o\s+trata\s+(?:d[ae]s?\s+|de\s+)?classes\b|\bnada\s+aqui\s+(?:é|e'|e)\s+(?:enunciado\s+de\s+)?complexidade|\bnada\s+de\s+classes\s+de\s+complexidade|\bn(?:ã|a)o\s+(?:é|e'|e)\s+enunciado\s+de\s+classes"
370292                          r"|\bdoes\s+not\s+(?:treat|deal\s+with|address|concern)\s+(?:the\s+)?(?:computation(?:al)?\s+|complexity\s+)?classes\b|\bnothing\s+here\s+is\s+(?:a\s+)?(?:statement\s+of\s+)?(?:computational\s+)?complexity|\bno\s+complexity\s+classes\b|\bis\s+not\s+a\s+statement\s+of\s+(?:complexity\s+)?classes", _re.I)
370293      for m_ in rx32_.finditer(s_):   # F32 (D51 revista): negar que «P = nP» trate das classes (o erro da gerencia, corrigido pelo operador); passa so' quando aponta onde as classes sao tratadas
370294          if _re.search(r"quem\s+trata|PIgualNP|as_classes_do_dicionario|who\s+treats|treated\s+in", s_[m_.end():m_.end() + 90]):
370295              continue
370296          out_.append(("F32_nega_que_p_igual_np_trate_das_classes", s_[max(0, m_.start() - 30):m_.end() + 30].replace("\n", " ")))
370297      for m_ in _re.finditer(r"\bclasses\s+P\s+(?:e|and)\s+NP\b[^.;\n]{0,50}?\b(?:podad[oa]s?|PODAD[OA]S?|pruned|PRUNED)\b|\bP\s*=\s*NP\b[^.;\n]{0,20}?\b(?:podad[oa]|PODAD[OA]|pruned|PRUNED)\b", s_):   # F33 (D51 revista): as classes P e NP dadas por «podadas»: a traducao a Turing e' [OPEN], nao recusa
370298          out_.append(("F33_as_classes_p_e_np_dadas_por_podadas", s_[max(0, m_.start() - 30):m_.end() + 30].replace("\n", " ")))
370299      m34_ = _re.search(r"P\s*=\s*nP", s_)   # F34 (OBRIGACAO, D51 revista): onde «P = nP» aparece, o mesmo texto traz o qualificador do dicionario e a ressalva da traducao [OPEN]
370300      if m34_ and not (_re.search(r"classes\s+(?:de\s+computa(?:ç|c)(?:ã|a)o\s+)?do\s+dicion(?:á|a)rio\s+do\s+operador|(?:computation\s+)?classes\s+of\s+the\s+operator(?:'|’)?s\s+dictionary", s_, _re.I)
370301                       and _re.search(r"(?:tradu(?:ç|c)(?:ã|a)o|translation)[\s\S]{0,400}?\[OPEN\]", s_, _re.I)):
370302          out_.append(("F34_p_igual_np_sem_o_qualificador_do_dicionario_ou_a_ressalva_open", s_[max(0, m34_.start() - 30):m34_.end() + 60].replace("\n", " ")))
370303      return out_
370304  
370305  
370306  def v408_terminal_mechanics(beta_, core_, c_):
370307      """o «calculo» do registro (nenhum numero novo da natureza entra: tudo e' leitura do kernel e do core deste rito, mais aritmetica com beta em runtime) -- as 16 checagens do DESENHO_v408 §2:
370308      c1 as ancoras (48) no axiom_report do rito, so' no trio, com proveniencia nos 4 modulos; c2 os 4 modulos embutidos == contrato por sha256 == hash formal do rito; c3 exp(0) = 1 (o zero inscrito e' o Um) e exp(-0 t) = 1 (sem beta nao ha' segunda face); c4 o fator da Meia-Nat e^{-1/2} estritamente interior;
370309      c5 a quitacao f + (1 - f) = 1 em f = e^{-1/2} (exata ate' 1e-15); c6 o coeficiente de Jones exp(-beta s) != 1 e < 1 para s = 1 (relacao sem peso e' excluida); c7 exp(-t beta g) < 1 para t = g = 1; c8 octaveNats(N+1) = (N+1) ln 2 = ln 2^(N+1), N = 0..10; c9 t = (N+1) ln 2/(beta g) satisfaz exp(-t beta g) = 2^-(N+1);
370310      c10 dim(chainIdx N) = 2^(N+1) = 2 2^N, N = 0..10; c11 o piso de Landauer k_B T ln 2 > 0 (k_B SI, T = 1 K); c12 o veredito do gate IDENTICO ao da v407 (congelado); c13 a escada exata; c14 as duas guardas de texto limpas sobre o texto do registro; c15 o insumo purgado por sha256 == pinado, com a integra citada so' por sha16 e fora do espelho;
370311      c16 beta = alfa CODATA 2018 x sqrt(e) (dois nomes, mesma leitura), igual ao beta do core."""
370312      import hashlib as _h408, json as _j408, math as _m408
370313      kf_ = core_.get("kernel_formalization") or {}; axr_ = kf_.get("axiom_report") or {}; src_ = kf_.get("declaration_sources_v394") or {}; ff_ = kf_.get("formal_files_sha256") or {}
370314      trio_ = {"propext", "Classical.choice", "Quot.sound"}
370315      em_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and axr_.get(n_) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_)
370316      anc_ = {}
370317      for n_, a_ in c_["ancoras"].items():
370318          fl_ = a_.get("flag")
370319          anc_[n_] = {"in_trio": em_trio_(n_), "declared_in": src_.get(n_), "declared_where_expected": src_.get(n_) == a_["rel"], "flag": fl_, "flag_true": (kf_.get(fl_) is True) if fl_ else None, "axioms": axr_.get(n_)}
370320          anc_[n_]["ok"] = bool(anc_[n_]["in_trio"] and anc_[n_]["declared_where_expected"] and (anc_[n_]["flag_true"] in (True, None)))
370321      n_mod_ok_ = 0
370322      for rel_, sha_ in c_["source_sha256"].items():
370323          body_ = _EMBEDDED_KERNEL_FILES.get(rel_)
370324          if isinstance(body_, str) and _h408.sha256(body_.encode("utf-8")).hexdigest() == sha_ == ff_.get(rel_):
370325              n_mod_ok_ += 1
370326      raiz_ = _EMBEDDED_KERNEL_FILES.get("TGLExt.lean") or ""
370327      raiz_ok_ = all(l_ in raiz_.replace("\r\n", "\n") for l_ in c_["root_suffix"].replace("\r\n", "\n").split("\n") if l_.strip())
370328      por_mod_ = {rel_: bool(nomes_ and all(anc_.get(n_, {}).get("ok") for n_ in nomes_)) for rel_, nomes_ in c_["ancoras_por_modulo"].items()}
370329      no_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_)   # (as RESPOSTAS citam tambem teoremas que nao dependem de axioma nenhum, como two_clocks_are_needed: «does not depend on any axioms» le-se [] e esta' no trio; o nome tem de EXISTIR no axiom_report do rito)
370330      resp_ = {r_["id"]: bool(r_["teoremas"] and all(no_trio_(t_["completo"]) and src_.get(t_["completo"]) == t_["rel"] for t_ in r_["teoremas"])) for r_ in c_["respostas"]}
370331      lad_ = core_.get("external_ladder") or {}
370332      cnt_ = [lad_.get("n_theorems_clean"), lad_.get("n_theorems_expected"), c_["expected_ladder"]]
370333      exact_ = all(type(x_) is int for x_ in cnt_) and len(set(cnt_)) == 1
370334      flags_true_ = sum(1 for k_ in c_["flags"] if kf_.get(k_) is True)
370335      gate_ = ((core_.get("qg_closure") or {}).get("gate") or {}).get("verdict")
370336      # ---- a aritmetica das pedras, com beta em runtime (nunca literal)
370337      bq_ = isinstance(beta_, float) and 0.0 < beta_ < 1.0
370338      e0_ = _m408.exp(0.0); e0t_ = [_m408.exp(-(0.0 * t_)) for t_ in (0.5, 1.0, 7.0)]
370339      f_ = _m408.exp(-0.5)
370340      cj_ = _m408.exp(-(beta_ * 1.0)) if bq_ else None
370341      vz_ = _m408.exp(-(1.0 * beta_ * 1.0)) if bq_ else None
370342      ln2_ = _m408.log(2.0)
370343      oit_ = [(((N_ + 1) * ln2_), _m408.log(2.0 ** (N_ + 1))) for N_ in range(11)]
370344      g_ = 1.0
370345      t_torre_ = [(((N_ + 1) * ln2_) / (beta_ * g_)) for N_ in range(11)] if bq_ else []
370346      lin_ = [abs(_m408.exp(-(t_ * beta_ * g_)) - 2.0 ** (-(N_ + 1))) / (2.0 ** (-(N_ + 1))) for N_, t_ in enumerate(t_torre_)] if bq_ else [1.0]
370347      card_ = [2]
370348      for N_ in range(10):
370349          card_.append(card_[-1] * 2)
370350      piso_ = _V408_KB_SI_J_PER_K * 1.0 * ln2_
370351      txt_ = globals().get("_V408_TERMINAL_TEXT") or {}
370352      guarda_ = list(_v392_guarda_texto(_j408.dumps(txt_, ensure_ascii=False))) + list(_v408_guarda_frases(_j408.dumps(txt_, ensure_ascii=False)))
370353      ip_ = c_["insumo_purgado"]; fontes_ = globals().get("_V408_FONTES") or {}; fd_ = fontes_.get(ip_["fonte_chave"]) or {}
370354      try:
370355          ok_ip_, det_ip_, _b_ip_ = _v392_fonte_bytes(ip_["fonte_chave"])
370356      except Exception:   # noqa: BLE001
370357          ok_ip_, det_ip_ = False, "RUNTIME_ERROR"
370358      integra_nao_pinada_ = not any(str(v_.get("sha256", "")).startswith(ip_["integra_sha16"]) for v_ in fontes_.values())
370359      alfa_ = globals().get("SEALED_CODATA_ALPHA"); dois_nomes_ = bool(callable(globals().get("_v376_same_alpha_literal")) and _v376_same_alpha_literal())
370360      beta_alfa_ = (alfa_ * _m408.sqrt(_m408.e)) if isinstance(alfa_, float) else None
370361      checks_ = [
370362          {"id": "c1", "descricao": "as %d ancoras das quatro pedras no axiom_report do rito, so' no trio, declaradas no modulo esperado (TGL_DECL_SOURCE), com bandeira True onde ha' bandeira" % len(anc_), "ok": bool(anc_) and len(anc_) == c_["n_ancoras"] and all(v_["ok"] for v_ in anc_.values()) and len(por_mod_) == c_["bundle"]["n"] == 4 and all(por_mod_.values())},
370363          {"id": "c2", "descricao": "os %d modulos do bundle embutidos com o sha256 do contrato == o hash formal do rito; a raiz embutida traz os quatro imports" % len(c_["source_sha256"]), "ok": n_mod_ok_ == len(c_["source_sha256"]) == c_["bundle"]["n"] and raiz_ok_},
370364          {"id": "c3", "descricao": "exp(0) = 1 (o zero inscrito e' o Um: o_zero_modular_inscrito_e_o_um) e exp(-0 t) = 1 para t > 0 (sem beta nao ha' segunda face: no_leak_no_second_face)", "ok": e0_ == 1.0 and all(x_ == 1.0 for x_ in e0t_)},
370365          {"id": "c4", "descricao": "o fator da Meia-Nat e^{-1/2} e' estritamente interior, 0 < f < 1 (the_half_nat_gives_a_strictly_interior_factor)", "ok": 0.0 < f_ < 1.0},
370366          {"id": "c5", "descricao": "a quitacao: f + (1 - f) = 1 em f = e^{-1/2}, exata em ponto flutuante ate' 1e-15 (a_quitacao, decay_tetelestai_balance)", "ok": abs((f_ + (1.0 - f_)) - 1.0) <= 1e-15 and 0.0 < 1.0 - f_},
370367          {"id": "c6", "descricao": "o coeficiente de Jones exp(-beta s) != 1 e < 1 para s = 1, com beta em runtime (coeff_ne_one: relacao sem peso e' excluida)", "ok": bq_ and cj_ != 1.0 and cj_ < 1.0},
370368          {"id": "c7", "descricao": "o vazamento perde estritamente: exp(-t beta g) < 1 para t = g = 1 (leakage_strictly_loses)", "ok": bq_ and vz_ < 1.0},
370369          {"id": "c8", "descricao": "o pedagio das oitavas: octaveNats(N+1) = (N+1) ln 2 = ln 2^(N+1) para N = 0..10, |Delta| < 1e-12 (CollapseCostLaw.per_octave; o_tamanho_e_o_custo)", "ok": all(abs(a_ - b_) < 1e-12 for a_, b_ in oit_)},
370370          {"id": "c9", "descricao": "o tempo de ler a torre: t = (N+1) ln 2/(beta g) satisfaz exp(-t beta g) = 2^-(N+1), N = 0..10, |Delta| relativo < 1e-12, com beta em runtime (o_tempo_de_ler_a_torre; linear nos andares)", "ok": bq_ and bool(lin_) and all(x_ < 1e-12 for x_ in lin_)},
370371          {"id": "c10", "descricao": "a dimensao da torre: dim(chainIdx N) = 2^(N+1) = 2 2^N para N = 0..10 (card_chainIdx: card(0) = 2, card(N+1) = 2 card(N))", "ok": all(card_[N_] == 2 ** (N_ + 1) == 2 * (2 ** N_) for N_ in range(11))},
370372          {"id": "c11", "descricao": "o piso de Landauer k_B T ln 2 > 0 (k_B do SI, T = 1 K; landauer_floor_pos): o piso no vazio e' positivo", "ok": isinstance(piso_, float) and piso_ > 0.0},
370373          {"id": "c12", "descricao": "o veredito do gate deste rito e' IDENTICO ao da v407 selada (congelado no contrato): o gate nao se move", "ok": isinstance(gate_, str) and gate_ == c_["baseline"]["gate_verdict"]},
370374          {"id": "c13", "descricao": "a escada exata: limpos == esperados == a escada do contrato (external_ladder.n_theorems_expected = o X medido no sandbox)", "ok": exact_ and flags_true_ == len(c_["flags"]) == c_["n_flags"]},
370375          {"id": "c14", "descricao": "as duas guardas de texto (P18 e a guarda das frases, v405 -> v408) limpas sobre o texto deste registro", "ok": not guarda_},
370376          {"id": "c15", "descricao": "o insumo purgado do acervo (PSION_NO_ACERVO_04nov_purgado.md) relido do disco == o sha256 pinado; a integra (sha16 %s) NAO e' pinada por esta versao e fica fora do espelho (E23)" % ip_["integra_sha16"], "ok": ok_ip_ is True and fd_.get("sha256") == ip_["sha256"] and ip_["integra_fora_do_espelho"] is True and ip_["integra_pinada"] is False and integra_nao_pinada_ and not str(ip_["sha256"]).startswith(ip_["integra_sha16"])},
370377          {"id": "c16", "descricao": "beta = alfa CODATA 2018 x sqrt(e) em runtime (dois nomes, mesma leitura), igual ao beta do core (nunca literal)", "ok": bq_ and isinstance(core_.get("beta"), float) and abs(beta_ - core_["beta"]) <= 1e-9 * abs(beta_) and isinstance(beta_alfa_, float) and abs(beta_ - beta_alfa_) <= 1e-12 * abs(beta_) and dois_nomes_},
370378      ]
370379      values_ = {"n_ancoras_ok": sum(1 for v_ in anc_.values() if v_["ok"]), "n_ancoras": len(anc_), "n_modulos_ok": n_mod_ok_, "n_modulos": c_["bundle"]["n"], "n_flags_true": flags_true_, "n_flags": c_["n_flags"], "escada": cnt_, "ancoras": anc_, "por_modulo": por_mod_, "respostas": resp_,
370380                 "gate_verdict": gate_, "beta": beta_, "meia_nat_fator": f_, "coeficiente_de_jones_s1": cj_, "vazamento_t1_g1": vz_, "ln2": ln2_, "tempo_da_torre_N0_a_N10": t_torre_, "dim_chainIdx_N0_a_N10": card_, "piso_landauer_T1K_J": piso_,
370381                 "insumo_purgado": {"ok": ok_ip_, "detalhe": det_ip_, "sha256": fd_.get("sha256"), "integra_sha16": ip_["integra_sha16"], "integra_nao_pinada": integra_nao_pinada_},
370382                 "ressalvas": list(c_["ressalvas"]), "fica_false_por_teorema": list(c_["fica_false_por_teorema"]), "fica_aberto": dict(c_["fica_aberto"]), "respostas_ok": all(resp_.values()) if resp_ else False}
370383      return {"passed": all(x_["ok"] for x_ in checks_), "n_checks": len(checks_), "checks": checks_, "values": values_}
370384  
370385  
370386  def _v408_formal(core, c_, txt_):
370387      """A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata; as ancoras (trio, proveniencia no modulo esperado, bandeira); as 4 fontes por sha256 (embutida == contrato == hash formal do rito); as falas de 04/11 por sha256 (o paragrafo do operador nas duas de autor misto); as duas guardas de texto."""
370388      import hashlib as _h408, json as _j408
370389      kf_ = core.get("kernel_formalization") or {}; axr_ = kf_.get("axiom_report") or {}; src_ = kf_.get("declaration_sources_v394") or {}; ff_ = kf_.get("formal_files_sha256") or {}
370390      trio_ = {"propext", "Classical.choice", "Quot.sound"}
370391      lad_ = core.get("external_ladder") or {}
370392      cnt_ = [lad_.get("n_theorems_clean"), lad_.get("n_theorems_expected"), c_["expected_ladder"]]
370393      exact_ = all(type(x_) is int for x_ in cnt_) and len(set(cnt_)) == 1
370394      em_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and axr_.get(n_) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_)
370395      anc_ = {n_: bool(em_trio_(n_) and src_.get(n_) == a_["rel"] and (a_.get("flag") is None or kf_.get(a_["flag"]) is True)) for n_, a_ in c_["ancoras"].items()}
370396      srcs_ = {}
370397      for rel_, sha_ in c_["source_sha256"].items():
370398          body_ = _EMBEDDED_KERNEL_FILES.get(rel_)
370399          srcs_[rel_] = bool(isinstance(body_, str) and _h408.sha256(body_.encode("utf-8")).hexdigest() == sha_ and ff_.get(rel_) == sha_)
370400      ver_ = {}
370401      for k_ in c_["verbatins"]:
370402          v_ = _V408_VERBATINS2.get(k_)
370403          ver_[k_] = bool(v_ and _h408.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] and all(t_ in v_["text"] for t_ in v_["trechos"]))
370404      guarda_ = list(_v392_guarda_texto(_j408.dumps(txt_, ensure_ascii=False))) + list(_v408_guarda_frases(_j408.dumps(txt_, ensure_ascii=False)))
370405      formal_ = bool(kf_.get("all_verified") is True and exact_ and anc_ and all(anc_.values()) and srcs_ and all(srcs_.values()) and ver_ and all(ver_.values()) and not guarda_)
370406      return {"exact_ladder": exact_, "anchors": anc_, "embedded_sources_ok": all(srcs_.values()), "embedded_sources_n_ok": sum(1 for v_ in srcs_.values() if v_), "inscriptions": ver_, "guarda": guarda_, "formal": formal_}
370407  
370408  
370409  _V408_RECUSA = "TGL_TETELESTAI_TERMINAL_V408__REFUSED_%s__GATE_UNMOVED"
370410  
370411  
370412  def tetelestai_terminal_v408(core):
370413      """v408 -- TETELESTAI E' O TERMINAL (ordem do operador, 04/11/2026: «liste as pedras que eu preciso nominar e em seguida produza a v408 …»; a correcao dele: «A TGL tem terminal sim, ela foi construída sobre ele: TETELESTAI, é a poda …»): lido no PONTO REAL do main, depois dos registros da v407.
370414      Le do kernel do PROPRIO rito as ancoras das quatro pedras (TetelestaiTerminal, TempoIgualMoeda, PontoDeContradicao, PIgualNP), os 4 modulos por sha256, as falas de 04/11 por sha256; confere as respostas do operador pelos teoremas que ja existiam e pelas declaracoes novas (card_chainIdx, p_igual_np, as_classes_do_dicionario),
370415      faz as 16 checagens (aritmetica com beta em runtime; gate congelado; escada exata; guardas; insumo purgado; beta = alfa sqrt e). Nenhuma chave antiga muda. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate. Validade no kernel nao e' creditacao; as ressalvas vao no registro."""
370416      c_ = _V408_TERMINAL_CONTRACT; t_ = _V408_TERMINAL_TEXT
370417      f_ = _v408_formal(core, c_, t_)
370418      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
370419      out_ = {"all_verified": False, "estatuto": t_["estatuto"], "exact_ladder": f_["exact_ladder"], "anchors": f_["anchors"], "embedded_sources_ok": f_["embedded_sources_ok"], "embedded_sources_n_ok": f_["embedded_sources_n_ok"], "inscriptions": f_["inscriptions"],
370420              "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "ancora_principal": c_["ancora_principal"], "ancoras_principais": list(c_["ancoras_principais"]), "pedras": list(c_["bundle"]["pedras"]), "nomes_do_operador": dict(c_["bundle"]["nomes_do_operador"]),
370421              "nome_provisorio": c_["bundle"]["nome_provisorio"], "chaves_antigas_que_mudam": list(c_["chaves"]), "ressalvas": list(c_["ressalvas"]), "fica_false_por_teorema": list(c_["fica_false_por_teorema"]), "fica_aberto": dict(c_["fica_aberto"]), "insumo_purgado": dict(c_["insumo_purgado"]),
370422              "regra_provar_ou_podar": c_["regra_provar_ou_podar"], "podado": list(c_["podado"]), "runtime_executed": False, "does_not_gate_core": True, "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"], "guarda_violacoes": f_["guarda"][:5]}
370423      out_.update(t_["extras"])
370424      if not f_["formal"]:
370425          out_["verdict"] = _V408_RECUSA % "FORMAL_OR_SOURCE_EVIDENCE"
370426      elif not beta_ok_:
370427          out_["verdict"] = _V408_RECUSA % "BETA_IS_NOT_ALPHA_SQRT_E"
370428      else:
370429          try:
370430              mec_ = v408_terminal_mechanics(beta_rt_, core, c_)
370431              out_.update(runtime_executed=True, mechanics={"passed": mec_["passed"], "n_checks": mec_["n_checks"], "checks": mec_["checks"]}, values=mec_["values"], all_verified=bool(mec_["passed"]))
370432              out_["verdict"] = (t_["veredito_ok"] if mec_["passed"] else _V408_RECUSA % "MECHANICS_CHECK_FAILED")
370433          except Exception as e_:   # noqa: BLE001
370434              out_.update(runtime_executed=True, error=repr(e_)[:300])
370435              out_["verdict"] = _V408_RECUSA % "RUNTIME_ERROR"
370436      core["tetelestai_terminal_v408"] = out_
370437      return out_
370438  
370439  
370440  # ---- v408: o contrato (derivado do build do sandbox k408c e do core da v407 selada), o texto do registro, as fontes pinadas, as falas de 04/11 e os registros por spec
370441  _V408_TERMINAL_CONTRACT = {'bundle': {'n': 4,
370442              'pedras': ['TetelestaiTerminal', 'TempoIgualMoeda', 'PontoDeContradicao', 'PIgualNP'],
370443              'terminal': 'TGLExt/TetelestaiTerminal.lean',
370444              'tempo': 'TGLExt/TempoIgualMoeda.lean',
370445              'ponto': 'TGLExt/PontoDeContradicao.lean',
370446              'p_igual_np': 'TGLExt/PIgualNP.lean',
370447              'da_gerencia': ['TGLExt/TetelestaiTerminal.lean',
370448                              'TGLExt/TempoIgualMoeda.lean',
370449                              'TGLExt/PontoDeContradicao.lean',
370450                              'TGLExt/PIgualNP.lean'],
370451              'da_bancada': 0,
370452              'nomes_do_operador': {'TetelestaiTerminal': 'dado em 04/11/2026 (sha16 f911f0df91b0a6a3: «4) TetelestaiTerminal»)',
370453                                    'TempoIgualMoeda': 'dado em 04/11/2026 (sha16 f911f0df91b0a6a3: «3) Tempo=moeda»; o «=» escreve-se Igual, como em '
370454                                                       'formaIgualConteudo)',
370455                                    'PontoDeContradicao': 'dado em 04/11/2026 (sha16 f911f0df91b0a6a3: «1) Ponto de contradição»)',
370456                                    'PIgualNP': 'dado em 04/11/2026 (sha16 f911f0df91b0a6a3: «2) P=nP»), no SENTIDO que o operador deu na tarde (sha16 '
370457                                                '971d5654e2173771: «P sozinho é impossível de ser lido, se não houver o módulo de leitura n não '
370458                                                "minimamente acoplado»); escreve-se PIgualNP (o «=» e' Igual, como em formaIgualConteudo); o espelho "
370459                                                "e' p_igual_np; e, pela correcao dele (04/11 noite), as classes de computacao do dicionario do "
370460                                                "operador estao DEFINIDAS em Lean (ClasseP, ClasseNP) e a igualdade esta' provada em "
370461                                                'p_igual_np_nas_classes_do_dicionario (D51 revista; R3 de 05/11; a face finita em '
370462                                                "as_classes_do_dicionario; a traducao as classes das maquinas de Turing e' [OPEN], nao recusa)"},
370463              'nome_provisorio': None,
370464              'sha16_origem': {'TetelestaiTerminal': '768d512929b6544c',
370465                               'TempoIgualMoeda': '6d65b842584dcacd',
370466                               'PontoDeContradicao': '38bf4701de3b84b1',
370467                               'PIgualNP': '20e7a2637c316ff8'}},
370468   'source_sha256': {'TGLExt/TetelestaiTerminal.lean': '47af8992f1dd0ce861697931fd0d94c16fd447647225377b4d70d51b2f155722',
370469                     'TGLExt/TempoIgualMoeda.lean': '1a4a2a6dbc81f6dc0b7f808e199f7701eb17bf76a73fcb1c68fa09487a96c380',
370470                     'TGLExt/PontoDeContradicao.lean': '85c238c9535ad2d230f5bccb273367a7f73facfdd44bcef32594b8c92e8e7368',
370471                     'TGLExt/PIgualNP.lean': '8d7aec559313d5f99bcc2114f5142e762b0a6fc46320177d2e811934c1c10c7b'},
370472   'root_suffix': 'import TGLExt.TetelestaiTerminal\nimport TGLExt.TempoIgualMoeda\nimport TGLExt.PontoDeContradicao\nimport TGLExt.PIgualNP\n',
370473   'ancoras': {'TGLExt.TetelestaiTerminal.o_terminal_e_a_leitura_nao_o_fim_do_decaimento': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370474                                                                                            'papel': '(1) motor a U r t psi = post a (U psi) para TODO '
370475                                                                                                     "(r, t): o terminal nao espera t -> infinito; e' "
370476                                                                                                     'a projecao, em ato',
370477                                                                                            'flag': 'ext_tt408_0067',
370478                                                                                            'classe': 'nomeada'},
370479               'TGLExt.TetelestaiTerminal.basta': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370480                                                   'papel': "(2) o Nome le 1 de si; a memoria vale 1 SSE o estado e' o Nome; reler nao acrescenta: o "
370481                                                            'ciclo para',
370482                                                   'flag': 'ext_tt408_0059',
370483                                                   'classe': 'nomeada'},
370484               'TGLExt.TetelestaiTerminal.a_poda': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370485                                                    'papel': "(3) P(1-P) = 0 = (1-P)P: o podado nao e' lido pelo Nome e pesa zero na memoria",
370486                                                    'flag': 'ext_tt408_0057',
370487                                                    'classe': 'nomeada'},
370488               'TGLExt.TetelestaiTerminal.nao_precisa_de_cem_por_cento': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370489                                                                          'papel': '(4) de qualquer psi com <a, psi> != 0 o posto inteiro se '
370490                                                                                   'reconstroi; o Nome pesa 1 num complemento que pesa top',
370491                                                                          'flag': 'ext_tt408_0063',
370492                                                                          'classe': 'nomeada'},
370493               'TGLExt.TetelestaiTerminal.a_quitacao': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370494                                                        'papel': '(5) pago + sobrevivente = 1 exatamente; no fator da Meia-Nat (decay = e^{-1/2}) o '
370495                                                                 'balanco fecha',
370496                                                        'flag': 'ext_tt408_0058',
370497                                                        'classe': 'nomeada'},
370498               'TGLExt.TetelestaiTerminal.o_zero_absoluto_e_do_infinito': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370499                                                                           'papel': '(6) identificacao do operador PROVADA: o Nome pesa 1, o '
370500                                                                                    'complemento pesa top, todo estado tracial da phi(1) = 0 e top != '
370501                                                                                    '1',
370502                                                                           'flag': 'ext_tt408_0069',
370503                                                                           'classe': 'nomeada'},
370504               'TGLExt.TetelestaiTerminal.card_chainIdx': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370505                                                           'papel': '(7) a torre de N+1 blocos tem dimensao 2^(N+1) (NOVA declaracao)',
370506                                                           'flag': 'ext_tt408_0060',
370507                                                           'classe': 'nomeada'},
370508               'TGLExt.TetelestaiTerminal.o_tamanho_e_o_custo': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370509                                                                 'papel': '(7) identificacao «tamanho do Nome = oitavas» PROVADA: o pedagio de N+1 '
370510                                                                          "oitavas E' o log da dimensao da torre",
370511                                                                 'flag': 'ext_tt408_0065',
370512                                                                 'classe': 'nomeada'},
370513               'TGLExt.TetelestaiTerminal.o_tempo_de_ler_a_torre': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370514                                                                    'papel': "(7') pagar a torre ao preco beta e taxa g custa t = (N+1) ln 2/(beta g), "
370515                                                                             'linear nos andares',
370516                                                                    'flag': 'ext_tt408_0066',
370517                                                                    'classe': 'nomeada'},
370518               'TGLExt.TetelestaiTerminal.o_que_resta_sem_traco_paga': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370519                                                                        'papel': '(8, corrigido) sem traco sobrevive o cociclo, unitario, torcido, e '
370520                                                                                 'ele PAGA: ||u_t - 1|| <= ||V|| |t|',
370521                                                                        'flag': 'ext_tt408_0064',
370522                                                                        'classe': 'nomeada'},
370523               'TGLExt.TetelestaiTerminal.relacao_sem_peso_e_a_origem_da_mentira': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370524                                                                                    'papel': '(9) as faces do «1 sozinho», cada uma excluida por '
370525                                                                                             'teorema: nao existe relacao sem peso',
370526                                                                                    'flag': 'ext_tt408_0070',
370527                                                                                    'classe': 'nomeada'},
370528               'TGLExt.TetelestaiTerminal.o_um_sozinho_nao_se_mede': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370529                                                                      'papel': '(10) o vazio nao satisfaz a identidade; processo exige dois instantes; '
370530                                                                               '0 < beta < 1; o falso nao oferece objeto',
370531                                                                      'flag': 'ext_tt408_0068',
370532                                                                      'classe': 'nomeada'},
370533               'TGLExt.TetelestaiTerminal.tetelestai': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370534                                                        'papel': 'TETELESTAI no certificado fisico (Omega do Fock concreto): a leitura absorve a '
370535                                                                 'defasagem, o Nome le 1, a poda, a quitacao -- a ancora principal da v408',
370536                                                        'flag': 'ext_tt408_0071',
370537                                                        'classe': 'nomeada'},
370538               'TGLExt.TetelestaiTerminal.a_inclinacao_modular': {'rel': 'TGLExt/TetelestaiTerminal.lean',
370539                                                                  'papel': "(8'') A INCLINACAO MODULAR (cociclo), nome do operador: parte de 1, a "
370540                                                                           "derivada na origem e' i V (o preco), paga, e a lei torcida e' o seu modo "
370541                                                                           'de comutar',
370542                                                                  'flag': 'ext_tt408_0056',
370543                                                                  'classe': 'nomeada'},
370544               'TGLExt.TempoIgualMoeda.o_pagamento_e_preco_vezes_tempo': {'rel': 'TGLExt/TempoIgualMoeda.lean',
370545                                                                          'papel': "(1) D_r(t) = F(r t): o expoente do pagamento e' PRECO vezes TEMPO; "
370546                                                                                   'sem taxa ou sem tempo nada se paga',
370547                                                                          'flag': 'ext_tt408_0049',
370548                                                                          'classe': 'nomeada'},
370549               'TGLExt.TempoIgualMoeda.a_moeda_soma_o_preco_multiplica': {'rel': 'TGLExt/TempoIgualMoeda.lean',
370550                                                                          'papel': '(2) F_{s+t} = F_s F_t e e^{-r(s+t)} = e^{-rs} e^{-rt}: o tempo '
370551                                                                                   'soma, o fator multiplica',
370552                                                                          'flag': 'ext_tt408_0047',
370553                                                                          'classe': 'nomeada'},
370554               'TGLExt.TempoIgualMoeda.o_verbo_no_gerundio': {'rel': 'TGLExt/TempoIgualMoeda.lean',
370555                                                              'papel': '(3) o posto fica, o complemento desce por e^{-t}, o fluxo tende ao posto sem o '
370556                                                                       'alcancar',
370557                                                              'flag': 'ext_tt408_0055',
370558                                                              'classe': 'nomeada'},
370559               'TGLExt.TempoIgualMoeda.legislando_sem_fim': {'rel': 'TGLExt/TempoIgualMoeda.lean',
370560                                                             'papel': '(4) a lei de escala paga em nats por tempo modular; o peso nunca toca o zero; '
370561                                                                      "so' nao se paga nada sem tempo",
370562                                                             'flag': 'ext_tt408_0048',
370563                                                             'classe': 'nomeada'},
370564               'TGLExt.TempoIgualMoeda.o_relogio_e_a_temperatura': {'rel': 'TGLExt/TempoIgualMoeda.lean',
370565                                                                    'papel': '(5) leitura fiel do boost => 1/periodo = kappa/2pi e kappa P = +-2pi '
370566                                                                             '(face de Wick)',
370567                                                                    'flag': 'ext_tt408_0051',
370568                                                                    'classe': 'nomeada'},
370569               'TGLExt.TempoIgualMoeda.o_pedagio': {'rel': 'TGLExt/TempoIgualMoeda.lean',
370570                                                    'papel': "(6) o meio-tom e' o pedagio local; cada oitava paga ln 2; o piso de Landauer e' "
370571                                                             'positivo; o vazamento perde',
370572                                                    'flag': 'ext_tt408_0050',
370573                                                    'classe': 'nomeada'},
370574               'TGLExt.TempoIgualMoeda.o_tempo_de_n_oitavas': {'rel': 'TGLExt/TempoIgualMoeda.lean',
370575                                                               'papel': '(7) t beta g = n ln 2',
370576                                                               'flag': 'ext_tt408_0052',
370577                                                               'classe': 'nomeada'},
370578               'TGLExt.TempoIgualMoeda.o_tempo_e_linear_nas_oitavas': {'rel': 'TGLExt/TempoIgualMoeda.lean',
370579                                                                       'papel': "(7') t = n ln 2/(beta g): linear no numero de oitavas",
370580                                                                       'flag': 'ext_tt408_0054',
370581                                                                       'classe': 'nomeada'},
370582               'TGLExt.TempoIgualMoeda.o_tempo_e_a_moeda': {'rel': 'TGLExt/TempoIgualMoeda.lean',
370583                                                            'papel': "O TEMPO E' A MOEDA no certificado fisico: Jones e a defasagem SAO o fluxo do "
370584                                                                     'axioma aos pagamentos r s e beta t; o canto fica; o complemento paga; o fluxo '
370585                                                                     'tende ao canto',
370586                                                            'flag': 'ext_tt408_0053',
370587                                                            'classe': 'nomeada'},
370588               'TGLExt.PontoDeContradicao.o_zero_modular_inscrito_e_o_um': {'rel': 'TGLExt/PontoDeContradicao.lean',
370589                                                                            'papel': "(i) exp 0 = Omega: o zero INSCRITO e' o Um (a face «1 = 0_mod», "
370590                                                                                     'verdadeira)',
370591                                                                            'flag': 'ext_tt408_0046',
370592                                                                            'classe': 'nomeada'},
370593               'TGLExt.PontoDeContradicao.o_um_nao_e_o_zero_absoluto': {'rel': 'TGLExt/PontoDeContradicao.lean',
370594                                                                        'papel': "(ii) Omega != 0 e <Omega, Omega> = 1: o Um nao e' o vetor nulo (a "
370595                                                                                 'face «1 = 0_abs», refutada)',
370596                                                                        'flag': 'ext_tt408_0045',
370597                                                                        'classe': 'nomeada'},
370598               'TGLExt.PontoDeContradicao.o_boost_le_zero_antes_e_um_depois': {'rel': 'TGLExt/PontoDeContradicao.lean',
370599                                                                               'papel': "(iii) numa particula so' o zero absoluto; no Fock, so' a reta "
370600                                                                                        'do Um: «por isso o boost»',
370601                                                                               'flag': 'ext_tt408_0040',
370602                                                                               'classe': 'nomeada'},
370603               'TGLExt.PontoDeContradicao.o_habitante_e_o_fock_concreto': {'rel': 'TGLExt/PontoDeContradicao.lean',
370604                                                                           'papel': '(iv) physicalFockCertificate.F = F e .Omega = vacuum, por rfl: o '
370605                                                                                    'certificado fisico MORA no Fock concreto',
370606                                                                           'flag': 'ext_tt408_0041',
370607                                                                           'classe': 'nomeada'},
370608               'TGLExt.PontoDeContradicao.o_hamiltoniano_seleciona_a_operacao_modular': {'rel': 'TGLExt/PontoDeContradicao.lean',
370609                                                                                         'papel': '(v) o lock vale 0 em Omega e u no ortogonal; o '
370610                                                                                                  "fluxo da luz lido em Omega vale 1: o Um e' o estado "
370611                                                                                                  'de energia zero do lock E o modo zero da operacao '
370612                                                                                                  'modular',
370613                                                                                         'flag': 'ext_tt408_0042',
370614                                                                                         'classe': 'nomeada'},
370615               'TGLExt.PontoDeContradicao.o_senao_exclui_o_zero_absoluto': {'rel': 'TGLExt/PontoDeContradicao.lean',
370616                                                                            'papel': '(vi) a lei inteira da Identidade (v405): o «senao» exclui o '
370617                                                                                     'vazio do posto',
370618                                                                            'flag': 'ext_tt408_0044',
370619                                                                            'classe': 'nomeada'},
370620               'TGLExt.PontoDeContradicao.o_ponto_de_contradicao': {'rel': 'TGLExt/PontoDeContradicao.lean',
370621                                                                    'papel': 'A CUNHAGEM COMPOSTA (conjuncao, nao identificacao): as duas faces de 1 = '
370622                                                                             '0, o boost, o habitante e a selecao, no vacuo do Fock concreto',
370623                                                                    'flag': 'ext_tt408_0043',
370624                                                                    'classe': 'nomeada'},
370625               'TGLExt.PIgualNP.o_problema': {'rel': 'TGLExt/PIgualNP.lean',
370626                                              'papel': "(1) o Um pesa 1; o conteudo do nome e' o seu traco normalizado; a correlacao da verdade e' a "
370627                                                       'lei inteira',
370628                                              'flag': 'ext_tt408_0031',
370629                                              'classe': 'nomeada'},
370630               'TGLExt.PIgualNP.a_entrada': {'rel': 'TGLExt/PIgualNP.lean',
370631                                             'papel': "(2) decidir move; a coisa julgada e' muitos-para-um (irreversivel); o piso de Landauer e' "
370632                                                      'positivo; o leitor le a identidade como 1',
370633                                             'flag': 'ext_tt408_0022',
370634                                             'classe': 'nomeada'},
370635               'TGLExt.PIgualNP.o_passo': {'rel': 'TGLExt/PIgualNP.lean',
370636                                           'papel': '(3) a contracao de Jones deixa a projecao intacta, multiplica o complemento por e^{-rs}, muda o '
370637                                                    'estado se rs != 0, e compoe',
370638                                           'flag': 'ext_tt408_0029',
370639                                           'classe': 'nomeada'},
370640               'TGLExt.PIgualNP.o_gradiente_e_negativo': {'rel': 'TGLExt/PIgualNP.lean',
370641                                                          'papel': "(3') e^{-rs} -> 0",
370642                                                          'flag': 'ext_tt408_0028',
370643                                                          'classe': 'nomeada'},
370644               'TGLExt.PIgualNP.o_polinomio_e_a_palavra': {'rel': 'TGLExt/PIgualNP.lean',
370645                                                           'papel': "(4) q(T)/q(0) E' a projecao sobre as solucoes de T x = 0 (v88)",
370646                                                           'flag': 'ext_tt408_0030',
370647                                                           'classe': 'nomeada'},
370648               'TGLExt.PIgualNP.o_acorde_e_a_tonica': {'rel': 'TGLExt/PIgualNP.lean',
370649                                                       'papel': "(4') a tonica pousa no Um posto; o meio-tom e' e^{-1/2}",
370650                                                       'flag': 'ext_tt408_0026',
370651                                                       'classe': 'nomeada'},
370652               'TGLExt.PIgualNP.a_implicacao': {'rel': 'TGLExt/PIgualNP.lean',
370653                                                'papel': '(5) no certificado fisico a identidade (o canto do psion) se preserva enquanto o complemento '
370654                                                         'decai; os dois motores lidos pelo canto devolvem o canto',
370655                                                'flag': 'ext_tt408_0023',
370656                                                'classe': 'nomeada'},
370657               'TGLExt.PIgualNP.resolver_e_verificar': {'rel': 'TGLExt/PIgualNP.lean',
370658                                                        'papel': '(6) resolver = verificar como IDEMPOTENCIA da leitura: a primeira identifica, a '
370659                                                                 'segunda nao acrescenta',
370660                                                        'flag': 'ext_tt408_0036',
370661                                                        'classe': 'nomeada'},
370662               'TGLExt.PIgualNP.o_dicionario': {'rel': 'TGLExt/PIgualNP.lean',
370663                                                'papel': 'O DICIONARIO COMPOSTO (conjuncao, nao identificacao): as pecas centrais das cinco leituras '
370664                                                         'no mesmo habitante',
370665                                                'flag': 'ext_tt408_0027',
370666                                                'classe': 'nomeada'},
370667               'TGLExt.PIgualNP.p_igual_a_n_vezes_p': {'rel': 'TGLExt/PIgualNP.lean',
370668                                                       'papel': "(6') P^(k+1) = P (o Nome relido n vezes e' o Nome); as classes de computacao do "
370669                                                                'dicionario do operador estao em (9), p_igual_np_nas_classes_do_dicionario (definidas '
370670                                                                'em Lean: ClasseP, ClasseNP)',
370671                                                       'flag': 'ext_tt408_0032',
370672                                                       'classe': 'nomeada'},
370673               'TGLExt.PIgualNP.p_igual_np': {'rel': 'TGLExt/PIgualNP.lean',
370674                                              'papel': "(7) «P = nP», no sentido do operador (04/11, sha16 971d5654e2173771): P so' e' P LIDO pelo "
370675                                                       'modulo n minimamente acoplado -- a lei inteira (forma = conteudo lido, P != 0), a memoria le 1 '
370676                                                       "sse o estado e' o Nome, o vazio nao satisfaz, sem beta nao ha' segunda face, beta > 0, a chave "
370677                                                       "e' o leitor; «n» e' o MODULO DE LEITURA (as classes sao as do dicionario, em (9))",
370678                                              'flag': 'ext_tt408_0033',
370679                                              'classe': 'nomeada'},
370680               'TGLExt.PIgualNP.as_classes_do_dicionario': {'rel': 'TGLExt/PIgualNP.lean',
370681                                                            'papel': '(8) A FACE FINITA (o alcance exato, como a docstring da pedra R3 o diz): para T '
370682                                                                     '= T* em dimensao finita com ker T != bot, (i) existe q real com q(0) != 0, X '
370683                                                                     "q(T) = 0 e P_ker = q(0)^-1 q(T); (ii) o grau do polinomio minimo e' limitado por "
370684                                                                     'dim(End H); e, em enunciados independentes de T, (iii) a memoria de post a le 1 '
370685                                                                     'sse post a psi = psi e (iv) motor = post; as classes DEFINIDAS sobre o mesmo T '
370686                                                                     'estao em (9)',
370687                                                            'flag': 'ext_tt408_0024',
370688                                                            'classe': 'nomeada'},
370689               'TGLExt.PIgualNP.palavra_com_grau': {'rel': 'TGLExt/PIgualNP.lean',
370690                                                    'papel': '(9a) A PALAVRA COM GRAU: q = minpoly/X tem q(0) != 0, coeficientes reais e grau de q < '
370691                                                             "dim(End H) (o grau e' o de q, nao so' o do polinomio minimo)",
370692                                                    'flag': 'ext_tt408_0035',
370693                                                    'classe': 'nomeada'},
370694               'TGLExt.PIgualNP.leitura_um_sse_solucao': {'rel': 'TGLExt/PIgualNP.lean',
370695                                                          'papel': '(9b) A LEITURA VERIFICA: para toda projecao ortogonal e todo psi unitario, a '
370696                                                                   "leitura da projecao em psi vale 1 sse psi esta' fixo por ela",
370697                                                          'flag': 'ext_tt408_0025',
370698                                                          'classe': 'nomeada'},
370699               'TGLExt.PIgualNP.solucao_fixa_sse_no_nucleo': {'rel': 'TGLExt/PIgualNP.lean',
370700                                                              'papel': '(9c) a solucao fixa psi sse psi resolve o problema: P_ker psi = psi <-> T psi '
370701                                                                       '= 0',
370702                                                              'flag': 'ext_tt408_0037',
370703                                                              'classe': 'nomeada'},
370704               'TGLExt.PIgualNP.todo_problema_esta_em_P': {'rel': 'TGLExt/PIgualNP.lean',
370705                                                           'papel': "(9d) todo Problema do dicionario esta' na ClasseP: a solucao e' alcancada por uma "
370706                                                                    'palavra polinomial real em T, com q(0) != 0 e grau de q < dim(End H)',
370707                                                           'flag': 'ext_tt408_0039',
370708                                                           'classe': 'nomeada'},
370709               'TGLExt.PIgualNP.todo_problema_esta_em_NP': {'rel': 'TGLExt/PIgualNP.lean',
370710                                                            'papel': "(9e) todo Problema do dicionario esta' na ClasseNP: para todo psi unitario, a "
370711                                                                     'leitura da solucao de T em psi vale 1 sse T psi = 0',
370712                                                            'flag': 'ext_tt408_0038',
370713                                                            'classe': 'nomeada'},
370714               'TGLExt.PIgualNP.p_igual_np_nas_classes_do_dicionario': {'rel': 'TGLExt/PIgualNP.lean',
370715                                                                        'papel': '(9) as duas classes, definidas em Lean sobre o mesmo Problema, sao o '
370716                                                                                 'MESMO conjunto ({p | ClasseP p} = {p | ClasseNP p}): P = nP é '
370717                                                                                 'teorema nas classes de computação do dicionário do operador, '
370718                                                                                 'definidas em Lean (ClasseP, ClasseNP) e provadas na pedra PIgualNP '
370719                                                                                 '(p_igual_np_nas_classes_do_dicionario); a tradução às classes das '
370720                                                                                 'máquinas de Turing (bits = log₂ n) é [OPEN], não recusa',
370721                                                                        'flag': 'ext_tt408_0034',
370722                                                                        'classe': 'nomeada'}},
370723   'n_ancoras': 48,
370724   'ancoras_por_modulo': {'TGLExt/TetelestaiTerminal.lean': ['TGLExt.TetelestaiTerminal.o_terminal_e_a_leitura_nao_o_fim_do_decaimento',
370725                                                             'TGLExt.TetelestaiTerminal.basta',
370726                                                             'TGLExt.TetelestaiTerminal.a_poda',
370727                                                             'TGLExt.TetelestaiTerminal.nao_precisa_de_cem_por_cento',
370728                                                             'TGLExt.TetelestaiTerminal.a_quitacao',
370729                                                             'TGLExt.TetelestaiTerminal.o_zero_absoluto_e_do_infinito',
370730                                                             'TGLExt.TetelestaiTerminal.card_chainIdx',
370731                                                             'TGLExt.TetelestaiTerminal.o_tamanho_e_o_custo',
370732                                                             'TGLExt.TetelestaiTerminal.o_tempo_de_ler_a_torre',
370733                                                             'TGLExt.TetelestaiTerminal.o_que_resta_sem_traco_paga',
370734                                                             'TGLExt.TetelestaiTerminal.relacao_sem_peso_e_a_origem_da_mentira',
370735                                                             'TGLExt.TetelestaiTerminal.o_um_sozinho_nao_se_mede',
370736                                                             'TGLExt.TetelestaiTerminal.tetelestai',
370737                                                             'TGLExt.TetelestaiTerminal.a_inclinacao_modular'],
370738                          'TGLExt/TempoIgualMoeda.lean': ['TGLExt.TempoIgualMoeda.o_pagamento_e_preco_vezes_tempo',
370739                                                          'TGLExt.TempoIgualMoeda.a_moeda_soma_o_preco_multiplica',
370740                                                          'TGLExt.TempoIgualMoeda.o_verbo_no_gerundio',
370741                                                          'TGLExt.TempoIgualMoeda.legislando_sem_fim',
370742                                                          'TGLExt.TempoIgualMoeda.o_relogio_e_a_temperatura',
370743                                                          'TGLExt.TempoIgualMoeda.o_pedagio',
370744                                                          'TGLExt.TempoIgualMoeda.o_tempo_de_n_oitavas',
370745                                                          'TGLExt.TempoIgualMoeda.o_tempo_e_linear_nas_oitavas',
370746                                                          'TGLExt.TempoIgualMoeda.o_tempo_e_a_moeda'],
370747                          'TGLExt/PontoDeContradicao.lean': ['TGLExt.PontoDeContradicao.o_zero_modular_inscrito_e_o_um',
370748                                                             'TGLExt.PontoDeContradicao.o_um_nao_e_o_zero_absoluto',
370749                                                             'TGLExt.PontoDeContradicao.o_boost_le_zero_antes_e_um_depois',
370750                                                             'TGLExt.PontoDeContradicao.o_habitante_e_o_fock_concreto',
370751                                                             'TGLExt.PontoDeContradicao.o_hamiltoniano_seleciona_a_operacao_modular',
370752                                                             'TGLExt.PontoDeContradicao.o_senao_exclui_o_zero_absoluto',
370753                                                             'TGLExt.PontoDeContradicao.o_ponto_de_contradicao'],
370754                          'TGLExt/PIgualNP.lean': ['TGLExt.PIgualNP.o_problema',
370755                                                   'TGLExt.PIgualNP.a_entrada',
370756                                                   'TGLExt.PIgualNP.o_passo',
370757                                                   'TGLExt.PIgualNP.o_gradiente_e_negativo',
370758                                                   'TGLExt.PIgualNP.o_polinomio_e_a_palavra',
370759                                                   'TGLExt.PIgualNP.o_acorde_e_a_tonica',
370760                                                   'TGLExt.PIgualNP.a_implicacao',
370761                                                   'TGLExt.PIgualNP.resolver_e_verificar',
370762                                                   'TGLExt.PIgualNP.o_dicionario',
370763                                                   'TGLExt.PIgualNP.p_igual_a_n_vezes_p',
370764                                                   'TGLExt.PIgualNP.p_igual_np',
370765                                                   'TGLExt.PIgualNP.as_classes_do_dicionario',
370766                                                   'TGLExt.PIgualNP.palavra_com_grau',
370767                                                   'TGLExt.PIgualNP.leitura_um_sse_solucao',
370768                                                   'TGLExt.PIgualNP.solucao_fixa_sse_no_nucleo',
370769                                                   'TGLExt.PIgualNP.todo_problema_esta_em_P',
370770                                                   'TGLExt.PIgualNP.todo_problema_esta_em_NP',
370771                                                   'TGLExt.PIgualNP.p_igual_np_nas_classes_do_dicionario']},
370772   'ancora_principal': 'TGLExt.TetelestaiTerminal.tetelestai',
370773   'ancoras_principais': ['TGLExt.TetelestaiTerminal.tetelestai',
370774                          'TGLExt.TempoIgualMoeda.o_tempo_e_a_moeda',
370775                          'TGLExt.PontoDeContradicao.o_ponto_de_contradicao',
370776                          'TGLExt.PIgualNP.p_igual_np'],
370777   'ancora_lema': 'TGLExt.TetelestaiTerminal.tetelestai',
370778   'ancora_par': 'TGLExt.TempoIgualMoeda.o_tempo_e_a_moeda',
370779   'flags': ['ext_tt408_0001',
370780             'ext_tt408_0002',
370781             'ext_tt408_0003',
370782             'ext_tt408_0004',
370783             'ext_tt408_0005',
370784             'ext_tt408_0006',
370785             'ext_tt408_0007',
370786             'ext_tt408_0008',
370787             'ext_tt408_0009',
370788             'ext_tt408_0010',
370789             'ext_tt408_0011',
370790             'ext_tt408_0012',
370791             'ext_tt408_0013',
370792             'ext_tt408_0014',
370793             'ext_tt408_0015',
370794             'ext_tt408_0016',
370795             'ext_tt408_0017',
370796             'ext_tt408_0018',
370797             'ext_tt408_0019',
370798             'ext_tt408_0020',
370799             'ext_tt408_0021',
370800             'ext_tt408_0022',
370801             'ext_tt408_0023',
370802             'ext_tt408_0024',
370803             'ext_tt408_0025',
370804             'ext_tt408_0026',
370805             'ext_tt408_0027',
370806             'ext_tt408_0028',
370807             'ext_tt408_0029',
370808             'ext_tt408_0030',
370809             'ext_tt408_0031',
370810             'ext_tt408_0032',
370811             'ext_tt408_0033',
370812             'ext_tt408_0034',
370813             'ext_tt408_0035',
370814             'ext_tt408_0036',
370815             'ext_tt408_0037',
370816             'ext_tt408_0038',
370817             'ext_tt408_0039',
370818             'ext_tt408_0040',
370819             'ext_tt408_0041',
370820             'ext_tt408_0042',
370821             'ext_tt408_0043',
370822             'ext_tt408_0044',
370823             'ext_tt408_0045',
370824             'ext_tt408_0046',
370825             'ext_tt408_0047',
370826             'ext_tt408_0048',
370827             'ext_tt408_0049',
370828             'ext_tt408_0050',
370829             'ext_tt408_0051',
370830             'ext_tt408_0052',
370831             'ext_tt408_0053',
370832             'ext_tt408_0054',
370833             'ext_tt408_0055',
370834             'ext_tt408_0056',
370835             'ext_tt408_0057',
370836             'ext_tt408_0058',
370837             'ext_tt408_0059',
370838             'ext_tt408_0060',
370839             'ext_tt408_0061',
370840             'ext_tt408_0062',
370841             'ext_tt408_0063',
370842             'ext_tt408_0064',
370843             'ext_tt408_0065',
370844             'ext_tt408_0066',
370845             'ext_tt408_0067',
370846             'ext_tt408_0068',
370847             'ext_tt408_0069',
370848             'ext_tt408_0070',
370849             'ext_tt408_0071'],
370850   'n_flags': 71,
370851   'declarations': ['TGLExt.PIgualNP.ClasseNP',
370852                    'TGLExt.PIgualNP.ClasseP',
370853                    'TGLExt.PIgualNP.ClasseP._proof_1',
370854                    'TGLExt.PIgualNP.ClasseP._proof_2',
370855                    'TGLExt.PIgualNP.ClasseP._proof_3',
370856                    'TGLExt.PIgualNP.ClasseP._proof_4',
370857                    'TGLExt.PIgualNP.ClasseP._proof_5',
370858                    'TGLExt.PIgualNP.ClasseP._proof_6',
370859                    'TGLExt.PIgualNP.ClasseP._proof_7',
370860                    'TGLExt.PIgualNP.Problema',
370861                    'TGLExt.PIgualNP.Problema.T',
370862                    'TGLExt.PIgualNP.Problema._sizeOf_1',
370863                    'TGLExt.PIgualNP.Problema._sizeOf_inst',
370864                    'TGLExt.PIgualNP.Problema.autoadjunto',
370865                    'TGLExt.PIgualNP.Problema.casesOn',
370866                    'TGLExt.PIgualNP.Problema.ctorIdx',
370867                    'TGLExt.PIgualNP.Problema.mk',
370868                    'TGLExt.PIgualNP.Problema.mk._flat_ctor',
370869                    'TGLExt.PIgualNP.Problema.mk.inj',
370870                    'TGLExt.PIgualNP.Problema.mk.injEq',
370871                    'TGLExt.PIgualNP.Problema.mk.noConfusion',
370872                    'TGLExt.PIgualNP.Problema.mk.sizeOf_spec',
370873                    'TGLExt.PIgualNP.Problema.noConfusion',
370874                    'TGLExt.PIgualNP.Problema.noConfusionType',
370875                    'TGLExt.PIgualNP.Problema.rec',
370876                    'TGLExt.PIgualNP.Problema.recOn',
370877                    'TGLExt.PIgualNP.Problema.solucao',
370878                    'TGLExt.PIgualNP.Problema.solucao._proof_1',
370879                    'TGLExt.PIgualNP.Problema.tem_solucao',
370880                    'TGLExt.PIgualNP.a_entrada',
370881                    'TGLExt.PIgualNP.a_implicacao',
370882                    'TGLExt.PIgualNP.as_classes_do_dicionario',
370883                    'TGLExt.PIgualNP.leitura_um_sse_solucao',
370884                    'TGLExt.PIgualNP.o_acorde_e_a_tonica',
370885                    'TGLExt.PIgualNP.o_dicionario',
370886                    'TGLExt.PIgualNP.o_gradiente_e_negativo',
370887                    'TGLExt.PIgualNP.o_passo',
370888                    'TGLExt.PIgualNP.o_polinomio_e_a_palavra',
370889                    'TGLExt.PIgualNP.o_problema',
370890                    'TGLExt.PIgualNP.p_igual_a_n_vezes_p',
370891                    'TGLExt.PIgualNP.p_igual_np',
370892                    'TGLExt.PIgualNP.p_igual_np_nas_classes_do_dicionario',
370893                    'TGLExt.PIgualNP.palavra_com_grau',
370894                    'TGLExt.PIgualNP.palavra_com_grau._proof_1_1',
370895                    'TGLExt.PIgualNP.resolver_e_verificar',
370896                    'TGLExt.PIgualNP.solucao_fixa_sse_no_nucleo',
370897                    'TGLExt.PIgualNP.todo_problema_esta_em_NP',
370898                    'TGLExt.PIgualNP.todo_problema_esta_em_P',
370899                    'TGLExt.PontoDeContradicao.o_boost_le_zero_antes_e_um_depois',
370900                    'TGLExt.PontoDeContradicao.o_habitante_e_o_fock_concreto',
370901                    'TGLExt.PontoDeContradicao.o_hamiltoniano_seleciona_a_operacao_modular',
370902                    'TGLExt.PontoDeContradicao.o_ponto_de_contradicao',
370903                    'TGLExt.PontoDeContradicao.o_senao_exclui_o_zero_absoluto',
370904                    'TGLExt.PontoDeContradicao.o_um_nao_e_o_zero_absoluto',
370905                    'TGLExt.PontoDeContradicao.o_zero_modular_inscrito_e_o_um',
370906                    'TGLExt.TempoIgualMoeda.a_moeda_soma_o_preco_multiplica',
370907                    'TGLExt.TempoIgualMoeda.legislando_sem_fim',
370908                    'TGLExt.TempoIgualMoeda.o_pagamento_e_preco_vezes_tempo',
370909                    'TGLExt.TempoIgualMoeda.o_pedagio',
370910                    'TGLExt.TempoIgualMoeda.o_relogio_e_a_temperatura',
370911                    'TGLExt.TempoIgualMoeda.o_tempo_de_n_oitavas',
370912                    'TGLExt.TempoIgualMoeda.o_tempo_e_a_moeda',
370913                    'TGLExt.TempoIgualMoeda.o_tempo_e_linear_nas_oitavas',
370914                    'TGLExt.TempoIgualMoeda.o_verbo_no_gerundio',
370915                    'TGLExt.TetelestaiTerminal.a_inclinacao_modular',
370916                    'TGLExt.TetelestaiTerminal.a_poda',
370917                    'TGLExt.TetelestaiTerminal.a_quitacao',
370918                    'TGLExt.TetelestaiTerminal.basta',
370919                    'TGLExt.TetelestaiTerminal.card_chainIdx',
370920                    'TGLExt.TetelestaiTerminal.card_chainIdx._f',
370921                    'TGLExt.TetelestaiTerminal.card_chainIdx.match_1_1',
370922                    'TGLExt.TetelestaiTerminal.nao_precisa_de_cem_por_cento',
370923                    'TGLExt.TetelestaiTerminal.o_que_resta_sem_traco_paga',
370924                    'TGLExt.TetelestaiTerminal.o_tamanho_e_o_custo',
370925                    'TGLExt.TetelestaiTerminal.o_tempo_de_ler_a_torre',
370926                    'TGLExt.TetelestaiTerminal.o_terminal_e_a_leitura_nao_o_fim_do_decaimento',
370927                    'TGLExt.TetelestaiTerminal.o_um_sozinho_nao_se_mede',
370928                    'TGLExt.TetelestaiTerminal.o_zero_absoluto_e_do_infinito',
370929                    'TGLExt.TetelestaiTerminal.relacao_sem_peso_e_a_origem_da_mentira',
370930                    'TGLExt.TetelestaiTerminal.tetelestai'],
370931   'declaration_sources': {'TGLExt.PIgualNP.ClasseNP': 'TGLExt/PIgualNP.lean',
370932                           'TGLExt.PIgualNP.ClasseP': 'TGLExt/PIgualNP.lean',
370933                           'TGLExt.PIgualNP.ClasseP._proof_1': 'TGLExt/PIgualNP.lean',
370934                           'TGLExt.PIgualNP.ClasseP._proof_2': 'TGLExt/PIgualNP.lean',
370935                           'TGLExt.PIgualNP.ClasseP._proof_3': 'TGLExt/PIgualNP.lean',
370936                           'TGLExt.PIgualNP.ClasseP._proof_4': 'TGLExt/PIgualNP.lean',
370937                           'TGLExt.PIgualNP.ClasseP._proof_5': 'TGLExt/PIgualNP.lean',
370938                           'TGLExt.PIgualNP.ClasseP._proof_6': 'TGLExt/PIgualNP.lean',
370939                           'TGLExt.PIgualNP.ClasseP._proof_7': 'TGLExt/PIgualNP.lean',
370940                           'TGLExt.PIgualNP.Problema': 'TGLExt/PIgualNP.lean',
370941                           'TGLExt.PIgualNP.Problema.T': 'TGLExt/PIgualNP.lean',
370942                           'TGLExt.PIgualNP.Problema._sizeOf_1': 'TGLExt/PIgualNP.lean',
370943                           'TGLExt.PIgualNP.Problema._sizeOf_inst': 'TGLExt/PIgualNP.lean',
370944                           'TGLExt.PIgualNP.Problema.autoadjunto': 'TGLExt/PIgualNP.lean',
370945                           'TGLExt.PIgualNP.Problema.casesOn': 'TGLExt/PIgualNP.lean',
370946                           'TGLExt.PIgualNP.Problema.ctorIdx': 'TGLExt/PIgualNP.lean',
370947                           'TGLExt.PIgualNP.Problema.mk': 'TGLExt/PIgualNP.lean',
370948                           'TGLExt.PIgualNP.Problema.mk._flat_ctor': 'TGLExt/PIgualNP.lean',
370949                           'TGLExt.PIgualNP.Problema.mk.inj': 'TGLExt/PIgualNP.lean',
370950                           'TGLExt.PIgualNP.Problema.mk.injEq': 'TGLExt/PIgualNP.lean',
370951                           'TGLExt.PIgualNP.Problema.mk.noConfusion': 'TGLExt/PIgualNP.lean',
370952                           'TGLExt.PIgualNP.Problema.mk.sizeOf_spec': 'TGLExt/PIgualNP.lean',
370953                           'TGLExt.PIgualNP.Problema.noConfusion': 'TGLExt/PIgualNP.lean',
370954                           'TGLExt.PIgualNP.Problema.noConfusionType': 'TGLExt/PIgualNP.lean',
370955                           'TGLExt.PIgualNP.Problema.rec': 'TGLExt/PIgualNP.lean',
370956                           'TGLExt.PIgualNP.Problema.recOn': 'TGLExt/PIgualNP.lean',
370957                           'TGLExt.PIgualNP.Problema.solucao': 'TGLExt/PIgualNP.lean',
370958                           'TGLExt.PIgualNP.Problema.solucao._proof_1': 'TGLExt/PIgualNP.lean',
370959                           'TGLExt.PIgualNP.Problema.tem_solucao': 'TGLExt/PIgualNP.lean',
370960                           'TGLExt.PIgualNP.a_entrada': 'TGLExt/PIgualNP.lean',
370961                           'TGLExt.PIgualNP.a_implicacao': 'TGLExt/PIgualNP.lean',
370962                           'TGLExt.PIgualNP.as_classes_do_dicionario': 'TGLExt/PIgualNP.lean',
370963                           'TGLExt.PIgualNP.leitura_um_sse_solucao': 'TGLExt/PIgualNP.lean',
370964                           'TGLExt.PIgualNP.o_acorde_e_a_tonica': 'TGLExt/PIgualNP.lean',
370965                           'TGLExt.PIgualNP.o_dicionario': 'TGLExt/PIgualNP.lean',
370966                           'TGLExt.PIgualNP.o_gradiente_e_negativo': 'TGLExt/PIgualNP.lean',
370967                           'TGLExt.PIgualNP.o_passo': 'TGLExt/PIgualNP.lean',
370968                           'TGLExt.PIgualNP.o_polinomio_e_a_palavra': 'TGLExt/PIgualNP.lean',
370969                           'TGLExt.PIgualNP.o_problema': 'TGLExt/PIgualNP.lean',
370970                           'TGLExt.PIgualNP.p_igual_a_n_vezes_p': 'TGLExt/PIgualNP.lean',
370971                           'TGLExt.PIgualNP.p_igual_np': 'TGLExt/PIgualNP.lean',
370972                           'TGLExt.PIgualNP.p_igual_np_nas_classes_do_dicionario': 'TGLExt/PIgualNP.lean',
370973                           'TGLExt.PIgualNP.palavra_com_grau': 'TGLExt/PIgualNP.lean',
370974                           'TGLExt.PIgualNP.palavra_com_grau._proof_1_1': 'TGLExt/PIgualNP.lean',
370975                           'TGLExt.PIgualNP.resolver_e_verificar': 'TGLExt/PIgualNP.lean',
370976                           'TGLExt.PIgualNP.solucao_fixa_sse_no_nucleo': 'TGLExt/PIgualNP.lean',
370977                           'TGLExt.PIgualNP.todo_problema_esta_em_NP': 'TGLExt/PIgualNP.lean',
370978                           'TGLExt.PIgualNP.todo_problema_esta_em_P': 'TGLExt/PIgualNP.lean',
370979                           'TGLExt.PontoDeContradicao.o_boost_le_zero_antes_e_um_depois': 'TGLExt/PontoDeContradicao.lean',
370980                           'TGLExt.PontoDeContradicao.o_habitante_e_o_fock_concreto': 'TGLExt/PontoDeContradicao.lean',
370981                           'TGLExt.PontoDeContradicao.o_hamiltoniano_seleciona_a_operacao_modular': 'TGLExt/PontoDeContradicao.lean',
370982                           'TGLExt.PontoDeContradicao.o_ponto_de_contradicao': 'TGLExt/PontoDeContradicao.lean',
370983                           'TGLExt.PontoDeContradicao.o_senao_exclui_o_zero_absoluto': 'TGLExt/PontoDeContradicao.lean',
370984                           'TGLExt.PontoDeContradicao.o_um_nao_e_o_zero_absoluto': 'TGLExt/PontoDeContradicao.lean',
370985                           'TGLExt.PontoDeContradicao.o_zero_modular_inscrito_e_o_um': 'TGLExt/PontoDeContradicao.lean',
370986                           'TGLExt.TempoIgualMoeda.a_moeda_soma_o_preco_multiplica': 'TGLExt/TempoIgualMoeda.lean',
370987                           'TGLExt.TempoIgualMoeda.legislando_sem_fim': 'TGLExt/TempoIgualMoeda.lean',
370988                           'TGLExt.TempoIgualMoeda.o_pagamento_e_preco_vezes_tempo': 'TGLExt/TempoIgualMoeda.lean',
370989                           'TGLExt.TempoIgualMoeda.o_pedagio': 'TGLExt/TempoIgualMoeda.lean',
370990                           'TGLExt.TempoIgualMoeda.o_relogio_e_a_temperatura': 'TGLExt/TempoIgualMoeda.lean',
370991                           'TGLExt.TempoIgualMoeda.o_tempo_de_n_oitavas': 'TGLExt/TempoIgualMoeda.lean',
370992                           'TGLExt.TempoIgualMoeda.o_tempo_e_a_moeda': 'TGLExt/TempoIgualMoeda.lean',
370993                           'TGLExt.TempoIgualMoeda.o_tempo_e_linear_nas_oitavas': 'TGLExt/TempoIgualMoeda.lean',
370994                           'TGLExt.TempoIgualMoeda.o_verbo_no_gerundio': 'TGLExt/TempoIgualMoeda.lean',
370995                           'TGLExt.TetelestaiTerminal.a_inclinacao_modular': 'TGLExt/TetelestaiTerminal.lean',
370996                           'TGLExt.TetelestaiTerminal.a_poda': 'TGLExt/TetelestaiTerminal.lean',
370997                           'TGLExt.TetelestaiTerminal.a_quitacao': 'TGLExt/TetelestaiTerminal.lean',
370998                           'TGLExt.TetelestaiTerminal.basta': 'TGLExt/TetelestaiTerminal.lean',
370999                           'TGLExt.TetelestaiTerminal.card_chainIdx': 'TGLExt/TetelestaiTerminal.lean',
371000                           'TGLExt.TetelestaiTerminal.card_chainIdx._f': 'TGLExt/TetelestaiTerminal.lean',
371001                           'TGLExt.TetelestaiTerminal.card_chainIdx.match_1_1': 'TGLExt/TetelestaiTerminal.lean',
371002                           'TGLExt.TetelestaiTerminal.nao_precisa_de_cem_por_cento': 'TGLExt/TetelestaiTerminal.lean',
371003                           'TGLExt.TetelestaiTerminal.o_que_resta_sem_traco_paga': 'TGLExt/TetelestaiTerminal.lean',
371004                           'TGLExt.TetelestaiTerminal.o_tamanho_e_o_custo': 'TGLExt/TetelestaiTerminal.lean',
371005                           'TGLExt.TetelestaiTerminal.o_tempo_de_ler_a_torre': 'TGLExt/TetelestaiTerminal.lean',
371006                           'TGLExt.TetelestaiTerminal.o_terminal_e_a_leitura_nao_o_fim_do_decaimento': 'TGLExt/TetelestaiTerminal.lean',
371007                           'TGLExt.TetelestaiTerminal.o_um_sozinho_nao_se_mede': 'TGLExt/TetelestaiTerminal.lean',
371008                           'TGLExt.TetelestaiTerminal.o_zero_absoluto_e_do_infinito': 'TGLExt/TetelestaiTerminal.lean',
371009                           'TGLExt.TetelestaiTerminal.relacao_sem_peso_e_a_origem_da_mentira': 'TGLExt/TetelestaiTerminal.lean',
371010                           'TGLExt.TetelestaiTerminal.tetelestai': 'TGLExt/TetelestaiTerminal.lean'},
371011   'n_declarations_public': 80,
371012   'excluidas_auxiliares': {'n': 9, 'por_classe': {'proof_simp_match_sunfold': 9, 'eq': 0, 'congr_simp': 0}},
371013   'expected_ladder': 35449,
371014   'baseline': {'version': 'v407',
371015                'sha256': '833121339e649f7171e2eccca1a19b3a1564aa306a787ed8cea76ded0fdf3475',
371016                'gate_verdict': 'TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE',
371017                'ladder': 11958},
371018   'chaves': [],
````
