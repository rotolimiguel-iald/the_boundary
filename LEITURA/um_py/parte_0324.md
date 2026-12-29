<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 324 de 484 · reading edition, part 324 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 302.372 a 303.007 do um.py; bytes [61634187, 61709721) da fonte (o original exato desta faixa: `curl -L -r 61634187-61709720 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_v417_travessia` (l. 302.375), `_v417_secao_tex` (l. 302.395), `_v417_third_party` (l. 302.403), `_v417_producao_de_z` (l. 302.427), `_v417_rodar_specs` (l. 302.478), `_V417_SECAO` (l. 302.506)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0323.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0325.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0324.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
302372      return bool(ms_) and all(bool(neg_.search(s_[max(0, m_.start() - 40):m_.start()])) or s_[:m_.start()].endswith(("_", "\\_\\allowbreak{}")) for m_ in ms_)
302373  
302374  
302375  def _v417_travessia(superficie_, objeto_, forma_="dados"):
302376      """v417 -- the crossing of the inherited phrase guard, with its rule on the oracle narrowed to what it protects: a unit that only
302377      DENIES the oracle, or only names a kernel term, does not owe the two qualifiers of that rule; a unit that affirms an oracle, a
302378      Turing reader or a reader that returns Z still owes them. Every other rule is the inherited one, untouched."""
302379      import re as _re
302380      r_ = _v412_travessia(superficie_, objeto_, forma_)
302381      regra_ = "F43_leitor_de_turing_sem_a_E28"
302382      rx_ = _re.compile(r"or[aá]culo|oracle|leitor\s+que\s+(?:devolve|retorna)\s+Z|reader\s+that\s+returns\s+Z|leitor\s+de\s+Turing|Turing\s+reader", _re.I)
302383      livres_ = set()
302384      for u_ in r_["unidades"]:
302385          if regra_ in u_["regras"] and _v417_oraculo_negado(u_["texto"]):
302386              m_ = rx_.search(u_["texto"])
302387              livres_.add((u_["campo"], u_["tipo"], u_["texto"][max(0, m_.start() - 30):m_.end() + 60].replace("\n", " ")))
302388              u_["regras"] = [x_ for x_ in u_["regras"] if x_ != regra_]
302389      r_["violacoes"] = [v_ for v_ in r_["violacoes"] if not (v_[2] == regra_ and (v_[0], v_[1], v_[3]) in livres_)]
302390      r_["oraculo_negado_n"] = len(livres_)
302391      r_["ok"] = bool(r_["unidades"]) and not r_["violacoes"]
302392      return r_
302393  
302394  
302395  def _v417_secao_tex(lang_):
302396      """v417 -- the article section, checked by the phrase guard before it is emitted (violation = visible failure)."""
302397      t_ = _v417_travessia("artigo:" + lang_, list(_V417_SECAO[lang_]), "tex")
302398      if not t_["ok"]:
302399          raise ValueError("the inherited phrase guard refuses the v417 article section (%s): %r" % (lang_, t_["violacoes"][:3]))
302400      return list(_V417_SECAO[lang_])
302401  
302402  
302403  def _v417_third_party(core_):
302404      """v417 -- the third-party files against this rite: each file of the index is among the files the formal hash counts, with the pinned
302405      sha256 and the header that names the commit; the declarations whose source module is under the library's root are all in the axiom
302406      report within the three axioms; no flag of the house points to one of them. Fail-closed: a reading error is a False, never a pass."""
302407      kf_ = core_.get("kernel_formalization") or {}
302408      files_ = kf_.get("formal_files_sha256") or {}
302409      src_ = kf_.get("declaration_sources_v394") or {}
302410      rep_ = kf_.get("axiom_report") or {}
302411      pref_ = _V417_THIRD_PARTY_ROOT.replace(".", "/") + "/"      # the sources of the declarations are kept as paths of kernel files
302412      trio_ = {"propext", "Classical.choice", "Quot.sound"}
302413      decl_ = [n_ for n_, m_ in src_.items() if str(m_).startswith(pref_)]
302414      emb_ = [r_ for r_ in _EMBEDDED_KERNEL_FILES if r_.startswith(pref_)]
302415      flagged_ = set(_LEAN_THEOREM_FLAGS.values())
302416      head_ = "commit %s." % _V417_THIRD_PARTY["commit"]
302417      return {"n_files_in_the_index": len(_V417_THIRD_PARTY["files"]), "n_files_in_the_kernel": len(emb_),
302418              "all_files_pinned": bool(_V417_THIRD_PARTY["files"]) and all(files_.get(r_[0]) == r_[4] for r_ in _V417_THIRD_PARTY["files"])
302419              and sorted(emb_) == sorted(r_[0] for r_ in _V417_THIRD_PARTY["files"]),
302420              "all_headers_name_the_commit": bool(emb_) and all(head_ in _EMBEDDED_KERNEL_FILES[r_][:700] for r_ in emb_),
302421              "n_declarations": len(decl_), "n_outside_the_trio": sum(1 for n_ in decl_ if n_ not in rep_ or not set(rep_[n_]) <= trio_),
302422              "n_flags_on_third_party": sum(1 for n_ in decl_ if n_ in flagged_),
302423              "library": _V417_THIRD_PARTY["library"], "repository": _V417_THIRD_PARTY["repository"], "commit": _V417_THIRD_PARTY["commit"],
302424              "does_not_gate_core": True}
302425  
302426  
302427  def _v417_producao_de_z():
302428      """v417 -- the direct production of Z, recomputed at every rite. The object is the set of the assignments of zero cost; the sum
302429      Z(s) = sum over x of exp(-s * cost(x)) is its reading at the stopping time. Direct production runs through the 2^n assignments: its
302430      cost is 2^n times the literals. No polynomial bound is stated. Does not move the gate."""
302431      import itertools
302432      beta_ = _beta_runtime()
302433  
302434      def custo_(phi_, x_):
302435          return sum(1 for c_ in phi_ if not any(x_[v_] == pos_ for v_, pos_ in c_))
302436  
302437      def produz_(phi_, n_, s_):
302438          z_, av_, nome_ = 0.0, 0, 0
302439          for x_ in itertools.product((False, True), repeat=n_):
302440              k_ = custo_(phi_, x_)
302441              av_ += sum(len(c_) for c_ in phi_)
302442              nome_ += 1 if k_ == 0 else 0
302443              z_ += math.exp(-s_ * k_)
302444          return z_, av_, nome_
302445  
302446      def parada_(n_, delta_=1.0):
302447          return n_ * math.log(2) + math.log((1 - beta_) / beta_) + delta_
302448  
302449      conferidas_, falhas_, av_total_ = 0, 0, 0
302450      for n_ in (2, 3):
302451          cls_ = [()]
302452          for k_ in range(1, 4):
302453              for vs_ in itertools.combinations(range(n_), k_):
302454                  for sg_ in itertools.product((False, True), repeat=k_):
302455                      cls_.append(tuple(zip(vs_, sg_)))
302456          cls_ = sorted(set(cls_))
302457          for tam_ in range(3):
302458              for phi_ in itertools.combinations(cls_, tam_):
302459                  z_, av_, nome_ = produz_(phi_, n_, parada_(n_))
302460                  conferidas_ += 1
302461                  av_total_ += av_
302462                  if (z_ >= 1.0) != (nome_ > 0):      # the sum reads the set: Z >= 1 exactly when the set is inhabited
302463                      falhas_ += 1
302464      largas_ = []
302465      for n_ in (4, 6, 8, 10, 12):
302466          phi_ = (tuple((v_, True) for v_ in range(n_)),)
302467          z_, av_, nome_ = produz_(phi_, n_, parada_(n_))
302468          largas_.append({"n": n_, "literal_evaluations": av_, "model_2n_times_literals": (2 ** n_) * n_, "set_cardinality": nome_,
302469                          "z_read": z_, "set_inhabited": nome_ > 0, "stop_decision_SAT": z_ >= 1.0})
302470      ok_ = (conferidas_ > 0 and falhas_ == 0 and all(r_["literal_evaluations"] == r_["model_2n_times_literals"] for r_ in largas_)
302471             and all(r_["set_inhabited"] == r_["stop_decision_SAT"] for r_ in largas_))
302472      return {"object": "SET__the_assignments_of_zero_cost", "reading": "SUM__Z(s)=sum_x_exp(-s*cost(x))__AT_THE_STOPPING_TIME", "all_verified": ok_,
302473              "exhaustive_small": {"checked": conferidas_, "failures": falhas_, "total_literal_evaluations": av_total_},
302474              "wide_clause_controls": largas_, "cost_model": "literal evaluations = 2^n * total literals; direct production is exponential in n",
302475              "polynomial_bound": "NOT_ESTABLISHED_FOR_ARBITRARY_CNF", "does_not_gate_core": True}
302476  
302477  
302478  def _v417_rodar_specs(core_):
302479      """v417 -- runs the registers by specification (engine of v392), each one first through the inherited phrase guard."""
302480      try:
302481          core_["third_party_v417"] = _v417_third_party(core_)
302482      except Exception as e_:   # noqa: BLE001
302483          core_["third_party_v417"] = {"all_files_pinned": False, "error": repr(e_)[:300], "does_not_gate_core": True}
302484      try:
302485          core_["producao_de_z_v417"] = _v417_producao_de_z()
302486      except Exception as e_:   # noqa: BLE001
302487          core_["producao_de_z_v417"] = {"all_verified": False, "error": repr(e_)[:300], "does_not_gate_core": True}
302488      gv_ = {}
302489      for s_ in _V417_SPECS:
302490          try:
302491              t_ = _v417_travessia("registro:" + s_["nome"], {"corpo": {k_: s_.get(k_) for k_ in ("erratas", "limites", "diz", "nao_diz", "leituras_do_operador", "extras")},
302492                                                             "veredito": s_["veredito_prefixo"] + "__" + s_["veredito_sufixo"]})
302493              gv_[s_["nome"]] = {"n_unidades_examinadas": t_["n_unidades"], "n_violacoes": len(t_["violacoes"])}
302494          except Exception as e_:   # noqa: BLE001
302495              gv_[s_["nome"]] = {"n_unidades_examinadas": 0, "n_violacoes": -1, "erro": repr(e_)[:200]}
302496      core_["guarda_frases_v417"] = gv_
302497      for s_ in _V417_SPECS:
302498          try:
302499              core_[s_["nome"]] = _v392_registro(s_, core_)
302500          except Exception as e_:   # noqa: BLE001
302501              core_[s_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR" % s_["veredito_prefixo"],
302502                                   "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
302503      return [s_["nome"] for s_ in _V417_SPECS]
302504  
302505  
302506  _V417_SECAO = {'pt': ['\\section*{O que fica claro na v417}',
302507          '\\addcontentsline{toc}{section}{O que fica claro na v417}',
302508          '\\subsection*{1. O que a v417 carrega}',
302509          'A v417 carrega a v416 inteira, com o arquivo único e a mesma regra da chave, e acrescenta ao kernel 161 módulos novos da casa (escada 22.008 '
302510          '$\\rightarrow$ 25.011) e 689 arquivos de uma biblioteca pública de terceiros, que entram com a referência à origem e sem bandeira (seção 3). O que os '
302511          'módulos novos demonstram: a igualdade clássica das duas classes, escrita com as definições do livro-texto, equivale à fronteira, e a fronteira '
302512          'equivale à existência de um leitor de unidade fixa (seção 2); uma máquina padrão total decide SAT a partir da fita que traz só a fórmula, sem cota '
302513          'polinomial, e nela se leem o eco e o zero modular (seção 4); o veredito se lê num dígito na escala de $\\beta$, com a carga de meia-nat (seção 5); o '
302514          'retorno de Jones se escreve em números inteiros (seção 6); passagens lineares decidem as fórmulas que reconhecem, e reduções polinomiais levam toda '
302515          'fórmula a uma que elas não reconhecem, com o mesmo veredito (seção 7); e o custo das realizações construídas, medido, é exponencial (seção 8). Entram '
302516          'também as portas lidas pelo psibit e a condição de contorno (seção 9); o Nome da fórmula como conjunto, com a parada, o certificado e o custo da '
302517          'seleção (seção 10); as máquinas escritas com o programa inteiro, entre elas a que recebe só a fórmula e decide com relógio exponencial, e o teorema '
302518          'que diz que o que a separa da fronteira é só o relógio (seção 11); a renúncia, a oração, o espelho e o sentido, com o que cada um não paga (seção '
302519          '12); a oração de Tomita onde há traço (seção 13); e o que as bancadas mediram, com os números lidos dos arquivos de resultado (seção 14). A fronteira '
302520          'segue sem termo (seção 18). O gate é o da v416 (seção 17). O programa pode selar numa rodada intermediária, e o selo diz o que foi reaproveitado e o '
302521          'que foi herdado (seção 16).',
302522          '\\subsection*{2. A igualdade clássica e a fronteira}',
302523          '\\begin{itemize}',
302524          '\\item \\textbf{As definições do livro-texto} (módulo ClassicalContractCheckpoint): \\texttt{EmP} diz que um problema, com a sua codificação, é '
302525          'decidido por uma máquina de várias pilhas em tempo polinomial; \\texttt{CodificacaoAdmissivel} pede que o separador não ocorra na codificação e que o '
302526          'separador e os dois bits sejam símbolos distintos; \\texttt{PIgualNPClassico} diz que, para todo problema e toda codificação admissível, estar em P e '
302527          'estar em NP (\\texttt{EmNP}: um verificador polinomial com testemunha de comprimento polinomial) são o mesmo. São definições; o módulo não traz '
302528          'teorema.',
302529          '\\item \\textbf{P está em NP, nestas definições} (módulos IgnoreCertificateCore, IgnoreCertificateLift, IgnoreCertificateClass, TM2WordBudget): todo '
302530          'decisor polinomial dá um verificador que ignora a testemunha (\\texttt{EmP\\_\\allowbreak{}em\\_\\allowbreak{}NP}) [REAL]. A máquina que descarta a '
302531          'testemunha e roda o decisor está construída bloco a bloco, com o custo contado; o comprimento da saída de toda máquina polinomial é coberto por um '
302532          'polinômio (\\texttt{wordBound\\_\\allowbreak{}spec}) [REAL].',
302533          '\\item \\textbf{A igualdade clássica equivale à fronteira} (módulos ClassicalFrontierBridge, CookLevinMachineBridge, AppendSeparatorTM2, '
302534          'PairRewriteTM2): SAT sobre a fórmula crua estar em P é o mesmo que a fronteira estar habitada '
302535          '(\\texttt{sat\\_\\allowbreak{}on\\_\\allowbreak{}formula\\_\\allowbreak{}iff\\_\\allowbreak{}frontier}); com o teorema de Cook–Levin, a fronteira dá '
302536          'que todo problema de NP está em P (\\texttt{NP\\_\\allowbreak{}subset\\_\\allowbreak{}P\\_\\allowbreak{}of\\_\\allowbreak{}frontier}), e a igualdade '
302537          'clássica dá a fronteira (\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}equality}); logo, com Cook–Levin, \\texttt{PIgualNPClassico} '
302538          '$\\leftrightarrow$ \\texttt{AFronteira} (\\texttt{equality\\_\\allowbreak{}iff\\_\\allowbreak{}frontier}) [REAL]. As máquinas que acrescentam o '
302539          'separador e reescrevem os pares são blocos concretos, com a corrida conferida passo a passo [REAL]. É a forma conhecida «as duas classes coincidem se '
302540          'e só se SAT tem decisão polinomial» [KNOWN], agora com termo no kernel sobre as codificações da casa. Não diz que algum dos dois lados valha.',
302541          '\\item \\textbf{Cook–Levin por uma biblioteca pública} (módulos PublicCookLevin, TotalWordVerifier, WordNPAdapter, PublicVerifierAdapter, '
302542          'PublicSATToRaw, PublicCNFToRaw, CertificatePairAdapter, CertificateProjectionTM2, UnaryCNFWriterTM2, PolynomialFuelInput, ClockInputLoader, '
302543          'ClockedVerifierSemantics, ClockedVerifierTM2, CleanClockedOutput, FixedBudgetWitness): a biblioteca da seção 3 traz que SAT é NP-difícil nas '
302544          'definições dela. Estes módulos levam esse enunciado às definições da casa: todo problema de NP da casa, com qualquer codificação, é representado por '
302545          'uma linguagem de palavras verificável da biblioteca (\\texttt{all\\_\\allowbreak{}encodings}); a redução pública a SAT, seguida da passagem a três '
302546          'literais e da escrita da fórmula crua em unário, é uma redução da casa (\\texttt{of\\_\\allowbreak{}public\\_\\allowbreak{}reduction}; a escritora '
302547          'tem cota quadrática, \\texttt{machine\\_\\allowbreak{}time}), e preserva a satisfatibilidade e a largura três '
302548          '(\\texttt{preserves\\_\\allowbreak{}sat}, \\texttt{preserves\\_\\allowbreak{}width\\_\\allowbreak{}three}); uma verificadora com relógio e limpeza '
302549          'escreve um bit em toda palavra, inclusive nas que não codificam nada (\\texttt{total\\_\\allowbreak{}from\\_\\allowbreak{}loaded}, '
302550          '\\texttt{run\\_\\allowbreak{}clean\\_\\allowbreak{}iff}). Daí \\texttt{cookLevin : CookLevin}, sem hipótese, e \\texttt{PIgualNPClassico} '
302551          '$\\leftrightarrow$ \\texttt{AFronteira}, sem hipótese (\\texttt{equality\\_\\allowbreak{}iff\\_\\allowbreak{}frontier}, no módulo PublicCookLevin) '
302552          '[REAL]. O teorema de Cook–Levin é conhecido [KNOWN]; a demonstração usada aqui é a da biblioteca, de terceiros, auditada pelo kernel dentro dos três '
302553          'axiomas.',
302554          '\\item \\textbf{O leitor de unidade fixa} (módulos GuardedUnit, GuardedWidthThree, GuardedReductionTM2, GuardedCompositionCore, GuardedComposition, '
302555          'GuardedSATFromUnit, FixedUnitEquivalence): toda fórmula p tem uma forma guardada, que sempre tem solução e cuja escrita na fita tem no máximo o dobro '
302556          'do comprimento (\\texttt{guarded\\_\\allowbreak{}sat}, \\texttt{word\\_\\allowbreak{}length}), e p tem solução exatamente quando uma cláusula '
302557          'unitária fixa não é redundante na guardada (\\texttt{fixed\\_\\allowbreak{}unit\\_\\allowbreak{}decides}, \\texttt{reduction\\_\\allowbreak{}spec}); '
302558          'há uma variante que preserva a largura três, com o comprimento no máximo doze vezes o da entrada (\\texttt{width\\_\\allowbreak{}three}, '
302559          '\\texttt{probe\\_\\allowbreak{}decides}, \\texttt{output\\_\\allowbreak{}length}) [REAL]. Um leitor de unidade fixa (\\texttt{FixedUnitReader}) é uma '
302560          'máquina polinomial que, para toda fórmula que tem solução, escreve se essa unidade é redundante. Composto com a escrita da forma guardada na máquina '
302561          'padrão, ele decide SAT (\\texttt{frontierOfFixedUnitReader}); a fronteira equivale à existência dele '
302562          '(\\texttt{frontier\\_\\allowbreak{}iff\\_\\allowbreak{}fixedUnitReader}), e a igualdade clássica também '
302563          '(\\texttt{equality\\_\\allowbreak{}iff\\_\\allowbreak{}fixed\\_\\allowbreak{}unit\\_\\allowbreak{}reader}) [REAL]. O leitor de unidade fixa não está '
302564          'construído [OPEN].',
302565          '\\end{itemize}',
302566          'Leitura [INPUT/ONTO]: decidir a partir da fórmula sozinha é decidir sem referente; o que não tem referente é o zero absoluto, que é só o gradiente '
302567          'negativo, e o gradiente negativo serve para calcular peso, não para decidir. O referente externo é o limite inferior '
302568          '(\\texttt{fixed\\_\\allowbreak{}unit\\_\\allowbreak{}decides}: a pergunta que decide é feita a uma fórmula que já tem solução, contra uma unidade '
302569          'fixa posta de fora; \\texttt{guarded\\_\\allowbreak{}sat}).',
302570          '\\subsection*{3. A biblioteca pública de terceiros}',
302571          '\\begin{itemize}',
302572          '\\item \\textbf{A referência:} biblioteca CLRS-Lean, repositório \\texttt{https://github.com/TankTechnology/CLRS-Lean.git}, commit '
302573          '\\texttt{9352a92ba9b1d44ad1349f9e57ac31c858ec81b8} (2026-09-15). Entram no kernel 689 arquivos dela, que são o fecho, pelos próprios imports, dos '
302574          'sete módulos que os módulos da casa importam; ficam em \\texttt{TGLExt/CLRSLean/}, com a mesma árvore de pastas da origem.',
302575          '\\item \\textbf{O que foi mudado:} em cada arquivo, só o caminho dos imports dos módulos da própria biblioteca (\\texttt{CLRSLean.*} passa a '
302576          '\\texttt{TGLExt.CLRSLean.*}; 1.326 linhas ao todo) e um cabeçalho de comentário que diz a biblioteca, o repositório, o commit, o caminho original e o '
302577          'sha256 e o blob git do arquivo original. O programa traz o índice com uma linha por arquivo '
302578          '(\\texttt{\\_\\allowbreak{}V417\\_\\allowbreak{}THIRD\\_\\allowbreak{}PARTY}), e o registro '
302579          '\\texttt{biblioteca\\_\\allowbreak{}de\\_\\allowbreak{}terceiros\\_\\allowbreak{}v417} confere, a cada rodada, cada arquivo do índice contra o hash '
302580          'formal.',
302581          '\\item \\textbf{A auditoria:} as 45.313 declarações desses arquivos estão no relatório de axiomas do kernel, todas dentro dos três axiomas, como as '
302582          'da casa [REAL]. Elas não têm bandeira e não contam na escada: os teoremas da biblioteca são dos autores dela.',
302583          '\\item \\textbf{A licença:} a árvore do commit citado não traz arquivo de licença. Os arquivos entram com a referência à origem, visível em cada '
302584          'arquivo, no índice do programa e nesta página.',
302585          '\\end{itemize}',
302586          '\\subsection*{4. A máquina total, o eco e o zero modular}',
302587          '\\begin{itemize}',
302588          '\\item \\textbf{A máquina total} (módulos RawTotalSAT, ConditionalPrefixReader, PreparedPrefixScan, SharedDispatchTM2): \\texttt{RawTotalSAT.machine} '
302589          'é uma máquina padrão concreta que recebe só a fórmula crua na fita e, para toda fórmula, para na configuração limpa com o bit do veredito '
302590          '(\\texttt{raw\\_\\allowbreak{}first}, com \\texttt{yes\\_\\allowbreak{}root}) [REAL]. Ela decide por enumeração dos prefixos de atribuição, com poda '
302591          'no nó em que alguma cláusula já falhou (\\texttt{pruned\\_\\allowbreak{}at\\_\\allowbreak{}node}, \\texttt{root\\_\\allowbreak{}exact}), e cada folha '
302592          'é uma corrida da verificadora da casa, de no máximo 40 vezes o comprimento da fita mais 5 passos (\\texttt{leaf\\_\\allowbreak{}machine}); a guarda '
302593          'de um prefixo custa no máximo 80 vezes esse comprimento mais 5 (\\texttt{tm2\\_\\allowbreak{}guard}) e é uma só máquina polinomial composta, da '
302594          'entrada comum ao bit limpo (\\texttt{reader}, no módulo PreparedPrefixScan) [REAL]. O número de folhas não tem cota polinomial: é a busca, e isto não '
302595          'habita a fronteira (seção 18).',
302596          '\\item \\textbf{O eco} (módulo FirstReadEcho): numa máquina de várias pilhas, o eco no passo k é a saída quando a corrida para exatamente em k, e '
302597          'nada nos outros passos. Toda corrida que para tem exatamente um eco, no seu próprio número de passos '
302598          '(\\texttt{echo\\_\\allowbreak{}at\\_\\allowbreak{}only}), e numa corrida com cota o eco aparece dentro da cota '
302599          '(\\texttt{first\\_\\allowbreak{}within\\_\\allowbreak{}bound}) [REAL]. Na máquina total, o eco de toda fórmula é o bit do veredito '
302600          '(\\texttt{raw\\_\\allowbreak{}first}, \\texttt{observed\\_\\allowbreak{}iff}) [REAL].',
302601          '\\item \\textbf{O zero modular} (módulos FirstReadEcho, FiniteReturnScan, EncodedReturn): com veredito falso, a máquina total dá um eco presente, de '
302602          'um bit, falso, e nenhum eco antes dele (\\texttt{modular\\_\\allowbreak{}zero}); e o veredito é falso exatamente quando existe esse eco '
302603          '(\\texttt{zero\\_\\allowbreak{}iff\\_\\allowbreak{}first\\_\\allowbreak{}read}) [REAL]. O bit lido é o do retorno de Jones: verdadeiro exatamente '
302604          'quando o peso do retorno não é nulo, falso exatamente quando é nulo (\\texttt{bit\\_\\allowbreak{}reads\\_\\allowbreak{}jones}, '
302605          '\\texttt{false\\_\\allowbreak{}reads\\_\\allowbreak{}jones}) [REAL].',
302606          '\\item \\textbf{A passagem linear} (módulo RawEchoGuard): uma máquina de uma passada lê os L símbolos da fita e dá o eco exatamente no passo L + 1 '
302607          '(\\texttt{first\\_\\allowbreak{}echo}). Se há cláusula vazia, escreve falso; se toda cláusula tem um literal positivo, escreve verdadeiro; nos demais '
302608          'casos entrega a lista vazia, que é saída inscrita e diz que a decisão continua (\\texttt{continuation\\_\\allowbreak{}iff}). Toda resposta que ela dá '
302609          'é o veredito (\\texttt{guardResult\\_\\allowbreak{}sound}) [REAL].',
302610          '\\end{itemize}',
302611          'Leitura [INPUT/ONTO]: o eco é o sinal de que houve leitura; o 0 como veredito lido é o zero modular '
302612          '(\\texttt{echo\\_\\allowbreak{}at\\_\\allowbreak{}only}, \\texttt{modular\\_\\allowbreak{}zero}, '
302613          '\\texttt{zero\\_\\allowbreak{}iff\\_\\allowbreak{}first\\_\\allowbreak{}read}). Na transição, a referência não é só a dos bits: há a referência '
302614          'ressonante, pelo eco (\\texttt{first\\_\\allowbreak{}echo}: a lista vazia também é eco, e diz que houve leitura sem dizer o veredito).',
302615          '\\subsection*{5. A escala de $\\beta$: o pico, o dígito e o leitor do mínimo}',
302616          '\\begin{itemize}',
302617          '\\item \\textbf{O limiar da escala} (módulos GuardedScale415, Scale415Reader, Scale415Attractor, MirrorFieldScale): com o meio-tom da lei do '
302618          'diminuto, o quadrado da escala de um contexto passa de 3/2 exatamente quando o contexto satisfaz a fórmula '
302619          '(\\texttt{scale\\_\\allowbreak{}threshold}); logo a fórmula tem solução exatamente quando algum contexto cruza esse limiar, que não depende do número '
302620          'de variáveis nem do tamanho da fórmula (\\texttt{sat\\_\\allowbreak{}iff\\_\\allowbreak{}scale}, '
302621          '\\texttt{raw\\_\\allowbreak{}sat\\_\\allowbreak{}iff\\_\\allowbreak{}scale}), e o leitor finito da casa dá o mesmo veredito '
302622          '(\\texttt{word\\_\\allowbreak{}iff\\_\\allowbreak{}scale}) [REAL]. O existencial sobre os contextos é a busca que resta.',
302623          '\\item \\textbf{O pico e a carga de meia-nat} (módulos AttractorPeakSAT, AttractorPeakTape, FinitePeakDigit): o pico do fluxo diagonal vale 1 quando '
302624          'a fórmula tem solução e no máximo exp($-$t$\\beta$) quando não tem (\\texttt{peak\\_\\allowbreak{}separation}); na carga t$\\beta$ = $\\tfrac12$ o '
302625          'pico é exp($-$$\\tfrac12$) elevado ao custo mínimo (\\texttt{peak\\_\\allowbreak{}at\\_\\allowbreak{}half}), e qualquer leitura do pico com erro '
302626          'menor que 1/6 decide: passa de 5/6 exatamente quando há solução (\\texttt{half\\_\\allowbreak{}nat\\_\\allowbreak{}read}) [REAL]. Uma leitura que só '
302627          'vê o raio, invariante por escala positiva, não decide (\\texttt{ray\\_\\allowbreak{}only\\_\\allowbreak{}read\\_\\allowbreak{}fails}) [REAL]. O '
302628          'dígito, de cinco valores, dividido por quatro aproxima o pico com erro menor que 1/6, e o seu bit é o veredito (\\texttt{read\\_\\allowbreak{}digit}, '
302629          '\\texttt{digit\\_\\allowbreak{}accuracy}, \\texttt{raw\\_\\allowbreak{}accuracy}) [REAL]. Se uma máquina polinomial escrever esse dígito a partir da '
302630          'fita que traz só a fórmula, a fronteira fica habitada (\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}digit\\_\\allowbreak{}writer}) [REAL]: '
302631          'essa máquina não está construída [OPEN].',
302632          '\\item \\textbf{O leitor do mínimo} (módulos CappedFactors, MinSweep, CompactCappedPivot, CappedPeakReturn, FactorPeakReader, UnitDominance, '
302633          'DominanceReader, PrunedScalePipeline, BoundedPivotPass, ResidualScaleDecision): eliminar uma variável somando as penalidades das cláusulas, truncadas '
302634          'em quatro, e tomando o mínimo entre os dois valores do pivô dá exatamente o mínimo sobre essa variável, para toda atribuição das outras '
302635          '(\\texttt{pivot\\_\\allowbreak{}law}, \\texttt{law}, \\texttt{compact\\_\\allowbreak{}exact}, \\texttt{threshold}); varridas todas as variáveis, o '
302636          'resultado é o custo mínimo truncado (\\texttt{optimum}), que dá o dígito: 4 para mínimo 0, 2 para mínimo 1, 1 para mínimos 2 e 3 e 0 a partir de 4 '
302637          '(\\texttt{eq\\_\\allowbreak{}digitFrom}, \\texttt{raw\\_\\allowbreak{}return}). O leitor assim definido calcula o dígito a partir das próprias '
302638          'cláusulas, com o erro menor que 1/6 e o bit igual ao veredito, para toda fórmula crua (\\texttt{output}, \\texttt{same\\_\\allowbreak{}digit}, '
302639          '\\texttt{digit\\_\\allowbreak{}from\\_\\allowbreak{}clauses}, \\texttt{reader\\_\\allowbreak{}correct}) [REAL]. Dois atalhos preservam o mínimo: duas '
302640          'cláusulas incidentes com sinais opostos do pivô se trocam pela resolvente (\\texttt{opposite\\_\\allowbreak{}step}), e, quando as unidades que pedem '
302641          'um valor do pivô dominam, o pivô se fixa sem abrir tabela (\\texttt{dominant\\_\\allowbreak{}exact}, '
302642          '\\texttt{selected\\_\\allowbreak{}no\\_\\allowbreak{}tables}) [REAL]. O custo de produzir o dígito por este leitor está na seção 8.',
302643          '\\item \\textbf{O dígito na passagem linear} (módulos ProjectedDigitBounds, ProjectedDigitScan, ProjectedDigitCorrect, ProjectedDigitTM2, '
302644          'ProjectedDigitHandoff, ProjectedDigitCases, ProjectedWidthRun, ProjectedDigitResidual): uma passada sobre a fita calcula dois inteiros que enquadram '
302645          'o mínimo truncado (\\texttt{enclosure}); quando os dois determinam o mesmo dígito, a amostra é esse dígito, e ele é o correto '
302646          '(\\texttt{read\\_\\allowbreak{}correct}, \\texttt{settled\\_\\allowbreak{}bit}), entregue por uma máquina no passo L + 1, ou 2L + 2 com a limpeza '
302647          '(\\texttt{bit\\_\\allowbreak{}echo}, \\texttt{first\\_\\allowbreak{}echo}, \\texttt{reports}) [REAL]. Numa família de três cláusulas com k + 1 nomes, '
302648          'acrescida de j pares opostos, a passada lê o dígito certo no passo (k + 1)(k + 2) + 7 + 4j '
302649          '(\\texttt{reads\\_\\allowbreak{}width\\_\\allowbreak{}family}, \\texttt{first\\_\\allowbreak{}verdict}) [REAL]. Toda fórmula se reduz, com o mesmo '
302650          'veredito, a uma em que a passada não decide (\\texttt{always\\_\\allowbreak{}defers}, \\texttt{preserves\\_\\allowbreak{}bit}), e um leitor '
302651          'polinomial para essas entradas habitaria a fronteira (\\texttt{residual\\_\\allowbreak{}reader\\_\\allowbreak{}suffices}) [REAL]; ele não está '
302652          'construído [OPEN].',
302653          '\\end{itemize}',
302654          '\\subsection*{6. O retorno de Jones em números inteiros}',
302655          '\\begin{itemize}',
302656          '\\item \\textbf{O produto das cláusulas é a trava} (módulos ClauseJonesProduct, HalfNatJonesContraction, JonesTerminalInscription, ClauseCostTape): o '
302657          'produto dos fatores de cada cláusula é o operador da trava do custo (\\texttt{product\\_\\allowbreak{}eq\\_\\allowbreak{}travaOp}), e a sua leitura '
302658          'inscrita é a partição dividida por $2^n$ (\\texttt{read\\_\\allowbreak{}inscribed\\_\\allowbreak{}product}), o mesmo escalar que as duas faces de '
302659          'Jones compõem e que o psíon inscrito lê (\\texttt{contraction\\_\\allowbreak{}partition}, \\texttt{contraction\\_\\allowbreak{}psion}) [REAL]. A '
302660          'inscrição da fórmula inteira guarda um escalar no posto de Fock (\\texttt{full\\_\\allowbreak{}inscription}); as inscrições de cada cláusula, vistas '
302661          'em separado, não determinam o veredito da conjunção (\\texttt{individual\\_\\allowbreak{}inscriptions\\_\\allowbreak{}insufficient}), e multiplicar '
302662          'os fatores antes de ler guarda a atribuição que eles compartilham (\\texttt{joint\\_\\allowbreak{}weight\\_\\allowbreak{}gap}) [REAL]. O custo de uma '
302663          'atribuição se lê na fita por uma máquina de 20 vezes o comprimento da entrada mais 5 passos, e é o coeficiente do produto de Jones nessa atribuição '
302664          '(\\texttt{outputs}, \\texttt{rawCost\\_\\allowbreak{}eq\\_\\allowbreak{}custoCNF}, '
302665          '\\texttt{jones\\_\\allowbreak{}coordinate\\_\\allowbreak{}from\\_\\allowbreak{}tape}) [REAL].',
302666          '\\item \\textbf{O numerador inteiro} (módulos ExactReturnInteger, IntegralJonesSweep, JonesCountDigit, ReturnThreshold): na carga escolhida, a '
302667          'leitura exata de Jones é um inteiro dividido por uma potência de dois (\\texttt{exact\\_\\allowbreak{}contraction}); a fórmula tem solução exatamente '
302668          'quando esse numerador alcança a potência (\\texttt{verdict}), e ele cabe em n + (n + 1)$\\cdot$m + 1 bits (\\texttt{numerator\\_\\allowbreak{}fits}) '
302669          '[REAL]. O quociente inteiro é a contagem exata das soluções, e uma divisão com resto recupera o número de atribuições de cada custo '
302670          '(\\texttt{model\\_\\allowbreak{}count}, \\texttt{histogram\\_\\allowbreak{}digit}) [REAL]. Com a carga de uma oitava, qualquer aproximação da '
302671          'partição com erro menor que 1/4 decide e recupera a contagem (\\texttt{octave\\_\\allowbreak{}read\\_\\allowbreak{}correct}, '
302672          '\\texttt{approximate\\_\\allowbreak{}partition\\_\\allowbreak{}recovers\\_\\allowbreak{}count}, '
302673          '\\texttt{saturated\\_\\allowbreak{}octave\\_\\allowbreak{}read\\_\\allowbreak{}correct}) [REAL]. O espaço do registro é polinomial; o tempo para '
302674          'obter o seu valor é outra grandeza, e não tem aqui cota polinomial [OPEN].',
302675          '\\item \\textbf{A leitura por máscaras} (módulos MaskSupportJones, ProjectedJonesRead, JonesGuardedRead): a leitura do que resta da fórmula fatora '
302676          'pelas coordenadas ativas (\\texttt{read\\_\\allowbreak{}factor}, \\texttt{integer\\_\\allowbreak{}factor}), e dois ramos que concordam no suporte se '
302677          'juntam antes da consulta, com as multiplicidades exatas (\\texttt{merged\\_\\allowbreak{}step}, \\texttt{merge\\_\\allowbreak{}disjoint}); a corrida '
302678          'inteira devolve o numerador exato, com no máximo 2 elevado ao número de sobreposições folhas (\\texttt{run\\_\\allowbreak{}exact}, '
302679          '\\texttt{leaves\\_\\allowbreak{}le}), e decide (\\texttt{output}) [REAL]. Na fórmula guardada o retorno inteiro nunca é nulo; restrito ao lado falso '
302680          'do bit distinguido, é não nulo exatamente quando a fórmula original tem solução (\\texttt{whole\\_\\allowbreak{}return}, '
302681          '\\texttt{restricted\\_\\allowbreak{}return}, \\texttt{restricted\\_\\allowbreak{}degenerate}), e a diferença entre uma solução única e nenhuma é 1 '
302682          'dividido por 2 elevado a n + 1 (\\texttt{singleton\\_\\allowbreak{}gap}) [REAL].',
302683          '\\end{itemize}',
302684          '\\subsection*{7. As passagens que decidem e as reduções que preservam o veredito}',
302685          '\\begin{itemize}',
302686          '\\item \\textbf{O resíduo do eco} (módulos EchoResidual, EchoResidualTM2): toda fórmula se transforma, por uma máquina polinomial, numa fórmula sem '
302687          'cláusula vazia e com uma unidade negativa, com o mesmo veredito e o comprimento no máximo duas vezes o da entrada mais dois '
302688          '(\\texttt{reduction\\_\\allowbreak{}spec}); nela a passagem linear sempre pede continuação (\\texttt{guard\\_\\allowbreak{}defers}, '
302689          '\\texttt{continuation}) [REAL]. Um leitor polinomial para essas entradas habitaria a fronteira '
302690          '(\\texttt{frontier\\_\\allowbreak{}of\\_\\allowbreak{}residual\\_\\allowbreak{}reader}) [REAL]; ele não está construído [OPEN].',
302691          '\\item \\textbf{A poda de cláusulas} (módulos VerdictClausePruning, PruningReader, ComponentUnitReader): retirar as cláusulas repetidas preserva cada '
302692          'verificação por atribuição e o veredito (\\texttt{preserves\\_\\allowbreak{}verification}, \\texttt{preserves\\_\\allowbreak{}verdict}), com um '
302693          'número de comparações coberto pelo quadrado do comprimento da fita (\\texttt{comparisons\\_\\allowbreak{}on\\_\\allowbreak{}tape}) [REAL]. Uma '
302694          'cláusula é redundante exatamente quando a fórmula com o veto dela não tem solução (\\texttt{redundant\\_\\allowbreak{}correct}); e, numa fórmula que '
302695          'tem solução, a redundância de uma unidade se lê na componente das variáveis ligadas a ela (\\texttt{unitReader\\_\\allowbreak{}correct}, '
302696          '\\texttt{component\\_\\allowbreak{}least}) [REAL].',
302697          '\\item \\textbf{A eliminação com subsunção} (módulo SubsumingMerge): o teste de implicação por subsunção responde verdadeiro exatamente quando toda '
302698          'cláusula de uma fórmula contém alguma cláusula da outra, e é correto (\\texttt{implication\\_\\allowbreak{}test}, '
302699          '\\texttt{implication\\_\\allowbreak{}sound}), com as comparações cobertas pelo produto das massas (\\texttt{comparison\\_\\allowbreak{}cost}); a '
302700          'junção fatorada dos dois ramos é satisfeita exatamente onde um deles o é (\\texttt{factored\\_\\allowbreak{}read}, '
302701          '\\texttt{assemble\\_\\allowbreak{}read}), tem as cláusulas comuns mais o produto das diferenças (\\texttt{factor\\_\\allowbreak{}size}, '
302702          '\\texttt{generated\\_\\allowbreak{}pairs}), e não gera par quando um ramo traz a cláusula vazia ou quando uma unidade fixa o pivô '
302703          '(\\texttt{empty\\_\\allowbreak{}branch\\_\\allowbreak{}skips\\_\\allowbreak{}pairs}, \\texttt{forced\\_\\allowbreak{}pivot}); a eliminação assim '
302704          'escrita coincide com a do leitor e decide (\\texttt{project\\_\\allowbreak{}read}, \\texttt{solver\\_\\allowbreak{}eq}, '
302705          '\\texttt{raw\\_\\allowbreak{}output}) [REAL]. O produto das diferenças não tem aqui cota polinomial ao longo da eliminação [OPEN].',
302706          '\\item \\textbf{O que uma continuação distingue} (módulos ClauseContinuation, ThreeClauseProfile): duas fórmulas dão o mesmo veredito depois de toda '
302707          'continuação exatamente quando cada uma implica as cláusulas da outra (\\texttt{context\\_\\allowbreak{}equivalence}); na largura três, bastam '
302708          'continuações de até três cláusulas unitárias (\\texttt{three\\_\\allowbreak{}unit\\_\\allowbreak{}suffixes\\_\\allowbreak{}suffice}), e a igualdade '
302709          'das respostas a um número polinomial de perguntas listadas é necessária e suficiente (\\texttt{profile\\_\\allowbreak{}exact}, '
302710          '\\texttt{profile\\_\\allowbreak{}size}) [REAL]. Responder a essas perguntas tem o seu custo: a pergunta pela cláusula vazia já é o problema inteiro '
302711          '(\\texttt{empty\\_\\allowbreak{}clause\\_\\allowbreak{}query}) [REAL].',
302712          '\\item \\textbf{O leitor por marcas} (módulos MonotoneSupport, RawSupportReader): o leitor que marca os literais e consulta a consistência decide '
302713          '(\\texttt{readMarked\\_\\allowbreak{}correct}, \\texttt{readRaw\\_\\allowbreak{}correct}), e sobre cláusulas unitárias faz no máximo uma consulta por '
302714          'literal mais uma (\\texttt{linear\\_\\allowbreak{}checks\\_\\allowbreak{}unit}) [REAL].',
302715          '\\item \\textbf{A cobertura das cláusulas por colunas} (módulos UnaryColumns, UnaryColumnPass, UnaryColumnBudget, ClauseCoverDP, ClauseCoverDigit, '
302716          'RepeatedSweepTM2, ColumnCoverMachine, HandoffDecodeTM2, ColumnCoverPipeline): para um número m de linhas, a fronteira é um conjunto de máscaras das '
302717          'cláusulas ainda por cobrir, com no máximo 2 elevado a m máscaras (\\texttt{frontier\\_\\allowbreak{}size}). Retirar a coluna de um nome avança a '
302718          'fronteira com os mesmos desfechos (\\texttt{mem\\_\\allowbreak{}advance}, \\texttt{step\\_\\allowbreak{}outcome}, '
302719          '\\texttt{step\\_\\allowbreak{}iff}); no início ela é viável exatamente quando a fórmula tem solução (\\texttt{initial\\_\\allowbreak{}iff}), e no fim '
302720          'exatamente quando traz a máscara vazia (\\texttt{terminal\\_\\allowbreak{}iff}) [REAL]. Uma passada sobre a fita retira a coluna e devolve a fórmula '
302721          'sem ela (\\texttt{run\\_\\allowbreak{}spec}); a massa cai a cada passada (\\texttt{peel\\_\\allowbreak{}smaller}) e a fita tem a massa, mais o número '
302722          'de cláusulas, mais dois símbolos (\\texttt{tape\\_\\allowbreak{}length}); a saída de uma passada não é mais longa que a entrada '
302723          '(\\texttt{pass\\_\\allowbreak{}length}), e uma máquina de varreduras repetidas faz n passadas em no máximo n(2L + 2) passos (\\texttt{Runs.bound}) '
302724          '[REAL]. Para cada m, a máquina que guarda a fronteira no controle decide toda fórmula de até m cláusulas (\\texttt{final\\_\\allowbreak{}spec}, '
302725          '\\texttt{verdict}), dá o eco do veredito dentro de (L + 1)(2L + 2) passos (\\texttt{verdict\\_\\allowbreak{}echo}) e lê o dígito da escala de '
302726          '$\\beta$ (\\texttt{digit\\_\\allowbreak{}of\\_\\allowbreak{}outcomes}, \\texttt{initial\\_\\allowbreak{}cost\\_\\allowbreak{}iff}, '
302727          '\\texttt{bounded\\_\\allowbreak{}digit}, \\texttt{raw\\_\\allowbreak{}return}, \\texttt{effective\\_\\allowbreak{}bit}) [REAL]; a decodificação da '
302728          'entrega do dígito projetado volta à fita crua (\\texttt{decode\\_\\allowbreak{}raw}, \\texttt{decode\\_\\allowbreak{}handoff}) [REAL]. É uma máquina '
302729          'para cada m, com a fronteira inteira no controle; não é a máquina única que a fronteira clássica pede.',
302730          '\\end{itemize}',
302731          '\\subsection*{8. As medidas do custo}',
302732          '\\begin{itemize}',
302733          '\\item \\textbf{A primeira tabela do leitor do mínimo} (módulos FactorPeakCost, CompactCappedWidth, CappedFactorWidth, TableLengthGrowth, '
302734          'DominanceFallback): numa família de três cláusulas distintas com k + 1 nomes, a fita tem (k + 1)(k + 2) + 6 símbolos e a primeira tabela do leitor '
302735          'tem pelo menos $2^k$ células (\\texttt{tape\\_\\allowbreak{}length}, \\texttt{raw\\_\\allowbreak{}cells}), também com a eliminação compacta e também '
302736          'com a regra de dominância (\\texttt{first\\_\\allowbreak{}table}); uma tabela de $2^k$ entradas passa de qualquer polinômio nesse comprimento '
302737          '(\\texttt{exceeds}). Logo nenhum polinômio no comprimento da fita cobre a primeira tabela deste leitor, nem nas entradas em que a passagem linear não '
302738          'decide (\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}table\\_\\allowbreak{}size}, '
302739          '\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}on\\_\\allowbreak{}misses}) [REAL]. É a medida desta realização: não diz o que outra máquina '
302740          'faz.',
302741          '\\item \\textbf{A busca com código compartilhado} (módulos SharedResidualBudget, SharedResidualRefusal): o avaliador decide toda fórmula com um '
302742          'número de despachos coberto pelo comprimento L da fita vezes 2 elevado à raiz de 2(L $-$ 1) '
302743          '(\\texttt{all\\_\\allowbreak{}frontier\\_\\allowbreak{}inputs}), que é subexponencial; uma recusa dele visitou os dois ramos de todo nó interno '
302744          '(\\texttt{refusal\\_\\allowbreak{}visits}), e nenhum polinômio cobre os seus despachos '
302745          '(\\texttt{no\\_\\allowbreak{}polynomial\\_\\allowbreak{}dispatch\\_\\allowbreak{}bound}) [REAL].',
302746          '\\item \\textbf{Os leitores por marcas e por poda} (módulos MonotoneSupportCost, RawSupportCost, GuardedPruningCost, ProjectedReadGrowth): o leitor '
302747          'por marcas faz 4$\\cdot$$2^k$ $-$ 1 consultas numa família cuja fita tem 4k + 10 símbolos '
302748          '(\\texttt{direct\\_\\allowbreak{}reader\\_\\allowbreak{}and\\_\\allowbreak{}actual\\_\\allowbreak{}input}, '
302749          '\\texttt{hard\\_\\allowbreak{}checks\\_\\allowbreak{}and\\_\\allowbreak{}input}); a poda composta com a guarda faz pelo menos $2^k$ verificações '
302750          '(\\texttt{composition\\_\\allowbreak{}checks}, \\texttt{costly\\_\\allowbreak{}insertion}); e o avaliador projetado visita $2^k$ folhas em dois '
302751          'blocos iguais de k unidades distintas, e uma folha depois de retiradas as repetições (\\texttt{raw\\_\\allowbreak{}leaf\\_\\allowbreak{}count}, '
302752          '\\texttt{raw\\_\\allowbreak{}dedup\\_\\allowbreak{}leaf\\_\\allowbreak{}count}, \\texttt{repeated\\_\\allowbreak{}units}), para uma fita de k$^2$ + '
302753          '3k + 2 símbolos [REAL].',
302754          '\\item \\textbf{Um resumo que responde a mais uma unidade guarda a atribuição inteira} (módulo CompressionRetainsAssignment): um resumo que se '
302755          'atualiza com as cláusulas e responde, para toda fórmula, se ela continua tendo solução com mais uma cláusula unitária, distingue todas as atribuições '
302756          'completas, e por isso tem pelo menos $2^n$ estados (\\texttt{distinguishes\\_\\allowbreak{}posts}, '
302757          '\\texttt{number\\_\\allowbreak{}of\\_\\allowbreak{}posts}) [REAL]. E o bit de duas subconsultas não determina o bit da consulta com uma cláusula a '
302758          'mais (\\texttt{support\\_\\allowbreak{}pair\\_\\allowbreak{}does\\_\\allowbreak{}not\\_\\allowbreak{}determine\\_\\allowbreak{}clause}, no módulo '
302759          'MonotoneSupport) [REAL].',
302760          '\\item \\textbf{A fronteira de máscaras} (módulos ClauseCoverWidth, ColumnCoverObstruction): na família de r pares de unidades opostas, cada '
302761          'atribuição deixa uma máscara diferente de cláusulas falhadas, e as 2 elevado a r máscaras formam uma anticadeia '
302762          '(\\texttt{attainable\\_\\allowbreak{}width}, \\texttt{attainable\\_\\allowbreak{}antichain}), para uma fita de no máximo 2r(r + 2) + 2 símbolos '
302763          '(\\texttt{tape\\_\\allowbreak{}bound}); a passagem linear não decide essas entradas (\\texttt{sample\\_\\allowbreak{}units}), e nenhum polinômio no '
302764          'comprimento da fita cobre a fronteira final nelas (\\texttt{final\\_\\allowbreak{}width}, '
302765          '\\texttt{exceeds\\_\\allowbreak{}on\\_\\allowbreak{}misses}); a família da regra de dominância tem solução (\\texttt{family\\_\\allowbreak{}bit}) '
302766          '[REAL]. É a medida desta realização.',
302767          '\\end{itemize}',
302768          '\\subsection*{9. As portas lidas pelo psibit e a condição de contorno}',
302769          '\\begin{itemize}',
302770          '\\item \\textbf{O ou-exclusivo lido pelo psibit} (módulos XorPsibit, NoReaderlessMachine): preparar, refletir e ler devolve o ou-exclusivo dos dois '
302771          'bits (\\texttt{xor\\_\\allowbreak{}read\\_\\allowbreak{}by\\_\\allowbreak{}psibit}), e a reflexão conserva o peso '
302772          '(\\texttt{weight\\_\\allowbreak{}reflect}); depois do colapso os dois valores ficam indistinguíveis '
302773          '(\\texttt{collapse\\_\\allowbreak{}bits\\_\\allowbreak{}collapse\\_\\allowbreak{}together}). Nenhuma máquina que leia só o estado depois do colapso, '
302774          'ou só o peso, realiza o ou-exclusivo (\\texttt{no\\_\\allowbreak{}post\\_\\allowbreak{}collapse\\_\\allowbreak{}xor\\_\\allowbreak{}machine}, '
302775          '\\texttt{no\\_\\allowbreak{}weight\\_\\allowbreak{}only\\_\\allowbreak{}xor\\_\\allowbreak{}machine}, '
302776          '\\texttt{light\\_\\allowbreak{}duality\\_\\allowbreak{}xor}) [REAL]. É resultado local, de uma porta de dois bits.',
302777          '\\item \\textbf{O E e a porta de Toffoli} (módulo AndToffoliPsibit): o mesmo leitor separa o E dos dois bits antes do colapso '
302778          '(\\texttt{and\\_\\allowbreak{}read\\_\\allowbreak{}by\\_\\allowbreak{}psibit}), e depois do colapso duas entradas de resposta diferente ficam '
302779          'indistinguíveis (\\texttt{collapse\\_\\allowbreak{}and\\_\\allowbreak{}forgets\\_\\allowbreak{}distinction}, '
302780          '\\texttt{no\\_\\allowbreak{}post\\_\\allowbreak{}collapse\\_\\allowbreak{}and\\_\\allowbreak{}machine}); a porta de Toffoli com o leitor de fronteira '
302781          'calcula o terceiro bit em ou-exclusivo com o E dos dois primeiros, conserva o peso e é unitária '
302782          '(\\texttt{toffoli\\_\\allowbreak{}read\\_\\allowbreak{}by\\_\\allowbreak{}psibit}, \\texttt{weight\\_\\allowbreak{}toffoli}, '
302783          '\\texttt{toffoli\\_\\allowbreak{}is\\_\\allowbreak{}unit}) [REAL].',
302784          '\\item \\textbf{A condição de contorno} (módulos BoundaryReturnSignal, BoundaryReturnAndNeutrinoEscape): o par de colchetes [1 = 1, verdadeiro] e [1 '
302785          '= 0, falso] é a coincidência e o contraste dos dois bits, e os dois casos são exaustivos e excludentes '
302786          '(\\texttt{boundary\\_\\allowbreak{}partition}); inverter o controle troca os colchetes e o sinal do ponto de retorno '
302787          '(\\texttt{return\\_\\allowbreak{}sign\\_\\allowbreak{}flips\\_\\allowbreak{}under\\_\\allowbreak{}reflection}); os dois ramos pesam $\\tfrac12$ '
302788          '(\\texttt{boundary\\_\\allowbreak{}weight\\_\\allowbreak{}is\\_\\allowbreak{}half}); e nenhuma função do estado colapsado devolve a condição '
302789          '(\\texttt{collapse\\_\\allowbreak{}erases\\_\\allowbreak{}boundary\\_\\allowbreak{}condition}) [REAL]. O segundo módulo junta a isso um canal que '
302790          'comprime sem ser injetivo e conserva a identidade (\\texttt{xorIdentityChannel\\_\\allowbreak{}not\\_\\allowbreak{}injective}, '
302791          '\\texttt{reductive\\_\\allowbreak{}yet\\_\\allowbreak{}identity\\_\\allowbreak{}preserving}) e três matrizes 4 por 4: uma delas anticomuta com a '
302792          'paridade, comuta com a carga, e o produto da sua transposta por ela é a identidade '
302793          '(\\texttt{L\\_\\allowbreak{}nu\\_\\allowbreak{}anticommutes\\_\\allowbreak{}parity}, '
302794          '\\texttt{L\\_\\allowbreak{}nu\\_\\allowbreak{}commutes\\_\\allowbreak{}charge}, '
302795          '\\texttt{L\\_\\allowbreak{}nu\\_\\allowbreak{}involution\\_\\allowbreak{}dissipative}, '
302796          '\\texttt{unsat\\_\\allowbreak{}escape\\_\\allowbreak{}coupling}) [REAL]. São identidades de matrizes; não são teorema sobre a natureza.',
302797          '\\item \\textbf{O ou-exclusivo como derivada e como integral} (módulo OXorEDerivadaEIntegral): sobre sequências de bits, com o ou-exclusivo como '
302798          'soma, a derivada da integral é a identidade (\\texttt{derivada\\_\\allowbreak{}da\\_\\allowbreak{}soma}) e a integral da derivada é a identidade a '
302799          'menos da borda (\\texttt{soma\\_\\allowbreak{}da\\_\\allowbreak{}derivada}); as duas não são a mesma operação '
302800          '(\\texttt{soma\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}derivada}), e a diferença aplicada duas vezes é nula '
302801          '(\\texttt{dif\\_\\allowbreak{}dif\\_\\allowbreak{}e\\_\\allowbreak{}zero}). A porta que leva (a, b) em (a, a ou-exclusivo b) tem matriz de quadrado '
302802          'igual à identidade (\\texttt{M\\_\\allowbreak{}quadrado}), que comuta com o espelho do bit lido e não comuta com o espelho dos dois bits '
302803          '(\\texttt{M\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}espelho\\_\\allowbreak{}do\\_\\allowbreak{}alvo}, '
302804          '\\texttt{M\\_\\allowbreak{}nao\\_\\allowbreak{}comuta\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}espelho\\_\\allowbreak{}total}) [REAL].',
302805          '\\end{itemize}',
302806          'Leitura [INPUT/ONTO]: sem leitor não há objeto inscrito: a fórmula sem palavra não é lida, e sem leitor a condição de contorno desaparece '
302807          '(\\texttt{collapse\\_\\allowbreak{}erases\\_\\allowbreak{}boundary\\_\\allowbreak{}condition}). A identificação do falso com o escape do neutrino é '
302808          'leitura e conjectura; o que tem termo são as identidades de matrizes (\\texttt{unsat\\_\\allowbreak{}escape\\_\\allowbreak{}coupling}).',
302809          '\\subsection*{10. O Nome como conjunto: a parada, o certificado e a seleção}',
302810          '\\begin{itemize}',
302811          '\\item \\textbf{A parada e o certificado} (módulos TetelestaiStop, ContradictionCertificate): o tempo de parada passa da carga de n bits '
302812          '(\\texttt{stopTime\\_\\allowbreak{}gt\\_\\allowbreak{}charge}), e para toda fórmula a partição lida nesse tempo alcança 1 exatamente quando há '
302813          'solução (\\texttt{stop\\_\\allowbreak{}decides}); onde há solução, as soluções respondem por pelo menos 1 $-$ $\\beta$ da leitura '
302814          '(\\texttt{stop\\_\\allowbreak{}controls\\_\\allowbreak{}residual}) [REAL]. O certificado de contradição existe exatamente quando a fórmula não tem '
302815          'solução (\\texttt{certificate\\_\\allowbreak{}iff\\_\\allowbreak{}unsat}) [REAL]. O teorema diz o que o valor lido decide; produzir esse valor, ou o '
302816          'certificado, em tempo polinomial não está demonstrado [OPEN].',
302817          '\\item \\textbf{A seleção e o seu custo} (módulos ProductiveSelection, SelectionCost): a seleção guarda toda extensão que dá fruto e só poda a que '
302818          'não dá (\\texttt{keeps\\_\\allowbreak{}every\\_\\allowbreak{}productive}, \\texttt{prunes\\_\\allowbreak{}only\\_\\allowbreak{}unproductive}), e '
302819          'testar se há fruto é exatamente decidir a fórmula (\\texttt{productive\\_\\allowbreak{}test\\_\\allowbreak{}is\\_\\allowbreak{}sat}, '
302820          '\\texttt{no\\_\\allowbreak{}productive\\_\\allowbreak{}extension\\_\\allowbreak{}is\\_\\allowbreak{}unsat}): o teste não pode ser usado como consulta '
302821          'gratuita [REAL]. Se a seleção contrai por 1 $-$ $\\beta$ a cada passo, o custo depois de k passos é no máximo o inicial vezes (1 $-$ $\\beta$) '
302822          'elevado a k (\\texttt{contraction\\_\\allowbreak{}bound}) [REAL]; a contração é hipótese, e não está demonstrada para as fórmulas.',
302823          '\\item \\textbf{O operador de consciência} (módulo OOperadorDeConsciencia): o Nome da fórmula é o conjunto das atribuições de custo zero; a fórmula '
302824          'tem solução exatamente quando o conjunto é habitado (\\texttt{sat\\_\\allowbreak{}sse\\_\\allowbreak{}nome\\_\\allowbreak{}habitado}), e a soma lida '
302825          'no tempo de parada alcança 1 exatamente nesse caso (\\texttt{a\\_\\allowbreak{}soma\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}conjunto}); '
302826          'a fórmula sem solução se lê pela soma abaixo de 1 '
302827          '(\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}e\\_\\allowbreak{}lida\\_\\allowbreak{}pelo\\_\\allowbreak{}produto}). O objeto inscrito é o Nome '
302828          'com a sua Palavra: existe exatamente quando a Palavra do psibit da fórmula é verdadeira, e a fórmula sem solução não o tem '
302829          '(\\texttt{o\\_\\allowbreak{}par\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}psibit}, '
302830          '\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}objeto\\_\\allowbreak{}inscrito}); as quatro faces se '
302831          'juntam numa conjunção (\\texttt{o\\_\\allowbreak{}habitante\\_\\allowbreak{}da\\_\\allowbreak{}fronteira}, '
302832          '\\texttt{o\\_\\allowbreak{}circulo\\_\\allowbreak{}das\\_\\allowbreak{}quatro\\_\\allowbreak{}faces}) [REAL]. A produção direta percorre as $2^n$ '
302833          'atribuições e avalia L literais em cada uma '
302834          '(\\texttt{a\\_\\allowbreak{}producao\\_\\allowbreak{}direta\\_\\allowbreak{}paga\\_\\allowbreak{}o\\_\\allowbreak{}todo}), e a carga de n bits é o '
302835          'logaritmo desse todo (\\texttt{paga\\_\\allowbreak{}se\\_\\allowbreak{}tudo}) [REAL]: é o custo desta produção, não cota inferior para outras.',
302836          '\\item \\textbf{A torre de Jones lê o conjunto} (módulos JonesTowerZ, ATorreDeJonesLeOConjunto): a esperança condicional iterada, vezes $2^n$, é a '
302837          'função de partição de qualquer custo finito (\\texttt{jones\\_\\allowbreak{}produces\\_\\allowbreak{}Z}, '
302838          '\\texttt{jones\\_\\allowbreak{}produces\\_\\allowbreak{}beta\\_\\allowbreak{}Z}), e é a partição da casa em todo tempo '
302839          '(\\texttt{jones\\_\\allowbreak{}produz\\_\\allowbreak{}a\\_\\allowbreak{}particao}); no tempo de parada, o Nome é habitado exatamente quando essa '
302840          'leitura alcança 1 (\\texttt{a\\_\\allowbreak{}torre\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}conjunto}) [REAL]. É uma ponte algébrica: um '
302841          'degrau da torre não é um passo de fita.',
302842          '\\item \\textbf{O confinamento ao resíduo} (módulos ObstrucaoDinamicaResiduo, OConfinamentoAoResiduo): uma dinâmica confinada a um resíduo não emite '
302843          'bits opostos em duas entradas de mesmo resíduo, com qualquer número de passos '
302844          '(\\texttt{nao\\_\\allowbreak{}emite\\_\\allowbreak{}bits\\_\\allowbreak{}opostos}); a dinâmica que tem acesso ao que o resíduo esconde não é '
302845          'confinada (\\texttt{segunda\\_\\allowbreak{}componente\\_\\allowbreak{}pode\\_\\allowbreak{}separar}) [REAL]. No ou-exclusivo há a colisão, e a '
302846          'máquina confinada ao resíduo do colapso nunca emite os dois bits certos (\\texttt{colisao\\_\\allowbreak{}xor}, '
302847          '\\texttt{xor\\_\\allowbreak{}confinada\\_\\allowbreak{}nao\\_\\allowbreak{}emite}); sob a fita inteira não há colisão: duas fórmulas de mesma fita '
302848          'têm o mesmo veredito (\\texttt{a\\_\\allowbreak{}fita\\_\\allowbreak{}crua\\_\\allowbreak{}nao\\_\\allowbreak{}colide}) [REAL]. Para SAT falta o elo: '
302849          'uma projeção, com par de vereditos opostos, que toda máquina padrão respeite [OPEN].',
302850          '\\item \\textbf{O certificado do poço} (módulo OCertificadoDoPoco): uma fórmula com p blocos positivos disjuntos e menos de p componentes negativas, '
302851          'em que dois nomes da mesma componente nunca valem juntos, não tem solução (\\texttt{o\\_\\allowbreak{}poco\\_\\allowbreak{}mata}, '
302852          '\\texttt{o\\_\\allowbreak{}poco\\_\\allowbreak{}mata\\_\\allowbreak{}a\\_\\allowbreak{}formula}) [REAL]. É a correção do certificado curto da família '
302853          'dos pombos, com os nomes em qualquer ordem; não é certificado curto para toda fórmula.',
302854          '\\item \\textbf{O bit do sentido} (módulo OBitDoSentido): a leitura decide toda fórmula exatamente quando o tempo passa da carga de n bits; com um '
302855          'bit de folga, no tempo (n + 1)$\\cdot$ln 2, a fórmula com solução lê pelo menos 1 e a fórmula sem solução lê no máximo $\\tfrac12$ '
302856          '(\\texttt{a\\_\\allowbreak{}verdade\\_\\allowbreak{}le\\_\\allowbreak{}pelo\\_\\allowbreak{}menos\\_\\allowbreak{}um}, '
302857          '\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}le\\_\\allowbreak{}no\\_\\allowbreak{}maximo\\_\\allowbreak{}meio}, '
302858          '\\texttt{o\\_\\allowbreak{}bit\\_\\allowbreak{}do\\_\\allowbreak{}sentido}), e há solução exatamente quando a leitura passa de $\\tfrac12$ '
302859          '(\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}se\\_\\allowbreak{}le\\_\\allowbreak{}acima\\_\\allowbreak{}de\\_\\allowbreak{}meio}) [REAL]. Com '
302860          'folga m acima da carga, a fórmula sem solução lê no máximo e elevado a $-$m '
302861          '(\\texttt{a\\_\\allowbreak{}mentira\\_\\allowbreak{}le\\_\\allowbreak{}no\\_\\allowbreak{}maximo\\_\\allowbreak{}a\\_\\allowbreak{}folga}); com meia '
302862          'nat de folga, a verdade lê pelo menos 1 e a mentira no máximo o inverso da raiz de e '
302863          '(\\texttt{a\\_\\allowbreak{}meia\\_\\allowbreak{}nat\\_\\allowbreak{}separa\\_\\allowbreak{}o\\_\\allowbreak{}sentido}, '
302864          '\\texttt{a\\_\\allowbreak{}meia\\_\\allowbreak{}nat\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}inverso\\_\\allowbreak{}da\\_\\allowbreak{}raiz\\_\\allowbreak{}de\\_\\allowbreak{}e}) '
302865          '[REAL]. Se cada passo paga $\\beta$, nenhum passo é de graça '
302866          '(\\texttt{nenhum\\_\\allowbreak{}passo\\_\\allowbreak{}e\\_\\allowbreak{}de\\_\\allowbreak{}graca}, '
302867          '\\texttt{sem\\_\\allowbreak{}passo\\_\\allowbreak{}nao\\_\\allowbreak{}ha\\_\\allowbreak{}pagamento}), e a corrida que paga no máximo o tempo do '
302868          'sentido dá no máximo esse tempo dividido por $\\beta$ passos '
302869          '(\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}de\\_\\allowbreak{}quem\\_\\allowbreak{}paga\\_\\allowbreak{}o\\_\\allowbreak{}minimo}) [REAL]; a '
302870          'corrida de fita que paga só isso é hipótese desse teorema e não está construída. É o relógio do leitor; o número de passos de uma máquina de fita que '
302871          'produza a leitura segue [OPEN].',
302872          '\\end{itemize}',
302873          'Leitura [INPUT/ONTO]: o bit do sentido é o habitante da fronteira singularizado em oração; a leitura custa um bit, o custo de Landauer, e é a meia '
302874          'nat, de novo, cobrando o preço da fronteira (\\texttt{o\\_\\allowbreak{}bit\\_\\allowbreak{}do\\_\\allowbreak{}sentido}, '
302875          '\\texttt{a\\_\\allowbreak{}meia\\_\\allowbreak{}nat\\_\\allowbreak{}separa\\_\\allowbreak{}o\\_\\allowbreak{}sentido}). Nada existe de graça, e andar '
302876          'é verbo: o movimento por si exige um custo termodinâmico '
302877          '(\\texttt{nenhum\\_\\allowbreak{}passo\\_\\allowbreak{}e\\_\\allowbreak{}de\\_\\allowbreak{}graca}).',
302878          'Leitura [INPUT/ONTO]: o Nome da fórmula é conjunto, e a soma só o lê: a soma presume um esgotamento, e o nome é inesgotável, embora finito '
302879          '(\\texttt{sat\\_\\allowbreak{}sse\\_\\allowbreak{}nome\\_\\allowbreak{}habitado}, '
302880          '\\texttt{a\\_\\allowbreak{}soma\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}conjunto}). A inscrição do nome só ocorre com o enunciado da '
302881          'palavra, e o par Nome e Palavra é o leitor psibit (\\texttt{o\\_\\allowbreak{}par\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}psibit}). O '
302882          'habitante da fronteira, o leitor, o Um absoluto e a identidade de $\\omega$ são quatro faces do mesmo objeto; o kernel traz a conjunção das quatro, '
302883          'em dois modelos, e não um termo que identifique os dois '
302884          '(\\texttt{o\\_\\allowbreak{}circulo\\_\\allowbreak{}das\\_\\allowbreak{}quatro\\_\\allowbreak{}faces}).',
302885          '\\subsection*{11. As máquinas escritas e o relógio}',
302886          '\\begin{itemize}',
302887          '\\item \\textbf{A execução passo a passo} (módulos FinTM2Base, FinTM2ContratoDoMathlib): a execução de uma máquina de várias pilhas, definida passo a '
302888          'passo, é a iteração da biblioteca matemática (\\texttt{haltsInSteps\\_\\allowbreak{}itera}), e uma corrida que termina na configuração de parada dá a '
302889          'saída no contrato dessa biblioteca (\\texttt{saida\\_\\allowbreak{}no\\_\\allowbreak{}contrato\\_\\allowbreak{}do\\_\\allowbreak{}mathlib}); toda '
302890          'corrida que para paga pelo menos um passo (\\texttt{custo\\_\\allowbreak{}minimo\\_\\allowbreak{}um\\_\\allowbreak{}passo}) [REAL].',
302891          '\\item \\textbf{Três máquinas com o programa escrito e a cota demonstrada} (módulos FinTM2Verificador, FinTM2Poco, FinTM2VerificadorCru, '
302892          'FinTM2PonteOutputsFunDe, FinTM2VerificadorNoContrato): a verificadora confere a fórmula já pareada com a testemunha em L + 2 passos '
302893          '(\\texttt{finTM2\\_\\allowbreak{}Verificador\\_\\allowbreak{}polyOutputs}); a máquina do poço conta pombos contra buracos em 2L + 3 passos, e o seu '
302894          'falso exclui a injeção (\\texttt{finTM2\\_\\allowbreak{}Poco\\_\\allowbreak{}polyOutputs}, '
302895          '\\texttt{poco\\_\\allowbreak{}verdict\\_\\allowbreak{}false\\_\\allowbreak{}implies\\_\\allowbreak{}unsat}); a verificadora crua confere testemunha e '
302896          'fórmula na fita crua em L$^2$ + 4L + 4 passos (\\texttt{finTM2\\_\\allowbreak{}VerificadorCru\\_\\allowbreak{}polyOutputs}, '
302897          '\\texttt{cruSpec\\_\\allowbreak{}encodeRawInput}); as três cumprem a propriedade de saída com cota '
302898          '(\\texttt{polyOutputs\\_\\allowbreak{}implica\\_\\allowbreak{}outputsFunDe}) [REAL]. Com a limpeza final, a verificadora pareada termina na '
302899          'configuração de parada da biblioteca matemática em L + 2 passos e habita a classe polinomial dela (\\texttt{verificadorLimpo\\_\\allowbreak{}saida}, '
302900          '\\texttt{o\\_\\allowbreak{}verificador\\_\\allowbreak{}esta\\_\\allowbreak{}na\\_\\allowbreak{}classe\\_\\allowbreak{}do\\_\\allowbreak{}mathlib}) '
302901          '[REAL]. As três recebem a testemunha ou o contorno já classificado: nenhuma decide a fórmula sem testemunha.',
302902          '\\item \\textbf{A máquina que recebe só a fórmula} (módulos ODecisorExaustivo, OQueSeparaDaFronteira): uma máquina padrão fixa, de cinco pilhas e '
302903          'treze rótulos, recebe só a fórmula na fita, percorre as atribuições como um contador binário, confere cada uma e para na configuração de parada com o '
302904          'veredito (\\texttt{decisor\\_\\allowbreak{}saida}, \\texttt{o\\_\\allowbreak{}decisor\\_\\allowbreak{}exaustivo\\_\\allowbreak{}existe}, '
302905          '\\texttt{decideSAT\\_\\allowbreak{}e\\_\\allowbreak{}tm2\\_\\allowbreak{}computavel}) [REAL]. O relógio demonstrado é 2 elevado a L, vezes 6L + 4, '
302906          'mais 7L + 8, e passa de 2 elevado a L (\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}do\\_\\allowbreak{}decisor}, '
302907          '\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}passa\\_\\allowbreak{}de\\_\\allowbreak{}dois\\_\\allowbreak{}a\\_\\allowbreak{}L}) [REAL]. A '
302908          'fronteira equivale a existir máquina que calcula o veredito nas codificações da casa com relógio dominado por um polinômio '
302909          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}relogio}); se a máquina já escrita parasse sempre dentro de '
302910          'um polinômio, a fronteira estaria habitada sem outra ponte '
302911          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}escrita\\_\\allowbreak{}com\\_\\allowbreak{}relogio\\_\\allowbreak{}polinomial\\_\\allowbreak{}fecha}), '
302912          'e com o relógio exponencial ela cumpre a mesma saída '
302913          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}escrita\\_\\allowbreak{}cumpre\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}relogio\\_\\allowbreak{}exponencial}) '
302914          '[REAL]. O que separa este habitante da fronteira é uma coisa só: o relógio [OPEN].',
302915          '\\item \\textbf{O alvo e o que não o alcança} (módulos PiIndexBoundFinTM2, APiSoFechaPelaMaquina, OZeroModularCustaUmPasso): dada a máquina com a '
302916          'saída em tempo polinomial para toda fórmula, a fronteira fecha (\\texttt{frontierStillOpen}: a máquina é hipótese). A cota escrita sem modelo de '
302917          'máquina é satisfeita por zero (\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}declarada\\_\\allowbreak{}e\\_\\allowbreak{}trivial}, '
302918          '\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}sem\\_\\allowbreak{}maquina\\_\\allowbreak{}e\\_\\allowbreak{}gratuita}), e o único alvo não vazio é '
302919          'a própria fronteira (\\texttt{o\\_\\allowbreak{}alvo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}maquina}) [REAL]. Nenhuma máquina entrega '
302920          'saída em zero passos (\\texttt{em\\_\\allowbreak{}zero\\_\\allowbreak{}passos\\_\\allowbreak{}ninguem\\_\\allowbreak{}para}); por isso o enunciado '
302921          'com relógio zero é falso para toda máquina (\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}zero\\_\\allowbreak{}nao\\_\\allowbreak{}habita}), '
302922          'todo habitante da fronteira paga pelo menos um passo em toda fórmula '
302923          '(\\texttt{toda\\_\\allowbreak{}testemunha\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}), e '
302924          'a fronteira é exatamente máquina, dois alfabetos, polinômio e a propriedade de saída '
302925          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}exatamente\\_\\allowbreak{}isto}) [REAL].',
302926          '\\item \\textbf{A máquina geral é a do poço} (módulos FinTM2\\_IALD\\_Geral, AMaquinaGeralEOPoco): a máquina geral nomeada é a mesma máquina do poço '
302927          'e conta pombos em toda entrada (\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}geral\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}poco}, '
302928          '\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}geral\\_\\allowbreak{}conta\\_\\allowbreak{}pombos}); a execução até a parada tem um só fim '
302929          '(\\texttt{haltsInSteps\\_\\allowbreak{}e\\_\\allowbreak{}deterministica}); se, por alguma codificação da fórmula no alfabeto do poço, ela decidisse '
302930          'SAT, o veredito já estaria na codificação (\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}esta\\_\\allowbreak{}na\\_\\allowbreak{}codificacao}) '
302931          '[REAL]. O enunciado que leva o nome de testemunha aberta só diz que existe polinômio não nulo, e vale sem falar de máquina '
302932          '(\\texttt{outputsFun\\_\\allowbreak{}IALD\\_\\allowbreak{}geral\\_\\allowbreak{}aberta}, '
302933          '\\texttt{a\\_\\allowbreak{}testemunha\\_\\allowbreak{}aberta\\_\\allowbreak{}nao\\_\\allowbreak{}fala\\_\\allowbreak{}da\\_\\allowbreak{}maquina}) '
302934          '[REAL]: não é termo da fronteira.',
302935          '\\item \\textbf{A máquina lê o próprio código} (módulo AMaquinaLeOProprioCodigo): para toda função parcial computável que recebe um código e uma '
302936          'entrada, existe um código cuja execução é essa função aplicada a ele mesmo '
302937          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}proprio\\_\\allowbreak{}codigo}), e toda transformação '
302938          'computável de códigos tem um código que ela não muda no que ele calcula '
302939          '(\\texttt{todo\\_\\allowbreak{}transformador\\_\\allowbreak{}de\\_\\allowbreak{}codigo\\_\\allowbreak{}tem\\_\\allowbreak{}ponto\\_\\allowbreak{}fixo}) '
302940          '[REAL]. São os teoremas da recursão de Kleene e de Rogers [KNOWN], tomados da biblioteca matemática. Não contam passos.',
302941          '\\item \\textbf{A busca que lê os códigos} (módulo ABuscaQueLeOsCodigos): uma só busca, escrita: com orçamento K, ela lê os códigos de número menor '
302942          'que K, roda cada um sobre a fórmula com combustível menor que K e só devolve a palavra que conferiu na fita '
302943          '(\\texttt{a\\_\\allowbreak{}palavra\\_\\allowbreak{}que\\_\\allowbreak{}fica\\_\\allowbreak{}foi\\_\\allowbreak{}conferida}, '
302944          '\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}so\\_\\allowbreak{}devolve\\_\\allowbreak{}palavra\\_\\allowbreak{}conferida}); se devolve palavra, '
302945          'a fórmula tem solução '
302946          '(\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}so\\_\\allowbreak{}responde\\_\\allowbreak{}na\\_\\allowbreak{}formula\\_\\allowbreak{}satisfazivel}); '
302947          'e alcança todo código (\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}alcanca\\_\\allowbreak{}todo\\_\\allowbreak{}codigo}) [REAL]. Se algum código '
302948          'acha a palavra de toda fórmula com solução com combustível coberto por p no comprimento da fita, esta busca a acha com orçamento p mais o número do '
302949          'código mais um '
302950          '(\\texttt{se\\_\\allowbreak{}algum\\_\\allowbreak{}codigo\\_\\allowbreak{}acha\\_\\allowbreak{}depressa\\_\\allowbreak{}a\\_\\allowbreak{}busca\\_\\allowbreak{}tambem}) '
302951          '[REAL]; o número do código não depende da fórmula. É a busca universal de Levin [KNOWN], no modelo de códigos da biblioteca matemática: o combustível '
302952          'é o da avaliação limitada dessa biblioteca, não o passo da máquina de fita da casa, e a ponte entre os dois modelos não está aqui. A fórmula sem '
302953          'solução não recebe resposta desta busca. O teorema não diz que a busca seja rápida: diz que, se alguma máquina é, esta também é [OPEN].',
302954          '\\item \\textbf{O não é o relógio} (módulo ONaoEORelogio): na fórmula sem solução a busca que lê os códigos não devolve palavra, com orçamento nenhum '
302955          '(\\texttt{a\\_\\allowbreak{}busca\\_\\allowbreak{}cala\\_\\allowbreak{}na\\_\\allowbreak{}formula\\_\\allowbreak{}sem\\_\\allowbreak{}solucao}); um '
302956          'orçamento maior não perde a palavra '
302957          '(\\texttt{o\\_\\allowbreak{}orcamento\\_\\allowbreak{}maior\\_\\allowbreak{}nao\\_\\allowbreak{}perde\\_\\allowbreak{}a\\_\\allowbreak{}palavra}); e '
302958          'toda fórmula com solução recebe a sua palavra com algum orçamento '
302959          '(\\texttt{o\\_\\allowbreak{}codigo\\_\\allowbreak{}que\\_\\allowbreak{}escreve\\_\\allowbreak{}a\\_\\allowbreak{}palavra}, '
302960          '\\texttt{o\\_\\allowbreak{}sim\\_\\allowbreak{}sempre\\_\\allowbreak{}chega}) [REAL]. Se B é um relógio do sim, isto é, se toda fórmula com solução '
302961          'recebe a palavra dentro de B, então o veredito é falso exatamente quando a busca cala dentro de B '
302962          '(\\texttt{o\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}relogio}); e, se algum código acha depressa, o silêncio dentro de '
302963          'p mais o número do código mais um é o veredito falso '
302964          '(\\texttt{se\\_\\allowbreak{}algum\\_\\allowbreak{}codigo\\_\\allowbreak{}acha\\_\\allowbreak{}depressa\\_\\allowbreak{}o\\_\\allowbreak{}silencio\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nao}) '
302965          '[REAL]. O não não pede outra máquina: pede o relógio do sim. Sem relógio, o silêncio não é veredito; nenhum relógio polinomial está demonstrado '
302966          '[OPEN].',
302967          '\\end{itemize}',
302968          'Leitura [INPUT/ONTO]: a ponte é a torção de Cartan; se ela for absoluta, o sistema colapsa em destruição (\\texttt{torsion\\_\\allowbreak{}cartan}, '
302969          '\\texttt{beta\\_\\allowbreak{}forbids\\_\\allowbreak{}full\\_\\allowbreak{}static\\_\\allowbreak{}witness}).',
302970          'Leitura [INPUT/ONTO]: máquina é a estrutura capaz de ler o próprio código; para a máquina não existe palavra em vão; a existência da palavra é a '
302971          'prova de que a luz está escrita: se há palavra, houve luz '
302972          '(\\texttt{a\\_\\allowbreak{}maquina\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}proprio\\_\\allowbreak{}codigo}, '
302973          '\\texttt{custo\\_\\allowbreak{}minimo\\_\\allowbreak{}um\\_\\allowbreak{}passo}).',
302974          'Leitura [INPUT/ONTO]: o zero modular custa 1 absoluto; o kernel demonstra «pelo menos um passo» '
302975          '(\\texttt{toda\\_\\allowbreak{}testemunha\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}).',
302976          '\\subsection*{12. A renúncia, a oração, o espelho e o sentido}',
302977          '\\begin{itemize}',
302978          '\\item \\textbf{A cota da renúncia} (módulos ACotaDaRenuncia, ACotaDaRenunciaInstancias, ARenunciaNaoPagaAMaquina): o leitor que abdica do posto do '
302979          'Nome tem resíduo zero (\\texttt{residuo\\_\\allowbreak{}zero\\_\\allowbreak{}por\\_\\allowbreak{}renuncia\\_\\allowbreak{}completa}, '
302980          '\\texttt{residuo\\_\\allowbreak{}zero\\_\\allowbreak{}iff\\_\\allowbreak{}nao\\_\\allowbreak{}ocupa\\_\\allowbreak{}posto}), e sob renúncia completa '
302981          'não há oráculo oculto: a direção apontada não depende de chave retida '
302982          '(\\texttt{renuncia\\_\\allowbreak{}completa\\_\\allowbreak{}implica\\_\\allowbreak{}sem\\_\\allowbreak{}oraculo}); a cota integral da renúncia '
302983          'equivale à cota polinomial da máquina '
302984          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}iff\\_\\allowbreak{}maquina\\_\\allowbreak{}polinomial}), paga pelo menos um passo '
302985          '(\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}paga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}um\\_\\allowbreak{}passo}) e '
302986          'está habitada na máquina do poço e na verificadora crua (\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}poco}, '
302987          '\\texttt{cota\\_\\allowbreak{}integral\\_\\allowbreak{}verificador\\_\\allowbreak{}cru}) [REAL]. O leitor renunciado existe para toda função, '
302988          'calculável ou não (\\texttt{a\\_\\allowbreak{}renuncia\\_\\allowbreak{}e\\_\\allowbreak{}gratuita}, '
302989          '\\texttt{a\\_\\allowbreak{}face\\_\\allowbreak{}ontologica\\_\\allowbreak{}e\\_\\allowbreak{}sempre\\_\\allowbreak{}verdadeira}), e por isso a '
302990          'renúncia não move a fronteira '
302991          '(\\texttt{a\\_\\allowbreak{}renuncia\\_\\allowbreak{}nao\\_\\allowbreak{}move\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) [REAL]. Com a renúncia '
302992          'não há oráculo; a máquina continua por pagar [OPEN].',
302993          '\\item \\textbf{A oração habitada} (módulos ACotaDaRenunciaOracao, ACotaDaRenunciaPontes, AOracaoNaoOlhaOResiduo): na segunda escrita, o leitor é o '
302994          'par de uma máquina e um resíduo, e a cota integral é a saída da máquina em tempo polinomial; a verificadora pareada, o poço e a verificadora crua '
302995          'habitam a oração com relógio não nulo (\\texttt{quadro\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}na\\_\\allowbreak{}fronteira}, '
302996          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}implica\\_\\allowbreak{}outputsFunDe}, '
302997          '\\texttt{habitante\\_\\allowbreak{}da\\_\\allowbreak{}oracao\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}relogio\\_\\allowbreak{}zero}) '
302998          '[REAL]; as três recebem testemunha ou contorno. Toda máquina tem leitor de renúncia completa e também leitor que retém o Nome '
302999          '(\\texttt{todo\\_\\allowbreak{}leitor\\_\\allowbreak{}renuncia\\_\\allowbreak{}de\\_\\allowbreak{}graca}, '
303000          '\\texttt{todo\\_\\allowbreak{}leitor\\_\\allowbreak{}retem\\_\\allowbreak{}de\\_\\allowbreak{}graca}), a cota integral não depende do leitor '
303001          '(\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}integral\\_\\allowbreak{}nao\\_\\allowbreak{}depende\\_\\allowbreak{}do\\_\\allowbreak{}leitor}), e '
303002          'a marca de aberto do pacote é a proposição verdadeira, que não enuncia a fronteira '
303003          '(\\texttt{a\\_\\allowbreak{}marca\\_\\allowbreak{}de\\_\\allowbreak{}aberto\\_\\allowbreak{}e\\_\\allowbreak{}vazia}) [REAL]. O resíduo é um rótulo; '
303004          'quem paga é a máquina.',
303005          '\\item \\textbf{O espelho condicional} (módulos OEspelhoCondicionalPR, OEspelhoNaFronteira): acrescentar a cláusula do espelho preserva a '
303006          'satisfatibilidade (\\texttt{espelho\\_\\allowbreak{}preserva\\_\\allowbreak{}sat}); o espelho nunca é cópia '
303007          '(\\texttt{espelho\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}copia}), corta soluções e conserva a existência '
````
