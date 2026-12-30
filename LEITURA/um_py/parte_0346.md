<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 346 de 542 · reading edition, part 346 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 324.530 a 325.131 do um.py; bytes [68555015, 68630643) da fonte (o original exato desta faixa: `curl -L -r 68555015-68630642 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V420_FONTES` (l. 324.530), `_V419_NOMES_COM_ORACULO` (l. 324.540), `_v419_oraculo_em_nome` (l. 324.544), `_v419_travessia` (l. 324.570), `_v419_secao_tex` (l. 324.589), `_v419_rodar_specs` (l. 324.597), `_V419_SECAO` (l. 324.617)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0345.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0347.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0346.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
324530  _V420_FONTES = {'kh_n1_v420': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v420\\kernel\\KH_N1_v420.json',
324531                  'bytes': 319,
324532                  'sha256': '9d2117bda1a8bf90592c913bd327722a440a2e7fd79c32f637be870b84b1f240',
324533                  'papel': 'a medida do Audit do sandbox desta versao (o recibo KH_N1), lida por sha256 [REAL: sha256]'}}
324534  _V392_FONTES.update(_V420_FONTES)
324535  
324536  
324537  # ====================== v419 -- 310 modulos novos da casa em TGLExt/ e os registros; o arquivo unico, as entradas, a biblioteca de terceiros e o
324538  # gate sao os da v418. A guarda de frases e' a herdada, com a regra F43 estreitada ao lado (_v419_travessia). Validade no kernel nao e' creditacao; o gate se move so' pelo degrau da prova final.
324539  # O dado _V416_BASE traz tambem os caminhos que a v419 acrescenta: a funcao que o le fica byte a byte.
324540  _V419_NOMES_COM_ORACULO = ("TGLExt.Oficina418.OraculoPalavra", "Palavra418.oracle_pair", "Palavra418.oracle_word",
324541                             "Palavra418.oracle_independent")
324542  
324543  
324544  def _v419_oraculo_em_nome(s_):
324545      """v419 -- True when every mention of an oracle in the unit (or of a Turing reader, or of a reader that returns Z) is freed by the v417
324546      rule (a denial, or the tail of a kernel term after an underscore) or lies inside one of the kernel names of _V419_NOMES_COM_ORACULO,
324547      written whole (the full name, the name without its first components, or the last component; never a piece of a longer name), as text or
324548      in the TeX form of the article (the underscore as \\_\\allowbreak{}). A unit that affirms an oracle still owes the two qualifiers of the
324549      E28."""
324550      import re as _re
324551      rx_ = _re.compile(r"or[aá]culo|oracle|leitor\s+que\s+(?:devolve|retorna)\s+Z|reader\s+that\s+returns\s+Z|leitor\s+de\s+Turing|Turing\s+reader", _re.I)
324552      s_ = str(s_)
324553      if not rx_.search(s_):
324554          return False
324555      formas_ = set()
324556      for n_ in _V419_NOMES_COM_ORACULO:
324557          p_ = n_.split(".")
324558          for k_ in range(len(p_)):
324559              formas_.add(".".join(p_[k_:]))
324560      resto_ = s_
324561      for f_ in sorted(formas_, key=len, reverse=True):
324562          for g_ in (f_, f_.replace("_", "\\_\\allowbreak{}")):
324563              for m_ in list(_re.finditer(r"(?<![\w.\\])" + _re.escape(g_) + r"(?![\w])", resto_)):
324564                  resto_ = resto_[:m_.start()] + "#" * (m_.end() - m_.start()) + resto_[m_.end():]
324565      if not rx_.search(resto_):
324566          return True
324567      return _v417_oraculo_negado(resto_)
324568  
324569  
324570  def _v419_travessia(superficie_, objeto_, forma_="dados"):
324571      """v419 -- the crossing of the v417 (_v417_travessia), with rule F43 freed also where every mention of the oracle is freed by
324572      _v419_oraculo_em_nome (inside one of the kernel names of _V419_NOMES_COM_ORACULO). Every other rule, and the v417 freeing, untouched."""
324573      import re as _re
324574      r_ = _v417_travessia(superficie_, objeto_, forma_)
324575      regra_ = "F43_leitor_de_turing_sem_a_E28"
324576      rx_ = _re.compile(r"or[aá]culo|oracle|leitor\s+que\s+(?:devolve|retorna)\s+Z|reader\s+that\s+returns\s+Z|leitor\s+de\s+Turing|Turing\s+reader", _re.I)
324577      livres_ = set()
324578      for u_ in r_["unidades"]:
324579          if regra_ in u_["regras"] and _v419_oraculo_em_nome(u_["texto"]):
324580              m_ = rx_.search(u_["texto"])
324581              livres_.add((u_["campo"], u_["tipo"], u_["texto"][max(0, m_.start() - 30):m_.end() + 60].replace("\n", " ")))
324582              u_["regras"] = [x_ for x_ in u_["regras"] if x_ != regra_]
324583      r_["violacoes"] = [v_ for v_ in r_["violacoes"] if not (v_[2] == regra_ and (v_[0], v_[1], v_[3]) in livres_)]
324584      r_["oraculo_em_nome_n"] = len(livres_)
324585      r_["ok"] = bool(r_["unidades"]) and not r_["violacoes"]
324586      return r_
324587  
324588  
324589  def _v419_secao_tex(lang_):
324590      """v419 -- the article section, checked by the phrase guard before it is emitted (violation = visible failure)."""
324591      t_ = _v419_travessia("artigo:" + lang_, list(_V419_SECAO[lang_]), "tex")
324592      if not t_["ok"]:
324593          raise ValueError("the inherited phrase guard refuses the v419 article section (%s): %r" % (lang_, t_["violacoes"][:3]))
324594      return list(_V419_SECAO[lang_])
324595  
324596  
324597  def _v419_rodar_specs(core_):
324598      """v419 -- runs the registers by specification (engine of v392), each one first through the inherited phrase guard."""
324599      gv_ = {}
324600      for s_ in _V419_SPECS:
324601          try:
324602              t_ = _v419_travessia("registro:" + s_["nome"], {"corpo": {k_: s_.get(k_) for k_ in ("erratas", "limites", "diz", "nao_diz", "leituras_do_operador", "extras")},
324603                                                             "veredito": s_["veredito_prefixo"] + "__" + s_["veredito_sufixo"]})
324604              gv_[s_["nome"]] = {"n_unidades_examinadas": t_["n_unidades"], "n_violacoes": len(t_["violacoes"])}
324605          except Exception as e_:   # noqa: BLE001
324606              gv_[s_["nome"]] = {"n_unidades_examinadas": 0, "n_violacoes": -1, "erro": repr(e_)[:200]}
324607      core_["guarda_frases_v419"] = gv_
324608      for s_ in _V419_SPECS:
324609          try:
324610              core_[s_["nome"]] = _v392_registro(s_, core_)
324611          except Exception as e_:   # noqa: BLE001
324612              core_[s_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR" % s_["veredito_prefixo"],
324613                                   "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
324614      return [s_["nome"] for s_ in _V419_SPECS]
324615  
324616  
324617  _V419_SECAO = {'pt': ['\\section*{O que fica claro na v419}',
324618          '\\addcontentsline{toc}{section}{O que fica claro na v419}',
324619          '\\subsection*{1. O que a v419 carrega}',
324620          'A v419 carrega a v418 inteira e acrescenta 310 módulos novos da casa (escada 27.905 $\\rightarrow$ 35.333). A seção 2 mostra a constante da luz como '
324621          'a imagem do corte inteiro; todo corte em (0, 1), e $\\beta$\\_TGL em particular, como o corte do retorno do seu eco; e a emergência de $\\beta$\\_TGL '
324622          'a partir da constante de estrutura fina medida. A seção 3 mostra que a assinatura de Lorentz sai do par por duas vias, a ação dos geradores sobre o '
324623          'bloco hermitiano, única a menos de escala, e o reflexo do Nome no triplo espectral do par, que é ímpar, de KO-dimensão 1; que o grupo das cunhas do '
324624          'campo de Maxwell livre é o grupo de Lorentz ortócrono e força a mesma assinatura, e o que o kernel prova no atlas curvo, ponto a ponto; mostra também '
324625          'onde o $\\surd$e entra no triplo e onde ele não é forçado, e como a leitura conjunta do par lê a estrela. A seção 4 mostra que codificar e ler de '
324626          'volta a fórmula é a identidade, e o operador do ponto de contradição, com o custo ligado ao relógio na unidade do funcional. A seção 5 mostra a '
324627          'máquina das mortes, uma máquina de fita que decide toda fórmula com relógio polinomial no comprimento e na maior sombra, e que está em P nas fórmulas '
324628          'cuja largura induzida, na ordem das letras, é logarítmica no comprimento; mostra também a pedra da máquina: a morte da letra é ao mesmo tempo corte, '
324629          'par e projeção; a cláusula vazia é a única cláusula falsa em toda palavra; e, posta a letra i como b, a cláusula vazia fica depois das n mortes se e '
324630          'somente se, em todo Nome da fórmula, a letra i vale o oposto de b. Mostra ainda o módulo do código e da máquina de leitura: no par do psibit, a '
324631          'matriz que age num fator escreve no par o mesmo vetor que a transposta agindo no outro, os dois fatores leem o mesmo peso e só coincidem na '
324632          'identidade, e todo operador é soma de produtos dos dois; para um Nome de dois níveis, o Nome objeto num fator e a sua conjugada no outro escrevem no '
324633          'par o mesmo vetor, cuja leitura no par é o Nome lido, e são operadores diferentes exatamente quando o posto é um; essa leitura é o posto da matriz '
324634          'sobre dois e só diz qual é o Nome no vazio e no inteiro, enquanto o vetor o guarda inteiro; e o operador do Nome se escreve no par com o Nome objeto '
324635          'de um lado e a sua conjugada do outro; na fita, a mesma lista lida por dois leitores conjugados recebe vereditos opostos, e o espelho troca os '
324636          'leitores sem pagar o custo; o espelho é uma máquina de fita de relógio polinomial, e decidir na fita, com relógio polinomial, se o leitor do espelho '
324637          'aceita toda palavra é o mesmo que \\texttt{AFronteira}; e mostra que ler as setas junto com os nomes, na fita e com relógio polinomial, é a própria '
324638          'fronteira: toda forma de setas e nomes tem até três lados, responder assim o sentido de toda fórmula de até três lados é o mesmo que '
324639          '\\texttt{AFronteira}, e a máquina das setas lê dois lados e não lê três, o que se confere também na corrida dela na fita. A seção 6 mostra a família '
324640          'tipada dos pombos, com menos buracos que pombos, reconhecida na fita pela escrita exata, e a parede das famílias: um reconhecedor na fita seguro (que '
324641          'só diz sim em fórmula sem Nome) e completo (que diz sim em toda fórmula sem Nome) existe se e somente se vale \\texttt{AFronteira}; mostra também que '
324642          'a família tipada traz a diagonal e não é a casa dos pombos de Haken, que está tipada à parte, e que nessa, com n + 1 pombos em n buracos, a lista da '
324643          'máquina das mortes depois das n primeiras mortes tem ao menos n\\textsuperscript{n} vetores: nenhuma potência do comprimento da entrada cota essas '
324644          'listas; mostra ainda que o relógio da máquina das mortes, em passos de fita, é ao menos um terço da sua maior sombra, de modo que nenhum polinômio no '
324645          'comprimento é relógio dela em toda fórmula: a máquina das mortes, na ordem das letras dela, não habita a fronteira; e mostra que, para cada máquina '
324646          'que habite a fronteira, há um número de pombos em que ela nunca tem na fita tantas células quantos são os vetores dessa lista: quem habita a '
324647          'fronteira não guarda essa sombra escrita por inteiro; e mostra que essa casa dos pombos não cabe em balde de largura logarítmica de expoente fixo: '
324648          'para todo expoente c há um número de buracos em que a fórmula não tem largura induzida w, na ordem das letras, com 2\\textsuperscript{w+1} $\\leq$ '
324649          'L\\textsuperscript{c}; e mostra a cadeia na sombra das mortes: com as letras em ordem invertida, a cadeia, que tem Nome e cláusulas de até três '
324650          'lados, deixa na lista da máquina ao menos 2\\textsuperscript{n} vetores depois de n + 1 rodadas, e a máquina não escreve a saída em potência alguma '
324651          'do comprimento, enquanto a mesma cadeia, nas letras originais, sai em tempo polinomial: nessa família o custo desta máquina está na ordem das letras. '
324652          'A seção 7 mostra a Lagrangiana como escrita: escrever na fita, com relógio polinomial e lendo só a fórmula, o bit do seu zero, ou o leitor do '
324653          'sentido, é a própria fronteira; o gap do gerador da TGL na fórmula é $\\beta$\\_TGL por definição, e os seus passos levam cada vetor, no limite, à '
324654          'sua parte nos Nomes; o fluxo da Lagrangiana é o passo sem salto do Lindblad da fronteira e é o peso de Gibbs da fórmula, e a soma dos seus pesos '
324655          'decide em passos lineares sobre as 2\\textsuperscript{n} palavras, o que não é contar passos de fita; e a autorredução, que escreve o Nome '
324656          'consultando o decisor, tem a rodada, o laço e a composição montados na fita: dado o decisor completo, de relógio polinomial, uma máquina polinomial '
324657          'escreve o leitor do sentido, e ter a rodada polinomial é o mesmo que a fronteira. A seção 8 mostra, no psibit, no envio, no vão e no verbo, o que dar '
324658          'o relógio como observável decide: para os observáveis da própria execução, dá-los com cotas polinomiais é o mesmo que a máquina ter relógio '
324659          'polinomial; nos demais, só está tipada a leitura do bit a partir da grandeza dada, e produzi-la em tempo polinomial só a partir da fórmula segue '
324660          '[OPEN]; mostra também as três dobras, em que, com n + 1 meios-tempos de cortes, o feixe é ao menos 1 se e somente se há Nome, e escrever na fita o '
324661          'bit dessa leitura é a fronteira; e o ótimo e o perfeito: cumprir uma fração das cláusulas não é ter Nome, decidir se o ótimo chega a uma fração fixa '
324662          'é decidir o Nome, e a repetição de um procedimento com moeda apaga o erro sob a hipótese dos lances. A seção 9 mede em passos reais de fita a máquina '
324663          'exaustiva e o leitor de cinco pilhas. A seção 10 mostra o leitor por camadas, o pareamento e a parede em toda ordem do corte. A seção 11 mostra as '
324664          'guardas, as árvores e o resíduo, com a parede de cada regra na sua família. A seção 12 mostra a eliminação por tabelas, o fecho truncado e as cadeias '
324665          'de mortes, com as paredes de cada regra. A seção 13 mostra a palavra pela eliminação, a compressão, a paridade e a fatoração, com as cotas de cada '
324666          'representação; e mostra a fórmula escrita na paridade dos pares, o nome próprio, que é o Nome quando ele é um só, e a placa ajustada: para cada '
324667          'família finita de fórmulas existe, por contagem, uma lista fixa de tabelas de paridade tal que a fórmula tem Nome se e somente se alguma fórmula com '
324668          'tabela tem um só Nome, e um leitor que acerte nas fórmulas de um só Nome lê a família inteira; a contagem não dá a máquina que constrói a placa, e '
324669          'reconhecer na fita, em tempo polinomial, se uma fórmula de no máximo um Nome tem Nome segue sem termo. Nenhum módulo desta versão é termo de '
324670          '\\texttt{AFronteira}, que segue sem termo [OPEN].',
324671          '\\subsection*{2. A constante da luz, o corte e a emergência de $\\beta$\\_TGL}',
324672          'O corte de taxa $\\beta$ deixa o resíduo 1 $-$ $\\beta$ do que a leitura não fixa. Os itens abaixo dizem o que está demonstrado sobre a composição '
324673          'dos cortes, a velocidade que ela lê e o lugar de $\\beta$\\_TGL nessa leitura, e onde fica a parede.',
324674          '\\begin{itemize}',
324675          '\\item \\textbf{A soma do corte e o resíduo que multiplica} (módulo \\texttt{AConstanteDaLuzEOCorte}): os cortes compõem por \\texttt{somaDoCorte}, '
324676          '$\\beta$ $\\oplus$ $\\gamma$ = $\\beta$ + $\\gamma$ $-$ $\\beta$$\\gamma$, e os resíduos se multiplicam, 1 $-$ ($\\beta$ $\\oplus$ $\\gamma$) = (1 '
324677          '$-$ $\\beta$)(1 $-$ $\\gamma$) (\\texttt{o\\_\\allowbreak{}residuo\\_\\allowbreak{}multiplica}); o corte inteiro absorve qualquer outro e é o único '
324678          'que absorve (\\texttt{o\\_\\allowbreak{}inteiro\\_\\allowbreak{}absorve}, '
324679          '\\texttt{o\\_\\allowbreak{}inteiro\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}unico\\_\\allowbreak{}que\\_\\allowbreak{}absorve}); nenhum '
324680          'número finito de repetições de um corte parcial chega ao corte inteiro '
324681          '(\\texttt{o\\_\\allowbreak{}inteiro\\_\\allowbreak{}nao\\_\\allowbreak{}se\\_\\allowbreak{}alcanca}) [REAL].',
324682          '\\item \\textbf{O corte compõe como a soma de Einstein} (módulo \\texttt{AConstanteDaLuzEOCorte}): lida como velocidade, v($\\beta$) = '
324683          'c$\\cdot$$\\beta$/(2 $-$ $\\beta$), a composição dos cortes é a soma relativística de velocidades, para $\\beta$, $\\gamma$ $<$ 1 '
324684          '(\\texttt{o\\_\\allowbreak{}corte\\_\\allowbreak{}compoe\\_\\allowbreak{}como\\_\\allowbreak{}a\\_\\allowbreak{}soma\\_\\allowbreak{}de\\_\\allowbreak{}einstein}); '
324685          'o corte inteiro vai em c (\\texttt{o\\_\\allowbreak{}inteiro\\_\\allowbreak{}vai\\_\\allowbreak{}na\\_\\allowbreak{}luz}); todo corte parcial fica '
324686          'abaixo de c '
324687          '(\\texttt{a\\_\\allowbreak{}velocidade\\_\\allowbreak{}do\\_\\allowbreak{}corte\\_\\allowbreak{}fica\\_\\allowbreak{}abaixo\\_\\allowbreak{}da\\_\\allowbreak{}luz}); '
324688          'nenhum número finito de cortes chega a c, e c é o limite deles '
324689          '(\\texttt{nenhum\\_\\allowbreak{}numero\\_\\allowbreak{}finito\\_\\allowbreak{}de\\_\\allowbreak{}cortes\\_\\allowbreak{}chega\\_\\allowbreak{}a\\_\\allowbreak{}luz}, '
324690          '\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}limite\\_\\allowbreak{}dos\\_\\allowbreak{}cortes}) [REAL]. Que a '
324691          'soma de Einstein seja a da natureza é [KNOWN], fora do kernel.',
324692          '\\item \\textbf{O retorno do eco e a rapidez} (módulo \\texttt{AConstanteDaLuzEOCorte}): em v($\\beta$), o eco volta com a fração 1 $-$ $\\beta$ '
324693          '(\\texttt{o\\_\\allowbreak{}retorno\\_\\allowbreak{}do\\_\\allowbreak{}eco\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}residuo}), e o retorno '
324694          'determina a velocidade (\\texttt{o\\_\\allowbreak{}retorno\\_\\allowbreak{}determina\\_\\allowbreak{}a\\_\\allowbreak{}velocidade}); o retorno é a '
324695          'ida e volta do impulso '
324696          '(\\texttt{o\\_\\allowbreak{}retorno\\_\\allowbreak{}do\\_\\allowbreak{}eco\\_\\allowbreak{}e\\_\\allowbreak{}ida\\_\\allowbreak{}e\\_\\allowbreak{}volta}); '
324697          'a luz é direção própria do impulso, e é a única para rapidez não nula '
324698          '(\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}e\\_\\allowbreak{}propria\\_\\allowbreak{}do\\_\\allowbreak{}impulso}, '
324699          '\\texttt{so\\_\\allowbreak{}a\\_\\allowbreak{}luz\\_\\allowbreak{}e\\_\\allowbreak{}propria\\_\\allowbreak{}do\\_\\allowbreak{}impulso}); a rapidez '
324700          '$-$ln(1 $-$ $\\beta$)/2 se soma na composição e conta os cortes (\\texttt{a\\_\\allowbreak{}rapidez\\_\\allowbreak{}soma}, '
324701          '\\texttt{a\\_\\allowbreak{}rapidez\\_\\allowbreak{}conta\\_\\allowbreak{}os\\_\\allowbreak{}cortes}), e a velocidade do corte é c vezes a tangente '
324702          'hiperbólica dela '
324703          '(\\texttt{a\\_\\allowbreak{}velocidade\\_\\allowbreak{}do\\_\\allowbreak{}corte\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}tangente\\_\\allowbreak{}da\\_\\allowbreak{}rapidez}) '
324704          '[REAL].',
324705          '\\item \\textbf{Todo corte em (0, 1), e $\\beta$\\_TGL em particular, é o corte do retorno do seu eco, e a luz está dentro de $\\beta$\\_TGL} (módulo '
324706          '\\texttt{AConstanteDaLuzEOCorte}): para 0 $<$ $\\beta$\\_TGL $<$ 1, na velocidade v($\\beta$\\_TGL) o eco volta com 1 $-$ $\\beta$\\_TGL e a '
324707          'velocidade devolve o corte $\\beta$\\_TGL '
324708          '(\\texttt{betatgl\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}corte\\_\\allowbreak{}do\\_\\allowbreak{}retorno}); escrita a constante de '
324709          'estrutura fina pela carga, pela permissividade, por $\\hbar$ e por c, o produto $\\beta$\\_TGL$\\cdot$c não depende de c '
324710          '(\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}esta\\_\\allowbreak{}dentro\\_\\allowbreak{}de\\_\\allowbreak{}betatgl}) [REAL]. Parede, em teorema: '
324711          'o corte fixa v/c, não o número c; mudar a unidade de c escala todas as velocidades e preserva todas as composições '
324712          '(\\texttt{o\\_\\allowbreak{}valor\\_\\allowbreak{}de\\_\\allowbreak{}c\\_\\allowbreak{}nao\\_\\allowbreak{}sai\\_\\allowbreak{}do\\_\\allowbreak{}corte}); '
324713          'a composição sozinha não escolhe a leitura de volta, que vem da definição do retorno com 1 $-$ $\\beta$\\_TGL '
324714          '(\\texttt{a\\_\\allowbreak{}composicao\\_\\allowbreak{}nao\\_\\allowbreak{}escolhe\\_\\allowbreak{}a\\_\\allowbreak{}volta}) [REAL].',
324715          '\\item \\textbf{O passo do PsiBit em H4 é o corte} (módulo \\texttt{OCorteEmH4EALuz}): o passo é a leitura inteira mais o resíduo '
324716          '(\\texttt{o\\_\\allowbreak{}passo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}leitura\\_\\allowbreak{}mais\\_\\allowbreak{}o\\_\\allowbreak{}residuo}); '
324717          'dois passos de taxas $\\beta$ e $\\gamma$ são um passo de taxa $\\beta$ $\\oplus$ $\\gamma$ '
324718          '(\\texttt{o\\_\\allowbreak{}passo\\_\\allowbreak{}composto\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}corte\\_\\allowbreak{}composto}), e n '
324719          'passos são um corte (\\texttt{n\\_\\allowbreak{}passos\\_\\allowbreak{}sao\\_\\allowbreak{}um\\_\\allowbreak{}corte}); o passo inteiro é a leitura '
324720          '(\\texttt{o\\_\\allowbreak{}passo\\_\\allowbreak{}inteiro\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}leitura}); o passo em H4 compõe como a '
324721          'luz '
324722          '(\\texttt{o\\_\\allowbreak{}passo\\_\\allowbreak{}em\\_\\allowbreak{}H4\\_\\allowbreak{}compoe\\_\\allowbreak{}como\\_\\allowbreak{}a\\_\\allowbreak{}luz}); '
324723          'a constante da luz é a imagem do corte inteiro '
324724          '(\\texttt{a\\_\\allowbreak{}constante\\_\\allowbreak{}da\\_\\allowbreak{}luz\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}corte\\_\\allowbreak{}inteiro}); '
324725          'o mesmo vale com o par ligado, Ppar = |$\\Phi^{+}$$\\rangle$$\\langle$$\\Phi^{+}$| '
324726          '(\\texttt{em\\_\\allowbreak{}H4\\_\\allowbreak{}com\\_\\allowbreak{}o\\_\\allowbreak{}par\\_\\allowbreak{}ligado}), e a luz é a direção própria nos '
324727          'dois planos '
324728          '(\\texttt{a\\_\\allowbreak{}luz\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}direcao\\_\\allowbreak{}propria\\_\\allowbreak{}nos\\_\\allowbreak{}dois\\_\\allowbreak{}planos}) '
324729          '[REAL]. Parede: o corte em H4 fixa a razão v/c e não o valor de c (\\texttt{a\\_\\allowbreak{}parede\\_\\allowbreak{}da\\_\\allowbreak{}luz}) [REAL]. '
324730          'Que a constante da luz seja a manifestação do corte é leitura (seção 14).',
324731          '\\item \\textbf{A emergência de $\\beta$\\_TGL} (módulo \\texttt{AEmergenciaDeBetatgl}): com $\\beta$\\_TGL = $\\alpha$$\\cdot$$\\surd$e, $\\alpha$ a '
324732          'constante de estrutura fina medida, o radical $\\surd$e = e\\textsuperscript{1/2} é o volume mínimo da Meia-Nat '
324733          '(\\texttt{o\\_\\allowbreak{}radical\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}meia\\_\\allowbreak{}nat}), e ln($\\beta$\\_TGL/$\\alpha$) = '
324734          '1/2: o radical acrescenta exatamente meia nat (\\texttt{a\\_\\allowbreak{}radicalizacao\\_\\allowbreak{}entropica}); $\\alpha$ $<$ $\\beta$\\_TGL '
324735          '(\\texttt{a\\_\\allowbreak{}emergencia\\_\\allowbreak{}excede\\_\\allowbreak{}a\\_\\allowbreak{}compressao}); 0 $<$ $\\beta$\\_TGL $<$ 1 se e somente '
324736          'se $\\alpha$ $<$ e\\textsuperscript{$-$1/2} (\\texttt{a\\_\\allowbreak{}emergencia\\_\\allowbreak{}e\\_\\allowbreak{}interior}); a primeira aplicação '
324737          'do passo paga no máximo $\\beta$\\_TGL vezes a soma por cláusula sobre as 2\\textsuperscript{n} palavras, a derivada no zero '
324738          '(\\texttt{o\\_\\allowbreak{}tempo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}derivada\\_\\allowbreak{}no\\_\\allowbreak{}zero}); com '
324739          '$\\beta$\\_TGL interior, há Nome se e somente se em alguma aplicação o pagamento desce abaixo de $\\beta$\\_TGL, e sem Nome $\\beta$\\_TGL é pago em '
324740          'toda aplicação (\\texttt{a\\_\\allowbreak{}emergencia\\_\\allowbreak{}com\\_\\allowbreak{}leitura\\_\\allowbreak{}fiel}) [REAL]. Parede: a fórmula '
324741          'não fixa o valor de $\\alpha$; para todo $\\alpha$ entre 0 e e\\textsuperscript{$-$1/2} a forma vale, e o valor vem da medida '
324742          '(\\texttt{a\\_\\allowbreak{}formula\\_\\allowbreak{}nao\\_\\allowbreak{}fixa\\_\\allowbreak{}o\\_\\allowbreak{}valor}) [REAL]. A creditação de '
324743          '$\\beta$\\_TGL na natureza segue [OPEN] e pede 5$\\sigma$.',
324744          '\\end{itemize}',
324745          '\\subsection*{3. O par em H4: a assinatura de Lorentz, o triplo espectral, a estrela e a leitura conjunta}',
324746          'O bloco hermitiano 2$\\times$2 é o lugar onde o par é lido. Os itens abaixo dizem que forma quadrática a ação dos geradores sobre esse bloco deixa, '
324747          'como essa ação é o boost das cunhas do campo de Maxwell livre e o que ela dá em cada ponto do atlas curvo, que triplo espectral o par forma em H4 e '
324748          'que forma o reflexo do Nome deixa nos vetores reais do espelho, como a leitura conjunta do par lê a estrela da fórmula, e o que cada leitura não '
324749          'recupera.',
324750          '\\begin{itemize}',
324751          '\\item \\textbf{A assinatura forçada} (módulo \\texttt{Oficina418.AssinaturaDoPar}): se os três geradores de impulso do par, agindo sobre o bloco '
324752          'hermitiano pela tangente A X + X A$^{H}$, preservam uma forma real G de 4$\\times$4, então G é múltiplo de $\\eta$, a forma de Minkowski '
324753          '(\\texttt{rigidity}); a simetria de G sai como consequência, e métrica, cone nulo e não degeneração não são premissas; normalizada por G$_0$$_0$ = 1, '
324754          'a forma é única (\\texttt{normalized\\_\\allowbreak{}unique}) [REAL]. A parte de travamento é o gerador Kz (\\texttt{lockPart\\_\\allowbreak{}eq}); '
324755          'com a rotação Jx + Jz, ela gera os três impulsos por colchetes e dá a mesma unicidade '
324756          '(\\texttt{lock\\_\\allowbreak{}rotation\\_\\allowbreak{}unique}) [REAL]. Os controles dizem o que não basta: dois eixos deixam uma forma diagonal '
324757          'diferente de $\\eta$ (\\texttt{two\\_\\allowbreak{}axes\\_\\allowbreak{}allow\\_\\allowbreak{}split}); o travamento com a rotação coaxial Jz deixa '
324758          'outra (\\texttt{axial\\_\\allowbreak{}control}), e a forma geral que eles deixam é diagonal com dois parâmetros '
324759          '(\\texttt{axial\\_\\allowbreak{}normal\\_\\allowbreak{}form}); acrescentado um raio de determinante zero fora do eixo, nulo para G, a forma volta a '
324760          'ser múltiplo de $\\eta$ (\\texttt{one\\_\\allowbreak{}ray\\_\\allowbreak{}rigidity}); o raio do eixo é o Nome '
324761          '(\\texttt{axis\\_\\allowbreak{}is\\_\\allowbreak{}name}); com G$_0$$_0$ $>$ 0 ou determinante não nulo, a forma é de Lorentz por congruência '
324762          '(\\texttt{positive\\_\\allowbreak{}scale}, \\texttt{axial\\_\\allowbreak{}signature}) [REAL]. Estatuto: $\\eta$ forçada pela ação de spin sobre o '
324763          'bloco hermitiano, única a menos de escala, em dimensão finita [REAL]; a ligação ao grupo das cunhas e ao atlas curvo está nos dois itens seguintes, e '
324764          'nenhum atlas é reconstruído.',
324765          '\\item \\textbf{A assinatura e o grupo das cunhas} (módulo \\texttt{AAssinaturaEOGrupoDasCunhas}): o grupo das cunhas do campo de Maxwell livre, '
324766          'gerado pelas transformações ortogonais do espaço e pelos boosts do eixo da cunha, é exatamente o grupo de Lorentz ortócrono: uma transformação de '
324767          'Lorentz está nele se e somente se $\\Lambda$$_0$$_0$ $>$ 0 '
324768          '(\\texttt{o\\_\\allowbreak{}grupo\\_\\allowbreak{}das\\_\\allowbreak{}cunhas\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}ortocrono}); toda '
324769          'imagem da cunha direita por uma transformação de Lorentz, de qualquer das quatro componentes, seguida de uma translação, é cunha da família, com o '
324770          'vácuo cíclico e separador, a condição KMS do fluxo da cunha e Bisognano–Wichmann '
324771          '(\\texttt{toda\\_\\allowbreak{}cunha\\_\\allowbreak{}de\\_\\allowbreak{}lorentz\\_\\allowbreak{}esta\\_\\allowbreak{}na\\_\\allowbreak{}familia}, '
324772          '\\texttt{toda\\_\\allowbreak{}cunha\\_\\allowbreak{}de\\_\\allowbreak{}lorentz\\_\\allowbreak{}tem\\_\\allowbreak{}as\\_\\allowbreak{}tres\\_\\allowbreak{}pernas\\_\\allowbreak{}e\\_\\allowbreak{}bw}) '
324773          '[REAL]. O boost das cunhas é o fluxo de K1 '
324774          '(\\texttt{o\\_\\allowbreak{}boost\\_\\allowbreak{}das\\_\\allowbreak{}cunhas\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}fluxo\\_\\allowbreak{}de\\_\\allowbreak{}K1}); '
324775          'o boost de spin A($\\kappa$) = cosh($\\kappa$/2)$\\cdot$1 + 2$\\cdot$senh($\\kappa$/2)$\\cdot$Kx, com Kx = $\\sigma$x/2, é o fluxo de Kx '
324776          '(\\texttt{o\\_\\allowbreak{}boost\\_\\allowbreak{}de\\_\\allowbreak{}spin\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}fluxo\\_\\allowbreak{}de\\_\\allowbreak{}Kx}); '
324777          'e a congruência do bloco hermitiano por A($\\kappa$) é o boost das cunhas: a ação de spin sobre o bloco e o boost das cunhas são a mesma '
324778          'transformação (\\texttt{a\\_\\allowbreak{}ponte\\_\\allowbreak{}do\\_\\allowbreak{}spin}) [REAL]. A rigidez vale também com boosts finitos: uma forma '
324779          'bilinear invariante pelos boosts finitos dos três eixos, ou pelo grupo das cunhas, é múltipla de $\\eta$ '
324780          '(\\texttt{rigidez\\_\\allowbreak{}com\\_\\allowbreak{}boosts\\_\\allowbreak{}finitos}, '
324781          '\\texttt{o\\_\\allowbreak{}grupo\\_\\allowbreak{}das\\_\\allowbreak{}cunhas\\_\\allowbreak{}forca\\_\\allowbreak{}a\\_\\allowbreak{}assinatura}); '
324782          'dada uma forma preservada pelos três geradores de impulso do par, com G$_0$$_0$ $\\neq$ 0, as matrizes do grupo das cunhas são exatamente as '
324783          'isometrias ortócronas dela '
324784          '(\\texttt{o\\_\\allowbreak{}grupo\\_\\allowbreak{}das\\_\\allowbreak{}cunhas\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}da\\_\\allowbreak{}forma\\_\\allowbreak{}forcada}) '
324785          '[REAL]. Estatuto: no espaço-tempo plano, para o campo de Maxwell livre [REAL].',
324786          '\\item \\textbf{A cinemática do atlas curvo} (módulo \\texttt{ACinematicaDoAtlasCurvo}): em cada ponto de cada carta do registro gravitacional, a '
324787          'métrica é e$^{T}$$\\eta$e com e inversível; ela é preservada infinitesimalmente pelos três geradores de boost da moldura, e$^{-}$$^1$K$_i$e, e toda '
324788          'forma bilinear preservada por eles é múltipla dela (\\texttt{rigidez\\_\\allowbreak{}na\\_\\allowbreak{}moldura}, '
324789          '\\texttt{a\\_\\allowbreak{}assinatura\\_\\allowbreak{}em\\_\\allowbreak{}cada\\_\\allowbreak{}ponto}) [REAL]. Duas molduras da mesma métrica diferem '
324790          'por uma transformação de Lorentz, e a família das cunhas tangentes de um ponto, lida na moldura, não depende da moldura '
324791          '(\\texttt{molduras\\_\\allowbreak{}da\\_\\allowbreak{}mesma\\_\\allowbreak{}metrica}, '
324792          '\\texttt{cunhas\\_\\allowbreak{}independem\\_\\allowbreak{}da\\_\\allowbreak{}moldura}) [REAL]. O grupo das cunhas é transitivo nas direções nulas de '
324793          'cada folha do cone: toda direção nula não nula é a imagem de (1, 1, 0, 0) ou de $-$(1, 1, 0, 0) '
324794          '(\\texttt{transitivo\\_\\allowbreak{}nas\\_\\allowbreak{}nulas}) [REAL]. Transportado pela moldura em cada ponto, o grupo das cunhas leva as duas '
324795          'direções nulas de base de cada ponto a toda direção nula do ponto (\\texttt{cobre}, '
324796          '\\texttt{a\\_\\allowbreak{}cinematica\\_\\allowbreak{}do\\_\\allowbreak{}atlas\\_\\allowbreak{}curvo}), e a H3 nomeada no atlas inteiro se reduz a '
324797          'duas hipóteses: a covariância local do predicado de Clausius sob essa ação e a H3 nas duas direções de base de cada ponto '
324798          '(\\texttt{namedAtlasH3\\_\\allowbreak{}da\\_\\allowbreak{}covariancia\\_\\allowbreak{}local}) [REAL, condicional às duas]. Paredes: a covariância '
324799          'local do predicado de Clausius é carga, e com fonte anisotrópica a H3 falha '
324800          '(\\texttt{s8\\_\\allowbreak{}h3\\_\\allowbreak{}is\\_\\allowbreak{}load\\_\\allowbreak{}bearing}); a dinâmica do caso curvo, uma rede de cunhas num '
324801          'espaço-tempo curvo com Bisognano–Wichmann e KMS, não está construída [OPEN].',
324802          '\\item \\textbf{O triplo espectral do par e as três leituras} (módulo \\texttt{OTriploEspectralDoPar}): H4 = $\\mathbf{C}$$^2$ $\\otimes$ '
324803          '$\\mathbf{C}$$^2$ é escrito nas matrizes 2$\\times$2 pela leitura do par, com o par $\\Phi^{+}$ na matriz 1, o produto $\\langle$$\\xi$, '
324804          '$\\eta$$\\rangle$ = tr($\\xi$$^{H}$$\\eta$)/2 e o espelho J$\\xi$ = $\\xi$$^{H}$; para todo estado fiel diagonal $\\rho$ = e\\textsuperscript{$-$h}, '
324805          'com h = diag(h$_0$, h$_1$) real, sem condição sobre o traço, e o dígito $\\Omega$ = $\\rho$\\textsuperscript{1/2}, o dígito é ponto fixo do módulo e '
324806          'do espelho (\\texttt{o\\_\\allowbreak{}modulo\\_\\allowbreak{}fixa\\_\\allowbreak{}o\\_\\allowbreak{}digito}, '
324807          '\\texttt{o\\_\\allowbreak{}espelho\\_\\allowbreak{}fixa\\_\\allowbreak{}o\\_\\allowbreak{}digito}), é cíclico e separador '
324808          '(\\texttt{o\\_\\allowbreak{}digito\\_\\allowbreak{}gera\\_\\allowbreak{}o\\_\\allowbreak{}modulo}, '
324809          '\\texttt{o\\_\\allowbreak{}digito\\_\\allowbreak{}separa}), e valem a decomposição polar, S(a$\\Omega$) = J|S|(a$\\Omega$) = a$^{H}$$\\Omega$ '
324810          '(\\texttt{a\\_\\allowbreak{}polar}), |S|$^2$ = $\\Delta$ '
324811          '(\\texttt{o\\_\\allowbreak{}quadrado\\_\\allowbreak{}do\\_\\allowbreak{}modulo\\_\\allowbreak{}e\\_\\allowbreak{}delta}) e, entrada por entrada, |S| '
324812          '= exp($-$D/2), com D = [h, $\\cdot$] o hamiltoniano modular (\\texttt{moduloDe\\_\\allowbreak{}apply}, '
324813          '\\texttt{diracD\\_\\allowbreak{}diag\\_\\allowbreak{}apply}); as três leituras são uma '
324814          '(\\texttt{as\\_\\allowbreak{}tres\\_\\allowbreak{}leituras\\_\\allowbreak{}sao\\_\\allowbreak{}uma}) [REAL]. O módulo do dígito é, no par, o operador '
324815          'modular |S| = $\\Delta$\\textsuperscript{1/2} de Tomita. Para $\\rho$ positivo-definido qualquer, não necessariamente diagonal, o kernel já prova, no '
324816          'módulo \\texttt{FiniteTomita} e sem ponte tipada a este, que $\\Omega$ = $\\surd$$\\rho$ é cíclico e separador, S(x$\\Omega$) = x$^{H}$$\\Omega$, S = '
324817          'J$\\circ$$\\Delta$\\textsuperscript{1/2} e $\\Delta$\\textsuperscript{1/2}$\\circ$$\\Delta$\\textsuperscript{1/2} = $\\Delta$ '
324818          '(\\texttt{omega\\_\\allowbreak{}cyclic}, \\texttt{omega\\_\\allowbreak{}separating}, \\texttt{Sop\\_\\allowbreak{}tomita}, '
324819          '\\texttt{J\\_\\allowbreak{}deltaHalf}, \\texttt{deltaHalf\\_\\allowbreak{}deltaHalf}) [REAL]; a forma por entrada, |S| = exp($-$D/2), só está tipada '
324820          'na diagonal, e no caso não diagonal vem por conjugação unitária [KNOWN].',
324821          '\\item \\textbf{O triplo do par é ímpar; o triplo do sinal é par} (módulo \\texttt{OTriploEspectralDoPar}): com a álgebra inteira do par, '
324822          'M$_2$($\\mathbf{C}$), o Dirac D = [h, $\\cdot$], com h hermitiano, e o espelho J, valem a ordem zero e a primeira ordem, D é autoadjunto, J$^2$ = 1 e '
324823          'JD = $-$DJ, e a KO-dimensão é 1, e só 1 (\\texttt{ordem\\_\\allowbreak{}zero}, \\texttt{primeira\\_\\allowbreak{}ordem\\_\\allowbreak{}diracD}, '
324824          '\\texttt{diracD\\_\\allowbreak{}auto\\_\\allowbreak{}adjunto}, '
324825          '\\texttt{o\\_\\allowbreak{}triplo\\_\\allowbreak{}do\\_\\allowbreak{}par\\_\\allowbreak{}e\\_\\allowbreak{}impar\\_\\allowbreak{}de\\_\\allowbreak{}KO\\_\\allowbreak{}um}, '
324826          '\\texttt{ko\\_\\allowbreak{}um\\_\\allowbreak{}unico}); com a álgebra das diagonais, o espaço de dois pontos, o Dirac m(X$\\otimes$1 + 1$\\otimes$X) '
324827          'e a graduação $\\gamma$ = $\\Pi$ = $-$Z$\\otimes$Z, a paridade do psibit, os sinais são (+, +, +) e a KO-dimensão é 0, e só 0 '
324828          '(\\texttt{o\\_\\allowbreak{}triplo\\_\\allowbreak{}do\\_\\allowbreak{}sinal\\_\\allowbreak{}e\\_\\allowbreak{}par\\_\\allowbreak{}de\\_\\allowbreak{}KO\\_\\allowbreak{}zero}, '
324829          '\\texttt{ko\\_\\allowbreak{}zero\\_\\allowbreak{}unico}); o sinal da palavra está na álgebra, o sinal do verbo é o espelho dele, e a graduação é o '
324830          'produto dos dois sinais '
324831          '(\\texttt{a\\_\\allowbreak{}paridade\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}produto\\_\\allowbreak{}dos\\_\\allowbreak{}dois\\_\\allowbreak{}sinais}); '
324832          'o quadrado do Dirac é a dobra do espelho, D$^2$ = 2m$^2$(1 + X$\\otimes$X), e no lado de paridade $-$1 é 4m$^2$ vezes o projetor em $\\Phi^{+}$: o '
324833          'Nome sai do quadrado do Dirac '
324834          '(\\texttt{o\\_\\allowbreak{}quadrado\\_\\allowbreak{}do\\_\\allowbreak{}dirac\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}dobra\\_\\allowbreak{}do\\_\\allowbreak{}espelho}, '
324835          '\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}sai\\_\\allowbreak{}do\\_\\allowbreak{}quadrado\\_\\allowbreak{}do\\_\\allowbreak{}dirac}) [REAL]. '
324836          'Paredes: no par não há graduação: uma involução que comuta com toda a álgebra do par e com J, a menos de sinal, é $\\pm$1 '
324837          '(\\texttt{no\\_\\allowbreak{}par\\_\\allowbreak{}nao\\_\\allowbreak{}ha\\_\\allowbreak{}graduacao}), e uma graduação compatível com J mata o Dirac, D '
324838          '= 0 (\\texttt{a\\_\\allowbreak{}graduacao\\_\\allowbreak{}do\\_\\allowbreak{}par\\_\\allowbreak{}mata\\_\\allowbreak{}o\\_\\allowbreak{}dirac}); com '
324839          'h$_0$ = h$_1$, isto é, $\\rho$ múltiplo positivo da identidade (no par exato, h = 0, $\\rho$ = 1 e o dígito é $\\Phi^{+}$), o Dirac modular é zero e '
324840          'o módulo é a identidade: não há relógio '
324841          '(\\texttt{no\\_\\allowbreak{}par\\_\\allowbreak{}exato\\_\\allowbreak{}nao\\_\\allowbreak{}ha\\_\\allowbreak{}relogio}) [REAL].',
324842          '\\item \\textbf{O reflexo do Nome é a métrica: a assinatura (1, 3)} (módulo \\texttt{OTriploEspectralDoPar}): com P o projetor no dígito, o reflexo M '
324843          '= 2P $-$ 1 é a meia volta imaginária, M = P + e\\textsuperscript{i$\\pi$}(1 $-$ P), e P = (1 + M)/2: a inversão gera a projeção '
324844          '(\\texttt{o\\_\\allowbreak{}reflexo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}meia\\_\\allowbreak{}volta}, '
324845          '\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}media\\_\\allowbreak{}da\\_\\allowbreak{}inversao}); nos vetores '
324846          'reais do espelho, as matrizes hermitianas, $\\langle$$\\xi$, M$\\xi$$\\rangle$ = det $\\xi$ '
324847          '(\\texttt{o\\_\\allowbreak{}reflexo\\_\\allowbreak{}do\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}metrica}), e nas '
324848          'coordenadas (t, x, y, z) det = t$^2$ $-$ x$^2$ $-$ y$^2$ $-$ z$^2$ '
324849          '(\\texttt{as\\_\\allowbreak{}coordenadas\\_\\allowbreak{}de\\_\\allowbreak{}minkowski}); o dígito é o tempo, M1 = 1, e as direções sem traço são o '
324850          'espaço, M$\\sigma$ = $-$$\\sigma$ (\\texttt{o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}tempo}); $\\xi$ $\\mapsto$ '
324851          'g$\\xi$g$^{H}$, com |det g| = 1, guarda a realidade do espelho e a forma (\\texttt{lorentz\\_\\allowbreak{}preserva}) [REAL]. É uma segunda via, '
324852          'independente da rigidez do item anterior (\\texttt{rigidity}), pela qual a assinatura de Lorentz sai do par; as duas valem em dimensão finita, e '
324853          'nenhuma reconstrói um espaço-tempo nem passa ao caso curvo [OPEN].',
324854          '\\item \\textbf{O $\\surd$e no triplo: o $\\tfrac12$ é do módulo, o e é do fluxo, o nat é dado} (módulo \\texttt{OTriploEspectralDoPar}): o fator '
324855          'positivo cujo quadrado é e é e\\textsuperscript{1/2}, e só ele (\\texttt{a\\_\\allowbreak{}raiz\\_\\allowbreak{}e\\_\\allowbreak{}forcada}); o fluxo '
324856          'modular $\\Delta$\\textsuperscript{it}, levado ao meio da faixa imaginária, t = $-$i/2, é o módulo |S| = $\\Delta$\\textsuperscript{1/2} '
324857          '(\\texttt{o\\_\\allowbreak{}modulo\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}fluxo\\_\\allowbreak{}na\\_\\allowbreak{}meia\\_\\allowbreak{}faixa}); '
324858          'na letra fora da diagonal, com gap de um nat, o módulo é $\\surd$e '
324859          '(\\texttt{o\\_\\allowbreak{}modulo\\_\\allowbreak{}na\\_\\allowbreak{}letra\\_\\allowbreak{}num\\_\\allowbreak{}nat}, '
324860          '\\texttt{a\\_\\allowbreak{}raiz\\_\\allowbreak{}de\\_\\allowbreak{}e\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}fluxo\\_\\allowbreak{}imaginario}) '
324861          '[REAL]. Parede: o nat não sai do triplo: para todo gap g o triplo do par vale inteiro, o módulo na letra é e\\textsuperscript{g/2}, e ele é $\\surd$e '
324862          'se e somente se g = 1 (\\texttt{o\\_\\allowbreak{}nat\\_\\allowbreak{}nao\\_\\allowbreak{}sai\\_\\allowbreak{}do\\_\\allowbreak{}triplo}) [REAL]. Que '
324863          'o gap seja um nat é definição, não teorema do triplo; $\\alpha$ entra como dado; o coeficiente de Einstein–Hilbert da ação espectral não está tipado '
324864          '[OPEN].',
324865          '\\item \\textbf{A lei do par e o oposto espectral} (módulo \\texttt{Oficina418.LeiDoPar}): no bloco 2$\\times$2, o oposto de X é o traço de X vezes a '
324866          'identidade menos X (\\texttt{opposite\\_\\allowbreak{}eq}); esse espelho não é a conjugação de Tomita '
324867          '(\\texttt{mirror\\_\\allowbreak{}is\\_\\allowbreak{}not\\_\\allowbreak{}tomita}); X vezes o seu oposto é o determinante vezes a identidade '
324868          '(\\texttt{joint\\_\\allowbreak{}is\\_\\allowbreak{}scalar}); num estado de traço 1, a leitura conjunta de X e do seu oposto é o determinante '
324869          '(\\texttt{reading\\_\\allowbreak{}forced}), e a forma polar dessa leitura é $\\eta$ (\\texttt{polarization\\_\\allowbreak{}result}) [REAL, sob traço '
324870          '1].',
324871          '\\item \\textbf{A ponte da estrela} (módulo \\texttt{Oficina418.PonteEstrela}): o teste do par lê, pelas coordenadas da forma, o bit da estrela da '
324872          'fórmula em toda palavra; a forma $\\eta$ o realiza (\\texttt{realizes\\_\\allowbreak{}star}); uma forma simétrica que o realiza em todo Nome de traço '
324873          '1 é $\\eta$ (\\texttt{unique\\_\\allowbreak{}extension}, \\texttt{signature\\_\\allowbreak{}from\\_\\allowbreak{}star}), e o resultado finito do par '
324874          'junta as duas coisas (\\texttt{finite\\_\\allowbreak{}pair\\_\\allowbreak{}result}) [REAL, sob simetria e acordo em todo átomo de traço 1]. Estender '
324875          'a leitura a todo contexto binário é escolha do desenho; um contexto só não basta (próximo item).',
324876          '\\item \\textbf{O controle de um contexto} (módulo \\texttt{Oficina418.ControlePar}): uma forma simétrica, não degenerada, com G$_0$$_0$ = 1, '
324877          'reproduz a tabela da estrela no eixo preferido (\\texttt{counter\\_\\allowbreak{}exact\\_\\allowbreak{}on\\_\\allowbreak{}axis}) e falha a '
324878          'preservação pelo travamento, a fase e as leituras iguais; acordo num só contexto binário não força $\\eta$ '
324879          '(\\texttt{one\\_\\allowbreak{}context\\_\\allowbreak{}insufficient}) [REAL].',
324880          '\\item \\textbf{Seis bases e dez testes} (módulo \\texttt{Oficina418.SeisBases}): os seis raios são projetores hermitianos de traço 1 e determinante '
324881          'zero (\\texttt{six\\_\\allowbreak{}projectors}); dez testes escalares forçam $\\eta$ numa forma simétrica '
324882          '(\\texttt{ten\\_\\allowbreak{}force\\_\\allowbreak{}tensor}), e o acordo espectral equivale aos dez testes '
324883          '(\\texttt{finite\\_\\allowbreak{}criterion}) [REAL, para G real 4$\\times$4 simétrica].',
324884          '\\item \\textbf{O projetor da estrela e a palavra} (módulo \\texttt{Oficina418.ProjetorEstrela}): a marca projeta nos setores pares das duas '
324885          'conjugações e vale o traço sobre 2 vezes a identidade (\\texttt{mark\\_\\allowbreak{}formula}); é idempotente (\\texttt{idempotent}); um Nome é '
324886          'palavra se e somente se o seu projetor é a identidade (\\texttt{palavra\\_\\allowbreak{}iff\\_\\allowbreak{}faithful}); a palavra junto do Nome segue '
324887          'de uma ponte nomeada entre o projetor e o registro (\\texttt{word\\_\\allowbreak{}and\\_\\allowbreak{}name}) [REAL; o último sob a ponte]. A marca '
324888          'testa um nome apresentado, não a existência de uma palavra.',
324889          '\\item \\textbf{A palavra do par} (módulo \\texttt{Oficina418.OraculoPalavra}): com projetor diferente de 0 e de 1, o Nome do par é palavra se e '
324890          'somente se as duas avaliações dadas valem (\\texttt{oracle\\_\\allowbreak{}pair}), o Nome de uma palavra é palavra se e somente se a palavra verifica '
324891          'a estrela da fórmula na fita (\\texttt{oracle\\_\\allowbreak{}word}), e isso não depende do Nome escolhido '
324892          '(\\texttt{oracle\\_\\allowbreak{}independent}) [REAL]. As duas avaliações são dadas: o módulo lê uma conjunção, não procura a palavra nem decide SAT.',
324893          '\\item \\textbf{Três zeros e o bit conjunto} (módulo \\texttt{Oficina418.TresZeros}): sobre os quatro lugares, o bit conjunto tem a tabela de três '
324894          'zeros e um um (\\texttt{full\\_\\allowbreak{}table}); a saída perde o lugar, e nenhuma restauração o recupera '
324895          '(\\texttt{the\\_\\allowbreak{}output\\_\\allowbreak{}loses\\_\\allowbreak{}the\\_\\allowbreak{}slot}); o alfabeto inteiro é fixo pelas duas '
324896          'conjugações (\\texttt{whole\\_\\allowbreak{}alphabet\\_\\allowbreak{}modular\\_\\allowbreak{}fixed}) [REAL].',
324897          '\\item \\textbf{A porta unitária e a diferença} (módulos \\texttt{PalavraCNF418.UnitaryPair}, \\texttt{PalavraCNF418.StarBridge}): a porta de H4 que '
324898          'leva |a, b$\\rangle$ a |a, a $\\oplus$ b$\\rangle$ é unitária (\\texttt{unitary\\_\\allowbreak{}matrix}); o XOR sozinho não devolve o par nem a '
324899          'disjunção (\\texttt{xor\\_\\allowbreak{}no\\_\\allowbreak{}decoder}), e com a referência a devolve '
324900          '(\\texttt{answer\\_\\allowbreak{}with\\_\\allowbreak{}reference}); a porta leva o estado do par às duas respostas de cofator '
324901          '(\\texttt{cofactor\\_\\allowbreak{}bridge}), e nenhuma função só da diferença calcula a leitura do Nome '
324902          '(\\texttt{difference\\_\\allowbreak{}no\\_\\allowbreak{}reader}) [REAL]. Não há circuito nem dinâmica física: são identidades e negativos de '
324903          'decodificação.',
324904          '\\item \\textbf{O relógio da estrela e o critério diagonal} (módulos \\texttt{Residuo418.ClockStar}, \\texttt{Residuo418.Diagonal}): o bit comum e o '
324905          'bit ímpar das leituras do psibit escrevem a estrela como diferença (\\texttt{star\\_\\allowbreak{}and\\_\\allowbreak{}difference}), e sob o '
324906          'pareamento das duas faces o bit da existência é lido pela face do falso (\\texttt{star\\_\\allowbreak{}decides\\_\\allowbreak{}iff}); um literal só '
324907          'mostra que o pareamento falha (\\texttt{single\\_\\allowbreak{}literal}) [REAL]. Numa álgebra de operadores com vetor cíclico $\\Omega$ e J '
324908          'antilinear com J$\\Omega$ = $\\Omega$, a comutação de JaJ com a álgebra equivale à diagonal fixa (\\texttt{diagonal\\_\\allowbreak{}criterion}) '
324909          '[REAL, sob densidade e J$\\Omega$ = $\\Omega$]; a condição diagonal não é mostrada para nenhum par concreto [OPEN].',
324910          '\\end{itemize}',
324911          '\\subsection*{4. A fórmula como functor, o ponto de contradição e as leituras do traço}',
324912          'Codificar e ler de volta é a identidade, e o lido da fita está em bijeção com as fórmulas; que a fórmula seja a sua própria codificação é leitura '
324913          '[INPUT/ONTO] (seção 14). Os itens abaixo dizem o que cada leitura faz com ela, o custo que cada uma liga ao relógio e o ponto exato em que cada uma, '
324914          'levada à fita com relógio polinomial, é a própria fronteira.',
324915          '\\begin{itemize}',
324916          '\\item \\textbf{A fórmula como functor} (módulo \\texttt{AFormulaComoFunctor}): ler o código devolve a fórmula '
324917          '(\\texttt{ler\\_\\allowbreak{}o\\_\\allowbreak{}codigo\\_\\allowbreak{}devolve\\_\\allowbreak{}a\\_\\allowbreak{}formula}); codificar e ler de volta '
324918          'é a identidade (\\texttt{codificar\\_\\allowbreak{}e\\_\\allowbreak{}ler\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}); a leitura '
324919          'da fita fixa o código (\\texttt{a\\_\\allowbreak{}codificacao\\_\\allowbreak{}e\\_\\allowbreak{}idempotente}); o lido da fita está em bijeção com as '
324920          'fórmulas, pela codificação '
324921          '(\\texttt{o\\_\\allowbreak{}lido\\_\\allowbreak{}da\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}formula}) [REAL]. '
324922          'Paredes: toda função das fórmulas nos bits, computável ou não, rápida ou lenta, é seta da mesma categoria, e a estrutura de functor não escolhe a '
324923          'resposta nem conta passos (\\texttt{toda\\_\\allowbreak{}resposta\\_\\allowbreak{}e\\_\\allowbreak{}transporte}); \\texttt{decideSAT} é seta, e '
324924          '\\texttt{AFronteira} é exatamente haver máquina de fita com relógio polinomial para ela '
324925          '(\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}nao\\_\\allowbreak{}vem\\_\\allowbreak{}do\\_\\allowbreak{}functor}) [REAL].',
324926          '\\item \\textbf{A máquina 1 = 1 e o percurso das dobras} (módulo \\texttt{AMaquinaUmIgualUm}): o percurso integral tem 2\\textsuperscript{n} $-$ 1 '
324927          'dobras para toda fórmula de n letras (\\texttt{as\\_\\allowbreak{}dobras\\_\\allowbreak{}do\\_\\allowbreak{}percurso\\_\\allowbreak{}integral}, '
324928          '\\texttt{para\\_\\allowbreak{}toda\\_\\allowbreak{}formula\\_\\allowbreak{}2n\\_\\allowbreak{}menos\\_\\allowbreak{}um}); as folhas, onde as dobras '
324929          'se completam, são 2\\textsuperscript{n} (\\texttt{o\\_\\allowbreak{}numero\\_\\allowbreak{}de\\_\\allowbreak{}folhas}, '
324930          '\\texttt{a\\_\\allowbreak{}soma\\_\\allowbreak{}das\\_\\allowbreak{}folhas}); completas as dobras, a fronteira é lida '
324931          '(\\texttt{completas\\_\\allowbreak{}as\\_\\allowbreak{}dobras\\_\\allowbreak{}a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}lida}); '
324932          'escolhida a face certa em cada letra, n dobras levam ao Nome, e a escolha da face é um reconhecimento '
324933          '(\\texttt{com\\_\\allowbreak{}o\\_\\allowbreak{}reconhecedor\\_\\allowbreak{}bastam\\_\\allowbreak{}n\\_\\allowbreak{}dobras}) [REAL]. Paredes: quem '
324934          'lê 1 = 1 só nas folhas e deixa uma de fora é enganado '
324935          '(\\texttt{quem\\_\\allowbreak{}le\\_\\allowbreak{}so\\_\\allowbreak{}as\\_\\allowbreak{}folhas\\_\\allowbreak{}percorre\\_\\allowbreak{}todas}); com '
324936          'menos de 2\\textsuperscript{n} folhas lidas há duas fórmulas indistinguíveis, uma com Nome e outra sem '
324937          '(\\texttt{menos\\_\\allowbreak{}de\\_\\allowbreak{}2n\\_\\allowbreak{}folhas\\_\\allowbreak{}nao\\_\\allowbreak{}decidem}) [REAL]. O custo do '
324938          'reconhecimento na fita não está dado [OPEN].',
324939          '\\item \\textbf{O ponto de contradição como operador} (módulo \\texttt{OPontoDeContradicaoComoOperador}): o projetor da fórmula é nulo se e somente '
324940          'se a fórmula é contradição '
324941          '(\\texttt{o\\_\\allowbreak{}projetor\\_\\allowbreak{}e\\_\\allowbreak{}nada\\_\\allowbreak{}sse\\_\\allowbreak{}contradicao}, '
324942          '\\texttt{nada\\_\\allowbreak{}pode\\_\\allowbreak{}ser\\_\\allowbreak{}puro\\_\\allowbreak{}desde\\_\\allowbreak{}que\\_\\allowbreak{}seja\\_\\allowbreak{}mentira}); '
324943          'o reflexo é R = 1 $-$ 2E '
324944          '(\\texttt{o\\_\\allowbreak{}reflexo\\_\\allowbreak{}e\\_\\allowbreak{}um\\_\\allowbreak{}menos\\_\\allowbreak{}duas\\_\\allowbreak{}vezes\\_\\allowbreak{}o\\_\\allowbreak{}projetor}), '
324945          'volta a si, R$^2$ = 1 (\\texttt{o\\_\\allowbreak{}ato\\_\\allowbreak{}reflexivo\\_\\allowbreak{}volta\\_\\allowbreak{}a\\_\\allowbreak{}si}), e no '
324946          'ponto de contradição é a identidade '
324947          '(\\texttt{no\\_\\allowbreak{}ponto\\_\\allowbreak{}de\\_\\allowbreak{}contradicao\\_\\allowbreak{}o\\_\\allowbreak{}reflexo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}identidade}); '
324948          'o pagamento somado ao longo de K aplicações não passa de $\\beta$$\\cdot$K$\\cdot$m '
324949          '(\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}dentro\\_\\allowbreak{}do\\_\\allowbreak{}relogio}); no relógio do pareamento, com K o menor '
324950          'inteiro $\\geq$ (n ln 2 + ln(2/$\\beta$))/$\\beta$, o corte decide e o custo total não passa de m$\\cdot$(n ln 2 + ln(2/$\\beta$) + $\\beta$) na '
324951          'unidade do funcional, porque o 1/$\\beta$ do relógio cancela o $\\beta$ do custo '
324952          '(\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}ligado\\_\\allowbreak{}ao\\_\\allowbreak{}custo}) [REAL]. Que a unidade do funcional seja um '
324953          'passo de fita equivale a \\texttt{AFronteira} [OPEN].',
324954          '\\item \\textbf{O módulo conjugado da leitura} (módulo \\texttt{OModuloConjugadoDaLeitura}): no ângulo de Miguel, cos$^2$ $\\theta_M$ = 1 $-$ '
324955          '$\\beta$ (\\texttt{o\\_\\allowbreak{}cosseno\\_\\allowbreak{}de\\_\\allowbreak{}miguel}), e a soma das 2\\textsuperscript{n} palavras depois de k '
324956          'aplicações é a soma de cos$^2$ $\\theta_M$ elevado a k vezes o custo de cada palavra '
324957          '(\\texttt{o\\_\\allowbreak{}feixe\\_\\allowbreak{}no\\_\\allowbreak{}angulo\\_\\allowbreak{}de\\_\\allowbreak{}miguel}); essa soma tende ao número de '
324958          'Nomes (\\texttt{o\\_\\allowbreak{}ponto\\_\\allowbreak{}assintotico}): sem Nome tende a zero, o vazio, e com Nome não '
324959          '(\\texttt{sem\\_\\allowbreak{}nome\\_\\allowbreak{}o\\_\\allowbreak{}ponto\\_\\allowbreak{}assintotico\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}vazio}, '
324960          '\\texttt{com\\_\\allowbreak{}nome\\_\\allowbreak{}o\\_\\allowbreak{}ponto\\_\\allowbreak{}assintotico\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}vazio}); '
324961          'o fator 1 $-$ $\\beta$ não volta a si, enquanto R$^2$ = 1: o sacrifício não é o reflexo '
324962          '(\\texttt{o\\_\\allowbreak{}sacrificio\\_\\allowbreak{}nao\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}reflexo}); há Nome se e somente se há '
324963          'palavra de custo zero, e essa palavra é a referência que liga o retorno à fórmula (\\texttt{o\\_\\allowbreak{}retorno\\_\\allowbreak{}referenciado}) '
324964          '[REAL]. Parede: o conjugado sozinho não guarda a referência '
324965          '(\\texttt{o\\_\\allowbreak{}conjugado\\_\\allowbreak{}nao\\_\\allowbreak{}guarda\\_\\allowbreak{}a\\_\\allowbreak{}referencia}) [REAL].',
324966          '\\item \\textbf{A referência e o custo geométrico} (módulo \\texttt{AReferenciaEOCustoGeometrico}): o bit “o piso é zero” é o reconhecimento do Nome '
324967          '(\\texttt{o\\_\\allowbreak{}piso\\_\\allowbreak{}reconhece}); lido letra a letra, o custo geométrico devolve uma palavra de custo zero, a referência, '
324968          'em n leituras do piso '
324969          '(\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}geometrico\\_\\allowbreak{}por\\_\\allowbreak{}letra\\_\\allowbreak{}diz\\_\\allowbreak{}qual}); o '
324970          'peso da sonda é $\\beta$\\_TGL, exatamente o pagamento que, sem Nome, se cobra em toda aplicação, e há Nome se e somente se em alguma aplicação o '
324971          'pagamento desce abaixo desse peso (\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}invoca\\_\\allowbreak{}a\\_\\allowbreak{}sonda}) [REAL]. Parede: '
324972          'duas palavras distintas têm o mesmo piso e o mesmo pagamento em toda aplicação e Nomes diferentes; lido na fórmula inteira, o custo geométrico diz '
324973          'que há Nome, não qual '
324974          '(\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}geometrico\\_\\allowbreak{}sozinho\\_\\allowbreak{}nao\\_\\allowbreak{}diz\\_\\allowbreak{}qual}) '
324975          '[REAL].',
324976          '\\item \\textbf{A máquina do ponto de contradição} (módulo \\texttt{AMaquinaDoPontoDeContradicao}): cada entrada do projetor e do reflexo é calculada '
324977          '(\\texttt{a\\_\\allowbreak{}entrada\\_\\allowbreak{}de\\_\\allowbreak{}E}, '
324978          '\\texttt{a\\_\\allowbreak{}entrada\\_\\allowbreak{}do\\_\\allowbreak{}reflexo}) e escrita na fita em no máximo 20$\\cdot$((letras + 1)(n + 1)) + 25 '
324979          'passos (\\texttt{a\\_\\allowbreak{}entrada\\_\\allowbreak{}de\\_\\allowbreak{}E\\_\\allowbreak{}na\\_\\allowbreak{}fita}, '
324980          '\\texttt{a\\_\\allowbreak{}entrada\\_\\allowbreak{}do\\_\\allowbreak{}reflexo\\_\\allowbreak{}na\\_\\allowbreak{}fita}); o projetor é nulo se e '
324981          'somente se não há Nome (\\texttt{o\\_\\allowbreak{}operador\\_\\allowbreak{}inteiro\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nome}) '
324982          '[REAL]. Paredes: com menos de 2\\textsuperscript{n} entradas da diagonal lidas há duas fórmulas que concordam em todas elas, uma com Nome e outra sem '
324983          '(\\texttt{quem\\_\\allowbreak{}le\\_\\allowbreak{}menos\\_\\allowbreak{}de\\_\\allowbreak{}2n\\_\\allowbreak{}entradas\\_\\allowbreak{}nao\\_\\allowbreak{}decide}); '
324984          'o operador inteiro na fita, com relógio polinomial, é a fronteira '
324985          '(\\texttt{o\\_\\allowbreak{}operador\\_\\allowbreak{}inteiro\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) '
324986          '[REAL].',
324987          '\\item \\textbf{O bootstrap do brilho} (módulo \\texttt{OBootstrapDoBrilho}): o bit é o Nome '
324988          '(\\texttt{ilumina\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nome}); em toda letra, o bit é o “ou” dos bits das duas faces, e o bit se '
324989          'escreve a partir de si mesmo (\\texttt{a\\_\\allowbreak{}equacao\\_\\allowbreak{}do\\_\\allowbreak{}bootstrap}); toda função que cumpre a equação é o '
324990          '“ou” dos seus valores nas folhas (\\texttt{pelas\\_\\allowbreak{}folhas}), e toda função que cumpre a equação e acerta nas folhas é o bit: o ponto '
324991          'fixo é único (\\texttt{o\\_\\allowbreak{}unico\\_\\allowbreak{}ocupante}) [REAL]. Paredes: desdobrada, a equação percorre 2\\textsuperscript{n} '
324992          'folhas (\\texttt{o\\_\\allowbreak{}bootstrap\\_\\allowbreak{}desdobrado\\_\\allowbreak{}le\\_\\allowbreak{}2n\\_\\allowbreak{}folhas}); o bootstrap '
324993          'selado, que é outro objeto, não tem cota polinomial (\\texttt{o\\_\\allowbreak{}bootstrap\\_\\allowbreak{}selado}); o ponto fixo na fita, com relógio '
324994          'polinomial, é a fronteira '
324995          '(\\texttt{o\\_\\allowbreak{}ponto\\_\\allowbreak{}fixo\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) '
324996          '[REAL].',
324997          '\\item \\textbf{A fronteira é o não trivial} (módulo \\texttt{AFronteiraEONaoTrivial}): o trivial é imediato '
324998          '(\\texttt{o\\_\\allowbreak{}trivial\\_\\allowbreak{}e\\_\\allowbreak{}imediato}); para toda palavra w há duas fórmulas não triviais, a nominada e a '
324999          'fechada, com custos que só diferem em w '
325000          '(\\texttt{em\\_\\allowbreak{}toda\\_\\allowbreak{}folha\\_\\allowbreak{}ha\\_\\allowbreak{}um\\_\\allowbreak{}par\\_\\allowbreak{}nao\\_\\allowbreak{}trivial}); '
325001          'a nominada tem Nome e a fechada não tem (\\texttt{a\\_\\allowbreak{}palavra\\_\\allowbreak{}tem\\_\\allowbreak{}nome}, '
325002          '\\texttt{a\\_\\allowbreak{}fechada\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}nome}) [REAL]. Parede: o não trivial na fita, com relógio '
325003          'polinomial, é a fronteira '
325004          '(\\texttt{o\\_\\allowbreak{}nao\\_\\allowbreak{}trivial\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) '
325005          '[REAL].',
325006          '\\item \\textbf{O seletor como ponto flutuante} (módulo \\texttt{OSeletorComoPontoFlutuante}): sem Nome a densidade é zero '
325007          '(\\texttt{sem\\_\\allowbreak{}nome\\_\\allowbreak{}a\\_\\allowbreak{}densidade\\_\\allowbreak{}e\\_\\allowbreak{}zero}); com Nome ela tem o degrau '
325008          '2\\textsuperscript{$-$n} (\\texttt{com\\_\\allowbreak{}nome\\_\\allowbreak{}o\\_\\allowbreak{}degrau}); n + 1 bits bastam para separar '
325009          '(\\texttt{n\\_\\allowbreak{}mais\\_\\allowbreak{}um\\_\\allowbreak{}bits\\_\\allowbreak{}bastam}), e a mantissa de um bit basta '
325010          '(\\texttt{a\\_\\allowbreak{}mantissa\\_\\allowbreak{}de\\_\\allowbreak{}um\\_\\allowbreak{}bit\\_\\allowbreak{}basta}); o vazio não tem Nome '
325011          '(\\texttt{o\\_\\allowbreak{}vazio\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}nome}) [REAL]. Paredes: com precisão '
325012          '2\\textsuperscript{$-$p} e p $\\leq$ n, a leitura zero serve tanto a uma fórmula com Nome quanto a uma sem Nome '
325013          '(\\texttt{com\\_\\allowbreak{}n\\_\\allowbreak{}bits\\_\\allowbreak{}nao\\_\\allowbreak{}separa}); o ponto flutuante na fita, com relógio polinomial, '
325014          'é a fronteira '
325015          '(\\texttt{o\\_\\allowbreak{}ponto\\_\\allowbreak{}flutuante\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) '
325016          '[REAL].',
325017          '\\item \\textbf{A cota do ciclo} (módulo \\texttt{ACotaDoCiclo}): a unidade é positiva '
325018          '(\\texttt{a\\_\\allowbreak{}unidade\\_\\allowbreak{}e\\_\\allowbreak{}positiva}); reconhecer e descer custam '
325019          '(\\texttt{o\\_\\allowbreak{}reconhecimento\\_\\allowbreak{}custa}, \\texttt{a\\_\\allowbreak{}descida\\_\\allowbreak{}custa}); com Nome, o ciclo '
325020          'entrega um Nome em n reconhecimentos (\\texttt{o\\_\\allowbreak{}ciclo\\_\\allowbreak{}acha\\_\\allowbreak{}o\\_\\allowbreak{}nome}), e o ciclo '
325021          'inteiro custa no máximo n$\\cdot$(m + n)$\\cdot$(n ln 2 + ln(2/$\\beta$) + $\\beta$), com m o tamanho da fórmula, na unidade do funcional '
325022          '(\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}do\\_\\allowbreak{}ciclo}); o gerador $\\beta$$\\cdot$(projetor $-$ 1), restrito às palavras, vale 0 '
325023          'ou $-$$\\beta$ em cada palavra (\\texttt{o\\_\\allowbreak{}gerador\\_\\allowbreak{}na\\_\\allowbreak{}palavra}, '
325024          '\\texttt{o\\_\\allowbreak{}espectro\\_\\allowbreak{}do\\_\\allowbreak{}gerador}); com $\\beta$ $\\neq$ 0, a raiz, o valor 0, está exatamente nos '
325025          'Nomes, há raiz se e somente se há Nome, e o ciclo acha a raiz dentro da mesma cota '
325026          '(\\texttt{a\\_\\allowbreak{}raiz\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}nome}, '
325027          '\\texttt{ha\\_\\allowbreak{}raiz\\_\\allowbreak{}sse\\_\\allowbreak{}ha\\_\\allowbreak{}nome}, '
325028          '\\texttt{o\\_\\allowbreak{}ciclo\\_\\allowbreak{}acha\\_\\allowbreak{}a\\_\\allowbreak{}raiz}) [REAL]; como o projetor é uma matriz diagonal, esses '
325029          'valores são os valores próprios do gerador, e o espectro está em \\{0, $-$$\\beta$\\} [KNOWN]. Parede: a unidade do funcional é uma aplicação do '
325030          'passo, que soma sobre as 2\\textsuperscript{n} palavras; a mesma cota em passos de fita é a fronteira '
325031          '(\\texttt{a\\_\\allowbreak{}cota\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) [REAL], e '
325032          'segue [OPEN].',
325033          '\\item \\textbf{A leitura antecipada do traço} (módulo \\texttt{Espelho418.ALeituraAntecipadaDoTraco}): a leitura é o traço '
325034          '(\\texttt{a\\_\\allowbreak{}leitura\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}traco}), e a leitura antecipada só vê o traço '
325035          '(\\texttt{a\\_\\allowbreak{}leitura\\_\\allowbreak{}antecipada\\_\\allowbreak{}so\\_\\allowbreak{}ve\\_\\allowbreak{}o\\_\\allowbreak{}traco}); uma '
325036          'sonda de peso fixo não lê a fórmula '
325037          '(\\texttt{a\\_\\allowbreak{}sonda\\_\\allowbreak{}de\\_\\allowbreak{}peso\\_\\allowbreak{}fixo\\_\\allowbreak{}nao\\_\\allowbreak{}le\\_\\allowbreak{}a\\_\\allowbreak{}formula}); '
325038          'o traço da entrada é o do passo '
325039          '(\\texttt{o\\_\\allowbreak{}traco\\_\\allowbreak{}da\\_\\allowbreak{}entrada\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}do\\_\\allowbreak{}passo}), '
325040          'e a leitura antecipada do traço da fórmula separa pela entrada '
325041          '(\\texttt{a\\_\\allowbreak{}leitura\\_\\allowbreak{}antecipada\\_\\allowbreak{}do\\_\\allowbreak{}traco\\_\\allowbreak{}da\\_\\allowbreak{}formula}, '
325042          '\\texttt{a\\_\\allowbreak{}entrada\\_\\allowbreak{}da\\_\\allowbreak{}formula\\_\\allowbreak{}separa}) [REAL]. O traço é soma sobre todas as '
325043          'leituras; produzi-lo em tempo polinomial a partir só da fórmula segue [OPEN].',
325044          '\\item \\textbf{A torre, o absoluto e o foco} (módulos \\texttt{Omega418.Tower}, \\texttt{Omega418.Absolute}, \\texttt{Omega418.Focus}, '
325045          '\\texttt{Omega418.OmegaBridge}): na torre balanceada, a leitura do custo é a soma do peso vezes o custo (\\texttt{read\\_\\allowbreak{}sum}), e ela é '
325046          'a leitura de $\\Omega$ se e somente se o total é 2\\textsuperscript{m+1} (\\texttt{same\\_\\allowbreak{}reading}); a média igual a 1 em todo perfil '
325047          'separa os sítios (\\texttt{separate}, \\texttt{all\\_\\allowbreak{}profiles}), e a leitura absoluta coincide com $\\Omega$ em todo perfil se e '
325048          'somente se todo sítio vale 1 (\\texttt{absolute\\_\\allowbreak{}reading}); há Nome se e somente se algum perfil lê o custo abaixo de $\\Omega$ '
325049          '(\\texttt{name\\_\\allowbreak{}iff\\_\\allowbreak{}below}) [REAL]. O defeito é a curvatura: é zero se e somente se o operador da instância é a '
325050          'identidade (\\texttt{defect\\_\\allowbreak{}zero}), o gradiente é $\\Omega$ (\\texttt{gradient\\_\\allowbreak{}is\\_\\allowbreak{}omega}), e com '
325051          'gradiente 1 todo perfil lê $\\Omega$ se e somente se não há Nome (\\texttt{absolute\\_\\allowbreak{}at\\_\\allowbreak{}one}), com uma testemunha de '
325052          'curvatura (\\texttt{curvature\\_\\allowbreak{}witness}) [REAL; os dois últimos sob gradiente 1]. As somas são sobre 2\\textsuperscript{n} palavras; '
325053          'nenhum módulo da torre dá custo de tempo [OPEN].',
325054          '\\end{itemize}',
325055          '\\subsection*{5. A morte da letra, a sombra e a máquina das mortes}',
325056          'A morte de uma letra é a projeção existencial que a apaga e guarda o Nome. Os itens abaixo dizem o que a sequência das mortes decide, o que ela custa '
325057          'medido pela sombra e pela largura, e a máquina de fita que a executa.',
325058          '\\begin{itemize}',
325059          '\\item \\textbf{A morte no poço como sinal} (módulo \\texttt{AMorteNoPocoComoSinal}): a morte guarda o Nome '
325060          '(\\texttt{a\\_\\allowbreak{}morte\\_\\allowbreak{}guarda\\_\\allowbreak{}o\\_\\allowbreak{}nome}), e a letra morta se reergue '
325061          '(\\texttt{a\\_\\allowbreak{}letra\\_\\allowbreak{}morta\\_\\allowbreak{}se\\_\\allowbreak{}reergue}); a morte é fiel, e as mortes são fiéis '
325062          '(\\texttt{a\\_\\allowbreak{}morte\\_\\allowbreak{}e\\_\\allowbreak{}fiel}, '
325063          '\\texttt{as\\_\\allowbreak{}mortes\\_\\allowbreak{}sao\\_\\allowbreak{}fieis}); depois de todas as mortes não resta letra '
325064          '(\\texttt{depois\\_\\allowbreak{}de\\_\\allowbreak{}todas\\_\\allowbreak{}as\\_\\allowbreak{}mortes\\_\\allowbreak{}nao\\_\\allowbreak{}resta\\_\\allowbreak{}letra}), '
325065          'e o veredito é o da última morte (\\texttt{o\\_\\allowbreak{}veredito\\_\\allowbreak{}da\\_\\allowbreak{}ultima\\_\\allowbreak{}morte}); a morte '
325066          'realiza o bit, é a projeção, e o custo morto zera exatamente onde zera o mínimo do custo nas duas faces da letra '
325067          '(\\texttt{a\\_\\allowbreak{}morte\\_\\allowbreak{}realiza\\_\\allowbreak{}o\\_\\allowbreak{}bit}, '
325068          '\\texttt{a\\_\\allowbreak{}morte\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}projecao}, '
325069          '\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}morto\\_\\allowbreak{}zera\\_\\allowbreak{}onde\\_\\allowbreak{}zera\\_\\allowbreak{}o\\_\\allowbreak{}minimo}) '
325070          '[REAL]. Onde custa: o número de cláusulas depois de uma morte é o das que não têm a letra mais o produto das que só a afirmam pelas que só a negam '
325071          '(\\texttt{o\\_\\allowbreak{}tamanho\\_\\allowbreak{}da\\_\\allowbreak{}morte}), e há fórmula com Nome, de 12 letras, em que a morte \\texttt{morre} '
325072          'de cada letra, nas fórmulas como listas de pares, sobe o peso (\\texttt{sem\\_\\allowbreak{}descida\\_\\allowbreak{}tem\\_\\allowbreak{}nome}, '
325073          '\\texttt{em\\_\\allowbreak{}sem\\_\\allowbreak{}descida\\_\\allowbreak{}toda\\_\\allowbreak{}morte\\_\\allowbreak{}sobe\\_\\allowbreak{}o\\_\\allowbreak{}peso}, '
325074          '\\texttt{toda\\_\\allowbreak{}morte\\_\\allowbreak{}pode\\_\\allowbreak{}subir\\_\\allowbreak{}o\\_\\allowbreak{}peso}) [REAL]. Uma cota polinomial '
325075          'do tamanho ao longo das n mortes não está demonstrada; na casa dos pombos de Haken, sem a diagonal (n + 1 pombos em n buracos), ela é falsa: o '
325076          'tamanho é exponencial no número de buracos (Haken 1985) [KNOWN]; ligar a morte ao conjugado de Legendre–Fenchel além da identidade em zero (item da '
325077          'primitiva na fita) é leitura [ONTO].',
325078          '\\item \\textbf{O tempo e a irreversibilidade} (módulo \\texttt{OTempoEAIrreversibilidade}): a morte não distingue as duas faces da letra '
325079          '(\\texttt{a\\_\\allowbreak{}morte\\_\\allowbreak{}nao\\_\\allowbreak{}distingue}) e é irreversível '
325080          '(\\texttt{a\\_\\allowbreak{}morte\\_\\allowbreak{}e\\_\\allowbreak{}irreversivel}); depois das n mortes o custo é constante '
325081          '(\\texttt{o\\_\\allowbreak{}custo\\_\\allowbreak{}depois\\_\\allowbreak{}das\\_\\allowbreak{}n\\_\\allowbreak{}mortes\\_\\allowbreak{}e\\_\\allowbreak{}constante}); '
325082          'o logaritmo do número de palavras é n ln 2 (\\texttt{a\\_\\allowbreak{}irreversibilidade\\_\\allowbreak{}medida}), e lê-lo como o que as n mortes '
325083          'apagam é leitura [ONTO]; o relógio do ponto de contradição é esse logaritmo mais a margem ln(2/$\\beta$), sobre a taxa '
325084          '(\\texttt{o\\_\\allowbreak{}relogio\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}irreversibilidade\\_\\allowbreak{}medida}); cada passo apaga, '
325085          'por unidade de custo, ao menos $\\beta$, porque $\\beta$ $\\leq$ $-$ln(1 $-$ $\\beta$) '
325086          '(\\texttt{cada\\_\\allowbreak{}passo\\_\\allowbreak{}apaga\\_\\allowbreak{}ao\\_\\allowbreak{}menos\\_\\allowbreak{}beta}), e os passos do relógio, '
325087          'somados, apagam, por unidade de custo, ao menos n ln 2 + ln(2/$\\beta$): o relógio vezes $-$ln(1 $-$ $\\beta$) é ao menos isso '
325088          '(\\texttt{no\\_\\allowbreak{}relogio\\_\\allowbreak{}a\\_\\allowbreak{}irreversibilidade\\_\\allowbreak{}e\\_\\allowbreak{}paga}) [REAL]. Que o tempo '
325089          'seja a irreversibilidade medida é leitura [INPUT/ONTO] (seção 14); o relógio, o teto de (n ln 2 + ln(2/$\\beta$))/$\\beta$, cresce linearmente em n. '
325090          'Parede: a medida é a mesma para toda fórmula com as mesmas letras, e o leque de 2k cláusulas numa letra tem morte com k$\\cdot$k cláusulas '
325091          '(\\texttt{o\\_\\allowbreak{}tamanho\\_\\allowbreak{}do\\_\\allowbreak{}leque}, '
325092          '\\texttt{a\\_\\allowbreak{}morte\\_\\allowbreak{}do\\_\\allowbreak{}leque}); a irreversibilidade dá o relógio das mortes, não o tamanho do que cada '
325093          'morte herda (\\texttt{a\\_\\allowbreak{}irreversibilidade\\_\\allowbreak{}nao\\_\\allowbreak{}mede\\_\\allowbreak{}o\\_\\allowbreak{}tamanho}) '
325094          '[REAL].',
325095          '\\item \\textbf{O limite como sombra} (módulo \\texttt{OLimiteComoSombra}): a sombra decide '
325096          '(\\texttt{a\\_\\allowbreak{}sombra\\_\\allowbreak{}decide}); mesma sombra, mesmo Nome '
325097          '(\\texttt{mesma\\_\\allowbreak{}sombra\\_\\allowbreak{}mesmo\\_\\allowbreak{}nome}); a sombra tem no máximo 2\\textsuperscript{2n} cláusulas '
325098          '(\\texttt{o\\_\\allowbreak{}limite\\_\\allowbreak{}da\\_\\allowbreak{}sombra}), também ao longo das mortes '
325099          '(\\texttt{o\\_\\allowbreak{}limite\\_\\allowbreak{}ao\\_\\allowbreak{}longo\\_\\allowbreak{}das\\_\\allowbreak{}mortes}); no fim a sombra é um ponto '
325100          '(\\texttt{no\\_\\allowbreak{}fim\\_\\allowbreak{}a\\_\\allowbreak{}sombra\\_\\allowbreak{}e\\_\\allowbreak{}um\\_\\allowbreak{}ponto}), e o veredito '
325101          'é lido pela sombra (\\texttt{o\\_\\allowbreak{}veredito\\_\\allowbreak{}pela\\_\\allowbreak{}sombra}); o leque tem a sua sombra '
325102          '(\\texttt{a\\_\\allowbreak{}sombra\\_\\allowbreak{}do\\_\\allowbreak{}leque}) [REAL]. Parede: o tamanho e a sombra se separam '
325103          '(\\texttt{o\\_\\allowbreak{}tamanho\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}sombra\\_\\allowbreak{}se\\_\\allowbreak{}separam}) [REAL].',
325104          '\\item \\textbf{A fronteira como cláusula vazia} (módulo \\texttt{AFronteiraComoClausulaVazia}): a fronteira é a distinção entre a cláusula vazia e '
325105          'uma nominada (\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}clausula\\_\\allowbreak{}vazia}); as duas '
325106          'sombras e o seletor que as distingue (\\texttt{as\\_\\allowbreak{}duas\\_\\allowbreak{}sombras}, '
325107          '\\texttt{o\\_\\allowbreak{}seletor\\_\\allowbreak{}distingue}); o sentido de duas partes juntas é a concordância das leituras no separador '
325108          '(\\texttt{o\\_\\allowbreak{}separador\\_\\allowbreak{}reparte\\_\\allowbreak{}o\\_\\allowbreak{}sentido}), e com k letras no separador as '
325109          'concordâncias são 2\\textsuperscript{k} (\\texttt{as\\_\\allowbreak{}concordancias\\_\\allowbreak{}do\\_\\allowbreak{}separador}); o tempo conta as '
325110          'mortes (\\texttt{o\\_\\allowbreak{}tempo\\_\\allowbreak{}conta\\_\\allowbreak{}as\\_\\allowbreak{}mortes}) e tem limite n + '
325111          'n$\\cdot$4\\textsuperscript{n} (\\texttt{o\\_\\allowbreak{}tempo\\_\\allowbreak{}tem\\_\\allowbreak{}limite}) [REAL]. Parede: o seletor na fita, com '
325112          'relógio polinomial, é a fronteira '
325113          '(\\texttt{o\\_\\allowbreak{}seletor\\_\\allowbreak{}na\\_\\allowbreak{}fita\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}fronteira}) [REAL].',
325114          '\\item \\textbf{A primitiva na fita} (módulo \\texttt{APrimitivaNaFita}): a troca das faces é involução sem ponto fixo '
325115          '(\\texttt{a\\_\\allowbreak{}troca\\_\\allowbreak{}e\\_\\allowbreak{}involucao}, '
325116          '\\texttt{a\\_\\allowbreak{}troca\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}ponto\\_\\allowbreak{}fixo}); o par é invariante '
325117          '(\\texttt{o\\_\\allowbreak{}par\\_\\allowbreak{}e\\_\\allowbreak{}invariante}), e a troca de uma face troca o valor '
325118          '(\\texttt{a\\_\\allowbreak{}troca\\_\\allowbreak{}de\\_\\allowbreak{}uma\\_\\allowbreak{}face\\_\\allowbreak{}troca\\_\\allowbreak{}o\\_\\allowbreak{}valor}); '
325119          'a morte de uma letra zera o custo exatamente onde zera o mínimo do custo nas duas faces da letra, e exatamente onde se anula, em inclinação zero, o '
325120          'conjugado de Legendre–Fenchel do custo da letra nas duas faces, \\texttt{legendreDaLetra} '
325121          '(\\texttt{a\\_\\allowbreak{}morte\\_\\allowbreak{}zera\\_\\allowbreak{}onde\\_\\allowbreak{}zera\\_\\allowbreak{}o\\_\\allowbreak{}legendre\\_\\allowbreak{}em\\_\\allowbreak{}zero}); '
325122          'o mínimo é menos esse conjugado em zero '
325123          '(\\texttt{o\\_\\allowbreak{}minimo\\_\\allowbreak{}e\\_\\allowbreak{}menos\\_\\allowbreak{}o\\_\\allowbreak{}legendre\\_\\allowbreak{}em\\_\\allowbreak{}zero}); '
325124          'ler a morte como a transformada de Legendre da letra, além dessa identidade, é leitura [ONTO]; cada morte custa no máximo o quadrado do tamanho '
325125          '(\\texttt{cada\\_\\allowbreak{}morte\\_\\allowbreak{}custa\\_\\allowbreak{}no\\_\\allowbreak{}maximo\\_\\allowbreak{}o\\_\\allowbreak{}quadrado}), e '
325126          'k mortes custam no máximo o tamanho elevado a 2\\textsuperscript{k} '
325127          '(\\texttt{as\\_\\allowbreak{}mortes\\_\\allowbreak{}custam\\_\\allowbreak{}no\\_\\allowbreak{}maximo}, '
325128          '\\texttt{as\\_\\allowbreak{}n\\_\\allowbreak{}mortes\\_\\allowbreak{}custam\\_\\allowbreak{}no\\_\\allowbreak{}maximo}) [REAL]. Paredes: a morte do '
325129          'leque de 2k cláusulas, de uma só letra, tem k$\\cdot$k cláusulas (\\texttt{o\\_\\allowbreak{}quadrado\\_\\allowbreak{}e\\_\\allowbreak{}atingido}): '
325130          'uma morte pode crescer como o quadrado, a menos do fator 4; a cota composta de n mortes, o tamanho elevado a 2\\textsuperscript{n}, não é polinomial, '
325131          'e não está demonstrado que as mortes a atinjam; decidir na fita, com relógio polinomial, se há Nome é a fronteira '
````
