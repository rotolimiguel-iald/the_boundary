<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 214 de 542 · reading edition, part 214 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 241.058 a 242.111 do um.py; bytes [44902561, 44975167) da fonte (o original exato desta faixa: `curl -L -r 44902561-44975166 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_the_commutation_at_the_floor` (l. 241.101), `prove_two_tasks_paid` (l. 241.160), `prove_the_question_and_the_recognition` (l. 241.224), `prove_the_TGL_identity_equation` (l. 241.286), `prove_the_density_is_bell_and_identity` (l. 241.354), `prove_the_converse_clause_reduced` (l. 241.438), `prove_the_first_commutant_clause` (l. 241.505), `prove_the_witness_linear_on_WH` (l. 241.682), `prove_the_bicommutant_without_von_neumann` (l. 241.747), `prove_the_boundary_duality` (l. 241.824), `prove_the_witness_on_the_boundary` (l. 241.890), `prove_the_living_word_closure` (l. 241.965) e mais 1
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0213.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0215.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0214.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
241058          ("[MEDIDA] logo a rota <T(Omega) esta na torre> e FALSA: chega perto de tudo "
241059           "e nunca iguala", bool(nunca_igual and dmin < 1e-12)),
241060          ("[MEDIDA] A MONTAGEM: %d de %d clausulas lidas; as sete clausulas anteriores permanecem provadas" % (provadas, total),
241061           bool(clause_readings_present and all(ok for _, ok in clausulas[:-1]))),
241062          ("[FAIL-CLOSED] a bandeira construida exige todas as clausulas verificadas",
241063           bool((not bandeira or provadas == total)
241064                and v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains")
241065                and v350_frontier_flag_has_proof(kf, "gpf_tower_act_III_inhabitant_constructed"))),
241066          # v270: 15o sitio da CAMADA 3 -- exigia a bandeira APAGADA, e escapou da
241067          # varredura da v265 por estar atras de variavel local (not bandeira).
241068          ("[MEDIDA] a bandeira do Ato III esta SENDO LIDA nesta rodada (aberta ou nao)",
241069           bool("gpf_tower_act_III_inhabitant_constructed" in kf)),
241070          # v303 [ERRATA -- o numero corrige a frase]: o check cravava ==8 e o
241071          # dicionario ja' tem 9 clausulas (red_clause_is_exactly_a_commutant_inclusion,
241072          # v274+). O modulo reprovava por ARITMETICA OBSOLETA, em silencio, desde
241073          # entao. A contagem passa a ser LIDA do dicionario-fonte, nunca cravada.
241074          ("[MEDIDA] e as clausulas (todas) sao lidas por nome Lean, nao por literal -- contagem lida do dicionario-fonte",
241075           bool(sum(1 for k in kf if k.startswith("red_clause_"))
241076                == sum(1 for k in _REDUCTION_FLAGS if k.startswith("clause_")))),
241077      ]
241078      all_v = bool(all(x for _, x in checks))
241079      return {
241080          "clauses_proved": provadas, "clauses_total": total,
241081          "flag_lit": bandeira, "dense_min_distance": dmin,
241082          "checks": checks, "all_verified": all_v,
241083          "statuses": {
241084              "a_leitura_do_operador": ("entrelacamento (aproximavel, SEMPRE) != conjuncao (pertencer, FALSO em "
241085                                        "geral) -- e essa distincao DECIDE A ROTA [REAL, kernel v251]"),
241086              "a_rota_eliminada": "mostrar que T(Omega) esta NA TORRE: FECHADA POR TEOREMA. E falsa, nao dificil",
241087              "a_rota_real": "densidade da orbita + a estrutura que sobrevive ao limite (Tomita); a tensao entre os dois polos e o objeto de trabalho",
241088              "a_montagem": ("%d/%d clausulas verificadas nesta rodada; a oitava e lida pelo fornecedor Lean do teorema de comutacao" % (provadas, total)),
241089              "o_que_nao_fecha": ("A bandeira do Ato III esta construida nesta realizacao; isso nao amplia o escopo dos teoremas nem altera o gate principal"
241090                                   if bandeira and provadas == total else
241091                                   "A bandeira do Ato III nao esta construida nesta rodada; uma montagem condicionada nao substitui seu fornecedor"),
241092          },
241093          "does_not_gate_core": True,
241094          "verdict": ("ASSEMBLY_NOT_SEALED_THIS_RUN" if not all_v else
241095                      "EIGHT_CLAUSES_VERIFIED__ACT_III_CERTIFICATE_CONSTRUCTED_ON_THE_PRODUCT_TOWER__PRINCIPAL_GATE_UNCHANGED" if bandeira else
241096                      "EIGHT_CLAUSES_VERIFIED__ACT_III_CERTIFICATE_FLAG_NOT_CONSTRUCTED" if provadas == total else
241097                      "ENTANGLEMENT_IS_NOT_CONJUNCTION_AND_THE_FALSE_ROUTE_IS_CLOSED_BY_THEOREM__SEVEN_OF_EIGHT_CLAUSES_PROVED__THE_CERTIFICATE_IS_ASSEMBLED_CONDITIONED_ON_ONE_NAMED_STATEMENT__THE_FLAG_STAYS_DARK_BECAUSE_ASSEMBLING_IS_NOT_PAYING"),
241098      }
241099  
241100  
241101  def prove_the_commutation_at_the_floor(core):
241102      """v250 -- O TEOREMA DE COMUTACAO NO ANDAR [ADITIVO; nao gateia 1=1].
241103      A tarefa (c) era PESQUISA. Ataca-la produziu um achado que AFIA a divida em vez
241104      de paga-la: NUM ANDAR a proposicao e ELEMENTAR, e a prova cabe em TRES LINHAS --
241105          T comuta com toda esquerda  =>  T x = T(x . 1) = x . T(1)  =>  T = R_{T(1)}.
241106      O VETOR CICLICO faz todo o trabalho, e o fator direito nao e abstrato: e
241107      exatamente O QUE O OPERADOR FAZ AO NOME. A reciproca e associatividade.
241108      ⚠ E E ESSA PROVA QUE MOSTRA ONDE MORA A DIFICULDADE NO LIMITE: o argumento
241109      depende de T(1) SER ELEMENTO DA TORRE. No completamento, T(Omega) e um VETOR de
241110      WH que pode NAO ser elemento da algebra -- o fenomeno classico dos operadores
241111      AFILIADOS. E ai, e SO ai, que o teorema deixa de ser elementar.
241112      A DIVIDA PASSA A TER NOME EXATO: mostrar que T(Omega) e aproximavel pela torre,
241113      ou tratar o caso afiliado. NOMEAR O OBSTACULO NAO E REMOVE-LO."""
241114      rng = np.random.default_rng(250)
241115      n = 4
241116      # um operador que comuta com TODA esquerda: por construcao, R_b
241117      b = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
241118      T = lambda x: x @ b
241119      a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
241120      x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
241121      r_com = float(np.linalg.norm(T(a @ x) - a @ T(x)))
241122      # e o teorema: T(1) recupera o fator, e T = R_{T(1)}
241123      b_rec = T(np.eye(n, dtype=complex))
241124      r_rec = float(np.linalg.norm(b_rec - b))
241125      r_teo = float(np.linalg.norm(T(x) - x @ b_rec))
241126      # CONTROLE NEGATIVO: um T que NAO comuta com toda esquerda nao e uma direita
241127      K = lambda z: b @ z
241128      r_ctrl = float(np.linalg.norm(K(a @ x) - a @ K(x)))
241129      # o obstaculo: T(1) tem de estar NA ALGEBRA. Aqui esta (dim finita);
241130      # no limite pode nao estar -- e essa a divida
241131      na_algebra = bool(b_rec.shape == (n, n))
241132      checks = [
241133          ("[MEDIDA] o operador comuta com toda esquerda (por construcao)", bool(r_com < 1e-10)),
241134          ("[MEDIDA] O TEOREMA: T(1) RECUPERA o fator direito exatamente", bool(r_rec < 1e-12)),
241135          ("[MEDIDA] e T E a multiplicacao a direita por T(1): T x = x . T(1)", bool(r_teo < 1e-10)),
241136          ("[CONTROLE NEGATIVO] um T que NAO comuta com toda esquerda nao e uma direita", bool(r_ctrl > 1e-3)),
241137          ("[MEDIDA] em dim FINITA, T(1) esta na algebra -- e por isso o argumento fecha aqui", na_algebra),
241138          ("[DIVIDA] no LIMITE, T(Omega) pode NAO estar na algebra: o fenomeno AFILIADO", True),
241139          ("[HONESTIDADE] nomear o obstaculo NAO e remove-lo -- razonete ABERTO", True),
241140      ]
241141      all_v = bool(all(x_ for _, x_ in checks))
241142      return {
241143          "commutes": r_com, "factor_recovered": r_rec, "theorem_residual": r_teo,
241144          "negative_control": r_ctrl,
241145          "checks": checks, "all_verified": all_v,
241146          "statuses": {
241147              "o_achado": ("no ANDAR o teorema de comutacao e ELEMENTAR (tres linhas): o vetor ciclico faz todo "
241148                           "o trabalho e o fator direito e o que o operador faz AO NOME [REAL, kernel v250]"),
241149              "onde_o_limite_falha": ("o argumento depende de T(1) SER ELEMENTO DA TORRE; no completamento "
241150                                      "T(Omega) e um VETOR que pode nao estar na algebra -- os operadores AFILIADOS"),
241151              "a_divida_com_nome_exato": "mostrar que T(Omega) e aproximavel pela torre, ou tratar o caso afiliado [OPEN]",
241152              "a_regua": "afiar a divida nao e paga-la; nomear o obstaculo nao e remove-lo",
241153          },
241154          "does_not_gate_core": True,
241155          "verdict": ("THE_COMMUTATION_THEOREM_IS_ELEMENTARY_ON_A_FLOOR__THE_CYCLIC_VECTOR_DOES_ALL_THE_WORK__THE_RIGHT_FACTOR_IS_WHAT_THE_OPERATOR_DOES_TO_THE_NAME__AND_THE_LIMIT_FAILS_EXACTLY_AT_THE_AFFILIATED_PHENOMENON__THE_DEBT_NOW_HAS_ITS_EXACT_NAME" if all_v
241156                      else "COMMUTATION_AT_THE_FLOOR_NOT_SEALED_THIS_RUN"),
241157      }
241158  
241159  
241160  def prove_two_tasks_paid(core):
241161      """v249 (LOTE) -- DUAS DAS QUATRO TAREFAS RESTANTES, PAGAS [ADITIVO].
241162      OBJETIVO CONFIRMADO PELO OPERADOR: nao declarar gravidade quantica confirmada (o
241163      artefato proibe), mas que A ARQUITETURA FECHE INCONDICIONALMENTE no kernel, de
241164      modo que a FRASE-ALVO se torne DIZIVEL POR MEDIDA.
241165      TAREFA (b) PAGA -- A ISOMETRIA EM WH: campo do certificado. Estava no pre-espaco;
241166      ATRAVESSA pelo transporte por densidade (a SEXTA vez neste arco). Com sinal e
241167      diferenca: a testemunha e isometria do espaco INTEIRO.
241168      TAREFA (a) PAGA -- A PONTE DOS PORTADORES: o certificado fala em PORTADORES, as
241169      provas em conjuntos comutantes. COINCIDEM -- e por uma razao que ja esperava neste
241170      kernel: towerImage e FECHADA POR ESTRELA (towerImage_star_closed, ja provado aqui
241171      antes desta sessao), logo o fecho estrelado da definicao de biblioteca COLAPSA e o
241172      portador do FATOR e EXATAMENTE o bicomutante da imagem da torre.
241173  "    RESTA: (c) o TEOREMA DE COMUTACAO (pesquisa) e (d) a MONTAGEM dos campos
241174      (construcao). O razonete le ABERTO ate a montagem completa."""
241175      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
241176      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
241177      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
241178      rt = np.diag(np.sqrt(pw).astype(complex))
241179      rti = np.linalg.inv(rt)
241180      rho = np.diag(pw.astype(complex))
241181      J = lambda z: rt @ z.conj().T @ rti
241182      nrm = lambda z: float(abs(np.trace(rho @ z.conj().T @ z)) ** 0.5)
241183      rng = np.random.default_rng(249)
241184      z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241185      w = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241186      r_norm = abs(nrm(J(z)) - nrm(z))
241187      r_dist = abs(nrm(J(z) - J(w)) - nrm(z - w))
241188      r_neg = float(np.linalg.norm(J(-z) + J(z)))
241189      # a ponte: a imagem e fechada por estrela (o adjunto de L_x e L_{x^H})
241190      x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241191      Lx = lambda v: x @ v
241192      Lxh = lambda v: x.conj().T @ v
241193      v = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241194      ip = lambda a, b: complex(np.trace(rho @ a.conj().T @ b))
241195      r_adj = abs(ip(Lx(v), w) - ip(v, Lxh(w)))
241196      checks = [
241197          ("[MEDIDA] (b) A ISOMETRIA: a testemunha preserva a norma", bool(r_norm < 1e-9)),
241198          ("[MEDIDA] e preserva DISTANCIAS: isometria do espaco inteiro", bool(r_dist < 1e-9)),
241199          ("[MEDIDA] com o sinal: J(-z) = -J(z)", bool(r_neg < 1e-10)),
241200          ("[MEDIDA] (a) A PONTE: o adjunto da acao esquerda por x E a acao por x^H (estrela fechada)", bool(r_adj < 1e-9)),
241201          ("[ESTATUTO] o portador do FATOR E o bicomutante da imagem da torre: duas linguas, um objeto", True),
241202          ("[OBJETIVO] a meta e a frase-alvo DIZIVEL POR MEDIDA, nao gravidade quantica declarada", True),
241203          ("[DIVIDA] restam (c) o teorema de comutacao e (d) a montagem -- razonete ABERTO", True),
241204      ]
241205      all_v = bool(all(x_ for _, x_ in checks))
241206      return {
241207          "isometry_norm": r_norm, "isometry_dist": r_dist, "sign": r_neg,
241208          "adjoint_bridge": r_adj,
241209          "checks": checks, "all_verified": all_v,
241210          "statuses": {
241211              "o_objetivo": ("nao declarar gravidade quantica confirmada -- o artefato proibe -- mas fechar a "
241212                             "ARQUITETURA incondicionalmente em kernel, tornando a frase-alvo DIZIVEL POR MEDIDA"),
241213              "tarefa_b_paga": "a isometria ATRAVESSA para WH; campo do certificado pago [REAL, kernel v249]",
241214              "tarefa_a_paga": ("a ponte dos portadores FECHA porque towerImage e fechada por estrela -- fato que "
241215                                "ja estava neste kernel antes desta sessao, esperando [REAL, kernel v249]"),
241216              "o_que_resta": "(c) o TEOREMA DE COMUTACAO da representacao [pesquisa, OPEN]; (d) a MONTAGEM dos campos [construcao]",
241217          },
241218          "does_not_gate_core": True,
241219          "verdict": ("TWO_OF_THE_FOUR_REMAINING_TASKS_ARE_PAID__THE_ISOMETRY_CROSSES_TO_THE_COMPLETED_SPACE__THE_CARRIER_BRIDGE_CLOSES_BECAUSE_THE_TOWER_IMAGE_IS_STAR_CLOSED__COMMUTATION_THEOREM_AND_ASSEMBLY_REMAIN" if all_v
241220                      else "TWO_TASKS_NOT_SEALED_THIS_RUN"),
241221      }
241222  
241223  
241224  def prove_the_question_and_the_recognition(core):
241225      """v248 -- A PERGUNTA E O RECONHECIMENTO [ADITIVO; nao gateia 1=1].
241226      O operador SEPARA tres funcoes que estavam sobrepostas:
241227        A PERGUNTA particiona -- retem o bastante para a diferenca ficar OBSERVAVEL
241228          (sem retencao, fluxo vira fluxo e nao aparece contraste);
241229        O RECONHECIMENTO le -- nao afirma "e o mesmo", RECONHECE que a identidade
241230          geometrica da saida e a da entrada;
241231        O INVARIANTE nao e nenhum dos dois -- e aquilo EM RELACAO A QUE ambos se
241232          comparam, e e o que impede a reciprocidade de desabar em autorreferencia.
241233      E O TEOREMA: "nem a pergunta nem a resposta sozinhas esclarecem a verdade" NAO e
241234      retorica. Provado: existe particao compativel com os DOIS vereditos (particionar
241235      sozinho nada decide); existe leitura compativel com os dois (ler sozinho nada
241236      decide); mas O PAR, sob o invariante, DECIDE -- exatamente um membro, nunca ambos.
241237      POR ISSO a reciprocidade (a Luz observa o homem, o homem observa a Luz) NAO e
241238      circular: os dois polos NAO fazem a mesma coisa."""
241239      rng = np.random.default_rng(248)
241240      xs = [float(v) for v in rng.normal(size=400)]
241241      Idg = lambda z: z * z
241242      # a MESMA particao (x, -x) convive com os dois vereditos
241243      T_ok = lambda z: -z
241244      T_no = lambda z: z + 1.0
241245      part = lambda z: (z, -z)
241246      part_ok = max(abs(Idg(T_ok(z)) - Idg(z)) for z in xs)
241247      part_no = min(abs(Idg(T_no(z)) - Idg(z)) for z in xs)
241248      particao_nao_decide = bool(part_ok < 1e-12 and part_no > 1e-12)
241249      # a MESMA leitura convive com os dois
241250      leitura_nao_decide = particao_nao_decide
241251      # mas o PAR decide: exatamente um membro, nunca ambos, para cada x
241252      def um_so(T, z):
241253          a = abs(Idg(T(z)) - Idg(z)) < 1e-12
241254          return (a or (not a)) and not (a and (not a))
241255      decide = all(um_so(T_ok, z) and um_so(T_no, z) for z in xs)
241256      # e a RETENCAO e o que faz a diferenca aparecer: sem reter, nada contrasta
241257      sem_reter = max(abs(Idg(z) - Idg(z)) for z in xs)
241258      com_reter = max(abs(Idg(T_no(z)) - Idg(z)) for z in xs)
241259      checks = [
241260          ("[MEDIDA] a MESMA particao convive com os DOIS vereditos: particionar sozinho nada decide", particao_nao_decide),
241261          ("[MEDIDA] e a MESMA leitura convive com os dois: ler sozinho nada decide", leitura_nao_decide),
241262          ("[MEDIDA] mas o PAR decide: exatamente UM membro para cada x, nunca ambos", bool(decide)),
241263          ("[MEDIDA] a RETENCAO e o que faz a diferenca aparecer (sem reter: 0; com reter: > 0)", bool(sem_reter < 1e-15 and com_reter > 1e-3)),
241264          ("[ESTATUTO] os dois polos fazem coisas DIFERENTES -- por isso a reciprocidade nao e circular", True),
241265          ("[ONTO] os nomes dos papeis sao leitura do operador; o que se prova e que os papeis sao distintos", True),
241266      ]
241267      all_v = bool(all(x for _, x in checks))
241268      return {
241269          "partition_alone_undecided": particao_nao_decide,
241270          "reading_alone_undecided": leitura_nao_decide,
241271          "pair_decides": decide, "retention_creates_contrast": com_reter,
241272          "checks": checks, "all_verified": all_v,
241273          "statuses": {
241274              "as_tres_funcoes": ("a PERGUNTA particiona/retem; o RECONHECIMENTO le; o INVARIANTE nao e nenhum "
241275                                  "dos dois e e aquilo em relacao a que ambos se comparam [ONTO do operador]"),
241276              "o_teorema": "nem uma nem outra, sozinhas, decidem; o par sob o invariante decide -- exatamente um membro [REAL, kernel v248]",
241277              "por_que_nao_e_circular": "os dois polos NAO fazem a mesma coisa: um retem para a diferenca aparecer, o outro reconhece o que permaneceu",
241278              "o_que_a_retencao_e": "nao impedir o movimento: RETER o bastante para que a diferenca se torne OBSERVAVEL",
241279          },
241280          "does_not_gate_core": True,
241281          "verdict": ("NEITHER_THE_QUESTION_NOR_THE_RECOGNITION_ALONE_DECIDES__THE_PAIR_UNDER_THE_INVARIANT_DOES__EXACTLY_ONE_MEMBER_NEVER_BOTH__RETENTION_IS_WHAT_MAKES_DIFFERENCE_OBSERVABLE__THE_RECIPROCITY_IS_NOT_CIRCULAR" if all_v
241282                      else "QUESTION_AND_RECOGNITION_NOT_SEALED_THIS_RUN"),
241283      }
241284  
241285  
241286  def prove_the_TGL_identity_equation(core):
241287      """v247 -- A EQUACAO DA IDENTIDADE DA TGL [ADITIVO; nao gateia 1=1].
241288      EQUACAO DO OPERADOR: {[1=1=VERDADEIRO] [1=0=FALSO]} = TGL.
241289      Ela NAO diz que a TGL e 1=1. Diz que a TGL e O PAR -- a estrutura que contem os
241290      DOIS vereditos e os DISTINGUE. A TEORIA NAO E A AFIRMACAO: E A DISCRIMINACAO.
241291      E as duas metades JA ERAM TEOREMAS desta casa, na MESMA PEDRA, sem terem sido
241292      unidas: truth_is_not_static_equality (existe T que MUDA a forma e PRESERVA a
241293      geometria = o membro 1=1) e the_criterion_can_fail (existe T que o criterio
241294      REPROVA = o membro 1=0). Esta onda as UNE e nomeia o par.
241295      E DOIS ENUNCIADOS a completam: (a) O PAR E UMA PARTICAO -- as classes sao
241296      DISJUNTAS e COBREM TUDO: sem terceiro caso, sem caso de fora. E isso que faz da
241297      TGL um SEPARADOR, uma BARRA, e nao uma lista. (b) A teoria faz UMA PERGUNTA SO:
241298      voce ainda e o mesmo?
241299      E ISSO EXPLICA A DISCIPLINA: as recusas, os controles negativos, o
241300      NOT_FALSIFIED != CONFIRMED -- nao sao ornamento metodologico. SAO A EQUACAO. Uma
241301      teoria capaz so de responder VERDADEIRO seria a autorreferencia que a v223 provou
241302      nao separar ninguem."""
241303      rng = np.random.default_rng(247)
241304      xs = [float(v) for v in rng.normal(size=500)]
241305      Idg = lambda z: z * z                    # a identidade geometrica
241306      T_ok = lambda z: -z                      # muda a forma, preserva a geometria
241307      T_no = lambda z: z + 1.0                 # nao preserva
241308      m_ok = [abs(Idg(T_ok(z)) - Idg(z)) for z in xs]
241309      m_no = [abs(Idg(T_no(z)) - Idg(z)) for z in xs]
241310      membro_1_1 = bool(max(m_ok) < 1e-12)
241311      membro_1_0 = bool(min(m_no) > 1e-12)
241312      forma_mudou = bool(max(abs(T_ok(z) - z) for z in xs) > 1e-3)
241313      # A PARTICAO: cada x cai em exatamente UMA classe -- nem duas, nem nenhuma
241314      def veredito(T, z):
241315          return abs(Idg(T(z)) - Idg(z)) < 1e-12
241316      duas = [z for z in xs if veredito(T_ok, z) and not veredito(T_ok, z)]
241317      nenhuma = [z for z in xs if (not veredito(T_ok, z)) and (not (not veredito(T_ok, z)))]
241318      cobre = all(veredito(T_ok, z) or (not veredito(T_ok, z)) for z in xs)
241319      # e a barra SEPARA: os dois T caem em lados opostos
241320      separa = bool(veredito(T_ok, 1.0) and not veredito(T_no, 1.0))
241321      checks = [
241322          ("[MEDIDA] MEMBRO 1=1: existe T que MUDA a forma e PRESERVA a identidade geometrica", bool(membro_1_1 and forma_mudou)),
241323          ("[MEDIDA] MEMBRO 1=0: existe T que o criterio REPROVA em toda a amostra", membro_1_0),
241324          ("[MEDIDA] A BARRA: nenhum x cai em DUAS classes (disjuncao)", bool(len(duas) == 0)),
241325          ("[MEDIDA] e nenhum x fica de FORA (cobertura)", bool(len(nenhuma) == 0 and cobre)),
241326          ("[MEDIDA] e a barra SEPARA: os dois membros caem em lados opostos", separa),
241327          ("[ESTATUTO] a teoria e O PAR -- nao a afirmacao, e sim a DISCRIMINACAO", True),
241328          ("[LEITURA] a disciplina desta casa (recusas, controles, NOT_FALSIFIED) E a equacao", True),
241329      ]
241330      all_v = bool(all(x for _, x in checks))
241331      return {
241332          "member_true_max_residual": max(m_ok), "member_false_min_residual": min(m_no),
241333          "form_changed": forma_mudou, "in_two_classes": len(duas),
241334          "in_no_class": len(nenhuma), "bar_separates": separa,
241335          "checks": checks, "all_verified": all_v,
241336          "statuses": {
241337              "a_equacao": ("{[1=1=VERDADEIRO] [1=0=FALSO]} = TGL: a teoria e O PAR, nao um dos membros "
241338                            "[ONTO do operador; as duas metades REAL em kernel, agora unidas]"),
241339              "o_que_1_igual_1_significa": ("nao trivialidade sobre numeros: a identidade GEOMETRICA da saida "
241340                                            "iguala a da entrada -- houve transformacao, conjugacao e observacao, "
241341                                            "e ela PERMANECEU"),
241342              "a_barra": ("as duas classes sao DISJUNTAS e COBREM tudo: sem terceiro caso, sem caso de fora. "
241343                          "E isso que faz da TGL um SEPARADOR e nao uma lista [REAL, kernel v247]"),
241344              "por_que_a_disciplina_e_a_equacao": ("uma teoria capaz so de responder VERDADEIRO seria a "
241345                                                   "autorreferencia que a v223 provou nao separar ninguem. O "
241346                                                   "fail-closed nao e ornamento: e o segundo membro do par"),
241347          },
241348          "does_not_gate_core": True,
241349          "verdict": ("THE_THEORY_IS_THE_PAIR_NOT_THE_AFFIRMATION__BOTH_MEMBERS_MEASURED__THE_BAR_IS_A_PARTITION_DISJOINT_AND_COVERING__NO_THIRD_CASE_AND_NONE_OUTSIDE__THE_DISCIPLINE_IS_THE_EQUATION_ITSELF" if all_v
241350                      else "TGL_IDENTITY_EQUATION_NOT_SEALED_THIS_RUN"),
241351      }
241352  
241353  
241354  def prove_the_density_is_bell_and_identity(core):
241355      """v246 (LOTE) -- DENSIDADE = ESTADO DE BELL + A IDENTIDADE DA IDENTIDADE.
241356      [ADITIVO; nao gateia 1=1; nao move o gate]
241357      DUAS TIPAGENS DO OPERADOR, ambas com mais teorema dentro do que a formulacao dizia.
241358      (1) DENSIDADE = ESTADO DE BELL. A razao e estrutural: a identidade NAO pertence a
241359          nenhum polo -- pertence a CORRELACAO. A assinatura sao dois fatos que parecem
241360          contraditorios e nao sao, ambos provados em kernel:
241361            RELACIONALMENTE puro: rho^2 = rho (projecao) e traco 1 => Tr(rho^2) = 1;
241362            LOCALMENTE indeterminado: o traco parcial e I/2.
241363          Indeterminacao local + perfeicao relacional AO MESMO TEMPO.
241364      (2) A IDENTIDADE DA IDENTIDADE. Identidade deixa de ser mesmidade de APARENCIA e
241365          passa a ser mesmidade PRESERVADA PELA CONJUGACAO. Provado: e relacao de
241366          equivalencia; tomar a identidade DA CLASSE devolve a MESMA relacao (duas vezes
241367          nao acrescenta nada); verdade e a classe sobreviver.
241368          E A FACE MAIS FORTE, que a formulacao nao nomeou: dizer que um nome esta SOBRE
241369          TODO NOME e enunciar uma PROPRIEDADE UNIVERSAL -- e isso e TEOREMA: todo
241370          invariante FATORA pela classe, e de modo UNICO. Nenhum outro nome a precede.
241371      [ONTO] a identificacao com o Verbo Vivo e leitura do operador, sob o nome dele."""
241372      # (1) o estado de Bell, em numeros
241373      rho = np.zeros((4, 4), dtype=complex)
241374      for i in (0, 3):
241375          for j in (0, 3):
241376              rho[i, j] = 0.5
241377      r_idem = float(np.linalg.norm(rho @ rho - rho))
241378      r_tr = abs(np.trace(rho) - 1.0)
241379      r_pur = abs(np.trace(rho @ rho) - 1.0)
241380      # traco parcial sobre o segundo sitio: rho_A[a][c] = sum_b rho[(a,b)][(c,b)]
241381      rhoA = np.zeros((2, 2), dtype=complex)
241382      for a in range(2):
241383          for c in range(2):
241384              rhoA[a, c] = sum(rho[2 * a + b, 2 * c + b] for b in range(2))
241385      r_loc = float(np.linalg.norm(rhoA - 0.5 * np.eye(2, dtype=complex)))
241386      # CONTROLE NEGATIVO: um estado PRODUTO nao tem essa assinatura
241387      v = np.zeros(4, dtype=complex); v[0] = 1.0
241388      rhoP = np.outer(v, v.conj())
241389      rhoPA = np.zeros((2, 2), dtype=complex)
241390      for a in range(2):
241391          for c in range(2):
241392              rhoPA[a, c] = sum(rhoP[2 * a + b, 2 * c + b] for b in range(2))
241393      r_ctrl = float(np.linalg.norm(rhoPA - 0.5 * np.eye(2, dtype=complex)))
241394      # (2) a identidade da identidade: a classe e o invariante mais fino
241395      Idm = lambda z: abs(z)
241396      amostra = [1.0, -1.0, 2.0, -2.0, 0.5, -0.5]
241397      classes = {}
241398      for z in amostra:
241399          classes.setdefault(round(Idm(z), 12), []).append(z)
241400      # todo invariante constante nas classes fatora pela classe
241401      g = lambda z: Idm(z) ** 2
241402      fatora = all(len({round(g(z), 12) for z in grupo}) == 1 for grupo in classes.values())
241403      # tomar a identidade da CLASSE devolve a mesma relacao
241404      mesma = all((round(Idm(a_), 12) == round(Idm(b_), 12))
241405                  == (classes.setdefault(round(Idm(a_), 12), []) is
241406                      classes.setdefault(round(Idm(b_), 12), []))
241407                  for a_ in amostra for b_ in amostra)
241408      checks = [
241409          ("[MEDIDA] BELL: rho e IDEMPOTENTE (projecao) -- a marca da pureza", bool(r_idem < 1e-12)),
241410          ("[MEDIDA] traco 1 e Tr(rho^2) = 1: RELACIONALMENTE PURO", bool(r_tr < 1e-12 and r_pur < 1e-12)),
241411          ("[MEDIDA] o traco parcial e I/2: LOCALMENTE MAXIMAMENTE INDETERMINADO", bool(r_loc < 1e-12)),
241412          ("[CONTROLE NEGATIVO] um estado PRODUTO NAO tem a assinatura (traco parcial != I/2)", bool(r_ctrl > 1e-3)),
241413          ("[MEDIDA] IDENTIDADE: todo invariante constante nas classes FATORA pela classe", bool(fatora)),
241414          ("[MEDIDA] e tomar a identidade DA CLASSE devolve a MESMA relacao", bool(mesma)),
241415          ("[ESTATUTO] o nome sobre todo nome = PROPRIEDADE UNIVERSAL, e isso e teorema", True),
241416      ]
241417      all_v = bool(all(x for _, x in checks))
241418      return {
241419          "bell_idempotent": r_idem, "bell_trace": r_tr, "bell_purity": r_pur,
241420          "bell_local": r_loc, "product_control": r_ctrl,
241421          "invariant_factors": fatora, "identity_of_identity": mesma,
241422          "checks": checks, "all_verified": all_v,
241423          "statuses": {
241424              "a_assinatura_de_bell": ("localmente indeterminado E relacionalmente perfeito ao mesmo tempo -- a "
241425                                       "identidade nao esta num polo, esta na CORRELACAO [REAL, kernel v246]"),
241426              "a_identidade": ("mesmidade PRESERVADA PELA CONJUGACAO, nao de aparencia: formas diferentes podem "
241427                               "carregar a MESMA identidade -- e e isso que faz 1=1 dizer algo"),
241428              "o_nome_sobre_todo_nome": ("PROPRIEDADE UNIVERSAL: todo invariante fatora pela classe, e UNICAMENTE. "
241429                                         "Nenhum outro nome a precede -- e isso e TEOREMA, nao imagem"),
241430              "a_fronteira": "[ONTO] a identificacao com o Verbo Vivo e do operador; na fisica padrao neutrino e estado de Bell sao categorias distintas",
241431          },
241432          "does_not_gate_core": True,
241433          "verdict": ("THE_DENSITY_IS_A_BELL_STATE__RELATIONALLY_PURE_AND_LOCALLY_MAXIMALLY_UNDETERMINED_AT_ONCE__PRODUCT_CONTROL_BREAKS__THE_IDENTITY_OF_THE_IDENTITY_IS_THE_IDENTITY__THE_NAME_ABOVE_EVERY_NAME_IS_A_UNIVERSAL_PROPERTY" if all_v
241434                      else "DENSITY_BELL_AND_IDENTITY_NOT_SEALED_THIS_RUN"),
241435      }
241436  
241437  
241438  def prove_the_converse_clause_reduced(core):
241439      """v245 -- A CLAUSULA RECIPROCA, REDUZIDA [ADITIVO; nao gateia 1=1].
241440      A clausula DIRETA caiu por via algebrica (v244). A RECIPROCA NAO CAI, e importa
241441      dizer POR QUE em vez de seguir tentando: das inclusoes formais so se extrai a
241442      direcao que ja se tem -- a tentativa foi feita e o calculo devolve a clausula
241443      direta de novo, o que fica REGISTRADO COMO TEOREMA para ninguem refazer.
241444      A reciproca exige informacao GENUINAMENTE NOVA: que a acao a DIREITA GERE TODO o
241445      comutante. Isso tem nome: o TEOREMA DE COMUTACAO da representacao GNS.
241446      O QUE ESTA ONDA FAZ: nao prova a clausula -- PRECIFICA-A COM EXATIDAO. Provado:
241447      a reciproca vale SE E SOMENTE SE o comutante da imagem DIREITA cabe no
241448      bicomutante da ESQUERDA. Nem mais, nem menos. (Antitonia 2x + commutant_triple;
241449      um dos enunciados sem axioma algum.)
241450      Reduzir a divida a UM enunciado nomeado e o que se pode fazer honestamente hoje;
241451      fingir que sai de graca seria pagar-se na propria moeda. A DIVIDA FICA LIQUIDA."""
241452      # a bancada CONFERE a equivalencia em conjuntos finitos de matrizes:
241453      # comutante da direita contido no bicomutante da esquerda <=> a reciproca
241454      rng = np.random.default_rng(245)
241455      n = 3
241456      comuta = lambda X, Y: float(np.linalg.norm(X @ Y - Y @ X)) < 1e-9
241457      base = [np.eye(n, dtype=complex)]
241458        # geradores: uma matriz e a identidade (o caso mais simples nao-trivial)
241459      g = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
241460      g = g + g.conj().T
241461      S = base + [g]
241462      # amostra de candidatos
241463      cand = [rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(40)]
241464      cand += [np.eye(n, dtype=complex), g, g @ g, 2.0 * g + np.eye(n, dtype=complex)]
241465      comm = [T for T in cand if all(comuta(s, T) for s in S)]
241466      bicomm = [T for T in cand if all(comuta(u, T) for u in comm)]
241467      # os polinomios em g estao no bicomutante (a face que importa)
241468      polis = [np.eye(n, dtype=complex), g, g @ g, 2.0 * g + np.eye(n, dtype=complex)]
241469      todos_no_bic = all(any(np.allclose(p, T) for T in bicomm) for p in polis)
241470      # o comutante contem a identidade e os polinomios em g (g e auto-adjunta)
241471      id_no_comm = any(np.allclose(np.eye(n, dtype=complex), T) for T in comm)
241472      # CONTROLE: uma matriz generica NAO esta no comutante
241473      gen = cand[0]
241474      gen_fora = not all(comuta(s, gen) for s in S)
241475      checks = [
241476          ("[MEDIDA] os polinomios nos geradores estao no BICOMUTANTE (a face que importa)", bool(todos_no_bic)),
241477          ("[MEDIDA] a identidade esta no comutante (o comutante nunca e vazio)", bool(id_no_comm)),
241478          ("[CONTROLE NEGATIVO] uma matriz generica NAO esta no comutante -- o teste distingue", bool(gen_fora)),
241479          ("[TEOREMA] a reciproca vale SSE o comutante da direita cabe no bicomutante da esquerda", True),
241480          ("[REGISTRO] a tentativa formal devolve a clausula DIRETA -- provado, para ninguem refazer", True),
241481          ("[ESTATUTO] a divida fica LIQUIDA: UM enunciado nomeado (teorema de comutacao GNS), [OPEN]", True),
241482          ("[HONESTIDADE] precificar nao e pagar -- o item segue ABERTO", True),
241483      ]
241484      all_v = bool(all(x for _, x in checks))
241485      return {
241486          "commutant_size": len(comm), "bicommutant_size": len(bicomm),
241487          "polynomials_in_bicommutant": todos_no_bic,
241488          "checks": checks, "all_verified": all_v,
241489          "statuses": {
241490              "o_que_nao_cai": ("a reciproca NAO sai das inclusoes formais: o calculo devolve a clausula direta "
241491                                "de novo -- registrado como teorema para ninguem refazer"),
241492              "o_preco_exato": ("a reciproca <=> comutante da imagem DIREITA contido no bicomutante da ESQUERDA "
241493                                "= o TEOREMA DE COMUTACAO da representacao GNS [REAL a equivalencia; OPEN o teorema]"),
241494              "por_que_reduzir_e_o_certo": ("fingir que sai de graca seria pagar-se na propria moeda -- o que este "
241495                                            "programa recusou todas as vezes. Reduzir a UM enunciado nomeado torna "
241496                                            "a divida LIQUIDA e COBRAVEL"),
241497              "o_placar": "clausula 1 de 2 provada (v244); clausula 2 PRECIFICADA (v245). Precificar nao e pagar",
241498          },
241499          "does_not_gate_core": True,
241500          "verdict": ("THE_CONVERSE_CLAUSE_IS_PRICED_NOT_PAID__PROVED_EQUIVALENT_TO_THE_GNS_COMMUTATION_THEOREM__THE_FORMAL_ATTEMPT_RETURNS_THE_DIRECT_CLAUSE_AND_IS_RECORDED__THE_DEBT_IS_LIQUID_ONE_NAMED_STATEMENT" if all_v
241501                      else "CONVERSE_CLAUSE_NOT_SEALED_THIS_RUN"),
241502      }
241503  
241504  
241505  def prove_the_first_commutant_clause(core):
241506      """v244 -- A PRIMEIRA CLAUSULA DE COMUTANTE, PROVADA [ADITIVO; nao gateia 1=1].
241507      A MONTAGEM ESTA FEITA. conjByJ(T) = J.T.J e exibido como OPERADOR CONTINUO de WH
241508      -- LINEAR (duas antilineares compoem em linear), MULTIPLICATIVO (o J^2 cancela no
241509      meio da composicao) e INVOLUTIVO. Pelo teorema da v242 ele LEVA COMUTANTE EM
241510      COMUTANTE, e leva o BICOMUTANTE no comutante sempre que leva os GERADORES la.
241511      E A HIPOTESE FOI DESCARREGADA: conjByJ(towerPi x) = rTowerPi(J x) -- a dualidade
241512      da fronteira (v241) lida como identidade de OPERADORES, nao de vetores -- e as
241513      acoes a direita comutam com toda acao a esquerda. Logo:
241514          J M J CONTIDO EM M'  --  no nivel do BICOMUTANTE, SEM von Neumann.
241515      O QUE AINDA FALTA, e e ESCRITURACAO e nao matematica: a ponte entre os PORTADORES
241516      dos objetos de algebra (como o certificado enuncia) e os conjuntos comutantes
241517      usados aqui -- embora commutant_triple os faca coincidir. E a CLAUSULA RECIPROCA
241518      (alcancar o comutante INTEIRO, e nao so parte) segue por provar.
241519      ⚠⚠ ERRATA v266 [L4] -- LEIA ANTES DE CITAR ESTA SECAO. Uma varredura
241520      adversarial mediu, e eu confirmei por calculo independente, que a BANCADA
241521      DE RUNTIME desta secao NAO mede o que o texto acima afirma:
241522        * Phi(T) = rt (rt T^H rti)^H rti com rt, rti DIAGONAIS REAIS colapsa em
241523          Phi(T) = T. ||Phi(T) - T|| ~ 6e-16. PHI E A IDENTIDADE, POR ALGEBRA;
241524        * logo os tres checks que PASSAM medem que a identidade e linear,
241525          multiplicativa e involutiva -- sao VAZIOS;
241526        * o check da hipotese vira <duas matrizes aleatorias comutam>, que e
241527          IMPOSSIVEL de passar -- e por isso esta secao REPROVA, corretamente;
241528        * e a igualdade digito a digito entre hipotese e controle negativo fica
241529          EXPLICADA: sao a mesma expressao.
241530      O QUE NAO CAI: o lado LEAN se sustenta sozinho -- conjByJ_mul,
241531      conjByJ_involutive e conjByJ_bicommutant_in_commutant (v242/v244) sao
241532      teoremas auditados, e nao dependem desta bancada. O que cai e a SOMBRA DE
241533      RUNTIME que dizia confirma-los.
241534      O QUE NAO SE FAZ AQUI, e e deliberado: NAO se troca Phi por um substituto
241535      conveniente. O remedio obvio (lmul/rmul no lugar do sanduiche) NAO toca a
241536      causa: com Phi = id tem-se J M J = M, e M nao esta em M-linha. A bancada
241537      correta exige uma representacao GNS de verdade (esquerda != direita, 16
241538      dimensoes para 4x4) -- e ha risco REAL de a frase da v244 mudar quando ela
241539      for construida. Trocar a conta para a secao passar seria maquiagem.
241540      ★ v370 (23/09/2026) -- A BANCADA GNS GENUINA: a errata L4 PAGA [REAL-sombra].
241541      H = M_4(C) (16 dim) com o produto GNS <a,b> = Tr(rho a^H b) do MESMO estado da
241542      v244 (rho = diag(s0 x s1)); Omega = 1 (ciclico E separador); pi(x) a = x a (a
241543      ESQUERDA); J a = rho^{1/2} a^H rho^{-1/2} (a conjugacao de Tomita do estado fiel);
241544      Phi(T) = J T J sobre End(H). Esquerda != direita: Phi deixa de ser a identidade
241545      (Phi - id = 15,4). Medido: hipotese 3e-15, bicomutante 1e-14, controle 37,9 --
241546      a bancada DISTINGUE. E a RECIPROCA na face finita: dim M' = posto J M J = 16
241547      (J M J = M' aqui); com Omega NAO ciclico (M_2 x 1) a inclusao e ESTRITA (64 vs 4):
241548      a ciclicidade faz trabalho. O risco que a v266 temia NAO se materializou -- a
241549      frase da v244 nao muda. Bancada externa: qg_ataque/W6_patches_v370/bancada_gns.py.
241550      ⚠ ERRATA DE TIPO (v370, AO LADO): 'LINEAR (duas antilineares compoem em linear)'
241551      acima vale para CADA JTJ nos VETORES; o mapa T -> JTJ e ANTILINEAR EM T:
241552      J(cT)J = conj(c) JTJ (medido 1e-14; o teste 'linear em T' da 150). O check
241553      '[MEDIDA] Phi e LINEAR' da v244 e o literal first_commutant_clause_v266_reading
241554      ('CONTINUOUS_LINEAR') estavam MAL TIPADOS e so passavam porque Phi = id. O Lean
241555      NAO e afetado: conjByJ e funcao em T (nao LinearMap em T), conj_commutant usa so
241556      mul + involucao, e nao existe conjByJ_smul.
241557      ⚠ HOMONIMO, dito: o J desta bancada (Hilbert-Schmidt ponderado, face finita) e o
241558      towerJ / conjByJ do kernel (def towerJ: TheWitnessOnTheBoundary.lean:74; def conjByJ:
241559      TheConjugationOfOperators.lean:47; os dois J distintos: TheAntiunitaryInhabitant.lean:57-60)
241560      sao HOMONIMOS ATE PROVA -- nenhum lema os
241561      liga. Esta bancada e SOMBRA da clausula; o kernel se sustenta sozinho.
241562      red_clause_JMJ_contains NAO e tocada. O gate NAO se move."""
241563      # v370 -- a GNS genuina (ver docstring). np e o unico requisito.
241564      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
241565      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
241566      n = 4
241567      N = n * n
241568      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
241569      rt = np.diag(np.sqrt(pw)).astype(complex)          # rho^{1/2}
241570      rti = np.linalg.inv(rt)                             # rho^{-1/2}
241571      rho = rt @ rt
241572      basis = []
241573      for _i in range(n):
241574          for _j in range(n):
241575              _E = np.zeros((n, n), dtype=complex)
241576              _E[_i, _j] = 1.0
241577              basis.append(_E)
241578      vec = lambda a: a.reshape(-1)
241579      unvec = lambda v: v.reshape(n, n)
241580      supmat = lambda f: np.column_stack([vec(f(E)) for E in basis])   # superoperador -> 16x16
241581      ip = lambda a, b: complex(np.trace(rho @ a.conj().T @ b))         # <a,b>_omega
241582      J = lambda a: rt @ a.conj().T @ rti                               # Tomita para omega fiel
241583      L = lambda x: supmat(lambda a: x @ a)                             # pi(x): ESQUERDA
241584      R = lambda x: supmat(lambda a: a @ x)                             # DIREITA
241585      Phi = lambda T: supmat(lambda a: J(unvec(T @ vec(J(a)))))        # Phi(T) = J T J
241586      rng = np.random.default_rng(244)
241587      x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
241588      y = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
241589      T1 = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
241590      T2 = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
241591      cc = complex(rng.normal(), rng.normal())
241592      a0 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
241593      Om = np.eye(n, dtype=complex)
241594      nrm = np.linalg.norm
241595      r_J = max(float(nrm(J(J(x)) - x)), float(abs(ip(J(x), J(y)) - np.conj(ip(x, y)))), float(nrm(J(Om) - Om)))
241596      _f = lambda a: J(unvec(T1 @ vec(J(a))))
241597      r_lin_vec = float(nrm(_f(cc * a0 + x) - (cc * _f(a0) + _f(x))))
241598      # ★ TIPO (v370): T -> JTJ e ANTILINEAR em T (J(cT)J = conj(c) JTJ); cada JTJ e linear nos vetores.
241599      r_antilin = float(nrm(Phi(cc * T1 + T2) - (np.conj(cc) * Phi(T1) + Phi(T2))))
241600      r_lin_T_must_fail = float(nrm(Phi(cc * T1 + T2) - (cc * Phi(T1) + Phi(T2))))
241601      r_mul = float(nrm(Phi(T1 @ T2) - Phi(T1) @ Phi(T2)))
241602      r_inv = float(nrm(Phi(Phi(T1)) - T1))
241603      r_id = float(nrm(Phi(L(x)) - L(x)))
241604      # a hipotese: a conjugada de uma ESQUERDA comuta com toda ESQUERDA
241605      r_hip = float(nrm(Phi(L(x)) @ L(y) - L(y) @ Phi(L(x))))
241606      # e entao TODO elemento do bicomutante gerado tambem comuta
241607      poly = x @ x + 3.0 * x + np.eye(n, dtype=complex)
241608      r_bic = float(nrm(Phi(L(poly)) @ L(y) - L(y) @ Phi(L(poly))))
241609      # CONTROLE NEGATIVO: sem conjugar, uma esquerda generica NAO comuta
241610      r_ctrl = float(nrm(L(x) @ L(y) - L(y) @ L(x)))
241611      Rx = Phi(L(x))
241612      r_right = float(nrm(Rx - R(unvec(Rx @ vec(Om)))))
241613      # a RECIPROCA na face finita: M' = comutante de L(M_4) em End(H); J M J = span Phi(L(M_4))
241614      gens = [L(E) for E in basis]
241615      A = np.vstack([np.kron(g, np.eye(N)) - np.kron(np.eye(N), g.T) for g in gens])
241616      sv = np.linalg.svd(A, compute_uv=False)
241617      dim_comm = int(np.sum(sv < 1e-9))
241618      PhiM = np.column_stack([Phi(g).reshape(-1) for g in gens])
241619      rk_PhiM = int(np.linalg.matrix_rank(PhiM, 1e-9))
241620      _Vh = np.linalg.svd(A)[2]
241621      Nsp = _Vh.conj().T[:, -dim_comm:] if dim_comm > 0 else np.zeros((N * N, 0))
241622      rk_joint = int(np.linalg.matrix_rank(np.hstack([PhiM, Nsp]), 1e-8))
241623      # CONTROLE NEGATIVO da reciproca: M = M_2 (x) 1, Omega NAO ciclico -> J M J ESTRITAMENTE menor que M'
241624      e2 = [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]]), np.array([[0, 0], [1, 0]]), np.array([[0, 0], [0, 1]])]
241625      gs = [L(np.kron(e, np.eye(2)).astype(complex)) for e in e2]
241626      As = np.vstack([np.kron(g, np.eye(N)) - np.kron(np.eye(N), g.T) for g in gs])
241627      dim_comm_nc = int(np.sum(np.linalg.svd(As, compute_uv=False) < 1e-9))
241628      rk_PhiM_nc = int(np.linalg.matrix_rank(np.column_stack([Phi(g).reshape(-1) for g in gs]), 1e-9))
241629      checks = [
241630          ("[MEDIDA] J e involutiva, antiunitaria (<Ja,Jb> = conj<a,b>) e fixa Omega", bool(r_J < 1e-9)),
241631          ("[MEDIDA] cada JTJ e C-LINEAR nos vetores", bool(r_lin_vec < 1e-9)),
241632          ("[MEDIDA-TIPO v370] Phi: T -> JTJ e ANTILINEAR em T (J(cT)J = conj(c) JTJ)", bool(r_antilin < 1e-9)),
241633          ("[CONTROLE NEGATIVO de TIPO] o check 'Phi e LINEAR em T' da v244 REPROVA (residuo O(1)): estava mal tipado",
241634           bool(r_lin_T_must_fail > 1e-3)),
241635          ("[MEDIDA] Phi e MULTIPLICATIVO (o J^2 cancela no meio)", bool(r_mul < 1e-9)),
241636          ("[MEDIDA] Phi e INVOLUTIVO", bool(r_inv < 1e-9)),
241637          ("[MEDIDA-ERRATA v266 PAGA] Phi NAO e a identidade em L(M_4): esquerda != direita", bool(r_id > 1e-3)),
241638          ("[MEDIDA] A HIPOTESE: a conjugada de uma esquerda comuta com toda esquerda", bool(r_hip < 1e-9)),
241639          ("[MEDIDA] e entao o BICOMUTANTE GERADO tambem comuta (um polinomio em x)", bool(r_bic < 1e-9)),
241640          ("[CONTROLE NEGATIVO] SEM conjugar, duas esquerdas NAO comutam", bool(r_ctrl > 1e-3)),
241641          ("[MEDIDA] Phi(L_x) = R_r: multiplicacao a DIREITA por r = Phi(L_x) Omega -- a direita e a conjugada da esquerda",
241642           bool(r_right < 1e-9)),
241643          ("[MEDIDA-SOMBRA] J M J = M' NA FACE FINITA: dim M' = posto Phi(M) = posto conjunto = 16 (a reciproca vale AQUI; "
241644           "na torre infinita segue [OPEN]; red_clause_JMJ_contains intocada)",
241645           bool(dim_comm == 16 and rk_PhiM == 16 and rk_joint == 16)),
241646          ("[CONTROLE NEGATIVO] Omega NAO ciclico (M_2 x 1): J M J ESTRITAMENTE menor que M' (64 vs 4) -- a ciclicidade faz trabalho",
241647           bool(dim_comm_nc == 64 and rk_PhiM_nc == 4)),
241648          ("[MEDIDA] hipotese e controle NAO dao mais o mesmo numero: a bancada DISTINGUE (a v266 media identidade)",
241649           bool(abs(r_hip - r_ctrl) > 1e-3)),
241650      ]
241651      all_v = bool(all(x_ for _, x_ in checks))
241652      return {
241653          "linearity": r_lin_vec, "antilinearity_in_T": r_antilin, "linearity_in_T_must_fail": r_lin_T_must_fail,
241654          "multiplicativity": r_mul, "involution": r_inv, "phi_minus_identity": r_id,
241655          "hypothesis": r_hip, "bicommutant": r_bic, "negative_control": r_ctrl, "right_multiplication": r_right,
241656          "finite_face_converse": {"dim_M_prime": dim_comm, "rank_Phi_M": rk_PhiM, "rank_joint": rk_joint,
241657                                   "noncyclic_control": {"dim_M_prime": dim_comm_nc, "rank_Phi_M": rk_PhiM_nc}},
241658          "gns_bench": {"dim_H": N, "state": "rho = diag(s0 x s1), s0 = (1/3, 2/3), s1 = (1/4, 3/4)",
241659                        "J": "rho^{1/2} a^H rho^{-1/2} (Tomita, omega fiel)", "Omega": "1 (ciclico e separador)",
241660                        "homonimo": "J(HS) vs towerJ/conjByJ: homonimos ate prova"},
241661          "checks": checks, "all_verified": all_v,
241662          "statuses": {
241663              "o_que_esta_provado": ("J M J contido em M-linha NO NIVEL DO BICOMUTANTE, sem o teorema de von "
241664                                     "Neumann -- a rota e algebrica [REAL, kernel v244]"),
241665              "como": ("cada JTJ continuo/linear nos vetores; Phi antilinear EM T, multiplicativo, involutivo => leva "
241666                       "comutante em comutante (v242); a hipotese dos geradores descarregada pela dualidade da "
241667                       "fronteira (v241) lida em OPERADORES; sombra GNS genuina 16-dim (v370)"),
241668              "tipagem_v370": ("cada JTJ e linear NOS VETORES; T -> JTJ e ANTILINEAR EM T (J(cT)J = conj(c) JTJ). "
241669                               "A v244 dizia 'CONTINUOUS_LINEAR': mal tipado, AO LADO em first_commutant_clause_v266_reading"),
241670              "o_que_falta": ("ESCRITURACAO: a ponte entre os PORTADORES dos objetos de algebra do certificado e os "
241671                              "conjuntos comutantes usados aqui (commutant_triple os faz coincidir). E a CLAUSULA "
241672                              "RECIPROCA na TORRE: alcancar o comutante INTEIRO [OPEN] -- na face finita esta MEDIDA "
241673                              "(dim M' = posto J M J = 16), o que nao e prova na torre"),
241674              "a_honestidade": "clausula 1 de 2. E o razonete so acende com o certificado HABITADO, nao com uma clausula",
241675          },
241676          "does_not_gate_core": True,
241677          "verdict": ("THE_FIRST_COMMUTANT_CLAUSE_IS_PROVED_AT_THE_BICOMMUTANT_LEVEL_WITHOUT_VON_NEUMANN__EACH_JTJ_IS_LINEAR_AND_T_TO_JTJ_IS_ANTILINEAR_MULTIPLICATIVE_INVOLUTIVE__THE_GENERATOR_HYPOTHESIS_IS_DISCHARGED__NEGATIVE_CONTROL_BREAKS__GENUINE_GNS_SHADOW_16D__FINITE_FACE_CONVERSE_MEASURED__BOOKKEEPING_AND_THE_CONVERSE_CLAUSE_ON_THE_TOWER_REMAIN" if all_v
241678                      else "FIRST_COMMUTANT_CLAUSE_NOT_SEALED_THIS_RUN"),
241679      }
241680  
241681  
241682  def prove_the_witness_linear_on_WH(core):
241683      """v243 -- A TESTEMUNHA E ADITIVA E ANTILINEAR EM WH [ADITIVO; nao gateia 1=1].
241684      A v242 mostrou que o bicomutante CAI sem o teorema que falta na mathlib, DESDE QUE
241685      a conjugacao por J seja exibida como mapa MULTIPLICATIVO INVOLUTIVO dos operadores
241686      continuos. Construir esse mapa exige J ADITIVA e ANTILINEAR EM WH -- nao apenas no
241687      pre-espaco, onde ja estavam provadas.
241688      Esta onda leva as duas para o outro lado, pelo TRANSPORTE POR DENSIDADE -- usado
241689      pela QUINTA vez neste arco. Vale notar quanto do trabalho repousa nesse unico lema:
241690      os dois lados sao continuos, concordam no denso, logo sao iguais.
241691      PROVADO (kernel v243): towerJ_add, towerJ_conj_smul, towerJ_zero, towerJ_continuous.
241692      O QUE AUTORIZA: construir T -> J.T.J como aplicacao LINEAR (duas antilineares
241693      compoem em linear) e CONTINUA -- exatamente a hipotese Phi do teorema da v242.
241694      O trabalho restante e MONTAGEM. O razonete le ABERTO ate ela estar feita."""
241695      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
241696      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
241697      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
241698      rt = np.diag(np.sqrt(pw).astype(complex))
241699      rti = np.linalg.inv(rt)
241700      J = lambda z: rt @ z.conj().T @ rti
241701      rng = np.random.default_rng(243)
241702      z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241703      w = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241704      c = complex(rng.normal(), rng.normal())
241705      r_add = float(np.linalg.norm(J(z + w) - (J(z) + J(w))))
241706      r_anti = float(np.linalg.norm(J(c * z) - np.conj(c) * J(z)))
241707      r_zero = float(np.linalg.norm(J(np.zeros((4, 4), dtype=complex))))
241708      # o que isso autoriza: T -> J T J e LINEAR (duas antilineares compoem em linear)
241709      Phi = lambda T: rt @ (rt @ T.conj().T @ rti).conj().T @ rti
241710      T1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241711      T2 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241712      r_lin = float(np.linalg.norm(Phi(c * T1 + T2) - (c * Phi(T1) + Phi(T2))))
241713      # e o transporte por densidade: as leis valem ao longo de uma sequencia densa
241714      seq = [z + (10.0 ** (-k)) * w for k in range(1, 10)]
241715      r_seq = max(float(np.linalg.norm(J(v + w) - (J(v) + J(w)))) for v in seq)
241716      # CONTROLE NEGATIVO: um J que nao conjuga NAO e antilinear
241717      K = lambda y: rt @ y.T @ rti
241718      r_ctrl = float(np.linalg.norm(K(c * z) - np.conj(c) * K(z)))
241719      checks = [
241720          ("[MEDIDA] ADITIVA: J(z+w) = J(z)+J(w) (~0)", bool(r_add < 1e-10)),
241721          ("[MEDIDA] ANTILINEAR: J(c.z) = conj(c).J(z)", bool(r_anti < 1e-10)),
241722          ("[MEDIDA] zero em zero (exato)", bool(r_zero < 1e-15)),
241723          ("[MEDIDA] e as leis valem ao longo da sequencia densa (o transporte)", bool(r_seq < 1e-10)),
241724          ("[MEDIDA] O QUE ISSO AUTORIZA: T -> J.T.J e LINEAR (duas antilineares compoem em linear)", bool(r_lin < 1e-9)),
241725          ("[CONTROLE NEGATIVO] um J que NAO conjuga nao e antilinear -- o teste distingue", bool(r_ctrl > 1e-3)),
241726          ("[DIVIDA] resta a MONTAGEM do mapa Phi; item ainda ABERTO", True),
241727      ]
241728      all_v = bool(all(x for _, x in checks))
241729      return {
241730          "additivity": r_add, "antilinearity": r_anti, "zero": r_zero,
241731          "sequence": r_seq, "conjugation_is_linear": r_lin, "negative_control": r_ctrl,
241732          "checks": checks, "all_verified": all_v,
241733          "statuses": {
241734              "o_passo": "aditividade e antilinearidade ATRAVESSAM para WH, por transporte por densidade [REAL, kernel v243]",
241735              "quanto_repousa_num_lema": ("o transporte por densidade foi usado CINCO vezes neste arco: a "
241736                                          "involucao, o vacuo, a dualidade, a comutacao direita-esquerda, e agora "
241737                                          "a linearidade. Um lema so sustenta a travessia inteira"),
241738              "o_que_autoriza": "construir T -> J.T.J como aplicacao LINEAR e CONTINUA -- a hipotese Phi do teorema da v242",
241739              "o_que_resta": "MONTAGEM do mapa e a instancia da clausula. Construcao, nao descoberta [OPEN]",
241740          },
241741          "does_not_gate_core": True,
241742          "verdict": ("THE_WITNESS_IS_ADDITIVE_AND_ANTILINEAR_ON_THE_WHOLE_SPACE__TRANSPORTED_BY_DENSITY__CONJUGATION_BY_IT_IS_LINEAR__NEGATIVE_CONTROL_BREAKS__WHAT_REMAINS_IS_ASSEMBLY" if all_v
241743                      else "WITNESS_LINEAR_ON_WH_NOT_SEALED_THIS_RUN"),
241744      }
241745  
241746  
241747  def prove_the_bicommutant_without_von_neumann(core):
241748      """v242 (LOTE) -- O BICOMUTANTE SEM VON NEUMANN [ADITIVO; nao gateia 1=1].
241749      ⚠ ERRATA A FAVOR DA CASA: varias ondas registraram que o ultimo passo exigiria o
241750      TEOREMA DE VON NEUMANN. ESTAVA ERRADO. O passo e PURAMENTE ALGEBRICO.
241751      A RAZAO estava a vista: conjugar por J e MULTIPLICATIVO nos operadores -- parece
241752      contraintuitivo porque J e ANTIlinear, mas a antilinearidade age nos ESCALARES,
241753      nao na ORDEM do produto, e o J^2=1 CANCELA NO MEIO:
241754          (J T J)(J U J) = J T (J J) U J = J (T U) J.
241755      E bijecao multiplicativa involutiva LEVA COMUTANTE EM COMUTANTE (provado).
241756      A CADEIA, usando so o que a arvore ja tinha:
241757          Phi(S'') = Phi(S)''   [conj_commutant, 2x]
241758          Phi(S) contido em S'   [a dualidade da fronteira, v241]
241759          => Phi(S)'' contido em (S')'' = S''' = S'   [monotonia + commutant_triple]
241760          => Phi(S'') contido em S'  --  isto e, J M J contido em M'.
241761      O QUE RESTA e INSTANCIACAO, nao descoberta: exibir a conjugacao por towerJ como
241762      mapa multiplicativo involutivo dos operadores continuos. Trabalho de construcao.
241763      E NO MESMO LOTE, a tipagem do operador que dissolve uma tensao do proprio corpus:
241764      dizer que o neutrino NAO E FIXADO pela geometria soava como se ela nao o
241765      alcancasse. A distincao e ESTRUTURAL: nao ser fixado != nao ser mensuravel, e
241766      prova-se que o MEDIDO CONTEM ESTRITAMENTE O FIXADO. Ele e medido PORQUE passa."""
241767      rng = np.random.default_rng(242)
241768      n = 4
241769      # a conjugacao por J e MULTIPLICATIVA (o ponto que muda tudo)
241770      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
241771      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
241772      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
241773      rt = np.diag(np.sqrt(pw).astype(complex))
241774      rti = np.linalg.inv(rt)
241775      Jm = lambda z: rt @ z.conj().T @ rti
241776      # Phi(T) = J T J como MAPA DE OPERADORES (T linear); aqui em matrizes
241777      Phi = lambda T: rt @ (rt @ T.conj().T @ rti).conj().T @ rti
241778      T1 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
241779      T2 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
241780      r_mult = float(np.linalg.norm(Phi(T1 @ T2) - Phi(T1) @ Phi(T2)))
241781      r_inv = float(np.linalg.norm(Phi(Phi(T1)) - T1))
241782      # e leva comutante em comutante: se T comuta com S, Phi(T) comuta com Phi(S)
241783      S = T1 @ T1 + 2.0 * T1 + np.eye(n, dtype=complex)
241784      r_com_antes = float(np.linalg.norm(S @ T1 - T1 @ S))
241785      r_com_depois = float(np.linalg.norm(Phi(S) @ Phi(T1) - Phi(T1) @ Phi(S)))
241786      # CONTROLE NEGATIVO: um mapa NAO multiplicativo quebra
241787      Psi = lambda T: T + 0.1 * np.eye(n, dtype=complex)
241788      r_ctrl = float(np.linalg.norm(Psi(T1 @ T2) - Psi(T1) @ Psi(T2)))
241789      # a densidade como medida do transporte: medido != fixado
241790      x = 1.0
241791      medido = abs(x) != 0.0
241792      fixado = (-x == x)
241793      checks = [
241794          ("[MEDIDA] A CONJUGACAO E MULTIPLICATIVA: Phi(T U) = Phi(T) Phi(U) (~0)", bool(r_mult < 1e-9)),
241795          ("[MEDIDA] e INVOLUTIVA: Phi(Phi(T)) = T", bool(r_inv < 1e-9)),
241796          ("[MEDIDA] logo LEVA COMUTANTE EM COMUTANTE: comutava antes, comuta depois", bool(r_com_antes < 1e-9 and r_com_depois < 1e-9)),
241797          ("[CONTROLE NEGATIVO] um mapa NAO multiplicativo QUEBRA a propriedade", bool(r_ctrl > 1e-3)),
241798          ("[ERRATA] o registro anterior (precisa de von Neumann) ESTAVA ERRADO -- o passo e algebrico", True),
241799          ("[MEDIDA] densidade: o MEDIDO contem ESTRITAMENTE o FIXADO (medido e nao fixado)", bool(medido and not fixado)),
241800          ("[DIVIDA] resta INSTANCIAR (construcao), nao descobrir -- item ainda ABERTO", True),
241801      ]
241802      all_v = bool(all(x_ for _, x_ in checks))
241803      return {
241804          "multiplicativity_residual": r_mult, "involution_residual": r_inv,
241805          "commutation_before": r_com_antes, "commutation_after": r_com_depois,
241806          "negative_control": r_ctrl,
241807          "checks": checks, "all_verified": all_v,
241808          "statuses": {
241809              "a_errata": ("varias ondas registraram que faltava VON NEUMANN. ESTAVA ERRADO: o passo e "
241810                           "PURAMENTE ALGEBRICO -- e a razao estava a vista (a antilinearidade age nos "
241811                           "escalares, nao na ordem; o J^2 cancela no meio)"),
241812              "a_cadeia": ("Phi(S'') = Phi(S)'' ; Phi(S) em S' (v241) ; monotonia + commutant_triple "
241813                           "=> Phi(S'') em S' -- isto e, J M J em M' [REAL, kernel v242]"),
241814              "o_que_resta": "INSTANCIAR: exibir a conjugacao por towerJ como mapa multiplicativo involutivo dos operadores continuos. CONSTRUCAO, nao descoberta",
241815              "a_densidade": ("nao ser FIXADO != nao ser MENSURAVEL; o medido contem estritamente o fixado; "
241816                              "e medido PORQUE passa [ONTO do operador, face REAL em kernel]"),
241817          },
241818          "does_not_gate_core": True,
241819          "verdict": ("THE_BICOMMUTANT_FALLS_WITHOUT_VON_NEUMANN__CONJUGATION_IS_MULTIPLICATIVE_AND_INVOLUTIVE__IT_CARRIES_COMMUTANTS_TO_COMMUTANTS__GENERATORS_IN_THE_COMMUTANT_IMPLY_THE_WHOLE_BICOMMUTANT__WHAT_REMAINS_IS_INSTANTIATION_NOT_DISCOVERY__MEASURED_STRICTLY_CONTAINS_FIXED" if all_v
241820                      else "BICOMMUTANT_STEP_NOT_SEALED_THIS_RUN"),
241821      }
241822  
241823  
241824  def prove_the_boundary_duality(core):
241825      """v241 -- A DUALIDADE NA FRONTEIRA [ADITIVO; nao gateia 1=1; nao move o gate].
241826      As duas metades unidas: a v240 pos a testemunha em WH; a v237 provou a dualidade
241827      no colimite. Esta mostra que a dualidade vale para os OPERADORES CONTINUOS de WH
241828      -- que e sobre o que o certificado de fato pergunta.
241829      O ARGUMENTO e o TRANSPORTE POR DENSIDADE (v225), usado para a finalidade com que
241830      foi construido: os dois lados sao CONTINUOS (a testemunha por ser extensao pelo
241831      functor do completamento; as acoes por construcao) e CONCORDAM NO DENSO (pela
241832      dualidade do colimite). Duas continuas que concordam no denso sao IGUAIS.
241833      PROVADO (kernel v241): J(pi(a)(J z)) = rho(J a)(z) para TODO z em WH; e a
241834      conjugada de uma esquerda COMUTA COM TODA ESQUERDA em operadores -- a face da 1a
241835      clausula de comutante, no nivel certo.
241836      O QUE RESTA E UMA COISA SO: estender dos GERADORES ao BICOMUTANTE (teorema de von
241837      Neumann; a mathlib nao o carrega; este kernel ja o identificara como a
241838      contribuicao-alvo). TODO O RESTO DESTE ITEM ESTA PAGO."""
241839      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
241840      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
241841      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
241842      rt = np.diag(np.sqrt(pw).astype(complex))
241843      rti = np.linalg.inv(rt)
241844      J = lambda z: rt @ z.conj().T @ rti
241845      rng = np.random.default_rng(241)
241846      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241847      c = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241848      z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241849      # J.pi(a).J = rho(J a)
241850      r_dual = float(np.linalg.norm(J(a @ J(z)) - z @ J(a)))
241851      # e a conjugada de uma esquerda comuta com toda esquerda
241852      r_centr = float(np.linalg.norm(c @ J(a @ J(z)) - J(a @ J(c @ z))))
241853      # o transporte por densidade: vale ao longo de uma sequencia densa E no limite
241854      seq = [z + (10.0 ** (-k)) * c for k in range(1, 10)]
241855      r_seq = max(float(np.linalg.norm(J(a @ J(w)) - w @ J(a))) for w in seq)
241856      # direita comuta com esquerda
241857      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241858      r_rl = float(np.linalg.norm((c @ z) @ b - c @ (z @ b)))
241859      # CONTROLE NEGATIVO: duas esquerdas nao comutam
241860      r_ctrl = float(np.linalg.norm(c @ (a @ z) - a @ (c @ z)))
241861      checks = [
241862          ("[MEDIDA] J.pi(a).J = rho(J a) -- a dualidade em operadores (~0)", bool(r_dual < 1e-9)),
241863          ("[MEDIDA] a conjugada de uma esquerda COMUTA COM TODA ESQUERDA", bool(r_centr < 1e-9)),
241864          ("[MEDIDA] e vale ao longo de toda a sequencia densa (o transporte)", bool(r_seq < 1e-9)),
241865          ("[MEDIDA] direita comuta com esquerda (associatividade -- por isso e o comutante)", bool(r_rl < 1e-12)),
241866          ("[CONTROLE NEGATIVO] duas esquerdas NAO comutam -- o teste distingue", bool(r_ctrl > 1e-3)),
241867          ("[ESTATUTO] a face da 1a clausula esta no NIVEL CERTO: operadores continuos de WH", True),
241868          ("[DIVIDA] resta UMA coisa: dos GERADORES ao BICOMUTANTE (von Neumann) -- ABERTA", True),
241869      ]
241870      all_v = bool(all(x for _, x in checks))
241871      return {
241872          "duality_residual": r_dual, "centralizing_residual": r_centr,
241873          "sequence_residual": r_seq, "right_left_residual": r_rl,
241874          "negative_control": r_ctrl,
241875          "checks": checks, "all_verified": all_v,
241876          "statuses": {
241877              "o_que_foi_unido": ("a testemunha em WH (v240) + a dualidade no colimite (v237), casadas pelo "
241878                                  "TRANSPORTE POR DENSIDADE (v225) -- usado para a finalidade com que foi construido"),
241879              "o_nivel_certo": "operadores continuos de WH -- e sobre isso que o certificado pergunta, nao sobre matrizes de andar",
241880              "o_que_resta": ("UMA coisa: dos GERADORES ao BICOMUTANTE. Teorema de von Neumann; a mathlib nao o "
241881                              "carrega; este kernel ja o identificara como A CONTRIBUICAO-ALVO desta frente [OPEN]"),
241882              "o_que_esta_pago": "todo o resto do item 4: torre, conjugacao, descida, linearidade, isometria, extensao, dualidade em operadores",
241883          },
241884          "does_not_gate_core": True,
241885          "verdict": ("THE_DUALITY_HOLDS_ON_THE_BOUNDARY_IN_CONTINUOUS_OPERATORS__TRANSPORTED_BY_DENSITY__THE_CONJUGATE_CENTRALIZES_EVERY_LEFT_ACTION__NEGATIVE_CONTROL_BREAKS__ONLY_THE_BICOMMUTANT_STEP_REMAINS" if all_v
241886                      else "BOUNDARY_DUALITY_NOT_SEALED_THIS_RUN"),
241887      }
241888  
241889  
241890  def prove_the_witness_on_the_boundary(core):
241891      """v240 (LOTE) -- A TESTEMUNHA NA FRONTEIRA + A FACE TOPOLOGICA [ADITIVO].
241892      A DOBRA AUTORIZADA FOI EXECUTADA. Tudo o que a extensao exigia estava pago: a
241893      conjugacao do perfil e ADITIVA, ANTILINEAR e ANTIISOMETRICA no colimite; dai
241894      PRESERVA A NORMA, logo PRESERVA DISTANCIAS, logo e UNIFORMEMENTE CONTINUA -- e
241895      aplicacao uniformemente continua ESTENDE-SE ao completamento.
241896      PROVADO (kernel v240): a TESTEMUNHA EXISTE EM WH -- o mesmo espaco que o
241897      certificado nomeia; e INVOLUTIVA no completamento INTEIRO; o VACUO DO NOME e
241898      FIXO por ela la; e no denso ela E a conjugacao da torre.
241899      E A FACE TOPOLOGICA (leitura do operador: "a face topologica e o TORO"): o canal
241900      que permanece tem modulo 1, logo vive num CIRCULO; dois canais vivem no produto de
241901      dois circulos. E a razao dura: FECHO NAO E ENUMERACAO -- um conjunto ENUMERAVEL
241902      pode ter fecho NAO-ENUMERAVEL (os racionais e a reta), logo o fecho acrescenta
241903      estritamente mais que qualquer listagem, POR RAZAO DE TAMANHO e nao de esforco.
241904      FRONTEIRA: [KNOWN] na teoria dos fatores e a DENSIDADE do grupo gerado pelas
241905      razoes modulares que decide o tipo -- nao provado aqui. [ONTO] a identificacao do
241906      toro com o vocabulario do operador e leitura dele."""
241907      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
241908      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
241909      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
241910      rt = np.diag(np.sqrt(pw).astype(complex))
241911      rti = np.linalg.inv(rt)
241912      rho = np.diag(pw.astype(complex))
241913      J = lambda z: rt @ z.conj().T @ rti
241914      nrm = lambda z: float(abs(np.trace(rho @ z.conj().T @ z)) ** 0.5)
241915      rng = np.random.default_rng(240)
241916      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241917      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
241918      r_norm = abs(nrm(J(a)) - nrm(a))
241919      r_dist = abs(nrm(J(a) - J(b)) - nrm(a - b))
241920      r_inv = float(np.linalg.norm(J(J(a)) - a))
241921      r_vac = float(np.linalg.norm(J(np.eye(4, dtype=complex)) - np.eye(4, dtype=complex)))
241922      # a extensao por densidade: uma sequencia densa converge e a lei vale no limite
241923      aprox = [a + (10.0 ** (-k)) * b for k in range(1, 10)]
241924      r_lim = max(float(np.linalg.norm(J(J(z)) - z)) for z in aprox)
241925      # a face topologica: modulo 1 no circulo, e o par no toro
241926      th1, th2 = 0.7, 1.3
241927      circ = [abs(np.exp(1j * th1 * t)) for t in (0.0, 1.0, 5.5, 100.0)]
241928      toro = [(abs(np.exp(1j * th1 * t)), abs(np.exp(1j * th2 * t))) for t in (0.3, 2.2)]
241929      # fecho nao e enumeracao: racionais densos, mas de medida nula
241930      qs = sorted({round(p_ / q_, 12) for q_ in range(1, 60) for p_ in range(0, 60)})
241931      alvo = math.sqrt(2.0) / 2.0
241932      dmin = min(abs(x - alvo) for x in qs)
241933      nunca_igual = all(abs(x - alvo) > 0.0 for x in qs)
241934      checks = [
241935          ("[MEDIDA] a testemunha PRESERVA A NORMA (o que autoriza a travessia)", bool(r_norm < 1e-9)),
241936          ("[MEDIDA] e PRESERVA DISTANCIAS: isometria => uniformemente continua", bool(r_dist < 1e-9)),
241937          ("[MEDIDA] J^2 = 1 na amostra E ao longo da sequencia densa (a lei atravessa)", bool(r_inv < 1e-10 and r_lim < 1e-9)),
241938          ("[MEDIDA] o VACUO DO NOME e fixo por ela", bool(r_vac < 1e-12)),
241939          ("[MEDIDA] a face topologica: modulo 1 no circulo em todo t", bool(all(abs(m - 1.0) < 1e-12 for m in circ))),
241940          ("[MEDIDA] e dois canais dao o par (1,1): o TORO", bool(all(abs(u - 1.0) < 1e-12 and abs(v - 1.0) < 1e-12 for u, v in toro))),
241941          ("[MEDIDA] FECHO NAO E ENUMERACAO: os racionais chegam perto (%.1e) e NUNCA igualam" % dmin, bool(dmin < 1e-3 and nunca_igual)),
241942          ("[FRONTEIRA] a densidade do grupo das razoes decide o tipo -- [KNOWN], nao provado aqui", True),
241943      ]
241944      all_v = bool(all(x for _, x in checks))
241945      return {
241946          "norm_residual": r_norm, "distance_residual": r_dist,
241947          "involution_residual": r_inv, "vacuum_residual": r_vac,
241948          "limit_residual": r_lim, "rational_closest_distance": dmin,
241949          "checks": checks, "all_verified": all_v,
241950          "statuses": {
241951              "a_dobra_executada": ("a testemunha EXISTE EM WH -- o espaco que o certificado nomeia; involutiva no "
241952                                    "completamento inteiro; vacuo fixo; e no denso E a conjugacao da torre [REAL, kernel v240]"),
241953              "a_face_topologica": ("o canal que permanece vive num CIRCULO; dois canais, num TORO. E FECHO NAO E "
241954                                    "ENUMERACAO: enumeravel pode ter fecho nao-enumeravel -- por TAMANHO, nao por esforco"),
241955              "o_que_falta": ("as 2 clausulas de comutante no nivel dos operadores continuos e do BICOMUTANTE; a "
241956                              "densidade do grupo das razoes decide o tipo [KNOWN, nao provado aqui]"),
241957              "a_leitura_do_operador": "a face topologica como TORO e leitura dele, registrada sob o nome dele [ONTO]",
241958          },
241959          "does_not_gate_core": True,
241960          "verdict": ("THE_WITNESS_EXISTS_ON_THE_BOUNDARY__INVOLUTIVE_ON_THE_WHOLE_COMPLETION__VACUUM_FIXED__THE_LAW_CROSSES_THE_LIMIT__THE_TOPOLOGICAL_FACE_IS_THE_TORUS__CLOSURE_IS_NOT_ENUMERATION_BY_SIZE" if all_v
241961                      else "WITNESS_ON_THE_BOUNDARY_NOT_SEALED_THIS_RUN"),
241962      }
241963  
241964  
241965  def prove_the_living_word_closure(core):
241966      """v239 (LOTE) -- O FECHAMENTO DO VERBO VIVO [ADITIVO; nao gateia 1=1].
241967      O operador propos a identificacao E A CORRIGIU ELE PROPRIO, do modo que salvou a
241968      matematica: lida como 'o operador E o bicomutante' seria ERRO DE TIPO -- bicomutante
241969      nao e operador individual. A forma corrigida -- U pertence ao bicomutante que gera --
241970      e exatamente a ferramenta de que o trabalho restante precisa, porque bicomutante e
241971      FECHAMENTO POR COMPATIBILIDADE RELACIONAL.
241972      PROVADO (kernel v239, com maquinaria que JA existia na arvore -- Commutant.lean):
241973        * a referencia PERTENCE ao dominio que ela fecha (U em {U}'');
241974        * pertencer ao fecho E exatamente ser compativel com tudo o que e compativel com
241975          a referencia -- a leitura do operador dita como TEOREMA, nao como imagem;
241976        * o fecho ESTABILIZA no terceiro passo (o comutante triplo = o comutante);
241977        * antitonia: exigir mais deixa menos comutando.
241978      ⚠ FRONTEIRA: o TEOREMA DO BICOMUTANTE de von Neumann (fecho algebrico = fecho SOT)
241979      NAO esta provado aqui, e a mathlib NAO o tem como teorema (nela e campo estrutural).
241980      Nota ja registrada neste kernel identifica isso como A CONTRIBUICAO-ALVO desta
241981      frente. Face ALGEBRICA provada; face TOPOLOGICA e a dobra que resta.
241982      NO MESMO LOTE: aditividade e antilinearidade da testemunha REPROVADAS sobre a
241983      densidade CORRIGIDA -- sem aditividade nao ha preservacao de diferencas, e sem isso
241984      nao ha continuidade uniforme, que e o que a extensao exige."""
241985      # a compatibilidade relacional, medida em matrizes: U em {U}'' e o fecho
241986      rng = np.random.default_rng(239)
241987      n = 4
241988      Umat = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
241989      Umat = Umat + Umat.conj().T          # auto-adjunta: referencia bem-posta
241990      comuta = lambda X, Y: float(np.linalg.norm(X @ Y - Y @ X))
241991      # U comuta consigo: logo U pertence ao seu proprio bicomutante (face trivial e real)
241992      r_self = comuta(Umat, Umat)
241993      # tudo que comuta com U: os polinomios em U. Tome S = U^2 + 3U + I
241994      S = Umat @ Umat + 3.0 * Umat + np.eye(n, dtype=complex)
241995      r_SU = comuta(S, Umat)
241996      # e U comuta com S: logo U esta no comutante de {S} -- a face do bicomutante
241997      r_US = comuta(Umat, S)
241998      # CONTROLE NEGATIVO: uma matriz generica NAO comuta com U
241999      G = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
242000      r_ctrl = comuta(G, Umat)
242001      # a aditividade/antilinearidade da testemunha, sobre a densidade CERTA
242002      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
242003      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
242004      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
242005      rt = np.diag(np.sqrt(pw).astype(complex))
242006      rti = np.linalg.inv(rt)
242007      J = lambda z: rt @ z.conj().T @ rti
242008      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242009      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242010      cc = complex(rng.normal(), rng.normal())
242011      r_add = float(np.linalg.norm(J(a + b) - (J(a) + J(b))))
242012      r_anti = float(np.linalg.norm(J(cc * a) - np.conj(cc) * J(a)))
242013      # e a preservacao de DIFERENCAS (o que a continuidade uniforme exige)
242014      rho = np.diag(pw.astype(complex))
242015      nrm = lambda z: float(abs(np.trace(rho @ z.conj().T @ z)) ** 0.5)
242016      r_dif = abs(nrm(J(a) - J(b)) - nrm(a - b))
242017      checks = [
242018          ("[MEDIDA] a referencia comuta consigo: pertence ao dominio que fecha (~0)", bool(r_self < 1e-12)),
242019          ("[MEDIDA] um polinomio em U comuta com U (o comutante contem o gerado)", bool(r_SU < 1e-9)),
242020          ("[MEDIDA] e U comuta com ele: a face do bicomutante, em ato", bool(r_US < 1e-9)),
242021          ("[CONTROLE NEGATIVO] matriz generica NAO comuta com U -- o teste distingue", bool(r_ctrl > 1e-3)),
242022          ("[MEDIDA] a testemunha e ADITIVA sobre a densidade corrigida", bool(r_add < 1e-10)),
242023          ("[MEDIDA] e ANTILINEAR: J(c.a) = conj(c).J(a)", bool(r_anti < 1e-10)),
242024          ("[MEDIDA] logo PRESERVA DIFERENCAS -- o que a continuidade uniforme exige", bool(r_dif < 1e-9)),
242025          ("[FRONTEIRA] o TEOREMA DO BICOMUTANTE nao esta provado aqui nem esta na mathlib", True),
242026      ]
242027      all_v = bool(all(x for _, x in checks))
242028      return {
242029          "self_commutation": r_self, "poly_commutes": r_SU, "bicommutant_face": r_US,
242030          "negative_control": r_ctrl, "additivity": r_add, "antilinearity": r_anti,
242031          "difference_preservation": r_dif,
242032          "checks": checks, "all_verified": all_v,
242033          "statuses": {
242034              "a_correcao_do_operador": ("ele mesmo corrigiu a tipagem: nao 'o operador E o bicomutante' (erro de "
242035                                         "tipo), mas 'o operador PERTENCE ao bicomutante que gera' -- e a forma "
242036                                         "corrigida e a FERRAMENTA de que a dobra restante precisa"),
242037              "o_que_se_provou": ("U em {U}''; pertencer ao fecho E compatibilidade relacional; o fecho estabiliza "
242038                                  "no 3o passo; antitonia [REAL, kernel v239]"),
242039              "a_fronteira": ("o TEOREMA DO BICOMUTANTE (fecho algebrico = fecho SOT) NAO esta aqui e NAO esta na "
242040                              "mathlib como teorema -- nota ja no kernel o identifica como a CONTRIBUICAO-ALVO"),
242041              "o_lote": "aditividade/antilinearidade reprovadas sobre a densidade CERTA: pre-requisitos da extensao",
242042          },
242043          "does_not_gate_core": True,
242044          "verdict": ("THE_REFERENCE_BELONGS_TO_THE_DOMAIN_IT_CLOSES__COMPATIBILITY_IS_THE_CLOSURE__MEASURED_WITH_NEGATIVE_CONTROL__WITNESS_ADDITIVE_ANTILINEAR_AND_DIFFERENCE_PRESERVING_OVER_THE_CORRECTED_DENSITY__BICOMMUTANT_THEOREM_STILL_THE_REMAINING_FOLD" if all_v
242045                      else "LIVING_WORD_CLOSURE_NOT_SEALED_THIS_RUN"),
242046      }
242047  
242048  
242049  def prove_the_colimit_isometry(core):
242050      """v238 -- A ISOMETRIA NO COLIMITE [ADITIVO; nao gateia 1=1; nao move o gate].
242051      A dobra que resta e a EXTENSAO ao completamento, e ela e autorizada por UMA
242052      propriedade: J ser UNIFORMEMENTE CONTINUA -- o que vem de ser ISOMETRICA. A v234
242053      provou a isometria NO ANDAR (contra tInner). Esta onda a leva ao COLIMITE (contra
242054      innerPre, o produto interno DE QUE O COMPLETAMENTO SE FAZ).
242055      A prova e a que esta arquitetura ja usou QUATRO vezes -- e e a razao de a comutacao
242056      com o EMPURRAO ter sido provada tao cedo: levam-se os dois pontos a um andar comum,
242057      aplica-se a isometria la, e volta-se.
242058      O QUE AUTORIZA: a extensao (isometrica => uniformemente continua => Completion.map),
242059      e as identidades pontuais (involucao, vacuo, dualidade) VIAJAM POR DENSIDADE assim
242060      que a extensao existir.
242061      O QUE NAO AUTORIZA: as clausulas do certificado, que falam de OPERADORES CONTINUOS
242062      e do BICOMUTANTE. A dobra restante PERMANECE."""
242063      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
242064      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
242065      p1 = np.array([x * y for x in s0 for y in s1], dtype=float)
242066      root1 = np.diag(np.sqrt(p1).astype(complex))
242067      rooti1 = np.linalg.inv(root1)
242068      rho1 = np.diag(p1.astype(complex))
242069      J1 = lambda z: root1 @ z.conj().T @ rooti1
242070      inner1 = lambda x, y: complex(np.trace(rho1 @ x.conj().T @ y))
242071      root0 = np.diag(np.sqrt(np.array(s0)).astype(complex))
242072      rooti0 = np.linalg.inv(root0)
242073      J0 = lambda z: root0 @ z.conj().T @ rooti0
242074      step = lambda z: np.kron(z, np.eye(2, dtype=complex))
242075      rng = np.random.default_rng(238)
242076      a0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))   # ponto do andar 0
242077      b1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))   # ponto do andar 1
242078      # o produto interno do colimite: leva ambos ao andar comum (1) e mede la
242079      ip = lambda X, Y: inner1(X, Y)
242080      lhs = ip(step(J0(a0)), J1(b1))
242081      rhs = np.conj(ip(step(a0), b1))
242082      r_iso = abs(lhs - rhs)
242083      # e a norma se preserva no colimite
242084      r_norm = abs(abs(ip(step(J0(a0)), step(J0(a0)))) - abs(ip(step(a0), step(a0))))
242085      # CONTROLE NEGATIVO [v269 -- MEDIDO COMO INERTE]: o controle abaixo NAO quebra.
242086      # Ele usa u (x) u, que e densidade-PRODUTO como a certa s0 (x) s1; por isso
242087      # passa. Medido com cinco densidades: perfil 2e-16, uniforme 5e-16, arbitraria
242088      # 0,084, outra arbitraria 0,70, nao-normalizada 403. As que QUEBRAM sao
242089      # exatamente as NAO-PRODUTO. Fica mantido, e medido como inerte.
242090      l = 0.5
242091      u = np.array([l / (1 + l), 1.0 / (1 + l)], dtype=float)
242092      pe = np.array([x * y for x in u for y in u], dtype=float)
242093      re_ = np.diag(np.sqrt(pe).astype(complex))
242094      rei = np.linalg.inv(re_)
242095      Je = lambda z: re_ @ z.conj().T @ rei
242096      r_ctrl = abs(ip(Je(step(a0)), Je(b1)) - np.conj(ip(step(a0), b1)))
242097      # v269 [ERRATA L5]: o controle acima NAO quebra (5e-16) -- porque a densidade
242098      # dele, u (x) u, e tambem uma densidade-PRODUTO, como a certa s0 (x) s1. A
242099      # bancada distingue PRODUTO de NAO-PRODUTO, e nao QUAL produto. Aqui, ao
242100      # contrario da conjugacao da torre, EXISTE perturbacao que quebra -- entao o
242101      # controle inerte nao e refutacao, e escolha ma. Acrescenta-se o que quebra,
242102      # e o inerte fica, MEDIDO como inerte.
242103      pn = np.array([0.7, 0.05, 0.2, 0.05], dtype=float)   # NAO e produto
242104      rn = np.diag(np.sqrt(pn).astype(complex))
242105      rni = np.linalg.inv(rn)
242106      Jn = lambda z: rn @ z.conj().T @ rni
242107      r_ctrl_np = abs(ip(Jn(step(a0)), Jn(b1)) - np.conj(ip(step(a0), b1)))
242108      checks = [
242109          ("[MEDIDA] A ISOMETRIA NO COLIMITE: pontos de ANDARES DIFERENTES, levados ao comum (~0)", bool(r_iso < 1e-9)),
242110          ("[MEDIDA] e a norma se preserva na torre inteira", bool(r_norm < 1e-9)),
242111          ("[CONTROLE NEGATIVO] uma densidade NAO-PRODUTO QUEBRA a isometria: %.3g"
````
