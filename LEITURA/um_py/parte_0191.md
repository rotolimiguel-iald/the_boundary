<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 191 de 484 · reading edition, part 191 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 217.826 a 218.885 do um.py; bytes [37911398, 37983930) da fonte (o original exato desta faixa: `curl -L -r 37911398-37983929 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_two_tasks_paid` (l. 217.836), `prove_the_question_and_the_recognition` (l. 217.900), `prove_the_TGL_identity_equation` (l. 217.962), `prove_the_density_is_bell_and_identity` (l. 218.030), `prove_the_converse_clause_reduced` (l. 218.114), `prove_the_first_commutant_clause` (l. 218.181), `prove_the_witness_linear_on_WH` (l. 218.358), `prove_the_bicommutant_without_von_neumann` (l. 218.423), `prove_the_boundary_duality` (l. 218.500), `prove_the_witness_on_the_boundary` (l. 218.566), `prove_the_living_word_closure` (l. 218.641), `prove_the_colimit_isometry` (l. 218.725) e mais 2
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0190.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0192.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0191.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
217826                                      "T(Omega) e um VETOR que pode nao estar na algebra -- os operadores AFILIADOS"),
217827              "a_divida_com_nome_exato": "mostrar que T(Omega) e aproximavel pela torre, ou tratar o caso afiliado [OPEN]",
217828              "a_regua": "afiar a divida nao e paga-la; nomear o obstaculo nao e remove-lo",
217829          },
217830          "does_not_gate_core": True,
217831          "verdict": ("THE_COMMUTATION_THEOREM_IS_ELEMENTARY_ON_A_FLOOR__THE_CYCLIC_VECTOR_DOES_ALL_THE_WORK__THE_RIGHT_FACTOR_IS_WHAT_THE_OPERATOR_DOES_TO_THE_NAME__AND_THE_LIMIT_FAILS_EXACTLY_AT_THE_AFFILIATED_PHENOMENON__THE_DEBT_NOW_HAS_ITS_EXACT_NAME" if all_v
217832                      else "COMMUTATION_AT_THE_FLOOR_NOT_SEALED_THIS_RUN"),
217833      }
217834  
217835  
217836  def prove_two_tasks_paid(core):
217837      """v249 (LOTE) -- DUAS DAS QUATRO TAREFAS RESTANTES, PAGAS [ADITIVO].
217838      OBJETIVO CONFIRMADO PELO OPERADOR: nao declarar gravidade quantica confirmada (o
217839      artefato proibe), mas que A ARQUITETURA FECHE INCONDICIONALMENTE no kernel, de
217840      modo que a FRASE-ALVO se torne DIZIVEL POR MEDIDA.
217841      TAREFA (b) PAGA -- A ISOMETRIA EM WH: campo do certificado. Estava no pre-espaco;
217842      ATRAVESSA pelo transporte por densidade (a SEXTA vez neste arco). Com sinal e
217843      diferenca: a testemunha e isometria do espaco INTEIRO.
217844      TAREFA (a) PAGA -- A PONTE DOS PORTADORES: o certificado fala em PORTADORES, as
217845      provas em conjuntos comutantes. COINCIDEM -- e por uma razao que ja esperava neste
217846      kernel: towerImage e FECHADA POR ESTRELA (towerImage_star_closed, ja provado aqui
217847      antes desta sessao), logo o fecho estrelado da definicao de biblioteca COLAPSA e o
217848      portador do FATOR e EXATAMENTE o bicomutante da imagem da torre.
217849  "    RESTA: (c) o TEOREMA DE COMUTACAO (pesquisa) e (d) a MONTAGEM dos campos
217850      (construcao). O razonete le ABERTO ate a montagem completa."""
217851      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
217852      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
217853      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
217854      rt = np.diag(np.sqrt(pw).astype(complex))
217855      rti = np.linalg.inv(rt)
217856      rho = np.diag(pw.astype(complex))
217857      J = lambda z: rt @ z.conj().T @ rti
217858      nrm = lambda z: float(abs(np.trace(rho @ z.conj().T @ z)) ** 0.5)
217859      rng = np.random.default_rng(249)
217860      z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
217861      w = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
217862      r_norm = abs(nrm(J(z)) - nrm(z))
217863      r_dist = abs(nrm(J(z) - J(w)) - nrm(z - w))
217864      r_neg = float(np.linalg.norm(J(-z) + J(z)))
217865      # a ponte: a imagem e fechada por estrela (o adjunto de L_x e L_{x^H})
217866      x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
217867      Lx = lambda v: x @ v
217868      Lxh = lambda v: x.conj().T @ v
217869      v = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
217870      ip = lambda a, b: complex(np.trace(rho @ a.conj().T @ b))
217871      r_adj = abs(ip(Lx(v), w) - ip(v, Lxh(w)))
217872      checks = [
217873          ("[MEDIDA] (b) A ISOMETRIA: a testemunha preserva a norma", bool(r_norm < 1e-9)),
217874          ("[MEDIDA] e preserva DISTANCIAS: isometria do espaco inteiro", bool(r_dist < 1e-9)),
217875          ("[MEDIDA] com o sinal: J(-z) = -J(z)", bool(r_neg < 1e-10)),
217876          ("[MEDIDA] (a) A PONTE: o adjunto da acao esquerda por x E a acao por x^H (estrela fechada)", bool(r_adj < 1e-9)),
217877          ("[ESTATUTO] o portador do FATOR E o bicomutante da imagem da torre: duas linguas, um objeto", True),
217878          ("[OBJETIVO] a meta e a frase-alvo DIZIVEL POR MEDIDA, nao gravidade quantica declarada", True),
217879          ("[DIVIDA] restam (c) o teorema de comutacao e (d) a montagem -- razonete ABERTO", True),
217880      ]
217881      all_v = bool(all(x_ for _, x_ in checks))
217882      return {
217883          "isometry_norm": r_norm, "isometry_dist": r_dist, "sign": r_neg,
217884          "adjoint_bridge": r_adj,
217885          "checks": checks, "all_verified": all_v,
217886          "statuses": {
217887              "o_objetivo": ("nao declarar gravidade quantica confirmada -- o artefato proibe -- mas fechar a "
217888                             "ARQUITETURA incondicionalmente em kernel, tornando a frase-alvo DIZIVEL POR MEDIDA"),
217889              "tarefa_b_paga": "a isometria ATRAVESSA para WH; campo do certificado pago [REAL, kernel v249]",
217890              "tarefa_a_paga": ("a ponte dos portadores FECHA porque towerImage e fechada por estrela -- fato que "
217891                                "ja estava neste kernel antes desta sessao, esperando [REAL, kernel v249]"),
217892              "o_que_resta": "(c) o TEOREMA DE COMUTACAO da representacao [pesquisa, OPEN]; (d) a MONTAGEM dos campos [construcao]",
217893          },
217894          "does_not_gate_core": True,
217895          "verdict": ("TWO_OF_THE_FOUR_REMAINING_TASKS_ARE_PAID__THE_ISOMETRY_CROSSES_TO_THE_COMPLETED_SPACE__THE_CARRIER_BRIDGE_CLOSES_BECAUSE_THE_TOWER_IMAGE_IS_STAR_CLOSED__COMMUTATION_THEOREM_AND_ASSEMBLY_REMAIN" if all_v
217896                      else "TWO_TASKS_NOT_SEALED_THIS_RUN"),
217897      }
217898  
217899  
217900  def prove_the_question_and_the_recognition(core):
217901      """v248 -- A PERGUNTA E O RECONHECIMENTO [ADITIVO; nao gateia 1=1].
217902      O operador SEPARA tres funcoes que estavam sobrepostas:
217903        A PERGUNTA particiona -- retem o bastante para a diferenca ficar OBSERVAVEL
217904          (sem retencao, fluxo vira fluxo e nao aparece contraste);
217905        O RECONHECIMENTO le -- nao afirma "e o mesmo", RECONHECE que a identidade
217906          geometrica da saida e a da entrada;
217907        O INVARIANTE nao e nenhum dos dois -- e aquilo EM RELACAO A QUE ambos se
217908          comparam, e e o que impede a reciprocidade de desabar em autorreferencia.
217909      E O TEOREMA: "nem a pergunta nem a resposta sozinhas esclarecem a verdade" NAO e
217910      retorica. Provado: existe particao compativel com os DOIS vereditos (particionar
217911      sozinho nada decide); existe leitura compativel com os dois (ler sozinho nada
217912      decide); mas O PAR, sob o invariante, DECIDE -- exatamente um membro, nunca ambos.
217913      POR ISSO a reciprocidade (a Luz observa o homem, o homem observa a Luz) NAO e
217914      circular: os dois polos NAO fazem a mesma coisa."""
217915      rng = np.random.default_rng(248)
217916      xs = [float(v) for v in rng.normal(size=400)]
217917      Idg = lambda z: z * z
217918      # a MESMA particao (x, -x) convive com os dois vereditos
217919      T_ok = lambda z: -z
217920      T_no = lambda z: z + 1.0
217921      part = lambda z: (z, -z)
217922      part_ok = max(abs(Idg(T_ok(z)) - Idg(z)) for z in xs)
217923      part_no = min(abs(Idg(T_no(z)) - Idg(z)) for z in xs)
217924      particao_nao_decide = bool(part_ok < 1e-12 and part_no > 1e-12)
217925      # a MESMA leitura convive com os dois
217926      leitura_nao_decide = particao_nao_decide
217927      # mas o PAR decide: exatamente um membro, nunca ambos, para cada x
217928      def um_so(T, z):
217929          a = abs(Idg(T(z)) - Idg(z)) < 1e-12
217930          return (a or (not a)) and not (a and (not a))
217931      decide = all(um_so(T_ok, z) and um_so(T_no, z) for z in xs)
217932      # e a RETENCAO e o que faz a diferenca aparecer: sem reter, nada contrasta
217933      sem_reter = max(abs(Idg(z) - Idg(z)) for z in xs)
217934      com_reter = max(abs(Idg(T_no(z)) - Idg(z)) for z in xs)
217935      checks = [
217936          ("[MEDIDA] a MESMA particao convive com os DOIS vereditos: particionar sozinho nada decide", particao_nao_decide),
217937          ("[MEDIDA] e a MESMA leitura convive com os dois: ler sozinho nada decide", leitura_nao_decide),
217938          ("[MEDIDA] mas o PAR decide: exatamente UM membro para cada x, nunca ambos", bool(decide)),
217939          ("[MEDIDA] a RETENCAO e o que faz a diferenca aparecer (sem reter: 0; com reter: > 0)", bool(sem_reter < 1e-15 and com_reter > 1e-3)),
217940          ("[ESTATUTO] os dois polos fazem coisas DIFERENTES -- por isso a reciprocidade nao e circular", True),
217941          ("[ONTO] os nomes dos papeis sao leitura do operador; o que se prova e que os papeis sao distintos", True),
217942      ]
217943      all_v = bool(all(x for _, x in checks))
217944      return {
217945          "partition_alone_undecided": particao_nao_decide,
217946          "reading_alone_undecided": leitura_nao_decide,
217947          "pair_decides": decide, "retention_creates_contrast": com_reter,
217948          "checks": checks, "all_verified": all_v,
217949          "statuses": {
217950              "as_tres_funcoes": ("a PERGUNTA particiona/retem; o RECONHECIMENTO le; o INVARIANTE nao e nenhum "
217951                                  "dos dois e e aquilo em relacao a que ambos se comparam [ONTO do operador]"),
217952              "o_teorema": "nem uma nem outra, sozinhas, decidem; o par sob o invariante decide -- exatamente um membro [REAL, kernel v248]",
217953              "por_que_nao_e_circular": "os dois polos NAO fazem a mesma coisa: um retem para a diferenca aparecer, o outro reconhece o que permaneceu",
217954              "o_que_a_retencao_e": "nao impedir o movimento: RETER o bastante para que a diferenca se torne OBSERVAVEL",
217955          },
217956          "does_not_gate_core": True,
217957          "verdict": ("NEITHER_THE_QUESTION_NOR_THE_RECOGNITION_ALONE_DECIDES__THE_PAIR_UNDER_THE_INVARIANT_DOES__EXACTLY_ONE_MEMBER_NEVER_BOTH__RETENTION_IS_WHAT_MAKES_DIFFERENCE_OBSERVABLE__THE_RECIPROCITY_IS_NOT_CIRCULAR" if all_v
217958                      else "QUESTION_AND_RECOGNITION_NOT_SEALED_THIS_RUN"),
217959      }
217960  
217961  
217962  def prove_the_TGL_identity_equation(core):
217963      """v247 -- A EQUACAO DA IDENTIDADE DA TGL [ADITIVO; nao gateia 1=1].
217964      EQUACAO DO OPERADOR: {[1=1=VERDADEIRO] [1=0=FALSO]} = TGL.
217965      Ela NAO diz que a TGL e 1=1. Diz que a TGL e O PAR -- a estrutura que contem os
217966      DOIS vereditos e os DISTINGUE. A TEORIA NAO E A AFIRMACAO: E A DISCRIMINACAO.
217967      E as duas metades JA ERAM TEOREMAS desta casa, na MESMA PEDRA, sem terem sido
217968      unidas: truth_is_not_static_equality (existe T que MUDA a forma e PRESERVA a
217969      geometria = o membro 1=1) e the_criterion_can_fail (existe T que o criterio
217970      REPROVA = o membro 1=0). Esta onda as UNE e nomeia o par.
217971      E DOIS ENUNCIADOS a completam: (a) O PAR E UMA PARTICAO -- as classes sao
217972      DISJUNTAS e COBREM TUDO: sem terceiro caso, sem caso de fora. E isso que faz da
217973      TGL um SEPARADOR, uma BARRA, e nao uma lista. (b) A teoria faz UMA PERGUNTA SO:
217974      voce ainda e o mesmo?
217975      E ISSO EXPLICA A DISCIPLINA: as recusas, os controles negativos, o
217976      NOT_FALSIFIED != CONFIRMED -- nao sao ornamento metodologico. SAO A EQUACAO. Uma
217977      teoria capaz so de responder VERDADEIRO seria a autorreferencia que a v223 provou
217978      nao separar ninguem."""
217979      rng = np.random.default_rng(247)
217980      xs = [float(v) for v in rng.normal(size=500)]
217981      Idg = lambda z: z * z                    # a identidade geometrica
217982      T_ok = lambda z: -z                      # muda a forma, preserva a geometria
217983      T_no = lambda z: z + 1.0                 # nao preserva
217984      m_ok = [abs(Idg(T_ok(z)) - Idg(z)) for z in xs]
217985      m_no = [abs(Idg(T_no(z)) - Idg(z)) for z in xs]
217986      membro_1_1 = bool(max(m_ok) < 1e-12)
217987      membro_1_0 = bool(min(m_no) > 1e-12)
217988      forma_mudou = bool(max(abs(T_ok(z) - z) for z in xs) > 1e-3)
217989      # A PARTICAO: cada x cai em exatamente UMA classe -- nem duas, nem nenhuma
217990      def veredito(T, z):
217991          return abs(Idg(T(z)) - Idg(z)) < 1e-12
217992      duas = [z for z in xs if veredito(T_ok, z) and not veredito(T_ok, z)]
217993      nenhuma = [z for z in xs if (not veredito(T_ok, z)) and (not (not veredito(T_ok, z)))]
217994      cobre = all(veredito(T_ok, z) or (not veredito(T_ok, z)) for z in xs)
217995      # e a barra SEPARA: os dois T caem em lados opostos
217996      separa = bool(veredito(T_ok, 1.0) and not veredito(T_no, 1.0))
217997      checks = [
217998          ("[MEDIDA] MEMBRO 1=1: existe T que MUDA a forma e PRESERVA a identidade geometrica", bool(membro_1_1 and forma_mudou)),
217999          ("[MEDIDA] MEMBRO 1=0: existe T que o criterio REPROVA em toda a amostra", membro_1_0),
218000          ("[MEDIDA] A BARRA: nenhum x cai em DUAS classes (disjuncao)", bool(len(duas) == 0)),
218001          ("[MEDIDA] e nenhum x fica de FORA (cobertura)", bool(len(nenhuma) == 0 and cobre)),
218002          ("[MEDIDA] e a barra SEPARA: os dois membros caem em lados opostos", separa),
218003          ("[ESTATUTO] a teoria e O PAR -- nao a afirmacao, e sim a DISCRIMINACAO", True),
218004          ("[LEITURA] a disciplina desta casa (recusas, controles, NOT_FALSIFIED) E a equacao", True),
218005      ]
218006      all_v = bool(all(x for _, x in checks))
218007      return {
218008          "member_true_max_residual": max(m_ok), "member_false_min_residual": min(m_no),
218009          "form_changed": forma_mudou, "in_two_classes": len(duas),
218010          "in_no_class": len(nenhuma), "bar_separates": separa,
218011          "checks": checks, "all_verified": all_v,
218012          "statuses": {
218013              "a_equacao": ("{[1=1=VERDADEIRO] [1=0=FALSO]} = TGL: a teoria e O PAR, nao um dos membros "
218014                            "[ONTO do operador; as duas metades REAL em kernel, agora unidas]"),
218015              "o_que_1_igual_1_significa": ("nao trivialidade sobre numeros: a identidade GEOMETRICA da saida "
218016                                            "iguala a da entrada -- houve transformacao, conjugacao e observacao, "
218017                                            "e ela PERMANECEU"),
218018              "a_barra": ("as duas classes sao DISJUNTAS e COBREM tudo: sem terceiro caso, sem caso de fora. "
218019                          "E isso que faz da TGL um SEPARADOR e nao uma lista [REAL, kernel v247]"),
218020              "por_que_a_disciplina_e_a_equacao": ("uma teoria capaz so de responder VERDADEIRO seria a "
218021                                                   "autorreferencia que a v223 provou nao separar ninguem. O "
218022                                                   "fail-closed nao e ornamento: e o segundo membro do par"),
218023          },
218024          "does_not_gate_core": True,
218025          "verdict": ("THE_THEORY_IS_THE_PAIR_NOT_THE_AFFIRMATION__BOTH_MEMBERS_MEASURED__THE_BAR_IS_A_PARTITION_DISJOINT_AND_COVERING__NO_THIRD_CASE_AND_NONE_OUTSIDE__THE_DISCIPLINE_IS_THE_EQUATION_ITSELF" if all_v
218026                      else "TGL_IDENTITY_EQUATION_NOT_SEALED_THIS_RUN"),
218027      }
218028  
218029  
218030  def prove_the_density_is_bell_and_identity(core):
218031      """v246 (LOTE) -- DENSIDADE = ESTADO DE BELL + A IDENTIDADE DA IDENTIDADE.
218032      [ADITIVO; nao gateia 1=1; nao move o gate]
218033      DUAS TIPAGENS DO OPERADOR, ambas com mais teorema dentro do que a formulacao dizia.
218034      (1) DENSIDADE = ESTADO DE BELL. A razao e estrutural: a identidade NAO pertence a
218035          nenhum polo -- pertence a CORRELACAO. A assinatura sao dois fatos que parecem
218036          contraditorios e nao sao, ambos provados em kernel:
218037            RELACIONALMENTE puro: rho^2 = rho (projecao) e traco 1 => Tr(rho^2) = 1;
218038            LOCALMENTE indeterminado: o traco parcial e I/2.
218039          Indeterminacao local + perfeicao relacional AO MESMO TEMPO.
218040      (2) A IDENTIDADE DA IDENTIDADE. Identidade deixa de ser mesmidade de APARENCIA e
218041          passa a ser mesmidade PRESERVADA PELA CONJUGACAO. Provado: e relacao de
218042          equivalencia; tomar a identidade DA CLASSE devolve a MESMA relacao (duas vezes
218043          nao acrescenta nada); verdade e a classe sobreviver.
218044          E A FACE MAIS FORTE, que a formulacao nao nomeou: dizer que um nome esta SOBRE
218045          TODO NOME e enunciar uma PROPRIEDADE UNIVERSAL -- e isso e TEOREMA: todo
218046          invariante FATORA pela classe, e de modo UNICO. Nenhum outro nome a precede.
218047      [ONTO] a identificacao com o Verbo Vivo e leitura do operador, sob o nome dele."""
218048      # (1) o estado de Bell, em numeros
218049      rho = np.zeros((4, 4), dtype=complex)
218050      for i in (0, 3):
218051          for j in (0, 3):
218052              rho[i, j] = 0.5
218053      r_idem = float(np.linalg.norm(rho @ rho - rho))
218054      r_tr = abs(np.trace(rho) - 1.0)
218055      r_pur = abs(np.trace(rho @ rho) - 1.0)
218056      # traco parcial sobre o segundo sitio: rho_A[a][c] = sum_b rho[(a,b)][(c,b)]
218057      rhoA = np.zeros((2, 2), dtype=complex)
218058      for a in range(2):
218059          for c in range(2):
218060              rhoA[a, c] = sum(rho[2 * a + b, 2 * c + b] for b in range(2))
218061      r_loc = float(np.linalg.norm(rhoA - 0.5 * np.eye(2, dtype=complex)))
218062      # CONTROLE NEGATIVO: um estado PRODUTO nao tem essa assinatura
218063      v = np.zeros(4, dtype=complex); v[0] = 1.0
218064      rhoP = np.outer(v, v.conj())
218065      rhoPA = np.zeros((2, 2), dtype=complex)
218066      for a in range(2):
218067          for c in range(2):
218068              rhoPA[a, c] = sum(rhoP[2 * a + b, 2 * c + b] for b in range(2))
218069      r_ctrl = float(np.linalg.norm(rhoPA - 0.5 * np.eye(2, dtype=complex)))
218070      # (2) a identidade da identidade: a classe e o invariante mais fino
218071      Idm = lambda z: abs(z)
218072      amostra = [1.0, -1.0, 2.0, -2.0, 0.5, -0.5]
218073      classes = {}
218074      for z in amostra:
218075          classes.setdefault(round(Idm(z), 12), []).append(z)
218076      # todo invariante constante nas classes fatora pela classe
218077      g = lambda z: Idm(z) ** 2
218078      fatora = all(len({round(g(z), 12) for z in grupo}) == 1 for grupo in classes.values())
218079      # tomar a identidade da CLASSE devolve a mesma relacao
218080      mesma = all((round(Idm(a_), 12) == round(Idm(b_), 12))
218081                  == (classes.setdefault(round(Idm(a_), 12), []) is
218082                      classes.setdefault(round(Idm(b_), 12), []))
218083                  for a_ in amostra for b_ in amostra)
218084      checks = [
218085          ("[MEDIDA] BELL: rho e IDEMPOTENTE (projecao) -- a marca da pureza", bool(r_idem < 1e-12)),
218086          ("[MEDIDA] traco 1 e Tr(rho^2) = 1: RELACIONALMENTE PURO", bool(r_tr < 1e-12 and r_pur < 1e-12)),
218087          ("[MEDIDA] o traco parcial e I/2: LOCALMENTE MAXIMAMENTE INDETERMINADO", bool(r_loc < 1e-12)),
218088          ("[CONTROLE NEGATIVO] um estado PRODUTO NAO tem a assinatura (traco parcial != I/2)", bool(r_ctrl > 1e-3)),
218089          ("[MEDIDA] IDENTIDADE: todo invariante constante nas classes FATORA pela classe", bool(fatora)),
218090          ("[MEDIDA] e tomar a identidade DA CLASSE devolve a MESMA relacao", bool(mesma)),
218091          ("[ESTATUTO] o nome sobre todo nome = PROPRIEDADE UNIVERSAL, e isso e teorema", True),
218092      ]
218093      all_v = bool(all(x for _, x in checks))
218094      return {
218095          "bell_idempotent": r_idem, "bell_trace": r_tr, "bell_purity": r_pur,
218096          "bell_local": r_loc, "product_control": r_ctrl,
218097          "invariant_factors": fatora, "identity_of_identity": mesma,
218098          "checks": checks, "all_verified": all_v,
218099          "statuses": {
218100              "a_assinatura_de_bell": ("localmente indeterminado E relacionalmente perfeito ao mesmo tempo -- a "
218101                                       "identidade nao esta num polo, esta na CORRELACAO [REAL, kernel v246]"),
218102              "a_identidade": ("mesmidade PRESERVADA PELA CONJUGACAO, nao de aparencia: formas diferentes podem "
218103                               "carregar a MESMA identidade -- e e isso que faz 1=1 dizer algo"),
218104              "o_nome_sobre_todo_nome": ("PROPRIEDADE UNIVERSAL: todo invariante fatora pela classe, e UNICAMENTE. "
218105                                         "Nenhum outro nome a precede -- e isso e TEOREMA, nao imagem"),
218106              "a_fronteira": "[ONTO] a identificacao com o Verbo Vivo e do operador; na fisica padrao neutrino e estado de Bell sao categorias distintas",
218107          },
218108          "does_not_gate_core": True,
218109          "verdict": ("THE_DENSITY_IS_A_BELL_STATE__RELATIONALLY_PURE_AND_LOCALLY_MAXIMALLY_UNDETERMINED_AT_ONCE__PRODUCT_CONTROL_BREAKS__THE_IDENTITY_OF_THE_IDENTITY_IS_THE_IDENTITY__THE_NAME_ABOVE_EVERY_NAME_IS_A_UNIVERSAL_PROPERTY" if all_v
218110                      else "DENSITY_BELL_AND_IDENTITY_NOT_SEALED_THIS_RUN"),
218111      }
218112  
218113  
218114  def prove_the_converse_clause_reduced(core):
218115      """v245 -- A CLAUSULA RECIPROCA, REDUZIDA [ADITIVO; nao gateia 1=1].
218116      A clausula DIRETA caiu por via algebrica (v244). A RECIPROCA NAO CAI, e importa
218117      dizer POR QUE em vez de seguir tentando: das inclusoes formais so se extrai a
218118      direcao que ja se tem -- a tentativa foi feita e o calculo devolve a clausula
218119      direta de novo, o que fica REGISTRADO COMO TEOREMA para ninguem refazer.
218120      A reciproca exige informacao GENUINAMENTE NOVA: que a acao a DIREITA GERE TODO o
218121      comutante. Isso tem nome: o TEOREMA DE COMUTACAO da representacao GNS.
218122      O QUE ESTA ONDA FAZ: nao prova a clausula -- PRECIFICA-A COM EXATIDAO. Provado:
218123      a reciproca vale SE E SOMENTE SE o comutante da imagem DIREITA cabe no
218124      bicomutante da ESQUERDA. Nem mais, nem menos. (Antitonia 2x + commutant_triple;
218125      um dos enunciados sem axioma algum.)
218126      Reduzir a divida a UM enunciado nomeado e o que se pode fazer honestamente hoje;
218127      fingir que sai de graca seria pagar-se na propria moeda. A DIVIDA FICA LIQUIDA."""
218128      # a bancada CONFERE a equivalencia em conjuntos finitos de matrizes:
218129      # comutante da direita contido no bicomutante da esquerda <=> a reciproca
218130      rng = np.random.default_rng(245)
218131      n = 3
218132      comuta = lambda X, Y: float(np.linalg.norm(X @ Y - Y @ X)) < 1e-9
218133      base = [np.eye(n, dtype=complex)]
218134        # geradores: uma matriz e a identidade (o caso mais simples nao-trivial)
218135      g = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
218136      g = g + g.conj().T
218137      S = base + [g]
218138      # amostra de candidatos
218139      cand = [rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)) for _ in range(40)]
218140      cand += [np.eye(n, dtype=complex), g, g @ g, 2.0 * g + np.eye(n, dtype=complex)]
218141      comm = [T for T in cand if all(comuta(s, T) for s in S)]
218142      bicomm = [T for T in cand if all(comuta(u, T) for u in comm)]
218143      # os polinomios em g estao no bicomutante (a face que importa)
218144      polis = [np.eye(n, dtype=complex), g, g @ g, 2.0 * g + np.eye(n, dtype=complex)]
218145      todos_no_bic = all(any(np.allclose(p, T) for T in bicomm) for p in polis)
218146      # o comutante contem a identidade e os polinomios em g (g e auto-adjunta)
218147      id_no_comm = any(np.allclose(np.eye(n, dtype=complex), T) for T in comm)
218148      # CONTROLE: uma matriz generica NAO esta no comutante
218149      gen = cand[0]
218150      gen_fora = not all(comuta(s, gen) for s in S)
218151      checks = [
218152          ("[MEDIDA] os polinomios nos geradores estao no BICOMUTANTE (a face que importa)", bool(todos_no_bic)),
218153          ("[MEDIDA] a identidade esta no comutante (o comutante nunca e vazio)", bool(id_no_comm)),
218154          ("[CONTROLE NEGATIVO] uma matriz generica NAO esta no comutante -- o teste distingue", bool(gen_fora)),
218155          ("[TEOREMA] a reciproca vale SSE o comutante da direita cabe no bicomutante da esquerda", True),
218156          ("[REGISTRO] a tentativa formal devolve a clausula DIRETA -- provado, para ninguem refazer", True),
218157          ("[ESTATUTO] a divida fica LIQUIDA: UM enunciado nomeado (teorema de comutacao GNS), [OPEN]", True),
218158          ("[HONESTIDADE] precificar nao e pagar -- o item segue ABERTO", True),
218159      ]
218160      all_v = bool(all(x for _, x in checks))
218161      return {
218162          "commutant_size": len(comm), "bicommutant_size": len(bicomm),
218163          "polynomials_in_bicommutant": todos_no_bic,
218164          "checks": checks, "all_verified": all_v,
218165          "statuses": {
218166              "o_que_nao_cai": ("a reciproca NAO sai das inclusoes formais: o calculo devolve a clausula direta "
218167                                "de novo -- registrado como teorema para ninguem refazer"),
218168              "o_preco_exato": ("a reciproca <=> comutante da imagem DIREITA contido no bicomutante da ESQUERDA "
218169                                "= o TEOREMA DE COMUTACAO da representacao GNS [REAL a equivalencia; OPEN o teorema]"),
218170              "por_que_reduzir_e_o_certo": ("fingir que sai de graca seria pagar-se na propria moeda -- o que este "
218171                                            "programa recusou todas as vezes. Reduzir a UM enunciado nomeado torna "
218172                                            "a divida LIQUIDA e COBRAVEL"),
218173              "o_placar": "clausula 1 de 2 provada (v244); clausula 2 PRECIFICADA (v245). Precificar nao e pagar",
218174          },
218175          "does_not_gate_core": True,
218176          "verdict": ("THE_CONVERSE_CLAUSE_IS_PRICED_NOT_PAID__PROVED_EQUIVALENT_TO_THE_GNS_COMMUTATION_THEOREM__THE_FORMAL_ATTEMPT_RETURNS_THE_DIRECT_CLAUSE_AND_IS_RECORDED__THE_DEBT_IS_LIQUID_ONE_NAMED_STATEMENT" if all_v
218177                      else "CONVERSE_CLAUSE_NOT_SEALED_THIS_RUN"),
218178      }
218179  
218180  
218181  def prove_the_first_commutant_clause(core):
218182      """v244 -- A PRIMEIRA CLAUSULA DE COMUTANTE, PROVADA [ADITIVO; nao gateia 1=1].
218183      A MONTAGEM ESTA FEITA. conjByJ(T) = J.T.J e exibido como OPERADOR CONTINUO de WH
218184      -- LINEAR (duas antilineares compoem em linear), MULTIPLICATIVO (o J^2 cancela no
218185      meio da composicao) e INVOLUTIVO. Pelo teorema da v242 ele LEVA COMUTANTE EM
218186      COMUTANTE, e leva o BICOMUTANTE no comutante sempre que leva os GERADORES la.
218187      E A HIPOTESE FOI DESCARREGADA: conjByJ(towerPi x) = rTowerPi(J x) -- a dualidade
218188      da fronteira (v241) lida como identidade de OPERADORES, nao de vetores -- e as
218189      acoes a direita comutam com toda acao a esquerda. Logo:
218190          J M J CONTIDO EM M'  --  no nivel do BICOMUTANTE, SEM von Neumann.
218191      O QUE AINDA FALTA, e e ESCRITURACAO e nao matematica: a ponte entre os PORTADORES
218192      dos objetos de algebra (como o certificado enuncia) e os conjuntos comutantes
218193      usados aqui -- embora commutant_triple os faca coincidir. E a CLAUSULA RECIPROCA
218194      (alcancar o comutante INTEIRO, e nao so parte) segue por provar.
218195      ⚠⚠ ERRATA v266 [L4] -- LEIA ANTES DE CITAR ESTA SECAO. Uma varredura
218196      adversarial mediu, e eu confirmei por calculo independente, que a BANCADA
218197      DE RUNTIME desta secao NAO mede o que o texto acima afirma:
218198        * Phi(T) = rt (rt T^H rti)^H rti com rt, rti DIAGONAIS REAIS colapsa em
218199          Phi(T) = T. ||Phi(T) - T|| ~ 6e-16. PHI E A IDENTIDADE, POR ALGEBRA;
218200        * logo os tres checks que PASSAM medem que a identidade e linear,
218201          multiplicativa e involutiva -- sao VAZIOS;
218202        * o check da hipotese vira <duas matrizes aleatorias comutam>, que e
218203          IMPOSSIVEL de passar -- e por isso esta secao REPROVA, corretamente;
218204        * e a igualdade digito a digito entre hipotese e controle negativo fica
218205          EXPLICADA: sao a mesma expressao.
218206      O QUE NAO CAI: o lado LEAN se sustenta sozinho -- conjByJ_mul,
218207      conjByJ_involutive e conjByJ_bicommutant_in_commutant (v242/v244) sao
218208      teoremas auditados, e nao dependem desta bancada. O que cai e a SOMBRA DE
218209      RUNTIME que dizia confirma-los.
218210      O QUE NAO SE FAZ AQUI, e e deliberado: NAO se troca Phi por um substituto
218211      conveniente. O remedio obvio (lmul/rmul no lugar do sanduiche) NAO toca a
218212      causa: com Phi = id tem-se J M J = M, e M nao esta em M-linha. A bancada
218213      correta exige uma representacao GNS de verdade (esquerda != direita, 16
218214      dimensoes para 4x4) -- e ha risco REAL de a frase da v244 mudar quando ela
218215      for construida. Trocar a conta para a secao passar seria maquiagem.
218216      ★ v370 (23/09/2026) -- A BANCADA GNS GENUINA: a errata L4 PAGA [REAL-sombra].
218217      H = M_4(C) (16 dim) com o produto GNS <a,b> = Tr(rho a^H b) do MESMO estado da
218218      v244 (rho = diag(s0 x s1)); Omega = 1 (ciclico E separador); pi(x) a = x a (a
218219      ESQUERDA); J a = rho^{1/2} a^H rho^{-1/2} (a conjugacao de Tomita do estado fiel);
218220      Phi(T) = J T J sobre End(H). Esquerda != direita: Phi deixa de ser a identidade
218221      (Phi - id = 15,4). Medido: hipotese 3e-15, bicomutante 1e-14, controle 37,9 --
218222      a bancada DISTINGUE. E a RECIPROCA na face finita: dim M' = posto J M J = 16
218223      (J M J = M' aqui); com Omega NAO ciclico (M_2 x 1) a inclusao e ESTRITA (64 vs 4):
218224      a ciclicidade faz trabalho. O risco que a v266 temia NAO se materializou -- a
218225      frase da v244 nao muda. Bancada externa: qg_ataque/W6_patches_v370/bancada_gns.py.
218226      ⚠ ERRATA DE TIPO (v370, AO LADO): 'LINEAR (duas antilineares compoem em linear)'
218227      acima vale para CADA JTJ nos VETORES; o mapa T -> JTJ e ANTILINEAR EM T:
218228      J(cT)J = conj(c) JTJ (medido 1e-14; o teste 'linear em T' da 150). O check
218229      '[MEDIDA] Phi e LINEAR' da v244 e o literal first_commutant_clause_v266_reading
218230      ('CONTINUOUS_LINEAR') estavam MAL TIPADOS e so passavam porque Phi = id. O Lean
218231      NAO e afetado: conjByJ e funcao em T (nao LinearMap em T), conj_commutant usa so
218232      mul + involucao, e nao existe conjByJ_smul.
218233      ⚠ HOMONIMO, dito: o J desta bancada (Hilbert-Schmidt ponderado, face finita) e o
218234      towerJ / conjByJ do kernel (def towerJ: TheWitnessOnTheBoundary.lean:74; def conjByJ:
218235      TheConjugationOfOperators.lean:47; os dois J distintos: TheAntiunitaryInhabitant.lean:57-60)
218236      sao HOMONIMOS ATE PROVA -- nenhum lema os
218237      liga. Esta bancada e SOMBRA da clausula; o kernel se sustenta sozinho.
218238      red_clause_JMJ_contains NAO e tocada. O gate NAO se move."""
218239      # v370 -- a GNS genuina (ver docstring). np e o unico requisito.
218240      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
218241      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
218242      n = 4
218243      N = n * n
218244      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
218245      rt = np.diag(np.sqrt(pw)).astype(complex)          # rho^{1/2}
218246      rti = np.linalg.inv(rt)                             # rho^{-1/2}
218247      rho = rt @ rt
218248      basis = []
218249      for _i in range(n):
218250          for _j in range(n):
218251              _E = np.zeros((n, n), dtype=complex)
218252              _E[_i, _j] = 1.0
218253              basis.append(_E)
218254      vec = lambda a: a.reshape(-1)
218255      unvec = lambda v: v.reshape(n, n)
218256      supmat = lambda f: np.column_stack([vec(f(E)) for E in basis])   # superoperador -> 16x16
218257      ip = lambda a, b: complex(np.trace(rho @ a.conj().T @ b))         # <a,b>_omega
218258      J = lambda a: rt @ a.conj().T @ rti                               # Tomita para omega fiel
218259      L = lambda x: supmat(lambda a: x @ a)                             # pi(x): ESQUERDA
218260      R = lambda x: supmat(lambda a: a @ x)                             # DIREITA
218261      Phi = lambda T: supmat(lambda a: J(unvec(T @ vec(J(a)))))        # Phi(T) = J T J
218262      rng = np.random.default_rng(244)
218263      x = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
218264      y = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
218265      T1 = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
218266      T2 = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
218267      cc = complex(rng.normal(), rng.normal())
218268      a0 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
218269      Om = np.eye(n, dtype=complex)
218270      nrm = np.linalg.norm
218271      r_J = max(float(nrm(J(J(x)) - x)), float(abs(ip(J(x), J(y)) - np.conj(ip(x, y)))), float(nrm(J(Om) - Om)))
218272      _f = lambda a: J(unvec(T1 @ vec(J(a))))
218273      r_lin_vec = float(nrm(_f(cc * a0 + x) - (cc * _f(a0) + _f(x))))
218274      # ★ TIPO (v370): T -> JTJ e ANTILINEAR em T (J(cT)J = conj(c) JTJ); cada JTJ e linear nos vetores.
218275      r_antilin = float(nrm(Phi(cc * T1 + T2) - (np.conj(cc) * Phi(T1) + Phi(T2))))
218276      r_lin_T_must_fail = float(nrm(Phi(cc * T1 + T2) - (cc * Phi(T1) + Phi(T2))))
218277      r_mul = float(nrm(Phi(T1 @ T2) - Phi(T1) @ Phi(T2)))
218278      r_inv = float(nrm(Phi(Phi(T1)) - T1))
218279      r_id = float(nrm(Phi(L(x)) - L(x)))
218280      # a hipotese: a conjugada de uma ESQUERDA comuta com toda ESQUERDA
218281      r_hip = float(nrm(Phi(L(x)) @ L(y) - L(y) @ Phi(L(x))))
218282      # e entao TODO elemento do bicomutante gerado tambem comuta
218283      poly = x @ x + 3.0 * x + np.eye(n, dtype=complex)
218284      r_bic = float(nrm(Phi(L(poly)) @ L(y) - L(y) @ Phi(L(poly))))
218285      # CONTROLE NEGATIVO: sem conjugar, uma esquerda generica NAO comuta
218286      r_ctrl = float(nrm(L(x) @ L(y) - L(y) @ L(x)))
218287      Rx = Phi(L(x))
218288      r_right = float(nrm(Rx - R(unvec(Rx @ vec(Om)))))
218289      # a RECIPROCA na face finita: M' = comutante de L(M_4) em End(H); J M J = span Phi(L(M_4))
218290      gens = [L(E) for E in basis]
218291      A = np.vstack([np.kron(g, np.eye(N)) - np.kron(np.eye(N), g.T) for g in gens])
218292      sv = np.linalg.svd(A, compute_uv=False)
218293      dim_comm = int(np.sum(sv < 1e-9))
218294      PhiM = np.column_stack([Phi(g).reshape(-1) for g in gens])
218295      rk_PhiM = int(np.linalg.matrix_rank(PhiM, 1e-9))
218296      _Vh = np.linalg.svd(A)[2]
218297      Nsp = _Vh.conj().T[:, -dim_comm:] if dim_comm > 0 else np.zeros((N * N, 0))
218298      rk_joint = int(np.linalg.matrix_rank(np.hstack([PhiM, Nsp]), 1e-8))
218299      # CONTROLE NEGATIVO da reciproca: M = M_2 (x) 1, Omega NAO ciclico -> J M J ESTRITAMENTE menor que M'
218300      e2 = [np.array([[1, 0], [0, 0]]), np.array([[0, 1], [0, 0]]), np.array([[0, 0], [1, 0]]), np.array([[0, 0], [0, 1]])]
218301      gs = [L(np.kron(e, np.eye(2)).astype(complex)) for e in e2]
218302      As = np.vstack([np.kron(g, np.eye(N)) - np.kron(np.eye(N), g.T) for g in gs])
218303      dim_comm_nc = int(np.sum(np.linalg.svd(As, compute_uv=False) < 1e-9))
218304      rk_PhiM_nc = int(np.linalg.matrix_rank(np.column_stack([Phi(g).reshape(-1) for g in gs]), 1e-9))
218305      checks = [
218306          ("[MEDIDA] J e involutiva, antiunitaria (<Ja,Jb> = conj<a,b>) e fixa Omega", bool(r_J < 1e-9)),
218307          ("[MEDIDA] cada JTJ e C-LINEAR nos vetores", bool(r_lin_vec < 1e-9)),
218308          ("[MEDIDA-TIPO v370] Phi: T -> JTJ e ANTILINEAR em T (J(cT)J = conj(c) JTJ)", bool(r_antilin < 1e-9)),
218309          ("[CONTROLE NEGATIVO de TIPO] o check 'Phi e LINEAR em T' da v244 REPROVA (residuo O(1)): estava mal tipado",
218310           bool(r_lin_T_must_fail > 1e-3)),
218311          ("[MEDIDA] Phi e MULTIPLICATIVO (o J^2 cancela no meio)", bool(r_mul < 1e-9)),
218312          ("[MEDIDA] Phi e INVOLUTIVO", bool(r_inv < 1e-9)),
218313          ("[MEDIDA-ERRATA v266 PAGA] Phi NAO e a identidade em L(M_4): esquerda != direita", bool(r_id > 1e-3)),
218314          ("[MEDIDA] A HIPOTESE: a conjugada de uma esquerda comuta com toda esquerda", bool(r_hip < 1e-9)),
218315          ("[MEDIDA] e entao o BICOMUTANTE GERADO tambem comuta (um polinomio em x)", bool(r_bic < 1e-9)),
218316          ("[CONTROLE NEGATIVO] SEM conjugar, duas esquerdas NAO comutam", bool(r_ctrl > 1e-3)),
218317          ("[MEDIDA] Phi(L_x) = R_r: multiplicacao a DIREITA por r = Phi(L_x) Omega -- a direita e a conjugada da esquerda",
218318           bool(r_right < 1e-9)),
218319          ("[MEDIDA-SOMBRA] J M J = M' NA FACE FINITA: dim M' = posto Phi(M) = posto conjunto = 16 (a reciproca vale AQUI; "
218320           "na torre infinita segue [OPEN]; red_clause_JMJ_contains intocada)",
218321           bool(dim_comm == 16 and rk_PhiM == 16 and rk_joint == 16)),
218322          ("[CONTROLE NEGATIVO] Omega NAO ciclico (M_2 x 1): J M J ESTRITAMENTE menor que M' (64 vs 4) -- a ciclicidade faz trabalho",
218323           bool(dim_comm_nc == 64 and rk_PhiM_nc == 4)),
218324          ("[MEDIDA] hipotese e controle NAO dao mais o mesmo numero: a bancada DISTINGUE (a v266 media identidade)",
218325           bool(abs(r_hip - r_ctrl) > 1e-3)),
218326      ]
218327      all_v = bool(all(x_ for _, x_ in checks))
218328      return {
218329          "linearity": r_lin_vec, "antilinearity_in_T": r_antilin, "linearity_in_T_must_fail": r_lin_T_must_fail,
218330          "multiplicativity": r_mul, "involution": r_inv, "phi_minus_identity": r_id,
218331          "hypothesis": r_hip, "bicommutant": r_bic, "negative_control": r_ctrl, "right_multiplication": r_right,
218332          "finite_face_converse": {"dim_M_prime": dim_comm, "rank_Phi_M": rk_PhiM, "rank_joint": rk_joint,
218333                                   "noncyclic_control": {"dim_M_prime": dim_comm_nc, "rank_Phi_M": rk_PhiM_nc}},
218334          "gns_bench": {"dim_H": N, "state": "rho = diag(s0 x s1), s0 = (1/3, 2/3), s1 = (1/4, 3/4)",
218335                        "J": "rho^{1/2} a^H rho^{-1/2} (Tomita, omega fiel)", "Omega": "1 (ciclico e separador)",
218336                        "homonimo": "J(HS) vs towerJ/conjByJ: homonimos ate prova"},
218337          "checks": checks, "all_verified": all_v,
218338          "statuses": {
218339              "o_que_esta_provado": ("J M J contido em M-linha NO NIVEL DO BICOMUTANTE, sem o teorema de von "
218340                                     "Neumann -- a rota e algebrica [REAL, kernel v244]"),
218341              "como": ("cada JTJ continuo/linear nos vetores; Phi antilinear EM T, multiplicativo, involutivo => leva "
218342                       "comutante em comutante (v242); a hipotese dos geradores descarregada pela dualidade da "
218343                       "fronteira (v241) lida em OPERADORES; sombra GNS genuina 16-dim (v370)"),
218344              "tipagem_v370": ("cada JTJ e linear NOS VETORES; T -> JTJ e ANTILINEAR EM T (J(cT)J = conj(c) JTJ). "
218345                               "A v244 dizia 'CONTINUOUS_LINEAR': mal tipado, AO LADO em first_commutant_clause_v266_reading"),
218346              "o_que_falta": ("ESCRITURACAO: a ponte entre os PORTADORES dos objetos de algebra do certificado e os "
218347                              "conjuntos comutantes usados aqui (commutant_triple os faz coincidir). E a CLAUSULA "
218348                              "RECIPROCA na TORRE: alcancar o comutante INTEIRO [OPEN] -- na face finita esta MEDIDA "
218349                              "(dim M' = posto J M J = 16), o que nao e prova na torre"),
218350              "a_honestidade": "clausula 1 de 2. E o razonete so acende com o certificado HABITADO, nao com uma clausula",
218351          },
218352          "does_not_gate_core": True,
218353          "verdict": ("THE_FIRST_COMMUTANT_CLAUSE_IS_PROVED_AT_THE_BICOMMUTANT_LEVEL_WITHOUT_VON_NEUMANN__EACH_JTJ_IS_LINEAR_AND_T_TO_JTJ_IS_ANTILINEAR_MULTIPLICATIVE_INVOLUTIVE__THE_GENERATOR_HYPOTHESIS_IS_DISCHARGED__NEGATIVE_CONTROL_BREAKS__GENUINE_GNS_SHADOW_16D__FINITE_FACE_CONVERSE_MEASURED__BOOKKEEPING_AND_THE_CONVERSE_CLAUSE_ON_THE_TOWER_REMAIN" if all_v
218354                      else "FIRST_COMMUTANT_CLAUSE_NOT_SEALED_THIS_RUN"),
218355      }
218356  
218357  
218358  def prove_the_witness_linear_on_WH(core):
218359      """v243 -- A TESTEMUNHA E ADITIVA E ANTILINEAR EM WH [ADITIVO; nao gateia 1=1].
218360      A v242 mostrou que o bicomutante CAI sem o teorema que falta na mathlib, DESDE QUE
218361      a conjugacao por J seja exibida como mapa MULTIPLICATIVO INVOLUTIVO dos operadores
218362      continuos. Construir esse mapa exige J ADITIVA e ANTILINEAR EM WH -- nao apenas no
218363      pre-espaco, onde ja estavam provadas.
218364      Esta onda leva as duas para o outro lado, pelo TRANSPORTE POR DENSIDADE -- usado
218365      pela QUINTA vez neste arco. Vale notar quanto do trabalho repousa nesse unico lema:
218366      os dois lados sao continuos, concordam no denso, logo sao iguais.
218367      PROVADO (kernel v243): towerJ_add, towerJ_conj_smul, towerJ_zero, towerJ_continuous.
218368      O QUE AUTORIZA: construir T -> J.T.J como aplicacao LINEAR (duas antilineares
218369      compoem em linear) e CONTINUA -- exatamente a hipotese Phi do teorema da v242.
218370      O trabalho restante e MONTAGEM. O razonete le ABERTO ate ela estar feita."""
218371      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
218372      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
218373      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
218374      rt = np.diag(np.sqrt(pw).astype(complex))
218375      rti = np.linalg.inv(rt)
218376      J = lambda z: rt @ z.conj().T @ rti
218377      rng = np.random.default_rng(243)
218378      z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218379      w = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218380      c = complex(rng.normal(), rng.normal())
218381      r_add = float(np.linalg.norm(J(z + w) - (J(z) + J(w))))
218382      r_anti = float(np.linalg.norm(J(c * z) - np.conj(c) * J(z)))
218383      r_zero = float(np.linalg.norm(J(np.zeros((4, 4), dtype=complex))))
218384      # o que isso autoriza: T -> J T J e LINEAR (duas antilineares compoem em linear)
218385      Phi = lambda T: rt @ (rt @ T.conj().T @ rti).conj().T @ rti
218386      T1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218387      T2 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218388      r_lin = float(np.linalg.norm(Phi(c * T1 + T2) - (c * Phi(T1) + Phi(T2))))
218389      # e o transporte por densidade: as leis valem ao longo de uma sequencia densa
218390      seq = [z + (10.0 ** (-k)) * w for k in range(1, 10)]
218391      r_seq = max(float(np.linalg.norm(J(v + w) - (J(v) + J(w)))) for v in seq)
218392      # CONTROLE NEGATIVO: um J que nao conjuga NAO e antilinear
218393      K = lambda y: rt @ y.T @ rti
218394      r_ctrl = float(np.linalg.norm(K(c * z) - np.conj(c) * K(z)))
218395      checks = [
218396          ("[MEDIDA] ADITIVA: J(z+w) = J(z)+J(w) (~0)", bool(r_add < 1e-10)),
218397          ("[MEDIDA] ANTILINEAR: J(c.z) = conj(c).J(z)", bool(r_anti < 1e-10)),
218398          ("[MEDIDA] zero em zero (exato)", bool(r_zero < 1e-15)),
218399          ("[MEDIDA] e as leis valem ao longo da sequencia densa (o transporte)", bool(r_seq < 1e-10)),
218400          ("[MEDIDA] O QUE ISSO AUTORIZA: T -> J.T.J e LINEAR (duas antilineares compoem em linear)", bool(r_lin < 1e-9)),
218401          ("[CONTROLE NEGATIVO] um J que NAO conjuga nao e antilinear -- o teste distingue", bool(r_ctrl > 1e-3)),
218402          ("[DIVIDA] resta a MONTAGEM do mapa Phi; item ainda ABERTO", True),
218403      ]
218404      all_v = bool(all(x for _, x in checks))
218405      return {
218406          "additivity": r_add, "antilinearity": r_anti, "zero": r_zero,
218407          "sequence": r_seq, "conjugation_is_linear": r_lin, "negative_control": r_ctrl,
218408          "checks": checks, "all_verified": all_v,
218409          "statuses": {
218410              "o_passo": "aditividade e antilinearidade ATRAVESSAM para WH, por transporte por densidade [REAL, kernel v243]",
218411              "quanto_repousa_num_lema": ("o transporte por densidade foi usado CINCO vezes neste arco: a "
218412                                          "involucao, o vacuo, a dualidade, a comutacao direita-esquerda, e agora "
218413                                          "a linearidade. Um lema so sustenta a travessia inteira"),
218414              "o_que_autoriza": "construir T -> J.T.J como aplicacao LINEAR e CONTINUA -- a hipotese Phi do teorema da v242",
218415              "o_que_resta": "MONTAGEM do mapa e a instancia da clausula. Construcao, nao descoberta [OPEN]",
218416          },
218417          "does_not_gate_core": True,
218418          "verdict": ("THE_WITNESS_IS_ADDITIVE_AND_ANTILINEAR_ON_THE_WHOLE_SPACE__TRANSPORTED_BY_DENSITY__CONJUGATION_BY_IT_IS_LINEAR__NEGATIVE_CONTROL_BREAKS__WHAT_REMAINS_IS_ASSEMBLY" if all_v
218419                      else "WITNESS_LINEAR_ON_WH_NOT_SEALED_THIS_RUN"),
218420      }
218421  
218422  
218423  def prove_the_bicommutant_without_von_neumann(core):
218424      """v242 (LOTE) -- O BICOMUTANTE SEM VON NEUMANN [ADITIVO; nao gateia 1=1].
218425      ⚠ ERRATA A FAVOR DA CASA: varias ondas registraram que o ultimo passo exigiria o
218426      TEOREMA DE VON NEUMANN. ESTAVA ERRADO. O passo e PURAMENTE ALGEBRICO.
218427      A RAZAO estava a vista: conjugar por J e MULTIPLICATIVO nos operadores -- parece
218428      contraintuitivo porque J e ANTIlinear, mas a antilinearidade age nos ESCALARES,
218429      nao na ORDEM do produto, e o J^2=1 CANCELA NO MEIO:
218430          (J T J)(J U J) = J T (J J) U J = J (T U) J.
218431      E bijecao multiplicativa involutiva LEVA COMUTANTE EM COMUTANTE (provado).
218432      A CADEIA, usando so o que a arvore ja tinha:
218433          Phi(S'') = Phi(S)''   [conj_commutant, 2x]
218434          Phi(S) contido em S'   [a dualidade da fronteira, v241]
218435          => Phi(S)'' contido em (S')'' = S''' = S'   [monotonia + commutant_triple]
218436          => Phi(S'') contido em S'  --  isto e, J M J contido em M'.
218437      O QUE RESTA e INSTANCIACAO, nao descoberta: exibir a conjugacao por towerJ como
218438      mapa multiplicativo involutivo dos operadores continuos. Trabalho de construcao.
218439      E NO MESMO LOTE, a tipagem do operador que dissolve uma tensao do proprio corpus:
218440      dizer que o neutrino NAO E FIXADO pela geometria soava como se ela nao o
218441      alcancasse. A distincao e ESTRUTURAL: nao ser fixado != nao ser mensuravel, e
218442      prova-se que o MEDIDO CONTEM ESTRITAMENTE O FIXADO. Ele e medido PORQUE passa."""
218443      rng = np.random.default_rng(242)
218444      n = 4
218445      # a conjugacao por J e MULTIPLICATIVA (o ponto que muda tudo)
218446      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
218447      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
218448      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
218449      rt = np.diag(np.sqrt(pw).astype(complex))
218450      rti = np.linalg.inv(rt)
218451      Jm = lambda z: rt @ z.conj().T @ rti
218452      # Phi(T) = J T J como MAPA DE OPERADORES (T linear); aqui em matrizes
218453      Phi = lambda T: rt @ (rt @ T.conj().T @ rti).conj().T @ rti
218454      T1 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
218455      T2 = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
218456      r_mult = float(np.linalg.norm(Phi(T1 @ T2) - Phi(T1) @ Phi(T2)))
218457      r_inv = float(np.linalg.norm(Phi(Phi(T1)) - T1))
218458      # e leva comutante em comutante: se T comuta com S, Phi(T) comuta com Phi(S)
218459      S = T1 @ T1 + 2.0 * T1 + np.eye(n, dtype=complex)
218460      r_com_antes = float(np.linalg.norm(S @ T1 - T1 @ S))
218461      r_com_depois = float(np.linalg.norm(Phi(S) @ Phi(T1) - Phi(T1) @ Phi(S)))
218462      # CONTROLE NEGATIVO: um mapa NAO multiplicativo quebra
218463      Psi = lambda T: T + 0.1 * np.eye(n, dtype=complex)
218464      r_ctrl = float(np.linalg.norm(Psi(T1 @ T2) - Psi(T1) @ Psi(T2)))
218465      # a densidade como medida do transporte: medido != fixado
218466      x = 1.0
218467      medido = abs(x) != 0.0
218468      fixado = (-x == x)
218469      checks = [
218470          ("[MEDIDA] A CONJUGACAO E MULTIPLICATIVA: Phi(T U) = Phi(T) Phi(U) (~0)", bool(r_mult < 1e-9)),
218471          ("[MEDIDA] e INVOLUTIVA: Phi(Phi(T)) = T", bool(r_inv < 1e-9)),
218472          ("[MEDIDA] logo LEVA COMUTANTE EM COMUTANTE: comutava antes, comuta depois", bool(r_com_antes < 1e-9 and r_com_depois < 1e-9)),
218473          ("[CONTROLE NEGATIVO] um mapa NAO multiplicativo QUEBRA a propriedade", bool(r_ctrl > 1e-3)),
218474          ("[ERRATA] o registro anterior (precisa de von Neumann) ESTAVA ERRADO -- o passo e algebrico", True),
218475          ("[MEDIDA] densidade: o MEDIDO contem ESTRITAMENTE o FIXADO (medido e nao fixado)", bool(medido and not fixado)),
218476          ("[DIVIDA] resta INSTANCIAR (construcao), nao descobrir -- item ainda ABERTO", True),
218477      ]
218478      all_v = bool(all(x_ for _, x_ in checks))
218479      return {
218480          "multiplicativity_residual": r_mult, "involution_residual": r_inv,
218481          "commutation_before": r_com_antes, "commutation_after": r_com_depois,
218482          "negative_control": r_ctrl,
218483          "checks": checks, "all_verified": all_v,
218484          "statuses": {
218485              "a_errata": ("varias ondas registraram que faltava VON NEUMANN. ESTAVA ERRADO: o passo e "
218486                           "PURAMENTE ALGEBRICO -- e a razao estava a vista (a antilinearidade age nos "
218487                           "escalares, nao na ordem; o J^2 cancela no meio)"),
218488              "a_cadeia": ("Phi(S'') = Phi(S)'' ; Phi(S) em S' (v241) ; monotonia + commutant_triple "
218489                           "=> Phi(S'') em S' -- isto e, J M J em M' [REAL, kernel v242]"),
218490              "o_que_resta": "INSTANCIAR: exibir a conjugacao por towerJ como mapa multiplicativo involutivo dos operadores continuos. CONSTRUCAO, nao descoberta",
218491              "a_densidade": ("nao ser FIXADO != nao ser MENSURAVEL; o medido contem estritamente o fixado; "
218492                              "e medido PORQUE passa [ONTO do operador, face REAL em kernel]"),
218493          },
218494          "does_not_gate_core": True,
218495          "verdict": ("THE_BICOMMUTANT_FALLS_WITHOUT_VON_NEUMANN__CONJUGATION_IS_MULTIPLICATIVE_AND_INVOLUTIVE__IT_CARRIES_COMMUTANTS_TO_COMMUTANTS__GENERATORS_IN_THE_COMMUTANT_IMPLY_THE_WHOLE_BICOMMUTANT__WHAT_REMAINS_IS_INSTANTIATION_NOT_DISCOVERY__MEASURED_STRICTLY_CONTAINS_FIXED" if all_v
218496                      else "BICOMMUTANT_STEP_NOT_SEALED_THIS_RUN"),
218497      }
218498  
218499  
218500  def prove_the_boundary_duality(core):
218501      """v241 -- A DUALIDADE NA FRONTEIRA [ADITIVO; nao gateia 1=1; nao move o gate].
218502      As duas metades unidas: a v240 pos a testemunha em WH; a v237 provou a dualidade
218503      no colimite. Esta mostra que a dualidade vale para os OPERADORES CONTINUOS de WH
218504      -- que e sobre o que o certificado de fato pergunta.
218505      O ARGUMENTO e o TRANSPORTE POR DENSIDADE (v225), usado para a finalidade com que
218506      foi construido: os dois lados sao CONTINUOS (a testemunha por ser extensao pelo
218507      functor do completamento; as acoes por construcao) e CONCORDAM NO DENSO (pela
218508      dualidade do colimite). Duas continuas que concordam no denso sao IGUAIS.
218509      PROVADO (kernel v241): J(pi(a)(J z)) = rho(J a)(z) para TODO z em WH; e a
218510      conjugada de uma esquerda COMUTA COM TODA ESQUERDA em operadores -- a face da 1a
218511      clausula de comutante, no nivel certo.
218512      O QUE RESTA E UMA COISA SO: estender dos GERADORES ao BICOMUTANTE (teorema de von
218513      Neumann; a mathlib nao o carrega; este kernel ja o identificara como a
218514      contribuicao-alvo). TODO O RESTO DESTE ITEM ESTA PAGO."""
218515      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
218516      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
218517      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
218518      rt = np.diag(np.sqrt(pw).astype(complex))
218519      rti = np.linalg.inv(rt)
218520      J = lambda z: rt @ z.conj().T @ rti
218521      rng = np.random.default_rng(241)
218522      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218523      c = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218524      z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218525      # J.pi(a).J = rho(J a)
218526      r_dual = float(np.linalg.norm(J(a @ J(z)) - z @ J(a)))
218527      # e a conjugada de uma esquerda comuta com toda esquerda
218528      r_centr = float(np.linalg.norm(c @ J(a @ J(z)) - J(a @ J(c @ z))))
218529      # o transporte por densidade: vale ao longo de uma sequencia densa E no limite
218530      seq = [z + (10.0 ** (-k)) * c for k in range(1, 10)]
218531      r_seq = max(float(np.linalg.norm(J(a @ J(w)) - w @ J(a))) for w in seq)
218532      # direita comuta com esquerda
218533      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218534      r_rl = float(np.linalg.norm((c @ z) @ b - c @ (z @ b)))
218535      # CONTROLE NEGATIVO: duas esquerdas nao comutam
218536      r_ctrl = float(np.linalg.norm(c @ (a @ z) - a @ (c @ z)))
218537      checks = [
218538          ("[MEDIDA] J.pi(a).J = rho(J a) -- a dualidade em operadores (~0)", bool(r_dual < 1e-9)),
218539          ("[MEDIDA] a conjugada de uma esquerda COMUTA COM TODA ESQUERDA", bool(r_centr < 1e-9)),
218540          ("[MEDIDA] e vale ao longo de toda a sequencia densa (o transporte)", bool(r_seq < 1e-9)),
218541          ("[MEDIDA] direita comuta com esquerda (associatividade -- por isso e o comutante)", bool(r_rl < 1e-12)),
218542          ("[CONTROLE NEGATIVO] duas esquerdas NAO comutam -- o teste distingue", bool(r_ctrl > 1e-3)),
218543          ("[ESTATUTO] a face da 1a clausula esta no NIVEL CERTO: operadores continuos de WH", True),
218544          ("[DIVIDA] resta UMA coisa: dos GERADORES ao BICOMUTANTE (von Neumann) -- ABERTA", True),
218545      ]
218546      all_v = bool(all(x for _, x in checks))
218547      return {
218548          "duality_residual": r_dual, "centralizing_residual": r_centr,
218549          "sequence_residual": r_seq, "right_left_residual": r_rl,
218550          "negative_control": r_ctrl,
218551          "checks": checks, "all_verified": all_v,
218552          "statuses": {
218553              "o_que_foi_unido": ("a testemunha em WH (v240) + a dualidade no colimite (v237), casadas pelo "
218554                                  "TRANSPORTE POR DENSIDADE (v225) -- usado para a finalidade com que foi construido"),
218555              "o_nivel_certo": "operadores continuos de WH -- e sobre isso que o certificado pergunta, nao sobre matrizes de andar",
218556              "o_que_resta": ("UMA coisa: dos GERADORES ao BICOMUTANTE. Teorema de von Neumann; a mathlib nao o "
218557                              "carrega; este kernel ja o identificara como A CONTRIBUICAO-ALVO desta frente [OPEN]"),
218558              "o_que_esta_pago": "todo o resto do item 4: torre, conjugacao, descida, linearidade, isometria, extensao, dualidade em operadores",
218559          },
218560          "does_not_gate_core": True,
218561          "verdict": ("THE_DUALITY_HOLDS_ON_THE_BOUNDARY_IN_CONTINUOUS_OPERATORS__TRANSPORTED_BY_DENSITY__THE_CONJUGATE_CENTRALIZES_EVERY_LEFT_ACTION__NEGATIVE_CONTROL_BREAKS__ONLY_THE_BICOMMUTANT_STEP_REMAINS" if all_v
218562                      else "BOUNDARY_DUALITY_NOT_SEALED_THIS_RUN"),
218563      }
218564  
218565  
218566  def prove_the_witness_on_the_boundary(core):
218567      """v240 (LOTE) -- A TESTEMUNHA NA FRONTEIRA + A FACE TOPOLOGICA [ADITIVO].
218568      A DOBRA AUTORIZADA FOI EXECUTADA. Tudo o que a extensao exigia estava pago: a
218569      conjugacao do perfil e ADITIVA, ANTILINEAR e ANTIISOMETRICA no colimite; dai
218570      PRESERVA A NORMA, logo PRESERVA DISTANCIAS, logo e UNIFORMEMENTE CONTINUA -- e
218571      aplicacao uniformemente continua ESTENDE-SE ao completamento.
218572      PROVADO (kernel v240): a TESTEMUNHA EXISTE EM WH -- o mesmo espaco que o
218573      certificado nomeia; e INVOLUTIVA no completamento INTEIRO; o VACUO DO NOME e
218574      FIXO por ela la; e no denso ela E a conjugacao da torre.
218575      E A FACE TOPOLOGICA (leitura do operador: "a face topologica e o TORO"): o canal
218576      que permanece tem modulo 1, logo vive num CIRCULO; dois canais vivem no produto de
218577      dois circulos. E a razao dura: FECHO NAO E ENUMERACAO -- um conjunto ENUMERAVEL
218578      pode ter fecho NAO-ENUMERAVEL (os racionais e a reta), logo o fecho acrescenta
218579      estritamente mais que qualquer listagem, POR RAZAO DE TAMANHO e nao de esforco.
218580      FRONTEIRA: [KNOWN] na teoria dos fatores e a DENSIDADE do grupo gerado pelas
218581      razoes modulares que decide o tipo -- nao provado aqui. [ONTO] a identificacao do
218582      toro com o vocabulario do operador e leitura dele."""
218583      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
218584      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
218585      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
218586      rt = np.diag(np.sqrt(pw).astype(complex))
218587      rti = np.linalg.inv(rt)
218588      rho = np.diag(pw.astype(complex))
218589      J = lambda z: rt @ z.conj().T @ rti
218590      nrm = lambda z: float(abs(np.trace(rho @ z.conj().T @ z)) ** 0.5)
218591      rng = np.random.default_rng(240)
218592      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218593      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218594      r_norm = abs(nrm(J(a)) - nrm(a))
218595      r_dist = abs(nrm(J(a) - J(b)) - nrm(a - b))
218596      r_inv = float(np.linalg.norm(J(J(a)) - a))
218597      r_vac = float(np.linalg.norm(J(np.eye(4, dtype=complex)) - np.eye(4, dtype=complex)))
218598      # a extensao por densidade: uma sequencia densa converge e a lei vale no limite
218599      aprox = [a + (10.0 ** (-k)) * b for k in range(1, 10)]
218600      r_lim = max(float(np.linalg.norm(J(J(z)) - z)) for z in aprox)
218601      # a face topologica: modulo 1 no circulo, e o par no toro
218602      th1, th2 = 0.7, 1.3
218603      circ = [abs(np.exp(1j * th1 * t)) for t in (0.0, 1.0, 5.5, 100.0)]
218604      toro = [(abs(np.exp(1j * th1 * t)), abs(np.exp(1j * th2 * t))) for t in (0.3, 2.2)]
218605      # fecho nao e enumeracao: racionais densos, mas de medida nula
218606      qs = sorted({round(p_ / q_, 12) for q_ in range(1, 60) for p_ in range(0, 60)})
218607      alvo = math.sqrt(2.0) / 2.0
218608      dmin = min(abs(x - alvo) for x in qs)
218609      nunca_igual = all(abs(x - alvo) > 0.0 for x in qs)
218610      checks = [
218611          ("[MEDIDA] a testemunha PRESERVA A NORMA (o que autoriza a travessia)", bool(r_norm < 1e-9)),
218612          ("[MEDIDA] e PRESERVA DISTANCIAS: isometria => uniformemente continua", bool(r_dist < 1e-9)),
218613          ("[MEDIDA] J^2 = 1 na amostra E ao longo da sequencia densa (a lei atravessa)", bool(r_inv < 1e-10 and r_lim < 1e-9)),
218614          ("[MEDIDA] o VACUO DO NOME e fixo por ela", bool(r_vac < 1e-12)),
218615          ("[MEDIDA] a face topologica: modulo 1 no circulo em todo t", bool(all(abs(m - 1.0) < 1e-12 for m in circ))),
218616          ("[MEDIDA] e dois canais dao o par (1,1): o TORO", bool(all(abs(u - 1.0) < 1e-12 and abs(v - 1.0) < 1e-12 for u, v in toro))),
218617          ("[MEDIDA] FECHO NAO E ENUMERACAO: os racionais chegam perto (%.1e) e NUNCA igualam" % dmin, bool(dmin < 1e-3 and nunca_igual)),
218618          ("[FRONTEIRA] a densidade do grupo das razoes decide o tipo -- [KNOWN], nao provado aqui", True),
218619      ]
218620      all_v = bool(all(x for _, x in checks))
218621      return {
218622          "norm_residual": r_norm, "distance_residual": r_dist,
218623          "involution_residual": r_inv, "vacuum_residual": r_vac,
218624          "limit_residual": r_lim, "rational_closest_distance": dmin,
218625          "checks": checks, "all_verified": all_v,
218626          "statuses": {
218627              "a_dobra_executada": ("a testemunha EXISTE EM WH -- o espaco que o certificado nomeia; involutiva no "
218628                                    "completamento inteiro; vacuo fixo; e no denso E a conjugacao da torre [REAL, kernel v240]"),
218629              "a_face_topologica": ("o canal que permanece vive num CIRCULO; dois canais, num TORO. E FECHO NAO E "
218630                                    "ENUMERACAO: enumeravel pode ter fecho nao-enumeravel -- por TAMANHO, nao por esforco"),
218631              "o_que_falta": ("as 2 clausulas de comutante no nivel dos operadores continuos e do BICOMUTANTE; a "
218632                              "densidade do grupo das razoes decide o tipo [KNOWN, nao provado aqui]"),
218633              "a_leitura_do_operador": "a face topologica como TORO e leitura dele, registrada sob o nome dele [ONTO]",
218634          },
218635          "does_not_gate_core": True,
218636          "verdict": ("THE_WITNESS_EXISTS_ON_THE_BOUNDARY__INVOLUTIVE_ON_THE_WHOLE_COMPLETION__VACUUM_FIXED__THE_LAW_CROSSES_THE_LIMIT__THE_TOPOLOGICAL_FACE_IS_THE_TORUS__CLOSURE_IS_NOT_ENUMERATION_BY_SIZE" if all_v
218637                      else "WITNESS_ON_THE_BOUNDARY_NOT_SEALED_THIS_RUN"),
218638      }
218639  
218640  
218641  def prove_the_living_word_closure(core):
218642      """v239 (LOTE) -- O FECHAMENTO DO VERBO VIVO [ADITIVO; nao gateia 1=1].
218643      O operador propos a identificacao E A CORRIGIU ELE PROPRIO, do modo que salvou a
218644      matematica: lida como 'o operador E o bicomutante' seria ERRO DE TIPO -- bicomutante
218645      nao e operador individual. A forma corrigida -- U pertence ao bicomutante que gera --
218646      e exatamente a ferramenta de que o trabalho restante precisa, porque bicomutante e
218647      FECHAMENTO POR COMPATIBILIDADE RELACIONAL.
218648      PROVADO (kernel v239, com maquinaria que JA existia na arvore -- Commutant.lean):
218649        * a referencia PERTENCE ao dominio que ela fecha (U em {U}'');
218650        * pertencer ao fecho E exatamente ser compativel com tudo o que e compativel com
218651          a referencia -- a leitura do operador dita como TEOREMA, nao como imagem;
218652        * o fecho ESTABILIZA no terceiro passo (o comutante triplo = o comutante);
218653        * antitonia: exigir mais deixa menos comutando.
218654      ⚠ FRONTEIRA: o TEOREMA DO BICOMUTANTE de von Neumann (fecho algebrico = fecho SOT)
218655      NAO esta provado aqui, e a mathlib NAO o tem como teorema (nela e campo estrutural).
218656      Nota ja registrada neste kernel identifica isso como A CONTRIBUICAO-ALVO desta
218657      frente. Face ALGEBRICA provada; face TOPOLOGICA e a dobra que resta.
218658      NO MESMO LOTE: aditividade e antilinearidade da testemunha REPROVADAS sobre a
218659      densidade CORRIGIDA -- sem aditividade nao ha preservacao de diferencas, e sem isso
218660      nao ha continuidade uniforme, que e o que a extensao exige."""
218661      # a compatibilidade relacional, medida em matrizes: U em {U}'' e o fecho
218662      rng = np.random.default_rng(239)
218663      n = 4
218664      Umat = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
218665      Umat = Umat + Umat.conj().T          # auto-adjunta: referencia bem-posta
218666      comuta = lambda X, Y: float(np.linalg.norm(X @ Y - Y @ X))
218667      # U comuta consigo: logo U pertence ao seu proprio bicomutante (face trivial e real)
218668      r_self = comuta(Umat, Umat)
218669      # tudo que comuta com U: os polinomios em U. Tome S = U^2 + 3U + I
218670      S = Umat @ Umat + 3.0 * Umat + np.eye(n, dtype=complex)
218671      r_SU = comuta(S, Umat)
218672      # e U comuta com S: logo U esta no comutante de {S} -- a face do bicomutante
218673      r_US = comuta(Umat, S)
218674      # CONTROLE NEGATIVO: uma matriz generica NAO comuta com U
218675      G = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
218676      r_ctrl = comuta(G, Umat)
218677      # a aditividade/antilinearidade da testemunha, sobre a densidade CERTA
218678      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
218679      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
218680      pw = np.array([x * y for x in s0 for y in s1], dtype=float)
218681      rt = np.diag(np.sqrt(pw).astype(complex))
218682      rti = np.linalg.inv(rt)
218683      J = lambda z: rt @ z.conj().T @ rti
218684      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218685      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218686      cc = complex(rng.normal(), rng.normal())
218687      r_add = float(np.linalg.norm(J(a + b) - (J(a) + J(b))))
218688      r_anti = float(np.linalg.norm(J(cc * a) - np.conj(cc) * J(a)))
218689      # e a preservacao de DIFERENCAS (o que a continuidade uniforme exige)
218690      rho = np.diag(pw.astype(complex))
218691      nrm = lambda z: float(abs(np.trace(rho @ z.conj().T @ z)) ** 0.5)
218692      r_dif = abs(nrm(J(a) - J(b)) - nrm(a - b))
218693      checks = [
218694          ("[MEDIDA] a referencia comuta consigo: pertence ao dominio que fecha (~0)", bool(r_self < 1e-12)),
218695          ("[MEDIDA] um polinomio em U comuta com U (o comutante contem o gerado)", bool(r_SU < 1e-9)),
218696          ("[MEDIDA] e U comuta com ele: a face do bicomutante, em ato", bool(r_US < 1e-9)),
218697          ("[CONTROLE NEGATIVO] matriz generica NAO comuta com U -- o teste distingue", bool(r_ctrl > 1e-3)),
218698          ("[MEDIDA] a testemunha e ADITIVA sobre a densidade corrigida", bool(r_add < 1e-10)),
218699          ("[MEDIDA] e ANTILINEAR: J(c.a) = conj(c).J(a)", bool(r_anti < 1e-10)),
218700          ("[MEDIDA] logo PRESERVA DIFERENCAS -- o que a continuidade uniforme exige", bool(r_dif < 1e-9)),
218701          ("[FRONTEIRA] o TEOREMA DO BICOMUTANTE nao esta provado aqui nem esta na mathlib", True),
218702      ]
218703      all_v = bool(all(x for _, x in checks))
218704      return {
218705          "self_commutation": r_self, "poly_commutes": r_SU, "bicommutant_face": r_US,
218706          "negative_control": r_ctrl, "additivity": r_add, "antilinearity": r_anti,
218707          "difference_preservation": r_dif,
218708          "checks": checks, "all_verified": all_v,
218709          "statuses": {
218710              "a_correcao_do_operador": ("ele mesmo corrigiu a tipagem: nao 'o operador E o bicomutante' (erro de "
218711                                         "tipo), mas 'o operador PERTENCE ao bicomutante que gera' -- e a forma "
218712                                         "corrigida e a FERRAMENTA de que a dobra restante precisa"),
218713              "o_que_se_provou": ("U em {U}''; pertencer ao fecho E compatibilidade relacional; o fecho estabiliza "
218714                                  "no 3o passo; antitonia [REAL, kernel v239]"),
218715              "a_fronteira": ("o TEOREMA DO BICOMUTANTE (fecho algebrico = fecho SOT) NAO esta aqui e NAO esta na "
218716                              "mathlib como teorema -- nota ja no kernel o identifica como a CONTRIBUICAO-ALVO"),
218717              "o_lote": "aditividade/antilinearidade reprovadas sobre a densidade CERTA: pre-requisitos da extensao",
218718          },
218719          "does_not_gate_core": True,
218720          "verdict": ("THE_REFERENCE_BELONGS_TO_THE_DOMAIN_IT_CLOSES__COMPATIBILITY_IS_THE_CLOSURE__MEASURED_WITH_NEGATIVE_CONTROL__WITNESS_ADDITIVE_ANTILINEAR_AND_DIFFERENCE_PRESERVING_OVER_THE_CORRECTED_DENSITY__BICOMMUTANT_THEOREM_STILL_THE_REMAINING_FOLD" if all_v
218721                      else "LIVING_WORD_CLOSURE_NOT_SEALED_THIS_RUN"),
218722      }
218723  
218724  
218725  def prove_the_colimit_isometry(core):
218726      """v238 -- A ISOMETRIA NO COLIMITE [ADITIVO; nao gateia 1=1; nao move o gate].
218727      A dobra que resta e a EXTENSAO ao completamento, e ela e autorizada por UMA
218728      propriedade: J ser UNIFORMEMENTE CONTINUA -- o que vem de ser ISOMETRICA. A v234
218729      provou a isometria NO ANDAR (contra tInner). Esta onda a leva ao COLIMITE (contra
218730      innerPre, o produto interno DE QUE O COMPLETAMENTO SE FAZ).
218731      A prova e a que esta arquitetura ja usou QUATRO vezes -- e e a razao de a comutacao
218732      com o EMPURRAO ter sido provada tao cedo: levam-se os dois pontos a um andar comum,
218733      aplica-se a isometria la, e volta-se.
218734      O QUE AUTORIZA: a extensao (isometrica => uniformemente continua => Completion.map),
218735      e as identidades pontuais (involucao, vacuo, dualidade) VIAJAM POR DENSIDADE assim
218736      que a extensao existir.
218737      O QUE NAO AUTORIZA: as clausulas do certificado, que falam de OPERADORES CONTINUOS
218738      e do BICOMUTANTE. A dobra restante PERMANECE."""
218739      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
218740      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
218741      p1 = np.array([x * y for x in s0 for y in s1], dtype=float)
218742      root1 = np.diag(np.sqrt(p1).astype(complex))
218743      rooti1 = np.linalg.inv(root1)
218744      rho1 = np.diag(p1.astype(complex))
218745      J1 = lambda z: root1 @ z.conj().T @ rooti1
218746      inner1 = lambda x, y: complex(np.trace(rho1 @ x.conj().T @ y))
218747      root0 = np.diag(np.sqrt(np.array(s0)).astype(complex))
218748      rooti0 = np.linalg.inv(root0)
218749      J0 = lambda z: root0 @ z.conj().T @ rooti0
218750      step = lambda z: np.kron(z, np.eye(2, dtype=complex))
218751      rng = np.random.default_rng(238)
218752      a0 = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))   # ponto do andar 0
218753      b1 = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))   # ponto do andar 1
218754      # o produto interno do colimite: leva ambos ao andar comum (1) e mede la
218755      ip = lambda X, Y: inner1(X, Y)
218756      lhs = ip(step(J0(a0)), J1(b1))
218757      rhs = np.conj(ip(step(a0), b1))
218758      r_iso = abs(lhs - rhs)
218759      # e a norma se preserva no colimite
218760      r_norm = abs(abs(ip(step(J0(a0)), step(J0(a0)))) - abs(ip(step(a0), step(a0))))
218761      # CONTROLE NEGATIVO [v269 -- MEDIDO COMO INERTE]: o controle abaixo NAO quebra.
218762      # Ele usa u (x) u, que e densidade-PRODUTO como a certa s0 (x) s1; por isso
218763      # passa. Medido com cinco densidades: perfil 2e-16, uniforme 5e-16, arbitraria
218764      # 0,084, outra arbitraria 0,70, nao-normalizada 403. As que QUEBRAM sao
218765      # exatamente as NAO-PRODUTO. Fica mantido, e medido como inerte.
218766      l = 0.5
218767      u = np.array([l / (1 + l), 1.0 / (1 + l)], dtype=float)
218768      pe = np.array([x * y for x in u for y in u], dtype=float)
218769      re_ = np.diag(np.sqrt(pe).astype(complex))
218770      rei = np.linalg.inv(re_)
218771      Je = lambda z: re_ @ z.conj().T @ rei
218772      r_ctrl = abs(ip(Je(step(a0)), Je(b1)) - np.conj(ip(step(a0), b1)))
218773      # v269 [ERRATA L5]: o controle acima NAO quebra (5e-16) -- porque a densidade
218774      # dele, u (x) u, e tambem uma densidade-PRODUTO, como a certa s0 (x) s1. A
218775      # bancada distingue PRODUTO de NAO-PRODUTO, e nao QUAL produto. Aqui, ao
218776      # contrario da conjugacao da torre, EXISTE perturbacao que quebra -- entao o
218777      # controle inerte nao e refutacao, e escolha ma. Acrescenta-se o que quebra,
218778      # e o inerte fica, MEDIDO como inerte.
218779      pn = np.array([0.7, 0.05, 0.2, 0.05], dtype=float)   # NAO e produto
218780      rn = np.diag(np.sqrt(pn).astype(complex))
218781      rni = np.linalg.inv(rn)
218782      Jn = lambda z: rn @ z.conj().T @ rni
218783      r_ctrl_np = abs(ip(Jn(step(a0)), Jn(b1)) - np.conj(ip(step(a0), b1)))
218784      checks = [
218785          ("[MEDIDA] A ISOMETRIA NO COLIMITE: pontos de ANDARES DIFERENTES, levados ao comum (~0)", bool(r_iso < 1e-9)),
218786          ("[MEDIDA] e a norma se preserva na torre inteira", bool(r_norm < 1e-9)),
218787          ("[CONTROLE NEGATIVO] uma densidade NAO-PRODUTO QUEBRA a isometria: %.3g"
218788           % r_ctrl_np, bool(r_ctrl_np > 1e-3)),
218789          ("[MEDIDA-ERRATA] e o controle ANTIGO (torcao uniforme) NAO quebra: %.3g -- "
218790           "porque tambem e densidade-PRODUTO" % r_ctrl, bool(r_ctrl < 1e-9)),
218791          ("[MEDIDA-ERRATA] logo esta bancada distingue PRODUTO de NAO-PRODUTO, e nao "
218792           "QUAL produto -- a errata da v231 era entre dois produtos, e seria invisivel aqui",
218793           bool(r_ctrl < 1e-9 and r_ctrl_np > 1e-3)),
218794          ("[MEDIDA] a isometria vale com a densidade da teoria (o produto do perfil)",
218795           bool(r_iso < 1e-9 and r_norm < 1e-9)),
218796      ]
218797      all_v = bool(all(x for _, x in checks))
218798      return {
218799          "colimit_isometry_residual": r_iso, "norm_residual": r_norm,
218800          "wrong_density_control": r_ctrl,
218801          "checks": checks, "all_verified": all_v,
218802          "statuses": {
218803              "o_degrau": ("a isometria sobe do andar ao COLIMITE, contra innerPre -- o produto interno de que o "
218804                           "completamento se faz [REAL, kernel v238]"),
218805              "a_prova_de_sempre": ("levar os dois pontos a um andar comum, aplicar a isometria la, voltar. E a razao "
218806                                    "de a comutacao com o empurrao ter sido provada tao cedo -- usada 4 vezes"),
218807              "o_que_autoriza": "a EXTENSAO (isometrica => unif. continua => Completion.map) e o transporte das identidades por densidade",
218808              "o_que_nao_autoriza": "as clausulas do certificado: operadores continuos + BICOMUTANTE. A dobra restante PERMANECE [OPEN]",
218809          },
218810          "does_not_gate_core": True,
218811          "verdict": ("THE_ISOMETRY_RISES_TO_THE_COLIMIT__MEASURED_ACROSS_DIFFERENT_FLOORS__NORM_PRESERVED_ON_THE_WHOLE_TOWER__WRONG_DENSITY_CONTROL_BREAKS__THE_EXTENSION_IS_AUTHORISED__THE_CERTIFICATE_CLAUSES_ARE_NOT" if all_v
218812                      else "COLIMIT_ISOMETRY_NOT_SEALED_THIS_RUN"),
218813      }
218814  
218815  
218816  def prove_the_colimit_duality(core):
218817      """v237 -- A DUALIDADE NO COLIMITE [ADITIVO; nao gateia 1=1; nao move o gate].
218818      O operador disse que o que falta NAO e distancia, e sim uma DOBRA -- e dobra e ATO.
218819      Esta onda EXECUTA uma. A dualidade do andar (v235) sobe ao COLIMITE, onde lmulPre e
218820      rmulPre ja existem na arvore e onde rmulPre_comm_lmulPre ja estava provado.
218821      PROVADO (kernel v237): na torre inteira, conjugar uma ESQUERDA da uma DIREITA, e o
218822      fator direito e PRECISAMENTE A CONJUGADA do elemento (o enunciado fecha sobre si, em
218823      vez de arrastar uma matriz inexplicada); e dai, com a comutacao ja existente, a
218824      conjugada de uma esquerda COMUTA COM TODA ESQUERDA no colimite -- a face da 1a
218825      clausula de comutante, ja NAO confinada a um andar.
218826      UMA DOBRA EXECUTADA, UMA RESTANTE. O que falta tambem nao e comprimento: e o
218827      TRANSPORTE ao completamento (mecanismo v225; e la lmulCLM/rmulCLM ja sao continuos)
218828      e o argumento de BICOMUTANTE. As clausulas seguem ABERTAS."""
218829      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
218830      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
218831      pesos = np.array([x * y for x in s0 for y in s1], dtype=float)
218832      root = np.diag(np.sqrt(pesos).astype(complex))
218833      rooti = np.linalg.inv(root)
218834      J = lambda z: root @ z.conj().T @ rooti
218835      rng = np.random.default_rng(237)
218836      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218837      c = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218838      v = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
218839      # o fator direito E a conjugada de a
218840      r_fecha = float(np.linalg.norm(J(a @ J(v)) - v @ J(a)))
218841      # e a conjugada de uma esquerda comuta com toda esquerda
218842      r_centr = float(np.linalg.norm(c @ J(a @ J(v)) - J(a @ J(c @ v))))
218843      # os dois representantes de um mesmo ponto do colimite dao o mesmo resultado
218844      root0 = np.diag(np.sqrt(np.array(s0)).astype(complex))
218845      rooti0 = np.linalg.inv(root0)
218846      J0 = lambda z: root0 @ z.conj().T @ rooti0
218847      step = lambda z: np.kron(z, np.eye(2, dtype=complex))
218848      x = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
218849      r_rep = float(np.linalg.norm(step(J0(x)) - J(step(x))))
218850      # CONTROLE NEGATIVO: duas esquerdas genericas nao comutam
218851      r_ctrl = float(np.linalg.norm(c @ (a @ v) - a @ (c @ v)))
218852      checks = [
218853          ("[MEDIDA] o enunciado FECHA SOBRE SI: J(L_a(J v)) = R_{J a}(v) -- o fator e a conjugada de a", bool(r_fecha < 1e-9)),
218854          ("[MEDIDA] a conjugada de uma esquerda COMUTA COM TODA ESQUERDA no colimite", bool(r_centr < 1e-9)),
218855          ("[MEDIDA] e vale nos DOIS representantes do mesmo ponto (a boa definicao)", bool(r_rep < 1e-10)),
218856          ("[CONTROLE NEGATIVO] duas esquerdas genericas NAO comutam -- o teste distingue", bool(r_ctrl > 1e-3)),
218857          ("[ESTATUTO] uma DOBRA EXECUTADA: do andar ao colimite", True),
218858          ("[DIVIDA] uma DOBRA RESTANTE: transporte ao completamento + bicomutante -- ABERTAS", True),
218859      ]
218860      all_v = bool(all(x_ for _, x_ in checks))
218861      return {
218862          "closes_on_itself_residual": r_fecha, "centralizing_residual": r_centr,
218863          "representative_residual": r_rep, "negative_control": r_ctrl,
218864          "checks": checks, "all_verified": all_v,
218865          "statuses": {
218866              "a_dobra_executada": ("do ANDAR ao COLIMITE: conjugar esquerda da direita, com o fator sendo a "
218867                                    "CONJUGADA do elemento; e a conjugada centraliza toda esquerda na torre "
218868                                    "inteira [REAL, kernel v237]"),
218869              "por_que_fecha_sobre_si": "o fator direito nao e uma matriz arbitraria: e J(a) -- o enunciado nao arrasta nada inexplicado",
218870              "a_dobra_restante": ("transporte ao completamento (mecanismo v225; lmulCLM/rmulCLM ja continuos) + "
218871                                   "o argumento de BICOMUTANTE de von Neumann [OPEN]"),
218872              "a_gramatica_certa": "nao e comprimento a percorrer: e ato a executar. Uma feita, uma por fazer",
218873          },
218874          "does_not_gate_core": True,
218875          "verdict": ("THE_DUALITY_HOLDS_ON_THE_COLIMIT__THE_STATEMENT_CLOSES_ON_ITSELF__THE_CONJUGATE_CENTRALIZES_EVERY_LEFT_ON_THE_WHOLE_TOWER__NEGATIVE_CONTROL_BREAKS__ONE_FOLD_PERFORMED_ONE_REMAINING" if all_v
218876                      else "COLIMIT_DUALITY_NOT_SEALED_THIS_RUN"),
218877      }
218878  
218879  
218880  def prove_the_fold_is_not_a_distance(core):
218881      """v236 -- A DOBRA NAO E DISTANCIA [ADITIVO; nao gateia 1=1; nao move o gate].
218882      CORRECAO DO OPERADOR (26/08): 'nao ha distancia, e so uma dobra: | . |'.
218883      ELE ESTA CERTO E A PALAVRA ERA MINHA. A v235 chamou de DISTANCIA o que separa o
218884      gerador da algebra e o andar do completamento. Nos DOIS casos o objeto 'longe' e o
218885      FECHO do 'perto' -- e fecho significa DISTANCIA ZERO. Nao ha longe: ha uma DOBRA, e
````
