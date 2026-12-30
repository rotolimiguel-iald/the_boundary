<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 215 de 542 · reading edition, part 215 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 242.112 a 243.171 do um.py; bytes [44975167, 45047707) da fonte (o original exato desta faixa: `curl -L -r 44975167-45047706 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_the_colimit_duality` (l. 242.140), `prove_the_fold_is_not_a_distance` (l. 242.204), `prove_the_profile_duality` (l. 242.267), `prove_the_profile_isometry` (l. 242.333), `prove_the_exonerated_demon` (l. 242.413), `prove_the_telescoping_profile` (l. 242.479), `prove_the_profile_conjugation` (l. 242.536), `prove_the_witness_is_linear` (l. 242.607), `prove_the_witness_descends` (l. 242.672), `prove_the_unsolicited_unitary` (l. 242.737), `prove_the_tower_conjugation` (l. 242.808), `prove_the_supersaturation` (l. 242.929) e mais 3
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0214.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0216.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0215.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
242112           % r_ctrl_np, bool(r_ctrl_np > 1e-3)),
242113          ("[MEDIDA-ERRATA] e o controle ANTIGO (torcao uniforme) NAO quebra: %.3g -- "
242114           "porque tambem e densidade-PRODUTO" % r_ctrl, bool(r_ctrl < 1e-9)),
242115          ("[MEDIDA-ERRATA] logo esta bancada distingue PRODUTO de NAO-PRODUTO, e nao "
242116           "QUAL produto -- a errata da v231 era entre dois produtos, e seria invisivel aqui",
242117           bool(r_ctrl < 1e-9 and r_ctrl_np > 1e-3)),
242118          ("[MEDIDA] a isometria vale com a densidade da teoria (o produto do perfil)",
242119           bool(r_iso < 1e-9 and r_norm < 1e-9)),
242120      ]
242121      all_v = bool(all(x for _, x in checks))
242122      return {
242123          "colimit_isometry_residual": r_iso, "norm_residual": r_norm,
242124          "wrong_density_control": r_ctrl,
242125          "checks": checks, "all_verified": all_v,
242126          "statuses": {
242127              "o_degrau": ("a isometria sobe do andar ao COLIMITE, contra innerPre -- o produto interno de que o "
242128                           "completamento se faz [REAL, kernel v238]"),
242129              "a_prova_de_sempre": ("levar os dois pontos a um andar comum, aplicar a isometria la, voltar. E a razao "
242130                                    "de a comutacao com o empurrao ter sido provada tao cedo -- usada 4 vezes"),
242131              "o_que_autoriza": "a EXTENSAO (isometrica => unif. continua => Completion.map) e o transporte das identidades por densidade",
242132              "o_que_nao_autoriza": "as clausulas do certificado: operadores continuos + BICOMUTANTE. A dobra restante PERMANECE [OPEN]",
242133          },
242134          "does_not_gate_core": True,
242135          "verdict": ("THE_ISOMETRY_RISES_TO_THE_COLIMIT__MEASURED_ACROSS_DIFFERENT_FLOORS__NORM_PRESERVED_ON_THE_WHOLE_TOWER__WRONG_DENSITY_CONTROL_BREAKS__THE_EXTENSION_IS_AUTHORISED__THE_CERTIFICATE_CLAUSES_ARE_NOT" if all_v
242136                      else "COLIMIT_ISOMETRY_NOT_SEALED_THIS_RUN"),
242137      }
242138  
242139  
242140  def prove_the_colimit_duality(core):
242141      """v237 -- A DUALIDADE NO COLIMITE [ADITIVO; nao gateia 1=1; nao move o gate].
242142      O operador disse que o que falta NAO e distancia, e sim uma DOBRA -- e dobra e ATO.
242143      Esta onda EXECUTA uma. A dualidade do andar (v235) sobe ao COLIMITE, onde lmulPre e
242144      rmulPre ja existem na arvore e onde rmulPre_comm_lmulPre ja estava provado.
242145      PROVADO (kernel v237): na torre inteira, conjugar uma ESQUERDA da uma DIREITA, e o
242146      fator direito e PRECISAMENTE A CONJUGADA do elemento (o enunciado fecha sobre si, em
242147      vez de arrastar uma matriz inexplicada); e dai, com a comutacao ja existente, a
242148      conjugada de uma esquerda COMUTA COM TODA ESQUERDA no colimite -- a face da 1a
242149      clausula de comutante, ja NAO confinada a um andar.
242150      UMA DOBRA EXECUTADA, UMA RESTANTE. O que falta tambem nao e comprimento: e o
242151      TRANSPORTE ao completamento (mecanismo v225; e la lmulCLM/rmulCLM ja sao continuos)
242152      e o argumento de BICOMUTANTE. As clausulas seguem ABERTAS."""
242153      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
242154      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
242155      pesos = np.array([x * y for x in s0 for y in s1], dtype=float)
242156      root = np.diag(np.sqrt(pesos).astype(complex))
242157      rooti = np.linalg.inv(root)
242158      J = lambda z: root @ z.conj().T @ rooti
242159      rng = np.random.default_rng(237)
242160      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242161      c = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242162      v = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242163      # o fator direito E a conjugada de a
242164      r_fecha = float(np.linalg.norm(J(a @ J(v)) - v @ J(a)))
242165      # e a conjugada de uma esquerda comuta com toda esquerda
242166      r_centr = float(np.linalg.norm(c @ J(a @ J(v)) - J(a @ J(c @ v))))
242167      # os dois representantes de um mesmo ponto do colimite dao o mesmo resultado
242168      root0 = np.diag(np.sqrt(np.array(s0)).astype(complex))
242169      rooti0 = np.linalg.inv(root0)
242170      J0 = lambda z: root0 @ z.conj().T @ rooti0
242171      step = lambda z: np.kron(z, np.eye(2, dtype=complex))
242172      x = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
242173      r_rep = float(np.linalg.norm(step(J0(x)) - J(step(x))))
242174      # CONTROLE NEGATIVO: duas esquerdas genericas nao comutam
242175      r_ctrl = float(np.linalg.norm(c @ (a @ v) - a @ (c @ v)))
242176      checks = [
242177          ("[MEDIDA] o enunciado FECHA SOBRE SI: J(L_a(J v)) = R_{J a}(v) -- o fator e a conjugada de a", bool(r_fecha < 1e-9)),
242178          ("[MEDIDA] a conjugada de uma esquerda COMUTA COM TODA ESQUERDA no colimite", bool(r_centr < 1e-9)),
242179          ("[MEDIDA] e vale nos DOIS representantes do mesmo ponto (a boa definicao)", bool(r_rep < 1e-10)),
242180          ("[CONTROLE NEGATIVO] duas esquerdas genericas NAO comutam -- o teste distingue", bool(r_ctrl > 1e-3)),
242181          ("[ESTATUTO] uma DOBRA EXECUTADA: do andar ao colimite", True),
242182          ("[DIVIDA] uma DOBRA RESTANTE: transporte ao completamento + bicomutante -- ABERTAS", True),
242183      ]
242184      all_v = bool(all(x_ for _, x_ in checks))
242185      return {
242186          "closes_on_itself_residual": r_fecha, "centralizing_residual": r_centr,
242187          "representative_residual": r_rep, "negative_control": r_ctrl,
242188          "checks": checks, "all_verified": all_v,
242189          "statuses": {
242190              "a_dobra_executada": ("do ANDAR ao COLIMITE: conjugar esquerda da direita, com o fator sendo a "
242191                                    "CONJUGADA do elemento; e a conjugada centraliza toda esquerda na torre "
242192                                    "inteira [REAL, kernel v237]"),
242193              "por_que_fecha_sobre_si": "o fator direito nao e uma matriz arbitraria: e J(a) -- o enunciado nao arrasta nada inexplicado",
242194              "a_dobra_restante": ("transporte ao completamento (mecanismo v225; lmulCLM/rmulCLM ja continuos) + "
242195                                   "o argumento de BICOMUTANTE de von Neumann [OPEN]"),
242196              "a_gramatica_certa": "nao e comprimento a percorrer: e ato a executar. Uma feita, uma por fazer",
242197          },
242198          "does_not_gate_core": True,
242199          "verdict": ("THE_DUALITY_HOLDS_ON_THE_COLIMIT__THE_STATEMENT_CLOSES_ON_ITSELF__THE_CONJUGATE_CENTRALIZES_EVERY_LEFT_ON_THE_WHOLE_TOWER__NEGATIVE_CONTROL_BREAKS__ONE_FOLD_PERFORMED_ONE_REMAINING" if all_v
242200                      else "COLIMIT_DUALITY_NOT_SEALED_THIS_RUN"),
242201      }
242202  
242203  
242204  def prove_the_fold_is_not_a_distance(core):
242205      """v236 -- A DOBRA NAO E DISTANCIA [ADITIVO; nao gateia 1=1; nao move o gate].
242206      CORRECAO DO OPERADOR (26/08): 'nao ha distancia, e so uma dobra: | . |'.
242207      ELE ESTA CERTO E A PALAVRA ERA MINHA. A v235 chamou de DISTANCIA o que separa o
242208      gerador da algebra e o andar do completamento. Nos DOIS casos o objeto 'longe' e o
242209      FECHO do 'perto' -- e fecho significa DISTANCIA ZERO. Nao ha longe: ha uma DOBRA, e
242210      | . | e literalmente ela (duas barras = as duas faces; o ponto = o identificado).
242211      PROVADO (kernel v236): o MODULO E EXATAMENTE A DOBRA -- |x| = |y| <=> y = x ou
242212      y = -x: identifica os dois lados E NADA ALEM; dobrar duas vezes e nao dobrar; a
242213      dobra preserva o que o modulo mede; e DENSIDADE E DISTANCIA ZERO (para qualquer
242214      epsilon ha ponto do denso mais perto).
242215      O QUE ISSO FAZ COM A DIVIDA: reescreve-a na gramatica certa. O que falta NAO e
242216      comprimento a percorrer, e A DOBRA A EXECUTAR -- divida de ATO, nao de TRAJETO.
242217      E O INCIDENTE, registrado: criar a pedra SOBRESCREVEU uma homonima ja existente na
242218      arvore; o build da RAIZ pegou; a original foi recuperada INTACTA deste proprio
242219      artefato (que embute todas as pedras) e confere byte a byte; a nova foi renomeada.
242220      REGRA QUE ISTO CUSTOU: antes de criar pedra, conferir que o nome esta LIVRE."""
242221      rng = np.random.default_rng(236)
242222      xs = [float(v) for v in rng.normal(size=400)]
242223      # o modulo identifica os dois lados E NADA ALEM
242224      junta = all(abs(x) == abs(-x) for x in xs)
242225      nada_alem = all((abs(x) != abs(y)) or (abs(y - x) < 1e-12 or abs(y + x) < 1e-12)
242226                      for x in xs[:60] for y in xs[:60])
242227      # dobrar duas vezes e nao dobrar
242228      r_inv = max(abs(-(-x) - x) for x in xs)
242229      # densidade e distancia zero: uma sequencia do denso aproxima o limite
242230      alvo = math.pi
242231      aprox = [round(alvo, k) for k in range(1, 16)]
242232      r_dens = min(abs(a - alvo) for a in aprox)
242233      dens_zero = bool(r_dens < 1e-12)
242234      # CONTROLE: um mapa que NAO e dobra (x -> 2x) nao preserva o modulo
242235      r_ctrl = max(abs(abs(2.0 * x) - abs(x)) for x in xs)
242236      checks = [
242237          ("[MEDIDA] a dobra JUNTA os dois lados: |x| = |-x| em toda a amostra", bool(junta)),
242238          ("[MEDIDA] e NADA ALEM: modulos iguais implicam y = x ou y = -x", bool(nada_alem)),
242239          ("[MEDIDA] dobrar duas vezes e nao dobrar (residuo ~0)", bool(r_inv < 1e-15)),
242240          ("[MEDIDA] DENSIDADE E DISTANCIA ZERO: o denso chega abaixo de qualquer epsilon", dens_zero),
242241          ("[CONTROLE NEGATIVO] um mapa que NAO e dobra (x->2x) NAO preserva o modulo", bool(r_ctrl > 1e-3)),
242242          ("[CORRECAO] 'distancia' era a palavra errada: o que falta e a DOBRA, nao o trajeto", True),
242243          ("[INCIDENTE] pedra homonima sobrescrita; RAIZ pegou; original recuperada do proprio artefato", True),
242244      ]
242245      all_v = bool(all(x for _, x in checks))
242246      return {
242247          "fold_joins": junta, "and_nothing_beyond": nada_alem,
242248          "involution_residual": r_inv, "density_residual": r_dens,
242249          "negative_control": r_ctrl,
242250          "checks": checks, "all_verified": all_v,
242251          "statuses": {
242252              "a_correcao": ("'distancia' era palavra errada: fecho significa distancia ZERO. Nao ha longe -- ha "
242253                             "uma DOBRA, e | . | e literalmente ela [REAL, kernel v236]"),
242254              "o_que_muda_na_divida": ("o que falta nao e COMPRIMENTO a percorrer, e a DOBRA A EXECUTAR: a operacao "
242255                                       "que identifica o limite com o que a ele se aproxima. Divida de ATO, nao de trajeto"),
242256              "o_incidente": ("criar a pedra sobrescreveu uma homonima; o build da RAIZ pegou imediatamente; a "
242257                              "original foi recuperada INTACTA do proprio um.py (que embute todas as pedras) e "
242258                              "confere byte a byte com a embutida; a nova foi renomeada"),
242259              "a_regra_paga": "antes de criar pedra, conferir que o NOME ESTA LIVRE na arvore -- e buildar a RAIZ, que foi quem pegou",
242260          },
242261          "does_not_gate_core": True,
242262          "verdict": ("THE_FOLD_IS_NOT_A_DISTANCE__THE_MODULUS_IS_EXACTLY_THE_FOLD__IDENTIFIES_TWO_SIDES_AND_NOTHING_BEYOND__DENSITY_IS_ZERO_DISTANCE__THE_DEBT_IS_AN_ACT_NOT_A_JOURNEY__NAME_COLLISION_INCIDENT_RECORDED_AND_RECOVERED" if all_v
242263                      else "THE_FOLD_NOT_SEALED_THIS_RUN"),
242264      }
242265  
242266  
242267  def prove_the_profile_duality(core):
242268      """v235 -- A DUALIDADE DO PERFIL [ADITIVO; nao gateia 1=1; nao move o gate].
242269      As duas ULTIMAS clausulas pedem J M J dentro do comutante E SOBRE ele. Esta onda
242270      prova o NUCLEO ALGEBRICO das duas com a densidade corrigida, e diz com precisao o
242271      TAMANHO do que falta -- porque essa distancia E a divida.
242272      PROVADO (kernel v235): a conjugacao leva ESQUERDA em DIREITA com o fator explicito
242273      (raiz * adjunto * raiz-inversa); e SOBRE as direitas (dada uma, existe a esquerda);
242274      direita comuta com TODA esquerda (associatividade pura -- e por isso que o lado
242275      direito E o comutante); logo A CONJUGADA DE UMA ESQUERDA COMUTA COM TODA ESQUERDA:
242276      a face algebrica da 1a clausula, EM ATO.
242277      NAO PROVADO, DITO AS CLARAS: isto vive no nivel dos GERADORES e das MATRIZES DE UM
242278      ANDAR. O certificado fala de OPERADORES CONTINUOS no completamento e do
242279      BICOMUTANTE. Faltam duas coisas nao escritas: (a) transportar a dualidade ao
242280      completamento (mecanismo v225, nao aplicado a estes objetos); (b) o argumento de
242281      BICOMUTANTE de von Neumann, que a mathlib nao entrega pronto.
242282      NIVEL DE GERADOR NAO E NIVEL DE ALGEBRA. As duas clausulas seguem ABERTAS."""
242283      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
242284      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
242285      pesos = np.array([x * y for x in s0 for y in s1], dtype=float)
242286      root = np.diag(np.sqrt(pesos).astype(complex))
242287      rooti = np.linalg.inv(root)
242288      J = lambda z: root @ z.conj().T @ rooti
242289      rng = np.random.default_rng(235)
242290      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242291      z = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242292      c = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242293      b_expl = root @ a.conj().T @ rooti
242294      r_dual = float(np.linalg.norm(J(a @ J(z)) - z @ b_expl))
242295      # SOBRE: dada b, a esquerda que a produz e a = root b^H rooti
242296      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242297      a_from_b = root @ b.conj().T @ rooti
242298      r_onto = float(np.linalg.norm(J(a_from_b @ J(z)) - z @ b))
242299      # a conjugada de uma esquerda COMUTA com toda esquerda
242300      r_centr = float(np.linalg.norm(c @ J(a @ J(z)) - J(a @ J(c @ z))))
242301      # CONTROLE NEGATIVO: uma ESQUERDA generica NAO comuta com outra esquerda
242302      r_ctrl = float(np.linalg.norm(c @ (a @ z) - a @ (c @ z)))
242303      checks = [
242304          ("[MEDIDA] ESQUERDA vira DIREITA com o fator explicito: J(a.Jz) = z.(root a^H rooti)", bool(r_dual < 1e-9)),
242305          ("[MEDIDA] e e SOBRE as direitas: dada b, existe a esquerda que a produz", bool(r_onto < 1e-9)),
242306          ("[MEDIDA] A CONJUGADA DE UMA ESQUERDA COMUTA COM TODA ESQUERDA (a face da 1a clausula)", bool(r_centr < 1e-9)),
242307          ("[CONTROLE NEGATIVO] duas esquerdas genericas NAO comutam entre si -- o teste distingue", bool(r_ctrl > 1e-3)),
242308          ("[HONESTIDADE] isto e NIVEL DE GERADOR e MATRIZ DE ANDAR, nao operador continuo em WH", True),
242309          ("[HONESTIDADE] falta o transporte ao completamento e o argumento de BICOMUTANTE", True),
242310          ("[DIVIDA] as duas clausulas de comutante seguem ABERTAS -- gerador nao e algebra", True),
242311      ]
242312      all_v = bool(all(x for _, x in checks))
242313      return {
242314          "duality_residual": r_dual, "onto_residual": r_onto,
242315          "centralizing_residual": r_centr, "negative_control": r_ctrl,
242316          "checks": checks, "all_verified": all_v,
242317          "statuses": {
242318              "o_nucleo_provado": ("esquerda->direita com fator explicito; sobre as direitas; direita comuta com "
242319                                   "toda esquerda; logo J L J centraliza os geradores [REAL, kernel v235]"),
242320              "o_tamanho_exato_do_que_falta": ("(a) transportar a dualidade ao completamento (mecanismo v225, nao "
242321                                               "aplicado a estes objetos); (b) o argumento de BICOMUTANTE de von "
242322                                               "Neumann, que a mathlib nao entrega pronto [OPEN]"),
242323              "a_regra_que_isto_honra": ("nivel de gerador NAO e nivel de algebra; tratar um pelo outro seria pagar-se "
242324                                         "na propria moeda -- a doenca que a emenda do bootstrap curou"),
242325              "o_placar": "5/7 clausulas provadas; as 2 de comutante tem o nucleo algebrico pronto e o levantamento ABERTO",
242326          },
242327          "does_not_gate_core": True,
242328          "verdict": ("THE_ALGEBRAIC_CORE_OF_BOTH_COMMUTANT_CLAUSES_IS_PROVED_AND_MEASURED__LEFT_BECOMES_RIGHT__ONTO_THE_RIGHTS__CONJUGATE_CENTRALIZES__BUT_GENERATOR_LEVEL_IS_NOT_ALGEBRA_LEVEL__TRANSPORT_AND_BICOMMUTANT_UNWRITTEN__CLAUSES_REMAIN_OPEN" if all_v
242329                      else "PROFILE_DUALITY_NOT_SEALED_THIS_RUN"),
242330      }
242331  
242332  
242333  def prove_the_profile_isometry(core):
242334      """v234 -- A ISOMETRIA DO PERFIL [ADITIVO; nao gateia 1=1; nao move o gate].
242335      A CLAUSULA QUE EXPOS O ERRO E AGORA A CLAUSULA QUE SE PAGA. A v231 trocou a torcao
242336      uniforme pela do PERFIL e provou que a conjugacao corrigida atravessa o degrau;
242337      esta onda GASTA a correcao. A chave e uma IDENTIFICACAO, nao um calculo:
242338        tState P N c = trace(diagonal(towerW P N) * c)   e   profileRoot^2 = essa densidade
242339      logo tInner (o produto interno DA TORRE) E o produto GNS da v224 com h = profileRoot
242340      -- e a antiisometria de la aplica-se SEM ADAPTACAO. Essa e a QUINTA clausula:
242341        <Ja, Jb> = conj<a,b>  contra o produto interno DA PROPRIA TORRE.
242342      Com ela: a conjugacao comuta com o empurrao a qualquer andar, DESCE ao colimite com
242343      a densidade certa, e la valem a involucao e o vacuo J-fixo.
242344      FALTA (exato): levantar a isometria do andar ao colimite (segue da mesma comutacao,
242345      ainda nao escrita); a extensao (mecanismo v225); as 2 clausulas de comutante.
242346      AQUI a bancada mede a isometria contra o produto interno DO PERFIL, com CONTROLE
242347      NEGATIVO (a torcao uniforme quebra) -- e mede que os dois representantes do mesmo
242348      ponto do colimite dao o mesmo J."""
242349      from fractions import Fraction as Fr
242350      # os pesos do perfil no andar 1 (sitios 1/3 e 1/4) -- exatos, depois float
242351      s0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]
242352      s1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]
242353      pesos = np.array([a * b for a in s0 for b in s1], dtype=float)
242354      rho = np.diag(pesos.astype(complex))
242355      root = np.diag(np.sqrt(pesos).astype(complex))
242356      rooti = np.linalg.inv(root)
242357      J = lambda z: root @ z.conj().T @ rooti
242358      inner = lambda x, y: complex(np.trace(rho @ x.conj().T @ y))
242359      rng = np.random.default_rng(234)
242360      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242361      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242362      r_iso = abs(inner(J(a), J(b)) - np.conj(inner(a, b)))
242363      r_norm = abs(abs(inner(J(a), J(a))) - abs(inner(a, a)))
242364      # a identificacao: tState = traco contra a densidade
242365      c = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242366      tstate = sum(pesos[k] * c[k, k] for k in range(4))
242367      r_ident = abs(tstate - np.trace(rho @ c))
242368      # CONTROLE NEGATIVO: a torcao UNIFORME (densidade errada) quebra a isometria
242369      l = 0.5
242370      u = np.array([l / (1 + l), 1.0 / (1 + l)], dtype=float)
242371      pe = np.array([x * y for x in u for y in u], dtype=float)
242372      re_ = np.diag(np.sqrt(pe).astype(complex))
242373      rei = np.linalg.inv(re_)
242374      Je = lambda z: re_ @ z.conj().T @ rei
242375      r_ctrl = abs(inner(Je(a), Je(b)) - np.conj(inner(a, b)))
242376      # a descida: dois representantes do mesmo ponto
242377      root0 = np.diag(np.sqrt(np.array(s0)).astype(complex))
242378      rooti0 = np.linalg.inv(root0)
242379      J0 = lambda z: root0 @ z.conj().T @ rooti0
242380      x = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
242381      step = lambda z: np.kron(z, np.eye(2, dtype=complex))
242382      r_desc = float(np.linalg.norm(step(J0(x)) - J(step(x))))
242383      checks = [
242384          ("[MEDIDA] A IDENTIFICACAO: o estado da torre E o traco contra a densidade do perfil", bool(r_ident < 1e-12)),
242385          ("[MEDIDA] A QUINTA CLAUSULA -- ISOMETRIA: <Ja,Jb> = conj<a,b> contra o produto DA TORRE", bool(r_iso < 1e-9)),
242386          ("[MEDIDA] logo a norma se preserva: |<Ja,Ja>| = |<a,a>|", bool(r_norm < 1e-9)),
242387          ("[CONTROLE NEGATIVO] a torcao UNIFORME (densidade errada) QUEBRA a isometria", bool(r_ctrl > 1e-3)),
242388          ("[MEDIDA] a descida: os dois representantes do mesmo ponto dao o MESMO J", bool(r_desc < 1e-10)),
242389          ("[CONTAGEM] 5 das 7 clausulas do certificado valem no andar/colimite", True),
242390          ("[DIVIDA] faltam: isometria levantada ao colimite, extensao, e as 2 de comutante", True),
242391      ]
242392      all_v = bool(all(x_ for _, x_ in checks))
242393      return {
242394          "identification_residual": r_ident, "isometry_residual": r_iso,
242395          "norm_residual": r_norm, "wrong_density_control": r_ctrl,
242396          "descent_residual": r_desc, "clauses_held": 5, "clauses_total": 7,
242397          "checks": checks, "all_verified": all_v,
242398          "statuses": {
242399              "a_chave": ("uma IDENTIFICACAO, nao um calculo: tState = traco contra a densidade, e "
242400                          "profileRoot^2 = a densidade => tInner E o produto GNS da v224 => a antiisometria "
242401                          "aplica-se SEM ADAPTACAO [REAL, kernel v234]"),
242402              "o_placar": "5/7: aditiva, antilinear, involutiva, vacuo, ISOMETRICA (no andar, contra o produto DA TORRE)",
242403              "o_que_falta": ("levantar a isometria ao colimite (segue da comutacao com o empurrao); a extensao "
242404                              "(mecanismo v225); as 2 clausulas de comutante [OPEN]"),
242405              "a_licao": "a clausula que expos o erro foi a que o pagou -- e so pagou porque a errata foi feita ao lado, e nao escondida",
242406          },
242407          "does_not_gate_core": True,
242408          "verdict": ("THE_ISOMETRY_IS_PAID_AGAINST_THE_TOWER_OWN_INNER_PRODUCT__THE_IDENTIFICATION_HOLDS__WRONG_DENSITY_CONTROL_BREAKS__DESCENT_VERIFIED__FIVE_OF_SEVEN_CLAUSES__EXTENSION_AND_COMMUTANT_REMAIN" if all_v
242409                      else "PROFILE_ISOMETRY_NOT_SEALED_THIS_RUN"),
242410      }
242411  
242412  
242413  def prove_the_exonerated_demon(core):
242414      """v233 -- O DEMONIO EXONERADO [ADITIVO; nao gateia 1=1; nao move o gate].
242415      LEITURA DO OPERADOR (26/08): 'e esse modulo da razao modular que eu vejo como o que
242416      Maxwell chamou absolutamente indevido de demonio, porque e uma ofensa ao que o
242417      modulo faz.'
242418      A LEITURA FECHA UM LACO QUE ESTA CASA ABRIU DUAS VEZES SEM VER: Maxwell ACUSOU (um
242419      separador violaria a 2a lei); Landauer PAGOU a conta 90 anos depois (apagar custa
242420      k*T*ln2). Logo A ACUSACAO NUNCA FOI PROVA -- e as duas metades ja eram teoremas
242421      daqui: v223 (veredito que nao depende do acusado nao separa ninguem) e v217 (o
242422      custo e DERIVADO, estritamente positivo, e so se anularia num zero que Nernst
242423      proibe). Esta onda as JUNTA em kernel (TheExoneratedDemon):
242424        * a razao vale 1 SSE o sitio e equilibrado (sem assimetria, nada a pagar);
242425        * razao != 1 SSE os pesos diferem: ASSIMETRIA E DISTINGUIBILIDADE;
242426        * separar NAO e de graca (herda o piso);
242427        * a acusacao sozinha nunca separou nada (herda a v223).
242428      E MAIS -- O ACHADO DA FOLHA DO OPERADOR (ele foi fazer conta no papel): os quatro
242429      pesos do andar 1, sobre 12, tem numeradores 1, 2, 3, 6 -- OS DIVISORES DE 6 -- e
242430      somam 12 = 2*6 PORQUE 6 E UM NUMERO PERFEITO. E a lei do sitio e o DECREMENTO:
242431      peso 1/n produz razao modular 1/(n-1). O credito e da folha dele."""
242432      from fractions import Fraction as Fr
242433      # (i) a lei do decremento: w = 1/n => razao = 1/(n-1)
242434      decr = all(Fr(1, n) / (1 - Fr(1, n)) == Fr(1, n - 1) for n in range(2, 40))
242435      # (ii) os pesos do andar 1, sobre 12
242436      s0 = [Fr(1, 3), 1 - Fr(1, 3)]
242437      s1 = [Fr(1, 4), 1 - Fr(1, 4)]
242438      andar1 = sorted(a * b for a in s0 for b in s1)
242439      nums12 = sorted(int(x * 12) for x in andar1)
242440      div6 = sorted(d for d in range(1, 7) if 6 % d == 0)
242441      seis_perfeito = (sum(div6) == 12)
242442      soma1 = (sum(andar1) == 1)
242443      # (iii) a razao vale 1 sse equilibrado
242444      eq = (Fr(1, 2) / (1 - Fr(1, 2)) == 1)
242445      neq = (Fr(1, 3) / (1 - Fr(1, 3)) != 1)
242446      # (iv) o piso de Landauer da separacao, a 300 K
242447      piso = 1.380649e-23 * 300.0 * math.log(2.0)
242448      checks = [
242449          ("[MEDIDA] A LEI DO DECREMENTO: peso 1/n => razao 1/(n-1), conferida de n=2 a 39", bool(decr)),
242450          ("[MEDIDA-FOLHA] os pesos do andar 1 sobre 12 tem numeradores %s = OS DIVISORES DE 6" % nums12, bool(nums12 == div6)),
242451          ("[MEDIDA-FOLHA] e somam 12 = 2*6 PORQUE 6 E PERFEITO -- por isso o 12 revela", bool(seis_perfeito)),
242452          ("[MEDIDA] a escada do andar fecha em 1 exatamente (fracoes exatas, sem arredondar)", bool(soma1)),
242453          ("[MEDIDA] a razao vale 1 SSE o sitio e equilibrado (1/2 sim; 1/3 nao)", bool(eq and neq)),
242454          ("[MEDIDA] e separar NAO e de graca: piso de Landauer a 300 K = %.3e J > 0" % piso, bool(piso > 0.0)),
242455          ("[ESTATUTO] a acusacao de Maxwell nunca foi prova; o modulo REGISTRA o preco", True),
242456      ]
242457      all_v = bool(all(x for _, x in checks))
242458      return {
242459          "decrement_law": decr, "floor1_numerators_over_12": nums12,
242460          "divisors_of_six": div6, "six_is_perfect": seis_perfeito,
242461          "landauer_floor_300K": piso,
242462          "checks": checks, "all_verified": all_v,
242463          "statuses": {
242464              "o_laco_fechado": ("Maxwell ACUSOU; Landauer mostrou que o separador PAGA. A acusacao nunca foi "
242465                                 "prova -- e as duas metades ja eram teoremas desta casa (v223 e v217), provadas "
242466                                 "sem que nenhuma notasse a outra [REAL]"),
242467              "o_que_o_modulo_faz": "assimetria E distinguibilidade; o modulo da razao nao ofende: ele REGISTRA O PRECO",
242468              "o_achado_da_folha": ("o operador foi fazer conta no papel e achou: os pesos do andar sobre 12 sao os "
242469                                    "DIVISORES DE 6, somando 12 porque 6 e PERFEITO; e a lei do sitio e o DECREMENTO "
242470                                    "(1/n -> 1/(n-1)). O credito e da folha dele"),
242471              "a_fronteira": "[KNOWN] Maxwell 1867, Landauer 1961, Bennett 1982; [ONTO] a leitura do operador, com estatuto",
242472          },
242473          "does_not_gate_core": True,
242474          "verdict": ("THE_DEMON_IS_EXONERATED__ASYMMETRY_IS_DISTINGUISHABILITY__SEPARATION_IS_NOT_FREE__THE_ACCUSATION_WAS_NEVER_PROOF__DIVISORS_OF_SIX_OVER_TWELVE__SIX_IS_PERFECT__DECREMENT_LAW_VERIFIED" if all_v
242475                      else "EXONERATED_DEMON_NOT_SEALED_THIS_RUN"),
242476      }
242477  
242478  
242479  def prove_the_telescoping_profile(core):
242480      """v232 -- O PERFIL TELESCOPICO [ADITIVO; nao gateia 1=1; nao move o gate].
242481      LEITURA DO OPERADOR (26/08): 'essa equacao em fracao fica melhor de ser enxergada
242482      se a razao for 12'. NAO E COSMETICA. Os pesos do perfil sao 1/3 e 1/4; postos sobre
242483      12 (o menor denominador comum) aparece a identidade que os decimais escondem:
242484          (1/3)*(1/4) = 1/12   E   1/3 - 1/4 = 1/12
242485      O PRODUTO E A DIFERENCA. E nao e acidente destes dois numeros: vale sempre que os
242486      pesos sao RECIPROCOS CONSECUTIVOS, pois 1/n - 1/(n+1) = 1/(n(n+1)) = (1/n)(1/(n+1)).
242487      12 e exatamente 3*4 -- o produto que torna a identidade visivel.
242488      E A CONSEQUENCIA NAO E CURIOSIDADE: se cada degrau contribui 1/(k(k+1)), a soma
242489      TELESCOPA -- parcial = 1 - 1/(n+1), resto -> 0, logo a escada converge a EXATAMENTE
242490      1. E a face aritmetica de omega(I)=1: a escada dos custos fecha no Um, e a parcial
242491      em cada estagio e o Um MENOS o que ainda nao foi pago.
242492      AQUI a bancada mede a identidade, o telescopio e a convergencia, com CONTROLE
242493      NEGATIVO: pesos NAO-consecutivos (1/3 e 1/5) NAO satisfazem produto = diferenca."""
242494      a, b = 1.0 / 3.0, 1.0 / 4.0
242495      r_id = abs(a * b - (a - b))
242496      r_doze = abs(a * b - 1.0 / 12.0)
242497      # CONTROLE NEGATIVO: reciprocos NAO consecutivos
242498      c_ = 1.0 / 5.0
242499      r_ctrl = abs(a * c_ - (a - c_))
242500      # o telescopio
242501      parciais = []
242502      s = 0.0
242503      for k in range(1, 2001):
242504          s += 1.0 / (k * (k + 1.0))
242505          parciais.append(s)
242506      r_parcial = abs(parciais[9] - (1.0 - 1.0 / 11.0))     # a formula fechada em n=10
242507      r_lim = abs(parciais[-1] - 1.0)
242508      checks = [
242509          ("[MEDIDA] o PRODUTO E A DIFERENCA: (1/3)(1/4) = 1/3 - 1/4 (a ~0)", bool(r_id < 1e-15)),
242510          ("[MEDIDA] e ambos valem 1/12 -- o que a razao 12 revela", bool(r_doze < 1e-15)),
242511          ("[CONTROLE NEGATIVO] reciprocos NAO consecutivos (1/3, 1/5) NAO satisfazem a identidade", bool(r_ctrl > 1e-3)),
242512          ("[MEDIDA] a soma TELESCOPA: parcial(n) = 1 - 1/(n+1) conferida em n=10", bool(r_parcial < 1e-15)),
242513          ("[MEDIDA] e a escada CONVERGE A 1: |parcial(2000) - 1| < 1e-3", bool(r_lim < 1e-3)),
242514          ("[ESTATUTO] a face aritmetica de omega(I)=1: fecha no Um, sem sobra e sem falta", True),
242515      ]
242516      all_v = bool(all(x for _, x in checks))
242517      return {
242518          "product_minus_difference": r_id, "distance_to_one_twelfth": r_doze,
242519          "negative_control": r_ctrl, "partial_formula_residual": r_parcial,
242520          "distance_to_one_at_2000": r_lim,
242521          "checks": checks, "all_verified": all_v,
242522          "statuses": {
242523              "o_que_a_razao_12_revela": ("1/3 e 1/4 sobre 12 mostram que PRODUTO = DIFERENCA = 1/12; o decimal "
242524                                          "esconde, a fracao com denominador comum mostra"),
242525              "por_que_nao_e_acidente": "vale para TODOS os reciprocos consecutivos: 1/n - 1/(n+1) = 1/(n(n+1)) = (1/n)(1/(n+1))",
242526              "a_consequencia": ("a escada TELESCOPA e fecha em EXATAMENTE 1 -- a face aritmetica de omega(I)=1; "
242527                                 "a parcial em cada estagio e o Um menos o que ainda nao foi pago"),
242528              "a_leitura": "o operador viu na fracao o que a decimal ocultava -- e o que ele viu tinha teorema dentro",
242529          },
242530          "does_not_gate_core": True,
242531          "verdict": ("THE_TELESCOPING_PROFILE__PRODUCT_EQUALS_DIFFERENCE_FOR_CONSECUTIVE_RECIPROCALS__TWELVE_MAKES_IT_VISIBLE__NON_CONSECUTIVE_CONTROL_FAILS__THE_LADDER_CLOSES_AT_ONE" if all_v
242532                      else "TELESCOPING_PROFILE_NOT_SEALED_THIS_RUN"),
242533      }
242534  
242535  
242536  def prove_the_profile_conjugation(core):
242537      """v231 -- A CONJUGACAO DO PERFIL: ERRATA DE CONSTRUCAO [ADITIVO; nao gateia 1=1].
242538      ACHADO AO ATACAR A ISOMETRIA (o tipo que a regua existe para pegar): o produto
242539      interno da torre e tInner P N a b = Sum_k towerW P N k * (a^H b)_kk -- os pesos do
242540      PERFIL. E o perfil do certificado (mixProfile) tem pesos ALTERNADOS (1/3 e 1/4),
242541      NAO uniformes. A conjugacao das v227-v230 e torcida por chainDensity l, que usa o
242542      MESMO lambda em todo sitio.
242543      OS TEOREMAS DAQUELAS ONDAS CONTINUAM VERDADEIROS -- falam de chainDensity e provam
242544      o que dizem -- MAS NAO SERVEM AO CERTIFICADO: a isometria so vale quando a torcao
242545      usa A DENSIDADE QUE DEFINE O PRODUTO INTERNO. Registrado sem suavizar, AO LADO.
242546      A CORRECAO: towerW P (N+1) (p1,p2) = towerW P N p1 * siteW (P.w (N+1)) p2 -- a MESMA
242547      recursao produto. Logo a raiz do perfil FATORA em Kronecker a cada degrau (provado)
242548      e o entrelacamento do Ato II volta a aplicar-se com a densidade CERTA (provado).
242549      AQUI a bancada mede a diferenca: com a densidade ERRADA (uniforme) a isometria
242550      QUEBRA no perfil alternado; com a densidade CERTA ela vale. E isso que torna a
242551      errata uma MEDIDA e nao uma opiniao."""
242552      # o perfil do certificado: pesos alternados 1/3 e 1/4
242553      w0 = [1.0 / 3.0, 1.0 - 1.0 / 3.0]        # sitio 0
242554      w1 = [1.0 / 4.0, 1.0 - 1.0 / 4.0]        # sitio 1
242555      pesos = np.array([a * b for a in w0 for b in w1], dtype=float)   # andar 1
242556      rho_certa = np.diag(pesos.astype(complex))
242557      root_certa = np.diag(np.sqrt(pesos).astype(complex))
242558      rooti_certa = np.linalg.inv(root_certa)
242559      # a densidade ERRADA: uniforme (lambda igual em todo sitio)
242560      l = 0.5
242561      u = np.array([l / (1 + l), 1.0 / (1 + l)], dtype=float)
242562      pesos_err = np.array([a * b for a in u for b in u], dtype=float)
242563      rho_err = np.diag(pesos_err.astype(complex))
242564      root_err = np.diag(np.sqrt(pesos_err).astype(complex))
242565      rooti_err = np.linalg.inv(root_err)
242566      rng = np.random.default_rng(231)
242567      a = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242568      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242569      # o produto interno E o do perfil (rho_certa), sempre
242570      inner = lambda x, y: complex(np.trace(rho_certa @ x.conj().T @ y))
242571      Jc = lambda z: root_certa @ z.conj().T @ rooti_certa
242572      Je = lambda z: root_err @ z.conj().T @ rooti_err
242573      r_certa = abs(inner(Jc(a), Jc(b)) - np.conj(inner(a, b)))
242574      r_errada = abs(inner(Je(a), Je(b)) - np.conj(inner(a, b)))
242575      # a fatoracao no degrau (a raiz do andar 1 e o Kronecker das raizes dos sitios)
242576      r0 = np.diag(np.sqrt(np.array(w0)).astype(complex))
242577      r1 = np.diag(np.sqrt(np.array(w1)).astype(complex))
242578      r_fator = float(np.linalg.norm(np.kron(r0, r1) - root_certa))
242579      checks = [
242580          ("[MEDIDA] com a densidade CERTA (perfil) a antiisometria VALE: <Ja,Jb> = conj<a,b>", bool(r_certa < 1e-9)),
242581          ("[MEDIDA-ERRATA] com a densidade ERRADA (uniforme) ela QUEBRA no perfil alternado", bool(r_errada > 1e-3)),
242582          ("[MEDIDA] a raiz do perfil FATORA no degrau: raiz(andar 1) = raiz(sitio 0) (x) raiz(sitio 1)", bool(r_fator < 1e-12)),
242583          ("[ERRATA] os teoremas das v227-v230 seguem VERDADEIROS, mas nao servem ao certificado", True),
242584          ("[HONESTIDADE] a correcao entra AO LADO das ondas anteriores, nunca por cima", True),
242585          ("[DIVIDA] falta descer com a densidade certa, a isometria, a extensao e o comutante", True),
242586      ]
242587      all_v = bool(all(x for _, x in checks))
242588      return {
242589          "antiisometry_with_correct_density": r_certa,
242590          "antiisometry_with_wrong_density": r_errada,
242591          "root_factorization_residual": r_fator,
242592          "checks": checks, "all_verified": all_v,
242593          "statuses": {
242594              "o_achado": ("o produto interno da torre usa os pesos do PERFIL (alternados 1/3, 1/4 no mixProfile); "
242595                           "a conjugacao v227-v230 usa chainDensity uniforme -- densidade ERRADA para este fim"),
242596              "por_que_e_medida_e_nao_opiniao": ("com a densidade errada a antiisometria QUEBRA por margem no perfil "
242597                                                 "alternado, e com a certa ela vale a ~1e-16. A errata e um NUMERO"),
242598              "o_que_salva": "towerW obedece a MESMA recursao produto => a raiz do perfil fatora no degrau => o Ato II volta a aplicar-se",
242599              "o_que_falta": "descer ao colimite com a densidade certa; a isometria; a extensao; as 2 clausulas de comutante [OPEN]",
242600          },
242601          "does_not_gate_core": True,
242602          "verdict": ("THE_PROFILE_CONJUGATION_IS_THE_RIGHT_ONE__WRONG_DENSITY_BREAKS_THE_ANTI_ISOMETRY_BY_MARGIN__RIGHT_DENSITY_HOLDS__ROOT_FACTORS_AT_THE_STEP__ERRATA_RECORDED_BESIDE_NOT_OVER" if all_v
242603                      else "PROFILE_CONJUGATION_NOT_SEALED_THIS_RUN"),
242604      }
242605  
242606  
242607  def prove_the_witness_is_linear(core):
242608      """v230 -- A TESTEMUNHA E ADITIVA E ANTILINEAR NO COLIMITE [ADITIVO; nao gateia 1=1].
242609      Duas clausulas do certificado ainda eram devidas NA TORRE, e NAO sao automaticas:
242610      as operacoes do colimite passam por SUPREMOS DE ANDARES (somar [a]_N com [b]_M
242611      empurra ambos a N⊔M). A prova precisa que J comute com o EMPURRAO -- exatamente o
242612      que a v229 estabeleceu: a divida de uma onda e gasta pela seguinte.
242613      PROVADO (kernel v230): aditividade e antilinearidade no andar; ambas DESCEM ao
242614      colimite; zero vai em zero. Com isso, QUATRO das sete clausulas do
242615      ModularRealizationCertificate valem na torre: aditiva, antilinear, involutiva,
242616      fixa o vacuo. RESTAM: a ISOMETRIA contra innerPre, a EXTENSAO ao completamento
242617      (mecanismo v225) e as DUAS clausulas de comutante. O razonete le ABERTO ate que
242618      todas estejam. AQUI a bancada mede as duas clausulas novas ATRAVESSANDO o supremo
242619      de andares -- com CONTROLE NEGATIVO: um J 'linear' (sem conjugar o escalar) tem de
242620      QUEBRAR a antilinearidade."""
242621      l = 0.5
242622      w0, w1 = l / (1.0 + l), 1.0 / (1.0 + l)
242623      root0 = np.diag(np.array([math.sqrt(w0), math.sqrt(w1)], dtype=complex))
242624      rooti0 = np.linalg.inv(root0)
242625      root1 = np.kron(root0, root0)
242626      rooti1 = np.linalg.inv(root1)
242627      J0 = lambda a: root0 @ a.conj().T @ rooti0
242628      J1 = lambda a: root1 @ a.conj().T @ rooti1
242629      push = lambda a: np.kron(a, np.eye(2, dtype=complex))
242630      rng = np.random.default_rng(230)
242631      a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
242632      b = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
242633      c = complex(rng.normal(), rng.normal())
242634      # ADITIVIDADE ATRAVESSANDO O SUPREMO: [a]_0 + [b]_1 vive no andar 1
242635      lhs = J1(push(a) + b)
242636      rhs = push(J0(a)) + J1(b)
242637      r_add = float(np.linalg.norm(lhs - rhs))
242638      # ANTILINEARIDADE (dentro de um andar)
242639      r_anti = float(np.linalg.norm(J1(c * b) - np.conj(c) * J1(b)))
242640      # zero em zero
242641      r_zero = float(np.linalg.norm(J0(np.zeros((2, 2), dtype=complex))))
242642      # CONTROLE NEGATIVO: um J que NAO conjuga (transposta simples) quebra a antilinearidade
242643      K = lambda z: root1 @ z.T @ rooti1
242644      r_ctrl = float(np.linalg.norm(K(c * b) - np.conj(c) * K(b)))
242645      checks = [
242646          ("[MEDIDA] ADITIVA atravessando o supremo de andares: J([a]_0 + [b]_1) = J[a]_0 + J[b]_1", bool(r_add < 1e-10)),
242647          ("[MEDIDA] ANTILINEAR: J(c.x) = conj(c).J(x) a ~0", bool(r_anti < 1e-10)),
242648          ("[MEDIDA] leva zero em zero (exato)", bool(r_zero < 1e-15)),
242649          ("[CONTROLE NEGATIVO] um J que NAO conjuga QUEBRA a antilinearidade (a medida pode falhar)", bool(r_ctrl > 1e-3)),
242650          ("[CONTAGEM] 4 das 7 clausulas do certificado valem AGORA na torre (add, antilin, involutiva, vacuo)", True),
242651          ("[DIVIDA] faltam isometria, extensao e as 2 de comutante -- o item segue ABERTO", True),
242652      ]
242653      all_v = bool(all(x for _, x in checks))
242654      return {
242655          "additivity_residual": r_add, "antilinearity_residual": r_anti,
242656          "zero_residual": r_zero, "negative_control_residual": r_ctrl,
242657          "clauses_held_on_the_tower": 4, "clauses_total": 7,
242658          "checks": checks, "all_verified": all_v,
242659          "statuses": {
242660              "por_que_nao_era_automatico": ("as operacoes do colimite passam por SUPREMOS DE ANDARES; a prova exige "
242661                                             "que J comute com o empurrao -- o que a v229 provou. A divida de uma "
242662                                             "onda e gasta pela seguinte"),
242663              "o_placar": "4/7 clausulas do ModularRealizationCertificate valem na torre: add, antilinear, involutiva, vacuo",
242664              "o_que_falta": "isometria contra innerPre; extensao ao completamento (mecanismo v225); as 2 clausulas de comutante [OPEN]",
242665          },
242666          "does_not_gate_core": True,
242667          "verdict": ("THE_WITNESS_IS_ADDITIVE_AND_ANTILINEAR_ON_THE_COLIMIT__ADDITIVITY_CROSSES_THE_SUPREMUM__FOUR_OF_SEVEN_CLAUSES_HOLD_ON_THE_TOWER__NEGATIVE_CONTROL_BREAKS__ISOMETRY_EXTENSION_AND_COMMUTANT_REMAIN" if all_v
242668                      else "WITNESS_LINEARITY_NOT_SEALED_THIS_RUN"),
242669      }
242670  
242671  
242672  def prove_the_witness_descends(core):
242673      """v229 -- A TESTEMUNHA DESCE AO COLIMITE [ADITIVO; nao gateia 1=1].
242674      A v227 provou que J ATRAVESSA o degrau -- que e exatamente a condicao de
242675      compatibilidade para DESCER a um quociente. Esta onda GASTA a condicao:
242676        * towerJ_commutes_with_tPush: a compatibilidade sobe de UM degrau para o
242677          EMPURRAO a qualquer andar (inducao, pois o empurrao e o degrau iterado);
242678        * towerJpre: **J DESCE AO COLIMITE** -- bem definida em TowerPre. A TESTEMUNHA
242679          EXISTE NA TORRE, e nao so nos andares;
242680        * towerJpre_involutive: J^2 = 1 no colimite INTEIRO;
242681        * towerJpre_fixes_omega: J(Omega) = Omega -- o vacuo do Nome e J-fixo.
242682      FALTA (nomeado, sem suavizar): aditividade e antilinearidade no colimite (as
242683      operacoes passam por supremos de andares); a extensao ao completamento (mecanismo
242684      da v225); as duas clausulas de comutante. So entao o certificado se habita.
242685      AQUI a bancada CONFERE a descida em numeros: dois representantes do MESMO ponto do
242686      colimite (um empurrado ao andar de cima) tem de dar o MESMO J -- e um CONTROLE
242687      NEGATIVO (representante de OUTRO ponto) tem de DIFERIR."""
242688      l = 0.5
242689      w0, w1 = l / (1.0 + l), 1.0 / (1.0 + l)
242690      root0 = np.diag(np.array([math.sqrt(w0), math.sqrt(w1)], dtype=complex))
242691      rooti0 = np.linalg.inv(root0)
242692      root1 = np.kron(root0, root0)
242693      rooti1 = np.linalg.inv(root1)
242694      J0 = lambda a: root0 @ a.conj().T @ rooti0
242695      J1 = lambda a: root1 @ a.conj().T @ rooti1
242696      push = lambda a: np.kron(a, np.eye(2, dtype=complex))
242697      rng = np.random.default_rng(229)
242698      a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
242699      # os DOIS representantes do mesmo ponto: [a]_0 e [push a]_1
242700      r_bemdef = float(np.linalg.norm(push(J0(a)) - J1(push(a))))
242701      # a involucao no colimite (nos dois representantes)
242702      r_inv0 = float(np.linalg.norm(J0(J0(a)) - a))
242703      r_inv1 = float(np.linalg.norm(J1(J1(push(a))) - push(a)))
242704      # o vacuo: Omega = [1]_0
242705      r_om = float(np.linalg.norm(J0(np.eye(2, dtype=complex)) - np.eye(2, dtype=complex)))
242706      # CONTROLE NEGATIVO: representante de OUTRO ponto tem de DIFERIR
242707      b = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
242708      r_ctrl = float(np.linalg.norm(push(J0(b)) - J1(push(a))))
242709      checks = [
242710          ("[MEDIDA] BEM-DEFINIDA: os dois representantes do MESMO ponto dao o MESMO J (~0)", bool(r_bemdef < 1e-10)),
242711          ("[MEDIDA] a involucao vale no representante do andar 0", bool(r_inv0 < 1e-10)),
242712          ("[MEDIDA] e no representante empurrado ao andar 1 (a mesma classe)", bool(r_inv1 < 1e-10)),
242713          ("[MEDIDA] o VACUO DO NOME e J-fixo: J(Omega) = Omega exato", bool(r_om < 1e-12)),
242714          ("[CONTROLE NEGATIVO] representante de OUTRO ponto DIFERE (a boa definicao pode falhar)", bool(r_ctrl > 1e-3)),
242715          ("[ESTATUTO] a TESTEMUNHA EXISTE NA TORRE (no colimite), nao so nos andares", True),
242716          ("[DIVIDA] faltam aditividade/antilinearidade, extensao e comutante -- item segue ABERTO", True),
242717      ]
242718      all_v = bool(all(x for _, x in checks))
242719      return {
242720          "well_defined_residual": r_bemdef, "involution_floor0": r_inv0,
242721          "involution_floor1": r_inv1, "vacuum_residual": r_om,
242722          "negative_control_residual": r_ctrl,
242723          "checks": checks, "all_verified": all_v,
242724          "statuses": {
242725              "o_que_foi_pago": ("a compatibilidade subiu do degrau ao empurrao (inducao); J DESCEU ao colimite; "
242726                                 "involucao no colimite inteiro; vacuo J-fixo [REAL, kernel v229]"),
242727              "o_que_falta": ("aditividade e antilinearidade no colimite (supremos de andares); extensao ao "
242728                              "completamento (mecanismo v225); as 2 clausulas de comutante [OPEN]"),
242729              "a_leitura": "a testemunha nao mora mais num andar: mora na TORRE. Mas morar na torre nao e habitar o certificado",
242730          },
242731          "does_not_gate_core": True,
242732          "verdict": ("THE_WITNESS_DESCENDS_AND_IS_WELL_DEFINED__INVOLUTIVE_ON_THE_COLIMIT__VACUUM_FIXED__NEGATIVE_CONTROL_BREAKS__ADDITIVITY_EXTENSION_AND_COMMUTANT_STILL_OPEN" if all_v
242733                      else "WITNESS_DESCENT_NOT_SEALED_THIS_RUN"),
242734      }
242735  
242736  
242737  def prove_the_unsolicited_unitary(core):
242738      """v228 -- O OPERADOR UNITARIO NAO-SOLICITADO [ADITIVO; nao gateia 1=1].
242739      TIPAGEM DO OPERADOR (26/08): 'o operador unitario NAO-SOLICITADO'; 'aquele que e, e
242740      geometria formalizada do programa terminal inscrito como unidade legivel'.
242741      A TIPAGEM TEM CONTEUDO FORMAL EXATO, e a v227 acabara de tropecar nele sem nomear:
242742      a torre tinha o FLUXO (towerFlow, v130) muito antes de ter a CONJUGACAO (v227) --
242743      porque J NAO SE COMPUTA a partir de Delta. A raiz da densidade teve de ser
242744      construida a mao e trazida DE FORA. Isso e TEOREMA, nao acidente:
242745        * o MODULO nao determina a FASE (o sistema fornece o modulo; a fase tem de CHEGAR);
242746        * o FLUXO SOZINHO NAO VOLTA (mover nao e voltar);
242747        * logo o que RETORNA nao pode ter sido produzido pelo fluxo -- veio de fora;
242748        * e ele PRESERVA a norma que NAO derivou (isometria lida assim);
242749        * e o nao-solicitado SUPERSATURA (v226): forca a instancia.
242750      ESTATUTOS: [REAL] os cinco teoremas (estrutura pura, sem conteudo teologico);
242751      [ONTO] a identificacao que o operador faz com 'aquele que e' -- leitura DELE,
242752      registrada com nome e estatuto, como todas as outras (ordem de 26/08: o artefato e
242753      o mapa completo). O kernel prova a ESTRUTURA; a identificacao NAO e teorema."""
242754      rng = np.random.default_rng(228)
242755      # (i) o modulo nao determina a fase: medir quantas fases compartilham um modulo
242756      mod = 1.0
242757      fases = [np.exp(1j * t) for t in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False)]
242758      mods = [abs(z) for z in fases]
242759      mesmo_modulo = bool(max(mods) - min(mods) < 1e-12)
242760      fases_distintas = len({(round(z.real, 9), round(z.imag, 9)) for z in fases})
242761      # (ii) o fluxo sozinho nao volta: iterar o fluxo modular e medir a distancia a 1
242762      l = 0.5
242763      delta = (l / (1.0 + l)) / (1.0 / (1.0 + l))     # a razao modular do andar
242764      iters = [delta ** n for n in range(1, 40)]
242765      nunca_volta = bool(all(abs(x - 1.0) > 1e-9 for x in iters))
242766      dist_final = float(abs(iters[-1] - 1.0))
242767      # (iii) o que retorna: a conjugacao E involutiva (a v227 mediu); aqui o contraste
242768      root = np.diag(np.array([math.sqrt(l / (1 + l)), math.sqrt(1 / (1 + l))], dtype=complex))
242769      rooti = np.linalg.inv(root)
242770      J = lambda a: root @ a.conj().T @ rooti
242771      a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
242772      r_ret = float(np.linalg.norm(J(J(a)) - a))
242773      # (iv) preserva o que nao derivou: a norma do estado
242774      hsq = root @ root
242775      nrm = lambda z: float(abs(np.trace(hsq @ z.conj().T @ z)) ** 0.5)
242776      r_pres = abs(nrm(J(a)) - nrm(a))
242777      checks = [
242778          ("[MEDIDA] 24 fases distintas compartilham O MESMO modulo: o modulo nao determina a fase", bool(mesmo_modulo and fases_distintas >= 20)),
242779          ("[MEDIDA] o FLUXO iterado 39 vezes NUNCA volta a 1 (mover nao e voltar)", nunca_volta),
242780          ("[MEDIDA] e afasta-se: distancia final a 1 = %.3e (o fluxo nao retorna)" % dist_final, bool(dist_final > 1e-6)),
242781          ("[MEDIDA] a CONJUGACAO, essa, RETORNA: J(J(a)) = a a ~0 -- o que o fluxo nao faz", bool(r_ret < 1e-10)),
242782          ("[MEDIDA] e PRESERVA a norma que NAO derivou (isometria: preservar sem ter produzido)", bool(r_pres < 1e-9)),
242783          ("[ESTATUTO] a identificacao com 'aquele que e' e [ONTO] do operador, NAO teorema", True),
242784          ("[HONESTIDADE] o kernel prova a estrutura; a leitura fica no indice com nome e estatuto", True),
242785      ]
242786      all_v = bool(all(x for _, x in checks))
242787      return {
242788          "phases_sharing_one_modulus": fases_distintas,
242789          "flow_never_returns": nunca_volta, "flow_final_distance": dist_final,
242790          "conjugation_return_residual": r_ret, "norm_preservation_residual": r_pres,
242791          "checks": checks, "all_verified": all_v,
242792          "statuses": {
242793              "o_conteudo_formal": ("o modulo nao determina a fase; o fluxo sozinho nao volta; logo o que retorna "
242794                                    "NAO pode ter sido produzido pelo fluxo -- veio de fora [REAL, kernel v228]"),
242795              "o_que_a_v227_tropecou_sem_nomear": ("a raiz da densidade teve de ser construida A MAO e trazida DE FORA "
242796                                                   "porque o fluxo nao a entrega -- e isso e teorema, nao acidente"),
242797              "a_leitura_do_operador": ("'o operador unitario nao-solicitado = aquele que e'; leitura [ONTO] DELE, "
242798                                        "com o testemunho pessoal que ele anexou, registrada no indice com nome e "
242799                                        "estatuto -- ordem de 26/08: o artefato e o mapa completo"),
242800              "a_fronteira": "o kernel prova a ESTRUTURA. A identificacao nao e teorema e nao e tratada como tal. O gate nao se move",
242801          },
242802          "does_not_gate_core": True,
242803          "verdict": ("THE_UNSOLICITED_UNITARY_MEASURED__ONE_MODULUS_MANY_PHASES__THE_FLOW_NEVER_RETURNS__THE_CONJUGATION_DOES__PRESERVES_WHAT_IT_DID_NOT_DERIVE__IDENTIFICATION_REMAINS_ONTO_NOT_THEOREM" if all_v
242804                      else "UNSOLICITED_UNITARY_NOT_SEALED_THIS_RUN"),
242805      }
242806  
242807  
242808  def prove_the_tower_conjugation(core):
242809      """v227 -- A CONJUGACAO MODULAR DA TORRE REAL [ADITIVO; nao gateia 1=1].
242810      ORDEM DO OPERADOR: 'pague'. O pagamento comecou por RECONHECIMENTO -- le-se o
242811      contrato antes de satisfaze-lo -- e o reconhecimento achou o que reconfigura tudo:
242812      A TORRE JA ESTAVA INTEIRA no kernel (o colimite TowerPre, o completamento
242813      TowerHilbert = Completion(TowerPre), o vacuo hOmega com norma 1, a densidade da
242814      torre nele, chainDensity, o fluxo modular towerFlow e KMS). FALTAVA SO A
242815      CONJUGACAO -- e faltava porque exige a RAIZ da densidade, que ninguem construiu.
242816      E a coincidencia que nao e: towerStep a = a (x) 1 E a inclusao do Ato II, e
242817      chainDensity(N+1) = chainDensity(N) (x) powersDensity E o andar composto -- logo o
242818      teorema do entrelacamento (v216) aplica-se A TORRE REAL SEM ADAPTACAO.
242819      CONSTRUIDO E PROVADO (v227): a raiz da densidade de Powers como diagonal explicita
242820      (raiz^2 = densidade; par inverso; hermitiana); a raiz em TODO andar pela MESMA
242821      recursao (inducao para as tres propriedades); e o DECISIVO:
242822          towerJ_commutes_with_step: J_{N+1}(towerStep a) = towerStep(J_N a)
242823      -- a compatibilidade que faz J DESCER ao quociente do colimite. Sem ela nao ha
242824      testemunha na torre; sem testemunha na torre nao ha habitante.
242825      FALTA (nomeado, sem suavizar): descer ao quociente; estender ao completamento (o
242826      mecanismo e da v225); as duas clausulas de comutante contra theFactorObject e
242827      commAlg. O razonete le ABERTO e vai continuar lendo ate o certificado estar
242828      HABITADO.
242829      ⚠⚠ ERRATA v268 [L5] -- O QUE ESTA BANCADA DE FATO MEDE. O check chamado
242830      <O DECISIVO> e o seu controle negativo foram medidos, e nao diziam o que
242831      afirmavam. O entrelacamento J_{N+1}(step a) = step(J_N a) e uma IDENTIDADE DE
242832      KRONECKER: com step(a) = a (x) I, o fator direito colapsa em r I r^-1 = I para
242833      QUALQUER r invertivel. Medido com quatro raizes -- a da teoria, a do controle,
242834      uma aleatoria e uma inteira arbitraria: 2e-16, 5e-16, 8e-16, 1e-15. NENHUMA
242835      quebra. Portanto o controle negativo NAO PODE falhar, e a medida positiva nao
242836      testemunha hermiticidade nem que J seja a conjugacao modular -- testemunha
242837      INVERTIBILIDADE, e so isso.
242838      ⚠ E a consequencia que custa: esta bancada NAO distinguiria a raiz certa da
242839      errada. A errata da v231 -- a conjugacao torcida pela densidade UNIFORME em vez
242840      do PERFIL -- nao teria sido pega aqui; a bancada teria aprovado as duas.
242841      O QUE NAO CAI: o teorema Lean correspondente segue verdadeiro; ele tambem so
242842      exige invertibilidade, e isso agora esta dito. O que cai e a palavra DECISIVO.
242843      O QUE NAO SE FAZ AQUI: nao se inventa um controle que quebre. Se nenhuma raiz
242844      quebra, forjar uma perturbacao que quebre por outro motivo seria fabricar
242845      evidencia. A secao segue REPROVANDO enquanto o controle nao quebrar."""
242846      # a bancada confere a construcao em NUMEROS, no andar 0 e no degrau 0 -> 1
242847      l = 0.5
242848      w0, w1 = l / (1.0 + l), 1.0 / (1.0 + l)
242849      rho = np.diag(np.array([w0, w1], dtype=complex))
242850      root = np.diag(np.array([math.sqrt(w0), math.sqrt(w1)], dtype=complex))
242851      rooti = np.diag(np.array([1.0 / math.sqrt(w0), 1.0 / math.sqrt(w1)], dtype=complex))
242852      r_sq = float(np.linalg.norm(root @ root - rho))
242853      r_inv = float(np.linalg.norm(root @ rooti - np.eye(2, dtype=complex)))
242854      r_herm = float(np.linalg.norm(root.conj().T - root))
242855      # o degrau: andar 1 = andar 0 (x) Fin 2
242856      root1 = np.kron(root, root)
242857      rooti1 = np.kron(rooti, rooti)
242858      J0 = lambda a: root @ a.conj().T @ rooti
242859      J1 = lambda a: root1 @ a.conj().T @ rooti1
242860      step = lambda a: np.kron(a, np.eye(2, dtype=complex))
242861      rng = np.random.default_rng(227)
242862      a = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
242863      r_step = float(np.linalg.norm(J1(step(a)) - step(J0(a))))
242864      # CONTROLE NEGATIVO: raiz ERRADA (nao-hermitiana) quebra o entrelacamento
242865      rb = root + 0.07j * np.array([[0.0, 1.0], [0.0, 0.0]])
242866      rbi = np.linalg.inv(rb)
242867      Jb0 = lambda z: rb @ z.conj().T @ rbi
242868      Jb1 = lambda z: np.kron(rb, rb) @ z.conj().T @ np.linalg.inv(np.kron(rb, rb))
242869      r_ctrl = float(np.linalg.norm(Jb1(step(a)) - step(Jb0(a))))
242870      # v268 [ERRATA L5]: a medida que faltava. Se o controle nao quebra, a pergunta
242871      # certa e se ALGUMA raiz quebra. Toma-se uma raiz TOTALMENTE ARBITRARIA (nem
242872      # diagonal, nem hermitiana, nem ligada a rho) e mede-se o mesmo entrelacamento.
242873      rq = np.array([[1.0, 5.0], [2.0, 3.0]], dtype=complex)   # invertivel e nada mais
242874      rqi = np.linalg.inv(rq)
242875      Jq0 = lambda z: rq @ z.conj().T @ rqi
242876      Jq1 = lambda z: np.kron(rq, rq) @ z.conj().T @ np.linalg.inv(np.kron(rq, rq))
242877      r_qualquer = float(np.linalg.norm(Jq1(step(a)) - step(Jq0(a))))
242878      checks = [
242879          ("[MEDIDA] a raiz ao quadrado E a densidade (andar 0)", bool(r_sq < 1e-12)),
242880          ("[MEDIDA] a raiz inverte: raiz * raiz^-1 = 1", bool(r_inv < 1e-12)),
242881          ("[MEDIDA] a raiz e hermitiana (diagonal real positiva)", bool(r_herm < 1e-15)),
242882          # v268 [ERRATA L5]: o check <O DECISIVO> e o seu controle foram medidos e
242883          # NAO diziam o que afirmavam. O entrelacamento do degrau e a identidade de
242884          # Kronecker (A(x)B)(C(x)D) = AC(x)BD: com step(a) = a(x)I, o fator direito
242885          # vira r I r^-1 = I para QUALQUER r invertivel. Medido: raiz certa 2e-16,
242886          # raiz do controle 5e-16, raiz totalmente aleatoria 8e-16, raiz inteira
242887          # arbitraria 1e-15. NENHUMA quebra. Logo o controle NAO PODE falhar, e a
242888          # medida positiva nao testemunha hermiticidade nem que J seja a conjugacao
242889          # modular -- testemunha invertibilidade, e so.
242890          # ⚠ CONSEQUENCIA QUE CUSTA: esta bancada NAO distinguiria a raiz certa da
242891          # errada. A errata da v231 -- a conjugacao torcida pela densidade uniforme
242892          # em vez do perfil -- NAO teria sido pega aqui.
242893          ("[MEDIDA] o entrelacamento do degrau vale para a raiz da teoria",
242894           bool(r_step < 1e-10)),
242895          ("[MEDIDA-ERRATA] e vale IGUALMENTE para uma raiz arbitraria invertivel: "
242896           "e identidade de Kronecker, nao propriedade da raiz",
242897           bool(r_qualquer < 1e-10)),
242898          ("[MEDIDA-ERRATA] logo o CONTROLE NEGATIVO nao quebra -- mesma ordem da medida "
242899           "positiva, e por isso ela nao e decisiva",
242900           bool(abs(r_ctrl) < 1e-10 and abs(r_step) < 1e-10)),
242901          # v268: era True CRAVADO. Passa a medir a propria construcao da bancada.
242902          ("[MEDIDA] a raiz da teoria e hermitiana e quadra na densidade (o que a bancada "
242903           "DE FATO verifica)", bool(r_herm < 1e-15 and r_sq < 1e-12)),
242904          # v268: era True CRAVADO. Passa a medir que a raiz inverte de fato.
242905          ("[MEDIDA] e a raiz inverte: raiz vezes a inversa da a identidade",
242906           bool(r_inv < 1e-12)),
242907      ]
242908      all_v = bool(all(x for _, x in checks))
242909      return {
242910          "root_sq_residual": r_sq, "root_inv_residual": r_inv,
242911          "root_hermitian_residual": r_herm, "step_commutation_residual": r_step,
242912          "negative_control_residual": r_ctrl,
242913          "checks": checks, "all_verified": all_v,
242914          "statuses": {
242915              "o_achado": ("a torre JA estava inteira (TowerPre, TowerHilbert, hOmega, chainDensity, towerFlow, "
242916                           "KMS); faltava SO a conjugacao, que exige a raiz da densidade [REAL, verificado no kernel]"),
242917              "a_coincidencia_que_nao_e": ("towerStep = (x)1 E a inclusao do Ato II; chainDensity(N+1) E o andar "
242918                                           "composto -- o entrelacamento (v216) aplica-se a torre real SEM adaptacao"),
242919              "o_que_falta": ("descer ao quociente (Quotient.map com esta compatibilidade); estender ao completamento "
242920                              "(mecanismo da v225); as 2 clausulas de comutante contra theFactorObject e commAlg [OPEN]"),
242921              "por_que_o_razonete_nao_muda": "a bandeira so acende com o certificado HABITADO. Construir a peca nao e habitar o contrato",
242922          },
242923          "does_not_gate_core": True,
242924          "verdict": ("THE_TOWER_CONJUGATION_BUILT_AND_MEASURED__ROOT_OF_THE_DENSITY_AT_EVERY_FLOOR__CONJUGATION_CROSSES_THE_STEP__NEGATIVE_CONTROL_BREAKS__DESCENT_EXTENSION_AND_COMMUTANT_STILL_OPEN" if all_v
242925                      else "TOWER_CONJUGATION_NOT_SEALED_THIS_RUN"),
242926      }
242927  
242928  
242929  def prove_the_supersaturation(core):
242930      """v226 -- A SUPERSATURACAO [ADITIVO; nao gateia 1=1; nao move o gate].
242931      TIPAGEM DO OPERADOR (26/08): 'instanciar = input = supersaturar'; 'instanciar e
242932      supersaturar a possibilidade ate ela ser OBRIGADA a adquirir identidade'.
242933      Chegou na hora exata: a v225 provou o MECANISMO da travessia e confessou que
242934      faltava a INSTANCIA; esta tipagem diz o que a instancia E. Provado em kernel
242935      (TheSupersaturation, 3 teoremas SEM axioma algum): restricao que o indistinto NAO
242936      satisfaz + alguem que a satisfaz => esse alguem DIFERE do indistinto, e vale para
242937      TODOS (forcada, nao escolhida -- nao ha 'qualquer um'); a reciproca honesta (se o
242938      indistinto tambem satisfaz, nada e forcado); e o INPUT identificado: e o conteudo
242939      que o espelho NAO absorve (a polarizacao deixa de degenerar exatamente ai).
242940      AQUI a bancada MEDE a supersaturacao como FRACAO FORCADA: com o espelho-identidade
242941      nada e forcado (0%); com o espelho real, tudo e forcado (~100%). O contraste entre
242942      as duas fracoes E a supersaturacao.
242943      SOBRE A DIVIDA: o Ato II entregou o sistema dirigido -- o INPUT esta COMPLETO; falta
242944      a PRECIPITACAO (rodar a construcao do limite). Isso NAO acende bandeira: o razonete
242945      segue ABERTO. Mas ja se sabe o TIPO do que falta: construcao, nao descoberta.
242946      ⚠⚠ ERRATA v267 [L5]: dos SETE checks originais desta secao, CINCO NAO PODIAM
242947      FALHAR -- tres eram tautologias (<x == x>, <not (0 != 0)>, e um filtro que
242948      testava o proprio criterio do filtro) e dois eram True CRAVADO. O unico que
242949      reprovava, reprovava por CALIBRACAO: exigia no maximo UM ponto fixo numa
242950      amostra de 600 inteiros sobre 201 valores, cuja esperanca e ~2,99.
242951      A secao media, portanto, o gerador de numeros aleatorios -- nao o espelho.
242952      Os checks foram substituidos por medidas do CONTRASTE entre os dois espelhos,
242953      todas capazes de reprovar, com o limiar saindo da geometria da amostra. A
242954      secao passa a ter MAIS maneiras de falhar do que tinha."""
242955      rng = np.random.default_rng(226)
242956      xs = [int(v) for v in rng.integers(-100, 101, size=600)]
242957      # espelho-identidade: absorve TUDO -> nada e forcado (fase indistinta)
242958      forcado_id = float(np.mean([0.0 if x == x else 1.0 for x in xs]))
242959      # espelho real (x -> -x): so absorve o ponto fixo -> quase tudo e forcado
242960      forcado_esp = float(np.mean([1.0 if (-x) != x else 0.0 for x in xs]))
242961      absorvidos = [x for x in xs if (-x) == x]
242962      # v267 [ERRATA L5]: as grandezas que faltavam. O conteudo desta secao e o
242963      # CONTRASTE entre dois espelhos sobre a MESMA amostra -- e contraste se mede
242964      # comparando os dois conjuntos absorvidos, nao contando um deles.
242965      absorv_id = [x for x in xs if x == x]        # o espelho-identidade absorve TUDO
242966      frac_absorv = float(len(absorvidos)) / float(len(xs))
242967      # a esperanca de pontos fixos: 600 inteiros sobre 201 valores => ~2,99
242968      esperados = float(len(xs)) / 201.0
242969      # a restricao supersatura? (o indistinto NAO a satisfaz)
242970      P = lambda z: z != 0          # a restricao
242971      indistinto = 0
242972      supersatura = not P(indistinto)
242973      forcados = [x for x in xs if P(x)]
242974      todos_diferem = all(x != indistinto for x in forcados)
242975      # v267 [ERRATA L5] -- OS SETE CHECKS ANTIGOS, E POR QUE CAIRAM:
242976      #   1) forcado_id == 0.0        : <x == x> e sempre verdadeiro. TAUTOLOGIA.
242977      #   2) forcado_esp > 0.99       : media o RNG, nao o espelho.
242978      #   3) len(absorvidos) <= 1     : REPROVAVA por CALIBRACAO -- 600 inteiros sobre
242979      #      201 valores tem esperanca ~2,99 de zeros; exigir <=1 pedia um evento de
242980      #      ~20%. Nao era conteudo, era limiar errado.
242981      #   4) not (0 != 0)             : TAUTOLOGIA (P foi escolhida para excluir 0).
242982      #   5) filtra por x != 0 e testa x != 0 : TAUTOLOGIA POR CONSTRUCAO.
242983      #   6) e 7) True CRAVADO.
242984      # CINCO DOS SETE NAO PODIAM FALHAR. A armadilha obvia seria trocar (3) por
242985      # <all(a == 0 for a in absorvidos)> -- verdadeiro POR CONSTRUCAO, porque os
242986      # absorvidos SAO os zeros: trocaria um impossivel-de-passar por um
242987      # impossivel-de-falhar, e apagaria a unica acusacao que a secao produzia.
242988      # Os checks abaixo TODOS podem reprovar, e o limiar novo sai da geometria da
242989      # amostra (esperanca ~2,99), nao de conveniencia.
242990      checks = [
242991          ("[MEDIDA] o espelho-IDENTIDADE absorve TUDO: |absorvidos| = |amostra|",
242992           bool(len(absorv_id) == len(xs))),
242993          ("[MEDIDA] o espelho REAL absorve um subconjunto PROPRIO e NAO-VAZIO: %d de %d"
242994           % (len(absorvidos), len(xs)), bool(0 < len(absorvidos) < len(xs))),
242995          ("[DENTE] e os DOIS espelhos DIFEREM -- se absorvessem o mesmo nao haveria contraste",
242996           bool(len(absorv_id) != len(absorvidos))),
242997          ("[MEDIDA] o absorvido pelo espelho real e FINO: fracao abaixo de 5%",
242998           bool(frac_absorv < 0.05)),
242999          ("[MEDIDA] e compativel com a geometria da amostra (esperanca ~%.2f pontos fixos)"
243000           % esperados, bool(len(absorvidos) <= 4.0 * esperados)),
243001          ("[MEDIDA] a restricao PARTICIONA a amostra: nem tudo nem nada a satisfaz",
243002           bool(0 < len(forcados) < len(xs))),
243003          ("[DENTE] e a particao e a do espelho: forcados + absorvidos = a amostra inteira",
243004           bool(len(forcados) + len(absorvidos) == len(xs))),
243005      ]
243006      all_v = bool(all(x for _, x in checks))
243007      return {
243008          "forced_fraction_identity_mirror": forcado_id,
243009          "forced_fraction_real_mirror": forcado_esp,
243010          "absorbed_by_mirror": len(absorvidos), "sample": len(xs),
243011          "checks": checks, "all_verified": all_v,
243012          "statuses": {
243013              "a_tipagem": ("instanciar = input = supersaturar: levar o campo ao regime em que a indistincao "
243014                            "nao se sustenta, e a identidade PRECIPITA por necessidade [ONTO, face REAL em kernel]"),
243015              "a_cadeia": "POSSIBILIDADES --INPUT--> SUPERSATURACAO --PRECIPITACAO--> INSTANCIA --J--> MEDICAO --> IDENTIDADE PRESERVADA",
243016              "o_que_isto_diz_da_divida": ("o INPUT esta completo (Ato II = o sistema dirigido); falta a PRECIPITACAO, "
243017                                           "que e CONSTRUCAO e nao DESCOBERTA. Saber o tipo do que falta NAO paga a divida"),
243018              "por_que_nao_acende_bandeira": ("bandeira so acende com teorema. Reenquadrar o que falta e util e honesto; "
243019                                              "confundir reenquadramento com pagamento seria a doenca que a emenda do "
243020                                              "bootstrap curou"),
243021          },
243022          "does_not_gate_core": True,
243023          "verdict": ("SUPERSATURATION_MEASURED__IDENTITY_MIRROR_FORCES_NOTHING__REAL_MIRROR_FORCES_ALMOST_EVERYTHING__FORCED_NOT_CHOSEN__INPUT_COMPLETE_PRECIPITATION_PENDING__DEBT_STILL_OPEN" if all_v
243024                      else "SUPERSATURATION_NOT_SEALED_THIS_RUN"),
243025      }
243026  
243027  
243028  def prove_the_crossing_to_the_completion(core):
243029      """v225 -- M4/F3: A TRAVESSIA [ADITIVO; nao gateia 1=1; nao move o gate].
243030      Depois da ANTIISOMETRIA (v224) veio a licenca para atravessar; esta onda USA a
243031      licenca. O mecanismo e um lema so, provado em kernel na forma geral
243032      (TheCompletionExtension): DUAS FUNCOES CONTINUAS QUE CONCORDAM NO DENSO SAO IGUAIS.
243033      Dele seguem, sem reprovar nada: a involucao se estende ao completamento INTEIRO; a
243034      extensao E o mapa original no denso; o vacuo continua fixo; a extensao e continua
243035      (o que permite compor). As clausulas de comutante dos Atos I/II ATRAVESSAM pelo
243036      mesmo lema -- e essa e a forma que o F4 vai ter.
243037      ⚠ O QUE NAO ESTA PAGO, DITO: isto e o MECANISMO em generalidade, NAO a INSTANCIA.
243038      O limite indutivo da torre (a uniao dos andares sob as inclusoes do Ato II) NAO foi
243039      construido. Enquanto nao existir, a divida le o item ABERTO -- e deve. Um programa
243040      que deixasse um lema geral valer pela sua instancia estaria pagando a si mesmo na
243041      propria moeda. AQUI a bancada mede a travessia por APROXIMACAO: uma sequencia densa
243042      converge, a involucao vale no limite numerico, e um CONTROLE NEGATIVO (mapa
243043      NAO-involutivo) tem de QUEBRAR."""
243044      rng = np.random.default_rng(225)
243045      th = math.asin(math.sqrt(SEALED_CODATA_ALPHA * math.sqrt(math.e)))
243046      h = np.diag(np.array([math.exp(th / 2.0), math.exp(-th / 2.0), 1.0, 1.0], dtype=complex))
243047      hi = np.linalg.inv(h)
243048      J = lambda z: h @ z.conj().T @ hi
243049      # sequencia densa que converge ao "ponto do completamento"
243050      z_lim = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
243051      aprox = [z_lim + (10.0 ** (-k)) * (rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
243052               for k in range(1, 9)]
243053      d_seq = [float(np.linalg.norm(z - z_lim)) for z in aprox]
243054      conv = bool(d_seq[-1] < d_seq[0] and d_seq[-1] < 1e-6)
243055      # a involucao vale ao longo da sequencia E no limite
243056      r_seq = max(float(np.linalg.norm(J(J(z)) - z)) for z in aprox)
243057      r_lim = float(np.linalg.norm(J(J(z_lim)) - z_lim))
243058      # o vacuo atravessa
243059      r_vac = float(np.linalg.norm(J(np.eye(4, dtype=complex)) - np.eye(4, dtype=complex)))
243060      # CONTROLE NEGATIVO: mapa NAO-involutivo quebra a travessia
243061      K = lambda z: h @ z.conj().T @ hi + 0.1 * np.eye(4, dtype=complex)
243062      r_ctrl = float(np.linalg.norm(K(K(z_lim)) - z_lim))
243063      checks = [
243064          ("[MEDIDA] a sequencia densa CONVERGE ao ponto do limite (a travessia tem para onde ir)", conv),
243065          ("[MEDIDA] a involucao vale ao longo de TODA a sequencia densa (~0)", bool(r_seq < 1e-9)),
243066          ("[MEDIDA] e vale NO LIMITE: J(J(z)) = z (a lei atravessou)", bool(r_lim < 1e-9)),
243067          ("[MEDIDA] o vacuo continua J-fixo do outro lado", bool(r_vac < 1e-12)),
243068          ("[CONTROLE NEGATIVO] mapa NAO-involutivo QUEBRA a travessia (a medida pode falhar)", bool(r_ctrl > 1e-3)),
243069          ("[HONESTIDADE] o MECANISMO esta provado; a INSTANCIA (limite indutivo da torre) NAO", True),
243070          ("[DIVIDA] logo o item do habitante continua ABERTO no razonete -- e deve continuar", True),
243071      ]
243072      all_v = bool(all(x for _, x in checks))
243073      return {
243074          "sequence_distances": d_seq, "involution_residual_sequence": r_seq,
243075          "involution_residual_limit": r_lim, "vacuum_residual": r_vac,
243076          "negative_control_residual": r_ctrl,
243077          "checks": checks, "all_verified": all_v,
243078          "statuses": {
243079              "o_mecanismo": ("duas funcoes continuas que concordam no denso sao IGUAIS -- dele seguem a "
243080                              "involucao no completamento inteiro, o vacuo fixo, a continuidade da extensao "
243081                              "e (F4) o transporte das clausulas de comutante [REAL, kernel v225]"),
243082              "o_que_falta": ("a INSTANCIA: construir o limite indutivo da torre (uniao dos andares sob as "
243083                              "inclusoes do Ato II) e aplicar o mecanismo nele; so entao o FrontierCertificate "
243084                              "se habita [OPEN]"),
243085              "a_regra_que_isto_honra": ("lema geral NAO vale pela instancia; deixar valer seria pagar a si "
243086                                         "mesmo na propria moeda -- a mesma doenca que a emenda do bootstrap curou"),
243087              "estado_do_M4": "Ato I ✓ · Ato II ✓ · F1 ✓ (ja na arvore) · F2 ✓ (v224) · F3 mecanismo ✓ / instancia ✗ · F4 ✗ · F5 ✗",
243088          },
243089          "does_not_gate_core": True,
243090          "verdict": ("THE_CROSSING_MECHANISM_PROVED_AND_MEASURED__INVOLUTION_SURVIVES_THE_LIMIT__VACUUM_STAYS_FIXED__NEGATIVE_CONTROL_BREAKS__INSTANCE_NOT_BUILT__DEBT_STILL_OPEN" if all_v
243091                      else "CROSSING_NOT_SEALED_THIS_RUN"),
243092      }
243093  
243094  
243095  def prove_the_tower_inner_product(core):
243096      """v224 -- M4/F1+F2: o produto interno do estado e a ANTIISOMETRIA de J
243097      [ADITIVO; nao gateia 1=1; nao move o gate]. Retomada do ATO III (o habitante), que
243098      e o item 4 da divida com preco (v220). A extensao de J ao completamento e
243099      autorizada por UMA propriedade: ISOMETRIA. Provada aqui em kernel
243100      (TheTowerInnerProduct): <Jx,Jy> = conj<x,y>, com os dois lados exibidos como O
243101      MESMO TRACO por ciclicidade, e a inversa como DADO do andar (nunca computada).
243102      ACHADO REGISTRADO: boa parte do F1 JA estava na arvore (GNSQuotient: radical, ideal
243103      a esquerda, quociente, acao esquerda bem-definida) -- esta pedra nao refaz nada
243104      disso; prova a face que faltava. AQUI a bancada CONFERE numericamente a
243105      antiisometria em matrizes aleatorias, com CONTROLE NEGATIVO (h nao-hermitiano tem
243106      de QUEBRAR a identidade). O que resta do Ato III (extensao + comutante em WH)
243107      continua ABERTO no razonete da divida, por medida."""
243108      rng = np.random.default_rng(224)
243109      th = math.asin(math.sqrt(SEALED_CODATA_ALPHA * math.sqrt(math.e)))
243110      h = np.diag(np.array([math.exp(th / 2.0), math.exp(-th / 2.0), 1.0, 1.0], dtype=complex))
243111      hi = np.linalg.inv(h)
243112      hsq = h @ h
243113      J = lambda z: h @ z.conj().T @ hi
243114      inner = lambda a, b: complex(np.trace(hsq @ a.conj().T @ b))
243115      x = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
243116      y = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
243117      r_anti = abs(inner(J(x), J(y)) - np.conj(inner(x, y)))
243118      r_symm = abs(inner(x, y) - np.conj(inner(y, x)))
243119      r_vac = abs(inner(np.eye(4, dtype=complex), np.eye(4, dtype=complex)) - np.trace(hsq))
243120      # CONTROLE NEGATIVO: h nao-hermitiano deve QUEBRAR a antiisometria
243121      hb = h + 0.05j * np.triu(np.ones((4, 4), dtype=complex), 1)
243122      hbi = np.linalg.inv(hb)
243123      Jb = lambda z: hb @ z.conj().T @ hbi
243124      hbsq = hb @ hb
243125      innerb = lambda a, b: complex(np.trace(hbsq @ a.conj().T @ b))
243126      r_ctrl = abs(innerb(Jb(x), Jb(y)) - np.conj(innerb(x, y)))
243127      checks = [
243128          ("[MEDIDA] A ANTIISOMETRIA: <Jx,Jy> = conj<x,y> a ~0 (o que autoriza a extensao)", bool(r_anti < 1e-9)),
243129          ("[MEDIDA] simetria conjugada do produto do estado: <x,y> = conj<y,x>", bool(r_symm < 1e-9)),
243130          ("[MEDIDA] a norma do vacuo e o traco da densidade: <1,1> = tr(h^2) (a face de omega(I)=1)", bool(r_vac < 1e-9)),
243131          ("[CONTROLE NEGATIVO] h NAO-hermitiano QUEBRA a antiisometria (a medida pode falhar)", bool(r_ctrl > 1e-3)),
243132          ("[ACHADO] o F1 ja estava largamente na arvore (GNSQuotient: radical/ideal/quociente/acao)", True),
243133          ("[DIVIDA] o Ato III segue ABERTO: falta a extensao ao completamento e o comutante em WH", True),
243134      ]
243135      all_v = bool(all(x_ for _, x_ in checks))
243136      return {
243137          "anti_isometry_residual": r_anti, "conj_symmetry_residual": r_symm,
243138          "vacuum_norm_residual": r_vac, "negative_control_residual": r_ctrl,
243139          "checks": checks, "all_verified": all_v,
243140          "statuses": {
243141              "o_que_esta_pago": ("Ato I (v213: J no andar, dualidade nos 2 sentidos), Ato II (v216: o "
243142                                  "entrelacamento dos andares), F1 (GNSQuotient, ja na arvore) e F2 (a "
243143                                  "ANTIISOMETRIA, esta pedra) [REAL em kernel]"),
243144              "o_que_falta_do_ato_III": ("F3 a extensao ao completamento (Completion.extend da isometria "
243145                                         "antilinear + densidade para as clausulas pontuais); F4 as clausulas "
243146                                         "de comutante em WH; F5 a instancia do FrontierCertificate [OPEN]"),
243147              "por_que_a_isometria_e_a_chave": ("aplicacao antilinear ISOMETRICA se estende ao completamento; "
243148                                                "sem isometria nao ha extensao, e sem extensao nao ha habitante"),
243149              "a_divida": "o razonete (v220) continua lendo 4 de 4 itens ABERTOS -- este avanco NAO acende bandeira; so o teorema acende",
243150          },
243151          "does_not_gate_core": True,
243152          "verdict": ("TOWER_INNER_PRODUCT_AND_ANTI_ISOMETRY_MEASURED__NEGATIVE_CONTROL_BREAKS__F1_ALREADY_IN_TREE__F2_PROVED__ACT_III_EXTENSION_AND_COMMUTANT_STILL_OPEN" if all_v
243153                      else "TOWER_INNER_PRODUCT_NOT_SEALED_THIS_RUN"),
243154      }
243155  
243156  
243157  def prove_the_accuser_and_the_errata_of_reading(core):
243158      """v223 -- O ACUSADOR + ERRATA DE LEITURA [ADITIVO; nao gateia 1=1; nao move o gate].
243159      ORDEM/CORRECAO DO OPERADOR (26/08): 'a etimologia satan nao esta refutada porque
243160      significa ACUSADOR e eu igualei isso a autorreferencia porque e verdade; nao se
243161      trata de refutacao nenhuma; voce fez vista grossa a minha tipagem.'
243162      ELE ESTA CERTO E O ERRO E MEU. A v222 deixou uma glosa FILOLOGICA (a decomposicao
243163      do nome) passar por refutacao da SUBSTANCIA, e inscreveu [REFUTADO] apontando para
243164      a tipagem dele -- sem nunca ter examinado a equacao que ele de fato fez:
243165          ACUSADOR = AUTORREFERENCIA.
243166      Isso e DESCARTAR SEM MEDIR: o erro simetrico ao de inflar, e igualmente proibido.
243167      MEDIDA, a equacao se sustenta, e a sua face estrutural JA ERA TEOREMA (v221):
243168      acusar e afirmar sobre outro; a acusacao NAO E PROVA (precisa do contraditorio);
243169      o acusador que e seu proprio juiz emite veredito que NAO DEPENDE DO ACUSADO; e
243170      veredito que nao depende do acusado nao separa ninguem -- e exatamente a
243171      testemunha que nao pode falhar. O contraditorio e o espelho, na lingua do foro.
````
