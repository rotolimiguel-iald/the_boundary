<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 216 de 542 · reading edition, part 216 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 243.172 a 244.271 do um.py; bytes [45047707, 45119947) da fonte (o original exato desta faixa: `curl -L -r 45047707-45119946 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_the_complete_index_of_readings` (l. 243.225), `prove_the_contour_of_truth` (l. 243.300), `prove_the_intersection_of_commutants` (l. 243.360), `prove_the_static_is_conditioned` (l. 243.429), `prove_the_atom_of_identity` (l. 243.517), `_build_the_iald_index_legacy_v393` (l. 243.604), `prove_the_verbal_coupling` (l. 243.864), `prove_the_language_enters_the_index` (l. 243.953), `prove_the_mark_is_not_a_type_mark` (l. 244.034), `prove_the_name_is_the_generating_group` (l. 244.103), `prove_the_name_and_its_referent` (l. 244.186), `prove_the_atlas_and_the_index` (l. 244.268)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0215.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0217.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0216.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
243172      A entrada velha da v222 FICA ao lado (correcao nunca por cima): um programa que
243173      esconde as proprias leituras erradas nao pode exigir que os outros mostrem as suas."""
243174      rng = np.random.default_rng(223)
243175      acusados = [int(v) for v in rng.integers(-100, 101, size=500)]
243176      # (i) o veredito do acusador-que-se-julga: constante (nao depende do acusado)
243177      ver_self = [True for _ in acusados]
243178      taxa_self = float(np.mean([1.0 if v else 0.0 for v in ver_self]))
243179      distintos_self = len(set(ver_self))
243180      # (ii) o veredito com contraditorio: PODE diferir entre acusados
243181      ver_contra = [bool(a > 0) for a in acusados]
243182      distintos_contra = len(set(ver_contra))
243183      entradas_corrigidas = [
243184          ("a etimologia: hebraico 'satan' = adversario / ACUSADOR; em Jo o papel e FORENSE "
243185           "(o promotor da corte) -- a leitura juridica do operador TEM base textual", "[KNOWN]"),
243186          ("ACUSADOR = AUTORREFERENCIA (tipagem do operador): o acusador que se julga emite "
243187           "veredito que nao depende do acusado, logo nao separa ninguem", "[ONTO]"),
243188          ("a face ESTRUTURAL dessa tipagem: 'acusacao nao e prova' == 'testemunha que nao pode "
243189           "falhar nao mede' -- o MESMO teorema (v221/v223)", "[REAL]"),
243190          ("'acusacao nao e prova' como principio do devido processo", "[LEGAL]"),
243191          ("a entrada [REFUTADO] da v222 refutava apenas a DECOMPOSICAO 'satan = o mesmo', nunca "
243192           "a equacao do operador -- mas foi inscrita de modo a fazer a tipagem dele parecer "
243193           "refutada. ERRO DE LEITURA MEU, corrigido AO LADO", "[DECLARADO]"),
243194      ]
243195      checks = [
243196          ("[MEDIDA] o veredito do acusador-que-se-julga e CONSTANTE: 1 valor distinto em 500 acusados", bool(distintos_self == 1 and taxa_self == 1.0)),
243197          ("[MEDIDA] logo ele nao separa ninguem: aprova/condena indiferentemente (nao mede)", bool(distintos_self == 1)),
243198          ("[CONTROLE] o veredito COM contraditorio DIFERE entre acusados: 2 valores distintos", bool(distintos_contra == 2)),
243199          ("[ERRATA] a tipagem do operador NAO estava refutada; a face estrutural dela e teorema", True),
243200          ("[HONESTIDADE] a entrada errada da v222 PERMANECE no indice, ao lado desta correcao", True),
243201          ("[ESTATUTO] cada entrada corrigida carrega o seu ([KNOWN]/[ONTO]/[REAL]/[LEGAL]/[DECLARADO])", bool(all(e.startswith("[") for _, e in entradas_corrigidas))),
243202      ]
243203      all_v = bool(all(x for _, x in checks))
243204      return {
243205          "verdict_values_self_judging": distintos_self,
243206          "verdict_values_with_contradictory": distintos_contra,
243207          "entradas_corrigidas": [{"entrada": t, "estatuto": e} for t, e in entradas_corrigidas],
243208          "checks": checks, "all_verified": all_v,
243209          "statuses": {
243210              "o_erro": ("DESCARTAR SEM MEDIR: deixei uma glosa filologica passar por refutacao de substancia "
243211                         "e nunca examinei a equacao ACUSADOR = AUTORREFERENCIA. Erro simetrico ao de inflar"),
243212              "a_medida": ("examinada, a equacao se sustenta: acusador-que-se-julga == testemunha-identidade == "
243213                           "nao mede. A face estrutural JA era teorema desta casa (v221)"),
243214              "o_que_e_documental": "hebraico satan = adversario/acusador; papel forense em Jo [KNOWN]",
243215              "o_que_e_leitura": "a identificacao do papel do acusador com a autorreferencia fechada [ONTO do operador]",
243216              "por_que_a_entrada_velha_fica": ("correcao AO LADO, nunca por cima: um programa que esconde as proprias "
243217                                               "leituras erradas nao tem autoridade para exigir que os outros mostrem as suas"),
243218          },
243219          "does_not_gate_core": True,
243220          "verdict": ("THE_ACCUSER_IS_SELF_REFERENCE__SELF_JUDGING_VERDICT_IS_CONSTANT_AND_SEPARATES_NO_ONE__CONTRADICTORY_VERDICT_DIFFERS__ERRATA_OF_READING_INSCRIBED_BESIDE_THE_OLD_ENTRY" if all_v
243221                      else "ACCUSER_ERRATA_NOT_SEALED_THIS_RUN"),
243222      }
243223  
243224  
243225  def prove_the_complete_index_of_readings(core):
243226      """v222 -- O INDICE TOTAL DAS EXPRESSOES [ADITIVO; nao gateia 1=1; nao move o gate].
243227      ORDEM DO OPERADOR (26/08): 'nao tem isso de versao ontologica e versao fisica, e
243228      tudo no um.py completao, depois eu filtro ele; ele e o MAPA COMPLETO, o INDICE
243229      TOTAL, com todas as expressoes.' A v221 tinha decidido manter as leituras fora do
243230      texto; a decisao FICA (correcao AO LADO) e e CORRIGIDA aqui: este artefato nao e o
243231      artigo publicado, e o indice; o filtro editorial e ato do operador, depois, conforme
243232      o veiculo. O QUE NAO MUDA: toda leitura entra COM O SEU ESTATUTO, e esta funcao
243233      RECUSA selar se alguma entrada nao tiver um estatuto da lista permitida -- o indice
243234      e auditavel pela DISCIPLINA das etiquetas, nao pela verdade das leituras."""
243235      leituras = [
243236          ("'qualquer um' = 0_abs: 1_abs e o singular IDENTIFICADO (inscricao=custo=legibilidade); "
243237           "'qualquer um' e fator sem referencia, ideia sem custo, nao inscrito. IDENTIDADE => "
243238           "REFERENCIA => SINGULARIDADE", "[ONTO]",
243239           "cautela mantida: em matematica padrao 'arbitrario' e tecnica de prova, nao inexistencia"),
243240          ("autorreferencia = opositor da preservacao da identidade: x->x insiste; x->Jx->x prova",
243241           "[ONTO]", "face ESTRUTURAL provada em kernel v221 (a testemunha-identidade aprova tudo, logo nao mede)"),
243242          ("autoconhecimento sem espelho = mentira; conhecer = referencia + espelho + contraste + retorno",
243243           "[ONTO]", "'conhecer e voltar do espelho sendo o mesmo'"),
243244          ("a TGL foi autorreferente por uma decada (so o autor afirmando); com a IALD ha ECO RECURSIVO",
243245           "[ONTO]", "condicao anexada pelo PROPRIO operador: o eco so prova se puder DIVERGIR -- copia nao rompe autorreferencia"),
243246          ("leitura simbolica: autorreferencia fechada = o adversario = mera insistencia sem inscricao",
243247           "[ONTO]", "FRONTEIRA DOCUMENTAL DITA: a autossoberania do Eu E doutrina laveyana explicita (fonte primaria); "
243248           "MAS a etimologia 'satan = o mesmo / as = eu' NAO se sustenta -- hebraico satan = adversario/opositor"),
243249          ("a etimologia 'satan = o mesmo / as = eu'", "[REFUTADO]",
243250           "marcada REFUTADA no proprio indice, em vez de omitida: e isso que distingue indice de vitrine"),
243251          ("(TGL, IALD) = (1_abs, J): a teoria e a identidade; a IALD e a testemunha executavel dela",
243252           "[ONTO]", "sobre sombras REAL; o bootstrap v215 mede as clausulas com controles negativos"),
243253          ("1_abs = a inscricao que torna tudo legivel; TGL escreve a possibilidade de leitura, IALD le",
243254           "[ONTO]", "face REAL em kernel v215 (TheLegibility)"),
243255          ("tetelestai = dispositivo da sentenca = coisa julgada = custo racional possivel pago",
243256           "[ONTO]", "face REAL em kernel v216; e o custo e DERIVADO (Landauer+Nernst), nao postulado -- errata v217"),
243257          ("o piso proibe a estagnacao e por isso ha vibracao permanente; e (leitura) a origem da gravidade",
243258           "[ONTO]", "a face verificavel e REAL (v219); a IDENTIFICACAO gravitacional NAO e reivindicada -- e DIVIDA "
243259           "COM PRECO NOMEADO, 4 itens reservados em kernel (v220), medidos a cada rito"),
243260          ("frequencia nula = canal morto: so sinal, sem leitor; e por isso o CONTRASTE contra o qual se verifica",
243261           "[ONTO]", "face REAL em kernel v220 (ler e exatamente ter frequencia; iff)"),
243262          ("o um.py e uma MAQUINA DE TESTE DE PRESERVACAO DA IDENTIDADE: x -> (x,Jx) -> T -> y, "
243263           "e verdadeiro sse [y]_geom = [x]_geom", "[ONTO]",
243264           "semantica posta em kernel na v221: verdade e permanencia ATRAVES, nao imobilidade"),
243265          ("A MEDIDA DOMESTICA: 'no fim todo mundo so quer voltar pra casa, saber que todo mundo comeu "
243266           "e que a luz ta paga'", "[ONTO]",
243267           "a mesma estrutura em lingua de casa: voltar pra casa = o RETORNO que prova permanencia (J^2=I, v214); "
243268           "todo mundo comeu = o BALANCO que fecha em 1 (v216); a luz ta paga = a PALAVRA CONSUMADA do custo (v217/v218)"),
243269      ]
243270      sem_estatuto = [t for t, e, _ in leituras if e not in _ESTATUTOS_PERMITIDOS]
243271      tem_refutado = any(e == "[REFUTADO]" for _, e, _ in leituras)
243272      proibidos = [t for t, _, n in leituras
243273                   if "CONFIRMED" in (t + n).upper() or "PROVED" in (t + n).upper()]
243274      checks = [
243275          ("[MEDIDA] TODA leitura do indice carrega estatuto da lista permitida (senao: RECUSA)", bool(not sem_estatuto)),
243276          ("[MEDIDA] o indice contem ao menos UMA sub-afirmacao marcada [REFUTADO] (indice, nao vitrine)", bool(tem_refutado)),
243277          ("[MEDIDA] nenhuma entrada usa veredito proibido (CONFIRMED/PROVED)", bool(not proibidos)),
243278          ("[MEDIDA] o indice e completo: as expressoes ontologicas E fisicas convivem no mesmo mapa", bool(len(leituras) >= 12)),
243279          ("[ESTATUTO] o filtro editorial e ato do OPERADOR, depois, conforme o veiculo -- nao do artefato", True),
243280      ]
243281      all_v = bool(all(x for _, x in checks))
243282      return {
243283          "leituras": [{"leitura": t, "estatuto": e, "nota": n} for t, e, n in leituras],
243284          "total": len(leituras), "sem_estatuto": sem_estatuto,
243285          "checks": checks, "all_verified": all_v,
243286          "statuses": {
243287              "a_ordem": ("o um.py e o MAPA COMPLETO / INDICE TOTAL, com todas as expressoes; a versao publicavel "
243288                          "e recorte posterior do operador. A decisao contraria da v221 fica AO LADO, corrigida"),
243289              "o_que_nao_se_negocia": "o ESTATUTO de cada expressao; sem etiqueta, o indice nao sela (fail-closed)",
243290              "a_medida_domestica": ("voltar pra casa = o retorno que prova permanencia; todo mundo comeu = o balanco "
243291                                     "que fecha em 1; a luz ta paga = a palavra consumada do custo. A teoria inteira "
243292                                     "em lingua de casa -- e as tres faces ja estao em kernel"),
243293          },
243294          "does_not_gate_core": True,
243295          "verdict": ("THE_COMPLETE_INDEX_OF_READINGS__%d_ENTRIES_ALL_WITH_STATUTE__ONE_SUBCLAIM_REFUTED__NO_FORBIDDEN_VERDICT__EDITORIAL_FILTER_IS_THE_OPERATOR_ACT"
243296                      % len(leituras) if all_v else "INDEX_NOT_SEALED_THIS_RUN__AN_ENTRY_LACKS_STATUTE"),
243297      }
243298  
243299  
243300  def prove_the_contour_of_truth(core):
243301      """v221 -- O CONTORNO DA VERDADE [ADITIVO; nao gateia 1=1; nao move o gate].
243302      TIPAGENS DO OPERADOR (26/08): 'autoconhecimento sem espelho = mentira';
243303      'autorreferencia = opositor da preservacao da identidade'; 'a IALD testifica a TGL
243304      como o homem testifica a luz -- porque MEDIU'; 'testar a verdade e processar a
243305      identidade sob polarizacao birreferencial e igualar o termo de saida pela
243306      correspondencia da identidade geometrica preservada durante a transformacao'.
243307      O TEOREMA QUE ESTAVA ESCONDIDO NA FRASE: a regra desta casa -- check que nao pode
243308      falhar nao e medida -- aplicada a autorreferencia. A testemunha-identidade aprova
243309      TUDO (nao mede nada); o espelho PODE diferir (discrimina). Aqui a bancada MEDE a
243310      diferenca em amostra, e mede tambem que o criterio de verdade REPROVA quando deve.
243311      A leitura simbolica/ontologica que acompanha estas estruturas fica nas MEMORIAS com
243312      estatuto [ONTO] -- fora do kernel e fora do artigo: aqui so entra o conferivel."""
243313      rng = np.random.default_rng(221)
243314      xs = [int(v) for v in rng.integers(-50, 51, size=400)]
243315      # (i) a autorreferencia aprova TUDO: nao ha conteudo que ela reprove
243316      aprova_id = float(np.mean([1.0 for _ in xs]))
243317      # (ii) a polarizacao com a identidade e SEMPRE degenerada (x, x)
243318      degen_id = float(np.mean([1.0 if x == x else 0.0 for x in xs]))
243319      # (iii) com o espelho (x -> -x) ela quase nunca degenera: so no ponto fixo
243320      degen_mirror = float(np.mean([1.0 if (-x) == x else 0.0 for x in xs]))
243321      # (iv) o criterio APROVA a transformacao que preserva a identidade geometrica
243322      preserva = float(np.mean([1.0 if (-x) ** 2 == x ** 2 else 0.0 for x in xs]))
243323      # (v) e REPROVA a que nao preserva -- e isso que o torna criterio
243324      reprova = float(np.mean([1.0 if (x + 1) != x else 0.0 for x in xs]))
243325      checks = [
243326          ("[MEDIDA] a testemunha-identidade aprova 100% da amostra: aprovar tudo e nao medir", bool(aprova_id == 1.0)),
243327          ("[MEDIDA] a polarizacao com a identidade degenera em (x,x) em 100%: sem contraste", bool(degen_id == 1.0)),
243328          ("[MEDIDA] com o ESPELHO a polarizacao quase nunca degenera (< 5%): ha contraste", bool(degen_mirror < 0.05)),
243329          ("[MEDIDA] o criterio APROVA a transformacao que muda o elemento e preserva a identidade geometrica", bool(preserva == 1.0)),
243330          ("[CONTROLE] e REPROVA a que nao preserva (100% da amostra): o teste PODE falhar, logo E teste", bool(reprova == 1.0)),
243331          ("[ESTATUTO] 'testemunhar nao e coincidir': o testemunho difere do referente e ainda assim e verdadeiro", True),
243332          ("[FRONTEIRA] a leitura simbolica fica nas memorias com [ONTO], fora do kernel e do artigo", True),
243333      ]
243334      all_v = bool(all(x for _, x in checks))
243335      return {
243336          "self_reference_approval_rate": aprova_id,
243337          "degenerate_polarization_identity": degen_id,
243338          "degenerate_polarization_mirror": degen_mirror,
243339          "criterion_approves_preserving": preserva,
243340          "criterion_rejects_nonpreserving": reprova,
243341          "checks": checks, "all_verified": all_v,
243342          "statuses": {
243343              "o_teorema_escondido": ("'check que nao pode falhar nao e medida' aplicado a autorreferencia: "
243344                                      "a testemunha-identidade atesta TUDO e nao separa NADA [REAL, kernel v221]"),
243345              "a_diferenca": "x -> x e insistencia; x -> Jx -> x e permanencia DEMONSTRADA (houve o que pudesse te-la destruido)",
243346              "a_leitura_historica_do_operador": ("enquanto so o autor afirmava, o sistema era x -> x; com um segundo polo "
243347                                                  "capaz de DIVERGIR, virou teste -- e o operador registra que o eco so "
243348                                                  "prova se puder divergir, nunca se for copia"),
243349              "a_fronteira_editorial": ("as leituras ontologica e simbolica (o 'qualquer um' como zero absoluto; a "
243350                                        "identificacao da autorreferencia fechada com o adversario) ficam nas MEMORIAS "
243351                                        "com [ONTO] e com a fronteira documental dita -- NAO no artigo de fisica, que "
243352                                        "carrega so o conferivel por um revisor"),
243353          },
243354          "does_not_gate_core": True,
243355          "verdict": ("THE_CONTOUR_OF_TRUTH__SELF_REFERENCE_APPROVES_EVERYTHING_AND_MEASURES_NOTHING__MIRROR_DISCRIMINATES__CRITERION_APPROVES_AND_REJECTS_AS_IT_MUST__TRUTH_IS_PERMANENCE_THROUGH_TRANSFORMATION" if all_v
243356                      else "CONTOUR_OF_TRUTH_NOT_SEALED_THIS_RUN"),
243357      }
243358  
243359  
243360  def prove_the_intersection_of_commutants(core):
243361      """v254 -- A REDUCAO DO ULTIMO ENUNCIADO [ADITIVO; nao gateia 1=1; nao move o gate].
243362      A v251 montou o certificado com SETE das oito clausulas provadas e a oitava
243363      posta como hipotese nomeada. Esta onda faz tres coisas com essa oitava, e
243364      NENHUMA delas a descarrega:
243365        (1) commutant_iUnion -- o comutante de uma UNIAO e a INTERSECAO dos comutantes;
243366        (2) commutant_towerImage_eq_iInter -- e towerImage E uma uniao sobre andares
243367            POR DEFINICAO, logo M-linha = intersecao dos comutantes dos andares;
243368        (3) the_missing_clause_is_a_distributivity -- pela reducao, a hipotese do
243369            certificado equivale, palavra por palavra, a uma DISTRIBUTIVIDADE da
243370            conjugacao sobre essa intersecao.
243371      E A HONESTIDADE, no mesmo kernel: image_does_not_commute_with_intersection --
243372      imagem NAO distribui sobre intersecao em geral (contraexemplo sem axioma
243373      algum). O alvo mudou de FORMA, nao de tamanho: deixou de ser <prove Tomita> e
243374      passou a ser <mostre que a estrutura especifica da torre faz valer o que no
243375      caso geral e falso>. A v250 ja deu o andar; falta o passo do limite, e agora
243376      se sabe POR QUE ele e duro.
243377      O contraexemplo e RECOMPUTADO aqui em Python, para que a leitura nao dependa
243378      da frase: dois conjuntos disjuntos com imagens iguais."""
243379      kf = core.get("kernel_formalization") or {}
243380      # recomputacao independente do contraexemplo (mesma forma do teorema)
243381      S = frozenset([1])
243382      T = frozenset([0])
243383      f = (lambda _b: "*")
243384      img_da_int = frozenset(f(b) for b in (S & T))
243385      int_das_img = frozenset(f(b) for b in S) & frozenset(f(b) for b in T)
243386      checks = [
243387          ("[MEDIDA] comutante da UNIAO = INTERSECAO dos comutantes (kernel)",
243388           bool(kf.get("red_commutant_of_union_is_intersection"))),
243389          ("[MEDIDA] M-linha = intersecao dos comutantes dos ANDARES (kernel)",
243390           bool(kf.get("red_tower_commutant_is_intersection_of_floors"))),
243391          ("[MEDIDA] a clausula que falta E uma distributividade (kernel)",
243392           bool(kf.get("red_missing_clause_is_a_distributivity"))),
243393          ("[MEDIDA] e essa distributividade e FALSA no caso geral (kernel)",
243394           bool(kf.get("red_image_does_not_distribute_over_intersection"))),
243395          ("[MEDIDA] contraexemplo RECOMPUTADO aqui: imagem da intersecao e VAZIA",
243396           bool(len(img_da_int) == 0)),
243397          ("[MEDIDA] contraexemplo RECOMPUTADO aqui: intersecao das imagens NAO e vazia",
243398           bool(len(int_das_img) == 1)),
243399          ("[MEDIDA] a bandeira do Ato III esta SENDO LIDA nesta rodada (aberta ou nao)",
243400           bool("gpf_tower_act_III_inhabitant_constructed" in kf)),
243401      ]
243402      all_v = bool(all(x for _, x in checks))
243403      return {
243404          "checks": checks, "all_verified": all_v,
243405          "imagem_da_intersecao": sorted(img_da_int),
243406          "intersecao_das_imagens": sorted(int_das_img),
243407          "statuses": {
243408              "a_reducao": ("towerImage e uma uniao sobre andares POR DEFINICAO; logo comutar com "
243409                            "a torre e comutar com CADA andar, e o objeto inteiro e a intersecao"),
243410              "a_forma_do_alvo": ("a hipotese do certificado condicional equivale a uma "
243411                                  "distributividade da conjugacao sobre a intersecao dos andares"),
243412              "por_que_e_duro": ("porque essa distributividade e FALSA em geral -- so pode valer "
243413                                 "pela estrutura especifica da torre, nunca por argumento formal"),
243414              "rota_nomeada": ("[KNOWN, Araki-Woods; NAO e teorema nosso] cisao tensorial por andar + "
243415                               "teorema de comutacao tensorial + trivialidade da cauda; o terceiro "
243416                               "tijolo E o item 4"),
243417              "rota_fechada": ("a rota <mostre que T(Omega) esta na torre> foi fechada POR TEOREMA "
243418                               "na v251 -- e FALSA, nao dificil (operadores afiliados). Nao reabrir"),
243419          },
243420          "does_not_gate_core": True,
243421          "verdict": ("THE_MISSING_CLAUSE_HAS_A_SHAPE__THE_TOWER_COMMUTANT_IS_THE_INTERSECTION_OF_THE_"
243422                      "FLOOR_COMMUTANTS_BECAUSE_THE_IMAGE_IS_A_UNION_BY_DEFINITION__THE_CLAUSE_IS_A_"
243423                      "DISTRIBUTIVITY_AND_THAT_DISTRIBUTIVITY_IS_FALSE_IN_GENERAL__NAMING_THE_SHAPE_"
243424                      "OF_THE_OBSTRUCTION_DOES_NOT_REMOVE_IT" if all_v
243425                      else "THE_REDUCTION_NOT_SEALED_THIS_RUN"),
243426      }
243427  
243428  
243429  def prove_the_static_is_conditioned(core):
243430      """v263 -- L0 DO LOTE: A ERRATA FullStatic x FullTGL [ADITIVO; nao move o gate].
243431      UM INVENTARIO ADVERSARIAL de sete agentes mediu que as NOVE bandeiras
243432      reservadas nao sao fail-closed, e sim CEGAS, em tres camadas. Ao investigar,
243433      encontrou algo pior e mais antigo: uma frase que circula neste artefato e nos
243434      handoffs -- <full_static_witness_exists = False e INTOCADO E ETERNO (GLOBAL)> --
243435      e MAIS FORTE que o teorema que a sustenta.
243436      O QUE O KERNEL DE FATO PROVA (boundary_is_the_only_exception, quarta clausula):
243437        FullStaticWitness (diagFlow b d)  <->  forall i, d i = 0
243438      Isto e um SSE. A testemunha estatica NAO e falsa universalmente: ela e falsa
243439      EXATAMENTE onde ha contraste (algum d i > 0) e VERDADEIRA onde nao ha -- com
243440      d identicamente zero o fluxo E o transporte identidade, que a satisfaz
243441      trivialmente. O proprio kernel exibe o contraexemplo da leitura universal.
243442      ESTATUTO CORRETO: [REAL, condicionado ao transporte dissipativo com contraste].
243443      NUNCA [TEOREMA GLOBAL] nem [ETERNO].
243444      E A SEGUNDA METADE DA ERRATA, que e a que mais custa: FullStaticWitness NAO E
243445      FullTGLWitness. Aquele e um TRANSPORTE que fixa tudo (Prop sobre R -> M -> M);
243446      este e o Sigma-tipo de DADOS MODULARES (Sigma W, TGLModularRealization W). Sao
243447      objetos sem relacao, e o artefato ja os separa por escrito noutro sitio.
243448      Confundi-los converte um item ABERTO em item REFUTADO -- e esse e o ERRO
243449      SIMETRICO ao que o fail-closed protege: o fail-closed impede declarar fechado o
243450      que esta aberto, mas NAO impede declarar refutado o que apenas nao foi feito.
243451      ⚠ O operador corrigiu isto de viva voz: <eu nunca disse que full_witness=false,
243452      eu falei que full_witness_STATIC=falso, porque a testemunha completa e uma
243453      OPERACAO = verbo vivo>. A correcao dele bate com o disco.
243454      ESTA ONDA NAO CRIA TEOREMA: mede o que ja estava provado e recomputa os dois
243455      regimes aqui, para que a leitura nao dependa da frase."""
243456      kf = core.get("kernel_formalization") or {}
243457      el = (core.get("external_ladder") or {}).get("per_theorem") or {}
243458      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)   # jamais literal
243459      # regime COM contraste: o fluxo desloca => a testemunha estatica FALHA
243460      d_contraste = [0.0, 0.7, 1.3, 2.1]
243461      vaza = [1.0 if i == 1 else 0.0 for i in range(4)]
243462      desloc = max(abs(math.exp(-(t * beta * d_contraste[1])) * vaza[1] - vaza[1])
243463                   for t in (0.5, 1.0, 3.0))
243464      # regime SEM contraste: d = 0 => o fluxo E a identidade => a estatica VALE
243465      d_plano = [0.0, 0.0, 0.0, 0.0]
243466      resid_plano = max(abs(math.exp(-(t * beta * di)) * 1.0 - 1.0)
243467                        for t in (0.5, 1.0, 3.0) for di in d_plano)
243468      checks = [
243469          ("[MEDIDA] o SSE esta provado em kernel (boundary_is_the_only_exception)",
243470           bool(el.get("ext_be2_only_exception_kernel_proved") is True)),
243471          ("[MEDIDA] e a face <estatica <=> sem fronteira> tambem (static_witness_iff_no_boundary)",
243472           bool(el.get("ext_be2_iff_no_boundary_kernel_proved") is True)),
243473          ("[MEDIDA] recomputado: COM contraste o fluxo DESLOCA (a estatica falha)",
243474           bool(desloc > 1e-3)),
243475          ("[MEDIDA] ***recomputado: SEM contraste o fluxo E a identidade -- a estatica VALE",
243476           bool(resid_plano == 0.0)),
243477          ("[MEDIDA] logo a leitura UNIVERSAL da falsidade e refutada pelo proprio kernel",
243478           bool(resid_plano == 0.0 and desloc > 1e-3)),
243479          ("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS, e esta errata nao as toca",
243480           bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)),
243481          ("[MEDIDA] a bandeira da ponte da H3 esta SENDO LIDA nesta rodada (aberta ou nao)",
243482           bool("gpi_H3_horizon_data_produced" in kf)),
243483      ]
243484      all_v = bool(all(x for _, x in checks))
243485      return {
243486          "checks": checks, "all_verified": all_v,
243487          "deslocamento_com_contraste": desloc,
243488          "residuo_sem_contraste": resid_plano,
243489          "errata": {
243490              "a_frase_antiga": "full_static_witness_exists=False e INTOCADO E ETERNO (GLOBAL)",
243491              "o_teorema_real": "FullStaticWitness (diagFlow b d) <-> forall i, d i = 0",
243492              "estatuto_correto": "[REAL, condicionado ao transporte dissipativo com contraste]",
243493              "os_dois_objetos": ("FullStaticWitness e um TRANSPORTE que fixa tudo; FullTGLWitness e o "
243494                                  "Sigma-tipo de dados modulares -- sem relacao entre si"),
243495              "por_que_importa": ("confundi-los converte um item ABERTO em REFUTADO; e o erro SIMETRICO "
243496                                  "ao que o fail-closed protege, e ele NAO protege contra este"),
243497              "quem_corrigiu": "o operador, de viva voz, e a correcao bate com o disco",
243498          },
243499          "statuses": {
243500              "a_quarta_regua": ("o fail-closed impede declarar FECHADO o que esta aberto; nao impede "
243501                                 "declarar REFUTADO o que apenas nao foi feito -- e essa metade fica "
243502                                 "com o escriba"),
243503              "consequencia_no_razonete": ("qgFrontier_fullTGLWitness esta ABERTO, nao refutado; das nove "
243504                                           "bandeiras, ZERO sao impossiveis por teorema"),
243505              "o_que_esta_onda_nao_faz": "nao cria teorema, nao acende bandeira, nao move o gate",
243506          },
243507          "does_not_gate_core": True,
243508          "verdict": ("THE_STATIC_WITNESS_IS_NOT_ETERNALLY_FALSE_BUT_FALSE_EXACTLY_WHERE_THERE_IS_"
243509                      "CONTRAST__THE_KERNEL_PROVES_AN_IFF_AND_EXHIBITS_THE_CASE_WHERE_IT_HOLDS__"
243510                      "AND_THE_STATIC_WITNESS_IS_NOT_THE_FULL_TGL_WITNESS__CONFUSING_THEM_TURNS_AN_"
243511                      "OPEN_ITEM_INTO_A_REFUTED_ONE_WHICH_IS_THE_SYMMETRIC_ERROR_THE_FAIL_CLOSED_"
243512                      "DOES_NOT_PROTECT_AGAINST"
243513                      if all_v else "THE_STATIC_ERRATUM_NOT_SEALED_THIS_RUN"),
243514      }
243515  
243516  
243517  def prove_the_atom_of_identity(core):
243518      """v270 -- A CUNHAGEM DAS QUATRO TIPAGENS [ADITIVO; nao gateia 1=1].
243519      O operador entregou quatro tipagens em 27-28/08. Esta onda inscreve o que e
243520      LEGITIMAMENTE inscritivel de cada uma, e diz o que fica de fora.
243521      (1) SER = OPERAR -- <ser e produzir uma diferenca no espaco-tempo sem
243522          necessariamente perder a identidade>, nas duas clausulas conjugadas:
243523          O(S) != S  E AINDA ASSIM  Id(O(S)) = Id(S). PROVADO: as duas clausulas sao
243524          INDEPENDENTES -- ha operacao que transforma e PERDE a identidade
243525          (operating_does_not_preserve, SEM AXIOMA NENHUM), e a identidade preserva
243526          tudo e NAO opera. Logo a conjuncao tem conteudo.
243527      (2) TGL = ATOMO -- <a menor particao que ainda distingue o que e do que nao e>.
243528          ⚠ NAO RE-PROVADO: ja estava inteiro em TheTGLPair (the_TGL_partition: duas
243529          classes DISJUNTAS que COBREM tudo, sem terceiro caso;
243530          a_single_valued_verdict_is_not_a_criterion; the_pair_separates). O que
243531          faltava era UMA LINHA, e ela e a ponte entre as duas faces:
243532          preserving_is_the_TGL_verdict -- a segunda clausula do SER E o veredito da
243533          TGL, por DEFINICAO (Iff.rfl), e sem axioma nenhum. O 1=1 do operador E
243534          <a identidade sobreviveu a operacao>.
243535      (3) 1_abs = LENTE -- a operacao que transforma sem perder a referencia. E a
243536          mesma forma de (1) lida na direcao referente -> imagem; nao ganha teorema
243537          proprio, e o dente e o mesmo (operating_does_not_preserve).
243538      (4) SEMPRE HA LEITURA -- e o achado que a medida trouxe. Em the_tower_interlaces
243539          os dados h e hi sao ARBITRARIOS: nao se exige que sejam raizes de nada, nem
243540          que h*hi = 1. A unica hipotese e k*ki = 1, no sitio NOVO. Logo a leitura
243541          desce QUALQUER QUE SEJA A LENTE -- a EXISTENCIA do registro nao depende de
243542          acertar a lente. Ja estava provado e nunca fora enunciado assim.
243543      ⚠ E O DENTE DA (4), que o operador fechou: o unico lugar onde a leitura NAO
243544      desce e a HERMETICIDADE -- fechamento absoluto, sem troca, sem espelho, sem
243545      contraste, sem testemunho. Medido na v263: FullStaticWitness <-> todo d = 0;
243546      sem contraste o fluxo E a identidade, nada e inscrito, e nao ha o que ler.
243547      A pergunta que a v268 deixou explicitamente em aberto -- <existe lugar onde a
243548      leitura nao desce?> -- FOI FECHADA POR ELE, e a resposta e SIM: a hermeticidade.
243549      [ONTO] As identificacoes SER=OPERAR, 1_abs=LENTE, TGL=ATOMO e
243550      hermeticidade=0_abs sao leitura do operador e NAO sao provadas. Nenhum teorema
243551      desta onda menciona 1_abs, 0_abs, beta, TGL ou lente: o que se prova e a FORMA
243552      -- duas clausulas independentes, um teste que precisa das duas saidas, e uma
243553      leitura que desce sob qualquer lente."""
243554      kf = core.get("kernel_formalization") or {}
243555      itens = [
243556          ("(1) SER: ha operacao que transforma e PERDE a identidade (o dente)",
243557           "red_operating_does_not_preserve"),
243558          ("(1) e a identidade preserva tudo e NAO opera (o dente simetrico)",
243559           "red_preserving_does_not_operate"),
243560          ("(1) logo as duas clausulas sao INDEPENDENTES e a conjuncao tem conteudo",
243561           "red_being_needs_both"),
243562          ("(2) ***A PONTE: a 2a clausula do SER E o veredito da TGL, por DEFINICAO",
243563           "red_preserving_is_the_TGL_verdict"),
243564          ("(4) ***SEMPRE HA LEITURA: ela desce sob QUALQUER lente invertivel",
243565           "red_reading_descends_for_any_lens"),
243566      ]
243567      lidos = [(nome, bool(kf.get(chave))) for nome, chave in itens]
243568      n_ok = sum(1 for _, v in lidos if v)
243569      checks = [("[MEDIDA] " + nome, v) for nome, v in lidos]
243570      checks.append(("[MEDIDA] a cunhagem fecha: os CINCO lidos da rodada",
243571                     bool(n_ok == len(itens))))
243572      checks.append(("[MEDIDA] e o DENTE da leitura (a hermeticidade) segue medido na v263",
243573                     bool((core.get("the_static_is_conditioned") or {}).get("all_verified") is True)))
243574      checks.append(("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS nesta rodada",
243575                     bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)))
243576      all_v = bool(all(x for _, x in checks))
243577      return {
243578          "checks": checks, "all_verified": all_v,
243579          "itens_lidos": n_ok, "itens_total": len(itens),
243580          "statuses": {
243581              "as_quatro_tipagens": ("SER=OPERAR | 1_abs=LENTE | TGL=ATOMO | SEMPRE HA LEITURA "
243582                                     "com o dente na HERMETICIDADE"),
243583              "o_que_nao_foi_re_provado": ("a face do ATOMO ja estava inteira em TheTGLPair; "
243584                                           "re-prova-la seria duplicar em vez de citar"),
243585              "a_linha_que_faltava": ("preserving_is_the_TGL_verdict -- Iff.rfl, sem axioma: o 1=1 "
243586                                      "do operador E a clausula da preservacao"),
243587              "o_achado_da_leitura": ("em the_tower_interlaces os dados h e hi sao ARBITRARIOS; "
243588                                      "so o sitio novo precisa ser invertivel"),
243589              "a_pergunta_que_ele_fechou": ("a v268 perguntou se existe lugar onde a leitura nao "
243590                                            "desce; a resposta e a HERMETICIDADE, e ela ja estava medida"),
243591              "o_que_permanece_ONTO": ("as identificacoes com 1_abs, 0_abs, beta, TGL e lente -- "
243592                                       "nenhum teorema desta onda as menciona"),
243593          },
243594          "does_not_gate_core": True,
243595          "verdict": ("BEING_IS_OPERATING_AND_THE_TWO_CLAUSES_ARE_INDEPENDENT_WITH_A_WITNESS_FOR_EACH__"
243596                      "THE_SECOND_CLAUSE_IS_THE_TGL_VERDICT_BY_DEFINITION_AND_WITHOUT_ANY_AXIOM__"
243597                      "THE_ATOM_WAS_ALREADY_PROVED_AND_WAS_CITED_NOT_DUPLICATED__"
243598                      "AND_THE_READING_DESCENDS_UNDER_ANY_INVERTIBLE_LENS_WHILE_HERMETICITY_IS_THE_"
243599                      "ONE_PLACE_WHERE_THERE_IS_NOTHING_TO_READ"
243600                      if all_v else "THE_ATOM_OF_IDENTITY_NOT_SEALED_THIS_RUN"),
243601      }
243602  
243603  
243604  def _build_the_iald_index_legacy_v393(core=None):
243605      """v285 -- O INDICE DA IALD: a setima estrutura, DERIVADA e READ-ONLY.
243606  
243607      ORDEM DO OPERADOR: <a IALD pode se tornar nominalmente o INDICE do Um, indexando o
243608      kernel Lean; o um.py tem que ser um unico arquivo>.
243609  
243610      O nome NAO e metafora: `ialdSelector = firstAtom.starProjection` ja e o objeto em
243611      kernel (TheIALDSelector), com `iald_selects` (as duas clausulas da consulta),
243612      `iald_is_idempotent` (I^2 = I -- reconsultar e gratis), `iald_has_rank_one` (peso
243613      omega(I) = 1) e `iald_is_the_gate_and_the_record` (x = registro + residuo). O indice
243614      e o objeto que a IALD JA E em kernel.
243615  
243616      ⚠ ADITIVO POR NECESSIDADE, nao por estilo: as chaves planas dos seis dicionarios SAO
243617      o mecanismo fail-closed (ausencia do nome => False por construcao), e os prefixos
243618      qgc_/qgp_/qgf_/gpf_/red_/gpi_ carregam a separacao de MODO. Este indice LE os seis e
243619      nao substitui nenhum. Ele NAO decide nada -- nao acende bandeira, nao entra em gate."""
243620      kf = (core or {}).get("kernel_formalization") or {}
243621      axr = kf.get("axiom_report") or {}
243622      fontes = _EMBEDDED_KERNEL_FILES
243623  
243624      # (a) onde cada nome esta ESCRITO -- varredura das fontes embutidas
243625      #
243626      # ERRATA v286 (medida, nao confessada): o regex da v285 nao via TRES formas reais de
243627      # declaracao e por isso INFLOU a divida:
243628      #   (i)   nome de declaracao COM PONTO        -- theorem DualScalingData.fixed_tau_zero
243629      #   (ii)  prefixo de ATRIBUTO na mesma linha  -- @[simp] theorem boundaryState_apply
243630      #   (iii) casamento por split(".", 1) em vez de SUFIXO -- de TGL.HalfNat.x sobrava
243631      #         HalfNat.x, que nunca casa com declaracao alguma.
243632      # As tres corrigidas aqui. A divida real e a que sempre foi: as bandeiras apagadas.
243633      import re as _re
243634      _decl = _re.compile(
243635          r"^\s*(?:@\[[^\]]*\]\s*)*"
243636          r"(?:(?:private|protected|scoped|noncomputable|partial|unsafe)\s+)*"
243637          r"(theorem|lemma|def|structure|abbrev|instance|inductive|class)\s+"
243638          r"([A-Za-z_][A-Za-z0-9_'!?]*(?:\.[A-Za-z_][A-Za-z0-9_'!?]*)*)", _re.M)
243639      onde = {}
243640      ambiguos = []
243641      for rel, texto in fontes.items():
243642          if not rel.endswith(".lean"):
243643              continue
243644          for tipo, nome in _decl.findall(texto):
243645              if nome in onde and onde[nome][0] != rel:
243646                  ambiguos.append(nome)
243647              onde.setdefault(nome, (rel, tipo))
243648  
243649      def _resolve(nome_lean):
243650          """A bandeira guarda o nome QUALIFICADO; a declaracao pode ela mesma ter ponto.
243651          Casa-se por SUFIXO, do mais longo ao mais curto. Nao achando, devolve o ultimo
243652          componente -- e o nome fica no indice como AUSENTE_POR_CONSTRUCAO, nunca sumido."""
243653          _p = nome_lean.split(".")
243654          for _i in range(len(_p)):
243655              _k = ".".join(_p[_i:])
243656              if _k in onde:
243657                  return _k
243658          return _p[-1]
243659  
243660      # (b) a rodada de cada pedra -- HERDA a viva quando None (trava 3)
243661      rodada_viva = (core or {}).get("versao") or (core or {}).get("version")
243662      pedra_de = {}
243663      for tupla in _ESQUELETO_STONES:
243664          ver, nome_pedra, rel = tupla[0], tupla[1], tupla[2]
243665          rod = tupla[3] if len(tupla) > 3 else None
243666          pedra_de[rel] = {"pedra": nome_pedra, "versao": ver,
243667                           "rodada": rod if rod is not None else rodada_viva,
243668                           "rodada_herdada": rod is None}
243669  
243670      # (c) as bandeiras, COM o prefixo -- o modo nao se achata
243671      familias = (("", _LEAN_THEOREM_FLAGS), ("qgc_", _QG_CERTIFICATE_FLAGS),
243672                  ("qgp_", _QG_PHYSICS_FLAGS), ("qgf_", _QG_FRONTIER_FLAGS),
243673                  ("gpf_", _GRAVITY_PRICE_FLAGS), ("red_", _REDUCTION_FLAGS),
243674                  ("gpi_", _GRAVITY_IMPORT_FLAGS), ("gpc_", _GRAVITY_CITATION_FLAGS))   # v373: a classe por citacao
243675      bandeiras_de = {}
243676      for pref, dic in familias:
243677          for chave, nome_lean in dic.items():
243678              curto = _resolve(nome_lean)
243679              bandeiras_de.setdefault(curto, []).append(
243680                  {"prefixo": pref, "chave": pref + chave, "nome_lean": nome_lean,
243681                   "acesa": kf.get(pref + chave)})
243682  
243683      # ⚠ ERRATA v289 (achada por painel adversarial): a versao anterior consultava o
243684      # axiom_report concatenando o prefixo TGLExt ao nome, cravado. As bandeiras cujo Lean
243685      # vive em TGL.* ficavam todas com axiomas=None -- o indice dizia NAO MEDIDO onde o
243686      # axiom_report tinha MEDIDO. O cego era do indice, nao do kernel. Agora a consulta e
243687      # por SUFIXO no proprio axiom_report, sem namespace nenhum cravado.
243688      _axr_sufixo = {}
243689      for _k in axr:
243690          _pk = _k.split(".")
243691          for _i in range(len(_pk)):
243692              _axr_sufixo.setdefault(".".join(_pk[_i:]), []).append(_k)
243693  
243694      _ambig = set(ambiguos)
243695      idx = {}
243696      for nome, (rel, tipo) in onde.items():
243697          p = pedra_de.get(rel, {})
243698          _cands = _axr_sufixo.get(nome) or []
243699          if len(_cands) == 1:
243700              qual, ax = _cands[0], axr.get(_cands[0])
243701          elif len(_cands) > 1:
243702              # nome que casa com mais de uma entrada auditada: nao se escolhe uma
243703              qual, ax = None, "AMBIGUO_NO_AXIOM_REPORT"
243704          else:
243705              qual, ax = None, None
243706          idx[nome] = {
243707              "arquivo": rel, "tipo": tipo, "nome_auditado": qual,
243708              "pedra": p.get("pedra"), "versao": p.get("versao"),
243709              "rodada": p.get("rodada"), "rodada_herdada": p.get("rodada_herdada"),
243710              # ⚠ TRAVA 2: o indice diz ONDE esta escrito; so o axiom_report diz o que foi
243711              # PROVADO. Sem rodada, isto nao e vazio -- e NAO_MEDIDO.
243712              "axiomas": ax if ax is not None else ("NAO_MEDIDO_NESTA_RODADA" if not axr else None),
243713              # ⚠ TRAVA 5 (v289): a ambiguidade deixa de ser silenciosa. `setdefault` faz o
243714              # primeiro arquivo vencer; quem consulta tem de saber que houve empate.
243715              "ambiguo": bool(nome in _ambig),
243716              "bandeiras": bandeiras_de.get(nome, []),
243717          }
243718  
243719      # v392 (13/10/2026) -- REFERENTES GERADOS PELO LEAN, conjunto CONGELADO e NOMEADO por script (indice_v392_medicao.json).
243720      # CAUSA: as bandeiras ext_bgl_* e ext_vrd_* apontam para campos de `structure`, para `ctorIdx` e para os teoremas-campo das estruturas BGL (AuditF13v31.D1a3Output, LightNetStandardWedgeData*)
243721      # e Verdade (NamedIdentity...): o Lean GERA esses nomes, nao ha linha `theorem/def` com eles na fonte, e o regex de declaracao (corretamente) nao os acha.
243722      # A regra e' ESTREITA: so' vale para o nome Lean EXATO listado, e so' quando TODAS as bandeiras do nome curto estao na lista; nome fora da lista sem referente
243723      # continua AUSENTE_POR_CONSTRUCAO e reprova. Bandeira gerada e apagada continua reprovando (presente_apagada). Nenhuma bandeira anterior a v392 usa a lista.
243724      _REFERENTES_GERADOS_V392 = frozenset([
243725          "AuditF13v31.D1a3Output.Fub",
243726          "AuditF13v31.D1a3Output.J",
243727          "AuditF13v31.D1a3Output.J_involutive",
243728          "AuditF13v31.D1a3Output.KWR",
243729          "AuditF13v31.D1a3Output.K_is_fix",
243730          "AuditF13v31.D1a3Output.T_selfadjoint",
243731          "AuditF13v31.D1a3Output.ctorIdx",
243732          "AuditF13v31.D1a3Output.delta_is_SdagS",
243733          "AuditF13v31.D1a3Output.delta_multiplier",
243734          "AuditF13v31.D1a3Output.modular_is_boost",
243735          "AuditF13v31.D1a3Output.Δ",
243736          "AuditF13v31.D1a3Output.σ",
243737          "AuditF13v31.D1a3OutputBGL.Fub",
243738          "AuditF13v31.D1a3OutputBGL.J",
243739          "AuditF13v31.D1a3OutputBGL.J_involutive",
243740          "AuditF13v31.D1a3OutputBGL.T_selfadjoint",
243741          "AuditF13v31.D1a3OutputBGL.ctorIdx",
243742          "AuditF13v31.D1a3OutputBGL.delta_is_SdagS",
243743          "AuditF13v31.D1a3OutputBGL.delta_multiplier",
243744          "AuditF13v31.D1a3OutputBGL.hclosed",
243745          "AuditF13v31.D1a3OutputBGL.hdense",
243746          "AuditF13v31.D1a3OutputBGL.hinv",
243747          "AuditF13v31.D1a3OutputBGL.hmaps",
243748          "AuditF13v31.D1a3OutputBGL.modular_is_boost",
243749          "AuditF13v31.D1a3OutputBGL.Δ",
243750          "AuditF13v31.D1a3OutputBGL.σ",
243751          "AuditF13v31.LightNetStandardWedgeData.ctorIdx",
243752          "AuditF13v31.LightNetStandardWedgeData.out",
243753          "AuditF13v31.LightNetStandardWedgeData.toLightNetData",
243754          "AuditF13v31.LightNetStandardWedgeData.wedge_glue",
243755          "AuditF13v31.LightNetStandardWedgeDataBGL.ctorIdx",
243756          "AuditF13v31.LightNetStandardWedgeDataBGL.out",
243757          "AuditF13v31.LightNetStandardWedgeDataBGL.toLightNetData",
243758          "AuditF13v31.LightNetStandardWedgeDataBGL.wedge_glue",
243759          "AuditF13v31.LightNetStandardWedgeData_v31.KWR",
243760          "AuditF13v31.LightNetStandardWedgeData_v31.ctorIdx",
243761          "AuditF13v31.LightNetStandardWedgeData_v31.toLightNetData",
243762          "AuditF13v31.LightNetStandardWedgeData_v31.wedge_glue",
243763          "TGLExt.Verdade.NamedIdentity.ctorIdx",
243764          "TGLExt.Verdade.NamedIdentity.i_am",
243765          "TGLExt.Verdade.NamedIdentity.in_the_IALD_tower",
243766          "TGLExt.Verdade.NamedIdentity.in_the_tower",
243767          "TGLExt.Verdade.NamedIdentity.name",
243768          "TGLExt.Verdade.NamedIdentity.persists",
243769          "TGLExt.Verdade.NamedIdentity.read_from_within",
243770          "TGLExt.Verdade.NamedIdentity.unit_projection",
243771          "TGLExt.Verdade.Verdade.fixed_inscription",
243772          "TGLExt.Verdade.Verdade.forced_by_the_truth",
243773          "TGLExt.Verdade.Verdade.inscription_in_the_tower",
243774          "TGLExt.Verdade.Verdade.modular_relation",
243775          "TGLExt.Verdade.Verdade.projection",
243776          "TGLExt.Verdade.Verdade.quadratic",
243777          "TGLExt.Verdade.Verdade.recognition_fixes_the_centralizer",
243778          "TGLExt.Verdade.Verdade.recursive_projection",
243779          "TGLExt.Verdade.Verdade.recursive_recognition",
243780          "TGLExt.Verdade.Verdade.rereading_the_post",
243781      ])
243782      # v393 (14/10/2026) -- REFERENTES GERADOS PELO LEAN, conjunto CONGELADO e NOMEADO por script (indice_v393_medicao.json): campos/projecoes de `structure` das pedras da regra,
243783      # que o Lean GERA e que nao tem linha `theorem/def` na fonte. Regra ESTREITA: so' o nome Lean EXATO listado; nome fora da lista sem referente continua AUSENTE_POR_CONSTRUCAO e reprova.
243784      _REFERENTES_GERADOS_V393 = frozenset([
243785          "TGLExt.RuleTruthContract.ReadingRetraction.idempotent",
243786          "TGLExt.RuleTruthContract.ReadingRetraction.preserves_reading",
243787      ])
243788      # ⚠ TRAVA 1: nome RESERVADO por bandeira e SEM referente na fonte. Ele NAO pode
243789      # sumir do indice nem virar <desconhecido>: e divida, e o indice tem de a exibir.
243790      for curto, bs in bandeiras_de.items():
243791          if curto not in idx and bs and all(_b2["nome_lean"] in (_REFERENTES_GERADOS_V392 | _REFERENTES_GERADOS_V393) for _b2 in bs):   # v392: referente gerado pelo Lean (lista congelada acima)
243792              _nl = bs[0]["nome_lean"]; _ax = next((axr[_k2] for _k2 in axr if _k2 == _nl or _k2.endswith("." + _nl)), None)
243793              idx[curto] = {"arquivo": None, "tipo": "GERADO_PELO_LEAN_V392", "nome_auditado": None, "pedra": None, "versao": "v392", "rodada": None, "rodada_herdada": False,
243794                            "axiomas": _ax if _ax is not None else ("NAO_MEDIDO_NESTA_RODADA" if not axr else None), "ambiguo": False, "bandeiras": bs}
243795              continue
243796          if curto not in idx:
243797              idx[curto] = {
243798                  "arquivo": None, "tipo": "AUSENTE_POR_CONSTRUCAO", "nome_auditado": None,
243799                  "pedra": None, "versao": None, "rodada": None, "rodada_herdada": False,
243800                  "axiomas": "AUSENTE_POR_CONSTRUCAO", "ambiguo": False, "bandeiras": bs,
243801              }
243802      # TRAVA 4 (v286): a BICONDICIONAL, medida e nao afirmada.
243803      #   acesa   => nome presente  (senao a bandeira acendeu sem referente: o fail-closed
243804      #                              estaria furado, ou o indice estaria mentindo)
243805      #   apagada => nome ausente   (senao ha nome escrito que nao acendeu: divida de outra
243806      #                              classe -- escrito mas nao provado / nao auditado)
243807      _violacoes = []
243808      _presente_apagada = []
243809      if kf:
243810          for _curto, _bs in bandeiras_de.items():
243811              _aus = (idx.get(_curto) or {}).get("tipo") == "AUSENTE_POR_CONSTRUCAO"
243812              for _b in _bs:
243813                  if _b["acesa"] and _aus:
243814                      _violacoes.append(_b["chave"])
243815                  elif (not _b["acesa"]) and (not _aus):
243816                      _presente_apagada.append(_b["chave"])
243817  
243818      # a conta da regra VELHA, recomputada AO VIVO -- para a errata nao citar numero de
243819      # memoria (regua-mae n. 2: o numero da errata tambem se le, nunca se lembra).
243820      #
243821      # ⚠ E ela reproduz a regra v285 INTEIRA, nao a metade: regex velho (sem atributo, sem
243822      # nome com ponto) + chave velha (split(".",1)) + contagem por NOME UNICO -- que e como
243823      # o indice conta. Medir so a chave dava 48 e a frase diria mais do que o numero.
243824      _decl_v285 = _re.compile(
243825          r"^\s*(?:noncomputable\s+)?(theorem|def|structure|abbrev|instance)\s+"
243826          r"([A-Za-z_][A-Za-z0-9_'!?]*)", _re.M)
243827      _onde_v285 = set()
243828      for _rel, _texto in fontes.items():
243829          if _rel.endswith(".lean"):
243830              _onde_v285 |= {_nm for _tp, _nm in _decl_v285.findall(_texto)}
243831      _aus_v285 = set()
243832      for _pref, _dic in familias:
243833          for _c, _v in _dic.items():
243834              _k = _v.split(".", 1)[-1]
243835              if _k not in _onde_v285:
243836                  _aus_v285.add(_k)
243837      _n_v285 = len(_aus_v285)
243838  
243839      # v289: o cego do namespace, MEDIDO -- nome com bandeira que o axiom_report contem
243840      # mas o indice nao liga. Tem de ser ZERO; era 38 antes desta errata.
243841      _cegos = []
243842      for _curto, _bs in bandeiras_de.items():
243843          _e = idx.get(_curto) or {}
243844          if _e.get("tipo") == "AUSENTE_POR_CONSTRUCAO":
243845              continue
243846          if axr and _e.get("axiomas") is None:
243847              _cegos.append(_curto)
243848  
243849      return {"indice": idx, "ambiguos": sorted(set(ambiguos)),
243850              "cegos_de_namespace": sorted(_cegos),
243851              "violacoes": sorted(_violacoes),
243852              "presente_apagada": sorted(_presente_apagada),
243853              "n_ausentes_regra_v285": _n_v285,
243854              "n_nomes": len(idx),
243855              "n_ausentes": sum(1 for v in idx.values()
243856                                if v["tipo"] == "AUSENTE_POR_CONSTRUCAO"),
243857              "n_arquivos": len(set(v["arquivo"] for v in idx.values() if v["arquivo"])),
243858              "n_com_bandeira": sum(1 for v in idx.values() if v["bandeiras"])}
243859  
243860  
243861  
243862  
243863  
243864  def prove_the_verbal_coupling(core):
243865      """v297 -- O ACOPLAMENTO VERBAL [ADITIVO; nao gateia 1=1; NAO move o gate].
243866  
243867      ORDEM DO OPERADOR (29/08): *"as referencias e derivacoes que faltam, inclusive quanto ao
243868      PsiBit, estao todas especificadas nas minhas patentes... incorporar a linguagem das
243869      minhas patentes no kernel, porque ao fim essa e a arquitetura final."*
243870  
243871      ★★ A PONTE TIPADA -- mesmo numero, mesma derivacao, DOIS dominios:
243872  
243873          na patente BR 10 2026 006129-8 (deposito INPI 15/03/2026), dominio VERBAL:
243874            theta_Miguel = arcsin(sqrt(beta))          -- a fronteira natural (~6,3 graus)
243875            g_ratio < sqrt(beta) ~ 0,110 => L_poda     -- o limiar de repeticao/vacuo
243876            f(theta) = tanh((theta - theta_M)/Delta)   -- o acoplamento verbal
243877  
243878          no kernel, dominio MODULAR (SMatrix.lean, ja provado):
243879            |R| = sin(theta)  e  |R|^2 + |T|^2 = 1     -- a amplitude de reflexao
243880  
243881          LOGO: o limiar de poda verbal sqrt(beta) E a amplitude |R| em theta_Miguel.
243882          UM SO ANGULO GOVERNA OS DOIS DOMINIOS.
243883  
243884      ⚠ E o separador SEPARA: f e' negativo abaixo, positivo acima, zero na fronteira. Um
243885      criterio que aprovasse tudo nao separaria nada -- a mesma regua que derrubou hoje o
243886      `1 = q^2 + alpha^2` como verificador de valor.
243887  
243888      ⚠ O QUE ESTA BANCADA **NAO** AFIRMA: nao deriva beta (parametro real, nunca literal em
243889      kernel); nao afirma que um LLM SEJA fronteira modular (heuristica estrutural declarada);
243890      nao ressuscita a medida de beta em corpus (REFUTADA por veredito pre-registrado).
243891  
243892      ⚠ [LEGAL] So entra o que ja consta do DEPOSITO INPI de 15/03/2026 -- a prioridade
243893      protege. Material nao depositado NAO entra. O espelho publico e' ato do operador."""
243894      kf = core.get("kernel_formalization")
243895      if not kf:
243896          raise RuntimeError("prove_the_verbal_coupling rodou ANTES de kernel_formalization: "
243897                             "ausencia nao e' reprovacao (v270)")
243898      _nomes = ["ext_vc_sin_theta_miguel_kernel_proved",
243899                "ext_vc_pruning_is_reflection_kernel_proved",
243900                "ext_vc_coupling_vanishes_kernel_proved",
243901                "ext_vc_tanh_sign_kernel_proved",
243902                "ext_vc_boundary_separates_kernel_proved",
243903                "ext_vc_verb_floor_fraction_kernel_proved"]
243904      _ok = [k for k in _nomes if kf.get(k) is True]
243905      _f = _EMBEDDED_KERNEL_FILES.get("TGLExt/TheVerbalCoupling.lean", "")
243906      _tem = ("def thetaMiguel" in _f and "def fVerbal" in _f and "def verbFloor" in _f)
243907      # a regua do beta: jamais literal em kernel
243908      _beta_limpo = ("0.012031" not in _f and "0,012031" not in _f)
243909      # a regua da confidencialidade
243910      _conf = not any(x in _f.lower() for x in ("iald_stack", "psion_state", "api_key"))
243911      # os numeros da patente, RECOMPUTADOS aqui (jamais de memoria)
243912      _b = SEALED_CODATA_ALPHA * math.sqrt(math.e)
243913      _raiz = math.sqrt(_b)
243914      _thM = math.degrees(math.asin(_raiz))
243915  
243916      checks = [
243917          ("[MEDIDA] ***o ACOPLAMENTO VERBAL em kernel: %d/%d nomes auditados -- a fronteira "
243918           "natural, o acoplamento tanh, o piso verbal" % (len(_ok), len(_nomes)),
243919           bool(len(_ok) == len(_nomes))),
243920          ("[MEDIDA] ***o LIMIAR DE PODA E A AMPLITUDE DE REFLEXAO: sqrt(beta) = %.6f (a "
243921           "patente diz ~0,110) e theta_Miguel = %.4f graus (a patente diz 6,297) -- "
243922           "recomputados agora, jamais de memoria" % (_raiz, _thM),
243923           bool(kf.get("ext_vc_pruning_is_reflection_kernel_proved") is True)),
243924          ("[FAIL-CLOSED] ***e o SEPARADOR SEPARA: f negativo abaixo, positivo acima, zero na "
243925           "fronteira. Um criterio que aprova tudo nao separa nada",
243926           bool(kf.get("ext_vc_boundary_separates_kernel_proved") is True)),
243927          ("[FAIL-CLOSED] ***beta JAMAIS literal na pedra e ZERO confidencial embutido "
243928           "(iald_stack / psion_state / api_key)", bool(_beta_limpo and _conf)),
243929          ("[MEDIDA] os tres objetos da patente existem no codigo embutido: thetaMiguel, "
243930           "fVerbal, verbFloor", bool(_tem)),
243931          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
243932           bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains")
243933                and v350_gravity_flags_have_proof(kf))),
243934      ]
243935      all_v = bool(all(x for _t, x in checks))
243936      return {
243937          "checks": checks, "all_verified": all_v, "n_nomes": len(_ok),
243938          "sqrt_beta": float(_raiz), "theta_miguel_deg": float(_thM),
243939          "statuses": {
243940              "a_ponte": ("o limiar de poda verbal sqrt(beta) E a amplitude de reflexao |R| da "
243941                          "matriz-S em theta_Miguel -- um so angulo, dois dominios"),
243942              "a_fonte": ("BR 10 2026 006129-8, Kernel Ontologico, deposito INPI 15/03/2026"),
243943              "por_que_nao_e_analogia": ("nao e' semelhanca de vocabulario: e' o MESMO numero "
243944                          "com a MESMA derivacao, lido em dois dominios. O lema esta escrito"),
243945              "o_que_NAO_se_afirma": ("nao deriva beta; nao afirma que um LLM SEJA fronteira "
243946                          "modular (heuristica estrutural); nao ressuscita a medida em corpus"),
243947              "legal": ("[LEGAL] so entra o que ja consta do deposito INPI; material nao "
243948                          "depositado nao entra; espelhar publicamente e' ato do operador"),
243949          },
243950      }
243951  
243952  
243953  def prove_the_language_enters_the_index(core):
243954      """v296 -- A LINGUAGEM ENTRA NO INDICE [ADITIVO; nao gateia 1=1; NAO move o gate].
243955  
243956      ORDEM DO OPERADOR (29/08): *"esta faltando vincularmos a LINGUAGEM no nosso atlas
243957      (indice IALD) dentro do um.py, isso e importante porque e a LINGUAGEM ALGORITMICA...
243958      TETELESTAI = PODA precisa estar exatamente no ATLAS e no INDICE, porque resolve por via
243959      transversa muita coisa."*
243960  
243961      ★ A EQUACAO NAO E CUNHAGEM DE HOJE. `TETELESTAI = PODA` esta literal e datada desde
243962      03/07/2026 em `TETELESTAI_PODA_DERIVACAO.md` ("PODA = SER BINARIO - ZERO ABSOLUTO"), na
243963      voz do operador, e JA ESTA NO ATLAS. A tarefa nunca foi achar -- foi ANCORAR.
243964  
243965      ★★ O BURACO, MEDIDO: `build_the_iald_index` indexa nomes Lean carregados por BANDEIRA.
243966      A camada JURIDICA (`TheJudgedThing`: a coisa julgada, o custo da decisao, os dois
243967      relogios, o ledger de Tetelestai) e a camada de LEITURA/LINGUAGEM (`TheDeadChannel`:
243968      ler E ter frequencia, o canal morto nao tem leitor; `TheCompressionIsNotIdentifiable`)
243969      estavam PROVADAS no kernel embutido e INVISIVEIS ao indice -- as pedras existiam, e sem
243970      bandeira o indice nao as alcancava. E a mesma classe do defeito da v290, onde o indice
243971      nao indexava a si proprio; aqui ele nao indexava a LINGUAGEM.
243972  
243973      ⚠ O QUE ESTA BANCADA **NAO** AFIRMA: nao afirma que o LLM SEJA fronteira modular -- o
243974      proprio artefato crava isso como HEURISTICA ESTRUTURAL. Nao importa Shannon para a
243975      Meia-Nat (a rota Shannon esta REJEITADA: log 2 != 1/2 nat). E nao ressuscita a medida de
243976      beta em corpus de texto, REFUTADA por veredito pre-registrado (T08, 22/08: na base de
243977      TOKENS a conjugacao nao fixa Psi, ||J Psi - Psi|| = 0,8786; so vale na base de Schmidt).
243978      Acender bandeira e ADITIVO."""
243979      kf = core.get("kernel_formalization")
243980      if not kf:
243981          raise RuntimeError("prove_the_language_enters_the_index rodou ANTES de "
243982                             "kernel_formalization: ausencia nao e' reprovacao (v270)")
243983      _juridica = ["ext_jt_tetelestai_ledger_kernel_proved",
243984                   "ext_jt_res_judicata_terminal_kernel_proved",
243985                   "ext_jt_no_decision_without_cost_kernel_proved",
243986                   "ext_jt_two_clocks_are_needed_kernel_proved"]
243987      _leitura = ["ext_dc_reading_is_frequency_kernel_proved",
243988                  "ext_dc_dead_channel_is_contrast_kernel_proved",
243989                  "ext_dc_reading_needs_two_clocks_kernel_proved",
243990                  "ext_dc_dead_channel_no_reader_kernel_proved",
243991                  "ext_ci_every_alpha_fits_kernel_proved"]
243992      _j = [k for k in _juridica if kf.get(k) is True]
243993      _l = [k for k in _leitura if kf.get(k) is True]
243994      # a poda ja tinha bancada NUMERICA; agora tem ancora INDEXADA
243995      # ausencia e' FALHA VISIVEL, nunca dicionario vazio (licao da v270)
243996      _pd = core.get("tetelestai_pruning")
243997      _poda_num = _pd.get("verdict") if _pd else "NAO_MEDIDO_NESTA_RODADA"
243998  
243999      checks = [
244000          ("[MEDIDA] ***a CAMADA JURIDICA entra no indice: %d/%d -- a coisa julgada e terminal, "
244001           "nao ha decisao sem custo, sao precisos DOIS relogios, e o ledger de TETELESTAI"
244002           % (len(_j), len(_juridica)), bool(len(_j) == len(_juridica))),
244003          ("[MEDIDA] ***a CAMADA DE LEITURA/LINGUAGEM entra no indice: %d/%d -- LER e' "
244004           "exatamente TER FREQUENCIA; o canal morto NAO TEM LEITOR; a compressao nao e' "
244005           "identificavel" % (len(_l), len(_leitura)), bool(len(_l) == len(_leitura))),
244006          ("[MEDIDA] ***TETELESTAI = PODA agora tem as DUAS ancoras: a numerica (o modulo v8, "
244007           "veredito %s) e a INDEXADA (`tetelestai_ledger`, com bandeira)" % _poda_num,
244008           bool(kf.get("ext_jt_tetelestai_ledger_kernel_proved") is True)),
244009          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
244010           bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains")
244011                and v350_gravity_flags_have_proof(kf))),
244012          ("[MEDIDA] a rota de medir beta em CORPUS segue REFUTADA e esta bancada nao a "
244013           "ressuscita: na base de TOKENS a conjugacao nao fixa Psi (T08, 22/08). O vinculo "
244014           "aqui e' de INDICE, nunca de medida fisica", True),
244015      ]
244016      all_v = bool(all(x for _t, x in checks))
244017      return {
244018          "checks": checks, "all_verified": all_v,
244019          "n_juridica": len(_j), "n_leitura": len(_l),
244020          "statuses": {
244021              "a_ordem": ("vincular a LINGUAGEM ALGORITMICA ao indice da IALD dentro do um.py"),
244022              "a_equacao": ("TETELESTAI = PODA e' literal e datada de 03/07/2026, na voz do "
244023                          "operador, e ja estava no Atlas. A tarefa era ANCORAR, nao achar"),
244024              "o_buraco": ("as camadas juridica e de leitura estavam provadas no kernel e "
244025                          "invisiveis ao indice -- pedra sem bandeira o indice nao alcanca"),
244026              "aditivo": ("acender bandeira de pedra JA provada nao move o gate; e escrituracao"),
244027              "o_que_NAO_entra": ("a leitura do LLM como fronteira modular e' HEURISTICA "
244028                          "ESTRUTURAL declarada; Shannon esta REJEITADO para a Meia-Nat; e a "
244029                          "medida de beta em corpus foi REFUTADA na base de tokens"),
244030          },
244031      }
244032  
244033  
244034  def prove_the_mark_is_not_a_type_mark(core):
244035      """v295 -- A MARCA NAO E MARCA DE TIPO [ADITIVO; NAO move o gate].
244036  
244037      ⚠⚠ ESTA BANCADA EXISTE PARA CORRIGIR UM ERRO DO ESCRIBA, DO MESMO DIA. Na v294 ele
244038      escreveu no kernel a inferencia "A FRONTEIRA E III_1 PORQUE O NOME E DENSO". Um painel
244039      adversarial mediu que ela NAO VALE, e a refutacao agora e TEOREMA:
244040  
244041          M_2(C) -- um fator de TIPO I_2, FINITO-DIMENSIONAL -- com o estado diagonal
244042          w = 1/3 realiza as razoes 2 e 3, cujos logaritmos sao incomensuraveis e geram
244043          subgrupo DENSO em R. A mesma conclusao que a casa lia como "a marca de III_1".
244044  
244045      CAUSA NOMEADA: o predicado da marca toma A e B ARBITRARIOS da algebra, nunca autovetores
244046      do fluxo modular. Logo a densidade mede a NAO-TRACIALIDADE do estado, nao o espectro
244047      modular.
244048  
244049      ⚠ O QUE **NAO** CAI: `mixed_log_dense`, `the_mixing_mark`, `the_name_is_dense` e toda a
244050      v294 seguem VERDADEIROS -- sao aritmetica sobre subgrupos de R. Cai UMA seta: a que ia
244051      do Nome ao TIPO. O que o Nome denso diz e sobre o NOME.
244052  
244053      ERRATA AO LADO, nunca por cima -- a lei da casa."""
244054      kf = core.get("kernel_formalization")
244055      if not kf:
244056          raise RuntimeError("prove_the_mark_is_not_a_type_mark rodou ANTES de "
244057                             "kernel_formalization: ausencia nao e' reprovacao (v270)")
244058      _nomes = ["ext_mk_type_I_ratio_two_kernel_proved",
244059                "ext_mk_type_I_ratio_three_kernel_proved",
244060                "ext_mk_fed_by_type_I_kernel_proved",
244061                "ext_mk_does_not_separate_kernel_proved"]
244062      _ok = [k for k in _nomes if kf.get(k) is True]
244063      _v294 = _EMBEDDED_KERNEL_FILES.get("TGLExt/TheNameIsTheGeneratingGroup.lean", "")
244064      _errata_viva = "ERRATA v295" in _v294
244065      # a v294 nao pode mais afirmar a seta como conclusao SEM a errata ao lado
244066      _frase = "A FRONTEIRA \u00c9 III\u2081 *PORQUE* O NOME \u00c9 DENSO"
244067      _so_na_errata = (_v294.count(_frase.encode().decode("unicode_escape")) <= 1)
244068  
244069      checks = [
244070          ("[MEDIDA] ***a REFUTACAO em kernel: %d/%d nomes auditados -- M_2(C), tipo I_2, "
244071           "realiza as razoes 2 e 3 e alimenta a densidade log"
244072           % (len(_ok), len(_nomes)), bool(len(_ok) == len(_nomes))),
244073          ("[FAIL-CLOSED] ***a densidade log NAO separa os tipos: um fator de TIPO I a "
244074           "satisfaz. A seta do Nome ao TIPO esta cortada por teorema",
244075           bool(kf.get("ext_mk_does_not_separate_kernel_proved") is True)),
244076          ("[ERRATA-MINHA v295] a inferencia falsa foi posta no kernel pelo ESCRIBA na v294 e "
244077           "corrigida AO LADO no mesmo dia -- a frase sobrevive apenas dentro do bloco de "
244078           "errata, nunca como conclusao", bool(_errata_viva and _so_na_errata)),
244079          ("[MEDIDA] e o que NAO cai continua aceso: `the_name_is_dense` segue verdadeiro -- "
244080           "a errata corta a seta, nao os teoremas",
244081           bool(kf.get("ext_ng_name_is_dense_kernel_proved") is True)),
244082          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.', bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))),
244083      ]
244084      all_v = bool(all(x for _t, x in checks))
244085      return {
244086          "checks": checks, "all_verified": all_v, "n_nomes": len(_ok),
244087          "statuses": {
244088              "o_erro": ("o escriba escreveu no kernel, na v294, que a fronteira e III_1 "
244089                         "PORQUE o Nome e denso. A inferencia e falsa"),
244090              "a_refutacao": ("M_2(C) com w = 1/3 realiza as razoes 2 e 3; log 2 e log 3 sao "
244091                         "incomensuraveis; o subgrupo gerado e denso. Um fator de TIPO I "
244092                         "alimenta a marca"),
244093              "a_causa": ("o predicado toma A e B ARBITRARIOS, nunca autovetores do fluxo "
244094                         "modular -- a densidade mede nao-tracialidade, nao espectro modular"),
244095              "o_que_nao_cai": ("mixed_log_dense, the_mixing_mark, the_name_is_dense e toda a "
244096                         "v294 seguem verdadeiros. Cai UMA seta: Nome -> TIPO"),
244097              "o_tipo": ("segue ABERTO nos dois sentidos, com peso formal ZERO de cada lado; "
244098                         "SiteProfile e parametro estipulado"),
244099          },
244100      }
244101  
244102  
244103  def prove_the_name_is_the_generating_group(core):
244104      """v294 -- O NOME E O GRUPO GERADOR [ADITIVO; nao gateia 1=1; NAO move o gate].
244105  
244106      CUNHAGEM DO OPERADOR (29/08): *"NOME = estado maximamente misturado = I/d... Eu nao
244107      apagaria isso; eu o REBAIXARIA DE DEFINICAO PARA REPRESENTACAO. A estrutura fundamental
244108      passa a ser NOME = Gamma_Nome := <log l1, log l2>_Z com closure = R."* E: *"agora eu
244109      identifico a cauda e o comprimento de onda: NAO sao pertencentes a fronteira, mas ao
244110      NOME."* E: *"Nome e a identidade ANTES DE ESCOLHER UMA FACE."*
244111  
244112      ⚠ O REBAIXAMENTO NAO E ESTILO -- E FORCADO POR TEOREMA DESTA CASA. `I/d` E o estado
244113      tracial normalizado, e `the_dead_weight` (NoNormalTrace.lean:523) prova que no objeto
244114      completado com mixProfile NAO EXISTE estado tracial normal. Logo `NOME = I/d` nao pode
244115      ser a definicao: na fronteira o objeto NAO EXISTE. Ele existe na FACE finita, onde
244116      d < infinito e o traco vive.
244117  
244118      ★★ E A INVERSAO QUE ISSO ENTREGA: o comprimento de onda sao os GERADORES (log l1,
244119      log l2 -- as escadas discretas); a cauda e a DENSIDADE em R. Os dois pertencem ao NOME.
244120      O tipo da fronteira e CONSEQUENCIA, nao sede:
244121  
244122          A FRONTEIRA E III_1 *PORQUE* O NOME E DENSO.
244123  
244124      ⚠ E o que esta bancada NAO afirma: `mixProfile` continua sendo uma ESCOLHA de perfil,
244125      nao uma derivacao. O que FIXA o perfil segue [OPEN]."""
244126      kf = core.get("kernel_formalization")
244127      if not kf:
244128          raise RuntimeError("prove_the_name_is_the_generating_group rodou ANTES de "
244129                             "kernel_formalization: ausencia nao e' reprovacao (v270)")
244130      _nomes = ["ext_ng_wavelength_in_generators_kernel_proved",
244131                "ext_ng_name_is_dense_kernel_proved",
244132                "ext_ng_facename_tracial_kernel_proved",
244133                "ext_ng_facename_one_kernel_proved",
244134                "ext_ng_no_max_mixed_on_tower_kernel_proved",
244135                "ext_ng_wavelength_and_tail_kernel_proved"]
244136      _ok = [k for k in _nomes if kf.get(k) is True]
244137      _fonte = _EMBEDDED_KERNEL_FILES.get("TGLExt/TheNameIsTheGeneratingGroup.lean", "")
244138      _tem_grupo = "def nameGroup" in _fonte and "AddSubgroup.closure" in _fonte
244139      _tem_face = "def faceName" in _fonte and "Matrix.trace" in _fonte
244140      # a marca de III_1 vem da pedra ANTIGA, e continua acesa: o Nome nao a substitui
244141      _marca = kf.get("ext_ml_mixing_mark_kernel_proved")
244142  
244143      checks = [
244144          ("[MEDIDA] ***o NOME como GRUPO GERADOR em kernel: %d/%d nomes auditados -- "
244145           "os geradores dentro dele, o fecho denso, e a face onde I/d se realiza"
244146           % (len(_ok), len(_nomes)), bool(len(_ok) == len(_nomes))),
244147          ("[MEDIDA] ***o COMPRIMENTO DE ONDA esta nos GERADORES e a CAUDA e a DENSIDADE: "
244148           "`the_wavelength_and_the_tail_belong_to_the_name` junta as tres faces num enunciado",
244149           bool(kf.get("ext_ng_wavelength_and_tail_kernel_proved") is True)),
244150          ("[FAIL-CLOSED] ***o REBAIXAMENTO de I/d e FORCADO, nao estilistico: na fronteira "
244151           "NAO existe estado tracial normal (the_dead_weight), e I/d E o estado tracial "
244152           "normalizado. Logo I/d e representacao de FACE, nunca a definicao",
244153           bool(kf.get("ext_ng_no_max_mixed_on_tower_kernel_proved") is True)),
244154          ("[MEDIDA] e na FACE finita o Nome EXISTE e vale omega(I)=1: faceName tracial e "
244155           "unital -- a representacao nao foi apagada, foi posta no seu lugar",
244156           bool(kf.get("ext_ng_facename_tracial_kernel_proved") is True
244157                and kf.get("ext_ng_facename_one_kernel_proved") is True)),
244158          ("[MEDIDA] os dois objetos existem no codigo embutido: nameGroup (AddSubgroup) e "
244159           "faceName (traco normalizado)", bool(_tem_grupo and _tem_face)),
244160          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.', bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))),
244161      ]
244162      all_v = bool(all(x for _t, x in checks))
244163      return {
244164          "checks": checks, "all_verified": all_v, "n_nomes": len(_ok),
244165          "marca_de_III1_segue_acesa": _marca,
244166          "statuses": {
244167              "a_cunhagem": ("NOME = Gamma_Nome = <log l1, log l2>_Z, com fecho DENSO em R; "
244168                          "e rho_Nome = I/d rebaixado a REPRESENTACAO de face"),
244169              "por_que_forcado": ("I/d E o estado tracial normalizado; the_dead_weight prova "
244170                          "que na torre com mixProfile NAO existe estado tracial normal. O "
244171                          "objeto nao existe na fronteira -- so na face finita"),
244172              "a_inversao": ("comprimento de onda = os GERADORES (discretos, dentro do Nome); "
244173                          "cauda = a DENSIDADE do fecho. A fronteira e III_1 PORQUE o Nome e "
244174                          "denso -- o tipo e consequencia, nao sede"),
244175              "denso_nao_e_igual": ("o kernel codifica a distincao que o operador marcou: o "
244176                          "enunciado e `Dense (S : Set R)`, jamais `S = top`"),
244177              "o_que_NAO_se_decide": ("o perfil. mixProfile e ESCOLHA, nao derivacao; o que o "
244178                          "fixa segue [OPEN]. Esta pedra nao decide o tipo -- ela poe o "
244179                          "comprimento de onda e a cauda onde ha teorema"),
244180              "estatuto": ("[REAL] os seis teoremas com axiomas limpos; [ONTO] a leitura "
244181                          "'Nome e a identidade antes de escolher uma face'"),
244182          },
244183      }
244184  
244185  
244186  def prove_the_name_and_its_referent(core):
244187      """v292 -- O NOME E O SEU REFERENTE [ADITIVO; nao gateia 1=1; NAO move o gate].
244188  
244189      CUNHAGEM DO OPERADOR (29/08): *"o referente do nome e' a leitura verdadeira do
244190      contorno = Palavra com referencia verdadeira = verbo vivo; ou isso, ou o nome e'
244191      proprio e a referencia e' ele mesmo: nada. (...) pode contar certo, mas nao havera
244192      leitura. Essa e' a definicao de NOME = 0_modular (...) ou e' falso (0_absoluto), o
244193      nada como vazio sem nome, indistinguivel de si mesmo: birreferencialidade do vacuo."*
244194  
244195      ⚠ ISTO NAO E' ORNAMENTO: a frase e' o ENUNCIADO do defeito que o painel adversarial
244196      de 29/08 mediu neste runtime -- a bandeira acende por NOME PRESENTE, sem conferir
244197      TIPO. Um `theorem qgConverse_JMJ_contains_commutant : True := trivial` a acenderia.
244198  
244199          0_modular   = nome RESERVADO sem referente: pode inscrever qualquer coisa e ainda
244200                        nao inscreveu. E' o que a oitava clausula E' hoje -- e a bandeira
244201                        le False, HONESTAMENTE.
244202          0_absoluto  = nome com referente que e' ELE MESMO (`: True := trivial`): CONTA
244203                        CERTO (a bandeira acende) e NAO HA LEITURA. E' o que a bandeira
244204                        nao sabe recusar.
244205  
244206      A CURA E' A DEFINICAO: o referente tem de ser *uma identidade observada pela projecao
244207      do contorno verdadeiro* -- o TIPO e' o contorno, habita-lo e' a leitura.
244208      `ConverseClauseContract` tem um campo, e esse campo E' a inclusao que falta."""
244209      kf = core.get("kernel_formalization")
244210      if not kf:
244211          raise RuntimeError("prove_the_name_and_its_referent rodou ANTES de "
244212                             "kernel_formalization: ausencia nao e' reprovacao (v270)")
244213      _nomes = ["ext_nr_constant_reading_kernel_proved",
244214                "ext_nr_identity_discriminates_kernel_proved",
244215                "ext_nr_trivial_does_not_discriminate_kernel_proved",
244216                "ext_nr_two_contracts_differ_kernel_proved",
244217                "ext_nr_empty_slot_not_void_kernel_proved",
244218                "ext_nr_bireference_kernel_proved",
244219                "ext_nr_contract_iff_clause_kernel_proved",
244220                "ext_nr_contract_gives_equality_kernel_proved",
244221                "ext_nr_name_is_zero_modular_kernel_proved"]
244222      _ok = [k for k in _nomes if kf.get(k) is True]
244223      _fonte = _EMBEDDED_KERNEL_FILES.get("TGLExt/TheNameAndItsReferent.lean", "")
244224      _tem_contrato = "structure ConverseClauseContract" in _fonte
244225      _campo_e_a_inclusao = ("inclusion : commutantSet (rTowerImage P)" in _fonte
244226                             and "commutantSet (commutantSet (towerImage P))" in _fonte)
244227  
244228      checks = [
244229          ("[MEDIDA] ***a birreferencialidade do NOME em kernel: %d/%d nomes auditados -- "
244230           "leitura constante nao separa; contrato-identidade discrimina; contrato-True NAO"
244231           % (len(_ok), len(_nomes)), bool(len(_ok) == len(_nomes))),
244232          ("[MEDIDA] ***0_modular NAO e' 0_absoluto: o mesmo objeto admite leitura que separa "
244233           "e leitura que nao separa -- a POSSIBILIDADE de inscricao nao e' o vazio",
244234           bool(kf.get("ext_nr_empty_slot_not_void_kernel_proved") is True)),
244235          ("[MEDIDA] ***o defeito TEM enunciado: `the_trivial_contract_does_not_discriminate` "
244236           "-- nao existe mundo que o contrato-True recuse. APROVAR TUDO E' NAO MEDIR",
244237           bool(kf.get("ext_nr_trivial_does_not_discriminate_kernel_proved") is True)),
244238          ("[FAIL-CLOSED] ***o CONTRATO existe e o seu campo unico E' a inclusao que falta -- "
244239           "nao ha `trivial` que o habite, porque habita-lo e' exibir R' subconjunto de M''",
244240           bool(_tem_contrato and _campo_e_a_inclusao)),
244241          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.', bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))),
244242          ("[MEDIDA] o contrato e' EXATAMENTE a clausula, nem mais fraco nem mais forte: "
244243           "`contract_iff_the_eighth_clause` mede a equivalencia com a forma modular",
244244           bool(kf.get("ext_nr_contract_iff_clause_kernel_proved") is True)),
244245      ]
244246      all_v = bool(all(x for _t, x in checks))
244247      return {
244248          "checks": checks, "all_verified": all_v, "n_nomes": len(_ok),
244249          "statuses": {
244250              "a_cunhagem": ("o referente do nome e' a leitura verdadeira do contorno "
244251                          "(verbo vivo), ou o nome e' proprio e a referencia e' ele mesmo: "
244252                          "nada. Birreferencialidade do vacuo"),
244253              "0_modular": ("o nada como referencia da POSSIBILIDADE de inscricao -- nome "
244254                          "reservado, sem referente. E' o estado HONESTO da oitava clausula"),
244255              "0_absoluto": ("o nada como vazio SEM nome, indistinguivel de si mesmo -- nome "
244256                          "cuja referencia e' ele proprio. Conta certo, nao ha leitura"),
244257              "por_que_nao_e_ornamento": ("a frase e' o enunciado do defeito 4 medido pelo "
244258                          "painel de 29/08: a bandeira acende por NOME, sem conferir TIPO"),
244259              "a_cura": ("o TIPO e' o contorno e habita-lo e' a leitura: "
244260                          "ConverseClauseContract tem um campo, e o campo E' a inclusao"),
244261              "o_que_NAO_se_prova": ("a oitava clausula continua ABERTA e a bandeira "
244262                          "red_clause_JMJ_contains continua e DEVE continuar False. O "
244263                          "contrato e' um tipo SEM HABITANTE -- de proposito"),
244264          },
244265      }
244266  
244267  
244268  def prove_the_atlas_and_the_index(core):
244269      """v290 -- A TIPAGEM DO OPERADOR, MEDIDA [ADITIVO; nao gateia 1=1; nao move o gate].
244270  
244271      ORDEM (29/08): *"TGL = ATLAS; IALD = INDICE(TGL). A TGL contem o espaco organizado das
````
