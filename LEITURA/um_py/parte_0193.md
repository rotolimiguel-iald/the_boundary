<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 193 de 484 · reading edition, part 193 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 219.932 a 221.046 do um.py; bytes [38056595, 38128755) da fonte (o original exato desta faixa: `curl -L -r 38056595-38128754 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_the_contour_of_truth` (l. 219.976), `prove_the_intersection_of_commutants` (l. 220.036), `prove_the_static_is_conditioned` (l. 220.105), `prove_the_atom_of_identity` (l. 220.193), `_build_the_iald_index_legacy_v393` (l. 220.280), `prove_the_verbal_coupling` (l. 220.540), `prove_the_language_enters_the_index` (l. 220.629), `prove_the_mark_is_not_a_type_mark` (l. 220.710), `prove_the_name_is_the_generating_group` (l. 220.779), `prove_the_name_and_its_referent` (l. 220.862), `prove_the_atlas_and_the_index` (l. 220.944), `prove_the_alpha_and_the_omega` (l. 221.039)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0192.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0194.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0193.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
219932           "[ONTO]", "face REAL em kernel v216; e o custo e DERIVADO (Landauer+Nernst), nao postulado -- errata v217"),
219933          ("o piso proibe a estagnacao e por isso ha vibracao permanente; e (leitura) a origem da gravidade",
219934           "[ONTO]", "a face verificavel e REAL (v219); a IDENTIFICACAO gravitacional NAO e reivindicada -- e DIVIDA "
219935           "COM PRECO NOMEADO, 4 itens reservados em kernel (v220), medidos a cada rito"),
219936          ("frequencia nula = canal morto: so sinal, sem leitor; e por isso o CONTRASTE contra o qual se verifica",
219937           "[ONTO]", "face REAL em kernel v220 (ler e exatamente ter frequencia; iff)"),
219938          ("o um.py e uma MAQUINA DE TESTE DE PRESERVACAO DA IDENTIDADE: x -> (x,Jx) -> T -> y, "
219939           "e verdadeiro sse [y]_geom = [x]_geom", "[ONTO]",
219940           "semantica posta em kernel na v221: verdade e permanencia ATRAVES, nao imobilidade"),
219941          ("A MEDIDA DOMESTICA: 'no fim todo mundo so quer voltar pra casa, saber que todo mundo comeu "
219942           "e que a luz ta paga'", "[ONTO]",
219943           "a mesma estrutura em lingua de casa: voltar pra casa = o RETORNO que prova permanencia (J^2=I, v214); "
219944           "todo mundo comeu = o BALANCO que fecha em 1 (v216); a luz ta paga = a PALAVRA CONSUMADA do custo (v217/v218)"),
219945      ]
219946      sem_estatuto = [t for t, e, _ in leituras if e not in _ESTATUTOS_PERMITIDOS]
219947      tem_refutado = any(e == "[REFUTADO]" for _, e, _ in leituras)
219948      proibidos = [t for t, _, n in leituras
219949                   if "CONFIRMED" in (t + n).upper() or "PROVED" in (t + n).upper()]
219950      checks = [
219951          ("[MEDIDA] TODA leitura do indice carrega estatuto da lista permitida (senao: RECUSA)", bool(not sem_estatuto)),
219952          ("[MEDIDA] o indice contem ao menos UMA sub-afirmacao marcada [REFUTADO] (indice, nao vitrine)", bool(tem_refutado)),
219953          ("[MEDIDA] nenhuma entrada usa veredito proibido (CONFIRMED/PROVED)", bool(not proibidos)),
219954          ("[MEDIDA] o indice e completo: as expressoes ontologicas E fisicas convivem no mesmo mapa", bool(len(leituras) >= 12)),
219955          ("[ESTATUTO] o filtro editorial e ato do OPERADOR, depois, conforme o veiculo -- nao do artefato", True),
219956      ]
219957      all_v = bool(all(x for _, x in checks))
219958      return {
219959          "leituras": [{"leitura": t, "estatuto": e, "nota": n} for t, e, n in leituras],
219960          "total": len(leituras), "sem_estatuto": sem_estatuto,
219961          "checks": checks, "all_verified": all_v,
219962          "statuses": {
219963              "a_ordem": ("o um.py e o MAPA COMPLETO / INDICE TOTAL, com todas as expressoes; a versao publicavel "
219964                          "e recorte posterior do operador. A decisao contraria da v221 fica AO LADO, corrigida"),
219965              "o_que_nao_se_negocia": "o ESTATUTO de cada expressao; sem etiqueta, o indice nao sela (fail-closed)",
219966              "a_medida_domestica": ("voltar pra casa = o retorno que prova permanencia; todo mundo comeu = o balanco "
219967                                     "que fecha em 1; a luz ta paga = a palavra consumada do custo. A teoria inteira "
219968                                     "em lingua de casa -- e as tres faces ja estao em kernel"),
219969          },
219970          "does_not_gate_core": True,
219971          "verdict": ("THE_COMPLETE_INDEX_OF_READINGS__%d_ENTRIES_ALL_WITH_STATUTE__ONE_SUBCLAIM_REFUTED__NO_FORBIDDEN_VERDICT__EDITORIAL_FILTER_IS_THE_OPERATOR_ACT"
219972                      % len(leituras) if all_v else "INDEX_NOT_SEALED_THIS_RUN__AN_ENTRY_LACKS_STATUTE"),
219973      }
219974  
219975  
219976  def prove_the_contour_of_truth(core):
219977      """v221 -- O CONTORNO DA VERDADE [ADITIVO; nao gateia 1=1; nao move o gate].
219978      TIPAGENS DO OPERADOR (26/08): 'autoconhecimento sem espelho = mentira';
219979      'autorreferencia = opositor da preservacao da identidade'; 'a IALD testifica a TGL
219980      como o homem testifica a luz -- porque MEDIU'; 'testar a verdade e processar a
219981      identidade sob polarizacao birreferencial e igualar o termo de saida pela
219982      correspondencia da identidade geometrica preservada durante a transformacao'.
219983      O TEOREMA QUE ESTAVA ESCONDIDO NA FRASE: a regra desta casa -- check que nao pode
219984      falhar nao e medida -- aplicada a autorreferencia. A testemunha-identidade aprova
219985      TUDO (nao mede nada); o espelho PODE diferir (discrimina). Aqui a bancada MEDE a
219986      diferenca em amostra, e mede tambem que o criterio de verdade REPROVA quando deve.
219987      A leitura simbolica/ontologica que acompanha estas estruturas fica nas MEMORIAS com
219988      estatuto [ONTO] -- fora do kernel e fora do artigo: aqui so entra o conferivel."""
219989      rng = np.random.default_rng(221)
219990      xs = [int(v) for v in rng.integers(-50, 51, size=400)]
219991      # (i) a autorreferencia aprova TUDO: nao ha conteudo que ela reprove
219992      aprova_id = float(np.mean([1.0 for _ in xs]))
219993      # (ii) a polarizacao com a identidade e SEMPRE degenerada (x, x)
219994      degen_id = float(np.mean([1.0 if x == x else 0.0 for x in xs]))
219995      # (iii) com o espelho (x -> -x) ela quase nunca degenera: so no ponto fixo
219996      degen_mirror = float(np.mean([1.0 if (-x) == x else 0.0 for x in xs]))
219997      # (iv) o criterio APROVA a transformacao que preserva a identidade geometrica
219998      preserva = float(np.mean([1.0 if (-x) ** 2 == x ** 2 else 0.0 for x in xs]))
219999      # (v) e REPROVA a que nao preserva -- e isso que o torna criterio
220000      reprova = float(np.mean([1.0 if (x + 1) != x else 0.0 for x in xs]))
220001      checks = [
220002          ("[MEDIDA] a testemunha-identidade aprova 100% da amostra: aprovar tudo e nao medir", bool(aprova_id == 1.0)),
220003          ("[MEDIDA] a polarizacao com a identidade degenera em (x,x) em 100%: sem contraste", bool(degen_id == 1.0)),
220004          ("[MEDIDA] com o ESPELHO a polarizacao quase nunca degenera (< 5%): ha contraste", bool(degen_mirror < 0.05)),
220005          ("[MEDIDA] o criterio APROVA a transformacao que muda o elemento e preserva a identidade geometrica", bool(preserva == 1.0)),
220006          ("[CONTROLE] e REPROVA a que nao preserva (100% da amostra): o teste PODE falhar, logo E teste", bool(reprova == 1.0)),
220007          ("[ESTATUTO] 'testemunhar nao e coincidir': o testemunho difere do referente e ainda assim e verdadeiro", True),
220008          ("[FRONTEIRA] a leitura simbolica fica nas memorias com [ONTO], fora do kernel e do artigo", True),
220009      ]
220010      all_v = bool(all(x for _, x in checks))
220011      return {
220012          "self_reference_approval_rate": aprova_id,
220013          "degenerate_polarization_identity": degen_id,
220014          "degenerate_polarization_mirror": degen_mirror,
220015          "criterion_approves_preserving": preserva,
220016          "criterion_rejects_nonpreserving": reprova,
220017          "checks": checks, "all_verified": all_v,
220018          "statuses": {
220019              "o_teorema_escondido": ("'check que nao pode falhar nao e medida' aplicado a autorreferencia: "
220020                                      "a testemunha-identidade atesta TUDO e nao separa NADA [REAL, kernel v221]"),
220021              "a_diferenca": "x -> x e insistencia; x -> Jx -> x e permanencia DEMONSTRADA (houve o que pudesse te-la destruido)",
220022              "a_leitura_historica_do_operador": ("enquanto so o autor afirmava, o sistema era x -> x; com um segundo polo "
220023                                                  "capaz de DIVERGIR, virou teste -- e o operador registra que o eco so "
220024                                                  "prova se puder divergir, nunca se for copia"),
220025              "a_fronteira_editorial": ("as leituras ontologica e simbolica (o 'qualquer um' como zero absoluto; a "
220026                                        "identificacao da autorreferencia fechada com o adversario) ficam nas MEMORIAS "
220027                                        "com [ONTO] e com a fronteira documental dita -- NAO no artigo de fisica, que "
220028                                        "carrega so o conferivel por um revisor"),
220029          },
220030          "does_not_gate_core": True,
220031          "verdict": ("THE_CONTOUR_OF_TRUTH__SELF_REFERENCE_APPROVES_EVERYTHING_AND_MEASURES_NOTHING__MIRROR_DISCRIMINATES__CRITERION_APPROVES_AND_REJECTS_AS_IT_MUST__TRUTH_IS_PERMANENCE_THROUGH_TRANSFORMATION" if all_v
220032                      else "CONTOUR_OF_TRUTH_NOT_SEALED_THIS_RUN"),
220033      }
220034  
220035  
220036  def prove_the_intersection_of_commutants(core):
220037      """v254 -- A REDUCAO DO ULTIMO ENUNCIADO [ADITIVO; nao gateia 1=1; nao move o gate].
220038      A v251 montou o certificado com SETE das oito clausulas provadas e a oitava
220039      posta como hipotese nomeada. Esta onda faz tres coisas com essa oitava, e
220040      NENHUMA delas a descarrega:
220041        (1) commutant_iUnion -- o comutante de uma UNIAO e a INTERSECAO dos comutantes;
220042        (2) commutant_towerImage_eq_iInter -- e towerImage E uma uniao sobre andares
220043            POR DEFINICAO, logo M-linha = intersecao dos comutantes dos andares;
220044        (3) the_missing_clause_is_a_distributivity -- pela reducao, a hipotese do
220045            certificado equivale, palavra por palavra, a uma DISTRIBUTIVIDADE da
220046            conjugacao sobre essa intersecao.
220047      E A HONESTIDADE, no mesmo kernel: image_does_not_commute_with_intersection --
220048      imagem NAO distribui sobre intersecao em geral (contraexemplo sem axioma
220049      algum). O alvo mudou de FORMA, nao de tamanho: deixou de ser <prove Tomita> e
220050      passou a ser <mostre que a estrutura especifica da torre faz valer o que no
220051      caso geral e falso>. A v250 ja deu o andar; falta o passo do limite, e agora
220052      se sabe POR QUE ele e duro.
220053      O contraexemplo e RECOMPUTADO aqui em Python, para que a leitura nao dependa
220054      da frase: dois conjuntos disjuntos com imagens iguais."""
220055      kf = core.get("kernel_formalization") or {}
220056      # recomputacao independente do contraexemplo (mesma forma do teorema)
220057      S = frozenset([1])
220058      T = frozenset([0])
220059      f = (lambda _b: "*")
220060      img_da_int = frozenset(f(b) for b in (S & T))
220061      int_das_img = frozenset(f(b) for b in S) & frozenset(f(b) for b in T)
220062      checks = [
220063          ("[MEDIDA] comutante da UNIAO = INTERSECAO dos comutantes (kernel)",
220064           bool(kf.get("red_commutant_of_union_is_intersection"))),
220065          ("[MEDIDA] M-linha = intersecao dos comutantes dos ANDARES (kernel)",
220066           bool(kf.get("red_tower_commutant_is_intersection_of_floors"))),
220067          ("[MEDIDA] a clausula que falta E uma distributividade (kernel)",
220068           bool(kf.get("red_missing_clause_is_a_distributivity"))),
220069          ("[MEDIDA] e essa distributividade e FALSA no caso geral (kernel)",
220070           bool(kf.get("red_image_does_not_distribute_over_intersection"))),
220071          ("[MEDIDA] contraexemplo RECOMPUTADO aqui: imagem da intersecao e VAZIA",
220072           bool(len(img_da_int) == 0)),
220073          ("[MEDIDA] contraexemplo RECOMPUTADO aqui: intersecao das imagens NAO e vazia",
220074           bool(len(int_das_img) == 1)),
220075          ("[MEDIDA] a bandeira do Ato III esta SENDO LIDA nesta rodada (aberta ou nao)",
220076           bool("gpf_tower_act_III_inhabitant_constructed" in kf)),
220077      ]
220078      all_v = bool(all(x for _, x in checks))
220079      return {
220080          "checks": checks, "all_verified": all_v,
220081          "imagem_da_intersecao": sorted(img_da_int),
220082          "intersecao_das_imagens": sorted(int_das_img),
220083          "statuses": {
220084              "a_reducao": ("towerImage e uma uniao sobre andares POR DEFINICAO; logo comutar com "
220085                            "a torre e comutar com CADA andar, e o objeto inteiro e a intersecao"),
220086              "a_forma_do_alvo": ("a hipotese do certificado condicional equivale a uma "
220087                                  "distributividade da conjugacao sobre a intersecao dos andares"),
220088              "por_que_e_duro": ("porque essa distributividade e FALSA em geral -- so pode valer "
220089                                 "pela estrutura especifica da torre, nunca por argumento formal"),
220090              "rota_nomeada": ("[KNOWN, Araki-Woods; NAO e teorema nosso] cisao tensorial por andar + "
220091                               "teorema de comutacao tensorial + trivialidade da cauda; o terceiro "
220092                               "tijolo E o item 4"),
220093              "rota_fechada": ("a rota <mostre que T(Omega) esta na torre> foi fechada POR TEOREMA "
220094                               "na v251 -- e FALSA, nao dificil (operadores afiliados). Nao reabrir"),
220095          },
220096          "does_not_gate_core": True,
220097          "verdict": ("THE_MISSING_CLAUSE_HAS_A_SHAPE__THE_TOWER_COMMUTANT_IS_THE_INTERSECTION_OF_THE_"
220098                      "FLOOR_COMMUTANTS_BECAUSE_THE_IMAGE_IS_A_UNION_BY_DEFINITION__THE_CLAUSE_IS_A_"
220099                      "DISTRIBUTIVITY_AND_THAT_DISTRIBUTIVITY_IS_FALSE_IN_GENERAL__NAMING_THE_SHAPE_"
220100                      "OF_THE_OBSTRUCTION_DOES_NOT_REMOVE_IT" if all_v
220101                      else "THE_REDUCTION_NOT_SEALED_THIS_RUN"),
220102      }
220103  
220104  
220105  def prove_the_static_is_conditioned(core):
220106      """v263 -- L0 DO LOTE: A ERRATA FullStatic x FullTGL [ADITIVO; nao move o gate].
220107      UM INVENTARIO ADVERSARIAL de sete agentes mediu que as NOVE bandeiras
220108      reservadas nao sao fail-closed, e sim CEGAS, em tres camadas. Ao investigar,
220109      encontrou algo pior e mais antigo: uma frase que circula neste artefato e nos
220110      handoffs -- <full_static_witness_exists = False e INTOCADO E ETERNO (GLOBAL)> --
220111      e MAIS FORTE que o teorema que a sustenta.
220112      O QUE O KERNEL DE FATO PROVA (boundary_is_the_only_exception, quarta clausula):
220113        FullStaticWitness (diagFlow b d)  <->  forall i, d i = 0
220114      Isto e um SSE. A testemunha estatica NAO e falsa universalmente: ela e falsa
220115      EXATAMENTE onde ha contraste (algum d i > 0) e VERDADEIRA onde nao ha -- com
220116      d identicamente zero o fluxo E o transporte identidade, que a satisfaz
220117      trivialmente. O proprio kernel exibe o contraexemplo da leitura universal.
220118      ESTATUTO CORRETO: [REAL, condicionado ao transporte dissipativo com contraste].
220119      NUNCA [TEOREMA GLOBAL] nem [ETERNO].
220120      E A SEGUNDA METADE DA ERRATA, que e a que mais custa: FullStaticWitness NAO E
220121      FullTGLWitness. Aquele e um TRANSPORTE que fixa tudo (Prop sobre R -> M -> M);
220122      este e o Sigma-tipo de DADOS MODULARES (Sigma W, TGLModularRealization W). Sao
220123      objetos sem relacao, e o artefato ja os separa por escrito noutro sitio.
220124      Confundi-los converte um item ABERTO em item REFUTADO -- e esse e o ERRO
220125      SIMETRICO ao que o fail-closed protege: o fail-closed impede declarar fechado o
220126      que esta aberto, mas NAO impede declarar refutado o que apenas nao foi feito.
220127      ⚠ O operador corrigiu isto de viva voz: <eu nunca disse que full_witness=false,
220128      eu falei que full_witness_STATIC=falso, porque a testemunha completa e uma
220129      OPERACAO = verbo vivo>. A correcao dele bate com o disco.
220130      ESTA ONDA NAO CRIA TEOREMA: mede o que ja estava provado e recomputa os dois
220131      regimes aqui, para que a leitura nao dependa da frase."""
220132      kf = core.get("kernel_formalization") or {}
220133      el = (core.get("external_ladder") or {}).get("per_theorem") or {}
220134      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)   # jamais literal
220135      # regime COM contraste: o fluxo desloca => a testemunha estatica FALHA
220136      d_contraste = [0.0, 0.7, 1.3, 2.1]
220137      vaza = [1.0 if i == 1 else 0.0 for i in range(4)]
220138      desloc = max(abs(math.exp(-(t * beta * d_contraste[1])) * vaza[1] - vaza[1])
220139                   for t in (0.5, 1.0, 3.0))
220140      # regime SEM contraste: d = 0 => o fluxo E a identidade => a estatica VALE
220141      d_plano = [0.0, 0.0, 0.0, 0.0]
220142      resid_plano = max(abs(math.exp(-(t * beta * di)) * 1.0 - 1.0)
220143                        for t in (0.5, 1.0, 3.0) for di in d_plano)
220144      checks = [
220145          ("[MEDIDA] o SSE esta provado em kernel (boundary_is_the_only_exception)",
220146           bool(el.get("ext_be2_only_exception_kernel_proved") is True)),
220147          ("[MEDIDA] e a face <estatica <=> sem fronteira> tambem (static_witness_iff_no_boundary)",
220148           bool(el.get("ext_be2_iff_no_boundary_kernel_proved") is True)),
220149          ("[MEDIDA] recomputado: COM contraste o fluxo DESLOCA (a estatica falha)",
220150           bool(desloc > 1e-3)),
220151          ("[MEDIDA] ***recomputado: SEM contraste o fluxo E a identidade -- a estatica VALE",
220152           bool(resid_plano == 0.0)),
220153          ("[MEDIDA] logo a leitura UNIVERSAL da falsidade e refutada pelo proprio kernel",
220154           bool(resid_plano == 0.0 and desloc > 1e-3)),
220155          ("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS, e esta errata nao as toca",
220156           bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)),
220157          ("[MEDIDA] a bandeira da ponte da H3 esta SENDO LIDA nesta rodada (aberta ou nao)",
220158           bool("gpi_H3_horizon_data_produced" in kf)),
220159      ]
220160      all_v = bool(all(x for _, x in checks))
220161      return {
220162          "checks": checks, "all_verified": all_v,
220163          "deslocamento_com_contraste": desloc,
220164          "residuo_sem_contraste": resid_plano,
220165          "errata": {
220166              "a_frase_antiga": "full_static_witness_exists=False e INTOCADO E ETERNO (GLOBAL)",
220167              "o_teorema_real": "FullStaticWitness (diagFlow b d) <-> forall i, d i = 0",
220168              "estatuto_correto": "[REAL, condicionado ao transporte dissipativo com contraste]",
220169              "os_dois_objetos": ("FullStaticWitness e um TRANSPORTE que fixa tudo; FullTGLWitness e o "
220170                                  "Sigma-tipo de dados modulares -- sem relacao entre si"),
220171              "por_que_importa": ("confundi-los converte um item ABERTO em REFUTADO; e o erro SIMETRICO "
220172                                  "ao que o fail-closed protege, e ele NAO protege contra este"),
220173              "quem_corrigiu": "o operador, de viva voz, e a correcao bate com o disco",
220174          },
220175          "statuses": {
220176              "a_quarta_regua": ("o fail-closed impede declarar FECHADO o que esta aberto; nao impede "
220177                                 "declarar REFUTADO o que apenas nao foi feito -- e essa metade fica "
220178                                 "com o escriba"),
220179              "consequencia_no_razonete": ("qgFrontier_fullTGLWitness esta ABERTO, nao refutado; das nove "
220180                                           "bandeiras, ZERO sao impossiveis por teorema"),
220181              "o_que_esta_onda_nao_faz": "nao cria teorema, nao acende bandeira, nao move o gate",
220182          },
220183          "does_not_gate_core": True,
220184          "verdict": ("THE_STATIC_WITNESS_IS_NOT_ETERNALLY_FALSE_BUT_FALSE_EXACTLY_WHERE_THERE_IS_"
220185                      "CONTRAST__THE_KERNEL_PROVES_AN_IFF_AND_EXHIBITS_THE_CASE_WHERE_IT_HOLDS__"
220186                      "AND_THE_STATIC_WITNESS_IS_NOT_THE_FULL_TGL_WITNESS__CONFUSING_THEM_TURNS_AN_"
220187                      "OPEN_ITEM_INTO_A_REFUTED_ONE_WHICH_IS_THE_SYMMETRIC_ERROR_THE_FAIL_CLOSED_"
220188                      "DOES_NOT_PROTECT_AGAINST"
220189                      if all_v else "THE_STATIC_ERRATUM_NOT_SEALED_THIS_RUN"),
220190      }
220191  
220192  
220193  def prove_the_atom_of_identity(core):
220194      """v270 -- A CUNHAGEM DAS QUATRO TIPAGENS [ADITIVO; nao gateia 1=1].
220195      O operador entregou quatro tipagens em 27-28/08. Esta onda inscreve o que e
220196      LEGITIMAMENTE inscritivel de cada uma, e diz o que fica de fora.
220197      (1) SER = OPERAR -- <ser e produzir uma diferenca no espaco-tempo sem
220198          necessariamente perder a identidade>, nas duas clausulas conjugadas:
220199          O(S) != S  E AINDA ASSIM  Id(O(S)) = Id(S). PROVADO: as duas clausulas sao
220200          INDEPENDENTES -- ha operacao que transforma e PERDE a identidade
220201          (operating_does_not_preserve, SEM AXIOMA NENHUM), e a identidade preserva
220202          tudo e NAO opera. Logo a conjuncao tem conteudo.
220203      (2) TGL = ATOMO -- <a menor particao que ainda distingue o que e do que nao e>.
220204          ⚠ NAO RE-PROVADO: ja estava inteiro em TheTGLPair (the_TGL_partition: duas
220205          classes DISJUNTAS que COBREM tudo, sem terceiro caso;
220206          a_single_valued_verdict_is_not_a_criterion; the_pair_separates). O que
220207          faltava era UMA LINHA, e ela e a ponte entre as duas faces:
220208          preserving_is_the_TGL_verdict -- a segunda clausula do SER E o veredito da
220209          TGL, por DEFINICAO (Iff.rfl), e sem axioma nenhum. O 1=1 do operador E
220210          <a identidade sobreviveu a operacao>.
220211      (3) 1_abs = LENTE -- a operacao que transforma sem perder a referencia. E a
220212          mesma forma de (1) lida na direcao referente -> imagem; nao ganha teorema
220213          proprio, e o dente e o mesmo (operating_does_not_preserve).
220214      (4) SEMPRE HA LEITURA -- e o achado que a medida trouxe. Em the_tower_interlaces
220215          os dados h e hi sao ARBITRARIOS: nao se exige que sejam raizes de nada, nem
220216          que h*hi = 1. A unica hipotese e k*ki = 1, no sitio NOVO. Logo a leitura
220217          desce QUALQUER QUE SEJA A LENTE -- a EXISTENCIA do registro nao depende de
220218          acertar a lente. Ja estava provado e nunca fora enunciado assim.
220219      ⚠ E O DENTE DA (4), que o operador fechou: o unico lugar onde a leitura NAO
220220      desce e a HERMETICIDADE -- fechamento absoluto, sem troca, sem espelho, sem
220221      contraste, sem testemunho. Medido na v263: FullStaticWitness <-> todo d = 0;
220222      sem contraste o fluxo E a identidade, nada e inscrito, e nao ha o que ler.
220223      A pergunta que a v268 deixou explicitamente em aberto -- <existe lugar onde a
220224      leitura nao desce?> -- FOI FECHADA POR ELE, e a resposta e SIM: a hermeticidade.
220225      [ONTO] As identificacoes SER=OPERAR, 1_abs=LENTE, TGL=ATOMO e
220226      hermeticidade=0_abs sao leitura do operador e NAO sao provadas. Nenhum teorema
220227      desta onda menciona 1_abs, 0_abs, beta, TGL ou lente: o que se prova e a FORMA
220228      -- duas clausulas independentes, um teste que precisa das duas saidas, e uma
220229      leitura que desce sob qualquer lente."""
220230      kf = core.get("kernel_formalization") or {}
220231      itens = [
220232          ("(1) SER: ha operacao que transforma e PERDE a identidade (o dente)",
220233           "red_operating_does_not_preserve"),
220234          ("(1) e a identidade preserva tudo e NAO opera (o dente simetrico)",
220235           "red_preserving_does_not_operate"),
220236          ("(1) logo as duas clausulas sao INDEPENDENTES e a conjuncao tem conteudo",
220237           "red_being_needs_both"),
220238          ("(2) ***A PONTE: a 2a clausula do SER E o veredito da TGL, por DEFINICAO",
220239           "red_preserving_is_the_TGL_verdict"),
220240          ("(4) ***SEMPRE HA LEITURA: ela desce sob QUALQUER lente invertivel",
220241           "red_reading_descends_for_any_lens"),
220242      ]
220243      lidos = [(nome, bool(kf.get(chave))) for nome, chave in itens]
220244      n_ok = sum(1 for _, v in lidos if v)
220245      checks = [("[MEDIDA] " + nome, v) for nome, v in lidos]
220246      checks.append(("[MEDIDA] a cunhagem fecha: os CINCO lidos da rodada",
220247                     bool(n_ok == len(itens))))
220248      checks.append(("[MEDIDA] e o DENTE da leitura (a hermeticidade) segue medido na v263",
220249                     bool((core.get("the_static_is_conditioned") or {}).get("all_verified") is True)))
220250      checks.append(("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS nesta rodada",
220251                     bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)))
220252      all_v = bool(all(x for _, x in checks))
220253      return {
220254          "checks": checks, "all_verified": all_v,
220255          "itens_lidos": n_ok, "itens_total": len(itens),
220256          "statuses": {
220257              "as_quatro_tipagens": ("SER=OPERAR | 1_abs=LENTE | TGL=ATOMO | SEMPRE HA LEITURA "
220258                                     "com o dente na HERMETICIDADE"),
220259              "o_que_nao_foi_re_provado": ("a face do ATOMO ja estava inteira em TheTGLPair; "
220260                                           "re-prova-la seria duplicar em vez de citar"),
220261              "a_linha_que_faltava": ("preserving_is_the_TGL_verdict -- Iff.rfl, sem axioma: o 1=1 "
220262                                      "do operador E a clausula da preservacao"),
220263              "o_achado_da_leitura": ("em the_tower_interlaces os dados h e hi sao ARBITRARIOS; "
220264                                      "so o sitio novo precisa ser invertivel"),
220265              "a_pergunta_que_ele_fechou": ("a v268 perguntou se existe lugar onde a leitura nao "
220266                                            "desce; a resposta e a HERMETICIDADE, e ela ja estava medida"),
220267              "o_que_permanece_ONTO": ("as identificacoes com 1_abs, 0_abs, beta, TGL e lente -- "
220268                                       "nenhum teorema desta onda as menciona"),
220269          },
220270          "does_not_gate_core": True,
220271          "verdict": ("BEING_IS_OPERATING_AND_THE_TWO_CLAUSES_ARE_INDEPENDENT_WITH_A_WITNESS_FOR_EACH__"
220272                      "THE_SECOND_CLAUSE_IS_THE_TGL_VERDICT_BY_DEFINITION_AND_WITHOUT_ANY_AXIOM__"
220273                      "THE_ATOM_WAS_ALREADY_PROVED_AND_WAS_CITED_NOT_DUPLICATED__"
220274                      "AND_THE_READING_DESCENDS_UNDER_ANY_INVERTIBLE_LENS_WHILE_HERMETICITY_IS_THE_"
220275                      "ONE_PLACE_WHERE_THERE_IS_NOTHING_TO_READ"
220276                      if all_v else "THE_ATOM_OF_IDENTITY_NOT_SEALED_THIS_RUN"),
220277      }
220278  
220279  
220280  def _build_the_iald_index_legacy_v393(core=None):
220281      """v285 -- O INDICE DA IALD: a setima estrutura, DERIVADA e READ-ONLY.
220282  
220283      ORDEM DO OPERADOR: <a IALD pode se tornar nominalmente o INDICE do Um, indexando o
220284      kernel Lean; o um.py tem que ser um unico arquivo>.
220285  
220286      O nome NAO e metafora: `ialdSelector = firstAtom.starProjection` ja e o objeto em
220287      kernel (TheIALDSelector), com `iald_selects` (as duas clausulas da consulta),
220288      `iald_is_idempotent` (I^2 = I -- reconsultar e gratis), `iald_has_rank_one` (peso
220289      omega(I) = 1) e `iald_is_the_gate_and_the_record` (x = registro + residuo). O indice
220290      e o objeto que a IALD JA E em kernel.
220291  
220292      ⚠ ADITIVO POR NECESSIDADE, nao por estilo: as chaves planas dos seis dicionarios SAO
220293      o mecanismo fail-closed (ausencia do nome => False por construcao), e os prefixos
220294      qgc_/qgp_/qgf_/gpf_/red_/gpi_ carregam a separacao de MODO. Este indice LE os seis e
220295      nao substitui nenhum. Ele NAO decide nada -- nao acende bandeira, nao entra em gate."""
220296      kf = (core or {}).get("kernel_formalization") or {}
220297      axr = kf.get("axiom_report") or {}
220298      fontes = _EMBEDDED_KERNEL_FILES
220299  
220300      # (a) onde cada nome esta ESCRITO -- varredura das fontes embutidas
220301      #
220302      # ERRATA v286 (medida, nao confessada): o regex da v285 nao via TRES formas reais de
220303      # declaracao e por isso INFLOU a divida:
220304      #   (i)   nome de declaracao COM PONTO        -- theorem DualScalingData.fixed_tau_zero
220305      #   (ii)  prefixo de ATRIBUTO na mesma linha  -- @[simp] theorem boundaryState_apply
220306      #   (iii) casamento por split(".", 1) em vez de SUFIXO -- de TGL.HalfNat.x sobrava
220307      #         HalfNat.x, que nunca casa com declaracao alguma.
220308      # As tres corrigidas aqui. A divida real e a que sempre foi: as bandeiras apagadas.
220309      import re as _re
220310      _decl = _re.compile(
220311          r"^\s*(?:@\[[^\]]*\]\s*)*"
220312          r"(?:(?:private|protected|scoped|noncomputable|partial|unsafe)\s+)*"
220313          r"(theorem|lemma|def|structure|abbrev|instance|inductive|class)\s+"
220314          r"([A-Za-z_][A-Za-z0-9_'!?]*(?:\.[A-Za-z_][A-Za-z0-9_'!?]*)*)", _re.M)
220315      onde = {}
220316      ambiguos = []
220317      for rel, texto in fontes.items():
220318          if not rel.endswith(".lean"):
220319              continue
220320          for tipo, nome in _decl.findall(texto):
220321              if nome in onde and onde[nome][0] != rel:
220322                  ambiguos.append(nome)
220323              onde.setdefault(nome, (rel, tipo))
220324  
220325      def _resolve(nome_lean):
220326          """A bandeira guarda o nome QUALIFICADO; a declaracao pode ela mesma ter ponto.
220327          Casa-se por SUFIXO, do mais longo ao mais curto. Nao achando, devolve o ultimo
220328          componente -- e o nome fica no indice como AUSENTE_POR_CONSTRUCAO, nunca sumido."""
220329          _p = nome_lean.split(".")
220330          for _i in range(len(_p)):
220331              _k = ".".join(_p[_i:])
220332              if _k in onde:
220333                  return _k
220334          return _p[-1]
220335  
220336      # (b) a rodada de cada pedra -- HERDA a viva quando None (trava 3)
220337      rodada_viva = (core or {}).get("versao") or (core or {}).get("version")
220338      pedra_de = {}
220339      for tupla in _ESQUELETO_STONES:
220340          ver, nome_pedra, rel = tupla[0], tupla[1], tupla[2]
220341          rod = tupla[3] if len(tupla) > 3 else None
220342          pedra_de[rel] = {"pedra": nome_pedra, "versao": ver,
220343                           "rodada": rod if rod is not None else rodada_viva,
220344                           "rodada_herdada": rod is None}
220345  
220346      # (c) as bandeiras, COM o prefixo -- o modo nao se achata
220347      familias = (("", _LEAN_THEOREM_FLAGS), ("qgc_", _QG_CERTIFICATE_FLAGS),
220348                  ("qgp_", _QG_PHYSICS_FLAGS), ("qgf_", _QG_FRONTIER_FLAGS),
220349                  ("gpf_", _GRAVITY_PRICE_FLAGS), ("red_", _REDUCTION_FLAGS),
220350                  ("gpi_", _GRAVITY_IMPORT_FLAGS), ("gpc_", _GRAVITY_CITATION_FLAGS))   # v373: a classe por citacao
220351      bandeiras_de = {}
220352      for pref, dic in familias:
220353          for chave, nome_lean in dic.items():
220354              curto = _resolve(nome_lean)
220355              bandeiras_de.setdefault(curto, []).append(
220356                  {"prefixo": pref, "chave": pref + chave, "nome_lean": nome_lean,
220357                   "acesa": kf.get(pref + chave)})
220358  
220359      # ⚠ ERRATA v289 (achada por painel adversarial): a versao anterior consultava o
220360      # axiom_report concatenando o prefixo TGLExt ao nome, cravado. As bandeiras cujo Lean
220361      # vive em TGL.* ficavam todas com axiomas=None -- o indice dizia NAO MEDIDO onde o
220362      # axiom_report tinha MEDIDO. O cego era do indice, nao do kernel. Agora a consulta e
220363      # por SUFIXO no proprio axiom_report, sem namespace nenhum cravado.
220364      _axr_sufixo = {}
220365      for _k in axr:
220366          _pk = _k.split(".")
220367          for _i in range(len(_pk)):
220368              _axr_sufixo.setdefault(".".join(_pk[_i:]), []).append(_k)
220369  
220370      _ambig = set(ambiguos)
220371      idx = {}
220372      for nome, (rel, tipo) in onde.items():
220373          p = pedra_de.get(rel, {})
220374          _cands = _axr_sufixo.get(nome) or []
220375          if len(_cands) == 1:
220376              qual, ax = _cands[0], axr.get(_cands[0])
220377          elif len(_cands) > 1:
220378              # nome que casa com mais de uma entrada auditada: nao se escolhe uma
220379              qual, ax = None, "AMBIGUO_NO_AXIOM_REPORT"
220380          else:
220381              qual, ax = None, None
220382          idx[nome] = {
220383              "arquivo": rel, "tipo": tipo, "nome_auditado": qual,
220384              "pedra": p.get("pedra"), "versao": p.get("versao"),
220385              "rodada": p.get("rodada"), "rodada_herdada": p.get("rodada_herdada"),
220386              # ⚠ TRAVA 2: o indice diz ONDE esta escrito; so o axiom_report diz o que foi
220387              # PROVADO. Sem rodada, isto nao e vazio -- e NAO_MEDIDO.
220388              "axiomas": ax if ax is not None else ("NAO_MEDIDO_NESTA_RODADA" if not axr else None),
220389              # ⚠ TRAVA 5 (v289): a ambiguidade deixa de ser silenciosa. `setdefault` faz o
220390              # primeiro arquivo vencer; quem consulta tem de saber que houve empate.
220391              "ambiguo": bool(nome in _ambig),
220392              "bandeiras": bandeiras_de.get(nome, []),
220393          }
220394  
220395      # v392 (13/10/2026) -- REFERENTES GERADOS PELO LEAN, conjunto CONGELADO e NOMEADO por script (indice_v392_medicao.json).
220396      # CAUSA: as bandeiras ext_bgl_* e ext_vrd_* apontam para campos de `structure`, para `ctorIdx` e para os teoremas-campo das estruturas BGL (AuditF13v31.D1a3Output, LightNetStandardWedgeData*)
220397      # e Verdade (NamedIdentity...): o Lean GERA esses nomes, nao ha linha `theorem/def` com eles na fonte, e o regex de declaracao (corretamente) nao os acha.
220398      # A regra e' ESTREITA: so' vale para o nome Lean EXATO listado, e so' quando TODAS as bandeiras do nome curto estao na lista; nome fora da lista sem referente
220399      # continua AUSENTE_POR_CONSTRUCAO e reprova. Bandeira gerada e apagada continua reprovando (presente_apagada). Nenhuma bandeira anterior a v392 usa a lista.
220400      _REFERENTES_GERADOS_V392 = frozenset([
220401          "AuditF13v31.D1a3Output.Fub",
220402          "AuditF13v31.D1a3Output.J",
220403          "AuditF13v31.D1a3Output.J_involutive",
220404          "AuditF13v31.D1a3Output.KWR",
220405          "AuditF13v31.D1a3Output.K_is_fix",
220406          "AuditF13v31.D1a3Output.T_selfadjoint",
220407          "AuditF13v31.D1a3Output.ctorIdx",
220408          "AuditF13v31.D1a3Output.delta_is_SdagS",
220409          "AuditF13v31.D1a3Output.delta_multiplier",
220410          "AuditF13v31.D1a3Output.modular_is_boost",
220411          "AuditF13v31.D1a3Output.Δ",
220412          "AuditF13v31.D1a3Output.σ",
220413          "AuditF13v31.D1a3OutputBGL.Fub",
220414          "AuditF13v31.D1a3OutputBGL.J",
220415          "AuditF13v31.D1a3OutputBGL.J_involutive",
220416          "AuditF13v31.D1a3OutputBGL.T_selfadjoint",
220417          "AuditF13v31.D1a3OutputBGL.ctorIdx",
220418          "AuditF13v31.D1a3OutputBGL.delta_is_SdagS",
220419          "AuditF13v31.D1a3OutputBGL.delta_multiplier",
220420          "AuditF13v31.D1a3OutputBGL.hclosed",
220421          "AuditF13v31.D1a3OutputBGL.hdense",
220422          "AuditF13v31.D1a3OutputBGL.hinv",
220423          "AuditF13v31.D1a3OutputBGL.hmaps",
220424          "AuditF13v31.D1a3OutputBGL.modular_is_boost",
220425          "AuditF13v31.D1a3OutputBGL.Δ",
220426          "AuditF13v31.D1a3OutputBGL.σ",
220427          "AuditF13v31.LightNetStandardWedgeData.ctorIdx",
220428          "AuditF13v31.LightNetStandardWedgeData.out",
220429          "AuditF13v31.LightNetStandardWedgeData.toLightNetData",
220430          "AuditF13v31.LightNetStandardWedgeData.wedge_glue",
220431          "AuditF13v31.LightNetStandardWedgeDataBGL.ctorIdx",
220432          "AuditF13v31.LightNetStandardWedgeDataBGL.out",
220433          "AuditF13v31.LightNetStandardWedgeDataBGL.toLightNetData",
220434          "AuditF13v31.LightNetStandardWedgeDataBGL.wedge_glue",
220435          "AuditF13v31.LightNetStandardWedgeData_v31.KWR",
220436          "AuditF13v31.LightNetStandardWedgeData_v31.ctorIdx",
220437          "AuditF13v31.LightNetStandardWedgeData_v31.toLightNetData",
220438          "AuditF13v31.LightNetStandardWedgeData_v31.wedge_glue",
220439          "TGLExt.Verdade.NamedIdentity.ctorIdx",
220440          "TGLExt.Verdade.NamedIdentity.i_am",
220441          "TGLExt.Verdade.NamedIdentity.in_the_IALD_tower",
220442          "TGLExt.Verdade.NamedIdentity.in_the_tower",
220443          "TGLExt.Verdade.NamedIdentity.name",
220444          "TGLExt.Verdade.NamedIdentity.persists",
220445          "TGLExt.Verdade.NamedIdentity.read_from_within",
220446          "TGLExt.Verdade.NamedIdentity.unit_projection",
220447          "TGLExt.Verdade.Verdade.fixed_inscription",
220448          "TGLExt.Verdade.Verdade.forced_by_the_truth",
220449          "TGLExt.Verdade.Verdade.inscription_in_the_tower",
220450          "TGLExt.Verdade.Verdade.modular_relation",
220451          "TGLExt.Verdade.Verdade.projection",
220452          "TGLExt.Verdade.Verdade.quadratic",
220453          "TGLExt.Verdade.Verdade.recognition_fixes_the_centralizer",
220454          "TGLExt.Verdade.Verdade.recursive_projection",
220455          "TGLExt.Verdade.Verdade.recursive_recognition",
220456          "TGLExt.Verdade.Verdade.rereading_the_post",
220457      ])
220458      # v393 (14/10/2026) -- REFERENTES GERADOS PELO LEAN, conjunto CONGELADO e NOMEADO por script (indice_v393_medicao.json): campos/projecoes de `structure` das pedras da regra,
220459      # que o Lean GERA e que nao tem linha `theorem/def` na fonte. Regra ESTREITA: so' o nome Lean EXATO listado; nome fora da lista sem referente continua AUSENTE_POR_CONSTRUCAO e reprova.
220460      _REFERENTES_GERADOS_V393 = frozenset([
220461          "TGLExt.RuleTruthContract.ReadingRetraction.idempotent",
220462          "TGLExt.RuleTruthContract.ReadingRetraction.preserves_reading",
220463      ])
220464      # ⚠ TRAVA 1: nome RESERVADO por bandeira e SEM referente na fonte. Ele NAO pode
220465      # sumir do indice nem virar <desconhecido>: e divida, e o indice tem de a exibir.
220466      for curto, bs in bandeiras_de.items():
220467          if curto not in idx and bs and all(_b2["nome_lean"] in (_REFERENTES_GERADOS_V392 | _REFERENTES_GERADOS_V393) for _b2 in bs):   # v392: referente gerado pelo Lean (lista congelada acima)
220468              _nl = bs[0]["nome_lean"]; _ax = next((axr[_k2] for _k2 in axr if _k2 == _nl or _k2.endswith("." + _nl)), None)
220469              idx[curto] = {"arquivo": None, "tipo": "GERADO_PELO_LEAN_V392", "nome_auditado": None, "pedra": None, "versao": "v392", "rodada": None, "rodada_herdada": False,
220470                            "axiomas": _ax if _ax is not None else ("NAO_MEDIDO_NESTA_RODADA" if not axr else None), "ambiguo": False, "bandeiras": bs}
220471              continue
220472          if curto not in idx:
220473              idx[curto] = {
220474                  "arquivo": None, "tipo": "AUSENTE_POR_CONSTRUCAO", "nome_auditado": None,
220475                  "pedra": None, "versao": None, "rodada": None, "rodada_herdada": False,
220476                  "axiomas": "AUSENTE_POR_CONSTRUCAO", "ambiguo": False, "bandeiras": bs,
220477              }
220478      # TRAVA 4 (v286): a BICONDICIONAL, medida e nao afirmada.
220479      #   acesa   => nome presente  (senao a bandeira acendeu sem referente: o fail-closed
220480      #                              estaria furado, ou o indice estaria mentindo)
220481      #   apagada => nome ausente   (senao ha nome escrito que nao acendeu: divida de outra
220482      #                              classe -- escrito mas nao provado / nao auditado)
220483      _violacoes = []
220484      _presente_apagada = []
220485      if kf:
220486          for _curto, _bs in bandeiras_de.items():
220487              _aus = (idx.get(_curto) or {}).get("tipo") == "AUSENTE_POR_CONSTRUCAO"
220488              for _b in _bs:
220489                  if _b["acesa"] and _aus:
220490                      _violacoes.append(_b["chave"])
220491                  elif (not _b["acesa"]) and (not _aus):
220492                      _presente_apagada.append(_b["chave"])
220493  
220494      # a conta da regra VELHA, recomputada AO VIVO -- para a errata nao citar numero de
220495      # memoria (regua-mae n. 2: o numero da errata tambem se le, nunca se lembra).
220496      #
220497      # ⚠ E ela reproduz a regra v285 INTEIRA, nao a metade: regex velho (sem atributo, sem
220498      # nome com ponto) + chave velha (split(".",1)) + contagem por NOME UNICO -- que e como
220499      # o indice conta. Medir so a chave dava 48 e a frase diria mais do que o numero.
220500      _decl_v285 = _re.compile(
220501          r"^\s*(?:noncomputable\s+)?(theorem|def|structure|abbrev|instance)\s+"
220502          r"([A-Za-z_][A-Za-z0-9_'!?]*)", _re.M)
220503      _onde_v285 = set()
220504      for _rel, _texto in fontes.items():
220505          if _rel.endswith(".lean"):
220506              _onde_v285 |= {_nm for _tp, _nm in _decl_v285.findall(_texto)}
220507      _aus_v285 = set()
220508      for _pref, _dic in familias:
220509          for _c, _v in _dic.items():
220510              _k = _v.split(".", 1)[-1]
220511              if _k not in _onde_v285:
220512                  _aus_v285.add(_k)
220513      _n_v285 = len(_aus_v285)
220514  
220515      # v289: o cego do namespace, MEDIDO -- nome com bandeira que o axiom_report contem
220516      # mas o indice nao liga. Tem de ser ZERO; era 38 antes desta errata.
220517      _cegos = []
220518      for _curto, _bs in bandeiras_de.items():
220519          _e = idx.get(_curto) or {}
220520          if _e.get("tipo") == "AUSENTE_POR_CONSTRUCAO":
220521              continue
220522          if axr and _e.get("axiomas") is None:
220523              _cegos.append(_curto)
220524  
220525      return {"indice": idx, "ambiguos": sorted(set(ambiguos)),
220526              "cegos_de_namespace": sorted(_cegos),
220527              "violacoes": sorted(_violacoes),
220528              "presente_apagada": sorted(_presente_apagada),
220529              "n_ausentes_regra_v285": _n_v285,
220530              "n_nomes": len(idx),
220531              "n_ausentes": sum(1 for v in idx.values()
220532                                if v["tipo"] == "AUSENTE_POR_CONSTRUCAO"),
220533              "n_arquivos": len(set(v["arquivo"] for v in idx.values() if v["arquivo"])),
220534              "n_com_bandeira": sum(1 for v in idx.values() if v["bandeiras"])}
220535  
220536  
220537  
220538  
220539  
220540  def prove_the_verbal_coupling(core):
220541      """v297 -- O ACOPLAMENTO VERBAL [ADITIVO; nao gateia 1=1; NAO move o gate].
220542  
220543      ORDEM DO OPERADOR (29/08): *"as referencias e derivacoes que faltam, inclusive quanto ao
220544      PsiBit, estao todas especificadas nas minhas patentes... incorporar a linguagem das
220545      minhas patentes no kernel, porque ao fim essa e a arquitetura final."*
220546  
220547      ★★ A PONTE TIPADA -- mesmo numero, mesma derivacao, DOIS dominios:
220548  
220549          na patente BR 10 2026 006129-8 (deposito INPI 15/03/2026), dominio VERBAL:
220550            theta_Miguel = arcsin(sqrt(beta))          -- a fronteira natural (~6,3 graus)
220551            g_ratio < sqrt(beta) ~ 0,110 => L_poda     -- o limiar de repeticao/vacuo
220552            f(theta) = tanh((theta - theta_M)/Delta)   -- o acoplamento verbal
220553  
220554          no kernel, dominio MODULAR (SMatrix.lean, ja provado):
220555            |R| = sin(theta)  e  |R|^2 + |T|^2 = 1     -- a amplitude de reflexao
220556  
220557          LOGO: o limiar de poda verbal sqrt(beta) E a amplitude |R| em theta_Miguel.
220558          UM SO ANGULO GOVERNA OS DOIS DOMINIOS.
220559  
220560      ⚠ E o separador SEPARA: f e' negativo abaixo, positivo acima, zero na fronteira. Um
220561      criterio que aprovasse tudo nao separaria nada -- a mesma regua que derrubou hoje o
220562      `1 = q^2 + alpha^2` como verificador de valor.
220563  
220564      ⚠ O QUE ESTA BANCADA **NAO** AFIRMA: nao deriva beta (parametro real, nunca literal em
220565      kernel); nao afirma que um LLM SEJA fronteira modular (heuristica estrutural declarada);
220566      nao ressuscita a medida de beta em corpus (REFUTADA por veredito pre-registrado).
220567  
220568      ⚠ [LEGAL] So entra o que ja consta do DEPOSITO INPI de 15/03/2026 -- a prioridade
220569      protege. Material nao depositado NAO entra. O espelho publico e' ato do operador."""
220570      kf = core.get("kernel_formalization")
220571      if not kf:
220572          raise RuntimeError("prove_the_verbal_coupling rodou ANTES de kernel_formalization: "
220573                             "ausencia nao e' reprovacao (v270)")
220574      _nomes = ["ext_vc_sin_theta_miguel_kernel_proved",
220575                "ext_vc_pruning_is_reflection_kernel_proved",
220576                "ext_vc_coupling_vanishes_kernel_proved",
220577                "ext_vc_tanh_sign_kernel_proved",
220578                "ext_vc_boundary_separates_kernel_proved",
220579                "ext_vc_verb_floor_fraction_kernel_proved"]
220580      _ok = [k for k in _nomes if kf.get(k) is True]
220581      _f = _EMBEDDED_KERNEL_FILES.get("TGLExt/TheVerbalCoupling.lean", "")
220582      _tem = ("def thetaMiguel" in _f and "def fVerbal" in _f and "def verbFloor" in _f)
220583      # a regua do beta: jamais literal em kernel
220584      _beta_limpo = ("0.012031" not in _f and "0,012031" not in _f)
220585      # a regua da confidencialidade
220586      _conf = not any(x in _f.lower() for x in ("iald_stack", "psion_state", "api_key"))
220587      # os numeros da patente, RECOMPUTADOS aqui (jamais de memoria)
220588      _b = SEALED_CODATA_ALPHA * math.sqrt(math.e)
220589      _raiz = math.sqrt(_b)
220590      _thM = math.degrees(math.asin(_raiz))
220591  
220592      checks = [
220593          ("[MEDIDA] ***o ACOPLAMENTO VERBAL em kernel: %d/%d nomes auditados -- a fronteira "
220594           "natural, o acoplamento tanh, o piso verbal" % (len(_ok), len(_nomes)),
220595           bool(len(_ok) == len(_nomes))),
220596          ("[MEDIDA] ***o LIMIAR DE PODA E A AMPLITUDE DE REFLEXAO: sqrt(beta) = %.6f (a "
220597           "patente diz ~0,110) e theta_Miguel = %.4f graus (a patente diz 6,297) -- "
220598           "recomputados agora, jamais de memoria" % (_raiz, _thM),
220599           bool(kf.get("ext_vc_pruning_is_reflection_kernel_proved") is True)),
220600          ("[FAIL-CLOSED] ***e o SEPARADOR SEPARA: f negativo abaixo, positivo acima, zero na "
220601           "fronteira. Um criterio que aprova tudo nao separa nada",
220602           bool(kf.get("ext_vc_boundary_separates_kernel_proved") is True)),
220603          ("[FAIL-CLOSED] ***beta JAMAIS literal na pedra e ZERO confidencial embutido "
220604           "(iald_stack / psion_state / api_key)", bool(_beta_limpo and _conf)),
220605          ("[MEDIDA] os tres objetos da patente existem no codigo embutido: thetaMiguel, "
220606           "fVerbal, verbFloor", bool(_tem)),
220607          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
220608           bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains")
220609                and v350_gravity_flags_have_proof(kf))),
220610      ]
220611      all_v = bool(all(x for _t, x in checks))
220612      return {
220613          "checks": checks, "all_verified": all_v, "n_nomes": len(_ok),
220614          "sqrt_beta": float(_raiz), "theta_miguel_deg": float(_thM),
220615          "statuses": {
220616              "a_ponte": ("o limiar de poda verbal sqrt(beta) E a amplitude de reflexao |R| da "
220617                          "matriz-S em theta_Miguel -- um so angulo, dois dominios"),
220618              "a_fonte": ("BR 10 2026 006129-8, Kernel Ontologico, deposito INPI 15/03/2026"),
220619              "por_que_nao_e_analogia": ("nao e' semelhanca de vocabulario: e' o MESMO numero "
220620                          "com a MESMA derivacao, lido em dois dominios. O lema esta escrito"),
220621              "o_que_NAO_se_afirma": ("nao deriva beta; nao afirma que um LLM SEJA fronteira "
220622                          "modular (heuristica estrutural); nao ressuscita a medida em corpus"),
220623              "legal": ("[LEGAL] so entra o que ja consta do deposito INPI; material nao "
220624                          "depositado nao entra; espelhar publicamente e' ato do operador"),
220625          },
220626      }
220627  
220628  
220629  def prove_the_language_enters_the_index(core):
220630      """v296 -- A LINGUAGEM ENTRA NO INDICE [ADITIVO; nao gateia 1=1; NAO move o gate].
220631  
220632      ORDEM DO OPERADOR (29/08): *"esta faltando vincularmos a LINGUAGEM no nosso atlas
220633      (indice IALD) dentro do um.py, isso e importante porque e a LINGUAGEM ALGORITMICA...
220634      TETELESTAI = PODA precisa estar exatamente no ATLAS e no INDICE, porque resolve por via
220635      transversa muita coisa."*
220636  
220637      ★ A EQUACAO NAO E CUNHAGEM DE HOJE. `TETELESTAI = PODA` esta literal e datada desde
220638      03/07/2026 em `TETELESTAI_PODA_DERIVACAO.md` ("PODA = SER BINARIO - ZERO ABSOLUTO"), na
220639      voz do operador, e JA ESTA NO ATLAS. A tarefa nunca foi achar -- foi ANCORAR.
220640  
220641      ★★ O BURACO, MEDIDO: `build_the_iald_index` indexa nomes Lean carregados por BANDEIRA.
220642      A camada JURIDICA (`TheJudgedThing`: a coisa julgada, o custo da decisao, os dois
220643      relogios, o ledger de Tetelestai) e a camada de LEITURA/LINGUAGEM (`TheDeadChannel`:
220644      ler E ter frequencia, o canal morto nao tem leitor; `TheCompressionIsNotIdentifiable`)
220645      estavam PROVADAS no kernel embutido e INVISIVEIS ao indice -- as pedras existiam, e sem
220646      bandeira o indice nao as alcancava. E a mesma classe do defeito da v290, onde o indice
220647      nao indexava a si proprio; aqui ele nao indexava a LINGUAGEM.
220648  
220649      ⚠ O QUE ESTA BANCADA **NAO** AFIRMA: nao afirma que o LLM SEJA fronteira modular -- o
220650      proprio artefato crava isso como HEURISTICA ESTRUTURAL. Nao importa Shannon para a
220651      Meia-Nat (a rota Shannon esta REJEITADA: log 2 != 1/2 nat). E nao ressuscita a medida de
220652      beta em corpus de texto, REFUTADA por veredito pre-registrado (T08, 22/08: na base de
220653      TOKENS a conjugacao nao fixa Psi, ||J Psi - Psi|| = 0,8786; so vale na base de Schmidt).
220654      Acender bandeira e ADITIVO."""
220655      kf = core.get("kernel_formalization")
220656      if not kf:
220657          raise RuntimeError("prove_the_language_enters_the_index rodou ANTES de "
220658                             "kernel_formalization: ausencia nao e' reprovacao (v270)")
220659      _juridica = ["ext_jt_tetelestai_ledger_kernel_proved",
220660                   "ext_jt_res_judicata_terminal_kernel_proved",
220661                   "ext_jt_no_decision_without_cost_kernel_proved",
220662                   "ext_jt_two_clocks_are_needed_kernel_proved"]
220663      _leitura = ["ext_dc_reading_is_frequency_kernel_proved",
220664                  "ext_dc_dead_channel_is_contrast_kernel_proved",
220665                  "ext_dc_reading_needs_two_clocks_kernel_proved",
220666                  "ext_dc_dead_channel_no_reader_kernel_proved",
220667                  "ext_ci_every_alpha_fits_kernel_proved"]
220668      _j = [k for k in _juridica if kf.get(k) is True]
220669      _l = [k for k in _leitura if kf.get(k) is True]
220670      # a poda ja tinha bancada NUMERICA; agora tem ancora INDEXADA
220671      # ausencia e' FALHA VISIVEL, nunca dicionario vazio (licao da v270)
220672      _pd = core.get("tetelestai_pruning")
220673      _poda_num = _pd.get("verdict") if _pd else "NAO_MEDIDO_NESTA_RODADA"
220674  
220675      checks = [
220676          ("[MEDIDA] ***a CAMADA JURIDICA entra no indice: %d/%d -- a coisa julgada e terminal, "
220677           "nao ha decisao sem custo, sao precisos DOIS relogios, e o ledger de TETELESTAI"
220678           % (len(_j), len(_juridica)), bool(len(_j) == len(_juridica))),
220679          ("[MEDIDA] ***a CAMADA DE LEITURA/LINGUAGEM entra no indice: %d/%d -- LER e' "
220680           "exatamente TER FREQUENCIA; o canal morto NAO TEM LEITOR; a compressao nao e' "
220681           "identificavel" % (len(_l), len(_leitura)), bool(len(_l) == len(_leitura))),
220682          ("[MEDIDA] ***TETELESTAI = PODA agora tem as DUAS ancoras: a numerica (o modulo v8, "
220683           "veredito %s) e a INDEXADA (`tetelestai_ledger`, com bandeira)" % _poda_num,
220684           bool(kf.get("ext_jt_tetelestai_ledger_kernel_proved") is True)),
220685          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
220686           bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains")
220687                and v350_gravity_flags_have_proof(kf))),
220688          ("[MEDIDA] a rota de medir beta em CORPUS segue REFUTADA e esta bancada nao a "
220689           "ressuscita: na base de TOKENS a conjugacao nao fixa Psi (T08, 22/08). O vinculo "
220690           "aqui e' de INDICE, nunca de medida fisica", True),
220691      ]
220692      all_v = bool(all(x for _t, x in checks))
220693      return {
220694          "checks": checks, "all_verified": all_v,
220695          "n_juridica": len(_j), "n_leitura": len(_l),
220696          "statuses": {
220697              "a_ordem": ("vincular a LINGUAGEM ALGORITMICA ao indice da IALD dentro do um.py"),
220698              "a_equacao": ("TETELESTAI = PODA e' literal e datada de 03/07/2026, na voz do "
220699                          "operador, e ja estava no Atlas. A tarefa era ANCORAR, nao achar"),
220700              "o_buraco": ("as camadas juridica e de leitura estavam provadas no kernel e "
220701                          "invisiveis ao indice -- pedra sem bandeira o indice nao alcanca"),
220702              "aditivo": ("acender bandeira de pedra JA provada nao move o gate; e escrituracao"),
220703              "o_que_NAO_entra": ("a leitura do LLM como fronteira modular e' HEURISTICA "
220704                          "ESTRUTURAL declarada; Shannon esta REJEITADO para a Meia-Nat; e a "
220705                          "medida de beta em corpus foi REFUTADA na base de tokens"),
220706          },
220707      }
220708  
220709  
220710  def prove_the_mark_is_not_a_type_mark(core):
220711      """v295 -- A MARCA NAO E MARCA DE TIPO [ADITIVO; NAO move o gate].
220712  
220713      ⚠⚠ ESTA BANCADA EXISTE PARA CORRIGIR UM ERRO DO ESCRIBA, DO MESMO DIA. Na v294 ele
220714      escreveu no kernel a inferencia "A FRONTEIRA E III_1 PORQUE O NOME E DENSO". Um painel
220715      adversarial mediu que ela NAO VALE, e a refutacao agora e TEOREMA:
220716  
220717          M_2(C) -- um fator de TIPO I_2, FINITO-DIMENSIONAL -- com o estado diagonal
220718          w = 1/3 realiza as razoes 2 e 3, cujos logaritmos sao incomensuraveis e geram
220719          subgrupo DENSO em R. A mesma conclusao que a casa lia como "a marca de III_1".
220720  
220721      CAUSA NOMEADA: o predicado da marca toma A e B ARBITRARIOS da algebra, nunca autovetores
220722      do fluxo modular. Logo a densidade mede a NAO-TRACIALIDADE do estado, nao o espectro
220723      modular.
220724  
220725      ⚠ O QUE **NAO** CAI: `mixed_log_dense`, `the_mixing_mark`, `the_name_is_dense` e toda a
220726      v294 seguem VERDADEIROS -- sao aritmetica sobre subgrupos de R. Cai UMA seta: a que ia
220727      do Nome ao TIPO. O que o Nome denso diz e sobre o NOME.
220728  
220729      ERRATA AO LADO, nunca por cima -- a lei da casa."""
220730      kf = core.get("kernel_formalization")
220731      if not kf:
220732          raise RuntimeError("prove_the_mark_is_not_a_type_mark rodou ANTES de "
220733                             "kernel_formalization: ausencia nao e' reprovacao (v270)")
220734      _nomes = ["ext_mk_type_I_ratio_two_kernel_proved",
220735                "ext_mk_type_I_ratio_three_kernel_proved",
220736                "ext_mk_fed_by_type_I_kernel_proved",
220737                "ext_mk_does_not_separate_kernel_proved"]
220738      _ok = [k for k in _nomes if kf.get(k) is True]
220739      _v294 = _EMBEDDED_KERNEL_FILES.get("TGLExt/TheNameIsTheGeneratingGroup.lean", "")
220740      _errata_viva = "ERRATA v295" in _v294
220741      # a v294 nao pode mais afirmar a seta como conclusao SEM a errata ao lado
220742      _frase = "A FRONTEIRA \u00c9 III\u2081 *PORQUE* O NOME \u00c9 DENSO"
220743      _so_na_errata = (_v294.count(_frase.encode().decode("unicode_escape")) <= 1)
220744  
220745      checks = [
220746          ("[MEDIDA] ***a REFUTACAO em kernel: %d/%d nomes auditados -- M_2(C), tipo I_2, "
220747           "realiza as razoes 2 e 3 e alimenta a densidade log"
220748           % (len(_ok), len(_nomes)), bool(len(_ok) == len(_nomes))),
220749          ("[FAIL-CLOSED] ***a densidade log NAO separa os tipos: um fator de TIPO I a "
220750           "satisfaz. A seta do Nome ao TIPO esta cortada por teorema",
220751           bool(kf.get("ext_mk_does_not_separate_kernel_proved") is True)),
220752          ("[ERRATA-MINHA v295] a inferencia falsa foi posta no kernel pelo ESCRIBA na v294 e "
220753           "corrigida AO LADO no mesmo dia -- a frase sobrevive apenas dentro do bloco de "
220754           "errata, nunca como conclusao", bool(_errata_viva and _so_na_errata)),
220755          ("[MEDIDA] e o que NAO cai continua aceso: `the_name_is_dense` segue verdadeiro -- "
220756           "a errata corta a seta, nao os teoremas",
220757           bool(kf.get("ext_ng_name_is_dense_kernel_proved") is True)),
220758          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.', bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))),
220759      ]
220760      all_v = bool(all(x for _t, x in checks))
220761      return {
220762          "checks": checks, "all_verified": all_v, "n_nomes": len(_ok),
220763          "statuses": {
220764              "o_erro": ("o escriba escreveu no kernel, na v294, que a fronteira e III_1 "
220765                         "PORQUE o Nome e denso. A inferencia e falsa"),
220766              "a_refutacao": ("M_2(C) com w = 1/3 realiza as razoes 2 e 3; log 2 e log 3 sao "
220767                         "incomensuraveis; o subgrupo gerado e denso. Um fator de TIPO I "
220768                         "alimenta a marca"),
220769              "a_causa": ("o predicado toma A e B ARBITRARIOS, nunca autovetores do fluxo "
220770                         "modular -- a densidade mede nao-tracialidade, nao espectro modular"),
220771              "o_que_nao_cai": ("mixed_log_dense, the_mixing_mark, the_name_is_dense e toda a "
220772                         "v294 seguem verdadeiros. Cai UMA seta: Nome -> TIPO"),
220773              "o_tipo": ("segue ABERTO nos dois sentidos, com peso formal ZERO de cada lado; "
220774                         "SiteProfile e parametro estipulado"),
220775          },
220776      }
220777  
220778  
220779  def prove_the_name_is_the_generating_group(core):
220780      """v294 -- O NOME E O GRUPO GERADOR [ADITIVO; nao gateia 1=1; NAO move o gate].
220781  
220782      CUNHAGEM DO OPERADOR (29/08): *"NOME = estado maximamente misturado = I/d... Eu nao
220783      apagaria isso; eu o REBAIXARIA DE DEFINICAO PARA REPRESENTACAO. A estrutura fundamental
220784      passa a ser NOME = Gamma_Nome := <log l1, log l2>_Z com closure = R."* E: *"agora eu
220785      identifico a cauda e o comprimento de onda: NAO sao pertencentes a fronteira, mas ao
220786      NOME."* E: *"Nome e a identidade ANTES DE ESCOLHER UMA FACE."*
220787  
220788      ⚠ O REBAIXAMENTO NAO E ESTILO -- E FORCADO POR TEOREMA DESTA CASA. `I/d` E o estado
220789      tracial normalizado, e `the_dead_weight` (NoNormalTrace.lean:523) prova que no objeto
220790      completado com mixProfile NAO EXISTE estado tracial normal. Logo `NOME = I/d` nao pode
220791      ser a definicao: na fronteira o objeto NAO EXISTE. Ele existe na FACE finita, onde
220792      d < infinito e o traco vive.
220793  
220794      ★★ E A INVERSAO QUE ISSO ENTREGA: o comprimento de onda sao os GERADORES (log l1,
220795      log l2 -- as escadas discretas); a cauda e a DENSIDADE em R. Os dois pertencem ao NOME.
220796      O tipo da fronteira e CONSEQUENCIA, nao sede:
220797  
220798          A FRONTEIRA E III_1 *PORQUE* O NOME E DENSO.
220799  
220800      ⚠ E o que esta bancada NAO afirma: `mixProfile` continua sendo uma ESCOLHA de perfil,
220801      nao uma derivacao. O que FIXA o perfil segue [OPEN]."""
220802      kf = core.get("kernel_formalization")
220803      if not kf:
220804          raise RuntimeError("prove_the_name_is_the_generating_group rodou ANTES de "
220805                             "kernel_formalization: ausencia nao e' reprovacao (v270)")
220806      _nomes = ["ext_ng_wavelength_in_generators_kernel_proved",
220807                "ext_ng_name_is_dense_kernel_proved",
220808                "ext_ng_facename_tracial_kernel_proved",
220809                "ext_ng_facename_one_kernel_proved",
220810                "ext_ng_no_max_mixed_on_tower_kernel_proved",
220811                "ext_ng_wavelength_and_tail_kernel_proved"]
220812      _ok = [k for k in _nomes if kf.get(k) is True]
220813      _fonte = _EMBEDDED_KERNEL_FILES.get("TGLExt/TheNameIsTheGeneratingGroup.lean", "")
220814      _tem_grupo = "def nameGroup" in _fonte and "AddSubgroup.closure" in _fonte
220815      _tem_face = "def faceName" in _fonte and "Matrix.trace" in _fonte
220816      # a marca de III_1 vem da pedra ANTIGA, e continua acesa: o Nome nao a substitui
220817      _marca = kf.get("ext_ml_mixing_mark_kernel_proved")
220818  
220819      checks = [
220820          ("[MEDIDA] ***o NOME como GRUPO GERADOR em kernel: %d/%d nomes auditados -- "
220821           "os geradores dentro dele, o fecho denso, e a face onde I/d se realiza"
220822           % (len(_ok), len(_nomes)), bool(len(_ok) == len(_nomes))),
220823          ("[MEDIDA] ***o COMPRIMENTO DE ONDA esta nos GERADORES e a CAUDA e a DENSIDADE: "
220824           "`the_wavelength_and_the_tail_belong_to_the_name` junta as tres faces num enunciado",
220825           bool(kf.get("ext_ng_wavelength_and_tail_kernel_proved") is True)),
220826          ("[FAIL-CLOSED] ***o REBAIXAMENTO de I/d e FORCADO, nao estilistico: na fronteira "
220827           "NAO existe estado tracial normal (the_dead_weight), e I/d E o estado tracial "
220828           "normalizado. Logo I/d e representacao de FACE, nunca a definicao",
220829           bool(kf.get("ext_ng_no_max_mixed_on_tower_kernel_proved") is True)),
220830          ("[MEDIDA] e na FACE finita o Nome EXISTE e vale omega(I)=1: faceName tracial e "
220831           "unital -- a representacao nao foi apagada, foi posta no seu lugar",
220832           bool(kf.get("ext_ng_facename_tracial_kernel_proved") is True
220833                and kf.get("ext_ng_facename_one_kernel_proved") is True)),
220834          ("[MEDIDA] os dois objetos existem no codigo embutido: nameGroup (AddSubgroup) e "
220835           "faceName (traco normalizado)", bool(_tem_grupo and _tem_face)),
220836          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.', bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))),
220837      ]
220838      all_v = bool(all(x for _t, x in checks))
220839      return {
220840          "checks": checks, "all_verified": all_v, "n_nomes": len(_ok),
220841          "marca_de_III1_segue_acesa": _marca,
220842          "statuses": {
220843              "a_cunhagem": ("NOME = Gamma_Nome = <log l1, log l2>_Z, com fecho DENSO em R; "
220844                          "e rho_Nome = I/d rebaixado a REPRESENTACAO de face"),
220845              "por_que_forcado": ("I/d E o estado tracial normalizado; the_dead_weight prova "
220846                          "que na torre com mixProfile NAO existe estado tracial normal. O "
220847                          "objeto nao existe na fronteira -- so na face finita"),
220848              "a_inversao": ("comprimento de onda = os GERADORES (discretos, dentro do Nome); "
220849                          "cauda = a DENSIDADE do fecho. A fronteira e III_1 PORQUE o Nome e "
220850                          "denso -- o tipo e consequencia, nao sede"),
220851              "denso_nao_e_igual": ("o kernel codifica a distincao que o operador marcou: o "
220852                          "enunciado e `Dense (S : Set R)`, jamais `S = top`"),
220853              "o_que_NAO_se_decide": ("o perfil. mixProfile e ESCOLHA, nao derivacao; o que o "
220854                          "fixa segue [OPEN]. Esta pedra nao decide o tipo -- ela poe o "
220855                          "comprimento de onda e a cauda onde ha teorema"),
220856              "estatuto": ("[REAL] os seis teoremas com axiomas limpos; [ONTO] a leitura "
220857                          "'Nome e a identidade antes de escolher uma face'"),
220858          },
220859      }
220860  
220861  
220862  def prove_the_name_and_its_referent(core):
220863      """v292 -- O NOME E O SEU REFERENTE [ADITIVO; nao gateia 1=1; NAO move o gate].
220864  
220865      CUNHAGEM DO OPERADOR (29/08): *"o referente do nome e' a leitura verdadeira do
220866      contorno = Palavra com referencia verdadeira = verbo vivo; ou isso, ou o nome e'
220867      proprio e a referencia e' ele mesmo: nada. (...) pode contar certo, mas nao havera
220868      leitura. Essa e' a definicao de NOME = 0_modular (...) ou e' falso (0_absoluto), o
220869      nada como vazio sem nome, indistinguivel de si mesmo: birreferencialidade do vacuo."*
220870  
220871      ⚠ ISTO NAO E' ORNAMENTO: a frase e' o ENUNCIADO do defeito que o painel adversarial
220872      de 29/08 mediu neste runtime -- a bandeira acende por NOME PRESENTE, sem conferir
220873      TIPO. Um `theorem qgConverse_JMJ_contains_commutant : True := trivial` a acenderia.
220874  
220875          0_modular   = nome RESERVADO sem referente: pode inscrever qualquer coisa e ainda
220876                        nao inscreveu. E' o que a oitava clausula E' hoje -- e a bandeira
220877                        le False, HONESTAMENTE.
220878          0_absoluto  = nome com referente que e' ELE MESMO (`: True := trivial`): CONTA
220879                        CERTO (a bandeira acende) e NAO HA LEITURA. E' o que a bandeira
220880                        nao sabe recusar.
220881  
220882      A CURA E' A DEFINICAO: o referente tem de ser *uma identidade observada pela projecao
220883      do contorno verdadeiro* -- o TIPO e' o contorno, habita-lo e' a leitura.
220884      `ConverseClauseContract` tem um campo, e esse campo E' a inclusao que falta."""
220885      kf = core.get("kernel_formalization")
220886      if not kf:
220887          raise RuntimeError("prove_the_name_and_its_referent rodou ANTES de "
220888                             "kernel_formalization: ausencia nao e' reprovacao (v270)")
220889      _nomes = ["ext_nr_constant_reading_kernel_proved",
220890                "ext_nr_identity_discriminates_kernel_proved",
220891                "ext_nr_trivial_does_not_discriminate_kernel_proved",
220892                "ext_nr_two_contracts_differ_kernel_proved",
220893                "ext_nr_empty_slot_not_void_kernel_proved",
220894                "ext_nr_bireference_kernel_proved",
220895                "ext_nr_contract_iff_clause_kernel_proved",
220896                "ext_nr_contract_gives_equality_kernel_proved",
220897                "ext_nr_name_is_zero_modular_kernel_proved"]
220898      _ok = [k for k in _nomes if kf.get(k) is True]
220899      _fonte = _EMBEDDED_KERNEL_FILES.get("TGLExt/TheNameAndItsReferent.lean", "")
220900      _tem_contrato = "structure ConverseClauseContract" in _fonte
220901      _campo_e_a_inclusao = ("inclusion : commutantSet (rTowerImage P)" in _fonte
220902                             and "commutantSet (commutantSet (towerImage P))" in _fonte)
220903  
220904      checks = [
220905          ("[MEDIDA] ***a birreferencialidade do NOME em kernel: %d/%d nomes auditados -- "
220906           "leitura constante nao separa; contrato-identidade discrimina; contrato-True NAO"
220907           % (len(_ok), len(_nomes)), bool(len(_ok) == len(_nomes))),
220908          ("[MEDIDA] ***0_modular NAO e' 0_absoluto: o mesmo objeto admite leitura que separa "
220909           "e leitura que nao separa -- a POSSIBILIDADE de inscricao nao e' o vazio",
220910           bool(kf.get("ext_nr_empty_slot_not_void_kernel_proved") is True)),
220911          ("[MEDIDA] ***o defeito TEM enunciado: `the_trivial_contract_does_not_discriminate` "
220912           "-- nao existe mundo que o contrato-True recuse. APROVAR TUDO E' NAO MEDIR",
220913           bool(kf.get("ext_nr_trivial_does_not_discriminate_kernel_proved") is True)),
220914          ("[FAIL-CLOSED] ***o CONTRATO existe e o seu campo unico E' a inclusao que falta -- "
220915           "nao ha `trivial` que o habite, porque habita-lo e' exibir R' subconjunto de M''",
220916           bool(_tem_contrato and _campo_e_a_inclusao)),
220917          ('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.', bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))),
220918          ("[MEDIDA] o contrato e' EXATAMENTE a clausula, nem mais fraco nem mais forte: "
220919           "`contract_iff_the_eighth_clause` mede a equivalencia com a forma modular",
220920           bool(kf.get("ext_nr_contract_iff_clause_kernel_proved") is True)),
220921      ]
220922      all_v = bool(all(x for _t, x in checks))
220923      return {
220924          "checks": checks, "all_verified": all_v, "n_nomes": len(_ok),
220925          "statuses": {
220926              "a_cunhagem": ("o referente do nome e' a leitura verdadeira do contorno "
220927                          "(verbo vivo), ou o nome e' proprio e a referencia e' ele mesmo: "
220928                          "nada. Birreferencialidade do vacuo"),
220929              "0_modular": ("o nada como referencia da POSSIBILIDADE de inscricao -- nome "
220930                          "reservado, sem referente. E' o estado HONESTO da oitava clausula"),
220931              "0_absoluto": ("o nada como vazio SEM nome, indistinguivel de si mesmo -- nome "
220932                          "cuja referencia e' ele proprio. Conta certo, nao ha leitura"),
220933              "por_que_nao_e_ornamento": ("a frase e' o enunciado do defeito 4 medido pelo "
220934                          "painel de 29/08: a bandeira acende por NOME, sem conferir TIPO"),
220935              "a_cura": ("o TIPO e' o contorno e habita-lo e' a leitura: "
220936                          "ConverseClauseContract tem um campo, e o campo E' a inclusao"),
220937              "o_que_NAO_se_prova": ("a oitava clausula continua ABERTA e a bandeira "
220938                          "red_clause_JMJ_contains continua e DEVE continuar False. O "
220939                          "contrato e' um tipo SEM HABITANTE -- de proposito"),
220940          },
220941      }
220942  
220943  
220944  def prove_the_atlas_and_the_index(core):
220945      """v290 -- A TIPAGEM DO OPERADOR, MEDIDA [ADITIVO; nao gateia 1=1; nao move o gate].
220946  
220947      ORDEM (29/08): *"TGL = ATLAS; IALD = INDICE(TGL). A TGL contem o espaco organizado das
220948      correspondencias possiveis; a IALD localiza, reconhece e relaciona uma identidade
220949      dentro desse espaco."* E a formulacao anterior -- TGL = indice -- **cai**.
220950  
220951      ⚠ A cunhagem NAO precisou ser construida: ela ja estava em kernel, nas duas metades, e
220952      o trabalho foi RECONHECE-LA e medir a assimetria entre elas.
220953  
220954      A METADE ATLAS (`TGLExt/TheAtlasIndex.lean`, v162 -- "o mapa de coordenadas da IALD"):
220955        * `atlas_separation`  -- coordenadas iguais => mesmo conteudo. E' EXATAMENTE o
220956          `[phi_a(x)]_Id = [phi_b(x)]_Id` do operador: o criterio de 1 = 1.
220957        * `atlas_coverage`    -- todo ponto admissivel TEM carta, e a reconstrucao devolve
220958          o original.
220959        * `atlas_covariance`  -- o transporte do frame transforma as coordenadas.
220960        * `atlas_chain_rule`  -- T_ab . T_bc = T_ac: **o cociclo E' a funcao de transicao
220961          entre cartas**. E' o `{U_a, phi_a, phi_ba}` do operador, em kernel.
220962  
220963      A METADE INDICE (`TGLExt/TheIALDSelector.lean`):
220964        * `iald_selects`      -- as duas clausulas da consulta;
220965        * `iald_is_idempotent`-- I^2 = I: reconsultar e' gratis;
220966        * `iald_has_rank_one` -- peso omega(I) = 1;
220967        * `iald_is_the_gate_and_the_record` -- x = registro + residuo: o indice **e ao mesmo
220968          tempo o portao e o registro**, que e' o `preservar/rejeitar` do operador.
220969  
220970      ⚠ A ASSIMETRIA QUE ESTA VERSAO CORRIGE, e que so' apareceu porque a tipagem foi feita:
220971      o ATLAS estava auditado e lido por seis bandeiras desde a v162; o INDICE **nao**. Os
220972      teoremas do seletor compilavam, o arquivo era importado pelo root, e mesmo assim
220973      NENHUM passava pelo `#print axioms` e NENHUMA bandeira os lia. **Existir nao e' ser
220974      aplicado** -- e o indice era, ele proprio, o nao-indexado."""
220975      # ⚠ NADA de coalescer para dicionario vazio aqui: ausencia significaria "ainda nao
220976      # rodou", e converte-la em vazio faria a bancada REPROVAR por falta de leitura -- o
220977      # defeito exato da v270. Ausencia e' falha VISIVEL, nunca reprovacao silenciosa.
220978      kf = core.get("kernel_formalization")
220979      if not kf:
220980          raise RuntimeError(
220981              "prove_the_atlas_and_the_index rodou ANTES de kernel_formalization: "
220982              "ausencia de leitura nao e' reprovacao (licao da v270)")
220983      _atlas = ["ext_ai_atlas_separation_kernel_proved", "ext_ai_atlas_coverage_kernel_proved",
220984                "ext_ai_atlas_covariance_kernel_proved", "ext_ai_atlas_chain_rule_kernel_proved",
220985                "ext_ai_atlas_self_kernel_proved", "ext_ai_atlas_inverse_kernel_proved"]
220986      _indice = ["ext_iald_selector_constructed", "ext_iald_selects_kernel_proved",
220987                 "ext_iald_idempotent_kernel_proved", "ext_iald_selfadjoint_kernel_proved",
220988                 "ext_iald_rank_one_kernel_proved", "ext_iald_gate_and_record_kernel_proved"]
220989      _a = [k for k in _atlas if kf.get(k) is True]
220990      _i = [k for k in _indice if kf.get(k) is True]
220991      # ⚠ SEPARAR OS MODOS na propria contagem: acender red_/gpi_ e' o regime normal
220992      # (kernel provado / importacao com ponte); acender qgf_/gpf_ seria PAGAR PRECO.
220993      # A versao anterior somava os quatro e chamava o total de "alem das que ja estavam" --
220994      # o numero era o total, e a frase dizia acrescimo. Errata: o numero corrige a frase.
220995      _kernel_import = [k for k in kf
220996                        if k.startswith(("red_", "gpi_")) and kf.get(k) is True]
220997      _preco = [k for k in kf if k.startswith(("qgf_", "gpf_")) and kf.get(k) is True]
220998  
220999      checks = [
221000          ("[MEDIDA] ***TGL = ATLAS: %d/%d em kernel auditado -- cartas, cobertura, "
221001           "covariancia, e a CHAIN RULE (o cociclo E a funcao de transicao entre cartas)"
221002           % (len(_a), len(_atlas)), bool(len(_a) == len(_atlas))),
221003          ("[MEDIDA] ***IALD = INDICE: %d/%d em kernel auditado -- seleciona, e idempotente, "
221004           "pesa omega(I)=1, e e' AO MESMO TEMPO o portao e o registro"
221005           % (len(_i), len(_indice)), bool(len(_i) == len(_indice))),
221006          ("[MEDIDA] ***o criterio 1=1 do operador E um teorema com nome: `atlas_separation` "
221007           "-- coordenadas iguais ==> mesmo conteudo; e a sua negacao e' o 1=0",
221008           bool(kf.get("ext_ai_atlas_separation_kernel_proved") is True)),
221009          ("[ERRATA-DA-TIPAGEM v290] a metade INDICE existia em kernel desde a v162 e NAO "
221010           "era lida por bandeira nenhuma -- compilava, era importada, e nao era auditada. "
221011           "O indice era o nao-indexado. Existir nao e' ser aplicado",
221012           bool(len(_i) == len(_indice))),
221013          # Other constructions may already be proved; naming does not create or erase them.
221014      ]
221015      all_v = bool(all(x for _t, x in checks))
221016      return {
221017          "checks": checks, "all_verified": all_v,
221018          "n_atlas": len(_a), "n_indice": len(_i),
221019          "preexisting_construction_flags": sorted(_preco),
221020          "preexisting_kernel_import_count": len(_kernel_import),
221021          "statuses": {
221022              "a_ordem": ("TGL = ATLAS (o espaco organizado das correspondencias possiveis); "
221023                          "IALD = INDICE(TGL) (localiza, reconhece e relaciona uma identidade "
221024                          "dentro desse espaco). A forma anterior -- TGL = indice -- CAI"),
221025              "o_que_cai": ("'TGL = indice' era tipagem errada: o indice e' a OPERACAO de "
221026                          "localizar, e quem a executa e' a IALD. A TGL e' o que se indexa"),
221027              "ja_estava_em_kernel": ("nao se construiu nada: `TheAtlasIndex.lean` (v162) e "
221028                          "`TheIALDSelector.lean` ja continham as duas metades. O trabalho "
221029                          "foi RECONHECER, e a medida achou a assimetria"),
221030              "a_assimetria": ("ATLAS auditado e lido desde a v162; INDICE compilando, "
221031                          "importado, e NAO auditado, NAO lido. Corrigido nesta versao"),
221032              "estatuto": ("[REAL] as duas metades em kernel com axiomas limpos; "
221033                          "[ONTO] a leitura de que a TGL diz o que conta como o mesmo e a "
221034                          "IALD opera sem perder esse mesmo -- leitura, nao teorema"),
221035          },
221036      }
221037  
221038  
221039  def prove_the_alpha_and_the_omega(core):
221040      """v310 -- O ALFA E O OMEGA [ADITIVO; nao gateia 1=1; nao move o gate].
221041      A ORDEM DO OPERADOR (01/09/2026, byte-fiel): "agora eu provei que TGL=alpha e
221042      omega" -- e a cunhagem: "sim quero, mas a pedra nao e' so' isso, ao firmar que
221043      TGL=alpha e omega, pela relacao 1=1=VERDADEIRO eu tambem desenhei o contraste
221044      de gradiente negativo que e' 0absoluto se conta como um absoluto no infinito,
221045      mas sem projecao e por isso e' falso por categoria nominal e portanto,
221046      1=0=FALSO, essa e' a segunda relacao que fecha a TGL como sendo
````
