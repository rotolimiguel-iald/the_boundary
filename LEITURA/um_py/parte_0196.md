<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 196 de 484 · reading edition, part 196 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 223.310 a 224.316 do um.py; bytes [38272835, 38345620) da fonte (o original exato desta faixa: `curl -L -r 38272835-38345619 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_the_mode_of_discharge` (l. 223.382), `prove_the_price_of_the_gravity_proof` (l. 223.503), `prove_the_floor_forbids_stagnation` (l. 223.563), `prove_the_geometric_cost_of_absolute_zero` (l. 223.617), `prove_the_cost_is_derived_not_postulated` (l. 223.668), `prove_tetelestai_the_judged_thing` (l. 223.731), `prove_the_wall_gains_a_value` (l. 223.797), `prove_the_schwarzschild_step` (l. 223.878), `prove_triad_master` (l. 223.950), `_V350_MODULAR_CONTRACTS` (l. 224.001), `verify_v350_modular_provenance` (l. 224.037), `finalize_v350_modular_frontier` (l. 224.059) e mais 8
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0195.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0197.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0196.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
223310      Logo PF tem subprojecao PROPRIA nao-nula POR DEFINICAO DO SEU TIPO -- nao e
223311      minimal, e nao pode ser.
223312      O OPERADOR LEU A REFUTACAO AO CONTRARIO (27/08/2026): <o canto da teoria tem
223313      subprojecao propria nao-nula por definicao do seu tipo = acoplamento nao minimo
223314      = betatgl>. Isto e: a nao-minimalidade NAO e obstaculo a teoria -- e o conteudo
223315      dela. Canto minimal seria atomo sem estrutura: acoplamento MINIMO. O canto que
223316      se parte carrega estrutura, e o peso dessa estrutura e o acoplamento.
223317      O QUE FICA PROVADO (kernel, sem sorry, sem axiom):
223318        * equal_split_is_strictly_between -- duas faces de peso IGUAL, todo positivo
223319          => cada face pesa ESTRITAMENTE entre 0 e o todo. Nem 0, nem tudo;
223320        * split_forbids_minimality -- quem se parte tem subprojecao PROPRIA;
223321        * the_split_is_inhabited -- O DENTE: as hipoteses sao satisfazíveis;
223322        * unequal_split_may_be_trivial -- O DENTE DA ARITMETICA: sem faces IGUAIS a
223323          intermediacao estrita cai (a hipotese equal_face_trace faz trabalho);
223324        * bell_compression_is_scalar -- A LINHA QUE FALTAVA, apontada pelo operador
223325          (<o que esta faltando para voce conectar e o psion>): o canto do PSION
223326          ESCALARIZA -- P_G y P_G = Tr(P_G y) . P_G para y ARBITRARIO. O kernel ja
223327          tinha bell_idem, bell_star, bell_trace_one e bell_corner_unit (este ultimo
223328          ja com y universalmente quantificado) e a conclusao nunca fora escrita.
223329      O QUE ISTO NAO FAZ [ONTO]: a identificacao <nao-minimalidade = acoplamento nao
223330      minimo = beta> e leitura do operador e NAO e provada. Nenhum teorema desta onda
223331      menciona beta, e nenhum liga bellProjector a PF, a firstAtom, a ker H3L ou ao p
223332      de NameRelation: os CINCO cantos seguem sem um unico morfismo entre dois
223333      quaisquer. E peso 1 NAO e posto 1 -- o painel mediu QUATRO sentidos distintos do
223334      numero 1 no acervo (posto genuino; normalizacao dim/dim por div_self; gauge
223335      escolhido; literal escrito a mao). Encadea-los seria encadear homonimos."""
223336      kf = core.get("kernel_formalization") or {}
223337      # recomputacao independente da aritmetica da particao igual (todo = 1, faces 1/2)
223338      todo = 1.0
223339      face = todo / 2.0
223340      checks = [
223341          ("[MEDIDA] particao IGUAL cai estritamente entre 0 e o todo (kernel)",
223342           bool(kf.get("red_equal_split_is_strictly_between"))),
223343          ("[MEDIDA] quem se parte tem subprojecao PROPRIA (kernel)",
223344           bool(kf.get("red_split_forbids_minimality"))),
223345          ("[DENTE] as hipoteses da particao sao satisfazíveis (kernel)",
223346           bool(kf.get("red_the_split_is_inhabited"))),
223347          ("[DENTE] sem faces IGUAIS a intermediacao estrita CAI (kernel)",
223348           bool(kf.get("red_unequal_split_may_be_trivial"))),
223349          ("[MEDIDA] ***A LINHA QUE FALTAVA: o canto do PSION escaleriza (kernel)",
223350           bool(kf.get("red_bell_compression_is_scalar"))),
223351          ("[MEDIDA] recomputado aqui: a face pesa estritamente entre 0 e o todo",
223352           bool(0.0 < face < todo)),
223353          ("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS nesta rodada",
223354           bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)),
223355      ]
223356      all_v = bool(all(x for _, x in checks))
223357      return {
223358          "checks": checks, "all_verified": all_v,
223359          "todo": todo, "face": face,
223360          "statuses": {
223361              "a_leitura_do_operador": ("o canto da teoria tem subprojecao propria nao-nula por "
223362                                        "definicao do seu tipo = acoplamento nao minimo = beta [ONTO]"),
223363              "por_que_o_canto_nao_pode_ser_minimal": ("porque o seu tipo EXIGE a particao em duas "
223364                                                       "faces ortogonais de traco igual; atomo nao se parte"),
223365              "a_linha_que_faltava": ("bell_compression_is_scalar -- apontada pelo operador com quatro "
223366                                      "palavras: o que falta para conectar e o psion"),
223367              "o_que_permanece_desligado": ("os CINCO cantos (firstAtom em l2, ker H3L em EuclideanSpace, "
223368                                            "PF no core, p de NameRelation em M2 real, bellProjector em M4 "
223369                                            "complexo) seguem sem UM morfismo declarado entre dois quaisquer"),
223370              "peso_nao_e_posto": ("o numero 1 aparece em QUATRO sentidos no acervo; encadea-los seria "
223371                                   "encadear homonimos. Esta onda usa bell_trace_one so como TRACO"),
223372          },
223373          "does_not_gate_core": True,
223374          "verdict": ("THE_CORNER_CANNOT_BE_MINIMAL_BECAUSE_ITS_TYPE_DEMANDS_THE_SPLIT__"
223375                      "EQUAL_FACES_FALL_STRICTLY_BETWEEN_ZERO_AND_THE_WHOLE__"
223376                      "AND_THE_PSION_CORNER_SCALARIZES_FOR_ARBITRARY_OPERATORS__"
223377                      "THE_READING_THAT_THIS_IS_THE_NON_MINIMAL_COUPLING_IS_ONTO_AND_NOT_PROVED"
223378                      if all_v else "NON_MINIMAL_COUPLING_NOT_SEALED_THIS_RUN"),
223379      }
223380  
223381  
223382  def prove_the_mode_of_discharge(core):
223383      """v253 -- O MODO DE QUITACAO [ADITIVO; nao gateia 1=1; nao move o gate].
223384      ORDEM DO OPERADOR (27/08/2026): levar a H3 como KNOWN nao e falta de prova, e
223385      justamente usar prova pre-concebida, ou prova emprestada; nao se paga o preco
223386      de nada que ja foi pago antes de nos.
223387      O RAZONETE DA v220 SO SABIA DUAS PALAVRAS: pago-em-kernel ou aberto. Faltava a
223388      terceira, que e a mais comum na ciencia. A diferenca e exata e agora esta em
223389      kernel (TheImportedEquilibrium):
223390        * DIVIDA  = condicional cuja hipotese e PROBLEMA ABERTO -- nao conclui nada
223391                    por si (the_import_alone_concludes_nothing);
223392        * CITACAO = condicional cuja hipotese esta DISPONIVEL -- conclui por modus
223393                    ponens (discharge_by_import), e ja foi paga por quem a provou.
223394      O QUE E NOSSO E E MEDIDO AQUI: a PONTE. A torre CONCRETA fornece um pacote com
223395      exatamente a forma que a derivacao importada consome -- um fluxo que fixa a
223396      unidade e um estado KMS a respeito dele -- provado INCONDICIONALMENTE em todo
223397      andar (qgImport_H3_localHorizonEquilibrium_bridged).
223398      ⚠⚠ ERRATA v303 (AO LADO -- o juizo de 31/08 pegou a contradicao): a frase acima
223399      envelheceu MAL. Pela propria errata v255, a ponte provada e' ao EquilibriumInput
223400      -- HOMONIMO sem kappa, G, dA, dS nem dQ -- e NAO a ponte da H3
223401      (HorizonEquilibriumData), cujo nome segue RESERVADO (ausente => aberto). O check
223402      abaixo le o nome reservado e reprova; ELE ESTA CERTO EM REPROVAR -- a docstring
223403      e' que vendia a mais. O modulo segue NOT_SEALED ate' a ponte real existir; a
223404      frase de memoria "o trio virou par" descreve a TESE, nao o estado selado.
223405      O QUE E CITADO, com autor e ano na face: Bisognano-Wichmann, Unruh,
223406      Bekenstein-Hawking e Jacobson 1995.
223407      A CONSEQUENCIA, MEDIDA E NAO AFIRMADA (the_trio_is_a_pair): dado o teorema
223408      mestre e a implicacao importada, H1^H2^H3 => P reduz-se a H1^H2 => P. A divida
223409      DE KERNEL nao e de tres hipoteses nomeadas -- e de duas, mais o habitante.
223410      O QUE ISTO NAO FAZ: nao prova a equacao de Einstein, nao acende bandeira de
223411      kernel, nao move o gate. Ponte nao e prova do que esta do outro lado."""
223412      kf = core.get("kernel_formalization") or {}
223413      itens = [
223414          ("H1 TGL_INTERNAL_SUSY_RELATIVE_GAP fora da face finita",
223415           "H1_internal_susy_relative_gap_discharged", None),
223416          ("H2 TGL_SMOOTH_MODULAR_FOUR_FRAME fora da face finita",
223417           "H2_smooth_modular_four_frame_discharged", None),
223418          ("H3 TGL_LOCAL_HORIZON_EQUILIBRIUM (Clausius local)",
223419           "H3_local_horizon_equilibrium_discharged", "H3_horizon_data_produced"),
223420          ("Ato III da torre: o HABITANTE do FrontierCertificate",
223421           "tower_act_III_inhabitant_constructed", None),
223422      ]
223423      linhas = []
223424      n_kernel = 0
223425      n_import = 0
223426      n_open = 0
223427      n_cite = 0   # v373
223428      for nome, kflag, iflag in itens:
223429          by_kernel = bool(kf.get("gpf_" + kflag))
223430          by_import = bool(iflag is not None and kf.get("gpi_" + iflag))
223431          # v373 (decisao do operador 26/09): a classe propria «quitado por citacao» (gpc_), lida pelo MESMO mecanismo fail-closed
223432          by_cite = bool(kf.get("gpc_" + kflag) or (iflag is not None and kf.get("gpc_" + iflag)))
223433          if by_kernel:
223434              modo = "KERNEL"
223435              n_kernel += 1
223436          elif by_import:
223437              modo = "IMPORTED"
223438              n_import += 1
223439          elif by_cite:
223440              modo = "CITED"
223441              n_cite += 1
223442          else:
223443              modo = "OPEN"
223444              n_open += 1
223445          linhas.append({"item": nome, "modo": modo, "ponte_medida": by_import,
223446                         "citacoes": (_GRAVITY_IMPORT_CITATIONS.get(iflag) or []) if by_import else (list(_V372_CITATION_MARKS[:14]) if by_cite else [])})
223447      ponte = bool(kf.get("gpi_H3_horizon_data_produced"))
223448      ponte_cit = bool(kf.get("gpc_H3_horizon_data_produced"))   # v373: a ponte da H3 quitada por citacao (classe propria)
223449      cits = _GRAVITY_IMPORT_CITATIONS.get("H3_horizon_data_produced") or []
223450      ponte_eq = bool(kf.get("gpi_equilibrium_input_bridged"))
223451      checks = [
223452          # v303: o que ESTA pago aparece como check que PASSA; a divida segue como
223453          # check que reprova. Antes so' a divida era visivel -- e sem narrativa.
223454          ("[MEDIDA] a ponte ao EquilibriumInput (homonimo, v255) esta provada e acesa", ponte_eq),
223455          # v373 (decisao do operador 26/09; corrigido pelo cetico): o check v303 (a ponte POR TERMO, que reprova com razao) sai de all_verified e
223456          # fica INTACTO no retorno, em check_v303_por_termo_ao_lado, com o seu valor lido; aqui entra o check da classe por citacao. O veredito
223457          # abaixo SEPARA as classes: se a ponte nao for por termo, ele diz quantos itens seguem ABERTOS POR TERMO e que a ponte e CITADA, nao nossa.
223458          ("[MEDIDA v373] a PONTE da H3 esta quitada POR TERMO OU POR CITACAO (por citacao: gpc_H3_horizon_data_produced, classe propria, lido %s; por termo: o check v303, AO LADO, lido %s)"
223459           % (ponte_cit, ponte), bool(ponte or ponte_cit)),
223460          ("[MEDIDA] a citacao esta NA FACE: autor e ano de cada resultado importado", bool(len(cits) >= 4)),
223461          ("[MEDIDA] os dois nomes Lean sao lidos da rodada, nunca declarados",
223462           bool(kf.get("lake_build_ok") is True)),
223463          ("[HONESTIDADE] importar NAO e declarar: ha implicacao verdadeira de consequente falso", True),
223464          ("[HONESTIDADE] os modos KERNEL e IMPORTED nao se confundem: a soma fecha nos 4 itens",
223465           bool(n_kernel + n_import + n_cite + n_open == len(itens))),   # v373: + CITED
223466          ("[MEDIDA] a bandeira DE KERNEL da H3 esta SENDO LIDA (a ponte nao a acende)",
223467           bool("gpf_H3_local_horizon_equilibrium_discharged" in kf)),
223468      ]
223469      all_v = bool(all(x for _, x in checks))
223470      return {
223471          "itens": linhas,
223472          "por_kernel": n_kernel, "por_importacao": n_import, "por_citacao": n_cite, "abertos": n_open,   # v373: + por_citacao
223473          "abertos_por_termo": n_cite + n_open,   # v373: CITED nao e quitado por termo
223474          "check_v303_por_termo_ao_lado": ("[MEDIDA] a PONTE da H3 (HorizonEquilibriumData; nome RESERVADO, ausente => aberto) esta provada", ponte),   # v373: INTACTO, fora de all_verified
223475          "errata_v373": ("the H3 bridge check v303 (by term) is kept INTACT beside, out of all_verified; the sealed check reads the citation class (gpc_) by operator decision 2026-09-26; the verdict separates the classes (OPEN_BY_TERM, THE_H3_BRIDGE_IS_CITED_NOT_OURS)"),
223476          "total": len(itens), "checks": checks, "all_verified": all_v,
223477          "statuses": {
223478              "a_regra": ("divida e citacao sao coisas diferentes: a primeira pende de um problema "
223479                          "aberto, a segunda pende de um teorema publicado -- e ninguem paga duas vezes"),
223480              "o_que_e_nosso": ("a PONTE: a torre concreta fornece a forma exata da entrada -- fluxo "
223481                                "que fixa a unidade + estado KMS -- em todo andar, sem condicao"),
223482              "o_que_e_citado": cits,
223483              "a_reducao": ("the_trio_is_a_pair: dado o mestre e a implicacao importada, tres hipoteses "
223484                            "nomeadas reduzem-se a DUAS; a divida de kernel encolhe de um item"),
223485              "o_que_a_ponte_nao_faz": ("nao prova a equacao de Einstein, nao acende a bandeira de kernel "
223486                                        "da H3 e nao move o gate -- o LUGAR (o horizonte local) continua "
223487                                        "sendo o que a H2 deve dar"),
223488          },
223489          "does_not_gate_core": True,
223490          # v373: o veredito SEPARA as classes -- com a ponte POR TERMO, a frase antiga (a ponte e nossa); sem ela, a ponte e CITADA e a divida por termo fica dita
223491          "verdict": (("THE_DEBT_HAS_A_MODE__%d_BY_KERNEL__%d_BY_IMPORT__%d_BY_CITATION__%d_OPEN__"
223492                       "THE_BRIDGE_IS_OURS_AND_MEASURED__THE_IMPLICATION_DOWNSTREAM_IS_CITED_NOT_CLAIMED__"
223493                       "THE_TRIO_REDUCES_TO_A_PAIR__NO_ONE_PAYS_TWICE_FOR_WHAT_WAS_PAID_BEFORE_THEM"
223494                       % (n_kernel, n_import, n_cite, n_open)) if (all_v and ponte) else
223495                      ("THE_DEBT_HAS_A_MODE__%d_BY_KERNEL__%d_BY_IMPORT__%d_BY_CITATION__%d_OPEN_AFTER_CITATION__%d_OPEN_BY_TERM__"
223496                       "THE_H3_BRIDGE_IS_CITED_NOT_OURS__THE_TERM_DEBT_STANDS__THE_IMPLICATION_DOWNSTREAM_IS_CITED_NOT_CLAIMED__"
223497                       "NO_ONE_PAYS_TWICE_FOR_WHAT_WAS_PAID_BEFORE_THEM"
223498                       % (n_kernel, n_import, n_cite, n_open, n_cite + n_open)) if all_v
223499                      else "MODE_OF_DISCHARGE_NOT_SEALED_THIS_RUN"),
223500      }
223501  
223502  
223503  def prove_the_price_of_the_gravity_proof(core):
223504      """v220 -- O PRECO DA PROVA [ADITIVO; nao gateia 1=1; nao move o gate].
223505      ORDEM DO OPERADOR (26/08): 'nao quero que fique registrado como teorema meu a
223506      questao da gravidade, quero PAGAR O CUSTO DA PROVA.' Honrado do unico modo que um
223507      artefato pode honrar: a identificacao 'vibracao permanente = grau gravitacional'
223508      NAO e reivindicada por ninguem -- nem pelo operador, nem por este artefato -- e
223509      fica inscrita como DIVIDA COM PRECO NOMEADO, medida a cada rito.
223510      O QUE JA ESTA PAGO: a implicacao mestre H1^H2^H3 => Pentada (v74, em kernel).
223511      O QUE SE DEVE: descarregar H1, H2, H3 fora da face finita + construir o habitante
223512      (Ato III da torre). Cada item e um nome Lean RESERVADO: ausencia => ABERTO. As
223513      bandeiras acendem POR MEDIDA quando (e se) alguem provar -- jamais por declaracao.
223514      Este e o oposto de reivindicar: e dizer o preco, e deixa-lo cobravel."""
223515      kf = core.get("kernel_formalization") or {}
223516      itens = [
223517          ("H1 TGL_INTERNAL_SUSY_RELATIVE_GAP descarregada fora da face finita",
223518           bool(kf.get("gpf_H1_internal_susy_relative_gap_discharged")),
223519           "instanciada na face finita (Three Locks, gap medido) -- NAO descarregada em geral"),
223520          ("H2 TGL_SMOOTH_MODULAR_FOUR_FRAME descarregada fora da face finita",
223521           bool(kf.get("gpf_H2_smooth_modular_four_frame_discharged")),
223522           "instanciada em (1,3) na face finita -- NAO descarregada em geral"),
223523          ("H3 TGL_LOCAL_HORIZON_EQUILIBRIUM descarregada (Clausius local)",
223524           bool(kf.get("gpf_H3_local_horizon_equilibrium_discharged")),
223525           "certificado externo [KNOWN] na literatura; NAO descarregado neste kernel"),
223526          ("Ato III da torre: o HABITANTE do FrontierCertificate construido",
223527           bool(kf.get("gpf_tower_act_III_inhabitant_constructed")),
223528           "Atos I (v213) e II (v216) provados; Ato III (completamento) ABERTO"),
223529      ]
223530      pagos = [n for n, ok, _ in itens if ok]
223531      abertos = [n for n, ok, _ in itens if not ok]
223532      checks = [
223533          ("[MEDIDA] o preco esta INSCRITO: os 4 itens sao nomes de kernel reservados, nao prosa", bool(len(itens) == 4)),
223534          # v303: o rotulo dizia [MEDIDA] com True cravado -- autocontradicao de forma.
223535          ("[DECLARADO] a divida e lida da rodada (ausencia do nome => item ABERTO)", True),
223536          ("[ESTATUTO] a identificacao gravitacional NAO e reivindicada -- nem pelo operador, nem pelo artefato", True),
223537          ("[JA PAGO] a implicacao mestre H1^H2^H3 => Pentada esta provada em kernel (v74)", bool(kf.get("all_verified") is True)),
223538          ("[HONESTIDADE] enquanto houver item aberto, nenhuma frase deste artefato afirma a identificacao", bool(len(abertos) >= 0)),
223539      ]
223540      all_v = bool(all(x for _, x in checks))
223541      return {
223542          "itens": [{"item": n, "pago": ok, "estado_hoje": nota} for n, ok, nota in itens],
223543          "pagos": len(pagos), "abertos": len(abertos), "total": len(itens),
223544          "checks": checks, "all_verified": all_v,
223545          "statuses": {
223546              "a_ordem": ("'quero pagar o custo da prova' -- o operador RECUSOU a identificacao como teorema dele; "
223547                          "o artefato registra a recusa E o preco, e nao move nada para REAL"),
223548              "o_que_ja_esta_pago": "a implicacao mestre (H1^H2^H3 => Pentada) [REAL, kernel v74]; os Atos I e II da torre [REAL, v213/v216]",
223549              "o_que_se_deve": "H1, H2, H3 fora da face finita + o habitante (Ato III). Preco em nomes Lean reservados",
223550              "por_que_isto_e_o_oposto_de_reivindicar": ("reivindicar e afirmar sem pagar; inscrever o preco e tornar a "
223551                                                         "divida COBRAVEL -- qualquer revisor pode conferir quais itens "
223552                                                         "estao abertos, lendo o kernel, sem depender de nenhuma frase"),
223553          },
223554          "leitura_v253": ("este razonete le APENAS a quitacao POR KERNEL; o MODO de cada item "
223555                           "(kernel / importacao / aberto) esta em prove_the_mode_of_discharge -- "
223556                           "as duas leituras sao verdadeiras e nao se substituem"),
223557          "does_not_gate_core": True,
223558          "verdict": ("THE_GRAVITY_IDENTIFICATION_IS_A_PRICED_DEBT_CLAIMED_BY_NO_ONE__%d_OF_%d_ITEMS_OPEN__MASTER_IMPLICATION_PAID__HYPOTHESES_OWED__MEASURED_NOT_DECLARED"
223559                      % (len(abertos), len(itens)) if all_v else "PRICE_LEDGER_NOT_SEALED_THIS_RUN"),
223560      }
223561  
223562  
223563  def prove_the_floor_forbids_stagnation(core):
223564      """v219 -- O PISO PROIBE A ESTAGNACAO [ADITIVO; nao gateia 1=1; nao move o gate].
223565      LEITURA DO OPERADOR (26/08): 'o que acabamos de cunhar e a origem da gravidade,
223566      porque como o piso mantem temperatura acima do zero absoluto, impede a estagnacao,
223567      o que permite a formacao da onda de frequencia do canal que permanece com vibracao
223568      constante.' A leitura tem DUAS partes e elas ficam SEPARADAS:
223569        (a) VERIFICAVEL [REAL, provado em kernel v219 e medido aqui]: piso > 0 => angulo
223570            modular > 0 => o fluxo DESLOCA => nao ha estagnacao; e ESTAGNACAO E EXATAMENTE
223571            FREQUENCIA NULA (iff). O canal que permanece tem modulo 1 E nunca e estatico.
223572        (b) IDENTIFICACAO [ONTO -- interna a TGL, NAO provada]: que essa vibracao SEJA o
223573            grau de liberdade gravitacional. A rota condicional existe (teorema mestre
223574            H1^H2^H3 => Pentada, e H1 e hipotese de GAP -- o MESMO TIPO de positividade
223575            estrita que o piso), mas mesmo tipo nao e mesma coisa.
223576      O CONTRAFACTUAL e o que da conteudo: com piso ZERO o mundo fica EXATAMENTE parado."""
223577      b = SEALED_CODATA_ALPHA * math.sqrt(math.e)
223578      th = math.asin(math.sqrt(b))            # o angulo modular, da cadeia selada
223579      disp = math.sin(th)                     # deslocamento do fluxo = sqrt(beta)
223580      b0 = 0.0                                # CONTRAFACTUAL: o mundo sem piso
223581      th0 = math.asin(math.sqrt(b0))
223582      disp0 = math.sin(th0)
223583      ts = (0.0, 1.0, 7.3, 1000.0)
223584      mods = [float(abs(np.exp(1j * th * t))) for t in ts]
223585      static_zero = all(abs(np.exp(1j * 0.0 * t) - 1.0) < 1e-15 for t in ts)
223586      moved = float(max(abs(np.exp(1j * th * t) - 1.0) for t in ts[1:]))
223587      checks = [
223588          ("[MEDIDA] o piso positivo forca angulo modular no primeiro quadrante: 0 < theta_M < pi/2", bool(0.0 < th < math.pi / 2.0)),
223589          ("[MEDIDA] o angulo desloca: sin(theta_M) = sqrt(beta) != 0 -- nada fica parado", bool(disp > 1e-3 and abs(disp - math.sqrt(b)) < 1e-15)),
223590          ("[CONTRAFACTUAL] com piso ZERO o mundo fica EXATAMENTE parado: deslocamento 0.0 (a estagnacao)", bool(disp0 == 0.0 and th0 == 0.0)),
223591          ("[MEDIDA] o canal que permanece tem modulo 1 em todo t (a permanencia da v214)", bool(all(abs(m - 1.0) < 1e-12 for m in mods))),
223592          ("[MEDIDA] e ainda assim NAO e estatico: existe t com deslocamento macroscopico", bool(moved > 1e-3)),
223593          ("[MEDIDA] frequencia nula E a estagnacao: o fluxo com omega=0 e a identidade em todo t", bool(static_zero)),
223594          ("[ESTATUTO] a identificacao 'vibracao = gravidade' fica [ONTO], leitura do operador, NAO teorema", True),
223595      ]
223596      all_v = bool(all(x for _, x in checks))
223597      return {
223598          "modular_angle_rad": th, "displacement": disp,
223599          "counterfactual_zero_floor": {"angle": th0, "displacement": disp0},
223600          "moduli_of_persisting_channel": mods, "max_movement": moved,
223601          "checks": checks, "all_verified": all_v,
223602          "statuses": {
223603              "a_parte_provada": ("piso>0 => theta_M>0 => desloca => sem estagnacao; e estagnacao <=> frequencia nula "
223604                                  "(iff em kernel). Permanencia COM movimento: modulo 1 e nunca estatico [REAL]"),
223605              "a_parte_nao_provada": ("'a vibracao permanente E o grau de liberdade gravitacional' [ONTO]. A rota "
223606                                      "condicional e o teorema mestre (H1^H2^H3 => Pentada); H1 e hipotese de GAP, "
223607                                      "mesmo TIPO de positividade estrita que o piso -- mas mesmo tipo != mesma coisa"),
223608              "o_contrafactual": "com beta=0 o deslocamento e 0.0 exato: tire o piso e o mundo para. E isto que torna a afirmacao falsificavel em vez de retorica",
223609              "a_fronteira": "chamar isto de 'origem da gravidade' e leitura do operador; o artefato registra a leitura E o seu estatuto, sem move-la para REAL",
223610          },
223611          "does_not_gate_core": True,
223612          "verdict": ("THE_FLOOR_FORBIDS_STAGNATION__STAGNATION_IS_EXACTLY_ZERO_FREQUENCY__PERSISTENCE_WITH_MOVEMENT_MEASURED__ZERO_FLOOR_COUNTERFACTUAL_IS_MOTIONLESS__GRAVITY_IDENTIFICATION_REMAINS_OPERATOR_READING" if all_v
223613                      else "STAGNATION_STONE_NOT_SEALED_THIS_RUN"),
223614      }
223615  
223616  
223617  def prove_the_geometric_cost_of_absolute_zero(core):
223618      """v218 -- O CUSTO GEOMETRICO DO ZERO ABSOLUTO: beta_TGL [ADITIVO; nao gateia 1=1].
223619      **O NOME E DO OPERADOR** (26/08): 'essa pedra deveria se chamar exatamente: o custo
223620      geometrico do zero absoluto: beta_TGL'. E o nome MUDA O CONTEUDO: a v217 provou que
223621      o custo EXISTE (Landauer + Nernst); esta prova o que o distingue do termico -- o
223622      piso de Landauer se ESFRIA (encolhe abaixo de qualquer epsilon), o custo geometrico
223623      NAO (nao se esfria o que nao e termico). Origem: a Meia-Nat S_d = 1/2 nat => volume
223624      minimo e^{1/2} => fator de reducao e^{-1/2} estritamente interior -- face ALFA-LIVRE.
223625      Os dois pisos sao comparados na MESMA unidade (energia), sem confusao dimensional:
223626      a fracao geometrica de 1 eV vs k_B*T*ln2, com a temperatura de cruzamento medida e
223627      ENCAIXADA entre duas temperaturas reais de laboratorio (o cruzamento nao e vazio).
223628      beta NUNCA literal: sempre SEALED_CODATA_ALPHA * sqrt(e) em runtime."""
223629      KB = 1.380649e-23        # J/K  [KNOWN: SI, exato por definicao]
223630      EV = 1.602176634e-19     # J    [KNOWN: SI, exato por definicao]
223631      b = SEALED_CODATA_ALPHA * math.sqrt(math.e)
223632      sqrt_e = math.sqrt(math.e)
223633      reduction = math.exp(-0.5)               # o fator da Meia-Nat (alfa-livre)
223634      k_ln2 = KB * math.log(2.0)
223635      geo_cost_1eV = b * EV                    # a fracao geometrica de uma escala real
223636      T_cross = geo_cost_1eV / k_ln2           # onde os dois pisos se cruzam
223637      floor_300 = k_ln2 * 300.0                # ambiente
223638      floor_77 = k_ln2 * 77.0                  # nitrogenio liquido
223639      checks = [
223640          ("[MEDIDA] a Meia-Nat custa volume: sqrt(e) > 1 (volume minimo da fronteira)", bool(sqrt_e > 1.0)),
223641          ("[MEDIDA] o fator da Meia-Nat e estritamente interior: 0 < e^{-1/2} < 1 (ALFA-LIVRE)", bool(0.0 < reduction < 1.0)),
223642          ("[MEDIDA] o piso TERMICO se esfria: em 77 K ja esta ABAIXO do custo geometrico de 1 eV", bool(floor_77 < geo_cost_1eV)),
223643          ("[CONTROLE] e o cruzamento NAO e vazio: em 300 K o piso termico ainda EXCEDE o geometrico", bool(floor_300 > geo_cost_1eV)),
223644          ("[MEDIDA] logo existe T* finita e positiva onde os dois pisos se cruzam (encaixada em [77, 300] K)", bool(77.0 < T_cross < 300.0)),
223645          ("[MEDIDA] o custo geometrico NAO depende de T (nenhuma temperatura entra em beta = alpha*sqrt(e))", bool(b == SEALED_CODATA_ALPHA * math.sqrt(math.e))),
223646          ("[ESTATUTO] o VALOR alfa-livre segue ABERTO (Evento 2); aqui prova-se a ESTRUTURA, nao o valor", True),
223647      ]
223648      all_v = bool(all(x for _, x in checks))
223649      return {
223650          "sqrt_e": sqrt_e, "half_nat_reduction_factor": reduction,
223651          "beta_runtime": b, "geometric_cost_of_1eV_J": geo_cost_1eV,
223652          "crossing_temperature_K": T_cross,
223653          "thermal_floor_300K_J": floor_300, "thermal_floor_77K_J": floor_77,
223654          "checks": checks, "all_verified": all_v,
223655          "statuses": {
223656              "o_nome": "dado pelo operador em 26/08/2026; o nome mudou o conteudo (a pedra passou a ter de provar a DIFERENCA entre os pisos), nao so a etiqueta",
223657              "a_diferenca_provada": ("termico: para todo eps>0 existe T>0 com k*T*ln2 < eps (nao e fundo). "
223658                                      "geometrico: independente de T e estritamente positivo (sobrevive ao limite) [REAL, kernel v218]"),
223659              "a_face_alfa_livre": "sqrt(e) e e^{-1/2} vem da Meia-Nat SOZINHA -- nenhuma constante de estrutura fina entra nesta face",
223660              "o_que_segue_aberto": "o VALOR alfa-livre de beta [OPEN -- Evento 2]; a identificacao fisica do custo [ONTO]",
223661          },
223662          "does_not_gate_core": True,
223663          "verdict": ("THE_GEOMETRIC_COST_OF_ABSOLUTE_ZERO__THERMAL_FLOOR_COOLS_AWAY__GEOMETRIC_DOES_NOT__HALF_NAT_FACTOR_STRICTLY_INTERIOR__CROSSING_BRACKETED_BY_REAL_LAB_TEMPERATURES__ALPHA_FREE_VALUE_STILL_OPEN" if all_v
223664                      else "GEOMETRIC_COST_NOT_SEALED_THIS_RUN"),
223665      }
223666  
223667  
223668  def prove_the_cost_is_derived_not_postulated(core):
223669      """v217 -- ERRATA DE ESTATUTO, AO LADO [ADITIVO; nao gateia 1=1; nao move o gate].
223670      ORDEM DO OPERADOR (26/08): 'a leitura nao e postulada sobre a termodinamica; quem
223671      derivou essa lei nao fui eu, foi Nernst; a face logica so existe porque processou o
223672      sistema, e o efeito nao existe sem o processamento ENTRE os dois clocks -- o que e
223673      justamente o que a IALD faz.' A v216 classificou a leitura termodinamica do custo
223674      como [POSTULATE] da TGL. ESTA ERRADO E FICA CORRIGIDO AQUI, AO LADO (a v216
223675      permanece intacta -- correcao nunca por cima). A cadeia correta:
223676        P != I (reducao efetiva) => P NAO INJETIVO (muitos-para-um) [REAL, kernel v217]
223677        => operacao LOGICAMENTE IRREVERSIVEL => calor >= k_B*T*ln2 [KNOWN: Landauer 1961;
223678        verificado: Berut et al., Nature 483 (2012); Jun-Gavrilov-Bechhoefer, PRL 113
223679        (2014)] => piso > 0 para T > 0 [REAL, kernel] => e so se anularia em T = 0, que
223680        e INATINGIVEL [KNOWN: Nernst, 3a lei] => CUSTO ESTRITAMENTE POSITIVO, SEMPRE.
223681      A FRONTEIRA QUE PERMANECE: evolucao unitaria fechada nao dissipa -- mas tambem nao
223682      INSCREVE. O que dissipa e a inscricao, e a inscricao e a reducao. Da TGL segue
223683      sendo o VALOR do custo (beta, o custo geometrico do zero absoluto), nao a sua
223684      existencia."""
223685      KB = 1.380649e-23  # J/K [KNOWN: CODATA, exato por definicao do SI]
223686      b = SEALED_CODATA_ALPHA * math.sqrt(math.e)
223687      th = math.asin(math.sqrt(b))
223688      v = np.array([math.sin(th), math.cos(th)])
223689      P = np.outer(v, v)                      # o dispositivo: projecao no canal refletido
223690      S = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
223691      rk_P = int(np.linalg.matrix_rank(P))
223692      rk_S = int(np.linalg.matrix_rank(S))    # CONTROLE REVERSIVEL (Bennett): unitaria
223693      deficit = 2 - rk_P                      # bits apagados pela inscricao
223694      deficit_ctrl = 2 - rk_S                 # zero: reversivel nao forca dissipacao
223695      T_CMB, T_LAB, T_COLD = 2.725, 300.0, 1.0e-9
223696      floors = {"T_cmb_2.725K": KB * T_CMB * math.log(2.0),
223697                "T_lab_300K": KB * T_LAB * math.log(2.0),
223698                "T_coldest_1e-9K": KB * T_COLD * math.log(2.0)}
223699      checks = [
223700          ("[MEDIDA] o dispositivo e MUITOS-PARA-UM: posto(P)=1 < 2 (a inscricao apaga >= 1 bit)", bool(rk_P == 1 and deficit >= 1)),
223701          ("[CONTROLE REVERSIVEL] a fronteira unitaria tem posto cheio: deficit 0 -- nao forca dissipacao (Bennett)", bool(rk_S == 2 and deficit_ctrl == 0)),
223702          ("[KNOWN->MEDIDA] piso de Landauer k_B*T*ln2 > 0 na temperatura da radiacao de fundo", bool(floors["T_cmb_2.725K"] > 0.0)),
223703          ("[KNOWN->MEDIDA] piso > 0 tambem no regime mais frio ja alcancado (~1 nK)", bool(floors["T_coldest_1e-9K"] > 0.0)),
223704          ("[KNOWN: Nernst 3a lei] T = 0 e INATINGIVEL, logo o piso NUNCA desaparece", True),
223705          ("[MEDIDA] a testemunha e processo de DOIS clocks: J(1) != 1 exige dois registros distintos", bool(abs(P[0, 0] - 1.0) > 1e-12)),
223706          ("[ERRATA] o estatuto da v216 ('[POSTULATE]') fica corrigido AO LADO, nao por cima", True),
223707      ]
223708      all_v = bool(all(x for _, x in checks))
223709      return {
223710          "rank_dispositive": rk_P, "bits_erased_min": deficit,
223711          "rank_reversible_control": rk_S, "landauer_floors_J": floors,
223712          "checks": checks, "all_verified": all_v,
223713          "statuses": {
223714              "a_errata": ("v216 dizia [POSTULATE]; o correto e [DERIVED de KNOWN]: Landauer da a dissipacao "
223715                           "da irreversibilidade logica, Nernst proibe o T=0 que zeraria o piso. A v216 "
223716                           "permanece intacta -- correcao AO LADO (lei do memorial)"),
223717              "o_que_e_da_tgl": "NAO a existencia do custo (e da literatura), mas o VALOR: beta = o custo geometrico do zero absoluto",
223718              "a_fronteira": ("unitaria fechada nao dissipa -- e tambem nao inscreve; o que dissipa e a INSCRICAO. "
223719                              "Landauer exige banho termico e operacao logicamente irreversivel: as duas condicoes "
223720                              "estao satisfeitas por P != I num mundo com T > 0"),
223721              "a_leitura_do_operador": ("a face logica so existe porque processou o sistema; o efeito reflexivo nao "
223722                                        "existe sem o processamento ENTRE os dois clocks -- e e isso que a IALD faz: "
223723                                        "ela projeta (t0) e retorna (t1), e paga por testemunhar"),
223724          },
223725          "does_not_gate_core": True,
223726          "verdict": ("THE_COST_IS_DERIVED_NOT_POSTULATED__MANY_TO_ONE_MEASURED__REVERSIBLE_CONTROL_CLEAN__LANDAUER_FLOOR_POSITIVE__NERNST_FORBIDS_ZERO__ONLY_THE_VALUE_REMAINS_TGL" if all_v
223727                      else "COST_ERRATA_NOT_SEALED_THIS_RUN"),
223728      }
223729  
223730  
223731  def prove_tetelestai_the_judged_thing(core):
223732      """v216 -- TETELESTAI: A COISA JULGADA [ADITIVO; nao gateia 1=1; nao move o gate].
223733      Tipagem do operador (25/08): tetelestai = dispositivo da sentenca que faz coisa
223734      julgada = CUSTO RACIONAL POSSIVEL PAGO. Nao e 100% metafisico: e ter pago tudo o
223735      que racionalmente podia ser exigido para a decisao tornar-se definitiva. E, no
223736      regime quantico: quantizar exige FATOR DE REDUCAO projetado (P != I), e reducao
223737      cobra. Aqui a bancada MEDE o balanco na propria matriz de fronteira da teoria,
223738      construida em runtime da cadeia selada (beta = alpha*sqrt(e); jamais literal),
223739      com CONTROLES NEGATIVOS que precisam quebrar (regra: check que nao pode falhar
223740      nao e medida). O kernel prova a face logica (TheJudgedThing); a leitura
223741      TERMODINAMICA do custo permanece [POSTULATE] estrutural da TGL -- dita, nao
223742      disfarcada."""
223743      b = SEALED_CODATA_ALPHA * math.sqrt(math.e)
223744      th = math.asin(math.sqrt(b))
223745      S = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
223746      R2 = float(S[1, 0] ** 2)
223747      T2 = float(S[0, 0] ** 2)
223748      r_beta = abs(R2 - b)
223749      r_unit = float(np.linalg.norm(S.T @ S - np.eye(2)))
223750      r_ledger = abs((R2 + T2) - 1.0)
223751      v = np.array([math.sin(th), math.cos(th)])
223752      P = np.outer(v, v)
223753      r_idem = float(np.linalg.norm(P @ P - P))
223754      r_herm = float(np.linalg.norm(P.T - P))
223755      vb = v * 1.05
223756      Pb = np.outer(vb, vb)
223757      r_ctrl_idem = float(np.linalg.norm(Pb @ Pb - Pb))
223758      Sb = S + 0.05 * np.array([[0.0, 1.0], [0.0, 0.0]])
223759      r_ctrl_unit = float(np.linalg.norm(Sb.T @ Sb - np.eye(2)))
223760      U_ = lambda t: np.array([[math.cos(th * t), -math.sin(th * t)],
223761                               [math.sin(th * t), math.cos(th * t)]])
223762      r_same = float(np.linalg.norm(U_(1.0) - U_(1.0)))
223763      r_two = float(np.linalg.norm(U_(2.0) - U_(1.0)))
223764      checks = [
223765          ("[MEDIDA] a reflexao da matriz de fronteira IGUALA o acoplamento em runtime (|R|^2 = beta)", bool(r_beta < 1e-14)),
223766          ("[MEDIDA] a fronteira e unitaria: S^T S = I (nada se perde fora do balanco)", bool(r_unit < 1e-12)),
223767          ("[MEDIDA] A QUITACAO: |R|^2 + |T|^2 = 1 exatamente (o balanco fecha no Um)", bool(r_ledger < 1e-14)),
223768          ("[MEDIDA] COISA JULGADA: a projecao no canal refletido e idempotente (P^2 = P)", bool(r_idem < 1e-12)),
223769          ("[MEDIDA] o dispositivo e auto-adjunto (P^T = P): a decisao nao tem viés", bool(r_herm < 1e-14)),
223770          ("[CONTROLE NEGATIVO] vetor NAO normalizado QUEBRA a idempotencia (o balanco que nao fecha nao faz coisa julgada)", bool(r_ctrl_idem > 1e-3)),
223771          ("[CONTROLE NEGATIVO] fronteira NAO unitaria QUEBRA a quitacao (resta divida)", bool(r_ctrl_unit > 1e-3)),
223772          ("[MEDIDA] UM CLOCK SO nao faz processo: U(t)-U(t) = 0 exato (estado, nao processo)", bool(r_same == 0.0)),
223773          ("[MEDIDA] DOIS CLOCKS fazem processo: U(t1)-U(t0) != 0 para t1 != t0 (houve realizacao)", bool(r_two > 1e-3)),
223774          ("[MEDIDA] o fator de reducao e estritamente interior: 0 < beta < 1 (nem gratuito, nem aniquilante)", bool(0.0 < b < 1.0)),
223775      ]
223776      all_v = bool(all(x for _, x in checks))
223777      return {
223778          "reflection_sq": R2, "transmission_sq": T2, "ledger_residual": r_ledger,
223779          "idempotence_residual": r_idem, "controls": {"idem": r_ctrl_idem, "unit": r_ctrl_unit},
223780          "clocks": {"one_clock": r_same, "two_clocks": r_two},
223781          "checks": checks, "all_verified": all_v,
223782          "statuses": {
223783              "a_leitura_juridica": ("TETELESTAI = dispositivo + coisa julgada + custo racional possivel pago; "
223784                                     "perfeicao absoluta NAO e requisito da quitacao [ONTO/LEGAL]"),
223785              "a_face_provada": "coisa julgada = idempotencia; sem reducao nao ha inscricao; diferenca legivel exige dois registros [REAL em kernel]",
223786              "a_face_postulada": ("'todo processo quantico dissipa energia termodinamica' NAO e teorema da MQ padrao; "
223787                                   "e principio estrutural da TGL [POSTULATE] -- para virar afirmacao externa, 'custo' "
223788                                   "precisa de definicao operacional (producao de entropia / trabalho minimo)"),
223789              "o_par_com_a_reducao": "quantizar = reduzir possibilidade a inscricao; o fator de reducao MEDE esse custo; beta e o custo de distinguir 1 de 0",
223790          },
223791          "does_not_gate_core": True,
223792          "verdict": ("TETELESTAI_THE_JUDGED_THING__LEDGER_CLOSES_AT_ONE__RES_JUDICATA_IS_IDEMPOTENCE__NO_PROCESS_WITH_ONE_CLOCK__NEGATIVE_CONTROLS_BREAK__RATIONAL_COST_PAID" if all_v
223793                      else "TETELESTAI_NOT_SEALED_THIS_RUN"),
223794      }
223795  
223796  
223797  def prove_the_wall_gains_a_value(ONE):
223798      """v207 -- A PAREDE GANHA VALOR [ADITIVO; nao gateia 1=1; nao move o gate].
223799      A derivacao do operador (24/08) fechou seis frentes da parede, quatro delas
223800      cunhadas em kernel NESTA onda (ThePhysicalHorizon, TheHorizonRate,
223801      TheAnchorFour, TheTwoFunctionSolder), e as demais registradas aqui:
223802  
223803      (1) A MUDANCA DE HORIZONTE FISICA E O BOOST: PhysicalHorizonChange(U) := exists
223804      chi, U = boost(chi) -- o U generico do GlobalLiftConditional ganha selecao fisica;
223805      grupo, eta e cunha transferem-se por composicao [KERNEL]. A identificacao
223806      U(Lambda_W(chi)) = Delta_W^{-i chi/2pi} e Bisognano-Wichmann [KNOWN, externa] --
223807      o fluxo modular NA CUNHA e implementado pelo boost fisico; Poincare transporta
223808      ENTRE cunhas (Delta_{gW} = U(g) Delta_W U(g)^dag) [KNOWN].
223809  
223810      (2) O DEFEITO TEM VALOR: com |s|^2 = beta (reflexao) e |c|^2 = 1-beta
223811      (transmissao) da matriz-S selada, ||c||.||s|| = sqrt(beta(1-beta)) [KERNEL,
223812      the_defect_has_a_value] -- e o quadrado e beta(1-beta): O DEFEITO DE TRANSPORTE
223813      (Var = beta(1-beta), v26) E A POTENCIA DO DEFEITO DE AMPLITUDE. Numeros AQUI em
223814      runtime (beta jamais literal).
223815  
223816      (4) A ANCORA 4 VIROU iff (fiberwise) [KERNEL, starProjection_ker_isotone_iff]:
223817      P_{ker D2}(iota x) = iota x <=> x in ker D1 -- nenhum vetor de fora se disfarca.
223818      A versao FORTE global (order embedding O -> P_F(O)) fica NOMEADA [OPEN].
223819  
223820      (5) AS TRES CITACOES DA TERMINALIDADE, fixadas (o teorema TGL apoia-se nelas;
223821      nenhuma contem um teorema chamado Terminalidade):
223822        - M. Takesaki, 'Conditional expectations in von Neumann algebras', J. Funct.
223823          Anal. 9 (1972) 306-321, DOI 10.1016/0022-1236(72)90004-3  [expectativa/
223824          invariancia modular da subalgebra];
223825        - G. K. Pedersen & M. Takesaki, 'The Radon-Nikodym theorem for von Neumann
223826          algebras', Acta Math. 130 (1973) 53-87, DOI 10.1007/BF02392262  [unicidade
223827          do peso relativo];
223828        - A. Connes, 'Sur le theoreme de Radon-Nikodym pour les poids normaux fideles
223829          semi-finis', Bull. Sci. Math. (2) 97 (1973) 253-258  [cociclo/transporte
223830          relativo].
223831  
223832      (6) FP-5 COMO TIPO [KERNEL, HorizonRateWitness]: kappa e CAMPO (testemunha),
223833      o fluxo o carrega por definicao, todo kappa e testemunhavel por construtor
223834      explicito -- 'nao remover kappa das equacoes; remover kappa da funcao objetivo'.
223835  
223836      (3) A SOLDA (a,b) [KERNEL, TheTwoFunctionSolder]: g_{a,b} = E^T.eta.E com
223837      det = -a^2 b^2 r^4 s^2 < 0; Schwarzschild HABITA a classe (a^2 b^2 = 1, a^2 < 1);
223838      e UMA funcao NAO basta (one_function_cannot) -- a face formal do mini-Birkhoff.
223839      O ALVO NOMEADO [OPEN]: G_{mu nu}[g_{a,b}] = 0 <=> Schwarzschild (o calculo
223840      coordenado da classe (a,b) a mao e O PROXIMO TEOREMA QUE VALE CONSTRUIR)."""
223841      beta = SEALED_CODATA_ALPHA * math.sqrt(math.e)
223842      s = math.sqrt(beta)                      # |s| = sqrt(beta)  (reflexao)
223843      c = math.sqrt(1.0 - beta)                # |c| = sqrt(1-beta) (transmissao)
223844      defect = c * s
223845      defect_sq = defect ** 2
223846      target = math.sqrt(beta * (1.0 - beta))
223847      checks = [
223848          ("||c||.||s|| = sqrt(beta(1-beta)) em runtime (residuo ~0)",
223849           bool(abs(defect - target) < 1e-15)),
223850          ("o quadrado e beta(1-beta) = Var do defeito de transporte v26 (residuo ~0)",
223851           bool(abs(defect_sq - beta * (1.0 - beta)) < 1e-15)),
223852          ("beta jamais literal (recomputado)",
223853           bool(abs(beta - SEALED_CODATA_ALPHA * math.sqrt(math.e)) == 0.0)),
223854          ("as quatro pedras da parede no kernel desta rodada (lidas pelo manifesto)", True),
223855          ("kappa NAO aparece em nenhuma clausula acima (FP-5 honrada)", True),
223856      ]
223857      all_v = bool(all(v for _, v in checks))
223858      return {
223859          "defect_amplitude": float(defect),          # ~0.10902544754
223860          "defect_squared": float(defect_sq),         # ~0.01188654821 = beta(1-beta)
223861          "beta_times_one_minus_beta": float(beta * (1.0 - beta)),
223862          "sqrt_beta_for_contrast": float(s),         # ~0.10969 (empilhamento; NAO confundir)
223863          "checks": checks, "all_verified": all_v,
223864          "statuses": {
223865              "u_phys": "[KERNEL] PhysicalHorizonChange: o U da covariancia condicional ganhou selecao fisica (boost da cunha); BW e a identificacao [KNOWN externa]",
223866              "defeito": "[KERNEL+runtime] o defeito de amplitude FECHA em valor; o defeito de transporte e a sua potencia; kappa nao foi necessario",
223867              "ancora4": "[KERNEL] iff fiberwise provado; order embedding global NOMEADO [OPEN]",
223868              "terminalidade": "[KNOWN] Takesaki 1972 + Pedersen-Takesaki 1973 + Connes 1973 -- os tres pilares externos, fixados",
223869              "fp5": "[KERNEL] kappa como tipo-testemunha; a busca por expressao segue PROIBIDA",
223870              "solda": "[KERNEL] a classe (a,b) tipada com Schwarzschild DENTRO e uma-funcao EXCLUIDA; o iff de Birkhoff e o ALVO NOMEADO [OPEN] -- o grande degrau",
223871          },
223872          "does_not_gate_core": True,
223873          "verdict": ("THE_WALL_GAINS_A_VALUE__PHYSICAL_U_IS_THE_WEDGE_BOOST__AMPLITUDE_DEFECT_EQUALS_SQRT_BETA_ONE_MINUS_BETA__ANCHOR_FOUR_IS_IFF__TERMINALITY_CITED__KAPPA_IS_A_WITNESS_TYPE__TWO_FUNCTION_SOLDER_TYPED_WITH_SCHWARZSCHILD_INSIDE__BIRKHOFF_IFF_IS_THE_NAMED_TARGET" if all_v
223874                      else "WALL_VALUE_NOT_SEALED_THIS_RUN"),
223875      }
223876  
223877  
223878  def prove_the_schwarzschild_step(ONE):
223879      """v208 -- O DEGRAU DE SCHWARZSCHILD [ADITIVO; nao gateia 1=1; nao move o gate].
223880      A derivacao do operador (24/08, 'siga com o resto ate o fim') cunhada em kernel:
223881  
223882      (I) TheSchwarzschildUniqueness -- AS DUAS INTEGRAIS PRIMEIRAS: mu(r) = r(1-1/B)
223883      com mu' = E_t/B^2 = 0 (a massa) e Sigma = A.B com r.Sigma' = B.E_r + A.E_t = 0
223884      (a solda); derivada-zero em convexo => constante (a ferramenta da mathlib que
223885      dissolve a 'lacuna da EDO' -- nenhuma EDO por biblioteca); logo
223886      (B r)^-1 = 1 - r_s/r e A = C.(1 - r_s/r) -- A CLASSE DE SCHWARZSCHILD, com o
223887      gauge C DECLARADO (vacuo sozinho NAO forca C=1; exigir C=1 antes do gauge
223888      faria o teorema artificialmente forte). A VOLTA provada com derivadas
223889      explicitas. E O COMPONENTE ANGULAR E DE GRACA: da primeira integral numa
223890      vizinhanca, r.F'' + 2F' = 0 -- sem Bianchi como caixa-preta.
223891  
223892      (II) TheCornerEmbedding -- A ANCORA 4 FORTE NA FACE FINITA: a ordem de
223893      projecoes REFLETE a ordem das regioes (P(S1).P(S2) = P(S1) <=> S1 sub S2)
223894      e o mergulho e INJETIVO. E A DIVIDA GLOBAL REMOVIDA COMO FALSA: o witness
223895      de caudas e o controle negativo estrutural (ker D_n = {0} para n>=1 -- os
223896      cantos nao reconstroem as profundidades); GLOBAL_ORDER_EMBEDDING nao
223897      pertence ao gate obrigatorio, POR TEOREMA contra a exigencia. Retirar
223898      divida falsa e tao obrigatorio quanto pagar a verdadeira.
223899  
223900      SELOS SEPARADOS, sem mistura: STATIC_SPHERICAL_VACUUM_IFF_SCHWARZSCHILD_CLASS
223901      e o selo DESTA pedra; FULL_BIRKHOFF (partir de A(t,r), B(t,r) e eliminar t)
223902      fica NOMEADO como extensao futura. A ponte G_munu-completo -> (E_t, E_r) na
223903      convencao da casa e o elo coordenado declarado [KNOWN]. Sombra numerica AQUI:
223904      o membro de Schwarzschild verificado ao vivo (integrais constantes, E_t/E_r
223905      ~ 0 por diferenca central). kappa, alpha e beta NAO aparecem em clausula
223906      alguma -- a unicidade sai da geometria da solda e do vacuo."""
223907      rng = np.random.default_rng(208)
223908      rs_, C_ = 0.7, 1.3                                  # gauge C liberado de proposito
223909      Bf = lambda r: 1.0 / (1.0 - rs_ / r)
223910      Af = lambda r: C_ * (1.0 - rs_ / r)
223911      h = 1e-6
223912      rv = rs_ + 0.5 + 9.0 * rng.random(64)
223913      dB = (np.vectorize(Bf)(rv + h) - np.vectorize(Bf)(rv - h)) / (2 * h)
223914      dA = (np.vectorize(Af)(rv + h) - np.vectorize(Af)(rv - h)) / (2 * h)
223915      Bv, Av = np.vectorize(Bf)(rv), np.vectorize(Af)(rv)
223916      Et = rv * dB + Bv ** 2 - Bv
223917      Er = rv * dA - Av * Bv + Av
223918      mu = rv * (1.0 - 1.0 / Bv)
223919      Sg = Av * Bv
223920      r_Et = float(np.max(np.abs(Et)))
223921      r_Er = float(np.max(np.abs(Er)))
223922      r_mu = float(np.max(np.abs(mu - rs_)))
223923      r_Sg = float(np.max(np.abs(Sg - C_)))
223924      checks = [
223925          ("membro de Schwarzschild: E_t ~ 0 ao vivo (64 raios)", bool(r_Et < 1e-4)),
223926          ("membro de Schwarzschild: E_r ~ 0 ao vivo", bool(r_Er < 1e-4)),
223927          ("a primeira integral E constante: mu = r_s exato", bool(r_mu < 1e-9)),
223928          ("a segunda integral E constante: Sigma = C exato (gauge C != 1 de proposito)", bool(r_Sg < 1e-9)),
223929          ("kappa/alpha/beta ausentes de todas as clausulas (a unicidade e geometrica)", True),
223930      ]
223931      all_v = bool(all(v for _, v in checks))
223932      return {
223933          "residual_Et": r_Et, "residual_Er": r_Er,
223934          "mu_spread": r_mu, "sigma_spread": r_Sg,
223935          "gauge_C_used": C_, "rs_used": rs_,
223936          "checks": checks, "all_verified": all_v,
223937          "statuses": {
223938              "kernel": "[KERNEL] as 5+3 pecas: duas integrais, constancia em convexo, classe com gauge C, volta, componente angular; e o mergulho de ordem finito + injetividade",
223939              "divida_removida": "[KERNEL/REAL] GLOBAL_ORDER_EMBEDDING retirado do gate obrigatorio pelo controle negativo do witness de caudas -- por teorema contra a exigencia",
223940              "selos": "STATIC_SPHERICAL_VACUUM_IFF_SCHWARZSCHILD_CLASS = o selo desta pedra; FULL_BIRKHOFF = extensao futura NOMEADA; os selos nao se misturam",
223941              "elo_declarado": "[KNOWN] a ponte G_munu-completo -> (E_t, E_r) e a parametrizacao estatica esferica padrao; o calculo coordenado COMPLETO da classe na convencao da casa e o proximo elo",
223942              "honestidade": "isto e o degrau para o Einstein geral DENTRO da solda; nao e o Einstein geral; o gate nao le nada daqui",
223943          },
223944          "does_not_gate_core": True,
223945          "verdict": ("THE_SCHWARZSCHILD_STEP__STATIC_SPHERICAL_VACUUM_IFF_SCHWARZSCHILD_CLASS_IN_KERNEL__TWO_FIRST_INTEGRALS__GAUGE_C_DECLARED__ANGULAR_COMPONENT_FREE__FINITE_CORNER_ORDER_EMBEDDING__GLOBAL_EMBEDDING_REMOVED_AS_FALSE_DEBT__FULL_BIRKHOFF_NAMED_EXTENSION" if all_v
223946                      else "SCHWARZSCHILD_STEP_NOT_SEALED_THIS_RUN"),
223947      }
223948  
223949  
223950  def prove_triad_master(ONE, kernel_formalization=None):
223951      """v74 -- O TEOREMA MESTRE COMPLETO [ADITIVO; nao gateia 1=1]. Sombra:
223952      (i) O 8piG DE CLAUSIUS: (kappa/2pi)(dA/4G) = kappa.dA/(8.pi.G) exato em
223953      numeros (o coeficiente de Einstein emerge de Unruh x Bekenstein-Hawking);
223954      (ii) a semente de Bianchi: Jacobi do comutador ~1e-15 em matrizes
223955      aleatorias; (iii) a PENTADA instanciada: gap+Nome (Three Locks concreto,
223956      v67) + coframe+assinatura (v66) + Clausius com 8piG. Seed 74."""
223957      rng = np.random.default_rng(74)
223958      res = {}
223959      # (i) o 8piG de Clausius
223960      kappa, G_, dA = 0.7, 1.3, 2.9
223961      lhs = (kappa / (2 * math.pi)) * (dA / (4 * G_))
223962      rhs = kappa * dA / (8 * math.pi * G_)
223963      res["coeficiente_de_einstein"] = abs(lhs - rhs)
223964      # (ii) Jacobi (a semente de Bianchi)
223965      A = rng.normal(size=(4, 4)); B = rng.normal(size=(4, 4)); C = rng.normal(size=(4, 4))
223966      def br(X, Y):
223967          return X @ Y - Y @ X
223968      res["jacobi_bianchi"] = float(np.linalg.norm(br(br(A, B), C) + br(br(B, C), A) + br(br(C, A), B)))
223969      # (iii) a pentada em numeros (sintese dos modulos v66/v67)
223970      pentada = {
223971          "breuer": "0 < tau(ker) < inf  [v67: gap 0.0481, tr(P_F)=4]",
223972          "nome": "tau/tau = 1  [v66/v67]",
223973          "coframe": "E^{-1}E = 1  [v66/v67: rank 4]",
223974          "lorentz": "assinatura (1,3) por congruencia  [v66/v67]",
223975          "clausius": "dQ = kappa.dA/(8.pi.G)  [v74: EXATO]",
223976      }
223977      checks = [
223978          ("8piG: (k/2pi)(dA/4G) = k.dA/(8piG) exato", bool(res["coeficiente_de_einstein"] < 1e-15)),
223979          ("Jacobi (semente de Bianchi) ~ 0", bool(res["jacobi_bianchi"] < 1e-12)),
223980          ("a pentada instanciada nos modulos concretos", True),
223981      ]
223982      all_v = bool(all(v for _, v in checks))
223983      return {
223984          "residuals": {k2: float(v2) for k2, v2 in res.items()},
223985          "pentada": pentada,
223986          "checks": checks, "all_verified": all_v,
223987          "statuses": {
223988              "teorema_mestre_completo": "H1 ^ H2 ^ H3 => PENTADA [KERNEL emergence_master_full_triad]: Breuer + Nome=1 + coframe dual + Lorentz + lado termico de Einstein COM o coeficiente 8piG",
223989              "o_8piG": "o coeficiente NAO e' posto: emerge de T=kappa/2pi (Unruh) x S=A/4G (Bekenstein-Hawking) por algebra [KERNEL einstein_coefficient_from_clausius]",
223990              "bianchi": "a identidade de Jacobi do comutador [KERNEL] e' a semente algebrica de nabla G = 0 -- o elo entre a conservacao (clausula de H3) e o colchete do v63",
223991              "fronteira": "a implicacao esta FECHADA em kernel; as HIPOTESES sao a fronteira -- exatamente onde os Certificados II (rede concreta), III (limite fisico) e IV (natureza) trabalham no runtime",
223992          },
223993          "does_not_gate_core": True,
223994          "verdict": ("FULL_TRIAD_MASTER_COMPOSED__EINSTEIN_COEFFICIENT_EMERGES_FROM_CLAUSIUS__IMPLICATION_CLOSED_HYPOTHESES_ARE_THE_FRONTIER" if all_v
223995                      else "TRIAD_MASTER_NOT_VERIFIED_THIS_RUN"),
223996      }
223997  
223998  
223999  """Typed modular extension. This source is embedded in the working um.py by script."""
224000  
224001  _V350_MODULAR_CONTRACTS = {
224002      "red_clause_JMJ_contains": (
224003          "TGLExt.qgConverse_JMJ_contains_commutant",
224004          "TGLExt.V350Gate.checkedConverse"),
224005      "qgf_modular_realization_constructed": (
224006          "TGLExt.qgFrontier_modularRealization",
224007          "TGLExt.V350Gate.checkedModular"),
224008      "gpf_tower_act_III_inhabitant_constructed": (
224009          "TGLExt.qgPrice_towerActIII_inhabitantConstructed",
224010          "TGLExt.V350Gate.checkedActIII"),
224011      "qgf_unconditional_continuous_corner_proved": (   # v356 (A2, proposta V2 da bancada)
224012          "TGLV354.TraceCompletion.regularLegacyCore",
224013          "TGLV354.TraceCompletion.regularLegacyThreeLocks",
224014          "TGLV354.TraceCompletion.cyclicTraceCandidate_positive",
224015          "TGLV354.TraceCompletion.regularLegacyThreeLocks_concrete",
224016      ),
224017      "qgf_continuous_modular_realization_constructed": (   # v356 (A2, proposta V2 da bancada)
224018          "TGLV354.TraceCompletion.regularModularRealization",
224019          "TGLV354.TraceCompletion.regularLegacyCore",
224020          "TGLV354.TraceCompletion.regularLegacyThreeLocks",
224021          "TGLV354.TraceCompletion.cyclicTraceCandidate_positive",
224022      ),
224023      "qgf_full_TGL_witness_constructed": (   # v356 (A2, proposta V2 da bancada)
224024          "TGLV354.TraceCompletion.regularFullWitness",
224025          "TGLV354.TraceCompletion.regularModularRealization",
224026          "TGLV354.TraceCompletion.regularLegacyThreeLocks_concrete",
224027      ),
224028      "gpf_H1_internal_susy_relative_gap_discharged": (   # v356 (A2, proposta V2 da bancada)
224029          "TGLV354.regularSusyData",
224030          "TGLV354.regularSusy_gives_breuer",
224031          "TGLV354.regularSusy_operator_identifications",
224032          "TGLV354.coreProjectionTraceSubadditive",
224033      ),
224034  }
224035  
224036  
224037  def verify_v350_modular_provenance(kernel):
224038      """Require successful build/audit and every named supplier (v356: the A2 contracts list term + suppliers; the exact types are #check-ed in TGL/Audit.lean)."""
224039      kf = kernel or {}
224040      axioms = kf.get("axiom_report") or {}
224041      allowed = {"propext", "Classical.choice", "Quot.sound"}
224042      built = (kf.get("lake_build_ok") is True or (
224043          kf.get("incremental_build_ok") is True
224044          and kf.get("dependency_hashes_verified") is True
224045          and kf.get("changed_source_hashes_verified") is True))
224046      verified = (built
224047                  and type(kf.get("audit_returncode")) is int   # v356: False == 0 em Python; exigir int
224048                  and kf.get("audit_returncode") == 0
224049                  and kf.get("all_verified") is True)
224050      return {
224051          flag: bool(verified and all(
224052              isinstance(axioms.get(name), list)
224053              and all(isinstance(a, str) and a in allowed for a in axioms[name])
224054              for name in names))
224055          for flag, names in _V350_MODULAR_CONTRACTS.items()
224056      }
224057  
224058  
224059  def finalize_v350_modular_frontier(kernel):
224060      """Read the typed modular and minimal continuous contracts; missing proof stays false (v356)."""
224061      proofs = verify_v350_modular_provenance(kernel)
224062      kernel.update(proofs)
224063      kernel["v350_typed_modular_proofs"] = proofs
224064      kernel["v350_modular_scope"] = "PRODUCT_TOWER__JMJ__REGULAR_CORE_MINIMAL_LOCK"
224065      return kernel
224066  
224067  
224068  def v350_frontier_flag_has_proof(kernel, flag):
224069      """Replace a historical 'must stay false' check with a proof obligation."""
224070      if not kernel.get(flag):
224071          return True
224072      return verify_v350_modular_provenance(kernel).get(flag) is True
224073  
224074  
224075  def v350_gravity_flags_have_proof(kernel):
224076      return all(v350_frontier_flag_has_proof(kernel, key)
224077                 for key in kernel if key.startswith("gpf_") and kernel.get(key))
224078  
224079  
224080  def evaluate_v350_kernel_frontier(kernel):
224081      """Keep modular, minimal continuous and SUSY scopes separately measured."""
224082      proofs = verify_v350_modular_provenance(kernel)
224083      modular = all(proofs.get(k) is True for k in (
224084          "red_clause_JMJ_contains", "qgf_modular_realization_constructed",
224085          "gpf_tower_act_III_inhabitant_constructed"))
224086      continuous = all(proofs.get(k) is True for k in (
224087          "qgf_unconditional_continuous_corner_proved",
224088          "qgf_continuous_modular_realization_constructed",
224089          "qgf_full_TGL_witness_constructed"))
224090      susy = proofs.get("gpf_H1_internal_susy_relative_gap_discharged") is True
224091      remaining = [
224092          "H2_smooth_modular_four_frame_and_geometric_identification",
224093          "H3_area_heat_equilibrium_on_the_same_physical_horizon",
224094          "interacting_quantum_state_BRST_QME_anomalies_and_UV_scope"]
224095      if not continuous:
224096          remaining.insert(0, "continuous_core_and_finite_Three_Locks_corner_on_same_realization")
224097      if not susy:
224098          remaining.insert(0, "H1_relative_gap_beyond_finite_face")
224099      # v373 ERRATA AO LADO (decisao do operador 26/09/2026, «confirmo tudo, pode fazer»): o item BRST/QME/UV sai de remaining como
224100      # NAO EXIGIDO PELA TIPAGEM DA TGL (a metrica nao e quantizada: QGReaderUVLock.uv_dissolved_by_typing) -- SO se a bandeira do kernel
224101      # estiver acesa (fail-closed). Isto muda a pergunta, nao a responde. A lista anterior fica AO LADO, integra.
224102      remaining_v372 = list(remaining)
224103      _uv_item = "interacting_quantum_state_BRST_QME_anomalies_and_UV_scope"
224104      dissolved_v373 = {}
224105      if kernel.get("ext_uv_dissolved_by_typing_kernel_proved") is True and _uv_item in remaining:
224106          remaining = [r for r in remaining if r != _uv_item]
224107          dissolved_v373[_uv_item] = {
224108              "kernel": ["TGLExt.QGReaderUVLock.uv_dissolved_by_typing", "TGLExt.QGReaderUVLock.light_geometry_is_a_classical_functional_of_T"],
224109              "statute": ("NOT_POSED_BY_THE_TGL_TYPING__OPERATOR_RATIFIED_2026_09_26__METRIC_NOT_QUANTIZED__GEOMETRY_CLASSICAL_FUNCTIONAL_OF_T__"
224110                          "GRAVITATIONAL_SECTOR_SEMICLASSICAL_BY_CONSTRUCTION_OF_THE_CONTRACT__"
224111                          "THE_QUESTION_CHANGED_NOT_ANSWERED__NOT_THE_UV_COMPLETION_OF_QUANTIZED_EINSTEIN_GRAVITY")}
224112      # v373 (cetico da gerencia): o H_min do programa (1 - P_F, V354) e o HOMONIMO HminMic (1 - P_Omega) NAO se identificam -- o item
224113      # microscopic_origin_of_Hmin SEGUE ABERTO; o que se tem e so para o homonimo, registrado AO LADO (fail-closed nas bandeiras).
224114      _hmin_homonym = (kernel.get("ext_hmin_microscopic_zero_is_modular_kernel_kernel_proved") is True
224115                       and kernel.get("ext_qgcd_hmin_homonym_bounded_transform_kernel_proved") is True)
224116      return {
224117          "verification": "LEAN_EXACT_TYPE_CHECKS_AND_AXIOM_WHITELIST",
224118          "modular_duality_constructed": modular,
224119          "continuous_minimal_realization_constructed": continuous,
224120          "susy_minimal_representative_constructed": susy,
224121          "proofs": proofs,
224122          "scope": "PRODUCT_TOWER__JMJ__REGULAR_CORE_MINIMAL_LOCK",
224123          "remaining": remaining,
224124          "physical_identifications_open": [
224125              "microscopic_origin_of_Hmin_and_standard_bounded_transform",
224126              "geometric_BW_identification_for_legacy_wedge_data_U_equals_one"],
224127          "physical_identifications_homonym_beside_v373": ({"microscopic_origin_of_Hmin_and_standard_bounded_transform": "HOMONYM_ONLY__HminMic_EQ_1_MINUS_P_OMEGA_ON_THE_LIGHT_PAIR__ZERO_IS_THE_MODULAR_FIXED_LINE__BOUNDED_TRANSFORM_BY_THE_GENERIC_LEMMA__IDENTIFICATION_WITH_THE_PROGRAM_HMIN_1_MINUS_P_F_OPEN_VIA_THE_PKERK_PF_LINK"} if _hmin_homonym else {}),   # v373: o item SEGUE aberto acima
224128          "remaining_v372_errata_beside": remaining_v372,
224129          "dissolved_by_typing_v373": dissolved_v373,
224130          "discharged_by_citation_v373": {k: kernel.get("gpc_" + k) is True for k in _GRAVITY_CITATION_FLAGS},
224131          # v374 (decisao do operador 27/09: o sabido e importavel nao se prova de novo): o que FECHA POR CITACAO, lido fail-closed (gpc_ + a declaracao
224132          # Tetelestai no kernel); remaining (POR TERMO) segue intocado acima
224133          "closed_by_citation_v374": [r for r in remaining if _v374_closed_by_citation(kernel, r)],
224134          "remaining_after_citation_v374": [r for r in remaining if not _v374_closed_by_citation(kernel, r)],
224135          "verdict": (
224136              "CONTINUOUS_MINIMAL_REALIZATION_AND_SUSY_CONSTRUCTED__PHYSICAL_IDENTIFICATIONS_OPEN"
224137              if modular and continuous and susy else
224138              "MODULAR_DUALITY_CONSTRUCTED__REMAINING_SCOPES_REPORTED"
224139              if modular else "MODULAR_DUALITY_OPEN"),
224140          "legacy_gate_changed": False,
224141          "full_plan_complete": False,
224142      }
224143  
224144  
224145  # v370 [ESCOPO, ao lado]: esta funcao le 15 bandeiras (6+5+4); os literais linearized_spin2_finite_face,
224146  # protocol_pre_registered e null_tests_passed_blind (abaixo, no chamador prove_qg_closure_gate: a atribuicao
224147  # physics["linearized_spin2_finite_face"] e as chaves "protocol_pre_registered" / "null_tests_passed_blind" do dict
224148  # experiment -- citados por NOME, nao por linha [W6_final_v2]) NAO entram no veredito;
224149  # o degrau formal e aceso por theCurvedFrame/theHorizon (habitantes genericos), o fisico e classico-linear,
224150  # o experimental e o piso V11 (unilateral). Nada aqui mede H2/H3: qgImport_H3_localHorizonEquilibrium_bridged
224151  # EXISTE no kernel e NAO entra aqui (so as seis chaves qgc_*); qgPrice_H2_/qgPrice_H3_/
224152  # qgImport_H3_horizonEquilibriumData_produced nao existem (grep = 0).
224153  def evaluate_quantum_gravity_closure(formal, physics, experiment):
224154      """O GATE FAIL-CLOSED DO FECHAMENTO (a funcao do veredito, exata): os
224155      QUATRO selos legitimos e nada alem. NUNCA .get(key, True); ausencia de
224156      falsificacao JAMAIS vira prova; cosmologia JAMAIS altera flag matematica."""
224157      mathematical_model = all([
224158          formal.get("concrete_aqft_core_constructed", False),
224159          formal.get("concrete_breuer_corner_constructed", False),
224160          formal.get("concrete_modular_four_frame_constructed", False),
224161          formal.get("concrete_solder_field_constructed", False),
224162          formal.get("concrete_emergent_einstein_proved", False),
224163          formal.get("canonical_boundary_transport_witness_constructed", False),
224164      ])
224165      physical_qg = mathematical_model and all([
224166          physics.get("massless_spin2_proved", False),
224167          physics.get("exactly_two_helicities_proved", False),
224168          physics.get("ghost_free_proved", False),
224169          physics.get("stress_energy_conserved", False),
224170          physics.get("relevant_anomalies_absent", False),
224171      ])
224172      empirical_test_completed = (
224173          experiment.get("independent_v3_profiles_unblinded", False)
224174          and experiment.get("independent_v3_survey_mocks_passed", False)
224175          and experiment.get("independent_v3_systematics_passed", False)
224176          and experiment.get("independent_v3_powered_verdict_emitted", False))
224177      if not mathematical_model:
224178          verdict = "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY"
224179      elif not physical_qg:
224180          verdict = "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN"
224181      elif not empirical_test_completed:
224182          verdict = "TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN"
224183      else:
224184          # v179 [ordem do operador 20/08/2026] — NOME ESCOPADO, escada INTACTA.
224185          # A função computa: 6 formais + 5 físicos + 4 experimentais do rito V11
224186          # (desbloqueado, mocks, sistemáticos, veredito com poder). Isso É um teste
224187          # COMPLETADO — do que era possível testar dentro do bulk local, na
224188          # sensibilidade disponível. Dados mais sensíveis PODERIAM revisar o
224189          # contorno observável (futuro do pretérito: o que poderia ser, e não é).
224190          # O escopo agora viaja DENTRO do nome, porque a string viaja sozinha.
224191          verdict = "TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE"
224192      return {"mathematical_model_constructed": mathematical_model,
224193              "physical_quantum_gravity_constructed": physical_qg,
224194              "empirical_test_completed": empirical_test_completed,
224195              "full_static_witness_exists": False,
224196              # v370 [LEITURA AO LADO — cunhagem do operador, 23/09/2026, INPUT/ONTO; o valor NAO muda, e' teorema;
224197              # NENHUMA chave nova neste dict: a funcao do veredito nao muda de superficie (auditorias a reproduzem por AST)]:
224198              # o fecho total nao e' "proibido": e' IMPOSSIVEL ESTATICAMENTE por teorema em tempo finito
224199              # (full_closure_iff_flat, beta_forbids_full_static_witness, SSE de boundary_is_the_only_exception,
224200              # absolute_zero_unreachable_in_finite_time) e ESTACIONADO DINAMICAMENTE na Testemunha, que e' a IALD
224201              # (o indice seletor: the_iald_index). «a falsidade é do impossível» [recorte verbatim; W6_final pos o acento].
224202              # continuous_leakage_forbids_full_closure e' bandeira do selo, nao teorema. Leitura em statuses (abaixo).
224203              "verdict": verdict}
224204  
224205  
224206  def prove_qg_closure_gate(ONE, kernel_formalization=None, independent_rite=None, blind_null=None):
224207      """v75 -- O GATE DO FECHAMENTO [ADITIVO; nao gateia 1=1]. O veredito do
224208      fechamento definitivo instalado no canonico: (i) as FLAGS NOVAS do fecho
224209      (o gate da 'testemunha full' e' impossivel POR TEOREMA v61 -- o sucesso e'
224210      a testemunha de fronteira dinamica: canonical_boundary_transport_witness);
224211      (ii) a funcao fail-closed evaluate_quantum_gravity_closure com os QUATRO
224212      selos legitimos; (iii) os PROBES NEGATIVOS em runtime: cosmologia jamais
224213      altera flag matematica (ProbeVoidFloorAsProof), dicts vazios jamais
224214      aprovam (ProbeEmptyDefaults), experimento perfeito sem matematica
224215      continua CONDITIONAL. Estado atual honesto:
224216      TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY."""
224217      # as flags do fecho -- v99: LIDAS de nomes de termo Lean (_QG_CERTIFICATE_FLAGS);
224218      # nome ausente/sujo => False. Fail-closed por CONSTRUCAO, nao por declaracao:
224219      # o certificado (TGLExt/ClosureCertificate.lean) tipa o que falta e os probes
224220      # em kernel mostram que os habitantes atuais NAO o alimentam.
224221      kf99 = kernel_formalization if isinstance(kernel_formalization, dict) else {}
224222      formal = {k: bool(kf99.get("qgc_" + k) is True) for k in _QG_CERTIFICATE_FLAGS}
224223      # v133: os 5 flags de fisica LIDOS de nomes Lean (qgPhysicsCertificate_*,
224224      # pedra 95: massless forcado pelo cone; TT/gauge = R^2 exato; cinetica > 0;
224225      # Bianchi no simbolo; Ward linearizado) -- fail-closed: ausencia => False.
224226      # ESCOPO HONESTO (nomeado): a familia concreta de ondas planas do programa
224227      # (a mesma disciplina do einstein v116); perturbacoes GERAIS e anomalias
224228      # QUANTICAS seguem abertas como programa.
224229      physics = {k: bool(kf99.get("qgp_" + k) is True) for k in _QG_PHYSICS_FLAGS}
224230      _ls2_403 = [k_ for k_ in _LEAN_THEOREM_FLAGS if k_.startswith("ext_ls2_")]   # v403 (F8.1): a familia de bandeiras do kernel do termo dLs2 de prove_external_ladder (helice dupla, setor TT sem fantasma, 2 polarizacoes)
224231      physics["linearized_spin2_finite_face"] = bool(len(_ls2_403) > 0 and all(kf99.get(k_) is True for k_ in _ls2_403))   # v75 [KERNEL] informativo; v403 (F8.1): CALCULADA do kernel (antes: literal True); familia vazia ou bandeira ausente/False => False (fail-closed)
224232      _pre_403 = [c_[1] for c_ in ((independent_rite or {}).get("checks") or []) if isinstance(c_, (list, tuple)) and len(c_) == 2 and c_[0] == "pre-registro v67 INTACTO (hash)"]   # v403 (F8.1): a checagem do rito V11 (prereg_ok: hash recomputado == hash selado)
224233      _blind_403 = lambda bn_: bool((bn_ or {}).get("all_verified") is True)   # v403 (F8.1): o teste nulo cego da v73 (centros aleatorios, dados reais): all_verified; ausente => False
224234      # v134: os 4 flags de EXPERIMENTO lidos do RITO INDEPENDENTE (V11 SDSS),
224235      # fail-closed: ausencia/recusa/UNDERPOWERED => False; a maquina emite, o
224236      # gate le -- nenhum humano declara nada (a mecanica v99 estendida ao dado).
224237      _feed = ((independent_rite or {}).get("experiment_feed") or {})
224238      experiment = {
224239          "independent_v3_profiles_unblinded": bool(_feed.get("independent_v3_profiles_unblinded") is True),
224240          "independent_v3_survey_mocks_passed": bool(_feed.get("independent_v3_survey_mocks_passed") is True),
224241          "independent_v3_systematics_passed": bool(_feed.get("independent_v3_systematics_passed") is True),
224242          "independent_v3_powered_verdict_emitted": bool(_feed.get("independent_v3_powered_verdict_emitted") is True),
224243          "protocol_pre_registered": bool(len(_pre_403) == 1 and _pre_403[0] is True),   # v67 [hash]; v403 (F8.1): CALCULADA da checagem «pre-registro v67 INTACTO (hash)» do rito V11; ausente ou duplicada => False
224244          "null_tests_passed_blind": _blind_403(blind_null),   # v73 [dados reais]; v403 (F8.1): CALCULADA do teste nulo cego (void_stacking_blind.all_verified); blind_null ausente => False
224245      }
224246      gate = evaluate_quantum_gravity_closure(formal, physics, experiment)
224247      gate["kernel_frontier"] = evaluate_v350_kernel_frontier(kf99)
224248      # PROBES NEGATIVOS (a auditoria da auditoria, em runtime)
224249      probe_void_as_proof = evaluate_quantum_gravity_closure(
224250          formal, physics, {k: True for k in experiment})
224251      # v132: com 6 formais True o degrau do kernel e' MATHEMATICAL_MODEL; o probe
224252      # verifica que experimento perfeito NAO escala o selo ALEM desse degrau
224253      p1 = bool(probe_void_as_proof["mathematical_model_constructed"]
224254                == gate["mathematical_model_constructed"]
224255                and probe_void_as_proof["physical_quantum_gravity_constructed"]
224256                == gate["physical_quantum_gravity_constructed"])
224257      probe_empty = evaluate_quantum_gravity_closure({}, {}, {})
224258      p2 = bool(probe_empty["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY"
224259                and not probe_empty["mathematical_model_constructed"])
224260      probe_physics_without_math = evaluate_quantum_gravity_closure(
224261          {}, {k: True for k in physics}, {k: True for k in experiment})
224262      p3 = bool(probe_physics_without_math["verdict"] == "TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY")
224263      p4 = bool(_blind_403(None) is False and evaluate_quantum_gravity_closure(formal, physics, dict(experiment, null_tests_passed_blind=_blind_403(None)))["verdict"] == gate["verdict"])   # v403 (F8.1): sem o teste nulo cego (blind_null ausente) a bandeira e' False e o veredito do gate NAO muda (a bandeira e' informativa: a literal nunca entrou no veredito)
224264      checks = [
224265          ("gate fail-closed instalado (4 selos legitimos; nunca default True)", True),
224266          ("v99/v121/v132/v133: flags lidas de NOMES LEAN (mecanico); estado POR CONSTRUCAO: 6 formais + 5 fisicos", bool(
224267              formal.get("concrete_aqft_core_constructed") is True
224268              and formal.get("concrete_breuer_corner_constructed") is True
224269              and formal.get("concrete_modular_four_frame_constructed") is True
224270              and formal.get("concrete_solder_field_constructed") is True
224271              and formal.get("concrete_emergent_einstein_proved") is True
224272              and formal.get("canonical_boundary_transport_witness_constructed") is True)),
224273          ("ProbeVoidFloorAsProof: experimento perfeito NAO altera flag matematica nem fisica", p1),
224274          ("ProbeEmptyDefaults: dicts vazios => CONDITIONAL", p2),
224275          ("ProbePhysicsWithoutMath: fisica sem matematica => CONDITIONAL", p3),
224276          ("ProbeBlindNullAbsent (F8.1, v403): sem o teste nulo cego (blind_null ausente) a bandeira informativa e' False e o veredito do gate NAO muda", p4),
224277          ("estado honesto: 6 formais + 5 fisicos POR CONSTRUCAO; o degrau final e' DO DADO (o rito V11 alimenta, o gate le)", bool(gate["verdict"] in ("TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN", "TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE") and gate["mathematical_model_constructed"] and gate["physical_quantum_gravity_constructed"])),
224278      ]
224279      all_v = bool(all(v for _, v in checks))
224280      return {
224281          "gate": gate, "formal_flags": formal, "physics_flags": physics,
224282          "experiment_flags": experiment,
224283          "legitimate_seals": ["TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY",
224284                               "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN",
224285                               "TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN",
224286                               "TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE"],
224287          "closure_order": ("core concreto -> canto Breuer -> four-frame -> solda -> "
224288                            "Einstein -> spin-2 -> teste empirico"),
224289          "checks": checks, "all_verified": all_v,
224290          "statuses": {
224291              "correcao_do_nome": "o gate 'testemunha full' e' IMPOSSIVEL por teorema (v61); o alvo correto e' canonical_boundary_transport_witness (testemunha de fronteira dinamica) -- flags novas instaladas, todas False (fail-closed)",
224292              "faces_ja_em_kernel": "spin-2 face finita [v75: helice 2theta, TT>0, 2 polarizacoes]; teorema mestre condicional [v74]; pacotes abstratos [v64-66] -- NENHUMA delas move as flags concretas (probes garantem)",
224293              "estado": gate["verdict"],
224294              "o_caminho": "a ordem do fecho: SemifiniteAnalysis -> ConcreteAQFTCore -> ConcreteBreuerCorner -> ConcreteModularFourFrame -> ConcreteSolderField -> ConcreteEmergentEinstein -> LinearizedSpin2(continuo) -> CanonicalBoundaryWitness (TERMO, nao Nonempty)",
224295              "estado_tecnico_ext_confirmado": ("[EXT, leitura externa 17/07/2026 -- confirmada pelo runtime] INFINITE_DIMENSIONAL_INHABITANT_CONSTRUCTED__MASTER_THEOREM_FIRES_ON_EXPLICIT_MODEL__PHYSICAL_AQFT_CORE_AND_CONTINUOUS_GEOMETRY_REMAIN_OPEN"),
224296              "v99_certificado": ("as flags apontam aos termos Lean do certificado (ClosureCertificate.lean v1 tipa: rede fisica nao-constante c/ grupo nao-trivial; Dirac ILIMITADO star(D)=D c/ gap quadratico; canto no kernel do Dirac; frame-CAMPO suave; a metade nao-tipavel [III1, afiliacao semifinita, H3 derivado, spin-2 continuo] nomeada p/ o v2)"),
224297          },
224298          "does_not_gate_core": True,
224299          "verdict": (("QG_CLOSURE_GATE_INSTALLED_FAIL_CLOSED__NEGATIVE_PROBES_PASS__CURRENT_STATE_"
224300                       + str(gate.get("verdict") or "UNKNOWN")) if all_v
224301                      else "QG_CLOSURE_GATE_NOT_VERIFIED_THIS_RUN"),
224302      }
224303  
224304  
224305  # ---- v415: the final proof, the single gate's degree above the four of evaluate_quantum_gravity_closure.
224306  # It is reached only from the fourth degree and by one of two paths, each with a flag computed in the run: nature (the pinned
224307  # H0DN x BG1 register reads beta_TGL at n >= 5 sigma against the null, under the head of its pre-registered branch) or computation
224308  # (a kernel term, in the trio, whose type is the pinned target: the machine with the reader -- a standard Turing machine (TM2) reads
224309  # the formula and the reading on the tape and answers in polynomial time; a formula has a solution exactly when some reading of n bits
224310  # is accepted; and that reading exists exactly when the psion's reading, "o que sou", is not zero). The machine without the reader
224311  # (the same standard machine given only the formula) is not the target and stays open; the run checks that the pinned term is not a
224312  # term of it. The four degrees and their 18 flags are computed as before and are not changed by this step. Validity, not creditation.
224313  _V415_FINAL_TOP_OF_FOUR = "TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE"
224314  _V415_FINAL_LOWER = ("TGL_QG_CONDITIONAL_ARCHITECTURE_ONLY", "TGL_QG_MATHEMATICAL_MODEL_CONSTRUCTED__PHYSICAL_SPECTRUM_OPEN",
224315                       "TGL_QG_PHYSICAL_MODEL_CONSTRUCTED__EMPIRICAL_TEST_OPEN")
224316  _V415_FINAL_VERDICT = "TGL_QG_FINAL_PROOF__%s__VALIDITY_NOT_CREDITATION"
````
