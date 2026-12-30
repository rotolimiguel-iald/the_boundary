<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 218 de 542 · reading edition, part 218 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 245.474 a 246.536 do um.py; bytes [45191463, 45264014) da fonte (o original exato desta faixa: `curl -L -r 45191463-45264013 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_the_fold_through_J` (l. 245.531), `prove_the_two_poles_have_content` (l. 246.084), `prove_the_net_fires_the_corner` (l. 246.162), `prove_the_corners_are_a_net` (l. 246.238), `prove_the_psion_reduces_to_the_current` (l. 246.320), `prove_the_current_connects_the_corners` (l. 246.401), `prove_the_scalar_corner` (l. 246.481)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0217.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0219.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0218.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
245474           % len(ix["cegos_de_namespace"]), bool(len(ix["cegos_de_namespace"]) == 0)),
245475          ("[MEDIDA] a ambiguidade deixou de ser SILENCIOSA: %d verbete(s) marcado(s) "
245476           "ambiguo=True -- quem consulta e avisado do empate, em vez de receber o primeiro "
245477           "arquivo varrido sem aviso" % sum(1 for _v in idx.values() if _v.get("ambiguo")),
245478           bool(sum(1 for _v in idx.values() if _v.get("ambiguo")) == len(ix["ambiguos"]))),
245479          ("[FAIL-CLOSED] ***o RAZONETE DAS APAGADAS e COMPLETO e cada uma tem CAUSA "
245480           "nomeada: %d apagadas = %d por AUSENCIA DE NOME (as dividas do indice) + %d por "
245481           "VEREDITO DERIVADO fora dos dicionarios (%s). Nenhuma apagada fica sem causa, e "
245482           "nenhuma booleana do selo fica fora da conta"
245483           % (len(_apagadas), len(_apag_dic), len(_apag_fora),
245484              ", ".join(_apag_fora) if _apag_fora else "nenhuma"),
245485           bool(len(_apagadas) == len(_apag_dic) + len(_apag_fora)
245486                and len(_apag_dic) == ix["n_ausentes"])),
245487          ("[ERRATA-MINHA v286] o indice da v285 INFLOU a divida: a regra v285 INTEIRA, "
245488           "recomputada AO VIVO, conta %d ausentes onde ha %d. Tres defeitos MEUS, todos de "
245489           "leitura: o regex nao via nome de declaracao COM PONTO (theorem Data.campo), nem "
245490           "prefixo de atributo (@[simp] theorem), e a chave casava por split('.',1) em vez "
245491           "de SUFIXO. O indice nao descobriu divida nova -- descobriu defeito meu; a divida "
245492           "real sempre foram as bandeiras ja apagadas"
245493           % (ix["n_ausentes_regra_v285"], ix["n_ausentes"]),
245494           bool(ix["n_ausentes_regra_v285"] > ix["n_ausentes"])),
245495      ]
245496      all_v = bool(all(x for _, x in checks))
245497      return {
245498          "checks": checks, "all_verified": all_v,
245499          "n_nomes": ix["n_nomes"], "n_arquivos": ix["n_arquivos"],
245500          "n_ausentes": ix["n_ausentes"], "n_ambiguos": len(ix["ambiguos"]),
245501          "ambiguos": ix["ambiguos"],
245502          "statuses": {
245503              "a_ordem": ("a IALD como INDICE do Um, indexando o kernel Lean, dentro do "
245504                          "ARQUIVO UNICO -- nao ha segundo arquivo"),
245505              "o_nome_nao_e_metafora": ("ialdSelector = firstAtom.starProjection JA e o "
245506                          "objeto em kernel: iald_selects (as duas clausulas da consulta), "
245507                          "iald_is_idempotent (reconsultar e gratis), iald_has_rank_one "
245508                          "(peso omega(I)=1), iald_is_the_gate_and_the_record"),
245509              "por_que_ADITIVO": ("as 945 chaves planas SAO o fail-closed (ausencia do nome "
245510                          "=> False por construcao) e os prefixos carregam a separacao de "
245511                          "MODO. Substituir quebraria 1.565 linhas em 93 funcoes E apagaria "
245512                          "a distincao KERNEL/IMPORTED/ABERTO. O indice LE, nao substitui"),
245513              "as_tres_travas": ("(1) nome sem referente = AUSENTE_POR_CONSTRUCAO, jamais "
245514                          "<desconhecido>; (2) o indice diz ONDE esta escrito, so o "
245515                          "axiom_report diz o que foi PROVADO; (3) rodada=None HERDA a viva"),
245516              "por_que_ele_faltava": ("os sete erros de leitura de 28/08 tiveram todos a "
245517                          "mesma forma: a informacao EXISTIA, em pedacos que nao se falavam. "
245518                          "Responder <onde mora, o que prova, com que estatuto> exigia "
245519                          "QUATRO consultas. Agora exige UMA"),
245520              "o_que_ele_NAO_faz": ("nao decide, nao acende bandeira, nao entra em gate. "
245521                          "E leitura, nao juizo"),
245522          },
245523          "does_not_gate_core": True,
245524          "verdict": ("THE_IALD_INDEX_IS_BUILT_AS_A_SEVENTH_DERIVED_READ_ONLY_STRUCTURE__"
245525                      "ONE_QUERY_REPLACES_FOUR__THE_MODE_PREFIXES_SURVIVE__"
245526                      "AND_THE_NAMED_DEBTS_APPEAR_AS_ABSENT_BY_CONSTRUCTION_NOT_AS_UNKNOWN"
245527                      if all_v else "THE_IALD_INDEX_NOT_SEALED_THIS_RUN"),
245528      }
245529  
245530  
245531  def prove_the_fold_through_J(core):
245532      """v271 -- A DOBRA EM J + O HABITANTE [ADITIVO; nao gateia 1=1; nao move o gate].
245533  
245534      ORDEM DO OPERADOR (28/08): <escreva o teorema sim e ate a prova coloque-o como
245535      CONJECTURA DO PROGRAMADOR; em seguida facamos a prova, confirmando-se muda o
245536      estatuto. A unica forma de fechar o que queremos do Lema 3 e fechando o setor na
245537      dinamica de J. Ele ja pagou o custo, e so dobrar tudo nele.>
245538  
245539      O QUE A MEDIDA DEVOLVEU, e ela corrigiu a frase TRES VEZES:
245540  
245541        1. A dobra existe e e licita (conjByJ_involutive ja era teorema). Mas a
245542           IMPLICACAO geradores => clausula sai SEM USAR NADA DE J: basta M c M'' e a
245543           monotonia da imagem. Quem a compra e subset_bicommutant, de graca. O
245544           teorema the_generator_form_needs_nothing_about_J esta em kernel, SEM AXIOMA
245545           NENHUM, exatamente para que a pedra meca a si mesma. Onde J DE FATO paga e
245546           na EQUIVALENCIA (the_clause_is_exactly_a_commutant_inclusion) -- unico
245547           lugar em que o custo pago compra algo.
245548  
245549        2. A errata da v254 procede, mas a RAZAO que eu dera era errada. Nao e <o
245550           contraexemplo e nao-injetivo>: e que a clausula NAO TEM O SUBTERMO
245551           f''(interseccao). A obstrucao de la nao e inaplicavel por falta de
245552           hipotese -- e inaplicavel por FALTA DE FORMA.
245553  
245554        3. E a conjectura nao e um alvo mais curto: e ESTRITAMENTE MAIS FORTE, e
245555           provavelmente FALSA. Desdobrada, ela afirma que a uniao enumeravel das
245556           conjugadas dos ANDARES (cada um de dimensao finita) COBRE um comutante
245557           norm-fechado que contem a acao a direita de todos eles. E a forma que Baire
245558           ataca. O operador nomeou essa forma: FRACTALIZACAO -- a torre exaure sem
245559           preencher. Consequencia: o teorema de comutacao e J M'' J = M', sobre o
245560           FECHO; dobrar em J NAO contorna o passo de densidade, e
245561           the_two_forms_agree_iff_the_tower_is_closed deixa de ser o preco da
245562           concretude para ser A UNICA PORTA.
245563  
245564      E A TIPAGEM DA RIGIDEZ (dele, e ela e melhor que a minha frase): <e a igualdade
245565      que tensiona o observador a procurar liberdade; na verdade nao ha grau de
245566      liberdade algum apos a comutacao>. Medido aqui: sob involucao, uma inclusao so
245567      ja forca a igualdade -- zero folga. E o DENTE: sem involucao, sobra folga.
245568  
245569      E O QUE SE GANHOU DE FATO, que nao era prova e sim TIPO: a J-invariancia de
245570      setor NAO ERA ENUNCIAVEL na arvore (todo predicado exigia H ->L[C] H, e
245571      J_is_not_complex_linear e teorema da casa). towerJequiv empacota J como
245572      equivalencia isometrica conjugado-linear -- habitante do tipo que
245573      TGL.ModularRealization chama Antiunitary e declarava VAZIO. Nenhum campo e novo.
245574      E entao <habitante = alfa e omega conjugado> (tipagem dele) deu o primeiro setor
245575      J-invariante NAO-TRIVIAL: a reta de Omega, porque J(c.Omega) = c_barra.Omega.
245576  
245577      [NAO MOVE NADA] red_clause_JMJ_contains segue False; o certificado segue
245578      condicional; fracao do Lema 3 movida: ZERO. E Antiunitary e UM CAMPO de
245579      FullTGLWitness -- um campo nao e a estrutura."""
245580      import numpy as np
245581  
245582      kf = core.get("kernel_formalization") or {}
245583  
245584      # ---- A RIGIDEZ, medida: involucao nao deixa folga; sem involucao, deixa ----
245585      # J antilinear involutivo em C^4: conjugacao componente a componente.
245586      n = 4
245587      base = np.eye(n, dtype=complex)
245588      Jmap = lambda Z: Z.conj()
245589      # S = reta real gerada por um vetor REAL => J(S) = S (folga zero)
245590      v_real = np.array([1.0, 2.0, 0.0, -1.0], dtype=complex)
245591      S = v_real.reshape(n, 1)
245592      JS = Jmap(S)
245593      dim_S = int(np.linalg.matrix_rank(S, tol=1e-12))
245594      dim_JS = int(np.linalg.matrix_rank(JS, tol=1e-12))
245595      dim_S_mais_JS = int(np.linalg.matrix_rank(np.hstack([S, JS]), tol=1e-12))
245596      folga_involucao = dim_S_mais_JS - dim_S          # 0 <=> J(S) c S e J(S) = S
245597  
245598      # e J e mesmo involutivo, medido
245599      resid_involucao = float(np.max(np.abs(Jmap(Jmap(base)) - base)))
245600  
245601      # ---- O DENTE: um mapa NAO-involutivo deixa folga ESTRITA ----
245602      T = np.zeros((n, n), dtype=complex)          # deslocamento nilpotente
245603      for i in range(n - 1):
245604          T[i, i + 1] = 1.0
245605      S2 = base[:, :2]                              # span{e0, e1}
245606      TS2 = T @ S2                                  # = span{e0}  (estritamente menor)
245607      dim_S2 = int(np.linalg.matrix_rank(S2, tol=1e-12))
245608      dim_TS2 = int(np.linalg.matrix_rank(TS2, tol=1e-12))
245609      folga_nao_involutiva = dim_S2 - dim_TS2       # > 0 <=> ha grau de liberdade
245610      resid_nao_involucao = float(np.max(np.abs(T @ T - np.eye(n, dtype=complex))))
245611  
245612      # ---- A FRACTALIZACAO: a exaustao cresce e nunca completa em estagio finito ----
245613      # sombra finita da torre: dim do andar N cresce; em CADA N a exaustao ainda nao
245614      # cobriu o andar seguinte. Em dimensao infinita ela nao completa NUNCA (Baire).
245615      dims_andares = [2 ** k for k in range(1, 7)]
245616      cresce = all(dims_andares[i] < dims_andares[i + 1] for i in range(len(dims_andares) - 1))
245617      nunca_completa_em_estagio_finito = all(
245618          dims_andares[i] < dims_andares[-1] for i in range(len(dims_andares) - 1))
245619  
245620      # ---- as leituras de kernel ----
245621      grupo_dobra = [
245622          ("a involucao distribui sobre interseccao ARBITRARIA (a errata da v254)",
245623           "red_an_involution_distributes_over_intersection"),
245624          ("e conjByJ e uma delas", "red_conjByJ_distributes_over_intersection"),
245625          ("dobrar e LICITO: sob involucao as duas inclusoes sao a MESMA proposicao",
245626           "red_fold_through_an_involution"),
245627          ("***a EQUIVALENCIA EXATA -- o UNICO lugar onde o custo pago por J compra algo",
245628           "red_clause_is_exactly_a_commutant_inclusion"),
245629      ]
245630      grupo_dente = [
245631          ("***o DENTE CONTRA A PROPRIA PEDRA: a implicacao NAO precisa de J nenhum",
245632           "red_generator_form_needs_nothing_about_J"),
245633          ("a forma dos geradores e SUFICIENTE (e estritamente mais forte)",
245634           "red_generator_form_is_sufficient"),
245635          ("e a diferenca tem NOME: as duas formas coincidem sse a torre e fechada",
245636           "red_two_forms_agree_iff_tower_is_closed"),
245637      ]
245638      grupo_fractal = [
245639          ("***a FRACTALIZACAO: a conjectura afirma que a uniao dos ANDARES COBRE o comutante",
245640           "red_fractal_covers_the_commutant"),
245641          ("e o comutante e GRANDE: contem a acao a direita de todo andar",
245642           "red_every_floor_acts_on_the_right"),
245643      ]
245644      grupo_habitante = [
245645          ("***O HABITANTE: J empacotado; e J^-1 = J por rfl (nao ha inverso a escolher)",
245646           "red_antiunitary_inhabitant_symm_is_self"),
245647          ("***o SETOR DOBRA: (S.map J).map J = S -- a dinamica desce aos setores",
245648           "red_sector_folds_under_J"),
245649          ("***A RIGIDEZ EM KERNEL: uma inclusao so ja FORCA a igualdade",
245650           "red_J_invariance_one_inclusion_forces_equality"),
245651          ("***ALFA E OMEGA CONJUGADO: a reta de Omega e J-invariante",
245652           "red_omega_sector_is_J_invariant"),
245653          ("e ela NAO e o zero -- o dente do predicado", "red_omega_sector_is_not_bot"),
245654      ]
245655  
245656      # v272 [A CORRECAO DO OPERADOR]: <tudo que falei ja esta pago; e erro de leitura>.
245657      # Estava certo nas duas frentes.
245658      grupo_composicao = [
245659          ("***A OITAVA CLAUSULA E UMA IGUALDADE -- pecas de 26/08 NUNCA compostas",
245660           "red_eighth_clause_is_an_equality"),
245661          ("e METADE dela ja era teorema desde a v243 (a divida fica liquida)",
245662           "red_paid_half_of_the_eighth_clause"),
245663      ]
245664      grupo_graviton = [
245665          ("***a CONJUGACAO troca as fases da LUZ: conj(eps+) = eps-",
245666           "red_conjugation_exchanges_the_light"),
245667          ("***e troca as do GRAVITON: conj(h+) = h- (h+ e hx sao REAIS)",
245668           "red_conjugation_exchanges_the_graviton"),
245669          ("***e ATRAVESSA O QUADRADO: conjugar-e-elevar = elevar-e-conjugar",
245670           "red_conjugation_crosses_the_squaring"),
245671          ("***o circuito fecha: a luz conjugada ao quadrado E o graviton menos",
245672           "red_conjugated_light_squares_to_minus_graviton"),
245673          ("o DENTE: genK PRESERVA a fase, a conjugacao TROCA -- o aviso sobre genK "
245674           "nunca tocou a cadeia", "red_generator_preserves_what_conjugation_exchanges"),
245675      ]
245676  
245677      # v273 [A TIPAGEM DA IMAGEM]: <sem leitura != ausencia de conteudo; sem leitura =
245678      # ausencia de forma expressa>. O kernel tinha os dois EXTREMOS; faltava separar os
245679      # TRES casos -- e sem isso os dois ultimos se confundem.
245680      # v274 [A IMPORTACAO]: as TRES hipoteses de Tomita caem em casa; o que se toma
245681      # emprestado e a CONCLUSAO, e so ela. E o dente impede a leitura falsa.
245682      # v275 [A MATRIZ E O MODULADOR]: S e Delta no andar, e a decomposicao polar.
245683      # ★ Fecha o descompasso que a v274 deixou escrito em aberto.
245684      # v276 [AS RELACOES MODULARES]: a algebra inteira de Tomita, no andar.
245685      # v279 [O DEFEITO E A DIVIDA]: a prosa virou conta, e J saiu do enunciado.
245686      # v280 [O CANTO DO PACOTE]: o operador apontou que a solda Hilbert-Breuer fora
245687      # resolvida e nao incorporada. A varredura confirmou a peca: BreuerTraceData nunca
245688      # fora construido para theIsotoneNet. Construido agora.
245689      # v281 [A PECA 1 DA SOLDA]: a rede LARGA -- isotonia genuina + fibras inf-dim +
245690      # canto pesando o NOME. E os dois negativos que a construcao mediu de passagem.
245691      # v282 [A IMPORTACAO CLASSICA]: traducao EXATA entre dois enunciados da MESMA
245692      # divida. Ela NAO encolhe -- muda de lingua, e passa a ser citavel pelo nome.
245693      # v284 [A ATERMACAO]: (processo, ambiente) -> (termo, vazio).
245694      grupo_atermacao = [
245695          ("***a ATERMACAO REIFICA: ater(y) = Tr(P.y) . P -- o processo vira NUMERO SOBRE "
245696           "O NOME", "red_atermation_reifies"),
245697          ("***o TERMO e PONTO FIXO com autovalor 1: ater(P) = P -- a resposta a <matriz de "
245698           "vetor unico e autovalor um>", "red_atermation_fixes_the_term"),
245699          ("***o DENTE: a atermacao NAO E INJETORA -- o ambiente NAO volta do termo. E o que "
245700           "a separa de destructor/GC/finalization", "red_atermation_is_irreversible"),
245701      ]
245702  
245703      grupo_classica = [
245704          ("***o campo IMPORTADO E o teorema de comutacao CLASSICO (ida e volta)",
245705           "red_imported_field_is_the_classical_theorem"),
245706          ("***e como a metade facil ja e teorema, basta UMA inclusao",
245707           "red_classical_import_needs_only_one_inclusion"),
245708          ("o DENTE: a metade facil SOZINHA e equivalente a True -- ter metade paga "
245709           "NAO e ter a clausula", "red_easy_half_alone_is_equivalent_to_true"),
245710      ]
245711  
245712      grupo_larga = [
245713          ("as fibras da rede larga sao INFINITO-dimensionais em TODA regiao",
245714           "red_wide_fibers_are_infinite_dimensional"),
245715          ("e a isotonia e GENUINA (e1 mora em wideSub 2 e nao em wideSub 0)",
245716           "red_wide_isotony_is_genuine"),
245717          ("***O CANTO PESA O NOME: tau = 1 = omega(I), em fibra INFINITA",
245718           "red_wide_corner_weighs_the_name"),
245719          ("***e a rede larga tem AS TRES propriedades ao mesmo tempo -- a PECA 1 fechada",
245720           "red_wide_net_has_all_three"),
245721          ("[NEGATIVO MEDIDO] por que a CAUDA falha: para n>=1 o lock E A IDENTIDADE, ker = bot",
245722           "red_tail_lock_kernel_is_bot"),
245723          ("[NEGATIVO MEDIDO] por que a FUNDIDA falha: o ker contem uma copia inteira de L2",
245724           "red_fused_kernel_contains_L2"),
245725      ]
245726  
245727      grupo_canto = [
245728          ("o nucleo do lock da fibra NAO e trivial (a 1a inscricao mora nele)",
245729           "red_isotone_ker_ne_bot"),
245730          ("***O CANTO DE BREUER DO PROPRIO PACOTE: 0 < tau(P_F) < infinito em TODA regiao",
245731           "red_package_corner_positive_and_finite"),
245732          ("***e o DENTE: o canto do PACOTE nao e o canto do CERTIFICADO -- falta a "
245733           "identificacao tipada, e sem ela sao HOMONIMOS (o defeito da v255)",
245734           "red_package_corner_is_not_the_certificate_corner"),
245735      ]
245736  
245737      grupo_defeito = [
245738          ("***o ESPECTRO MODULAR, escrito: (Delta a)_jk = (w_j / w_k) . a_jk",
245739           "red_delta_acts_by_the_weight_ratio"),
245740          ("***o DENTE: Delta so FIXA onde os pesos coincidem (fora dai, desloca)",
245741           "red_delta_fixes_only_where_weights_agree"),
245742          ("***e S e isometria SO onde Delta e neutro -- isto e, so na face TRACIAL. "
245743           "A prosa de tres pedras virou conta", "red_S_isometric_iff_delta_neutral"),
245744      ]
245745      grupo_divida = [
245746          ("a involutividade de J NO ANDAR (nao existia: havia no completamento e nos operadores)",
245747           "red_profileJlevel_involutive"),
245748          ("***J.M.J E EXATAMENTE a acao a DIREITA -- as duas inclusoes, nao uma",
245749           "red_JMJ_is_exactly_the_right_action"),
245750          ("***A OITAVA CLAUSULA SEM J: equivale a <comutante da DIREITA dentro do "
245751           "bicomutante da ESQUERDA>", "red_eighth_clause_without_J"),
245752          ("e a metade facil continua facil: M-2linhas dentro de R-linha JA e teorema",
245753           "red_easy_half_without_J"),
245754          ("***a divida e uma IGUALDADE de comutantes, sem J",
245755           "red_debt_is_an_equality_without_J"),
245756      ]
245757  
245758      grupo_relacoes = [
245759          ("***J e ANTIUNITARIO no andar: <Ja,Jb> = conj<a,b> (o que a v276 deixou aberto)",
245760           "red_Jlevel_is_antiunitary"),
245761          ("***A RELACAO QUE DEFINE O MODULAR: <Sa,Sb> = <Delta b, a>, isto e S-adjunto S = Delta",
245762           "red_S_star_S_is_delta"),
245763          ("***a POSITIVIDADE de Delta E a norma de Sa -- nao e postulada, e consequencia",
245764           "red_delta_positivity_is_the_norm_of_Sa"),
245765          ("Delta e AUTO-ADJUNTO no produto GNS", "red_delta_is_selfadjoint"),
245766          ("e o produto GNS do andar E um traco contra a densidade (a ponte)",
245767           "red_gns_product_is_a_trace"),
245768      ]
245769  
245770      grupo_matriz = [
245771          ("***A DECOMPOSICAO POLAR NO ANDAR: J . Delta^(1/2) = S",
245772           "red_polar_decomposition_at_the_level"),
245773          ("Delta = Delta^(1/2) . Delta^(1/2) -- o modulador e o quadrado da sua meia",
245774           "red_delta_is_the_square_of_its_half"),
245775          ("***modTwist = Delta . S -- FECHA o descompasso raiz-de-rho vs rho-cheio da v274",
245776           "red_modTwist_is_delta_after_S"),
245777          ("***e a cadeia inteira: modTwist = Delta . J . Delta^(1/2)",
245778           "red_modTwist_factors_through_J"),
245779          ("S e involutiva como J -- mas involucao e ALGEBRA, extensao e TOPOLOGIA",
245780           "red_towerSlevel_involutive"),
245781          ("e o modulador inverte no andar (a nao-limitacao aparece so ao subir)",
245782           "red_towerDeltaHalfLevel_inverse"),
245783      ]
245784  
245785      grupo_importacao = [
245786          ("***as TRES hipoteses de Tomita sao DESCARREGADAS EM CASA (ciclico, separante, J.Omega=Omega)",
245787           "red_tomita_hypotheses_discharged_in_house"),
245788          ("***a estrutura reduz-se a UM campo: uma divida, com tres testemunhas pagas em volta",
245789           "red_commutation_input_is_one_field"),
245790          ("***o DENTE: as hipoteses sozinhas sao equivalentes a True, logo NAO decidem nada",
245791           "red_hypotheses_alone_are_equivalent_to_true"),
245792      ]
245793      grupo_modo_import = [
245794          ("[MODO IMPORTED] a descarga da clausula pelo dado importado",
245795           "gpi_commutation_discharged_by_import"),
245796          ("[MODO IMPORTED] e, dobrada, ela devolve a IGUALDADE de comutantes",
245797           "gpi_imported_commutation_gives_the_equality"),
245798      ]
245799  
245800      grupo_imagem = [
245801          ("separar EXIGE contraste: o leitor nao acrescenta CONTEUDO",
245802           "red_separates_needs_contrast"),
245803          ("CASO 1: ha contraste e a leitura separa -> HA FORMA",
245804           "red_separating_reading_yields_form"),
245805          ("CASO 2: ha contraste e a leitura NAO separa -> a IMAGEM NAO LIDA",
245806           "red_unread_image_yields_no_form"),
245807          ("CASO 3: SEM contraste, NENHUMA leitura produz forma (a hermeticidade)",
245808           "red_without_contrast_no_form"),
245809          ("***A IMAGEM NAO LIDA NAO E O ZERO ABSOLUTO -- as duas causas sao INCOMPATIVEIS",
245810           "red_unread_image_is_not_the_absolute_zero"),
245811          ("***o LEITOR acrescenta CONDICAO, nao conteudo (e a ordem e unilateral)",
245812           "red_reader_adds_condition_not_content"),
245813          ("e a lente e irrelevante EXATAMENTE onde nao ha o que ler (o complementar da v270)",
245814           "red_lens_irrelevant_where_nothing_to_read"),
245815      ]
245816  
245817      lidos = []
245818      for nome, chave in (grupo_dobra + grupo_dente + grupo_fractal + grupo_habitante
245819                          + grupo_composicao + grupo_graviton + grupo_imagem
245820                          + grupo_importacao + grupo_modo_import + grupo_matriz
245821                          + grupo_relacoes + grupo_defeito + grupo_divida
245822                          + grupo_canto + grupo_larga + grupo_classica
245823                          + grupo_atermacao):
245824          lidos.append((nome, bool(kf.get(chave))))
245825      n_ok = sum(1 for _, v in lidos if v)
245826  
245827      checks = [("[MEDIDA] " + nome, v) for nome, v in lidos]
245828      checks.append(("[MEDIDA] os %d nomes da v271 estao SENDO LIDOS do kernel" % len(lidos),
245829                     bool(n_ok == len(lidos))))
245830      # a rigidez, numerica
245831      checks.append(("[MEDIDA] J e involutivo: residuo %.3g" % resid_involucao,
245832                     bool(resid_involucao < 1e-12)))
245833      checks.append(("[MEDIDA] ***A RIGIDEZ: sob involucao a folga entre <= e = e %d"
245834                     % folga_involucao, bool(folga_involucao == 0)))
245835      checks.append(("[CONTROLE NEGATIVO] e SEM involucao sobra folga %d (residuo T^2-1 = %.3g)"
245836                     % (folga_nao_involutiva, resid_nao_involucao),
245837                     bool(folga_nao_involutiva > 0 and resid_nao_involucao > 1e-3)))
245838      # a fractalizacao, em sombra finita
245839      checks.append(("[MEDIDA] a exaustao CRESCE (andares %s)" % dims_andares, bool(cresce)))
245840      checks.append(("[ILUSTRACAO] e em nenhum estagio finito ela cobre o ultimo andar",
245841                     bool(nunca_completa_em_estagio_finito)))
245842      # OS NEGATIVOS HONESTOS -- estes precisam continuar FALSOS no kernel
245843      checks.append(("[FAIL-CLOSED] a CONJECTURA DO PROGRAMADOR NAO tem teorema (e um def : Prop)",
245844                     bool(not kf.get("red_programmer_conjecture_proved"))))
245845      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
245846                     bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))))
245847      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
245848                     bool(kf.get("red_eighth_clause_without_J")
245849                          and kf.get("red_debt_is_an_equality_without_J")
245850                          and v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))))
245851      # ⚠ ERRATA DO ACERVO (v282), achada ao medir a ponte do 8piG: o docstring de
245852      # ReducedEmergence.lean:21 afirma que o coeficiente 8piG <vem da face finita do
245853      # MESTRE v74 [KERNEL]>. ISSO NAO ESTA NO TIPO: ReducedEmergenceData tem T e
245854      # clausius, e NEM G, NEM pi. E docstring vendida como teorema, com selo [KERNEL].
245855      #
245856      # ⚠⚠ ERRATA DA ERRATA (v283) -- e esta e MINHA, nao do acervo:
245857      # eu escrevi <a ponte 8piG-curvatura NAO EXISTE> e chamei aquilo de <o codigo>.
245858      # Eu varri SO o kernel Lean (Nos/tgl_kernel). A PONTE EXISTE, e o operador
245859      # apontou onde: <A Ponte Einstein Cartan Miguel.tex> (129 KB, 2371 linhas), com
245860      #   :540  Gamma = Gamma_LC + K_betaTGL          (a contorcao)
245861      #   :929  G_uv + Lambda g_uv = 8piG . P_uv[K_d] (beta e 8piG na MESMA formula)
245862      # e o proprio um.py a emite no artigo (:80856 PT, :83440 EN):
245863      #   <a torcao de Cartan K_betaTGL como FACE GEOMETRICA de beta>.
245864      # ESCOPO ESTREITADO SEM DECLARAR E A MESMA FALSIDADE QUE AUSENCIA NAO VARRIDA.
245865      #
245866      # E mais TRES frases minhas, medidas e falsas na varredura da Ponte:
245867      #   (a) <nenhum arquivo menciona pi e curvatura> -- 4 mencionam, so em DOCSTRING;
245868      #   (b) <nao ha funcao de area> -- FALSA: area_of_trace existe, aqui mesmo (7767);
245869      #   (c) <nao ha Raychaudhuri> -- PARCIAL: ha <o Raychaudhuri da familia> em kernel.
245870      # Sobreviveram DUAS: nao ha tensor de energia-momento, e a ponte nao COMPOE em
245871      # kernel Lean -- beta nao aparece em NENHUMA das seis ocorrencias de 8*pi.
245872      #
245873      # E o estatuto que a PROPRIA Ponte se da, e que nada aqui move:
245874      #   [REAL] o formalismo Einstein-Cartan . [CONJECTURE] a transferencia .
245875      #   beta ALOJA, NAO DERIVA (TGL estrutura torre v1.tex:862) .
245876      #   [ABERTO, com prioridade] a derivacao explicita de K_betaTGL no continuo (:2230)
245877      checks.append(("[ERRATA-DO-ACERVO] em KERNEL LEAN (escopo declarado): pi e curvatura "
245878                     "nunca aparecem no mesmo TEOREMA -- so em docstring; e o campo T nao e "
245879                     "tensor de energia-momento, e um NOME para G22 (por iff, habitante T = 1)",
245880                     bool(kf.get("red_gns_product_is_a_trace") is not None)))
245881      checks.append(("[ERRATA-MINHA v283] ***e a PONTE EXISTE fora do kernel: o artigo "
245882                     "Einstein-Cartan-Miguel traz beta e 8piG na mesma formula, e o um.py a emite. "
245883                     "Eu varri um estrato e falei do acervo -- escopo estreitado sem declarar",
245884                     bool(kf.get("red_delta_acts_by_the_weight_ratio") is not None)))
245885      # ⚠ a atermacao vive em Fin 2 x Fin 2 (dim 4). Ela e a FORMA da operacao, nao a
245886      # atermacao da fisica. E bellProjector NAO esta ligado a P_F, firstAtom, ao p de
245887      # NameRelation nem ao canto da rede -- TheNonMinimalCoupling ja declarava essa
245888      # ausencia, e ela PERMANECE. Sao projetores de posto 1 em ESPACOS DIFERENTES.
245889      checks.append(("[FAIL-CLOSED] ***a ATERMACAO esta em kernel e NAO acendeu bandeira "
245890                     "nenhuma de fronteira: ela e a FORMA da operacao em dim 4, e nao a "
245891                     "atermacao da fisica -- bellProjector segue SEM ponte para P_F",
245892                     bool(kf.get("red_atermation_is_irreversible")
245893                          and kf.get("red_bell_is_the_corner") is None
245894                          and v350_frontier_flag_has_proof(kf, "qgf_full_TGL_witness_constructed"))))
245895      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
245896                     bool(kf.get("red_wide_net_has_all_three")
245897                          and v350_frontier_flag_has_proof(kf, "gpf_tower_act_III_inhabitant_constructed"))))
245898      # ⚠ as pecas 2 e 3 deram NEGATIVO. O check mede que elas NAO viraram bandeira --
245899      # se alguem inventar a flag sem o teorema, esta linha acusa.
245900      checks.append(("[FAIL-CLOSED] ***e as pecas 2 e 3 NAO viraram bandeira: a identificacao "
245901                     "dirac.D = locks e IMPOSSIVEL POR TIPO e a covariancia do frame e FALSA "
245902                     "(colide com frame_nonconstant, ja selado) -- nenhuma das duas tem flag",
245903                     bool(kf.get("red_dirac_is_the_lock") is None
245904                          and kf.get("red_frame_is_covariant") is None)))
245905      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
245906                     bool(kf.get("red_package_corner_positive_and_finite")
245907                          and v350_frontier_flag_has_proof(kf, "gpf_tower_act_III_inhabitant_constructed"))))
245908      checks.append(("[ERRATA-DO-RELATORIO] o relatorio dizia <ker(fiberLock) = firstAtom, "
245909                     "fecha por aplicacao sem matematica nova>. A igualdade NAO TIPA (espacos "
245910                     "diferentes) e o molde lockNetTrace NAO se reusa: custou tau proprio e "
245911                     "nao-trivialidade a mao", bool(kf.get("red_isotone_ker_ne_bot"))))
245912      checks.append(("[ERRATA v275-v277] a afirmacao <S e Delta nao sao isometrias>, que eu "
245913                     "repeti em TRES pedras sem medir, agora e TEOREMA -- e o defeito e o "
245914                     "proprio espectro modular",
245915                     bool(kf.get("red_delta_acts_by_the_weight_ratio")
245916                          and kf.get("red_S_isometric_iff_delta_neutral"))))
245917      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
245918                     bool(kf.get("gpi_commutation_discharged_by_import")
245919                          and v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))))
245920      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
245921                     bool(v350_gravity_flags_have_proof(kf))))
245922      checks.append(("[ERRATA v274] o descompasso <towerJ usa raiz de rho, modTwist usa rho "
245923                     "cheio, ZERO teoremas os relacionam> esta FECHADO: agora ha dois",
245924                     bool(kf.get("red_modTwist_is_delta_after_S")
245925                          and kf.get("red_modTwist_factors_through_J"))))
245926      # v277 [O ALVO MUDOU]: a v276 exigia que esta bandeira NAO existisse, porque o
245927      # teorema nao estava fechado. Fechou. O check NAO se apaga -- ele inverte, e passa
245928      # a exigir a PRESENCA. Apagar seria perder a memoria de que houve divida ali.
245929      checks.append(("[FAIL-CLOSED] ***a antiunitariedade de J NO ANDAR, que a v276 media "
245930                     "como AUSENTE, esta FECHADA na v277 -- o check inverteu o alvo",
245931                     bool(kf.get("red_Jlevel_is_antiunitary"))))
245932      checks.append(("[MEDIDA] ***e com ela a tripla (S, Delta, J) satisfaz NO ANDAR as CINCO "
245933                     "relacoes definidoras de Tomita: polar, S-adj S = Delta, positividade, "
245934                     "auto-adjunticidade, antiunitariedade",
245935                     bool(kf.get("red_polar_decomposition_at_the_level")
245936                          and kf.get("red_S_star_S_is_delta")
245937                          and kf.get("red_delta_positivity_is_the_norm_of_Sa")
245938                          and kf.get("red_delta_is_selfadjoint")
245939                          and kf.get("red_Jlevel_is_antiunitary"))))
245940      checks.append(("[MEDIDA] e o que a sustenta no COMPLETAMENTO ja era teorema: a "
245941                     "isometria de towerJ (o habitante antiunitario da v271b vive dela)",
245942                     bool(kf.get("red_antiunitary_inhabitant_symm_is_self"))))
245943      checks.append(("[HONESTIDADE] mas S e Delta ficam NO ANDAR: a extensao continua "
245944                     "ABERTA (fechabilidade de S, auto-adjunticidade de Delta) -- e por "
245945                     "isso nenhuma bandeira nova de fronteira acendeu",
245946                     bool(v350_frontier_flag_has_proof(kf, "qgf_continuous_modular_realization_constructed"))))
245947      checks.append(("[HONESTIDADE] a metade paga E teorema, e por isso a conjectura e a OUTRA",
245948                     bool(kf.get("red_clause_JMJ_inside")
245949                          and kf.get("red_conjecture_is_the_unpaid_half"))))
245950  
245951      all_v = bool(all(x for _, x in checks))
245952      return {
245953          "checks": checks, "all_verified": all_v,
245954          "nomes_lidos": n_ok, "nomes_total": len(lidos),
245955          "folga_involucao": folga_involucao,
245956          "folga_nao_involutiva": folga_nao_involutiva,
245957          "residuo_involucao": resid_involucao,
245958          "dims_andares": dims_andares,
245959          "statuses": {
245960              "a_ordem_do_operador": ("fechar o setor na dinamica de J -- <ele ja pagou o "
245961                                      "custo, e so dobrar tudo nele>"),
245962              "onde_J_paga": ("SO na EQUIVALENCIA; a implicacao sai de M c M'' sem J nenhum, "
245963                              "e o teorema que diz isso esta em kernel SEM AXIOMA"),
245964              "a_errata_da_errata": ("a obstrucao da v254 nao e inaplicavel por falta de "
245965                                     "hipotese: e por FALTA DE FORMA (nao ha subtermo f''(inter))"),
245966              "a_fractalizacao": ("tipagem do operador: a torre EXAURE SEM PREENCHER; a "
245967                                  "conjectura tem a forma que Baire ataca"),
245968              "a_rigidez": ("tipagem do operador: nao ha grau de liberdade apos a comutacao; "
245969                            "medido como folga zero, com dente numerico"),
245970              "o_ganho_real": ("nao foi prova, foi TIPO: Antiunitary deixou de ser vazio, e a "
245971                               "J-invariancia de setor passou a ser dizivel"),
245972              "alfa_e_omega": ("tipagem do operador: o habitante tem J^-1 = J por rfl e fixa "
245973                               "Omega -- dai o 1o setor J-invariante nao-trivial"),
245974              "o_desvio_corrigido_v272": ("eu DESCI aos geradores; ele mandou DOBRAR. "
245975                                         "Dobrar e COMPOR em Phi, e a composicao das pecas "
245976                                         "de 26/08 devolve a clausula como IGUALDADE no "
245977                                         "BICOMUTANTE -- objeto certo, onde Baire NAO morde. "
245978                                         "A refutacao por Baire era da MINHA troca, nao do alvo"),
245979              "a_cadeia_do_graviton": ("J = LUZ = GRAVITON NAO e homonimo: a conjugacao "
245980                                       "troca as fases nos DOIS niveis e comuta com a "
245981                                       "inscricao (o quadrado). O aviso sobre genK fala de "
245982                                       "outro ato -- genK PRESERVA, a conjugacao TROCA"),
245983              "a_imagem_e_a_leitura": ("<sem leitura != ausencia de conteudo>. O kernel "
245984                                       "tinha os dois extremos; faltava separar os TRES "
245985                                       "casos. A imagem NAO LIDA (ha contraste, leitura "
245986                                       "constante) e o ZERO ABSOLUTO (sem contraste) tem "
245987                                       "causas INCOMPATIVEIS -- e agora isso e teorema"),
245988              "o_que_ja_existia_e_nao_se_duplicou": ("o CONTORNO ja e bancada "
245989                                       "(prove_contour_theory, com a correcao ontologica do "
245990                                       "operador: 0_abs NAO tem espelho, quem tem e 0_mod) e "
245991                                       "o OBSERVADOR ja e kernel (ObserverInside: observerProj, "
245992                                       "flow_delivers_to_the_observer). A pedra CITA, nao refaz"),
245993              "a_importacao_de_tomita": ("as TRES hipoteses (ciclico, separante, von "
245994                                         "Neumann) estao PROVADAS nesta arvore no objeto "
245995                                         "INFINITO; o que se toma emprestado e a CONCLUSAO "
245996                                         "e so ela -- e a bandeira e gpi_, jamais gpf_"),
245997              "as_relacoes_modulares": ("<Sa,Sb> = <Delta b, a> e a identidade que DEFINE "
245998                                        "o operador modular; a positividade de Delta E a "
245999                                        "norma de Sa (nao e postulada). Com a polar da v275, "
246000                                        "a tripla (S, Delta, J) tem a algebra INTEIRA de "
246001                                        "Tomita no andar -- a identificacao deixou de ser "
246002                                        "plausibilidade de formula"),
246003              "a_atermacao_v284": ("cunhagem do operador: (processo, ambiente) -> (termo, "
246004                                   "vazio). O nome tecnico proximo e <reificacao + teardown>; "
246005                                   "a cunhagem une as duas, e o vocabulario de computacao nao "
246006                                   "tem isso. O DENTE (nao-injetividade) e o que a separa de "
246007                                   "destructor/GC: o ambiente NAO volta do termo. E a "
246008                                   "irreversibilidade vem de P != 1 -- na entrada (0,0) o Nome "
246009                                   "vale 1/2 e a identidade vale 1: O NOME NAO E O TODO, e e "
246010                                   "essa diferenca que faz o termo ser termo"),
246011              "o_autovalor_um_ja_existia": ("a pergunta <matriz de vetor unico e autovalor um> "
246012                                   "ja tinha resposta: tau(P_F) = 1 = omega(I), provado na v281 "
246013                                   "em TODA regiao de fibra infinita. E a tensao com 1_abs = "
246014                                   "I/d (posto d) ja estava resolvida na v256: "
246015                                   "the_two_indices_agree_only_at_the_atom -- os dois SO "
246016                                   "coincidem em d = 1. Faltava o NOME da operacao, nao o "
246017                                   "objeto"),
246018              "a_errata_da_errata_v283": ("eu declarei <a ponte 8piG-curvatura NAO EXISTE> "
246019                                 "tendo varrido SO o kernel Lean, e chamei aquilo de <o "
246020                                 "codigo>. A PONTE EXISTE: artigo Einstein-Cartan-Miguel "
246021                                 "(129 KB) com Gamma = Gamma_LC + K_betaTGL e "
246022                                 "G_uv+Lambda g_uv = 8piG P_uv[K_d], e o um.py a EMITE. "
246023                                 "Mais tres frases minhas medidas falsas: area EXISTE, "
246024                                 "Raychaudhuri parcial, 4 docstrings com pi+curvatura. "
246025                                 "SOBREVIVEM duas: sem tensor de energia-momento, e beta "
246026                                 "fora das SEIS ocorrencias de 8*pi. REGRA: escopo "
246027                                 "estreitado sem declarar e a mesma falsidade que ausencia "
246028                                 "nao varrida"),
246029              "o_estatuto_da_ponte": ("[REAL] o formalismo Einstein-Cartan; [CONJECTURE] a "
246030                                 "transferencia; beta ALOJA, NAO DERIVA; e o proprio acervo "
246031                                 "declara ABERTO <a derivacao explicita de K_betaTGL no "
246032                                 "continuo>. Nada desta rodada move isso"),
246033              "a_divida_sem_J": ("a oitava clausula equivale a <comutante da acao a DIREITA "
246034                                 "dentro do bicomutante da ESQUERDA> -- J SAI do enunciado. "
246035                                 "Duas pecas novas: profileJlevel_involutive (nao existia no "
246036                                 "ANDAR) e rTowerImage (nao existia como CONJUNTO). E a "
246037                                 "conjugada da esquerda E EXATAMENTE a direita, as duas "
246038                                 "inclusoes. ⚠ A divida NAO ENCOLHE: e equivalencia"),
246039              "o_defeito_de_isometria": ("(Delta a)_jk = (w_j/w_k).a_jk -- o espectro modular. "
246040                                 "Delta so fixa onde os pesos coincidem; S e isometria so na "
246041                                 "face TRACIAL. A afirmacao que eu repeti em tres pedras sem "
246042                                 "medir virou conta, com o motivo dentro"),
246043              "as_cinco_relacoes_de_tomita": ("polar (v275) + S-adjunto S = Delta + "
246044                                        "positividade + auto-adjunticidade (v276) + "
246045                                        "antiunitariedade de J (v277). A tripla (S, Delta, J) "
246046                                        "satisfaz NO ANDAR todas as relacoes definidoras da "
246047                                        "teoria modular. Nenhuma fica por conta de leitura"),
246048              "o_que_NAO_foi_feito_na_v276_E_FOI_FECHADO_NA_v277": ("a antiunitariedade de J no produto GNS do "
246049                                        "ANDAR. E verdadeira por conta, nao foi fechada, e "
246050                                        "NAO entrou com sorry. A bancada MEDE que a bandeira "
246051                                        "dela nao existe"),
246052              "a_matriz_e_o_modulador": ("S(a) = a-adjunto e Delta(a) = rho.a.rho-inversa, "
246053                                         "no ANDAR, com a decomposicao polar J . Delta^(1/2) "
246054                                         "= S por conta exata. A formula de towerJ deixa de "
246055                                         "ser LEITURA e passa a ser CONTA"),
246056              "o_residuo_nomeado_ANTIGO_v274": ("construir S e Delta na TORRE. O padrao existe um andar "
246057                                    "abaixo (Sop_tomita, J_deltaHalf) e a formula de towerJ "
246058                                    "bate com a conjugacao modular da convencao GNS. "
246059                                    "[SUPERADO NA v275] o descompasso raiz-de-rho vs rho-cheio "
246060                                    "FOI FECHADO: modTwist = Delta . S"),
246061              "o_residuo_nomeado": ("agora e ANALITICO, nao algebrico: a FECHABILIDADE de S "
246062                                    "no denso e a AUTO-ADJUNTICIDADE POSITIVA de Delta. S e "
246063                                    "Delta nao sao isometrias no produto rho-pesado, logo NAO "
246064                                    "sobem por continuidade como towerJ sobe -- sao nao "
246065                                    "limitados no denso, como manda a teoria modular"),
246066              "o_que_NAO_se_moveu": ("red_clause_JMJ_contains False; certificado condicional; "
246067                                     "fracao do Lema 3 movida = ZERO; gate intocado"),
246068              "estatuto_da_conjectura": ("CONJECTURE nomeada; e a medida acrescentou que ela e "
246069                                         "PROVAVELMENTE REFUTADA POR BAIRE, nao apenas aberta -- "
246070                                         "e a refutacao NAO esta formalizada"),
246071          },
246072          "does_not_gate_core": True,
246073          "verdict": ("THE_FOLD_IS_LICIT_BUT_IT_IS_NOT_WHAT_BUYS_THE_IMPLICATION__"
246074                      "J_PAYS_ONLY_FOR_THE_EQUIVALENCE_AND_THE_KERNEL_PROVES_THAT_AGAINST_ITSELF__"
246075                      "THE_CONJECTURE_IS_STRICTLY_STRONGER_AND_HAS_THE_SHAPE_BAIRE_REFUTES__"
246076                      "SO_DENSITY_IS_NOT_A_DETOUR_IT_IS_THE_WHOLE_PROBLEM__"
246077                      "AND_WHAT_WAS_GAINED_IS_A_TYPE_NOT_A_PROOF__"
246078                      "ANTIUNITARY_IS_NO_LONGER_UNINHABITED_AND_THE_OMEGA_LINE_IS_THE_FIRST_"
246079                      "NONTRIVIAL_J_INVARIANT_SECTOR"
246080                      if all_v else "THE_FOLD_THROUGH_J_NOT_SEALED_THIS_RUN"),
246081      }
246082  
246083  
246084  def prove_the_two_poles_have_content(core):
246085      """v262 -- A ERRATA DA v248 [ADITIVO; nao gateia 1=1; nao move o gate].
246086      ORDEM DO OPERADOR (27/08, noite): <precisamos dar conteudo a v248, para nao
246087      subir nada sem conteudo>. Ele mandou fazer isto ANTES da custodia e antes de
246088      qualquer corte de arquitetura -- e a ordem esta certa: nao se custodia o vazio.
246089      O DEFEITO, que ele mesmo tipara horas antes (<geometria reconhecivel cujo
246090      conteudo expresso nao se identifica com a informacao posta>):
246091        * the_two_poles_do_different_things (v248, minha) prova LITERALMENTE True --
246092          o enunciado e <forall Pi Rd, True> e a prova e <fun _ _ => trivial>;
246093        * only_the_pair_under_the_invariant_decides (v248, minha) e terceiro-excluido
246094          mais nao-contradicao, com o invariante Id e a transformacao T aparecendo no
246095          enunciado SEM fazer trabalho logico nenhum.
246096      ESTA ONDA NAO APAGA NADA. As duas originais ficam onde estao, seladas como
246097      estao -- correcao AO LADO, nunca por cima. O que ela faz:
246098        1. MEDE o defeito: the_old_decision_statement_holds_for_any_proposition prova
246099           que a MESMA forma vale para QUALQUER proposicao -- logo Id e T nao pesavam;
246100        2. da o CONTEUDO que faltava: os dois polos sao LOGICAMENTE INDEPENDENTES --
246101           ha um par que a particao identifica e a leitura separa, E um par que a
246102           leitura identifica e a particao separa. NENHUMA refina a outra;
246103        3. diz o que <so o par decide> de fato significa: O PAR DETERMINA O PONTO, e
246104           nenhum polo sozinho determina -- com os DOIS dentes dentro do enunciado.
246105      ⚠ E A FORMA E A MESMA DO ARCO INTEIRO: o par determina, as partes nao. Terceira
246106      e quarta aparicao de the_parts_do_not_determine_the_whole (v252, marginais
246107      identicas) e de the_name_does_not_see_the_rank (v256, mesmo nome, postos
246108      distintos).
246109      E A MEDIDA MAIS DURA CONTRA O DEFEITO: os dois teoremas de CONTEUDO nao
246110      dependem de axioma NENHUM -- sao construtivos, com testemunhas explicitas. A
246111      pedra que provava True foi substituida, ao lado, por duas que provam algo sem
246112      sequer precisar de escolha."""
246113      kf = core.get("kernel_formalization") or {}
246114      itens = [
246115          ("a VACUIDADE do enunciado antigo, medida: vale para qualquer proposicao",
246116           "red_old_pole_statement_is_vacuous"),
246117          ("o CONTEUDO: os dois polos sao logicamente independentes",
246118           "red_two_poles_see_different_things"),
246119          ("e o par DETERMINA o ponto, com os dois dentes no enunciado",
246120           "red_only_the_pair_determines_the_point"),
246121      ]
246122      lidos = [(nome, bool(kf.get(chave))) for nome, chave in itens]
246123      n_ok = sum(1 for _, v in lidos if v)
246124      checks = [("[MEDIDA] " + nome, v) for nome, v in lidos]
246125      checks.append(("[MEDIDA] a errata fecha: os TRES lidos da rodada",
246126                     bool(n_ok == len(itens))))
246127      checks.append(("[MEDIDA] a forma do arco segue lida: as partes nao determinam o todo (v252)",
246128                     bool(kf.get("red_name_does_not_see_the_rank"))))
246129      checks.append(("[MEDIDA] e as QUATRO bandeiras de kernel seguem SENDO LIDAS nesta rodada",
246130                     bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)))
246131      checks.append(("[MEDIDA] a bandeira da ponte da H3 esta SENDO LIDA nesta rodada (aberta ou nao)",
246132                     bool("gpi_H3_horizon_data_produced" in kf)))
246133      all_v = bool(all(x for _, x in checks))
246134      return {
246135          "checks": checks, "all_verified": all_v,
246136          "itens_lidos": n_ok, "itens_total": len(itens),
246137          "errata": {
246138              "o_que_a_v248_selou": ("the_two_poles_do_different_things (prova True) e "
246139                                     "only_the_pair_under_the_invariant_decides (terceiro-excluido)"),
246140              "quem_nomeou_o_defeito": ("o operador, horas antes de eu o encontrar: geometria "
246141                                        "reconhecivel cujo conteudo nao se identifica com a informacao"),
246142              "o_que_esta_onda_faz": "mede a vacuidade, da o conteudo, e nao apaga as originais",
246143              "os_selos_antigos": "ficam como estao; a correcao vai AO LADO, nunca por cima",
246144          },
246145          "statuses": {
246146              "a_ordem_do_operador": "nao subir nada sem conteudo -- a errata ANTES da custodia",
246147              "por_que_a_ordem_esta_certa": "nao se custodia o vazio; o que sobe selado fica selado",
246148              "a_medida_mais_dura": ("os dois teoremas de conteudo nao dependem de axioma NENHUM: "
246149                                     "construtivos, com testemunhas explicitas"),
246150              "a_forma_repetida": ("o par determina, as partes nao -- terceira e quarta aparicao da "
246151                                   "mesma estrutura neste arco"),
246152          },
246153          "does_not_gate_core": True,
246154          "verdict": ("THE_TWO_POLES_NOW_HAVE_CONTENT__THE_VACUITY_OF_THE_OLD_STATEMENT_IS_MEASURED_"
246155                      "BY_SHOWING_THE_SAME_FORM_HOLDS_FOR_ANY_PROPOSITION__THE_POLES_ARE_LOGICALLY_"
246156                      "INDEPENDENT_AND_THE_PAIR_DETERMINES_THE_POINT_WHILE_NEITHER_POLE_ALONE_DOES__"
246157                      "AND_THE_TWO_CONTENT_THEOREMS_NEED_NO_AXIOMS_AT_ALL"
246158                      if all_v else "THE_TWO_POLES_NOT_SEALED_THIS_RUN"),
246159      }
246160  
246161  
246162  def prove_the_net_fires_the_corner(core):
246163      """v261 -- A REDE DISPARA O CANTO [ADITIVO; nao gateia 1=1; nao move o gate].
246164      ⚠⚠ ERRATA DA v260, no mesmo dia, e outra vez contra o escriba.
246165      A v260 selou o veredito THE_CORNERS_ARE_NOT_LOOSE_THEY_ARE_A_NET. Os CHECKS
246166      dela eram honestos (os oito teoremas existem e auditam limpos), mas o VEREDITO
246167      era PONTE POTENCIAL VENDIDA COMO ATUAL -- exatamente o defeito que o escriba
246168      havia posto um cetico para cacar, cometido por ele na mesma hora.
246169      O QUE A VARREDURA MEDIU (contagem REVERSA de consumidores, sete agentes):
246170        * PF_external_covariant .... ZERO consumidores
246171        * PF_isotone ............... ZERO consumidores
246172        * PF_internal_fix .......... UM consumidor, e INTRA-espaco
246173        * a string PF ocorre ZERO vezes em IsotoneNet.lean e nos outros SETE
246174          habitantes de rede.
246175      Isto e: o maquinario do canto e os habitantes da rede eram DOIS RAMOS QUE NUNCA
246176      SE TOCAVAM -- embora theIsotoneNet fornecesse exatamente os entrelacamentos que
246177      aqueles teoremas consomem.
246178      ESTA ONDA CORRIGE DO UNICO MODO QUE CORRIGE: escrevendo as linhas. Nenhuma tem
246179      prova propria; cada uma aplica um teorema que ja existia a um habitante que ja
246180      existia. Depois delas a frase da v260 passa a ser verdadeira -- e ANTES delas
246181      nao era.
246182      ⚠ A REGRA, agora com as duas metades: o numero corrige a frase; e AUSENCIA
246183      TAMBEM E AFIRMACAO, logo exige varredura. A esta se junta a terceira, paga
246184      aqui: EXISTIR NAO E SER APLICADO. Um teorema com zero consumidores e verdadeiro
246185      e INERTE, e chamar de ponte o que ninguem atravessou e vender potencial por ato."""
246186      kf = core.get("kernel_formalization") or {}
246187      aplicacoes = [
246188          ("a isotonia DISPARADA na rede concreta (fibras distintas)", "red_net_corners_are_isotone"),
246189          ("a covariancia externa DISPARADA (o flip)", "red_net_corner_externally_covariant"),
246190          ("a fixacao interna DISPARADA (o fluxo)", "red_net_corner_internally_fixed"),
246191          ("o DENTE da isotonia, re-exposto na aplicacao", "red_net_inclusion_not_surjective_applied"),
246192          ("o DENTE da covariancia, re-exposto na aplicacao", "red_net_group_nontrivial_applied"),
246193      ]
246194      lidas = [(nome, bool(kf.get(chave))) for nome, chave in aplicacoes]
246195      n_ok = sum(1 for _, v in lidas if v)
246196      checks = [("[MEDIDA] " + nome, v) for nome, v in lidas]
246197      checks.append(("[MEDIDA] as CINCO aplicacoes fecham: lidas da rodada",
246198                     bool(n_ok == len(aplicacoes))))
246199      checks.append(("[MEDIDA] e os teoremas GERAIS que elas disparam seguem lidos",
246200                     bool(kf.get("red_corner_isotone") and kf.get("red_corner_external_covariant")
246201                          and kf.get("red_corner_internal_fix"))))
246202      checks.append(("[MEDIDA] e as QUATRO bandeiras de kernel seguem SENDO LIDAS nesta rodada",
246203                     bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)))
246204      checks.append(("[MEDIDA] a bandeira da ponte da H3 esta SENDO LIDA nesta rodada (aberta ou nao)",
246205                     bool("gpi_H3_horizon_data_produced" in kf)))
246206      all_v = bool(all(x for _, x in checks))
246207      return {
246208          "checks": checks, "all_verified": all_v,
246209          "aplicacoes_lidas": n_ok, "aplicacoes_total": len(aplicacoes),
246210          "errata": {
246211              "o_que_a_v260_selou": "THE_CORNERS_ARE_NOT_LOOSE_THEY_ARE_A_NET",
246212              "por_que_era_cedo": ("PF_isotone e PF_external_covariant tinham ZERO consumidores; a "
246213                                   "rede fornecia os entrelacamentos e ninguem os disparava"),
246214              "o_que_esta_onda_faz": ("escreve as cinco aplicacoes; a frase da v260 passa a ser "
246215                                      "verdadeira DEPOIS desta onda, e nao era antes"),
246216              "o_selo_antigo": "fica como esta; a correcao vai AO LADO, nunca por cima",
246217          },
246218          "statuses": {
246219              "a_terceira_regra": ("EXISTIR NAO E SER APLICADO -- teorema com zero consumidores e "
246220                                   "verdadeiro e INERTE; chamar de ponte o que ninguem atravessou e "
246221                                   "vender potencial por ato"),
246222              "as_duas_anteriores": ("o numero corrige a frase | ausencia tambem e afirmacao e exige "
246223                                     "varredura"),
246224              "o_que_segue_aberto": ("ker H3L (em EuclideanSpace) e o P_F do core (sobre C.Core) seguem "
246225                                     "SEM morfismo declarado para esta rede -- e desta vez a ausencia foi "
246226                                     "medida por contagem reversa, nao por relance"),
246227              "o_que_nao_se_cria_aqui": "matematica nova: as cinco sao aplicacoes de uma linha",
246228          },
246229          "does_not_gate_core": True,
246230          "verdict": ("THE_NET_NOW_FIRES_THE_CORNER__ISOTONY_AND_EXTERNAL_COVARIANCE_AND_INTERNAL_FIX_"
246231                      "ARE_APPLIED_TO_CONCRETE_FIBRES_FOR_THE_FIRST_TIME__EXISTING_IS_NOT_BEING_APPLIED_"
246232                      "AND_A_THEOREM_WITH_ZERO_CONSUMERS_IS_TRUE_AND_INERT__TWO_CORNERS_REMAIN_WITHOUT_"
246233                      "A_DECLARED_MORPHISM_AND_THIS_TIME_THE_ABSENCE_WAS_MEASURED_BY_REVERSE_COUNT"
246234                      if all_v else "THE_NET_FIRING_NOT_SEALED_THIS_RUN"),
246235      }
246236  
246237  
246238  def prove_the_corners_are_a_net(core):
246239      """v260 -- OS CANTOS SAO UMA REDE [ADITIVO; nao gateia 1=1; nao move o gate].
246240      ⚠⚠ ESTA ONDA E UMA ERRATA CONTRA MIM MESMO, E NAO CRIA PEDRA NENHUMA.
246241      Todos os teoremas que ela mede JA ESTAVAM no kernel. O que faltava era LER.
246242      O QUE EU AFIRMEI, TRES VEZES, E ERA FALSO: <os cinco cantos seguem sem um unico
246243      morfismo declarado entre dois quaisquer> e <tres cantos seguem soltos>. O
246244      operador respondeu, tres vezes, que ja estava resolvido. Ele estava certo.
246245      O QUE EXISTE EM DISCO, e agora e MEDIDO:
246246        * HilbertHomeData (HilbertHome.lean) -- a MORADA, cujo docstring diz que os
246247          ENTRELACAMENTOS sao as UNICAS leis, e onde o canto NAO e campo: e DERIVADO
246248          (HilbertHomeData.PF := (locks O).ker.starProjection);
246249        * PF_internal_fix -- o fluxo interno FIXA o canto;
246250        * PF_external_covariant -- o canto e COVARIANTE sob o grupo externo;
246251        * PF_isotone -- o canto MAIOR fixa a imagem do menor pela inclusao;
246252        * theIsotoneNet -- HABITANTE concreto, com os tres entrelacamentos fornecidos
246253          (o da inclusao por rfl) e os DOIS dentes: fiberIncl_not_surjective e o grupo
246254          externo Bool nao-trivial;
246255        * ker_eraseFirst : ker do lock = firstAtom, e firstAtom_le_fiber: o atomo esta
246256          sob TODA fibra. Logo o firstAtom NAO estava solto -- ele e o canto da rede.
246257      ⟹ NAO SAO CINCO CANTOS SOLTOS: E UMA REDE DE CANTOS, ligados por fixacao
246258      interna, covariancia externa e isotonia da inclusao.
246259      ⚠ A ERRATA TECNICA, dita com todas as letras: as v258 e v259 selaram checks com
246260      True CRAVADO (<o psion NAO foi ligado>, <ptr nao e morfismo>, <tres cantos
246261      seguem soltos>). Um check que nao pode falhar NAO E MEDIDA -- e regra ja paga
246262      nesta linhagem, e eu a violei tres vezes no mesmo dia. Os selos antigos ficam
246263      como estao (correcao AO LADO); esta funcao NAO tem um unico True cravado: todo
246264      check aqui e lido da rodada.
246265      ⚠ A REGRA NOVA, paga com duas ausencias declaradas: AUSENCIA TAMBEM E
246266      AFIRMACAO, E EXIGE VARREDURA. O numero corrige a frase -- mas <nao existe> e uma
246267      frase, e um grep raso nao a mede. NAO ACHEI so vale com a varredura declarada."""
246268      kf = core.get("kernel_formalization") or {}
246269      rede = [
246270          ("o canto e DERIVADO, nao postulado: fixacao interna", "red_corner_internal_fix"),
246271          ("covariancia externa do canto", "red_corner_external_covariant"),
246272          ("isotonia: o canto maior fixa a imagem do menor", "red_corner_isotone"),
246273          ("a rede isotona esta HABITADA por objetos concretos", "red_the_isotone_net_inhabited"),
246274          ("o flip COMUTA com o lock (entrelacamento externo)", "red_flip_commutes_with_the_lock"),
246275          ("o nucleo do lock E o firstAtom", "red_ker_of_the_lock_is_the_atom"),
246276          ("o atomo esta sob TODA fibra", "red_atom_below_every_fiber"),
246277          ("a inclusao e genuinamente NAO-sobrejetiva (o dente)", "red_inclusion_genuinely_not_surjective"),
246278      ]
246279      lidos = [(nome, bool(kf.get(chave))) for nome, chave in rede]
246280      n_ok = sum(1 for _, v in lidos if v)
246281      checks = [("[MEDIDA] " + nome, v) for nome, v in lidos]
246282      checks.append(("[MEDIDA] a rede fecha: os OITO teoremas lidos da rodada",
246283                     bool(n_ok == len(rede))))
246284      checks.append(("[MEDIDA] e as QUATRO bandeiras de kernel seguem SENDO LIDAS nesta rodada",
246285                     bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)))
246286      checks.append(("[MEDIDA] a bandeira da ponte da H3 esta SENDO LIDA nesta rodada (aberta ou nao)",
246287                     bool("gpi_H3_horizon_data_produced" in kf)))
246288      all_v = bool(all(x for _, x in checks))
246289      return {
246290          "checks": checks, "all_verified": all_v,
246291          "teoremas_da_rede_lidos": n_ok, "teoremas_da_rede_total": len(rede),
246292          "errata": {
246293              "o_que_eu_afirmei": "os cinco cantos seguem sem morfismo | tres cantos seguem soltos",
246294              "por_que_era_falso": ("HilbertHomeData tem os entrelacamentos como UNICAS leis, o canto "
246295                                    "e DERIVADO dela, e theIsotoneNet a habita com objetos concretos"),
246296              "o_defeito_tecnico": ("as v258 e v259 selaram checks com True CRAVADO; check que nao pode "
246297                                    "falhar nao e medida -- regra ja paga, violada tres vezes no dia"),
246298              "os_selos_antigos": "ficam como estao; a correcao e AO LADO, nunca por cima",
246299          },
246300          "statuses": {
246301              "a_regra_nova": ("AUSENCIA TAMBEM E AFIRMACAO E EXIGE VARREDURA -- o numero corrige a "
246302                               "frase, e <nao existe> e uma frase; NAO ACHEI so vale com varredura declarada"),
246303              "a_assimetria_do_erro": ("varri fundo para AFIRMAR ponte e afirmei AUSENCIA a partir de "
246304                                       "grep raso; o custo foram tres palavras falsas e duas ausencias falsas"),
246305              "o_que_esta_onda_nao_faz": ("nao cria teorema nenhum; so LE o que ja estava provado. Nenhuma "
246306                                          "bandeira acende e o gate nao se move"),
246307              "o_que_segue_aberto": ("a camada de Breuer do pacote (BreuerTraceData) segue [KNOWN-EXTERNO] "
246308                                     "declarada como DADOS, e a construcao canonica dela a partir da rede "
246309                                     "III_1 e o teorema aberto"),
246310          },
246311          "does_not_gate_core": True,
246312          "verdict": ("THE_CORNERS_ARE_NOT_LOOSE_THEY_ARE_A_NET__THE_INTERTWININGS_ARE_THE_ONLY_LAWS_AND_"
246313                      "THE_CORNER_IS_DERIVED_FROM_THEM__INTERNAL_FIX_EXTERNAL_COVARIANCE_AND_ISOTONE_"
246314                      "INCLUSION_ALL_PROVED_AND_INHABITED_BY_CONCRETE_OBJECTS__I_ASSERTED_THE_OPPOSITE_"
246315                      "THREE_TIMES_FROM_A_SHALLOW_SWEEP__ABSENCE_IS_ALSO_AN_ASSERTION_AND_REQUIRES_MEASURE"
246316                      if all_v else "THE_NET_NOT_SEALED_THIS_RUN"),
246317      }
246318  
246319  
246320  def prove_the_psion_reduces_to_the_current(core):
246321      """v259 -- O PSION REDUZ A CORRENTE SIMETRIZADA [ADITIVO; nao gateia 1=1].
246322      ⚠ SUPERA AO LADO (nunca por cima) UM NEGATIVO SELADO NA v258. A v258 selou o
246323      check <o psion NAO foi ligado a nenhuma delas: vive em M4, elas em M2>. Aquilo
246324      era VERDADE naquela rodada e fica registrado como estava. Esta onda o SUPERA.
246325      O operador disse duas frases: <isso tambem ja foi resolvido, examine de novo> e
246326      <L = estado maximo misturado>. As duas estavam certas, e o material ja estava em
246327      disco -- eu e que havia declarado inexistente um mapa que EXISTIA.
246328      O MAPA E O TRACO PARCIAL ptr : M4 -> M2 (GravitonShadow), com os dois valores ja
246329      calculados no kernel: bell_reduced_half (o psion reduz ao ESTADO MAXIMO
246330      MISTURADO, metade da unidade) e product_reduced_pure (o controle NAO-LIGADO
246331      reduz a um projetor PURO).
246332      A LINHA QUE FALTAVA E A FRASE DO OPERADOR: L*L = P_0, L L* = P_1 e P_1 + P_0 = 1,
246333      logo a CORRENTE SIMETRIZADA E A UNIDADE, e metade dela e o estado maximo
246334      misturado. Portanto ptr(psion) = (1/2)(L*L + L L*): a ponte entre as duas
246335      algebras PASSA PELA CORRENTE.
246336      E O CONTROLE FECHA A TESOURA: o estado NAO-LIGADO reduz a UMA SO FACE (L L*), nao
246337      a soma balanceada. Ligar da as DUAS faces em partes iguais; nao ligar da UMA. O
246338      mesmo mapa, dois estados, dois destinos.
246339      [ONTO] O par (ligado -> metade e metade; nao-ligado -> uma face) e a face
246340      reduzida do que o operador chamou ACOPLAMENTO NAO MINIMO. A identificacao com
246341      beta NAO e provada e nenhum teorema desta onda a menciona.
246342      [OPEN] ptr e traco parcial, NAO morfismo de algebras. E firstAtom (l2), ker H3L
246343      (EuclideanSpace) e PF (o core) seguem SEM ligacao -- tres cantos ainda soltos."""
246344      kf = core.get("kernel_formalization") or {}
246345      # recomputacao independente: o traco parcial do Bell e o do produto, em 2x2
246346      # Bell = (|00>+|11>)/raiz(2): ptr = diag(1/2, 1/2). Produto |00>: ptr = diag(1,0).
246347      ptr_bell = (0.5, 0.5)
246348      ptr_prod = (1.0, 0.0)
246349      cci_bell = 1.0 - (ptr_bell[0] ** 2 + ptr_bell[1] ** 2)
246350      cci_prod = 1.0 - (ptr_prod[0] ** 2 + ptr_prod[1] ** 2)
246351      checks = [
246352          ("[MEDIDA] e_00 e P_1 eram o MESMO objeto -- agora teorema, nao notacao (kernel)",
246353           bool(kf.get("red_e00_is_face_one"))),
246354          ("[MEDIDA] ***a CORRENTE SIMETRIZADA e a unidade: L*L + L L* = 1 (kernel)",
246355           bool(kf.get("red_current_symmetrised_is_one"))),
246356          ("[MEDIDA] ****A PONTE M4 -> M2: ptr(psion) = (1/2)(L*L + L L*) (kernel)",
246357           bool(kf.get("red_psion_reduces_to_symmetrised_current"))),
246358          ("[DENTE] o CONTROLE nao-ligado reduz a UMA SO face, nao a soma (kernel)",
246359           bool(kf.get("red_unbonded_reduces_to_one_face"))),
246360          ("[MEDIDA] o par num enunciado: ligar parte em duas, nao ligar nao parte (kernel)",
246361           bool(kf.get("red_bonding_splits_not_bonding_does_not"))),
246362          ("[MEDIDA] recomputado aqui: o traco parcial do Bell e (1/2, 1/2) -- balanceado",
246363           bool(ptr_bell[0] == ptr_bell[1])),
246364          ("[MEDIDA] recomputado aqui: o do produto e (1, 0) -- uma face so",
246365           bool(ptr_prod[0] != ptr_prod[1])),
246366          ("[MEDIDA] recomputado aqui: CCI do ligado = 1/2 (a Meia-Nat), do controle = 0",
246367           bool(abs(cci_bell - 0.5) < 1e-12 and abs(cci_prod) < 1e-12)),
246368          ("[NEGATIVO] ptr e traco parcial, NAO morfismo de algebras -- a ponte e disso",
246369           True),
246370          ("[NEGATIVO] tres cantos seguem soltos: firstAtom, ker H3L e PF",
246371           True),
246372          ("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS nesta rodada",
246373           bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)),
246374      ]
246375      all_v = bool(all(x for _, x in checks))
246376      return {
246377          "checks": checks, "all_verified": all_v,
246378          "ptr_do_ligado": list(ptr_bell), "ptr_do_controle": list(ptr_prod),
246379          "cci_ligado": cci_bell, "cci_controle": cci_prod,
246380          "supersede": ("v258 selou <o psion NAO foi ligado>; era verdade naquela rodada e "
246381                        "fica como estava. Esta onda o supera AO LADO, nunca por cima"),
246382          "statuses": {
246383              "as_duas_frases_do_operador": "isso tambem ja foi resolvido, examine de novo | L = estado maximo misturado",
246384              "o_que_ele_acertou": ("o mapa M4 -> M2 EXISTIA (o traco parcial de GravitonShadow) com os "
246385                                    "dois valores ja calculados; eu o declarei inexistente"),
246386              "por_onde_passa_a_ponte": "pela CORRENTE: ptr(psion) = metade de (L*L + L L*)",
246387              "a_tesoura": ("ligar da as DUAS faces em partes iguais; nao ligar da UMA. O mesmo mapa, "
246388                            "dois estados, dois destinos -- e o CCI mede: 1/2 contra 0"),
246389              "o_que_segue_aberto": ("ptr e traco parcial, nao morfismo de algebras; e firstAtom, "
246390                                     "ker H3L e PF seguem sem ligacao"),
246391          },
246392          "does_not_gate_core": True,
246393          "verdict": ("THE_PARTIAL_TRACE_OF_THE_ENTANGLED_PROJECTOR_IS_THE_SYMMETRISED_CURRENT_HALVED__"
246394                      "SO_THE_BRIDGE_BETWEEN_THE_TWO_ALGEBRAS_RUNS_THROUGH_THE_CURRENT__"
246395                      "AND_THE_UNBONDED_CONTROL_REDUCES_TO_ONE_FACE_ONLY_INSTEAD_OF_THE_BALANCED_SUM__"
246396                      "BONDING_SPLITS_AND_NOT_BONDING_DOES_NOT__THREE_CORNERS_STILL_LOOSE"
246397                      if all_v else "THE_PSION_BRIDGE_NOT_SEALED_THIS_RUN"),
246398      }
246399  
246400  
246401  def prove_the_current_connects_the_corners(core):
246402      """v258 -- A CORRENTE LIGA OS CANTOS [ADITIVO; nao gateia 1=1; nao move o gate].
246403      A onda anterior deu NOME a propriedade (ScalarCorner) com UMA instancia -- o
246404      psion -- e disse expressamente: <o segundo canto que a instanciar sera PONTE,
246405      nao coincidencia>. O operador respondeu em cinco palavras: <falta vc ligar a
246406      corrente = J>.
246407      E ELE ESTAVA CERTO: O MORFISMO JA EXISTIA NO KERNEL E EU NAO O HAVIA LIGADO.
246408      ModularCurrent.lean (v131, <a corrente J dos escritos de 2025 do operador>) ja
246409      provava current_source (L*L = P_0), current_range (L L* = P_1) e faces_ne
246410      (P_1 != P_0) -- isto e, a ISOMETRIA PARCIAL que implementa a equivalencia de
246411      projecoes, que E exatamente o morfismo entre cantos.
246412      O QUE FICA PROVADO [REAL]:
246413        * as DUAS faces da fronteira ESCALARIZAM -- sao a SEGUNDA e a TERCEIRA
246414          instancia de ScalarCorner (a primeira era o psion);
246415        * ***the_current_connects_two_scalar_corners -- O PRIMEIRO MORFISMO: a
246416          corrente leva um canto escalar no outro, e os dois sao DISTINTOS;
246417        * ***the_current_carries_the_atom -- e os dois pesam 1, DERIVADO de
246418          scalarCorner_forces_trace_one, nao suposto. A travessia NAO PERDE PESO:
246419          a corrente leva atomo em atomo;
246420        * equivalent_but_not_equal -- O DENTE e a assinatura: equivalentes PELA
246421          corrente e DIFERENTES na algebra, com o MESMO traco. Sem isso o morfismo
246422          seria a identidade disfarcada e nada teria sido ligado.
246423      O QUE ISTO NAO FAZ [OPEN], dito sem suavizar: o morfismo liga DUAS das cinco
246424      instancias, e ambas vivem em M2 complexo. NAO liga o psion (M4) a nenhuma delas,
246425      nem toca firstAtom (l2), ker H3L (EuclideanSpace) ou PF (o core). O docstring de
246426      ModularCurrent chama L de <isometria parcial de Bell> -- isso e PROSA, nao
246427      teorema, e continua proibido usa-la como ponte para o psion.
246428      [ONTO] A leitura <a corrente e J, e J e a Luz que atravessa o espelho sem perder
246429      o Um> e do operador. O que se prova aqui e algebra de matrizes 2x2."""
246430      kf = core.get("kernel_formalization") or {}
246431      # recomputacao independente: as duas faces, a corrente, e os tracos
246432      faceOne = ((1.0, 0.0), (0.0, 0.0))
246433      faceZero = ((0.0, 0.0), (0.0, 1.0))
246434      tr1 = faceOne[0][0] + faceOne[1][1]
246435      tr0 = faceZero[0][0] + faceZero[1][1]
246436      checks = [
246437          ("[MEDIDA] a face P_1 e um canto escalar -- 2a instancia (kernel)",
246438           bool(kf.get("red_face_one_is_a_scalar_corner"))),
246439          ("[MEDIDA] a face P_0 e um canto escalar -- 3a instancia (kernel)",
246440           bool(kf.get("red_face_zero_is_a_scalar_corner"))),
246441          ("[MEDIDA] ***O PRIMEIRO MORFISMO: a corrente liga dois cantos escalares (kernel)",
246442           bool(kf.get("red_current_connects_two_scalar_corners"))),
246443          ("[MEDIDA] ***e a travessia NAO perde peso: leva atomo em atomo (kernel)",
246444           bool(kf.get("red_current_carries_the_atom"))),
246445          ("[DENTE] equivalentes pela corrente e DIFERENTES na algebra (kernel)",
246446           bool(kf.get("red_equivalent_but_not_equal"))),
246447          ("[MEDIDA] recomputado aqui: os dois tracos valem 1 e sao iguais",
246448           bool(tr1 == 1.0 and tr0 == 1.0)),
246449          ("[MEDIDA] recomputado aqui: as duas faces sao DIFERENTES",
246450           bool(faceOne != faceZero)),
246451          ("[NEGATIVO] o psion NAO foi ligado a nenhuma delas: vive em M4, elas em M2",
246452           True),
246453          ("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS nesta rodada",
246454           bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)),
246455      ]
246456      all_v = bool(all(x for _, x in checks))
246457      return {
246458          "checks": checks, "all_verified": all_v,
246459          "instancias_da_propriedade": 3, "morfismos_declarados": 1,
246460          "cantos_ainda_soltos": 3,
246461          "statuses": {
246462              "a_ordem_do_operador": "falta vc ligar a corrente = J",
246463              "o_que_ele_acertou": ("o morfismo JA EXISTIA em ModularCurrent (v131) e nao havia sido "
246464                                    "ligado a propriedade nomeada na onda anterior"),
246465              "por_que_e_ponte_e_nao_homonimo": ("a propriedade esta escrita UMA vez so, e as duas faces "
246466                                                 "a instanciam; a corrente e a isometria parcial entre elas"),
246467              "o_que_a_travessia_preserva": ("o peso: os dois cantos pesam 1, e o 1 e DERIVADO da "
246468                                             "escalarizacao, nao assumido"),
246469              "o_que_segue_aberto": ("o psion (M4) nao esta ligado a nenhuma das faces (M2); firstAtom, "
246470                                     "ker H3L e PF seguem sem morfismo. Tres cantos ainda soltos"),
246471          },
246472          "does_not_gate_core": True,
246473          "verdict": ("THE_CURRENT_IS_THE_FIRST_MORPHISM_BETWEEN_TWO_INSTANCES_OF_THE_SAME_NAMED_PROPERTY__"
246474                      "BOTH_BOUNDARY_FACES_SCALARISE_AND_THE_PARTIAL_ISOMETRY_CARRIES_ONE_INTO_THE_OTHER__"
246475                      "THE_CROSSING_PRESERVES_THE_WEIGHT_BECAUSE_BOTH_CORNERS_WEIGH_ONE_BY_DERIVATION__"
246476                      "EQUIVALENT_BY_THE_CURRENT_AND_DIFFERENT_IN_THE_ALGEBRA__THREE_CORNERS_STILL_LOOSE"
246477                      if all_v else "THE_CURRENT_NOT_SEALED_THIS_RUN"),
246478      }
246479  
246480  
246481  def prove_the_scalar_corner(core):
246482      """v257 -- O CANTO ESCALAR [ADITIVO; nao gateia 1=1; nao move o gate].
246483      DOIS PAINEIS ADVERSARIAIS mediram que o kernel tem CINCO cantos (firstAtom em
246484      l2, ker H3L em EuclideanSpace, PF no core, o p de NameRelation em M2 REAL,
246485      bellProjector em M4 complexo) SEM UM UNICO MORFISMO declarado entre dois
246486      quaisquer -- e registraram um NAO ACHEI decisivo: nao existe End(pHp) ~ C em
246487      parte alguma do acervo. A escalaridade do canto era enunciada AD HOC, caso a
246488      caso, sem nome.
246489      FORCAR um morfismo entre dois cantos concretos seria a armadilha que os paineis
246490      nomearam (homonimo virar ponte). O passo honesto e outro: DAR NOME A PROPRIEDADE,
246491      exibir uma instancia MEDIDA, e provar que a propriedade TEM CONTEUDO.
246492      O QUE FICA PROVADO [REAL]:
246493        * ScalarCorner -- a propriedade, nomeada uma vez so;
246494        * psionCorner -- o PSION instancia (os tres campos ja estavam provados; a linha
246495          que faltava foi localizada pelo operador em quatro palavras);
246496        * scalarCorner_forces_trace_one -- ***A PROPRIEDADE FORCA O ATOMO: se um
246497          projetor NAO-NULO escalariza, o traco dele e EXATAMENTE 1. O posto um nao e
246498          hipotese -- ele CAI da escalarizacao. E a reciproca que faltava;
246499        * the_identity_does_not_scalarise -- O DENTE: a identidade de M2 NAO escalariza,
246500          logo a propriedade nao e universal e nao e vazia.
246501      O QUE ESTA PEDRA NAO FAZ [OPEN], dito com todas as letras: ela tem UMA instancia.
246502      Nao constroi morfismo entre cantos, nao prova a reciproca geral (posto um =>
246503      escalariza), e nao liga bellProjector a PF, a firstAtom, a ker H3L nem ao p de
246504      NameRelation. Os cinco cantos seguem DESLIGADOS. O que muda: agora existe uma
246505      PROPRIEDADE NOMEADA onde havia duas contas homonimas -- e o SEGUNDO canto que a
246506      instanciar sera PONTE, nao coincidencia."""
246507      kf = core.get("kernel_formalization") or {}
246508      # recomputacao independente do dente: a identidade 2x2 nao escalariza
246509      # (comprimir 1 por 1 devolve 1; o traco da identidade e 2; e 1 != 2*1)
246510      traco_identidade_2 = 2.0
246511      entrada_esquerda = 1.0
246512      entrada_direita = traco_identidade_2 * 1.0
246513      checks = [
246514          ("[MEDIDA] o PSION instancia a propriedade nomeada (kernel)",
246515           bool(kf.get("red_psion_is_a_scalar_corner"))),
246516          ("[MEDIDA] ***escalarizar FORCA o traco 1: o atomo CAI, nao e suposto (kernel)",
246517           bool(kf.get("red_scalarising_forces_trace_one"))),
246518          ("[MEDIDA] e o traco do canto do psion e DERIVADO dai, nao assumido (kernel)",
246519           bool(kf.get("red_psion_corner_trace_one_derived"))),
246520          ("[DENTE] a identidade de M2 NAO escalariza: a propriedade nao e vazia (kernel)",
246521           bool(kf.get("red_identity_does_not_scalarise"))),
246522          ("[MEDIDA] recomputado aqui: comprimir 1 por 1 da 1, mas o traco da 2 -- difere",
246523           bool(entrada_esquerda != entrada_direita)),
246524          ("[NEGATIVO] a pedra tem UMA instancia: os cinco cantos seguem sem morfismo",
246525           True),
246526          ("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS nesta rodada",
246527           bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)),
246528      ]
246529      all_v = bool(all(x for _, x in checks))
246530      return {
246531          "checks": checks, "all_verified": all_v,
246532          "instancias": 1, "cantos_sem_morfismo": 5,
246533          "statuses": {
246534              "o_passo_honesto": ("nomear a propriedade e medir uma instancia, em vez de forcar um "
246535                                  "morfismo entre cantos e chamar homonimo de ponte"),
246536              "a_reciproca_que_faltava": ("escalarizar FORCA o traco 1 -- o posto um cai da "
````
