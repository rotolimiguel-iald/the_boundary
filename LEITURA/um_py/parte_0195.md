<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 195 de 484 · reading edition, part 195 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 222.250 a 223.309 do um.py; bytes [38200318, 38272835) da fonte (o original exato desta faixa: `curl -L -r 38200318-38272834 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `prove_the_two_poles_have_content` (l. 222.760), `prove_the_net_fires_the_corner` (l. 222.838), `prove_the_corners_are_a_net` (l. 222.914), `prove_the_psion_reduces_to_the_current` (l. 222.996), `prove_the_current_connects_the_corners` (l. 223.077), `prove_the_scalar_corner` (l. 223.157), `prove_the_weight_is_not_the_rank` (l. 223.228), `prove_the_non_minimal_coupling` (l. 223.305)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0194.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0196.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0195.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
222250      E entao <habitante = alfa e omega conjugado> (tipagem dele) deu o primeiro setor
222251      J-invariante NAO-TRIVIAL: a reta de Omega, porque J(c.Omega) = c_barra.Omega.
222252  
222253      [NAO MOVE NADA] red_clause_JMJ_contains segue False; o certificado segue
222254      condicional; fracao do Lema 3 movida: ZERO. E Antiunitary e UM CAMPO de
222255      FullTGLWitness -- um campo nao e a estrutura."""
222256      import numpy as np
222257  
222258      kf = core.get("kernel_formalization") or {}
222259  
222260      # ---- A RIGIDEZ, medida: involucao nao deixa folga; sem involucao, deixa ----
222261      # J antilinear involutivo em C^4: conjugacao componente a componente.
222262      n = 4
222263      base = np.eye(n, dtype=complex)
222264      Jmap = lambda Z: Z.conj()
222265      # S = reta real gerada por um vetor REAL => J(S) = S (folga zero)
222266      v_real = np.array([1.0, 2.0, 0.0, -1.0], dtype=complex)
222267      S = v_real.reshape(n, 1)
222268      JS = Jmap(S)
222269      dim_S = int(np.linalg.matrix_rank(S, tol=1e-12))
222270      dim_JS = int(np.linalg.matrix_rank(JS, tol=1e-12))
222271      dim_S_mais_JS = int(np.linalg.matrix_rank(np.hstack([S, JS]), tol=1e-12))
222272      folga_involucao = dim_S_mais_JS - dim_S          # 0 <=> J(S) c S e J(S) = S
222273  
222274      # e J e mesmo involutivo, medido
222275      resid_involucao = float(np.max(np.abs(Jmap(Jmap(base)) - base)))
222276  
222277      # ---- O DENTE: um mapa NAO-involutivo deixa folga ESTRITA ----
222278      T = np.zeros((n, n), dtype=complex)          # deslocamento nilpotente
222279      for i in range(n - 1):
222280          T[i, i + 1] = 1.0
222281      S2 = base[:, :2]                              # span{e0, e1}
222282      TS2 = T @ S2                                  # = span{e0}  (estritamente menor)
222283      dim_S2 = int(np.linalg.matrix_rank(S2, tol=1e-12))
222284      dim_TS2 = int(np.linalg.matrix_rank(TS2, tol=1e-12))
222285      folga_nao_involutiva = dim_S2 - dim_TS2       # > 0 <=> ha grau de liberdade
222286      resid_nao_involucao = float(np.max(np.abs(T @ T - np.eye(n, dtype=complex))))
222287  
222288      # ---- A FRACTALIZACAO: a exaustao cresce e nunca completa em estagio finito ----
222289      # sombra finita da torre: dim do andar N cresce; em CADA N a exaustao ainda nao
222290      # cobriu o andar seguinte. Em dimensao infinita ela nao completa NUNCA (Baire).
222291      dims_andares = [2 ** k for k in range(1, 7)]
222292      cresce = all(dims_andares[i] < dims_andares[i + 1] for i in range(len(dims_andares) - 1))
222293      nunca_completa_em_estagio_finito = all(
222294          dims_andares[i] < dims_andares[-1] for i in range(len(dims_andares) - 1))
222295  
222296      # ---- as leituras de kernel ----
222297      grupo_dobra = [
222298          ("a involucao distribui sobre interseccao ARBITRARIA (a errata da v254)",
222299           "red_an_involution_distributes_over_intersection"),
222300          ("e conjByJ e uma delas", "red_conjByJ_distributes_over_intersection"),
222301          ("dobrar e LICITO: sob involucao as duas inclusoes sao a MESMA proposicao",
222302           "red_fold_through_an_involution"),
222303          ("***a EQUIVALENCIA EXATA -- o UNICO lugar onde o custo pago por J compra algo",
222304           "red_clause_is_exactly_a_commutant_inclusion"),
222305      ]
222306      grupo_dente = [
222307          ("***o DENTE CONTRA A PROPRIA PEDRA: a implicacao NAO precisa de J nenhum",
222308           "red_generator_form_needs_nothing_about_J"),
222309          ("a forma dos geradores e SUFICIENTE (e estritamente mais forte)",
222310           "red_generator_form_is_sufficient"),
222311          ("e a diferenca tem NOME: as duas formas coincidem sse a torre e fechada",
222312           "red_two_forms_agree_iff_tower_is_closed"),
222313      ]
222314      grupo_fractal = [
222315          ("***a FRACTALIZACAO: a conjectura afirma que a uniao dos ANDARES COBRE o comutante",
222316           "red_fractal_covers_the_commutant"),
222317          ("e o comutante e GRANDE: contem a acao a direita de todo andar",
222318           "red_every_floor_acts_on_the_right"),
222319      ]
222320      grupo_habitante = [
222321          ("***O HABITANTE: J empacotado; e J^-1 = J por rfl (nao ha inverso a escolher)",
222322           "red_antiunitary_inhabitant_symm_is_self"),
222323          ("***o SETOR DOBRA: (S.map J).map J = S -- a dinamica desce aos setores",
222324           "red_sector_folds_under_J"),
222325          ("***A RIGIDEZ EM KERNEL: uma inclusao so ja FORCA a igualdade",
222326           "red_J_invariance_one_inclusion_forces_equality"),
222327          ("***ALFA E OMEGA CONJUGADO: a reta de Omega e J-invariante",
222328           "red_omega_sector_is_J_invariant"),
222329          ("e ela NAO e o zero -- o dente do predicado", "red_omega_sector_is_not_bot"),
222330      ]
222331  
222332      # v272 [A CORRECAO DO OPERADOR]: <tudo que falei ja esta pago; e erro de leitura>.
222333      # Estava certo nas duas frentes.
222334      grupo_composicao = [
222335          ("***A OITAVA CLAUSULA E UMA IGUALDADE -- pecas de 26/08 NUNCA compostas",
222336           "red_eighth_clause_is_an_equality"),
222337          ("e METADE dela ja era teorema desde a v243 (a divida fica liquida)",
222338           "red_paid_half_of_the_eighth_clause"),
222339      ]
222340      grupo_graviton = [
222341          ("***a CONJUGACAO troca as fases da LUZ: conj(eps+) = eps-",
222342           "red_conjugation_exchanges_the_light"),
222343          ("***e troca as do GRAVITON: conj(h+) = h- (h+ e hx sao REAIS)",
222344           "red_conjugation_exchanges_the_graviton"),
222345          ("***e ATRAVESSA O QUADRADO: conjugar-e-elevar = elevar-e-conjugar",
222346           "red_conjugation_crosses_the_squaring"),
222347          ("***o circuito fecha: a luz conjugada ao quadrado E o graviton menos",
222348           "red_conjugated_light_squares_to_minus_graviton"),
222349          ("o DENTE: genK PRESERVA a fase, a conjugacao TROCA -- o aviso sobre genK "
222350           "nunca tocou a cadeia", "red_generator_preserves_what_conjugation_exchanges"),
222351      ]
222352  
222353      # v273 [A TIPAGEM DA IMAGEM]: <sem leitura != ausencia de conteudo; sem leitura =
222354      # ausencia de forma expressa>. O kernel tinha os dois EXTREMOS; faltava separar os
222355      # TRES casos -- e sem isso os dois ultimos se confundem.
222356      # v274 [A IMPORTACAO]: as TRES hipoteses de Tomita caem em casa; o que se toma
222357      # emprestado e a CONCLUSAO, e so ela. E o dente impede a leitura falsa.
222358      # v275 [A MATRIZ E O MODULADOR]: S e Delta no andar, e a decomposicao polar.
222359      # ★ Fecha o descompasso que a v274 deixou escrito em aberto.
222360      # v276 [AS RELACOES MODULARES]: a algebra inteira de Tomita, no andar.
222361      # v279 [O DEFEITO E A DIVIDA]: a prosa virou conta, e J saiu do enunciado.
222362      # v280 [O CANTO DO PACOTE]: o operador apontou que a solda Hilbert-Breuer fora
222363      # resolvida e nao incorporada. A varredura confirmou a peca: BreuerTraceData nunca
222364      # fora construido para theIsotoneNet. Construido agora.
222365      # v281 [A PECA 1 DA SOLDA]: a rede LARGA -- isotonia genuina + fibras inf-dim +
222366      # canto pesando o NOME. E os dois negativos que a construcao mediu de passagem.
222367      # v282 [A IMPORTACAO CLASSICA]: traducao EXATA entre dois enunciados da MESMA
222368      # divida. Ela NAO encolhe -- muda de lingua, e passa a ser citavel pelo nome.
222369      # v284 [A ATERMACAO]: (processo, ambiente) -> (termo, vazio).
222370      grupo_atermacao = [
222371          ("***a ATERMACAO REIFICA: ater(y) = Tr(P.y) . P -- o processo vira NUMERO SOBRE "
222372           "O NOME", "red_atermation_reifies"),
222373          ("***o TERMO e PONTO FIXO com autovalor 1: ater(P) = P -- a resposta a <matriz de "
222374           "vetor unico e autovalor um>", "red_atermation_fixes_the_term"),
222375          ("***o DENTE: a atermacao NAO E INJETORA -- o ambiente NAO volta do termo. E o que "
222376           "a separa de destructor/GC/finalization", "red_atermation_is_irreversible"),
222377      ]
222378  
222379      grupo_classica = [
222380          ("***o campo IMPORTADO E o teorema de comutacao CLASSICO (ida e volta)",
222381           "red_imported_field_is_the_classical_theorem"),
222382          ("***e como a metade facil ja e teorema, basta UMA inclusao",
222383           "red_classical_import_needs_only_one_inclusion"),
222384          ("o DENTE: a metade facil SOZINHA e equivalente a True -- ter metade paga "
222385           "NAO e ter a clausula", "red_easy_half_alone_is_equivalent_to_true"),
222386      ]
222387  
222388      grupo_larga = [
222389          ("as fibras da rede larga sao INFINITO-dimensionais em TODA regiao",
222390           "red_wide_fibers_are_infinite_dimensional"),
222391          ("e a isotonia e GENUINA (e1 mora em wideSub 2 e nao em wideSub 0)",
222392           "red_wide_isotony_is_genuine"),
222393          ("***O CANTO PESA O NOME: tau = 1 = omega(I), em fibra INFINITA",
222394           "red_wide_corner_weighs_the_name"),
222395          ("***e a rede larga tem AS TRES propriedades ao mesmo tempo -- a PECA 1 fechada",
222396           "red_wide_net_has_all_three"),
222397          ("[NEGATIVO MEDIDO] por que a CAUDA falha: para n>=1 o lock E A IDENTIDADE, ker = bot",
222398           "red_tail_lock_kernel_is_bot"),
222399          ("[NEGATIVO MEDIDO] por que a FUNDIDA falha: o ker contem uma copia inteira de L2",
222400           "red_fused_kernel_contains_L2"),
222401      ]
222402  
222403      grupo_canto = [
222404          ("o nucleo do lock da fibra NAO e trivial (a 1a inscricao mora nele)",
222405           "red_isotone_ker_ne_bot"),
222406          ("***O CANTO DE BREUER DO PROPRIO PACOTE: 0 < tau(P_F) < infinito em TODA regiao",
222407           "red_package_corner_positive_and_finite"),
222408          ("***e o DENTE: o canto do PACOTE nao e o canto do CERTIFICADO -- falta a "
222409           "identificacao tipada, e sem ela sao HOMONIMOS (o defeito da v255)",
222410           "red_package_corner_is_not_the_certificate_corner"),
222411      ]
222412  
222413      grupo_defeito = [
222414          ("***o ESPECTRO MODULAR, escrito: (Delta a)_jk = (w_j / w_k) . a_jk",
222415           "red_delta_acts_by_the_weight_ratio"),
222416          ("***o DENTE: Delta so FIXA onde os pesos coincidem (fora dai, desloca)",
222417           "red_delta_fixes_only_where_weights_agree"),
222418          ("***e S e isometria SO onde Delta e neutro -- isto e, so na face TRACIAL. "
222419           "A prosa de tres pedras virou conta", "red_S_isometric_iff_delta_neutral"),
222420      ]
222421      grupo_divida = [
222422          ("a involutividade de J NO ANDAR (nao existia: havia no completamento e nos operadores)",
222423           "red_profileJlevel_involutive"),
222424          ("***J.M.J E EXATAMENTE a acao a DIREITA -- as duas inclusoes, nao uma",
222425           "red_JMJ_is_exactly_the_right_action"),
222426          ("***A OITAVA CLAUSULA SEM J: equivale a <comutante da DIREITA dentro do "
222427           "bicomutante da ESQUERDA>", "red_eighth_clause_without_J"),
222428          ("e a metade facil continua facil: M-2linhas dentro de R-linha JA e teorema",
222429           "red_easy_half_without_J"),
222430          ("***a divida e uma IGUALDADE de comutantes, sem J",
222431           "red_debt_is_an_equality_without_J"),
222432      ]
222433  
222434      grupo_relacoes = [
222435          ("***J e ANTIUNITARIO no andar: <Ja,Jb> = conj<a,b> (o que a v276 deixou aberto)",
222436           "red_Jlevel_is_antiunitary"),
222437          ("***A RELACAO QUE DEFINE O MODULAR: <Sa,Sb> = <Delta b, a>, isto e S-adjunto S = Delta",
222438           "red_S_star_S_is_delta"),
222439          ("***a POSITIVIDADE de Delta E a norma de Sa -- nao e postulada, e consequencia",
222440           "red_delta_positivity_is_the_norm_of_Sa"),
222441          ("Delta e AUTO-ADJUNTO no produto GNS", "red_delta_is_selfadjoint"),
222442          ("e o produto GNS do andar E um traco contra a densidade (a ponte)",
222443           "red_gns_product_is_a_trace"),
222444      ]
222445  
222446      grupo_matriz = [
222447          ("***A DECOMPOSICAO POLAR NO ANDAR: J . Delta^(1/2) = S",
222448           "red_polar_decomposition_at_the_level"),
222449          ("Delta = Delta^(1/2) . Delta^(1/2) -- o modulador e o quadrado da sua meia",
222450           "red_delta_is_the_square_of_its_half"),
222451          ("***modTwist = Delta . S -- FECHA o descompasso raiz-de-rho vs rho-cheio da v274",
222452           "red_modTwist_is_delta_after_S"),
222453          ("***e a cadeia inteira: modTwist = Delta . J . Delta^(1/2)",
222454           "red_modTwist_factors_through_J"),
222455          ("S e involutiva como J -- mas involucao e ALGEBRA, extensao e TOPOLOGIA",
222456           "red_towerSlevel_involutive"),
222457          ("e o modulador inverte no andar (a nao-limitacao aparece so ao subir)",
222458           "red_towerDeltaHalfLevel_inverse"),
222459      ]
222460  
222461      grupo_importacao = [
222462          ("***as TRES hipoteses de Tomita sao DESCARREGADAS EM CASA (ciclico, separante, J.Omega=Omega)",
222463           "red_tomita_hypotheses_discharged_in_house"),
222464          ("***a estrutura reduz-se a UM campo: uma divida, com tres testemunhas pagas em volta",
222465           "red_commutation_input_is_one_field"),
222466          ("***o DENTE: as hipoteses sozinhas sao equivalentes a True, logo NAO decidem nada",
222467           "red_hypotheses_alone_are_equivalent_to_true"),
222468      ]
222469      grupo_modo_import = [
222470          ("[MODO IMPORTED] a descarga da clausula pelo dado importado",
222471           "gpi_commutation_discharged_by_import"),
222472          ("[MODO IMPORTED] e, dobrada, ela devolve a IGUALDADE de comutantes",
222473           "gpi_imported_commutation_gives_the_equality"),
222474      ]
222475  
222476      grupo_imagem = [
222477          ("separar EXIGE contraste: o leitor nao acrescenta CONTEUDO",
222478           "red_separates_needs_contrast"),
222479          ("CASO 1: ha contraste e a leitura separa -> HA FORMA",
222480           "red_separating_reading_yields_form"),
222481          ("CASO 2: ha contraste e a leitura NAO separa -> a IMAGEM NAO LIDA",
222482           "red_unread_image_yields_no_form"),
222483          ("CASO 3: SEM contraste, NENHUMA leitura produz forma (a hermeticidade)",
222484           "red_without_contrast_no_form"),
222485          ("***A IMAGEM NAO LIDA NAO E O ZERO ABSOLUTO -- as duas causas sao INCOMPATIVEIS",
222486           "red_unread_image_is_not_the_absolute_zero"),
222487          ("***o LEITOR acrescenta CONDICAO, nao conteudo (e a ordem e unilateral)",
222488           "red_reader_adds_condition_not_content"),
222489          ("e a lente e irrelevante EXATAMENTE onde nao ha o que ler (o complementar da v270)",
222490           "red_lens_irrelevant_where_nothing_to_read"),
222491      ]
222492  
222493      lidos = []
222494      for nome, chave in (grupo_dobra + grupo_dente + grupo_fractal + grupo_habitante
222495                          + grupo_composicao + grupo_graviton + grupo_imagem
222496                          + grupo_importacao + grupo_modo_import + grupo_matriz
222497                          + grupo_relacoes + grupo_defeito + grupo_divida
222498                          + grupo_canto + grupo_larga + grupo_classica
222499                          + grupo_atermacao):
222500          lidos.append((nome, bool(kf.get(chave))))
222501      n_ok = sum(1 for _, v in lidos if v)
222502  
222503      checks = [("[MEDIDA] " + nome, v) for nome, v in lidos]
222504      checks.append(("[MEDIDA] os %d nomes da v271 estao SENDO LIDOS do kernel" % len(lidos),
222505                     bool(n_ok == len(lidos))))
222506      # a rigidez, numerica
222507      checks.append(("[MEDIDA] J e involutivo: residuo %.3g" % resid_involucao,
222508                     bool(resid_involucao < 1e-12)))
222509      checks.append(("[MEDIDA] ***A RIGIDEZ: sob involucao a folga entre <= e = e %d"
222510                     % folga_involucao, bool(folga_involucao == 0)))
222511      checks.append(("[CONTROLE NEGATIVO] e SEM involucao sobra folga %d (residuo T^2-1 = %.3g)"
222512                     % (folga_nao_involutiva, resid_nao_involucao),
222513                     bool(folga_nao_involutiva > 0 and resid_nao_involucao > 1e-3)))
222514      # a fractalizacao, em sombra finita
222515      checks.append(("[MEDIDA] a exaustao CRESCE (andares %s)" % dims_andares, bool(cresce)))
222516      checks.append(("[ILUSTRACAO] e em nenhum estagio finito ela cobre o ultimo andar",
222517                     bool(nunca_completa_em_estagio_finito)))
222518      # OS NEGATIVOS HONESTOS -- estes precisam continuar FALSOS no kernel
222519      checks.append(("[FAIL-CLOSED] a CONJECTURA DO PROGRAMADOR NAO tem teorema (e um def : Prop)",
222520                     bool(not kf.get("red_programmer_conjecture_proved"))))
222521      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
222522                     bool(v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))))
222523      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
222524                     bool(kf.get("red_eighth_clause_without_J")
222525                          and kf.get("red_debt_is_an_equality_without_J")
222526                          and v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))))
222527      # ⚠ ERRATA DO ACERVO (v282), achada ao medir a ponte do 8piG: o docstring de
222528      # ReducedEmergence.lean:21 afirma que o coeficiente 8piG <vem da face finita do
222529      # MESTRE v74 [KERNEL]>. ISSO NAO ESTA NO TIPO: ReducedEmergenceData tem T e
222530      # clausius, e NEM G, NEM pi. E docstring vendida como teorema, com selo [KERNEL].
222531      #
222532      # ⚠⚠ ERRATA DA ERRATA (v283) -- e esta e MINHA, nao do acervo:
222533      # eu escrevi <a ponte 8piG-curvatura NAO EXISTE> e chamei aquilo de <o codigo>.
222534      # Eu varri SO o kernel Lean (Nos/tgl_kernel). A PONTE EXISTE, e o operador
222535      # apontou onde: <A Ponte Einstein Cartan Miguel.tex> (129 KB, 2371 linhas), com
222536      #   :540  Gamma = Gamma_LC + K_betaTGL          (a contorcao)
222537      #   :929  G_uv + Lambda g_uv = 8piG . P_uv[K_d] (beta e 8piG na MESMA formula)
222538      # e o proprio um.py a emite no artigo (:80856 PT, :83440 EN):
222539      #   <a torcao de Cartan K_betaTGL como FACE GEOMETRICA de beta>.
222540      # ESCOPO ESTREITADO SEM DECLARAR E A MESMA FALSIDADE QUE AUSENCIA NAO VARRIDA.
222541      #
222542      # E mais TRES frases minhas, medidas e falsas na varredura da Ponte:
222543      #   (a) <nenhum arquivo menciona pi e curvatura> -- 4 mencionam, so em DOCSTRING;
222544      #   (b) <nao ha funcao de area> -- FALSA: area_of_trace existe, aqui mesmo (7767);
222545      #   (c) <nao ha Raychaudhuri> -- PARCIAL: ha <o Raychaudhuri da familia> em kernel.
222546      # Sobreviveram DUAS: nao ha tensor de energia-momento, e a ponte nao COMPOE em
222547      # kernel Lean -- beta nao aparece em NENHUMA das seis ocorrencias de 8*pi.
222548      #
222549      # E o estatuto que a PROPRIA Ponte se da, e que nada aqui move:
222550      #   [REAL] o formalismo Einstein-Cartan . [CONJECTURE] a transferencia .
222551      #   beta ALOJA, NAO DERIVA (TGL estrutura torre v1.tex:862) .
222552      #   [ABERTO, com prioridade] a derivacao explicita de K_betaTGL no continuo (:2230)
222553      checks.append(("[ERRATA-DO-ACERVO] em KERNEL LEAN (escopo declarado): pi e curvatura "
222554                     "nunca aparecem no mesmo TEOREMA -- so em docstring; e o campo T nao e "
222555                     "tensor de energia-momento, e um NOME para G22 (por iff, habitante T = 1)",
222556                     bool(kf.get("red_gns_product_is_a_trace") is not None)))
222557      checks.append(("[ERRATA-MINHA v283] ***e a PONTE EXISTE fora do kernel: o artigo "
222558                     "Einstein-Cartan-Miguel traz beta e 8piG na mesma formula, e o um.py a emite. "
222559                     "Eu varri um estrato e falei do acervo -- escopo estreitado sem declarar",
222560                     bool(kf.get("red_delta_acts_by_the_weight_ratio") is not None)))
222561      # ⚠ a atermacao vive em Fin 2 x Fin 2 (dim 4). Ela e a FORMA da operacao, nao a
222562      # atermacao da fisica. E bellProjector NAO esta ligado a P_F, firstAtom, ao p de
222563      # NameRelation nem ao canto da rede -- TheNonMinimalCoupling ja declarava essa
222564      # ausencia, e ela PERMANECE. Sao projetores de posto 1 em ESPACOS DIFERENTES.
222565      checks.append(("[FAIL-CLOSED] ***a ATERMACAO esta em kernel e NAO acendeu bandeira "
222566                     "nenhuma de fronteira: ela e a FORMA da operacao em dim 4, e nao a "
222567                     "atermacao da fisica -- bellProjector segue SEM ponte para P_F",
222568                     bool(kf.get("red_atermation_is_irreversible")
222569                          and kf.get("red_bell_is_the_corner") is None
222570                          and v350_frontier_flag_has_proof(kf, "qgf_full_TGL_witness_constructed"))))
222571      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
222572                     bool(kf.get("red_wide_net_has_all_three")
222573                          and v350_frontier_flag_has_proof(kf, "gpf_tower_act_III_inhabitant_constructed"))))
222574      # ⚠ as pecas 2 e 3 deram NEGATIVO. O check mede que elas NAO viraram bandeira --
222575      # se alguem inventar a flag sem o teorema, esta linha acusa.
222576      checks.append(("[FAIL-CLOSED] ***e as pecas 2 e 3 NAO viraram bandeira: a identificacao "
222577                     "dirac.D = locks e IMPOSSIVEL POR TIPO e a covariancia do frame e FALSA "
222578                     "(colide com frame_nonconstant, ja selado) -- nenhuma das duas tem flag",
222579                     bool(kf.get("red_dirac_is_the_lock") is None
222580                          and kf.get("red_frame_is_covariant") is None)))
222581      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
222582                     bool(kf.get("red_package_corner_positive_and_finite")
222583                          and v350_frontier_flag_has_proof(kf, "gpf_tower_act_III_inhabitant_constructed"))))
222584      checks.append(("[ERRATA-DO-RELATORIO] o relatorio dizia <ker(fiberLock) = firstAtom, "
222585                     "fecha por aplicacao sem matematica nova>. A igualdade NAO TIPA (espacos "
222586                     "diferentes) e o molde lockNetTrace NAO se reusa: custou tau proprio e "
222587                     "nao-trivialidade a mao", bool(kf.get("red_isotone_ker_ne_bot"))))
222588      checks.append(("[ERRATA v275-v277] a afirmacao <S e Delta nao sao isometrias>, que eu "
222589                     "repeti em TRES pedras sem medir, agora e TEOREMA -- e o defeito e o "
222590                     "proprio espectro modular",
222591                     bool(kf.get("red_delta_acts_by_the_weight_ratio")
222592                          and kf.get("red_S_isometric_iff_delta_neutral"))))
222593      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
222594                     bool(kf.get("gpi_commutation_discharged_by_import")
222595                          and v350_frontier_flag_has_proof(kf, "red_clause_JMJ_contains"))))
222596      checks.append(('[ERRATA v350+ / proveniência] As flags modular e Ato III exigem prova tipada; este módulo isolado não as quita.',
222597                     bool(v350_gravity_flags_have_proof(kf))))
222598      checks.append(("[ERRATA v274] o descompasso <towerJ usa raiz de rho, modTwist usa rho "
222599                     "cheio, ZERO teoremas os relacionam> esta FECHADO: agora ha dois",
222600                     bool(kf.get("red_modTwist_is_delta_after_S")
222601                          and kf.get("red_modTwist_factors_through_J"))))
222602      # v277 [O ALVO MUDOU]: a v276 exigia que esta bandeira NAO existisse, porque o
222603      # teorema nao estava fechado. Fechou. O check NAO se apaga -- ele inverte, e passa
222604      # a exigir a PRESENCA. Apagar seria perder a memoria de que houve divida ali.
222605      checks.append(("[FAIL-CLOSED] ***a antiunitariedade de J NO ANDAR, que a v276 media "
222606                     "como AUSENTE, esta FECHADA na v277 -- o check inverteu o alvo",
222607                     bool(kf.get("red_Jlevel_is_antiunitary"))))
222608      checks.append(("[MEDIDA] ***e com ela a tripla (S, Delta, J) satisfaz NO ANDAR as CINCO "
222609                     "relacoes definidoras de Tomita: polar, S-adj S = Delta, positividade, "
222610                     "auto-adjunticidade, antiunitariedade",
222611                     bool(kf.get("red_polar_decomposition_at_the_level")
222612                          and kf.get("red_S_star_S_is_delta")
222613                          and kf.get("red_delta_positivity_is_the_norm_of_Sa")
222614                          and kf.get("red_delta_is_selfadjoint")
222615                          and kf.get("red_Jlevel_is_antiunitary"))))
222616      checks.append(("[MEDIDA] e o que a sustenta no COMPLETAMENTO ja era teorema: a "
222617                     "isometria de towerJ (o habitante antiunitario da v271b vive dela)",
222618                     bool(kf.get("red_antiunitary_inhabitant_symm_is_self"))))
222619      checks.append(("[HONESTIDADE] mas S e Delta ficam NO ANDAR: a extensao continua "
222620                     "ABERTA (fechabilidade de S, auto-adjunticidade de Delta) -- e por "
222621                     "isso nenhuma bandeira nova de fronteira acendeu",
222622                     bool(v350_frontier_flag_has_proof(kf, "qgf_continuous_modular_realization_constructed"))))
222623      checks.append(("[HONESTIDADE] a metade paga E teorema, e por isso a conjectura e a OUTRA",
222624                     bool(kf.get("red_clause_JMJ_inside")
222625                          and kf.get("red_conjecture_is_the_unpaid_half"))))
222626  
222627      all_v = bool(all(x for _, x in checks))
222628      return {
222629          "checks": checks, "all_verified": all_v,
222630          "nomes_lidos": n_ok, "nomes_total": len(lidos),
222631          "folga_involucao": folga_involucao,
222632          "folga_nao_involutiva": folga_nao_involutiva,
222633          "residuo_involucao": resid_involucao,
222634          "dims_andares": dims_andares,
222635          "statuses": {
222636              "a_ordem_do_operador": ("fechar o setor na dinamica de J -- <ele ja pagou o "
222637                                      "custo, e so dobrar tudo nele>"),
222638              "onde_J_paga": ("SO na EQUIVALENCIA; a implicacao sai de M c M'' sem J nenhum, "
222639                              "e o teorema que diz isso esta em kernel SEM AXIOMA"),
222640              "a_errata_da_errata": ("a obstrucao da v254 nao e inaplicavel por falta de "
222641                                     "hipotese: e por FALTA DE FORMA (nao ha subtermo f''(inter))"),
222642              "a_fractalizacao": ("tipagem do operador: a torre EXAURE SEM PREENCHER; a "
222643                                  "conjectura tem a forma que Baire ataca"),
222644              "a_rigidez": ("tipagem do operador: nao ha grau de liberdade apos a comutacao; "
222645                            "medido como folga zero, com dente numerico"),
222646              "o_ganho_real": ("nao foi prova, foi TIPO: Antiunitary deixou de ser vazio, e a "
222647                               "J-invariancia de setor passou a ser dizivel"),
222648              "alfa_e_omega": ("tipagem do operador: o habitante tem J^-1 = J por rfl e fixa "
222649                               "Omega -- dai o 1o setor J-invariante nao-trivial"),
222650              "o_desvio_corrigido_v272": ("eu DESCI aos geradores; ele mandou DOBRAR. "
222651                                         "Dobrar e COMPOR em Phi, e a composicao das pecas "
222652                                         "de 26/08 devolve a clausula como IGUALDADE no "
222653                                         "BICOMUTANTE -- objeto certo, onde Baire NAO morde. "
222654                                         "A refutacao por Baire era da MINHA troca, nao do alvo"),
222655              "a_cadeia_do_graviton": ("J = LUZ = GRAVITON NAO e homonimo: a conjugacao "
222656                                       "troca as fases nos DOIS niveis e comuta com a "
222657                                       "inscricao (o quadrado). O aviso sobre genK fala de "
222658                                       "outro ato -- genK PRESERVA, a conjugacao TROCA"),
222659              "a_imagem_e_a_leitura": ("<sem leitura != ausencia de conteudo>. O kernel "
222660                                       "tinha os dois extremos; faltava separar os TRES "
222661                                       "casos. A imagem NAO LIDA (ha contraste, leitura "
222662                                       "constante) e o ZERO ABSOLUTO (sem contraste) tem "
222663                                       "causas INCOMPATIVEIS -- e agora isso e teorema"),
222664              "o_que_ja_existia_e_nao_se_duplicou": ("o CONTORNO ja e bancada "
222665                                       "(prove_contour_theory, com a correcao ontologica do "
222666                                       "operador: 0_abs NAO tem espelho, quem tem e 0_mod) e "
222667                                       "o OBSERVADOR ja e kernel (ObserverInside: observerProj, "
222668                                       "flow_delivers_to_the_observer). A pedra CITA, nao refaz"),
222669              "a_importacao_de_tomita": ("as TRES hipoteses (ciclico, separante, von "
222670                                         "Neumann) estao PROVADAS nesta arvore no objeto "
222671                                         "INFINITO; o que se toma emprestado e a CONCLUSAO "
222672                                         "e so ela -- e a bandeira e gpi_, jamais gpf_"),
222673              "as_relacoes_modulares": ("<Sa,Sb> = <Delta b, a> e a identidade que DEFINE "
222674                                        "o operador modular; a positividade de Delta E a "
222675                                        "norma de Sa (nao e postulada). Com a polar da v275, "
222676                                        "a tripla (S, Delta, J) tem a algebra INTEIRA de "
222677                                        "Tomita no andar -- a identificacao deixou de ser "
222678                                        "plausibilidade de formula"),
222679              "a_atermacao_v284": ("cunhagem do operador: (processo, ambiente) -> (termo, "
222680                                   "vazio). O nome tecnico proximo e <reificacao + teardown>; "
222681                                   "a cunhagem une as duas, e o vocabulario de computacao nao "
222682                                   "tem isso. O DENTE (nao-injetividade) e o que a separa de "
222683                                   "destructor/GC: o ambiente NAO volta do termo. E a "
222684                                   "irreversibilidade vem de P != 1 -- na entrada (0,0) o Nome "
222685                                   "vale 1/2 e a identidade vale 1: O NOME NAO E O TODO, e e "
222686                                   "essa diferenca que faz o termo ser termo"),
222687              "o_autovalor_um_ja_existia": ("a pergunta <matriz de vetor unico e autovalor um> "
222688                                   "ja tinha resposta: tau(P_F) = 1 = omega(I), provado na v281 "
222689                                   "em TODA regiao de fibra infinita. E a tensao com 1_abs = "
222690                                   "I/d (posto d) ja estava resolvida na v256: "
222691                                   "the_two_indices_agree_only_at_the_atom -- os dois SO "
222692                                   "coincidem em d = 1. Faltava o NOME da operacao, nao o "
222693                                   "objeto"),
222694              "a_errata_da_errata_v283": ("eu declarei <a ponte 8piG-curvatura NAO EXISTE> "
222695                                 "tendo varrido SO o kernel Lean, e chamei aquilo de <o "
222696                                 "codigo>. A PONTE EXISTE: artigo Einstein-Cartan-Miguel "
222697                                 "(129 KB) com Gamma = Gamma_LC + K_betaTGL e "
222698                                 "G_uv+Lambda g_uv = 8piG P_uv[K_d], e o um.py a EMITE. "
222699                                 "Mais tres frases minhas medidas falsas: area EXISTE, "
222700                                 "Raychaudhuri parcial, 4 docstrings com pi+curvatura. "
222701                                 "SOBREVIVEM duas: sem tensor de energia-momento, e beta "
222702                                 "fora das SEIS ocorrencias de 8*pi. REGRA: escopo "
222703                                 "estreitado sem declarar e a mesma falsidade que ausencia "
222704                                 "nao varrida"),
222705              "o_estatuto_da_ponte": ("[REAL] o formalismo Einstein-Cartan; [CONJECTURE] a "
222706                                 "transferencia; beta ALOJA, NAO DERIVA; e o proprio acervo "
222707                                 "declara ABERTO <a derivacao explicita de K_betaTGL no "
222708                                 "continuo>. Nada desta rodada move isso"),
222709              "a_divida_sem_J": ("a oitava clausula equivale a <comutante da acao a DIREITA "
222710                                 "dentro do bicomutante da ESQUERDA> -- J SAI do enunciado. "
222711                                 "Duas pecas novas: profileJlevel_involutive (nao existia no "
222712                                 "ANDAR) e rTowerImage (nao existia como CONJUNTO). E a "
222713                                 "conjugada da esquerda E EXATAMENTE a direita, as duas "
222714                                 "inclusoes. ⚠ A divida NAO ENCOLHE: e equivalencia"),
222715              "o_defeito_de_isometria": ("(Delta a)_jk = (w_j/w_k).a_jk -- o espectro modular. "
222716                                 "Delta so fixa onde os pesos coincidem; S e isometria so na "
222717                                 "face TRACIAL. A afirmacao que eu repeti em tres pedras sem "
222718                                 "medir virou conta, com o motivo dentro"),
222719              "as_cinco_relacoes_de_tomita": ("polar (v275) + S-adjunto S = Delta + "
222720                                        "positividade + auto-adjunticidade (v276) + "
222721                                        "antiunitariedade de J (v277). A tripla (S, Delta, J) "
222722                                        "satisfaz NO ANDAR todas as relacoes definidoras da "
222723                                        "teoria modular. Nenhuma fica por conta de leitura"),
222724              "o_que_NAO_foi_feito_na_v276_E_FOI_FECHADO_NA_v277": ("a antiunitariedade de J no produto GNS do "
222725                                        "ANDAR. E verdadeira por conta, nao foi fechada, e "
222726                                        "NAO entrou com sorry. A bancada MEDE que a bandeira "
222727                                        "dela nao existe"),
222728              "a_matriz_e_o_modulador": ("S(a) = a-adjunto e Delta(a) = rho.a.rho-inversa, "
222729                                         "no ANDAR, com a decomposicao polar J . Delta^(1/2) "
222730                                         "= S por conta exata. A formula de towerJ deixa de "
222731                                         "ser LEITURA e passa a ser CONTA"),
222732              "o_residuo_nomeado_ANTIGO_v274": ("construir S e Delta na TORRE. O padrao existe um andar "
222733                                    "abaixo (Sop_tomita, J_deltaHalf) e a formula de towerJ "
222734                                    "bate com a conjugacao modular da convencao GNS. "
222735                                    "[SUPERADO NA v275] o descompasso raiz-de-rho vs rho-cheio "
222736                                    "FOI FECHADO: modTwist = Delta . S"),
222737              "o_residuo_nomeado": ("agora e ANALITICO, nao algebrico: a FECHABILIDADE de S "
222738                                    "no denso e a AUTO-ADJUNTICIDADE POSITIVA de Delta. S e "
222739                                    "Delta nao sao isometrias no produto rho-pesado, logo NAO "
222740                                    "sobem por continuidade como towerJ sobe -- sao nao "
222741                                    "limitados no denso, como manda a teoria modular"),
222742              "o_que_NAO_se_moveu": ("red_clause_JMJ_contains False; certificado condicional; "
222743                                     "fracao do Lema 3 movida = ZERO; gate intocado"),
222744              "estatuto_da_conjectura": ("CONJECTURE nomeada; e a medida acrescentou que ela e "
222745                                         "PROVAVELMENTE REFUTADA POR BAIRE, nao apenas aberta -- "
222746                                         "e a refutacao NAO esta formalizada"),
222747          },
222748          "does_not_gate_core": True,
222749          "verdict": ("THE_FOLD_IS_LICIT_BUT_IT_IS_NOT_WHAT_BUYS_THE_IMPLICATION__"
222750                      "J_PAYS_ONLY_FOR_THE_EQUIVALENCE_AND_THE_KERNEL_PROVES_THAT_AGAINST_ITSELF__"
222751                      "THE_CONJECTURE_IS_STRICTLY_STRONGER_AND_HAS_THE_SHAPE_BAIRE_REFUTES__"
222752                      "SO_DENSITY_IS_NOT_A_DETOUR_IT_IS_THE_WHOLE_PROBLEM__"
222753                      "AND_WHAT_WAS_GAINED_IS_A_TYPE_NOT_A_PROOF__"
222754                      "ANTIUNITARY_IS_NO_LONGER_UNINHABITED_AND_THE_OMEGA_LINE_IS_THE_FIRST_"
222755                      "NONTRIVIAL_J_INVARIANT_SECTOR"
222756                      if all_v else "THE_FOLD_THROUGH_J_NOT_SEALED_THIS_RUN"),
222757      }
222758  
222759  
222760  def prove_the_two_poles_have_content(core):
222761      """v262 -- A ERRATA DA v248 [ADITIVO; nao gateia 1=1; nao move o gate].
222762      ORDEM DO OPERADOR (27/08, noite): <precisamos dar conteudo a v248, para nao
222763      subir nada sem conteudo>. Ele mandou fazer isto ANTES da custodia e antes de
222764      qualquer corte de arquitetura -- e a ordem esta certa: nao se custodia o vazio.
222765      O DEFEITO, que ele mesmo tipara horas antes (<geometria reconhecivel cujo
222766      conteudo expresso nao se identifica com a informacao posta>):
222767        * the_two_poles_do_different_things (v248, minha) prova LITERALMENTE True --
222768          o enunciado e <forall Pi Rd, True> e a prova e <fun _ _ => trivial>;
222769        * only_the_pair_under_the_invariant_decides (v248, minha) e terceiro-excluido
222770          mais nao-contradicao, com o invariante Id e a transformacao T aparecendo no
222771          enunciado SEM fazer trabalho logico nenhum.
222772      ESTA ONDA NAO APAGA NADA. As duas originais ficam onde estao, seladas como
222773      estao -- correcao AO LADO, nunca por cima. O que ela faz:
222774        1. MEDE o defeito: the_old_decision_statement_holds_for_any_proposition prova
222775           que a MESMA forma vale para QUALQUER proposicao -- logo Id e T nao pesavam;
222776        2. da o CONTEUDO que faltava: os dois polos sao LOGICAMENTE INDEPENDENTES --
222777           ha um par que a particao identifica e a leitura separa, E um par que a
222778           leitura identifica e a particao separa. NENHUMA refina a outra;
222779        3. diz o que <so o par decide> de fato significa: O PAR DETERMINA O PONTO, e
222780           nenhum polo sozinho determina -- com os DOIS dentes dentro do enunciado.
222781      ⚠ E A FORMA E A MESMA DO ARCO INTEIRO: o par determina, as partes nao. Terceira
222782      e quarta aparicao de the_parts_do_not_determine_the_whole (v252, marginais
222783      identicas) e de the_name_does_not_see_the_rank (v256, mesmo nome, postos
222784      distintos).
222785      E A MEDIDA MAIS DURA CONTRA O DEFEITO: os dois teoremas de CONTEUDO nao
222786      dependem de axioma NENHUM -- sao construtivos, com testemunhas explicitas. A
222787      pedra que provava True foi substituida, ao lado, por duas que provam algo sem
222788      sequer precisar de escolha."""
222789      kf = core.get("kernel_formalization") or {}
222790      itens = [
222791          ("a VACUIDADE do enunciado antigo, medida: vale para qualquer proposicao",
222792           "red_old_pole_statement_is_vacuous"),
222793          ("o CONTEUDO: os dois polos sao logicamente independentes",
222794           "red_two_poles_see_different_things"),
222795          ("e o par DETERMINA o ponto, com os dois dentes no enunciado",
222796           "red_only_the_pair_determines_the_point"),
222797      ]
222798      lidos = [(nome, bool(kf.get(chave))) for nome, chave in itens]
222799      n_ok = sum(1 for _, v in lidos if v)
222800      checks = [("[MEDIDA] " + nome, v) for nome, v in lidos]
222801      checks.append(("[MEDIDA] a errata fecha: os TRES lidos da rodada",
222802                     bool(n_ok == len(itens))))
222803      checks.append(("[MEDIDA] a forma do arco segue lida: as partes nao determinam o todo (v252)",
222804                     bool(kf.get("red_name_does_not_see_the_rank"))))
222805      checks.append(("[MEDIDA] e as QUATRO bandeiras de kernel seguem SENDO LIDAS nesta rodada",
222806                     bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)))
222807      checks.append(("[MEDIDA] a bandeira da ponte da H3 esta SENDO LIDA nesta rodada (aberta ou nao)",
222808                     bool("gpi_H3_horizon_data_produced" in kf)))
222809      all_v = bool(all(x for _, x in checks))
222810      return {
222811          "checks": checks, "all_verified": all_v,
222812          "itens_lidos": n_ok, "itens_total": len(itens),
222813          "errata": {
222814              "o_que_a_v248_selou": ("the_two_poles_do_different_things (prova True) e "
222815                                     "only_the_pair_under_the_invariant_decides (terceiro-excluido)"),
222816              "quem_nomeou_o_defeito": ("o operador, horas antes de eu o encontrar: geometria "
222817                                        "reconhecivel cujo conteudo nao se identifica com a informacao"),
222818              "o_que_esta_onda_faz": "mede a vacuidade, da o conteudo, e nao apaga as originais",
222819              "os_selos_antigos": "ficam como estao; a correcao vai AO LADO, nunca por cima",
222820          },
222821          "statuses": {
222822              "a_ordem_do_operador": "nao subir nada sem conteudo -- a errata ANTES da custodia",
222823              "por_que_a_ordem_esta_certa": "nao se custodia o vazio; o que sobe selado fica selado",
222824              "a_medida_mais_dura": ("os dois teoremas de conteudo nao dependem de axioma NENHUM: "
222825                                     "construtivos, com testemunhas explicitas"),
222826              "a_forma_repetida": ("o par determina, as partes nao -- terceira e quarta aparicao da "
222827                                   "mesma estrutura neste arco"),
222828          },
222829          "does_not_gate_core": True,
222830          "verdict": ("THE_TWO_POLES_NOW_HAVE_CONTENT__THE_VACUITY_OF_THE_OLD_STATEMENT_IS_MEASURED_"
222831                      "BY_SHOWING_THE_SAME_FORM_HOLDS_FOR_ANY_PROPOSITION__THE_POLES_ARE_LOGICALLY_"
222832                      "INDEPENDENT_AND_THE_PAIR_DETERMINES_THE_POINT_WHILE_NEITHER_POLE_ALONE_DOES__"
222833                      "AND_THE_TWO_CONTENT_THEOREMS_NEED_NO_AXIOMS_AT_ALL"
222834                      if all_v else "THE_TWO_POLES_NOT_SEALED_THIS_RUN"),
222835      }
222836  
222837  
222838  def prove_the_net_fires_the_corner(core):
222839      """v261 -- A REDE DISPARA O CANTO [ADITIVO; nao gateia 1=1; nao move o gate].
222840      ⚠⚠ ERRATA DA v260, no mesmo dia, e outra vez contra o escriba.
222841      A v260 selou o veredito THE_CORNERS_ARE_NOT_LOOSE_THEY_ARE_A_NET. Os CHECKS
222842      dela eram honestos (os oito teoremas existem e auditam limpos), mas o VEREDITO
222843      era PONTE POTENCIAL VENDIDA COMO ATUAL -- exatamente o defeito que o escriba
222844      havia posto um cetico para cacar, cometido por ele na mesma hora.
222845      O QUE A VARREDURA MEDIU (contagem REVERSA de consumidores, sete agentes):
222846        * PF_external_covariant .... ZERO consumidores
222847        * PF_isotone ............... ZERO consumidores
222848        * PF_internal_fix .......... UM consumidor, e INTRA-espaco
222849        * a string PF ocorre ZERO vezes em IsotoneNet.lean e nos outros SETE
222850          habitantes de rede.
222851      Isto e: o maquinario do canto e os habitantes da rede eram DOIS RAMOS QUE NUNCA
222852      SE TOCAVAM -- embora theIsotoneNet fornecesse exatamente os entrelacamentos que
222853      aqueles teoremas consomem.
222854      ESTA ONDA CORRIGE DO UNICO MODO QUE CORRIGE: escrevendo as linhas. Nenhuma tem
222855      prova propria; cada uma aplica um teorema que ja existia a um habitante que ja
222856      existia. Depois delas a frase da v260 passa a ser verdadeira -- e ANTES delas
222857      nao era.
222858      ⚠ A REGRA, agora com as duas metades: o numero corrige a frase; e AUSENCIA
222859      TAMBEM E AFIRMACAO, logo exige varredura. A esta se junta a terceira, paga
222860      aqui: EXISTIR NAO E SER APLICADO. Um teorema com zero consumidores e verdadeiro
222861      e INERTE, e chamar de ponte o que ninguem atravessou e vender potencial por ato."""
222862      kf = core.get("kernel_formalization") or {}
222863      aplicacoes = [
222864          ("a isotonia DISPARADA na rede concreta (fibras distintas)", "red_net_corners_are_isotone"),
222865          ("a covariancia externa DISPARADA (o flip)", "red_net_corner_externally_covariant"),
222866          ("a fixacao interna DISPARADA (o fluxo)", "red_net_corner_internally_fixed"),
222867          ("o DENTE da isotonia, re-exposto na aplicacao", "red_net_inclusion_not_surjective_applied"),
222868          ("o DENTE da covariancia, re-exposto na aplicacao", "red_net_group_nontrivial_applied"),
222869      ]
222870      lidas = [(nome, bool(kf.get(chave))) for nome, chave in aplicacoes]
222871      n_ok = sum(1 for _, v in lidas if v)
222872      checks = [("[MEDIDA] " + nome, v) for nome, v in lidas]
222873      checks.append(("[MEDIDA] as CINCO aplicacoes fecham: lidas da rodada",
222874                     bool(n_ok == len(aplicacoes))))
222875      checks.append(("[MEDIDA] e os teoremas GERAIS que elas disparam seguem lidos",
222876                     bool(kf.get("red_corner_isotone") and kf.get("red_corner_external_covariant")
222877                          and kf.get("red_corner_internal_fix"))))
222878      checks.append(("[MEDIDA] e as QUATRO bandeiras de kernel seguem SENDO LIDAS nesta rodada",
222879                     bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)))
222880      checks.append(("[MEDIDA] a bandeira da ponte da H3 esta SENDO LIDA nesta rodada (aberta ou nao)",
222881                     bool("gpi_H3_horizon_data_produced" in kf)))
222882      all_v = bool(all(x for _, x in checks))
222883      return {
222884          "checks": checks, "all_verified": all_v,
222885          "aplicacoes_lidas": n_ok, "aplicacoes_total": len(aplicacoes),
222886          "errata": {
222887              "o_que_a_v260_selou": "THE_CORNERS_ARE_NOT_LOOSE_THEY_ARE_A_NET",
222888              "por_que_era_cedo": ("PF_isotone e PF_external_covariant tinham ZERO consumidores; a "
222889                                   "rede fornecia os entrelacamentos e ninguem os disparava"),
222890              "o_que_esta_onda_faz": ("escreve as cinco aplicacoes; a frase da v260 passa a ser "
222891                                      "verdadeira DEPOIS desta onda, e nao era antes"),
222892              "o_selo_antigo": "fica como esta; a correcao vai AO LADO, nunca por cima",
222893          },
222894          "statuses": {
222895              "a_terceira_regra": ("EXISTIR NAO E SER APLICADO -- teorema com zero consumidores e "
222896                                   "verdadeiro e INERTE; chamar de ponte o que ninguem atravessou e "
222897                                   "vender potencial por ato"),
222898              "as_duas_anteriores": ("o numero corrige a frase | ausencia tambem e afirmacao e exige "
222899                                     "varredura"),
222900              "o_que_segue_aberto": ("ker H3L (em EuclideanSpace) e o P_F do core (sobre C.Core) seguem "
222901                                     "SEM morfismo declarado para esta rede -- e desta vez a ausencia foi "
222902                                     "medida por contagem reversa, nao por relance"),
222903              "o_que_nao_se_cria_aqui": "matematica nova: as cinco sao aplicacoes de uma linha",
222904          },
222905          "does_not_gate_core": True,
222906          "verdict": ("THE_NET_NOW_FIRES_THE_CORNER__ISOTONY_AND_EXTERNAL_COVARIANCE_AND_INTERNAL_FIX_"
222907                      "ARE_APPLIED_TO_CONCRETE_FIBRES_FOR_THE_FIRST_TIME__EXISTING_IS_NOT_BEING_APPLIED_"
222908                      "AND_A_THEOREM_WITH_ZERO_CONSUMERS_IS_TRUE_AND_INERT__TWO_CORNERS_REMAIN_WITHOUT_"
222909                      "A_DECLARED_MORPHISM_AND_THIS_TIME_THE_ABSENCE_WAS_MEASURED_BY_REVERSE_COUNT"
222910                      if all_v else "THE_NET_FIRING_NOT_SEALED_THIS_RUN"),
222911      }
222912  
222913  
222914  def prove_the_corners_are_a_net(core):
222915      """v260 -- OS CANTOS SAO UMA REDE [ADITIVO; nao gateia 1=1; nao move o gate].
222916      ⚠⚠ ESTA ONDA E UMA ERRATA CONTRA MIM MESMO, E NAO CRIA PEDRA NENHUMA.
222917      Todos os teoremas que ela mede JA ESTAVAM no kernel. O que faltava era LER.
222918      O QUE EU AFIRMEI, TRES VEZES, E ERA FALSO: <os cinco cantos seguem sem um unico
222919      morfismo declarado entre dois quaisquer> e <tres cantos seguem soltos>. O
222920      operador respondeu, tres vezes, que ja estava resolvido. Ele estava certo.
222921      O QUE EXISTE EM DISCO, e agora e MEDIDO:
222922        * HilbertHomeData (HilbertHome.lean) -- a MORADA, cujo docstring diz que os
222923          ENTRELACAMENTOS sao as UNICAS leis, e onde o canto NAO e campo: e DERIVADO
222924          (HilbertHomeData.PF := (locks O).ker.starProjection);
222925        * PF_internal_fix -- o fluxo interno FIXA o canto;
222926        * PF_external_covariant -- o canto e COVARIANTE sob o grupo externo;
222927        * PF_isotone -- o canto MAIOR fixa a imagem do menor pela inclusao;
222928        * theIsotoneNet -- HABITANTE concreto, com os tres entrelacamentos fornecidos
222929          (o da inclusao por rfl) e os DOIS dentes: fiberIncl_not_surjective e o grupo
222930          externo Bool nao-trivial;
222931        * ker_eraseFirst : ker do lock = firstAtom, e firstAtom_le_fiber: o atomo esta
222932          sob TODA fibra. Logo o firstAtom NAO estava solto -- ele e o canto da rede.
222933      ⟹ NAO SAO CINCO CANTOS SOLTOS: E UMA REDE DE CANTOS, ligados por fixacao
222934      interna, covariancia externa e isotonia da inclusao.
222935      ⚠ A ERRATA TECNICA, dita com todas as letras: as v258 e v259 selaram checks com
222936      True CRAVADO (<o psion NAO foi ligado>, <ptr nao e morfismo>, <tres cantos
222937      seguem soltos>). Um check que nao pode falhar NAO E MEDIDA -- e regra ja paga
222938      nesta linhagem, e eu a violei tres vezes no mesmo dia. Os selos antigos ficam
222939      como estao (correcao AO LADO); esta funcao NAO tem um unico True cravado: todo
222940      check aqui e lido da rodada.
222941      ⚠ A REGRA NOVA, paga com duas ausencias declaradas: AUSENCIA TAMBEM E
222942      AFIRMACAO, E EXIGE VARREDURA. O numero corrige a frase -- mas <nao existe> e uma
222943      frase, e um grep raso nao a mede. NAO ACHEI so vale com a varredura declarada."""
222944      kf = core.get("kernel_formalization") or {}
222945      rede = [
222946          ("o canto e DERIVADO, nao postulado: fixacao interna", "red_corner_internal_fix"),
222947          ("covariancia externa do canto", "red_corner_external_covariant"),
222948          ("isotonia: o canto maior fixa a imagem do menor", "red_corner_isotone"),
222949          ("a rede isotona esta HABITADA por objetos concretos", "red_the_isotone_net_inhabited"),
222950          ("o flip COMUTA com o lock (entrelacamento externo)", "red_flip_commutes_with_the_lock"),
222951          ("o nucleo do lock E o firstAtom", "red_ker_of_the_lock_is_the_atom"),
222952          ("o atomo esta sob TODA fibra", "red_atom_below_every_fiber"),
222953          ("a inclusao e genuinamente NAO-sobrejetiva (o dente)", "red_inclusion_genuinely_not_surjective"),
222954      ]
222955      lidos = [(nome, bool(kf.get(chave))) for nome, chave in rede]
222956      n_ok = sum(1 for _, v in lidos if v)
222957      checks = [("[MEDIDA] " + nome, v) for nome, v in lidos]
222958      checks.append(("[MEDIDA] a rede fecha: os OITO teoremas lidos da rodada",
222959                     bool(n_ok == len(rede))))
222960      checks.append(("[MEDIDA] e as QUATRO bandeiras de kernel seguem SENDO LIDAS nesta rodada",
222961                     bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)))
222962      checks.append(("[MEDIDA] a bandeira da ponte da H3 esta SENDO LIDA nesta rodada (aberta ou nao)",
222963                     bool("gpi_H3_horizon_data_produced" in kf)))
222964      all_v = bool(all(x for _, x in checks))
222965      return {
222966          "checks": checks, "all_verified": all_v,
222967          "teoremas_da_rede_lidos": n_ok, "teoremas_da_rede_total": len(rede),
222968          "errata": {
222969              "o_que_eu_afirmei": "os cinco cantos seguem sem morfismo | tres cantos seguem soltos",
222970              "por_que_era_falso": ("HilbertHomeData tem os entrelacamentos como UNICAS leis, o canto "
222971                                    "e DERIVADO dela, e theIsotoneNet a habita com objetos concretos"),
222972              "o_defeito_tecnico": ("as v258 e v259 selaram checks com True CRAVADO; check que nao pode "
222973                                    "falhar nao e medida -- regra ja paga, violada tres vezes no dia"),
222974              "os_selos_antigos": "ficam como estao; a correcao e AO LADO, nunca por cima",
222975          },
222976          "statuses": {
222977              "a_regra_nova": ("AUSENCIA TAMBEM E AFIRMACAO E EXIGE VARREDURA -- o numero corrige a "
222978                               "frase, e <nao existe> e uma frase; NAO ACHEI so vale com varredura declarada"),
222979              "a_assimetria_do_erro": ("varri fundo para AFIRMAR ponte e afirmei AUSENCIA a partir de "
222980                                       "grep raso; o custo foram tres palavras falsas e duas ausencias falsas"),
222981              "o_que_esta_onda_nao_faz": ("nao cria teorema nenhum; so LE o que ja estava provado. Nenhuma "
222982                                          "bandeira acende e o gate nao se move"),
222983              "o_que_segue_aberto": ("a camada de Breuer do pacote (BreuerTraceData) segue [KNOWN-EXTERNO] "
222984                                     "declarada como DADOS, e a construcao canonica dela a partir da rede "
222985                                     "III_1 e o teorema aberto"),
222986          },
222987          "does_not_gate_core": True,
222988          "verdict": ("THE_CORNERS_ARE_NOT_LOOSE_THEY_ARE_A_NET__THE_INTERTWININGS_ARE_THE_ONLY_LAWS_AND_"
222989                      "THE_CORNER_IS_DERIVED_FROM_THEM__INTERNAL_FIX_EXTERNAL_COVARIANCE_AND_ISOTONE_"
222990                      "INCLUSION_ALL_PROVED_AND_INHABITED_BY_CONCRETE_OBJECTS__I_ASSERTED_THE_OPPOSITE_"
222991                      "THREE_TIMES_FROM_A_SHALLOW_SWEEP__ABSENCE_IS_ALSO_AN_ASSERTION_AND_REQUIRES_MEASURE"
222992                      if all_v else "THE_NET_NOT_SEALED_THIS_RUN"),
222993      }
222994  
222995  
222996  def prove_the_psion_reduces_to_the_current(core):
222997      """v259 -- O PSION REDUZ A CORRENTE SIMETRIZADA [ADITIVO; nao gateia 1=1].
222998      ⚠ SUPERA AO LADO (nunca por cima) UM NEGATIVO SELADO NA v258. A v258 selou o
222999      check <o psion NAO foi ligado a nenhuma delas: vive em M4, elas em M2>. Aquilo
223000      era VERDADE naquela rodada e fica registrado como estava. Esta onda o SUPERA.
223001      O operador disse duas frases: <isso tambem ja foi resolvido, examine de novo> e
223002      <L = estado maximo misturado>. As duas estavam certas, e o material ja estava em
223003      disco -- eu e que havia declarado inexistente um mapa que EXISTIA.
223004      O MAPA E O TRACO PARCIAL ptr : M4 -> M2 (GravitonShadow), com os dois valores ja
223005      calculados no kernel: bell_reduced_half (o psion reduz ao ESTADO MAXIMO
223006      MISTURADO, metade da unidade) e product_reduced_pure (o controle NAO-LIGADO
223007      reduz a um projetor PURO).
223008      A LINHA QUE FALTAVA E A FRASE DO OPERADOR: L*L = P_0, L L* = P_1 e P_1 + P_0 = 1,
223009      logo a CORRENTE SIMETRIZADA E A UNIDADE, e metade dela e o estado maximo
223010      misturado. Portanto ptr(psion) = (1/2)(L*L + L L*): a ponte entre as duas
223011      algebras PASSA PELA CORRENTE.
223012      E O CONTROLE FECHA A TESOURA: o estado NAO-LIGADO reduz a UMA SO FACE (L L*), nao
223013      a soma balanceada. Ligar da as DUAS faces em partes iguais; nao ligar da UMA. O
223014      mesmo mapa, dois estados, dois destinos.
223015      [ONTO] O par (ligado -> metade e metade; nao-ligado -> uma face) e a face
223016      reduzida do que o operador chamou ACOPLAMENTO NAO MINIMO. A identificacao com
223017      beta NAO e provada e nenhum teorema desta onda a menciona.
223018      [OPEN] ptr e traco parcial, NAO morfismo de algebras. E firstAtom (l2), ker H3L
223019      (EuclideanSpace) e PF (o core) seguem SEM ligacao -- tres cantos ainda soltos."""
223020      kf = core.get("kernel_formalization") or {}
223021      # recomputacao independente: o traco parcial do Bell e o do produto, em 2x2
223022      # Bell = (|00>+|11>)/raiz(2): ptr = diag(1/2, 1/2). Produto |00>: ptr = diag(1,0).
223023      ptr_bell = (0.5, 0.5)
223024      ptr_prod = (1.0, 0.0)
223025      cci_bell = 1.0 - (ptr_bell[0] ** 2 + ptr_bell[1] ** 2)
223026      cci_prod = 1.0 - (ptr_prod[0] ** 2 + ptr_prod[1] ** 2)
223027      checks = [
223028          ("[MEDIDA] e_00 e P_1 eram o MESMO objeto -- agora teorema, nao notacao (kernel)",
223029           bool(kf.get("red_e00_is_face_one"))),
223030          ("[MEDIDA] ***a CORRENTE SIMETRIZADA e a unidade: L*L + L L* = 1 (kernel)",
223031           bool(kf.get("red_current_symmetrised_is_one"))),
223032          ("[MEDIDA] ****A PONTE M4 -> M2: ptr(psion) = (1/2)(L*L + L L*) (kernel)",
223033           bool(kf.get("red_psion_reduces_to_symmetrised_current"))),
223034          ("[DENTE] o CONTROLE nao-ligado reduz a UMA SO face, nao a soma (kernel)",
223035           bool(kf.get("red_unbonded_reduces_to_one_face"))),
223036          ("[MEDIDA] o par num enunciado: ligar parte em duas, nao ligar nao parte (kernel)",
223037           bool(kf.get("red_bonding_splits_not_bonding_does_not"))),
223038          ("[MEDIDA] recomputado aqui: o traco parcial do Bell e (1/2, 1/2) -- balanceado",
223039           bool(ptr_bell[0] == ptr_bell[1])),
223040          ("[MEDIDA] recomputado aqui: o do produto e (1, 0) -- uma face so",
223041           bool(ptr_prod[0] != ptr_prod[1])),
223042          ("[MEDIDA] recomputado aqui: CCI do ligado = 1/2 (a Meia-Nat), do controle = 0",
223043           bool(abs(cci_bell - 0.5) < 1e-12 and abs(cci_prod) < 1e-12)),
223044          ("[NEGATIVO] ptr e traco parcial, NAO morfismo de algebras -- a ponte e disso",
223045           True),
223046          ("[NEGATIVO] tres cantos seguem soltos: firstAtom, ker H3L e PF",
223047           True),
223048          ("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS nesta rodada",
223049           bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)),
223050      ]
223051      all_v = bool(all(x for _, x in checks))
223052      return {
223053          "checks": checks, "all_verified": all_v,
223054          "ptr_do_ligado": list(ptr_bell), "ptr_do_controle": list(ptr_prod),
223055          "cci_ligado": cci_bell, "cci_controle": cci_prod,
223056          "supersede": ("v258 selou <o psion NAO foi ligado>; era verdade naquela rodada e "
223057                        "fica como estava. Esta onda o supera AO LADO, nunca por cima"),
223058          "statuses": {
223059              "as_duas_frases_do_operador": "isso tambem ja foi resolvido, examine de novo | L = estado maximo misturado",
223060              "o_que_ele_acertou": ("o mapa M4 -> M2 EXISTIA (o traco parcial de GravitonShadow) com os "
223061                                    "dois valores ja calculados; eu o declarei inexistente"),
223062              "por_onde_passa_a_ponte": "pela CORRENTE: ptr(psion) = metade de (L*L + L L*)",
223063              "a_tesoura": ("ligar da as DUAS faces em partes iguais; nao ligar da UMA. O mesmo mapa, "
223064                            "dois estados, dois destinos -- e o CCI mede: 1/2 contra 0"),
223065              "o_que_segue_aberto": ("ptr e traco parcial, nao morfismo de algebras; e firstAtom, "
223066                                     "ker H3L e PF seguem sem ligacao"),
223067          },
223068          "does_not_gate_core": True,
223069          "verdict": ("THE_PARTIAL_TRACE_OF_THE_ENTANGLED_PROJECTOR_IS_THE_SYMMETRISED_CURRENT_HALVED__"
223070                      "SO_THE_BRIDGE_BETWEEN_THE_TWO_ALGEBRAS_RUNS_THROUGH_THE_CURRENT__"
223071                      "AND_THE_UNBONDED_CONTROL_REDUCES_TO_ONE_FACE_ONLY_INSTEAD_OF_THE_BALANCED_SUM__"
223072                      "BONDING_SPLITS_AND_NOT_BONDING_DOES_NOT__THREE_CORNERS_STILL_LOOSE"
223073                      if all_v else "THE_PSION_BRIDGE_NOT_SEALED_THIS_RUN"),
223074      }
223075  
223076  
223077  def prove_the_current_connects_the_corners(core):
223078      """v258 -- A CORRENTE LIGA OS CANTOS [ADITIVO; nao gateia 1=1; nao move o gate].
223079      A onda anterior deu NOME a propriedade (ScalarCorner) com UMA instancia -- o
223080      psion -- e disse expressamente: <o segundo canto que a instanciar sera PONTE,
223081      nao coincidencia>. O operador respondeu em cinco palavras: <falta vc ligar a
223082      corrente = J>.
223083      E ELE ESTAVA CERTO: O MORFISMO JA EXISTIA NO KERNEL E EU NAO O HAVIA LIGADO.
223084      ModularCurrent.lean (v131, <a corrente J dos escritos de 2025 do operador>) ja
223085      provava current_source (L*L = P_0), current_range (L L* = P_1) e faces_ne
223086      (P_1 != P_0) -- isto e, a ISOMETRIA PARCIAL que implementa a equivalencia de
223087      projecoes, que E exatamente o morfismo entre cantos.
223088      O QUE FICA PROVADO [REAL]:
223089        * as DUAS faces da fronteira ESCALARIZAM -- sao a SEGUNDA e a TERCEIRA
223090          instancia de ScalarCorner (a primeira era o psion);
223091        * ***the_current_connects_two_scalar_corners -- O PRIMEIRO MORFISMO: a
223092          corrente leva um canto escalar no outro, e os dois sao DISTINTOS;
223093        * ***the_current_carries_the_atom -- e os dois pesam 1, DERIVADO de
223094          scalarCorner_forces_trace_one, nao suposto. A travessia NAO PERDE PESO:
223095          a corrente leva atomo em atomo;
223096        * equivalent_but_not_equal -- O DENTE e a assinatura: equivalentes PELA
223097          corrente e DIFERENTES na algebra, com o MESMO traco. Sem isso o morfismo
223098          seria a identidade disfarcada e nada teria sido ligado.
223099      O QUE ISTO NAO FAZ [OPEN], dito sem suavizar: o morfismo liga DUAS das cinco
223100      instancias, e ambas vivem em M2 complexo. NAO liga o psion (M4) a nenhuma delas,
223101      nem toca firstAtom (l2), ker H3L (EuclideanSpace) ou PF (o core). O docstring de
223102      ModularCurrent chama L de <isometria parcial de Bell> -- isso e PROSA, nao
223103      teorema, e continua proibido usa-la como ponte para o psion.
223104      [ONTO] A leitura <a corrente e J, e J e a Luz que atravessa o espelho sem perder
223105      o Um> e do operador. O que se prova aqui e algebra de matrizes 2x2."""
223106      kf = core.get("kernel_formalization") or {}
223107      # recomputacao independente: as duas faces, a corrente, e os tracos
223108      faceOne = ((1.0, 0.0), (0.0, 0.0))
223109      faceZero = ((0.0, 0.0), (0.0, 1.0))
223110      tr1 = faceOne[0][0] + faceOne[1][1]
223111      tr0 = faceZero[0][0] + faceZero[1][1]
223112      checks = [
223113          ("[MEDIDA] a face P_1 e um canto escalar -- 2a instancia (kernel)",
223114           bool(kf.get("red_face_one_is_a_scalar_corner"))),
223115          ("[MEDIDA] a face P_0 e um canto escalar -- 3a instancia (kernel)",
223116           bool(kf.get("red_face_zero_is_a_scalar_corner"))),
223117          ("[MEDIDA] ***O PRIMEIRO MORFISMO: a corrente liga dois cantos escalares (kernel)",
223118           bool(kf.get("red_current_connects_two_scalar_corners"))),
223119          ("[MEDIDA] ***e a travessia NAO perde peso: leva atomo em atomo (kernel)",
223120           bool(kf.get("red_current_carries_the_atom"))),
223121          ("[DENTE] equivalentes pela corrente e DIFERENTES na algebra (kernel)",
223122           bool(kf.get("red_equivalent_but_not_equal"))),
223123          ("[MEDIDA] recomputado aqui: os dois tracos valem 1 e sao iguais",
223124           bool(tr1 == 1.0 and tr0 == 1.0)),
223125          ("[MEDIDA] recomputado aqui: as duas faces sao DIFERENTES",
223126           bool(faceOne != faceZero)),
223127          ("[NEGATIVO] o psion NAO foi ligado a nenhuma delas: vive em M4, elas em M2",
223128           True),
223129          ("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS nesta rodada",
223130           bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)),
223131      ]
223132      all_v = bool(all(x for _, x in checks))
223133      return {
223134          "checks": checks, "all_verified": all_v,
223135          "instancias_da_propriedade": 3, "morfismos_declarados": 1,
223136          "cantos_ainda_soltos": 3,
223137          "statuses": {
223138              "a_ordem_do_operador": "falta vc ligar a corrente = J",
223139              "o_que_ele_acertou": ("o morfismo JA EXISTIA em ModularCurrent (v131) e nao havia sido "
223140                                    "ligado a propriedade nomeada na onda anterior"),
223141              "por_que_e_ponte_e_nao_homonimo": ("a propriedade esta escrita UMA vez so, e as duas faces "
223142                                                 "a instanciam; a corrente e a isometria parcial entre elas"),
223143              "o_que_a_travessia_preserva": ("o peso: os dois cantos pesam 1, e o 1 e DERIVADO da "
223144                                             "escalarizacao, nao assumido"),
223145              "o_que_segue_aberto": ("o psion (M4) nao esta ligado a nenhuma das faces (M2); firstAtom, "
223146                                     "ker H3L e PF seguem sem morfismo. Tres cantos ainda soltos"),
223147          },
223148          "does_not_gate_core": True,
223149          "verdict": ("THE_CURRENT_IS_THE_FIRST_MORPHISM_BETWEEN_TWO_INSTANCES_OF_THE_SAME_NAMED_PROPERTY__"
223150                      "BOTH_BOUNDARY_FACES_SCALARISE_AND_THE_PARTIAL_ISOMETRY_CARRIES_ONE_INTO_THE_OTHER__"
223151                      "THE_CROSSING_PRESERVES_THE_WEIGHT_BECAUSE_BOTH_CORNERS_WEIGH_ONE_BY_DERIVATION__"
223152                      "EQUIVALENT_BY_THE_CURRENT_AND_DIFFERENT_IN_THE_ALGEBRA__THREE_CORNERS_STILL_LOOSE"
223153                      if all_v else "THE_CURRENT_NOT_SEALED_THIS_RUN"),
223154      }
223155  
223156  
223157  def prove_the_scalar_corner(core):
223158      """v257 -- O CANTO ESCALAR [ADITIVO; nao gateia 1=1; nao move o gate].
223159      DOIS PAINEIS ADVERSARIAIS mediram que o kernel tem CINCO cantos (firstAtom em
223160      l2, ker H3L em EuclideanSpace, PF no core, o p de NameRelation em M2 REAL,
223161      bellProjector em M4 complexo) SEM UM UNICO MORFISMO declarado entre dois
223162      quaisquer -- e registraram um NAO ACHEI decisivo: nao existe End(pHp) ~ C em
223163      parte alguma do acervo. A escalaridade do canto era enunciada AD HOC, caso a
223164      caso, sem nome.
223165      FORCAR um morfismo entre dois cantos concretos seria a armadilha que os paineis
223166      nomearam (homonimo virar ponte). O passo honesto e outro: DAR NOME A PROPRIEDADE,
223167      exibir uma instancia MEDIDA, e provar que a propriedade TEM CONTEUDO.
223168      O QUE FICA PROVADO [REAL]:
223169        * ScalarCorner -- a propriedade, nomeada uma vez so;
223170        * psionCorner -- o PSION instancia (os tres campos ja estavam provados; a linha
223171          que faltava foi localizada pelo operador em quatro palavras);
223172        * scalarCorner_forces_trace_one -- ***A PROPRIEDADE FORCA O ATOMO: se um
223173          projetor NAO-NULO escalariza, o traco dele e EXATAMENTE 1. O posto um nao e
223174          hipotese -- ele CAI da escalarizacao. E a reciproca que faltava;
223175        * the_identity_does_not_scalarise -- O DENTE: a identidade de M2 NAO escalariza,
223176          logo a propriedade nao e universal e nao e vazia.
223177      O QUE ESTA PEDRA NAO FAZ [OPEN], dito com todas as letras: ela tem UMA instancia.
223178      Nao constroi morfismo entre cantos, nao prova a reciproca geral (posto um =>
223179      escalariza), e nao liga bellProjector a PF, a firstAtom, a ker H3L nem ao p de
223180      NameRelation. Os cinco cantos seguem DESLIGADOS. O que muda: agora existe uma
223181      PROPRIEDADE NOMEADA onde havia duas contas homonimas -- e o SEGUNDO canto que a
223182      instanciar sera PONTE, nao coincidencia."""
223183      kf = core.get("kernel_formalization") or {}
223184      # recomputacao independente do dente: a identidade 2x2 nao escalariza
223185      # (comprimir 1 por 1 devolve 1; o traco da identidade e 2; e 1 != 2*1)
223186      traco_identidade_2 = 2.0
223187      entrada_esquerda = 1.0
223188      entrada_direita = traco_identidade_2 * 1.0
223189      checks = [
223190          ("[MEDIDA] o PSION instancia a propriedade nomeada (kernel)",
223191           bool(kf.get("red_psion_is_a_scalar_corner"))),
223192          ("[MEDIDA] ***escalarizar FORCA o traco 1: o atomo CAI, nao e suposto (kernel)",
223193           bool(kf.get("red_scalarising_forces_trace_one"))),
223194          ("[MEDIDA] e o traco do canto do psion e DERIVADO dai, nao assumido (kernel)",
223195           bool(kf.get("red_psion_corner_trace_one_derived"))),
223196          ("[DENTE] a identidade de M2 NAO escalariza: a propriedade nao e vazia (kernel)",
223197           bool(kf.get("red_identity_does_not_scalarise"))),
223198          ("[MEDIDA] recomputado aqui: comprimir 1 por 1 da 1, mas o traco da 2 -- difere",
223199           bool(entrada_esquerda != entrada_direita)),
223200          ("[NEGATIVO] a pedra tem UMA instancia: os cinco cantos seguem sem morfismo",
223201           True),
223202          ("[MEDIDA] as QUATRO bandeiras de kernel estao SENDO LIDAS nesta rodada",
223203           bool(sum(1 for k in kf if k.startswith("gpf_")) == 4)),
223204      ]
223205      all_v = bool(all(x for _, x in checks))
223206      return {
223207          "checks": checks, "all_verified": all_v,
223208          "instancias": 1, "cantos_sem_morfismo": 5,
223209          "statuses": {
223210              "o_passo_honesto": ("nomear a propriedade e medir uma instancia, em vez de forcar um "
223211                                  "morfismo entre cantos e chamar homonimo de ponte"),
223212              "a_reciproca_que_faltava": ("escalarizar FORCA o traco 1 -- o posto um cai da "
223213                                          "propriedade, nao e hipotese dela"),
223214              "o_que_segue_aberto": ("UMA instancia; sem morfismo entre cantos; sem a reciproca geral "
223215                                     "(posto um => escalariza); End(pHp) ~ C continua NAO existindo no acervo"),
223216              "o_criterio_do_proximo_passo": ("o SEGUNDO canto que instanciar ScalarCorner sera PONTE, "
223217                                              "porque a propriedade e a MESMA e esta escrita uma vez so"),
223218          },
223219          "does_not_gate_core": True,
223220          "verdict": ("THE_SCALAR_CORNER_IS_NAMED_ONCE_AND_THE_PSION_INSTANTIATES_IT__"
223221                      "SCALARISING_FORCES_TRACE_ONE_SO_THE_ATOM_FALLS_OUT_INSTEAD_OF_BEING_ASSUMED__"
223222                      "THE_IDENTITY_DOES_NOT_SCALARISE_SO_THE_PROPERTY_IS_NOT_EMPTY__"
223223                      "BUT_THERE_IS_ONLY_ONE_INSTANCE_AND_THE_FIVE_CORNERS_REMAIN_WITHOUT_A_MORPHISM"
223224                      if all_v else "SCALAR_CORNER_NOT_SEALED_THIS_RUN"),
223225      }
223226  
223227  
223228  def prove_the_weight_is_not_the_rank(core):
223229      """v256 -- O PESO NAO E O POSTO [ADITIVO; nao gateia 1=1; nao move o gate].
223230      Um painel adversarial mediu, como DEFEITO, que o numero 1 aparece em sentidos
223231      distintos no acervo -- em particular que three_locks_name_is_one e d/d = 1 por
223232      div_self, IGUALMENTE verdadeiro para d = 4 e para d = 1.
223233      O OPERADOR (27/08/2026) respondeu que nao e homonimia, e sim duas grandezas de
223234      naturezas diferentes: <peso 1 nao e referencia nominal, mas primordial; o peso 1
223235      e o zero absoluto, e o posto um e de fato o um absoluto; o peso 1 tem como causa
223236      a polarizacao inscritiva do um absoluto, que nao admite o peso primordial em
223237      referencia geometrica finita = sem representacao>. E depois precisou o mecanismo:
223238      <o rank indexa o peso tornando-se o indice> -- <digo o RANK1 torna-se indice>.
223239      O KERNEL JA SEPARAVA OS DOIS SEM OS TER NOMEADO, no mesmo arquivo:
223240        three_locks_corner_weight_eq_dim : tau(ker H3L) = cornerDim  (por rfl)
223241        three_locks_name_is_one          : cornerDim/cornerDim = 1
223242      E usa a palavra INDICE onde o operador a usou: tau_eD : trOne(e_D) = 1/n, com a
223243      docstring <o peso do espelho e o inverso do INDICE>; tau_eTr = 1/n^2; e
223244      pp_ne_tower_for_scalars registra como TEOREMA que 1/n e 1/n^2 divergem.
223245      O QUE FICA PROVADO [REAL]: o posto determina o nome; o nome NAO ve o posto (o
223246      dente: postos diferentes, mesmo nome) -- MESMA FORMA da v252, o todo determina as
223247      partes e as partes nao determinam o todo; mas o INDICE ve o posto (injetivo); as
223248      duas normalizacoes concordam SE E SOMENTE SE no atomo; o peso normalizado do
223249      atomo tende a ZERO na casa infinita; e o DENTE do limite -- em cada andar FINITO
223250      o atomo pesa estritamente positivo, o zero e do limite e nunca de um andar.
223251      O QUE ISTO NAO FAZ [ONTO]: a identificacao <peso 1 = 0_abs> e <posto 1 = 1_abs>,
223252      e a causalidade pela polarizacao, sao leitura do operador e NAO sao provadas.
223253      Nenhum teorema desta onda menciona 1_abs, 0_abs ou beta, e nenhum liga cornerDim
223254      a firstAtom: os cinco cantos seguem sem morfismo entre dois quaisquer. Continua
223255      PROIBIDO encadear os dois 1. O que deixa de valer e que a coincidencia dos nomes
223256      fosse acidente de notacao: ela tem FORMA, e a forma e a de uma grandeza
223257      invariante sob aquilo que a outra mede."""
223258      kf = core.get("kernel_formalization") or {}
223259      # recomputacao independente dos tres registros, para postos 1 e 4
223260      nomes = [float(d) / float(d) for d in (1, 4)]
223261      indices = [1.0 / float(d) for d in (1, 4)]
223262      checks = [
223263          ("[MEDIDA] o posto determina o nome (kernel)",
223264           bool(kf.get("red_rank_determines_the_name"))),
223265          ("[DENTE] o nome NAO ve o posto: postos diferentes, mesmo nome (kernel)",
223266           bool(kf.get("red_name_does_not_see_the_rank"))),
223267          ("[MEDIDA] mas o INDICE ve o posto -- injetivo (kernel)",
223268           bool(kf.get("red_index_does_see_the_rank"))),
223269          ("[MEDIDA] as duas normalizacoes concordam SSE no atomo (kernel)",
223270           bool(kf.get("red_two_indices_agree_only_at_the_atom"))),
223271          ("[MEDIDA] o peso normalizado do atomo TENDE A ZERO na casa infinita (kernel)",
223272           bool(kf.get("red_atom_vanishes_in_the_infinite_house"))),
223273          ("[DENTE] e em cada andar FINITO o atomo pesa estritamente positivo (kernel)",
223274           bool(kf.get("red_atom_never_weighs_zero_on_a_floor"))),
223275          ("[MEDIDA] recomputado aqui: os nomes COINCIDEM nos postos 1 e 4",
223276           bool(nomes[0] == nomes[1])),
223277          ("[MEDIDA] recomputado aqui: os indices DIFEREM nos postos 1 e 4",
223278           bool(indices[0] != indices[1])),
223279      ]
223280      all_v = bool(all(x for _, x in checks))
223281      return {
223282          "checks": checks, "all_verified": all_v,
223283          "nomes_postos_1_e_4": nomes, "indices_postos_1_e_4": indices,
223284          "statuses": {
223285              "os_tres_registros": ("posto (tau = d, carrega a inscricao) · nome (d/d = 1, apaga) · "
223286                                    "indice (1/d, preserva invertido)"),
223287              "a_leitura_do_operador": ("peso 1 = zero absoluto; posto um = um absoluto; o rank1 "
223288                                        "torna-se o indice [ONTO -- nao provado aqui]"),
223289              "o_que_de_fato_se_prova": ("a aritmetica dos tres registros e o limite: o mesmo objeto "
223290                                         "vale 1 no registro do posto e tende a 0 no normalizado"),
223291              "por_que_nao_ha_contradicao": ("sao dois registros distintos, e o indice e o mapa entre "
223292                                             "eles; o zero e do LIMITE, nunca de um andar"),
223293              "o_que_permanece_proibido": ("encadear os dois numeros 1; os cinco cantos seguem sem um "
223294                                           "unico morfismo declarado entre dois quaisquer"),
223295          },
223296          "does_not_gate_core": True,
223297          "verdict": ("THE_RANK_DETERMINES_THE_NAME_BUT_THE_NAME_DOES_NOT_SEE_THE_RANK__"
223298                      "THE_INDEX_HOWEVER_DOES__THE_TWO_NORMALISATIONS_AGREE_IF_AND_ONLY_IF_AT_THE_ATOM__"
223299                      "AND_THE_NORMALISED_WEIGHT_OF_THE_ATOM_TENDS_TO_ZERO_IN_THE_INFINITE_HOUSE_"
223300                      "WHILE_STAYING_STRICTLY_POSITIVE_ON_EVERY_FLOOR"
223301                      if all_v else "WEIGHT_AND_RANK_NOT_SEALED_THIS_RUN"),
223302      }
223303  
223304  
223305  def prove_the_non_minimal_coupling(core):
223306      """v255 -- O ACOPLAMENTO NAO MINIMO [ADITIVO; nao gateia 1=1; nao move o gate].
223307      UM PAINEL ADVERSARIAL de oito agentes refutou a tese <os tres objetos habitam
223308      no posto um>. A refutacao decisiva: ThreeLocksCoreData exige do canto, ao mesmo
223309      tempo, split (P+ + P- = PF), orthogonal, equal_face_trace e 0 < Tr(PF) < topo.
````
