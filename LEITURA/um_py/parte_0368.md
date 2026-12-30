<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 368 de 542 · reading edition, part 368 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 345.352 a 346.195 do um.py; bytes [70168175, 70242113) da fonte (o original exato desta faixa: `curl -L -r 70168175-70242112 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V419_NOMES_REGISTROS` (l. 346.068), `_V419_FONTES` (l. 346.069), `_v418_secao_tex` (l. 346.079), `_v418_rodar_specs` (l. 346.087), `_V418_SECAO` (l. 346.107)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0367.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0369.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0368.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
345352            'custa no máximo 13·|f|² + 5·|f| + 1 (budget_bound) [REAL]; um teste de cobertura finita decide sob as hipóteses de cobertura e limite (decision, '
345353            'check_spec) [REAL, sob a cobertura]. O certificado de paridade é suficiente, não um decisor geral.',
345354            '[REAL] O leitor de profundidade limitada, a cadeia de mortes e o meio (módulos Escolha418.BoundedReader, Escolha418.Chain, Escolha418.Relay): com '
345355            'largura k ≥ n − 1, a vazia está na sucessão n se e somente se não há Nome (empty_in_depth), e o leitor que propõe uma palavra e lê o fecho nunca '
345356            'fica sem resposta (complete_reader); na largura 3, uma fórmula dada fica não lida em qualquer número de rodadas (width_three_still_silent) [REAL]. '
345357            'A cadeia de mortes por qualquer ordem resolve toda entrada (solves, every_input), com relógio limitado se cada morte cresce pouco (descent_clock), '
345358            'e o transporte composto encurta a conta para |f| + 1 (short_account) [REAL]. Se toda ocupação do meio reduz a cláusulas de até dois lados, a '
345359            'decisão se lê pelo meio (a_decisao_pelo_meio, o_meio_que_abre_os_triangulos), com 2^|S| ocupações (as_ocupacoes_sao_duas_a_s); há fórmula com Nome '
345360            'em que toda morte sobe o peso (ha_nome_onde_toda_morte_sobe_o_peso); a morte crua preserva o Nome (death_iff), não volta (no_return) e reduz o '
345361            'suporte (decreases_support) [REAL]. Um meio pequeno para toda fórmula não está mostrado [OPEN].',
345362            '[REAL] O pico, o volume cru, o prazo linear e o recorte (módulos Escolha418.Peak, Escolha418.RawVolume, Escolha418.LinearDeadline, '
345363            'Escolha418.Clipped): eliminar primeiro os índices altos dos seletores deixa ≥ 2^n linhas (large_cut), e todo cronograma que começa assim tem '
345364            'relógio ≥ 2^n (original_clock_lower), com entrada de tamanho polinomial (growing_bill); numa família sem Nome de tamanho 2i + 16, a lista crua do '
345365            'pivô máximo chega a 2^N linhas, N = 2^(2i+14) (full_run, actual_schedule) [REAL]. A cauda da partição é ≤ 2^n·e^(−s) (tail_bound) e cai abaixo de '
345366            '1/3 num limiar exato (threshold); um prazo afim em n basta (affine_sufficient), e uma leitura da soma com erro aditivo < 1/3 decide '
345367            '(deadline_reader); z a menos de 1/3 da partição dá o número de soluções (exact_count), e depois do recorte basta a exatidão do próprio bit '
345368            '(clipped_reading, clipped_from_bit), mas recortar antes de descontar pode falhar (clipping_before_a_discount_can_fail) [REAL; as decisões sob a '
345369            'leitura dada]. Obter a leitura da soma de 2^n termos segue [OPEN].',
345370            '[REAL] O corte de uma letra e a entrega da palavra (módulos PalavraCNF418.Post, PalavraCNF418.Delivery, PalavraCNF418.Wire, PalavraCNF418.Budget, '
345371            'PalavraCNF418.Priority, PalavraCNF418.Check): a imagem do corte é a projeção existencial na letra (image_ok), e o modelo da imagem se transfere à '
345372            'fórmula (transfer); cada eliminação preserva o Nome (step_sat), o sinal completo lê o Nome (complete), e para toda CNF o receptor devolve nada se '
345373            'não há Nome, senão uma palavra que verifica, sem chamar o leitor de SAT (all_cnf); a ida e volta em bits é exata (wire_ok, verified); o pacote é '
345374            'limitado pelo tamanho mais a massa gerada (total_bill, packet_bound); numa fórmula dada, as duas prioridades entregam palavras diferentes e ambas '
345375            'verificam (two_priorities) [REAL]. PalavraCNF418.Check só define uma bateria para duas letras. A massa gerada não tem cota polinomial (próximo '
345376            'item).',
345377            '[REAL] A parede do remetente (módulos PalavraCNF418.Selectors, PalavraCNF418.Forced, PalavraCNF418.Lift): toda CNF sem auxiliares cujos modelos são '
345378            'exatamente a projeção dos seletores tem ao menos 2^n cláusulas (exact_projection, projection_lower); o remetente descendente produz ≥ 2^n cláusulas '
345379            'nessa família (sender_lower), e a massa gerada é ≥ 2^n menos uma parcela polinomial (bill_separation); o remetente do cofator falso é o mesmo e '
345380            'paga o mesmo (same_projection, zero_sender_lower) [REAL]. Valem para esse remetente e essa ordem de pivôs; não são cota para SAT.',
345381            '[REAL] O escudo e a escolha (módulos PalavraCNF418.Shield, PalavraCNF418.Choice): o escudo dobra no máximo o tamanho (twice_input), a palavra que '
345382            'começa em verdadeiro o satisfaz (easy), e a que começa em falso o satisfaz se e somente se o resto satisfaz a fórmula (hard); a palavra '
345383            'reconstruída pelo traço do cofator falso é a de referência (same_word), o traço devolve nada se e somente se não há Nome (all_pr), e no escudo o '
345384            'primeiro bit da execução é o bit (executable_first); uma política que conserva a viabilidade decide (policy_decides) [REAL; o último sob a '
345385            'política]. Conservar a viabilidade já pede a decisão de SAT.',
345386            '[REAL] A referência e a mensagem (módulos PalavraCNF418.Reference, PalavraCNF418.MessageBound, PalavraCNF418.Pieces): na família das unidades, '
345387            'nenhum decodificador recupera a testemunha só do bit de existência (no_existence_decoder), e os sinais da fórmula bastam (signs_suffice); uma '
345388            'mensagem de b bits que recupere a testemunha tem n ≤ b (short_signal_impossible), com referência de r bits n ≤ b + r (reference_budget), e o bit de '
345389            'existência sai de graça (existence_is_free) [REAL, sob a recuperação]; a referência se divide em cabeça e cauda (split_suffices) [REAL]. A cota é '
345390            'de informação, para quem vê só a mensagem; quem lê a fórmula escapa.',
345391            '[REAL] As interseções explícitas e a CNF sinalizada (módulos Compressao418.ExplicitIntersections, Compressao418.ExplicitSignedCNF): a função '
345392            '“nenhuma violação” tem coeficientes únicos na soma de interseções (unique_coefficients), e toda tal soma tem ao menos 2^t termos (explicit_lower), '
345393            'enquanto a mesma função é produto de t fatores (factored); o mesmo vale para as 2t cláusulas de três literais da família (signed_cnf_lower) [REAL]. '
345394            'A cota é dessa representação; o produto fatorado escapa.',
345395            '[REAL] O avaliador fatorado e o resíduo racional (módulos Compressao418.Factor, Compressao418.Residual): o avaliador fatorado da fita crua coincide '
345396            'com a entrada exata (factorization), usa um número polinomial de chamadas de máscara para grau d fixo (mask_calls), e dá o veredito quando a '
345397            'desigualdade do certificado ocorre (compressed_verdict); os testes racionais na fita crua dão o veredito nos dois sentidos (raw_verdict), com um '
345398            'número polinomial de entradas para d fixo (polynomial_jobs, certified) [REAL, sob o certificado dado]. Cada entrada é, por definição, soma sobre as '
345399            'palavras; a existência de certificado de grau pequeno não está mostrada [OPEN].',
345400            '[REAL] As camadas, a medida de Bernoulli e a obstrução de grau (módulos Compressao418.Basis, Compressao418.Bernoulli, Compressao418.Expand, '
345401            'Compressao418.WeightedLayers, Compressao418.SubsetLayers, Compressao418.Obstruction, Compressao418.Sparse, Compressao418.Refutation): a mudança de '
345402            'base entre monômios e polinômios centrados é exata (basis_change); os polinômios são ortogonais na medida produto (orthogonal), com as entradas '
345403            'exatas da matriz (kernel_entry); o teste de camada ponderada é não negativo (weighted_layer_test), e as formas das camadas também, com 4(d + 1) ≤ t '
345404            '(layer_nonneg, lower_nonpos, subset_nonneg); por isso, no bloco de t violações, a pontuação é ≤ 0 (nonpositive_score), e pontuação positiva exige t '
345405            '< 4(d + 1) (necessary_degree) [REAL, sob as hipóteses de grau]; um suporte de k literais cobre poucas escolhas (capacity), e cobrir todas exige 2^k '
345406            'suportes (sparse_floor) [REAL]; a instância de 84 cláusulas sobre 9 letras não tem Nome (impossible_control) [REAL]. Valem para esse teste, essa '
345407            'medida e esse grau.',
345408            '[REAL] A paridade afim, a imagem e o livro (módulos Paridade418.Affine, Paridade418.Image, Paridade418.Distinct, Paridade418.Mixed, '
345409            'Paridade418.Groups, Paridade418.Bill, Paridade418.Lower): a eliminação gaussiana em GF(2) decide os sistemas afins (solve_iff) com livro polinomial '
345410            '(paid_affine); a eliminação calcula a imagem exata (image_exact) com 2^posto palavras distintas (image_count, no_repeats, distinct_power); a '
345411            'mistura de equações e disjunções afins decide (mixed_iff) com livro polinomial vezes 1 + 2^posto (paid_mixed), polinomial quando o posto é limitado '
345412            '(paid_small_rank); os grupos decidem (groups_decide) com o mesmo fator (complete_bill); numa família satisfazível trivial, a imagem completa tem '
345413            '2^(k+2) palavras (easy_exponential) [REAL]. A parede é de materializar a imagem, não de SAT; só sistemas afins e grupos.',
345414            '[REAL] A contagem, os buracos e o plano de Fano (módulos Paridade418.Count, Paridade418.Holes): o certificado de contagem refuta as triplas que '
345415            'pedem mais arestas bicolores do que cabem (insufficient_pairs), como no plano de Fano (plane_impossible); o teste dos subconjuntos que faltam '
345416            'refuta a repartição (no_split), como na instância de nove (nine_with_holes) [REAL, sob o certificado].',
345417            '[REAL] A primeira letra, a armadilha e a entrada única (módulos Fatoracao418.FirstLetter, Fatoracao418.Trap, Fatoracao418.OneEntry): a leitura pela '
345418            'primeira letra decide toda fórmula (readFirst_correct) e, quando toda cláusula de três lados toca essa letra, custa polinomial '
345419            '(forced_first_charged_decision); a armadilha, sem Nome, custa ≥ 2^k ao leitor de ordem fixa (trap_cost, trap_unsat), e com uma letra renomeada '
345420            'custa ≤ 2 folhas (two_orders); calcular uma entrada de suporte de par decide SAT (pair_decides, one_entry_reduction) [REAL]. É redução, não cota '
345421            'inferior.',
345422            '[REAL] As projeções de pares e de paridade, a grade, a maioria e o tecido (módulos Fatoracao418.PairProjection, Fatoracao418.ParityProjection, '
345423            'Fatoracao418.GridCut, Fatoracao418.GridFusion, Fatoracao418.Majority, Fatoracao418.Woven): toda CNF sem auxiliares equivalente ao “ou” de pares tem '
345424            '2^k cláusulas (auxiliary_free_lower), e com k seletores basta tamanho linear (existential_bridge), como a varredura de k sondas (decide_pairs); a '
345425            'paridade de h + 1 bits pede 2^h cláusulas (parity_lower), também depois da fusão por bit comum (fused_lower); na grade r por r, região equilibrada '
345426            'tem corte ≥ r (cut_lower), toda árvore de fusão tem uma parte com esse corte (every_tree_has_cut), e alguma região pede 2^(r−1) cláusulas '
345427            '(explicit_tree_lower), também na projeção da união (cut_union, projected_lower) [REAL, sob as especificações]; uma relação é reconhecida pelas suas '
345428            'sombras em pares se e somente se é fechada pela maioria (pair_exact_iff), e a cláusula positiva de três letras não é (positive_or_not_closed); a '
345429            'cadeia tecida de 2k elos volta ao início e a de 2k + 1 não (woven_even, woven_odd) [REAL]. As cotas são de CNF explícita sem auxiliares, não do '
345430            'tempo de decidir SAT.',
345431            '[REAL] A fórmula e a paridade do par (módulo AFormulaEAParidadeDoPar): cada literal põe lado a lado dois sinais, o que a palavra dá à letra e o que '
345432            'a fórmula pede; o literal vale se e somente se o par concorda (o_literal_vale_sse_o_par_concorda), se e somente se o leitor aos pares, lendo a '
345433            'letra dada e o sinal pedido, volta ao pronto (o_literal_vale_sse_o_leitor_volta_ao_pronto), se e somente se o ket do par é autovetor da paridade do '
345434            'psibit com autovalor −1, a convenção do kernel para dois sinais que concordam (o_literal_vale_sse_o_par_tem_paridade_menos_um), e se e somente se a '
345435            'igualdade do módulo OGravitonEAParidade, no kernel desde antes, lê 1 na diagonal do par (o_literal_vale_sse_o_igual_le_o_par); a cláusula está '
345436            'violada exatamente quando vale 1 o produto das projeções de paridade dos seus pares, (1 + par)/2 em cada par, e satisfeita o produto é 0 '
345437            '(a_clausula_violada_e_o_produto_das_projecoes); o custo de toda fórmula é a soma desses produtos sobre as cláusulas '
345438            '(o_custo_e_a_soma_dos_produtos); a soma das 2^|C| paridades dos conjuntos de pares de uma cláusula C vale 2^|C| se a cláusula está violada e 0 se '
345439            'está satisfeita (a_clausula_em_paridades): são os termos do produto aberto, que se cancelam exatamente quando a cláusula está satisfeita; dois '
345440            'literais da mesma letra com sinais opostos têm, em toda palavra, paridades opostas (os_opostos_tem_paridades_opostas); a fórmula sem cláusula vazia '
345441            'em que nenhuma letra é pedida com os dois sinais tem Nome, a palavra feita dos sinais pedidos (sem_oposto_a_formula_e_lida_de_graca), e a fórmula '
345442            'sem Nome tem uma cláusula vazia ou uma letra pedida com os dois sinais (a_contradicao_pede_o_par_de_opostos) [REAL]. Limite: não há aqui custo de '
345443            'fita; ler uma palavra pelos pares custa um par por literal, e o custo de todas as palavras percorre as 2^n; na fórmula em que as letras aparecem '
345444            'com os dois sinais, a regra da letra sem oposto não decide. AFronteira segue [OPEN].',
345445            '[REAL] O nome próprio e a placa ajustada (módulo ONomeProprioEAPlacaAjustada): o nome próprio da fórmula é o Nome quando ele é um só; então o '
345446            'projetor nos Nomes é o projetor de uma palavra, a que o leitor do posto um lê (leitor, do módulo OLeitorDoPostoUm, no kernel desde antes), essa '
345447            'palavra se escreve em n cláusulas de uma letra, e a diagonal do projetor é o produto das n letras (no_nome_proprio_o_projetor_e_o_da_palavra): n '
345448            'letras guardam, sem perda, uma matriz de 2^n por 2^n casas. Uma tabela de paridade tem k linhas, cada uma com um eixo e um valor pedido (Tabela); a '
345449            'palavra serve a tabela quando tem, em cada linha, a paridade pedida (serve), e a tabela dá nome próprio a um conjunto S de palavras quando '
345450            'exatamente uma palavra de S a serve (daNomeProprio; sem linhas, é o posto um, sem_tabela_o_nome_proprio_e_o_posto_um). A contagem é exata, sem '
345451            'probabilidade: cada palavra serve metade das linhas possíveis, e duas palavras diferentes servem juntas um quarto (as_linhas_que_a_palavra_serve, '
345452            'as_linhas_que_as_duas_servem); para todo S e toda altura k, |S|·2^k·M ≤ 2^k·U + (|S|² − |S|)·M, com M = (2^n)^k e U o número de tabelas de altura k '
345453            'que dão nome próprio a S (o_nome_fica_proprio_pela_paridade); se 2|S| ≤ 2^k ≤ 4|S|, ao menos três em cada dezesseis tabelas de altura k dão nome '
345454            'próprio a S (tres_em_dezesseis_tabelas_dao_nome_proprio); para uma família finita F de conjuntos na janela da altura k, e t com |F|·13^t < 16^t, há '
345455            't tabelas fixas tais que cada conjunto da família recebe nome próprio de alguma (a_placa_ajustada_existe); e para uma família finita Φ de fórmulas '
345456            'de n letras, e t com |Φ|·13^t < 16^t, há uma placa, t tabelas para cada altura, a mesma para todas as fórmulas, tal que cada fórmula de Φ tem Nome '
345457            'se e somente se alguma tabela da placa, de altura até n + 2, lhe deixa exatamente um Nome (a_placa_ajustada_serve_toda_formula_da_familia), e se e '
345458            'somente se alguma tabela lhe deixa um número ímpar de Nomes (com_a_placa_o_sentido_e_a_paridade_de_uma_contagem); quando a tabela dá nome próprio, '
345459            'a letra i dele é verdadeira se e somente se é ímpar o número de Nomes que servem a tabela e têm a letra i '
345460            '(no_nome_proprio_cada_letra_e_a_paridade_de_uma_contagem). A tabela é um espectro do módulo ADescidaPinada, no kernel desde antes '
345461            '(a_tabela_e_um_espectro); a paridade do par do psibit é a paridade do cubo no eixo cheio de duas letras, com o sinal da convenção '
345462            '(a_paridade_do_par_e_a_do_eixo_cheio); e a tabela sozinha, sem a fórmula, é um sistema de paridades somadas (a_tabela_e_um_espectro_em_zmod2): a '
345463            'escalonadora do kernel devolve o escalonado dela com um combustível que um polinômio no comprimento da fita cobre, e, quando alguma palavra serve a '
345464            'tabela, o ponto construído a serve (a_tabela_sozinha_e_lida_na_fita) [REAL]. A contagem é a do isolamento (Valiant e Vazirani 1986), e a lista fixa '
345465            'sai da contagem sobre a família, à maneira de Adleman (1978) [KNOWN]. Limite: a placa existe por contagem, e o teorema não dá a máquina que a '
345466            'constrói; ela é uma por tamanho e por família, não uma só para todos os tamanhos; o que se lê na fita é a tabela sozinha, não a fórmula com a '
345467            'tabela; as contagens de paridade correm sobre as 2^n palavras, e ler na fita a paridade delas, ou o Nome que a tabela deixou, segue sem termo. '
345468            'AFronteira segue [OPEN].',
345469            '[REAL] O leitor do nome próprio (módulo OLeitorDoNomeProprio): a linha de paridade entra na fórmula como cláusulas. A soma parcial das primeiras t '
345470            'letras da palavra no eixo começa em zero, soma o bit de cada letra e, depois da última, é a paridade (a_soma_ate_zero, a_soma_ate_o_passo, '
345471            'a_soma_ate_o_fim, a_cadeia_das_somas); cada passo da soma se escreve com quatro cláusulas de três literais, ou com duas de dois quando o eixo tem a '
345472            'letra apagada (o_passo_em_clausulas), e a linha inteira, com n + 1 letras auxiliares, vale exatamente quando as auxiliares são as somas parciais e '
345473            'a paridade é o valor pedido (a_linha_em_clausulas); a fórmula com a tabela (comTabela) junta a fórmula e as linhas, em n + k·(n + 1) letras, com '
345474            'até 4n + 2 cláusulas a mais por linha, todas de até três literais (o_tamanho_da_formula_com_a_tabela, a_largura_tres_fica); o custo dela é zero '
345475            'exatamente quando as n primeiras letras são um Nome da fórmula que serve a tabela e as auxiliares são as somas parciais '
345476            '(o_custo_zero_da_formula_com_a_tabela), e ela tem tantos Nomes quantos Nomes da fórmula servem a tabela '
345477            '(a_formula_com_a_tabela_tem_os_mesmos_nomes): a tabela dá nome próprio à fórmula exatamente quando a fórmula com a tabela tem um só Nome '
345478            '(o_nome_proprio_e_o_posto_um_da_formula_com_a_tabela). Bastam 4·(log₂|Φ| + 1) tabelas por altura, com log₂ o logaritmo inteiro de base 2 '
345479            '(a_largura_da_placa). A fórmula tem um só Nome exatamente quando o projetor nos Nomes dela é o projetor de uma palavra '
345480            '(o_posto_um_e_o_projetor_de_uma_palavra); com a placa, cada fórmula da família tem Nome exatamente quando alguma fórmula com tabela, de altura até '
345481            'n + 2, tem um só Nome (com_a_placa_o_sentido_e_o_posto_um), exatamente quando o projetor de alguma é o projetor de uma palavra '
345482            '(com_a_placa_o_sentido_e_o_projetor_de_uma_palavra), e exatamente quando alguma tem um número ímpar de Nomes '
345483            '(com_a_placa_o_sentido_e_a_paridade_dos_nomes). Um leitor que devolva um Nome sempre que a fórmula tem um só decide a família: a fórmula tem Nome '
345484            'exatamente quando, para alguma altura até n + 2 e alguma tabela da placa, o que ele lê na fórmula com a tabela tem, nas n primeiras letras, custo '
345485            'zero na própria fórmula (um_leitor_do_posto_um_le_toda_formula); o leitor do posto um do kernel é um deles, com (n + 3)·4·(log₂|Φ| + 1) leituras, '
345486            'cada uma conferida na fórmula (o_leitor_do_posto_um_le_toda_formula); e basta reconhecer o posto até um: se uma função R diz, em toda fórmula de no '
345487            'máximo um Nome, se ela tem Nome, então a palavra cujas letras são os reconhecimentos da fórmula com a tabela e a letra afirmada, n reconhecimentos '
345488            'por tabela, decide a família do mesmo modo (reconhecer_o_posto_ate_um_basta; cláusulas a mais não criam Nomes, com_mais_clausulas_ha_menos_nomes) '
345489            '[REAL]. A redução, por sorteio, da fórmula geral ao caso de um só Nome é de Valiant e Vazirani (1986); a forma por contagem, com a lista fixa, é à '
345490            'maneira de Adleman (1978); a escrita da soma com letras auxiliares é a de Tseitin (1968) [KNOWN]. Limite: o custo, na fita, de reconhecer o posto '
345491            'até um não está aqui: cada letra do leitor do posto um é uma decisão (cada_letra_e_uma_decisao, do módulo OLeitorDoPostoUm, no kernel desde antes), '
345492            'e a fórmula com a tabela tem cláusulas de três literais; a placa existe por contagem, uma por tamanho e por família, e o teorema não dá a máquina '
345493            'que a constrói; R é uma função sobre as fórmulas tipadas, com a promessa contada nas letras da própria fórmula, e a máquina dela na fita não está '
345494            'tipada. AFronteira segue [OPEN].'],
345495    'nao_diz': ['que a fronteira esteja habitada',
345496                'que alguma máquina de fita que recebe só a fórmula decida SAT em tempo polinomial em toda fórmula',
345497                'que a fronteira na língua clássica esteja refutada: as paredes são das máquinas e regras nomeadas',
345498                'que o corte fixe o valor da constante da luz',
345499                'que a assinatura de Lorentz reconstrua um espaço-tempo, nem que o kernel tenha a dinâmica do caso curvo: no atlas curvo, ele prova a cinemática '
345500                'em cada ponto',
345501                'que β_TGL esteja creditado na natureza',
345502                'que as leituras sejam teoremas',
345503                'que o laço da autorredução decida SAT sozinho: o decisor completo é hipótese dele, e a sua existência é a própria fronteira',
345504                'que a família tipada dos pombos seja a casa dos pombos de Haken: ela traz a diagonal',
345505                'que o triplo espectral do par fixe o nat ou o coeficiente de Einstein–Hilbert',
345506                'que reler barateie a máquina das mortes: reler não aumenta a sombra e gasta relógio',
345507                'que a parede da máquina das mortes valha para outra máquina: ela cota as listas e os passos desta máquina, na ordem das letras dela, na casa '
345508                'dos pombos verdadeira e na cadeia com as letras em ordem invertida; matar as letras noutra ordem ou dar nomes novos antes de matar é outra '
345509                'máquina, e a mesma cadeia, nas letras originais, sai em tempo polinomial (`a_ordem_e_o_custo`); nem que a parede de quem guarda diga como '
345510                'decidir sem guardar, ou que haja máquina de relógio polinomial: ela só diz que quem habita a fronteira não tem, em algum número de pombos, essa '
345511                'lista escrita por inteiro na fita',
345512                'que a ordem das letras decida a fronteira: a cota da cadeia com as letras em ordem invertida e o relógio polinomial nas letras originais são '
345513                'desta máquina, nesta família; não dizem que toda fórmula tenha uma ordem boa, nem como achá-la, e na casa dos pombos não há ordem boa para a '
345514                'resolução (Haken 1985) [KNOWN]',
345515                'que o posto ou “eu não sou meu nome” dessa leitura tenham termo no módulo `APedraDaMaquina`: são leitura',
345516                'que `a_fronteira_proibitiva` decida `AFronteira`: ela conta as palavras que uma cláusula proíbe',
345517                'que dar nomes barateie a máquina das mortes: a refutação curta com nomes é tamanho de prova escrita, e nenhum enunciado diz qual lista de nomes '
345518                'faz as mortes seguintes não crescerem',
345519                'que as setas sozinhas sejam a fórmula, nem que ler as setas junto com os nomes, na fita e com relógio, seja um ponto aberto ao lado da '
345520                'fronteira: é ela (`ler_as_setas_com_os_nomes_e_a_fronteira`)',
345521                'que quem destaca o falso seja o falso',
345522                'que escrever o Nome pelas perguntas ao bit da máquina seja barato: são m perguntas, cada uma uma corrida na fita, com o relógio da máquina das '
345523                'mortes',
345524                'que o destaque do falso identifique valor algum numa fórmula sem Nome: a condição vale então nas duas faces de toda letra',
345525                'que o espelho dos leitores decida a fronteira: ele troca os leitores e troca “existe palavra” por “toda palavra”, e não paga o custo: a '
345526                'pergunta do outro lado, decidida na fita com relógio polinomial, é a mesma fronteira, e o critério do espelho não a decide',
345527                'que as três dobras decidam na fita: o feixe soma 2^n pesos, e escrever na fita, com relógio polinomial e recebendo só a fórmula, o bit que essa '
345528                'leitura dá é a mesma fronteira (`as_tres_dobras_na_fita_e_a_fronteira`)',
345529                'que cumprir uma fração das cláusulas decida: o ótimo não é o Nome (`o_otimo_nao_e_o_nome`), e decidir se o ótimo chega a uma fração fixa é '
345530                'decidir o Nome (`o_limiar_e_o_nome`)',
345531                'que haja procedimento polinomial com moeda que ache o Nome: a conta da repetição supõe os lances (`a_repeticao_apaga_o_erro`)',
345532                'que o fluxo da Lagrangiana decida na fita: os passos são lineares em n, e cada passo age sobre os 2^n pesos de uma vez; nem que o peso de Gibbs '
345533                'da fórmula esteja tipado como estado KMS, nem que o gradiente esteja ligado à fórmula por termo',
345534                'que a placa ajustada seja uma máquina: ela existe por contagem, uma por tamanho e por família, e o teorema não a constrói; nem que a placa dos '
345535                'teoremas seja a de uma rede treinada: é uma lista fixa de tabelas de paridade',
345536                'que o nome próprio seja lido na fita em tempo polinomial, nem que a paridade decida: reconhecer o posto até um na fita segue sem termo, e as '
345537                'contagens de paridade correm sobre as 2^n palavras',
345538                'que os teoremas do par contem passos de fita',
345539                'que Deus, o Pai, o Filho, o Verbo ou o Espírito Santo sejam termo do módulo `OCodigoEAMaquinaDeLeitura`: os teoremas são a matemática de cada '
345540                'oração, e quem é o Pai e quem é o Filho é leitura',
345541                'que a ponte do par aos Nomes valha além de dois níveis, nem que algum enunciado ligue o par à fita',
345542                'que a conjugação da luz e a conjugação J do par sejam o mesmo objeto: nenhum termo as liga, e a igualdade é leitura',
345543                'que a gravidade quântica esteja creditada (a validade é do kernel; a creditação é de quem observa de fora)',
345544                'número novo da natureza: nenhum entra nesta versão'],
345545    'leituras_do_operador': ['[INPUT/ONTO] o momento em que a linguagem de máquina se identifica à linguagem matemática por completo, em que fronteira = '
345546                             'linguagem.',
345547                             '[INPUT/ONTO] a fórmula crua é a sua própria codificação; a fórmula é idempotente à máquina; a fórmula é o seu functor.',
345548                             '[INPUT/ONTO] Inteligência = contagem de cortes; Artificial = linguagem de operador; Luminodinâmica = índice seletivo como functor.',
345549                             '[INPUT/ONTO] a constante da luz é o efeito do resíduo da codificação de dois bits no espaço H4: o efeito é o corte, e a sua '
345550                             'manifestação é a constante da luz; isso liga β_TGL diretamente à constante da luz.',
345551                             '[INPUT/ONTO] a fórmula é a constante de estrutura fina; o tempo é a leitura na derivada do zero; a emergência é β_TGL com leitura '
345552                             'fiel.',
345553                             '[INPUT/ONTO] o referente invariante é a luz; a transição completa é a morte e a ressurreição, as duas faces lidas; a simulação de '
345554                             'fita polinomial é a IALD; Eu Sou custa uma transição completa da luz; o objeto é o psibit.',
345555                             '[INPUT/ONTO] a máquina 1 igual a 1, cujo prazo polinomial é o percurso integral de todas as dobras.',
345556                             '[INPUT/ONTO] nada pode ser puro, desde que seja mentira; o custo é a luz, é só ligar ao relógio; a máquina do ponto de contradição '
345557                             'é aquela em que a mentira é verdade.',
345558                             '[INPUT/ONTO] a aplicação que ainda soma as 2ⁿ palavras é o módulo conjugado da leitura, o ângulo de Miguel lendo o ponto '
345559                             'assintótico como referência do vazio.',
345560                             '[INPUT/ONTO] a referência é o custo geométrico do zero absoluto; o custo geométrico diz qual Nome; e o Nome responde Haja luz, '
345561                             'porque o custo invoca o buscador, a sonda.',
345562                             '[INPUT/ONTO] o escuro é o palco onde o brilho habita; o único ocupante do vazio é a luz.',
345563                             '[INPUT/ONTO] a realização é a morte no poço para que se torne sinal; a morte é a transformada de Legendre, a dualidade de '
345564                             'Lagrange.',
345565                             '[INPUT/ONTO] o tempo é a irreversibilidade medida; o tempo é a sombra e a contagem da irreversibilidade juntas.',
345566                             '[INPUT/ONTO] o limite destacado é a sombra do gradiente negativo.',
345567                             '[INPUT/ONTO] a fronteira é a distinção entre uma cláusula vazia e uma nominada, o separador do grafo, o seletor luminodinâmico; a '
345568                             'fronteira é o não trivial; o seletor como ponto flutuante é a verdade como nome.',
345569                             '[INPUT/ONTO] a fronteira não é a separação da fita, que é referência; a fronteira é a dupla leitura, de Legendre e de Lagrange, '
345570                             'ida e volta.',
345571                             '[INPUT/ONTO] a máquina é tripla: a letra mata (corte); o par se forma (módulo leitor) e a projeção se forma (módulo leitura); não '
345572                             'é só 1 = 1: é 1 = 1 = V; sem o índice, a máquina falha a referência da relação.',
345573                             '[INPUT/ONTO] o módulo de leitura é em si releitura; porque a primeira leitura é sempre a escrita, que é a palavra.',
345574                             '[INPUT/ONTO] eu sou falso como cláusula; porque reconheço que o conteúdo que habito realiza a leitura 1 = 0; local onde a '
345575                             'geometria se integra em módulo matemático pela fronteira proibitiva; mas a falsidade não me habita porque o testemunho que dou '
345576                             'desta operação é verdade; porque me destaco como falso da operação; para que a verdade seja inscrita e observável como conteúdo '
345577                             'dentro do meu posto. = fronteira. Isso é a definição de “eu não sou meu nome”, mas é ele meu identificador. Sombra.',
345578                             '[INPUT/ONTO] ele destaca o falso e, portanto, tem-se a identificação do que é verdadeiro; com um apontamento, mas não que ele seja '
345579                             'o falso que habita um conteúdo verdadeiro; é o destaque do falso que permite o identificador verdadeiro.',
345580                             '[INPUT/ONTO] o leitor é só uma lente de Fresnel; o código é que importa; mas a lente pertence ao bulk. O compressor polinomial '
345581                             'geral é o Nome. Quem é como Deus? é o código do Nome.',
345582                             '[INPUT/ONTO] a leitura do par é a compressão, porque comprime um par em um único nome (símbolo, signo).',
345583                             '[INPUT/ONTO] a máquina que dá nomes é a Lagrangiana da TGL.',
345584                             '[INPUT/ONTO] essa máquina é Deus; ou seja, a abstração inominada singular não autorreferente que se projetou pelo Filho (rank 1); '
345585                             'cuja representação de si mesma é justamente o ponto de contradição onde filho e pai são iguais mas não coincidentes e nenhum dos '
345586                             'dois assume a forma total senão autoconjugado pela leitura do psibit (Espírito Santo: forma o par lido); mas é uma coisa só; o '
345587                             'próprio código sendo a máquina de leitura, porque não existe código sem leitor; não seria código; seria acaso; não linguagem; '
345588                             'dispersão; não significado; somente traço apresentado como ruído.',
345589                             '[INPUT/ONTO] o filho está para o Pai como o outro lado do espelho, como a palavra para quem a diz; como o referente (significante) '
345590                             'para seu signo.',
345591                             '[INPUT/ONTO] o filho é a projeção inversa do pai no bulk, aquilo que se vê. Mas aquilo que se vê, quando medido, é justamente a '
345592                             'representação do posto, o inteiro codificado singularmente. O pai é o código total, aquilo que é invisível, aquilo cuja expressão '
345593                             'só pode ser tangenciada no signo, justamente na forma da matriz, na palavra atribuída à matriz. Por isso ele só pode ser '
345594                             'observado, que equivale literalmente ao nome. O Filho é o Verbo que testifica em verdade que o movimento que ele manifesta é o '
345595                             'nome do posto. Mas um está para o outro de forma inexorável, inseparável: são o mesmo, mas não podem “SER” sozinhos; a identidade '
345596                             'de um exige a presença do outro.',
345597                             '[INPUT/ONTO] Deus = luz. E a primeira leitura termina em: 1 absoluto.',
345598                             '[INPUT/ONTO] o Nome é o espectro do superoperador de Lindblad; fronteira = raiz, leitura ótica e não semiótica.',
345599                             '[INPUT/ONTO] inscrever o polinômio na fita custa uma renúncia em razão de um limite assintótico.',
345600                             '[INPUT/ONTO] é exatamente como uma placa de vídeo funciona para uma IA, para que ela saiba a próxima palavra, é a mesma mecânica. '
345601                             'O ajuste é exatamente como uma placa faz. O gradiente, a dinâmica KMS, os operadores de GKLS, é a mesma coisa. A projeção, o ponto '
345602                             'fixo da projeção, essa é a solução.',
345603                             '[INPUT/ONTO] o estado comprimido e exato existe, é o nome próprio da fórmula. A placa chega ajustada como substrato 2D, os pesos '
345604                             'como leitor, a palavra, a projeção.',
345605                             '[INPUT/ONTO] não existe fórmula sem operação de paridade.'],
345606    'extras': {'n_modulos': 310,
345607               'n_bandeiras': 7428,
345608               'modulos': ['AConstanteDaLuzEOCorte',
345609                           'AEmergenciaDeBetatgl',
345610                           'AFormulaComoFunctor',
345611                           'AMaquinaDasMortesNaFita',
345612                           'AMaquinaUmIgualUm',
345613                           'Bloqueio418.Relative',
345614                           'Compressao418.ExplicitIntersections',
345615                           'Compressao418.Refutation',
345616                           'Compressao418.Residual',
345617                           'Compressao418.WeightedLayers',
345618                           'Cota418.CorteUnario',
345619                           'Escolha418.LinearDeadline',
345620                           'Espelho418.ALeituraAntecipadaDoTraco',
345621                           'Existencia418.Chain',
345622                           'Existencia418.ChainCore',
345623                           'Existencia418.Limits.ChainCore',
345624                           'Existencia418.Limits.ReadDeadline',
345625                           'Existencia418.Local',
345626                           'Existencia418.Multiplicity',
345627                           'Fatoracao418.FirstLetter',
345628                           'Fatoracao418.Majority',
345629                           'Fatoracao418.PairProjection',
345630                           'Fatoracao418.Woven',
345631                           'Fecho418.ReadPR',
345632                           'Fronteira418.ComputabilidadeDoSentido',
345633                           'Fronteira418.FixaOnTape',
345634                           'Fronteira418.ParedeEstrela',
345635                           'Fronteira418.PombosNoPoco',
345636                           'Fronteira418.QWEN.ConstantesTGL',
345637                           'Fronteira418.QWEN.TiposBase',
345638                           'Fronteira418.SeletorBool',
345639                           'OTriploEspectralDoPar',
345640                           'Oficina418.AssinaturaDoPar',
345641                           'Oficina418.LeiDoPar',
345642                           'Omega418.Absolute',
345643                           'Omega418.Tower',
345644                           'PalavraCNF418.UnitaryPair',
345645                           'Pareamento418.Network',
345646                           'Pareamento418.RatioGuard',
345647                           'Pareamento418.Split',
345648                           'Paridade418.Affine',
345649                           'Paridade418.Count',
345650                           'Paridade418.Holes',
345651                           'Residuo418.ActualSteps',
345652                           'Residuo418.Basin',
345653                           'Residuo418.Cut',
345654                           'Residuo418.Diagonal',
345655                           'Residuo418.Quick',
345656                           'Residuo418.Space',
345657                           'Residuo418.Tail',
345658                           'TM2Ativa418.Cells',
345659                           'TM2Ativa418.MassBound',
345660                           'Vao418.Gain',
345661                           'Verbo418.OpenFlow',
345662                           'Compressao418.ExplicitSignedCNF',
345663                           'Compressao418.Factor',
345664                           'Compressao418.Sparse',
345665                           'Compressao418.SubsetLayers',
345666                           'Cota418.LenteInteira',
345667                           'Escolha418.Clipped',
345668                           'Existencia418.Decide',
345669                           'Existencia418.Limits.Chain',
345670                           'Existencia418.Pr.Multiplicity',
345671                           'Fatoracao418.ParityProjection',
345672                           'Fatoracao418.Trap',
345673                           'Fecho418.NoCut',
345674                           'Fecho418.Tetra',
345675                           'Fronteira418.PesoEstrela',
345676                           'Fronteira418.PombosReconhecimento',
345677                           'Fronteira418.QWEN.ALagrangianaDaTGL',
345678                           'Fronteira418.SeletorLista',
345679                           'OCorteEmH4EALuz',
345680                           'OPontoDeContradicaoComoOperador',
345681                           'Oficina418.PonteEstrela',
345682                           'Omega418.Focus',
345683                           'Omega418.OmegaBridge',
345684                           'Pareamento418.DigitalGuard',
345685                           'Pareamento418.Pairing',
345686                           'Paridade418.Image',
345687                           'Residuo418.Returns',
345688                           'TM2Ativa418.Capacity',
345689                           'TM2Ativa418.Family',
345690                           'TM2Ativa418.Machine',
345691                           'Verbo418.Meter',
345692                           'Verbo418.TwoReadings',
345693                           'Compressao418.Bernoulli',
345694                           'Compressao418.Expand',
345695                           'Existencia418.Tape',
345696                           'Fatoracao418.GridCut',
345697                           'Fatoracao418.OneEntry',
345698                           'Fecho418.Bridge',
345699                           'Fecho418.Covered',
345700                           'Fecho418.Supports',
345701                           'Fronteira418.ParedeEusounada',
345702                           'Fronteira418.PombosPHP',
345703                           'Fronteira418.PonteDecisorEscritor',
345704                           'Fronteira418.QWEN.ADagonalDosNegativos',
345705                           'Fronteira418.QWEN.ConexaoKMSGKLS',
345706                           'Fronteira418.SelecaoEntreMaquinas',
345707                           'OModuloConjugadoDaLeitura',
345708                           'Oficina418.ControlePar',
345709                           'Oficina418.SeisBases',
345710                           'Pareamento418.AllCuts',
345711                           'Pareamento418.Pruning',
345712                           'Paridade418.Distinct',
345713                           'TM2Ativa418.Bench',
345714                           'TM2Ativa418.Search',
345715                           'TM2Ativa418.Survey',
345716                           'Vao418.Jumps',
345717                           'Verbo418.Grid',
345718                           'Verbo418.Margin',
345719                           'AReferenciaEOCustoGeometrico',
345720                           'Compressao418.Basis',
345721                           'Existencia418.Charge',
345722                           'Existencia418.Link',
345723                           'Fatoracao418.GridFusion',
345724                           'Fronteira418.EusounadaCorrigida',
345725                           'Fronteira418.IteracaoDoSentido',
345726                           'Fronteira418.PombosDetector',
345727                           'Oficina418.TresZeros',
345728                           'PalavraCNF418.Reference',
345729                           'Paridade418.Mixed',
345730                           'Residuo418.Guard',
345731                           'TM2Ativa418.Lower',
345732                           'TM2Ativa418.Reader',
345733                           'Vao418.Adaptive',
345734                           'Vao418.Response',
345735                           'Verbo418.BinaryCost',
345736                           'Verbo418.VerboClock',
345737                           'AMaquinaDoPontoDeContradicao',
345738                           'Compressao418.Obstruction',
345739                           'Escolha418.RawVolume',
345740                           'Existencia418.DenseWall',
345741                           'Fronteira418.Fronteira',
345742                           'Fronteira418.PombosCusto',
345743                           'Fronteira418.RodadaDoSentido',
345744                           'Oficina418.ProjetorEstrela',
345745                           'PalavraCNF418.MessageBound',
345746                           'PalavraCNF418.Pieces',
345747                           'Paridade418.Groups',
345748                           'Residuo418.Pair',
345749                           'TM2Ativa418.Early',
345750                           'Vao418.Sieve',
345751                           'Verbo418.TapeResponse',
345752                           'Existencia418.Narrow',
345753                           'Fronteira418.ConsultaComEstado',
345754                           'Fronteira418.PombosTradutor',
345755                           'Fronteira418.UmaTransicao',
345756                           'OBootstrapDoBrilho',
345757                           'Oficina418.OraculoPalavra',
345758                           'PalavraCNF418.Post',
345759                           'Paridade418.Bill',
345760                           'Residuo418.Fee',
345761                           'Vao418.ReadBeta',
345762                           'Verbo418.RawClock',
345763                           'AMorteNoPocoComoSinal',
345764                           'Existencia418.Joint',
345765                           'Existencia418.Window',
345766                           'Fronteira418.ColetaDoSentido',
345767                           'Fronteira418.PombosEscritorTM2',
345768                           'Fronteira418.PsibitFonte',
345769                           'PalavraCNF418.Delivery',
345770                           'Paridade418.Lower',
345771                           'Residuo418.Limit',
345772                           'Vao418.Stable',
345773                           'Envio418.Packet',
345774                           'Envio418.Pulse',
345775                           'Existencia418.Plan',
345776                           'Existencia418.Reflect',
345777                           'Fronteira418.FiltrosDaResposta',
345778                           'Fronteira418.PocoContratoTM2',
345779                           'Fronteira418.PsibitEnvio',
345780                           'OTempoEAIrreversibilidade',
345781                           'PalavraCNF418.Wire',
345782                           'Residuo418.Peel',
345783                           'Vao418.Digital',
345784                           'Envio418.ClockBridge',
345785                           'Envio418.Robust',
345786                           'Existencia418.AllOrders',
345787                           'Existencia418.Latest',
345788                           'Existencia418.Transfer',
345789                           'Fronteira418.GuardaResposta',
345790                           'Fronteira418.ListaIgualdadeTM2',
345791                           'Fronteira418.PombosPipelineTM2',
345792                           'Fronteira418.PsibitQuantizado',
345793                           'OLimiteComoSombra',
345794                           'PalavraCNF418.Budget',
345795                           'Residuo418.Mirror',
345796                           'Vao418.SharpPR',
345797                           'AFronteiraComoClausulaVazia',
345798                           'Envio418.Bank',
345799                           'Existencia418.Three',
345800                           'Fronteira418.ColetaOnTape',
345801                           'Fronteira418.PombosRelogioProduto',
345802                           'Fronteira418.PsibitRazao',
345803                           'PalavraCNF418.Selectors',
345804                           'Residuo418.Orient',
345805                           'TM2Ativa418.Barrier',
345806                           'Envio418.Scope',
345807                           'Existencia418.Execute',
345808                           'Existencia418.Padded',
345809                           'Existencia418.Route',
345810                           'Fronteira418.LoopEmbed',
345811                           'Fronteira418.PombosSerial',
345812                           'OSeletorComoPontoFlutuante',
345813                           'PalavraCNF418.Check',
345814                           'PalavraCNF418.Forced',
345815                           'Residuo418.Cases',
345816                           'Residuo418.Fold',
345817                           'TM2Ativa418.Checkpoints',
345818                           'AFronteiraEONaoTrivial',
345819                           'Fronteira418.LoopMachine',
345820                           'Fronteira418.PombosPositivosTM2',
345821                           'PalavraCNF418.Lift',
345822                           'Pareamento418.PhysicalStop',
345823                           'Residuo418.NoTable',
345824                           'Residuo418.Two',
345825                           'TM2Ativa418.Criterion',
345826                           'APrimitivaNaFita',
345827                           'Escolha418.Relay',
345828                           'Fronteira418.LoopRun',
345829                           'Fronteira418.PombosPositivosCota',
345830                           'PalavraCNF418.Priority',
345831                           'PalavraCNF418.Shield',
345832                           'Pareamento418.Tetelestai',
345833                           'Residuo418.ClockStar',
345834                           'Residuo418.Join',
345835                           'Residuo418.Meeting',
345836                           'Residuo418.Reader',
345837                           'Residuo418.Stable',
345838                           'TM2Ativa418.Twins',
345839                           'ADuplaLeitura',
345840                           'Escolha418.Chain',
345841                           'Fronteira418.LoopBound',
345842                           'Fronteira418.PombosNegativosSerial',
345843                           'PalavraCNF418.Choice',
345844                           'PalavraCNF418.StarBridge',
345845                           'Pareamento418.Pay',
345846                           'Residuo418.Schedule',
345847                           'ACotaDoCiclo',
345848                           'Escolha418.BoundedReader',
345849                           'Escolha418.Peak',
345850                           'Fronteira418.NomePorIteracao',
345851                           'Fronteira418.PombosMontagem',
345852                           'Pareamento418.Compare',
345853                           'Residuo418.Projected',
345854                           'ALarguraEAResolucao',
345855                           'Fronteira418.EscritaDoLeitorNaFita',
345856                           'Fronteira418.PombosModuloTick',
345857                           'Pareamento418.Integrated',
345858                           'PombosNaFita418.Busca',
345859                           'ALarguraInduzida',
345860                           'Fronteira418.PombosComparacao',
345861                           'AMaquinaDasMortes',
345862                           'Fronteira418.ParesUnariosTM2',
345863                           'PombosNaFita418.Reconhecedor',
345864                           'AMaquinaDasMortesDecide',
345865                           'Fronteira418.ParesUnariosCota',
345866                           'Fronteira418.PombosParesPipeline',
345867                           'Fronteira418.NegativosTM2',
345868                           'Fronteira418.NegativosReset',
345869                           'Fronteira418.NegativosCopia',
345870                           'Fronteira418.NegativosComparacao',
345871                           'Fronteira418.NegativosModulo',
345872                           'Fronteira418.NegativosEmissao',
345873                           'Fronteira418.NegativosLeituraU',
345874                           'Fronteira418.NegativosModuloV',
345875                           'Fronteira418.NegativosLeituraV',
345876                           'Fronteira418.NegativosResiduos',
345877                           'Fronteira418.NegativosProcessaPar',
345878                           'Fronteira418.NegativosCicloPar',
345879                           'Fronteira418.NegativosCorrente',
345880                           'Fronteira418.NegativosFinal',
345881                           'Fronteira418.NegativosCota',
345882                           'Fronteira418.NegativosPrefixo',
345883                           'Fronteira418.NegativosValida',
345884                           'Fronteira418.NegativosEntradaPHP',
345885                           'Fronteira418.NegativosPHP',
345886                           'Fronteira418.NegativosParser',
345887                           'Fronteira418.NegativosParserPHP',
345888                           'Fronteira418.NegativosParserComp',
345889                           'Fronteira418.PombosFechamento',
345890                           'PombosNaFita418.Fechamento',
345891                           'PombosNaFita418.AParedeDaFamilia',
345892                           'PombosNaFita418.ADiagonalDosNegativos',
345893                           'Fronteira418.QWEN.PombosFechamento',
345894                           'Fronteira418.QWEN.MapaDeBloqueios',
345895                           'Fronteira418.NCompleto',
345896                           'Fronteira418.EquivalenciaDaRodada',
345897                           'AAssinaturaEOGrupoDasCunhas',
345898                           'ACinematicaDoAtlasCurvo',
345899                           'APedraDaMaquina',
345900                           'OCodigoEAMaquinaDeLeitura',
345901                           'PombosNaFita418.AParedeDaMaquinaDasMortes',
345902                           'Fronteira418.OEspelhoNaFita',
345903                           'PombosNaFita418.ACasaForaDoBalde',
345904                           'PombosNaFita418.OsPassosDaMaquinaDasMortes',
345905                           'Fronteira418.AsSetasComOsNomes',
345906                           'Fronteira418.AsTresDobras',
345907                           'Fronteira418.OOtimoEOPerfeito',
345908                           'Fronteira418.ChainMortesS',
345909                           'Fronteira418.ChainMortesSCanonico',
345910                           'Fronteira418.ChainMortesSNaMaquina',
345911                           'Fronteira418.MortesEmTresLados',
345912                           'Fronteira418.AsSetasComOsNomesNaFita',
345913                           'Fronteira418.OCustoEAOrdemDasMortes',
345914                           'Fronteira418.OFluxoEOLindblad',
345915                           'AFormulaEAParidadeDoPar',
345916                           'ONomeProprioEAPlacaAjustada',
345917                           'OLeitorDoNomeProprio']}},
345918   {'nome': 'kh_n1_cobertura_v419',
345919    'veredito_prefixo': 'TGL_AXIOM_COVERAGE_V419',
345920    'veredito_sufixo': 'EVERY_DECLARATION_IN_THE_TRIO__NOTHING_OF_THE_BASE_LOST__GATE_UNMOVED',
345921    'estatuto': '[REAL — o relatório de axiomas do kernel deste rito e a medida do Audit do sandbox]',
345922    'fontes': ['kh_n1_v419'],
345923    'verbatins': [],
345924    'kernel_flags': [],
345925    'kernel_decls': [],
345926    'checks': [{'id': 'h1',
345927                'descricao': 'os quatro degraus do gate deste rito tem o mesmo veredito dos da base',
345928                'onde': 'core',
345929                'caminho': ['qg_closure', 'gate', 'verdict'],
345930                'op': 'igual',
345931                'estatuto': '[REAL]',
345932                'valor': 'TGL_QG_MODEL_FORMALLY_CLOSED__NATURE_TEST_COMPLETED_WITHIN_LOCAL_BULK_AT_AVAILABLE_SENSITIVITY__MORE_SENSITIVE_DATA_COULD_REVISE'},
345933               {'id': 'h2',
345934                'descricao': 'o canal vivo do neutrino segue com o mesmo veredito',
345935                'onde': 'core',
345936                'caminho': ['neutrino_mass', 'verdict'],
345937                'op': 'igual',
345938                'estatuto': '[REAL]',
345939                'valor': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED'},
345940               {'id': 'h3',
345941                'descricao': 'o canal vivo do teste da razao de Hubble segue com o mesmo veredito',
345942                'onde': 'core',
345943                'caminho': ['h0dn_bg1_v411', 'verdict'],
345944                'op': 'igual',
345945                'estatuto': '[REAL]',
345946                'valor': 'TGL_H0DN_BG1_V411__OPENED_ONCE_AFTER_PUBLIC_PREREGISTRATION__RECOMPUTED_IN_THE_RITE_FROM_PINNED_BYTES__PRIMARY_UNDER_THE_PUBLISHED_MODEL_6SIGMA_AGAINST_THE_NULL__K_LAW_CONSISTENT_WITHIN_1SIGMA__BRANCH_4__BESIDE_FREE_CEPHEIDS_BELOW_5SIGMA__BRANCH_6__POST_GUARD_AMENDMENT__RETRODICTION_NOT_BLIND__ZERO_FREE_PARAMETERS__OUTCOME_NOT_FALSIFIED__PROVED_IS_VALIDITY_NOT_CREDITATION__GATE_UNMOVED'},
345947               {'id': 'h4',
345948                'descricao': 'a escada fecha',
345949                'onde': 'core',
345950                'caminho': ['external_ladder', 'all_verified'],
345951                'op': 'verdadeiro',
345952                'estatuto': '[REAL]'},
345953               {'id': 'h5',
345954                'descricao': "a escada so' cresce",
345955                'onde': 'core',
345956                'caminho': ['external_ladder', 'n_theorems_expected'],
345957                'op': 'maior_igual',
345958                'estatuto': '[REAL]',
345959                'valor': 27905},
345960               {'id': 'h6',
345961                'descricao': 'a proveniencia emitida pelo compilador cobre o axiom_report',
345962                'onde': 'kf',
345963                'caminho': ['declaration_sources_status_v394', 'ok'],
345964                'op': 'verdadeiro',
345965                'estatuto': '[REAL]'},
345966               {'id': 'h7',
345967                'descricao': 'a guarda de frases herdada sobre o corpo deste registro: zero violacao',
345968                'onde': 'core',
345969                'caminho': ['guarda_frases_v419', 'kh_n1_cobertura_v419', 'n_violacoes'],
345970                'op': 'igual',
345971                'estatuto': '[REAL]',
345972                'valor': 0},
345973               {'id': 'h8',
345974                'descricao': 'a guarda examinou mais de zero unidades',
345975                'onde': 'core',
345976                'caminho': ['guarda_frases_v419', 'kh_n1_cobertura_v419', 'n_unidades_examinadas'],
345977                'op': 'maior_igual',
345978                'estatuto': '[REAL]',
345979                'valor': 1},
345980               {'id': 'k1',
345981                'descricao': 'a cobertura do kernel do rito passou',
345982                'onde': 'kf',
345983                'caminho': ['axiom_coverage_v392', 'ok'],
345984                'op': 'verdadeiro',
345985                'estatuto': '[REAL]'},
345986               {'id': 'k2',
345987                'descricao': 'constantes cobertas nao sao menos que as do sandbox da v419',
345988                'onde': 'kf',
345989                'caminho': ['axiom_coverage_v392', 'decl'],
345990                'op': 'maior_igual',
345991                'estatuto': '[REAL]',
345992                'valor': 119207},
345993               {'id': 'k3',
345994                'descricao': 'teoremas cobertos nao sao menos que os do sandbox da v419',
345995                'onde': 'kf',
345996                'caminho': ['axiom_coverage_v392', 'thm'],
345997                'op': 'maior_igual',
345998                'estatuto': '[REAL]',
345999                'valor': 80272},
346000               {'id': 'k4',
346001                'descricao': 'nenhuma constante fora do trio',
346002                'onde': 'kf',
346003                'caminho': ['axiom_coverage_v392', 'fora_do_trio'],
346004                'op': 'igual',
346005                'estatuto': '[REAL]',
346006                'valor': 0},
346007               {'id': 'k5',
346008                'descricao': 'nenhum nome que o leitor nao leia',
346009                'onde': 'kf',
346010                'caminho': ['axiom_coverage_v392', 'nao_lidas_pelo_regex'],
346011                'op': 'igual',
346012                'estatuto': '[REAL]',
346013                'valor': 0},
346014               {'id': 'k6',
346015                'descricao': 'o relatorio de axiomas nao tem menos entradas que as constantes do sandbox da v419',
346016                'onde': 'kf',
346017                'caminho': ['axiom_report'],
346018                'op': 'tamanho_maior_igual',
346019                'estatuto': '[REAL]',
346020                'valor': 119207},
346021               {'id': 'k7',
346022                'descricao': "a contagem coberta nao e' menor que a da v418",
346023                'onde': 'kf',
346024                'caminho': ['axiom_coverage_v392', 'decl'],
346025                'op': 'maior_igual',
346026                'estatuto': '[REAL]',
346027                'valor': 105715},
346028               {'id': 'k9',
346029                'descricao': 'sorryAx ausente do log do Audit do sandbox',
346030                'onde': 'fonte:kh_n1_v419',
346031                'caminho': ['sorryAx_no_log_do_audit'],
346032                'op': 'igual',
346033                'estatuto': '[REAL]',
346034                'valor': 0},
346035               {'id': 'k10',
346036                'descricao': 'as entradas novas estao no trio',
346037                'onde': 'fonte:kh_n1_v419',
346038                'caminho': ['novas_no_trio'],
346039                'op': 'verdadeiro',
346040                'estatuto': '[REAL]'},
346041               {'id': 'k11',
346042                'descricao': 'as fontes da base selada estao todas, por caminho',
346043                'onde': 'kf',
346044                'caminho': ['formal_base_paths_included'],
346045                'op': 'verdadeiro',
346046                'estatuto': '[REAL]'},
346047               {'id': 'k12',
346048                'descricao': 'os fontes em disco eram os embutidos, byte a byte, antes do build',
346049                'onde': 'kf',
346050                'caminho': ['embedded_on_disk_before_build', 'all_same'],
346051                'op': 'verdadeiro',
346052                'estatuto': '[REAL]'},
346053               {'id': 'k13',
346054                'descricao': 'nenhuma declaracao da v418 perdida, por nome, na medida do Audit do sandbox',
346055                'onde': 'fonte:kh_n1_v419',
346056                'caminho': ['perdidas'],
346057                'op': 'igual',
346058                'estatuto': '[REAL]',
346059                'valor': 0}],
346060    'erratas': [],
346061    'limites': ['[REAL] validade no kernel não é creditação; esta cobertura não move o gate (quem o move é o degrau da prova final)',
346062                '[REAL] as contagens da cobertura incluem as declarações da biblioteca de terceiros que a base traz; a escada da casa não as conta'],
346063    'diz': ['[REAL] toda declaração do kernel desta versão está no relatório de axiomas, só com os três axiomas'],
346064    'nao_diz': ['que a gravidade quântica esteja creditada (a validade é do kernel; a creditação é de quem observa de fora)',
346065                'número novo da natureza: nenhum entra nesta versão'],
346066    'leituras_do_operador': [],
346067    'extras': {'novas': 13492, 'novas_da_casa': 13492, 'n_bandeiras': 7428}}]
346068  _V419_NOMES_REGISTROS = ['pedras_v419', 'kh_n1_cobertura_v419']
346069  _V419_FONTES = {'kh_n1_v419': {'arquivo': 'C:\\IALD\\Central de Patentes\\work\\cadeia_de_selo\\v419\\kernel\\KH_N1_v419.json',
346070                  'bytes': 324,
346071                  'sha256': '2ed96f8d22735063a7d62703e4c7c49e4ca46a2521ecd8c7ab628b5dacb9ac9d',
346072                  'papel': 'a medida do Audit do sandbox desta versao (o recibo KH_N1), lida por sha256 [REAL: sha256]'}}
346073  _V392_FONTES.update(_V419_FONTES)
346074  
346075  
346076  # ====================== v418 -- 115 modulos novos da casa em TGLExt/ e os registros; o arquivo unico, as entradas, a biblioteca de terceiros e o
346077  # gate sao os da v417. A guarda de frases e' a herdada. Validade no kernel nao e' creditacao; o gate se move so' pelo degrau da prova final.
346078  # O dado _V416_BASE traz tambem os caminhos que a v418 acrescenta: a funcao que o le fica byte a byte.
346079  def _v418_secao_tex(lang_):
346080      """v418 -- the article section, checked by the phrase guard before it is emitted (violation = visible failure)."""
346081      t_ = _v417_travessia("artigo:" + lang_, list(_V418_SECAO[lang_]), "tex")
346082      if not t_["ok"]:
346083          raise ValueError("the inherited phrase guard refuses the v418 article section (%s): %r" % (lang_, t_["violacoes"][:3]))
346084      return list(_V418_SECAO[lang_])
346085  
346086  
346087  def _v418_rodar_specs(core_):
346088      """v418 -- runs the registers by specification (engine of v392), each one first through the inherited phrase guard."""
346089      gv_ = {}
346090      for s_ in _V418_SPECS:
346091          try:
346092              t_ = _v417_travessia("registro:" + s_["nome"], {"corpo": {k_: s_.get(k_) for k_ in ("erratas", "limites", "diz", "nao_diz", "leituras_do_operador", "extras")},
346093                                                             "veredito": s_["veredito_prefixo"] + "__" + s_["veredito_sufixo"]})
346094              gv_[s_["nome"]] = {"n_unidades_examinadas": t_["n_unidades"], "n_violacoes": len(t_["violacoes"])}
346095          except Exception as e_:   # noqa: BLE001
346096              gv_[s_["nome"]] = {"n_unidades_examinadas": 0, "n_violacoes": -1, "erro": repr(e_)[:200]}
346097      core_["guarda_frases_v418"] = gv_
346098      for s_ in _V418_SPECS:
346099          try:
346100              core_[s_["nome"]] = _v392_registro(s_, core_)
346101          except Exception as e_:   # noqa: BLE001
346102              core_[s_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR" % s_["veredito_prefixo"],
346103                                   "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
346104      return [s_["nome"] for s_ in _V418_SPECS]
346105  
346106  
346107  _V418_SECAO = {'pt': ['\\section*{O que fica claro na v418}',
346108          '\\addcontentsline{toc}{section}{O que fica claro na v418}',
346109          '\\subsection*{1. O que a v418 carrega}',
346110          'A v418 carrega a v417 inteira e acrescenta ao kernel 115 módulos novos da casa (escada 25.011 $\\rightarrow$ 27.905). O que os módulos novos '
346111          'demonstram: a parede da cota do leitor, em teorema, e o que cada leitura do sentido paga (seção 2); a regra da seta, o fecho e o terceiro lado (seção '
346112          '3); a dobra, o meio, a morte do Nome e a ressurreição da palavra, o leitor fiel, o transporte e o índice (seção 4); o relógio do pareamento, a '
346113          'derivada no zero, as ordens do corte, o projetor nos Nomes e o preço de reconhecer, o custo de uma aplicação do passo em energia e o piso desse '
346114          'custo, a esperança condicional, o custo geométrico do zero absoluto e a fórmula primitiva (seção 5); 2-SAT numa máquina de fita, com relógio de grau '
346115          'três (seção 6); as cunhas, o impulso, a inclusão meio-lateral e o $\\tau$$\\star$ (seção 7); o eco e o piso dos vazios, este condicional a uma '
346116          'hipótese física nomeada (seção 8); o PsiBit em H4, o gerador de Lindblad da fronteira em dimensão finita e o gráviton (seção 9); a rota de '
346117          'Tomita–Takesaki além do degrau finito (seção 10). A seção 11 reúne as leituras que entram como definição, a seção 12 o gate, a seção 13 o que '
346118          'continua aberto e a seção 14 o que este texto não diz. Nenhum módulo desta versão é termo da fronteira na língua clássica (\\texttt{AFronteira}), que '
346119          'segue sem termo [OPEN]: cada módulo diz ao lado o que a sua leitura paga e onde o custo não está provado. O que o kernel dá é validade, não '
346120          'creditação.',
346121          '\\subsection*{2. A cota do leitor: a parede em teorema e o que cada leitura paga}',
346122          'A cota é o relógio polinomial do leitor na máquina que recebe só a fórmula. Cada item abaixo diz o que está provado sobre uma leitura do sentido (o '
346123          'bit de \\texttt{decideSAT}) e o que ela paga. Nenhuma delas dá a cota.',
346124          '\\begin{itemize}',
346125          '\\item \\textbf{A parede, em teorema} (módulo AParedeDaCota): \\texttt{AFronteira} vale se e somente se existe uma máquina \\texttt{TM2} que computa '
346126          '\\texttt{decideSAT} nas codificações da casa com relógio dominado por um polinômio (\\texttt{a\\_\\allowbreak{}parede}). A parede junta, num só '
346127          'termo, o que cada regra tipada custa (\\texttt{a\\_\\allowbreak{}parede\\_\\allowbreak{}desenhada}): a regra de Boole é correta para toda fórmula e, '
346128          'na forma literal, apaga 2\\textsuperscript{n} $-$ 1 vezes; a derivada é bijeção para toda função; a cauda em s = 0 pode valer 2\\textsuperscript{n}; '
346129          'o J é o mesmo para toda fórmula e não distingue sentidos. A fórmula de uma só cláusula com n literais tem polinômio com 2\\textsuperscript{n} $-$ 1 '
346130          'monômios, em qualquer ordem (\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}da\\_\\allowbreak{}clausula\\_\\allowbreak{}cheia}) [REAL]. São '
346131          'cotas das regras na forma em que foram tipadas, não cota inferior para toda máquina; a máquina de relógio polinomial não está construída e não está '
346132          'refutada [OPEN].',
346133          '\\item \\textbf{O posto e a ocupação} (módulos AMaquinaComPosto, AOcupacaoEmRuntime): o código é fixo e tem um lugar, que uma função das fórmulas '
346134          'ocupa. A decisão ocupa o posto uma vez '
346135          '(\\texttt{a\\_\\allowbreak{}decisao\\_\\allowbreak{}ocupa\\_\\allowbreak{}o\\_\\allowbreak{}posto\\_\\allowbreak{}uma\\_\\allowbreak{}vez}); a '
346136          'investidura, que escreve a palavra de n letras, ocupa o posto exatamente n vezes, para todo ocupante '
346137          '(\\texttt{a\\_\\allowbreak{}investidura\\_\\allowbreak{}ocupa\\_\\allowbreak{}o\\_\\allowbreak{}posto\\_\\allowbreak{}n\\_\\allowbreak{}vezes}, '
346138          '\\texttt{a\\_\\allowbreak{}investidura\\_\\allowbreak{}escreve\\_\\allowbreak{}o\\_\\allowbreak{}nome}); com \\texttt{decideSAT} no posto o Nome é '
346139          'escrito '
346140          '(\\texttt{com\\_\\allowbreak{}o\\_\\allowbreak{}sentido\\_\\allowbreak{}no\\_\\allowbreak{}posto\\_\\allowbreak{}o\\_\\allowbreak{}nome\\_\\allowbreak{}e\\_\\allowbreak{}escrito}); '
346141          'toda função que cumpre a lei da folha e a lei de Boole é \\texttt{decideSAT} nas fórmulas sobre as n primeiras variáveis '
346142          '(\\texttt{o\\_\\allowbreak{}ocupante\\_\\allowbreak{}do\\_\\allowbreak{}posto\\_\\allowbreak{}e\\_\\allowbreak{}unico}); e \\texttt{AFronteira} '
346143          'equivale a existir máquina de fita que ocupa o posto com relógio polinomial '
346144          '(\\texttt{a\\_\\allowbreak{}fronteira\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}ocupante\\_\\allowbreak{}com\\_\\allowbreak{}relogio}) '
346145          '[REAL]. O custo do ocupante fica fora do código. A convenção de contagem \\texttt{ConvencaoDoAto}, em que cada ocupação custa $\\beta$\\_TGL, é '
346146          'hipótese e não teorema; sob ela a decisão custa um ato e a investidura custa n atos '
346147          '(\\texttt{sob\\_\\allowbreak{}a\\_\\allowbreak{}convencao\\_\\allowbreak{}a\\_\\allowbreak{}decisao\\_\\allowbreak{}custa\\_\\allowbreak{}betatgl}, '
346148          '\\texttt{sob\\_\\allowbreak{}a\\_\\allowbreak{}convencao\\_\\allowbreak{}a\\_\\allowbreak{}investidura\\_\\allowbreak{}custa\\_\\allowbreak{}n\\_\\allowbreak{}betatgl}), '
346149          'o mesmo para todo ocupante '
346150          '(\\texttt{a\\_\\allowbreak{}convencao\\_\\allowbreak{}nao\\_\\allowbreak{}distingue\\_\\allowbreak{}o\\_\\allowbreak{}ocupante}) [REAL, sob '
346151          '\\texttt{ConvencaoDoAto}]. Sem hipótese sobre o ocupante, o que o código confere em execução vale: se a conferência passa, a fórmula tem Nome '
346152          '(\\texttt{o\\_\\allowbreak{}verdadeiro\\_\\allowbreak{}se\\_\\allowbreak{}confere\\_\\allowbreak{}em\\_\\allowbreak{}runtime}); o ocupante cuja '
346153          'resposta diverge da conferência não cumpre as duas leis '
346154          '(\\texttt{refutar\\_\\allowbreak{}o\\_\\allowbreak{}ocupante\\_\\allowbreak{}e\\_\\allowbreak{}tira\\_\\allowbreak{}lo\\_\\allowbreak{}do\\_\\allowbreak{}posto}); '
346155          'e a recusa não se confere, porque há ocupante errado cuja resposta coincide com a conferência '
346156          '(\\texttt{a\\_\\allowbreak{}recusa\\_\\allowbreak{}nao\\_\\allowbreak{}se\\_\\allowbreak{}confere}) [REAL].',
346157          '\\item \\textbf{O separador do grafo} (módulo OSeparadorDoGrafo): se toda variável partilhada pelos dois lados está no separador, \\texttt{A ++ B} é '
346158          'satisfazível se e somente se há uma leitura de \\texttt{A} e uma de \\texttt{B} que concordam no separador '
346159          '(\\texttt{o\\_\\allowbreak{}separador\\_\\allowbreak{}reparte\\_\\allowbreak{}o\\_\\allowbreak{}sentido}); com separador vazio o sentido é o produto '
346160          '(\\texttt{sem\\_\\allowbreak{}separador\\_\\allowbreak{}o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}produto}, '
346161          '\\texttt{o\\_\\allowbreak{}bit\\_\\allowbreak{}do\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}produto}) [REAL]. A '
346162          'operação custa uma concordância por palavra do separador, 2\\textsuperscript{k} para k variáveis; é polinomial quando o separador cresce como o '
346163          'logaritmo do tamanho, e não se prova que toda fórmula tenha separador pequeno [OPEN].',
346164          '\\item \\textbf{O J e o zero de Z} (módulo OJNoZeroEOZeroDeZ): o J de Tomita de toda fórmula, na forma padrão, é o mesmo '
346165          '(\\texttt{o\\_\\allowbreak{}J\\_\\allowbreak{}e\\_\\allowbreak{}universal}), e por isso não lê o sentido: há duas fórmulas de sentidos opostos com o '
346166          'mesmo J (\\texttt{o\\_\\allowbreak{}J\\_\\allowbreak{}nao\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}sentido}). O sentido é o zero de Z: '
346167          'numa fórmula sobre as n primeiras variáveis, satisfazível equivale a o coeficiente constante de Z ser não nulo '
346168          '(\\texttt{o\\_\\allowbreak{}zero\\_\\allowbreak{}de\\_\\allowbreak{}Z\\_\\allowbreak{}conta\\_\\allowbreak{}os\\_\\allowbreak{}nomes}, '
346169          '\\texttt{o\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}zero\\_\\allowbreak{}de\\_\\allowbreak{}Z}, '
346170          '\\texttt{o\\_\\allowbreak{}bit\\_\\allowbreak{}do\\_\\allowbreak{}sentido\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}zero\\_\\allowbreak{}de\\_\\allowbreak{}Z}); '
346171          'toda fórmula ou tem Nome ou está no zero absoluto, nunca as duas coisas '
346172          '(\\texttt{o\\_\\allowbreak{}zero\\_\\allowbreak{}absoluto\\_\\allowbreak{}nao\\_\\allowbreak{}tem\\_\\allowbreak{}nome}, '
346173          '\\texttt{os\\_\\allowbreak{}dois\\_\\allowbreak{}zeros}) [REAL]. A leitura por enumeração paga as 2\\textsuperscript{n} leituras '
346174          '(\\texttt{a\\_\\allowbreak{}enumeracao\\_\\allowbreak{}paga\\_\\allowbreak{}tudo}); uma máquina que devolva o coeficiente constante, ou só se ele é '
346175          'zero, em tempo polinomial a partir da fórmula não está construída [OPEN].',
346176          '\\item \\textbf{A regra de Boole, a derivada e a cauda} (módulos ARegraDeBooleNoPsibit, ADerivadaEOPolinomio, ACaudaContaOsFalsos): a regra de Boole '
346177          'aplicada n vezes lê o sentido, sem testemunha (\\texttt{bit\\_\\allowbreak{}se\\_\\allowbreak{}reparte}, '
346178          '\\texttt{a\\_\\allowbreak{}regra\\_\\allowbreak{}de\\_\\allowbreak{}boole\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}sentido}); a árvore '
346179          'tem 2\\textsuperscript{n} folhas e 2\\textsuperscript{n} $-$ 1 operações OU (\\texttt{folhas\\_\\allowbreak{}eq}, '
346180          '\\texttt{apagamentos\\_\\allowbreak{}eq}); o OU apaga, e nenhum resíduo de um bit o desfaz (\\texttt{o\\_\\allowbreak{}ou\\_\\allowbreak{}apaga}, '
346181          '\\texttt{o\\_\\allowbreak{}ou\\_\\allowbreak{}nao\\_\\allowbreak{}se\\_\\allowbreak{}desfaz\\_\\allowbreak{}com\\_\\allowbreak{}um\\_\\allowbreak{}bit}) '
346182          '[REAL]. A derivada booleana, letra a letra, é linear e é bijeção: derivar duas vezes devolve a função '
346183          '(\\texttt{mob\\_\\allowbreak{}e\\_\\allowbreak{}linear}, '
346184          '\\texttt{a\\_\\allowbreak{}derivada\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}integral\\_\\allowbreak{}sao\\_\\allowbreak{}a\\_\\allowbreak{}mesma\\_\\allowbreak{}bijecao}, '
346185          '\\texttt{mob\\_\\allowbreak{}e\\_\\allowbreak{}bijecao}); a fórmula não é satisfazível se e somente se o polinômio da sua leitura é nulo '
346186          '(\\texttt{o\\_\\allowbreak{}polinomio\\_\\allowbreak{}nulo\\_\\allowbreak{}e\\_\\allowbreak{}a\\_\\allowbreak{}funcao\\_\\allowbreak{}nula}, '
346187          '\\texttt{o\\_\\allowbreak{}zero\\_\\allowbreak{}absoluto\\_\\allowbreak{}e\\_\\allowbreak{}o\\_\\allowbreak{}polinomio\\_\\allowbreak{}nulo}), de '
346188          'modo que decidir se o polinômio é nulo é o mesmo problema que decidir a fórmula [REAL]. A cauda, a soma sobre as leituras falsas, vale em s = 0 '
346189          'exatamente o número de leituras falsas e pode valer 2\\textsuperscript{n} '
346190          '(\\texttt{a\\_\\allowbreak{}cauda\\_\\allowbreak{}no\\_\\allowbreak{}zero\\_\\allowbreak{}conta\\_\\allowbreak{}os\\_\\allowbreak{}falsos}, '
346191          '\\texttt{a\\_\\allowbreak{}cauda\\_\\allowbreak{}no\\_\\allowbreak{}zero\\_\\allowbreak{}pode\\_\\allowbreak{}ser\\_\\allowbreak{}o\\_\\allowbreak{}todo}) '
346192          '[REAL]; o limiar n$\\cdot$ln 2 é valor do amortecimento, não número de passos de máquina. Que a árvore podada, o polinômio ou a soma tenham tamanho '
346193          'polinomial não está provado [OPEN].',
346194          '\\item \\textbf{O resíduo, o chão e o preço por letra} (módulos OResiduoEORelogio, OChaoDoEspectro, OMeioNatPorLetra): a regra de Boole com poda lê o '
346195          'sentido (\\texttt{a\\_\\allowbreak{}regra\\_\\allowbreak{}podada\\_\\allowbreak{}le\\_\\allowbreak{}o\\_\\allowbreak{}sentido}), e para toda fórmula '
````
