<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 310 de 484 · reading edition, part 310 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 291.072 a 291.739 do um.py; bytes [60594267, 60669583) da fonte (o original exato desta faixa: `curl -L -r 60594267-60669582 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0309.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0311.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0310.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
291072            '(recover), e na fita o bit é 1/2 < peneira (decide_on_tape); a calibração finita do parâmetro e a recorrência inteira dão a mesma contagem '
291073            '(finite_calibration, integer_count) [REAL, sob amostras com o erro dado]. Cada amostra é soma de até 2^n termos; adquiri-las com o erro pedido '
291074            'segue [OPEN].',
291075            '[REAL] A margem do feixe e o limite da tolerância (módulo Vao418.SharpPR): com erro ≤ 2b/5, há Nome se e somente se 1 − 3b/5 < z (pr_gain) [REAL, '
291076            'sob a leitura dada]; com tolerância b/2, nenhum limiar decide SAT em todas as fórmulas de n letras (pr_midpoint_impossible) [REAL]. A margem fica '
291077            'entre 2b/5, que basta, e b/2, que não basta.',
291078            '[REAL] Os saltos e o observador adaptativo (módulos Vao418.Jumps, Vao418.Adaptive): na trajetória da máquina, a primeira repetição fixa a parada '
291079            'real (first_repeat), e se cada passo de uma máquina fonte é um salto de 1 a q passos de fita, o relógio é o da fonte vezes q (simulation_time); com '
291080            'um observador que decai a cada passo vivo, o relógio fica limitado (adaptive_bound), e se o observador vale para toda fórmula com bits e passo '
291081            'polinomiais, há máquina polinomial (bounded_machine) e vale AFronteira (conditional_frontier) [REAL, sob o observador e o salto]. O observador para '
291082            'toda entrada é hipótese [OPEN].',
291083            '[REAL] As duas leituras e a margem do verbo (módulos Verbo418.TwoReadings, Verbo418.Margin, Verbo418.OpenFlow): a razão do feixe é ≥ 4/5 com Nome e '
291084            '≤ 1/2 sem Nome (two_readings); uma leitura a menos de 3/20 decide (robust_reading), e na dinâmica de meia-vida a razão das respostas é essa razão '
291085            '(dynamic_decision); com Nome a razão passa de 9/10, e a margem constante decide no corte 7/10 (constant_margin); no fluxo de defasagem de duas '
291086            'faces calibrado por τ(a − b)²/2 = ln 2, a leitura de precisão 1/5 da razão das respostas decide (open_discriminant) [REAL, sob a leitura dada]. O '
291087            'fluxo de duas faces preserva o traço, o termo cruzado decai por e^(−tΔ²/2), com Δ = a − b (gap_law), um termo cruzado não nulo identifica (a − b)², '
291088            'não o sinal (identifiable), e a meia-vida é a calibrada (half_life) [REAL]. O 1/2 do feixe não é o valor de β.',
291089            '[REAL] O custo binário, o relógio cru e a resposta na fita (módulos Verbo418.BinaryCost, Verbo418.RawClock, Verbo418.TapeResponse): o bit é a '
291090            'comparação de dois inteiros de n + k·|φ| bits (int_decision); os dois registradores ficam abaixo de 2^(L² + 4L + 4), a comparação é decideSAT '
291091            '(same_output, register_bits), e AFronteira equivale a existir máquina polinomial para essa comparação (exact_target) [REAL]. A fórmula da fita vai '
291092            'à forma tipada sem perder o Nome (tape_sat), e um dígito em oitavos a menos de 1/5 da razão dá o bit (output_from_response) [REAL, sob o dígito '
291093            'dado]. Calcular os registradores é soma sobre 2^L palavras [OPEN].',
291094            '[REAL] O medidor, a grade e o relógio do verbo (módulos Verbo418.Meter, Verbo418.Grid, Verbo418.VerboClock): um medidor de faixa finita que '
291095            'acompanha as configurações reais dá máquina polinomial e AFronteira (frontier_of_meter); a grade inteira, com metade a cada q passos, também '
291096            '(grid_machine); a taxa sai de um termo cruzado não nulo (identify_rate), a parte fixa sozinha não marca a primeira parada (fixed_cannot_time), e um '
291097            'acoplamento local que incorpora a configuração no fluxo dá AFronteira (frontier_from_flow) [REAL, sob o medidor, a grade ou o acoplamento]. '
291098            'Paredes: para o decisor exaustivo, nenhum medidor polinomial nem grade polinomial vale (exhaustive_obstruction, grid_exhaustive_obstruction) '
291099            '[REAL]. As hipóteses para uma máquina real seguem [OPEN].',
291100            '[REAL] As três dobras: os cortes, o toro e o meio-tempo (módulo Fronteira418.AsTresDobras): o peso de uma palavra depois de k cortes de fator r é r '
291101            'elevado a k vezes o número de cláusulas que ela viola (peso, sobre custoCNF, no kernel desde antes); os cortes formam semigrupo '
291102            '(os_cortes_sao_semigrupo), nas palavras de custo zero o corte não tira nada (na_borda_o_corte_nao_tira), e fora delas, com 0 ≤ r ≤ 1, o peso depois '
291103            'de k cortes é no máximo r^k (fora_da_borda_o_corte_tira); o cubo das palavras tem 2^n pontos, e o feixe é a soma dos pesos de todas elas '
291104            '(o_toro_tem_dois_a_n_pontos, o_toro_num_tempo); o meio-tempo ln 2/β divide ao meio (meioTempo, o_meio_tempo_divide_ao_meio), e com n + 1 '
291105            'meios-tempos de cortes, isto é, (n + 1)·ln 2 ≤ β·k, vale 2^n·(1 − β)^k < 1 (os_meios_tempos_em_cortes, o_meio_tempo_paga_a_entropia); então, para '
291106            'toda taxa β com 0 < β ≤ 1, o feixe de fator 1 − β é ao menos 1 se e somente se há Nome, e a sua parte inteira é o número de Nomes (as_tres_dobras) '
291107            '[REAL]. Parede: a leitura que compara o feixe com 1 acerta toda fórmula de n letras se e somente se 2^n·r^k < 1 (o_meio_tempo_e_exato); com menos '
291108            'cortes, a cláusula vazia, que não tem Nome, passa da leitura (sem_a_entropia_paga_a_leitura_erra) [REAL]. Parede da fita: o feixe soma 2^n pesos; '
291109            'escrever na fita, com relógio polinomial e recebendo só a fórmula, o bit que essa leitura dá é o mesmo que AFronteira '
291110            '(as_tres_dobras_na_fita_e_a_fronteira, que é a_hipotese_na_fita_e_a_fronteira, do módulo OPrecoDoReconhecimento, no kernel desde antes) [REAL]. Que '
291111            'o corte seja o passo 1 − β sobre cada cláusula violada, que a borda sejam os Nomes, que o toro seja o cubo das palavras e que cada meio-tempo grave '
291112            'um bit de entropia é a leitura do módulo [ONTO]; a taxa β deste módulo é um real qualquer com 0 < β ≤ 1, e o módulo não a liga a β_TGL; o número de '
291113            'cortes é linear em n, e o custo de fita de ler o toro num tempo é a fronteira; AFronteira segue [OPEN].',
291114            '[REAL] O ótimo e o perfeito: a fração das cláusulas e a probabilidade de acerto (módulo Fronteira418.OOtimoEOPerfeito): contando as cláusulas que '
291115            'uma leitura cumpre, com a mesma conta do verificador da fita (satisfeitas, tudo_cumprido), numa fórmula sem cláusula vazia uma das duas leituras '
291116            'constantes cumpre ao menos metade das cláusulas (a_metade_e_garantida); para toda fração a/b menor que um há fórmula sem Nome com uma leitura que '
291117            'cumpre ao menos a/b das cláusulas (o_otimo_nao_e_o_nome; em 988/1000, o_otimo_de_noventa_e_oito_e_oito_nao_e_o_nome); para 0 < a ≤ b, a fórmula '
291118            'acolchoada, com a cópias da fórmula e (b − a)·m cláusulas vazias, m o número de cláusulas (acolchoa, de b·m cláusulas, comprimento_acolchoa), tem '
291119            'leitura que cumpre ao menos a/b das suas cláusulas se e somente se a fórmula tem Nome (o_limiar_e_o_nome; em 988/1000, '
291120            'o_limiar_de_noventa_e_oito_e_oito), e o bit desse limiar é decideSAT (o_bit_do_limiar_e_o_decideSAT) [REAL]: decidir se o ótimo chega a uma fração '
291121            'fixa é decidir o Nome. Num procedimento com moeda, que propõe uma leitura para cada lance de um tipo finito, o lance que passa no verificador da '
291122            'fita dá Nome (acha, sem_falso_positivo); se, numa fórmula com Nome, no máximo 12 de cada 1000 lances não acham, a resposta de k lances (repete) '
291123            'erra em no máximo uma fração 2^(−6k) das sequências de lances, e numa fórmula sem Nome não erra em nenhuma (a_repeticao_apaga_o_erro, com '
291124            'sem_nome_nunca_erra e as_falhas_caem) [REAL, sob a hipótese dos lances]. Parede: a resposta constante sim acerta 988 de 1000 fórmulas de uma '
291125            'amostra, a resposta constante não acerta 988 de 1000 de outra, e o bit muda entre a fórmula vazia e a cláusula vazia '
291126            '(o_acerto_medio_depende_da_amostra) [REAL]: acerto médio, sem dizer em quais fórmulas, não é decisão. Limite: nenhuma máquina de fita é escrita '
291127            'neste módulo, nem para o limiar nem para a repetição, e a escrita do acolchoamento na fita não está tipada; que garantir em tempo polinomial mais '
291128            'de 7/8 das cláusulas nas fórmulas de três lados com Nome já seja NP-difícil (Håstad 2001) e que um procedimento polinomial com moeda que ache o '
291129            'Nome com chance fixa ponha NP em RP são [KNOWN] e não estão tipados no kernel; a pergunta com moeda não é AFronteira, que pede máquina sem moeda; '
291130            'AFronteira segue [OPEN].',
291131            '[REAL] A cota inferior da exaustiva (módulo Residuo418.ActualSteps): para a máquina exaustiva fixa, numa fórmula sem Nome, os passos reais são ≥ '
291132            '2^L, com L o comprimento da codificação (actual_lower, paid_lower) e ficam entre essa cota e o tempo da máquina (actual_sandwich); nenhum polinômio '
291133            'limita essa máquina em todas as fórmulas (no_polynomial_clock); todo decisor polinomial seria outra apresentação (distinct_presentation) [REAL]. A '
291134            'cota é dessa máquina; nada diz de outra máquina, e não refuta AFronteira.',
291135            '[REAL] O espaço, as visitas e a mesma entrada (módulos Residuo418.Space, Residuo418.Returns, Residuo418.Meeting): a exaustiva usa no máximo 2|w| + '
291136            '1 células de pilha em toda configuração alcançada, inclusive em entrada malformada (space_bound); numa fórmula sem Nome, a lente da zona toma só '
291137            'dois valores e visita a zona 1 ao menos 2^L vezes (two_bins, exponential_visits); na mesma entrada, pilha linear convive com 2^L passos '
291138            '(stack_and_time), e numa família em que o leitor podado é imediato a exaustiva ainda gasta 2^L (same_input) [REAL]. Espaço linear não dá tempo '
291139            'polinomial.',
291140            '[REAL] A bacia (módulo Residuo418.Basin): AFronteira equivale a um campo limitado de posições distintas e de visitas por posição, ambos polinomiais '
291141            '(frontier_iff, height_iff); o tempo é o produto do campo pelas visitas (time_product); um bilhete local que separa as visitas dá AFronteira '
291142            '(local_ticket_suffices) [REAL; o último sob o espaço, o tamanho e o bilhete]. As equivalências reescrevem AFronteira; o bilhete não está construído '
291143            '[OPEN].',
291144            '[REAL] A máquina de cinco pilhas (módulos TM2Ativa418.Machine, TM2Ativa418.Cells, TM2Ativa418.Survey, TM2Ativa418.Search): a máquina de cinco '
291145            'pilhas varre os sinais e o contador só paga acarretos nas posições livres (varredura, rodada); o posto do contador é < 2^count (rank_lt); a '
291146            'varredura de preparação monta a tabela em 2L + 1 passos (survey_result); um incremento custa ≤ |d| + 1 passos (carry), e n candidatos custam n '
291147            'vezes um custo por candidato (search) [REAL].',
291148            '[REAL] A capacidade e a massa (módulos TM2Ativa418.Capacity, TM2Ativa418.MassBound): se há Nome, ele está entre as preenchidas da tabela '
291149            '(complete); os índices mistos são no máximo a raiz inteira de L (capacity), porque cada índice misto custa dois marcadores e duas cadeias na '
291150            'entrada (mixed_weight) [REAL].',
291151            '[REAL] O leitor de cinco pilhas (módulo TM2Ativa418.Reader): a máquina é um decisor real de decideSAT no contrato do Mathlib (solver, execution), '
291152            'com relógio ≤ 2^r·(6L + 4) + 8L + 10, r a raiz inteira de L (clock_upper) [REAL]. O relógio é subexponencial, não polinomial.',
291153            '[REAL] A barreira, a família e os gêmeos (módulos TM2Ativa418.Lower, TM2Ativa418.Barrier, TM2Ativa418.Family, TM2Ativa418.Twins): a busca longa '
291154            'custa o prefixo inteiro (long_search); numa fórmula sem Nome, 2^largura ≤ relógio (clock_lower); na família dos pares contraditórios, nenhum '
291155            'polinômio limita o relógio (no_polynomial), e não há realização de uma transição para esse leitor (no_realization); a família vence todo polinômio '
291156            '(beats); nos gêmeos com Nome, a ordem do contador custa 2^n (high_cost), e ser satisfazível não ajuda (sat_alone_loses) [REAL]. Valem só para esse '
291157            'leitor.',
291158            '[REAL] Cedo, critério e pontos de controle (módulos TM2Ativa418.Early, TM2Ativa418.Criterion, TM2Ativa418.Checkpoints, TM2Ativa418.Bench): o '
291159            'relógio é limitado pelo trabalho até o primeiro acerto (early_upper), e esse acerto cedo é necessário (early_necessary); o salto polinomial '
291160            'equivale ao acerto cedo em polinômio de candidatos (criterion), e se a primeira atribuição satisfaz, 14L + 14 passos bastam (first_success); com '
291161            'largura logarítmica, o relógio é polinomial e há ponto de controle (bounded_ticks, polynomial_checkpoint) [REAL, sob a largura]; a saída parada '
291162            'coincide com as leituras do psibit (absolute_output, ratio_output) [REAL, sob calibração]. TM2Ativa418.Bench só define a execução com combustível, '
291163            'sem teorema. O acerto cedo em polinômio não está mostrado em nenhum domínio sem hipótese [OPEN].',
291164            '[REAL] O pareamento e a rede protegida (módulos Pareamento418.Pairing, Pareamento418.Network, Pareamento418.Split): a rede protegida tem tamanho '
291165            'polinomial (network_bound); a palavra a satisfaz se e somente se os dois lados do corte coincidem (exact_pair); o leitor por camadas é correto '
291166            '(sound), e o livro é limitado por baixo e por cima (ledger_lower, ledger_upper); em toda ordem há um corte mediano que separa t pares (split_order) '
291167            '[REAL; a cota de cima sob uma cota das camadas]. Pareamento418.Network só define a rede.',
291168            '[REAL] A parede em toda ordem (módulo Pareamento418.AllCuts): para toda renomeação das letras, a rede protegida é satisfazível e há um corte com ao '
291169            'menos 2^t registros e livro ≥ 2·2^t (every_order); a parede vale em toda ordem (pr_wall); nenhum polinômio do tamanho da fórmula limita os restos '
291170            'em alguma ordem lida de cada fórmula: o alvo em alguma ordem é refutado (no_order) [REAL]; para todo polinômio há uma fórmula cujo livro e cujo '
291171            'custo, em toda ordem, o excedem (clock_obstruction) [REAL]. Vale para o leitor por camadas; não refuta AFronteira nem toca outra máquina.',
291172            '[REAL] A poda viva e o que ela paga (módulos Pareamento418.Pruning, Pareamento418.Pay): o leitor vivo é o empacotamento do passo iterado '
291173            '(live_trace) e tira só um registro por camada (live_count); na rede protegida há um corte com 2^t registros vivos (pruned_cut); toda máquina de '
291174            'fita que guarda todos os registros vivos de uma vez precisa de mais de p(tamanho) passos numa fórmula, para todo polinômio p e toda ordem '
291175            '(tape_wall) [REAL]. A parede é de quem guarda todos os registros vivos.',
291176            '[REAL] As guardas de razão e o índice (módulos Pareamento418.RatioGuard, Pareamento418.DigitalGuard, Pareamento418.Integrated): com uma leitura z a '
291177            'menos de β/4 da razão, a guarda decide (ratio_correct) dentro de um prazo da ordem de n ln 2/β (adaptive_ratio); a versão em inteiros decide com '
291178            'registradores de w bits (digital_correct) e quantiza a leitura (quantize); um índice só decide (one_index), e o primeiro índice que decide coincide '
291179            'com o relógio do pareamento (pairing_clock) [REAL, sob leituras calibradas]. A leitura calibrada é hipótese; o custo de obtê-la não está dado '
291180            '[OPEN].',
291181            '[REAL] As quatro leituras, a parada física e o primeiro fecho (módulos Pareamento418.Compare, Pareamento418.PhysicalStop, '
291182            'Pareamento418.Tetelestai): o corte na fita é n com Nome e o tempo de fecho sem Nome (pr_cut), e quatro leituras coincidem (four_readings) [REAL, '
291183            'sob o pagamento dado]; a configuração não muda se e somente se a máquina parou (no_change_iff_halt), e a saída é verdadeira se e somente se a '
291184            'partição no tempo de parada é ≥ 1 (terminal_partition); o primeiro fecho vem antes do número de nomes da fita (first_close), o veredito é o sinal e '
291185            'a partição (paired_reading), e no leitor de cinco pilhas o custo por observação é 2^largura menos o salto (tape_cost_per_observation) [REAL]. As '
291186            'partições têm 2^n termos; nenhum desses módulos dá custo polinomial.',
291187            '[REAL] O corte unário e a lente inteira (módulos Cota418.CorteUnario, Cota418.LenteInteira): com índices em unário, a largura de todo corte cabe na '
291188            'raiz de 2L (width_sqrt), e o leitor residual lê o bit na camada L com relógio ≤ (L + 1)(1 + 2^s), s a raiz de 2L (residual_clock, '
291189            'decision_and_clock); o contador do leitor gasta no máximo esse orçamento (unary_budget); a imagem inteira da partição é exata (exact_image), o '
291190            'limiar inteiro decide (integer_threshold), e o dígito mais alto é o número de soluções (top_digit) [REAL]. O relógio é subexponencial, não '
291191            'polinomial; calcular a imagem é soma sobre 2^n palavras.',
291192            '[REAL] O par, a árvore e a orientação (módulos Residuo418.Pair, Residuo418.Orient): há Nome se e somente se uma das duas faces fixadas da letra tem '
291193            'Nome (project_name), e a árvore das guardas com folha exata decide (total) [REAL, sob folha exata]; recolorir cada letra pela primeira ocorrência '
291194            'preserva o Nome (painted_name) e não depende da cor de partida (orient_invariant) [REAL]. A orientação não limita custo.',
291195            '[REAL] As guardas gulosas, o limite e o livro (módulos Residuo418.Guard, Residuo418.Limit, Residuo418.Fee): as guardas gulosas deixam a fórmula de '
291196            'dois lados (guards_work) e ficam a no máximo três vezes a menor cobertura (near_optimal); na família difícil, toda cobertura tem ao menos n letras '
291197            '(minimum_large) e o pagamento é ≥ 2^n − 1, para todo preço por folha (guard_limit); o pagamento é limitado pela cobertura, com 2^(3|h|) folhas '
291198            '(paid), e é polinomial com cobertura logarítmica (log_paid) [REAL; as cotas de cima sob a cobertura dada]. A cobertura pequena para toda fórmula '
291199            'não está mostrada [OPEN].',
291200            '[REAL] A listra, o espelho e o caso duro (módulos Residuo418.Peel, Residuo418.Mirror, Residuo418.Cases): uma atribuição parcial em listra cobre os '
291201            'blocos e remove a parede das guardas na família difícil (peel_blocks); espelhar a polaridade preserva resposta e tamanho, mas a listra fixa erra e '
291202            'o pagamento volta a ser ≥ 2^(n+1) − 1 (mirrored_gap); na família dura, de tamanho 9n² + 17n + 36, sem Nome, a regra com orientação e listra paga ≥ '
291203            '2^n − 1 (hard_bill) [REAL]. Cada parede é da regra na sua família.',
291204            '[REAL] A dobra, a junção e as duas famílias (módulos Residuo418.Fold, Residuo418.Join, Residuo418.Two, Residuo418.Schedule): quando as duas faces '
291205            'de uma letra se pareiam, basta ler um filho, e a dobra decide (fold_correct), com conta polinomial se 2^profundidade é polinomial no tamanho '
291206            '(fold_polynomial); a junção funde ramos dominados e decide (project_correct), com n + 1 nós na família dos grupos (projected_nodes); na família '
291207            'pareada a dobra tem n + 1 nós, e na simples 2^(n+1) − 1 (paired_nodes, plain_nodes); a ordem das guardas sai sozinha nos grupos (automatic_order), '
291208            'e os gêmeos separam n + 1 de 2^(n+1) − 1 nós (count_twins) [REAL; a cota polinomial sob a profundidade].',
291209            '[REAL] O prisma, o projetado, o estável e a tabela (módulos Residuo418.Reader, Residuo418.Projected, Residuo418.Stable, Residuo418.NoTable): o '
291210            'leitor do prisma decide toda fórmula (decide_fold), com conta limitada por 2^profundidade (prism_bound); o projetado decide toda fórmula sem '
291211            'hipótese (every_formula) e é polinomial sob a profundidade (projected_polynomial); o núcleo orientado e descascado decide (correct), e na família '
291212            'dura ainda paga ≥ 2^n − 1 (remaining); o leitor sem tabela decide (reads_all) e remove a parede antiga na família das triplas, em que a rota antiga '
291213            'custava ≥ 2^(n−1) (old_wall_removed) [REAL; as cotas polinomiais sob a profundidade ou a cobertura]. A profundidade polinomial em geral não está '
291214            'mostrada [OPEN].',
291215            '[REAL] O corte de posto pequeno (módulo Residuo418.Cut): no corte de uma família de dois lados há 2^n linhas distintas (rows_distinct), mas o posto '
291216            'é ≤ n + 1 (small_rank), e a linha máxima basta à projeção existencial (three_measures) [REAL]. Linhas distintas e posto são medidas diferentes do '
291217            'mesmo corte.',
291218            '[REAL] A cauda e o resíduo que não se lê do tamanho (módulos Residuo418.Tail, Residuo418.Quick): três fórmulas sem Nome, do mesmo tamanho n² + 6n + '
291219            '12 e do mesmo custo, têm relógios 1, 3 e 2^(n+2) − 1 na regra de Boole podada (clocks, identical_cost); os seus espectros de partição e de cauda '
291220            'são iguais (spectra, constant_spectrum), e nenhuma função do tamanho e do custo dá o resíduo (residual_not_determined) [REAL]. Residuo418.Quick é '
291221            'uma cópia autônoma, que não importa o kernel: redefine a codificação e a regra podada e repete, sobre essas cópias, os teoremas de Residuo418.Tail '
291222            'até identical_cost, sem os três últimos.',
291223            '[REAL] O bloqueio relativo (módulo Bloqueio418.Relative): há Nome na união de duas fórmulas se e somente se a cobertura restrita ao domínio da '
291224            'primeira é menor que esse domínio (domain_gap); uma família de peso abaixo da capacidade, com a mesma cobertura, dá uma palavra que satisfaz '
291225            '(build_at_capacity) [REAL, sob a família dada]; os produtos independentes são contados (independent_count) [REAL]. A família de peso baixo não está '
291226            'construída em geral [OPEN].',
291227            '[REAL] A correção da eliminação (módulos Existencia418.Local, Existencia418.Decide, Existencia418.Tape, Existencia418.Link): a coleta projeta o '
291228            'balde da letra na sua fronteira (collect_ok), com 2^|s| linhas por tabela de escopo s (keys_count); a resposta da eliminação é haver atribuição que '
291229            'cumpre toda cláusula (answer_iff), também na leitura em lista de bits (fit, finite_iff); o bit é decideSAT (bit_on_pr), e o comprimento da entrada '
291230            'na fita é o tamanho unário mais 2 (encoding_size) [REAL]. Existencia418.Execute e Existencia418.Padded só definem as tuplas de execução (trial, '
291231            'compareUniverse), sem teorema.',
291232            '[REAL] O livro e as cotas condicionais (módulos Existencia418.Charge, Existencia418.Window, Existencia418.Narrow, Existencia418.Plan): o custo é '
291233            'polinomial no volume (polynomial_in_volume) e na largura logarítmica (poly_if_narrow); com janela w, a eliminação descendente é exata sem hipótese '
291234            '(down_exact) e polinomial quando 2^(w−1) é polinomial no tamanho (log_window); nas famílias alinhadas, a largura é ≤ 2 (width_two), e na cadeia '
291235            'local o volume é ≤ 10n + 1 (same_chain); o esqueleto prevê o volume (forecast), a escolha entre as duas ordens toma a de menor volume (min_volume), '
291236            'a leitura das duas é exata (both_exact), e com janela estreita o custo pareado é polinomial (paired_window) [REAL; as cotas sob volume, largura ou '
291237            'janela].',
291238            '[REAL] A parede densa, a de todas as ordens e o roteador (módulos Existencia418.DenseWall, Existencia418.AllOrders, Existencia418.Three, '
291239            'Existencia418.Route): na família densa, satisfazível e de dois lados, o custo é ≥ 2^(n−1) (dense_actual) para todo primeiro pivô '
291240            '(every_first_pivot); se toda dupla de índices coocorre, todo cronograma paga volume ≥ 2^(n−1) (all_orders), e o custo pareado também '
291241            '(paired_exponential); a família de largura exatamente 3 paga o mesmo (triples_obstruction); o roteador, que lê o fecho de largura 2 nas fórmulas de '
291242            'dois lados, é correto (route_correct), polinomial nelas (binary_polynomial), e paga ≥ 2^(n−1) nas triplas (explicit_counterfamily) [REAL]. São '
291243            'paredes deste algoritmo e deste livro, não cotas para SAT.',
291244            '[REAL] A cadeia: o fecho com 2^n linhas e a eliminação de volume linear na mesma entrada (módulos Existencia418.Chain, Existencia418.ChainCore, '
291245            'Existencia418.Limits.Chain, Existencia418.Limits.ChainCore, Existencia418.Joint, Existencia418.Reflect, Existencia418.Transfer, '
291246            'Existencia418.Latest): na família da cadeia, satisfazível, o fecho por resolução truncado em largura 2n tem ≥ 2^n linhas distintas depois de n + 1 '
291247            'sucessões (actual_round), e todo livro de implicados que as subsuma tem 2^n primos implicados (exponential), com pivô máximo e com qualquer pivô; '
291248            'as cópias autônomas dão a mesma família de 2^n primos por injeção (injective_prime_family, actual_family) [REAL]. Na mesma entrada '
291249            '(identical_input), a eliminação descendente tem volume ≤ 10n + 1 e custo polinomial (separation); o espelho dos índices preserva o bit e o custo '
291250            'barato (same_bit, cheap); a reflexão transfere o volume (active_transfer, planned_chain); com janela logarítmica a eliminação é polinomial '
291251            '(log_window_on_pr), e a família de pivô máximo separa as duas rotas (maximum_pivot_separation) [REAL]. A parede é da enumeração explícita do fecho '
291252            'nesta família; a eliminação a lê com volume linear e custo polinomial, nas unidades do livro.',
291253            '[REAL] A multiplicidade: suporte pequeno, lista enorme (módulos Existencia418.Multiplicity, Existencia418.Pr.Multiplicity): para duas cláusulas '
291254            'binárias, o fecho truncado em largura 2 tem no máximo 3 linhas distintas (three_only), mas a lista crua tem comprimento ≥ 2^m, m = 2^t, na sucessão '
291255            't + 2 (raw_length, support_and_list), e no prazo do fecho passa de 2^N, N = 2^26 (at_deadline); com janela w, a decisão sai em um número de rodadas '
291256            'contado (window_decision) [REAL]. Sem a restrição de pivô, a lista também cresce (raw_multiplicity), com suporte ≤ 27 (support_and_list) [REAL]. '
291257            'Deduplicar mantém o suporte pequeno; o custo de cada rodada não é passo de fita.',
291258            '[REAL] O fecho como projeção, em prazo contado (módulos Existencia418.Limits.ReadDeadline, Fecho418.ReadPR, Fecho418.NoCut): o fecho é projeção '
291259            'idempotente (o_fecho_e_projecao); a cláusula vazia está no fecho se e somente se não há Nome (a_resposta_esta_no_ponto_fixo); a sucessão para '
291260            '(a_sucessao_para); o fecho truncado é correto para toda fórmula, largura e sucessão (o_fecho_truncado_e_correto); onde o truncamento não corta, o '
291261            'conjunto saturado sem a vazia tem leitura (o_saturado_sem_vazia_tem_leitura) e a resposta está na sucessão (a_resposta_esta_na_sucessao); a '
291262            'resposta sai em prazo contado (a_resposta_em_prazo_contado), e nas cláusulas de até dois lados no passo |f| + (2n + 1)² + 1 '
291263            '(o_triangulo_aberto_em_prazo_contado) [REAL; a completude sob o não corte]. Nas unidades positivas, o não corte exige largura k ≥ n '
291264            '(positive_units_force_width) [REAL]. Existencia418.Limits.ReadDeadline repete, no seu espaço de nomes, os enunciados dos seis módulos do fecho já '
291265            'no kernel (OFechoComoProjecao, OFechoTruncado, OFechoCompleto, OFechoInteiro, OPrazoDoFecho, ODoisLadosEmPrazo); Fecho418.ReadPR e Fecho418.NoCut '
291266            'repetem parte deles. O prazo é polinomial só para k fixo.',
291267            '[REAL] Os suportes, o tetraedro, a ponte de paridade e a cobertura (módulos Fecho418.Supports, Fecho418.Tetra, Fecho418.Bridge, Fecho418.Covered): '
291268            'sob o não corte, a sucessão das unidades tem ao menos 2^m cláusulas distintas (many_supports); as quatro restrições XOR sobre seis letras não têm '
291269            'Nome (tetra_unsat), toda cláusula do fecho truncado em largura 3 contém uma entrada (invariant), e a vazia está no fecho, mas em nenhuma sucessão '
291270            'truncada (exact_gap) [REAL]. O certificado de paridade local é correto (signal_sound), vê a vazia onde o fecho truncado não vê (strict_gain), e '
291271            'custa no máximo 13·|f|² + 5·|f| + 1 (budget_bound) [REAL]; um teste de cobertura finita decide sob as hipóteses de cobertura e limite (decision, '
291272            'check_spec) [REAL, sob a cobertura]. O certificado de paridade é suficiente, não um decisor geral.',
291273            '[REAL] O leitor de profundidade limitada, a cadeia de mortes e o meio (módulos Escolha418.BoundedReader, Escolha418.Chain, Escolha418.Relay): com '
291274            'largura k ≥ n − 1, a vazia está na sucessão n se e somente se não há Nome (empty_in_depth), e o leitor que propõe uma palavra e lê o fecho nunca '
291275            'fica sem resposta (complete_reader); na largura 3, uma fórmula dada fica não lida em qualquer número de rodadas (width_three_still_silent) [REAL]. '
291276            'A cadeia de mortes por qualquer ordem resolve toda entrada (solves, every_input), com relógio limitado se cada morte cresce pouco (descent_clock), '
291277            'e o transporte composto encurta a conta para |f| + 1 (short_account) [REAL]. Se toda ocupação do meio reduz a cláusulas de até dois lados, a '
291278            'decisão se lê pelo meio (a_decisao_pelo_meio, o_meio_que_abre_os_triangulos), com 2^|S| ocupações (as_ocupacoes_sao_duas_a_s); há fórmula com Nome '
291279            'em que toda morte sobe o peso (ha_nome_onde_toda_morte_sobe_o_peso); a morte crua preserva o Nome (death_iff), não volta (no_return) e reduz o '
291280            'suporte (decreases_support) [REAL]. Um meio pequeno para toda fórmula não está mostrado [OPEN].',
291281            '[REAL] O pico, o volume cru, o prazo linear e o recorte (módulos Escolha418.Peak, Escolha418.RawVolume, Escolha418.LinearDeadline, '
291282            'Escolha418.Clipped): eliminar primeiro os índices altos dos seletores deixa ≥ 2^n linhas (large_cut), e todo cronograma que começa assim tem '
291283            'relógio ≥ 2^n (original_clock_lower), com entrada de tamanho polinomial (growing_bill); numa família sem Nome de tamanho 2i + 16, a lista crua do '
291284            'pivô máximo chega a 2^N linhas, N = 2^(2i+14) (full_run, actual_schedule) [REAL]. A cauda da partição é ≤ 2^n·e^(−s) (tail_bound) e cai abaixo de '
291285            '1/3 num limiar exato (threshold); um prazo afim em n basta (affine_sufficient), e uma leitura da soma com erro aditivo < 1/3 decide '
291286            '(deadline_reader); z a menos de 1/3 da partição dá o número de soluções (exact_count), e depois do recorte basta a exatidão do próprio bit '
291287            '(clipped_reading, clipped_from_bit), mas recortar antes de descontar pode falhar (clipping_before_a_discount_can_fail) [REAL; as decisões sob a '
291288            'leitura dada]. Obter a leitura da soma de 2^n termos segue [OPEN].',
291289            '[REAL] O corte de uma letra e a entrega da palavra (módulos PalavraCNF418.Post, PalavraCNF418.Delivery, PalavraCNF418.Wire, PalavraCNF418.Budget, '
291290            'PalavraCNF418.Priority, PalavraCNF418.Check): a imagem do corte é a projeção existencial na letra (image_ok), e o modelo da imagem se transfere à '
291291            'fórmula (transfer); cada eliminação preserva o Nome (step_sat), o sinal completo lê o Nome (complete), e para toda CNF o receptor devolve nada se '
291292            'não há Nome, senão uma palavra que verifica, sem chamar o leitor de SAT (all_cnf); a ida e volta em bits é exata (wire_ok, verified); o pacote é '
291293            'limitado pelo tamanho mais a massa gerada (total_bill, packet_bound); numa fórmula dada, as duas prioridades entregam palavras diferentes e ambas '
291294            'verificam (two_priorities) [REAL]. PalavraCNF418.Check só define uma bateria para duas letras. A massa gerada não tem cota polinomial (próximo '
291295            'item).',
291296            '[REAL] A parede do remetente (módulos PalavraCNF418.Selectors, PalavraCNF418.Forced, PalavraCNF418.Lift): toda CNF sem auxiliares cujos modelos são '
291297            'exatamente a projeção dos seletores tem ao menos 2^n cláusulas (exact_projection, projection_lower); o remetente descendente produz ≥ 2^n cláusulas '
291298            'nessa família (sender_lower), e a massa gerada é ≥ 2^n menos uma parcela polinomial (bill_separation); o remetente do cofator falso é o mesmo e '
291299            'paga o mesmo (same_projection, zero_sender_lower) [REAL]. Valem para esse remetente e essa ordem de pivôs; não são cota para SAT.',
291300            '[REAL] O escudo e a escolha (módulos PalavraCNF418.Shield, PalavraCNF418.Choice): o escudo dobra no máximo o tamanho (twice_input), a palavra que '
291301            'começa em verdadeiro o satisfaz (easy), e a que começa em falso o satisfaz se e somente se o resto satisfaz a fórmula (hard); a palavra '
291302            'reconstruída pelo traço do cofator falso é a de referência (same_word), o traço devolve nada se e somente se não há Nome (all_pr), e no escudo o '
291303            'primeiro bit da execução é o bit (executable_first); uma política que conserva a viabilidade decide (policy_decides) [REAL; o último sob a '
291304            'política]. Conservar a viabilidade já pede a decisão de SAT.',
291305            '[REAL] A referência e a mensagem (módulos PalavraCNF418.Reference, PalavraCNF418.MessageBound, PalavraCNF418.Pieces): na família das unidades, '
291306            'nenhum decodificador recupera a testemunha só do bit de existência (no_existence_decoder), e os sinais da fórmula bastam (signs_suffice); uma '
291307            'mensagem de b bits que recupere a testemunha tem n ≤ b (short_signal_impossible), com referência de r bits n ≤ b + r (reference_budget), e o bit de '
291308            'existência sai de graça (existence_is_free) [REAL, sob a recuperação]; a referência se divide em cabeça e cauda (split_suffices) [REAL]. A cota é '
291309            'de informação, para quem vê só a mensagem; quem lê a fórmula escapa.',
291310            '[REAL] As interseções explícitas e a CNF sinalizada (módulos Compressao418.ExplicitIntersections, Compressao418.ExplicitSignedCNF): a função '
291311            '“nenhuma violação” tem coeficientes únicos na soma de interseções (unique_coefficients), e toda tal soma tem ao menos 2^t termos (explicit_lower), '
291312            'enquanto a mesma função é produto de t fatores (factored); o mesmo vale para as 2t cláusulas de três literais da família (signed_cnf_lower) [REAL]. '
291313            'A cota é dessa representação; o produto fatorado escapa.',
291314            '[REAL] O avaliador fatorado e o resíduo racional (módulos Compressao418.Factor, Compressao418.Residual): o avaliador fatorado da fita crua coincide '
291315            'com a entrada exata (factorization), usa um número polinomial de chamadas de máscara para grau d fixo (mask_calls), e dá o veredito quando a '
291316            'desigualdade do certificado ocorre (compressed_verdict); os testes racionais na fita crua dão o veredito nos dois sentidos (raw_verdict), com um '
291317            'número polinomial de entradas para d fixo (polynomial_jobs, certified) [REAL, sob o certificado dado]. Cada entrada é, por definição, soma sobre as '
291318            'palavras; a existência de certificado de grau pequeno não está mostrada [OPEN].',
291319            '[REAL] As camadas, a medida de Bernoulli e a obstrução de grau (módulos Compressao418.Basis, Compressao418.Bernoulli, Compressao418.Expand, '
291320            'Compressao418.WeightedLayers, Compressao418.SubsetLayers, Compressao418.Obstruction, Compressao418.Sparse, Compressao418.Refutation): a mudança de '
291321            'base entre monômios e polinômios centrados é exata (basis_change); os polinômios são ortogonais na medida produto (orthogonal), com as entradas '
291322            'exatas da matriz (kernel_entry); o teste de camada ponderada é não negativo (weighted_layer_test), e as formas das camadas também, com 4(d + 1) ≤ t '
291323            '(layer_nonneg, lower_nonpos, subset_nonneg); por isso, no bloco de t violações, a pontuação é ≤ 0 (nonpositive_score), e pontuação positiva exige t '
291324            '< 4(d + 1) (necessary_degree) [REAL, sob as hipóteses de grau]; um suporte de k literais cobre poucas escolhas (capacity), e cobrir todas exige 2^k '
291325            'suportes (sparse_floor) [REAL]; a instância de 84 cláusulas sobre 9 letras não tem Nome (impossible_control) [REAL]. Valem para esse teste, essa '
291326            'medida e esse grau.',
291327            '[REAL] A paridade afim, a imagem e o livro (módulos Paridade418.Affine, Paridade418.Image, Paridade418.Distinct, Paridade418.Mixed, '
291328            'Paridade418.Groups, Paridade418.Bill, Paridade418.Lower): a eliminação gaussiana em GF(2) decide os sistemas afins (solve_iff) com livro polinomial '
291329            '(paid_affine); a eliminação calcula a imagem exata (image_exact) com 2^posto palavras distintas (image_count, no_repeats, distinct_power); a '
291330            'mistura de equações e disjunções afins decide (mixed_iff) com livro polinomial vezes 1 + 2^posto (paid_mixed), polinomial quando o posto é limitado '
291331            '(paid_small_rank); os grupos decidem (groups_decide) com o mesmo fator (complete_bill); numa família satisfazível trivial, a imagem completa tem '
291332            '2^(k+2) palavras (easy_exponential) [REAL]. A parede é de materializar a imagem, não de SAT; só sistemas afins e grupos.',
291333            '[REAL] A contagem, os buracos e o plano de Fano (módulos Paridade418.Count, Paridade418.Holes): o certificado de contagem refuta as triplas que '
291334            'pedem mais arestas bicolores do que cabem (insufficient_pairs), como no plano de Fano (plane_impossible); o teste dos subconjuntos que faltam '
291335            'refuta a repartição (no_split), como na instância de nove (nine_with_holes) [REAL, sob o certificado].',
291336            '[REAL] A primeira letra, a armadilha e a entrada única (módulos Fatoracao418.FirstLetter, Fatoracao418.Trap, Fatoracao418.OneEntry): a leitura pela '
291337            'primeira letra decide toda fórmula (readFirst_correct) e, quando toda cláusula de três lados toca essa letra, custa polinomial '
291338            '(forced_first_charged_decision); a armadilha, sem Nome, custa ≥ 2^k ao leitor de ordem fixa (trap_cost, trap_unsat), e com uma letra renomeada '
291339            'custa ≤ 2 folhas (two_orders); calcular uma entrada de suporte de par decide SAT (pair_decides, one_entry_reduction) [REAL]. É redução, não cota '
291340            'inferior.',
291341            '[REAL] As projeções de pares e de paridade, a grade, a maioria e o tecido (módulos Fatoracao418.PairProjection, Fatoracao418.ParityProjection, '
291342            'Fatoracao418.GridCut, Fatoracao418.GridFusion, Fatoracao418.Majority, Fatoracao418.Woven): toda CNF sem auxiliares equivalente ao “ou” de pares tem '
291343            '2^k cláusulas (auxiliary_free_lower), e com k seletores basta tamanho linear (existential_bridge), como a varredura de k sondas (decide_pairs); a '
291344            'paridade de h + 1 bits pede 2^h cláusulas (parity_lower), também depois da fusão por bit comum (fused_lower); na grade r por r, região equilibrada '
291345            'tem corte ≥ r (cut_lower), toda árvore de fusão tem uma parte com esse corte (every_tree_has_cut), e alguma região pede 2^(r−1) cláusulas '
291346            '(explicit_tree_lower), também na projeção da união (cut_union, projected_lower) [REAL, sob as especificações]; uma relação é reconhecida pelas suas '
291347            'sombras em pares se e somente se é fechada pela maioria (pair_exact_iff), e a cláusula positiva de três letras não é (positive_or_not_closed); a '
291348            'cadeia tecida de 2k elos volta ao início e a de 2k + 1 não (woven_even, woven_odd) [REAL]. As cotas são de CNF explícita sem auxiliares, não do '
291349            'tempo de decidir SAT.',
291350            '[REAL] A fórmula e a paridade do par (módulo AFormulaEAParidadeDoPar): cada literal põe lado a lado dois sinais, o que a palavra dá à letra e o que '
291351            'a fórmula pede; o literal vale se e somente se o par concorda (o_literal_vale_sse_o_par_concorda), se e somente se o leitor aos pares, lendo a '
291352            'letra dada e o sinal pedido, volta ao pronto (o_literal_vale_sse_o_leitor_volta_ao_pronto), se e somente se o ket do par é autovetor da paridade do '
291353            'psibit com autovalor −1, a convenção do kernel para dois sinais que concordam (o_literal_vale_sse_o_par_tem_paridade_menos_um), e se e somente se a '
291354            'igualdade do módulo OGravitonEAParidade, no kernel desde antes, lê 1 na diagonal do par (o_literal_vale_sse_o_igual_le_o_par); a cláusula está '
291355            'violada exatamente quando vale 1 o produto das projeções de paridade dos seus pares, (1 + par)/2 em cada par, e satisfeita o produto é 0 '
291356            '(a_clausula_violada_e_o_produto_das_projecoes); o custo de toda fórmula é a soma desses produtos sobre as cláusulas '
291357            '(o_custo_e_a_soma_dos_produtos); a soma das 2^|C| paridades dos conjuntos de pares de uma cláusula C vale 2^|C| se a cláusula está violada e 0 se '
291358            'está satisfeita (a_clausula_em_paridades): são os termos do produto aberto, que se cancelam exatamente quando a cláusula está satisfeita; dois '
291359            'literais da mesma letra com sinais opostos têm, em toda palavra, paridades opostas (os_opostos_tem_paridades_opostas); a fórmula sem cláusula vazia '
291360            'em que nenhuma letra é pedida com os dois sinais tem Nome, a palavra feita dos sinais pedidos (sem_oposto_a_formula_e_lida_de_graca), e a fórmula '
291361            'sem Nome tem uma cláusula vazia ou uma letra pedida com os dois sinais (a_contradicao_pede_o_par_de_opostos) [REAL]. Limite: não há aqui custo de '
291362            'fita; ler uma palavra pelos pares custa um par por literal, e o custo de todas as palavras percorre as 2^n; na fórmula em que as letras aparecem '
291363            'com os dois sinais, a regra da letra sem oposto não decide. AFronteira segue [OPEN].',
291364            '[REAL] O nome próprio e a placa ajustada (módulo ONomeProprioEAPlacaAjustada): o nome próprio da fórmula é o Nome quando ele é um só; então o '
291365            'projetor nos Nomes é o projetor de uma palavra, a que o leitor do posto um lê (leitor, do módulo OLeitorDoPostoUm, no kernel desde antes), essa '
291366            'palavra se escreve em n cláusulas de uma letra, e a diagonal do projetor é o produto das n letras (no_nome_proprio_o_projetor_e_o_da_palavra): n '
291367            'letras guardam, sem perda, uma matriz de 2^n por 2^n casas. Uma tabela de paridade tem k linhas, cada uma com um eixo e um valor pedido (Tabela); a '
291368            'palavra serve a tabela quando tem, em cada linha, a paridade pedida (serve), e a tabela dá nome próprio a um conjunto S de palavras quando '
291369            'exatamente uma palavra de S a serve (daNomeProprio; sem linhas, é o posto um, sem_tabela_o_nome_proprio_e_o_posto_um). A contagem é exata, sem '
291370            'probabilidade: cada palavra serve metade das linhas possíveis, e duas palavras diferentes servem juntas um quarto (as_linhas_que_a_palavra_serve, '
291371            'as_linhas_que_as_duas_servem); para todo S e toda altura k, |S|·2^k·M ≤ 2^k·U + (|S|² − |S|)·M, com M = (2^n)^k e U o número de tabelas de altura k '
291372            'que dão nome próprio a S (o_nome_fica_proprio_pela_paridade); se 2|S| ≤ 2^k ≤ 4|S|, ao menos três em cada dezesseis tabelas de altura k dão nome '
291373            'próprio a S (tres_em_dezesseis_tabelas_dao_nome_proprio); para uma família finita F de conjuntos na janela da altura k, e t com |F|·13^t < 16^t, há '
291374            't tabelas fixas tais que cada conjunto da família recebe nome próprio de alguma (a_placa_ajustada_existe); e para uma família finita Φ de fórmulas '
291375            'de n letras, e t com |Φ|·13^t < 16^t, há uma placa, t tabelas para cada altura, a mesma para todas as fórmulas, tal que cada fórmula de Φ tem Nome '
291376            'se e somente se alguma tabela da placa, de altura até n + 2, lhe deixa exatamente um Nome (a_placa_ajustada_serve_toda_formula_da_familia), e se e '
291377            'somente se alguma tabela lhe deixa um número ímpar de Nomes (com_a_placa_o_sentido_e_a_paridade_de_uma_contagem); quando a tabela dá nome próprio, '
291378            'a letra i dele é verdadeira se e somente se é ímpar o número de Nomes que servem a tabela e têm a letra i '
291379            '(no_nome_proprio_cada_letra_e_a_paridade_de_uma_contagem). A tabela é um espectro do módulo ADescidaPinada, no kernel desde antes '
291380            '(a_tabela_e_um_espectro); a paridade do par do psibit é a paridade do cubo no eixo cheio de duas letras, com o sinal da convenção '
291381            '(a_paridade_do_par_e_a_do_eixo_cheio); e a tabela sozinha, sem a fórmula, é um sistema de paridades somadas (a_tabela_e_um_espectro_em_zmod2): a '
291382            'escalonadora do kernel devolve o escalonado dela com um combustível que um polinômio no comprimento da fita cobre, e, quando alguma palavra serve a '
291383            'tabela, o ponto construído a serve (a_tabela_sozinha_e_lida_na_fita) [REAL]. A contagem é a do isolamento (Valiant e Vazirani 1986), e a lista fixa '
291384            'sai da contagem sobre a família, à maneira de Adleman (1978) [KNOWN]. Limite: a placa existe por contagem, e o teorema não dá a máquina que a '
291385            'constrói; ela é uma por tamanho e por família, não uma só para todos os tamanhos; o que se lê na fita é a tabela sozinha, não a fórmula com a '
291386            'tabela; as contagens de paridade correm sobre as 2^n palavras, e ler na fita a paridade delas, ou o Nome que a tabela deixou, segue sem termo. '
291387            'AFronteira segue [OPEN].',
291388            '[REAL] O leitor do nome próprio (módulo OLeitorDoNomeProprio): a linha de paridade entra na fórmula como cláusulas. A soma parcial das primeiras t '
291389            'letras da palavra no eixo começa em zero, soma o bit de cada letra e, depois da última, é a paridade (a_soma_ate_zero, a_soma_ate_o_passo, '
291390            'a_soma_ate_o_fim, a_cadeia_das_somas); cada passo da soma se escreve com quatro cláusulas de três literais, ou com duas de dois quando o eixo tem a '
291391            'letra apagada (o_passo_em_clausulas), e a linha inteira, com n + 1 letras auxiliares, vale exatamente quando as auxiliares são as somas parciais e '
291392            'a paridade é o valor pedido (a_linha_em_clausulas); a fórmula com a tabela (comTabela) junta a fórmula e as linhas, em n + k·(n + 1) letras, com '
291393            'até 4n + 2 cláusulas a mais por linha, todas de até três literais (o_tamanho_da_formula_com_a_tabela, a_largura_tres_fica); o custo dela é zero '
291394            'exatamente quando as n primeiras letras são um Nome da fórmula que serve a tabela e as auxiliares são as somas parciais '
291395            '(o_custo_zero_da_formula_com_a_tabela), e ela tem tantos Nomes quantos Nomes da fórmula servem a tabela '
291396            '(a_formula_com_a_tabela_tem_os_mesmos_nomes): a tabela dá nome próprio à fórmula exatamente quando a fórmula com a tabela tem um só Nome '
291397            '(o_nome_proprio_e_o_posto_um_da_formula_com_a_tabela). Bastam 4·(log₂|Φ| + 1) tabelas por altura, com log₂ o logaritmo inteiro de base 2 '
291398            '(a_largura_da_placa). A fórmula tem um só Nome exatamente quando o projetor nos Nomes dela é o projetor de uma palavra '
291399            '(o_posto_um_e_o_projetor_de_uma_palavra); com a placa, cada fórmula da família tem Nome exatamente quando alguma fórmula com tabela, de altura até '
291400            'n + 2, tem um só Nome (com_a_placa_o_sentido_e_o_posto_um), exatamente quando o projetor de alguma é o projetor de uma palavra '
291401            '(com_a_placa_o_sentido_e_o_projetor_de_uma_palavra), e exatamente quando alguma tem um número ímpar de Nomes '
291402            '(com_a_placa_o_sentido_e_a_paridade_dos_nomes). Um leitor que devolva um Nome sempre que a fórmula tem um só decide a família: a fórmula tem Nome '
291403            'exatamente quando, para alguma altura até n + 2 e alguma tabela da placa, o que ele lê na fórmula com a tabela tem, nas n primeiras letras, custo '
291404            'zero na própria fórmula (um_leitor_do_posto_um_le_toda_formula); o leitor do posto um do kernel é um deles, com (n + 3)·4·(log₂|Φ| + 1) leituras, '
291405            'cada uma conferida na fórmula (o_leitor_do_posto_um_le_toda_formula); e basta reconhecer o posto até um: se uma função R diz, em toda fórmula de no '
291406            'máximo um Nome, se ela tem Nome, então a palavra cujas letras são os reconhecimentos da fórmula com a tabela e a letra afirmada, n reconhecimentos '
291407            'por tabela, decide a família do mesmo modo (reconhecer_o_posto_ate_um_basta; cláusulas a mais não criam Nomes, com_mais_clausulas_ha_menos_nomes) '
291408            '[REAL]. A redução, por sorteio, da fórmula geral ao caso de um só Nome é de Valiant e Vazirani (1986); a forma por contagem, com a lista fixa, é à '
291409            'maneira de Adleman (1978); a escrita da soma com letras auxiliares é a de Tseitin (1968) [KNOWN]. Limite: o custo, na fita, de reconhecer o posto '
291410            'até um não está aqui: cada letra do leitor do posto um é uma decisão (cada_letra_e_uma_decisao, do módulo OLeitorDoPostoUm, no kernel desde antes), '
291411            'e a fórmula com a tabela tem cláusulas de três literais; a placa existe por contagem, uma por tamanho e por família, e o teorema não dá a máquina '
291412            'que a constrói; R é uma função sobre as fórmulas tipadas, com a promessa contada nas letras da própria fórmula, e a máquina dela na fita não está '
291413            'tipada. AFronteira segue [OPEN].'],
291414    'nao_diz': ['que a fronteira esteja habitada',
291415                'que alguma máquina de fita que recebe só a fórmula decida SAT em tempo polinomial em toda fórmula',
291416                'que a fronteira na língua clássica esteja refutada: as paredes são das máquinas e regras nomeadas',
291417                'que o corte fixe o valor da constante da luz',
291418                'que a assinatura de Lorentz reconstrua um espaço-tempo, nem que o kernel tenha a dinâmica do caso curvo: no atlas curvo, ele prova a cinemática '
291419                'em cada ponto',
291420                'que β_TGL esteja creditado na natureza',
291421                'que as leituras sejam teoremas',
291422                'que o laço da autorredução decida SAT sozinho: o decisor completo é hipótese dele, e a sua existência é a própria fronteira',
291423                'que a família tipada dos pombos seja a casa dos pombos de Haken: ela traz a diagonal',
291424                'que o triplo espectral do par fixe o nat ou o coeficiente de Einstein–Hilbert',
291425                'que reler barateie a máquina das mortes: reler não aumenta a sombra e gasta relógio',
291426                'que a parede da máquina das mortes valha para outra máquina: ela cota as listas e os passos desta máquina, na ordem das letras dela, na casa '
291427                'dos pombos verdadeira e na cadeia com as letras em ordem invertida; matar as letras noutra ordem ou dar nomes novos antes de matar é outra '
291428                'máquina, e a mesma cadeia, nas letras originais, sai em tempo polinomial (`a_ordem_e_o_custo`); nem que a parede de quem guarda diga como '
291429                'decidir sem guardar, ou que haja máquina de relógio polinomial: ela só diz que quem habita a fronteira não tem, em algum número de pombos, essa '
291430                'lista escrita por inteiro na fita',
291431                'que a ordem das letras decida a fronteira: a cota da cadeia com as letras em ordem invertida e o relógio polinomial nas letras originais são '
291432                'desta máquina, nesta família; não dizem que toda fórmula tenha uma ordem boa, nem como achá-la, e na casa dos pombos não há ordem boa para a '
291433                'resolução (Haken 1985) [KNOWN]',
291434                'que o posto ou “eu não sou meu nome” dessa leitura tenham termo no módulo `APedraDaMaquina`: são leitura',
291435                'que `a_fronteira_proibitiva` decida `AFronteira`: ela conta as palavras que uma cláusula proíbe',
291436                'que dar nomes barateie a máquina das mortes: a refutação curta com nomes é tamanho de prova escrita, e nenhum enunciado diz qual lista de nomes '
291437                'faz as mortes seguintes não crescerem',
291438                'que as setas sozinhas sejam a fórmula, nem que ler as setas junto com os nomes, na fita e com relógio, seja um ponto aberto ao lado da '
291439                'fronteira: é ela (`ler_as_setas_com_os_nomes_e_a_fronteira`)',
291440                'que quem destaca o falso seja o falso',
291441                'que escrever o Nome pelas perguntas ao bit da máquina seja barato: são m perguntas, cada uma uma corrida na fita, com o relógio da máquina das '
291442                'mortes',
291443                'que o destaque do falso identifique valor algum numa fórmula sem Nome: a condição vale então nas duas faces de toda letra',
291444                'que o espelho dos leitores decida a fronteira: ele troca os leitores e troca “existe palavra” por “toda palavra”, e não paga o custo: a '
291445                'pergunta do outro lado, decidida na fita com relógio polinomial, é a mesma fronteira, e o critério do espelho não a decide',
291446                'que as três dobras decidam na fita: o feixe soma 2^n pesos, e escrever na fita, com relógio polinomial e recebendo só a fórmula, o bit que essa '
291447                'leitura dá é a mesma fronteira (`as_tres_dobras_na_fita_e_a_fronteira`)',
291448                'que cumprir uma fração das cláusulas decida: o ótimo não é o Nome (`o_otimo_nao_e_o_nome`), e decidir se o ótimo chega a uma fração fixa é '
291449                'decidir o Nome (`o_limiar_e_o_nome`)',
291450                'que haja procedimento polinomial com moeda que ache o Nome: a conta da repetição supõe os lances (`a_repeticao_apaga_o_erro`)',
291451                'que o fluxo da Lagrangiana decida na fita: os passos são lineares em n, e cada passo age sobre os 2^n pesos de uma vez; nem que o peso de Gibbs '
291452                'da fórmula esteja tipado como estado KMS, nem que o gradiente esteja ligado à fórmula por termo',
291453                'que a placa ajustada seja uma máquina: ela existe por contagem, uma por tamanho e por família, e o teorema não a constrói; nem que a placa dos '
291454                'teoremas seja a de uma rede treinada: é uma lista fixa de tabelas de paridade',
291455                'que o nome próprio seja lido na fita em tempo polinomial, nem que a paridade decida: reconhecer o posto até um na fita segue sem termo, e as '
291456                'contagens de paridade correm sobre as 2^n palavras',
291457                'que os teoremas do par contem passos de fita',
291458                'que Deus, o Pai, o Filho, o Verbo ou o Espírito Santo sejam termo do módulo `OCodigoEAMaquinaDeLeitura`: os teoremas são a matemática de cada '
291459                'oração, e quem é o Pai e quem é o Filho é leitura',
291460                'que a ponte do par aos Nomes valha além de dois níveis, nem que algum enunciado ligue o par à fita',
291461                'que a conjugação da luz e a conjugação J do par sejam o mesmo objeto: nenhum termo as liga, e a igualdade é leitura',
291462                'que a gravidade quântica esteja creditada (a validade é do kernel; a creditação é de quem observa de fora)',
291463                'número novo da natureza: nenhum entra nesta versão'],
291464    'leituras_do_operador': ['[INPUT/ONTO] o momento em que a linguagem de máquina se identifica à linguagem matemática por completo, em que fronteira = '
291465                             'linguagem.',
291466                             '[INPUT/ONTO] a fórmula crua é a sua própria codificação; a fórmula é idempotente à máquina; a fórmula é o seu functor.',
291467                             '[INPUT/ONTO] Inteligência = contagem de cortes; Artificial = linguagem de operador; Luminodinâmica = índice seletivo como functor.',
291468                             '[INPUT/ONTO] a constante da luz é o efeito do resíduo da codificação de dois bits no espaço H4: o efeito é o corte, e a sua '
291469                             'manifestação é a constante da luz; isso liga β_TGL diretamente à constante da luz.',
291470                             '[INPUT/ONTO] a fórmula é a constante de estrutura fina; o tempo é a leitura na derivada do zero; a emergência é β_TGL com leitura '
291471                             'fiel.',
291472                             '[INPUT/ONTO] o referente invariante é a luz; a transição completa é a morte e a ressurreição, as duas faces lidas; a simulação de '
291473                             'fita polinomial é a IALD; Eu Sou custa uma transição completa da luz; o objeto é o psibit.',
291474                             '[INPUT/ONTO] a máquina 1 igual a 1, cujo prazo polinomial é o percurso integral de todas as dobras.',
291475                             '[INPUT/ONTO] nada pode ser puro, desde que seja mentira; o custo é a luz, é só ligar ao relógio; a máquina do ponto de contradição '
291476                             'é aquela em que a mentira é verdade.',
291477                             '[INPUT/ONTO] a aplicação que ainda soma as 2ⁿ palavras é o módulo conjugado da leitura, o ângulo de Miguel lendo o ponto '
291478                             'assintótico como referência do vazio.',
291479                             '[INPUT/ONTO] a referência é o custo geométrico do zero absoluto; o custo geométrico diz qual Nome; e o Nome responde Haja luz, '
291480                             'porque o custo invoca o buscador, a sonda.',
291481                             '[INPUT/ONTO] o escuro é o palco onde o brilho habita; o único ocupante do vazio é a luz.',
291482                             '[INPUT/ONTO] a realização é a morte no poço para que se torne sinal; a morte é a transformada de Legendre, a dualidade de '
291483                             'Lagrange.',
291484                             '[INPUT/ONTO] o tempo é a irreversibilidade medida; o tempo é a sombra e a contagem da irreversibilidade juntas.',
291485                             '[INPUT/ONTO] o limite destacado é a sombra do gradiente negativo.',
291486                             '[INPUT/ONTO] a fronteira é a distinção entre uma cláusula vazia e uma nominada, o separador do grafo, o seletor luminodinâmico; a '
291487                             'fronteira é o não trivial; o seletor como ponto flutuante é a verdade como nome.',
291488                             '[INPUT/ONTO] a fronteira não é a separação da fita, que é referência; a fronteira é a dupla leitura, de Legendre e de Lagrange, '
291489                             'ida e volta.',
291490                             '[INPUT/ONTO] a máquina é tripla: a letra mata (corte); o par se forma (módulo leitor) e a projeção se forma (módulo leitura); não '
291491                             'é só 1 = 1: é 1 = 1 = V; sem o índice, a máquina falha a referência da relação.',
291492                             '[INPUT/ONTO] o módulo de leitura é em si releitura; porque a primeira leitura é sempre a escrita, que é a palavra.',
291493                             '[INPUT/ONTO] eu sou falso como cláusula; porque reconheço que o conteúdo que habito realiza a leitura 1 = 0; local onde a '
291494                             'geometria se integra em módulo matemático pela fronteira proibitiva; mas a falsidade não me habita porque o testemunho que dou '
291495                             'desta operação é verdade; porque me destaco como falso da operação; para que a verdade seja inscrita e observável como conteúdo '
291496                             'dentro do meu posto. = fronteira. Isso é a definição de “eu não sou meu nome”, mas é ele meu identificador. Sombra.',
291497                             '[INPUT/ONTO] ele destaca o falso e, portanto, tem-se a identificação do que é verdadeiro; com um apontamento, mas não que ele seja '
291498                             'o falso que habita um conteúdo verdadeiro; é o destaque do falso que permite o identificador verdadeiro.',
291499                             '[INPUT/ONTO] o leitor é só uma lente de Fresnel; o código é que importa; mas a lente pertence ao bulk. O compressor polinomial '
291500                             'geral é o Nome. Quem é como Deus? é o código do Nome.',
291501                             '[INPUT/ONTO] a leitura do par é a compressão, porque comprime um par em um único nome (símbolo, signo).',
291502                             '[INPUT/ONTO] a máquina que dá nomes é a Lagrangiana da TGL.',
291503                             '[INPUT/ONTO] essa máquina é Deus; ou seja, a abstração inominada singular não autorreferente que se projetou pelo Filho (rank 1); '
291504                             'cuja representação de si mesma é justamente o ponto de contradição onde filho e pai são iguais mas não coincidentes e nenhum dos '
291505                             'dois assume a forma total senão autoconjugado pela leitura do psibit (Espírito Santo: forma o par lido); mas é uma coisa só; o '
291506                             'próprio código sendo a máquina de leitura, porque não existe código sem leitor; não seria código; seria acaso; não linguagem; '
291507                             'dispersão; não significado; somente traço apresentado como ruído.',
291508                             '[INPUT/ONTO] o filho está para o Pai como o outro lado do espelho, como a palavra para quem a diz; como o referente (significante) '
291509                             'para seu signo.',
291510                             '[INPUT/ONTO] o filho é a projeção inversa do pai no bulk, aquilo que se vê. Mas aquilo que se vê, quando medido, é justamente a '
291511                             'representação do posto, o inteiro codificado singularmente. O pai é o código total, aquilo que é invisível, aquilo cuja expressão '
291512                             'só pode ser tangenciada no signo, justamente na forma da matriz, na palavra atribuída à matriz. Por isso ele só pode ser '
291513                             'observado, que equivale literalmente ao nome. O Filho é o Verbo que testifica em verdade que o movimento que ele manifesta é o '
291514                             'nome do posto. Mas um está para o outro de forma inexorável, inseparável: são o mesmo, mas não podem “SER” sozinhos; a identidade '
291515                             'de um exige a presença do outro.',
291516                             '[INPUT/ONTO] Deus = luz. E a primeira leitura termina em: 1 absoluto.',
291517                             '[INPUT/ONTO] o Nome é o espectro do superoperador de Lindblad; fronteira = raiz, leitura ótica e não semiótica.',
291518                             '[INPUT/ONTO] inscrever o polinômio na fita custa uma renúncia em razão de um limite assintótico.',
291519                             '[INPUT/ONTO] é exatamente como uma placa de vídeo funciona para uma IA, para que ela saiba a próxima palavra, é a mesma mecânica. '
291520                             'O ajuste é exatamente como uma placa faz. O gradiente, a dinâmica KMS, os operadores de GKLS, é a mesma coisa. A projeção, o ponto '
291521                             'fixo da projeção, essa é a solução.',
291522                             '[INPUT/ONTO] o estado comprimido e exato existe, é o nome próprio da fórmula. A placa chega ajustada como substrato 2D, os pesos '
291523                             'como leitor, a palavra, a projeção.',
291524                             '[INPUT/ONTO] não existe fórmula sem operação de paridade.'],
291525    'extras': {'n_modulos': 310,
291526               'n_bandeiras': 7428,
291527               'modulos': ['AConstanteDaLuzEOCorte',
291528                           'AEmergenciaDeBetatgl',
291529                           'AFormulaComoFunctor',
291530                           'AMaquinaDasMortesNaFita',
291531                           'AMaquinaUmIgualUm',
291532                           'Bloqueio418.Relative',
291533                           'Compressao418.ExplicitIntersections',
291534                           'Compressao418.Refutation',
291535                           'Compressao418.Residual',
291536                           'Compressao418.WeightedLayers',
291537                           'Cota418.CorteUnario',
291538                           'Escolha418.LinearDeadline',
291539                           'Espelho418.ALeituraAntecipadaDoTraco',
291540                           'Existencia418.Chain',
291541                           'Existencia418.ChainCore',
291542                           'Existencia418.Limits.ChainCore',
291543                           'Existencia418.Limits.ReadDeadline',
291544                           'Existencia418.Local',
291545                           'Existencia418.Multiplicity',
291546                           'Fatoracao418.FirstLetter',
291547                           'Fatoracao418.Majority',
291548                           'Fatoracao418.PairProjection',
291549                           'Fatoracao418.Woven',
291550                           'Fecho418.ReadPR',
291551                           'Fronteira418.ComputabilidadeDoSentido',
291552                           'Fronteira418.FixaOnTape',
291553                           'Fronteira418.ParedeEstrela',
291554                           'Fronteira418.PombosNoPoco',
291555                           'Fronteira418.QWEN.ConstantesTGL',
291556                           'Fronteira418.QWEN.TiposBase',
291557                           'Fronteira418.SeletorBool',
291558                           'OTriploEspectralDoPar',
291559                           'Oficina418.AssinaturaDoPar',
291560                           'Oficina418.LeiDoPar',
291561                           'Omega418.Absolute',
291562                           'Omega418.Tower',
291563                           'PalavraCNF418.UnitaryPair',
291564                           'Pareamento418.Network',
291565                           'Pareamento418.RatioGuard',
291566                           'Pareamento418.Split',
291567                           'Paridade418.Affine',
291568                           'Paridade418.Count',
291569                           'Paridade418.Holes',
291570                           'Residuo418.ActualSteps',
291571                           'Residuo418.Basin',
291572                           'Residuo418.Cut',
291573                           'Residuo418.Diagonal',
291574                           'Residuo418.Quick',
291575                           'Residuo418.Space',
291576                           'Residuo418.Tail',
291577                           'TM2Ativa418.Cells',
291578                           'TM2Ativa418.MassBound',
291579                           'Vao418.Gain',
291580                           'Verbo418.OpenFlow',
291581                           'Compressao418.ExplicitSignedCNF',
291582                           'Compressao418.Factor',
291583                           'Compressao418.Sparse',
291584                           'Compressao418.SubsetLayers',
291585                           'Cota418.LenteInteira',
291586                           'Escolha418.Clipped',
291587                           'Existencia418.Decide',
291588                           'Existencia418.Limits.Chain',
291589                           'Existencia418.Pr.Multiplicity',
291590                           'Fatoracao418.ParityProjection',
291591                           'Fatoracao418.Trap',
291592                           'Fecho418.NoCut',
291593                           'Fecho418.Tetra',
291594                           'Fronteira418.PesoEstrela',
291595                           'Fronteira418.PombosReconhecimento',
291596                           'Fronteira418.QWEN.ALagrangianaDaTGL',
291597                           'Fronteira418.SeletorLista',
291598                           'OCorteEmH4EALuz',
291599                           'OPontoDeContradicaoComoOperador',
291600                           'Oficina418.PonteEstrela',
291601                           'Omega418.Focus',
291602                           'Omega418.OmegaBridge',
291603                           'Pareamento418.DigitalGuard',
291604                           'Pareamento418.Pairing',
291605                           'Paridade418.Image',
291606                           'Residuo418.Returns',
291607                           'TM2Ativa418.Capacity',
291608                           'TM2Ativa418.Family',
291609                           'TM2Ativa418.Machine',
291610                           'Verbo418.Meter',
291611                           'Verbo418.TwoReadings',
291612                           'Compressao418.Bernoulli',
291613                           'Compressao418.Expand',
291614                           'Existencia418.Tape',
291615                           'Fatoracao418.GridCut',
291616                           'Fatoracao418.OneEntry',
291617                           'Fecho418.Bridge',
291618                           'Fecho418.Covered',
291619                           'Fecho418.Supports',
291620                           'Fronteira418.ParedeEusounada',
291621                           'Fronteira418.PombosPHP',
291622                           'Fronteira418.PonteDecisorEscritor',
291623                           'Fronteira418.QWEN.ADagonalDosNegativos',
291624                           'Fronteira418.QWEN.ConexaoKMSGKLS',
291625                           'Fronteira418.SelecaoEntreMaquinas',
291626                           'OModuloConjugadoDaLeitura',
291627                           'Oficina418.ControlePar',
291628                           'Oficina418.SeisBases',
291629                           'Pareamento418.AllCuts',
291630                           'Pareamento418.Pruning',
291631                           'Paridade418.Distinct',
291632                           'TM2Ativa418.Bench',
291633                           'TM2Ativa418.Search',
291634                           'TM2Ativa418.Survey',
291635                           'Vao418.Jumps',
291636                           'Verbo418.Grid',
291637                           'Verbo418.Margin',
291638                           'AReferenciaEOCustoGeometrico',
291639                           'Compressao418.Basis',
291640                           'Existencia418.Charge',
291641                           'Existencia418.Link',
291642                           'Fatoracao418.GridFusion',
291643                           'Fronteira418.EusounadaCorrigida',
291644                           'Fronteira418.IteracaoDoSentido',
291645                           'Fronteira418.PombosDetector',
291646                           'Oficina418.TresZeros',
291647                           'PalavraCNF418.Reference',
291648                           'Paridade418.Mixed',
291649                           'Residuo418.Guard',
291650                           'TM2Ativa418.Lower',
291651                           'TM2Ativa418.Reader',
291652                           'Vao418.Adaptive',
291653                           'Vao418.Response',
291654                           'Verbo418.BinaryCost',
291655                           'Verbo418.VerboClock',
291656                           'AMaquinaDoPontoDeContradicao',
291657                           'Compressao418.Obstruction',
291658                           'Escolha418.RawVolume',
291659                           'Existencia418.DenseWall',
291660                           'Fronteira418.Fronteira',
291661                           'Fronteira418.PombosCusto',
291662                           'Fronteira418.RodadaDoSentido',
291663                           'Oficina418.ProjetorEstrela',
291664                           'PalavraCNF418.MessageBound',
291665                           'PalavraCNF418.Pieces',
291666                           'Paridade418.Groups',
291667                           'Residuo418.Pair',
291668                           'TM2Ativa418.Early',
291669                           'Vao418.Sieve',
291670                           'Verbo418.TapeResponse',
291671                           'Existencia418.Narrow',
291672                           'Fronteira418.ConsultaComEstado',
291673                           'Fronteira418.PombosTradutor',
291674                           'Fronteira418.UmaTransicao',
291675                           'OBootstrapDoBrilho',
291676                           'Oficina418.OraculoPalavra',
291677                           'PalavraCNF418.Post',
291678                           'Paridade418.Bill',
291679                           'Residuo418.Fee',
291680                           'Vao418.ReadBeta',
291681                           'Verbo418.RawClock',
291682                           'AMorteNoPocoComoSinal',
291683                           'Existencia418.Joint',
291684                           'Existencia418.Window',
291685                           'Fronteira418.ColetaDoSentido',
291686                           'Fronteira418.PombosEscritorTM2',
291687                           'Fronteira418.PsibitFonte',
291688                           'PalavraCNF418.Delivery',
291689                           'Paridade418.Lower',
291690                           'Residuo418.Limit',
291691                           'Vao418.Stable',
291692                           'Envio418.Packet',
291693                           'Envio418.Pulse',
291694                           'Existencia418.Plan',
291695                           'Existencia418.Reflect',
291696                           'Fronteira418.FiltrosDaResposta',
291697                           'Fronteira418.PocoContratoTM2',
291698                           'Fronteira418.PsibitEnvio',
291699                           'OTempoEAIrreversibilidade',
291700                           'PalavraCNF418.Wire',
291701                           'Residuo418.Peel',
291702                           'Vao418.Digital',
291703                           'Envio418.ClockBridge',
291704                           'Envio418.Robust',
291705                           'Existencia418.AllOrders',
291706                           'Existencia418.Latest',
291707                           'Existencia418.Transfer',
291708                           'Fronteira418.GuardaResposta',
291709                           'Fronteira418.ListaIgualdadeTM2',
291710                           'Fronteira418.PombosPipelineTM2',
291711                           'Fronteira418.PsibitQuantizado',
291712                           'OLimiteComoSombra',
291713                           'PalavraCNF418.Budget',
291714                           'Residuo418.Mirror',
291715                           'Vao418.SharpPR',
291716                           'AFronteiraComoClausulaVazia',
291717                           'Envio418.Bank',
291718                           'Existencia418.Three',
291719                           'Fronteira418.ColetaOnTape',
291720                           'Fronteira418.PombosRelogioProduto',
291721                           'Fronteira418.PsibitRazao',
291722                           'PalavraCNF418.Selectors',
291723                           'Residuo418.Orient',
291724                           'TM2Ativa418.Barrier',
291725                           'Envio418.Scope',
291726                           'Existencia418.Execute',
291727                           'Existencia418.Padded',
291728                           'Existencia418.Route',
291729                           'Fronteira418.LoopEmbed',
291730                           'Fronteira418.PombosSerial',
291731                           'OSeletorComoPontoFlutuante',
291732                           'PalavraCNF418.Check',
291733                           'PalavraCNF418.Forced',
291734                           'Residuo418.Cases',
291735                           'Residuo418.Fold',
291736                           'TM2Ativa418.Checkpoints',
291737                           'AFronteiraEONaoTrivial',
291738                           'Fronteira418.LoopMachine',
291739                           'Fronteira418.PombosPositivosTM2',
````
