<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 428 de 484 · reading edition, part 428 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 391.163 a 391.946 do um.py; bytes [70230072, 70304427) da fonte (o original exato desta faixa: `curl -L -r 70230072-70304426 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_V405_NOMES_REGISTROS` (l. 391.748), `_V405_REGISTROS_FUNCAO` (l. 391.749), `_v405_rodar_specs` (l. 391.754), `_v404_close` (l. 391.777), `v404_parse_deformacao` (l. 391.781), `v404_projecao_mechanics` (l. 391.790), `v404_jo8_mechanics` (l. 391.850), `_v404_formal` (l. 391.883), `_V404_RECUSA` (l. 391.917), `_v404_registro` (l. 391.920), `projecao_transversal_v404` (l. 391.945)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0427.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0429.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0428.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
391163                                                                'leitura': "a tonica (beta/alfa).u: beta/alfa = sqrt e e' a definicao de TGLCoupling.alpha, e E0 "
391164                                                                           "= u e' identidade algebrica, que nao fixa u: o no-go NAO cai, ele se localiza no Um "
391165                                                                           'posto',
391166                                                                'definicao_lean': 'TGLExt.LeiDoDiminuto.tonica',
391167                                                                'modulo': 'TGLExt/LeiDoDiminuto.lean',
391168                                                                'entra_como': 'DEFINICAO, nao teorema'},
391169                                                               {'n': 4,
391170                                                                'estatuto': 'INPUT/ONTO',
391171                                                                'leitura': 'R = beta.u^2: o pagamento lido como curvatura, a escolha dimensional de uma unidade '
391172                                                                           "so'",
391173                                                                'definicao_lean': 'TGLExt.PontoZeroDoPsion.pagamentoComoCurvatura',
391174                                                                'modulo': 'TGLExt/PontoZeroDoPsion.lean',
391175                                                                'entra_como': 'DEFINICAO, nao teorema'},
391176                                                               {'n': 5,
391177                                                                'estatuto': 'INPUT/ONTO',
391178                                                                'leitura': "o meio-tom e^(-1/2): o tom e' a nat, fala do operador; definicao da mesma natureza "
391179                                                                           'da tonica, necessaria a E0 = u; meioTom_e_o_pedagio_local e meioTom_e_a_face sao '
391180                                                                           'igualdades de VALOR',
391181                                                                'definicao_lean': 'TGLExt.LeiDoDiminuto.meioTom',
391182                                                                'modulo': 'TGLExt/LeiDoDiminuto.lean',
391183                                                                'entra_como': 'DEFINICAO, nao teorema'},
391184                                                               {'n': 6,
391185                                                                'estatuto': 'INPUT',
391186                                                                'leitura': 'a dispersao omega^2 = 2.beta.R: Tratado, secao 3, teoria propria, nao literatura',
391187                                                                'definicao_lean': 'TGLExt.PontoZeroDoPsion.omegaSq',
391188                                                                'modulo': 'TGLExt/PontoZeroDoPsion.lean',
391189                                                                'entra_como': 'DEFINICAO, nao teorema'},
391190                                                               {'n': 7,
391191                                                                'estatuto': 'INPUT/ONTO',
391192                                                                'leitura': 'a identificacao (1/2).omega = massa: o enunciado de the_mass_is_the_zero_point '
391193                                                                           "iguala numeros; o nome e' leitura",
391194                                                                'definicao_lean': 'TGLExt.PontoZeroDoPsion.the_mass_is_the_zero_point',
391195                                                                'modulo': 'TGLExt/PontoZeroDoPsion.lean',
391196                                                                'entra_como': 'LEITURA, nao teorema'},
391197                                                               {'n': 8,
391198                                                                'estatuto': 'INPUT/ONTO',
391199                                                                'leitura': 'o acoplamento da onda de materia = a massa inscrita: a hipotese de '
391200                                                                           'area_por_volta_da_massa_inscrita',
391201                                                                'definicao_lean': 'TGLExt.MassaTensaoPura.area_por_volta_da_massa_inscrita',
391202                                                                'modulo': 'TGLExt/MassaTensaoPura.lean',
391203                                                                'entra_como': 'HIPOTESE do enunciado, nao teorema'},
391204                                                               {'n': 9,
391205                                                                'estatuto': 'ONTO',
391206                                                                'leitura': "b = 0 lido como o foton: foton_sem_massa e' algebra de uma forma generica; "
391207                                                                           'TGLCoupling exclui b = 0 e nenhum termo do kernel tem foton',
391208                                                                'definicao_lean': 'TGLExt.MassaTensaoPura.foton_sem_massa',
391209                                                                'modulo': 'TGLExt/MassaTensaoPura.lean',
391210                                                                'entra_como': 'LEITURA, nao teorema'},
391211                                                               {'n': 10,
391212                                                                'estatuto': 'INPUT/ONTO',
391213                                                                'leitura': 'no disco, a taxa de dephasing lida como taxa de perda de energia: '
391214                                                                           "the_flow_is_the_canonical_law e' sobre a energia definida",
391215                                                                'definicao_lean': 'TGLExt.DiscoDeEuler.Disco.the_flow_is_the_canonical_law',
391216                                                                'modulo': 'TGLExt/DiscoDeEuler.lean',
391217                                                                'entra_como': 'LEITURA, nao teorema'},
391218                                                               {'n': 11,
391219                                                                'estatuto': 'INPUT/ONTO',
391220                                                                'leitura': "E0 como o valor da tonica modulada: modular so' desce a nota principal e sustenta as "
391221                                                                           "demais; lerE0 e' esse valor, e E0_relativo_pinado e' essa definicao dita como razao",
391222                                                                'definicao_lean': 'TGLExt.LeiDoDiminuto.modular',
391223                                                                'modulo': 'TGLExt/LeiDoDiminuto.lean',
391224                                                                'entra_como': 'DEFINICAO, nao teorema'},
391225                                                               {'n': 12,
391226                                                                'estatuto': 'INPUT',
391227                                                                'leitura': 'm1 = 0: entrada da identificacao de m2 com o Delta m^2_21 medido (apontada pelo '
391228                                                                           'Kimi); nao tem termo no kernel',
391229                                                                'definicao_lean': None,
391230                                                                'modulo': None,
391231                                                                'entra_como': 'ENTRADA da identificacao, nao teorema'},
391232                                                               {'n': 13,
391233                                                                'estatuto': 'ONTO, a ratificar pelo operador',
391234                                                                'leitura': "tempoDoRetido lido como o tau* do sistema: e' tempo proprio, nao t_P, e nao mexe no "
391235                                                                           'ramo canonico',
391236                                                                'definicao_lean': 'TGLExt.PontoZeroDoPsion.tempoDoRetido',
391237                                                                'modulo': 'TGLExt/PontoZeroDoPsion.lean',
391238                                                                'entra_como': 'LEITURA, nao teorema'},
391239                                                               {'n': 14,
391240                                                                'estatuto': 'ONTO',
391241                                                                'leitura': 'alfa lida como a inscricao eletrica que leva o retido a tonica: o enunciado de '
391242                                                                           "a_tonica_e_o_retido_sobre_alpha e' algebra; a leitura e' do operador",
391243                                                                'definicao_lean': 'TGLExt.PontoZeroDoPsion.a_tonica_e_o_retido_sobre_alpha',
391244                                                                'modulo': 'TGLExt/PontoZeroDoPsion.lean',
391245                                                                'entra_como': 'LEITURA, nao teorema'},
391246                                                               {'n': 15,
391247                                                                'estatuto': 'ONTO',
391248                                                                'leitura': "o angulo de Miguel lido como o sistema que da' a medida da tonica por um gap com "
391249                                                                           "unidade: a fala e' do operador; o kernel prova o gap espectral do lock e o valor "
391250                                                                           'esperado no angulo de Miguel, nao que esse angulo seja esse sistema',
391251                                                                'definicao_lean': None,
391252                                                                'modulo': None,
391253                                                                'entra_como': 'LEITURA, nao teorema'}],
391254                               'lista_de_leituras_fechada': False,
391255                               'dados_do_sistema_que_le': ['os dados do sistema que le: o contraste g e o relogio kappa (emprestimo); no disco, K, tau e E0 (a '
391256                                                           'identidade do disco) [INPUT]',
391257                                                           "o ponto zero (1/2).hbar.omega [KNOWN]; a dispersao do psion nao e' [KNOWN]: e' [INPUT, Tratado §3] e "
391258                                                           'entra como definicao (omegaSq, leitura 6)']},
391259               'a_forma_real': [{'o_que': 'dadas as leituras, m2 = beta.sen45.u',
391260                                 'termo': 'TGLExt.PonteDaMassa.TransicaoParaAMassa.massa_derivada_eq_form',
391261                                 'estatuto': 'REAL (teorema do kernel, condicional as leituras)'},
391262                                {'o_que': 'o 1/2 da face absoluta', 'termo': 'TGLExt.absolute_faces_half', 'estatuto': 'REAL (teorema do kernel)'},
391263                                {'o_que': 'a unicidade de pi/4 em [0, pi/2]',
391264                                 'termo': 'TGLExt.ProjecaoTransversalDaMeiaNat.forty_five_unique',
391265                                 'estatuto': 'REAL (teorema do kernel)'},
391266                                {'o_que': '(1/2).sqrt2 = sen45', 'termo': None, 'estatuto': 'REAL (aritmetica)'}],
391267               'a_frase_da_moldura': 'um Um posto, uma α medida e as leituras do operador; dadas essas entradas, a FORMA é teorema',
391268               'teoremas_rebatizados_antes_do_selo': {'PonteDaMassa.nenhuma_hipotese_resta': 'PonteDaMassa.a_transicao_existe_para_todo_acoplamento',
391269                                                      'TonicaDoHamiltoniano.the_tonic_fixes_what_the_form_leaves_free': 'TonicaDoHamiltoniano.the_tonic_lands_on_the_posted_unit',
391270                                                      'TonicaDoHamiltoniano.the_tonic_fixes_the_posted_one': 'TonicaDoHamiltoniano.the_tonic_at_the_posted_one',
391271                                                      'ObservadorTerminal.the_terminal_reads_one': 'ObservadorTerminal.the_omega_pole_reads_one'},
391272               'nomes': {'ponte': {'modulo': 'TGLExt.PonteDaMassa', 'nome_do_operador': 'Ponte da Massa'},
391273                         'tensao': {'modulo': 'TGLExt.MassaTensaoPura', 'nome_do_operador': 'Massa=tensão pura'},
391274                         'identidade': {'modulo': 'TGLExt.Identidade', 'nome_do_operador': 'Identidade'},
391275                         'observador': {'modulo': 'TGLExt.ObservadorTerminal', 'nome_do_operador': 'observador=terminal'},
391276                         'diminuto': {'modulo': 'TGLExt.LeiDoDiminuto', 'nome_do_operador': 'Lei do diminuto'},
391277                         'tonica': {'modulo': 'TGLExt.TonicaDoHamiltoniano', 'nome_do_operador': 'Tônica do Hamiltoniano'},
391278                         'disco': {'modulo': 'TGLExt.DiscoDeEuler', 'nome_do_operador': 'Disco de Euler'},
391279                         'psion': {'modulo': 'TGLExt.PontoZeroDoPsion', 'nome_do_operador': 'Ponto Zero do Psion'}},
391280               'renomeados_no_recibo': {'PonteDaMassaTransversal': 'PonteDaMassa',
391281                                        'EmprestimoDaMassa': 'MassaTensaoPura',
391282                                        'E0LiberdadeDeEscala': 'TonicaDoHamiltoniano',
391283                                        'LeiDoMeioTom': 'LeiDoDiminuto'},
391284               'mantidos_no_recibo': ['ObservadorTerminal', 'DiscoDeEuler', 'PontoZeroDoPsion'],
391285               'decisoes': {'D27': 'os NOMES das sete pedras sao do operador (01/11/2026, verbatim sha16 1f16a74c05d9d4cb: Ponte da Massa; Massa=tensao pura; '
391286                                   "Observador=terminal; Tonica do Hamiltoniano; Lei do diminuto; Disco de Euler; Ponto Zero do Psion) e o nome Identidade e' "
391287                                   'dele de 30/10/2026 (sha16 f1f8b4011ce96be5); os nomes provisorios (PonteDaMassaTransversal, EmprestimoDaMassa, '
391288                                   'E0LiberdadeDeEscala, LeiDoMeioTom) ficam como registro nos adendos [INPUT]',
391289                            'D28': "a ORDEM do operador de 01/11/2026 (sha16 1f16a74c05d9d4cb) foi atendida ate' onde a matematica alcanca: os CAMPOS das "
391290                                   'estruturas fecharam (autoconjugado, fiel, E_pent, beta do disco, as positividades: as estruturas sao habitadas por '
391291                                   'construcao), mas as LEITURAS do operador passaram do campo para a DEFINICAO e NAO viraram teorema; entram um Um posto, uma '
391292                                   'alfa medida e as leituras da cadeia da massa (massaDerivada; theta = pi/4 escrito em transicaoDerivada; a tonica '
391293                                   "(beta/alfa).u; R = beta.u^2; e as demais da lista, que nao e' fechada); dadas essas entradas, a FORMA e' teorema [decisao da "
391294                                   'gerencia c1, em nome proprio, corrigindo a leitura que ela mesma escreveu nos recibos e adendos de 01/11/2026]',
391295                            'D29': "a unidade u = 1 eV e' o Um POSTO ([POSTO]; decisao do operador de 31/10/2026: «o meu um absoluto é o um de 1 eV e a "
391296                                   "constante da esytrutura fina é a magnitude (cauda) dessA INSCRIÇÃO no bulk», sha16 9445171a763afcfc); nao e' derivada nem "
391297                                   "ajustada ao dado; a leitura de alfa como a cauda da inscricao e' [ONTO] sobre Verdade.alpha_is_measured_from_within",
391298                            'D30': 'a pergunta «consegue derivar a constante da estrutura fina?» (01/11/2026, sha16 3aafdd3f9e7ea518) foi respondida NAO pela '
391299                                   'gerencia c1 (rota alpha.derivacao.pergunta_do_operador_01nov no Mapa de Rotas); a leitura do operador «não tem teorema para '
391300                                   'o ângulo de Miguel é a definição de singularidade» (sha16 f0fdd2c1f770e34a) entra como nota [INPUT], nao como teorema; '
391301                                   'nenhuma formula de alfa por ajuste (numerologia proibida)'}}},
391302   {'nome': 'ga_reclassificacao_v405',
391303    'veredito_prefixo': 'TGL_GA_RECLASSIFICACAO_V405',
391304    'veredito_sufixo': 'CLASS_A13_FORMA_CONDICIONAL_SEM_INCERTEZA_BESIDE_A3_APOSENTADO__EXIT_III_OF_DELIVERY_005__THE_WINDOW_KEEPS_ITS_VETO__NOT_EVIDENCE__DOES_NOT_DISCRIMINATE_FROM_GR__THE_MASS_FORM_DOES_NOT_CONTAIN_THE_UNIT__THE_FLUX_LAW_RETURNS_M_EQUALS_M__NO_DATA_OPENED__THE_SEALED_ROW_STAYS__GATE_UNMOVED',
391305    'estatuto': '[DECISAO da gerencia c1, por ordem do operador (INPUT, sha16 45165a187252b448) -- REAL as quatro medidas refeitas em runtime, sem abrir dado; '
391306                "DERIVED a ordem linear stealth, condicional a Face C na ordem linear ((P1)-(P4) + T1; a derivacao e' da teoria: prove_ga_mass_audit, v98); "
391307                'INPUT/ONTO a ponte de fonte; DECLARADO o parecer da ENTREGA 005 e a reclassificacao, pinados por sha256]',
391308    'fontes': ['ga_reclassificacao_01nov', 'ga_medida_01nov', 'ordem005_parecer_final'],
391309    'verbatins': ['v405_cun_45165a187252b448'],
391310    'kernel_flags': [],
391311    'kernel_decls': ['TGLExt.TonicaDoHamiltoniano.gammaB_is_the_canonical_law_at_the_systems_frequency',
391312                     'TGLExt.TonicaDoHamiltoniano.monopole_time_is_the_horizon_light_time'],
391313    'fonte_medida': 'ga_medida_01nov',
391314    'fonte_parecer': 'ordem005_parecer_final',
391315    'n_checks_runtime': 6,
391316    'checks': [{'id': 'g_a',
391317                'descricao': 'a auditoria da forma (v98) segue selada, com o mesmo veredito: a classe nova vai ao lado',
391318                'onde': 'core',
391319                'caminho': ['ga_mass_audit', 'verdict'],
391320                'op': 'igual',
391321                'valor': 'GA_MASS_FORM_RETIRED__REFLECTION_WAS_MISREAD_AS_SOURCE__LINEAR_ORDER_IS_GR_STEALTH__BETA_LIVES_IN_RESPONSE',
391322                'estatuto': '[REAL]'},
391323               {'id': 'g_b',
391324                'descricao': 'a auditoria da forma segue sem gatear o core',
391325                'onde': 'core',
391326                'caminho': ['ga_mass_audit', 'does_not_gate_core'],
391327                'op': 'verdadeiro',
391328                'estatuto': '[REAL]'},
391329               {'id': 'g_c',
391330                'descricao': 'a auditoria da forma segue selada',
391331                'onde': 'core',
391332                'caminho': ['ga_mass_audit', 'all_verified'],
391333                'op': 'verdadeiro',
391334                'estatuto': '[REAL]'}],
391335    'erratas': [{'ao_lado_de': 'a classe A3_APOSENTADO da linha ga_mass_window (prove_joint_coincidence_result_v3) e a frase da retirada da forma '
391336                               '(prove_ga_mass_audit, v98): as duas ficam, identicas',
391337                 'dizia': 'que a forma estava aposentada e que o erro era ler a reflexao como fonte',
391338                 'agora': 'classe A13_FORMA_CONDICIONAL_SEM_INCERTEZA, a saida iii da ENTREGA 005: a forma condicional preservada no dominio admissivel; o '
391339                          "defeito MEDIDO e' a extrapolacao ao ramo galactico, nao o principio; a janela mantem o veto; nao e' evidencia; nao discrimina da RG",
391340                 'lacuna_de_fidelidade': 'estrutura: a forma existia no acervo como derivacao condicional a ponte de fonte e a admissibilidade da borda; '
391341                                         'escrito: a v98 a chamou de retirada e a tabela a classificou aposentada; onde a traducao falhou: o diagnostico '
391342                                         'numerico e a decisao editorial de retirada sao atos distintos, e a decisao ficou sem a palavra do operador ate '
391343                                         '01/11/2026',
391344                 'estatuto': '[INPUT: a ordem do operador; DECLARADO: o parecer da ENTREGA 005; REAL: as medidas]',
391345                 'assinatura': 'gerencia c1, em nome proprio, 01/11/2026'}],
391346    'limites': ["[REAL] nao e' evidencia: sem sigma do raio, sigma da massa nem covariancia; nao entra em conta conjunta; a linha ga_mass_window da tabela "
391347                'conjunta, a constante GA_WINDOW_STATUS, prove_ga_mass_audit e ga_shadow_label ficam identicos, e o gate nao se move',
391348                "[DERIVED, condicional a Face C na ordem linear: (P1)-(P4) + T1; a derivacao e' da teoria, prove_ga_mass_audit, v98] nao discrimina da RG: na "
391349                'ordem linear M_TGL = M_RG (stealth)',
391350                '[REAL] a saida i (reinstauracao como lei de fonte) segue nao demonstrada; a saida ii fica ao lado como fato reproduzido: a extrapolacao '
391351                'universal falha no ramo galactico (Via Lactea e Grupo Local)',
391352                "[INPUT/ONTO] a ponte de fonte segue leitura; a leitura de 31/10 (o pagamento lido como curvatura) e' a mesma forma, e nao virou teorema",
391353                "[OPEN] o valor absoluto do setor: a parede do GA e' a parede de E0: a massa fixa o tempo, nao o contrario; o que falta e' um numero so'",
391354                "a medida refeita aqui nao abre dado: so' aritmetica sobre constantes e ancoras seladas; a escolha entre as saidas e' decisao, nao teste; se o "
391355                "operador preferir outra saida, a mudanca e' de uma linha"],
391356    'diz': ['a classe do teste do Grande Atrator passa, ao lado, de A3_APOSENTADO para A13_FORMA_CONDICIONAL_SEM_INCERTEZA: a saida iii da ENTREGA 005, a forma '
391357            'condicional preservada no dominio admissivel, com criterio de admissibilidade a derivar sem olhar a massa',
391358            'a janela mantem o poder de veto (decisao D1 do operador, 05/09/2026) e continua sem ser verossimilhanca',
391359            'quatro medidas, refeitas em runtime com beta = alfa CODATA 2018 x sqrt(e): dM/du = 0 (a formula do GA nao contem a unidade); M = M com residuo de '
391360            "maquina e R_B/r_s = 2pi/beta (a lei de fluxo devolve a massa dada: a parede e' a de E0); o piso de definicao (so' a definicao do raio move a "
391361            'previsao; numeros do verdict do core); a precisao necessaria',
391362            'a partitura esta no registro: o que um teste novo decidiria, o que nao decidiria, o que o negativo significaria, e as quatro escolhas que o '
391363            'operador tem de ler antes'],
391364    'nao_diz': ['que o teste do Grande Atrator tenha ganho precisao: a classe mudou, a incerteza segue ausente',
391365                'que a janela seja evidencia ou verossimilhanca',
391366                'que a forma discrimine a TGL da RG',
391367                'que a forma seja lei de fonte demonstrada',
391368                'que o selado tenha sido reescrito',
391369                'que a unidade u entre na conta da massa do GA',
391370                'que beta tenha sido medido na natureza'],
391371    'leituras_do_operador': [{'trecho': 'podemos reclassifica-lo, o que pode ser feito por você mesmo sem delegar o kimi',
391372                              'estatuto': '[INPUT do operador, verbatim 01/11/2026, sha16 45165a187252b448]'}],
391373    'extras': {'assinatura': 'gerencia c1, em nome proprio, 01/11/2026',
391374               'classe_antes': 'A3_APOSENTADO',
391375               'classe_agora': 'A13_FORMA_CONDICIONAL_SEM_INCERTEZA',
391376               'saida': 'iii, a forma CONDICIONAL preservada no dominio admissivel (ENTREGA 005, secao C)',
391377               'veto_da_janela': 'mantido',
391378               'e_evidencia': False,
391379               'discrimina_da_RG': False,
391380               'errata_ao_lado_do_parecer_da_entrega_005': 'Reexame de 05/09/2026: a auditoria v98 apontou falha da extensão da forma às âncoras galácticas de '
391381                                                           'sua tabela; não encontrou erro de multiplicação na massa do GA. A forma já existia no acervo como '
391382                                                           'derivação condicional à ponte de fonte e à admissibilidade da borda, condição preservada nesta '
391383                                                           'revisão. O diagnóstico numérico e a decisão editorial de retirada são atos distintos. A contestação '
391384                                                           'do alcance do mandato permanece registrada para decisão do operador.',
391385               'quatro_medidas': ['dM/du = 0',
391386                                  'M = M com residuo de maquina e R_B/r_s = 2pi/beta',
391387                                  'o piso de definicao, lido das massas do verdict do core',
391388                                  'a precisao necessaria'],
391389               'partitura': {'o_que_o_teste_decide': 'se a forma, com raio fixado sem olhar a massa, cai perto da massa medida da bacia',
391390                             'o_que_nao_decide': 'se a TGL vale contra a RG, porque na ordem linear as duas dao a mesma massa; nem beta na natureza',
391391                             'o_que_o_negativo_significaria': 'uma falsificacao da FORMA no dominio escolhido, com veto, e nao da TGL linear',
391392                             'escolhas_antes_de_qualquer_teste': ['1. qual raio: a bacia definida por posicoes, sem massa e sem velocidade',
391393                                                                  '2. qual forma: a de 2.beta^2, ou com o fator sen 45 graus se a leitura da massa valer para o '
391394                                                                  'GA; a janela nao distingue as duas',
391395                                                                  '3. qual dominio: um criterio de admissibilidade que tire o ramo galactico sem olhar a massa; '
391396                                                                  "restringir a aglomerados porque ali a conta bate e' selecao posterior",
391397                                                                  '4. qual ancora, com que sigma e que covariancia']},
391398               'ordem_do_operador_sha16': '45165a187252b448'}},
391399   {'nome': 'gap_v405',
391400    'veredito_prefixo': 'TGL_GAP_V405',
391401    'veredito_sufixo': 'THE_MINIMAL_LOCK_HAS_SPECTRAL_GAP_ONE_IN_ANY_HILBERT_SPACE__IN_THE_POSTED_UNIT_THE_GAP_IS_U_THE_E0_OF_THE_DIMINISHED_LAW_WITH_THE_TONIC_A_HALF_TONE_ABOVE__THE_EXPECTED_VALUE_AT_THE_ANGLE_OF_MIGUEL_IS_THE_RETAINED_DELTA_NOT_A_GAP__HMINMIC_IS_AN_INSTANCE_CONDITIONAL_ON_A_FOCK_CERTIFICATE_THE_KERNEL_DOES_NOT_INHABIT__THAT_THE_ANGLE_IS_THAT_SYSTEM_IS_THE_OPERATORS_READING__DELTA_CARRIES_THE_POSTED_UNIT_AND_NOTHING_FIXES_IT__THE_TIME_OF_THE_RETAINED_ENERGY_IS_A_PROPER_TIME_NOT_THE_PLANCK_TIME_READING_IT_AS_THE_SYSTEMS_TAU_STAR_IS_AN_ONTO_READING_TO_BE_RATIFIED__KAPPA_STAYS_A_WITNESS__THE_FLUX_ENERGY_IS_NOT_E0__THE_ANGLE_DOES_NOT_FIX_K__THE_FIVE_NOTES_STAY_OPEN__U_E_NOT_DERIVED_STAYS__GATE_UNMOVED',
391402    'estatuto': '[REAL -- os lemas do lock, em qualquer espaco de Hilbert: gap espectral 1; na unidade posta, u; valor esperado sen^2(theta) no angulo theta; no '
391403                'angulo de Miguel, beta; o fecho the_gap_closes, lido do kernel do rito, no trio; o calculo em runtime; REAL, CONDICIONAL -- o HminMic do kernel '
391404                "e' instancia desses lemas (HminMic_e_o_lock), condicional a um FockCertificate, que o kernel nao habita; ONTO -- que o angulo de Miguel seja o "
391405                'sistema do gap com unidade, leitura do operador; ONTO, A RATIFICAR PELO OPERADOR -- ler tempoDoRetido como o tau* do sistema; INPUT -- a fala '
391406                "do operador, sha16 7c2caaa87b0cdb01; OPEN -- K, as cinco notas, a unidade; kappa e' testemunha, regra do operador de 24/08/2026]",
391407    'fontes': ['psion_pedra_v405', 'recibo_errata_r7_das_pedras_01nov'],
391408    'verbatins': ['v405_cun_7c2caaa87b0cdb01'],
391409    'kernel_flags': ['ext_pzp405_0011',
391410                     'ext_pzp405_0010',
391411                     'ext_pzp405_0008',
391412                     'ext_pzp405_0009',
391413                     'ext_pzp405_0017',
391414                     'ext_pzp405_0001',
391415                     'ext_pzp405_0016',
391416                     'ext_pzp405_0006',
391417                     'ext_pzp405_0003',
391418                     'ext_pzp405_0014',
391419                     'ext_pzp405_0002',
391420                     'ext_pzp405_0005',
391421                     'ext_pzp405_0012',
391422                     'ext_pzp405_0013',
391423                     'ext_pzp405_0004',
391424                     'ext_pzp405_0015',
391425                     'ext_pzp405_0026'],
391426    'kernel_decls': ['TGLExt.PontoZeroDoPsion.o_lock_tem_gap_um',
391427                     'TGLExt.PontoZeroDoPsion.o_gap_com_unidade',
391428                     'TGLExt.PontoZeroDoPsion.lock_no_angulo',
391429                     'TGLExt.PontoZeroDoPsion.lock_no_angulo_de_miguel',
391430                     'TGLExt.PontoZeroDoPsion.o_retido_e_o_valor_esperado_do_lock',
391431                     'TGLExt.PontoZeroDoPsion.HminMic_e_o_lock',
391432                     'TGLExt.PontoZeroDoPsion.o_retido_e_lido_do_angulo_de_miguel',
391433                     'TGLExt.PontoZeroDoPsion.a_tonica_e_o_retido_sobre_alpha',
391434                     'TGLExt.PontoZeroDoPsion.a_massa_e_a_projecao_do_retido',
391435                     'TGLExt.PontoZeroDoPsion.o_psion_e_raiz_de_dois_retidos',
391436                     'TGLExt.PontoZeroDoPsion.a_frequencia_do_sistema_e_a_do_psion_iff',
391437                     'TGLExt.PontoZeroDoPsion.a_taxa_de_fronteira_no_psion',
391438                     'TGLExt.PontoZeroDoPsion.o_ponto_zero_autoconsistente_e_o_retido',
391439                     'TGLExt.PontoZeroDoPsion.o_psion_e_a_projecao_do_modo',
391440                     'TGLExt.PontoZeroDoPsion.a_qualidade_nao_depende_da_unidade',
391441                     'TGLExt.PontoZeroDoPsion.o_relogio_do_retido',
391442                     'TGLExt.PontoZeroDoPsion.the_gap_closes',
391443                     'TGLExt.zero_mode_weight_is_one',
391444                     'TGLExt.alpha_transport',
391445                     'TGLExt.PontoZeroDoPsion.lockDe',
391446                     'TGLExt.PontoZeroDoPsion.retidoNoAngulo',
391447                     'TGLExt.PontoZeroDoPsion.tempoDoRetido'],
391448    'constants': {'u_posto_eV': 1.0,
391449                  'rel_tol': 1e-12,
391450                  'hbar_c_eV_m': 1.973269804e-07,
391451                  'G_si': 6.6743e-11,
391452                  'c_si': 299792458.0,
391453                  'hbar_si': 1.054571817e-34,
391454                  'eV_J': 1.602176634e-19,
391455                  'acorde_kimi_sha16': '5da93b9e5e65a4ed',
391456                  'half_nat_sha16': 'c23ce83106c69ff6',
391457                  'nota': "u = 1 eV e' o Um POSTO (decisao do operador, 31/10/2026), nunca derivado; alpha_runtime e' preenchido na geracao com o "
391458                          "SEALED_CODATA_ALPHA da base (so' para conferir que alfa = beta/sqrt e; alfa e' MEDIDA, nunca derivada); G, c, hbar e eV->J sao CODATA "
391459                          "2018 / SI exatos, so' para escrever identidades e registrar numeros em SI (nenhum entra em veredito)"},
391460    'n_checks_runtime': 11,
391461    'checks': [{'id': 'x_a',
391462                'descricao': 'o registro ponto_zero_do_psion_v405 selou neste rito',
391463                'onde': 'core',
391464                'caminho': ['ponto_zero_do_psion_v405', 'all_verified'],
391465                'op': 'verdadeiro',
391466                'estatuto': '[REAL]'},
391467               {'id': 'x_b',
391468                'descricao': 'o registro lei_do_diminuto_v405 selou neste rito',
391469                'onde': 'core',
391470                'caminho': ['lei_do_diminuto_v405', 'all_verified'],
391471                'op': 'verdadeiro',
391472                'estatuto': '[REAL]'},
391473               {'id': 'x_c',
391474                'descricao': 'o canal vivo do neutrino segue com o mesmo veredito: o gap vai AO LADO e nao move o canal',
391475                'onde': 'core',
391476                'caminho': ['neutrino_mass', 'verdict'],
391477                'op': 'igual',
391478                'valor': 'TGL_NEUTRINO_MASS_NOT_FALSIFIED_POWERED',
391479                'estatuto': '[REAL]'},
391480               {'id': 'x_d',
391481                'descricao': "o fecho the_gap_closes e' emitido pelo compilador no modulo da pedra (TGL_DECL_SOURCE)",
391482                'onde': 'kf',
391483                'caminho': ['declaration_sources_v394', 'TGLExt.PontoZeroDoPsion.the_gap_closes'],
391484                'op': 'igual',
391485                'valor': 'TGLExt/PontoZeroDoPsion.lean',
391486                'estatuto': '[REAL]'},
391487               {'id': 'x_e',
391488                'descricao': "o relogio o_relogio_do_retido e' emitido no modulo da pedra: kappa so' aparece ali, como hipotese",
391489                'onde': 'kf',
391490                'caminho': ['declaration_sources_v394', 'TGLExt.PontoZeroDoPsion.o_relogio_do_retido'],
391491                'op': 'igual',
391492                'valor': 'TGLExt/PontoZeroDoPsion.lean',
391493                'estatuto': '[REAL]'},
391494               {'id': 'x_f',
391495                'descricao': 'o teorema citado zero_mode_weight_is_one segue no modulo dele',
391496                'onde': 'kf',
391497                'caminho': ['declaration_sources_v394', 'TGLExt.zero_mode_weight_is_one'],
391498                'op': 'igual',
391499                'valor': 'TGLExt/LocalBreuerGap.lean',
391500                'estatuto': '[REAL]'},
391501               {'id': 'x_g',
391502                'descricao': 'o teorema citado alpha_transport segue no modulo dele',
391503                'onde': 'kf',
391504                'caminho': ['declaration_sources_v394', 'TGLExt.alpha_transport'],
391505                'op': 'igual',
391506                'valor': 'TGLExt/ContinuousModularZero.lean',
391507                'estatuto': '[REAL]'},
391508               {'id': 'x_h',
391509                'descricao': "o elo entre o lock e a energia retida, o_retido_e_o_valor_esperado_do_lock, e' emitido no modulo da pedra",
391510                'onde': 'kf',
391511                'caminho': ['declaration_sources_v394', 'TGLExt.PontoZeroDoPsion.o_retido_e_o_valor_esperado_do_lock'],
391512                'op': 'igual',
391513                'valor': 'TGLExt/PontoZeroDoPsion.lean',
391514                'estatuto': '[REAL]'},
391515               {'id': 'x_i',
391516                'descricao': "desde a v406 a chave e' LIDA do kernel do rito e a checagem exige o estado lido (verdadeiro); a instancia HminMic_e_o_lock segue "
391517                             'CONDICIONAL por enunciado (o seu antecedente, o certificado, agora tem habitante no kernel: isso nao muda a pedra PontoZeroDoPsion '
391518                             "nem o gap) (errata E17, ao lado) -- ate' a v405 cobrava falso (o literal registrava o estado de entao); a descricao antiga, como "
391519                             "registro: o kernel segue sem habitante do FockCertificate: a instancia HminMic_e_o_lock e' condicional",
391520                'onde': 'core',
391521                'caminho': ['psibit_v395', 'conditional_psion_face', 'inhabitant_exhibited'],
391522                'op': 'verdadeiro',
391523                'estatuto': '[REAL]'}],
391524    'erratas': [{'ao_lado_de': 'gap_v405 (x_i)',
391525                 'dizia': 'a(s) chave(s) de testemunha cobrada(s) como falso / status CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE: o literal da v394 a v405.',
391526                 'agora': 'E17 -- os specs cunhagens_v394 (u4), cunhagens_v395 (u3, u4), cunhagens_v396 (u3, u5) e gap_v405 (x_i) cobravam «falso» nas chaves de '
391527                          'testemunha e «igual CONDITIONAL_ON_AN_UNINHABITED_CERTIFICATE» no status; eram verdadeiros na data. Na v406 cada uma dessas checagens '
391528                          'fica como registro (descricao marcada «ate v405») e a checagem vigente exige o estado lido do kernel (verdadeiro; status '
391529                          "INHABITED_BY_physicalFockCertificate_V406). O veredito dos registros nao muda de prefixo; o que muda e' o que eles leem. A mesma "
391530                          'lacuna de fidelidade das versoes anteriores: um registro preso a um estado que a versao seguinte muda',
391531                 'lacuna_de_fidelidade': 'um registro preso a um estado que a versao seguinte muda: o literal nao era leitura; desde 16/10/2026 a bancada tinha '
391532                                         "o habitante e a gerencia so' o leu em 02/11 (errata E14)",
391533                 'estatuto': '[REAL: as ancoras no kernel do rito; conferido no ensaio a seco]',
391534                 'assinatura': 'gerencia c1, em nome proprio, 02/11/2026'}],
391535    'limites': ["[REAL] U_E_NOT_DERIVED fica: o gap na unidade posta e' u, e Delta = beta.u carrega a mesma unidade; nada aqui fixa u; o registro nao muda o "
391536                "numero da massa nem o veredito do canal; validade no kernel nao e' creditacao; o gate nao se move",
391537                "[REAL] Delta NAO e' gap: e' o valor esperado do lock no angulo de Miguel, a energia retida, 1/beta vezes menor que o gap; o estado inscrito nao "
391538                "e' autoestado do lock",
391539                "[REAL, condicional] os lemas do lock valem em qualquer espaco de Hilbert; o HminMic do kernel e' instancia deles (HminMic_e_o_lock), "
391540                'condicional a um FockCertificate, que o kernel nao habita (psibit_v395.conditional_psion_face.inhabitant_exhibited = false)',
391541                "[ONTO] a fala do operador diz «gap com unidade»: que o angulo de Miguel seja esse sistema e' leitura dele, nao teorema",
391542                "[ONTO, a ratificar pelo operador] ler tempoDoRetido como o tau* do sistema: e' tempo proprio, nao t_P, e nao mexe no ramo canonico; tau* nao "
391543                'foi obtido aqui; os enunciados sao algebra dada essa leitura',
391544                "[REAL + regra do operador de 24/08/2026, TheHorizonRate.lean] kappa e' testemunha: kappa = F(alfa, beta, theta_M) e' proibido como objetivo de "
391545                "busca; kappa so' aparece como hipotese em o_relogio_do_retido",
391546                "[REAL, medida negativa] sob esta leitura, E_fluxo = c^5.tau/(4.pi.G) nao e' E0 (ordem de 10^57 eV): a ponte E_fluxo = E0 do Kimi NAO vale aqui",
391547                "[OPEN] o disco: o invariante K nao depende da inclinacao, logo o angulo nao fixa K; a pentada: quais sao as cinco notas segue aberto; so' se "
391548                'sabe, por fala do operador, que o angulo de Miguel pertence a ela',
391549                "[REAL] zero_mode_weight_is_one (o peso L2 de (1/2).sech(kappa/2) em toda a reta e' 1, faces 1/2) e alpha_transport (alphaKappa' = "
391550                '-(q/2).alphaKappa, gradiente negativo em kappa > 0) existem no kernel; [ONTO, da gerencia] le-los como a forma da fala do operador sobre a '
391551                "eletricidade e a origem da medida; homonimo: alphaKappa = sech(kappa/2) nao e' a alfa de estrutura fina, e kappa ali e' a profundidade modular, "
391552                'nao o relogio; a palavra cauda nao esta no teorema; isso nao deriva a unidade'],
391553    'diz': ['em qualquer espaco de Hilbert, o lock minimo 1 - P sobre um vetor Omega tem gap espectral 1: vale 0 em Omega e 1 em todo vetor ortogonal; na '
391554            'unidade posta o gap vale u, o E0 da Lei do Diminuto, e a tonica fica meio-tom acima dele',
391555            "num estado a um angulo theta de Omega, o lock tem valor esperado sen^2(theta); no angulo de Miguel, beta; na unidade posta esse valor esperado e' "
391556            "Delta = beta.u, a energia retida: Delta NAO e' gap, e' 1/beta vezes menor",
391557            "a tonica e' Delta/alfa; a massa e' a projecao transversal de Delta; o psion e' sqrt2.Delta; sqrt2/tau = omega do psion sse tau = 1/Delta",
391558            "o HminMic do kernel e' instancia do lock (HminMic_e_o_lock), condicional a um FockCertificate, que o kernel nao habita",
391559            'o calculo, com beta = alfa CODATA 2018 x sqrt(e) em runtime e u = 1 eV posto: Delta, tau, Gamma_B e Q = sqrt2/beta; a medida negativa: E_fluxo nao '
391560            "e' E0",
391561            "a fala do operador sobre o angulo de Miguel esta embutida por sha256 e vale como INPUT; que esse angulo seja o sistema do gap com unidade e' "
391562            'leitura dele [ONTO]'],
391563    'nao_diz': ['que a unidade u tenha sido fixada',
391564                "que Delta seja gap (e' o valor esperado do lock no angulo de Miguel)",
391565                'que o kernel habite o FockCertificate',
391566                "que o angulo de Miguel seja, por teorema, o sistema do gap com unidade (e' leitura do operador)",
391567                "que tau* tenha sido obtido (ler tempoDoRetido como tau* e' leitura a ratificar)",
391568                'que tau seja t_P ou que o ramo canonico tenha mudado',
391569                'que kappa seja funcao de alfa, beta ou theta_M',
391570                'que E_fluxo seja E0',
391571                'que o angulo de Miguel fixe K',
391572                'quais sao as cinco notas',
391573                'que a eletricidade tenha termo no kernel',
391574                'que alphaKappa seja a alfa de estrutura fina'],
391575    'leituras_do_operador': [{'trecho': 'o sistema físico que fornece a medidade da tônica por ujm gap com unidade e pertence à mesma pêntada é o ângulo de '
391576                                        'MIguel',
391577                              'estatuto': '[INPUT do operador, verbatim 01/11/2026, sha16 7c2caaa87b0cdb01]'},
391578                             {'trecho': 'a inscrição da luz que singulariza o sistema é a eletricidade',
391579                              'estatuto': '[INPUT do operador, verbatim 01/11/2026, sha16 7c2caaa87b0cdb01]'},
391580                             {'trecho': 'a origem da medida é a matemática, ou seja, o 1 absoluto, que representa 1 Eletrovolt',
391581                              'estatuto': '[INPUT do operador, verbatim 01/11/2026, sha16 7c2caaa87b0cdb01]'}],
391582    'extras': {'assinatura': 'gerencia c1, em nome proprio, 01/11/2026',
391583               'leitura_tau_star': {'status': 'ONTO, a ratificar pelo operador',
391584                                    'content': 'tempoDoRetido lido como o tau* do sistema: tempo proprio, nao t_P; nao mexe no ramo canonico',
391585                                    'is_a_kernel_term': False},
391586               'o_gap_e_o_retido': {'gap_espectral': '1 no lock; u na unidade posta (o_lock_tem_gap_um, o_gap_com_unidade): o E0 da Lei do Diminuto, com a '
391587                                                     'tonica meio-tom acima',
391588                                    'retido': 'Delta = beta.u (retidoNoAngulo): o valor esperado do lock no angulo de Miguel '
391589                                              "(o_retido_e_o_valor_esperado_do_lock), 1/beta vezes menor; NAO e' gap"},
391590               'fock': {'status': 'REAL, condicional',
391591                        'content': "os lemas do lock valem em qualquer espaco de Hilbert; HminMic e' instancia, condicional a um FockCertificate que o kernel "
391592                                   'nao habita',
391593                        'termo': 'TGLExt.PontoZeroDoPsion.HminMic_e_o_lock'},
391594               'kappa': {'status': 'testemunha (regra do operador de 24/08/2026, TheHorizonRate.lean)',
391595                         'onde_aparece': "so' como hipotese em o_relogio_do_retido"},
391596               'unidade': 'U_E_NOT_DERIVED fica: Delta carrega u e nada fixa u',
391597               'ponte_do_kimi': 'E_fluxo = E0 NAO vale aqui',
391598               'disco': 'K nao depende da inclinacao: o angulo nao fixa K [OPEN]',
391599               'pentada': "quais sao as cinco notas segue [OPEN]; so' se sabe, por fala do operador, que o angulo de Miguel pertence a ela",
391600               'inscricao_e_medida': {'status': 'ONTO, da gerencia: ler os dois teoremas como a forma da fala do operador',
391601                                      'content': "a inscricao da luz que singulariza o sistema e' a eletricidade; a origem da medida e' o 1 absoluto, que "
391602                                                 'representa 1 eV [ONTO]; os teoremas zero_mode_weight_is_one e alpha_transport existem [REAL]; le-los como a '
391603                                                 "forma dessa fala e' leitura da gerencia [ONTO]: alphaKappa nao e' a alfa de estrutura fina, e kappa ali nao e' "
391604                                                 'o relogio; isto nao deriva a unidade',
391605                                      'teoremas_que_existem': ['TGLExt.zero_mode_weight_is_one', 'TGLExt.alpha_transport'],
391606                                      'homonimos': "alphaKappa = sech(kappa/2) nao e' a alfa de estrutura fina; kappa ali e' a profundidade modular, nao o "
391607                                                   "relogio; o gradiente e' negativo em kappa > 0; a palavra cauda nao esta no teorema",
391608                                      'deriva_a_unidade': False},
391609               'fala_sha16': '7c2caaa87b0cdb01'}},
391610   {'nome': 'kh_n1_cobertura_v405',
391611    'veredito_prefixo': 'TGL_KH_N1_COBERTURA_V405',
391612    'veredito_sufixo': 'AXIOM_REPORT_COVERS_THE_WHOLE_TGL_AND_TGLEXT_CLOSURE_29965_CONSTANTS_23749_THEOREMS_NONE_OUTSIDE_THE_TRIO__ALL_NAMES_READ_BY_THE_V394_PARSER__THE_EIGHT_V405_MODULES_ADDED__GATE_UNMOVED',
391613    'estatuto': "[REAL] a cobertura e' medida a cada rito no Audit do proprio rito, lendo SO' o log do Audit; os numeros esperados saem do arquivo da medida do "
391614                "sandbox da v405; o conjunto exato das fontes formais que o hash formal do rito vera (as embutidas mais os residuais da pasta do Nos) e' pinado; "
391615                'a cobertura NAO move o gate',
391616    'fontes': ['kh_n1_v405'],
391617    'kernel_flags': [],
391618    'kernel_decls': [],
391619    'checks': [{'id': 'h1',
391620                'descricao': 'a checagem de cobertura do kernel do rito passou',
391621                'onde': 'kf',
391622                'caminho': ['axiom_coverage_v392', 'ok'],
391623                'op': 'verdadeiro',
391624                'estatuto': '[REAL]'},
391625               {'id': 'h2',
391626                'descricao': 'constantes cobertas == as do sandbox v405 (KH_N1) -- v406: piso historico (a cobertura cresce com os 301 modulos do fecho); a '
391627                             'igualdade exata esta em kh_n1_cobertura_v406',
391628                'onde': 'kf',
391629                'caminho': ['axiom_coverage_v392', 'decl'],
391630                'op': 'maior_igual',
391631                'valor': 29965,
391632                'capturar': 'constantes_cobertas',
391633                'estatuto': '[REAL]'},
391634               {'id': 'h3',
391635                'descricao': 'teoremas cobertos == os do sandbox v405 (KH_N1) -- v406: piso historico (a cobertura cresce com os 301 modulos do fecho); a '
391636                             'igualdade exata esta em kh_n1_cobertura_v406',
391637                'onde': 'kf',
391638                'caminho': ['axiom_coverage_v392', 'thm'],
391639                'op': 'maior_igual',
391640                'valor': 23749,
391641                'capturar': 'teoremas_cobertos',
391642                'estatuto': '[REAL]'},
391643               {'id': 'h4',
391644                'descricao': 'nenhuma constante fora do trio',
391645                'onde': 'kf',
391646                'caminho': ['axiom_coverage_v392', 'fora_do_trio'],
391647                'op': 'igual',
391648                'valor': 0,
391649                'estatuto': '[REAL]'},
391650               {'id': 'h5',
391651                'descricao': 'nenhum nome que o leitor v394 nao leia',
391652                'onde': 'kf',
391653                'caminho': ['axiom_coverage_v392', 'nao_lidas_pelo_regex'],
391654                'op': 'igual',
391655                'valor': 0,
391656                'estatuto': '[REAL]'},
391657               {'id': 'h6',
391658                'descricao': 'o axiom_report do rito tem exatamente uma entrada por constante coberta -- v406: piso historico; a igualdade exata esta em '
391659                             'kh_n1_cobertura_v406',
391660                'onde': 'kf',
391661                'caminho': ['axiom_report'],
391662                'op': 'tamanho_maior_igual',
391663                'valor': 29965,
391664                'estatuto': '[REAL]'},
391665               {'id': 'h7',
391666                'descricao': 'a cobertura da v405 inclui a da v404 selada (constantes e teoremas)',
391667                'onde': 'kf',
391668                'caminho': ['axiom_coverage_v392', 'decl'],
391669                'op': 'maior_igual',
391670                'valor': 29484,
391671                'estatuto': '[REAL]'},
391672               {'id': 'h7b',
391673                'descricao': 'os teoremas cobertos incluem os da v404 selada',
391674                'onde': 'kf',
391675                'caminho': ['axiom_coverage_v392', 'thm'],
391676                'op': 'maior_igual',
391677                'valor': 23430,
391678                'estatuto': '[REAL]'},
391679               {'id': 'h8',
391680                'descricao': 'as fontes formais da ARVORE DO NOS depois do rito (as embutidas + os residuais que o hash formal conta, como _check_damming.lean) '
391681                             'sao EXATAMENTE as do pino (arquivo -> sha256) -- v406: a arvore ganha os arquivos dos 301 modulos do fecho, entao o registro da '
391682                             'v405 cobra o tamanho minimo (1446 entradas); o pino exato da arvore esta em kh_n1_cobertura_v406',
391683                'onde': 'kf',
391684                'caminho': ['formal_files_sha256'],
391685                'op': 'tamanho_maior_igual',
391686                'valor': 1446,
391687                'estatuto': '[REAL]'},
391688               {'id': 'h9',
391689                'descricao': 'medida do Audit v405: duracao bem abaixo do timeout de 1800 s',
391690                'onde': 'fonte:kh_n1_v405',
391691                'caminho': ['duracao_audit_s'],
391692                'op': 'menor_igual',
391693                'valor': 900,
391694                'capturar': 'duracao_do_audit_s',
391695                'estatuto': '[REAL]'},
391696               {'id': 'h10',
391697                'descricao': 'medida do Audit v405: sorryAx ausente do log',
391698                'onde': 'fonte:kh_n1_v405',
391699                'caminho': ['sorryAx_no_log_do_audit'],
391700                'op': 'igual',
391701                'valor': 0,
391702                'estatuto': '[REAL]'},
391703               {'id': 'h11',
391704                'descricao': 'medida do Audit v405: as entradas novas estao no trio',
391705                'onde': 'fonte:kh_n1_v405',
391706                'caminho': ['novas_no_trio'],
391707                'op': 'verdadeiro',
391708                'estatuto': '[REAL]'},
391709               {'id': 'h12',
391710                'descricao': 'a proveniencia emitida pelo compilador cobre os mesmos nomes do axiom_report',
391711                'onde': 'kf',
391712                'caminho': ['declaration_sources_status_v394', 'ok'],
391713                'op': 'verdadeiro',
391714                'estatuto': '[REAL]'}],
391715    'erratas': [{'ao_lado_de': 'kh_n1_cobertura_v404 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
391716                 'dizia': 'A v404 cobrava constantes == 29484, teoremas == 23430, um axiom_report de exatamente o tamanho da v404 e o hash formal igual ao pino '
391717                          'exato da arvore da v404.',
391718                 'agora': 'A v405 acrescenta os oito modulos (a cobertura cresce e a arvore ganha os arquivos das pedras): na v405 o registro da v404 passa a '
391719                          'cobrar piso (h2, h3, h6) e o tamanho minimo da arvore (h8); as igualdades exatas e o pino exato da arvore ficam NESTE registro. O '
391720                          'veredito do registro da v404 NAO muda.',
391721                 'lacuna_de_fidelidade': 'a estrutura da v404 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
391722                                         'deixou o registro preso a igualdades que a propria v405 quebra (a mesma lacuna que a v404 achou no registro da v403, e '
391723                                         'assim por diante desde a v399)',
391724                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox; h2, h3, h6 e h8 conferidas no ensaio a seco e na arvore simulada do Nos]',
391725                 'assinatura': 'gerencia c1, em nome proprio, 01/11/2026'},
391726                {'ao_lado_de': 'kh_n1_cobertura_v405 (h2/h3/h6: igualdades de contagem; h8: o pino exato da arvore)',
391727                 'dizia': 'A v405 cobrava constantes == 29965, teoremas == 23749, um axiom_report de exatamente o tamanho da v405 e o hash formal igual ao pino '
391728                          'exato da arvore (1446 entradas).',
391729                 'agora': 'Na v406 a cobertura cresce com os 301 modulos do fecho e a arvore ganha os arquivos deles: h2, h3 e h6 viram pisos e h8 passa a '
391730                          'cobrar o tamanho minimo da arvore; as igualdades exatas e o pino exato ficam em kh_n1_cobertura_v406. O veredito deste registro NAO '
391731                          'muda.',
391732                 'lacuna_de_fidelidade': 'a estrutura da v405 dizia que as contagens e o pino da arvore eram a cobertura exata para sempre; o texto escrito '
391733                                         'deixou o registro preso a igualdades que a propria v406 quebra (a mesma lacuna desde a v399)',
391734                 'estatuto': '[REAL: contagens lidas do log do Audit do sandbox]',
391735                 'assinatura': 'gerencia c1, em nome proprio, 02/11/2026'}],
391736    'limites': ["[REAL] os arquivos de medida sao do sandbox (fora do selo); a cobertura que vale e' a medida no Audit do proprio rito",
391737                '[REAL] a escada do kernel conta bandeiras de declaracoes NOMEADAS (a pratica da v392 a v404): as 113 auxiliares geradas pelo compilador nos '
391738                'modulos das pedras ficam cobertas pelo KH-N1 mas sem bandeira, e as 368 nomeadas publicas ganharam bandeira',
391739                "validade no kernel nao e' creditacao; o gate nao se move"],
391740    'diz': ['a cobertura do axiom_report no fecho inteiro cresceu para os numeros da v405 (os oito modulos novos) e segue sem constante fora do trio, sem nome '
391741            'ilegivel'],
391742    'nao_diz': ['que a cobertura prove algo alem de que nenhum axioma fora do trio foi lido'],
391743    'leituras_do_operador': [],
391744    'extras': {'assinatura': 'gerencia c1, em nome proprio, 01/11/2026',
391745               'n_bandeiras': 368,
391746               'h8_entradas': 1446,
391747               'h8_residuais_do_nos': ['_check_damming.lean']}}]
391748  _V405_NOMES_REGISTROS = ['cunhagens_v405', 'campos_fechados_e_leituras_v405', 'ga_reclassificacao_v405', 'gap_v405', 'kh_n1_cobertura_v405']
391749  _V405_REGISTROS_FUNCAO = ['ponte_da_massa_v405', 'massa_tensao_pura_v405', 'identidade_v405', 'observador_terminal_v405', 'lei_do_diminuto_v405', 'tonica_do_hamiltoniano_v405', 'disco_de_euler_v405', 'ponto_zero_do_psion_v405']
391750  _V392_FONTES.update(_V405_FONTES)   # v405: o motor de registros (v392) le as fontes e os verbatins das treze versoes
391751  _V392_VERBATINS2.update(_V405_VERBATINS2)
391752  
391753  
391754  def _v405_rodar_specs(core_):
391755      """v405 -- roda os registros por spec da v405 (o MOTOR e' o da v392: _v392_registro), em ordem; excecao vira AVISO visivel (all_verified False), nunca derruba o rito. Os oito registros com funcao NAO entram aqui: rodam no main, depois dos tres da v404."""
391756      for spec_ in _V405_SPECS:
391757          try:
391758              r_ = _v392_registro(spec_, core_)
391759              core_[spec_["nome"]] = _v405_ga_registro(r_, core_, spec_) if spec_["nome"] == "ga_reclassificacao_v405" else (_v405_gap_registro(r_, core_, spec_) if spec_["nome"] == "gap_v405" else r_)
391760          except Exception as e_:   # noqa: BLE001
391761              core_[spec_["nome"]] = {"verdict": "%s__NOT_RECORDED_THIS_RUN__RUNTIME_ERROR__GATE_UNMOVED" % spec_["veredito_prefixo"], "all_verified": False, "error": repr(e_)[:400], "does_not_gate_core": True}
391762      return [s_["nome"] for s_ in _V405_SPECS]
391763  
391764  
391765  # ====================== v404 (28/10/2026) -- JO 8,32 E A PROJECAO TRANSVERSAL DA MEIA-NAT: as duas pedras (a Meia-Nat como o angulo de 45 graus do neutrino, derivada no kernel; Jo8v32, o nome do operador para o triplo inteiro; as pedras da v403 ficam como estao), os registros projecao_transversal_v404, jo8v32_v404 e f2b_errata_v404 (com FUNCAO, lidos no ponto do rito depois das bandeiras do gate da v403), as nove falas de 28/10, as decisoes da gerencia e os registros por spec cunhagens_v404 e kh_n1_cobertura_v404.
391766  # A errata do angulo do neutrino e a da cobranca F2b vao AO LADO (o texto antigo fica no registro; o V1 do ramo B segue congelado por hash). Os contratos (_V404_CONTRACTS) e as falas (_V404_VERBATINS2) sao DERIVADOS do build e dos arquivos, nunca digitados. O gate nao se move.
391767  # ---- v404: A PROJECAO TRANSVERSAL DA MEIA-NAT (o sen 45 graus do neutrino deixa de ser postulado), Jo 8,32 (o nome do operador para o triplo inteiro) E A ERRATA DE F2b (o canal retirado antes do dado, AO LADO). TRES registros PEQUENOS, com FUNCAO, lidos no ponto real do main,
391768  # logo depois do bandeiras_do_gate_v403: dois leem do kernel do PROPRIO rito a composicao da pedra (bandeira True, trio, proveniencia no modulo da pedra), os teoremas do contrato e os termos antigos que ela cita, a fonte da pedra por sha256, as falas de 28/10 por sha256 e um TEXTO-CONTEXTO
391769  # do kernel embutido, e CALCULAM, com beta = alfa CODATA 2018 x sqrt(e) em runtime (nunca literal), um modelo honesto de cada pedra: a Projecao Transversal (a Meia-Nat e' o angulo de 45 graus; o m_nu do programa = beta . sen(pi/4) . E0, com E0 = 1 eV DECLARADO; theta_M longe de pi/4;
391770  # a derivada de sen^2 em pi/4 e' 1) e o Jo8v32 (a conjuncao das tres estrelas da v403: reler a mecanica numerica dos tres registros da v403 com o beta deste rito). O TERCEIRO registro, f2b_errata_v404, le o V1 do ramo B (v386, congelado por hash), a calibracao A (NOT_BLIND) e a previsao do par,
391771  # todos do registro ramo_b_preregistration_v386 (a funcao que ja' os transcreve), e grava a ERRATA AO LADO da cobranca F2b: o canal passa de AWAITING a retirado antes do dado; nenhum desfecho; o V1 e o registro da v386 NAO sao reescritos. A identificacao da massa com a projecao transversal e a leitura
391772  # por Jo 8,31-32 sao [ONTO], nao termos de kernel. O gate nao se move.
391773  # Fonte autoral deste bloco: runtime_v404.py (cadeia_de_selo/v404); os contratos (_V404_CONTRACTS) e as falas (_V404_VERBATINS2) sao DERIVADOS do build e dos arquivos, nunca digitados.
391774  import math as _m404
391775  
391776  
391777  def _v404_close(a_, b_, e_=1e-11):
391778      return abs(a_ - b_) <= e_ * (1.0 + abs(a_) + abs(b_))
391779  
391780  
391781  def v404_parse_deformacao(txt_):
391782      """v404 -- le a deformacao comum de A como o V1 a escreve («+0,072 [+0,015; +0,134]», virgula decimal): devolve (central, inferior, superior) ou None."""
391783      import re as _re404
391784      m_ = _re404.match(r"^\s*([+-]?\d+,\d+)\s*\[\s*([+-]?\d+,\d+)\s*;\s*([+-]?\d+,\d+)\s*\]", str(txt_ or ""))
391785      if not m_:
391786          return None
391787      return tuple(float(g_.replace(",", ".")) for g_ in m_.groups())
391788  
391789  
391790  def v404_projecao_mechanics(beta_, core_, c_):
391791      """v404 -- a mecanica da PROJECAO TRANSVERSAL DA MEIA-NAT em dupla precisao: as leituras numericas dos teoremas da pedra (x = 1 - x => 1/2; sen^2(pi/4) = 1/2 e halfRoot; sqrt x = sen(pi/4); a unicidade em [0, pi/2]; a forma do neutrino beta . sen45 . E0 = sen^2(theta_M) . sen(pi/4) . E0;
391792      theta_M != pi/4; a derivada de sen^2 em pi/4) com beta recebido (o chamador o calcula em runtime: alfa CODATA x sqrt(e); NUNCA literal), a releitura do m_nu do programa (neutrino_mass.m_nu_meV) e o conferir do texto antigo do angle_status (que fica ao lado, intacto).
391793      Devolve {passed, checks, values, n_checks}. Nao levanta para beta invalido: devolve passed False."""
391794      import hashlib as _hl404
391795      checks_ = []
391796  
391797      def ck_(id_, desc_, ok_, val_=None):
391798          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
391799      if not (isinstance(beta_, float) and _m404.isfinite(beta_) and 0.0 < beta_ < 1.0):
391800          return {"passed": False, "checks": [{"id": "p0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
391801      s4_ = _m404.sin(_m404.pi / 4.0)
391802      sq_ = lambda t_: _m404.sin(t_) ** 2
391803      lo_, hi_ = 0.0, 1.0
391804      for _ in range(200):
391805          mid_ = (lo_ + hi_) / 2.0
391806          if mid_ - (1.0 - mid_) < 0.0:
391807              lo_ = mid_
391808          else:
391809              hi_ = mid_
391810      raiz_ = (lo_ + hi_) / 2.0
391811      grade_ = [k_ / 1000.0 for k_ in range(0, 1001)]
391812      fixos_ = [x_ for x_ in grade_ if abs(x_ - (1.0 - x_)) <= 1e-15]
391813      ck_("p1", "★ half_from_self_conjugate e half_from_J_symmetry: o ponto fixo de x -> 1 - x, achado por bissecao, e' 1/2 (|x - 1/2| <= 1e-15), e na grade de 1001 pesos o UNICO peso autoconjugado e' 0,5; a J-simetria (peso de dentro = peso de fora, soma 1) da o mesmo 1/2",
391814          abs(raiz_ - 0.5) <= 1e-15 and fixos_ == [0.5], [raiz_, len(grade_)])
391815      ck_("p2", "★ half_amplitude_sq e half_amplitude_eq_halfRoot: sen^2(pi/4) = 1/2 (|erro| <= 1e-15) e a amplitude transversal sen(pi/4) e' a raiz da metade (o halfRoot da bancada angular), |sen(pi/4) - sqrt(1/2)| <= 1e-15",
391816          abs(s4_ ** 2 - 0.5) <= 1e-15 and abs(s4_ - _m404.sqrt(0.5)) <= 1e-15, [s4_ ** 2, s4_])
391817      ck_("p3", "★ transverse_amplitude_of_self_conjugate: para todo x autoconjugado (x = 1 - x), sqrt x = sen(pi/4) (|erro| <= 1e-15): de x = 1 - x ao angulo agudo",
391818          bool(fixos_) and all(abs(_m404.sqrt(x_) - s4_) <= 1e-15 for x_ in fixos_), [len(fixos_)])
391819      n4_ = 20000
391820      th_ = [k_ * (_m404.pi / 2.0) / n4_ for k_ in range(n4_ + 1)]
391821      g_ = [sq_(t_) - 0.5 for t_ in th_]
391822      zeros_ = [k_ for k_, v_ in enumerate(g_) if abs(v_) <= 1e-12]
391823      ck_("p4", "★ forty_five_unique: em [0, pi/2] (20001 pontos) sen^2 theta - 1/2 e' estritamente crescente e so' se anula (|.| <= 1e-12) em UM ponto, o de indice 10000 (o ponto do meio), onde theta = pi/4 (|theta - pi/4| <= 1e-15)",
391824          all(g_[k_ + 1] > g_[k_] for k_ in range(n4_)) and zeros_ == [n4_ // 2] and abs(th_[n4_ // 2] - _m404.pi / 4.0) <= 1e-15, [zeros_, n4_ + 1])
391825      e0_ = float(c_["neutrino"]["e0_declarado_eV"])
391826      thm_ = _m404.asin(_m404.sqrt(beta_))
391827      f1_ = beta_ * s4_ * e0_
391828      f2_ = sq_(thm_) * _m404.sin(_m404.pi / 4.0) * e0_
391829      m_meV_ = f1_ * 1000.0
391830      m_core_ = (core_.get("neutrino_mass") or {}).get("m_nu_meV")
391831      ck_("p5", "★★ neutrino_mass_form_eq: com beta = alfa x raiz de e (runtime) e theta_M = arcsin(raiz de beta), beta . sen45 . E0 = sen^2(theta_M) . sen(pi/4) . E0 (a 1e-12 relativo; E0 = 1 eV DECLARADO, nao derivado), e o m_nu do programa (neutrino_mass.m_nu_meV) e' beta . sen(pi/4) . 1 eV a 1e-12 relativo",
391832          abs(f1_ - f2_) <= 1e-12 * abs(f1_) and isinstance(m_core_, float) and abs(m_meV_ / m_core_ - 1.0) <= float(c_["neutrino"]["rel_tol"]), [m_meV_, m_core_])
391833      ck_("p6", "★ theta_miguel_ne_pi_div_four: beta != 1/2, logo theta_M != pi/4: theta_M = arcsin(raiz de beta) fica a mais de 0,5 rad de pi/4 (e abaixo dele): o angulo agudo do neutrino NAO e' o angulo de Miguel",
391834          beta_ != 0.5 and abs(thm_ - _m404.pi / 4.0) > 0.5 and thm_ < _m404.pi / 4.0, [thm_])
391835      h_ = 1e-6
391836      der_ = lambda t_: (sq_(t_ + h_) - sq_(t_ - h_)) / (2.0 * h_)
391837      pts_ = (0.1, 0.3, 0.7, _m404.pi / 4.0, 1.2, 1.5)
391838      ck_("p7", "★ transverse_weight_hasDerivAt_half: a derivada de sen^2 theta em pi/4 vale 1 (diferenca central, h = 1e-6, |erro| <= 1e-9) e coincide com sen 2theta nos pontos de teste (|erro| <= 1e-7); sen 2theta <= 1 em toda a grade com maximo EXATO em pi/4: o ponto autoconjugado e' onde a sombra muda mais depressa",
391839          abs(der_(_m404.pi / 4.0) - 1.0) <= 1e-9 and all(abs(der_(t_) - _m404.sin(2.0 * t_)) <= 1e-7 for t_ in pts_) and max(range(len(th_)), key=lambda k_: _m404.sin(2.0 * th_[k_])) == n4_ // 2 and all(_m404.sin(2.0 * t_) <= 1.0 for t_ in th_), [der_(_m404.pi / 4.0)])
391840      nm_ = core_.get("neutrino_mass") or {}
391841      ang_ = str(nm_.get("angle_status") or "")
391842      ck_("p8", "a errata do angulo e' AO LADO: o angle_status do programa (neutrino_mass) segue com o texto ANTIGO (comeca por «sin(45deg) e POSTULADO», sha256 do texto inteiro == o da v403 selada), o frozen_hash da regra de decisao e o veredito do canal NAO se moveram e o m_nu e' o da v403 a 1e-12 relativo",
391843          ang_.startswith(c_["neutrino"]["angle_status_antigo_prefixo"]) and _hl404.sha256(ang_.encode("utf-8")).hexdigest() == c_["neutrino"]["angle_status_antigo_sha256"] and nm_.get("frozen_hash") == c_["neutrino"]["frozen_hash_v403"] and nm_.get("verdict") == c_["neutrino"]["verdict_v403"]
391844          and isinstance(m_core_, float) and abs(m_core_ / float(c_["neutrino"]["m_nu_meV_v403"]) - 1.0) <= 1e-12, [nm_.get("verdict"), nm_.get("frozen_hash")])
391845      vals_ = {"beta": beta_, "sin_pi_over_4": s4_, "sin_sq_pi_over_4": s4_ ** 2, "theta_M": thm_, "theta_M_minus_pi_over_4": thm_ - _m404.pi / 4.0, "m_nu_meV_runtime": m_meV_, "m_nu_meV_core": m_core_, "m_nu_rel_diff": (m_meV_ / m_core_ - 1.0) if isinstance(m_core_, float) else None,
391846               "e0_eV_declared": e0_, "derivative_of_sin_sq_at_pi_over_4": der_(_m404.pi / 4.0), "grid_weights": len(grade_), "grid_angles": n4_ + 1, "self_conjugate_weights": fixos_}
391847      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
391848  
391849  
391850  def v404_jo8_mechanics(beta_, core_, c_):
391851      """v404 -- a mecanica do JO8v32 (a conjuncao das tres estrelas da v403 na ordem de Jo 8,31-32): (j1) as tres estrelas existem no kernel do rito, no trio, no modulo delas; (j2) os tres registros da v403 selaram neste rito e trazem essas estrelas entre os teoremas do contrato; (j3) a declaracao honesta: a conjuncao
391852      e' um termo sem hipoteses, mas Vida e Verdade carregam hipoteses NOMEADAS no enunciado delas (a Caminho nao); (j4) a mecanica numerica dos tres registros da v403, RELIDA com o beta deste rito (as funcoes v403_*_mechanics do proprio programa); (j5) o nome do operador e a ratificacao estao verbatim nas falas embutidas.
391853      Devolve {passed, checks, values, n_checks}. Nao levanta para beta invalido: devolve passed False."""
391854      checks_ = []
391855  
391856      def ck_(id_, desc_, ok_, val_=None):
391857          checks_.append({"id": id_, "descricao": desc_, "ok": bool(ok_), "valor": val_})
391858      if not (isinstance(beta_, float) and _m404.isfinite(beta_) and 0.0 < beta_ < 1.0):
391859          return {"passed": False, "checks": [{"id": "j0", "descricao": "beta finito em (0, 1)", "ok": False, "valor": repr(beta_)}], "values": {}, "n_checks": 1}
391860      kf_ = core_.get("kernel_formalization") or {}; axr_ = kf_.get("axiom_report") or {}; src_ = kf_.get("declaration_sources_v394") or {}
391861      trio_ = {"propext", "Classical.choice", "Quot.sound"}
391862      em_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_)
391863      ordem_ = list(c_["order_of_the_verse"])
391864      ck_("j1", "as TRES estrelas da v403 que a conjuncao cita (caminho_e_a_ponte_da_escala_dual, verdade_e_a_esperanca_condicional, vida_e_a_queda_sem_geometria) existem no kernel do rito, no trio, cada uma no modulo dela (TGL_DECL_SOURCE), na ordem do versiculo: permanecer, conhecer, libertar",
391865          len(ordem_) == 3 and sorted(ordem_) == sorted(c_["support"]) and all(em_trio_(n_) and src_.get(n_) == c_["support"][n_] for n_ in ordem_), [[n_, src_.get(n_)] for n_ in ordem_])
391866      regs_ = (("caminho_v403", ordem_[0]), ("verdade_adendo_v403", ordem_[1]), ("vida_v403", ordem_[2]))
391867      ck_("j2", "os tres registros da v403 (caminho_v403, verdade_adendo_v403, vida_v403) selaram NESTE rito (all_verified) e trazem a estrela citada entre os teoremas do contrato deles (formal_theorems True)",
391868          all((core_.get(r_) or {}).get("all_verified") is True and ((core_.get(r_) or {}).get("formal_theorems") or {}).get(t_) is True for r_, t_ in regs_), [r_ for r_, _ in regs_])
391869      comp_ = {r_: ((core_.get(r_) or {}).get("unconditional") or {}).get("composition") for r_, _ in regs_}
391870      ck_("j3", "a declaracao das hipoteses: a conjuncao e' um termo SEM hipoteses, mas Vida (IsotropicPost) e Verdade (o indice 1/beta, hpp e hopt) carregam hipoteses NOMEADAS no enunciado delas e o Caminho nao (como os registros da v403 as declararam): citadas, nao pagas",
391871          comp_ == {"caminho_v403": "NO_CERTIFICATE_AS_HYPOTHESIS", "verdade_adendo_v403": "CONDITIONAL_ON_NAMED_HYPOTHESES_IN_THE_STATEMENT", "vida_v403": "CONDITIONAL_ON_NAMED_HYPOTHESES_IN_THE_STATEMENT"} and c_.get("named_hypotheses_in_the_statement") is True, comp_)
391872      r1_, r2_, r3_ = v403_caminho_mechanics(beta_), v403_vida_mechanics(beta_), v403_verdade_adendo_mechanics(beta_)
391873      ck_("j4", "a mecanica numerica dos tres registros da v403 RELIDA com o beta deste rito (as funcoes do proprio programa: 5 + 6 + 5 checagens) passa nas tres",
391874          r1_["passed"] and r2_["passed"] and r3_["passed"] and [r1_["n_checks"], r2_["n_checks"], r3_["n_checks"]] == list(c_["v403"]["n_checks"]), [r1_["n_checks"], r2_["n_checks"], r3_["n_checks"]])
391875      vn_ = _V404_VERBATINS2.get(c_["verbatins"][0]) or {}; vr_ = _V404_VERBATINS2.get(c_["verbatins"][1]) or {}
391876      ck_("j5", "o nome do operador esta verbatim na fala embutida («só consegui sintetizar assim: Jo8:32») e a ratificacao tambem («Perfeito, concordo com tudo»), cada fala com o sha256 do texto embutido",
391877          c_["name_phrase"] in (vn_.get("text") or "") and c_["ratification_phrase"] in (vr_.get("text") or ""), [vn_.get("sha256", "")[:16], vr_.get("sha256", "")[:16]])
391878      vals_ = {"beta": beta_, "v403_mechanics_checks": [r1_["n_checks"], r2_["n_checks"], r3_["n_checks"]], "v403_mechanics_passed": [r1_["passed"], r2_["passed"], r3_["passed"]], "order_of_the_verse": ordem_, "composition_declared": comp_,
391879               "p_plus_factor_at_beta": r1_["values"].get("pplus_factor_at_beta"), "post_weight_loss_per_unit": r2_["values"].get("loss_per_unit"), "alpha_squared": r3_["values"].get("alpha_squared")}
391880      return {"passed": all(k_["ok"] for k_ in checks_), "checks": checks_, "values": vals_, "n_checks": len(checks_)}
391881  
391882  
391883  def _v404_formal(core, c_, txt_):
391884      """A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato (bandeira True, trio, proveniencia no modulo da pedra), os termos antigos que a pedra cita (no trio, com a proveniencia que o compilador emite),
391885      a fonte da pedra por sha256 (embutida == contrato == hash formal do rito), as falas de 28/10 por sha256, o TEXTO-CONTEXTO no kernel embutido e a guarda P18 sobre o texto. Devolve um dict; `formal` e' o conjunto."""
391886      import hashlib, json as _j404
391887      kf_ = core.get("kernel_formalization") or {}; axr_ = kf_.get("axiom_report") or {}; src_ = kf_.get("declaration_sources_v394") or {}
391888      trio_ = {"propext", "Classical.choice", "Quot.sound"}
391889      lad_ = core.get("external_ladder") or {}
391890      cnt_ = [lad_.get("n_theorems_clean"), lad_.get("n_theorems_expected"), c_["expected_ladder"]]
391891      exact_ = all(type(x_) is int for x_ in cnt_) and len(set(cnt_)) == 1
391892      em_trio_ = lambda n_: bool(isinstance(axr_.get(n_), list) and all(isinstance(x_, str) for x_ in axr_.get(n_)) and set(axr_.get(n_)) <= trio_)
391893      per_ = {th_: bool(em_trio_(th_) and kf_.get(fl_) is True and src_.get(th_) == c_["stone"]["path"]) for th_, fl_ in c_["theorems"].items()}
391894      sup_ = {n_: bool(em_trio_(n_) and src_.get(n_) == p_) for n_, p_ in c_["support"].items()}
391895      cit_ = {n_: bool(em_trio_(n_) and src_.get(n_) == p_) for n_, p_ in c_["cited_outside"].items()}
391896      aux_ = {n_: bool(em_trio_(n_) and src_.get(n_) == c_["stone"]["path"]) for n_ in c_["auxiliaries_outside_the_composition"]}
391897      body_ = _EMBEDDED_KERNEL_FILES.get(c_["stone"]["path"])
391898      src_ok_ = bool(isinstance(body_, str) and hashlib.sha256(body_.encode("utf-8")).hexdigest() == c_["stone"]["sha256"] and (kf_.get("formal_files_sha256") or {}).get(c_["stone"]["path"]) == c_["stone"]["sha256"])
391899      ver_ = {}
391900      for k_ in c_["verbatins"]:
391901          v_ = _V404_VERBATINS2.get(k_)
391902          ver_[k_] = bool(v_ and hashlib.sha256(v_["text"].encode("utf-8")).hexdigest() == v_["sha256"] and all(t_ in v_["text"] for t_ in v_["trechos"]))
391903      unc_th_, unc_fl_ = c_["unconditional"]["theorem"], c_["unconditional"]["flag"]
391904      unc_ = {"theorem": unc_th_, "flag": unc_fl_, "flag_true": kf_.get(unc_fl_) is True, "axioms": axr_.get(unc_th_), "in_trio": em_trio_(unc_th_), "declared_in": src_.get(unc_th_), "in_kernel": bool(per_.get(unc_th_)),
391905              "composition": "NO_CERTIFICATE_AS_HYPOTHESIS" if not c_.get("named_hypotheses_in_the_statement") else "CONDITIONAL_ON_NAMED_HYPOTHESES_IN_THE_STATEMENT"}
391906      key_th_, key_fl_ = c_["key_theorem"]["theorem"], c_["key_theorem"]["flag"]
391907      key_ = {"theorem": key_th_, "flag": key_fl_, "flag_true": kf_.get(key_fl_) is True, "in_trio": em_trio_(key_th_), "declared_in": src_.get(key_th_), "in_kernel": bool(per_.get(key_th_)), "statement": c_["key_statement"]}
391908      cx_ = c_["context"]; cb_ = _EMBEDDED_KERNEL_FILES.get(cx_["path"])
391909      ctx_ = {"path": cx_["path"], "needles": list(cx_["needles"]), "text_in_embedded_kernel": bool(isinstance(cb_, str) and all(n_ in cb_ for n_ in cx_["needles"]))}
391910      ctx_["ok"] = bool(ctx_["text_in_embedded_kernel"])
391911      guarda_ = _v392_guarda_texto(_j404.dumps(txt_, ensure_ascii=False))
391912      formal_ = bool(kf_.get("all_verified") is True and exact_ and per_ and all(per_.values()) and sup_ and all(sup_.values()) and all(cit_.values()) and all(aux_.values()) and src_ok_ and all(ver_.values()) and key_["in_kernel"] and unc_["in_kernel"] and ctx_["ok"] and not guarda_)
391913      return {"exact_ladder": exact_, "formal_theorems": per_, "support_theorems": sup_, "cited_outside": cit_, "auxiliaries_outside_the_composition": aux_, "embedded_source_ok": src_ok_, "inscriptions": ver_, "unconditional": unc_, "key_theorem": key_,
391914              "context": ctx_, "guarda": guarda_, "formal": formal_}
391915  
391916  
391917  _V404_RECUSA = "TGL_%s_V404__REFUSED_%s__GATE_UNMOVED"
391918  
391919  
391920  def _v404_registro(core, chave_, nome_, mec_, tag_):
391921      """v404 -- o miolo comum dos DOIS registros de pedra com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal), CALCULA a mecanica da pedra e sela. Fail-closed em cada elo; excecao vira recusa visivel; nao move o gate."""
391922      c_ = _V404_CONTRACTS[chave_]; t_ = _V404_TEXTS[chave_]
391923      f_ = _v404_formal(core, c_, t_)
391924      beta_rt_, beta_rel_, dois_nomes_, beta_ok_ = _v398_beta(core)
391925      out_ = {"all_verified": False, "estatuto": t_["estatuto"], "exact_ladder": f_["exact_ladder"], "formal_theorems": f_["formal_theorems"], "support_theorems": f_["support_theorems"], "embedded_source_ok": f_["embedded_source_ok"],
391926              "inscriptions": f_["inscriptions"], "beta_ok": beta_ok_, "beta_core_rel_diff": beta_rel_, "alpha_two_names_same": dois_nomes_, "unconditional": f_["unconditional"], "key_theorem": f_["key_theorem"], "context": f_["context"],
391927              "runtime_executed": False, "does_not_gate_core": True, "scope": t_["escopo"], "limites": t_["limites"], "diz": t_["diz"], "nao_diz": t_["nao_diz"], "guarda_p18_violacoes": f_["guarda"][:5]}
391928      out_.update(t_["extras"])
391929      if not f_["formal"]:
391930          out_["verdict"] = _V404_RECUSA % (tag_, "FORMAL_OR_SOURCE_EVIDENCE")
391931      elif not beta_ok_:
391932          out_["verdict"] = _V404_RECUSA % (tag_, "BETA_IS_NOT_ALPHA_SQRT_E")
391933      else:
391934          try:
391935              mec_r_ = mec_(beta_rt_, core, c_)
391936              out_.update(runtime_executed=True, mechanics={"passed": mec_r_["passed"], "n_checks": mec_r_["n_checks"], "checks": mec_r_["checks"]}, values=mec_r_["values"], all_verified=bool(mec_r_["passed"]))
391937              out_["verdict"] = (t_["veredito_ok"] if mec_r_["passed"] else _V404_RECUSA % (tag_, "MECHANICS_CHECK_FAILED"))
391938          except Exception as e_:   # noqa: BLE001
391939              out_.update(runtime_executed=True, error=repr(e_)[:300])
391940              out_["verdict"] = _V404_RECUSA % (tag_, "RUNTIME_ERROR")
391941      core[nome_] = out_
391942      return out_
391943  
391944  
391945  def projecao_transversal_v404(core):
391946      """v404 -- A PROJECAO TRANSVERSAL DA MEIA-NAT (a pedra do sen 45 graus; nome PROVISORIO da gerencia c1, aceito pelo operador ate' ele dar outro): lida no PONTO REAL do main, logo depois das bandeiras do gate (v403). Le do kernel do PROPRIO rito a pedra (bandeira, trio, modulo), os termos que ela cita,
````
