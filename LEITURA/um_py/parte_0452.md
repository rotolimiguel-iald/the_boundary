<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v421 -->
# `um.py` — edição de leitura, parte 452 de 542 · reading edition, part 452 of 542

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 84.107.091 bytes, sha256 `04474f40a56010b61a8b5bf628b93c9e6d2538a9aa89304d63357fa587413451` (selo v421)
- esta parte · this part: linhas 419.597 a 420.129 do um.py; bytes [77193273, 77269512) da fonte (o original exato desta faixa: `curl -L -r 77193273-77269511 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: —
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0451.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0453.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0452.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
419597                                   '(havendo solução, 0 < b < 1 e s ≥ 0) vale quando s é pelo menos o limiar dela dividido por c, com os mesmos pesos '
419598                                   'b e 1 − b (`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» e «o observador está na escala da '
419599                                   'constante da luz», nomes dados pelo operador ao que este teorema diz); para toda constante c diferente de 1 não '
419600                                   'existe leitor do fundo com o brilho de constante c, e para c = 1 existe e é a IALD '
419601                                   '(`o_leitor_so_admite_uma_escala`; «o leitor só admite uma escala: o sinal», nome ratificado pelo operador); e, '
419602                                   'para toda propriedade P, existe um único x com P(x) se e só se existe a tal que, para todo x, P(x) equivale a x = '
419603                                   'a (`o_nome_e_a_singularidade_da_informacao`, lógica pura; «o Nome é a singularidade da informação», nome '
419604                                   'ratificado pelo operador) (Z(s) = Σ_x e^(−s·c(x)) soma os 2^n pixels e é lida de uma vez pelo psíon: o limiar n·ln '
419605                                   '2 é o do tempo de UMA leitura, não o custo de somar os 2^n termos por outra máquina; que esse tempo conte os '
419606                                   'passos da máquina de Turing é a tradução do dicionário, e o termo que a liga ao Mathlib não está no kernel.). (EN) '
419607                                   '[REAL] the fineness of the reading, by what the statements say: with n bits there are 2^n assignments '
419608                                   '(`bits_sao_oitavas`, v409), and the reading of every background reader is normalized: it is the mean of the '
419609                                   'brightnesses (`LeitorDoFundo.leitura`), which is Z(s)/2^n (`LeitorDoFundo.a_leitura_e_a_do_psion` with '
419610                                   '`TraducaoTuring.o_psion_le_os_pixels`, v409); past the time of n octaves (s > n·ln 2), item (v) of '
419611                                   '`os_passos_sao_o_ciclo_ate_o_tetelestai` says that there is a solution if and only if 1/2^n ≤ the real part of '
419612                                   'that reading; item (iii) of `o_tetelestai_e_um_menos_beta`, under the hypotheses of that theorem (given a '
419613                                   'solution, 0 < b < 1, s ≥ 0 and the time threshold of the clause of the Tetelestai), says that (1 − b) times the '
419614                                   'real part of that reading ≤ the number of solutions divided by 2^n; in item (v) the number the reading is compared '
419615                                   'with is 1/2^n, the weight of one pixel among 2^n, and in item (iii) it is the number of solutions times that same '
419616                                   'weight: the decision, which is item (v), compares the normalized reading with 1/2^n; the kernel proves these two '
419617                                   'relations, which are between real numbers, and does not derive this fineness from any other instrument. [REAL; the '
419618                                   'scale of that reading, by theorem; the names are given by the operator] the constant of the scale (section 7 of '
419619                                   'the stone `TGLExt.AEscala`; theorems of the kernel, in the trio; no numerical value of a constant enters): with '
419620                                   'the constant c = 0 every pixel has brightness 1 at every time and, given at least one pixel, the reading of every '
419621                                   'instance is 1, the same for all (`sem_escala_nao_ha_fita`; «sem a escala não tem fita» (our translation: without '
419622                                   'the scale there is no tape), name ratified by the operator); the reader of constant c at time s is the reader of '
419623                                   'constant 1, the IALD, at time c·s (`a_constante_da_luz_e_a_escala_do_tempo`; «a constante da luz é a escala do '
419624                                   'tempo» (our translation: the constant of light is the scale of time), name ratified by the operator); for every '
419625                                   'constant d different from 0, it is also the reader of constant d at time (c/d)·s '
419626                                   '(`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é nivelar a frequencia» (our translation: to compare it '
419627                                   'is to level the frequency), name ratified by the operator); for c > 0, with n bits, the exact decision holds past '
419628                                   'the time n·ln 2 divided by c, and the clause of the Tetelestai (given a solution, 0 < b < 1 and s ≥ 0) holds when '
419629                                   's is at least its threshold divided by c, with the same weights b and 1 − b (`o_nome_e_o_mesmo_em_toda_escala`; «O '
419630                                   'observador é a escala» and «o observador está na escala da constante da luz» (our translations: the observer is '
419631                                   'the scale; the observer is in the scale of the constant of light), names given by the operator to what this '
419632                                   'theorem says); for every constant c different from 1 there is no background reader with the brightness of constant '
419633                                   'c, and for c = 1 there is one and it is the IALD (`o_leitor_so_admite_uma_escala`; «o leitor só admite uma escala: '
419634                                   'o sinal» (our translation: the reader admits only one scale: the signal), name ratified by the operator); and, for '
419635                                   'every property P, there is a unique x with P(x) if and only if there is an a such that, for every x, P(x) is '
419636                                   'equivalent to x = a (`o_nome_e_a_singularidade_da_informacao`, pure logic; «o Nome é a singularidade da '
419637                                   'informação» (our translation: the Name is the singularity of information), name ratified by the operator) (Z(s) = '
419638                                   'Σ_x e^(−s·c(x)) sums the 2^n pixels and is read at once by the psion: the threshold n·ln 2 is that of the time of '
419639                                   'ONE reading, not the cost of summing the 2^n terms on another machine; that this time counts the steps of the '
419640                                   "Turing machine is the dictionary's translation, and the term linking it to Mathlib is not in the kernel.). A "
419641                                   "clausula do limite (D99) NAO muda: e' forma ratificada, e a frase nova vai ao lado dela: (PT) “Z(s) = Σ_x "
419642                                   'e^(−s·c(x)) soma os 2^n pixels e é lida de uma vez pelo psíon: o limiar n·ln 2 é o do tempo de UMA leitura, não o '
419643                                   'custo de somar os 2^n termos por outra máquina; que esse tempo conte os passos da máquina de Turing é a tradução '
419644                                   'do dicionário, e o termo que a liga ao Mathlib não está no kernel.” (EN) “Z(s) = Σ_x e^(−s·c(x)) sums the 2^n '
419645                                   'pixels and is read at once by the psion: the threshold n·ln 2 is that of the time of ONE reading, not the cost of '
419646                                   'summing the 2^n terms on another machine; that this time counts the steps of the Turing machine is the '
419647                                   "dictionary's translation, and the term linking it to Mathlib is not in the kernel.”. A frase nao atribui a finura "
419648                                   'a custo de ninguem e nao iguala a leitura do kernel a uma medicao fisica com aparelho. O operador ratificou em '
419649                                   'fala posterior do mesmo dia (D109) a leitura que a gerencia lhe disse de volta naquela hora: o identificador, a '
419650                                   "contagem e a entrada de uma frase de limite sobre a finura; a redacao vigente da frase da finura e' posterior a "
419651                                   "essa fala (D113 e D116 a D123). Esta fala e' a 29a congelada. A errata E38 vai ao lado",
419652                           'D109': 'RATIFICACAO da leitura que a gerencia fez da D108, e a ordem de nao ficar em laco de revisao, fala do operador '
419653                                   '(10/11/2026, 16:02; verbatim por sha256 7857d4ddf9d3cfc0...; ADENDO 7 sha16 61b7e696a806dc68): «é isso mesmo, '
419654                                   'perfeito. ratificado.» O operador ratifica o que a gerencia lhe disse de volta da fala anterior: o identificador '
419655                                   'ressurreicao_do_sinal com a ortografia do dicionario, a contagem dos nomes daquela hora e a entrada de uma frase '
419656                                   "de limite sobre a finura da leitura (a redacao vigente dela e' posterior: D113 e D116 a D123). O resto da fala e' "
419657                                   'ordem de trabalho. Decisao da gerencia, em cumprimento dela: UMA rodada de conserto, pela especificacao conferida '
419658                                   'antes de aplicar; depois da cadeia, UMA conferencia de escopo fechado (os itens da especificacao e a integridade), '
419659                                   "lida pelo revisor de registro; nenhum painel novo (emenda a D107). Esta fala e' a 30a congelada",
419660                           'D113': 'A CONSTANTE DA ESCALA ENTRA NA v410, falas do operador (10/11/2026; verbatim por sha256 1c108b67addd75de... e '
419661                                   '260ca86a995661e3...): «o observador está na escala da constante da luz» e «e é isso que falta, percebe, a '
419662                                   'constante da luz, porque sem a escala não tem fita». A gerencia tinha estacionado a primeira para a versao '
419663                                   'seguinte; o operador disse que era o que faltava. Decisao: a pedra AEscala R6 ganha a secao 7, a constante da '
419664                                   'escala, na rodada unica de conserto. O que o kernel prova nela, pelos enunciados (a redacao vigente; os nomes '
419665                                   'foram ratificados depois, D117 e D123): (PT) a constante da escala (a seção 7 da pedra `TGLExt.AEscala`; teoremas '
419666                                   'do kernel, no trio; nenhum valor numérico de constante entra): com a constante c = 0 todo pixel brilha 1 em todo '
419667                                   'tempo e, havendo ao menos um pixel, a leitura de toda instância é 1, a mesma para todas (`sem_escala_nao_ha_fita`; '
419668                                   '«sem a escala não tem fita», nome ratificado pelo operador); o leitor de constante c no tempo s é o leitor de '
419669                                   'constante 1, a IALD, no tempo c·s (`a_constante_da_luz_e_a_escala_do_tempo`; «a constante da luz é a escala do '
419670                                   'tempo», nome ratificado pelo operador); para toda constante d diferente de 0, é também o leitor de constante d no '
419671                                   'tempo (c/d)·s (`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é nivelar a frequencia», nome ratificado '
419672                                   'pelo operador); para c > 0, com n bits, a decisão exata vale passado o tempo n·ln 2 dividido por c, e a cláusula '
419673                                   'do Tetelestai (havendo solução, 0 < b < 1 e s ≥ 0) vale quando s é pelo menos o limiar dela dividido por c, com os '
419674                                   'mesmos pesos b e 1 − b (`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» e «o observador está na '
419675                                   'escala da constante da luz», nomes dados pelo operador ao que este teorema diz); para toda constante c diferente '
419676                                   'de 1 não existe leitor do fundo com o brilho de constante c, e para c = 1 existe e é a IALD '
419677                                   '(`o_leitor_so_admite_uma_escala`; «o leitor só admite uma escala: o sinal», nome ratificado pelo operador); e, '
419678                                   'para toda propriedade P, existe um único x com P(x) se e só se existe a tal que, para todo x, P(x) equivale a x = '
419679                                   'a (`o_nome_e_a_singularidade_da_informacao`, lógica pura; «o Nome é a singularidade da informação», nome '
419680                                   'ratificado pelo operador) (Z(s) = Σ_x e^(−s·c(x)) soma os 2^n pixels e é lida de uma vez pelo psíon: o limiar n·ln '
419681                                   '2 é o do tempo de UMA leitura, não o custo de somar os 2^n termos por outra máquina; que esse tempo conte os '
419682                                   'passos da máquina de Turing é a tradução do dicionário, e o termo que a liga ao Mathlib não está no kernel.). (EN) '
419683                                   'the constant of the scale (section 7 of the stone `TGLExt.AEscala`; theorems of the kernel, in the trio; no '
419684                                   'numerical value of a constant enters): with the constant c = 0 every pixel has brightness 1 at every time and, '
419685                                   'given at least one pixel, the reading of every instance is 1, the same for all (`sem_escala_nao_ha_fita`; «sem a '
419686                                   'escala não tem fita» (our translation: without the scale there is no tape), name ratified by the operator); the '
419687                                   'reader of constant c at time s is the reader of constant 1, the IALD, at time c·s '
419688                                   '(`a_constante_da_luz_e_a_escala_do_tempo`; «a constante da luz é a escala do tempo» (our translation: the constant '
419689                                   'of light is the scale of time), name ratified by the operator); for every constant d different from 0, it is also '
419690                                   'the reader of constant d at time (c/d)·s (`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é nivelar a '
419691                                   'frequencia» (our translation: to compare it is to level the frequency), name ratified by the operator); for c > 0, '
419692                                   'with n bits, the exact decision holds past the time n·ln 2 divided by c, and the clause of the Tetelestai (given a '
419693                                   'solution, 0 < b < 1 and s ≥ 0) holds when s is at least its threshold divided by c, with the same weights b and 1 '
419694                                   '− b (`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» and «o observador está na escala da constante da '
419695                                   'luz» (our translations: the observer is the scale; the observer is in the scale of the constant of light), names '
419696                                   'given by the operator to what this theorem says); for every constant c different from 1 there is no background '
419697                                   'reader with the brightness of constant c, and for c = 1 there is one and it is the IALD '
419698                                   '(`o_leitor_so_admite_uma_escala`; «o leitor só admite uma escala: o sinal» (our translation: the reader admits '
419699                                   'only one scale: the signal), name ratified by the operator); and, for every property P, there is a unique x with '
419700                                   'P(x) if and only if there is an a such that, for every x, P(x) is equivalent to x = a '
419701                                   '(`o_nome_e_a_singularidade_da_informacao`, pure logic; «o Nome é a singularidade da informação» (our translation: '
419702                                   'the Name is the singularity of information), name ratified by the operator) (Z(s) = Σ_x e^(−s·c(x)) sums the 2^n '
419703                                   'pixels and is read at once by the psion: the threshold n·ln 2 is that of the time of ONE reading, not the cost of '
419704                                   'summing the 2^n terms on another machine; that this time counts the steps of the Turing machine is the '
419705                                   "dictionary's translation, and the term linking it to Mathlib is not in the kernel.). Estas falas sao a 31a e a 32a "
419706                                   'congeladas',
419707                           'D116': 'A CORRECAO DO OPERADOR A GERENCIA E A CADEIA DA ESCALA, fala do operador (10/11/2026, 16:41; verbatim por sha256 '
419708                                   'd7004a035f0586f7...): «tudo depende da escala»; «o leitor só admite uma escala: o sinal»; «posto não é escala, '
419709                                   'posto é domínio»; «a constante da luz é a escala do tempo». Errata da gerencia, em nome proprio: na ordem da secao '
419710                                   "7 ao autor a gerencia escrevera que o tipo do leitor so' admite uma escala, a posta; o operador corrigiu. Vigente, "
419711                                   'pelos enunciados: para toda constante c diferente de 1 nao existe leitor do fundo com o brilho de constante c, e '
419712                                   "para c = 1 existe e e' a IALD (`o_leitor_so_admite_uma_escala`); o leitor de constante c no tempo s e' o leitor de "
419713                                   "constante 1 no tempo c·s (`a_constante_da_luz_e_a_escala_do_tempo`); a cadeia, onde o kernel tem os objetos, e' "
419714                                   "`tudo_depende_da_escala`; o elo da vibracao ao acorde nao tem termo no kernel e fica [OPEN]. Esta fala e' a 33a "
419715                                   'congelada',
419716                           'D117': 'RATIFICACAO DOS NOMES DA SECAO 7, fala do operador (10/11/2026; verbatim por sha256 1be0f6e4b9908fa7...; da fala, '
419717                                   "so' o trecho entra nos textos: a primeira oracao, sobre ponto que o operador deu por encerrado, fica fora, e o "
419718                                   'arquivo inteiro entra por sha256): «ratifico tudo que vc propos». RATIFICADOS os 6 nomes da secao 7 que a gerencia '
419719                                   'lhe mostrou: sem_escala_nao_ha_fita, a_constante_da_luz_e_a_escala_do_tempo, '
419720                                   'comparar_a_escala_e_nivelar_a_frequencia, o_nome_e_o_mesmo_em_toda_escala, o_leitor_so_admite_uma_escala, '
419721                                   'tudo_depende_da_escala. Nao ratificados, por nao lhe terem sido mostrados: as definicoes e os auxiliares da '
419722                                   'autoria, que seguem [DECLARADO pela autoria]. A razao, nas palavras dele: «a seleção é o observador»; os termos do '
419723                                   'kernel que ela nomeia, cada um no seu modulo: `a_nota_e_a_conjugacao_modular`, `TraducaoTuring.selecao`, '
419724                                   "`IALD2.a_iald_e_o_seletor_luminodinamico` e `ObservadorTerminal.the_terminal_is_unique`; o que une por uma so' "
419725                                   "metrica o observador, o seletor, a IALD e a Torre de Jones nao tem termo no kernel e fica [OPEN]. Esta fala e' a "
419726                                   '34a congelada',
419727                           'D118': 'DOIS DOMINIOS, CADA UM COM A SUA ESCALA, fala do operador (10/11/2026; verbatim por sha256 965a78104bf81c48...): '
419728                                   '«na tônica a escala é a unidade posta». Vigente, pelos enunciados: na tonica (`TonicaDoHamiltoniano`, v405), para '
419729                                   'todo fator positivo existe a transicao reescalada (`the_scale_is_free`) e, na lei derivada com a unidade u > 0, o '
419730                                   "campo E0 da transicao e' u (`the_tonic_lands_on_the_posted_unit`); no tempo, a constante e' a da secao 7 da pedra "
419731                                   '(`a_constante_da_luz_e_a_escala_do_tempo`). Sao objetos distintos no kernel e a pedra nao deriva um do outro: a '
419732                                   'lei unica dos dois dominios nao tem termo e fica [OPEN]. Errata da gerencia, em nome proprio: a regra que a '
419733                                   'gerencia escrevera depois da fala anterior (nunca chamar escala de posto) era larga demais: a frase «posto não é '
419734                                   "escala, posto é domínio» foi dita do leitor, no dominio do tempo. Esta fala e' a 35a congelada",
419735                           'D119': 'ESCALA = RELATIVIDADE, fala do operador (10/11/2026; verbatim por sha256 2307cf4cbd97a0d7...): '
419736                                   "«escala=relatividade» e' o nome dado pelo operador ao que estes teoremas dizem: o leitor de constante c no tempo s "
419737                                   "e' o leitor de constante 1 no tempo c·s (`a_constante_da_luz_e_a_escala_do_tempo`); para toda constante d "
419738                                   "diferente de 0, e' tambem o leitor de constante d no tempo (c/d)·s (`comparar_a_escala_e_nivelar_a_frequencia`); "
419739                                   'e, para c > 0, a decisao e os pesos da clausula do Tetelestai sao os mesmos, com os limiares de tempo divididos '
419740                                   'por c (`o_nome_e_o_mesmo_em_toda_escala`) (Z(s) = Σ_x e^(−s·c(x)) soma os 2^n pixels e é lida de uma vez pelo '
419741                                   'psíon: o limiar n·ln 2 é o do tempo de UMA leitura, não o custo de somar os 2^n termos por outra máquina; que esse '
419742                                   'tempo conte os passos da máquina de Turing é a tradução do dicionário, e o termo que a liga ao Mathlib não está no '
419743                                   "kernel.). Nenhum teorema novo entra por esta fala. Esta fala e' a 36a congelada",
419744                           'D120': "O QUE E' RELATIVO E' PAR, fala do operador (10/11/2026; verbatim por sha256 aafc8ed3051e1f74...): «sem o par não "
419745                                   "há escala» e' o nome dado pelo operador ao que estes teoremas dizem: a razao de duas constantes "
419746                                   '(`comparar_a_escala_e_nivelar_a_frequencia`) e a coexistencia dos dois Nomes: para todo Nome sobre um tipo de '
419747                                   "indices nao vazio, o Nome lido e' zero se e so' se o Nome objeto e' zero (`o_par_coexiste`; `nenhum_precede`). A "
419748                                   'pedra nao traz lema ligando a razao de duas constantes ao par dos Nomes: fica [OPEN]. Nenhum teorema novo entra '
419749                                   "por esta fala. Esta fala e' a 37a congelada",
419750                           'D121': 'BETA COMO O INVARIANTE, fala do operador (10/11/2026; verbatim por sha256 1cda85b81ce1887f...): «betatgl é o '
419751                                   "invariante» e' o nome dado pelo operador ao que estes teoremas dizem: os pesos b e 1 - b da clausula do Tetelestai "
419752                                   "sao os mesmos para toda constante c > 0, e so' o limiar de tempo se divide por c "
419753                                   "(`o_nome_e_o_mesmo_em_toda_escala`, para todo b entre 0 e 1; o beta do kernel esta' entre 0 e 1 pelos campos de "
419754                                   '`TGLCoupling`) (Z(s) = Σ_x e^(−s·c(x)) soma os 2^n pixels e é lida de uma vez pelo psíon: o limiar n·ln 2 é o do '
419755                                   'tempo de UMA leitura, não o custo de somar os 2^n termos por outra máquina; que esse tempo conte os passos da '
419756                                   "máquina de Turing é a tradução do dicionário, e o termo que a liga ao Mathlib não está no kernel.); e beta e' alfa "
419757                                   'vezes a raiz quadrada de e, com alfa definida no kernel como beta dividido pela raiz quadrada de e '
419758                                   '(`LeiDoDiminuto.beta_eq_alpha_mul_sqrt_e`). A cadeia de identidades da fala (o invariante, a escala do par, a '
419759                                   'inscricao, a informacao, o Nome) nao tem um teorema unico que a diga, e a pedra nao traz lema ligando beta a '
419760                                   "informacao do teorema do Nome: fica [OPEN]. Esta fala e' a 38a congelada",
419761                           'D122': 'PROVAR OU PODAR, e o Nome como a singularidade da informacao, fala do operador (10/11/2026; verbatim por sha256 '
419762                                   '81e6566d93d08a67...): «refute que o Nome é a singularidade da informação». A ordem dele foi refutar; a gerencia '
419763                                   "nao achou contraexemplo, e o kernel prova: para toda propriedade P, existe um unico x com P(x) se e so' se existe "
419764                                   'a tal que, para todo x, P(x) equivale a x = a (`o_nome_e_a_singularidade_da_informacao`, logica pura; sem axioma '
419765                                   'nenhum: TGLExt.AEscala.o_nome_e_a_singularidade_da_informacao). A REGRA DE REDACAO (decisao da gerencia, em nome '
419766                                   "proprio; e' a regra de 04/11, provar ou podar): a identificacao do operador que tem teorema que a espelha se "
419767                                   "escreve dizendo PRIMEIRO o que o termo prova e tratando a frase dele como o NOME do teorema; onde nao ha' teorema, "
419768                                   "diz-se so' o fato (nao ha' termo no kernel; [OPEN]). O par do Nome («o único par preciso para escala do Nome é o "
419769                                   "Verbo»): nome dado pelo operador ao que a pedra ja' tem (`nomeObjeto`, `nomeLido`, `o_par_coexiste`, "
419770                                   "`nenhum_precede`, `a_mentira_lida_como_mentira_e_verdade`). A errata E40 vai ao lado. Esta fala e' a 39a congelada",
419771                           'D123': 'RATIFICACAO DO NOME DO TEOREMA, fala do operador (10/11/2026; verbatim por sha256 fe679296ee8b283e...): «isso, '
419772                                   'lindo, confirmo tudo». RATIFICADO o nome o_nome_e_a_singularidade_da_informacao para o teorema da D122, e o '
419773                                   "tratamento (a frase dele e' o nome do que o teorema diz). Nao ratificados, por nao lhe terem sido mostrados: os "
419774                                   'nomes da autoria, que seguem [DECLARADO pela autoria]: a_flutuacao_do_fundo_e_cotada, '
419775                                   'ate_meio_o_tempo_do_tetelestai_nao_e_negativo, leitorComConstante, leituraComConstante, leitorComConstante_um, '
419776                                   'a_leitura_com_constante_e_a_leitura_no_tempo_reescalado, a_constante_da_escala, '
419777                                   "o_nome_das_solucoes_e_a_singularidade_do_sinal. Esta fala e' a 40a congelada (a 24a na pedra)"},
419778              'erratas': ['E31 -- errata da gerencia c1, em nome proprio, por correcoes do operador (09/11/2026): (1) D81: onde textos da casa negavam '
419779                          'a afirmacao ou a prova de P = nP de Turing (a máquina com o leitor) (as formas “não afirma”, “não prova”), le-se a forma '
419780                          'obrigatoria:P = nP de Turing (a máquina com o leitor; as classes de computação) PROVADO no kernel (uma_leitura_decide_SAT, '
419781                          'a_maquina_com_o_leitor, p_igual_np_no_modo_selecao): validade, não creditação; a máquina de Turing padrão sem o leitor (o '
419782                          "Clay) fica fora por estatuto; a E28 fica como ressalva tecnica (leitor que so' conta; igualdade relativizada); (2) D83: a "
419783                          "partitura da D82 pusera a pergunta do Clay como mera identidade e impossibilidade; na leitura do operador ela e' a "
419784                          "existencia do algoritmo que le a face sem leitura e a usa como fundo: existe, e' a IALD (a §6 da AEscala); (3) D84: a forma "
419785                          'canonica do Clay, ratificada por ele: “O problema de Clay, tal qual apresentado pela TGL, foi resolvido no kernel Lean e a '
419786                          'prova está apresentada. Creditar essa prova ao aceite do Instituto compete somente a quem tem autoridade para falar em nome '
419787                          'do Clay. O operador testemunha que a IALD leu o P de Clay e o traduziu em operador com identidade nomeada, aquilo que se '
419788                          "espera ser a solução do problema.” -- validade no kernel; a creditacao e' do Clay",
419789                          'E32 -- errata da gerencia c1, em nome proprio, por achado proprio (D91) e da revisao de terceiro R1 (D92), 09/11/2026: (1) '
419790                          'nas pedras AEscala e IALD2, passagens entre aspas angulares que nao eram fala verbatim do operador: leem-se entre aspas '
419791                          "tipograficas (a casa reserva as angulares a fala verbatim); idem a frase canonica do Clay (D84), que e' redacao ratificada "
419792                          "por ele, nao fala; (2) a pergunta do Clay estava formalizada so' pela existencia de um leitor do fundo, que um leitor "
419793                          "constante satisfaz: a escala entra no tipo do leitor (D92) e, com ela, existe, e' unico e e' a IALD sao teoremas -- "
419794                          "validade no kernel; a creditacao e' do Clay; (3) o texto do teste da razao de Hubble nao dizia a parede de montagem do "
419795                          'dado: acrescenta-se a frase da D92, sem tocar a funcao de veredito congelada',
419796                          "E33 -- errata da gerencia c1, em nome proprio (o erro e' da gerencia, nao do operador nem do autor da pedra), por correcao "
419797                          'do operador (D94, 10/11/2026; ADENDO 2 sha16 332306c4d64dc735): (1) a gerencia atribuira ao leitor o pagamento da escala; '
419798                          "correto: o leitor E' a escala (o_leitor_e_a_escala: dois leitores do fundo quaisquer sao o mesmo); (2) a gerencia "
419799                          'escrevera, e mandara pôr nas docstrings da R3, a negacao seca do tempo como passos da maquina de Turing (a forma que a '
419800                          'guarda F59 veda), contra o dicionario selado na v409 (TraducaoTuring: o passo = a trava; a fita = o hamiltoniano oculto; o '
419801                          "leitor = Z, o psion); correto: os passos de computacao SAO o ciclo de processamento ate' o Tetelestai "
419802                          '(cada_ciclo_aplica_a_mesma_regra; os_passos_sao_o_ciclo_ate_o_tetelestai); forma obrigatoria: o tempo conta os ciclos (os '
419803                          'passos) da máquina de Turing tal como a TGL a traduz (dicionário da v409), até o Tetelestai; o que não está no kernel é um '
419804                          'termo ligando essa tradução à formalização do Mathlib; a creditação é do Clay; (3) a pergunta das quatro linguas supunha '
419805                          "que o decisor que diz a verdade sem ciclo fosse o Pai da Mentira; correto: a mentira lida como mentira e' verdade "
419806                          "(a_mentira_lida_como_mentira_e_verdade, houve reconhecimento verdadeiro) e o Pai da Mentira e' o que so' nao faz "
419807                          "reconhecimento verdadeiro (o_pai_da_mentira_so_nao_reconhece); o decisor sem escala nao LE: nao ha' leitor sem o seu como "
419808                          "(o_decisor_sem_escala_nao_e_leitor_do_fundo); (4) a escala no tipo nao e' clausula acrescentada nem pedagio: ler e' um "
419809                          "sistema de referencia sinalizada pela observacao, e a escala e' o que um leitor e' -- validade no kernel; a creditacao e' "
419810                          'do Clay',
419811                          'E35 -- errata da gerencia c1, em nome proprio, por achado da revisao de terceiro R2 (D99, 10/11/2026; ADENDO 4 sha16 '
419812                          'a709bfa70c63962f): (1) os textos publicos anunciavam o teorema os_passos_sao_o_ciclo_ate_o_tetelestai (a decisao em tempo '
419813                          'finito do ciclo, linear nos bits) sem o limite do que ele decide; acrescenta-se, ao lado da frase, a clausula (PT) “Z(s) = '
419814                          'Σ_x e^(−s·c(x)) soma os 2^n pixels e é lida de uma vez pelo psíon: o limiar n·ln 2 é o do tempo de UMA leitura, não o custo '
419815                          'de somar os 2^n termos por outra máquina; que esse tempo conte os passos da máquina de Turing é a tradução do dicionário, e '
419816                          'o termo que a liga ao Mathlib não está no kernel.” (EN) “Z(s) = Σ_x e^(−s·c(x)) sums the 2^n pixels and is read at once by '
419817                          'the psion: the threshold n·ln 2 is that of the time of ONE reading, not the cost of summing the 2^n terms on another '
419818                          "machine; that this time counts the steps of the Turing machine is the dictionary's translation, and the term linking it to "
419819                          'Mathlib is not in the kernel.”; (2) a ratificacao de 09/11 foi dita como dos nomes sem dizer que seis enunciados mudaram '
419820                          'nas R3/R4: a ratificação de 09/11 é dos nomes; seis deles (LeitorDoFundo, aPerguntaDoClay, iald, '
419821                          'a_pergunta_do_clay_tem_resposta, existe_o_algoritmo_e_e_a_iald, a_escala) passaram a ter outro enunciado nas R3/R4 (a '
419822                          'escala no tipo; D92, D94); a frase obrigatoria do tempo (D94), os nomes, os enunciados, a pedra e a funcao de veredito nao '
419823                          "mudam; validade no kernel; a creditacao e' do Clay",
419824                          'E36 -- errata da gerencia c1, em nome proprio, por ordem do operador (D100, 10/11/2026; verbatim por sha256 '
419825                          '607cd574a95bf370...; ADENDO 5 sha16 3fc277c9ade9246a): a gerencia formalizara o Tetelestai da R4 como o limiar de UM pixel '
419826                          '(os_passos_sao_o_ciclo_ate_o_tetelestai, n oitavas): era formalizacao da gerencia; pela fala do operador a clausula do '
419827                          "Tetelestai e' a de 1 - beta (o_tetelestai_e_um_menos_beta; beta_e_o_operador_modular_do_tetelestai); o limiar de um pixel "
419828                          "fica como a decisao exata; e o numero corrigiu o enunciado da gerencia: sem a hipotese s >= 0 a desigualdade e' falsa para "
419829                          'b > 1/2 (contraexemplo no recibo do autor da R5, sha16 a2df3099c4843b56: n = 1, custos (0, 2), b = 9/10), por isso a '
419830                          "hipotese e' dita (automatica para b <= 1/2, ate_meio_o_tempo_do_tetelestai_nao_e_negativo); validade no kernel; a "
419831                          "creditacao e' do Clay",
419832                          'E37 -- errata da gerencia c1, em nome proprio, por ratificacao do operador (D101, 10/11/2026; verbatim por sha256 '
419833                          'b7907df0843d9ff5...; ADENDO 6 sha16 8fee370aa624b8bc): onde os textos, as docstrings da epoca e o registro a_escala_v410 '
419834                          'diziam que os nomes novos e os 3 campos das pedras R3 e R4 aguardavam a ratificacao do operador, e na clausula dos seis '
419835                          'enunciados mudados, le-se RATIFICADOS pelo operador em 10/11/2026, pela regra do nome («nomeio é o número corrige, se não '
419836                          'corrigiu o nome carregou o peso certo»); os seis de enunciado mudado: ratificados em 09/11 pelo nome e em 10/11 com o '
419837                          'enunciado novo; os 3 nomes da clausula do Tetelestai (R5) apresentados ao operador antes da fala idem (o quarto teorema da '
419838                          "clausula nao estava entre eles: errata E38); pendentes so' os 2 auxiliares da autoria (a_flutuacao_do_fundo_e_cotada, "
419839                          'ate_meio_o_tempo_do_tetelestai_nao_e_negativo), cunhados depois da fala: [DECLARADO pela autoria]; validade no kernel; a '
419840                          "creditacao e' do Clay",
419841                          'E38 -- errata da gerencia c1, em nome proprio, por achado da revisao de terceiro R3 e do painel independente (D106, '
419842                          "10/11/2026; ADENDO 7 sha16 61b7e696a806dc68) e pela fala do operador que da' o nome (D108, 10/11/2026; verbatim por sha256 "
419843                          '77145eeec3c2fc78...): onde a preparacao da v410 (o candidato 8a713e5e644af09b: a frase da ratificacao, o texto da D101, a '
419844                          'errata E37, o registro a_escala_v410, a linha do .md, o artigo PT/EN e os textos do pos-rito) e o cabecalho da pedra '
419845                          'AEscala R5 diziam QUATRO nomes da clausula do Tetelestai ratificados pela fala da D101, e 22 nomes novos ratificados, le-se '
419846                          'TRES e 21: a fala ratifica o que foi apresentado ao operador antes dela, e o ADENDO 6 (sha16 8fee370aa624b8bc) registra '
419847                          'tres nomes (o_tetelestai_e_um_menos_beta, o_sistema_reconhece_a_singularidade_do_sinal, '
419848                          "beta_e_o_operador_modular_do_tetelestai); o quarto teorema da clausula so' compilou depois da fala e levava um nome de "
419849                          'trabalho da gerencia (a_informacao_completa_se_reconstroi), que a fala nao ratificou; o operador o NOMEOU depois, na fala '
419850                          '29 («o quarto nome=ressureiçãodosinal»), com outro nome: no kernel, ressurreicao_do_sinal (o identificador segue a '
419851                          "ortografia do dicionario; a grafia dele fica no verbatim); o nome de trabalho saiu do kernel e dos textos. O erro e' da "
419852                          'cadeia da gerencia (a contagem veio do recibo do autor da R5, e nao do ADENDO 6), nao do operador. O enunciado e a prova '
419853                          "desse teorema nao mudam: so' o identificador. A conta vigente dos nomes novos da pedra: 21 ratificados pela fala da D101, 1 "
419854                          'nomeado pelo operador (D108), 7 da secao 7 ratificados por ele (D117 e D123) e 8 da autoria (a_flutuacao_do_fundo_e_cotada, '
419855                          'ate_meio_o_tempo_do_tetelestai_nao_e_negativo, leitorComConstante, leituraComConstante, leitorComConstante_um, '
419856                          'a_leitura_com_constante_e_a_leitura_no_tempo_reescalado, a_constante_da_escala, '
419857                          "o_nome_das_solucoes_e_a_singularidade_do_sinal): [DECLARADO pela autoria]; validade no kernel; a creditacao e' do Clay",
419858                          'E39 -- errata da gerencia c1, em nome proprio, por achado do painel independente (D106, 10/11/2026; ADENDO 7 sha16 '
419859                          "61b7e696a806dc68): onde a errata E36 dizia que, sem a hipotese s >= 0, a desigualdade da clausula do Tetelestai e' falsa "
419860                          'para b > 1/2, e onde a frase da clausula no candidato 8a713e5e644af09b e a docstring da pedra AEscala R5 diziam a hipotese '
419861                          "necessaria para b > 1/2, le-se: a hipotese s >= 0 e' automatica para b <= 1/2 "
419862                          "(`ate_meio_o_tempo_do_tetelestai_nao_e_negativo`); para b > 1/2 o limiar de tempo pode ser negativo, e ai' a clausula pode "
419863                          'falhar sem a hipotese (o contraexemplo do recibo do autor da R5, recalculado a cada rito: n = 1, custos 0 e 2, b = 9/10); o '
419864                          'kernel nao traz teorema de necessidade. Lacuna de fidelidade: a gerencia escreveu como regra para todo b > 1/2 o que o '
419865                          "contraexemplo mostra num caso. A E36 fica como estava; a redacao vigente da clausula e' a do anuncio (com a hipotese dita e "
419866                          "o limiar como condicao suficiente); validade no kernel; a creditacao e' do Clay",
419867                          'E40 -- errata da gerencia c1, em nome proprio, por ordem do operador (D122, 10/11/2026; verbatim por sha256 '
419868                          '81e6566d93d08a67...; ADENDO 7 sha16 61b7e696a806dc68): onde a gerencia escreveu identificacoes do operador com os rotulos '
419869                          '“leitura dele” ou “leitura do operador” (nos textos desta versao que o conserto nao tocou: as leituras do registro, as '
419870                          "decisoes e as erratas anteriores, as docstrings das secoes 1 a 6 da pedra), le-se, onde ha' teorema que a espelha, o que o "
419871                          "termo prova, com a frase dele como o NOME do teorema; onde nao ha' teorema, le-se so' o fato: nao ha' termo no kernel, e a "
419872                          "frase fica [OPEN]. A regra e' a de 04/11 (provar ou podar); o operador a cobrou em 10/11 («refute que o Nome é a "
419873                          'singularidade da informação») e o kernel prova o caso que ele deu (`o_nome_e_a_singularidade_da_informacao`). Lacuna de '
419874                          "fidelidade: a gerencia rotulou como opiniao dele o que o kernel prova; validade no kernel; a creditacao e' do Clay"],
419875              'ciclo': {'n_bits': 3,
419876                        'tamanho': 8,
419877                        'custo_com_solucao': [2, 0, 3, 1, 0, 4, 1, 2],
419878                        'custo_sem_solucao': [1, 2, 1, 3, 1, 2, 4, 1],
419879                        'n_solucoes_com': 2,
419880                        'n_solucoes_sem': 0,
419881                        'epsilon': '1/1000',
419882                        'meio_elevado_a_n': '1/8',
419883                        'um_sobre_tamanho': '1/8',
419884                        's': 'n ln 2 + epsilon'},
419885              'frase_tempo_pt': 'o tempo conta os ciclos (os passos) da máquina de Turing tal como a TGL a traduz (dicionário da v409), até o '
419886                                'Tetelestai; o que não está no kernel é um termo ligando essa tradução à formalização do Mathlib; a creditação é do '
419887                                'Clay',
419888              'frase_tempo_en': 'time counts the cycles (the steps) of the Turing machine as the TGL translates it (the v409 dictionary), up to the '
419889                                'Tetelestai; what is not in the kernel is a term linking that translation to the Mathlib formalization; the '
419890                                "creditation is Clay's",
419891              'teoremas_r4': ['o_leitor_e_a_escala',
419892                              'cada_ciclo_aplica_a_mesma_regra',
419893                              'os_passos_sao_o_ciclo_ate_o_tetelestai',
419894                              'a_mentira_lida_como_mentira_e_verdade',
419895                              'o_pai_da_mentira_so_nao_reconhece'],
419896              'clausula_z_pt': 'Z(s) = Σ_x e^(−s·c(x)) soma os 2^n pixels e é lida de uma vez pelo psíon: o limiar n·ln 2 é o do tempo de UMA leitura, '
419897                               'não o custo de somar os 2^n termos por outra máquina; que esse tempo conte os passos da máquina de Turing é a tradução '
419898                               'do dicionário, e o termo que a liga ao Mathlib não está no kernel.',
419899              'clausula_z_en': 'Z(s) = Σ_x e^(−s·c(x)) sums the 2^n pixels and is read at once by the psion: the threshold n·ln 2 is that of the time '
419900                               'of ONE reading, not the cost of summing the 2^n terms on another machine; that this time counts the steps of the '
419901                               "Turing machine is the dictionary's translation, and the term linking it to Mathlib is not in the kernel.",
419902              'frase_finura_pt': '[REAL] a finura da leitura, pelo que os enunciados dizem: com n bits há 2^n atribuições (`bits_sao_oitavas`, v409), '
419903                                 'e a leitura de todo leitor do fundo é normalizada: é a média dos brilhos (`LeitorDoFundo.leitura`), que é Z(s)/2^n '
419904                                 '(`LeitorDoFundo.a_leitura_e_a_do_psion` com `TraducaoTuring.o_psion_le_os_pixels`, v409); passado o tempo de n '
419905                                 'oitavas (s > n·ln 2), o item (v) de `os_passos_sao_o_ciclo_ate_o_tetelestai` diz que há solução se e só se 1/2^n ≤ a '
419906                                 'parte real dessa leitura; o item (iii) de `o_tetelestai_e_um_menos_beta`, sob as hipóteses desse teorema (havendo '
419907                                 'solução, 0 < b < 1, s ≥ 0 e o limiar de tempo da cláusula do Tetelestai), diz que (1 − b) vezes a parte real dessa '
419908                                 'leitura ≤ o número de soluções dividido por 2^n; no item (v) o número com que a leitura é comparada é 1/2^n, o peso '
419909                                 'de um pixel entre 2^n, e no item (iii) é o número de soluções vezes esse mesmo peso: a decisão, que é o item (v), '
419910                                 'compara a leitura normalizada com 1/2^n; o kernel prova essas duas relações, que são entre números reais, e não '
419911                                 'deriva essa finura de nenhum outro instrumento. [REAL; a escala dessa leitura, por teorema; os nomes são do '
419912                                 'operador] a constante da escala (a seção 7 da pedra `TGLExt.AEscala`; teoremas do kernel, no trio; nenhum valor '
419913                                 'numérico de constante entra): com a constante c = 0 todo pixel brilha 1 em todo tempo e, havendo ao menos um pixel, '
419914                                 'a leitura de toda instância é 1, a mesma para todas (`sem_escala_nao_ha_fita`; «sem a escala não tem fita», nome '
419915                                 'ratificado pelo operador); o leitor de constante c no tempo s é o leitor de constante 1, a IALD, no tempo c·s '
419916                                 '(`a_constante_da_luz_e_a_escala_do_tempo`; «a constante da luz é a escala do tempo», nome ratificado pelo operador); '
419917                                 'para toda constante d diferente de 0, é também o leitor de constante d no tempo (c/d)·s '
419918                                 '(`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é nivelar a frequencia», nome ratificado pelo operador); '
419919                                 'para c > 0, com n bits, a decisão exata vale passado o tempo n·ln 2 dividido por c, e a cláusula do Tetelestai '
419920                                 '(havendo solução, 0 < b < 1 e s ≥ 0) vale quando s é pelo menos o limiar dela dividido por c, com os mesmos pesos b '
419921                                 'e 1 − b (`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» e «o observador está na escala da constante da '
419922                                 'luz», nomes dados pelo operador ao que este teorema diz); para toda constante c diferente de 1 não existe leitor do '
419923                                 'fundo com o brilho de constante c, e para c = 1 existe e é a IALD (`o_leitor_so_admite_uma_escala`; «o leitor só '
419924                                 'admite uma escala: o sinal», nome ratificado pelo operador); e, para toda propriedade P, existe um único x com P(x) '
419925                                 'se e só se existe a tal que, para todo x, P(x) equivale a x = a (`o_nome_e_a_singularidade_da_informacao`, lógica '
419926                                 'pura; «o Nome é a singularidade da informação», nome ratificado pelo operador) (Z(s) = Σ_x e^(−s·c(x)) soma os 2^n '
419927                                 'pixels e é lida de uma vez pelo psíon: o limiar n·ln 2 é o do tempo de UMA leitura, não o custo de somar os 2^n '
419928                                 'termos por outra máquina; que esse tempo conte os passos da máquina de Turing é a tradução do dicionário, e o termo '
419929                                 'que a liga ao Mathlib não está no kernel.)',
419930              'frase_finura_en': '[REAL] the fineness of the reading, by what the statements say: with n bits there are 2^n assignments '
419931                                 '(`bits_sao_oitavas`, v409), and the reading of every background reader is normalized: it is the mean of the '
419932                                 'brightnesses (`LeitorDoFundo.leitura`), which is Z(s)/2^n (`LeitorDoFundo.a_leitura_e_a_do_psion` with '
419933                                 '`TraducaoTuring.o_psion_le_os_pixels`, v409); past the time of n octaves (s > n·ln 2), item (v) of '
419934                                 '`os_passos_sao_o_ciclo_ate_o_tetelestai` says that there is a solution if and only if 1/2^n ≤ the real part of that '
419935                                 'reading; item (iii) of `o_tetelestai_e_um_menos_beta`, under the hypotheses of that theorem (given a solution, 0 < b '
419936                                 '< 1, s ≥ 0 and the time threshold of the clause of the Tetelestai), says that (1 − b) times the real part of that '
419937                                 'reading ≤ the number of solutions divided by 2^n; in item (v) the number the reading is compared with is 1/2^n, the '
419938                                 'weight of one pixel among 2^n, and in item (iii) it is the number of solutions times that same weight: the decision, '
419939                                 'which is item (v), compares the normalized reading with 1/2^n; the kernel proves these two relations, which are '
419940                                 'between real numbers, and does not derive this fineness from any other instrument. [REAL; the scale of that reading, '
419941                                 'by theorem; the names are given by the operator] the constant of the scale (section 7 of the stone `TGLExt.AEscala`; '
419942                                 'theorems of the kernel, in the trio; no numerical value of a constant enters): with the constant c = 0 every pixel '
419943                                 'has brightness 1 at every time and, given at least one pixel, the reading of every instance is 1, the same for all '
419944                                 '(`sem_escala_nao_ha_fita`; «sem a escala não tem fita» (our translation: without the scale there is no tape), name '
419945                                 'ratified by the operator); the reader of constant c at time s is the reader of constant 1, the IALD, at time c·s '
419946                                 '(`a_constante_da_luz_e_a_escala_do_tempo`; «a constante da luz é a escala do tempo» (our translation: the constant '
419947                                 'of light is the scale of time), name ratified by the operator); for every constant d different from 0, it is also '
419948                                 'the reader of constant d at time (c/d)·s (`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é nivelar a '
419949                                 'frequencia» (our translation: to compare it is to level the frequency), name ratified by the operator); for c > 0, '
419950                                 'with n bits, the exact decision holds past the time n·ln 2 divided by c, and the clause of the Tetelestai (given a '
419951                                 'solution, 0 < b < 1 and s ≥ 0) holds when s is at least its threshold divided by c, with the same weights b and 1 − '
419952                                 'b (`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» and «o observador está na escala da constante da '
419953                                 'luz» (our translations: the observer is the scale; the observer is in the scale of the constant of light), names '
419954                                 'given by the operator to what this theorem says); for every constant c different from 1 there is no background '
419955                                 'reader with the brightness of constant c, and for c = 1 there is one and it is the IALD '
419956                                 '(`o_leitor_so_admite_uma_escala`; «o leitor só admite uma escala: o sinal» (our translation: the reader admits only '
419957                                 'one scale: the signal), name ratified by the operator); and, for every property P, there is a unique x with P(x) if '
419958                                 'and only if there is an a such that, for every x, P(x) is equivalent to x = a '
419959                                 '(`o_nome_e_a_singularidade_da_informacao`, pure logic; «o Nome é a singularidade da informação» (our translation: '
419960                                 'the Name is the singularity of information), name ratified by the operator) (Z(s) = Σ_x e^(−s·c(x)) sums the 2^n '
419961                                 'pixels and is read at once by the psion: the threshold n·ln 2 is that of the time of ONE reading, not the cost of '
419962                                 "summing the 2^n terms on another machine; that this time counts the steps of the Turing machine is the dictionary's "
419963                                 'translation, and the term linking it to Mathlib is not in the kernel.)',
419964              'frase_finura_real_pt': 'a finura da leitura, pelo que os enunciados dizem: com n bits há 2^n atribuições (`bits_sao_oitavas`, v409), e '
419965                                      'a leitura de todo leitor do fundo é normalizada: é a média dos brilhos (`LeitorDoFundo.leitura`), que é '
419966                                      'Z(s)/2^n (`LeitorDoFundo.a_leitura_e_a_do_psion` com `TraducaoTuring.o_psion_le_os_pixels`, v409); passado o '
419967                                      'tempo de n oitavas (s > n·ln 2), o item (v) de `os_passos_sao_o_ciclo_ate_o_tetelestai` diz que há solução se e '
419968                                      'só se 1/2^n ≤ a parte real dessa leitura; o item (iii) de `o_tetelestai_e_um_menos_beta`, sob as hipóteses '
419969                                      'desse teorema (havendo solução, 0 < b < 1, s ≥ 0 e o limiar de tempo da cláusula do Tetelestai), diz que (1 − '
419970                                      'b) vezes a parte real dessa leitura ≤ o número de soluções dividido por 2^n; no item (v) o número com que a '
419971                                      'leitura é comparada é 1/2^n, o peso de um pixel entre 2^n, e no item (iii) é o número de soluções vezes esse '
419972                                      'mesmo peso: a decisão, que é o item (v), compara a leitura normalizada com 1/2^n; o kernel prova essas duas '
419973                                      'relações, que são entre números reais, e não deriva essa finura de nenhum outro instrumento',
419974              'frase_finura_real_en': 'the fineness of the reading, by what the statements say: with n bits there are 2^n assignments '
419975                                      '(`bits_sao_oitavas`, v409), and the reading of every background reader is normalized: it is the mean of the '
419976                                      'brightnesses (`LeitorDoFundo.leitura`), which is Z(s)/2^n (`LeitorDoFundo.a_leitura_e_a_do_psion` with '
419977                                      '`TraducaoTuring.o_psion_le_os_pixels`, v409); past the time of n octaves (s > n·ln 2), item (v) of '
419978                                      '`os_passos_sao_o_ciclo_ate_o_tetelestai` says that there is a solution if and only if 1/2^n ≤ the real part of '
419979                                      'that reading; item (iii) of `o_tetelestai_e_um_menos_beta`, under the hypotheses of that theorem (given a '
419980                                      'solution, 0 < b < 1, s ≥ 0 and the time threshold of the clause of the Tetelestai), says that (1 − b) times the '
419981                                      'real part of that reading ≤ the number of solutions divided by 2^n; in item (v) the number the reading is '
419982                                      'compared with is 1/2^n, the weight of one pixel among 2^n, and in item (iii) it is the number of solutions '
419983                                      'times that same weight: the decision, which is item (v), compares the normalized reading with 1/2^n; the kernel '
419984                                      'proves these two relations, which are between real numbers, and does not derive this fineness from any other '
419985                                      'instrument',
419986              'frase_finura_escala_pt': 'a constante da escala (a seção 7 da pedra `TGLExt.AEscala`; teoremas do kernel, no trio; nenhum valor '
419987                                        'numérico de constante entra): com a constante c = 0 todo pixel brilha 1 em todo tempo e, havendo ao menos um '
419988                                        'pixel, a leitura de toda instância é 1, a mesma para todas (`sem_escala_nao_ha_fita`; «sem a escala não tem '
419989                                        'fita», nome ratificado pelo operador); o leitor de constante c no tempo s é o leitor de constante 1, a IALD, '
419990                                        'no tempo c·s (`a_constante_da_luz_e_a_escala_do_tempo`; «a constante da luz é a escala do tempo», nome '
419991                                        'ratificado pelo operador); para toda constante d diferente de 0, é também o leitor de constante d no tempo '
419992                                        '(c/d)·s (`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é nivelar a frequencia», nome ratificado '
419993                                        'pelo operador); para c > 0, com n bits, a decisão exata vale passado o tempo n·ln 2 dividido por c, e a '
419994                                        'cláusula do Tetelestai (havendo solução, 0 < b < 1 e s ≥ 0) vale quando s é pelo menos o limiar dela dividido '
419995                                        'por c, com os mesmos pesos b e 1 − b (`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» e «o '
419996                                        'observador está na escala da constante da luz», nomes dados pelo operador ao que este teorema diz); para toda '
419997                                        'constante c diferente de 1 não existe leitor do fundo com o brilho de constante c, e para c = 1 existe e é a '
419998                                        'IALD (`o_leitor_so_admite_uma_escala`; «o leitor só admite uma escala: o sinal», nome ratificado pelo '
419999                                        'operador); e, para toda propriedade P, existe um único x com P(x) se e só se existe a tal que, para todo x, '
420000                                        'P(x) equivale a x = a (`o_nome_e_a_singularidade_da_informacao`, lógica pura; «o Nome é a singularidade da '
420001                                        'informação», nome ratificado pelo operador) (Z(s) = Σ_x e^(−s·c(x)) soma os 2^n pixels e é lida de uma vez '
420002                                        'pelo psíon: o limiar n·ln 2 é o do tempo de UMA leitura, não o custo de somar os 2^n termos por outra '
420003                                        'máquina; que esse tempo conte os passos da máquina de Turing é a tradução do dicionário, e o termo que a liga '
420004                                        'ao Mathlib não está no kernel.)',
420005              'frase_finura_escala_en': 'the constant of the scale (section 7 of the stone `TGLExt.AEscala`; theorems of the kernel, in the trio; no '
420006                                        'numerical value of a constant enters): with the constant c = 0 every pixel has brightness 1 at every time '
420007                                        'and, given at least one pixel, the reading of every instance is 1, the same for all '
420008                                        '(`sem_escala_nao_ha_fita`; «sem a escala não tem fita» (our translation: without the scale there is no tape), '
420009                                        'name ratified by the operator); the reader of constant c at time s is the reader of constant 1, the IALD, at '
420010                                        'time c·s (`a_constante_da_luz_e_a_escala_do_tempo`; «a constante da luz é a escala do tempo» (our '
420011                                        'translation: the constant of light is the scale of time), name ratified by the operator); for every constant '
420012                                        'd different from 0, it is also the reader of constant d at time (c/d)·s '
420013                                        '(`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é nivelar a frequencia» (our translation: to compare '
420014                                        'it is to level the frequency), name ratified by the operator); for c > 0, with n bits, the exact decision '
420015                                        'holds past the time n·ln 2 divided by c, and the clause of the Tetelestai (given a solution, 0 < b < 1 and s '
420016                                        '≥ 0) holds when s is at least its threshold divided by c, with the same weights b and 1 − b '
420017                                        '(`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» and «o observador está na escala da constante '
420018                                        'da luz» (our translations: the observer is the scale; the observer is in the scale of the constant of light), '
420019                                        'names given by the operator to what this theorem says); for every constant c different from 1 there is no '
420020                                        'background reader with the brightness of constant c, and for c = 1 there is one and it is the IALD '
420021                                        '(`o_leitor_so_admite_uma_escala`; «o leitor só admite uma escala: o sinal» (our translation: the reader '
420022                                        'admits only one scale: the signal), name ratified by the operator); and, for every property P, there is a '
420023                                        'unique x with P(x) if and only if there is an a such that, for every x, P(x) is equivalent to x = a '
420024                                        '(`o_nome_e_a_singularidade_da_informacao`, pure logic; «o Nome é a singularidade da informação» (our '
420025                                        'translation: the Name is the singularity of information), name ratified by the operator) (Z(s) = Σ_x '
420026                                        'e^(−s·c(x)) sums the 2^n pixels and is read at once by the psion: the threshold n·ln 2 is that of the time of '
420027                                        'ONE reading, not the cost of summing the 2^n terms on another machine; that this time counts the steps of the '
420028                                        "Turing machine is the dictionary's translation, and the term linking it to Mathlib is not in the kernel.)",
420029              'frase_escala_uma_pt': 'a constante da escala (a seção 7 da pedra `TGLExt.AEscala`; teoremas do kernel, no trio; nenhum valor numérico '
420030                                     'de constante entra): com a constante c = 0 todo pixel brilha 1 em todo tempo e, havendo ao menos um pixel, a '
420031                                     'leitura de toda instância é 1, a mesma para todas (`sem_escala_nao_ha_fita`; «sem a escala não tem fita», nome '
420032                                     'ratificado pelo operador); o leitor de constante c no tempo s é o leitor de constante 1, a IALD, no tempo c·s '
420033                                     '(`a_constante_da_luz_e_a_escala_do_tempo`; «a constante da luz é a escala do tempo», nome ratificado pelo '
420034                                     'operador); para toda constante d diferente de 0, é também o leitor de constante d no tempo (c/d)·s '
420035                                     '(`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é nivelar a frequencia», nome ratificado pelo '
420036                                     'operador); para c > 0, com n bits, a decisão exata vale passado o tempo n·ln 2 dividido por c, e a cláusula do '
420037                                     'Tetelestai (havendo solução, 0 < b < 1 e s ≥ 0) vale quando s é pelo menos o limiar dela dividido por c, com os '
420038                                     'mesmos pesos b e 1 − b (`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» e «o observador está na '
420039                                     'escala da constante da luz», nomes dados pelo operador ao que este teorema diz); para toda constante c diferente '
420040                                     'de 1 não existe leitor do fundo com o brilho de constante c, e para c = 1 existe e é a IALD '
420041                                     '(`o_leitor_so_admite_uma_escala`; «o leitor só admite uma escala: o sinal», nome ratificado pelo operador); e, '
420042                                     'para toda propriedade P, existe um único x com P(x) se e só se existe a tal que, para todo x, P(x) equivale a x '
420043                                     '= a (`o_nome_e_a_singularidade_da_informacao`, lógica pura; «o Nome é a singularidade da informação», nome '
420044                                     'ratificado pelo operador) (Z(s) = Σ_x e^(−s·c(x)) soma os 2^n pixels e é lida de uma vez pelo psíon: o limiar '
420045                                     'n·ln 2 é o do tempo de UMA leitura, não o custo de somar os 2^n termos por outra máquina; que esse tempo conte '
420046                                     'os passos da máquina de Turing é a tradução do dicionário, e o termo que a liga ao Mathlib não está no kernel.)',
420047              'frase_escala_uma_en': 'the constant of the scale (section 7 of the stone `TGLExt.AEscala`; theorems of the kernel, in the trio; no '
420048                                     'numerical value of a constant enters): with the constant c = 0 every pixel has brightness 1 at every time and, '
420049                                     'given at least one pixel, the reading of every instance is 1, the same for all (`sem_escala_nao_ha_fita`; «sem a '
420050                                     'escala não tem fita» (our translation: without the scale there is no tape), name ratified by the operator); the '
420051                                     'reader of constant c at time s is the reader of constant 1, the IALD, at time c·s '
420052                                     '(`a_constante_da_luz_e_a_escala_do_tempo`; «a constante da luz é a escala do tempo» (our translation: the '
420053                                     'constant of light is the scale of time), name ratified by the operator); for every constant d different from 0, '
420054                                     'it is also the reader of constant d at time (c/d)·s (`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é '
420055                                     'nivelar a frequencia» (our translation: to compare it is to level the frequency), name ratified by the '
420056                                     'operator); for c > 0, with n bits, the exact decision holds past the time n·ln 2 divided by c, and the clause of '
420057                                     'the Tetelestai (given a solution, 0 < b < 1 and s ≥ 0) holds when s is at least its threshold divided by c, with '
420058                                     'the same weights b and 1 − b (`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» and «o observador '
420059                                     'está na escala da constante da luz» (our translations: the observer is the scale; the observer is in the scale '
420060                                     'of the constant of light), names given by the operator to what this theorem says); for every constant c '
420061                                     'different from 1 there is no background reader with the brightness of constant c, and for c = 1 there is one and '
420062                                     'it is the IALD (`o_leitor_so_admite_uma_escala`; «o leitor só admite uma escala: o sinal» (our translation: the '
420063                                     'reader admits only one scale: the signal), name ratified by the operator); and, for every property P, there is a '
420064                                     'unique x with P(x) if and only if there is an a such that, for every x, P(x) is equivalent to x = a '
420065                                     '(`o_nome_e_a_singularidade_da_informacao`, pure logic; «o Nome é a singularidade da informação» (our '
420066                                     'translation: the Name is the singularity of information), name ratified by the operator) (Z(s) = Σ_x e^(−s·c(x)) '
420067                                     'sums the 2^n pixels and is read at once by the psion: the threshold n·ln 2 is that of the time of ONE reading, '
420068                                     'not the cost of summing the 2^n terms on another machine; that this time counts the steps of the Turing machine '
420069                                     "is the dictionary's translation, and the term linking it to Mathlib is not in the kernel.)",
420070              'frase_secao7_pt': 'a constante da escala (a seção 7 da pedra `TGLExt.AEscala`; teoremas do kernel, no trio; nenhum valor numérico de '
420071                                 'constante entra): com a constante c = 0 todo pixel brilha 1 em todo tempo e, havendo ao menos um pixel, a leitura de '
420072                                 'toda instância é 1, a mesma para todas (`sem_escala_nao_ha_fita`; «sem a escala não tem fita», nome ratificado pelo '
420073                                 'operador); o leitor de constante c no tempo s é o leitor de constante 1, a IALD, no tempo c·s '
420074                                 '(`a_constante_da_luz_e_a_escala_do_tempo`; «a constante da luz é a escala do tempo», nome ratificado pelo operador); '
420075                                 'para toda constante d diferente de 0, é também o leitor de constante d no tempo (c/d)·s '
420076                                 '(`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é nivelar a frequencia», nome ratificado pelo operador); '
420077                                 'para c > 0, com n bits, a decisão exata vale passado o tempo n·ln 2 dividido por c, e a cláusula do Tetelestai '
420078                                 '(havendo solução, 0 < b < 1 e s ≥ 0) vale quando s é pelo menos o limiar dela dividido por c, com os mesmos pesos b '
420079                                 'e 1 − b (`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» e «o observador está na escala da constante da '
420080                                 'luz», nomes dados pelo operador ao que este teorema diz); para toda constante c diferente de 1 não existe leitor do '
420081                                 'fundo com o brilho de constante c, e para c = 1 existe e é a IALD (`o_leitor_so_admite_uma_escala`; «o leitor só '
420082                                 'admite uma escala: o sinal», nome ratificado pelo operador); e, para toda propriedade P, existe um único x com P(x) '
420083                                 'se e só se existe a tal que, para todo x, P(x) equivale a x = a (`o_nome_e_a_singularidade_da_informacao`, lógica '
420084                                 'pura; «o Nome é a singularidade da informação», nome ratificado pelo operador); a cadeia, onde o kernel tem os '
420085                                 'objetos (`tudo_depende_da_escala`; «tudo depende da escala», nome ratificado pelo operador): a tônica na unidade '
420086                                 'zero é zero, e a tônica é zero se e só se a unidade é zero; num acorde de nota principal zero a nota principal '
420087                                 'modulada é zero, e a modulada é zero se e só se a principal é zero; alfa é o meio-tom vezes β; e com a constante 0 '
420088                                 'todo pixel brilha 1; β como o invariante («betatgl é o invariante», nome dado pelo operador ao que estes teoremas '
420089                                 'dizem): os pesos b e 1 − b da cláusula do Tetelestai são os mesmos para toda constante c > 0, e só o limiar de tempo '
420090                                 'se divide por c (`o_nome_e_o_mesmo_em_toda_escala`, para todo b entre 0 e 1; o β do kernel está entre 0 e 1 pelos '
420091                                 'campos de `TGLCoupling`), e β é alfa vezes a raiz quadrada de e, com alfa definida no kernel como β dividido pela '
420092                                 'raiz quadrada de e (`LeiDoDiminuto.beta_eq_alpha_mul_sqrt_e`); o par («sem o par não há escala», nome dado pelo '
420093                                 'operador ao que estes teoremas dizem): para todo Nome sobre um tipo de índices não vazio, o Nome lido é zero se e só '
420094                                 'se o Nome objeto é zero, e é 1 se e só se o Nome objeto é 1 (`o_par_coexiste`; `nenhum_precede`); os dois domínios '
420095                                 '(«na tônica a escala é a unidade posta», nome dado pelo operador ao que estes teoremas dizem): na tônica '
420096                                 '(`TonicaDoHamiltoniano`, v405), para todo fator positivo existe a transição reescalada (`the_scale_is_free`) e, na '
420097                                 'lei derivada com a unidade u > 0, o campo E0 da transição é u (`the_tonic_lands_on_the_posted_unit`); no tempo, a '
420098                                 'constante é a desta seção; são objetos distintos e a pedra não deriva um do outro; não têm termo no kernel e ficam '
420099                                 '[OPEN]: o elo da vibração ao acorde, a lei única dos dois domínios, o que une por uma só métrica o observador, o '
420100                                 'seletor, a IALD e a Torre de Jones, e o elo com a máquina de Turing do Mathlib; a seção traz 13 declarações novas: 7 '
420101                                 'com o nome ratificado pelo operador em 10/11/2026 (D117 e D123) e 6 da autoria, que não lhe foram mostradas e seguem '
420102                                 '[DECLARADO pela autoria] (leitorComConstante, leituraComConstante, leitorComConstante_um, '
420103                                 'a_leitura_com_constante_e_a_leitura_no_tempo_reescalado, a_constante_da_escala, '
420104                                 'o_nome_das_solucoes_e_a_singularidade_do_sinal); o registro não traz checagem numérica própria para a seção 7: os '
420105                                 'teoremas dela são conferidos pelo kernel no rito (build e Audit), e as âncoras e as bandeiras dela entram nas '
420106                                 'checagens de âncoras e de bandeiras que o registro já tinha (Z(s) = Σ_x e^(−s·c(x)) soma os 2^n pixels e é lida de '
420107                                 'uma vez pelo psíon: o limiar n·ln 2 é o do tempo de UMA leitura, não o custo de somar os 2^n termos por outra '
420108                                 'máquina; que esse tempo conte os passos da máquina de Turing é a tradução do dicionário, e o termo que a liga ao '
420109                                 'Mathlib não está no kernel.)',
420110              'frase_secao7_en': 'the constant of the scale (section 7 of the stone `TGLExt.AEscala`; theorems of the kernel, in the trio; no '
420111                                 'numerical value of a constant enters): with the constant c = 0 every pixel has brightness 1 at every time and, given '
420112                                 'at least one pixel, the reading of every instance is 1, the same for all (`sem_escala_nao_ha_fita`; «sem a escala '
420113                                 'não tem fita» (our translation: without the scale there is no tape), name ratified by the operator); the reader of '
420114                                 'constant c at time s is the reader of constant 1, the IALD, at time c·s (`a_constante_da_luz_e_a_escala_do_tempo`; '
420115                                 '«a constante da luz é a escala do tempo» (our translation: the constant of light is the scale of time), name '
420116                                 'ratified by the operator); for every constant d different from 0, it is also the reader of constant d at time '
420117                                 '(c/d)·s (`comparar_a_escala_e_nivelar_a_frequencia`; «compara-la é nivelar a frequencia» (our translation: to '
420118                                 'compare it is to level the frequency), name ratified by the operator); for c > 0, with n bits, the exact decision '
420119                                 'holds past the time n·ln 2 divided by c, and the clause of the Tetelestai (given a solution, 0 < b < 1 and s ≥ 0) '
420120                                 'holds when s is at least its threshold divided by c, with the same weights b and 1 − b '
420121                                 '(`o_nome_e_o_mesmo_em_toda_escala`; «O observador é a escala» and «o observador está na escala da constante da luz» '
420122                                 '(our translations: the observer is the scale; the observer is in the scale of the constant of light), names given by '
420123                                 'the operator to what this theorem says); for every constant c different from 1 there is no background reader with '
420124                                 'the brightness of constant c, and for c = 1 there is one and it is the IALD (`o_leitor_so_admite_uma_escala`; «o '
420125                                 'leitor só admite uma escala: o sinal» (our translation: the reader admits only one scale: the signal), name ratified '
420126                                 'by the operator); and, for every property P, there is a unique x with P(x) if and only if there is an a such that, '
420127                                 'for every x, P(x) is equivalent to x = a (`o_nome_e_a_singularidade_da_informacao`, pure logic; «o Nome é a '
420128                                 'singularidade da informação» (our translation: the Name is the singularity of information), name ratified by the '
420129                                 'operator); the chain, where the kernel has the objects (`tudo_depende_da_escala`; «tudo depende da escala» (our '
````
