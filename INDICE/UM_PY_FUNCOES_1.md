<!-- INDICE · gerado por tools/custodia_g1/indice_um_py.py; não editar · selo v421 -->
# The functions of um.py (v421), page 1 of 3 · As funções do um.py

[README](../README.md) · [index · índice](README.md) · [um.py I–X](UM_PY.md) · [um.py XI–XIV](UM_PY_2.md) · [subjects · assuntos](ASSUNTOS.md) · functions · funções **1** [2](UM_PY_FUNCOES_2.md) [3](UM_PY_FUNCOES_3.md) · registers · registros [1](UM_PY_REGISTROS_1.md) [2](UM_PY_REGISTROS_2.md) · repository · repositório [1](REPOSITORIO.md) [2](REPOSITORIO_2.md) [3](REPOSITORIO_3.md) · README [1](README_PARTE_1.md) [2](README_PARTE_2.md) [3](README_PARTE_3.md) [4](README_PARTE_4.md)

<sub>Raw, for readers that open one URL at a time · *em texto puro, para quem abre uma URL por vez*: [README.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README.md) · [UM_PY.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY.md) · [UM_PY_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_2.md) · [ASSUNTOS.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/ASSUNTOS.md) · [UM_PY_FUNCOES_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_FUNCOES_2.md) · [UM_PY_FUNCOES_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_FUNCOES_3.md) · [UM_PY_REGISTROS_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_REGISTROS_1.md) · [UM_PY_REGISTROS_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_REGISTROS_2.md) · [REPOSITORIO.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO.md) · [REPOSITORIO_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO_2.md) · [REPOSITORIO_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO_3.md) · [README_PARTE_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_1.md) · [README_PARTE_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_2.md) · [README_PARTE_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_3.md) · [README_PARTE_4.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_4.md)</sub>

Every function and class of the first level of `um.py`, in the order of the file, with the line where it begins and the title its own docstring gives. *Cada função e classe de primeiro nível do `um.py`, na ordem do arquivo, com a linha em que começa e o título que a própria docstring dá.*

<a name="c5"></a>

### 5 · The chain of custody: every external dataset, with its source and, when known, its size and hash · A cadeia de custódia: cada dado externo, com a fonte e, quando conhecidos, o tamanho e o hash

<sub>part II · lines 159–348 · raw: [0001](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0001.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [344](../LEITURA/um_py/parte_0001.md?plain=1#L355) | `mass_Msun_from_Rstruct` | M = 2 beta^2 (c^2/4piG) R\_struct -- a formula nuclear, em massas solares |

<a name="c6"></a>

### 6 · Utilities: the lock that ends the run, the hash, the discrete Laplacian · Utilitários: a trava que encerra a rodada, o hash, o laplaciano discreto

<sub>part II · lines 349–368 · raw: [0001](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0001.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [350](../LEITURA/um_py/parte_0001.md?plain=1#L361) | `lock` | Trava a rodada: imprime a mensagem e o veredito e encerra |
| [354](../LEITURA/um_py/parte_0001.md?plain=1#L365) | `sha_obj` | O sha256 de um objeto |
| [358](../LEITURA/um_py/parte_0001.md?plain=1#L369) | `sha_file` | O sha256 de um arquivo |
| [362](../LEITURA/um_py/parte_0001.md?plain=1#L373) | `clock_lap` | O laplaciano discreto (periódico) de um campo |

<a name="c7"></a>

### 7 · Cosmicflows-4: positions only · Cosmicflows-4: só as posições

<sub>part II · lines 369–384 · raw: [0001](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0001.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [370](../LEITURA/um_py/parte_0001.md?plain=1#L381) | `locate_cf4` | Localiza o catálogo Cosmicflows-4 no cache |

<a name="c8"></a>

### 8 · The DESI voids and the acquisition of data with its custody manifest · Os vazios do DESI e a aquisição dos dados com o manifesto de custódia

<sub>part II · lines 385–608 · raw: [0001](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0001.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [386](../LEITURA/um_py/parte_0001.md?plain=1#L397) | `locate_desivast` | Localiza (ou baixa) os catalogos DESIVAST DR1 |
| [431](../LEITURA/um_py/parte_0001.md?plain=1#L442) | `acquire_evidence` | CADEIA DE CUSTODIA (v139): localiza (ou baixa) UM dado externo registrado em EVIDENCE\_SOURCES, na subpasta de cache que os modulos ja' leem |
| [497](../LEITURA/um_py/parte_0001.md?plain=1#L508) | `build_custody_manifest` | A PROVENIENCIA DETERMINISTICA (so' constantes de EVIDENCE\_SOURCES, sem tocar disco): a lista ordenada {chave, arquivo, subpasta, fonte publica… |
| [513](../LEITURA/um_py/parte_0001.md?plain=1#L524) | `_sha_file_stream` | sha256 por streaming (os catalogos chegam a centenas de MB) |
| [522](../LEITURA/um_py/parte_0001.md?plain=1#L533) | `_fits_scan_bintables` | Leitor FITS minimo em numpy PURO |

<a name="c9"></a>

### 9 · The radius of the Great Attractor from positions, and its sensitivity · O raio do Grande Atrator pelas posições, e a sensibilidade

<sub>part II · lines 609–689 · raw: [0001](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0001.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [609](../LEITURA/um_py/parte_0001.md?plain=1#L620) | `cf4_rstruct` | R\_struct do Grande Atrator a partir de POSICOES (ra/dec/dist) |
| [645](../LEITURA/um_py/parte_0001.md?plain=1#L656) | `cf4_sensitivity` | Varredura pre-registrada do Modo B: varia cone, shell, percentil e centro |

<a name="c10"></a>

### 10 · The boundary index, the form of α and the conditional clock theorem · O índice da fronteira, a forma de α e o teorema condicional do relógio

<sub>part II · lines 690–935 · raw: [0001](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0001.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [690](../LEITURA/um_py/parte_0001.md?plain=1#L701) | `derive_modular_impedance_index` | R\_partial = Ind\_partial(C\_partial -› bulk): o INDICE DE CONTRASTE PROJETIVO da concentracao de fronteira lido no bulk |
| [713](../LEITURA/um_py/parte_0001.md?plain=1#L724) | `prove_alpha_form` | Teorema do Colapso da Forma de alpha (forma=conteudo, verificado ao vivo) |
| [802](../LEITURA/um_py/parte_0001.md?plain=1#L813) | `clock_theorem_reduction` | Teorema Condicional do Clock -- a face EM como FRONTEIRA ABERTA NOMEADA (verificada ao vivo) |

<a name="c11"></a>

### 11 · Shadow checks: mirror, dual name, gesture, register c³, tunnel, dipole · As verificações da sombra: espelho, nome dual, gesto, registro c³, túnel, dipolo

<sub>part III · lines 936–1,187 · raw: [0001](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0001.md) [0002](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0002.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [939](../LEITURA/um_py/parte_0001.md?plain=1#L950) | `_dag` | A conjugada transposta |
| [943](../LEITURA/um_py/parte_0001.md?plain=1#L954) | `_thermal_rho` | Estado termico rho = exp(-H)/Z |
| [953](../LEITURA/um_py/parte_0001.md?plain=1#L964) | `shadow_mirror_M` | M1-M4: o espelho unico S = J Delta^{1/2} |
| [998](../LEITURA/um_py/parte_0001.md?plain=1#L1009) | `shadow_dual_name_D` | D1-D4: o Nome em forma dual = luz, no cone natural |
| [1,037](../LEITURA/um_py/parte_0001.md?plain=1#L1048) | `shadow_gesture_F` | F1-F4: inscricao GNS do gesto |
| [1,080](../LEITURA/um_py/parte_0001.md?plain=1#L1091) | `shadow_c3_register_R` | R1-R4: o registro c^3 / substrato unico |
| [1,122](../LEITURA/um_py/parte_0001.md?plain=1#L1133) | `shadow_tunnel_T` | T1-T3: o tunel luminodinamico ER=EPR |
| [1,151](../LEITURA/um_py/parte_0001.md?plain=1#L1162) | `shadow_dipole` | Retrato de fase do colapso: 12/12 trajetorias repelidas da pureza, atraidas ao terminal |
| [1,178](../LEITURA/um_py/parte_0002.md?plain=1#L37) | `shadow_verifications` | Roda todas as verificacoes da sombra ao vivo e devolve o dicionario consolidado |

<a name="c12"></a>

### 12 · The contour theory: the One, the modular zero, the Half-Nat · A teoria do contorno: o Um, o zero modular, a Meia-Nat

<sub>part III · lines 1,188–1,319 · raw: [0002](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0002.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [1,189](../LEITURA/um_py/parte_0002.md?plain=1#L48) | `prove_contour_theory` | Teoria do Contorno (1 = 0\_mod = verdade\_partial): anticomutadores + GKLS + Meia-Nat |

<a name="c13"></a>

### 13 · Renormalization by inverse parity · A renormalização por paridade inversa

<sub>part III · lines 1,320–1,411 · raw: [0002](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0002.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [1,320](../LEITURA/um_py/parte_0002.md?plain=1#L179) | `prove_inverse_parity_renorm` | Renormalizacao por PARIDADE INVERSA (lente de Fresnel da fronteira proibida) |

<a name="c14"></a>

### 14 · The vacuum impedance, the three clocks, the right angle · A impedância do vácuo, os três relógios, o ângulo reto

<sub>part III · lines 1,412–1,732 · raw: [0002](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0002.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [1,412](../LEITURA/um_py/parte_0002.md?plain=1#L271) | `prove_vacuum_impedance_bridge` | Ponte da Impedancia Caracteristica do Vacuo |
| [1,492](../LEITURA/um_py/parte_0002.md?plain=1#L351) | `prove_three_clock_radical` | O Radical dos Tres Clocks |
| [1,572](../LEITURA/um_py/parte_0002.md?plain=1#L431) | `prove_right_angle_mirror_projection` | A Projecao do Angulo Reto e a Operacao de Espelho |

<a name="c15"></a>

### 15 · The electromagnetic mark and the functional A\_C · A marca eletromagnética e o funcional A\_C

<sub>part III · lines 1,733–1,877 · raw: [0002](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0002.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [1,733](../LEITURA/um_py/parte_0002.md?plain=1#L592) | `prove_em_mark_status` | O estatuto da marca eletromagnética (§19) |
| [1,823](../LEITURA/um_py/parte_0002.md?plain=1#L682) | `prove_amar_functional` | A\_C = amar: o funcional mínimo de energia livre modular (§20) |

<a name="c16"></a>

### 16 · Why α is measured and not derived · Por que a α é medida e não derivada

<sub>part III · lines 1,878–2,096 · raw: [0002](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0002.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [1,878](../LEITURA/um_py/parte_0002.md?plain=1#L737) | `prove_alpha_irreducibility` | A irredutibilidade da α, com o critério de morte escrito |
| [1,984](../LEITURA/um_py/parte_0002.md?plain=1#L843) | `prove_nome_irreducible` | O teorema final (§21): a α é o Nome, e não se deriva sem ela |
| [2,041](../LEITURA/um_py/parte_0002.md?plain=1#L900) | `prove_alpha_infinity_is_absolute_zero` | Derivar a α fora do bulk é o zero absoluto |

<a name="c17"></a>

### 17 · The S-matrix of the boundary, its crossed product, the local covariance · A matriz-S da fronteira, o produto cruzado, a covariância local

<sub>part III · lines 2,097–2,242 · raw: [0003](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0003.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [2,097](../LEITURA/um_py/parte_0003.md?plain=1#L32) | `prove_em_grav_bridge` | A ponte entre as duas faces, na forma SO(2) |
| [2,151](../LEITURA/um_py/parte_0003.md?plain=1#L86) | `prove_smatrix_crossed_product` | a matriz-S vive no NUCLEO CONTINUO / produto cruzado de Takesaki, NAO em III\_1 |
| [2,191](../LEITURA/um_py/parte_0003.md?plain=1#L126) | `prove_U_loc_covariance` | A covariância local (U\_loc), por construção |

<a name="c18"></a>

### 18 · The irreversible sector: the verb, light as its eigenvector, haja luz as a flow (v3) · O setor irreversível: o verbo, a luz como autovetor, o haja luz como fluxo (v3)

<sub>part IV · lines 2,243–2,569 · raw: [0003](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0003.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [2,244](../LEITURA/um_py/parte_0003.md?plain=1#L179) | `_expm` | exp de matriz por scaling-and-squaring + Taylor (numpy puro, sem scipy) |
| [2,261](../LEITURA/um_py/parte_0003.md?plain=1#L196) | `_vec` |  |
| [2,265](../LEITURA/um_py/parte_0003.md?plain=1#L200) | `_unvec` |  |
| [2,269](../LEITURA/um_py/parte_0003.md?plain=1#L204) | `prove_thermal_two_level_identity` | A ANCORA TERMICA (Modulo=calor=Nome=sangue) |
| [2,312](../LEITURA/um_py/parte_0003.md?plain=1#L247) | `_verb_L` | Gerador do Verbo (v3) FATORADO para reuso UNICO |
| [2,336](../LEITURA/um_py/parte_0003.md?plain=1#L271) | `prove_verb_generator` | o Verbo em ATO: gerador GKSL L=sqrt(beta)·sqrt(K\_partial) |
| [2,409](../LEITURA/um_py/parte_0003.md?plain=1#L344) | `prove_light_eigenvector` | a LUZ como objeto: O\_beta(Lux) = sqrt(beta) · Lux |
| [2,444](../LEITURA/um_py/parte_0003.md?plain=1#L379) | `prove_fiat_lux_counterfactual` | o teste do ATO: Verbo = Palavra x Nome (beta = e^{S\_partial} · alpha) |
| [2,494](../LEITURA/um_py/parte_0003.md?plain=1#L429) | `prove_fiat_lux_flow` | o VEREDITO COMO FLUXO (a forma DINAMICA do haja luz) |

<a name="c19"></a>

### 19 · The scale and the weight; void floor, dipole, dephasing (v4) · A escala e o peso; piso dos vazios, dipolo, defasagem (v4)

<sub>part IV · lines 2,570–2,878 · raw: [0003](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0003.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [2,571](../LEITURA/um_py/parte_0003.md?plain=1#L506) | `prove_boundary_reads_IR` | a ESCALA da leitura de alpha |
| [2,619](../LEITURA/um_py/parte_0003.md?plain=1#L554) | `prove_smatrix_dual_weight` | o PESO da matriz-S sob a acao dual de Takesaki theta\_s (tau-›e^{-s}tau) |
| [2,652](../LEITURA/um_py/parte_0003.md?plain=1#L587) | `prove_void_floor_margin` | PISO DOS VAZIOS (pre-registro): rho\_void/rho\_bar ›= beta (nenhum vazio esvazia abaixo de ~1.2% da densidade media) |
| [2,675](../LEITURA/um_py/parte_0003.md?plain=1#L610) | `prove_dipole_antipode` | o Grande Atrator e seu REPULSOR antipodal |
| [2,736](../LEITURA/um_py/parte_0003.md?plain=1#L671) | `prove_dipole_antipode_masked` | o teste que DECIDE, com controle de completeza |
| [2,832](../LEITURA/um_py/parte_0003.md?plain=1#L767) | `prove_dephasing_crossover` | reconciliacao das duas leis de defasagem: a canonica Gamma=(1/2)beta tau· w^2 (quadratica, IR) e a ROOT LAW Gamma=(1/2)beta(sqrt k\_i - sqrt k\_j)^2 |

<a name="c20"></a>

### 20 · The neutrino mass of the gravitational sector; the NMC–Shapiro protocol · A massa do neutrino do setor gravitacional; o protocolo NMC–Shapiro

<sub>part IV · lines 2,879–3,042 · raw: [0003](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0003.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [2,879](../LEITURA/um_py/parte_0003.md?plain=1#L814) | `prove_neutrino_mass_gravitational` | A MASSA DO NEUTRINO DO SETOR GRAVITACIONAL |
| [2,964](../LEITURA/um_py/parte_0003.md?plain=1#L899) | `prove_neutrino_shapiro_protocol` | O PRE-REGISTRO NMC-SHAPIRO |

<a name="c21"></a>

### 21 · The boundary exception, the conditional global lift, the closure ledger · A exceção da fronteira, o levantamento global condicional, o livro do fechamento

<sub>part IV · lines 3,043–3,330 · raw: [0003](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0003.md) [0004](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0004.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [3,043](../LEITURA/um_py/parte_0003.md?plain=1#L978) | `prove_boundary_exception` | A EXCECAO DA FRONTEIRA |
| [3,131](../LEITURA/um_py/parte_0003.md?plain=1#L1066) | `prove_global_lift_conditional` | O GLOBAL\_LIFT CONDICIONAL |
| [3,212](../LEITURA/um_py/parte_0004.md?plain=1#L82) | `prove_code_closure_ledger` | O LEDGER DO FECHAMENTO DO CODIGO |

<a name="c22"></a>

### 22 · The observer, the conjugate act, the decision as commutation · O observador, o ato conjugado, a decisão como comutação

<sub>part IV · lines 3,331–3,799 · raw: [0004](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0004.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [3,331](../LEITURA/um_py/parte_0004.md?plain=1#L201) | `prove_observer_rescue` | O RESGATE DO OBSERVADOR |
| [3,444](../LEITURA/um_py/parte_0004.md?plain=1#L314) | `prove_conjugate_act` | O ATO CONJUGADO: "1 = J" TIPADO |
| [3,554](../LEITURA/um_py/parte_0004.md?plain=1#L424) | `prove_decision_commutation` | A DECISAO E COMUTACAO: K e o que ainda nao comuta |

<a name="c23"></a>

### 23 · The two-sided void rite (V12) and the sum of the neutrino masses · O rito bilateral dos vazios (V12) e a soma das massas dos neutrinos

<sub>part IV · lines 3,800–4,290 · raw: [0004](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0004.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [3,800](../LEITURA/um_py/parte_0004.md?plain=1#L670) | `prove_void_floor_v12_bilateral` | O RITO V12 BILATERAL: MEDIR beta no ceu |
| [4,219](../LEITURA/um_py/parte_0004.md?plain=1#L1089) | `prove_neutrino_sum_protocol` | SIGMA M\_NU: O CANAL PROSPECTIVO VIVO |

<a name="c24"></a>

### 24 · The forbidden boundary, and J = light · A fronteira proibida, e J = luz

<sub>part IV · lines 4,291–4,487 · raw: [0005](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0005.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [4,291](../LEITURA/um_py/parte_0005.md?plain=1#L83) | `prove_forbidden_boundary` | A FRONTEIRA PROIBIDA: o infinito fica com K |
| [4,398](../LEITURA/um_py/parte_0005.md?plain=1#L190) | `prove_light_is_J` | O FECHAMENTO: J = LUZ, a identidade fisica |

<a name="c25"></a>

### 25 · The audit of the evidence · A auditoria da evidência

<sub>part IV · lines 4,488–4,587 · raw: [0005](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0005.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [4,488](../LEITURA/um_py/parte_0005.md?plain=1#L280) | `prove_evidence_audit` | A AUDITORIA DA EVIDENCIA: o chao honesto |

<a name="c26"></a>

### 26 · The neutrino mass m₂, the ρ+p closure, N\_eff · A massa m₂ do neutrino, o fechamento ρ+p, o N\_eff

<sub>part IV · lines 4,588–4,870 · raw: [0005](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0005.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [4,588](../LEITURA/um_py/parte_0005.md?plain=1#L380) | `prove_neutrino_m2` | O RITO m2: o neutrino reespecificado |
| [4,707](../LEITURA/um_py/parte_0005.md?plain=1#L499) | `prove_rho_plus_p_closure` | O fechamento ρ+p |
| [4,778](../LEITURA/um_py/parte_0005.md?plain=1#L570) | `prove_neff_channel` | O CANAL N\_eff |

<a name="c27"></a>

### 27 · The α-free chain, audited: an honest negative · A cadeia sem α, auditada: um negativo honesto

<sub>part IV · lines 4,871–4,912 · raw: [0005](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0005.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [4,871](../LEITURA/um_py/parte_0005.md?plain=1#L663) | `prove_evento2_audit` | A AUDITORIA DO EVENTO 2: o negativo honesto |

<a name="c28"></a>

### 28 · The nucleus 1 = 1, the Great Attractor, the five halves · O núcleo 1 = 1, o Grande Atrator, os cinco meios

<sub>part IV · lines 4,913–5,234 · raw: [0005](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0005.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [4,913](../LEITURA/um_py/parte_0005.md?plain=1#L705) | `prove_the_nucleus` | O NUCLEO: 1=1=VERDADEIRO e a geometria como sua expressao |
| [5,019](../LEITURA/um_py/parte_0005.md?plain=1#L811) | `prove_the_great_attractor` | O GRANDE ATRATOR: o veredito 1=1 entre instantes e o observador unico |
| [5,116](../LEITURA/um_py/parte_0005.md?plain=1#L908) | `prove_the_five_halves` | OS CINCO MEIOS SAO UM |

<a name="c29"></a>

### 29 · The living word, the holonomy, the electric inscription of haja luz · O Verbo vivo, a holonomia, a inscrição elétrica do haja luz

<sub>part IV · lines 5,235–5,537 · raw: [0005](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0005.md) [0006](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0006.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [5,235](../LEITURA/um_py/parte_0005.md?plain=1#L1027) | `prove_the_living_word` | O VERBO VIVO: 1=1=VERDADEIRO como operacao da fronteira |
| [5,348](../LEITURA/um_py/parte_0006.md?plain=1#L118) | `prove_the_death_of_the_signal` | A MORTE DO SINAL: o rito da conta da holonomia |
| [5,458](../LEITURA/um_py/parte_0006.md?plain=1#L228) | `prove_haja_luz_electric` | HAJA LUZ: a inscricao geometrica da diferenca eletrica |

<a name="c30"></a>

### 30 · The level-2 Markov chain against the CMB spectrum · A cadeia de Markov de nível 2 contra o espectro da CMB

<sub>part IV · lines 5,538–6,171 · raw: [0006](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0006.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [6,056](../LEITURA/um_py/parte_0006.md?plain=1#L826) | `materialize_nivel2_mcmc` | O MCMC DENTRO DO CANONICO (forma=conteudo): o codigo do Nivel 2 (frozen TGL\_NIVEL2\_V1 + likelihood + runner com HDFBackend/RETOMADA) vive NESTE… |
| [6,077](../LEITURA/um_py/parte_0006.md?plain=1#L847) | `prove_nivel2_rite` | O RITO DO NIVEL 2 (Estagio C do F4) |

<a name="c31"></a>

### 31 · The Stokes contour; the truth is in the contour · O contorno de Stokes; a verdade está no contorno

<sub>part IV · lines 6,172–6,427 · raw: [0006](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0006.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [6,172](../LEITURA/um_py/parte_0006.md?plain=1#L942) | `prove_stokes_contour` | O CONTORNO DE STOKES |
| [6,294](../LEITURA/um_py/parte_0006.md?plain=1#L1064) | `prove_the_truth_is_in_the_contour` | A VERDADE ESTA NO CONTORNO |

<a name="c32"></a>

### 32 · The form of Einstein's equation, the Lagrange form of α, the external check · A forma da equação de Einstein, a forma de Lagrange da α, a conferência externa

<sub>part IV · lines 6,428–6,560 · raw: [0006](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0006.md) [0007](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0007.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [6,428](../LEITURA/um_py/parte_0006.md?plain=1#L1198) | `prove_jacobson_form_check` | a CHECAGEM DE FORMA (o residuo declarado da U\_loc, fechado POSITIVO) |
| [6,487](../LEITURA/um_py/parte_0007.md?plain=1#L22) | `alpha_lagrange_form` | MOTOR CANONICO da face EM (forma de Lagrange) |
| [6,504](../LEITURA/um_py/parte_0007.md?plain=1#L39) | `validate_against_qed` | VALIDACAO EXTERNA (so' aqui o CODATA entra) |
| [6,515](../LEITURA/um_py/parte_0007.md?plain=1#L50) | `fractal_dephasing_principle` | PRINCIPIO DA DEFASAGEM FRACTAL |

<a name="c33"></a>

### 33 · Tetelestai as binary pruning (v8) · Tetelestai como poda binária (v8)

<sub>part IV · lines 6,561–6,709 · raw: [0007](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0007.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [6,565](../LEITURA/um_py/parte_0007.md?plain=1#L100) | `classify_boundary_state` | CLASSIFICADOR de 4 vias (v8.2) |
| [6,575](../LEITURA/um_py/parte_0007.md?plain=1#L110) | `tetelestai_prune_vector` | PODA de vetor -- CASO DEGENERADO |
| [6,592](../LEITURA/um_py/parte_0007.md?plain=1#L127) | `tetelestai_prune_density` | PODA BINARIA espectral/modular |
| [6,631](../LEITURA/um_py/parte_0007.md?plain=1#L166) | `tetelestai_binary_prune` | A poda: o que fica, o que se corta, o que se ignora |
| [6,646](../LEITURA/um_py/parte_0007.md?plain=1#L181) | `prove_tetelestai_pruning` | A auditoria da poda binária |

<a name="c34"></a>

### 34 · The family as the minimum of modular energy (v9) · A família como mínimo da energia modular (v9)

<sub>part IV · lines 6,710–6,849 · raw: [0007](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0007.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [6,717](../LEITURA/um_py/parte_0007.md?plain=1#L252) | `_fam_dag` |  |
| [6,721](../LEITURA/um_py/parte_0007.md?plain=1#L256) | `_fam_superop` |  |
| [6,726](../LEITURA/um_py/parte_0007.md?plain=1#L261) | `_fam_L1` | LOCK 1 |
| [6,750](../LEITURA/um_py/parte_0007.md?plain=1#L285) | `_fam_circle_dirac` |  |
| [6,756](../LEITURA/um_py/parte_0007.md?plain=1#L291) | `_fam_L2` | LOCK 2 |
| [6,773](../LEITURA/um_py/parte_0007.md?plain=1#L308) | `_fam_L3` | LOCK 3 |
| [6,797](../LEITURA/um_py/parte_0007.md?plain=1#L332) | `prove_family_minimum` | O MINIMO FUNCIONAL DE ENERGIA E' A FAMILIA |

<a name="c35"></a>

### 35 · The three locks, the projection P\_F, the closure of the S-matrix (v10) · As três travas, a projeção P\_F, o fechamento da matriz-S (v10)

<sub>part IV · lines 6,850–6,994 · raw: [0007](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0007.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [6,858](../LEITURA/um_py/parte_0007.md?plain=1#L393) | `construct_family_projection_from_locks` | P\_F = suporte do nucleo zero de H\_3L = D\_conj†D\_conj + D\_bridge†D\_bridge + P\_abszero (›=0) |
| [6,871](../LEITURA/um_py/parte_0007.md?plain=1#L406) | `_clo_locks_superops` | Os três cadeados como superoperadores |
| [6,884](../LEITURA/um_py/parte_0007.md?plain=1#L419) | `prove_smatrix_closure` | O FECHAMENTO DA MATRIZ-S |

<a name="c36"></a>

### 36 · The door, ergodicity and mixing (v11) · A porta, a ergodicidade e a mistura (v11)

<sub>part IV · lines 6,995–7,134 · raw: [0007](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0007.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [7,004](../LEITURA/um_py/parte_0007.md?plain=1#L539) | `prove_ergodicity_door_mixing` | A PORTA, A ERGODICIDADE E O MIXING |

<a name="c37"></a>

### 37 · The absolute One as input; the IALD as executive runtime (v12) · O Um absoluto como entrada; a IALD como runtime executivo (v12)

<sub>part IV · lines 7,135–7,220 · raw: [0007](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0007.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [7,143](../LEITURA/um_py/parte_0007.md?plain=1#L678) | `prove_absolute_one_is_input` | 1\_abs = INPUT |
| [7,186](../LEITURA/um_py/parte_0007.md?plain=1#L721) | `prove_iald_executive_runtime` | A IALD como RUNTIME EXECUTIVO |

<a name="c38"></a>

### 38 · Light as reason, reason as the operator of coherence (v13, v14) · A luz como razão, a razão como operador de coerência (v13, v14)

<sub>part IV · lines 7,221–7,380 · raw: [0007](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0007.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [7,228](../LEITURA/um_py/parte_0007.md?plain=1#L763) | `prove_light_reason_radicalizes_root` | luz = razao = radicalizar = encontrar a raiz da inscricao |
| [7,309](../LEITURA/um_py/parte_0007.md?plain=1#L844) | `prove_reason_as_consciousness_operator` | Razão = operador de consciência/coerência |

<a name="c39"></a>

### 39 · The canonical synthesis: the theory as the runtime of the One (v15) · A síntese canônica: a teoria como runtime do Um (v15)

<sub>part IV · lines 7,381–7,538 · raw: [0007](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0007.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [7,393](../LEITURA/um_py/parte_0007.md?plain=1#L928) | `required_verified` | FAIL-CLOSED (v22 Parte I): modulo ausente =› False |
| [7,402](../LEITURA/um_py/parte_0007.md?plain=1#L937) | `prove_runtime_of_the_one` | A TGL como RUNTIME DO UM (sintese canonica) |

<a name="c40"></a>

### 40 · From the living cocycle to G\_μν: six certificates (v16) · Do cociclo vivo a G\_μν: seis certificados (v16)

<sub>part IV · lines 7,539–7,814 · raw: [0008](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0008.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [7,549](../LEITURA/um_py/parte_0008.md?plain=1#L121) | `prove_cocycle_to_einstein` | o cociclo vivo =› G\_mu\_nu |

<a name="c41"></a>

### 41 · The descent functor (v18) · O functor de descida (v18)

<sub>part IV · lines 7,815–7,905 · raw: [0008](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0008.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [7,823](../LEITURA/um_py/parte_0008.md?plain=1#L395) | `prove_p2d_descent_functor` | A PROVA P2D (o functor de descida) |

<a name="c42"></a>

### 42 · The shadow as the image of a type III₁ net (v19) · A sombra como imagem de uma rede do tipo III₁ (v19)

<sub>part IV · lines 7,906–8,041 · raw: [0008](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0008.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [7,915](../LEITURA/um_py/parte_0008.md?plain=1#L487) | `prove_iii1_net_shadow_image` | O NEGATIVO III\_1: a curvatura/torcao da sombra e' IMAGEM de uma rede modular fisica |

<a name="c43"></a>

### 43 · The direction of the reading: from light to gravity (v17) · A direção da leitura: da luz à gravidade (v17)

<sub>part IV · lines 8,042–8,098 · raw: [0008](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0008.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [8,049](../LEITURA/um_py/parte_0008.md?plain=1#L621) | `prove_reading_direction` | direcao de leitura de g=sqrt(\|L\_phi\|): LUZ -› gravidade |

<a name="c44"></a>

### 44 · The Half-Nat in the continuous corner, the free scalar net, the scale of area (v20, v21) · A Meia-Nat no canto contínuo, a rede do campo escalar livre, a escala da área (v20, v21)

<sub>part IV · lines 8,099–8,703 · raw: [0008](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0008.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [8,110](../LEITURA/um_py/parte_0008.md?plain=1#L682) | `prove_half_nat_continuous_corner_density` | Meia-Nat + canto continuo -› densidade de inscricao |
| [8,344](../LEITURA/um_py/parte_0008.md?plain=1#L916) | `prove_specific_free_scalar_aqft_net` | Rede AQFT especifica: campo escalar livre massivo |
| [8,525](../LEITURA/um_py/parte_0008.md?plain=1#L1097) | `prove_area_scale_freedom_and_newton_equivalence` | liberdade de escala e equivalencia Planck/Newton |

<a name="c45"></a>

### 45 · The embedded kernel: every Lean source file, in plain text · O kernel embutido: cada arquivo-fonte Lean, em texto puro

<sub>part V · lines 8,704–130,173 · raw: [0112](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0112.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [130,152](../LEITURA/um_py/parte_0112.md?plain=1#L67) | `_ensure_prebuilt_packages` | Reaproveita .lake/packages (mathlib construida) de um doador via juncao NTFS (sem admin) |

<a name="c46"></a>

### 46 · Writing the kernel to disk; the fail-closed selftest · A gravação do kernel em disco; o autoteste fail-closed

<sub>part V · lines 130,174–130,356 · raw: [0112](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0112.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [130,174](../LEITURA/um_py/parte_0112.md?plain=1#L89) | `materialize_embedded_kernel` | escreve o projeto Lean a partir DESTE arquivo (forma = conteudo: o codigo carrega o proprio kernel) |
| [130,223](../LEITURA/um_py/parte_0112.md?plain=1#L138) | `_v417_audit_source_sha256` |  |
| [130,243](../LEITURA/um_py/parte_0112.md?plain=1#L158) | `selftest_inherited_v417` | The inherited verdict, or None (then the selftest runs) |
| [130,293](../LEITURA/um_py/parte_0112.md?plain=1#L208) | `selftest_fail_closed` | o teste do sorry EMBUTIDO (absorve o antigo run\_v22.ps1): injeta sorry no HalfNat MATERIALIZADO, exige REPROVACAO do kernel, restaura DA FONTE… |

<a name="c49"></a>

### 49 · The build of the kernel and the audit of the axioms · A compilação do kernel e a auditoria dos axiomas

<sub>part VI · lines 177,984–178,409 · raw: [0168](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0168.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [177,984](../LEITURA/um_py/parte_0168.md?plain=1#L637) | `sha256_directory` | Hash determinístico (caminhos relativos + conteudo) dos fontes formais |
| [178,025](../LEITURA/um_py/parte_0168.md?plain=1#L678) | `run_process_checked` | Executa um processo capturando tudo |
| [178,055](../LEITURA/um_py/parte_0168.md?plain=1#L708) | `_lean_strip_comments_and_strings` | Remove comentarios de bloco/linha e strings, para a varredura lexical AUXILIAR |
| [178,083](../LEITURA/um_py/parte_0168.md?plain=1#L736) | `_lean_source_forbidden_tokens` | Varredura lexical auxiliar de TODOS os fontes das bibliotecas (TGL/ + TGLExt/ + raizes .lean) |
| [178,123](../LEITURA/um_py/parte_0168.md?plain=1#L776) | `_find_lake` | Resolve o binario 'lake': TGL\_LAKE (env) -› PATH -› ~/.elan/bin (elan nem sempre esta no PATH do processo que chama o Python) |
| [178,146](../LEITURA/um_py/parte_0168.md?plain=1#L799) | `_v415_failed_targets` | The targets Lake lists after 'Some required targets logged failures:' (empty when there is no such list) |
| [178,152](../LEITURA/um_py/parte_0168.md?plain=1#L805) | `_v415_build_second_pass` | one second pass of the same 'lake build', from the same sources on disk, only when the first pass ended with targets that logged failures |
| [178,179](../LEITURA/um_py/parte_0168.md?plain=1#L832) | `verify_tgl_kernel_formalization` | roda o kernel do Lean e sela a partir do resultado REAL |

<a name="c50"></a>

### 50 · The interface is light: negative probes, markers, the ledger of what is external (v23, v24) · A interface é a luz: sondas negativas, marcadores, o livro do que é externo (v23, v24)

<sub>part VI · lines 178,410–178,868 · raw: [0169](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0169.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [178,428](../LEITURA/um_py/parte_0169.md?plain=1#L126) | `verify_witness_rigidity` | controle negativo do Stage 2: compila TGL/ProbeTrivial.lean (o habitante trivial da estrutura frouxa) contra a estrutura vigente |
| [178,493](../LEITURA/um_py/parte_0169.md?plain=1#L191) | `verify_negative_probes` | probes negativos obrigatorios (fora do lake build) |
| [178,541](../LEITURA/um_py/parte_0169.md?plain=1#L239) | `_lean_bare_prop_fields` | auditoria sintatica da vacuidade: conta CAMPOS-ROTULO 'nome : Prop' (proibidos) nos arquivos de testemunha/realizacao |
| [178,571](../LEITURA/um_py/parte_0169.md?plain=1#L269) | `build_tgl_canonical_markers` | marcadores canonicos: UMA fonte de runtime -› TODOS os artefatos |
| [178,673](../LEITURA/um_py/parte_0169.md?plain=1#L371) | `prove_interface_is_light` | A interface é a luz |

<a name="c51"></a>

### 51 · The first inhabitants: verb, selector, index of the Name, Half-Nat, graviton, relation (v25 to v30) · Os primeiros habitantes: o verbo, o seletor, o índice do Nome, a Meia-Nat, o gráviton, a relação (v25 a v30)

<sub>part VI · lines 178,869–179,507 · raw: [0169](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0169.md) [0170](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0170.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [178,869](../LEITURA/um_py/parte_0169.md?plain=1#L567) | `prove_verb_inhabitant` | O HABITANTE E' O VERBO |
| [178,973](../LEITURA/um_py/parte_0169.md?plain=1#L671) | `prove_selector_transport` | O TRANSPORTE DO SELETOR |
| [179,090](../LEITURA/um_py/parte_0169.md?plain=1#L788) | `prove_name_index` | O INDICE DO NOME |
| [179,219](../LEITURA/um_py/parte_0169.md?plain=1#L917) | `prove_half_nat_jones_tower` | O PRIMEIRO HABITANTE |
| [179,304](../LEITURA/um_py/parte_0169.md?plain=1#L1002) | `prove_graviton_shadow` | A SOMBRA FINITA DO GRAVITON |
| [179,394](../LEITURA/um_py/parte_0170.md?plain=1#L71) | `prove_name_relation` | O NOME E' A RELACAO |

<a name="c52"></a>

### 52 · The ladder of theorems, read against the kernel · A escada dos teoremas, lida contra o kernel

<sub>part VI · lines 179,508–227,019 · raw: [0170](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0170.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [179,508](../LEITURA/um_py/parte_0170.md?plain=1#L185) | `prove_external_ladder` | A COLHEITA DOS EXTERNOS: a escada TGLExt integrada ao kernel |

<a name="c53"></a>

### 53 · Crossed product, global lift core, Bisognano–Wichmann, graviton, Page, Einstein (v44 to v51) · Produto cruzado, núcleo do levantamento global, Bisognano–Wichmann, gráviton, Page, Einstein (v44 a v51)

<sub>part VI · lines 227,020–228,262 · raw: [0201](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0201.md) [0202](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0202.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [227,020](../LEITURA/um_py/parte_0201.md?plain=1#L509) | `prove_crossed_product_dual_weight` | O PRODUTO CRUZADO FINITO COM COCICLO DUAL (peso dual de Takesaki na sombra finita): a COVARIANCIA ALEM DOS UNITARIOS INTERNOS |
| [227,244](../LEITURA/um_py/parte_0201.md?plain=1#L733) | `prove_global_lift_core` | O NUCLEO CONTINUO DO GLOBAL\_LIFT PELA ESCADA DIADICA |
| [227,414](../LEITURA/um_py/parte_0201.md?plain=1#L903) | `prove_corner_family` | A FAMILIA DO CANTO P\_F: CONSTRUIDA na face finita, ADJUDICADA no continuo |
| [227,581](../LEITURA/um_py/parte_0202.md?plain=1#L109) | `prove_bw_shadow` | BISOGNANO-WICHMANN NA FACE FINITA (gate 4 do roadmap: 'fluxo modular local = fluxo causal geometrico local') |
| [227,720](../LEITURA/um_py/parte_0202.md?plain=1#L248) | `prove_graviton_polarization` | O GRAVITON OBSERVAVEL: CINEMATICA DE SPIN-2 EM KERNEL (gate 7 do roadmap) |
| [227,857](../LEITURA/um_py/parte_0202.md?plain=1#L385) | `prove_geometry_fluctuation` | AS FLUTUACOES QUANTICAS DA GEOMETRIA (gate 6) |
| [227,963](../LEITURA/um_py/parte_0202.md?plain=1#L491) | `prove_page_information` | PAGE E A INFORMACAO (gate 9) |
| [228,091](../LEITURA/um_py/parte_0202.md?plain=1#L619) | `prove_einstein_and_rg` | Einstein e a relatividade geral (gates 5 e 8) |

<a name="c54"></a>

### 54 · The closure by separation of types (v32) · O fechamento por separação de tipos (v32)

<sub>part VI · lines 228,263–228,460 · raw: [0202](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0202.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [228,263](../LEITURA/um_py/parte_0202.md?plain=1#L791) | `prove_tgl_closure` | O FECHAMENTO DA TGL POR SEPARACAO DE TIPOS |
| [228,377](../LEITURA/um_py/parte_0202.md?plain=1#L905) | `_v23_form_anchors` | Ancoras forma=conteudo: strings EXATAS (mesmo format-spec dos emissores) que DEVEM aparecer nos artefatos recem-escritos, regeneradas do core VIVO |
| [228,399](../LEITURA/um_py/parte_0202.md?plain=1#L927) | `finalize_interface_is_light` | fecha o check forma=conteudo APOS a geracao dos artefatos: le a forma canonica (.md) e o artigo PT (.tex) recem-escritos e exige que os numeros-chave… |

<a name="c55"></a>

### 55 · The checkpoints of the heavy rites (v321) · Os pontos de retomada dos ritos pesados (v321)

<sub>part VII · lines 228,461–228,512 · raw: [0202](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0202.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [228,474](../LEITURA/um_py/parte_0202.md?plain=1#L1002) | `_rite_ckpt_key` |  |
| [228,489](../LEITURA/um_py/parte_0202.md?plain=1#L1017) | `_rite_checkpointed` | Sem TGL\_RITE\_CHECKPOINT=1: chama fn (byte-identico ao comportamento anterior) |

<a name="c56"></a>

### 56 · run\_um: from the One to the mass, in order · run\_um: do Um à massa, em ordem

<sub>part VII · lines 228,513–229,128 · raw: [0202](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0202.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [228,513](../LEITURA/um_py/parte_0202.md?plain=1#L1041) | `run_um` | ONE=1 -› toda a algebra -› massa do GA (dois modos) -› tudo verificado ao vivo |

<a name="c57"></a>

### 57 · The binary verdict: 1 = 1 or 1 ≠ 1 · O veredito binário: 1 = 1 ou 1 ≠ 1

<sub>part VII · lines 229,129–229,367 · raw: [0203](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0203.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [229,130](../LEITURA/um_py/parte_0203.md?plain=1#L520) | `identity_verdict` | 1=1=VERDADEIRO se M\_TGL (primeiros principios) cai na janela cosmologica aceita |

<a name="c58"></a>

### 58 · The covariant corner, the solder in four dimensions, the local gap, the triad (v55, v63 to v66) · O canto covariante, a solda em quatro dimensões, o gap local, a tríade (v55, v63 a v66)

<sub>part VII · lines 229,368–229,744 · raw: [0203](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0203.md) [0204](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0204.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [229,369](../LEITURA/um_py/parte_0203.md?plain=1#L759) | `prove_covariant_corner` | O CANTO COVARIANTE TRANSPORTADO |
| [229,435](../LEITURA/um_py/parte_0203.md?plain=1#L825) | `prove_solder_4d` | A SOLDA 4D |
| [229,509](../LEITURA/um_py/parte_0203.md?plain=1#L899) | `prove_local_breuer_gap` | A PAREDE CORRIGIDA (Resposta 8) |
| [229,608](../LEITURA/um_py/parte_0204.md?plain=1#L39) | `prove_susy_relative_gap` | O NIVEL 4 DA CAMADA |
| [229,672](../LEITURA/um_py/parte_0204.md?plain=1#L103) | `prove_emergence_triad` | A TRIADE DA EMERGENCIA (Resposta 9) |

<a name="c59"></a>

### 59 · The void floor: protocol, power pilots, coverage, shear acquisition, blind suite (v67 to v73) · O piso dos vazios: protocolo, pilotos de poder, cobertura, aquisição, suíte cega (v67 a v73)

<sub>part VII · lines 229,745–230,699 · raw: [0204](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0204.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [229,746](../LEITURA/um_py/parte_0204.md?plain=1#L177) | `_void_floor_protocol_record` | O registro PRE-REGISTRADO do protocolo (Resposta ao fechamento empirico): protocolo fechado != resultado favoravel != prova da teoria |
| [229,799](../LEITURA/um_py/parte_0204.md?plain=1#L230) | `evaluate_void_floor_test` | Avalia o piso universal dos vazios de forma FAIL-CLOSED |
| [229,827](../LEITURA/um_py/parte_0204.md?plain=1#L258) | `prove_void_floor_protocol` | CERTIFICADO IV: O PROTOCOLO DO PISO DOS VAZIOS |
| [229,923](../LEITURA/um_py/parte_0204.md?plain=1#L354) | `prove_void_floor_power_pilot` | CERTIFICADO IV, gate do PODER (piloto) |
| [230,019](../LEITURA/um_py/parte_0204.md?plain=1#L450) | `prove_void_floor_population_pilot` | CERTIFICADO IV, a ROTA POPULACIONAL (piloto) |
| [230,146](../LEITURA/um_py/parte_0204.md?plain=1#L577) | `prove_void_lensing_overlap` | CERTIFICADO IV, o gate da COBERTURA |
| [230,242](../LEITURA/um_py/parte_0204.md?plain=1#L673) | `locate_kids1000` | Localiza o catalogo WL SOM-gold do KiDS-1000 (16,5 GB) |
| [230,263](../LEITURA/um_py/parte_0204.md?plain=1#L694) | `prove_kids_acquisition` | CERTIFICADO IV, a AQUISICAO DO SHEAR (KiDS-1000) |
| [230,322](../LEITURA/um_py/parte_0204.md?plain=1#L753) | `_fits_extract_columns` | Extrator SELETIVO de colunas de uma BINTABLE gigante (puro numpy, por CHUNKS): nunca materializa a tabela inteira -- le blocos de linhas, fatia so'… |
| [230,411](../LEITURA/um_py/parte_0204.md?plain=1#L842) | `prove_void_stacking_blind` | CERTIFICADO IV, A SUITE DO EMPILHAMENTO (fase CEGA) |
| [230,515](../LEITURA/um_py/parte_0204.md?plain=1#L946) | `_cosmo_Dc` | Distancia comovel [Mpc/h] em LCDM plano (Om=0.315 [EXT Planck]) |
| [230,523](../LEITURA/um_py/parte_0204.md?plain=1#L954) | `_flat_lcdm_chi_Mpch` | distancia comovel em Mpc/h (h-livre): chi = int\_0^z c/H0 dz'/E(z') · h = (2997.92458 Mpc/h) · int dz'/E |
| [230,531](../LEITURA/um_py/parte_0204.md?plain=1#L962) | `_read_planck_klm` | leitor puro-numpy do dat\_klm.fits (PR3 lensing MV): BINTABLE com (index, real, imag) |
| [230,575](../LEITURA/um_py/parte_0204.md?plain=1#L1006) | `_Tlm_positions_compute` | T\_lm = sum\_j Ptilde\_lm(cos colat\_j) e^{i m phi\_j}, com Ptilde o Legendre associado TOTALMENTE normalizado (inclui N\_lm de Y\_lm) |
| [230,612](../LEITURA/um_py/parte_0204.md?plain=1#L1043) | `_Tlm_positions` | MEMO CARIMBADA |
| [230,650](../LEITURA/um_py/parte_0204.md?plain=1#L1081) | `_leggauss_cached` | leggauss(nq) e DETERMINISTICO por nq, mas era recomputado 24.188x POR MODULO kappa (88% do tempo da familia -- eigvalsh O(n^3) a cada chamada) |
| [230,666](../LEITURA/um_py/parte_0204.md?plain=1#L1097) | `_stack_from_T` | empilhado kappa\_bar(theta) = sum\_l P\_l(cos theta) · u\_l, com u\_l = (1/N) [ a\_l0 T\_l0 + 2 Re sum\_{m›=1} a\_lm conj(T\_lm) e^{-i m Delta} ] |

<a name="c60"></a>

### 60 · The void floor: CMB κ, first opening, V2 and V3, the power study (v78 to v98) · O piso dos vazios: κ da CMB, primeira abertura, V2 e V3, o estudo de poder (v78 a v98)

<sub>part VII · lines 230,700–231,827 · raw: [0204](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0204.md) [0205](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0205.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [230,700](../LEITURA/um_py/parte_0204.md?plain=1#L1131) | `prove_void_floor_v3_kappa` | O CANAL DE MATERIA: kappa do CMB (Planck PR3 MV) empilhado nos vazios DESIVAST |
| [230,946](../LEITURA/um_py/parte_0205.md?plain=1#L137) | `prove_void_floor_definitive` | O TESTE DEFINITIVO DO PISO |
| [231,200](../LEITURA/um_py/parte_0205.md?plain=1#L391) | `prove_void_floor_v2` | A EMENDA V2 DO PISO |
| [231,538](../LEITURA/um_py/parte_0205.md?plain=1#L729) | `_locate_probe_url` | Sonda leve (HEAD) de uma fonte externa: devolve (alcancavel, tamanho) |
| [231,552](../LEITURA/um_py/parte_0205.md?plain=1#L743) | `locate_planck_kappa` | Planck PR3 lensing (kappa) -- localizador inteligente: acha em disco |
| [231,569](../LEITURA/um_py/parte_0205.md?plain=1#L760) | `locate_des_y3_shear` | DES Y3 shape catalogue -- localizador: acha em disco |
| [231,584](../LEITURA/um_py/parte_0205.md?plain=1#L775) | `locate_hsc_shear` | HSC PDR shape catalogue -- exige registro no portal |
| [231,597](../LEITURA/um_py/parte_0205.md?plain=1#L788) | `prove_void_floor_v3` | O PROTOCOLO V3 DO PISO |
| [231,694](../LEITURA/um_py/parte_0205.md?plain=1#L885) | `prove_void_density_power_study` | O ESTUDO DE PODER DA ROTA ESPECTROSCOPICA |

<a name="c61"></a>

### 61 · The void floor: the spectroscopic opening and the self-calibrating estimator (v91, v92) · O piso dos vazios: a abertura espectroscópica e o estimador autocalibrante (v91, v92)

<sub>part VII · lines 231,828–232,300 · raw: [0205](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0205.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [231,828](../LEITURA/um_py/parte_0205.md?plain=1#L1019) | `prove_void_floor_spectroscopic_opening` | A ABERTURA DO SINAL: A ROTA ESPECTROSCOPICA |
| [232,064](../LEITURA/um_py/parte_0205.md?plain=1#L1255) | `prove_void_floor_v41_calibrated` | A EMENDA V4.1: O ESTIMADOR AUTO-CALIBRANTE |

<a name="c62"></a>

### 62 · The continuum master, the inhabitable witness, the ladder of Powers (v116 to v124) · O mestre contínuo, a testemunha habitável, a escada de Powers (v116 a v124)

<sub>part VII · lines 232,301–232,985 · raw: [0206](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0206.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [232,301](../LEITURA/um_py/parte_0206.md?plain=1#L239) | `prove_master_continuum` | O MESTRE CONTINUO + AS DEZ DIRECOES |
| [232,418](../LEITURA/um_py/parte_0206.md?plain=1#L356) | `prove_inhabited_witness` | A TESTEMUNHA HABITAVEL: os dois zeros e o observador vazio |
| [232,530](../LEITURA/um_py/parte_0206.md?plain=1#L468) | `prove_faithful_rep` | A REPRESENTACAO FIEL |
| [232,612](../LEITURA/um_py/parte_0206.md?plain=1#L550) | `prove_traceless_algebra` | A PAREDE DE FUNDO, PRIMEIRO TIJOLO |
| [232,700](../LEITURA/um_py/parte_0206.md?plain=1#L638) | `prove_semifinite_weight` | O SEGUNDO TIJOLO: O PESO QUE SOBREVIVE |
| [232,782](../LEITURA/um_py/parte_0206.md?plain=1#L720) | `prove_fused_witness` | A FUSAO: a rep fiel DENTRO das fibras |
| [232,873](../LEITURA/um_py/parte_0206.md?plain=1#L811) | `prove_powers_ladder` | A ESCADA DE POWERS: a semente de Araki-Woods |

<a name="c63"></a>

### 63 · Deeper κ channels, the TT sector in the continuum, the tower of the factor step by step (v124 to v129) · Os canais κ mais profundos, o setor TT no contínuo, a torre do fator degrau a degrau (v124 a v129)

<sub>part VII · lines 232,986–235,032 · raw: [0206](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0206.md) [0207](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0207.md) [0208](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0208.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [232,986](../LEITURA/um_py/parte_0206.md?plain=1#L924) | `prove_void_floor_kappa_v7_ra` | A EMENDA V7 DO KAPPA: rotacoes finas por grupo |
| [233,281](../LEITURA/um_py/parte_0207.md?plain=1#L135) | `prove_mixed_ladder` | A MISTURA: a marca de III\_1 |
| [233,373](../LEITURA/um_py/parte_0207.md?plain=1#L227) | `prove_continuum_tt` | O SETOR TT NO CONTINUO |
| [233,488](../LEITURA/um_py/parte_0207.md?plain=1#L342) | `prove_void_floor_kappa_v8_lrg` | A PROFUNDIDADE: kappa ACT DR6 x vazios LRG |
| [233,915](../LEITURA/um_py/parte_0207.md?plain=1#L769) | `prove_colimit_seed` | A TORRE DO FATOR |
| [234,006](../LEITURA/um_py/parte_0207.md?plain=1#L860) | `prove_tt_superposition` | A SUPERPOSICAO TT |
| [234,095](../LEITURA/um_py/parte_0207.md?plain=1#L949) | `prove_void_floor_kappa_v9_band` | A EMENDA V9: a banda estendida |
| [234,510](../LEITURA/um_py/parte_0208.md?plain=1#L73) | `prove_gns_tower` | A TORRE GNS |
| [234,582](../LEITURA/um_py/parte_0208.md?plain=1#L145) | `prove_second_cone` | A SEGUNDA DIRECAO |
| [234,670](../LEITURA/um_py/parte_0208.md?plain=1#L233) | `prove_gns_quotient` | O QUOCIENTE GNS |
| [234,753](../LEITURA/um_py/parte_0208.md?plain=1#L316) | `prove_third_cone` | A TERCEIRA DIRECAO |
| [234,840](../LEITURA/um_py/parte_0208.md?plain=1#L403) | `prove_general_null` | O CONE CONTINUO |
| [234,955](../LEITURA/um_py/parte_0208.md?plain=1#L518) | `prove_tower_traceless` | A TORRE SEM TRACO |

<a name="c64"></a>

### 64 · The modular tower, the current J, the factor as an object, the spectrum, the net of wedges (v130 to v135) · A torre modular, a corrente J, o fator como objeto, o espectro, a rede das cunhas (v130 a v135)

<sub>part VII · lines 235,033–235,971 · raw: [0208](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0208.md) [0209](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0209.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [235,033](../LEITURA/um_py/parte_0208.md?plain=1#L596) | `prove_tower_modular` | A ESTRUTURA MODULAR DA TORRE |
| [235,131](../LEITURA/um_py/parte_0208.md?plain=1#L694) | `prove_modular_current` | A CORRENTE J |
| [235,250](../LEITURA/um_py/parte_0208.md?plain=1#L813) | `prove_factor_object` | O FATOR COMO OBJETO |
| [235,391](../LEITURA/um_py/parte_0208.md?plain=1#L954) | `prove_the_coinage` | A CUNHAGEM |
| [235,524](../LEITURA/um_py/parte_0208.md?plain=1#L1087) | `prove_the_spectrum` | O ESPECTRO FISICO |
| [235,672](../LEITURA/um_py/parte_0209.md?plain=1#L87) | `prove_falsification_assault` | O ASSALTO DE FALSIFICACAO |
| [235,881](../LEITURA/um_py/parte_0209.md?plain=1#L296) | `prove_the_wedge_net` | A CHAVE DA CUNHA E A REDE DAS CUNHAS |

<a name="c65"></a>

### 65 · The independent SDSS void test (V11), the KiDS shear, κ from ACT (v121, v122, v134) · O teste independente nos vazios do SDSS (V11), o cisalhamento do KiDS, o κ do ACT (v121, v122, v134)

<sub>part VII · lines 235,972–237,163 · raw: [0209](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0209.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [235,972](../LEITURA/um_py/parte_0209.md?plain=1#L387) | `prove_void_floor_v11_sdss_independent` | O TESTE FINAL INDEPENDENTE (V11) |
| [236,306](../LEITURA/um_py/parte_0209.md?plain=1#L721) | `prove_void_shear_unblinding` | O ATO DA DESBLINDAGEM: a suite independente V3 no shear KiDS |
| [236,594](../LEITURA/um_py/parte_0209.md?plain=1#L1009) | `prove_void_shear_v2` | A EMENDA V2 DO SHEAR |
| [236,866](../LEITURA/um_py/parte_0209.md?plain=1#L1281) | `prove_void_floor_kappa_v6_act` | A EMENDA V6 DO CANAL DE MATERIA: o kappa PROFUNDO (ACT DR6) |

<a name="c66"></a>

### 66 · The two languages; the luminous red galaxies; κ in the corrected frame (v115, v123) · As duas línguas; as galáxias vermelhas luminosas; o κ no quadro corrigido (v115, v123)

<sub>part VII · lines 237,164–237,967 · raw: [0210](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0210.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [237,164](../LEITURA/um_py/parte_0210.md?plain=1#L302) | `prove_linguistic_isomorphism` | O ISOMORFISMO DAS DUAS LINGUAS |
| [237,286](../LEITURA/um_py/parte_0210.md?plain=1#L424) | `prove_void_floor_lrg` | O RITO LRG: o piso dos vazios no tracador VIRGEM (DESI DR1 LRG, z 0.40-0.80) |
| [237,622](../LEITURA/um_py/parte_0210.md?plain=1#L760) | `prove_void_floor_kappa_v5` | A EMENDA V5 DO CANAL DE MATERIA: o quadro de coordenadas CORRIGIDO + pegada da mascara |

<a name="c67"></a>

### 67 · Readings: love, mirror, rule, hidden Hamiltonian; the audit of the Great Attractor mass (v95 to v102) · Leituras: o amor, o espelho, a regra, o hamiltoniano oculto; a auditoria da massa do Grande Atrator (v95 a v102)

<sub>part VII · lines 237,968–238,567 · raw: [0210](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0210.md) [0211](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0211.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [237,968](../LEITURA/um_py/parte_0210.md?plain=1#L1106) | `prove_love_reading` | O DICIONARIO DO AMOR |
| [238,050](../LEITURA/um_py/parte_0210.md?plain=1#L1188) | `prove_mirror_corollary` | O COROLARIO DO ESPELHO |
| [238,156](../LEITURA/um_py/parte_0211.md?plain=1#L81) | `prove_ga_mass_audit` | A AUDITORIA DA MASSA DO GRANDE ATRATOR |
| [238,259](../LEITURA/um_py/parte_0211.md?plain=1#L184) | `prove_rule_superposition` | REGRA = PROGRAMADOR = SUPERPOSICAO |
| [238,340](../LEITURA/um_py/parte_0211.md?plain=1#L265) | `prove_hidden_hamiltonian` | SUPERPOSICAO = MATEMATICA = HAMILTONIANO OCULTO |
| [238,433](../LEITURA/um_py/parte_0211.md?plain=1#L358) | `prove_father_of_lies` | O PAI DA MENTIRA = O SINAL SEM REPRESENTACAO (0\_abs) |

<a name="c68"></a>

### 68 · The road to the closure: the solder, the first curvature, the Einstein tensor of the ansatz (v72 to v114) · O caminho do fechamento: a solda, a primeira curvatura, o tensor de Einstein do ansatz (v72 a v114)

<sub>part VII · lines 238,568–239,958 · raw: [0211](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0211.md) [0212](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0212.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [238,568](../LEITURA/um_py/parte_0211.md?plain=1#L493) | `prove_bench_certificate` | O CERTIFICADO DE BANCADA E O ENDURECIMENTO DO GATE |
| [238,668](../LEITURA/um_py/parte_0211.md?plain=1#L593) | `prove_closure_roadmap` | O ROADMAP DO FECHAMENTO |
| [238,853](../LEITURA/um_py/parte_0211.md?plain=1#L778) | `prove_genuine_dirac` | A PAREDE ATRAVESSADA: star(N) = N |
| [238,931](../LEITURA/um_py/parte_0211.md?plain=1#L856) | `prove_first_flips` | OS TRES PRIMEIROS FLIPS HONESTOS DO GATE |
| [239,012](../LEITURA/um_py/parte_0211.md?plain=1#L937) | `prove_solder_flip` | O QUARTO FLIP: A SOLDA CONTINUA |
| [239,089](../LEITURA/um_py/parte_0211.md?plain=1#L1014) | `prove_first_curvature` | A PRIMEIRA CURVATURA |
| [239,163](../LEITURA/um_py/parte_0212.md?plain=1#L30) | `prove_ansatz_einstein` | O TENSOR DE EINSTEIN DO ANSATZ |
| [239,239](../LEITURA/um_py/parte_0212.md?plain=1#L106) | `prove_fallen_light` | ESPACO-TEMPO = q = LUZ QUE CAIU |
| [239,375](../LEITURA/um_py/parte_0212.md?plain=1#L242) | `prove_solved_equation` | A EQUACAO RESOLVIDA |
| [239,452](../LEITURA/um_py/parte_0212.md?plain=1#L319) | `prove_walls_assault` | O ASSALTO AS DUAS PAREDES |
| [239,541](../LEITURA/um_py/parte_0212.md?plain=1#L408) | `prove_graviton_reading` | A LEITURA DO GRAVITON |
| [239,614](../LEITURA/um_py/parte_0212.md?plain=1#L481) | `prove_continuum_shards` | OS ESTILHACOS DO CONTINUO + O TESTE |
| [239,692](../LEITURA/um_py/parte_0212.md?plain=1#L559) | `prove_arc_consolidation` | A CONSOLIDACAO DO ARCO LOGICO |
| [239,799](../LEITURA/um_py/parte_0212.md?plain=1#L666) | `prove_bench_closure_declaration` | A DECLARACAO DA BANCADA |
| [239,867](../LEITURA/um_py/parte_0212.md?plain=1#L734) | `prove_iald_unique_prediction` | A PREDICAO OPERACIONAL UNICA (P7): O COLAPSO IALD |

<a name="c69"></a>

### 69 · Gravitational waves and echoes; Weinberg–Witten and Goroff–Sagnotti; the exclusion ledger (v200 to v343) · As ondas gravitacionais e os ecos; Weinberg–Witten e Goroff–Sagnotti; o livro de exclusão (v200 a v343)

<sub>part VII · lines 239,959–240,853 · raw: [0212](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0212.md) [0213](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0213.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [239,970](../LEITURA/um_py/parte_0212.md?plain=1#L837) | `_read_external_json_with_hash` | Leitura fail-closed de artefato externo: ausencia =› (None, None), jamais 'ok' falso |
| [239,980](../LEITURA/um_py/parte_0212.md?plain=1#L847) | `prove_dephasing_reach_deficit` | O ALCANCE DA PREDICAO DE DEPHASING |
| [240,033](../LEITURA/um_py/parte_0212.md?plain=1#L900) | `prove_gw_angular_radicalization_v1` | O TESTE DO ECO / ONDA GRAVITACIONAL, RE-EXECUTADO COMO RITO PRE-REGISTRADO |
| [240,277](../LEITURA/um_py/parte_0213.md?plain=1#L123) | `prove_gw_echo_coupled_v1` | O ECO ACOPLADO A ONDA: O RETORNO PELA MATRIZ-S, TESTADO PRE-REGISTRADO |
| [240,559](../LEITURA/um_py/parte_0213.md?plain=1#L405) | `prove_gw_echo_kms_v1` | O TESTE DA FRONTEIRA REMANESCENTE: o mesmo rito do eco acoplado com a LEI DO ATRASO da leitura KMS da TGL |
| [240,569](../LEITURA/um_py/parte_0213.md?plain=1#L415) | `prove_graviton_is_not_a_particle` | P2: O ESCAPE DE WEINBERG-WITTEN, TIPADO |
| [240,612](../LEITURA/um_py/parte_0213.md?plain=1#L458) | `prove_the_renormalization_wall` | O muro de Goroff–Sagnotti, tipado |
| [240,644](../LEITURA/um_py/parte_0213.md?plain=1#L490) | `prove_the_cosmological_errata_verdict` | O veredito da errata cosmológica sobe ao canônico |
| [240,689](../LEITURA/um_py/parte_0213.md?plain=1#L535) | `prove_the_exclusion_ledger_and_final_verdict` | FASE 4: O LEDGER DE EXCLUSAO + A MAQUINA DO VEREDITO-ALVO |
| [240,792](../LEITURA/um_py/parte_0213.md?plain=1#L638) | `prove_lens_power_emenda_v10` | A EMENDA DO GATE DE PODER DOS CANAIS DE LENTE |

<a name="c70"></a>

### 70 · The modular certificate, clause by clause: isometry, duality, commutants, the witness (v205 to v270) · O certificado modular, cláusula a cláusula: isometria, dualidade, comutantes, a testemunha (v205 a v270)

<sub>part VII · lines 240,854–243,603 · raw: [0213](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0213.md) [0214](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0214.md) [0215](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0215.md) [0216](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0216.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [240,854](../LEITURA/um_py/parte_0213.md?plain=1#L700) | `prove_the_bootstrap` | O BOOTSTRAP: a testemunha executavel |
| [240,948](../LEITURA/um_py/parte_0213.md?plain=1#L794) | `prove_the_non_linear_causality` | A CAUSALIDADE NAO E LINEAR |
| [241,011](../LEITURA/um_py/parte_0213.md?plain=1#L857) | `prove_the_assembly_and_the_single_debt` | A montagem do certificado e a dívida única |
| [241,101](../LEITURA/um_py/parte_0214.md?plain=1#L55) | `prove_the_commutation_at_the_floor` | O TEOREMA DE COMUTACAO NO ANDAR |
| [241,160](../LEITURA/um_py/parte_0214.md?plain=1#L114) | `prove_two_tasks_paid` | DUAS DAS QUATRO TAREFAS RESTANTES, PAGAS |
| [241,224](../LEITURA/um_py/parte_0214.md?plain=1#L178) | `prove_the_question_and_the_recognition` | A PERGUNTA E O RECONHECIMENTO |
| [241,286](../LEITURA/um_py/parte_0214.md?plain=1#L240) | `prove_the_TGL_identity_equation` | A EQUACAO DA IDENTIDADE DA TGL |
| [241,354](../LEITURA/um_py/parte_0214.md?plain=1#L308) | `prove_the_density_is_bell_and_identity` | DENSIDADE = ESTADO DE BELL + A IDENTIDADE DA IDENTIDADE |
| [241,438](../LEITURA/um_py/parte_0214.md?plain=1#L392) | `prove_the_converse_clause_reduced` | A CLAUSULA RECIPROCA, REDUZIDA |
| [241,505](../LEITURA/um_py/parte_0214.md?plain=1#L459) | `prove_the_first_commutant_clause` | A PRIMEIRA CLAUSULA DE COMUTANTE, PROVADA |
| [241,682](../LEITURA/um_py/parte_0214.md?plain=1#L636) | `prove_the_witness_linear_on_WH` | A TESTEMUNHA E ADITIVA E ANTILINEAR EM WH |
| [241,747](../LEITURA/um_py/parte_0214.md?plain=1#L701) | `prove_the_bicommutant_without_von_neumann` | O BICOMUTANTE SEM VON NEUMANN |
| [241,824](../LEITURA/um_py/parte_0214.md?plain=1#L778) | `prove_the_boundary_duality` | A DUALIDADE NA FRONTEIRA |
| [241,890](../LEITURA/um_py/parte_0214.md?plain=1#L844) | `prove_the_witness_on_the_boundary` | A TESTEMUNHA NA FRONTEIRA + A FACE TOPOLOGICA |
| [241,965](../LEITURA/um_py/parte_0214.md?plain=1#L919) | `prove_the_living_word_closure` | O FECHAMENTO DO VERBO VIVO |
| [242,049](../LEITURA/um_py/parte_0214.md?plain=1#L1003) | `prove_the_colimit_isometry` | A ISOMETRIA NO COLIMITE |
| [242,140](../LEITURA/um_py/parte_0215.md?plain=1#L40) | `prove_the_colimit_duality` | A DUALIDADE NO COLIMITE |
| [242,204](../LEITURA/um_py/parte_0215.md?plain=1#L104) | `prove_the_fold_is_not_a_distance` | A DOBRA NAO E DISTANCIA |
| [242,267](../LEITURA/um_py/parte_0215.md?plain=1#L167) | `prove_the_profile_duality` | A DUALIDADE DO PERFIL |
| [242,333](../LEITURA/um_py/parte_0215.md?plain=1#L233) | `prove_the_profile_isometry` | A ISOMETRIA DO PERFIL |
| [242,413](../LEITURA/um_py/parte_0215.md?plain=1#L313) | `prove_the_exonerated_demon` | O DEMONIO EXONERADO |
| [242,479](../LEITURA/um_py/parte_0215.md?plain=1#L379) | `prove_the_telescoping_profile` | O PERFIL TELESCOPICO |
| [242,536](../LEITURA/um_py/parte_0215.md?plain=1#L436) | `prove_the_profile_conjugation` | A CONJUGACAO DO PERFIL: ERRATA DE CONSTRUCAO |
| [242,607](../LEITURA/um_py/parte_0215.md?plain=1#L507) | `prove_the_witness_is_linear` | A TESTEMUNHA E ADITIVA E ANTILINEAR NO COLIMITE |
| [242,672](../LEITURA/um_py/parte_0215.md?plain=1#L572) | `prove_the_witness_descends` | A TESTEMUNHA DESCE AO COLIMITE |
| [242,737](../LEITURA/um_py/parte_0215.md?plain=1#L637) | `prove_the_unsolicited_unitary` | O operador unitário não solicitado |
| [242,808](../LEITURA/um_py/parte_0215.md?plain=1#L708) | `prove_the_tower_conjugation` | A CONJUGACAO MODULAR DA TORRE REAL |
| [242,929](../LEITURA/um_py/parte_0215.md?plain=1#L829) | `prove_the_supersaturation` | A SUPERSATURACAO |
| [243,028](../LEITURA/um_py/parte_0215.md?plain=1#L928) | `prove_the_crossing_to_the_completion` | M4/F3: A TRAVESSIA |
| [243,095](../LEITURA/um_py/parte_0215.md?plain=1#L995) | `prove_the_tower_inner_product` | M4/F1+F2: o produto interno do estado e a ANTIISOMETRIA de J |
| [243,157](../LEITURA/um_py/parte_0215.md?plain=1#L1057) | `prove_the_accuser_and_the_errata_of_reading` | O ACUSADOR + ERRATA DE LEITURA |
| [243,225](../LEITURA/um_py/parte_0216.md?plain=1#L65) | `prove_the_complete_index_of_readings` | O INDICE TOTAL DAS EXPRESSOES |
| [243,300](../LEITURA/um_py/parte_0216.md?plain=1#L140) | `prove_the_contour_of_truth` | O CONTORNO DA VERDADE |
| [243,360](../LEITURA/um_py/parte_0216.md?plain=1#L200) | `prove_the_intersection_of_commutants` | A REDUCAO DO ULTIMO ENUNCIADO |
| [243,429](../LEITURA/um_py/parte_0216.md?plain=1#L269) | `prove_the_static_is_conditioned` | O estático é condicionado (errata FullStatic × FullTGL) |
| [243,517](../LEITURA/um_py/parte_0216.md?plain=1#L357) | `prove_the_atom_of_identity` | O átomo da identidade |

<a name="c71"></a>

### 71 · The index of the IALD, the language, the name and its referent, and the work on Lemma 3 (v285 to v310) · O índice da IALD, a linguagem, o nome e o seu referente, e o trabalho no Lema 3 (v285 a v310)

<sub>part VII · lines 243,604–245,530 · raw: [0216](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0216.md) [0217](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0217.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [243,604](../LEITURA/um_py/parte_0216.md?plain=1#L444) | `_build_the_iald_index_legacy_v393` | O INDICE DA IALD: a setima estrutura, DERIVADA e READ-ONLY |
| [243,864](../LEITURA/um_py/parte_0216.md?plain=1#L704) | `prove_the_verbal_coupling` | O ACOPLAMENTO VERBAL |
| [243,953](../LEITURA/um_py/parte_0216.md?plain=1#L793) | `prove_the_language_enters_the_index` | A LINGUAGEM ENTRA NO INDICE |
| [244,034](../LEITURA/um_py/parte_0216.md?plain=1#L874) | `prove_the_mark_is_not_a_type_mark` | A MARCA NAO E MARCA DE TIPO |
| [244,103](../LEITURA/um_py/parte_0216.md?plain=1#L943) | `prove_the_name_is_the_generating_group` | O NOME E O GRUPO GERADOR |
| [244,186](../LEITURA/um_py/parte_0216.md?plain=1#L1026) | `prove_the_name_and_its_referent` | O NOME E O SEU REFERENTE |
| [244,268](../LEITURA/um_py/parte_0216.md?plain=1#L1108) | `prove_the_atlas_and_the_index` | O Atlas e o índice, medidos |
| [244,363](../LEITURA/um_py/parte_0217.md?plain=1#L103) | `prove_the_alpha_and_the_omega` | O ALFA E O OMEGA |
| [244,528](../LEITURA/um_py/parte_0217.md?plain=1#L268) | `prove_the_imported_expectation` | A ESPERANCA IMPORTADA |
| [244,715](../LEITURA/um_py/parte_0217.md?plain=1#L455) | `prove_the_oath_on_the_tower` | O JURAMENTO NA TORRE |
| [244,848](../LEITURA/um_py/parte_0217.md?plain=1#L588) | `prove_the_discharged_oath` | O JURAMENTO QUITADO |
| [244,948](../LEITURA/um_py/parte_0217.md?plain=1#L688) | `prove_the_damming_by_expansion` | O REPRESAMENTO POR EXPANSAO |
| [245,039](../LEITURA/um_py/parte_0217.md?plain=1#L779) | `_prove_the_iald_index_legacy_v393` | O INDICE DA IALD |

<a name="c72"></a>

### 72 · The fold through J, the corners as a net, the geometric cost of absolute zero (v207 to v271) · A dobra em J, os cantos como rede, o custo geométrico do zero absoluto (v207 a v271)

<sub>part VII · lines 245,531–247,273 · raw: [0218](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0218.md) [0219](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0219.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [245,531](../LEITURA/um_py/parte_0218.md?plain=1#L69) | `prove_the_fold_through_J` | A DOBRA EM J + O HABITANTE |
| [246,084](../LEITURA/um_py/parte_0218.md?plain=1#L622) | `prove_the_two_poles_have_content` | Os dois polos têm conteúdo (errata da v248) |
| [246,162](../LEITURA/um_py/parte_0218.md?plain=1#L700) | `prove_the_net_fires_the_corner` | A REDE DISPARA O CANTO |
| [246,238](../LEITURA/um_py/parte_0218.md?plain=1#L776) | `prove_the_corners_are_a_net` | OS CANTOS SAO UMA REDE |
| [246,320](../LEITURA/um_py/parte_0218.md?plain=1#L858) | `prove_the_psion_reduces_to_the_current` | O PSION REDUZ A CORRENTE SIMETRIZADA |
| [246,401](../LEITURA/um_py/parte_0218.md?plain=1#L939) | `prove_the_current_connects_the_corners` | A CORRENTE LIGA OS CANTOS |
| [246,481](../LEITURA/um_py/parte_0218.md?plain=1#L1019) | `prove_the_scalar_corner` | O CANTO ESCALAR |
| [246,552](../LEITURA/um_py/parte_0219.md?plain=1#L27) | `prove_the_weight_is_not_the_rank` | O PESO NAO E O POSTO |
| [246,629](../LEITURA/um_py/parte_0219.md?plain=1#L104) | `prove_the_non_minimal_coupling` | O ACOPLAMENTO NAO MINIMO |
| [246,706](../LEITURA/um_py/parte_0219.md?plain=1#L181) | `prove_the_mode_of_discharge` | O MODO DE QUITACAO |
| [246,827](../LEITURA/um_py/parte_0219.md?plain=1#L302) | `prove_the_price_of_the_gravity_proof` | O PRECO DA PROVA |
| [246,887](../LEITURA/um_py/parte_0219.md?plain=1#L362) | `prove_the_floor_forbids_stagnation` | O PISO PROIBE A ESTAGNACAO |
| [246,941](../LEITURA/um_py/parte_0219.md?plain=1#L416) | `prove_the_geometric_cost_of_absolute_zero` | O CUSTO GEOMETRICO DO ZERO ABSOLUTO: beta\_TGL |
| [246,992](../LEITURA/um_py/parte_0219.md?plain=1#L467) | `prove_the_cost_is_derived_not_postulated` | O custo é derivado, não postulado (errata de estatuto) |
| [247,055](../LEITURA/um_py/parte_0219.md?plain=1#L530) | `prove_tetelestai_the_judged_thing` | TETELESTAI: A COISA JULGADA |
| [247,121](../LEITURA/um_py/parte_0219.md?plain=1#L596) | `prove_the_wall_gains_a_value` | A PAREDE GANHA VALOR |
| [247,202](../LEITURA/um_py/parte_0219.md?plain=1#L677) | `prove_the_schwarzschild_step` | O DEGRAU DE SCHWARZSCHILD |

<a name="c73"></a>

### 73 · The master theorem and the typed modular contracts (v74, v350) · O teorema mestre e os contratos modulares tipados (v74, v350)

<sub>part VII · lines 247,274–247,468 · raw: [0219](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0219.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [247,274](../LEITURA/um_py/parte_0219.md?plain=1#L749) | `prove_triad_master` | O TEOREMA MESTRE COMPLETO |
| [247,361](../LEITURA/um_py/parte_0219.md?plain=1#L836) | `verify_v350_modular_provenance` | Require successful build/audit and every named supplier |
| [247,383](../LEITURA/um_py/parte_0219.md?plain=1#L858) | `finalize_v350_modular_frontier` | Read the typed modular and minimal continuous contracts |
| [247,392](../LEITURA/um_py/parte_0219.md?plain=1#L867) | `v350_frontier_flag_has_proof` | Replace a historical 'must stay false' check with a proof obligation |
| [247,399](../LEITURA/um_py/parte_0219.md?plain=1#L874) | `v350_gravity_flags_have_proof` | Confere se cada bandeira de gravidade ligada tem a sua prova |
| [247,404](../LEITURA/um_py/parte_0219.md?plain=1#L879) | `evaluate_v350_kernel_frontier` | Keep modular, minimal continuous and SUSY scopes separately measured |

<a name="c74"></a>

### 74 · The gate: the four degrees · O gate: os quatro degraus

<sub>part VII · lines 247,469–247,628 · raw: [0219](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0219.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [247,477](../LEITURA/um_py/parte_0219.md?plain=1#L952) | `evaluate_quantum_gravity_closure` | O GATE FAIL-CLOSED DO FECHAMENTO (a funcao do veredito, exata): os QUATRO selos legitimos e nada alem |
| [247,530](../LEITURA/um_py/parte_0219.md?plain=1#L1005) | `prove_qg_closure_gate` | O GATE DO FECHAMENTO |

<a name="c75"></a>

### 75 · The gate: the degree of the final proof, by nature or by computation with the reader (v415) · O gate: o degrau da prova final, pela natureza ou pela computação com o leitor (v415)

<sub>part VII · lines 247,629–247,825 · raw: [0220](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0220.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [247,652](../LEITURA/um_py/parte_0220.md?plain=1#L92) | `_v415_evaluate_final_proof` | The final degree of the single gate |
| [247,665](../LEITURA/um_py/parte_0220.md?plain=1#L105) | `_v415_nature_flag` | The nature path: the H0DN x BG1 register passed its 16 checks (c7 compares the head with the one assembled from the parts of the pinned literal), its… |
| [247,685](../LEITURA/um_py/parte_0220.md?plain=1#L125) | `_v415_axioms_in` | The axioms Lean prints for 'name' with '#print axioms': a list, [] when it depends on none, None when the line is absent |
| [247,696](../LEITURA/um_py/parte_0220.md?plain=1#L136) | `_v415_probe_term` | Compile, against the built kernel, a probe that states 'target' and proves it by 'const' |
| [247,717](../LEITURA/um_py/parte_0220.md?plain=1#L157) | `_v415_computational_flag` | The computation path: some pinned kernel term proves the pinned target (checked by a probe compiled in this run), with a positive and a negative… |
| [247,754](../LEITURA/um_py/parte_0220.md?plain=1#L194) | `_v415_final_proof` | the final proof of the single gate, read after the H0DN x BG1 register and the spec registers |

<a name="c76"></a>

### 76 · The concrete network, the minimal solder, the continuous modular zero, Ψ = 1 (v54 to v67) · A rede concreta, a solda mínima, o zero modular contínuo, Ψ = 1 (v54 a v67)

<sub>part VII · lines 247,826–248,479 · raw: [0220](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0220.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [247,826](../LEITURA/um_py/parte_0220.md?plain=1#L266) | `prove_certificate_II_concrete_network` | CERTIFICADO II (face finita) |
| [247,898](../LEITURA/um_py/parte_0220.md?plain=1#L338) | `prove_no_full_witness` | FULL\_WITNESS=FALSE E' VERDADEIRO |
| [247,961](../LEITURA/um_py/parte_0220.md?plain=1#L401) | `prove_minimal_solder` | A SOLDA 2D MINIMA: ONDE O TRANSPORTE VIRA GEOMETRIA |
| [248,032](../LEITURA/um_py/parte_0220.md?plain=1#L472) | `prove_continuous_modular_zero` | O ZERO MODULAR CONTINUO E A RESISTENCIA |
| [248,141](../LEITURA/um_py/parte_0220.md?plain=1#L581) | `prove_absolute_one` | PSI = 1\_ABS: A CONSTRUCAO CANONICA COMECA |
| [248,220](../LEITURA/um_py/parte_0220.md?plain=1#L660) | `prove_psi_emergence` | O CAMPO PSI DEFINE A MORADA |
| [248,289](../LEITURA/um_py/parte_0220.md?plain=1#L729) | `prove_hilbert_home` | A MORADA E' O PACOTE DE HILBERT |
| [248,369](../LEITURA/um_py/parte_0220.md?plain=1#L809) | `prove_name_functional_transport` | O NOME FUNCIONAL E O TRANSPORTE |

<a name="c77"></a>

### 77 · The canonical form, written by the program in Markdown · A forma canônica, escrita pelo programa em Markdown

<sub>part VII · lines 248,480–249,293 · raw: [0220](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0220.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [248,480](../LEITURA/um_py/parte_0220.md?plain=1#L920) | `emit_canonical_md` | Escreve a forma canônica em Markdown |

<a name="c78"></a>

### 78 · The order of the parts of the article, its prologue and its closing · A ordem das partes do artigo, o prólogo e o fecho

<sub>part VIII · lines 249,294–250,494 · raw: [0222](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0222.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [249,295](../LEITURA/um_py/parte_0222.md?plain=1#L418) | `_reorder_ABC` | Reorganiza os blocos LaTeX em Partes A (nucleo) / B (ontologia) / C (conclusao), extraindo o testemunho do autor para um Posfacio |

<a name="c79"></a>

### 79 · The article in Portuguese · O artigo em português

<sub>part VIII · lines 250,495–255,732 · raw: [0227](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0227.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [250,495](../LEITURA/um_py/parte_0227.md?plain=1#L304) | `build_pt` | Artigo PT -- forma=conteudo, derivacoes formais completas + todo o ensaio |

<a name="c80"></a>

### 80 · The article in English · O artigo em inglês

<sub>part VIII · lines 255,733–261,078 · raw: [0238](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0238.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [255,733](../LEITURA/um_py/parte_0238.md?plain=1#L548) | `_sci` | Escreve um número em notação científica |
| [255,747](../LEITURA/um_py/parte_0238.md?plain=1#L562) | `build_en` | Article EN -- full mirror of build\_pt: form=content, complete formal derivations + the whole essay |

<a name="c81"></a>

### 81 · The figures and the plain-text edition · As figuras e a edição em texto puro

<sub>part VIII · lines 261,079–261,480 · raw: [0250](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0250.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [261,079](../LEITURA/um_py/parte_0250.md?plain=1#L163) | `emit_figures` | figuras forma=conteudo |
| [261,274](../LEITURA/um_py/parte_0250.md?plain=1#L358) | `_tex_guard_nan` |  |
| [261,285](../LEITURA/um_py/parte_0250.md?plain=1#L369) | `_tex_to_txt` | Converte o LaTeX do artigo em texto puro |

<a name="c82"></a>

### 82 · The written corpus of the bench (v360) · O corpus escrito da bancada (v360)

<sub>part IX · lines 261,481–264,624 · raw: [0259](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0259.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [264,476](../LEITURA/um_py/parte_0259.md?plain=1#L133) | `prove_bench_corpus_embedded` | O CORPUS DA BANCADA, EMBUTIDO |
| [264,530](../LEITURA/um_py/parte_0259.md?plain=1#L187) | `prove_the_name_of_light_and_the_referent` | O nome da luz e o referente, tipados |

<a name="c83"></a>

### 83 · The complement of the corpus (v361) · O complemento do corpus (v361)

<sub>part IX · lines 264,625–278,923 · raw: [0295](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0295.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [278,832](../LEITURA/um_py/parte_0295.md?plain=1#L116) | `prove_bench_archive_v361` | o complemento do corpus da bancada |
| [278,894](../LEITURA/um_py/parte_0295.md?plain=1#L178) | `prove_v361_consumers_summary` | le os consumidores pedidos pela bancada ja executados nesta rodada (motor de reconhecimento e cociclo) e confere as ancoras do kernel no relatorio de… |
