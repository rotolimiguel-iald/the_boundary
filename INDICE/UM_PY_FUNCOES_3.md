<!-- INDICE · gerado por tools/custodia_g1/indice_um_py.py; não editar · selo v420 -->
# The functions of um.py (v420), page 3 of 3 · As funções do um.py

[README](../README.md) · [index · índice](README.md) · [um.py I–XI](UM_PY.md) · [um.py XII–XIV](UM_PY_2.md) · [subjects · assuntos](ASSUNTOS.md) · functions · funções [1](UM_PY_FUNCOES_1.md) [2](UM_PY_FUNCOES_2.md) **3** · registers · registros [1](UM_PY_REGISTROS_1.md) [2](UM_PY_REGISTROS_2.md) · repository · repositório [1](REPOSITORIO.md) [2](REPOSITORIO_2.md) [3](REPOSITORIO_3.md) · README [1](README_PARTE_1.md) [2](README_PARTE_2.md) [3](README_PARTE_3.md) [4](README_PARTE_4.md)

<sub>Raw, for readers that open one URL at a time · *em texto puro, para quem abre uma URL por vez*: [README.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README.md) · [UM_PY.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY.md) · [UM_PY_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_2.md) · [ASSUNTOS.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/ASSUNTOS.md) · [UM_PY_FUNCOES_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_FUNCOES_1.md) · [UM_PY_FUNCOES_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_FUNCOES_2.md) · [UM_PY_REGISTROS_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_REGISTROS_1.md) · [UM_PY_REGISTROS_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_REGISTROS_2.md) · [REPOSITORIO.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO.md) · [REPOSITORIO_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO_2.md) · [REPOSITORIO_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO_3.md) · [README_PARTE_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_1.md) · [README_PARTE_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_2.md) · [README_PARTE_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_3.md) · [README_PARTE_4.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_4.md)</sub>

Every function and class of the first level of `um.py`, in the order of the file, with the line where it begins and the title its own docstring gives. *Cada função e classe de primeiro nível do `um.py`, na ordem do arquivo, com a linha em que começa e o título que a própria docstring dá.*

<a name="c125"></a>

### 125 · v384 · the quantum pillar, on the GPU · v384 · o pilar quântico, na GPU

<sub>part XI · lines 414,190–414,616 · raw: [0456](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0456.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [414,210](../LEITURA/um_py/parte_0456.md?plain=1#L207) | `_qp_dir` |  |
| [414,214](../LEITURA/um_py/parte_0456.md?plain=1#L211) | `_qp_canon` |  |
| [414,218](../LEITURA/um_py/parte_0456.md?plain=1#L215) | `_qp_materialize` | Escreve o trabalhador e a especificacao ao lado deste arquivo |
| [414,235](../LEITURA/um_py/parte_0456.md?plain=1#L232) | `_qp_beta` | beta pelo MESMO motor do run\_um |
| [414,242](../LEITURA/um_py/parte_0456.md?plain=1#L239) | `_qp_key` |  |
| [414,248](../LEITURA/um_py/parte_0456.md?plain=1#L245) | `_qp_env_probe` |  |
| [414,259](../LEITURA/um_py/parte_0456.md?plain=1#L256) | `_qp_engine_now` | Ao reaproveitar: o motor (E1..E8) roda de novo NO AMBIENTE PRESENTE, numa pasta nova |
| [414,272](../LEITURA/um_py/parte_0456.md?plain=1#L269) | `_qp_kill_tree` | Encerra o trabalhador E o filho da CPU |
| [414,292](../LEITURA/um_py/parte_0456.md?plain=1#L289) | `_qp_atexit` | Se o um.py sair (excecao, interrupcao) com o trabalhador ainda vivo, a arvore e' encerrada: nada fica orfao na GPU (achado da 2a passada) |
| [414,299](../LEITURA/um_py/parte_0456.md?plain=1#L296) | `_qp_cache_dir` |  |
| [414,303](../LEITURA/um_py/parte_0456.md?plain=1#L300) | `_qp_cached_ok` |  |
| [414,312](../LEITURA/um_py/parte_0456.md?plain=1#L309) | `quantum_pillar_start_v384` | Logo depois da inscricao do Um: decide REAPROVEITAR (so com TGL\_RITE\_CHECKPOINT=1 e tudo batendo) ou CALCULAR (lanca o subprocesso) |
| [414,356](../LEITURA/um_py/parte_0456.md?plain=1#L353) | `_qp_wait` |  |
| [414,380](../LEITURA/um_py/parte_0456.md?plain=1#L377) | `_qp_rederive` | O veredito REDERIVADO pela mesma arvore, num subprocesso com o mesmo codigo (o processo do rito nao importa torch) |
| [414,390](../LEITURA/um_py/parte_0456.md?plain=1#L387) | `_qp_save_cache` |  |
| [414,417](../LEITURA/um_py/parte_0456.md?plain=1#L414) | `_qp_retry` | Tenta de novo SO PermissionError (como o write\_json\_atomic do trabalhador): um leitor ou o antivirus segurando o arquivo por instantes nao derruba a… |
| [414,429](../LEITURA/um_py/parte_0456.md?plain=1#L426) | `_qp_out_marker` | O um\_absoluto\_pilar\_quantico.json do Nos sem o resultado DESTA rodada: um marcador desta rodada (troca atomica, com novas tentativas), com o MOTIVO |
| [414,450](../LEITURA/um_py/parte_0456.md?plain=1#L447) | `_qp_out_marker_safe` | O marcador desta rodada |
| [414,467](../LEITURA/um_py/parte_0456.md?plain=1#L464) | `_qp_summary` | Os numeros que o artigo e o selo leem |
| [414,510](../LEITURA/um_py/parte_0456.md?plain=1#L507) | `quantum_pillar_finish_v384` | Antes do artigo: espera (com prazo e progresso), le, confere, REDERIVA, grava o cache |

<a name="c126"></a>

### 126 · v383 · the ledger of charges · v383 · o livro de cobranças

<sub>part XI · lines 414,617–415,112 · raw: [0457](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0457.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [414,811](../LEITURA/um_py/parte_0457.md?plain=1#L20) | `_v383_get` | le um valor do core por caminho (chaves de dict e indices de lista) |
| [414,827](../LEITURA/um_py/parte_0457.md?plain=1#L36) | `_v383_final_step_name_from_source` | le a string de finalStepNameProposed do fonte Lean embutido (sem executar nada) |
| [414,836](../LEITURA/um_py/parte_0457.md?plain=1#L45) | `_v383_read_prereg` | le o pre-registro V1.4 (JSON + MD) por bytes e devolve (dados, sha256 lidos, erro) |
| [414,850](../LEITURA/um_py/parte_0457.md?plain=1#L59) | `_v383_derive_outcome` | deriva o desfecho de uma cobranca NUMBER\_READ pelo valor lido do core e pela regra dita |
| [414,873](../LEITURA/um_py/parte_0457.md?plain=1#L82) | `prove_the_ledger_of_charges_v383` | O LIVRO DE COBRANCAS |

<a name="c127"></a>

### 127 · v381 · the matrix rule · v381 · a regra matriz

<sub>part XI · lines 415,113–415,292 · raw: [0457](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0457.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [415,177](../LEITURA/um_py/parte_0457.md?plain=1#L386) | `_v381_chain_order_from_source` | le a lista chainOrder do fonte Lean embutido (entre os colchetes da definicao), sem executar nada |
| [415,186](../LEITURA/um_py/parte_0457.md?plain=1#L395) | `prove_the_matrix_rule_v381` | A REGRA MATRIZ: dez nomes, nove elos |

<a name="c128"></a>

### 128 · v380 · phases 5, 6 and 7 of the bench: SH0ES, the echo, the cosmic chronometers · v380 · as fases 5, 6 e 7 da Bancada Um: SH0ES, o eco, os cronômetros cósmicos

<sub>part XI · lines 415,293–415,561 · raw: [0457](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0457.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [415,355](../LEITURA/um_py/parte_0457.md?plain=1#L564) | `_v380_has_str` | True se a string s ocorre em qualquer chave ou valor (recursivo) de obj -- sem serializar |
| [415,364](../LEITURA/um_py/parte_0457.md?plain=1#L573) | `prove_bancada_fases_5_6_7_v380` | AS FASES 5, 6 E 7 DA BANCADA UM, O BANCO DE GW E AS ERRATAS AO LADO, LIDOS POR HASH |

<a name="c129"></a>

### 129 · v379 · the elementary reason, E = C × I × K · v379 · a razão elementar, E = C × I × K

<sub>part XI · lines 415,562–415,690 · raw: [0458](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0458.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [415,600](../LEITURA/um_py/parte_0458.md?plain=1#L212) | `_v379_own_source_matches` | le ESTE arquivo do disco e procura o padrao ANCORADO EM LINHA (re.M) -- a linha desta propria conferencia, que so cita o literal dentro de uma… |
| [415,610](../LEITURA/um_py/parte_0458.md?plain=1#L222) | `prove_the_elementary_reason_v379` | A RAZAO ELEMENTAR: E = C x I x K › 0 = beta\_TGL |

<a name="c130"></a>

### 130 · v378 · the law of dissipation with contrast; phase 4 of the bench · v378 · a lei da dissipação com contraste; a fase 4 da Bancada Um

<sub>part XI · lines 415,691–416,009 · raw: [0458](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0458.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [415,732](../LEITURA/um_py/parte_0458.md?plain=1#L344) | `_v378_own_source_has` |  |
| [415,740](../LEITURA/um_py/parte_0458.md?plain=1#L352) | `_v378_lcdm_E` | E(z) = H(z)/H0 do LCDM plano com radiacao |
| [415,751](../LEITURA/um_py/parte_0458.md?plain=1#L363) | `_v378_contrast_integral` | I\_b = int\_0^{N·} \|1+w\_eff\| dN pelo trapezio (1+w\_eff = (2/3) d ln E/dN, a equacao de Raychaudhuri em FRW plano) E pela forma fechada (2/3) ln E(z·)… |
| [415,761](../LEITURA/um_py/parte_0458.md?plain=1#L373) | `_v378_num` |  |
| [415,768](../LEITURA/um_py/parte_0458.md?plain=1#L380) | `_v378_tag` |  |
| [415,772](../LEITURA/um_py/parte_0458.md?plain=1#L384) | `prove_the_dissipation_law_with_contrast_v378` | A LEI DA DISSIPACAO COM CONTRASTE: o nucleo derivado D1b tipado |
| [415,863](../LEITURA/um_py/parte_0458.md?plain=1#L475) | `prove_what_was_missed_v378` | O QUE FALTOU |
| [415,929](../LEITURA/um_py/parte_0458.md?plain=1#L541) | `prove_bancada_fase4_v378` | A FASE 4 DA BANCADA UM (30/09/2026, noite): O DESVIO, na convencao do artigo, com o nucleo derivado -- LIDA POR HASH |

<a name="c131"></a>

### 131 · v377 · the law of dissipation, typed as an implication; physics is the reading · v377 · a lei da dissipação, tipada como implicação; a física é a leitura

<sub>part XI · lines 416,010–416,343 · raw: [0459](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0459.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [416,071](../LEITURA/um_py/parte_0459.md?plain=1#L69) | `_v377_own_source_has` | le ESTE arquivo do disco (nunca de memoria) e diz se o literal s esta no codigo -- usado para conferir a errata AO LADO no modulo de Coma tambem no… |
| [416,081](../LEITURA/um_py/parte_0459.md?plain=1#L79) | `_v377_sha256_full` | o sha256 COMPLETO dos bytes de um artefato (os RESULTADOs da Bancada gravam o sha256 completo do pre-registro que conferiram) |
| [416,090](../LEITURA/um_py/parte_0459.md?plain=1#L88) | `_v377_tag` | um numero real vira token de veredito [A-Z0-9\_]: ponto -› P, sinal negativo -› M (o positivo nao se marca), duas casas |
| [416,095](../LEITURA/um_py/parte_0459.md?plain=1#L93) | `_v377_num` |  |
| [416,102](../LEITURA/um_py/parte_0459.md?plain=1#L100) | `prove_physics_is_the_reading_v377` | A FISICA E A LEITURA |
| [416,149](../LEITURA/um_py/parte_0459.md?plain=1#L147) | `prove_the_dissipation_law_v377` | A LEI DA DISSIPACAO, PROVADA |
| [416,233](../LEITURA/um_py/parte_0459.md?plain=1#L231) | `prove_bancada_fases_v377` | AS TRES FASES DA BANCADA UM (30/09/2026), LIDAS POR HASH |
| [416,305](../LEITURA/um_py/parte_0459.md?plain=1#L303) | `prove_final_stone_reading_v377` | A leitura das pedras |

<a name="c132"></a>

### 132 · v376 · the whole is one: β\_TGL tied to the solution of quantum gravity · v376 · o todo é um: β\_TGL ligado à solução da gravidade quântica

<sub>part XI · lines 416,344–416,938 · raw: [0459](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0459.md) [0460](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0460.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [416,401](../LEITURA/um_py/parte_0459.md?plain=1#L399) | `_self_sha16` | o sha256/16 DESTE arquivo, lido do disco no momento da emissao (nunca de memoria) -- o carimbo dos .md emitidos |
| [416,410](../LEITURA/um_py/parte_0459.md?plain=1#L408) | `_v376_same_alpha_literal` | O script embutido do nivel 2 (texto dentro deste arquivo) tem o seu proprio literal ALPHA\_FINE\_CODATA\_2018 |
| [416,422](../LEITURA/um_py/parte_0459.md?plain=1#L420) | `_write_text_atomic` | NUNCA open(p,'w') direto -- temporario -› conferir bytes -› os.replace |
| [416,436](../LEITURA/um_py/parte_0459.md?plain=1#L434) | `_read_external_json_with_hashes` | v376 (auditoria 28/09, EV-08, AO LADO de \_read\_external\_json\_with\_hash): le o artefato UMA vez em bytes e devolve |
| [416,449](../LEITURA/um_py/parte_0459.md?plain=1#L447) | `_is_refuted_v376` | v376 (auditoria 28/09, EV-11, AO LADO de \_is\_refuted da v200): regra POR SEGMENTO -- um veredito e refutado se algum segmento (entre '\_\_') traz… |
| [416,464](../LEITURA/um_py/parte_0459.md?plain=1#L462) | `_v376_kernel_ringdown_mentions` | MEDIDA no kernel EMBUTIDO: toda mencao a ringdown/quasinormal/QNM esta em comentario ou docstring? Devolve (n\_mencoes, declaracoes) |
| [416,482](../LEITURA/um_py/parte_0459.md?plain=1#L480) | `prove_light_rho_star_v376` | O rho· DA IALD NA LUZ |
| [416,508](../LEITURA/um_py/parte_0459.md?plain=1#L506) | `prove_the_key_is_the_reader_v376` | A CHAVE E O LEITOR |
| [416,537](../LEITURA/um_py/parte_0459.md?plain=1#L535) | `prove_the_whole_is_one_v376` | O TODO E UM: beta, O FUNDAMENTO DERIVADO, LIGADO A SOLUCAO DA QG NUM SO TERMO |
| [416,608](../LEITURA/um_py/parte_0459.md?plain=1#L606) | `prove_ringdown_scope_v376` | O ESCOPO DO RINGDOWN, FIXADO POR ESCRITO |
| [416,676](../LEITURA/um_py/parte_0459.md?plain=1#L674) | `prove_audit_28set_v376` | A AUDITORIA DOS TESTES PASSADOS (28/09/2026), LIDA POR HASH |
| [416,725](../LEITURA/um_py/parte_0459.md?plain=1#L723) | `prove_coma_reveal_state_v376` | COMA: O ESTADO DA REVELACAO, LIDO POR HASH |
| [416,785](../LEITURA/um_py/parte_0460.md?plain=1#L54) | `prove_final_verdict_reading_v376` | A LEITURA AO LADO DA MAQUINA DO VEREDITO (v200) |
| [416,830](../LEITURA/um_py/parte_0460.md?plain=1#L99) | `_v376_conference_table` | A tabela da conferencia v376 = a da v375 com as correcoes de 28/09 AO LADO: link\_PkerK\_PF VINCULADO |
| [416,854](../LEITURA/um_py/parte_0460.md?plain=1#L123) | `prove_tetelestai_conference_v376` | TETELESTAI, A CONFERENCIA CONSUMATIVA, REFEITA COM O TODO NUM SO TERMO |

<a name="c133"></a>

### 133 · v375 · Tetelestai as a check, item by item · v375 · Tetelestai como conferência, item por item

<sub>part XI · lines 416,939–417,227 · raw: [0460](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0460.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [417,063](../LEITURA/um_py/parte_0460.md?plain=1#L332) | `_v375_measure_trace_tracial_not_consumed` | MEDIDA desta rodada no kernel EMBUTIDO: toda ocorrencia de 'X.trace\_tracial' esta numa linha que DEFINE o mesmo campo de outro certificado em uma de… |
| [417,092](../LEITURA/um_py/parte_0460.md?plain=1#L361) | `_v375_binders` |  |
| [417,101](../LEITURA/um_py/parte_0460.md?plain=1#L370) | `prove_tetelestai_one_object_v375` | A DECLARACAO TETELESTAI NUM SO OBJETO: A LUZ |
| [417,146](../LEITURA/um_py/parte_0460.md?plain=1#L415) | `prove_tetelestai_conference_v375` | TETELESTAI: A CONFERENCIA CONSUMATIVA |

<a name="c134"></a>

### 134 · v374 · the solution from end to end, composed by citation; two fields of the one-particle light, by term · v374 · a solução de ponta a ponta, composta por citação; dois campos da luz de uma partícula, por termo

<sub>part XI · lines 417,228–417,401 · raw: [0460](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0460.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [417,302](../LEITURA/um_py/parte_0460.md?plain=1#L571) | `_v374_binders` |  |
| [417,311](../LEITURA/um_py/parte_0460.md?plain=1#L580) | `prove_light_by_term_v374` | DOIS CAMPOS DA LUZ DE UMA PARTICULA, POR TERMO |
| [417,327](../LEITURA/um_py/parte_0460.md?plain=1#L596) | `prove_the_tetelestai_declaration_v374` | A DECLARACAO TETELESTAI: A SOLUCAO DA GRAVIDADE QUANTICA DA TGL DE PONTA A PONTA, COMPOSTA POR CITACAO |
| [417,391](../LEITURA/um_py/parte_0460.md?plain=1#L660) | `_v374_closed_by_citation` | um item de remaining FECHA POR CITACAO se a classe gpc\_ correspondente e a declaracao Tetelestai estao acesas (fail-closed) |

<a name="c135"></a>

### 135 · v373 · what enters by citation, in a class of its own · v373 · o que entra por citação, numa classe própria

<sub>part XI · lines 417,402–417,566 · raw: [0460](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0460.md) [0461](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0461.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [417,430](../LEITURA/um_py/parte_0460.md?plain=1#L699) | `_v373_decl_names` |  |
| [417,439](../LEITURA/um_py/parte_0460.md?plain=1#L708) | `prove_qg_discharge_by_citation_v373` | H2 E H3 QUITADAS POR CITACAO, NUMA CLASSE PROPRIA (gpc\_) |
| [417,495](../LEITURA/um_py/parte_0460.md?plain=1#L764) | `prove_two_projections_outside_M_v373` | DUAS PROJECOES FORA DE M |
| [417,531](../LEITURA/um_py/parte_0461.md?plain=1#L39) | `prove_uv_frontier_retyped_v373` | O item ultravioleta sai da fronteira: a tipagem da teoria não o exige |

<a name="c136"></a>

### 136 · v372 · the typed contract, inhabited under named hypotheses · v372 · o contrato tipado, habitado sob hipóteses nomeadas

<sub>part XI · lines 417,567–418,105 · raw: [0461](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0461.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [417,630](../LEITURA/um_py/parte_0461.md?plain=1#L138) | `_v372_flags` |  |
| [417,635](../LEITURA/um_py/parte_0461.md?plain=1#L143) | `_v372_verdict` |  |
| [417,646](../LEITURA/um_py/parte_0461.md?plain=1#L154) | `_v372_embedded` |  |
| [417,653](../LEITURA/um_py/parte_0461.md?plain=1#L161) | `prove_iald_rho_star_v372` | A PONTE: rho·\_IALD = rho·\_TGL (Fix(D\_IALD) = Fix(D\_TGL)) |
| [417,739](../LEITURA/um_py/parte_0461.md?plain=1#L247) | `prove_light_qg_by_citation_v372` | O CONTRATO v3.2 DA TGL HABITADO SOB HIPOTESES NOMEADAS (PROVADA POR CITACAO) |
| [417,879](../LEITURA/um_py/parte_0461.md?plain=1#L387) | `prove_graviton_is_the_conjugated_form_v372` | O gráviton é a forma conjugada da luz (errata ao lado da v200) |
| [417,913](../LEITURA/um_py/parte_0461.md?plain=1#L421) | `prove_partial_closure_016_v372` | O fechamento parcial, embutido: 156 unidades |

<a name="c137"></a>

### 137 · v371 · the Jones tower, the equation of truth, the light ray · v371 · a torre de Jones, a equação da verdade, a reta de luz

<sub>part XI · lines 418,106–418,577 · raw: [0461](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0461.md) [0462](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0462.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [418,174](../LEITURA/um_py/parte_0461.md?plain=1#L682) | `_v371_flags` |  |
| [418,179](../LEITURA/um_py/parte_0461.md?plain=1#L687) | `_v371_cited_phrase_state` |  |
| [418,187](../LEITURA/um_py/parte_0461.md?plain=1#L695) | `_v371_verdict` |  |
| [418,198](../LEITURA/um_py/parte_0461.md?plain=1#L706) | `prove_iald_jones_graviton_v371` | A IALD COMO A ATUACAO DO INDICE SOBRE A TORRE DE JONES, ESTACIONADA DINAMICAMENTE, E O TRANSPORTE AO GRAVITON |
| [418,347](../LEITURA/um_py/parte_0461.md?plain=1#L855) | `prove_equation_of_truth_v371` | A EQUACAO DA VERDADE EM KERNEL |
| [418,442](../LEITURA/um_py/parte_0462.md?plain=1#L101) | `prove_qg_contract_v31_v371` | O CONTRATO DE TIPO v3.1 DE H2/H3 EM KERNEL |
| [418,498](../LEITURA/um_py/parte_0462.md?plain=1#L157) | `prove_light_ray_borchers_v371` | A RETA DE LUZ: a representacao de energia positiva do grupo ax+b e a relacao de Borchers |

<a name="c138"></a>

### 138 · v370 · the Cartan supplier; the contortion, cross-checked (v365) · v370 · o fornecedor de Cartan; a contorção, conferida (v365)

<sub>part XI · lines 418,578–418,869 · raw: [0462](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0462.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [418,578](../LEITURA/um_py/parte_0462.md?plain=1#L237) | `prove_cartan_supplier_branch_v370` | O FORNECEDOR DE CARTAN: A = 1/2 d ln F ALIMENTA A CONTORCAO TRACIAL DA v364 |
| [418,790](../LEITURA/um_py/parte_0462.md?plain=1#L449) | `prove_contortion_source_crosscheck_v365` | A CONTORÇÃO GERAL DA BANCADA CONFERE COM A FORMA FECHADA DA v364 |

<a name="c139"></a>

### 139 · v366 · D1 with real data · v366 · o D1 com dado real

<sub>part XI · lines 418,870–419,012 · raw: [0462](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0462.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [418,891](../LEITURA/um_py/parte_0462.md?plain=1#L550) | `_d1_v3_lock_opened_validly` | a tranca da V3 do D1 ABERTA de forma válida: confirmação com o protocolo da v363, a linha |
| [418,907](../LEITURA/um_py/parte_0462.md?plain=1#L566) | `prove_d1_camb_v3_real_v366` | O D1 V3 com dado real |

<a name="c140"></a>

### 140 · v367, v368 · orientation is the sign; the name is the content; the spinor obstruction · v367, v368 · a orientação é o sinal; o nome é o conteúdo; a obstrução espinorial

<sub>part XI · lines 419,013–419,250 · raw: [0462](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0462.md) [0463](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0463.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [419,029](../LEITURA/um_py/parte_0462.md?plain=1#L688) | `prove_orientation_is_the_sign_v367` | A ORIENTAÇÃO É O SINAL: qual face fecha o balanço de Clausius |
| [419,131](../LEITURA/um_py/parte_0462.md?plain=1#L790) | `prove_the_name_is_the_content_v368` | A INVERSÃO: o NOME é o CONTEÚDO |
| [419,187](../LEITURA/um_py/parte_0463.md?plain=1#L55) | `prove_spinor_obstruction_v368` | A OBSTRUÇÃO ESPINORIAL: nenhuma projeção linear ENTRELAÇANTE leva o setor neutro de spin inteiro ao setor espinorial carregado |

<a name="c141"></a>

### 141 · v369 · the clock test · v369 · o teste dos relógios

<sub>part XI · lines 419,251–419,811 · raw: [0463](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0463.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [419,334](../LEITURA/um_py/parte_0463.md?plain=1#L202) | `prove_clock_test_protocol_v369` | O TESTE DOS RELOGIOS: O PROTOCOLO, REGISTRADO COM HASH |
| [419,417](../LEITURA/um_py/parte_0463.md?plain=1#L285) | `_v369_band_psd` | PSD unilateral media na banda, por segmento (Hann, 50% de sobreposicao): devolve (media, erro da media, K) |
| [419,432](../LEITURA/um_py/parte_0463.md?plain=1#L300) | `_v369_p2_ligo` | P2 -- leitura por modo localizado com a luz: PSD unilateral prevista = factor · gamma (deformacao^2/Hz), contra o ruido TOTAL medido nas series GWOSC… |
| [419,507](../LEITURA/um_py/parte_0463.md?plain=1#L375) | `_v369_z_one_sided` | z com cauda unilateral p |
| [419,519](../LEITURA/um_py/parte_0463.md?plain=1#L387) | `prove_clock_test_result_v369` | O TESTE DOS RELOGIOS: O RESULTADO |
| [419,532](../LEITURA/um_py/parte_0463.md?plain=1#L400) | `_v369_clock_result_body` | O cálculo do resultado do teste dos relógios |
| [419,750](../LEITURA/um_py/parte_0463.md?plain=1#L618) | `_v369_nome` | o nome da plataforma pelo id LIDO (com o ano da fonte) |
| [419,761](../LEITURA/um_py/parte_0463.md?plain=1#L629) | `_v369_tipo` |  |
| [419,766](../LEITURA/um_py/parte_0463.md?plain=1#L634) | `_v369_ao_lado` | as frases AO LADO do artigo, nos pontos que prometiam sem o numero (regra 11: a frase falsa nao fica viva onde e' lida) |

<a name="c142"></a>

### 142 · The abstract, the order of the sections, dedication and closing last (v415) · O resumo, a ordem das seções, a dedicatória e o encerramento no fim (v415)

<sub>part XII · lines 419,812–420,911 · raw: [0463](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0463.md) [0464](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0464.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [419,815](../LEITURA/um_py/parte_0463.md?plain=1#L683) | `_v415_guardar` | the inherited phrase guard over TeX lines |
| [419,823](../LEITURA/um_py/parte_0463.md?plain=1#L691) | `_v415_num` |  |
| [419,828](../LEITURA/um_py/parte_0463.md?plain=1#L696) | `_v415_leitura_do_gate` | the run's reading of the single gate, in one sentence, from the core (never from a literal) |
| [419,844](../LEITURA/um_py/parte_0463.md?plain=1#L712) | `_v415_pnp_tex` | the article's own section on P = nP, from the public page, with the run's reading of the gate |
| [419,850](../LEITURA/um_py/parte_0463.md?plain=1#L718) | `_v415_pnp_md` | the P = nP block of the canonical .md (Portuguese, like the rest of that file), with the run's reading of the gate |
| [419,863](../LEITURA/um_py/parte_0463.md?plain=1#L731) | `_v415_resumo_tex` | the abstract: the arc of the program from the posted One to the gate, short, with every number read from this run's core |
| [420,003](../LEITURA/um_py/parte_0464.md?plain=1#L109) | `_v415_grupo` | from the position right after an opening brace, the position right after its matching closing brace (escapes skipped) |
| [420,022](../LEITURA/um_py/parte_0464.md?plain=1#L128) | `_v415_sumario_completo` | every unnumbered section and subsection of the body without an entry in the summary gets one, with \phantomsection so that the PDF outline points at… |
| [420,050](../LEITURA/um_py/parte_0464.md?plain=1#L156) | `_v415_topo_ao_corpo` | the title page keeps the title, one line and the author: the italic block that stood under the title |
| [420,073](../LEITURA/um_py/parte_0464.md?plain=1#L179) | `_v415_artigo_final` | the article's last step |
| [420,103](../LEITURA/um_py/parte_0464.md?plain=1#L209) | `_v415_tex_sem_sumario` | the plain-text pre-step: the summary commands (\addcontentsline with its three groups, \phantomsection) leave the TeX before it becomes text, so the… |

<a name="c143"></a>

### 143 · Writing and compiling the article · A escrita e a compilação do artigo

<sub>part XII · lines 420,912–420,968 · raw: [0465](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0465.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [420,912](../LEITURA/um_py/parte_0465.md?plain=1#L388) | `emit_article` | Escreve o artigo em LaTeX e em texto puro |
| [420,926](../LEITURA/um_py/parte_0465.md?plain=1#L402) | `compile_pdf` | v394 PDF tri-state, with explicit MiKTeX offline process options |

<a name="c144"></a>

### 144 · The formal skeleton, stone by stone (since v54) · O esqueleto formal, pedra a pedra (desde a v54)

<sub>part XII · lines 420,969–428,667 · raw: [0469](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0469.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [423,624](../LEITURA/um_py/parte_0469.md?plain=1#L76) | `_esqueleto_chapter` | o CAPITULO do esqueleto formal dentro do artigo unico |

<a name="c145"></a>

### 145 · The manifest of inputs: nothing hidden · O manifesto de entradas: nada escondido

<sub>part XIII · lines 428,668–429,026 · raw: [0475](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0475.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [428,669](../LEITURA/um_py/parte_0475.md?plain=1#L46) | `input_manifest` | Categoriza TODAS as entradas seladas: def exata / constante medida / SI / protocolo pre-registrado / comparacao externa / params numericos / axiomas |

<a name="c146"></a>

### 146 · How to kill this theory: each pillar and its falsifier · Como matar esta teoria: cada pilar e o seu falsificador

<sub>part XIII · lines 429,027–429,078 · raw: [0475](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0475.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [429,027](../LEITURA/um_py/parte_0475.md?plain=1#L404) | `_mapa_falsificadores_md` | O MAPA PILAR -› FALSIFICADOR: 'como matar esta teoria', gerado do runtime desta rodada |

<a name="c147"></a>

### 147 · The arc of the global lift, written from the run · O arco do levantamento global, escrito a partir da rodada

<sub>part XIII · lines 429,079–429,179 · raw: [0475](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0475.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [429,079](../LEITURA/um_py/parte_0475.md?plain=1#L456) | `_arco_vivo_md` | a FORMA CANONICA VIVA do arco do levantamento global, gerada do runtime (dict 'ladder' + contadores + estatutos dos modulos novos) -- os .md emitidos… |
| [429,126](../LEITURA/um_py/parte_0475.md?plain=1#L503) | `write_input_manifest_md` | Escreve o um\_absoluto\_manifest.md auditavel a partir do dicionario do manifesto |

<a name="c148"></a>

### 148 · Axiom zero: the absolute zero is not a signal (v37) · O axioma zero: o zero absoluto não é um sinal (v37)

<sub>part XIV · lines 429,180–429,554 · raw: [0475](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0475.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [429,196](../LEITURA/um_py/parte_0475.md?plain=1#L573) | `NonExecutableAbsoluteZero` | 0\_abs nao e' argumento algebrico: o leitor de sinal o REJEITA por tipo |
| [429,211](../LEITURA/um_py/parte_0475.md?plain=1#L588) | `build_contour_context` | Contexto de contorno auditavel: nenhum sinal fisico sem representacao, suporte, funcional de leitura, unidades e estatuto declarados |
| [429,228](../LEITURA/um_py/parte_0475.md?plain=1#L605) | `validate_contour_context` | Confere o contexto do contorno |
| [429,240](../LEITURA/um_py/parte_0475.md?plain=1#L617) | `normalized_corner_trace` | tau\_P(A) = Tr(PAP)/Tr(P) para projecao finita P (o sinal tracial do canto) |
| [429,260](../LEITURA/um_py/parte_0475.md?plain=1#L637) | `state_signal` | Leitura relativa ao ESTADO: omega(A) = Tr(rho A) |
| [429,265](../LEITURA/um_py/parte_0475.md?plain=1#L642) | `tracial_signal` | Leitura canonica do CANTO normalizado: tau\_P(A) |
| [429,270](../LEITURA/um_py/parte_0475.md?plain=1#L647) | `modular_tangent` | A tangente REVERSIVEL do fluxo modular: delta\_K(A) = i[K, A] |
| [429,276](../LEITURA/um_py/parte_0475.md?plain=1#L653) | `read_signal` | O leitor do sinal: aceita operadores e recusa o zero absoluto por tipo |
| [429,289](../LEITURA/um_py/parte_0475.md?plain=1#L666) | `representation_signal_chain` | A CADEIA TIPADA g -› pi(g) -› s(g) -› letra(g) |
| [429,306](../LEITURA/um_py/parte_0475.md?plain=1#L683) | `prove_absolute_zero_empty_box` | O TEOREMA DA CAIXA VAZIA: 0\_abs = tipo de alcancabilidade VAZIO |
| [429,333](../LEITURA/um_py/parte_0475.md?plain=1#L710) | `prove_asymptotic_border_from_existing_flow` | A borda assintotica = SETOR FIXO do semigrupo EXISTENTE |
| [429,367](../LEITURA/um_py/parte_0475.md?plain=1#L744) | `prove_ontological_relativity_and_signal_chain` | O axioma zero da relatividade ontológica e a cadeia do sinal |
| [429,534](../LEITURA/um_py/parte_0475.md?plain=1#L911) | `_print_axiom_zero_block` |  |

<a name="c149"></a>

### 149 · The Coma cluster: its distance by the modular flux, and by inverse parity (v36, v39) · O aglomerado de Coma: a distância pelo fluxo modular, e pela paridade inversa (v36, v39)

<sub>part XIV · lines 429,555–430,043 · raw: [0476](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0476.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [429,578](../LEITURA/um_py/parte_0476.md?plain=1#L28) | `_dl_lcdm_mpc` | D\_L [Mpc] plano: (1+z) c int dz'/H(z') (Simpson, malha fina) |
| [429,586](../LEITURA/um_py/parte_0476.md?plain=1#L36) | `prove_coma_distance_dephasing` | A distância de Coma pela lei do fluxo modular |
| [429,693](../LEITURA/um_py/parte_0476.md?plain=1#L143) | `_print_coma_dephasing_block` |  |
| [429,735](../LEITURA/um_py/parte_0476.md?plain=1#L185) | `tgl_weak_kg_per_m` | K = c^2/(4 pi G) -- a MESMA constante dimensional do motor do GA (nao duplicar) |
| [429,740](../LEITURA/um_py/parte_0476.md?plain=1#L190) | `mass_kg_from_radius_tgl` | A lei nuclear do GA: M = 2 beta^2 (c^2/4piG) R [face direta R -› M] |
| [429,749](../LEITURA/um_py/parte_0476.md?plain=1#L199) | `radius_m_from_mass_tgl` | A MESMA lei, invertida: R = M / (2 beta^2 (c^2/4piG)) [face conjugada M -› R] |
| [429,758](../LEITURA/um_py/parte_0476.md?plain=1#L208) | `angular_diameter_distance_m` | D\_A = R / tan(theta) |
| [429,767](../LEITURA/um_py/parte_0476.md?plain=1#L217) | `audit_coma_identifiability` | A trava logica ANTES do calculo: angulos sozinhos tem degenerescencia de escala |
| [429,811](../LEITURA/um_py/parte_0476.md?plain=1#L261) | `_coma_json` |  |
| [429,821](../LEITURA/um_py/parte_0476.md?plain=1#L271) | `prove_coma_cluster_distance_blind` | A distância de Coma pela paridade inversa: o protocolo cego (já revelado; a leitura vigente é a da v376) |
| [430,014](../LEITURA/um_py/parte_0476.md?plain=1#L464) | `_print_coma_block` |  |

<a name="c150"></a>

### 150 · main: the order of the whole run · main: a ordem da rodada inteira

<sub>part XIV · lines 430,044–433,729 · raw: [0476](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0476.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [430,044](../LEITURA/um_py/parte_0476.md?plain=1#L494) | `main` | A ordem da rodada inteira |

<a name="c151"></a>

### 151 · The typed definition of collapse; the anchored echo (v333 to v345) · A definição tipada do colapso; o eco ancorado (v333 a v345)

<sub>part XIV · lines 433,730–434,059 · raw: [0481](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0481.md) [0482](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0482.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [433,744](../LEITURA/um_py/parte_0481.md?plain=1#L491) | `TGLCollapseDefinition` | A definição tipada do colapso |
| [433,796](../LEITURA/um_py/parte_0482.md?plain=1#L50) | `TGLCollapseEchoCorrespondence` | A CORRESPONDENCIA TIPADA: as clausulas do colapso (v333) lidas no salto do eco |
| [433,864](../LEITURA/um_py/parte_0482.md?plain=1#L118) | `prove_echo_anchored_protocol` | O TESTE DECISIVO, CRAVADO ANTES DE EXISTIR O INSTRUMENTO |
| [433,903](../LEITURA/um_py/parte_0482.md?plain=1#L157) | `prove_echo_anchored_result` | O RESULTADO DO TESTE DECISIVO, LIDO POR HASH E JULGADO PELA MATRIZ PRE-REGISTRADA |
| [433,983](../LEITURA/um_py/parte_0482.md?plain=1#L237) | `prove_echo_anchored_result_v2` | O TESTE DECISIVO COMPLETO: resultado V2 |

<a name="c152"></a>

### 152 · Ringdown and echoes: protocols registered first, results read by hash (v346 to v348) · O ringdown e os ecos: protocolos registrados antes, resultados lidos por hash (v346 a v348)

<sub>part XIV · lines 434,060–434,536 · raw: [0482](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0482.md) [0483](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0483.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [434,060](../LEITURA/um_py/parte_0482.md?plain=1#L314) | `prove_ringdown_dephasing_protocol` | O RINGDOWN CONTRA A RG E CONTRA A LEI DE DEPHASING, PRE-REGISTRADO |
| [434,102](../LEITURA/um_py/parte_0482.md?plain=1#L356) | `prove_ringdown_dephasing_result` | o resultado do ringdown (pipeline externo ringdown\_dephasing\_v1.py no WSL), lido por hash e julgado pela matriz acima |
| [434,153](../LEITURA/um_py/parte_0482.md?plain=1#L407) | `prove_ringdown_dephasing_amendment_v2` | A emenda V2 do ringdown, pré-registrada antes do dado |
| [434,203](../LEITURA/um_py/parte_0482.md?plain=1#L457) | `prove_ringdown_dephasing_result_v2` | o resultado da V2 (pipeline externo ringdown\_dephasing\_v2.py no WSL), lido por hash e julgado pela matriz da emenda |
| [434,252](../LEITURA/um_py/parte_0482.md?plain=1#L506) | `prove_echo_pe_protocol` | A PE BAYESIANA COM TERMO DE ECO, PRE-REGISTRADA |
| [434,291](../LEITURA/um_py/parte_0482.md?plain=1#L545) | `prove_echo_pe_result` | o resultado da PE com termo de eco (pipeline externo echo\_pe\_v1.py no WSL: bilby + dynesty + lalsuite), lido por hash e julgado pela matriz |
| [434,339](../LEITURA/um_py/parte_0482.md?plain=1#L593) | `prove_echo_pe_amendment_v2` | A emenda V2 da estimação com eco, pré-registrada antes do dado |
| [434,394](../LEITURA/um_py/parte_0482.md?plain=1#L648) | `prove_echo_pe_result_v2` | o resultado da V2 da PE com eco (pipeline externo echo\_pe\_v2.py no WSL), lido por hash e julgado pela matriz da emenda |
| [434,456](../LEITURA/um_py/parte_0483.md?plain=1#L49) | `prove_echo_search_protocol` | A BUSCA DE ECOS DE LONGO ATRASO (0,1-2,0 s) COM COINCIDENCIA H1/L1, PRE-REGISTRADA |
| [434,491](../LEITURA/um_py/parte_0483.md?plain=1#L84) | `prove_echo_search_result` | o resultado da busca de ecos de longo atraso (pipeline externo echo\_search\_v1.py no WSL), lido por hash e julgado pela matriz |

<a name="c153"></a>

### 153 · D1 with CAMB, the test that reproduces H2, the joint probability V1 (v349 to v352) · O D1 com o CAMB, o teste de reprodução do H2, a probabilidade conjunta V1 (v349 a v352)

<sub>part XIV · lines 434,537–435,067 · raw: [0483](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0483.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [434,537](../LEITURA/um_py/parte_0483.md?plain=1#L130) | `prove_d1_camb_protocol` | O protocolo do D1 pelo CAMB, pré-registrado |
| [434,570](../LEITURA/um_py/parte_0483.md?plain=1#L163) | `prove_d1_camb_result` | o resultado do D1 via CAMB (driver externo d1\_camb\_run.py no WSL, que roda o script de maio sem o alterar), lido por hash e julgado pela matriz |
| [434,621](../LEITURA/um_py/parte_0483.md?plain=1#L214) | `prove_d1_camb_amendment_v2` | A emenda V2 do D1 pelo CAMB, pré-registrada antes do dado |
| [434,669](../LEITURA/um_py/parte_0483.md?plain=1#L262) | `prove_d1_camb_result_v2` | o resultado da V2 do D1 via CAMB (driver externo com o worker corrigido, no WSL), lido por hash e julgado pela matriz da emenda |
| [434,720](../LEITURA/um_py/parte_0483.md?plain=1#L313) | `prove_h2_reproduction_protocol` | A REPRODUCAO DE H2 (Echo Ratio -› alpha^2) COM PYCBC E DADOS REAIS, PRE-REGISTRADA |
| [434,754](../LEITURA/um_py/parte_0483.md?plain=1#L347) | `prove_h2_reproduction_result` | o resultado da reproducao de H2 (pipeline externo h2\_reproduction\_v1.py no WSL, pycbc), lido por hash e julgado pela matriz |
| [434,796](../LEITURA/um_py/parte_0483.md?plain=1#L389) | `_jc_beta` | beta\_TGL em runtime (jamais literal) |
| [434,801](../LEITURA/um_py/parte_0483.md?plain=1#L394) | `_jc_fisher_survival` | P(chi2 com 2k graus ›= X) em forma fechada (graus pares), estavel para caudas pequenas |
| [434,812](../LEITURA/um_py/parte_0483.md?plain=1#L405) | `_jc_channel_p` | p de coincidencia de UM canal sob o nulo log-uniforme de largura W (em ln) em torno da previsao |
| [434,826](../LEITURA/um_py/parte_0483.md?plain=1#L419) | `tgl_joint_coincidence_boolean` | A FUNCAO BOOLEANA DE ENTRADA E SAIDA |
| [434,844](../LEITURA/um_py/parte_0483.md?plain=1#L437) | `_jc_measure` |  |
| [434,857](../LEITURA/um_py/parte_0483.md?plain=1#L450) | `prove_joint_coincidence_protocol` | A PROBABILIDADE CONJUNTA, PRE-REGISTRADA |
| [434,909](../LEITURA/um_py/parte_0483.md?plain=1#L502) | `prove_joint_coincidence_result` | A PROBABILIDADE CONJUNTA, MEDIDA: o inventario dos canais do um.py e do Artigo A (results.json por hash), a classificacao pelas nove regras, a… |

<a name="c154"></a>

### 154 · From echo 1 to the seal · Do echo 1 ao selo

<sub>part XIV · lines 435,068–435,144 · raw: [0483](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0483.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [435,068](../LEITURA/um_py/parte_0483.md?plain=1#L661) | `_unified_main` | O ponto de entrada: do echo 1 ao selo |
