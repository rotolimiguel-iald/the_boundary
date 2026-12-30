<!-- INDICE · gerado por tools/custodia_g1/indice_um_py.py; não editar · selo v421 -->
# The functions of um.py (v421), page 3 of 3 · As funções do um.py

[README](../README.md) · [index · índice](README.md) · [um.py I–X](UM_PY.md) · [um.py XI–XIV](UM_PY_2.md) · [subjects · assuntos](ASSUNTOS.md) · functions · funções [1](UM_PY_FUNCOES_1.md) [2](UM_PY_FUNCOES_2.md) **3** · registers · registros [1](UM_PY_REGISTROS_1.md) [2](UM_PY_REGISTROS_2.md) · repository · repositório [1](REPOSITORIO.md) [2](REPOSITORIO_2.md) [3](REPOSITORIO_3.md) · README [1](README_PARTE_1.md) [2](README_PARTE_2.md) [3](README_PARTE_3.md) [4](README_PARTE_4.md)

<sub>Raw, for readers that open one URL at a time · *em texto puro, para quem abre uma URL por vez*: [README.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README.md) · [UM_PY.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY.md) · [UM_PY_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_2.md) · [ASSUNTOS.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/ASSUNTOS.md) · [UM_PY_FUNCOES_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_FUNCOES_1.md) · [UM_PY_FUNCOES_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_FUNCOES_2.md) · [UM_PY_REGISTROS_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_REGISTROS_1.md) · [UM_PY_REGISTROS_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_REGISTROS_2.md) · [REPOSITORIO.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO.md) · [REPOSITORIO_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO_2.md) · [REPOSITORIO_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO_3.md) · [README_PARTE_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_1.md) · [README_PARTE_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_2.md) · [README_PARTE_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_3.md) · [README_PARTE_4.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_4.md)</sub>

Every function and class of the first level of `um.py`, in the order of the file, with the line where it begins and the title its own docstring gives. *Cada função e classe de primeiro nível do `um.py`, na ordem do arquivo, com a linha em que começa e o título que a própria docstring dá.*

<a name="c126"></a>

### 126 · v384 · the quantum pillar, on the GPU · v384 · o pilar quântico, na GPU

<sub>part XI · lines 468,461–468,887 · raw: [0513](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0513.md) [0514](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0514.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [468,481](../LEITURA/um_py/parte_0513.md?plain=1#L781) | `_qp_dir` |  |
| [468,485](../LEITURA/um_py/parte_0513.md?plain=1#L785) | `_qp_canon` |  |
| [468,489](../LEITURA/um_py/parte_0513.md?plain=1#L789) | `_qp_materialize` | Escreve o trabalhador e a especificacao ao lado deste arquivo |
| [468,506](../LEITURA/um_py/parte_0513.md?plain=1#L806) | `_qp_beta` | beta pelo MESMO motor do run\_um |
| [468,513](../LEITURA/um_py/parte_0514.md?plain=1#L17) | `_qp_key` |  |
| [468,519](../LEITURA/um_py/parte_0514.md?plain=1#L23) | `_qp_env_probe` |  |
| [468,530](../LEITURA/um_py/parte_0514.md?plain=1#L34) | `_qp_engine_now` | Ao reaproveitar: o motor (E1..E8) roda de novo NO AMBIENTE PRESENTE, numa pasta nova |
| [468,543](../LEITURA/um_py/parte_0514.md?plain=1#L47) | `_qp_kill_tree` | Encerra o trabalhador E o filho da CPU |
| [468,563](../LEITURA/um_py/parte_0514.md?plain=1#L67) | `_qp_atexit` | Se o um.py sair (excecao, interrupcao) com o trabalhador ainda vivo, a arvore e' encerrada: nada fica orfao na GPU (achado da 2a passada) |
| [468,570](../LEITURA/um_py/parte_0514.md?plain=1#L74) | `_qp_cache_dir` |  |
| [468,574](../LEITURA/um_py/parte_0514.md?plain=1#L78) | `_qp_cached_ok` |  |
| [468,583](../LEITURA/um_py/parte_0514.md?plain=1#L87) | `quantum_pillar_start_v384` | Logo depois da inscricao do Um: decide REAPROVEITAR (so com TGL\_RITE\_CHECKPOINT=1 e tudo batendo) ou CALCULAR (lanca o subprocesso) |
| [468,627](../LEITURA/um_py/parte_0514.md?plain=1#L131) | `_qp_wait` |  |
| [468,651](../LEITURA/um_py/parte_0514.md?plain=1#L155) | `_qp_rederive` | O veredito REDERIVADO pela mesma arvore, num subprocesso com o mesmo codigo (o processo do rito nao importa torch) |
| [468,661](../LEITURA/um_py/parte_0514.md?plain=1#L165) | `_qp_save_cache` |  |
| [468,688](../LEITURA/um_py/parte_0514.md?plain=1#L192) | `_qp_retry` | Tenta de novo SO PermissionError (como o write\_json\_atomic do trabalhador): um leitor ou o antivirus segurando o arquivo por instantes nao derruba a… |
| [468,700](../LEITURA/um_py/parte_0514.md?plain=1#L204) | `_qp_out_marker` | O um\_absoluto\_pilar\_quantico.json do Nos sem o resultado DESTA rodada: um marcador desta rodada (troca atomica, com novas tentativas), com o MOTIVO |
| [468,721](../LEITURA/um_py/parte_0514.md?plain=1#L225) | `_qp_out_marker_safe` | O marcador desta rodada |
| [468,738](../LEITURA/um_py/parte_0514.md?plain=1#L242) | `_qp_summary` | Os numeros que o artigo e o selo leem |
| [468,781](../LEITURA/um_py/parte_0514.md?plain=1#L285) | `quantum_pillar_finish_v384` | Antes do artigo: espera (com prazo e progresso), le, confere, REDERIVA, grava o cache |

<a name="c127"></a>

### 127 · v383 · the ledger of charges · v383 · o livro de cobranças

<sub>part XI · lines 468,888–469,383 · raw: [0514](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0514.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [469,082](../LEITURA/um_py/parte_0514.md?plain=1#L586) | `_v383_get` | le um valor do core por caminho (chaves de dict e indices de lista) |
| [469,098](../LEITURA/um_py/parte_0514.md?plain=1#L602) | `_v383_final_step_name_from_source` | le a string de finalStepNameProposed do fonte Lean embutido (sem executar nada) |
| [469,107](../LEITURA/um_py/parte_0514.md?plain=1#L611) | `_v383_read_prereg` | le o pre-registro V1.4 (JSON + MD) por bytes e devolve (dados, sha256 lidos, erro) |
| [469,121](../LEITURA/um_py/parte_0514.md?plain=1#L625) | `_v383_derive_outcome` | deriva o desfecho de uma cobranca NUMBER\_READ pelo valor lido do core e pela regra dita |
| [469,144](../LEITURA/um_py/parte_0514.md?plain=1#L648) | `prove_the_ledger_of_charges_v383` | O LIVRO DE COBRANCAS |

<a name="c128"></a>

### 128 · v381 · the matrix rule · v381 · a regra matriz

<sub>part XI · lines 469,384–469,563 · raw: [0515](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0515.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [469,448](../LEITURA/um_py/parte_0515.md?plain=1#L179) | `_v381_chain_order_from_source` | le a lista chainOrder do fonte Lean embutido (entre os colchetes da definicao), sem executar nada |
| [469,457](../LEITURA/um_py/parte_0515.md?plain=1#L188) | `prove_the_matrix_rule_v381` | A REGRA MATRIZ: dez nomes, nove elos |

<a name="c129"></a>

### 129 · v380 · phases 5, 6 and 7 of the bench: SH0ES, the echo, the cosmic chronometers · v380 · as fases 5, 6 e 7 da Bancada Um: SH0ES, o eco, os cronômetros cósmicos

<sub>part XI · lines 469,564–469,832 · raw: [0515](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0515.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [469,626](../LEITURA/um_py/parte_0515.md?plain=1#L357) | `_v380_has_str` | True se a string s ocorre em qualquer chave ou valor (recursivo) de obj -- sem serializar |
| [469,635](../LEITURA/um_py/parte_0515.md?plain=1#L366) | `prove_bancada_fases_5_6_7_v380` | AS FASES 5, 6 E 7 DA BANCADA UM, O BANCO DE GW E AS ERRATAS AO LADO, LIDOS POR HASH |

<a name="c130"></a>

### 130 · v379 · the elementary reason, E = C × I × K · v379 · a razão elementar, E = C × I × K

<sub>part XI · lines 469,833–469,961 · raw: [0516](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0516.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [469,871](../LEITURA/um_py/parte_0516.md?plain=1#L68) | `_v379_own_source_matches` | le ESTE arquivo do disco e procura o padrao ANCORADO EM LINHA (re.M) -- a linha desta propria conferencia, que so cita o literal dentro de uma… |
| [469,881](../LEITURA/um_py/parte_0516.md?plain=1#L78) | `prove_the_elementary_reason_v379` | A RAZAO ELEMENTAR: E = C x I x K › 0 = beta\_TGL |

<a name="c131"></a>

### 131 · v378 · the law of dissipation with contrast; phase 4 of the bench · v378 · a lei da dissipação com contraste; a fase 4 da Bancada Um

<sub>part XI · lines 469,962–470,280 · raw: [0516](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0516.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [470,003](../LEITURA/um_py/parte_0516.md?plain=1#L200) | `_v378_own_source_has` |  |
| [470,011](../LEITURA/um_py/parte_0516.md?plain=1#L208) | `_v378_lcdm_E` | E(z) = H(z)/H0 do LCDM plano com radiacao |
| [470,022](../LEITURA/um_py/parte_0516.md?plain=1#L219) | `_v378_contrast_integral` | I\_b = int\_0^{N·} \|1+w\_eff\| dN pelo trapezio (1+w\_eff = (2/3) d ln E/dN, a equacao de Raychaudhuri em FRW plano) E pela forma fechada (2/3) ln E(z·)… |
| [470,032](../LEITURA/um_py/parte_0516.md?plain=1#L229) | `_v378_num` |  |
| [470,039](../LEITURA/um_py/parte_0516.md?plain=1#L236) | `_v378_tag` |  |
| [470,043](../LEITURA/um_py/parte_0516.md?plain=1#L240) | `prove_the_dissipation_law_with_contrast_v378` | A LEI DA DISSIPACAO COM CONTRASTE: o nucleo derivado D1b tipado |
| [470,134](../LEITURA/um_py/parte_0516.md?plain=1#L331) | `prove_what_was_missed_v378` | O QUE FALTOU |
| [470,200](../LEITURA/um_py/parte_0516.md?plain=1#L397) | `prove_bancada_fase4_v378` | A FASE 4 DA BANCADA UM (30/09/2026, noite): O DESVIO, na convencao do artigo, com o nucleo derivado -- LIDA POR HASH |

<a name="c132"></a>

### 132 · v377 · the law of dissipation, typed as an implication; physics is the reading · v377 · a lei da dissipação, tipada como implicação; a física é a leitura

<sub>part XI · lines 470,281–470,614 · raw: [0516](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0516.md) [0517](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0517.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [470,342](../LEITURA/um_py/parte_0516.md?plain=1#L539) | `_v377_own_source_has` | le ESTE arquivo do disco (nunca de memoria) e diz se o literal s esta no codigo -- usado para conferir a errata AO LADO no modulo de Coma tambem no… |
| [470,352](../LEITURA/um_py/parte_0516.md?plain=1#L549) | `_v377_sha256_full` | o sha256 COMPLETO dos bytes de um artefato (os RESULTADOs da Bancada gravam o sha256 completo do pre-registro que conferiram) |
| [470,361](../LEITURA/um_py/parte_0516.md?plain=1#L558) | `_v377_tag` | um numero real vira token de veredito [A-Z0-9\_]: ponto -› P, sinal negativo -› M (o positivo nao se marca), duas casas |
| [470,366](../LEITURA/um_py/parte_0516.md?plain=1#L563) | `_v377_num` |  |
| [470,373](../LEITURA/um_py/parte_0516.md?plain=1#L570) | `prove_physics_is_the_reading_v377` | A FISICA E A LEITURA |
| [470,420](../LEITURA/um_py/parte_0516.md?plain=1#L617) | `prove_the_dissipation_law_v377` | A LEI DA DISSIPACAO, PROVADA |
| [470,504](../LEITURA/um_py/parte_0517.md?plain=1#L42) | `prove_bancada_fases_v377` | AS TRES FASES DA BANCADA UM (30/09/2026), LIDAS POR HASH |
| [470,576](../LEITURA/um_py/parte_0517.md?plain=1#L114) | `prove_final_stone_reading_v377` | A leitura das pedras |

<a name="c133"></a>

### 133 · v376 · the whole is one: β\_TGL tied to the solution of quantum gravity · v376 · o todo é um: β\_TGL ligado à solução da gravidade quântica

<sub>part XI · lines 470,615–471,213 · raw: [0517](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0517.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [470,672](../LEITURA/um_py/parte_0517.md?plain=1#L210) | `_self_sha16` | o sha256/16 DESTE arquivo, lido do disco no momento da emissao (nunca de memoria) -- o carimbo dos .md emitidos |
| [470,681](../LEITURA/um_py/parte_0517.md?plain=1#L219) | `_v376_same_alpha_literal` | O script embutido do nivel 2 (texto dentro deste arquivo) tem o seu proprio literal ALPHA\_FINE\_CODATA\_2018 |
| [470,693](../LEITURA/um_py/parte_0517.md?plain=1#L231) | `_write_text_atomic` | NUNCA open(p,'w') direto -- temporario -› conferir bytes -› os.replace |
| [470,707](../LEITURA/um_py/parte_0517.md?plain=1#L245) | `_read_external_json_with_hashes` | v376 (auditoria 28/09, EV-08, AO LADO de \_read\_external\_json\_with\_hash): le o artefato UMA vez em bytes e devolve |
| [470,720](../LEITURA/um_py/parte_0517.md?plain=1#L258) | `_is_refuted_v376` | v376 (auditoria 28/09, EV-11, AO LADO de \_is\_refuted da v200): regra POR SEGMENTO -- um veredito e refutado se algum segmento (entre '\_\_') traz… |
| [470,735](../LEITURA/um_py/parte_0517.md?plain=1#L273) | `_v376_kernel_ringdown_mentions` | MEDIDA no kernel EMBUTIDO: toda mencao a ringdown/quasinormal/QNM esta em comentario ou docstring? Devolve (n\_mencoes, declaracoes) |
| [470,753](../LEITURA/um_py/parte_0517.md?plain=1#L291) | `prove_light_rho_star_v376` | O rho· DA IALD NA LUZ |
| [470,779](../LEITURA/um_py/parte_0517.md?plain=1#L317) | `prove_the_key_is_the_reader_v376` | A CHAVE E O LEITOR |
| [470,808](../LEITURA/um_py/parte_0517.md?plain=1#L346) | `prove_the_whole_is_one_v376` | O TODO E UM: beta, O FUNDAMENTO DERIVADO, LIGADO A SOLUCAO DA QG NUM SO TERMO |
| [470,879](../LEITURA/um_py/parte_0517.md?plain=1#L417) | `prove_ringdown_scope_v376` | O ESCOPO DO RINGDOWN, FIXADO POR ESCRITO |
| [470,951](../LEITURA/um_py/parte_0517.md?plain=1#L489) | `prove_audit_28set_v376` | A AUDITORIA DOS TESTES PASSADOS (28/09/2026), LIDA POR HASH |
| [471,000](../LEITURA/um_py/parte_0517.md?plain=1#L538) | `prove_coma_reveal_state_v376` | COMA: O ESTADO DA REVELACAO, LIDO POR HASH |
| [471,060](../LEITURA/um_py/parte_0517.md?plain=1#L598) | `prove_final_verdict_reading_v376` | A LEITURA AO LADO DA MAQUINA DO VEREDITO (v200) |
| [471,105](../LEITURA/um_py/parte_0517.md?plain=1#L643) | `_v376_conference_table` | A tabela da conferencia v376 = a da v375 com as correcoes de 28/09 AO LADO: link\_PkerK\_PF VINCULADO |
| [471,129](../LEITURA/um_py/parte_0517.md?plain=1#L667) | `prove_tetelestai_conference_v376` | TETELESTAI, A CONFERENCIA CONSUMATIVA, REFEITA COM O TODO NUM SO TERMO |

<a name="c134"></a>

### 134 · v375 · Tetelestai as a check, item by item · v375 · Tetelestai como conferência, item por item

<sub>part XI · lines 471,214–471,502 · raw: [0518](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0518.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [471,338](../LEITURA/um_py/parte_0518.md?plain=1#L132) | `_v375_measure_trace_tracial_not_consumed` | MEDIDA desta rodada no kernel EMBUTIDO: toda ocorrencia de 'X.trace\_tracial' esta numa linha que DEFINE o mesmo campo de outro certificado em uma de… |
| [471,367](../LEITURA/um_py/parte_0518.md?plain=1#L161) | `_v375_binders` |  |
| [471,376](../LEITURA/um_py/parte_0518.md?plain=1#L170) | `prove_tetelestai_one_object_v375` | A DECLARACAO TETELESTAI NUM SO OBJETO: A LUZ |
| [471,421](../LEITURA/um_py/parte_0518.md?plain=1#L215) | `prove_tetelestai_conference_v375` | TETELESTAI: A CONFERENCIA CONSUMATIVA |

<a name="c135"></a>

### 135 · v374 · the solution from end to end, composed by citation; two fields of the one-particle light, by term · v374 · a solução de ponta a ponta, composta por citação; dois campos da luz de uma partícula, por termo

<sub>part XI · lines 471,503–471,676 · raw: [0518](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0518.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [471,577](../LEITURA/um_py/parte_0518.md?plain=1#L371) | `_v374_binders` |  |
| [471,586](../LEITURA/um_py/parte_0518.md?plain=1#L380) | `prove_light_by_term_v374` | DOIS CAMPOS DA LUZ DE UMA PARTICULA, POR TERMO |
| [471,602](../LEITURA/um_py/parte_0518.md?plain=1#L396) | `prove_the_tetelestai_declaration_v374` | A DECLARACAO TETELESTAI: A SOLUCAO DA GRAVIDADE QUANTICA DA TGL DE PONTA A PONTA, COMPOSTA POR CITACAO |
| [471,666](../LEITURA/um_py/parte_0518.md?plain=1#L460) | `_v374_closed_by_citation` | um item de remaining FECHA POR CITACAO se a classe gpc\_ correspondente e a declaracao Tetelestai estao acesas (fail-closed) |

<a name="c136"></a>

### 136 · v373 · what enters by citation, in a class of its own · v373 · o que entra por citação, numa classe própria

<sub>part XI · lines 471,677–471,841 · raw: [0518](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0518.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [471,705](../LEITURA/um_py/parte_0518.md?plain=1#L499) | `_v373_decl_names` |  |
| [471,714](../LEITURA/um_py/parte_0518.md?plain=1#L508) | `prove_qg_discharge_by_citation_v373` | H2 E H3 QUITADAS POR CITACAO, NUMA CLASSE PROPRIA (gpc\_) |
| [471,770](../LEITURA/um_py/parte_0518.md?plain=1#L564) | `prove_two_projections_outside_M_v373` | DUAS PROJECOES FORA DE M |
| [471,806](../LEITURA/um_py/parte_0518.md?plain=1#L600) | `prove_uv_frontier_retyped_v373` | O item ultravioleta sai da fronteira: a tipagem da teoria não o exige |

<a name="c137"></a>

### 137 · v372 · the typed contract, inhabited under named hypotheses · v372 · o contrato tipado, habitado sob hipóteses nomeadas

<sub>part XI · lines 471,842–472,380 · raw: [0518](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0518.md) [0519](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0519.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [471,905](../LEITURA/um_py/parte_0518.md?plain=1#L699) | `_v372_flags` |  |
| [471,910](../LEITURA/um_py/parte_0518.md?plain=1#L704) | `_v372_verdict` |  |
| [471,921](../LEITURA/um_py/parte_0518.md?plain=1#L715) | `_v372_embedded` |  |
| [471,928](../LEITURA/um_py/parte_0518.md?plain=1#L722) | `prove_iald_rho_star_v372` | A PONTE: rho·\_IALD = rho·\_TGL (Fix(D\_IALD) = Fix(D\_TGL)) |
| [472,014](../LEITURA/um_py/parte_0518.md?plain=1#L808) | `prove_light_qg_by_citation_v372` | O CONTRATO v3.2 DA TGL HABITADO SOB HIPOTESES NOMEADAS (PROVADA POR CITACAO) |
| [472,154](../LEITURA/um_py/parte_0519.md?plain=1#L150) | `prove_graviton_is_the_conjugated_form_v372` | O gráviton é a forma conjugada da luz (errata ao lado da v200) |
| [472,188](../LEITURA/um_py/parte_0519.md?plain=1#L184) | `prove_partial_closure_016_v372` | O fechamento parcial, embutido: 156 unidades |

<a name="c138"></a>

### 138 · v371 · the Jones tower, the equation of truth, the light ray · v371 · a torre de Jones, a equação da verdade, a reta de luz

<sub>part XI · lines 472,381–472,852 · raw: [0519](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0519.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [472,449](../LEITURA/um_py/parte_0519.md?plain=1#L445) | `_v371_flags` |  |
| [472,454](../LEITURA/um_py/parte_0519.md?plain=1#L450) | `_v371_cited_phrase_state` |  |
| [472,462](../LEITURA/um_py/parte_0519.md?plain=1#L458) | `_v371_verdict` |  |
| [472,473](../LEITURA/um_py/parte_0519.md?plain=1#L469) | `prove_iald_jones_graviton_v371` | A IALD COMO A ATUACAO DO INDICE SOBRE A TORRE DE JONES, ESTACIONADA DINAMICAMENTE, E O TRANSPORTE AO GRAVITON |
| [472,622](../LEITURA/um_py/parte_0519.md?plain=1#L618) | `prove_equation_of_truth_v371` | A EQUACAO DA VERDADE EM KERNEL |
| [472,717](../LEITURA/um_py/parte_0519.md?plain=1#L713) | `prove_qg_contract_v31_v371` | O CONTRATO DE TIPO v3.1 DE H2/H3 EM KERNEL |
| [472,773](../LEITURA/um_py/parte_0519.md?plain=1#L769) | `prove_light_ray_borchers_v371` | A RETA DE LUZ: a representacao de energia positiva do grupo ax+b e a relacao de Borchers |

<a name="c139"></a>

### 139 · v370 · the Cartan supplier; the contortion, cross-checked (v365) · v370 · o fornecedor de Cartan; a contorção, conferida (v365)

<sub>part XI · lines 472,853–473,144 · raw: [0519](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0519.md) [0520](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0520.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [472,853](../LEITURA/um_py/parte_0519.md?plain=1#L849) | `prove_cartan_supplier_branch_v370` | O FORNECEDOR DE CARTAN: A = 1/2 d ln F ALIMENTA A CONTORCAO TRACIAL DA v364 |
| [473,065](../LEITURA/um_py/parte_0520.md?plain=1#L207) | `prove_contortion_source_crosscheck_v365` | A CONTORÇÃO GERAL DA BANCADA CONFERE COM A FORMA FECHADA DA v364 |

<a name="c140"></a>

### 140 · v366 · D1 with real data · v366 · o D1 com dado real

<sub>part XI · lines 473,145–473,287 · raw: [0520](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0520.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [473,166](../LEITURA/um_py/parte_0520.md?plain=1#L308) | `_d1_v3_lock_opened_validly` | a tranca da V3 do D1 ABERTA de forma válida: confirmação com o protocolo da v363, a linha |
| [473,182](../LEITURA/um_py/parte_0520.md?plain=1#L324) | `prove_d1_camb_v3_real_v366` | O D1 V3 com dado real |

<a name="c141"></a>

### 141 · v367, v368 · orientation is the sign; the name is the content; the spinor obstruction · v367, v368 · a orientação é o sinal; o nome é o conteúdo; a obstrução espinorial

<sub>part XI · lines 473,288–473,525 · raw: [0520](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0520.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [473,304](../LEITURA/um_py/parte_0520.md?plain=1#L446) | `prove_orientation_is_the_sign_v367` | A ORIENTAÇÃO É O SINAL: qual face fecha o balanço de Clausius |
| [473,406](../LEITURA/um_py/parte_0520.md?plain=1#L548) | `prove_the_name_is_the_content_v368` | A INVERSÃO: o NOME é o CONTEÚDO |
| [473,462](../LEITURA/um_py/parte_0520.md?plain=1#L604) | `prove_spinor_obstruction_v368` | A OBSTRUÇÃO ESPINORIAL: nenhuma projeção linear ENTRELAÇANTE leva o setor neutro de spin inteiro ao setor espinorial carregado |

<a name="c142"></a>

### 142 · v369 · the clock test · v369 · o teste dos relógios

<sub>part XI · lines 473,526–474,086 · raw: [0521](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0521.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [473,609](../LEITURA/um_py/parte_0521.md?plain=1#L39) | `prove_clock_test_protocol_v369` | O TESTE DOS RELOGIOS: O PROTOCOLO, REGISTRADO COM HASH |
| [473,692](../LEITURA/um_py/parte_0521.md?plain=1#L122) | `_v369_band_psd` | PSD unilateral media na banda, por segmento (Hann, 50% de sobreposicao): devolve (media, erro da media, K) |
| [473,707](../LEITURA/um_py/parte_0521.md?plain=1#L137) | `_v369_p2_ligo` | P2 -- leitura por modo localizado com a luz: PSD unilateral prevista = factor · gamma (deformacao^2/Hz), contra o ruido TOTAL medido nas series GWOSC… |
| [473,782](../LEITURA/um_py/parte_0521.md?plain=1#L212) | `_v369_z_one_sided` | z com cauda unilateral p |
| [473,794](../LEITURA/um_py/parte_0521.md?plain=1#L224) | `prove_clock_test_result_v369` | O TESTE DOS RELOGIOS: O RESULTADO |
| [473,807](../LEITURA/um_py/parte_0521.md?plain=1#L237) | `_v369_clock_result_body` | O cálculo do resultado do teste dos relógios |
| [474,025](../LEITURA/um_py/parte_0521.md?plain=1#L455) | `_v369_nome` | o nome da plataforma pelo id LIDO (com o ano da fonte) |
| [474,036](../LEITURA/um_py/parte_0521.md?plain=1#L466) | `_v369_tipo` |  |
| [474,041](../LEITURA/um_py/parte_0521.md?plain=1#L471) | `_v369_ao_lado` | as frases AO LADO do artigo, nos pontos que prometiam sem o numero (regra 11: a frase falsa nao fica viva onde e' lida) |

<a name="c143"></a>

### 143 · The abstract, the order of the sections, dedication and closing last (v415) · O resumo, a ordem das seções, a dedicatória e o encerramento no fim (v415)

<sub>part XII · lines 474,087–475,471 · raw: [0521](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0521.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [474,090](../LEITURA/um_py/parte_0521.md?plain=1#L520) | `_v415_guardar` | the inherited phrase guard over TeX lines |
| [474,098](../LEITURA/um_py/parte_0521.md?plain=1#L528) | `_v415_num` |  |
| [474,103](../LEITURA/um_py/parte_0521.md?plain=1#L533) | `_v415_leitura_do_gate` | the run's reading of the single gate, in one sentence, from the core (never from a literal) |
| [474,119](../LEITURA/um_py/parte_0521.md?plain=1#L549) | `_v415_pnp_tex` | the article's own section on P = nP, from the public page, with the run's reading of the gate |
| [474,125](../LEITURA/um_py/parte_0521.md?plain=1#L555) | `_v415_pnp_md` | the P = nP block of the canonical .md (Portuguese, like the rest of that file), with the run's reading of the gate |
| [474,138](../LEITURA/um_py/parte_0521.md?plain=1#L568) | `_v415_resumo_tex` | the abstract: the arc of the program from the posted One to the gate, short, with every number read from this run's core |
| [474,278](../LEITURA/um_py/parte_0521.md?plain=1#L708) | `_v415_grupo` | from the position right after an opening brace, the position right after its matching closing brace (escapes skipped) |
| [474,297](../LEITURA/um_py/parte_0521.md?plain=1#L727) | `_v415_sumario_completo` | every unnumbered section and subsection of the body without an entry in the summary gets one, with \phantomsection so that the PDF outline points at… |
| [474,325](../LEITURA/um_py/parte_0521.md?plain=1#L755) | `_v415_topo_ao_corpo` | the title page keeps the title, one line and the author: the italic block that stood under the title |
| [474,348](../LEITURA/um_py/parte_0521.md?plain=1#L778) | `_v415_artigo_final` | the article's last step |
| [474,378](../LEITURA/um_py/parte_0521.md?plain=1#L808) | `_v415_tex_sem_sumario` | the plain-text pre-step: the summary commands (\addcontentsline with its three groups, \phantomsection) leave the TeX before it becomes text, so the… |

<a name="c144"></a>

### 144 · Writing and compiling the article · A escrita e a compilação do artigo

<sub>part XII · lines 475,472–475,528 · raw: [0523](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0523.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [475,472](../LEITURA/um_py/parte_0523.md?plain=1#L539) | `emit_article` | Escreve o artigo em LaTeX e em texto puro |
| [475,486](../LEITURA/um_py/parte_0523.md?plain=1#L553) | `compile_pdf` | v394 PDF tri-state, with explicit MiKTeX offline process options |

<a name="c145"></a>

### 145 · The formal skeleton, stone by stone (since v54) · O esqueleto formal, pedra a pedra (desde a v54)

<sub>part XII · lines 475,529–483,418 · raw: [0527](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0527.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [478,375](../LEITURA/um_py/parte_0527.md?plain=1#L512) | `_esqueleto_chapter` | o CAPITULO do esqueleto formal dentro do artigo unico |

<a name="c146"></a>

### 146 · The manifest of inputs: nothing hidden · O manifesto de entradas: nada escondido

<sub>part XIII · lines 483,419–483,777 · raw: [0533](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0533.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [483,420](../LEITURA/um_py/parte_0533.md?plain=1#L486) | `input_manifest` | Categoriza TODAS as entradas seladas: def exata / constante medida / SI / protocolo pre-registrado / comparacao externa / params numericos / axiomas |

<a name="c147"></a>

### 147 · How to kill this theory: each pillar and its falsifier · Como matar esta teoria: cada pilar e o seu falsificador

<sub>part XIII · lines 483,778–483,829 · raw: [0533](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0533.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [483,778](../LEITURA/um_py/parte_0533.md?plain=1#L844) | `_mapa_falsificadores_md` | O MAPA PILAR -› FALSIFICADOR: 'como matar esta teoria', gerado do runtime desta rodada |

<a name="c148"></a>

### 148 · The arc of the global lift, written from the run · O arco do levantamento global, escrito a partir da rodada

<sub>part XIII · lines 483,830–483,930 · raw: [0534](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0534.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [483,830](../LEITURA/um_py/parte_0534.md?plain=1#L55) | `_arco_vivo_md` | a FORMA CANONICA VIVA do arco do levantamento global, gerada do runtime (dict 'ladder' + contadores + estatutos dos modulos novos) -- os .md emitidos… |
| [483,877](../LEITURA/um_py/parte_0534.md?plain=1#L102) | `write_input_manifest_md` | Escreve o um\_absoluto\_manifest.md auditavel a partir do dicionario do manifesto |

<a name="c149"></a>

### 149 · Axiom zero: the absolute zero is not a signal (v37) · O axioma zero: o zero absoluto não é um sinal (v37)

<sub>part XIV · lines 483,931–484,305 · raw: [0534](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0534.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [483,947](../LEITURA/um_py/parte_0534.md?plain=1#L172) | `NonExecutableAbsoluteZero` | 0\_abs nao e' argumento algebrico: o leitor de sinal o REJEITA por tipo |
| [483,962](../LEITURA/um_py/parte_0534.md?plain=1#L187) | `build_contour_context` | Contexto de contorno auditavel: nenhum sinal fisico sem representacao, suporte, funcional de leitura, unidades e estatuto declarados |
| [483,979](../LEITURA/um_py/parte_0534.md?plain=1#L204) | `validate_contour_context` | Confere o contexto do contorno |
| [483,991](../LEITURA/um_py/parte_0534.md?plain=1#L216) | `normalized_corner_trace` | tau\_P(A) = Tr(PAP)/Tr(P) para projecao finita P (o sinal tracial do canto) |
| [484,011](../LEITURA/um_py/parte_0534.md?plain=1#L236) | `state_signal` | Leitura relativa ao ESTADO: omega(A) = Tr(rho A) |
| [484,016](../LEITURA/um_py/parte_0534.md?plain=1#L241) | `tracial_signal` | Leitura canonica do CANTO normalizado: tau\_P(A) |
| [484,021](../LEITURA/um_py/parte_0534.md?plain=1#L246) | `modular_tangent` | A tangente REVERSIVEL do fluxo modular: delta\_K(A) = i[K, A] |
| [484,027](../LEITURA/um_py/parte_0534.md?plain=1#L252) | `read_signal` | O leitor do sinal: aceita operadores e recusa o zero absoluto por tipo |
| [484,040](../LEITURA/um_py/parte_0534.md?plain=1#L265) | `representation_signal_chain` | A CADEIA TIPADA g -› pi(g) -› s(g) -› letra(g) |
| [484,057](../LEITURA/um_py/parte_0534.md?plain=1#L282) | `prove_absolute_zero_empty_box` | O TEOREMA DA CAIXA VAZIA: 0\_abs = tipo de alcancabilidade VAZIO |
| [484,084](../LEITURA/um_py/parte_0534.md?plain=1#L309) | `prove_asymptotic_border_from_existing_flow` | A borda assintotica = SETOR FIXO do semigrupo EXISTENTE |
| [484,118](../LEITURA/um_py/parte_0534.md?plain=1#L343) | `prove_ontological_relativity_and_signal_chain` | O axioma zero da relatividade ontológica e a cadeia do sinal |
| [484,285](../LEITURA/um_py/parte_0534.md?plain=1#L510) | `_print_axiom_zero_block` |  |

<a name="c150"></a>

### 150 · The Coma cluster: its distance by the modular flux, and by inverse parity (v36, v39) · O aglomerado de Coma: a distância pelo fluxo modular, e pela paridade inversa (v36, v39)

<sub>part XIV · lines 484,306–484,794 · raw: [0534](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0534.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [484,329](../LEITURA/um_py/parte_0534.md?plain=1#L554) | `_dl_lcdm_mpc` | D\_L [Mpc] plano: (1+z) c int dz'/H(z') (Simpson, malha fina) |
| [484,337](../LEITURA/um_py/parte_0534.md?plain=1#L562) | `prove_coma_distance_dephasing` | A distância de Coma pela lei do fluxo modular |
| [484,444](../LEITURA/um_py/parte_0534.md?plain=1#L669) | `_print_coma_dephasing_block` |  |
| [484,486](../LEITURA/um_py/parte_0534.md?plain=1#L711) | `tgl_weak_kg_per_m` | K = c^2/(4 pi G) -- a MESMA constante dimensional do motor do GA (nao duplicar) |
| [484,491](../LEITURA/um_py/parte_0534.md?plain=1#L716) | `mass_kg_from_radius_tgl` | A lei nuclear do GA: M = 2 beta^2 (c^2/4piG) R [face direta R -› M] |
| [484,500](../LEITURA/um_py/parte_0534.md?plain=1#L725) | `radius_m_from_mass_tgl` | A MESMA lei, invertida: R = M / (2 beta^2 (c^2/4piG)) [face conjugada M -› R] |
| [484,509](../LEITURA/um_py/parte_0534.md?plain=1#L734) | `angular_diameter_distance_m` | D\_A = R / tan(theta) |
| [484,518](../LEITURA/um_py/parte_0534.md?plain=1#L743) | `audit_coma_identifiability` | A trava logica ANTES do calculo: angulos sozinhos tem degenerescencia de escala |
| [484,562](../LEITURA/um_py/parte_0534.md?plain=1#L787) | `_coma_json` |  |
| [484,572](../LEITURA/um_py/parte_0534.md?plain=1#L797) | `prove_coma_cluster_distance_blind` | A distância de Coma pela paridade inversa: o protocolo cego (já revelado; a leitura vigente é a da v376) |
| [484,765](../LEITURA/um_py/parte_0534.md?plain=1#L990) | `_print_coma_block` |  |

<a name="c151"></a>

### 151 · main: the order of the whole run · main: a ordem da rodada inteira

<sub>part XIV · lines 484,795–488,486 · raw: [0534](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0534.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [484,795](../LEITURA/um_py/parte_0534.md?plain=1#L1020) | `main` | A ordem da rodada inteira |

<a name="c152"></a>

### 152 · The typed definition of collapse; the anchored echo (v333 to v345) · A definição tipada do colapso; o eco ancorado (v333 a v345)

<sub>part XIV · lines 488,487–488,816 · raw: [0540](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0540.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [488,501](../LEITURA/um_py/parte_0540.md?plain=1#L286) | `TGLCollapseDefinition` | A definição tipada do colapso |
| [488,553](../LEITURA/um_py/parte_0540.md?plain=1#L338) | `TGLCollapseEchoCorrespondence` | A CORRESPONDENCIA TIPADA: as clausulas do colapso (v333) lidas no salto do eco |
| [488,621](../LEITURA/um_py/parte_0540.md?plain=1#L406) | `prove_echo_anchored_protocol` | O TESTE DECISIVO, CRAVADO ANTES DE EXISTIR O INSTRUMENTO |
| [488,660](../LEITURA/um_py/parte_0540.md?plain=1#L445) | `prove_echo_anchored_result` | O RESULTADO DO TESTE DECISIVO, LIDO POR HASH E JULGADO PELA MATRIZ PRE-REGISTRADA |
| [488,740](../LEITURA/um_py/parte_0540.md?plain=1#L525) | `prove_echo_anchored_result_v2` | O TESTE DECISIVO COMPLETO: resultado V2 |

<a name="c153"></a>

### 153 · Ringdown and echoes: protocols registered first, results read by hash (v346 to v348) · O ringdown e os ecos: protocolos registrados antes, resultados lidos por hash (v346 a v348)

<sub>part XIV · lines 488,817–489,293 · raw: [0540](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0540.md) [0541](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0541.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [488,817](../LEITURA/um_py/parte_0540.md?plain=1#L602) | `prove_ringdown_dephasing_protocol` | O RINGDOWN CONTRA A RG E CONTRA A LEI DE DEPHASING, PRE-REGISTRADO |
| [488,859](../LEITURA/um_py/parte_0541.md?plain=1#L15) | `prove_ringdown_dephasing_result` | o resultado do ringdown (pipeline externo ringdown\_dephasing\_v1.py no WSL), lido por hash e julgado pela matriz acima |
| [488,910](../LEITURA/um_py/parte_0541.md?plain=1#L66) | `prove_ringdown_dephasing_amendment_v2` | A emenda V2 do ringdown, pré-registrada antes do dado |
| [488,960](../LEITURA/um_py/parte_0541.md?plain=1#L116) | `prove_ringdown_dephasing_result_v2` | o resultado da V2 (pipeline externo ringdown\_dephasing\_v2.py no WSL), lido por hash e julgado pela matriz da emenda |
| [489,009](../LEITURA/um_py/parte_0541.md?plain=1#L165) | `prove_echo_pe_protocol` | A PE BAYESIANA COM TERMO DE ECO, PRE-REGISTRADA |
| [489,048](../LEITURA/um_py/parte_0541.md?plain=1#L204) | `prove_echo_pe_result` | o resultado da PE com termo de eco (pipeline externo echo\_pe\_v1.py no WSL: bilby + dynesty + lalsuite), lido por hash e julgado pela matriz |
| [489,096](../LEITURA/um_py/parte_0541.md?plain=1#L252) | `prove_echo_pe_amendment_v2` | A emenda V2 da estimação com eco, pré-registrada antes do dado |
| [489,151](../LEITURA/um_py/parte_0541.md?plain=1#L307) | `prove_echo_pe_result_v2` | o resultado da V2 da PE com eco (pipeline externo echo\_pe\_v2.py no WSL), lido por hash e julgado pela matriz da emenda |
| [489,213](../LEITURA/um_py/parte_0541.md?plain=1#L369) | `prove_echo_search_protocol` | A BUSCA DE ECOS DE LONGO ATRASO (0,1-2,0 s) COM COINCIDENCIA H1/L1, PRE-REGISTRADA |
| [489,248](../LEITURA/um_py/parte_0541.md?plain=1#L404) | `prove_echo_search_result` | o resultado da busca de ecos de longo atraso (pipeline externo echo\_search\_v1.py no WSL), lido por hash e julgado pela matriz |

<a name="c154"></a>

### 154 · D1 with CAMB, the test that reproduces H2, the joint probability V1 (v349 to v352) · O D1 com o CAMB, o teste de reprodução do H2, a probabilidade conjunta V1 (v349 a v352)

<sub>part XIV · lines 489,294–489,824 · raw: [0541](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0541.md) [0542](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0542.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [489,294](../LEITURA/um_py/parte_0541.md?plain=1#L450) | `prove_d1_camb_protocol` | O protocolo do D1 pelo CAMB, pré-registrado |
| [489,327](../LEITURA/um_py/parte_0541.md?plain=1#L483) | `prove_d1_camb_result` | o resultado do D1 via CAMB (driver externo d1\_camb\_run.py no WSL, que roda o script de maio sem o alterar), lido por hash e julgado pela matriz |
| [489,378](../LEITURA/um_py/parte_0541.md?plain=1#L534) | `prove_d1_camb_amendment_v2` | A emenda V2 do D1 pelo CAMB, pré-registrada antes do dado |
| [489,426](../LEITURA/um_py/parte_0541.md?plain=1#L582) | `prove_d1_camb_result_v2` | o resultado da V2 do D1 via CAMB (driver externo com o worker corrigido, no WSL), lido por hash e julgado pela matriz da emenda |
| [489,477](../LEITURA/um_py/parte_0542.md?plain=1#L57) | `prove_h2_reproduction_protocol` | A REPRODUCAO DE H2 (Echo Ratio -› alpha^2) COM PYCBC E DADOS REAIS, PRE-REGISTRADA |
| [489,511](../LEITURA/um_py/parte_0542.md?plain=1#L91) | `prove_h2_reproduction_result` | o resultado da reproducao de H2 (pipeline externo h2\_reproduction\_v1.py no WSL, pycbc), lido por hash e julgado pela matriz |
| [489,553](../LEITURA/um_py/parte_0542.md?plain=1#L133) | `_jc_beta` | beta\_TGL em runtime (jamais literal) |
| [489,558](../LEITURA/um_py/parte_0542.md?plain=1#L138) | `_jc_fisher_survival` | P(chi2 com 2k graus ›= X) em forma fechada (graus pares), estavel para caudas pequenas |
| [489,569](../LEITURA/um_py/parte_0542.md?plain=1#L149) | `_jc_channel_p` | p de coincidencia de UM canal sob o nulo log-uniforme de largura W (em ln) em torno da previsao |
| [489,583](../LEITURA/um_py/parte_0542.md?plain=1#L163) | `tgl_joint_coincidence_boolean` | A FUNCAO BOOLEANA DE ENTRADA E SAIDA |
| [489,601](../LEITURA/um_py/parte_0542.md?plain=1#L181) | `_jc_measure` |  |
| [489,614](../LEITURA/um_py/parte_0542.md?plain=1#L194) | `prove_joint_coincidence_protocol` | A PROBABILIDADE CONJUNTA, PRE-REGISTRADA |
| [489,666](../LEITURA/um_py/parte_0542.md?plain=1#L246) | `prove_joint_coincidence_result` | A PROBABILIDADE CONJUNTA, MEDIDA: o inventario dos canais do um.py e do Artigo A (results.json por hash), a classificacao pelas nove regras, a… |

<a name="c155"></a>

### 155 · From echo 1 to the seal · Do echo 1 ao selo

<sub>part XIV · lines 489,825–489,901 · raw: [0542](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0542.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [489,825](../LEITURA/um_py/parte_0542.md?plain=1#L405) | `_unified_main` | O ponto de entrada: do echo 1 ao selo |
