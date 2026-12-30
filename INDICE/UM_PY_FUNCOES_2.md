<!-- INDICE · gerado por tools/custodia_g1/indice_um_py.py; não editar · selo v421 -->
# The functions of um.py (v421), page 2 of 3 · As funções do um.py

[README](../README.md) · [index · índice](README.md) · [um.py I–X](UM_PY.md) · [um.py XI–XIV](UM_PY_2.md) · [subjects · assuntos](ASSUNTOS.md) · functions · funções [1](UM_PY_FUNCOES_1.md) **2** [3](UM_PY_FUNCOES_3.md) · registers · registros [1](UM_PY_REGISTROS_1.md) [2](UM_PY_REGISTROS_2.md) · repository · repositório [1](REPOSITORIO.md) [2](REPOSITORIO_2.md) [3](REPOSITORIO_3.md) · README [1](README_PARTE_1.md) [2](README_PARTE_2.md) [3](README_PARTE_3.md) [4](README_PARTE_4.md)

<sub>Raw, for readers that open one URL at a time · *em texto puro, para quem abre uma URL por vez*: [README.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README.md) · [UM_PY.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY.md) · [UM_PY_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_2.md) · [ASSUNTOS.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/ASSUNTOS.md) · [UM_PY_FUNCOES_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_FUNCOES_1.md) · [UM_PY_FUNCOES_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_FUNCOES_3.md) · [UM_PY_REGISTROS_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_REGISTROS_1.md) · [UM_PY_REGISTROS_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_REGISTROS_2.md) · [REPOSITORIO.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO.md) · [REPOSITORIO_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO_2.md) · [REPOSITORIO_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO_3.md) · [README_PARTE_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_1.md) · [README_PARTE_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_2.md) · [README_PARTE_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_3.md) · [README_PARTE_4.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_4.md)</sub>

Every function and class of the first level of `um.py`, in the order of the file, with the line where it begins and the title its own docstring gives. *Cada função e classe de primeiro nível do `um.py`, na ordem do arquivo, com a linha em que começa e o título que a própria docstring dá.*

<a name="c84"></a>

### 84 · The numerical scripts of the bench, run again (v361) · Os scripts numéricos da bancada, reexecutados (v361)

<sub>part IX · lines 278,924–279,056 · raw: [0295](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0295.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [278,947](../LEITURA/um_py/parte_0295.md?plain=1#L231) | `_bench_corpus_bytes` | Le um arquivo do corpus embutido, conferindo bytes e sha256 contra o registro (falha visivel, nunca ok falso) |
| [278,960](../LEITURA/um_py/parte_0295.md?plain=1#L244) | `_bench_json_leaves` |  |
| [278,973](../LEITURA/um_py/parte_0295.md?plain=1#L257) | `prove_bench_numerical_reproduction` | A BANCADA EXECUTAVEL (1) |

<a name="c85"></a>

### 85 · The recognition engine and the Lean controls (v361, v362) · O motor do reconhecimento e os controles Lean (v361, v362)

<sub>part IX · lines 279,057–279,565 · raw: [0295](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0295.md) [0296](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0296.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [279,069](../LEITURA/um_py/parte_0295.md?plain=1#L353) | `_v361_pinch` |  |
| [279,076](../LEITURA/um_py/parte_0295.md?plain=1#L360) | `_v361_herm_fn` |  |
| [279,081](../LEITURA/um_py/parte_0295.md?plain=1#L365) | `_v361_flow` |  |
| [279,086](../LEITURA/um_py/parte_0295.md?plain=1#L370) | `_recognition_reading_modes` | os dois modos de leitura do reconhecimento, sem duplicar o pinching do motor |
| [279,159](../LEITURA/um_py/parte_0295.md?plain=1#L443) | `_cocycle_diamond_remainder_consumer` | o resto do diamante consumido pelo cociclo, na convencao auditada (a = vacuo, b = referencia) |
| [279,399](../LEITURA/um_py/parte_0296.md?plain=1#L109) | `_bench_archive_v361_bytes` | Le um arquivo do complemento v361 (LZMA) conferindo tamanho e sha256 contra o indice |
| [279,417](../LEITURA/um_py/parte_0296.md?plain=1#L127) | `_bench_any_bytes` | Lê um arquivo da bancada, do corpus ou do complemento |
| [279,445](../LEITURA/um_py/parte_0296.md?plain=1#L155) | `prove_bench_lean_controls` | A BANCADA EXECUTAVEL (2) |

<a name="c86"></a>

### 86 · The joint probability V2: protocol and result (v363) · A probabilidade conjunta V2: protocolo e resultado (v363)

<sub>part X · lines 279,566–279,690 · raw: [0296](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0296.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [279,572](../LEITURA/um_py/parte_0296.md?plain=1#L282) | `prove_joint_coincidence_protocol_v2` | A PROBABILIDADE CONJUNTA V2, PRE-REGISTRADA |
| [279,613](../LEITURA/um_py/parte_0296.md?plain=1#L323) | `prove_joint_coincidence_result_v2` | A PROBABILIDADE CONJUNTA V2, MEDIDA sobre o inventario da V1 desta rodada, pelas regras da V2 |

<a name="c87"></a>

### 87 · The joint probability V3; the protocol V3 of D1 (v363, v370) · A probabilidade conjunta V3; o protocolo V3 do D1 (v363, v370)

<sub>part X · lines 279,691–280,047 · raw: [0296](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0296.md) [0297](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0297.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [279,699](../LEITURA/um_py/parte_0296.md?plain=1#L409) | `prove_joint_coincidence_protocol_v3` | A PROBABILIDADE CONJUNTA V3, PRE-REGISTRADA |
| [279,816](../LEITURA/um_py/parte_0296.md?plain=1#L526) | `prove_joint_coincidence_result_v3` | A PROBABILIDADE CONJUNTA V3, MEDIDA sobre o inventario da V1 desta rodada MAIS as chaves do core que a V1/V2 nao liam |
| [280,008](../LEITURA/um_py/parte_0297.md?plain=1#L79) | `prove_d1_camb_protocol_v3` | O PROTOCOLO V3 DO D1, PRE-REGISTRADO |

<a name="c88"></a>

### 88 · The torsion supplier, the small diamond on the lattice, the D1 pipeline (v364) · O fornecedor de torção, o diamante pequeno na rede, o pipeline do D1 (v364)

<sub>part X · lines 280,048–280,437 · raw: [0297](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0297.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [280,072](../LEITURA/um_py/parte_0297.md?plain=1#L143) | `prove_tracial_torsion_supplier` | O FORNECEDOR DE TORCAO EM FORMA FECHADA |
| [280,211](../LEITURA/um_py/parte_0297.md?plain=1#L282) | `prove_small_diamond_lattice` | O DIAMANTE PEQUENO NA REDE: o primeiro coeficiente nao geometrico, MEDIDO |
| [280,335](../LEITURA/um_py/parte_0297.md?plain=1#L406) | `prove_d1_camb_v3_pipeline` | O PIPELINE DA V3 DO D1, CONSTRUIDO CEGO E TRANCADO |

<a name="c89"></a>

### 89 · The posted One, typed; the dynamics of the shear (v364, v365) · O Um posto, tipado; a dinâmica do cisalhamento (v364, v365)

<sub>part X · lines 280,438–280,728 · raw: [0297](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0297.md) [0298](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0298.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [280,438](../LEITURA/um_py/parte_0297.md?plain=1#L509) | `prove_um_posto_inscription` | O Um posto, tipado |
| [280,579](../LEITURA/um_py/parte_0298.md?plain=1#L66) | `prove_um_posto_relation_v365` | ERRATA AO LADO: O UM POSTO É RELAÇÃO |
| [280,654](../LEITURA/um_py/parte_0298.md?plain=1#L141) | `prove_torsion_shear_dynamics_v365` | A VISCOSIDADE NEGATIVA NA DINÂMICA: O CISALHAMENTO DECAI |

<a name="c90"></a>

### 90 · v392 · fourteen modules, the curved field law as a conditional term, the engine of the registers · v392 · catorze módulos, a lei de campo curva como termo condicional, o motor dos registros

<sub>part XI · lines 280,729–292,512 · raw: [0309](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0309.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [292,176](../LEITURA/um_py/parte_0309.md?plain=1#L320) | `_v392_guarda_texto` | P18: a guarda de texto das cinco regras (aplica-se ao texto NOVO) |
| [292,194](../LEITURA/um_py/parte_0309.md?plain=1#L338) | `_v392_scan_tokens` | a varredura lexical RECURSIVA dos fontes (TGL/ e TGLExt/, inclusive TGLExt/O16), sem seguir juncao nem link |
| [292,228](../LEITURA/um_py/parte_0309.md?plain=1#L372) | `_v392_sorry_detects` | o detector de sorry dos controles Lean: aceita o aviso do Lean 4.31 (crases) e o antigo (aspas simples/tipograficas) E le o sorryAx de '#print axioms' |
| [292,237](../LEITURA/um_py/parte_0309.md?plain=1#L381) | `_v392_sorry_fixture_ok` | autoteste SEM Lean do detector de sorry: a saida REAL do Lean da bancada para um 'by sorry' (probe SorryTerm, embutida no arquivo v361) nos dois… |
| [292,251](../LEITURA/um_py/parte_0309.md?plain=1#L395) | `pedras_v392` | AS PEDRAS: catorze modulos novos no kernel |
| [292,306](../LEITURA/um_py/parte_0309.md?plain=1#L450) | `varredura_e_sorry_v392` | dois consertos de barreira, AO LADO (o gate nao os le): (1) a varredura lexical de tokens proibidos passa a ser RECURSIVA |
| [292,324](../LEITURA/um_py/parte_0309.md?plain=1#L468) | `_v392_axiom_coverage` | KH-N1 (a): a COBERTURA do axiom\_report no fecho inteiro |
| [292,343](../LEITURA/um_py/parte_0309.md?plain=1#L487) | `_v392_sha256_bytes` |  |
| [292,348](../LEITURA/um_py/parte_0309.md?plain=1#L492) | `_v392_caminho` | le um caminho (lista de chaves str / indices int) num dict/lista aninhado |
| [292,366](../LEITURA/um_py/parte_0309.md?plain=1#L510) | `_v392_fonte_bytes` | le o arquivo-fonte PINADO |
| [292,380](../LEITURA/um_py/parte_0309.md?plain=1#L524) | `_v392_beta_runtime` | beta calculado NESTE rito: SEALED\_CODATA\_ALPHA (alfa CODATA 2018 do proprio um.py) x sqrt(e) |
| [292,386](../LEITURA/um_py/parte_0309.md?plain=1#L530) | `_v392_op` |  |
| [292,424](../LEITURA/um_py/parte_0309.md?plain=1#L568) | `_v392_registro` | O MOTOR DOS REGISTROS (13/10/2026): interpreta um 'spec' (dados) e devolve o registro |
| [292,503](../LEITURA/um_py/parte_0309.md?plain=1#L647) | `_v392_rodar_registros` | roda todos os registros por spec, em ordem |

<a name="c91"></a>

### 91 · v421 · the elimination of the letters, the pieces of the machine and the cost per letter, the spectral action of the pair and the shadow of the graviton, and let there be light · v421 · a eliminação das letras, as peças da máquina e o custo por letra, a ação espectral do par e a sombra do gráviton, e o haja luz

<sub>part XI · lines 292,513–323,263 · raw: [0309](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0309.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [292,516](../LEITURA/um_py/parte_0309.md?plain=1#L660) | `_v421_secao_tex` | the article section, checked by the phrase guard before it is emitted (violation = visible failure) |
| [292,524](../LEITURA/um_py/parte_0309.md?plain=1#L668) | `_v421_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |

<a name="c92"></a>

### 92 · v420 · the operator of the frontier, the clock of the floor, the frontier as the existential cost of the referential beam of the Name · v420 · o operador da fronteira, o relógio do piso, a fronteira como o custo existencial do feixe referencial do Nome

<sub>part XI · lines 323,264–324,536 · raw: [0344](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0344.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [323,267](../LEITURA/um_py/parte_0344.md?plain=1#L306) | `_v420_secao_tex` | the article section, checked by the phrase guard before it is emitted (violation = visible failure) |
| [323,275](../LEITURA/um_py/parte_0344.md?plain=1#L314) | `_v420_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |

<a name="c93"></a>

### 93 · v419 · the constant of light, the Lorentz signature from the pair, the machine of the deaths · v419 · a constante da luz, a assinatura de Lorentz a partir do par, a máquina das mortes

<sub>part XI · lines 324,537–346,075 · raw: [0346](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0346.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [324,544](../LEITURA/um_py/parte_0346.md?plain=1#L26) | `_v419_oraculo_em_nome` | True when every mention of an oracle in the unit (or of a Turing reader, or of a reader that returns Z) is freed by the v417 rule |
| [324,570](../LEITURA/um_py/parte_0346.md?plain=1#L52) | `_v419_travessia` | the crossing of the v417 (\_v417\_travessia), with rule F43 freed also where every mention of the oracle is freed by \_v419\_oraculo\_em\_nome |
| [324,589](../LEITURA/um_py/parte_0346.md?plain=1#L71) | `_v419_secao_tex` | the article section, checked by the phrase guard before it is emitted (violation = visible failure) |
| [324,597](../LEITURA/um_py/parte_0346.md?plain=1#L79) | `_v419_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |

<a name="c94"></a>

### 94 · v418 · the bound of the reader, the arrow rule, 2-SAT on a tape machine, the wedges · v418 · a cota do leitor, a regra da seta, 2-SAT numa máquina de fita, as cunhas

<sub>part XI · lines 346,076–356,441 · raw: [0368](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0368.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [346,079](../LEITURA/um_py/parte_0368.md?plain=1#L739) | `_v418_secao_tex` | the article section, checked by the phrase guard before it is emitted (violation = visible failure) |
| [346,087](../LEITURA/um_py/parte_0368.md?plain=1#L747) | `_v418_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |

<a name="c95"></a>

### 95 · v417 · the frontier in textbook definitions, a total machine for SAT, the measured costs · v417 · a fronteira nas definições do livro-texto, uma máquina total para SAT, os custos medidos

<sub>part XI · lines 356,442–369,812 · raw: [0381](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0381.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [356,445](../LEITURA/um_py/parte_0381.md?plain=1#L497) | `_v417_oraculo_negado` | True when every mention of an oracle (or of a Turing reader, or of a reader that returns Z) in the unit is a denial |
| [356,456](../LEITURA/um_py/parte_0381.md?plain=1#L508) | `_v417_travessia` | the crossing of the inherited phrase guard, with its rule on the oracle narrowed to what it protects: a unit that only DENIES the oracle, or only… |
| [356,476](../LEITURA/um_py/parte_0381.md?plain=1#L528) | `_v417_secao_tex` | the article section, checked by the phrase guard before it is emitted (violation = visible failure) |
| [356,484](../LEITURA/um_py/parte_0381.md?plain=1#L536) | `_v417_third_party` | the third-party files against this rite: each file of the index is among the files the formal hash counts, with the pinned sha256 and the header that… |
| [356,508](../LEITURA/um_py/parte_0381.md?plain=1#L560) | `_v417_producao_de_z` | the direct production of Z, recomputed at every rite |
| [356,559](../LEITURA/um_py/parte_0381.md?plain=1#L611) | `_v417_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |

<a name="c96"></a>

### 96 · v416 · elimination over GF(2) as a machine, the pruning of the search, the reader as a function · v416 · a eliminação sobre GF(2) como máquina, a poda da busca, o leitor como função

<sub>part XI · lines 369,813–377,147 · raw: [0395](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0395.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [369,815](../LEITURA/um_py/parte_0395.md?plain=1#L557) | `_v416_secao_tex` | the article section, checked by the inherited phrase guard before it is emitted (violation = visible failure) |
| [369,823](../LEITURA/um_py/parte_0395.md?plain=1#L565) | `_v416_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |
| [369,843](../LEITURA/um_py/parte_0395.md?plain=1#L585) | `_v416_base_included` | Inclusion by path: take away the paths v414, v415 and v416 add and what is left must be exactly the pinned set of the base |

<a name="c97"></a>

### 97 · v415 · the machine with the reader decides SAT; the degree of the final proof · v415 · a máquina com o leitor decide SAT; o degrau da prova final

<sub>part XI · lines 377,148–380,621 · raw: [0403](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0403.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [377,150](../LEITURA/um_py/parte_0403.md?plain=1#L830) | `_v415_secao_tex` | the article section, checked by the inherited phrase guard before it is emitted (violation = visible failure) |
| [377,158](../LEITURA/um_py/parte_0403.md?plain=1#L838) | `_v415_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |
| [377,178](../LEITURA/um_py/parte_0403.md?plain=1#L858) | `_v415_base_included` | Inclusion by path: take away the paths v414 and v415 add and what is left must be exactly the pinned set of the sealed base |

<a name="c98"></a>

### 98 · v414 · the reproducible single file: inputs checked first, the seal shown last · v414 · o arquivo único reprodutível: as entradas conferidas antes, o selo exposto no fim

<sub>part XI · lines 380,622–382,637 · raw: [0407](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0407.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [380,624](../LEITURA/um_py/parte_0407.md?plain=1#L364) | `_v414_secao_tex` | the article section, checked by the inherited phrase guard before it is emitted (violation = visible failure) |
| [380,632](../LEITURA/um_py/parte_0407.md?plain=1#L372) | `_v414_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |
| [380,652](../LEITURA/um_py/parte_0407.md?plain=1#L392) | `_v414_sha256` |  |
| [380,656](../LEITURA/um_py/parte_0407.md?plain=1#L396) | `_v414_sha_path` |  |
| [380,664](../LEITURA/um_py/parte_0407.md?plain=1#L404) | `_v414_embedded_formal_hash` | The formal hash of exactly what this file embeds (same rule as sha256\_directory) |
| [380,678](../LEITURA/um_py/parte_0407.md?plain=1#L418) | `_v414_input_path` | 'cache/...' under the cache |
| [380,690](../LEITURA/um_py/parte_0407.md?plain=1#L430) | `_v414_inputs_before` | Every pinned input, by sha256, before anything is computed |
| [380,725](../LEITURA/um_py/parte_0407.md?plain=1#L465) | `_v414_external_inputs` | What stood beside the run: the check before the computation and the listing after it |
| [380,761](../LEITURA/um_py/parte_0407.md?plain=1#L501) | `_v414_embedded_on_disk` |  |
| [380,773](../LEITURA/um_py/parte_0407.md?plain=1#L513) | `_v414_base_included` | Inclusion by path: take away the paths this version adds and what is left must be exactly the pinned set of the base |
| [380,779](../LEITURA/um_py/parte_0407.md?plain=1#L519) | `_v414_lean_library_ready` | The built Mathlib is in the packages: its root olean is non-trivial and the library has its oleans (offline guard) |
| [380,804](../LEITURA/um_py/parte_0407.md?plain=1#L544) | `_v414_at` |  |
| [380,810](../LEITURA/um_py/parte_0407.md?plain=1#L550) | `_v414_cross_check` | Seal, core and program must say the same thing: the fields are required, and an absence is a refusal |
| [380,832](../LEITURA/um_py/parte_0407.md?plain=1#L572) | `_v414_verify_local` | The run checks its own fresh objects, on this disk, before showing the seal |
| [380,889](../LEITURA/um_py/parte_0407.md?plain=1#L629) | `_v414_seal_tmp` |  |
| [380,893](../LEITURA/um_py/parte_0407.md?plain=1#L633) | `_v414_sidecar_tmp` |  |
| [380,897](../LEITURA/um_py/parte_0407.md?plain=1#L637) | `_v414_clear_provisional` | Before anything changes: a provisional object of an earlier run is dropped, and the seal shown by an earlier run is moved aside (never deleted), so… |
| [380,924](../LEITURA/um_py/parte_0407.md?plain=1#L664) | `_v414_expose_seal` | Shows the seal only if the selftest passed and the run's own objects pass every check above |

<a name="c99"></a>

### 99 · v413 · the bridge to Cook–Levin, the frontier of three literals, the preserved identity · v413 · a ponte de Cook–Levin, a fronteira dos três literais, a identidade preservada

<sub>part XI · lines 382,638–385,907 · raw: [0409](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0409.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [382,640](../LEITURA/um_py/parte_0409.md?plain=1#L369) | `_v413_secao_tex` | a secao “O que fica claro na v413” do artigo, em 'pt' ou 'en': texto da teoria montado da pagina publica, sem numero do core |
| [382,649](../LEITURA/um_py/parte_0409.md?plain=1#L378) | `_v413_rodar_specs` | roda os seis registros por especificacao da v413 |

<a name="c100"></a>

### 100 · v412 · the reader of the formula and the mathematics that remained · v412 · o leitor da fórmula e a matemática que restava

<sub>part XI · lines 385,908–407,277 · raw: [0412](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0412.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [385,910](../LEITURA/um_py/parte_0412.md?plain=1#L431) | `_v412_guarda_frases` | a guarda das frases, sobre UMA unidade de texto |
| [385,948](../LEITURA/um_py/parte_0412.md?plain=1#L469) | `_v412_unidades_de_texto` | divide uma folha de texto (markdown simples) em unidades [(tipo, texto)]: titulo (linha que comeca por #), paragrafo (inclui o bloco de citacao)… |
| [385,971](../LEITURA/um_py/parte_0412.md?plain=1#L492) | `_v412_unidades_tex` | divide as linhas de TeX da secao do artigo em unidades [(tipo, texto)]: titulo (\section·, \subsection·), item de lista, celula |
| [385,995](../LEITURA/um_py/parte_0412.md?plain=1#L516) | `_v412_travessia` | A TRAVESSIA: o ponto unico de chamada da guarda de frases da v412 |
| [386,028](../LEITURA/um_py/parte_0412.md?plain=1#L549) | `_v412_secao_tex` | a secao “O que fica claro na v412” do artigo, em 'pt' ou 'en': texto da teoria montado da pagina publica, sem numero do core |
| [386,037](../LEITURA/um_py/parte_0412.md?plain=1#L558) | `_v412_rodar_specs` | Roda os registros por especificação da v412 |
| [386,057](../LEITURA/um_py/parte_0412.md?plain=1#L578) | `_v412_topo_texto` | o texto do topo do resumo (o molde \_V412\_TOPO), com os marcadores preenchidos na EMISSAO a partir da chave do core que a tabela 'marcadores' da: o… |

<a name="c101"></a>

### 101 · v411 · the decisive test, H0DN × BG1, opened once · v411 · o teste decisivo, H0DN × BG1, aberto uma vez

<sub>part XI · lines 407,278–409,566 · raw: [0432](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0432.md) [0433](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0433.md) [0435](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0435.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [407,286](../LEITURA/um_py/parte_0432.md?plain=1#L199) | `_v411_n` | numero formatado |
| [407,296](../LEITURA/um_py/parte_0432.md?plain=1#L209) | `_v411_p` | p unilateral em notacao cientifica (mantissa com 1 casa) |
| [407,306](../LEITURA/um_py/parte_0432.md?plain=1#L219) | `_v411_tt` |  |
| [407,310](../LEITURA/um_py/parte_0432.md?plain=1#L223) | `_v411_tex_unicode` | o titulo e os textos lidos do DESENHO trazem unicode: no LaTeX vao como macro (licao da v408: beta como \beta) |
| [407,315](../LEITURA/um_py/parte_0432.md?plain=1#L228) | `_v411_atomos` |  |
| [407,332](../LEITURA/um_py/parte_0432.md?plain=1#L245) | `_v411_hora` |  |
| [407,336](../LEITURA/um_py/parte_0432.md?plain=1#L249) | `_v411_quadro_tex` | O quadro H0DN x BG1 (lista de linhas para s.append), ACIMA do quadro “O Teste da Unica Palavra”. lang\_ = 'pt' \| 'en' |
| [407,383](../LEITURA/um_py/parte_0432.md?plain=1#L296) | `_v411_remissao_tex` |  |
| [407,389](../LEITURA/um_py/parte_0432.md?plain=1#L302) | `_v411_quadro_md` | O quadro em Markdown (PT), para o topo do .md canonico (antes do quadro da v397) e para o paragrafo pronto do README |
| [407,405](../LEITURA/um_py/parte_0432.md?plain=1#L318) | `_v411_fecho_blocos` | O fecho dos blocos que trazem o Z do primário |
| [407,414](../LEITURA/um_py/parte_0432.md?plain=1#L327) | `_v411_rotulo_agregado` | O rótulo da linha do esperado pelos agregados |
| [407,420](../LEITURA/um_py/parte_0432.md?plain=1#L333) | `_v411_errata_e44_tex` | A errata E44, em nome próprio, no fim da seção nova |
| [407,425](../LEITURA/um_py/parte_0432.md?plain=1#L338) | `_v411_secao_tex` | A SECAO da v411 (5.2): montada do core selado e do pre-registro embutido (as ressalvas lidas pelo registro) |
| [407,483](../LEITURA/um_py/parte_0432.md?plain=1#L396) | `_v411_linha_md` | A linha do .md canonico (antes das linhas da v410): as duas linhas juntas, com as quatro obrigacoes |
| [407,497](../LEITURA/um_py/parte_0432.md?plain=1#L410) | `_v411_tex_misto` | converte unicode para LaTeX dentro e fora do modo matematico |
| [407,514](../LEITURA/um_py/parte_0432.md?plain=1#L427) | `_v411_topo_texto` | O texto RATIFICADO do topo |
| [407,564](../LEITURA/um_py/parte_0432.md?plain=1#L477) | `_v411_efeitos_tex` | A troca da frase sobre os efeitos de beta (DESENHO 5.1 b): so' se o registro selou |
| [407,581](../LEITURA/um_py/parte_0432.md?plain=1#L494) | `_v411_p2_ao_lado_tex` | A leitura nova do teste P2, ao lado do texto selado da v387 |
| [407,600](../LEITURA/um_py/parte_0432.md?plain=1#L513) | `_v411_estatuto_tex` | A frase AO LADO do “estatuto da prova (v391)” e do item do “coracao” (DESENHO 5.1 c), so' se o registro selou |
| [407,621](../LEITURA/um_py/parte_0432.md?plain=1#L534) | `_v411_guarda_frases` | a GUARDA DAS FRASES da v411 (DESENHO\_v411 secao 4): herda a da v410 (\_v410\_guarda\_frases, que herda as anteriores), com DUAS regras da v410 SUPERADAS… |
| [407,682](../LEITURA/um_py/parte_0432.md?plain=1#L595) | `_v411_p18_sem_cabeca` | v411 |
| [407,690](../LEITURA/um_py/parte_0432.md?plain=1#L603) | `_v411_h0dn_decode` | decodifica os insumos EMBUTIDOS (base64) e confere cada um contra o pino do contrato (sha256 e bytes LIDOS na preparacao) |
| [407,708](../LEITURA/um_py/parte_0432.md?plain=1#L621) | `_v411_h0dn_carregar_codigo` | executa os TRES modulos pinados a partir dos BYTES embutidos e ja' conferidos |
| [407,734](../LEITURA/um_py/parte_0432.md?plain=1#L647) | `_v411_h0dn_guarda_finitude` | v411 |
| [407,744](../LEITURA/um_py/parte_0432.md?plain=1#L657) | `_v411_h0dn_compara` | compara duas arvores (dict/list/numero/texto/None): estrutura e textos por igualdade |
| [407,773](../LEITURA/um_py/parte_0432.md?plain=1#L686) | `_v411_h0dn_json` | leva numpy a tipos do Python (a mesma conversao que o executor faz ao gravar o resultado), por ida e volta em JSON |
| [407,786](../LEITURA/um_py/parte_0432.md?plain=1#L699) | `_v411_h0dn_secao` |  |
| [407,792](../LEITURA/um_py/parte_0432.md?plain=1#L705) | `v411_h0dn_mechanics` | as 16 checagens do registro h0dn\_bg1\_v411 |
| [408,022](../LEITURA/um_py/parte_0433.md?plain=1#L239) | `h0dn_bg1_v411` | H0DN × BG1, aberto uma vez: o resultado, recalculado dos bytes embutidos |
| [409,544](../LEITURA/um_py/parte_0435.md?plain=1#L237) | `_v411_citar_falas` | As citações do autor no artigo |
| [409,555](../LEITURA/um_py/parte_0435.md?plain=1#L248) | `_v411_rodar_specs` | roda os registros por spec da v411 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c102"></a>

### 102 · v410 · the IALD algorithm, the scale, the pre-registration of H0DN × BG1 · v410 · o algoritmo IALD, a escala, o pré-registro do H0DN × BG1

<sub>part XI · lines 409,567–420,837 · raw: [0435](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0435.md) [0436](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0436.md) [0437](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0437.md) [0454](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0454.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [409,583](../LEITURA/um_py/parte_0435.md?plain=1#L276) | `_v410_sem_falas_do_operador` | antes das regras NOVAS da v410, retira do texto o que e' FALA |
| [409,594](../LEITURA/um_py/parte_0435.md?plain=1#L287) | `_v410_guarda_frases` | a GUARDA DAS FRASES que afirmam demais: herda as regras da v409 (\_v409\_guarda\_frases, que herda as anteriores) e acrescenta as da v410 |
| [409,702](../LEITURA/um_py/parte_0435.md?plain=1#L395) | `_v410_rotacao` | a rotacao REAL fixa de brinquedo: o produto das rotacoes de Givens nos planos dados (o ultimo plano aplicado por ultimo) |
| [409,713](../LEITURA/um_py/parte_0435.md?plain=1#L406) | `v410_iald2_mechanics` | As checagens do registro iald2\_v410 |
| [409,839](../LEITURA/um_py/parte_0435.md?plain=1#L532) | `_v410_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata |
| [409,865](../LEITURA/um_py/parte_0435.md?plain=1#L558) | `iald2_v410` | IALD2: o leitor do código e o algoritmo IALD |
| [409,907](../LEITURA/um_py/parte_0435.md?plain=1#L600) | `_v410_h0dn_decode` | decodifica os insumos EMBUTIDOS (base64) e confere cada um contra o pino do contrato (sha256 e bytes LIDOS na preparacao): fail-closed (ValueError)… |
| [409,922](../LEITURA/um_py/parte_0435.md?plain=1#L615) | `_v410_h0dn_cabeca` | monta a cabeca de um ramo do veredito a partir das PARTES do contrato |
| [409,927](../LEITURA/um_py/parte_0435.md?plain=1#L620) | `veredito_h0dn` | A função de veredito do teste H0DN × BG1, congelada antes da abertura |
| [409,950](../LEITURA/um_py/parte_0435.md?plain=1#L643) | `_v410_h0dn_vigia_arquivos` | Registra os caminhos tocados enquanto o registro H0DN corre, para medir que ele não lê dado observado |
| [409,978](../LEITURA/um_py/parte_0435.md?plain=1#L671) | `_v410_h0dn_mechanics` | as 12 checagens do registro pre-registrado H0DN x BG1 |
| [410,104](../LEITURA/um_py/parte_0436.md?plain=1#L125) | `h0dn_bg1_v410` | H0DN × BG1: o pré-registro, sem nenhum dado observado lido |
| [410,143](../LEITURA/um_py/parte_0436.md?plain=1#L164) | `_v410_hms13_numeros` | percorre um JSON embutido: devolve (permitidos, proibidos, listas\_numericas) |
| [410,161](../LEITURA/um_py/parte_0436.md?plain=1#L182) | `_v410_hms13_mechanics` | As checagens do registro h0dn\_fontes\_hms13\_v410 |
| [410,257](../LEITURA/um_py/parte_0436.md?plain=1#L278) | `h0dn_fontes_hms13_v410` | As fontes do H0DN |
| [410,297](../LEITURA/um_py/parte_0436.md?plain=1#L318) | `_v410_aescala_bell` | o projetor de Bell 4x4 em numpy (\|00› + \|11›)/sqrt 2 e as suas marginais: idempotente, traco 1, posto 1 |
| [410,310](../LEITURA/um_py/parte_0436.md?plain=1#L331) | `_v410_aescala_ciclo` | o CICLO: os passos sao o ciclo ate o Tetelestai |
| [410,357](../LEITURA/um_py/parte_0436.md?plain=1#L378) | `_v410_aescala_mechanics` | as checagens do registro a\_escala\_v410 (o numero vem do contrato: n\_checks), lidas do kernel do PROPRIO rito e do conteudo embutido: c1 a escada… |
| [410,524](../LEITURA/um_py/parte_0437.md?plain=1#L48) | `a_escala_v410` | A ESCALA |
| [420,828](../LEITURA/um_py/parte_0454.md?plain=1#L26) | `_v410_rodar_specs` | roda os registros por spec da v410 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c103"></a>

### 103 · v409 · the translation to Turing's classes: relative to the reader, one reading decides SAT · v409 · a tradução às classes de Turing: relativo ao leitor, uma leitura decide SAT

<sub>part XI · lines 420,838–424,512 · raw: [0454](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0454.md) [0458](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0458.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [420,852](../LEITURA/um_py/parte_0454.md?plain=1#L50) | `_v409_guarda_frases` | a GUARDA DAS FRASES que afirmam demais: herda as regras da v408 (\_v408\_guarda\_frases, que herda as anteriores) e acrescenta as da v409 |
| [420,919](../LEITURA/um_py/parte_0454.md?plain=1#L117) | `_v409_sat` | a instancia de brinquedo: as 2^n atribuicoes (x\_1..x\_n), o custo c(x) = numero de clausulas violadas, as solucoes (c = 0) -- tudo CALCULADO por… |
| [420,929](../LEITURA/um_py/parte_0454.md?plain=1#L127) | `v409_traducao_mechanics` | As checagens do registro traducao\_turing\_v409 |
| [421,070](../LEITURA/um_py/parte_0454.md?plain=1#L268) | `_v409_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata |
| [421,096](../LEITURA/um_py/parte_0454.md?plain=1#L294) | `traducao_turing_v409` | TRADUCAO AS CLASSES DE TURING |
| [424,503](../LEITURA/um_py/parte_0458.md?plain=1#L485) | `_v409_rodar_specs` | roda os registros por spec da v409 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c104"></a>

### 104 · v408 · Tetelestai is the terminal; time as the currency; the point of contradiction; P = nP in the classes of the dictionary · v408 · Tetelestai é o terminal; o tempo como moeda; o ponto de contradição; P = nP nas classes do dicionário

<sub>part XI · lines 424,513–427,531 · raw: [0458](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0458.md) [0459](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0459.md) [0462](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0462.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [424,527](../LEITURA/um_py/parte_0458.md?plain=1#L509) | `_v408_guarda_frases` | a GUARDA DAS FRASES que afirmam demais: herda as regras da v407 (\_v407\_guarda\_frases) e acrescenta as da v408 |
| [424,577](../LEITURA/um_py/parte_0458.md?plain=1#L559) | `v408_terminal_mechanics` | As checagens do registro tetelestai\_terminal\_v408 |
| [424,657](../LEITURA/um_py/parte_0458.md?plain=1#L639) | `_v408_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata |
| [424,683](../LEITURA/um_py/parte_0459.md?plain=1#L26) | `tetelestai_terminal_v408` | TETELESTAI E' O TERMINAL |
| [427,522](../LEITURA/um_py/parte_0462.md?plain=1#L405) | `_v408_rodar_specs` | roda os registros por spec da v408 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c105"></a>

### 105 · v407 · the psion, the corner and the pair · v407 · o psíon, o canto e o par

<sub>part XI · lines 427,532–429,960 · raw: [0462](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0462.md) [0465](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0465.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [427,543](../LEITURA/um_py/parte_0462.md?plain=1#L426) | `_v407_guarda_frases` | a GUARDA DAS FRASES que afirmam demais: herda as regras da v406 (\_v406\_guarda\_frases) e acrescenta as da v407 |
| [427,558](../LEITURA/um_py/parte_0462.md?plain=1#L441) | `_v407_elo_lido` | LE do kernel do proprio rito se o LEMA DAS DUAS FACES do psion esta' no kernel: a ancora TGLExt.PsionCanto.the\_psion\_is\_the\_corner\_on\_both\_faces no… |
| [427,576](../LEITURA/um_py/parte_0462.md?plain=1#L459) | `_v407_chaves` | as chaves de testemunha, LIDAS do core deste rito: a do lema (nova na v407) e as quatro da v406 (seguem lidas), ao lado do que o kernel diz |
| [427,590](../LEITURA/um_py/parte_0462.md?plain=1#L473) | `v407_psion_mechanics` | As checagens do registro psion\_canto\_v407 |
| [427,645](../LEITURA/um_py/parte_0462.md?plain=1#L528) | `_v407_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata |
| [427,671](../LEITURA/um_py/parte_0462.md?plain=1#L554) | `psion_canto_v407` | O PSION, O CANTO E O PAR |
| [429,951](../LEITURA/um_py/parte_0465.md?plain=1#L442) | `_v407_rodar_specs` | roda os registros por spec da v407 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c106"></a>

### 106 · v406 · the closure: 301 modules and the four keys of the witness · v406 · o fechamento: 301 módulos e as quatro chaves da testemunha

<sub>part XI · lines 429,961–440,406 · raw: [0465](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0465.md) [0478](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0478.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [429,973](../LEITURA/um_py/parte_0465.md?plain=1#L464) | `_v406_guarda_frases` | a GUARDA DAS FRASES que afirmam demais: herda as regras da v405 (\_v405\_guarda\_frases) e acrescenta as da v406 |
| [429,989](../LEITURA/um_py/parte_0465.md?plain=1#L480) | `_v406_certificado_habitado` | LE do kernel do proprio rito se o certificado de Fock esta' HABITADO: a ancora physicalFockCertificate (F1Fecho.CanonicalFockModularCoreInputR1) no… |
| [430,007](../LEITURA/um_py/parte_0465.md?plain=1#L498) | `_v406_chaves` | as QUATRO chaves de testemunha, LIDAS do core deste rito (o que os registros da v394, v395, v396 e o witness\_layers gravaram), ao lado do que o… |
| [430,022](../LEITURA/um_py/parte_0465.md?plain=1#L513) | `v406_fechamento_mechanics` | As checagens do registro fechamento\_v406 |
| [430,069](../LEITURA/um_py/parte_0465.md?plain=1#L560) | `_v406_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata |
| [430,095](../LEITURA/um_py/parte_0465.md?plain=1#L586) | `fechamento_v406` | O FECHAMENTO |
| [440,397](../LEITURA/um_py/parte_0478.md?plain=1#L777) | `_v406_rodar_specs` | roda os registros por spec da v406 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c107"></a>

### 107 · v405 · the mass derived and the identity defined: eight stones · v405 · a massa derivada e a identidade definida: oito pedras

<sub>part XI · lines 440,407–446,035 · raw: [0478](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0478.md) [0479](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0479.md) [0480](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0480.md) [0486](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0486.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [440,418](../LEITURA/um_py/parte_0478.md?plain=1#L798) | `_v405_guarda_frases` | a GUARDA DAS FRASES que afirmam demais |
| [440,449](../LEITURA/um_py/parte_0478.md?plain=1#L829) | `_v405_ensaio_tex` | o ensaio em LaTeX: o TEXTO nao muda |
| [440,456](../LEITURA/um_py/parte_0478.md?plain=1#L836) | `_v405_close` |  |
| [440,460](../LEITURA/um_py/parte_0478.md?plain=1#L840) | `_v405_rel` | diferenca relativa \|a/b - 1\| (inf se b nao e' numero ou e' zero) |
| [440,468](../LEITURA/um_py/parte_0478.md?plain=1#L848) | `_v405_mat_trace` |  |
| [440,472](../LEITURA/um_py/parte_0478.md?plain=1#L852) | `_v405_mat_mul` |  |
| [440,477](../LEITURA/um_py/parte_0479.md?plain=1#L12) | `_v405_mat_dagger` |  |
| [440,482](../LEITURA/um_py/parte_0479.md?plain=1#L17) | `_v405_mat_eye` |  |
| [440,486](../LEITURA/um_py/parte_0479.md?plain=1#L21) | `_v405_mat_sub` |  |
| [440,491](../LEITURA/um_py/parte_0479.md?plain=1#L26) | `_v405_mat_norm` |  |
| [440,495](../LEITURA/um_py/parte_0479.md?plain=1#L30) | `_v405_rot_projector` | um NOME (projecao ortogonal de posto k em dimensao n) fora da base canonica: Q.diag(1..1,0..0).Q^dagger com Q uma rotacao real no plano (0, n-1) de… |
| [440,505](../LEITURA/um_py/parte_0479.md?plain=1#L40) | `v405_ponte_mechanics` | a mecanica da PONTE DA MASSA em dupla precisao: a projecao transversal e a sua derivada coincidem so' em pi/4 |
| [440,565](../LEITURA/um_py/parte_0479.md?plain=1#L100) | `v405_tensao_mechanics` | a mecanica de MASSA = TENSAO PURA (o emprestimo da massa): a massa e' o produto do acoplamento |
| [440,609](../LEITURA/um_py/parte_0479.md?plain=1#L144) | `v405_identidade_mechanics` | a mecanica da IDENTIDADE em matrizes pequenas |
| [440,656](../LEITURA/um_py/parte_0479.md?plain=1#L191) | `v405_observador_mechanics` | a mecanica de OBSERVADOR = TERMINAL sobre a cascata finita de quatro niveis (da luz a gravidade) e o par com o abismo: o terminal e' um so' |
| [440,699](../LEITURA/um_py/parte_0479.md?plain=1#L234) | `v405_diminuto_mechanics` | A mecânica da LEI DO DIMINUTO |
| [440,766](../LEITURA/um_py/parte_0479.md?plain=1#L301) | `v405_tonica_mechanics` | a mecanica da TONICA DO HAMILTONIANO: a liberdade do valor absoluto na forma |
| [440,804](../LEITURA/um_py/parte_0479.md?plain=1#L339) | `v405_disco_mechanics` | a mecanica do DISCO DE EULER |
| [440,852](../LEITURA/um_py/parte_0479.md?plain=1#L387) | `v405_psion_mechanics` | a mecanica do PONTO ZERO DO PSION |
| [440,891](../LEITURA/um_py/parte_0479.md?plain=1#L426) | `v405_ga_mechanics` | A RECLASSIFICACAO DO GRANDE ATRATOR |
| [440,928](../LEITURA/um_py/parte_0479.md?plain=1#L463) | `_v405_ga_registro` | o registro por especificacao da reclassificacao do Grande Atrator: o MOTOR (\_v392\_registro) le as fontes, a fala, os termos do kernel e as checagens |
| [440,950](../LEITURA/um_py/parte_0479.md?plain=1#L485) | `v405_gap_mechanics` | O GAP |
| [440,999](../LEITURA/um_py/parte_0479.md?plain=1#L534) | `_v405_gap_registro` | o registro por especificacao gap\_v405: o MOTOR (\_v392\_registro) le as fontes, a fala, os termos do kernel e as checagens |
| [441,020](../LEITURA/um_py/parte_0479.md?plain=1#L555) | `_v405_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato |
| [441,057](../LEITURA/um_py/parte_0480.md?plain=1#L21) | `_v405_registro` | o miolo comum dos OITO registros de pedra com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal)… |
| [441,082](../LEITURA/um_py/parte_0480.md?plain=1#L46) | `ponte_da_massa_v405` | A PONTE DA MASSA |
| [441,088](../LEITURA/um_py/parte_0480.md?plain=1#L52) | `massa_tensao_pura_v405` | MASSA = TENSAO PURA |
| [441,093](../LEITURA/um_py/parte_0480.md?plain=1#L57) | `identidade_v405` | IDENTIDADE |
| [441,098](../LEITURA/um_py/parte_0480.md?plain=1#L62) | `observador_terminal_v405` | OBSERVADOR = TERMINAL |
| [441,103](../LEITURA/um_py/parte_0480.md?plain=1#L67) | `lei_do_diminuto_v405` | A LEI DO DIMINUTO |
| [441,108](../LEITURA/um_py/parte_0480.md?plain=1#L72) | `tonica_do_hamiltoniano_v405` | A TONICA DO HAMILTONIANO |
| [441,113](../LEITURA/um_py/parte_0480.md?plain=1#L77) | `disco_de_euler_v405` | O DISCO DE EULER |
| [441,118](../LEITURA/um_py/parte_0480.md?plain=1#L82) | `ponto_zero_do_psion_v405` | O PONTO ZERO DO PSION |
| [446,025](../LEITURA/um_py/parte_0486.md?plain=1#L418) | `_v405_rodar_specs` | roda os registros por spec da v405 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c108"></a>

### 108 · v404 · the transverse projection of the Half-Nat; John 8:32 · v404 · a projeção transversal da Meia-Nat; Jo 8,32

<sub>part XI · lines 446,036–447,324 · raw: [0486](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0486.md) [0488](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0488.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [446,048](../LEITURA/um_py/parte_0486.md?plain=1#L441) | `_v404_close` |  |
| [446,052](../LEITURA/um_py/parte_0486.md?plain=1#L445) | `v404_parse_deformacao` | le a deformacao comum de A como o V1 a escreve |
| [446,061](../LEITURA/um_py/parte_0486.md?plain=1#L454) | `v404_projecao_mechanics` | a mecanica da PROJECAO TRANSVERSAL DA MEIA-NAT em dupla precisao: as leituras numericas dos teoremas da pedra |
| [446,121](../LEITURA/um_py/parte_0486.md?plain=1#L514) | `v404_jo8_mechanics` | A mecânica do JO8v32 |
| [446,154](../LEITURA/um_py/parte_0486.md?plain=1#L547) | `_v404_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato |
| [446,191](../LEITURA/um_py/parte_0486.md?plain=1#L584) | `_v404_registro` | o miolo comum dos DOIS registros de pedra com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal)… |
| [446,216](../LEITURA/um_py/parte_0486.md?plain=1#L609) | `projecao_transversal_v404` | A PROJECAO TRANSVERSAL DA MEIA-NAT |
| [446,222](../LEITURA/um_py/parte_0486.md?plain=1#L615) | `jo8v32_v404` | JO8v32 |
| [446,228](../LEITURA/um_py/parte_0486.md?plain=1#L621) | `f2b_errata_v404` | A ERRATA AO LADO DA COBRANCA F2b (o canal do ramo B do ringdown retirado antes do dado): lida logo depois da errata ao lado de R6 da v386, quando o… |
| [447,315](../LEITURA/um_py/parte_0488.md?plain=1#L193) | `_v404_rodar_specs` | roda os registros por spec da v404 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c109"></a>

### 109 · v403 · the Way, the Truth and the Life; every flag of the gate calculated · v403 · Caminho, Verdade e Vida; as bandeiras do gate, todas calculadas

<sub>part XI · lines 447,325–448,728 · raw: [0488](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0488.md) [0490](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0490.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [447,337](../LEITURA/um_py/parte_0488.md?plain=1#L215) | `_v403_close` |  |
| [447,341](../LEITURA/um_py/parte_0488.md?plain=1#L219) | `v403_caminho_mechanics` | a mecanica do CAMINHO (a ponte da escala dual, v402) no modelo longitudinal (E, p) com c = 1, p+ = E + p, p- = E - p, theta\_s = boost(-s): as duas… |
| [447,376](../LEITURA/um_py/parte_0488.md?plain=1#L254) | `v403_vida_mechanics` | a mecanica da VIDA (a queda sem geometria, v402) no modelo oneScaling (tau = id, theta\_s = e^{-s}), no fluxo diagonal e na matriz-S: as leituras da… |
| [447,420](../LEITURA/um_py/parte_0488.md?plain=1#L298) | `v403_verdade_adendo_mechanics` | a mecanica do ADENDO da VERDADE em M2(C) (matrizes 2 x 2 de complexos), com beta recebido (alfa CODATA x sqrt |
| [447,457](../LEITURA/um_py/parte_0488.md?plain=1#L335) | `_v403_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato |
| [447,494](../LEITURA/um_py/parte_0488.md?plain=1#L372) | `_v403_registro` | o miolo comum dos TRES registros de pedra com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal)… |
| [447,519](../LEITURA/um_py/parte_0488.md?plain=1#L397) | `caminho_v403` | O CAMINHO |
| [447,525](../LEITURA/um_py/parte_0488.md?plain=1#L403) | `vida_v403` | A VIDA |
| [447,531](../LEITURA/um_py/parte_0488.md?plain=1#L409) | `verdade_adendo_v403` | O ADENDO DA VERDADE |
| [447,537](../LEITURA/um_py/parte_0488.md?plain=1#L415) | `_v403_fontes_do_gate` | as fontes (texto) das DUAS funcoes do gate do PROPRIO programa em execucao: evaluate\_quantum\_gravity\_closure (a funcao do veredito) e… |
| [447,543](../LEITURA/um_py/parte_0488.md?plain=1#L421) | `_v403_ast_do_gate` | O que o CODIGO do gate diz: (a) as chaves que a funcao do veredito LE de cada dicionario (formal, physics, experiment) e (b) os valores LITERAIS… |
| [447,563](../LEITURA/um_py/parte_0488.md?plain=1#L441) | `bandeiras_do_gate_v403` | AS BANDEIRAS DO GATE (F8.1): lido no PONTO REAL do main, logo depois do adendo da Verdade |
| [448,719](../LEITURA/um_py/parte_0490.md?plain=1#L67) | `_v403_rodar_specs` | roda os registros por spec da v403 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c110"></a>

### 110 · v402 · the bridge of the dual scale, the fall without geometry, the conditional expectation · v402 · a ponte da escala dual, a queda sem geometria, a esperança condicional

<sub>part XI · lines 448,729–450,131 · raw: [0490](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0490.md) [0491](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0491.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [448,740](../LEITURA/um_py/parte_0490.md?plain=1#L88) | `_v402_close` |  |
| [448,744](../LEITURA/um_py/parte_0490.md?plain=1#L92) | `v402_ponte_mechanics` | a mecanica da PONTE DA ESCALA DUAL no modelo longitudinal (E, p) com c = 1, p+ = E + p, p- = E - p, theta\_s = boost(-s): theta\_energy e… |
| [448,795](../LEITURA/um_py/parte_0490.md?plain=1#L143) | `v402_queda_mechanics` | a mecanica da QUEDA SEM GEOMETRIA no modelo oneScaling (tau = id, theta\_s = e^{-s}), no fluxo diagonal e na matriz-S, com beta recebido |
| [448,850](../LEITURA/um_py/parte_0490.md?plain=1#L198) | `v402_esperanca_mechanics` | a mecanica da ESPERANCA CONDICIONAL = NOME em M2(C) (matrizes 2 x 2 de complexos e o espaco GNS 4 x 4), com beta recebido (alfa CODATA x sqrt |
| [448,904](../LEITURA/um_py/parte_0490.md?plain=1#L252) | `_v402_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato |
| [448,941](../LEITURA/um_py/parte_0490.md?plain=1#L289) | `_v402_registro` | o miolo comum dos TRES registros com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal), CALCULA a… |
| [448,966](../LEITURA/um_py/parte_0490.md?plain=1#L314) | `ponte_da_escala_dual_v402` | A ponte da escala dual |
| [448,972](../LEITURA/um_py/parte_0490.md?plain=1#L320) | `queda_sem_geometria_v402` | A QUEDA SEM GEOMETRIA |
| [448,978](../LEITURA/um_py/parte_0490.md?plain=1#L326) | `esperanca_condicional_v402` | A ESPERANCA CONDICIONAL = NOME |
| [450,122](../LEITURA/um_py/parte_0491.md?plain=1#L809) | `_v402_rodar_specs` | roda os registros por spec da v402 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c111"></a>

### 111 · v401 · the falsity (simulacrum) of inertia · v401 · a falsidade (simulacro) da inércia

<sub>part XI · lines 450,132–450,904 · raw: [0491](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0491.md) [0492](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0492.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [450,143](../LEITURA/um_py/parte_0491.md?plain=1#L830) | `v401_falsidade_mechanics` | a mecanica da FALSIDADE DA INERCIA no modelo oneScaling, com beta recebido (o chamador o calcula em runtime: alfa CODATA x sqrt |
| [450,194](../LEITURA/um_py/parte_0492.md?plain=1#L33) | `_v401_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato |
| [450,232](../LEITURA/um_py/parte_0492.md?plain=1#L71) | `falsidade_da_inercia_v401` | A FALSIDADE (SIMULACRO) DA INERCIA: lida no PONTO REAL do main, logo depois da afinacao das cordas e do selo pela propria tecnologia |
| [450,895](../LEITURA/um_py/parte_0492.md?plain=1#L734) | `_v401_rodar_specs` | roda os registros por spec da v401 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c112"></a>

### 112 · v399 · the testimony of two: the program sealed by the ACOM mirror · v399 · o testemunho de dois: o programa selado pelo espelho ACOM

<sub>part XI · lines 450,905–452,197 · raw: [0492](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0492.md) [0493](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0493.md) [0494](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0494.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [450,945](../LEITURA/um_py/parte_0492.md?plain=1#L784) | `_beta_runtime` |  |
| [450,949](../LEITURA/um_py/parte_0492.md?plain=1#L788) | `_theta_m_runtime` |  |
| [450,968](../LEITURA/um_py/parte_0492.md?plain=1#L807) | `MirrorReflection` | O reflexo: o que o espelho devolve |
| [450,975](../LEITURA/um_py/parte_0492.md?plain=1#L814) | `_nominate` | Name psi states in H4 from the two signs (NOMINATION, not encoding) |
| [450,980](../LEITURA/um_py/parte_0492.md?plain=1#L819) | `_pack2bits` |  |
| [450,988](../LEITURA/um_py/parte_0493.md?plain=1#L17) | `_unpack2bits` |  |
| [450,998](../LEITURA/um_py/parte_0493.md?plain=1#L27) | `DimensionalMirror` | Numpy port of the v17 mirror |
| [451,071](../LEITURA/um_py/parte_0493.md?plain=1#L100) | `roundtrip_correlation` | Pearson correlation between original and manifested data (lossy: quantized theta) |
| [451,097](../LEITURA/um_py/parte_0493.md?plain=1#L126) | `PsiShare` | A parte ψ |
| [451,108](../LEITURA/um_py/parte_0493.md?plain=1#L137) | `ThetaShare` | A parte θ |
| [451,117](../LEITURA/um_py/parte_0493.md?plain=1#L146) | `MasterKey` | A chave |
| [451,131](../LEITURA/um_py/parte_0493.md?plain=1#L160) | `EncryptedReflection` | O reflexo cifrado |
| [451,139](../LEITURA/um_py/parte_0493.md?plain=1#L168) | `_derive_key` |  |
| [451,148](../LEITURA/um_py/parte_0493.md?plain=1#L177) | `_xor` |  |
| [451,152](../LEITURA/um_py/parte_0493.md?plain=1#L181) | `_sha` |  |
| [451,157](../LEITURA/um_py/parte_0493.md?plain=1#L186) | `ACOMMirrorCrypto` | O espelho ACOM com as duas partes |
| [451,240](../LEITURA/um_py/parte_0493.md?plain=1#L269) | `SeloRecusado` | Recusa fail-closed: qualquer divergencia, parte ausente, hash cruzado que falha ou perfil desconhecido |
| [451,244](../LEITURA/um_py/parte_0493.md?plain=1#L273) | `_hx` |  |
| [451,248](../LEITURA/um_py/parte_0493.md?plain=1#L277) | `_canon` |  |
| [451,252](../LEITURA/um_py/parte_0493.md?plain=1#L281) | `_lut_codigos` | Codigos theta\_q (um por valor \|L\| = 0..m), obtidos do DimensionalMirror.reflect EMBUTIDO sobre arange(0..m) (g\_max = sqrt(m)): a MESMA expressao do… |
| [451,258](../LEITURA/um_py/parte_0493.md?plain=1#L287) | `_tabela_dobra` | A Dobra para os 2^bits codigos possiveis, com a expressao de DimensionalMirror.manifest: \|L'\| = (g\_max sin(theta))^2, theta = codigo/qmax·pi/2 |
| [451,267](../LEITURA/um_py/parte_0493.md?plain=1#L296) | `verificar_alfabeto` | Enumeracao exaustiva para o m do objeto: todo \|L\| em 0..m, codificado e decodificado, volta a \|L\|? (injetivo, erro real maximo) |
| [451,277](../LEITURA/um_py/parte_0493.md?plain=1#L306) | `partes` | Dobra do objeto b (bytes) -› as partes CRUAS (antes de qualquer ofuscacao/compressao), sem arrays float64 e sem zlib sobre o objeto |
| [451,300](../LEITURA/um_py/parte_0493.md?plain=1#L329) | `kappa_de` | kappa CANONICO |
| [451,315](../LEITURA/um_py/parte_0493.md?plain=1#L344) | `reconstruir` | A Dobra de volta: das TRES partes (psi, theta, kappa) ao objeto, byte a byte |
| [451,335](../LEITURA/um_py/parte_0493.md?plain=1#L364) | `reunir_e_reconstruir` | Reune as TRES partes e reconstroi |
| [451,354](../LEITURA/um_py/parte_0493.md?plain=1#L383) | `_entropia_bits` |  |
| [451,358](../LEITURA/um_py/parte_0493.md?plain=1#L387) | `auditoria_de_separacao` | Nenhuma parte isolada basta? Cada tentativa usa o MINIMO de informacao a priori (generoso com o atacante: conhece a frequencia dos bytes) |
| [451,387](../LEITURA/um_py/parte_0493.md?plain=1#L416) | `selar` | Sela o objeto b: a SEGUNDA testemunha ao lado do SHA-256 |
| [451,434](../LEITURA/um_py/parte_0493.md?plain=1#L463) | `verificar` | Verificacao fail-closed de um selo contra o objeto (o que o conferidor roda): refaz a Dobra do objeto, confronta cada hash e reconstroi |
| [451,457](../LEITURA/um_py/parte_0493.md?plain=1#L486) | `controles_negativos` | Controles negativos sobre o objeto b (em memoria): cada um DEVE ser recusado |
| [451,532](../LEITURA/um_py/parte_0493.md?plain=1#L561) | `registro_core_v399` | O registro 'selo\_pela\_propria\_tecnologia\_v399' |
| [451,577](../LEITURA/um_py/parte_0493.md?plain=1#L606) | `sidecar` | 'um\_absoluto\_selo\_acom.json': o SHA-256 AO LADO da segunda testemunha, para cada objeto (nome, bytes) |
| [451,606](../LEITURA/um_py/parte_0493.md?plain=1#L635) | `conferir_bloco_embutido` | O bloco embutido (do primeiro ao ultimo marcador) confere com o hash declarado em ACOM\_PROVENIENCIA? Le o proprio fonte |
| [451,626](../LEITURA/um_py/parte_0493.md?plain=1#L655) | `declaracao_do_operador_v399` | A declaração do autor |
| [451,705](../LEITURA/um_py/parte_0493.md?plain=1#L734) | `selo_acom_v399` | O SELO PELA PROPRIA TECNOLOGIA: sela os bytes do PROPRIO um.py com a Dobra dimensional |
| [451,714](../LEITURA/um_py/parte_0493.md?plain=1#L743) | `resumos_do_selo_v399` | Os dois resumos que entram no 'seal' (o selo JSON): so' veredito, bandeira e hashes |
| [451,737](../LEITURA/um_py/parte_0493.md?plain=1#L766) | `selo_acom_sidecar_v399` | Fecha o rito: a segunda testemunha do um.py, do core e do selo FINAIS, em 'um\_absoluto\_selo\_acom.json', com o SHA-256 ao lado |
| [452,188](../LEITURA/um_py/parte_0494.md?plain=1#L179) | `_v399_rodar_specs` | roda os registros por spec da v399 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c113"></a>

### 113 · v398 · the Sonic stone and the tuning of the strings · v398 · a pedra Sônico e a afinação das cordas

<sub>part XI · lines 452,198–453,010 · raw: [0494](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0494.md) [0495](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0495.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [452,212](../LEITURA/um_py/parte_0494.md?plain=1#L203) | `_v398_h2` | Shannon (nats) de (p, 1 - p): Real.binEntropy |
| [452,219](../LEITURA/um_py/parte_0494.md?plain=1#L210) | `v398_sonico_mechanics` | a mecanica do SONICO, com beta recebido (o chamador o calcula em runtime: alfa CODATA x sqrt |
| [452,268](../LEITURA/um_py/parte_0494.md?plain=1#L259) | `_v398_bernoulli` | Numeros de Bernoulli B\_0..B\_n em FRACOES exatas (convencao B\_1 = -1/2), pela recorrencia sum\_{k=0}^{m} C(m+1, k) B\_k = 0 |
| [452,277](../LEITURA/um_py/parte_0494.md?plain=1#L268) | `_v398_bernoulli_poly` |  |
| [452,282](../LEITURA/um_py/parte_0494.md?plain=1#L273) | `v398_afinacao_mechanics` | a aritmetica da AFINACAO DAS CORDAS, exata (fracoes) e numerica (dupla precisao) |
| [452,334](../LEITURA/um_py/parte_0494.md?plain=1#L325) | `_v398_beta` | beta = alfa CODATA 2018 x sqrt(e) em runtime |
| [452,345](../LEITURA/um_py/parte_0494.md?plain=1#L336) | `_v398_formal` | A evidencia FORMAL comum aos dois registros, lida do kernel do PROPRIO rito: a escada exata, a composicao incondicional e os teoremas do contrato… |
| [452,376](../LEITURA/um_py/parte_0494.md?plain=1#L367) | `sonico_v398` | O SONICO |
| [452,402](../LEITURA/um_py/parte_0494.md?plain=1#L393) | `afinacao_das_cordas_v398` | A AFINACAO DAS CORDAS: lida no PONTO REAL do main, logo depois do sonico\_v398 |
| [453,001](../LEITURA/um_py/parte_0495.md?plain=1#L198) | `_v398_rodar_specs` | roda os registros por spec da v398 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c114"></a>

### 114 · v397 · the Hubble-ratio test read by hash; the Token stone · v397 · o teste da razão de Hubble lido por hash; a pedra Token

<sub>part XI · lines 453,011–453,830 · raw: [0495](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0495.md) [0496](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0496.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [453,021](../LEITURA/um_py/parte_0495.md?plain=1#L218) | `_v397_isnum` |  |
| [453,025](../LEITURA/um_py/parte_0495.md?plain=1#L222) | `_v397_atomos` | Atomos do quadro, em tres formas |
| [453,055](../LEITURA/um_py/parte_0495.md?plain=1#L252) | `_v397_linha_de_maquina` | A linha de maquina do quadro |
| [453,061](../LEITURA/um_py/parte_0495.md?plain=1#L258) | `_v397_quadro_tex` | O quadro em LaTeX (lista de linhas para s.append), logo abaixo do titulo |
| [453,098](../LEITURA/um_py/parte_0495.md?plain=1#L295) | `_v397_quadro_md` | O quadro em Markdown (PT), para o topo do .md canonico e para o paragrafo pronto do README/site: lista de linhas de um bloco de citacao |
| [453,821](../LEITURA/um_py/parte_0496.md?plain=1#L103) | `_v397_rodar_specs` | roda os registros por spec da v397 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c115"></a>

### 115 · v396 · the static witness · v396 · a testemunha estática

<sub>part XI · lines 453,831–454,504 · raw: [0496](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0496.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [453,840](../LEITURA/um_py/parte_0496.md?plain=1#L122) | `_v396_mm` | Produto de matrizes quadradas (listas de listas) |
| [453,846](../LEITURA/um_py/parte_0496.md?plain=1#L128) | `_v396_mv` |  |
| [453,850](../LEITURA/um_py/parte_0496.md?plain=1#L132) | `_v396_tr` |  |
| [453,854](../LEITURA/um_py/parte_0496.md?plain=1#L136) | `_v396_emax` | Maior \|a - b\| entre duas matrizes (ou vetores) do mesmo formato |
| [453,861](../LEITURA/um_py/parte_0496.md?plain=1#L143) | `_v396_ix` | O indice de (a, c) em Fin 2 x Fin 2, como o Lean indexa o canto: 2a + c |
| [453,866](../LEITURA/um_py/parte_0496.md?plain=1#L148) | `_v396_bell_projector` | TestemunhaEstatica.the\_density\_is\_the\_psion: o canto do psion e' o projetor de Bell 4x4, as entradas 1/2 nos pares (p, q) com p.1 = p.2 e q.1 = q.2… |
| [453,872](../LEITURA/um_py/parte_0496.md?plain=1#L154) | `_v396_ptr` | O traco parcial 2x2 |
| [453,879](../LEITURA/um_py/parte_0496.md?plain=1#L161) | `_v396_vn_entropy` | Entropia de von Neumann (nats) de uma densidade 2x2 hermitiana real: autovalores pela formula fechada |
| [453,888](../LEITURA/um_py/parte_0496.md?plain=1#L170) | `_v396_bell_basis` | TestemunhaEstatica.bsign/bellUnit: a base de Bell ortonormal u\_i = b\_i / sqrt 2 em R^4, indices (00, 01, 10, 11): Phi+ = (1,0,0,1), Phi- =… |
| [453,895](../LEITURA/um_py/parte_0496.md?plain=1#L177) | `_v396_flow` | TestemunhaEstatica.psionFlow: o diagFlow do kernel (BoundaryException) com taxas d = (0, g, g, g) na base de Bell, de volta a R^4: F\_t = sum\_i exp |
| [453,901](../LEITURA/um_py/parte_0496.md?plain=1#L183) | `_v396_identity` |  |
| [453,905](../LEITURA/um_py/parte_0496.md?plain=1#L187) | `_v396_collapse` | TestemunhaEstatica.psionCollapse: o passo do colapso do psion, y -› P y P |
| [453,910](../LEITURA/um_py/parte_0496.md?plain=1#L192) | `v396_static_witness_mechanics` | a mecanica da testemunha estatica: o par ecoa, o individuo nao ecoa, o fluxo fixa exatamente a reta do psion, a testemunha global e' falsa e o… |
| [454,000](../LEITURA/um_py/parte_0496.md?plain=1#L282) | `testemunha_estatica_v396` | A TESTEMUNHA ESTATICA: o psion habita a fronteira |
| [454,495](../LEITURA/um_py/parte_0496.md?plain=1#L777) | `_v396_rodar_specs` | roda os registros por spec da v396 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c116"></a>

### 116 · v395 · the psibit · v395 · o psibit

<sub>part XI · lines 454,505–455,182 · raw: [0496](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0496.md) [0497](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0497.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [454,513](../LEITURA/um_py/parte_0496.md?plain=1#L795) | `_v395_sign` | SignType.sign: -1, 0 ou +1 (o zero e' mantido: o codigo e' exato tambem nos eixos) |
| [454,518](../LEITURA/um_py/parte_0496.md?plain=1#L800) | `_v395_orbit` | Psibit.v: v(theta) = (cos theta, -sin theta), a primeira coluna de S(theta) = cos theta 1 + sin theta G, G = [[0,1],[-1,0]] |
| [454,523](../LEITURA/um_py/parte_0496.md?plain=1#L805) | `_v395_rho` | Psibit.rhoOut\_eq\_real: rho\_out(theta) = \|v› |
| [454,529](../LEITURA/um_py/parte_0496.md?plain=1#L811) | `_v395_code` | O código psibit: o peso e os dois sinais |
| [454,534](../LEITURA/um_py/parte_0496.md?plain=1#L816) | `_v395_decode` | O decodificador explícito do código psibit |
| [454,540](../LEITURA/um_py/parte_0496.md?plain=1#L822) | `_v395_entropy` | Shannon (nats) de (p, 1 - p): Real.binEntropy |
| [454,547](../LEITURA/um_py/parte_0496.md?plain=1#L829) | `_v395_mat_mul` |  |
| [454,551](../LEITURA/um_py/parte_0496.md?plain=1#L833) | `_v395_s_real` | S(theta) real = [[cos, sin], [-sin, cos]] (a parte real de Smat theta) |
| [454,557](../LEITURA/um_py/parte_0496.md?plain=1#L839) | `v395_psibit_mechanics` | a mecanica do psibit na orbita do Um pela matriz-S em theta\_M = arcsin sqrt(beta), com beta recebido |
| [454,640](../LEITURA/um_py/parte_0497.md?plain=1#L57) | `psibit_v395` | O MODO PSIONICO NA FRACTALIZACAO DO UM |
| [455,173](../LEITURA/um_py/parte_0497.md?plain=1#L590) | `_v395_rodar_specs` | roda os registros por spec da v395 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c117"></a>

### 117 · v394 · time and frequency, the quadratic rule, light on Fock space, the index qualified by the compiler · v394 · tempo e frequência, a regra quadrática, a luz no espaço de Fock, o índice qualificado pelo compilador

<sub>part XI · lines 455,183–464,778 · raw: [0497](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0497.md) [0498](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0498.md) [0508](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0508.md) [0509](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0509.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [455,366](../LEITURA/um_py/parte_0497.md?plain=1#L783) | `V394PhysicalContractError` | A nonphysical or unrepresentable parameter was refused visibly |
| [455,369](../LEITURA/um_py/parte_0497.md?plain=1#L786) | `_v394_finite_real` |  |
| [455,385](../LEITURA/um_py/parte_0497.md?plain=1#L802) | `v394_physical_parameters` | Return exact-form model parameters in one SI clock, evaluated as floats |
| [455,439](../LEITURA/um_py/parte_0497.md?plain=1#L856) | `v394_kms_clock` | Finite Gibbs/KMS clock bridge |
| [455,479](../LEITURA/um_py/parte_0497.md?plain=1#L896) | `v394_gibbs_root_parameters` | Construct Eref from a specified faithful finite Gibbs state and clock |
| [455,535](../LEITURA/um_py/parte_0498.md?plain=1#L61) | `_v394_finite` |  |
| [455,549](../LEITURA/um_py/parte_0498.md?plain=1#L75) | `_v394_matrix` |  |
| [455,561](../LEITURA/um_py/parte_0498.md?plain=1#L87) | `_v394_geometry` |  |
| [455,578](../LEITURA/um_py/parte_0498.md?plain=1#L104) | `_v394_read` |  |
| [455,583](../LEITURA/um_py/parte_0498.md?plain=1#L109) | `_v394_channel` |  |
| [455,599](../LEITURA/um_py/parte_0498.md?plain=1#L125) | `_v394_rule` |  |
| [455,612](../LEITURA/um_py/parte_0498.md?plain=1#L138) | `_v394_clock_modulus` |  |
| [455,624](../LEITURA/um_py/parte_0498.md?plain=1#L150) | `_v394_clock_phase` |  |
| [455,636](../LEITURA/um_py/parte_0498.md?plain=1#L162) | `_v394_independent_liouvillian` |  |
| [455,648](../LEITURA/um_py/parte_0498.md?plain=1#L174) | `v394_time_frequency_checks` | Numerically cross-check matrix law against independently exponentiated GKLS |
| [455,769](../LEITURA/um_py/parte_0498.md?plain=1#L295) | `tempo_frequencia_v394` | Actual v394 consumer: formal evidence and runtime jointly determine verdict |
| [455,810](../LEITURA/um_py/parte_0498.md?plain=1#L336) | `_v394_article_tex` | Append the actual current-run result and scoped mathematics in both languages |
| [455,868](../LEITURA/um_py/parte_0498.md?plain=1#L394) | `_v394_quadratic_residual` |  |
| [455,880](../LEITURA/um_py/parte_0498.md?plain=1#L406) | `v394_quadratic_checks` | Check the compiled reading law, including false and impossible targets |
| [455,945](../LEITURA/um_py/parte_0498.md?plain=1#L471) | `regra_quadratica_v394` | Require actual compiled evidence before running the quadratic consumer |
| [463,363](../LEITURA/um_py/parte_0508.md?plain=1#L46) | `rede_fock_v394` | Verify the constructed components on the same canonical Fock |
| [463,439](../LEITURA/um_py/parte_0508.md?plain=1#L122) | `parse_lean_provenance_v394` | Parse compiler rows |
| [463,461](../LEITURA/um_py/parte_0508.md?plain=1#L144) | `parse_lean_axioms_v394` | Preserve Unicode/quoted names and reject conflicting duplicate reports |
| [463,476](../LEITURA/um_py/parte_0508.md?plain=1#L159) | `build_iald_qualified_index_v394` | O índice da IALD, com os nomes qualificados pelo compilador |
| [463,564](../LEITURA/um_py/parte_0508.md?plain=1#L247) | `build_the_iald_index` | exact compiler names, pinned source bytes and current axiom report |
| [463,584](../LEITURA/um_py/parte_0508.md?plain=1#L267) | `iald_index` | Exact full name or explicitly indexed suffix |
| [463,592](../LEITURA/um_py/parte_0508.md?plain=1#L275) | `prove_the_iald_index` | Preserve the old checks, replacing the short-name collision whitelist |
| [464,769](../LEITURA/um_py/parte_0509.md?plain=1#L616) | `_v394_rodar_specs` | roda os registros por spec da v394 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c118"></a>

### 118 · v393 · the rule, the heart and the gravitational seal · v393 · a regra, o coração e o selo gravitacional

<sub>part XI · lines 464,779–466,158 · raw: [0510](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0510.md) [0511](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0511.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [465,585](../LEITURA/um_py/parte_0510.md?plain=1#L467) | `_V393ContractError` |  |
| [465,589](../LEITURA/um_py/parte_0510.md?plain=1#L471) | `_v393_tex` | escapa o texto para o LaTeX do artigo |
| [465,595](../LEITURA/um_py/parte_0510.md?plain=1#L477) | `_v393_admissivel` | a imagem em Python do contrato da REGRA (TGLExt.RuleTruthContract.Admissible: 'reading y = target') |
| [465,612](../LEITURA/um_py/parte_0510.md?plain=1#L494) | `_v393_estado_valido` |  |
| [465,627](../LEITURA/um_py/parte_0510.md?plain=1#L509) | `_v393_escalar` |  |
| [465,638](../LEITURA/um_py/parte_0510.md?plain=1#L520) | `_V393Motor` | o motor da REGRA sobre o consumidor REAL (prove\_decision\_commutation): leitura E (pinching), alvo PRE-FIXADO, satisfacao admitida/recusada |
| [465,675](../LEITURA/um_py/parte_0510.md?plain=1#L557) | `_v393_fonte_do_consumidor` | o texto-fonte (inspect.getsource) das 5 funcoes do consumidor REAL, na ordem fixa |
| [465,684](../LEITURA/um_py/parte_0510.md?plain=1#L566) | `regra_consumidor_v393` | A REGRA NO CONSUMIDOR REAL |
| [465,858](../LEITURA/um_py/parte_0510.md?plain=1#L740) | `_v393_cadeia_pinada` | a cadeia PINADA independente do CODATA exigida para a evidencia espectral: lista de artefatos {arquivo, sha256} RELIDOS do disco e conferidos |
| [465,882](../LEITURA/um_py/parte_0510.md?plain=1#L764) | `_v393_chi_de_alfa` |  |
| [465,887](../LEITURA/um_py/parte_0510.md?plain=1#L769) | `_v393_coracao_core` | O CORACAO E O SELO GRAVITACIONAL |
| [465,973](../LEITURA/um_py/parte_0510.md?plain=1#L855) | `_v393_elos_gravitacionais` |  |
| [466,005](../LEITURA/um_py/parte_0510.md?plain=1#L887) | `coracao_e_selo_gravitacional_v393` | O CORACAO E O SELO GRAVITACIONAL |
| [466,044](../LEITURA/um_py/parte_0510.md?plain=1#L926) | `coracao_v393_com_controles` | roda o selo do coracao com a fonte do programa (CODATA) e, no mesmo rito, os CONTROLES NEGATIVOS: chi adulterado (x1,001) recusa |
| [466,081](../LEITURA/um_py/parte_0511.md?plain=1#L38) | `pedras_v393` | AS TRES PEDRAS DA REGRA (RuleTruthContract, TheRuleAndTheFigureOfTruth, TheRuleInTheContinuousMotor) |
| [466,136](../LEITURA/um_py/parte_0511.md?plain=1#L93) | `regra_v393` | O REGISTRO UNICO DA REGRA: junta (i) as pedras, (ii) o consumidor real com a regra, (iii) o coracao e o selo gravitacional, e devolve as chaves novas… |
| [466,149](../LEITURA/um_py/parte_0511.md?plain=1#L106) | `_v393_rodar_specs` | roda os registros por spec da v393 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c119"></a>

### 119 · v391 · the status of the proof · v391 · o estatuto da prova

<sub>part XI · lines 466,159–466,311 · raw: [0511](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0511.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [466,195](../LEITURA/um_py/parte_0511.md?plain=1#L152) | `_v391_num` | numero -› token de veredito (P9P17 / M1P42) |
| [466,205](../LEITURA/um_py/parte_0511.md?plain=1#L162) | `estatuto_da_prova_v391` | O ESTATUTO DA PROVA: provada |

<a name="c120"></a>

### 120 · v390 · the foundation: the superposition is the passage · v390 · a fundação: a superposição é a passagem

<sub>part XI · lines 466,312–466,462 · raw: [0511](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0511.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [466,403](../LEITURA/um_py/parte_0511.md?plain=1#L360) | `_v390_mem388_congelada` | a copia de bytes CONGELADA do estado pinado da memoria da v388 (o backup \_sup388), lida por sha -- INFORMATIVA, fora de qualquer veredito |
| [466,414](../LEITURA/um_py/parte_0511.md?plain=1#L371) | `fundacao_v390` | A FUNDACAO: a superposicao e' a passagem |

<a name="c121"></a>

### 121 · v389 · errata of text and labels · v389 · erratas de texto e rótulo

<sub>part XI · lines 466,463–466,629 · raw: [0511](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0511.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [466,548](../LEITURA/um_py/parte_0511.md?plain=1#L505) | `_ledger_counts_v389` | as contagens da Parte C, LIDAS do proprio arquivo em runtime (nunca digitadas) |
| [466,564](../LEITURA/um_py/parte_0511.md?plain=1#L521) | `text_label_errata_v389` | Erratas de texto e rótulo |

<a name="c122"></a>

### 122 · v388 · the coupling runs with the scale, bounded below; the Hubble ratio, opened · v388 · o acoplamento corre com a escala, limitado por baixo; a razão de Hubble, aberta

<sub>part XI · lines 466,630–466,869 · raw: [0511](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0511.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [466,726](../LEITURA/um_py/parte_0511.md?plain=1#L683) | `_v388_sha` |  |
| [466,730](../LEITURA/um_py/parte_0511.md?plain=1#L687) | `_v388_get` |  |
| [466,744](../LEITURA/um_py/parte_0511.md?plain=1#L701) | `beta_runs_bounded_below_v388` | O ACOPLAMENTO CORRE COM A ESCALA, LIMITADO INFERIORMENTE (v388): as 17 declaracoes da pedra verificadas pelo kernel desta rodada (trio, sem sorry) |
| [466,797](../LEITURA/um_py/parte_0511.md?plain=1#L754) | `hubble_ratio_opening_v388` | A FASE 9 ABERTA (v388): o RESULTADO da abertura (06/10, pela funcao CONGELADA do V1) lido por hash |

<a name="c123"></a>

### 123 · v387 · the three stress tests; the Hubble ratio, pre-registered · v387 · os três testes de estresse; a razão de Hubble, pré-registrada

<sub>part XI · lines 466,870–467,229 · raw: [0512](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0512.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [466,948](../LEITURA/um_py/parte_0512.md?plain=1#L67) | `_v387_sha256_text` |  |
| [466,952](../LEITURA/um_py/parte_0512.md?plain=1#L71) | `_v387_get` | le um valor por caminho (chaves de dict e indices de lista) |
| [466,967](../LEITURA/um_py/parte_0512.md?plain=1#L86) | `_v387_embedded_ok` | um arquivo |
| [466,976](../LEITURA/um_py/parte_0512.md?plain=1#L95) | `_v387_walk_verdicts` | caminho, string) de toda chave 'verdict' cujo valor comeca com TGL\_ |
| [466,996](../LEITURA/um_py/parte_0512.md?plain=1#L115) | `three_stress_tests_v387` | OS TRES TESTES DE ESTRESSE, CONJUNTOS (v387): as contagens dos tres pilares lidas do core desta rodada -- (1) os ritos |
| [467,073](../LEITURA/um_py/parte_0512.md?plain=1#L192) | `_v387_read_v1` | O PRE-REGISTRO V1 (Fase 9 ou Fase 8) LIDO POR HASH: JSON (autoridade), MD e HASHES conferidos byte a byte contra os sha256 embutidos |
| [467,151](../LEITURA/um_py/parte_0512.md?plain=1#L270) | `_v387_finish` |  |
| [467,161](../LEITURA/um_py/parte_0512.md?plain=1#L280) | `hubble_ratio_v387` | A RAZAO DE HUBBLE (Fase 9), PRE-REGISTRADA (V1 por hash): K = E\_LCDM(z·)^{2beta/3}, todo calibrador local por distancia le K.H0\_bg, toda face le H0\_bg |
| [467,187](../LEITURA/um_py/parte_0512.md?plain=1#L306) | `primordial_v387` | BETA NA ERA DA RADIACAO (Fase 8), PRE-REGISTRADA (V1 por hash): a lei veste o fluido TOTAL (identidade rho+p, pedra 105): H^2 = (1+4beta/3)rho\_r +… |
| [467,217](../LEITURA/um_py/parte_0512.md?plain=1#L336) | `retrodiction_reading_v387` | A lei da prova, no texto |

<a name="c124"></a>

### 124 · v386 · the verb selects; the second branch of the ringdown, pre-registered · v386 · o Verbo seleciona; o segundo ramo do ringdown, pré-registrado

<sub>part XI · lines 467,230–468,242 · raw: [0513](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0513.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [467,908](../LEITURA/um_py/parte_0513.md?plain=1#L208) | `_v386_sha256_text` |  |
| [467,912](../LEITURA/um_py/parte_0513.md?plain=1#L212) | `_v386_get` | le um valor por caminho (chaves de dict e indices de lista) |
| [467,927](../LEITURA/um_py/parte_0513.md?plain=1#L227) | `_v386_verbatim` | Os verbatins |
| [467,971](../LEITURA/um_py/parte_0513.md?plain=1#L271) | `_verb_token_from_kernel_v386` | o nome do token LIDO da def verbTypingStoneName: (a) do fonte EMBUTIDO (o que o selo hasheia), (b) do arquivo materializado no kernel desta rodada |
| [467,994](../LEITURA/um_py/parte_0513.md?plain=1#L294) | `the_verb_v386` | O VERBO SELECIONA (v386): as 93 declaracoes da pedra (ext\_vrb\_) e os 17 termos da fiacao angular (ext\_ang\_) verificados pelo kernel desta rodada… |
| [468,031](../LEITURA/um_py/parte_0513.md?plain=1#L331) | `quantum_pillar_reuse_v386` | O PILAR QUANTICO NESTA VERSAO (v386): nao e' objeto da versao -- esperado REAPROVEITADO da rodada selada v385 pela chave do cache |
| [468,063](../LEITURA/um_py/parte_0513.md?plain=1#L363) | `_v386_read_file` | le bytes |
| [468,072](../LEITURA/um_py/parte_0513.md?plain=1#L372) | `ramo_b_preregistration_v386` | O PRE-REGISTRO V1 DO RAMO B DO RINGDOWN (v386), LIDO POR HASH: o JSON (a autoridade), o MD e o V1\_RAMO\_B\_HASHES.json da Bancada conferidos byte a… |
| [468,198](../LEITURA/um_py/parte_0513.md?plain=1#L498) | `ledger_errata_v386` | A errata ao lado da cobrança R6, do ringdown |

<a name="c125"></a>

### 125 · v385 · the axiom and the false witness; the reproducibility check of the GPU result · v385 · o axioma e a testemunha falsa; a conferência de reprodutibilidade do resultado da GPU

<sub>part XI · lines 468,243–468,460 · raw: [0513](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0513.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [468,291](../LEITURA/um_py/parte_0513.md?plain=1#L591) | `_axioma_token_from_kernel_v385` | o nome do degrau final LIDO do kernel materializado (a definicao 'finalStepNameAxioma'), nunca digitado aqui: devolve (token ou None, erro ou None) |
| [468,301](../LEITURA/um_py/parte_0513.md?plain=1#L601) | `the_axiom_v385` | O AXIOMA (v385): as declaracoes da pedra (22) e as do TheDarkSplit (7) verificadas pelo kernel desta rodada (trio de axiomas, sem sorry), e o nome do… |
| [468,329](../LEITURA/um_py/parte_0513.md?plain=1#L629) | `quantum_pillar_previous_v385` | Logo depois de lancar o trabalhador (antes de o calculo novo poder substituir o cache), le o resultado que o cache guardou da rodada anterior com a… |
| [468,364](../LEITURA/um_py/parte_0513.md?plain=1#L664) | `_qp_flat_v385` |  |
| [468,378](../LEITURA/um_py/parte_0513.md?plain=1#L678) | `_qp_tok_v385` |  |
| [468,382](../LEITURA/um_py/parte_0513.md?plain=1#L682) | `quantum_pillar_reproducibility_v385` | A REPRODUTIBILIDADE (v385): o resumo desta rodada contra o resumo guardado pela anterior (mesma chave), campo a campo, fora os de tempo e de ambiente |
