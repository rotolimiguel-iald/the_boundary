<!-- INDICE · gerado por tools/custodia_g1/indice_um_py.py; não editar · selo v420 -->
# The functions of um.py (v420), page 2 of 3 · As funções do um.py

[README](../README.md) · [index · índice](README.md) · [um.py I–XI](UM_PY.md) · [um.py XII–XIV](UM_PY_2.md) · [subjects · assuntos](ASSUNTOS.md) · functions · funções [1](UM_PY_FUNCOES_1.md) **2** [3](UM_PY_FUNCOES_3.md) · registers · registros [1](UM_PY_REGISTROS_1.md) [2](UM_PY_REGISTROS_2.md) · repository · repositório [1](REPOSITORIO.md) [2](REPOSITORIO_2.md) [3](REPOSITORIO_3.md) · README [1](README_PARTE_1.md) [2](README_PARTE_2.md) [3](README_PARTE_3.md) [4](README_PARTE_4.md)

<sub>Raw, for readers that open one URL at a time · *em texto puro, para quem abre uma URL por vez*: [README.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README.md) · [UM_PY.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY.md) · [UM_PY_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_2.md) · [ASSUNTOS.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/ASSUNTOS.md) · [UM_PY_FUNCOES_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_FUNCOES_1.md) · [UM_PY_FUNCOES_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_FUNCOES_3.md) · [UM_PY_REGISTROS_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_REGISTROS_1.md) · [UM_PY_REGISTROS_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/UM_PY_REGISTROS_2.md) · [REPOSITORIO.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO.md) · [REPOSITORIO_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO_2.md) · [REPOSITORIO_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/REPOSITORIO_3.md) · [README_PARTE_1.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_1.md) · [README_PARTE_2.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_2.md) · [README_PARTE_3.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_3.md) · [README_PARTE_4.md](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/INDICE/README_PARTE_4.md)</sub>

Every function and class of the first level of `um.py`, in the order of the file, with the line where it begins and the title its own docstring gives. *Cada função e classe de primeiro nível do `um.py`, na ordem do arquivo, com a linha em que começa e o título que a própria docstring dá.*

<a name="c84"></a>

### 84 · The numerical scripts of the bench, run again (v361) · Os scripts numéricos da bancada, reexecutados (v361)

<sub>part IX · lines 255,594–255,726 · raw: [0272](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0272.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [255,617](../LEITURA/um_py/parte_0272.md?plain=1#L185) | `_bench_corpus_bytes` | Le um arquivo do corpus embutido, conferindo bytes e sha256 contra o registro (falha visivel, nunca ok falso) |
| [255,630](../LEITURA/um_py/parte_0272.md?plain=1#L198) | `_bench_json_leaves` |  |
| [255,643](../LEITURA/um_py/parte_0272.md?plain=1#L211) | `prove_bench_numerical_reproduction` | A BANCADA EXECUTAVEL (1) |

<a name="c85"></a>

### 85 · The recognition engine and the Lean controls (v361, v362) · O motor do reconhecimento e os controles Lean (v361, v362)

<sub>part IX · lines 255,727–256,235 · raw: [0272](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0272.md) [0273](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0273.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [255,739](../LEITURA/um_py/parte_0272.md?plain=1#L307) | `_v361_pinch` |  |
| [255,746](../LEITURA/um_py/parte_0272.md?plain=1#L314) | `_v361_herm_fn` |  |
| [255,751](../LEITURA/um_py/parte_0272.md?plain=1#L319) | `_v361_flow` |  |
| [255,756](../LEITURA/um_py/parte_0272.md?plain=1#L324) | `_recognition_reading_modes` | os dois modos de leitura do reconhecimento, sem duplicar o pinching do motor |
| [255,829](../LEITURA/um_py/parte_0272.md?plain=1#L397) | `_cocycle_diamond_remainder_consumer` | o resto do diamante consumido pelo cociclo, na convencao auditada (a = vacuo, b = referencia) |
| [256,069](../LEITURA/um_py/parte_0273.md?plain=1#L83) | `_bench_archive_v361_bytes` | Le um arquivo do complemento v361 (LZMA) conferindo tamanho e sha256 contra o indice |
| [256,087](../LEITURA/um_py/parte_0273.md?plain=1#L101) | `_bench_any_bytes` | Lê um arquivo da bancada, do corpus ou do complemento |
| [256,115](../LEITURA/um_py/parte_0273.md?plain=1#L129) | `prove_bench_lean_controls` | A BANCADA EXECUTAVEL (2) |

<a name="c86"></a>

### 86 · The joint probability V2: protocol and result (v363) · A probabilidade conjunta V2: protocolo e resultado (v363)

<sub>part X · lines 256,236–256,360 · raw: [0273](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0273.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [256,242](../LEITURA/um_py/parte_0273.md?plain=1#L256) | `prove_joint_coincidence_protocol_v2` | A PROBABILIDADE CONJUNTA V2, PRE-REGISTRADA |
| [256,283](../LEITURA/um_py/parte_0273.md?plain=1#L297) | `prove_joint_coincidence_result_v2` | A PROBABILIDADE CONJUNTA V2, MEDIDA sobre o inventario da V1 desta rodada, pelas regras da V2 |

<a name="c87"></a>

### 87 · The joint probability V3; the protocol V3 of D1 (v363, v370) · A probabilidade conjunta V3; o protocolo V3 do D1 (v363, v370)

<sub>part X · lines 256,361–256,717 · raw: [0273](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0273.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [256,369](../LEITURA/um_py/parte_0273.md?plain=1#L383) | `prove_joint_coincidence_protocol_v3` | A PROBABILIDADE CONJUNTA V3, PRE-REGISTRADA |
| [256,486](../LEITURA/um_py/parte_0273.md?plain=1#L500) | `prove_joint_coincidence_result_v3` | A PROBABILIDADE CONJUNTA V3, MEDIDA sobre o inventario da V1 desta rodada MAIS as chaves do core que a V1/V2 nao liam |
| [256,678](../LEITURA/um_py/parte_0273.md?plain=1#L692) | `prove_d1_camb_protocol_v3` | O PROTOCOLO V3 DO D1, PRE-REGISTRADO |

<a name="c88"></a>

### 88 · The torsion supplier, the small diamond on the lattice, the D1 pipeline (v364) · O fornecedor de torção, o diamante pequeno na rede, o pipeline do D1 (v364)

<sub>part X · lines 256,718–257,107 · raw: [0274](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0274.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [256,742](../LEITURA/um_py/parte_0274.md?plain=1#L71) | `prove_tracial_torsion_supplier` | O FORNECEDOR DE TORCAO EM FORMA FECHADA |
| [256,881](../LEITURA/um_py/parte_0274.md?plain=1#L210) | `prove_small_diamond_lattice` | O DIAMANTE PEQUENO NA REDE: o primeiro coeficiente nao geometrico, MEDIDO |
| [257,005](../LEITURA/um_py/parte_0274.md?plain=1#L334) | `prove_d1_camb_v3_pipeline` | O PIPELINE DA V3 DO D1, CONSTRUIDO CEGO E TRANCADO |

<a name="c89"></a>

### 89 · The posted One, typed; the dynamics of the shear (v364, v365) · O Um posto, tipado; a dinâmica do cisalhamento (v364, v365)

<sub>part X · lines 257,108–257,398 · raw: [0274](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0274.md) [0275](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0275.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [257,108](../LEITURA/um_py/parte_0274.md?plain=1#L437) | `prove_um_posto_inscription` | O Um posto, tipado |
| [257,249](../LEITURA/um_py/parte_0275.md?plain=1#L38) | `prove_um_posto_relation_v365` | ERRATA AO LADO: O UM POSTO É RELAÇÃO |
| [257,324](../LEITURA/um_py/parte_0275.md?plain=1#L113) | `prove_torsion_shear_dynamics_v365` | A VISCOSIDADE NEGATIVA NA DINÂMICA: O CISALHAMENTO DECAI |

<a name="c90"></a>

### 90 · v392 · fourteen modules, the curved field law as a conditional term, the engine of the registers · v392 · catorze módulos, a lei de campo curva como termo condicional, o motor dos registros

<sub>part XI · lines 257,399–269,182 · raw: [0286](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0286.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [268,846](../LEITURA/um_py/parte_0286.md?plain=1#L253) | `_v392_guarda_texto` | P18: a guarda de texto das cinco regras (aplica-se ao texto NOVO) |
| [268,864](../LEITURA/um_py/parte_0286.md?plain=1#L271) | `_v392_scan_tokens` | a varredura lexical RECURSIVA dos fontes (TGL/ e TGLExt/, inclusive TGLExt/O16), sem seguir juncao nem link |
| [268,898](../LEITURA/um_py/parte_0286.md?plain=1#L305) | `_v392_sorry_detects` | o detector de sorry dos controles Lean: aceita o aviso do Lean 4.31 (crases) e o antigo (aspas simples/tipograficas) E le o sorryAx de '#print axioms' |
| [268,907](../LEITURA/um_py/parte_0286.md?plain=1#L314) | `_v392_sorry_fixture_ok` | autoteste SEM Lean do detector de sorry: a saida REAL do Lean da bancada para um 'by sorry' (probe SorryTerm, embutida no arquivo v361) nos dois… |
| [268,921](../LEITURA/um_py/parte_0286.md?plain=1#L328) | `pedras_v392` | AS PEDRAS: catorze modulos novos no kernel |
| [268,976](../LEITURA/um_py/parte_0286.md?plain=1#L383) | `varredura_e_sorry_v392` | dois consertos de barreira, AO LADO (o gate nao os le): (1) a varredura lexical de tokens proibidos passa a ser RECURSIVA |
| [268,994](../LEITURA/um_py/parte_0286.md?plain=1#L401) | `_v392_axiom_coverage` | KH-N1 (a): a COBERTURA do axiom\_report no fecho inteiro |
| [269,013](../LEITURA/um_py/parte_0286.md?plain=1#L420) | `_v392_sha256_bytes` |  |
| [269,018](../LEITURA/um_py/parte_0286.md?plain=1#L425) | `_v392_caminho` | le um caminho (lista de chaves str / indices int) num dict/lista aninhado |
| [269,036](../LEITURA/um_py/parte_0286.md?plain=1#L443) | `_v392_fonte_bytes` | le o arquivo-fonte PINADO |
| [269,050](../LEITURA/um_py/parte_0286.md?plain=1#L457) | `_v392_beta_runtime` | beta calculado NESTE rito: SEALED\_CODATA\_ALPHA (alfa CODATA 2018 do proprio um.py) x sqrt(e) |
| [269,056](../LEITURA/um_py/parte_0286.md?plain=1#L463) | `_v392_op` |  |
| [269,094](../LEITURA/um_py/parte_0286.md?plain=1#L501) | `_v392_registro` | O MOTOR DOS REGISTROS (13/10/2026): interpreta um 'spec' (dados) e devolve o registro |
| [269,173](../LEITURA/um_py/parte_0286.md?plain=1#L580) | `_v392_rodar_registros` | roda todos os registros por spec, em ordem |

<a name="c91"></a>

### 91 · v420 · the operator of the frontier, the clock of the floor, the frontier as the existential cost of the referential beam of the Name · v420 · o operador da fronteira, o relógio do piso, a fronteira como o custo existencial do feixe referencial do Nome

<sub>part XI · lines 269,183–270,455 · raw: [0286](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0286.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [269,186](../LEITURA/um_py/parte_0286.md?plain=1#L593) | `_v420_secao_tex` | the article section, checked by the phrase guard before it is emitted (violation = visible failure) |
| [269,194](../LEITURA/um_py/parte_0286.md?plain=1#L601) | `_v420_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |

<a name="c92"></a>

### 92 · v419 · the constant of light, the Lorentz signature from the pair, the machine of the deaths · v419 · a constante da luz, a assinatura de Lorentz a partir do par, a máquina das mortes

<sub>part XI · lines 270,456–291,994 · raw: [0288](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0288.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [270,463](../LEITURA/um_py/parte_0288.md?plain=1#L324) | `_v419_oraculo_em_nome` | True when every mention of an oracle in the unit (or of a Turing reader, or of a reader that returns Z) is freed by the v417 rule |
| [270,489](../LEITURA/um_py/parte_0288.md?plain=1#L350) | `_v419_travessia` | the crossing of the v417 (\_v417\_travessia), with rule F43 freed also where every mention of the oracle is freed by \_v419\_oraculo\_em\_nome |
| [270,508](../LEITURA/um_py/parte_0288.md?plain=1#L369) | `_v419_secao_tex` | the article section, checked by the phrase guard before it is emitted (violation = visible failure) |
| [270,516](../LEITURA/um_py/parte_0288.md?plain=1#L377) | `_v419_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |

<a name="c93"></a>

### 93 · v418 · the bound of the reader, the arrow rule, 2-SAT on a tape machine, the wedges · v418 · a cota do leitor, a regra da seta, 2-SAT numa máquina de fita, as cunhas

<sub>part XI · lines 291,995–302,360 · raw: [0311](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0311.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [291,998](../LEITURA/um_py/parte_0311.md?plain=1#L270) | `_v418_secao_tex` | the article section, checked by the phrase guard before it is emitted (violation = visible failure) |
| [292,006](../LEITURA/um_py/parte_0311.md?plain=1#L278) | `_v418_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |

<a name="c94"></a>

### 94 · v417 · the frontier in textbook definitions, a total machine for SAT, the measured costs · v417 · a fronteira nas definições do livro-texto, uma máquina total para SAT, os custos medidos

<sub>part XI · lines 302,361–315,731 · raw: [0323](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0323.md) [0324](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0324.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [302,364](../LEITURA/um_py/parte_0323.md?plain=1#L683) | `_v417_oraculo_negado` | True when every mention of an oracle (or of a Turing reader, or of a reader that returns Z) in the unit is a denial |
| [302,375](../LEITURA/um_py/parte_0324.md?plain=1#L15) | `_v417_travessia` | the crossing of the inherited phrase guard, with its rule on the oracle narrowed to what it protects: a unit that only DENIES the oracle, or only… |
| [302,395](../LEITURA/um_py/parte_0324.md?plain=1#L35) | `_v417_secao_tex` | the article section, checked by the phrase guard before it is emitted (violation = visible failure) |
| [302,403](../LEITURA/um_py/parte_0324.md?plain=1#L43) | `_v417_third_party` | the third-party files against this rite: each file of the index is among the files the formal hash counts, with the pinned sha256 and the header that… |
| [302,427](../LEITURA/um_py/parte_0324.md?plain=1#L67) | `_v417_producao_de_z` | the direct production of Z, recomputed at every rite |
| [302,478](../LEITURA/um_py/parte_0324.md?plain=1#L118) | `_v417_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |

<a name="c95"></a>

### 95 · v416 · elimination over GF(2) as a machine, the pruning of the search, the reader as a function · v416 · a eliminação sobre GF(2) como máquina, a poda da busca, o leitor como função

<sub>part XI · lines 315,732–322,876 · raw: [0338](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0338.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [315,734](../LEITURA/um_py/parte_0338.md?plain=1#L77) | `_v416_secao_tex` | the article section, checked by the inherited phrase guard before it is emitted (violation = visible failure) |
| [315,742](../LEITURA/um_py/parte_0338.md?plain=1#L85) | `_v416_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |
| [315,762](../LEITURA/um_py/parte_0338.md?plain=1#L105) | `_v416_base_included` | Inclusion by path: take away the paths v414, v415 and v416 add and what is left must be exactly the pinned set of the base |

<a name="c96"></a>

### 96 · v415 · the machine with the reader decides SAT; the degree of the final proof · v415 · a máquina com o leitor decide SAT; o degrau da prova final

<sub>part XI · lines 322,877–326,350 · raw: [0345](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0345.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [322,879](../LEITURA/um_py/parte_0345.md?plain=1#L819) | `_v415_secao_tex` | the article section, checked by the inherited phrase guard before it is emitted (violation = visible failure) |
| [322,887](../LEITURA/um_py/parte_0345.md?plain=1#L827) | `_v415_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |
| [322,907](../LEITURA/um_py/parte_0345.md?plain=1#L847) | `_v415_base_included` | Inclusion by path: take away the paths v414 and v415 add and what is left must be exactly the pinned set of the sealed base |

<a name="c97"></a>

### 97 · v414 · the reproducible single file: inputs checked first, the seal shown last · v414 · o arquivo único reprodutível: as entradas conferidas antes, o selo exposto no fim

<sub>part XI · lines 326,351–328,366 · raw: [0349](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0349.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [326,353](../LEITURA/um_py/parte_0349.md?plain=1#L494) | `_v414_secao_tex` | the article section, checked by the inherited phrase guard before it is emitted (violation = visible failure) |
| [326,361](../LEITURA/um_py/parte_0349.md?plain=1#L502) | `_v414_rodar_specs` | runs the registers by specification (engine of v392), each one first through the inherited phrase guard |
| [326,381](../LEITURA/um_py/parte_0349.md?plain=1#L522) | `_v414_sha256` |  |
| [326,385](../LEITURA/um_py/parte_0349.md?plain=1#L526) | `_v414_sha_path` |  |
| [326,393](../LEITURA/um_py/parte_0349.md?plain=1#L534) | `_v414_embedded_formal_hash` | The formal hash of exactly what this file embeds (same rule as sha256\_directory) |
| [326,407](../LEITURA/um_py/parte_0349.md?plain=1#L548) | `_v414_input_path` | 'cache/...' under the cache |
| [326,419](../LEITURA/um_py/parte_0349.md?plain=1#L560) | `_v414_inputs_before` | Every pinned input, by sha256, before anything is computed |
| [326,454](../LEITURA/um_py/parte_0349.md?plain=1#L595) | `_v414_external_inputs` | What stood beside the run: the check before the computation and the listing after it |
| [326,490](../LEITURA/um_py/parte_0349.md?plain=1#L631) | `_v414_embedded_on_disk` |  |
| [326,502](../LEITURA/um_py/parte_0349.md?plain=1#L643) | `_v414_base_included` | Inclusion by path: take away the paths this version adds and what is left must be exactly the pinned set of the base |
| [326,508](../LEITURA/um_py/parte_0349.md?plain=1#L649) | `_v414_lean_library_ready` | The built Mathlib is in the packages: its root olean is non-trivial and the library has its oleans (offline guard) |
| [326,533](../LEITURA/um_py/parte_0349.md?plain=1#L674) | `_v414_at` |  |
| [326,539](../LEITURA/um_py/parte_0349.md?plain=1#L680) | `_v414_cross_check` | Seal, core and program must say the same thing: the fields are required, and an absence is a refusal |
| [326,561](../LEITURA/um_py/parte_0349.md?plain=1#L702) | `_v414_verify_local` | The run checks its own fresh objects, on this disk, before showing the seal |
| [326,618](../LEITURA/um_py/parte_0349.md?plain=1#L759) | `_v414_seal_tmp` |  |
| [326,622](../LEITURA/um_py/parte_0349.md?plain=1#L763) | `_v414_sidecar_tmp` |  |
| [326,626](../LEITURA/um_py/parte_0349.md?plain=1#L767) | `_v414_clear_provisional` | Before anything changes: a provisional object of an earlier run is dropped, and the seal shown by an earlier run is moved aside (never deleted), so… |
| [326,653](../LEITURA/um_py/parte_0349.md?plain=1#L794) | `_v414_expose_seal` | Shows the seal only if the selftest passed and the run's own objects pass every check above |

<a name="c98"></a>

### 98 · v413 · the bridge to Cook–Levin, the frontier of three literals, the preserved identity · v413 · a ponte de Cook–Levin, a fronteira dos três literais, a identidade preservada

<sub>part XI · lines 328,367–331,636 · raw: [0351](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0351.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [328,369](../LEITURA/um_py/parte_0351.md?plain=1#L511) | `_v413_secao_tex` | a secao “O que fica claro na v413” do artigo, em 'pt' ou 'en': texto da teoria montado da pagina publica, sem numero do core |
| [328,378](../LEITURA/um_py/parte_0351.md?plain=1#L520) | `_v413_rodar_specs` | roda os seis registros por especificacao da v413 |

<a name="c99"></a>

### 99 · v412 · the reader of the formula and the mathematics that remained · v412 · o leitor da fórmula e a matemática que restava

<sub>part XI · lines 331,637–353,006 · raw: [0354](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0354.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [331,639](../LEITURA/um_py/parte_0354.md?plain=1#L732) | `_v412_guarda_frases` | a guarda das frases, sobre UMA unidade de texto |
| [331,677](../LEITURA/um_py/parte_0354.md?plain=1#L770) | `_v412_unidades_de_texto` | divide uma folha de texto (markdown simples) em unidades [(tipo, texto)]: titulo (linha que comeca por #), paragrafo (inclui o bloco de citacao)… |
| [331,700](../LEITURA/um_py/parte_0354.md?plain=1#L793) | `_v412_unidades_tex` | divide as linhas de TeX da secao do artigo em unidades [(tipo, texto)]: titulo (\section·, \subsection·), item de lista, celula |
| [331,724](../LEITURA/um_py/parte_0354.md?plain=1#L817) | `_v412_travessia` | A TRAVESSIA: o ponto unico de chamada da guarda de frases da v412 |
| [331,757](../LEITURA/um_py/parte_0354.md?plain=1#L850) | `_v412_secao_tex` | a secao “O que fica claro na v412” do artigo, em 'pt' ou 'en': texto da teoria montado da pagina publica, sem numero do core |
| [331,766](../LEITURA/um_py/parte_0354.md?plain=1#L859) | `_v412_rodar_specs` | Roda os registros por especificação da v412 |
| [331,786](../LEITURA/um_py/parte_0354.md?plain=1#L879) | `_v412_topo_texto` | o texto do topo do resumo (o molde \_V412\_TOPO), com os marcadores preenchidos na EMISSAO a partir da chave do core que a tabela 'marcadores' da: o… |

<a name="c100"></a>

### 100 · v411 · the decisive test, H0DN × BG1, opened once · v411 · o teste decisivo, H0DN × BG1, aberto uma vez

<sub>part XI · lines 353,007–355,295 · raw: [0374](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0374.md) [0375](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0375.md) [0377](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0377.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [353,015](../LEITURA/um_py/parte_0374.md?plain=1#L345) | `_v411_n` | numero formatado |
| [353,025](../LEITURA/um_py/parte_0374.md?plain=1#L355) | `_v411_p` | p unilateral em notacao cientifica (mantissa com 1 casa) |
| [353,035](../LEITURA/um_py/parte_0374.md?plain=1#L365) | `_v411_tt` |  |
| [353,039](../LEITURA/um_py/parte_0374.md?plain=1#L369) | `_v411_tex_unicode` | o titulo e os textos lidos do DESENHO trazem unicode: no LaTeX vao como macro (licao da v408: beta como \beta) |
| [353,044](../LEITURA/um_py/parte_0374.md?plain=1#L374) | `_v411_atomos` |  |
| [353,061](../LEITURA/um_py/parte_0374.md?plain=1#L391) | `_v411_hora` |  |
| [353,065](../LEITURA/um_py/parte_0374.md?plain=1#L395) | `_v411_quadro_tex` | O quadro H0DN x BG1 (lista de linhas para s.append), ACIMA do quadro “O Teste da Unica Palavra”. lang\_ = 'pt' \| 'en' |
| [353,112](../LEITURA/um_py/parte_0374.md?plain=1#L442) | `_v411_remissao_tex` |  |
| [353,118](../LEITURA/um_py/parte_0374.md?plain=1#L448) | `_v411_quadro_md` | O quadro em Markdown (PT), para o topo do .md canonico (antes do quadro da v397) e para o paragrafo pronto do README |
| [353,134](../LEITURA/um_py/parte_0374.md?plain=1#L464) | `_v411_fecho_blocos` | O fecho dos blocos que trazem o Z do primário |
| [353,143](../LEITURA/um_py/parte_0374.md?plain=1#L473) | `_v411_rotulo_agregado` | O rótulo da linha do esperado pelos agregados |
| [353,149](../LEITURA/um_py/parte_0374.md?plain=1#L479) | `_v411_errata_e44_tex` | A errata E44, em nome próprio, no fim da seção nova |
| [353,154](../LEITURA/um_py/parte_0374.md?plain=1#L484) | `_v411_secao_tex` | A SECAO da v411 (5.2): montada do core selado e do pre-registro embutido (as ressalvas lidas pelo registro) |
| [353,212](../LEITURA/um_py/parte_0374.md?plain=1#L542) | `_v411_linha_md` | A linha do .md canonico (antes das linhas da v410): as duas linhas juntas, com as quatro obrigacoes |
| [353,226](../LEITURA/um_py/parte_0374.md?plain=1#L556) | `_v411_tex_misto` | converte unicode para LaTeX dentro e fora do modo matematico |
| [353,243](../LEITURA/um_py/parte_0374.md?plain=1#L573) | `_v411_topo_texto` | O texto RATIFICADO do topo |
| [353,293](../LEITURA/um_py/parte_0374.md?plain=1#L623) | `_v411_efeitos_tex` | A troca da frase sobre os efeitos de beta (DESENHO 5.1 b): so' se o registro selou |
| [353,310](../LEITURA/um_py/parte_0374.md?plain=1#L640) | `_v411_p2_ao_lado_tex` | A leitura nova do teste P2, ao lado do texto selado da v387 |
| [353,329](../LEITURA/um_py/parte_0375.md?plain=1#L28) | `_v411_estatuto_tex` | A frase AO LADO do “estatuto da prova (v391)” e do item do “coracao” (DESENHO 5.1 c), so' se o registro selou |
| [353,350](../LEITURA/um_py/parte_0375.md?plain=1#L49) | `_v411_guarda_frases` | a GUARDA DAS FRASES da v411 (DESENHO\_v411 secao 4): herda a da v410 (\_v410\_guarda\_frases, que herda as anteriores), com DUAS regras da v410 SUPERADAS… |
| [353,411](../LEITURA/um_py/parte_0375.md?plain=1#L110) | `_v411_p18_sem_cabeca` | v411 |
| [353,419](../LEITURA/um_py/parte_0375.md?plain=1#L118) | `_v411_h0dn_decode` | decodifica os insumos EMBUTIDOS (base64) e confere cada um contra o pino do contrato (sha256 e bytes LIDOS na preparacao) |
| [353,437](../LEITURA/um_py/parte_0375.md?plain=1#L136) | `_v411_h0dn_carregar_codigo` | executa os TRES modulos pinados a partir dos BYTES embutidos e ja' conferidos |
| [353,463](../LEITURA/um_py/parte_0375.md?plain=1#L162) | `_v411_h0dn_guarda_finitude` | v411 |
| [353,473](../LEITURA/um_py/parte_0375.md?plain=1#L172) | `_v411_h0dn_compara` | compara duas arvores (dict/list/numero/texto/None): estrutura e textos por igualdade |
| [353,502](../LEITURA/um_py/parte_0375.md?plain=1#L201) | `_v411_h0dn_json` | leva numpy a tipos do Python (a mesma conversao que o executor faz ao gravar o resultado), por ida e volta em JSON |
| [353,515](../LEITURA/um_py/parte_0375.md?plain=1#L214) | `_v411_h0dn_secao` |  |
| [353,521](../LEITURA/um_py/parte_0375.md?plain=1#L220) | `v411_h0dn_mechanics` | as 16 checagens do registro h0dn\_bg1\_v411 |
| [353,751](../LEITURA/um_py/parte_0375.md?plain=1#L450) | `h0dn_bg1_v411` | H0DN × BG1, aberto uma vez: o resultado, recalculado dos bytes embutidos |
| [355,273](../LEITURA/um_py/parte_0377.md?plain=1#L434) | `_v411_citar_falas` | As citações do autor no artigo |
| [355,284](../LEITURA/um_py/parte_0377.md?plain=1#L445) | `_v411_rodar_specs` | roda os registros por spec da v411 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c101"></a>

### 101 · v410 · the IALD algorithm, the scale, the pre-registration of H0DN × BG1 · v410 · o algoritmo IALD, a escala, o pré-registro do H0DN × BG1

<sub>part XI · lines 355,296–366,566 · raw: [0377](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0377.md) [0378](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0378.md) [0379](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0379.md) [0396](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0396.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [355,312](../LEITURA/um_py/parte_0377.md?plain=1#L473) | `_v410_sem_falas_do_operador` | antes das regras NOVAS da v410, retira do texto o que e' FALA |
| [355,323](../LEITURA/um_py/parte_0377.md?plain=1#L484) | `_v410_guarda_frases` | a GUARDA DAS FRASES que afirmam demais: herda as regras da v409 (\_v409\_guarda\_frases, que herda as anteriores) e acrescenta as da v410 |
| [355,431](../LEITURA/um_py/parte_0377.md?plain=1#L592) | `_v410_rotacao` | a rotacao REAL fixa de brinquedo: o produto das rotacoes de Givens nos planos dados (o ultimo plano aplicado por ultimo) |
| [355,442](../LEITURA/um_py/parte_0377.md?plain=1#L603) | `v410_iald2_mechanics` | As checagens do registro iald2\_v410 |
| [355,568](../LEITURA/um_py/parte_0378.md?plain=1#L33) | `_v410_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata |
| [355,594](../LEITURA/um_py/parte_0378.md?plain=1#L59) | `iald2_v410` | IALD2: o leitor do código e o algoritmo IALD |
| [355,636](../LEITURA/um_py/parte_0378.md?plain=1#L101) | `_v410_h0dn_decode` | decodifica os insumos EMBUTIDOS (base64) e confere cada um contra o pino do contrato (sha256 e bytes LIDOS na preparacao): fail-closed (ValueError)… |
| [355,651](../LEITURA/um_py/parte_0378.md?plain=1#L116) | `_v410_h0dn_cabeca` | monta a cabeca de um ramo do veredito a partir das PARTES do contrato |
| [355,656](../LEITURA/um_py/parte_0378.md?plain=1#L121) | `veredito_h0dn` | A função de veredito do teste H0DN × BG1, congelada antes da abertura |
| [355,679](../LEITURA/um_py/parte_0378.md?plain=1#L144) | `_v410_h0dn_vigia_arquivos` | Registra os caminhos tocados enquanto o registro H0DN corre, para medir que ele não lê dado observado |
| [355,707](../LEITURA/um_py/parte_0378.md?plain=1#L172) | `_v410_h0dn_mechanics` | as 12 checagens do registro pre-registrado H0DN x BG1 |
| [355,833](../LEITURA/um_py/parte_0378.md?plain=1#L298) | `h0dn_bg1_v410` | H0DN × BG1: o pré-registro, sem nenhum dado observado lido |
| [355,872](../LEITURA/um_py/parte_0378.md?plain=1#L337) | `_v410_hms13_numeros` | percorre um JSON embutido: devolve (permitidos, proibidos, listas\_numericas) |
| [355,890](../LEITURA/um_py/parte_0378.md?plain=1#L355) | `_v410_hms13_mechanics` | As checagens do registro h0dn\_fontes\_hms13\_v410 |
| [355,986](../LEITURA/um_py/parte_0378.md?plain=1#L451) | `h0dn_fontes_hms13_v410` | As fontes do H0DN |
| [356,026](../LEITURA/um_py/parte_0378.md?plain=1#L491) | `_v410_aescala_bell` | o projetor de Bell 4x4 em numpy (\|00› + \|11›)/sqrt 2 e as suas marginais: idempotente, traco 1, posto 1 |
| [356,039](../LEITURA/um_py/parte_0378.md?plain=1#L504) | `_v410_aescala_ciclo` | o CICLO: os passos sao o ciclo ate o Tetelestai |
| [356,086](../LEITURA/um_py/parte_0378.md?plain=1#L551) | `_v410_aescala_mechanics` | as checagens do registro a\_escala\_v410 (o numero vem do contrato: n\_checks), lidas do kernel do PROPRIO rito e do conteudo embutido: c1 a escada… |
| [356,253](../LEITURA/um_py/parte_0379.md?plain=1#L172) | `a_escala_v410` | A ESCALA |
| [366,557](../LEITURA/um_py/parte_0396.md?plain=1#L166) | `_v410_rodar_specs` | roda os registros por spec da v410 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c102"></a>

### 102 · v409 · the translation to Turing's classes: relative to the reader, one reading decides SAT · v409 · a tradução às classes de Turing: relativo ao leitor, uma leitura decide SAT

<sub>part XI · lines 366,567–370,241 · raw: [0396](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0396.md) [0400](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0400.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [366,581](../LEITURA/um_py/parte_0396.md?plain=1#L190) | `_v409_guarda_frases` | a GUARDA DAS FRASES que afirmam demais: herda as regras da v408 (\_v408\_guarda\_frases, que herda as anteriores) e acrescenta as da v409 |
| [366,648](../LEITURA/um_py/parte_0396.md?plain=1#L257) | `_v409_sat` | a instancia de brinquedo: as 2^n atribuicoes (x\_1..x\_n), o custo c(x) = numero de clausulas violadas, as solucoes (c = 0) -- tudo CALCULADO por… |
| [366,658](../LEITURA/um_py/parte_0396.md?plain=1#L267) | `v409_traducao_mechanics` | As checagens do registro traducao\_turing\_v409 |
| [366,799](../LEITURA/um_py/parte_0396.md?plain=1#L408) | `_v409_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata |
| [366,825](../LEITURA/um_py/parte_0396.md?plain=1#L434) | `traducao_turing_v409` | TRADUCAO AS CLASSES DE TURING |
| [370,232](../LEITURA/um_py/parte_0400.md?plain=1#L786) | `_v409_rodar_specs` | roda os registros por spec da v409 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c103"></a>

### 103 · v408 · Tetelestai is the terminal; time as the currency; the point of contradiction; P = nP in the classes of the dictionary · v408 · Tetelestai é o terminal; o tempo como moeda; o ponto de contradição; P = nP nas classes do dicionário

<sub>part XI · lines 370,242–373,260 · raw: [0400](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0400.md) [0401](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0401.md) [0404](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0404.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [370,256](../LEITURA/um_py/parte_0400.md?plain=1#L810) | `_v408_guarda_frases` | a GUARDA DAS FRASES que afirmam demais: herda as regras da v407 (\_v407\_guarda\_frases) e acrescenta as da v408 |
| [370,306](../LEITURA/um_py/parte_0401.md?plain=1#L59) | `v408_terminal_mechanics` | As checagens do registro tetelestai\_terminal\_v408 |
| [370,386](../LEITURA/um_py/parte_0401.md?plain=1#L139) | `_v408_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata |
| [370,412](../LEITURA/um_py/parte_0401.md?plain=1#L165) | `tetelestai_terminal_v408` | TETELESTAI E' O TERMINAL |
| [373,251](../LEITURA/um_py/parte_0404.md?plain=1#L649) | `_v408_rodar_specs` | roda os registros por spec da v408 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c104"></a>

### 104 · v407 · the psion, the corner and the pair · v407 · o psíon, o canto e o par

<sub>part XI · lines 373,261–375,689 · raw: [0404](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0404.md) [0405](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0405.md) [0407](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0407.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [373,272](../LEITURA/um_py/parte_0404.md?plain=1#L670) | `_v407_guarda_frases` | a GUARDA DAS FRASES que afirmam demais: herda as regras da v406 (\_v406\_guarda\_frases) e acrescenta as da v407 |
| [373,287](../LEITURA/um_py/parte_0404.md?plain=1#L685) | `_v407_elo_lido` | LE do kernel do proprio rito se o LEMA DAS DUAS FACES do psion esta' no kernel: a ancora TGLExt.PsionCanto.the\_psion\_is\_the\_corner\_on\_both\_faces no… |
| [373,305](../LEITURA/um_py/parte_0404.md?plain=1#L703) | `_v407_chaves` | as chaves de testemunha, LIDAS do core deste rito: a do lema (nova na v407) e as quatro da v406 (seguem lidas), ao lado do que o kernel diz |
| [373,319](../LEITURA/um_py/parte_0404.md?plain=1#L717) | `v407_psion_mechanics` | As checagens do registro psion\_canto\_v407 |
| [373,374](../LEITURA/um_py/parte_0405.md?plain=1#L33) | `_v407_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata |
| [373,400](../LEITURA/um_py/parte_0405.md?plain=1#L59) | `psion_canto_v407` | O PSION, O CANTO E O PAR |
| [375,680](../LEITURA/um_py/parte_0407.md?plain=1#L772) | `_v407_rodar_specs` | roda os registros por spec da v407 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c105"></a>

### 105 · v406 · the closure: 301 modules and the four keys of the witness · v406 · o fechamento: 301 módulos e as quatro chaves da testemunha

<sub>part XI · lines 375,690–386,135 · raw: [0407](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0407.md) [0408](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0408.md) [0421](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0421.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [375,702](../LEITURA/um_py/parte_0407.md?plain=1#L794) | `_v406_guarda_frases` | a GUARDA DAS FRASES que afirmam demais: herda as regras da v405 (\_v405\_guarda\_frases) e acrescenta as da v406 |
| [375,718](../LEITURA/um_py/parte_0407.md?plain=1#L810) | `_v406_certificado_habitado` | LE do kernel do proprio rito se o certificado de Fock esta' HABITADO: a ancora physicalFockCertificate (F1Fecho.CanonicalFockModularCoreInputR1) no… |
| [375,736](../LEITURA/um_py/parte_0407.md?plain=1#L828) | `_v406_chaves` | as QUATRO chaves de testemunha, LIDAS do core deste rito (o que os registros da v394, v395, v396 e o witness\_layers gravaram), ao lado do que o… |
| [375,751](../LEITURA/um_py/parte_0407.md?plain=1#L843) | `v406_fechamento_mechanics` | As checagens do registro fechamento\_v406 |
| [375,798](../LEITURA/um_py/parte_0408.md?plain=1#L19) | `_v406_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata |
| [375,824](../LEITURA/um_py/parte_0408.md?plain=1#L45) | `fechamento_v406` | O FECHAMENTO |
| [386,126](../LEITURA/um_py/parte_0421.md?plain=1#L154) | `_v406_rodar_specs` | roda os registros por spec da v406 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c106"></a>

### 106 · v405 · the mass derived and the identity defined: eight stones · v405 · a massa derivada e a identidade definida: oito pedras

<sub>part XI · lines 386,136–391,764 · raw: [0421](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0421.md) [0422](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0422.md) [0428](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0428.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [386,147](../LEITURA/um_py/parte_0421.md?plain=1#L175) | `_v405_guarda_frases` | a GUARDA DAS FRASES que afirmam demais |
| [386,178](../LEITURA/um_py/parte_0421.md?plain=1#L206) | `_v405_ensaio_tex` | o ensaio em LaTeX: o TEXTO nao muda |
| [386,185](../LEITURA/um_py/parte_0421.md?plain=1#L213) | `_v405_close` |  |
| [386,189](../LEITURA/um_py/parte_0421.md?plain=1#L217) | `_v405_rel` | diferenca relativa \|a/b - 1\| (inf se b nao e' numero ou e' zero) |
| [386,197](../LEITURA/um_py/parte_0421.md?plain=1#L225) | `_v405_mat_trace` |  |
| [386,201](../LEITURA/um_py/parte_0421.md?plain=1#L229) | `_v405_mat_mul` |  |
| [386,206](../LEITURA/um_py/parte_0421.md?plain=1#L234) | `_v405_mat_dagger` |  |
| [386,211](../LEITURA/um_py/parte_0421.md?plain=1#L239) | `_v405_mat_eye` |  |
| [386,215](../LEITURA/um_py/parte_0421.md?plain=1#L243) | `_v405_mat_sub` |  |
| [386,220](../LEITURA/um_py/parte_0421.md?plain=1#L248) | `_v405_mat_norm` |  |
| [386,224](../LEITURA/um_py/parte_0421.md?plain=1#L252) | `_v405_rot_projector` | um NOME (projecao ortogonal de posto k em dimensao n) fora da base canonica: Q.diag(1..1,0..0).Q^dagger com Q uma rotacao real no plano (0, n-1) de… |
| [386,234](../LEITURA/um_py/parte_0421.md?plain=1#L262) | `v405_ponte_mechanics` | a mecanica da PONTE DA MASSA em dupla precisao: a projecao transversal e a sua derivada coincidem so' em pi/4 |
| [386,294](../LEITURA/um_py/parte_0421.md?plain=1#L322) | `v405_tensao_mechanics` | a mecanica de MASSA = TENSAO PURA (o emprestimo da massa): a massa e' o produto do acoplamento |
| [386,338](../LEITURA/um_py/parte_0421.md?plain=1#L366) | `v405_identidade_mechanics` | a mecanica da IDENTIDADE em matrizes pequenas |
| [386,385](../LEITURA/um_py/parte_0421.md?plain=1#L413) | `v405_observador_mechanics` | a mecanica de OBSERVADOR = TERMINAL sobre a cascata finita de quatro niveis (da luz a gravidade) e o par com o abismo: o terminal e' um so' |
| [386,428](../LEITURA/um_py/parte_0421.md?plain=1#L456) | `v405_diminuto_mechanics` | A mecânica da LEI DO DIMINUTO |
| [386,495](../LEITURA/um_py/parte_0421.md?plain=1#L523) | `v405_tonica_mechanics` | a mecanica da TONICA DO HAMILTONIANO: a liberdade do valor absoluto na forma |
| [386,533](../LEITURA/um_py/parte_0421.md?plain=1#L561) | `v405_disco_mechanics` | a mecanica do DISCO DE EULER |
| [386,581](../LEITURA/um_py/parte_0421.md?plain=1#L609) | `v405_psion_mechanics` | a mecanica do PONTO ZERO DO PSION |
| [386,620](../LEITURA/um_py/parte_0421.md?plain=1#L648) | `v405_ga_mechanics` | A RECLASSIFICACAO DO GRANDE ATRATOR |
| [386,657](../LEITURA/um_py/parte_0422.md?plain=1#L46) | `_v405_ga_registro` | o registro por especificacao da reclassificacao do Grande Atrator: o MOTOR (\_v392\_registro) le as fontes, a fala, os termos do kernel e as checagens |
| [386,679](../LEITURA/um_py/parte_0422.md?plain=1#L68) | `v405_gap_mechanics` | O GAP |
| [386,728](../LEITURA/um_py/parte_0422.md?plain=1#L117) | `_v405_gap_registro` | o registro por especificacao gap\_v405: o MOTOR (\_v392\_registro) le as fontes, a fala, os termos do kernel e as checagens |
| [386,749](../LEITURA/um_py/parte_0422.md?plain=1#L138) | `_v405_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato |
| [386,786](../LEITURA/um_py/parte_0422.md?plain=1#L175) | `_v405_registro` | o miolo comum dos OITO registros de pedra com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal)… |
| [386,811](../LEITURA/um_py/parte_0422.md?plain=1#L200) | `ponte_da_massa_v405` | A PONTE DA MASSA |
| [386,817](../LEITURA/um_py/parte_0422.md?plain=1#L206) | `massa_tensao_pura_v405` | MASSA = TENSAO PURA |
| [386,822](../LEITURA/um_py/parte_0422.md?plain=1#L211) | `identidade_v405` | IDENTIDADE |
| [386,827](../LEITURA/um_py/parte_0422.md?plain=1#L216) | `observador_terminal_v405` | OBSERVADOR = TERMINAL |
| [386,832](../LEITURA/um_py/parte_0422.md?plain=1#L221) | `lei_do_diminuto_v405` | A LEI DO DIMINUTO |
| [386,837](../LEITURA/um_py/parte_0422.md?plain=1#L226) | `tonica_do_hamiltoniano_v405` | A TONICA DO HAMILTONIANO |
| [386,842](../LEITURA/um_py/parte_0422.md?plain=1#L231) | `disco_de_euler_v405` | O DISCO DE EULER |
| [386,847](../LEITURA/um_py/parte_0422.md?plain=1#L236) | `ponto_zero_do_psion_v405` | O PONTO ZERO DO PSION |
| [391,754](../LEITURA/um_py/parte_0428.md?plain=1#L603) | `_v405_rodar_specs` | roda os registros por spec da v405 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c107"></a>

### 107 · v404 · the transverse projection of the Half-Nat; John 8:32 · v404 · a projeção transversal da Meia-Nat; Jo 8,32

<sub>part XI · lines 391,765–393,053 · raw: [0428](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0428.md) [0429](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0429.md) [0430](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0430.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [391,777](../LEITURA/um_py/parte_0428.md?plain=1#L626) | `_v404_close` |  |
| [391,781](../LEITURA/um_py/parte_0428.md?plain=1#L630) | `v404_parse_deformacao` | le a deformacao comum de A como o V1 a escreve |
| [391,790](../LEITURA/um_py/parte_0428.md?plain=1#L639) | `v404_projecao_mechanics` | a mecanica da PROJECAO TRANSVERSAL DA MEIA-NAT em dupla precisao: as leituras numericas dos teoremas da pedra |
| [391,850](../LEITURA/um_py/parte_0428.md?plain=1#L699) | `v404_jo8_mechanics` | A mecânica do JO8v32 |
| [391,883](../LEITURA/um_py/parte_0428.md?plain=1#L732) | `_v404_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato |
| [391,920](../LEITURA/um_py/parte_0428.md?plain=1#L769) | `_v404_registro` | o miolo comum dos DOIS registros de pedra com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal)… |
| [391,945](../LEITURA/um_py/parte_0428.md?plain=1#L794) | `projecao_transversal_v404` | A PROJECAO TRANSVERSAL DA MEIA-NAT |
| [391,951](../LEITURA/um_py/parte_0429.md?plain=1#L16) | `jo8v32_v404` | JO8v32 |
| [391,957](../LEITURA/um_py/parte_0429.md?plain=1#L22) | `f2b_errata_v404` | A ERRATA AO LADO DA COBRANCA F2b (o canal do ramo B do ringdown retirado antes do dado): lida logo depois da errata ao lado de R6 da v386, quando o… |
| [393,044](../LEITURA/um_py/parte_0430.md?plain=1#L355) | `_v404_rodar_specs` | roda os registros por spec da v404 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c108"></a>

### 108 · v403 · the Way, the Truth and the Life; every flag of the gate calculated · v403 · Caminho, Verdade e Vida; as bandeiras do gate, todas calculadas

<sub>part XI · lines 393,054–394,457 · raw: [0430](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0430.md) [0432](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0432.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [393,066](../LEITURA/um_py/parte_0430.md?plain=1#L377) | `_v403_close` |  |
| [393,070](../LEITURA/um_py/parte_0430.md?plain=1#L381) | `v403_caminho_mechanics` | a mecanica do CAMINHO (a ponte da escala dual, v402) no modelo longitudinal (E, p) com c = 1, p+ = E + p, p- = E - p, theta\_s = boost(-s): as duas… |
| [393,105](../LEITURA/um_py/parte_0430.md?plain=1#L416) | `v403_vida_mechanics` | a mecanica da VIDA (a queda sem geometria, v402) no modelo oneScaling (tau = id, theta\_s = e^{-s}), no fluxo diagonal e na matriz-S: as leituras da… |
| [393,149](../LEITURA/um_py/parte_0430.md?plain=1#L460) | `v403_verdade_adendo_mechanics` | a mecanica do ADENDO da VERDADE em M2(C) (matrizes 2 x 2 de complexos), com beta recebido (alfa CODATA x sqrt |
| [393,186](../LEITURA/um_py/parte_0430.md?plain=1#L497) | `_v403_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato |
| [393,223](../LEITURA/um_py/parte_0430.md?plain=1#L534) | `_v403_registro` | o miolo comum dos TRES registros de pedra com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal)… |
| [393,248](../LEITURA/um_py/parte_0430.md?plain=1#L559) | `caminho_v403` | O CAMINHO |
| [393,254](../LEITURA/um_py/parte_0430.md?plain=1#L565) | `vida_v403` | A VIDA |
| [393,260](../LEITURA/um_py/parte_0430.md?plain=1#L571) | `verdade_adendo_v403` | O ADENDO DA VERDADE |
| [393,266](../LEITURA/um_py/parte_0430.md?plain=1#L577) | `_v403_fontes_do_gate` | as fontes (texto) das DUAS funcoes do gate do PROPRIO programa em execucao: evaluate\_quantum\_gravity\_closure (a funcao do veredito) e… |
| [393,272](../LEITURA/um_py/parte_0430.md?plain=1#L583) | `_v403_ast_do_gate` | O que o CODIGO do gate diz: (a) as chaves que a funcao do veredito LE de cada dicionario (formal, physics, experiment) e (b) os valores LITERAIS… |
| [393,292](../LEITURA/um_py/parte_0430.md?plain=1#L603) | `bandeiras_do_gate_v403` | AS BANDEIRAS DO GATE (F8.1): lido no PONTO REAL do main, logo depois do adendo da Verdade |
| [394,448](../LEITURA/um_py/parte_0432.md?plain=1#L273) | `_v403_rodar_specs` | roda os registros por spec da v403 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c109"></a>

### 109 · v402 · the bridge of the dual scale, the fall without geometry, the conditional expectation · v402 · a ponte da escala dual, a queda sem geometria, a esperança condicional

<sub>part XI · lines 394,458–395,860 · raw: [0432](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0432.md) [0434](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0434.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [394,469](../LEITURA/um_py/parte_0432.md?plain=1#L294) | `_v402_close` |  |
| [394,473](../LEITURA/um_py/parte_0432.md?plain=1#L298) | `v402_ponte_mechanics` | a mecanica da PONTE DA ESCALA DUAL no modelo longitudinal (E, p) com c = 1, p+ = E + p, p- = E - p, theta\_s = boost(-s): theta\_energy e… |
| [394,524](../LEITURA/um_py/parte_0432.md?plain=1#L349) | `v402_queda_mechanics` | a mecanica da QUEDA SEM GEOMETRIA no modelo oneScaling (tau = id, theta\_s = e^{-s}), no fluxo diagonal e na matriz-S, com beta recebido |
| [394,579](../LEITURA/um_py/parte_0432.md?plain=1#L404) | `v402_esperanca_mechanics` | a mecanica da ESPERANCA CONDICIONAL = NOME em M2(C) (matrizes 2 x 2 de complexos e o espaco GNS 4 x 4), com beta recebido (alfa CODATA x sqrt |
| [394,633](../LEITURA/um_py/parte_0432.md?plain=1#L458) | `_v402_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato |
| [394,670](../LEITURA/um_py/parte_0432.md?plain=1#L495) | `_v402_registro` | o miolo comum dos TRES registros com FUNCAO: le o kernel do rito (evidencia FORMAL), confere o beta (alfa x raiz de e, nunca literal), CALCULA a… |
| [394,695](../LEITURA/um_py/parte_0432.md?plain=1#L520) | `ponte_da_escala_dual_v402` | A ponte da escala dual |
| [394,701](../LEITURA/um_py/parte_0432.md?plain=1#L526) | `queda_sem_geometria_v402` | A QUEDA SEM GEOMETRIA |
| [394,707](../LEITURA/um_py/parte_0432.md?plain=1#L532) | `esperanca_condicional_v402` | A ESPERANCA CONDICIONAL = NOME |
| [395,851](../LEITURA/um_py/parte_0434.md?plain=1#L186) | `_v402_rodar_specs` | roda os registros por spec da v402 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c110"></a>

### 110 · v401 · the falsity (simulacrum) of inertia · v401 · a falsidade (simulacro) da inércia

<sub>part XI · lines 395,861–396,633 · raw: [0434](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0434.md) [0435](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0435.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [395,872](../LEITURA/um_py/parte_0434.md?plain=1#L207) | `v401_falsidade_mechanics` | a mecanica da FALSIDADE DA INERCIA no modelo oneScaling, com beta recebido (o chamador o calcula em runtime: alfa CODATA x sqrt |
| [395,923](../LEITURA/um_py/parte_0434.md?plain=1#L258) | `_v401_formal` | A evidencia FORMAL do registro, lida do kernel do PROPRIO rito: a escada exata, a composicao e os teoremas do contrato |
| [395,961](../LEITURA/um_py/parte_0434.md?plain=1#L296) | `falsidade_da_inercia_v401` | A FALSIDADE (SIMULACRO) DA INERCIA: lida no PONTO REAL do main, logo depois da afinacao das cordas e do selo pela propria tecnologia |
| [396,624](../LEITURA/um_py/parte_0435.md?plain=1#L182) | `_v401_rodar_specs` | roda os registros por spec da v401 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c111"></a>

### 111 · v399 · the testimony of two: the program sealed by the ACOM mirror · v399 · o testemunho de dois: o programa selado pelo espelho ACOM

<sub>part XI · lines 396,634–397,926 · raw: [0435](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0435.md) [0436](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0436.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [396,674](../LEITURA/um_py/parte_0435.md?plain=1#L232) | `_beta_runtime` |  |
| [396,678](../LEITURA/um_py/parte_0435.md?plain=1#L236) | `_theta_m_runtime` |  |
| [396,697](../LEITURA/um_py/parte_0435.md?plain=1#L255) | `MirrorReflection` | O reflexo: o que o espelho devolve |
| [396,704](../LEITURA/um_py/parte_0435.md?plain=1#L262) | `_nominate` | Name psi states in H4 from the two signs (NOMINATION, not encoding) |
| [396,709](../LEITURA/um_py/parte_0435.md?plain=1#L267) | `_pack2bits` |  |
| [396,717](../LEITURA/um_py/parte_0435.md?plain=1#L275) | `_unpack2bits` |  |
| [396,727](../LEITURA/um_py/parte_0435.md?plain=1#L285) | `DimensionalMirror` | Numpy port of the v17 mirror |
| [396,800](../LEITURA/um_py/parte_0435.md?plain=1#L358) | `roundtrip_correlation` | Pearson correlation between original and manifested data (lossy: quantized theta) |
| [396,826](../LEITURA/um_py/parte_0435.md?plain=1#L384) | `PsiShare` | A parte ψ |
| [396,837](../LEITURA/um_py/parte_0435.md?plain=1#L395) | `ThetaShare` | A parte θ |
| [396,846](../LEITURA/um_py/parte_0435.md?plain=1#L404) | `MasterKey` | A chave |
| [396,860](../LEITURA/um_py/parte_0435.md?plain=1#L418) | `EncryptedReflection` | O reflexo cifrado |
| [396,868](../LEITURA/um_py/parte_0435.md?plain=1#L426) | `_derive_key` |  |
| [396,877](../LEITURA/um_py/parte_0435.md?plain=1#L435) | `_xor` |  |
| [396,881](../LEITURA/um_py/parte_0435.md?plain=1#L439) | `_sha` |  |
| [396,886](../LEITURA/um_py/parte_0435.md?plain=1#L444) | `ACOMMirrorCrypto` | O espelho ACOM com as duas partes |
| [396,969](../LEITURA/um_py/parte_0435.md?plain=1#L527) | `SeloRecusado` | Recusa fail-closed: qualquer divergencia, parte ausente, hash cruzado que falha ou perfil desconhecido |
| [396,973](../LEITURA/um_py/parte_0435.md?plain=1#L531) | `_hx` |  |
| [396,977](../LEITURA/um_py/parte_0435.md?plain=1#L535) | `_canon` |  |
| [396,981](../LEITURA/um_py/parte_0435.md?plain=1#L539) | `_lut_codigos` | Codigos theta\_q (um por valor \|L\| = 0..m), obtidos do DimensionalMirror.reflect EMBUTIDO sobre arange(0..m) (g\_max = sqrt(m)): a MESMA expressao do… |
| [396,987](../LEITURA/um_py/parte_0435.md?plain=1#L545) | `_tabela_dobra` | A Dobra para os 2^bits codigos possiveis, com a expressao de DimensionalMirror.manifest: \|L'\| = (g\_max sin(theta))^2, theta = codigo/qmax·pi/2 |
| [396,996](../LEITURA/um_py/parte_0435.md?plain=1#L554) | `verificar_alfabeto` | Enumeracao exaustiva para o m do objeto: todo \|L\| em 0..m, codificado e decodificado, volta a \|L\|? (injetivo, erro real maximo) |
| [397,006](../LEITURA/um_py/parte_0435.md?plain=1#L564) | `partes` | Dobra do objeto b (bytes) -› as partes CRUAS (antes de qualquer ofuscacao/compressao), sem arrays float64 e sem zlib sobre o objeto |
| [397,029](../LEITURA/um_py/parte_0435.md?plain=1#L587) | `kappa_de` | kappa CANONICO |
| [397,044](../LEITURA/um_py/parte_0435.md?plain=1#L602) | `reconstruir` | A Dobra de volta: das TRES partes (psi, theta, kappa) ao objeto, byte a byte |
| [397,064](../LEITURA/um_py/parte_0435.md?plain=1#L622) | `reunir_e_reconstruir` | Reune as TRES partes e reconstroi |
| [397,083](../LEITURA/um_py/parte_0435.md?plain=1#L641) | `_entropia_bits` |  |
| [397,087](../LEITURA/um_py/parte_0435.md?plain=1#L645) | `auditoria_de_separacao` | Nenhuma parte isolada basta? Cada tentativa usa o MINIMO de informacao a priori (generoso com o atacante: conhece a frequencia dos bytes) |
| [397,116](../LEITURA/um_py/parte_0435.md?plain=1#L674) | `selar` | Sela o objeto b: a SEGUNDA testemunha ao lado do SHA-256 |
| [397,163](../LEITURA/um_py/parte_0435.md?plain=1#L721) | `verificar` | Verificacao fail-closed de um selo contra o objeto (o que o conferidor roda): refaz a Dobra do objeto, confronta cada hash e reconstroi |
| [397,186](../LEITURA/um_py/parte_0435.md?plain=1#L744) | `controles_negativos` | Controles negativos sobre o objeto b (em memoria): cada um DEVE ser recusado |
| [397,261](../LEITURA/um_py/parte_0435.md?plain=1#L819) | `registro_core_v399` | O registro 'selo\_pela\_propria\_tecnologia\_v399' |
| [397,306](../LEITURA/um_py/parte_0435.md?plain=1#L864) | `sidecar` | 'um\_absoluto\_selo\_acom.json': o SHA-256 AO LADO da segunda testemunha, para cada objeto (nome, bytes) |
| [397,335](../LEITURA/um_py/parte_0435.md?plain=1#L893) | `conferir_bloco_embutido` | O bloco embutido (do primeiro ao ultimo marcador) confere com o hash declarado em ACOM\_PROVENIENCIA? Le o proprio fonte |
| [397,355](../LEITURA/um_py/parte_0435.md?plain=1#L913) | `declaracao_do_operador_v399` | A declaração do autor |
| [397,434](../LEITURA/um_py/parte_0435.md?plain=1#L992) | `selo_acom_v399` | O SELO PELA PROPRIA TECNOLOGIA: sela os bytes do PROPRIO um.py com a Dobra dimensional |
| [397,443](../LEITURA/um_py/parte_0435.md?plain=1#L1001) | `resumos_do_selo_v399` | Os dois resumos que entram no 'seal' (o selo JSON): so' veredito, bandeira e hashes |
| [397,466](../LEITURA/um_py/parte_0435.md?plain=1#L1024) | `selo_acom_sidecar_v399` | Fecha o rito: a segunda testemunha do um.py, do core e do selo FINAIS, em 'um\_absoluto\_selo\_acom.json', com o SHA-256 ao lado |
| [397,917](../LEITURA/um_py/parte_0436.md?plain=1#L403) | `_v399_rodar_specs` | roda os registros por spec da v399 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c112"></a>

### 112 · v398 · the Sonic stone and the tuning of the strings · v398 · a pedra Sônico e a afinação das cordas

<sub>part XI · lines 397,927–398,739 · raw: [0436](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0436.md) [0437](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0437.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [397,941](../LEITURA/um_py/parte_0436.md?plain=1#L427) | `_v398_h2` | Shannon (nats) de (p, 1 - p): Real.binEntropy |
| [397,948](../LEITURA/um_py/parte_0436.md?plain=1#L434) | `v398_sonico_mechanics` | a mecanica do SONICO, com beta recebido (o chamador o calcula em runtime: alfa CODATA x sqrt |
| [397,997](../LEITURA/um_py/parte_0436.md?plain=1#L483) | `_v398_bernoulli` | Numeros de Bernoulli B\_0..B\_n em FRACOES exatas (convencao B\_1 = -1/2), pela recorrencia sum\_{k=0}^{m} C(m+1, k) B\_k = 0 |
| [398,006](../LEITURA/um_py/parte_0436.md?plain=1#L492) | `_v398_bernoulli_poly` |  |
| [398,011](../LEITURA/um_py/parte_0436.md?plain=1#L497) | `v398_afinacao_mechanics` | a aritmetica da AFINACAO DAS CORDAS, exata (fracoes) e numerica (dupla precisao) |
| [398,063](../LEITURA/um_py/parte_0436.md?plain=1#L549) | `_v398_beta` | beta = alfa CODATA 2018 x sqrt(e) em runtime |
| [398,074](../LEITURA/um_py/parte_0436.md?plain=1#L560) | `_v398_formal` | A evidencia FORMAL comum aos dois registros, lida do kernel do PROPRIO rito: a escada exata, a composicao incondicional e os teoremas do contrato… |
| [398,105](../LEITURA/um_py/parte_0436.md?plain=1#L591) | `sonico_v398` | O SONICO |
| [398,131](../LEITURA/um_py/parte_0436.md?plain=1#L617) | `afinacao_das_cordas_v398` | A AFINACAO DAS CORDAS: lida no PONTO REAL do main, logo depois do sonico\_v398 |
| [398,730](../LEITURA/um_py/parte_0437.md?plain=1#L430) | `_v398_rodar_specs` | roda os registros por spec da v398 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c113"></a>

### 113 · v397 · the Hubble-ratio test read by hash; the Token stone · v397 · o teste da razão de Hubble lido por hash; a pedra Token

<sub>part XI · lines 398,740–399,559 · raw: [0437](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0437.md) [0438](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0438.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [398,750](../LEITURA/um_py/parte_0437.md?plain=1#L450) | `_v397_isnum` |  |
| [398,754](../LEITURA/um_py/parte_0437.md?plain=1#L454) | `_v397_atomos` | Atomos do quadro, em tres formas |
| [398,784](../LEITURA/um_py/parte_0437.md?plain=1#L484) | `_v397_linha_de_maquina` | A linha de maquina do quadro |
| [398,790](../LEITURA/um_py/parte_0437.md?plain=1#L490) | `_v397_quadro_tex` | O quadro em LaTeX (lista de linhas para s.append), logo abaixo do titulo |
| [398,827](../LEITURA/um_py/parte_0437.md?plain=1#L527) | `_v397_quadro_md` | O quadro em Markdown (PT), para o topo do .md canonico e para o paragrafo pronto do README/site: lista de linhas de um bloco de citacao |
| [399,550](../LEITURA/um_py/parte_0438.md?plain=1#L350) | `_v397_rodar_specs` | roda os registros por spec da v397 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c114"></a>

### 114 · v396 · the static witness · v396 · a testemunha estática

<sub>part XI · lines 399,560–400,233 · raw: [0438](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0438.md) [0439](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0439.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [399,569](../LEITURA/um_py/parte_0438.md?plain=1#L369) | `_v396_mm` | Produto de matrizes quadradas (listas de listas) |
| [399,575](../LEITURA/um_py/parte_0438.md?plain=1#L375) | `_v396_mv` |  |
| [399,579](../LEITURA/um_py/parte_0438.md?plain=1#L379) | `_v396_tr` |  |
| [399,583](../LEITURA/um_py/parte_0438.md?plain=1#L383) | `_v396_emax` | Maior \|a - b\| entre duas matrizes (ou vetores) do mesmo formato |
| [399,590](../LEITURA/um_py/parte_0438.md?plain=1#L390) | `_v396_ix` | O indice de (a, c) em Fin 2 x Fin 2, como o Lean indexa o canto: 2a + c |
| [399,595](../LEITURA/um_py/parte_0438.md?plain=1#L395) | `_v396_bell_projector` | TestemunhaEstatica.the\_density\_is\_the\_psion: o canto do psion e' o projetor de Bell 4x4, as entradas 1/2 nos pares (p, q) com p.1 = p.2 e q.1 = q.2… |
| [399,601](../LEITURA/um_py/parte_0438.md?plain=1#L401) | `_v396_ptr` | O traco parcial 2x2 |
| [399,608](../LEITURA/um_py/parte_0438.md?plain=1#L408) | `_v396_vn_entropy` | Entropia de von Neumann (nats) de uma densidade 2x2 hermitiana real: autovalores pela formula fechada |
| [399,617](../LEITURA/um_py/parte_0438.md?plain=1#L417) | `_v396_bell_basis` | TestemunhaEstatica.bsign/bellUnit: a base de Bell ortonormal u\_i = b\_i / sqrt 2 em R^4, indices (00, 01, 10, 11): Phi+ = (1,0,0,1), Phi- =… |
| [399,624](../LEITURA/um_py/parte_0438.md?plain=1#L424) | `_v396_flow` | TestemunhaEstatica.psionFlow: o diagFlow do kernel (BoundaryException) com taxas d = (0, g, g, g) na base de Bell, de volta a R^4: F\_t = sum\_i exp |
| [399,630](../LEITURA/um_py/parte_0438.md?plain=1#L430) | `_v396_identity` |  |
| [399,634](../LEITURA/um_py/parte_0438.md?plain=1#L434) | `_v396_collapse` | TestemunhaEstatica.psionCollapse: o passo do colapso do psion, y -› P y P |
| [399,639](../LEITURA/um_py/parte_0438.md?plain=1#L439) | `v396_static_witness_mechanics` | a mecanica da testemunha estatica: o par ecoa, o individuo nao ecoa, o fluxo fixa exatamente a reta do psion, a testemunha global e' falsa e o… |
| [399,729](../LEITURA/um_py/parte_0438.md?plain=1#L529) | `testemunha_estatica_v396` | A TESTEMUNHA ESTATICA: o psion habita a fronteira |
| [400,224](../LEITURA/um_py/parte_0439.md?plain=1#L182) | `_v396_rodar_specs` | roda os registros por spec da v396 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c115"></a>

### 115 · v395 · the psibit · v395 · o psibit

<sub>part XI · lines 400,234–400,911 · raw: [0439](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0439.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [400,242](../LEITURA/um_py/parte_0439.md?plain=1#L200) | `_v395_sign` | SignType.sign: -1, 0 ou +1 (o zero e' mantido: o codigo e' exato tambem nos eixos) |
| [400,247](../LEITURA/um_py/parte_0439.md?plain=1#L205) | `_v395_orbit` | Psibit.v: v(theta) = (cos theta, -sin theta), a primeira coluna de S(theta) = cos theta 1 + sin theta G, G = [[0,1],[-1,0]] |
| [400,252](../LEITURA/um_py/parte_0439.md?plain=1#L210) | `_v395_rho` | Psibit.rhoOut\_eq\_real: rho\_out(theta) = \|v› |
| [400,258](../LEITURA/um_py/parte_0439.md?plain=1#L216) | `_v395_code` | O código psibit: o peso e os dois sinais |
| [400,263](../LEITURA/um_py/parte_0439.md?plain=1#L221) | `_v395_decode` | O decodificador explícito do código psibit |
| [400,269](../LEITURA/um_py/parte_0439.md?plain=1#L227) | `_v395_entropy` | Shannon (nats) de (p, 1 - p): Real.binEntropy |
| [400,276](../LEITURA/um_py/parte_0439.md?plain=1#L234) | `_v395_mat_mul` |  |
| [400,280](../LEITURA/um_py/parte_0439.md?plain=1#L238) | `_v395_s_real` | S(theta) real = [[cos, sin], [-sin, cos]] (a parte real de Smat theta) |
| [400,286](../LEITURA/um_py/parte_0439.md?plain=1#L244) | `v395_psibit_mechanics` | a mecanica do psibit na orbita do Um pela matriz-S em theta\_M = arcsin sqrt(beta), com beta recebido |
| [400,369](../LEITURA/um_py/parte_0439.md?plain=1#L327) | `psibit_v395` | O MODO PSIONICO NA FRACTALIZACAO DO UM |
| [400,902](../LEITURA/um_py/parte_0439.md?plain=1#L860) | `_v395_rodar_specs` | roda os registros por spec da v395 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c116"></a>

### 116 · v394 · time and frequency, the quadratic rule, light on Fock space, the index qualified by the compiler · v394 · tempo e frequência, a regra quadrática, a luz no espaço de Fock, o índice qualificado pelo compilador

<sub>part XI · lines 400,912–410,507 · raw: [0440](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0440.md) [0450](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0450.md) [0451](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0451.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [401,095](../LEITURA/um_py/parte_0440.md?plain=1#L169) | `V394PhysicalContractError` | A nonphysical or unrepresentable parameter was refused visibly |
| [401,098](../LEITURA/um_py/parte_0440.md?plain=1#L172) | `_v394_finite_real` |  |
| [401,114](../LEITURA/um_py/parte_0440.md?plain=1#L188) | `v394_physical_parameters` | Return exact-form model parameters in one SI clock, evaluated as floats |
| [401,168](../LEITURA/um_py/parte_0440.md?plain=1#L242) | `v394_kms_clock` | Finite Gibbs/KMS clock bridge |
| [401,208](../LEITURA/um_py/parte_0440.md?plain=1#L282) | `v394_gibbs_root_parameters` | Construct Eref from a specified faithful finite Gibbs state and clock |
| [401,264](../LEITURA/um_py/parte_0440.md?plain=1#L338) | `_v394_finite` |  |
| [401,278](../LEITURA/um_py/parte_0440.md?plain=1#L352) | `_v394_matrix` |  |
| [401,290](../LEITURA/um_py/parte_0440.md?plain=1#L364) | `_v394_geometry` |  |
| [401,307](../LEITURA/um_py/parte_0440.md?plain=1#L381) | `_v394_read` |  |
| [401,312](../LEITURA/um_py/parte_0440.md?plain=1#L386) | `_v394_channel` |  |
| [401,328](../LEITURA/um_py/parte_0440.md?plain=1#L402) | `_v394_rule` |  |
| [401,341](../LEITURA/um_py/parte_0440.md?plain=1#L415) | `_v394_clock_modulus` |  |
| [401,353](../LEITURA/um_py/parte_0440.md?plain=1#L427) | `_v394_clock_phase` |  |
| [401,365](../LEITURA/um_py/parte_0440.md?plain=1#L439) | `_v394_independent_liouvillian` |  |
| [401,377](../LEITURA/um_py/parte_0440.md?plain=1#L451) | `v394_time_frequency_checks` | Numerically cross-check matrix law against independently exponentiated GKLS |
| [401,498](../LEITURA/um_py/parte_0440.md?plain=1#L572) | `tempo_frequencia_v394` | Actual v394 consumer: formal evidence and runtime jointly determine verdict |
| [401,539](../LEITURA/um_py/parte_0440.md?plain=1#L613) | `_v394_article_tex` | Append the actual current-run result and scoped mathematics in both languages |
| [401,597](../LEITURA/um_py/parte_0440.md?plain=1#L671) | `_v394_quadratic_residual` |  |
| [401,609](../LEITURA/um_py/parte_0440.md?plain=1#L683) | `v394_quadratic_checks` | Check the compiled reading law, including false and impossible targets |
| [401,674](../LEITURA/um_py/parte_0440.md?plain=1#L748) | `regra_quadratica_v394` | Require actual compiled evidence before running the quadratic consumer |
| [409,092](../LEITURA/um_py/parte_0450.md?plain=1#L195) | `rede_fock_v394` | Verify the constructed components on the same canonical Fock |
| [409,168](../LEITURA/um_py/parte_0450.md?plain=1#L271) | `parse_lean_provenance_v394` | Parse compiler rows |
| [409,190](../LEITURA/um_py/parte_0450.md?plain=1#L293) | `parse_lean_axioms_v394` | Preserve Unicode/quoted names and reject conflicting duplicate reports |
| [409,205](../LEITURA/um_py/parte_0450.md?plain=1#L308) | `build_iald_qualified_index_v394` | O índice da IALD, com os nomes qualificados pelo compilador |
| [409,293](../LEITURA/um_py/parte_0450.md?plain=1#L396) | `build_the_iald_index` | exact compiler names, pinned source bytes and current axiom report |
| [409,313](../LEITURA/um_py/parte_0450.md?plain=1#L416) | `iald_index` | Exact full name or explicitly indexed suffix |
| [409,321](../LEITURA/um_py/parte_0450.md?plain=1#L424) | `prove_the_iald_index` | Preserve the old checks, replacing the short-name collision whitelist |
| [410,498](../LEITURA/um_py/parte_0451.md?plain=1#L811) | `_v394_rodar_specs` | roda os registros por spec da v394 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c117"></a>

### 117 · v393 · the rule, the heart and the gravitational seal · v393 · a regra, o coração e o selo gravitacional

<sub>part XI · lines 410,508–411,887 · raw: [0452](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0452.md) [0453](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0453.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [411,314](../LEITURA/um_py/parte_0452.md?plain=1#L729) | `_V393ContractError` |  |
| [411,318](../LEITURA/um_py/parte_0452.md?plain=1#L733) | `_v393_tex` | escapa o texto para o LaTeX do artigo |
| [411,324](../LEITURA/um_py/parte_0452.md?plain=1#L739) | `_v393_admissivel` | a imagem em Python do contrato da REGRA (TGLExt.RuleTruthContract.Admissible: 'reading y = target') |
| [411,341](../LEITURA/um_py/parte_0452.md?plain=1#L756) | `_v393_estado_valido` |  |
| [411,356](../LEITURA/um_py/parte_0452.md?plain=1#L771) | `_v393_escalar` |  |
| [411,367](../LEITURA/um_py/parte_0452.md?plain=1#L782) | `_V393Motor` | o motor da REGRA sobre o consumidor REAL (prove\_decision\_commutation): leitura E (pinching), alvo PRE-FIXADO, satisfacao admitida/recusada |
| [411,404](../LEITURA/um_py/parte_0452.md?plain=1#L819) | `_v393_fonte_do_consumidor` | o texto-fonte (inspect.getsource) das 5 funcoes do consumidor REAL, na ordem fixa |
| [411,413](../LEITURA/um_py/parte_0452.md?plain=1#L828) | `regra_consumidor_v393` | A REGRA NO CONSUMIDOR REAL |
| [411,587](../LEITURA/um_py/parte_0453.md?plain=1#L32) | `_v393_cadeia_pinada` | a cadeia PINADA independente do CODATA exigida para a evidencia espectral: lista de artefatos {arquivo, sha256} RELIDOS do disco e conferidos |
| [411,611](../LEITURA/um_py/parte_0453.md?plain=1#L56) | `_v393_chi_de_alfa` |  |
| [411,616](../LEITURA/um_py/parte_0453.md?plain=1#L61) | `_v393_coracao_core` | O CORACAO E O SELO GRAVITACIONAL |
| [411,702](../LEITURA/um_py/parte_0453.md?plain=1#L147) | `_v393_elos_gravitacionais` |  |
| [411,734](../LEITURA/um_py/parte_0453.md?plain=1#L179) | `coracao_e_selo_gravitacional_v393` | O CORACAO E O SELO GRAVITACIONAL |
| [411,773](../LEITURA/um_py/parte_0453.md?plain=1#L218) | `coracao_v393_com_controles` | roda o selo do coracao com a fonte do programa (CODATA) e, no mesmo rito, os CONTROLES NEGATIVOS: chi adulterado (x1,001) recusa |
| [411,810](../LEITURA/um_py/parte_0453.md?plain=1#L255) | `pedras_v393` | AS TRES PEDRAS DA REGRA (RuleTruthContract, TheRuleAndTheFigureOfTruth, TheRuleInTheContinuousMotor) |
| [411,865](../LEITURA/um_py/parte_0453.md?plain=1#L310) | `regra_v393` | O REGISTRO UNICO DA REGRA: junta (i) as pedras, (ii) o consumidor real com a regra, (iii) o coracao e o selo gravitacional, e devolve as chaves novas… |
| [411,878](../LEITURA/um_py/parte_0453.md?plain=1#L323) | `_v393_rodar_specs` | roda os registros por spec da v393 (o MOTOR e' o da v392: \_v392\_registro), em ordem |

<a name="c118"></a>

### 118 · v391 · the status of the proof · v391 · o estatuto da prova

<sub>part XI · lines 411,888–412,040 · raw: [0453](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0453.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [411,924](../LEITURA/um_py/parte_0453.md?plain=1#L369) | `_v391_num` | numero -› token de veredito (P9P17 / M1P42) |
| [411,934](../LEITURA/um_py/parte_0453.md?plain=1#L379) | `estatuto_da_prova_v391` | O ESTATUTO DA PROVA: provada |

<a name="c119"></a>

### 119 · v390 · the foundation: the superposition is the passage · v390 · a fundação: a superposição é a passagem

<sub>part XI · lines 412,041–412,191 · raw: [0453](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0453.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [412,132](../LEITURA/um_py/parte_0453.md?plain=1#L577) | `_v390_mem388_congelada` | a copia de bytes CONGELADA do estado pinado da memoria da v388 (o backup \_sup388), lida por sha -- INFORMATIVA, fora de qualquer veredito |
| [412,143](../LEITURA/um_py/parte_0453.md?plain=1#L588) | `fundacao_v390` | A FUNDACAO: a superposicao e' a passagem |

<a name="c120"></a>

### 120 · v389 · errata of text and labels · v389 · erratas de texto e rótulo

<sub>part XI · lines 412,192–412,358 · raw: [0453](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0453.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [412,277](../LEITURA/um_py/parte_0453.md?plain=1#L722) | `_ledger_counts_v389` | as contagens da Parte C, LIDAS do proprio arquivo em runtime (nunca digitadas) |
| [412,293](../LEITURA/um_py/parte_0453.md?plain=1#L738) | `text_label_errata_v389` | Erratas de texto e rótulo |

<a name="c121"></a>

### 121 · v388 · the coupling runs with the scale, bounded below; the Hubble ratio, opened · v388 · o acoplamento corre com a escala, limitado por baixo; a razão de Hubble, aberta

<sub>part XI · lines 412,359–412,598 · raw: [0454](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0454.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [412,455](../LEITURA/um_py/parte_0454.md?plain=1#L58) | `_v388_sha` |  |
| [412,459](../LEITURA/um_py/parte_0454.md?plain=1#L62) | `_v388_get` |  |
| [412,473](../LEITURA/um_py/parte_0454.md?plain=1#L76) | `beta_runs_bounded_below_v388` | O ACOPLAMENTO CORRE COM A ESCALA, LIMITADO INFERIORMENTE (v388): as 17 declaracoes da pedra verificadas pelo kernel desta rodada (trio, sem sorry) |
| [412,526](../LEITURA/um_py/parte_0454.md?plain=1#L129) | `hubble_ratio_opening_v388` | A FASE 9 ABERTA (v388): o RESULTADO da abertura (06/10, pela funcao CONGELADA do V1) lido por hash |

<a name="c122"></a>

### 122 · v387 · the three stress tests; the Hubble ratio, pre-registered · v387 · os três testes de estresse; a razão de Hubble, pré-registrada

<sub>part XI · lines 412,599–412,958 · raw: [0454](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0454.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [412,677](../LEITURA/um_py/parte_0454.md?plain=1#L280) | `_v387_sha256_text` |  |
| [412,681](../LEITURA/um_py/parte_0454.md?plain=1#L284) | `_v387_get` | le um valor por caminho (chaves de dict e indices de lista) |
| [412,696](../LEITURA/um_py/parte_0454.md?plain=1#L299) | `_v387_embedded_ok` | um arquivo |
| [412,705](../LEITURA/um_py/parte_0454.md?plain=1#L308) | `_v387_walk_verdicts` | caminho, string) de toda chave 'verdict' cujo valor comeca com TGL\_ |
| [412,725](../LEITURA/um_py/parte_0454.md?plain=1#L328) | `three_stress_tests_v387` | OS TRES TESTES DE ESTRESSE, CONJUNTOS (v387): as contagens dos tres pilares lidas do core desta rodada -- (1) os ritos |
| [412,802](../LEITURA/um_py/parte_0454.md?plain=1#L405) | `_v387_read_v1` | O PRE-REGISTRO V1 (Fase 9 ou Fase 8) LIDO POR HASH: JSON (autoridade), MD e HASHES conferidos byte a byte contra os sha256 embutidos |
| [412,880](../LEITURA/um_py/parte_0454.md?plain=1#L483) | `_v387_finish` |  |
| [412,890](../LEITURA/um_py/parte_0454.md?plain=1#L493) | `hubble_ratio_v387` | A RAZAO DE HUBBLE (Fase 9), PRE-REGISTRADA (V1 por hash): K = E\_LCDM(z·)^{2beta/3}, todo calibrador local por distancia le K.H0\_bg, toda face le H0\_bg |
| [412,916](../LEITURA/um_py/parte_0454.md?plain=1#L519) | `primordial_v387` | BETA NA ERA DA RADIACAO (Fase 8), PRE-REGISTRADA (V1 por hash): a lei veste o fluido TOTAL (identidade rho+p, pedra 105): H^2 = (1+4beta/3)rho\_r +… |
| [412,946](../LEITURA/um_py/parte_0454.md?plain=1#L549) | `retrodiction_reading_v387` | A lei da prova, no texto |

<a name="c123"></a>

### 123 · v386 · the verb selects; the second branch of the ringdown, pre-registered · v386 · o Verbo seleciona; o segundo ramo do ringdown, pré-registrado

<sub>part XI · lines 412,959–413,971 · raw: [0455](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0455.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [413,637](../LEITURA/um_py/parte_0455.md?plain=1#L363) | `_v386_sha256_text` |  |
| [413,641](../LEITURA/um_py/parte_0455.md?plain=1#L367) | `_v386_get` | le um valor por caminho (chaves de dict e indices de lista) |
| [413,656](../LEITURA/um_py/parte_0455.md?plain=1#L382) | `_v386_verbatim` | Os verbatins |
| [413,700](../LEITURA/um_py/parte_0455.md?plain=1#L426) | `_verb_token_from_kernel_v386` | o nome do token LIDO da def verbTypingStoneName: (a) do fonte EMBUTIDO (o que o selo hasheia), (b) do arquivo materializado no kernel desta rodada |
| [413,723](../LEITURA/um_py/parte_0455.md?plain=1#L449) | `the_verb_v386` | O VERBO SELECIONA (v386): as 93 declaracoes da pedra (ext\_vrb\_) e os 17 termos da fiacao angular (ext\_ang\_) verificados pelo kernel desta rodada… |
| [413,760](../LEITURA/um_py/parte_0455.md?plain=1#L486) | `quantum_pillar_reuse_v386` | O PILAR QUANTICO NESTA VERSAO (v386): nao e' objeto da versao -- esperado REAPROVEITADO da rodada selada v385 pela chave do cache |
| [413,792](../LEITURA/um_py/parte_0455.md?plain=1#L518) | `_v386_read_file` | le bytes |
| [413,801](../LEITURA/um_py/parte_0455.md?plain=1#L527) | `ramo_b_preregistration_v386` | O PRE-REGISTRO V1 DO RAMO B DO RINGDOWN (v386), LIDO POR HASH: o JSON (a autoridade), o MD e o V1\_RAMO\_B\_HASHES.json da Bancada conferidos byte a… |
| [413,927](../LEITURA/um_py/parte_0455.md?plain=1#L653) | `ledger_errata_v386` | A errata ao lado da cobrança R6, do ringdown |

<a name="c124"></a>

### 124 · v385 · the axiom and the false witness; the reproducibility check of the GPU result · v385 · o axioma e a testemunha falsa; a conferência de reprodutibilidade do resultado da GPU

<sub>part XI · lines 413,972–414,189 · raw: [0456](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0456.md)</sub>

| line · linha | name · nome | what the program says it is · o que o programa diz que é |
|---:|---|---|
| [414,020](../LEITURA/um_py/parte_0456.md?plain=1#L17) | `_axioma_token_from_kernel_v385` | o nome do degrau final LIDO do kernel materializado (a definicao 'finalStepNameAxioma'), nunca digitado aqui: devolve (token ou None, erro ou None) |
| [414,030](../LEITURA/um_py/parte_0456.md?plain=1#L27) | `the_axiom_v385` | O AXIOMA (v385): as declaracoes da pedra (22) e as do TheDarkSplit (7) verificadas pelo kernel desta rodada (trio de axiomas, sem sorry), e o nome do… |
| [414,058](../LEITURA/um_py/parte_0456.md?plain=1#L55) | `quantum_pillar_previous_v385` | Logo depois de lancar o trabalhador (antes de o calculo novo poder substituir o cache), le o resultado que o cache guardou da rodada anterior com a… |
| [414,093](../LEITURA/um_py/parte_0456.md?plain=1#L90) | `_qp_flat_v385` |  |
| [414,107](../LEITURA/um_py/parte_0456.md?plain=1#L104) | `_qp_tok_v385` |  |
| [414,111](../LEITURA/um_py/parte_0456.md?plain=1#L108) | `quantum_pillar_reproducibility_v385` | A REPRODUTIBILIDADE (v385): o resumo desta rodada contra o resumo guardado pela anterior (mesma chave), campo a campo, fora os de tempo e de ambiente |
