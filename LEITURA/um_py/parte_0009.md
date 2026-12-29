<!-- LEITURA · edição de leitura do um.py · gerado por work/leitura_um_py_27dez/gerar_leitura_um_py.py; não editar · selo v420 -->
# `um.py` — edição de leitura, parte 9 de 484 · reading edition, part 9 of 484

- fonte · source: [`um.py`](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py), 74.491.824 bytes, sha256 `7ff19b347d9aac2bd0edb51dc1ed797f469e620cc3ffef95fb49a9b7f693eca5` (selo v420)
- esta parte · this part: linhas 8.562 a 9.992 do um.py; bytes [579729, 725882) da fonte (o original exato desta faixa: `curl -L -r 579729-725881 "https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/um.py"`)
- definidos aqui · defined here: `_EMBEDDED_KERNEL_FILES` (l. 8.719)
- anterior · previous: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0008.md · seguinte · next: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/parte_0010.md · índice · index: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/INDICE.md · símbolos · symbols: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/um_py/SIMBOLOS_01.md
- no site, com números de linha e realce · on the site, rendered: https://teoriadagravitacaoluminodinamica.com/um-py/parte-0009.html
- cada linha do um.py, na ordem, com o número dela; a linha que carrega conteúdo embutido traz `...` no lugar do literal e, no comentário `# [EMBUTIDO]`, o que ele é, o tamanho, o sha256 e onde ler decodificado · every line, in order, numbered; embedded payloads are replaced by `...` and described in a `# [EMBUTIDO]` comment

````python
  8562      coupling_target_over_G = 8.0 * math.pi
  8563  
  8564      # Demonstracao da liberdade de escala.
  8565      scale_family = [0.25, 0.5, 1.0, 2.0, 4.0]
  8566      scale_test = []
  8567      for lam in scale_family:
  8568          kappa_ratio = lam
  8569          eta_G = S_partial / kappa_ratio
  8570          coefficient_over_G = 2.0 * math.pi / eta_G
  8571          scale_test.append({
  8572              "lambda": lam,
  8573              "modular_entropy": S_partial,
  8574              "trace_cell": tau_PF,
  8575              "eta_times_G": eta_G,
  8576              "coupling_over_G": coefficient_over_G,
  8577          })
  8578  
  8579      modular_data_unchanged = all(
  8580          abs(item["modular_entropy"] - S_partial) < 1e-15
  8581          and abs(item["trace_cell"] - tau_PF) < 1e-15
  8582          for item in scale_test
  8583      )
  8584  
  8585      coupling_changes_with_scale = all(
  8586          scale_test[i + 1]["coupling_over_G"]
  8587          > scale_test[i]["coupling_over_G"]
  8588          for i in range(len(scale_test) - 1)
  8589      )
  8590  
  8591      planck_area_m2 = HBAR_EXACT * G_NEWTON / C_LIGHT**3
  8592      kappa_area_m2 = r_required * planck_area_m2
  8593      face_area_m2 = tau_face * kappa_area_m2
  8594      cell_area_m2 = tau_PF * kappa_area_m2
  8595  
  8596      residuals = {
  8597          "r_required_minus_2": abs(r_required - 2.0),
  8598          "face_area_over_lp2_minus_1":
  8599              abs(area_face_over_lp2 - 1.0),
  8600          "cell_area_over_lp2_minus_2":
  8601              abs(area_cell_over_lp2 - 2.0),
  8602          "eta_G_minus_1_over_4":
  8603              abs(eta_times_G - target_eta_times_G),
  8604          "coupling_minus_8pi":
  8605              abs(coupling_over_G - coupling_target_over_G),
  8606          "face_area_SI_minus_planck_area":
  8607              abs(face_area_m2 - planck_area_m2),
  8608      }
  8609  
  8610      tol = 1e-14
  8611  
  8612      checks = [
  8613          ("ONE_eq_1", bool(ONE == 1)),
  8614          ("half_nat", bool(abs(S_partial - 0.5) < tol)),
  8615          ("trace_cell_normalized", bool(abs(tau_PF - 1.0) < tol)),
  8616          ("trace_face_half", bool(abs(tau_face - 0.5) < tol)),
  8617          ("modular_data_do_not_fix_area_scale",
  8618           bool(modular_data_unchanged and coupling_changes_with_scale)),
  8619          ("newton_matching_uniquely_gives_kappa_2G",
  8620           bool(residuals["r_required_minus_2"] < tol)),
  8621          ("one_face_equals_one_planck_area",
  8622           bool(residuals["face_area_over_lp2_minus_1"] < tol)),
  8623          ("cell_equals_two_planck_areas",
  8624           bool(residuals["cell_area_over_lp2_minus_2"] < tol)),
  8625          ("eta_equals_one_over_4G",
  8626           bool(residuals["eta_G_minus_1_over_4"] < tol)),
  8627          ("coupling_equals_8piG",
  8628           bool(residuals["coupling_minus_8pi"] < tol)),
  8629      ]
  8630  
  8631      all_v = bool(all(v for _, v in checks))
  8632  
  8633      return {
  8634          "theorem":
  8635              "Area-Scale Freedom and Newton-Planck Equivalence",
  8636          "general_area_measure":
  8637              "A_partial(P)=kappa_A tau(P)",
  8638          "derivation": [
  8639              "S_partial=1/2",
  8640              "tau(P_F)=1",
  8641              "tau(P_face)=1/2",
  8642              "A_cell=kappa_A",
  8643              "A_face=kappa_A/2",
  8644              "eta=S_partial/A_cell=1/(2 kappa_A)",
  8645              "2pi/eta=4pi kappa_A",
  8646              "4pi kappa_A=8piG => kappa_A=2G",
  8647              "A_face=G=l_P^2 in natural units",
  8648          ],
  8649          "no_go": {
  8650              "statement":
  8651                  "Dimensionless modular data are invariant under "
  8652                  "A -> lambda A, while eta and the gravitational coupling change.",
  8653              "consequence":
  8654                  "AQFT + Half-Nat alone cannot determine an absolute area unit.",
  8655              "scale_test": scale_test,
  8656              "status": "PROVED_ALGEBRAICALLY",
  8657          },
  8658          "equivalence": {
  8659              "kappa_A_over_lp2": r_required,
  8660              "area_face_over_lp2": area_face_over_lp2,
  8661              "area_cell_over_lp2": area_cell_over_lp2,
  8662              "eta_times_G": eta_times_G,
  8663              "coupling_over_G": coupling_over_G,
  8664              "formula":
  8665                  "A(P_face)=l_P^2 iff kappa_A=2G iff 2pi/eta=8piG",
  8666              "status":
  8667                  "DERIVED_FROM_NEWTON_COUPLING_NOT_INDEPENDENT_DERIVATION_OF_G",
  8668          },
  8669          "values_SI": {
  8670              "planck_area_m2": planck_area_m2,
  8671              "kappa_area_m2": kappa_area_m2,
  8672              "face_area_m2": face_area_m2,
  8673              "cell_area_m2": cell_area_m2,
  8674          },
  8675          "residuals": residuals,
  8676          "checks": checks,
  8677          "all_verified": all_v,
  8678          "verdict": (
  8679              "PLANCK_FACE_NORMALIZATION_EQUIVALENT_TO_NEWTON_COUPLING"
  8680              if all_v else
  8681              "AREA_SCALE_EQUIVALENCE_FAILED"
  8682          ),
  8683          "statute": (
  8684              "[DER: scale freedom and equivalence] + "
  8685              "[DATA: G_Newton] + "
  8686              "[NOT DERIVED: numerical value of G]"
  8687          ),
  8688          "not_claimed": [
  8689              "Newton's constant is not derived",
  8690              "the Planck area is not produced by dimensionless AQFT alone",
  8691              "matching to 8piG is a normalization selection",
  8692              "no unconditional quantum-gravity proof",
  8693          ],
  8694          "seals": [
  8695              "MODULAR_DATA_FIX_RELATIVE_AREA_NOT_ABSOLUTE_AREA",
  8696              "AREA_SCALE_RESCALING_LEAVES_HALF_NAT_UNCHANGED",
  8697              "NEWTON_COUPLING_UNIQUELY_FIXES_KAPPA_A_EQUALS_2G",
  8698              "ONE_SELF_CONJUGATE_FACE_EQUALS_ONE_PLANCK_AREA",
  8699              "PLANCK_FACE_NORMALIZATION_IS_EQUIVALENT_NOT_INDEPENDENT",
  8700          ],
  8701      }
  8702  
  8703  
  8704  # ====================== v22: FORMALIZACAO POR KERNEL (Lean 4 / Lake) ======================
  8705  # O Python NAO e' o provador. Ele ORQUESTRA: roda `lake build` + `lake env lean TGL/Audit.lean`,
  8706  # audita `#print axioms` (rejeita sorryAx / Lean.trustCompiler / axioma customizado TGL.*),
  8707  # hasheia os fontes Lean e sela A PARTIR DO RESULTADO REAL. Fail-closed: sem Lean, sem selo.
  8708  
  8709  
  8710  
  8711  # ===== v31: KERNEL EMBUTIDO -- UM ARQUIVO SO' (o codigo carrega o proprio kernel) =====
  8712  # A fonte da verdade dos .lean e' ESTE arquivo: materialize_embedded_kernel() escreve
  8713  # tgl_kernel/ ao lado do um.py (so' reescreve o que difere -- nao invalida builds a toa).
  8714  # A dependencia pesada (mathlib) NAO e' embutida: .lake/packages e' reaproveitado por
  8715  # JUNCAO de um doador ja' construido (env TGL_KERNEL_PREBUILT, ou ..\tgl_kernel) ou,
  8716  # na ausencia, a primeira build faz o bootstrap padrao do Lean (lake exe cache get).
  8717  # O teste do FAIL-CLOSED (sorry) roda EMBUTIDO ao final de cada rodada: um arquivo,
  8718  # um comando, tudo -- inclusive a propria auditoria da auditoria.
  8719  _EMBEDDED_KERNEL_FILES = {
  8720      "lakefile.toml":
  8721  r'''name = "tgl_kernel"
  8722  version = "0.1.0"
  8723  defaultTargets = ["TGL", "TGLExt"]
  8724  
  8725  [[require]]
  8726  name = "mathlib"
  8727  git = "https://github.com/leanprover-community/mathlib4.git"
  8728  rev = "v4.31.0"
  8729  
  8730  [[lean_lib]]
  8731  name = "TGL"
  8732  
  8733  [[lean_lib]]
  8734  name = "TGLExt"
  8735  ''',
  8736      "lean-toolchain":
  8737  r'''leanprover/lean4:v4.31.0
  8738  ''',
  8739      "lake-manifest.json":
  8740  r'''{"version": "1.2.0",
  8741   "packagesDir": ".lake/packages",
  8742   "packages":
  8743   [{"url": "https://github.com/leanprover-community/mathlib4.git",
  8744     "type": "git",
  8745     "subDir": null,
  8746     "scope": "",
  8747     "rev": "fabf563a7c95a166b8d7b6efca11c8b4dc9d911f",
  8748     "name": "mathlib",
  8749     "manifestFile": "lake-manifest.json",
  8750     "inputRev": "v4.31.0",
  8751     "inherited": false,
  8752     "configFile": "lakefile.lean"},
  8753    {"url": "https://github.com/leanprover-community/plausible",
  8754     "type": "git",
  8755     "subDir": null,
  8756     "scope": "leanprover-community",
  8757     "rev": "63045536fe95024e6c18fc7b48e03f506701c5bc",
  8758     "name": "plausible",
  8759     "manifestFile": "lake-manifest.json",
  8760     "inputRev": "main",
  8761     "inherited": true,
  8762     "configFile": "lakefile.toml"},
  8763    {"url": "https://github.com/leanprover-community/LeanSearchClient",
  8764     "type": "git",
  8765     "subDir": null,
  8766     "scope": "leanprover-community",
  8767     "rev": "c5d5b8fe6e5158def25cd28eb94e4141ad97c843",
  8768     "name": "LeanSearchClient",
  8769     "manifestFile": "lake-manifest.json",
  8770     "inputRev": "main",
  8771     "inherited": true,
  8772     "configFile": "lakefile.toml"},
  8773    {"url": "https://github.com/leanprover-community/import-graph",
  8774     "type": "git",
  8775     "subDir": null,
  8776     "scope": "leanprover-community",
  8777     "rev": "5c7542ed018c78194f1e2b903eaf6a792b74c03d",
  8778     "name": "importGraph",
  8779     "manifestFile": "lake-manifest.json",
  8780     "inputRev": "main",
  8781     "inherited": true,
  8782     "configFile": "lakefile.toml"},
  8783    {"url": "https://github.com/leanprover-community/ProofWidgets4",
  8784     "type": "git",
  8785     "subDir": null,
  8786     "scope": "leanprover-community",
  8787     "rev": "24b0d9dc081c5423f8eec7e866c441e5184f29d9",
  8788     "name": "proofwidgets",
  8789     "manifestFile": "lake-manifest.json",
  8790     "inputRev": "main",
  8791     "inherited": true,
  8792     "configFile": "lakefile.lean"},
  8793    {"url": "https://github.com/leanprover-community/aesop",
  8794     "type": "git",
  8795     "subDir": null,
  8796     "scope": "leanprover-community",
  8797     "rev": "e3cb2f741431ce31bf73549fb52316a57368b06f",
  8798     "name": "aesop",
  8799     "manifestFile": "lake-manifest.json",
  8800     "inputRev": "master",
  8801     "inherited": true,
  8802     "configFile": "lakefile.toml"},
  8803    {"url": "https://github.com/leanprover-community/quote4",
  8804     "type": "git",
  8805     "subDir": null,
  8806     "scope": "leanprover-community",
  8807     "rev": "f46324995fca5f0483b742e4eb4daec7f4ee50d2",
  8808     "name": "Qq",
  8809     "manifestFile": "lake-manifest.json",
  8810     "inputRev": "master",
  8811     "inherited": true,
  8812     "configFile": "lakefile.toml"},
  8813    {"url": "https://github.com/leanprover-community/batteries",
  8814     "type": "git",
  8815     "subDir": null,
  8816     "scope": "leanprover-community",
  8817     "rev": "fa08db58b30eb033edcdab331bba000827f9f785",
  8818     "name": "batteries",
  8819     "manifestFile": "lake-manifest.json",
  8820     "inputRev": "main",
  8821     "inherited": true,
  8822     "configFile": "lakefile.toml"},
  8823    {"url": "https://github.com/leanprover/lean4-cli",
  8824     "type": "git",
  8825     "subDir": null,
  8826     "scope": "leanprover",
  8827     "rev": "92564e5770e4d09f2d86dfbf8ada1e9c715b384c",
  8828     "name": "Cli",
  8829     "manifestFile": "lake-manifest.json",
  8830     "inputRev": "v4.31.0",
  8831     "inherited": true,
  8832     "configFile": "lakefile.toml"}],
  8833   "name": "tgl_kernel",
  8834   "lakeDir": ".lake",
  8835   "fixedToolchain": false}
  8836  ''',
  8837      "README.md":
  8838  r'''# tgl_kernel — Formalização por kernel (v22 → v24)
  8839  
  8840  Projeto Lean 4 + mathlib que verifica **pelo kernel** os teoremas finitos da TGL
  8841  e o teorema **condicional** do canto contínuo, deixando **explicitamente aberta**
  8842  a construção de uma testemunha AQFT concreta. O `um.py` orquestra (invoca `lake`,
  8843  audita `#print axioms`), mas **não é o provador** — o kernel do Lean é.
  8844  
  8845  ## O ALVO NOMEADO — `TGL_FORM_EQUALS_CONTENT_WITNESS_THEOREM`
  8846  
  8847  O alvo do Stage 2 é um **TERMO**, nunca a existência proposicional:
  8848  
  8849  ```lean
  8850  def canonicalFullTGLWitness :
  8851      Σ W : TGLSpecificAQFTWitness, TGLModularRealization W := ...   -- NÃO construído
  8852  
  8853  theorem fullTGLWitness_exists : Nonempty FullTGLWitness :=
  8854    ⟨canonicalFullTGLWitness⟩                                        -- corolário, só assim
  8855  ```
  8856  
  8857  **A existência é CONSEQUÊNCIA do objeto construído, jamais substituta dele**
  8858  (`Nonempty` é `Prop`, apagável — esconderia o conteúdo dentro da prova).
  8859  É **proibido** provar `Nonempty` por qualquer via que não seja `⟨termo construído⟩`.
  8860  Selo: `NONEMPTY_IS_A_COROLLARY_OF_THE_CONSTRUCTED_WITNESS`.
  8861  
  8862  Camadas (v24, `TGL/ModularRealization.lean`): as obrigações modulares são **DADOS
  8863  + equações concretas** (`WedgeModularData` / `ContinuousCoreData` /
  8864  `ThreeLocksCoreData`), nunca campos-rótulo `: Prop`. A testemunha-base rígida é
  8865  **necessária, não suficiente** (`RIGID_WITNESS_IS_NECESSARY_NOT_SUFFICIENT`):
  8866  o teorema TGL é o par completo. O não-enunciável em mathlib (tipo III₁, conteúdo
  8867  geométrico de Bisognano–Wichmann) vive no **ledger externo** do `um.py`
  8868  (`KNOWN_EXTERNAL_NOT_KERNEL_FORMALIZED`) e migra para cá campo a campo quando
  8869  ganhar enunciado concreto — o teorema fecha quando o ledger esvazia.
  8870  Controles negativos (fora do build; veredito = returncode): `ProbeTrivial`,
  8871  `ProbeDegenerate`, `ProbeFiniteFullWitness`, `ProbePropOnlyModular`.
  8872  
  8873  ## Estado: STAGE 1 VERIFICADO PELO KERNEL
  8874  
  8875  `lake build` fecha limpo (Lean 4 v4.31.0 + mathlib) e `lake env lean TGL/Audit.lean`
  8876  reporta, para **todos** os teoremas obrigatórios:
  8877  
  8878  ```
  8879  depends on axioms: [propext, Classical.choice, Quot.sound]
  8880  TGL_KERNEL_BUILD_OK
  8881  FINITE_THREE_LOCKS_KERNEL_PROVED
  8882  CONTINUOUS_CORNER_IMPLICATION_KERNEL_PROVED
  8883  SPECIFIC_AQFT_WITNESS_CONSTRUCTED_BY_WEDGE_NET
  8884  ```
  8885  
  8886  > **ERRATA v304 (31/08/2026, ao lado):** ate a v134 a ultima linha era
  8887  > `SPECIFIC_AQFT_WITNESS_NOT_CONSTRUCTED`; desde a **v135** a testemunha esta
  8888  > **HABITADA** (`theSpecificAQFTWitness`, `TGLExt/WedgeNet.lean`) e a sentinela
  8889  > imprime o que esta acima. Este README dizia o contrario -- inclusive na copia
  8890  > publica -- e era a *frase falsa vivendo onde ela e lida*. O aberto que resta e
  8891  > a **REALIZACAO MODULAR** (`TGLModularRealization`): o habitante existe e ainda
  8892  > nao alimenta o canto continuo.
  8893  
  8894  Nenhum `sorryAx`, nenhum `Lean.trustCompiler`, nenhum axioma customizado `TGL.*`.
  8895  Disciplina inviolável, presente em todos os arquivos:
  8896  
  8897  - `set_option autoImplicit false` no topo de cada `.lean`;
  8898  - **nenhum** `sorry`, `admit`, `axiom`, `native_decide`, `Lean.trustCompiler`,
  8899    `unsafe`;
  8900  - as hipóteses do teorema contínuo são **campos de estrutura**, nunca axiomas
  8901    globais;
  8902  - a instância `theSpecificAQFTWitness` (v135) **habita** `TGLSpecificAQFTWitness`; a **realização modular** segue aberta (errata v304 — antes lia-se "nenhuma instância é construída").
  8903  
  8904  Se algum arquivo não compilar, o desenho fail-closed do `um.py` reporta
  8905  `TGL_KERNEL_FORMALIZATION_FAILED` — nada é dado como provado sem o kernel.
  8906  
  8907  ## Como construir
  8908  
  8909  ```bash
  8910  # 1) instalar o toolchain Lean/Lake (elan lê lean-toolchain = v4.31.0)
  8911  #    https://leanprover-community.github.io/get_started.html
  8912  # 2) baixar a mathlib fixada e o cache:
  8913  cd tgl_kernel
  8914  lake update
  8915  lake exe cache get        # (opcional) cache de .olean da mathlib, acelera muito
  8916  lake build
  8917  # 3) rodar a auditoria (sentinelas + #print axioms):
  8918  lake env lean TGL/Audit.lean
  8919  ```
  8920  
  8921  ## Teoremas verificados pelo kernel
  8922  
  8923  | Arquivo | Teorema | Estatuto |
  8924  |---|---|---|
  8925  | `HalfNat.lean` | `halfNat_of_selfConjugate`, `selfConjugate_halfNat_unique` | KERNEL / UNCONDITIONAL |
  8926  | `AreaScale.lean` | `eta_eq_one_over_two_kappa`, `newtonPlanck_equivalence`, `face_area_eq_G`, `halfNat_over_two_faces_eq_quarter` | KERNEL / UNCONDITIONAL (dadas as variáveis; `G` é variável, **não** derivado) |
  8927  | `FiniteThreeLocks.lean` | `H3L_isSelfAdjoint`, `H3L_quadratic_form`, `H3L_posSemidefinite`, `mem_ker_H3L_iff`, **`ker_H3L_eq_threeLocks`** | KERNEL / UNCONDITIONAL (dimensão finita) |
  8928  | `FiniteThreeLocks.lean` | `PF_isProjection`, `PF_isSelfAdjoint`, `PF_apply_mem`, `PF_eq_self_iff` | KERNEL / UNCONDITIONAL (`Submodule.starProjection`) |
  8929  | `FiniteThreeLocks.lean` | `normalizedCornerTrace_PF`, `equalConjugateFaces_halfTrace` | KERNEL (traço do canto = razão de dimensões) |
  8930  | `ContinuousCornerAbstract.lean` | `normalizedTrace_P_eq_one`, `equalFaces_normalizedTrace_half` | KERNEL / CONDITIONAL ON WITNESS |
  8931  | `SpecificAQFTWitness.lean` | `continuousCorner_of_witness`, `threeLocksCorner_of_witness` | KERNEL / CONDITIONAL (testemunha = **parâmetro**, sem instância) |
  8932  
  8933  Nota de método: a forma quadrática é enunciada em `RCLike.re` (real) e **não** com
  8934  coerção `ℝ→ℂ` — misturar `RCLike.ofReal` (do lemma) com `Complex.ofReal` (do
  8935  enunciado) produz dois átomos distintos e nenhum normalizador fecha. Ficar em ℝ
  8936  elimina o problema na raiz.
  8937  
  8938  ## O que NÃO é reivindicado
  8939  
  8940  - `import Mathlib` não prova Bisognano–Wichmann, Reeh–Schlieder nem a
  8941    classificação tipo `III₁` — esses são **[KNOWN/EXTERNAL]**, ainda não
  8942    formalizados neste projeto.
  8943  - O canto **finito** dos Three Locks é um teorema de **dimensão finita**; **não**
  8944    é uma prova de fator tipo `III₁`.
  8945  - `A(P_face)=ℓ_P² ⟺ κ_A=2G` é **equivalência**; `G` **não** é derivado.
  8946  - **Nenhuma** instância de `TGLSpecificAQFTWitness` é construída.
  8947  
  8948  ## O teorema aberto exato (o próximo alvo) *(ERRATA v304: o alvo mudou — o habitante existe desde a v135; o aberto é a realização modular, ver acima)*
  8949  
  8950  ```
  8951  TGL_SPECIFIC_AQFT_WITNESS_THEOREM :
  8952      Existe  W : TGLSpecificAQFTWitness
  8953      para a rede Haag–Kastler escalar livre massiva escolhida.
  8954  ```
  8955  
  8956  Selável apenas quando forem construídos no Lean: a rede; sua estrutura modular;
  8957  o core (crossed product); `H_3L` afiliado; a projeção espectral do zero; o traço
  8958  finito; a covariância de Poincaré; a localização; e o split modular. **Não
  8959  inventar uma testemunha. Não esconder o resíduo.** O kernel prova a implicação;
  8960  a matemática ainda deve construir o objeto.
  8961  ''',
  8962      "TGL.lean":
  8963  r'''import TGL.Basic
  8964  import TGL.HalfNat
  8965  import TGL.AreaScale
  8966  import TGL.FiniteThreeLocks
  8967  import TGL.ContinuousCornerAbstract
  8968  import TGL.SpecificAQFTWitness
  8969  import TGL.ModularRealization
  8970  import TGL.HalfNatFresnel
  8971  import TGL.VerbInhabitant
  8972  import TGL.TransportData
  8973  import TGL.NameIndex
  8974  import TGL.HalfNatJonesTower
  8975  import TGL.GravitonShadow
  8976  import TGL.NameRelation
  8977  import TGL.CoreSupport
  8978  import TGL.Audit
  8979  import TGL.Main
  8980  ''',
  8981      "TGLExt.lean":
  8982  ...,  # [EMBUTIDO] fonte Lean 4 · 74.326 B, sha256 6611be7c22323da0 · legível em: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt.lean
  8983      # ===== v339: ENTREGAS 063..066 (21 modulos) DA BANCADA CHATGPT (09/09/2026, noite) — 21 pedras =====
  8984      # 063: resposta Gibbs antes da fonte (protocolo misto; entropia = energia de referencia na ordem quadratica; fonte
  8985      # calculada da resposta; LIMITE LOCAL DE INTERACOES EXTENSIVAS); 065: estabilidade/resolucao finita do caracter,
  8986      # cotas de erro, metrica de Fisher-Lorentz selecionada, conservacao sigma; 066: sigma dos mesmos P, Gibbs assinado,
  8987      # esperanca negativa renormalizada, reconstrucao por dez limites. [INPUT]: lei de area, metrica, T. [OPEN]:
  8988      # correspondencia geral, realizacao interagente, anomalias, UV. 067..087 = matematica escrita [DERIVED], sem flags.
  8989      # Auditoria: 21/21 hashes da cadeia de recibos; recompilacao independente 21/21 trio; guarda; regra 3.
  8990      "TGLExt/TransverseGibbsResponse.lean":
  8991  r'''-- ---------------------------------------------------------------------
  8992  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
  8993  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
  8994  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
  8995  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
  8996  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
  8997  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
  8998  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
  8999  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
  9000  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
  9001  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
  9002  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
  9003  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
  9004  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
  9005  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
  9006  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
  9007  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
  9008  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
  9009  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
  9010  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
  9011  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
  9012  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
  9013  -- ---------------------------------------------------------------------
  9014  import TGLExt.RelativeEntropyFisherLimit
  9015  import TGLExt.PauliProbabilityModel
  9016  import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
  9017  import Mathlib.Analysis.SpecialFunctions.Sqrt
  9018  import Mathlib.Analysis.Calculus.ContDiff.Deriv
  9019  
  9020  set_option autoImplicit false
  9021  set_option maxHeartbeats 1500000
  9022  namespace ChatgptAudit.TransverseGibbs
  9023  open TGLExt ChatgptAudit ChatgptAudit.Micro021 ChatgptAudit.Observable035 Filter
  9024  open scoped Topology ContDiff
  9025  noncomputable section
  9026  
  9027  def susceptibility (k : ℝ) : ℝ :=
  9028    if k = 0 then 1 else Real.tanh |k| / |k|
  9029  
  9030  def transverseRadius (k s : ℝ) : ℝ := Real.sqrt (k^2+s^2)
  9031  
  9032  def radialFactor (k s : ℝ) : ℝ :=
  9033    Real.tanh (transverseRadius k s) / transverseRadius k s
  9034  
  9035  def transverseMagnetization (k s : ℝ) : ℝ :=
  9036    if k = 0 then Real.tanh s else s * radialFactor k s
  9037  
  9038  def transverseWeights (k s : ℝ) (i : Fin 2) : ℝ :=
  9039    (1 + signOutcome i * transverseMagnetization k s) / 2
  9040  
  9041  theorem tanh_smooth : ContDiff ℝ ∞ Real.tanh := by
  9042    have he : Real.tanh = fun x : ℝ => Real.sinh x / Real.cosh x :=
  9043      funext (fun x => Real.tanh_eq_sinh_div_cosh x)
  9044    rw [he]
  9045    exact Real.contDiff_sinh.div Real.contDiff_cosh (fun x => ne_of_gt (Real.cosh_pos x))
  9046  
  9047  theorem tanh_derivative (s : ℝ) :
  9048      HasDerivAt Real.tanh (1 / Real.cosh s ^ 2) s := by
  9049    have h := (Real.hasDerivAt_sinh s).div (Real.hasDerivAt_cosh s)
  9050      (ne_of_gt (Real.cosh_pos s))
  9051    convert! h using 1
  9052    · ext x
  9053      exact Real.tanh_eq_sinh_div_cosh x
  9054    · have he := Real.cosh_sq_sub_sinh_sq s
  9055      field_simp
  9056      nlinarith
  9057  
  9058  theorem radius_positive {k : ℝ} (hk : k ≠ 0) (s : ℝ) :
  9059      0 < transverseRadius k s := by
  9060    apply Real.sqrt_pos.2
  9061    have h := sq_pos_of_ne_zero hk
  9062    nlinarith [sq_nonneg s]
  9063  
  9064  theorem radius_zero (k : ℝ) : transverseRadius k 0 = |k| := by
  9065    simp [transverseRadius, Real.sqrt_sq_eq_abs]
  9066  
  9067  theorem radius_smooth {k : ℝ} (hk : k ≠ 0) :
  9068      ContDiff ℝ ∞ (transverseRadius k) := by
  9069    unfold transverseRadius
  9070    apply (contDiff_const.add (contDiff_id.pow 2)).sqrt
  9071    intro s
  9072    have h := sq_pos_of_ne_zero hk
  9073    nlinarith [sq_nonneg s]
  9074  
  9075  theorem radial_factor_smooth {k : ℝ} (hk : k ≠ 0) :
  9076      ContDiff ℝ ∞ (radialFactor k) :=
  9077    (tanh_smooth.comp (radius_smooth hk)).div (radius_smooth hk)
  9078      (fun s => ne_of_gt (radius_positive hk s))
  9079  
  9080  theorem radius_first_jet {k : ℝ} (hk : k ≠ 0) :
  9081      HasDerivAt (transverseRadius k) 0 0 := by
  9082    have h := (((hasDerivAt_id (0 : ℝ)).pow 2).const_add (k^2)).sqrt
  9083      (show k^2+(0 : ℝ)^2 ≠ 0 by simpa using pow_ne_zero 2 hk)
  9084    convert! h using 1
  9085    simp
  9086  
  9087  theorem radial_factor_first_jet {k : ℝ} (hk : k ≠ 0) :
  9088      HasDerivAt (radialFactor k) 0 0 := by
  9089    have hr := radius_first_jet hk
  9090    have ht := (tanh_derivative (transverseRadius k 0)).comp 0 hr
  9091    convert! ht.div hr (ne_of_gt (radius_positive hk 0)) using 1
  9092    simp
  9093  
  9094  theorem magnetization_smooth (k : ℝ) :
  9095      ContDiff ℝ ∞ (transverseMagnetization k) := by
  9096    change ContDiff ℝ ∞ (fun s => if k = 0 then Real.tanh s else s * radialFactor k s)
  9097    by_cases hk : k = 0
  9098    · simpa [transverseMagnetization, hk] using tanh_smooth
  9099    · simpa [transverseMagnetization, hk] using contDiff_id.mul (radial_factor_smooth hk)
  9100  
  9101  theorem magnetization_zero (k : ℝ) : transverseMagnetization k 0 = 0 := by
  9102    simp [transverseMagnetization]
  9103  
  9104  theorem magnetization_first_jet (k : ℝ) :
  9105      HasDerivAt (transverseMagnetization k) (susceptibility k) 0 := by
  9106    change HasDerivAt (fun s => if k = 0 then Real.tanh s else s * radialFactor k s)
  9107      (susceptibility k) 0
  9108    by_cases hk : k = 0
  9109    · simpa [transverseMagnetization, susceptibility, hk] using tanh_derivative 0
  9110    · have h := (hasDerivAt_id (0 : ℝ)).mul (radial_factor_first_jet hk)
  9111      simp only [hk, if_false]
  9112      convert! h using 1
  9113      simp [susceptibility, hk, radialFactor, radius_zero]
  9114  
  9115  theorem linear_factor_second_jet (f : ℝ → ℝ) (hf : ContDiff ℝ ∞ f)
  9116      (hz : HasDerivAt f 0 0) :
  9117      HasDerivAt (deriv (fun s => s*f s)) 0 0 := by
  9118    have hd : Differentiable ℝ f := hf.differentiable (by simp)
  9119    have hdd : Differentiable ℝ (deriv f) :=
  9120      (hf.of_le (show (2 : ℕ∞ω) ≤ ∞ by decide)).differentiable_deriv_two
  9121    have he : deriv (fun s => s*f s) = fun s => f s+s*deriv f s := by
  9122      funext s
  9123      have h := (hasDerivAt_id s).mul (hd s).hasDerivAt
  9124      convert! h.deriv using 1
  9125      simp
  9126    rw [he]
  9127    have h := hz.add ((hasDerivAt_id (0 : ℝ)).mul (hdd 0).hasDerivAt)
  9128    convert! h using 1
  9129    simp [hz.deriv]
  9130  
  9131  theorem tanh_second_jet : HasDerivAt (deriv Real.tanh) 0 0 := by
  9132    have he : deriv Real.tanh = fun s => 1 / Real.cosh s ^ 2 :=
  9133      funext (fun s => (tanh_derivative s).deriv)
  9134    rw [he]
  9135    have h := (hasDerivAt_const (0 : ℝ) (1 : ℝ)).div
  9136      ((Real.hasDerivAt_cosh 0).pow 2) (by norm_num)
  9137    convert! h using 1
  9138    simp
  9139  
  9140  theorem magnetization_second_jet (k : ℝ) :
  9141      HasDerivAt (deriv (transverseMagnetization k)) 0 0 := by
  9142    change HasDerivAt (deriv (fun s => if k = 0 then Real.tanh s else s * radialFactor k s)) 0 0
  9143    by_cases hk : k = 0
  9144    · simpa [transverseMagnetization, hk] using tanh_second_jet
  9145    · simpa [transverseMagnetization, hk] using
  9146        linear_factor_second_jet (radialFactor k) (radial_factor_smooth hk)
  9147          (radial_factor_first_jet hk)
  9148  
  9149  theorem magnetization_strict_bound (k s : ℝ) :
  9150      |transverseMagnetization k s| < 1 := by
  9151    by_cases hk : k = 0
  9152    · simpa [transverseMagnetization, hk] using Real.abs_tanh_lt_one s
  9153    · have hr := radius_positive hk s
  9154      have hs : |s| ≤ transverseRadius k s := by
  9155        have he : transverseRadius k s ^ 2 = k^2+s^2 := by
  9156          exact Real.sq_sqrt (add_nonneg (sq_nonneg k) (sq_nonneg s))
  9157        nlinarith [sq_abs s, abs_nonneg s, sq_nonneg k]
  9158      simp only [transverseMagnetization, hk, if_false, radialFactor,
  9159        abs_mul, abs_div, abs_of_pos hr]
  9160      calc
  9161        |s| * (|Real.tanh (transverseRadius k s)| / transverseRadius k s) =
  9162            (|s| / transverseRadius k s) * |Real.tanh (transverseRadius k s)| := by ring
  9163        _ ≤ 1 * |Real.tanh (transverseRadius k s)| :=
  9164          mul_le_mul_of_nonneg_right ((div_le_one hr).2 hs) (abs_nonneg _)
  9165        _ < 1 := by simpa using Real.abs_tanh_lt_one (transverseRadius k s)
  9166  
  9167  theorem weights_smooth (k : ℝ) (i : Fin 2) :
  9168      ContDiff ℝ ∞ (fun s => transverseWeights k s i) :=
  9169    (contDiff_const.add (contDiff_const.mul (magnetization_smooth k))).div_const 2
  9170  
  9171  theorem weights_normalized (k s : ℝ) : ∑ i, transverseWeights k s i = 1 := by
  9172    simp [Fin.sum_univ_two, transverseWeights, signOutcome]
  9173    ring
  9174  
  9175  theorem weights_interior (k s : ℝ) (i : Fin 2) :
  9176      0 < transverseWeights k s i ∧ transverseWeights k s i < 1 := by
  9177    have h := abs_lt.mp (magnetization_strict_bound k s)
  9178    fin_cases i <;> norm_num [transverseWeights, signOutcome] <;> constructor <;> linarith
  9179  
  9180  theorem weights_zero (k : ℝ) (i : Fin 2) :
  9181      transverseWeights k 0 i = 1/2 := by
  9182    simp [transverseWeights, magnetization_zero]
  9183  
  9184  theorem weights_first_jet (k : ℝ) (i : Fin 2) :
  9185      HasDerivAt (fun s => transverseWeights k s i)
  9186        (signOutcome i * susceptibility k / 2) 0 := by
  9187    simpa [transverseWeights] using
  9188      (((magnetization_first_jet k).const_mul (signOutcome i)).const_add 1).div_const 2
  9189  
  9190  def responseWeights (k velocity t : ℝ) : Fin 2 → ℝ :=
  9191    transverseWeights k (velocity*t)
  9192  
  9193  theorem response_weights_smooth (k velocity : ℝ) (i : Fin 2) :
  9194      ContDiff ℝ ∞ (fun t => responseWeights k velocity t i) :=
  9195    (weights_smooth k i).comp (contDiff_const.mul contDiff_id)
  9196  
  9197  def responseCurve (k velocity : ℝ) : DiagonalStateCurve (fun _ : Fin 2 => (1/2 : ℝ)) where
  9198    weights := responseWeights k velocity
  9199    tangent := fun t i => deriv (fun s => responseWeights k velocity s i) t
  9200    at_zero := by intro i; simpa [responseWeights] using weights_zero k i
  9201    trace_one := fun t => weights_normalized k (velocity*t)
  9202    derivative_zero := fun i =>
  9203      ((response_weights_smooth k velocity i).differentiable (by simp) 0).hasDerivAt
  9204    derivative_past := Filter.Eventually.of_forall (fun t i =>
  9205      ((response_weights_smooth k velocity i).differentiable (by simp) t).hasDerivAt)
  9206    tangent_continuous := fun i =>
  9207      ((response_weights_smooth k velocity i).continuous_deriv (by simp)).continuousAt
  9208  
  9209  theorem response_first_jet (k velocity : ℝ) (i : Fin 2) :
  9210      HasDerivAt (fun t => responseWeights k velocity t i)
  9211        (velocity * signOutcome i * susceptibility k / 2) 0 := by
  9212    have ho : HasDerivAt (fun s => transverseWeights k s i)
  9213        (signOutcome i * susceptibility k / 2) (velocity * (0 : ℝ)) := by
  9214      simpa using weights_first_jet k i
  9215    have h := ho.comp 0 ((hasDerivAt_id (0 : ℝ)).const_mul velocity)
  9216    convert! h using 1
  9217    ring
  9218  
  9219  theorem response_tangent_zero (k velocity : ℝ) (i : Fin 2) :
  9220      (responseCurve k velocity).tangent 0 i =
  9221        velocity * signOutcome i * susceptibility k / 2 :=
  9222    (response_first_jet k velocity i).deriv
  9223  
  9224  theorem response_fisher (k velocity : ℝ) :
  9225      diagonalFisher (fun _ : Fin 2 => (1/2 : ℝ))
  9226        ((responseCurve k velocity).tangent 0) = (susceptibility k * velocity)^2 := by
  9227    simp [diagonalFisher, Fin.sum_univ_two, response_tangent_zero, signOutcome]
  9228    ring
  9229  
  9230  theorem response_relative_entropy_limit (k velocity : ℝ) :
  9231      Tendsto (fun t => diagonalRelativeEntropy (responseWeights k velocity t)
  9232        (fun _ : Fin 2 => (1/2 : ℝ)) / t^2) (𝓝[<] 0)
  9233        (𝓝 ((susceptibility k * velocity)^2 / 2)) := by
  9234    have h := relative_entropy_curve_quadratic_limit (responseCurve k velocity)
  9235      (by intro i; norm_num)
  9236    rw [response_fisher] at h
  9237    exact h
  9238  
  9239  theorem uniform_modular_increment_zero (k velocity t : ℝ) :
  9240      modularIncrement (fun _ : Fin 2 => (1/2 : ℝ)) (responseWeights k velocity t) = 0 := by
  9241    simp [modularIncrement, Fin.sum_univ_two, responseWeights, transverseWeights, signOutcome]
  9242    ring
  9243  
  9244  theorem entropy_response_identity (k velocity t : ℝ) :
  9245      finiteEntropy (responseWeights k velocity t) -
  9246        finiteEntropy (fun _ : Fin 2 => (1/2 : ℝ)) =
  9247        -diagonalRelativeEntropy (responseWeights k velocity t)
  9248          (fun _ : Fin 2 => (1/2 : ℝ)) := by
  9249    rw [relative_entropy_identity, uniform_modular_increment_zero]
  9250    ring
  9251  
  9252  theorem response_entropy_quadratic_limit (k velocity : ℝ) :
  9253      Tendsto (fun t => (finiteEntropy (responseWeights k velocity t) -
  9254        finiteEntropy (fun _ : Fin 2 => (1/2 : ℝ))) / t^2) (𝓝[<] 0)
  9255        (𝓝 (-((susceptibility k * velocity)^2 / 2))) := by
  9256    simpa only [entropy_response_identity, neg_div] using
  9257      (response_relative_entropy_limit k velocity).neg
  9258  
  9259  #print axioms susceptibility
  9260  #print axioms transverseRadius
  9261  #print axioms radialFactor
  9262  #print axioms transverseMagnetization
  9263  #print axioms transverseWeights
  9264  #print axioms tanh_smooth
  9265  #print axioms tanh_derivative
  9266  #print axioms radius_positive
  9267  #print axioms radius_zero
  9268  #print axioms radius_smooth
  9269  #print axioms radial_factor_smooth
  9270  #print axioms radius_first_jet
  9271  #print axioms radial_factor_first_jet
  9272  #print axioms magnetization_smooth
  9273  #print axioms magnetization_zero
  9274  #print axioms magnetization_first_jet
  9275  #print axioms linear_factor_second_jet
  9276  #print axioms tanh_second_jet
  9277  #print axioms magnetization_second_jet
  9278  #print axioms magnetization_strict_bound
  9279  #print axioms weights_smooth
  9280  #print axioms weights_normalized
  9281  #print axioms weights_interior
  9282  #print axioms weights_zero
  9283  #print axioms weights_first_jet
  9284  #print axioms responseWeights
  9285  #print axioms response_weights_smooth
  9286  #print axioms responseCurve
  9287  #print axioms response_first_jet
  9288  #print axioms response_tangent_zero
  9289  #print axioms response_fisher
  9290  #print axioms response_relative_entropy_limit
  9291  #print axioms uniform_modular_increment_zero
  9292  #print axioms entropy_response_identity
  9293  #print axioms response_entropy_quadratic_limit
  9294  end
  9295  end ChatgptAudit.TransverseGibbs
  9296  ''',
  9297      "TGLExt/ProbeResponseRecord.lean":
  9298  r'''-- ---------------------------------------------------------------------
  9299  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
  9300  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
  9301  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
  9302  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
  9303  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
  9304  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
  9305  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
  9306  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
  9307  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
  9308  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
  9309  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
  9310  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
  9311  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
  9312  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
  9313  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
  9314  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
  9315  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
  9316  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
  9317  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
  9318  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
  9319  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
  9320  -- ---------------------------------------------------------------------
  9321  import TGLExt.GravitationalResponseRecord
  9322  import TGLExt.FiniteCoherentSources
  9323  
  9324  set_option autoImplicit false
  9325  set_option maxHeartbeats 1500000
  9326  namespace ChatgptAudit.ProbeSource
  9327  open Matrix Filter Topology Set TGLExt ChatgptAudit
  9328    ChatgptAudit.Coherent023 ChatgptAudit.FiniteCoherentSource
  9329    ChatgptAudit.GravitationalRecord ChatgptAudit.GeneralMetric
  9330    ChatgptAudit.AngularTensorCodec ChatgptAudit.FullSourceResponse
  9331    ChatgptAudit.SignedCoverage ChatgptAudit.FiniteResponseRecord
  9332  open scoped ContDiff
  9333  noncomputable section
  9334  variable {J : Type} [Fintype J] {U : Set Coordinate4}
  9335  
  9336  def responseCoupling (slope : ℝ) : ℝ := slope^2/(2*Real.pi)
  9337  
  9338  def probeEntropyResponse (slope : J → ℝ) (w : J → Coordinate4) (d : Coordinate4) : ℝ :=
  9339    ∑ j, -(slope j * covectorRead (w j) d)^2/2
  9340  
  9341  def probeResponseTensor (slope : J → ℝ) (w : J → Coordinate4) : Tensor4 :=
  9342    ∑ j, responseCoupling (slope j) • Matrix.vecMulVec (w j) (w j)
  9343  
  9344  theorem response_coupling_nonnegative (slope : ℝ) : 0 ≤ responseCoupling slope := by
  9345    unfold responseCoupling
  9346    positivity
  9347  
  9348  theorem response_coupling_positive (slope : ℝ) (hs : slope ≠ 0) :
  9349      0 < responseCoupling slope := by
  9350    unfold responseCoupling
  9351    positivity
  9352  
  9353  theorem probe_response_nonpositive (slope : J → ℝ) (w : J → Coordinate4) (d : Coordinate4) :
  9354      probeEntropyResponse slope w d ≤ 0 := by
  9355    exact Finset.sum_nonpos (fun j _ => div_nonpos_of_nonpos_of_nonneg (neg_nonpos.mpr (sq_nonneg _)) (by norm_num))
  9356  
  9357  theorem probe_tensor_symmetric (slope : J → ℝ) (w : J → Coordinate4) :
  9358      (probeResponseTensor slope w)ᵀ=probeResponseTensor slope w := by
  9359    simp only [probeResponseTensor,Matrix.transpose_sum,Matrix.transpose_smul,outer_tensor_symmetric]
  9360  
  9361  theorem probe_tensor_quad (slope : J → ℝ) (w : J → Coordinate4) (d : Coordinate4) :
  9362      tensorQuad (probeResponseTensor slope w) d=
  9363        ∑ j, responseCoupling (slope j)*(covectorRead (w j) d)^2 := by
  9364    simp only [probeResponseTensor,tensorQuad,Matrix.sum_mulVec,dotProduct_sum,
  9365      Matrix.smul_mulVec,dotProduct_smul,smul_eq_mul]
  9366    change (∑ j, responseCoupling (slope j)*tensorQuad (Matrix.vecMulVec (w j) (w j)) d)=_
  9367    simp only [outer_tensor_quad]
  9368  
  9369  theorem normalized_probe_response (slope : J → ℝ) (w : J → Coordinate4) (d : Coordinate4) :
  9370      probeEntropyResponse slope w d/(-Real.pi)=tensorQuad (probeResponseTensor slope w) d := by
  9371    rw [probeEntropyResponse,Finset.sum_div,probe_tensor_quad]
  9372    apply Finset.sum_congr rfl
  9373    intro j _
  9374    unfold responseCoupling
  9375    field_simp [Real.pi_ne_zero]
  9376  
  9377  theorem ten_probes_reconstruct_response (slope : J → ℝ) (w : J → Coordinate4) :
  9378      decodeResponse (normalizedSamples (sampleResponse (probeEntropyResponse slope w)))=
  9379        probeResponseTensor slope w := by
  9380    rw [normalized_sample_response]
  9381    exact finite_response_reconstructs_given_tensor _ _ (probe_tensor_symmetric slope w)
  9382      (normalized_probe_response slope w)
  9383  
  9384  theorem trace_reverse_scaled_outer (g gi : Tensor4) (w : Coordinate4) (c : ℝ) :
  9385      traceReverse g gi (c • Matrix.vecMulVec w w)=covectorStress g gi w c := by
  9386    simp only [traceReverse,Matrix.mul_smul,Matrix.trace_smul,trace_outer_is_quad,covectorStress]
  9387    ext i j
  9388    simp only [Matrix.sub_apply,Matrix.smul_apply,smul_eq_mul]
  9389    ring
  9390  
  9391  theorem ten_probes_reconstruct_source (g gi : Tensor4) (slope : J → ℝ) (w : J → Coordinate4) :
  9392      decodeSource g gi (sampleResponse (probeEntropyResponse slope w))=
  9393        ∑ j, covectorStress g gi (w j) (responseCoupling (slope j)) := by
  9394    rw [decodeSource,ten_probes_reconstruct_response,probeResponseTensor,trace_reverse_sum]
  9395    apply Finset.sum_congr rfl
  9396    intro j _
  9397    exact trace_reverse_scaled_outer g gi (w j) _
  9398  
  9399  theorem probe_response_samples_smooth (slope : J → ℝ) (w : J → CovectorField4)
  9400      (hw : ∀ j, SmoothVectorOn U (w j)) (i : Fin 10) :
  9401      ContDiffOn ℝ ∞ (fun x => sampleResponse (probeEntropyResponse slope (fun j => w j x)) i) U := by
  9402    simp only [sampleResponse,probeEntropyResponse]
  9403    apply ContDiffOn.sum
  9404    intro j _
  9405    have hr : ContDiffOn ℝ ∞ (fun x => covectorRead (w j x) (probeDirections i)) U := by
  9406      simp only [covectorRead,dotProduct]
  9407      apply ContDiffOn.sum
  9408      intro a _
  9409      exact (hw j a).mul contDiffOn_const
  9410    exact ((contDiffOn_const.mul hr).pow 2).neg.div_const 2
  9411  
  9412  def probeRecord (metric : LorentzProbabilityRecord U) (slope : J → ℝ)
  9413      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j)) :
  9414      GravitationalResponseRecord U where
  9415    metric := metric
  9416    responses := fun x => sampleResponse (probeEntropyResponse slope (fun j => w j x))
  9417    smooth_responses := probe_response_samples_smooth slope w hw
  9418  
  9419  theorem probe_record_metric (metric : LorentzProbabilityRecord U) (slope : J → ℝ)
  9420      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j)) :
  9421      recordMetric (probeRecord metric slope w hw)=decodeRecord metric.data := rfl
  9422  
  9423  theorem probe_record_source (metric : LorentzProbabilityRecord U) (slope : J → ℝ)
  9424      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j)) :
  9425      recordSource (probeRecord metric slope w hw)=
  9426        finiteCovectorStressField (decodeRecord metric.data) (metricInverse (decodeRecord metric.data))
  9427          w (fun _ => 1) (fun j => responseCoupling (slope j)) := by
  9428    funext x
  9429    change decodeSource _ _ (sampleResponse (probeEntropyResponse slope (fun j => w j x)))=_
  9430    rw [ten_probes_reconstruct_source]
  9431    simp only [finiteCovectorStressField,one_smul,covectorStressField,probe_record_metric]
  9432  
  9433  theorem probe_record_null_response (metric : LorentzProbabilityRecord U) (slope : J → ℝ)
  9434      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j)) (x d : Coordinate4)
  9435      (hn : tensorQuad (decodeRecord metric.data x) d=0) :
  9436      probeEntropyResponse slope (fun j => w j x) d=
  9437        -Real.pi*tensorQuad (recordSource (probeRecord metric slope w hw) x) d := by
  9438    rw [probe_record_source,finite_covector_stress_null _ _ _ _ _ x d hn]
  9439    simp only [one_mul,Finset.mul_sum,probeEntropyResponse]
  9440    apply Finset.sum_congr rfl
  9441    intro j _
  9442    unfold responseCoupling
  9443    field_simp [Real.pi_ne_zero]
  9444  
  9445  theorem probe_record_null_nonnegative (metric : LorentzProbabilityRecord U) (slope : J → ℝ)
  9446      (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j)) (x d : Coordinate4)
  9447      (hn : tensorQuad (decodeRecord metric.data x) d=0) :
  9448      0 ≤ tensorQuad (recordSource (probeRecord metric slope w hw) x) d := by
  9449    rw [probe_record_source]
  9450    exact finite_covector_stress_null_nonnegative _ _ _ _ _ x d hn
  9451      (fun j => by simpa using response_coupling_nonnegative (slope j))
  9452  
  9453  theorem probe_record_conserved (hU : IsOpen U) (metric : LorentzProbabilityRecord U)
  9454      (slope : J → ℝ) (w : J → CovectorField4) (hw : ∀ j, SmoothVectorOn U (w j))
  9455      (hc : ∀ j, ClosedCovectorOn U (w j))
  9456      (hwave : ∀ j, CovectorWaveOn U (metricInverse (decodeRecord metric.data))
  9457        (leviCivitaField (decodeRecord metric.data) (metricInverse (decodeRecord metric.data))) (w j)) :
  9458      ∀ x∈U, ∀ a, tensorFieldDivergence (metricInverse (decodeRecord metric.data))
  9459        (leviCivitaField (decodeRecord metric.data) (metricInverse (decodeRecord metric.data)))
  9460          (recordSource (probeRecord metric slope w hw)) x a=0 := by
  9461    rw [probe_record_source]
  9462    let g := decodeRecord metric.data
  9463    let gi := metricInverse g
  9464    have hg : SmoothMatrixOn U g := decoded_record_smooth metric.data
  9465    have hgi : SmoothMatrixOn U gi := constructed_metric_inverse_smooth U g hg metric.lorentz
  9466    have hs : ∀ x∈U, (g x)ᵀ=g x := fun x hx => lorentz_metric_symmetric _ (metric.lorentz x hx)
  9467    have hl : ∀ x∈U, gi x*g x=1 := fun x hx => constructed_metric_inverse_left g x (metric.lorentz x hx)
  9468    have hr : ∀ x∈U, g x*gi x=1 := fun x hx => constructed_metric_inverse_right g x (metric.lorentz x hx)
  9469    exact finite_covector_stress_conserved U hU g gi (leviCivitaField g gi) w
  9470      (fun _ => 1) (fun j => responseCoupling (slope j)) hg hgi hw
  9471      (levi_civita_field_metric_compatible U hU g gi hs hl hr) hs hl hr
  9472      (levi_civita_field_torsion_free U hU g gi hs) hc hwave
  9473  
  9474  #print axioms responseCoupling
  9475  #print axioms probeEntropyResponse
  9476  #print axioms probeResponseTensor
  9477  #print axioms response_coupling_nonnegative
  9478  #print axioms response_coupling_positive
  9479  #print axioms probe_response_nonpositive
  9480  #print axioms probe_tensor_symmetric
  9481  #print axioms probe_tensor_quad
  9482  #print axioms normalized_probe_response
  9483  #print axioms ten_probes_reconstruct_response
  9484  #print axioms trace_reverse_scaled_outer
  9485  #print axioms ten_probes_reconstruct_source
  9486  #print axioms probe_response_samples_smooth
  9487  #print axioms probeRecord
  9488  #print axioms probe_record_metric
  9489  #print axioms probe_record_source
  9490  #print axioms probe_record_null_response
  9491  #print axioms probe_record_null_nonnegative
  9492  #print axioms probe_record_conserved
  9493  end
  9494  end ChatgptAudit.ProbeSource
  9495  ''',
  9496      "TGLExt/FiniteCommutatorEvolution.lean":
  9497  r'''-- ---------------------------------------------------------------------
  9498  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
  9499  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
  9500  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
  9501  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
  9502  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
  9503  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
  9504  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
  9505  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
  9506  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
  9507  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
  9508  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
  9509  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
  9510  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
  9511  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
  9512  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
  9513  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
  9514  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
  9515  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
  9516  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
  9517  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
  9518  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
  9519  -- ---------------------------------------------------------------------
  9520  import TGLExt.BondLocalityEstimates
  9521  import TGLExt.UnitaryDuhamel
  9522  import Mathlib.Analysis.Normed.Operator.Mul
  9523  import Mathlib.Topology.Algebra.InfiniteSum.Module
  9524  
  9525  set_option autoImplicit false
  9526  set_option maxHeartbeats 1200000
  9527  set_option synthInstance.maxHeartbeats 200000
  9528  namespace ChatgptAudit.FiniteCommutatorSeries
  9529  open TGLExt NormedSpace ChatgptAudit.BondLocality ChatgptAudit.UnitaryDuhamel
  9530  noncomputable section
  9531  open scoped Nat
  9532  
  9533  local instance operatorRationalAlgebra (P : SiteProfile) : NormedAlgebra ℚ (BondOperator P) :=
  9534    NormedAlgebra.restrictScalars ℚ ℂ _
  9535  
  9536  local instance operatorRationalTower (P : SiteProfile) : IsScalarTower ℚ ℂ (BondOperator P) :=
  9537    IsScalarTower.restrictScalars ℚ ℂ _
  9538  
  9539  abbrev SuperOperator (P : SiteProfile) := BondOperator P →L[ℂ] BondOperator P
  9540  
  9541  local instance superRationalAlgebra (P : SiteProfile) : NormedAlgebra ℚ (SuperOperator P) :=
  9542    NormedAlgebra.restrictScalars ℚ ℂ _
  9543  
  9544  local instance superRationalTower (P : SiteProfile) : IsScalarTower ℚ ℂ (SuperOperator P) where
  9545    smul_assoc r z F := by
  9546      apply ContinuousLinearMap.ext
  9547      intro A
  9548      exact smul_assoc r z (F A)
  9549  
  9550  local instance superTopologicalRing (P : SiteProfile) : IsTopologicalRing (SuperOperator P) :=
  9551    @NonUnitalSeminormedRing.toIsTopologicalRing (SuperOperator P) inferInstance
  9552  
  9553  def leftMultiplier {P : SiteProfile} (H : BondOperator P) : SuperOperator P :=
  9554    ContinuousLinearMap.mul ℂ (BondOperator P) H
  9555  
  9556  def rightMultiplier {P : SiteProfile} (H : BondOperator P) : SuperOperator P :=
  9557    (ContinuousLinearMap.mul ℂ (BondOperator P)).flip H
  9558  
  9559  theorem left_multiplier_apply {P : SiteProfile} (H A : BondOperator P) :
  9560      leftMultiplier H A = H * A := rfl
  9561  
  9562  theorem right_multiplier_apply {P : SiteProfile} (H A : BondOperator P) :
  9563      rightMultiplier H A = A * H := rfl
  9564  
  9565  theorem left_multiplier_power_apply {P : SiteProfile} (H A : BondOperator P) (k : ℕ) :
  9566      (leftMultiplier H ^ k) A = H ^ k * A := by
  9567    induction k with
  9568    | zero => simp
  9569    | succ k ih =>
  9570        rw [pow_succ',mul_apply_eq_comp,left_multiplier_apply,ih,pow_succ']
  9571        exact (mul_assoc _ _ _).symm
  9572  
  9573  theorem right_multiplier_power_apply {P : SiteProfile} (H A : BondOperator P) (k : ℕ) :
  9574      (rightMultiplier H ^ k) A = A * H ^ k := by
  9575    induction k with
  9576    | zero => simp
  9577    | succ k ih =>
  9578        rw [pow_succ',mul_apply_eq_comp,right_multiplier_apply,ih,pow_succ]
  9579        exact mul_assoc _ _ _
  9580  
  9581  theorem multipliers_commute {P : SiteProfile} (H K : BondOperator P) :
  9582      Commute (leftMultiplier H) (rightMultiplier K) := by
  9583    apply ContinuousLinearMap.ext
  9584    intro A
  9585    exact (mul_assoc H A K).symm
  9586  
  9587  theorem exp_left_multiplier_apply {P : SiteProfile} (H A : BondOperator P) :
  9588      (NormedSpace.exp (leftMultiplier H)) A = NormedSpace.exp H * A := by
  9589    have hs := (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℂ) (leftMultiplier H)).mapL
  9590      (ContinuousLinearMap.apply ℂ (BondOperator P) A)
  9591    have ht := (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℂ) H).mapL (rightMultiplier A)
  9592    simp only [ContinuousLinearMap.apply_apply,smul_apply,
  9593      left_multiplier_power_apply] at hs
  9594    simp only [map_smul,right_multiplier_apply] at ht
  9595    exact hs.unique ht
  9596  
  9597  theorem exp_right_multiplier_apply {P : SiteProfile} (H A : BondOperator P) :
  9598      (NormedSpace.exp (rightMultiplier H)) A = A * NormedSpace.exp H := by
  9599    have hs := (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℂ) (rightMultiplier H)).mapL
  9600      (ContinuousLinearMap.apply ℂ (BondOperator P) A)
  9601    have ht := (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℂ) H).mapL (leftMultiplier A)
  9602    simp only [ContinuousLinearMap.apply_apply,smul_apply,
  9603      right_multiplier_power_apply] at hs
  9604    simp only [map_smul,left_multiplier_apply] at ht
  9605    exact hs.unique ht
  9606  
  9607  def bracketOperator {P : SiteProfile} (H : BondOperator P) : SuperOperator P :=
  9608    leftMultiplier H - rightMultiplier H
  9609  
  9610  theorem bracket_operator_apply {P : SiteProfile} (H A : BondOperator P) :
  9611      bracketOperator H A = operatorBracket H A := rfl
  9612  
  9613  theorem scaled_bracket_split {P : SiteProfile} (H : BondOperator P) (z : ℂ) :
  9614      z • bracketOperator H = leftMultiplier (z • H) + rightMultiplier ((-z) • H) := by
  9615    apply ContinuousLinearMap.ext
  9616    intro A
  9617    change z • (H * A - A * H) = (z • H) * A + A * ((-z) • H)
  9618    simp only [smul_mul_assoc,mul_smul_comm,neg_smul,mul_neg,sub_eq_add_neg,smul_add,smul_neg]
  9619  
  9620  theorem exp_scaled_bracket_apply {P : SiteProfile} (H A : BondOperator P) (z : ℂ) :
  9621      (NormedSpace.exp (z • bracketOperator H)) A =
  9622        NormedSpace.exp (z • H) * A * NormedSpace.exp ((-z) • H) := by
  9623    have he : NormedSpace.exp (leftMultiplier (z • H) + rightMultiplier ((-z) • H)) =
  9624        NormedSpace.exp (leftMultiplier (z • H)) *
  9625          NormedSpace.exp (rightMultiplier ((-z) • H)) :=
  9626      NormedSpace.exp_add_of_commute (𝔸 := SuperOperator P)
  9627        (multipliers_commute (z • H) ((-z) • H))
  9628    rw [scaled_bracket_split,he,
  9629      mul_apply_eq_comp,exp_right_multiplier_apply,exp_left_multiplier_apply]
  9630    exact (mul_assoc _ _ _).symm
  9631  
  9632  theorem cutoff_scaled_bracket_power {P : SiteProfile} (D : BondInteractionData P)
  9633      (N : ℕ) (A : BondOperator P) (z : ℂ) (k : ℕ) :
  9634      ((z • bracketOperator (cutoffHamiltonian D N)) ^ k) A =
  9635        z ^ k • iteratedCutoffBracket D N A k := by
  9636    induction k with
  9637    | zero => simp [iteratedCutoffBracket]
  9638    | succ k ih =>
  9639        rw [pow_succ',mul_apply_eq_comp,smul_apply,ih,
  9640          map_smul,bracket_operator_apply,cutoff_hamiltonian_bracket,smul_smul]
  9641        rw [pow_succ',iteratedCutoffBracket]
  9642  
  9643  theorem cutoff_conjugation_hasSum {P : SiteProfile} (D : BondInteractionData P)
  9644      (N : ℕ) (A : BondOperator P) (z : ℂ) :
  9645      HasSum (fun k => (z ^ k / (k.factorial : ℂ)) • iteratedCutoffBracket D N A k)
  9646        (NormedSpace.exp (z • cutoffHamiltonian D N) * A *
  9647          NormedSpace.exp ((-z) • cutoffHamiltonian D N)) := by
  9648    have hs := (NormedSpace.exp_series_hasSum_exp' (𝕂 := ℂ)
  9649        (z • bracketOperator (cutoffHamiltonian D N))).mapL
  9650          (ContinuousLinearMap.apply ℂ (BondOperator P) A)
  9651    simpa only [ContinuousLinearMap.apply_apply,smul_apply,
  9652      cutoff_scaled_bracket_power,exp_scaled_bracket_apply,smul_smul,div_eq_mul_inv,mul_comm] using hs
  9653  
  9654  def finiteEvolution {P : SiteProfile} (D : BondInteractionData P)
  9655      (N : ℕ) (t : ℝ) (A : BondOperator P) : BondOperator P :=
  9656    evolution (cutoffHamiltonian D N) t * A * evolution (cutoffHamiltonian D N) (-t)
  9657  
  9658  theorem finite_evolution_hasSum {P : SiteProfile} (D : BondInteractionData P)
  9659      (N : ℕ) (A : BondOperator P) (t : ℝ) :
  9660      HasSum (fun k => (((t : ℂ) * Complex.I) ^ k / (k.factorial : ℂ)) •
  9661        iteratedCutoffBracket D N A k) (finiteEvolution D N t A) := by
  9662    simpa only [finiteEvolution,evolution,Complex.ofReal_neg,neg_mul] using
  9663      cutoff_conjugation_hasSum D N A ((t : ℂ) * Complex.I)
  9664  
  9665  theorem finite_evolution_eq_tsum {P : SiteProfile} (D : BondInteractionData P)
  9666      (N : ℕ) (A : BondOperator P) (t : ℝ) :
  9667      finiteEvolution D N t A =
  9668        ∑' k, (((t : ℂ) * Complex.I) ^ k / (k.factorial : ℂ)) •
  9669          iteratedCutoffBracket D N A k :=
  9670    (finite_evolution_hasSum D N A t).tsum_eq.symm
  9671  
  9672  theorem finite_evolution_series_summable {P : SiteProfile} (D : BondInteractionData P)
  9673      (N : ℕ) (A : BondOperator P) (t : ℝ) :
  9674      Summable (fun k => (((t : ℂ) * Complex.I) ^ k / (k.factorial : ℂ)) •
  9675        iteratedCutoffBracket D N A k) :=
  9676    (finite_evolution_hasSum D N A t).summable
  9677  
  9678  theorem finite_evolution_isometry {P : SiteProfile} (D : BondInteractionData P)
  9679      (N : ℕ) (t : ℝ) (A : BondOperator P) :
  9680      ‖finiteEvolution D N t A‖ = ‖A‖ := by
  9681    unfold finiteEvolution
  9682    rw [CStarRing.norm_mul_mem_unitary _
  9683        (evolution_unitary _ (cutoff_hamiltonian_selfadjoint D N) (-t)),
  9684      CStarRing.norm_mem_unitary_mul _
  9685        (evolution_unitary _ (cutoff_hamiltonian_selfadjoint D N) t)]
  9686  
  9687  #print axioms operatorRationalAlgebra
  9688  #print axioms operatorRationalTower
  9689  #print axioms SuperOperator
  9690  #print axioms superRationalAlgebra
  9691  #print axioms superRationalTower
  9692  #print axioms superTopologicalRing
  9693  #print axioms leftMultiplier
  9694  #print axioms rightMultiplier
  9695  #print axioms left_multiplier_apply
  9696  #print axioms right_multiplier_apply
  9697  #print axioms left_multiplier_power_apply
  9698  #print axioms right_multiplier_power_apply
  9699  #print axioms multipliers_commute
  9700  #print axioms exp_left_multiplier_apply
  9701  #print axioms exp_right_multiplier_apply
  9702  #print axioms bracketOperator
  9703  #print axioms bracket_operator_apply
  9704  #print axioms scaled_bracket_split
  9705  #print axioms exp_scaled_bracket_apply
  9706  #print axioms cutoff_scaled_bracket_power
  9707  #print axioms cutoff_conjugation_hasSum
  9708  #print axioms finiteEvolution
  9709  #print axioms finite_evolution_hasSum
  9710  #print axioms finite_evolution_eq_tsum
  9711  #print axioms finite_evolution_series_summable
  9712  #print axioms finite_evolution_isometry
  9713  end
  9714  end ChatgptAudit.FiniteCommutatorSeries
  9715  ''',
  9716      "TGLExt/MixedQuadraticGibbsResponse.lean":
  9717  r'''-- ---------------------------------------------------------------------
  9718  -- PEDRA DA BANCADA CHATGPT — LOTE 063..066 (09/09/2026, noite), transposta em 10/09/2026 (ENTREGA_067 = elo do lote)
  9719  -- Os 21 modulos restantes da bancada (elos 83 -> 93 -> 98 da cadeia de copias integradas; 77 ja na v338).
  9720  --   063 (6 modulos, 113 teoremas): RESPOSTA GIBBS ANTES DA FONTE — protocolo misto (W = X + Z, medicao Z, s = v^2 t^2):
  9721  --     igualdade das respostas de entropia e energia de referencia na ordem quadratica; a fonte calculada da resposta com
  9722  --     conservacao por closed/wave; o seletor transporta o registro; O LIMITE LOCAL DE INTERACOES EXTENSIVAS (Lean);
  9723  --     a lei fisica de area e a metrica seguem entradas. [DERIVED, escrito]: Araki/GNS, tempo global, KMS no fecho C*.
  9724  --   065 (10 modulos, 108 teoremas): estabilidade do prefixo do caracter, resolucao finita, controle de malha do
  9725  --     registro, cotas de erro da resposta finita, precisao finita de Gibbs misto, janela de amostragem; METRICA DE
  9726  --     FISHER-LORENTZ SELECIONADA, variacao da densidade de materia escalar, ponte Fisher-Gibbs, CONSERVACAO sigma.
  9727  --   066 (5 modulos, 67 teoremas): sigma DOS MESMOS P (phi_j = sqrt(P_j/(1 - P_s))), resposta de Gibbs ASSINADA (dois
  9728  --     sinais com probabilidades positivas), esperanca negativa renormalizada, cobertura, reconstrucao por DEZ LIMITES
  9729  --     (SignedGibbsFiniteRecord); T e entrada; nao se identifica o observavel com stress de QFT.
  9730  --   Estatuto: [REAL] o compilado; [INPUT] a lei de area, a metrica, T, a acao/particao; [DERIVED + KNOWN] Araki, GNS,
  9731  --   KMS C*; [OPEN] correspondencia geral de selecao/materia/protocolo/area, realizacao interagente, anomalias, UV.
  9732  --   As ENTREGAS 067..087 sao MATEMATICA ESCRITA REVISADA (CAS, sem Lean) — registradas no diario e no Atlas como
  9733  --   [DERIVED], nao como flags; a propria bancada: "nao promover demonstracoes escritas a flags de compilacao".
  9734  -- Auditoria da gerencia (sessao d554e796, 10/09/2026): lote montado da CADEIA de recibos (98 -> 93 -> 83 -> 77...),
  9735  --   77 ja no kernel pulados; 21/21 hashes lidos dos bytes; zero proibidos; guarda de colisao; recompilacao INDEPENDENTE
  9736  --   21/21 contra o kernel v338, axiomas no trio; a copia integrada da bancada NAO foi usada (so as fontes congeladas).
  9737  --   Transposicao: cabecalho + prefixo TGLExt. nos imports locais (+ regra 3).
  9738  -- NAO move gate; nao e fisica; NOT_FALSIFIED nunca e CONFIRMED; CONFIRMADA proibido.
  9739  -- ---------------------------------------------------------------------
  9740  import TGLExt.TransverseGibbsResponse
  9741  import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
  9742  import Mathlib.Analysis.Calculus.Deriv.Slope
  9743  
  9744  set_option autoImplicit false
  9745  set_option maxHeartbeats 1500000
  9746  namespace ChatgptAudit.MixedQuadraticGibbs
  9747  open TGLExt ChatgptAudit ChatgptAudit.Micro021 ChatgptAudit.Observable035
  9748    ChatgptAudit.TransverseGibbs Filter Set
  9749  open scoped Topology ContDiff
  9750  noncomputable section
  9751  
  9752  def mixedRadius (k s : ℝ) : ℝ := Real.sqrt ((k+s)^2+s^2)
  9753  
  9754  def mixedZ (k s : ℝ) : ℝ :=
  9755    (k+s) * (Real.tanh (mixedRadius k s) / mixedRadius k s)
  9756  
  9757  def mixedWeights (k s : ℝ) (i : Fin 2) : ℝ :=
  9758    (1 + signOutcome i * mixedZ k s) / 2
  9759  
  9760  def mixedBase (k : ℝ) (i : Fin 2) : ℝ :=
  9761    (1 + signOutcome i * Real.tanh k) / 2
  9762  
  9763  theorem mixed_radius_positive {k : ℝ} (hk : 0 < k) (s : ℝ) :
  9764      0 < mixedRadius k s := by
  9765    apply Real.sqrt_pos.2
  9766    have h1 := sq_nonneg (k+s)
  9767    have h2 := sq_nonneg s
  9768    nlinarith [sq_pos_of_pos hk]
  9769  
  9770  theorem mixed_radius_zero {k : ℝ} (hk : 0 < k) : mixedRadius k 0 = k := by
  9771    simp [mixedRadius, Real.sqrt_sq_eq_abs, abs_of_pos hk]
  9772  
  9773  theorem mixed_radius_smooth {k : ℝ} (hk : 0 < k) :
  9774      ContDiff ℝ ∞ (mixedRadius k) := by
  9775    unfold mixedRadius
  9776    apply (((contDiff_const.add contDiff_id).pow 2).add (contDiff_id.pow 2)).sqrt
  9777    intro s
  9778    have h := mixed_radius_positive hk s
  9779    exact ne_of_gt (Real.sqrt_pos.mp h)
  9780  
  9781  theorem mixed_radius_first_jet {k : ℝ} (hk : 0 < k) :
  9782      HasDerivAt (mixedRadius k) 1 0 := by
  9783    have h := (((((hasDerivAt_id (0 : ℝ)).const_add k).pow 2).add
  9784      ((hasDerivAt_id (0 : ℝ)).pow 2)).sqrt
  9785        (show (k+(0 : ℝ))^2+0^2 ≠ 0 by simpa using pow_ne_zero 2 (ne_of_gt hk)))
  9786    convert! h using 1
  9787    simp [Real.sqrt_sq_eq_abs, abs_of_pos hk, ne_of_gt hk]
  9788  
  9789  theorem mixed_z_smooth {k : ℝ} (hk : 0 < k) :
  9790      ContDiff ℝ ∞ (mixedZ k) :=
  9791    (contDiff_const.add contDiff_id).mul
  9792      ((tanh_smooth.comp (mixed_radius_smooth hk)).div (mixed_radius_smooth hk)
  9793        (fun s => ne_of_gt (mixed_radius_positive hk s)))
  9794  
  9795  theorem mixed_z_zero {k : ℝ} (hk : 0 < k) : mixedZ k 0 = Real.tanh k := by
  9796    simp only [mixedZ, add_zero, mixed_radius_zero hk]
  9797    field_simp
  9798  
  9799  theorem mixed_z_first_jet {k : ℝ} (hk : 0 < k) :
  9800      HasDerivAt (mixedZ k) (1 / Real.cosh k ^ 2) 0 := by
  9801    have hr : HasDerivAt (mixedRadius k) 1 0 := mixed_radius_first_jet hk
  9802    have ho : HasDerivAt Real.tanh (1 / Real.cosh k ^ 2) (mixedRadius k 0) := by
  9803      rw [mixed_radius_zero hk]
  9804      exact tanh_derivative k
  9805    have ht := ho.comp 0 hr
  9806    have hf := ht.div hr (ne_of_gt (mixed_radius_positive hk 0))
  9807    have h := ((hasDerivAt_id (0 : ℝ)).const_add k).mul hf
  9808    convert! h using 1
  9809    dsimp only [Function.comp_def, Pi.div_apply, id_eq]
  9810    simp only [mixed_radius_zero hk, add_zero, one_mul]
  9811    field_simp [ne_of_gt hk]
  9812    ring
  9813  
  9814  theorem mixed_z_strict_bound {k : ℝ} (hk : 0 < k) (s : ℝ) :
  9815      |mixedZ k s| < 1 := by
  9816    have hr := mixed_radius_positive hk s
  9817    have hs : |k+s| ≤ mixedRadius k s := by
  9818      have he : mixedRadius k s ^ 2 = (k+s)^2+s^2 :=
  9819        Real.sq_sqrt (add_nonneg (sq_nonneg (k+s)) (sq_nonneg s))
  9820      nlinarith [sq_abs (k+s), abs_nonneg (k+s), sq_nonneg s]
  9821    simp only [mixedZ, abs_mul, abs_div, abs_of_pos hr]
  9822    calc
  9823      |k+s| * (|Real.tanh (mixedRadius k s)| / mixedRadius k s) =
  9824          (|k+s| / mixedRadius k s) * |Real.tanh (mixedRadius k s)| := by ring
  9825      _ ≤ 1 * |Real.tanh (mixedRadius k s)| :=
  9826        mul_le_mul_of_nonneg_right ((div_le_one hr).2 hs) (abs_nonneg _)
  9827      _ < 1 := by simpa using Real.abs_tanh_lt_one (mixedRadius k s)
  9828  
  9829  theorem mixed_weights_smooth {k : ℝ} (hk : 0 < k) (i : Fin 2) :
  9830      ContDiff ℝ ∞ (fun s => mixedWeights k s i) :=
  9831    (contDiff_const.add (contDiff_const.mul (mixed_z_smooth hk))).div_const 2
  9832  
  9833  theorem mixed_weights_normalized (k s : ℝ) : ∑ i, mixedWeights k s i = 1 := by
  9834    simp [mixedWeights, Fin.sum_univ_two, signOutcome]
  9835    ring
  9836  
  9837  theorem mixed_weights_interior {k : ℝ} (hk : 0 < k) (s : ℝ) (i : Fin 2) :
  9838      0 < mixedWeights k s i ∧ mixedWeights k s i < 1 := by
  9839    have h := abs_lt.mp (mixed_z_strict_bound hk s)
  9840    fin_cases i <;> norm_num [mixedWeights, signOutcome] <;> constructor <;> linarith
  9841  
  9842  theorem mixed_base_interior (k : ℝ) (i : Fin 2) :
  9843      0 < mixedBase k i ∧ mixedBase k i < 1 := by
  9844    have h := abs_lt.mp (Real.abs_tanh_lt_one k)
  9845    fin_cases i <;> norm_num [mixedBase, signOutcome] <;> constructor <;> linarith
  9846  
  9847  theorem mixed_weights_zero {k : ℝ} (hk : 0 < k) (i : Fin 2) :
  9848      mixedWeights k 0 i = mixedBase k i := by
  9849    rw [mixedWeights, mixed_z_zero hk]
  9850    rfl
  9851  
  9852  theorem mixed_weights_first_jet {k : ℝ} (hk : 0 < k) (i : Fin 2) :
  9853      HasDerivAt (fun s => mixedWeights k s i)
  9854        (signOutcome i / (2 * Real.cosh k ^ 2)) 0 := by
  9855    have h := (((mixed_z_first_jet hk).const_mul (signOutcome i)).const_add 1).div_const 2
  9856    convert! h using 1
  9857    ring
  9858  
  9859  theorem mixed_base_exp_formula (k : ℝ) :
  9860      mixedBase k 0 = Real.exp k / (Real.exp k + Real.exp (-k)) ∧
  9861      mixedBase k 1 = Real.exp (-k) / (Real.exp k + Real.exp (-k)) := by
  9862    have hn : Real.exp k + Real.exp (-k) ≠ 0 :=
  9863      ne_of_gt (add_pos (Real.exp_pos k) (Real.exp_pos (-k)))
  9864    constructor <;> norm_num [mixedBase, signOutcome, Real.tanh_eq] <;>
  9865      field_simp <;> ring
  9866  
  9867  theorem mixed_base_log_ratio (k : ℝ) :
  9868      Real.log (mixedBase k 1) - Real.log (mixedBase k 0) = -2*k := by
  9869    rw [(mixed_base_exp_formula k).1, (mixed_base_exp_formula k).2]
  9870    rw [Real.log_div (Real.exp_ne_zero _) (ne_of_gt (add_pos (Real.exp_pos _) (Real.exp_pos _))),
  9871      Real.log_div (Real.exp_ne_zero _) (ne_of_gt (add_pos (Real.exp_pos _) (Real.exp_pos _)))]
  9872    simp only [Real.log_exp]
  9873    ring
  9874  
  9875  theorem mixed_entropy_binary (k s : ℝ) :
  9876      finiteEntropy (mixedWeights k s) = Real.binEntropy (mixedWeights k s 0) := by
  9877    have he : mixedWeights k s = siteW (mixedWeights k s 0) := by
  9878      funext i
  9879      fin_cases i <;> norm_num [mixedWeights, siteW, signOutcome]
  9880      ring
  9881    rw [he, site_entropy_binary]
  9882    rfl
  9883  
  9884  theorem mixed_entropy_first_jet {k : ℝ} (hk : 0 < k) :
  9885      HasDerivAt (fun s => finiteEntropy (mixedWeights k s))
  9886        (-k / Real.cosh k ^ 2) 0 := by
  9887    have hq := mixed_weights_first_jet hk 0
  9888    have hp := mixed_weights_interior hk 0 0
  9889    have h := (Real.hasDerivAt_binEntropy (ne_of_gt hp.1) (ne_of_lt hp.2)).comp (0 : ℝ) hq
  9890    convert! h using 1
  9891    · ext s
  9892      exact mixed_entropy_binary k s
  9893    · have hbase : 1 - mixedBase k 0 = mixedBase k 1 := by
  9894        norm_num [mixedBase, signOutcome]
  9895        ring
  9896      rw [mixed_weights_zero hk, hbase, mixed_base_log_ratio]
  9897      norm_num [signOutcome]
  9898      ring
  9899  
  9900  theorem derivative_quadratic_clock_limit (f : ℝ → ℝ) (a velocity : ℝ)
  9901      (hf : HasDerivAt f a 0) :
  9902      Tendsto (fun t => (f (velocity^2*t^2)-f 0)/t^2) (𝓝[<] 0) (𝓝 (a*velocity^2)) := by
  9903    by_cases hv : velocity = 0
  9904    · simp [hv]
  9905    · have hu : Tendsto (fun t : ℝ => velocity^2*t^2) (𝓝[<] 0) (𝓝[>] 0) := by
  9906        apply tendsto_nhdsWithin_iff.mpr
  9907        constructor
  9908        · simpa using (((continuousAt_id : ContinuousAt (fun t : ℝ => t) 0).pow 2).const_mul
  9909            (velocity^2)).tendsto.mono_left nhdsWithin_le_nhds
  9910        · filter_upwards [self_mem_nhdsWithin] with t ht
  9911          exact mul_pos (sq_pos_of_ne_zero hv) (sq_pos_of_ne_zero (ne_of_lt ht))
  9912      have h := (hf.tendsto_slope_zero_right.comp hu).mul_const (velocity^2)
  9913      apply Filter.Tendsto.congr' ?_ h
  9914      filter_upwards [self_mem_nhdsWithin] with t ht
  9915      simp only [Function.comp_def, zero_add, smul_eq_mul]
  9916      field_simp [pow_ne_zero 2 hv, pow_ne_zero 2 (show t ≠ 0 from ne_of_lt ht)]
  9917  
  9918  def quadraticWeights (k velocity t : ℝ) : Fin 2 → ℝ :=
  9919    mixedWeights k (velocity^2*t^2)
  9920  
  9921  theorem quadratic_weights_smooth {k : ℝ} (hk : 0 < k) (velocity : ℝ) (i : Fin 2) :
  9922      ContDiff ℝ ∞ (fun t => quadraticWeights k velocity t i) :=
  9923    (mixed_weights_smooth hk i).comp (contDiff_const.mul (contDiff_id.pow 2))
  9924  
  9925  theorem quadratic_weights_first_jet {k : ℝ} (hk : 0 < k) (velocity : ℝ) (i : Fin 2) :
  9926      HasDerivAt (fun t => quadraticWeights k velocity t i) 0 0 := by
  9927    have ho : HasDerivAt (fun s => mixedWeights k s i)
  9928        (signOutcome i / (2 * Real.cosh k ^ 2)) (velocity^2*(0 : ℝ)^2) := by
  9929      simpa using mixed_weights_first_jet hk i
  9930    have h := ho.comp 0 (((hasDerivAt_id (0 : ℝ)).pow 2).const_mul (velocity^2))
  9931    convert! h using 1
  9932    simp
  9933  
  9934  def mixedCurve (k : ℝ) (hk : 0 < k) (velocity : ℝ) :
  9935      DiagonalStateCurve (mixedBase k) where
  9936    weights := quadraticWeights k velocity
  9937    tangent := fun t i => deriv (fun s => quadraticWeights k velocity s i) t
  9938    at_zero := by intro i; simpa [quadraticWeights] using mixed_weights_zero hk i
  9939    trace_one := fun t => mixed_weights_normalized k (velocity^2*t^2)
  9940    derivative_zero := fun i =>
  9941      ((quadratic_weights_smooth hk velocity i).differentiable (by simp) 0).hasDerivAt
  9942    derivative_past := Filter.Eventually.of_forall (fun t i =>
  9943      ((quadratic_weights_smooth hk velocity i).differentiable (by simp) t).hasDerivAt)
  9944    tangent_continuous := fun i =>
  9945      ((quadratic_weights_smooth hk velocity i).continuous_deriv (by simp)).continuousAt
  9946  
  9947  theorem quadratic_tangent_zero {k : ℝ} (hk : 0 < k) (velocity : ℝ) :
  9948      (mixedCurve k hk velocity).tangent 0 = 0 := by
  9949    funext i
  9950    exact (quadratic_weights_first_jet hk velocity i).deriv
  9951  
  9952  theorem quadratic_fisher_zero {k : ℝ} (hk : 0 < k) (velocity : ℝ) :
  9953      diagonalFisher (mixedBase k) ((mixedCurve k hk velocity).tangent 0) = 0 := by
  9954    simp [quadratic_tangent_zero, diagonalFisher]
  9955  
  9956  theorem quadratic_relative_entropy_limit {k : ℝ} (hk : 0 < k) (velocity : ℝ) :
  9957      Tendsto (fun t => diagonalRelativeEntropy (quadraticWeights k velocity t) (mixedBase k) / t^2)
  9958        (𝓝[<] 0) (𝓝 0) := by
  9959    have h := relative_entropy_curve_quadratic_limit (mixedCurve k hk velocity)
  9960      (fun i => (mixed_base_interior k i).1)
  9961    rw [quadratic_fisher_zero, zero_div] at h
  9962    exact h
  9963  
  9964  theorem quadratic_entropy_limit {k : ℝ} (hk : 0 < k) (velocity : ℝ) :
  9965      Tendsto (fun t => (finiteEntropy (quadraticWeights k velocity t) -
  9966        finiteEntropy (mixedBase k)) / t^2) (𝓝[<] 0)
  9967        (𝓝 (-k / Real.cosh k ^ 2 * velocity^2)) := by
  9968    have h := derivative_quadratic_clock_limit
  9969      (fun s => finiteEntropy (mixedWeights k s)) (-k / Real.cosh k ^ 2) velocity
  9970      (mixed_entropy_first_jet hk)
  9971    have hz : mixedWeights k 0 = mixedBase k := funext (mixed_weights_zero hk)
  9972    simpa only [quadraticWeights, hz] using h
  9973  
  9974  theorem quadratic_modular_increment_limit {k : ℝ} (hk : 0 < k) (velocity : ℝ) :
  9975      Tendsto (fun t => modularIncrement (mixedBase k) (quadraticWeights k velocity t) / t^2)
  9976        (𝓝[<] 0) (𝓝 (-k / Real.cosh k ^ 2 * velocity^2)) := by
  9977    have h := (quadratic_relative_entropy_limit hk velocity).add (quadratic_entropy_limit hk velocity)
  9978    simp only [zero_add] at h
  9979    apply Filter.Tendsto.congr' (Filter.Eventually.of_forall (fun t => ?_)) h
  9980    rw [relative_entropy_identity]
  9981    ring
  9982  
  9983  theorem mixed_response_coefficient_negative {k : ℝ} (hk : 0 < k) :
  9984      -k / Real.cosh k ^ 2 < 0 :=
  9985    div_neg_of_neg_of_pos (neg_lt_zero.mpr hk) (sq_pos_of_pos (Real.cosh_pos k))
  9986  
  9987  #print axioms mixedRadius
  9988  #print axioms mixedZ
  9989  #print axioms mixedWeights
  9990  #print axioms mixedBase
  9991  #print axioms mixed_radius_positive
  9992  #print axioms mixed_radius_zero
````
