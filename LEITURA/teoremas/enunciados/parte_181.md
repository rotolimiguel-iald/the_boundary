<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 181 of 224 · parte 181 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_180.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_182.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.AConexaoSaiDosEstados` · v421 · 34 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AConexaoSaiDosEstados.lean)

> # A conexão sai dos estados
>
> Em `AParedeDoTransporte`, uma perna de estado em cada ponto não decide o transporte. Aqui o dado é
> outro: uma aplicação lisa `X : ℝ⁴ → ℝ^ι` num aberto `U` e uma forma simétrica `B` em `ℝ^ι`, com
> `G` lisa e `G·g = 1` para a métrica lida `g = Jᵀ B J`. Leitura [INPUT/ONTO]: `X^A(x)` são as
> componentes do relógio `K(x) = Σ_A X^A(x) P_A` de UMA família de estados `x ↦ ρ(x) = e^{−K(x)}`,
> com todos os relógios na mesma álgebra; os enunciados são sobre `X` e `B`. A regra de transporte é
> uma definição: a projeção, por `B`, sobre os relógios tangentes. [KNOWN]: a métrica e a conexão
> induzidas por uma imersão num espaço plano com forma `B`, e a equação de Gauss.
>
> * `metrica B X = Jᵀ B J` (com `J = ∂X`), `conexaoDosEstados B X G` (o pé da variação do relógio tangente): definições.
> * ★★★ `o_pe_e_o_unico_ortogonal`, `o_pe_e_o_mais_proximo`: a regra é a do relógio mais próximo.
> * ★★★★ `a_conexao_dos_estados_nao_tem_torcao` (derivadas segundas comutam) e `a_conexao_dos_estados_guarda_a_metrica`.
> * ★★★★★ `a_conexao_sai_dos_estados`: a conexão dos estados é a de Levi-Civita da métrica dos estados.
> * ★★★★★ `a_curvatura_pelos_estados`: a curvatura é só o que sai do plano dos relógios tangentes (equação de Gauss).
> * ★★★★ `quatro_relogios_sao_planos`: com quatro relógios só, a geometria é plana.
>
> ## Estatuto
>
> A forma `B` e a escolha da família são dados. Qual família a natureza usa segue [OPEN]. `AFronteira` não se move.
> Sem sorry, sem axioma além do trio.

**def** `TGLExt.AConexaoSaiDosEstados.parcial`

> [DEF] `∂_i A`, entrada a entrada.

```lean
def parcial (A : Coordinate4 → Matrix m n ℝ) (x : Coordinate4) (i : Fin 4) : Matrix m n ℝ :=
  fun a b => coordinatePartial (fun y => A y a b) x i
```

**def** `TGLExt.AConexaoSaiDosEstados.Suave`

> [DEF] Suave no aberto, entrada a entrada.

```lean
def Suave (U : Set Coordinate4) (A : Coordinate4 → Matrix m n ℝ) : Prop :=
  ∀ a b, ContDiffOn ℝ ∞ (fun y => A y a b) U
```

**theorem** `TGLExt.AConexaoSaiDosEstados.Suave.derivavel` (proof elided · prova elidida)

```lean
theorem Suave.derivavel {U : Set Coordinate4} (hU : IsOpen U) {A : Coordinate4 → Matrix m n ℝ} (hA : Suave U A)
    {x : Coordinate4} (hx : x ∈ U) (a : m) (b : n) : DifferentiableAt ℝ (fun y => A y a b) x := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.Suave.mul` (proof elided · prova elidida)

```lean
theorem Suave.mul {U : Set Coordinate4} {A : Coordinate4 → Matrix m k ℝ} {C : Coordinate4 → Matrix k n ℝ}
    (hA : Suave U A) (hC : Suave U C) : Suave U fun y => A y * C y := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.Suave.transposta` (proof elided · prova elidida)

```lean
theorem Suave.transposta {U : Set Coordinate4} {A : Coordinate4 → Matrix m n ℝ} (hA : Suave U A) :
    Suave U fun y => (A y)ᵀ := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.suave_const` (proof elided · prova elidida)

```lean
theorem suave_const (U : Set Coordinate4) (C : Matrix m n ℝ) : Suave U fun _ => C := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.Suave.parcial` (proof elided · prova elidida)

```lean
theorem Suave.parcial {U : Set Coordinate4} (hU : IsOpen U) {A : Coordinate4 → Matrix m n ℝ} (hA : Suave U A)
    (i : Fin 4) : Suave U fun y => parcial A y i := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.parcial_mul` (proof elided · prova elidida)

```lean
theorem parcial_mul {U : Set Coordinate4} (hU : IsOpen U) {A : Coordinate4 → Matrix m k ℝ}
    {C : Coordinate4 → Matrix k n ℝ} (hA : Suave U A) (hC : Suave U C) {x : Coordinate4} (hx : x ∈ U) (i : Fin 4) :
    parcial (fun y => A y * C y) x i = parcial A x i * C x + A x * parcial C x i := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.parcial_transposta` (proof elided · prova elidida)

```lean
theorem parcial_transposta (A : Coordinate4 → Matrix m n ℝ) (x : Coordinate4) (i : Fin 4) :
    parcial (fun y => (A y)ᵀ) x i = (parcial A x i)ᵀ := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.parcial_const` (proof elided · prova elidida)

```lean
theorem parcial_const (C : Matrix m n ℝ) (x : Coordinate4) (i : Fin 4) : parcial (fun _ => C) x i = 0 := …
```

**def** `TGLExt.AConexaoSaiDosEstados.tangente`

> [DEF] O RELÓGIO TANGENTE: `J = (∂_μ X^A)`, as derivadas dos relógios `X^A` da família de estados.

```lean
def tangente (X : Coordinate4 → ι → ℝ) (x : Coordinate4) : Matrix ι (Fin 4) ℝ :=
  fun A μ => coordinatePartial (fun y => X y A) x μ
```

**def** `TGLExt.AConexaoSaiDosEstados.metrica`

> [DEF] A MÉTRICA LIDA DOS ESTADOS: `g = Jᵀ B J`, com `B` a forma no espaço dos relógios.

```lean
def metrica (B : Matrix ι ι ℝ) (X : Coordinate4 → ι → ℝ) : TensorField4 := fun x =>
  (tangente X x)ᵀ * B * tangente X x
```

**def** `TGLExt.AConexaoSaiDosEstados.pe`

> [DEF] O PÉ DO RELÓGIO: `G Jᵀ B c`, as componentes tangentes do relógio `c` em `x`.

```lean
def pe (B : Matrix ι ι ℝ) (X : Coordinate4 → ι → ℝ) (G : TensorField4) (x : Coordinate4) : Matrix (Fin 4) ι ℝ :=
  G x * ((tangente X x)ᵀ * B)
```

**def** `TGLExt.AConexaoSaiDosEstados.conexaoDosEstados`

> [DEF] A CONEXÃO DOS ESTADOS: `Γ_i = G Jᵀ B ∂_i J`, o pé da variação do relógio tangente. Nada é dado além da família.

```lean
def conexaoDosEstados (B : Matrix ι ι ℝ) (X : Coordinate4 → ι → ℝ) (G : TensorField4) : ConnectionField4 :=
  fun x i => pe B X G x * parcial (tangente X) x i
```

**def** `TGLExt.AConexaoSaiDosEstados.normal`

> [DEF] A PARTE NORMAL: o que sobra de um relógio depois de tirado o pé, `1 − J G Jᵀ B`.

```lean
def normal (B : Matrix ι ι ℝ) (X : Coordinate4 → ι → ℝ) (G : TensorField4) (x : Coordinate4) : Matrix ι ι ℝ :=
  1 - tangente X x * pe B X G x
```

**theorem** `TGLExt.AConexaoSaiDosEstados.suave_tangente` (proof elided · prova elidida)

```lean
theorem suave_tangente : Suave U (tangente X) := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.suave_metrica` (proof elided · prova elidida)

```lean
theorem suave_metrica : SmoothMatrixOn U (metrica B X) := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.suave_pe` (proof elided · prova elidida)

```lean
theorem suave_pe : Suave U (pe B X G) := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.suave_conexaoDosEstados` (proof elided · prova elidida)

```lean
theorem suave_conexaoDosEstados : SmoothConnectionOn U (conexaoDosEstados B X G) := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.a_segunda_derivada_comuta` (proof elided · prova elidida)

> A família é uma só: as segundas derivadas dos relógios comutam.

```lean
theorem a_segunda_derivada_comuta {x : Coordinate4} (hx : x ∈ U) (A : ι) (i j : Fin 4) :
    parcial (tangente X) x i A j = parcial (tangente X) x j A i := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.metrica_simetrica` (proof elided · prova elidida)

```lean
theorem metrica_simetrica (x : Coordinate4) : (metrica B X x)ᵀ = metrica B X x := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.pe_tangente` (proof elided · prova elidida)

```lean
theorem pe_tangente {x : Coordinate4} (hx : x ∈ U) : pe B X G x * tangente X x = 1 := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.metrica_G` (proof elided · prova elidida)

```lean
theorem metrica_G {x : Coordinate4} (hx : x ∈ U) : metrica B X x * G x = 1 := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.G_simetrica` (proof elided · prova elidida)

```lean
theorem G_simetrica {x : Coordinate4} (hx : x ∈ U) : (G x)ᵀ = G x := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.o_pe_e_o_unico_ortogonal` (proof elided · prova elidida)

> ★★★ A REGRA DE TRANSPORTE É DERIVADA: o pé do relógio `c` é o único relógio tangente em `x` cuja diferença a `c` é
> ortogonal a todos os tangentes.

```lean
theorem o_pe_e_o_unico_ortogonal {x : Coordinate4} (hx : x ∈ U) (c : ι → ℝ) (z : Coordinate4) :
    (∀ w : Coordinate4, (tangente X x *ᵥ w) ⬝ᵥ (B *ᵥ (c - tangente X x *ᵥ z)) = 0) ↔ z = pe B X G x *ᵥ c := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.o_pe_e_o_mais_proximo` (proof elided · prova elidida)

> ★★★ QUANDO A FORMA É POSITIVA, É O MAIS PRÓXIMO: nenhum relógio tangente está mais perto de `c` que o pé.

```lean
theorem o_pe_e_o_mais_proximo (hp : ∀ c : ι → ℝ, 0 ≤ c ⬝ᵥ (B *ᵥ c)) {x : Coordinate4} (hx : x ∈ U) (c : ι → ℝ)
    (z : Coordinate4) :
    (c - tangente X x *ᵥ (pe B X G x *ᵥ c)) ⬝ᵥ (B *ᵥ (c - tangente X x *ᵥ (pe B X G x *ᵥ c))) ≤
      (c - tangente X x *ᵥ z) ⬝ᵥ (B *ᵥ (c - tangente X x *ᵥ z)) := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.a_conexao_dos_estados_nao_tem_torcao` (proof elided · prova elidida)

> ★★★★ A PRIMEIRA ORDEM NULA É TEOREMA: a conexão dos estados não tem torção, porque a família é uma só.

```lean
theorem a_conexao_dos_estados_nao_tem_torcao {x : Coordinate4} (hx : x ∈ U) (i j l : Fin 4) :
    conexaoDosEstados B X G x i l j = conexaoDosEstados B X G x j l i := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.parcial_metrica` (proof elided · prova elidida)

```lean
theorem parcial_metrica {x : Coordinate4} (hx : x ∈ U) (i : Fin 4) :
    parcial (metrica B X) x i = (parcial (tangente X) x i)ᵀ * B * tangente X x +
      (tangente X x)ᵀ * B * parcial (tangente X) x i := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.a_conexao_dos_estados_guarda_a_metrica` (proof elided · prova elidida)

> ★★★★ A MÉTRICA É GUARDADA: `∇g = 0`, também teorema.

```lean
theorem a_conexao_dos_estados_guarda_a_metrica :
    MetricCompatibleOn U (metrica B X) (conexaoDosEstados B X G) := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.a_conexao_sai_dos_estados` (proof elided · prova elidida)

> ★★★★★ **A CONEXÃO SAI DOS ESTADOS**: a regra do relógio mais próximo, aplicada a uma família global de estados, é a
> conexão de Levi-Civita da métrica lida dos mesmos estados.

```lean
theorem a_conexao_sai_dos_estados {x : Coordinate4} (hx : x ∈ U) :
    conexaoDosEstados B X G x = leviCivitaField (metrica B X) G x := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.parcial_pe` (proof elided · prova elidida)

```lean
theorem parcial_pe {x : Coordinate4} (hx : x ∈ U) (i : Fin 4) :
    parcial (pe B X G) x i = G x * ((parcial (tangente X) x i)ᵀ * B) * normal B X G x -
      conexaoDosEstados B X G x i * pe B X G x := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.a_curvatura_pelos_estados` (proof elided · prova elidida)

> ★★★★★ **A CURVATURA PELOS ESTADOS** (a equação de Gauss): `R_ij = G·(∂_iJᵀ B N ∂_jJ − ∂_jJᵀ B N ∂_iJ)`, com `N` a parte
> normal. Só entra o que a variação dos relógios tem FORA do espaço tangente.

```lean
theorem a_curvatura_pelos_estados {x : Coordinate4} (hx : x ∈ U) (i j : Fin 4) :
    coordinateCurvature (conexaoDosEstados B X G) x i j =
      G x * ((parcial (tangente X) x i)ᵀ * B) * normal B X G x * parcial (tangente X) x j -
      G x * ((parcial (tangente X) x j)ᵀ * B) * normal B X G x * parcial (tangente X) x i := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.sem_parte_normal_nao_ha_curvatura` (proof elided · prova elidida)

> ★★★★ QUATRO RELÓGIOS NÃO CURVAM: se a variação dos relógios não sai do espaço tangente (em particular, se só há quatro
> relógios), a curvatura é zero. A curvatura pede um quinto relógio.

```lean
theorem sem_parte_normal_nao_ha_curvatura {x : Coordinate4} (hx : x ∈ U)
    (hN : ∀ j, normal B X G x * parcial (tangente X) x j = 0) (i j : Fin 4) :
    coordinateCurvature (conexaoDosEstados B X G) x i j = 0 := …
```

**theorem** `TGLExt.AConexaoSaiDosEstados.quatro_relogios_sao_planos` (proof elided · prova elidida)

> ★★★★ Com exatamente quatro relógios a parte normal é zero, e a geometria lida dos estados é plana.

```lean
theorem quatro_relogios_sao_planos {U : Set Coordinate4} (hU : IsOpen U) (B : Tensor4) (hB : Bᵀ = B)
    {X : Coordinate4 → Fin 4 → ℝ} (hX : ∀ A, ContDiffOn ℝ ∞ (fun y => X y A) U) {G : TensorField4}
    (hG : SmoothMatrixOn U G) (hGg : ∀ x ∈ U, G x * metrica B X x = 1) {x : Coordinate4} (hx : x ∈ U) (i j : Fin 4) :
    coordinateCurvature (conexaoDosEstados B X G) x i j = 0 := …
```

### `TGLExt.AConvergenciaAoUmAbsoluto` · v421 · 40 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AConvergenciaAoUmAbsoluto.lean)

> # A convergência ao Um Absoluto (o psíon com as duas leituras)
>
> O gerador das duas leituras do psíon, `lind 0 (duasLeituras betatgl)` (a leitura do bit `Pz` e a
> leitura da fase `Px`, com a taxa `betatgl`), e o estado `½·1` (`umAbsoluto`).
>
> As duas leituras comutam: `leituraDe Pz (leituraDe Px X) = leituraDe Px (leituraDe Pz X) = tr X·½·1`.
> Com `T X = tr X·½·1`, `C₁ X = leituraDe Pz X + leituraDe Px X − 2·T X` e
> `C₂ X = X − leituraDe Pz X − leituraDe Px X + T X`, todo `X` é `T X + C₁ X + C₂ X`, e o gerador
> age em cada parte por um número: `0`, `−betatgl`, `−2·betatgl`.
>
> * `as_leituras_comutam`: as duas leituras comutam, e a composta é `T`.
> * ★★ `os_modos_e_as_taxas`: `lind (T X) = 0`, `lind (C₁ X) = −betatgl·C₁ X`,
>   `lind (C₂ X) = −2·betatgl·C₂ X`.
> * ★★ `o_fluxo_das_duas_leituras`: `fluxo t ρ = T ρ + e^{−betatgl·t}·C₁ ρ + e^{−2·betatgl·t}·C₂ ρ`
>   começa em `ρ` e tem derivada `lind (fluxo t ρ)` em todo tempo.
> * `o_fluxo_e_o_transporte_de_uma_leitura_e_da_outra`: `fluxo t = transporte Pz t ∘ transporte Px t`,
>   com o transporte de uma leitura do kernel (`AMaquinaEOGeradorImpresso.transporte`).
> * ★★★ `toda_solucao_e_o_fluxo`: uma curva `σ` com `σ' = lind σ` em todo `t ≥ 0` é `fluxo t (σ 0)`
>   em todo `t ≥ 0`.
> * ★★★ `o_um_absoluto_atrai`: com `betatgl > 0`, toda solução tende a `tr σ(0)·½·1`, entrada a
>   entrada; com traço um (`o_um_absoluto_atrai_o_estado`), ao Um Absoluto `½·1`.
> * ★★ `a_taxa_da_convergencia`: `σ(t) − tr σ(0)·½·1 = e^{−betatgl·t}·C₁ σ(0) + e^{−2·betatgl·t}·C₂ σ(0)`.
> * ★★ `a_taxa_e_exatamente_betatgl`: no estado do bit, `fluxo t Pz = ½·1 + e^{−betatgl·t}·(Pz − ½·1)`:
>   a taxa mais lenta é `betatgl` e é atingida.
>
> O que NÃO está aqui: o caso geral (um gerador de Lindblad qualquer, com estado estacionário fiel e
> comutante trivial, converge ao estado), que é teorema em `OConvergenciaDeFrigerio`
> [KNOWN: Spohn 1977; Frigerio 1978]; a dimensão infinita. Leitura [ONTO]: `Pz` e `Px` como as duas leituras do psíon (o bit e a fase).
> `AFronteira` segue [OPEN]. Sem sorry, sem axiom.

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.leituraDe_add` (proof elided · prova elidida)

```lean
theorem leituraDe_add (P X Y : Matrix ι ι ℂ) :
    leituraDe P (X + Y) = leituraDe P X + leituraDe P Y := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.leituraDe_sub` (proof elided · prova elidida)

```lean
theorem leituraDe_sub (P X Y : Matrix ι ι ℂ) :
    leituraDe P (X - Y) = leituraDe P X - leituraDe P Y := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.leituraDe_smul` (proof elided · prova elidida)

```lean
theorem leituraDe_smul (P X : Matrix ι ι ℂ) (c : ℂ) :
    leituraDe P (c • X) = c • leituraDe P X := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.leituraPz_eq` (proof elided · prova elidida)

> A leitura do bit apaga as coerências.

```lean
theorem leituraPz_eq (X : M2) :
    leituraDe Pz X = Matrix.of (fun i j => if i = j then X i j else 0) := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.leituraPx_eq` (proof elided · prova elidida)

> A leitura da fase: a média da diagonal na diagonal, a média das coerências fora dela.

```lean
theorem leituraPx_eq (X : M2) :
    leituraDe Px X = Matrix.of (fun i j => if i = j then (X false false + X true true) / 2
      else (X false true + X true false) / 2) := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.traco_leituraPz` (proof elided · prova elidida)

```lean
theorem traco_leituraPz (X : M2) : trace (leituraDe Pz X) = trace X := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.traco_leituraPx` (proof elided · prova elidida)

```lean
theorem traco_leituraPx (X : M2) : trace (leituraDe Px X) = trace X := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.leituraPz_um` (proof elided · prova elidida)

```lean
theorem leituraPz_um : leituraDe Pz umAbsoluto = umAbsoluto := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.leituraPx_um` (proof elided · prova elidida)

```lean
theorem leituraPx_um : leituraDe Px umAbsoluto = umAbsoluto := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.leituraPz_leituraPx` (proof elided · prova elidida)

> A leitura do bit depois da da fase: a média do traço.

```lean
theorem leituraPz_leituraPx (X : M2) : leituraDe Pz (leituraDe Px X) = trace X • umAbsoluto := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.leituraPx_leituraPz` (proof elided · prova elidida)

> A leitura da fase depois da do bit: a média do traço.

```lean
theorem leituraPx_leituraPz (X : M2) : leituraDe Px (leituraDe Pz X) = trace X • umAbsoluto := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.as_leituras_comutam` (proof elided · prova elidida)

> ★ As duas leituras comutam, e a composta é `X ↦ tr X·½·1`.

```lean
theorem as_leituras_comutam (X : M2) :
    leituraDe Pz (leituraDe Px X) = leituraDe Px (leituraDe Pz X) ∧
      leituraDe Pz (leituraDe Px X) = trace X • umAbsoluto := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.idemPz` (proof elided · prova elidida)

```lean
theorem idemPz (X : M2) : leituraDe Pz (leituraDe Pz X) = leituraDe Pz X := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.idemPx` (proof elided · prova elidida)

```lean
theorem idemPx (X : M2) : leituraDe Px (leituraDe Px X) = leituraDe Px X := …
```

**def** `TGLExt.AConvergenciaAoUmAbsoluto.leituraL`

> A leitura como mapa linear.

```lean
noncomputable def leituraL (P : M2) : M2 →ₗ[ℂ] M2 where
  toFun := leituraDe P
  map_add' X Y := leituraDe_add P X Y
  map_smul' c X := by simp [leituraDe_smul]
```

**def** `TGLExt.AConvergenciaAoUmAbsoluto.mediaL`

> `T X = tr X·½·1`.

```lean
noncomputable def mediaL : M2 →ₗ[ℂ] M2 where
  toFun X := trace X • umAbsoluto
  map_add' X Y := by simp [Matrix.trace_add, add_smul]
  map_smul' c X := by simp [Matrix.trace_smul, smul_smul]
```

**def** `TGLExt.AConvergenciaAoUmAbsoluto.C1L`

> `C₁ X = leituraDe Pz X + leituraDe Px X − 2·T X`.

```lean
noncomputable def C1L : M2 →ₗ[ℂ] M2 := leituraL Pz + leituraL Px - (2 : ℂ) • mediaL
```

**def** `TGLExt.AConvergenciaAoUmAbsoluto.C2L`

> `C₂ X = X − leituraDe Pz X − leituraDe Px X + T X`.

```lean
noncomputable def C2L : M2 →ₗ[ℂ] M2 := LinearMap.id - leituraL Pz - leituraL Px + mediaL
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.mediaL_apply` (proof elided · prova elidida)

```lean
theorem mediaL_apply (X : M2) : mediaL X = trace X • umAbsoluto := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.C1L_apply` (proof elided · prova elidida)

```lean
theorem C1L_apply (X : M2) :
    C1L X = leituraDe Pz X + leituraDe Px X - (2 : ℂ) • (trace X • umAbsoluto) := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.C2L_apply` (proof elided · prova elidida)

```lean
theorem C2L_apply (X : M2) :
    C2L X = X - leituraDe Pz X - leituraDe Px X + trace X • umAbsoluto := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.a_decomposicao` (proof elided · prova elidida)

> Todo `X` é a soma das três partes.

```lean
theorem a_decomposicao (X : M2) : X = mediaL X + C1L X + C2L X := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.lind_das_duas` (proof elided · prova elidida)

> O gerador das duas leituras é `betatgl·(leituraDe Pz − 1) + betatgl·(leituraDe Px − 1)`.

```lean
theorem lind_das_duas (betatgl : ℝ) (hb : 0 ≤ betatgl) (X : M2) :
    lind 0 (duasLeituras betatgl) X
      = (betatgl : ℂ) • (leituraDe Pz X - X) + (betatgl : ℂ) • (leituraDe Px X - X) := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.os_modos_e_as_taxas` (proof elided · prova elidida)

> ★★ Os modos e as taxas: `0` na média do traço, `−betatgl` em `C₁`, `−2·betatgl` em `C₂`.

```lean
theorem os_modos_e_as_taxas (betatgl : ℝ) (hb : 0 ≤ betatgl) (X : M2) :
    lind 0 (duasLeituras betatgl) (mediaL X) = 0 ∧
      lind 0 (duasLeituras betatgl) (C1L X) = (-(betatgl : ℂ)) • C1L X ∧
      lind 0 (duasLeituras betatgl) (C2L X) = (-(2 * betatgl : ℂ)) • C2L X := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.as_partes_do_gerador` (proof elided · prova elidida)

> As partes do gerador: a média do traço não se move, `C₁` com `−betatgl`, `C₂` com `−2·betatgl`.

```lean
theorem as_partes_do_gerador (betatgl : ℝ) (hb : 0 ≤ betatgl) (X : M2) :
    mediaL (lind 0 (duasLeituras betatgl) X) = 0 ∧
      C1L (lind 0 (duasLeituras betatgl) X) = (-(betatgl : ℂ)) • C1L X ∧
      C2L (lind 0 (duasLeituras betatgl) X) = (-(2 * betatgl : ℂ)) • C2L X := …
```

**def** `TGLExt.AConvergenciaAoUmAbsoluto.fluxo`

> `fluxo t ρ = T ρ + e^{−betatgl·t}·C₁ ρ + e^{−2·betatgl·t}·C₂ ρ`.

```lean
noncomputable def fluxo (betatgl t : ℝ) (ρ : M2) : M2 :=
  mediaL ρ + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • C1L ρ
    + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) • C2L ρ
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.fluxo_no_zero` (proof elided · prova elidida)

```lean
theorem fluxo_no_zero (betatgl : ℝ) (ρ : M2) : fluxo betatgl 0 ρ = ρ := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.fluxo_apply` (proof elided · prova elidida)

```lean
theorem fluxo_apply (betatgl t : ℝ) (ρ : M2) (p q : Bool) :
    fluxo betatgl t ρ p q = mediaL ρ p q + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) * C1L ρ p q
      + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) * C2L ρ p q := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.derivada_da_exponencial` (proof elided · prova elidida)

```lean
theorem derivada_da_exponencial (c t : ℝ) :
    HasDerivAt (fun s : ℝ => ((Real.exp (-(c * s)) : ℝ) : ℂ))
      (((Real.exp (-(c * t)) * -c : ℝ)) : ℂ) t := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.o_fluxo_das_duas_leituras` (proof elided · prova elidida)

> ★★ O fluxo das duas leituras começa em `ρ` e tem derivada `lind (fluxo t ρ)` em todo tempo.

```lean
theorem o_fluxo_das_duas_leituras (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : M2) :
    fluxo betatgl 0 ρ = ρ ∧
      ∀ (t : ℝ) (p q : Bool), HasDerivAt (fun s => fluxo betatgl s ρ p q)
        (lind 0 (duasLeituras betatgl) (fluxo betatgl t ρ) p q) t := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.o_fluxo_e_o_transporte_de_uma_leitura_e_da_outra` (proof elided · prova elidida)

> O fluxo é o transporte de uma leitura seguido do transporte da outra (o do kernel).

```lean
theorem o_fluxo_e_o_transporte_de_uma_leitura_e_da_outra (betatgl : ℝ) (hb : 0 ≤ betatgl)
    (t : ℝ) (ρ : M2) :
    fluxo betatgl t ρ = transporte Pz betatgl t (transporte Px betatgl t ρ) := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.entrada_da_imagem` (proof elided · prova elidida)

> A entrada da imagem por um mapa linear, pela base das matrizes elementares.

```lean
theorem entrada_da_imagem (F : M2 →ₗ[ℂ] M2) (X : M2) (p q : Bool) :
    F X p q = ∑ i, ∑ j, X i j * F (Matrix.single i j 1) p q := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.derivada_da_imagem` (proof elided · prova elidida)

> A derivada passa pelos mapas lineares, entrada a entrada.

```lean
theorem derivada_da_imagem (F : M2 →ₗ[ℂ] M2) (σ : ℝ → M2) (D : M2) (t : ℝ)
    (h : ∀ p q, HasDerivAt (fun s => σ s p q) (D p q) t) (p q : Bool) :
    HasDerivAt (fun s => F (σ s) p q) (F D p q) t := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.a_equacao_escalar` (proof elided · prova elidida)

> Uma função com `f' = λ·f` em `[0, ∞)` é `e^{λ t}·f 0` ali.

```lean
theorem a_equacao_escalar (lam : ℝ) (f : ℝ → ℂ)
    (hf : ∀ s, 0 ≤ s → HasDerivAt f ((lam : ℂ) * f s) s) (t : ℝ) (ht : 0 ≤ t) :
    f t = ((Real.exp (lam * t) : ℝ) : ℂ) * f 0 := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.toda_solucao_e_o_fluxo` (proof elided · prova elidida)

> ★★★ Toda solução é o fluxo: `σ' = lind σ` em `[0, ∞)` dá `σ t = fluxo t (σ 0)` ali.

```lean
theorem toda_solucao_e_o_fluxo (betatgl : ℝ) (hb : 0 ≤ betatgl) (σ : ℝ → M2)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lind 0 (duasLeituras betatgl) (σ s) p q) s)
    (t : ℝ) (ht : 0 ≤ t) : σ t = fluxo betatgl t (σ 0) := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.o_fluxo_converge` (proof elided · prova elidida)

> O fluxo tende à média do traço, entrada a entrada.

```lean
theorem o_fluxo_converge (betatgl : ℝ) (hb : 0 < betatgl) (ρ : M2) (p q : Bool) :
    Tendsto (fun t => fluxo betatgl t ρ p q) atTop (𝓝 (mediaL ρ p q)) := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.o_um_absoluto_atrai` (proof elided · prova elidida)

> ★★★ O UM ABSOLUTO ATRAI: com `betatgl > 0`, toda solução tende a `tr σ(0)·½·1`.

```lean
theorem o_um_absoluto_atrai (betatgl : ℝ) (hb : 0 < betatgl) (σ : ℝ → M2)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lind 0 (duasLeituras betatgl) (σ s) p q) s) (p q : Bool) :
    Tendsto (fun t => σ t p q) atTop (𝓝 ((trace (σ 0) • umAbsoluto) p q)) := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.o_um_absoluto_atrai_o_estado` (proof elided · prova elidida)

> ★★★ Com traço um, toda solução tende ao Um Absoluto `½·1`.

```lean
theorem o_um_absoluto_atrai_o_estado (betatgl : ℝ) (hb : 0 < betatgl) (σ : ℝ → M2)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lind 0 (duasLeituras betatgl) (σ s) p q) s)
    (h1 : trace (σ 0) = 1) (p q : Bool) :
    Tendsto (fun t => σ t p q) atTop (𝓝 (umAbsoluto p q)) := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.a_taxa_da_convergencia` (proof elided · prova elidida)

> ★★ A taxa da convergência: o que falta é `e^{−betatgl·t}·C₁ σ(0) + e^{−2·betatgl·t}·C₂ σ(0)`.

```lean
theorem a_taxa_da_convergencia (betatgl : ℝ) (hb : 0 ≤ betatgl) (σ : ℝ → M2)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lind 0 (duasLeituras betatgl) (σ s) p q) s)
    (t : ℝ) (ht : 0 ≤ t) :
    σ t - trace (σ 0) • umAbsoluto = ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • C1L (σ 0)
      + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) • C2L (σ 0) := …
```

**theorem** `TGLExt.AConvergenciaAoUmAbsoluto.a_taxa_e_exatamente_betatgl` (proof elided · prova elidida)

> ★★ A taxa é exatamente `betatgl`: no estado do bit, `fluxo t Pz = ½·1 + e^{−betatgl·t}·(Pz − ½·1)`.

```lean
theorem a_taxa_e_exatamente_betatgl (betatgl t : ℝ) :
    fluxo betatgl t Pz = umAbsoluto + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • (Pz - umAbsoluto) := …
```

### `TGLExt.AConvergenciaSemEsconderijo` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AConvergenciaSemEsconderijo.lean)

**theorem** `TGLExt.AConvergenciaSemEsconderijo.sem_esconderijo_toda_solucao_tende_ao_centro` (proof elided · prova elidida)

> Para `H` e saltos autoadjuntos, sem esconderijo, em matrizes de índice finito: toda solução
>     da equação mestra tende, entrada a entrada, a `(tr σ(0) / n) • 1`, com `n` a dimensão. Os
>     saltos quaisquer estão em `OsSaltosNaoAutoadjuntos` e `OConvergenciaDeFrigerio`, e a taxa em
>     `ATaxaDaConvergencia`. [OPEN]: a dimensão infinita. [KNOWN: Spohn 1977; Frigerio 1978.]

```lean
theorem sem_esconderijo_toda_solucao_tende_ao_centro {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao H L σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q)) := …
```

### `TGLExt.ACosmologiaEOProblemaDeCauchy` · v421 · 71 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACosmologiaEOProblemaDeCauchy.lean)

> # A cosmologia e o problema de Cauchy: FLRW plano em teorema, de Sitter como solução global curva,
> # e a existência (e unicidade) da métrica para toda densidade dada no tempo cósmico
>
> Sobre `OClausiusLocalEALeiNoPonto` (a lei de campo no ponto; o vácuo plano como solução global,
> `o_vacuo_plano_e_solucao_global`). Global, aqui: no atlas de uma só carta, o conjunto `univ` de
> `Coordinate4`.
>
> ## O que se prova (no registro gravitacional do kernel, com a conexão de Levi-Civita do kernel)
>
> 1. ★★★ `ricci_FLRW`, `einstein_FLRW`: para a métrica de FLRW plana `g = diag(1, −e^{2h}, −e^{2h}, −e^{2h})`
>    (assinatura `(+,−,−,−)` do kernel, `h = log a` suave), o Ricci e o Einstein do kernel
>    (`coordinateRicci`, `geometricEinsteinTensor`, a partir de `leviCivitaField`) SÃO
>    `Ric = diag(−3(h'' + h'²), A(h'' + 3h'²), …)` e `G = diag(3h'², −A(2h'' + 3h'²), …)`, `A = e^{2h}`.
> 2. ★★★ `registroFLRW`: o registro gravitacional (probabilidades + respostas) com essa métrica e a
>    fonte de fluido perfeito `T = diag(ρ, Ap, Ap, Ap)`; `a_lei_no_registro`: a lei de campo do kernel
>    `G + a·g = c·T` vale num ponto ⇔ as duas equações de Friedmann
>    `3h'² + a = cρ`, `−(2h'' + 3h'²) − a = cp` (`c = 2π/η`; `Λ = −a` na convenção `(+,−,−,−)`).
> 3. ★★★★ `o_universo_de_de_sitter_e_solucao_global`: `h(t) = Ht`, fonte nula, `a = −3H²`: a lei de
>    campo GLOBAL vale com constante única, a H3 nomeada vale, e o espaço é CURVO (`Ric = −3H²·g ≠ 0`
>    para `H ≠ 0`).
> 4. ★★★★★ `o_problema_de_cauchy_na_cosmologia`: para TODA densidade `ρ(t)` suave dada no tempo
>    cósmico com `cρ − a > 0`, e todo `h₀`, a métrica `h = h₀ + ∫₀ᵗ √((cρ − a)/3)` é suave, expande,
>    e o seu registro, com a pressão que a conservação pede (`p = −ρ − ρ'/(3h')`), satisfaz a lei de
>    campo global (constante única) e a H3 nomeada; e é a ÚNICA FLRW plana que expande com
>    `h(0) = h₀` e essa densidade (`a_solucao_cosmologica_e_unica`).
>
> ## Parede
>
> [OPEN]: a existência para fonte dada FORA do setor homogêneo e isotrópico (o problema de Cauchy
> local em calibre harmônico, EDP hiperbólica quasilinear [KNOWN: Choquet-Bruhat, 1952]), fora da
> Mathlib; a existência global em geral é falsa [KNOWN: Penrose, 1965; Hawking e Penrose, 1970]. A
> métrica é a de FLRW plana (seções espaciais planas); a densidade é dada no tempo cósmico, e a
> equação de estado que a amarra ao fator de escala não é tipada. `AFronteira` não é tocada:
> [OPEN]. Sem sorry, sem axiom.

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.fatorA`

> `A(t) = e^{2h(t)}`.

```lean
def fatorA (h : ℝ → ℝ) (t : ℝ) : ℝ := Real.exp (2 * h t)
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.fatorA_pos` (proof elided · prova elidida)

```lean
theorem fatorA_pos (h : ℝ → ℝ) (t : ℝ) : 0 < fatorA h t := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.deriv_fatorA` (proof elided · prova elidida)

```lean
theorem deriv_fatorA {h : ℝ → ℝ} (hh : Differentiable ℝ h) (t : ℝ) :
    deriv (fatorA h) t = 2 * deriv h t * fatorA h t := …
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.metricaFLRW`

```lean
def metricaFLRW (h : ℝ → ℝ) : TensorField4 := fun x =>
  Matrix.diagonal ![1, -fatorA h (x 0), -fatorA h (x 0), -fatorA h (x 0)]
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.inversaFLRW`

```lean
def inversaFLRW (h : ℝ → ℝ) : TensorField4 := fun x =>
  Matrix.diagonal ![1, -(fatorA h (x 0))⁻¹, -(fatorA h (x 0))⁻¹, -(fatorA h (x 0))⁻¹]
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.inversa_mul` (proof elided · prova elidida)

```lean
theorem inversa_mul (h : ℝ → ℝ) (x : Coordinate4) : inversaFLRW h x * metricaFLRW h x = 1 := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.mul_inversa` (proof elided · prova elidida)

```lean
theorem mul_inversa (h : ℝ → ℝ) (x : Coordinate4) : metricaFLRW h x * inversaFLRW h x = 1 := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.parcial_radial` (proof elided · prova elidida)

```lean
theorem parcial_radial (F : ℝ → ℝ) (hF : Differentiable ℝ F) (x : Coordinate4) (i : Fin 4) :
    coordinatePartial (fun y => F (y 0)) x i = if i = 0 then deriv F (x 0) else 0 := …
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.indE`

> Os coeficientes da métrica.

```lean
def indE (p q : Fin 4) : ℝ := if p = q ∧ p ≠ 0 then -1 else 0
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.ind0`

```lean
def ind0 (p q : Fin 4) : ℝ := if p = q ∧ p = 0 then 1 else 0
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.metrica_apply` (proof elided · prova elidida)

```lean
theorem metrica_apply (h : ℝ → ℝ) (y : Coordinate4) (p q : Fin 4) :
    metricaFLRW h y p q = indE p q * fatorA h (y 0) + ind0 p q := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.inversa_apply` (proof elided · prova elidida)

```lean
theorem inversa_apply (h : ℝ → ℝ) (y : Coordinate4) (p q : Fin 4) :
    inversaFLRW h y p q = indE p q * (fatorA h (y 0))⁻¹ + ind0 p q := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.jato_FLRW` (proof elided · prova elidida)

```lean
theorem jato_FLRW {h : ℝ → ℝ} (hh : Differentiable ℝ h) (x : Coordinate4) (i p q : Fin 4) :
    tensorFieldJet (metricaFLRW h) x i p q =
      if i = 0 then indE p q * (2 * deriv h (x 0) * fatorA h (x 0)) else 0 := …
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.coefA`

> Os coeficientes da conexão: `Γ^p_{jq} = α u + β u A`.

```lean
def coefA (j p q : Fin 4) : ℝ := if p ≠ 0 ∧ ((j = 0 ∧ p = q) ∨ (q = 0 ∧ j = p)) then 1 else 0
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.coefB`

```lean
def coefB (j p q : Fin 4) : ℝ := if p = 0 ∧ j = q ∧ q ≠ 0 then 1 else 0
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.gama_FLRW` (proof elided · prova elidida)

```lean
theorem gama_FLRW {h : ℝ → ℝ} (hh : Differentiable ℝ h) (y : Coordinate4) (j p q : Fin 4) :
    leviCivitaField (metricaFLRW h) (inversaFLRW h) y j p q =
      coefA j p q * deriv h (y 0) + coefB j p q * (deriv h (y 0) * fatorA h (y 0)) := …
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.conexaoM`

> A conexão de FLRW, num instante, em função de `u = h'`, `A`.

```lean
def conexaoM (u A : ℝ) (i : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of fun p q => coefA i p q * u + coefB i p q * (u * A)
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.jatoM`

> A derivada da conexão, em função de `u = h'`, `w = h''`, `A`.

```lean
def jatoM (u w A : ℝ) (i j : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of fun p q => if i = 0 then coefA j p q * w + coefB j p q * (w * A + u * (2 * u * A)) else 0
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.conexao_FLRW` (proof elided · prova elidida)

```lean
theorem conexao_FLRW {h : ℝ → ℝ} (hh : Differentiable ℝ h) (x : Coordinate4) :
    leviCivitaField (metricaFLRW h) (inversaFLRW h) x =
      conexaoM (deriv h (x 0)) (fatorA h (x 0)) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.jato_da_conexao` (proof elided · prova elidida)

```lean
theorem jato_da_conexao {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (x : Coordinate4) :
    connectionFirstJet (leviCivitaField (metricaFLRW h) (inversaFLRW h)) x =
      jatoM (deriv h (x 0)) (deriv (deriv h) (x 0)) (fatorA h (x 0)) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.ricci_algebra` (proof elided · prova elidida)

> ★ O tensor de Ricci de FLRW plano, na álgebra.

```lean
theorem ricci_algebra (u w A : ℝ) :
    (fun b j => ∑ a, (jatoM u w A a j - jatoM u w A j a + conexaoM u A a * conexaoM u A j - conexaoM u A j * conexaoM u A a) a b) =
      Matrix.diagonal ![-3 * (w + u ^ 2), A * (w + 3 * u ^ 2), A * (w + 3 * u ^ 2),
        A * (w + 3 * u ^ 2)] := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.ricci_FLRW` (proof elided · prova elidida)

```lean
theorem ricci_FLRW {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (x : Coordinate4) :
    coordinateRicci (leviCivitaField (metricaFLRW h) (inversaFLRW h)) x =
      Matrix.diagonal ![-3 * (deriv (deriv h) (x 0) + deriv h (x 0) ^ 2),
        fatorA h (x 0) * (deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2),
        fatorA h (x 0) * (deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2),
        fatorA h (x 0) * (deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2)] := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.escalar_FLRW` (proof elided · prova elidida)

```lean
theorem escalar_FLRW {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (x : Coordinate4) :
    coordinateScalarCurvature (inversaFLRW h) (leviCivitaField (metricaFLRW h) (inversaFLRW h)) x =
      -6 * deriv (deriv h) (x 0) - 12 * deriv h (x 0) ^ 2 := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.einstein_FLRW` (proof elided · prova elidida)

> ★★ O TENSOR DE EINSTEIN DE FLRW PLANO: `G = diag(3h'², −A(2h'' + 3h'²), …)`.

```lean
theorem einstein_FLRW {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (x : Coordinate4) :
    geometricEinsteinTensor (metricaFLRW h) (inversaFLRW h)
        (leviCivitaField (metricaFLRW h) (inversaFLRW h)) x =
      Matrix.diagonal ![3 * deriv h (x 0) ^ 2,
        -(fatorA h (x 0) * (2 * deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2)),
        -(fatorA h (x 0) * (2 * deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2)),
        -(fatorA h (x 0) * (2 * deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2))] := …
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.hubble`

> A taxa de Hubble que a densidade pede: `u = √((cρ − a)/3)`.

```lean
def hubble (c a : ℝ) (ρ : ℝ → ℝ) (t : ℝ) : ℝ := Real.sqrt ((c * ρ t - a) / 3)
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.pressao`

> A pressão que a conservação pede: `p = −ρ − ρ'/(3u)`.

```lean
def pressao (c a : ℝ) (ρ : ℝ → ℝ) (t : ℝ) : ℝ := -ρ t - deriv ρ t / (3 * hubble c a ρ t)
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.solucao`

> A solução: `h(t) = h₀ + ∫₀ᵗ u`.

```lean
def solucao (c a : ℝ) (ρ : ℝ → ℝ) (h0 : ℝ) (t : ℝ) : ℝ :=
  h0 + ∫ s in (0 : ℝ)..t, hubble c a ρ s
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.hubble_pos` (proof elided · prova elidida)

```lean
theorem hubble_pos (hpos : ∀ t, 0 < c * ρ t - a) (t : ℝ) : 0 < hubble c a ρ t := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.hubble_sq` (proof elided · prova elidida)

```lean
theorem hubble_sq (hpos : ∀ t, 0 < c * ρ t - a) (t : ℝ) :
    hubble c a ρ t ^ 2 = (c * ρ t - a) / 3 := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.hubble_suave` (proof elided · prova elidida)

```lean
theorem hubble_suave (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) :
    ContDiff ℝ ∞ (hubble c a ρ) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.deriv_hubble` (proof elided · prova elidida)

```lean
theorem deriv_hubble (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) (t : ℝ) :
    deriv (hubble c a ρ) t = c * deriv ρ t / (6 * hubble c a ρ t) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.deriv_solucao` (proof elided · prova elidida)

```lean
theorem deriv_solucao (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) (h0 : ℝ) :
    deriv (solucao c a ρ h0) = hubble c a ρ := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.solucao_diferenciavel` (proof elided · prova elidida)

```lean
theorem solucao_diferenciavel (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) (h0 : ℝ) :
    Differentiable ℝ (solucao c a ρ h0) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.solucao_suave` (proof elided · prova elidida)

```lean
theorem solucao_suave (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) (h0 : ℝ) :
    ContDiff ℝ ∞ (solucao c a ρ h0) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.solucao_zero` (proof elided · prova elidida)

```lean
theorem solucao_zero (h0 : ℝ) : solucao c a ρ h0 0 = h0 := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.friedmann_da_solucao` (proof elided · prova elidida)

> ★★★ AS DUAS EQUAÇÕES DE FRIEDMANN valem para a solução, com a pressão da conservação.

```lean
theorem friedmann_da_solucao (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a)
    (h0 : ℝ) (t : ℝ) :
    3 * deriv (solucao c a ρ h0) t ^ 2 + a = c * ρ t ∧
      -(2 * deriv (deriv (solucao c a ρ h0)) t + 3 * deriv (solucao c a ρ h0) t ^ 2) - a =
        c * pressao c a ρ t := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.unicidade` (proof elided · prova elidida)

> ★★★ UNICIDADE ENTRE OS QUE EXPANDEM: quem tem `h(0) = h₀`, `h' > 0` e a primeira equação de
>     Friedmann com a mesma densidade é a solução.

```lean
theorem unicidade (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) {h0 : ℝ} {k : ℝ → ℝ}
    (hk : Differentiable ℝ k) (hk0 : k 0 = h0) (hkpos : ∀ t, 0 < deriv k t)
    (hk1 : ∀ t, 3 * deriv k t ^ 2 + a = c * ρ t) : k = solucao c a ρ h0 := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.metricInverse_FLRW` (proof elided · prova elidida)

```lean
theorem metricInverse_FLRW (h : ℝ → ℝ) : metricInverse (metricaFLRW h) = inversaFLRW h := …
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.molduraFLRW`

```lean
def molduraFLRW (h : ℝ → ℝ) : TensorField4 := fun x =>
  Matrix.diagonal ![1, Real.exp (h (x 0)), Real.exp (h (x 0)), Real.exp (h (x 0))]
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.molduraInvFLRW`

```lean
def molduraInvFLRW (h : ℝ → ℝ) : TensorField4 := fun x =>
  Matrix.diagonal ![1, Real.exp (-h (x 0)), Real.exp (-h (x 0)), Real.exp (-h (x 0))]
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.moldura_mul` (proof elided · prova elidida)

```lean
theorem moldura_mul (h : ℝ → ℝ) (x : Coordinate4) : molduraFLRW h x * molduraInvFLRW h x = 1 := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.moldura_mul'` (proof elided · prova elidida)

```lean
theorem moldura_mul' (h : ℝ → ℝ) (x : Coordinate4) : molduraInvFLRW h x * molduraFLRW h x = 1 := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.exp_sq` (proof elided · prova elidida)

```lean
theorem exp_sq (s : ℝ) : Real.exp s * Real.exp s = Real.exp (2 * s) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.exp_neg_sq` (proof elided · prova elidida)

```lean
theorem exp_neg_sq (s : ℝ) : Real.exp (-s) * Real.exp (-s) = (Real.exp (2 * s))⁻¹ := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.metrica_da_moldura` (proof elided · prova elidida)

> ★ A métrica de FLRW é a da moldura `E = diag(1, eʰ, eʰ, eʰ)`: `g = Eᵀ η E`.

```lean
theorem metrica_da_moldura (h : ℝ → ℝ) : frameMetricField (molduraFLRW h) = metricaFLRW h := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.inversa_da_moldura` (proof elided · prova elidida)

```lean
theorem inversa_da_moldura (h : ℝ → ℝ) :
    inverseFrameMetricField (molduraInvFLRW h) = inversaFLRW h := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.lorentz_FLRW` (proof elided · prova elidida)

```lean
theorem lorentz_FLRW (h : ℝ → ℝ) (x : Coordinate4) : LorentzByCongruence (metricaFLRW h x) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.metrica_simetrica` (proof elided · prova elidida)

```lean
theorem metrica_simetrica (h : ℝ → ℝ) (x : Coordinate4) : (metricaFLRW h x)ᵀ = metricaFLRW h x := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.radial_suave` (proof elided · prova elidida)

```lean
theorem radial_suave {F : ℝ → ℝ} (hF : ContDiff ℝ ∞ F) :
    ContDiffOn ℝ ∞ (fun x : Coordinate4 => F (x 0)) univ := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.moldura_suave` (proof elided · prova elidida)

```lean
theorem moldura_suave {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) : SmoothMatrixOn univ (molduraFLRW h) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.molduraInv_suave` (proof elided · prova elidida)

```lean
theorem molduraInv_suave {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) :
    SmoothMatrixOn univ (molduraInvFLRW h) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.metrica_suave` (proof elided · prova elidida)

```lean
theorem metrica_suave {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) : SmoothMatrixOn univ (metricaFLRW h) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.inversa_suave` (proof elided · prova elidida)

```lean
theorem inversa_suave {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) : SmoothMatrixOn univ (inversaFLRW h) := …
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.fonteFLRW`

> A fonte de fluido perfeito em repouso: `T = diag(ρ, Ap, Ap, Ap)`.

```lean
def fonteFLRW (h ρ p : ℝ → ℝ) : TensorField4 := fun x =>
  Matrix.diagonal ![ρ (x 0), fatorA h (x 0) * p (x 0), fatorA h (x 0) * p (x 0),
    fatorA h (x 0) * p (x 0)]
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.fonte_simetrica` (proof elided · prova elidida)

```lean
theorem fonte_simetrica (h ρ p : ℝ → ℝ) (x : Coordinate4) : (fonteFLRW h ρ p x)ᵀ = fonteFLRW h ρ p x := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.fonte_suave` (proof elided · prova elidida)

```lean
theorem fonte_suave {h ρ p : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (hρ : ContDiff ℝ ∞ ρ)
    (hp : ContDiff ℝ ∞ p) : SmoothMatrixOn univ (fonteFLRW h ρ p) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.quad_suave` (proof elided · prova elidida)

```lean
theorem quad_suave {U : Set Coordinate4} {F : TensorField4} (hF : SmoothMatrixOn U F)
    (v : Coordinate4) : ContDiffOn ℝ ∞ (fun x => tensorQuad (F x) v) U := …
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.respostasFLRW`

> As respostas que codificam a fonte (as amostras da forma quadrática de `T` revertido no traço).

```lean
def respostasFLRW (h ρ p : ℝ → ℝ) (x : Coordinate4) : ResponseSamples :=
  sampleResponse (fun d => -Real.pi *
    tensorQuad (traceReverse (metricaFLRW h x) (inversaFLRW h x) (fonteFLRW h ρ p x)) d)
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.registroFLRW`

> ★★ O REGISTRO GRAVITACIONAL DE FLRW: métrica `g` em probabilidades, fonte `T` em respostas.

```lean
def registroFLRW (h ρ p : ℝ → ℝ) (hh : ContDiff ℝ ∞ h) (hρ : ContDiff ℝ ∞ ρ)
    (hp : ContDiff ℝ ∞ p) : GravitationalResponseRecord (univ : Set Coordinate4) where
  metric := encodeLorentzRecord univ (metricaFLRW h) (metrica_suave hh)
    (fun x _ => lorentz_FLRW h x)
  responses := respostasFLRW h ρ p
  smooth_responses := fun i => by
    have hF := trace_reverse_field_smooth univ (metricaFLRW h) (inversaFLRW h) (fonteFLRW h ρ p)
      (metrica_suave hh) (inversa_suave hh) (fonte_suave hh hρ hp)
    exact contDiffOn_const.mul (quad_suave hF (probeDirections i))
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.registro_metrica` (proof elided · prova elidida)

```lean
theorem registro_metrica : recordMetric (registroFLRW h ρ p hh hρ hp) = metricaFLRW h := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.registro_fonte` (proof elided · prova elidida)

```lean
theorem registro_fonte (x : Coordinate4) :
    recordSource (registroFLRW h ρ p hh hρ hp) x = fonteFLRW h ρ p x := …
```

**def** `TGLExt.ACosmologiaEOProblemaDeCauchy.telasFLRW`

> As telas de equilíbrio do registro (pela moldura, como no vácuo plano).

```lean
def telasFLRW : MetricScreenFamily (univ : Set Coordinate4)
    (recordMetric (registroFLRW h ρ p hh hρ hp)) := by
  rw [registro_metrica, ← metrica_da_moldura]
  intro q hq v hv hn
  rw [metrica_da_moldura, metricInverse_FLRW, ← inversa_da_moldura, ← metrica_da_moldura]
  exact localEquilibriumScreen univ isOpen_univ (molduraFLRW h) (molduraInvFLRW h)
    (fun x _ => moldura_mul h x) (fun x _ => moldura_mul' h x) (moldura_suave hh)
    (molduraInv_suave hh) q v hq hv hn
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.a_lei_no_registro` (proof elided · prova elidida)

> ★★★ A LEI DE CAMPO NO REGISTRO DE FLRW É FRIEDMANN: `G + a·g = c·T` num ponto ⇔
>     `3h'² + a = cρ` e `−(2h'' + 3h'²) − a = cp` no instante do ponto.

```lean
theorem a_lei_no_registro (c a : ℝ) (x : Coordinate4) :
    recordEinstein (registroFLRW h ρ p hh hρ hp) x + a • recordMetric (registroFLRW h ρ p hh hρ hp) x =
        c • recordSource (registroFLRW h ρ p hh hρ hp) x ↔
      3 * deriv h (x 0) ^ 2 + a = c * ρ (x 0) ∧
        -(2 * deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2) - a = c * p (x 0) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.a_lei_global_FLRW` (proof elided · prova elidida)

> ★★★ A LEI GLOBAL DE FLRW: se as equações de Friedmann valem em todo instante com a constante
>     `a`, a lei de campo global do kernel vale com constante ÚNICA, e a H3 nomeada vale.

```lean
theorem a_lei_global_FLRW {eta : ℝ} (heta : eta ≠ 0) (a : ℝ)
    (hF : ∀ t, 3 * deriv h t ^ 2 + a = (2 * Real.pi / eta) * ρ t ∧
      -(2 * deriv (deriv h) t + 3 * deriv h t ^ 2) - a = (2 * Real.pi / eta) * p t) :
    (∃! a' : ℝ, ∀ i x, x ∈ (fun _ : Unit => (univ : Set Coordinate4)) i →
      recordEinstein ((fun _ : Unit => registroFLRW h ρ p hh hρ hp) i) x +
        a' • recordMetric ((fun _ : Unit => registroFLRW h ρ p hh hρ hp) i) x =
        (2 * Real.pi / eta) • recordSource ((fun _ : Unit => registroFLRW h ρ p hh hρ hp) i) x) ∧
    NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => registroFLRW h ρ p hh hρ hp) (fun _ => telasFLRW hh hρ hp) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.contDiff_linear` (proof elided · prova elidida)

```lean
theorem contDiff_linear (H : ℝ) : ContDiff ℝ ∞ (fun t : ℝ => H * t) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.deriv_linear` (proof elided · prova elidida)

```lean
theorem deriv_linear (H : ℝ) : deriv (fun t : ℝ => H * t) = fun _ => H := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.o_universo_de_de_sitter_e_solucao_global` (proof elided · prova elidida)

> ★★★★ O UNIVERSO DE DE SITTER É SOLUÇÃO GLOBAL: `h(t) = Ht`, fonte nula, constante `a = −3H²`
>     (`Λ = 3H²`): a lei de campo global vale com constante única e a H3 nomeada vale; e o espaço é
>     curvo: `Ric = −3H²·g`, não nulo para `H ≠ 0`.

```lean
theorem o_universo_de_de_sitter_e_solucao_global (H : ℝ) {eta : ℝ} (heta : eta ≠ 0) :
    ((∃! a' : ℝ, ∀ i x, x ∈ (fun _ : Unit => (univ : Set Coordinate4)) i →
      recordEinstein ((fun _ : Unit => registroFLRW (fun t => H * t) (fun _ => 0) (fun _ => 0)
        (contDiff_linear H) contDiff_const contDiff_const) i) x +
        a' • recordMetric ((fun _ : Unit => registroFLRW (fun t => H * t) (fun _ => 0) (fun _ => 0)
          (contDiff_linear H) contDiff_const contDiff_const) i) x =
        (2 * Real.pi / eta) • recordSource ((fun _ : Unit => registroFLRW (fun t => H * t)
          (fun _ => 0) (fun _ => 0) (contDiff_linear H) contDiff_const contDiff_const) i) x) ∧
    NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => registroFLRW (fun t => H * t) (fun _ => 0) (fun _ => 0) (contDiff_linear H)
        contDiff_const contDiff_const)
      (fun _ => telasFLRW (contDiff_linear H) contDiff_const contDiff_const)) ∧
    (∀ x : Coordinate4, coordinateRicci (leviCivitaField (metricaFLRW (fun t => H * t))
      (inversaFLRW (fun t => H * t))) x = (-3 * H ^ 2) • metricaFLRW (fun t => H * t) x) ∧
    (H ≠ 0 → ∀ x : Coordinate4, coordinateRicci (leviCivitaField (metricaFLRW (fun t => H * t))
      (inversaFLRW (fun t => H * t))) x ≠ 0) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.pressao_suave` (proof elided · prova elidida)

```lean
theorem pressao_suave {c a : ℝ} {ρ : ℝ → ℝ} (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) :
    ContDiff ℝ ∞ (pressao c a ρ) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.o_problema_de_cauchy_na_cosmologia` (proof elided · prova elidida)

> ★★★★★ O PROBLEMA DE CAUCHY NA COSMOLOGIA: para toda densidade `ρ(t)` suave, dada no tempo
>     cósmico, com `cρ − a > 0` (`c = 2π/η`), e todo `h₀`, a métrica `h = h₀ + ∫₀ᵗ √((cρ − a)/3)`
>     é suave, começa em `h₀`, expande, e o seu registro, com a pressão que a conservação pede,
>     satisfaz a lei de campo global do kernel com constante única e a H3 nomeada.

```lean
theorem o_problema_de_cauchy_na_cosmologia {eta : ℝ} (heta : eta ≠ 0) (a : ℝ) {ρ : ℝ → ℝ}
    (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < (2 * Real.pi / eta) * ρ t - a) (h0 : ℝ) :
    solucao (2 * Real.pi / eta) a ρ h0 0 = h0 ∧
    (∀ t, 0 < deriv (solucao (2 * Real.pi / eta) a ρ h0) t) ∧
    ((∃! a' : ℝ, ∀ i x, x ∈ (fun _ : Unit => (univ : Set Coordinate4)) i →
      recordEinstein ((fun _ : Unit => registroFLRW (solucao (2 * Real.pi / eta) a ρ h0) ρ
        (pressao (2 * Real.pi / eta) a ρ) (solucao_suave hρ hpos h0) hρ (pressao_suave hρ hpos)) i) x +
        a' • recordMetric ((fun _ : Unit => registroFLRW (solucao (2 * Real.pi / eta) a ρ h0) ρ
          (pressao (2 * Real.pi / eta) a ρ) (solucao_suave hρ hpos h0) hρ
          (pressao_suave hρ hpos)) i) x =
        (2 * Real.pi / eta) • recordSource ((fun _ : Unit => registroFLRW
          (solucao (2 * Real.pi / eta) a ρ h0) ρ (pressao (2 * Real.pi / eta) a ρ)
          (solucao_suave hρ hpos h0) hρ (pressao_suave hρ hpos)) i) x) ∧
    NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => registroFLRW (solucao (2 * Real.pi / eta) a ρ h0) ρ (pressao (2 * Real.pi / eta) a ρ)
        (solucao_suave hρ hpos h0) hρ (pressao_suave hρ hpos))
      (fun _ => telasFLRW (solucao_suave hρ hpos h0) hρ (pressao_suave hρ hpos))) := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.a_solucao_cosmologica_e_unica` (proof elided · prova elidida)

> ★★★★ A SOLUÇÃO COSMOLÓGICA É ÚNICA: toda FLRW plana suave que expande, começa em `h₀` e cujo
>     registro (com a densidade `ρ` e qualquer pressão) satisfaz a lei de campo com a constante `a`
>     é a solução de `o_problema_de_cauchy_na_cosmologia`.

```lean
theorem a_solucao_cosmologica_e_unica {eta : ℝ} (a : ℝ) {ρ p k : ℝ → ℝ} (hρ : ContDiff ℝ ∞ ρ)
    (hp : ContDiff ℝ ∞ p) (hk : ContDiff ℝ ∞ k)
    (hpos : ∀ t, 0 < (2 * Real.pi / eta) * ρ t - a) {h0 : ℝ} (hk0 : k 0 = h0)
    (hexp : ∀ t, 0 < deriv k t)
    (hlaw : ∀ x : Coordinate4, recordEinstein (registroFLRW k ρ p hk hρ hp) x +
      a • recordMetric (registroFLRW k ρ p hk hρ hp) x =
      (2 * Real.pi / eta) • recordSource (registroFLRW k ρ p hk hρ hp) x) :
    k = solucao (2 * Real.pi / eta) a ρ h0 := …
```

**theorem** `TGLExt.ACosmologiaEOProblemaDeCauchy.a_cosmologia_em_sintese` (proof elided · prova elidida)

> ★★★★★ A COSMOLOGIA E O PROBLEMA DE CAUCHY, EM SÍNTESE:
>     (i) o Einstein do kernel para FLRW plano é `diag(3h'², −A(2h'' + 3h'²), …)`;
>     (ii) de Sitter é solução global curva (constante única, H3 nomeada, `Ric = −3H²·g`);
>     (iii) para toda densidade `ρ(t)` com `cρ − a > 0` e todo `h₀` há solução global que expande,
>     com a pressão da conservação, e ela é única entre as que expandem.

```lean
theorem a_cosmologia_em_sintese {eta : ℝ} (heta : eta ≠ 0) :
    (∀ (k : ℝ → ℝ), ContDiff ℝ ∞ k → ∀ x : Coordinate4,
      geometricEinsteinTensor (metricaFLRW k) (inversaFLRW k)
          (leviCivitaField (metricaFLRW k) (inversaFLRW k)) x =
        Matrix.diagonal ![3 * deriv k (x 0) ^ 2,
          -(fatorA k (x 0) * (2 * deriv (deriv k) (x 0) + 3 * deriv k (x 0) ^ 2)),
          -(fatorA k (x 0) * (2 * deriv (deriv k) (x 0) + 3 * deriv k (x 0) ^ 2)),
          -(fatorA k (x 0) * (2 * deriv (deriv k) (x 0) + 3 * deriv k (x 0) ^ 2))]) ∧
    (∀ H : ℝ, H ≠ 0 → ∀ x : Coordinate4, coordinateRicci (leviCivitaField
      (metricaFLRW (fun t => H * t)) (inversaFLRW (fun t => H * t))) x ≠ 0) ∧
    (∀ (a : ℝ) (ρ : ℝ → ℝ) (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < (2 * Real.pi / eta) * ρ t - a)
      (h0 : ℝ), ∃! k : ℝ → ℝ, ∃ hk : ContDiff ℝ ∞ k, k 0 = h0 ∧ (∀ t, 0 < deriv k t) ∧
        ∀ x : Coordinate4, recordEinstein (registroFLRW k ρ (pressao (2 * Real.pi / eta) a ρ) hk hρ
          (pressao_suave hρ hpos)) x + a • recordMetric (registroFLRW k ρ
            (pressao (2 * Real.pi / eta) a ρ) hk hρ (pressao_suave hρ hpos)) x =
          (2 * Real.pi / eta) • recordSource (registroFLRW k ρ (pressao (2 * Real.pi / eta) a ρ) hk
            hρ (pressao_suave hρ hpos)) x) := …
```

### `TGLExt.ACosturaDaEquacaoMestra` · v421 · 26 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/ACosturaDaEquacaoMestra.lean)

> # A costura da equação mestra: existência, unicidade e convergência
>
> Sobre `OAtratorSemEsconderijo`, `OCorteEAPerdaControlada`, `AConvergenciaAoUmAbsoluto` e
> `OMeioDaContencao`. A equação mestra é `σ' = lind H L σ`, entrada a entrada, em `[0, ∞)`.
>
> * ★★ `a_equacao_linear_tem_no_maximo_uma_solucao`: para todo mapa linear `G` das matrizes nas
>   matrizes, duas soluções de `σ' = G σ` em `[0, ∞)` com o mesmo valor inicial coincidem ali
>   [KNOWN: Lindelöf 1894; Grönwall 1919]. ★★★ `a_equacao_mestra_tem_no_maximo_uma_solucao`: o caso
>   `G = lind H L`, para todo Hamiltoniano e todos os saltos.
> * ★★ `a_equacao_linear_tem_solucao`: a solução existe em todo tempo, `σ t = exp(t·G) ρ`.
>   ★★★ `a_equacao_mestra_e_bem_posta`: existência e unicidade juntas para `lind H L`.
> * ★★★ `toda_solucao_do_corte_e_o_transporte`: com `C² = C`, `Cᴴ = C` e `betatgl > 0`, toda solução
>   do corte `√betatgl · C` é o transporte `fluxoDe` e tende à leitura `leituraDe C (σ 0)`.
> * ★★ `os_dois_transportes_das_duas_leituras_coincidem`: `fluxoDasDuas = fluxo`.
> * ★★★ `a_rotacao_amortecida_decai`: para `a' = −γ a + ω c`, `c' = −ω a` em `[0, ∞)`, com `γ > 0` e
>   `ω ≠ 0`, a função `Q = 4ω²a² + γ²c² + (γ a − 2ω c)²` (`lyapunov`) cumpre
>   `Q' = −2γ·(2ω²a² + (γ a − ω c)² + ω²c²)` e
>   `(2ω² + γ²)·(2ω²a² + (γ a − ω c)² + ω²c²) − ω²·Q = γ²·(3ω²a² + (γ a − ω c)²) ≥ 0`, logo
>   `Q(t) ≤ Q(0)·e^{−κ t}` com `κ = 2γω²/(2ω² + γ²)` [KNOWN: Lyapunov 1892].
> * ★★★★ `o_psion_com_preco_converge`: com `betatgl > 0` e `ω ≠ 0`, toda solução do psíon com
>   Hamiltoniano `(ω/2)·σ_x` e corte `√betatgl · Pz` tende a `tr σ(0)·½·1`: o traço não se move, a
>   parte simétrica das coerências decai com `betatgl/2`, e a parte antissimétrica com a diferença das
>   populações é a rotação amortecida com `γ = betatgl/2`.
>   ★★★★ `o_psion_com_preco_e_bem_posto_e_converge`: de todo valor inicial parte uma solução, ela é
>   a única em `[0, ∞)`, e tende a `tr ρ·½·1`.
>
> A convergência ao centro em toda dimensão finita, com `H` e saltos autoadjuntos sem esconderijo,
> é teorema em `AConvergenciaSemEsconderijo`; com saltos quaisquer, estado estacionário fiel e sem
> esconderijo, a convergência a esse estado é teorema em `OConvergenciaDeFrigerio`
> [KNOWN: Spohn 1977; Frigerio 1978], com taxa exponencial em `ATaxaDaConvergencia`. A taxa `κ/2` é
> uma cota inferior da taxa de decaimento; a taxa do modo mais lento é a `lacuna` de
> `OMeioDaContencao`, e a cota com a `lacuna` para toda solução não é tipada. A fronteira não é
> tocada: [OPEN]. Sem sorry, sem axiom.

**theorem** `TGLExt.ACosturaDaEquacaoMestra.derivada_por_entradas` (proof elided · prova elidida)

> A derivada de uma função com valores em `ι → ι → ℂ` (norma do máximo das entradas) é a
>     derivada entrada a entrada.

```lean
private theorem derivada_por_entradas (x : ℝ → ι → ι → ℂ) (D : ι → ι → ℂ) (s : ℝ) :
    HasDerivAt x D s ↔ ∀ p q, HasDerivAt (fun r => x r p q) (D p q) s := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.unicidade_no_espaco_normado` (proof elided · prova elidida)

> Unicidade para `x' = A x` num espaço normado, com `A` linear contínuo.

```lean
private theorem unicidade_no_espaco_normado {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (A : E →L[ℝ] E) (x y : ℝ → E)
    (hx : ∀ s, 0 ≤ s → HasDerivAt x (A (x s)) s)
    (hy : ∀ s, 0 ≤ s → HasDerivAt y (A (y s)) s)
    (h0 : x 0 = y 0) (t : ℝ) (ht : 0 ≤ t) : x t = y t := …
```

**def** `TGLExt.ACosturaDaEquacaoMestra.comoContinuo`

> Um mapa linear das matrizes nas matrizes, visto como linear contínuo sobre `ℝ` em
>     `ι → ι → ℂ`.

```lean
private noncomputable def comoContinuo (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ) :
    (ι → ι → ℂ) →L[ℝ] (ι → ι → ℂ) :=
  (LinearMap.toContinuousLinearMap (G : (ι → ι → ℂ) →ₗ[ℂ] (ι → ι → ℂ))).restrictScalars ℝ
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.comoContinuo_apply` (proof elided · prova elidida)

```lean
private theorem comoContinuo_apply (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ) (X : ι → ι → ℂ) :
    comoContinuo G X = G X := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.a_equacao_linear_tem_no_maximo_uma_solucao` (proof elided · prova elidida)

> ★★ UNICIDADE: duas soluções de `σ' = G σ` em `[0, ∞)`, com `G` linear e o mesmo valor
>     inicial, coincidem em `[0, ∞)`.

```lean
theorem a_equacao_linear_tem_no_maximo_uma_solucao (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ)
    (σ τ : ℝ → Matrix ι ι ℂ)
    (hσ : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => σ r p q) (G (σ s) p q) s)
    (hτ : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => τ r p q) (G (τ s) p q) s)
    (h0 : σ 0 = τ 0) (t : ℝ) (ht : 0 ≤ t) : σ t = τ t := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.existencia_no_espaco_normado` (proof elided · prova elidida)

> Existência para `x' = A x` num espaço de Banach: `x t = exp(t·A) ρ`.

```lean
private theorem existencia_no_espaco_normado {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] [CompleteSpace E] (A : E →L[ℝ] E) (ρ : E) :
    ∃ x : ℝ → E, x 0 = ρ ∧ ∀ s, HasDerivAt x (A (x s)) s := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.a_equacao_linear_tem_solucao` (proof elided · prova elidida)

> ★★ EXISTÊNCIA: `σ t = exp(t·G) ρ` parte de `ρ` e resolve `σ' = G σ` em todo tempo.

```lean
theorem a_equacao_linear_tem_solucao (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) :
    ∃ σ : ℝ → Matrix ι ι ℂ, σ 0 = ρ ∧
      ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => σ r p q) (G (σ s) p q) s := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.a_equacao_mestra_tem_no_maximo_uma_solucao` (proof elided · prova elidida)

> ★★★ A EQUAÇÃO MESTRA TEM NO MÁXIMO UMA SOLUÇÃO, para todo Hamiltoniano e todos os saltos.

```lean
theorem a_equacao_mestra_tem_no_maximo_uma_solucao (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ) (σ τ : ℝ → Matrix ι ι ℂ)
    (hσ : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => σ r p q) (lind H L (σ s) p q) s)
    (hτ : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => τ r p q) (lind H L (τ s) p q) s)
    (h0 : σ 0 = τ 0) (t : ℝ) (ht : 0 ≤ t) : σ t = τ t := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.a_equacao_mestra_e_bem_posta` (proof elided · prova elidida)

> ★★★ A EQUAÇÃO MESTRA É BEM POSTA: de todo `ρ` parte uma solução em todo tempo, e toda solução
>     em `[0, ∞)` com o mesmo valor inicial coincide com ela ali.

```lean
theorem a_equacao_mestra_e_bem_posta (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) :
    ∃ σ : ℝ → Matrix ι ι ℂ, σ 0 = ρ ∧
      (∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => σ r p q) (lind H L (σ s) p q) s) ∧
      ∀ τ : ℝ → Matrix ι ι ℂ,
        (∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => τ r p q) (lind H L (τ s) p q) s) →
        τ 0 = ρ → ∀ t, 0 ≤ t → τ t = σ t := …
```

**def** `TGLExt.ACosturaDaEquacaoMestra.geradorL`

> O gerador de um salto como mapa linear.

```lean
noncomputable def geradorL (L : Matrix ι ι ℂ) : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun := geradorDe L
  map_add' := geradorDe_add L
  map_smul' c ρ := by
    rw [geradorDe_smul]
    rfl
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.toda_solucao_do_corte_e_o_transporte` (proof elided · prova elidida)

> ★★★ TODA SOLUÇÃO DO CORTE É O TRANSPORTE: com `C² = C`, `Cᴴ = C` e `betatgl > 0`, toda
>     solução de `σ' = geradorDe (√betatgl · C) σ` em `[0, ∞)` é `fluxoDe` ali, e tende à leitura.

```lean
theorem toda_solucao_do_corte_e_o_transporte (C : Matrix ι ι ℂ) (hC : C * C = C)
    (hH : Cᴴ = C) (betatgl : ℝ) (hb : 0 < betatgl) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (geradorDe (saltoDoCorte betatgl C) (σ s) p q) s) :
    (∀ t, 0 ≤ t → σ t = fluxoDe C (Real.sqrt betatgl) 0 t (σ 0)) ∧
      ∀ p q, Tendsto (fun t => σ t p q) atTop (𝓝 (leituraDe C (σ 0) p q)) := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.mediaL_em_coordenadas` (proof elided · prova elidida)

```lean
theorem mediaL_em_coordenadas (X : M2) : mediaL X = (trace X / 2) • (1 : M2) := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.C1L_em_coordenadas` (proof elided · prova elidida)

```lean
theorem C1L_em_coordenadas (X : M2) : C1L X = cz X • sz + cx X • sx := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.C2L_em_coordenadas` (proof elided · prova elidida)

```lean
theorem C2L_em_coordenadas (X : M2) : C2L X = ca X • sa := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.os_dois_transportes_das_duas_leituras_coincidem` (proof elided · prova elidida)

> ★★ OS DOIS TRANSPORTES COINCIDEM: o transporte em coordenadas e o transporte pelas três
>     partes são a mesma função.

```lean
theorem os_dois_transportes_das_duas_leituras_coincidem (betatgl t : ℝ) (ρ : M2) :
    fluxoDasDuas betatgl t ρ = fluxo betatgl t ρ := …
```

**def** `TGLExt.ACosturaDaEquacaoMestra.lyapunov`

> A função de Lyapunov da rotação amortecida: `4ω²x² + γ²z² + (γ x − 2ω z)²`.

```lean
noncomputable def lyapunov (γ ω x z : ℝ) : ℝ :=
  4 * ω ^ 2 * (x * x) + γ ^ 2 * (z * z) + (γ * x - 2 * ω * z) * (γ * x - 2 * ω * z)
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.lyapunov_nonneg` (proof elided · prova elidida)

```lean
theorem lyapunov_nonneg (γ ω x z : ℝ) : 0 ≤ lyapunov γ ω x z := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.a_rotacao_amortecida_decai` (proof elided · prova elidida)

> ★★★ A ROTAÇÃO AMORTECIDA DECAI: `Q(t) ≤ Q(0)·e^{−κ t}` com `κ = 2γω²/(2ω² + γ²)`.

```lean
theorem a_rotacao_amortecida_decai (γ ω : ℝ) (hγ : 0 < γ) (hω : ω ≠ 0) (a c : ℝ → ℝ)
    (ha : ∀ s, 0 ≤ s → HasDerivAt a (-γ * a s + ω * c s) s)
    (hc : ∀ s, 0 ≤ s → HasDerivAt c (-ω * a s) s) (t : ℝ) (ht : 0 ≤ t) :
    lyapunov γ ω (a t) (c t)
      ≤ lyapunov γ ω (a 0) (c 0)
        * Real.exp (-(2 * γ * ω ^ 2 / (2 * ω ^ 2 + γ ^ 2) * t)) := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.a_rotacao_amortecida_tende_a_zero` (proof elided · prova elidida)

> ★★★ A ROTAÇÃO AMORTECIDA TENDE A ZERO: com `γ > 0` e `ω ≠ 0`, as duas coordenadas tendem a
>     zero.

```lean
theorem a_rotacao_amortecida_tende_a_zero (γ ω : ℝ) (hγ : 0 < γ) (hω : ω ≠ 0) (a c : ℝ → ℝ)
    (ha : ∀ s, 0 ≤ s → HasDerivAt a (-γ * a s + ω * c s) s)
    (hc : ∀ s, 0 ≤ s → HasDerivAt c (-ω * a s) s) :
    Tendsto a atTop (𝓝 0) ∧ Tendsto c atTop (𝓝 0) := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.parte_real_da_derivada` (proof elided · prova elidida)

```lean
private theorem parte_real_da_derivada (f : ℝ → ℂ) (f' : ℂ) (s : ℝ) (h : HasDerivAt f f' s) :
    HasDerivAt (fun r => (f r).re) f'.re s := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.parte_imaginaria_da_derivada` (proof elided · prova elidida)

```lean
private theorem parte_imaginaria_da_derivada (f : ℝ → ℂ) (f' : ℂ) (s : ℝ)
    (h : HasDerivAt f f' s) : HasDerivAt (fun r => (f r).im) f'.im s := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.tende_a_zero_pelas_partes` (proof elided · prova elidida)

```lean
private theorem tende_a_zero_pelas_partes (f : ℝ → ℂ)
    (hr : Tendsto (fun t => (f t).re) atTop (𝓝 0))
    (hi : Tendsto (fun t => (f t).im) atTop (𝓝 0)) : Tendsto f atTop (𝓝 0) := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.a_rotacao_amortecida_complexa` (proof elided · prova elidida)

> A rotação amortecida com valores complexos: as partes real e imaginária são, cada uma, a
>     rotação amortecida real.

```lean
theorem a_rotacao_amortecida_complexa (γ ω : ℝ) (hγ : 0 < γ) (hω : ω ≠ 0) (y w : ℝ → ℂ)
    (hy : ∀ s, 0 ≤ s → HasDerivAt y (((-γ : ℝ) : ℂ) * y s + ((ω : ℝ) : ℂ) * w s) s)
    (hw : ∀ s, 0 ≤ s → HasDerivAt w (((-ω : ℝ) : ℂ) * y s) s) :
    Tendsto y atTop (𝓝 0) ∧ Tendsto w atTop (𝓝 0) := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.o_psion_com_preco_converge` (proof elided · prova elidida)

> ★★★★ O PSÍON COM PREÇO CONVERGE: com `betatgl > 0` e `ω ≠ 0`, toda solução da equação mestra
>     do psíon em `[0, ∞)` tende a `tr σ(0)·½·1`, entrada a entrada.

```lean
theorem o_psion_com_preco_converge (betatgl ω : ℝ) (hb : 0 < betatgl) (hω : ω ≠ 0)
    (σ : ℝ → Matrix Bool Bool ℂ)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lindPsion betatgl ω (σ s) p q) s) (p q : Bool) :
    Tendsto (fun t => σ t p q) atTop (𝓝 ((trace (σ 0) • umAbsoluto) p q)) := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.o_psion_com_preco_converge_ao_um_absoluto` (proof elided · prova elidida)

> ★★★ Com traço um, toda solução do psíon com preço tende ao Um Absoluto `½·1`.

```lean
theorem o_psion_com_preco_converge_ao_um_absoluto (betatgl ω : ℝ) (hb : 0 < betatgl)
    (hω : ω ≠ 0) (σ : ℝ → Matrix Bool Bool ℂ)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lindPsion betatgl ω (σ s) p q) s)
    (h1 : trace (σ 0) = 1) (p q : Bool) :
    Tendsto (fun t => σ t p q) atTop (𝓝 (umAbsoluto p q)) := …
```

**theorem** `TGLExt.ACosturaDaEquacaoMestra.o_psion_com_preco_e_bem_posto_e_converge` (proof elided · prova elidida)

> ★★★★ O PSÍON COM PREÇO É BEM POSTO E CONVERGE: de todo `ρ` parte uma solução em todo tempo,
>     ela é a única em `[0, ∞)`, e tende a `tr ρ·½·1`.

```lean
theorem o_psion_com_preco_e_bem_posto_e_converge (betatgl ω : ℝ) (hb : 0 < betatgl)
    (hω : ω ≠ 0) (ρ : Matrix Bool Bool ℂ) :
    ∃ σ : ℝ → Matrix Bool Bool ℂ, σ 0 = ρ ∧
      (∀ (s : ℝ) (p q : Bool),
        HasDerivAt (fun r => σ r p q) (lindPsion betatgl ω (σ s) p q) s) ∧
      (∀ τ : ℝ → Matrix Bool Bool ℂ,
        (∀ s, 0 ≤ s → ∀ p q,
          HasDerivAt (fun r => τ r p q) (lindPsion betatgl ω (τ s) p q) s) →
        τ 0 = ρ → ∀ t, 0 ≤ t → τ t = σ t) ∧
      ∀ p q : Bool, Tendsto (fun t => σ t p q) atTop (𝓝 ((trace ρ • umAbsoluto) p q)) := …
```

