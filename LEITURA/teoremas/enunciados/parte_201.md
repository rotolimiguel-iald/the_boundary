<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 201 of 224 · parte 201 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_200.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_202.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OCocicloNoCentralizador` · v421 · 42 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCocicloNoCentralizador.lean)

> # O cociclo no centralizador: todo estado `ω(k* · k)` com `k` no centralizador `M_ω` tem
> # auto-operadores aproximados de toda razão `2ʲ` (o deslocamento de Cuntz `ρⁿ`)
>
> Sobre `OInvarianteDeConnesDeCuntz`, em que `HipoteseDoCociclo` é a hipótese nomeada e os
> auto-operadores aproximados valem no vácuo, nos estados com `k S_{μ₀} = c S_{μ₀}`, na órbita
> unitária e pelas isometrias do comutante (`ACotaDoCocicloNoResolvente` lê a hipótese no
> resolvente). Este módulo prova-os em todo o centralizador `M_ω`.
>
> ## A ideia (sem cociclo, sem `Δ_ψ^{it}`)
>
> * O deslocamento de Cuntz `ρ(z) = S₀ z S₀* + S₁ z S₁*` é um `*`-endomorfismo unital de `M`
>   (`rho_mul`, `star_rho`, `rho_one`) que preserva o grau do calibre (`grau_rho`), e
>   `ρⁿ(z)` COMUTA com todo monômio `S_γ S_δ*` com `|γ| = |δ| ≤ n` (`rho_iter_comuta`).
> * `x_n = ρⁿ(S_α)` é isometria de grau `|α|`, auto-operador EXATO do vácuo de razão `2^{−|α|}`
>   (`adjunto_do_grau`, para todo elemento de grau fixo, não só monômios).
> * O ESPELHO: para `x` de grau `j`, `xΩ = x♮Ω` com `x♮ = d_j⁻¹ · J x* J ∈ M′`
>   (`star_do_grau`, `espelho_vacuo`); logo `[x, k]Ω = (x − x♮)(kΩ)` para todo `k ∈ M`
>   (`comutador_no_vacuo`): o comutador só depende do VETOR `kΩ`.
> * `x_n − x_n♮` anula os vetores `S_γS_δ*Ω`, `|γ| = |δ| ≤ n`, e é uniformemente limitado; por
>   densidade, `(x_n − x_n♮)η → 0` para todo `η` do autoespaço `H₀ = ran P₀` (`anula_no_autoespaco`).
> * O DESVIO (quadro geral): se `x` é auto-operador exato de `ξ₀` e `ξ = kξ₀`, o defeito de `x`
>   no estado de `ξ` é medido por `‖[x, k]ξ₀‖` e `‖[x*, k]ξ₀‖` (`o_desvio`).
>
> ## O que se prova
>
> * ★★★★★ `o_cociclo_no_centralizador`: se `k ∈ M` e `kΩ ∈ H₀` (`kΩ ≠ 0`), o estado de `kΩ`
>   tem, para todo `j ∈ ℤ` e todo `ε > 0`, um auto-operador aproximado de razão `2ʲ`.
> * ★★★★★ `a_parede_vale_em_todo_o_centralizador`: o mesmo para `ξ = w u k Ω` com `k` no
>   centralizador `M_ω` (`k ≠ 0`), `u ∈ M` unitário, `w ∈ M′` isometria; e
>   `{0} ∪ {2ᵏ} ⊆ Sp(Δ_ψ)` para todos esses estados `ψ = ω(k* u* · u k)`.
> * ★★★★ `a_parede_do_cociclo_fica_fora_do_centralizador`: a `HipoteseDoCociclo` equivale à
>   `HipoteseDoCocicloForaDoCentralizador`, a mesma afirmação só para os vetores fiéis que NÃO
>   se escrevem `w u k Ω` com `k ∈ M_ω`.
> * ★★★★ `o_tipo_III_meio_dada_a_parede_fora`: com ela, `S(M) = {0} ∪ {2ᵏ}` e `λ = 1/2`.
>
> [OPEN]: `HipoteseDoCocicloForaDoCentralizador`, os vetores fiéis que não se escrevem `w u k Ω`
> com `k ∈ M_ω`; o transporte para eles é o cociclo de Connes [KNOWN: Connes, 1973], não tipado.
> O tipo III_½ é a leitura de `S(M) = {0} ∪ {2ᵏ}` na classificação de Connes [KNOWN: Connes, 1973];
> o tipo não é tipado. `AFronteira` não é tocada: [OPEN]. Sem sorry, sem axiom.

**theorem** `TGLExt.OCocicloNoCentralizador.o_desvio` (proof elided · prova elidida)

> ★★★★ O DESVIO: se `x` é auto-operador EXATO de razão `l` para `ξ₀` e `k ∈ A`, então no
>     estado de `ξ = kξ₀` o defeito de `x` é medido pelos comutadores `[x*, k]ξ₀` e `[x, k]ξ₀`.

```lean
theorem o_desvio {ξ0 : E} {x k : E →L[ℂ] E} (hk : k ∈ A) {l : ℝ}
    (h : (star x ξ0, (l : ℂ) • x ξ0) ∈ grafoAdj A ξ0) {y : E →L[ℂ] E} (hy : y ∈ A) :
    ‖⟪star y (k ξ0), star x (k ξ0)⟫_ℂ - (l : ℂ) * ⟪x (k ξ0), y (k ξ0)⟫_ℂ‖ ≤
      ‖star y (k ξ0)‖ * ‖(star x * k - k * star x) ξ0‖ +
        |l| * (‖(x * k - k * x) ξ0‖ * ‖y (k ξ0)‖) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.autooperador_do_desvio` (proof elided · prova elidida)

> ★★★ DO DESVIO AO AUTO-OPERADOR: um `x` com defeito `δ` e `δ ≤ ε‖xξ‖`, normalizado, é
>     auto-operador aproximado de erro `ε`.

```lean
theorem autooperador_do_desvio {ξ : E} {x : E →L[ℂ] E} (hx : x ∈ A) {l ε δ : ℝ}
    (hpos : 0 < ‖x ξ‖)
    (hδ : ∀ y ∈ A, ‖⟪star y ξ, star x ξ⟫_ℂ - (l : ℂ) * ⟪x ξ, y ξ⟫_ℂ‖ ≤
      δ * (‖y ξ‖ + ‖star y ξ‖))
    (hδε : δ ≤ ε * ‖x ξ‖) :
    AutooperadorAproximado A ξ l ε (((‖x ξ‖⁻¹ : ℝ) : ℂ) • x) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.contracao_da_coisometria` (proof elided · prova elidida)

> O adjunto de uma isometria é contração.

```lean
theorem contracao_da_coisometria {u : E →L[ℂ] E} (h : star u * u = 1) (w : E) :
    ‖star u w‖ ≤ ‖w‖ := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.star_do_grau` (proof elided · prova elidida)

> ★★★ Para `x` de grau `j`: `x*Ω = d_j · J(xΩ)`.

```lean
theorem star_do_grau {j : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau j x) :
    star x vacuo = ((dR j : ℝ) : ℂ) • J (x vacuo) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.adjunto_do_grau` (proof elided · prova elidida)

> ★★★★ TODO ELEMENTO DE GRAU `j` É AUTO-OPERADOR EXATO DO VÁCUO, de razão `2^{−j}`:
>     `(x*Ω, 2^{−j} xΩ)` está no gráfico de `S*` (não só os monômios).

```lean
theorem adjunto_do_grau {j : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau j x) :
    (star x vacuo, (((2 : ℝ) ^ (-j) : ℝ) : ℂ) • x vacuo) ∈ grafoAdj M vacuo := …
```

**def** `TGLExt.OCocicloNoCentralizador.espelho`

> O ESPELHO de `x` de grau `j`: `x♮ = d_j⁻¹ · J x* J`.

```lean
noncomputable def espelho (j : ℤ) (x : HGNS →L[ℂ] HGNS) : HGNS →L[ℂ] HGNS :=
  (((dR j)⁻¹ : ℝ) : ℂ) • conjJ (star x)
```

**theorem** `TGLExt.OCocicloNoCentralizador.espelho_comutante` (proof elided · prova elidida)

```lean
theorem espelho_comutante (j : ℤ) {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) :
    espelho j x ∈ M.commutant := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.espelho_vacuo` (proof elided · prova elidida)

> ★★★ `x♮ Ω = x Ω`: o vetor de `x` é o de um operador do comutante.

```lean
theorem espelho_vacuo {j : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau j x) :
    espelho j x vacuo = x vacuo := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.norma_do_espelho` (proof elided · prova elidida)

```lean
theorem norma_do_espelho (j : ℤ) (x : HGNS →L[ℂ] HGNS) (w : HGNS) :
    ‖espelho j x w‖ = (dR j)⁻¹ * ‖star x (J w)‖ := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.comutador_no_vacuo` (proof elided · prova elidida)

> ★★★★ O COMUTADOR SÓ DEPENDE DO VETOR: `[x, k]Ω = (x − x♮)(kΩ)` para todo `k ∈ M`.

```lean
theorem comutador_no_vacuo {j : ℤ} {x k : HGNS →L[ℂ] HGNS} (hx : Grau j x) (hk : k ∈ M) :
    (x * k - k * x) vacuo = (x - espelho j x) (k vacuo) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.anula_vec` (proof elided · prova elidida)

> `x − x♮` anula `S_γS_δ*Ω` quando `x` comuta com `S_γS_δ*`.

```lean
theorem anula_vec {j : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau j x) {m : Mono}
    (hc : x * opM m = opM m * x) : (x - espelho j x) (vec m) = 0 := …
```

**def** `TGLExt.OCocicloNoCentralizador.rho`

> O deslocamento `ρ(z) = S₀ z S₀* + S₁ z S₁*`.

```lean
noncomputable def rho (z : HGNS →L[ℂ] HGNS) : HGNS →L[ℂ] HGNS :=
  S false * z * star (S false) + S true * z * star (S true)
```

**theorem** `TGLExt.OCocicloNoCentralizador.Sstar_S_mul` (proof elided · prova elidida)

```lean
theorem Sstar_S_mul (c d : Bool) (X : HGNS →L[ℂ] HGNS) :
    star (S c) * (S d * X) = if c = d then X else 0 := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.rho_S` (proof elided · prova elidida)

```lean
theorem rho_S (z : HGNS →L[ℂ] HGNS) (b : Bool) : rho z * S b = S b * z := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.rho_mul` (proof elided · prova elidida)

```lean
theorem rho_mul (a b : HGNS →L[ℂ] HGNS) : rho a * rho b = rho (a * b) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.rho_one` (proof elided · prova elidida)

```lean
theorem rho_one : rho 1 = 1 := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.star_rho` (proof elided · prova elidida)

```lean
theorem star_rho (z : HGNS →L[ℂ] HGNS) : star (rho z) = rho (star z) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.rho_mem` (proof elided · prova elidida)

```lean
theorem rho_mem {z : HGNS →L[ℂ] HGNS} (hz : z ∈ M) : rho z ∈ M := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.grau_add` (proof elided · prova elidida)

```lean
theorem grau_add {j : ℤ} {a b : HGNS →L[ℂ] HGNS} (ha : Grau j a) (hb : Grau j b) :
    Grau j (a + b) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.grau_conj` (proof elided · prova elidida)

```lean
theorem grau_conj {j : ℤ} {z : HGNS →L[ℂ] HGNS} (hz : Grau j z) (b : Bool) :
    Grau j (S b * z * star (S b)) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.grau_rho` (proof elided · prova elidida)

> ★★★ O deslocamento preserva o grau do calibre.

```lean
theorem grau_rho {j : ℤ} {z : HGNS →L[ℂ] HGNS} (hz : Grau j z) : Grau j (rho z) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.grau_rho_iter`

```lean
theorem grau_rho_iter {j : ℤ} {z : HGNS →L[ℂ] HGNS} (hz : Grau j z) :
    ∀ n : ℕ, Grau j (rho^[n] z)
  | 0 => hz
  | n + 1 => by
    rw [Function.iterate_succ_apply']
    exact grau_rho (grau_rho_iter hz n)
```

**theorem** `TGLExt.OCocicloNoCentralizador.star_rho_iter`

```lean
theorem star_rho_iter (z : HGNS →L[ℂ] HGNS) : ∀ n : ℕ, star (rho^[n] z) = rho^[n] (star z)
  | 0 => rfl
  | n + 1 => by
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', star_rho, star_rho_iter z n]
```

**theorem** `TGLExt.OCocicloNoCentralizador.rho_iter_mul`

```lean
theorem rho_iter_mul (a b : HGNS →L[ℂ] HGNS) :
    ∀ n : ℕ, rho^[n] a * rho^[n] b = rho^[n] (a * b)
  | 0 => rfl
  | n + 1 => by
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', Function.iterate_succ_apply',
      rho_mul, rho_iter_mul a b n]
```

**theorem** `TGLExt.OCocicloNoCentralizador.isometria_rho_iter` (proof elided · prova elidida)

> ★★★ `ρⁿ(S_α)` é isometria.

```lean
theorem isometria_rho_iter (α : List Bool) (n : ℕ) :
    star (rho^[n] (Sw α)) * rho^[n] (Sw α) = 1 := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.rho_iter_S`

```lean
theorem rho_iter_S (w : HGNS →L[ℂ] HGNS) :
    ∀ γ : List Bool, rho^[γ.length] w * Sw γ = Sw γ * w
  | [] => by
    show w * (1 : HGNS →L[ℂ] HGNS) = 1 * w
    rw [mul_one, one_mul]
  | b :: γ => by
    show rho^[γ.length + 1] w * (S b * Sw γ) = (S b * Sw γ) * w
    rw [Function.iterate_succ_apply', ← mul_assoc, rho_S, mul_assoc, rho_iter_S w γ, ← mul_assoc]
```

**theorem** `TGLExt.OCocicloNoCentralizador.Sstar_rho_iter` (proof elided · prova elidida)

```lean
theorem Sstar_rho_iter (w : HGNS →L[ℂ] HGNS) (δ : List Bool) :
    star (Sw δ) * rho^[δ.length] w = w * star (Sw δ) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.rho_iter_comuta` (proof elided · prova elidida)

> ★★★★ `ρⁿ(z)` COMUTA com todo monômio do centralizador `S_γS_δ*`, `|γ| = |δ| ≤ n`.

```lean
theorem rho_iter_comuta (z : HGNS →L[ℂ] HGNS) {n : ℕ} {m : Mono}
    (hl : m.1.length = m.2.length) (hn : m.1.length ≤ n) :
    rho^[n] z * opM m = opM m * rho^[n] z := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.lag_zero_iff` (proof elided · prova elidida)

```lean
theorem lag_zero_iff (m : Mono) : lag m = 0 ↔ m.1.length = m.2.length := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.comuta_star` (proof elided · prova elidida)

> A comutação com os monômios de grau `0` passa ao adjunto.

```lean
theorem comuta_star {x : HGNS →L[ℂ] HGNS} {n : ℕ}
    (h : ∀ m : Mono, lag m = 0 → m.1.length ≤ n → x * opM m = opM m * x)
    (m : Mono) (hm : lag m = 0) (hn : m.1.length ≤ n) :
    star x * opM m = opM m * star x := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.contracao_P` (proof elided · prova elidida)

```lean
theorem contracao_P (k : ℤ) (u : HGNS) : ‖P k u‖ ≤ ‖u‖ := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.anula_no_finito` (proof elided · prova elidida)

> Num vetor de suporte finito, `Y_n` anula `P₀(emb q)` a partir de algum `N`.

```lean
theorem anula_no_finito (Y : ℕ → HGNS →L[ℂ] HGNS)
    (hY : ∀ n (m : Mono), lag m = 0 → m.1.length ≤ n → Y n (vec m) = 0) (q : Mono →₀ ℂ) :
    ∃ N : ℕ, ∀ n, N ≤ n → Y n (P 0 (emb q)) = 0 := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.anula_no_autoespaco` (proof elided · prova elidida)

> ★★★★ A DENSIDADE: se `Y_n` anula os monômios de grau `0` de tamanho `≤ n` e é
>     uniformemente limitado, `Y_n η → 0` para todo `η ∈ H₀`.

```lean
theorem anula_no_autoespaco (Y : ℕ → HGNS →L[ℂ] HGNS)
    (hY : ∀ n (m : Mono), lag m = 0 → m.1.length ≤ n → Y n (vec m) = 0)
    {C : ℝ} (hC0 : 0 ≤ C) (hC : ∀ n w, ‖Y n w‖ ≤ C * ‖w‖) {η : HGNS} (hη : P 0 η = η)
    {δ : ℝ} (hδ : 0 < δ) :
    ∃ N : ℕ, ∀ n, N ≤ n → ‖Y n η‖ ≤ δ := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.maquina` (proof elided · prova elidida)

> ★★★★★ A MÁQUINA: uma sequência `X_n` de grau `g`, uniformemente limitada (com o adjunto),
>     comutando com os monômios de grau `0` de tamanho `≤ n`, e com `‖X_n w‖ + ‖(X_n − X_n♮)w‖`
>     limitado por baixo, dá auto-operadores aproximados de razão `2^{−g}` a todo estado `kΩ`
>     com `kΩ ∈ H₀`.

```lean
theorem maquina {g : ℤ} (X : ℕ → HGNS →L[ℂ] HGNS) (hX : ∀ n, Grau g (X n))
    (hcomm : ∀ n (m : Mono), lag m = 0 → m.1.length ≤ n → X n * opM m = opM m * X n)
    {C : ℝ} (hC0 : 0 ≤ C) (hC : ∀ n w, ‖X n w‖ ≤ C * ‖w‖ ∧ ‖star (X n) w‖ ≤ C * ‖w‖)
    {c0 : ℝ} (hc0 : 0 < c0)
    (hlow : ∀ n w, c0 * ‖w‖ ≤ ‖X n w‖ + ‖(X n - espelho g (X n)) w‖)
    {k : HGNS →L[ℂ] HGNS} (hk : k ∈ M) (hk0 : P 0 (k vacuo) = k vacuo) (hne : k vacuo ≠ 0)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ x, AutooperadorAproximado M (k vacuo) ((2 : ℝ) ^ (-g)) ε x := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.grau_palavra` (proof elided · prova elidida)

```lean
theorem grau_palavra (a : ℕ) : Grau (a : ℤ) (Sw (List.replicate a false)) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.o_cociclo_no_centralizador` (proof elided · prova elidida)

> ★★★★★ O COCICLO NO CENTRALIZADOR: se `k ∈ M` e `kΩ ∈ H₀` (o autoespaço de grau `0`,
>     isto é, `Δ_ω(kΩ) = kΩ`), `kΩ ≠ 0`, então o estado de `kΩ` tem, para todo `j ∈ ℤ` e todo
>     `ε > 0`, um auto-operador aproximado de razão `2ʲ`: `ρⁿ(S₀ʲ)*` (`j ≥ 0`) ou `ρⁿ(S₀^{−j})`
>     (`j ≤ 0`), normalizado, com `n` grande.

```lean
theorem o_cociclo_no_centralizador {k : HGNS →L[ℂ] HGNS} (hk : k ∈ M)
    (hk0 : P 0 (k vacuo) = k vacuo) (hne : k vacuo ≠ 0) (j : ℤ) (ε : ℝ) (hε : 0 < ε) :
    ∃ x, AutooperadorAproximado M (k vacuo) ((2 : ℝ) ^ j) ε x := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.a_parede_vale_em_todo_o_centralizador` (proof elided · prova elidida)

> ★★★★★ A PAREDE VALE EM TODO O CENTRALIZADOR: para `k` no centralizador `M_ω`, `k ≠ 0`,
>     `u ∈ M` unitário e `w ∈ M′` isometria, o estado de `ξ = w u k Ω`, isto é
>     `ψ = ω(k* u* · u k)`, tem auto-operadores aproximados de toda razão `2ʲ`; logo
>     `{0} ∪ {2ᵏ} ⊆ Sp(Δ_ψ)`.

```lean
theorem a_parede_vale_em_todo_o_centralizador {k u w : HGNS →L[ℂ] HGNS} (hk : Centralizador k)
    (hk0 : k ≠ 0) (hu : u ∈ M) (hu1 : star u * u = 1) (hu2 : u * star u = 1)
    (hw : w ∈ M.commutant) (hw1 : star w * w = 1) :
    (∀ j : ℤ, ∀ ε : ℝ, 0 < ε →
      ∃ x, AutooperadorAproximado M (w (u (k vacuo))) ((2 : ℝ) ^ j) ε x) ∧
    {0} ∪ Set.range potDois ⊆ espectroDe M (w (u (k vacuo))) := …
```

**def** `TGLExt.OCocicloNoCentralizador.NoCentralizador`

> Os vetores da família do centralizador: `ξ = w u k Ω`, `k ∈ M_ω`, `u ∈ M` unitário,
>     `w ∈ M′` isometria (os estados `ω(k* u* · u k)`).

```lean
def NoCentralizador (ξ : HGNS) : Prop :=
  ∃ w u k : HGNS →L[ℂ] HGNS, w ∈ M.commutant ∧ star w * w = 1 ∧ u ∈ M ∧
    star u * u = 1 ∧ u * star u = 1 ∧ Centralizador k ∧ ξ = w (u (k vacuo))
```

**def** `TGLExt.OCocicloNoCentralizador.HipoteseDoCocicloForaDoCentralizador`

> PAREDE [OPEN], como hipótese: a `HipoteseDoCociclo` só para os vetores fiéis FORA da
>     família do centralizador.

```lean
def HipoteseDoCocicloForaDoCentralizador : Prop :=
  ∀ ξ : HGNS, Ciclico M ξ → Separador M ξ → ¬ NoCentralizador ξ →
    ∀ k : ℤ, ∀ ε : ℝ, 0 < ε → ∃ x, AutooperadorAproximado M ξ ((2 : ℝ) ^ k) ε x
```

**theorem** `TGLExt.OCocicloNoCentralizador.a_parede_do_cociclo_fica_fora_do_centralizador` (proof elided · prova elidida)

> ★★★★ A PAREDE DO COCICLO FICA FORA DO CENTRALIZADOR: `HipoteseDoCociclo` equivale à
>     mesma afirmação restrita aos vetores fiéis fora da família `NoCentralizador`.

```lean
theorem a_parede_do_cociclo_fica_fora_do_centralizador :
    HipoteseDoCociclo ↔ HipoteseDoCocicloForaDoCentralizador := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.o_tipo_III_meio_dada_a_parede_fora` (proof elided · prova elidida)

> ★★★★ O INVARIANTE DADA A HIPÓTESE FORA DO CENTRALIZADOR: `S(M) = {0} ∪ {2ᵏ}`, e o único
>     `q ∈ (0, 1)` cujas potências inteiras são `S(M)` sem o `0` é `1/2` (tipo III_½ na
>     classificação de Connes [KNOWN: Connes, 1973]; o tipo não é tipado).

```lean
theorem o_tipo_III_meio_dada_a_parede_fora (h : HipoteseDoCocicloForaDoCentralizador) :
    invarianteS M = {0} ∪ Set.range potDois ∧
    ∀ q : ℝ, 0 < q → q < 1 →
      (invarianteS M \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2) := …
```

**theorem** `TGLExt.OCocicloNoCentralizador.o_cociclo_no_centralizador_em_sintese` (proof elided · prova elidida)

> ★★★★★ O COCICLO NO CENTRALIZADOR, EM SÍNTESE:
>     (i) todo elemento de grau `j` é auto-operador exato do vácuo, de razão `2^{−j}`;
>     (ii) `ρⁿ(S_α)` é isometria que comuta com os monômios de grau `0` de tamanho `≤ n`;
>     (iii) todo estado `ω(k* u* · u k)` com `k ∈ M_ω` tem auto-operadores de toda razão `2ʲ`;
>     (iv) a `HipoteseDoCociclo` equivale à hipótese fora do centralizador, e esta dá
>     `S(M) = {0} ∪ {2ᵏ}`.

```lean
theorem o_cociclo_no_centralizador_em_sintese :
    (∀ j : ℤ, ∀ x : HGNS →L[ℂ] HGNS, Grau j x →
      (star x vacuo, (((2 : ℝ) ^ (-j) : ℝ) : ℂ) • x vacuo) ∈ grafoAdj M vacuo) ∧
    (∀ (α : List Bool) (n : ℕ), star (rho^[n] (Sw α)) * rho^[n] (Sw α) = 1 ∧
      ∀ m : Mono, lag m = 0 → m.1.length ≤ n →
        rho^[n] (Sw α) * opM m = opM m * rho^[n] (Sw α)) ∧
    (∀ k u w : HGNS →L[ℂ] HGNS, Centralizador k → k ≠ 0 → u ∈ M → star u * u = 1 →
      u * star u = 1 → w ∈ M.commutant → star w * w = 1 →
      {0} ∪ Set.range potDois ⊆ espectroDe M (w (u (k vacuo)))) ∧
    (HipoteseDoCociclo ↔ HipoteseDoCocicloForaDoCentralizador) ∧
    (HipoteseDoCocicloForaDoCentralizador → invarianteS M = {0} ∪ Set.range potDois) := …
```

### `TGLExt.OCodigoBinarioEAPentada` · v421 · 38 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCodigoBinarioEAPentada.lean)

> # O código binário gera a pêntada: o fator de H1 e de H3
>
> Leitura [ONTO]: a luz é o próprio código binário, porque o range comprime em um estado puro e um
> estado constante, que é o Um inscrito; essa distinção gera a própria identidade, que gera a
> pêntada: é o fator de H1 e de H3.
>
> As definições são as do kernel selado. A **pêntada** é a conclusão do teorema mestre
> `emergence_master_full_triad` (v74, `TriadMaster`): de H1 ∧ H2 ∧ H3 seguem (1) o canto de Breuer
> `0 < τ(ker) < ⊤`, (2) o Nome pesa 1 (`τ/τ = 1`), (3) o coframe dual `E⁻¹E = 1`, (4) a métrica
> soldada lorentziana por congruência e (5) Clausius com o coeficiente de Einstein,
> `δQ = κ·δA/(8πG)`. **H1** (MIGUEL) é o certificado `SusyRelativeData` (núcleo não nulo sob um gap
> de peso finito); **H2** (CARTAN) é o four-frame invertível; **H3** (EINSTEIN) é o certificado
> `HorizonEquilibriumData` (`T = κ/2π`, `δS = δA/4G`, `δQ = T·δS`). O código binário é o de
> `ALuzEOZeroModular`: o estado do passo `diag(1, w)/(1 + w)`, com o polo constante `½·1`
> (o Um inscrito, `w = 1`) e o polo puro `Pz` (`w = 0`, nunca alcançado em passo finito).
>
> 1. A DISTINÇÃO GERA A IDENTIDADE. ★★★ `a_distincao_gera_a_identidade`: o polo puro `Pz` e o seu
>    complemento, o lock `1 − Pz`, são projetores ortogonais que somam a identidade; o Um inscrito é
>    a média deles, `½·1 = ½·Pz + ½·(1 − Pz)`, de traço 1 (ω(I) = 1). ★★★
>    `a_paridade_fixa_o_um_inscrito`: a troca dos polos leva `Pz` em `1 − Pz`, e entre os estados de
>    leitura `x·Pz + (1 − x)·(1 − Pz)` o único que ela fixa é `x = ½`, o Um inscrito (a Meia-Nat).
> 2. O POLO PURO É O NÚCLEO DE H1. ★★★ `o_nucleo_do_lock_e_o_polo_puro`: o núcleo do lock é a reta do
>    polo puro; ★★★ `o_nucleo_e_onde_a_derivada_se_anula`: é também onde o gerador impresso
>    `betatgl·(Pz − 1)` (a derivada no zero do relógio) se anula; ★★ `o_lock_tem_gap_um`: o lock vale
>    0 no núcleo e 1 no complemento (gap 1); ★★ `o_peso_do_nucleo`: o núcleo pesa 1. ★★★ `bitSusy`:
>    H1 habitado no reticulado dos subespaços de `ℂ²`, com núcleo = polo puro.
> 3. O SALTO DA DISTINÇÃO É O dS DE H3. A entropia do passo é a entropia de Shannon (nats) das
>    ocupações. ★★ `a_polarizacao_e_o_compressor`: a polarização do passo de peso `e^{−2r}` é
>    `tanh r` (o range comprimido). ★★★ `a_entropia_dos_polos`: `ln 2` no polo constante, 0 no polo
>    puro; ★★ em todo passo finito a entropia é positiva e não passa de `ln 2`; ★★★
>    `o_zero_de_entropia_so_no_infinito`: com `0 < betatgl < 1`, positiva em todo passo `k` e zero só
>    no limite. ★★★ `horizonteDoBit`: H3 habitado com `δS = ln 2` (o salto entre os polos),
>    `δA = 4G·ln 2` e `δQ = (κ/2π)·ln 2`.
> 4. O FATOR COMUM E A PÊNTADA. ★★★ `o_codigo_binario_e_o_fator_de_H1_e_H3`: a mesma distinção dá as
>    duas folhas, o núcleo de H1 (o polo puro, peso 1 = traço de `Pz`) e o `δS` de H3 (a entropia do
>    polo constante menos a do polo puro). ★★★★ `a_pentada_nasce_do_codigo_binario`: com o frame
>    dos boosts do kernel (`modularFrame`, H2) a pêntada inteira dispara, com `τ(ker) = …

**def** `TGLExt.OCodigoBinarioEAPentada.lock`

> O lock: o complemento do polo puro, `1 − Pz` (a outra face do bit).

```lean
def lock : OAtratorSemEsconderijo.M2 := 1 - OAtratorSemEsconderijo.Pz
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.a_distincao_gera_a_identidade` (proof elided · prova elidida)

> ★★★ A DISTINÇÃO GERA A IDENTIDADE: `Pz` e `1 − Pz` são projetores ortogonais que somam a
>     identidade; o Um inscrito é a média dos dois, de traço 1; cada polo pesa 1.

```lean
theorem a_distincao_gera_a_identidade :
    OAtratorSemEsconderijo.Pz + lock = 1 ∧ OAtratorSemEsconderijo.Pz * lock = 0 ∧
      lock * OAtratorSemEsconderijo.Pz = 0 ∧ lock * lock = lock ∧
      OAtratorSemEsconderijo.umAbsoluto =
        (1 / 2 : ℂ) • OAtratorSemEsconderijo.Pz + (1 / 2 : ℂ) • lock ∧
      trace OAtratorSemEsconderijo.umAbsoluto = 1 ∧ trace OAtratorSemEsconderijo.Pz = 1 ∧
      trace lock = 1 := …
```

**def** `TGLExt.OCodigoBinarioEAPentada.troca`

> A troca dos polos (a paridade do bit).

```lean
def troca : OAtratorSemEsconderijo.M2 := Matrix.of fun i j => if i = j then 0 else 1
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.a_troca_inverte_os_polos` (proof elided · prova elidida)

> ★★ A troca é uma involução e leva o polo puro no lock.

```lean
theorem a_troca_inverte_os_polos :
    troca * troca = 1 ∧ troca * OAtratorSemEsconderijo.Pz * troca = lock := …
```

**def** `TGLExt.OCodigoBinarioEAPentada.estadoDeLeitura`

> O estado de leitura de peso `x`: `x·Pz + (1 − x)·(1 − Pz)`.

```lean
def estadoDeLeitura (x : ℝ) : OAtratorSemEsconderijo.M2 :=
  (x : ℂ) • OAtratorSemEsconderijo.Pz + ((1 - x : ℝ) : ℂ) • lock
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.estadoDeLeitura_meia` (proof elided · prova elidida)

```lean
theorem estadoDeLeitura_meia : estadoDeLeitura (1 / 2) = OAtratorSemEsconderijo.umAbsoluto := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.entrada_ff` (proof elided · prova elidida)

```lean
theorem entrada_ff (x : ℝ) : estadoDeLeitura x false false = (x : ℂ) := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.entrada_troca_ff` (proof elided · prova elidida)

```lean
theorem entrada_troca_ff (x : ℝ) :
    (troca * estadoDeLeitura x * troca) false false = ((1 - x : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.a_paridade_fixa_o_um_inscrito` (proof elided · prova elidida)

> ★★★ A PARIDADE FIXA O UM INSCRITO: entre os estados de leitura, a troca dos polos fixa só o de
>     peso `½`, que é `½·1` (a Meia-Nat: `x = 1 − x`).

```lean
theorem a_paridade_fixa_o_um_inscrito (x : ℝ) :
    troca * estadoDeLeitura x * troca = estadoDeLeitura x ↔ x = 1 / 2 := …
```

**def** `TGLExt.OCodigoBinarioEAPentada.ePuro`

> O vetor do polo puro.

```lean
def ePuro : Bool → ℂ := Pi.single false 1
```

**def** `TGLExt.OCodigoBinarioEAPentada.nucleoDoBit`

> O núcleo: a reta do polo puro.

```lean
def nucleoDoBit : Submodule ℂ (Bool → ℂ) := Submodule.span ℂ {ePuro}
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.ePuro_ne_zero` (proof elided · prova elidida)

```lean
theorem ePuro_ne_zero : ePuro ≠ 0 := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.mem_nucleoDoBit_iff` (proof elided · prova elidida)

```lean
theorem mem_nucleoDoBit_iff (v : Bool → ℂ) : v ∈ nucleoDoBit ↔ v true = 0 := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.Pz_mulVec` (proof elided · prova elidida)

```lean
theorem Pz_mulVec (v : Bool → ℂ) :
    OAtratorSemEsconderijo.Pz *ᵥ v = fun i => if i = false then v false else 0 := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.lock_mulVec` (proof elided · prova elidida)

```lean
theorem lock_mulVec (v : Bool → ℂ) : lock *ᵥ v = fun i => if i = false then 0 else v true := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_nucleo_do_lock_e_o_polo_puro` (proof elided · prova elidida)

> ★★★ O NÚCLEO DO LOCK É O POLO PURO.

```lean
theorem o_nucleo_do_lock_e_o_polo_puro :
    LinearMap.ker (Matrix.toLin' lock) = nucleoDoBit := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_nucleo_e_onde_a_derivada_se_anula` (proof elided · prova elidida)

> ★★★ O NÚCLEO É ONDE A DERIVADA SE ANULA: um vetor está na reta do polo puro exatamente quando o
>     gerador impresso da leitura `Pz` (a derivada no zero do relógio, `betatgl·(Pz − 1)`) se anula
>     nele.

```lean
theorem o_nucleo_e_onde_a_derivada_se_anula {betatgl : ℝ} (hb : betatgl ≠ 0) (v : Bool → ℂ) :
    v ∈ nucleoDoBit ↔
      OTauEstrelaEAEscalaDaCunha.gerador
        ((Matrix.toLin' OAtratorSemEsconderijo.Pz).restrictScalars ℝ) betatgl v = 0 := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_lock_tem_gap_um` (proof elided · prova elidida)

> ★★ O LOCK TEM GAP UM: vale 0 no núcleo e 1 no complemento, e é um projetor.

```lean
theorem o_lock_tem_gap_um (v : Bool → ℂ) :
    (v ∈ nucleoDoBit → lock *ᵥ v = 0) ∧ (v false = 0 → lock *ᵥ v = v) ∧ lock * lock = lock := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_peso_do_nucleo` (proof elided · prova elidida)

> ★★ O NÚCLEO PESA 1.

```lean
theorem o_peso_do_nucleo : dimOrTop ℂ nucleoDoBit = 1 := …
```

**def** `TGLExt.OCodigoBinarioEAPentada.tracoDoBit`

> O traço-dimensão no reticulado dos subespaços de `ℂ²`, subaditivo.

```lean
def tracoDoBit : SubadditiveTraceData (Submodule ℂ (Bool → ℂ)) where
  toSemifiniteTraceData := semifiniteDimTrace ℂ (Bool → ℂ)
  subadd := fun p q => dimOrTop_subadd ℂ p q
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.tracoDoBit_tau` (proof elided · prova elidida)

```lean
theorem tracoDoBit_tau (S : Submodule ℂ (Bool → ℂ)) : tracoDoBit.tau S = dimOrTop ℂ S := …
```

**def** `TGLExt.OCodigoBinarioEAPentada.bitSusy`

> ★★★ H1 HABITADO PELO CÓDIGO BINÁRIO: núcleo = gap = reta do polo puro; livre com gap vazio;
>     a inscrição (a diferença) é de posto um.

```lean
def bitSusy : SusyRelativeData (Submodule ℂ (Bool → ℂ)) tracoDoBit where
  ker := nucleoDoBit
  gapD := nucleoDoBit
  gapD0 := ⊥
  diff := nucleoDoBit
  free_gap_finite := by
    rw [tracoDoBit_tau, dimOrTop_of_finite ℂ inferInstance]
    exact ENNReal.natCast_lt_top _
  gap_relative := le_sup_right
  diff_finite := by
    rw [tracoDoBit_tau, o_peso_do_nucleo]
    exact ENNReal.one_lt_top
  ker_le_gap := le_rfl
  ker_ne_bot := by
    intro h
    have h1 : ePuro ∈ nucleoDoBit := Submodule.mem_span_singleton_self ePuro
    rw [h, Submodule.mem_bot] at h1
    exact ePuro_ne_zero h1
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_bit_habita_H1` (proof elided · prova elidida)

```lean
theorem o_bit_habita_H1 : Nonempty (SusyRelativeData (Submodule ℂ (Bool → ℂ)) tracoDoBit) := …
```

**def** `TGLExt.OCodigoBinarioEAPentada.entropiaDoPasso`

> A entropia do passo: entropia de Shannon (nats) das ocupações do estado de Gibbs do passo.

```lean
def entropiaDoPasso (w : ℝ) : ℝ := Real.binEntropy (ocupacaoDoZero w)
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.a_ocupacao_e_a_media_do_bit` (proof elided · prova elidida)

> A ocupação do zero é a média do bit: `p₀ = (1 + (p₀ − p₁))/2`.

```lean
theorem a_ocupacao_e_a_media_do_bit (w : ℝ) (hw : 1 + w ≠ 0) :
    ocupacaoDoZero w = (1 + polarizacao w) / 2 := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.a_polarizacao_e_o_compressor` (proof elided · prova elidida)

> ★★ A POLARIZAÇÃO É O COMPRESSOR: no peso `e^{−2r}` (o corte de rapidez `r`) a polarização do
>     passo é `tanh r`.

```lean
theorem a_polarizacao_e_o_compressor (r : ℝ) :
    polarizacao (Real.exp (-(2 * r))) = Real.tanh r := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.a_entropia_dos_polos` (proof elided · prova elidida)

> ★★★ A ENTROPIA DOS POLOS: `ln 2` no polo constante (o Um inscrito), 0 no polo puro.

```lean
theorem a_entropia_dos_polos : entropiaDoPasso 1 = Real.log 2 ∧ entropiaDoPasso 0 = 0 := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.em_todo_passo_finito_a_entropia_e_positiva` (proof elided · prova elidida)

> ★★ EM TODO PASSO FINITO A ENTROPIA É POSITIVA e não passa de `ln 2`.

```lean
theorem em_todo_passo_finito_a_entropia_e_positiva (w : ℝ) (hw : 0 < w) :
    0 < entropiaDoPasso w ∧ entropiaDoPasso w ≤ Real.log 2 := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_zero_de_entropia_so_no_infinito` (proof elided · prova elidida)

> ★★★ O ZERO DE ENTROPIA SÓ NO INFINITO: no passo zero a entropia é `ln 2`; em todo passo `k` é
>     positiva; e tende a zero quando `k → ∞`.

```lean
theorem o_zero_de_entropia_so_no_infinito (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    entropiaDoPasso (pesoDoPasso betatgl 0) = Real.log 2 ∧
      (∀ k : ℕ, 0 < entropiaDoPasso (pesoDoPasso betatgl k)) ∧
      Tendsto (fun k => entropiaDoPasso (pesoDoPasso betatgl k)) atTop (𝓝 0) := …
```

**def** `TGLExt.OCodigoBinarioEAPentada.horizonteDoBit`

> ★★★ H3 HABITADO PELO CÓDIGO BINÁRIO: `δS = ln 2` (o salto entre os polos), `δA = 4G·ln 2`,
>     `δQ = (κ/2π)·ln 2`; `κ` e `G > 0` livres.

```lean
def horizonteDoBit (kappa G : ℝ) (hG : 0 < G) : HorizonEquilibriumData where
  kappa := kappa
  G := G
  G_pos := hG
  dA := 4 * G * Real.log 2
  dS := Real.log 2
  dQ := (kappa / (2 * Real.pi)) * Real.log 2
  area_entropy := by
    have h4 : (4 : ℝ) * G ≠ 0 := mul_ne_zero four_ne_zero hG.ne'
    exact (mul_div_cancel_left₀ (Real.log 2) h4).symm
  clausius := rfl
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_bit_habita_H3` (proof elided · prova elidida)

```lean
theorem o_bit_habita_H3 (kappa G : ℝ) (hG : 0 < G) : Nonempty HorizonEquilibriumData := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_codigo_binario_e_o_fator_de_H1_e_H3` (proof elided · prova elidida)

> ★★★ O CÓDIGO BINÁRIO É O FATOR DE H1 E DE H3: o núcleo de H1 é o polo puro (onde o lock se
>     anula) e pesa o traço de `Pz`, que é 1; o `δS` de H3 é a entropia do polo constante menos a do
>     polo puro; e os dois polos são os do código binário de `ALuzEOZeroModular`.

```lean
theorem o_codigo_binario_e_o_fator_de_H1_e_H3 (kappa G : ℝ) (hG : 0 < G) :
    bitSusy.ker = LinearMap.ker (Matrix.toLin' lock) ∧
      tracoDoBit.tau bitSusy.ker = 1 ∧ trace OAtratorSemEsconderijo.Pz = 1 ∧
      (horizonteDoBit kappa G hG).dS = entropiaDoPasso 1 - entropiaDoPasso 0 ∧
      estadoDoPasso 1 = OAtratorSemEsconderijo.umAbsoluto ∧
      estadoDoPasso 0 = OAtratorSemEsconderijo.Pz := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.a_pentada_nasce_do_codigo_binario` (proof elided · prova elidida)

> ★★★★ A PÊNTADA NASCE DO CÓDIGO BINÁRIO: com H1 = `bitSusy`, H2 = o frame dos boosts do kernel e
>     H3 = `horizonteDoBit`, o teorema mestre dá a pêntada inteira; o canto pesa 1 e
>     `δQ = κ·ln 2/(2π)`.

```lean
theorem a_pentada_nasce_do_codigo_binario (kappa G : ℝ) (hG : 0 < G) :
    ((0 < tracoDoBit.tau bitSusy.ker ∧ tracoDoBit.tau bitSusy.ker < ⊤) ∧
      tracoDoBit.tau bitSusy.ker / tracoDoBit.tau bitSusy.ker = 1 ∧
      (modularFrame⁻¹ * modularFrame = 1 ∧ LorentzByCongruence (solderMetric4 modularFrame⁻¹)) ∧
      (horizonteDoBit kappa G hG).dQ = (horizonteDoBit kappa G hG).kappa *
        (horizonteDoBit kappa G hG).dA / (8 * Real.pi * (horizonteDoBit kappa G hG).G)) ∧
      tracoDoBit.tau bitSusy.ker = 1 ∧
      (horizonteDoBit kappa G hG).dQ = kappa * Real.log 2 / (2 * Real.pi) := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_determinante_do_passo` (proof elided · prova elidida)

> ★★ O DETERMINANTE DO PASSO é o produto das ocupações.

```lean
theorem o_determinante_do_passo (w : ℝ) :
    (estadoDoPasso w).det = ((ocupacaoDoZero w * ocupacaoDoUm w : ℝ) : ℂ) := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_intervalo_e_o_determinante` (proof elided · prova elidida)

> ★★★ O INTERVALO É O DETERMINANTE: o intervalo da velocidade do corte, `−c² + (c·(p₀ − p₁))²`, é
>     `−4c²·p₀p₁`.

```lean
theorem o_intervalo_e_o_determinante (c w : ℝ) (hw : 1 + w ≠ 0) :
    intervalo c (1, c * polarizacao w) = -4 * c ^ 2 * (ocupacaoDoZero w * ocupacaoDoUm w) := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_polo_puro_esta_no_cone` (proof elided · prova elidida)

> ★★★ O POLO PURO ESTÁ NO CONE: determinante 0 e intervalo nulo (velocidade `c`); o polo
>     constante tem determinante `¼`; todo passo finito tem determinante positivo e é tipo tempo.

```lean
theorem o_polo_puro_esta_no_cone (c : ℝ) (hc : c ≠ 0) :
    (estadoDoPasso 0).det = 0 ∧ intervalo c (1, c * polarizacao 0) = 0 ∧
      (estadoDoPasso 1).det = 1 / 4 ∧
      ∀ w : ℝ, 0 < w → 0 < ocupacaoDoZero w * ocupacaoDoUm w ∧
        intervalo c (1, c * polarizacao w) < 0 := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_bit_fixa_a_entropia_e_nao_fixa_kappa_nem_G` (proof elided · prova elidida)

> ★★★ O BIT FIXA A ENTROPIA E NÃO FIXA κ NEM G: em todo habitante `δS = ln 2`; `δQ` assume todo
>     valor real quando `κ` varia; `δA` assume todo valor positivo quando `G` varia.

```lean
theorem o_bit_fixa_a_entropia_e_nao_fixa_kappa_nem_G :
    (∀ (kappa G : ℝ) (hG : 0 < G), (horizonteDoBit kappa G hG).dS = Real.log 2) ∧
      (∀ q : ℝ, ∃ kappa : ℝ, (horizonteDoBit kappa 1 one_pos).dQ = q) ∧
      (∀ a : ℝ, 0 < a → ∃ (G : ℝ) (hG : 0 < G), (horizonteDoBit 0 G hG).dA = a) := …
```

**theorem** `TGLExt.OCodigoBinarioEAPentada.o_codigo_binario_gera_a_pentada` (proof elided · prova elidida)

> ★★★★ O CÓDIGO BINÁRIO GERA A PÊNTADA: (i) a distinção entre o polo puro e o seu complemento
>     soma a identidade, e o Um inscrito é a média dos dois, de traço 1; (ii) a paridade fixa só o
>     Um inscrito; (iii) o núcleo de H1 é o polo puro, onde a derivada no zero se anula, de peso 1;
>     (iv) o `δS` de H3 é o salto de entropia entre os polos, `ln 2`, e a entropia só zera no
>     infinito; (v) a pêntada dispara com `τ(ker) = 1` e `δQ = κ·ln 2/(2π)`.

```lean
theorem o_codigo_binario_gera_a_pentada (betatgl kappa G : ℝ) (hb0 : 0 < betatgl)
    (hb1 : betatgl < 1) (hG : 0 < G) :
    (OAtratorSemEsconderijo.Pz + lock = 1 ∧
      OAtratorSemEsconderijo.umAbsoluto =
        (1 / 2 : ℂ) • OAtratorSemEsconderijo.Pz + (1 / 2 : ℂ) • lock ∧
      trace OAtratorSemEsconderijo.umAbsoluto = 1) ∧
    (∀ x : ℝ, troca * estadoDeLeitura x * troca = estadoDeLeitura x ↔ x = 1 / 2) ∧
    (∀ v : Bool → ℂ, v ∈ bitSusy.ker ↔
      OTauEstrelaEAEscalaDaCunha.gerador
        ((Matrix.toLin' OAtratorSemEsconderijo.Pz).restrictScalars ℝ) betatgl v = 0) ∧
    tracoDoBit.tau bitSusy.ker = 1 ∧
    ((horizonteDoBit kappa G hG).dS = entropiaDoPasso 1 - entropiaDoPasso 0 ∧
      (∀ k : ℕ, 0 < entropiaDoPasso (pesoDoPasso betatgl k)) ∧
      Tendsto (fun k => entropiaDoPasso (pesoDoPasso betatgl k)) atTop (𝓝 0)) ∧
    ((0 < tracoDoBit.tau bitSusy.ker ∧ tracoDoBit.tau bitSusy.ker < ⊤) ∧
      tracoDoBit.tau bitSusy.ker / tracoDoBit.tau bitSusy.ker = 1 ∧
      (modularFrame⁻¹ * modularFrame = 1 ∧ LorentzByCongruence (solderMetric4 modularFrame⁻¹)) ∧
      (horizonteDoBit kappa G hG).dQ = (horizonteDoBit kappa G hG).kappa *
        (horizonteDoBit kappa G hG).dA / (8 * Real.pi * (horizonteDoBit kappa G hG).G)) ∧
    (horizonteDoBit kappa G hG).dQ = kappa * Real.log 2 / (2 * Real.pi) := …
```

### `TGLExt.OCoeficienteDeEinsteinHilbert` · v421 · 57 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCoeficienteDeEinsteinHilbert.lean)

> # O coeficiente de Einstein–Hilbert da ação espectral no triplo do par
>
> A ação espectral é Tr f(D/Λ); o termo de Einstein–Hilbert é o de Λ². No traço do calor θ(t) = Tr e^{−tD²} ele é o
> termo de t⁻¹ perto de t = 0⁺: com o corte do calor, f(u) = e^{−u}, a ação no corte Λ é θ(1/Λ²), e t⁻¹ vira Λ².
>
> ## O que este módulo prova (sem sorry, sem axiom)
>
> **Os dois espectros, em teorema.**
>
> 1. ★ `o_espectro_do_sinal`: o Dirac do triplo do sinal, D = m(X⊗1 + 1⊗X), tem a base ortogonal de autovetores
>    (`a_base_do_sinal_gera`, `a_base_do_sinal_e_ortogonal`) com autovalores 2m, 0, 0, −2m; Tr D² = 8m².
> 2. ★ `o_espectro_do_par`: o Dirac do triplo do par, D = [h, ·] com h = diag(h₀, h₁), é diagonal nas quatro unidades
>    matriciais, com autovalores hᵢ − hⱼ; Tr D² = 2(h₀ − h₁)².
>
> **O triplo finito sozinho.**
>
> 3. ★★ `o_triplo_finito_nao_tem_termo_de_einstein_hilbert`: para todo espectro finito, o traço do calor é limitado
>    perto de 0⁺, e toda expansão a₀/t² + a₂/t + O(1) dele tem a₀ = a₂ = 0 (os coeficientes são únicos,
>    `os_coeficientes_sao_unicos`). O triplo do par e o do sinal, sozinhos, não têm termo de Einstein–Hilbert.
> 4. ★ `a_acao_espectral_finita_nao_tem_lambda_dois`: para toda f contínua em 0, Tr f(D/Λ) → N·f(0) e
>    Tr f(D/Λ)/Λ² → 0 quando Λ → ∞. Vale para todo f, não só para o corte do calor.
>
> **O produto com uma variedade.**
>
> 5. ★ `o_quadrado_do_dirac_do_produto`: com D = D_M ⊗ 1 + γ_M ⊗ D_F, γ_M² = 1 e γ_M D_M = −D_M γ_M, vale
>    D² = D_M² ⊗ 1 + 1 ⊗ D_F² (o termo cruzado se anula); por isso o calor do produto fatora
>    (`o_calor_do_produto_fatora`).
> 6. ★★ `o_coeficiente_do_produto`: se o calor da variedade tem a expansão a₀/t² + a₂/t + O(1) [hipótese nomeada:
>    o desenvolvimento de Seeley–DeWitt–Gilkey, KNOWN], o produto com um triplo finito de N estados e Tr D_F² = S tem a
>    expansão N·a₀/t² + (N·a₂ − S·a₀)/t + O(1). O termo de Einstein–Hilbert do produto é N vezes o da variedade; o
>    outro pedaço de t⁻¹, −S·a₀, é o volume vezes Tr D_F² (o termo de massa), não curvatura.
> 7. ★★ `no_produto_o_par_conta_quatro`: em H4, N = 4 nos dois triplos: o produto com o triplo do sinal tem
>    (4a₀, 4a₂ − 8m²a₀), e o produto com o triplo do par tem (4a₀, 4a₂ − 2(h₀ − h₁)²a₀). O que o par põe no
>    coeficiente de Einstein–Hilbert é a contagem dos seus quatro estados.
> 8. ★ `o_corte_do_calor_le_os_coeficientes`: no corte do calor, a ação no corte Λ é a₀Λ⁴ + a₂Λ² + O(1): o
>    coeficiente de Λ² da ação espectral é o coeficiente de t⁻¹ do calor.
>
> **Parede.**
>
> 9. ★★ `o_valor_nao_sai_do_triplo`: para todo coeficiente c ≠ 0 e todo valor v do mesmo sinal, há um único corte
>    Λ > 0 com c·Λ² = v. O triplo fixa a forma (N vezes o da variedade) e não o valor: o valor de Einstein–Hilbert
>    (e com ele G) vem do corte Λ e do momento de f. α√e é um valor admissível do coeficiente; o triplo não o fixa.
>
> ## O que fica citado, e o que NÃO fica tipado
>
> * O coeficiente da variedade: para o Dirac de spin numa variedade riemanniana compacta de dimensão 4, com
>   D² = ∇*∇ + R/4 (Li …

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.vMais`

> O autovetor de autovalor 2m (as duas letras em +).

```lean
def vMais : H := !![1, 1; 1, 1]
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.vMeio1`

> O primeiro autovetor de autovalor 0.

```lean
def vMeio1 : H := !![1, -1; 1, -1]
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.vMeio2`

> O segundo autovetor de autovalor 0.

```lean
def vMeio2 : H := !![1, 1; -1, -1]
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.vMenos`

> O autovetor de autovalor −2m (as duas letras em −).

```lean
def vMenos : H := !![1, -1; -1, 1]
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMais_00` (proof elided · prova elidida)

```lean
@[simp] theorem vMais_00 : vMais 0 0 = 1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMais_01` (proof elided · prova elidida)

```lean
@[simp] theorem vMais_01 : vMais 0 1 = 1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMais_10` (proof elided · prova elidida)

```lean
@[simp] theorem vMais_10 : vMais 1 0 = 1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMais_11` (proof elided · prova elidida)

```lean
@[simp] theorem vMais_11 : vMais 1 1 = 1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMeio1_00` (proof elided · prova elidida)

```lean
@[simp] theorem vMeio1_00 : vMeio1 0 0 = 1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMeio1_01` (proof elided · prova elidida)

```lean
@[simp] theorem vMeio1_01 : vMeio1 0 1 = -1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMeio1_10` (proof elided · prova elidida)

```lean
@[simp] theorem vMeio1_10 : vMeio1 1 0 = 1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMeio1_11` (proof elided · prova elidida)

```lean
@[simp] theorem vMeio1_11 : vMeio1 1 1 = -1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMeio2_00` (proof elided · prova elidida)

```lean
@[simp] theorem vMeio2_00 : vMeio2 0 0 = 1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMeio2_01` (proof elided · prova elidida)

```lean
@[simp] theorem vMeio2_01 : vMeio2 0 1 = 1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMeio2_10` (proof elided · prova elidida)

```lean
@[simp] theorem vMeio2_10 : vMeio2 1 0 = -1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMeio2_11` (proof elided · prova elidida)

```lean
@[simp] theorem vMeio2_11 : vMeio2 1 1 = -1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMenos_00` (proof elided · prova elidida)

```lean
@[simp] theorem vMenos_00 : vMenos 0 0 = 1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMenos_01` (proof elided · prova elidida)

```lean
@[simp] theorem vMenos_01 : vMenos 0 1 = -1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMenos_10` (proof elided · prova elidida)

```lean
@[simp] theorem vMenos_10 : vMenos 1 0 = -1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.vMenos_11` (proof elided · prova elidida)

```lean
@[simp] theorem vMenos_11 : vMenos 1 1 = 1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.dirac_vMais` (proof elided · prova elidida)

```lean
theorem dirac_vMais (m : ℝ) : diracSinal m vMais = ((2 * m : ℝ) : ℂ) • vMais := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.dirac_vMeio1` (proof elided · prova elidida)

```lean
theorem dirac_vMeio1 (m : ℝ) : diracSinal m vMeio1 = ((0 : ℝ) : ℂ) • vMeio1 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.dirac_vMeio2` (proof elided · prova elidida)

```lean
theorem dirac_vMeio2 (m : ℝ) : diracSinal m vMeio2 = ((0 : ℝ) : ℂ) • vMeio2 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.dirac_vMenos` (proof elided · prova elidida)

```lean
theorem dirac_vMenos (m : ℝ) : diracSinal m vMenos = ((-2 * m : ℝ) : ℂ) • vMenos := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.a_base_do_sinal_gera` (proof elided · prova elidida)

> A base dos quatro estados do sinal gera H4: todo ξ é a soma das suas quatro componentes.

```lean
theorem a_base_do_sinal_gera (ξ : H) :
    ξ = ((ξ 0 0 + ξ 0 1 + ξ 1 0 + ξ 1 1) / 4) • vMais + ((ξ 0 0 - ξ 0 1 + ξ 1 0 - ξ 1 1) / 4) • vMeio1
      + ((ξ 0 0 + ξ 0 1 - ξ 1 0 - ξ 1 1) / 4) • vMeio2 + ((ξ 0 0 - ξ 0 1 - ξ 1 0 + ξ 1 1) / 4) • vMenos := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.a_base_do_sinal_e_ortogonal` (proof elided · prova elidida)

> A base dos quatro estados do sinal é ortogonal no produto de H4, ⟨ξ, η⟩ = tr(ξᴴη)/2, e cada estado tem
>     norma ao quadrado 2.

```lean
theorem a_base_do_sinal_e_ortogonal :
    ip vMais vMeio1 = 0 ∧ ip vMais vMeio2 = 0 ∧ ip vMais vMenos = 0 ∧ ip vMeio1 vMeio2 = 0
    ∧ ip vMeio1 vMenos = 0 ∧ ip vMeio2 vMenos = 0
    ∧ ip vMais vMais = 2 ∧ ip vMeio1 vMeio1 = 2 ∧ ip vMeio2 vMeio2 = 2 ∧ ip vMenos vMenos = 2 := …
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.espectroSinal`

> O espectro do triplo do sinal, com multiplicidade: 2m, 0, 0, −2m.

```lean
noncomputable def espectroSinal (m : ℝ) : Fin 4 → ℝ := ![2 * m, 0, 0, -2 * m]
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_espectro_do_sinal` (proof elided · prova elidida)

> ★ O ESPECTRO DO SINAL: D = m(X⊗1 + 1⊗X) tem a base ortogonal (vMais, vMeio1, vMeio2, vMenos), que gera H4, com
>     autovalores 2m, 0, 0, −2m.

```lean
theorem o_espectro_do_sinal (m : ℝ) :
    diracSinal m vMais = ((espectroSinal m 0 : ℝ) : ℂ) • vMais
    ∧ diracSinal m vMeio1 = ((espectroSinal m 1 : ℝ) : ℂ) • vMeio1
    ∧ diracSinal m vMeio2 = ((espectroSinal m 2 : ℝ) : ℂ) • vMeio2
    ∧ diracSinal m vMenos = ((espectroSinal m 3 : ℝ) : ℂ) • vMenos := …
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.unidade`

> A unidade matricial Eᵢⱼ (o ket (i, j) em H4).

```lean
def unidade (i j : Fin 2) : H := fun a b => if a = i ∧ b = j then 1 else 0
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.dirac_do_par_na_unidade` (proof elided · prova elidida)

> O Dirac do par, D = [h, ·] com h diagonal, é diagonal nas unidades: D Eᵢⱼ = (hᵢ − hⱼ) Eᵢⱼ.

```lean
theorem dirac_do_par_na_unidade (h : Fin 2 → ℝ) (i j : Fin 2) :
    diracD (hamDiag h) (unidade i j) = ((h i - h j : ℝ) : ℂ) • unidade i j := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.as_unidades_geram` (proof elided · prova elidida)

> As unidades geram H4.

```lean
theorem as_unidades_geram (ξ : H) :
    ξ = ξ 0 0 • unidade 0 0 + ξ 0 1 • unidade 0 1 + ξ 1 0 • unidade 1 0 + ξ 1 1 • unidade 1 1 := …
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.espectroPar`

> O espectro do triplo do par, com multiplicidade: 0, h₀ − h₁, h₁ − h₀, 0.

```lean
noncomputable def espectroPar (h : Fin 2 → ℝ) : Fin 4 → ℝ := ![0, h 0 - h 1, h 1 - h 0, 0]
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_espectro_do_par` (proof elided · prova elidida)

> ★ O ESPECTRO DO PAR: as quatro unidades, que geram H4, são autovetores de D = [h, ·] com autovalores
>     0, h₀ − h₁, h₁ − h₀, 0.

```lean
theorem o_espectro_do_par (h : Fin 2 → ℝ) :
    diracD (hamDiag h) (unidade 0 0) = ((espectroPar h 0 : ℝ) : ℂ) • unidade 0 0
    ∧ diracD (hamDiag h) (unidade 0 1) = ((espectroPar h 1 : ℝ) : ℂ) • unidade 0 1
    ∧ diracD (hamDiag h) (unidade 1 0) = ((espectroPar h 2 : ℝ) : ℂ) • unidade 1 0
    ∧ diracD (hamDiag h) (unidade 1 1) = ((espectroPar h 3 : ℝ) : ℂ) • unidade 1 1 := …
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.tracoDoCalor`

> O traço do calor de um triplo finito de espectro `ev` (com multiplicidade): θ(t) = Σₖ e^{−t·λₖ²} = Tr e^{−tD²}.

```lean
noncomputable def tracoDoCalor {N : ℕ} (ev : Fin N → ℝ) (t : ℝ) : ℝ :=
  ∑ k, Real.exp (-(t * ev k ^ 2))
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.tracoDoQuadrado`

> Tr D² = Σₖ λₖ².

```lean
noncomputable def tracoDoQuadrado {N : ℕ} (ev : Fin N → ℝ) : ℝ := ∑ k, ev k ^ 2
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.tracoDaQuarta`

> Tr D⁴ = Σₖ λₖ⁴.

```lean
noncomputable def tracoDaQuarta {N : ℕ} (ev : Fin N → ℝ) : ℝ := ∑ k, ev k ^ 4
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.tracoDoQuadrado_nonneg` (proof elided · prova elidida)

```lean
theorem tracoDoQuadrado_nonneg {N : ℕ} (ev : Fin N → ℝ) : 0 ≤ tracoDoQuadrado ev := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.tracoDaQuarta_nonneg` (proof elided · prova elidida)

```lean
theorem tracoDaQuarta_nonneg {N : ℕ} (ev : Fin N → ℝ) : 0 ≤ tracoDaQuarta ev := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_calor_finito_e_limitado` (proof elided · prova elidida)

> O calor finito fica entre 0 e N para t ≥ 0.

```lean
theorem o_calor_finito_e_limitado {N : ℕ} (ev : Fin N → ℝ) {t : ℝ} (ht : 0 ≤ t) :
    0 ≤ tracoDoCalor ev t ∧ tracoDoCalor ev t ≤ N := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_calor_finito_perto_do_zero` (proof elided · prova elidida)

> O calor finito perto do zero: θ(t) = N − t·Tr D² + O(t²), com o resto ≤ t²·Tr D⁴ quando t·Tr D² ≤ 1.

```lean
theorem o_calor_finito_perto_do_zero {N : ℕ} (ev : Fin N → ℝ) {t : ℝ} (ht : 0 ≤ t)
    (h1 : t * tracoDoQuadrado ev ≤ 1) :
    |tracoDoCalor ev t - (N - t * tracoDoQuadrado ev)| ≤ t ^ 2 * tracoDaQuarta ev := …
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.TemExpansao`

> θ tem, perto de 0⁺, a expansão a₀/t² + a₂/t + O(1). O coeficiente de t⁻¹ é o de Einstein–Hilbert.

```lean
def TemExpansao (θ : ℝ → ℝ) (a0 a2 : ℝ) : Prop :=
  ∃ C δ : ℝ, 0 < δ ∧ ∀ t, 0 < t → t < δ → |θ t - (a0 / t ^ 2 + a2 / t)| ≤ C
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.t_vai_a_zero` (proof elided · prova elidida)

> t vai a zero pela direita.

```lean
theorem t_vai_a_zero : Tendsto (fun t : ℝ => t) (𝓝[>] (0 : ℝ)) (𝓝 0) := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.limitado_vezes_t` (proof elided · prova elidida)

> Um resto limitado perto de 0⁺, vezes t, vai a zero.

```lean
theorem limitado_vezes_t {r : ℝ → ℝ} {C δ : ℝ} (hδ : 0 < δ)
    (hr : ∀ t, 0 < t → t < δ → |r t| ≤ C) :
    Tendsto (fun t => t * r t) (𝓝[>] (0 : ℝ)) (𝓝 0) := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.os_coeficientes_sao_unicos` (proof elided · prova elidida)

> ★ OS COEFICIENTES SÃO ÚNICOS: se θ tem as expansões (a₀, a₂) e (b₀, b₂) perto de 0⁺, então a₀ = b₀ e a₂ = b₂.

```lean
theorem os_coeficientes_sao_unicos {θ : ℝ → ℝ} {a0 a2 b0 b2 : ℝ}
    (ha : TemExpansao θ a0 a2) (hb : TemExpansao θ b0 b2) : a0 = b0 ∧ a2 = b2 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_calor_finito_tem_expansao_nula` (proof elided · prova elidida)

> O calor finito tem a expansão nula: é limitado perto de 0⁺.

```lean
theorem o_calor_finito_tem_expansao_nula {N : ℕ} (ev : Fin N → ℝ) : TemExpansao (tracoDoCalor ev) 0 0 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_triplo_finito_nao_tem_termo_de_einstein_hilbert` (proof elided · prova elidida)

> ★★ O TRIPLO FINITO NÃO TEM TERMO DE EINSTEIN–HILBERT: toda expansão a₀/t² + a₂/t + O(1) do calor de um
>     espectro finito tem a₀ = 0 e a₂ = 0. Vale para o triplo do par e para o do sinal.

```lean
theorem o_triplo_finito_nao_tem_termo_de_einstein_hilbert {N : ℕ} (ev : Fin N → ℝ) {a0 a2 : ℝ}
    (h : TemExpansao (tracoDoCalor ev) a0 a2) : a0 = 0 ∧ a2 = 0 := …
```

**def** `TGLExt.OCoeficienteDeEinsteinHilbert.acaoEspectral`

> A ação espectral de um triplo finito: Tr f(D/Λ) = Σₖ f(λₖ/Λ).

```lean
noncomputable def acaoEspectral {N : ℕ} (f : ℝ → ℝ) (ev : Fin N → ℝ) (Λ : ℝ) : ℝ := ∑ k, f (ev k / Λ)
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.a_acao_espectral_finita_nao_tem_lambda_dois` (proof elided · prova elidida)

> ★ A AÇÃO ESPECTRAL FINITA NÃO TEM Λ²: para toda f contínua em 0, Tr f(D/Λ) → N·f(0) e Tr f(D/Λ)/Λ² → 0.

```lean
theorem a_acao_espectral_finita_nao_tem_lambda_dois {N : ℕ} (f : ℝ → ℝ) (hf : ContinuousAt f 0)
    (ev : Fin N → ℝ) :
    Tendsto (acaoEspectral f ev) atTop (𝓝 (N * f 0))
    ∧ Tendsto (fun Λ => acaoEspectral f ev Λ / Λ ^ 2) atTop (𝓝 0) := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_quadrado_do_dirac_do_produto` (proof elided · prova elidida)

> ★ O QUADRADO DO DIRAC DO PRODUTO: com D = D_M ⊗ 1 + γ ⊗ D_F, γ² = 1 e γD_M = −D_Mγ, o termo cruzado se anula e
>     D² = D_M² ⊗ 1 + 1 ⊗ D_F².

```lean
theorem o_quadrado_do_dirac_do_produto {n p : Type*} [Fintype n] [DecidableEq n] [Fintype p] [DecidableEq p]
    (DM γ : Matrix n n ℂ) (DF : Matrix p p ℂ) (hγ : γ * γ = 1) (hanti : γ * DM + DM * γ = 0) :
    (DM ⊗ₖ (1 : Matrix p p ℂ) + γ ⊗ₖ DF) * (DM ⊗ₖ (1 : Matrix p p ℂ) + γ ⊗ₖ DF)
      = (DM * DM) ⊗ₖ (1 : Matrix p p ℂ) + (1 : Matrix n n ℂ) ⊗ₖ (DF * DF) := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_calor_do_produto_fatora` (proof elided · prova elidida)

> ★ O CALOR DO PRODUTO FATORA: com D² = D_M² ⊗ 1 + 1 ⊗ D_F², os autovalores de D² são μᵢ² + λⱼ², e o calor do
>     produto é o produto dos calores.

```lean
theorem o_calor_do_produto_fatora {N P : ℕ} (μ : Fin N → ℝ) (ev : Fin P → ℝ) (t : ℝ) :
    ∑ i, ∑ j, Real.exp (-(t * (μ i ^ 2 + ev j ^ 2))) = tracoDoCalor μ t * tracoDoCalor ev t := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_coeficiente_do_produto` (proof elided · prova elidida)

> ★★ O COEFICIENTE DO PRODUTO: se o calor da variedade tem a expansão (a₀, a₂) [hipótese nomeada: Seeley–DeWitt–
>     Gilkey, KNOWN], o produto com um triplo finito de N estados e Tr D_F² = S tem a expansão (N·a₀, N·a₂ − S·a₀).

```lean
theorem o_coeficiente_do_produto {θM : ℝ → ℝ} {a0 a2 : ℝ} (hM : TemExpansao θM a0 a2) {N : ℕ}
    (ev : Fin N → ℝ) :
    TemExpansao (fun t => θM t * tracoDoCalor ev t) (N * a0) (N * a2 - tracoDoQuadrado ev * a0) := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.tracoDoQuadrado_sinal` (proof elided · prova elidida)

> Tr D² do triplo do sinal: 8m².

```lean
theorem tracoDoQuadrado_sinal (m : ℝ) : tracoDoQuadrado (espectroSinal m) = 8 * m ^ 2 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.tracoDoQuadrado_par` (proof elided · prova elidida)

> Tr D² do triplo do par: 2(h₀ − h₁)².

```lean
theorem tracoDoQuadrado_par (h : Fin 2 → ℝ) : tracoDoQuadrado (espectroPar h) = 2 * (h 0 - h 1) ^ 2 := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.no_produto_o_par_conta_quatro` (proof elided · prova elidida)

> ★★ NO PRODUTO, O PAR CONTA QUATRO: em H4 (N = 4), o produto da variedade com o triplo do sinal tem a expansão
>     (4a₀, 4a₂ − 8m²a₀), e com o triplo do par, (4a₀, 4a₂ − 2(h₀ − h₁)²a₀). O termo de Einstein–Hilbert do produto é
>     4 vezes o da variedade.

```lean
theorem no_produto_o_par_conta_quatro {θM : ℝ → ℝ} {a0 a2 : ℝ} (hM : TemExpansao θM a0 a2) (m : ℝ)
    (h : Fin 2 → ℝ) :
    TemExpansao (fun t => θM t * tracoDoCalor (espectroSinal m) t) (4 * a0) (4 * a2 - 8 * m ^ 2 * a0)
    ∧ TemExpansao (fun t => θM t * tracoDoCalor (espectroPar h) t) (4 * a0)
        (4 * a2 - 2 * (h 0 - h 1) ^ 2 * a0) := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_corte_do_calor_le_os_coeficientes` (proof elided · prova elidida)

> ★ O CORTE DO CALOR LÊ OS COEFICIENTES: com f(u) = e^{−u}, a ação no corte Λ é θ(1/Λ²); se θ tem a expansão
>     (a₀, a₂), a ação no corte é a₀Λ⁴ + a₂Λ² + O(1) para Λ grande: o coeficiente de Λ² é a₂.

```lean
theorem o_corte_do_calor_le_os_coeficientes {θ : ℝ → ℝ} {a0 a2 : ℝ} (h : TemExpansao θ a0 a2) :
    ∃ C Λ₀ : ℝ, ∀ Λ, Λ₀ < Λ → |θ (1 / Λ ^ 2) - (a0 * Λ ^ 4 + a2 * Λ ^ 2)| ≤ C := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.o_valor_nao_sai_do_triplo` (proof elided · prova elidida)

> ★★ O VALOR NÃO SAI DO TRIPLO: para todo coeficiente c ≠ 0 e todo valor v do mesmo sinal (v/c > 0), há um único
>     corte Λ > 0 com c·Λ² = v. O triplo fixa a forma do coeficiente de Einstein–Hilbert (4 vezes o da variedade); o valor
>     vem do corte.

```lean
theorem o_valor_nao_sai_do_triplo {c v : ℝ} (hcv : 0 < v / c) : ∃! Λ : ℝ, 0 < Λ ∧ c * Λ ^ 2 = v := …
```

**theorem** `TGLExt.OCoeficienteDeEinsteinHilbert.a_parede_no_produto_do_par` (proof elided · prova elidida)

> ★★ A PAREDE NO PRODUTO DO PAR: com o termo de Einstein–Hilbert da variedade c ≠ 0, o termo do produto, 4c·Λ²,
>     alcança todo valor v do mesmo sinal de c, e cada valor num único corte.

```lean
theorem a_parede_no_produto_do_par {c v : ℝ} (hcv : 0 < v / c) : ∃! Λ : ℝ, 0 < Λ ∧ (4 * c) * Λ ^ 2 = v := …
```

