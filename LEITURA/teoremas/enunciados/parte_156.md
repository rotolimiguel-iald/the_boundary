<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v419 -->
# The statements of the kernel · os enunciados do kernel — part 156 of 179 · parte 156 de 179

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_155.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_157.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OSemigrupoDeLindbladDaFronteira` · v418 · 32 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSemigrupoDeLindbladDaFronteira.lean)

> # O semigrupo de Lindblad da fronteira: positividade completa e `K` não diagonal
>
> Continua `OLindbladDaFronteiraEmH4` (o salto `√betatgl · √K`, o gerador e o passo). Lá ficou
> declarado em falta: a positividade do semigrupo para `K` geral e o caso `K` não diagonal.
> Este módulo fecha os dois, em dimensão finita.
>
> PARTE I, `K` diagonal não negativo (`K = diagonal k`):
>
> 1. `semigrupo betatgl k t ρ`: a entrada `(p, q)` é multiplicada por
>    `exp (−t · taxa p q)`, com `taxa p q = (betatgl/2)(√k_p − √k_q)²`.
> 2. É O SEMIGRUPO DO GERADOR: `no_tempo_zero`, `a_lei_do_semigrupo` e
>    `★ o_gerador_e_a_derivada` (a derivada em `t` de cada entrada é o `gerador` aplicado ao
>    estado em `t`).
> 3. `o_semigrupo_preserva_o_traco`.
> 4. O ATRATOR: `★ o_semigrupo_vai_ao_atrator`: com `betatgl > 0`, quando `t → ∞` a entrada
>    `(p, q)` tende a `ρ p q` se `k_p = k_q` e a `0` se não. O limite é o estado sem coerência
>    entre níveis distintos de `K`: a jurisdição de `o_atrator_e_a_jurisdicao`.
> 5. A FORMA DE KRAUS: `★ a_forma_de_kraus_do_semigrupo`: para `t ≥ 0`, `betatgl ≥ 0`,
>    `semigrupo t ρ = Σ_n c_n • (D_n ρ D_nᴴ)` (soma convergente, entrada a entrada), com
>    `c_n = (t·betatgl)^n / n! ≥ 0` e `D_n` diagonal.
> 6. `★ o_semigrupo_preserva_a_positividade` e `★ a_positividade_e_completa`: o semigrupo
>    leva positivo em positivo, e o mesmo vale para o semigrupo ampliado por qualquer
>    sistema auxiliar finito `κ` (o gerador modular `k ∘ fst` sobre `ι × κ`, que age só no
>    primeiro fator: `no_produto_o_semigrupo_age_so_no_primeiro_fator`). É a positividade
>    completa.
>
> PARTE II, `K` autoadjunto não negativo QUALQUER:
>
> 7. `★ todo_K_positivo_se_diagonaliza`: todo `K` positivo semidefinido é `U · diagonal k · Uᴴ`
>    com `U` unitária e `k ≥ 0` (teorema espectral do Mathlib). `raizDe U k` é a raiz:
>    `a_raiz_ao_quadrado`.
> 8. `geradorDe L ρ = L ρ Lᴴ − ½ (LᴴL ρ + ρ LᴴL)` é o gerador com um salto `L` qualquer, e
>    `★ o_gerador_com_K_qualquer`: com o salto `√betatgl · √K = U · salto · Uᴴ`, o gerador é o
>    do caso diagonal visto na base de `K`: `U · gerador (Uᴴ ρ U) · Uᴴ`.
> 9. `semigrupoDe U betatgl k t ρ := U · semigrupo t (Uᴴ ρ U) · Uᴴ` tem lei de semigrupo
>    (`a_lei_do_semigrupo_geral`), preserva o traço (`o_semigrupo_geral_preserva_o_traco`) e
>    a positividade (`★ o_semigrupo_geral_preserva_a_positividade`), e o seu gerador se anula
>    exatamente nos estados sem coerência entre níveis de `K`
>    (`★ o_atrator_com_K_qualquer`).
>
> O QUE CONTINUA FORA, com exatidão (`K_∂` NÃO LIMITADO, dimensão infinita):
> (a) `√K_∂` é um operador fechado com domínio denso, não um elemento da álgebra; o gerador
>     só está definido nos `ρ` que levam o domínio no domínio, e é preciso provar que ele é
>     o gerador de um semigrupo (forma mínima de Davies ou hipótese de Hille–Yosida);
> (b) a preservação do traço deixa de ser automática: o semigrupo mínimo pode perder traço, e
>     a conservatividade é uma hipótese a verificar (aqui `𝓛 = 𝓛ᴴ` comuta com `K_∂`, o que
>     ajuda, mas não está provado no ker …

**def** `TGLExt.OSemigrupoDeLindbladDaFronteira.taxa`

> A taxa de apagamento da coerência `(p, q)`.

```lean
noncomputable def taxa (betatgl : ℝ) (k : ι → ℝ) (p q : ι) : ℝ :=
  betatgl / 2 * (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2
```

**def** `TGLExt.OSemigrupoDeLindbladDaFronteira.semigrupo`

> O semigrupo: a entrada `(p, q)` é multiplicada por `exp (−t · taxa p q)`.

```lean
noncomputable def semigrupo (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (ρ : Matrix ι ι ℂ) :
    Matrix ι ι ℂ :=
  Matrix.of fun p q => ((Real.exp (-(t * taxa betatgl k p q)) : ℝ) : ℂ) * ρ p q
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.semigrupo_apply` (proof elided · prova elidida)

```lean
@[simp] theorem semigrupo_apply (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (ρ : Matrix ι ι ℂ)
    (p q : ι) :
    semigrupo betatgl k t ρ p q = ((Real.exp (-(t * taxa betatgl k p q)) : ℝ) : ℂ) * ρ p q := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.no_tempo_zero` (proof elided · prova elidida)

```lean
theorem no_tempo_zero (betatgl : ℝ) (k : ι → ℝ) (ρ : Matrix ι ι ℂ) :
    semigrupo betatgl k 0 ρ = ρ := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.a_lei_do_semigrupo` (proof elided · prova elidida)

```lean
theorem a_lei_do_semigrupo (betatgl : ℝ) (k : ι → ℝ) (s t : ℝ) (ρ : Matrix ι ι ℂ) :
    semigrupo betatgl k (s + t) ρ = semigrupo betatgl k s (semigrupo betatgl k t ρ) := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.o_gerador_e_a_derivada` (proof elided · prova elidida)

> ★ O gerador é a derivada do semigrupo.

```lean
theorem o_gerador_e_a_derivada (betatgl : ℝ) (k : ι → ℝ) (hb : 0 ≤ betatgl)
    (ρ : Matrix ι ι ℂ) (t : ℝ) (p q : ι) :
    HasDerivAt (fun s : ℝ => semigrupo betatgl k s ρ p q)
      (gerador betatgl k (semigrupo betatgl k t ρ) p q) t := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.o_semigrupo_preserva_o_traco` (proof elided · prova elidida)

```lean
theorem o_semigrupo_preserva_o_traco (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (ρ : Matrix ι ι ℂ) :
    (semigrupo betatgl k t ρ).trace = ρ.trace := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.o_semigrupo_vai_ao_atrator` (proof elided · prova elidida)

> ★ O semigrupo vai ao atrator: a coerência entre níveis distintos de `K` morre, o resto
>     fica.

```lean
theorem o_semigrupo_vai_ao_atrator (betatgl : ℝ) (k : ι → ℝ) (hb : 0 < betatgl)
    (hk : ∀ p, 0 ≤ k p) (ρ : Matrix ι ι ℂ) (p q : ι) :
    Tendsto (fun t : ℝ => semigrupo betatgl k t ρ p q) atTop
      (𝓝 (if k p = k q then ρ p q else 0)) := …
```

**def** `TGLExt.OSemigrupoDeLindbladDaFronteira.coef`

> O coeficiente de Kraus: `(t · betatgl)^n / n!`.

```lean
noncomputable def coef (betatgl t : ℝ) (n : ℕ) : ℝ := (t * betatgl) ^ n / (n.factorial : ℝ)
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.coef_nonneg` (proof elided · prova elidida)

```lean
theorem coef_nonneg (betatgl t : ℝ) (hb : 0 ≤ betatgl) (ht : 0 ≤ t) (n : ℕ) :
    0 ≤ coef betatgl t n := …
```

**def** `TGLExt.OSemigrupoDeLindbladDaFronteira.peso`

> O peso diagonal do `n`-ésimo operador de Kraus.

```lean
noncomputable def peso (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (n : ℕ) (p : ι) : ℝ :=
  Real.exp (-(t * betatgl / 2 * Real.sqrt (k p) ^ 2)) * Real.sqrt (k p) ^ n
```

**def** `TGLExt.OSemigrupoDeLindbladDaFronteira.Dn`

> O `n`-ésimo operador de Kraus (diagonal).

```lean
noncomputable def Dn (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (n : ℕ) : Matrix ι ι ℂ :=
  diagonal fun p => ((peso betatgl k t n p : ℝ) : ℂ)
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.Dn_adjunto` (proof elided · prova elidida)

```lean
theorem Dn_adjunto (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (n : ℕ) :
    (Dn betatgl k t n)ᴴ = Dn betatgl k t n := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.termo_apply` (proof elided · prova elidida)

```lean
theorem termo_apply (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (n : ℕ) (ρ : Matrix ι ι ℂ) (p q : ι) :
    ((coef betatgl t n : ℝ) • (Dn betatgl k t n * ρ * (Dn betatgl k t n)ᴴ)) p q
      = (((t * betatgl * (Real.sqrt (k p) * Real.sqrt (k q))) ^ n / (n.factorial : ℝ) : ℝ) : ℂ)
        * (((Real.exp (-(t * betatgl / 2 * Real.sqrt (k p) ^ 2))
            * Real.exp (-(t * betatgl / 2 * Real.sqrt (k q) ^ 2)) : ℝ) : ℂ) * ρ p q) := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.a_forma_de_kraus_do_semigrupo` (proof elided · prova elidida)

> ★ A forma de Kraus do semigrupo: soma convergente de `c_n • (D_n ρ D_nᴴ)`.

```lean
theorem a_forma_de_kraus_do_semigrupo (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (ρ : Matrix ι ι ℂ)
    (p q : ι) :
    HasSum (fun n : ℕ => ((coef betatgl t n : ℝ) • (Dn betatgl k t n * ρ * (Dn betatgl k t n)ᴴ)) p q)
      (semigrupo betatgl k t ρ p q) := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.quad` (proof elided · prova elidida)

```lean
theorem quad (M : Matrix ι ι ℂ) (x : ι → ℂ) :
    star x ⬝ᵥ (M *ᵥ x) = ∑ p, ∑ q, conj (x p) * M p q * x q := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.taxa_comm` (proof elided · prova elidida)

```lean
theorem taxa_comm (betatgl : ℝ) (k : ι → ℝ) (p q : ι) :
    taxa betatgl k p q = taxa betatgl k q p := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.o_semigrupo_preserva_a_positividade` (proof elided · prova elidida)

> ★ O semigrupo leva positivo em positivo (`betatgl ≥ 0`, `t ≥ 0`).

```lean
theorem o_semigrupo_preserva_a_positividade (betatgl : ℝ) (k : ι → ℝ) (t : ℝ)
    (hb : 0 ≤ betatgl) (ht : 0 ≤ t) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosSemidef) :
    (semigrupo betatgl k t ρ).PosSemidef := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.a_positividade_e_completa` (proof elided · prova elidida)

> ★ A positividade é completa: o semigrupo ampliado por um sistema auxiliar finito `κ`
>     (gerador modular `k ∘ fst` sobre `ι × κ`) também leva positivo em positivo.

```lean
theorem a_positividade_e_completa {κ : Type*} [Fintype κ] [DecidableEq κ]
    (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (hb : 0 ≤ betatgl) (ht : 0 ≤ t)
    (ρ : Matrix (ι × κ) (ι × κ) ℂ) (hρ : ρ.PosSemidef) :
    (semigrupo betatgl (fun p : ι × κ => k p.1) t ρ).PosSemidef := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.no_produto_o_semigrupo_age_so_no_primeiro_fator` (proof elided · prova elidida)

> O semigrupo ampliado age só no primeiro fator: num produto `ρ ⊗ σ` dá `(T ρ) ⊗ σ`.

```lean
theorem no_produto_o_semigrupo_age_so_no_primeiro_fator {κ : Type*}
    (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (ρ : Matrix ι ι ℂ) (σ : Matrix κ κ ℂ) :
    semigrupo betatgl (fun p : ι × κ => k p.1) t
        (Matrix.of fun p q : ι × κ => ρ p.1 q.1 * σ p.2 q.2)
      = Matrix.of fun p q : ι × κ => semigrupo betatgl k t ρ p.1 q.1 * σ p.2 q.2 := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.todo_K_positivo_se_diagonaliza` (proof elided · prova elidida)

> ★ Todo `K` positivo semidefinido é `U · diagonal k · Uᴴ` com `U` unitária e `k ≥ 0`.

```lean
theorem todo_K_positivo_se_diagonaliza (Kq : Matrix ι ι ℂ) (hK : Kq.PosSemidef) :
    ∃ (U : Matrix ι ι ℂ) (k : ι → ℝ), Uᴴ * U = 1 ∧ U * Uᴴ = 1 ∧ (∀ p, 0 ≤ k p)
      ∧ Kq = U * K k * Uᴴ := …
```

**def** `TGLExt.OSemigrupoDeLindbladDaFronteira.raizDe`

> A raiz de `K = U · diagonal k · Uᴴ`.

```lean
noncomputable def raizDe (U : Matrix ι ι ℂ) (k : ι → ℝ) : Matrix ι ι ℂ := U * raizK k * Uᴴ
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.a_raiz_ao_quadrado` (proof elided · prova elidida)

```lean
theorem a_raiz_ao_quadrado (U : Matrix ι ι ℂ) (k : ι → ℝ) (hU : Uᴴ * U = 1)
    (hk : ∀ p, 0 ≤ k p) : raizDe U k * raizDe U k = U * K k * Uᴴ := …
```

**def** `TGLExt.OSemigrupoDeLindbladDaFronteira.geradorDe`

> O gerador de Lindblad com um salto `L` qualquer.

```lean
noncomputable def geradorDe (L ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  L * ρ * Lᴴ - (1 / 2 : ℂ) • (Lᴴ * L * ρ + ρ * (Lᴴ * L))
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.gerador_e_geradorDe` (proof elided · prova elidida)

```lean
theorem gerador_e_geradorDe (betatgl : ℝ) (k : ι → ℝ) (ρ : Matrix ι ι ℂ) :
    gerador betatgl k ρ = geradorDe (salto betatgl k) ρ := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.o_salto_geral_e_a_raiz` (proof elided · prova elidida)

> O salto com `K` qualquer é `√betatgl • √K`.

```lean
theorem o_salto_geral_e_a_raiz (U : Matrix ι ι ℂ) (betatgl : ℝ) (k : ι → ℝ)
    (hb : 0 ≤ betatgl) (hk : ∀ p, 0 ≤ k p) :
    U * salto betatgl k * Uᴴ = ((Real.sqrt betatgl : ℝ) : ℂ) • raizDe U k := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.o_gerador_com_K_qualquer` (proof elided · prova elidida)

> ★ O gerador com `K` qualquer é o do caso diagonal, visto na base de `K`.

```lean
theorem o_gerador_com_K_qualquer (U : Matrix ι ι ℂ) (hU : Uᴴ * U = 1) (hU' : U * Uᴴ = 1)
    (betatgl : ℝ) (k : ι → ℝ) (ρ : Matrix ι ι ℂ) :
    geradorDe (U * salto betatgl k * Uᴴ) ρ = U * gerador betatgl k (Uᴴ * ρ * U) * Uᴴ := …
```

**def** `TGLExt.OSemigrupoDeLindbladDaFronteira.semigrupoDe`

> O semigrupo com `K` qualquer.

```lean
noncomputable def semigrupoDe (U : Matrix ι ι ℂ) (betatgl : ℝ) (k : ι → ℝ) (t : ℝ)
    (ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  U * semigrupo betatgl k t (Uᴴ * ρ * U) * Uᴴ
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.a_lei_do_semigrupo_geral` (proof elided · prova elidida)

```lean
theorem a_lei_do_semigrupo_geral (U : Matrix ι ι ℂ) (hU : Uᴴ * U = 1) (hU' : U * Uᴴ = 1)
    (betatgl : ℝ) (k : ι → ℝ) (s t : ℝ) (ρ : Matrix ι ι ℂ) :
    semigrupoDe U betatgl k 0 ρ = ρ
    ∧ semigrupoDe U betatgl k (s + t) ρ
        = semigrupoDe U betatgl k s (semigrupoDe U betatgl k t ρ) := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.o_semigrupo_geral_preserva_o_traco` (proof elided · prova elidida)

```lean
theorem o_semigrupo_geral_preserva_o_traco (U : Matrix ι ι ℂ) (hU : Uᴴ * U = 1)
    (hU' : U * Uᴴ = 1) (betatgl : ℝ) (k : ι → ℝ) (t : ℝ) (ρ : Matrix ι ι ℂ) :
    (semigrupoDe U betatgl k t ρ).trace = ρ.trace := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.o_semigrupo_geral_preserva_a_positividade` (proof elided · prova elidida)

> ★ Com `K` qualquer, o semigrupo leva positivo em positivo.

```lean
theorem o_semigrupo_geral_preserva_a_positividade (U : Matrix ι ι ℂ) (betatgl : ℝ)
    (k : ι → ℝ) (t : ℝ) (hb : 0 ≤ betatgl) (ht : 0 ≤ t) (ρ : Matrix ι ι ℂ)
    (hρ : ρ.PosSemidef) : (semigrupoDe U betatgl k t ρ).PosSemidef := …
```

**theorem** `TGLExt.OSemigrupoDeLindbladDaFronteira.o_atrator_com_K_qualquer` (proof elided · prova elidida)

> ★ O atrator com `K` qualquer: o gerador se anula exatamente nos estados sem coerência,
>     na base de `K`, entre níveis distintos.

```lean
theorem o_atrator_com_K_qualquer (U : Matrix ι ι ℂ) (hU : Uᴴ * U = 1) (hU' : U * Uᴴ = 1)
    (betatgl : ℝ) (k : ι → ℝ) (hb : 0 < betatgl) (hk : ∀ p, 0 ≤ k p) (ρ : Matrix ι ι ℂ) :
    geradorDe (U * salto betatgl k * Uᴴ) ρ = 0
      ↔ ∀ p q, k p ≠ k q → (Uᴴ * ρ * U) p q = 0 := …
```

### `TGLExt.OSeparadorDoGrafo` · v418 · 13 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSeparadorDoGrafo.lean)

> # O separador do grafo é uma operação
>
> Leitura [ONTO]: isso é uma operação, não é ontologia, porque é o
> separador do grafo.
>
> A fórmula `A ++ B` é um grafo de cláusulas e variáveis. O separador é o conjunto das
> variáveis que os dois lados partilham. Este módulo tipa a operação sobre as fórmulas da
> fronteira, sem axioma novo:
>
> * `usa A i`: a variável `i` aparece em `A`.
> * `cola A x y`: a palavra que lê `x` onde `A` usa a variável e `y` fora.
> * `★ o_separador_reparte_o_sentido`: se toda variável partilhada está no separador `sep`,
>   então `A ++ B` é satisfazível se e somente se há uma leitura `x` de `A` e uma leitura `y`
>   de `B` que concordam no separador.
> * `sem_separador_o_sentido_e_produto`: quando o separador é vazio (nada é partilhado),
>   `A ++ B` é satisfazível se e somente se `A` e `B` o são, cada um por si.
> * `o_bit_do_sentido_e_o_produto`: nesse caso `decideSAT (A ++ B) = (decideSAT A && decideSAT B)`.
>
> O que NÃO está aqui: cota de passos, nem máquina. A operação custa uma leitura por palavra
> do separador: com `k` variáveis no separador são `2^k` concordâncias a conferir. Ela é
> polinomial quando o separador cresce como logaritmo do tamanho, e não se prova aqui (nem é
> verdade em geral) que toda fórmula tenha separador pequeno. `AFronteira` segue `[OPEN]`.

**def** `TGLExt.OSeparadorDoGrafo.usa`

> A variável `i` aparece na fórmula `A`.

```lean
def usa (A : List (List (ℕ × Bool))) (i : ℕ) : Bool :=
  A.any fun C => C.any fun p => p.1 == i
```

**theorem** `TGLExt.OSeparadorDoGrafo.usa_de_literal` (proof elided · prova elidida)

```lean
theorem usa_de_literal (A : List (List (ℕ × Bool))) (C : List (ℕ × Bool)) (hC : C ∈ A)
    (p : ℕ × Bool) (hp : p ∈ C) : usa A p.1 = true := …
```

**theorem** `TGLExt.OSeparadorDoGrafo.verifica_append` (proof elided · prova elidida)

```lean
theorem verifica_append (A B : List (List (ℕ × Bool))) (bs : List Bool) :
    verificaNaFita (A ++ B) bs = (verificaNaFita A bs && verificaNaFita B bs) := …
```

**theorem** `TGLExt.OSeparadorDoGrafo.verifica_mono` (proof elided · prova elidida)

> Quem lê mais, cumpre mais: se toda letra lida por `u` é lida igual por `v`, o que `u`
> cumpre `v` cumpre.

```lean
theorem verifica_mono (X : List (List (ℕ × Bool))) (u v : List Bool)
    (hlit : ∀ C ∈ X, ∀ p ∈ C, u[p.1]? = some p.2 → v[p.1]? = some p.2)
    (h : verificaNaFita X u = true) : verificaNaFita X v = true := …
```

**def** `TGLExt.OSeparadorDoGrafo.cola`

> A palavra colada: `x` onde `A` usa a variável, `y` fora.

```lean
def cola (A : List (List (ℕ × Bool))) (x y : List Bool) : List Bool :=
  (List.range (max x.length y.length)).map fun i =>
    if usa A i = true then x.getD i false else y.getD i false
```

**theorem** `TGLExt.OSeparadorDoGrafo.cola_get` (proof elided · prova elidida)

```lean
theorem cola_get (A : List (List (ℕ × Bool))) (x y : List Bool) (i : ℕ)
    (hi : i < max x.length y.length) :
    (cola A x y)[i]? = some (if usa A i = true then x.getD i false else y.getD i false) := …
```

**theorem** `TGLExt.OSeparadorDoGrafo.lido_esta_na_fita` (proof elided · prova elidida)

```lean
theorem lido_esta_na_fita (x : List Bool) (i : ℕ) (b : Bool) (h : x[i]? = some b) :
    i < x.length := …
```

**theorem** `TGLExt.OSeparadorDoGrafo.getD_do_lido` (proof elided · prova elidida)

```lean
theorem getD_do_lido (x : List Bool) (i : ℕ) (b : Bool) (h : x[i]? = some b) :
    x.getD i false = b := …
```

**theorem** `TGLExt.OSeparadorDoGrafo.cola_esq` (proof elided · prova elidida)

```lean
theorem cola_esq (A : List (List (ℕ × Bool))) (x y : List Bool) (i : ℕ) (b : Bool)
    (hu : usa A i = true) (h : x[i]? = some b) : (cola A x y)[i]? = some b := …
```

**theorem** `TGLExt.OSeparadorDoGrafo.cola_dir` (proof elided · prova elidida)

```lean
theorem cola_dir (A : List (List (ℕ × Bool))) (x y : List Bool) (i : ℕ) (b : Bool)
    (hu : usa A i = false) (h : y[i]? = some b) : (cola A x y)[i]? = some b := …
```

**theorem** `TGLExt.OSeparadorDoGrafo.o_separador_reparte_o_sentido` (proof elided · prova elidida)

> ★ O separador reparte o sentido: `A ++ B` é satisfazível se e somente se os dois lados
> têm leituras que concordam no separador.

```lean
theorem o_separador_reparte_o_sentido (A B : List (List (ℕ × Bool))) (sep : ℕ → Bool)
    (hsep : ∀ C ∈ B, ∀ p ∈ C, usa A p.1 = true → sep p.1 = true) :
    satisfazivel (A ++ B) ↔
      ∃ x y : List Bool, (∀ i, sep i = true → x[i]? = y[i]?) ∧
        verificaNaFita A x = true ∧ verificaNaFita B y = true := …
```

**theorem** `TGLExt.OSeparadorDoGrafo.sem_separador_o_sentido_e_produto` (proof elided · prova elidida)

> Sem separador (nada é partilhado), o sentido do todo é o produto dos sentidos.

```lean
theorem sem_separador_o_sentido_e_produto (A B : List (List (ℕ × Bool)))
    (hdisj : ∀ C ∈ B, ∀ p ∈ C, usa A p.1 = false) :
    satisfazivel (A ++ B) ↔ satisfazivel A ∧ satisfazivel B := …
```

**theorem** `TGLExt.OSeparadorDoGrafo.o_bit_do_sentido_e_o_produto` (proof elided · prova elidida)

> O bit do sentido, sem separador, é o produto dos bits.

```lean
theorem o_bit_do_sentido_e_o_produto (A B : List (List (ℕ × Bool)))
    (hdisj : ∀ C ∈ B, ∀ p ∈ C, usa A p.1 = false) :
    decideSAT (A ++ B) = (decideSAT A && decideSAT B) := …
```

### `TGLExt.OSeparadorEAsDuasPresencas` · v418 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSeparadorEAsDuasPresencas.lean)

> # O separador no estado de Bell e as duas presenças
>
> Leitura [ONTO]: antes da paridade, o que existe é simplesmente o separador no
> estado de Bell… uma vez que o estado de Bell é conjugado no fluxo modular, o relógio passa a
> estar presente. E a esperança condicional governa o fluxo modular… O que se tem no estado de Bell
> são duas presenças. Uma possível de pagar o custo e atravessar após o salto de Davies, e outra
> coincidente consigo, presente somente no infinito. Inalcançável, portanto, em tempo finito. Sem
> relógio.
>
> 1. **O separador.** `Ω = Φ⁺` é separador e cíclico para a álgebra de um lado, e separador para
>    a do outro lado (`Omega_e_separador`, `Omega_e_ciclico`, `Omega_e_separador_do_outro_lado`).
>    O vetor produto não separa (`OJDeTomitaNoVetorDeBell.sem_emaranhamento_nao_ha_indexacao`).
>    O fluxo modular desse par é trivial (`Δ = 1`, `o_modular_e_trivial`): sem relógio.
> 2. **O relógio entra com o transporte.** O passo `ρ ↦ ρ + 𝓓 ρ` com `K_∂ = 2 (1 − P)`, iterado
>    `n` vezes, dá `leitura + (1 − betatgl)ⁿ (ρ − leitura)` (`o_passo_iterado`); a leitura
>    (esperança condicional) não muda ao longo dos passos (`a_leitura_governa_o_passo`).
> 3. **As duas presenças.** A que paga e atravessa: depois de cada passo fica o resíduo, de tamanho
>    `(1 − betatgl)ⁿ`, nunca nulo (`a_coincidencia_nao_chega_em_passo_finito`), e o mesmo em tempo
>    contínuo (`a_coincidencia_nao_chega_em_tempo_finito`). A coincidente consigo: a leitura é o
>    limite (`a_coincidencia_esta_no_infinito`) e, onde já se está nela, nenhum passo move nada
>    (`o_que_coincide_consigo_nao_tem_relogio`).
>
> O que NÃO está aqui: Takesaki com fluxo modular não trivial (em `H4` com `Φ⁺` o fluxo é a
> identidade, e a condição de Takesaki é vazia). Nada aqui move `AFronteira` ([OPEN]).
> Sem sorry, sem axiom.

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.Omega_e_separador` (proof elided · prova elidida)

> ★ `Ω` separa a álgebra de um lado: `a Ω = 0` só com `a = 0`.

```lean
theorem Omega_e_separador (a : M2) (h : esq a Ω = 0) : a = 0 := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.Omega_e_ciclico` (proof elided · prova elidida)

> ★ `Ω` é cíclico: todo vetor de `H4` é `a Ω`.

```lean
theorem Omega_e_ciclico (x : H4) : ∃ a : M2, esq a Ω = x := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.dir_Omega` (proof elided · prova elidida)

```lean
theorem dir_Omega (b : M2) (i j : Bool) : dir b Ω (i, j) = r * b j i := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.Omega_e_separador_do_outro_lado` (proof elided · prova elidida)

> ★ `Ω` separa também a álgebra do outro lado (o comutante).

```lean
theorem Omega_e_separador_do_outro_lado (b : M2) (h : dir b Ω = 0) : b = 0 := …
```

**def** `TGLExt.OSeparadorEAsDuasPresencas.passo`

> O passo com `K_∂ = 2 (1 − P)`.

```lean
noncomputable def passo (P : Matrix ι ι ℂ) (betatgl : ℝ) (ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  ρ + geradorDe (saltoDe P 0 (Real.sqrt (2 * betatgl))) ρ
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.a_leitura_e_linear` (proof elided · prova elidida)

```lean
theorem a_leitura_e_linear (P : Matrix ι ι ℂ) (c : ℂ) (X Y : Matrix ι ι ℂ) :
    leituraDe P (X + c • Y) = leituraDe P X + c • leituraDe P Y := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.a_leitura_da_diferenca` (proof elided · prova elidida)

```lean
theorem a_leitura_da_diferenca (P : Matrix ι ι ℂ) (X Y : Matrix ι ι ℂ) :
    leituraDe P (X - Y) = leituraDe P X - leituraDe P Y := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.a_leitura_governa_o_passo` (proof elided · prova elidida)

> ★ A esperança condicional governa o passo: a leitura não muda.

```lean
theorem a_leitura_governa_o_passo (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) :
    leituraDe P (passo P betatgl ρ) = leituraDe P ρ := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.o_passo_iterado` (proof elided · prova elidida)

> ★ `n` passos: a leitura inteira e o resto com `(1 − betatgl)ⁿ`.

```lean
theorem o_passo_iterado (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ) (n : ℕ) :
    (passo P betatgl)^[n] ρ
      = leituraDe P ρ + (((1 - betatgl) ^ n : ℝ) : ℂ) • (ρ - leituraDe P ρ) := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.a_coincidencia_nao_chega_em_passo_finito` (proof elided · prova elidida)

> ★ A que paga e atravessa: em nenhum número finito de passos o estado coincide com a
>     leitura; fica sempre o resíduo.

```lean
theorem a_coincidencia_nao_chega_em_passo_finito (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) (betatgl : ℝ) (hb : 0 ≤ betatgl) (hb1 : betatgl ≠ 1) (ρ : Matrix ι ι ℂ)
    (hρ : leituraDe P ρ ≠ ρ) (n : ℕ) :
    (passo P betatgl)^[n] ρ ≠ leituraDe P ρ := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.a_coincidencia_nao_chega_em_tempo_finito` (proof elided · prova elidida)

> O mesmo em tempo contínuo: em nenhum tempo finito o transporte coincide com a leitura.

```lean
theorem a_coincidencia_nao_chega_em_tempo_finito (P : Matrix ι ι ℂ) (a b t : ℝ)
    (ρ : Matrix ι ι ℂ) (hρ : leituraDe P ρ ≠ ρ) :
    fluxoDe P a b t ρ ≠ leituraDe P ρ := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.a_coincidencia_esta_no_infinito` (proof elided · prova elidida)

> ★ A coincidente consigo: a leitura é o limite dos passos, presente só no infinito.

```lean
theorem a_coincidencia_esta_no_infinito (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 < betatgl) (hb2 : betatgl < 2) (ρ : Matrix ι ι ℂ) (p q : ι) :
    Tendsto (fun n : ℕ => ((passo P betatgl)^[n] ρ) p q) atTop (𝓝 (leituraDe P ρ p q)) := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.o_que_coincide_consigo_nao_tem_relogio` (proof elided · prova elidida)

> ★ Sem relógio: onde o estado já coincide com a sua leitura, nenhum passo move nada.

```lean
theorem o_que_coincide_consigo_nao_tem_relogio (P : Matrix ι ι ℂ) (hP : P * P = P)
    (hH : Pᴴ = P) (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix ι ι ℂ)
    (hρ : leituraDe P ρ = ρ) (n : ℕ) : (passo P betatgl)^[n] ρ = ρ := …
```

**theorem** `TGLExt.OSeparadorEAsDuasPresencas.as_duas_presencas_no_par` (proof elided · prova elidida)

> ★ No par ligado de `H4`: as duas presenças.

```lean
theorem as_duas_presencas_no_par (betatgl : ℝ) (hb : 0 < betatgl) (hb1 : betatgl < 1)
    (ρ : Matrix (Bool × Bool) (Bool × Bool) ℂ) (hρ : leituraDe Ppar ρ ≠ ρ) :
    (∀ n : ℕ, (passo Ppar betatgl)^[n] ρ ≠ leituraDe Ppar ρ)
    ∧ (∀ p q, Tendsto (fun n : ℕ => ((passo Ppar betatgl)^[n] ρ) p q) atTop
        (𝓝 (leituraDe Ppar ρ p q)))
    ∧ (∀ n : ℕ, (passo Ppar betatgl)^[n] (leituraDe Ppar ρ) = leituraDe Ppar ρ) := …
```

### `TGLExt.OSetorDeLigacaoEmH4` · v418 · 16 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSetorDeLigacaoEmH4.lean)

> # O setor de ligação em H4: a degenerescência de Bell em forma verdadeira
>
> `ABaseDeBellEmH4` provou a parede: em `H4` nenhum operador que anticomute com a paridade tem
> os QUATRO vetores de Bell no mesmo nível `betatgl > 0`. Este módulo dá ao enunciado do
> artigo («Degenerescência da base de Bell no Piso de Hilbert») um objeto e uma forma que
> fecha.
>
> DEFINIÇÕES (escolhas deste arquivo, ditas):
> * O Hamiltoniano de ligação do artigo, `−V₀(|ψ₊⟩⟨ψ₋| + |ψ₋⟩⟨ψ₊|)`, é a troca `+ ↔ −`. Em
>   `H4` (Palavra ⊗ Verbo) a troca nos dois fatores é o `espelho`.
> * O SETOR DE LIGAÇÃO é o subespaço que o espelho fixa: `NoSetorDeLigacao x := espelho x = x`.
> * O Hamiltoniano com piso: `Hlig betatgl V0 := (betatgl + V0) • 1 − V0 • espelho`.
>   `betatgl` entra como o NÍVEL do piso, por hipótese; não é derivado aqui.
>
> O QUE FICA PROVADO:
> 1. `★ o_setor_de_ligacao_e_gerado_por_dois_bell`: o setor de ligação é gerado por Φ⁺ e Ψ⁺
>    (`bell (false,false)` e `bell (true,false)`); Φ⁻ e Ψ⁻ estão fora
>    (`os_bell_menos_estao_fora_do_setor`). O setor tem dimensão DOIS, não quatro.
> 2. `★ os_niveis_do_hamiltoniano_de_ligacao`: `Hlig` tem Φ⁺, Ψ⁺ no nível `betatgl` e Φ⁻, Ψ⁻
>    no nível `betatgl + 2V₀`. A base de Bell diagonaliza `Hlig`.
> 3. `★ o_piso`: com `V₀ ≥ 0`, `betatgl · ‖x‖² ≤ Re ⟪x, Hlig x⟫` para todo `x` (o espectro é
>    limitado inferiormente por `betatgl`), e `o_piso_so_e_atingido_no_setor_de_ligacao`: com
>    `V₀ ≠ 0`, `Hlig x = betatgl • x` se e só se `x` está no setor de ligação.
> 4. A ANTICOMUTAÇÃO do artigo vale, mas com o sinal de UM fator (Palavra ou Verbo), não com a
>    paridade (que comuta com o espelho): `★ cada_sinal_anticomuta_com_o_espelho`. E é ela
>    que leva o nível de baixo ao de cima: `o_sinal_da_palavra_troca_os_niveis`
>    (Φ⁺ ↔ Φ⁻, Ψ⁺ ↔ Ψ⁻).
> 5. Dentro do setor de ligação a PARIDADE levanta a degenerescência: Φ⁺ tem paridade `−1`,
>    Ψ⁺ tem `+1` (`a_paridade_separa_o_setor_de_ligacao`).
>
> EM QUE DIFERE DO TEXTO DO ARTIGO: (a) o nível degenerado tem dimensão 2 (Φ⁺, Ψ⁺), não 4;
> (b) os quatro vetores de Bell são a base em que o par (paridade, espelho) NÃO deixa
> degenerescência alguma; (c) quem anticomuta com `Hlig − (betatgl+V₀)` é o sinal de um fator,
> não a paridade do par; (d) `betatgl` é o piso por hipótese do modelo.
>
> Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**def** `TGLExt.OSetorDeLigacaoEmH4.NoSetorDeLigacao`

> O setor de ligação: o que o espelho fixa.

```lean
def NoSetorDeLigacao (x : H4) : Prop := espelho x = x
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.os_bell_mais_estao_no_setor` (proof elided · prova elidida)

```lean
theorem os_bell_mais_estao_no_setor (c : Bool) : NoSetorDeLigacao (bell (c, false)) := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.espelho_bell_menos` (proof elided · prova elidida)

```lean
theorem espelho_bell_menos (c : Bool) : espelho (bell (c, true)) = -bell (c, true) := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.bell_ne_zero` (proof elided · prova elidida)

```lean
theorem bell_ne_zero (i : Bool × Bool) : bell i ≠ 0 := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.os_bell_menos_estao_fora_do_setor` (proof elided · prova elidida)

```lean
theorem os_bell_menos_estao_fora_do_setor (c : Bool) : ¬ NoSetorDeLigacao (bell (c, true)) := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.o_coeficiente_menos_e_zero` (proof elided · prova elidida)

```lean
theorem o_coeficiente_menos_e_zero (c : Bool) (x : H4) (hx : NoSetorDeLigacao x) :
    ⟪bell (c, true), x⟫_ℂ = 0 := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.o_setor_de_ligacao_e_gerado_por_dois_bell` (proof elided · prova elidida)

> ★ O setor de ligação é gerado por Φ⁺ e Ψ⁺.

```lean
theorem o_setor_de_ligacao_e_gerado_por_dois_bell (x : H4) (hx : NoSetorDeLigacao x) :
    x = ⟪bell (false, false), x⟫_ℂ • bell (false, false)
        + ⟪bell (true, false), x⟫_ℂ • bell (true, false) := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.cada_sinal_anticomuta_com_o_espelho` (proof elided · prova elidida)

> ★ Cada sinal anticomuta com o espelho; a paridade (o produto) comuta.

```lean
theorem cada_sinal_anticomuta_com_o_espelho (x : H4) :
    espelho (sinalDaPalavra x) = -sinalDaPalavra (espelho x)
    ∧ espelho (sinalDoVerbo x) = -sinalDoVerbo (espelho x)
    ∧ espelho (paridade x) = paridade (espelho x) := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.o_sinal_da_palavra_troca_os_niveis` (proof elided · prova elidida)

> O sinal da Palavra troca Φ⁺ ↔ Φ⁻ e Ψ⁺ ↔ Ψ⁻.

```lean
theorem o_sinal_da_palavra_troca_os_niveis (c s : Bool) :
    sinalDaPalavra (bell (c, s)) = bell (c, !s) := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.a_paridade_separa_o_setor_de_ligacao` (proof elided · prova elidida)

> A paridade separa o setor de ligação: Φ⁺ tem `−1`, Ψ⁺ tem `+1`.

```lean
theorem a_paridade_separa_o_setor_de_ligacao :
    paridade (bell (false, false)) = -bell (false, false)
    ∧ paridade (bell (true, false)) = bell (true, false) := …
```

**def** `TGLExt.OSetorDeLigacaoEmH4.Hlig`

> `Hlig = (betatgl + V₀) • 1 − V₀ • espelho`.

```lean
noncomputable def Hlig (betatgl V0 : ℝ) : H4 →ₗ[ℂ] H4 :=
  ((betatgl + V0 : ℝ) : ℂ) • LinearMap.id - (V0 : ℂ) • espelho
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.Hlig_apply` (proof elided · prova elidida)

```lean
theorem Hlig_apply (betatgl V0 : ℝ) (x : H4) :
    Hlig betatgl V0 x = ((betatgl + V0 : ℝ) : ℂ) • x - (V0 : ℂ) • espelho x := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.os_niveis_do_hamiltoniano_de_ligacao` (proof elided · prova elidida)

> ★ Os níveis: Φ⁺, Ψ⁺ em `betatgl`; Φ⁻, Ψ⁻ em `betatgl + 2V₀`.

```lean
theorem os_niveis_do_hamiltoniano_de_ligacao (betatgl V0 : ℝ) (c : Bool) :
    Hlig betatgl V0 (bell (c, false)) = (betatgl : ℂ) • bell (c, false)
    ∧ Hlig betatgl V0 (bell (c, true)) = ((betatgl + 2 * V0 : ℝ) : ℂ) • bell (c, true) := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.o_espelho_guarda_a_norma` (proof elided · prova elidida)

```lean
theorem o_espelho_guarda_a_norma (x : H4) : ‖espelho x‖ = ‖x‖ := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.o_piso` (proof elided · prova elidida)

> ★ O piso: com `V₀ ≥ 0`, `betatgl · ‖x‖² ≤ Re ⟪x, Hlig x⟫`.

```lean
theorem o_piso (betatgl V0 : ℝ) (hV : 0 ≤ V0) (x : H4) :
    betatgl * ‖x‖ ^ 2 ≤ (⟪x, Hlig betatgl V0 x⟫_ℂ).re := …
```

**theorem** `TGLExt.OSetorDeLigacaoEmH4.o_piso_so_e_atingido_no_setor_de_ligacao` (proof elided · prova elidida)

> Com `V₀ ≠ 0`, o piso só é atingido no setor de ligação.

```lean
theorem o_piso_so_e_atingido_no_setor_de_ligacao (betatgl V0 : ℝ) (hV : V0 ≠ 0) (x : H4) :
    Hlig betatgl V0 x = (betatgl : ℂ) • x ↔ NoSetorDeLigacao x := …
```

### `TGLExt.OSubespacoRealDoPar` · v418 · 7 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSubespacoRealDoPar.lean)

> # O subespaço real do par está em posição padrão
>
> Segunda pedra do teorema de Tomita em dimensão QUALQUER, pela rota de Rieffel e van Daele,
> que só usa operadores limitados. Para duas álgebras-* de operadores `M` e `N` que comutam
> (`N` no papel de `M′`) e um vetor `Ω`, o subespaço real
>
>   `K = fecho { a Ω | a ∈ M, a* = a }`
>
> satisfaz:
>
> * `pareamento_real`: `⟨b Ω, a Ω⟩` é real para `a ∈ M`, `b ∈ N` auto-adjuntos;
> * `★ K_inter_iK`: se `N Ω` é denso (isto é, `Ω` é separador para `M`), então
>   `K ∩ iK = {0}`;
> * `★ K_mais_iK_denso`: se `M Ω` é denso (`Ω` cíclico), então `K + iK` é denso.
>
> Estas são as duas condições da "posição padrão" de um subespaço real fechado; delas saem,
> só com projeções limitadas, o `J` e o `Δ^{it}` do par. O que isto NÃO é: ainda não é a
> construção de `J` e `Δ^{it}`, nem o teorema `J M J = M′`. Não conta passos de máquina;
> `AFronteira` segue aberta.

**def** `TGLExt.OSubespacoRealDoPar.K`

> O subespaço real do par: o fecho dos vetores `a Ω` com `a ∈ M` auto-adjunto.

```lean
def K (M : StarSubalgebra ℂ (H →L[ℂ] H)) (Ω : H) : Set H :=
  closure {v | ∃ a ∈ M, star a = a ∧ a Ω = v}
```

**theorem** `TGLExt.OSubespacoRealDoPar.estrela_de_I` (proof elided · prova elidida)

```lean
theorem estrela_de_I : star Complex.I = -Complex.I := …
```

**theorem** `TGLExt.OSubespacoRealDoPar.parte_imaginaria_autoadjunta` (proof elided · prova elidida)

> `I • (b - b*)` é auto-adjunto.

```lean
theorem parte_imaginaria_autoadjunta (b : H →L[ℂ] H) :
    star (Complex.I • (b - star b)) = Complex.I • (b - star b) := …
```

**theorem** `TGLExt.OSubespacoRealDoPar.pareamento_real` (proof elided · prova elidida)

> `⟨b Ω, a Ω⟩` é real quando `a` e `b` são auto-adjuntos e comutam.

```lean
theorem pareamento_real (a b : H →L[ℂ] H) (hsa : star a = a) (hsb : star b = b)
    (hab : a * b = b * a) (Ω : H) : (inner ℂ (b Ω) (a Ω)).im = 0 := …
```

**theorem** `TGLExt.OSubespacoRealDoPar.pareamento_real_no_fecho` (proof elided · prova elidida)

> O mesmo, com o segundo vetor em `K`.

```lean
theorem pareamento_real_no_fecho (M N : StarSubalgebra ℂ (H →L[ℂ] H))
    (hcom : ∀ a ∈ M, ∀ b ∈ N, a * b = b * a) (Ω : H)
    (b : H →L[ℂ] H) (hb : b ∈ N) (hsb : star b = b) (ξ : H) (hξ : ξ ∈ K M Ω) :
    (inner ℂ (b Ω) ξ).im = 0 := …
```

**theorem** `TGLExt.OSubespacoRealDoPar.K_inter_iK` (proof elided · prova elidida)

> ★ `K ∩ iK = {0}` quando `N Ω` é denso.

```lean
theorem K_inter_iK (M N : StarSubalgebra ℂ (H →L[ℂ] H))
    (hcom : ∀ a ∈ M, ∀ b ∈ N, a * b = b * a) (Ω : H)
    (hden : Dense {v | ∃ b ∈ N, b Ω = v})
    (ζ : H) (hζ : ζ ∈ K M Ω) (hiζ : Complex.I • ζ ∈ K M Ω) : ζ = 0 := …
```

**theorem** `TGLExt.OSubespacoRealDoPar.K_mais_iK_denso` (proof elided · prova elidida)

> ★ `K + iK` é denso quando `M Ω` é denso.

```lean
theorem K_mais_iK_denso (M : StarSubalgebra ℂ (H →L[ℂ] H)) (Ω : H)
    (hcic : Dense {v | ∃ a ∈ M, a Ω = v}) :
    Dense {v | ∃ ξ ∈ K M Ω, ∃ ζ ∈ K M Ω, ξ + Complex.I • ζ = v} := …
```

### `TGLExt.OSubespacoRealTemConjugacao` · v418 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OSubespacoRealTemConjugacao.lean)

> # O subespaço real tem conjugação
>
> Nona pedra da rota de Rieffel e van Daele: a ligação com a projeção ortogonal real do
> Mathlib. O espaço de Hilbert complexo `H` é lido como real (`Re ⟨·,·⟩`), `K` é um subespaço
> real com projeção ortogonal `P`, e a posição padrão é dita em duas linhas:
>
> * `hinf`: `ζ ∈ K` e `i ζ ∈ K` implicam `ζ = 0` (`K ∩ iK = 0`);
> * `hsup`: quem é real-ortogonal a `K` e a `iK` é zero (`K + iK` é denso).
>
> Então:
>
> * `proj_simetrica`: `Re ⟨P x, y⟩ = Re ⟨x, P y⟩`;
> * `dif_injetivo`: `D = P - Q` (`dif P`) é injetivo;
> * `★ a_conjugacao_do_subespaco_real`: existem `T ≥ 0` e `J` anti-unitário com `J² = 1`,
>   `J T = T J` e `P x + i P (i x) = J (T x)`.
>
> É a conjugação modular de um subespaço real fechado em posição padrão, em dimensão
> qualquer. O que isto NÃO é: ainda não prova `J M J = M′`, nem constrói `Δ^{it}`. Não conta
> passos de máquina; `AFronteira` segue aberta.

**theorem** `TGLExt.OSubespacoRealTemConjugacao.proj_simetrica` (proof elided · prova elidida)

> A projeção real é simétrica na leitura real.

```lean
theorem proj_simetrica (K : Submodule ℝ H) [K.HasOrthogonalProjection] (x y : H) :
    (inner ℂ (K.starProjection x) y).re = (inner ℂ x (K.starProjection y)).re := …
```

**theorem** `TGLExt.OSubespacoRealTemConjugacao.dif_injetivo` (proof elided · prova elidida)

> Em posição padrão, `D = P - Q` é injetivo.

```lean
theorem dif_injetivo (K : Submodule ℝ H) [K.HasOrthogonalProjection]
    (hinf : ∀ ζ : H, ζ ∈ K → Complex.I • ζ ∈ K → ζ = 0)
    (hsup : ∀ y : H, (∀ ξ ∈ K, (inner ℂ ξ y).re = 0) →
      (∀ ξ ∈ K, (inner ℂ (Complex.I • ξ) y).re = 0) → y = 0)
    (x : H) (h : dif K.starProjection x = 0) : x = 0 := …
```

**theorem** `TGLExt.OSubespacoRealTemConjugacao.a_conjugacao_do_subespaco_real` (proof elided · prova elidida)

> ★ A conjugação modular de um subespaço real em posição padrão.

```lean
theorem a_conjugacao_do_subespaco_real (K : Submodule ℝ H) [K.HasOrthogonalProjection]
    (hinf : ∀ ζ : H, ζ ∈ K → Complex.I • ζ ∈ K → ζ = 0)
    (hsup : ∀ y : H, (∀ ξ ∈ K, (inner ℂ ξ y).re = 0) →
      (∀ ξ ∈ K, (inner ℂ (Complex.I • ξ) y).re = 0) → y = 0) :
    ∃ (T : H →L[ℂ] H) (J : H →SL[starRingEnd ℂ] H),
      0 ≤ T ∧
      (∀ x, J (T x) = K.starProjection x + Complex.I • K.starProjection (Complex.I • x)) ∧
      (∀ y, ‖J y‖ = ‖y‖) ∧ (∀ x, J (T x) = T (J x)) ∧ ∀ y, J (J y) = y := …
```

### `TGLExt.OTauEstrelaEAEscalaDaCunha` · v418 · 40 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTauEstrelaEAEscalaDaCunha.lean)

> # O τ★ como impressão do gerador, e a escala da cunha
>
> Leitura [ONTO]: O τ★ é a impressão do gerador; O produto do relógio é o
> semigrupo.
>
> O que o arquivo tipa (só Mathlib; nenhuma dependência do resto do kernel):
>
> 1. **O produto do relógio.** Para uma leitura `E` idempotente e taxa `betatgl`, o gerador impresso
>    é `G = betatgl · (E − 1)` (a forma provada em `o_gerador_impresso_e_a_leitura_com_a_taxa`)
>    e o relógio `t` produz `T t = E + e^{−betatgl·t}(1 − E)`. Lei do produto
>    (`o_produto_do_relogio_e_o_semigrupo`), o gerador como o que o semigrupo imprime
>    (`o_semigrupo_e_o_gerador_impresso`), a derivada do resíduo no zero é `−betatgl`
>    (`a_derivada_no_zero_e_a_taxa`), os fixos são os da leitura (`os_fixos_do_semigrupo`).
> 2. **A irreversibilidade.** O único inverso de `T t` é `T (−t)`, e ele amplia por `e^{betatgl·t} > 1`
>    tudo o que a leitura anula (`o_unico_inverso_e_o_relogio_ao_contrario`,
>    `o_inverso_nao_e_contracao`). Que uma aplicação positiva que guarda o traço seja contração na
>    norma do traço é [KNOWN] e NÃO está tipado aqui: a conclusão «o inverso não é canal» fica por
>    essa via.
> 3. **A constante do gerador.** `tauDoGerador betatgl = 1/betatgl` é o único tempo em que o
>    resíduo vale `e⁻¹` (`a_constante_e_unica`); o passo discreto `(1 − betatgl)ⁿ` é o mesmo
>    semigrupo com taxa `−ln(1 − betatgl) ≥ betatgl` (`o_passo_e_o_semigrupo`).
> 4. **A escala da cunha.** A órbita do impulso de rapidez `s` por `(0, 1/a)` é a linha de mundo de
>    aceleração `a`, parametrizada pelo tempo próprio `τ = s/a` (`a_linha_de_mundo_e_a_orbita_do_impulso`,
>    `a_velocidade_e_unitaria`). Como o fluxo modular da cunha em `t` é o impulso de rapidez `2πt`
>    (kernel, `fluxo_e_impulso`), uma unidade de tempo modular vale `escalaBW a = 2π/a` de tempo
>    próprio.
> 5. **τ★ em tempo próprio.** HIPÓTESE DE LEITURA (não é teorema): o parâmetro do semigrupo é o
>    parâmetro modular da cunha. Sob ela, `tauEstrela betatgl a = (1/betatgl)·(2π/a)`
>    (`tau_estrela_fecha_o_residuo`); é relativo à cunha (`tau_estrela_e_relativo_a_cunha`,
>    `o_invariante_de_tau_estrela`).
> 6. **A parede.** `a_estrutura_modular_nao_fixa_o_segundo`: mudar a unidade (a ↦ a/c) muda τ★ por
>    `c`, e todo valor positivo é o τ★ de alguma cunha (`todo_tempo_e_o_tau_estrela_de_uma_cunha`).
>    O número em segundos pede a aceleração da cunha em segundos: [INPUT].
> 7. **Conferência com os usos.** A lei de defasagem `Γ = ½·betatgl·τ★·ω²` sai da forma modular
>    com `τ★ = τm · escalaBW a` (`a_lei_de_defasagem_na_escala_da_cunha`, só álgebra); no horizonte,
>    `escalaBW (1/(4GM)) = 8πGM` (`a_escala_no_horizonte`, c = 1), o período KMS do «ramo B». A lei
>    de maio `τ = 2GM·ln(1/betatgl)` é o tempo em que `e^{−2κτ} = betatgl`
>    (`a_lei_de_maio_e_o_desvio_ao_quadrado`), tem a mesma escala da cunha
>    (`a_lei_de_maio_tem_a_escala_da_cunha`) e NÃO é a constante do gerador
>    (`a_lei_de_maio_nao_e_a_constante_do_gerador`): as duas leituras diferem por um número puro
>    que só depende de `betatgl` …

**def** `TGLExt.OTauEstrelaEAEscalaDaCunha.residuo`

> O resíduo no tempo `t` à taxa `betatgl`.

```lean
noncomputable def residuo (betatgl t : ℝ) : ℝ := Real.exp (-(betatgl * t))
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.residuo_zero` (proof elided · prova elidida)

```lean
theorem residuo_zero (betatgl : ℝ) : residuo betatgl 0 = 1 := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.residuo_pos` (proof elided · prova elidida)

```lean
theorem residuo_pos (betatgl t : ℝ) : 0 < residuo betatgl t := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.residuo_add` (proof elided · prova elidida)

> A lei do produto no resíduo.

```lean
theorem residuo_add (betatgl s t : ℝ) :
    residuo betatgl (s + t) = residuo betatgl s * residuo betatgl t := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.residuo_lt_one` (proof elided · prova elidida)

```lean
theorem residuo_lt_one {betatgl t : ℝ} (hb : 0 < betatgl) (ht : 0 < t) :
    residuo betatgl t < 1 := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_derivada_no_zero_e_a_taxa` (proof elided · prova elidida)

> ★ A impressão se lê no zero: a derivada do resíduo em `t = 0` é `−betatgl`.

```lean
theorem a_derivada_no_zero_e_a_taxa (betatgl : ℝ) :
    HasDerivAt (fun t : ℝ => residuo betatgl t) (-betatgl) 0 := …
```

**def** `TGLExt.OTauEstrelaEAEscalaDaCunha.gerador`

> O gerador impresso: a leitura com a taxa, `betatgl · (E − 1)`.

```lean
def gerador (E : V →ₗ[ℝ] V) (betatgl : ℝ) (x : V) : V := betatgl • (E x - x)
```

**def** `TGLExt.OTauEstrelaEAEscalaDaCunha.T`

> O que o relógio produz no tempo `t`: `E + e^{−betatgl·t}(1 − E)`.

```lean
noncomputable def T (E : V →ₗ[ℝ] V) (betatgl t : ℝ) (x : V) : V :=
  E x + residuo betatgl t • (x - E x)
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.T_zero` (proof elided · prova elidida)

```lean
theorem T_zero (E : V →ₗ[ℝ] V) (betatgl : ℝ) (x : V) : T E betatgl 0 x = x := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.E_T` (proof elided · prova elidida)

```lean
theorem E_T (E : V →ₗ[ℝ] V) (hE : ∀ x, E (E x) = E x) (betatgl t : ℝ) (x : V) :
    E (T E betatgl t x) = E x := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.o_produto_do_relogio_e_o_semigrupo` (proof elided · prova elidida)

> ★ O PRODUTO DO RELÓGIO É O SEMIGRUPO: `T (s + t) = T s ∘ T t`.

```lean
theorem o_produto_do_relogio_e_o_semigrupo (E : V →ₗ[ℝ] V) (hE : ∀ x, E (E x) = E x)
    (betatgl s t : ℝ) (x : V) :
    T E betatgl (s + t) x = T E betatgl s (T E betatgl t x) := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.o_semigrupo_e_o_gerador_impresso` (proof elided · prova elidida)

> ★ O semigrupo é o gerador impresso: `T t x = x + ((1 − resíduo)/betatgl) · G x`.

```lean
theorem o_semigrupo_e_o_gerador_impresso (E : V →ₗ[ℝ] V) {betatgl : ℝ} (hb : betatgl ≠ 0)
    (t : ℝ) (x : V) :
    T E betatgl t x = x + ((1 - residuo betatgl t) / betatgl) • gerador E betatgl x := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.os_fixos_do_semigrupo` (proof elided · prova elidida)

> ★ Os fixos do semigrupo (taxa e tempo positivos) são os fixos da leitura.

```lean
theorem os_fixos_do_semigrupo (E : V →ₗ[ℝ] V) {betatgl t : ℝ} (hb : 0 < betatgl) (ht : 0 < t)
    (x : V) : T E betatgl t x = x ↔ E x = x := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.o_unico_inverso_e_o_relogio_ao_contrario` (proof elided · prova elidida)

> ★ O relógio ao contrário desfaz o passo, e é o único que o desfaz.

```lean
theorem o_unico_inverso_e_o_relogio_ao_contrario (E : V →ₗ[ℝ] V) (hE : ∀ x, E (E x) = E x)
    (betatgl t : ℝ) (S : V → V) (hS : ∀ x, S (T E betatgl t x) = x) (y : V) :
    S y = T E betatgl (-t) y := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.o_inverso_nao_e_contracao` (proof elided · prova elidida)

> ★ A IRREVERSIBILIDADE: o inverso amplia por `e^{betatgl·t} > 1` tudo o que a leitura anula.
>     `N` é qualquer medida homogênea (por exemplo uma norma).

```lean
theorem o_inverso_nao_e_contracao (E : V →ₗ[ℝ] V) {betatgl t : ℝ} (hb : 0 < betatgl)
    (ht : 0 < t) (N : V → ℝ) (hN : ∀ (c : ℝ) (x : V), N (c • x) = |c| * N x)
    (z : V) (hz : E z = 0) (hNz : 0 < N z) :
    N z < N (T E betatgl (-t) z) := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.o_passo_encolhe_o_que_a_leitura_anula` (proof elided · prova elidida)

> No sentido do relógio, o que a leitura anula encolhe.

```lean
theorem o_passo_encolhe_o_que_a_leitura_anula (E : V →ₗ[ℝ] V) {betatgl t : ℝ} (hb : 0 < betatgl)
    (ht : 0 < t) (N : V → ℝ) (hN : ∀ (c : ℝ) (x : V), N (c • x) = |c| * N x)
    (z : V) (hz : E z = 0) (hNz : 0 < N z) :
    N (T E betatgl t z) < N z := …
```

**def** `TGLExt.OTauEstrelaEAEscalaDaCunha.tauDoGerador`

> A constante de tempo do gerador impresso, em unidades do seu próprio parâmetro.

```lean
noncomputable def tauDoGerador (betatgl : ℝ) : ℝ := 1 / betatgl
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_constante_e_unica` (proof elided · prova elidida)

> ★ O resíduo vale `e⁻¹` exatamente na constante do gerador.

```lean
theorem a_constante_e_unica {betatgl : ℝ} (hb : 0 < betatgl) (t : ℝ) :
    residuo betatgl t = Real.exp (-1) ↔ t = tauDoGerador betatgl := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.o_passo_e_o_semigrupo` (proof elided · prova elidida)

> ★ O passo discreto é o mesmo semigrupo, com taxa `−ln(1 − betatgl)`.

```lean
theorem o_passo_e_o_semigrupo {betatgl : ℝ} (hb : betatgl < 1) (n : ℕ) :
    (1 - betatgl) ^ n = residuo (-(Real.log (1 - betatgl))) n := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_taxa_do_passo_cobre_a_do_gerador` (proof elided · prova elidida)

> A taxa do passo discreto cobre a do gerador.

```lean
theorem a_taxa_do_passo_cobre_a_do_gerador {betatgl : ℝ} (hb : betatgl < 1) :
    betatgl ≤ -(Real.log (1 - betatgl)) := …
```

**def** `TGLExt.OTauEstrelaEAEscalaDaCunha.boost`

> O impulso de rapidez `s` no plano `(t, x)`.

```lean
noncomputable def boost (s : ℝ) (p : ℝ × ℝ) : ℝ × ℝ :=
  (Real.cosh s * p.1 + Real.sinh s * p.2, Real.sinh s * p.1 + Real.cosh s * p.2)
```

**def** `TGLExt.OTauEstrelaEAEscalaDaCunha.linhaDeMundo`

> A linha de mundo de aceleração `a`, no parâmetro `τ`.

```lean
noncomputable def linhaDeMundo (a τ : ℝ) : ℝ × ℝ :=
  (Real.sinh (a * τ) / a, Real.cosh (a * τ) / a)
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_linha_de_mundo_e_a_orbita_do_impulso` (proof elided · prova elidida)

> ★ A linha de mundo é a órbita do impulso: rapidez `a·τ` aplicada a `(0, 1/a)`.

```lean
theorem a_linha_de_mundo_e_a_orbita_do_impulso (a τ : ℝ) :
    linhaDeMundo a τ = boost (a * τ) (0, 1 / a) := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_velocidade_e_unitaria` (proof elided · prova elidida)

> ★ O parâmetro `τ` é o tempo próprio: a velocidade é `(cosh, sinh)`, de norma de Minkowski 1.

```lean
theorem a_velocidade_e_unitaria {a : ℝ} (ha : a ≠ 0) (τ : ℝ) :
    HasDerivAt (fun y : ℝ => (linhaDeMundo a y).1) (Real.cosh (a * τ)) τ ∧
    HasDerivAt (fun y : ℝ => (linhaDeMundo a y).2) (Real.sinh (a * τ)) τ ∧
    Real.cosh (a * τ) ^ 2 - Real.sinh (a * τ) ^ 2 = 1 := …
```

**def** `TGLExt.OTauEstrelaEAEscalaDaCunha.escalaBW`

> Tempo próprio, na órbita de aceleração `a`, de uma unidade de tempo modular.

```lean
noncomputable def escalaBW (a : ℝ) : ℝ := 2 * π / a
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.escalaBW_pos` (proof elided · prova elidida)

```lean
theorem escalaBW_pos {a : ℝ} (ha : 0 < a) : 0 < escalaBW a := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.o_tempo_proprio_do_parametro_modular` (proof elided · prova elidida)

> ★ O impulso de rapidez `2πt` (o fluxo modular em `t`, pelo kernel) leva `(0, 1/a)` ao ponto
>     da linha de mundo de tempo próprio `t · escalaBW a`.

```lean
theorem o_tempo_proprio_do_parametro_modular {a : ℝ} (ha : a ≠ 0) (t : ℝ) :
    boost (2 * π * t) (0, 1 / a) = linhaDeMundo a (t * escalaBW a) := …
```

**def** `TGLExt.OTauEstrelaEAEscalaDaCunha.tauEstrela`

> τ★ em tempo próprio da cunha de aceleração `a`: a constante do gerador vezes a escala.

```lean
noncomputable def tauEstrela (betatgl a : ℝ) : ℝ := tauDoGerador betatgl * escalaBW a
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.tau_estrela_fecha_o_residuo` (proof elided · prova elidida)

> ★ Sob a leitura «o parâmetro do semigrupo é o parâmetro modular» (o tempo próprio `τ`
>     corresponde ao parâmetro `τ / escalaBW a`), o resíduo vale `e⁻¹` exatamente em `τ★`.

```lean
theorem tau_estrela_fecha_o_residuo {betatgl a : ℝ} (hb : 0 < betatgl) (ha : 0 < a) (τ : ℝ) :
    residuo betatgl (τ / escalaBW a) = Real.exp (-1) ↔ τ = tauEstrela betatgl a := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.o_invariante_de_tau_estrela` (proof elided · prova elidida)

> ★ O invariante: `τ★ · a = 2π / betatgl`.

```lean
theorem o_invariante_de_tau_estrela {betatgl a : ℝ} (hb : betatgl ≠ 0) (ha : a ≠ 0) :
    tauEstrela betatgl a * a = 2 * π / betatgl := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.tau_estrela_e_relativo_a_cunha` (proof elided · prova elidida)

> ★ τ★ é relativo à cunha: cunhas de acelerações distintas têm τ★ distintos.

```lean
theorem tau_estrela_e_relativo_a_cunha {betatgl a a' : ℝ} (hb : 0 < betatgl) (ha : 0 < a)
    (ha' : 0 < a') : tauEstrela betatgl a = tauEstrela betatgl a' ↔ a = a' := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_estrutura_modular_nao_fixa_o_segundo` (proof elided · prova elidida)

> ★ PAREDE: mudar a unidade de tempo por `c` muda τ★ por `c`.

```lean
theorem a_estrutura_modular_nao_fixa_o_segundo {betatgl a c : ℝ} (ha : a ≠ 0) (hc : c ≠ 0) :
    tauEstrela betatgl (a / c) = c * tauEstrela betatgl a := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.todo_tempo_e_o_tau_estrela_de_uma_cunha` (proof elided · prova elidida)

> ★ PAREDE: todo tempo positivo é o τ★ de alguma cunha.

```lean
theorem todo_tempo_e_o_tau_estrela_de_uma_cunha {betatgl : ℝ} (hb : 0 < betatgl) {D : ℝ}
    (hD : 0 < D) : ∃ a : ℝ, 0 < a ∧ tauEstrela betatgl a = D := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_lei_de_defasagem_na_escala_da_cunha` (proof elided · prova elidida)

> ★ A lei de defasagem na escala da cunha (só álgebra): se em unidades modulares a taxa é
>     `½·betatgl·τm·k²`, então em tempo próprio, com `ω = k / escalaBW a`, a taxa é
>     `½·betatgl·(τm · escalaBW a)·ω²`.

```lean
theorem a_lei_de_defasagem_na_escala_da_cunha {a : ℝ} (ha : a ≠ 0) (betatgl τm k : ℝ) :
    (1 / 2 * betatgl * τm * k ^ 2) / escalaBW a
      = 1 / 2 * betatgl * (τm * escalaBW a) * (k / escalaBW a) ^ 2 := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_escala_no_horizonte` (proof elided · prova elidida)

> A escala no horizonte (c = 1, gravidade de superfície `1/(4GM)`): `8πGM`.

```lean
theorem a_escala_no_horizonte {G M : ℝ} (hG : G ≠ 0) (hM : M ≠ 0) :
    escalaBW (1 / (4 * G * M)) = 8 * π * G * M := …
```

**def** `TGLExt.OTauEstrelaEAEscalaDaCunha.tauDeMaio`

> A lei de maio com a gravidade de superfície `κ`: `ln(1/betatgl) / (2κ)`.

```lean
noncomputable def tauDeMaio (betatgl κ : ℝ) : ℝ := Real.log (1 / betatgl) / (2 * κ)
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_lei_de_maio_no_horizonte` (proof elided · prova elidida)

> No horizonte a lei de maio é `2GM · ln(1/betatgl)`.

```lean
theorem a_lei_de_maio_no_horizonte {G M : ℝ} (hG : G ≠ 0) (hM : M ≠ 0) (betatgl : ℝ) :
    tauDeMaio betatgl (1 / (4 * G * M)) = 2 * G * M * Real.log (1 / betatgl) := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_lei_de_maio_e_o_desvio_ao_quadrado` (proof elided · prova elidida)

> ★ A lei de maio é o tempo em que `e^{−2κτ}` chega a `betatgl`.

```lean
theorem a_lei_de_maio_e_o_desvio_ao_quadrado {betatgl κ : ℝ} (hb : 0 < betatgl) (hk : 0 < κ)
    (τ : ℝ) : Real.exp (-(2 * κ * τ)) = betatgl ↔ τ = tauDeMaio betatgl κ := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_lei_de_maio_tem_a_escala_da_cunha` (proof elided · prova elidida)

> ★ A lei de maio tem a escala da cunha: um número puro vezes `escalaBW κ`.

```lean
theorem a_lei_de_maio_tem_a_escala_da_cunha {κ : ℝ} (hk : κ ≠ 0) (betatgl : ℝ) :
    tauDeMaio betatgl κ = Real.log (1 / betatgl) / (4 * π) * escalaBW κ := …
```

**theorem** `TGLExt.OTauEstrelaEAEscalaDaCunha.a_lei_de_maio_nao_e_a_constante_do_gerador` (proof elided · prova elidida)

> ★ PAREDE: a lei de maio não é a constante do gerador; fica estritamente abaixo dela em toda
>     cunha.

```lean
theorem a_lei_de_maio_nao_e_a_constante_do_gerador {betatgl κ : ℝ} (hb : 0 < betatgl)
    (hk : 0 < κ) : tauDeMaio betatgl κ < tauEstrela betatgl κ := …
```

### `TGLExt.OTauEstrelaNaCunha` · v418 · 3 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTauEstrelaNaCunha.lean)

> # τ★ na cunha: o fluxo modular lido em tempo próprio
>
> Liga a escala de `OTauEstrelaEAEscalaDaCunha` ao fluxo de Tomita da cunha do kernel
> (`OFluxoModularEOImpulso.fluxo_e_impulso`: o fluxo em `t` é o impulso de rapidez `2πt`).
>
> * `o_fluxo_modular_no_tempo_proprio`: no parâmetro modular `τ / escalaBW a`, o fluxo da cunha é o
>   impulso geométrico de rapidez `a·τ`, isto é, o avanço de `τ` de tempo próprio na órbita de
>   aceleração `a`.
> * `o_fluxo_modular_em_tau_estrela`: na constante do gerador, o fluxo é o impulso de rapidez
>   `a · τ★`.
>
> A identificação do parâmetro do semigrupo de Lindblad com o parâmetro modular continua HIPÓTESE DE
> LEITURA: aqui só se prova o que o parâmetro modular é em tempo próprio.
> Nada aqui move `AFronteira` ([OPEN]). Sem sorry, sem axiom.

**theorem** `TGLExt.OTauEstrelaNaCunha.escalaBW_ne_zero` (proof elided · prova elidida)

```lean
theorem escalaBW_ne_zero {a : ℝ} (ha : a ≠ 0) : escalaBW a ≠ 0 := …
```

**theorem** `TGLExt.OTauEstrelaNaCunha.o_fluxo_modular_no_tempo_proprio` (proof elided · prova elidida)

> ★ O fluxo modular da cunha, lido em tempo próprio da órbita de aceleração `a`.

```lean
theorem o_fluxo_modular_no_tempo_proprio (g : PoincareEl) {a : ℝ} (ha : a ≠ 0) (τ : ℝ) :
    fluxoDaCunha g (τ / escalaBW a)
      = F1Rede.BosonicFock.gamma ((impulso g (a * τ)).unitary) := …
```

**theorem** `TGLExt.OTauEstrelaNaCunha.o_fluxo_modular_em_tau_estrela` (proof elided · prova elidida)

> ★ Na constante do gerador, o fluxo modular é o impulso de rapidez `a · τ★`.

```lean
theorem o_fluxo_modular_em_tau_estrela (g : PoincareEl) {a : ℝ} (ha : a ≠ 0) (betatgl : ℝ) :
    fluxoDaCunha g (tauDoGerador betatgl)
      = F1Rede.BosonicFock.gamma ((impulso g (a * tauEstrela betatgl a)).unitary) := …
```

### `TGLExt.OTerceiroLadoNaoFecha` · v418 · 14 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTerceiroLadoNaoFecha.lean)

> # O terceiro lado não fecha na largura três
>
> A parede em forma de teorema. O tetraedro de carga ímpar (seis letras, dezesseis cláusulas
> de três lados) não tem Nome, e a sucessão de
> largura três, com a seta do `OFechoTruncado` no estado atual (só entre cláusula que afirma e
> cláusula que nega a letra, no último posto das duas), nunca inscreve a cláusula vazia.
>
> * `tetra_sem_nome`: `¬ satisfazivel (tetra true)`.
> * `cerca`: 55 cláusulas. `a_cerca_guarda_a_entrada`, `a_cerca_e_fechada` (toda seta de largura
>   ≤ 3 entre cláusulas da cerca está na cerca), `a_vazia_nao_esta_na_cerca`: por decisão no
>   núcleo, sem `native_decide`.
> * `a_sucessao_fica_na_cerca`: toda sucessão de largura três do tetraedro fica na cerca.
> * `★ o_terceiro_lado_nao_fecha_na_largura_tres`: não há Nome e, para todo `t`,
>   `[] ∉ sucK 3 6 t (tetra true)`.
> * `na_largura_tres_a_reciproca_falha`: a recíproca de `o_fecho_truncado_e_correto` é falsa
>   para `k = 3`.
>
> O que NÃO está aqui: cota inferior para larguras maiores ou para outra regra (a regra de paridade lê este mesmo exemplo numa passada); nada sobre toda máquina. `AFronteira` segue
> `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OTerceiroLadoNaoFecha.vertex`

> Um vértice: proíbe as quatro palavras de paridade errada.

```lean
def vertex (p : Bool) (i j k : ℕ) : Fm :=
  [[(i, true), (j, true), (k, p)], [(i, true), (j, false), (k, !p)],
   [(i, false), (j, true), (k, !p)], [(i, false), (j, false), (k, p)]]
```

**def** `TGLExt.OTerceiroLadoNaoFecha.tetra`

> O tetraedro: seis arestas (letras), quatro vértices (equações de paridade).

```lean
def tetra (p : Bool) : Fm :=
  vertex p 0 1 2 ++ vertex false 0 3 4 ++ vertex false 1 3 5 ++ vertex false 2 4 5
```

**def** `TGLExt.OTerceiroLadoNaoFecha.checkBit`

```lean
def checkBit (s : Bool) (x y z : Option Bool) : Bool :=
  let row := fun (a b c : Bool) =>
    ((x == some a) || ((y == some b) || ((z == some c) || false)))
  row true true s && (row true false (!s) && (row false true (!s) &&
    (row false false s && true)))
```

**theorem** `TGLExt.OTerceiroLadoNaoFecha.vertex_read` (proof elided · prova elidida)

```lean
theorem vertex_read (w : List Bool) (s : Bool) (i j k : ℕ) :
    verificaNaFita (vertex s i j k) w = checkBit s w[i]? w[j]? w[k]? := …
```

**theorem** `TGLExt.OTerceiroLadoNaoFecha.parity_bit` (proof elided · prova elidida)

```lean
theorem parity_bit : ∀ (s : Bool) (x y z : Option Bool), checkBit s x y z = true →
    ((x.getD false ^^ y.getD false) ^^ z.getD false) = s := …
```

**theorem** `TGLExt.OTerceiroLadoNaoFecha.incompatible` (proof elided · prova elidida)

```lean
theorem incompatible : ∀ a b c d e f : Bool,
    ((a ^^ b) ^^ c) = true → ((a ^^ d) ^^ e) = false →
    ((b ^^ d) ^^ f) = false → ((c ^^ e) ^^ f) = false → False := …
```

**theorem** `TGLExt.OTerceiroLadoNaoFecha.tetra_sem_nome` (proof elided · prova elidida)

> O tetraedro de carga ímpar não tem Nome.

```lean
theorem tetra_sem_nome : ¬ satisfazivel (tetra true) := …
```

**def** `TGLExt.OTerceiroLadoNaoFecha.cerca`

> A cerca: a entrada e as 39 setas de largura ≤ 3 que a sucessão chega a inscrever.

```lean
def cerca : Fm := …
```

**theorem** `TGLExt.OTerceiroLadoNaoFecha.a_cerca_guarda_a_entrada` (proof elided · prova elidida)

```lean
theorem a_cerca_guarda_a_entrada : ∀ C ∈ tetra true, C ∈ cerca := …
```

**theorem** `TGLExt.OTerceiroLadoNaoFecha.a_cerca_e_fechada` (proof elided · prova elidida)

```lean
theorem a_cerca_e_fechada :
    ∀ E ∈ (resolventes 6 cerca).filter (fun C => decide (C.length ≤ 3)), E ∈ cerca := …
```

**theorem** `TGLExt.OTerceiroLadoNaoFecha.a_vazia_nao_esta_na_cerca` (proof elided · prova elidida)

```lean
theorem a_vazia_nao_esta_na_cerca : ([] : Cl) ∉ cerca := …
```

**theorem** `TGLExt.OTerceiroLadoNaoFecha.a_sucessao_fica_na_cerca` (proof elided · prova elidida)

> Toda sucessão de largura três do tetraedro fica na cerca.

```lean
theorem a_sucessao_fica_na_cerca : ∀ t : ℕ, ∀ E ∈ sucK 3 6 t (tetra true), E ∈ cerca
  | 0 => a_cerca_guarda_a_entrada
  | t + 1 => by
      intro E hE
      have ih := …
```

**theorem** `TGLExt.OTerceiroLadoNaoFecha.o_terceiro_lado_nao_fecha_na_largura_tres` (proof elided · prova elidida)

> ★ O terceiro lado não fecha na largura três.

```lean
theorem o_terceiro_lado_nao_fecha_na_largura_tres :
    ¬ satisfazivel (tetra true) ∧ ∀ t : ℕ, ([] : Cl) ∉ sucK 3 6 t (tetra true) := …
```

**theorem** `TGLExt.OTerceiroLadoNaoFecha.na_largura_tres_a_reciproca_falha` (proof elided · prova elidida)

> A recíproca de `o_fecho_truncado_e_correto` é falsa na largura três.

```lean
theorem na_largura_tres_a_reciproca_falha :
    ¬ ∀ (n : ℕ) (f : Fm), ¬ satisfazivel f → ∃ t : ℕ, ([] : Cl) ∈ sucK 3 n t f := …
```

### `TGLExt.OTetoDoCorte` · v418 · 42 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OTetoDoCorte.lean)

> # O teto do corte: o relógio limitado pela largura
>
> Leitura [ONTO]: O prazo é o entrelaçamento (nós).
>
> O kernel selado tem o piso (`IALD.CorrelacoesDistintas.fixed_order_width`: quem lê uma
> metade e depois a outra carrega ao menos `2^n` estados quando `n` pares atravessam o corte).
> Este módulo tipa o teto, para toda fórmula, com as letras lidas na ordem em que estão.
>
> * `res f u`: a fórmula que resta depois de lida a palavra `u`.
> * `camada f k`: os restos distintos depois de `k` letras, com todos os restos que já trazem
>   a cláusula vazia reunidos num só. Cada camada sai da anterior (`passo`), sem enumerar
>   palavras.
> * `★ o_leitor_por_camadas_le_o_sentido`: numa fórmula sobre as `n` primeiras variáveis, o
>   bit «a fórmula vazia está na camada `n`» é `decideSAT f`.
> * `largura f k`: quantas das `k` letras já lidas ainda aparecem em alguma cláusula que traz
>   letra por ler. É o que atravessa o corte `k`.
> * `★ a_camada_cabe_no_corte`: a camada `k` tem no máximo `1 + 2^(largura f k)` restos.
> * `relogio f n`: a soma dos tamanhos das camadas de `0` a `n`.
> * `★ o_relogio_cabe_na_largura`: se a largura de todo corte é no máximo `w`, o relógio é no
>   máximo `(n + 1) · (1 + 2^w)`.
> * `a_largura_nao_passa_do_corte`: `largura f k ≤ k`.
>
> O que NÃO está aqui: cota para a largura. O teorema dá prazo polinomial quando a largura de
> todo corte é logarítmica em `n`; nada aqui prova que toda fórmula tenha uma ordem de leitura
> assim. O relógio conta restos, não passos de fita; `camada` não é uma `Turing.FinTM2`.
> `AFronteira` segue `[OPEN]`; sem sorry, sem axiom.

**def** `TGLExt.OTetoDoCorte.res`

> A fórmula que resta depois de lida a palavra `u`.

```lean
def res : Fm → List Bool → Fm
  | g, [] => g
  | g, b :: u => res (fixa b g) u
```

**theorem** `TGLExt.OTetoDoCorte.res_append`

```lean
theorem res_append : ∀ (u v : List Bool) (g : Fm), res g (u ++ v) = res (res g u) v
  | [], _, _ => rfl
  | b :: t, v, g => res_append t v (fixa b g)
```

**theorem** `TGLExt.OTetoDoCorte.res_um` (proof elided · prova elidida)

```lean
theorem res_um (g : Fm) (u : List Bool) (b : Bool) : res g (u ++ [b]) = fixa b (res g u) := …
```

**theorem** `TGLExt.OTetoDoCorte.ver_res`

```lean
theorem ver_res : ∀ (u : List Bool) (g : Fm), verificaNaFita g u = verificaNaFita (res g u) []
  | [], _ => rfl
  | b :: t, g => (formula_fixada b t g).trans (ver_res t (fixa b g))
```

**def** `TGLExt.OTetoDoCorte.Pk`

> A cláusula traz alguma letra de posto `k` ou maior.

```lean
def Pk (k : ℕ) (C : List (ℕ × Bool)) : Bool := C.any fun p => decide (k ≤ p.1)
```

**def** `TGLExt.OTetoDoCorte.vivo`

> As cláusulas que ainda trazem letra por ler depois de `k` letras.

```lean
def vivo (k : ℕ) (g : Fm) : Fm := g.filter (Pk k)
```

**def** `TGLExt.OTetoDoCorte.oc`

> A letra `i` aparece em `h`.

```lean
def oc (h : Fm) (i : ℕ) : Bool := h.any fun C => C.any fun p => p.1 == i
```

**theorem** `TGLExt.OTetoDoCorte.Pk_fixaC` (proof elided · prova elidida)

```lean
theorem Pk_fixaC (k : ℕ) : ∀ C : List (ℕ × Bool), Pk (k + 1) C = Pk k (fixaC C)
  | [] => rfl
  | (0, s) :: C => by
      have ih := …
```

**theorem** `TGLExt.OTetoDoCorte.fixa_vivo` (proof elided · prova elidida)

```lean
theorem fixa_vivo (b : Bool) (k : ℕ) : ∀ g : Fm, fixa b (vivo (k + 1) g) = vivo k (fixa b g)
  | [] => rfl
  | C :: g => by
      have ih := …
```

**theorem** `TGLExt.OTetoDoCorte.res_vivo` (proof elided · prova elidida)

```lean
theorem res_vivo : ∀ (u : List Bool) (k : ℕ) (g : Fm),
    res (vivo (k + u.length) g) u = vivo k (res g u)
  | [], _, _ => rfl
  | b :: t, k, g => by
      have e : vivo (k + (b :: t).length) g = vivo (k + t.length + 1) g := …
```

**theorem** `TGLExt.OTetoDoCorte.vivo_zero` (proof elided · prova elidida)

```lean
theorem vivo_zero (X : Fm) (h : ¬ temVazia X = true) : vivo 0 X = X := …
```

**theorem** `TGLExt.OTetoDoCorte.fixa_sem_toque` (proof elided · prova elidida)

```lean
theorem fixa_sem_toque (b : Bool) : ∀ h : Fm, (∀ C ∈ h, tocaC C = false) → fixa b h = h.map fixaC
  | [], _ => rfl
  | C :: h, hn => by
      have ih := …
```

**theorem** `TGLExt.OTetoDoCorte.mem_fixaC` (proof elided · prova elidida)

```lean
theorem mem_fixaC : ∀ (C : List (ℕ × Bool)) (q : ℕ × Bool), q ∈ fixaC C → (q.1 + 1, q.2) ∈ C
  | [], q, h => by simp [fixaC] at h
  | (0, _) :: C, q, h => List.mem_cons_of_mem _ (mem_fixaC C q h)
  | (j + 1, s) :: C, q, h => by
      have h' : q ∈ (j, s) :: fixaC C := …
```

**theorem** `TGLExt.OTetoDoCorte.oc_fixa` (proof elided · prova elidida)

```lean
theorem oc_fixa (c : Bool) (h : Fm) (i : ℕ) (hi : oc (fixa c h) i = true) :
    oc h (i + 1) = true := …
```

**theorem** `TGLExt.OTetoDoCorte.res_congr` (proof elided · prova elidida)

> Duas palavras que concordam nas letras que aparecem deixam o mesmo resto.

```lean
theorem res_congr : ∀ (u u' : List Bool) (h : Fm), u.length = u'.length →
    (∀ i, oc h i = true → u[i]? = u'[i]?) → res h u = res h u'
  | [], [], _, _, _ => rfl
  | [], _ :: _, _, hl, _ => by simp at hl
  | _ :: _, [], _, hl, _ => by simp at hl
  | b :: t, b' :: t', h, hl, hag => by
      have hl' : t.length = t'.length := …
```

**def** `TGLExt.OTetoDoCorte.mascara`

> A palavra com as letras fora da máscara apagadas.

```lean
def mascara : (ℕ → Bool) → List Bool → List Bool
  | _, [] => []
  | M, b :: t => (M 0 && b) :: mascara (fun i => M (i + 1)) t
```

**theorem** `TGLExt.OTetoDoCorte.mascara_length`

```lean
theorem mascara_length : ∀ (u : List Bool) (M : ℕ → Bool), (mascara M u).length = u.length
  | [], _ => rfl
  | b :: t, M => by
      show ((M 0 && b) :: mascara (fun i => M (i + 1)) t).length = (b :: t).length
      rw [List.length_cons, List.length_cons, mascara_length t]
```

**theorem** `TGLExt.OTetoDoCorte.mask_get` (proof elided · prova elidida)

```lean
theorem mask_get : ∀ (u : List Bool) (M : ℕ → Bool) (i : ℕ), M i = true →
    (mascara M u)[i]? = u[i]?
  | [], _, _, _ => rfl
  | b :: t, M, 0, h => by simp [mascara, h]
  | b :: t, M, i + 1, h => by
      have ih := …
```

**def** `TGLExt.OTetoDoCorte.conta`

> Quantas das `k` primeiras letras estão na máscara.

```lean
def conta : (ℕ → Bool) → ℕ → ℕ
  | _, 0 => 0
  | M, k + 1 => (bif M 0 then 1 else 0) + conta (fun i => M (i + 1)) k
```

**def** `TGLExt.OTetoDoCorte.mascaradas`

> As palavras de `k` letras já apagadas fora da máscara.

```lean
def mascaradas : (ℕ → Bool) → ℕ → List (List Bool)
  | _, 0 => [[]]
  | M, k + 1 =>
      bif M 0 then
        (mascaradas (fun i => M (i + 1)) k).map (List.cons true) ++
          (mascaradas (fun i => M (i + 1)) k).map (List.cons false)
      else (mascaradas (fun i => M (i + 1)) k).map (List.cons false)
```

**theorem** `TGLExt.OTetoDoCorte.mascaradas_length` (proof elided · prova elidida)

```lean
theorem mascaradas_length : ∀ (k : ℕ) (M : ℕ → Bool), (mascaradas M k).length = 2 ^ conta M k
  | 0, _ => rfl
  | k + 1, M => by
      have ih := …
```

**theorem** `TGLExt.OTetoDoCorte.conta_le` (proof elided · prova elidida)

```lean
theorem conta_le : ∀ (k : ℕ) (M : ℕ → Bool), conta M k ≤ k
  | 0, _ => Nat.le_refl 0
  | k + 1, M => by
      have ih := …
```

**theorem** `TGLExt.OTetoDoCorte.mem_mascaradas` (proof elided · prova elidida)

```lean
theorem mem_mascaradas : ∀ (u : List Bool) (M : ℕ → Bool) (k : ℕ), u.length = k →
    mascara M u ∈ mascaradas M k
  | [], M, k, h => by
      rw [← h]
      show ([] : List Bool) ∈ [[]]
      exact List.mem_singleton.mpr rfl
  | b :: t, M, k, h => by
      cases k with
      | zero => simp at h
      | succ k =>
          have ht : t.length = k := …
```

**def** `TGLExt.OTetoDoCorte.viva`

> As letras lidas que ainda aparecem em cláusula com letra por ler.

```lean
def viva (k : ℕ) (f : Fm) : ℕ → Bool := fun i => oc (vivo k f) i
```

**def** `TGLExt.OTetoDoCorte.largura`

> A largura do corte `k`: quantas das `k` letras lidas ainda atravessam.

```lean
def largura (f : Fm) (k : ℕ) : ℕ := conta (viva k f) k
```

**theorem** `TGLExt.OTetoDoCorte.a_largura_nao_passa_do_corte` (proof elided · prova elidida)

```lean
theorem a_largura_nao_passa_do_corte (f : Fm) (k : ℕ) : largura f k ≤ k := …
```

**theorem** `TGLExt.OTetoDoCorte.residuo_vivo` (proof elided · prova elidida)

> Sem cláusula vazia, o resto depende só das letras que atravessam o corte.

```lean
theorem residuo_vivo (f : Fm) (k : ℕ) (u : List Bool) (hk : u.length = k)
    (hv : ¬ temVazia (res f u) = true) :
    res f u = res (vivo k f) (mascara (viva k f) u) := …
```

**def** `TGLExt.OTetoDoCorte.norm`

> Todo resto que já traz a cláusula vazia é o mesmo resto morto.

```lean
def norm (g : Fm) : Fm := if temVazia g = true then [[]] else g
```

**theorem** `TGLExt.OTetoDoCorte.norm_vazio` (proof elided · prova elidida)

```lean
theorem norm_vazio : norm ([] : Fm) = [] := …
```

**theorem** `TGLExt.OTetoDoCorte.norm_eq_nil` (proof elided · prova elidida)

```lean
theorem norm_eq_nil (g : Fm) (hn : norm g = []) : g = [] := …
```

**theorem** `TGLExt.OTetoDoCorte.vazia_fica` (proof elided · prova elidida)

```lean
theorem vazia_fica (b : Bool) : ∀ g : Fm, ([] : List (ℕ × Bool)) ∈ g → ([] : List (ℕ × Bool)) ∈ fixa b g
  | [], h => by simp at h
  | C :: g, h => by
      rcases List.mem_cons.mp h with h1 | h1
      · have e : fixa b (([] : List (ℕ × Bool)) :: g) = [] :: fixa b g := …
```

**theorem** `TGLExt.OTetoDoCorte.normN` (proof elided · prova elidida)

```lean
theorem normN (b : Bool) (g : Fm) : norm (fixa b (norm g)) = norm (fixa b g) := …
```

**def** `TGLExt.OTetoDoCorte.passo`

> De uma camada à seguinte: cada resto lê a próxima letra dos dois jeitos.

```lean
def passo (L : List Fm) : List Fm :=
  (L.flatMap fun g => [norm (fixa true g), norm (fixa false g)]).dedup
```

**def** `TGLExt.OTetoDoCorte.camada`

> Os restos distintos depois de `k` letras.

```lean
def camada (f : Fm) : ℕ → List Fm
  | 0 => [norm f]
  | k + 1 => passo (camada f k)
```

**theorem** `TGLExt.OTetoDoCorte.mem_camada` (proof elided · prova elidida)

```lean
theorem mem_camada (f : Fm) : ∀ (k : ℕ) (g : Fm), g ∈ camada f k →
    ∃ u : List Bool, u.length = k ∧ g = norm (res f u)
  | 0, g, h => by
      have h' : g ∈ [norm f] := …
```

**theorem** `TGLExt.OTetoDoCorte.camada_mem` (proof elided · prova elidida)

```lean
theorem camada_mem (f : Fm) (u : List Bool) : norm (res f u) ∈ camada f u.length := …
```

**theorem** `TGLExt.OTetoDoCorte.tem_nome_sse_camada` (proof elided · prova elidida)

> A fórmula tem Nome se e somente se a fórmula vazia está na camada `n`.

```lean
theorem tem_nome_sse_camada (f : Fm) (n : ℕ) (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    satisfazivel f ↔ ([] : Fm) ∈ camada f n := …
```

**theorem** `TGLExt.OTetoDoCorte.o_leitor_por_camadas_le_o_sentido` (proof elided · prova elidida)

> ★ O leitor por camadas lê o sentido.

```lean
theorem o_leitor_por_camadas_le_o_sentido (f : Fm) (n : ℕ)
    (hlim : ∀ C ∈ f, ∀ p ∈ C, p.1 < n) :
    decideSAT f = decide (([] : Fm) ∈ camada f n) := …
```

**theorem** `TGLExt.OTetoDoCorte.camada_nodup`

```lean
theorem camada_nodup (f : Fm) : ∀ k : ℕ, (camada f k).Nodup
  | 0 => by
      show [norm f].Nodup
      exact List.nodup_singleton _
  | k + 1 => by
      show ((camada f k).flatMap fun g0 =>
          [norm (fixa true g0), norm (fixa false g0)]).dedup.Nodup
      exact List.nodup_dedup _
```

**theorem** `TGLExt.OTetoDoCorte.a_camada_cabe_no_corte` (proof elided · prova elidida)

> ★ A camada cabe no corte: no máximo `1 + 2^largura` restos.

```lean
theorem a_camada_cabe_no_corte (f : Fm) (k : ℕ) :
    (camada f k).length ≤ 1 + 2 ^ largura f k := …
```

**def** `TGLExt.OTetoDoCorte.relogio`

> O relógio do leitor por camadas: a soma dos tamanhos das camadas de `0` a `n`.

```lean
def relogio (f : Fm) : ℕ → ℕ
  | 0 => (camada f 0).length
  | n + 1 => relogio f n + (camada f (n + 1)).length
```

**theorem** `TGLExt.OTetoDoCorte.o_relogio_cabe_na_largura` (proof elided · prova elidida)

> ★ O relógio cabe na largura: se todo corte tem largura no máximo `w`, o relógio é no
> máximo `(n + 1) · (1 + 2^w)`.

```lean
theorem o_relogio_cabe_na_largura (f : Fm) (w : ℕ) :
    ∀ n : ℕ, (∀ k, k ≤ n → largura f k ≤ w) → relogio f n ≤ (n + 1) * (1 + 2 ^ w)
  | 0, h => by
      have a := …
```

