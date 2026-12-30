<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 202 of 224 · parte 202 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_201.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_203.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OCoeficienteNoUniversoDeEinstein` · v421 · 48 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCoeficienteNoUniversoDeEinstein.lean)

> # O coeficiente de Einstein–Hilbert no universo de Einstein, e o corte
> Sobre `OCoeficienteDeEinsteinHilbert`. Na variedade curva de dimensão 4 dada pelo universo estático de Einstein
> (euclidiano) S³ × S¹, o calor do Dirac, definido pelo espectro, tem a expansão a₀/t² + a₂/t + O(1), em teorema, pela
> soma de Poisson (sem núcleo do calor, sem variedade). Sobre o corte: em todo espectro finito a ação espectral só vê
> D/Λ, e nenhuma regra que leia a ação recupera o corte; mudar a escala de D alcança, no mesmo corte, todo valor do
> sinal do coeficiente de Λ².
>
> ## O que este módulo prova (sem sorry, sem axiom)
>
> **O círculo (comprimento 2π, Dirac −i d/dθ, autovalores n ∈ ℤ).** θ₁(t) = Σₙ e^{−tn²}, peso G(t) = Σₙ n² e^{−tn²}.
>
> 1. ★ `a_soma_de_poisson`: θ₁(t) = √(π/t)·θ₁(π²/t) (Mathlib, `Real.tsum_exp_neg_mul_int_sq`).
> 2. ★ `a_derivada_do_calor`: θ₁′(t) = −G(t) (derivada termo a termo, cota somável).
> 3. ★★ `a_derivada_da_soma_de_poisson`: θ₁(t)/(2√t) − √t·G(t) = √π·G(π²/t)·π²/t² (derivar a identidade de Poisson;
>    a unicidade da derivada faz o resto).
>
> **A esfera S³ (raio 1).** O Dirac de S³ tem autovalores ±(j + 3/2), multiplicidade (j + 1)(j + 2) [KNOWN: Trautman
> 1995; Bär 1996; Camporesi–Higuchi 1996]. Aqui: λ = k + ½ (k ∈ ℤ) com multiplicidade λ² − ¼ (`o_espectro_de_s3`: é o
> mesmo espectro, ±½ com multiplicidade 0).
>
> 4. ★★ `o_calor_de_s3_pelo_circulo`: Σ_{λ ∈ ℤ+½} (λ² − ¼) e^{−tλ²} = (G(t/4) − θ₁(t/4))/4 − (G(t) − θ₁(t)/4)
>    (os meios inteiros são os ímpares de ½ℤ: separação par/ímpar em ℤ).
>
> **O universo de Einstein S³ × S¹.** D = D_{S³} ⊗ σ₁ + (−i∂_θ) ⊗ σ₂ no fibrado de spin de posto 4 = 2·2; D² = D_{S³}² +
> (−∂²_θ), e o calor é θ(t) = 2·θ_{S³}(t)·θ₁(t) (`o_calor_do_universo_e_a_soma_dupla`: é a soma sobre o espectro
> conjunto λ² + n²).
>
> 5. ★★ `a_formula_dual`: θ(t) = (π/t)(1/t − ½)·(2B − A)·A + (2π³/t³)·A·(G(π²/t) − 8G(4π²/t)), com A = θ₁(π²/t),
>    B = θ₁(4π²/t). Exata, para todo t > 0.
> 6. ★★★ `o_calor_do_universo_de_einstein`: θ tem a expansão a₀ = π, a₂ = −π/2. Para este calor, `TemExpansao` é teorema.
>    (`o_coeficiente_e_o_de_gilkey`: é o valor de Gilkey, a₀ = 4·Vol/(4π)², a₂ = −(1/(48π²))∫R√g, Vol = 4π³, R = 6.)
> 7. ★★★ `o_coeficiente_no_universo_com_o_par`: o produto com o triplo do par em H4 tem a expansão
>    (4π, −2π(1 + (h₀ − h₁)²)), sem hipótese. `o_sinal_e_fixado`: o coeficiente de t⁻¹,
>    a parte de curvatura −2π mais o termo de massa −2π(h₀ − h₁)², é negativo para todo h. Leitura física: o sinal da
>    parte de curvatura é o de −(1/16πG)∫R√g com G > 0.
>
> **Parede geral: o corte não é fixado.**
>
> 8. ★★ `a_acao_espectral_so_ve_a_razao`: para todo espectro finito, toda f e todo s ≠ 0,
>    Tr f(sD/(sΛ)) = Tr f(D/Λ). `o_corte_do_calor_so_ve_a_razao`: o mesmo no corte do calor, para todo θ.
> 9. ★★ `nenhuma_regra_le_o_corte_na_acao`: para toda regra R que leia a ação espectral (f ↦ Tr f(D/Λ)) e devolva um
>    corte, e todo triplo finito, R erra em (D, Λ) ou em (2D, 2Λ). O corte não se lê da ação.
> 10. ★★ `o_calor_escalado`: D ↦ sD leva a expansão (a₀, a …

**def** `TGLExt.OCoeficienteNoUniversoDeEinstein.termo`

> O termo do calor do círculo de comprimento 2π: e^{−t n²} (o Dirac −i d/dθ tem autovalores n ∈ ℤ).

```lean
noncomputable def termo (t : ℝ) (n : ℤ) : ℝ := Real.exp (-(t * (n : ℝ) ^ 2))
```

**def** `TGLExt.OCoeficienteNoUniversoDeEinstein.termoPeso`

> O termo com o peso n²: n² e^{−t n²}.

```lean
noncomputable def termoPeso (t : ℝ) (n : ℤ) : ℝ := (n : ℝ) ^ 2 * termo t n
```

**def** `TGLExt.OCoeficienteNoUniversoDeEinstein.calorDoCirculo`

> O calor do círculo: θ₁(t) = Σₙ e^{−t n²}.

```lean
noncomputable def calorDoCirculo (t : ℝ) : ℝ := ∑' n : ℤ, termo t n
```

**def** `TGLExt.OCoeficienteNoUniversoDeEinstein.pesoDoCirculo`

> O peso do círculo: G(t) = Σₙ n² e^{−t n²} = −θ₁′(t).

```lean
noncomputable def pesoDoCirculo (t : ℝ) : ℝ := ∑' n : ℤ, termoPeso t n
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.termo_pos` (proof elided · prova elidida)

```lean
theorem termo_pos (t : ℝ) (n : ℤ) : 0 < termo t n := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.termoPeso_nonneg` (proof elided · prova elidida)

```lean
theorem termoPeso_nonneg (t : ℝ) (n : ℤ) : 0 ≤ termoPeso t n := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.termo_zero` (proof elided · prova elidida)

```lean
theorem termo_zero (t : ℝ) : termo t 0 = 1 := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.um_le_quadrado` (proof elided · prova elidida)

> Um inteiro não nulo tem quadrado ≥ 1.

```lean
theorem um_le_quadrado {n : ℤ} (hn : n ≠ 0) : (1 : ℝ) ≤ (n : ℝ) ^ 2 := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.pow_mul_exp_neg_le` (proof elided · prova elidida)

> xᵏ e^{−x} ≤ k! para x ≥ 0.

```lean
theorem pow_mul_exp_neg_le (k : ℕ) {x : ℝ} (hx : 0 ≤ x) : x ^ k * Real.exp (-x) ≤ k.factorial := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.exp_neg_div_le` (proof elided · prova elidida)

> e^{−c/t} / tᵏ ≤ k!/cᵏ para c, t > 0.

```lean
theorem exp_neg_div_le (k : ℕ) {c t : ℝ} (hc : 0 < c) (ht : 0 < t) :
    Real.exp (-(c / t)) / t ^ k ≤ k.factorial / c ^ k := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.somavel_peso` (proof elided · prova elidida)

> O peso é somável para c > 0: n² e^{−cn²} ≤ (2/c²)·(1/n²).

```lean
theorem somavel_peso {c : ℝ} (hc : 0 < c) : Summable (termoPeso c) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.somavel_termo` (proof elided · prova elidida)

> O calor do círculo é somável para c > 0.

```lean
theorem somavel_termo {c : ℝ} (hc : 0 < c) : Summable (termo c) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.a_soma_de_poisson` (proof elided · prova elidida)

> ★ A SOMA DE POISSON: θ₁(t) = √(π/t)·θ₁(π²/t).

```lean
theorem a_soma_de_poisson {t : ℝ} (ht : 0 < t) :
    calorDoCirculo t = Real.sqrt (Real.pi / t) * calorDoCirculo (Real.pi ^ 2 / t) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.a_derivada_do_calor` (proof elided · prova elidida)

> ★ A DERIVADA DO CALOR: θ₁′(t) = −G(t), termo a termo, com a cota somável n² e^{−(t/2)n²} em (t/2, ∞).

```lean
theorem a_derivada_do_calor {t : ℝ} (ht : 0 < t) : HasDerivAt calorDoCirculo (-pesoDoCirculo t) t := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.a_derivada_da_soma_de_poisson` (proof elided · prova elidida)

> ★★ A DERIVADA DA SOMA DE POISSON: θ₁(t)/(2√t) − √t·G(t) = √π·G(π²/t)·π²/t². Sai de derivar
>     √t·θ₁(t) = √π·θ₁(π²/t) dos dois lados.

```lean
theorem a_derivada_da_soma_de_poisson {t : ℝ} (ht : 0 < t) :
    calorDoCirculo t / (2 * Real.sqrt t) - Real.sqrt t * pesoDoCirculo t
      = Real.sqrt Real.pi * (pesoDoCirculo (Real.pi ^ 2 / t) * (Real.pi ^ 2 / t ^ 2)) := …
```

**def** `TGLExt.OCoeficienteNoUniversoDeEinstein.termoS3`

> O termo do Dirac de S³ (raio 1): autovalor λ = k + ½, multiplicidade λ² − ¼, peso e^{−tλ²}.

```lean
noncomputable def termoS3 (t : ℝ) (k : ℤ) : ℝ :=
  (((k : ℝ) + 1 / 2) ^ 2 - 1 / 4) * Real.exp (-(t * ((k : ℝ) + 1 / 2) ^ 2))
```

**def** `TGLExt.OCoeficienteNoUniversoDeEinstein.calorDeS3`

> O calor do Dirac de S³: θ_{S³}(t) = Tr e^{−tD²} = Σ_{λ ∈ ℤ+½} (λ² − ¼) e^{−tλ²}.

```lean
noncomputable def calorDeS3 (t : ℝ) : ℝ := ∑' k : ℤ, termoS3 t k
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_espectro_de_s3` (proof elided · prova elidida)

> ★ O ESPECTRO DE S³: os termos são os autovalores ±(j + 3/2) com multiplicidade (j + 1)(j + 2), e ±½ com
>     multiplicidade 0.

```lean
theorem o_espectro_de_s3 (t : ℝ) (j : ℕ) :
    termoS3 t ((j : ℤ) + 1) = ((j : ℝ) + 1) * ((j : ℝ) + 2) * Real.exp (-(t * ((j : ℝ) + 3 / 2) ^ 2))
    ∧ termoS3 t (-((j : ℤ) + 2)) = ((j : ℝ) + 1) * ((j : ℝ) + 2) * Real.exp (-(t * ((j : ℝ) + 3 / 2) ^ 2))
    ∧ termoS3 t 0 = 0 ∧ termoS3 t (-1) = 0 := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.termoS3_nonneg` (proof elided · prova elidida)

> A multiplicidade é não negativa: (k + ½)² − ¼ = k(k + 1) ≥ 0 em ℤ.

```lean
theorem termoS3_nonneg (t : ℝ) (k : ℤ) : 0 ≤ termoS3 t k := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.hasSum_int_par_impar` (proof elided · prova elidida)

> Separação par/ímpar de uma soma em ℤ.

```lean
theorem hasSum_int_par_impar {f : ℤ → ℝ} {a b : ℝ} (he : HasSum (fun k : ℤ => f (2 * k)) a)
    (ho : HasSum (fun k : ℤ => f (2 * k + 1)) b) : HasSum f (a + b) := …
```

**def** `TGLExt.OCoeficienteNoUniversoDeEinstein.termoMeio`

> A função de ½ℤ que dá o termo do círculo em t/4: m ↦ ((m/2)² − ¼) e^{−t(m/2)²}.

```lean
noncomputable def termoMeio (t : ℝ) (m : ℤ) : ℝ := (termoPeso (t / 4) m - termo (t / 4) m) / 4
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.somavel_termoMeio` (proof elided · prova elidida)

```lean
theorem somavel_termoMeio {t : ℝ} (ht : 0 < t) : HasSum (termoMeio t)
    ((pesoDoCirculo (t / 4) - calorDoCirculo (t / 4)) / 4) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.termoMeio_impar` (proof elided · prova elidida)

```lean
theorem termoMeio_impar (t : ℝ) (k : ℤ) : termoMeio t (2 * k + 1) = termoS3 t k := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.termoMeio_par` (proof elided · prova elidida)

```lean
theorem termoMeio_par (t : ℝ) (k : ℤ) : termoMeio t (2 * k) = termoPeso t k - termo t k / 4 := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.hasSum_S3` (proof elided · prova elidida)

> O calor de S³ é somável.

```lean
theorem hasSum_S3 {t : ℝ} (ht : 0 < t) : HasSum (termoS3 t) (calorDeS3 t) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_calor_de_s3_pelo_circulo` (proof elided · prova elidida)

> ★★ O CALOR DE S³ PELO CÍRCULO: θ_{S³}(t) = (G(t/4) − θ₁(t/4))/4 − (G(t) − θ₁(t)/4).

```lean
theorem o_calor_de_s3_pelo_circulo {t : ℝ} (ht : 0 < t) :
    calorDeS3 t = (pesoDoCirculo (t / 4) - calorDoCirculo (t / 4)) / 4
      - (pesoDoCirculo t - calorDoCirculo t / 4) := …
```

**def** `TGLExt.OCoeficienteNoUniversoDeEinstein.calorDoUniversoDeEinstein`

> O calor do Dirac do universo estático de Einstein (euclidiano) S³ × S¹ (raio 1, círculo 2π): posto 4 = 2·2,
>     D² = D_{S³}² + (−∂²_θ), θ(t) = 2·θ_{S³}(t)·θ₁(t).

```lean
noncomputable def calorDoUniversoDeEinstein (t : ℝ) : ℝ := 2 * calorDeS3 t * calorDoCirculo t
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_calor_do_universo_e_a_soma_dupla` (proof elided · prova elidida)

> ★ O CALOR DO UNIVERSO É A SOMA DUPLA: θ(t) = Σ_{(k, n)} 2(λ² − ¼) e^{−t(λ² + n²)}, λ = k + ½ (o espectro
>     conjunto de D²).

```lean
theorem o_calor_do_universo_e_a_soma_dupla {t : ℝ} (ht : 0 < t) :
    calorDoUniversoDeEinstein t = ∑' z : ℤ × ℤ, 2 * termoS3 t z.1 * termo t z.2 := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.a_formula_dual` (proof elided · prova elidida)

> ★★ A FÓRMULA DUAL (exata, todo t > 0): com A = θ₁(π²/t), B = θ₁(4π²/t),
>     θ(t) = (π/t)(1/t − ½)(2B − A)A + (2π³/t³)·A·(G(π²/t) − 8G(4π²/t)).

```lean
theorem a_formula_dual {t : ℝ} (ht : 0 < t) :
    calorDoUniversoDeEinstein t
      = Real.pi / t * (1 / t - 1 / 2)
          * ((2 * calorDoCirculo (4 * Real.pi ^ 2 / t) - calorDoCirculo (Real.pi ^ 2 / t))
            * calorDoCirculo (Real.pi ^ 2 / t))
        + 2 * Real.pi ^ 3 / t ^ 3 * calorDoCirculo (Real.pi ^ 2 / t)
          * (pesoDoCirculo (Real.pi ^ 2 / t) - 8 * pesoDoCirculo (4 * Real.pi ^ 2 / t)) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.um_le_calor` (proof elided · prova elidida)

```lean
theorem um_le_calor {s : ℝ} (hs : 0 < s) : 1 ≤ calorDoCirculo s := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.peso_nonneg` (proof elided · prova elidida)

```lean
theorem peso_nonneg (s : ℝ) : 0 ≤ pesoDoCirculo s := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.termo_acima` (proof elided · prova elidida)

```lean
theorem termo_acima {s : ℝ} (hs : 1 ≤ s) {n : ℤ} (hn : n ≠ 0) :
    termo s n ≤ Real.exp (1 - s) * termo 1 n := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_calor_acima` (proof elided · prova elidida)

> Para s ≥ 1: θ₁(s) ≤ 1 + e^{1−s}·θ₁(1).

```lean
theorem o_calor_acima {s : ℝ} (hs : 1 ≤ s) :
    calorDoCirculo s ≤ 1 + Real.exp (1 - s) * calorDoCirculo 1 := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_peso_acima` (proof elided · prova elidida)

> Para s ≥ 1: G(s) ≤ e^{1−s}·G(1).

```lean
theorem o_peso_acima {s : ℝ} (hs : 1 ≤ s) : pesoDoCirculo s ≤ Real.exp (1 - s) * pesoDoCirculo 1 := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_calor_do_universo_de_einstein` (proof elided · prova elidida)

> ★★★ O CALOR DO UNIVERSO DE EINSTEIN: θ(t) = π/t² − (π/2)/t + O(1) perto de 0⁺. A hipótese `TemExpansao` de
>     `o_coeficiente_do_produto` vale, em teorema, com a₀ = π e a₂ = −π/2.

```lean
theorem o_calor_do_universo_de_einstein :
    TemExpansao calorDoUniversoDeEinstein Real.pi (-(Real.pi / 2)) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_coeficiente_e_o_de_gilkey` (proof elided · prova elidida)

> ★ O COEFICIENTE É O DE GILKEY: com Vol(S³ × S¹) = 2π²·2π e R = 6, a₀ = 4·Vol/(4π)² = π e
>     a₂ = −(1/(48π²))∫R√g = −π/2, o par que `o_calor_do_universo_de_einstein` deriva.

```lean
theorem o_coeficiente_e_o_de_gilkey :
    4 / (4 * Real.pi) ^ 2 * (2 * Real.pi ^ 2 * (2 * Real.pi)) = Real.pi
    ∧ -(1 / (48 * Real.pi ^ 2)) * (6 * (2 * Real.pi ^ 2 * (2 * Real.pi))) = -(Real.pi / 2) := …
```

**def** `TGLExt.OCoeficienteNoUniversoDeEinstein.coeficienteDoPar`

> O coeficiente de t⁻¹ do calor do produto do universo de Einstein com o triplo do par: a parte de curvatura
>     4·(−π/2) menos o termo de massa 2(h₀ − h₁)²·π.

```lean
noncomputable def coeficienteDoPar (h : Fin 2 → ℝ) : ℝ := 4 * (-(Real.pi / 2)) - 2 * (h 0 - h 1) ^ 2 * Real.pi
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_coeficiente_no_universo_com_o_par` (proof elided · prova elidida)

> ★★★ O COEFICIENTE NO UNIVERSO COM O PAR: o calor do produto S³ × S¹ × F_par tem a expansão
>     (4π, 4·(−π/2) − 2(h₀ − h₁)²π), em teorema, sem a hipótese do calor da variedade.

```lean
theorem o_coeficiente_no_universo_com_o_par (h : Fin 2 → ℝ) :
    TemExpansao (fun t => calorDoUniversoDeEinstein t * tracoDoCalor (espectroPar h) t)
      (4 * Real.pi) (coeficienteDoPar h) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_sinal_e_fixado` (proof elided · prova elidida)

> ★ O SINAL É FIXADO: o coeficiente do par é −2π(1 + (h₀ − h₁)²) < 0 para todo h.

```lean
theorem o_sinal_e_fixado (h : Fin 2 → ℝ) :
    coeficienteDoPar h = -(2 * Real.pi * (1 + (h 0 - h 1) ^ 2)) ∧ coeficienteDoPar h < 0 := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.a_acao_espectral_so_ve_a_razao` (proof elided · prova elidida)

> ★★ A AÇÃO ESPECTRAL SÓ VÊ A RAZÃO: para todo espectro finito, toda f e todo s ≠ 0,
>     Tr f(sD/(sΛ)) = Tr f(D/Λ).

```lean
theorem a_acao_espectral_so_ve_a_razao {N : ℕ} (f : ℝ → ℝ) (ev : Fin N → ℝ) {s : ℝ} (hs : s ≠ 0)
    (Λ : ℝ) : acaoEspectral f (fun k => s * ev k) (s * Λ) = acaoEspectral f ev Λ := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.nenhuma_regra_le_o_corte_na_acao` (proof elided · prova elidida)

> ★★ NENHUMA REGRA LÊ O CORTE NA AÇÃO: toda regra R que leia a ação espectral (f ↦ Tr f(D/Λ)) e devolva um
>     corte erra, para todo triplo finito D e todo Λ > 0, em (D, Λ) ou em (2D, 2Λ).

```lean
theorem nenhuma_regra_le_o_corte_na_acao {N : ℕ} (R : ((ℝ → ℝ) → ℝ) → ℝ) (ev : Fin N → ℝ) {Λ : ℝ}
    (hΛ : 0 < Λ) :
    R (fun f => acaoEspectral f ev Λ) ≠ Λ
    ∨ R (fun f => acaoEspectral f (fun k => 2 * ev k) (2 * Λ)) ≠ 2 * Λ := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_corte_do_calor_so_ve_a_razao` (proof elided · prova elidida)

> ★ O CORTE DO CALOR SÓ VÊ A RAZÃO: para todo θ, o triplo sD (calor θ(s²t)) no corte sΛ tem a mesma ação que D
>     no corte Λ.

```lean
theorem o_corte_do_calor_so_ve_a_razao (θ : ℝ → ℝ) {s Λ : ℝ} (hs : s ≠ 0) (hΛ : Λ ≠ 0) :
    (fun t => θ (s ^ 2 * t)) (1 / (s * Λ) ^ 2) = θ (1 / Λ ^ 2) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_calor_escalado` (proof elided · prova elidida)

> ★★ O CALOR ESCALADO: D ↦ sD (s > 0) leva o calor θ(t) em θ(s²t) e a expansão (a₀, a₂) em (a₀/s⁴, a₂/s²).

```lean
theorem o_calor_escalado {θ : ℝ → ℝ} {a0 a2 : ℝ} (h : TemExpansao θ a0 a2) {s : ℝ} (hs : 0 < s) :
    TemExpansao (fun t => θ (s ^ 2 * t)) (a0 / s ^ 4) (a2 / s ^ 2) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_universo_de_raio_r` (proof elided · prova elidida)

> ★★ O UNIVERSO DE RAIO r: D_r = D/r, calor θ(t/r²), expansão (πr⁴, −(π/2)r²).

```lean
theorem o_universo_de_raio_r {r : ℝ} (hr : 0 < r) :
    TemExpansao (fun t => calorDoUniversoDeEinstein ((1 / r) ^ 2 * t)) (Real.pi * r ^ 4)
      (-(Real.pi / 2) * r ^ 2) := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_corte_nao_e_fixado` (proof elided · prova elidida)

> ★★ O CORTE NÃO É FIXADO: se o calor de D tem a expansão (a₀, a₂), então em TODO corte Λ > 0, todo valor v do
>     sinal de a₂ é o termo de Einstein–Hilbert de um único triplo da família sD (s > 0).

```lean
theorem o_corte_nao_e_fixado {θ : ℝ → ℝ} {a0 a2 : ℝ} (h : TemExpansao θ a0 a2) {Λ v : ℝ} (hΛ : 0 < Λ)
    (hv : 0 < v / a2) :
    ∃! s : ℝ, 0 < s ∧ TemExpansao (fun t => θ (s ^ 2 * t)) (a0 / s ^ 4) (a2 / s ^ 2)
      ∧ a2 / s ^ 2 * Λ ^ 2 = v := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.o_corte_cancela_na_razao` (proof elided · prova elidida)

> ★ O CORTE CANCELA NA RAZÃO: o termo de Einstein–Hilbert a₂Λ² ao quadrado, sobre o termo cosmológico a₀Λ⁴, não
>     depende do corte nem da escala de D: é o adimensional a₂²/a₀ que o triplo fixa.

```lean
theorem o_corte_cancela_na_razao {a0 a2 Λ s : ℝ} (hΛ : Λ ≠ 0) (hs : s ≠ 0) :
    (a2 * Λ ^ 2) ^ 2 / (a0 * Λ ^ 4) = a2 ^ 2 / a0
    ∧ (a2 / s ^ 2) ^ 2 / (a0 / s ^ 4) = a2 ^ 2 / a0 := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.a_razao_do_universo_de_einstein` (proof elided · prova elidida)

> ★ A RAZÃO DO UNIVERSO DE EINSTEIN: a₂²/a₀ = (π/2)²/π = π/4; por `o_corte_cancela_na_razao`, a razão é a mesma em todo raio.

```lean
theorem a_razao_do_universo_de_einstein : (-(Real.pi / 2)) ^ 2 / Real.pi = Real.pi / 4 := …
```

**theorem** `TGLExt.OCoeficienteNoUniversoDeEinstein.betatgl_e_admissivel` (proof elided · prova elidida)

> ★ BETATGL É ADMISSÍVEL: para todo betatgl > 0 e todo h, há um único corte Λ > 0 com
>     `coeficienteDoPar h`·Λ² = −betatgl (o termo de Λ² do produto do universo de Einstein com o par); o triplo
>     não escolhe o valor.

```lean
theorem betatgl_e_admissivel (h : Fin 2 → ℝ) {betatgl : ℝ} (hβ : 0 < betatgl) :
    ∃! Λ : ℝ, 0 < Λ ∧ coeficienteDoPar h * Λ ^ 2 = -betatgl := …
```

### `TGLExt.OColapsoNaCunhaDaLuz` · v421 · 29 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OColapsoNaCunhaDaLuz.lean)

> # O colapso na cunha da luz
>
> A cunha direita do campo livre de Maxwell, com o vácuo `Ω`, cumpre o critério do núcleo contínuo
> `Vinculo.IsTypeIII1` (`Vinculo.Controles.a_luz_na_cunha_cumpre_o_criterio_do_nucleo`); que o
> critério dê o tipo III₁ de Connes é [KNOWN: Connes e Takesaki, 1977], citado e não formalizado.
> O fluxo modular do par é o impulso `fockFlow.U t = gamma (B0 (-(2π t)))` e a conjugação é
> `canonicalFockJ` (`F1Fecho.PhysicalFockNet.pair_tomita`) [KNOWN: Bisognano e Wichmann, 1975]. O
> que o relógio deixa parado na álgebra é múltiplo de `1`
> (`Vinculo.Controles.marca_do_estado_na_lingua_do_criterio`), e é múltiplo de `1` todo `z` da
> álgebra com `ω(z† a) = ω(a z†)` para todo `a` dela (`Vinculo.WedgeFactor.vacuum_trace_scalar`).
> Aqui a hipótese é só a do espelho, `J (a† Ω) = a Ω`.
>
> * Cálculo funcional num autovetor (`o_calculo_funcional_no_autovetor`): se `a` é autoadjunto e
>   `a ξ = r • ξ` com `r` real, então `cfc f a ξ = f r • ξ` para toda `f` contínua; é o caso geral
>   da conta em `r = ½` de `Vinculo.WedgeFactor.vacuum_trace_scalar`.
> * O ponto fixo do espelho é ponto fixo do relógio
>   (`o_ponto_fixo_do_espelho_e_ponto_fixo_do_relogio`): numa realização do grafo de Tomita, com
>   resolvente `R = (1 + Δ)⁻¹`, se `(ξ, J ξ)` está no grafo, isto é `S ξ = J ξ`, então `R ξ = ½ ξ`
>   e o fluxo lido pela realização fixa `ξ`.
> * Numa `CunhaErgodica`, com `ω(x) = ⟪Ω, x Ω⟫`: toda aplicação `E` da álgebra nela mesma, com
>   imagem que o fluxo não move e com `ω(E x) = ω(x)`, é `E x = ω(x) • 1`
>   (`o_colapso_e_o_estado`), e no vácuo é a projeção sobre a reta do vácuo
>   (`o_colapso_no_vacuo_e_a_projecao_sobre_o_vacuo`); dada uma realização de Tomita do par cujo
>   fluxo percorre o da cunha, `J (a† Ω) = a Ω` obriga `a = c • 1`
>   (`o_espelho_sozinho_so_devolve_o_escalar`).
> * Na cunha da luz (`o_colapso_e_linguagem_a_palavra_como_ser`): o critério do tipo; o par de
>   Tomita `(J, impulso)`; numa partícula, `J` é o meio giro de helicidade composto com a reflexão
>   `Theta`, que inverte as translações
>   (`na_cunha_da_luz_o_espelho_e_o_meio_giro_com_a_reflexao`); as duas equivalências (o relógio só
>   não move o escalar; `J (a† Ω) = a Ω` só no escalar); a forma de todo colapso; e a não
>   periodicidade do impulso. `na_cunha_da_luz_a_abertura_nao_fecha` dá um elemento da cunha com
>   `J (a† Ω) ≠ a Ω`.
> * No par finito de `TGLExt.ALuzEASimetriaCPT`, com `c ≠ s`, o projetor `P0` não é escalar, o
>   relógio não o move e o espelho sozinho o devolve
>   (`no_par_finito_ha_palavra_parada_nao_escalar`).
>
> Limites: o campo é o de Maxwell livre no espaço-tempo plano e a cunha é a direita; um colapso é
> aqui só as três condições de `Colapso`, sem linearidade nem positividade entre as hipóteses.
> Outras cunhas, o caso curvo e outros estados seguem [OPEN]. Sem sorry, sem axiom.

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_calculo_funcional_no_autovetor` (proof elided · prova elidida)

> Com `a` autoadjunto, `a ξ = r • ξ` e `r` real: `cfc f a ξ = f r • ξ` para toda `f : ℂ → ℂ`
>     contínua. Sai de `TGLV350.Regular.complex_cfc_selfadjoint_intertwines` com o entrelaçador
>     `y ↦ ⟪ξ, y⟫ • ξ`.

```lean
theorem o_calculo_funcional_no_autovetor (a : H →L[ℂ] H) (ha : IsSelfAdjoint a) (r : ℝ)
    (ξ : H) (hξ : a ξ = (r : ℂ) • ξ) (f : ℂ → ℂ) (hf : Continuous f) :
    cfc f a ξ = f r • ξ := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.a_fase_no_meio` (proof elided · prova elidida)

> A função de fase amortecida em `x = ½`: `x (1 − x) · exp(i t log((1 − x)/x)) = ¼`.

```lean
theorem a_fase_no_meio (t : ℝ) : resolventPhaseFunction t (1 / 2) = 1 / 4 := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_ponto_fixo_do_espelho_e_autovetor_do_resolvente` (proof elided · prova elidida)

> Numa realização `A` do grafo `G`, se `(ξ, J ξ) ∈ G`, então `R ξ = ½ ξ`: `ξ` é autovetor do
>     resolvente `R = (1 + Δ)⁻¹` no autovalor de `Δ = 1`.

```lean
theorem o_ponto_fixo_do_espelho_e_autovetor_do_resolvente {G : Set (H × H)}
    (A : ModularGraphRealization G) {ξ : H} (h : (ξ, A.J ξ) ∈ G) :
    A.R ξ = ((1 / 2 : ℝ) : ℂ) • ξ := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_ponto_fixo_do_espelho_e_ponto_fixo_do_relogio` (proof elided · prova elidida)

> Numa realização `A` do grafo `G`, com um fluxo que cumpre
>     `flow t (R (1 − R) x) = cfc (fase t) R x`: se `(ξ, J ξ) ∈ G`, então `flow t ξ = ξ` para todo
>     `t`.

```lean
theorem o_ponto_fixo_do_espelho_e_ponto_fixo_do_relogio {G : Set (H × H)}
    (A : ModularGraphRealization G) (flow : ℝ → H ≃ₗᵢ[ℂ] H)
    (hflow : ∀ t x, flow t (resolventDampingOperator A.R x) = resolventPhaseOperator A.R t x)
    {ξ : H} (h : (ξ, A.J ξ) ∈ G) (t : ℝ) : flow t ξ = ξ := …
```

**def** `TGLExt.OColapsoNaCunhaDaLuz.Parada`

> Palavra parada: elemento que a conjugação pelo fluxo da cunha não move,
>     `V(s) x V(s)⁻¹ = x` para todo `s`.

```lean
def Parada (x : C.H →L[ℂ] C.H) : Prop := ∀ s : ℝ, (C.V s).conjStarAlgEquiv x = x
```

**def** `TGLExt.OColapsoNaCunhaDaLuz.estado`

> O estado do vácuo: `ω(x) = ⟪Ω, x Ω⟫`.

```lean
noncomputable def estado (x : C.H →L[ℂ] C.H) : ℂ := inner ℂ C.Ω (x C.Ω)
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.estado_do_escalar` (proof elided · prova elidida)

> `ω(c • 1) = c`.

```lean
theorem estado_do_escalar (c : ℂ) : estado C (c • (1 : C.H →L[ℂ] C.H)) = c := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_escalar_esta_na_algebra` (proof elided · prova elidida)

> `c • 1` está na álgebra da cunha.

```lean
theorem o_escalar_esta_na_algebra (c : ℂ) : c • (1 : C.H →L[ℂ] C.H) ∈ C.M := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_escalar_e_palavra_parada` (proof elided · prova elidida)

> O fluxo não move `c • 1`.

```lean
theorem o_escalar_e_palavra_parada (c : ℂ) : Parada C (c • (1 : C.H →L[ℂ] C.H)) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.as_palavras_paradas_sao_escalares` (proof elided · prova elidida)

> Se `x` está na álgebra e o fluxo não o move, então `x = c • 1`.

```lean
theorem as_palavras_paradas_sao_escalares {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M)
    (h : Parada C x) : ∃ c : ℂ, x = c • (1 : C.H →L[ℂ] C.H) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.a_palavra_parada_e_o_seu_valor` (proof elided · prova elidida)

> Se `x` está na álgebra e o fluxo não o move, então `x = ω(x) • 1`.

```lean
theorem a_palavra_parada_e_o_seu_valor {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M) (h : Parada C x) :
    x = estado C x • (1 : C.H →L[ℂ] C.H) := …
```

**structure** `TGLExt.OColapsoNaCunhaDaLuz.Colapso`

> Colapso: aplicação `E` com `E x` na álgebra, `E x` parada e `ω(E x) = ω(x)`, para todo `x`
>     da álgebra.

```lean
structure Colapso (E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)) : Prop where
  na_algebra : ∀ x ∈ C.M, E x ∈ C.M
  parada : ∀ x ∈ C.M, Parada C (E x)
  guarda_o_estado : ∀ x ∈ C.M, estado C (E x) = estado C x
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_colapso_e_o_estado` (proof elided · prova elidida)

> Todo colapso é o estado: `E x = ω(x) • 1` para `x` na álgebra.

```lean
theorem o_colapso_e_o_estado {E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)} (hE : Colapso C E)
    {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M) : E x = estado C x • (1 : C.H →L[ℂ] C.H) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_estado_e_um_colapso` (proof elided · prova elidida)

> `x ↦ ω(x) • 1` é um colapso.

```lean
theorem o_estado_e_um_colapso : Colapso C (fun x => estado C x • (1 : C.H →L[ℂ] C.H)) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_colapso_e_unico` (proof elided · prova elidida)

> Dois colapsos coincidem na álgebra.

```lean
theorem o_colapso_e_unico {E F : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)} (hE : Colapso C E)
    (hF : Colapso C F) {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M) : E x = F x := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_colapso_so_guarda_o_escalar` (proof elided · prova elidida)

> Para `x` na álgebra: `E x = x` se e só se `x = c • 1`.

```lean
theorem o_colapso_so_guarda_o_escalar {E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)}
    (hE : Colapso C E) {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M) :
    E x = x ↔ ∃ c : ℂ, x = c • (1 : C.H →L[ℂ] C.H) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_colapso_guarda_o_um` (proof elided · prova elidida)

> `E 1 = 1`.

```lean
theorem o_colapso_guarda_o_um {E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)} (hE : Colapso C E) :
    E 1 = 1 := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_colapso_relido_nao_acrescenta` (proof elided · prova elidida)

> `E (E x) = E x` para `x` na álgebra.

```lean
theorem o_colapso_relido_nao_acrescenta {E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)}
    (hE : Colapso C E) {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M) : E (E x) = E x := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_colapso_no_vacuo_e_a_projecao_sobre_o_vacuo` (proof elided · prova elidida)

> No vácuo, todo colapso é a projeção ortogonal sobre a reta do vácuo:
>     `(E x) Ω = ⟪Ω, x Ω⟫ • Ω = P_Ω (x Ω)`.

```lean
theorem o_colapso_no_vacuo_e_a_projecao_sobre_o_vacuo
    {E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)} (hE : Colapso C E) {x : C.H →L[ℂ] C.H}
    (hx : x ∈ C.M) : (E x) C.Ω = (ℂ ∙ C.Ω).starProjection (x C.Ω) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_espelho_sozinho_so_devolve_o_escalar` (proof elided · prova elidida)

> Dada uma realização de Tomita do par `(M, Ω)` com conjugação `J` e fluxo `flow`, e dado que
>     todo `V(s)` é algum `flow t`: se `a` está na álgebra e `J (a† Ω) = a Ω`, então `a = c • 1`.

```lean
theorem o_espelho_sozinho_so_devolve_o_escalar (J : C.H ≃ₛₗᵢ[starRingEnd ℂ] C.H)
    (flow : ℝ → C.H ≃ₗᵢ[ℂ] C.H)
    (hT : ORDEM016.D6.PairTomitaAnalyticRealizationMeasured C.M.toStarSubalgebra C.Ω J flow)
    (hV : ∀ s : ℝ, ∃ t : ℝ, flow t = C.V s)
    {a : C.H →L[ℂ] C.H} (ha : a ∈ C.M) (h : J ((star a) C.Ω) = a C.Ω) :
    ∃ c : ℂ, a = c • (1 : C.H →L[ℂ] C.H) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_espelho_devolve_o_escalar` (proof elided · prova elidida)

> Se `J Ω = Ω`, então `J ((c • 1)† Ω) = (c • 1) Ω`.

```lean
theorem o_espelho_devolve_o_escalar (J : C.H ≃ₛₗᵢ[starRingEnd ℂ] C.H) (hJ : J C.Ω = C.Ω)
    (c : ℂ) :
    J ((star (c • (1 : C.H →L[ℂ] C.H))) C.Ω) = (c • (1 : C.H →L[ℂ] C.H)) C.Ω := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.a_cunha_da_luz_e_a_da_rede` (proof elided · prova elidida)

> A cunha ergódica da luz é a rede física na cunha direita: a mesma álgebra, o mesmo vácuo, o
>     fluxo `V(s) = gamma (B0 s)`, e o relógio do critério é `fockFlow.U t = V(-(2π t))`.

```lean
theorem a_cunha_da_luz_e_a_da_rede :
    (aCunhaDaLuz.M : VonNeumannAlgebra F) = net rightWedge ∧ (aCunhaDaLuz.Ω : F) = vacuum ∧
      (∀ s : ℝ, (aCunhaDaLuz.V s : F ≃ₗᵢ[ℂ] F) = gamma (B0 s)) ∧
      ∀ t : ℝ, (fockFlow.U t : F ≃ₗᵢ[ℂ] F) = aCunhaDaLuz.V (-(2 * Real.pi * t)) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.na_cunha_da_luz_o_espelho_sozinho_so_devolve_o_escalar` (proof elided · prova elidida)

> Para `a` na álgebra da cunha direita: `J (a† Ω) = a Ω` se e só se `a = c • 1`, com
>     `J = canonicalFockJ`.

```lean
theorem na_cunha_da_luz_o_espelho_sozinho_so_devolve_o_escalar (a : F →L[ℂ] F)
    (ha : a ∈ net rightWedge) :
    canonicalFockJ ((star a) vacuum) = a vacuum ↔ ∃ c : ℂ, a = c • (1 : F →L[ℂ] F) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.na_cunha_da_luz_a_abertura_nao_fecha` (proof elided · prova elidida)

> Existe `a` na álgebra da cunha direita com `J (a† Ω) ≠ a Ω`.

```lean
theorem na_cunha_da_luz_a_abertura_nao_fecha :
    ∃ a ∈ net rightWedge, canonicalFockJ ((star a) vacuum) ≠ a vacuum := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.na_cunha_da_luz_o_relogio_so_para_no_escalar` (proof elided · prova elidida)

> Para `x` na álgebra da cunha direita: o relógio do critério não move `x`, isto é
>     `fockFlow.U t x (fockFlow.U t)⁻¹ = x` para todo `t`, se e só se `x = c • 1`.

```lean
theorem na_cunha_da_luz_o_relogio_so_para_no_escalar (x : F →L[ℂ] F)
    (hx : x ∈ net rightWedge) :
    (∀ t : ℝ, (fockFlow.U t).conjStarAlgEquiv x = x) ↔ ∃ c : ℂ, x = c • (1 : F →L[ℂ] F) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.na_cunha_da_luz_o_colapso_no_vacuo_e_o_projetor_do_vacuo` (proof elided · prova elidida)

> Na cunha da luz, todo colapso, no vácuo, é o projetor `PFmic` do certificado físico:
>     `(E x) Ω = PFmic (x Ω)`.

```lean
theorem na_cunha_da_luz_o_colapso_no_vacuo_e_o_projetor_do_vacuo
    {E : (F →L[ℂ] F) → (F →L[ℂ] F)} (hE : Colapso aCunhaDaLuz E) {x : F →L[ℂ] F}
    (hx : x ∈ net rightWedge) :
    (E x) vacuum = TGLExt.QGReaderUVLock.PFmic physicalFockCertificate (x vacuum) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.na_cunha_da_luz_o_espelho_e_o_meio_giro_com_a_reflexao` (proof elided · prova elidida)

> Numa partícula, `J` é o meio giro de helicidade composto com a reflexão `Theta`; `Theta`
>     inverte as translações; e o `J` de uma partícula comuta com o impulso.

```lean
theorem na_cunha_da_luz_o_espelho_e_o_meio_giro_com_a_reflexao :
    (∀ x : H1, canonicalFockJ (oneParticle x) =
      oneParticle (helicityUnitary halfTurn (Theta x))) ∧
    (∀ (a : Fin 4 → ℝ) (x : H1), Theta (U1 a x) = U1 (-a) (Theta x)) ∧
    ∀ (s : ℝ) (x : H1), Jcandidate (B0 s x) = B0 s (Jcandidate x) := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.o_colapso_e_linguagem_a_palavra_como_ser` (proof elided · prova elidida)

> Na cunha direita do campo livre de Maxwell, com o vácuo: a álgebra cumpre
>     `Vinculo.IsTypeIII1`; `(J, impulso)` é o par de Tomita; numa partícula, `J` é o meio giro
>     de helicidade composto com `Theta`; o relógio só não move `c • 1`; `J (a† Ω) = a Ω` só para
>     `a = c • 1`; todo colapso é `E x = ⟪Ω, x Ω⟫ • 1`; e o impulso `gamma (B0 T)` não é a
>     identidade para nenhum `T ≠ 0`.

```lean
theorem o_colapso_e_linguagem_a_palavra_como_ser :
    Vinculo.IsTypeIII1 (net rightWedge) ∧
    ORDEM016.D6.PairTomitaAnalyticRealizationMeasured (net rightWedge).toStarSubalgebra vacuum
      canonicalFockJ (fun t => gamma (B0 (-(2 * Real.pi * t)))) ∧
    (∀ x : H1, canonicalFockJ (oneParticle x) =
      oneParticle (helicityUnitary halfTurn (Theta x))) ∧
    (∀ x ∈ net rightWedge,
      (∀ t : ℝ, (fockFlow.U t).conjStarAlgEquiv x = x) ↔ ∃ c : ℂ, x = c • (1 : F →L[ℂ] F)) ∧
    (∀ a ∈ net rightWedge,
      canonicalFockJ ((star a) vacuum) = a vacuum ↔ ∃ c : ℂ, a = c • (1 : F →L[ℂ] F)) ∧
    (∀ E : (F →L[ℂ] F) → (F →L[ℂ] F), Colapso aCunhaDaLuz E →
      ∀ x ∈ net rightWedge, E x = inner ℂ vacuum (x vacuum) • (1 : F →L[ℂ] F)) ∧
    ¬ ∃ T : ℝ, T ≠ 0 ∧ ∀ ψ : F, gamma (B0 T) ψ = ψ := …
```

**theorem** `TGLExt.OColapsoNaCunhaDaLuz.no_par_finito_ha_palavra_parada_nao_escalar` (proof elided · prova elidida)

> No par finito `par c s` com `0 < c`, `0 < s` e `c ≠ s`: `Δ^{1/2}` fixa `P0 · par`, o
>     espelho devolve `P0`, isto é `jota (P0† · par) = P0 · par`, e `P0` não é múltiplo de `1`.

```lean
theorem no_par_finito_ha_palavra_parada_nao_escalar (c s : ℝ) (hc : 0 < c) (hs : 0 < s)
    (hcs : c ≠ s) :
    meioDelta c s (P0 * par c s) = P0 * par c s ∧ jota (P0ᴴ * par c s) = P0 * par c s ∧
      ¬ ∃ z : ℂ, P0 = z • (1 : V) := …
```

### `TGLExt.OConjugacaoModularDeCuntz` · v421 · 50 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OConjugacaoModularDeCuntz.lean)

> # A conjugação modular `J` na GNS de Cuntz e `J M J ⊆ M′`
>
> Constrói-se, sem hipótese, uma conjugação antiunitária `J` na representação GNS do estado KMS de
> Cuntz (a igualdade `S̄ = J Δ^{1/2}` está em `OTomitaDeCuntz`; que `J` seja a conjugação modular do
> par `(M, Ω)` vem da unicidade da decomposição polar [KNOWN]):
>
>   `J (S_μ S_ν* Ω) = √2^{|μ|−|ν|} · S_ν S_μ* Ω`.
>
> ## O que se prova
>
> 1. `jF` nas combinações finitas (antilinear) e a identidade ★★★ `ipF (J p) (J q) = ipF q p`
>    (`ipF_jF`). O peso `√2^{|μ|−|ν|}` é exatamente o que a relação KMS pede:
>    `ω(x y*) = 2^{−(|α|−|β|)} ω(y* x)` (`gram_troca`).
> 2. ★★★★ `J` É UMA INVOLUÇÃO ANTIUNITÁRIA que fixa o vácuo (`o_J_de_tomita_de_cuntz`):
>    `⟨Ju, Jw⟩ = ⟨w, u⟩`, `J² = 1`, `JΩ = Ω`, `J(cu) = c̄ Ju`.
> 3. `J f(N) J = f̄(−N)` (`J_diag`): `J` troca os autoespaços `H_k ↔ H_{−k}` do calibre
>    (`J_P`) e comuta com o grupo de calibre (`J_U`).
> 4. `R_b = J S_b J` age como multiplicação à direita por `√2·S_b*`:
>    `R_b (S_μ S_ν* Ω) = √2 · S_μ S_{bν}* Ω` (`R_vec`), e comuta com `S_c` e `S_c*`.
> 5. ★★★★ `J M J ⊆ M′` (`J_M_J_no_comutante`): a inclusão, para este `J` [REAL], obtida no par
>    concreto pela troca de bicomutantes; com `J` lido como a conjugação modular, é a do teorema de
>    Tomita; a igualdade `J M J = M′` não está aqui [OPEN].

**def** `TGLExt.OConjugacaoModularDeCuntz.troca`

> A troca `S_μ S_ν* ↦ S_ν S_μ*` (o adjunto do monômio).

```lean
def troca (m : Mono) : Mono := (m.2, m.1)
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.lag_troca` (proof elided · prova elidida)

```lean
theorem lag_troca (m : Mono) : lag (troca m) = -lag m := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.troca_troca` (proof elided · prova elidida)

```lean
theorem troca_troca (m : Mono) : troca (troca m) = m := …
```

**def** `TGLExt.OConjugacaoModularDeCuntz.peso`

> O peso `√2^{|μ|−|ν|}`.

```lean
noncomputable def peso (m : Mono) : ℝ := Real.sqrt 2 ^ (lag m)
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.sqrt2_ne` (proof elided · prova elidida)

```lean
theorem sqrt2_ne : Real.sqrt 2 ≠ 0 := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.peso_pos` (proof elided · prova elidida)

```lean
theorem peso_pos (m : Mono) : 0 < peso m := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.peso_troca` (proof elided · prova elidida)

```lean
theorem peso_troca (m : Mono) : peso m * peso (troca m) = 1 := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.peso_quadrado` (proof elided · prova elidida)

```lean
theorem peso_quadrado (m : Mono) : peso m * peso m = (2 : ℝ) ^ (lag m) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.peso_vacuo` (proof elided · prova elidida)

```lean
theorem peso_vacuo : peso ([], []) = 1 := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.gram_troca` (proof elided · prova elidida)

> ★★★ A relação KMS em forma de Gram: `2^{|α|}·ω(x y*) = 2^{|β|}·ω(y* x)` para
>     `y = S_α S_β*`.

```lean
theorem gram_troca (x y : Mono) :
    (2 : ℂ) ^ y.1.length * gram (troca x) (troca y) = (2 : ℂ) ^ y.2.length * gram y x := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.pesos_gram` (proof elided · prova elidida)

```lean
theorem pesos_gram (x y : Mono) :
    ((peso x : ℝ) : ℂ) * ((peso y : ℝ) : ℂ) * gram (troca x) (troca y) = gram y x := …
```

**def** `TGLExt.OConjugacaoModularDeCuntz.jF`

> `J` nas combinações finitas: `Σ cₘ eₘ ↦ Σ c̄ₘ √2^{lag m} e_{troca m}`.

```lean
noncomputable def jF : (Mono →₀ ℂ) →ₛₗ[starRingEnd ℂ] (Mono →₀ ℂ) where
  toFun c := c.sum fun m a => Finsupp.single (troca m) (star a * ((peso m : ℝ) : ℂ))
  map_add' c d := by
    apply Finsupp.sum_add_index'
    · intro m
      simp
    · intro m a1 a2
      rw [star_add, add_mul, Finsupp.single_add]
  map_smul' r c := by
    rw [Finsupp.sum_smul_index']
    · rw [Finsupp.smul_sum]
      refine Finsupp.sum_congr fun m _ => ?_
      rw [Finsupp.smul_single, smul_eq_mul, star_mul', starRingEnd_apply, mul_assoc, smul_eq_mul]
    · intro m
      simp
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.jF_single` (proof elided · prova elidida)

```lean
theorem jF_single (m : Mono) (a : ℂ) :
    jF (Finsupp.single m a) = Finsupp.single (troca m) (star a * ((peso m : ℝ) : ℂ)) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.ipF_jF` (proof elided · prova elidida)

> ★★★ `⟨J p, J q⟩ = ⟨q, p⟩`.

```lean
theorem ipF_jF (p q : Mono →₀ ℂ) : ipF (jF p) (jF q) = ipF q p := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.jF_jF` (proof elided · prova elidida)

```lean
theorem jF_jF (p : Mono →₀ ℂ) : jF (jF p) = p := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.jF_diagF` (proof elided · prova elidida)

> `J f(N) = f̄(−N) J` nas combinações finitas.

```lean
theorem jF_diagF (f : ℤ → ℂ) (p : Mono →₀ ℂ) :
    jF (diagF f p) = diagF (fun j => star (f (-j))) (jF p) := …
```

**def** `TGLExt.OConjugacaoModularDeCuntz.jL`

```lean
noncomputable def jL : PreGNS →ₛₗ[starRingEnd ℂ] PreGNS :=
  toPre.toLinearMap.comp (jF.comp toPre.symm.toLinearMap)
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.norm_jL` (proof elided · prova elidida)

```lean
theorem norm_jL (p : PreGNS) : ‖jL p‖ = ‖p‖ := …
```

**def** `TGLExt.OConjugacaoModularDeCuntz.jC`

```lean
noncomputable def jC : PreGNS →SL[starRingEnd ℂ] PreGNS :=
  jL.mkContinuous 1 (fun p => le_of_eq (by rw [norm_jL, one_mul]))
```

**def** `TGLExt.OConjugacaoModularDeCuntz.J`

> ★ A CONJUGAÇÃO MODULAR `J` (antilinear) no espaço de Hilbert GNS.

```lean
noncomputable def J : HGNS →SL[starRingEnd ℂ] HGNS := jC.completion
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.J_emb` (proof elided · prova elidida)

```lean
theorem J_emb (p : Mono →₀ ℂ) : J (emb p) = emb (jF p) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.J_vec` (proof elided · prova elidida)

> `J (S_μ S_ν* Ω) = √2^{|μ|−|ν|} · S_ν S_μ* Ω`.

```lean
theorem J_vec (m : Mono) : J (vec m) = ((peso m : ℝ) : ℂ) • vec (troca m) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.J_smul` (proof elided · prova elidida)

```lean
theorem J_smul (c : ℂ) (u : HGNS) : J (c • u) = starRingEnd ℂ c • J u := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.inner_J` (proof elided · prova elidida)

> ★★★ `J` é antiunitário: `⟨Ju, Jw⟩ = ⟨w, u⟩`.

```lean
theorem inner_J (u w : HGNS) : ⟪J u, J w⟫_ℂ = ⟪w, u⟫_ℂ := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.J_J` (proof elided · prova elidida)

> ★★★ `J² = 1`.

```lean
theorem J_J (u : HGNS) : J (J u) = u := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.J_vacuo` (proof elided · prova elidida)

> ★★ `JΩ = Ω`.

```lean
theorem J_vacuo : J vacuo = vacuo := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.inner_J_esq` (proof elided · prova elidida)

```lean
theorem inner_J_esq (a b : HGNS) : ⟪J a, b⟫_ℂ = ⟪J b, a⟫_ℂ := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.norm_J` (proof elided · prova elidida)

```lean
theorem norm_J (u : HGNS) : ‖J u‖ = ‖u‖ := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.J_diag` (proof elided · prova elidida)

> `J f(N) = f̄(−N) J`.

```lean
theorem J_diag {f : ℤ → ℂ} (hf : Limitada f) (u : HGNS) :
    J (diag f u) = diag (fun j => star (f (-j))) (J u) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.J_P` (proof elided · prova elidida)

> ★★★ `J` troca os autoespaços: `J P_k = P_{−k} J`.

```lean
theorem J_P (k : ℤ) (u : HGNS) : J (P k u) = P (-k) (J u) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.calF_conj` (proof elided · prova elidida)

```lean
theorem calF_conj (t : ℝ) (j : ℤ) : star (calF t (-j)) = calF t j := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.J_U` (proof elided · prova elidida)

> ★★★ `J` comuta com o calibre: `J U_t = U_t J`.

```lean
theorem J_U (t : ℝ) (u : HGNS) : J (U t u) = U t (J u) := …
```

**def** `TGLExt.OConjugacaoModularDeCuntz.conjJ`

> A conjugação `x ↦ J x J`, um operador linear.

```lean
noncomputable def conjJ (x : HGNS →L[ℂ] HGNS) : HGNS →L[ℂ] HGNS := J.comp (x.comp J)
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.conjJ_apply` (proof elided · prova elidida)

```lean
theorem conjJ_apply (x : HGNS →L[ℂ] HGNS) (u : HGNS) : conjJ x u = J (x (J u)) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.conjJ_conjJ` (proof elided · prova elidida)

```lean
theorem conjJ_conjJ (x : HGNS →L[ℂ] HGNS) : conjJ (conjJ x) = x := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.conjJ_mul` (proof elided · prova elidida)

```lean
theorem conjJ_mul (x y : HGNS →L[ℂ] HGNS) : conjJ (x * y) = conjJ x * conjJ y := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.star_conjJ` (proof elided · prova elidida)

```lean
theorem star_conjJ (x : HGNS →L[ℂ] HGNS) : star (conjJ x) = conjJ (star x) := …
```

**def** `TGLExt.OConjugacaoModularDeCuntz.R`

> `R_b = J S_b J`.

```lean
noncomputable def R (b : Bool) : HGNS →L[ℂ] HGNS := conjJ (S b)
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.peso_par` (proof elided · prova elidida)

```lean
theorem peso_par (b : Bool) (μ ν : List Bool) :
    peso (μ, ν) * peso (b :: ν, μ) = Real.sqrt 2 := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.R_vec` (proof elided · prova elidida)

> ★★★ `R_b (S_μ S_ν* Ω) = √2 · S_μ S_{bν}* Ω`: multiplicação à direita por `√2 S_b*`.

```lean
theorem R_vec (b : Bool) (μ ν : List Bool) :
    R b (vec (μ, ν)) = ((Real.sqrt 2 : ℝ) : ℂ) • vec (μ, b :: ν) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.Sstar_vec_cons` (proof elided · prova elidida)

```lean
theorem Sstar_vec_cons (c d : Bool) (μ ν : List Bool) :
    star (S c) (vec (d :: μ, ν)) = if c = d then vec (μ, ν) else 0 := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.R_comuta_S` (proof elided · prova elidida)

```lean
theorem R_comuta_S (b c : Bool) : S c * R b = R b * S c := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.R_comuta_Sstar` (proof elided · prova elidida)

```lean
theorem R_comuta_Sstar (b c : Bool) : star (S c) * R b = R b * star (S c) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.comutante_eq` (proof elided · prova elidida)

```lean
theorem comutante_eq :
    (M.commutant : Set (HGNS →L[ℂ] HGNS)) = (comutante geradores : Set (HGNS →L[ℂ] HGNS)) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.R_no_comutante` (proof elided · prova elidida)

> ★★★ `J S_b J ∈ M′`.

```lean
theorem R_no_comutante (b : Bool) : R b ∈ M.commutant := …
```

**abbrev** `TGLExt.OConjugacaoModularDeCuntz.geradoresR`

> O conjunto `{R₀, R₁}`.

```lean
abbrev geradoresR : Set (HGNS →L[ℂ] HGNS) := {R false, R true}
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.conjJ_R` (proof elided · prova elidida)

```lean
theorem conjJ_R (b : Bool) : conjJ (R b) = S b := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.conjJ_comutanteR` (proof elided · prova elidida)

```lean
theorem conjJ_comutanteR {z : HGNS →L[ℂ] HGNS}
    (hz : z ∈ (comutante geradoresR : Set (HGNS →L[ℂ] HGNS))) :
    conjJ z ∈ (comutante geradores : Set (HGNS →L[ℂ] HGNS)) := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.J_M_J_no_comutante` (proof elided · prova elidida)

> ★★★★ `J M J ⊆ M′` (metade do teorema de Tomita, no par concreto).

```lean
theorem J_M_J_no_comutante {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) : conjJ x ∈ M.commutant := …
```

**theorem** `TGLExt.OConjugacaoModularDeCuntz.o_J_de_tomita_de_cuntz` (proof elided · prova elidida)

> ★★★★ A CONJUGAÇÃO MODULAR DE CUNTZ: `J` é involução antiunitária, fixa `Ω`, troca os
>     autoespaços do calibre, comuta com o calibre, e `J M J ⊆ M′`.

```lean
theorem o_J_de_tomita_de_cuntz :
    (∀ u w : HGNS, ⟪J u, J w⟫_ℂ = ⟪w, u⟫_ℂ) ∧ (∀ u, J (J u) = u) ∧ J vacuo = vacuo ∧
    (∀ (k : ℤ) (u : HGNS), J (P k u) = P (-k) (J u)) ∧
    (∀ (t : ℝ) (u : HGNS), J (U t u) = U t (J u)) ∧
    (∀ x ∈ M, conjJ x ∈ M.commutant) := …
```

### `TGLExt.OConvergenciaDeFrigerio` · v421 · 15 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OConvergenciaDeFrigerio.lean)

> # A convergência de Frigerio: saltos quaisquer, estado fiel, sem esconderijo
>
> `AConvergenciaSemEsconderijo` prova, com o Hamiltoniano e os saltos autoadjuntos, que toda solução
> tende a `(tr σ(0)/n)·1`. Aqui o mesmo caminho (LaSalle: a medida não cresce, o limite é realizado
> por uma solução invariante, a solução invariante comuta com os saltos e os adjuntos) é percorrido
> na imagem de Heisenberg, com a norma pesada por um estado estacionário fiel `ρ`
> (`ANormaPesadaDoEstadoFiel`). Os saltos podem ser QUAISQUER: não se pede `Lᴴ = L`.
>
> * ★ `o_autovetor_do_comutador_e_escalar` (o de `OAutovetorDoComutador`, sem `Lᴴ = L`): com
>   `Hᴴ = H` e sem esconderijo, um autovetor de `[H, ·]` que comuta com cada salto e com o adjunto de
>   cada salto é múltiplo de `1`.
> * ★ `os_iterados_pesados_obrigam_zero` (o de `OsComutadoresIterados`, pesado): com `Hᴴ = H`, sem
>   esconderijo e `tr ρ = 1`, se todos os iterados `[H, ·]ⁿ Z` têm média nula no estado e comutam
>   com `L k` e `(L k)ᴴ`, então `Z = 0`.
> * ★★ `o_limite_pesado_e_invariante` (o de `OLimiteInvariante`, pesado),
>   `a_norma_pesada_constante_obriga_o_comutante` (o de `ANormaConstante`, pesado),
>   `o_dual_no_comutante_dos_saltos`, `os_iterados_ao_longo_da_solucao_invariante`.
> * ★★★ `a_media_nula_tende_a_zero` (o de `OTracoNuloTendeAZero`, pesado) e
>   `frigerio_na_imagem_de_heisenberg`: com `H = Hᴴ`, `ρ` fiel, `tr ρ = 1`, `lind ρ = 0` e sem
>   esconderijo, toda solução de `X' = lindDual X` tende a `tr(X(0)·ρ)·1`, entrada a entrada.
> * ★★★★ `frigerio_spohn`: com `H = Hᴴ`, saltos QUAISQUER, `ρ` fiel, `tr ρ = 1`, `lind ρ = 0` e sem
>   esconderijo, toda solução de `σ' = lind σ` tende a `tr σ(0)·ρ`, entrada a entrada
>   [KNOWN: Spohn 1977; Frigerio 1978].
> * ★★★★ `com_estado_fiel_converge_sse_sem_esconderijo`: com `H = Hᴴ`, havendo estado estacionário
>   fiel `ρ` de traço um, toda solução tende a `tr σ(0)·ρ` SE E SOMENTE SE não há esconderijo.
>
> Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.

**theorem** `TGLExt.OConvergenciaDeFrigerio.o_autovetor_do_comutador_e_escalar` (proof elided · prova elidida)

> ★ Com `Hᴴ = H` e sem esconderijo, um autovetor de `[H, ·]` que comuta com cada salto e com o
>     adjunto de cada salto é múltiplo de `1`.

```lean
theorem o_autovetor_do_comutador_e_escalar (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (Y : Matrix ι ι ℂ) (θ : ℂ)
    (hY : H * Y - Y * H = θ • Y) (hYL : ∀ k, L k * Y = Y * L k)
    (hYLa : ∀ k, (L k)ᴴ * Y = Y * (L k)ᴴ) :
    ∃ c : ℂ, Y = c • (1 : Matrix ι ι ℂ) := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.os_iterados_pesados_obrigam_zero` (proof elided · prova elidida)

> ★ Com `Hᴴ = H`, sem esconderijo e `tr ρ = 1`: se todos os iterados `[H, ·]ⁿ Z` têm média nula
>     no estado e comutam com os saltos e os adjuntos, então `Z = 0`.

```lean
theorem os_iterados_pesados_obrigam_zero (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ)
    (hρt : trace ρ = 1) (Z : Matrix ι ι ℂ)
    (hc : ∀ n : ℕ, trace ((comutadorL H ^ n) Z * ρ) = 0 ∧
      ∀ k, L k * (comutadorL H ^ n) Z = (comutadorL H ^ n) Z * L k ∧
        (L k)ᴴ * (comutadorL H ^ n) Z = (comutadorL H ^ n) Z * (L k)ᴴ) : Z = 0 := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.derivada_nula_onde_e_zero` (proof elided · prova elidida)

> Uma função nula em `[0, ∞)` tem derivada nula ali.

```lean
theorem derivada_nula_onde_e_zero (f : ℝ → ℂ) (f' : ℂ) (t : ℝ) (ht : 0 ≤ t)
    (h0 : ∀ r, 0 ≤ r → f r = 0) (hf : HasDerivAt f f' t) : f' = 0 := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.derivada_nula_onde_e_constante` (proof elided · prova elidida)

> Uma função real constante em `[0, ∞)` tem derivada nula ali.

```lean
theorem derivada_nula_onde_e_constante (f : ℝ → ℝ) (f' : ℝ) (t : ℝ) (ht : 0 ≤ t)
    (h0 : ∀ r, 0 ≤ r → f r = f 0) (hf : HasDerivAt f f' t) : f' = 0 := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.continuous_conjTranspose_matriz` (proof elided · prova elidida)

```lean
theorem continuous_conjTranspose_matriz :
    Continuous (fun A : Matrix ι ι ℂ => Aᴴ) := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.continuous_traco_contra` (proof elided · prova elidida)

```lean
theorem continuous_traco_contra (ρ : Matrix ι ι ℂ) :
    Continuous (fun A : Matrix ι ι ℂ => trace (A * ρ)) := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.o_limite_pesado_e_invariante` (proof elided · prova elidida)

> ★★ O LIMITE PESADO É INVARIANTE: com `Hᴴ = H`, `ρ` fiel e `lind H L ρ = 0`, para toda solução
>     de Heisenberg `X` há uma solução de Heisenberg `z` com a mesma média no estado, normas pesadas
>     de `z t` e de `(z t)ᴴ` constantes em `[0, ∞)`, e `normaP ρ (X t) → normaP ρ (z 0)`.

```lean
theorem o_limite_pesado_e_invariante (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hst : lind H L ρ = 0)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) :
    ∃ z : ℝ → Matrix ι ι ℂ, SolucaoDual H L z ∧ trace (z 0 * ρ) = trace (X 0 * ρ) ∧
      (∀ t, 0 ≤ t → normaP ρ (z t) = normaP ρ (z 0)) ∧
      (∀ t, 0 ≤ t → normaP ρ ((z t)ᴴ) = normaP ρ ((z 0)ᴴ)) ∧
      Tendsto (fun t => normaP ρ (X t)) atTop (𝓝 (normaP ρ (z 0))) := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.a_norma_pesada_constante_obriga_o_comutante` (proof elided · prova elidida)

> ★★ A NORMA PESADA CONSTANTE OBRIGA O COMUTANTE: com `Hᴴ = H`, `ρ` fiel e `lind H L ρ = 0`, se
>     `z` é solução de Heisenberg e as normas pesadas de `z t` e de `(z t)ᴴ` não se movem em
>     `[0, ∞)`, então `z t` comuta com cada salto e com o adjunto de cada salto, em todo `t ≥ 0`.

```lean
theorem a_norma_pesada_constante_obriga_o_comutante (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hst : lind H L ρ = 0)
    (z : ℝ → Matrix ι ι ℂ) (hz : SolucaoDual H L z)
    (hc : ∀ t, 0 ≤ t → normaP ρ (z t) = normaP ρ (z 0))
    (hca : ∀ t, 0 ≤ t → normaP ρ ((z t)ᴴ) = normaP ρ ((z 0)ᴴ)) :
    ∀ t, 0 ≤ t → ∀ k, L k * z t = z t * L k ∧ (L k)ᴴ * z t = z t * (L k)ᴴ := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.o_dual_no_comutante_dos_saltos` (proof elided · prova elidida)

> Se `X` comuta com cada salto e com o adjunto de cada salto, `lindDual X = i·[H, X]`.

```lean
theorem o_dual_no_comutante_dos_saltos (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) (h1 : ∀ k, L k * X = X * L k) (h2 : ∀ k, (L k)ᴴ * X = X * (L k)ᴴ) :
    lindDual H L X = Complex.I • comutadorL H X := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.os_iterados_ao_longo_da_solucao_invariante` (proof elided · prova elidida)

> ★★ Com `lind H L ρ = 0`: se a solução de Heisenberg `z` comuta com os saltos e os adjuntos em
>     todo `t ≥ 0` e `tr(z 0 · ρ) = 0`, então todos os iterados `[H, ·]ⁿ (z t)` comutam com os saltos
>     e os adjuntos e têm média nula no estado, em todo `t ≥ 0`.

```lean
theorem os_iterados_ao_longo_da_solucao_invariante (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hst : lind H L ρ = 0)
    (z : ℝ → Matrix ι ι ℂ) (hz : SolucaoDual H L z)
    (hcomm : ∀ t, 0 ≤ t → ∀ k, L k * z t = z t * L k ∧ (L k)ᴴ * z t = z t * (L k)ᴴ)
    (htr : trace (z 0 * ρ) = 0) :
    ∀ (n : ℕ) (t : ℝ), 0 ≤ t → trace ((comutadorL H ^ n) (z t) * ρ) = 0 ∧
      ∀ k, L k * (comutadorL H ^ n) (z t) = (comutadorL H ^ n) (z t) * L k ∧
        (L k)ᴴ * (comutadorL H ^ n) (z t) = (comutadorL H ^ n) (z t) * (L k)ᴴ := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.entrada_menor_que_norma` (proof elided · prova elidida)

```lean
theorem entrada_menor_que_norma (Y : ι → ι → ℂ) (p q : ι) : ‖Y p q‖ ≤ ‖Y‖ := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.a_media_nula_tende_a_zero` (proof elided · prova elidida)

> ★★★ MÉDIA NULA TENDE A ZERO: com `Hᴴ = H`, `ρ` estacionário fiel de traço um e sem
>     esconderijo, toda solução de Heisenberg de média nula no estado tende a zero, entrada a
>     entrada.

```lean
theorem a_media_nula_tende_a_zero (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef)
    (hρt : trace ρ = 1) (hst : lind H L ρ = 0) (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X)
    (h0 : trace (X 0 * ρ) = 0) (p q : ι) : Tendsto (fun t => X t p q) atTop (𝓝 0) := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.frigerio_na_imagem_de_heisenberg` (proof elided · prova elidida)

> ★★★ FRIGERIO NA IMAGEM DE HEISENBERG: com `Hᴴ = H`, `ρ` estacionário fiel de traço um e sem
>     esconderijo, toda solução de `X' = lindDual X` tende a `tr(X(0)·ρ)·1`, entrada a entrada.

```lean
theorem frigerio_na_imagem_de_heisenberg (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef)
    (hρt : trace ρ = 1) (hst : lind H L ρ = 0) (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X)
    (p q : ι) :
    Tendsto (fun t => X t p q) atTop (𝓝 ((trace (X 0 * ρ) • (1 : Matrix ι ι ℂ)) p q)) := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.frigerio_spohn` (proof elided · prova elidida)

> ★★★★ FRIGERIO–SPOHN (finito): `H` autoadjunto, saltos QUAISQUER, `ρ` estacionário fiel de
>     traço um, sem esconderijo ⇒ toda solução de `σ' = lind σ` tende a `tr σ(0)·ρ`.

```lean
theorem frigerio_spohn (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hρt : trace ρ = 1)
    (hst : lind H L ρ = 0) (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop (𝓝 ((trace (σ 0) • ρ) p q)) := …
```

**theorem** `TGLExt.OConvergenciaDeFrigerio.com_estado_fiel_converge_sse_sem_esconderijo` (proof elided · prova elidida)

> ★★★★ Havendo estado estacionário fiel `ρ` de traço um: toda solução tende a `tr σ(0)·ρ`
>     SE E SOMENTE SE não há esconderijo.

```lean
theorem com_estado_fiel_converge_sse_sem_esconderijo (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hρt : trace ρ = 1)
    (hst : lind H L ρ = 0) :
    (∀ σ : ℝ → Matrix ι ι ℂ, Solucao H L σ → ∀ p q,
      Tendsto (fun t => σ t p q) atTop (𝓝 ((trace (σ 0) • ρ) p q))) ↔ SemEsconderijo H L := …
```

### `TGLExt.OCorteEAPerdaControlada` · v421 · 39 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OCorteEAPerdaControlada.lean)

> # O corte idempotente: `C² = C` e a perda controlada
>
> Leitura [ONTO]: `C = 1 − P_reflexo`, com `C² = C`. A idempotência é a forma algébrica do
> autocontrole: não reler o que já foi lido. O corte poderia ser não idempotente (reler e mudar de
> novo, e de novo), e aí as releituras divergiriam ou se apagariam. `C² = C` é o que impede a leitura
> de virar ruído. O Lindblad com `L = √betatgl · C` é perda controlada, não perda qualquer. A perda
> controlada é o mecanismo, não o acidente, da convergência ao atrator.
>
> Sobre `OSemigrupoDeLindbladDaFronteira`, `OGravitonEAImagemDaLeitura`,
> `AMaquinaEOGeradorImpresso` e `OAtratorSemEsconderijo`.
>
> * ★★★ `a_perda_controlada_sse_o_corte_e_idempotente`: para `C` autoadjunto e `s ≠ 0`, o gerador do
>   salto `L = s·C` é uma leitura com taxa (`geradorDe L ρ = κ·(leituraDe C ρ − ρ)` com `κ ≠ 0`,
>   para todo `ρ`) se e somente se `C² = C`. Com o corte idempotente, `κ = s²/2`; com
>   `s = √betatgl` e `betatgl > 0`, `κ = betatgl/2`.
> * ★ `o_autocontrole`: com `C² = C`, `leituraDe C (leituraDe C ρ) = leituraDe C ρ` (reler não muda).
> * ★★★ PAREDE, no corte escalar `c·1`: a releitura é `ρ ↦ (c² + (1 − c)²)·ρ`. Em índice não vazio
>   ela só não muda ao reler se `c² = c` (`o_corte_escalar_so_releu_sem_mudar_se_idempotente`), e com
>   `c² ≠ c` a potência `qᵏ`, `q = c² + (1 − c)²`, diverge (`c ∉ [0, 1]`) ou tende a zero
>   (`0 < c < 1`) (`sem_idempotencia_a_releitura_diverge_ou_apaga`).
> * ★★ `o_lindblad_preserva_o_traco`: `tr(geradorDe L ρ) = 0` para todo salto `L`, idempotente ou não.
> * ★★★ `a_perda_controlada_converge_ao_atrator`: com `C² = C`, `Cᴴ = C` e `betatgl > 0`, o
>   transporte do salto `√betatgl·C` parte de `ρ`, resolve a equação mestra em todo tempo, é
>   `leituraDe C ρ + e^{−t·betatgl/2}·(ρ − leituraDe C ρ)`, tende à leitura, e a leitura é
>   estacionária.
> * ★★ `a_perda_e_so_da_coerencia` e `o_outro_canto_fica`: com `C² = C`, os dois cantos `C ρ C` e
>   `(1 − C) ρ (1 − C)` não se movem em tempo nenhum: a perda é só a coerência entre eles.
>
> No psíon com as duas leituras:
>
> * ★★★★ `as_duas_leituras_convergem_ao_um_absoluto`: com `betatgl > 0` e `tr ρ = 1`, o transporte
>   explícito `fluxoDasDuas` do gerador `gerImp Pz + gerImp Px` parte de `ρ`, resolve a equação
>   mestra em todo tempo, tende a `½·1` em cada entrada, e `½·1` é o único estacionário de traço um.
>   As coordenadas `σ_z`, `σ_x` decaem com `e^{−betatgl·t}` e a coordenada antissimétrica com
>   `e^{−2·betatgl·t}`.
>
> A unicidade da solução da equação mestra é teorema em `ACosturaDaEquacaoMestra`. A convergência
> em dimensão finita qualquer, com `H` e saltos autoadjuntos sem esconderijo, é teorema em
> `AConvergenciaSemEsconderijo` (aqui: um corte, ou as duas leituras do psíon); com saltos
> quaisquer e estado estacionário fiel, em `OConvergenciaDeFrigerio`.
> A fronteira não é tocada: [OPEN]. Sem sorry, sem axiom.

**def** `TGLExt.OCorteEAPerdaControlada.saltoDoCorte`

> O SALTO DO CORTE: `L = √betatgl · C`.

```lean
noncomputable def saltoDoCorte (betatgl : ℝ) (C : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  ((Real.sqrt betatgl : ℝ) : ℂ) • C
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_salto_do_corte_e_o_do_kernel` (proof elided · prova elidida)

> O salto do corte é o salto de dois níveis do kernel, com `a = √betatgl` e `b = 0`.

```lean
theorem o_salto_do_corte_e_o_do_kernel (betatgl : ℝ) (C : Matrix ι ι ℂ) :
    saltoDoCorte betatgl C = saltoDe C (Real.sqrt betatgl) 0 := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_salto_real_e_autoadjunto` (proof elided · prova elidida)

> Um corte autoadjunto com taxa real é autoadjunto.

```lean
theorem o_salto_real_e_autoadjunto (C : Matrix ι ι ℂ) (hH : Cᴴ = C) (s : ℝ) :
    ((s : ℂ) • C)ᴴ = (s : ℂ) • C := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_gerador_do_corte` (proof elided · prova elidida)

> O Lindblad do salto `s·C`, com `C` autoadjunto.

```lean
theorem o_gerador_do_corte (C : Matrix ι ι ℂ) (hH : Cᴴ = C) (s : ℝ) (ρ : Matrix ι ι ℂ) :
    geradorDe ((s : ℂ) • C) ρ
      = ((s ^ 2 : ℝ) : ℂ) • (C * ρ * C - (1 / 2 : ℂ) • (C * C * ρ + ρ * (C * C))) := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.a_leitura_menos_o_estado` (proof elided · prova elidida)

> A leitura menos o estado, para qualquer `C`.

```lean
theorem a_leitura_menos_o_estado (C ρ : Matrix ι ι ℂ) :
    leituraDe C ρ - ρ = (2 : ℂ) • (C * ρ * C) - (C * ρ + ρ * C) := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_corte_nao_move_a_identidade` (proof elided · prova elidida)

> O corte autoadjunto nunca move a identidade.

```lean
theorem o_corte_nao_move_a_identidade (C : Matrix ι ι ℂ) (hH : Cᴴ = C) (s : ℝ) :
    geradorDe ((s : ℂ) • C) 1 = 0 := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.a_leitura_da_identidade` (proof elided · prova elidida)

> A leitura da identidade mede o defeito de idempotência: `leitura_C 1 − 1 = 2·(C² − C)`.

```lean
theorem a_leitura_da_identidade (C : Matrix ι ι ℂ) :
    leituraDe C 1 - 1 = (2 : ℂ) • (C * C - C) := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_gerador_do_corte_idempotente` (proof elided · prova elidida)

> Com o corte idempotente, o Lindblad é a leitura com a taxa `s²/2`.

```lean
theorem o_gerador_do_corte_idempotente (C : Matrix ι ι ℂ) (hC : C * C = C) (hH : Cᴴ = C)
    (s : ℝ) (ρ : Matrix ι ι ℂ) :
    geradorDe ((s : ℂ) • C) ρ = ((s ^ 2 / 2 : ℝ) : ℂ) • (leituraDe C ρ - ρ) := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.a_perda_controlada_sse_o_corte_e_idempotente` (proof elided · prova elidida)

> ★★★ A PERDA CONTROLADA É O CORTE IDEMPOTENTE: o Lindblad de `s·C` (`C` autoadjunto, `s ≠ 0`)
>     é uma leitura com taxa não nula se e somente se `C² = C`.

```lean
theorem a_perda_controlada_sse_o_corte_e_idempotente (C : Matrix ι ι ℂ) (hH : Cᴴ = C)
    (s : ℝ) (hs : s ≠ 0) :
    (∃ κ : ℂ, κ ≠ 0 ∧ ∀ ρ, geradorDe ((s : ℂ) • C) ρ = κ • (leituraDe C ρ - ρ)) ↔
      C * C = C := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_autocontrole` (proof elided · prova elidida)

> ★ O AUTOCONTROLE: com `C² = C`, reler o que já foi lido não muda nada.

```lean
theorem o_autocontrole (C : Matrix ι ι ℂ) (hC : C * C = C) (ρ : Matrix ι ι ℂ) :
    leituraDe C (leituraDe C ρ) = leituraDe C ρ := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.a_leitura_do_corte_escalar` (proof elided · prova elidida)

> A leitura do corte escalar `c·1` multiplica o estado por `c² + (1 − c)²`.

```lean
theorem a_leitura_do_corte_escalar (c : ℝ) (ρ : Matrix ι ι ℂ) :
    leituraDe ((c : ℂ) • (1 : Matrix ι ι ℂ)) ρ = ((c ^ 2 + (1 - c) ^ 2 : ℝ) : ℂ) • ρ := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.a_releitura_do_corte_escalar` (proof elided · prova elidida)

> A releitura do corte escalar, `k` vezes.

```lean
theorem a_releitura_do_corte_escalar (c : ℝ) (ρ : Matrix ι ι ℂ) (k : ℕ) :
    (leituraDe ((c : ℂ) • (1 : Matrix ι ι ℂ)))^[k] ρ
      = (((c ^ 2 + (1 - c) ^ 2) ^ k : ℝ) : ℂ) • ρ := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_traco_da_releitura` (proof elided · prova elidida)

> O traço da releitura escalar: `(c² + (1 − c)²)ᵏ · tr ρ`.

```lean
theorem o_traco_da_releitura (c : ℝ) (ρ : Matrix ι ι ℂ) (k : ℕ) :
    trace ((leituraDe ((c : ℂ) • (1 : Matrix ι ι ℂ)))^[k] ρ)
      = (((c ^ 2 + (1 - c) ^ 2) ^ k : ℝ) : ℂ) * trace ρ := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_fator_e_positivo` (proof elided · prova elidida)

> O fator da releitura escalar é sempre positivo.

```lean
theorem o_fator_e_positivo (c : ℝ) : 0 < c ^ 2 + (1 - c) ^ 2 := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_corte_escalar_so_releu_sem_mudar_se_idempotente` (proof elided · prova elidida)

> ★★ O corte escalar só relê sem mudar se for idempotente.

```lean
theorem o_corte_escalar_so_releu_sem_mudar_se_idempotente [Nonempty ι] (c : ℝ) :
    (∀ ρ : Matrix ι ι ℂ, leituraDe ((c : ℂ) • 1) (leituraDe ((c : ℂ) • 1) ρ)
        = leituraDe ((c : ℂ) • 1) ρ) ↔ c * c = c := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.sem_idempotencia_a_releitura_diverge_ou_apaga` (proof elided · prova elidida)

> ★★★ PAREDE (corte escalar `c·1`): com `c² ≠ c`, o fator `q = c² + (1 − c)²` das releituras é
>     `≠ 1`: ou `q > 1` e `qᵏ → ∞`, ou `q < 1` e `qᵏ → 0`.

```lean
theorem sem_idempotencia_a_releitura_diverge_ou_apaga (c : ℝ) (hc : c * c ≠ c) :
    (1 < c ^ 2 + (1 - c) ^ 2 ∧
        Tendsto (fun k : ℕ => (c ^ 2 + (1 - c) ^ 2) ^ k) atTop atTop) ∨
      (c ^ 2 + (1 - c) ^ 2 < 1 ∧
        Tendsto (fun k : ℕ => (c ^ 2 + (1 - c) ^ 2) ^ k) atTop (𝓝 0)) := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_lindblad_preserva_o_traco` (proof elided · prova elidida)

> ★★ O GERADOR TEM TRAÇO NULO, idempotente ou não: `tr(geradorDe L ρ) = 0` para todo salto `L`.

```lean
theorem o_lindblad_preserva_o_traco (L ρ : Matrix ι ι ℂ) : trace (geradorDe L ρ) = 0 := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.a_perda_controlada_converge_ao_atrator` (proof elided · prova elidida)

> ★★★ A PERDA CONTROLADA CONVERGE AO ATRATOR: com `C² = C`, `Cᴴ = C` e `betatgl > 0`, o
>     transporte do salto `√betatgl · C` parte de `ρ`, resolve a equação mestra em todo tempo, decai
>     com `e^{−t·betatgl/2}`, tende à leitura, e a leitura é estacionária.

```lean
theorem a_perda_controlada_converge_ao_atrator (C : Matrix ι ι ℂ) (hC : C * C = C)
    (hH : Cᴴ = C) (betatgl : ℝ) (hb : 0 < betatgl) (ρ : Matrix ι ι ℂ) :
    fluxoDe C (Real.sqrt betatgl) 0 0 ρ = ρ ∧
      (∀ (t : ℝ) (p q : ι), HasDerivAt (fun s => fluxoDe C (Real.sqrt betatgl) 0 s ρ p q)
        (geradorDe (saltoDoCorte betatgl C) (fluxoDe C (Real.sqrt betatgl) 0 t ρ) p q) t) ∧
      (∀ t : ℝ, fluxoDe C (Real.sqrt betatgl) 0 t ρ
        = leituraDe C ρ + ((Real.exp (-(t * (betatgl / 2))) : ℝ) : ℂ) • (ρ - leituraDe C ρ)) ∧
      (∀ p q : ι, Tendsto (fun t => fluxoDe C (Real.sqrt betatgl) 0 t ρ p q) atTop
        (𝓝 (leituraDe C ρ p q))) ∧
      geradorDe (saltoDoCorte betatgl C) (leituraDe C ρ) = 0 := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.a_perda_e_so_da_coerencia` (proof elided · prova elidida)

> ★★ A PERDA É SÓ DA COERÊNCIA: com `C² = C`, o canto `C ρ C` não se move em tempo nenhum.

```lean
theorem a_perda_e_so_da_coerencia (C : Matrix ι ι ℂ) (hC : C * C = C) (a b t : ℝ)
    (ρ : Matrix ι ι ℂ) : C * fluxoDe C a b t ρ * C = C * ρ * C := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_outro_canto_fica` (proof elided · prova elidida)

> ★★ O outro canto `(1 − C) ρ (1 − C)` também não se move.

```lean
theorem o_outro_canto_fica (C : Matrix ι ι ℂ) (hC : C * C = C) (a b t : ℝ)
    (ρ : Matrix ι ι ℂ) :
    (1 - C) * fluxoDe C a b t ρ * (1 - C) = (1 - C) * ρ * (1 - C) := …
```

**def** `TGLExt.OCorteEAPerdaControlada.sz`

> `σ_z`.

```lean
noncomputable def sz : Matrix Bool Bool ℂ :=
  Matrix.of (fun i j => if i = j then (if i = false then 1 else -1) else 0)
```

**def** `TGLExt.OCorteEAPerdaControlada.sx`

> `σ_x`.

```lean
noncomputable def sx : Matrix Bool Bool ℂ := Matrix.of (fun i j => if i = j then 0 else 1)
```

**def** `TGLExt.OCorteEAPerdaControlada.sa`

> A parte antissimétrica `i·σ_y`.

```lean
noncomputable def sa : Matrix Bool Bool ℂ :=
  Matrix.of (fun i j => if i = j then 0 else (if i = false then 1 else -1))
```

**def** `TGLExt.OCorteEAPerdaControlada.cz`

> A coordenada `σ_z`.

```lean
noncomputable def cz (ρ : Matrix Bool Bool ℂ) : ℂ := (ρ false false - ρ true true) / 2
```

**def** `TGLExt.OCorteEAPerdaControlada.cx`

> A coordenada `σ_x`.

```lean
noncomputable def cx (ρ : Matrix Bool Bool ℂ) : ℂ := (ρ false true + ρ true false) / 2
```

**def** `TGLExt.OCorteEAPerdaControlada.ca`

> A coordenada antissimétrica.

```lean
noncomputable def ca (ρ : Matrix Bool Bool ℂ) : ℂ := (ρ false true - ρ true false) / 2
```

**theorem** `TGLExt.OCorteEAPerdaControlada.decomposicao` (proof elided · prova elidida)

> Todo estado do psíon é a luz mais as três coordenadas.

```lean
theorem decomposicao (ρ : Matrix Bool Bool ℂ) :
    ρ = (trace ρ / 2) • (1 : Matrix Bool Bool ℂ) + cz ρ • sz + cx ρ • sx + ca ρ • sa := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_gerador_das_duas_leituras` (proof elided · prova elidida)

> O gerador das duas leituras em coordenadas: `σ_z` e `σ_x` decaem com `betatgl`, a parte
>     antissimétrica com `2·betatgl`.

```lean
theorem o_gerador_das_duas_leituras (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix Bool Bool ℂ) :
    gerImp Pz betatgl ρ + gerImp Px betatgl ρ
      = (-(betatgl : ℂ) * cz ρ) • sz + (-(betatgl : ℂ) * cx ρ) • sx
        + (-(2 * (betatgl : ℂ)) * ca ρ) • sa := …
```

**def** `TGLExt.OCorteEAPerdaControlada.fluxoDasDuas`

> O transporte explícito das duas leituras.

```lean
noncomputable def fluxoDasDuas (betatgl t : ℝ) (ρ : Matrix Bool Bool ℂ) : Matrix Bool Bool ℂ :=
  (trace ρ / 2) • (1 : Matrix Bool Bool ℂ)
    + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • (cz ρ • sz + cx ρ • sx)
    + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) • (ca ρ • sa)
```

**theorem** `TGLExt.OCorteEAPerdaControlada.fluxoDasDuas_apply` (proof elided · prova elidida)

```lean
theorem fluxoDasDuas_apply (betatgl t : ℝ) (ρ : Matrix Bool Bool ℂ) (i j : Bool) :
    fluxoDasDuas betatgl t ρ i j
      = trace ρ / 2 * (1 : Matrix Bool Bool ℂ) i j
        + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) * (cz ρ * sz i j + cx ρ * sx i j)
        + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) * (ca ρ * sa i j) := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.fluxoDasDuas_zero` (proof elided · prova elidida)

```lean
theorem fluxoDasDuas_zero (betatgl : ℝ) (ρ : Matrix Bool Bool ℂ) : fluxoDasDuas betatgl 0 ρ = ρ := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.cz_fluxo` (proof elided · prova elidida)

```lean
theorem cz_fluxo (betatgl t : ℝ) (ρ : Matrix Bool Bool ℂ) :
    cz (fluxoDasDuas betatgl t ρ) = ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) * cz ρ := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.cx_fluxo` (proof elided · prova elidida)

```lean
theorem cx_fluxo (betatgl t : ℝ) (ρ : Matrix Bool Bool ℂ) :
    cx (fluxoDasDuas betatgl t ρ) = ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) * cx ρ := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.ca_fluxo` (proof elided · prova elidida)

```lean
theorem ca_fluxo (betatgl t : ℝ) (ρ : Matrix Bool Bool ℂ) :
    ca (fluxoDasDuas betatgl t ρ) = ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) * ca ρ := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.deriv_exp_neg` (proof elided · prova elidida)

> A derivada do decaimento exponencial.

```lean
theorem deriv_exp_neg (c t : ℝ) :
    HasDerivAt (fun s : ℝ => ((Real.exp (-(c * s)) : ℝ) : ℂ))
      (((Real.exp (-(c * t)) * -c : ℝ)) : ℂ) t := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.tende_exp` (proof elided · prova elidida)

> O decaimento exponencial tende a zero.

```lean
theorem tende_exp (c : ℝ) (hc : 0 < c) :
    Tendsto (fun s : ℝ => ((Real.exp (-(c * s)) : ℝ) : ℂ)) atTop (𝓝 0) := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.o_fluxo_das_duas_resolve` (proof elided · prova elidida)

> ★★ O transporte das duas leituras resolve a equação mestra em todo tempo.

```lean
theorem o_fluxo_das_duas_resolve (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : Matrix Bool Bool ℂ)
    (t : ℝ) (i j : Bool) :
    HasDerivAt (fun s => fluxoDasDuas betatgl s ρ i j)
      ((gerImp Pz betatgl (fluxoDasDuas betatgl t ρ)
        + gerImp Px betatgl (fluxoDasDuas betatgl t ρ)) i j) t := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.as_duas_leituras_tendem_a_luz` (proof elided · prova elidida)

> ★★ O transporte das duas leituras tende à luz `(tr ρ / 2)·1`.

```lean
theorem as_duas_leituras_tendem_a_luz (betatgl : ℝ) (hb : 0 < betatgl) (ρ : Matrix Bool Bool ℂ)
    (i j : Bool) :
    Tendsto (fun t => fluxoDasDuas betatgl t ρ i j) atTop
      (𝓝 (((trace ρ / 2) • (1 : Matrix Bool Bool ℂ)) i j)) := …
```

**theorem** `TGLExt.OCorteEAPerdaControlada.as_duas_leituras_convergem_ao_um_absoluto` (proof elided · prova elidida)

> ★★★★ AS DUAS LEITURAS CONVERGEM AO UM ABSOLUTO: com `betatgl > 0` e `tr ρ = 1`, o transporte
>     das duas leituras parte de `ρ`, resolve a equação mestra em todo tempo, tende a `½·1`, e
>     `½·1` é o único estacionário de traço um.

```lean
theorem as_duas_leituras_convergem_ao_um_absoluto (betatgl : ℝ) (hb : 0 < betatgl)
    (ρ : Matrix Bool Bool ℂ) (hρ : trace ρ = 1) :
    fluxoDasDuas betatgl 0 ρ = ρ ∧
      (∀ (t : ℝ) (i j : Bool), HasDerivAt (fun s => fluxoDasDuas betatgl s ρ i j)
        ((gerImp Pz betatgl (fluxoDasDuas betatgl t ρ)
          + gerImp Px betatgl (fluxoDasDuas betatgl t ρ)) i j) t) ∧
      (∀ i j : Bool, Tendsto (fun t => fluxoDasDuas betatgl t ρ i j) atTop
        (𝓝 (umAbsoluto i j))) ∧
      (∀ σ : Matrix Bool Bool ℂ, gerImp Pz betatgl σ + gerImp Px betatgl σ = 0 →
        trace σ = 1 → σ = umAbsoluto) := …
```

