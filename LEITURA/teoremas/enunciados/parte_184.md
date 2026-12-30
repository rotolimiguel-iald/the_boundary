<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 184 of 224 · parte 184 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_183.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_185.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.AEntropiaRelativa` · v421 · 48 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEntropiaRelativa.lean)

> # A entropia relativa e a desigualdade de Lindblad
>
> A entropia relativa `S(ρ‖σ) = Re tr(ρ (log ρ − log σ))` é a parte real de
> `ModularRemainderDensity.relativeEntropy`, de `TGLExt.ModularRemainderDensity`. Aqui se prova que
> um transporte com forma de Kraus que guarda o traço não a aumenta, para `ρ ≥ 0`, `σ > 0` e a
> imagem de `σ` positiva definida. O caminho é variacional: `S` é o limite de uma primitiva em `t`,
> e a derivada da primitiva é o supremo de sondas lineares no par `(ρ, σ)`. Um transporte leva cada
> sonda numa sonda do par de partida (Kadison–Schwarz), e por isso o supremo não cresce.
>
> * ★ `a_forma_espectral`: `S(ρ‖σ) = ∑ |⟨v_j,u_i⟩|² · p_i (log p_i − log q_j)`.
> * ★★ `klein`, `a_entropia_relativa_nao_e_negativa` e ★★★ `a_entropia_relativa_so_se_anula_no_proprio`.
> * ★★ `a_sonda_fica_abaixo`, `uma_sonda_chega_la`; ★★★ `o_criterio_das_sondas`.
> * ★★★★ `o_transporte_nao_aumenta_a_entropia`: para todo mapa com forma de Kraus que guarda o
>   traço, com `ρ ≥ 0`, `σ > 0` e a imagem de `σ` positiva definida
>   [KNOWN: Lindblad 1975; Uhlmann 1977].
> * ★★ `a_cota_por_cima` e ★★★ `no_proprio_estado_a_entropia_vai_a_zero`: com `σ > 0`, `ρ_a ≥ 0` e
>   `tr ρ_a = tr σ`, `ρ_a → σ` obriga `S(ρ_a‖σ) → 0`.
>
> Dimensão finita, estados fiéis onde o logaritmo pede. `AFronteira` não é tocada.
> Sem sorry, sem axiom.

**def** `TGLExt.AEntropiaRelativa.entropiaRelativa`

> A entropia relativa `S(ρ‖σ) = Re tr(ρ (log ρ − log σ))`: a parte real de
>     `ModularRemainderDensity.relativeEntropy`, de `TGLExt.ModularRemainderDensity`.

```lean
noncomputable def entropiaRelativa (ρ σ : Matrix ι ι ℂ) : ℝ :=
  (ModularRemainderDensity.relativeEntropy ρ σ).re
```

**def** `TGLExt.AEntropiaRelativa.base`

> A base própria de uma matriz autoadjunta, como matriz.

```lean
noncomputable def base {A : Matrix ι ι ℂ} (hA : A.IsHermitian) : Matrix ι ι ℂ :=
  (hA.eigenvectorUnitary : Matrix ι ι ℂ)
```

**theorem** `TGLExt.AEntropiaRelativa.base_adj_mul` (proof elided · prova elidida)

```lean
theorem base_adj_mul {A : Matrix ι ι ℂ} (hA : A.IsHermitian) : (base hA)ᴴ * base hA = 1 := …
```

**theorem** `TGLExt.AEntropiaRelativa.base_mul_adj` (proof elided · prova elidida)

```lean
theorem base_mul_adj {A : Matrix ι ι ℂ} (hA : A.IsHermitian) : base hA * (base hA)ᴴ = 1 := …
```

**def** `TGLExt.AEntropiaRelativa.dg`

> A matriz diagonal real.

```lean
noncomputable def dg (a : ι → ℝ) : Matrix ι ι ℂ := diagonal fun i => ((a i : ℝ) : ℂ)
```

**theorem** `TGLExt.AEntropiaRelativa.na_base` (proof elided · prova elidida)

```lean
theorem na_base {A : Matrix ι ι ℂ} (hA : A.IsHermitian) :
    A = base hA * dg hA.eigenvalues * (base hA)ᴴ := …
```

**theorem** `TGLExt.AEntropiaRelativa.funcao_na_base` (proof elided · prova elidida)

```lean
theorem funcao_na_base {A : Matrix ι ι ℂ} (hA : A.IsHermitian) (f : ℝ → ℝ) :
    cfc f A = base hA * dg (fun i => f (hA.eigenvalues i)) * (base hA)ᴴ := …
```

**def** `TGLExt.AEntropiaRelativa.passagem`

> O peso da passagem da base de `ρ` para a base de `σ`: `|⟨v_j, u_i⟩|²`.

```lean
noncomputable def passagem {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    Matrix ι ι ℂ := (base hσ)ᴴ * base hρ
```

**theorem** `TGLExt.AEntropiaRelativa.passagem_adj_mul` (proof elided · prova elidida)

```lean
theorem passagem_adj_mul {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    (passagem hρ hσ)ᴴ * passagem hρ hσ = 1 := …
```

**theorem** `TGLExt.AEntropiaRelativa.passagem_mul_adj` (proof elided · prova elidida)

```lean
theorem passagem_mul_adj {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    passagem hρ hσ * (passagem hρ hσ)ᴴ = 1 := …
```

**theorem** `TGLExt.AEntropiaRelativa.soma_dos_pesos` (proof elided · prova elidida)

> Os pesos somam um em cada coluna.

```lean
theorem soma_dos_pesos {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) (i : ι) :
    ∑ j, Complex.normSq (passagem hρ hσ j i) = 1 := …
```

**theorem** `TGLExt.AEntropiaRelativa.soma_dos_pesos'` (proof elided · prova elidida)

> Os pesos somam um em cada linha.

```lean
theorem soma_dos_pesos' {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) (j : ι) :
    ∑ i, Complex.normSq (passagem hρ hσ j i) = 1 := …
```

**theorem** `TGLExt.AEntropiaRelativa.traco_nas_duas_bases` (proof elided · prova elidida)

> O traço do produto lido nas duas bases.

```lean
theorem traco_nas_duas_bases {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian)
    (a b : ι → ℝ) :
    (trace (base hρ * dg a * (base hρ)ᴴ * (base hσ * dg b * (base hσ)ᴴ))).re
      = ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i) * (a i * b j) := …
```

**theorem** `TGLExt.AEntropiaRelativa.traco_real` (proof elided · prova elidida)

> O traço real de `ρ` é a soma dos valores próprios.

```lean
theorem traco_real {ρ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) :
    (trace ρ).re = ∑ i, hρ.eigenvalues i := …
```

**theorem** `TGLExt.AEntropiaRelativa.dg_mul` (proof elided · prova elidida)

```lean
theorem dg_mul (a b : ι → ℝ) : dg a * dg b = dg (fun i => a i * b i) := …
```

**theorem** `TGLExt.AEntropiaRelativa.a_forma_espectral` (proof elided · prova elidida)

> ★ A FORMA ESPECTRAL: `S(ρ‖σ) = ∑ |⟨v_j,u_i⟩|² · p_i (log p_i − log q_j)`.

```lean
theorem a_forma_espectral {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    entropiaRelativa ρ σ = ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i)
      * (hρ.eigenvalues i * (Real.log (hρ.eigenvalues i) - Real.log (hσ.eigenvalues j))) := …
```

**theorem** `TGLExt.AEntropiaRelativa.klein_escalar` (proof elided · prova elidida)

> `p log(p/q) ≥ p − q`, com igualdade só em `p = q`.

```lean
theorem klein_escalar {p q : ℝ} (hp : 0 ≤ p) (hq : 0 < q) :
    p - q ≤ p * (Real.log p - Real.log q) := …
```

**theorem** `TGLExt.AEntropiaRelativa.klein_escalar_igual` (proof elided · prova elidida)

```lean
theorem klein_escalar_igual {p q : ℝ} (hp : 0 ≤ p) (hq : 0 < q)
    (h : p * (Real.log p - Real.log q) = p - q) : p = q := …
```

**theorem** `TGLExt.AEntropiaRelativa.diferenca_dos_tracos` (proof elided · prova elidida)

> A diferença dos traços na forma espectral.

```lean
theorem diferenca_dos_tracos {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i) * (hρ.eigenvalues i - hσ.eigenvalues j)
      = (trace ρ).re - (trace σ).re := …
```

**theorem** `TGLExt.AEntropiaRelativa.klein` (proof elided · prova elidida)

> ★★ KLEIN: `S(ρ‖σ) ≥ tr ρ − tr σ`; com o mesmo traço, `S(ρ‖σ) ≥ 0`.

```lean
theorem klein {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (hσ : σ.PosDef) :
    (trace ρ).re - (trace σ).re ≤ entropiaRelativa ρ σ := …
```

**theorem** `TGLExt.AEntropiaRelativa.a_entropia_relativa_nao_e_negativa` (proof elided · prova elidida)

```lean
theorem a_entropia_relativa_nao_e_negativa {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) (ht : trace ρ = trace σ) : 0 ≤ entropiaRelativa ρ σ := …
```

**theorem** `TGLExt.AEntropiaRelativa.a_entropia_relativa_so_se_anula_no_proprio` (proof elided · prova elidida)

> ★★★ Com o mesmo traço, `S(ρ‖σ) = 0` se e somente se `ρ = σ`.

```lean
theorem a_entropia_relativa_so_se_anula_no_proprio {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) (ht : trace ρ = trace σ) : entropiaRelativa ρ σ = 0 ↔ ρ = σ := …
```

**def** `TGLExt.AEntropiaRelativa.sonda`

> O funcional linear no par `(ρ, σ)`: `2 Re tr(Xᴴρ) − t·Re tr(XᴴXρ) − Re tr(XXᴴσ)`.

```lean
noncomputable def sonda (t : ℝ) (X ρ σ : Matrix ι ι ℂ) : ℝ :=
  2 * (trace (Xᴴ * ρ)).re - t * (trace (Xᴴ * X * ρ)).re - (trace (X * Xᴴ * σ)).re
```

**def** `TGLExt.AEntropiaRelativa.resolvida`

> O valor do supremo: `∑ |⟨v_j,u_i⟩|² p_i² / (t p_i + q_j)`.

```lean
noncomputable def resolvida (t : ℝ) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian)
    (hσ : σ.IsHermitian) : ℝ :=
  ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i)
    * (hρ.eigenvalues i ^ 2 / (t * hρ.eigenvalues i + hσ.eigenvalues j))
```

**theorem** `TGLExt.AEntropiaRelativa.a_sonda_nas_duas_bases` (proof elided · prova elidida)

> A sonda escrita nas duas bases, com `X = V Y Uᴴ`.

```lean
theorem a_sonda_nas_duas_bases (t : ℝ) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian)
    (hσ : σ.IsHermitian) (Y : Matrix ι ι ℂ) :
    sonda t (base hσ * Y * (base hρ)ᴴ) ρ σ
      = ∑ j, ∑ i, (2 * ((starRingEnd ℂ) (Y j i) * passagem hρ hσ j i).re * hρ.eigenvalues i
          - (t * hρ.eigenvalues i + hσ.eigenvalues j) * Complex.normSq (Y j i)) := …
```

**theorem** `TGLExt.AEntropiaRelativa.toda_matriz_nas_duas_bases` (proof elided · prova elidida)

> Todo `X` é da forma `V Y Uᴴ`.

```lean
theorem toda_matriz_nas_duas_bases {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian)
    (hσ : σ.IsHermitian) (X : Matrix ι ι ℂ) :
    X = base hσ * ((base hσ)ᴴ * X * base hρ) * (base hρ)ᴴ := …
```

**theorem** `TGLExt.AEntropiaRelativa.quadrado_completo` (proof elided · prova elidida)

> O quadrado completo, termo a termo.

```lean
theorem quadrado_completo {p d : ℝ} (hd : 0 < d) (y w : ℂ) :
    2 * ((starRingEnd ℂ) y * w).re * p - d * Complex.normSq y
      = Complex.normSq w * (p ^ 2 / d) - d * Complex.normSq (y - ((p / d : ℝ) : ℂ) * w) := …
```

**theorem** `TGLExt.AEntropiaRelativa.a_sonda_fica_abaixo` (proof elided · prova elidida)

> ★★ Toda sonda fica abaixo do valor resolvido.

```lean
theorem a_sonda_fica_abaixo (t : ℝ) (ht : 0 ≤ t) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) (X : Matrix ι ι ℂ) : sonda t X ρ σ ≤ resolvida t hρ.1 hσ.1 := …
```

**theorem** `TGLExt.AEntropiaRelativa.uma_sonda_chega_la` (proof elided · prova elidida)

> ★★ E uma sonda chega lá.

```lean
theorem uma_sonda_chega_la (t : ℝ) (ht : 0 ≤ t) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) : ∃ X : Matrix ι ι ℂ, sonda t X ρ σ = resolvida t hρ.1 hσ.1 := …
```

**def** `TGLExt.AEntropiaRelativa.primitiva`

> A primitiva: `∑ |⟨v_j,u_i⟩|² p_i (log(R p_i + q_j) − log q_j)`.

```lean
noncomputable def primitiva (R : ℝ) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian)
    (hσ : σ.IsHermitian) : ℝ :=
  ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i)
    * (hρ.eigenvalues i * (Real.log (R * hρ.eigenvalues i + hσ.eigenvalues j)
      - Real.log (hσ.eigenvalues j)))
```

**theorem** `TGLExt.AEntropiaRelativa.a_primitiva_no_zero` (proof elided · prova elidida)

```lean
theorem a_primitiva_no_zero {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    primitiva 0 hρ hσ = 0 := …
```

**theorem** `TGLExt.AEntropiaRelativa.a_derivada_da_primitiva` (proof elided · prova elidida)

```lean
theorem a_derivada_da_primitiva (R : ℝ) (hR : 0 ≤ R) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) :
    HasDerivAt (fun r => primitiva r hρ.1 hσ.1) (resolvida R hρ.1 hσ.1) R := …
```

**theorem** `TGLExt.AEntropiaRelativa.limite_escalar` (proof elided · prova elidida)

```lean
theorem limite_escalar {p q : ℝ} (hp : 0 ≤ p) (hq : 0 < q) :
    Tendsto (fun R : ℝ => p * (Real.log (R * p + q) - Real.log q) - p * Real.log R) atTop
      (𝓝 (p * (Real.log p - Real.log q))) := …
```

**theorem** `TGLExt.AEntropiaRelativa.a_entropia_e_o_limite_da_primitiva` (proof elided · prova elidida)

> ★★ `S(ρ‖σ)` é o limite da primitiva descontado `tr ρ · log R`.

```lean
theorem a_entropia_e_o_limite_da_primitiva {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) :
    Tendsto (fun R : ℝ => primitiva R hρ.1 hσ.1 - (trace ρ).re * Real.log R) atTop
      (𝓝 (entropiaRelativa ρ σ)) := …
```

**theorem** `TGLExt.AEntropiaRelativa.o_criterio_das_sondas` (proof elided · prova elidida)

> ★★★ O CRITÉRIO: se toda sonda do par `(ρ', σ')` é dominada por uma sonda do par `(ρ, σ)`
>     em todo `t ≥ 0`, e `tr ρ' = tr ρ`, então `S(ρ'‖σ') ≤ S(ρ‖σ)`.

```lean
theorem o_criterio_das_sondas {κ : Type} [Fintype κ] [DecidableEq κ] {ρ σ : Matrix ι ι ℂ}
    {ρ' σ' : Matrix κ κ ℂ} (hρ : ρ.PosSemidef) (hσ : σ.PosDef) (hρ' : ρ'.PosSemidef)
    (hσ' : σ'.PosDef) (htr : trace ρ' = trace ρ)
    (h : ∀ t : ℝ, 0 ≤ t → ∀ X : Matrix κ κ ℂ, ∃ Y : Matrix ι ι ℂ,
      sonda t X ρ' σ' ≤ sonda t Y ρ σ) :
    entropiaRelativa ρ' σ' ≤ entropiaRelativa ρ σ := …
```

**theorem** `TGLExt.AEntropiaRelativa.o_quadrado_no_estado_nao_e_negativo` (proof elided · prova elidida)

```lean
theorem o_quadrado_no_estado_nao_e_negativo {κ : Type*} [Fintype κ] {ρ : Matrix ι ι ℂ}
    (hρ : ρ.PosSemidef) (C : Matrix κ ι ℂ) : 0 ≤ (trace (Cᴴ * C * ρ)).re := …
```

**def** `TGLExt.AEntropiaRelativa.transporte`

> O transporte com forma de Kraus: `∑ K ρ Kᴴ`.

```lean
noncomputable def transporte (K : Fin m → Matrix κ ι ℂ) (ρ : Matrix ι ι ℂ) : Matrix κ κ ℂ :=
  ∑ k, K k * ρ * (K k)ᴴ
```

**def** `TGLExt.AEntropiaRelativa.transporteDual`

> O dual: `∑ Kᴴ X K`.

```lean
noncomputable def transporteDual (K : Fin m → Matrix κ ι ℂ) (X : Matrix κ κ ℂ) :
    Matrix ι ι ℂ := ∑ k, (K k)ᴴ * X * K k
```

**theorem** `TGLExt.AEntropiaRelativa.o_transporte_e_o_dual` (proof elided · prova elidida)

```lean
theorem o_transporte_e_o_dual (K : Fin m → Matrix κ ι ℂ) (ρ : Matrix ι ι ℂ)
    (X : Matrix κ κ ℂ) : trace (X * transporte K ρ) = trace (transporteDual K X * ρ) := …
```

**theorem** `TGLExt.AEntropiaRelativa.o_transporte_guarda_o_traco` (proof elided · prova elidida)

```lean
theorem o_transporte_guarda_o_traco (K : Fin m → Matrix κ ι ℂ) (hK : ∑ k, (K k)ᴴ * K k = 1)
    (ρ : Matrix ι ι ℂ) : trace (transporte K ρ) = trace ρ := …
```

**theorem** `TGLExt.AEntropiaRelativa.o_transporte_guarda_o_positivo` (proof elided · prova elidida)

```lean
theorem o_transporte_guarda_o_positivo (K : Fin m → Matrix κ ι ℂ) {ρ : Matrix ι ι ℂ}
    (hρ : ρ.PosSemidef) : (transporte K ρ).PosSemidef := …
```

**theorem** `TGLExt.AEntropiaRelativa.o_dual_do_transporte_guarda_o_adjunto` (proof elided · prova elidida)

```lean
theorem o_dual_do_transporte_guarda_o_adjunto (K : Fin m → Matrix κ ι ℂ) (X : Matrix κ κ ℂ) :
    transporteDual K Xᴴ = (transporteDual K X)ᴴ := …
```

**theorem** `TGLExt.AEntropiaRelativa.kadison_schwarz_com_resto` (proof elided · prova elidida)

> ★ Kadison–Schwarz com o resto escrito como soma de quadrados.

```lean
theorem kadison_schwarz_com_resto (K : Fin m → Matrix κ ι ℂ) (hK : ∑ k, (K k)ᴴ * K k = 1)
    (X : Matrix κ κ ℂ) :
    transporteDual K (Xᴴ * X) - (transporteDual K X)ᴴ * transporteDual K X
      = ∑ k, (X * K k - K k * transporteDual K X)ᴴ * (X * K k - K k * transporteDual K X) := …
```

**theorem** `TGLExt.AEntropiaRelativa.kadison_schwarz_no_estado` (proof elided · prova elidida)

```lean
theorem kadison_schwarz_no_estado (K : Fin m → Matrix κ ι ℂ) (hK : ∑ k, (K k)ᴴ * K k = 1)
    {ρ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (X : Matrix κ κ ℂ) :
    (trace ((transporteDual K X)ᴴ * transporteDual K X * ρ)).re
      ≤ (trace (Xᴴ * X * transporte K ρ)).re := …
```

**theorem** `TGLExt.AEntropiaRelativa.o_transporte_nao_aumenta_a_entropia` (proof elided · prova elidida)

> ★★★★ A DESIGUALDADE DE LINDBLAD [KNOWN: Lindblad 1975; Uhlmann 1977]: um transporte com forma
>     de Kraus que guarda o traço não aumenta a entropia relativa, para `ρ ≥ 0`, `σ > 0` e a imagem
>     de `σ` positiva definida.

```lean
theorem o_transporte_nao_aumenta_a_entropia (K : Fin m → Matrix κ ι ℂ)
    (hK : ∑ k, (K k)ᴴ * K k = 1) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (hσ : σ.PosDef)
    (hσ' : (transporte K σ).PosDef) :
    entropiaRelativa (transporte K ρ) (transporte K σ) ≤ entropiaRelativa ρ σ := …
```

**theorem** `TGLExt.AEntropiaRelativa.inversa_na_base` (proof elided · prova elidida)

> A inversa de uma matriz positiva definida na sua base.

```lean
theorem inversa_na_base {σ : Matrix ι ι ℂ} (hσ : σ.PosDef) :
    σ⁻¹ = base hσ.1 * dg (fun j => (hσ.1.eigenvalues j)⁻¹) * (base hσ.1)ᴴ := …
```

**theorem** `TGLExt.AEntropiaRelativa.a_cota_por_cima` (proof elided · prova elidida)

> ★★ A COTA POR CIMA: `S(ρ‖σ) ≤ Re tr(ρ ρ σ⁻¹) − tr ρ`.

```lean
theorem a_cota_por_cima {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (hσ : σ.PosDef) :
    entropiaRelativa ρ σ ≤ (trace (ρ * ρ * σ⁻¹)).re - (trace ρ).re := …
```

**theorem** `TGLExt.AEntropiaRelativa.no_proprio_estado_a_entropia_vai_a_zero` (proof elided · prova elidida)

> ★★★ Se `ρ_a → σ` entrada a entrada, com `ρ_a ≥ 0` e `tr ρ_a = tr σ`, então
>     `S(ρ_a‖σ) → 0`.

```lean
theorem no_proprio_estado_a_entropia_vai_a_zero {α : Type*} {l : Filter α}
    {σ : Matrix ι ι ℂ} (hσ : σ.PosDef) (r : α → Matrix ι ι ℂ) (hr : ∀ᶠ a in l, (r a).PosSemidef)
    (htr : ∀ᶠ a in l, trace (r a) = trace σ) (hlim : Tendsto r l (𝓝 σ)) :
    Tendsto (fun a => entropiaRelativa (r a) σ) l (𝓝 0) := …
```

### `TGLExt.AEquacaoDeEinsteinDaTGL` · v421 · 48 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEquacaoDeEinsteinDaTGL.lean)

> ## 1. A métrica da moldura

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.metricaDe`

> `g = (e·η·eᵀ)⁻¹`.

```lean
noncomputable def metricaDe (e : TensorField4) : TensorField4 := fun x => (e x * eta * (e x)ᵀ)⁻¹
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.eta_det` (proof elided · prova elidida)

```lean
theorem eta_det : eta.det = -1 := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.a_inversa_da_moldura` (proof elided · prova elidida)

```lean
theorem a_inversa_da_moldura (q : Campos N d) (μ ν : Fin 4) :
    gInv q μ ν = (q.e * eta * q.eᵀ) μ ν := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.det_da_moldura` (proof elided · prova elidida)

```lean
theorem det_da_moldura (e : Tensor4) : (e * eta * eᵀ).det = -e.det ^ 2 := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.inversa_da_metricaDe` (proof elided · prova elidida)

```lean
theorem inversa_da_metricaDe {e : TensorField4} (he : ∀ x, (e x).det ≠ 0) (x : Coordinate4) :
    inversa (metricaDe e) x = e x * eta * (e x)ᵀ := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.a_metrica_da_moldura` (proof elided · prova elidida)

> ★ Uma moldura lisa e invertível dá uma métrica lisa, simétrica e não degenerada.

```lean
theorem a_metrica_da_moldura {e : TensorField4} (hl : SmoothMatrixOn univ e)
    (he : ∀ x, (e x).det ≠ 0) : Metrica (metricaDe e) := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.o_volume_da_moldura` (proof elided · prova elidida)

> ★★ `√|det g| = 1/|det e|`: o volume da métrica é o da moldura.

```lean
theorem o_volume_da_moldura {e : TensorField4} (x : Coordinate4) :
    raiz (metricaDe e) x = |(e x).det|⁻¹ := …
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.quad`

> `G^{μμ'}G^{νν'}T_{μν}T_{μ'ν'}`.

```lean
def quad (G T : Entradas) : ℝ := ∑ μ, ∑ ν, ∑ μ', ∑ ν', G μ μ' * G ν ν' * T μ ν * T μ' ν'
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.rigidez`

> `F = 1/(2κ²) − (1/6)⟨Ψ, OΨ⟩ + A·betatgl·ψ(w)`.

```lean
noncomputable def rigidez (a : Acao d) (A : ℝ) (q : Campos N d) : ℝ :=
  1 / (2 * a.kappa ^ 2) - 1 / 6 * media a.O q.Psi + A * (a.betatgl * modular a.betatgl q.w)
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.resto`

> O que na Lagrangiana não tem derivada segunda da métrica, como função de `g⁻¹`.

```lean
noncomputable def resto (a : Acao d) (B : ℝ) (q : Campos N d) (G : Entradas) : ℝ :=
  -(1 / 4) * ∑ c, quad G (q.F c) - 1 / 2 * ∑ μ, ∑ ν, G μ ν * ∑ j, q.dh μ j * q.dh ν j - a.V q.h
    - 1 / 4 * quad G (Phi q) - ∑ μ, ∑ ν, G μ ν * prod (q.dPsi μ) (q.dPsi ν)
    - a.mPsi ^ 2 * prod q.Psi q.Psi - a.betatgl * media a.K q.Psi
    + B * (a.betatgl * modular a.betatgl q.w)
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.a_lagrangiana_na_metrica` (proof elided · prova elidida)

> ★★ A Lagrangiana completa, com o espinor desligado e `ℒ_ΛCDM = A·R + B`, é `F·R + ℓ(g⁻¹)`.

```lean
theorem a_lagrangiana_na_metrica (a : Acao d) (A B : ℝ) (q : Campos N d) (hχ : q.chi = 0)
    (hL : q.lcdm = A * q.R + B) :
    lagrangiana a q = rigidez a A q * q.R + resto a B q (gInv q) := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.a_densidade_e_a_mesma` (proof elided · prova elidida)

> ★★ A DENSIDADE É A MESMA: na métrica da moldura, com `R` o escalar de Ricci dela.

```lean
theorem a_densidade_e_a_mesma (a : Acao d) (A B : Coordinate4 → ℝ) (q : Coordinate4 → Campos N d)
    (he : ∀ x, (q x).e.det ≠ 0) (hχ : ∀ x, (q x).chi = 0)
    (hL : ∀ x, (q x).lcdm = A x * (q x).R + B x)
    (hR : ∀ x, (q x).R = escalar (metricaDe fun y => (q y).e) x) (x : Coordinate4) :
    densidade a (q x) = dens (fun y => rigidez a (A y) (q y)) (fun y => resto a (B y) (q y))
      (metricaDe fun y => (q y).e) x := …
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.tensao`

> `∑ G^{νν'}(T_{αν}T_{βν'} + T_{να}T_{ν'β})`: para `T` antissimétrico é `2·T_{αν}T_β{}^ν`.

```lean
def tensao (G T : Entradas) : Tensor4 :=
  fun α β => ∑ ν, ∑ ν', G ν ν' * (T α ν * T β ν' + T ν α * T ν' β)
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.tensao_antissimetrica` (proof elided · prova elidida)

```lean
theorem tensao_antissimetrica (G T : Entradas) (hT : ∀ μ ν, T μ ν = -T ν μ) (α β : Fin 4) :
    tensao G T α β = 2 * ∑ ν, ∑ ν', G ν ν' * (T α ν * T β ν') := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.tensao_simetrica` (proof elided · prova elidida)

```lean
theorem tensao_simetrica {G T : Entradas} (hG : ∀ μ ν, G μ ν = G ν μ) :
    (tensao G T)ᵀ = tensao G T := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.quad_deriva` (proof elided · prova elidida)

> A derivada de `quad` numa direção `M`.

```lean
theorem quad_deriva (G T : Entradas) (M : Tensor4) :
    HasDerivAt (fun t : ℝ => quad (fun i j => G i j + t * M i j) T) (contr M (tensao G T)) 0 := …
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.higgs`

> `D_μh·D_νh`.

```lean
def higgs (q : Campos N d) : Tensor4 := fun μ ν => ∑ j, q.dh μ j * q.dh ν j
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.onda`

> `Re⟨∇_μΨ, ∇_νΨ⟩`.

```lean
def onda (q : Campos N d) : Tensor4 := fun μ ν => prod (q.dPsi μ) (q.dPsi ν)
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.gradiente`

> `∂ℓ/∂g⁻¹`.

```lean
noncomputable def gradiente (q : Campos N d) (G : Entradas) : Tensor4 :=
  (-(1 / 4) : ℝ) • ∑ c, tensao G (q.F c) - (1 / 2 : ℝ) • higgs q
    - (1 / 4 : ℝ) • tensao G (Phi q) - onda q
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.prod_troca` (proof elided · prova elidida)

```lean
theorem prod_troca (u v : H4 → ℂ) : prod u v = prod v u := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.gradiente_simetrico` (proof elided · prova elidida)

```lean
theorem gradiente_simetrico (q : Campos N d) {G : Entradas} (hG : ∀ μ ν, G μ ν = G ν μ) :
    (gradiente q G)ᵀ = gradiente q G := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.resto_deriva` (proof elided · prova elidida)

```lean
theorem resto_deriva (a : Acao d) (B : ℝ) (q : Campos N d) (G : Entradas) (M : Tensor4) :
    HasDerivAt (fun t : ℝ => resto a B q fun i j => G i j + t * M i j)
      (contr M (gradiente q G)) 0 := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.entrada_lisa` (proof elided · prova elidida)

```lean
theorem entrada_lisa (μ ν : Fin 4) :
    ContDiff ℝ ∞ fun p : Coordinate4 × Entradas => p.2 μ ν := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.quad_liso` (proof elided · prova elidida)

```lean
theorem quad_liso {T : Coordinate4 → Entradas} (hT : ∀ μ ν, ContDiff ℝ ∞ fun x => T x μ ν) :
    ContDiff ℝ ∞ fun p : Coordinate4 × Entradas => quad p.2 (T p.1) := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.modular_liso` (proof elided · prova elidida)

```lean
theorem modular_liso {a : Acao d} (hb : 0 < a.betatgl) {q : Coordinate4 → Campos N d}
    (hq : Liso ∞ q) : ContDiff ℝ ∞ fun x => a.betatgl * modular a.betatgl (q x).w := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.rigidez_lisa` (proof elided · prova elidida)

```lean
theorem rigidez_lisa {a : Acao d} (hb : 0 < a.betatgl) {A : Coordinate4 → ℝ} (hA : ContDiff ℝ ∞ A)
    {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) :
    ContDiff ℝ ∞ fun x => rigidez a (A x) (q x) := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.resto_liso` (proof elided · prova elidida)

```lean
theorem resto_liso {a : Acao d} (hb : 0 < a.betatgl) (hV : ContDiff ℝ ∞ a.V) {B : Coordinate4 → ℝ}
    (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) :
    ContDiff ℝ ∞ fun p : Coordinate4 × Entradas => resto a (B p.1) (q p.1) p.2 := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.o_gradiente` (proof elided · prova elidida)

> ★★ Os setores da TGL têm gradiente em `g⁻¹`.

```lean
theorem o_gradiente {a : Acao d} (hb : 0 < a.betatgl) (hV : ContDiff ℝ ∞ a.V) {B : Coordinate4 → ℝ}
    (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) {g : TensorField4}
    (hg : Metrica g) :
    Gradiente (fun x => resto a (B x) (q x)) g fun x => gradiente (q x) (inversa g x) := …
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.TCalibre`

> Calibre: `F_{iν}F_j{}^ν − ¼g_{ij}F²`, somado nas componentes.

```lean
noncomputable def TCalibre (q : Campos N d) (g G : Tensor4) : Tensor4 :=
  (1 / 2 : ℝ) • ∑ c, tensao G (q.F c) - (1 / 4 * ∑ c, quad G (q.F c)) • g
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.THiggs`

> Higgs: `D_ih·D_jh − g_{ij}(½|Dh|² + V)`.

```lean
noncomputable def THiggs (a : Acao d) (q : Campos N d) (g G : Tensor4) : Tensor4 :=
  higgs q - (1 / 2 * contr G (higgs q) + a.V q.h) • g
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.TPhi`

> O potencial luminodinâmico: `Φ_{iν}Φ_j{}^ν − ¼g_{ij}Φ²`.

```lean
noncomputable def TPhi (q : Campos N d) (g G : Tensor4) : Tensor4 :=
  (1 / 2 : ℝ) • tensao G (Phi q) - (1 / 4 * quad G (Phi q)) • g
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.TPsi`

> O campo de fronteira: `2Re⟨∇_iΨ, ∇_jΨ⟩ − g_{ij}(|∇Ψ|² + m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩)`.

```lean
noncomputable def TPsi (a : Acao d) (q : Campos N d) (g G : Tensor4) : Tensor4 :=
  (2 : ℝ) • onda q
    - (contr G (onda q) + a.mPsi ^ 2 * prod q.Psi q.Psi + a.betatgl * media a.K q.Psi) • g
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.TModular`

> O termo modular: `B·betatgl·ψ(w)·g_{ij}`.

```lean
noncomputable def TModular (a : Acao d) (B : ℝ) (q : Campos N d) (g : Tensor4) : Tensor4 :=
  (B * (a.betatgl * modular a.betatgl q.w)) • g
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.TTotal`

> O tensor de energia total.

```lean
noncomputable def TTotal (a : Acao d) (B : ℝ) (q : Campos N d) (g G : Tensor4) : Tensor4 :=
  TCalibre q g G + THiggs a q g G + TPhi q g G + TPsi a q g G + TModular a B q g
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.os_setores` (proof elided · prova elidida)

> ★★★ O TENSOR DE ENERGIA É A SOMA DOS SETORES.

```lean
theorem os_setores (a : Acao d) (B : Coordinate4 → ℝ) (q : Coordinate4 → Campos N d)
    (g : TensorField4) (x : Coordinate4) :
    energia (fun y => resto a (B y) (q y)) g (fun y => gradiente (q y) (inversa g y)) x
      = TTotal a (B x) (q x) (g x) (inversa g x) := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.a_equacao_de_einstein_da_TGL` (proof elided · prova elidida)

> ★★★★ A EQUAÇÃO DE EINSTEIN DA TGL: para `betatgl > 0`, `V`, `A`, `B` e os campos lisos e `g` em
>     `Metrica`, a métrica torna estacionário o funcional `∫√|g|·(F·R + ℓ)` se, e só se, em todo
>     ponto `F·G_{ij} + g_{ij}□F − ∇_i∇_jF = ½·T_{ij}`, com
>     `F = 1/(2κ²) − (1/6)⟨Ψ, OΨ⟩ + A·betatgl·ψ(w)`. Os campos são funções dadas do ponto.

```lean
theorem a_equacao_de_einstein_da_TGL {a : Acao d} (hb : 0 < a.betatgl) (hV : ContDiff ℝ ∞ a.V)
    {A B : Coordinate4 → ℝ} (hA : ContDiff ℝ ∞ A) (hB : ContDiff ℝ ∞ B)
    {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) {g : TensorField4} (hg : Metrica g) :
    Estacionaria (fun x => rigidez a (A x) (q x)) (fun x => resto a (B x) (q x)) g ↔
      ∀ x, rigidez a (A x) (q x) • einstein g x
          + caixa g (fun y => rigidez a (A y) (q y)) x • g x
          - hess g (fun y => rigidez a (A y) (q y)) x
        = (1 / 2 : ℝ) • TTotal a (B x) (q x) (g x) (inversa g x) := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.da_lagrangiana_a_equacao` (proof elided · prova elidida)

> ★★★★ DA LAGRANGIANA COMPLETA À EQUAÇÃO: com a métrica da moldura, `R` o escalar de Ricci dela,
>     `ℒ_ΛCDM = A·R + B` e o espinor desligado, a densidade é a da Lagrangiana lisa completa, e a métrica
>     a torna estacionária se, e só se, vale a equação de Einstein da TGL.

```lean
theorem da_lagrangiana_a_equacao {a : Acao d} (hb : 0 < a.betatgl) (hV : ContDiff ℝ ∞ a.V)
    {A B : Coordinate4 → ℝ} (hA : ContDiff ℝ ∞ A) (hB : ContDiff ℝ ∞ B)
    {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) (he : ∀ x, (q x).e.det ≠ 0)
    (hχ : ∀ x, (q x).chi = 0) (hL : ∀ x, (q x).lcdm = A x * (q x).R + B x)
    {g : TensorField4} (hge : g = metricaDe fun y => (q y).e) (hR : ∀ x, (q x).R = escalar g x) :
    (∀ x, densidade a (q x)
        = dens (fun y => rigidez a (A y) (q y)) (fun y => resto a (B y) (q y)) g x) ∧
      (Estacionaria (fun x => rigidez a (A x) (q x)) (fun x => resto a (B x) (q x)) g ↔
        ∀ x, rigidez a (A x) (q x) • einstein g x
            + caixa g (fun y => rigidez a (A y) (q y)) x • g x
            - hess g (fun y => rigidez a (A y) (q y)) x
          = (1 / 2 : ℝ) • TTotal a (B x) (q x) (g x) (inversa g x)) := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.hess_constante` (proof elided · prova elidida)

```lean
theorem hess_constante (g : TensorField4) (c : ℝ) (x : Coordinate4) :
    hess g (fun _ => c) x = 0 := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.caixa_constante` (proof elided · prova elidida)

```lean
theorem caixa_constante (g : TensorField4) (c : ℝ) (x : Coordinate4) :
    caixa g (fun _ => c) x = 0 := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.einstein_com_G_efetivo` (proof elided · prova elidida)

> ★★★★ EINSTEIN COM `G_eff`: com `A = 0`, onde `⟨Ψ, OΨ⟩ = o` é constante e `κ²o ≠ 3`, a métrica é
>     estacionária se, e só se, `G_{ij} = κ²/(1 − κ²o/3)·T_{ij}`.

```lean
theorem einstein_com_G_efetivo {a : Acao d} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hV : ContDiff ℝ ∞ a.V) {B : Coordinate4 → ℝ} (hB : ContDiff ℝ ∞ B)
    {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) {g : TensorField4} (hg : Metrica g) {o : ℝ}
    (ho : ∀ x, media a.O (q x).Psi = o) (h3 : a.kappa ^ 2 * o ≠ 3) :
    Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g ↔
      ∀ x, einstein g x = (a.kappa ^ 2 / (1 - a.kappa ^ 2 * o / 3))
        • TTotal a (B x) (q x) (g x) (inversa g x) := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.o_G_efetivo_cresce` (proof elided · prova elidida)

> ★★ O ACOPLAMENTO NEGATIVO REDUZ A RIGIDEZ E AUMENTA `G`: com `0 ≤ o` e `κ²o < 3`,
>     `κ² ≤ κ²/(1 − κ²o/3)`, com igualdade só em `o = 0`.

```lean
theorem o_G_efetivo_cresce {κ o : ℝ} (hκ : 0 < κ) (ho : 0 ≤ o) (h3 : κ ^ 2 * o < 3) :
    κ ^ 2 ≤ κ ^ 2 / (1 - κ ^ 2 * o / 3) ∧ (κ ^ 2 / (1 - κ ^ 2 * o / 3) = κ ^ 2 ↔ o = 0) := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.o_vacuo_da_fronteira` (proof elided · prova elidida)

> ★★★ O VÁCUO DA FRONTEIRA: com `A = 0`, `⟨Ψ, OΨ⟩ = o` constante, `κ²o ≠ 3`, `dPsi = 0`, `F = 0`,
>     `dh = 0` e `Φ = 0`, a métrica é estacionária se, e só se, `G_{ij} = −Λ·g_{ij}` em todo ponto,
>     com `Λ = κ²·U/(1 − κ²o/3)` e `U = V + m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩ − B·betatgl·ψ(w)` calculados no
>     ponto. Que `Λ` seja constante não é enunciado.

```lean
theorem o_vacuo_da_fronteira {a : Acao d} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hV : ContDiff ℝ ∞ a.V) {B : Coordinate4 → ℝ} (hB : ContDiff ℝ ∞ B)
    {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) {g : TensorField4} (hg : Metrica g) {o : ℝ}
    (ho : ∀ x, media a.O (q x).Psi = o) (h3 : a.kappa ^ 2 * o ≠ 3)
    (h1 : ∀ x c, (q x).F c = 0) (h2 : ∀ x, (q x).dh = 0) (h4 : ∀ x, Phi (q x) = 0)
    (h5 : ∀ x, (q x).dPsi = 0) :
    Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g ↔
      ∀ x, einstein g x = -(a.kappa ^ 2 / (1 - a.kappa ^ 2 * o / 3)
        * (a.V (q x).h + a.mPsi ^ 2 * prod (q x).Psi (q x).Psi + a.betatgl * media a.K (q x).Psi
          - B x * (a.betatgl * modular a.betatgl (q x).w))) • g x := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.em_de_sitter_o_modular_nao_pesa` (proof elided · prova elidida)

> ★★★ EM DE SITTER PURO (`w = −1`) o termo modular não pesa: nem na rigidez, nem no tensor de
>     energia, qualquer que seja o quanto de `R` há em `ℒ_ΛCDM`.

```lean
theorem em_de_sitter_o_modular_nao_pesa {a : Acao d} (hb : 0 < a.betatgl) (A B : ℝ)
    (q : Campos N d) (hw : q.w = -1) (g : Tensor4) :
    rigidez a A q = rigidez a 0 q ∧ TModular a B q g = 0 := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.contr_inversa_metrica` (proof elided · prova elidida)

```lean
theorem contr_inversa_metrica {g : TensorField4} (hg : Metrica g) (x : Coordinate4) :
    contr (inversa g x) (g x) = 4 := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.o_traco` (proof elided · prova elidida)

> ★★ O TRAÇO: sobre as soluções, `3·□F − F·R = ½·T^i{}_i`.

```lean
theorem o_traco {g : TensorField4} (hg : Metrica g) {F : Coordinate4 → ℝ} {T : Tensor4}
    {x : Coordinate4} (h : F x • einstein g x + caixa g F x • g x - hess g F x = (1 / 2 : ℝ) • T) :
    3 * caixa g F x - F x * escalar g x = 1 / 2 * contr (inversa g x) T := …
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.so_o_G_efetivo_sse_a_hessiana_e_nula` (proof elided · prova elidida)

> PAREDE ★★★★ SÓ O `G_eff` NÃO BASTA: sobre as soluções, `F·G = ½T` (a equação de Einstein só com o
>     acoplamento efetivo) vale num ponto se, e só se, a Hessiana de `F` é nula nele.

```lean
theorem so_o_G_efetivo_sse_a_hessiana_e_nula {g : TensorField4} (hg : Metrica g)
    {F : Coordinate4 → ℝ} {T : Tensor4} {x : Coordinate4}
    (h : F x • einstein g x + caixa g F x • g x - hess g F x = (1 / 2 : ℝ) • T) :
    F x • einstein g x = (1 / 2 : ℝ) • T ↔ hess g F x = 0 := …
```

**def** `TGLExt.AEquacaoDeEinsteinDaTGL.psiLinear`

> O campo de fronteira da parede: `Ψ(x) = x¹·e₀`.

```lean
def psiLinear (x : Coordinate4) : H4 → ℂ := fun i => if i = (false, false) then ((x 1 : ℝ) : ℂ) else 0
```

**theorem** `TGLExt.AEquacaoDeEinsteinDaTGL.a_parede_do_termo_omitido` (proof elided · prova elidida)

> PAREDE ★★★ O TERMO QUE NÃO PODE SER OMITIDO: no espaço plano, com `O = 1` e `Ψ = x¹·e₀`, o tensor
>     de Einstein é nulo e mesmo assim `F·G + g□F − ∇∇F ≠ F·G` em todo ponto.

```lean
theorem a_parede_do_termo_omitido (κ : ℝ) (x : Coordinate4) :
    let F : Coordinate4 → ℝ := …
```

### `TGLExt.AEquacaoDoCampoDaFronteira` · v421 · 34 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEquacaoDoCampoDaFronteira.lean)

> # A equação de movimento da TGL sai da ação
>
> A equação `(□ − m² − (R/6)·O)Ψ = betatgl·KΨ` é a condição de estacionariedade da ação `∫√−g·ℒ` da
> densidade de `ALagrangianaCompletaEmH4`, pelo princípio de Hamilton: num espaço real de dimensão
> finita com quatro direções de derivação, moldura inversa `C¹` invertível, `R` um campo contínuo
> dado (não é calculado da moldura), `O` e `K` hermitianos, `Ψ` de classe `C²`, e variações lisas
> de suporte compacto.
>
> * ★★★ `a_primeira_variacao` e ★★★★ `o_principio_de_hamilton`: para uma densidade quadrática com
>   coeficientes variáveis, estacionário ⇔ equação de Euler–Lagrange em todo ponto.
> * ★★ `a_densidade_se_separa`: a parte da Lagrangiana completa que depende de `Ψ`.
> * ★★★★ `a_equacao_da_TGL`: `Ψ` torna `∫√−g·ℒ` estacionária ⇔ `(□ − m² − (R/6)·O)Ψ = betatgl·KΨ` em todo
>   ponto, com `□Ψ = (1/√−g)·∂_μ(√−g·g^{μν}∂_νΨ)`.
> * ★★★ `a_geometria_le_a_onda`: sobre as soluções, `⟨Ψ, g⁴Ψ⟩ = |□Ψ|² + betatgl²·|Ψ|²`, com `g` a
>   radicalização `√|ℒ_φ|` com piso.
>
> PAREDE ★★★ `com_o_outro_sinal`: com `+g^{μν}∇_μΨ*∇_νΨ` e os mesmos `−m²`, `−ξR` e `−betatgl` na
> mesma métrica, a ação dá `(□ + m² + (R/6)·O)Ψ = −betatgl·KΨ`. O sinal que dá a equação de
> `a_equacao_da_TGL` é `−g^{μν}∇_μΨ*∇_νΨ`, o mesmo de `−½|Dφ|²` na matéria.
>
> As variações são livres. Impor `|Ψ| = 1` traria um multiplicador, que não é tipado aqui; a
> variação na moldura e em `R` também não. `AFronteira` não é tocada. Sem sorry, sem axiom.

**def** `TGLExt.AEquacaoDoCampoDaFronteira.d`

> A derivada parcial na direção `v μ`.

```lean
noncomputable def d (v : Fin 4 → E) (μ : Fin 4) (f : E → F) (x : E) : F := fderiv ℝ f x (v μ)
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.d_lisa` (proof elided · prova elidida)

```lean
theorem d_lisa (v : Fin 4 → E) (μ : Fin 4) {f : E → F} {n : WithTop ℕ∞} (hf : ContDiff ℝ (n + 1) f) :
    ContDiff ℝ n (d v μ f) := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.d_soma` (proof elided · prova elidida)

```lean
theorem d_soma (v : Fin 4 → E) (μ : Fin 4) {f g : E → F} (hf : Differentiable ℝ f)
    (hg : Differentiable ℝ g) (t : ℝ) (x : E) :
    d v μ (fun y => f y + t • g y) x = d v μ f x + t • d v μ g x := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.d_suporte` (proof elided · prova elidida)

```lean
theorem d_suporte (v : Fin 4 → E) (μ : Fin 4) {f : E → F} (hf : HasCompactSupport f) :
    HasCompactSupport (d v μ f) := …
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.ell`

> A densidade quadrática `s·a^{μν}·B(∂_μΨ, ∂_νΨ) − B(Ψ, PΨ)`; `s` é o sinal do termo cinético.

```lean
noncomputable def ell (v : Fin 4 → E) (s : ℝ) (a : Fin 4 → Fin 4 → E → ℝ) (B : F →L[ℝ] F →L[ℝ] ℝ)
    (P : E → F →L[ℝ] F) (Psi : E → F) (x : E) : ℝ :=
  s * ∑ μ, ∑ ν, a μ ν x * B (d v μ Psi x) (d v ν Psi x) - B (Psi x) (P x (Psi x))
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.linear`

> A parte linear da variação.

```lean
noncomputable def linear (v : Fin 4 → E) (s : ℝ) (a : Fin 4 → Fin 4 → E → ℝ)
    (B : F →L[ℝ] F →L[ℝ] ℝ) (P : E → F →L[ℝ] F) (Psi eta : E → F) (x : E) : ℝ :=
  s * ∑ μ, ∑ ν, a μ ν x * B (d v μ eta x) (d v ν Psi x) - B (eta x) (P x (Psi x))
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.caixa`

> `∂_μ(a^{μν}∂_νΨ)`: com `a = √−g·g^{μν}` é `√−g` vezes o d'Alembertiano.

```lean
noncomputable def caixa (v : Fin 4 → E) (a : Fin 4 → Fin 4 → E → ℝ) (Psi : E → F) (x : E) : F :=
  ∑ μ, d v μ (fun y => ∑ ν, a μ ν y • d v ν Psi y) x
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.a_expansao` (proof elided · prova elidida)

```lean
theorem a_expansao (v : Fin 4 → E) (s : ℝ) (a : Fin 4 → Fin 4 → E → ℝ)
    (ha : ∀ μ ν x, a μ ν x = a ν μ x) (B : F →L[ℝ] F →L[ℝ] ℝ) (hB : ∀ u w, B u w = B w u)
    (P : E → F →L[ℝ] F) (hP : ∀ x u w, B u (P x w) = B w (P x u)) {Psi eta : E → F}
    (h1 : Differentiable ℝ Psi) (h2 : Differentiable ℝ eta) (t : ℝ) (x : E) :
    ell v s a B P (fun y => Psi y + t • eta y) x - ell v s a B P Psi x
      = 2 * t * linear v s a B P Psi eta x + t ^ 2 * ell v s a B P eta x := …
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.variacao`

> A variação da ação na direção `η`: `ε ↦ ∫ (ℓ(Ψ + εη) − ℓ(Ψ))`. A diferença tem suporte compacto,
>     e por isso existe também quando a ação de `Ψ` sozinha não converge.

```lean
noncomputable def variacao (vol : Measure E) (L : (E → F) → E → ℝ) (Psi eta : E → F) (t : ℝ) : ℝ :=
  ∫ x, (L (fun y => Psi y + t • eta y) x - L Psi x) ∂vol
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.Estacionario`

> `Ψ` é estacionário: a variação tem derivada nula em `ε = 0` para toda `η` lisa de suporte
>     compacto.

```lean
def Estacionario (vol : Measure E) (L : (E → F) → E → ℝ) (Psi : E → F) : Prop :=
  ∀ eta : E → F, ContDiff ℝ ∞ eta → HasCompactSupport eta →
    HasDerivAt (variacao vol L Psi eta) 0 0
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.a_primeira_variacao` (proof elided · prova elidida)

> ★★★ A PRIMEIRA VARIAÇÃO: `d/dε ∫(ℓ(Ψ+εη) − ℓ(Ψ)) = −2∫ B(η, s·∂_μ(a^{μν}∂_νΨ) + PΨ)`.

```lean
theorem a_primeira_variacao (v : Fin 4 → E) (s : ℝ) (a : Fin 4 → Fin 4 → E → ℝ)
    (ha : ∀ μ ν x, a μ ν x = a ν μ x) (hac : ∀ μ ν, ContDiff ℝ 1 (a μ ν))
    (B : F →L[ℝ] F →L[ℝ] ℝ) (hB : ∀ u w, B u w = B w u)
    (P : E → F →L[ℝ] F) (hPc : Continuous P) (hP : ∀ x u w, B u (P x w) = B w (P x u))
    {Psi : E → F} (h1 : ContDiff ℝ 2 Psi) {eta : E → F} (h2 : ContDiff ℝ ∞ eta)
    (hc : HasCompactSupport eta) :
    HasDerivAt (variacao vol (ell v s a B P) Psi eta)
      (-2 * ∫ x, B (eta x) (s • caixa v a Psi x + P x (Psi x)) ∂vol) 0 := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.o_principio_de_hamilton` (proof elided · prova elidida)

> ★★★★ O PRINCÍPIO DE HAMILTON: `Ψ` é estacionário se, e só se, `s·∂_μ(a^{μν}∂_νΨ) + PΨ = 0` em
>     todo ponto.

```lean
theorem o_principio_de_hamilton (v : Fin 4 → E) (s : ℝ) (a : Fin 4 → Fin 4 → E → ℝ)
    (ha : ∀ μ ν x, a μ ν x = a ν μ x) (hac : ∀ μ ν, ContDiff ℝ 1 (a μ ν))
    (B : F →L[ℝ] F →L[ℝ] ℝ) (hB : ∀ u w, B u w = B w u) (hB0 : ∀ u, B u u = 0 → u = 0)
    (P : E → F →L[ℝ] F) (hPc : Continuous P) (hP : ∀ x u w, B u (P x w) = B w (P x u))
    {Psi : E → F} (h1 : ContDiff ℝ 2 Psi) :
    Estacionario vol (ell v s a B P) Psi ↔ ∀ x, s • caixa v a Psi x + P x (Psi x) = 0 := …
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.forma`

> O produto `Re⟨u, v⟩` como forma bilinear contínua.

```lean
noncomputable def forma : (H4 → ℂ) →L[ℝ] (H4 → ℂ) →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap
    ((LinearMap.toContinuousLinearMap : ((H4 → ℂ) →ₗ[ℝ] ℝ) ≃ₗ[ℝ] _).toLinearMap ∘ₗ
      LinearMap.mk₂ ℝ prod
        (fun u w z => by
          simp only [prod, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun i _ => by simp [add_mul])
        (fun c u z => by
          simp only [prod, Finset.smul_sum]
          exact Finset.sum_congr rfl fun i _ => by simp; ring)
        (fun u w z => by
          simp only [prod, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun i _ => by simp; ring)
        (fun c u z => by
          simp only [prod, Finset.smul_sum]
          exact Finset.sum_congr rfl fun i _ => by simp; ring))
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.forma_apply` (proof elided · prova elidida)

```lean
theorem forma_apply (u w : H4 → ℂ) : forma u w = prod u w := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.prod_simetrico` (proof elided · prova elidida)

```lean
theorem prod_simetrico (u w : H4 → ℂ) : prod u w = prod w u := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.prod_definido` (proof elided · prova elidida)

```lean
theorem prod_definido (u : H4 → ℂ) (h : prod u u = 0) : u = 0 := …
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.aplica`

> `u ↦ M u`, linear contínuo real.

```lean
noncomputable def aplica : Matrix H4 H4 ℂ →L[ℝ] (H4 → ℂ) →L[ℝ] (H4 → ℂ) :=
  LinearMap.toContinuousLinearMap
    ((LinearMap.toContinuousLinearMap : ((H4 → ℂ) →ₗ[ℝ] (H4 → ℂ)) ≃ₗ[ℝ] _).toLinearMap ∘ₗ
      LinearMap.mk₂ ℝ (fun (M : Matrix H4 H4 ℂ) (u : H4 → ℂ) => M *ᵥ u)
        (fun M N u => add_mulVec M N u) (fun c M u => smul_mulVec c M u)
        (fun M u w => mulVec_add M u w) (fun c M u => mulVec_smul M c u))
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.aplica_apply` (proof elided · prova elidida)

```lean
theorem aplica_apply (M : Matrix H4 H4 ℂ) (u : H4 → ℂ) : aplica M u = M *ᵥ u := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.o_hermitiano_passa` (proof elided · prova elidida)

```lean
theorem o_hermitiano_passa {M : Matrix H4 H4 ℂ} (hM : M.IsHermitian) (u w : H4 → ℂ) :
    prod u (M *ᵥ w) = prod w (M *ᵥ u) := …
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.comPsi`

> O fundo `q` com o campo de fronteira `Ψ(x)` e a sua derivada `∂_μΨ(x)`.

```lean
noncomputable def comPsi (v : Fin 4 → E) (q : E → Campos N dH) (Psi : E → H4 → ℂ) (x : E) :
    Campos N dH := { q x with Psi := Psi x, dPsi := fun μ => d v μ Psi x }
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.peso`

> `√−g·g^{μν}`.

```lean
noncomputable def peso (q : E → Campos N dH) (μ ν : Fin 4) (x : E) : ℝ :=
  raizG (q x) * gInv (q x) μ ν
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.onda`

> O d'Alembertiano `□Ψ = (1/√−g)·∂_μ(√−g·g^{μν}∂_νΨ)`.

```lean
noncomputable def onda (v : Fin 4 → E) (q : E → Campos N dH) (Psi : E → H4 → ℂ) (x : E) :
    H4 → ℂ := (raizG (q x))⁻¹ • caixa v (peso q) Psi x
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.potencial`

> `√−g·(−ℒ_φ)`, o termo sem derivadas.

```lean
noncomputable def potencial (a : Acao dH) (q : E → Campos N dH) (x : E) :
    (H4 → ℂ) →L[ℝ] (H4 → ℂ) := raizG (q x) • aplica (-operadorDoCampo a (q x))
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.peso_simetrico` (proof elided · prova elidida)

```lean
theorem peso_simetrico (q : E → Campos N dH) (μ ν : Fin 4) (x : E) :
    peso q μ ν x = peso q ν μ x := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.raizG_pos` (proof elided · prova elidida)

```lean
theorem raizG_pos {q : Campos N dH} (h : q.e.det ≠ 0) : 0 < raizG q := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.raizG_lisa` (proof elided · prova elidida)

```lean
theorem raizG_lisa {n : WithTop ℕ∞} {q : E → Campos N dH}
    (hq : ∀ i j, ContDiff ℝ n fun x => (q x).e i j) (he : ∀ x, (q x).e.det ≠ 0) :
    ContDiff ℝ n fun x => raizG (q x) := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.o_operador_e_hermitiano` (proof elided · prova elidida)

```lean
theorem o_operador_e_hermitiano (a : Acao dH) (hO : a.O.IsHermitian) (hK : a.K.IsHermitian)
    (q : Campos N dH) : (operadorDoCampo a q).IsHermitian := …
```

**def** `TGLExt.AEquacaoDoCampoDaFronteira.resto`

> O que na densidade não depende de `Ψ`.

```lean
noncomputable def resto (a : Acao dH) (q : Campos N dH) : ℝ :=
  raizG q * (LMateria a q - 1 / 4 * quadrado q (Phi q) + 1 / (2 * a.kappa ^ 2) * q.R + LModular a q)
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.a_densidade_se_separa` (proof elided · prova elidida)

> ★★ A PARTE DO CAMPO: a densidade completa é o que não depende de `Ψ` mais a densidade quadrática
>     com sinal cinético `−1`.

```lean
theorem a_densidade_se_separa (a : Acao dH) (v : Fin 4 → E) (q : E → Campos N dH)
    (Psi : E → H4 → ℂ) (x : E) :
    densidade a (comPsi v q Psi x)
      = resto a (q x) + ell v (-1) (peso q) forma (potencial a q) Psi x := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.estacionario_com_sinal` (proof elided · prova elidida)

> O critério geral, para os dois sinais do termo cinético.

```lean
theorem estacionario_com_sinal (a : Acao dH) (hO : a.O.IsHermitian) (hK : a.K.IsHermitian)
    (v : Fin 4 → E) {q : E → Campos N dH} (hq : ∀ i j, ContDiff ℝ 1 fun x => (q x).e i j)
    (hR : Continuous fun x => (q x).R) (he : ∀ x, (q x).e.det ≠ 0) (s : ℝ)
    {Psi : E → H4 → ℂ} (hPsi : ContDiff ℝ 2 Psi) :
    Estacionario vol (ell v s (peso q) forma (potencial a q)) Psi
      ↔ ∀ x, s • onda v q Psi x = operadorDoCampo a (q x) *ᵥ Psi x := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.a_acao_so_ve_a_parte_do_campo` (proof elided · prova elidida)

> Para a variação em `Ψ`, a ação completa e a sua parte de campo são a mesma.

```lean
theorem a_acao_so_ve_a_parte_do_campo (a : Acao dH) (v : Fin 4 → E) (q : E → Campos N dH)
    (Psi : E → H4 → ℂ) :
    Estacionario vol (fun Phi' x => densidade a (comPsi v q Phi' x)) Psi
      ↔ Estacionario vol (ell v (-1) (peso q) forma (potencial a q)) Psi := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.a_equacao_da_TGL` (proof elided · prova elidida)

> ★★★★ A EQUAÇÃO DE MOVIMENTO SAI DA AÇÃO: com `O` e `K` hermitianos, moldura inversa `C¹`
>     invertível, `R` contínuo e `Ψ` de classe `C²`, `Ψ` torna estacionária a ação `∫√−g·ℒ` da
>     Lagrangiana lisa completa se, e só se, em todo ponto `(□ − m² − (R/6)·O)Ψ = betatgl·KΨ`.

```lean
theorem a_equacao_da_TGL (a : Acao dH) (hO : a.O.IsHermitian) (hK : a.K.IsHermitian)
    (v : Fin 4 → E) {q : E → Campos N dH} (hq : ∀ i j, ContDiff ℝ 1 fun x => (q x).e i j)
    (hR : Continuous fun x => (q x).R) (he : ∀ x, (q x).e.det ≠ 0)
    {Psi : E → H4 → ℂ} (hPsi : ContDiff ℝ 2 Psi) :
    Estacionario vol (fun Phi' x => densidade a (comPsi v q Phi' x)) Psi
      ↔ ∀ x, onda v q Psi x - ((a.mPsi ^ 2 : ℝ) : ℂ) • Psi x
          - (((q x).R / 6 : ℝ) : ℂ) • (a.O *ᵥ Psi x) = ((a.betatgl : ℝ) : ℂ) • (a.K *ᵥ Psi x) := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.com_o_outro_sinal` (proof elided · prova elidida)

> ★★★ PAREDE DO SINAL CINÉTICO: com o sinal `+g^{μν}∇_μΨ*∇_νΨ` e os mesmos `−m²`, `−ξR` e
>     `−betatgl`, na mesma métrica e com as mesmas hipóteses, a ação dá a equação com o
>     d'Alembertiano trocado de sinal, `(□ + m² + (R/6)·O)Ψ = −betatgl·KΨ`.

```lean
theorem com_o_outro_sinal (a : Acao dH) (hO : a.O.IsHermitian) (hK : a.K.IsHermitian)
    (v : Fin 4 → E) {q : E → Campos N dH} (hq : ∀ i j, ContDiff ℝ 1 fun x => (q x).e i j)
    (hR : Continuous fun x => (q x).R) (he : ∀ x, (q x).e.det ≠ 0)
    {Psi : E → H4 → ℂ} (hPsi : ContDiff ℝ 2 Psi) :
    Estacionario vol (ell v 1 (peso q) forma (potencial a q)) Psi
      ↔ ∀ x, onda v q Psi x + ((a.mPsi ^ 2 : ℝ) : ℂ) • Psi x
          + (((q x).R / 6 : ℝ) : ℂ) • (a.O *ᵥ Psi x)
          = -(((a.betatgl : ℝ) : ℂ) • (a.K *ᵥ Psi x)) := …
```

**theorem** `TGLExt.AEquacaoDoCampoDaFronteira.a_geometria_le_a_onda` (proof elided · prova elidida)

> ★★★ A GEOMETRIA LÊ A ONDA: para `betatgl > 0` e com as hipóteses de `a_equacao_da_TGL`, sobre
>     as soluções, `⟨Ψ, g⁴Ψ⟩ = |□Ψ|² + betatgl²·|Ψ|²`, com `g = √|ℒ_φ|` radicalizado pelo piso.

```lean
theorem a_geometria_le_a_onda (a : Acao dH) (hb : 0 < a.betatgl) (hO : a.O.IsHermitian)
    (hK : a.K.IsHermitian) (v : Fin 4 → E) {q : E → Campos N dH}
    (hq : ∀ i j, ContDiff ℝ 1 fun x => (q x).e i j) (hR : Continuous fun x => (q x).R)
    (he : ∀ x, (q x).e.det ≠ 0) {Psi : E → H4 → ℂ} (hPsi : ContDiff ℝ 2 Psi)
    (hs : Estacionario vol (fun Phi' x => densidade a (comPsi v q Phi' x)) Psi) (x : E) :
    media (geometria a (q x) ^ 4) (Psi x)
      = prod (onda v q Psi x) (onda v q Psi x) + a.betatgl ^ 2 * prod (Psi x) (Psi x) := …
```

### `TGLExt.AErgodicidadeDeBostConnes` · v421 · 44 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AErgodicidadeDeBostConnes.lean)

> ## 1. Periodicidade e positividade nos caracteres

**theorem** `TGLExt.AErgodicidadeDeBostConnes.periodico` (proof elided · prova elidida)

> `e(r + z) = e(r)` em toda representação; o estado respeita.

```lean
theorem periodico {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (r : ℚ) (z : ℤ) :
    φ (car (r + z)) = φ (car r) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.positivo_nos_caracteres` (proof elided · prova elidida)

> A positividade lida só nos caracteres, com índice finito qualquer.

```lean
theorem positivo_nos_caracteres {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {ι : Type*}
    [Fintype ι] (s : ι → ℚ) (c : ι → ℂ) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j * φ (car (s j - s i)) := …
```

**def** `TGLExt.AErgodicidadeDeBostConnes.ponto`

> O ponto de `ZMod M` lido em `ℚ/ℤ`: `x ↦ x/M`.

```lean
def ponto (x : ZMod M) : ℚ := (x.val : ℚ) / M
```

**def** `TGLExt.AErgodicidadeDeBostConnes.gM`

> O estado lido no nível `M`.

```lean
def gM (φ : Monomio → ℂ) (x : ZMod M) : ℂ := φ (car (ponto x))
```

**abbrev** `TGLExt.AErgodicidadeDeBostConnes.ψ`

> O caráter aditivo padrão de `ZMod M`.

```lean
abbrev ψ : AddChar (ZMod M) ℂ := ZMod.stdAddChar
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.ponto_intCast` (proof elided · prova elidida)

```lean
theorem ponto_intCast (a : ℤ) : ∃ z : ℤ, ponto (a : ZMod M) = (a : ℚ) / M + z := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.g_de_inteiro` (proof elided · prova elidida)

> O estado num ponto inteiro sobre `M` é o estado no ponto de `ZMod M`.

```lean
theorem g_de_inteiro {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (a : ℤ) :
    φ (car ((a : ℚ) / M)) = gM φ (a : ZMod M) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.gM_sub` (proof elided · prova elidida)

```lean
theorem gM_sub {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (x y : ZMod M) :
    gM φ (y - x) = φ (car (ponto y - ponto x)) := …
```

**def** `TGLExt.AErgodicidadeDeBostConnes.medida`

> A medida espectral do estado no nível `M` (a transformada de Fourier de `gM`).

```lean
def medida (φ : Monomio → ℂ) (ξ : ZMod M) : ℂ :=
  (1 / (M : ℂ)) * ∑ x, gM φ x * ψ (-(x * ξ))
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.card_zmod` (proof elided · prova elidida)

```lean
theorem card_zmod : (Fintype.card (ZMod M) : ℂ) = M := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_medida_e_positiva` (proof elided · prova elidida)

> ★★★ BOCHNER NO NÍVEL `M`: a medida espectral é real e não negativa.

```lean
theorem a_medida_e_positiva {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (ξ : ZMod M) :
    0 ≤ medida φ ξ := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_inversao` (proof elided · prova elidida)

> ★★★ A INVERSÃO: `gM x = Σ_ξ medida(ξ) ψ(x ξ)`.

```lean
theorem a_inversao (φ : Monomio → ℂ) (x : ZMod M) :
    gM φ x = ∑ ξ, medida φ ξ * ψ (x * ξ) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_soma_no_subgrupo` (proof elided · prova elidida)

> A soma sobre o subgrupo de ordem `d`: `Σ_{j<d} ψ(j e ξ) = d·[d ∣ ξ]` (com `M = d e`).

```lean
theorem a_soma_no_subgrupo {d e : ℕ} (hM : M = d * e) (ξ : ZMod M) :
    ∑ j ∈ Finset.range d, ψ (((j * e : ℕ) : ZMod M) * ξ)
      = if d ∣ ξ.val then (d : ℂ) else 0 := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_relacao_espectral` (proof elided · prova elidida)

> ★★★★ A RELAÇÃO DE BOST–CONNES NA MEDIDA: para `d ∣ M`,
>     `d^{−β} φ(e(d·x/M)) = Σ_ξ medida(ξ) ψ(x ξ) [d ∣ ξ]`. A escala `μ_d μ_d*` é, no espectro, o
>     projetor sobre os múltiplos de `d`.

```lean
theorem a_relacao_espectral {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) {d e : ℕ}
    (hd : 0 < d) (hM : M = d * e) (x : ZMod M) :
    ((peso β d : ℝ) : ℂ) * φ (car (d * ponto x))
      = ∑ ξ, medida φ ξ * ψ (x * ξ) * (if d ∣ ξ.val then (1 : ℂ) else 0) := …
```

**def** `TGLExt.AErgodicidadeDeBostConnes.nS`

> O produto dos primos de `S`.

```lean
def nS (S : Finset Nat.Primes) : ℕ := ∏ p ∈ S, (p : ℕ)
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.nS_pos` (proof elided · prova elidida)

```lean
theorem nS_pos (S : Finset Nat.Primes) : 0 < nS S := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.nS_dvd` (proof elided · prova elidida)

```lean
theorem nS_dvd {S T : Finset Nat.Primes} (h : S ⊆ T) : nS S ∣ nS T := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.prod_indicador` (proof elided · prova elidida)

> `∏_{p∈S} [p ∣ v] = [∏ S ∣ v]` para primos distintos.

```lean
theorem prod_indicador (S : Finset Nat.Primes) (v : ℕ) :
    (∏ p ∈ S, if (p : ℕ) ∣ v then (1 : ℂ) else 0) = if nS S ∣ v then (1 : ℂ) else 0 := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.prod_um_menos` (proof elided · prova elidida)

> A expansão `∏_{p∈F} (1 − a_p) = Σ_{S⊆F} (−1)^{|S|} ∏_{p∈S} a_p`.

```lean
theorem prod_um_menos (F : Finset Nat.Primes) (a : Nat.Primes → ℂ) :
    ∏ p ∈ F, (1 - a p) = ∑ S ∈ F.powerset, (-1 : ℂ) ^ S.card * ∏ p ∈ S, a p := …
```

**def** `TGLExt.AErgodicidadeDeBostConnes.janela`

> O peso do projetor `Q_F` numa frequência: `∏_{p∈F} (1 − [p ∣ v]) ∈ {0, 1}`.

```lean
def janela (F : Finset Nat.Primes) (v : ℕ) : ℝ := ∏ p ∈ F, if (p : ℕ) ∣ v then 0 else 1
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.janela_nonneg` (proof elided · prova elidida)

```lean
theorem janela_nonneg (F : Finset Nat.Primes) (v : ℕ) : 0 ≤ janela F v := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.janela_le_um` (proof elided · prova elidida)

```lean
theorem janela_le_um (F : Finset Nat.Primes) (v : ℕ) : janela F v ≤ 1 := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_inclusao_exclusao` (proof elided · prova elidida)

```lean
theorem a_inclusao_exclusao (F : Finset Nat.Primes) (v : ℕ) :
    ∑ S ∈ F.powerset, (-1 : ℂ) ^ S.card * (if nS S ∣ v then (1 : ℂ) else 0)
      = ((janela F v : ℝ) : ℂ) := …
```

**def** `TGLExt.AErgodicidadeDeBostConnes.vacuoTorcido`

> O valor do projetor do vácuo torcido: `A_F(r) = Σ_{S⊆F} (−1)^{|S|} n_S^{−β} φ(e(n_S r))`,
>     que é `φ(e(r) Q_F)` com `Q_F = ∏_{p∈F}(1 − μ_p μ_p*)`.

```lean
def vacuoTorcido (β : ℝ) (φ : Monomio → ℂ) (F : Finset Nat.Primes) (r : ℚ) : ℂ :=
  ∑ S ∈ F.powerset, (-1 : ℂ) ^ S.card * ((peso β (nS S) : ℝ) : ℂ) * φ (car ((nS S : ℚ) * r))
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.o_vacuo_nao_torcido` (proof elided · prova elidida)

```lean
theorem o_vacuo_nao_torcido {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (F : Finset Nat.Primes) :
    vacuoTorcido β φ F 0 = ((∏ p ∈ F, (1 - peso β (p : ℕ)) : ℝ) : ℂ) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.o_vacuo_torcido_na_medida` (proof elided · prova elidida)

```lean
theorem o_vacuo_torcido_na_medida {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (F : Finset Nat.Primes) (hF : nS F ∣ M) (x : ZMod M) :
    vacuoTorcido β φ F (ponto x)
      = ∑ ξ, medida φ ξ * ψ (x * ξ) * ((janela F ξ.val : ℝ) : ℂ) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.medida_real` (proof elided · prova elidida)

> A medida espectral como número real.

```lean
theorem medida_real {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (ξ : ZMod M) :
    medida φ ξ = (((medida φ ξ).re : ℝ) : ℂ) ∧ 0 ≤ (medida φ ξ).re := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_cota_no_nivel` (proof elided · prova elidida)

> ★★★★ A COTA NO NÍVEL `M`: `‖A_F(x/M)‖ ≤ A_F(0)`.

```lean
theorem a_cota_no_nivel {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ) (F : Finset Nat.Primes)
    (hF : nS F ∣ M) (x : ZMod M) :
    ‖vacuoTorcido β φ F (ponto x)‖ ≤ ∏ p ∈ F, (1 - peso β (p : ℕ)) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_cota_do_vacuo_torcido` (proof elided · prova elidida)

> ★★★★ A COTA DO VÁCUO TORCIDO, para todo β e todo `r`:
>     `‖Σ_{S⊆F} (−1)^{|S|} n_S^{−β} φ(e(n_S r))‖ ≤ ∏_{p∈F} (1 − p^{−β})`, isto é,
>     `|φ(e(r) Q_F)| ≤ φ(Q_F)`.

```lean
theorem a_cota_do_vacuo_torcido {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (F : Finset Nat.Primes) (r : ℚ) :
    ‖vacuoTorcido β φ F r‖ ≤ ∏ p ∈ F, (1 - peso β (p : ℕ)) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.os_primos_da_classe_divergem` (proof elided · prova elidida)

> ★★★ OS PRIMOS DE UMA CLASSE INVERTÍVEL DIVERGEM: `Σ_{p ≡ a (mod q)} 1/p = ∞`. Da cota
>     inferior da série L da classe (Dirichlet, na Mathlib) perto de `s = 1`: se a soma de `1/p`
>     convergisse, a cauda além de `P` seria pequena, e `log p / p^{1+η} ≤ (1/η)(1/p)` daria
>     `c₀/η − C ≤ A + B + cauda/η`, impossível para `η` pequeno.

```lean
theorem os_primos_da_classe_divergem {q : ℕ} [NeZero q] {a : ZMod q} (ha : IsUnit a) :
    ¬ Summable (fun n : ℕ => if n.Prime ∧ (n : ZMod q) = a then (1 : ℝ) / n else 0) := …
```

**def** `TGLExt.AErgodicidadeDeBostConnes.coefGalois`

> O coeficiente de Fourier de Galois do estado no denominador `N`, para um caráter de
>     Dirichlet `χ`: `Ĝ(χ) = Σ_{u ∈ (ℤ/N)ˣ} χ(u⁻¹) φ(e(u/N))`.

```lean
def coefGalois (φ : Monomio → ℂ) (χ : DirichletCharacter ℂ N) : ℂ :=
  ∑ u : (ZMod N)ˣ, χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * gM φ (u : ZMod N)
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_torcao` (proof elided · prova elidida)

```lean
theorem a_torcao (φ : Monomio → ℂ) (χ : DirichletCharacter ℂ N) (w : (ZMod N)ˣ) :
    ∑ u : (ZMod N)ˣ, χ ((u⁻¹ : (ZMod N)ˣ) : ZMod N) * gM φ ((w : ZMod N) * (u : ZMod N))
      = χ (w : ZMod N) * coefGalois φ χ := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.o_vacuo_torcido_em_galois` (proof elided · prova elidida)

> O vácuo torcido no ponto `u/N` é a combinação das translações de Galois.

```lean
theorem o_vacuo_torcido_em_galois {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (F : Finset Nat.Primes) (u : ZMod N) :
    vacuoTorcido β φ F (ponto u)
      = ∑ S ∈ F.powerset, (-1 : ℂ) ^ S.card * ((peso β (nS S) : ℝ) : ℂ)
          * gM φ ((nS S : ZMod N) * u) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_cota_de_galois` (proof elided · prova elidida)

> ★★★★ A COTA DE GALOIS, para todo β: para primos `F` primos com `N`,
>     `‖∏_{p∈F} (1 − χ(p) p^{−β})‖ · ‖Ĝ(χ)‖ ≤ φ(N) ∏_{p∈F} (1 − p^{−β})`.

```lean
theorem a_cota_de_galois {β : ℝ} {φ : Monomio → ℂ} (hφ : EstadoKMS β φ)
    (χ : DirichletCharacter ℂ N) (F : Finset Nat.Primes) (hF : ∀ p ∈ F, Nat.Coprime p N) :
    ‖∏ p ∈ F, (1 - ((peso β (p : ℕ) : ℝ) : ℂ) * χ (p : ZMod N))‖ * ‖coefGalois φ χ‖
      ≤ N.totient * ∏ p ∈ F, (1 - peso β (p : ℕ)) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.um_fator` (proof elided · prova elidida)

> Uma desigualdade de um fator: `(1 − t)(1 + c t) ≤ ‖1 − ζ t‖` com `c = 1 − Re ζ`,
>     `0 ≤ t ≤ 1`, `‖ζ‖ ≤ 1`.

```lean
theorem um_fator {ζ : ℂ} (hζ : ‖ζ‖ ≤ 1) {t : ℝ} (ht0 : 0 ≤ t) :
    (1 - t) * (1 + (1 - ζ.re) * t) ≤ ‖1 - (t : ℂ) * ζ‖ := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.prod_um_mais_ge` (proof elided · prova elidida)

> `∏ (1 + c t_p) ≥ 1 + c Σ t_p`.

```lean
theorem prod_um_mais_ge {ι : Type*} (F : Finset ι) (x : ι → ℝ) (hx : ∀ i ∈ F, 0 ≤ x i) :
    1 + ∑ i ∈ F, x i ≤ ∏ i ∈ F, (1 + x i) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.peso_ge_inv` (proof elided · prova elidida)

```lean
theorem peso_ge_inv {β : ℝ} (hβ1 : β ≤ 1) (p : Nat.Primes) :
    1 / ((p : ℕ) : ℝ) ≤ peso β (p : ℕ) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.peso_lt_um` (proof elided · prova elidida)

```lean
theorem peso_lt_um {β : ℝ} (hβ : 0 < β) (p : Nat.Primes) : peso β (p : ℕ) < 1 := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_classe_e_ilimitada` (proof elided · prova elidida)

> Os primos da classe `a` (mod `N`), com `a` invertível, têm `Σ p^{−β}` ilimitada para
>     `β ≤ 1`.

```lean
theorem a_classe_e_ilimitada {β : ℝ} (hβ1 : β ≤ 1) {a : ZMod N} (ha : IsUnit a) (K : ℝ) :
    ∃ F : Finset Nat.Primes, (∀ p ∈ F, ((p : ℕ) : ZMod N) = a) ∧ K < ∑ p ∈ F, peso β (p : ℕ) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_parte_de_galois_some` (proof elided · prova elidida)

> ★★★★ A PARTE DE GALOIS SOME ABAIXO DE 1: para `0 < β ≤ 1` e todo caráter de Dirichlet
>     `χ ≠ 1`, `Ĝ(χ) = 0`.

```lean
theorem a_parte_de_galois_some {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1) {φ : Monomio → ℂ}
    (hφ : EstadoKMS β φ) (χ : DirichletCharacter ℂ N) (hχ : χ ≠ 1) : coefGalois φ χ = 0 := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.constante_nas_unidades` (proof elided · prova elidida)

> ★★★★ O ESTADO É CONSTANTE NAS CLASSES INVERTÍVEIS: para `0 < β ≤ 1`,
>     `φ(e(u/N)) = φ(e(1/N))` para toda unidade `u` de `ℤ/N`.

```lean
theorem constante_nas_unidades {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1) {φ : Monomio → ℂ}
    (hφ : EstadoKMS β φ) (u : (ZMod N)ˣ) : gM φ (u : ZMod N) = gM φ (1 : ZMod N) := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_hipotese_ergodica_vale_abaixo_de_um` (proof elided · prova elidida)

> ★★★★★ A HIPÓTESE ERGÓDICA É TEOREMA ABAIXO DE 1: para `0 < β ≤ 1`, todo estado KMS_β de
>     Bost–Connes é Galois-invariante: `HipoteseErgodica β` de `AParedeAbaixoDeUmDeBostConnes`.

```lean
theorem a_hipotese_ergodica_vale_abaixo_de_um {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1) :
    HipoteseErgodica β := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.o_estado_kms_e_unico_abaixo_de_um` (proof elided · prova elidida)

> ★★★★★ O ESTADO KMS_β É ÚNICO ABAIXO DE 1 [KNOWN: Bost–Connes, 1995]: para `0 < β ≤ 1`, dois
>     estados KMS_β coincidem em todo monômio de índices positivos.

```lean
theorem o_estado_kms_e_unico_abaixo_de_um {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1)
    {φ ψ : Monomio → ℂ} (hφ : EstadoKMS β φ) (hψ : EstadoKMS β ψ) {x : Monomio}
    (hm : 0 < x.m) (hn : 0 < x.n) : φ x = ψ x := …
```

**theorem** `TGLExt.AErgodicidadeDeBostConnes.a_ergodicidade_vale_exatamente_ate_um` (proof elided · prova elidida)

> ★★★★★ A TRANSIÇÃO DE FASE DE BOST–CONNES NA ERGODICIDADE: para `β > 0`, todo estado KMS_β
>     é Galois-invariante se e somente se `β ≤ 1`.

```lean
theorem a_ergodicidade_vale_exatamente_ate_um {β : ℝ} (hβ : 0 < β) :
    HipoteseErgodica β ↔ β ≤ 1 := …
```

### `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira` · v421 · 17 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/AEscolhaDaOrdemNaoMoveAFronteira.lean)

> # A escolha da ordem não move a fronteira
>
> Em `AJanelaNaOrdemLida` e `OCustoDaJanela`, o decisor que pula lê a ordem da própria fita (a
> primeira ocorrência de cada letra); na janela w, a tabela dele tem, em todo prefixo da ordem lida,
> no máximo (2ʷ + 1)·(2·tamanho do DAG + 1) registros, e, para k > 0, a escada de janela k + 1 tem
> pelo menos 2ᵏ registros no prefixo k. Este módulo trata das fórmulas que têm alguma ordem de
> janela w, mesmo que a ordem lida não dê janela w: para cada w, existe uma função que coincide com
> o bit SAT em toda fórmula sem ordem de janela w e que uma TM2 calcula em tempo polinomial se e
> somente se vale `AFronteira`.
>
> * `TemOrdemDeJanela w f`: existe uma lista sem repetição dos índices em que cada cláusula cabe em w
>   posições seguidas. A ordem só é afirmada como existente.
> * `classe_tem_ordem`: toda fórmula da classe da janela w na ordem lida tem ordem de janela w (a
>   ordem lida, nos índices, é a testemunha).
> * `toda_formula_tem_janela`: toda fórmula está na classe da janela cuja largura é o comprimento da
>   ordem lida (o número de letras distintas da fita).
> * A **fuga larga** escreve à frente da fórmula a cláusula ¬x₀ ∨ x₀ ∨ x₁ ∨ … ∨ x_w, sempre
>   verdadeira, o que preserva o bit SAT (`decideSAT_fugaLarga`); a cláusula tem w + 1 letras
>   distintas, então nenhuma ordem dá janela w à fórmula resultante (`fugaLarga_escapa`). Na fita é
>   empilhar uma palavra fixa: para cada w, uma máquina TM2 com cota de tempo 1
>   (`maquinaDoPrefixo`, `escritorDaFugaLarga`).
> * ★ `achar_a_ordem_nao_move_a_fronteira w`: `AFronteiraForaDe (TemOrdemDeJanela w) ↔ AFronteira`.
> * ★ `a_classe_da_janela_nao_move_a_fronteira w`: o mesmo para a classe da janela na ordem lida.
> * ★ `a_largura_e_o_preco`: toda fórmula está na classe da janela w para algum w; para cada w, a
>   tabela do decisor que pula tem, na classe da janela w, cota polinomial no comprimento da
>   codificação da fórmula; e, para cada w, `AFronteiraForaDe` da classe da janela na ordem lida e
>   a de `TemOrdemDeJanela w` equivalem a `AFronteira`.
>
> As cotas desta família são da tabela do decisor que pula, não do tempo na fita. Para este decisor,
> nenhum polinômio em (w + tamanho do DAG) limita a tabela
> (`OCustoDaJanela.nao_ha_cota_polinomial_na_largura`).
>
> Literatura [KNOWN], não tipada aqui: para w ≥ 1, `TemOrdemDeJanela w f` equivale a dizer que o
> grafo das letras que partilham cláusula tem largura de banda ≤ w − 1. Para w fixo, decidir isso é
> polinomial (Saxe, 1980, programação dinâmica em n^O(w)); com w na entrada, é NP-completo
> (Papadimitriou, 1976). `AFronteira` segue [OPEN].

**def** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.TemOrdemDeJanela`

> [DEF] A fórmula tem uma ordem de janela w: uma lista sem repetição dos índices em que cada cláusula cabe
> em w posições seguidas.

```lean
def TemOrdemDeJanela (w : ℕ) (f : FormulaCrua) : Prop :=
  ∃ π : List ℕ, π.Nodup ∧ ∀ C ∈ f, ∃ i, ∀ p ∈ C, p.1 ∈ (π.take (i + w)).drop i
```

**theorem** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.classe_tem_ordem` (proof elided · prova elidida)

> A classe da janela na ordem lida tem ordem de janela w: a própria ordem lida, lida nos índices.

```lean
theorem classe_tem_ordem (w : ℕ) (f : FormulaCrua) (hf : ClasseDaJanela w f) :
    TemOrdemDeJanela w f := …
```

**theorem** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.toda_formula_tem_janela` (proof elided · prova elidida)

> Toda fórmula está na classe da janela cuja largura é o comprimento da ordem lida (o número das
> suas letras distintas).

```lean
theorem toda_formula_tem_janela (f : FormulaCrua) :
    ClasseDaJanela (ordemLida (paraCNF f)).length f := …
```

**def** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.clausulaLarga`

> [DEF] A cláusula larga ¬x₀ ∨ x₀ ∨ x₁ ∨ … ∨ x_w: sempre verdadeira, com w + 1 letras distintas.

```lean
def clausulaLarga (w : ℕ) : List (ℕ × Bool) := (0, false) :: (List.range (w + 1)).map fun i => (i, true)
```

**def** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.fugaLarga`

> [DEF] A fuga larga: escrever a cláusula larga à frente da fórmula.

```lean
def fugaLarga (w : ℕ) (f : FormulaCrua) : FormulaCrua := clausulaLarga w :: f
```

**theorem** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.fugaLarga_escapa` (proof elided · prova elidida)

> Nenhuma ordem dá janela w à fuga larga: a cláusula larga tem w + 1 letras distintas e a janela tem no
> máximo w posições.

```lean
theorem fugaLarga_escapa (w : ℕ) (f : FormulaCrua) : ¬ TemOrdemDeJanela w (fugaLarga w f) := …
```

**theorem** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.satcru_fugaLarga` (proof elided · prova elidida)

> A fuga larga preserva a satisfazibilidade.

```lean
theorem satcru_fugaLarga (w : ℕ) (f : FormulaCrua) : SATcru (fugaLarga w f) ↔ SATcru f := …
```

**theorem** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.decideSAT_fugaLarga` (proof elided · prova elidida)

> A fuga larga preserva o bit SAT.

```lean
theorem decideSAT_fugaLarga (w : ℕ) (f : FormulaCrua) : decideSAT (fugaLarga w f) = decideSAT f := …
```

**def** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.empilha`

> Empilha as letras de u, a última primeiro, e segue com q: no fim a pilha começa por u.

```lean
def empilha : List Simbolo → TM2.Stmt (fun _ : Unit => Simbolo) Unit Unit →
    TM2.Stmt (fun _ : Unit => Simbolo) Unit Unit
  | [], q => q
  | a :: u, q => empilha u (.push () (fun _ => a) q)
```

**theorem** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.stepAux_empilha` (proof elided · prova elidida)

```lean
theorem stepAux_empilha (u : List Simbolo) :
    ∀ (q : TM2.Stmt (fun _ : Unit => Simbolo) Unit Unit) (v : Unit)
      (S : ∀ _ : Unit, List Simbolo),
      TM2.stepAux (empilha u q) v S = TM2.stepAux q v (Function.update S () (u ++ S ())) := …
```

**def** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.maquinaDoPrefixo`

> Entrada e saída na mesma pilha; um comando empilha a palavra u.

```lean
def maquinaDoPrefixo (u : List Simbolo) : FinTM2 where
  K := Unit
  k₀ := ()
  k₁ := ()
  Γ := fun _ => Simbolo
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
  σ := Unit
  initialState := ()
  Λ := Unit
  main := ()
  m _ := empilha u .halt
```

**def** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.maquinaDoPrefixo_run`

```lean
def maquinaDoPrefixo_run (u w : List Simbolo) :
    TM2OutputsInTime (maquinaDoPrefixo u) w (some (u ++ w)) 1 := by
  refine ⟨⟨1, ?_⟩, le_rfl⟩
  change some (TM2.stepAux (empilha u .halt) () (initList (maquinaDoPrefixo u) w).stk) =
    some (haltList (maquinaDoPrefixo u) (u ++ w))
  rw [stepAux_empilha]
  apply congrArg some
  apply (TM2.Cfg.mk.injEq ..).mpr
  refine ⟨rfl, rfl, funext ?_⟩
  intro k
  cases k
  rfl
```

**theorem** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.codificaSoFormula_cons` (proof elided · prova elidida)

> Na fita, uma cláusula à frente é a palavra dela à frente.

```lean
theorem codificaSoFormula_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := …
```

**def** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.escritorDaFugaLarga`

> A fuga larga na fita, com cota de tempo 1 (no máximo um passo).

```lean
noncomputable def escritorDaFugaLarga (w : ℕ) :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula (fugaLarga w) where
  tm := maquinaDoPrefixo (codificaClausula (clausulaLarga w))
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 1
  outputsFun := by
    intro f
    change TM2OutputsInTime (maquinaDoPrefixo (codificaClausula (clausulaLarga w)))
      ((codificaSoFormula f).map id) (some ((codificaSoFormula (fugaLarga w f)).map id)) _
    simp only [List.map_id_fun, Polynomial.eval_one]
    have h := maquinaDoPrefixo_run (codificaClausula (clausulaLarga w)) (codificaSoFormula f)
    rw [← codificaSoFormula_cons] at h
    exact h
```

**theorem** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.achar_a_ordem_nao_move_a_fronteira` (proof elided · prova elidida)

> ★ **ACHAR A ORDEM NÃO MOVE A FRONTEIRA**: existe uma função que coincide com o bit SAT em toda
> fórmula sem ordem de janela w (nas que têm alguma, o valor é livre) e que uma TM2 calcula em tempo
> polinomial se e somente se vale `AFronteira`.

```lean
theorem achar_a_ordem_nao_move_a_fronteira (w : ℕ) :
    AFronteiraForaDe (TemOrdemDeJanela w) ↔ AFronteira := …
```

**theorem** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.a_classe_da_janela_nao_move_a_fronteira` (proof elided · prova elidida)

> ★ O mesmo para a classe da janela na ordem lida.

```lean
theorem a_classe_da_janela_nao_move_a_fronteira (w : ℕ) :
    AFronteiraForaDe (ClasseDaJanela w) ↔ AFronteira := …
```

**theorem** `TGLExt.AEscolhaDaOrdemNaoMoveAFronteira.a_largura_e_o_preco` (proof elided · prova elidida)

> ★ **A LARGURA É O PREÇO**: toda fórmula está na classe da janela w para algum w; para cada w, a
> tabela do decisor que pula tem, na classe da janela w, cota polinomial no comprimento da
> codificação da fórmula; e, para cada w, `AFronteiraForaDe` da classe da janela na ordem lida e a
> de `TemOrdemDeJanela w` equivalem a `AFronteira`.

```lean
theorem a_largura_e_o_preco :
    (∀ f : FormulaCrua, ∃ w, ClasseDaJanela w f) ∧
    (∀ w, CotaPolinomialPulando (ClasseDaJanela w)) ∧
    (∀ w, AFronteiraForaDe (ClasseDaJanela w) ↔ AFronteira) ∧
    (∀ w, AFronteiraForaDe (TemOrdemDeJanela w) ↔ AFronteira) := …
```

