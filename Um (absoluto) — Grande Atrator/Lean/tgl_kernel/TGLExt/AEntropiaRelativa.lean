import TGLExt.ModularRemainderDensity

/-!
# A entropia relativa e a desigualdade de Lindblad

A entropia relativa `S(ρ‖σ) = Re tr(ρ (log ρ − log σ))` é a parte real de
`ModularRemainderDensity.relativeEntropy`, de `TGLExt.ModularRemainderDensity`. Aqui se prova que
um transporte com forma de Kraus que guarda o traço não a aumenta, para `ρ ≥ 0`, `σ > 0` e a
imagem de `σ` positiva definida. O caminho é variacional: `S` é o limite de uma primitiva em `t`,
e a derivada da primitiva é o supremo de sondas lineares no par `(ρ, σ)`. Um transporte leva cada
sonda numa sonda do par de partida (Kadison–Schwarz), e por isso o supremo não cresce.

* ★ `a_forma_espectral`: `S(ρ‖σ) = ∑ |⟨v_j,u_i⟩|² · p_i (log p_i − log q_j)`.
* ★★ `klein`, `a_entropia_relativa_nao_e_negativa` e ★★★ `a_entropia_relativa_so_se_anula_no_proprio`.
* ★★ `a_sonda_fica_abaixo`, `uma_sonda_chega_la`; ★★★ `o_criterio_das_sondas`.
* ★★★★ `o_transporte_nao_aumenta_a_entropia`: para todo mapa com forma de Kraus que guarda o
  traço, com `ρ ≥ 0`, `σ > 0` e a imagem de `σ` positiva definida
  [KNOWN: Lindblad 1975; Uhlmann 1977].
* ★★ `a_cota_por_cima` e ★★★ `no_proprio_estado_a_entropia_vai_a_zero`: com `σ > 0`, `ρ_a ≥ 0` e
  `tr ρ_a = tr σ`, `ρ_a → σ` obriga `S(ρ_a‖σ) → 0`.

Dimensão finita, estados fiéis onde o logaritmo pede. `AFronteira` não é tocada.
Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.AEntropiaRelativa

open Matrix Filter Topology
open scoped ComplexOrder

variable {ι : Type} [Fintype ι] [DecidableEq ι]

/-! ## 1. A entropia relativa e a sua forma espectral -/

/-- A entropia relativa `S(ρ‖σ) = Re tr(ρ (log ρ − log σ))`: a parte real de
    `ModularRemainderDensity.relativeEntropy`, de `TGLExt.ModularRemainderDensity`. -/
noncomputable def entropiaRelativa (ρ σ : Matrix ι ι ℂ) : ℝ :=
  (ModularRemainderDensity.relativeEntropy ρ σ).re

/-- A base própria de uma matriz autoadjunta, como matriz. -/
noncomputable def base {A : Matrix ι ι ℂ} (hA : A.IsHermitian) : Matrix ι ι ℂ :=
  (hA.eigenvectorUnitary : Matrix ι ι ℂ)

theorem base_adj_mul {A : Matrix ι ι ℂ} (hA : A.IsHermitian) : (base hA)ᴴ * base hA = 1 :=
  Matrix.mem_unitaryGroup_iff'.mp hA.eigenvectorUnitary.2

theorem base_mul_adj {A : Matrix ι ι ℂ} (hA : A.IsHermitian) : base hA * (base hA)ᴴ = 1 :=
  Matrix.mem_unitaryGroup_iff.mp hA.eigenvectorUnitary.2

/-- A matriz diagonal real. -/
noncomputable def dg (a : ι → ℝ) : Matrix ι ι ℂ := diagonal fun i => ((a i : ℝ) : ℂ)

theorem na_base {A : Matrix ι ι ℂ} (hA : A.IsHermitian) :
    A = base hA * dg hA.eigenvalues * (base hA)ᴴ := by
  have h := hA.spectral_theorem
  rw [Unitary.conjStarAlgAut_apply] at h
  exact h

theorem funcao_na_base {A : Matrix ι ι ℂ} (hA : A.IsHermitian) (f : ℝ → ℝ) :
    cfc f A = base hA * dg (fun i => f (hA.eigenvalues i)) * (base hA)ᴴ := by
  rw [hA.cfc_eq, Matrix.IsHermitian.cfc, Unitary.conjStarAlgAut_apply]
  rfl

/-- O peso da passagem da base de `ρ` para a base de `σ`: `|⟨v_j, u_i⟩|²`. -/
noncomputable def passagem {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    Matrix ι ι ℂ := (base hσ)ᴴ * base hρ

theorem passagem_adj_mul {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    (passagem hρ hσ)ᴴ * passagem hρ hσ = 1 := by
  unfold passagem
  rw [conjTranspose_mul, conjTranspose_conjTranspose]
  calc (base hρ)ᴴ * base hσ * ((base hσ)ᴴ * base hρ)
      = (base hρ)ᴴ * (base hσ * (base hσ)ᴴ) * base hρ := by simp only [Matrix.mul_assoc]
    _ = 1 := by rw [base_mul_adj, Matrix.mul_one, base_adj_mul]

theorem passagem_mul_adj {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    passagem hρ hσ * (passagem hρ hσ)ᴴ = 1 := by
  unfold passagem
  rw [conjTranspose_mul, conjTranspose_conjTranspose]
  calc (base hσ)ᴴ * base hρ * ((base hρ)ᴴ * base hσ)
      = (base hσ)ᴴ * (base hρ * (base hρ)ᴴ) * base hσ := by simp only [Matrix.mul_assoc]
    _ = 1 := by rw [base_mul_adj, Matrix.mul_one, base_adj_mul]

/-- Os pesos somam um em cada coluna. -/
theorem soma_dos_pesos {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) (i : ι) :
    ∑ j, Complex.normSq (passagem hρ hσ j i) = 1 := by
  have h := congrFun (congrFun (passagem_adj_mul hρ hσ) i) i
  rw [Matrix.mul_apply, Matrix.one_apply_eq] at h
  have h2 : ((∑ j, Complex.normSq (passagem hρ hσ j i) : ℝ) : ℂ) = 1 := by
    rw [← h, Complex.ofReal_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [conjTranspose_apply, Complex.star_def, Complex.normSq_eq_conj_mul_self]
  exact_mod_cast h2

/-- Os pesos somam um em cada linha. -/
theorem soma_dos_pesos' {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) (j : ι) :
    ∑ i, Complex.normSq (passagem hρ hσ j i) = 1 := by
  have h := congrFun (congrFun (passagem_mul_adj hρ hσ) j) j
  rw [Matrix.mul_apply, Matrix.one_apply_eq] at h
  have h2 : ((∑ i, Complex.normSq (passagem hρ hσ j i) : ℝ) : ℂ) = 1 := by
    rw [← h, Complex.ofReal_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [conjTranspose_apply, Complex.star_def, Complex.mul_conj]
  exact_mod_cast h2

/-- O traço do produto lido nas duas bases. -/
theorem traco_nas_duas_bases {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian)
    (a b : ι → ℝ) :
    (trace (base hρ * dg a * (base hρ)ᴴ * (base hσ * dg b * (base hσ)ᴴ))).re
      = ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i) * (a i * b j) := by
  have e : trace (base hρ * dg a * (base hρ)ᴴ * (base hσ * dg b * (base hσ)ᴴ))
      = trace (passagem hρ hσ * dg a * (passagem hρ hσ)ᴴ * dg b) := by
    unfold passagem
    rw [conjTranspose_mul, conjTranspose_conjTranspose,
      show base hρ * dg a * (base hρ)ᴴ * (base hσ * dg b * (base hσ)ᴴ)
        = (base hρ * dg a * (base hρ)ᴴ * (base hσ * dg b)) * (base hσ)ᴴ by
          simp only [Matrix.mul_assoc], Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc]
  rw [e, Matrix.trace, Complex.re_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Matrix.diag_apply, dg, dg, Matrix.mul_diagonal, Matrix.mul_apply, Finset.sum_mul,
    Complex.re_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Matrix.mul_diagonal, conjTranspose_apply, Complex.star_def]
  have : passagem hρ hσ j i * ((a i : ℝ) : ℂ) * (starRingEnd ℂ) (passagem hρ hσ j i) * ((b j : ℝ) : ℂ)
      = ((Complex.normSq (passagem hρ hσ j i) * (a i * b j) : ℝ) : ℂ) := by
    push_cast
    rw [← Complex.mul_conj]
    ring
  rw [this, Complex.ofReal_re]

/-- O traço real de `ρ` é a soma dos valores próprios. -/
theorem traco_real {ρ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) :
    (trace ρ).re = ∑ i, hρ.eigenvalues i := by
  rw [hρ.trace_eq_sum_eigenvalues, Complex.re_sum]
  rfl

theorem dg_mul (a b : ι → ℝ) : dg a * dg b = dg (fun i => a i * b i) := by
  unfold dg
  rw [diagonal_mul_diagonal]
  congr 1
  funext i
  push_cast
  rfl

/-- ★ A FORMA ESPECTRAL: `S(ρ‖σ) = ∑ |⟨v_j,u_i⟩|² · p_i (log p_i − log q_j)`. -/
theorem a_forma_espectral {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    entropiaRelativa ρ σ = ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i)
      * (hρ.eigenvalues i * (Real.log (hρ.eigenvalues i) - Real.log (hσ.eigenvalues j))) := by
  have h1 : (trace (ρ * logRho ρ)).re
      = ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i)
          * (hρ.eigenvalues i * Real.log (hρ.eigenvalues i)) := by
    have e : trace (ρ * logRho ρ)
        = trace (dg fun i => hρ.eigenvalues i * Real.log (hρ.eigenvalues i)) := by
      unfold logRho
      rw [funcao_na_base hρ]
      refine (congrArg (fun M => trace (M * (base hρ * dg (fun i => Real.log (hρ.eigenvalues i))
        * (base hρ)ᴴ))) (na_base hρ)).trans ?_
      calc trace (base hρ * dg hρ.eigenvalues * (base hρ)ᴴ
              * (base hρ * dg (fun i => Real.log (hρ.eigenvalues i)) * (base hρ)ᴴ))
          = trace (base hρ * (dg hρ.eigenvalues * ((base hρ)ᴴ * base hρ)
              * dg (fun i => Real.log (hρ.eigenvalues i))) * (base hρ)ᴴ) := by
            simp only [Matrix.mul_assoc]
        _ = _ := by
            rw [base_adj_mul, Matrix.mul_one, dg_mul, Matrix.trace_mul_comm, ← Matrix.mul_assoc,
              base_adj_mul, Matrix.one_mul]
    rw [e, Finset.sum_comm]
    simp only [← Finset.sum_mul, soma_dos_pesos, one_mul]
    rw [dg, Matrix.trace_diagonal, Complex.re_sum]
    rfl
  have h2 : (trace (ρ * logRho σ)).re
      = ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i)
          * (hρ.eigenvalues i * Real.log (hσ.eigenvalues j)) := by
    unfold logRho
    rw [funcao_na_base hσ]
    refine (congrArg (fun M => (trace (M * (base hσ * dg (fun i => Real.log (hσ.eigenvalues i))
        * (base hσ)ᴴ))).re) (na_base hρ)).trans ?_
    exact traco_nas_duas_bases hρ hσ _ (fun j => Real.log (hσ.eigenvalues j))
  unfold entropiaRelativa ModularRemainderDensity.relativeEntropy
  rw [Matrix.mul_sub, Matrix.trace_sub, Complex.sub_re, h1, h2, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-! ## 2. Klein: a entropia relativa não é negativa e só se anula no próprio estado -/

/-- `p log(p/q) ≥ p − q`, com igualdade só em `p = q`. -/
theorem klein_escalar {p q : ℝ} (hp : 0 ≤ p) (hq : 0 < q) :
    p - q ≤ p * (Real.log p - Real.log q) := by
  rcases hp.eq_or_lt with h | h
  · rw [← h]; simp [hq.le]
  · have h1 := Real.log_le_sub_one_of_pos (div_pos hq h)
    rw [Real.log_div hq.ne' h.ne'] at h1
    have h2 := mul_le_mul_of_nonneg_left h1 h.le
    have h3 : p * (q / p - 1) = q - p := by field_simp
    linarith

theorem klein_escalar_igual {p q : ℝ} (hp : 0 ≤ p) (hq : 0 < q)
    (h : p * (Real.log p - Real.log q) = p - q) : p = q := by
  rcases hp.eq_or_lt with h0 | h0
  · rw [← h0] at h ⊢
    simp at h
    exact absurd h hq.ne'
  · by_contra hne
    have hne' : q / p ≠ 1 := by
      intro e
      exact hne ((div_eq_one_iff_eq h0.ne').mp e).symm
    have h1 := Real.log_lt_sub_one_of_pos (div_pos hq h0) hne'
    rw [Real.log_div hq.ne' h0.ne'] at h1
    have h2 := mul_lt_mul_of_pos_left h1 h0
    have h3 : p * (q / p - 1) = q - p := by field_simp
    linarith

/-- A diferença dos traços na forma espectral. -/
theorem diferenca_dos_tracos {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i) * (hρ.eigenvalues i - hσ.eigenvalues j)
      = (trace ρ).re - (trace σ).re := by
  simp only [mul_sub, Finset.sum_sub_distrib]
  rw [traco_real hρ, traco_real hσ]
  congr 1
  · rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_mul, soma_dos_pesos, one_mul]
  · refine Finset.sum_congr rfl fun j _ => ?_
    rw [← Finset.sum_mul, soma_dos_pesos', one_mul]

/-- ★★ KLEIN: `S(ρ‖σ) ≥ tr ρ − tr σ`; com o mesmo traço, `S(ρ‖σ) ≥ 0`. -/
theorem klein {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (hσ : σ.PosDef) :
    (trace ρ).re - (trace σ).re ≤ entropiaRelativa ρ σ := by
  rw [← diferenca_dos_tracos hρ.1 hσ.1, a_forma_espectral hρ.1 hσ.1]
  exact Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun i _ =>
    mul_le_mul_of_nonneg_left (klein_escalar (hρ.eigenvalues_nonneg i) (hσ.eigenvalues_pos j))
      (Complex.normSq_nonneg _)

theorem a_entropia_relativa_nao_e_negativa {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) (ht : trace ρ = trace σ) : 0 ≤ entropiaRelativa ρ σ := by
  have h := klein hρ hσ
  rwa [ht, sub_self] at h

/-- ★★★ Com o mesmo traço, `S(ρ‖σ) = 0` se e somente se `ρ = σ`. -/
theorem a_entropia_relativa_so_se_anula_no_proprio {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) (ht : trace ρ = trace σ) : entropiaRelativa ρ σ = 0 ↔ ρ = σ := by
  constructor
  · intro h0
    have hd := diferenca_dos_tracos hρ.1 hσ.1
    rw [ht, sub_self] at hd
    rw [a_forma_espectral hρ.1 hσ.1] at h0
    have hle : ∀ j ∈ (Finset.univ : Finset ι), ∀ i ∈ (Finset.univ : Finset ι),
        Complex.normSq (passagem hρ.1 hσ.1 j i) * (hρ.1.eigenvalues i - hσ.1.eigenvalues j)
          ≤ Complex.normSq (passagem hρ.1 hσ.1 j i) * (hρ.1.eigenvalues i
            * (Real.log (hρ.1.eigenvalues i) - Real.log (hσ.1.eigenvalues j))) := fun j _ i _ =>
      mul_le_mul_of_nonneg_left (klein_escalar (hρ.eigenvalues_nonneg i) (hσ.eigenvalues_pos j))
        (Complex.normSq_nonneg _)
    have h1 := (Finset.sum_eq_sum_iff_of_le (fun j hj => Finset.sum_le_sum (hle j hj))).mp
      (hd.trans h0.symm)
    have h2 : ∀ j i, passagem hρ.1 hσ.1 j i * ((hρ.1.eigenvalues i : ℝ) : ℂ)
        = ((hσ.1.eigenvalues j : ℝ) : ℂ) * passagem hρ.1 hσ.1 j i := by
      intro j i
      have h3 := (Finset.sum_eq_sum_iff_of_le (hle j (Finset.mem_univ j))).mp
        (h1 j (Finset.mem_univ j)) i (Finset.mem_univ i)
      rcases eq_or_ne (passagem hρ.1 hσ.1 j i) 0 with h4 | h4
      · rw [h4]; simp
      · have h5 : hρ.1.eigenvalues i = hσ.1.eigenvalues j :=
          klein_escalar_igual (hρ.eigenvalues_nonneg i) (hσ.eigenvalues_pos j)
            (mul_left_cancel₀ (fun h => h4 (Complex.normSq_eq_zero.mp h)) h3).symm
        rw [h5, mul_comm]
    have h6 : passagem hρ.1 hσ.1 * dg hρ.1.eigenvalues
        = dg hσ.1.eigenvalues * passagem hρ.1 hσ.1 := by
      ext j i
      rw [dg, dg, Matrix.mul_diagonal, Matrix.diagonal_mul]
      exact h2 j i
    calc ρ = base hρ.1 * dg hρ.1.eigenvalues * (base hρ.1)ᴴ := na_base hρ.1
      _ = base hσ.1 * ((base hσ.1)ᴴ * base hρ.1 * dg hρ.1.eigenvalues) * (base hρ.1)ᴴ := by
          rw [show base hσ.1 * ((base hσ.1)ᴴ * base hρ.1 * dg hρ.1.eigenvalues)
            = (base hσ.1 * (base hσ.1)ᴴ) * (base hρ.1 * dg hρ.1.eigenvalues) by
              simp only [Matrix.mul_assoc], base_mul_adj, Matrix.one_mul]
      _ = base hσ.1 * (dg hσ.1.eigenvalues * ((base hσ.1)ᴴ * base hρ.1)) * (base hρ.1)ᴴ := by
          rw [show (base hσ.1)ᴴ * base hρ.1 * dg hρ.1.eigenvalues
            = dg hσ.1.eigenvalues * ((base hσ.1)ᴴ * base hρ.1) from h6]
      _ = base hσ.1 * dg hσ.1.eigenvalues * (base hσ.1)ᴴ * (base hρ.1 * (base hρ.1)ᴴ) := by
          simp only [Matrix.mul_assoc]
      _ = σ := by rw [base_mul_adj, Matrix.mul_one]; exact (na_base hσ.1).symm
  · rintro rfl
    simp [entropiaRelativa, ModularRemainderDensity.relativeEntropy]

/-! ## 3. A forma variacional: um supremo de funções lineares do par -/

/-- O funcional linear no par `(ρ, σ)`: `2 Re tr(Xᴴρ) − t·Re tr(XᴴXρ) − Re tr(XXᴴσ)`. -/
noncomputable def sonda (t : ℝ) (X ρ σ : Matrix ι ι ℂ) : ℝ :=
  2 * (trace (Xᴴ * ρ)).re - t * (trace (Xᴴ * X * ρ)).re - (trace (X * Xᴴ * σ)).re

/-- O valor do supremo: `∑ |⟨v_j,u_i⟩|² p_i² / (t p_i + q_j)`. -/
noncomputable def resolvida (t : ℝ) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian)
    (hσ : σ.IsHermitian) : ℝ :=
  ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i)
    * (hρ.eigenvalues i ^ 2 / (t * hρ.eigenvalues i + hσ.eigenvalues j))

/-- A sonda escrita nas duas bases, com `X = V Y Uᴴ`. -/
theorem a_sonda_nas_duas_bases (t : ℝ) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian)
    (hσ : σ.IsHermitian) (Y : Matrix ι ι ℂ) :
    sonda t (base hσ * Y * (base hρ)ᴴ) ρ σ
      = ∑ j, ∑ i, (2 * ((starRingEnd ℂ) (Y j i) * passagem hρ hσ j i).re * hρ.eigenvalues i
          - (t * hρ.eigenvalues i + hσ.eigenvalues j) * Complex.normSq (Y j i)) := by
  set U := base hρ with hU
  set V := base hσ with hV
  set P := dg hρ.eigenvalues with hP
  set Q := dg hσ.eigenvalues with hQ
  have hUU : Uᴴ * U = 1 := base_adj_mul hρ
  have hVV : Vᴴ * V = 1 := base_adj_mul hσ
  have hX : (V * Y * Uᴴ)ᴴ = U * Yᴴ * Vᴴ := by
    simp only [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc]
  have c1 : ∀ Z : Matrix ι ι ℂ, Uᴴ * (U * Z) = Z := fun Z => by
    rw [← Matrix.mul_assoc, hUU, Matrix.one_mul]
  have c2 : ∀ Z : Matrix ι ι ℂ, Vᴴ * (V * Z) = Z := fun Z => by
    rw [← Matrix.mul_assoc, hVV, Matrix.one_mul]
  have e1 : trace ((V * Y * Uᴴ)ᴴ * ρ) = trace (Yᴴ * passagem hρ hσ * P) := by
    refine (congrArg (fun M => trace ((V * Y * Uᴴ)ᴴ * M)) (na_base hρ)).trans ?_
    change trace ((V * Y * Uᴴ)ᴴ * (U * P * Uᴴ)) = _
    rw [hX, show U * Yᴴ * Vᴴ * (U * P * Uᴴ) = (U * Yᴴ * Vᴴ * U * P) * Uᴴ by
      simp only [Matrix.mul_assoc], Matrix.trace_mul_comm]
    rw [show passagem hρ hσ = Vᴴ * U from rfl]
    simp only [Matrix.mul_assoc, c1]
  have e2 : trace ((V * Y * Uᴴ)ᴴ * (V * Y * Uᴴ) * ρ) = trace (Yᴴ * Y * P) := by
    refine (congrArg (fun M => trace ((V * Y * Uᴴ)ᴴ * (V * Y * Uᴴ) * M)) (na_base hρ)).trans ?_
    change trace ((V * Y * Uᴴ)ᴴ * (V * Y * Uᴴ) * (U * P * Uᴴ)) = _
    rw [hX, show U * Yᴴ * Vᴴ * (V * Y * Uᴴ) * (U * P * Uᴴ)
        = (U * Yᴴ * Vᴴ * (V * Y * Uᴴ) * (U * P)) * Uᴴ by
      simp only [Matrix.mul_assoc], Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc, c1, c2]
  have e3 : trace ((V * Y * Uᴴ) * (V * Y * Uᴴ)ᴴ * σ) = trace (Y * Yᴴ * Q) := by
    refine (congrArg (fun M => trace ((V * Y * Uᴴ) * (V * Y * Uᴴ)ᴴ * M)) (na_base hσ)).trans ?_
    change trace ((V * Y * Uᴴ) * (V * Y * Uᴴ)ᴴ * (V * Q * Vᴴ)) = _
    rw [hX, show V * Y * Uᴴ * (U * Yᴴ * Vᴴ) * (V * Q * Vᴴ)
        = (V * Y * Uᴴ * (U * Yᴴ * Vᴴ) * (V * Q)) * Vᴴ by
      simp only [Matrix.mul_assoc], Matrix.trace_mul_comm]
    simp only [Matrix.mul_assoc, c1, c2]
  have f1 : (trace (Yᴴ * passagem hρ hσ * P)).re
      = ∑ j, ∑ i, ((starRingEnd ℂ) (Y j i) * passagem hρ hσ j i).re * hρ.eigenvalues i := by
    rw [Matrix.trace, Complex.re_sum, Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Matrix.diag_apply, hP, dg, Matrix.mul_diagonal, Complex.re_mul_ofReal, Matrix.mul_apply,
      Complex.re_sum, Finset.sum_mul]
    rfl
  have f2 : (trace (Yᴴ * Y * P)).re
      = ∑ j, ∑ i, hρ.eigenvalues i * Complex.normSq (Y j i) := by
    rw [Matrix.trace, Complex.re_sum, Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Matrix.diag_apply, hP, dg, Matrix.mul_diagonal, Complex.re_mul_ofReal, Matrix.mul_apply,
      Complex.re_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [conjTranspose_apply, Complex.star_def, ← Complex.normSq_eq_conj_mul_self,
      Complex.ofReal_re, mul_comm]
  have f3 : (trace (Y * Yᴴ * Q)).re
      = ∑ j, ∑ i, hσ.eigenvalues j * Complex.normSq (Y j i) := by
    rw [Matrix.trace, Complex.re_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [Matrix.diag_apply, hQ, dg, Matrix.mul_diagonal, Complex.re_mul_ofReal, Matrix.mul_apply,
      Complex.re_sum, Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [conjTranspose_apply, Complex.star_def, Complex.mul_conj, Complex.ofReal_re, mul_comm]
  unfold sonda
  rw [e1, e2, e3, f1, f2, f3, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib,
    ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-- Todo `X` é da forma `V Y Uᴴ`. -/
theorem toda_matriz_nas_duas_bases {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian)
    (hσ : σ.IsHermitian) (X : Matrix ι ι ℂ) :
    X = base hσ * ((base hσ)ᴴ * X * base hρ) * (base hρ)ᴴ := by
  calc X = (base hσ * (base hσ)ᴴ) * X * (base hρ * (base hρ)ᴴ) := by
        rw [base_mul_adj, base_mul_adj, Matrix.one_mul, Matrix.mul_one]
    _ = _ := by simp only [Matrix.mul_assoc]

/-- O quadrado completo, termo a termo. -/
theorem quadrado_completo {p d : ℝ} (hd : 0 < d) (y w : ℂ) :
    2 * ((starRingEnd ℂ) y * w).re * p - d * Complex.normSq y
      = Complex.normSq w * (p ^ 2 / d) - d * Complex.normSq (y - ((p / d : ℝ) : ℂ) * w) := by
  simp only [Complex.normSq_apply, Complex.mul_re, Complex.conj_re, Complex.conj_im,
    Complex.sub_re, Complex.sub_im, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im]
  field_simp
  ring

/-- ★★ Toda sonda fica abaixo do valor resolvido. -/
theorem a_sonda_fica_abaixo (t : ℝ) (ht : 0 ≤ t) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) (X : Matrix ι ι ℂ) : sonda t X ρ σ ≤ resolvida t hρ.1 hσ.1 := by
  rw [toda_matriz_nas_duas_bases hρ.1 hσ.1 X, a_sonda_nas_duas_bases]
  refine Finset.sum_le_sum fun j _ => Finset.sum_le_sum fun i _ => ?_
  have hd : 0 < t * hρ.1.eigenvalues i + hσ.1.eigenvalues j :=
    add_pos_of_nonneg_of_pos (mul_nonneg ht (hρ.eigenvalues_nonneg i)) (hσ.eigenvalues_pos j)
  rw [quadrado_completo hd]
  have := mul_nonneg hd.le (Complex.normSq_nonneg
    (((base hσ.1)ᴴ * X * base hρ.1) j i
      - ((hρ.1.eigenvalues i / (t * hρ.1.eigenvalues i + hσ.1.eigenvalues j) : ℝ) : ℂ)
        * passagem hρ.1 hσ.1 j i))
  linarith

/-- ★★ E uma sonda chega lá. -/
theorem uma_sonda_chega_la (t : ℝ) (ht : 0 ≤ t) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) : ∃ X : Matrix ι ι ℂ, sonda t X ρ σ = resolvida t hρ.1 hσ.1 := by
  refine ⟨base hσ.1 * (Matrix.of fun j i =>
    ((hρ.1.eigenvalues i / (t * hρ.1.eigenvalues i + hσ.1.eigenvalues j) : ℝ) : ℂ)
      * passagem hρ.1 hσ.1 j i) * (base hρ.1)ᴴ, ?_⟩
  rw [a_sonda_nas_duas_bases]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => ?_
  have hd : 0 < t * hρ.1.eigenvalues i + hσ.1.eigenvalues j :=
    add_pos_of_nonneg_of_pos (mul_nonneg ht (hρ.eigenvalues_nonneg i)) (hσ.eigenvalues_pos j)
  rw [quadrado_completo hd, Matrix.of_apply, sub_self, map_zero, mul_zero, sub_zero]

/-! ## 4. Do supremo à entropia: a primitiva em `t` e o limite -/

/-- A primitiva: `∑ |⟨v_j,u_i⟩|² p_i (log(R p_i + q_j) − log q_j)`. -/
noncomputable def primitiva (R : ℝ) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian)
    (hσ : σ.IsHermitian) : ℝ :=
  ∑ j, ∑ i, Complex.normSq (passagem hρ hσ j i)
    * (hρ.eigenvalues i * (Real.log (R * hρ.eigenvalues i + hσ.eigenvalues j)
      - Real.log (hσ.eigenvalues j)))

theorem a_primitiva_no_zero {ρ σ : Matrix ι ι ℂ} (hρ : ρ.IsHermitian) (hσ : σ.IsHermitian) :
    primitiva 0 hρ hσ = 0 := by
  simp [primitiva]

theorem a_derivada_da_primitiva (R : ℝ) (hR : 0 ≤ R) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) :
    HasDerivAt (fun r => primitiva r hρ.1 hσ.1) (resolvida R hρ.1 hσ.1) R := by
  unfold primitiva resolvida
  refine HasDerivAt.fun_sum fun j _ => HasDerivAt.fun_sum fun i _ => ?_
  refine HasDerivAt.const_mul _ ?_
  have hd : 0 < R * hρ.1.eigenvalues i + hσ.1.eigenvalues j :=
    add_pos_of_nonneg_of_pos (mul_nonneg hR (hρ.eigenvalues_nonneg i)) (hσ.eigenvalues_pos j)
  have h1 : HasDerivAt (fun r => r * hρ.1.eigenvalues i + hσ.1.eigenvalues j)
      (hρ.1.eigenvalues i) R := by
    simpa using ((hasDerivAt_id R).mul_const (hρ.1.eigenvalues i)).add_const (hσ.1.eigenvalues j)
  have h2 := ((h1.log hd.ne').sub_const (Real.log (hσ.1.eigenvalues j))).const_mul
    (hρ.1.eigenvalues i)
  refine h2.congr_deriv ?_
  ring

theorem limite_escalar {p q : ℝ} (hp : 0 ≤ p) (hq : 0 < q) :
    Tendsto (fun R : ℝ => p * (Real.log (R * p + q) - Real.log q) - p * Real.log R) atTop
      (𝓝 (p * (Real.log p - Real.log q))) := by
  rcases hp.eq_or_lt with h | h
  · rw [← h]; simp
  · have h1 : Tendsto (fun R : ℝ => p + q / R) atTop (𝓝 (p + 0)) :=
      tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id)
    rw [add_zero] at h1
    have h2 := ((Real.continuousAt_log h.ne').tendsto.comp h1).sub_const (Real.log q)
    have h3 := h2.const_mul p
    refine h3.congr' ?_
    filter_upwards [eventually_gt_atTop (0 : ℝ)] with R hR
    have h4 : R * p + q = R * (p + q / R) := by field_simp
    have h5 : 0 < p + q / R := add_pos h (div_pos hq hR)
    simp only [Function.comp_apply]
    rw [h4, Real.log_mul hR.ne' h5.ne']
    ring

/-- ★★ `S(ρ‖σ)` é o limite da primitiva descontado `tr ρ · log R`. -/
theorem a_entropia_e_o_limite_da_primitiva {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef)
    (hσ : σ.PosDef) :
    Tendsto (fun R : ℝ => primitiva R hρ.1 hσ.1 - (trace ρ).re * Real.log R) atTop
      (𝓝 (entropiaRelativa ρ σ)) := by
  rw [a_forma_espectral hρ.1 hσ.1]
  have h : Tendsto (fun R : ℝ => ∑ j, ∑ i, Complex.normSq (passagem hρ.1 hσ.1 j i)
      * (hρ.1.eigenvalues i * (Real.log (R * hρ.1.eigenvalues i + hσ.1.eigenvalues j)
        - Real.log (hσ.1.eigenvalues j)) - hρ.1.eigenvalues i * Real.log R)) atTop
      (𝓝 (∑ j, ∑ i, Complex.normSq (passagem hρ.1 hσ.1 j i) * (hρ.1.eigenvalues i
        * (Real.log (hρ.1.eigenvalues i) - Real.log (hσ.1.eigenvalues j))))) :=
    tendsto_finsetSum _ fun j _ => tendsto_finsetSum _ fun i _ =>
      (limite_escalar (hρ.eigenvalues_nonneg i) (hσ.eigenvalues_pos j)).const_mul _
  refine h.congr fun R => ?_
  unfold primitiva
  have h1 : (trace ρ).re * Real.log R = ∑ j, ∑ i, Complex.normSq (passagem hρ.1 hσ.1 j i)
      * (hρ.1.eigenvalues i * Real.log R) := by
    rw [traco_real hρ.1, Finset.sum_mul, Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_mul, soma_dos_pesos, one_mul]
  rw [h1, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  ring

/-- ★★★ O CRITÉRIO: se toda sonda do par `(ρ', σ')` é dominada por uma sonda do par `(ρ, σ)`
    em todo `t ≥ 0`, e `tr ρ' = tr ρ`, então `S(ρ'‖σ') ≤ S(ρ‖σ)`. -/
theorem o_criterio_das_sondas {κ : Type} [Fintype κ] [DecidableEq κ] {ρ σ : Matrix ι ι ℂ}
    {ρ' σ' : Matrix κ κ ℂ} (hρ : ρ.PosSemidef) (hσ : σ.PosDef) (hρ' : ρ'.PosSemidef)
    (hσ' : σ'.PosDef) (htr : trace ρ' = trace ρ)
    (h : ∀ t : ℝ, 0 ≤ t → ∀ X : Matrix κ κ ℂ, ∃ Y : Matrix ι ι ℂ,
      sonda t X ρ' σ' ≤ sonda t Y ρ σ) :
    entropiaRelativa ρ' σ' ≤ entropiaRelativa ρ σ := by
  have hres : ∀ t : ℝ, 0 ≤ t → resolvida t hρ'.1 hσ'.1 ≤ resolvida t hρ.1 hσ.1 := by
    intro t ht
    obtain ⟨X, hX⟩ := uma_sonda_chega_la t ht hρ' hσ'
    obtain ⟨Y, hY⟩ := h t ht X
    exact (hX ▸ hY).trans (a_sonda_fica_abaixo t ht hρ hσ Y)
  let D : ℝ → ℝ := fun r => primitiva r hρ.1 hσ.1 - primitiva r hρ'.1 hσ'.1
  have hD : ∀ R, 0 ≤ R → HasDerivAt D (resolvida R hρ.1 hσ.1 - resolvida R hρ'.1 hσ'.1) R :=
    fun R hR => (a_derivada_da_primitiva R hR hρ hσ).sub (a_derivada_da_primitiva R hR hρ' hσ')
  have hmono : MonotoneOn D (Set.Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0)
      (fun s hs => (hD s hs).continuousAt.continuousWithinAt) ?_ ?_
    · intro s hs
      rw [interior_Ici] at hs
      exact (hD s (le_of_lt hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      rw [interior_Ici] at hs
      rw [(hD s (le_of_lt hs)).deriv]
      exact sub_nonneg.mpr (hres s (le_of_lt hs))
  have h0 : D 0 = 0 := by simp [D, a_primitiva_no_zero]
  refine le_of_tendsto_of_tendsto (a_entropia_e_o_limite_da_primitiva hρ' hσ')
    (a_entropia_e_o_limite_da_primitiva hρ hσ) ?_
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with R hR
  have h1 : 0 ≤ D R := h0 ▸ hmono (Set.self_mem_Ici) hR hR
  have h2 : primitiva R hρ'.1 hσ'.1 ≤ primitiva R hρ.1 hσ.1 := sub_nonneg.mp h1
  rw [htr]
  linarith

/-! ## 5. A desigualdade de Lindblad: nenhum transporte com forma de Kraus aumenta a entropia -/

theorem o_quadrado_no_estado_nao_e_negativo {κ : Type*} [Fintype κ] {ρ : Matrix ι ι ℂ}
    (hρ : ρ.PosSemidef) (C : Matrix κ ι ℂ) : 0 ≤ (trace (Cᴴ * C * ρ)).re := by
  classical
  rw [Matrix.mul_assoc, Matrix.trace_mul_comm]
  exact (Complex.nonneg_iff.mp (hρ.mul_mul_conjTranspose_same C).trace_nonneg).1

section Kraus

variable {κ : Type} [Fintype κ] [DecidableEq κ] {m : ℕ}

/-- O transporte com forma de Kraus: `∑ K ρ Kᴴ`. -/
noncomputable def transporte (K : Fin m → Matrix κ ι ℂ) (ρ : Matrix ι ι ℂ) : Matrix κ κ ℂ :=
  ∑ k, K k * ρ * (K k)ᴴ

/-- O dual: `∑ Kᴴ X K`. -/
noncomputable def transporteDual (K : Fin m → Matrix κ ι ℂ) (X : Matrix κ κ ℂ) :
    Matrix ι ι ℂ := ∑ k, (K k)ᴴ * X * K k

theorem o_transporte_e_o_dual (K : Fin m → Matrix κ ι ℂ) (ρ : Matrix ι ι ℂ)
    (X : Matrix κ κ ℂ) : trace (X * transporte K ρ) = trace (transporteDual K X * ρ) := by
  unfold transporte transporteDual
  rw [Matrix.mul_sum, Matrix.sum_mul, Matrix.trace_sum, Matrix.trace_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [show X * (K k * ρ * (K k)ᴴ) = (X * K k * ρ) * (K k)ᴴ by simp only [Matrix.mul_assoc],
    Matrix.trace_mul_comm]
  simp only [Matrix.mul_assoc]

theorem o_transporte_guarda_o_traco (K : Fin m → Matrix κ ι ℂ) (hK : ∑ k, (K k)ᴴ * K k = 1)
    (ρ : Matrix ι ι ℂ) : trace (transporte K ρ) = trace ρ := by
  have h := o_transporte_e_o_dual K ρ 1
  rw [Matrix.one_mul] at h
  rw [h]
  simp only [transporteDual, Matrix.mul_one, hK, Matrix.one_mul]

theorem o_transporte_guarda_o_positivo (K : Fin m → Matrix κ ι ℂ) {ρ : Matrix ι ι ℂ}
    (hρ : ρ.PosSemidef) : (transporte K ρ).PosSemidef :=
  Matrix.posSemidef_sum _ fun k _ => hρ.mul_mul_conjTranspose_same (K k)

theorem o_dual_do_transporte_guarda_o_adjunto (K : Fin m → Matrix κ ι ℂ) (X : Matrix κ κ ℂ) :
    transporteDual K Xᴴ = (transporteDual K X)ᴴ := by
  unfold transporteDual
  rw [conjTranspose_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  simp only [conjTranspose_mul, conjTranspose_conjTranspose, Matrix.mul_assoc]

/-- ★ Kadison–Schwarz com o resto escrito como soma de quadrados. -/
theorem kadison_schwarz_com_resto (K : Fin m → Matrix κ ι ℂ) (hK : ∑ k, (K k)ᴴ * K k = 1)
    (X : Matrix κ κ ℂ) :
    transporteDual K (Xᴴ * X) - (transporteDual K X)ᴴ * transporteDual K X
      = ∑ k, (X * K k - K k * transporteDual K X)ᴴ * (X * K k - K k * transporteDual K X) := by
  set Z := transporteDual K X with hZ
  have h1 : ∀ k, (X * K k - K k * Z)ᴴ * (X * K k - K k * Z)
      = (K k)ᴴ * (Xᴴ * X) * K k - ((K k)ᴴ * Xᴴ * K k) * Z - Zᴴ * ((K k)ᴴ * X * K k)
        + Zᴴ * ((K k)ᴴ * K k) * Z := by
    intro k
    simp only [conjTranspose_sub, conjTranspose_mul, Matrix.mul_sub, Matrix.sub_mul,
      Matrix.mul_assoc]
    abel
  simp only [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_mul,
    ← Finset.mul_sum, hK, Matrix.mul_one]
  have h2 : ∑ k, (K k)ᴴ * Xᴴ * K k = Zᴴ := o_dual_do_transporte_guarda_o_adjunto K X
  have h3 : ∑ k, (K k)ᴴ * X * K k = Z := rfl
  rw [h2, h3]
  unfold transporteDual
  abel

theorem kadison_schwarz_no_estado (K : Fin m → Matrix κ ι ℂ) (hK : ∑ k, (K k)ᴴ * K k = 1)
    {ρ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (X : Matrix κ κ ℂ) :
    (trace ((transporteDual K X)ᴴ * transporteDual K X * ρ)).re
      ≤ (trace (Xᴴ * X * transporte K ρ)).re := by
  rw [o_transporte_e_o_dual, ← sub_nonneg, ← Complex.sub_re, ← Matrix.trace_sub,
    ← Matrix.sub_mul, kadison_schwarz_com_resto K hK X, Matrix.sum_mul, Matrix.trace_sum,
    Complex.re_sum]
  exact Finset.sum_nonneg fun k _ => o_quadrado_no_estado_nao_e_negativo hρ _

/-- ★★★★ A DESIGUALDADE DE LINDBLAD [KNOWN: Lindblad 1975; Uhlmann 1977]: um transporte com forma
    de Kraus que guarda o traço não aumenta a entropia relativa, para `ρ ≥ 0`, `σ > 0` e a imagem
    de `σ` positiva definida. -/
theorem o_transporte_nao_aumenta_a_entropia (K : Fin m → Matrix κ ι ℂ)
    (hK : ∑ k, (K k)ᴴ * K k = 1) {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (hσ : σ.PosDef)
    (hσ' : (transporte K σ).PosDef) :
    entropiaRelativa (transporte K ρ) (transporte K σ) ≤ entropiaRelativa ρ σ := by
  refine o_criterio_das_sondas hρ hσ (o_transporte_guarda_o_positivo K hρ) hσ'
    (o_transporte_guarda_o_traco K hK ρ) fun t ht X => ⟨transporteDual K X, ?_⟩
  have h1 : trace (Xᴴ * transporte K ρ) = trace ((transporteDual K X)ᴴ * ρ) := by
    rw [o_transporte_e_o_dual, o_dual_do_transporte_guarda_o_adjunto]
  have h2 := kadison_schwarz_no_estado K hK hρ X
  have h3 := kadison_schwarz_no_estado K hK hσ.posSemidef Xᴴ
  rw [o_dual_do_transporte_guarda_o_adjunto, conjTranspose_conjTranspose,
    conjTranspose_conjTranspose] at h3
  unfold sonda
  rw [h1]
  have h4 := mul_le_mul_of_nonneg_left h2 ht
  linarith

end Kraus

/-! ## 6. A cota por cima e a continuidade no próprio estado -/

/-- A inversa de uma matriz positiva definida na sua base. -/
theorem inversa_na_base {σ : Matrix ι ι ℂ} (hσ : σ.PosDef) :
    σ⁻¹ = base hσ.1 * dg (fun j => (hσ.1.eigenvalues j)⁻¹) * (base hσ.1)ᴴ := by
  refine Matrix.inv_eq_right_inv ?_
  refine (congrArg (fun M => M * (base hσ.1 * dg (fun j => (hσ.1.eigenvalues j)⁻¹)
    * (base hσ.1)ᴴ)) (na_base hσ.1)).trans ?_
  calc base hσ.1 * dg hσ.1.eigenvalues * (base hσ.1)ᴴ
        * (base hσ.1 * dg (fun j => (hσ.1.eigenvalues j)⁻¹) * (base hσ.1)ᴴ)
      = base hσ.1 * (dg hσ.1.eigenvalues * ((base hσ.1)ᴴ * base hσ.1)
          * dg (fun j => (hσ.1.eigenvalues j)⁻¹)) * (base hσ.1)ᴴ := by
        simp only [Matrix.mul_assoc]
    _ = base hσ.1 * (base hσ.1)ᴴ := by
        rw [base_adj_mul, Matrix.mul_one, dg_mul]
        have : dg (fun i => hσ.1.eigenvalues i * (hσ.1.eigenvalues i)⁻¹) = (1 : Matrix ι ι ℂ) := by
          unfold dg
          rw [← diagonal_one]
          congr 1
          funext i
          change ((hσ.1.eigenvalues i * (hσ.1.eigenvalues i)⁻¹ : ℝ) : ℂ) = 1
          rw [mul_inv_cancel₀ (hσ.eigenvalues_pos i).ne', Complex.ofReal_one]
        rw [this, Matrix.mul_one]
    _ = 1 := base_mul_adj hσ.1

/-- ★★ A COTA POR CIMA: `S(ρ‖σ) ≤ Re tr(ρ ρ σ⁻¹) − tr ρ`. -/
theorem a_cota_por_cima {ρ σ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (hσ : σ.PosDef) :
    entropiaRelativa ρ σ ≤ (trace (ρ * ρ * σ⁻¹)).re - (trace ρ).re := by
  have h1 : (trace (ρ * ρ * σ⁻¹)).re = ∑ j, ∑ i, Complex.normSq (passagem hρ.1 hσ.1 j i)
      * ((hρ.1.eigenvalues i * hρ.1.eigenvalues i) * (hσ.1.eigenvalues j)⁻¹) := by
    rw [← traco_nas_duas_bases hρ.1 hσ.1, inversa_na_base hσ]
    congr 3
    calc ρ * ρ = (base hρ.1 * dg hρ.1.eigenvalues * (base hρ.1)ᴴ)
          * (base hρ.1 * dg hρ.1.eigenvalues * (base hρ.1)ᴴ) := by rw [← na_base hρ.1]
      _ = base hρ.1 * (dg hρ.1.eigenvalues * ((base hρ.1)ᴴ * base hρ.1)
          * dg hρ.1.eigenvalues) * (base hρ.1)ᴴ := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [base_adj_mul, Matrix.mul_one, dg_mul]
  have h2 : (trace ρ).re = ∑ j, ∑ i, Complex.normSq (passagem hρ.1 hσ.1 j i)
      * hρ.1.eigenvalues i := by
    rw [traco_real hρ.1, Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_mul, soma_dos_pesos, one_mul]
  rw [a_forma_espectral hρ.1 hσ.1, h1, h2, ← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun j _ => ?_
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← mul_sub]
  refine mul_le_mul_of_nonneg_left ?_ (Complex.normSq_nonneg _)
  have hq := hσ.eigenvalues_pos j
  rcases (hρ.eigenvalues_nonneg i).eq_or_lt with h | h
  · rw [← h]; simp
  · have h3 := Real.log_le_sub_one_of_pos (div_pos h hq)
    rw [Real.log_div h.ne' hq.ne'] at h3
    have h4 := mul_le_mul_of_nonneg_left h3 h.le
    refine h4.trans (le_of_eq ?_)
    ring

/-- ★★★ Se `ρ_a → σ` entrada a entrada, com `ρ_a ≥ 0` e `tr ρ_a = tr σ`, então
    `S(ρ_a‖σ) → 0`. -/
theorem no_proprio_estado_a_entropia_vai_a_zero {α : Type*} {l : Filter α}
    {σ : Matrix ι ι ℂ} (hσ : σ.PosDef) (r : α → Matrix ι ι ℂ) (hr : ∀ᶠ a in l, (r a).PosSemidef)
    (htr : ∀ᶠ a in l, trace (r a) = trace σ) (hlim : Tendsto r l (𝓝 σ)) :
    Tendsto (fun a => entropiaRelativa (r a) σ) l (𝓝 0) := by
  have hc : Continuous fun M : Matrix ι ι ℂ => (trace (M * M * σ⁻¹)).re - (trace M).re :=
    (Complex.continuous_re.comp (((continuous_id.matrix_mul continuous_id).matrix_mul
      continuous_const).matrix_trace)).sub (Complex.continuous_re.comp continuous_id.matrix_trace)
  have h0 : (trace (σ * σ * σ⁻¹)).re - (trace σ).re = 0 := by
    have hu : IsUnit σ.det := (Matrix.isUnit_iff_isUnit_det σ).mp hσ.isUnit
    rw [Matrix.mul_nonsing_inv_cancel_right _ _ hu, sub_self]
  have h1 := (hc.tendsto σ).comp hlim
  rw [h0] at h1
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds h1 ?_ ?_
  · filter_upwards [hr, htr] with a ha hta
    exact a_entropia_relativa_nao_e_negativa ha hσ hta
  · filter_upwards [hr] with a ha
    exact a_cota_por_cima ha hσ

end TGLExt.AEntropiaRelativa
