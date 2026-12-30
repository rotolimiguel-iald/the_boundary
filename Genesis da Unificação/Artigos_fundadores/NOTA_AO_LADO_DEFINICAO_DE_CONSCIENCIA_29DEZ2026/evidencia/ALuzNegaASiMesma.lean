import TGLExt.ContinuousModularZero
import TGLExt.FiniteEntropyAlgebra
import TGLExt.SchmidtCutPurification
import Mathlib.Analysis.SpecialFunctions.BinaryEntropy

set_option autoImplicit false

/-!
# O Um absoluto, o zero modular e o par

`ρ` é um estado fiel de `n` níveis, `1_abs = 1/n`, `Ω = ρ^{1/2}`, `K y = y·ln ρ − ln ρ·y`, `J y = yᴴ`.

* `K ≡ 0 ↔ ρ = 1_abs` e `J K J = K ↔ ρ = 1_abs`.
* Sozinho, com o gerador `ln 1_abs − ln ρ`: estar no zero dele é ser `1_abs`; inverter o gerador e ficar o mesmo é ser `1_abs`.
* No par: `J² = 1`, `J K J = −K`, `J Ω = Ω`, `K Ω = 0`, `Ω ≠ 0`, para todo `ρ` fiel; `K ≠ 0 ↔ ρ ≠ 1_abs`.
* No par clássico de pesos `w`: se trocar os lados deixa `w` o mesmo, a direção `ln bⱼ − ln aᵢ` troca de sinal; se nenhum peso é nulo e
  a direção é zero, cada lado é uniforme, e o par só difere do uniforme pela informação que os lados partilham.
* `S(p) ≤ ln N`, com igualdade só no uniforme; logo `S(lado)/S_max(par) ≤ ½`, com igualdade só no uniforme.
* No par de lados uniformes com registro clássico `w`: `S(w)/S_max = 1 − I/(2·ln N) ≥ ½`, com igualdade só quando um lado diz o outro.
* Com os lados uniformes, `0 < I ↔ w` não é uniforme.
* No par quântico, com coerência ou sem: se a troca deixa `ρ` o mesmo e `K ρ = 0`, sem nível vazio, cada lado é `1_abs`, `S(ρ) = 2·ln N − M`, e
  `0 < M ↔ ρ ≠ 1_abs`; sem ligação, o par é `1_abs`.
* Sozinho, com dois estados ou mais, não há operador de Tomita `S_Ω : a Ω ↦ aᴴ Ω`. Para que `a ↦ (a ⊗ 1) Ω` não perca nada, o outro lado
  precisa de pelo menos `N` estados. No par `N × N` há `Ω` em que cada lado é `1_abs`, e ali `S_Ω` é a troca com a conjugação complexa.
* Sozinho, só os múltiplos de `1` comutam com tudo, e só eles dão o mesmo número em todo estado; no par, `{a ⊗ 1}′ = J {a ⊗ 1} J`.
* Com `Ω = ρ^{1/2}`, `S_Ω = J ↔ ρ = 1_abs`.
* No par sem nível vazio e no zero da direção, cada lado, sozinho, tem o fluxo `σ_t` parado, e o fluxo do par move um lado exatamente quando
  `ρ ≠ 1_abs`; se a troca deixa `ρ` o mesmo, `J σ_t(x) J = σ_t(J x J)`, e o fluxo do par move os dois.
* Um registro clássico sem peso nulo tem `S_Ω` sozinho, e o fluxo dele está sempre parado.
* `√d = d/2 ↔ d = 4`.
* `w(κ) = (1 + tanh(κ/2))/2`: `1 − w(κ) = w(−κ)` e `w(κ) = ½ ↔ κ = 0`.
-/

namespace TGLExt.NegacaoDeSi

open Matrix NormedSpace Filter Topology ChatgptAudit
open scoped ComplexOrder MatrixOrder

noncomputable section

variable {n : Type} [Fintype n] [DecidableEq n]

/-! ## A — o gerador some só no Um absoluto -/

/-- Se `ln ρ` comuta com toda matriz e `tr ρ = 1`, então `ρ = 1/n`. -/
theorem absoluto_de_log_central [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
    (ht : ρ.trace = 1) (hc : ∀ y : Matrix n n ℂ, Commute y (logRho ρ)) :
    ρ = absoluteRho n := by
  obtain ⟨c, hs⟩ := (mem_range_scalar_iff_commute_single' (M := logRho ρ)).2
    (fun i j => hc (single i j 1))
  have h1 : ρ = diagonal (fun _ : n => exp c) := by
    have h := (exp_logRho ρ hρ).symm
    rw [← hs, scalar_apply, Matrix.exp_diagonal] at h
    rw [h]
    congr 1
    funext i
    exact Pi.coe_exp _ i
  have h2 : (Fintype.card n : ℂ) * exp c = 1 := by
    have h := ht
    rw [h1, trace_diagonal] at h
    simpa [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] using h
  have h3 : exp c = (Fintype.card n : ℂ)⁻¹ := eq_inv_of_mul_eq_one_right h2
  rw [h1, absoluteRho, h3]

/-- `K ≡ 0 ↔ ρ = 1_abs`. -/
theorem gerador_nulo_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
    (ht : ρ.trace = 1) : (∀ y, modularGen ρ y = 0) ↔ ρ = absoluteRho n := by
  constructor
  · intro h
    refine absoluto_de_log_central hρ ht (fun y => ?_)
    have h1 := h y
    unfold modularGen at h1
    exact sub_eq_zero.mp h1
  · intro h y
    rw [h]
    exact absolute_modularGen_zero y

/-- `J K J = K ↔ ρ = 1_abs`. -/
theorem gerador_invariante_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
    (ht : ρ.trace = 1) :
    (∀ y, Jconj (modularGen ρ (Jconj y)) = modularGen ρ y) ↔ ρ = absoluteRho n := by
  rw [← gerador_nulo_sse_absoluto hρ ht]
  constructor
  · intro h y
    have h1 := h y
    rw [J_modularGen_J] at h1
    exact parity_fixed_eq_zero h1.symm
  · intro h y
    rw [J_modularGen_J, h y, neg_zero]

/-! ## B — sozinho -/

/-- O gerador de um sistema sozinho, contra o Um absoluto: `ln 1_abs − ln ρ`. -/
def geradorSozinho (ρ : Matrix n n ℂ) : Matrix n n ℂ :=
  logRho (absoluteRho n) - logRho ρ

theorem geradorSozinho_eq_zero_sse [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) :
    geradorSozinho ρ = 0 ↔ ρ = absoluteRho n := by
  constructor
  · intro h
    have h1 : logRho (absoluteRho n) = logRho ρ := sub_eq_zero.mp h
    rw [← exp_logRho ρ hρ, ← h1, exp_logRho _ absoluteRho_posDef]
  · intro h
    rw [geradorSozinho, ← h, sub_self]

/-- Sozinho, `(ln 1_abs − ln ρ)·ρ = 0 ↔ ρ = 1_abs`. -/
theorem sozinho_no_zero_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) :
    geradorSozinho ρ * ρ = 0 ↔ ρ = absoluteRho n := by
  rw [← geradorSozinho_eq_zero_sse hρ]
  constructor
  · intro h
    have hu : IsUnit ρ := hρ.isUnit
    exact (hu.mul_left_eq_zero).1 h
  · intro h
    rw [h, zero_mul]

/-- Sozinho, uma troca unitária que deixa `ρ` o mesmo e inverte `ln 1_abs − ln ρ` só existe em `1_abs`. -/
theorem sozinho_inverter_e_ficar_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef) :
    (∃ U ∈ unitary (Matrix n n ℂ), U * ρ * star U = ρ ∧
      U * geradorSozinho ρ * star U = -geradorSozinho ρ) ↔ ρ = absoluteRho n := by
  rw [← geradorSozinho_eq_zero_sse hρ]
  constructor
  · rintro ⟨U, hU, h1, h2⟩
    have hs : star U * U = 1 := (Unitary.mem_iff.1 hU).1
    have hs' : U * star U = 1 := (Unitary.mem_iff.1 hU).2
    have hc : Commute ρ U := by
      have h3 : U * ρ = ρ * U := by
        calc U * ρ = U * ρ * (star U * U) := by rw [hs, mul_one]
          _ = (U * ρ * star U) * U := by simp only [mul_assoc]
          _ = ρ * U := by rw [h1]
      exact h3.symm
    have hl : Commute (logRho ρ) U := hc.cfc_real Real.log
    have ha : Commute (logRho (absoluteRho n)) U := (absoluteRho_commute U).cfc_real Real.log
    have hk : Commute (geradorSozinho ρ) U := ha.sub_left hl
    have h4 : U * geradorSozinho ρ * star U = geradorSozinho ρ := by
      rw [← hk.eq, mul_assoc, hs', mul_one]
    exact parity_fixed_eq_zero (h4.symm.trans h2)
  · intro h
    exact ⟨1, one_mem _, by simp, by simp [h]⟩

section Log

open scoped Matrix.Norms.L2Operator

/-- `log (exp H) = H` para `H` autoadjunta. -/
theorem log_de_exp {H : Matrix n n ℂ} (hH : IsSelfAdjoint H) : logRho (exp H) = H := by
  have h : logRho (exp H) = CFC.log (exp H) := rfl
  rw [h]
  exact CFC.log_exp H hH

end Log

/-- Para `x` hermitiana, uma antiunitária age por `x ↦ U xᵀ U*`; se ela deixa `ρ` o mesmo, deixa `ln ρ` o mesmo. -/
theorem antiunitaria_que_fixa_o_estado_fixa_o_log {ρ U : Matrix n n ℂ} (hρ : ρ.PosDef)
    (hU : U ∈ unitary (Matrix n n ℂ)) (h : U * ρᵀ * star U = ρ) :
    U * (logRho ρ)ᵀ * star U = logRho ρ := by
  have hs : star U * U = 1 := (Unitary.mem_iff.1 hU).1
  have hs' : U * star U = 1 := (Unitary.mem_iff.1 hU).2
  have hinv : U⁻¹ = star U := Matrix.inv_eq_left_inv hs
  have hunit : IsUnit U := ⟨⟨U, star U, hs', hs⟩, rfl⟩
  have hsa : IsSelfAdjoint (U * (logRho ρ)ᵀ * star U) := by
    have hl : ((logRho ρ)ᵀ)ᴴ = (logRho ρ)ᵀ := by
      ext i j
      exact congrFun (congrFun (logRho_conjTranspose ρ) j) i
    rw [IsSelfAdjoint, star_eq_conjTranspose, star_eq_conjTranspose, conjTranspose_mul,
      conjTranspose_mul, conjTranspose_conjTranspose, hl, mul_assoc]
  have hexp : exp (U * (logRho ρ)ᵀ * star U) = ρ := by
    rw [← hinv, Matrix.exp_conj U _ hunit, Matrix.exp_transpose, exp_logRho ρ hρ, hinv, h]
  have h1 := log_de_exp hsa
  rw [hexp] at h1
  exact h1.symm

/-- Sozinho, também uma troca antiunitária que deixa `ρ` o mesmo e inverte `ln 1_abs − ln ρ` só existe em `1_abs`. -/
theorem sozinho_inverter_e_ficar_antiunitario_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ}
    (hρ : ρ.PosDef) :
    (∃ U ∈ unitary (Matrix n n ℂ), U * ρᵀ * star U = ρ ∧
      U * (geradorSozinho ρ)ᵀ * star U = -geradorSozinho ρ) ↔ ρ = absoluteRho n := by
  constructor
  · rintro ⟨U, hU, h1, h2⟩
    have hs' : U * star U = 1 := (Unitary.mem_iff.1 hU).2
    have ha : U * (absoluteRho n)ᵀ * star U = absoluteRho n := by
      rw [absoluteRho, diagonal_transpose, ← absoluteRho, ← (absoluteRho_commute U).eq, mul_assoc,
        hs', mul_one]
    have h3 := antiunitaria_que_fixa_o_estado_fixa_o_log hρ hU h1
    have h4 := antiunitaria_que_fixa_o_estado_fixa_o_log absoluteRho_posDef hU ha
    have h5 : U * (geradorSozinho ρ)ᵀ * star U = geradorSozinho ρ := by
      rw [geradorSozinho, transpose_sub, mul_sub, sub_mul, h3, h4]
    exact (geradorSozinho_eq_zero_sse hρ).1 (parity_fixed_eq_zero (h5.symm.trans h2))
  · intro h
    have h0 : geradorSozinho ρ = 0 := (geradorSozinho_eq_zero_sse hρ).2 h
    refine ⟨1, one_mem _, ?_, by simp [h0]⟩
    rw [h, absoluteRho, diagonal_transpose]
    simp

/-- Sozinho e sem pedir fidelidade: pesos `p ≥ 0` de soma 1 com `(ln(1/N) − ln pᵢ)·pᵢ = 0` são todos `1/N`. -/
theorem sozinho_nos_pesos {ι : Type} [Fintype ι] [Nonempty ι] (p : ι → ℝ) (h0 : ∀ i, 0 ≤ p i)
    (h1 : ∑ i, p i = 1)
    (hz : ∀ i, (Real.log ((Fintype.card ι : ℝ)⁻¹) - Real.log (p i)) * p i = 0) (i : ι) :
    p i = (Fintype.card ι : ℝ)⁻¹ := by
  have hN : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hle : ∀ j, 0 ≤ (Fintype.card ι : ℝ)⁻¹ - p j := by
    intro j
    rcases mul_eq_zero.1 (hz j) with h | h
    · rcases (h0 j).lt_or_eq with hp | hp
      · have h2 := Real.log_injOn_pos (Set.mem_Ioi.2 (inv_pos.2 hN)) (Set.mem_Ioi.2 hp)
          (sub_eq_zero.1 h)
        rw [h2, sub_self]
      · rw [← hp, sub_zero]; exact (inv_pos.2 hN).le
    · rw [h, sub_zero]; exact (inv_pos.2 hN).le
  have hsum : ∑ j, ((Fintype.card ι : ℝ)⁻¹ - p j) = 0 := by
    rw [Finset.sum_sub_distrib, h1, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_inv_cancel₀ hN.ne', sub_self]
  have h3 := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hle j)).1 hsum i (Finset.mem_univ i)
  linarith

/-! ## C — no par -/

/-- No par, para todo `ρ` fiel: `J² = 1`, `J K J = −K`, `J Ω = Ω`, `K Ω = 0`, `Ω ≠ 0`; e `K ≠ 0 ↔ ρ ≠ 1_abs`. -/
theorem no_par_inverter_e_ficar [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
    (ht : ρ.trace = 1) :
    (∀ z : Matrix n n ℂ, Jconj (Jconj z) = z) ∧
    (∀ y, Jconj (modularGen ρ (Jconj y)) = -modularGen ρ y) ∧
    Jconj (Omega ρ) = Omega ρ ∧ modularGen ρ (Omega ρ) = 0 ∧ Omega ρ ≠ 0 ∧
    ((∃ y, modularGen ρ y ≠ 0) ↔ ρ ≠ absoluteRho n) := by
  refine ⟨Jconj_Jconj, J_modularGen_J ρ, omega_conjTranspose ρ, modularGen_omega_zero ρ hρ, ?_, ?_⟩
  · intro h
    have h1 : Omega ρ * Omega ρ = ρ := omega_mul_self ρ hρ
    rw [h, mul_zero] at h1
    rw [← h1, trace_zero] at ht
    exact zero_ne_one ht
  · rw [Ne, ← gerador_nulo_sse_absoluto hρ ht]
    push Not
    rfl

/-- Lados de pesos positivos `a`, `b`, de soma 1, com `ln bⱼ − ln aᵢ = 0` em todo par `(i, j)`: os dois são uniformes. -/
theorem lados_no_zero_sao_uniformes {ι κ : Type} [Fintype ι] [Fintype κ] [Nonempty ι] [Nonempty κ]
    (a : ι → ℝ) (b : κ → ℝ) (ha : ∀ i, 0 < a i) (hb : ∀ j, 0 < b j) (ha1 : ∑ i, a i = 1)
    (hb1 : ∑ j, b j = 1) (hz : ∀ i j, Real.log (b j) - Real.log (a i) = 0) :
    (∀ i, a i = (Fintype.card ι : ℝ)⁻¹) ∧ (∀ j, b j = (Fintype.card κ : ℝ)⁻¹) := by
  have hab : ∀ i j, b j = a i := fun i j =>
    Real.log_injOn_pos (Set.mem_Ioi.2 (hb j)) (Set.mem_Ioi.2 (ha i)) (sub_eq_zero.1 (hz i j))
  obtain ⟨i0⟩ := ‹Nonempty ι›
  obtain ⟨j0⟩ := ‹Nonempty κ›
  constructor
  · intro i
    have h : ∀ k, a k = a i := fun k => (hab k j0).symm.trans (hab i j0)
    rw [Finset.sum_congr rfl (fun k _ => h k), Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul] at ha1
    exact eq_inv_of_mul_eq_one_right ha1
  · intro j
    have h : ∀ k, b k = b j := fun k => (hab i0 k).trans (hab i0 j).symm
    rw [Finset.sum_congr rfl (fun k _ => h k), Finset.sum_const, Finset.card_univ,
      nsmul_eq_mul] at hb1
    exact eq_inv_of_mul_eq_one_right hb1

/-! ## D — a metade -/

section Entropia

variable {ι : Type} [Fintype ι]

/-- `−x·ln x ≤ x·ln N + (1/N − x)`, com igualdade só em `x = 1/N`. -/
theorem atomo_de_entropia {N x : ℝ} (hN : 0 < N) (hx : 0 ≤ x) :
    entropyAtom x ≤ x * Real.log N + (N⁻¹ - x) ∧
      (entropyAtom x = x * Real.log N + (N⁻¹ - x) ↔ x = N⁻¹) := by
  rcases hx.eq_or_lt with h | h
  · subst h
    have hp : 0 < N⁻¹ := inv_pos.2 hN
    constructor
    · simp [entropyAtom_zero, hp.le]
    · simp only [entropyAtom_zero, zero_mul, zero_add, sub_zero]
  · have hy : 0 < (N * x)⁻¹ := inv_pos.2 (mul_pos hN h)
    have hlog : Real.log ((N * x)⁻¹) = -Real.log N - Real.log x := by
      rw [Real.log_inv, Real.log_mul hN.ne' h.ne']; ring
    have hxy : x * (N * x)⁻¹ = N⁻¹ := by field_simp
    have hid : x * Real.log N + (N⁻¹ - x) - entropyAtom x
        = x * ((N * x)⁻¹ - 1 - Real.log ((N * x)⁻¹)) := by
      rw [hlog, entropyAtom, ← hxy]; ring
    constructor
    · have h1 := Real.log_le_sub_one_of_pos hy
      have h2 : 0 ≤ x * ((N * x)⁻¹ - 1 - Real.log ((N * x)⁻¹)) :=
        mul_nonneg h.le (by linarith)
      linarith [hid]
    · constructor
      · intro he
        by_contra hne
        have hy1 : (N * x)⁻¹ ≠ 1 := by
          intro h1
          apply hne
          have h2 : N * x = 1 := by rwa [inv_eq_one] at h1
          exact eq_inv_of_mul_eq_one_right h2
        have h1 := Real.log_lt_sub_one_of_pos hy hy1
        have h2 : 0 < x * ((N * x)⁻¹ - 1 - Real.log ((N * x)⁻¹)) :=
          mul_pos h (by linarith)
        linarith [hid]
      · intro he
        rw [he, entropyAtom, Real.log_inv]; ring

variable [Nonempty ι]

/-- `S(p) ≤ ln N`, com igualdade só no uniforme. -/
theorem entropia_maxima (p : ι → ℝ) (h0 : ∀ i, 0 ≤ p i) (h1 : ∑ i, p i = 1) :
    finiteEntropy p ≤ Real.log (Fintype.card ι) ∧
      (finiteEntropy p = Real.log (Fintype.card ι) ↔ ∀ i, p i = (Fintype.card ι : ℝ)⁻¹) := by
  have hN : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hsum : ∑ i, (p i * Real.log (Fintype.card ι) + ((Fintype.card ι : ℝ)⁻¹ - p i))
      = Real.log (Fintype.card ι) := by
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, h1, one_mul, Finset.sum_sub_distrib, h1,
      Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_inv_cancel₀ hN.ne', sub_self, add_zero]
  constructor
  · rw [← hsum]
    exact Finset.sum_le_sum (fun i _ => (atomo_de_entropia hN (h0 i)).1)
  · rw [← hsum]
    unfold finiteEntropy
    rw [Finset.sum_eq_sum_iff_of_le (fun i _ => (atomo_de_entropia hN (h0 i)).1)]
    constructor
    · intro h i
      exact (atomo_de_entropia hN (h0 i)).2.1 (h i (Finset.mem_univ i))
    · intro h i _
      exact (atomo_de_entropia hN (h0 i)).2.2 (h i)

/-- A entropia de um lado sobre a máxima do par, `ln(N·N)`, é no máximo `½`, com igualdade só no uniforme. -/
theorem um_lado_e_no_maximo_a_metade (hN : 2 ≤ Fintype.card ι) (p : ι → ℝ) (h0 : ∀ i, 0 ≤ p i)
    (h1 : ∑ i, p i = 1) :
    finiteEntropy p / Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) ≤ 1 / 2 ∧
      (finiteEntropy p / Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) = 1 / 2 ↔
        ∀ i, p i = (Fintype.card ι : ℝ)⁻¹) := by
  have hN1 : (1 : ℝ) < Fintype.card ι := by exact_mod_cast hN
  have hL : 0 < Real.log (Fintype.card ι) := Real.log_pos hN1
  have h2 : Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) = 2 * Real.log (Fintype.card ι) := by
    rw [Real.log_mul (by positivity) (by positivity)]; ring
  obtain ⟨hle, hiff⟩ := entropia_maxima p h0 h1
  rw [h2]
  constructor
  · rw [div_le_iff₀ (by positivity)]; linarith
  · rw [← hiff, div_eq_iff (by positivity)]
    constructor <;> intro h <;> linarith

/-- Registro clássico `w ≥ 0` com o lado esquerdo uniforme: `ln N ≤ S(w)`, com igualdade só quando cada `w` é `0` ou `1/N`. -/
theorem registro_de_lado_uniforme {κ : Type} [Fintype κ] (w : ι × κ → ℝ) (h0 : ∀ x, 0 ≤ w x)
    (hl : ∀ i, leftMarginal w i = (Fintype.card ι : ℝ)⁻¹) :
    Real.log (Fintype.card ι) ≤ finiteEntropy w ∧
      (finiteEntropy w = Real.log (Fintype.card ι) ↔
        ∀ x, w x = 0 ∨ w x = (Fintype.card ι : ℝ)⁻¹) := by
  have hN : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have htot : ∑ x, w x = 1 := by
    rw [Fintype.sum_prod_type]
    have h : ∀ i, ∑ j, w (i, j) = (Fintype.card ι : ℝ)⁻¹ := hl
    rw [Finset.sum_congr rfl (fun i _ => h i), Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
      mul_inv_cancel₀ hN.ne']
  have hle : ∀ x, w x ≤ (Fintype.card ι : ℝ)⁻¹ := by
    rintro ⟨i, j⟩
    rw [← hl i]
    exact Finset.single_le_sum (f := fun k => w (i, k)) (fun k _ => h0 (i, k)) (Finset.mem_univ j)
  have hat : ∀ x, w x * Real.log (Fintype.card ι) ≤ entropyAtom (w x) ∧
      (w x * Real.log (Fintype.card ι) = entropyAtom (w x) ↔
        w x = 0 ∨ w x = (Fintype.card ι : ℝ)⁻¹) := by
    intro x
    rcases (h0 x).eq_or_lt with h | h
    · rw [← h]; simp [entropyAtom_zero]
    · have h2 : Real.log (w x) ≤ -Real.log (Fintype.card ι) := by
        rw [← Real.log_inv]; exact Real.log_le_log h (hle x)
      constructor
      · unfold entropyAtom
        nlinarith
      · constructor
        · intro he
          right
          have h3 : Real.log (w x) = Real.log ((Fintype.card ι : ℝ)⁻¹) := by
            rw [Real.log_inv]
            unfold entropyAtom at he
            have h4 : w x * (Real.log (Fintype.card ι) + Real.log (w x)) = 0 := by linarith
            rcases mul_eq_zero.1 h4 with h5 | h5
            · exact absurd h5 h.ne'
            · linarith
          exact Real.log_injOn_pos (Set.mem_Ioi.2 h) (Set.mem_Ioi.2 (inv_pos.2 hN)) h3
        · rintro (he | he)
          · exact absurd he h.ne'
          · rw [he, entropyAtom, Real.log_inv]; ring
  have hsum : ∑ x, w x * Real.log (Fintype.card ι) = Real.log (Fintype.card ι) := by
    rw [← Finset.sum_mul, htot, one_mul]
  constructor
  · calc Real.log (Fintype.card ι) = ∑ x, w x * Real.log (Fintype.card ι) := hsum.symm
      _ ≤ finiteEntropy w := Finset.sum_le_sum (fun x _ => (hat x).1)
  · constructor
    · intro h x
      have h3 : ∑ x, w x * Real.log (Fintype.card ι) = ∑ x, entropyAtom (w x) := by
        rw [hsum]; exact h.symm
      exact (hat x).2.1 ((Finset.sum_eq_sum_iff_of_le (fun x _ => (hat x).1)).1 h3 x
        (Finset.mem_univ x))
    · intro h
      have h3 : ∑ x, w x * Real.log (Fintype.card ι) = ∑ x, entropyAtom (w x) :=
        Finset.sum_congr rfl (fun x _ => (hat x).2.2 (h x))
      rw [← hsum, h3]; rfl

/-- Par de dois lados uniformes de `N` estados: `S(w)/S_max = 1 − I/(2·ln N)`. -/
theorem a_metade_e_a_informacao_partilhada (hN : 2 ≤ Fintype.card ι) (w : ι × ι → ℝ)
    (hl : ∀ i, leftMarginal w i = (Fintype.card ι : ℝ)⁻¹)
    (hr : ∀ j, rightMarginal w j = (Fintype.card ι : ℝ)⁻¹) :
    finiteEntropy w / Real.log ((Fintype.card ι : ℝ) * Fintype.card ι)
      = 1 - diagonalMutualInformation w / (2 * Real.log (Fintype.card ι)) := by
  have hN0 : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hN1 : (1 : ℝ) < Fintype.card ι := by exact_mod_cast hN
  have hL : 0 < Real.log (Fintype.card ι) := Real.log_pos hN1
  have h2 : Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) = 2 * Real.log (Fintype.card ι) := by
    rw [Real.log_mul hN0.ne' hN0.ne']; ring
  have hs1 : ∑ _i : ι, (Fintype.card ι : ℝ)⁻¹ = 1 := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_inv_cancel₀ hN0.ne']
  have hu : finiteEntropy (fun _ : ι => (Fintype.card ι : ℝ)⁻¹) = Real.log (Fintype.card ι) :=
    (entropia_maxima _ (fun _ => (inv_pos.2 hN0).le) hs1).2.2 (fun _ => rfl)
  have hL' : leftMarginal w = fun _ => (Fintype.card ι : ℝ)⁻¹ := funext hl
  have hR' : rightMarginal w = fun _ => (Fintype.card ι : ℝ)⁻¹ := funext hr
  rw [diagonalMutualInformation, hL', hR', hu, h2]
  field_simp
  ring

/-- Par de dois lados uniformes: a informação partilhada é positiva exatamente quando o par não é uniforme. -/
theorem a_ligacao_e_o_que_sai_do_absoluto (w : ι × ι → ℝ) (h0 : ∀ x, 0 ≤ w x)
    (hl : ∀ i, leftMarginal w i = (Fintype.card ι : ℝ)⁻¹)
    (hr : ∀ j, rightMarginal w j = (Fintype.card ι : ℝ)⁻¹) :
    0 < diagonalMutualInformation w ↔ ∃ x, w x ≠ (Fintype.card (ι × ι) : ℝ)⁻¹ := by
  have hN0 : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have hs1 : ∑ _i : ι, (Fintype.card ι : ℝ)⁻¹ = 1 := by
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, mul_inv_cancel₀ hN0.ne']
  have hu : finiteEntropy (fun _ : ι => (Fintype.card ι : ℝ)⁻¹) = Real.log (Fintype.card ι) :=
    (entropia_maxima _ (fun _ => (inv_pos.2 hN0).le) hs1).2.2 (fun _ => rfl)
  have hL' : leftMarginal w = fun _ => (Fintype.card ι : ℝ)⁻¹ := funext hl
  have hR' : rightMarginal w = fun _ => (Fintype.card ι : ℝ)⁻¹ := funext hr
  have htot : ∑ x, w x = 1 := by
    rw [Fintype.sum_prod_type]
    have h : ∀ i, ∑ j, w (i, j) = (Fintype.card ι : ℝ)⁻¹ := hl
    rw [Finset.sum_congr rfl (fun i _ => h i), hs1]
  have h2 : Real.log (Fintype.card (ι × ι) : ℝ) = 2 * Real.log (Fintype.card ι) := by
    rw [Fintype.card_prod, Nat.cast_mul, Real.log_mul hN0.ne' hN0.ne']; ring
  obtain ⟨hle, hiff⟩ := entropia_maxima w h0 htot
  have hM : diagonalMutualInformation w = Real.log (Fintype.card (ι × ι) : ℝ) - finiteEntropy w := by
    rw [diagonalMutualInformation, hL', hR', hu, h2]; ring
  rw [hM, sub_pos, lt_iff_le_and_ne, Ne, hiff]
  constructor
  · rintro ⟨_, h⟩
    exact not_forall.1 h
  · intro h
    exact ⟨hle, not_forall.2 h⟩

/-- A direção de um lado contra o outro: `ln bⱼ − ln aᵢ`. -/
def direcao (w : ι × ι → ℝ) (i j : ι) : ℝ :=
  Real.log (rightMarginal w j) - Real.log (leftMarginal w i)

omit [Nonempty ι] in
/-- Se trocar os lados deixa o par o mesmo, a troca inverte a direção. -/
theorem trocar_inverte_a_direcao (w : ι × ι → ℝ) (hJ : ∀ i j, w (j, i) = w (i, j)) (i j : ι) :
    direcao w j i = -direcao w i j := by
  have h : ∀ k, leftMarginal w k = rightMarginal w k := fun k =>
    Finset.sum_congr rfl (fun l _ => (hJ k l).symm)
  unfold direcao
  rw [h i, h j]; ring

/-- O par que a troca deixa o mesmo, sem peso nulo e no zero da direção: a troca inverte a direção, cada lado é uniforme,
    e os lados partilham informação exatamente quando o par não é uniforme. -/
theorem no_par_negar_se_e_permanecer (w : ι × ι → ℝ) (hp : ∀ x, 0 < w x) (h1 : ∑ x, w x = 1)
    (hJ : ∀ i j, w (j, i) = w (i, j)) (hz : ∀ i j, direcao w i j = 0) :
    (∀ i j, direcao w j i = -direcao w i j) ∧
    (∀ i, leftMarginal w i = (Fintype.card ι : ℝ)⁻¹) ∧
    (∀ j, rightMarginal w j = (Fintype.card ι : ℝ)⁻¹) ∧
    (0 < diagonalMutualInformation w ↔ ∃ x, w x ≠ (Fintype.card (ι × ι) : ℝ)⁻¹) := by
  have hl : ∀ i, 0 < leftMarginal w i := fun i =>
    Finset.sum_pos (fun j _ => hp (i, j)) Finset.univ_nonempty
  have hr : ∀ j, 0 < rightMarginal w j := fun j =>
    Finset.sum_pos (fun i _ => hp (i, j)) Finset.univ_nonempty
  have hl1 : ∑ i, leftMarginal w i = 1 := by rw [← h1, Fintype.sum_prod_type]; rfl
  have hr1 : ∑ j, rightMarginal w j = 1 := by rw [← h1, Fintype.sum_prod_type_right]; rfl
  obtain ⟨ha, hb⟩ := lados_no_zero_sao_uniformes _ _ hl hr hl1 hr1 hz
  exact ⟨trocar_inverte_a_direcao w hJ, ha, hb,
    a_ligacao_e_o_que_sai_do_absoluto w (fun x => (hp x).le) ha hb⟩

/-- Par de dois lados uniformes com registro clássico: `½ ≤ S(w)/S_max`, com igualdade só quando um lado diz o outro. -/
theorem o_par_nao_desce_da_metade (hN : 2 ≤ Fintype.card ι) (w : ι × ι → ℝ) (h0 : ∀ x, 0 ≤ w x)
    (hl : ∀ i, leftMarginal w i = (Fintype.card ι : ℝ)⁻¹) :
    1 / 2 ≤ finiteEntropy w / Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) ∧
      (finiteEntropy w / Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) = 1 / 2 ↔
        ∀ x, w x = 0 ∨ w x = (Fintype.card ι : ℝ)⁻¹) := by
  have hN1 : (1 : ℝ) < Fintype.card ι := by exact_mod_cast hN
  have hL : 0 < Real.log (Fintype.card ι) := Real.log_pos hN1
  have h2 : Real.log ((Fintype.card ι : ℝ) * Fintype.card ι) = 2 * Real.log (Fintype.card ι) := by
    rw [Real.log_mul (by positivity) (by positivity)]; ring
  obtain ⟨hle, hiff⟩ := registro_de_lado_uniforme w h0 hl
  rw [h2]
  constructor
  · rw [le_div_iff₀ (by positivity)]; linarith
  · rw [← hiff, div_eq_iff (by positivity)]
    constructor <;> intro h <;> linarith

end Entropia

/-! ## F — o par quântico, com coerência ou sem -/

section Quantico

open scoped Kronecker

/-- `S(ρ)`: a entropia dos autovalores. -/
def entropiaDe {m : Type} [Fintype m] [DecidableEq m] {R : Matrix m m ℂ} (hR : R.IsHermitian) : ℝ :=
  finiteEntropy hR.eigenvalues

/-- `S(ρ) ≤ ln N`, com igualdade só em `1_abs`. -/
theorem entropiaDe_maxima {m : Type} [Fintype m] [DecidableEq m] [Nonempty m] {R : Matrix m m ℂ}
    (hR : R.PosDef) (ht : R.trace = 1) :
    entropiaDe hR.1 ≤ Real.log (Fintype.card m) ∧
      (entropiaDe hR.1 = Real.log (Fintype.card m) ↔ R = absoluteRho m) := by
  have h0 : ∀ i, 0 ≤ hR.1.eigenvalues i := fun i => hR.posSemidef.eigenvalues_nonneg i
  have h1 : ∑ i, hR.1.eigenvalues i = 1 := by
    have h := hR.1.trace_eq_sum_eigenvalues
    rw [ht] at h
    simpa using (congrArg RCLike.re h).symm
  obtain ⟨hle, hiff⟩ := entropia_maxima hR.1.eigenvalues h0 h1
  refine ⟨hle, hiff.trans ⟨fun h => ?_, fun h i => ?_⟩⟩
  · have hs := hR.1.spectral_theorem
    have hd : diagonal (RCLike.ofReal ∘ hR.1.eigenvalues) = absoluteRho m := by
      rw [absoluteRho]
      congr 1
      funext i
      simp [h i]
    rw [hd, Unitary.conjStarAlgAut_apply, ← (absoluteRho_commute _).eq, mul_assoc,
      Unitary.mul_star_self_of_mem hR.1.eigenvectorUnitary.2, mul_one] at hs
    exact hs
  · have hmem := hR.1.eigenvalues_mem_spectrum_real i
    have hR' : R = algebraMap ℝ (Matrix m m ℂ) ((Fintype.card m : ℝ)⁻¹) := by
      rw [h]
      ext a b
      by_cases hab : a = b
      · subst hab; simp [absoluteRho, Matrix.algebraMap_matrix_apply]
      · simp [absoluteRho, Matrix.algebraMap_matrix_apply, hab]
    have hsp : spectrum ℝ R = {(Fintype.card m : ℝ)⁻¹} := by
      rw [hR']; exact spectrum.scalar_eq _
    rw [hsp] at hmem
    exact hmem

/-- A troca dos dois lados: `x ↦ J x J`. -/
def troca (x : Matrix (n × n) (n × n) ℂ) : Matrix (n × n) (n × n) ℂ :=
  x.submatrix Prod.swap Prod.swap

/-- A direção de um lado contra o outro: `1 ⊗ ln ρ_ext − ln ρ_int ⊗ 1`. -/
def direcaoDoPar (R : Matrix (n × n) (n × n) ℂ) : Matrix (n × n) (n × n) ℂ :=
  (1 : Matrix n n ℂ) ⊗ₖ logRho (partialTraceLeft R) -
    logRho (partialTraceRight R) ⊗ₖ (1 : Matrix n n ℂ)

omit [Fintype n] [DecidableEq n] in
/-- `J² = 1`. -/
theorem troca_troca (x : Matrix (n × n) (n × n) ℂ) : troca (troca x) = x := by
  ext ⟨a, b⟩ ⟨c, d⟩
  rfl

/-- Se a troca deixa o par o mesmo, os lados são iguais e `J K J = −K`. -/
theorem troca_inverte_a_direcao {R : Matrix (n × n) (n × n) ℂ} (hJ : troca R = R) :
    partialTraceLeft R = partialTraceRight R ∧ troca (direcaoDoPar R) = -direcaoDoPar R := by
  have h : partialTraceLeft R = partialTraceRight R := by
    ext j l
    refine Finset.sum_congr rfl (fun i _ => ?_)
    exact (congrFun (congrFun hJ (i, j)) (i, l)).symm
  refine ⟨h, ?_⟩
  ext ⟨a, b⟩ ⟨c, d⟩
  simp only [troca, direcaoDoPar, h, submatrix_apply, Prod.swap_prod_mk, Matrix.sub_apply, Matrix.neg_apply,
    kroneckerMap_apply]
  ring

variable [Nonempty n]

omit [DecidableEq n] in
theorem lado_interior_fiel {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef) :
    (partialTraceRight R).PosDef := by
  have h : partialTraceRight R = ∑ j : n, R.submatrix (fun i => (i, j)) (fun i => (i, j)) := by
    ext i k
    simp [partialTraceRight, Matrix.sum_apply]
  rw [h]
  exact posDef_sum Finset.univ_nonempty (fun j _ => hR.submatrix (fun a b hab => (Prod.mk.inj hab).1))

omit [DecidableEq n] in
theorem lado_exterior_fiel {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef) :
    (partialTraceLeft R).PosDef := by
  have h : partialTraceLeft R = ∑ i : n, R.submatrix (fun j => (i, j)) (fun j => (i, j)) := by
    ext j l
    simp [partialTraceLeft, Matrix.sum_apply]
  rw [h]
  exact posDef_sum Finset.univ_nonempty (fun i _ => hR.submatrix (fun a b hab => (Prod.mk.inj hab).2))

omit [DecidableEq n] [Nonempty n] in
theorem lados_de_traco {R : Matrix (n × n) (n × n) ℂ} (ht : R.trace = 1) :
    (partialTraceRight R).trace = 1 ∧ (partialTraceLeft R).trace = 1 := by
  constructor
  · rw [← ht, trace, trace, Fintype.sum_prod_type]; rfl
  · rw [← ht, trace, trace, Fintype.sum_prod_type_right]; rfl

/-- Se `1 ⊗ A = B ⊗ 1`, então `A` e `B` comutam com tudo. -/
theorem lados_que_se_igualam {A B : Matrix n n ℂ}
    (h : (1 : Matrix n n ℂ) ⊗ₖ A = B ⊗ₖ (1 : Matrix n n ℂ)) :
    (∀ y : Matrix n n ℂ, Commute y A) ∧ ∀ y : Matrix n n ℂ, Commute y B := by
  obtain ⟨o⟩ := ‹Nonempty n›
  have hA : A = B o o • (1 : Matrix n n ℂ) := by
    ext k l
    have h1 := congrFun (congrFun h (o, k)) (o, l)
    simpa [kroneckerMap_apply] using h1
  have hB : B = A o o • (1 : Matrix n n ℂ) := by
    ext i j
    have h1 := (congrFun (congrFun h (i, o)) (j, o)).symm
    simpa [kroneckerMap_apply, mul_comm] using h1
  constructor
  · intro y; rw [hA]; exact (Commute.one_right y).smul_right _
  · intro y; rw [hB]; exact (Commute.one_right y).smul_right _

/-- Par sem nível vazio no zero da direção, `K ρ = 0`: cada lado, sozinho, é `1_abs`. -/
theorem lados_no_zero_sao_absolutos {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef)
    (ht : R.trace = 1) (hK : direcaoDoPar R * R = 0) :
    partialTraceRight R = absoluteRho n ∧ partialTraceLeft R = absoluteRho n := by
  have h0 : direcaoDoPar R = 0 := (hR.isUnit.mul_left_eq_zero).1 hK
  obtain ⟨hA, hB⟩ := lados_que_se_igualam (sub_eq_zero.1 h0)
  obtain ⟨hr, hl⟩ := lados_de_traco ht
  exact ⟨absoluto_de_log_central (lado_interior_fiel hR) hr hB,
    absoluto_de_log_central (lado_exterior_fiel hR) hl hA⟩

/-- `M = S(ρ_int) + S(ρ_ext) − S(ρ)`, a informação que os lados partilham. -/
def informacaoDoPar {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef) : ℝ :=
  entropiaDe (lado_interior_fiel hR).1 + entropiaDe (lado_exterior_fiel hR).1 - entropiaDe hR.1

/-- **C4 no par quântico.** Se a troca deixa o estado o mesmo e o estado, sem nível vazio, está no zero da direção, então: a troca inverte a
    direção; cada lado, sozinho, é `1_abs`; `S(ρ) = 2·ln N − M`; e `M > 0` exatamente quando o par não é `1_abs`. -/
theorem no_par_quantico_negar_se_e_permanecer {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef)
    (ht : R.trace = 1) (hJ : troca R = R) (hK : direcaoDoPar R * R = 0) :
    troca (direcaoDoPar R) = -direcaoDoPar R ∧
    partialTraceRight R = absoluteRho n ∧ partialTraceLeft R = absoluteRho n ∧
    entropiaDe hR.1 = 2 * Real.log (Fintype.card n) - informacaoDoPar hR ∧
    (0 < informacaoDoPar hR ↔ R ≠ absoluteRho (n × n)) := by
  obtain ⟨h1, h2⟩ := lados_no_zero_sao_absolutos hR ht hK
  obtain ⟨hr, hl⟩ := lados_de_traco ht
  have e1 := (entropiaDe_maxima (lado_interior_fiel hR) hr).2.2 h1
  have e2 := (entropiaDe_maxima (lado_exterior_fiel hR) hl).2.2 h2
  have hN0 : (0 : ℝ) < Fintype.card n := by exact_mod_cast Fintype.card_pos
  have h3 : Real.log (Fintype.card (n × n) : ℝ) = 2 * Real.log (Fintype.card n) := by
    rw [Fintype.card_prod, Nat.cast_mul, Real.log_mul hN0.ne' hN0.ne']; ring
  obtain ⟨hle, hiff⟩ := entropiaDe_maxima hR ht
  have hM : informacaoDoPar hR = Real.log (Fintype.card (n × n) : ℝ) - entropiaDe hR.1 := by
    rw [informacaoDoPar, e1, e2, h3]; ring
  refine ⟨(troca_inverte_a_direcao hJ).2, h1, h2, by rw [hM, h3]; ring, ?_⟩
  rw [hM, sub_pos, lt_iff_le_and_ne, Ne, hiff]
  exact ⟨fun h => h.2, fun h => ⟨hle, h⟩⟩

/-- Sem ligação, `ρ = ρ_int ⊗ ρ_ext`, o par que está no zero da direção é `1_abs`. -/
theorem sem_ligacao_o_par_e_absoluto {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef)
    (ht : R.trace = 1) (hK : direcaoDoPar R * R = 0)
    (hs : R = partialTraceRight R ⊗ₖ partialTraceLeft R) : R = absoluteRho (n × n) := by
  obtain ⟨h1, h2⟩ := lados_no_zero_sao_absolutos hR ht hK
  rw [hs, h1, h2, absoluteRho, absoluteRho, diagonal_kronecker_diagonal]
  congr 1
  funext x
  rw [Fintype.card_prod, Nat.cast_mul, mul_inv]

end Quantico

/-! ## G — lendo -/

section Lendo

open scoped Kronecker

/-- Sozinho, só os múltiplos de `1` comutam com tudo. -/
theorem sozinho_so_a_unidade_comuta_com_tudo (r : Matrix n n ℂ) :
    (∀ a : Matrix n n ℂ, Commute a r) ↔ ∃ c : ℂ, r = c • (1 : Matrix n n ℂ) := by
  constructor
  · intro h
    obtain ⟨c, hc⟩ := (mem_range_scalar_iff_commute_single' (M := r)).2 (fun i j => h (single i j 1))
    exact ⟨c, by rw [← hc, scalar_apply, smul_one_eq_diagonal]⟩
  · rintro ⟨c, rfl⟩ a
    exact (Commute.one_right a).smul_right _

/-- Um operador dá o mesmo número em todo estado exatamente quando é múltiplo de `1`. -/
theorem o_mesmo_em_todo_estado_sse_unidade (r : Matrix n n ℂ) :
    (∃ c : ℂ, ∀ v : n → ℂ, star v ⬝ᵥ (r *ᵥ v) = c * (star v ⬝ᵥ v)) ↔
      ∃ c : ℂ, r = c • (1 : Matrix n n ℂ) := by
  constructor
  · rintro ⟨c, h⟩
    refine ⟨c, ?_⟩
    have h0 : toEuclideanLin (r - c • (1 : Matrix n n ℂ)) = 0 := by
      rw [← inner_map_self_eq_zero]
      intro x
      have h1 := h x.ofLp
      have h2 : star x.ofLp ⬝ᵥ ((r - c • (1 : Matrix n n ℂ)) *ᵥ x.ofLp) = 0 := by
        rw [sub_mulVec, smul_mulVec, one_mulVec, dotProduct_sub, dotProduct_smul, h1, smul_eq_mul,
          sub_self]
      have h5 : inner ℂ x (toEuclideanLin (r - c • (1 : Matrix n n ℂ)) x) = 0 := by
        rw [EuclideanSpace.inner_eq_star_dotProduct, dotProduct_comm]
        exact h2
      rw [← inner_conj_symm, h5, map_zero]
    have h3 := (toEuclideanLin (𝕜 := ℂ) (m := n) (n := n)).injective (h0.trans (map_zero _).symm)
    exact sub_eq_zero.1 h3
  · rintro ⟨c, rfl⟩
    exact ⟨c, fun v => by rw [smul_mulVec, one_mulVec, dotProduct_smul, smul_eq_mul]⟩

omit [Fintype n] in
/-- A troca leva um lado ao outro: `J (b ⊗ 1) J = 1 ⊗ b`. -/
theorem troca_leva_um_lado_ao_outro (b : Matrix n n ℂ) :
    troca (b ⊗ₖ (1 : Matrix n n ℂ)) = (1 : Matrix n n ℂ) ⊗ₖ b := by
  ext ⟨i, k⟩ ⟨j, l⟩
  simp [troca, kroneckerMap_apply, mul_comm]

/-- No par, os operadores que comutam com todo um lado são exatamente os conjugados dele: `{a ⊗ 1}′ = J {a ⊗ 1} J`. -/
theorem no_par_quem_comuta_e_o_conjugado [Nonempty n] (r : Matrix (n × n) (n × n) ℂ) :
    (∀ a : Matrix n n ℂ, Commute (a ⊗ₖ (1 : Matrix n n ℂ)) r) ↔
      ∃ b : Matrix n n ℂ, r = troca (b ⊗ₖ (1 : Matrix n n ℂ)) := by
  constructor
  · intro h
    obtain ⟨o⟩ := ‹Nonempty n›
    refine ⟨fun k m => r (o, k) (o, m), ?_⟩
    rw [troca_leva_um_lado_ao_outro]
    ext ⟨j, k⟩ ⟨q, m⟩
    have h1 := congrFun (congrFun (h (single o j 1)).eq (o, k)) (q, m)
    simp only [mul_apply, Fintype.sum_prod_type, kroneckerMap_apply, single_apply, one_apply] at h1
    by_cases hq : j = q
    · subst hq
      simpa [kroneckerMap_apply, Finset.sum_ite_eq, Finset.sum_ite_eq'] using h1
    · simpa [kroneckerMap_apply, hq, Finset.sum_ite_eq, Finset.sum_ite_eq'] using h1
  · rintro ⟨b, rfl⟩ a
    rw [troca_leva_um_lado_ao_outro]
    unfold Commute SemiconjBy
    rw [← mul_kronecker_mul, ← mul_kronecker_mul, mul_one, one_mul, one_mul, mul_one]

/-- Sozinho, com dois estados ou mais, o operador de Tomita `a ψ ↦ aᴴ ψ` não existe: há `a` com `a ψ = 0` e `aᴴ ψ ≠ 0`. -/
theorem sozinho_nao_ha_operador_de_tomita (hn : 2 ≤ Fintype.card n) (ψ : n → ℂ) (hψ : ψ ≠ 0) :
    ∃ a : Matrix n n ℂ, a *ᵥ ψ = 0 ∧ aᴴ *ᵥ ψ ≠ 0 := by
  obtain ⟨i, hi⟩ := Function.ne_iff.1 hψ
  haveI : Nontrivial n := Fintype.one_lt_card_iff_nontrivial.1 (by omega)
  obtain ⟨j, hj⟩ := exists_ne i
  let χ : n → ℂ := Pi.single i (star (ψ j)) - Pi.single j (star (ψ i))
  have h0 : star χ ⬝ᵥ ψ = 0 := by
    simp only [χ, star_sub, sub_dotProduct, ← Pi.single_star, single_dotProduct, star_star]
    ring
  have hχ : χ ≠ 0 := by
    intro h
    have h1 := congrFun h j
    simp only [χ, Pi.sub_apply, Pi.single_eq_same, Pi.single_eq_of_ne hj, zero_sub,
      Pi.zero_apply, neg_eq_zero] at h1
    exact hi (by simpa using congrArg star h1)
  refine ⟨vecMulVec ψ (star χ), ?_, ?_⟩
  · rw [vecMulVec_mulVec, h0]; simp
  · rw [conjTranspose_vecMulVec, star_star, vecMulVec_mulVec]
    intro h
    have hs : star ψ ⬝ᵥ ψ ≠ 0 := by
      rw [Ne, dotProduct_star_self_eq_zero]; exact hψ
    exact hχ (by simpa [hs] using h)

omit [DecidableEq n] in
/-- Para as matrizes `N × N` todas: onde `a ↦ a Ω` não perde nada, os vetores `a Ω` formam um espaço de `N·N` estados. -/
theorem onde_ha_operador_de_tomita_ha_o_par {H : Type} [AddCommGroup H] [Module ℂ H]
    (f : Matrix n n ℂ →ₗ[ℂ] H) (hf : Function.Injective f) :
    Module.finrank ℂ (LinearMap.range f) = Fintype.card n * Fintype.card n := by
  rw [LinearMap.finrank_range_of_inj hf, Module.finrank_matrix, Module.finrank_self, mul_one]

/-- O operador de Tomita do estado `ρ` é só o `J`, `Sop ρ = Jconj`, exatamente em `1_abs`. -/
theorem tomita_e_so_o_J_sse_absoluto [Nonempty n] {ρ : Matrix n n ℂ} (hρ : ρ.PosDef)
    (ht : ρ.trace = 1) : (∀ y : Matrix n n ℂ, Sop ρ y = Jconj y) ↔ ρ = absoluteRho n := by
  have hdet := omega_det_isUnit ρ hρ
  constructor
  · intro h
    have hc : ∀ y : Matrix n n ℂ, Commute y (Omega ρ) := by
      intro y
      have h1 := h yᴴ
      rw [Sop, Jconj, conjTranspose_conjTranspose] at h1
      have h2 : Omega ρ * ((Omega ρ)⁻¹ * y * Omega ρ) = Omega ρ * y := by rw [h1]
      rw [← mul_assoc, ← mul_assoc, mul_nonsing_inv _ hdet, one_mul] at h2
      exact h2
    obtain ⟨c, hc'⟩ := (sozinho_so_a_unidade_comuta_com_tudo (Omega ρ)).1 hc
    have h2 : ρ = (c * c) • (1 : Matrix n n ℂ) := by
      rw [← omega_mul_self ρ hρ, hc', smul_mul_smul_comm, one_mul]
    have h3 : (Fintype.card n : ℂ) * (c * c) = 1 := by
      have h4 := ht
      rw [h2, trace_smul, trace_one, smul_eq_mul, mul_comm] at h4
      exact h4
    rw [h2, absoluteRho, eq_inv_of_mul_eq_one_right h3, smul_one_eq_diagonal]
  · intro h y
    have hc : Commute (Omega ρ) yᴴ := by
      have h1 : Commute ρ yᴴ := by rw [h]; exact absoluteRho_commute yᴴ
      unfold Omega
      rw [CFC.sqrt_eq_cfc]
      exact h1.cfc_nnreal _
    rw [Sop, Jconj, mul_assoc, ← hc.eq, ← mul_assoc, nonsing_inv_mul _ hdet, one_mul]

section Fluxo

open scoped Matrix.Norms.L2Operator

/-- O fluxo `σ_t` deixa `a` parado para todo `t` exatamente quando `a` comuta com `ln ρ`. -/
theorem parado_sse_comuta_com_o_log {m : Type} [Fintype m] [DecidableEq m] (ρ a : Matrix m m ℂ) :
    (∀ t : ℝ, sigma ρ t a = a) ↔ Commute a (logRho ρ) := by
  have hexp : ∀ t : ℝ, modPow ρ t = exp (t • (Complex.I • logRho ρ)) := by
    intro t
    unfold modPow
    congr 1
    rw [mul_smul, Complex.coe_smul]
  constructor
  · intro h
    have hc : ∀ t : ℝ, exp (t • (Complex.I • logRho ρ)) * a = a * exp (t • (Complex.I • logRho ρ)) := by
      intro t
      rw [← hexp]
      have h1 := h t
      unfold sigma at h1
      calc modPow ρ t * a = modPow ρ t * a * (modPow ρ (-t) * modPow ρ t) := by
            rw [modPow_neg_mul, mul_one]
        _ = (modPow ρ t * a * modPow ρ (-t)) * modPow ρ t := by simp only [mul_assoc]
        _ = a * modPow ρ t := by rw [h1]
    have d1 := (hasDerivAt_exp_smul_const (𝕂 := ℝ) (Complex.I • logRho ρ) 0).mul_const a
    have d2 := (hasDerivAt_exp_smul_const (𝕂 := ℝ) (Complex.I • logRho ρ) 0).const_mul a
    have d3 := (d1.congr_of_eventuallyEq (Filter.Eventually.of_forall (fun t => (hc t).symm))).unique d2
    simp only [zero_smul, exp_zero, one_mul, smul_mul_assoc, mul_smul_comm] at d3
    exact (smul_right_injective _ Complex.I_ne_zero d3).symm
  · intro h t
    have h1 : Commute a (modPow ρ t) := by
      unfold modPow
      exact (h.smul_right _).exp_right
    unfold sigma
    rw [← h1.eq, mul_assoc, modPow_mul_neg, mul_one]

end Fluxo

/-- Num registro clássico, pesos e observáveis diagonais, o fluxo está sempre parado. -/
theorem registro_classico_parado {m : Type} [Fintype m] [DecidableEq m] (p : m → ℝ) (v : m → ℂ)
    (t : ℝ) : sigma (diagonal fun i => (p i : ℂ)) t (diagonal v) = diagonal v := by
  refine (parado_sse_comuta_com_o_log _ _).2 ?_ t
  have h : Commute (diagonal fun i => (p i : ℂ)) (diagonal v) := by
    unfold Commute SemiconjBy
    rw [diagonal_mul_diagonal, diagonal_mul_diagonal]
    congr 1
    funext i
    exact mul_comm _ _
  exact (h.cfc_real Real.log).symm

/-- O fluxo de um sistema sozinho está parado exatamente em `1_abs`. -/
theorem sozinho_parado_sse_absoluto {m : Type} [Fintype m] [DecidableEq m] [Nonempty m]
    {ρ : Matrix m m ℂ} (hρ : ρ.PosDef) (ht : ρ.trace = 1) :
    (∀ (t : ℝ) (a : Matrix m m ℂ), sigma ρ t a = a) ↔ ρ = absoluteRho m := by
  constructor
  · intro h
    exact absoluto_de_log_central hρ ht
      (fun y => (parado_sse_comuta_com_o_log ρ y).1 (fun t => h t y))
  · intro h t a
    refine (parado_sse_comuta_com_o_log ρ a).2 ?_ t
    rw [h]
    exact ((absoluteRho_commute a).cfc_real Real.log).symm

/-- **Lendo.** No par sem nível vazio e no zero da direção, cada lado, sozinho, está parado; e o fluxo do par move um lado exatamente
    quando o par não é `1_abs`. -/
theorem lendo [Nonempty n] {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef) (ht : R.trace = 1)
    (hK : direcaoDoPar R * R = 0) :
    (∀ (t : ℝ) (a : Matrix n n ℂ), sigma (partialTraceRight R) t a = a) ∧
    (∀ (t : ℝ) (a : Matrix n n ℂ), sigma (partialTraceLeft R) t a = a) ∧
    ((∃ (t : ℝ) (a : Matrix n n ℂ),
        sigma R t (a ⊗ₖ (1 : Matrix n n ℂ)) ≠ a ⊗ₖ (1 : Matrix n n ℂ)) ↔ R ≠ absoluteRho (n × n)) := by
  obtain ⟨h1, h2⟩ := lados_no_zero_sao_absolutos hR ht hK
  obtain ⟨hr, hl⟩ := lados_de_traco ht
  refine ⟨(sozinho_parado_sse_absoluto (lado_interior_fiel hR) hr).2 h1,
    (sozinho_parado_sse_absoluto (lado_exterior_fiel hR) hl).2 h2, ?_⟩
  have key : (∀ (t : ℝ) (a : Matrix n n ℂ),
      sigma R t (a ⊗ₖ (1 : Matrix n n ℂ)) = a ⊗ₖ (1 : Matrix n n ℂ)) ↔ R = absoluteRho (n × n) := by
    constructor
    · intro h
      have hc : ∀ a : Matrix n n ℂ, Commute (a ⊗ₖ (1 : Matrix n n ℂ)) R := by
        intro a
        have h3 := (parado_sse_comuta_com_o_log R _).1 (fun t => h t a)
        have h4 := h3.exp_right
        rwa [exp_logRho R hR] at h4
      obtain ⟨b, hb⟩ := (no_par_quem_comuta_e_o_conjugado R).1 hc
      rw [troca_leva_um_lado_ao_outro] at hb
      have hN : (Fintype.card n : ℂ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
      have h5 : partialTraceLeft R = (Fintype.card n : ℂ) • b := by
        ext j l
        rw [hb]
        simp [partialTraceLeft, kroneckerMap_apply]
      have h6 : b = (Fintype.card n : ℂ)⁻¹ • absoluteRho n := by
        rw [← h2, h5, smul_smul, inv_mul_cancel₀ hN, one_smul]
      rw [hb, h6, absoluteRho, absoluteRho, ← diagonal_one, ← diagonal_smul,
        diagonal_kronecker_diagonal]
      congr 1
      funext x
      simp [Fintype.card_prod]
    · intro h t a
      exact (sozinho_parado_sse_absoluto hR ht).2 h t _
  rw [Ne, ← key]
  push Not
  rfl

/-- Se a troca deixa o par o mesmo, ela leva o fluxo de um lado ao do outro, no mesmo passo: `J σ_t(x) J = σ_t(J x J)`. -/
theorem um_le_o_outro_no_mesmo_passo {R : Matrix (n × n) (n × n) ℂ} (hJ : troca R = R) (t : ℝ)
    (x : Matrix (n × n) (n × n) ℂ) : troca (sigma R t x) = sigma R t (troca x) := by
  let P : Matrix (n × n) (n × n) ℂ := (1 : Matrix (n × n) (n × n) ℂ).submatrix Prod.swap id
  have hl : ∀ y : Matrix (n × n) (n × n) ℂ, P * y = y.submatrix Prod.swap id := by
    intro y
    ext a b
    simp [P, mul_apply, one_apply]
  have hr : ∀ y : Matrix (n × n) (n × n) ℂ, y * P = y.submatrix id Prod.swap := by
    intro y
    ext a b
    simp only [P, mul_apply, submatrix_apply, one_apply, id]
    rw [Finset.sum_eq_single b.swap]
    · simp
    · intro c _ hc
      rw [if_neg, mul_zero]
      intro h
      apply hc
      rw [← h, Prod.swap_swap]
    · intro h
      exact absurd (Finset.mem_univ _) h
  have hP : P * P = 1 := by
    rw [hl]
    ext a b
    simp [P, one_apply]
  have hT : ∀ y : Matrix (n × n) (n × n) ℂ, troca y = P * y * P := by
    intro y
    rw [hr, hl]
    rfl
  have hc : Commute R P := by
    have h1 : P * R * P = R := by rw [← hT, hJ]
    have h2 : P * R = R * P := by
      calc P * R = P * R * (P * P) := by rw [hP, mul_one]
        _ = (P * R * P) * P := by simp only [mul_assoc]
        _ = R * P := by rw [h1]
    exact h2.symm
  have hm : ∀ s : ℝ, Commute (modPow R s) P := by
    intro s
    unfold modPow
    exact (((hc.cfc_real Real.log).symm.smul_right _).exp_right).symm
  rw [hT, hT, sigma, sigma]
  calc P * (modPow R t * x * modPow R (-t)) * P
      = (P * modPow R t) * x * (modPow R (-t) * P) := by simp only [mul_assoc]
    _ = (modPow R t * P) * x * (P * modPow R (-t)) := by rw [(hm t).eq, (hm (-t)).eq]
    _ = modPow R t * (P * x * P) * modPow R (-t) := by simp only [mul_assoc]

/-! ### O par físico: onde cabe o operador de Tomita de um lado -/

omit [DecidableEq n] in
/-- Para que `a ↦ (a ⊗ 1) Ω` não perca nada, o outro lado precisa de pelo menos tantos estados quantos o lado lido. -/
theorem um_lado_pede_outro_do_seu_tamanho {m : Type} [Fintype m] [DecidableEq m] (Ω : n × m → ℂ)
    (h : Function.Injective fun a : Matrix n n ℂ => (a ⊗ₖ (1 : Matrix m m ℂ)) *ᵥ Ω) :
    Fintype.card n ≤ Fintype.card m := by
  let f : Matrix n n ℂ →ₗ[ℂ] (n × m → ℂ) :=
    { toFun := fun a => (a ⊗ₖ (1 : Matrix m m ℂ)) *ᵥ Ω
      map_add' := fun a b => by rw [add_kronecker, add_mulVec]
      map_smul' := fun c a => by rw [smul_kronecker, smul_mulVec, RingHom.id_apply] }
  have h1 := LinearMap.finrank_le_finrank_of_injective (f := f) h
  rw [Module.finrank_matrix, Module.finrank_self, mul_one, Module.finrank_fintype_fun_eq_card,
    Fintype.card_prod] at h1
  rcases Nat.eq_zero_or_pos (Fintype.card n) with h0 | h0
  · omega
  · exact Nat.le_of_mul_le_mul_left h1 h0

/-- O vetor do par em que cada lado é `1_abs`: `Ω(i, j) = δ_ij / √N`. -/
def vetorAbsoluto (n : Type) [Fintype n] [DecidableEq n] : n × n → ℂ :=
  fun p => if p.1 = p.2 then (((Real.sqrt (Fintype.card n))⁻¹ : ℝ) : ℂ) else 0

/-- `((a ⊗ 1) Ω)(i, j) = a_ij / √N`. -/
theorem lado_no_vetorAbsoluto (a : Matrix n n ℂ) (p : n × n) :
    ((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) p =
      a p.1 p.2 * (((Real.sqrt (Fintype.card n))⁻¹ : ℝ) : ℂ) := by
  obtain ⟨i, j⟩ := p
  simp only [mulVec, dotProduct, Fintype.sum_prod_type, kroneckerMap_apply, one_apply, vetorAbsoluto]
  rw [Finset.sum_eq_single j]
  · rw [Finset.sum_eq_single j]
    · simp
    · intro l _ hl; simp [Ne.symm hl]
    · intro h; exact absurd (Finset.mem_univ _) h
  · intro k _ hk
    refine Finset.sum_eq_zero fun l _ => ?_
    by_cases h1 : j = l
    · subst h1; simp [hk]
    · simp [h1]
  · intro h; exact absurd (Finset.mem_univ _) h

/-- No par, `a ↦ (a ⊗ 1) Ω` não perde nada: o lado tem o seu operador de Tomita. -/
theorem no_par_ha_operador_de_tomita [Nonempty n] :
    Function.Injective fun a : Matrix n n ℂ => (a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n := by
  intro a b h
  have hN : (((Real.sqrt (Fintype.card n))⁻¹ : ℝ) : ℂ) ≠ 0 := by
    have h1 : (0 : ℝ) < Fintype.card n := by exact_mod_cast Fintype.card_pos
    exact_mod_cast (inv_pos.2 (Real.sqrt_pos.2 h1)).ne'
  ext i j
  have h1 := congrFun h (i, j)
  simp only [lado_no_vetorAbsoluto] at h1
  exact mul_right_cancel₀ hN h1

/-- E esse operador é a própria troca dos lados, com a conjugação complexa: `aᴴ Ω = conj (a Ω) ∘ troca`. -/
theorem no_par_tomita_e_a_troca (a : Matrix n n ℂ) :
    (aᴴ ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n =
      fun p => star (((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) p.swap) := by
  funext p
  rw [lado_no_vetorAbsoluto, lado_no_vetorAbsoluto, star_mul', conjTranspose_apply]
  congr 1
  exact (Complex.conj_ofReal _).symm

omit [DecidableEq n] in
/-- `tr(R (a ⊗ 1)) = tr(R_int a)`. -/
theorem traco_de_um_lado [DecidableEq n] (R : Matrix (n × n) (n × n) ℂ) (a : Matrix n n ℂ) :
    (R * (a ⊗ₖ (1 : Matrix n n ℂ))).trace = (partialTraceRight R * a).trace := by
  simp only [trace, diag_apply, mul_apply, Fintype.sum_prod_type, kroneckerMap_apply, one_apply,
    partialTraceRight, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun k _ => ?_
  refine Finset.sum_congr rfl fun j _ => ?_
  simp

/-- `⟨Ω, (a ⊗ 1) Ω⟩ = tr(1_abs a)`: no vetor `Ω`, o lado é `1_abs`. -/
theorem o_lado_no_vetorAbsoluto [Nonempty n] (a : Matrix n n ℂ) :
    star (vetorAbsoluto n) ⬝ᵥ ((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) =
      (absoluteRho n * a).trace := by
  have hN : (0 : ℝ) ≤ Fintype.card n := Nat.cast_nonneg _
  have hs : (((Real.sqrt (Fintype.card n))⁻¹ : ℝ) : ℂ) * (((Real.sqrt (Fintype.card n))⁻¹ : ℝ) : ℂ) =
      (Fintype.card n : ℂ)⁻¹ := by
    rw [← Complex.ofReal_mul, ← mul_inv, Real.mul_self_sqrt hN]
    push_cast
    rfl
  simp only [dotProduct, lado_no_vetorAbsoluto, Fintype.sum_prod_type, Pi.star_apply, vetorAbsoluto]
  rw [absoluteRho, trace, Finset.sum_congr rfl]
  intro i _
  rw [Finset.sum_eq_single i]
  · simp only [if_true, diag_apply, diagonal_mul]
    rw [← hs, Complex.star_def, Complex.conj_ofReal]
    ring
  · intro j _ hj; simp [Ne.symm hj]
  · intro h; exact absurd (Finset.mem_univ _) h

/-- Em `Ω`, o que um lado faz o outro também faz: `(1 ⊗ bᵀ) Ω = (b ⊗ 1) Ω`. -/
theorem no_vetorAbsoluto_um_lado_diz_o_outro (b : Matrix n n ℂ) :
    ((1 : Matrix n n ℂ) ⊗ₖ bᵀ) *ᵥ vetorAbsoluto n = (b ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n := by
  funext p
  rw [lado_no_vetorAbsoluto]
  obtain ⟨i, j⟩ := p
  simp only [mulVec, dotProduct, Fintype.sum_prod_type, kroneckerMap_apply, one_apply, vetorAbsoluto,
    transpose_apply]
  rw [Finset.sum_eq_single i]
  · rw [Finset.sum_eq_single i]
    · simp
    · intro l _ hl; simp [Ne.symm hl]
    · intro h; exact absurd (Finset.mem_univ _) h
  · intro k _ hk
    refine Finset.sum_eq_zero fun l _ => ?_
    simp [Ne.symm hk]
  · intro h; exact absurd (Finset.mem_univ _) h

/-- `⟨Ω, (1 ⊗ b) Ω⟩ = tr(1_abs b)`: no vetor `Ω`, o outro lado também é `1_abs`. -/
theorem o_outro_lado_no_vetorAbsoluto [Nonempty n] (b : Matrix n n ℂ) :
    star (vetorAbsoluto n) ⬝ᵥ (((1 : Matrix n n ℂ) ⊗ₖ b) *ᵥ vetorAbsoluto n) =
      (absoluteRho n * b).trace := by
  have h := no_vetorAbsoluto_um_lado_diz_o_outro (n := n) bᵀ
  rw [transpose_transpose] at h
  rw [h, o_lado_no_vetorAbsoluto, absoluteRho, trace, trace]
  exact Finset.sum_congr rfl fun i _ => by simp [diagonal_mul]

/-- `tr(R (1 ⊗ b)) = tr(R_ext b)`. -/
theorem traco_do_outro_lado (R : Matrix (n × n) (n × n) ℂ) (b : Matrix n n ℂ) :
    (R * ((1 : Matrix n n ℂ) ⊗ₖ b)).trace = (partialTraceLeft R * b).trace := by
  simp only [trace, diag_apply, mul_apply, Fintype.sum_prod_type, kroneckerMap_apply, one_apply,
    partialTraceLeft, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm (f := fun l i => R (i, j) (i, l) * b l j)]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_eq_single i]
  · simp
  · intro k _ hk
    simp [hk]
  · intro h; exact absurd (Finset.mem_univ _) h

/-- Um registro clássico sem peso nulo tem, sozinho, o seu operador de Tomita: `v ↦ v ψ` não perde nada. -/
theorem registro_classico_tem_operador_de_tomita {m : Type} [Fintype m] [DecidableEq m] (ψ : m → ℂ)
    (h : ∀ i, ψ i ≠ 0) : Function.Injective fun v : m → ℂ => diagonal v *ᵥ ψ := by
  intro v w hvw
  funext i
  have h1 := congrFun hvw i
  simp only [mulVec_diagonal] at h1
  exact mul_right_cancel₀ (h i) h1

/-- **No par ligado, cada lado cumpre as duas exigências.** Se a troca deixa o par o mesmo, nenhum nível é vazio, a direção é zero e o par não é
    `1_abs`: cada lado tem o estado que o vetor `Ω` lhe dá, em que o seu operador de Tomita existe, e o fluxo do par move os dois lados. -/
theorem no_par_ligado_cada_lado_le [Nonempty n] {R : Matrix (n × n) (n × n) ℂ} (hR : R.PosDef)
    (ht : R.trace = 1) (hJ : troca R = R) (hK : direcaoDoPar R * R = 0)
    (hne : R ≠ absoluteRho (n × n)) :
    (∀ a : Matrix n n ℂ, star (vetorAbsoluto n) ⬝ᵥ ((a ⊗ₖ (1 : Matrix n n ℂ)) *ᵥ vetorAbsoluto n) =
      (R * (a ⊗ₖ (1 : Matrix n n ℂ))).trace) ∧
    (∀ b : Matrix n n ℂ, star (vetorAbsoluto n) ⬝ᵥ (((1 : Matrix n n ℂ) ⊗ₖ b) *ᵥ vetorAbsoluto n) =
      (R * ((1 : Matrix n n ℂ) ⊗ₖ b)).trace) ∧
    (∃ (t : ℝ) (a : Matrix n n ℂ),
      sigma R t (a ⊗ₖ (1 : Matrix n n ℂ)) ≠ a ⊗ₖ (1 : Matrix n n ℂ)) ∧
    (∃ (t : ℝ) (b : Matrix n n ℂ),
      sigma R t ((1 : Matrix n n ℂ) ⊗ₖ b) ≠ (1 : Matrix n n ℂ) ⊗ₖ b) := by
  obtain ⟨h1, h1b⟩ := lados_no_zero_sao_absolutos hR ht hK
  obtain ⟨t, a, hta⟩ := (lendo hR ht hK).2.2.2 hne
  refine ⟨fun a => by rw [o_lado_no_vetorAbsoluto, traco_de_um_lado, h1],
    fun b => by rw [o_outro_lado_no_vetorAbsoluto, traco_do_outro_lado, h1b], ⟨t, a, hta⟩, t, a, ?_⟩
  intro h
  apply hta
  rw [← troca_leva_um_lado_ao_outro, ← um_le_o_outro_no_mesmo_passo hJ] at h
  have h2 := congrArg troca h
  rwa [troca_troca, troca_troca] at h2

end Lendo

/-- A raiz do espaço é a metade do espaço só em `d = 4`. -/
theorem raiz_igual_metade_sse_quatro {d : ℝ} (hd : 0 < d) : Real.sqrt d = d / 2 ↔ d = 4 := by
  rw [Real.sqrt_eq_iff_mul_self_eq hd.le (by positivity)]
  constructor
  · intro h
    have h1 : d * (d - 4) = 0 := by nlinarith
    rcases mul_eq_zero.1 h1 with h2 | h2
    · exact absurd h2 hd.ne'
    · linarith
  · intro h
    rw [h]; norm_num

/-! ## E — o par de dois ligado -/

/-- Dois lados de dois estados; `x` é o peso total de estarem diferentes. -/
def parLigado (x : ℝ) : Bool × Bool → ℝ := fun y => if y.1 = y.2 then (1 - x) / 2 else x / 2

theorem parLigado_lados (x : ℝ) (i : Bool) :
    leftMarginal (parLigado x) i = 1 / 2 ∧ rightMarginal (parLigado x) i = 1 / 2 := by
  constructor <;> cases i <;> simp [leftMarginal, rightMarginal, parLigado] <;> ring

/-- `S = ln 2 + h(x)`, com `h` a entropia binária. -/
theorem parLigado_entropia (x : ℝ) :
    finiteEntropy (parLigado x) = Real.log 2 + Real.binEntropy x := by
  have h : ∀ y : ℝ, entropyAtom (y / 2) = (y * Real.log 2 + entropyAtom y) / 2 := by
    intro y
    have h2 : entropyAtom ((1 : ℝ) / 2) = Real.log 2 / 2 := by
      rw [entropyAtom, one_div, Real.log_inv]; ring
    rw [show y / 2 = y * (1 / 2) by ring, entropyAtom_mul, h2]; ring
  have hb : Real.binEntropy x = entropyAtom x + entropyAtom (1 - x) := by
    rw [Real.binEntropy, entropyAtom, entropyAtom, Real.log_inv, Real.log_inv]; ring
  rw [hb]
  simp only [finiteEntropy, parLigado, Fintype.sum_prod_type, Fintype.sum_bool]
  simp only [if_true, reduceCtorEq, if_false]
  rw [h, h]; ring

/-- `S/S_max = ½ + h(x)/(2·ln 2)`. -/
theorem parLigado_razao (x : ℝ) :
    finiteEntropy (parLigado x) / Real.log 4 = 1 / 2 + Real.binEntropy x / (2 * Real.log 2) := by
  have h4 : Real.log 4 = 2 * Real.log 2 := by
    rw [show (4 : ℝ) = 2 ^ 2 by norm_num, Real.log_pow]; norm_num
  have h2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  rw [parLigado_entropia, h4]
  field_simp

/-- `S/S_max → ½` quando o peso de estarem diferentes vai a zero. -/
theorem parLigado_tende_a_metade :
    Tendsto (fun x => finiteEntropy (parLigado x) / Real.log 4) (𝓝 0) (𝓝 (1 / 2)) := by
  have h : Tendsto (fun x => 1 / 2 + Real.binEntropy x / (2 * Real.log 2)) (𝓝 0)
      (𝓝 (1 / 2 + Real.binEntropy 0 / (2 * Real.log 2))) :=
    ((Real.binEntropy_continuous.tendsto 0).div_const _).const_add _
  rw [Real.binEntropy_zero, zero_div, add_zero] at h
  exact h.congr (fun x => (parLigado_razao x).symm)

/-- O mesmo limite quando o peso de estarem diferentes vai a um: cada lado é a negação do outro. -/
theorem parLigado_tende_a_metade_nos_opostos :
    Tendsto (fun x => finiteEntropy (parLigado x) / Real.log 4) (𝓝 1) (𝓝 (1 / 2)) := by
  have h : Tendsto (fun x => 1 / 2 + Real.binEntropy x / (2 * Real.log 2)) (𝓝 1)
      (𝓝 (1 / 2 + Real.binEntropy 1 / (2 * Real.log 2))) :=
    ((Real.binEntropy_continuous.tendsto 1).div_const _).const_add _
  rw [Real.binEntropy_one, zero_div, add_zero] at h
  exact h.congr (fun x => (parLigado_razao x).symm)

/-- Trocar os lados, ou negar os dois, deixa o par o mesmo. -/
theorem parLigado_trocado_e_negado (x : ℝ) (y : Bool × Bool) :
    parLigado x (y.2, y.1) = parLigado x y ∧ parLigado x (!y.1, !y.2) = parLigado x y := by
  rcases y with ⟨i, j⟩
  cases i <;> cases j <;> simp [parLigado]

/-! ## F — negar o peso é inverter a direção -/

/-- O peso de uma face na direção `κ`: `w(κ) = (1 + tanh(κ/2))/2`. -/
def peso (κ : ℝ) : ℝ := (1 + qKappa κ) / 2

theorem negar_e_inverter (κ : ℝ) : 1 - peso κ = peso (-κ) := by
  unfold peso
  rw [q_odd]; ring

theorem o_repouso_e_o_zero (κ : ℝ) : 1 - peso κ = peso κ ↔ κ = 0 := by
  unfold peso qKappa
  constructor
  · intro h
    have h1 : Real.tanh (κ / 2) = 0 := by linarith
    rw [Real.tanh_eq_sinh_div_cosh, div_eq_zero_iff] at h1
    rcases h1 with h2 | h2
    · have h3 := Real.sinh_eq_zero.1 h2
      linarith
    · exact absurd h2 (Real.cosh_pos _).ne'
  · intro h
    simp [h]; norm_num

end

end TGLExt.NegacaoDeSi

#print axioms TGLExt.NegacaoDeSi.absoluto_de_log_central
#print axioms TGLExt.NegacaoDeSi.gerador_nulo_sse_absoluto
#print axioms TGLExt.NegacaoDeSi.gerador_invariante_sse_absoluto
#print axioms TGLExt.NegacaoDeSi.geradorSozinho_eq_zero_sse
#print axioms TGLExt.NegacaoDeSi.sozinho_no_zero_sse_absoluto
#print axioms TGLExt.NegacaoDeSi.sozinho_inverter_e_ficar_sse_absoluto
#print axioms TGLExt.NegacaoDeSi.log_de_exp
#print axioms TGLExt.NegacaoDeSi.antiunitaria_que_fixa_o_estado_fixa_o_log
#print axioms TGLExt.NegacaoDeSi.sozinho_inverter_e_ficar_antiunitario_sse_absoluto
#print axioms TGLExt.NegacaoDeSi.sozinho_nos_pesos
#print axioms TGLExt.NegacaoDeSi.no_par_inverter_e_ficar
#print axioms TGLExt.NegacaoDeSi.lados_no_zero_sao_uniformes
#print axioms TGLExt.NegacaoDeSi.atomo_de_entropia
#print axioms TGLExt.NegacaoDeSi.entropia_maxima
#print axioms TGLExt.NegacaoDeSi.um_lado_e_no_maximo_a_metade
#print axioms TGLExt.NegacaoDeSi.registro_de_lado_uniforme
#print axioms TGLExt.NegacaoDeSi.a_metade_e_a_informacao_partilhada
#print axioms TGLExt.NegacaoDeSi.a_ligacao_e_o_que_sai_do_absoluto
#print axioms TGLExt.NegacaoDeSi.trocar_inverte_a_direcao
#print axioms TGLExt.NegacaoDeSi.no_par_negar_se_e_permanecer
#print axioms TGLExt.NegacaoDeSi.o_par_nao_desce_da_metade
#print axioms TGLExt.NegacaoDeSi.entropiaDe_maxima
#print axioms TGLExt.NegacaoDeSi.troca_troca
#print axioms TGLExt.NegacaoDeSi.troca_inverte_a_direcao
#print axioms TGLExt.NegacaoDeSi.lado_interior_fiel
#print axioms TGLExt.NegacaoDeSi.lado_exterior_fiel
#print axioms TGLExt.NegacaoDeSi.lados_de_traco
#print axioms TGLExt.NegacaoDeSi.lados_que_se_igualam
#print axioms TGLExt.NegacaoDeSi.lados_no_zero_sao_absolutos
#print axioms TGLExt.NegacaoDeSi.no_par_quantico_negar_se_e_permanecer
#print axioms TGLExt.NegacaoDeSi.sem_ligacao_o_par_e_absoluto
#print axioms TGLExt.NegacaoDeSi.sozinho_so_a_unidade_comuta_com_tudo
#print axioms TGLExt.NegacaoDeSi.o_mesmo_em_todo_estado_sse_unidade
#print axioms TGLExt.NegacaoDeSi.troca_leva_um_lado_ao_outro
#print axioms TGLExt.NegacaoDeSi.no_par_quem_comuta_e_o_conjugado
#print axioms TGLExt.NegacaoDeSi.sozinho_nao_ha_operador_de_tomita
#print axioms TGLExt.NegacaoDeSi.onde_ha_operador_de_tomita_ha_o_par
#print axioms TGLExt.NegacaoDeSi.tomita_e_so_o_J_sse_absoluto
#print axioms TGLExt.NegacaoDeSi.parado_sse_comuta_com_o_log
#print axioms TGLExt.NegacaoDeSi.registro_classico_parado
#print axioms TGLExt.NegacaoDeSi.sozinho_parado_sse_absoluto
#print axioms TGLExt.NegacaoDeSi.lendo
#print axioms TGLExt.NegacaoDeSi.um_le_o_outro_no_mesmo_passo
#print axioms TGLExt.NegacaoDeSi.um_lado_pede_outro_do_seu_tamanho
#print axioms TGLExt.NegacaoDeSi.lado_no_vetorAbsoluto
#print axioms TGLExt.NegacaoDeSi.no_par_ha_operador_de_tomita
#print axioms TGLExt.NegacaoDeSi.no_par_tomita_e_a_troca
#print axioms TGLExt.NegacaoDeSi.traco_de_um_lado
#print axioms TGLExt.NegacaoDeSi.o_lado_no_vetorAbsoluto
#print axioms TGLExt.NegacaoDeSi.no_vetorAbsoluto_um_lado_diz_o_outro
#print axioms TGLExt.NegacaoDeSi.o_outro_lado_no_vetorAbsoluto
#print axioms TGLExt.NegacaoDeSi.traco_do_outro_lado
#print axioms TGLExt.NegacaoDeSi.registro_classico_tem_operador_de_tomita
#print axioms TGLExt.NegacaoDeSi.no_par_ligado_cada_lado_le
#print axioms TGLExt.NegacaoDeSi.raiz_igual_metade_sse_quatro
#print axioms TGLExt.NegacaoDeSi.parLigado_lados
#print axioms TGLExt.NegacaoDeSi.parLigado_entropia
#print axioms TGLExt.NegacaoDeSi.parLigado_razao
#print axioms TGLExt.NegacaoDeSi.parLigado_tende_a_metade
#print axioms TGLExt.NegacaoDeSi.parLigado_tende_a_metade_nos_opostos
#print axioms TGLExt.NegacaoDeSi.parLigado_trocado_e_negado
#print axioms TGLExt.NegacaoDeSi.negar_e_inverter
#print axioms TGLExt.NegacaoDeSi.o_repouso_e_o_zero
