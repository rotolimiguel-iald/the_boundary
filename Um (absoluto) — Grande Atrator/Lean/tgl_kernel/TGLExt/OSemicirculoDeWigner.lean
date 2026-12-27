import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.SpecificLimits.Normed
import Mathlib.Combinatorics.Enumerative.Catalan.Basic
import Mathlib.LinearAlgebra.Matrix.Symmetric
import Mathlib.LinearAlgebra.Matrix.Trace
import TGLExt.ALuzEOZeroModular

/-!
# O semicírculo de Wigner e a borda 2σ

Pedido do operador (27/12/2026, 19h41 UTC): «Consegue tipar o que falta no mathlib». A Mathlib não
tem a lei do semicírculo. Aqui se define a densidade e se provam os fatos que a borda de Wigner do
artigo do toro usa.

`ρ_σ(x) = √(4σ² − x²) / (2πσ²)`. A raiz real é zero para argumento negativo, de modo que a fórmula
já vale em toda a reta.

## O que se prova

* `a_densidade_nao_e_negativa`; `fora_da_borda_e_zero` (`|x| ≥ 2σ`); `dentro_da_borda_e_positiva`.
* ★★★ `o_suporte_e_a_borda`: `{x | ρ(x) > 0} = (−2σ, 2σ)`.
* ★★★ `a_massa_e_um`: `∫_{−2σ}^{2σ} ρ = 1` (pela `integral_sqrt_one_sub_sq` da Mathlib e x = 2σt).
* ★★ `a_media_e_zero`: `∫ x·ρ = 0`.
* ★★★ `a_variancia_e_sigma_quadrado`: `∫ x²·ρ = σ²` (pela substituição x = sen θ e
  `integral_sin_sq_mul_cos_sq`).
* ★★★★ `a_borda_de_wigner_e_dois_sigma`: a borda do suporte é o dobro do desvio padrão, a densidade
  se anula exatamente nas duas bordas, e a fase do espectro (seção 13 de `ALuzEOZeroModular`) cola
  as duas bordas na volta.

## Os momentos (27/12, 20h19 UTC: «prossiga com tudo que ainda falta»)

* ★★★★ `os_momentos_sao_catalan`: `∫ x^{2k} ρ_σ = σ^{2k}·C_k` para todo k (C_k = número de
  Catalan), por `J_{n+2} = (n+1)/(n+2)·J_n` com `J_n = ∫_{−π/2}^{π/2} senⁿ`.
* ★★ `os_momentos_impares_sao_zero`.
* ★★★ `o_segundo_momento_das_matrizes_de_sinais`: para toda matriz simétrica de sinais ±1 de
  ordem N, `tr(X²) = N²`; a escala X/√N tem segundo momento 1 = σ²·C₁ em todo N.
* ★★★★ `nenhum_espectro_finito_tem_os_momentos` (PAREDE em teorema): nenhuma lista finita de
  autovalores tem todos os momentos do semicírculo. Se o maior |x| passa de 2, o átomo máximo
  já supera C_N; se fica abaixo de 2, `(2k+1)(k+1)(x²/4)ᵏ → 0` contra `4ᵏ ≤ (2k+1)(k+1)C_k`.
  Logo o semicírculo de Wigner não é o espectro de nenhuma matriz de ordem finita: só o limite
  N → ∞ o atinge.

## Parede (o que não está tipado)

A convergência de Wigner (a medida espectral empírica de matrizes aleatórias simétricas converge
ao semicírculo, em probabilidade ou quase certamente) não está tipada: pede probabilidade de
matrizes aleatórias, a contagem de caminhos de Dyck nos traços `E tr(X^{2k})` e convergência fraca
de medidas. O que está tipado é o alvo (os momentos de Catalan) e a impossibilidade de alcançá-lo
em ordem finita.
-/

set_option autoImplicit false

namespace TGLExt.OSemicirculoDeWigner

open Real intervalIntegral

/-- A densidade do semicírculo de raio `2σ`. -/
noncomputable def semicirculo (σ x : ℝ) : ℝ := √(4 * σ ^ 2 - x ^ 2) / (2 * π * σ ^ 2)

theorem a_densidade_nao_e_negativa (σ x : ℝ) : 0 ≤ semicirculo σ x := by
  unfold semicirculo
  positivity

theorem fora_da_borda_e_zero (σ x : ℝ) (hσ : 0 ≤ σ) (hx : 2 * σ ≤ |x|) : semicirculo σ x = 0 := by
  unfold semicirculo
  have h : 4 * σ ^ 2 - x ^ 2 ≤ 0 := by
    have := sq_abs x
    nlinarith [abs_nonneg x]
  rw [Real.sqrt_eq_zero'.mpr h, zero_div]

theorem dentro_da_borda_e_positiva (σ x : ℝ) (hσ : 0 < σ) (hx : |x| < 2 * σ) :
    0 < semicirculo σ x := by
  unfold semicirculo
  obtain ⟨h1, h2⟩ := abs_lt.mp hx
  have h : 0 < 4 * σ ^ 2 - x ^ 2 := by
    nlinarith [mul_pos (show 0 < 2 * σ - x by linarith) (show 0 < 2 * σ + x by linarith)]
  exact div_pos (Real.sqrt_pos.mpr h) (mul_pos (mul_pos two_pos Real.pi_pos) (pow_pos hσ 2))

/-- ★★★ O SUPORTE É A BORDA: a densidade é positiva exatamente em `(−2σ, 2σ)`. -/
theorem o_suporte_e_a_borda (σ : ℝ) (hσ : 0 < σ) :
    {x | 0 < semicirculo σ x} = Set.Ioo (-(2 * σ)) (2 * σ) := by
  ext x
  simp only [Set.mem_setOf_eq, Set.mem_Ioo]
  constructor
  · intro h
    by_contra hn
    have hx : 2 * σ ≤ |x| := not_lt.mp fun h' => hn (abs_lt.mp h')
    rw [fora_da_borda_e_zero σ x hσ.le hx] at h
    exact lt_irrefl 0 h
  · rintro ⟨h1, h2⟩
    exact dentro_da_borda_e_positiva σ x hσ (abs_lt.mpr ⟨h1, h2⟩)

theorem integral_t2_sqrt : ∫ x in (-1 : ℝ)..1, x ^ 2 * √(1 - x ^ 2) = π / 8 :=
  calc
    _ = ∫ x in sin (-(π / 2))..sin (π / 2), x ^ 2 * √(1 - x ^ 2) := by
          rw [sin_neg, sin_pi_div_two]
    _ = ∫ x in (-(π / 2))..(π / 2), (sin x ^ 2 * √(1 - sin x ^ 2)) * cos x :=
          (integral_comp_mul_deriv (fun x _ => hasDerivAt_sin x) continuousOn_cos
            (by fun_prop)).symm
    _ = ∫ x in (-(π / 2))..(π / 2), sin x ^ 2 * cos x ^ 2 := by
          refine integral_congr_ae (MeasureTheory.ae_of_all _ fun x h => ?_)
          rw [Set.uIoc_of_le (neg_le_self (le_of_lt (half_pos Real.pi_pos))), Set.mem_Ioc] at h
          rw [← Real.cos_eq_sqrt_one_sub_sin_sq (le_of_lt h.1) h.2]
          ring
    _ = π / 8 := by
          rw [integral_sin_sq_mul_cos_sq]
          have h1 : sin (4 * (π / 2)) = 0 := by
            rw [show 4 * (π / 2) = ((2 : ℕ) : ℝ) * π by push_cast; ring]
            exact sin_nat_mul_pi 2
          have h2 : sin (4 * -(π / 2)) = 0 := by
            rw [show 4 * -(π / 2) = ((-2 : ℤ) : ℝ) * π by push_cast; ring]
            exact sin_int_mul_pi (-2)
          rw [h1, h2]
          ring

theorem integral_da_raiz (σ : ℝ) (hσ : 0 < σ) :
    ∫ x in (-(2 * σ))..(2 * σ), √(4 * σ ^ 2 - x ^ 2) = 2 * π * σ ^ 2 := by
  have hc : (2 * σ) ≠ 0 := (mul_pos two_pos hσ).ne'
  have h := intervalIntegral.integral_comp_mul_left (fun x => √(4 * σ ^ 2 - x ^ 2)) hc
    (a := -1) (b := 1)
  have e : ∀ t : ℝ, √(4 * σ ^ 2 - (2 * σ * t) ^ 2) = 2 * σ * √(1 - t ^ 2) := by
    intro t
    rw [show 4 * σ ^ 2 - (2 * σ * t) ^ 2 = (2 * σ) ^ 2 * (1 - t ^ 2) by ring,
      Real.sqrt_mul (by positivity), Real.sqrt_sq (by linarith)]
  simp only [e, intervalIntegral.integral_const_mul, integral_sqrt_one_sub_sq, mul_neg, mul_one,
    smul_eq_mul] at h
  rw [eq_inv_mul_iff_mul_eq₀ hc] at h
  rw [← h]
  ring

/-- ★★★ A MASSA É UM. -/
theorem a_massa_e_um (σ : ℝ) (hσ : 0 < σ) :
    ∫ x in (-(2 * σ))..(2 * σ), semicirculo σ x = 1 := by
  unfold semicirculo
  rw [intervalIntegral.integral_div, integral_da_raiz σ hσ,
    div_self (mul_pos (mul_pos two_pos Real.pi_pos) (pow_pos hσ 2)).ne']

/-- ★★ A MÉDIA É ZERO. -/
theorem a_media_e_zero (σ : ℝ) : ∫ x in (-(2 * σ))..(2 * σ), x * semicirculo σ x = 0 := by
  have h := intervalIntegral.integral_comp_neg (fun x => x * semicirculo σ x)
    (a := -(2 * σ)) (b := 2 * σ)
  simp only [neg_neg] at h
  have e : (fun x => -x * semicirculo σ (-x)) = fun x => -(x * semicirculo σ x) := by
    funext x
    unfold semicirculo
    rw [neg_sq]
    ring
  rw [e, intervalIntegral.integral_neg] at h
  linarith

theorem integral_x2_raiz (σ : ℝ) (hσ : 0 < σ) :
    ∫ x in (-(2 * σ))..(2 * σ), x ^ 2 * √(4 * σ ^ 2 - x ^ 2) = 2 * π * σ ^ 4 := by
  have hc : (2 * σ) ≠ 0 := (mul_pos two_pos hσ).ne'
  have h := intervalIntegral.integral_comp_mul_left
    (fun x => x ^ 2 * √(4 * σ ^ 2 - x ^ 2)) hc (a := -1) (b := 1)
  have e : ∀ t : ℝ, (2 * σ * t) ^ 2 * √(4 * σ ^ 2 - (2 * σ * t) ^ 2)
      = 8 * σ ^ 3 * (t ^ 2 * √(1 - t ^ 2)) := by
    intro t
    rw [show 4 * σ ^ 2 - (2 * σ * t) ^ 2 = (2 * σ) ^ 2 * (1 - t ^ 2) by ring,
      Real.sqrt_mul (by positivity), Real.sqrt_sq (by linarith)]
    ring
  simp only [e, intervalIntegral.integral_const_mul, integral_t2_sqrt, mul_neg, mul_one,
    smul_eq_mul] at h
  rw [eq_inv_mul_iff_mul_eq₀ hc] at h
  rw [← h]
  ring

/-- ★★★ A VARIÂNCIA É σ². -/
theorem a_variancia_e_sigma_quadrado (σ : ℝ) (hσ : 0 < σ) :
    ∫ x in (-(2 * σ))..(2 * σ), x ^ 2 * semicirculo σ x = σ ^ 2 := by
  have e : (fun x => x ^ 2 * semicirculo σ x)
      = fun x => x ^ 2 * √(4 * σ ^ 2 - x ^ 2) / (2 * π * σ ^ 2) := by
    funext x
    unfold semicirculo
    ring
  rw [e, intervalIntegral.integral_div, integral_x2_raiz σ hσ,
    div_eq_iff (mul_pos (mul_pos two_pos Real.pi_pos) (pow_pos hσ 2)).ne']
  ring

/-- ★★★★ A BORDA DE WIGNER É 2σ.
    (i) a densidade é positiva exatamente em `(−2σ, 2σ)` e se anula nas duas bordas;
    (ii) massa 1, média 0, variância σ²: a borda é o dobro do desvio padrão;
    (iii) a fase do espectro cola as duas bordas na volta (o toro da seção 13). -/
theorem a_borda_de_wigner_e_dois_sigma (σ : ℝ) (hσ : 0 < σ) :
    {x | 0 < semicirculo σ x} = Set.Ioo (-(2 * σ)) (2 * σ) ∧
    semicirculo σ (-(2 * σ)) = 0 ∧ semicirculo σ (2 * σ) = 0 ∧
    ∫ x in (-(2 * σ))..(2 * σ), semicirculo σ x = 1 ∧
    ∫ x in (-(2 * σ))..(2 * σ), x * semicirculo σ x = 0 ∧
    ∫ x in (-(2 * σ))..(2 * σ), x ^ 2 * semicirculo σ x = σ ^ 2 ∧
    TGLExt.ALuzEOZeroModular.faseDoEspectro (-2 * σ) (2 * σ) (-2 * σ)
      = TGLExt.ALuzEOZeroModular.faseDoEspectro (-2 * σ) (2 * σ) (2 * σ) := by
  refine ⟨o_suporte_e_a_borda σ hσ, ?_, ?_, a_massa_e_um σ hσ, a_media_e_zero σ,
    a_variancia_e_sigma_quadrado σ hσ, TGLExt.ALuzEOZeroModular.a_borda_de_wigner_fecha_a_volta σ hσ⟩
  · exact fora_da_borda_e_zero σ _ hσ.le (by rw [abs_neg]; exact le_abs_self _)
  · exact fora_da_borda_e_zero σ _ hσ.le (le_abs_self _)

/-! ## Os momentos pares são os números de Catalan -/

/-- `J n = ∫_{−π/2}^{π/2} senⁿ θ dθ`. -/
noncomputable def J (n : ℕ) : ℝ := ∫ x in (-(π / 2))..(π / 2), sin x ^ n

theorem J_zero : J 0 = π := by
  unfold J
  simp only [pow_zero, integral_one]
  ring

theorem J_rec (n : ℕ) : ((n : ℝ) + 2) * J (n + 2) = (n + 1) * J n := by
  have h : (n : ℝ) + 2 ≠ 0 := by positivity
  unfold J
  rw [integral_sin_pow, cos_neg, cos_pi_div_two]
  simp only [mul_zero, sub_self, zero_div, zero_add]
  rw [← mul_assoc, mul_div_cancel₀ _ h]

theorem J_par (k : ℕ) : (4 : ℝ) ^ k * J (2 * k) = π * Nat.centralBinom k := by
  induction k with
  | zero => simp [J_zero, Nat.centralBinom_zero]
  | succ k ih =>
    have hr := J_rec (2 * k)
    push_cast at hr
    have hc : ((k : ℝ) + 1) * (Nat.centralBinom (k + 1) : ℝ)
        = 2 * (2 * k + 1) * Nat.centralBinom k := by
      exact_mod_cast Nat.succ_mul_centralBinom_succ k
    have hk : (2 : ℝ) * k + 2 ≠ 0 := by positivity
    rw [show 2 * (k + 1) = 2 * k + 2 by ring]
    apply mul_left_cancel₀ hk
    linear_combination (4 : ℝ) ^ (k + 1) * hr + 4 * (2 * (k : ℝ) + 1) * ih - 2 * π * hc

theorem integral_pow_raiz (k : ℕ) :
    ∫ x in (-1 : ℝ)..1, x ^ (2 * k) * √(1 - x ^ 2) = J (2 * k) - J (2 * k + 2) :=
  calc
    _ = ∫ x in sin (-(π / 2))..sin (π / 2), x ^ (2 * k) * √(1 - x ^ 2) := by
          rw [sin_neg, sin_pi_div_two]
    _ = ∫ x in (-(π / 2))..(π / 2), (sin x ^ (2 * k) * √(1 - sin x ^ 2)) * cos x :=
          (integral_comp_mul_deriv (fun x _ => hasDerivAt_sin x) continuousOn_cos
            (by fun_prop)).symm
    _ = ∫ x in (-(π / 2))..(π / 2), (sin x ^ (2 * k) - sin x ^ (2 * k + 2)) := by
          refine integral_congr_ae (MeasureTheory.ae_of_all _ fun x h => ?_)
          rw [Set.uIoc_of_le (neg_le_self (le_of_lt (half_pos Real.pi_pos))), Set.mem_Ioc] at h
          rw [← Real.cos_eq_sqrt_one_sub_sin_sq (le_of_lt h.1) h.2]
          linear_combination sin x ^ (2 * k) * sin_sq_add_cos_sq x
    _ = J (2 * k) - J (2 * k + 2) := by
          unfold J
          exact integral_sub ((continuous_sin.pow _).intervalIntegrable _ _)
            ((continuous_sin.pow _).intervalIntegrable _ _)

theorem integral_x2k_raiz (σ : ℝ) (hσ : 0 < σ) (k : ℕ) :
    ∫ x in (-(2 * σ))..(2 * σ), x ^ (2 * k) * √(4 * σ ^ 2 - x ^ 2)
      = (2 * σ) ^ (2 * k + 2) * (J (2 * k) - J (2 * k + 2)) := by
  have hc : (2 * σ) ≠ 0 := (mul_pos two_pos hσ).ne'
  have h := intervalIntegral.integral_comp_mul_left
    (fun x => x ^ (2 * k) * √(4 * σ ^ 2 - x ^ 2)) hc (a := -1) (b := 1)
  have e : ∀ t : ℝ, (2 * σ * t) ^ (2 * k) * √(4 * σ ^ 2 - (2 * σ * t) ^ 2)
      = (2 * σ) ^ (2 * k + 1) * (t ^ (2 * k) * √(1 - t ^ 2)) := by
    intro t
    rw [show 4 * σ ^ 2 - (2 * σ * t) ^ 2 = (2 * σ) ^ 2 * (1 - t ^ 2) by ring,
      Real.sqrt_mul (by positivity), Real.sqrt_sq (by linarith)]
    ring
  simp only [e, intervalIntegral.integral_const_mul, integral_pow_raiz, mul_neg, mul_one,
    smul_eq_mul] at h
  rw [eq_inv_mul_iff_mul_eq₀ hc] at h
  rw [← h]
  ring

/-- ★★★★ OS MOMENTOS PARES SÃO OS NÚMEROS DE CATALAN: `∫ x^{2k} ρ_σ = σ^{2k}·C_k`. -/
theorem os_momentos_sao_catalan (σ : ℝ) (hσ : 0 < σ) (k : ℕ) :
    ∫ x in (-(2 * σ))..(2 * σ), x ^ (2 * k) * semicirculo σ x = σ ^ (2 * k) * catalan k := by
  have e : (fun x => x ^ (2 * k) * semicirculo σ x)
      = fun x => x ^ (2 * k) * √(4 * σ ^ 2 - x ^ 2) / (2 * π * σ ^ 2) := by
    funext x
    unfold semicirculo
    ring
  have hden : (2 * π * σ ^ 2) ≠ 0 := (mul_pos (mul_pos two_pos Real.pi_pos) (pow_pos hσ 2)).ne'
  have hp : (2 * σ) ^ (2 * k + 2) = 4 ^ (k + 1) * σ ^ (2 * k + 2) := by
    rw [mul_pow, show 2 * k + 2 = 2 * (k + 1) by ring, pow_mul (2 : ℝ) 2 (k + 1)]
    norm_num
  have h1 := J_par k
  have h2 := J_rec (2 * k)
  push_cast at h2
  have hcat : ((k : ℝ) + 1) * (catalan k : ℝ) = Nat.centralBinom k := by
    exact_mod_cast succ_mul_catalan_eq_centralBinom k
  have hm : (2 * (k : ℝ) + 2) * 4 ^ k ≠ 0 := by positivity
  rw [e, intervalIntegral.integral_div, integral_x2k_raiz σ hσ k, div_eq_iff hden, hp]
  apply mul_left_cancel₀ hm
  linear_combination (4 : ℝ) ^ (k + 1) * σ ^ (2 * k + 2) * h1
    - (4 : ℝ) ^ (k + 1) * σ ^ (2 * k + 2) * 4 ^ k * h2 - 4 * π * 4 ^ k * σ ^ (2 * k + 2) * hcat

/-- ★★ OS MOMENTOS ÍMPARES SÃO ZERO. -/
theorem os_momentos_impares_sao_zero (σ : ℝ) (k : ℕ) :
    ∫ x in (-(2 * σ))..(2 * σ), x ^ (2 * k + 1) * semicirculo σ x = 0 := by
  have h := intervalIntegral.integral_comp_neg (fun x => x ^ (2 * k + 1) * semicirculo σ x)
    (a := -(2 * σ)) (b := 2 * σ)
  simp only [neg_neg] at h
  have e : (fun x => (-x) ^ (2 * k + 1) * semicirculo σ (-x))
      = fun x => -(x ^ (2 * k + 1) * semicirculo σ x) := by
    funext x
    unfold semicirculo
    rw [neg_sq, Odd.neg_pow ⟨k, rfl⟩]
    ring
  rw [e, intervalIntegral.integral_neg] at h
  linarith

/-! ## Matrizes de sinais e a parede da ordem finita -/

/-- ★★★ Toda matriz simétrica de sinais ±1 de ordem N tem `tr(X²) = N²`. -/
theorem o_segundo_momento_das_matrizes_de_sinais (N : ℕ) (X : Matrix (Fin N) (Fin N) ℝ)
    (hs : X.IsSymm) (h1 : ∀ i j, X i j = 1 ∨ X i j = -1) : (X * X).trace = (N : ℝ) ^ 2 := by
  have e : ∀ i j, X i j * X j i = 1 := fun i j => by
    rw [hs.apply i j]
    rcases h1 i j with h | h <;> rw [h] <;> norm_num
  simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply, e, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, mul_one]
  ring

theorem catalan_cota_superior (k : ℕ) : ((k : ℝ) + 1) * catalan k ≤ 4 ^ k := by
  have h : (k + 1) * catalan k ≤ 4 ^ k := by
    rw [succ_mul_catalan_eq_centralBinom]
    exact Nat.centralBinom_le_four_pow k
  exact_mod_cast h

theorem catalan_cota_inferior (k : ℕ) :
    (4 : ℝ) ^ k ≤ (2 * k + 1) * ((k + 1) * catalan k) := by
  have h := Nat.four_pow_le_two_mul_add_one_mul_central_binom k
  rw [← Nat.centralBinom_eq_two_mul_choose, ← succ_mul_catalan_eq_centralBinom] at h
  exact_mod_cast h

/-- ★★★★ PAREDE: NENHUM ESPECTRO FINITO TEM OS MOMENTOS DO SEMICÍRCULO (σ = 1). -/
theorem nenhum_espectro_finito_tem_os_momentos (N : ℕ) (hN : 0 < N) (x : Fin N → ℝ) :
    ¬ ∀ k : ℕ, (∑ i, x i ^ (2 * k)) / N = catalan k := by
  intro H
  haveI : Nonempty (Fin N) := ⟨⟨0, hN⟩⟩
  obtain ⟨i₀, hi₀⟩ := Finite.exists_max fun i => x i ^ 2
  obtain ⟨r, hr⟩ : ∃ r : ℝ, x i₀ ^ 2 = 4 * r := ⟨x i₀ ^ 2 / 4, by ring⟩
  have hi : ∀ i, x i ^ 2 ≤ 4 * r := fun i => by
    rw [← hr]
    exact hi₀ i
  have hr0 : 0 ≤ r := by nlinarith [sq_nonneg (x i₀)]
  have hNr : (0 : ℝ) < N := by exact_mod_cast hN
  have hsoma : ∀ k : ℕ, ∑ i, x i ^ (2 * k) = N * catalan k := by
    intro k
    have h := H k
    rw [div_eq_iff hNr.ne'] at h
    rw [h, mul_comm]
  rcases le_or_gt 1 r with h4 | h4
  · -- o átomo máximo pesa 1/N e já passa C_N
    have hcima := catalan_cota_superior N
    have hbaixo : (4 : ℝ) ^ N ≤ ∑ i, x i ^ (2 * N) := by
      calc (4 : ℝ) ^ N ≤ (4 * r) ^ N := pow_le_pow_left₀ (by norm_num) (by linarith) N
        _ = x i₀ ^ (2 * N) := by rw [pow_mul, hr]
        _ ≤ ∑ i, x i ^ (2 * N) :=
            Finset.single_le_sum (f := fun i => x i ^ (2 * N))
              (fun i _ => by
                show 0 ≤ x i ^ (2 * N)
                rw [pow_mul]
                exact pow_nonneg (sq_nonneg _) _)
              (Finset.mem_univ i₀)
    rw [hsoma N] at hbaixo
    have hc : (catalan N : ℝ) ≤ 0 := by nlinarith
    have hc0 : (catalan N : ℝ) = 0 := le_antisymm hc (Nat.cast_nonneg _)
    rw [hc0, mul_zero] at hbaixo
    have : (0 : ℝ) < 4 ^ N := by positivity
    linarith
  · -- abaixo da borda: (2k+1)(k+1)(x²/4)ᵏ → 0 contra 4ᵏ ≤ (2k+1)(k+1)·C_k
    have hr1 : |r| < 1 := abs_lt.mpr ⟨by linarith, h4⟩
    have T := tendsto_pow_const_mul_const_pow_of_abs_lt_one 2 hr1
    obtain ⟨a, ha⟩ := Filter.eventually_atTop.1
      (T.eventually (gt_mem_nhds (show (0 : ℝ) < 1 / 6 by norm_num)))
    have hka : ((a + 1 : ℕ) : ℝ) ^ 2 * r ^ (a + 1) < 1 / 6 := ha (a + 1) (by omega)
    have hcM : (N : ℝ) * catalan (a + 1) ≤ N * (4 ^ (a + 1) * r ^ (a + 1)) := by
      rw [← hsoma (a + 1), ← mul_pow]
      calc ∑ i, x i ^ (2 * (a + 1)) ≤ ∑ _i : Fin N, (4 * r) ^ (a + 1) :=
            Finset.sum_le_sum fun i _ => by
              rw [pow_mul]
              exact pow_le_pow_left₀ (sq_nonneg _) (hi i) _
        _ = N * (4 * r) ^ (a + 1) := by simp
    have hc : (catalan (a + 1) : ℝ) ≤ 4 ^ (a + 1) * r ^ (a + 1) := le_of_mul_le_mul_left hcM hNr
    have hlow := catalan_cota_inferior (a + 1)
    have hK : (1 : ℝ) ≤ ((a + 1 : ℕ) : ℝ) := by exact_mod_cast Nat.le_add_left 1 a
    have h1 : (4 : ℝ) ^ (a + 1) ≤ (2 * ((a + 1 : ℕ) : ℝ) + 1)
        * ((((a + 1 : ℕ) : ℝ) + 1) * (4 ^ (a + 1) * r ^ (a + 1))) :=
      hlow.trans (by gcongr)
    generalize ((a + 1 : ℕ) : ℝ) = K at hka h1 hK
    have hP : 0 ≤ r ^ (a + 1) := pow_nonneg hr0 _
    have hQ : (0 : ℝ) < 4 ^ (a + 1) := by positivity
    have e : (2 * K + 1) * ((K + 1) * (4 ^ (a + 1) * r ^ (a + 1)))
        = 4 ^ (a + 1) * ((2 * K + 1) * (K + 1) * r ^ (a + 1)) := by ring
    have h1' : (4 : ℝ) ^ (a + 1) * 1 ≤ 4 ^ (a + 1) * ((2 * K + 1) * (K + 1) * r ^ (a + 1)) := by
      rw [mul_one, ← e]
      exact h1
    have h2 : (1 : ℝ) ≤ (2 * K + 1) * (K + 1) * r ^ (a + 1) := le_of_mul_le_mul_left h1' hQ
    have h3 : (2 * K + 1) * (K + 1) ≤ 6 * K ^ 2 := by
      nlinarith [mul_nonneg (sub_nonneg.mpr hK) (sub_nonneg.mpr hK)]
    have h4' : (2 * K + 1) * (K + 1) * r ^ (a + 1) ≤ 6 * K ^ 2 * r ^ (a + 1) :=
      mul_le_mul_of_nonneg_right h3 hP
    nlinarith

end TGLExt.OSemicirculoDeWigner
