import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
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

## Parede (o que não está tipado)

O teorema de Wigner (a distribuição empírica dos autovalores de matrizes aleatórias simétricas
converge ao semicírculo) não está tipado: pede probabilidade de matrizes aleatórias e convergência
fraca de medidas espectrais. Os momentos pares (números de Catalan) além do segundo também não.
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
    have hx : 2 * σ ≤ |x| := by
      by_contra h'
      push_neg at h'
      exact hn (abs_lt.mp h')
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
          rw [uIoc_of_le (neg_le_self (le_of_lt (half_pos Real.pi_pos))), Set.mem_Ioc] at h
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

end TGLExt.OSemicirculoDeWigner
