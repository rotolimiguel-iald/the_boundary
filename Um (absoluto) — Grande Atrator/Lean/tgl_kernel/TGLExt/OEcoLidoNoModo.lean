import TGLExt.APrevisaoDoEcoComSigma
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# O eco lido no modo

O modo amortecido tem frequência complexa `ω = ω_R − i·γ`. Com a amplitude prevista `C₀` e o fator
medido `Q = 1 + ε`, a cópia equivalente num atraso `τ` é `c = ε·e^{−iωτ}`, e a sua parte real é
`e^{−γτ}·(Re ε·cos ω_Rτ + Im ε·sen ω_Rτ)`.

Estatuto: os enunciados são álgebra do modo [REAL]. O módulo não traz medida nem veredito.
-/

namespace TGLExt.OEcoLidoNoModo

open TGLExt.APrevisaoDoEcoComSigma

noncomputable section

/-- A frequência complexa do modo amortecido: `ω = ω_R − i·γ`. -/
def frequencia (ωR γ : ℝ) : ℂ := (ωR : ℂ) - Complex.I * (γ : ℂ)

/-- [REAL] O expoente do atraso: `−(i·ω·τ) = −γτ + (−ω_Rτ)·i`. -/
theorem o_expoente_do_atraso (ωR γ τ : ℝ) :
    -(Complex.I * frequencia ωR γ * (τ : ℂ))
      = ((-(γ * τ) : ℝ) : ℂ) + ((-(ωR * τ) : ℝ) : ℂ) * Complex.I := by
  unfold frequencia
  push_cast
  linear_combination ((γ : ℂ) * (τ : ℂ)) * Complex.I_sq

/-- [REAL] O fator do atraso: `e^{−iωτ} = e^{−γτ}·(cos ω_Rτ − i·sen ω_Rτ)`. -/
theorem o_fator_do_atraso (ωR γ τ : ℝ) :
    Complex.exp (-(Complex.I * frequencia ωR γ * (τ : ℂ)))
      = ((Real.exp (-(γ * τ)) : ℝ) : ℂ)
          * (((Real.cos (ωR * τ) : ℝ) : ℂ) - Complex.I * ((Real.sin (ωR * τ) : ℝ) : ℂ)) := by
  rw [o_expoente_do_atraso, Complex.exp_add, Complex.exp_mul_I, ← Complex.ofReal_exp,
    ← Complex.ofReal_cos, ← Complex.ofReal_sin, Real.cos_neg, Real.sin_neg]
  push_cast
  ring

/-- [REAL] A cópia equivalente no atraso: o modo de amplitude `C₀·(1 + ε)` é o modo de amplitude `C₀`
    mais a cópia `ε·e^{−iωτ}` atrasada de `τ`, para todo atraso `τ`. -/
theorem a_copia_equivalente_no_atraso (C₀ ω ε : ℂ) (t τ : ℝ) :
    modo C₀ ω t + (ε * Complex.exp (-(Complex.I * ω * τ))) * modo C₀ ω (t - τ)
      = modo (C₀ * (1 + ε)) ω t := by
  rw [o_eco_do_modo_e_o_modo, mul_assoc ε, ← Complex.exp_add, neg_add_cancel, Complex.exp_zero,
    mul_one]

/-- [REAL] A parte real lida no atraso:
    `Re(ε·e^{−iωτ}) = e^{−γτ}·(Re ε·cos ω_Rτ + Im ε·sen ω_Rτ)`. -/
theorem a_parte_real_lida_no_atraso (ε : ℂ) (ωR γ τ : ℝ) :
    (ε * Complex.exp (-(Complex.I * frequencia ωR γ * (τ : ℂ)))).re
      = Real.exp (-(γ * τ)) * (ε.re * Real.cos (ωR * τ) + ε.im * Real.sin (ωR * τ)) := by
  rw [o_fator_do_atraso]
  simp only [Complex.mul_re, Complex.mul_im, Complex.sub_re, Complex.sub_im, Complex.ofReal_re,
    Complex.ofReal_im, Complex.I_re, Complex.I_im]
  ring

/-- [REAL] No quarto de período o excesso em fase não se lê: com `cos ω_Rτ = 0` e `ε` real, a parte
    real lida é zero. -/
theorem no_quarto_de_periodo_o_excesso_em_fase_nao_se_le (ε : ℂ) (ωR γ τ : ℝ) (hε : ε.im = 0)
    (hq : Real.cos (ωR * τ) = 0) :
    (ε * Complex.exp (-(Complex.I * frequencia ωR γ * (τ : ℂ)))).re = 0 := by
  rw [a_parte_real_lida_no_atraso, hε, hq]
  ring

/-- [REAL] O fator de avanço a meio período: com `ω_R·τ = π`, `e^{iωτ} = −e^{γτ}`. -/
theorem o_avanco_a_meio_periodo (ωR γ τ : ℝ) (hπ : ωR * τ = Real.pi) :
    Complex.exp (Complex.I * frequencia ωR γ * (τ : ℂ)) = -((Real.exp (γ * τ) : ℝ) : ℂ) := by
  have h : Complex.I * frequencia ωR γ * (τ : ℂ)
      = ((γ * τ : ℝ) : ℂ) + ((ωR * τ : ℝ) : ℂ) * Complex.I := by
    unfold frequencia
    push_cast
    linear_combination (-((γ : ℂ) * (τ : ℂ))) * Complex.I_sq
  rw [h, Complex.exp_add, Complex.exp_mul_I, ← Complex.ofReal_exp, ← Complex.ofReal_cos,
    ← Complex.ofReal_sin, hπ, Real.cos_pi, Real.sin_pi]
  push_cast
  ring

/-- [REAL] A cópia de sinal invertido a meio período é um excesso em fase: com `ω_R·τ = π`, o modo
    mais a cópia `−a` atrasada de `τ` é o modo de amplitude `C₀·(1 + a·e^{γτ})`. -/
theorem a_copia_invertida_a_meio_periodo_e_excesso_em_fase (C₀ : ℂ) (ωR γ a t τ : ℝ)
    (hπ : ωR * τ = Real.pi) :
    modo C₀ (frequencia ωR γ) t + ((-a : ℝ) : ℂ) * modo C₀ (frequencia ωR γ) (t - τ)
      = modo (C₀ * (1 + ((a * Real.exp (γ * τ) : ℝ) : ℂ))) (frequencia ωR γ) t := by
  rw [o_eco_do_modo_e_o_modo, o_avanco_a_meio_periodo ωR γ τ hπ]
  push_cast
  ring_nf

/-- [REAL] Sem atraso, a cópia de sinal invertido é um déficit em fase: amplitude `C₀·(1 − a)`. -/
theorem a_copia_invertida_sem_atraso_e_deficit_em_fase (C₀ ω : ℂ) (a t : ℝ) :
    modo C₀ ω t + ((-a : ℝ) : ℂ) * modo C₀ ω (t - 0)
      = modo (C₀ * (1 - (a : ℂ))) ω t := by
  rw [o_eco_do_modo_e_o_modo]
  simp only [Complex.ofReal_zero, mul_zero, Complex.exp_zero, mul_one]
  push_cast
  ring_nf

/-- [REAL] O excesso da cópia invertida a meio período é positivo para `a > 0`. -/
theorem o_excesso_a_meio_periodo_e_positivo (γ a τ : ℝ) (ha : 0 < a) :
    0 < a * Real.exp (γ * τ) :=
  mul_pos ha (Real.exp_pos _)

/-- [REAL] O fator do avanço de `τ` na frequência complexa `ω_R − iγ`:
    `e^{iωτ} = e^{γτ}·(cos(ω_R τ) + i·sen(ω_R τ))`. -/
theorem o_fator_do_avanco (ωR γ τ : ℝ) :
    Complex.exp (Complex.I * frequencia ωR γ * (τ : ℂ))
      = ((Real.exp (γ * τ) : ℝ) : ℂ)
          * (((Real.cos (ωR * τ) : ℝ) : ℂ) + Complex.I * ((Real.sin (ωR * τ) : ℝ) : ℂ)) := by
  have h : Complex.I * frequencia ωR γ * (τ : ℂ)
      = ((γ * τ : ℝ) : ℂ) + ((ωR * τ : ℝ) : ℂ) * Complex.I := by
    unfold frequencia
    push_cast
    linear_combination (-((γ : ℂ) * (τ : ℂ))) * Complex.I_sq
  rw [h, Complex.exp_add, Complex.exp_mul_I, ← Complex.ofReal_exp, ← Complex.ofReal_cos,
    ← Complex.ofReal_sin]
  push_cast
  ring

/-- [REAL] O fator da amplitude do modo somado à cópia de coeficiente real `−a` atrasada de `τ`,
    `1 − a·e^{iωτ}`: parte real `1 − a·e^{γτ}·cos(ω_R τ)`, parte imaginária `−a·e^{γτ}·sen(ω_R τ)`. -/
theorem o_fator_da_copia_espelhada (ωR γ a τ : ℝ) :
    (1 + ((-a : ℝ) : ℂ) * Complex.exp (Complex.I * frequencia ωR γ * (τ : ℂ))).re
        = 1 - a * Real.exp (γ * τ) * Real.cos (ωR * τ) ∧
    (1 + ((-a : ℝ) : ℂ) * Complex.exp (Complex.I * frequencia ωR γ * (τ : ℂ))).im
        = -(a * Real.exp (γ * τ) * Real.sin (ωR * τ)) := by
  rw [o_fator_do_avanco]
  constructor
  · simp only [Complex.add_re, Complex.add_im, Complex.mul_re, Complex.mul_im, Complex.one_re,
      Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im]
    ring
  · simp only [Complex.add_re, Complex.add_im, Complex.mul_re, Complex.mul_im,
      Complex.one_im, Complex.ofReal_re, Complex.ofReal_im, Complex.I_re, Complex.I_im]
    ring

/-- [REAL] Com `a > 0`, o fator `1 − a·e^{iωτ}` é real e maior que 1 se e só se `cos(ω_R τ) = −1`:
    a cópia de sinal invertido é excesso puro em fase exatamente nos atrasos de meio período ímpar.
    Leitura [ONTO]: ficar em fase com o modo é o retorno espelhado ocupar o posto. -/
theorem a_copia_espelhada_so_fica_em_fase_a_meio_periodo (ωR γ a τ : ℝ) (ha : 0 < a) :
    ((1 + ((-a : ℝ) : ℂ) * Complex.exp (Complex.I * frequencia ωR γ * (τ : ℂ))).im = 0 ∧
      1 < (1 + ((-a : ℝ) : ℂ) * Complex.exp (Complex.I * frequencia ωR γ * (τ : ℂ))).re)
      ↔ Real.cos (ωR * τ) = -1 := by
  obtain ⟨hre, him⟩ := o_fator_da_copia_espelhada ωR γ a τ
  rw [hre, him]
  have hpos : 0 < a * Real.exp (γ * τ) := mul_pos ha (Real.exp_pos _)
  constructor
  · rintro ⟨h2, h1⟩
    have hs : Real.sin (ωR * τ) = 0 := by
      have h3 : a * Real.exp (γ * τ) * Real.sin (ωR * τ) = 0 := by linarith
      rcases mul_eq_zero.mp h3 with h | h
      · exact absurd h (ne_of_gt hpos)
      · exact h
    have hc : Real.cos (ωR * τ) < 0 := by
      by_contra hcon
      push Not at hcon
      have h4 : 0 ≤ a * Real.exp (γ * τ) * Real.cos (ωR * τ) := mul_nonneg hpos.le hcon
      linarith
    have h5 := Real.sin_sq_add_cos_sq (ωR * τ)
    rw [hs] at h5
    have h6 : (Real.cos (ωR * τ) + 1) * (Real.cos (ωR * τ) - 1) = 0 := by linear_combination h5
    rcases mul_eq_zero.mp h6 with h | h
    · linarith
    · linarith
  · intro h
    have h5 := Real.sin_sq_add_cos_sq (ωR * τ)
    rw [h] at h5
    have h6 : Real.sin (ωR * τ) * Real.sin (ωR * τ) = 0 := by linear_combination h5
    have hs : Real.sin (ωR * τ) = 0 := mul_self_eq_zero.mp h6
    refine ⟨?_, ?_⟩
    · rw [hs]; ring
    · rw [h]; nlinarith [hpos]

/-- [REAL] O primeiro atraso em fase é meio período: `ω_R τ = π ⟹ cos(ω_R τ) = −1`, e para
    `0 < ω_R τ < π` vale `cos(ω_R τ) ≠ −1`. -/
theorem o_primeiro_atraso_em_fase_e_meio_periodo (ωR τ : ℝ) :
    (ωR * τ = Real.pi → Real.cos (ωR * τ) = -1) ∧
    (0 < ωR * τ → ωR * τ < Real.pi → Real.cos (ωR * τ) ≠ -1) := by
  refine ⟨fun h => by rw [h, Real.cos_pi], ?_⟩
  intro hx0 hx1 hcos
  have hs : 0 < Real.sin (ωR * τ) := Real.sin_pos_of_pos_of_lt_pi hx0 hx1
  have h5 := Real.sin_sq_add_cos_sq (ωR * τ)
  rw [hcos] at h5
  have h6 : Real.sin (ωR * τ) * Real.sin (ωR * τ) = 0 := by linear_combination h5
  have h7 : 0 < Real.sin (ωR * τ) * Real.sin (ωR * τ) := mul_pos hs hs
  linarith

/-- [REAL] A meio período o expoente do excesso é `γτ = π·γ/ω_R` (com `Q = ω_R/(2γ)`, é `π/(2Q)`). -/
theorem o_expoente_a_meio_periodo {ωR γ τ : ℝ} (hω : ωR ≠ 0) (hπ : ωR * τ = Real.pi) :
    γ * τ = Real.pi * γ / ωR := by
  have hτ : τ = Real.pi / ωR := eq_div_of_mul_eq hω (by rw [mul_comm]; exact hπ)
  rw [hτ]
  ring

/-- [REAL] Com a amplitude do canal de retorno da fronteira, `−√β`, e o atraso de meio período,
    o modo somado à cópia é o modo de amplitude `C₀·(1 + √β·e^{γτ})`. -/
theorem o_eco_da_fronteira_a_meio_periodo {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) (C₀ : ℂ)
    (ωR γ t τ : ℝ) (hπ : ωR * τ = Real.pi) :
    modo C₀ (frequencia ωR γ) t + amplitudeDoEco β * modo C₀ (frequencia ωR γ) (t - τ)
      = modo (C₀ * (1 + ((Real.sqrt β * Real.exp (γ * τ) : ℝ) : ℂ))) (frequencia ωR γ) t := by
  rw [amplitudeDoEco_eq h0 h1, ← Complex.ofReal_neg]
  exact a_copia_invertida_a_meio_periodo_e_excesso_em_fase C₀ ωR γ (Real.sqrt β) t τ hπ

end

end TGLExt.OEcoLidoNoModo
