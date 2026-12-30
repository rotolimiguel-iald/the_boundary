import TGLExt.OCoeficienteDeEinsteinHilbert
import Mathlib.Analysis.SpecialFunctions.ImproperIntegrals
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Analysis.SpecialFunctions.Gamma.BohrMollerup
import Mathlib.Analysis.SpecialFunctions.Gaussian.GaussianIntegral

set_option autoImplicit false

/-!
# Os momentos da ação espectral: a mistura finita de cortes do calor

Em `OCoeficienteDeEinsteinHilbert`, a ação espectral está tipada no corte do calor, f(u) = e^{−u}: a ação no corte Λ
é θ(1/Λ²), e o coeficiente de Λ² é o coeficiente a₂ de t⁻¹ do calor (`o_corte_do_calor_le_os_coeficientes`).
Aqui a função de corte é uma mistura finita de cortes do calor,

  f(u) = Σᵢ cᵢ·e^{−sᵢ·u},  com sᵢ > 0 e cᵢ reais de qualquer sinal,

e a ação no corte Λ é Tr f(D²/Λ²) = Σᵢ cᵢ·θ(sᵢ/Λ²) (`acaoDaMistura`; no triplo finito é a soma de f sobre o espectro
de D²/Λ², `a_acao_da_mistura_no_triplo_finito`).

## O que este módulo prova (sem sorry, sem axiom)

1. ★★ `a_mistura_le_os_momentos`: se θ tem a expansão a₀/t² + a₂/t + O(1) perto de 0⁺, a ação da mistura no corte Λ é
   a₀·f₄·Λ⁴ + a₂·f₂·Λ² + O(1) para Λ grande, com f₂ = Σᵢ cᵢ/sᵢ e f₄ = Σᵢ cᵢ/sᵢ².
2. ★ `o_segundo_momento_e_a_integral` e `o_quarto_momento_e_a_integral`: f₂ = ∫₀^∞ f(u) du e f₄ = ∫₀^∞ u·f(u) du.
   ★★ `a_acao_da_mistura_le_as_integrais_do_corte`: o coeficiente de Λ² (o de Einstein–Hilbert) é a₂ vezes a integral
   da função de corte; o de Λ⁴ (o cosmológico) é a₀ vezes o primeiro momento dela.
3. ★ `o_corte_do_calor_e_a_mistura_de_um_termo`: o corte do calor é a mistura de um termo (c = 1, s = 1), com
   f₂ = f₄ = 1; o item 1 contém `o_corte_do_calor_le_os_coeficientes`.
4. ★★ `no_produto_o_par_conta_quatro_para_toda_mistura`: no produto de uma variedade [hipótese nomeada: a expansão do
   seu calor, Seeley–DeWitt–Gilkey, KNOWN] com o triplo do sinal ou com o triplo do par, a ação da mistura tem
   coeficiente de Λ² igual a (4a₂ − Tr D_F²·a₀)·f₂: o fator quatro do par vale para toda mistura, e o momento f₂
   multiplica o coeficiente inteiro.

## O que fica aberto

* A função de corte geral não está tipada: por exemplo, f de suporte compacto, que não é mistura finita de
  exponenciais; nem a mistura contínua (a transformada de Laplace de uma medida).
* O valor não sai daqui: com c = (4a₂ − Tr D_F²·a₀)·f₂ ≠ 0, `o_valor_nao_sai_do_triplo` dá, para cada valor v do mesmo
  sinal de c, um único corte Λ > 0 com c·Λ² = v. Os momentos mudam o coeficiente; não fixam G.
* Validade no kernel não é creditação; este módulo não muda o gate.
-/

namespace TGLExt.OsMomentosDaAcaoEspectral

open TGLExt.OCoeficienteDeEinsteinHilbert
open MeasureTheory Set

/-! ## 1. A mistura e os seus momentos -/

/-- A ação no corte Λ da mistura f(u) = Σᵢ cᵢ·e^{−sᵢ·u} sobre o calor θ: Tr f(D²/Λ²) = Σᵢ cᵢ·θ(sᵢ/Λ²). -/
noncomputable def acaoDaMistura {m : ℕ} (θ : ℝ → ℝ) (c s : Fin m → ℝ) (Λ : ℝ) : ℝ :=
  ∑ i, c i * θ (s i / Λ ^ 2)

/-- O momento de Λ²: f₂ = Σᵢ cᵢ/sᵢ. -/
noncomputable def momentoDois {m : ℕ} (c s : Fin m → ℝ) : ℝ := ∑ i, c i / s i

/-- O momento de Λ⁴: f₄ = Σᵢ cᵢ/sᵢ². -/
noncomputable def momentoQuatro {m : ℕ} (c s : Fin m → ℝ) : ℝ := ∑ i, c i / s i ^ 2

/-- A função de corte da mistura: f(u) = Σᵢ cᵢ·e^{−sᵢ·u}. -/
noncomputable def corte {m : ℕ} (c s : Fin m → ℝ) (u : ℝ) : ℝ := ∑ i, c i * Real.exp (-(s i * u))

/-- No triplo finito, a ação da mistura é a soma de f sobre o espectro de D²/Λ²: Σₖ f(λₖ²/Λ²) = Σᵢ cᵢ·θ(sᵢ/Λ²). -/
theorem a_acao_da_mistura_no_triplo_finito {N m : ℕ} (ev : Fin N → ℝ) (c s : Fin m → ℝ) (Λ : ℝ) :
    ∑ k, corte c s (ev k ^ 2 / Λ ^ 2) = acaoDaMistura (tracoDoCalor ev) c s Λ := by
  unfold corte acaoDaMistura tracoDoCalor
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl (fun k _ => ?_)
  rw [show s i * (ev k ^ 2 / Λ ^ 2) = s i / Λ ^ 2 * ev k ^ 2 by ring]

/-- ★★ **A MISTURA LÊ OS MOMENTOS.** Se θ tem a expansão (a₀, a₂), a ação da mistura no corte Λ é
a₀·f₄·Λ⁴ + a₂·f₂·Λ² + O(1) para Λ grande. -/
theorem a_mistura_le_os_momentos {θ : ℝ → ℝ} {a0 a2 : ℝ} (h : TemExpansao θ a0 a2) {m : ℕ}
    (c s : Fin m → ℝ) (hs : ∀ i, 0 < s i) :
    ∃ C Λ₀ : ℝ, ∀ Λ, Λ₀ < Λ →
      |acaoDaMistura θ c s Λ - (a0 * momentoQuatro c s * Λ ^ 4 + a2 * momentoDois c s * Λ ^ 2)| ≤ C := by
  obtain ⟨C, δ, hδ, hC⟩ := h
  refine ⟨∑ i, |c i| * C, 1 + (∑ i, s i) / δ, fun Λ hΛ => ?_⟩
  have hS : 0 ≤ ∑ i, s i := Finset.sum_nonneg (fun i _ => (hs i).le)
  have hSδ : 0 ≤ (∑ i, s i) / δ := div_nonneg hS hδ.le
  have hΛ1 : 1 < Λ := by linarith
  have hΛ0 : 0 < Λ := by linarith
  have hΛ2 : 0 < Λ ^ 2 := pow_pos hΛ0 2
  have hsq : Λ ≤ Λ ^ 2 := by nlinarith
  have hΛne : Λ ≠ 0 := hΛ0.ne'
  have key : ∀ i, |c i * θ (s i / Λ ^ 2) - c i * (a0 / s i ^ 2 * Λ ^ 4 + a2 / s i * Λ ^ 2)| ≤ |c i| * C := by
    intro i
    have hsi := hs i
    have hsne : s i ≠ 0 := hsi.ne'
    have ht : 0 < s i / Λ ^ 2 := div_pos hsi hΛ2
    have hsi_le : s i ≤ ∑ j, s j := Finset.single_le_sum (fun j _ => (hs j).le) (Finset.mem_univ i)
    have htδ : s i / Λ ^ 2 < δ := by
      rw [div_lt_iff₀ hΛ2]
      have h1 : (∑ j, s j) / δ < Λ := by linarith
      rw [div_lt_iff₀ hδ] at h1
      nlinarith [mul_le_mul_of_nonneg_left hsq hδ.le]
    have hb := hC _ ht htδ
    have e : a0 / (s i / Λ ^ 2) ^ 2 + a2 / (s i / Λ ^ 2) = a0 / s i ^ 2 * Λ ^ 4 + a2 / s i * Λ ^ 2 := by
      field_simp
    rw [e] at hb
    rw [← mul_sub, abs_mul]
    exact mul_le_mul_of_nonneg_left hb (abs_nonneg _)
  have e1 : a0 * momentoQuatro c s * Λ ^ 4 + a2 * momentoDois c s * Λ ^ 2
      = ∑ i, c i * (a0 / s i ^ 2 * Λ ^ 4 + a2 / s i * Λ ^ 2) := by
    unfold momentoQuatro momentoDois
    rw [Finset.mul_sum, Finset.sum_mul, Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [e1, acaoDaMistura, ← Finset.sum_sub_distrib]
  calc |∑ i, (c i * θ (s i / Λ ^ 2) - c i * (a0 / s i ^ 2 * Λ ^ 4 + a2 / s i * Λ ^ 2))|
      ≤ ∑ i, |c i * θ (s i / Λ ^ 2) - c i * (a0 / s i ^ 2 * Λ ^ 4 + a2 / s i * Λ ^ 2)| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, |c i| * C := Finset.sum_le_sum (fun i _ => key i)

/-! ## 2. Os momentos são as integrais da função de corte -/

/-- Cada termo da mistura é integrável na semirreta. -/
theorem o_termo_e_integravel {s : ℝ} (hs : 0 < s) :
    Integrable (fun u : ℝ => Real.exp (-(s * u))) (volume.restrict (Ioi 0)) := by
  have h := integrableOn_exp_mul_Ioi (a := -s) (by linarith) 0
  simp only [neg_mul] at h
  exact h

/-- ∫₀^∞ e^{−s·u} du = 1/s. -/
theorem a_integral_do_termo {s : ℝ} (hs : 0 < s) : ∫ u in Ioi (0 : ℝ), Real.exp (-(s * u)) = 1 / s := by
  have h := integral_exp_mul_Ioi (a := -s) (by linarith) 0
  simp only [neg_mul, mul_zero, Real.exp_zero] at h
  rw [h, neg_div_neg_eq]

/-- Cada termo da mistura, vezes u, é integrável na semirreta. -/
theorem o_termo_vezes_u_e_integravel {s : ℝ} (hs : 0 < s) :
    Integrable (fun u : ℝ => u * Real.exp (-(s * u))) (volume.restrict (Ioi 0)) := by
  have h := integrableOn_rpow_mul_exp_neg_mul_rpow (p := 1) (s := 1) (b := s) (by norm_num) le_rfl hs
  simp only [Real.rpow_one, neg_mul] at h
  exact h

/-- ∫₀^∞ u·e^{−s·u} du = 1/s². -/
theorem a_integral_do_termo_vezes_u {s : ℝ} (hs : 0 < s) :
    ∫ u in Ioi (0 : ℝ), u * Real.exp (-(s * u)) = 1 / s ^ 2 := by
  have h := Real.integral_rpow_mul_exp_neg_mul_Ioi (a := 2) (r := s) (by norm_num) hs
  rw [Real.Gamma_two, mul_one, Real.rpow_two] at h
  have e : EqOn (fun u : ℝ => u ^ ((2 : ℝ) - 1) * Real.exp (-(s * u))) (fun u => u * Real.exp (-(s * u)))
      (Ioi 0) := by
    intro u _
    norm_num
  rw [setIntegral_congr_fun measurableSet_Ioi e] at h
  rw [h, div_pow, one_pow]

/-- ★ **O SEGUNDO MOMENTO É A INTEGRAL DA FUNÇÃO DE CORTE:** f₂ = ∫₀^∞ f(u) du. -/
theorem o_segundo_momento_e_a_integral {m : ℕ} (c s : Fin m → ℝ) (hs : ∀ i, 0 < s i) :
    ∫ u in Ioi (0 : ℝ), corte c s u = momentoDois c s := by
  unfold corte momentoDois
  rw [integral_finsetSum _ (fun i _ => (o_termo_e_integravel (hs i)).const_mul (c i))]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [integral_const_mul, a_integral_do_termo (hs i)]
  ring

/-- ★ **O QUARTO MOMENTO É O PRIMEIRO MOMENTO DA FUNÇÃO DE CORTE:** f₄ = ∫₀^∞ u·f(u) du. -/
theorem o_quarto_momento_e_a_integral {m : ℕ} (c s : Fin m → ℝ) (hs : ∀ i, 0 < s i) :
    ∫ u in Ioi (0 : ℝ), u * corte c s u = momentoQuatro c s := by
  unfold corte momentoQuatro
  have e : (fun u : ℝ => u * ∑ i, c i * Real.exp (-(s i * u)))
      = fun u => ∑ i, c i * (u * Real.exp (-(s i * u))) := by
    funext u
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl (fun i _ => by ring)
  rw [e, integral_finsetSum _ (fun i _ => (o_termo_vezes_u_e_integravel (hs i)).const_mul (c i))]
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [integral_const_mul, a_integral_do_termo_vezes_u (hs i)]
  ring

/-- ★★ **A AÇÃO DA MISTURA LÊ AS INTEGRAIS DO CORTE.** O coeficiente de Λ² é a₂·∫₀^∞ f; o de Λ⁴ é a₀·∫₀^∞ u·f. -/
theorem a_acao_da_mistura_le_as_integrais_do_corte {θ : ℝ → ℝ} {a0 a2 : ℝ} (h : TemExpansao θ a0 a2) {m : ℕ}
    (c s : Fin m → ℝ) (hs : ∀ i, 0 < s i) :
    ∃ C Λ₀ : ℝ, ∀ Λ, Λ₀ < Λ →
      |acaoDaMistura θ c s Λ - (a0 * (∫ u in Ioi (0 : ℝ), u * corte c s u) * Λ ^ 4
        + a2 * (∫ u in Ioi (0 : ℝ), corte c s u) * Λ ^ 2)| ≤ C := by
  rw [o_segundo_momento_e_a_integral c s hs, o_quarto_momento_e_a_integral c s hs]
  exact a_mistura_le_os_momentos h c s hs

/-! ## 3. O corte do calor e o produto com o par -/

/-- ★ O corte do calor é a mistura de um termo (c = 1, s = 1), com f₂ = f₄ = 1. -/
theorem o_corte_do_calor_e_a_mistura_de_um_termo (θ : ℝ → ℝ) (Λ : ℝ) :
    acaoDaMistura θ ![1] ![1] Λ = θ (1 / Λ ^ 2) ∧ momentoDois ![(1 : ℝ)] ![1] = 1
      ∧ momentoQuatro ![(1 : ℝ)] ![1] = 1 := by
  simp [acaoDaMistura, momentoDois, momentoQuatro]

/-- ★★ **NO PRODUTO, O PAR CONTA QUATRO PARA TODA MISTURA.** Se o calor da variedade tem a expansão (a₀, a₂), a ação
da mistura no produto com o triplo do sinal tem coeficientes (4a₀·f₄, (4a₂ − 8m²a₀)·f₂), e no produto com o triplo do
par, (4a₀·f₄, (4a₂ − 2(h₀ − h₁)²a₀)·f₂). -/
theorem no_produto_o_par_conta_quatro_para_toda_mistura {θM : ℝ → ℝ} {a0 a2 : ℝ} (hM : TemExpansao θM a0 a2)
    (massa : ℝ) (h : Fin 2 → ℝ) {m : ℕ} (c s : Fin m → ℝ) (hs : ∀ i, 0 < s i) :
    (∃ C Λ₀ : ℝ, ∀ Λ, Λ₀ < Λ →
      |acaoDaMistura (fun t => θM t * tracoDoCalor (espectroSinal massa) t) c s Λ
        - (4 * a0 * momentoQuatro c s * Λ ^ 4 + (4 * a2 - 8 * massa ^ 2 * a0) * momentoDois c s * Λ ^ 2)| ≤ C)
    ∧ (∃ C Λ₀ : ℝ, ∀ Λ, Λ₀ < Λ →
      |acaoDaMistura (fun t => θM t * tracoDoCalor (espectroPar h) t) c s Λ
        - (4 * a0 * momentoQuatro c s * Λ ^ 4 + (4 * a2 - 2 * (h 0 - h 1) ^ 2 * a0) * momentoDois c s * Λ ^ 2)| ≤ C) :=
  ⟨a_mistura_le_os_momentos (no_produto_o_par_conta_quatro hM massa h).1 c s hs,
   a_mistura_le_os_momentos (no_produto_o_par_conta_quatro hM massa h).2 c s hs⟩

end TGLExt.OsMomentosDaAcaoEspectral
