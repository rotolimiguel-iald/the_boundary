import TGLExt.OPrecoPorTermoDaLuz
import TGLExt.OCalculoDoCalibre

/-!
# A cunha ergódica não tem fluxo periódico

Sobre `OPrecoPorTermoDaLuz`: todo habitante de `ContratoH2`, de `ContratoH3`, de
`ContratoImportH3` ou do certificado de Fock dá uma `CunhaErgodica` (álgebra de von Neumann não
abeliana com vácuo cíclico e separador, KMS a β = 1, fluxo sem autovetor fora do vácuo e sem
operador próprio não escalar). `CunhaErgodica` tem habitante, a cunha da luz física
(`TGLExt.ACunhaErgodicaDaLuz.a_cunha_ergodica_tem_habitante`).

## O que se prova (sem hipótese)

1. ★★★ `todo_vetor_no_vacuo` (teorema geral, só Hilbert e Fourier no círculo): um grupo unitário
   contínuo e PERIÓDICO que fixa `Ω` e não tem autovetor fora de `ℂΩ` vive em `ℂΩ`: os coeficientes de
   Fourier vetoriais `ψ_n = ∫₀ᵀ e_{−n}(s) V(s)ψ` são autovetores (`coef_autovetor`), logo nulos para
   `n ≠ 0`; a série de Fourier de `s ↦ ⟪φ, V(s)ψ⟫` tem um só termo, logo `V(s)ψ = ψ`.
2. ★★★★ `o_fluxo_da_cunha_ergodica_nao_e_periodico`: em toda `CunhaErgodica`, `V(T) ≠ 1` para todo
   `T ≠ 0`; `o_grupo_modular_da_cunha_ergodica_nao_e_periodico`: o mesmo para `Δ^{it}`.
3. ★★★★ `o_calibre_de_cuntz_e_periodico`: `U(2π/ln 2) = 1` (o grupo modular do vácuo de Cuntz,
   `Δ^{it} = U(−t)`, é periódico), e `nenhuma_cunha_ergodica_no_calibre_de_cuntz`: nenhuma cunha
   ergódica se mergulha (injeção linear que entrelaça o fluxo com `U(κs)`, qualquer `κ`) no GNS de
   Cuntz.
4. ★★★★ `a_parede_de_mautner_em_sintese`: todo habitante de `ContratoH2`, de `ContratoH3`, de
   `ContratoImportH3` e todo certificado de Fock dá uma cunha ergódica com
   `FluxoAperiodicoForaDeCuntz`: fluxo e grupo modular sem período, e nenhuma injeção linear que
   entrelace o fluxo com o calibre de Cuntz.

## Parede

Uma álgebra não abeliana com estado fiel de centralizador trivial é fator de tipo III₁ [KNOWN:
Connes, 1973]; o tipo não é tipado [OPEN]. Um modelo de fluxo periódico, como o calibre de Cuntz
(`S(M) = {0} ∪ {2ᵏ}` dada a hipótese do cociclo, `OInvarianteDeConnesDeCuntz`), não realiza uma
cunha ergódica (item 3). `AFronteira` não é tocada: [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false

namespace TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico

open Complex MeasureTheory Set
open scoped InnerProductSpace
open TGLExt.OPrecoPorTermoDaLuz
open TGL.SpecificAQFT TGL.ModularRealization TGLExt.ContratoQGv31 TGLExt.ImportedSQ

/-! ## 1. Caracteres e coeficientes de Fourier vetoriais -/

/-- o caráter `e_n(s) = exp(2πi n s / T)`. -/
noncomputable def car (T : ℝ) (n : ℤ) (s : ℝ) : ℂ :=
  Complex.exp (2 * Real.pi * Complex.I * n * s / T)

theorem car_add (T : ℝ) (n : ℤ) (r s : ℝ) : car T n (r + s) = car T n r * car T n s := by
  unfold car
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem norm_car (T : ℝ) (n : ℤ) (s : ℝ) : ‖car T n s‖ = 1 := by
  unfold car
  have : 2 * Real.pi * Complex.I * n * s / T = ((2 * Real.pi * n * s / T : ℝ) : ℂ) * Complex.I := by
    push_cast
    ring
  rw [this, Complex.norm_exp_ofReal_mul_I]

theorem car_periodo {T : ℝ} (hT : T ≠ 0) (n : ℤ) : car T n T = 1 := by
  unfold car
  have hT' : (T : ℂ) ≠ 0 := by exact_mod_cast hT
  have : 2 * Real.pi * Complex.I * n * T / T = n * (2 * Real.pi * Complex.I) := by
    field_simp
  rw [this, Complex.exp_int_mul_two_pi_mul_I]

theorem car_neg_mul (T : ℝ) (n : ℤ) (r : ℝ) : car T n r * car T (-n) r = 1 := by
  unfold car
  rw [← Complex.exp_add]
  push_cast
  ring_nf
  exact Complex.exp_zero

theorem car_meio {T : ℝ} (hT : T ≠ 0) {n : ℤ} (hn : n ≠ 0) : car T n (T / (2 * n)) = -1 := by
  unfold car
  have hn' : (n : ℂ) ≠ 0 := by exact_mod_cast hn
  have hT' : (T : ℂ) ≠ 0 := by exact_mod_cast hT
  have : 2 * Real.pi * Complex.I * n * ((T / (2 * n) : ℝ) : ℂ) / T = Real.pi * Complex.I := by
    push_cast
    field_simp
  rw [this, Complex.exp_pi_mul_I]

theorem car_continuo (T : ℝ) (n : ℤ) : Continuous (car T n) := by
  unfold car
  fun_prop

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

section Grupo

variable (V : ℝ → (H ≃ₗᵢ[ℂ] H))
  (V_add : ∀ a b : ℝ, V (a + b) = (V b).trans (V a))
  (V_cont : ∀ ψ : H, Continuous (fun s : ℝ => V s ψ))

/-- o coeficiente de Fourier vetorial `ψ_n = ∫₀ᵀ e_{−n}(s) V(s)ψ ds`. -/
noncomputable def coef (T : ℝ) (n : ℤ) (ψ : H) : H :=
  ∫ s in (0 : ℝ)..T, car T (-n) s • V s ψ

include V_add V_cont in
/-- ★ num grupo periódico, `ψ_n` é autovetor: `V(r) ψ_n = e_n(r) ψ_n`. -/
theorem coef_autovetor {T : ℝ} (hT : T ≠ 0) (hper : ∀ ψ, V T ψ = ψ) (n : ℤ) (ψ : H) (r : ℝ) :
    V r (coef V T n ψ) = car T n r • coef V T n ψ := by
  have hc : ∀ φ : H, Continuous (fun s => car T (-n) s • V s φ) :=
    fun φ => (car_continuo T (-n)).smul (V_cont φ)
  let F : ℝ → H := fun u => car T (-n) u • V u ψ
  have hF : Function.Periodic F T := by
    intro u
    simp only [F]
    rw [car_add, car_periodo hT, mul_one, V_add]
    simp [hper]
  unfold coef
  change (V r).toLinearIsometry.toContinuousLinearMap _ = _
  rw [← ContinuousLinearMap.intervalIntegral_comp_comm
    ((V r).toLinearIsometry.toContinuousLinearMap) ((hc ψ).intervalIntegrable _ _)]
  have e : ∀ s, (V r).toLinearIsometry.toContinuousLinearMap (car T (-n) s • V s ψ) =
      car T n r • F (r + s) := by
    intro s
    simp only [F]
    rw [map_smul, smul_smul, car_add, V_add]
    congr 1
    · rw [← mul_assoc, car_neg_mul, one_mul]
  simp_rw [e]
  rw [intervalIntegral.integral_smul, intervalIntegral.integral_comp_add_left F r, add_zero]
  congr 1
  rw [hF.intervalIntegral_add_eq r 0, zero_add]

include V_add V_cont in
/-- ★★ GRUPO PERIÓDICO SEM AUTOVETOR FORA DE Ω: se `V` tem período `T > 0`, fixa `Ω`, e todo autovetor
    (com caráter unimodular) é múltiplo de `Ω`, então TODO vetor é múltiplo de `Ω` (Fourier no círculo). -/
theorem todo_vetor_no_vacuo {T : ℝ} (hT : 0 < T) (hper : ∀ ψ, V T ψ = ψ) (V0 : ∀ ψ, V 0 ψ = ψ)
    (Ω : H) (hΩ : ∀ s, V s Ω = Ω)
    (heig : ∀ (ψ : H) (χ : ℝ → ℂ), (∀ s, ‖χ s‖ = 1) → (∀ s, V s ψ = χ s • ψ) → ψ ∈ (ℂ ∙ Ω))
    (ψ : H) : ψ ∈ (ℂ ∙ Ω) := by
  have hT0 := hT.ne'
  have hzero : ∀ n : ℤ, n ≠ 0 → coef V T n ψ = 0 := by
    intro n hn
    have hmem := heig (coef V T n ψ) (car T n) (norm_car T n)
      (coef_autovetor V V_add V_cont hT0 hper n ψ)
    obtain ⟨c, hc⟩ := Submodule.mem_span_singleton.mp hmem
    have h1 := coef_autovetor V V_add V_cont hT0 hper n ψ (T / (2 * n))
    rw [car_meio hT0 hn, ← hc, map_smul, hΩ, neg_one_smul] at h1
    rw [← hc]
    have h2 : (2 : ℂ) • (c • Ω) = 0 := by rw [two_smul]; nth_rewrite 1 [h1]; exact neg_add_cancel _
    exact (smul_eq_zero.mp h2).resolve_left two_ne_zero
  have hfix : ∀ s, V s ψ = ψ := by
    intro s
    apply ext_inner_left ℂ
    intro φ
    let F : ℝ → ℂ := fun u => ⟪φ, V u ψ⟫_ℂ
    have hFc : Continuous F := continuous_const.inner (V_cont ψ)
    have hFp : Function.Periodic F T := by
      intro u
      simp only [F]
      rw [V_add]
      simp [hper]
    haveI : Fact (0 < T) := ⟨hT⟩
    let f : C(AddCircle T, ℂ) := ⟨AddCircle.liftIco T 0 F,
      AddCircle.liftIco_continuous (by rw [zero_add]; simpa using (hFp 0).symm) hFc.continuousOn⟩
    have hcoef : ∀ n : ℤ, fourierCoeff f n = (1 / T : ℝ) • ⟪φ, coef V T n ψ⟫_ℂ := by
      intro n
      rw [fourierCoeff_eq_intervalIntegral _ n 0, zero_add]
      congr 1
      have e1 : ∫ x in (0 : ℝ)..T, @fourier T (-n) x • f x =
          ∫ x in (0 : ℝ)..T, car T (-n) x • F x := by
        refine intervalIntegral.integral_congr_Ioo_of_le hT.le (fun x hx => ?_)
        have hx' : x ∈ Ico (0 : ℝ) (0 + T) := by rw [zero_add]; exact Ioo_subset_Ico_self hx
        show @fourier T (-n) x • AddCircle.liftIco T 0 F x = _
        rw [AddCircle.liftIco_coe_apply hx', fourier_coe_apply]
        rfl
      rw [e1]
      unfold coef
      have hc : Continuous (fun s => car T (-n) s • V s ψ) := (car_continuo T (-n)).smul (V_cont ψ)
      rw [← innerSL_apply_apply ℂ φ, ← ContinuousLinearMap.intervalIntegral_comp_comm _
        (hc.intervalIntegrable _ _)]
      congr 1
      funext x
      simp only [F, innerSL_apply_apply, inner_smul_right, smul_eq_mul]
    have hcz : ∀ n : ℤ, n ≠ 0 → fourierCoeff f n = 0 := by
      intro n hn
      rw [hcoef n, hzero n hn, inner_zero_right, smul_zero]
    have hconst : ∀ x : AddCircle T, f x = fourierCoeff f 0 := by
      intro x
      have hs : Summable (fourierCoeff f) := by
        apply summable_of_ne_finset_zero (s := {0})
        intro n hn
        exact hcz n (by simpa using hn)
      have h := has_pointwise_sum_fourier_series_of_summable hs x
      have h2 : HasSum (fun i => fourierCoeff f i • fourier i x) (fourierCoeff f 0 • fourier 0 x) :=
        hasSum_single 0 (fun b hb => by rw [hcz b hb, zero_smul])
      rw [h.unique h2, fourier_zero, smul_eq_mul, mul_one]
    have hval : ∀ y ∈ Ico (0 : ℝ) T, F y = fourierCoeff f 0 := by
      intro y hy
      have hy' : y ∈ Ico (0 : ℝ) (0 + T) := by rw [zero_add]; exact hy
      rw [← hconst y]
      show F y = AddCircle.liftIco T 0 F y
      rw [AddCircle.liftIco_coe_apply hy']
    obtain ⟨y, hy, hFy⟩ := hFp.exists_mem_Ico₀ hT s
    have h0 : F 0 = ⟪φ, ψ⟫_ℂ := by simp only [F]; rw [V0]
    show F s = _
    rw [hFy, hval y hy, ← hval 0 ⟨le_refl _, hT⟩, h0]
  exact heig ψ (fun _ => 1) (fun _ => by simp) (fun s => by rw [hfix s, one_smul])

end Grupo


/-! ## 2. A cunha ergódica não é periódica -/

theorem V_menos (C : CunhaErgodica) (T : ℝ) (h : ∀ φ : C.H, C.V T φ = φ) (ψ : C.H) :
    C.V (-T) ψ = ψ := by
  have e : C.V (T + -T) ψ = C.V T (C.V (-T) ψ) := by rw [C.V_add]; rfl
  rw [add_neg_cancel, C.V_zero, h] at e
  exact e.symm

/-- ★★★★ O FLUXO DA CUNHA ERGÓDICA NÃO É PERIÓDICO: `V(T) ≠ 1` para todo `T ≠ 0`. -/
theorem o_fluxo_da_cunha_ergodica_nao_e_periodico (C : CunhaErgodica) :
    ¬ ∃ T : ℝ, T ≠ 0 ∧ ∀ ψ : C.H, C.V T ψ = ψ := by
  rintro ⟨T, hT, hper⟩
  obtain ⟨T', hT', hper'⟩ : ∃ T' : ℝ, 0 < T' ∧ ∀ ψ : C.H, C.V T' ψ = ψ := by
    rcases lt_or_gt_of_ne hT with h | h
    · exact ⟨-T, neg_pos.mpr h, V_menos C T hper⟩
    · exact ⟨T, h, hper⟩
  have hall : ∀ ψ : C.H, ψ ∈ (ℂ ∙ C.Ω) :=
    todo_vetor_no_vacuo C.V C.V_add C.V_continuous hT' hper' (fun ψ => by rw [C.V_zero]; rfl)
      C.Ω C.V_vac C.sem_autovetor
  have htop : (ℂ ∙ C.Ω) = ⊤ := eq_top_iff.mpr (fun ψ _ => hall ψ)
  exact C.infinite (Module.finite_def.mpr (by rw [← htop]; exact Submodule.fg_span_singleton C.Ω))

/-- ★★★★ O GRUPO MODULAR DA CUNHA ERGÓDICA NÃO É PERIÓDICO: `Δ^{it} ≠ 1` para todo `t ≠ 0`. -/
theorem o_grupo_modular_da_cunha_ergodica_nao_e_periodico (C : CunhaErgodica) :
    ¬ ∃ t : ℝ, t ≠ 0 ∧ ∀ ψ : C.H, C.Δ t ψ = ψ := by
  rintro ⟨t, ht, h⟩
  refine o_fluxo_da_cunha_ergodica_nao_e_periodico C ⟨-(2 * Real.pi * t),
    neg_ne_zero.mpr (mul_ne_zero (mul_ne_zero two_ne_zero Real.pi_ne_zero) ht), fun ψ => ?_⟩
  rw [← C.Δ_eq]
  exact h ψ

/-! ## 3. O calibre de Cuntz é periódico -/

section Cuntz

open TGLExt.OGNSDeCuntz TGLExt.OFatorDeCuntz TGLExt.OCalculoDoCalibre

theorem calF_periodo (k : ℤ) : calF (2 * Real.pi / Real.log 2) k = 1 := by
  unfold calF
  have hl : Real.log 2 ≠ 0 := (Real.log_pos one_lt_two).ne'
  have : (((2 * Real.pi / Real.log 2) * (k : ℝ) * Real.log 2 : ℝ) : ℂ) * Complex.I =
      k * (2 * Real.pi * Complex.I) := by
    rw [show (2 * Real.pi / Real.log 2) * (k : ℝ) * Real.log 2 = k * (2 * Real.pi) by
      field_simp]
    push_cast
    ring
  rw [this, Complex.exp_int_mul_two_pi_mul_I]

/-- ★★★ O CALIBRE DE CUNTZ É PERIÓDICO: `U(2π/ln 2) = 1` (em `OTomitaDeCuntz` lê-se
    `Δ^{it} = U_{−t}` para o vácuo; `Δ^{it}` não é definido à parte). -/
theorem o_calibre_de_cuntz_e_periodico : U (2 * Real.pi / Real.log 2) = 1 := by
  rw [U_eq_diag]
  have : calF (2 * Real.pi / Real.log 2) = fun _ => (1 : ℂ) := funext calF_periodo
  rw [this, diag_const, one_smul]

theorem o_calibre_no_zero : U 0 = 1 := by
  rw [U_eq_diag]
  have : calF 0 = fun _ => (1 : ℂ) := by
    funext k
    simp [calF]
  rw [this, diag_const, one_smul]

/-- ★★★★ NENHUMA CUNHA ERGÓDICA CABE NO CALIBRE DE CUNTZ: não há injeção linear `W` do espaço da
    cunha no GNS de Cuntz que entrelace o fluxo com `U(κs)`, para nenhum `κ`. -/
theorem nenhuma_cunha_ergodica_no_calibre_de_cuntz (C : CunhaErgodica) (W : C.H →ₗ[ℂ] HGNS)
    (hW : Function.Injective W) (κ : ℝ) (hint : ∀ (s : ℝ) (ψ : C.H), W (C.V s ψ) = U (κ * s) (W ψ)) :
    False := by
  apply o_fluxo_da_cunha_ergodica_nao_e_periodico C
  by_cases hκ : κ = 0
  · refine ⟨1, one_ne_zero, fun ψ => hW ?_⟩
    rw [hint, hκ, zero_mul, o_calibre_no_zero]
    rfl
  · have hl : Real.log 2 ≠ 0 := (Real.log_pos one_lt_two).ne'
    refine ⟨2 * Real.pi / (κ * Real.log 2),
      div_ne_zero (mul_ne_zero two_ne_zero Real.pi_ne_zero) (mul_ne_zero hκ hl), fun ψ => hW ?_⟩
    rw [hint, show κ * (2 * Real.pi / (κ * Real.log 2)) = 2 * Real.pi / Real.log 2 by field_simp,
      o_calibre_de_cuntz_e_periodico]
    rfl

end Cuntz

/-! ## 4. Síntese -/

/-- [DEF] O fluxo `V` e o grupo modular `Δ` da cunha não têm período, e nenhuma injeção linear do
    espaço da cunha no GNS de Cuntz entrelaça o fluxo com o calibre `U(κs)`. -/
def FluxoAperiodicoForaDeCuntz (C : CunhaErgodica) : Prop :=
  (¬ ∃ T : ℝ, T ≠ 0 ∧ ∀ ψ : C.H, C.V T ψ = ψ) ∧
  (¬ ∃ t : ℝ, t ≠ 0 ∧ ∀ ψ : C.H, C.Δ t ψ = ψ) ∧
  ∀ (W : C.H →ₗ[ℂ] TGLExt.OGNSDeCuntz.HGNS), Function.Injective W → ∀ κ : ℝ,
    ¬ ∀ (s : ℝ) (ψ : C.H), W (C.V s ψ) = TGLExt.OFatorDeCuntz.U (κ * s) (W ψ)

theorem toda_cunha_ergodica_e_aperiodica (C : CunhaErgodica) : FluxoAperiodicoForaDeCuntz C :=
  ⟨o_fluxo_da_cunha_ergodica_nao_e_periodico C, o_grupo_modular_da_cunha_ergodica_nao_e_periodico C,
    fun W hW κ hint => nenhuma_cunha_ergodica_no_calibre_de_cuntz C W hW κ hint⟩

/-- ★★★★ A PAREDE DE MAUTNER EM SÍNTESE: todo habitante de `ContratoH2`, de `ContratoH3`, de
    `ContratoImportH3` e todo certificado de Fock dá uma cunha ergódica com
    `FluxoAperiodicoForaDeCuntz`. -/
theorem a_parede_de_mautner_em_sintese :
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization),
      ContratoH2 W R N → ∃ C : CunhaErgodica, FluxoAperiodicoForaDeCuntz C) ∧
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization)
      (T : StressTensorData W), ContratoH3 W R N T → ∃ C : CunhaErgodica, FluxoAperiodicoForaDeCuntz C) ∧
    (∀ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W) (N : KillingNormalization)
      (T : StressTensorData W) (h2 : ContratoH2 W R N), ContratoImportH3 W R N T h2 →
        ∃ C : CunhaErgodica, FluxoAperiodicoForaDeCuntz C) ∧
    (∀ L : LightOneParticle, FockCertificate L → ∃ C : CunhaErgodica, FluxoAperiodicoForaDeCuntz C) := by
  obtain ⟨h1, h2, h3, h4⟩ := as_tres_bandeiras_pedem_uma_cunha_ergodica
  refine ⟨fun W R N c => ?_, fun W R N T c => ?_, fun W R N T k c => ?_, fun L c => ?_⟩
  · obtain ⟨C⟩ := h1 W R N c
    exact ⟨C, toda_cunha_ergodica_e_aperiodica C⟩
  · obtain ⟨C⟩ := h2 W R N T c
    exact ⟨C, toda_cunha_ergodica_e_aperiodica C⟩
  · obtain ⟨C⟩ := h3 W R N T k c
    exact ⟨C, toda_cunha_ergodica_e_aperiodica C⟩
  · obtain ⟨C⟩ := h4 L c
    exact ⟨C, toda_cunha_ergodica_e_aperiodica C⟩

end TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico
