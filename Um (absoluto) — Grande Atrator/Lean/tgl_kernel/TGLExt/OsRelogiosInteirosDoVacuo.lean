import TGLExt.ATorcaoEACurvaturaEmTodoTipo

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# Os relógios inteiros de um vácuo modular

`VacuoModular N`: uma álgebra de von Neumann `N` com grupo unitário fortemente contínuo que a preserva, vetor `Ω` fixo, cíclico
e separador, e KMS na faixa (o formato do kernel). Daí sai o que
`ATorcaoEACurvaturaEmTodoTipo` pede; a única hipótese a mais é a dimensão infinita, em
`existem_pernas` e no teorema final.

* ★★★ `inteira_de_forte`: analítica vetor a vetor e localmente limitada é analítica em norma.
* ★★★ `suave_inteira`, `suave_aproxima`: a média gaussiana `∫e^{−b(t−z)²}σ_t(x)dt` é inteira em norma e aproxima `x`.
* ★★★★ `suavizado_inteiro`, `inteiros_densos`: os elementos inteiros da álgebra, e os vetores `xΩ` densos.
* ★★★★★ `o_vacuo_e_kms`: o estado do vácuo é KMS na álgebra; `o_vacuo_e_positivo`, `o_vacuo_e_fiel`.
* ★★★★★ `existem_pernas`: em dimensão infinita há pernas independentes em qualquer número.
* ★★★★★ `VacuoModular.o_vacuo_escreve_toda_geometria`: em dimensão infinita, pernas fixas do vácuo
  escrevem toda métrica suave, simétrica e invertível, com torção zero na 1ª ordem e a curvatura de
  Riemann na 2ª.

## Estatuto

Vale em qualquer tipo; a aplicação à cunha de Maxwell do kernel, que cumpre o critério do núcleo
contínuo para o tipo III₁ (`Vinculo.IsTypeIII1`), está em `OVacuoDaCunhaDeMaxwell`. `AFronteira`
não se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.OsRelogiosInteirosDoVacuo

open Filter Topology MeasureTheory
open OCocicloEmTodoTipo OCocicloEmTodoTipo.Fluxo OEstadoPerturbadoPeloRelogio ATorcaoEACurvaturaEmTodoTipo

noncomputable section

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-! ## 1. Analítica vetor a vetor e localmente limitada é analítica em norma -/

theorem inteira_de_forte {f : ℂ → H →L[ℂ] H} (hf : ∀ v, Differentiable ℂ fun z => f z v)
    (hb : ∀ R : ℝ, ∃ C : ℝ, ∀ z : ℂ, ‖z‖ ≤ R → ‖f z‖ ≤ C) : Differentiable ℂ f := by
  intro z0
  obtain ⟨C, hC⟩ := hb (‖z0‖ + 2)
  have hC0 : 0 ≤ C := (norm_nonneg _).trans (hC z0 (by linarith))
  have g0 : ∀ v z, ‖z - z0‖ ≤ 2 → ‖f z v‖ ≤ C * ‖v‖ := fun v z hz =>
    ((f z).le_opNorm v).trans (by
      gcongr
      refine hC z ?_
      calc ‖z‖ = ‖z0 + (z - z0)‖ := by rw [add_sub_cancel]
        _ ≤ ‖z0‖ + 2 := (norm_add_le _ _).trans (by gcongr))
  have g1 : ∀ v z, ‖z - z0‖ ≤ 1 → ‖deriv (fun z => f z v) z‖ ≤ C * ‖v‖ := fun v z hz => by
    have h1 := Complex.norm_deriv_le_of_forall_mem_sphere_norm_le (c := z) (R := 1) (C := C * ‖v‖) one_pos
      (hf v).diffContOnCl (fun w hw => g0 v w (by
        have hw' : ‖w - z‖ = 1 := by simpa [dist_eq_norm] using hw
        calc ‖w - z0‖ = ‖(w - z) + (z - z0)‖ := by rw [sub_add_sub_cancel]
          _ ≤ 2 := (norm_add_le _ _).trans (by linarith)))
    simpa using h1
  have hd : ∀ v, Differentiable ℂ (deriv fun z => f z v) := fun v =>
    differentiableOn_univ.mp ((hf v).differentiableOn.deriv isOpen_univ)
  have g2 : ∀ v z, ‖z - z0‖ ≤ 1 / 2 → ‖deriv (deriv fun z => f z v) z‖ ≤ 2 * C * ‖v‖ := fun v z hz => by
    have h1 := Complex.norm_deriv_le_of_forall_mem_sphere_norm_le (c := z) (R := 1 / 2) (C := C * ‖v‖) (by norm_num)
      (hd v).diffContOnCl (fun w hw => g1 v w (by
        have hw' : ‖w - z‖ = 1 / 2 := by simpa [dist_eq_norm] using hw
        calc ‖w - z0‖ = ‖(w - z) + (z - z0)‖ := by rw [sub_add_sub_cancel]
          _ ≤ 1 := (norm_add_le _ _).trans (by linarith)))
    refine h1.trans (le_of_eq ?_); ring
  have g3 : ∀ v z, ‖z - z0‖ ≤ 1 / 2 →
      ‖deriv (fun z => f z v) z - deriv (fun z => f z v) z0‖ ≤ 2 * C * ‖v‖ * ‖z - z0‖ := fun v z hz =>
    (convex_closedBall z0 (1 / 2)).norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun w _ => ((hd v) w).hasDerivAt.hasDerivWithinAt)
      (fun w hw => g2 v w (by simpa [dist_eq_norm] using hw))
      (Metric.mem_closedBall_self (by norm_num)) (by simpa [dist_eq_norm] using hz)
  let D : H →L[ℂ] H := LinearMap.mkContinuous
    { toFun := fun v => deriv (fun z => f z v) z0
      map_add' := fun v w => by
        have : (fun z => f z (v + w)) = fun z => f z v + f z w := funext fun z => map_add _ _ _
        rw [this]; exact deriv_fun_add ((hf v) z0) ((hf w) z0)
      map_smul' := fun c v => by
        have : (fun z => f z (c • v)) = fun z => c • f z v := funext fun z => map_smul _ _ _
        rw [this]; exact deriv_fun_const_smul c ((hf v) z0) } C fun v => g1 v z0 (by simp)
  have hD : ∀ v, D v = deriv (fun z => f z v) z0 := fun _ => rfl
  have g4 : ∀ z, ‖z - z0‖ ≤ 1 / 2 → ‖f z - f z0 - (z - z0) • D‖ ≤ 2 * C * ‖z - z0‖ * ‖z - z0‖ := by
    intro z hz
    refine ContinuousLinearMap.opNorm_le_bound _ (by positivity) fun v => ?_
    have h1 := (convex_closedBall z0 ‖z - z0‖).norm_image_sub_le_of_norm_hasDerivWithin_le
      (f := fun w => f w v - (w - z0) • D v) (f' := fun w => deriv (fun z => f z v) w - D v)
      (C := 2 * C * ‖v‖ * ‖z - z0‖) (x := z0) (y := z)
      (fun w _ => by
        have h2 := ((hf v) w).hasDerivAt.sub (((hasDerivAt_id w).sub_const z0).smul_const (D v))
        rw [one_smul] at h2
        exact h2.hasDerivWithinAt)
      (fun w hw => by
        have hw' : ‖w - z0‖ ≤ ‖z - z0‖ := by simpa [dist_eq_norm] using hw
        rw [hD]
        exact (g3 v w (hw'.trans hz)).trans (by gcongr))
      (Metric.mem_closedBall_self (norm_nonneg _)) (by simp [dist_eq_norm])
    have e : (f z - f z0 - (z - z0) • D) v = f z v - (z - z0) • D v - (f z0 v - (z0 - z0) • D v) := by
      simp only [_root_.sub_apply, _root_.smul_apply, sub_self, zero_smul, sub_zero]
      abel
    rw [e]
    refine h1.trans (le_of_eq ?_); ring
  have h5 : HasDerivAt f D z0 := by
    rw [hasDerivAt_iff_isLittleO]
    have h6 : (fun z => f z - f z0 - (z - z0) • D) =O[𝓝 z0] fun z => (z - z0) * (z - z0) := by
      refine Asymptotics.IsBigO.of_bound (2 * C) ?_
      filter_upwards [Metric.closedBall_mem_nhds z0 (show (0:ℝ) < 1 / 2 by norm_num)] with z hz
      refine (g4 z (by simpa [dist_eq_norm] using hz)).trans (le_of_eq ?_)
      rw [norm_mul]; ring
    refine h6.trans_isLittleO ?_
    have h7 : (fun z : ℂ => z - z0) =o[𝓝 z0] fun _ => (1:ℂ) := by
      rw [Asymptotics.isLittleO_one_iff]
      have := (continuous_id.sub (continuous_const (y := z0))).tendsto z0
      simpa using this
    have h8 := h7.mul_isBigO (Asymptotics.isBigO_refl (fun z : ℂ => z - z0) (𝓝 z0))
    simpa using h8
  exact h5.differentiableAt

/-! ## 2. A média gaussiana de uma órbita -/

/-- [DEF] O peso gaussiano deslocado `e^{−b(t − z)²}`, inteiro em `z`. -/
def peso (b : ℝ) (z : ℂ) (t : ℝ) : ℂ := Complex.exp (-(b:ℂ) * ((t:ℂ) - z) ^ 2)

theorem peso_continuo (b : ℝ) (z : ℂ) : Continuous (peso b z) := by unfold peso; fun_prop

theorem peso_norma (b : ℝ) (z : ℂ) (t : ℝ) :
    ‖peso b z t‖ = Real.exp (b * z.im ^ 2) * Real.exp (-b * (t - z.re) ^ 2) := by
  unfold peso
  rw [Complex.norm_exp, ← Real.exp_add]
  congr 1
  simp [pow_two]
  ring

variable {b : ℝ}

theorem peso_integravel (hb : 0 < b) (z : ℂ) : Integrable fun t => ‖peso b z t‖ := by
  simp only [peso_norma]
  exact ((integrable_exp_neg_mul_sq hb).comp_sub_right z.re).const_mul _

theorem peso_massa (b : ℝ) (z : ℂ) :
    ∫ t, ‖peso b z t‖ = Real.exp (b * z.im ^ 2) * ∫ t : ℝ, Real.exp (-b * t ^ 2) := by
  simp only [peso_norma]
  rw [integral_const_mul, integral_sub_right_eq_self (fun t : ℝ => Real.exp (-b * t ^ 2)) z.re]

/-- [DEF] Uma ÓRBITA FORTE: contínua vetor a vetor e limitada. -/
structure OrbitaForte (a : ℝ → H →L[ℂ] H) (C : ℝ) : Prop where
  cont : ∀ v, Continuous fun t => a t v
  cota : ∀ t, ‖a t‖ ≤ C

variable {a : ℝ → H →L[ℂ] H} {C : ℝ}

theorem OrbitaForte.cota_vetor (ha : OrbitaForte a C) (t : ℝ) (v : H) : ‖a t v‖ ≤ C * ‖v‖ :=
  ((a t).le_opNorm v).trans (by gcongr; exact ha.cota t)

theorem OrbitaForte.integravel (ha : OrbitaForte a C) (hb : 0 < b) (z : ℂ) (v : H) :
    Integrable fun t => peso b z t • a t v := by
  refine Integrable.mono' ((peso_integravel hb z).mul_const (C * ‖v‖))
    ((peso_continuo b z).smul (ha.cont v)).aestronglyMeasurable (Eventually.of_forall fun t => ?_)
  rw [norm_smul]
  exact mul_le_mul_of_nonneg_left (ha.cota_vetor t v) (norm_nonneg _)

/-- [DEF] A MÉDIA GAUSSIANA `∫ e^{−b(t−z)²} a_t dt`, vetor a vetor. -/
def suave (ha : OrbitaForte a C) (hb : 0 < b) (z : ℂ) : H →L[ℂ] H :=
  LinearMap.mkContinuous
    { toFun := fun v => ∫ t, peso b z t • a t v
      map_add' := fun v w => by
        rw [← integral_add (ha.integravel hb z v) (ha.integravel hb z w)]
        simp only [map_add, smul_add]
      map_smul' := fun c v => by
        rw [RingHom.id_apply, ← integral_smul]
        exact integral_congr_ae (Eventually.of_forall fun t => by simp only [map_smul]; rw [smul_comm]) }
    ((∫ t, ‖peso b z t‖) * C) fun v => by
      show ‖∫ t, peso b z t • a t v‖ ≤ _
      rw [mul_assoc, ← integral_mul_const]
      refine norm_integral_le_of_norm_le ((peso_integravel hb z).mul_const _) (Eventually.of_forall fun t => ?_)
      rw [norm_smul]
      exact mul_le_mul_of_nonneg_left (ha.cota_vetor t v) (norm_nonneg _)

theorem suave_apply (ha : OrbitaForte a C) (hb : 0 < b) (z : ℂ) (v : H) :
    suave ha hb z v = ∫ t, peso b z t • a t v := rfl

theorem suave_cota (ha : OrbitaForte a C) (hb : 0 < b) (z : ℂ) :
    ‖suave ha hb z‖ ≤ (∫ t, ‖peso b z t‖) * C := by
  have hC : 0 ≤ C := (norm_nonneg _).trans (ha.cota 0)
  exact LinearMap.mkContinuous_norm_le _ (mul_nonneg (integral_nonneg fun _ => norm_nonneg _) hC) _

theorem peso_derivada (b : ℝ) (t : ℝ) (z : ℂ) :
    HasDerivAt (fun z => peso b z t) (2 * b * ((t:ℂ) - z) * peso b z t) z := by
  unfold peso
  have h1 : HasDerivAt (fun z : ℂ => (t:ℂ) - z) (-1) z := by simpa using (hasDerivAt_id z).const_sub (t:ℂ)
  have h2 := ((h1.pow 2).const_mul (-(b:ℂ))).cexp
  refine h2.congr_deriv ?_
  simp
  ring

theorem suave_forte (ha : OrbitaForte a C) (hb : 0 < b) (v : H) : Differentiable ℂ fun z => suave ha hb z v := by
  intro z0
  have hC : 0 ≤ C := (norm_nonneg _).trans (ha.cota 0)
  set R := ‖z0‖ + 1 with hR
  have hR0 : 0 ≤ R := by positivity
  let bound : ℝ → ℝ := fun t =>
    2 * b * ((|t| + R) * (Real.exp (2 * b * R ^ 2) * Real.exp (-(b / 2) * t ^ 2))) * (C * ‖v‖)
  have hbound : Integrable bound := by
    have i1 := integrable_exp_neg_mul_sq (half_pos hb)
    have i2 : Integrable fun t : ℝ => |t| * Real.exp (-(b / 2) * t ^ 2) := by
      refine (integrable_mul_exp_neg_mul_sq (half_pos hb)).norm.congr (Eventually.of_forall fun t => ?_)
      simp only [norm_mul, Real.norm_eq_abs, Real.abs_exp]
    have i3 := (((i2.add (i1.const_mul R)).const_mul (Real.exp (2 * b * R ^ 2))).const_mul (2 * b)).mul_const (C * ‖v‖)
    refine i3.congr (Eventually.of_forall fun t => ?_)
    simp only [bound, Pi.add_apply]; ring
  have h := hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (x₀ := z0) (s := Metric.ball z0 1)
    (F := fun z t => peso b z t • a t v) (F' := fun z t => (2 * b * ((t:ℂ) - z) * peso b z t) • a t v)
    (bound := bound) (Metric.ball_mem_nhds z0 one_pos)
    (Eventually.of_forall fun z => ((peso_continuo b z).smul (ha.cont v)).aestronglyMeasurable)
    (ha.integravel hb z0 v)
    (Continuous.aestronglyMeasurable (by
      have := peso_continuo b z0; have := ha.cont v; fun_prop))
    (Eventually.of_forall fun t z hz => ?_) hbound
    (Eventually.of_forall fun t z _ => (peso_derivada b t z).smul_const (a t v))
  · exact h.2.differentiableAt
  · have hz1 : ‖z‖ ≤ R := by
      have h1 : ‖z - z0‖ < 1 := by simpa [dist_eq_norm] using hz
      calc ‖z‖ = ‖z0 + (z - z0)‖ := by rw [add_sub_cancel]
        _ ≤ R := (norm_add_le _ _).trans (by linarith)
    have hre : |z.re| ≤ R := (Complex.abs_re_le_norm z).trans hz1
    have him : |z.im| ≤ R := (Complex.abs_im_le_norm z).trans hz1
    have hre2 : z.re ^ 2 ≤ R ^ 2 := by rw [← sq_abs]; gcongr
    have him2 : z.im ^ 2 ≤ R ^ 2 := by rw [← sq_abs]; gcongr
    have p1 : ‖peso b z t‖ ≤ Real.exp (2 * b * R ^ 2) * Real.exp (-(b / 2) * t ^ 2) := by
      rw [peso_norma, ← Real.exp_add, ← Real.exp_add]
      refine Real.exp_le_exp.mpr ?_
      nlinarith [mul_nonneg hb.le (sq_nonneg (t - 2 * z.re)), mul_le_mul_of_nonneg_left hre2 hb.le,
        mul_le_mul_of_nonneg_left him2 hb.le]
    have p2 : ‖(t:ℂ) - z‖ ≤ |t| + R := (norm_sub_le _ _).trans (by
      rw [Complex.norm_real, Real.norm_eq_abs]; gcongr)
    have p3 : ‖(2 * b : ℂ)‖ = 2 * b := by
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hb]; simp
    rw [norm_smul, norm_mul, norm_mul, p3]
    show _ ≤ 2 * b * ((|t| + R) * (Real.exp (2 * b * R ^ 2) * Real.exp (-(b / 2) * t ^ 2))) * (C * ‖v‖)
    have hv := ha.cota_vetor t v
    have hp : 0 ≤ |t| + R := by positivity
    calc 2 * b * ‖(t:ℂ) - z‖ * ‖peso b z t‖ * ‖a t v‖
        ≤ 2 * b * (|t| + R) * (Real.exp (2 * b * R ^ 2) * Real.exp (-(b / 2) * t ^ 2)) * (C * ‖v‖) := by gcongr
      _ = _ := by ring

/-- ★★★ A MÉDIA GAUSSIANA É INTEIRA EM NORMA. -/
theorem suave_inteira (ha : OrbitaForte a C) (hb : 0 < b) : Differentiable ℂ fun z => suave ha hb z := by
  refine inteira_de_forte (suave_forte ha hb) fun R => ?_
  have hC : 0 ≤ C := (norm_nonneg _).trans (ha.cota 0)
  refine ⟨(Real.exp (b * R ^ 2) * ∫ t : ℝ, Real.exp (-b * t ^ 2)) * C, fun z hz => ?_⟩
  refine (suave_cota ha hb z).trans ?_
  rw [peso_massa]
  have h2 : z.im ^ 2 ≤ R ^ 2 := by rw [← sq_abs]; gcongr; exact (Complex.abs_im_le_norm z).trans hz
  have h3 : 0 ≤ ∫ t : ℝ, Real.exp (-b * t ^ 2) := integral_nonneg fun _ => (Real.exp_pos _).le
  gcongr

/-- ★★★ A MÉDIA APROXIMA: `n·∫ e^{−n²t²} a_t v dt → √π·a₀ v`. -/
theorem suave_aproxima (ha : OrbitaForte a C) (v : H) :
    Tendsto (fun n : ℕ => ((n:ℝ) + 1) • suave ha (b := ((n:ℝ) + 1) ^ 2) (by positivity) 0 v) atTop
      (𝓝 ((∫ t : ℝ, Real.exp (-1 * t ^ 2)) • a 0 v)) := by
  have e : ∀ n : ℕ, ((n:ℝ) + 1) • suave ha (b := ((n:ℝ) + 1) ^ 2) (by positivity) 0 v =
      ∫ s : ℝ, Real.exp (-1 * s ^ 2) • a (((n:ℝ) + 1)⁻¹ * s) v := by
    intro n
    have hn : (0:ℝ) < (n:ℝ) + 1 := by positivity
    have h1 := Measure.integral_comp_mul_left (fun t : ℝ => peso (((n:ℝ) + 1) ^ 2) 0 t • a t v) ((n:ℝ) + 1)⁻¹
    rw [inv_inv, abs_of_pos hn] at h1
    rw [suave_apply, ← h1]
    refine integral_congr_ae (Eventually.of_forall fun s => ?_)
    simp only
    have : peso (((n:ℝ) + 1) ^ 2) 0 (((n:ℝ) + 1)⁻¹ * s) = ((Real.exp (-1 * s ^ 2) : ℝ) : ℂ) := by
      unfold peso
      rw [Complex.ofReal_exp]
      congr 1
      push_cast
      have : ((n:ℂ) + 1) ≠ 0 := by exact_mod_cast hn.ne'
      field_simp
      ring
    rw [this, Complex.coe_smul]
  simp only [e]
  rw [← integral_smul_const]
  refine tendsto_integral_of_dominated_convergence (fun s => Real.exp (-1 * s ^ 2) * (C * ‖v‖)) (fun n => ?_)
    ((integrable_exp_neg_mul_sq one_pos).mul_const _) (fun n => Eventually.of_forall fun s => ?_)
    (Eventually.of_forall fun s => ?_)
  · refine Continuous.aestronglyMeasurable ?_
    have := (ha.cont v).comp (continuous_const_mul ((n:ℝ) + 1)⁻¹)
    exact (by fun_prop : Continuous fun s : ℝ => Real.exp (-1 * s ^ 2)).smul this
  · rw [norm_smul, Real.norm_eq_abs, Real.abs_exp]
    exact mul_le_mul_of_nonneg_left (ha.cota_vetor _ v) (Real.exp_pos _).le
  · have h1 : Tendsto (fun n : ℕ => ((n:ℝ) + 1)⁻¹ * s) atTop (𝓝 0) := by
      have := (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ)).mul_const s
      simpa using this
    exact (((ha.cont v).tendsto 0).comp h1).const_smul _

/-! ## 3. O vácuo de uma álgebra de von Neumann e o seu fluxo -/

/-- [DEF] UM VÁCUO MODULAR de `N`: grupo unitário fortemente contínuo que preserva `N` e fixa `Ω`, com `Ω` unitário, cíclico
e separador, e a condição KMS (temperatura inversa 1) na faixa, no formato do kernel (`KMSBody` com `α_t = U(−t)`). -/
structure VacuoModular (N : VonNeumannAlgebra H) where
  U : ℝ → H ≃ₗᵢ[ℂ] H
  soma : ∀ s t v, U (s + t) v = U s (U t v)
  forte : ∀ v, Continuous fun t => U t v
  preserva : ∀ t, ∀ x ∈ N, ((U t).toContinuousLinearEquiv : H →L[ℂ] H) * x *
    ((U (-t)).toContinuousLinearEquiv : H →L[ℂ] H) ∈ N
  Ω : H
  fixo : ∀ t, U t Ω = Ω
  um : ‖Ω‖ = 1
  ciclico : Dense {v : H | ∃ x ∈ N, x Ω = v}
  separador : ∀ x ∈ N, x Ω = 0 → x = 0
  kms : ∀ x ∈ N, ∀ y ∈ N, ∃ G : ℂ → ℂ, DiffContOnCl ℂ G {z | 0 < z.im ∧ z.im < 1} ∧
    (∃ C : ℝ, ∀ z : ℂ, 0 ≤ z.im → z.im ≤ 1 → ‖G z‖ ≤ C) ∧
    (∀ t : ℝ, G t = inner ℂ ((star x) Ω) (U (-t) (y Ω))) ∧
    (∀ t : ℝ, G (t + Complex.I) = inner ℂ ((star y) Ω) (U t (x Ω)))

instance (N : VonNeumannAlgebra H) : IsClosed (N.toStarSubalgebra : Set (H →L[ℂ] H)) := by
  rw [VonNeumannAlgebra.coe_toStarSubalgebra, ← N.centralizer_centralizer]
  exact Set.isClosed_centralizer _

namespace VacuoModular

variable {N : VonNeumannAlgebra H} (V : VacuoModular N)

theorem U_zero (v : H) : V.U 0 v = v := by
  have h := V.soma 0 0 v
  rw [add_zero] at h
  exact ((V.U 0).injective h).symm

theorem U_neg (t : ℝ) (v : H) : V.U t (V.U (-t) v) = v := by
  rw [← V.soma, add_neg_cancel, V.U_zero]

theorem U_neg' (t : ℝ) (v : H) : V.U (-t) (V.U t v) = v := by
  rw [← V.soma, neg_add_cancel, V.U_zero]

/-- [DEF] `σ_t(x) = U_t x U_{−t}` nos operadores. -/
def ad (t : ℝ) (x : H →L[ℂ] H) : H →L[ℂ] H :=
  ((V.U t).toContinuousLinearEquiv : H →L[ℂ] H) * x * ((V.U (-t)).toContinuousLinearEquiv : H →L[ℂ] H)

@[simp] theorem ad_apply (t : ℝ) (x : H →L[ℂ] H) (v : H) : V.ad t x v = V.U t (x (V.U (-t) v)) := rfl

theorem ad_soma (s t : ℝ) (x : H →L[ℂ] H) : V.ad (s + t) x = V.ad s (V.ad t x) := by
  ext v
  rw [ad_apply, ad_apply, ad_apply, V.soma, neg_add_rev, V.soma]

theorem ad_zero (x : H →L[ℂ] H) : V.ad 0 x = x := by
  ext v; rw [ad_apply, neg_zero, V.U_zero, V.U_zero]

theorem ad_mul (t : ℝ) (x y : H →L[ℂ] H) : V.ad t (x * y) = V.ad t x * V.ad t y := by
  ext v
  show V.U t (x (y (V.U (-t) v))) = V.U t (x (V.U (-t) (V.U t (y (V.U (-t) v)))))
  rw [V.U_neg']

theorem U_inner (t : ℝ) (v w : H) : inner ℂ (V.U t v) w = inner ℂ v (V.U (-t) w) := by
  rw [← (V.U (-t)).inner_map_map, V.U_neg']

theorem ad_star (t : ℝ) (x : H →L[ℂ] H) : V.ad t (star x) = star (V.ad t x) := by
  rw [ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.star_eq_adjoint]
  refine (ContinuousLinearMap.eq_adjoint_iff _ _).mpr fun v w => ?_
  rw [ad_apply, ad_apply, V.U_inner, ContinuousLinearMap.adjoint_inner_left]
  have h := V.U_inner (-t) v (x (V.U (-t) w))
  rw [neg_neg] at h
  exact h

/-- [DEF] A álgebra do vácuo como C*-álgebra. -/
abbrev Alg (_ : VacuoModular N) : Type _ := N.toStarSubalgebra

/-- [DEF] O FLUXO MODULAR do vácuo na álgebra. -/
def fluxo : Fluxo V.Alg where
  σ t :=
    { toFun := fun x => ⟨V.ad t x, V.preserva t x x.2⟩
      invFun := fun x => ⟨V.ad (-t) x, V.preserva (-t) x x.2⟩
      left_inv := fun x => Subtype.ext (by
        show V.ad (-t) (V.ad t x) = x
        rw [← V.ad_soma, neg_add_cancel, V.ad_zero])
      right_inv := fun x => Subtype.ext (by
        show V.ad t (V.ad (-t) x) = x
        rw [← V.ad_soma, add_neg_cancel, V.ad_zero])
      map_mul' := fun x y => Subtype.ext (V.ad_mul t x y)
      map_add' := fun x y => Subtype.ext (by
        ext v
        show V.U t (((x : H →L[ℂ] H) + y) (V.U (-t) v)) = V.U t _ + V.U t _
        rw [_root_.add_apply, map_add]; rfl)
      map_smul' := fun c x => Subtype.ext (by
        ext v
        show V.U t ((c • (x : H →L[ℂ] H)) (V.U (-t) v)) = c • V.U t _
        rw [_root_.smul_apply, map_smul]; rfl)
      map_star' := fun x => Subtype.ext (V.ad_star t x) }
  soma s t x := Subtype.ext (V.ad_soma s t x)

@[simp] theorem fluxo_coe (t : ℝ) (x : V.Alg) : ((V.fluxo.σ t x : V.Alg) : H →L[ℂ] H) = V.ad t x := rfl

/-- [DEF] O ESTADO DO VÁCUO: `ω(x) = ⟪Ω, xΩ⟫`. -/
def vac : V.Alg →L[ℂ] ℂ :=
  ((innerSL ℂ V.Ω).comp (ContinuousLinearMap.apply ℂ H V.Ω)).comp N.toStarSubalgebra.toSubmodule.subtypeL

@[simp] theorem vac_apply (x : V.Alg) : V.vac x = inner ℂ V.Ω ((x : H →L[ℂ] H) V.Ω) := rfl

/-! ## 4. Os elementos inteiros são muitos -/

theorem orbitaForte (x : H →L[ℂ] H) : OrbitaForte (fun t => V.ad t x) ‖x‖ where
  cont v := by
    have h1 : Continuous fun t : ℝ => x (V.U (-t) v) := x.continuous.comp ((V.forte v).comp continuous_neg)
    refine continuous_iff_continuousAt.mpr fun t0 => ?_
    have h2 : Tendsto (fun t => V.U t (x (V.U (-t) v)) - V.U t (x (V.U (-t0) v))) (𝓝 t0) (𝓝 0) := by
      rw [tendsto_zero_iff_norm_tendsto_zero]
      have h3 := ((h1.tendsto t0).sub_const (x (V.U (-t0) v))).norm
      rw [sub_self, norm_zero] at h3
      refine h3.congr fun t => ?_
      rw [← map_sub (V.U t), LinearIsometryEquiv.norm_map]
    have h4 := h2.add ((V.forte (x (V.U (-t0) v))).tendsto t0)
    simpa [ContinuousAt] using h4
  cota t := by
    refine ContinuousLinearMap.opNorm_le_bound _ (norm_nonneg _) fun v => ?_
    rw [ad_apply, LinearIsometryEquiv.norm_map]
    exact (x.le_opNorm _).trans (by rw [LinearIsometryEquiv.norm_map])

variable {b : ℝ}

theorem suave_mem (hb : 0 < b) (z : ℂ) {x : H →L[ℂ] H} (hx : x ∈ N) : suave (V.orbitaForte x) hb z ∈ N := by
  have key : ∀ w, w ∈ N.commutant.commutant → w ∈ N := by rw [N.commutant_commutant]; exact fun _ h => h
  refine key _ (VonNeumannAlgebra.mem_commutant_iff.mpr fun y hy => ?_)
  have hy' := VonNeumannAlgebra.mem_commutant_iff.mp hy
  ext v
  show y (∫ t, peso b z t • V.ad t x v) = ∫ t, peso b z t • V.ad t x (y v)
  rw [← ContinuousLinearMap.integral_comp_comm y ((V.orbitaForte x).integravel hb z v)]
  refine integral_congr_ae (Eventually.of_forall fun t => ?_)
  have h1 := congrArg (fun q : H →L[ℂ] H => q v) (hy' _ (V.preserva t x hx))
  simp only [map_smul]
  exact congrArg _ h1.symm

theorem suave_covariante (hb : 0 < b) (r : ℝ) (x : H →L[ℂ] H) :
    V.ad r (suave (V.orbitaForte x) hb 0) = suave (V.orbitaForte x) hb r := by
  ext v
  rw [ad_apply, suave_apply, suave_apply]
  have h1 := ((V.U r).toContinuousLinearEquiv : H →L[ℂ] H).integral_comp_comm
    ((V.orbitaForte x).integravel hb 0 (V.U (-r) v))
  refine h1.symm.trans ?_
  rw [← integral_add_right_eq_self (fun t => peso b r t • V.ad t x v) r]
  refine integral_congr_ae (Eventually.of_forall fun t => ?_)
  show V.U r (peso b 0 t • V.ad t x (V.U (-r) v)) = peso b r (t + r) • V.ad (t + r) x v
  rw [map_smul, add_comm t r, V.ad_soma, ad_apply V r]
  congr 1
  unfold peso
  congr 3
  push_cast; ring

/-- Uma função inteira de operadores com valores em `N` é inteira na álgebra. -/
theorem inteira_na_algebra (V : VacuoModular N) {f : ℂ → H →L[ℂ] H} (hf : Differentiable ℂ f) (hN : ∀ z, f z ∈ N) :
    Differentiable ℂ fun z => (⟨f z, hN z⟩ : V.Alg) := by
  intro z
  have h := (hf z).hasDerivAt
  have hd : deriv f z ∈ N := by
    have hc : IsClosed (N.toStarSubalgebra : Set (H →L[ℂ] H)) := inferInstance
    refine hc.mem_of_tendsto h.tendsto_slope_zero (Eventually.of_forall fun t => ?_)
    exact N.toStarSubalgebra.smul_mem (sub_mem (hN _) (hN _)) _
  have h2 : HasDerivAt (fun z => (⟨f z, hN z⟩ : V.Alg)) ⟨deriv f z, hd⟩ z := by
    rw [hasDerivAt_iff_isLittleO] at h ⊢
    exact Asymptotics.IsLittleO.of_norm_left (h.norm_left)
  exact h2.differentiableAt

/-- [DEF] O elemento suavizado. -/
def suavizado (hb : 0 < b) (x : V.Alg) : V.Alg := ⟨suave (V.orbitaForte x) hb 0, V.suave_mem hb 0 x.2⟩

/-- ★★★★ O ELEMENTO SUAVIZADO É INTEIRO para o fluxo do vácuo. -/
theorem suavizado_inteiro (hb : 0 < b) (x : V.Alg) : V.fluxo.Inteiro (V.suavizado hb x) :=
  ⟨fun z => ⟨suave (V.orbitaForte x) hb z, V.suave_mem hb z x.2⟩,
    V.inteira_na_algebra (suave_inteira (V.orbitaForte x) hb) fun z => V.suave_mem hb z x.2,
    fun t => Subtype.ext (V.suave_covariante hb t x).symm⟩

/-- ★★★★ OS VETORES `xΩ` COM `x` INTEIRO SÃO DENSOS. -/
theorem inteiros_densos : Dense {v : H | ∃ x : V.Alg, V.fluxo.Inteiro x ∧ (x : H →L[ℂ] H) V.Ω = v} := by
  refine dense_iff_closure_eq.mpr (Set.eq_univ_of_univ_subset ?_)
  rw [← V.ciclico.closure_eq]
  refine closure_minimal ?_ isClosed_closure
  rintro v ⟨x, hx, rfl⟩
  have h := suave_aproxima (V.orbitaForte x) V.Ω
  simp only [V.ad_zero] at h
  set c : ℝ := ∫ t : ℝ, Real.exp (-1 * t ^ 2) with hc
  have hc0 : c ≠ 0 := by
    rw [hc, integral_gaussian]
    exact (Real.sqrt_pos.mpr (by positivity)).ne'
  have h2 := h.const_smul c⁻¹
  rw [smul_smul, inv_mul_cancel₀ hc0, one_smul] at h2
  refine mem_closure_of_tendsto h2 (Eventually.of_forall fun n => ?_)
  have hn : (0:ℝ) < ((n:ℝ) + 1) ^ 2 := by positivity
  have hi := V.suavizado_inteiro hn ⟨x, hx⟩
  refine ⟨((c⁻¹ * ((n:ℝ) + 1) : ℝ) : ℂ) • V.suavizado hn ⟨x, hx⟩, (hi.orbita.smul _).inteiro, ?_⟩
  show ((c⁻¹ * ((n:ℝ) + 1) : ℝ) : ℂ) • (suave (V.orbitaForte x) hn 0) V.Ω = _
  rw [Complex.coe_smul, mul_smul]

/-! ## 5. A condição KMS na álgebra -/

/-- A órbita de um elemento inteiro é limitada na faixa. -/
theorem limitada_na_faixa {x : V.Alg} (hx : V.fluxo.Inteiro x) :
    ∃ C : ℝ, ∀ z : ℂ, |z.im| ≤ 1 → ‖V.fluxo.em x z‖ ≤ C := by
  have o := hx.orbita
  obtain ⟨C, hC⟩ := (isCompact_Icc (a := (-1:ℝ)) (b := 1)).exists_bound_of_continuousOn
    (f := fun s : ℝ => V.fluxo.em x (s * Complex.I)) (o.1.continuous.comp (by fun_prop)).continuousOn
  refine ⟨C, fun z hz => ?_⟩
  have e2 : V.fluxo.em x z = V.fluxo.σ z.re (V.fluxo.em x (z.im * Complex.I)) := by
    have h1 : V.fluxo.em x (z.im * Complex.I + z.re) = V.fluxo.σ z.re (V.fluxo.em x (z.im * Complex.I)) :=
      (o.desloca _).2 z.re
    rw [← h1, add_comm, Complex.re_add_im]
  rw [e2, V.fluxo.norma]
  exact hC _ (abs_le.mp hz)

/-- Uma função holomorfa e limitada na faixa, nula no bordo real, é nula no outro bordo. -/
theorem nula_no_bordo {f : ℂ → ℂ} (hd : DiffContOnCl ℂ f {z | 0 < z.im ∧ z.im < 1})
    (hb : ∃ C : ℝ, ∀ z : ℂ, 0 ≤ z.im → z.im ≤ 1 → ‖f z‖ ≤ C) (h0 : ∀ t : ℝ, f t = 0) : f Complex.I = 0 := by
  open Complex Complex.HadamardThreeLines in
  obtain ⟨C, hC⟩ := hb
  have hdg : DiffContOnCl ℂ (fun w => f (I * w)) (verticalStrip 0 1) := by
    refine hd.comp (differentiable_id.const_mul I).diffContOnCl fun w hw => ?_
    simpa [verticalStrip] using hw
  have hbg : BddAbove ((norm ∘ fun w => f (I * w)) '' verticalClosedStrip 0 1) := by
    refine ⟨C, ?_⟩
    rintro _ ⟨w, hw, rfl⟩
    have hw' : 0 ≤ w.re ∧ w.re ≤ 1 := by simpa [verticalClosedStrip] using hw
    exact hC _ (by simpa using hw'.1) (by simpa using hw'.2)
  have h1 : ∀ s : ℝ, s ∈ Set.Ioo (0:ℝ) 1 → f (I * s) = 0 := by
    intro s hs
    have h2 := norm_le_interp_of_mem_verticalClosedStrip' (f := fun w => f (I * w)) (z := (s:ℂ)) (a := 0) (b := C)
      one_pos (by simp [verticalClosedStrip, hs.1.le, hs.2.le]) hdg hbg
      (fun z hz => by
        have hz' : z.re = 0 := by simpa using hz
        have : I * z = ((-z.im : ℝ) : ℂ) := by
          apply Complex.ext <;> simp [hz']
        show ‖f (I * z)‖ ≤ 0
        rw [this, h0, norm_zero])
      (fun z hz => by
        have hz' : z.re = 1 := by simpa using hz
        exact hC _ (by simp [hz']) (by simp [hz']))
    simp only [Complex.ofReal_re, sub_zero, div_one] at h2
    rw [Real.zero_rpow (by linarith [hs.2]), zero_mul] at h2
    exact norm_le_zero_iff.mp h2
  have hcl : ∀ s ∈ Set.Icc (0:ℝ) 1, I * (s:ℂ) ∈ closure {z : ℂ | 0 < z.im ∧ z.im < 1} := by
    have hm : Set.MapsTo (fun s : ℝ => I * (s:ℂ)) (Set.Ioo 0 1) {z : ℂ | 0 < z.im ∧ z.im < 1} := fun s hs => by
      simpa using hs
    have := hm.closure (by fun_prop)
    rwa [closure_Ioo (zero_ne_one)] at this
  have hcont : ContinuousOn (fun s : ℝ => f (I * s)) (Set.Icc 0 1) :=
    hd.continuousOn.comp (by fun_prop) hcl
  have ht := (hcont 1 (Set.right_mem_Icc.mpr zero_le_one)).mono_left (nhdsWithin_mono (1:ℝ) Set.Ioo_subset_Icc_self)
  have hne : (𝓝[Set.Ioo (0:ℝ) 1] 1).NeBot := by
    rw [nhdsWithin_Ioo_eq_nhdsLT zero_lt_one]; infer_instance
  have h3 : Tendsto (fun s : ℝ => f (I * s)) (𝓝[Set.Ioo (0:ℝ) 1] 1) (𝓝 0) :=
    tendsto_const_nhds.congr' (eventually_nhdsWithin_of_forall fun s hs => (h1 s hs).symm)
  have h4 := tendsto_nhds_unique ht h3
  simpa using h4

/-- ★★★★★ O ESTADO DO VÁCUO É KMS PARA O SEU FLUXO na álgebra: `ω(x·y) = ω(y·σ_{−i}(x))` para todo `x` inteiro. -/
theorem o_vacuo_e_kms : KMS V.fluxo V.vac := by
  intro x y hx
  obtain ⟨G, hG, ⟨C, hC⟩, h0, h1⟩ := V.kms y y.2 x x.2
  obtain ⟨C', hC'⟩ := V.limitada_na_faixa hx
  have hF : Differentiable ℂ fun z => V.vac (y * V.fluxo.em x (-z)) :=
    V.vac.differentiable.comp ((hx.derivavel.comp differentiable_neg).const_mul y)
  have h := nula_no_bordo (f := fun z => G z - V.vac (y * V.fluxo.em x (-z))) (hG.sub hF.diffContOnCl)
    ⟨C + ‖V.vac‖ * (‖y‖ * C'), fun z hz0 hz1 => by
      refine (norm_sub_le _ _).trans (add_le_add (hC z hz0 hz1) ((V.vac.le_opNorm _).trans ?_))
      gcongr
      refine (norm_mul_le _ _).trans ?_
      gcongr
      exact hC' _ (by rw [Complex.neg_im, abs_neg, abs_of_nonneg hz0]; exact hz1)⟩
    (fun t => by
      have e : V.fluxo.em x (-(t:ℂ)) = V.fluxo.σ (-t) x := by rw [← Complex.ofReal_neg]; exact hx.real (-t)
      rw [h0, e, vac_apply, sub_eq_zero]
      show _ = inner ℂ V.Ω ((y : H →L[ℂ] H) (V.ad (-t) x V.Ω))
      rw [ad_apply, V.fixo, ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_left])
  have h2 := h1 0
  rw [Complex.ofReal_zero, zero_add, V.U_zero, ContinuousLinearMap.star_eq_adjoint,
    ContinuousLinearMap.adjoint_inner_left] at h2
  simp only [h2] at h
  exact sub_eq_zero.mp h

theorem vac_quadrado (x : V.Alg) : V.vac (star x * x) = ((‖(x : H →L[ℂ] H) V.Ω‖ ^ 2 : ℝ) : ℂ) := by
  show inner ℂ V.Ω ((star (x : H →L[ℂ] H)) ((x : H →L[ℂ] H) V.Ω)) = _
  rw [ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_right, inner_self_eq_norm_sq_to_K]
  norm_cast

theorem o_vacuo_e_positivo : Positivo V.vac := fun x => by
  rw [vac_quadrado]; exact Complex.zero_le_real.mpr (sq_nonneg _)

theorem o_vacuo_e_fiel : Fiel V.vac := fun x h => by
  rw [vac_quadrado] at h
  have h1 : ‖(x : H →L[ℂ] H) V.Ω‖ ^ 2 = 0 := by exact_mod_cast h
  exact Subtype.ext (V.separador x x.2 (norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp h1)))

theorem o_vacuo_e_normalizado : V.vac 1 = 1 := by
  show inner ℂ V.Ω V.Ω = 1
  rw [inner_self_eq_norm_sq_to_K, V.um]; simp

/-! ## 6. Pernas em qualquer número -/

/-- [DEF] O espaço real dos relógios do vácuo: autoadjuntos e inteiros. -/
def relogios : Submodule ℝ V.Alg where
  carrier := {x | Relogio V.fluxo x}
  add_mem' h h' := h.soma h'
  zero_mem' := Relogio.zero
  smul_mem' r _ h := h.escala r

open ComplexStarModule in
/-- ★★★★ O VÁCUO TEM INFINITOS RELÓGIOS INDEPENDENTES quando o espaço tem dimensão infinita. -/
theorem relogios_infinitos (hH : ¬ FiniteDimensional ℂ H) : ¬ Module.Finite ℝ V.relogios := by
  intro hf
  apply hH
  obtain ⟨S, hS⟩ := (Submodule.fg_iff_finiteDimensional _).mpr hf
  let W : Submodule ℂ H := Submodule.span ℂ ((fun x : V.Alg => (x : H →L[ℂ] H) V.Ω) '' (S : Set V.Alg))
  haveI : FiniteDimensional ℂ W := FiniteDimensional.span_of_finite ℂ (S.finite_toSet.image _)
  have h1 : ∀ x : V.Alg, Relogio V.fluxo x → (x : H →L[ℂ] H) V.Ω ∈ W := by
    intro x hx
    have hx' : x ∈ Submodule.span ℝ (S : Set V.Alg) := by rw [hS]; exact hx
    clear hx
    induction hx' using Submodule.span_induction with
    | mem x hx => exact Submodule.subset_span ⟨x, hx, rfl⟩
    | zero => exact W.zero_mem
    | add x y _ _ ihx ihy => exact W.add_mem ihx ihy
    | smul r x _ ih =>
      have := W.smul_mem (r:ℂ) ih
      rwa [Complex.coe_smul] at this
  have h2 : ∀ x : V.Alg, V.fluxo.Inteiro x → (x : H →L[ℂ] H) V.Ω ∈ W := by
    intro x hx
    have o := hx.orbita
    have r1 : Relogio V.fluxo ((ℜ x : selfAdjoint V.Alg) : V.Alg) := ⟨(ℜ x).2, by
      rw [realPart_apply_coe, ← Complex.coe_smul]; exact ((o.add o.star).smul _).inteiro⟩
    have r2 : Relogio V.fluxo ((ℑ x : selfAdjoint V.Alg) : V.Alg) := ⟨(ℑ x).2, by
      rw [imaginaryPart_apply_coe, ← Complex.coe_smul, sub_eq_add_neg, ← neg_one_smul ℂ (star x)]
      exact (((o.add (o.star.smul (-1))).smul _).smul _).inteiro⟩
    have e := realPart_add_I_smul_imaginaryPart x
    rw [← e]
    exact W.add_mem (h1 _ r1) (W.smul_mem Complex.I (h1 _ r2))
  have h3 : (W : Set H) = Set.univ := by
    rw [← W.closed_of_finiteDimensional.closure_eq]
    refine (V.inteiros_densos.mono ?_).closure_eq
    rintro v ⟨x, hx, rfl⟩
    exact h2 x hx
  have h4 : W = ⊤ := SetLike.coe_injective (by rw [h3]; rfl)
  exact Module.Finite.of_surjective W.subtype fun v => ⟨⟨v, by rw [h4]; trivial⟩, rfl⟩

/-- ★★★★★ EXISTEM PERNAS EM QUALQUER NÚMERO: relógios independentes do vácuo, autoadjuntos e inteiros. -/
theorem existem_pernas (hH : ¬ FiniteDimensional ℂ H) (ι : Type) [Fintype ι] : Nonempty (Pernas V.fluxo ι) := by
  haveI : Module.Free ℝ V.relogios := Module.Free.of_divisionRing ℝ V.relogios
  have h1 : ((Fintype.card ι : ℕ) : Cardinal) ≤ Module.rank ℝ V.relogios := by
    have h2 : ¬ Module.rank ℝ V.relogios < Cardinal.aleph0 := fun h =>
      V.relogios_infinitos hH (Module.rank_lt_aleph0_iff.mp h)
    exact (Cardinal.natCast_lt_aleph0.le).trans (not_lt.mp h2)
  obtain ⟨S, hS, hli⟩ := le_rank_iff_exists_linearIndependent_finset.mp h1
  let e : ι ≃ S := Fintype.equivOfCardEq (by rw [Fintype.card_coe, hS])
  refine ⟨⟨fun i => ((e i : V.relogios) : V.Alg), fun i => (e i : V.relogios).2, ?_⟩⟩
  have h3 := (hli.comp e e.injective).map' V.relogios.subtype (Submodule.ker_subtype _)
  exact h3

/-! ## 7. O vácuo de uma álgebra de von Neumann escreve toda geometria -/

open Matrix ChatgptAudit TGLExt.ATetradaEAConexaoDeSpin TGLExt.AConexaoSaiDosEstados
  TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados in
/-- ★★★★★ **TODO VÁCUO MODULAR EM DIMENSÃO INFINITA ESCREVE TODA GEOMETRIA.** Há pernas `L` do vácuo, escolhidas uma vez
só, tais que toda métrica suave `g` de qualquer aberto (de qualquer assinatura) é a de uma família de estados do vácuo
perturbado, a regra de transporte é a dos próprios estados (Levi-Civita), e os cociclos de Connes entre eles têm primeira
ordem nula (torção zero) e segunda ordem igual à curvatura de Riemann de `g`. -/
theorem o_vacuo_escreve_toda_geometria (hH : ¬ FiniteDimensional ℂ H) :
    ∃ L : Pernas V.fluxo Indice, ∀ (U : Set Coordinate4) (_ : IsOpen U) (g G : TensorField4) (_ : SmoothMatrixOn U g)
      (_ : SmoothMatrixOn U G) (_ : ∀ x ∈ U, (g x)ᵀ = g x) (_ : ∀ x ∈ U, G x * g x = 1) (x : Coordinate4) (_ : x ∈ U),
      metrica forma (relogiosDe g) x = g x ∧
      conexaoDosEstados forma (relogiosDe g) G x = leviCivitaField g G x ∧
      (∀ u w t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramoDaFamilia L (relogiosDe g) x u w s t - 1))
        (𝓝[≠] 0) (𝓝 0)) ∧
      ∀ i j v t, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ •
          (cocicloDaVoltaDaFamilia L forma (relogiosDe g) G x (Pi.single i 1) (Pi.single j 1) v s t - 1)) (𝓝[≠] 0)
        (𝓝 (L.leitura (tangente (relogiosDe g) x *ᵥ v)
          (tangente (relogiosDe g) x *ᵥ (coordinateCurvature (leviCivitaField g G) x i j *ᵥ v)) t)) := by
  obtain ⟨L⟩ := V.existem_pernas hH Indice
  exact ⟨L, fun U hU g G hg hG hs hGg x hx =>
    ATorcaoEACurvaturaEmTodoTipo.o_vacuo_escreve_toda_geometria L U hU g G hg hG hs hGg x hx⟩

end VacuoModular

end

end TGLExt.OsRelogiosInteirosDoVacuo
