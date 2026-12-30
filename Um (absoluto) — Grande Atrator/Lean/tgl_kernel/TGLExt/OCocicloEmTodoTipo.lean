import Mathlib

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# O cociclo de Connes em álgebra de qualquer tipo

Nada aqui usa matriz densidade nem traço: só uma C*-álgebra com unidade e um grupo a um parâmetro
de automorfismos `σ`. Leitura [INPUT]: `σ` é lido como o fluxo modular do vácuo; aqui não há estado,
só o fluxo. Um relógio `κ` é um elemento autoadjunto inteiro para o fluxo, e o cociclo é a solução inteira de
`u′ = −i·u·σ_z(κ)`, `u(0) = 1`.

* ★★ `existe_solucao`, ★★★ `solucao_unica`, `inverso_dos_dois_lados`: a equação `u′ = u·b` com coeficiente inteiro.
* ★★★★ `identidade_de_cociclo`: `u(s + z) = u(s)·σ_s(u(z))`; ★★★ `coc_unitario`, `estrela_do_cociclo`.
* `perturbado` (definição): o fluxo `σ^κ_t = Ad u(t) ∘ σ_t`; ★★★ `orbita_perturbada`.
* ★★★★ `regra_da_cadeia`: `[Dω^{κ+μ}:Dω^κ]·[Dω^κ:Dω] = [Dω^{κ+μ}:Dω]`.
* ★★★★ `o_ponto_de_partida_nao_importa`: `(σ^κ)^μ = σ^{κ+μ}`.

## Estatuto

O relógio é limitado e inteiro (perturbação de Araki [KNOWN: Araki, 1973]); a notação
`[Dω^κ : Dω]` é a do cociclo de Connes [KNOWN: Connes, 1973], lida aqui no cociclo do relógio `κ`.
O cociclo de dois estados quaisquer, com relógio ilimitado, não está aqui. `AFronteira` não se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.OCocicloEmTodoTipo

open Filter Topology Complex

noncomputable section

/-! ## 1. A equação do cociclo: `u′ = u·b`, `u(0) = 1`, com coeficiente inteiro -/

section Equacao

variable {A : Type*} [NormedRing A] [NormedAlgebra ℂ A] [CompleteSpace A]

/-- Toda função inteira tem primitiva inteira nula na origem. -/
theorem primitiva {f : ℂ → A} (hf : Differentiable ℂ f) :
    ∃ g : ℂ → A, g 0 = 0 ∧ ∀ z, HasDerivAt g (f z) z := by
  obtain ⟨g, h0, h⟩ := hf.isExactOn_univ.with_val_at 0 0
  exact ⟨g, h0, fun z => h z (Set.mem_univ z)⟩

/-- [DEF] Os termos da série de Dyson: `D₀ = 1`, `D_{n+1}` a primitiva de `D_n·b`. -/
def termo {b : ℂ → A} (hb : Differentiable ℂ b) : ℕ → {f : ℂ → A // Differentiable ℂ f}
  | 0 => ⟨fun _ => 1, differentiable_const _⟩
  | n + 1 => ⟨(primitiva ((termo hb n).2.mul hb)).choose, fun z =>
      ((primitiva ((termo hb n).2.mul hb)).choose_spec.2 z).differentiableAt⟩

variable {b : ℂ → A} (hb : Differentiable ℂ b)

theorem termo_origem (n : ℕ) : (termo hb (n + 1)).1 0 = 0 :=
  (primitiva ((termo hb n).2.mul hb)).choose_spec.1

theorem termo_derivada (n : ℕ) (z : ℂ) : HasDerivAt (termo hb (n + 1)).1 ((termo hb n).1 z * b z) z :=
  (primitiva ((termo hb n).2.mul hb)).choose_spec.2 z

theorem termo_cota {C : ℝ} {z : ℂ} (h : ∀ r ∈ Set.Icc (0:ℝ) 1, ‖b (r * z)‖ ≤ C) (n : ℕ) :
    ∀ r ∈ Set.Icc (0:ℝ) 1, ‖(termo hb n).1 (r * z)‖ ≤ ‖(1 : A)‖ * ((C * ‖z‖ * r) ^ n / n.factorial) := by
  induction n with
  | zero => intro r _; simp [termo]
  | succ n ih =>
    have hd : ∀ r : ℝ, HasDerivAt (fun r : ℝ => (termo hb (n + 1)).1 (r * z))
        (z • ((termo hb n).1 (r * z) * b (r * z))) r := by
      intro r
      have h1 : HasDerivAt (fun r : ℝ => (r : ℂ) * z) z r := by
        simpa using (Complex.ofRealCLM.hasDerivAt (x := r)).mul_const z
      exact (termo_derivada hb n (r * z)).scomp r h1
    have hB : ∀ r : ℝ, HasDerivAt (fun r : ℝ => ‖(1 : A)‖ * ((C * ‖z‖ * r) ^ (n + 1) / (n + 1).factorial))
        (‖(1 : A)‖ * ((C * ‖z‖ * r) ^ n / n.factorial) * (C * ‖z‖)) r := by
      intro r
      have h1 : HasDerivAt (fun r : ℝ => C * ‖z‖ * r) (C * ‖z‖) r := by
        simpa using (hasDerivAt_id r).const_mul (C * ‖z‖)
      refine (((h1.pow (n + 1)).div_const _).const_mul _).congr_deriv ?_
      rw [Nat.factorial_succ]
      have : (n.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr n.factorial_ne_zero
      push_cast
      field_simp
    intro r hr
    refine image_norm_le_of_norm_deriv_right_le_deriv_boundary (a := 0) (b := 1)
      (fun r _ => (hd r).continuousAt.continuousWithinAt) (fun r _ => (hd r).hasDerivWithinAt) ?_ hB ?_ hr
    · simp [termo_origem]
    · intro r hr
      have hr' : r ∈ Set.Icc (0:ℝ) 1 := ⟨hr.1, hr.2.le⟩
      calc ‖z • ((termo hb n).1 (r * z) * b (r * z))‖
          ≤ ‖z‖ * (‖(termo hb n).1 (r * z)‖ * ‖b (r * z)‖) := by
            rw [norm_smul]; gcongr; exact norm_mul_le _ _
        _ ≤ ‖z‖ * (‖(1 : A)‖ * ((C * ‖z‖ * r) ^ n / n.factorial) * C) := by
            have h1 := ih r hr'
            have h2 := h r hr'
            exact mul_le_mul_of_nonneg_left
              (mul_le_mul h1 h2 (norm_nonneg _) ((norm_nonneg _).trans h1)) (norm_nonneg _)
        _ = _ := by ring

include hb in
/-- ★★ EXISTE A SOLUÇÃO INTEIRA: `u(0) = 1`, `u′ = u·b` em todo o plano. -/
theorem existe_solucao : ∃ u : ℂ → A, u 0 = 1 ∧ ∀ z, HasDerivAt u (u z * b z) z := by
  refine ⟨fun z => ∑' n, (termo hb n).1 z, ?_, fun z => ?_⟩
  · show ∑' n, (termo hb n).1 0 = 1
    rw [tsum_eq_single 0]
    · rfl
    · intro n hn
      obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn
      exact termo_origem hb m
  · obtain ⟨C, hC⟩ := (isCompact_closedBall (0:ℂ) (‖z‖ + 1)).exists_bound_of_continuousOn hb.continuous.continuousOn
    have hC0 : 0 ≤ C := (norm_nonneg _).trans (hC 0 (by simp; positivity))
    set M : ℕ → ℝ := fun n => ‖(1 : A)‖ * ((C * (‖z‖ + 1)) ^ n / n.factorial) with hM
    have hs : Summable M := (Real.summable_pow_div_factorial _).mul_left _
    have hle : ∀ n, ∀ w ∈ Metric.ball (0:ℂ) (‖z‖ + 1), ‖(termo hb n).1 w‖ ≤ M n := by
      intro n w hw
      have hw' : ‖w‖ < ‖z‖ + 1 := by simpa using hw
      have h1 := termo_cota hb (z := w) (fun r hr => hC _ (by
        simp only [Metric.mem_closedBall, dist_zero_right, norm_mul, Complex.norm_real, Real.norm_eq_abs,
          abs_of_nonneg hr.1]
        nlinarith [hr.1, hr.2, norm_nonneg w])) n 1 (by simp)
      simp only [Complex.ofReal_one, one_mul, mul_one] at h1
      refine h1.trans ?_
      simp only [hM]
      gcongr
    have hz : z ∈ Metric.ball (0:ℂ) (‖z‖ + 1) := by simp
    have hsum := hasSum_deriv_of_summable_norm hs (fun n => (termo hb n).2.differentiableOn) Metric.isOpen_ball hle hz
    have hdiff := (differentiableOn_tsum_of_summable_norm hs (fun n => (termo hb n).2.differentiableOn)
      Metric.isOpen_ball hle).differentiableAt (Metric.isOpen_ball.mem_nhds hz)
    refine hdiff.hasDerivAt.congr_deriv ?_
    have h1 : HasSum (fun n => (termo hb n).1 z * b z) ((∑' n, (termo hb n).1 z) * b z) :=
      (Summable.of_norm_bounded hs fun n => hle n z hz).hasSum.mul_right _
    have h2 : HasSum (fun n => deriv (termo hb n).1 z) ((∑' n, (termo hb n).1 z) * b z) := by
      rw [← hasSum_nat_add_iff' 1]
      simp only [Finset.range_one, Finset.sum_singleton]
      have h0 : deriv (termo hb 0).1 z = 0 := by simp [termo]
      rw [h0, sub_zero]
      exact h1.congr_fun fun n => (termo_derivada hb n z).deriv
    exact hsum.unique h2

include hb in
/-- A solução do lado contrário: `v(0) = 1`, `v′ = −b·v`. -/
theorem existe_contraria : ∃ v : ℂ → A, v 0 = 1 ∧ ∀ z, HasDerivAt v (-(b z * v z)) z := by
  let e := MulOpposite.opContinuousLinearEquiv (M := A) ℂ
  obtain ⟨w, w0, hw⟩ := existe_solucao (A := Aᵐᵒᵖ) (b := fun z => MulOpposite.op (-(b z)))
    (fun z => e.differentiableAt.comp z (hb z).neg)
  refine ⟨fun z => (w z).unop, by show (w 0).unop = 1; rw [w0]; rfl, fun z => ?_⟩
  have h := e.symm.hasFDerivAt.comp_hasDerivAt z (hw z)
  refine h.congr_deriv ?_
  show (w z * MulOpposite.op (-(b z))).unop = _
  rw [MulOpposite.unop_mul, MulOpposite.unop_op, neg_mul]

theorem constante_de_derivada_nula {f : ℂ → A} (h : ∀ z, HasDerivAt f 0 z) (z : ℂ) : f z = f 0 :=
  is_const_of_deriv_eq_zero (fun z => (h z).differentiableAt) (fun z => (h z).deriv) z 0

/-- Uma solução vezes a contrária é constante. -/
theorem produto_constante {u v : ℂ → A} (hu : ∀ z, HasDerivAt u (u z * b z) z)
    (hv : ∀ z, HasDerivAt v (-(b z * v z)) z) (z : ℂ) : u z * v z = u 0 * v 0 :=
  constante_de_derivada_nula (f := fun z => u z * v z) (fun z => ((hu z).mul (hv z)).congr_deriv (by noncomm_ring)) z

/-- ★★ A CONTRÁRIA É O INVERSO DOS DOIS LADOS. -/
theorem inverso_dos_dois_lados {u v : ℂ → A} (hu : ∀ z, HasDerivAt u (u z * b z) z)
    (hv : ∀ z, HasDerivAt v (-(b z * v z)) z) (u0 : u 0 = 1) (v0 : v 0 = 1) (z : ℂ) :
    u z * v z = 1 ∧ v z * u z = 1 := by
  have huv : ∀ z, u z * v z = 1 := fun z => by rw [produto_constante hu hv, u0, v0, mul_one]
  have cu : Continuous u := continuous_iff_continuousAt.mpr fun z => (hu z).continuousAt
  have cv : Continuous v := continuous_iff_continuousAt.mpr fun z => (hv z).continuousAt
  have hS : {z : ℂ | v z * u z = 1} = Set.univ := by
    refine IsClopen.eq_univ ⟨isClosed_eq (cv.mul cu) continuous_const, ?_⟩ ⟨0, by simp [u0, v0]⟩
    have : {z : ℂ | v z * u z = 1} = u ⁻¹' {a : A | IsUnit a} := by
      ext z
      constructor
      · intro h; exact ⟨⟨u z, v z, huv z, h⟩, rfl⟩
      · rintro ⟨a, ha⟩
        have h1 : (↑a⁻¹ : A) = v z := by
          rw [← mul_one (↑a⁻¹ : A), ← huv z, ← ha, ← mul_assoc, Units.inv_mul, one_mul]
        show v z * u z = 1
        rw [← h1, ← ha, Units.inv_mul]
    rw [this]
    exact Units.isOpen.preimage cu
  exact ⟨huv z, by have : z ∈ {z : ℂ | v z * u z = 1} := hS ▸ Set.mem_univ z; exact this⟩

include hb in
/-- ★★★ A SOLUÇÃO É ÚNICA: duas soluções com o mesmo valor na origem coincidem no plano. -/
theorem solucao_unica {u w : ℂ → A} (hu : ∀ z, HasDerivAt u (u z * b z) z) (hw : ∀ z, HasDerivAt w (w z * b z) z)
    (h0 : u 0 = w 0) (z : ℂ) : u z = w z := by
  obtain ⟨p, p0, hp⟩ := existe_solucao hb
  obtain ⟨v, v0, hv⟩ := existe_contraria hb
  have hvp := (inverso_dos_dois_lados hp hv p0 v0 z).2
  have h1 : u z * v z = w z * v z := by rw [produto_constante hu hv, produto_constante hw hv, h0]
  have h2 := congrArg (fun q => q * p z) h1
  simpa only [mul_assoc, hvp, mul_one] using h2

end Equacao

/-- Duas funções inteiras iguais na reta são iguais no plano. -/
theorem iguais_na_reta {A : Type*} [NormedAddCommGroup A] [NormedSpace ℂ A] [CompleteSpace A] {f g : ℂ → A}
    (hf : Differentiable ℂ f) (hg : Differentiable ℂ g) (h : ∀ t : ℝ, f t = g t) : f = g := by
  refine AnalyticOnNhd.eq_of_frequently_eq (z₀ := 0) (fun z _ => hf.analyticAt z) (fun z _ => hg.analyticAt z) ?_
  have ht : Tendsto (fun n : ℕ => (((1:ℝ) / ((n : ℝ) + 1) : ℝ) : ℂ)) atTop (𝓝[≠] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, Eventually.of_forall fun n => ?_⟩
    · have h0 := (Complex.continuous_ofReal.tendsto 0).comp (tendsto_one_div_add_atTop_nhds_zero_nat (𝕜 := ℝ))
      rw [Complex.ofReal_zero] at h0
      exact h0
    · simp only [Set.mem_compl_iff, Set.mem_singleton_iff, Complex.ofReal_eq_zero]
      positivity
  exact ht.frequently (Frequently.of_forall fun n => h _)

/-! ## 2. O fluxo e os elementos inteiros -/

/-- [DEF] UM FLUXO numa C*-álgebra com unidade (de qualquer tipo): um grupo a um parâmetro de automorfismos. -/
structure Fluxo (A : Type*) [CStarAlgebra A] where
  σ : ℝ → A ≃⋆ₐ[ℂ] A
  soma : ∀ s t x, σ (s + t) x = σ s (σ t x)

namespace Fluxo

variable {A : Type*} [CStarAlgebra A] (F : Fluxo A)

theorem zero (x : A) : F.σ 0 x = x := by
  have h := F.soma 0 0 x
  rw [add_zero] at h
  exact ((F.σ 0).injective h).symm

theorem norma (t : ℝ) (x : A) : ‖F.σ t x‖ = ‖x‖ := StarAlgEquiv.norm_map (F.σ t) x

/-- O automorfismo como aplicação linear contínua. -/
def linear (t : ℝ) : A →L[ℂ] A :=
  LinearMap.mkContinuous
    { toFun := fun x => F.σ t x, map_add' := map_add _, map_smul' := fun c x => map_smul (F.σ t) c x } 1 fun x => by
    rw [one_mul]; exact (F.norma t x).le

@[simp] theorem linear_apply (t : ℝ) (x : A) : F.linear t x = F.σ t x := rfl

/-- [DEF] `f` É A ÓRBITA INTEIRA de `x`: `f` é inteira e `f(t) = σ_t(x)` na reta. -/
def Orbita (x : A) (f : ℂ → A) : Prop := Differentiable ℂ f ∧ ∀ t : ℝ, f t = F.σ t x

/-- [DEF] `x` É INTEIRO para o fluxo. -/
def Inteiro (x : A) : Prop := ∃ f, F.Orbita x f

/-- [DEF] `σ_z(x)` para `z` complexo (zero se `x` não é inteiro). -/
def em (x : A) : ℂ → A := by
  classical exact if h : F.Inteiro x then h.choose else 0

variable {F}

theorem Inteiro.orbita {x : A} (h : F.Inteiro x) : F.Orbita x (F.em x) := by
  unfold em
  rw [dif_pos h]
  exact h.choose_spec

theorem Orbita.inteiro {x : A} {f : ℂ → A} (h : F.Orbita x f) : F.Inteiro x := ⟨f, h⟩

theorem Orbita.unica {x : A} {f g : ℂ → A} (hf : F.Orbita x f) (hg : F.Orbita x g) : f = g :=
  iguais_na_reta hf.1 hg.1 fun t => (hf.2 t).trans (hg.2 t).symm

theorem Orbita.em_eq {x : A} {f : ℂ → A} (h : F.Orbita x f) : F.em x = f := h.inteiro.orbita.unica h

theorem Orbita.zero {x : A} {f : ℂ → A} (h : F.Orbita x f) : f 0 = x := by
  have := h.2 0
  rwa [Complex.ofReal_zero, F.zero] at this

theorem Orbita.add {x y : A} {f g : ℂ → A} (hf : F.Orbita x f) (hg : F.Orbita y g) :
    F.Orbita (x + y) fun z => f z + g z := ⟨hf.1.add hg.1, fun t => by
    show f t + g t = _
    rw [hf.2, hg.2, map_add]⟩

theorem Orbita.smul {x : A} {f : ℂ → A} (c : ℂ) (hf : F.Orbita x f) : F.Orbita (c • x) fun z => c • f z :=
  ⟨hf.1.const_smul c, fun t => by
    show c • f t = _
    rw [hf.2, map_smul]⟩

theorem Orbita.mul {x y : A} {f g : ℂ → A} (hf : F.Orbita x f) (hg : F.Orbita y g) :
    F.Orbita (x * y) fun z => f z * g z := ⟨hf.1.mul hg.1, fun t => by
    show f t * g t = _
    rw [hf.2, hg.2, map_mul]⟩

theorem orbita_um : F.Orbita 1 fun _ => 1 := ⟨differentiable_const _, fun _ => (map_one _).symm⟩

theorem Orbita.star {x : A} {f : ℂ → A} (hf : F.Orbita x f) :
    F.Orbita (star x) fun z => star (f (starRingEnd ℂ z)) := by
  refine ⟨fun z => ?_, fun t => by
    show Star.star (f ((starRingEnd ℂ) t)) = _
    rw [Complex.conj_ofReal, hf.2, map_star]⟩
  exact differentiableAt_star_conj_iff.mpr (hf.1 _)

/-- `σ_w(σ_z(x)) = σ_{z+w}(x)`: a órbita de um ponto da órbita. -/
theorem Orbita.desloca {x : A} {f : ℂ → A} (hf : F.Orbita x f) (w : ℂ) : F.Orbita (f w) fun z => f (w + z) := by
  refine ⟨hf.1.comp (differentiable_const w |>.add differentiable_id), fun t => ?_⟩
  have h : (fun w => f (w + t)) = fun w => F.linear t (f w) := by
    refine iguais_na_reta (hf.1.comp (differentiable_id.add_const _)) ((F.linear t).differentiable.comp hf.1) fun s => ?_
    show f (s + t) = F.σ t (f s)
    rw [← Complex.ofReal_add, hf.2, hf.2, ← F.soma, add_comm]
  exact congrFun h w

theorem Inteiro.derivavel {x : A} (h : F.Inteiro x) : Differentiable ℂ (F.em x) := h.orbita.1

theorem Inteiro.real {x : A} (h : F.Inteiro x) (t : ℝ) : F.em x t = F.σ t x := h.orbita.2 t

end Fluxo

/-! ## 3. O cociclo do vácuo perturbado por um relógio -/

section Cociclo

open Fluxo

variable {A : Type*} [CStarAlgebra A] (F : Fluxo A)

/-- [DEF] UM RELÓGIO para o fluxo: autoadjunto e inteiro. -/
structure Relogio (κ : A) : Prop where
  auto : IsSelfAdjoint κ
  inteiro : F.Inteiro κ

/-- O coeficiente da equação do cociclo: `−i·σ_z(κ)`. -/
def coef (κ : A) (z : ℂ) : A := (-I) • F.em κ z

/-- [DEF] O COCICLO `u_κ(z)` do fluxo perturbado pelo relógio `κ`: a solução inteira de `u′ = −i·u·σ_z(κ)`, `u(0) = 1`
(vale `1` se `κ` não é inteiro). -/
def coc (κ : A) : ℂ → A := by
  classical exact if h : Differentiable ℂ (coef F κ) then (existe_solucao h).choose else 1

/-- [DEF] O inverso do cociclo. -/
def cocInv (κ : A) : ℂ → A := by
  classical exact if h : Differentiable ℂ (coef F κ) then (existe_contraria h).choose else 1

variable {F} {κ : A}

theorem coef_derivavel (h : F.Inteiro κ) : Differentiable ℂ (coef F κ) := h.derivavel.const_smul (-I)

theorem coc_zero (h : F.Inteiro κ) : coc F κ 0 = 1 := by
  unfold coc; rw [dif_pos (coef_derivavel h)]; exact (existe_solucao (coef_derivavel h)).choose_spec.1

theorem coc_deriv (h : F.Inteiro κ) (z : ℂ) : HasDerivAt (coc F κ) (coc F κ z * coef F κ z) z := by
  unfold coc; rw [dif_pos (coef_derivavel h)]; exact (existe_solucao (coef_derivavel h)).choose_spec.2 z

theorem cocInv_zero (h : F.Inteiro κ) : cocInv F κ 0 = 1 := by
  unfold cocInv; rw [dif_pos (coef_derivavel h)]; exact (existe_contraria (coef_derivavel h)).choose_spec.1

theorem cocInv_deriv (h : F.Inteiro κ) (z : ℂ) : HasDerivAt (cocInv F κ) (-(coef F κ z * cocInv F κ z)) z := by
  unfold cocInv; rw [dif_pos (coef_derivavel h)]; exact (existe_contraria (coef_derivavel h)).choose_spec.2 z

theorem coc_derivavel (h : F.Inteiro κ) : Differentiable ℂ (coc F κ) := fun z => (coc_deriv h z).differentiableAt

theorem cocInv_derivavel (h : F.Inteiro κ) : Differentiable ℂ (cocInv F κ) :=
  fun z => (cocInv_deriv h z).differentiableAt

theorem coc_mul_inv (h : F.Inteiro κ) (z : ℂ) : coc F κ z * cocInv F κ z = 1 :=
  (inverso_dos_dois_lados (coc_deriv h) (cocInv_deriv h) (coc_zero h) (cocInv_zero h) z).1

theorem inv_mul_coc (h : F.Inteiro κ) (z : ℂ) : cocInv F κ z * coc F κ z = 1 :=
  (inverso_dos_dois_lados (coc_deriv h) (cocInv_deriv h) (coc_zero h) (cocInv_zero h) z).2

/-- ★★★ O COCICLO É O ÚNICO: a equação e o valor na origem o determinam. -/
theorem coc_unico (h : F.Inteiro κ) {u : ℂ → A} (u0 : u 0 = 1) (hu : ∀ z, HasDerivAt u (u z * coef F κ z) z) :
    u = coc F κ :=
  funext fun z => solucao_unica (coef_derivavel h) hu (coc_deriv h) (u0.trans (coc_zero h).symm) z

theorem coef_desloca (h : F.Inteiro κ) (s : ℝ) (z : ℂ) : F.σ s (coef F κ z) = coef F κ (s + z) := by
  unfold coef
  rw [map_smul]
  have h1 := (h.orbita.desloca z).2 s
  simp only at h1
  rw [← h1, add_comm]

/-- ★★★★ A IDENTIDADE DE COCICLO: `u(s + z) = u(s)·σ_s(u(z))`. -/
theorem identidade_de_cociclo (h : F.Inteiro κ) (s : ℝ) (z : ℂ) :
    coc F κ (s + z) = coc F κ s * F.σ s (coc F κ z) := by
  have hb : Differentiable ℂ fun z => coef F κ (s + z) :=
    (coef_derivavel h).comp ((differentiable_const (s:ℂ)).add differentiable_id)
  refine solucao_unica hb (u := fun z => coc F κ (s + z)) (w := fun z => coc F κ s * F.σ s (coc F κ z)) ?_ ?_ ?_ z
  · intro z
    have h1 := (coc_deriv h (s + z)).scomp z ((hasDerivAt_id z).const_add (s:ℂ))
    rw [one_smul] at h1
    exact h1
  · intro z
    have h1 := ((F.linear s).hasFDerivAt.comp_hasDerivAt z (coc_deriv h z)).const_mul (coc F κ s)
    refine h1.congr_deriv ?_
    simp only [linear_apply, map_mul, coef_desloca h, mul_assoc]
  · simp only [add_zero, coc_zero h, map_one, mul_one]

/-- ★★★ O COCICLO É INTEIRO: `σ_z(u(w)) = u(z)⁻¹·u(z + w)`. -/
theorem orbita_do_cociclo (h : F.Inteiro κ) (w : ℂ) :
    F.Orbita (coc F κ w) fun z => cocInv F κ z * coc F κ (z + w) := by
  refine ⟨(cocInv_derivavel h).mul ((coc_derivavel h).comp (differentiable_id.add_const w)), fun s => ?_⟩
  show cocInv F κ s * coc F κ (s + w) = _
  rw [identidade_de_cociclo h, ← mul_assoc, inv_mul_coc h, one_mul]

theorem coef_estrela (h : Relogio F κ) (z : ℂ) : star (coef F κ (starRingEnd ℂ z)) = -coef F κ z := by
  have h1 := h.inteiro.orbita.star
  rw [h.auto.star_eq] at h1
  have h2 : star (F.em κ (starRingEnd ℂ z)) = F.em κ z := congrFun (h1.unica h.inteiro.orbita) z
  unfold coef
  rw [star_smul, h2]
  simp

/-- ★★★ A ESTRELA DO COCICLO: `u(z̄)* = u(z)⁻¹`. -/
theorem estrela_do_cociclo (h : Relogio F κ) (z : ℂ) : star (coc F κ (starRingEnd ℂ z)) = cocInv F κ z := by
  have hd : ∀ z, HasDerivAt (fun z => star (coc F κ (starRingEnd ℂ z)))
      (-(coef F κ z * star (coc F κ (starRingEnd ℂ z)))) z := by
    intro z
    have h1 := (coc_deriv h.inteiro (starRingEnd ℂ z)).star_conj
    rw [Complex.conj_conj, star_mul, coef_estrela h, neg_mul] at h1
    exact h1
  have h1 := inverso_dos_dois_lados (coc_deriv h.inteiro) hd (coc_zero h.inteiro)
    (by simp [coc_zero h.inteiro]) z
  calc star (coc F κ (starRingEnd ℂ z))
      = (cocInv F κ z * coc F κ z) * star (coc F κ (starRingEnd ℂ z)) := by rw [inv_mul_coc h.inteiro, one_mul]
    _ = cocInv F κ z := by rw [mul_assoc, h1.1, mul_one]

/-- ★★★ O COCICLO É UNITÁRIO em todo tempo real. -/
theorem coc_unitario (h : Relogio F κ) (t : ℝ) : coc F κ t ∈ unitary A := by
  have h1 := estrela_do_cociclo h (t:ℂ)
  rw [Complex.conj_ofReal] at h1
  exact Unitary.mem_iff.mpr ⟨by rw [h1, inv_mul_coc h.inteiro], by rw [h1, coc_mul_inv h.inteiro]⟩

theorem inv_real (h : Relogio F κ) (t : ℝ) : cocInv F κ t = star (coc F κ t) := by
  have h1 := estrela_do_cociclo h (t:ℂ)
  rw [Complex.conj_ofReal] at h1
  exact h1.symm

/-- [DEF] O FLUXO PERTURBADO: `σ^κ_t(x) = u(t)·σ_t(x)·u(t)*`. A lei de grupo é a identidade de cociclo. -/
def perturbado (h : Relogio F κ) : Fluxo A where
  σ t := (F.σ t).trans (Unitary.conjStarAlgAut ℂ A ⟨coc F κ t, coc_unitario h t⟩)
  soma s t x := by
    change coc F κ ↑(s + t) * F.σ (s + t) x * star (coc F κ ↑(s + t)) =
      coc F κ s * F.σ s (coc F κ t * F.σ t x * star (coc F κ t)) * star (coc F κ s)
    rw [Complex.ofReal_add, identidade_de_cociclo h.inteiro s (t:ℂ), F.soma]
    simp only [map_mul, map_star, star_mul, mul_assoc]

theorem perturbado_apply (h : Relogio F κ) (t : ℝ) (x : A) :
    (perturbado h).σ t x = coc F κ t * F.σ t x * star (coc F κ t) := by
  simp only [perturbado, StarAlgEquiv.trans_apply, Unitary.conjStarAlgAut_apply]

/-- ★★★ Os elementos inteiros do vácuo são inteiros para o fluxo perturbado: `σ^κ_z(x) = u(z)·σ_z(x)·u(z)⁻¹`. -/
theorem orbita_perturbada (h : Relogio F κ) {x : A} {f : ℂ → A} (hf : F.Orbita x f) :
    (perturbado h).Orbita x fun z => coc F κ z * f z * cocInv F κ z :=
  ⟨((coc_derivavel h.inteiro).mul hf.1).mul (cocInv_derivavel h.inteiro), fun t => by
    show coc F κ t * f t * cocInv F κ t = _
    rw [perturbado_apply, inv_real h, hf.2]⟩

/-- Um relógio do vácuo é relógio de todo fluxo perturbado. -/
theorem Relogio.perturba (h : Relogio F κ) {μ : A} (hμ : Relogio F μ) : Relogio (perturbado h) μ :=
  ⟨hμ.auto, (orbita_perturbada h hμ.inteiro.orbita).inteiro⟩

theorem Relogio.soma {μ : A} (h : Relogio F κ) (hμ : Relogio F μ) : Relogio F (κ + μ) :=
  ⟨h.auto.add hμ.auto, (h.inteiro.orbita.add hμ.inteiro.orbita).inteiro⟩

theorem Relogio.escala (h : Relogio F κ) (r : ℝ) : Relogio F (r • κ) :=
  ⟨(IsSelfAdjoint.all r).smul h.auto, by
    have := (h.inteiro.orbita.smul (r:ℂ)).inteiro
    rwa [Complex.coe_smul] at this⟩

theorem Relogio.zero : Relogio F (0 : A) := ⟨IsSelfAdjoint.zero A, ⟨fun _ => 0, differentiable_const _, fun _ => (map_zero _).symm⟩⟩

theorem Relogio.nega (h : Relogio F κ) : Relogio F (-κ) := by
  have := h.escala (-1); rwa [neg_one_smul] at this

theorem Relogio.menos {μ : A} (h : Relogio F κ) (hμ : Relogio F μ) : Relogio F (κ - μ) := by
  rw [sub_eq_add_neg]; exact h.soma hμ.nega

/-- ★★★★ A REGRA DA CADEIA DE CONNES: `[Dω^{κ+μ} : Dω^κ]·[Dω^κ : Dω] = [Dω^{κ+μ} : Dω]`. Perturbar o vácuo por `κ` e
depois por `μ` é perturbar por `κ + μ`. -/
theorem regra_da_cadeia (h : Relogio F κ) {μ : A} (hμ : Relogio F μ) (z : ℂ) :
    coc (perturbado h) μ z * coc F κ z = coc F (κ + μ) z := by
  have hm := h.perturba hμ
  refine congrFun (coc_unico (h.soma hμ).inteiro (u := fun z => coc (perturbado h) μ z * coc F κ z) ?_ ?_) z
  · simp only [coc_zero hm.inteiro, coc_zero h.inteiro, mul_one]
  · intro z
    refine ((coc_deriv hm.inteiro z).mul (coc_deriv h.inteiro z)).congr_deriv ?_
    have e1 : coef (perturbado h) μ z = coc F κ z * coef F μ z * cocInv F κ z := by
      unfold coef
      rw [(orbita_perturbada h hμ.inteiro.orbita).em_eq, mul_smul_comm, smul_mul_assoc]
    have e2 : coef F (κ + μ) z = coef F κ z + coef F μ z := by
      unfold coef
      rw [(h.inteiro.orbita.add hμ.inteiro.orbita).em_eq, smul_add]
    rw [e1, e2, mul_assoc (coc (perturbado h) μ z), mul_assoc (coc F κ z * coef F μ z), inv_mul_coc h.inteiro]
    noncomm_ring

/-- ★★★★ O PONTO DE PARTIDA NÃO IMPORTA: `σ^{κ+μ} = (σ^κ)^μ`. -/
theorem o_ponto_de_partida_nao_importa (h : Relogio F κ) {μ : A} (hμ : Relogio F μ) (t : ℝ) (x : A) :
    (perturbado (h.perturba hμ)).σ t x = (perturbado (h.soma hμ)).σ t x := by
  rw [perturbado_apply, perturbado_apply, perturbado_apply, ← regra_da_cadeia h hμ, star_mul]
  noncomm_ring

end Cociclo

end

end TGLExt.OCocicloEmTodoTipo
