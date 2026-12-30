import Mathlib.Analysis.Calculus.Deriv.Star
import TGLExt.ABaseDaConvergencia

/-!
# A norma pesada pelo estado fiel e a imagem de Heisenberg

Continuação da convergência sem esconderijo (`ABaseDaConvergencia`, `AConvergenciaSemEsconderijo`).
Lá a medida que não cresce é a norma de Hilbert–Schmidt de `σ(t)`, e isso pede saltos autoadjuntos.
Aqui a medida é a da imagem de Heisenberg, pesada por um estado estacionário fiel `ρ`:

  `normaP ρ X = Re tr(Xᴴ · X · ρ)`, com `X(t)' = lindDual H L (X t)`.

* ★ `normaP_nonneg`, `normaP_eq_zero`: com `ρ` positiva semidefinida, `normaP ρ X ≥ 0`; com `ρ`
  fiel, `normaP ρ X = 0 ↔ X = 0`.
* ★ `a_norma_pesada_e_equivalente`: há `0 < c` e `M` com `c‖X‖² ≤ normaP ρ X ≤ M‖X‖²` (norma do
  máximo das entradas), pela compacidade da esfera em dimensão finita.
* ★★★ `a_derivada_da_norma_pesada`: para TODO Hamiltoniano autoadjunto e TODOS os saltos (sem
  pedir `Lᴴ = L`), se `lind H L ρ = 0`, ao longo de uma solução de Heisenberg
  `d/dt normaP ρ (X t) = −∑ₖ normaP ρ [L k, X t]` em `t ≥ 0`. É a identidade da dissipação do
  gerador (`OAtratorSemEsconderijo.a_dissipacao_e_um_quadrado`) lida no estado estacionário `ρ`.
* ★★ `a_norma_pesada_nao_cresce_e_tem_limite`, `a_media_no_estado_se_conserva`
  (`tr(X t · ρ)` constante), `o_adjunto_da_solucao_e_solucao`, `a_solucao_deslocada`,
  `a_imagem_de_heisenberg_e_bem_posta`.
* ★★★ `a_dualidade_das_imagens`: `tr(σ(t) · X(0)) = tr(σ(0) · X(t))` (Schrödinger × Heisenberg).

Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ANormaPesadaDoEstadoFiel

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OAtratorSemEsconderijo
open TGLExt.ABaseDaConvergencia
open scoped ComplexOrder

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-! ## 1. A norma pesada -/

/-- A norma pesada pelo estado: `Re tr(Xᴴ · X · ρ)`. -/
noncomputable def normaP (ρ X : Matrix ι ι ℂ) : ℝ := (trace (Xᴴ * X * ρ)).re

theorem traco_pesado_eh_positivo {ρ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (X : Matrix ι ι ℂ) :
    0 ≤ trace (Xᴴ * X * ρ) := by
  rw [traco_do_quadrado]
  exact (hρ.mul_mul_conjTranspose_same X).trace_nonneg

theorem normaP_nonneg {ρ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (X : Matrix ι ι ℂ) :
    0 ≤ normaP ρ X :=
  (Complex.nonneg_iff.mp (traco_pesado_eh_positivo hρ X)).1

theorem normaP_complexo {ρ : Matrix ι ι ℂ} (hρ : ρ.PosSemidef) (X : Matrix ι ι ℂ) :
    ((normaP ρ X : ℝ) : ℂ) = trace (Xᴴ * X * ρ) := by
  have h := Complex.nonneg_iff.mp (traco_pesado_eh_positivo hρ X)
  apply Complex.ext
  · simp [normaP]
  · simp [normaP, h.2]

/-- Com `ρ` fiel, `normaP ρ X = 0` só em `X = 0`. -/
theorem normaP_eq_zero {ρ : Matrix ι ι ℂ} (hρ : ρ.PosDef) (X : Matrix ι ι ℂ) :
    normaP ρ X = 0 ↔ X = 0 := by
  constructor
  · intro h
    have hc := normaP_complexo hρ.posSemidef X
    rw [h, Complex.ofReal_zero, traco_do_quadrado] at hc
    exact o_estado_fiel_nao_ve_um_quadrado_nulo hρ hc.symm
  · rintro rfl
    simp [normaP]

theorem normaP_zero (ρ : Matrix ι ι ℂ) : normaP ρ 0 = 0 := by
  simp [normaP]

/-- `normaP ρ (t • X) = t² · normaP ρ X` para `t` real. -/
theorem normaP_smul_real (ρ X : Matrix ι ι ℂ) (t : ℝ) :
    normaP ρ ((t : ℂ) • X) = t ^ 2 * normaP ρ X := by
  have hs : star (t : ℂ) = (t : ℂ) := Complex.conj_ofReal t
  simp only [normaP, conjTranspose_smul, hs, Matrix.smul_mul, Matrix.mul_smul, smul_smul,
    Matrix.trace_smul, smul_eq_mul]
  rw [← Complex.ofReal_mul, Complex.re_ofReal_mul]
  ring

theorem continuous_normaP (ρ : Matrix ι ι ℂ) : Continuous (fun X : Matrix ι ι ℂ => normaP ρ X) :=
  Complex.continuous_re.comp
    (((continuous_id.matrix_conjTranspose).matrix_mul continuous_id).matrix_mul
      continuous_const).matrix_trace

/-- ★ A norma pesada é equivalente à norma do máximo das entradas. -/
theorem a_norma_pesada_e_equivalente {ρ : Matrix ι ι ℂ} (hρ : ρ.PosDef) :
    ∃ c M : ℝ, 0 < c ∧ ∀ X : ι → ι → ℂ, c * ‖X‖ ^ 2 ≤ normaP ρ X ∧ normaP ρ X ≤ M * ‖X‖ ^ 2 := by
  rcases isEmpty_or_nonempty ι with hι | hι
  · refine ⟨1, 0, one_pos, fun X => ?_⟩
    have hX : X = 0 := Subsingleton.elim _ _
    have h0 : normaP ρ X = 0 := (normaP_eq_zero hρ X).mpr hX
    rw [h0, hX, norm_zero]
    simp
  · set S : Set (ι → ι → ℂ) := Metric.sphere 0 1 with hSdef
    have hS : IsCompact S := isCompact_sphere 0 1
    have hne : S.Nonempty := NormedSpace.sphere_nonempty.mpr zero_le_one
    have hcont : ContinuousOn (fun X : ι → ι → ℂ => normaP ρ X) S :=
      (continuous_normaP ρ).continuousOn
    obtain ⟨X₀, hX₀S, hmin⟩ := hS.exists_isMinOn hne hcont
    obtain ⟨X₁, -, hmax⟩ := hS.exists_isMaxOn hne hcont
    have hX₀ : X₀ ≠ 0 := by
      intro h
      rw [hSdef, Metric.mem_sphere, h, dist_self] at hX₀S
      exact zero_ne_one hX₀S
    have hc : 0 < normaP ρ X₀ := by
      rcases (normaP_nonneg hρ.posSemidef X₀).lt_or_eq with h | h
      · exact h
      · exact absurd ((normaP_eq_zero hρ X₀).mp h.symm) hX₀
    refine ⟨normaP ρ X₀, normaP ρ X₁, hc, fun X => ?_⟩
    by_cases hX : X = 0
    · have h0 : normaP ρ X = 0 := (normaP_eq_zero hρ X).mpr hX
      rw [h0, hX, norm_zero]
      simp
    · have hn : 0 < ‖X‖ := norm_pos_iff.mpr hX
      set u : ι → ι → ℂ := ((‖X‖⁻¹ : ℝ) : ℂ) • X with hu
      have huS : u ∈ S := by
        rw [hSdef, mem_sphere_zero_iff_norm, hu, norm_smul, Complex.norm_real, Real.norm_eq_abs,
          abs_inv, abs_of_pos hn, inv_mul_cancel₀ hn.ne']
      have hXu : X = ((‖X‖ : ℝ) : ℂ) • u := by
        rw [hu, smul_smul, ← Complex.ofReal_mul, mul_inv_cancel₀ hn.ne', Complex.ofReal_one,
          one_smul]
      have h1 : normaP ρ X = ‖X‖ ^ 2 * normaP ρ u := by
        conv_lhs => rw [hXu]
        exact normaP_smul_real ρ u ‖X‖
      have hmin' : normaP ρ X₀ ≤ normaP ρ u := hmin huS
      have hmax' : normaP ρ u ≤ normaP ρ X₁ := hmax huS
      have hsq : 0 ≤ ‖X‖ ^ 2 := sq_nonneg _
      constructor
      · rw [h1, mul_comm]
        exact mul_le_mul_of_nonneg_left hmin' hsq
      · rw [h1, mul_comm (normaP ρ X₁)]
        exact mul_le_mul_of_nonneg_left hmax' hsq

/-! ## 2. Derivadas entrada a entrada -/

section Derivadas

theorem deriva_produto (A B : ℝ → Matrix ι ι ℂ) (A' B' : Matrix ι ι ℂ) (s : ℝ)
    (hA : ∀ p q, HasDerivAt (fun r => A r p q) (A' p q) s)
    (hB : ∀ p q, HasDerivAt (fun r => B r p q) (B' p q) s) (p q : ι) :
    HasDerivAt (fun r => (A r * B r) p q) ((A' * B s + A s * B') p q) s := by
  simp only [Matrix.mul_apply, Matrix.add_apply]
  rw [← Finset.sum_add_distrib]
  exact HasDerivAt.fun_sum (fun j _ => (hA p j).mul (hB j q))

theorem deriva_adjunto (A : ℝ → Matrix ι ι ℂ) (A' : Matrix ι ι ℂ) (s : ℝ)
    (hA : ∀ p q, HasDerivAt (fun r => A r p q) (A' p q) s) (p q : ι) :
    HasDerivAt (fun r => (A r)ᴴ p q) (A'ᴴ p q) s := by
  simp only [Matrix.conjTranspose_apply]
  exact (hA q p).star

theorem deriva_constante (C : Matrix ι ι ℂ) (s : ℝ) (p q : ι) :
    HasDerivAt (fun _ : ℝ => C p q) ((0 : Matrix ι ι ℂ) p q) s := by
  simpa using hasDerivAt_const s (C p q)

theorem deriva_parte_real (f : ℝ → ℂ) (f' : ℂ) (s : ℝ) (h : HasDerivAt f f' s) :
    HasDerivAt (fun r => (f r).re) f'.re s :=
  (Complex.reCLM.hasFDerivAt (x := f s)).comp_hasDerivAt s h

theorem deriva_traco (A : ℝ → Matrix ι ι ℂ) (A' : Matrix ι ι ℂ) (s : ℝ)
    (hA : ∀ p q, HasDerivAt (fun r => A r p q) (A' p q) s) :
    HasDerivAt (fun r => trace (A r)) (trace A') s := by
  simp only [Matrix.trace, Matrix.diag_apply]
  exact HasDerivAt.fun_sum (fun p _ => hA p p)

/-- A derivada de `tr(A(r) · C)` com `C` constante. -/
theorem deriva_traco_contra (A : ℝ → Matrix ι ι ℂ) (A' C : Matrix ι ι ℂ) (s : ℝ)
    (hA : ∀ p q, HasDerivAt (fun r => A r p q) (A' p q) s) :
    HasDerivAt (fun r => trace (A r * C)) (trace (A' * C)) s := by
  have h := deriva_traco (fun r => A r * C) (A' * C + A s * 0) s
    (deriva_produto A (fun _ => C) A' 0 s hA (deriva_constante C s))
  simpa using h

end Derivadas

/-! ## 3. A imagem de Heisenberg -/

/-- `X` resolve a equação de Heisenberg `X' = lindDual H L X` em `[0, ∞)`, entrada a entrada. -/
def SolucaoDual (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (X : ℝ → Matrix ι ι ℂ) : Prop :=
  ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => X r p q) (lindDual H L (X s) p q) s

/-- ★★ A imagem de Heisenberg é bem posta: de todo `X₀` parte uma solução em todo tempo, e toda
    solução em `[0, ∞)` com o mesmo início coincide com ela ali. -/
theorem a_imagem_de_heisenberg_e_bem_posta (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X₀ : Matrix ι ι ℂ) :
    ∃ X : ℝ → Matrix ι ι ℂ, X 0 = X₀ ∧
      (∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => X r p q) (lindDual H L (X s) p q) s) ∧
      ∀ Y : ℝ → Matrix ι ι ℂ, SolucaoDual H L Y → Y 0 = X₀ → ∀ t, 0 ≤ t → Y t = X t := by
  obtain ⟨X, h0, hd⟩ :=
    TGLExt.ACosturaDaEquacaoMestra.a_equacao_linear_tem_solucao (lindDualL H L) X₀
  refine ⟨X, h0, fun s p q => hd s p q, fun Y hY hY0 t ht => ?_⟩
  exact TGLExt.ACosturaDaEquacaoMestra.a_equacao_linear_tem_no_maximo_uma_solucao
    (lindDualL H L) Y X (fun s hs p q => hY s hs p q) (fun s _ p q => hd s p q)
    (hY0.trans h0.symm) t ht

/-- O adjunto de uma solução de Heisenberg é solução (`H` autoadjunto). -/
theorem o_adjunto_da_solucao_e_solucao (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) :
    SolucaoDual H L (fun r => (X r)ᴴ) := by
  intro s hs p q
  have h := deriva_adjunto X (lindDual H L (X s)) s (hX s hs) p q
  rwa [← o_dual_guarda_o_adjunto H hH L] at h

/-- Deslocar o tempo de uma solução dá uma solução. -/
theorem a_solucao_deslocada (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) (a : ℝ) (ha : 0 ≤ a) :
    SolucaoDual H L (fun r => X (a + r)) := by
  intro s hs p q
  exact (hX (a + s) (add_nonneg ha hs) p q).comp_const_add a s

/-- ★★ A média no estado se conserva: com `lind H L ρ = 0`, `tr(X t · ρ) = tr(X 0 · ρ)`. -/
theorem a_media_no_estado_se_conserva (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) (hst : lind H L ρ = 0) (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X)
    (t : ℝ) (ht : 0 ≤ t) : trace (X t * ρ) = trace (X 0 * ρ) := by
  have h := TGLExt.AConvergenciaAoUmAbsoluto.a_equacao_escalar 0 (fun r => trace (X r * ρ))
    (fun s hs => by
      have hd := deriva_traco_contra X (lindDual H L (X s)) ρ s (hX s hs)
      rw [← o_dual_e_o_transposto_pelo_traco, hst, Matrix.mul_zero, Matrix.trace_zero] at hd
      simpa using hd) t ht
  simpa using h

/-! ## 4. A derivada da norma pesada -/

/-- A identidade do gerador: `tr((lindDual X)ᴴ X ρ + Xᴴ lindDual X ρ) = −∑ₖ tr([L k, X]ᴴ[L k, X] ρ)`. -/
theorem a_dissipacao_no_estado (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) (hst : lind H L ρ = 0) (X : Matrix ι ι ℂ) :
    trace (((lindDual H L X)ᴴ * X + Xᴴ * lindDual H L X) * ρ)
      = -∑ k, trace ((L k * X - X * L k)ᴴ * (L k * X - X * L k) * ρ) := by
  have hsq := a_dissipacao_e_um_quadrado H L X
  rw [o_dual_guarda_o_adjunto H hH L] at hsq
  have e : (lindDual H L X)ᴴ * X + Xᴴ * lindDual H L X
      = lindDual H L (Xᴴ * X) - ∑ k, (L k * X - X * L k)ᴴ * (L k * X - X * L k) := by
    rw [← hsq]
    abel
  have h0 : trace (lindDual H L (Xᴴ * X) * ρ) = 0 := by
    rw [← o_dual_e_o_transposto_pelo_traco, hst, Matrix.mul_zero, Matrix.trace_zero]
  rw [e, Matrix.sub_mul, Matrix.trace_sub, h0, zero_sub, Matrix.sum_mul, Matrix.trace_sum]

/-- ★★★ A DERIVADA DA NORMA PESADA, para todos os saltos (autoadjuntos ou não): com `Hᴴ = H`,
    `lind H L ρ = 0` e `X` solução de Heisenberg, em `t ≥ 0` a derivada de `normaP ρ (X t)` é
    `−∑ k, normaP ρ ([L k, X t])`. -/
theorem a_derivada_da_norma_pesada (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hst : lind H L ρ = 0)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) (t : ℝ) (ht : 0 ≤ t) :
    HasDerivAt (fun r => normaP ρ (X r)) (-∑ k, normaP ρ (L k * X t - X t * L k)) t := by
  have hA := deriva_produto (fun r => (X r)ᴴ) X (lindDual H L (X t))ᴴ (lindDual H L (X t)) t
    (deriva_adjunto X _ t (hX t ht)) (hX t ht)
  have hT := deriva_traco_contra (fun r => (X r)ᴴ * X r)
    ((lindDual H L (X t))ᴴ * X t + (X t)ᴴ * lindDual H L (X t)) ρ t hA
  have hR : HasDerivAt (fun r => (trace ((X r)ᴴ * X r * ρ)).re)
      (trace (((lindDual H L (X t))ᴴ * X t + (X t)ᴴ * lindDual H L (X t)) * ρ)).re t :=
    deriva_parte_real _ _ t hT
  refine hR.congr_deriv ?_
  rw [a_dissipacao_no_estado H hH L ρ hst (X t), Complex.neg_re, Complex.re_sum]
  rfl

/-- ★★ Com `Hᴴ = H`, `ρ` positiva semidefinida e `lind H L ρ = 0`: ao longo de uma solução de
    Heisenberg a norma pesada não cresce em `[0, ∞)` e tem limite. -/
theorem a_norma_pesada_nao_cresce_e_tem_limite (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosSemidef) (hst : lind H L ρ = 0)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) :
    (∀ s t, 0 ≤ s → s ≤ t → normaP ρ (X t) ≤ normaP ρ (X s)) ∧
      ∃ l : ℝ, Tendsto (fun t => normaP ρ (X t)) atTop (𝓝 l) := by
  have hd : ∀ s, 0 ≤ s → HasDerivAt (fun r => normaP ρ (X r))
      (-∑ k, normaP ρ (L k * X s - X s * L k)) s := fun s hs =>
    a_derivada_da_norma_pesada H hH L ρ hst X hX s hs
  have hanti : AntitoneOn (fun r => normaP ρ (X r)) (Set.Ici 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0)
      (fun s hs => (hd s hs).continuousAt.continuousWithinAt) ?_ ?_
    · intro s hs
      rw [interior_Ici] at hs
      exact (hd s (le_of_lt hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      rw [interior_Ici] at hs
      rw [(hd s (le_of_lt hs)).deriv]
      exact neg_nonpos.mpr (Finset.sum_nonneg (fun k _ => normaP_nonneg hρ _))
  have hmono : ∀ s t, 0 ≤ s → s ≤ t → normaP ρ (X t) ≤ normaP ρ (X s) := by
    intro s t hs hst'
    exact hanti (Set.mem_Ici.mpr hs) (Set.mem_Ici.mpr (hs.trans hst')) hst'
  let F : ℝ → ℝ := fun t => normaP ρ (X (max t 0))
  have hFanti : Antitone F := by
    intro a b hab
    exact hmono (max a 0) (max b 0) (le_max_right _ _) (max_le_max hab le_rfl)
  have hFbdd : BddBelow (Set.range F) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨t, rfl⟩
    exact normaP_nonneg hρ _
  refine ⟨hmono, ⨅ t, F t, (tendsto_atTop_ciInf hFanti hFbdd).congr' ?_⟩
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
  simp [F, max_eq_left ht]

/-! ## 5. A dualidade das duas imagens -/

/-- ★★★ `tr(σ(t) · X₀) = tr(σ(0) · X(t))`: a imagem de Schrödinger e a de Heisenberg dão o mesmo
    número. `σ` resolve `σ' = lind σ` em `[0, ∞)`; `X` resolve `X' = lindDual X` em todo tempo. -/
theorem a_dualidade_das_imagens (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (X : ℝ → Matrix ι ι ℂ)
    (hX : ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => X r p q) (lindDual H L (X s) p q) s)
    (t : ℝ) (ht : 0 ≤ t) : trace (σ t * X 0) = trace (σ 0 * X t) := by
  let g : ℝ → ℂ := fun s => trace (σ s * X (t - s))
  have hg : ∀ s, 0 ≤ s → HasDerivAt g 0 s := by
    intro s hs
    have hXr : ∀ p q, HasDerivAt (fun r => X (t - r) p q) (-(lindDual H L (X (t - s))) p q) s := by
      intro p q
      have h := (hX (t - s) p q).comp_const_sub t s
      simpa using h
    have hP := deriva_traco (fun r => σ r * X (t - r))
      (lind H L (σ s) * X (t - s) + σ s * -(lindDual H L (X (t - s)))) s
      (deriva_produto σ (fun r => X (t - r)) _ _ s (hσ s hs) hXr)
    refine hP.congr_deriv ?_
    rw [Matrix.mul_neg, Matrix.trace_add, Matrix.trace_neg, Matrix.trace_mul_comm (lind H L (σ s)),
      o_dual_e_o_transposto_pelo_traco, Matrix.trace_mul_comm (σ s)]
    ring
  have hcont : ContinuousOn g (Set.Icc 0 t) :=
    fun s hs => (hg s hs.1).continuousAt.continuousWithinAt
  have hderiv : ∀ x ∈ Set.Ico (0 : ℝ) t, HasDerivWithinAt g 0 (Set.Ici x) x :=
    fun x hx => (hg x hx.1).hasDerivWithinAt
  have hc := constant_of_has_deriv_right_zero hcont hderiv t ⟨ht, le_refl t⟩
  simpa [g] using hc

end TGLExt.ANormaPesadaDoEstadoFiel
