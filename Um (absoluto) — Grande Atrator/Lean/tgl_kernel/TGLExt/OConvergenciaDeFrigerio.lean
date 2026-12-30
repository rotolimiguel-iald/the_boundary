import Mathlib.LinearAlgebra.Eigenspace.Triangularizable
import Mathlib.Analysis.Complex.Polynomial.Basic
import Mathlib.Topology.MetricSpace.Sequences
import TGLExt.ANormaPesadaDoEstadoFiel

/-!
# A convergência de Frigerio: saltos quaisquer, estado fiel, sem esconderijo

`AConvergenciaSemEsconderijo` prova, com o Hamiltoniano e os saltos autoadjuntos, que toda solução
tende a `(tr σ(0)/n)·1`. Aqui o mesmo caminho (LaSalle: a medida não cresce, o limite é realizado
por uma solução invariante, a solução invariante comuta com os saltos e os adjuntos) é percorrido
na imagem de Heisenberg, com a norma pesada por um estado estacionário fiel `ρ`
(`ANormaPesadaDoEstadoFiel`). Os saltos podem ser QUAISQUER: não se pede `Lᴴ = L`.

* ★ `o_autovetor_do_comutador_e_escalar` (o de `OAutovetorDoComutador`, sem `Lᴴ = L`): com
  `Hᴴ = H` e sem esconderijo, um autovetor de `[H, ·]` que comuta com cada salto e com o adjunto de
  cada salto é múltiplo de `1`.
* ★ `os_iterados_pesados_obrigam_zero` (o de `OsComutadoresIterados`, pesado): com `Hᴴ = H`, sem
  esconderijo e `tr ρ = 1`, se todos os iterados `[H, ·]ⁿ Z` têm média nula no estado e comutam
  com `L k` e `(L k)ᴴ`, então `Z = 0`.
* ★★ `o_limite_pesado_e_invariante` (o de `OLimiteInvariante`, pesado),
  `a_norma_pesada_constante_obriga_o_comutante` (o de `ANormaConstante`, pesado),
  `o_dual_no_comutante_dos_saltos`, `os_iterados_ao_longo_da_solucao_invariante`.
* ★★★ `a_media_nula_tende_a_zero` (o de `OTracoNuloTendeAZero`, pesado) e
  `frigerio_na_imagem_de_heisenberg`: com `H = Hᴴ`, `ρ` fiel, `tr ρ = 1`, `lind ρ = 0` e sem
  esconderijo, toda solução de `X' = lindDual X` tende a `tr(X(0)·ρ)·1`, entrada a entrada.
* ★★★★ `frigerio_spohn`: com `H = Hᴴ`, saltos QUAISQUER, `ρ` fiel, `tr ρ = 1`, `lind ρ = 0` e sem
  esconderijo, toda solução de `σ' = lind σ` tende a `tr σ(0)·ρ`, entrada a entrada
  [KNOWN: Spohn 1977; Frigerio 1978].
* ★★★★ `com_estado_fiel_converge_sse_sem_esconderijo`: com `H = Hᴴ`, havendo estado estacionário
  fiel `ρ` de traço um, toda solução tende a `tr σ(0)·ρ` SE E SOMENTE SE não há esconderijo.

Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OConvergenciaDeFrigerio

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OAtratorSemEsconderijo
open TGLExt.ABaseDaConvergencia TGLExt.ANormaPesadaDoEstadoFiel
open scoped ComplexOrder

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-! ## 1. O autovetor do comutador, sem `Lᴴ = L` -/

/-- ★ Com `Hᴴ = H` e sem esconderijo, um autovetor de `[H, ·]` que comuta com cada salto e com o
    adjunto de cada salto é múltiplo de `1`. -/
theorem o_autovetor_do_comutador_e_escalar (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (Y : Matrix ι ι ℂ) (θ : ℂ)
    (hY : H * Y - Y * H = θ • Y) (hYL : ∀ k, L k * Y = Y * L k)
    (hYLa : ∀ k, (L k)ᴴ * Y = Y * (L k)ᴴ) :
    ∃ c : ℂ, Y = c • (1 : Matrix ι ι ℂ) := by
  by_cases hY0 : Y = 0
  · exact ⟨0, by simp [hY0]⟩
  have htr : trace (Yᴴ * Y) ≠ 0 := by
    intro h
    exact hY0 (Matrix.trace_conjTranspose_mul_self_eq_zero_iff.mp h)
  have hYa : H * Yᴴ - Yᴴ * H = (-star θ) • Yᴴ := by
    have h := congrArg conjTranspose hY
    simp only [conjTranspose_sub, conjTranspose_mul, conjTranspose_smul, hH] at h
    rw [← neg_sub, h, neg_smul]
  have hprodH : H * (Yᴴ * Y) - (Yᴴ * Y) * H = (θ - star θ) • (Yᴴ * Y) := by
    calc
      H * (Yᴴ * Y) - (Yᴴ * Y) * H =
          (H * Yᴴ - Yᴴ * H) * Y + Yᴴ * (H * Y - Y * H) := by
        simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_assoc]
        abel
      _ = (-star θ) • Yᴴ * Y + Yᴴ * (θ • Y) := by rw [hYa, hY]
      _ = (θ - star θ) • (Yᴴ * Y) := by
        simp only [Matrix.smul_mul, Matrix.mul_smul]
        module
  have hθ : θ = star θ := by
    have h := congrArg trace hprodH
    rw [Matrix.trace_sub, Matrix.trace_mul_comm H (Yᴴ * Y), sub_self,
      Matrix.trace_smul, smul_eq_mul] at h
    have hz : (θ - star θ) * trace (Yᴴ * Y) = 0 := h.symm
    exact sub_eq_zero.mp ((mul_eq_zero.mp hz).resolve_right htr)
  have hθdiff : θ - star θ = 0 := sub_eq_zero.mpr hθ
  have hprodH0 : (Yᴴ * Y) * H = H * (Yᴴ * Y) := by
    have hz : H * (Yᴴ * Y) - (Yᴴ * Y) * H = 0 :=
      hprodH.trans (by rw [hθdiff, zero_smul])
    exact (sub_eq_zero.mp hz).symm
  have hYaL : ∀ k, Yᴴ * L k = L k * Yᴴ := by
    intro k
    have h := congrArg conjTranspose (hYLa k)
    simpa only [conjTranspose_mul, conjTranspose_conjTranspose] using h
  have hYaLa : ∀ k, Yᴴ * (L k)ᴴ = (L k)ᴴ * Yᴴ := by
    intro k
    have h := congrArg conjTranspose (hYL k)
    simpa only [conjTranspose_mul] using h
  have hprodNo : NoComutante H L (Yᴴ * Y) := by
    refine ⟨hprodH0, fun k => ⟨?_, ?_⟩⟩
    · calc
        (Yᴴ * Y) * L k = Yᴴ * (Y * L k) := Matrix.mul_assoc _ _ _
        _ = Yᴴ * (L k * Y) := by rw [← hYL k]
        _ = (Yᴴ * L k) * Y := (Matrix.mul_assoc _ _ _).symm
        _ = (L k * Yᴴ) * Y := by rw [hYaL k]
        _ = L k * (Yᴴ * Y) := Matrix.mul_assoc _ _ _
    · calc
        (Yᴴ * Y) * (L k)ᴴ = Yᴴ * (Y * (L k)ᴴ) := Matrix.mul_assoc _ _ _
        _ = Yᴴ * ((L k)ᴴ * Y) := by rw [← hYLa k]
        _ = (Yᴴ * (L k)ᴴ) * Y := (Matrix.mul_assoc _ _ _).symm
        _ = ((L k)ᴴ * Yᴴ) * Y := by rw [hYaLa k]
        _ = (L k)ᴴ * (Yᴴ * Y) := Matrix.mul_assoc _ _ _
  obtain ⟨c, hc⟩ := hS (Yᴴ * Y) hprodNo
  have hc0 : c ≠ 0 := by
    intro h0
    apply htr
    rw [hc, h0, zero_smul, Matrix.trace_zero]
  have hleft : (c⁻¹ • Yᴴ) * Y = 1 := by
    rw [Matrix.smul_mul, hc, smul_smul, inv_mul_cancel₀ hc0, one_smul]
  have hright : Y * (c⁻¹ • Yᴴ) = 1 := mul_eq_one_comm.mp hleft
  have hYY : Y * Yᴴ = c • (1 : Matrix ι ι ℂ) := by
    have h := congrArg (fun A : Matrix ι ι ℂ => c • A) hright
    simpa only [Matrix.mul_smul, smul_smul, mul_inv_cancel₀ hc0, one_smul] using h
  have e1 : trace (Yᴴ * (H * Y)) = c * trace H := by
    calc
      trace (Yᴴ * (H * Y)) = trace (Y * (Yᴴ * H)) := Matrix.trace_mul_cycle' Yᴴ H Y
      _ = trace ((Y * Yᴴ) * H) := by rw [Matrix.mul_assoc]
      _ = trace ((c • 1) * H) := by rw [hYY]
      _ = c * trace H := by
        simp only [Matrix.smul_mul, Matrix.one_mul, Matrix.trace_smul, smul_eq_mul]
  have e2 : trace (Yᴴ * (Y * H)) = c * trace H := by
    calc
      trace (Yᴴ * (Y * H)) = trace (H * (Yᴴ * Y)) := Matrix.trace_mul_cycle' Yᴴ Y H
      _ = trace (H * (c • 1)) := by rw [hc]
      _ = c * trace H := by
        simp only [Matrix.mul_smul, Matrix.mul_one, Matrix.trace_smul, smul_eq_mul]
  have hθ0 : θ = 0 := by
    have h := congrArg (fun A : Matrix ι ι ℂ => trace (Yᴴ * A)) hY
    simp only [Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.trace_smul,
      smul_eq_mul] at h
    rw [e1, e2, sub_self] at h
    exact (mul_eq_zero.mp h.symm).resolve_right htr
  have hYH : Y * H = H * Y := by
    rw [hθ0, zero_smul] at hY
    exact (sub_eq_zero.mp hY).symm
  exact hS Y ⟨hYH, fun k => ⟨(hYL k).symm, (hYLa k).symm⟩⟩

/-! ## 2. Os iterados com média nula no estado -/

/-- ★ Com `Hᴴ = H`, sem esconderijo e `tr ρ = 1`: se todos os iterados `[H, ·]ⁿ Z` têm média nula
    no estado e comutam com os saltos e os adjuntos, então `Z = 0`. -/
theorem os_iterados_pesados_obrigam_zero (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ)
    (hρt : trace ρ = 1) (Z : Matrix ι ι ℂ)
    (hc : ∀ n : ℕ, trace ((comutadorL H ^ n) Z * ρ) = 0 ∧
      ∀ k, L k * (comutadorL H ^ n) Z = (comutadorL H ^ n) Z * L k ∧
        (L k)ᴴ * (comutadorL H ^ n) Z = (comutadorL H ^ n) Z * (L k)ᴴ) : Z = 0 := by
  let M : Submodule ℂ (Matrix ι ι ℂ) := {
    carrier := {Y | ∀ n : ℕ, trace ((comutadorL H ^ n) Y * ρ) = 0 ∧
      ∀ k, L k * (comutadorL H ^ n) Y = (comutadorL H ^ n) Y * L k ∧
        (L k)ᴴ * (comutadorL H ^ n) Y = (comutadorL H ^ n) Y * (L k)ᴴ}
    zero_mem' := by
      intro n
      simp
    add_mem' := by
      intro X Y hX hY n
      refine ⟨?_, fun k => ⟨?_, ?_⟩⟩
      · rw [map_add, Matrix.add_mul, Matrix.trace_add, (hX n).1, (hY n).1, add_zero]
      · simp only [map_add, Matrix.mul_add, Matrix.add_mul, ((hX n).2 k).1, ((hY n).2 k).1]
      · simp only [map_add, Matrix.mul_add, Matrix.add_mul, ((hX n).2 k).2, ((hY n).2 k).2]
    smul_mem' := by
      intro c X hX n
      refine ⟨?_, fun k => ⟨?_, ?_⟩⟩
      · rw [map_smul, Matrix.smul_mul, Matrix.trace_smul, (hX n).1, smul_zero]
      · simp only [map_smul, Matrix.mul_smul, Matrix.smul_mul, ((hX n).2 k).1]
      · simp only [map_smul, Matrix.mul_smul, Matrix.smul_mul, ((hX n).2 k).2] }
  have hZM : Z ∈ M := hc
  have hstab : ∀ X ∈ M, comutadorL H X ∈ M := by
    intro X hX n
    have h := hX (n + 1)
    simpa only [pow_succ, Module.End.mul_apply] using h
  have hMbot : M = ⊥ := by
    by_contra hM
    letI : Nontrivial M := Submodule.nontrivial_iff_ne_bot.mpr hM
    let A : Module.End ℂ M := LinearMap.restrict (comutadorL H) hstab
    obtain ⟨θ, hθ⟩ := Module.End.exists_eigenvalue A
    obtain ⟨Y, hY⟩ := hθ.exists_hasEigenvector
    have hY0 : (Y : Matrix ι ι ℂ) ≠ 0 := by
      intro h0
      exact hY.2 (Subtype.ext h0)
    have hYe : comutadorL H (Y : Matrix ι ι ℂ) = θ • (Y : Matrix ι ι ℂ) := by
      have h := congrArg (fun x : M => (x : Matrix ι ι ℂ)) hY.apply_eq_smul
      exact h
    have hYmem : ∀ n : ℕ, trace ((comutadorL H ^ n) (Y : Matrix ι ι ℂ) * ρ) = 0 ∧
        ∀ k, L k * (comutadorL H ^ n) (Y : Matrix ι ι ℂ) =
          (comutadorL H ^ n) (Y : Matrix ι ι ℂ) * L k ∧
          (L k)ᴴ * (comutadorL H ^ n) (Y : Matrix ι ι ℂ) =
          (comutadorL H ^ n) (Y : Matrix ι ι ℂ) * (L k)ᴴ := Y.property
    obtain ⟨c, hcY⟩ := o_autovetor_do_comutador_e_escalar H hH L hS (Y : Matrix ι ι ℂ) θ
      (by simpa only [comutadorL_apply] using hYe)
      (fun k => by simpa using ((hYmem 0).2 k).1)
      (fun k => by simpa using ((hYmem 0).2 k).2)
    have hYtr : trace ((Y : Matrix ι ι ℂ) * ρ) = 0 := by
      simpa using (hYmem 0).1
    rw [hcY, Matrix.smul_mul, Matrix.one_mul, Matrix.trace_smul, hρt, smul_eq_mul,
      mul_one] at hYtr
    exact hY0 (by rw [hcY, hYtr, zero_smul])
  rw [hMbot] at hZM
  exact (Submodule.mem_bot ℂ).mp hZM

/-! ## 3. O limite invariante e a norma constante -/

/-- Uma função nula em `[0, ∞)` tem derivada nula ali. -/
theorem derivada_nula_onde_e_zero (f : ℝ → ℂ) (f' : ℂ) (t : ℝ) (ht : 0 ≤ t)
    (h0 : ∀ r, 0 ≤ r → f r = 0) (hf : HasDerivAt f f' t) : f' = 0 := by
  have hc : HasDerivWithinAt f 0 (Set.Ici 0) t := by
    have h := (hasDerivAt_const t (0 : ℂ)).hasDerivWithinAt (s := Set.Ici 0)
    exact h.congr (fun r hr => h0 r hr) (h0 t ht)
  exact UniqueDiffWithinAt.eq_deriv (Set.Ici 0) (uniqueDiffOn_Ici 0 t ht) hf.hasDerivWithinAt hc

/-- Uma função real constante em `[0, ∞)` tem derivada nula ali. -/
theorem derivada_nula_onde_e_constante (f : ℝ → ℝ) (f' : ℝ) (t : ℝ) (ht : 0 ≤ t)
    (h0 : ∀ r, 0 ≤ r → f r = f 0) (hf : HasDerivAt f f' t) : f' = 0 := by
  have hc : HasDerivWithinAt f 0 (Set.Ici 0) t := by
    have h := (hasDerivAt_const t (f 0)).hasDerivWithinAt (s := Set.Ici 0)
    exact h.congr (fun r hr => h0 r hr) (h0 t ht)
  exact UniqueDiffWithinAt.eq_deriv (Set.Ici 0) (uniqueDiffOn_Ici 0 t ht) hf.hasDerivWithinAt hc

theorem continuous_conjTranspose_matriz :
    Continuous (fun A : Matrix ι ι ℂ => Aᴴ) := continuous_id.matrix_conjTranspose

theorem continuous_traco_contra (ρ : Matrix ι ι ℂ) :
    Continuous (fun A : Matrix ι ι ℂ => trace (A * ρ)) :=
  (continuous_id.matrix_mul continuous_const).matrix_trace

/-- ★★ O LIMITE PESADO É INVARIANTE: com `Hᴴ = H`, `ρ` fiel e `lind H L ρ = 0`, para toda solução
    de Heisenberg `X` há uma solução de Heisenberg `z` com a mesma média no estado, normas pesadas
    de `z t` e de `(z t)ᴴ` constantes em `[0, ∞)`, e `normaP ρ (X t) → normaP ρ (z 0)`. -/
theorem o_limite_pesado_e_invariante (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hst : lind H L ρ = 0)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) :
    ∃ z : ℝ → Matrix ι ι ℂ, SolucaoDual H L z ∧ trace (z 0 * ρ) = trace (X 0 * ρ) ∧
      (∀ t, 0 ≤ t → normaP ρ (z t) = normaP ρ (z 0)) ∧
      (∀ t, 0 ≤ t → normaP ρ ((z t)ᴴ) = normaP ρ ((z 0)ᴴ)) ∧
      Tendsto (fun t => normaP ρ (X t)) atTop (𝓝 (normaP ρ (z 0))) := by
  obtain ⟨hmono, l, hl⟩ :=
    a_norma_pesada_nao_cresce_e_tem_limite H hH L ρ hρ.posSemidef hst X hX
  have hXa := o_adjunto_da_solucao_e_solucao H hH L X hX
  obtain ⟨-, l', hl'⟩ :=
    a_norma_pesada_nao_cresce_e_tem_limite H hH L ρ hρ.posSemidef hst _ hXa
  obtain ⟨c, Mx, hc, hcM⟩ := a_norma_pesada_e_equivalente hρ
  have hnn : 0 ≤ normaP ρ (X 0) / c := div_nonneg (normaP_nonneg hρ.posSemidef _) hc.le
  let u : ℕ → (ι → ι → ℂ) := fun n => X (n : ℝ)
  have hu : ∀ n, u n ∈ Metric.closedBall (0 : ι → ι → ℂ) (Real.sqrt (normaP ρ (X 0) / c)) := by
    intro n
    rw [Metric.mem_closedBall, dist_zero_right]
    apply (Real.le_sqrt (norm_nonneg _) hnn).mpr
    rw [le_div_iff₀ hc, mul_comm]
    exact ((hcM (u n)).1).trans (hmono 0 (n : ℝ) le_rfl (Nat.cast_nonneg n))
  obtain ⟨Z, _, φ, hφ, hZ⟩ := tendsto_subseq_of_bounded (x := u)
    (s := Metric.closedBall (0 : ι → ι → ℂ) (Real.sqrt (normaP ρ (X 0) / c)))
    Metric.isBounded_closedBall hu
  have hZentry : ∀ p q, Tendsto (fun j => X (φ j : ℝ) p q) atTop (𝓝 (Z p q)) := by
    have h := (o_limite_e_entrada_a_entrada atTop (u ∘ φ) Z).mp hZ
    intro p q
    simpa only [u, Function.comp_apply] using h p q
  obtain ⟨z, hz0, hzd, -⟩ := a_imagem_de_heisenberg_e_bem_posta H L Z
  have hz : SolucaoDual H L z := fun s _ p q => hzd s p q
  let x' : ℕ → ℝ → Matrix ι ι ℂ := fun j r => X ((φ j : ℝ) + r)
  have hx' : ∀ j s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => x' j r p q)
      (lindDualL H L (x' j s) p q) s := by
    intro j s hs p q
    simpa only [x', lindDualL_apply] using
      a_solucao_deslocada H L X hX (φ j : ℝ) (Nat.cast_nonneg _) s hs p q
  have hz' : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => z r p q) (lindDualL H L (z s) p q) s := by
    intro s _ p q
    simpa only [lindDualL_apply] using hzd s p q
  have h0' : ∀ p q, Tendsto (fun j => x' j 0 p q) atTop (𝓝 (z 0 p q)) := by
    intro p q
    simpa only [x', add_zero, hz0] using hZentry p q
  have hmat : ∀ t, 0 ≤ t → Tendsto (fun j => x' j t) atTop (𝓝 (z t)) := by
    intro t ht
    exact (o_limite_e_entrada_a_entrada atTop (fun j => x' j t) (z t)).mpr
      (as_solucoes_acompanham_os_inicios atTop (lindDualL H L) x' z hx' hz' h0' t ht)
  have htime : ∀ t : ℝ, Tendsto (fun j => (φ j : ℝ) + t) atTop atTop := by
    intro t
    have hφ' : Tendsto (fun j => (φ j : ℝ)) atTop atTop :=
      tendsto_natCast_atTop_atTop.comp hφ.tendsto_atTop
    exact tendsto_atTop_add_const_right _ _ hφ'
  have hN : ∀ t, 0 ≤ t → normaP ρ (z t) = l := by
    intro t ht
    have h1 : Tendsto (fun j => normaP ρ (x' j t)) atTop (𝓝 (normaP ρ (z t))) :=
      ((continuous_normaP ρ).tendsto (z t)).comp (hmat t ht)
    have h2 : Tendsto (fun j => normaP ρ (x' j t)) atTop (𝓝 l) := hl.comp (htime t)
    exact tendsto_nhds_unique h1 h2
  have hNa : ∀ t, 0 ≤ t → normaP ρ ((z t)ᴴ) = l' := by
    intro t ht
    have h1 : Tendsto (fun j => normaP ρ ((x' j t)ᴴ)) atTop (𝓝 (normaP ρ ((z t)ᴴ))) :=
      ((continuous_normaP ρ).tendsto ((z t)ᴴ)).comp
        ((continuous_conjTranspose_matriz.tendsto (z t)).comp (hmat t ht))
    have h2 : Tendsto (fun j => normaP ρ ((x' j t)ᴴ)) atTop (𝓝 l') := hl'.comp (htime t)
    exact tendsto_nhds_unique h1 h2
  have htrZ : Tendsto (fun j => trace (x' j 0 * ρ)) atTop (𝓝 (trace (z 0 * ρ))) :=
    ((continuous_traco_contra ρ).tendsto (z 0)).comp (hmat 0 le_rfl)
  have htrc : Tendsto (fun j => trace (x' j 0 * ρ)) atTop (𝓝 (trace (X 0 * ρ))) := by
    have heq : (fun j => trace (x' j 0 * ρ)) = fun _ => trace (X 0 * ρ) := funext (fun j =>
      a_media_no_estado_se_conserva H L ρ hst X hX _ (by positivity))
    rw [heq]
    exact tendsto_const_nhds
  refine ⟨z, hz, tendsto_nhds_unique htrZ htrc, fun t ht => ?_, fun t ht => ?_, ?_⟩
  · rw [hN t ht, hN 0 le_rfl]
  · rw [hNa t ht, hNa 0 le_rfl]
  · rw [hN 0 le_rfl]
    exact hl

/-- ★★ A NORMA PESADA CONSTANTE OBRIGA O COMUTANTE: com `Hᴴ = H`, `ρ` fiel e `lind H L ρ = 0`, se
    `z` é solução de Heisenberg e as normas pesadas de `z t` e de `(z t)ᴴ` não se movem em
    `[0, ∞)`, então `z t` comuta com cada salto e com o adjunto de cada salto, em todo `t ≥ 0`. -/
theorem a_norma_pesada_constante_obriga_o_comutante (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hst : lind H L ρ = 0)
    (z : ℝ → Matrix ι ι ℂ) (hz : SolucaoDual H L z)
    (hc : ∀ t, 0 ≤ t → normaP ρ (z t) = normaP ρ (z 0))
    (hca : ∀ t, 0 ≤ t → normaP ρ ((z t)ᴴ) = normaP ρ ((z 0)ᴴ)) :
    ∀ t, 0 ≤ t → ∀ k, L k * z t = z t * L k ∧ (L k)ᴴ * z t = z t * (L k)ᴴ := by
  have zero_do_salto : ∀ (w : ℝ → Matrix ι ι ℂ), SolucaoDual H L w →
      (∀ t, 0 ≤ t → normaP ρ (w t) = normaP ρ (w 0)) →
      ∀ t, 0 ≤ t → ∀ k, L k * w t - w t * L k = 0 := by
    intro w hw hwc t ht k
    have hd := a_derivada_da_norma_pesada H hH L ρ hst w hw t ht
    have hz0 := derivada_nula_onde_e_constante _ _ t ht hwc hd
    have hsum : (∑ j, normaP ρ (L j * w t - w t * L j)) = 0 := neg_eq_zero.mp hz0
    exact (normaP_eq_zero hρ _).mp ((Finset.sum_eq_zero_iff_of_nonneg
      (fun j _ => normaP_nonneg hρ.posSemidef _)).mp hsum k (Finset.mem_univ k))
  have h1 := zero_do_salto z hz hc
  have h2 := zero_do_salto (fun r => (z r)ᴴ) (o_adjunto_da_solucao_e_solucao H hH L z hz) hca
  intro t ht k
  refine ⟨sub_eq_zero.mp (h1 t ht k), ?_⟩
  have h := sub_eq_zero.mp (h2 t ht k)
  have h' := congrArg conjTranspose h
  simpa only [conjTranspose_mul, conjTranspose_conjTranspose] using h'.symm

/-! ## 4. No comutante dos saltos, o dual é o comutador -/

/-- Se `X` comuta com cada salto e com o adjunto de cada salto, `lindDual X = i·[H, X]`. -/
theorem o_dual_no_comutante_dos_saltos (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) (h1 : ∀ k, L k * X = X * L k) (h2 : ∀ k, (L k)ᴴ * X = X * (L k)ᴴ) :
    lindDual H L X = Complex.I • comutadorL H X := by
  have hk : ∀ k, dualDe (L k) X = 0 := by
    intro k
    unfold dualDe
    have a1 : (L k)ᴴ * X * L k = (L k)ᴴ * L k * X := by
      rw [Matrix.mul_assoc, ← h1 k, ← Matrix.mul_assoc]
    have a2 : X * ((L k)ᴴ * L k) = (L k)ᴴ * L k * X := by
      rw [← Matrix.mul_assoc, ← h2 k, Matrix.mul_assoc, ← h1 k, ← Matrix.mul_assoc]
    rw [a1, a2]
    module
  unfold lindDual
  rw [Finset.sum_eq_zero (fun k _ => hk k), add_zero, comutadorL_apply]

/-- ★★ Com `lind H L ρ = 0`: se a solução de Heisenberg `z` comuta com os saltos e os adjuntos em
    todo `t ≥ 0` e `tr(z 0 · ρ) = 0`, então todos os iterados `[H, ·]ⁿ (z t)` comutam com os saltos
    e os adjuntos e têm média nula no estado, em todo `t ≥ 0`. -/
theorem os_iterados_ao_longo_da_solucao_invariante (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hst : lind H L ρ = 0)
    (z : ℝ → Matrix ι ι ℂ) (hz : SolucaoDual H L z)
    (hcomm : ∀ t, 0 ≤ t → ∀ k, L k * z t = z t * L k ∧ (L k)ᴴ * z t = z t * (L k)ᴴ)
    (htr : trace (z 0 * ρ) = 0) :
    ∀ (n : ℕ) (t : ℝ), 0 ≤ t → trace ((comutadorL H ^ n) (z t) * ρ) = 0 ∧
      ∀ k, L k * (comutadorL H ^ n) (z t) = (comutadorL H ^ n) (z t) * L k ∧
        (L k)ᴴ * (comutadorL H ^ n) (z t) = (comutadorL H ^ n) (z t) * (L k)ᴴ := by
  intro n
  induction n with
  | zero =>
    intro t ht
    refine ⟨?_, fun k => ?_⟩
    · simpa using (a_media_no_estado_se_conserva H L ρ hst z hz t ht).trans htr
    · simpa using hcomm t ht k
  | succ n ih =>
    intro t ht
    let y : ℝ → Matrix ι ι ℂ := fun r => (comutadorL H ^ n) (z r)
    let D : Matrix ι ι ℂ := (comutadorL H ^ n) (lindDual H L (z t))
    have hy : ∀ p q, HasDerivAt (fun r => y r p q) (D p q) t := by
      intro p q
      simpa only [y, D] using
        a_imagem_linear_deriva (comutadorL H ^ n) z (lindDual H L (z t)) t (hz t ht) p q
    have hD : D = Complex.I • (comutadorL H ^ (n + 1)) (z t) := by
      dsimp [D]
      rw [o_dual_no_comutante_dos_saltos H L (z t) (fun k => (hcomm t ht k).1)
        (fun k => (hcomm t ht k).2), map_smul, pow_succ, Module.End.mul_apply]
    have hI : Complex.I ≠ 0 := Complex.I_ne_zero
    -- o vínculo linear passa à derivada
    have vinculo : ∀ A : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ, (∀ r, 0 ≤ r → A (y r) = 0) →
        A D = 0 := by
      intro A hA
      ext p q
      have hd := a_imagem_linear_deriva A y D t hy p q
      exact derivada_nula_onde_e_zero _ _ t ht
        (fun r hr => by rw [hA r hr]; rfl) hd
    refine ⟨?_, fun k => ⟨?_, ?_⟩⟩
    · have hd := deriva_traco_contra y D ρ t hy
      have h0 := derivada_nula_onde_e_zero _ _ t ht (fun r hr => (ih r hr).1) hd
      rw [hD, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul] at h0
      exact (mul_eq_zero.mp h0).resolve_left hI
    · have h0 := vinculo (LinearMap.mulLeft ℂ (L k) - LinearMap.mulRight ℂ (L k))
        (fun r hr => by
          simp only [LinearMap.sub_apply, LinearMap.mulLeft_apply, LinearMap.mulRight_apply]
          exact sub_eq_zero.mpr (((ih r hr).2 k).1))
      simp only [LinearMap.sub_apply, LinearMap.mulLeft_apply, LinearMap.mulRight_apply,
        hD, Matrix.mul_smul, Matrix.smul_mul] at h0
      exact smul_right_injective _ hI (sub_eq_zero.mp h0)
    · have h0 := vinculo (LinearMap.mulLeft ℂ (L k)ᴴ - LinearMap.mulRight ℂ (L k)ᴴ)
        (fun r hr => by
          simp only [LinearMap.sub_apply, LinearMap.mulLeft_apply, LinearMap.mulRight_apply]
          exact sub_eq_zero.mpr (((ih r hr).2 k).2))
      simp only [LinearMap.sub_apply, LinearMap.mulLeft_apply, LinearMap.mulRight_apply,
        hD, Matrix.mul_smul, Matrix.smul_mul] at h0
      exact smul_right_injective _ hI (sub_eq_zero.mp h0)

/-! ## 5. Frigerio na imagem de Heisenberg -/

theorem entrada_menor_que_norma (Y : ι → ι → ℂ) (p q : ι) : ‖Y p q‖ ≤ ‖Y‖ :=
  (norm_le_pi_norm (Y p) q).trans (norm_le_pi_norm Y p)

/-- ★★★ MÉDIA NULA TENDE A ZERO: com `Hᴴ = H`, `ρ` estacionário fiel de traço um e sem
    esconderijo, toda solução de Heisenberg de média nula no estado tende a zero, entrada a
    entrada. -/
theorem a_media_nula_tende_a_zero (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef)
    (hρt : trace ρ = 1) (hst : lind H L ρ = 0) (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X)
    (h0 : trace (X 0 * ρ) = 0) (p q : ι) : Tendsto (fun t => X t p q) atTop (𝓝 0) := by
  obtain ⟨z, hz, hztr, hzc, hzca, hlim⟩ := o_limite_pesado_e_invariante H hH L ρ hρ hst X hX
  have hcomm := a_norma_pesada_constante_obriga_o_comutante H hH L ρ hρ hst z hz hzc hzca
  have hit := os_iterados_ao_longo_da_solucao_invariante H L ρ hst z hz hcomm (hztr.trans h0)
  have hz0 : z 0 = 0 := os_iterados_pesados_obrigam_zero H hH L hS ρ hρt (z 0)
    (fun n => hit n 0 le_rfl)
  rw [hz0, normaP_zero] at hlim
  obtain ⟨c, Mx, hc, hcM⟩ := a_norma_pesada_e_equivalente hρ
  have hsq : Tendsto (fun t => Real.sqrt (normaP ρ (X t) / c)) atTop (𝓝 0) := by
    have h := (hlim.div_const c).sqrt
    simpa using h
  refine tendsto_zero_iff_norm_tendsto_zero.mpr
    (squeeze_zero (fun t => norm_nonneg _) (fun t => ?_) hsq)
  refine (entrada_menor_que_norma (X t) p q).trans ?_
  apply (Real.le_sqrt (norm_nonneg _) (div_nonneg (normaP_nonneg hρ.posSemidef _) hc.le)).mpr
  rw [le_div_iff₀ hc, mul_comm]
  exact (hcM (X t)).1

/-- ★★★ FRIGERIO NA IMAGEM DE HEISENBERG: com `Hᴴ = H`, `ρ` estacionário fiel de traço um e sem
    esconderijo, toda solução de `X' = lindDual X` tende a `tr(X(0)·ρ)·1`, entrada a entrada. -/
theorem frigerio_na_imagem_de_heisenberg (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef)
    (hρt : trace ρ = 1) (hst : lind H L ρ = 0) (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X)
    (p q : ι) :
    Tendsto (fun t => X t p q) atTop (𝓝 ((trace (X 0 * ρ) • (1 : Matrix ι ι ℂ)) p q)) := by
  set c : ℂ := trace (X 0 * ρ) with hcdef
  let Y : ℝ → Matrix ι ι ℂ := fun t => X t - c • 1
  have hY : SolucaoDual H L Y := by
    intro s hs p' q'
    have h := (hX s hs p' q').sub_const ((c • (1 : Matrix ι ι ℂ)) p' q')
    have heq : lindDual H L (Y s) = lindDual H L (X s) := by
      change lindDualL H L (X s - c • 1) = lindDualL H L (X s)
      rw [map_sub, map_smul]
      simp only [lindDualL_apply, lind_um_dual_da_identidade, smul_zero, sub_zero]
    simpa only [Y, Matrix.sub_apply, heq] using h
  have hY0 : trace (Y 0 * ρ) = 0 := by
    simp only [Y, Matrix.sub_mul, Matrix.trace_sub, Matrix.smul_mul, Matrix.one_mul,
      Matrix.trace_smul, hρt, smul_eq_mul, mul_one, hcdef, sub_self]
  have h := (a_media_nula_tende_a_zero H hH L hS ρ hρ hρt hst Y hY hY0 p q).add_const
    ((c • (1 : Matrix ι ι ℂ)) p q)
  simpa only [Y, Matrix.sub_apply, sub_add_cancel, zero_add] using h

/-! ## 6. Frigerio na imagem de Schrödinger -/

/-- ★★★★ FRIGERIO–SPOHN (finito): `H` autoadjunto, saltos QUAISQUER, `ρ` estacionário fiel de
    traço um, sem esconderijo ⇒ toda solução de `σ' = lind σ` tende a `tr σ(0)·ρ`. -/
theorem frigerio_spohn (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hρt : trace ρ = 1)
    (hst : lind H L ρ = 0) (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop (𝓝 ((trace (σ 0) • ρ) p q)) := by
  obtain ⟨X, hX0, hXd, -⟩ := a_imagem_de_heisenberg_e_bem_posta H L (Matrix.single q p (1 : ℂ))
  have hX : SolucaoDual H L X := fun s _ p' q' => hXd s p' q'
  have hent : ∀ t, 0 ≤ t → σ t p q = trace (σ 0 * X t) := by
    intro t ht
    rw [← a_dualidade_das_imagens H L σ hσ X hXd t ht, hX0, Matrix.trace_mul_single]
    simp
  have hlimX : Tendsto X atTop (𝓝 (trace (X 0 * ρ) • (1 : Matrix ι ι ℂ))) :=
    (o_limite_e_entrada_a_entrada atTop X _).mpr
      (fun p' q' => frigerio_na_imagem_de_heisenberg H hH L hS ρ hρ hρt hst X hX p' q')
  have hcont : Continuous (fun A : Matrix ι ι ℂ => trace (σ 0 * A)) :=
    (continuous_const.matrix_mul continuous_id).matrix_trace
  have h := (hcont.tendsto _).comp hlimX
  have hval : trace (σ 0 * (trace (X 0 * ρ) • (1 : Matrix ι ι ℂ))) = (trace (σ 0) • ρ) p q := by
    rw [hX0, Matrix.trace_single_mul, Matrix.mul_smul, Matrix.mul_one, Matrix.trace_smul,
      Matrix.smul_apply]
    simp [smul_eq_mul, mul_comm]
  rw [hval] at h
  refine h.congr' ?_
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
  exact (hent t ht).symm

/-- ★★★★ Havendo estado estacionário fiel `ρ` de traço um: toda solução tende a `tr σ(0)·ρ`
    SE E SOMENTE SE não há esconderijo. -/
theorem com_estado_fiel_converge_sse_sem_esconderijo (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hρt : trace ρ = 1)
    (hst : lind H L ρ = 0) :
    (∀ σ : ℝ → Matrix ι ι ℂ, Solucao H L σ → ∀ p q,
      Tendsto (fun t => σ t p q) atTop (𝓝 ((trace (σ 0) • ρ) p q))) ↔ SemEsconderijo H L := by
  refine ⟨fun hconv X hX => ?_, fun hS σ hσ p q => frigerio_spohn H hH L hS ρ hρ hρt hst σ hσ p q⟩
  have hXρ : lind H L (X * ρ) = 0 := by
    rw [o_comutante_leva_estacionario_em_estacionario H L X ρ hX, hst, Matrix.mul_zero]
  have hsol : Solucao H L (fun _ => X * ρ) := by
    intro s _ p q
    rw [hXρ]
    simpa using hasDerivAt_const s ((X * ρ) p q)
  have heq : X * ρ = trace (X * ρ) • ρ := by
    ext p q
    exact tendsto_nhds_unique tendsto_const_nhds (hconv _ hsol p q)
  refine ⟨trace (X * ρ), ?_⟩
  have h0 : (X - trace (X * ρ) • (1 : Matrix ι ι ℂ)) * ρ = 0 := by
    rw [Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul, ← heq, sub_self]
  exact sub_eq_zero.mp ((hρ.isUnit.mul_left_eq_zero).mp h0)

end TGLExt.OConvergenciaDeFrigerio
