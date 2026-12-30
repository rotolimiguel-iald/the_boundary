import TGLExt.OTracoDaSolucao
import TGLExt.ANormaTemLimite
import Mathlib.Topology.MetricSpace.Sequences

set_option autoImplicit false

namespace TGLExt.OLimiteInvariante

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia

/-- Para `H` e saltos autoadjuntos: se `normaHS (σ t)` tende a `l`, há uma solução `z` com o
    mesmo traço inicial e `normaHS (z t) = l` em todo `[0, ∞)`. -/
theorem o_limite_da_norma_tem_solucao_invariante {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (l : ℝ)
    (hl : Tendsto (fun t => normaHS (σ t)) atTop (𝓝 l)) :
    ∃ z : ℝ → Matrix ι ι ℂ, Solucao H L z ∧ trace (z 0) = trace (σ 0) ∧
      ∀ t, 0 ≤ t → normaHS (z t) = l := by
  have hmono := (TGLExt.ANormaTemLimite.a_norma_nao_cresce_e_tem_limite
    H hH L hL σ hσ).1
  let u : ℕ → (ι → ι → ℂ) := fun n => σ (n : ℝ)
  have hnorm : ∀ n : ℕ, normaHS (σ (n : ℝ)) ≤ normaHS (σ 0) := by
    intro n
    exact hmono 0 (n : ℝ) le_rfl (Nat.cast_nonneg n)
  have hentry : ∀ (n : ℕ) (p q : ι),
      ‖σ (n : ℝ) p q‖ ≤ Real.sqrt (normaHS (σ 0)) := by
    intro n p q
    apply (Real.le_sqrt (norm_nonneg _) (normaHS_nonneg _)).mpr
    rw [Complex.sq_norm]
    exact (a_entrada_e_menor_que_a_norma (σ (n : ℝ)) p q).trans (hnorm n)
  have hu : ∀ n, u n ∈ Metric.closedBall (0 : ι → ι → ℂ) (Real.sqrt (normaHS (σ 0))) := by
    intro n
    rw [Metric.mem_closedBall, dist_zero_right]
    refine (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).mpr (fun p => ?_)
    refine (pi_norm_le_iff_of_nonneg (Real.sqrt_nonneg _)).mpr (fun q => ?_)
    exact hentry n p q
  obtain ⟨Z, _, φ, hφ, hZ⟩ := tendsto_subseq_of_bounded (x := u)
    (s := Metric.closedBall (0 : ι → ι → ℂ) (Real.sqrt (normaHS (σ 0))))
    Metric.isBounded_closedBall hu
  have hZentry : ∀ p q, Tendsto (fun j => σ (φ j : ℝ) p q) atTop (𝓝 (Z p q)) := by
    have h := (o_limite_e_entrada_a_entrada atTop (u ∘ φ) Z).mp hZ
    intro p q
    simpa only [u, Function.comp_apply] using h p q
  obtain ⟨z, hz0, hzd, _⟩ :=
    TGLExt.ACosturaDaEquacaoMestra.a_equacao_mestra_e_bem_posta H L Z
  have hz : Solucao H L z := fun s _ p q => hzd s p q
  let x' : ℕ → ℝ → Matrix ι ι ℂ := fun j r => σ ((φ j : ℝ) + r)
  have hx' : ∀ j s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => x' j r p q)
      (lindL H L (x' j s) p q) s := by
    intro j s hs p q
    have h := hσ ((φ j : ℝ) + s) (add_nonneg (Nat.cast_nonneg _) hs) p q
    simpa only [x', lindL_apply] using h.comp_const_add (φ j : ℝ) s
  have hz' : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => z r p q) (lindL H L (z s) p q) s := by
    intro s _ p q
    simpa only [lindL_apply] using hzd s p q
  have h0' : ∀ p q, Tendsto (fun j => x' j 0 p q) atTop (𝓝 (z 0 p q)) := by
    intro p q
    simpa only [x', add_zero, hz0] using hZentry p q
  have hlim : ∀ t, 0 ≤ t → ∀ p q,
      Tendsto (fun j => x' j t p q) atTop (𝓝 (z t p q)) := by
    intro t ht
    exact as_solucoes_acompanham_os_inicios atTop (lindL H L) x' z hx' hz' h0' t ht
  have hnormlim : ∀ t, 0 ≤ t →
      Tendsto (fun j => normaHS (x' j t)) atTop (𝓝 (normaHS (z t))) := by
    intro t ht
    exact a_norma_acompanha_as_entradas atTop (fun j => x' j t) (z t) (hlim t ht)
  have htime : ∀ t : ℝ, Tendsto (fun j => (φ j : ℝ) + t) atTop atTop := by
    intro t
    have hφ' : Tendsto (fun j => (φ j : ℝ)) atTop atTop :=
      tendsto_natCast_atTop_atTop.comp hφ.tendsto_atTop
    exact tendsto_atTop_add_const_right _ _ hφ'
  have hl' : ∀ t : ℝ, Tendsto (fun j => normaHS (x' j t)) atTop (𝓝 l) := by
    intro t
    change Tendsto ((fun s : ℝ => normaHS (σ s)) ∘ (fun j : ℕ => (φ j : ℝ) + t))
      atTop (𝓝 l)
    exact hl.comp (htime t)
  have htrZ : Tendsto (fun j => trace (σ (φ j : ℝ))) atTop (𝓝 (trace Z)) :=
    o_traco_acompanha_as_entradas atTop (fun j => σ (φ j : ℝ)) Z hZentry
  have htrconst : Tendsto (fun j => trace (σ (φ j : ℝ))) atTop (𝓝 (trace (σ 0))) := by
    have heq : (fun j => trace (σ (φ j : ℝ))) = fun _ => trace (σ 0) := funext (fun j =>
      TGLExt.OTracoDaSolucao.o_traco_de_uma_solucao_nao_se_move
        H L σ hσ (φ j : ℝ) (Nat.cast_nonneg _))
    rw [heq]
    exact tendsto_const_nhds
  refine ⟨z, hz, ?_, ?_⟩
  · rw [hz0]
    exact tendsto_nhds_unique htrZ htrconst
  · intro t ht
    exact tendsto_nhds_unique (hnormlim t ht) (hl' t)

end TGLExt.OLimiteInvariante
