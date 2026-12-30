import TGLExt.Kimi.ADerivadaDaNorma

set_option autoImplicit false

namespace TGLExt.ANormaTemLimite

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia

/-- A norma de Hilbert–Schmidt de uma solução é antítona em `[0, ∞)` e tem limite. -/
theorem a_norma_nao_cresce_e_tem_limite {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) :
    (∀ s t, 0 ≤ s → s ≤ t → normaHS (σ t) ≤ normaHS (σ s)) ∧
      ∃ l : ℝ, Tendsto (fun t => normaHS (σ t)) atTop (𝓝 l) := by
  have hd : ∀ s, 0 ≤ s → HasDerivAt (fun r => normaHS (σ r))
      (-∑ k, normaHS (L k * σ s - σ s * L k)) s := fun s hs =>
    TGLExt.ADerivadaDaNorma.a_derivada_da_norma_na_solucao H hH L hL σ hσ s hs
  have hanti : AntitoneOn (fun r => normaHS (σ r)) (Set.Ici 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0)
      (fun s hs => (hd s hs).continuousAt.continuousWithinAt) ?_ ?_
    · intro s hs
      rw [interior_Ici] at hs
      exact (hd s (le_of_lt hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      rw [interior_Ici] at hs
      rw [(hd s (le_of_lt hs)).deriv]
      exact neg_nonpos.mpr (Finset.sum_nonneg (fun k _ => normaHS_nonneg _))
  have hmono : ∀ s t, 0 ≤ s → s ≤ t → normaHS (σ t) ≤ normaHS (σ s) := by
    intro s t hs hst
    exact hanti (Set.mem_Ici.mpr hs) (Set.mem_Ici.mpr (hs.trans hst)) hst
  let F : ℝ → ℝ := fun t => normaHS (σ (max t 0))
  have hFanti : Antitone F := by
    intro a b hab
    exact hmono (max a 0) (max b 0) (le_max_right _ _) (max_le_max hab le_rfl)
  have hFbdd : BddBelow (Set.range F) := by
    refine ⟨0, ?_⟩
    rintro _ ⟨t, rfl⟩
    exact normaHS_nonneg _
  refine ⟨hmono, ⨅ t, F t, (tendsto_atTop_ciInf hFanti hFbdd).congr' ?_⟩
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
  simp [F, max_eq_left ht]

#print axioms a_norma_nao_cresce_e_tem_limite

end TGLExt.ANormaTemLimite
