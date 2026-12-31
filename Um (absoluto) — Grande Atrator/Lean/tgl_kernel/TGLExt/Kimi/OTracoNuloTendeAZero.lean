import TGLExt.Kimi.ANormaTemLimite
import TGLExt.Kimi.ANormaConstante
import TGLExt.Kimi.OLimiteInvariante

set_option autoImplicit false

namespace TGLExt.OTracoNuloTendeAZero

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia

/-- Sem esconderijo, uma solução de traço inicial nulo tende a zero entrada a entrada. -/
theorem o_traco_nulo_tende_a_zero {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao H L σ) (h0 : trace (σ 0) = 0) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop (𝓝 0) := by
  obtain ⟨_, l, hl⟩ := TGLExt.ANormaTemLimite.a_norma_nao_cresce_e_tem_limite
    H hH L hL σ hσ
  obtain ⟨z, hz, hztr, hznorm⟩ :=
    TGLExt.OLimiteInvariante.o_limite_da_norma_tem_solucao_invariante
      H hH L hL σ hσ l hl
  have hz0 : z 0 = 0 := TGLExt.ANormaConstante.a_norma_constante_obriga_zero
    H hH L hL hS z hz (hztr.trans h0)
      (fun t ht => (hznorm t ht).trans (hznorm 0 le_rfl).symm)
  have hn : normaHS (z 0) = 0 := (normaHS_eq_zero _).mpr hz0
  have hl0 : l = 0 := (hn.symm.trans (hznorm 0 le_rfl)).symm
  rw [hl0] at hl
  have hsq : Tendsto (fun t => Complex.normSq (σ t p q)) atTop (𝓝 0) :=
    squeeze_zero (fun t => Complex.normSq_nonneg _)
      (fun t => a_entrada_e_menor_que_a_norma (σ t) p q) hl
  have hnorm := hsq.sqrt
  simp only [Complex.normSq_eq_norm_sq, Real.sqrt_sq_eq_abs, abs_norm, Real.sqrt_zero] at hnorm
  exact tendsto_zero_iff_norm_tendsto_zero.mpr hnorm

#print axioms o_traco_nulo_tende_a_zero

end TGLExt.OTracoNuloTendeAZero
