import TGLExt.ABaseDaConvergencia

set_option autoImplicit false

namespace TGLExt.OTracoDaSolucao

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia

/-- O traço de uma solução da equação mestra é constante em `[0, ∞)`. -/
theorem o_traco_de_uma_solucao_nao_se_move {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao H L σ) (t : ℝ) (ht : 0 ≤ t) : trace (σ t) = trace (σ 0) := by
  have htr : ∀ X : Matrix ι ι ℂ, trace (lind H L X) = 0 := by
    intro X
    have h := o_dual_e_o_transposto_pelo_traco H L 1 X
    rw [lind_um_dual_da_identidade, Matrix.zero_mul, Matrix.trace_zero, Matrix.one_mul] at h
    exact h
  have h := TGLExt.AConvergenciaAoUmAbsoluto.a_equacao_escalar 0
    (fun r => trace (σ r)) (fun s hs => by
      have hd := HasDerivAt.fun_sum (u := Finset.univ) (fun p _ => hσ s hs p p)
      change HasDerivAt (fun r => trace (σ r)) (trace (lind H L (σ s))) s at hd
      rw [htr] at hd
      simpa using hd) t ht
  simpa using h

#print axioms o_traco_de_uma_solucao_nao_se_move

end TGLExt.OTracoDaSolucao
