import TGLExt.Kimi.AEnergiaDoGerador

set_option autoImplicit false

namespace TGLExt.ADerivadaDaNorma

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia

/-- Ao longo de uma solução, a derivada da norma de Hilbert–Schmidt é a soma das dissipação dos comutadores. -/
theorem a_derivada_da_norma_na_solucao {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (t : ℝ)
    (ht : 0 ≤ t) :
    HasDerivAt (fun r => normaHS (σ r)) (-∑ k, normaHS (L k * σ t - σ t * L k)) t := by
  have hnormSq : ∀ (f : ℝ → ℂ) (f' : ℂ) (s : ℝ), HasDerivAt f f' s →
      HasDerivAt (fun r => Complex.normSq (f r)) (2 * (star (f s) * f').re) s := by
    intro f f' s hf
    have hre : HasDerivAt (fun r => (f r).re) f'.re s :=
      (Complex.reCLM.hasFDerivAt (x := f s)).comp_hasDerivAt s hf
    have him : HasDerivAt (fun r => (f r).im) f'.im s :=
      (Complex.imCLM.hasFDerivAt (x := f s)).comp_hasDerivAt s hf
    simp only [Complex.normSq_apply]
    refine ((hre.mul hre).add (him.mul him)).congr_deriv ?_
    simp only [Complex.mul_re, Complex.star_def, Complex.conj_re, Complex.conj_im]
    ring
  have hd : HasDerivAt (fun r => normaHS (σ r))
      (∑ p, ∑ q, 2 * (star (σ t p q) * lind H L (σ t) p q).re) t := by
    unfold normaHS
    exact HasDerivAt.fun_sum (u := Finset.univ) (fun p _ =>
      HasDerivAt.fun_sum (u := Finset.univ) (fun q _ =>
        hnormSq (fun r => σ r p q) (lind H L (σ t) p q) t (hσ t ht p q)))
  refine hd.congr_deriv ?_
  have htrace : (∑ p, ∑ q, 2 * (star (σ t p q) * lind H L (σ t) p q).re) =
      2 * (trace ((σ t)ᴴ * lind H L (σ t))).re := by
    rw [Matrix.trace_mul_comm]
    simp only [Matrix.trace, Matrix.diag_apply, Matrix.mul_apply, Matrix.conjTranspose_apply,
      Complex.re_sum]
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun p _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun q _ => ?_)
    rw [mul_comm (lind H L (σ t) p q) (star (σ t p q))]
  rw [htrace, TGLExt.AEnergiaDoGerador.a_energia_do_gerador_autoadjunto H hH L hL (σ t)]
  ring

#print axioms a_derivada_da_norma_na_solucao

end TGLExt.ADerivadaDaNorma
