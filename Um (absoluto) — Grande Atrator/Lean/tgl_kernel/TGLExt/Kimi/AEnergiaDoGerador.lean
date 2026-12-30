import TGLExt.ABaseDaConvergencia

set_option autoImplicit false

namespace TGLExt.AEnergiaDoGerador

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia

/-- Para Hamiltoniano e saltos autoadjuntos, a energia do gerador é a dissipação dos comutadores. -/
theorem a_energia_do_gerador_autoadjunto {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (X : Matrix ι ι ℂ) :
    (trace (Xᴴ * lind H L X)).re = -(1 / 2 : ℝ) * ∑ k, normaHS (L k * X - X * L k) := by
  have hreal1 : (trace (Xᴴ * (H * X))).im = 0 := by
    apply Complex.conj_eq_iff_im.mp
    rw [← Complex.star_def, ← Matrix.trace_conjTranspose]
    simp only [conjTranspose_mul, conjTranspose_conjTranspose, hH, Matrix.mul_assoc]
  have hreal2 : (trace (Xᴴ * (X * H))).im = 0 := by
    apply Complex.conj_eq_iff_im.mp
    rw [← Complex.star_def, ← Matrix.trace_conjTranspose]
    simp only [conjTranspose_mul, conjTranspose_conjTranspose, hH]
    simpa only [Matrix.mul_assoc] using (Matrix.trace_mul_comm (Xᴴ * X) H).symm
  have hHam : (trace (Xᴴ * ((-Complex.I) • (H * X - X * H)))).re = 0 := by
    simp only [Matrix.mul_smul, Matrix.mul_sub, Matrix.trace_smul, Matrix.trace_sub,
      smul_eq_mul, Complex.mul_re, Complex.sub_re, Complex.sub_im, Complex.neg_re,
      Complex.neg_im, Complex.I_re, Complex.I_im, hreal1, hreal2]
    ring
  have hjump : ∀ k, trace (Xᴴ * TGLExt.OSemigrupoDeLindbladDaFronteira.geradorDe (L k) X) =
      ((-(1 / 2 : ℝ) * normaHS (L k * X - X * L k) : ℝ) : ℂ) := by
    intro k
    have e1 : trace (L k * (Xᴴ * (L k * X))) = trace (Xᴴ * (L k * (X * L k))) := by
      calc
        trace (L k * (Xᴴ * (L k * X))) = trace ((Xᴴ * (L k * X)) * L k) :=
          Matrix.trace_mul_comm _ _
        _ = trace (Xᴴ * (L k * (X * L k))) := by simp only [Matrix.mul_assoc]
    have e2 : trace (L k * (Xᴴ * (X * L k))) = trace (Xᴴ * (X * (L k * L k))) := by
      calc
        trace (L k * (Xᴴ * (X * L k))) = trace ((Xᴴ * (X * L k)) * L k) :=
          Matrix.trace_mul_comm _ _
        _ = trace (Xᴴ * (X * (L k * L k))) := by simp only [Matrix.mul_assoc]
    push_cast
    rw [normaHS_eq_traco_adjunto]
    unfold TGLExt.OSemigrupoDeLindbladDaFronteira.geradorDe
    simp only [hL k, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_add, Matrix.mul_smul,
      Matrix.trace_sub, Matrix.trace_add, Matrix.trace_smul, smul_eq_mul, conjTranspose_sub,
      conjTranspose_mul, Matrix.mul_assoc]
    rw [e1, e2]
    ring
  unfold lind
  rw [Matrix.mul_add, Matrix.trace_add, Matrix.mul_sum, Matrix.trace_sum]
  simp only [Complex.add_re, hHam, Complex.re_sum, hjump, Complex.ofReal_re, zero_add]
  rw [Finset.mul_sum]

#print axioms a_energia_do_gerador_autoadjunto

end TGLExt.AEnergiaDoGerador
