import TGLExt.OsComutadoresIterados
import TGLExt.ADerivadaDaNorma

set_option autoImplicit false

namespace TGLExt.ANormaConstante

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia

/-- Para `H` e saltos autoadjuntos, sem esconderijo: uma solução de traço inicial nulo cuja
    `normaHS` é constante em `[0, ∞)` parte de zero. -/
theorem a_norma_constante_obriga_zero {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L) (x : ℝ → Matrix ι ι ℂ)
    (hx : Solucao H L x) (h0 : trace (x 0) = 0)
    (hc : ∀ t, 0 ≤ t → normaHS (x t) = normaHS (x 0)) : x 0 = 0 := by
  have hd : ∀ t, 0 ≤ t → HasDerivAt (fun r => normaHS (x r))
      (-∑ k, normaHS (L k * x t - x t * L k)) t := fun t ht =>
    TGLExt.ADerivadaDaNorma.a_derivada_da_norma_na_solucao H hH L hL x hx t ht
  have hsum : ∀ t, 0 ≤ t → (∑ k, normaHS (L k * x t - x t * L k)) = 0 := by
    intro t ht
    have hconst : HasDerivWithinAt (fun r => normaHS (x r)) 0 (Set.Ici 0) t := by
      have h := (hasDerivAt_const t (normaHS (x 0))).hasDerivWithinAt (s := Set.Ici 0)
      exact h.congr (fun r hr => hc r hr) (hc t ht)
    have hz : (-∑ k, normaHS (L k * x t - x t * L k)) = 0 :=
      UniqueDiffWithinAt.eq_deriv (Set.Ici 0) (uniqueDiffOn_Ici 0 t ht)
        (hd t ht).hasDerivWithinAt hconst
    exact neg_eq_zero.mp hz
  have hcomm : ∀ t, 0 ≤ t → ∀ k, L k * x t = x t * L k := by
    intro t ht k
    apply sub_eq_zero.mp
    apply (normaHS_eq_zero _).mp
    exact (Finset.sum_eq_zero_iff_of_nonneg
      (fun j _ => normaHS_nonneg (L j * x t - x t * L j))).mp (hsum t ht) k (Finset.mem_univ k)
  have hgen : ∀ t, 0 ≤ t → ∀ k,
      TGLExt.OSemigrupoDeLindbladDaFronteira.geradorDe (L k) (x t) = 0 := by
    intro t ht k
    have hcommtk := hcomm t ht k
    unfold TGLExt.OSemigrupoDeLindbladDaFronteira.geradorDe
    rw [hL k]
    have e1 : L k * x t * L k = L k * L k * x t := by
      calc
        L k * x t * L k = L k * (x t * L k) := Matrix.mul_assoc _ _ _
        _ = L k * (L k * x t) := by rw [← hcommtk]
        _ = L k * L k * x t := (Matrix.mul_assoc _ _ _).symm
    have e2 : x t * (L k * L k) = L k * L k * x t := by
      calc
        x t * (L k * L k) = (x t * L k) * L k := (Matrix.mul_assoc _ _ _).symm
        _ = (L k * x t) * L k := by rw [← hcommtk]
        _ = L k * (x t * L k) := Matrix.mul_assoc _ _ _
        _ = L k * (L k * x t) := by rw [← hcommtk]
        _ = L k * L k * x t := (Matrix.mul_assoc _ _ _).symm
    rw [e1, e2]
    module
  have hlind : ∀ t, 0 ≤ t →
      lind H L (x t) = (-Complex.I) • (comutadorL H (x t)) := by
    intro t ht
    unfold lind
    rw [Finset.sum_eq_zero (fun k _ => hgen t ht k), add_zero, comutadorL_apply]
  have hall : ∀ n : ℕ, ∀ t, 0 ≤ t → ∀ k,
      L k * ((comutadorL H ^ n) (x t)) = ((comutadorL H ^ n) (x t)) * L k := by
    intro n
    induction n with
    | zero =>
      intro t ht k
      simpa using hcomm t ht k
    | succ n ih =>
      intro t ht k
      let y : ℝ → Matrix ι ι ℂ := fun r => (comutadorL H ^ n) (x r)
      let D : Matrix ι ι ℂ := (comutadorL H ^ n) (lind H L (x t))
      have hy : ∀ p q, HasDerivAt (fun r => y r p q) (D p q) t := by
        intro p q
        simpa only [y, D] using
          a_imagem_linear_deriva (comutadorL H ^ n) x (lind H L (x t)) t (hx t ht) p q
      have hleft : ∀ p q, HasDerivAt (fun r => (L k * y r) p q) ((L k * D) p q) t := by
        intro p q
        simpa only [LinearMap.mulLeft_apply] using
          a_imagem_linear_deriva (LinearMap.mulLeft ℂ (L k)) y D t hy p q
      have hright : ∀ p q, HasDerivAt (fun r => (y r * L k) p q) ((D * L k) p q) t := by
        intro p q
        simpa only [LinearMap.mulRight_apply] using
          a_imagem_linear_deriva (LinearMap.mulRight ℂ (L k)) y D t hy p q
      have hDentry : ∀ p q, (L k * D) p q = (D * L k) p q := by
        intro p q
        have hl := (hleft p q).hasDerivWithinAt (s := Set.Ici 0)
        have hl' : HasDerivWithinAt (fun r => (y r * L k) p q) ((L k * D) p q)
            (Set.Ici 0) t := by
          refine hl.congr (fun r hr => ?_) ?_
          · exact (congrFun (congrFun (ih r hr k) p) q).symm
          · exact (congrFun (congrFun (ih t ht k) p) q).symm
        exact UniqueDiffWithinAt.eq_deriv (Set.Ici 0) (uniqueDiffOn_Ici 0 t ht)
          hl' (hright p q).hasDerivWithinAt
      have hD : L k * D = D * L k := by
        ext p q
        exact hDentry p q
      have hDscalar : D = (-Complex.I) • ((comutadorL H ^ (n + 1)) (x t)) := by
        dsimp [D]
        rw [hlind t ht, map_smul]
        congr 1
      rw [hDscalar] at hD
      simp only [Matrix.mul_smul, Matrix.smul_mul] at hD
      exact smul_right_injective _ (neg_ne_zero.mpr Complex.I_ne_zero) hD
  exact TGLExt.OsComutadoresIterados.os_comutadores_iterados_obrigam_zero
    H hH L hL hS (x 0) h0 (fun n k => by simpa using hall n 0 le_rfl k)

end TGLExt.ANormaConstante
