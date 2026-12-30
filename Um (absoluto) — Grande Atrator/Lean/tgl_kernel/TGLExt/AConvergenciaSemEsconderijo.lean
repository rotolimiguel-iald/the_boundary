import TGLExt.OTracoDaSolucao
import TGLExt.OTracoNuloTendeAZero

set_option autoImplicit false

namespace TGLExt.AConvergenciaSemEsconderijo

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia

/-- Para `H` e saltos autoadjuntos, sem esconderijo, em matrizes de índice finito: toda solução
    da equação mestra tende, entrada a entrada, a `(tr σ(0) / n) • 1`, com `n` a dimensão. Os
    saltos quaisquer estão em `OsSaltosNaoAutoadjuntos` e `OConvergenciaDeFrigerio`, e a taxa em
    `ATaxaDaConvergencia`. [OPEN]: a dimensão infinita. [KNOWN: Spohn 1977; Frigerio 1978.] -/
theorem sem_esconderijo_toda_solucao_tende_ao_centro {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao H L σ) (p q : ι) :
    Tendsto (fun t => σ t p q) atTop
      (𝓝 (((trace (σ 0) / (Fintype.card ι : ℂ)) • (1 : Matrix ι ι ℂ)) p q)) := by
  let c : ℂ := trace (σ 0) / (Fintype.card ι : ℂ)
  let τ : ℝ → Matrix ι ι ℂ := fun t => σ t - c • 1
  have hOne : lind H L 1 = 0 := by
    unfold lind
    simp only [Matrix.mul_one, Matrix.one_mul, sub_self, smul_zero, zero_add]
    exact Finset.sum_eq_zero (fun k _ => by
      unfold TGLExt.OSemigrupoDeLindbladDaFronteira.geradorDe
      rw [hL k]
      simp only [Matrix.mul_one, Matrix.one_mul]
      module)
  have hτ : Solucao H L τ := by
    intro t ht p' q'
    have h := (hσ t ht p' q').sub_const ((c • (1 : Matrix ι ι ℂ)) p' q')
    have heq : lind H L (τ t) = lind H L (σ t) := by
      change lindL H L (σ t - c • 1) = lindL H L (σ t)
      rw [map_sub, map_smul]
      simp only [lindL_apply, hOne, smul_zero, sub_zero]
    simpa only [τ, Matrix.sub_apply, sub_zero, heq] using h
  letI : Nonempty ι := ⟨p⟩
  have hn : (Fintype.card ι : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  have hτ0 : trace (τ 0) = 0 := by
    simp only [τ, Matrix.trace_sub, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul]
    dsimp [c]
    field_simp
    ring
  have hlim := TGLExt.OTracoNuloTendeAZero.o_traco_nulo_tende_a_zero
    H hH L hL hS τ hτ hτ0 p q
  have h := hlim.add_const ((c • (1 : Matrix ι ι ℂ)) p q)
  simpa only [τ, Matrix.sub_apply, sub_add_cancel, zero_add] using h

end TGLExt.AConvergenciaSemEsconderijo
