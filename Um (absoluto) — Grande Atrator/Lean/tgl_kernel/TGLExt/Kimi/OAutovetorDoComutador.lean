import TGLExt.ABaseDaConvergencia

set_option autoImplicit false

namespace TGLExt.OAutovetorDoComutador

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia
open scoped ComplexOrder

/-- Sem esconderijo, um autovetor do comutador Hamiltoniano que comuta com os saltos é escalar. -/
theorem o_autovetor_do_comutador_e_multiplo_de_um {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L) (Y : Matrix ι ι ℂ) (θ : ℂ)
    (hY : H * Y - Y * H = θ • Y) (hYL : ∀ k, L k * Y = Y * L k) :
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
    have h := congrArg conjTranspose (hYL k)
    simpa only [conjTranspose_mul, conjTranspose_conjTranspose, hL k] using h
  have hprodNo : NoComutante H L (Yᴴ * Y) := by
    refine ⟨hprodH0, fun k => ?_⟩
    have hcomm : (Yᴴ * Y) * L k = L k * (Yᴴ * Y) := by
      calc
        (Yᴴ * Y) * L k = Yᴴ * (Y * L k) := Matrix.mul_assoc _ _ _
        _ = Yᴴ * (L k * Y) := by rw [← hYL k]
        _ = (Yᴴ * L k) * Y := (Matrix.mul_assoc _ _ _).symm
        _ = (L k * Yᴴ) * Y := by rw [hYaL k]
        _ = L k * (Yᴴ * Y) := Matrix.mul_assoc _ _ _
    refine ⟨hcomm, ?_⟩
    rw [hL k]
    exact hcomm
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
  exact hS Y ⟨hYH, fun k => ⟨(hYL k).symm, by rw [hL k]; exact (hYL k).symm⟩⟩

#print axioms o_autovetor_do_comutador_e_multiplo_de_um

end TGLExt.OAutovetorDoComutador
