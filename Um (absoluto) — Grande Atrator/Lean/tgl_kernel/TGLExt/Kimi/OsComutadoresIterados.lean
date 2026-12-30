import TGLExt.Kimi.OAutovetorDoComutador
import Mathlib.LinearAlgebra.Eigenspace.Triangularizable
import Mathlib.Analysis.Complex.Polynomial.Basic

set_option autoImplicit false

namespace TGLExt.OsComutadoresIterados

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia

/-- Traço nulo e comutação de todas as iteradas com os saltos obrigam a matriz inicial a ser nula. -/
theorem os_comutadores_iterados_obrigam_zero {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (hS : SemEsconderijo H L) (Z : Matrix ι ι ℂ)
    (hZ : trace Z = 0)
    (hc : ∀ (n : ℕ) (k : Fin m),
      L k * ((comutadorL H ^ n) Z) = ((comutadorL H ^ n) Z) * L k) : Z = 0 := by
  let M : Submodule ℂ (Matrix ι ι ℂ) := {
    carrier := {Y | ∀ n : ℕ, trace ((comutadorL H ^ n) Y) = 0 ∧
      ∀ k, L k * ((comutadorL H ^ n) Y) = ((comutadorL H ^ n) Y) * L k}
    zero_mem' := by
      intro n
      simp
    add_mem' := by
      intro X Y hX hY n
      constructor
      · rw [map_add, Matrix.trace_add, (hX n).1, (hY n).1, add_zero]
      · intro k
        simp only [map_add, Matrix.mul_add, Matrix.add_mul, (hX n).2 k, (hY n).2 k]
    smul_mem' := by
      intro c X hX n
      constructor
      · rw [map_smul, Matrix.trace_smul, (hX n).1, smul_zero]
      · intro k
        simp only [map_smul, Matrix.mul_smul, Matrix.smul_mul, (hX n).2 k] }
  have hZM : Z ∈ M := by
    change ∀ n : ℕ, trace ((comutadorL H ^ n) Z) = 0 ∧
      ∀ k, L k * ((comutadorL H ^ n) Z) = ((comutadorL H ^ n) Z) * L k
    intro n
    refine ⟨?_, hc n⟩
    cases n with
    | zero => simpa using hZ
    | succ n =>
      rw [pow_succ', Module.End.mul_apply, comutadorL_apply, Matrix.trace_sub,
        Matrix.trace_mul_comm H ((comutadorL H ^ n) Z), sub_self]
  have hstab : ∀ X ∈ M, comutadorL H X ∈ M := by
    intro X hX
    change ∀ n : ℕ, trace ((comutadorL H ^ n) X) = 0 ∧
      ∀ k, L k * ((comutadorL H ^ n) X) = ((comutadorL H ^ n) X) * L k at hX
    change ∀ n : ℕ, trace ((comutadorL H ^ n) (comutadorL H X)) = 0 ∧
      ∀ k, L k * ((comutadorL H ^ n) (comutadorL H X)) =
        ((comutadorL H ^ n) (comutadorL H X)) * L k
    intro n
    constructor
    · simpa only [pow_succ, Module.End.mul_apply] using (hX (n + 1)).1
    · intro k
      simpa only [pow_succ, Module.End.mul_apply] using (hX (n + 1)).2 k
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
      change comutadorL H (Y : Matrix ι ι ℂ) = θ • (Y : Matrix ι ι ℂ) at h
      exact h
    have hYmem : ∀ n : ℕ, trace ((comutadorL H ^ n) (Y : Matrix ι ι ℂ)) = 0 ∧
        ∀ k, L k * ((comutadorL H ^ n) (Y : Matrix ι ι ℂ)) =
          ((comutadorL H ^ n) (Y : Matrix ι ι ℂ)) * L k := Y.property
    obtain ⟨c, hcY⟩ :=
      TGLExt.OAutovetorDoComutador.o_autovetor_do_comutador_e_multiplo_de_um
        H hH L hL hS (Y : Matrix ι ι ℂ) θ
        (by simpa only [comutadorL_apply] using hYe)
        (fun k => by simpa using (hYmem 0).2 k)
    have hYtr : trace (Y : Matrix ι ι ℂ) = 0 := by
      simpa using (hYmem 0).1
    have hι : Nonempty ι := by
      by_contra hne
      rw [not_nonempty_iff] at hne
      exact hY0 (Subsingleton.elim _ _)
    letI : Nonempty ι := hι
    have hcard : (Fintype.card ι : ℂ) ≠ 0 := Nat.cast_ne_zero.mpr Fintype.card_ne_zero
    have hct : c * (Fintype.card ι : ℂ) = 0 := by
      rw [hcY, Matrix.trace_smul, Matrix.trace_one, smul_eq_mul] at hYtr
      exact hYtr
    have hc0 : c = 0 := (mul_eq_zero.mp hct).resolve_right hcard
    exact hY0 (by rw [hcY, hc0, zero_smul])
  rw [hMbot] at hZM
  exact (Submodule.mem_bot ℂ).mp hZM

#print axioms os_comutadores_iterados_obrigam_zero

end TGLExt.OsComutadoresIterados
