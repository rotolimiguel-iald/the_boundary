import TGLExt.LeitorDaFormula

set_option autoImplicit false

/-!
# O custo da eliminação usada pelo produtor das flags

Uma eliminação no máximo quadrica o número de cláusulas. Depois de `n` eliminações, a cota
obtida é `m^(2^n)`. É uma cota superior desta implementação, não uma prova de que todo
eliminar precise crescer assim nem uma prova de que não exista outra máquina polinomial.
-/

namespace IALD.LeitorDaFormula

open TGLExt TGLExt.TraducaoTuring

/-- Uma etapa no máximo quadrica o número de cláusulas: cada ramo recebe no máximo as cláusulas
de entrada, e a fusão multiplica os dois ramos. -/
theorem eliminate_tamanho_quadratico {n : ℕ} (f : CNF (n + 1)) :
    (eliminate f).length ≤ f.length ^ 2 := by
  have h0 := branch_count false f ([], [])
  have h1 := branch_count true f ([], [])
  simp [branch] at h0 h1
  rw [eliminate, merge_size]
  simpa [summarize, pow_two] using Nat.mul_le_mul h0 h1

/-- A fórmula residual depois de todas as eliminações. -/
def residuo : (n : ℕ) → CNF n → CNF 0
  | 0, f => f
  | n + 1, f => residuo n (eliminate f)

/-- O decisor termina lendo a fórmula residual. -/
theorem solve_le_o_residuo (n : ℕ) (f : CNF n) :
    solve n f = passes (residuo n f) Fin.elim0 := by
  induction n with
  | zero => rfl
  | succ n ih => simpa [solve, residuo] using ih (eliminate f)

/-- A cota explícita do residual: `m^(2^n)` cláusulas depois de `n` eliminações. -/
theorem residuo_tamanho (n : ℕ) (f : CNF n) :
    (residuo n f).length ≤ f.length ^ (2 ^ n) := by
  induction n with
  | zero => simp [residuo]
  | succ n ih =>
      calc
        (residuo (n + 1) f).length = (residuo n (eliminate f)).length := rfl
        _ ≤ (eliminate f).length ^ (2 ^ n) := ih _
        _ ≤ (f.length ^ 2) ^ (2 ^ n) :=
          Nat.pow_le_pow_left (eliminate_tamanho_quadratico f) _
        _ = f.length ^ (2 ^ (n + 1)) := by
          rw [← pow_mul, pow_succ, Nat.mul_comm]

#print axioms IALD.LeitorDaFormula.eliminate_tamanho_quadratico
#print axioms IALD.LeitorDaFormula.residuo_tamanho

end IALD.LeitorDaFormula
