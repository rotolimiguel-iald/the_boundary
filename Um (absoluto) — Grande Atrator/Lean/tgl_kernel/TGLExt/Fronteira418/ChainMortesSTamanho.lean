import TGLExt.Fronteira418.ChainMortesSRelogio

set_option autoImplicit false

/-!
# Tamanho polinomial da cadeia canônica na fita

Medimos a representação crua `canonRaw n` e sua codificação unária.  O
resultado é somente uma cota explícita de tamanho, sem qualquer afirmação de
não polinomialidade.
-/

namespace Chain418.MortesS.Tamanho

open TGLExt TGLExt.TraducaoTuring TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.AMaquinaDasMortesDecide TGLExt.AMaquinaDasMortesNaFita
open Chain418.MortesS.NaMaquina Chain418.MortesS.Relogio

/-- Uma fórmula crua é 3-CNF quando toda cláusula tem no máximo três literais. -/
def TresCNF (f : List (List (ℕ × Bool))) : Prop := ∀ C ∈ f, C.length ≤ 3

/-- As cláusulas da cadeia original têm no máximo três literais. -/
theorem chain_clause_length_le_three {n : ℕ} {C : Chain418.Row}
    (hC : C ∈ Chain418.chain n) : C.length ≤ 3 := by
  rcases (Chain418.rows n C).mp hC with rfl | rfl | ⟨i, hi, s, rfl⟩ <;>
    simp [Chain418.edge]

/-- A inversão canônica preserva o comprimento das cláusulas. -/
theorem canonRawClause_length (n : ℕ) (C : Chain418.Row) :
    (canonRawClause n C).length = C.length := by
  simp [canonRawClause]

/-- A cadeia canônica crua é 3-CNF. -/
theorem canonRaw_tresCNF (n : ℕ) : TresCNF (canonRaw n) := by
  intro C hC
  obtain ⟨D, hD, rfl⟩ := List.mem_map.mp hC
  rw [canonRawClause_length]
  exact chain_clause_length_le_three hD

/-- A cadeia original tem `2n+2` cláusulas. -/
theorem chain_length (n : ℕ) : (Chain418.chain n).length = 2 * n + 2 := by
  simp [Chain418.chain, List.length_flatMap, Nat.mul_comm]

/-- A inversão canônica preserva o número de cláusulas. -/
theorem canonRaw_length (n : ℕ) : (canonRaw n).length = 2 * n + 2 := by
  simp [canonRaw, chain_length]

/-- Comprimento de um `flatMap` limitado por item vezes número de itens. -/
theorem flatMap_length_le_mul {α β : Type} (g : α → List β) (B : ℕ) :
    ∀ (l : List α), (∀ a ∈ l, (g a).length ≤ B) → (l.flatMap g).length ≤ l.length * B := by
  intro l
  induction l with
  | nil =>
    intro _
    simp
  | cons a l ih =>
    intro h
    have ha := h a List.mem_cons_self
    have hl := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
    rw [List.flatMap_cons, List.length_append, List.length_cons]
    nlinarith

/-- Uma cláusula de até três literais custa no máximo `9n+4` símbolos. -/
theorem codificaClausula_length_le (n : ℕ) (C : Chain418.Row)
    (hlen : C.length ≤ 3) (hidx : ∀ q ∈ C, q.1 < Chain418.dim n) :
    (codificaClausula C).length ≤ 9 * n + 4 := by
  have hflat := flatMap_length_le_mul codificaLiteral (3 * n + 1) C (by
    intro q hq
    have hqdim := hidx q hq
    have hq' : q.1 + 1 ≤ 3 * n + 1 := by
      simp [Chain418.dim] at hqdim
      omega
    simpa [codificaLiteral] using hq')
  have hcl : (codificaClausula C).length = (C.flatMap codificaLiteral).length + 1 := by
    simp [codificaClausula]
  rw [hcl]
  have hmul := Nat.mul_le_mul_right (3 * n + 1) hlen
  nlinarith

/-- O custo de todas as cláusulas da cadeia canônica. -/
theorem canonRaw_flatMap_length_le (n : ℕ) :
    ((canonRaw n).flatMap codificaClausula).length ≤ (2 * n + 2) * (9 * n + 4) := by
  have h := flatMap_length_le_mul codificaClausula (9 * n + 4) (canonRaw n) (by
    intro C hC
    exact codificaClausula_length_le n C (canonRaw_tresCNF n C hC) (canonRaw_bounded n C hC))
  rwa [canonRaw_length] at h

/-- O comprimento da cadeia canônica na fita é no máximo quadrático. -/
theorem entradaL_canonRaw_le (n : ℕ) :
    entradaL (canonRaw n) ≤ 24 * (n + 1) ^ 2 := by
  have hL : entradaL (canonRaw n) = ((canonRaw n).flatMap codificaClausula).length + 2 := by
    change (codificaSoFormula (canonRaw n)).length = _
    rw [sem_formula]
    simp
  rw [hL]
  have h := canonRaw_flatMap_length_le n
  nlinarith

end Chain418.MortesS.Tamanho

#print axioms Chain418.MortesS.Tamanho.canonRaw_tresCNF
#print axioms Chain418.MortesS.Tamanho.chain_length
#print axioms Chain418.MortesS.Tamanho.canonRaw_flatMap_length_le
#print axioms Chain418.MortesS.Tamanho.entradaL_canonRaw_le
