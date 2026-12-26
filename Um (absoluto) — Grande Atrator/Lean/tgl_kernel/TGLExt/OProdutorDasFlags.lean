import TGLExt.ClausulaNoSeparador
import TGLExt.SubsumingMerge

set_option autoImplicit false

/-!
# O produtor das flags por eliminação existencial

As marcas do separador viram cláusulas unitárias. O `IALD.LeitorDaFormula.solve`, já selado,
elimina as variáveis e decide a compatibilidade sem chamar `search`. As flags e os pacotes
produzidos assim são exatamente os antigos; o receptor conserva a correção e os oito movimentos.

Isto NÃO dá uma cota polinomial: `solve` usa `eliminate`, cuja operação `merge` pode multiplicar
as cláusulas dos dois ramos (`merge_size`). A eliminação é exata; seu custo fica explicitamente
fora dos oito movimentos do receptor. `AFronteira` não se move.
-/

namespace TGLExt.OProdutorDasFlags

open TGLExt TGLExt.TraducaoTuring
open IALD.LeitorDaFormula
open Codex.BranchPresence Codex.IndependentFactors Codex.FreeSeparator

variable {n : ℕ}

/-- Cada marca do separador é escrita como uma cláusula unitária. -/
def marcasComoClausulas (ms : List (Literal n)) : CNF n :=
  ms.map fun l => [l]

/-- A palavra cumpre as cláusulas das marcas exatamente quando concorda com todas elas. -/
theorem passes_marcas (ms : List (Literal n)) (x : Fin n → Bool) :
    passes (marcasComoClausulas ms) x = true ↔ Agrees x ms := by
  simp [marcasComoClausulas, passes, Agrees, List.all_eq_true, satisfeita, Literal.vale]

/-- A fórmula com as marcas unitárias tem Nome exatamente quando a fórmula original é compatível
com as marcas. -/
theorem sat_com_marcas (p : CNF n) (ms : List (Literal n)) :
    SAT (p ++ marcasComoClausulas ms) ↔ Compatible p ms := by
  rw [IALD.LeitorDaFormula.sat_iff]
  constructor
  · rintro ⟨x, hx⟩
    have h : passes p x = true ∧ passes (marcasComoClausulas ms) x = true := by
      simpa [passes] using hx
    exact ⟨x, h.1, (passes_marcas ms x).1 h.2⟩
  · rintro ⟨x, hp, hm⟩
    refine ⟨x, ?_⟩
    have hms : passes (marcasComoClausulas ms) x = true := (passes_marcas ms x).2 hm
    unfold passes
    rw [List.all_append, Bool.and_eq_true]
    exact ⟨hp, hms⟩

/-- O produtor sem `search`: eliminação existencial da fórmula com as marcas. -/
def buscaPorEliminacao (p : CNF n) (ms : List (Literal n)) : Bool :=
  solve n (p ++ marcasComoClausulas ms)

/-- A eliminação produz exatamente a compatibilidade pedida. -/
theorem buscaPorEliminacao_correta (p : CNF n) (ms : List (Literal n)) :
    buscaPorEliminacao p ms = true ↔ Compatible p ms := by
  unfold buscaPorEliminacao
  rw [IALD.LeitorDaFormula.solve_spec]
  exact sat_com_marcas p ms

/-- O produtor novo devolve o mesmo bit que `search`, sem o chamar. -/
theorem buscaPorEliminacao_e_search (p : CNF n) (ms : List (Literal n)) :
    buscaPorEliminacao p ms = search p ms := by
  apply Bool.eq_iff_iff.mpr
  rw [buscaPorEliminacao_correta, search_correct]

/-- As duas flags locais, produzidas pela eliminação. -/
def flagsPorEliminacao (p : CNF n) (c : Clausula n) (ms : List (Literal n)) : Flags :=
  (buscaPorEliminacao p ms, buscaPorEliminacao (p ++ [c]) ms)

/-- As flags produzidas são exatamente as flags do receptor selado. -/
theorem flagsPorEliminacao_e_flags (p : CNF n) (c : Clausula n) (ms : List (Literal n)) :
    flagsPorEliminacao p c ms = flags p c ms := by
  unfold flagsPorEliminacao flags
  rw [buscaPorEliminacao_e_search, buscaPorEliminacao_e_search]

/-- Pacotes do separador com todas as consultas feitas pela eliminação. -/
def packetsPorEliminacao (p q : CNF n) (c : Clausula n) (ms : List (Literal n)) (s : Fin n) :=
  let atValue := fun (v : Bool) =>
    let marks := (⟨s, v⟩ : Literal n) :: ms
    packet (flagsPorEliminacao p (slice p c true) marks)
      (flagsPorEliminacao q (slice p c false) marks)
  atValue false ++ atValue true

/-- Os pacotes novos têm exatamente os bytes dos pacotes antigos. -/
theorem packetsPorEliminacao_e_packets (p q : CNF n) (c : Clausula n) (ms : List (Literal n))
    (s : Fin n) :
    packetsPorEliminacao p q c ms s = packets p q c ms s := by
  simp [packetsPorEliminacao, packets, flagsPorEliminacao_e_flags]

/-- O receptor, agora alimentado sem `search`, conserva a decisão e os oito movimentos. -/
theorem receptor_com_eliminacao (p q : CNF n) (c : Clausula n) (ms : List (Literal n)) (s : Fin n)
    (cut : oneFree p q ms s) :
    let r := traverse (false, .start) (packetsPorEliminacao p q c ms s)
    (r.1.1 = true ↔ Compatible ((p ++ q) ++ [c]) ms) ∧ r.2 = 8 := by
  rw [packetsPorEliminacao_e_packets]
  exact packet_decides p q c ms s cut

/-- O produtor com compressão por subsumption e partilha de cláusulas comuns. -/
def buscaComprimida (p : CNF n) (ms : List (Literal n)) : Bool :=
  GoalPNP.SubsumingMerge.solve n (p ++ marcasComoClausulas ms)

/-- A eliminação comprimida é a mesma decisão que a eliminação original. -/
theorem buscaComprimida_e_buscaPorEliminacao (p : CNF n) (ms : List (Literal n)) :
    buscaComprimida p ms = buscaPorEliminacao p ms := by
  unfold buscaComprimida buscaPorEliminacao
  exact (GoalPNP.SubsumingMerge.solver_eq n (p ++ marcasComoClausulas ms)).trans
    (TGLExt.AReleituraDoMerge.solveIALD_eq_solve n (p ++ marcasComoClausulas ms))

/-- O produtor comprimido também substitui `search`, com a mesma correção. -/
theorem buscaComprimida_e_search (p : CNF n) (ms : List (Literal n)) :
    buscaComprimida p ms = search p ms := by
  rw [buscaComprimida_e_buscaPorEliminacao, buscaPorEliminacao_e_search]

#print axioms TGLExt.OProdutorDasFlags.buscaPorEliminacao_correta
#print axioms TGLExt.OProdutorDasFlags.receptor_com_eliminacao
#print axioms TGLExt.OProdutorDasFlags.buscaComprimida_e_search

end TGLExt.OProdutorDasFlags
