import TGLExt.OPsiBitDaFormula

set_option autoImplicit false

/-!
# O começo no separador: os dois casos-base do eixo referencial

Leitura [ONTO], recebida em 24/12/2026: o começo é o separador do grafo no eixo referencial
do feixe. O PsiBit usado é o par Palavra + Verbo, não a paridade isolada.

Os dois casos-base ficam explícitos: a fórmula vazia tem Palavra e não tem descida; a cláusula
vazia não tem Palavra e tem descida positiva. Ambas têm separador vazio em todo ponto do
percurso. Isto fixa os valores da leitura, mas ainda não é uma TM2 nem uma cota polinomial.
-/

namespace TGLExt.OInicioNoSeparador

open TGLExt TGLExt.TraducaoTuring
open TGLExt.OResumoEPsiBit TGLExt.OPsiBitDaFormula

variable {n : ℕ}

/-- Antes da primeira cláusula, o separador é vazio. -/
theorem o_inicio_e_o_separador_vazio (φ : CNF n) : fronteira φ 0 = ∅ := by
  simp [fronteira, varsDas]

/-- A fórmula vazia não cria fronteira em nenhum ponto. -/
theorem a_trilha_da_formula_vazia_fica_no_separador (j : ℕ) :
    fronteira ([] : CNF n) j = ∅ := by
  simp [fronteira, varsDas]

/-- A cláusula vazia não cria fronteira em nenhum ponto. -/
theorem a_trilha_da_clausula_vazia_fica_no_separador (j : ℕ) :
    fronteira ([[]] : CNF n) j = ∅ := by
  cases j <;> simp [fronteira, varsDas, varsClausula]

/-- Execução-base satisfeita: sem separador, Palavra um e Verbo parado. -/
theorem a_formula_vazia_no_eixo (t : ℝ) :
    fronteira ([] : CNF 1) 0 = ∅ ∧ psibitDaFormula ([] : CNF 1) t = (true, 0) := by
  have hp : palavraDaFormula ([] : CNF 1) = true :=
    (a_palavra_e_o_sat _).2 formula_vazia_sat
  have hv : verboDaFormula ([] : CNF 1) t = 0 := by
    unfold verboDaFormula
    rw [descida_da_formula_vazia, sign_zero]
  refine ⟨o_inicio_e_o_separador_vazio _, ?_⟩
  change (palavraDaFormula ([] : CNF 1), verboDaFormula ([] : CNF 1) t) = (true, 0)
  rw [hp, hv]

/-- Execução-base contraditória: sem separador, Palavra zero e Verbo ainda lendo. -/
theorem a_clausula_vazia_no_eixo (t : ℝ) :
    fronteira ([[]] : CNF 1) 1 = ∅ ∧ psibitDaFormula ([[]] : CNF 1) t = (false, 1) := by
  have hp : palavraDaFormula ([[]] : CNF 1) = false := by
    apply Bool.eq_false_iff.mpr
    intro h
    exact clausula_vazia_nao_sat ((a_palavra_e_o_sat _).1 h)
  have hv : verboDaFormula ([[]] : CNF 1) t = 1 :=
    sign_pos (descida_da_clausula_vazia_positiva 1 t)
  refine ⟨a_trilha_da_clausula_vazia_fica_no_separador 1, ?_⟩
  change (palavraDaFormula ([[]] : CNF 1), verboDaFormula ([[]] : CNF 1) t) = (false, 1)
  rw [hp, hv]

#print axioms TGLExt.OInicioNoSeparador.a_formula_vazia_no_eixo
#print axioms TGLExt.OInicioNoSeparador.a_clausula_vazia_no_eixo

end TGLExt.OInicioNoSeparador
