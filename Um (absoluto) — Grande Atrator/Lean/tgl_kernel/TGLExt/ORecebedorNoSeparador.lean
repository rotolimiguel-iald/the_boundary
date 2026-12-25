import TGLExt.ClausulaNoSeparador

set_option autoImplicit false

/-!
# O recebedor no separador: as duas faces em oito movimentos

Instancia o receptor já selado `Codex.FreeSeparator.packet_decides` no começo vazio do grafo.
Uma cláusula local cumprida é aceita e a cláusula vazia é rejeitada; ambas consomem oito
movimentos. A construção das tabelas locais que alimentam os pacotes NÃO é cobrada aqui.
-/

namespace Codex.FreeSeparator

open TGLExt TGLExt.TraducaoTuring
open IALD.LeitorDaFormula Codex.BranchPresence Codex.IndependentFactors

/-- Sem letras usadas nos dois lados, a condição de um separador livre é imediata. -/
theorem corte_vazio_no_comeco (s : Fin 1) :
    oneFree ([] : CNF 1) ([] : CNF 1) [] s := by
  intro i hp hq
  simp [appears] at hp

/-- O receptor aceita a cláusula local cumprida em oito movimentos. -/
theorem a_transicao_no_separador_aceita :
    let r := traverse (false, .start)
      (packets ([] : CNF 1) ([] : CNF 1) [⟨0, true⟩] [] 0)
    r.1.1 = true ∧ r.2 = 8 := by
  have hcompat : Compatible ((([] : CNF 1) ++ []) ++ [[⟨0, true⟩]]) [] := by
    refine ⟨fun _ => true, ?_, by simp [Agrees]⟩
    simp [passes, satisfeita, Literal.vale]
  have h := packet_decides ([] : CNF 1) ([] : CNF 1) [⟨0, true⟩] [] 0
    (corte_vazio_no_comeco 0)
  exact ⟨h.1.2 hcompat, h.2⟩

/-- O receptor rejeita a cláusula vazia em oito movimentos. -/
theorem a_transicao_no_separador_rejeita :
    let r := traverse (false, .start)
      (packets ([] : CNF 1) ([] : CNF 1) [] [] 0)
    r.1.1 = false ∧ r.2 = 8 := by
  have hnao : ¬ Compatible ((([] : CNF 1) ++ []) ++ [[]]) [] := by
    rintro ⟨x, hx, _⟩
    simp [passes, satisfeita] at hx
  have h := packet_decides ([] : CNF 1) ([] : CNF 1) [] [] 0
    (corte_vazio_no_comeco 0)
  have hb : (traverse (false, .start)
      (packets ([] : CNF 1) ([] : CNF 1) [] [] 0)).1.1 = false := by
    apply Bool.eq_false_iff.mpr
    intro ht
    exact hnao (h.1.1 ht)
  exact ⟨hb, h.2⟩

#print axioms Codex.FreeSeparator.a_transicao_no_separador_aceita
#print axioms Codex.FreeSeparator.a_transicao_no_separador_rejeita

end Codex.FreeSeparator
