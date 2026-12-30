import TGLExt.OSinalDadasAsPassadas

set_option autoImplicit false

/-!
# A passada da inversão

Um laço local troca `litT` e `litF` e preserva os demais símbolos. Cada símbolo é emitido uma vez,
com custo um. A comutação com os codecs mostra que o resultado é a fita da fórmula invertida.

Prova-se `a_passada_do_inverso : PassadaDoInverso`: uma TM2 de tempo polinomial leva a fita da
fórmula à fita de `inverte f`.
-/

namespace TGLExt.APassadaDoInverso

open Turing
open CLRS.Chapter34.Turing.PolyBuilder
open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas
open TGLExt.AOperacaoEOSinal TGLExt.OSinalDadasAsPassadas

/-- A troca dos dois marcadores de literal; todos os demais símbolos ficam iguais. -/
private def inverteSimbolo : Simbolo → Simbolo
  | .litT => .litF
  | .litF => .litT
  | s => s

/-- O lado com a polaridade trocada. -/
private abbrev inverteLado (p : ℕ × Bool) : ℕ × Bool := (p.1, !p.2)

/-- Corpo local do laço: uma emissão por símbolo e custo unitário. -/
private def inversoBody : LoopBody Simbolo Simbolo where
  emit s := [inverteSimbolo s]
  cost _ := 1
  emit_length_le_cost := by
    intro s
    cases s <;> rfl

/-- Emitir um símbolo por item é o mapa local correspondente. -/
private theorem flatMap_inverteSimbolo (w : List Simbolo) :
    w.flatMap (fun s => [inverteSimbolo s]) = w.map inverteSimbolo := by
  induction w with
  | nil => rfl
  | cons s w ih => simp [ih]

/-- O mapa local troca a polaridade codificada de um literal. -/
private theorem map_codificaLiteral (p : ℕ × Bool) :
    (codificaLiteral p).map inverteSimbolo = codificaLiteral (inverteLado p) := by
  rcases p with ⟨i, b⟩
  cases b <;> simp [codificaLiteral, inverteSimbolo]

/-- O mapa local comuta com a codificação de uma cláusula. -/
private theorem map_codificaClausula (C : List (ℕ × Bool)) :
    (codificaClausula C).map inverteSimbolo = codificaClausula (C.map inverteLado) := by
  simp [codificaClausula, List.map_flatMap, List.flatMap_map, inverteSimbolo,
    map_codificaLiteral]

/-- A fita de uma fórmula não vazia é a primeira cláusula seguida da fita da cauda. -/
private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := by
  rw [fita_da_formula, fita_da_formula]
  simp [List.append_assoc]

/-- O mapa local comuta com a codificação da fórmula invertida. -/
private theorem map_codificaSoFormula_inverte (f : FormulaCrua) :
    (codificaSoFormula f).map inverteSimbolo = codificaSoFormula (inverte f) := by
  induction f with
  | nil => rfl
  | cons C f ih =>
      simp only [inverte, List.map_cons]
      rw [fita_cons, fita_cons, List.map_append, map_codificaClausula, ih]
      simp only [inverte]

/-- O laço local leva a fita de `f` à fita de `inverte f`. -/
private theorem laco_inverte_fita (f : FormulaCrua) :
    (codificaSoFormula f).flatMap inversoBody.emit = codificaSoFormula (inverte f) := by
  change (codificaSoFormula f).flatMap (fun s => [inverteSimbolo s]) = _
  rw [flatMap_inverteSimbolo, map_codificaSoFormula_inverte]

/-- A inversão tem TM2 de tempo polinomial, herdando o relógio linear do laço local. -/
noncomputable def inverso_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula inverte := by
  let M := boundedLoop_computableInPolyTime inversoBody
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro f
  have h := M.outputsFun (codificaSoFormula f)
  rw [laco_inverte_fita] at h
  exact h

/-- A passada da fita da fórmula à fita da fórmula invertida existe. -/
theorem a_passada_do_inverso : PassadaDoInverso :=
  ⟨inverso_computaEmTempoPolinomial⟩

end TGLExt.APassadaDoInverso
