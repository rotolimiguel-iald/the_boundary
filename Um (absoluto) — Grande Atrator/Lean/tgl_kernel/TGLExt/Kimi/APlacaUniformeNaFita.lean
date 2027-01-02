import TGLExt.Kimi.AAlvoTipadoDoNomeUnico
import TGLExt.OLeitorDoNomeProprio

set_option autoImplicit false

/-!
# Placas uniformes na fita

Uma placa uniforme associa a cada fórmula crua quatro tabelas por altura, prova sua completude
semântica e fornece um escritor polinomial da lista das consultas.  A existência semântica por
entrada é provada separadamente pela família unitária.  Nenhum escritor ou habitante da estrutura
uniforme é construído aqui.
-/

namespace TGLExt.Kimi.APlacaUniformeNaFita

open Turing
open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.OLeitorDoNomeProprio TGLExt.ONomeProprioEAPlacaAjustada
open TGLExt.Kimi.AAlvoTipadoDoNomeUnico

/-- Quatro tabelas por altura, na dimensão própria da fórmula crua `f`. -/
abbrev PlacaPorEntrada (f : FormulaCrua) := (k : ℕ) → Fin 4 → Tabela (nomesDaFita f) k

/-- A placa local seleciona um Nome próprio sempre que a CNF da entrada é satisfazível. -/
def CompletaNaEntrada (f : FormulaCrua) (P : PlacaPorEntrada f) : Prop :=
  SAT (paraCNF f) → ∃ k ≤ nomesDaFita f + 2, ∃ i,
    daNomeProprio (P k i) (osNomes (paraCNF f))

/-- As consultas, ordenadas por altura, índice da tabela e letra da fórmula. -/
def consultasDaPlaca (f : FormulaCrua) (P : PlacaPorEntrada f) : List FormulaTipada :=
  (List.range (nomesDaFita f + 3)).flatMap fun k =>
    (List.finRange 4).flatMap fun i =>
      (List.finRange (nomesDaFita f)).map fun l =>
        (⟨nomesDaFita f + k * (nomesDaFita f + 1),
          [⟨letraDaFormula k l, true⟩] :: comTabela (paraCNF f) (P k i)⟩ : FormulaTipada)

/-- Cada consulta termina com o marcador `Sum.inr ()`; os símbolos da fórmula usam `Sum.inl`. -/
def codificaConsultas (consultas : List FormulaTipada) : List (Sum Simbolo Unit) :=
  consultas.flatMap fun φ =>
    (codificaSoFormula (aFormulaNaFita φ.2)).map Sum.inl ++ [Sum.inr ()]

/-- Um escritor polinomial das consultas de uma placa uniforme. -/
def EscritorDaPlacaNaFita (P : ∀ f : FormulaCrua, PlacaPorEntrada f) : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaConsultas
    (fun f => consultasDaPlaca f (P f)))

/-- Placa uniforme: a família de placas, sua completude e seu escritor polinomial. -/
structure PlacaUniformeNaFita where
  P : ∀ f : FormulaCrua, PlacaPorEntrada f
  completa : ∀ f, CompletaNaEntrada f (P f)
  escritor : EscritorDaPlacaNaFita P

/-- Toda entrada possui semanticamente uma placa de quatro tabelas por altura. -/
theorem existe_placa_semantica_por_entrada (f : FormulaCrua) :
    ∃ P : PlacaPorEntrada f, CompletaNaEntrada f P := by
  classical
  let Φ : Finset (CNF (nomesDaFita f)) := {paraCNF f}
  have ht : Φ.card * 13 ^ 4 < 16 ^ 4 := by
    convert a_largura_da_placa 1 using 1 <;> norm_num [Φ]
  obtain ⟨P, hP⟩ := a_placa_ajustada_serve_toda_formula_da_familia Φ 4 ht
  refine ⟨P, ?_⟩
  intro hsat
  exact (hP (paraCNF f) (by simp [Φ])).mp hsat

#print axioms existe_placa_semantica_por_entrada

end TGLExt.Kimi.APlacaUniformeNaFita
