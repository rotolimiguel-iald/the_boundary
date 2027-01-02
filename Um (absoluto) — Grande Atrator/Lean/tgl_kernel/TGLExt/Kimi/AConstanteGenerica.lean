import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Macros
import TGLExt.CLRSLean.Chapter_34.Section_34_1_Polynomial_Time.Composition
import Mathlib.Tactic

set_option autoImplicit false

noncomputable section

namespace TGLExt.Kimi.AConstanteGenerica

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Controle de drenar a entrada e emitir uma única célula. -/
inductive Rotulo where
  | drena | emite | para
  deriving DecidableEq, Fintype

/-- Programa que drena tudo e emite `dummy`. -/
def programa {Γ : Type} [Fintype Γ] (dummy : Γ) : Program Γ Γ where
  Label := Rotulo
  main := .drena
  op
    | .drena => .popInput .emite fun _ => .drena
    | .emite => .pushOutput dummy .para
    | .para => .halt

/-- Configuração com os campos relevantes. -/
def cfg {Γ : Type} [Fintype Γ] (dummy : Γ) (label : Rotulo)
    (buffer : Option Γ) (input output : List Γ) : BuilderCfg (programa dummy) where
  label := some label
  buffer₁ := buffer
  buffer₂ := none
  test := false
  input := input
  output := output
  work₁ := []
  work₂ := []
  counter₁ := []
  counter₂ := []
  counter₃ := []

/-- A drenagem deixa a etiqueta de emissão após `|input| + 1` transições. -/
theorem drena_eval {Γ : Type} [Fintype Γ] (dummy : Γ) (input : List Γ) :
    (flip Option.bind (step (programa dummy)))^[input.length + 1]
      (some (cfg dummy .drena none input [])) =
    some (cfg dummy .emite none [] []) := by
  induction input with
  | nil => rfl
  | cons x xs ih =>
      rw [List.length_cons, show xs.length + 1 + 1 = (xs.length + 1) + 1 by omega,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programa dummy)))^[xs.length + 1]
        (some (cfg dummy .drena (some x) xs [])) = _
      exact ih

/-- Execução completa até `[dummy]`. -/
def corrida {Γ : Type} [Fintype Γ] (dummy : Γ) (input : List Γ) :
    EvalsToInTime (step (programa dummy)) (initialCfg (programa dummy) input)
      (some (haltCfg (programa dummy) [dummy])) (input.length + 3) := by
  have hd : EvalsToInTime (step (programa dummy)) (initialCfg (programa dummy) input)
      (some (cfg dummy .emite none [] [])) (input.length + 1) := by
    refine ⟨⟨input.length + 1, ?_⟩, le_rfl⟩
    simpa [initialCfg, cfg, programa] using drena_eval dummy input
  have he : EvalsToInTime (step (programa dummy)) (cfg dummy .emite none [] [])
      (some (cfg dummy .para none [] [dummy])) 1 := ⟨⟨1, rfl⟩, le_rfl⟩
  have hp : EvalsToInTime (step (programa dummy)) (cfg dummy .para none [] [dummy])
      (some (haltCfg (programa dummy) [dummy])) 1 := ⟨⟨1, rfl⟩, le_rfl⟩
  let full := EvalsToInTime.trans (step (programa dummy))
    (input.length + 1) 1 _ _ _ hd he
  let total := EvalsToInTime.trans (step (programa dummy))
    (1 + (input.length + 1)) 1 _ _ _ full hp
  convert total using 1
  omega

/-- Drenar e emitir uma célula tem relógio linear. -/
noncomputable def drenaUm_computaEmTempoPolinomial {Γ : Type} [Fintype Γ] [Inhabited Γ] :
    _root_.Turing.TM2ComputableInPolyTime id id (fun _ : List Γ => [(default : Γ)]) where
  tm := compile (programa (default : Γ))
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := Polynomial.X + 3
  outputsFun := fun input => by
    have run := compile_evalsToInTime (programa (default : Γ)) (corrida default input)
    simp only [encodeCfg_initialCfg, encodeCfg_haltCfg] at run
    simpa [_root_.Turing.TM2OutputsInTime, compile, Polynomial.eval_add,
      Polynomial.eval_X] using run

/-- Corpo que troca qualquer símbolo por uma palavra fixa. -/
def corpo {Γ : Type} (w : List Γ) : LoopBody Γ Γ where
  emit _ := w
  cost _ := w.length
  emit_length_le_cost _ := le_rfl

/-- Toda palavra fixa tem uma TM2 polinomial em qualquer alfabeto finito e habitado. -/
noncomputable def constante_computaEmTempoPolinomial {Γ : Type} [Fintype Γ] [Inhabited Γ]
    (w : List Γ) : _root_.Turing.TM2ComputableInPolyTime id id (fun _ : List Γ => w) := by
  let C := Classical.choice (_root_.Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (drenaUm_computaEmTempoPolinomial (Γ := Γ)) (boundedLoop_computableInPolyTime (corpo w)))
  simpa [Function.comp_def, corpo] using C

#print axioms corrida
#print axioms drenaUm_computaEmTempoPolinomial
#print axioms constante_computaEmTempoPolinomial

end TGLExt.Kimi.AConstanteGenerica
