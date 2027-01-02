import TGLExt.AOrdemFielNaFita
import TGLExt.CLRSLean.Chapter_34.Section_34_1_Polynomial_Time
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Reverse

set_option autoImplicit false

/-!
# A primeira componente de um par codificado

O programa copia as células anteriores ao primeiro `none` e para ao delimitador. A saída da pilha
fica invertida e é corrigida pela máquina de reversão. O resultado é `Prod.fst` sobre
`CLRS.Chapter34.pairEncoding`.
-/

namespace TGLExt.AOrdemFielNaFita

open Turing
open CLRS.Chapter34.Turing.PolyBuilder

/-- Controle da primeira projeção. -/
inductive RotuloPrimeiraProjecao (Γ : Type) where
  | copia | emite (a : Γ) | limpa | para
  deriving DecidableEq, Fintype

/-- Copia a primeira componente até o delimitador do par. -/
def programaPrimeiraProjecao (Γ : Type) [Fintype Γ] [DecidableEq Γ] : Program (Option Γ) Γ where
  Label := RotuloPrimeiraProjecao Γ
  main := .copia
  op
    | .copia => .popInput .para fun
        | some a => .emite a
        | none => .limpa
    | .emite a => .pushOutput a .copia
    | .limpa => .popInput .para fun _ => .limpa
    | .para => .halt

/-- Configuração da primeira projeção. -/
def cfgPrimeiraProjecao {Γ : Type} [Fintype Γ] [DecidableEq Γ] (label : RotuloPrimeiraProjecao Γ)
    (buffer : Option (Option Γ)) (input : List (Option Γ)) (output : List Γ) :
    BuilderCfg (programaPrimeiraProjecao Γ) where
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

/-- A segunda componente é consumida sem emissão antes da parada. -/
theorem limpaPrimeiraProjecao_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ] (y : List Γ)
    (output : List Γ) (buffer : Option (Option Γ)) :
    (flip Option.bind (step (programaPrimeiraProjecao Γ)))^[y.length + 2]
      (some (cfgPrimeiraProjecao .limpa buffer (y.map some) output)) =
        some (haltCfg (programaPrimeiraProjecao Γ) output) := by
  induction y generalizing buffer with
  | nil => rfl
  | cons a y ih =>
      rw [List.length_cons, show y.length + 1 + 2 = (y.length + 2) + 1 by omega,
        Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step (programaPrimeiraProjecao Γ)))^[1]
          (some (cfgPrimeiraProjecao .limpa buffer ((a :: y).map some) output)) =
          some (cfgPrimeiraProjecao .limpa (some (some a)) (y.map some) output) := rfl
      rw [hfirst]
      exact ih (some (some a))

/-- A primeira componente é copiada antes do delimitador e a cauda é abandonada. -/
theorem primeiraProjecao_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ] (x y : List Γ)
    (output : List Γ) (buffer : Option (Option Γ)) :
    (flip Option.bind (step (programaPrimeiraProjecao Γ)))^[2 * x.length + y.length + 3]
      (some (cfgPrimeiraProjecao .copia buffer
        (CLRS.Chapter34.pairEncoding x y) output)) =
        some (haltCfg (programaPrimeiraProjecao Γ) (x.reverse ++ output)) := by
  induction x generalizing output buffer with
  | nil =>
      simp only [List.length_nil, Nat.mul_zero, Nat.zero_add, List.reverse_nil,
        List.nil_append]
      rw [show y.length + 3 = (y.length + 2) + 1 by omega,
        Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step (programaPrimeiraProjecao Γ)))^[1]
          (some (cfgPrimeiraProjecao .copia buffer
            (CLRS.Chapter34.pairEncoding [] y) output)) =
          some (cfgPrimeiraProjecao .limpa (some none) (y.map some) output) := by
        simp [CLRS.Chapter34.pairEncoding, programaPrimeiraProjecao, cfgPrimeiraProjecao,
          flip, step, stepOp]
      rw [hfirst]
      simpa using limpaPrimeiraProjecao_eval y output (some none)
  | cons a x ih =>
      rw [List.length_cons, show 2 * (x.length + 1) + y.length + 3 =
        (2 * x.length + y.length + 3) + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step (programaPrimeiraProjecao Γ)))^[2]
          (some (cfgPrimeiraProjecao .copia buffer
            (CLRS.Chapter34.pairEncoding (a :: x) y) output)) =
          some (cfgPrimeiraProjecao .copia (some (some a))
            (CLRS.Chapter34.pairEncoding x y) (a :: output)) := by
        rfl
      rw [hfirst]
      simpa [List.reverse_cons, List.append_assoc] using ih (a :: output) (some (some a))

/-- Execução independente da primeira projeção antes da compilação. -/
def primeiraProjecao_reversa_run {Γ : Type} [Fintype Γ] [DecidableEq Γ] (x y : List Γ) :
    StateTransition.EvalsToInTime (step (programaPrimeiraProjecao Γ))
      (initialCfg (programaPrimeiraProjecao Γ) (CLRS.Chapter34.pairEncoding x y))
      (some (haltCfg (programaPrimeiraProjecao Γ) x.reverse))
      (2 * x.length + y.length + 3) := by
  refine ⟨⟨2 * x.length + y.length + 3, ?_⟩, le_rfl⟩
  change (flip Option.bind (step (programaPrimeiraProjecao Γ)))^[2 * x.length + y.length + 3]
    (some (cfgPrimeiraProjecao .copia none (CLRS.Chapter34.pairEncoding x y) [])) =
      some (haltCfg (programaPrimeiraProjecao Γ) x.reverse)
  simpa only [List.append_nil] using primeiraProjecao_eval x y [] none

/-- A saída invertida da primeira projeção é computada em tempo linear. -/
noncomputable def primeiraProjecao_reversa_computaEmTempoPolinomial
    (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    TM2ComputableInPolyTime (fun p : List Γ × List Γ => CLRS.Chapter34.pairEncoding p.1 p.2)
      id (fun p => p.1.reverse) where
  tm := compile (programaPrimeiraProjecao Γ)
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 3
  outputsFun p := by
    obtain ⟨x, y⟩ := p
    have run := compile_evalsToInTime (programaPrimeiraProjecao Γ)
      (primeiraProjecao_reversa_run x y)
    change TM2OutputsInTime (compile (programaPrimeiraProjecao Γ))
      (List.map id (CLRS.Chapter34.pairEncoding x y)) (some (List.map id x.reverse)) _
    simp only [List.map_id]
    simp only [encodeCfg_initialCfg, encodeCfg_haltCfg] at run
    refine { run with steps_le_m := run.steps_le_m.trans ?_ }
    simp [CLRS.Chapter34.pairEncoding, Polynomial.eval_add, Polynomial.eval_mul,
      Polynomial.eval_X]
    omega

/-- A primeira projeção é polinomial depois da reversão da saída. -/
noncomputable def primeiraProjecao_computaEmTempoPolinomial
    (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    TM2ComputableInPolyTime (fun p : List Γ × List Γ => CLRS.Chapter34.pairEncoding p.1 p.2)
      id Prod.fst := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (primeiraProjecao_reversa_computaEmTempoPolinomial Γ)
    (reverse_computableInPolyTime (Γ := Γ)))
  exact
    { tm := C.tm
      inputAlphabet := C.inputAlphabet
      outputAlphabet := C.outputAlphabet
      time := C.time
      outputsFun := fun p => by simpa [Function.comp_def] using C.outputsFun p }

#print axioms primeiraProjecao_eval
#print axioms primeiraProjecao_reversa_computaEmTempoPolinomial
#print axioms primeiraProjecao_computaEmTempoPolinomial

end TGLExt.AOrdemFielNaFita
