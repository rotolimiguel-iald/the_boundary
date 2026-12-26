import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Machine

set_option autoImplicit false

/-!
# Igualdade de duas listas numa TM2 concreta

As duas listas são intercaladas posição a posição. `none` no lado excedente marca
uma diferença de comprimento. A máquina percorre todos os pares, recorda apenas se
já encontrou diferença e responde depois de consumir toda a entrada.
-/

noncomputable section

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

namespace TGLExt.TM2IgualdadeListas

/-- Intercala duas listas, preservando explicitamente o excesso de qualquer lado. -/
def emparelha {Γ : Type} : List Γ → List Γ → List (Option Γ × Option Γ)
  | [], [] => []
  | a :: as, b :: bs => (some a, some b) :: emparelha as bs
  | a :: as, [] => (some a, none) :: emparelha as []
  | [], b :: bs => (none, some b) :: emparelha [] bs

/-- Um par é compatível quando ambos os lados têm o mesmo símbolo, ou ambos terminaram. -/
def compativel {Γ : Type} [DecidableEq Γ] : Option Γ × Option Γ → Bool
  | (some a, some b) => decide (a = b)
  | (none, none) => true
  | _ => false

/-- A leitura conjunta dos pares. -/
def todosCompativeis {Γ : Type} [DecidableEq Γ] (xs : List (Option Γ × Option Γ)) : Bool :=
  xs.all compativel

/-- O intercalamento é fiel à igualdade das duas listas. -/
theorem todosCompativeis_emparelha {Γ : Type} [DecidableEq Γ] (xs ys : List Γ) :
    todosCompativeis (emparelha xs ys) = decide (xs = ys) := by
  induction xs generalizing ys with
  | nil => cases ys <;> simp [emparelha, todosCompativeis, compativel]
  | cons a xs ih =>
      cases ys with
      | nil => simp [emparelha, todosCompativeis, compativel]
      | cons b ys =>
          by_cases h : a = b
          · subst b
            simpa [emparelha, todosCompativeis, compativel] using ih ys
          · simp [emparelha, todosCompativeis, compativel, h]

/-- Controle finito: ainda iguais, já diferentes, duas respostas e parada. -/
inductive Rotulo where
  | iguais | diferentes | respondeIgual | respondeDiferente | halt
  deriving DecidableEq, Fintype

/-- Programa linear da comparação intercalada. -/
def programa (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Program (Option Γ × Option Γ) Bool where
  Label := Rotulo
  main := .iguais
  op
    | .iguais => .popInput .respondeIgual fun p =>
        if compativel p then .iguais else .diferentes
    | .diferentes => .popInput .respondeDiferente fun _ => .diferentes
    | .respondeIgual => .pushOutput true .halt
    | .respondeDiferente => .pushOutput false .halt
    | .halt => .halt

/-- Configuração com o buffer da última posição lida explícito. -/
def cfg {Γ : Type} [Fintype Γ] [DecidableEq Γ] (rotulo : Rotulo)
    (entrada : List (Option Γ × Option Γ))
    (buffer : Option (Option Γ × Option Γ) := none) : BuilderCfg (programa Γ) :=
  { initialCfg (programa Γ) entrada with
    label := some rotulo
    buffer₁ := buffer }

/-- Depois de uma diferença, a máquina consome o restante e responde `false`. -/
private theorem diferentes_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs : List (Option Γ × Option Γ)) (buffer : Option (Option Γ × Option Γ)) :
    (flip Option.bind (step (programa Γ)))^[xs.length + 3]
      (some (cfg .diferentes xs buffer)) =
    some (haltCfg (programa Γ) [false]) := by
  induction xs generalizing buffer with
  | nil => rfl
  | cons x xs ih =>
      rw [show (x :: xs).length + 3 = (xs.length + 3) + 1 by simp,
        Function.iterate_succ_apply]
      change (flip Option.bind (step (programa Γ)))^[xs.length + 3]
        (some (cfg .diferentes xs (some x))) = _
      exact ih (some x)

/-- Sem diferença anterior, a saída é exatamente a conjunção dos testes locais. -/
private theorem iguais_eval {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs : List (Option Γ × Option Γ)) (buffer : Option (Option Γ × Option Γ)) :
    (flip Option.bind (step (programa Γ)))^[xs.length + 3]
      (some (cfg .iguais xs buffer)) =
    some (haltCfg (programa Γ) [todosCompativeis xs]) := by
  induction xs generalizing buffer with
  | nil => rfl
  | cons x xs ih =>
      rw [show (x :: xs).length + 3 = (xs.length + 3) + 1 by simp,
        Function.iterate_succ_apply]
      by_cases h : compativel x = true
      · rw [show (flip Option.bind (step (programa Γ)))
            (some (cfg .iguais (x :: xs) buffer)) = some (cfg .iguais xs (some x)) by
          simp [step, stepOp, cfg, initialCfg, programa, h, flip]]
        simpa [todosCompativeis, h] using ih (some x)
      · have hf : compativel x = false := Bool.eq_false_of_not_eq_true h
        rw [show (flip Option.bind (step (programa Γ)))
            (some (cfg .iguais (x :: xs) buffer)) = some (cfg .diferentes xs (some x)) by
          simp [step, stepOp, cfg, initialCfg, programa, hf, flip]]
        simpa [todosCompativeis, hf] using diferentes_eval xs (some x)

/-- Execução exata da comparação, incluindo a parada. -/
def igualdadeListas_run {Γ : Type} [Fintype Γ] [DecidableEq Γ]
    (xs : List (Option Γ × Option Γ)) :
    EvalsToInTime (step (programa Γ)) (initialCfg (programa Γ) xs)
      (some (haltCfg (programa Γ) [todosCompativeis xs])) (xs.length + 3) := by
  refine ⟨⟨xs.length + 3, ?_⟩, le_rfl⟩
  simpa [cfg, initialCfg, programa] using iguais_eval xs none

/-- Contrato de saída na semântica independente. -/
theorem igualdadeListas_builderOutputs (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    BuilderOutputs (programa Γ) (fun xs => [todosCompativeis xs]) (fun xs => xs.length + 3) := by
  intro xs
  exact ⟨igualdadeListas_run xs⟩

/-- O número de passos é limitado pelo polinômio `X + 3`. -/
noncomputable def igualdadeListas_polyBound (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    PolyBound (fun xs : List (Option Γ × Option Γ) => xs.length + 3) where
  polynomial := Polynomial.X + 3
  bound xs := by simp [Polynomial.eval_add, Polynomial.eval_X]

/-- Uma TM2 concreta lê os pares e produz a conjunção das igualdades locais. -/
noncomputable def todosCompativeis_computaEmTempoPolinomial
    (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime id id
      (fun xs : List (Option Γ × Option Γ) => [todosCompativeis xs]) :=
  ComputableInPolyTime (programa Γ) (fun xs => [todosCompativeis xs]) (fun xs => xs.length + 3)
    (Outputs.of_builder_run (igualdadeListas_builderOutputs Γ))
    (igualdadeListas_polyBound Γ)

/-- A saída booleana como uma fita de uma célula. -/
def codificaSaida (b : Bool) : List Bool := [b]

/-- A máquina compilada responde à igualdade das duas listas originais. -/
def saida_exata {Γ : Type} [Fintype Γ] [DecidableEq Γ] (xs ys : List Γ) :
    Turing.TM2OutputsInTime (compile (programa Γ)) (emparelha xs ys)
      (some (codificaSaida (decide (xs = ys)))) ((emparelha xs ys).length + 3) := by
  simpa [Turing.TM2OutputsInTime, codificaSaida, todosCompativeis_emparelha] using
    compile_evalsToInTime (programa Γ) (igualdadeListas_run (emparelha xs ys))

/-- Igualdade de duas listas finitas, em tempo linear no intercalamento. -/
noncomputable def igualdade_computaEmTempoPolinomial (Γ : Type) [Fintype Γ] [DecidableEq Γ] :
    Turing.TM2ComputableInPolyTime
      (fun p : List Γ × List Γ => emparelha p.1 p.2) codificaSaida
      (fun p : List Γ × List Γ => decide (p.1 = p.2)) where
  tm := compile (programa Γ)
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl Bool
  time := Polynomial.X + 3
  outputsFun
    | (xs, ys) => by
        simp only [compile, Equiv.refl]
        simp only [List.map_id]
        simpa [compile, codificaSaida, Polynomial.eval_add, Polynomial.eval_X] using saida_exata xs ys

#print axioms TGLExt.TM2IgualdadeListas.todosCompativeis_emparelha
#print axioms TGLExt.TM2IgualdadeListas.igualdadeListas_run
#print axioms TGLExt.TM2IgualdadeListas.todosCompativeis_computaEmTempoPolinomial
#print axioms TGLExt.TM2IgualdadeListas.igualdade_computaEmTempoPolinomial

end TGLExt.TM2IgualdadeListas
