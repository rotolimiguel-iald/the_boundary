import TGLExt.AOrdemFielNaFita
import TGLExt.ODAGDaEliminacao

set_option autoImplicit false

/-!
# Pertencimento de um índice a um prefixo

Um índice `i` é representado pela palavra de `i` símbolos de `Unit`. A busca estrutural genérica
procura essa palavra entre as palavras dos índices de `σ.take k`. Uma segunda máquina conserva o
primeiro bit da resposta e descarta o eventual índice da ocorrência, obtendo o booleano de presença.
-/

namespace TGLExt.AOrdemFielNaFita

open Turing
open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin
open CLRS.Chapter34.Turing.PolyBuilder
open Fronteira418

/-- Consulta unária de `j` à tabela das palavras unárias de `σ.take k`. -/
def entradaPertencimento (p : List ℕ × ℕ × ℕ) : List (TGLExt.TM2ProcuraCodigos.Simbolo Unit) :=
  TGLExt.TM2ProcuraCodigos.entradaBusca (List.replicate p.2.2 ())
    ((p.1.take p.2.1).map fun i => List.replicate i ())

/-- A primeira ocorrência da consulta na tabela do prefixo. -/
def buscaPertencimento (p : List ℕ × ℕ × ℕ) : Option ℕ :=
  TGLExt.TM2ProcuraCodigos.primeiroIndice (List.replicate p.2.2 ())
    ((p.1.take p.2.1).map fun i => List.replicate i ())

/-- A busca unária herda a máquina polinomial genérica. -/
noncomputable def buscaPertencimento_computaEmTempoPolinomial :
    TM2ComputableInPolyTime entradaPertencimento TGLExt.TM2ProcuraCodigos.codigoResposta
      buscaPertencimento := by
  let G := TGLExt.TM2ProcuraCodigos.primeiroIndice_computaEmTempoPolinomial Unit
  exact
    { tm := G.tm
      inputAlphabet := G.inputAlphabet
      outputAlphabet := G.outputAlphabet
      time := G.time
      outputsFun := fun p => G.outputsFun
        (List.replicate p.2.2 (), (p.1.take p.2.1).map fun i => List.replicate i ()) }

/-- A presença de uma palavra unária em uma tabela é a pertencimento à lista de índices. -/
theorem primeiroIndice_unario_isSome (τ : List ℕ) (j : ℕ) :
    (TGLExt.TM2ProcuraCodigos.primeiroIndice (List.replicate j ())
      (τ.map fun i => List.replicate i ())).isSome = decide (j ∈ τ) := by
  induction τ with
  | nil => rfl
  | cons i τ ih =>
      by_cases hij : i = j
      · subst i
        simp [TGLExt.TM2ProcuraCodigos.primeiroIndice]
      · have hne : List.replicate i () ≠ List.replicate j () := by
          intro h
          have hl := congrArg List.length h
          simp only [List.length_replicate] at hl
          exact hij hl
        have hji : j ≠ i := Ne.symm hij
        simp [TGLExt.TM2ProcuraCodigos.primeiroIndice, hne, hji, ih]

/-- A presença da palavra unária de `j` na tabela é a pertencimento ao prefixo. -/
theorem buscaPertencimento_isSome (σ : List ℕ) (k j : ℕ) :
    (buscaPertencimento (σ, k, j)).isSome = decide (j ∈ σ.take k) := by
  exact primeiroIndice_unario_isSome (σ.take k) j

/-- Controle da projeção do primeiro bit de uma palavra booleana. -/
inductive RotuloPrimeiroBit where
  | inicio | emite (b : Bool) | limpa | para
  deriving DecidableEq, Fintype

/-- Programa que emite o primeiro bit e consome a cauda sem emiti-la. -/
def programaPrimeiroBit : Program Bool Bool where
  Label := RotuloPrimeiroBit
  main := .inicio
  op
    | .inicio => .popInput .para fun b => .emite b
    | .emite b => .pushOutput b .limpa
    | .limpa => .popInput .para fun _ => .limpa
    | .para => .halt

/-- Configuração da projeção booleana. -/
def cfgPrimeiroBit (label : RotuloPrimeiroBit) (buffer : Option Bool)
    (input output : List Bool) : BuilderCfg programaPrimeiroBit where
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

/-- A cauda é consumida sem novas emissões. -/
theorem limpa_primeiroBit_eval (rest output : List Bool) (buffer : Option Bool) :
    (flip Option.bind (step programaPrimeiroBit))^[rest.length + 2]
      (some (cfgPrimeiroBit .limpa buffer rest output)) =
        some (haltCfg programaPrimeiroBit output) := by
  induction rest generalizing buffer with
  | nil => rfl
  | cons b rest ih =>
      rw [List.length_cons, show rest.length + 1 + 2 = (rest.length + 2) + 1 by omega,
        Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaPrimeiroBit))^[1]
          (some (cfgPrimeiroBit .limpa buffer (b :: rest) output)) =
          some (cfgPrimeiroBit .limpa (some b) rest output) := rfl
      rw [hfirst]
      exact ih (some b)

/-- A projeção conserva o primeiro bit de toda resposta da busca. -/
def primeiroBit_run (r : Option ℕ) :
    StateTransition.EvalsToInTime (step programaPrimeiroBit)
      (initialCfg programaPrimeiroBit (TGLExt.TM2ProcuraCodigos.codigoResposta r))
      (some (haltCfg programaPrimeiroBit (codificaSaida r.isSome)))
      ((TGLExt.TM2ProcuraCodigos.codigoResposta r).length + 3) := by
  cases r with
  | none =>
      refine ⟨⟨4, ?_⟩, le_rfl⟩
      rfl
  | some i =>
      have hfirst : (flip Option.bind (step programaPrimeiroBit))^[2]
          (some (cfgPrimeiroBit .inicio none
            (TGLExt.TM2ProcuraCodigos.codigoResposta (some i)) [])) =
          some (cfgPrimeiroBit .limpa (some true) (List.replicate i false) [true]) := rfl
      have hrest := limpa_primeiroBit_eval (List.replicate i false) [true] (some true)
      refine ⟨⟨(TGLExt.TM2ProcuraCodigos.codigoResposta (some i)).length + 3, ?_⟩, le_rfl⟩
      change (flip Option.bind (step programaPrimeiroBit))^[
          (List.replicate i false).length + 4]
        (some (cfgPrimeiroBit .inicio none
          (TGLExt.TM2ProcuraCodigos.codigoResposta (some i)) [])) = _
      rw [show (List.replicate i false).length + 4 =
          ((List.replicate i false).length + 2) + 2 by omega,
        Function.iterate_add_apply, hfirst, hrest]
      rfl

/-- A projeção do primeiro bit é linear. -/
noncomputable def primeiroBit_computaEmTempoPolinomial :
    TM2ComputableInPolyTime TGLExt.TM2ProcuraCodigos.codigoResposta codificaSaida Option.isSome where
  tm := compile programaPrimeiroBit
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := Polynomial.X + 3
  outputsFun r := by
    have run := compile_evalsToInTime programaPrimeiroBit (primeiroBit_run r)
    change TM2OutputsInTime (compile programaPrimeiroBit)
      (List.map id (TGLExt.TM2ProcuraCodigos.codigoResposta r))
      (some (List.map id (codificaSaida r.isSome))) _
    simp only [List.map_id]
    simp only [encodeCfg_initialCfg, encodeCfg_haltCfg] at run
    refine { run with steps_le_m := ?_ }
    simp [Polynomial.eval_add, Polynomial.eval_X]
    exact run.steps_le_m

/-- A pertencimento a `σ.take k` é computada por TM2 polinomial. -/
noncomputable def pertencimentoUnario_computaEmTempoPolinomial :
    TM2ComputableInPolyTime entradaPertencimento codificaSaida
      (fun p : List ℕ × ℕ × ℕ => decide (p.2.2 ∈ p.1.take p.2.1)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    buscaPertencimento_computaEmTempoPolinomial primeiroBit_computaEmTempoPolinomial)
  exact trocaSaida C (fun p => by
    simp only [Function.comp_def]
    exact congrArg codificaSaida (buscaPertencimento_isSome p.1 p.2.1 p.2.2))

#print axioms buscaPertencimento_isSome
#print axioms buscaPertencimento_computaEmTempoPolinomial
#print axioms primeiroBit_computaEmTempoPolinomial
#print axioms pertencimentoUnario_computaEmTempoPolinomial

end TGLExt.AOrdemFielNaFita
