import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Reverse
import TGLExt.CLRSLean.Chapter_34.Section_34_1_Polynomial_Time.Composition
import Mathlib.Tactic

set_option autoImplicit false

noncomputable section

/-!
# Transdução com estado em qualquer alfabeto finito

Uma especificação finita emite no máximo um símbolo por símbolo lido. A máquina reversa é compilada
pelo `PolyBuilder`; a reversão polinomial restaura a ordem direta.
-/

namespace TGLExt.Kimi.AMapaComEstadoGenerico

open StateTransition
open CLRS.Chapter34.Turing.PolyBuilder

/-- Especificação de uma transdução com controle finito. -/
structure Spec (Mode Γ : Type) where
  initial : Mode
  action : Mode → Γ → Option Γ × Mode

/-- Semântica direta a partir de um modo arbitrário. -/
def reescreveDe {Mode Γ : Type} (spec : Spec Mode Γ) : Mode → List Γ → List Γ
  | _, [] => []
  | mode, x :: xs =>
      match spec.action mode x with
      | (none, next) => reescreveDe spec next xs
      | (some y, next) => y :: reescreveDe spec next xs

/-- Semântica desde o modo inicial. -/
def reescreve {Mode Γ : Type} (spec : Spec Mode Γ) (xs : List Γ) : List Γ :=
  reescreveDe spec spec.initial xs

/-- Etiquetas do controlador; emitir e saltar custam duas transições por símbolo. -/
inductive Rotulo (Mode Γ : Type) where
  | scan (mode : Mode)
  | emit (mode : Mode) (x : Γ)
  | skip (mode : Mode)
  | finish
  deriving DecidableEq, Fintype

/-- Igualdade clássica das etiquetas, usada pelo compilador do PolyBuilder. -/
noncomputable instance decEqRotuloClassical (Mode Γ : Type) : DecidableEq (Rotulo Mode Γ) :=
  Classical.decEq _

/-- Próxima etiqueta determinada pela ação. -/
def target {Mode Γ : Type} (spec : Spec Mode Γ) (mode : Mode) (x : Γ) : Rotulo Mode Γ :=
  match spec.action mode x with
  | (none, next) => .skip next
  | (some y, next) => .emit next y

/-- Programa com saída em ordem reversa. -/
def programa {Mode Γ : Type} [DecidableEq Mode] [Fintype Mode] [Fintype Γ]
    (spec : Spec Mode Γ) : Program Γ Γ where
  Label := Rotulo Mode Γ
  main := .scan spec.initial
  op
    | .scan mode => .popInput .finish fun x => target spec mode x
    | .emit mode x => .pushOutput x (.scan mode)
    | .skip mode => .jump (.scan mode)
    | .finish => .halt

/-- Configuração com os campos usados explicitamente. -/
def cfg {Mode Γ : Type} [DecidableEq Mode] [Fintype Mode] [Fintype Γ]
    (spec : Spec Mode Γ) (label : Rotulo Mode Γ)
    (buffer : Option Γ) (input output : List Γ) : BuilderCfg (programa spec) where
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

/-- Configuração no laço de leitura. -/
def cfgScan {Mode Γ : Type} [DecidableEq Mode] [Fintype Mode] [Fintype Γ]
    (spec : Spec Mode Γ) (mode : Mode) (buffer : Option Γ)
    (input output : List Γ) : BuilderCfg (programa spec) :=
  cfg spec (.scan mode) buffer input output

/-- Avaliação exata do laço, com sufixo de saída arbitrário. -/
private theorem fase_eval {Mode Γ : Type} [DecidableEq Mode] [Fintype Mode] [Fintype Γ]
    (spec : Spec Mode Γ) (mode : Mode) (buffer : Option Γ) (input output : List Γ) :
    (flip Option.bind (step (programa spec)))^[2 * input.length + 1]
      (some (cfgScan spec mode buffer input output)) =
    some (cfg spec .finish none [] ((reescreveDe spec mode input).reverse ++ output)) := by
  induction input generalizing mode buffer output with
  | nil => rfl
  | cons x xs ih =>
      rw [show 2 * (x :: xs).length + 1 = (2 * xs.length + 1) + 1 + 1 by simp; omega,
        Function.iterate_succ_apply, Function.iterate_succ_apply]
      rcases haction : spec.action mode x with ⟨emitted, next⟩
      cases emitted with
      | none =>
          have htarget : target spec mode x = .skip next := by simp [target, haction]
          have hfirst : step (programa spec) (cfgScan spec mode buffer (x :: xs) output) =
              some (cfg spec (.skip next) (some x) xs output) := by
            change some (cfg spec (target spec mode x) (some x) xs output) = _
            rw [htarget]
          have hsecond : step (programa spec) (cfg spec (.skip next) (some x) xs output) =
              some (cfgScan spec next (some x) xs output) := rfl
          have hinner : flip Option.bind (step (programa spec))
              (some (cfgScan spec mode buffer (x :: xs) output)) =
              some (cfg spec (.skip next) (some x) xs output) := by
            change step (programa spec) (cfgScan spec mode buffer (x :: xs) output) = _
            exact hfirst
          have htwo : flip Option.bind (step (programa spec))
              (flip Option.bind (step (programa spec))
                (some (cfgScan spec mode buffer (x :: xs) output))) =
              some (cfgScan spec next (some x) xs output) := by
            rw [hinner]
            change step (programa spec) (cfg spec (.skip next) (some x) xs output) = _
            exact hsecond
          rw [htwo]
          simpa [reescreveDe, haction] using ih next (some x) output
      | some y =>
          have htarget : target spec mode x = .emit next y := by simp [target, haction]
          have hfirst : step (programa spec) (cfgScan spec mode buffer (x :: xs) output) =
              some (cfg spec (.emit next y) (some x) xs output) := by
            change some (cfg spec (target spec mode x) (some x) xs output) = _
            rw [htarget]
          have hsecond : step (programa spec) (cfg spec (.emit next y) (some x) xs output) =
              some (cfgScan spec next (some x) xs (y :: output)) := rfl
          have hinner : flip Option.bind (step (programa spec))
              (some (cfgScan spec mode buffer (x :: xs) output)) =
              some (cfg spec (.emit next y) (some x) xs output) := by
            change step (programa spec) (cfgScan spec mode buffer (x :: xs) output) = _
            exact hfirst
          have htwo : flip Option.bind (step (programa spec))
              (flip Option.bind (step (programa spec))
                (some (cfgScan spec mode buffer (x :: xs) output))) =
              some (cfgScan spec next (some x) xs (y :: output)) := by
            rw [hinner]
            change step (programa spec) (cfg spec (.emit next y) (some x) xs output) = _
            exact hsecond
          rw [htwo]
          simpa [reescreveDe, haction, List.reverse_cons, List.append_assoc] using
            ih next (some x) (y :: output)

/-- Número exato de transições, incluindo a parada. -/
def passos {Γ : Type} (input : List Γ) : ℕ := 2 * input.length + 2

/-- Execução reversa completa na semântica independente. -/
def corridaReversa {Mode Γ : Type} [DecidableEq Mode] [Fintype Mode] [Fintype Γ]
    (spec : Spec Mode Γ) (input : List Γ) :
    EvalsToInTime (step (programa spec)) (initialCfg (programa spec) input)
      (some (haltCfg (programa spec) (reescreve spec input).reverse)) (passos input) := by
  let beforeHalt := cfg spec .finish none [] (reescreve spec input).reverse
  have hphase := fase_eval spec spec.initial none input []
  have hphaseRun : EvalsToInTime (step (programa spec)) (initialCfg (programa spec) input)
      (some beforeHalt) (2 * input.length + 1) := by
    refine ⟨⟨2 * input.length + 1, ?_⟩, le_rfl⟩
    simpa [beforeHalt, initialCfg, cfgScan, cfg, reescreve, programa] using hphase
  have hhalt : EvalsToInTime (step (programa spec)) beforeHalt
      (some (haltCfg (programa spec) (reescreve spec input).reverse)) 1 :=
    ⟨⟨1, rfl⟩, le_rfl⟩
  let full := EvalsToInTime.trans (step (programa spec))
    (2 * input.length + 1) 1 _ beforeHalt _ hphaseRun hhalt
  convert full using 1
  simp [passos]
  omega

/-- A transdução reversa tem relógio linear. -/
noncomputable def maquinaReversa {Mode Γ : Type} [DecidableEq Mode] [Fintype Mode] [Fintype Γ]
    (spec : Spec Mode Γ) :
    _root_.Turing.TM2ComputableInPolyTime id id
      (fun input : List Γ => (reescreve spec input).reverse) where
  tm := compile (programa spec)
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 2
  outputsFun := fun input => by
    have builderRun := corridaReversa spec input
    have compiledRun := compile_evalsToInTime (programa spec) builderRun
    have machineRun : _root_.StateTransition.EvalsToInTime
        (compile (programa spec)).step (_root_.Turing.initList (compile (programa spec)) input)
        (some (_root_.Turing.haltList (compile (programa spec)) (reescreve spec input).reverse))
        (passos input) := by
      simpa only [encodeCfg_initialCfg, encodeCfg_haltCfg] using compiledRun
    have htime : passos input ≤ (2 * Polynomial.X + 2).eval input.length := by
      simp [passos]
    have boundedRun : _root_.StateTransition.EvalsToInTime
        (compile (programa spec)).step (_root_.Turing.initList (compile (programa spec)) input)
        (some (_root_.Turing.haltList (compile (programa spec)) (reescreve spec input).reverse))
        ((2 * Polynomial.X + 2).eval input.length) :=
      ⟨machineRun.toEvalsTo, machineRun.steps_le_m.trans htime⟩
    simpa [_root_.Turing.TM2OutputsInTime, compile] using boundedRun

/-- A transdução direta é polinomial por composição com a reversão. -/
noncomputable def maquina {Mode Γ : Type} [DecidableEq Mode] [Fintype Mode] [Fintype Γ]
    (spec : Spec Mode Γ) :
    _root_.Turing.TM2ComputableInPolyTime id id (reescreve spec) := by
  let composed := _root_.Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (maquinaReversa spec) (reverse_computableInPolyTime (Γ := Γ))
  simpa [Function.comp_def] using Classical.choice composed

/-- Saltar um prefixo inteiro quando a ação o ignora e preserva o modo. -/
theorem reescreve_pula {Mode Γ : Type} (spec : Spec Mode Γ) (mode : Mode) (L R : List Γ)
    (h : ∀ x ∈ L, spec.action mode x = (none, mode)) :
    reescreveDe spec mode (L ++ R) = reescreveDe spec mode R := by
  induction L with
  | nil => rfl
  | cons x L ih =>
      have hx := h x (by simp)
      rw [List.cons_append, reescreveDe]
      simp only [hx]
      exact ih (fun y hy => h y (by simp [hy]))

/-- Copiar um prefixo inteiro quando a ação o copia e preserva o modo. -/
theorem reescreve_copia {Mode Γ : Type} (spec : Spec Mode Γ) (mode : Mode) (L R : List Γ)
    (h : ∀ x ∈ L, spec.action mode x = (some x, mode)) :
    reescreveDe spec mode (L ++ R) = L ++ reescreveDe spec mode R := by
  induction L with
  | nil => rfl
  | cons x L ih =>
      have hx := h x (by simp)
      rw [List.cons_append, reescreveDe]
      simp only [hx, List.cons_append]
      rw [ih (fun y hy => h y (by simp [hy]))]

/-- Um único símbolo ignorado. -/
theorem reescreve_um {Mode Γ : Type} (spec : Spec Mode Γ) (mode next : Mode) (x : Γ) (R : List Γ)
    (h : spec.action mode x = (none, next)) : reescreveDe spec mode (x :: R) = reescreveDe spec next R := by
  rw [reescreveDe]
  simp only [h]

/-- Um único símbolo emitido. -/
theorem reescreve_emite {Mode Γ : Type} (spec : Spec Mode Γ) (mode next : Mode) (x y : Γ)
    (R : List Γ) (h : spec.action mode x = (some y, next)) :
    reescreveDe spec mode (x :: R) = y :: reescreveDe spec next R := by
  rw [reescreveDe]
  simp only [h]

#print axioms corridaReversa
#print axioms maquinaReversa
#print axioms maquina

end TGLExt.Kimi.AMapaComEstadoGenerico
