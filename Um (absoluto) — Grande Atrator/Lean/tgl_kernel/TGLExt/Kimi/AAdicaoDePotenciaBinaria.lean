import TGLExt.ODecisorExaustivo
import TGLExt.Kimi.AProjecaoDoPrimeiroPar
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Reverse

set_option autoImplicit false

/-!
# Adding a power of two to a fixed-width binary accumulator

The accumulator is little-endian.  The operation skips `e` positions, then turns
successive `true` bits into `false` until the first `false`, which becomes
`true`.  Reaching the end while still carrying discards the carry.  Thus the
result has exactly the input width and its value is correct modulo `2 ^ width`.
-/

namespace TGLExt.AAdicaoDePotenciaBinaria

open Turing
open TGLExt TGLExt.APonteAoTM2 TGLExt.PonteCookLevin
open CLRS.Chapter34.Turing.PolyBuilder
open Fronteira418

/-- Fixed-width addition of `2 ^ e`, with a discarded overflow carry. -/
def adicionaPotenciaBinaria : ℕ → List Bool → List Bool
  | _, [] => []
  | 0, false :: rest => true :: rest
  | 0, true :: rest => false :: adicionaPotenciaBinaria 0 rest
  | e + 1, bit :: rest => bit :: adicionaPotenciaBinaria e rest

/-- The exact-value condition used by the fixed-width E1 accumulator. -/
def SemEstouro (e : ℕ) (w : List Bool) : Prop :=
  ODecisorExaustivo.val w + 2 ^ e < 2 ^ w.length

/-- Addition never changes the allocated width, including on overflow. -/
theorem adicionaPotenciaBinaria_length (e : ℕ) (w : List Bool) :
    (adicionaPotenciaBinaria e w).length = w.length := by
  induction w generalizing e with
  | nil => rfl
  | cons bit rest ih =>
      cases e with
      | zero =>
          cases bit with
          | false => rfl
          | true => simpa [adicionaPotenciaBinaria] using ih 0
      | succ e => simpa [adicionaPotenciaBinaria] using ih e

/-- The non-carrying base case is precisely the existing binary increment law. -/
theorem val_adicionaPotenciaBinaria_zero_false (rest : List Bool) :
    ODecisorExaustivo.val (adicionaPotenciaBinaria 0 (false :: rest)) =
      ODecisorExaustivo.val (false :: rest) + 1 := by
  simpa [adicionaPotenciaBinaria] using ODecisorExaustivo.val_inc 0 rest

/-- Modular correctness holds even when the final carry is truncated. -/
theorem val_adicionaPotenciaBinaria_mod (e : ℕ) (w : List Bool) :
    ODecisorExaustivo.val (adicionaPotenciaBinaria e w) ≡
      ODecisorExaustivo.val w + 2 ^ e [MOD 2 ^ w.length] := by
  induction w generalizing e with
  | nil =>
      change 0 % 1 = (0 + 2 ^ e) % 1
      simp only [Nat.zero_add, Nat.mod_one]
  | cons bit rest ih =>
      cases e with
      | zero =>
          cases bit with
          | false =>
              rw [val_adicionaPotenciaBinaria_zero_false]
              simp only [pow_zero]
              exact Nat.ModEq.refl _
          | true =>
              rw [adicionaPotenciaBinaria]
              have h := (ih 0).mul_left' 2
              have htwo : 2 + 2 * ODecisorExaustivo.val rest =
                  1 + (1 + 2 * ODecisorExaustivo.val rest) := by omega
              simpa [ODecisorExaustivo.val, pow_succ, Nat.mul_add, Nat.add_assoc,
                Nat.add_comm, Nat.add_left_comm, Nat.mul_comm, htwo] using h
      | succ e =>
          cases bit with
          | false =>
              have h := (ih e).mul_left' 2
              simpa [adicionaPotenciaBinaria, ODecisorExaustivo.val,
                pow_succ, Nat.mul_add, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm,
                Nat.mul_comm] using h
          | true =>
              have h := ((ih e).mul_left' 2).add_left 1
              simpa [adicionaPotenciaBinaria, ODecisorExaustivo.val,
                pow_succ, Nat.mul_add, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm,
                Nat.mul_comm] using h

/-- The output value is the explicitly reduced sum modulo the fixed width. -/
theorem val_adicionaPotenciaBinaria_eq_mod (e : ℕ) (w : List Bool) :
    ODecisorExaustivo.val (adicionaPotenciaBinaria e w) =
      (ODecisorExaustivo.val w + 2 ^ e) % 2 ^ w.length := by
  have h := val_adicionaPotenciaBinaria_mod e w
  unfold Nat.ModEq at h
  have hlt : ODecisorExaustivo.val (adicionaPotenciaBinaria e w) < 2 ^ w.length := by
    rw [← adicionaPotenciaBinaria_length]
    exact ODecisorExaustivo.val_lt _
  rw [Nat.mod_eq_of_lt hlt] at h
  exact h

/-- Under the E1 no-overflow condition, truncation never occurs and the value is exact. -/
theorem val_adicionaPotenciaBinaria (e : ℕ) (w : List Bool) (h : SemEstouro e w) :
    ODecisorExaustivo.val (adicionaPotenciaBinaria e w) =
      ODecisorExaustivo.val w + 2 ^ e := by
  rw [val_adicionaPotenciaBinaria_eq_mod]
  exact Nat.mod_eq_of_lt h

/-- The exponent is written first so that a streaming machine can load its unary counter. -/
def codificaEntradaAdicao (p : List Bool × List Unit) : List (Option Simbolo) :=
  CLRS.Chapter34.pairEncoding
    (List.replicate p.2.length Simbolo.tick) (codificaBits p.1)

/-- The pair encoding contains exactly the unary cells, the delimiter, and the bit cells. -/
theorem codificaEntradaAdicao_length (p : List Bool × List Unit) :
    (codificaEntradaAdicao p).length = p.2.length + p.1.length + 1 := by
  simp [codificaEntradaAdicao, CLRS.Chapter34.pairEncoding, codificaBits,
    List.length_append]
  omega

example : adicionaPotenciaBinaria 0 [false, true] = [true, true] := by decide
example : adicionaPotenciaBinaria 2 [false, false, false, true] =
    [false, false, true, true] := by decide
example : adicionaPotenciaBinaria 0 [true, true, false, true] =
    [false, false, true, true] := by decide
example : SemEstouro 2 [true, true, false] := by
  unfold SemEstouro
  decide
example : adicionaPotenciaBinaria 2 [true, true, false] = [true, true, true] := by decide
example : ODecisorExaustivo.val (adicionaPotenciaBinaria 2 [true, true, false]) =
    ODecisorExaustivo.val [true, true, false] + 2 ^ 2 := by decide
example : adicionaPotenciaBinaria 0 [true] = [false] := by decide
example : adicionaPotenciaBinaria 4 [] = [] := by decide

/-! ## The streaming TM2 -/

/-- Finite control for loading the exponent and propagating at most one carry. -/
inductive RotuloAdicaoPotencia where
  | carga | incrementa | mede | decide (bit : Bool) | copia (bit : Bool)
  | zera | ativa | resto | emiteResto (bit : Bool) | limpa | para
  deriving DecidableEq, Fintype

/--
The controller reads `pairEncoding (replicate e tick) (codificaBits w)`.  It loads
`e` counter cells, copies `e` bits, and then performs the carry.  Its output stack
is reversed and is corrected by the existing polynomial reversal machine.
-/
def programaAdicaoPotencia : Program (Option Simbolo) Simbolo where
  Label := RotuloAdicaoPotencia
  main := .carga
  op
    | .carga => .popInput .para fun
        | some Simbolo.tick => .incrementa
        | none => .mede
        | _ => .para
    | .incrementa => .inc₁ .carga
    | .mede => .popInput .limpa fun
        | some Simbolo.um => .decide true
        | some Simbolo.zero => .decide false
        | _ => .para
    | .decide true => .dec₁ .zera (.copia true)
    | .decide false => .dec₁ .ativa (.copia false)
    | .copia bit => .pushOutput (bitParaSimbolo bit) .mede
    | .zera => .pushOutput Simbolo.zero .mede
    | .ativa => .pushOutput Simbolo.um .resto
    | .resto => .popInput .para fun
        | some Simbolo.um => .emiteResto true
        | some Simbolo.zero => .emiteResto false
        | _ => .para
    | .emiteResto bit => .pushOutput (bitParaSimbolo bit) .resto
    | .limpa => .dec₁ .para .limpa
    | .para => .halt

/-- Builder configurations used by the streaming addition proof. -/
def cfgAdicaoPotencia (label : RotuloAdicaoPotencia)
    (buffer : Option (Option Simbolo)) (test : Bool)
    (input : List (Option Simbolo)) (output : List Simbolo) (counter : List Unit) :
    BuilderCfg programaAdicaoPotencia where
  label := some label
  buffer₁ := buffer
  buffer₂ := none
  test := test
  input := input
  output := output
  work₁ := []
  work₂ := []
  counter₁ := counter
  counter₂ := []
  counter₃ := []

/-- Every exponent cell is loaded into the unary counter in two transitions. -/
theorem carga_adicaoPotencia_eval (e : ℕ) (input : List (Option Simbolo))
    (buffer : Option (Option Simbolo)) (test : Bool) (counter : List Unit) :
    (flip Option.bind (step programaAdicaoPotencia))^[2 * e]
      (some (cfgAdicaoPotencia .carga buffer test
        (List.replicate e (some Simbolo.tick) ++ input) [] counter)) =
        some (cfgAdicaoPotencia .carga
          (if e = 0 then buffer else some (some Simbolo.tick)) test input []
          (List.replicate e () ++ counter)) := by
  induction e generalizing buffer counter with
  | zero => rfl
  | succ e ih =>
      rw [show 2 * (e + 1) = 2 * e + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaAdicaoPotencia))^[2]
          (some (cfgAdicaoPotencia .carga buffer test
            (List.replicate (e + 1) (some Simbolo.tick) ++ input) [] counter)) =
          some (cfgAdicaoPotencia .carga (some (some Simbolo.tick)) test
            (List.replicate e (some Simbolo.tick) ++ input) [] (() :: counter)) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      simpa [List.replicate_succ', List.append_assoc] using
        ih (some (some Simbolo.tick)) (() :: counter)

/-- After the carry stops, the remaining bits are copied to the reversed output. -/
theorem resto_adicaoPotencia_eval (w : List Bool) (output : List Simbolo)
    (buffer : Option (Option Simbolo)) (test : Bool) :
    (flip Option.bind (step programaAdicaoPotencia))^[2 * w.length + 2]
      (some (cfgAdicaoPotencia .resto buffer test
        ((codificaBits w).map some) output [])) =
        some (haltCfg programaAdicaoPotencia ((codificaBits w).reverse ++ output)) := by
  induction w generalizing output buffer test with
  | nil => rfl
  | cons bit rest ih =>
      rw [List.length_cons, show 2 * (rest.length + 1) + 2 =
        (2 * rest.length + 2) + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaAdicaoPotencia))^[2]
          (some (cfgAdicaoPotencia .resto buffer test
            ((codificaBits (bit :: rest)).map some) output [])) =
          some (cfgAdicaoPotencia .resto (some (some (bitParaSimbolo bit))) test
            ((codificaBits rest).map some) (bitParaSimbolo bit :: output) []) := by
        cases bit <;> rfl
      rw [hfirst]
      cases bit with
      | false =>
          simpa [codificaBits, List.reverse_cons, List.append_assoc, bitParaSimbolo] using
            ih (Simbolo.zero :: output) (some (some Simbolo.zero)) test
      | true =>
          simpa [codificaBits, List.reverse_cons, List.append_assoc, bitParaSimbolo] using
            ih (Simbolo.um :: output) (some (some Simbolo.um)) test

/-- An exhausted input cleans any unused exponent counter before halting. -/
theorem limpa_adicaoPotencia_eval (e : ℕ) (output : List Simbolo)
    (buffer : Option (Option Simbolo)) (test : Bool) :
    (flip Option.bind (step programaAdicaoPotencia))^[e + 2]
      (some (cfgAdicaoPotencia .limpa buffer test [] output (List.replicate e ()))) =
        some (haltCfg programaAdicaoPotencia output) := by
  induction e generalizing buffer test with
  | zero => rfl
  | succ e ih =>
      rw [show e + 1 + 2 = (e + 2) + 1 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaAdicaoPotencia))^[1]
          (some (cfgAdicaoPotencia .limpa buffer test [] output
            (List.replicate (e + 1) ()))) =
          some (cfgAdicaoPotencia .limpa buffer true [] output (List.replicate e ())) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      exact ih buffer true

/-- Exact remaining transition count after the exponent has been loaded. -/
def etapasAdicaoPotencia : ℕ → List Bool → ℕ
  | e, [] => e + 3
  | 0, false :: rest => 2 * rest.length + 5
  | 0, true :: rest => 3 + etapasAdicaoPotencia 0 rest
  | e + 1, _ :: rest => 3 + etapasAdicaoPotencia e rest

/-- The carry phase implements the pure recursive operation exactly. -/
theorem processo_adicaoPotencia_eval (w : List Bool) (e : ℕ) (output : List Simbolo)
    (buffer : Option (Option Simbolo)) (test : Bool) :
    (flip Option.bind (step programaAdicaoPotencia))^[etapasAdicaoPotencia e w]
      (some (cfgAdicaoPotencia .mede buffer test
        ((codificaBits w).map some) output (List.replicate e ()))) =
        some (haltCfg programaAdicaoPotencia
          ((codificaBits (adicionaPotenciaBinaria e w)).reverse ++ output)) := by
  induction w generalizing e output buffer test with
  | nil =>
      rw [etapasAdicaoPotencia, show e + 3 = (e + 2) + 1 by omega,
        Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaAdicaoPotencia))^[1]
          (some (cfgAdicaoPotencia .mede buffer test ((codificaBits []).map some) output
            (List.replicate e ()))) =
          some (cfgAdicaoPotencia .limpa none test [] output (List.replicate e ())) := rfl
      rw [hfirst]
      simpa [adicionaPotenciaBinaria, codificaBits] using
        limpa_adicaoPotencia_eval e output none test
  | cons bit rest ih =>
      cases e with
      | zero =>
          cases bit with
          | false =>
              rw [etapasAdicaoPotencia, show 2 * rest.length + 5 =
                (2 * rest.length + 2) + 3 by omega, Function.iterate_add_apply]
              have hfirst : (flip Option.bind (step programaAdicaoPotencia))^[3]
                  (some (cfgAdicaoPotencia .mede buffer test
                    ((codificaBits (false :: rest)).map some) output (List.replicate 0 ()))) =
                  some (cfgAdicaoPotencia .resto (some (some Simbolo.zero)) false
                    ((codificaBits rest).map some) (Simbolo.um :: output) []) := rfl
              rw [hfirst, resto_adicaoPotencia_eval]
              simp [adicionaPotenciaBinaria, codificaBits, List.reverse_cons,
                List.append_assoc]
          | true =>
              rw [etapasAdicaoPotencia, show 3 + etapasAdicaoPotencia 0 rest =
                etapasAdicaoPotencia 0 rest + 3 by omega, Function.iterate_add_apply]
              have hfirst : (flip Option.bind (step programaAdicaoPotencia))^[3]
                  (some (cfgAdicaoPotencia .mede buffer test
                    ((codificaBits (true :: rest)).map some) output (List.replicate 0 ()))) =
                  some (cfgAdicaoPotencia .mede (some (some Simbolo.um)) false
                    ((codificaBits rest).map some) (Simbolo.zero :: output) []) := rfl
              rw [hfirst]
              simpa [adicionaPotenciaBinaria, codificaBits, List.reverse_cons,
                List.append_assoc, bitParaSimbolo] using
                ih 0 (Simbolo.zero :: output) (some (some Simbolo.um)) false
      | succ e =>
          rw [etapasAdicaoPotencia, show 3 + etapasAdicaoPotencia e rest =
            etapasAdicaoPotencia e rest + 3 by omega, Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaAdicaoPotencia))^[3]
              (some (cfgAdicaoPotencia .mede buffer test
                ((codificaBits (bit :: rest)).map some) output (List.replicate (e + 1) ()))) =
              some (cfgAdicaoPotencia .mede (some (some (bitParaSimbolo bit))) true
                ((codificaBits rest).map some) (bitParaSimbolo bit :: output)
                (List.replicate e ())) := by
            rw [List.replicate_succ]
            cases bit <;> rfl
          rw [hfirst]
          cases bit with
          | false =>
              simpa [adicionaPotenciaBinaria, codificaBits, List.reverse_cons,
                List.append_assoc, bitParaSimbolo] using
                ih e (Simbolo.zero :: output) (some (some Simbolo.zero)) true
          | true =>
              simpa [adicionaPotenciaBinaria, codificaBits, List.reverse_cons,
                List.append_assoc, bitParaSimbolo] using
                ih e (Simbolo.um :: output) (some (some Simbolo.um)) true

/-- The loaded phase is linear in the unary exponent and the accumulator width. -/
theorem etapasAdicaoPotencia_le (e : ℕ) (w : List Bool) :
    etapasAdicaoPotencia e w ≤ e + 3 * w.length + 3 := by
  induction w generalizing e with
  | nil => simp [etapasAdicaoPotencia]
  | cons bit rest ih =>
      cases e with
      | zero =>
          cases bit with
          | false =>
              simp only [etapasAdicaoPotencia, List.length_cons]
              omega
          | true =>
              simp only [etapasAdicaoPotencia, List.length_cons]
              have h := ih 0
              omega
      | succ e =>
          cases bit <;> simp only [etapasAdicaoPotencia, List.length_cons]
          all_goals
            have h := ih e
            omega

/-- Complete execution from the CLRS pair encoding to the reversed output stack. -/
def adicaoPotencia_reversa_run (e : ℕ) (w : List Bool) :
    StateTransition.EvalsToInTime (step programaAdicaoPotencia)
      (initialCfg programaAdicaoPotencia
        (CLRS.Chapter34.pairEncoding (List.replicate e Simbolo.tick) (codificaBits w)))
      (some (haltCfg programaAdicaoPotencia
        (codificaBits (adicionaPotenciaBinaria e w)).reverse))
      (2 * e + 1 + etapasAdicaoPotencia e w) := by
  have hload :
      (flip Option.bind (step programaAdicaoPotencia))^[2 * e]
        (some (cfgAdicaoPotencia .carga none false
          (CLRS.Chapter34.pairEncoding (List.replicate e Simbolo.tick) (codificaBits w)) [] [])) =
        some (cfgAdicaoPotencia .carga
          (if e = 0 then none else some (some Simbolo.tick)) false
          (none :: (codificaBits w).map some) [] (List.replicate e ())) := by
    simpa [CLRS.Chapter34.pairEncoding, List.map_replicate, List.append_assoc] using
      carga_adicaoPotencia_eval e (none :: (codificaBits w).map some) none false []
  have hstart :
      (flip Option.bind (step programaAdicaoPotencia))^[2 * e + 1]
        (some (cfgAdicaoPotencia .carga none false
          (CLRS.Chapter34.pairEncoding (List.replicate e Simbolo.tick) (codificaBits w)) [] [])) =
        some (cfgAdicaoPotencia .mede (some none) false
          ((codificaBits w).map some) [] (List.replicate e ())) := by
    rw [show 2 * e + 1 = 1 + 2 * e by omega, Function.iterate_add_apply, hload]
    rfl
  refine ⟨⟨2 * e + 1 + etapasAdicaoPotencia e w, ?_⟩, le_rfl⟩
  change (flip Option.bind (step programaAdicaoPotencia))^[
      2 * e + 1 + etapasAdicaoPotencia e w]
    (some (cfgAdicaoPotencia .carga none false
      (CLRS.Chapter34.pairEncoding (List.replicate e Simbolo.tick) (codificaBits w)) [] [])) = _
  rw [show 2 * e + 1 + etapasAdicaoPotencia e w =
    etapasAdicaoPotencia e w + (2 * e + 1) by omega,
    Function.iterate_add_apply, hstart]
  simpa using processo_adicaoPotencia_eval w e [] (some none) false

/-- The exact run length is bounded by a linear polynomial in the encoded input length. -/
theorem adicaoPotencia_reversa_clock (e : ℕ) (w : List Bool) :
    2 * e + 1 + etapasAdicaoPotencia e w ≤
      3 * (CLRS.Chapter34.pairEncoding (List.replicate e Simbolo.tick)
        (codificaBits w)).length + 1 := by
  have h := etapasAdicaoPotencia_le e w
  simp [CLRS.Chapter34.pairEncoding, codificaBits, List.length_append]
  omega

/-- The reversed-output streaming algorithm is a TM2 with an explicit linear clock. -/
noncomputable def adicaoPotencia_reversa_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaEntradaAdicao id
      (fun p : List Bool × List Unit =>
        (codificaBits (adicionaPotenciaBinaria p.2.length p.1)).reverse) where
  tm := compile programaAdicaoPotencia
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 3 * Polynomial.X + 1
  outputsFun p := by
    obtain ⟨w, exponent⟩ := p
    have run := compile_evalsToInTime programaAdicaoPotencia
      (adicaoPotencia_reversa_run exponent.length w)
    change TM2OutputsInTime (compile programaAdicaoPotencia)
      (List.map id (codificaEntradaAdicao (w, exponent)))
      (some (List.map id
        (codificaBits (adicionaPotenciaBinaria exponent.length w)).reverse)) _
    simp only [List.map_id]
    simp only [encodeCfg_initialCfg, encodeCfg_haltCfg] at run
    refine { run with steps_le_m := run.steps_le_m.trans ?_ }
    have h := adicaoPotencia_reversa_clock exponent.length w
    simpa [codificaEntradaAdicao, Polynomial.eval_add, Polynomial.eval_mul,
      Polynomial.eval_X, Polynomial.eval_ofNat] using h

/-- The actual polynomial-time TM2 from an accumulator/unary-exponent pair to its updated bits. -/
noncomputable def adicaoPotencia_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaEntradaAdicao codificaBits
      (fun p : List Bool × List Unit => adicionaPotenciaBinaria p.2.length p.1) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    adicaoPotencia_reversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo)))
  exact
    { tm := C.tm
      inputAlphabet := C.inputAlphabet
      outputAlphabet := C.outputAlphabet
      time := C.time
      outputsFun := fun p => by simpa [Function.comp_def] using C.outputsFun p }

#print axioms adicionaPotenciaBinaria_length
#print axioms val_adicionaPotenciaBinaria
#print axioms adicaoPotencia_computaEmTempoPolinomial

end TGLExt.AAdicaoDePotenciaBinaria
