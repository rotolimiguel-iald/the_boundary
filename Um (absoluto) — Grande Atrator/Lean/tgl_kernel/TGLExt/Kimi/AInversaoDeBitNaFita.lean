import TGLExt.AOrdemFielNaFita
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Reverse

set_option autoImplicit false

/-!
# Inversão de uma posição de uma palavra binária

O construtor recebe `(i,w)` como `i` marcas seguidas dos bits de `w`. As marcas são carregadas em
um contador; cada bit anterior à posição `i` é copiado e decrementa o contador. Ao chegar a zero, o
próximo bit é invertido e a cauda é copiada. A pilha de saída fica na ordem inversa e é composta
com a máquina de reversão.
-/

namespace TGLExt.AOrdemFielNaFita

open Turing
open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin
open CLRS.Chapter34.Turing.PolyBuilder
open Fronteira418

/-- Controle da inversão pontual. -/
inductive RotuloInversao where
  | carga | incrementa | mede (b : Bool) | inverte (b : Bool) | copia (b : Bool)
  | resto | emiteResto (b : Bool) | limpa | para
  deriving DecidableEq, Fintype

/-- O bit no alfabeto da fita. -/
def bitInversao (b : Bool) : Simbolo := if b then Simbolo.um else Simbolo.zero

/-- O oposto do bit no alfabeto da fita. -/
def bitOposto (b : Bool) : Simbolo := if b then Simbolo.zero else Simbolo.um

/-- Programa de controle finito para inverter a posição indicada pelo contador. -/
def programaInversao : Program Simbolo Simbolo where
  Label := RotuloInversao
  main := .carga
  op
    | .carga => .popInput .limpa fun
        | .tick => .incrementa
        | .um => .mede true
        | .zero => .mede false
        | _ => .para
    | .incrementa => .inc₁ .carga
    | .mede b => .dec₁ (.inverte b) (.copia b)
    | .inverte b => .pushOutput (bitOposto b) .resto
    | .copia b => .pushOutput (bitInversao b) .carga
    | .resto => .popInput .para fun
        | .um => .emiteResto true
        | .zero => .emiteResto false
        | _ => .para
    | .emiteResto b => .pushOutput (bitInversao b) .resto
    | .limpa => .dec₁ .para .limpa
    | .para => .halt

/-- Configurações do construtor, com apenas entrada, saída e primeiro contador não triviais. -/
def cfgInversao (label : RotuloInversao) (buffer : Option Simbolo) (test : Bool)
    (input output : List Simbolo) (counter : List Unit) : BuilderCfg programaInversao where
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

/-- Uma transição elementar do construtor. -/
def transicaoInversao {c c' : BuilderCfg programaInversao}
    (h : step programaInversao c = some c') : StateTransition.EvalsToInTime
      (step programaInversao) c (some c') 1 :=
  ⟨⟨1, h⟩, le_rfl⟩

/-- Cada marca de entrada vira uma marca no contador. -/
theorem carga_marcas_eval (i : ℕ) (input : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) (counter : List Unit) :
    (flip Option.bind (step programaInversao))^[2 * i]
      (some (cfgInversao .carga buffer test (List.replicate i Simbolo.tick ++ input) [] counter)) =
        some (cfgInversao .carga (if i = 0 then buffer else some Simbolo.tick) test input []
          (List.replicate i () ++ counter)) := by
  induction i generalizing buffer counter with
  | zero => rfl
  | succ i ih =>
      rw [show 2 * (i + 1) = 2 * i + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaInversao))^[2]
          (some (cfgInversao .carga buffer test
            (List.replicate (i + 1) Simbolo.tick ++ input) [] counter)) =
          some (cfgInversao .carga (some Simbolo.tick) test
            (List.replicate i Simbolo.tick ++ input) [] (() :: counter)) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      simpa [List.replicate_succ', List.append_assoc] using ih (some Simbolo.tick) (() :: counter)

/-- Copiar uma cauda após a inversão preserva seus bits e limpa a entrada. -/
theorem resto_eval (w : List Bool) (output : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaInversao))^[2 * w.length + 2]
      (some (cfgInversao .resto buffer test (codificaBits w) output [])) =
        some (haltCfg programaInversao ((codificaBits w).reverse ++ output)) := by
  induction w generalizing output buffer test with
  | nil => rfl
  | cons b w ih =>
      rw [List.length_cons, show 2 * (w.length + 1) + 2 = (2 * w.length + 2) + 2 by omega,
        Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaInversao))^[2]
          (some (cfgInversao .resto buffer test (codificaBits (b :: w)) output [])) =
          some (cfgInversao .resto (some (bitInversao b)) test (codificaBits w)
            (bitInversao b :: output) []) := by
        cases b <;> rfl
      rw [hfirst]
      simpa [codificaBits, List.reverse_cons, List.append_assoc, bitInversao,
        Fronteira418.bitParaSimbolo] using ih (bitInversao b :: output) (some (bitInversao b)) test

/-- O número de transições depois de carregar `c` marcas. -/
def etapasInversao (c : ℕ) (w : List Bool) : ℕ :=
  match w with
  | [] => c + 3
  | _ :: rest =>
      match c with
      | 0 => 2 * rest.length + 5
      | c + 1 => 3 + etapasInversao c rest

/-- Uma posição anterior ao índice atual não participa mais da inversão. -/
theorem inverteEm_indice_ja_passado (i j : ℕ) (hij : i < j) (w : List Bool) :
    inverteEm [i] j w = w := by
  induction w generalizing j with
  | nil => rfl
  | cons b w ih =>
      have hne : j ≠ i := Nat.ne_of_gt hij
      simp [inverteEm, hne, ih (j + 1) (by omega)]

/-- A limpeza remove todas as marcas restantes do contador antes da parada. -/
theorem limpa_contador_eval (c : ℕ) (output : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaInversao))^[c + 2]
      (some (cfgInversao .limpa buffer test [] output (List.replicate c ()))) =
        some (haltCfg programaInversao output) := by
  induction c generalizing buffer test with
  | zero => rfl
  | succ c ih =>
      rw [show c + 1 + 2 = (c + 2) + 1 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaInversao))^[1]
          (some (cfgInversao .limpa buffer test [] output (List.replicate (c + 1) ()))) =
          some (cfgInversao .limpa buffer true [] output (List.replicate c ())) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      exact ih buffer true

/-- A execução restante inverte exatamente a posição `j + c` da palavra atual. -/
theorem processo_inversao_eval (c j : ℕ) (w : List Bool) (output : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaInversao))^[etapasInversao c w]
      (some (cfgInversao .carga buffer test (codificaBits w) output (List.replicate c ()))) =
        some (haltCfg programaInversao ((codificaBits (inverteEm [j + c] j w)).reverse ++ output)) := by
  induction c generalizing j w output buffer test with
  | zero =>
      cases w with
      | nil => rfl
      | cons b w =>
          rw [etapasInversao, show 2 * w.length + 5 = (2 * w.length + 2) + 3 by omega,
            Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaInversao))^[3]
              (some (cfgInversao .carga buffer test (codificaBits (b :: w)) output
                (List.replicate 0 ()))) =
              some (cfgInversao .resto (some (bitInversao b)) false (codificaBits w)
                (bitOposto b :: output) []) := by
            cases b <;> rfl
          rw [hfirst, resto_eval]
          simp [inverteEm, inverteEm_indice_ja_passado, codificaBits, List.reverse_cons,
            List.append_assoc, bitOposto]
          cases b <;> rfl
  | succ c ih =>
      cases w with
      | nil =>
          rw [etapasInversao, show c + 1 + 3 = (c + 3) + 1 by omega,
            Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaInversao))^[1]
              (some (cfgInversao .carga buffer test [] output (List.replicate (c + 1) ()))) =
              some (cfgInversao .limpa none test [] output (List.replicate (c + 1) ())) := rfl
          simp only [codificaBits, List.map_nil, List.reverse_nil, List.nil_append, inverteEm]
          rw [hfirst]
          simpa using limpa_contador_eval (c + 1) output none test
      | cons b w =>
          rw [etapasInversao, show 3 + etapasInversao c w = etapasInversao c w + 3 by omega,
            Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaInversao))^[3]
              (some (cfgInversao .carga buffer test (codificaBits (b :: w)) output
                (List.replicate (c + 1) ()))) =
              some (cfgInversao .carga (some (bitInversao b)) true (codificaBits w)
                (bitInversao b :: output) (List.replicate c ())) := by
            rw [List.replicate_succ]
            cases b <;> rfl
          rw [hfirst]
          rw [ih (j + 1) w (bitInversao b :: output) (some (bitInversao b)) true]
          have hne : j ≠ c + (j + 1) := by omega
          cases b <;> simp [inverteEm, hne, codificaBits, List.reverse_cons, List.append_assoc,
            bitInversao, Nat.add_comm, Nat.add_left_comm]

/-- O restante da execução é linear na posição e na palavra. -/
theorem etapasInversao_le (c : ℕ) (w : List Bool) :
    etapasInversao c w ≤ c + 3 * w.length + 3 := by
  induction c generalizing w with
  | zero =>
      cases w with
      | nil => simp [etapasInversao]
      | cons b w =>
          simp only [etapasInversao, List.length_cons]
          omega
  | succ c ih =>
      cases w with
      | nil => simp [etapasInversao]
      | cons b w =>
          simp only [etapasInversao, List.length_cons]
          have h := ih w
          omega

/-- Execução completa da saída invertida, desde a configuração inicial. -/
def inversao_reversa_run (i : ℕ) (w : List Bool) :
    StateTransition.EvalsToInTime (step programaInversao)
      (initialCfg programaInversao (List.replicate i Simbolo.tick ++ codificaBits w))
      (some (haltCfg programaInversao (codificaBits (inverteEm [i] 0 w)).reverse))
      (2 * i + etapasInversao i w) := by
  have hload : (flip Option.bind (step programaInversao))^[2 * i]
      (some (cfgInversao .carga none false
        (List.replicate i Simbolo.tick ++ codificaBits w) [] [])) =
        some (cfgInversao .carga (if i = 0 then none else some Simbolo.tick) false
          (codificaBits w) [] (List.replicate i ())) := by
    simpa using carga_marcas_eval i (codificaBits w) none false []
  have hprocess := processo_inversao_eval i 0 w []
    (if i = 0 then none else some Simbolo.tick) false
  exact ⟨⟨2 * i + etapasInversao i w, by
    change (flip Option.bind (step programaInversao))^[2 * i + etapasInversao i w]
      (some (cfgInversao .carga none false
        (List.replicate i Simbolo.tick ++ codificaBits w) [] [])) = _
    rw [show 2 * i + etapasInversao i w = etapasInversao i w + 2 * i by omega,
      Function.iterate_add_apply, hload]
    simpa using hprocess⟩, le_rfl⟩

/-- A saída invertida é computada pelo construtor em tempo linear. -/
noncomputable def inversao_reversa_computaEmTempoPolinomial :
    TM2ComputableInPolyTime
      (fun p : ℕ × List Bool => List.replicate p.1 Simbolo.tick ++ codificaBits p.2)
      id (fun p => (codificaBits (inverteEm [p.1] 0 p.2)).reverse) where
  tm := compile programaInversao
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 3 * Polynomial.X + 3
  outputsFun p := by
    obtain ⟨i, w⟩ := p
    have run := compile_evalsToInTime programaInversao (inversao_reversa_run i w)
    change TM2OutputsInTime (compile programaInversao)
      (List.map id (List.replicate i Simbolo.tick ++ codificaBits w))
      (some (List.map id (codificaBits (inverteEm [i] 0 w)).reverse)) _
    simp only [List.map_id]
    simp only [encodeCfg_initialCfg, encodeCfg_haltCfg] at run
    refine { run with steps_le_m := run.steps_le_m.trans ?_ }
    have h := etapasInversao_le i w
    simp [codificaBits, List.length_append, List.length_replicate, List.length_map,
      Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X,
      Polynomial.eval_ofNat]
    omega

/-- A inversão pontual é polinomial depois da reversão da pilha de saída. -/
noncomputable def inversaoPontual_computaEmTempoPolinomial :
    TM2ComputableInPolyTime
      (fun p : ℕ × List Bool => List.replicate p.1 Simbolo.tick ++ codificaBits p.2)
      id (fun p => codificaBits (inverteEm [p.1] 0 p.2)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    inversao_reversa_computaEmTempoPolinomial (reverse_computableInPolyTime (Γ := Simbolo)))
  exact trocaSaida C (fun p => by simp)

#print axioms inversao_reversa_run
#print axioms inversao_reversa_computaEmTempoPolinomial
#print axioms inversaoPontual_computaEmTempoPolinomial

end TGLExt.AOrdemFielNaFita
