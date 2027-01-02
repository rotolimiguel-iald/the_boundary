import TGLExt.Kimi.AConsultaPontualGF2

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# Extensão do candidato por uma célula nula

A entrada é `pos` marcas seguidas dos bits do candidato.  O controlador copia os bits e decrementa
a posição.  Se a posição é alcançada, a palavra já tem comprimento suficiente; se a entrada acaba,
inclusive no corte exato `pos = w.length`, um bit falso é acrescentado.  A pilha de saída é revertida
pela máquina polinomial já disponível.
-/

namespace TGLExt.Kimi.APaddingCandidatoGF2

open Turing StateTransition
open TGLExt TGLExt.APonteAoTM2 TGLExt.PonteCookLevin
open TGLExt.AOrdemFielNaFita
open TGLExt.Kimi.ABackendBooleanoGF2 TGLExt.Kimi.AExecutoraSerialGF2
open CLRS.Chapter34.Turing.PolyBuilder
open Fronteira418

/-- Controle fixo da extensão do candidato. -/
inductive RotuloPadding where
  | carga | incrementa | mede (b : Bool) | copia (b : Bool) | dentro (b : Bool)
  | resto | emiteResto (b : Bool) | estende | limpa | para
  deriving DecidableEq, Fintype

/-- Cópia com extensão somente no esgotamento da palavra. -/
def programaPadding : Program Simbolo Simbolo where
  Label := RotuloPadding
  main := .carga
  op
    | .carga => .popInput .estende fun
        | .tick => .incrementa
        | .um => .mede true
        | .zero => .mede false
        | _ => .para
    | .incrementa => .inc₁ .carga
    | .mede b => .dec₁ (.dentro b) (.copia b)
    | .copia b => .pushOutput (bitInversao b) .carga
    | .dentro b => .pushOutput (bitInversao b) .resto
    | .resto => .popInput .para fun
        | .um => .emiteResto true
        | .zero => .emiteResto false
        | _ => .para
    | .emiteResto b => .pushOutput (bitInversao b) .resto
    | .estende => .pushOutput Simbolo.zero .limpa
    | .limpa => .dec₁ .para .limpa
    | .para => .halt

/-- Configuração com entrada, saída e o contador da posição. -/
def cfgPadding (label : RotuloPadding) (buffer : Option Simbolo) (test : Bool)
    (input output : List Simbolo) (counter : List Unit) : BuilderCfg programaPadding where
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

/-- Cada marca da posição entra no contador. -/
theorem carga_marcas_padding (i : ℕ) (input : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) (counter : List Unit) :
    (flip Option.bind (step programaPadding))^[2 * i]
      (some (cfgPadding .carga buffer test (List.replicate i Simbolo.tick ++ input) [] counter)) =
        some (cfgPadding .carga (if i = 0 then buffer else some Simbolo.tick) test input []
          (List.replicate i () ++ counter)) := by
  induction i generalizing buffer counter with
  | zero => rfl
  | succ i ih =>
      rw [show 2 * (i + 1) = 2 * i + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaPadding))^[2]
          (some (cfgPadding .carga buffer test
            (List.replicate (i + 1) Simbolo.tick ++ input) [] counter)) =
          some (cfgPadding .carga (some Simbolo.tick) test
            (List.replicate i Simbolo.tick ++ input) [] (() :: counter)) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      simpa [List.replicate_succ', List.append_assoc] using ih (some Simbolo.tick) (() :: counter)

/-- A cauda posterior à posição é copiada sem extensão. -/
theorem resto_padding_eval (w : List Bool) (output : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaPadding))^[2 * w.length + 2]
      (some (cfgPadding .resto buffer test (codificaBits w) output [])) =
        some (haltCfg programaPadding ((codificaBits w).reverse ++ output)) := by
  induction w generalizing output buffer test with
  | nil => rfl
  | cons b w ih =>
      rw [List.length_cons, show 2 * (w.length + 1) + 2 = (2 * w.length + 2) + 2 by omega,
        Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaPadding))^[2]
          (some (cfgPadding .resto buffer test (codificaBits (b :: w)) output [])) =
          some (cfgPadding .resto (some (bitInversao b)) test (codificaBits w)
            (bitInversao b :: output) []) := by
        cases b <;> rfl
      rw [hfirst]
      simpa [codificaBits, List.reverse_cons, List.append_assoc, bitInversao,
        Fronteira418.bitParaSimbolo] using ih (bitInversao b :: output) (some (bitInversao b)) test

/-- O contador restante é apagado antes da parada. -/
theorem limpa_padding_eval (c : ℕ) (output : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaPadding))^[c + 2]
      (some (cfgPadding .limpa buffer test [] output (List.replicate c ()))) =
        some (haltCfg programaPadding output) := by
  induction c generalizing buffer test with
  | zero => rfl
  | succ c ih =>
      rw [show c + 1 + 2 = (c + 2) + 1 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaPadding))^[1]
          (some (cfgPadding .limpa buffer test [] output (List.replicate (c + 1) ()))) =
          some (cfgPadding .limpa buffer true [] output (List.replicate c ())) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      exact ih buffer true

/-- Número exato de transições depois da carga da posição. -/
def etapasPadding (c : ℕ) (w : List Bool) : ℕ :=
  match w with
  | [] => c + 4
  | _ :: rest =>
      match c with
      | 0 => 2 * rest.length + 5
      | c + 1 => 3 + etapasPadding c rest

/-- O processo calcula exatamente `garanteCandidato`, inclusive no corte de comprimento igual. -/
theorem processo_padding_eval (c : ℕ) (w : List Bool) (output : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaPadding))^[etapasPadding c w]
      (some (cfgPadding .carga buffer test (codificaBits w) output (List.replicate c ()))) =
        some (haltCfg programaPadding
          ((codificaBits (garanteCandidato w c)).reverse ++ output)) := by
  induction c generalizing w output buffer test with
  | zero =>
      cases w with
      | nil => rfl
      | cons b w =>
          rw [etapasPadding, show 2 * w.length + 5 = (2 * w.length + 2) + 3 by omega,
            Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaPadding))^[3]
              (some (cfgPadding .carga buffer test (codificaBits (b :: w)) output
                (List.replicate 0 ()))) =
              some (cfgPadding .resto (some (bitInversao b)) false (codificaBits w)
                (bitInversao b :: output) []) := by
            cases b <;> rfl
          rw [hfirst, resto_padding_eval]
          simp [garanteCandidato, codificaBits, List.reverse_cons, List.append_assoc, bitInversao]
  | succ c ih =>
      cases w with
      | nil =>
          rw [etapasPadding, show c + 1 + 4 = (c + 1 + 2) + 2 by omega,
            Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaPadding))^[2]
              (some (cfgPadding .carga buffer test [] output (List.replicate (c + 1) ()))) =
              some (cfgPadding .limpa none test [] (Simbolo.zero :: output)
                (List.replicate (c + 1) ())) := rfl
          simp only [codificaBits, List.map_nil, garanteCandidato, List.length_nil,
            Nat.not_lt_zero, ↓reduceIte, List.nil_append, List.map_cons, List.map_nil,
            List.reverse_cons, List.reverse_nil, List.nil_append]
          rw [hfirst]
          simpa [bitInversao, Fronteira418.bitParaSimbolo] using
            limpa_padding_eval (c + 1) (Simbolo.zero :: output) none test
      | cons b w =>
          rw [etapasPadding, show 3 + etapasPadding c w = etapasPadding c w + 3 by omega,
            Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaPadding))^[3]
              (some (cfgPadding .carga buffer test (codificaBits (b :: w)) output
                (List.replicate (c + 1) ()))) =
              some (cfgPadding .carga (some (bitInversao b)) true (codificaBits w)
                (bitInversao b :: output) (List.replicate c ())) := by
            rw [List.replicate_succ]
            cases b <;> rfl
          rw [hfirst, ih w (bitInversao b :: output) (some (bitInversao b)) true]
          by_cases hc : c < w.length <;>
            simp [garanteCandidato, hc, codificaBits, List.reverse_cons, List.append_assoc,
              bitInversao]

/-- Cota linear do processo depois da carga. -/
theorem etapasPadding_le (c : ℕ) (w : List Bool) :
    etapasPadding c w ≤ 3 * c + 2 * w.length + 5 := by
  induction c generalizing w with
  | zero =>
      cases w with
      | nil => simp [etapasPadding]
      | cons b w => simp only [etapasPadding, List.length_cons]; omega
  | succ c ih =>
      cases w with
      | nil => simp [etapasPadding]; omega
      | cons b w =>
          simp only [etapasPadding, List.length_cons]
          have h := ih w
          omega

/-- Execução completa antes da compilação, com a saída ainda invertida. -/
def padding_reverso_run (i : ℕ) (w : List Bool) :
    EvalsToInTime (step programaPadding)
      (initialCfg programaPadding (List.replicate i Simbolo.tick ++ codificaBits w))
      (some (haltCfg programaPadding (codificaBits (garanteCandidato w i)).reverse))
      (2 * i + etapasPadding i w) := by
  have hload : (flip Option.bind (step programaPadding))^[2 * i]
      (some (cfgPadding .carga none false
        (List.replicate i Simbolo.tick ++ codificaBits w) [] [])) =
        some (cfgPadding .carga (if i = 0 then none else some Simbolo.tick) false
          (codificaBits w) [] (List.replicate i ())) := by
    simpa using carga_marcas_padding i (codificaBits w) none false []
  have hprocess := processo_padding_eval i w []
    (if i = 0 then none else some Simbolo.tick) false
  exact ⟨⟨2 * i + etapasPadding i w, by
    change (flip Option.bind (step programaPadding))^[2 * i + etapasPadding i w]
      (some (cfgPadding .carga none false
        (List.replicate i Simbolo.tick ++ codificaBits w) [] [])) = _
    rw [show 2 * i + etapasPadding i w = etapasPadding i w + 2 * i by omega,
      Function.iterate_add_apply, hload]
    simpa using hprocess⟩, le_rfl⟩

/-- O controlador calcula a palavra estendida em ordem inversa e tempo linear. -/
noncomputable def padding_reverso_computaEmTempoPolinomial :
    TM2ComputableInPolyTime
      (fun p : ℕ × List Bool => List.replicate p.1 Simbolo.tick ++ codificaBits p.2)
      id (fun p => (codificaBits (garanteCandidato p.2 p.1)).reverse) where
  tm := compile programaPadding
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 5 * Polynomial.X + 5
  outputsFun p := by
    obtain ⟨i, w⟩ := p
    have run := compile_evalsToInTime programaPadding (padding_reverso_run i w)
    change TM2OutputsInTime (compile programaPadding)
      (List.map id (List.replicate i Simbolo.tick ++ codificaBits w))
      (some (List.map id (codificaBits (garanteCandidato w i)).reverse)) _
    simp only [List.map_id]
    simp only [encodeCfg_initialCfg, encodeCfg_haltCfg] at run
    refine { run with steps_le_m := run.steps_le_m.trans ?_ }
    have h := etapasPadding_le i w
    simp [codificaBits, List.length_append, List.length_replicate, List.length_map,
      Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X, Polynomial.eval_ofNat]
    omega

/-- A extensão pontual do candidato é polinomial depois da reversão. -/
noncomputable def paddingCandidato_computaEmTempoPolinomial :
    TM2ComputableInPolyTime
      (fun p : ℕ × List Bool => List.replicate p.1 Simbolo.tick ++ codificaBits p.2)
      id (fun p => codificaBits (garanteCandidato p.2 p.1)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    padding_reverso_computaEmTempoPolinomial (reverse_computableInPolyTime (Γ := Simbolo)))
  exact trocaSaida C (fun p => by simp)

#print axioms processo_padding_eval
#print axioms padding_reverso_computaEmTempoPolinomial
#print axioms paddingCandidato_computaEmTempoPolinomial

end TGLExt.Kimi.APaddingCandidatoGF2
