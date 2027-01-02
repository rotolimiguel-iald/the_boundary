import TGLExt.Kimi.AControladorSerialGF2
import TGLExt.Kimi.AInversaoDeBitNaFita

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# Consulta pontual de um candidato na fita

A entrada é `pos` marcas seguidas dos bits.  Um contador carrega `pos`; cada bit anterior à posição é
ignorado e decrementa o contador.  No corte, o bit é escrito e o resto é drenado.  Fora do alcance, a
resposta é `false`.  O controle é fixo e independente de qualquer dimensão.
-/

namespace TGLExt.Kimi.AConsultaPontualGF2

open Turing StateTransition
open TGLExt TGLExt.APonteAoTM2 TGLExt.PonteCookLevin
open CLRS.Chapter34.Turing.PolyBuilder
open Fronteira418
open TGLExt.AOrdemFielNaFita
open TGLExt.AConferenciaIncremental
open TGLExt.Kimi.ABackendBooleanoGF2

/-- Controle fixo da consulta pontual. -/
inductive RotuloConsulta where
  | carga | incrementa | mede (b : Bool) | copia (b : Bool) | encontra (b : Bool)
  | drena | escreveFalso | limpa | para
  deriving DecidableEq, Fintype

/-- Programa de consulta, sem estado variável fora das pilhas e do contador. -/
def programaConsulta : Program Simbolo Simbolo where
  Label := RotuloConsulta
  main := .carga
  op
    | .carga => .popInput .escreveFalso fun
        | .tick => .incrementa
        | .um => .mede true
        | .zero => .mede false
        | _ => .para
    | .incrementa => .inc₁ .carga
    | .mede b => .dec₁ (.encontra b) (.copia b)
    | .copia _ => .jump .carga
    | .encontra b => .pushOutput (bitInversao b) .drena
    | .drena => .popInput .limpa (fun _ => .drena)
    | .escreveFalso => .pushOutput Simbolo.zero .limpa
    | .limpa => .dec₁ .para .limpa
    | .para => .halt

/-- Configuração da consulta: entrada, saída e primeiro contador. -/
def cfgConsulta (label : RotuloConsulta) (buffer : Option Simbolo) (test : Bool)
    (input output : List Simbolo) (counter : List Unit) : BuilderCfg programaConsulta where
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

/-- Cada marca de posição entra no contador. -/
theorem carga_marcas_consulta (i : ℕ) (input : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) (counter : List Unit) :
    (flip Option.bind (step programaConsulta))^[2 * i]
      (some (cfgConsulta .carga buffer test (List.replicate i Simbolo.tick ++ input) [] counter)) =
        some (cfgConsulta .carga (if i = 0 then buffer else some Simbolo.tick) test input []
          (List.replicate i () ++ counter)) := by
  induction i generalizing buffer counter with
  | zero => rfl
  | succ i ih =>
      rw [show 2 * (i + 1) = 2 * i + 2 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaConsulta))^[2]
          (some (cfgConsulta .carga buffer test
            (List.replicate (i + 1) Simbolo.tick ++ input) [] counter)) =
          some (cfgConsulta .carga (some Simbolo.tick) test
            (List.replicate i Simbolo.tick ++ input) [] (() :: counter)) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      simpa [List.replicate_succ', List.append_assoc] using ih (some Simbolo.tick) (() :: counter)

/-- Drenar a cauda conserva a resposta já escrita. -/
theorem drena_consulta_eval (w : List Bool) (output : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) (counter : List Unit) :
    (flip Option.bind (step programaConsulta))^[w.length + 1]
      (some (cfgConsulta .drena buffer test (codificaBits w) output counter)) =
        some (cfgConsulta .limpa none test [] output counter) := by
  induction w generalizing buffer with
  | nil => rfl
  | cons b w ih =>
      rw [List.length_cons, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaConsulta))^[1]
          (some (cfgConsulta .drena buffer test (codificaBits (b :: w)) output counter)) =
          some (cfgConsulta .drena (some (bitInversao b)) test (codificaBits w) output counter) := by
        cases b <;> rfl
      rw [hfirst]
      exact ih (some (bitInversao b))

/-- Limpeza do contador antes da parada canônica. -/
theorem limpa_consulta_eval (c : ℕ) (output : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaConsulta))^[c + 2]
      (some (cfgConsulta .limpa buffer test [] output (List.replicate c ()))) =
        some (haltCfg programaConsulta output) := by
  induction c generalizing buffer test with
  | zero => rfl
  | succ c ih =>
      rw [show c + 1 + 2 = (c + 2) + 1 by omega, Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaConsulta))^[1]
          (some (cfgConsulta .limpa buffer test [] output (List.replicate (c + 1) ()))) =
          some (cfgConsulta .limpa buffer true [] output (List.replicate c ())) := by
        rw [List.replicate_succ]
        rfl
      rw [hfirst]
      exact ih buffer true

/-- Custo restante da consulta com `c` marcas ainda por pular. -/
def etapasConsulta (c : ℕ) (w : List Bool) : ℕ :=
  match w with
  | [] => c + 4
  | _ :: rest =>
      match c with
      | 0 => rest.length + 6
      | c + 1 => 3 + etapasConsulta c rest

/-- A consulta escreve exatamente o bit na posição, ou zero fora do alcance. -/
theorem processo_consulta_eval (c : ℕ) (w : List Bool) (output : List Simbolo)
    (buffer : Option Simbolo) (test : Bool) :
    (flip Option.bind (step programaConsulta))^[etapasConsulta c w]
      (some (cfgConsulta .carga buffer test (codificaBits w) output (List.replicate c ()))) =
        some (haltCfg programaConsulta (bitInversao (w[c]?.getD false) :: output)) := by
  induction c generalizing w output buffer test with
  | zero =>
      cases w with
      | nil => rfl
      | cons b w =>
          rw [etapasConsulta, show w.length + 6 = (w.length + 1) + 2 + 3 by omega,
            Function.iterate_add_apply, Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaConsulta))^[3]
              (some (cfgConsulta .carga buffer test (codificaBits (b :: w)) output [])) =
              some (cfgConsulta .drena (some (bitInversao b)) false (codificaBits w)
                (bitInversao b :: output) []) := by
            cases b <;> rfl
          simp only [List.replicate_zero]
          rw [hfirst]
          rw [← Function.iterate_add_apply]
          rw [show w.length + 1 + 2 = 2 + (w.length + 1) by omega,
            Function.iterate_add_apply]
          rw [drena_consulta_eval]
          exact limpa_consulta_eval 0 (bitInversao b :: output) none false
  | succ c ih =>
      cases w with
      | nil =>
          rw [etapasConsulta, show c + 1 + 4 = (c + 1 + 2) + 2 by omega,
            Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaConsulta))^[2]
              (some (cfgConsulta .carga buffer test [] output (List.replicate (c + 1) ()))) =
              some (cfgConsulta .limpa none test [] (Simbolo.zero :: output)
                (List.replicate (c + 1) ())) := rfl
          simp only [codificaBits, List.map_nil]
          rw [hfirst]
          exact limpa_consulta_eval (c + 1) (Simbolo.zero :: output) none test
      | cons b w =>
          rw [etapasConsulta, show 3 + etapasConsulta c w = etapasConsulta c w + 3 by omega,
            Function.iterate_add_apply]
          have hfirst : (flip Option.bind (step programaConsulta))^[3]
              (some (cfgConsulta .carga buffer test (codificaBits (b :: w)) output
                (List.replicate (c + 1) ()))) =
              some (cfgConsulta .carga (some (bitInversao b)) true (codificaBits w) output
                (List.replicate c ())) := by
            rw [List.replicate_succ]
            cases b <;> rfl
          rw [hfirst]
          simpa using ih w output (some (bitInversao b)) true

/-- Cota linear do restante da consulta. -/
theorem etapasConsulta_le (c : ℕ) (w : List Bool) :
    etapasConsulta c w ≤ 3 * c + 2 * w.length + 6 := by
  induction c generalizing w with
  | zero =>
      cases w with
      | nil => simp [etapasConsulta]
      | cons b w => simp only [etapasConsulta, List.length_cons]; omega
  | succ c ih =>
      cases w with
      | nil => simp [etapasConsulta]; omega
      | cons b w =>
          simp only [etapasConsulta, List.length_cons]
          have h := ih w
          omega

/-- Execução completa antes da compilação do controlador. -/
def consulta_run (i : ℕ) (w : List Bool) :
    EvalsToInTime (step programaConsulta)
      (initialCfg programaConsulta (List.replicate i Simbolo.tick ++ codificaBits w))
      (some (haltCfg programaConsulta [bitInversao (w[i]?.getD false)]))
      (2 * i + etapasConsulta i w) := by
  have hload : (flip Option.bind (step programaConsulta))^[2 * i]
      (some (cfgConsulta .carga none false
        (List.replicate i Simbolo.tick ++ codificaBits w) [] [])) =
        some (cfgConsulta .carga (if i = 0 then none else some Simbolo.tick) false
          (codificaBits w) [] (List.replicate i ())) := by
    simpa using carga_marcas_consulta i (codificaBits w) none false []
  have hprocess := processo_consulta_eval i w []
    (if i = 0 then none else some Simbolo.tick) false
  exact ⟨⟨2 * i + etapasConsulta i w, by
    change (flip Option.bind (step programaConsulta))^[2 * i + etapasConsulta i w]
      (some (cfgConsulta .carga none false
        (List.replicate i Simbolo.tick ++ codificaBits w) [] [])) = _
    rw [show 2 * i + etapasConsulta i w = etapasConsulta i w + 2 * i by omega,
      Function.iterate_add_apply, hload]
    simpa using hprocess⟩, le_rfl⟩

/-- A consulta pontual é uma TM2 de tempo linear. -/
noncomputable def consulta_computaEmTempoPolinomial :
    TM2ComputableInPolyTime
      (fun p : ℕ × List Bool => List.replicate p.1 Simbolo.tick ++ codificaBits p.2)
      id (fun p => [bitInversao (p.2[p.1]?.getD false)]) where
  tm := compile programaConsulta
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 5 * Polynomial.X + 6
  outputsFun p := by
    obtain ⟨i, w⟩ := p
    have run := compile_evalsToInTime programaConsulta (consulta_run i w)
    change TM2OutputsInTime (compile programaConsulta)
      (List.map id (List.replicate i Simbolo.tick ++ codificaBits w))
      (some (List.map id [bitInversao (w[i]?.getD false)])) _
    simp only [List.map_id]
    simp only [encodeCfg_initialCfg, encodeCfg_haltCfg] at run
    refine { run with steps_le_m := run.steps_le_m.trans ?_ }
    have h := etapasConsulta_le i w
    simp [codificaBits, List.length_append, List.length_replicate, List.length_map,
      Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X, Polynomial.eval_ofNat]
    omega

/-- A mesma máquina, com saída Booleana canônica. -/
noncomputable def consultaBooleana_computaEmTempoPolinomial :
    TM2ComputableInPolyTime
      (fun p : ℕ × List Bool => List.replicate p.1 Simbolo.tick ++ codificaBits p.2)
      TM2Comp.boolEncoding (fun p => p.2[p.1]?.getD false) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    consulta_computaEmTempoPolinomial (listMap_computableInPolyTime simboloParaBit))
  exact trocaSaida C (fun p => by
    cases h : p.2[p.1]?.getD false <;>
      simp [id_eq, bitInversao, simboloParaBit, TM2Comp.boolEncoding, h])

#print axioms processo_consulta_eval
#print axioms consulta_computaEmTempoPolinomial
#print axioms consultaBooleana_computaEmTempoPolinomial

end TGLExt.Kimi.AConsultaPontualGF2
