import TGLExt.Kimi.AConferenciaDosCortesNaFita
import TGLExt.AMaquinaVerificaHabitante
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.ListMap

set_option autoImplicit false

/-!
# Verificação e recolha de uma rodada da conferência

A recolha recebe o bit da verificadora seguido do estado anterior. Ela escreve a disjunção da guarda
com esse bit, copia a entrada preservada e acrescenta uma marca ao contador. A pilha de saída é
invertida ao final pela máquina de reversão.

Compondo essa recolha com a verificadora, a única transformação restante é escrever o par
`(f, palavraDoCorte (f,w,σ) k)` a partir do estado.
-/

namespace TGLExt.AOrdemFielNaFita

open Turing
open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica
open CLRS.Chapter34.Turing.PolyBuilder
open Fronteira418

/-- A resposta da verificadora seguida do estado anterior. -/
def codificaResultadoConferencia (q : Bool × EstadoConferencia) : List Simbolo :=
  (codificaSaida q.1).map bitParaSimbolo ++ codificaEstadoConferencia q.2

/-- A guarda e o contador depois de receber o bit da verificadora. -/
def estadoComResultado (q : Bool × EstadoConferencia) : EstadoConferencia :=
  (q.2.1 || q.1, (q.2.2.1, q.2.2.2 + 1))

/-- O estado com a verificação atual é exatamente o passo da conferência. -/
theorem estadoComResultado_eq_passo (s : EstadoConferencia) :
    estadoComResultado
      (verificaNaFita s.2.1.1 (palavraDoCorte s.2.1 s.2.2), s) = passoDaConferencia s := by
  rfl

/-- Controle finito da recolha. -/
inductive RotuloRecolha where
  | resultado | guarda (b : Bool) | emite (b acc : Bool) | copia
  | emiteCopia (s : Simbolo) | finaliza | para
  deriving DecidableEq, Fintype

/-- Programa que acumula a guarda e acrescenta uma marca à entrada preservada. -/
def programaRecolha : Program Simbolo Simbolo where
  Label := RotuloRecolha
  main := .resultado
  op
    | .resultado => .popInput .para fun
        | .um => .guarda true
        | .zero => .guarda false
        | _ => .para
    | .guarda b => .popInput .para fun
        | .um => .emite b true
        | .zero => .emite b false
        | _ => .para
    | .emite b acc => .pushOutput (bitParaSimbolo (acc || b)) .copia
    | .copia => .popInput .finaliza fun s => .emiteCopia s
    | .emiteCopia s => .pushOutput s .copia
    | .finaliza => .pushOutput Simbolo.tick .para
    | .para => .halt

/-- Configuração da recolha, sem contadores ou pilhas de trabalho. -/
def cfgRecolha (label : RotuloRecolha) (buffer : Option Simbolo)
    (input output : List Simbolo) : BuilderCfg programaRecolha where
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

/-- Copiar a entrada preservada, acrescentar uma marca e parar. -/
theorem copia_recolha_eval (rest : List Simbolo) (output : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step programaRecolha))^[2 * rest.length + 3]
      (some (cfgRecolha .copia buffer rest output)) =
        some (haltCfg programaRecolha (Simbolo.tick :: rest.reverse ++ output)) := by
  induction rest generalizing output buffer with
  | nil => rfl
  | cons s rest ih =>
      rw [List.length_cons, show 2 * (rest.length + 1) + 3 = (2 * rest.length + 3) + 2 by omega,
        Function.iterate_add_apply]
      have hfirst : (flip Option.bind (step programaRecolha))^[2]
          (some (cfgRecolha .copia buffer (s :: rest) output)) =
          some (cfgRecolha .copia (some s) rest (s :: output)) := rfl
      rw [hfirst]
      simpa [List.reverse_cons, List.append_assoc] using ih (s :: output) (some s)

/-- Execução da recolha antes da reversão da saída. -/
def recolha_reversa_run (q : Bool × EstadoConferencia) :
    StateTransition.EvalsToInTime (step programaRecolha)
      (initialCfg programaRecolha (codificaResultadoConferencia q))
      (some (haltCfg programaRecolha
        (codificaEstadoConferencia (estadoComResultado q)).reverse))
      (2 * (codificaConferencia q.2.2.1).length + 2 * q.2.2.2 + 6) := by
  obtain ⟨b, acc, p, k⟩ := q
  let rest := codificaConferencia p ++ List.replicate k Simbolo.tick
  have hfirst : (flip Option.bind (step programaRecolha))^[3]
      (some (cfgRecolha .resultado none
        (codificaResultadoConferencia (b, (acc, p, k))) [])) =
      some (cfgRecolha .copia (some (bitParaSimbolo acc)) rest
        [bitParaSimbolo (acc || b)]) := by
    cases b <;> cases acc <;> rfl
  have hcopy := copia_recolha_eval rest [bitParaSimbolo (acc || b)]
    (some (bitParaSimbolo acc))
  refine ⟨⟨2 * (codificaConferencia p).length + 2 * k + 6, ?_⟩, le_rfl⟩
  change (flip Option.bind (step programaRecolha))^[
      2 * (codificaConferencia p).length + 2 * k + 6]
    (some (cfgRecolha .resultado none
      (codificaResultadoConferencia (b, (acc, p, k))) [])) = _
  have hrest : rest.length = (codificaConferencia p).length + k := by
    simp [rest]
  have hsteps : 2 * (codificaConferencia p).length + 2 * k + 6 =
      (2 * rest.length + 3) + 3 := by
    rw [hrest]
    omega
  rw [hsteps, Function.iterate_add_apply, hfirst, hcopy]
  simp [rest, codificaEstadoConferencia, estadoComResultado, codificaSaida,
    List.reverse_append, List.reverse_replicate, List.replicate_succ, List.append_assoc]
  have hrep : Simbolo.tick :: List.replicate k Simbolo.tick =
      List.replicate k Simbolo.tick ++ [Simbolo.tick] := by
    exact List.replicate_succ.symm.trans List.replicate_succ'
  congr 1
  calc
    Simbolo.tick :: List.replicate k Simbolo.tick ++
        ((codificaConferencia p).reverse ++ [bitParaSimbolo (acc || b)]) =
        (Simbolo.tick :: List.replicate k Simbolo.tick) ++
          ((codificaConferencia p).reverse ++ [bitParaSimbolo (acc || b)]) := rfl
    _ = (List.replicate k Simbolo.tick ++ [Simbolo.tick]) ++
          ((codificaConferencia p).reverse ++ [bitParaSimbolo (acc || b)]) := by rw [hrep]
    _ = List.replicate k Simbolo.tick ++ Simbolo.tick ::
          ((codificaConferencia p).reverse ++ [bitParaSimbolo (acc || b)]) := by
        simp [List.append_assoc]

/-- A recolha com saída invertida tem relógio linear. -/
noncomputable def recolha_reversa_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaResultadoConferencia id
      (fun q => (codificaEstadoConferencia (estadoComResultado q)).reverse) where
  tm := compile programaRecolha
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 2 * Polynomial.X + 6
  outputsFun q := by
    obtain ⟨b, acc, p, k⟩ := q
    have run := compile_evalsToInTime programaRecolha (recolha_reversa_run (b, (acc, p, k)))
    change TM2OutputsInTime (compile programaRecolha)
      (List.map id (codificaResultadoConferencia (b, (acc, p, k))))
      (some (List.map id (codificaEstadoConferencia (estadoComResultado (b, (acc, p, k)))).reverse)) _
    simp only [List.map_id]
    simp only [encodeCfg_initialCfg, encodeCfg_haltCfg] at run
    refine { run with steps_le_m := run.steps_le_m.trans ?_ }
    simp [codificaResultadoConferencia, codificaEstadoConferencia, List.length_append,
      List.length_replicate, Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_X,
      Polynomial.eval_ofNat]
    omega

/-- A recolha produz o estado atualizado em tempo polinomial. -/
noncomputable def recolha_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaResultadoConferencia id
      (fun q => codificaEstadoConferencia (estadoComResultado q)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    recolha_reversa_computaEmTempoPolinomial (reverse_computableInPolyTime (Γ := Simbolo)))
  exact trocaSaida C (fun q => by simp)

/-- A máquina que escreve o par fórmula–palavra cortada exigido pela verificadora. -/
def MaquinaDaPalavraDoCorte : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaEstadoConferencia codificaEntrada
    (fun s : EstadoConferencia => (s.2.1.1, palavraDoCorte s.2.1 s.2.2)))

/-- Com a palavra cortada, a verificadora e a recolha realizam o passo da conferência. -/
theorem maquina_do_passo_com_palavra
    (hE : MaquinaDaPalavraDoCorte) : MaquinaDoPassoDaConferencia := by
  obtain ⟨E⟩ := hE
  let V0 := Classical.choice TGLExt.AMaquinaVerifica.a_verificadora_em_tempo_polinomial
  let V : TM2ComputableInPolyTime codificaEstadoConferencia codificaSaida
      (fun s => verificaNaFita s.2.1.1 (palavraDoCorte s.2.1 s.2.2)) := by
    let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch E V0)
    exact trocaSaida C (fun s => rfl)
  let V' : TM2ComputableInPolyTime codificaEstadoConferencia id
      (fun s => codificaSaida
        (verificaNaFita s.2.1.1 (palavraDoCorte s.2.1 s.2.2))) :=
    trocaSaida V (fun s => rfl)
  let B : TM2ComputableInPolyTime codificaEstadoConferencia id
      (fun s => (codificaSaida
        (verificaNaFita s.2.1.1 (palavraDoCorte s.2.1 s.2.2))).map bitParaSimbolo) := by
    let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch V'
      (listMap_computableInPolyTime bitParaSimbolo))
    exact trocaSaida C (fun s => rfl)
  let I := Fronteira418.identidadeComoPalavra codificaEstadoConferencia
  let J := junta B I
  let J' : TM2ComputableInPolyTime codificaEstadoConferencia codificaResultadoConferencia
      (fun s => (verificaNaFita s.2.1.1 (palavraDoCorte s.2.1 s.2.2), s)) :=
    trocaSaida J (fun s => rfl)
  obtain ⟨C⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch J' recolha_computaEmTempoPolinomial
  refine ⟨trocaSaida C (fun s => ?_)⟩
  simp only [Function.comp_def]
  rw [estadoComResultado_eq_passo]
  rfl

#print axioms recolha_reversa_run
#print axioms recolha_computaEmTempoPolinomial
#print axioms maquina_do_passo_com_palavra

end TGLExt.AOrdemFielNaFita
