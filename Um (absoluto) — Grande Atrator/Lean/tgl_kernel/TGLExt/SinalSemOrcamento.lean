import TGLExt.SubtracaoUnaria

set_option autoImplicit false

/-!
# O sinal da falta de orçamento na fita

A entrada da subtração comum é `global, sep, 1 + 2k`.  Logo a saída tem um tick
exatamente quando `global < 1 + 2k`; o detector de não vacuidade produz o sinal.
-/

namespace TGLExt.SinalSemOrcamento

open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open TGLExt.SubtracaoUnaria
open CLRS.Chapter34.Turing.PolyBuilder

/-- Corpo local que duplica cada tick do contador `k`. -/
def duplicaTickBody : LoopBody Simbolo Simbolo where
  emit _ := [Simbolo.tick, Simbolo.tick]
  cost _ := 2
  emit_length_le_cost _ := Nat.le_refl _

/-- Duplicação de uma palavra qualquer, usada apenas sobre a projeção unária. -/
def duplicaTicks (w : List Simbolo) : List Simbolo := w.flatMap duplicaTickBody.emit

/-- Duas marcas por símbolo são `2·|w|` marcas. -/
private theorem flatMap_duplica (w : List Simbolo) :
    w.flatMap duplicaTickBody.emit = List.replicate (2 * w.length) Simbolo.tick := by
  induction w with
  | nil => rfl
  | cons a w ih =>
      rw [List.flatMap_cons, ih, List.length_cons,
        show 2 * (w.length + 1) = 2 + 2 * w.length by omega, List.replicate_add]
      rfl

/-- Cada tick de `k` vira dois ticks, na ordem material da fita. -/
theorem duplicaTicks_replicate (n : ℕ) :
    duplicaTicks (List.replicate n Simbolo.tick) = List.replicate (2 * n) Simbolo.tick := by
  simpa [duplicaTicks] using flatMap_duplica (List.replicate n Simbolo.tick)

/-- Entrada da subtração: primeiro `global`, depois `1 + 2k`. -/
def entradaSemOrcamento (s : EstadoPomboSerial) : List Simbolo :=
  (projetaContadorPombo 0 s ++ [Simbolo.sep]) ++
    ([Simbolo.tick] ++ duplicaTicks (projetaContadorPombo 1 s))

/-- A montagem é exatamente o par unário canônico exigido pela subtração. -/
theorem entradaSemOrcamento_canonica (s : EstadoPomboSerial) :
    entradaSemOrcamento s = List.replicate s.global Simbolo.tick ++ [Simbolo.sep] ++
      List.replicate (custoCelulaPomboGlobal s.k) Simbolo.tick := by
  simp [entradaSemOrcamento, projetaContadorPombo, contadorPombo, contadoresPomboSerial,
    duplicaTicks_replicate, custoCelulaPomboGlobal, List.replicate_add, List.append_assoc]

/-- A subtração deste sinal é `(1 + 2k) - global`. -/
theorem subtraiUnaria_entradaSemOrcamento (s : EstadoPomboSerial) :
    subtraiUnaria (entradaSemOrcamento s) =
      List.replicate (custoCelulaPomboGlobal s.k - s.global) Simbolo.tick := by
  rw [entradaSemOrcamento_canonica, subtraiUnaria_canonica]

/-- A não vacuidade da diferença é exatamente a falta de orçamento. -/
theorem detectorSemOrcamento_replicate (s : EstadoPomboSerial) :
    primeiroSinal (fun _ : Simbolo => true) Simbolo.zero
      (List.replicate (custoCelulaPomboGlobal s.k - s.global) Simbolo.tick) =
      [sinal (decide (s.global < custoCelulaPomboGlobal s.k))] := by
  cases hd : custoCelulaPomboGlobal s.k - s.global with
  | zero =>
      have h : ¬ s.global < custoCelulaPomboGlobal s.k := by omega
      simp [primeiroSinal, sinal, h]
  | succ d =>
      have h : s.global < custoCelulaPomboGlobal s.k := by omega
      simp [primeiroSinal, sinal, h, List.replicate_succ]

/-- A montagem da entrada é polinomial e usa somente a mesma fita de estado. -/
noncomputable def entradaSemOrcamento_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id entradaSemOrcamento := by
  let K0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (projetaContadorPombo_computaEmTempoPolinomial 1)
    (boundedLoop_computableInPolyTime duplicaTickBody)
  let K : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => duplicaTicks (projetaContadorPombo 1 s)) := by
    let M := Classical.choice K0
    refine
      { tm := M.tm
        inputAlphabet := M.inputAlphabet
        outputAlphabet := M.outputAlphabet
        time := M.time
        outputsFun := ?_ }
    intro s
    simpa [Function.comp_def, duplicaTicks] using M.outputsFun s
  let KS := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  let KT := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.tick])
  let GS := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    (projetaContadorPombo_computaEmTempoPolinomial 0) KS
  let TK := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par KT K
  exact fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par GS TK

/-- TM2 de tempo polinomial de `codificaPomboSerial s` ao sinal de
`s.global < custoCelulaPomboGlobal s.k`: a subtração unária seguida do detector de não vacuidade. -/
noncomputable def sinalSemOrcamento_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.global < custoCelulaPomboGlobal s.k))]) := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaSemOrcamento_computaEmTempoPolinomial subtraiUnaria_computaEmTempoPolinomial
  let C1 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch (Classical.choice C0)
    (primeiroSinal_computaEmTempoPolinomial (fun _ : Simbolo => true) Simbolo.zero)
  let C := Classical.choice C1
  exact trocaSaida C (fun s => by
    simp only [Function.comp_apply, id_eq]
    rw [subtraiUnaria_entradaSemOrcamento]
    exact detectorSemOrcamento_replicate s)

end TGLExt.SinalSemOrcamento
