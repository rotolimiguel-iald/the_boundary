import TGLExt.SinalSemOrcamento

set_option autoImplicit false

/-!
# O orçamento descontado na fita

A subtração comum recebe `1 + 2k` antes de `sep` e `global` depois dele.  A saída
é, portanto, `global - (1 + 2k)`; o separador do contador é acrescentado ao final.
-/

namespace TGLExt.OrcamentoDescontado

open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open TGLExt.SubtracaoUnaria TGLExt.SinalSemOrcamento
open CLRS.Chapter34.Turing.PolyBuilder

/-- Entrada da subtração: primeiro o custo, depois o orçamento. -/
def entradaOrcamentoDescontado (s : EstadoPomboSerial) : List Simbolo :=
  (([Simbolo.tick] ++ duplicaTicks (projetaContadorPombo 1 s)) ++ [Simbolo.sep]) ++
    projetaContadorPombo 0 s

/-- Forma canônica da entrada: `tick^(1+2k),sep,tick^global`. -/
theorem entradaOrcamentoDescontado_canonica (s : EstadoPomboSerial) :
    entradaOrcamentoDescontado s =
      List.replicate (custoCelulaPomboGlobal s.k) Simbolo.tick ++ [Simbolo.sep] ++
        List.replicate s.global Simbolo.tick := by
  simp [entradaOrcamentoDescontado, projetaContadorPombo, contadorPombo,
    contadoresPomboSerial, duplicaTicks_replicate, custoCelulaPomboGlobal,
    List.replicate_add, List.append_assoc]

/-- A subtração produz o orçamento descontado, ainda sem o separador final. -/
theorem subtraiUnaria_entradaOrcamentoDescontado (s : EstadoPomboSerial) :
    subtraiUnaria (entradaOrcamentoDescontado s) =
      List.replicate (s.global - custoCelulaPomboGlobal s.k) Simbolo.tick := by
  rw [entradaOrcamentoDescontado_canonica, subtraiUnaria_canonica]

/-- A montagem da entrada usa somente projeções, duplicação e constantes sobre a mesma fita. -/
noncomputable def entradaOrcamentoDescontado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id entradaOrcamentoDescontado := by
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
  let KT := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.tick])
  let KS := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  let TK := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par KT K
  let TKS := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par TK KS
  exact fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par TKS
    (projetaContadorPombo_computaEmTempoPolinomial 0)

/-- TM2 de tempo polinomial de `codificaPomboSerial s` a `orcamentoDescontado s`: a diferença
unária seguida do separador do contador. -/
noncomputable def orcamentoDescontado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      TGLExt.OLacoDoPomboDadoOPasso.orcamentoDescontado := by
  let D0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaOrcamentoDescontado_computaEmTempoPolinomial subtraiUnaria_computaEmTempoPolinomial
  let D := Classical.choice D0
  let KS := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  let DK := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par D KS
  exact trocaSaida DK (fun s => by
    simp only [Function.comp_apply, id_eq]
    rw [subtraiUnaria_entradaOrcamentoDescontado]
    rfl)

end TGLExt.OrcamentoDescontado
