import TGLExt.OrcamentoDescontado

set_option autoImplicit false

/-!
# O sinal do fim dos pombos na fita

A subtração comum calcula `q - 1`.  Um estado auxiliar tem esse valor como
`global`, preserva `k`, zera os outros contadores e usa fórmula vazia e status
`andando`; sua disponibilidade é exatamente `2^k ≤ q - 1`.
-/

namespace TGLExt.SinalFimPombos

open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open TGLExt.SubtracaoUnaria
open CLRS.Chapter34.Turing.PolyBuilder

/-- Estado usado apenas para avaliar a disponibilidade `2^k ≤ q-1`. -/
def estadoAuxiliar (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨s.q - 1, s.k, 0, 0, 0, [], .andando⟩

/-- Três contadores nulos, fórmula vazia e status `andando`. -/
def palavraFixaAuxiliar : List Simbolo :=
  [Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.fimF, Simbolo.sep,
    Simbolo.um, Simbolo.um]

/-- Entrada da subtração com `m=1` e `n=q`. -/
def entradaQMenosUm (s : EstadoPomboSerial) : List Simbolo :=
  ([Simbolo.tick] ++ [Simbolo.sep]) ++ projetaContadorPombo 2 s

/-- A subtração deste sinal produz `q-1`. -/
theorem subtraiUnaria_qMenosUm (s : EstadoPomboSerial) :
    subtraiUnaria (entradaQMenosUm s) =
      List.replicate (s.q - 1) Simbolo.tick := by
  simpa [entradaQMenosUm, projetaContadorPombo, contadorPombo, contadoresPomboSerial,
    List.append_assoc] using subtraiUnaria_canonica 1 s.q

/-- Fita do estado auxiliar: dois contadores variáveis e a palavra fixa restante. -/
def fitaEstadoAuxiliar (s : EstadoPomboSerial) : List Simbolo :=
  ((subtraiUnaria (entradaQMenosUm s) ++ [Simbolo.sep]) ++
    (projetaContadorPombo 1 s ++ [Simbolo.sep])) ++ palavraFixaAuxiliar

/-- A montagem materializa exatamente o codec do estado auxiliar. -/
theorem fita_estadoAuxiliar (s : EstadoPomboSerial) :
    fitaEstadoAuxiliar s = codificaPomboSerial (estadoAuxiliar s) := by
  simp [fitaEstadoAuxiliar, estadoAuxiliar, subtraiUnaria_qMenosUm,
    codificaPomboSerial, codificaContadorPombo, codificaSoFormula, codificaEntrada,
    codificaFormula, codificaBits, codificaStatusPombo, projetaContadorPombo,
    contadorPombo, contadoresPomboSerial, palavraFixaAuxiliar, List.append_assoc]

/-- A disponibilidade do estado auxiliar é o sinal de `2^k ≤ q-1`. -/
theorem disponibilidade_estadoAuxiliar (s : EstadoPomboSerial) :
    disponibilidadePombo (estadoAuxiliar s) =
      [sinal (decide (2 ^ s.k ≤ s.q - 1))] := by
  rw [disponibilidadePombo_eq_sinal]
  rfl

/-- Montagem polinomial da fita auxiliar sobre a mesma fita do estado original. -/
noncomputable def fitaEstadoAuxiliar_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id fitaEstadoAuxiliar := by
  let KT := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.tick])
  let KS := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial [Simbolo.sep])
  let KR := Classical.choice (a_constante_tem_maquina
    idFitaEstado_computaEmTempoPolinomial palavraFixaAuxiliar)
  let TS := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par KT KS
  let TSQ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par TS
    (projetaContadorPombo_computaEmTempoPolinomial 2)
  let D0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch TSQ
    subtraiUnaria_computaEmTempoPolinomial
  let D := Classical.choice D0
  let QS := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par D KS
  let KSep := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    (projetaContadorPombo_computaEmTempoPolinomial 1) KS
  let QK := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par QS KSep
  exact fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par QK KR

/-- A mesma máquina, retipada pela igualdade comprovada do codec do estado auxiliar. -/
noncomputable def estadoAuxiliar_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial estadoAuxiliar := by
  let M := fitaEstadoAuxiliar_computaEmTempoPolinomial
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  rw [fita_estadoAuxiliar] at h
  exact h

/-- TM2 de tempo polinomial de `codificaPomboSerial s` ao sinal de `2 ^ s.k ≤ s.q - 1`: a
disponibilidade do estado auxiliar. -/
noncomputable def sinalFimPombos_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))]) := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    estadoAuxiliar_computaEmTempoPolinomial disponibilidadePombo_computaEmTempoPolinomial
  let C := Classical.choice C0
  exact trocaSaida C (fun s => by
    simp only [Function.comp_apply, id_eq]
    exact disponibilidade_estadoAuxiliar s)

end TGLExt.SinalFimPombos
