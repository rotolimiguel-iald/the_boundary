import TGLExt.Kimi.ABackendBooleanoGF2

set_option autoImplicit false

/-!
# A interface uniforme do backend GF(2)

A máquina do pacote já é uniforme na dimensão.  A execução da leitora, em contraste, tem estado finito
`EstadoGF2 n`; `comp_scratch` não transforma uma família de máquinas em uma única máquina.  Este módulo
fixa a execução uniforme restante e prova exatamente como ela fecha o adaptador, sem afirmar a lacuna.
-/

namespace TGLExt.Kimi.AAdaptadorUniformeGF2

open Turing
open TGLExt TGLExt.APonteAoTM2
open TGLExt.AMaquinaDoEscalonado
open TGLExt.AMorteEARessurreicao
open TGLExt.OSolverGF2
open TGLExt.Kimi.AEspectroDaFormulaAfim
open TGLExt.Kimi.AMaquinaDoDecisorGF2
open TGLExt.Kimi.ABackendBooleanoGF2
open CLRS.Chapter34.Turing.PolyBuilder

/-- A palavra intermediária uniforme, no alfabeto da leitora finita. -/
def codificaPacoteUniforme (q : EntradaEspectral) : List Simbolo :=
  (pacoteBackend q).map eParaSimbolo

/-- A primeira fase é uma única TM2 para todas as dimensões e conserva o tipo dependente. -/
noncomputable def maquinaDoPacoteUniforme :
    TM2ComputableInPolyTime codificaEntradaEspectral codificaPacoteUniforme id := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoPacoteBackend (listMap_computableInPolyTime eParaSimbolo))
  exact TGLExt.AOrdemFielNaFita.trocaSaida C (fun _ => rfl)

/-- Pós-processador suficiente: uma única TM2 lê o pacote uniforme e emite `decideGF2`. -/
def PosProcessadorUniformeGF2 : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaPacoteUniforme TM2Comp.boolEncoding
    (fun q : EntradaEspectral => decideGF2 q.2))

/-- Forma operacional equivalente: a mesma TM2 executa a leitora no pacote canônico. -/
def ExecucaoUniformeDoLeitorGF2 : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaPacoteUniforme TM2Comp.boolEncoding
    (fun q : EntradaEspectral => decideBackend (q.2, pivotsDaEntrada q)))

/-- As duas formas da lacuna diferem apenas pelo teorema de correção da leitora. -/
theorem execucaoUniforme_sse_posProcessador :
    ExecucaoUniformeDoLeitorGF2 ↔ PosProcessadorUniformeGF2 := by
  constructor
  · rintro ⟨M⟩
    refine ⟨TGLExt.AOrdemFielNaFita.trocaSaida M (fun q => ?_)⟩
    exact congrArg TM2Comp.boolEncoding (decideBackend_canonico q.2)
  · rintro ⟨M⟩
    refine ⟨TGLExt.AOrdemFielNaFita.trocaSaida M (fun q => ?_)⟩
    exact congrArg TM2Comp.boolEncoding (decideBackend_canonico q.2).symm

/-- Fechamento exato: a execução uniforme da leitora, composta com o pacote, fecha o adaptador. -/
theorem adaptadorUniforme_de_posProcessador :
    PosProcessadorUniformeGF2 → AdaptadorUniformeDoBackendGF2 := by
  rintro ⟨M⟩
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoPacoteUniforme M)
  exact ⟨TGLExt.AOrdemFielNaFita.trocaSaida C (fun _ => rfl)⟩

/-- O mesmo fechamento, diretamente na forma operacional da leitora. -/
theorem adaptadorUniforme_de_execucaoUniforme :
    ExecucaoUniformeDoLeitorGF2 → AdaptadorUniformeDoBackendGF2 :=
  fun h => adaptadorUniforme_de_posProcessador (execucaoUniforme_sse_posProcessador.mp h)

#print axioms maquinaDoPacoteUniforme
#print axioms execucaoUniforme_sse_posProcessador
#print axioms adaptadorUniforme_de_execucaoUniforme

#print PosProcessadorUniformeGF2

end TGLExt.Kimi.AAdaptadorUniformeGF2
