import TGLExt.Kimi.APassoSerialNaFitaGF2
import TGLExt.Kimi.AFechoDaClasseAfim

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# Instanciação serial da rota afim na fita

A ponte já existente compõe o escritor do espectro, a produção uniforme do pacote com pivôs e o
adaptador GF(2).  Aqui ela recebe apenas a prova recém-construída do passo serial.  Nenhuma rota de
normalização, `AFronteira` ou igualdade de classes de complexidade é afirmada.
-/

namespace TGLExt.Kimi.AFechoSerialClasseAfimGF2

open Turing
open TGLExt TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.AsClassesDeSchaefer
open TGLExt.Kimi.AEspectroDaFormulaAfim TGLExt.Kimi.AMaquinaDoDecisorGF2
open TGLExt.Kimi.AFechoDaClasseAfim TGLExt.Kimi.APassoSerialNaFitaGF2

/-- A fórmula crua ao veredito GF(2), usando o escritor e o adaptador serial concretos. -/
theorem maquinaAfimSerial :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida decideAfim) :=
  maquina_afim_dado_adaptador adaptadorUniformeSerial

/-- Fechamento da classe afim na fita pela rota serial GF(2). -/
theorem eaFimNaFitaSerial : DecideNaFitaEm EAfim :=
  ea_fim_na_fita_dada_maquinaPasso MaquinaDoPassoSerialGF2_prova

#print axioms maquinaPassoSerial
#print axioms maquinaAfimSerial
#print axioms eaFimNaFitaSerial

end TGLExt.Kimi.AFechoSerialClasseAfimGF2
