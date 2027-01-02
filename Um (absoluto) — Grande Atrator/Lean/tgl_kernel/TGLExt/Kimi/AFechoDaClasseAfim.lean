import TGLExt.Kimi.AControladorSerialGF2
import TGLExt.Kimi.AEscritorDaFitaEspectroAfim
import TGLExt.Kimi.ANormalizacaoCruaRodada

set_option autoImplicit false
set_option maxHeartbeats 1600000

/-!
# As duas pontes finais da classe afim

Este módulo não supõe nenhuma das duas operações internas ainda em construção. Ele fecha toda a
integração restante: a rota GF(2) usa o escritor espectral e o passo serial uniforme; a rota por
normalização usa a rodada de cláusula e o decisor das setas. Ambas terminam em `DecideNaFitaEm EAfim`.
-/

namespace TGLExt.Kimi.AFechoDaClasseAfim

open Turing
open TGLExt TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.AsClassesDeSchaefer
open TGLExt.Kimi.AEspectroDaFormulaAfim
open TGLExt.Kimi.AMaquinaDoDecisorGF2
open TGLExt.Kimi.AEscritorDaFitaEspectroAfim
open TGLExt.Kimi.ABackendBooleanoGF2
open TGLExt.Kimi.AControladorSerialGF2
open TGLExt.Kimi.AClasseAfimPorNormalizacao
open TGLExt.Kimi.ANormalizacaoCruaNaFita

/-- Dado o adaptador uniforme GF(2), o escritor já verificado fornece a máquina afim completa. -/
theorem maquina_afim_dado_adaptador (h : AdaptadorUniformeDoBackendGF2) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida decideAfim) := by
  obtain ⟨E⟩ := a_escrita_do_espectro_afim_total
  let E' : TM2ComputableInPolyTime codificaSoFormula codificaEntradaEspectral
      (fun f => ⟨nomesDaFita f, espectroDaFormulaAfim f⟩) :=
    TGLExt.AOrdemFielNaFita.trocaSaida E (fun _ => rfl)
  obtain ⟨U⟩ := h
  obtain ⟨M⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch E' U
  exact ⟨TGLExt.AOrdemFielNaFita.trocaSaida M (fun _ => rfl)⟩

/-- O único passo serial restante decide toda a classe afim na fita. -/
theorem ea_fim_na_fita_dada_maquinaPasso (h : MaquinaDoPassoSerialGF2) : DecideNaFitaEm EAfim := by
  have hM := maquina_afim_dado_adaptador (adaptadorUniforme_de_maquinaPasso h)
  exact ⟨decideAfim, hM, fun f hf => decideAfim_eq_decideSAT f hf⟩

/-- A rodada interna da normalização é uma segunda rota independente para o mesmo fechamento. -/
theorem ea_fim_na_fita_dada_rodadaNormalizacao (h : MaquinaDaRodadaNormalizacao) :
    DecideNaFitaEm EAfim :=
  ea_fim_na_fita_dada_normalizacao (normalizacao_com_rodada h)

#print axioms maquina_afim_dado_adaptador
#print axioms ea_fim_na_fita_dada_maquinaPasso
#print axioms ea_fim_na_fita_dada_rodadaNormalizacao

end TGLExt.Kimi.AFechoDaClasseAfim
