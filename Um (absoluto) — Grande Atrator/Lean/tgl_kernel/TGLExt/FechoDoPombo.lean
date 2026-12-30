import TGLExt.TabelaDoVeredito
import TGLExt.SinalFimPombos
import TGLExt.SinalSemOrcamento
import TGLExt.OrcamentoDescontado
import TGLExt.ContadoresSeguintes
import TGLExt.CaudaDaFormula
import TGLExt.SeletorDaEscolha
import TGLExt.ContadorProposto

set_option autoImplicit false

/-!
# O reconhecedor do pombo binário pelas oito máquinas

A máquina aceita exatamente as fórmulas literalmente iguais a `pomboCruo k` para
algum `k`; não é um decisor SAT geral nem um termo de `AFronteira`.
-/

namespace TGLExt.FechoDoPombo

open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso

/-- Reconhecedor TM2 polinomial da família canônica, sem hipóteses. -/
theorem reconhecedorDoPombo_existe :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) :=
  o_reconhecedor_do_pombo_dadas_oito_maquinas
    TGLExt.SinalFimPombos.sinalFimPombos_computaEmTempoPolinomial
    TGLExt.SinalSemOrcamento.sinalSemOrcamento_computaEmTempoPolinomial
    TGLExt.TabelaDoVeredito.tabelaNaFita_computaEmTempoPolinomial
    TGLExt.OrcamentoDescontado.orcamentoDescontado_computaEmTempoPolinomial
    TGLExt.ContadoresSeguintes.contadoresSeguintes_computaEmTempoPolinomial
    TGLExt.CaudaDaFormula.caudaDaFormula_computaEmTempoPolinomial
    TGLExt.SeletorDaEscolha.escolhe_computaEmTempoPolinomial
    TGLExt.ContadorProposto.contadorProposto_computaEmTempoPolinomial

end TGLExt.FechoDoPombo
