import TGLExt.Kimi.APassadaDaVazia
import TGLExt.Kimi.APassadaDaClasse
import TGLExt.Kimi.APassadaDaUnidade
import TGLExt.Kimi.APassadaDoFiltro
import TGLExt.Kimi.APassadaDaMarca

set_option autoImplicit false

/-!
# Horn decidido na fita

As cinco passadas lineares instanciam as máquinas do passo de propagação, do decisor de Horn e do
decisor conjunto das três classes.
-/

namespace TGLExt.HornNaFita

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas TGLExt.OAtalhoNaFita
open TGLExt.APassadaDaUnidade TGLExt.APassadaDaMarca TGLExt.APassadaDoFiltro
open TGLExt.APassadaDaVazia TGLExt.APassadaDaClasse

/-- O passo de propagação tem uma TM2 polinomial sobre a fita canônica da fórmula. -/
theorem o_passo_de_horn_tem_maquina :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula propaga) :=
  o_passo_tem_maquina a_passada_da_unidade a_passada_da_marca a_passada_do_filtro

/-- Horn é decidido na fita por uma TM2 polinomial. -/
theorem horn_na_maquina_padrao : DecideNaFitaEm EHorn :=
  horn_na_fita a_passada_da_unidade a_passada_da_marca a_passada_do_filtro a_passada_da_vazia

/-- As setas, o pombo canônico e Horn são decididos conjuntamente por uma TM2 polinomial. -/
theorem as_tres_classes_numa_so_maquina :
    DecideNaFitaEm (fun f => AsSetas f ∨ OPombo f ∨ EHorn f) :=
  as_setas_o_pombo_e_horn_numa_so_maquina a_passada_da_unidade a_passada_da_marca
    a_passada_do_filtro a_passada_da_vazia a_passada_da_classe

#print axioms o_passo_de_horn_tem_maquina
#print axioms horn_na_maquina_padrao
#print axioms as_tres_classes_numa_so_maquina

end TGLExt.HornNaFita
