import TGLExt.OSinalDadasAsPassadas
import TGLExt.Kimi.OPassoNosDoisSinais
import TGLExt.Kimi.APassadaDoInverso
import TGLExt.Kimi.APassadaDeUmSinal
import TGLExt.Kimi.APassadaDaVazia
import TGLExt.Kimi.APassadaDosDoisADois
import TGLExt.Kimi.HornNaFita

set_option autoImplicit false

/-!
# Horn renomeável e a fronteira de um sinal

O passo nos dois sinais, a propagação de Horn e as passadas do inverso e da cláusula vazia decidem
Horn renomeável na fita. Com a passada dos lados dois a dois, uma única máquina decide as setas, o
pombo canônico e Horn renomeável. A passada de um sinal reduz a faixa de três lados à fronteira.
-/

namespace TGLExt.OSinalNaFita

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas
open TGLExt.AOperacaoEOSinal TGLExt.OSinalDadasAsPassadas TGLExt.OPassoNosDoisSinais
open TGLExt.APassadaDoInverso TGLExt.APassadaDeUmSinal TGLExt.APassadaDaVazia
open TGLExt.APassadaDosDoisADois TGLExt.HornNaFita

/-- Horn renomeável é decidido na fita por uma TM2 polinomial. -/
theorem o_horn_renomeavel_na_maquina_padrao : DecideNaFitaEm HornRenomeavel :=
  o_horn_renomeavel_na_fita o_passo_nos_dois_sinais_decide o_passo_de_horn_tem_maquina
    a_passada_do_inverso a_passada_da_vazia

/-- As setas, o pombo canônico e Horn renomeável são decididos por uma única TM2 polinomial. -/
theorem as_setas_o_pombo_e_o_horn_renomeavel_na_maquina_padrao :
    DecideNaFitaEm (fun f => AsSetas f ∨ OPombo f ∨ HornRenomeavel f) :=
  as_setas_o_pombo_e_o_horn_renomeavel_numa_so_maquina
    o_passo_nos_dois_sinais_decide
    o_passo_de_horn_tem_maquina
    a_passada_do_inverso
    a_passada_da_vazia
    a_passada_dos_dois_a_dois

/-- Decidir na fita as fórmulas de até três lados de um sinal equivale a `AFronteira`. -/
theorem tres_lados_de_um_sinal_sse_a_fronteira :
    DecideNaFitaEm TresLadosDeUmSinal ↔ AFronteira :=
  tres_lados_de_um_sinal_e_a_fronteira a_passada_de_um_sinal

#print axioms o_horn_renomeavel_na_maquina_padrao
#print axioms as_setas_o_pombo_e_o_horn_renomeavel_na_maquina_padrao
#print axioms tres_lados_de_um_sinal_sse_a_fronteira

end TGLExt.OSinalNaFita
