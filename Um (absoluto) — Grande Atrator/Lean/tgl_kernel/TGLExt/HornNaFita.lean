import TGLExt.APassadaDaVazia
import TGLExt.APassadaDaClasse
import TGLExt.APassadaDaUnidade
import TGLExt.APassadaDoFiltro
import TGLExt.APassadaDaMarca

set_option autoImplicit false

/-!
# Horn decidido na fita

As cinco passadas, cada uma com cota linear de passos, instanciam `o_passo_tem_maquina`,
`horn_na_fita` e `as_setas_o_pombo_e_horn_numa_so_maquina` de `HornDadasAsPassadas`:

* `o_passo_de_horn_tem_maquina`: o passo `propaga` tem TM2 de tempo polinomial sobre a fita da
  fórmula.
* `horn_na_maquina_padrao`: `DecideNaFitaEm EHorn`: uma TM2 de tempo polinomial, recebendo só a
  fórmula, escreve o bit de SAT em toda fórmula de Horn.
* `as_tres_classes_numa_so_maquina`: o mesmo para a união das cláusulas de até dois lados, do
  pombo canônico e de Horn.

[KNOWN: Dowling e Gallier, 1984: Horn é decidível em tempo linear.] É um resultado de classe:
fora das três classes, decidir na fita é `AFronteira`
(`fora_das_setas_do_pombo_e_de_horn_e_a_fronteira`), que segue [OPEN].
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

end TGLExt.HornNaFita
