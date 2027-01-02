import TGLExt.Kimi.ADecisaoPorPlacaUniforme

set_option autoImplicit false

/-!
# A máquina da decisão por placa é a fronteira

`decidePorPlaca U H f = decideSAT f` em toda fórmula (`decidePorPlaca_eq_decideSAT`). Logo, para
toda placa uniforme `U` e todo reconhecedor da raiz `H`:

* `a_maquina_da_decisao_por_placa_e_a_fronteira : MaquinaDaDecisaoPorPlaca U H ↔ AFronteira`.
-/

namespace TGLExt.AMaquinaDaPlacaEAFronteira

open TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.Kimi.APlacaUniformeNaFita TGLExt.Kimi.AReconhecedorDaRaizTipada
open TGLExt.Kimi.ADecisaoPorPlacaUniforme

/-- ★ A MÁQUINA DA DECISÃO POR PLACA É A FRONTEIRA: para toda placa uniforme e todo reconhecedor
    da raiz, uma TM2 polinomial da decisão por placa existe se e só se `AFronteira`. -/
theorem a_maquina_da_decisao_por_placa_e_a_fronteira (U : PlacaUniformeNaFita)
    (H : AlvoDaRaizTipada) : MaquinaDaDecisaoPorPlaca U H ↔ AFronteira := by
  refine ⟨a_fronteira_da_decisao_por_placa U H, fun ⟨D⟩ =>
    ⟨TGLExt.AOrdemFielNaFita.trocaSaida D (fun f => ?_)⟩⟩
  rw [decidePorPlaca_eq_decideSAT]

end TGLExt.AMaquinaDaPlacaEAFronteira
