import TGLExt.Kimi.ATangenteDaCubica
import TGLExt.OTracoEACurvaEliptica

set_option autoImplicit false

/-!
# A tangente da curva associada ao traço

A cúbica de `curva β` permite aplicar a determinação algébrica da interseção residual a
`x = ℘(z)` e `y = ℘′(z)`. O ponto de contato é não vertical quando `℘′(z) ≠ 0`.
-/

namespace TGLExt.ATangenteDoTracoElitico

open TGLExt.OTracoEACurvaEliptica
open TGLExt.ATangenteDaCubica

/-- O ponto residual da tangente à curva associada ao traço. -/
noncomputable def residualDaCurva {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ) : ℂ × ℂ :=
  let L := curva β hβ h0
  let x := L.weierstrassP z
  let y := L.derivWeierstrassP z
  (terceiroX L.g₂ x y, retaTangente L.g₂ x y (terceiroX L.g₂ x y))

/-- O ponto residual da tangente permanece na cúbica de Weierstrass do traço. -/
theorem o_residual_da_tangente_esta_na_curva {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice)
    (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0) :
    (residualDaCurva hβ h0 z).2 ^ 2 =
      4 * (residualDaCurva hβ h0 z).1 ^ 3
        - (curva β hβ h0).g₂ * (residualDaCurva hβ h0 z).1 - (curva β hβ h0).g₃ := by
  simpa only [residualDaCurva] using
    (a_tangente_determina_o_terceiro_ponto
      (curva β hβ h0).g₂ (curva β hβ h0).g₃
      ((curva β hβ h0).weierstrassP z) ((curva β hβ h0).derivWeierstrassP z)
      hy (a_curva_de_dentro_e_cubica hβ h0 z hz))

/-- O ponto de dobro determinado pela regra da tangente: a reflexão do residual. -/
noncomputable def dobroPelaTangente {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ) : ℂ × ℂ :=
  ((residualDaCurva hβ h0 z).1, -(residualDaCurva hβ h0 z).2)

/-- O dobro determinado pela tangente também permanece na cúbica. -/
theorem o_dobro_pela_tangente_esta_na_curva {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice)
    (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0) :
    (dobroPelaTangente hβ h0 z).2 ^ 2 =
      4 * (dobroPelaTangente hβ h0 z).1 ^ 3
        - (curva β hβ h0).g₂ * (dobroPelaTangente hβ h0 z).1 - (curva β hβ h0).g₃ := by
  rw [show (dobroPelaTangente hβ h0 z).2 = -(residualDaCurva hβ h0 z).2 by rfl, neg_sq]
  exact o_residual_da_tangente_esta_na_curva hβ h0 z hz hy

#print axioms o_residual_da_tangente_esta_na_curva
#print axioms o_dobro_pela_tangente_esta_na_curva

end TGLExt.ATangenteDoTracoElitico
