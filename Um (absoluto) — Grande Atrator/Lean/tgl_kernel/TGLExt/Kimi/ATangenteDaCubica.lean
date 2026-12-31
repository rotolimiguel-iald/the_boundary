import Mathlib

set_option autoImplicit false

/-!
# A tangente determina a interseção residual da cúbica

Na forma `y² = 4x³ − g₂x − g₃`, a inclinação da tangente em `(x,y)`, para `y ≠ 0`, é
`(12x² − g₂)/(2y)`. Substituir a reta tangente na cúbica produz uma raiz dupla em `x`. A raiz
restante é `λ²/4 − 2x`, e o ponto correspondente da reta continua na mesma cúbica.
-/

namespace TGLExt.ATangenteDaCubica

/-- A inclinação da tangente à cúbica de Weierstrass em `(x,y)`. -/
noncomputable def inclinacao (g₂ x y : ℂ) : ℂ := (12 * x ^ 2 - g₂) / (2 * y)

/-- A ordenada da reta tangente na abscissa `X`. -/
noncomputable def retaTangente (g₂ x y X : ℂ) : ℂ := inclinacao g₂ x y * (X - x) + y

/-- A abscissa residual determinada pela tangente. -/
noncomputable def terceiroX (g₂ x y : ℂ) : ℂ := inclinacao g₂ x y ^ 2 / 4 - 2 * x

/-- A substituição da tangente na cúbica tem uma raiz dupla no ponto de contato. -/
theorem a_tangente_tem_contato_duplo (g₂ g₃ x y X : ℂ) (hy : y ≠ 0)
    (hP : y ^ 2 = 4 * x ^ 3 - g₂ * x - g₃) :
    4 * X ^ 3 - g₂ * X - g₃ - (retaTangente g₂ x y X) ^ 2 =
      (X - x) ^ 2 * (4 * X - (inclinacao g₂ x y ^ 2 - 8 * x)) := by
  have hg₃ : g₃ = 4 * x ^ 3 - g₂ * x - y ^ 2 := by linear_combination hP
  rw [hg₃]
  simp only [retaTangente, inclinacao]
  field_simp [hy]
  ring

/-- A interseção residual, calculada somente pela inclinação, pertence à mesma cúbica. -/
theorem a_tangente_determina_o_terceiro_ponto (g₂ g₃ x y : ℂ) (hy : y ≠ 0)
    (hP : y ^ 2 = 4 * x ^ 3 - g₂ * x - g₃) :
    (retaTangente g₂ x y (terceiroX g₂ x y)) ^ 2 =
      4 * (terceiroX g₂ x y) ^ 3 - g₂ * terceiroX g₂ x y - g₃ := by
  have hg₃ : g₃ = 4 * x ^ 3 - g₂ * x - y ^ 2 := by linear_combination hP
  rw [hg₃]
  simp only [retaTangente, terceiroX, inclinacao]
  field_simp [hy]
  ring

#print axioms a_tangente_tem_contato_duplo
#print axioms a_tangente_determina_o_terceiro_ponto

end TGLExt.ATangenteDaCubica
