import TGLExt.Kimi.OComprimentoDaSelecaoDaTangente
import TGLExt.Fronteira418.QWEN.ALagrangianaDaTGL

set_option autoImplicit false

/-!
# A coordenada de Bloch dada pelos multiplicadores

A coordenada `z(μ) = μ/(1 + μ)` é interior e estritamente crescente para `μ > 0`. A resistência da
curva fica `betaBloch(z(μ)) = 1/(2(1 + μ))`. Logo o índice da tangente escolhe o menor
multiplicador, quando todos são positivos e distintos. Multiplicadores constantes não bastam.
-/

namespace TGLExt.OComprimentoDaCoordenadaLagrange

open TGLExt.OComprimentoDaSelecaoDaTangente TGLExt.OComprimentoDaEmergenciaEliptica

/-- A coordenada de Bloch associada a um multiplicador não negativo. -/
noncomputable def zLagrange (μ : ℝ) : ℝ := μ / (1 + μ)

/-- A coordenada é positiva quando o multiplicador é positivo. -/
theorem zLagrange_pos {μ : ℝ} (hμ : 0 < μ) : 0 < zLagrange μ := by
  unfold zLagrange
  exact div_pos hμ (by linarith)

/-- A coordenada fica abaixo de um quando o multiplicador é positivo. -/
theorem zLagrange_lt_um {μ : ℝ} (hμ : 0 < μ) : zLagrange μ < 1 := by
  have hden : 0 < 1 + μ := by linarith
  have hfrac : 0 < 1 / (1 + μ) := div_pos (by norm_num) hden
  have hEq : zLagrange μ + 1 / (1 + μ) = 1 := by
    dsimp [zLagrange]
    rw [← add_div]
    field_simp [hden.ne']
    ring
  linarith

/-- A coordenada é estritamente crescente nos multiplicadores positivos. -/
theorem zLagrange_estritamente_crescente_em : StrictMonoOn zLagrange (Set.Ioi 0) := by
  intro a ha b hb hab
  change 0 < a at ha
  change 0 < b at hb
  have ha' : 0 < 1 + a := by linarith
  have hb' : 0 < 1 + b := by linarith
  have hform : zLagrange b - zLagrange a = (b - a) / ((1 + a) * (1 + b)) := by
    dsimp [zLagrange]
    field_simp [ha'.ne', hb'.ne']
    ring
  rw [← sub_pos, hform]
  exact div_pos (sub_pos.mpr hab) (mul_pos ha' hb')

/-- A resistência da curva de um multiplicador positivo. -/
theorem betaBloch_zLagrange {μ : ℝ} (hμ : 0 < μ) :
    betaBloch (zLagrange μ) = 1 / (2 * (1 + μ)) := by
  unfold betaBloch zLagrange
  field_simp [show 1 + μ ≠ 0 by linarith]
  ring

/-- A resistência é estritamente decrescente nos multiplicadores positivos. -/
theorem betaBloch_zLagrange_estritamente_decrescente_em :
    StrictAntiOn (fun μ => betaBloch (zLagrange μ)) (Set.Ioi 0) := by
  intro a ha b hb hab
  exact betaBloch_estritamente_decrescente
    (zLagrange_estritamente_crescente_em ha hb hab)

/-- Multiplicadores positivos e distintos produzem coordenadas interiores e injetivas. -/
theorem coordenada_dos_multiplicadores {ι : Type*} [Fintype ι] [Nonempty ι]
    (μ : ι → ℝ) (hpos : ∀ j, 0 < μ j) (hinj : Function.Injective μ) :
    CoordenadaInterior (fun j => zLagrange (μ j)) := by
  refine ⟨fun j => ⟨by have h := zLagrange_pos (hpos j); linarith, zLagrange_lt_um (hpos j)⟩, ?_⟩
  intro a b hab
  apply hinj
  rcases lt_trichotomy (μ a) (μ b) with h | h | h
  · have hlt := zLagrange_estritamente_crescente_em (hpos a) (hpos b) h
    exact (ne_of_lt hlt hab).elim
  · exact h
  · have hgt := zLagrange_estritamente_crescente_em (hpos b) (hpos a) h
    exact (ne_of_gt hgt hab).elim

/-- O índice da tangente escolhe um multiplicador mínimo. -/
theorem indiceDaTangente_e_menor_multiplicador {ι : Type*} [Fintype ι] [Nonempty ι]
    (μ : ι → ℝ) (hpos : ∀ j, 0 < μ j) (hinj : Function.Injective μ) (j : ι) :
    μ (indiceDaTangente (fun k => zLagrange (μ k))
      (coordenada_dos_multiplicadores μ hpos hinj)) ≤ μ j := by
  let z := fun k => zLagrange (μ k)
  let hz : CoordenadaInterior z := coordenada_dos_multiplicadores μ hpos hinj
  by_contra hnot
  have hlt : μ j < μ (indiceDaTangente z hz) := lt_of_not_ge hnot
  have hzlt : z j < z (indiceDaTangente z hz) :=
    zLagrange_estritamente_crescente_em (hpos _) (hpos _) hlt
  have hbgt : betaBloch (z (indiceDaTangente z hz)) < betaBloch (z j) :=
    betaBloch_estritamente_decrescente hzlt
  have hmax := indiceDaTangente_maximiza z hz j
  exact (not_le_of_gt hbgt) hmax

/-- Positividade não basta: multiplicadores constantes não produzem coordenadas injetivas. -/
theorem multiplicadores_constantes_nao_injetivos :
    ¬ Function.Injective (fun _ : Fin 2 => (1 : ℝ)) := by
  intro h
  have hne : (0 : Fin 2) ≠ 1 := by decide
  exact hne (h rfl)

#print axioms zLagrange_pos
#print axioms zLagrange_lt_um
#print axioms zLagrange_estritamente_crescente_em
#print axioms betaBloch_zLagrange
#print axioms coordenada_dos_multiplicadores
#print axioms indiceDaTangente_e_menor_multiplicador
#print axioms multiplicadores_constantes_nao_injetivos

end TGLExt.OComprimentoDaCoordenadaLagrange
