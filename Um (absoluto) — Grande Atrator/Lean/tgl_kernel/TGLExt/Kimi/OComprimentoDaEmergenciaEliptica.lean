import TGLExt.OTracoEACurvaEliptica
import TGLExt.AFronteiraEAEsferaDeBloch

set_option autoImplicit false

/-!
# A emergência da resistência de Bloch na curva elíptica

Escolha de parametrização: a resistência já medida no fluxo, `β(zB) = (1 − zB)/2`, é o parâmetro
da curva. O nome da curva é `1 − β = (1 + zB)/2`, o peso espectral do polo norte. No lado oposto,
`zB ↦ −zB`, o nome e a resistência trocam de lugar. A curva e a theta convergente exigem
`−1 < zB < 1`; nos polos, a decomposição espectral permanece, mas a curva não é não degenerada.
-/

namespace TGLExt.OComprimentoDaEmergenciaEliptica

open Filter Topology
open TGLExt.OTracoEACurvaEliptica
open TGLExt.AFronteiraEAEsferaDeBloch

/-- A meia distância ao polo norte, usada como parâmetro da curva. -/
noncomputable def betaBloch (zB : ℝ) : ℝ := (1 - zB) / 2

/-- O peso espectral do polo norte. -/
noncomputable def pesoNorte (zB : ℝ) : ℝ := (1 + zB) / 2

/-- Um menos a resistência é o peso do polo norte. -/
theorem um_menos_betaBloch (zB : ℝ) : 1 - betaBloch zB = pesoNorte zB := by
  unfold betaBloch pesoNorte
  ring

/-- A resistência do lado oposto é o peso do lado original. -/
theorem betaBloch_lado_oposto (zB : ℝ) : betaBloch (-zB) = pesoNorte zB := by
  unfold betaBloch pesoNorte
  ring

/-- O peso do lado oposto é a resistência do lado original. -/
theorem pesoNorte_lado_oposto (zB : ℝ) : pesoNorte (-zB) = betaBloch zB := by
  unfold betaBloch pesoNorte
  ring

/-- O nome da curva da resistência é o peso espectral do polo norte. -/
theorem o_nome_da_curva_e_o_peso_norte {zB : ℝ} (hz : -1 < zB) :
    nome (tau (betaBloch zB)) = ((pesoNorte zB : ℝ) : ℂ) := by
  have hβ : betaBloch zB < 1 := by unfold betaBloch; linarith
  rw [o_nome_e_um_menos_betatgl hβ]
  simp only [betaBloch, pesoNorte]
  push_cast
  ring

/-- O lado oposto troca o nome da curva pela resistência original. -/
theorem o_lado_oposto_troca_o_nome_da_curva {zB : ℝ} (hz0 : -1 < zB) (hz1 : zB < 1) :
    nome (tau (betaBloch (-zB))) = 1 - nome (tau (betaBloch zB)) := by
  have hβz : betaBloch zB < 1 := by unfold betaBloch; linarith
  have hβnz : betaBloch (-zB) < 1 := by unfold betaBloch; linarith
  rw [o_nome_e_um_menos_betatgl hβnz, o_nome_e_um_menos_betatgl hβz]
  simp only [betaBloch]
  push_cast
  ring

/-- Entre os polos, a curva é não degenerada e o traço converge. -/
theorem a_curva_da_resistencia_existe {zB : ℝ} (hz0 : -1 < zB) (hz1 : zB < 1) :
    LinearIndependent ℝ ![(1 : ℂ), tau (betaBloch zB)] ∧
      Summable (fun n : ℤ => jacobiTheta₂_term n 0 (tau (betaBloch zB))) := by
  have hβ : betaBloch zB < 1 := by unfold betaBloch; linarith
  have h0 : 0 < betaBloch zB := by unfold betaBloch; linarith
  refine ⟨(a_curva_so_existe_fora_do_traco hβ).mpr h0.ne', ?_⟩
  exact (o_traco_so_converge_com_passo hβ 0).mpr h0

/-- Os polos formam uma decomposição espectral ortogonal, com os dois lados idempotentes. -/
theorem os_polos_em_angulo_reto :
    estado 0 0 1 * estado 0 0 1 = estado 0 0 1 ∧
      estado 0 0 (-1) * estado 0 0 (-1) = estado 0 0 (-1) ∧
      estado 0 0 1 * estado 0 0 (-1) = 0 ∧
      estado 0 0 (-1) * estado 0 0 1 = 0 ∧
      estado 0 0 1 + estado 0 0 (-1) = 1 := by
  refine ⟨(a_esfera_sao_os_nomes 0 0 1).mpr (by norm_num),
    (a_esfera_sao_os_nomes 0 0 (-1)).mpr (by norm_num), ?_, ?_, ?_⟩
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [estado, Matrix.mul_apply, Fin.sum_univ_two]
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [estado, Matrix.mul_apply, Fin.sum_univ_two]
  · ext i j
    fin_cases i <;> fin_cases j <;> simp [estado]

/-- No ângulo reto do fluxo linear, o ponto de Bloch vai ao lado oposto. -/
theorem o_angulo_reto_vai_ao_lado_oposto :
    bx ![(Real.cos (Real.pi / 2) : ℂ), (Real.sin (Real.pi / 2) : ℂ)] = 0 ∧
      bY ![(Real.cos (Real.pi / 2) : ℂ), (Real.sin (Real.pi / 2) : ℂ)] = 0 ∧
      bz ![(Real.cos (Real.pi / 2) : ℂ), (Real.sin (Real.pi / 2) : ℂ)] = -1 := by
  have h := o_angulo_dobra_na_esfera (Real.pi / 2)
  have hp : 2 * (Real.pi / 2) = Real.pi := by ring
  rw [hp, Real.sin_pi, Real.cos_pi] at h
  exact h

/-- No polo norte, a resistência é zero. -/
theorem betaBloch_norte : betaBloch 1 = 0 := by norm_num [betaBloch]

/-- No polo sul, a resistência é um. -/
theorem betaBloch_sul : betaBloch (-1) = 1 := by norm_num [betaBloch]

#print axioms o_nome_da_curva_e_o_peso_norte
#print axioms o_lado_oposto_troca_o_nome_da_curva
#print axioms a_curva_da_resistencia_existe
#print axioms os_polos_em_angulo_reto
#print axioms o_angulo_reto_vai_ao_lado_oposto

end TGLExt.OComprimentoDaEmergenciaEliptica
