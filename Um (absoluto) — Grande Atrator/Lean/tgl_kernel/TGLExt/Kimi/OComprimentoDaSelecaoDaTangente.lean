import TGLExt.Kimi.OPuxaoDoNome
import TGLExt.Kimi.OComprimentoDaEmergenciaEliptica

set_option autoImplicit false

/-!
# A resistência de Bloch e a condição para uma tangente única

Nos polos booleanos, as duas inversões possíveis têm a mesma resistência: o escalar não escolhe a
letra. A seleção só fica única quando cada índice recebe uma coordenada interior e todas essas
coordenadas são distintas. Como `betaBloch` é estritamente decrescente, o índice de maior
resistência existe e é único sob essas hipóteses.
-/

namespace TGLExt.OComprimentoDaSelecaoDaTangente

open TGLExt TGLExt.TraducaoTuring Cube418
open TGLExt.OPuxaoDoNome TGLExt.OComprimentoDaEmergenciaEliptica

/-- A coordenada `z` do polo booleano. -/
def zDoBit (b : Bool) : ℝ := if b then 1 else -1

/-- A resistência entre dois polos booleanos, normalizada entre zero e um. -/
noncomputable def resistenciaEntre (a b : Bool) : ℝ := |zDoBit a - zDoBit b| / 2

/-- A resistência é zero na igualdade e um na diferença. -/
theorem resistenciaEntre_eq (a b : Bool) : resistenciaEntre a b = if a = b then 0 else 1 := by
  cases a <;> cases b <;> norm_num [resistenciaEntre, zDoBit]

/-- As duas inversões nos polos têm a mesma resistência: ela não seleciona uma direção. -/
theorem as_duas_inversoes_tem_a_mesma_resistencia :
    resistenciaEntre false true = resistenciaEntre true false := by
  norm_num [resistenciaEntre, zDoBit]

/-- A soma das resistências dos polos é o número de discordâncias. -/
theorem soma_resistencias_eq_discordancias {n : ℕ} (s w : Assignment n) :
    ∀ C : Clausula n,
      (C.map fun l => resistenciaEntre (w l.var) (s l.var)).sum = (discordancias s w C : ℝ) := by
  intro C
  induction C with
  | nil => simp [discordancias]
  | cons l C ih =>
      simp only [List.map_cons, List.sum_cons, discordancias, List.countP_cons]
      rw [ih, resistenciaEntre_eq]
      by_cases h : w l.var = s l.var <;> simp [h, discordancias, add_comm]

/-- O puxão é a resistência média dos polos de Bloch na cláusula. -/
theorem puxao_eq_resistencia_media {n : ℕ} (s w : Assignment n) (C : Clausula n) :
    puxaoDoNome s w C = (C.map fun l => resistenciaEntre (w l.var) (s l.var)).sum / C.length := by
  unfold puxaoDoNome
  rw [soma_resistencias_eq_discordancias]

/-- A resistência da curva é estritamente decrescente na coordenada de Bloch. -/
theorem betaBloch_estritamente_decrescente : StrictAnti betaBloch := by
  intro a b hab
  dsimp [betaBloch]
  linarith

/-- Em um tipo finito não vazio, toda função injetiva tem um único maximizador. -/
theorem existe_maximo_unico {ι : Type*} [Fintype ι] [Nonempty ι]
    (z : ι → ℝ) (hz : Function.Injective z) :
    ∃! i, ∀ j, z j ≤ z i := by
  obtain ⟨i, _, hi⟩ :=
    Finset.exists_max_image (Finset.univ : Finset ι) z Finset.univ_nonempty
  refine ⟨i, fun j => hi j (Finset.mem_univ j), ?_⟩
  intro k hk
  apply hz
  exact le_antisymm (hi k (Finset.mem_univ k)) (hk i)

/-- Há um único maximizador da resistência quando as coordenadas são distintas. -/
theorem existe_maximo_unico_da_resistencia {ι : Type*} [Fintype ι] [Nonempty ι]
    (z : ι → ℝ) (hz : Function.Injective z) :
    ∃! i, ∀ j, betaBloch (z j) ≤ betaBloch (z i) := by
  exact existe_maximo_unico (fun j => betaBloch (z j))
    (betaBloch_estritamente_decrescente.injective.comp hz)

/-- Coordenadas interiores e separadas: a condição suficiente para curva e escolha única. -/
def CoordenadaInterior {ι : Type*} (z : ι → ℝ) : Prop :=
  (∀ j, -1 < z j ∧ z j < 1) ∧ Function.Injective z

/-- O índice da tangente é o único maximizador da resistência sob `CoordenadaInterior`. -/
noncomputable def indiceDaTangente {ι : Type*} [Fintype ι] [Nonempty ι]
    (z : ι → ℝ) (hz : CoordenadaInterior z) : ι :=
  Classical.choose (existe_maximo_unico_da_resistencia z hz.2)

/-- O índice da tangente maximiza a resistência. -/
theorem indiceDaTangente_maximiza {ι : Type*} [Fintype ι] [Nonempty ι]
    (z : ι → ℝ) (hz : CoordenadaInterior z) (j : ι) :
    betaBloch (z j) ≤ betaBloch (z (indiceDaTangente z hz)) := by
  exact (Classical.choose_spec (existe_maximo_unico_da_resistencia z hz.2)).1 j

/-- Qualquer maximizador da resistência é o índice da tangente. -/
theorem indiceDaTangente_unico {ι : Type*} [Fintype ι] [Nonempty ι]
    (z : ι → ℝ) (hz : CoordenadaInterior z) (k : ι)
    (hk : ∀ j, betaBloch (z j) ≤ betaBloch (z k)) :
    k = indiceDaTangente z hz := by
  exact (Classical.choose_spec (existe_maximo_unico_da_resistencia z hz.2)).2 k hk

#print axioms as_duas_inversoes_tem_a_mesma_resistencia
#print axioms puxao_eq_resistencia_media
#print axioms existe_maximo_unico_da_resistencia
#print axioms indiceDaTangente_maximiza
#print axioms indiceDaTangente_unico

end TGLExt.OComprimentoDaSelecaoDaTangente
