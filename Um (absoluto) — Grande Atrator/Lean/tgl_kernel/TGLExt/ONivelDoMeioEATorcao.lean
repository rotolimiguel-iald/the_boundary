import TGLExt.OSpinEAEsferaForaDoQubit

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# O nível do meio do spin 1 e a torção do par (v421, candidato, 30/12/2026)

Continua `OSpinEAEsferaForaDoQubit`, onde ficou em parede que o nível `m = 0` do spin 1 é Nome e
não é ponto da esfera do spin (`o_nivel_do_meio_nao_e_spin`). Aqui, o papel dele na torção do par.

No spin 1 em forma vetorial (`ℂ³`, `(S_k)_{ij} = −i ε_{kij}`), os polos `m = ±1` são as luzes
transversas `(1, ±i, 0)` do selado `TheLightInterface`, e o meio `m = 0` é a direção longitudinal
`e_z`, real: a direção da própria trajetória.

**Teoremas.**

1. ★★★★ `os_niveis_do_spin_um`: `S_z e_z = 0`, `S_z (1, i, 0) = (1, i, 0)`, `S_z (1, −i, 0) =
   −(1, −i, 0)`; `a_luz_e_o_polo_transverso` (as luzes do selado são os polos);
   `o_meio_e_ortogonal_a_luz`.
2. ★★★★ `o_real_nao_tem_spin`: todo vetor real tem spin médio zero, pela mesma antissimetria que
   tira a torção da trajetória (`a_antissimetria_mata_o_simetrico`, selado); `o_meio_nao_tem_spin`;
   `o_polo_tem_spin` (o polo `(1, i, 0)` tem spin médio `(0, 0, 2)`, isto é, `1` normalizado).
3. ★★★★ `os_coerentes_sao_isotropicos`: na forma vetorial, todo coerente do spin 1 tem
   `ε·ε = 0` (bilinear); o meio tem `e_z·e_z = 1` (`o_meio_nao_e_isotropico`). Daí
   `o_meio_nao_e_spin_por_invariante`: o meio não é coerente por fase nenhuma.
4. ★★★★ A torção do par: `a_torcao_do_par_nao_morde_o_meio` (o spin médio do meio é zero, então a
   mordida `x^a(A·S) − S^a(A·x)` é zero); `a_torcao_do_par_morde_o_polo`.

**Paredes, em teorema.**

* ★★★★ `a_torcao_do_par_confunde_o_meio_com_o_um_absoluto`: o Nome do meio e o Um absoluto `⅓·1`
  têm o mesmo spin médio, zero; a torção do par não os separa.
* ★★★★ `o_quadrado_separa_o_meio_do_centro`: quem os separa é o quadrado, `⟨S_z²⟩ = 0` no meio e
  `⅔` no centro: o meio é alinhamento (posto 2), não orientação (vetor).

`AFronteira` segue [OPEN] e não se move com este módulo.
-/

namespace TGLExt.ONivelDoMeioEATorcao

/-- tática desta pedra: fecha identidades em `ℂ` que só pedem `i² = −1`. -/
macro "fecha_i" : tactic =>
  `(tactic| first
    | ring1
    | linear_combination Complex.I_sq
    | linear_combination (-1 : ℂ) * Complex.I_sq
    | linear_combination (2 : ℂ) * Complex.I_sq
    | linear_combination (-2 : ℂ) * Complex.I_sq)

open ComplexConjugate
open TGLExt.OUmAbsolutoEONome (amplitude)
open TGLExt.OSpinEAEsferaForaDoQubit (coerente)

/-! ## 1. O spin 1 em forma vetorial -/

/-- O símbolo de Levi-Civita, `ε_{kij} = (k − i)(i − j)(j − k)/2`. -/
noncomputable def levi (k i j : Fin 3) : ℝ :=
  (((k : ℕ) : ℝ) - ((i : ℕ) : ℝ)) * (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) *
    (((j : ℕ) : ℝ) - ((k : ℕ) : ℝ)) / 2

theorem levi_antissimetrico (k : Fin 3) : ∀ i j, levi k i j = -levi k j i := by
  intro i j
  unfold levi
  ring

/-- As matrizes do spin 1 em forma vetorial: `(S_k)_{ij} = −i ε_{kij}`. -/
noncomputable def spin (k : Fin 3) : Matrix (Fin 3) (Fin 3) ℂ :=
  Matrix.of fun i j => -Complex.I * (levi k i j : ℂ)

/-- O spin médio `⟨ε, S_k ε⟩`. -/
noncomputable def spinMedio (ε : Fin 3 → ℂ) (k : Fin 3) : ℂ :=
  ∑ i, ∑ j, conj (ε i) * spin k i j * ε j

/-- O meio `m = 0`: a direção longitudinal. -/
def ez : Fin 3 → ℂ := ![0, 0, 1]

/-- Os polos `m = ±1`: as luzes transversas. -/
def luzMais : Fin 3 → ℂ := ![1, Complex.I, 0]

def luzMenos : Fin 3 → ℂ := ![1, -Complex.I, 0]

/-- ★★★★ OS NÍVEIS DO SPIN 1: `S_z e_z = 0`, `S_z (1, i, 0) = (1, i, 0)`,
`S_z (1, −i, 0) = −(1, −i, 0)`. -/
theorem os_niveis_do_spin_um :
    (spin 2).mulVec ez = 0 ∧ (spin 2).mulVec luzMais = luzMais ∧
    (spin 2).mulVec luzMenos = -luzMenos := by
  refine ⟨?_, ?_, ?_⟩ <;>
  · funext i
    fin_cases i <;>
      simp [spin, levi, ez, luzMais, luzMenos, Matrix.mulVec, dotProduct, Fin.sum_univ_three] <;>
      fecha_i

/-- ★★★★ A LUZ É O POLO TRANSVERSO: as luzes `ε_±` do selado, postas no plano transverso, são os
polos do spin 1. -/
theorem a_luz_e_o_polo_transverso :
    luzMais = ![TGLExt.lightPlus 0, TGLExt.lightPlus 1, 0] ∧
    luzMenos = ![TGLExt.lightMinus 0, TGLExt.lightMinus 1, 0] := by
  constructor <;> funext i <;> fin_cases i <;>
    simp [luzMais, luzMenos, TGLExt.lightPlus, TGLExt.lightMinus]

/-- ★★★★ O MEIO É ORTOGONAL À LUZ. -/
theorem o_meio_e_ortogonal_a_luz : amplitude ez luzMais = 0 ∧ amplitude ez luzMenos = 0 := by
  constructor <;> simp [amplitude, ez, luzMais, luzMenos, Fin.sum_univ_three]

/-! ## 2. O real não tem spin -/

/-- ★★★★ O REAL NÃO TEM SPIN: para `u` real, `⟨u, S_k u⟩ = 0`, pela antissimetria que mata o
simétrico (a mesma que tira a torção da trajetória). -/
theorem o_real_nao_tem_spin (u : Fin 3 → ℝ) (k : Fin 3) :
    spinMedio (fun i => (u i : ℂ)) k = 0 := by
  have h := TGLExt.ATorcaoNaLuz.a_antissimetria_mata_o_simetrico (levi k)
    (fun i j => u i * u j) (levi_antissimetrico k) (fun _ _ => mul_comm _ _)
  have e : spinMedio (fun i => (u i : ℂ)) k =
      -Complex.I * ((∑ i, ∑ j, levi k i j * (u i * u j) : ℝ) : ℂ) := by
    simp only [spinMedio, spin, Matrix.of_apply, Complex.conj_ofReal]
    push_cast
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    ring
  rw [e, h, Complex.ofReal_zero, mul_zero]

/-- ★★★★ O MEIO NÃO TEM SPIN. -/
theorem o_meio_nao_tem_spin (k : Fin 3) : spinMedio ez k = 0 := by
  have h := o_real_nao_tem_spin ![0, 0, 1] k
  have e : (fun i => (((![0, 0, 1] : Fin 3 → ℝ) i : ℝ) : ℂ)) = ez := by
    funext i
    fin_cases i <;> simp [ez]
  rwa [e] at h

/-- ★★★★ O POLO TEM SPIN: `⟨S⟩` em `(1, i, 0)` é `(0, 0, 2)` (spin `1` com a norma `2`). -/
theorem o_polo_tem_spin :
    spinMedio luzMais 0 = 0 ∧ spinMedio luzMais 1 = 0 ∧ spinMedio luzMais 2 = 2 := by
  refine ⟨?_, ?_, ?_⟩
  · simp [spinMedio, spin, levi, luzMais, Fin.sum_univ_three]
  · simp [spinMedio, spin, levi, luzMais, Fin.sum_univ_three]
  · simp [spinMedio, spin, levi, luzMais, Fin.sum_univ_three]
    fecha_i

/-! ## 3. Os coerentes são isotrópicos -/

/-- O vetor do spin 1 a partir das componentes `m = +1, 0, −1`, com `e_± = ∓(1, ±i, 0)/√2`. -/
noncomputable def cartesiano (c : Fin 3 → ℂ) : Fin 3 → ℂ :=
  ![(c 2 - c 0) / (Real.sqrt 2 : ℂ), -Complex.I * (c 0 + c 2) / (Real.sqrt 2 : ℂ), c 1]

/-- A forma bilinear (não hermitiana) `ε·δ = Σ εᵢ δᵢ`. -/
def bilinear (ε δ : Fin 3 → ℂ) : ℂ := ∑ i, ε i * δ i

theorem raiz_de_dois : ((Real.sqrt 2 : ℝ) : ℂ) ^ 2 = 2 := by
  rw [← Complex.ofReal_pow, Real.sq_sqrt (by norm_num)]
  norm_num

theorem raiz_de_dois_ne : ((Real.sqrt 2 : ℝ) : ℂ) ≠ 0 := by
  exact_mod_cast (Real.sqrt_pos.mpr (by norm_num : (0 : ℝ) < 2)).ne'

/-- O coerente do spin 1 em forma vetorial, vezes `√2`: `(b² − a², −i(a² + b²), 2ab)`. -/
theorem o_coerente_vetorial (v : Fin 2 → ℂ) :
    ((Real.sqrt 2 : ℝ) : ℂ) • cartesiano (coerente 2 v) =
      ![v 1 ^ 2 - v 0 ^ 2, -Complex.I * (v 0 ^ 2 + v 1 ^ 2), 2 * (v 0 * v 1)] := by
  have hs := raiz_de_dois
  have hs0 := raiz_de_dois_ne
  funext i
  fin_cases i
  · simp [cartesiano, coerente]
    field_simp
  · simp [cartesiano, coerente]
    field_simp
  · simp [cartesiano, coerente, Nat.choose]
    linear_combination (v 0 * v 1) * hs

/-- ★★★★ OS COERENTES SÃO ISOTRÓPICOS: `ε·ε = 0` para todo coerente do spin 1. -/
theorem os_coerentes_sao_isotropicos (v : Fin 2 → ℂ) :
    bilinear (cartesiano (coerente 2 v)) (cartesiano (coerente 2 v)) = 0 := by
  have hs0 := raiz_de_dois_ne
  have h := o_coerente_vetorial v
  have hb : ((Real.sqrt 2 : ℝ) : ℂ) ^ 2 *
      bilinear (cartesiano (coerente 2 v)) (cartesiano (coerente 2 v)) = 0 := by
    have e : ((Real.sqrt 2 : ℝ) : ℂ) ^ 2 *
        bilinear (cartesiano (coerente 2 v)) (cartesiano (coerente 2 v)) =
        bilinear (((Real.sqrt 2 : ℝ) : ℂ) • cartesiano (coerente 2 v))
          (((Real.sqrt 2 : ℝ) : ℂ) • cartesiano (coerente 2 v)) := by
      simp only [bilinear, Pi.smul_apply, smul_eq_mul, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    rw [e, h]
    simp [bilinear, Fin.sum_univ_three]
    linear_combination ((v 0 ^ 2 + v 1 ^ 2) ^ 2) * Complex.I_sq
  rcases mul_eq_zero.mp hb with h0 | h0
  · exact absurd ((pow_eq_zero_iff two_ne_zero).mp h0) hs0
  · exact h0

/-- ★★★★ O MEIO NÃO É ISOTRÓPICO: o meio `(0, 1, 0)` vai em `e_z`, e `e_z·e_z = 1`. -/
theorem o_meio_nao_e_isotropico :
    cartesiano ![0, 1, 0] = ez ∧ bilinear ez ez = 1 := by
  refine ⟨?_, by simp [bilinear, ez, Fin.sum_univ_three]⟩
  funext i
  fin_cases i <;> simp [cartesiano, ez]

/-- PAREDE (por invariante). O meio não é coerente por fase nenhuma: a isotropia separa. -/
theorem o_meio_nao_e_spin_por_invariante (v : Fin 2 → ℂ) (c : ℂ) (hc : c ≠ 0) :
    coerente 2 v ≠ c • ![0, 1, 0] := by
  intro h
  have hi := os_coerentes_sao_isotropicos v
  rw [h] at hi
  have e : cartesiano (c • ![0, 1, 0]) = c • ez := by
    funext i
    fin_cases i <;> simp [cartesiano, ez]
  rw [e] at hi
  simp [bilinear, ez, Fin.sum_univ_three] at hi
  exact hc hi

/-! ## 4. A torção do par -/

/-- O spin médio como vetor espacial de `Fin 4` (componente temporal zero). -/
noncomputable def spin4 (ε : Fin 3 → ℂ) : Fin 4 → ℝ :=
  ![0, (spinMedio ε 0).re, (spinMedio ε 1).re, (spinMedio ε 2).re]

open TGLExt.ATorcaoNaLuz TGLExt.TracialTorsion in
/-- ★★★★ A TORÇÃO DO PAR NÃO MORDE O MEIO: com o spin médio do meio, a mordida é zero, para todo
traço `A` e toda trajetória `x`. -/
theorem a_torcao_do_par_nao_morde_o_meio (A x : Fin 4 → ℝ) (a : Fin 4) :
    ∑ b, ∑ c, torsion A a b c * (x b * spin4 ez c) = 0 := by
  have hz : spin4 ez = 0 := by
    funext i
    fin_cases i <;> simp [spin4, o_meio_nao_tem_spin]
  rw [hz]
  simp

open TGLExt.ATorcaoNaLuz TGLExt.TracialTorsion in
/-- ★★★★ A TORÇÃO DO PAR MORDE O POLO: com traço e trajetória temporais, a mordida no polo é
`−S = (0, 0, 0, −2)`. -/
theorem a_torcao_do_par_morde_o_polo :
    ∑ b, ∑ c, torsion ![1, 0, 0, 0] 3 b c * ((![1, 0, 0, 0] : Fin 4 → ℝ) b * spin4 luzMais c) =
      -2 := by
  have hp : spin4 luzMais = ![0, 0, 0, 2] := by
    obtain ⟨h0, h1, h2⟩ := o_polo_tem_spin
    funext i
    fin_cases i <;> simp [spin4, h0, h1, h2]
  rw [hp, no_spin_a_torcao_entra]
  simp [pareia, Fin.sum_univ_four]

/-- PAREDE. A TORÇÃO DO PAR CONFUNDE O MEIO COM O UM ABSOLUTO: o centro `⅓·1` tem spin médio
`tr(S_k)/3 = 0`, o mesmo do meio. -/
theorem a_torcao_do_par_confunde_o_meio_com_o_um_absoluto (k : Fin 3) :
    ((1 / 3 : ℂ) • spin k).trace = spinMedio ez k := by
  rw [o_meio_nao_tem_spin]
  fin_cases k <;> simp [spin, levi, Matrix.trace]

/-- O quadrado médio `⟨ε, S_k² ε⟩`. -/
noncomputable def quadMedio (ε : Fin 3 → ℂ) (k : Fin 3) : ℂ :=
  ∑ i, ∑ j, conj (ε i) * (spin k * spin k) i j * ε j

/-- PAREDE. O QUADRADO SEPARA O MEIO DO CENTRO: `⟨S_z²⟩ = 0` no meio e `tr(S_z²)/3 = ⅔` no
centro. O meio é alinhamento, não orientação. -/
theorem o_quadrado_separa_o_meio_do_centro :
    quadMedio ez 2 = 0 ∧ ((1 / 3 : ℂ) • (spin 2 * spin 2)).trace = 2 / 3 := by
  constructor
  · simp [quadMedio, spin, levi, ez, Matrix.mul_apply, Fin.sum_univ_three]
  · simp [spin, levi, Matrix.trace, Matrix.mul_apply, Fin.sum_univ_three]
    linear_combination (-2 / 3 : ℂ) * Complex.I_sq

/-- ★★★★ SÍNTESE: O PAPEL DO NÍVEL DO MEIO NA TORÇÃO DO PAR. No spin 1 os polos são as luzes
transversas e o meio é a direção longitudinal, real; o real não tem spin (a antissimetria que tira
a torção da trajetória); os coerentes são isotrópicos e o meio não; a torção do par não morde o
meio e morde o polo; ela confunde o meio com o Um absoluto, e só o quadrado os separa. -/
theorem o_meio_e_a_trajetoria_na_torcao_do_par :
    (spin 2).mulVec ez = 0 ∧
    (∀ k, spinMedio ez k = 0) ∧
    (∀ v : Fin 2 → ℂ, bilinear (cartesiano (coerente 2 v)) (cartesiano (coerente 2 v)) = 0) ∧
    bilinear ez ez = 1 ∧
    (∀ (A x : Fin 4 → ℝ) (a : Fin 4),
      ∑ b, ∑ c, TGLExt.TracialTorsion.torsion A a b c * (x b * spin4 ez c) = 0) ∧
    (∀ k, ((1 / 3 : ℂ) • spin k).trace = spinMedio ez k) ∧
    quadMedio ez 2 ≠ ((1 / 3 : ℂ) • (spin 2 * spin 2)).trace := by
  refine ⟨os_niveis_do_spin_um.1, o_meio_nao_tem_spin, os_coerentes_sao_isotropicos,
    o_meio_nao_e_isotropico.2, a_torcao_do_par_nao_morde_o_meio,
    a_torcao_do_par_confunde_o_meio_com_o_um_absoluto, ?_⟩
  rw [o_quadrado_separa_o_meio_do_centro.1, o_quadrado_separa_o_meio_do_centro.2]
  norm_num

end TGLExt.ONivelDoMeioEATorcao
