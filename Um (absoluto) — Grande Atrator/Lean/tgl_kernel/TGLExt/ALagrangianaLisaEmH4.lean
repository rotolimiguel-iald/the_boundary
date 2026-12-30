import TGLExt.ARaizQuartaLisa
import TGLExt.APositividadeDoLindblad

/-!
# A Lagrangiana em H4: `F_eff(ρ) > 0` e a densidade sem pontas

Com o acoplamento conforme `ξ = 1/6`, o coeficiente do escalar de Ricci é
`F_eff(ρ) = 1/(2κ²) − (1/6)·⟨O⟩_ρ`. Aqui se diz exatamente quando ele é positivo, e que a densidade
montada com o termo modular `φ` e com a radicalização `𝒢(L)` é real-analítica em todos os campos.

* ★★★ `o_corte_da_o_piso_de_ricci`: `O ≤ Λ²·1` e `Λ² < 3/κ²` dão `F_eff ≥ 1/(2κ²) − Λ²/6 > 0`.
* ★★★★ `o_criterio_de_ricci`: `F_eff > 0` em TODO estado ⇔ `(3/κ²)·1 − O` positivo definido;
  ★★★★ `o_corte_e_a_norma`: com `O ≥ 0`, ⇔ `‖O‖ < 3/κ²`.
* ★★★ `o_newton_efetivo`: dentro do corte, `G ≤ G_eff ≤ G/(1 − κ²Λ²/3)`.
* ★★★★ `a_lagrangiana_e_lisa`: a densidade é `ContDiff ℝ ω` em `(R, w, ρ, D, L)` juntos;
  ★★★ `ao_longo_dos_campos`; ★★★ `em_de_sitter_o_termo_modular_se_cala`;
  ★★★★ `a_lagrangiana_lisa_em_H4`: a síntese.

PAREDES: ★★★ `H4_nao_da_o_corte`: há `O ≥ 0` em H4 com `F_eff < 0` em todo estado, logo
`‖O‖ < 3/κ²` é hipótese física e não sai da dimensão quatro. ★★★ `crua_ha_ponta_em_de_sitter`: com o
módulo cru a densidade tem ponta em `w = −1`.

Leitura [INPUT]: a forma da densidade é entrada. Aqui os coeficientes e os sinais ficam livres
(`c : Fin 4 → ℝ`), `betatgl` é um parâmetro real positivo, e os teoremas não dizem que ela é a
Lagrangiana de uma teoria; a densidade com os sinais fixados está em `ALagrangianaCompletaEmH4`.
`ξ = 1/6` e `betatgl` entram em lugares distintos e não se fundem. `AFronteira` não é tocada. Sem
sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ALagrangianaLisaEmH4

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.APositividadeDoLindblad
open TGLExt.ASuavizacaoPeloPiso TGLExt.ARaizQuartaLisa
open scoped ComplexOrder MatrixOrder Matrix.Norms.L2Operator ContDiff

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- As matrizes com a norma de operador são uma C⋆-álgebra. -/
noncomputable local instance matrizesCEstrelaL : CStarAlgebra (Matrix ι ι ℂ) where

/-! ## 1. A leitura de um operador num estado -/

/-- `⟨O⟩_ρ = Re tr(ρ O)`. -/
noncomputable def leitura (O ρ : Matrix ι ι ℂ) : ℝ := (trace (ρ * O)).re

/-- Estado: positivo e de traço um. -/
def Estado (ρ : Matrix ι ι ℂ) : Prop := ρ.PosSemidef ∧ ρ.trace = 1

theorem estado_nao_e_nulo {ρ : Matrix ι ι ℂ} (hρ : Estado ρ) : ρ ≠ 0 := by
  rintro rfl
  simpa using hρ.2

theorem a_leitura_da_diferenca (A B ρ : Matrix ι ι ℂ) :
    leitura (A - B) ρ = leitura A ρ - leitura B ρ := by
  simp [leitura, Matrix.mul_sub, trace_sub]

theorem a_leitura_do_escalar (c : ℝ) {ρ : Matrix ι ι ℂ} (hρ : Estado ρ) :
    leitura (((c : ℝ) : ℂ) • (1 : Matrix ι ι ℂ)) ρ = c := by
  simp [leitura, trace_smul, hρ.2]

/-- A leitura de um positivo num positivo não é negativa. -/
theorem a_leitura_do_positivo {A ρ : Matrix ι ι ℂ} (hA : A.PosSemidef) (hρ : ρ.PosSemidef) :
    0 ≤ leitura A ρ := by
  obtain ⟨C, rfl⟩ := todo_positivo_e_um_quadrado hρ
  have h := (hA.mul_mul_conjTranspose_same C).trace_nonneg
  rw [leitura, Matrix.mul_assoc, trace_mul_comm Cᴴ]
  exact (Complex.le_def.mp h).1

/-- ★★ A leitura de um positivo definido em todo positivo não nulo é estritamente positiva. -/
theorem a_leitura_do_fiel {A ρ : Matrix ι ι ℂ} (hA : A.PosDef) (hρ : ρ.PosSemidef)
    (h0 : ρ ≠ 0) : 0 < leitura A ρ := by
  refine lt_of_le_of_ne (a_leitura_do_positivo hA.posSemidef hρ) fun hz => h0 ?_
  obtain ⟨C, rfl⟩ := todo_positivo_e_um_quadrado hρ
  have h := (hA.posSemidef.mul_mul_conjTranspose_same C).trace_nonneg
  rw [leitura, Matrix.mul_assoc, trace_mul_comm Cᴴ] at hz
  have ht : trace (C * A * Cᴴ) = 0 :=
    Complex.ext hz.symm (Complex.le_def.mp h).2.symm
  rw [o_estado_fiel_nao_ve_um_quadrado_nulo hA ht, Matrix.mul_zero]

/-! ## 2. O coeficiente efetivo de Ricci -/

/-- `F_eff(ρ) = 1/(2κ²) − (1/6)·⟨O⟩_ρ`, com o acoplamento conforme `ξ = 1/6`. -/
noncomputable def fEff (κ : ℝ) (O ρ : Matrix ι ι ℂ) : ℝ :=
  1 / (2 * κ ^ 2) - 1 / 6 * leitura O ρ

theorem fEff_como_leitura {κ : ℝ} (hκ : 0 < κ) (O : Matrix ι ι ℂ) {ρ : Matrix ι ι ℂ}
    (hρ : Estado ρ) :
    fEff κ O ρ = 1 / 6 * leitura (((3 / κ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O) ρ := by
  rw [a_leitura_da_diferenca, a_leitura_do_escalar _ hρ, fEff]
  field_simp
  ring

/-- ★★★ Com `O ≤ Λ²·1` o coeficiente tem piso `1/(2κ²) − Λ²/6`; com `Λ² < 3/κ²` o piso é
    positivo. -/
theorem o_corte_da_o_piso_de_ricci {κ Λ : ℝ} (hκ : 0 < κ) (hΛ : Λ ^ 2 < 3 / κ ^ 2)
    {O ρ : Matrix ι ι ℂ} (hO : (((Λ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O).PosSemidef)
    (hρ : Estado ρ) :
    0 < 1 / (2 * κ ^ 2) - Λ ^ 2 / 6 ∧ 1 / (2 * κ ^ 2) - Λ ^ 2 / 6 ≤ fEff κ O ρ := by
  have h1 := a_leitura_do_positivo hO hρ.1
  rw [a_leitura_da_diferenca, a_leitura_do_escalar _ hρ] at h1
  have h2 : 1 / (2 * κ ^ 2) = 3 / κ ^ 2 / 6 := by field_simp; norm_num
  unfold fEff
  constructor <;> linarith

/-- O estado puro sobre um vetor não nulo. -/
theorem o_estado_puro {x : ι → ℂ} (hx : x ≠ 0) (A : Matrix ι ι ℂ) :
    ∃ ρ : Matrix ι ι ℂ, ∃ c : ℝ, 0 < c ∧ Estado ρ ∧
      leitura A ρ = c * (star x ⬝ᵥ (A *ᵥ x)).re := by
  have hp : 0 < star x ⬝ᵥ x := dotProduct_star_self_pos_iff.mpr hx
  obtain ⟨hr, hi⟩ := Complex.lt_def.mp hp
  set n : ℝ := (star x ⬝ᵥ x).re with hn
  have hn0 : 0 < n := hr
  have he : star x ⬝ᵥ x = ((n : ℝ) : ℂ) := Complex.ext rfl (by simpa using hi.symm)
  refine ⟨((n⁻¹ : ℝ) : ℂ) • vecMulVec x (star x), n⁻¹, inv_pos.mpr hn0, ⟨?_, ?_⟩, ?_⟩
  · refine (posSemidef_vecMulVec_self_star x).smul ?_
    exact_mod_cast (inv_pos.mpr hn0).le
  · rw [trace_smul, trace_vecMulVec, dotProduct_comm, he, smul_eq_mul, ← Complex.ofReal_mul,
      inv_mul_cancel₀ hn0.ne', Complex.ofReal_one]
  · rw [leitura, Matrix.smul_mul, trace_smul, vecMulVec_mul, trace_vecMulVec, dotProduct_comm,
      ← dotProduct_mulVec, smul_eq_mul, Complex.re_ofReal_mul]

/-- ★★★★ O CRITÉRIO EXATO: `F_eff > 0` em TODO estado se, e só se, `(3/κ²)·1 − O` é positivo
    definido. -/
theorem o_criterio_de_ricci {κ : ℝ} (hκ : 0 < κ) {O : Matrix ι ι ℂ} (hO : O.IsHermitian) :
    (∀ ρ, Estado ρ → 0 < fEff κ O ρ) ↔
      (((3 / κ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O).PosDef := by
  constructor
  · intro h
    have hH : (((3 / κ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O).IsHermitian := by
      refine IsHermitian.sub ?_ hO
      rw [IsHermitian, conjTranspose_smul, conjTranspose_one, Complex.star_def,
        Complex.conj_ofReal]
    refine PosDef.of_dotProduct_mulVec_pos hH fun x hx => ?_
    obtain ⟨ρ, c, hc, hρ, hl⟩ := o_estado_puro hx (((3 / κ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O)
    have h1 := h ρ hρ
    rw [fEff_como_leitura hκ O hρ, hl] at h1
    have h2 : 0 < (star x ⬝ᵥ ((((3 / κ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O) *ᵥ x)).re := by
      by_contra hn
      have := mul_nonpos_of_nonneg_of_nonpos hc.le (not_lt.mp hn)
      linarith
    exact Complex.lt_def.mpr ⟨h2, (hH.im_star_dotProduct_mulVec_self x).symm⟩
  · intro h ρ hρ
    rw [fEff_como_leitura hκ O hρ]
    exact mul_pos (by norm_num) (a_leitura_do_fiel h hρ.1 (estado_nao_e_nulo hρ))

/-- ★★★★ O CORTE É A NORMA: com `O ≥ 0`, `F_eff > 0` em todo estado se, e só se,
    `‖O‖ < 3/κ²`. -/
theorem o_corte_e_a_norma [Nonempty ι] {κ : ℝ} (hκ : 0 < κ) {O : Matrix ι ι ℂ}
    (hO : O.PosSemidef) :
    (∀ ρ, Estado ρ → 0 < fEff κ O ρ) ↔ ‖O‖ < 3 / κ ^ 2 := by
  have h0 : 0 ≤ O := nonneg_iff_posSemidef.mpr hO
  constructor
  · intro h
    have hs := CStarAlgebra.norm_mem_spectrum_of_nonneg (a := O) h0
    rw [spectrum.mem_iff, isUnit_iff_isUnit_det, isUnit_iff_ne_zero, not_not,
      ← exists_mulVec_eq_zero_iff] at hs
    obtain ⟨x, hx, hxO⟩ := hs
    have hOx : O *ᵥ x = ((‖O‖ : ℝ) : ℂ) • x := by
      have e : (algebraMap ℝ (Matrix ι ι ℂ)) ‖O‖ = ((‖O‖ : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) := by
        rw [Algebra.algebraMap_eq_smul_one]
        ext i j
        simp
      rw [sub_mulVec, sub_eq_zero] at hxO
      rw [← hxO, e, smul_mulVec, one_mulVec]
    have hM := ((o_criterio_de_ricci hκ hO.isHermitian).mp h).dotProduct_mulVec_pos hx
    rw [sub_mulVec, smul_mulVec, one_mulVec, hOx, ← sub_smul, dotProduct_smul, smul_eq_mul,
      ← Complex.ofReal_sub] at hM
    have h1 := (Complex.lt_def.mp hM).1
    rw [Complex.re_ofReal_mul, Complex.zero_re] at h1
    have h2 : 0 < (star x ⬝ᵥ x).re := (Complex.lt_def.mp (dotProduct_star_self_pos_iff.mpr hx)).1
    linarith [pos_of_mul_pos_left h1 h2.le]
  · intro h ρ hρ
    have h1 : O ≤ algebraMap ℝ _ ‖O‖ := IsSelfAdjoint.le_algebraMap_norm_self hO.isHermitian
    have e : (algebraMap ℝ (Matrix ι ι ℂ)) ‖O‖
        = (((Real.sqrt ‖O‖) ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) := by
      rw [Algebra.algebraMap_eq_smul_one, Real.sq_sqrt (norm_nonneg O)]
      ext i j
      simp
    rw [e] at h1
    have h2 := o_corte_da_o_piso_de_ricci hκ (Λ := Real.sqrt ‖O‖)
      (by rwa [Real.sq_sqrt (norm_nonneg O)]) (Matrix.le_iff.mp h1) hρ
    exact h2.1.trans_le h2.2

/-- ★★ A leitura não passa da norma vezes o traço: para `O` hermitiano e `ρ ≥ 0`,
    `⟨O⟩_ρ ≤ ‖O‖·tr ρ`. -/
theorem a_leitura_pela_norma {O ρ : Matrix ι ι ℂ} (hO : O.IsHermitian) (hρ : ρ.PosSemidef) :
    leitura O ρ ≤ ‖O‖ * (trace ρ).re := by
  have h1 : O ≤ algebraMap ℝ _ ‖O‖ := IsSelfAdjoint.le_algebraMap_norm_self hO
  have e : (algebraMap ℝ (Matrix ι ι ℂ)) ‖O‖ = ((‖O‖ : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) := by
    rw [Algebra.algebraMap_eq_smul_one]
    ext i j
    simp
  rw [e] at h1
  have h2 := a_leitura_do_positivo (Matrix.le_iff.mp h1) hρ
  rw [a_leitura_da_diferenca] at h2
  have h3 : leitura (((‖O‖ : ℝ) : ℂ) • (1 : Matrix ι ι ℂ)) ρ = ‖O‖ * (trace ρ).re := by
    simp [leitura, trace_smul]
  rw [h3] at h2
  exact sub_nonneg.mp h2

/-- ★★★ PAREDE: a dimensão finita não dá o corte. Em H4 há um `O ≥ 0` limitado para o qual o
    coeficiente é negativo em todo estado: `‖O‖ < 3/κ²` entra como hipótese física. -/
theorem H4_nao_da_o_corte {κ : ℝ} (hκ : 0 < κ) :
    ∃ O : Matrix (Bool × Bool) (Bool × Bool) ℂ, O.PosSemidef ∧
      ∀ ρ, Estado ρ → fEff κ O ρ = -(1 / (2 * κ ^ 2)) ∧ fEff κ O ρ < 0 := by
  refine ⟨((6 / κ ^ 2 : ℝ) : ℂ) • 1, PosSemidef.one.smul ?_, fun ρ hρ => ?_⟩
  · exact_mod_cast (by positivity : (0 : ℝ) ≤ 6 / κ ^ 2)
  · have h : fEff κ (((6 / κ ^ 2 : ℝ) : ℂ) • 1) ρ = -(1 / (2 * κ ^ 2)) := by
      rw [fEff, a_leitura_do_escalar _ hρ]
      field_simp
      norm_num
    refine ⟨h, ?_⟩
    rw [h]
    exact neg_neg_of_pos (by positivity)

/-! ## 3. A constante de Newton efetiva -/

/-- `G_eff = G/(1 − κ²⟨O⟩/3)`. -/
noncomputable def gEff (G κ : ℝ) (O ρ : Matrix ι ι ℂ) : ℝ := G / (1 - κ ^ 2 * leitura O ρ / 3)

/-- ★★★ Dentro do corte (`0 ≤ O ≤ Λ²·1`, `Λ² < 3/κ²`, `G > 0`), em todo estado,
    `G ≤ G_eff ≤ G/(1 − κ²Λ²/3)` e `F_eff = (1/2κ²)·(G/G_eff)`: `G_eff` é positivo e limitado. -/
theorem o_newton_efetivo {G κ Λ : ℝ} (hG : 0 < G) (hκ : 0 < κ) (hΛ : Λ ^ 2 < 3 / κ ^ 2)
    {O ρ : Matrix ι ι ℂ} (h0 : O.PosSemidef)
    (hO : (((Λ ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) - O).PosSemidef) (hρ : Estado ρ) :
    G ≤ gEff G κ O ρ ∧ gEff G κ O ρ ≤ G / (1 - κ ^ 2 * Λ ^ 2 / 3) ∧
      fEff κ O ρ = 1 / (2 * κ ^ 2) * (G / gEff G κ O ρ) := by
  have h1 := a_leitura_do_positivo hO hρ.1
  rw [a_leitura_da_diferenca, a_leitura_do_escalar _ hρ] at h1
  have h2 := a_leitura_do_positivo h0 hρ.1
  have hk : 0 < κ ^ 2 := by positivity
  have h3 : κ ^ 2 * Λ ^ 2 < 3 := by
    rw [lt_div_iff₀ hk] at hΛ
    linarith
  have h4 : κ ^ 2 * leitura O ρ ≤ κ ^ 2 * Λ ^ 2 := mul_le_mul_of_nonneg_left (by linarith) hk.le
  have h5 : 0 ≤ κ ^ 2 * leitura O ρ := mul_nonneg hk.le h2
  have hd : 0 < 1 - κ ^ 2 * leitura O ρ / 3 := by linarith
  have hd' : 0 < 1 - κ ^ 2 * Λ ^ 2 / 3 := by linarith
  refine ⟨?_, ?_, ?_⟩
  · rw [gEff, le_div_iff₀ hd]
    nlinarith
  · exact div_le_div_of_nonneg_left hG.le hd' (by linarith)
  · rw [gEff, fEff, div_div_cancel₀ hG.ne']
    field_simp
    ring

/-! ## 4. A densidade é lisa em todos os campos de uma vez -/

/-- Os campos num ponto: curvatura escalar `R`, razão modular `w`, estado `ρ`, derivada do
    campo `D` e operador modular `L`. -/
abbrev Campos (ι : Type*) [Fintype ι] [DecidableEq ι] : Type _ :=
  ℝ × ℝ × Matrix ι ι ℂ × Matrix ι ι ℂ × Matrix ι ι ℂ

/-- A densidade montada com as peças da Lagrangiana em H4:
    `F_eff(ρ)·R + c₀·Re tr(DᴴD) + c₁·betatgl·⟨K⟩_ρ + c₂·betatgl·φ(w) + c₃·⟨𝒢(L)⟩_ρ`.
    Os coeficientes e os sinais ficam livres, porque a lisura não depende deles. -/
noncomputable def lagrangiana (κ betatgl : ℝ) (c : Fin 4 → ℝ) (O K : Matrix ι ι ℂ)
    (p : Campos ι) : ℝ :=
  fEff κ O p.2.2.1 * p.1 + c 0 * leitura p.2.2.2.1 (p.2.2.2.1)ᴴ
    + c 1 * betatgl * leitura K p.2.2.1 + c 2 * betatgl * phi betatgl p.2.1
    + c 3 * leitura (radicalizacao betatgl p.2.2.2.2) p.2.2.1

/-- `M ↦ Re tr M`, linear contínuo real. -/
noncomputable def reTr : Matrix ι ι ℂ →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap
    { toFun := fun M => (trace M).re
      map_add' := fun A B => by simp [trace_add]
      map_smul' := fun r A => by simp [trace_smul] }

theorem reTr_apply (M : Matrix ι ι ℂ) : reTr M = (trace M).re := rfl

/-- A leitura é lisa no operador e no estado juntos. -/
theorem a_leitura_e_lisa {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {A B : E → Matrix ι ι ℂ} {n : WithTop ℕ∞} (hA : ContDiff ℝ n A) (hB : ContDiff ℝ n B) :
    ContDiff ℝ n fun e => leitura (A e) (B e) :=
  (reTr (ι := ι)).contDiff.comp (hB.mul hA)

/-- ★★★★ A LAGRANGIANA EM H4 É REAL-ANALÍTICA em todos os campos juntos, para todo
    `betatgl > 0`, todo operador `O` e `K` e todos os coeficientes. -/
theorem a_lagrangiana_e_lisa (κ : ℝ) {betatgl : ℝ} (hb : 0 < betatgl) (c : Fin 4 → ℝ)
    (O K : Matrix ι ι ℂ) : ContDiff ℝ ω (lagrangiana κ betatgl c O K) := by
  have hR : ContDiff ℝ ω fun p : Campos ι => p.1 := contDiff_fst
  have hw : ContDiff ℝ ω fun p : Campos ι => p.2.1 := contDiff_fst.comp contDiff_snd
  have hρ : ContDiff ℝ ω fun p : Campos ι => p.2.2.1 :=
    contDiff_fst.comp (contDiff_snd.comp contDiff_snd)
  have hD : ContDiff ℝ ω fun p : Campos ι => p.2.2.2.1 :=
    contDiff_fst.comp (contDiff_snd.comp (contDiff_snd.comp contDiff_snd))
  have hL : ContDiff ℝ ω fun p : Campos ι => p.2.2.2.2 :=
    contDiff_snd.comp (contDiff_snd.comp (contDiff_snd.comp contDiff_snd))
  have hF : ContDiff ℝ ω fun p : Campos ι => fEff κ O p.2.2.1 :=
    contDiff_const.sub (contDiff_const.mul (a_leitura_e_lisa contDiff_const hρ))
  have hT : ContDiff ℝ ω fun p : Campos ι => leitura p.2.2.2.1 (p.2.2.2.1)ᴴ :=
    a_leitura_e_lisa hD ((adjL (ι := ι)).contDiff.comp hD)
  have hK : ContDiff ℝ ω fun p : Campos ι => leitura K p.2.2.1 :=
    a_leitura_e_lisa contDiff_const hρ
  have hφ : ContDiff ℝ ω fun p : Campos ι => phi betatgl p.2.1 :=
    (o_termo_modular_e_liso hb).comp hw
  have hG : ContDiff ℝ ω fun p : Campos ι => leitura (radicalizacao betatgl p.2.2.2.2) p.2.2.1 :=
    a_leitura_e_lisa ((a_radicalizacao_e_lisa hb).comp hL) hρ
  exact ((((hF.mul hR).add (contDiff_const.mul hT)).add (contDiff_const.mul hK)).add
    (contDiff_const.mul hφ)).add (contDiff_const.mul hG)

/-- ★★★ Ao longo de campos `C^n` num espaço normado real a densidade é `C^n`: nenhuma derivada
    se perde nas pontas. -/
theorem ao_longo_dos_campos {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (κ : ℝ) {betatgl : ℝ} (hb : 0 < betatgl) (c : Fin 4 → ℝ) (O K : Matrix ι ι ℂ)
    {n : WithTop ℕ∞} {q : E → Campos ι} (hq : ContDiff ℝ n q) :
    ContDiff ℝ n fun x => lagrangiana κ betatgl c O K (q x) :=
  ((a_lagrangiana_e_lisa κ hb c O K).of_le le_top).comp hq

/-- ★★★ EM `w = −1`, para `betatgl > 0`, a densidade é a mesma com `c 2 = 0`, e a sua derivada
    em `w` é zero. -/
theorem em_de_sitter_o_termo_modular_se_cala (κ : ℝ) {betatgl : ℝ} (hb : 0 < betatgl)
    (c : Fin 4 → ℝ) (O K : Matrix ι ι ℂ) (R : ℝ) (ρ D L : Matrix ι ι ℂ) :
    lagrangiana κ betatgl c O K (R, -1, ρ, D, L)
        = lagrangiana κ betatgl (Function.update c 2 0) O K (R, -1, ρ, D, L) ∧
      HasDerivAt (fun w : ℝ => lagrangiana κ betatgl c O K (R, w, ρ, D, L)) 0 (-1) := by
  obtain ⟨h0, h1, -⟩ := em_de_sitter hb
  constructor
  · simp [lagrangiana, h0, Function.update]
  · have hd := (((o_termo_modular_e_liso hb).differentiable (by simp)) (-1)).hasDerivAt
    rw [h1] at hd
    have h2 := ((hd.const_mul (c 2 * betatgl)).const_add
      (fEff κ O ρ * R + c 0 * leitura D Dᴴ + c 1 * betatgl * leitura K ρ)).add_const
      (c 3 * leitura (radicalizacao betatgl L) ρ)
    simpa [lagrangiana] using h2

/-- A mesma densidade com o módulo cru `|1 + w|` no lugar de `φ`. -/
noncomputable def lagrangianaCrua (κ betatgl : ℝ) (c : Fin 4 → ℝ) (O K : Matrix ι ι ℂ)
    (p : Campos ι) : ℝ :=
  fEff κ O p.2.2.1 * p.1 + c 0 * leitura p.2.2.2.1 (p.2.2.2.1)ᴴ
    + c 1 * betatgl * leitura K p.2.2.1 + c 2 * betatgl * |1 + p.2.1|
    + c 3 * leitura (radicalizacao betatgl p.2.2.2.2) p.2.2.1

/-- ★★★ PAREDE: com o módulo cru a densidade não tem derivada em `w` em de Sitter, sempre que o
    termo modular está presente. -/
theorem crua_ha_ponta_em_de_sitter (κ : ℝ) {betatgl : ℝ} (hb : 0 < betatgl) {c : Fin 4 → ℝ}
    (hc : c 2 ≠ 0) (O K : Matrix ι ι ℂ) (R : ℝ) (ρ D L : Matrix ι ι ℂ) :
    ¬ DifferentiableAt ℝ (fun w : ℝ => lagrangianaCrua κ betatgl c O K (R, w, ρ, D, L)) (-1) := by
  intro h
  refine o_modulo_nao_deriva_em_de_sitter ?_
  have h1 := (h.sub_const (fEff κ O ρ * R + c 0 * leitura D Dᴴ + c 1 * betatgl * leitura K ρ
    + c 3 * leitura (radicalizacao betatgl L) ρ)).const_mul (c 2 * betatgl)⁻¹
  refine h1.congr_of_eventuallyEq (Eventually.of_forall fun w => ?_)
  have hn : c 2 * betatgl ≠ 0 := mul_ne_zero hc hb.ne'
  simp only [lagrangianaCrua]
  field_simp
  ring

/-- ★★★★ A SÍNTESE EM H4: com `betatgl > 0` e o corte `‖O‖ < 3/κ²`, a densidade é
    real-analítica em todos os campos, o coeficiente de Ricci é positivo em todo estado e o
    termo modular se cala em de Sitter. -/
theorem a_lagrangiana_lisa_em_H4 {κ betatgl : ℝ} (hκ : 0 < κ) (hb : 0 < betatgl)
    (c : Fin 4 → ℝ) {O : Matrix (Bool × Bool) (Bool × Bool) ℂ}
    (K : Matrix (Bool × Bool) (Bool × Bool) ℂ) (hO : O.PosSemidef) (hc : ‖O‖ < 3 / κ ^ 2) :
    ContDiff ℝ ω (lagrangiana κ betatgl c O K) ∧ (∀ ρ, Estado ρ → 0 < fEff κ O ρ) ∧
      ∀ R ρ D L, HasDerivAt
        (fun w : ℝ => lagrangiana κ betatgl c O K (R, w, ρ, D, L)) 0 (-1) :=
  ⟨a_lagrangiana_e_lisa κ hb c O K, (o_corte_e_a_norma hκ hO).mpr hc,
    fun R ρ D L => (em_de_sitter_o_termo_modular_se_cala κ hb c O K R ρ D L).2⟩

end TGLExt.ALagrangianaLisaEmH4
