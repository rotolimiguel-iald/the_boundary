import Mathlib.Analysis.CStarAlgebra.Matrix
import Mathlib.Analysis.Calculus.InverseFunctionTheorem.ContDiff
import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Isometric
import Mathlib.Analysis.SpecialFunctions.ContinuousFunctionalCalculus.Rpow.Order
import TGLExt.OAtratorSemEsconderijo
import TGLExt.ASuavizacaoPeloPiso

/-!
# A raiz quarta de `LᴴL + betatgl²·1` é real-analítica

`𝒢(L) = (LᴴL + betatgl²·1)^{1/4}`, a radicalização com piso, em matrizes de qualquer dimensão
finita, para todo real `betatgl > 0`. A raiz quadrada de matrizes é lisa nos positivos definidos
porque a derivada do quadrado, `X ↦ PX + XP`, é invertível ali (função inversa); o piso garante
que `𝒢` nunca sai dos positivos definidos.

* ★★★ `a_raiz_da_familia_e_lisa`: a raiz de uma família `C^n` de positivos definidos é `C^n`, também
  para `n = ω`.
* ★★★★ `a_radicalizacao_e_lisa`: `𝒢` é real-analítica em `L`; `a_quarta_potencia`: `𝒢⁴ = LᴴL +
  betatgl²·1`; ★★★ `o_piso_da_radicalizacao`: `𝒢 ≥ √betatgl·1`.
* ★★★★ `no_zero_modular`: `𝒢(0) = √betatgl·1`; ★★★ `a_primeira_derivada_no_zero_e_nula` (Fréchet);
  ★★★★ `a_segunda_derivada_no_zero`: em toda direção, `½·betatgl^{−3/2}·XᴴX`.
* `na_diagonal_e_o_radical_escalar`; ★★★★ `em_H4`: tudo junto nas matrizes do par de bits.

PAREDE ★★★ `sem_piso_ha_bico`: com `betatgl = 0` a mesma `𝒢` não tem derivada em `L = 0`.

`AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ARaizQuartaLisa

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo TGLExt.ASuavizacaoPeloPiso
open scoped ComplexOrder MatrixOrder Matrix.Norms.L2Operator ContDiff

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- As matrizes com a norma de operador são uma C⋆-álgebra. -/
noncomputable local instance matrizesCEstrela : CStarAlgebra (Matrix ι ι ℂ) where

/-! ## 1. O quadrado tem derivada invertível nos positivos definidos -/

/-- `X ↦ P X + X P`, linear contínuo real. -/
noncomputable def sylvester (P : Matrix ι ι ℂ) : Matrix ι ι ℂ →L[ℝ] Matrix ι ι ℂ :=
  ContinuousLinearMap.mul ℝ (Matrix ι ι ℂ) P + (ContinuousLinearMap.mul ℝ (Matrix ι ι ℂ)).flip P

theorem sylvester_apply (P X : Matrix ι ι ℂ) : sylvester P X = P * X + X * P := rfl

/-- ★★ Com `P` positivo definido, `P X + X P = 0` obriga `X = 0`. -/
theorem sylvester_injetivo {P : Matrix ι ι ℂ} (hP : P.PosDef) :
    Function.Injective (sylvester P) := by
  rw [injective_iff_map_eq_zero]
  intro X h
  rw [sylvester_apply] at h
  have h1 : trace (Xᴴ * P * X) + trace (X * P * Xᴴ) = 0 := by
    have h2 : trace (Xᴴ * (P * X + X * P)) = 0 := by rw [h, Matrix.mul_zero, Matrix.trace_zero]
    rw [Matrix.mul_add, Matrix.trace_add, ← Matrix.mul_assoc] at h2
    rw [Matrix.trace_mul_comm (X * P), ← h2]
  have a1 : 0 ≤ trace (Xᴴ * P * X) := (hP.posSemidef.conjTranspose_mul_mul_same X).trace_nonneg
  have a2 : 0 ≤ trace (X * P * Xᴴ) := (hP.posSemidef.mul_mul_conjTranspose_same X).trace_nonneg
  exact o_estado_fiel_nao_ve_um_quadrado_nulo hP ((add_eq_zero_iff_of_nonneg a1 a2).mp h1).2

/-- A derivada do quadrado em `P`, como equivalência linear contínua. -/
noncomputable def sylvesterEquiv {P : Matrix ι ι ℂ} (hP : P.PosDef) :
    Matrix ι ι ℂ ≃L[ℝ] Matrix ι ι ℂ :=
  (LinearEquiv.ofInjectiveEndo (sylvester P).toLinearMap (sylvester_injetivo hP)).toContinuousLinearEquiv

theorem sylvesterEquiv_coe {P : Matrix ι ι ℂ} (hP : P.PosDef) :
    (sylvesterEquiv hP : Matrix ι ι ℂ →L[ℝ] Matrix ι ι ℂ) = sylvester P := by
  ext X
  rfl

theorem o_quadrado_e_liso (n : WithTop ℕ∞) :
    ContDiff ℝ n (fun X : Matrix ι ι ℂ => X * X) := contDiff_id.mul contDiff_id

theorem a_derivada_do_quadrado (P : Matrix ι ι ℂ) :
    HasFDerivAt (fun X : Matrix ι ι ℂ => X * X) (sylvester P) P := by
  have h := (hasFDerivAt_id (𝕜 := ℝ) P).mul' (hasFDerivAt_id P)
  refine h.congr_fderiv ?_
  ext1 X
  simp [sylvester_apply]

/-! ## 2. A raiz de uma família positiva definida lisa é lisa -/

theorem a_raiz_e_fiel {A : Matrix ι ι ℂ} (hA : A.PosDef) : (CFC.sqrt A).PosDef := by
  have h0 : 0 ≤ A := nonneg_iff_posSemidef.mpr hA.posSemidef
  have h1 : (CFC.sqrt A).PosSemidef := nonneg_iff_posSemidef.mp (CFC.sqrt_nonneg A)
  have hu : IsUnit (CFC.sqrt A) := (CFC.isUnit_sqrt_iff A h0).mpr hA.isUnit
  exact h1.posDef_iff_isUnit.mpr hu

/-- ★★★ A RAIZ É LISA NOS POSITIVOS DEFINIDOS: se `G` é `C^n` em `x₀` e `G x` é positivo definido
    perto de `x₀`, então `x ↦ √(G x)` é `C^n` em `x₀` (também para `n = ω`, analítica). -/
theorem a_raiz_da_familia_e_lisa {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    {n : WithTop ℕ∞} (hn : n ≠ 0) (G : E → Matrix ι ι ℂ) (x₀ : E) (hG : ContDiffAt ℝ n G x₀)
    (hP : ∀ᶠ x in 𝓝 x₀, (G x).PosDef) : ContDiffAt ℝ n (fun x => CFC.sqrt (G x)) x₀ := by
  have hP0 : (G x₀).PosDef := hP.self_of_nhds
  set P := CFC.sqrt (G x₀) with hPdef
  have hPpos : P.PosDef := a_raiz_e_fiel hP0
  have hsq : ∀ {A : Matrix ι ι ℂ}, A.PosDef → CFC.sqrt A * CFC.sqrt A = A := fun hA =>
    CFC.sqrt_mul_sqrt_self _ (nonneg_iff_posSemidef.mpr hA.posSemidef)
  have hq : ContDiffAt ℝ n (fun X : Matrix ι ι ℂ => X * X) P := (o_quadrado_e_liso n).contDiffAt
  have hq' : HasFDerivAt (fun X : Matrix ι ι ℂ => X * X)
      (sylvesterEquiv hPpos : Matrix ι ι ℂ →L[ℝ] Matrix ι ι ℂ) P := by
    rw [sylvesterEquiv_coe]
    exact a_derivada_do_quadrado P
  have hinv := hq.to_localInverse hq' hn
  have hleft : ∀ᶠ X in 𝓝 P, hq.localInverse hq' hn (X * X) = X :=
    (hq.hasStrictFDerivAt' hq' hn).eventually_left_inverse
  have hcont : Tendsto (fun x => CFC.sqrt (G x)) (𝓝 x₀) (𝓝 P) := by
    have h1 : ContinuousWithinAt CFC.sqrt {A : Matrix ι ι ℂ | 0 ≤ A} (G x₀) :=
      CFC.continuousOn_sqrt (G x₀) (nonneg_iff_posSemidef.mpr hP0.posSemidef)
    refine h1.tendsto.comp (tendsto_nhdsWithin_iff.mpr ⟨hG.continuousAt.tendsto, ?_⟩)
    filter_upwards [hP] with x hx
    exact nonneg_iff_posSemidef.mpr hx.posSemidef
  have hev : (fun x => CFC.sqrt (G x)) =ᶠ[𝓝 x₀] fun x => hq.localInverse hq' hn (G x) := by
    filter_upwards [hcont.eventually hleft, hP] with x hx hPx
    rw [hsq hPx] at hx
    exact hx.symm
  refine ContDiffAt.congr_of_eventuallyEq ?_ hev
  have hinv' : ContDiffAt ℝ n (hq.localInverse hq' hn) (G x₀) := by
    rw [← hsq hP0]
    exact hinv
  exact hinv'.comp x₀ hG

/-! ## 3. A raiz quarta com o piso -/

/-- `LᴴL + betatgl²·1`. -/
noncomputable def comPiso (betatgl : ℝ) (L : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  Lᴴ * L + ((betatgl ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ)

theorem comPiso_posDef {betatgl : ℝ} (hb : 0 < betatgl) (L : Matrix ι ι ℂ) :
    (comPiso betatgl L).PosDef := by
  refine Matrix.PosDef.posSemidef_add (Matrix.posSemidef_conjTranspose_mul_self L)
    (Matrix.PosDef.one.smul ?_)
  exact_mod_cast (by positivity : 0 < betatgl ^ 2)

/-- O adjunto como mapa linear real contínuo. -/
noncomputable def adjL : Matrix ι ι ℂ →L[ℝ] Matrix ι ι ℂ :=
  LinearMap.toContinuousLinearMap
    { toFun := conjTranspose
      map_add' := conjTranspose_add
      map_smul' := fun c X => by
        ext i j
        simp }

theorem comPiso_liso (betatgl : ℝ) (n : WithTop ℕ∞) :
    ContDiff ℝ n (comPiso (ι := ι) betatgl) := by
  have h : ContDiff ℝ n fun L : Matrix ι ι ℂ => adjL L * L :=
    (adjL (ι := ι)).contDiff.mul contDiff_id
  exact h.add contDiff_const

/-- `𝒢(L) = (LᴴL + betatgl²·1)^{1/4}`, a raiz da raiz. -/
noncomputable def radicalizacao (betatgl : ℝ) (L : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  CFC.sqrt (CFC.sqrt (comPiso betatgl L))

theorem a_radicalizacao_e_fiel {betatgl : ℝ} (hb : 0 < betatgl) (L : Matrix ι ι ℂ) :
    (radicalizacao betatgl L).PosDef := a_raiz_e_fiel (a_raiz_e_fiel (comPiso_posDef hb L))

/-- ★★★ É a raiz quarta: `𝒢(L)⁴ = LᴴL + betatgl²·1`. -/
theorem a_quarta_potencia {betatgl : ℝ} (hb : 0 < betatgl) (L : Matrix ι ι ℂ) :
    radicalizacao betatgl L ^ 4 = Lᴴ * L + ((betatgl ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) := by
  have h1 := CFC.sqrt_mul_sqrt_self (CFC.sqrt (comPiso betatgl L)) (CFC.sqrt_nonneg _)
  have h2 := CFC.sqrt_mul_sqrt_self (comPiso betatgl L)
    (nonneg_iff_posSemidef.mpr (comPiso_posDef hb L).posSemidef)
  calc radicalizacao betatgl L ^ 4
      = (radicalizacao betatgl L * radicalizacao betatgl L)
        * (radicalizacao betatgl L * radicalizacao betatgl L) := by
        rw [show 4 = 2 + 2 from rfl, pow_add, pow_two]
    _ = comPiso betatgl L := by unfold radicalizacao; rw [h1, h2]

/-- ★★★★ A RADICALIZAÇÃO É LISA: `𝒢` é `C^∞` (e analítica real) em TODO o espaço das matrizes. -/
theorem a_radicalizacao_e_lisa {betatgl : ℝ} (hb : 0 < betatgl) :
    ContDiff ℝ ω (radicalizacao (ι := ι) betatgl) := by
  rw [contDiff_iff_contDiffAt]
  intro L
  have hω : (ω : WithTop ℕ∞) ≠ 0 := by simp
  refine a_raiz_da_familia_e_lisa hω _ L ?_
    (Eventually.of_forall fun X => a_raiz_e_fiel (comPiso_posDef hb X))
  exact a_raiz_da_familia_e_lisa hω _ L (comPiso_liso betatgl ω).contDiffAt
    (Eventually.of_forall fun X => comPiso_posDef hb X)

/-- A raiz de um escalar não negativo. -/
theorem a_raiz_do_escalar {c : ℝ} (hc : 0 ≤ c) :
    CFC.sqrt (((c : ℝ) : ℂ) • (1 : Matrix ι ι ℂ)) = ((Real.sqrt c : ℝ) : ℂ) • 1 := by
  refine CFC.sqrt_unique ?_ ?_
  · rw [Matrix.smul_mul, Matrix.one_mul, smul_smul, ← Complex.ofReal_mul, Real.mul_self_sqrt hc]
  · refine nonneg_iff_posSemidef.mpr (Matrix.PosSemidef.one.smul ?_)
    exact_mod_cast Real.sqrt_nonneg c

/-- ★★★★ NO ZERO MODULAR: `𝒢(0) = √betatgl·1`. -/
theorem no_zero_modular {betatgl : ℝ} (hb : 0 < betatgl) :
    radicalizacao betatgl (0 : Matrix ι ι ℂ) = ((Real.sqrt betatgl : ℝ) : ℂ) • 1 := by
  unfold radicalizacao comPiso
  rw [Matrix.mul_zero, zero_add, a_raiz_do_escalar (sq_nonneg _), Real.sqrt_sq hb.le,
    a_raiz_do_escalar hb.le]

/-- ★★★ O PISO: `𝒢(L) ≥ √betatgl·1` em todo `L`. -/
theorem o_piso_da_radicalizacao {betatgl : ℝ} (hb : 0 < betatgl) (L : Matrix ι ι ℂ) :
    (radicalizacao betatgl L - ((Real.sqrt betatgl : ℝ) : ℂ) • 1).PosSemidef := by
  rw [← Matrix.le_iff, ← no_zero_modular hb]
  have h : comPiso betatgl (0 : Matrix ι ι ℂ) ≤ comPiso betatgl L := by
    rw [Matrix.le_iff]
    have : comPiso betatgl L - comPiso betatgl (0 : Matrix ι ι ℂ) = Lᴴ * L := by
      unfold comPiso
      rw [Matrix.mul_zero, zero_add, add_sub_cancel_right]
    rw [this]
    exact Matrix.posSemidef_conjTranspose_mul_self L
  exact CFC.sqrt_le_sqrt _ _ (CFC.sqrt_le_sqrt _ _ h)

/-- Matriz igual à oposta é nula. -/
theorem igual_ao_oposto {A : Matrix ι ι ℂ} (h : A = -A) : A = 0 := by
  ext i j
  have h1 := congrFun (congrFun h i) j
  exact self_eq_neg.mp h1

/-- A radicalização não vê o sinal de `L`. -/
theorem a_radicalizacao_e_par (betatgl : ℝ) (L : Matrix ι ι ℂ) :
    radicalizacao betatgl (-L) = radicalizacao betatgl L := by
  unfold radicalizacao comPiso
  rw [conjTranspose_neg, neg_mul_neg]

/-- ★★★ A PRIMEIRA DERIVADA NO ZERO É NULA (derivada de Fréchet). -/
theorem a_primeira_derivada_no_zero_e_nula {betatgl : ℝ} (hb : 0 < betatgl) :
    HasFDerivAt (radicalizacao (ι := ι) betatgl)
      (0 : Matrix ι ι ℂ →L[ℝ] Matrix ι ι ℂ) 0 := by
  have hd : HasFDerivAt (radicalizacao (ι := ι) betatgl)
      (fderiv ℝ (radicalizacao betatgl) 0) 0 :=
    ((a_radicalizacao_e_lisa hb).differentiable (by simp)).differentiableAt.hasFDerivAt
  have hd' : HasFDerivAt (radicalizacao (ι := ι) betatgl)
      (fderiv ℝ (radicalizacao betatgl) 0) (-(0 : Matrix ι ι ℂ)) := by rwa [neg_zero]
  have h1 := hd'.comp (0 : Matrix ι ι ℂ) (hasFDerivAt_id (𝕜 := ℝ) (0 : Matrix ι ι ℂ)).neg
  have h2 : (radicalizacao (ι := ι) betatgl) ∘ (-id) = radicalizacao betatgl := by
    funext L
    exact a_radicalizacao_e_par betatgl L
  have h3 := (h2 ▸ h1).unique hd
  have h4 : fderiv ℝ (radicalizacao (ι := ι) betatgl) 0 = 0 := by
    ext1 X
    have h5 := congrArg (fun D : Matrix ι ι ℂ →L[ℝ] Matrix ι ι ℂ => D X) h3
    simp only [ContinuousLinearMap.comp_neg, ContinuousLinearMap.comp_id,
      _root_.neg_apply] at h5
    exact igual_ao_oposto h5.symm
  rwa [h4] at hd

/-! ## 4. A segunda derivada no zero -/

/-- A segunda derivada do quadrado onde a primeira se anula e o valor é escalar. -/
theorem a_segunda_do_quadrado (S : ℝ → Matrix ι ι ℂ) (hS : ContDiff ℝ 2 S) (c : ℝ)
    (h0 : S 0 = ((c : ℝ) : ℂ) • 1) (h1 : deriv S 0 = 0) :
    deriv (fun s => S s * S s) 0 = 0 ∧
      deriv (deriv fun s => S s * S s) 0 = (2 * c) • deriv (deriv S) 0 := by
  have hd : ∀ s, HasDerivAt S (deriv S s) s := fun s =>
    ((hS.differentiable (by norm_num)) s).hasDerivAt
  have hS1 : ContDiff ℝ 1 (deriv S) := hS.deriv' (n := 1)
  have hdd : HasDerivAt (deriv S) (deriv (deriv S) 0) 0 :=
    ((hS1.differentiable (by norm_num)) 0).hasDerivAt
  have e : deriv (fun s => S s * S s) = fun s => deriv S s * S s + S s * deriv S s :=
    funext fun s => ((hd s).mul (hd s)).deriv
  refine ⟨by rw [e]; simp [h1], ?_⟩
  have e2 : HasDerivAt (fun s => deriv S s * S s + S s * deriv S s) _ 0 :=
    (hdd.mul (hd 0)).add ((hd 0).mul hdd)
  rw [e, e2.deriv, h1, h0]
  simp only [Matrix.mul_zero, add_zero, zero_add, Matrix.mul_smul,
    Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul]
  ext i j
  simp
  ring

/-- ★★★★ A SEGUNDA DERIVADA NO ZERO, em toda direção `X`:
    `d²/ds² 𝒢(s·X) |₀ = ½·betatgl^{−3/2}·XᴴX`. -/
theorem a_segunda_derivada_no_zero {betatgl : ℝ} (hb : 0 < betatgl) (X : Matrix ι ι ℂ) :
    deriv (deriv fun s : ℝ => radicalizacao betatgl (((s : ℝ) : ℂ) • X)) 0
      = (1 / 2 * betatgl ^ (-(3 / 2) : ℝ)) • (Xᴴ * X) := by
  have hlin : ∀ n : WithTop ℕ∞, ContDiff ℝ n (fun s : ℝ => ((s : ℝ) : ℂ) • X) := fun n => by
    have h : (fun s : ℝ => ((s : ℝ) : ℂ) • X) = fun s : ℝ => s • X := by
      funext s; ext i j; simp
    rw [h]
    exact contDiff_id.smul contDiff_const
  have hω : (ω : WithTop ℕ∞) ≠ 0 := by simp
  have hle : (2 : WithTop ℕ∞) ≤ ω := le_top
  -- as duas raízes ao longo da reta
  let Z : ℝ → Matrix ι ι ℂ := fun s => CFC.sqrt (comPiso betatgl (((s : ℝ) : ℂ) • X))
  let Y : ℝ → Matrix ι ι ℂ := fun s => radicalizacao betatgl (((s : ℝ) : ℂ) • X)
  have hZl : ContDiff ℝ 2 Z := by
    refine ContDiff.of_le ?_ hle
    rw [contDiff_iff_contDiffAt]
    intro s
    exact a_raiz_da_familia_e_lisa hω _ s ((comPiso_liso betatgl ω).comp (hlin ω)).contDiffAt
      (Eventually.of_forall fun r => comPiso_posDef hb _)
  have hYl : ContDiff ℝ 2 Y := ((a_radicalizacao_e_lisa hb).comp (hlin ω)).of_le hle
  have hYY : (fun s => Y s * Y s) = Z := funext fun s =>
    CFC.sqrt_mul_sqrt_self _ (CFC.sqrt_nonneg _)
  have hZZ : (fun s => Z s * Z s) = fun s : ℝ => (s ^ 2) • (Xᴴ * X)
      + ((betatgl ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) := by
    funext s
    have h1 : Z s * Z s = comPiso betatgl (((s : ℝ) : ℂ) • X) :=
      CFC.sqrt_mul_sqrt_self _ (nonneg_iff_posSemidef.mpr (comPiso_posDef hb _).posSemidef)
    rw [h1]
    unfold comPiso
    congr 1
    rw [conjTranspose_smul, Matrix.smul_mul, Matrix.mul_smul, smul_smul, Complex.star_def,
      Complex.conj_ofReal]
    ext i j
    simp [pow_two]
  have hY0 : Y 0 = ((Real.sqrt betatgl : ℝ) : ℂ) • 1 := by
    simp only [Y, Complex.ofReal_zero, zero_smul]
    exact no_zero_modular hb
  have hZ0 : Z 0 = ((betatgl : ℝ) : ℂ) • 1 := by
    have h := congrFun hYY 0
    rw [← h]
    change Y 0 * Y 0 = _
    rw [hY0, Matrix.smul_mul, Matrix.one_mul, smul_smul, ← Complex.ofReal_mul,
      Real.mul_self_sqrt hb.le]
  have hYpar : ∀ s, Y (-s) = Y s := fun s => by
    simp only [Y]
    rw [Complex.ofReal_neg, neg_smul]
    exact a_radicalizacao_e_par betatgl _
  have hY1 : deriv Y 0 = 0 := by
    have hd := ((hYl.differentiable (by norm_num)) 0).hasDerivAt
    have hd' : HasDerivAt Y (deriv Y 0) (-(0 : ℝ)) := by rwa [neg_zero]
    have h1 := hd'.scomp (0 : ℝ) (hasDerivAt_neg (0 : ℝ))
    have h2 : (Y ∘ fun x : ℝ => -x) = Y := funext fun s => hYpar s
    have h3 := (h2 ▸ h1).unique hd
    rw [neg_one_smul] at h3
    exact igual_ao_oposto h3.symm
  have a1 := a_segunda_do_quadrado Y hYl _ hY0 hY1
  rw [hYY] at a1
  have a2 := (a_segunda_do_quadrado Z hZl _ hZ0 a1.1).2
  have a3 : deriv (deriv fun s => Z s * Z s) 0 = (2 : ℝ) • (Xᴴ * X) := by
    rw [hZZ]
    have h1 : ∀ s : ℝ, HasDerivAt (fun s : ℝ => (s ^ 2) • (Xᴴ * X)
        + ((betatgl ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ)) ((2 * s) • (Xᴴ * X)) s := fun s => by
      have h := ((hasDerivAt_pow 2 s).smul_const (Xᴴ * X)).add_const
        (((betatgl ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ))
      simpa using h
    rw [show deriv (fun s : ℝ => (s ^ 2) • (Xᴴ * X)
        + ((betatgl ^ 2 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ)) = fun s : ℝ => (2 * s) • (Xᴴ * X) from
      funext fun s => (h1 s).deriv]
    have h2 := ((hasDerivAt_id (0 : ℝ)).const_mul 2).smul_const (Xᴴ * X)
    simpa using h2.deriv
  rw [a3, a1.2, smul_smul] at a2
  have hsq : Real.sqrt betatgl ≠ 0 := (Real.sqrt_pos.mpr hb).ne'
  have hne : 2 * betatgl * (2 * Real.sqrt betatgl) ≠ 0 := by positivity
  have a4 := congrArg (fun M => (2 * betatgl * (2 * Real.sqrt betatgl))⁻¹ • M) a2
  simp only [smul_smul, inv_mul_cancel₀ hne, one_smul] at a4
  change deriv (deriv Y) 0 = _
  rw [← a4]
  congr 1
  rw [Real.rpow_neg hb.le, show (3 / 2 : ℝ) = 1 / 2 + 1 by norm_num, Real.rpow_add hb,
    Real.rpow_one, ← Real.sqrt_eq_rpow]
  field_simp

/-! ## 5. Sem o piso a radicalização tem bico; na diagonal ela é o radical escalar -/

/-- ★★★ PAREDE: sem o piso (`betatgl = 0`) a radicalização `√|L|` não tem derivada no zero. -/
theorem sem_piso_ha_bico [Nonempty ι] :
    ¬ DifferentiableAt ℝ (radicalizacao (ι := ι) 0) 0 := by
  intro h
  obtain ⟨i⟩ := ‹Nonempty ι›
  have hlin : HasDerivAt (fun s : ℝ => s • (1 : Matrix ι ι ℂ)) (1 : Matrix ι ι ℂ) 0 := by
    simpa using (hasDerivAt_id (0 : ℝ)).smul_const (1 : Matrix ι ι ℂ)
  have h1 : DifferentiableAt ℝ (fun s : ℝ => radicalizacao 0 (s • (1 : Matrix ι ι ℂ))) 0 := by
    refine DifferentiableAt.comp (g := radicalizacao (ι := ι) 0) 0 ?_ hlin.differentiableAt
    simpa using h
  have e : ∀ s : ℝ, radicalizacao 0 (s • (1 : Matrix ι ι ℂ))
      = ((Real.sqrt |s| : ℝ) : ℂ) • 1 := by
    intro s
    have e1 : comPiso 0 (s • (1 : Matrix ι ι ℂ)) = (((s ^ 2 : ℝ)) : ℂ) • 1 := by
      unfold comPiso
      ext a b
      by_cases hab : a = b <;> simp [hab, pow_two]
    unfold radicalizacao
    rw [e1, a_raiz_do_escalar (sq_nonneg s), Real.sqrt_sq_eq_abs, a_raiz_do_escalar (abs_nonneg s)]
  have h2 : DifferentiableAt ℝ (fun s : ℝ => (radicalizacao 0 (s • (1 : Matrix ι ι ℂ))) i i) 0 := by
    let ev : Matrix ι ι ℂ →ₗ[ℝ] ℂ :=
      { toFun := fun M => M i i
        map_add' := fun _ _ => rfl
        map_smul' := fun _ _ => rfl }
    exact (LinearMap.toContinuousLinearMap ev).differentiableAt.comp 0 h1
  have h3 : DifferentiableAt ℝ (fun s : ℝ => Real.sqrt |s|) 0 := by
    have h4 := Complex.reCLM.differentiableAt.comp (0 : ℝ) h2
    refine h4.congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
    simp [e]
  exact o_radical_cru_nao_deriva_no_zero h3

/-- ★★ Na diagonal a radicalização é o radical escalar em cada nível. -/
theorem na_diagonal_e_o_radical_escalar (betatgl : ℝ) (l : ι → ℝ) :
    radicalizacao betatgl (diagonal fun i => ((l i : ℝ) : ℂ))
      = diagonal fun i => ((radical betatgl (l i) : ℝ) : ℂ) := by
  have key : ∀ d : ι → ℝ, (∀ i, 0 ≤ d i) →
      CFC.sqrt (diagonal fun i => ((d i : ℝ) : ℂ)) = diagonal fun i => ((Real.sqrt (d i) : ℝ) : ℂ) := by
    intro d hd
    refine CFC.sqrt_unique ?_ ?_
    · rw [diagonal_mul_diagonal]
      congr 1
      funext i
      rw [← Complex.ofReal_mul, Real.mul_self_sqrt (hd i)]
    · refine nonneg_iff_posSemidef.mpr (Matrix.PosSemidef.diagonal fun i => ?_)
      change (0 : ℂ) ≤ ((Real.sqrt (d i) : ℝ) : ℂ)
      exact_mod_cast Real.sqrt_nonneg _
  have e1 : comPiso betatgl (diagonal fun i => ((l i : ℝ) : ℂ))
      = diagonal fun i => ((l i ^ 2 + betatgl ^ 2 : ℝ) : ℂ) := by
    unfold comPiso
    ext a b
    by_cases hab : a = b
    · subst hab; simp [diagonal_conjTranspose, pow_two]
    · simp [diagonal_conjTranspose, hab]
  unfold radicalizacao
  rw [e1, key _ fun i => by positivity, key _ fun i => Real.sqrt_nonneg _]
  rfl

/-- ★★★★ EM H4: tudo de uma vez nas matrizes do par de bits. -/
theorem em_H4 {betatgl : ℝ} (hb : 0 < betatgl) :
    ContDiff ℝ ω (radicalizacao (ι := Bool × Bool) betatgl) ∧
      radicalizacao betatgl (0 : Matrix (Bool × Bool) (Bool × Bool) ℂ)
        = ((Real.sqrt betatgl : ℝ) : ℂ) • 1 ∧
      HasFDerivAt (radicalizacao (ι := Bool × Bool) betatgl)
        (0 : Matrix (Bool × Bool) (Bool × Bool) ℂ →L[ℝ] Matrix (Bool × Bool) (Bool × Bool) ℂ) 0 ∧
      ∀ X : Matrix (Bool × Bool) (Bool × Bool) ℂ,
        deriv (deriv fun s : ℝ => radicalizacao betatgl (((s : ℝ) : ℂ) • X)) 0
          = (1 / 2 * betatgl ^ (-(3 / 2) : ℝ)) • (Xᴴ * X) :=
  ⟨a_radicalizacao_e_lisa hb, no_zero_modular hb, a_primeira_derivada_no_zero_e_nula hb,
    a_segunda_derivada_no_zero hb⟩

end TGLExt.ARaizQuartaLisa
