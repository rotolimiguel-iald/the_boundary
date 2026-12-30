import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Calculus.ContDiff.Operations
import Mathlib.Analysis.Calculus.Deriv.Abs

/-!
# A suavização pelo piso `betatgl`: o termo modular e o radical, na reta

A função `|1 + w|` tem ponta em `w = −1` e o radical `√|x|` tem bico em zero. Com
`√(x² + betatgl²)` no lugar de `|x|`, para todo real `betatgl > 0`, os dois ficam
real-analíticos. Leitura [INPUT]: `|1 + w|` é o termo modular e `w = −1` é de Sitter; os teoremas
são sobre funções reais de uma variável, e `betatgl` é um parâmetro real.

* ★★★★ `em_de_sitter`: `φ(w) = √((1+w)² + betatgl²) − betatgl` tem `φ(−1) = 0`, `φ′(−1) = 0`,
  `φ″(−1) = 1/betatgl`; `o_termo_modular_e_liso` (`ContDiff ℝ ω`); `a_cota_da_suavizacao`.
* ★★★★ `o_radical_com_piso`: `g(x) = (x² + betatgl²)^{1/4}` tem `g(0) = √betatgl`, `g′(0) = 0`,
  `g″(0) = ½·betatgl^{−3/2}`.

PAREDES:
* ★★★ `longe_sobra_exatamente_betatgl`: `|1+w| − φ(w) → betatgl`, e não `0`. Longe de de Sitter `φ`
  recupera o módulo na razão, não na diferença.
* `a_suavizacao_que_recupera_o_modulo`: `ψ(w) = (1+w)²/√((1+w)² + betatgl²)` recupera na diferença,
  com `ψ″(−1) = 2/betatgl`; e `o_piso_nao_fixa_a_suavizacao`: `φ` e `ψ` têm o mesmo piso e diferem.
  `ψ` com o piso `2·betatgl` cumpre as quatro propriedades de
  `ALagrangianaCompletaEmH4.as_quatro_propriedades` e é a que a definição
  `ALagrangianaCompletaEmH4.LModular` usa; a escolha da família é entrada.
* `o_modulo_nao_deriva_em_de_sitter`, `o_radical_cru_nao_deriva_no_zero`: sem o piso há ponta.

`AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false

namespace TGLExt.ASuavizacaoPeloPiso

open Filter Topology
open scoped ContDiff

/-! ## 1. O piso tira o zero de dentro da raiz -/

theorem o_piso_e_positivo {betatgl : ℝ} (hb : 0 < betatgl) (x : ℝ) : 0 < x ^ 2 + betatgl ^ 2 := by
  positivity

/-- `√(x² + betatgl²)`. -/
noncomputable def raizComPiso (betatgl x : ℝ) : ℝ := Real.sqrt (x ^ 2 + betatgl ^ 2)

theorem raizComPiso_pos {betatgl : ℝ} (hb : 0 < betatgl) (x : ℝ) : 0 < raizComPiso betatgl x :=
  Real.sqrt_pos.mpr (o_piso_e_positivo hb x)

theorem raizComPiso_sq {betatgl : ℝ} (x : ℝ) :
    raizComPiso betatgl x ^ 2 = x ^ 2 + betatgl ^ 2 := Real.sq_sqrt (by positivity)

theorem raizComPiso_zero {betatgl : ℝ} (hb : 0 < betatgl) : raizComPiso betatgl 0 = betatgl := by
  unfold raizComPiso
  rw [zero_pow two_ne_zero, zero_add, Real.sqrt_sq hb.le]

theorem raizComPiso_lisa {betatgl : ℝ} (hb : 0 < betatgl) : ContDiff ℝ ω (raizComPiso betatgl) := by
  rw [contDiff_iff_contDiffAt]
  intro x
  exact ContDiffAt.comp x (Real.contDiffAt_sqrt (o_piso_e_positivo hb x).ne')
    ((contDiff_id.pow 2).add contDiff_const).contDiffAt

theorem a_derivada_da_raizComPiso {betatgl : ℝ} (hb : 0 < betatgl) (x : ℝ) :
    HasDerivAt (raizComPiso betatgl) (x / raizComPiso betatgl x) x := by
  have h1 : HasDerivAt (fun y : ℝ => y ^ 2 + betatgl ^ 2) (2 * x) x := by
    simpa using (hasDerivAt_pow 2 x).add_const (betatgl ^ 2)
  refine (h1.sqrt (o_piso_e_positivo hb x).ne').congr_deriv ?_
  unfold raizComPiso
  field_simp

theorem o_modulo_fica_abaixo {betatgl : ℝ} (x : ℝ) : |x| ≤ raizComPiso betatgl x := by
  rw [← Real.sqrt_sq_eq_abs]
  exact Real.sqrt_le_sqrt (by nlinarith [sq_nonneg betatgl])

theorem a_raiz_fica_abaixo {betatgl : ℝ} (hb : 0 < betatgl) (x : ℝ) :
    raizComPiso betatgl x ≤ |x| + betatgl := by
  refine Real.sqrt_le_iff.mpr ⟨by positivity, ?_⟩
  have := mul_nonneg (abs_nonneg x) hb.le
  nlinarith [sq_abs x]

/-- `x · h(x)` deriva em `0` com valor `h(0)`, se `h` é contínua em `0`. -/
theorem deriva_do_produto_por_x (h : ℝ → ℝ) (hc : ContinuousAt h 0) :
    HasDerivAt (fun x => x * h x) (h 0) 0 := by
  rw [hasDerivAt_iff_tendsto_slope]
  refine (hc.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_
  filter_upwards [self_mem_nhdsWithin] with x hx
  have hx' : x ≠ 0 := hx
  rw [slope_def_field, zero_mul, sub_zero, sub_zero, mul_div_cancel_left₀ _ hx']

/-! ## 2. O termo modular: `|1 + w|` com o piso -/

/-- `φ(w) = √((1+w)² + betatgl²) − betatgl`. -/
noncomputable def phi (betatgl w : ℝ) : ℝ := raizComPiso betatgl (1 + w) - betatgl

/-- O módulo cru não tem derivada em de Sitter (`w = −1`). -/
theorem o_modulo_nao_deriva_em_de_sitter : ¬ DifferentiableAt ℝ (fun w : ℝ => |1 + w|) (-1) := by
  intro h
  have h1 : DifferentiableAt ℝ (fun x : ℝ => |x|) 0 := by
    have h2 : DifferentiableAt ℝ (fun x : ℝ => |1 + (-1 + x)|) 0 := by
      refine DifferentiableAt.comp (g := fun w : ℝ => |1 + w|) 0 ?_ (by fun_prop)
      simpa using h
    simpa using h2
  exact not_differentiableAt_abs_zero h1

/-- ★★★ O TERMO MODULAR FICA LISO: `φ` é `C^∞` (e analítica) em todo `w`. -/
theorem o_termo_modular_e_liso {betatgl : ℝ} (hb : 0 < betatgl) : ContDiff ℝ ω (phi betatgl) :=
  ((raizComPiso_lisa hb).comp (contDiff_const.add contDiff_id)).sub contDiff_const

theorem a_derivada_de_phi {betatgl : ℝ} (hb : 0 < betatgl) (w : ℝ) :
    HasDerivAt (phi betatgl) ((1 + w) / raizComPiso betatgl (1 + w)) w := by
  have h1 : HasDerivAt (fun y : ℝ => 1 + y) 1 w := by
    simpa using (hasDerivAt_id w).const_add 1
  have h2 := ((a_derivada_da_raizComPiso hb (1 + w)).comp w h1).sub_const betatgl
  rw [mul_one] at h2
  exact h2

/-- ★★★★ EM DE SITTER: `φ(−1) = 0`, `φ′(−1) = 0` e `φ″(−1) = 1/betatgl`. -/
theorem em_de_sitter {betatgl : ℝ} (hb : 0 < betatgl) :
    phi betatgl (-1) = 0 ∧ deriv (phi betatgl) (-1) = 0 ∧
      deriv (deriv (phi betatgl)) (-1) = 1 / betatgl := by
  refine ⟨?_, ?_, ?_⟩
  · unfold phi
    rw [add_neg_cancel, raizComPiso_zero hb, sub_self]
  · rw [(a_derivada_de_phi hb (-1)).deriv]
    simp
  · have h1 : deriv (phi betatgl) = fun w => (1 + w) * (raizComPiso betatgl (1 + w))⁻¹ := by
      funext w
      rw [(a_derivada_de_phi hb w).deriv, div_eq_mul_inv]
    have hc : ContinuousAt (fun x => (raizComPiso betatgl x)⁻¹) 0 :=
      (raizComPiso_lisa hb).continuous.continuousAt.inv₀ (raizComPiso_pos hb 0).ne'
    have h2 := deriva_do_produto_por_x _ hc
    have h3 : HasDerivAt (fun y : ℝ => 1 + y) 1 (-1) := by
      simpa using (hasDerivAt_id (-1 : ℝ)).const_add 1
    have h4 : HasDerivAt (fun w => (1 + w) * (raizComPiso betatgl (1 + w))⁻¹)
        ((raizComPiso betatgl 0)⁻¹ * 1) (-1) :=
      HasDerivAt.comp (h₂ := fun x => x * (raizComPiso betatgl x)⁻¹) (-1)
        (by simpa using h2) h3
    rw [h1, h4.deriv, raizComPiso_zero hb, mul_one, one_div]

/-- ★★ A cota: `|1+w| − betatgl ≤ φ(w) ≤ |1+w|` e `φ ≥ 0`. -/
theorem a_cota_da_suavizacao {betatgl : ℝ} (hb : 0 < betatgl) (w : ℝ) :
    |1 + w| - betatgl ≤ phi betatgl w ∧ phi betatgl w ≤ |1 + w| ∧ 0 ≤ phi betatgl w := by
  have h1 := o_modulo_fica_abaixo (betatgl := betatgl) (1 + w)
  have h2 := a_raiz_fica_abaixo hb (1 + w)
  have h3 : betatgl ≤ raizComPiso betatgl (1 + w) :=
    Real.le_sqrt_of_sq_le (by nlinarith [sq_nonneg (1 + w)])
  unfold phi
  exact ⟨by linarith, by linarith, by linarith⟩

theorem raiz_menos_modulo {betatgl : ℝ} (hb : 0 < betatgl) (x : ℝ) :
    raizComPiso betatgl x - |x| = betatgl ^ 2 / (raizComPiso betatgl x + |x|) := by
  have h1 := raizComPiso_pos hb x
  have h2 := raizComPiso_sq (betatgl := betatgl) x
  rw [eq_div_iff (by positivity)]
  nlinarith [sq_abs x]

theorem a_raiz_encosta_no_modulo {betatgl : ℝ} (hb : 0 < betatgl) :
    Tendsto (fun x => raizComPiso betatgl x - |x|) atTop (𝓝 0) := by
  have h : Tendsto (fun x : ℝ => betatgl ^ 2 / x) atTop (𝓝 0) :=
    tendsto_const_nhds.div_atTop tendsto_id
  refine squeeze_zero' (Eventually.of_forall fun x => sub_nonneg.mpr (o_modulo_fica_abaixo x)) ?_ h
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with x hx
  rw [raiz_menos_modulo hb]
  have h1 := raizComPiso_pos hb x
  exact div_le_div_of_nonneg_left (by positivity) hx (by rw [abs_of_pos hx]; linarith)

/-- ★★★ PAREDE: longe de de Sitter `φ` NÃO recupera `|1+w|`: a diferença tende a `betatgl`, não a
    zero. O que se anula é a diferença relativa. -/
theorem longe_sobra_exatamente_betatgl {betatgl : ℝ} (hb : 0 < betatgl) :
    Tendsto (fun w => |1 + w| - phi betatgl w) atTop (𝓝 betatgl) ∧
      Tendsto (fun w => phi betatgl w / |1 + w|) atTop (𝓝 1) := by
  have hs : Tendsto (fun w : ℝ => 1 + w) atTop atTop := tendsto_atTop_add_const_left _ _ tendsto_id
  have h1 : Tendsto (fun w => |1 + w| - phi betatgl w) atTop (𝓝 betatgl) := by
    have h := (((a_raiz_encosta_no_modulo hb).comp hs).neg).const_add betatgl
    rw [neg_zero, add_zero] at h
    refine h.congr fun w => ?_
    simp only [Function.comp_apply, phi]
    ring
  refine ⟨h1, ?_⟩
  have habs : Tendsto (fun w : ℝ => |1 + w|) atTop atTop := tendsto_abs_atTop_atTop.comp hs
  have h2 := (h1.div_atTop habs).const_sub 1
  rw [sub_zero] at h2
  refine h2.congr' ?_
  filter_upwards [habs.eventually_gt_atTop 0] with w hw
  field_simp
  ring

/-- A outra suavização com o mesmo piso: `ψ(w) = (1+w)²/√((1+w)² + betatgl²)`. -/
noncomputable def psi (betatgl w : ℝ) : ℝ := (1 + w) ^ 2 / raizComPiso betatgl (1 + w)

/-- ★★★ HÁ UMA SUAVIZAÇÃO QUE CUMPRE AS DUAS PONTAS: para `betatgl > 0`, `ψ` é lisa,
    `ψ(−1) = ψ′(−1) = 0`, `ψ″(−1) = 2/betatgl`, e `|1+w| − ψ(w) → 0` quando `w → ∞`. -/
theorem a_suavizacao_que_recupera_o_modulo {betatgl : ℝ} (hb : 0 < betatgl) :
    ContDiff ℝ ω (psi betatgl) ∧ psi betatgl (-1) = 0 ∧ deriv (psi betatgl) (-1) = 0 ∧
      deriv (deriv (psi betatgl)) (-1) = 2 / betatgl ∧
      Tendsto (fun w => |1 + w| - psi betatgl w) atTop (𝓝 0) := by
  have hlisa : ContDiff ℝ ω fun x : ℝ => x ^ 2 / raizComPiso betatgl x :=
    (contDiff_id.pow 2).div (raizComPiso_lisa hb) fun x => (raizComPiso_pos hb x).ne'
  -- a derivada na variável `x = 1 + w`, na forma `x · h(x)`
  let h : ℝ → ℝ := fun x => 2 * (raizComPiso betatgl x)⁻¹ - x ^ 2 * (raizComPiso betatgl x ^ 3)⁻¹
  have hd : ∀ x, HasDerivAt (fun x : ℝ => x ^ 2 / raizComPiso betatgl x) (x * h x) x := by
    intro x
    have h1 := (hasDerivAt_pow 2 x).div (a_derivada_da_raizComPiso hb x) (raizComPiso_pos hb x).ne'
    refine h1.congr_deriv ?_
    have h2 := (raizComPiso_pos hb x).ne'
    simp only [h]
    push_cast
    field_simp
  have hs : ∀ w : ℝ, HasDerivAt (fun y : ℝ => 1 + y) 1 w := fun w => by
    simpa using (hasDerivAt_id w).const_add 1
  have hd' : ∀ w, HasDerivAt (psi betatgl) ((1 + w) * h (1 + w)) w := fun w => by
    have h1 := HasDerivAt.comp (h₂ := fun x : ℝ => x ^ 2 / raizComPiso betatgl x) w (hd (1 + w))
      (hs w)
    rw [mul_one] at h1
    exact h1
  refine ⟨hlisa.comp (contDiff_const.add contDiff_id), by simp [psi], ?_, ?_, ?_⟩
  · rw [(hd' (-1)).deriv]; simp
  · have h1 : deriv (psi betatgl) = fun w => (1 + w) * h (1 + w) := funext fun w => (hd' w).deriv
    have hr : ContinuousAt (raizComPiso betatgl) 0 := (raizComPiso_lisa hb).continuous.continuousAt
    have hr0 : raizComPiso betatgl 0 ≠ 0 := (raizComPiso_pos hb 0).ne'
    have hc : ContinuousAt h 0 :=
      (continuousAt_const.mul (hr.inv₀ hr0)).sub
        ((continuousAt_id.pow 2).mul ((hr.pow 3).inv₀ (pow_ne_zero 3 hr0)))
    have h4 : HasDerivAt (fun w => (1 + w) * h (1 + w)) (h 0 * 1) (-1) :=
      HasDerivAt.comp (h₂ := fun x => x * h x) (-1)
        (by simpa using deriva_do_produto_por_x h hc) (hs (-1))
    rw [h1, h4.deriv]
    simp [h, raizComPiso_zero hb, div_eq_mul_inv]
  · have hs' : Tendsto (fun w : ℝ => 1 + w) atTop atTop :=
      tendsto_atTop_add_const_left _ _ tendsto_id
    have h1 : Tendsto (fun x : ℝ => |x| - x ^ 2 / raizComPiso betatgl x) atTop (𝓝 0) := by
      refine squeeze_zero' ?_ ?_ (a_raiz_encosta_no_modulo hb)
      · refine Eventually.of_forall fun x => sub_nonneg.mpr ?_
        rw [div_le_iff₀ (raizComPiso_pos hb x), ← sq_abs, sq]
        exact mul_le_mul_of_nonneg_left (o_modulo_fica_abaixo x) (abs_nonneg x)
      · refine Eventually.of_forall fun x => ?_
        have h2 := raizComPiso_pos hb x
        have h3 := o_modulo_fica_abaixo (betatgl := betatgl) x
        have h4 : |x| - x ^ 2 / raizComPiso betatgl x
            = |x| / raizComPiso betatgl x * (raizComPiso betatgl x - |x|) := by
          rw [← sq_abs]
          field_simp
        rw [h4]
        exact mul_le_of_le_one_left (sub_nonneg.mpr h3) ((div_le_one h2).mpr h3)
    exact h1.comp hs'

/-- ★★★ PAREDE DA ESCOLHA: o piso não fixa a suavização. Para `betatgl > 0`,
    `ψ″(−1) = 2·φ″(−1)` e `φ ≠ ψ`. -/
theorem o_piso_nao_fixa_a_suavizacao {betatgl : ℝ} (hb : 0 < betatgl) :
    deriv (deriv (psi betatgl)) (-1) = 2 * deriv (deriv (phi betatgl)) (-1) ∧
      phi betatgl ≠ psi betatgl := by
  have h1 := (em_de_sitter hb).2.2
  have h2 := (a_suavizacao_que_recupera_o_modulo hb).2.2.2.1
  have h3 : deriv (deriv (psi betatgl)) (-1) = 2 * deriv (deriv (phi betatgl)) (-1) := by
    rw [h1, h2]; ring
  refine ⟨h3, fun h => ?_⟩
  rw [h] at h3
  have h4 : (0 : ℝ) < 2 / betatgl := by positivity
  rw [h2] at h3
  linarith

/-! ## 3. A radicalização `√|x|` com o piso -/

/-- `g(x) = (x² + betatgl²)^{1/4}`. -/
noncomputable def radical (betatgl x : ℝ) : ℝ := Real.sqrt (raizComPiso betatgl x)

/-- O radical cru `√|x|` não tem derivada em `0`. -/
theorem o_radical_cru_nao_deriva_no_zero :
    ¬ DifferentiableAt ℝ (fun x : ℝ => Real.sqrt |x|) 0 := by
  intro h
  have h0 : HasDerivAt (fun x : ℝ => Real.sqrt |x|) (deriv (fun x : ℝ => Real.sqrt |x|) 0) 0 :=
    h.hasDerivAt
  have h1 := h0.mul h0
  have h2 : (fun x : ℝ => Real.sqrt |x|) * (fun x : ℝ => Real.sqrt |x|) = fun x : ℝ => |x| := by
    funext x
    exact Real.mul_self_sqrt (abs_nonneg x)
  rw [h2] at h1
  exact not_differentiableAt_abs_zero h1.differentiableAt

/-- ★★★★ O RADICAL COM PISO: `g` é `C^∞`, `g(0) = √betatgl`, `g′(0) = 0` e
    `g″(0) = ½·betatgl^{−3/2}`. -/
theorem o_radical_com_piso {betatgl : ℝ} (hb : 0 < betatgl) :
    ContDiff ℝ ω (radical betatgl) ∧ radical betatgl 0 = Real.sqrt betatgl ∧
      deriv (radical betatgl) 0 = 0 ∧
      deriv (deriv (radical betatgl)) 0 = 1 / 2 * betatgl ^ (-(3 / 2) : ℝ) := by
  have hlisa : ContDiff ℝ ω (radical betatgl) := by
    rw [contDiff_iff_contDiffAt]
    intro x
    exact ContDiffAt.comp x (Real.contDiffAt_sqrt (raizComPiso_pos hb x).ne')
      (raizComPiso_lisa hb).contDiffAt
  let h : ℝ → ℝ := fun x => (2 * radical betatgl x * raizComPiso betatgl x)⁻¹
  have hpos : ∀ x, 0 < radical betatgl x := fun x => Real.sqrt_pos.mpr (raizComPiso_pos hb x)
  have hd : ∀ x, HasDerivAt (radical betatgl) (x * h x) x := by
    intro x
    refine ((a_derivada_da_raizComPiso hb x).sqrt (raizComPiso_pos hb x).ne').congr_deriv ?_
    have h1 := (hpos x).ne'
    have h2 := (raizComPiso_pos hb x).ne'
    simp only [h]
    change x / raizComPiso betatgl x / (2 * radical betatgl x) = _
    field_simp
  refine ⟨hlisa, by rw [radical, raizComPiso_zero hb], by rw [(hd 0).deriv, zero_mul], ?_⟩
  have h1 : deriv (radical betatgl) = fun x => x * h x := funext fun x => (hd x).deriv
  have hc : ContinuousAt h 0 := by
    refine ContinuousAt.inv₀ ?_ ?_
    · exact (continuousAt_const.mul hlisa.continuous.continuousAt).mul
        (raizComPiso_lisa hb).continuous.continuousAt
    · have h2 := hpos 0
      have h3 := raizComPiso_pos hb 0
      positivity
  rw [h1, (deriva_do_produto_por_x h hc).deriv]
  simp only [h, radical, raizComPiso_zero hb]
  rw [Real.rpow_neg hb.le, show (3 / 2 : ℝ) = 1 / 2 + 1 by norm_num, Real.rpow_add hb, Real.rpow_one,
    ← Real.sqrt_eq_rpow, mul_assoc, mul_inv, one_div]

end TGLExt.ASuavizacaoPeloPiso
