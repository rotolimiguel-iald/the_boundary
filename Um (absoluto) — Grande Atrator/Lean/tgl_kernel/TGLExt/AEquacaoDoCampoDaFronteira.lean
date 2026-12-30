import Mathlib.Analysis.Calculus.LineDeriv.IntegrationByParts
import Mathlib.Analysis.Distribution.AEEqOfIntegralContDiff
import TGLExt.ALagrangianaCompletaEmH4

/-!
# A equação de movimento da TGL sai da ação

A equação `(□ − m² − (R/6)·O)Ψ = betatgl·KΨ` é a condição de estacionariedade da ação `∫√−g·ℒ` da
densidade de `ALagrangianaCompletaEmH4`, pelo princípio de Hamilton: num espaço real de dimensão
finita com quatro direções de derivação, moldura inversa `C¹` invertível, `R` um campo contínuo
dado (não é calculado da moldura), `O` e `K` hermitianos, `Ψ` de classe `C²`, e variações lisas
de suporte compacto.

* ★★★ `a_primeira_variacao` e ★★★★ `o_principio_de_hamilton`: para uma densidade quadrática com
  coeficientes variáveis, estacionário ⇔ equação de Euler–Lagrange em todo ponto.
* ★★ `a_densidade_se_separa`: a parte da Lagrangiana completa que depende de `Ψ`.
* ★★★★ `a_equacao_da_TGL`: `Ψ` torna `∫√−g·ℒ` estacionária ⇔ `(□ − m² − (R/6)·O)Ψ = betatgl·KΨ` em todo
  ponto, com `□Ψ = (1/√−g)·∂_μ(√−g·g^{μν}∂_νΨ)`.
* ★★★ `a_geometria_le_a_onda`: sobre as soluções, `⟨Ψ, g⁴Ψ⟩ = |□Ψ|² + betatgl²·|Ψ|²`, com `g` a
  radicalização `√|ℒ_φ|` com piso.

PAREDE ★★★ `com_o_outro_sinal`: com `+g^{μν}∇_μΨ*∇_νΨ` e os mesmos `−m²`, `−ξR` e `−betatgl` na
mesma métrica, a ação dá `(□ + m² + (R/6)·O)Ψ = −betatgl·KΨ`. O sinal que dá a equação de
`a_equacao_da_TGL` é `−g^{μν}∇_μΨ*∇_νΨ`, o mesmo de `−½|Dφ|²` na matéria.

As variações são livres. Impor `|Ψ| = 1` traria um multiplicador, que não é tipado aqui; a
variação na moldura e em `R` também não. `AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.AEquacaoDoCampoDaFronteira

open Matrix Filter Topology MeasureTheory
open TGLExt.ARaizQuartaLisa TGLExt.ALagrangianaLisaEmH4 TGLExt.ALagrangianaCompletaEmH4
open scoped ContDiff

/-! ## 1. O princípio de Hamilton para uma ação quadrática -/

section Abstrato

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
variable {F : Type*} [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- A derivada parcial na direção `v μ`. -/
noncomputable def d (v : Fin 4 → E) (μ : Fin 4) (f : E → F) (x : E) : F := fderiv ℝ f x (v μ)

theorem d_lisa (v : Fin 4 → E) (μ : Fin 4) {f : E → F} {n : WithTop ℕ∞} (hf : ContDiff ℝ (n + 1) f) :
    ContDiff ℝ n (d v μ f) := (hf.fderiv_right le_rfl).clm_apply contDiff_const

theorem d_soma (v : Fin 4 → E) (μ : Fin 4) {f g : E → F} (hf : Differentiable ℝ f)
    (hg : Differentiable ℝ g) (t : ℝ) (x : E) :
    d v μ (fun y => f y + t • g y) x = d v μ f x + t • d v μ g x := by
  have h := ((hf x).hasFDerivAt.add ((hg x).hasFDerivAt.const_smul t)).fderiv
  unfold d
  rw [show (fun y => f y + t • g y) = f + t • g from rfl, h]
  rfl

theorem d_suporte (v : Fin 4 → E) (μ : Fin 4) {f : E → F} (hf : HasCompactSupport f) :
    HasCompactSupport (d v μ f) := hf.fderiv_apply (𝕜 := ℝ) (v μ)

/-- A densidade quadrática `s·a^{μν}·B(∂_μΨ, ∂_νΨ) − B(Ψ, PΨ)`; `s` é o sinal do termo cinético. -/
noncomputable def ell (v : Fin 4 → E) (s : ℝ) (a : Fin 4 → Fin 4 → E → ℝ) (B : F →L[ℝ] F →L[ℝ] ℝ)
    (P : E → F →L[ℝ] F) (Psi : E → F) (x : E) : ℝ :=
  s * ∑ μ, ∑ ν, a μ ν x * B (d v μ Psi x) (d v ν Psi x) - B (Psi x) (P x (Psi x))

/-- A parte linear da variação. -/
noncomputable def linear (v : Fin 4 → E) (s : ℝ) (a : Fin 4 → Fin 4 → E → ℝ)
    (B : F →L[ℝ] F →L[ℝ] ℝ) (P : E → F →L[ℝ] F) (Psi eta : E → F) (x : E) : ℝ :=
  s * ∑ μ, ∑ ν, a μ ν x * B (d v μ eta x) (d v ν Psi x) - B (eta x) (P x (Psi x))

/-- `∂_μ(a^{μν}∂_νΨ)`: com `a = √−g·g^{μν}` é `√−g` vezes o d'Alembertiano. -/
noncomputable def caixa (v : Fin 4 → E) (a : Fin 4 → Fin 4 → E → ℝ) (Psi : E → F) (x : E) : F :=
  ∑ μ, d v μ (fun y => ∑ ν, a μ ν y • d v ν Psi y) x

theorem a_expansao (v : Fin 4 → E) (s : ℝ) (a : Fin 4 → Fin 4 → E → ℝ)
    (ha : ∀ μ ν x, a μ ν x = a ν μ x) (B : F →L[ℝ] F →L[ℝ] ℝ) (hB : ∀ u w, B u w = B w u)
    (P : E → F →L[ℝ] F) (hP : ∀ x u w, B u (P x w) = B w (P x u)) {Psi eta : E → F}
    (h1 : Differentiable ℝ Psi) (h2 : Differentiable ℝ eta) (t : ℝ) (x : E) :
    ell v s a B P (fun y => Psi y + t • eta y) x - ell v s a B P Psi x
      = 2 * t * linear v s a B P Psi eta x + t ^ 2 * ell v s a B P eta x := by
  have hs : ∑ μ, ∑ ν, a μ ν x * B (d v μ Psi x) (d v ν eta x)
      = ∑ μ, ∑ ν, a μ ν x * B (d v μ eta x) (d v ν Psi x) := by
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun μ _ => Finset.sum_congr rfl fun ν _ => by
      rw [ha ν μ x, hB]
  have e : ∑ μ, ∑ ν, a μ ν x * B (d v μ (fun y => Psi y + t • eta y) x)
        (d v ν (fun y => Psi y + t • eta y) x)
      = ∑ μ, ∑ ν, a μ ν x * B (d v μ Psi x) (d v ν Psi x)
        + 2 * t * ∑ μ, ∑ ν, a μ ν x * B (d v μ eta x) (d v ν Psi x)
        + t ^ 2 * ∑ μ, ∑ ν, a μ ν x * B (d v μ eta x) (d v ν eta x) := by
    have e1 : 2 * t * ∑ μ, ∑ ν, a μ ν x * B (d v μ eta x) (d v ν Psi x)
        = t * ∑ μ, ∑ ν, a μ ν x * B (d v μ Psi x) (d v ν eta x)
          + t * ∑ μ, ∑ ν, a μ ν x * B (d v μ eta x) (d v ν Psi x) := by rw [hs]; ring
    rw [e1]
    simp only [Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun μ _ => Finset.sum_congr rfl fun ν _ => ?_
    rw [d_soma v μ h1 h2, d_soma v ν h1 h2]
    simp only [map_add, map_smul, _root_.add_apply, _root_.smul_apply, smul_eq_mul]
    ring
  unfold ell linear
  rw [e]
  simp only [map_add, map_smul, _root_.add_apply, _root_.smul_apply, smul_eq_mul]
  rw [hP x (Psi x) (eta x)]
  ring

variable [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]

/-- A variação da ação na direção `η`: `ε ↦ ∫ (ℓ(Ψ + εη) − ℓ(Ψ))`. A diferença tem suporte compacto,
    e por isso existe também quando a ação de `Ψ` sozinha não converge. -/
noncomputable def variacao (vol : Measure E) (L : (E → F) → E → ℝ) (Psi eta : E → F) (t : ℝ) : ℝ :=
  ∫ x, (L (fun y => Psi y + t • eta y) x - L Psi x) ∂vol

/-- `Ψ` é estacionário: a variação tem derivada nula em `ε = 0` para toda `η` lisa de suporte
    compacto. -/
def Estacionario (vol : Measure E) (L : (E → F) → E → ℝ) (Psi : E → F) : Prop :=
  ∀ eta : E → F, ContDiff ℝ ∞ eta → HasCompactSupport eta →
    HasDerivAt (variacao vol L Psi eta) 0 0

variable (vol : Measure E) [vol.IsAddHaarMeasure]

/-- ★★★ A PRIMEIRA VARIAÇÃO: `d/dε ∫(ℓ(Ψ+εη) − ℓ(Ψ)) = −2∫ B(η, s·∂_μ(a^{μν}∂_νΨ) + PΨ)`. -/
theorem a_primeira_variacao (v : Fin 4 → E) (s : ℝ) (a : Fin 4 → Fin 4 → E → ℝ)
    (ha : ∀ μ ν x, a μ ν x = a ν μ x) (hac : ∀ μ ν, ContDiff ℝ 1 (a μ ν))
    (B : F →L[ℝ] F →L[ℝ] ℝ) (hB : ∀ u w, B u w = B w u)
    (P : E → F →L[ℝ] F) (hPc : Continuous P) (hP : ∀ x u w, B u (P x w) = B w (P x u))
    {Psi : E → F} (h1 : ContDiff ℝ 2 Psi) {eta : E → F} (h2 : ContDiff ℝ ∞ eta)
    (hc : HasCompactSupport eta) :
    HasDerivAt (variacao vol (ell v s a B P) Psi eta)
      (-2 * ∫ x, B (eta x) (s • caixa v a Psi x + P x (Psi x)) ∂vol) 0 := by
  have h2' : ContDiff ℝ 1 eta := h2.of_le (by exact_mod_cast le_top)
  have cPsi := h1.continuous
  have ceta := h2.continuous
  have dPsi : ∀ μ, ContDiff ℝ 1 (d v μ Psi) := fun μ => d_lisa v μ (n := 1) h1
  have deta : ∀ μ, Continuous (d v μ eta) := fun μ =>
    (d_lisa v μ (n := 0) (by simpa using h2')).continuous
  have ca : ∀ μ ν, Continuous (a μ ν) := fun μ ν => (hac μ ν).continuous
  have bil : ∀ {f g : E → F}, Continuous f → Continuous g → Continuous fun x => B (f x) (g x) :=
    fun hf hg => (B.continuous.comp hf).clm_apply hg
  -- as duas partes são integráveis
  have il : Integrable (linear v s a B P Psi eta) vol := by
    refine Continuous.integrable_of_hasCompactSupport ?_ ?_
    · exact (continuous_const.mul (continuous_finsetSum _ fun μ _ => continuous_finsetSum _
        fun ν _ => (ca μ ν).mul (bil (deta μ) (dPsi ν).continuous))).sub
        (bil ceta (hPc.clm_apply cPsi))
    · refine HasCompactSupport.of_support_subset_isCompact hc.isCompact fun x hx => ?_
      by_contra hn
      refine hx ?_
      have e1 : eta x = 0 := image_eq_zero_of_notMem_tsupport hn
      have e2 : fderiv ℝ eta x = 0 :=
        image_eq_zero_of_notMem_tsupport fun h => hn (tsupport_fderiv_subset ℝ h)
      simp [linear, d, e1, e2]
  have ie : Integrable (ell v s a B P eta) vol := by
    refine Continuous.integrable_of_hasCompactSupport ?_ ?_
    · exact (continuous_const.mul (continuous_finsetSum _ fun μ _ => continuous_finsetSum _
        fun ν _ => (ca μ ν).mul (bil (deta μ) (deta ν)))).sub (bil ceta (hPc.clm_apply ceta))
    · refine HasCompactSupport.of_support_subset_isCompact hc.isCompact fun x hx => ?_
      by_contra hn
      refine hx ?_
      have e1 : eta x = 0 := image_eq_zero_of_notMem_tsupport hn
      have e2 : fderiv ℝ eta x = 0 :=
        image_eq_zero_of_notMem_tsupport fun h => hn (tsupport_fderiv_subset ℝ h)
      simp [ell, d, e1, e2]
  have ev : variacao vol (ell v s a B P) Psi eta = fun t =>
      2 * t * (∫ x, linear v s a B P Psi eta x ∂vol) + t ^ 2 * ∫ x, ell v s a B P eta x ∂vol := by
    funext t
    unfold variacao
    simp only [a_expansao v s a ha B hB P hP (h1.differentiable (by norm_num))
      (h2'.differentiable (by norm_num))]
    rw [integral_add (il.const_mul _) (ie.const_mul _), integral_const_mul, integral_const_mul]
  -- a integração por partes
  have hW : ∀ μ, ContDiff ℝ 1 fun y => ∑ ν, a μ ν y • d v ν Psi y := fun μ =>
    ContDiff.sum fun ν _ => (hac μ ν).smul (dPsi ν)
  have hparte : ∀ μ, ∫ x, B (d v μ eta x) (∑ ν, a μ ν x • d v ν Psi x) ∂vol
      = -∫ x, B (eta x) (d v μ (fun y => ∑ ν, a μ ν y • d v ν Psi y) x) ∂vol := by
    intro μ
    have cW := (hW μ).continuous
    have cdW : Continuous (d v μ fun y => ∑ ν, a μ ν y • d v ν Psi y) :=
      (d_lisa v μ (n := 0) (by simpa using hW μ)).continuous
    have sup : ∀ {f g : E → F}, HasCompactSupport f → HasCompactSupport fun x => B (f x) (g x) := by
      intro f g hf
      refine hf.mono fun x hx h0 => hx ?_
      simp only [Function.mem_support, ne_eq] at hx
      simp [h0]
    have h := integral_bilinear_hasLineDerivAt_right_eq_neg_left_of_integrable (μ := vol)
      (f := eta) (f' := d v μ eta) (g := fun y => ∑ ν, a μ ν y • d v ν Psi y)
      (g' := d v μ fun y => ∑ ν, a μ ν y • d v ν Psi y) (v := v μ) (B := B)
      ((bil (deta μ) cW).integrable_of_hasCompactSupport (sup (d_suporte v μ hc)))
      ((bil ceta cdW).integrable_of_hasCompactSupport (sup hc))
      ((bil ceta cW).integrable_of_hasCompactSupport (sup hc))
      (fun x _ => ((h2'.differentiable (by norm_num)) x).hasFDerivAt.hasLineDerivAt _)
      (fun x _ => (((hW μ).differentiable (by norm_num)) x).hasFDerivAt.hasLineDerivAt _)
    rw [h, neg_neg]
  have cW : ∀ μ, Continuous fun y => ∑ ν, a μ ν y • d v ν Psi y := fun μ => (hW μ).continuous
  have cdW : ∀ μ, Continuous (d v μ fun y => ∑ ν, a μ ν y • d v ν Psi y) := fun μ =>
    (d_lisa v μ (n := 0) (by simpa using hW μ)).continuous
  have sup : ∀ {f g : E → F}, HasCompactSupport f → HasCompactSupport fun x => B (f x) (g x) := by
    intro f g hf
    refine hf.mono fun x hx h0 => hx ?_
    simp only [Function.mem_support, ne_eq] at hx
    simp [h0]
  have i1 : ∀ μ, Integrable (fun x => B (d v μ eta x) (∑ ν, a μ ν x • d v ν Psi x)) vol := fun μ =>
    (bil (deta μ) (cW μ)).integrable_of_hasCompactSupport (sup (d_suporte v μ hc))
  have i2 : ∀ μ, Integrable
      (fun x => B (eta x) (d v μ (fun y => ∑ ν, a μ ν y • d v ν Psi y) x)) vol := fun μ =>
    (bil ceta (cdW μ)).integrable_of_hasCompactSupport (sup hc)
  have i3 : Integrable (fun x => B (eta x) (P x (Psi x))) vol :=
    (bil ceta (hPc.clm_apply cPsi)).integrable_of_hasCompactSupport (sup hc)
  have e1 : ∫ x, linear v s a B P Psi eta x ∂vol
      = s * ∑ μ, ∫ x, B (d v μ eta x) (∑ ν, a μ ν x • d v ν Psi x) ∂vol
        - ∫ x, B (eta x) (P x (Psi x)) ∂vol := by
    rw [← integral_finsetSum _ fun μ _ => i1 μ, ← integral_const_mul, ← integral_sub
      ((integrable_finsetSum _ fun μ _ => i1 μ).const_mul s) i3]
    refine integral_congr_ae (Eventually.of_forall fun x => ?_)
    simp only [linear, map_sum, map_smul, smul_eq_mul]
  have e2 : ∫ x, B (eta x) (s • caixa v a Psi x + P x (Psi x)) ∂vol
      = s * ∑ μ, ∫ x, B (eta x) (d v μ (fun y => ∑ ν, a μ ν y • d v ν Psi y) x) ∂vol
        + ∫ x, B (eta x) (P x (Psi x)) ∂vol := by
    rw [← integral_finsetSum _ fun μ _ => i2 μ, ← integral_const_mul, ← integral_add
      ((integrable_finsetSum _ fun μ _ => i2 μ).const_mul s) i3]
    refine integral_congr_ae (Eventually.of_forall fun x => ?_)
    simp only [caixa, map_add, map_smul, map_sum, smul_eq_mul]
  have e3 : ∫ x, linear v s a B P Psi eta x ∂vol
      = -∫ x, B (eta x) (s • caixa v a Psi x + P x (Psi x)) ∂vol := by
    rw [e1, e2]
    simp only [hparte, Finset.sum_neg_distrib]
    ring
  rw [ev, e3]
  have h3 := (((hasDerivAt_id (0 : ℝ)).const_mul 2).mul_const
    (-∫ x, B (eta x) (s • caixa v a Psi x + P x (Psi x)) ∂vol)).add
    ((hasDerivAt_pow 2 (0 : ℝ)).mul_const (∫ x, ell v s a B P eta x ∂vol))
  refine h3.congr_deriv ?_
  norm_num

/-- ★★★★ O PRINCÍPIO DE HAMILTON: `Ψ` é estacionário se, e só se, `s·∂_μ(a^{μν}∂_νΨ) + PΨ = 0` em
    todo ponto. -/
theorem o_principio_de_hamilton (v : Fin 4 → E) (s : ℝ) (a : Fin 4 → Fin 4 → E → ℝ)
    (ha : ∀ μ ν x, a μ ν x = a ν μ x) (hac : ∀ μ ν, ContDiff ℝ 1 (a μ ν))
    (B : F →L[ℝ] F →L[ℝ] ℝ) (hB : ∀ u w, B u w = B w u) (hB0 : ∀ u, B u u = 0 → u = 0)
    (P : E → F →L[ℝ] F) (hPc : Continuous P) (hP : ∀ x u w, B u (P x w) = B w (P x u))
    {Psi : E → F} (h1 : ContDiff ℝ 2 Psi) :
    Estacionario vol (ell v s a B P) Psi ↔ ∀ x, s • caixa v a Psi x + P x (Psi x) = 0 := by
  constructor
  · intro h
    set Z : E → F := fun x => s • caixa v a Psi x + P x (Psi x) with hZ
    have cZ : Continuous Z := by
      have hW : ∀ μ, ContDiff ℝ 1 fun y => ∑ ν, a μ ν y • d v ν Psi y := fun μ =>
        ContDiff.sum fun ν _ => (hac μ ν).smul (d_lisa v ν (n := 1) h1)
      have cc : Continuous (caixa v a Psi) := continuous_finsetSum _ fun μ _ =>
        (d_lisa v μ (n := 0) (by simpa using hW μ)).continuous
      exact (cc.const_smul s).add (hPc.clm_apply h1.continuous)
    have key : ∀ u : F, ∀ x, B u (Z x) = 0 := by
      intro u
      have cf : Continuous fun x => B u (Z x) := (B u).continuous.comp cZ
      have hae : ∀ᵐ x ∂vol, B u (Z x) = 0 := by
        refine ae_eq_zero_of_integral_contDiff_smul_eq_zero cf.locallyIntegrable fun g hg hgc => ?_
        have hc : HasCompactSupport fun x => g x • u := hgc.smul_right
        have he : ContDiff ℝ ∞ fun x => g x • u := hg.smul contDiff_const
        have h2 := (a_primeira_variacao vol v s a ha hac B hB P hPc hP h1 he hc).unique
          (h _ he hc)
        have h3 : ∫ x, B (g x • u) (Z x) ∂vol = 0 := by
          have := h2
          simp only [neg_mul, neg_eq_zero, mul_eq_zero, OfNat.ofNat_ne_zero, false_or] at this
          exact this
        rw [← h3]
        refine integral_congr_ae (Eventually.of_forall fun x => ?_)
        simp
      exact fun x => congrFun ((Continuous.ae_eq_iff_eq vol cf continuous_const).mp hae) x
    exact fun x => hB0 _ (key (Z x) x)
  · intro h eta h2 hc
    have h3 := a_primeira_variacao vol v s a ha hac B hB P hPc hP h1 h2 hc
    simpa only [h, map_zero, integral_zero, mul_zero] using h3

end Abstrato

/-! ## 2. A ação da TGL -/

/-- O produto `Re⟨u, v⟩` como forma bilinear contínua. -/
noncomputable def forma : (H4 → ℂ) →L[ℝ] (H4 → ℂ) →L[ℝ] ℝ :=
  LinearMap.toContinuousLinearMap
    ((LinearMap.toContinuousLinearMap : ((H4 → ℂ) →ₗ[ℝ] ℝ) ≃ₗ[ℝ] _).toLinearMap ∘ₗ
      LinearMap.mk₂ ℝ prod
        (fun u w z => by
          simp only [prod, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun i _ => by simp [add_mul])
        (fun c u z => by
          simp only [prod, Finset.smul_sum]
          exact Finset.sum_congr rfl fun i _ => by simp; ring)
        (fun u w z => by
          simp only [prod, ← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun i _ => by simp; ring)
        (fun c u z => by
          simp only [prod, Finset.smul_sum]
          exact Finset.sum_congr rfl fun i _ => by simp; ring))

theorem forma_apply (u w : H4 → ℂ) : forma u w = prod u w := rfl

theorem prod_simetrico (u w : H4 → ℂ) : prod u w = prod w u :=
  Finset.sum_congr rfl fun i _ => by simp; ring

theorem prod_definido (u : H4 → ℂ) (h : prod u u = 0) : u = 0 := by
  have e : prod u u = ∑ i, Complex.normSq (u i) :=
    Finset.sum_congr rfl fun i _ => by simp [Complex.normSq_apply]
  rw [e, Finset.sum_eq_zero_iff_of_nonneg fun i _ => Complex.normSq_nonneg _] at h
  exact funext fun i => Complex.normSq_eq_zero.mp (h i (Finset.mem_univ i))

/-- `u ↦ M u`, linear contínuo real. -/
noncomputable def aplica : Matrix H4 H4 ℂ →L[ℝ] (H4 → ℂ) →L[ℝ] (H4 → ℂ) :=
  LinearMap.toContinuousLinearMap
    ((LinearMap.toContinuousLinearMap : ((H4 → ℂ) →ₗ[ℝ] (H4 → ℂ)) ≃ₗ[ℝ] _).toLinearMap ∘ₗ
      LinearMap.mk₂ ℝ (fun (M : Matrix H4 H4 ℂ) (u : H4 → ℂ) => M *ᵥ u)
        (fun M N u => add_mulVec M N u) (fun c M u => smul_mulVec c M u)
        (fun M u w => mulVec_add M u w) (fun c M u => mulVec_smul M c u))

theorem aplica_apply (M : Matrix H4 H4 ℂ) (u : H4 → ℂ) : aplica M u = M *ᵥ u := rfl

theorem o_hermitiano_passa {M : Matrix H4 H4 ℂ} (hM : M.IsHermitian) (u w : H4 → ℂ) :
    prod u (M *ᵥ w) = prod w (M *ᵥ u) := by
  have e : ∀ x y : H4 → ℂ, prod x y = (star x ⬝ᵥ y).re := fun x y => by
    simp [prod, dotProduct, Complex.re_sum]
  have h : star (star u ⬝ᵥ (M *ᵥ w)) = star w ⬝ᵥ (M *ᵥ u) := by
    rw [← star_dotProduct, star_mulVec, hM.eq, ← dotProduct_mulVec]
  rw [e, e, ← h, Complex.star_def, Complex.conj_re]

section TGL

variable {N dH : ℕ}
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- O fundo `q` com o campo de fronteira `Ψ(x)` e a sua derivada `∂_μΨ(x)`. -/
noncomputable def comPsi (v : Fin 4 → E) (q : E → Campos N dH) (Psi : E → H4 → ℂ) (x : E) :
    Campos N dH := { q x with Psi := Psi x, dPsi := fun μ => d v μ Psi x }

/-- `√−g·g^{μν}`. -/
noncomputable def peso (q : E → Campos N dH) (μ ν : Fin 4) (x : E) : ℝ :=
  raizG (q x) * gInv (q x) μ ν

/-- O d'Alembertiano `□Ψ = (1/√−g)·∂_μ(√−g·g^{μν}∂_νΨ)`. -/
noncomputable def onda (v : Fin 4 → E) (q : E → Campos N dH) (Psi : E → H4 → ℂ) (x : E) :
    H4 → ℂ := (raizG (q x))⁻¹ • caixa v (peso q) Psi x

/-- `√−g·(−ℒ_φ)`, o termo sem derivadas. -/
noncomputable def potencial (a : Acao dH) (q : E → Campos N dH) (x : E) :
    (H4 → ℂ) →L[ℝ] (H4 → ℂ) := raizG (q x) • aplica (-operadorDoCampo a (q x))

theorem peso_simetrico (q : E → Campos N dH) (μ ν : Fin 4) (x : E) :
    peso q μ ν x = peso q ν μ x := by
  unfold peso gInv
  congr 1
  exact Finset.sum_congr rfl fun a _ => by ring

theorem raizG_pos {q : Campos N dH} (h : q.e.det ≠ 0) : 0 < raizG q :=
  inv_pos.mpr (abs_pos.mpr h)

theorem raizG_lisa {n : WithTop ℕ∞} {q : E → Campos N dH}
    (hq : ∀ i j, ContDiff ℝ n fun x => (q x).e i j) (he : ∀ x, (q x).e.det ≠ 0) :
    ContDiff ℝ n fun x => raizG (q x) := by
  have hdet : ContDiff ℝ n fun x => (q x).e.det := by
    simp only [det_apply']
    exact ContDiff.sum fun σ _ => contDiff_const.mul (contDiff_prod fun i _ => hq _ _)
  have h1 : (fun x => raizG (q x)) = fun x => (Real.sqrt ((q x).e.det ^ 2))⁻¹ :=
    funext fun x => by rw [raizG, Real.sqrt_sq_eq_abs]
  rw [h1]
  refine contDiff_iff_contDiffAt.mpr fun x => ?_
  exact (ContDiffAt.comp (g := Real.sqrt) x (Real.contDiffAt_sqrt (pow_ne_zero 2 (he x)))
    (hdet.pow 2).contDiffAt).inv (Real.sqrt_pos.mpr (by have := he x; positivity)).ne'

theorem o_operador_e_hermitiano (a : Acao dH) (hO : a.O.IsHermitian) (hK : a.K.IsHermitian)
    (q : Campos N dH) : (operadorDoCampo a q).IsHermitian := by
  have h : ∀ (c : ℝ) {M : Matrix H4 H4 ℂ}, M.IsHermitian → (((c : ℝ) : ℂ) • M).IsHermitian := by
    intro c M hM
    rw [IsHermitian, conjTranspose_smul, hM.eq, Complex.star_def, Complex.conj_ofReal]
  exact (((h _ isHermitian_one).add (h _ hO)).add (h _ hK)).neg

/-- O que na densidade não depende de `Ψ`. -/
noncomputable def resto (a : Acao dH) (q : Campos N dH) : ℝ :=
  raizG q * (LMateria a q - 1 / 4 * quadrado q (Phi q) + 1 / (2 * a.kappa ^ 2) * q.R + LModular a q)

/-- ★★ A PARTE DO CAMPO: a densidade completa é o que não depende de `Ψ` mais a densidade quadrática
    com sinal cinético `−1`. -/
theorem a_densidade_se_separa (a : Acao dH) (v : Fin 4 → E) (q : E → Campos N dH)
    (Psi : E → H4 → ℂ) (x : E) :
    densidade a (comPsi v q Psi x)
      = resto a (q x) + ell v (-1) (peso q) forma (potencial a q) Psi x := by
  have h1 := o_operador_e_a_parte_lida a (comPsi v q Psi x)
  have h2 : forma (Psi x) (potencial a q x (Psi x))
      = -(raizG (q x) * media (operadorDoCampo a (comPsi v q Psi x)) (Psi x)) := by
    simp only [potencial, _root_.smul_apply, map_smul, map_neg, _root_.neg_apply, smul_eq_mul,
      forma_apply, aplica_apply, mul_neg]
    rfl
  have h3 : ∑ μ, ∑ ν, peso q μ ν x * forma (d v μ Psi x) (d v ν Psi x)
      = raizG (q x) * ∑ μ, ∑ ν, gInv (q x) μ ν * prod (d v μ Psi x) (d v ν Psi x) := by
    simp only [Finset.mul_sum, peso, forma_apply, mul_assoc]
  unfold ell
  rw [h2, h3]
  change raizG (q x) * (LMateria a (q x) + (-(1 / 4) * quadrado (q x) (Phi (q x))
      - ∑ μ, ∑ ν, gInv (q x) μ ν * prod (d v μ Psi x) (d v ν Psi x)
      - a.mPsi ^ 2 * prod (Psi x) (Psi x) - a.betatgl * media a.K (Psi x))
      + (1 / (2 * a.kappa ^ 2) - 1 / 6 * media a.O (Psi x)) * (q x).R + LModular a (q x)) = _
  change media (operadorDoCampo a (comPsi v q Psi x)) (Psi x)
    = -(a.mPsi ^ 2 * prod (Psi x) (Psi x)) - (q x).R / 6 * media a.O (Psi x)
      - a.betatgl * media a.K (Psi x) at h1
  rw [h1, resto]
  ring

variable [FiniteDimensional ℝ E] [MeasurableSpace E] [BorelSpace E]
variable (vol : Measure E) [vol.IsAddHaarMeasure]

/-- O critério geral, para os dois sinais do termo cinético. -/
theorem estacionario_com_sinal (a : Acao dH) (hO : a.O.IsHermitian) (hK : a.K.IsHermitian)
    (v : Fin 4 → E) {q : E → Campos N dH} (hq : ∀ i j, ContDiff ℝ 1 fun x => (q x).e i j)
    (hR : Continuous fun x => (q x).R) (he : ∀ x, (q x).e.det ≠ 0) (s : ℝ)
    {Psi : E → H4 → ℂ} (hPsi : ContDiff ℝ 2 Psi) :
    Estacionario vol (ell v s (peso q) forma (potencial a q)) Psi
      ↔ ∀ x, s • onda v q Psi x = operadorDoCampo a (q x) *ᵥ Psi x := by
  have hac : ∀ μ ν, ContDiff ℝ 1 (peso q μ ν) := fun μ ν =>
    (raizG_lisa hq he).mul (ContDiff.sum fun b _ => ((hq μ b).mul contDiff_const).mul (hq ν b))
  have hop : Continuous fun x => operadorDoCampo a (q x) := by
    unfold operadorDoCampo
    exact ((continuous_const.add ((Complex.continuous_ofReal.comp (hR.div_const 6)).smul
      continuous_const)).add continuous_const).neg
  have hPc : Continuous (potencial a q) :=
    (raizG_lisa hq he).continuous.smul ((aplica).continuous.comp hop.neg)
  have hP : ∀ x u w, forma u (potencial a q x w) = forma w (potencial a q x u) := by
    intro x u w
    simp only [potencial, _root_.smul_apply, map_smul, forma_apply, aplica_apply]
    rw [o_hermitiano_passa (o_operador_e_hermitiano a hO hK (q x)).neg]
  rw [o_principio_de_hamilton vol v s (peso q) (peso_simetrico q) hac forma prod_simetrico
    prod_definido (potencial a q) hPc hP hPsi]
  refine forall_congr' fun x => ?_
  have hv := (raizG_pos (he x)).ne'
  have e1 : caixa v (peso q) Psi x = raizG (q x) • onda v q Psi x := by
    rw [onda, smul_smul, mul_inv_cancel₀ hv, one_smul]
  have e2 : potencial a q x (Psi x) = -(raizG (q x) • (operadorDoCampo a (q x) *ᵥ Psi x)) := by
    simp only [potencial, _root_.smul_apply, map_neg, _root_.neg_apply, aplica_apply, smul_neg]
  rw [e1, e2, smul_comm s, ← smul_neg, ← smul_add, smul_eq_zero_iff_right hv, ← sub_eq_add_neg,
    sub_eq_zero]

/-- Para a variação em `Ψ`, a ação completa e a sua parte de campo são a mesma. -/
theorem a_acao_so_ve_a_parte_do_campo (a : Acao dH) (v : Fin 4 → E) (q : E → Campos N dH)
    (Psi : E → H4 → ℂ) :
    Estacionario vol (fun Phi' x => densidade a (comPsi v q Phi' x)) Psi
      ↔ Estacionario vol (ell v (-1) (peso q) forma (potencial a q)) Psi := by
  have h1 : ∀ eta, variacao vol (fun Phi' x => densidade a (comPsi v q Phi' x)) Psi eta
      = variacao vol (ell v (-1) (peso q) forma (potencial a q)) Psi eta := by
    intro eta
    funext t
    unfold variacao
    refine integral_congr_ae (Eventually.of_forall fun x => ?_)
    simp only [a_densidade_se_separa]
    ring
  simp only [Estacionario, h1]

/-- ★★★★ A EQUAÇÃO DE MOVIMENTO SAI DA AÇÃO: com `O` e `K` hermitianos, moldura inversa `C¹`
    invertível, `R` contínuo e `Ψ` de classe `C²`, `Ψ` torna estacionária a ação `∫√−g·ℒ` da
    Lagrangiana lisa completa se, e só se, em todo ponto `(□ − m² − (R/6)·O)Ψ = betatgl·KΨ`. -/
theorem a_equacao_da_TGL (a : Acao dH) (hO : a.O.IsHermitian) (hK : a.K.IsHermitian)
    (v : Fin 4 → E) {q : E → Campos N dH} (hq : ∀ i j, ContDiff ℝ 1 fun x => (q x).e i j)
    (hR : Continuous fun x => (q x).R) (he : ∀ x, (q x).e.det ≠ 0)
    {Psi : E → H4 → ℂ} (hPsi : ContDiff ℝ 2 Psi) :
    Estacionario vol (fun Phi' x => densidade a (comPsi v q Phi' x)) Psi
      ↔ ∀ x, onda v q Psi x - ((a.mPsi ^ 2 : ℝ) : ℂ) • Psi x
          - (((q x).R / 6 : ℝ) : ℂ) • (a.O *ᵥ Psi x) = ((a.betatgl : ℝ) : ℂ) • (a.K *ᵥ Psi x) := by
  rw [a_acao_so_ve_a_parte_do_campo, estacionario_com_sinal vol a hO hK v hq hR he (-1) hPsi]
  refine forall_congr' fun x => ?_
  rw [operadorDoCampo, neg_mulVec, neg_one_smul, neg_inj, add_mulVec, add_mulVec, smul_mulVec,
    smul_mulVec, smul_mulVec, one_mulVec, sub_sub, sub_eq_iff_eq_add']

/-- ★★★ PAREDE DO SINAL CINÉTICO: com o sinal `+g^{μν}∇_μΨ*∇_νΨ` e os mesmos `−m²`, `−ξR` e
    `−betatgl`, na mesma métrica e com as mesmas hipóteses, a ação dá a equação com o
    d'Alembertiano trocado de sinal, `(□ + m² + (R/6)·O)Ψ = −betatgl·KΨ`. -/
theorem com_o_outro_sinal (a : Acao dH) (hO : a.O.IsHermitian) (hK : a.K.IsHermitian)
    (v : Fin 4 → E) {q : E → Campos N dH} (hq : ∀ i j, ContDiff ℝ 1 fun x => (q x).e i j)
    (hR : Continuous fun x => (q x).R) (he : ∀ x, (q x).e.det ≠ 0)
    {Psi : E → H4 → ℂ} (hPsi : ContDiff ℝ 2 Psi) :
    Estacionario vol (ell v 1 (peso q) forma (potencial a q)) Psi
      ↔ ∀ x, onda v q Psi x + ((a.mPsi ^ 2 : ℝ) : ℂ) • Psi x
          + (((q x).R / 6 : ℝ) : ℂ) • (a.O *ᵥ Psi x)
          = -(((a.betatgl : ℝ) : ℂ) • (a.K *ᵥ Psi x)) := by
  rw [estacionario_com_sinal vol a hO hK v hq hR he 1 hPsi]
  refine forall_congr' fun x => ?_
  rw [operadorDoCampo, neg_mulVec, one_smul, add_mulVec, add_mulVec, smul_mulVec, smul_mulVec,
    smul_mulVec, one_mulVec, eq_neg_iff_add_eq_zero, eq_neg_iff_add_eq_zero]
  exact Eq.congr (by abel) rfl

/-- ★★★ A GEOMETRIA LÊ A ONDA: para `betatgl > 0` e com as hipóteses de `a_equacao_da_TGL`, sobre
    as soluções, `⟨Ψ, g⁴Ψ⟩ = |□Ψ|² + betatgl²·|Ψ|²`, com `g = √|ℒ_φ|` radicalizado pelo piso. -/
theorem a_geometria_le_a_onda (a : Acao dH) (hb : 0 < a.betatgl) (hO : a.O.IsHermitian)
    (hK : a.K.IsHermitian) (v : Fin 4 → E) {q : E → Campos N dH}
    (hq : ∀ i j, ContDiff ℝ 1 fun x => (q x).e i j) (hR : Continuous fun x => (q x).R)
    (he : ∀ x, (q x).e.det ≠ 0) {Psi : E → H4 → ℂ} (hPsi : ContDiff ℝ 2 Psi)
    (hs : Estacionario vol (fun Phi' x => densidade a (comPsi v q Phi' x)) Psi) (x : E) :
    media (geometria a (q x) ^ 4) (Psi x)
      = prod (onda v q Psi x) (onda v q Psi x) + a.betatgl ^ 2 * prod (Psi x) (Psi x) := by
  rw [a_acao_so_ve_a_parte_do_campo, estacionario_com_sinal vol a hO hK v hq hR he (-1) hPsi] at hs
  have hH := o_operador_e_hermitiano a hO hK (q x)
  have h1 : onda v q Psi x = -(operadorDoCampo a (q x) *ᵥ Psi x) := by
    rw [← hs x, neg_one_smul, neg_neg]
  have h2 : prod (onda v q Psi x) (onda v q Psi x)
      = prod (Psi x) (operadorDoCampo a (q x) *ᵥ (operadorDoCampo a (q x) *ᵥ Psi x)) := by
    rw [h1, o_hermitiano_passa hH]
    simp [prod]
  rw [h2, geometria, a_quarta_potencia hb, hH.eq, media, add_mulVec, ← mulVec_mulVec, smul_mulVec,
    one_mulVec]
  simp only [prod, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul, mul_add, Complex.add_re, Complex.star_def,
    Complex.mul_re, Complex.mul_im, Complex.conj_re, Complex.conj_im, Complex.ofReal_re,
    Complex.ofReal_im]
  ring

end TGL

end TGLExt.AEquacaoDoCampoDaFronteira
