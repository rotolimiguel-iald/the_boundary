/-
  A VARIAÇÃO NA MÉTRICA
  =====================
  O princípio de ação para a métrica com um coeficiente VARIÁVEL na frente da curvatura:

      S[g] = ∫ √|g|·( F(x)·R[g] + ℓ(x, g⁻¹) ),

  onde `R[g]` é o escalar de Ricci da conexão de Levi-Civita da métrica (`escalar`), e não um campo
  dado, e `ℓ` é uma função lisa do ponto e da métrica inversa com gradiente `P = ∂ℓ/∂g⁻¹`
  simétrico e contínuo ao longo de `g` (`Gradiente`): os outros setores.

  * ★★★ `a_primeira_variacao`: para `h` lisa, simétrica e de suporte compacto,
      `δS = ∫ √|g|·⟨g⁻¹hg⁻¹, ½T − F·G − g□F + ∇∇F⟩`, com `T = ℓ·g − 2·∂ℓ/∂g⁻¹`.
    A derivada passa para dentro da integral em teorema, e a borda some em teorema.
  * ★★★★ `a_equacao_da_metrica`: a métrica torna a ação estacionária ⇔ em todo ponto
      `F·G_{ij} + g_{ij}□F − ∇_i∇_jF = ½·T_{ij}`.

  A métrica é lisa, simétrica e não degenerada numa carta inteira (qualquer assinatura; a de Lorentz é
  um caso). A ação é a diferença `S[g + t·h] − S[g]`, que é finita mesmo quando `S[g]` não é.
  [KNOWN]: é a equação de uma teoria escalar-tensorial (Brans e Dicke, 1961). Aqui ela é teorema para
  a curvatura do kernel, com as hipóteses do enunciado: `Metrica g`, `F` lisa e `Gradiente l g P`.
  Sem sorry. `AFronteira` não é tocada.
-/
import TGLExt.AVariacaoDeRicciEDoVolume
import Mathlib.Analysis.Calculus.LineDeriv.IntegrationByParts
import Mathlib.Analysis.Distribution.AEEqOfIntegralContDiff
import Mathlib.Analysis.Calculus.ParametricIntegral

set_option autoImplicit false

namespace TGLExt.AVariacaoNaMetrica

open Matrix Set MeasureTheory Filter Topology
open scoped ContDiff
open ChatgptAudit ChatgptAudit.CurvedConnection ChatgptAudit.MetricVariation
  ChatgptAudit.MetricRicci ChatgptAudit.JointCurvature
open TGLExt.AVariacaoDeRicciEDoVolume

/-! ## 1. Análise: a borda some e a derivada entra na integral -/

/-- ★ SEM BORDA: a integral de uma derivada de suporte compacto é zero. -/
theorem sem_borda {f : (Fin 4 → ℝ) → ℝ} (hf : ContDiff ℝ ∞ f) (hc : HasCompactSupport f) (v : Fin 4 → ℝ) :
    ∫ x, fderiv ℝ f x v = 0 := by
  have hd : Continuous fun x => fderiv ℝ f x v :=
    (hf.continuous_fderiv (by simp)).clm_apply continuous_const
  have hdc : HasCompactSupport fun x => fderiv ℝ f x v :=
    hc.fderiv_apply (𝕜 := ℝ) v
  have h := integral_bilinear_hasLineDerivAt_right_eq_neg_left_of_integrable
    (μ := (volume : Measure (Fin 4 → ℝ))) (f := fun _ => (1 : ℝ)) (f' := fun _ => (0 : ℝ))
    (g := f) (g' := fun x => fderiv ℝ f x v) (v := v) (B := ContinuousLinearMap.mul ℝ ℝ)
    (by simp)
    (by simpa using hd.integrable_of_hasCompactSupport hdc)
    (by simpa using hf.continuous.integrable_of_hasCompactSupport hc)
    (fun x _ => by simpa using (hasFDerivAt_const (1 : ℝ) x).hasLineDerivAt v)
    (fun x _ => ((hf.differentiable (by simp)) x).hasFDerivAt.hasLineDerivAt v)
  simpa using h

/-- ★★ A DERIVADA ENTRA NA INTEGRAL, para uma família lisa que só muda dentro de um compacto. -/
theorem derivada_sob_a_integral {D : ℝ × (Fin 4 → ℝ) → ℝ} {W : Set (ℝ × (Fin 4 → ℝ))} (hW : IsOpen W)
    (hD : ContDiffOn ℝ ∞ D W) {K : Set (Fin 4 → ℝ)} (hK : IsCompact K) (h0 : ∀ x, ((0 : ℝ), x) ∈ W)
    (hoff : ∀ t : ℝ, ∀ x ∉ K, (t, x) ∈ W ∧ D (t, x) = D (0, x)) {D' : (Fin 4 → ℝ) → ℝ}
    (hD' : ∀ x, HasDerivAt (fun t => D (t, x)) (D' x) 0) :
    HasDerivAt (fun t : ℝ => ∫ x, (D (t, x) - D (0, x))) (∫ x, D' x) 0 := by
  -- a derivada no tempo
  set P : ℝ × (Fin 4 → ℝ) → ℝ := fun z => fderiv ℝ D z (1, 0) with hP
  have cP : ContinuousOn P W :=
    ((hD.continuousOn_fderiv_of_isOpen hW (by simp)).clm_apply continuousOn_const)
  have hder : ∀ t x, (t, x) ∈ W → HasDerivAt (fun s => D (s, x)) (P (t, x)) t := by
    intro t x hz
    have h1 := (hD.contDiffAt (hW.mem_nhds hz)).differentiableAt (by simp)
    have h2 := h1.hasFDerivAt.comp_hasDerivAt t ((hasDerivAt_id t).prodMk (hasDerivAt_const t x))
    simpa only [Function.comp_def, id_eq] using h2
  -- um tubo em torno de `t = 0`
  obtain ⟨u, v, hu, -, h0u, hKv, huv⟩ := generalized_tube_lemma (isCompact_singleton (x := (0 : ℝ)))
    hK hW (by rintro ⟨t, x⟩ ⟨ht, -⟩; obtain rfl : t = 0 := ht; exact h0 x)
  obtain ⟨ε, hε, hball⟩ := Metric.isOpen_iff.mp hu 0 (h0u rfl)
  have hIcc : Icc (-(ε / 2)) (ε / 2) ⊆ u := fun t ht => hball (by
    rw [Metric.mem_ball, Real.dist_eq, sub_zero, abs_lt]
    constructor <;> linarith [ht.1, ht.2])
  have hWt : ∀ t ∈ Icc (-(ε / 2)) (ε / 2), ∀ x, (t, x) ∈ W := by
    intro t ht x
    by_cases hx : x ∈ K
    · exact huv ⟨hIcc ht, hKv hx⟩
    · exact (hoff t x hx).1
  obtain ⟨C, hC⟩ := (isCompact_Icc.prod hK).exists_bound_of_continuousOn
    (cP.mono fun z hz => hWt z.1 hz.1 z.2 : ContinuousOn P (Icc (-(ε / 2)) (ε / 2) ×ˢ K))
  have hs : Icc (-(ε / 2)) (ε / 2) ∈ 𝓝 (0 : ℝ) := Icc_mem_nhds (by linarith) (by linarith)
  have h0I : (0 : ℝ) ∈ Icc (-(ε / 2)) (ε / 2) := mem_of_mem_nhds hs
  have ct : ∀ t ∈ Icc (-(ε / 2)) (ε / 2), Continuous fun x => D (t, x) := fun t ht =>
    hD.continuousOn.comp_continuous (by fun_prop) (hWt t ht)
  have hzero : ∀ t ∈ Icc (-(ε / 2)) (ε / 2), ∀ x ∉ K, P (t, x) = 0 := by
    intro t ht x hx
    have h1 := hder t x (hWt t ht x)
    have h2 : (fun s => D (s, x)) = fun _ => D (0, x) := funext fun s => (hoff s x hx).2
    rw [h2] at h1
    exact h1.unique (hasDerivAt_const t _)
  have key := (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := (volume : Measure (Fin 4 → ℝ)))
    (F := fun t x => D (t, x) - D (0, x)) (F' := fun t x => P (t, x)) (x₀ := (0 : ℝ))
    (bound := K.indicator fun _ => C) hs
    (Filter.mem_of_superset hs fun t ht => ((ct t ht).sub (ct 0 h0I)).aestronglyMeasurable)
    (by simp)
    ((cP.comp_continuous (by fun_prop) (hWt 0 h0I)).aestronglyMeasurable)
    (Eventually.of_forall fun x t ht => by
      by_cases hx : x ∈ K
      · rw [indicator_of_mem hx]; exact hC (t, x) ⟨ht, hx⟩
      · rw [indicator_of_notMem hx, hzero t ht x hx, norm_zero])
    ((integrable_indicator_iff hK.measurableSet).mpr
      (integrableOn_const (hs := hK.measure_lt_top.ne)))
    (Eventually.of_forall fun x t ht => (hder t x (hWt t ht x)).sub_const _)).2
  have e : D' = fun x => P (0, x) := funext fun x => (hD' x).unique (hder 0 x (h0 x))
  rw [e]
  exact key

/-! ## 2. A ação -/

/-- As dezesseis entradas da métrica inversa. -/
abbrev Entradas := Fin 4 → Fin 4 → ℝ

/-- A contração `A^{ij}B_{ij}`. -/
def contr (A B : Tensor4) : ℝ := ∑ i, ∑ j, A i j * B i j

theorem contr_add (A B C : Tensor4) : contr A (B + C) = contr A B + contr A C := by
  simp only [contr, Matrix.add_apply, mul_add, Finset.sum_add_distrib]

theorem contr_sub (A B C : Tensor4) : contr A (B - C) = contr A B - contr A C := by
  simp only [contr, Matrix.sub_apply, mul_sub, Finset.sum_sub_distrib]

theorem contr_smul (c : ℝ) (A B : Tensor4) : contr A (c • B) = c * contr A B := by
  simp only [contr, Matrix.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

theorem smul_contr (c : ℝ) (A B : Tensor4) : contr (c • A) B = c * contr A B := by
  simp only [contr, Matrix.smul_apply, smul_eq_mul, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

theorem contr_traco (A B : Tensor4) : contr A B = trace (A * Bᵀ) := by
  simp only [contr, trace, diag, Matrix.mul_apply, transpose_apply]

/-- O escalar de Ricci da métrica. -/
noncomputable def escalar (g : TensorField4) (x : Coordinate4) : ℝ :=
  coordinateScalarCurvature (inversa g) (lc g) x

/-- O tensor de Einstein `G = Ric − ½R·g` da métrica. -/
noncomputable def einstein (g : TensorField4) (x : Coordinate4) : Tensor4 :=
  geometricEinsteinTensor g (inversa g) (lc g) x

/-- `□F = g^{ij}∇_i∇_jF`. -/
noncomputable def caixa (g : TensorField4) (F : Coordinate4 → ℝ) (x : Coordinate4) : ℝ :=
  contr (inversa g x) (hess g F x)

/-- A densidade `√|g|·(F·R + ℓ(x, g⁻¹))`. -/
noncomputable def dens (F : Coordinate4 → ℝ) (l : Coordinate4 → Entradas → ℝ) (g : TensorField4)
    (x : Coordinate4) : ℝ := raiz g x * (F x * escalar g x + l x fun i j => inversa g x i j)

/-- A ação relativa `S[g + t·h] − S[g]`. -/
noncomputable def acao (F : Coordinate4 → ℝ) (l : Coordinate4 → Entradas → ℝ) (g h : TensorField4)
    (t : ℝ) : ℝ := ∫ x, (dens F l (metricPerturbation g h t) x - dens F l g x)

/-- Variação admissível da métrica: lisa, simétrica, de suporte compacto. -/
structure Variacao (h : TensorField4) : Prop where
  lisa : SmoothMatrixOn univ h
  sim : ∀ x, (h x)ᵀ = h x
  sup : ∀ i j, HasCompactSupport fun x => h x i j

/-- A métrica torna a ação estacionária. -/
def Estacionaria (F : Coordinate4 → ℝ) (l : Coordinate4 → Entradas → ℝ) (g : TensorField4) : Prop :=
  ∀ h, Variacao h → HasDerivAt (acao F l g h) 0 0

/-- `P = ∂ℓ/∂g⁻¹` ao longo de `g`: simétrico, contínuo, e dá a derivada de `ℓ` nas direções
    simétricas. -/
structure Gradiente (l : Coordinate4 → Entradas → ℝ) (g P : TensorField4) : Prop where
  lisa : ContDiff ℝ ∞ fun p : Coordinate4 × Entradas => l p.1 p.2
  sim : ∀ x, (P x)ᵀ = P x
  cont : ∀ i j, Continuous fun x => P x i j
  der : ∀ x (M : Tensor4), Mᵀ = M →
    HasDerivAt (fun t : ℝ => l x fun i j => inversa g x i j + t * M i j) (contr M (P x)) 0

/-- O tensor de energia `T_{ij} = ℓ·g_{ij} − 2·∂ℓ/∂g^{ij}`. -/
noncomputable def energia (l : Coordinate4 → Entradas → ℝ) (g P : TensorField4) (x : Coordinate4) :
    Tensor4 := (l x fun i j => inversa g x i j) • g x - (2 : ℝ) • P x

/-- O lado geométrico `F·G + g·□F − ∇∇F`. -/
noncomputable def geometrico (F : Coordinate4 → ℝ) (g : TensorField4) (x : Coordinate4) : Tensor4 :=
  F x • einstein g x + caixa g F x • g x - hess g F x

/-- O que sobra na ação quando a métrica varia: `½T − (F·G + g□F − ∇∇F)`. -/
noncomputable def sobra (F : Coordinate4 → ℝ) (l : Coordinate4 → Entradas → ℝ) (g P : TensorField4)
    (x : Coordinate4) : Tensor4 := (1 / 2 : ℝ) • energia l g P x - geometrico F g x

/-! ## 3. A variação em cada ponto -/

variable {F : Coordinate4 → ℝ} {l : Coordinate4 → Entradas → ℝ} {g h P : TensorField4}

/-- A regra da cadeia para `ℓ(x, (g + t·h)⁻¹)`. -/
theorem o_resto_varia (hg : Metrica g) (hl : Gradiente l g P) (hs : ∀ x, (h x)ᵀ = h x)
    (x : Coordinate4) :
    HasDerivAt (fun t : ℝ => l x fun i j => inversa (metricPerturbation g h t) x i j)
      (-contr (inversa g x * h x * inversa g x) (P x)) 0 := by
  have hd : Differentiable ℝ (l x) :=
    (hl.lisa.comp (contDiff_const.prodMk contDiff_id : ContDiff ℝ ∞ fun G : Entradas => (x, G))).differentiable
      (by simp)
  have hpath : ∀ (Q : ℝ → Entradas) (Q' : Entradas), (∀ i j, HasDerivAt (fun r => Q r i j) (Q' i j) 0) →
      HasDerivAt (fun r => l x (Q r)) (fderiv ℝ (l x) (Q 0) Q') 0 := fun Q Q' hQ =>
    (hd (Q 0)).hasFDerivAt.comp_hasDerivAt 0
      (hasDerivAt_pi.mpr fun i => hasDerivAt_pi.mpr fun j => hQ i j)
  set M : Tensor4 := -(inversa g x * h x * inversa g x) with hM
  have hMs : Mᵀ = M := by
    have hi : (inversa g x)ᵀ = inversa g x := hg.inv_sim x
    simp only [hM, transpose_neg, transpose_mul, hi, hs x, mul_assoc]
  have h0 := matrix_inverse_first_variation (g x) (h x) (hg.un x)
  have h1 := hpath (fun t i j => inversa (metricPerturbation g h t) x i j) (fun i j => M i j)
    fun i j => (hasDerivAt_pi.mp (hasDerivAt_pi.mp h0 i)) j
  have h2 := hpath (fun t i j => inversa g x i j + t * M i j) (fun i j => M i j) fun i j => by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (M i j)).const_add (inversa g x i j)
  have e1 : (fun i j => inversa (metricPerturbation g h 0) x i j) = fun i j => inversa g x i j := by
    simp [inversa, metricPerturbation]
  have e2 : (fun i j => inversa g x i j + (0 : ℝ) * M i j) = fun i j => inversa g x i j := by simp
  rw [e1] at h1
  rw [e2] at h2
  rw [h2.unique (hl.der x M hMs)] at h1
  refine h1.congr_deriv ?_
  simp only [hM, contr, Matrix.neg_apply, neg_mul, Finset.sum_neg_distrib]

theorem contr_da_metrica (hg : Metrica g) (x : Coordinate4) :
    contr (inversa g x * h x * inversa g x) (g x) = trace (inversa g x * h x) := by
  rw [contr_traco, hg.sim, mul_assoc]
  exact congrArg trace (by rw [show inversa g x * g x = 1 from hg.esq x, mul_one])

theorem contr_do_reverso (F : Coordinate4 → ℝ) (x : Coordinate4) :
    ∑ k, ∑ j, reverso g h x k j * hess g F x k j
      = contr (inversa g x * h x * inversa g x) (hess g F x) - trace (inversa g x * h x) * caixa g F x := by
  rw [caixa, ← smul_contr]
  simp only [contr, reverso, Matrix.sub_apply, sub_mul, Finset.sum_sub_distrib]

/-- ★★★ A VARIAÇÃO EM CADA PONTO: o que multiplica `h`, mais uma divergência. -/
theorem a_variacao_no_ponto (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P)
    (hh : SmoothMatrixOn univ h) (hs : ∀ x, (h x)ᵀ = h x) (x : Coordinate4) :
    HasDerivAt (fun t => dens F l (metricPerturbation g h t) x)
      (raiz g x * contr (inversa g x * h x * inversa g x) (sobra F l g P x)
        + ∑ k, coordinatePartial (fun y => fluxo g h F y k) x k) 0 := by
  have h1 := a_variacao_do_volume hg h x
  have h2 : HasDerivAt (fun t => escalar (metricPerturbation g h t) x)
      (MetricEinsteinVariation.scalarMetricVariation g h x) 0 :=
    MetricEinsteinVariation.metric_scalar_first_variation univ isOpen_univ g h hg.lisa hh
      (fun x _ => hg.un x) x (mem_univ x)
  have h3 := o_resto_varia hg hl hs x
  have h4 := h1.mul ((h2.const_mul (F x)).add h3)
  refine h4.congr_deriv ?_
  have z1 : raiz (metricPerturbation g h 0) x = raiz g x := by simp [raiz, metricPerturbation]
  have z2 : inversa (metricPerturbation g h 0) = inversa g := by
    funext y; simp [inversa, metricPerturbation]
  have z3 : escalar (metricPerturbation g h 0) x = escalar g x := by
    have : metricPerturbation g h 0 = g := by funext y; simp [metricPerturbation]
    rw [this]
  have hv : MetricEinsteinVariation.scalarMetricVariation g h x
      = -contr (inversa g x * h x * inversa g x) (coordinateRicci (lc g) x)
        + ∑ b, ∑ j, inversa g x b j * ricciVariation (lc g) (dlc g h) x b j := by
    have : MetricEinsteinVariation.scalarMetricVariation g h x
        = ∑ i, ∑ j, ((-inversa g x * h x * inversa g x) i j * coordinateRicci (lc g) x i j
          + inversa g x i j * ricciVariation (lc g) (dlc g h) x i j) := rfl
    rw [this]
    simp only [contr, neg_mul, Matrix.neg_apply, Finset.sum_add_distrib, Finset.sum_neg_distrib]
  rw [palatini_com_coeficiente hg hh hs hF x, contr_do_reverso, z1, hv]
  change 1 / 2 * raiz g x * trace (inversa g x * h x) * (F x * escalar (metricPerturbation g h 0) x
    + l x fun i j => inversa (metricPerturbation g h 0) x i j) + _ = _
  rw [z2, z3]
  have e : sobra F l g P x = (1 / 2 * (l x fun i j => inversa g x i j)) • g x - P x
      - F x • coordinateRicci (lc g) x + (F x * escalar g x / 2) • g x - caixa g F x • g x
      + hess g F x := by
    simp only [sobra, energia, geometrico, einstein, geometricEinsteinTensor, escalar]
    module
  rw [e]
  simp only [contr_add, contr_sub, contr_smul, contr_da_metrica hg]
  ring

/-! ## 4. A lisura conjunta em `(t, x)` -/

/-- A curvatura de Ricci de uma família conjunta lisa é conjunta lisa. -/
theorem ricci_conjunto {W : Set ParameterSpace} (hW : IsOpen W) {G : ℝ → ConnectionField4}
    (hG : JointSmoothConnectionOn W G) (b j : Fin 4) :
    ContDiffOn ℝ ∞ (fun z : ParameterSpace => coordinateRicci (G z.1) z.2 b j) W := by
  have hjet : ∀ i j a b, ContDiffOn ℝ ∞
      (fun z : ParameterSpace => connectionFirstJet (G z.1) z.2 i j a b) W := by
    intro i j a b
    refine (joint_partial_smooth W hW _ (hG j a b) (0, Pi.single i 1)).congr fun z hz => ?_
    exact space_slice_partial (fun w => G w.1 w.2 j a b) z.1 z.2
      (((hG j a b z hz).contDiffAt (hW.mem_nhds hz)).differentiableAt (by simp)) i
  unfold coordinateRicci coordinateCurvature connectionCurvatureJet
  simp only [Matrix.add_apply, Matrix.sub_apply, Matrix.mul_apply]
  exact ContDiffOn.sum fun a _ => (((hjet a j a b).sub (hjet j a a b)).add
    (ContDiffOn.sum fun m _ => (hG a a m).mul (hG j m b))).sub
    (ContDiffOn.sum fun m _ => (hG j a m).mul (hG a m b))

theorem dens_conjunta (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P)
    (hh : SmoothMatrixOn univ h) :
    ContDiffOn ℝ ∞ (fun z : ParameterSpace => dens F l (metricPerturbation g h z.1) z.2)
      (metricNonsingularDomain univ g h) := by
  set W := metricNonsingularDomain univ g h with hWd
  have hW : IsOpen W := metric_nonsingular_domain_open univ isOpen_univ g h hg.lisa hh
  have hA : JointSmoothMatrixOn W (metricJointField g h) := fun i j =>
    (metric_joint_field_smooth univ g h hg.lisa hh i j).mono fun z _ => mem_univ z.2
  have hd := joint_matrix_determinant_smooth W _ hA
  have hi := joint_matrix_inverse_smooth W _ hA fun z hz => hz.2
  have hr : ContDiffOn ℝ ∞ (fun z : ParameterSpace => raiz (metricPerturbation g h z.1) z.2) W := by
    intro z hz
    have h1 := (hd z hz).contDiffAt (hW.mem_nhds hz)
    have h2 : ContDiffAt ℝ ∞ (fun z => |(metricJointField g h z).det|) z :=
      ContDiffAt.comp (g := fun y : ℝ => |y|) z (contDiffAt_abs hz.2) h1
    exact (h2.sqrt (abs_ne_zero.mpr hz.2)).contDiffWithinAt
  have hR : ContDiffOn ℝ ∞ (fun z : ParameterSpace => escalar (metricPerturbation g h z.1) z.2) W :=
    ContDiffOn.sum (s := Finset.univ) fun i _ => ContDiffOn.sum (s := Finset.univ) fun j _ =>
      (hi i j).mul (ricci_conjunto hW (perturbed_levi_civita_joint_smooth univ isOpen_univ g h hg.lisa hh) i j)
  have hL : ContDiffOn ℝ ∞ (fun z : ParameterSpace =>
      l z.2 fun i j => inversa (metricPerturbation g h z.1) z.2 i j) W := by
    have h1 : ContDiffOn ℝ ∞ (fun z : ParameterSpace =>
        ((z.2, fun i j => inversa (metricPerturbation g h z.1) z.2 i j) : Coordinate4 × Entradas)) W :=
      contDiffOn_snd.prodMk (contDiffOn_pi.mpr fun i => contDiffOn_pi.mpr fun j => hi i j)
    exact hl.lisa.comp_contDiffOn h1
  exact hr.mul (((hF.comp_contDiffOn contDiffOn_snd).mul hR).add hL)

/-! ## 5. Fora do suporte nada muda -/

/-- O suporte compacto da variação. -/
def suporte (h : TensorField4) : Set Coordinate4 := ⋃ i, ⋃ j, tsupport fun x => h x i j

theorem Variacao.compacto (hh : Variacao h) : IsCompact (suporte h) :=
  isCompact_iUnion fun i => isCompact_iUnion fun j => hh.sup i j

theorem fora {x : Coordinate4} (hx : x ∉ suporte h) : h x = 0 := by
  ext i j
  have : x ∉ tsupport fun x => h x i j := fun hc => hx (mem_iUnion.mpr ⟨i, mem_iUnion.mpr ⟨j, hc⟩⟩)
  exact image_eq_zero_of_notMem_tsupport (f := fun x => h x i j) this

theorem lc_congr {U : Set Coordinate4} (hU : IsOpen U) {g' : TensorField4} (he : EqOn g' g U) :
    EqOn (lc g') (lc g) U := by
  intro x hx
  unfold lc leviCivitaField inversa
  rw [he hx, tensorFieldJet_congr_on U hU g' g he x hx]

theorem escalar_congr {U : Set Coordinate4} (hU : IsOpen U) {g' : TensorField4} (he : EqOn g' g U) :
    EqOn (escalar g') (escalar g) U := by
  intro x hx
  have h1 := lc_congr hU he
  have hj : connectionFirstJet (lc g') x = connectionFirstJet (lc g) x := by
    funext i j
    exact congrFun (tensorFieldJet_congr_on U hU (fun y => lc g' y j) (fun y => lc g y j)
      (fun y hy => congrFun (h1 hy) j) x hx) i
  unfold escalar coordinateScalarCurvature coordinateRicci coordinateCurvature inversa
  rw [he hx, hj, h1 hx]

theorem dens_fora (hh : Variacao h) (t : ℝ) {x : Coordinate4} (hx : x ∉ suporte h) :
    dens F l (metricPerturbation g h t) x = dens F l g x := by
  have hU : IsOpen (suporte h)ᶜ := hh.compacto.isClosed.isOpen_compl
  have he : EqOn (metricPerturbation g h t) g (suporte h)ᶜ := fun y hy => by
    simp [metricPerturbation, fora hy]
  unfold dens raiz inversa
  rw [escalar_congr hU he hx, he hx]

theorem fluxo_fora (hh : Variacao h) (F : Coordinate4 → ℝ) (k : Fin 4) {x : Coordinate4}
    (hx : x ∉ suporte h) : fluxo g h F x k = 0 := by
  have hU : IsOpen (suporte h)ᶜ := hh.compacto.isClosed.isOpen_compl
  have hj : tensorFieldJet h x = 0 := by
    rw [tensorFieldJet_congr_on _ hU h (fun _ => 0) (fun y hy => fora hy) x hx]
    exact constant_metric_jet 0 x
  have hz : ∀ i, lowerChristoffelJet (0 : Fin 4 → Tensor4) i = 0 := fun i => by
    ext a b; simp [lowerChristoffelJet]
  have hd : dlc g h x = 0 := by
    funext i
    unfold dlc
    rw [metric_connection_variation_formula, hj, fora hx, hz]
    simp
  simp [fluxo, vetor, reverso, hd, fora hx]

/-! ## 6. A primeira variação -/

theorem hess_lisa (hg : Metrica g) (hF : ContDiff ℝ ∞ F) : SmoothMatrixOn univ (hess g F) :=
  fun k j => (parcial_lisa (parcial_lisa hF j) k).contDiffOn.sub
    (ContDiffOn.sum fun m _ => (hg.lc_lisa k m j).mul (parcial_lisa hF m).contDiffOn)

theorem caixa_lisa (hg : Metrica g) (hF : ContDiff ℝ ∞ F) : ContDiffOn ℝ ∞ (caixa g F) univ :=
  ContDiffOn.sum (s := Finset.univ) fun i _ => ContDiffOn.sum (s := Finset.univ) fun j _ =>
    (hg.inv_lisa i j).mul (hess_lisa hg hF i j)

theorem einstein_liso (hg : Metrica g) : SmoothMatrixOn univ (einstein g) :=
  geometric_einstein_smooth univ isOpen_univ g (inversa g) (lc g) hg.lisa hg.inv_lisa hg.lc_lisa

theorem sobra_continua (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P) (i j : Fin 4) :
    Continuous fun x => sobra F l g P x i j := by
  have c1 : ∀ {f : Coordinate4 → ℝ}, ContDiffOn ℝ ∞ f univ → Continuous f := fun hf =>
    (contDiffOn_univ.mp hf).continuous
  have c2 : Continuous fun x => l x fun i j => inversa g x i j :=
    hl.lisa.continuous.comp (continuous_id.prodMk
      (continuous_pi fun i => continuous_pi fun j => c1 (hg.inv_lisa i j)))
  have c3 : Continuous fun x => energia l g P x i j :=
    (c2.mul (c1 (hg.lisa i j))).sub (continuous_const.mul (hl.cont i j))
  have c4 : Continuous fun x => geometrico F g x i j :=
    ((hF.continuous.mul (c1 (einstein_liso hg i j))).add
      ((c1 (caixa_lisa hg hF)).mul (c1 (hg.lisa i j)))).sub (c1 (hess_lisa hg hF i j))
  exact (continuous_const.mul c3).sub c4

/-- ★★★ A PRIMEIRA VARIAÇÃO DA AÇÃO NA MÉTRICA, com a derivada dentro da integral e sem borda. -/
theorem a_primeira_variacao (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P)
    (hh : Variacao h) :
    HasDerivAt (acao F l g h)
      (∫ x, raiz g x * contr (inversa g x * h x * inversa g x) (sobra F l g P x)) 0 := by
  have hz : metricPerturbation g h 0 = g := by funext y; simp [metricPerturbation]
  have key := derivada_sob_a_integral
    (D := fun z : ParameterSpace => dens F l (metricPerturbation g h z.1) z.2)
    (metric_nonsingular_domain_open univ isOpen_univ g h hg.lisa hh.lisa)
    (dens_conjunta hg hF hl hh.lisa) hh.compacto
    (fun x => metric_zero_in_domain univ g h x (mem_univ x) (hg.un x))
    (fun t x hx => ⟨⟨mem_univ x, by
        change (g x + t • h x).det ≠ 0
        rw [fora hx, smul_zero, add_zero]; exact hg.reg x⟩, by
        change dens F l (metricPerturbation g h t) x = dens F l (metricPerturbation g h 0) x
        rw [dens_fora hh t hx, hz]⟩)
    (fun x => a_variacao_no_ponto hg hF hl hh.lisa hh.sim x)
  have e1 : acao F l g h = fun t => ∫ x, (dens F l (metricPerturbation g h t) x
      - dens F l (metricPerturbation g h 0) x) := by rw [hz]; rfl
  rw [e1]
  refine key.congr_deriv ?_
  -- a borda some
  have cf := fun k => fluxo_liso hg hh.lisa hF k
  have sf : ∀ k, HasCompactSupport fun x => fluxo g h F x k := fun k =>
    HasCompactSupport.intro hh.compacto fun x hx => fluxo_fora hh F k hx
  have i1 : ∀ k, Integrable fun x => coordinatePartial (fun y => fluxo g h F y k) x k := fun k =>
    (parcial_lisa (cf k) k).continuous.integrable_of_hasCompactSupport
      ((sf k).fderiv_apply (𝕜 := ℝ) (Pi.single k 1))
  have c1 : ∀ {f : Coordinate4 → ℝ}, ContDiffOn ℝ ∞ f univ → Continuous f := fun hf =>
    (contDiffOn_univ.mp hf).continuous
  have hGhG := SmoothMatrixOn.mul univ _ _ (SmoothMatrixOn.mul univ _ _ hg.inv_lisa hh.lisa) hg.inv_lisa
  have i2 : Integrable fun x => raiz g x * contr (inversa g x * h x * inversa g x) (sobra F l g P x) := by
    refine Continuous.integrable_of_hasCompactSupport (hg.raiz_lisa.continuous.mul
      (continuous_finsetSum _ fun i _ => continuous_finsetSum _ fun j _ =>
        (c1 (hGhG i j)).mul (sobra_continua hg hF hl i j))) ?_
    refine HasCompactSupport.intro hh.compacto fun x hx => ?_
    simp [contr, fora hx]
  have b0 : ∑ k, ∫ x, coordinatePartial (fun y => fluxo g h F y k) x k = 0 :=
    Finset.sum_eq_zero fun k _ => sem_borda (cf k) (sf k) (Pi.single k 1)
  rw [integral_add i2 (integrable_finsetSum _ fun k _ => i1 k), integral_finsetSum _ fun k _ => i1 k,
    b0, add_zero]

/-! ## 7. A equação da métrica -/

theorem hess_simetrica (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (x : Coordinate4) :
    (hess g F x)ᵀ = hess g F x := by
  ext k j
  simp only [transpose_apply, hess]
  rw [coordinate_partials_commute F x hF.contDiffAt j k]
  congr 1
  exact Finset.sum_congr rfl fun m _ => by rw [hg.lc_torcao x j m k]

theorem einstein_simetrico (hg : Metrica g) (x : Coordinate4) : (einstein g x)ᵀ = einstein g x :=
  geometric_einstein_symmetric univ isOpen_univ g (inversa g) (lc g) hg.lisa hg.lc_lisa hg.lc_compativel
    (fun x _ i j l => hg.lc_torcao x i l j) x (mem_univ x) (hg.sim x) (hg.esq x)

theorem sobra_simetrica (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P)
    (x : Coordinate4) : (sobra F l g P x)ᵀ = sobra F l g P x := by
  simp only [sobra, energia, geometrico, transpose_sub, transpose_add, transpose_smul,
    hess_simetrica hg hF, einstein_simetrico hg, hg.sim, hl.sim]

/-- O lema fundamental: se a primeira variação se anula para toda `h` simétrica, a sobra é zero. -/
theorem a_sobra_se_anula (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P)
    (hz : ∀ h, Variacao h →
      ∫ x, raiz g x * contr (inversa g x * h x * inversa g x) (sobra F l g P x) = 0) (x : Coordinate4) :
    sobra F l g P x = 0 := by
  ext i j
  set S : Tensor4 := Matrix.single i j 1 + Matrix.single j i 1 with hS
  have hSs : Sᵀ = S := by simp [hS, add_comm]
  have hcS : ∀ B : Tensor4, contr S B = B i j + B j i := by
    intro B
    simp only [contr, hS, Matrix.add_apply, Matrix.single_apply, add_mul, Finset.sum_add_distrib,
      ite_mul, one_mul, zero_mul]
    simp [ite_and]
  have c1 : ∀ {f : Coordinate4 → ℝ}, ContDiffOn ℝ ∞ f univ → Continuous f := fun hf =>
    (contDiffOn_univ.mp hf).continuous
  have cf : Continuous fun x => raiz g x * contr S (sobra F l g P x) :=
    hg.raiz_lisa.continuous.mul (continuous_finsetSum _ fun a _ => continuous_finsetSum _ fun b _ =>
      continuous_const.mul (sobra_continua hg hF hl a b))
  have hSl : SmoothMatrixOn univ (fun _ : Coordinate4 => S) := fun _ _ => contDiffOn_const
  have hgSg := SmoothMatrixOn.mul univ _ _ (SmoothMatrixOn.mul univ _ _ hg.lisa hSl) hg.lisa
  have hae : ∀ᵐ y ∂(volume : Measure Coordinate4), raiz g y * contr S (sobra F l g P y) = 0 := by
    refine ae_eq_zero_of_integral_contDiff_smul_eq_zero cf.locallyIntegrable fun φ hφ hφc => ?_
    have hv : Variacao fun y => φ y • (g y * S * g y) := by
      refine ⟨fun a b => hφ.contDiffOn.mul (hgSg a b), fun y => ?_, fun a b => ?_⟩
      · simp only [transpose_smul, transpose_mul, hg.sim, hSs, mul_assoc]
      · exact hφc.mul_right (f' := fun y => (g y * S * g y) a b)
    rw [← hz _ hv]
    refine integral_congr_ae (Eventually.of_forall fun y => ?_)
    have e : inversa g y * (φ y • (g y * S * g y)) * inversa g y = φ y • S := by
      have a1 : inversa g y * g y = 1 := hg.esq y
      have a2 : g y * inversa g y = 1 := hg.dir y
      calc inversa g y * (φ y • (g y * S * g y)) * inversa g y
          = φ y • ((inversa g y * g y) * S * (g y * inversa g y)) := by
            simp only [mul_smul_comm, smul_mul_assoc, mul_assoc]
        _ = φ y • S := by rw [a1, a2, one_mul, mul_one]
    change φ y * _ = raiz g y * _
    rw [e, smul_contr]
    ring
  have h0 := congrFun ((cf.ae_eq_iff_eq volume continuous_const).mp hae) x
  have h1 := (mul_eq_zero.mp h0).resolve_left (hg.raiz_pos x).ne'
  rw [hcS] at h1
  have h2 := congrFun (congrFun (sobra_simetrica hg hF hl x) i) j
  rw [transpose_apply] at h2
  rw [Matrix.zero_apply]
  linarith

/-- ★★★★ A EQUAÇÃO DA MÉTRICA: a métrica torna `∫√|g|·(F·R + ℓ)` estacionária se, e só se, em todo
    ponto `F·G_{ij} + g_{ij}□F − ∇_i∇_jF = ½·T_{ij}`. -/
theorem a_equacao_da_metrica (hg : Metrica g) (hF : ContDiff ℝ ∞ F) (hl : Gradiente l g P) :
    Estacionaria F l g ↔ ∀ x, F x • einstein g x + caixa g F x • g x - hess g F x
      = (1 / 2 : ℝ) • energia l g P x := by
  constructor
  · intro hE x
    have := a_sobra_se_anula hg hF hl
      (fun h hh => (a_primeira_variacao hg hF hl hh).unique (hE h hh)) x
    exact (sub_eq_zero.mp this).symm
  · intro hx h hh
    refine (a_primeira_variacao hg hF hl hh).congr_deriv ?_
    have : ∀ x, sobra F l g P x = 0 := fun x => sub_eq_zero.mpr (hx x).symm
    simp [this, contr]

end TGLExt.AVariacaoNaMetrica
