import TGLExt.OsSaltosNaoAutoadjuntos

/-!
# O semigrupo de Lindblad é positivo: `H` autoadjunto, saltos quaisquer

A positividade da equação mestra em geral: o estado segue estado. Com `G = −iH − ½ ∑ LᴴL` o
gerador é `ρ ↦ Gρ + ρGᴴ + ∑ LρLᴴ`. Somado a `μ⁻¹·GρGᴴ + μ·ρ` ele é a soma de congruências, logo
um mapa positivo; a exponencial de um mapa positivo é positiva; o deslocamento por `μ` sai como
um número positivo; e `μ → ∞` devolve o gerador. A equação mestra e a imagem de Heisenberg vêm de
`TGLExt.ABaseDaConvergencia` e `TGLExt.ANormaPesadaDoEstadoFiel`.

* ★★★ `a_exponencial_da_forma_e_positiva`: `exp(t·𝓜)` leva positivo em positivo em `t ≥ 0`.
* ★★★★ `o_lindblad_e_positivo`: toda solução de `σ' = lind σ` que parte de um positivo fica positiva
  [KNOWN: Gorini–Kossakowski–Sudarshan 1976; Lindblad 1976].
* ★★★ `o_heisenberg_e_positivo`: a imagem dual também.
* ★★★ `o_fiel_continua_fiel`: positivo definido em `0` ⇒ positivo definido em todo `t ≥ 0`.

Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.APositividadeDoLindblad

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OAtratorSemEsconderijo
open TGLExt.ABaseDaConvergencia TGLExt.ANormaPesadaDoEstadoFiel
open scoped ComplexOrder

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-! ## 0. A exponencial num espaço normado -/

section Exponencial

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [CompleteSpace E]

theorem a_serie_da_exponencial (P : E →L[ℝ] E) (t : ℝ) (x : E) :
    HasSum (fun n : ℕ => ((n.factorial : ℝ)⁻¹ * t ^ n) • (P ^ n) x)
      (NormedSpace.exp (t • P) x) := by
  have h1 := NormedSpace.exp_series_hasSum_exp' (𝕂 := ℝ) (t • P)
  have h2 := (ContinuousLinearMap.apply ℝ E x).hasSum h1
  refine h2.congr_fun ?_
  intro n
  change _ = ((n.factorial : ℝ)⁻¹ • (t • P) ^ n) x
  rw [smul_pow, smul_smul]
  rfl

theorem a_exponencial_deslocada (A : E →L[ℝ] E) (t μ : ℝ) (x : E) :
    NormedSpace.exp (t • A) x
      = Real.exp (-(t * μ)) • (NormedSpace.exp (t • (A + μ • ContinuousLinearMap.id ℝ E)) x) := by
  letI : NormedAlgebra ℚ (E →L[ℝ] E) := NormedAlgebra.restrictScalars ℚ ℝ (E →L[ℝ] E)
  have e1 : t • A = t • (A + μ • ContinuousLinearMap.id ℝ E)
      + algebraMap ℝ (E →L[ℝ] E) (-(t * μ)) := by
    rw [Algebra.algebraMap_eq_smul_one]
    have : (1 : E →L[ℝ] E) = ContinuousLinearMap.id ℝ E := rfl
    rw [this]
    module
  have e2 : NormedSpace.exp (t • A) = NormedSpace.exp (t • (A + μ • ContinuousLinearMap.id ℝ E))
      * algebraMap ℝ (E →L[ℝ] E) (NormedSpace.exp (-(t * μ))) := by
    rw [NormedSpace.algebraMap_exp_comm, ← NormedSpace.exp_add_of_commute
      (Algebra.commutes _ _).symm, ← e1]
  rw [e2, Algebra.algebraMap_eq_smul_one, ← Real.exp_eq_exp_ℝ]
  change NormedSpace.exp (t • (A + μ • ContinuousLinearMap.id ℝ E)) (Real.exp (-(t * μ)) • x) = _
  rw [map_smul]

theorem a_exponencial_no_limite (A C : E →L[ℝ] E) (t : ℝ) (x : E) :
    Tendsto (fun μ : ℝ => NormedSpace.exp (t • (A + μ⁻¹ • C)) x) atTop
      (𝓝 (NormedSpace.exp (t • A) x)) := by
  letI : NormedAlgebra ℚ (E →L[ℝ] E) := NormedAlgebra.restrictScalars ℚ ℝ (E →L[ℝ] E)
  have h1 : Tendsto (fun μ : ℝ => μ⁻¹ • C) atTop (𝓝 ((0 : ℝ) • C)) :=
    tendsto_inv_atTop_zero.smul_const _
  rw [zero_smul] at h1
  have h2 := (h1.const_add A).const_smul t
  rw [add_zero] at h2
  exact ((ContinuousLinearMap.apply ℝ E x).continuous.tendsto _).comp h2.exp

theorem a_exponencial_resolve (A : E →L[ℝ] E) (x : E) :
    NormedSpace.exp ((0 : ℝ) • A) x = x ∧
      ∀ s : ℝ, HasDerivAt (fun r : ℝ => NormedSpace.exp (r • A) x)
        (A (NormedSpace.exp (s • A) x)) s := by
  refine ⟨by simp [NormedSpace.exp_zero], fun s => ?_⟩
  have h1 : HasDerivAt (fun u : ℝ => NormedSpace.exp (u • A)) (A * NormedSpace.exp (s • A)) s :=
    hasDerivAt_exp_smul_const' A s
  have h := h1.clm_apply (hasDerivAt_const s x)
  simpa using h

end Exponencial

/-! ## 1. O positivo é fechado e as séries positivas ficam nele -/

theorem o_positivo_e_fechado {α : Type*} {l : Filter α} [l.NeBot] (x : α → Matrix ι ι ℂ)
    (Z : Matrix ι ι ℂ) (hx : ∀ᶠ a in l, (x a).PosSemidef) (h : Tendsto x l (𝓝 Z)) :
    Z.PosSemidef := by
  have hH : Z.IsHermitian := by
    have h1 : Tendsto (fun a => (x a)ᴴ) l (𝓝 Zᴴ) :=
      ((continuous_id.matrix_conjTranspose).tendsto Z).comp h
    refine tendsto_nhds_unique (h1.congr' ?_) h
    filter_upwards [hx] with a ha
    exact ha.1
  refine PosSemidef.of_dotProduct_mulVec_nonneg hH fun v => ?_
  have hc : Continuous fun M : Matrix ι ι ℂ => star v ⬝ᵥ (M *ᵥ v) :=
    continuous_const.dotProduct (continuous_id.matrix_mulVec continuous_const)
  refine ge_of_tendsto ((hc.tendsto Z).comp h) ?_
  filter_upwards [hx] with a ha
  exact ha.dotProduct_mulVec_nonneg v

/-- Um mapa das matrizes que leva positivo em positivo. -/
def Positivo (P : (ι → ι → ℂ) →L[ℝ] (ι → ι → ℂ)) : Prop :=
  ∀ ρ : Matrix ι ι ℂ, ρ.PosSemidef → Matrix.PosSemidef (P ρ : Matrix ι ι ℂ)

theorem potencia_positiva {P : (ι → ι → ℂ) →L[ℝ] (ι → ι → ℂ)} (hP : Positivo P) (n : ℕ) :
    Positivo (P ^ n) := by
  induction n with
  | zero => intro ρ hρ; simpa using hρ
  | succ n ih =>
    intro ρ hρ
    rw [pow_succ']
    exact hP _ (ih ρ hρ)

/-- ★ A exponencial de um mapa positivo é positiva. -/
theorem a_exponencial_de_um_positivo {P : (ι → ι → ℂ) →L[ℝ] (ι → ι → ℂ)} (hP : Positivo P)
    (t : ℝ) (ht : 0 ≤ t) : Positivo (NormedSpace.exp (t • P)) := by
  intro ρ hρ
  refine o_positivo_e_fechado (l := atTop)
    (fun s : Finset ℕ => ((∑ n ∈ s, ((n.factorial : ℝ)⁻¹ * t ^ n) • (P ^ n) (ρ : ι → ι → ℂ) :
      ι → ι → ℂ) : Matrix ι ι ℂ)) _
    (Eventually.of_forall fun s => ?_) (a_serie_da_exponencial P t (ρ : ι → ι → ℂ))
  exact Matrix.posSemidef_sum (R := ℂ) (n := ι) s fun n _ =>
    (potencia_positiva hP n ρ hρ).smul (by positivity : (0 : ℝ) ≤ (n.factorial : ℝ)⁻¹ * t ^ n)

/-! ## 2. O gerador na forma `Gρ + ρGᴴ + ∑ AρAᴴ` -/

/-- `ρ ↦ G ρ + ρ Gᴴ + ∑ₖ A k ρ (A k)ᴴ`. -/
noncomputable def forma (G : Matrix ι ι ℂ) (A : Fin m → Matrix ι ι ℂ) :
    Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun ρ := G * ρ + ρ * Gᴴ + ∑ k, A k * ρ * (A k)ᴴ
  map_add' ρ σ := by
    simp only [Matrix.mul_add, Matrix.add_mul, Finset.sum_add_distrib]
    abel
  map_smul' c ρ := by
    simp only [Matrix.mul_smul, Matrix.smul_mul, RingHom.id_apply, ← Finset.smul_sum, smul_add]

theorem forma_apply (G : Matrix ι ι ℂ) (A : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) :
    forma G A ρ = G * ρ + ρ * Gᴴ + ∑ k, A k * ρ * (A k)ᴴ := rfl

/-- `ρ ↦ G ρ Gᴴ`. -/
noncomputable def cerco (G : Matrix ι ι ℂ) : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun ρ := G * ρ * Gᴴ
  map_add' ρ σ := by simp only [Matrix.mul_add, Matrix.add_mul]
  map_smul' c ρ := by simp only [Matrix.mul_smul, Matrix.smul_mul, RingHom.id_apply]

theorem cerco_apply (G ρ : Matrix ι ι ℂ) : cerco G ρ = G * ρ * Gᴴ := rfl

/-- ★ A conta do passo: `𝓜 + μ⁻¹·GρGᴴ + μ·ρ = μ⁻¹·(G+μ)ρ(G+μ)ᴴ + ∑ AρAᴴ`, que é positivo. -/
theorem o_gerador_mais_o_passo_e_positivo (G : Matrix ι ι ℂ) (A : Fin m → Matrix ι ι ℂ)
    (μ : ℝ) (hμ : 0 < μ) :
    Positivo (continuoDe (forma G A) + μ⁻¹ • continuoDe (cerco G)
      + μ • ContinuousLinearMap.id ℝ (ι → ι → ℂ)) := by
  intro ρ hρ
  have e : ((continuoDe (forma G A) + μ⁻¹ • continuoDe (cerco G)
      + μ • ContinuousLinearMap.id ℝ (ι → ι → ℂ)) ρ : Matrix ι ι ℂ)
      = μ⁻¹ • ((G + (μ : ℂ) • 1) * ρ * (G + (μ : ℂ) • 1)ᴴ) + ∑ k, A k * ρ * (A k)ᴴ := by
    change (G * ρ + ρ * Gᴴ + ∑ k, A k * ρ * (A k)ᴴ) + μ⁻¹ • (G * ρ * Gᴴ) + μ • ρ = _
    have hc : (G + (μ : ℂ) • (1 : Matrix ι ι ℂ))ᴴ = Gᴴ + (μ : ℂ) • 1 := by
      rw [conjTranspose_add, conjTranspose_smul, conjTranspose_one, Complex.star_def,
        Complex.conj_ofReal]
    have h1 : (G + (μ : ℂ) • (1 : Matrix ι ι ℂ)) * ρ * (Gᴴ + (μ : ℂ) • 1)
        = G * ρ * Gᴴ + (μ : ℂ) • (G * ρ + ρ * Gᴴ) + ((μ : ℂ) * (μ : ℂ)) • ρ := by
      simp only [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, Matrix.mul_smul, Matrix.one_mul,
        Matrix.mul_one, smul_add, smul_smul]
      abel
    have r1 : ∀ (a : ℝ) (M : Matrix ι ι ℂ), a • M = (a : ℂ) • M := fun a M => by
      ext i j; simp
    have hμc : (μ : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hμ.ne'
    rw [hc, h1, r1, r1, r1, smul_add, smul_add, smul_smul, smul_smul, Complex.ofReal_inv,
      inv_mul_cancel₀ hμc, one_smul, inv_mul_cancel_left₀ hμc]
    abel
  rw [e]
  refine ((hρ.mul_mul_conjTranspose_same _).smul (inv_nonneg.mpr hμ.le)).add ?_
  exact Matrix.posSemidef_sum _ fun k _ => hρ.mul_mul_conjTranspose_same (A k)

/-- ★★★ `exp(t·𝓜)` leva positivo em positivo, para todo `G` e todos os `A k`, em `t ≥ 0`. -/
theorem a_exponencial_da_forma_e_positiva (G : Matrix ι ι ℂ) (A : Fin m → Matrix ι ι ℂ)
    (t : ℝ) (ht : 0 ≤ t) : Positivo (NormedSpace.exp (t • continuoDe (forma G A))) := by
  intro ρ hρ
  refine o_positivo_e_fechado _ _ ?_
    (a_exponencial_no_limite (continuoDe (forma G A)) (continuoDe (cerco G)) t (ρ : ι → ι → ℂ))
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with μ hμ
  rw [a_exponencial_deslocada _ t μ]
  exact (a_exponencial_de_um_positivo (o_gerador_mais_o_passo_e_positivo G A μ hμ) t ht ρ hρ).smul
    (Real.exp_pos _).le

/-- ★★★ Toda solução de `x' = 𝓜 x` em `[0, ∞)` que parte de um positivo fica positiva. -/
theorem a_solucao_da_forma_e_positiva (G : Matrix ι ι ℂ) (A : Fin m → Matrix ι ι ℂ)
    (x : ℝ → Matrix ι ι ℂ)
    (hx : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => x r p q) (forma G A (x s) p q) s)
    (h0 : (x 0).PosSemidef) (t : ℝ) (ht : 0 ≤ t) : (x t).PosSemidef := by
  obtain ⟨hy0, hyd⟩ := a_exponencial_resolve (continuoDe (forma G A)) (x 0 : ι → ι → ℂ)
  let y : ℝ → Matrix ι ι ℂ := fun s => NormedSpace.exp (s • continuoDe (forma G A)) (x 0)
  have hy : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => y r p q) (forma G A (y s) p q) s :=
    fun s _ => (a_derivada_e_entrada_a_entrada
      (fun r => (y r : ι → ι → ℂ)) (continuoDe (forma G A) (y s)) s).mp (hyd s)
  rw [TGLExt.ACosturaDaEquacaoMestra.a_equacao_linear_tem_no_maximo_uma_solucao
    (forma G A) x y hx hy (show x 0 = y 0 from hy0.symm) t ht]
  exact a_exponencial_da_forma_e_positiva G A t ht _ h0

/-! ## 3. O gerador de Lindblad e o seu dual têm essa forma -/

/-- `G = −iH − ½ ∑ LᴴL`. -/
noncomputable def deriva (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  (-Complex.I) • H - (1 / 2 : ℂ) • ∑ k, (L k)ᴴ * L k

theorem deriva_adj (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ) :
    (deriva H L)ᴴ = Complex.I • H - (1 / 2 : ℂ) • ∑ k, (L k)ᴴ * L k := by
  have hhalf : star (1 / 2 : ℂ) = 1 / 2 := by rw [star_div₀, star_one, star_ofNat]
  unfold deriva
  simp only [conjTranspose_sub, conjTranspose_smul, conjTranspose_sum, conjTranspose_mul,
    conjTranspose_conjTranspose, hH, hhalf, star_neg, Complex.star_def, Complex.conj_I, neg_neg]

theorem o_lindblad_tem_a_forma (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ) :
    lindL H L = forma (deriva H L) L := by
  refine LinearMap.ext fun ρ => ?_
  rw [lindL_apply, forma_apply, deriva_adj H hH L]
  unfold lind deriva geradorDe
  simp only [Finset.sum_sub_distrib, ← Finset.smul_sum, Finset.sum_add_distrib, ← Finset.sum_mul,
    ← Finset.mul_sum, Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul]
  module

theorem o_dual_tem_a_forma (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ) :
    lindDualL H L = forma (deriva H L)ᴴ (fun k => (L k)ᴴ) := by
  refine LinearMap.ext fun X => ?_
  rw [lindDualL_apply, forma_apply, conjTranspose_conjTranspose, deriva_adj H hH L]
  unfold lindDual deriva dualDe
  simp only [Finset.sum_sub_distrib, ← Finset.smul_sum, Finset.sum_add_distrib, ← Finset.sum_mul,
    ← Finset.mul_sum, Matrix.sub_mul, Matrix.mul_sub, Matrix.smul_mul, Matrix.mul_smul,
    conjTranspose_conjTranspose]
  module

/-- ★★★★ O LINDBLAD É POSITIVO [KNOWN: Gorini–Kossakowski–Sudarshan 1976; Lindblad 1976]: com `H`
    autoadjunto e saltos quaisquer, toda solução de `σ' = lind H L σ` que parte de um positivo é
    positiva em todo `t ≥ 0`. -/
theorem o_lindblad_e_positivo (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (h0 : (σ 0).PosSemidef) (t : ℝ) (ht : 0 ≤ t) :
    (σ t).PosSemidef :=
  a_solucao_da_forma_e_positiva (deriva H L) L σ
    (fun s hs p q => by
      have h := hσ s hs p q
      rwa [← lindL_apply, o_lindblad_tem_a_forma H hH L] at h) h0 t ht

/-- ★★★ A imagem de Heisenberg também é positiva. -/
theorem o_heisenberg_e_positivo (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) (h0 : (X 0).PosSemidef) (t : ℝ)
    (ht : 0 ≤ t) : (X t).PosSemidef :=
  a_solucao_da_forma_e_positiva (deriva H L)ᴴ (fun k => (L k)ᴴ) X
    (fun s hs p q => by
      have h := hX s hs p q
      rwa [← lindDualL_apply, o_dual_tem_a_forma H hH L] at h) h0 t ht

/-! ## 4. O estado fiel continua fiel -/

/-- O traço de `σ` contra a projeção `v vᴴ` é a forma quadrática. -/
theorem traco_contra_o_vetor (σ : Matrix ι ι ℂ) (v : ι → ℂ) :
    trace (σ * vecMulVec v (star v)) = star v ⬝ᵥ (σ *ᵥ v) := by
  rw [Matrix.mul_vecMulVec, Matrix.trace_vecMulVec, dotProduct_comm]

/-- Todo positivo é um quadrado `CᴴC`. -/
theorem todo_positivo_e_um_quadrado {X : Matrix ι ι ℂ} (hX : X.PosSemidef) :
    ∃ C : Matrix ι ι ℂ, X = Cᴴ * C := by
  obtain ⟨U, k, hU, -, hk, hK⟩ := todo_K_positivo_se_diagonaliza X hX
  refine ⟨raizDe U k, ?_⟩
  have hr : (raizDe U k)ᴴ = raizDe U k := by
    have h1 : (TGLExt.OLindbladDaFronteiraEmH4.raizK k)ᴴ
        = TGLExt.OLindbladDaFronteiraEmH4.raizK k := by
      unfold TGLExt.OLindbladDaFronteiraEmH4.raizK
      rw [diagonal_conjTranspose]
      congr 1
      funext p
      simp
    unfold raizDe
    simp only [conjTranspose_mul, conjTranspose_conjTranspose, h1, Matrix.mul_assoc]
  rw [hr, a_raiz_ao_quadrado U k hU hk]
  exact hK

/-- ★★★ O FIEL CONTINUA FIEL: se `σ(0)` é positivo definido, `σ(t)` é positivo definido em todo
    `t ≥ 0`. -/
theorem o_fiel_continua_fiel (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (h0 : (σ 0).PosDef) (t : ℝ) (ht : 0 ≤ t) :
    (σ t).PosDef := by
  have hS := o_lindblad_e_positivo H hH L σ hσ h0.posSemidef t ht
  refine Matrix.PosDef.of_dotProduct_mulVec_pos hS.1 fun v hv => ?_
  refine lt_of_le_of_ne (hS.dotProduct_mulVec_nonneg v) fun h => hv ?_
  obtain ⟨X, hX0, hXd, -⟩ := a_imagem_de_heisenberg_e_bem_posta H L (vecMulVec v (star v))
  have hX : SolucaoDual H L X := fun s _ p q => hXd s p q
  have hX0p : (X 0).PosSemidef := hX0 ▸ Matrix.posSemidef_vecMulVec_self_star v
  have hXt := o_heisenberg_e_positivo H hH L X hX hX0p t ht
  have h1 : trace (σ 0 * X t) = 0 := by
    rw [← a_dualidade_das_imagens H L σ hσ X hXd t ht, hX0, traco_contra_o_vetor, ← h]
  have h2 : X t = 0 := by
    obtain ⟨C, hC⟩ := todo_positivo_e_um_quadrado hXt
    rw [hC, Matrix.trace_mul_comm, traco_do_quadrado] at h1
    rw [hC, o_estado_fiel_nao_ve_um_quadrado_nulo h0 h1]
    simp
  have h3 : X 0 = 0 := by
    have hY : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => X (t - r) p q)
        ((-lindDualL H L) (X (t - s)) p q) s := by
      intro s _ p q
      have h := (hXd (t - s) p q).comp_const_sub t s
      simpa using h
    have hZ : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun _ : ℝ => (0 : Matrix ι ι ℂ) p q)
        ((-lindDualL H L) (0 : Matrix ι ι ℂ) p q) s := by
      intro s _ p q
      rw [map_zero]
      exact deriva_constante 0 s p q
    have h := TGLExt.ACosturaDaEquacaoMestra.a_equacao_linear_tem_no_maximo_uma_solucao
      (-lindDualL H L) (fun r => X (t - r)) (fun _ => 0) hY hZ (by simpa using h2) t ht
    simpa using h
  rw [hX0] at h3
  exact (Matrix.vecMulVec_eq_zero.mp h3).elim id fun h => by simpa using congrArg star h

end TGLExt.APositividadeDoLindblad
