import Mathlib.Probability.Distributions.Gaussian.Real
import TGLExt.OLyapunovDeSpohn

/-!
# A lei das raízes: `Γ_pq = ½·betatgl·(√k_p − √k_q)²`

O gerador com o salto `√betatgl·√K` está escrito por entrada em
`TGLExt.OLindbladDaFronteiraEmH4` (`o_gerador_por_entrada`), com `taxa` e `semigrupo` em
`TGLExt.OSemigrupoDeLindbladDaFronteira`. Aqui a lei passa do gerador para TODA solução da equação
mestra com `H = 0` e esse salto único, e ganha o que dela se pode medir. `betatgl` é um parâmetro
real, com o sinal que cada enunciado diz.

* ★★★★ `a_lei_das_raizes`: `σ(t)_pq = e^{−Γ_pq t}·σ(0)_pq` em toda solução;
  ★★★ `a_taxa_lida_e_a_prevista`: `−log|σ(t)_pq/σ(0)_pq|/t = Γ_pq` em qualquer `t > 0`;
  ★★★ `a_lei_das_raizes_para_todo_K`: para todo `K ≥ 0`, na base própria.
* ★★★ `as_raizes_das_taxas_somam`: `√Γ_pr = √Γ_pq + √Γ_qr`: assinatura SEM o valor de `betatgl`.
* ★★★ `no_infravermelho_e_quadratico` (`Γ/ω² → betatgl/(8a)`, nível `a > 0`) e
  ★★★ `no_ultravioleta_e_linear` (`Γ/ω → betatgl/2`).
* ★★★★ `o_fluxo_do_radical`: o semigrupo é a média de `e^{is√K} ρ e^{−is√K}` na gaussiana de
  variância `betatgl·t`. ★★★ `para_tras_nao_e_positivo`: o inverso não guarda o positivo.
* ★★★★ `no_salto_da_raiz_a_entropia_nao_decresce` e `no_salto_da_raiz_a_entropia_ao_lido_vai_a_zero`:
  Spohn neste salto, com o atrator igual ao estado lido na base de `K`.

PAREDES: `do_nivel_zero_a_taxa_e_sempre_linear` (a partir do nível zero não há infravermelho
quadrático); `a_escala_nao_e_so_um_sobre_betatgl` (o tempo do decaimento é `2/(betatgl·(Δ√k)²)`, que
os níveis levam a qualquer valor). O valor de `betatgl` é entrada, não sai daqui.

Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ALeiDasRaizes

open Matrix Filter Topology
open TGLExt.OLindbladDaFronteiraEmH4
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OAtratorSemEsconderijo
open TGLExt.ABaseDaConvergencia TGLExt.OsSaltosNaoAutoadjuntos
open TGLExt.AEntropiaRelativa TGLExt.OLyapunovDeSpohn TGLExt.APositividadeDoLindblad
open scoped ComplexOrder

/-! ## 1. Toda solução decai pela lei das raízes -/

section Lei

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- O salto único `√betatgl·√K`, como família de um salto. -/
noncomputable def saltoUnico (betatgl : ℝ) (k : ι → ℝ) : Fin 1 → Matrix ι ι ℂ :=
  fun _ => salto betatgl k

theorem lind_do_salto_unico (betatgl : ℝ) (k : ι → ℝ) (ρ : Matrix ι ι ℂ) :
    lind 0 (saltoUnico betatgl k) ρ = gerador betatgl k ρ := by
  unfold lind saltoUnico
  rw [gerador_e_geradorDe]
  simp

/-- ★★★★ A LEI DAS RAÍZES: na equação mestra com `H = 0` e o salto único `√betatgl·√K`
    (`K = diagonal k`), TODA solução cumpre
    `σ(t)ₚ_q = e^{−t·½·betatgl·(√kₚ − √k_q)²}·σ(0)ₚ_q`. -/
theorem a_lei_das_raizes (betatgl : ℝ) (hb : 0 ≤ betatgl) (k : ι → ℝ) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : Solucao 0 (saltoUnico betatgl k) σ) (t : ℝ) (ht : 0 ≤ t) (p q : ι) :
    σ t p q = ((Real.exp (-(t * (1 / 2 * betatgl * (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2))) : ℝ)
      : ℂ) * σ 0 p q := by
  have hs : Solucao 0 (saltoUnico betatgl k) (fun s => semigrupo betatgl k s (σ 0)) := by
    intro s _ p' q'
    rw [lind_do_salto_unico]
    exact o_gerador_e_a_derivada betatgl k hb (σ 0) s p' q'
  have h := TGLExt.ACosturaDaEquacaoMestra.a_equacao_mestra_tem_no_maximo_uma_solucao 0
    (saltoUnico betatgl k) σ _ hσ hs (no_tempo_zero betatgl k (σ 0)).symm t ht
  rw [h, semigrupo_apply]
  congr 4
  unfold taxa
  ring

/-- ★★★ A TAXA LIDA É A TAXA PREVISTA: em qualquer tempo `t > 0`,
    `−log(|σ(t)ₚ_q|/|σ(0)ₚ_q|)/t = ½·betatgl·(√kₚ − √k_q)²`, sem erro e sem limite. -/
theorem a_taxa_lida_e_a_prevista (betatgl : ℝ) (hb : 0 ≤ betatgl) (k : ι → ℝ)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao 0 (saltoUnico betatgl k) σ) (t : ℝ) (ht : 0 < t)
    (p q : ι) (h0 : σ 0 p q ≠ 0) :
    -Real.log (‖σ t p q‖ / ‖σ 0 p q‖) / t
      = 1 / 2 * betatgl * (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2 := by
  have hn : ‖σ 0 p q‖ ≠ 0 := norm_ne_zero_iff.mpr h0
  rw [a_lei_das_raizes betatgl hb k σ hσ t ht.le p q, norm_mul, Complex.norm_real,
    Real.norm_eq_abs, abs_of_pos (Real.exp_pos _), mul_div_cancel_right₀ _ hn, Real.log_exp,
    neg_neg, mul_div_cancel_left₀ _ ht.ne']

/-- ★★★ Para todo `K` positivo: na base própria de `K`, com o salto `√betatgl·√K`
    (`√K·√K = K`), toda solução decai pela lei das raízes. -/
theorem a_lei_das_raizes_para_todo_K (betatgl : ℝ) (hb : 0 ≤ betatgl) (Kq : Matrix ι ι ℂ)
    (hK : Kq.PosSemidef) :
    ∃ (U : Matrix ι ι ℂ) (k : ι → ℝ), Uᴴ * U = 1 ∧ U * Uᴴ = 1 ∧ (∀ p, 0 ≤ k p) ∧
      Kq = U * K k * Uᴴ ∧ raizDe U k * raizDe U k = Kq ∧
      ∀ σ : ℝ → Matrix ι ι ℂ,
        Solucao 0 (fun _ : Fin 1 => ((Real.sqrt betatgl : ℝ) : ℂ) • raizDe U k) σ →
        ∀ t, 0 ≤ t → ∀ p q, (Uᴴ * σ t * U) p q
          = ((Real.exp (-(t * (1 / 2 * betatgl * (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2))) : ℝ)
            : ℂ) * (Uᴴ * σ 0 * U) p q := by
  obtain ⟨U, k, hU, hU', hk, hKq⟩ := todo_K_positivo_se_diagonaliza Kq hK
  refine ⟨U, k, hU, hU', hk, hKq, (a_raiz_ao_quadrado U k hU hk).trans hKq.symm,
    fun σ hσ t ht p q => ?_⟩
  have hs : Solucao 0 (saltoUnico betatgl k) (fun s => Uᴴ * σ s * U) := by
    intro s hs p' q'
    have h1 := TGLExt.ANormaPesadaDoEstadoFiel.deriva_produto (fun _ => Uᴴ) σ 0 _ s
      (TGLExt.ANormaPesadaDoEstadoFiel.deriva_constante Uᴴ s) (hσ s hs)
    have h2 := TGLExt.ANormaPesadaDoEstadoFiel.deriva_produto (fun r => Uᴴ * σ r) (fun _ => U) _ 0 s
      h1 (TGLExt.ANormaPesadaDoEstadoFiel.deriva_constante U s) p' q'
    refine h2.congr_deriv ?_
    have h3 : lind 0 (fun _ : Fin 1 => ((Real.sqrt betatgl : ℝ) : ℂ) • raizDe U k) (σ s)
        = U * gerador betatgl k (Uᴴ * σ s * U) * Uᴴ := by
      rw [← o_gerador_com_K_qualquer U hU hU', o_salto_geral_e_a_raiz U betatgl k hb hk]
      unfold lind
      simp
    rw [h3, lind_do_salto_unico]
    simp only [Matrix.zero_mul, zero_add, Matrix.mul_zero, add_zero]
    refine congrFun (congrFun ?_ p') q'
    calc Uᴴ * (U * gerador betatgl k (Uᴴ * σ s * U) * Uᴴ) * U
        = (Uᴴ * U) * gerador betatgl k (Uᴴ * σ s * U) * (Uᴴ * U) := by
          simp only [Matrix.mul_assoc]
      _ = _ := by rw [hU, Matrix.one_mul, Matrix.mul_one]
  exact a_lei_das_raizes betatgl hb k _ hs t ht p q

end Lei

/-! ## 2. A assinatura das raízes -/

section Assinatura

variable {ι : Type*}

/-- Para `betatgl > 0` e níveis `k ≥ 0`, a taxa só se anula entre níveis iguais. -/
theorem a_taxa_nula_e_a_memoria (betatgl : ℝ) (hb : 0 < betatgl) (k : ι → ℝ) (hk : ∀ p, 0 ≤ k p)
    (p q : ι) : taxa betatgl k p q = 0 ↔ k p = k q := by
  constructor
  · intro h
    unfold taxa at h
    have h1 : (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2 = 0 :=
      (mul_eq_zero.mp h).resolve_left (by positivity)
    exact (Real.sqrt_inj (hk p) (hk q)).mp (sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp h1))
  · intro h
    simp [taxa, h]

/-- ★★★ A ASSINATURA SEM ACOPLAMENTO: as raízes das taxas somam. Com `kₚ ≥ k_q ≥ k_r`,
    `√Γₚ_r = √Γₚ_q + √Γ_q_r`. Não pede o valor de `betatgl`. -/
theorem as_raizes_das_taxas_somam (betatgl : ℝ) (k : ι → ℝ) (p q r : ι) (h1 : k q ≤ k p)
    (h2 : k r ≤ k q) :
    Real.sqrt (taxa betatgl k p r)
      = Real.sqrt (taxa betatgl k p q) + Real.sqrt (taxa betatgl k q r) := by
  have a1 : 0 ≤ Real.sqrt (k p) - Real.sqrt (k q) := sub_nonneg.mpr (Real.sqrt_le_sqrt h1)
  have a2 : 0 ≤ Real.sqrt (k q) - Real.sqrt (k r) := sub_nonneg.mpr (Real.sqrt_le_sqrt h2)
  have a3 : 0 ≤ Real.sqrt (k p) - Real.sqrt (k r) := by linarith
  unfold taxa
  rw [Real.sqrt_mul' _ (sq_nonneg _), Real.sqrt_mul' _ (sq_nonneg _),
    Real.sqrt_mul' _ (sq_nonneg _), Real.sqrt_sq a1, Real.sqrt_sq a2, Real.sqrt_sq a3]
  ring

/-- ★★ `betatgl` se lê em qualquer par de níveis distintos: `betatgl = 2Γ/(√kₚ − √k_q)²`. -/
theorem betatgl_se_le_na_taxa (betatgl : ℝ) (k : ι → ℝ) (hk : ∀ p, 0 ≤ k p) (p q : ι)
    (h : k p ≠ k q) :
    2 * taxa betatgl k p q / (Real.sqrt (k p) - Real.sqrt (k q)) ^ 2 = betatgl := by
  have h1 : Real.sqrt (k p) - Real.sqrt (k q) ≠ 0 := fun e =>
    h ((Real.sqrt_inj (hk p) (hk q)).mp (sub_eq_zero.mp e))
  unfold taxa
  field_simp

end Assinatura

/-! ## 3. O infravermelho é quadrático, o ultravioleta é linear -/

/-- A taxa entre o nível `a` e o nível `a + ω`. -/
noncomputable def taxaDoSalto (betatgl a ω : ℝ) : ℝ :=
  betatgl / 2 * (Real.sqrt (a + ω) - Real.sqrt a) ^ 2

/-- A forma racional: `(√(a+ω) − √a)² = ω²/(√(a+ω) + √a)²`. -/
theorem a_taxa_na_forma_racional (betatgl a ω : ℝ) (ha : 0 < a) (hω : 0 ≤ a + ω) :
    taxaDoSalto betatgl a ω
      = betatgl / 2 * (ω ^ 2 / (Real.sqrt (a + ω) + Real.sqrt a) ^ 2) := by
  have h1 : 0 < Real.sqrt (a + ω) + Real.sqrt a :=
    add_pos_of_nonneg_of_pos (Real.sqrt_nonneg _) (Real.sqrt_pos.mpr ha)
  have h2 := Real.sq_sqrt hω
  have h3 := Real.sq_sqrt ha.le
  have h4 : ω = (Real.sqrt (a + ω) - Real.sqrt a) * (Real.sqrt (a + ω) + Real.sqrt a) := by
    linear_combination h3 - h2
  unfold taxaDoSalto
  congr 1
  rw [eq_div_iff (by positivity), ← mul_pow, ← h4]

/-- ★★★ NO INFRAVERMELHO: `Γ(ω)/ω² → betatgl/(8a)` quando `ω → 0`, para todo nível `a > 0`. -/
theorem no_infravermelho_e_quadratico (betatgl a : ℝ) (ha : 0 < a) :
    Tendsto (fun ω => taxaDoSalto betatgl a ω / ω ^ 2) (𝓝[≠] 0) (𝓝 (betatgl / (8 * a))) := by
  have hc : Tendsto (fun ω : ℝ => betatgl / 2 * (1 / (Real.sqrt (a + ω) + Real.sqrt a) ^ 2))
      (𝓝[≠] 0) (𝓝 (betatgl / 2 * (1 / (Real.sqrt (a + 0) + Real.sqrt a) ^ 2))) := by
    refine Tendsto.mono_left (ContinuousAt.tendsto ?_) nhdsWithin_le_nhds
    refine continuousAt_const.mul (continuousAt_const.div (by fun_prop) ?_)
    have : 0 < Real.sqrt a := Real.sqrt_pos.mpr ha
    simp only [add_zero]
    positivity
  have hv : betatgl / 2 * (1 / (Real.sqrt (a + 0) + Real.sqrt a) ^ 2) = betatgl / (8 * a) := by
    rw [add_zero, ← two_mul, mul_pow, Real.sq_sqrt ha.le]
    field_simp
    ring
  rw [hv] at hc
  refine hc.congr' ?_
  have hev : ∀ᶠ ω in 𝓝[≠] (0 : ℝ), 0 ≤ a + ω := by
    refine nhdsWithin_le_nhds ?_
    filter_upwards [eventually_gt_nhds (show -a < 0 by linarith)] with ω hω
    linarith
  filter_upwards [hev, self_mem_nhdsWithin] with ω hω hne
  have hne' : ω ≠ 0 := hne
  rw [a_taxa_na_forma_racional betatgl a ω ha hω]
  field_simp

/-- ★★★ NO ULTRAVIOLETA: `Γ(ω)/ω → betatgl/2` quando `ω → ∞`, para todo nível `a ≥ 0`. -/
theorem no_ultravioleta_e_linear (betatgl a : ℝ) (ha : 0 ≤ a) :
    Tendsto (fun ω => taxaDoSalto betatgl a ω / ω) atTop (𝓝 (betatgl / 2)) := by
  have h1 : Tendsto (fun ω : ℝ => a / ω) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
  have h2 : Tendsto (fun ω : ℝ => betatgl / 2 * (Real.sqrt (a / ω + 1) - Real.sqrt (a / ω)) ^ 2)
      atTop (𝓝 (betatgl / 2 * (Real.sqrt (0 + 1) - Real.sqrt 0) ^ 2)) := by
    have hc : Continuous fun x : ℝ => betatgl / 2 * (Real.sqrt (x + 1) - Real.sqrt x) ^ 2 := by
      fun_prop
    exact (hc.tendsto 0).comp h1
  rw [zero_add, Real.sqrt_one, Real.sqrt_zero, sub_zero, one_pow, mul_one] at h2
  refine h2.congr' ?_
  filter_upwards [eventually_gt_atTop (0 : ℝ)] with ω hω
  have e1 : a / ω + 1 = (a + ω) / ω := by field_simp
  have e2 : Real.sqrt ω ≠ 0 := (Real.sqrt_pos.mpr hω).ne'
  rw [e1, Real.sqrt_div (by linarith), Real.sqrt_div ha, ← sub_div, div_pow, Real.sq_sqrt hω.le]
  unfold taxaDoSalto
  ring

/-- ★★ PAREDE: a partir do nível zero não há infravermelho quadrático: `Γ(ω) = ½·betatgl·ω` em
    todo `ω ≥ 0`. A passagem de quadrático a linear pede um nível `a > 0`. -/
theorem do_nivel_zero_a_taxa_e_sempre_linear (betatgl ω : ℝ) (hω : 0 ≤ ω) :
    taxaDoSalto betatgl 0 ω = betatgl / 2 * ω := by
  unfold taxaDoSalto
  rw [zero_add, Real.sqrt_zero, sub_zero, Real.sq_sqrt hω]

/-- ★★★ PAREDE DO RELÓGIO: `1/betatgl` sozinho não é a escala do decaimento. Para todo tempo `T`
    há dois níveis distintos cuja coerência ainda guarda mais da metade em `T`. -/
theorem a_escala_nao_e_so_um_sobre_betatgl (betatgl T : ℝ) (hb : 0 < betatgl) (hT : 0 < T) :
    ∃ a b : ℝ, 0 ≤ a ∧ 0 ≤ b ∧ a ≠ b ∧
      1 / 2 < Real.exp (-(T * (1 / 2 * betatgl * (Real.sqrt a - Real.sqrt b) ^ 2))) := by
  have hbT : 0 < betatgl * T := mul_pos hb hT
  refine ⟨1 / (betatgl * T), 0, by positivity, le_rfl, by positivity, ?_⟩
  rw [Real.sqrt_zero, sub_zero, Real.sq_sqrt (by positivity)]
  have e : -(T * (1 / 2 * betatgl * (1 / (betatgl * T)))) = -(1 / 2) := by field_simp
  rw [e]
  have h := Real.add_one_lt_exp (show (-(1 / 2) : ℝ) ≠ 0 by norm_num)
  linarith

/-! ## 4. O fluxo do radical: a média gaussiana dos giros de `√K` -/

section Radical

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- O giro `V_s = e^{i s √K}`. -/
noncomputable def giro (k : ι → ℝ) (s : ℝ) : Matrix ι ι ℂ :=
  diagonal fun p => Complex.exp ((s * Real.sqrt (k p) : ℝ) * Complex.I)

theorem o_giro_e_unitario (k : ι → ℝ) (s : ℝ) : (giro k s)ᴴ * giro k s = 1 := by
  unfold giro
  rw [diagonal_conjTranspose, diagonal_mul_diagonal, ← diagonal_one]
  congr 1
  funext p
  rw [Pi.star_apply, Complex.star_def, ← Complex.normSq_eq_conj_mul_self, Complex.normSq_eq_norm_sq,
    Complex.norm_exp_ofReal_mul_I]
  simp

/-- ★★★★ O FLUXO DO RADICAL: em `t ≥ 0` o semigrupo é a média de `V_s ρ V_sᴴ` na gaussiana de
    variância `betatgl·t`: `e^{t𝓛}ρ = ∫ V_s ρ V_sᴴ dν_t(s)`, `ν_t = N(0, betatgl·t)`. -/
theorem o_fluxo_do_radical (betatgl : ℝ) (hb : 0 ≤ betatgl) (k : ι → ℝ) (t : ℝ) (ht : 0 ≤ t)
    (ρ : Matrix ι ι ℂ) (p q : ι) :
    semigrupo betatgl k t ρ p q
      = ∫ s, (giro k s * ρ * (giro k s)ᴴ) p q
          ∂(ProbabilityTheory.gaussianReal 0 (Real.toNNReal (betatgl * t))) := by
  have e : ∀ s : ℝ, (giro k s * ρ * (giro k s)ᴴ) p q
      = Complex.exp (((Real.sqrt (k p) - Real.sqrt (k q) : ℝ) : ℂ) * s * Complex.I) * ρ p q := by
    intro s
    unfold giro
    rw [diagonal_conjTranspose, Matrix.mul_diagonal, Matrix.diagonal_mul, Pi.star_apply,
      Complex.star_def, ← Complex.exp_conj]
    rw [show Complex.exp ((s * Real.sqrt (k p) : ℝ) * Complex.I) * ρ p q
        * Complex.exp ((starRingEnd ℂ) ((s * Real.sqrt (k q) : ℝ) * Complex.I))
      = (Complex.exp ((s * Real.sqrt (k p) : ℝ) * Complex.I)
        * Complex.exp ((starRingEnd ℂ) ((s * Real.sqrt (k q) : ℝ) * Complex.I))) * ρ p q by ring,
      ← Complex.exp_add]
    congr 2
    rw [map_mul, Complex.conj_ofReal, Complex.conj_I]
    push_cast
    ring
  simp only [e]
  rw [MeasureTheory.integral_mul_const, ← MeasureTheory.charFun_apply_real,
    ProbabilityTheory.charFun_gaussianReal, semigrupo_apply]
  congr 1
  rw [Complex.ofReal_exp]
  congr 1
  unfold taxa
  rw [Real.coe_toNNReal _ (mul_nonneg hb ht), Complex.ofReal_zero]
  push_cast
  ring

/-- ★★★ A SETA: para trás no tempo o semigrupo não guarda o positivo. Em dois níveis distintos,
    com `betatgl > 0` e `t > 0`, a coerência plena sai do cone dos positivos. -/
theorem para_tras_nao_e_positivo (betatgl : ℝ) (hb : 0 < betatgl) (k : ι → ℝ)
    (hk : ∀ p, 0 ≤ k p) (p q : ι) (hpq : k p ≠ k q) (t : ℝ) (ht : 0 < t) :
    ∃ ρ : Matrix ι ι ℂ, ρ.PosSemidef ∧ ¬ (semigrupo betatgl k (-t) ρ).PosSemidef := by
  have hne : p ≠ q := fun h => hpq (by rw [h])
  set v : ι → ℂ := Pi.single p 1 + Pi.single q 1 with hv
  refine ⟨vecMulVec v (star v), Matrix.posSemidef_vecMulVec_self_star v, fun hP => ?_⟩
  have hΓ : 0 < taxa betatgl k p q := by
    refine lt_of_le_of_ne (by unfold taxa; positivity) fun h => hpq ?_
    exact (a_taxa_nula_e_a_memoria betatgl hb k hk p q).mp h.symm
  have hvp : v p = 1 := by simp [hv, hne]
  have hvq : v q = 1 := by simp [hv, hne.symm]
  have hent : ∀ a b, v a = 1 → v b = 1 → semigrupo betatgl k (-t) (vecMulVec v (star v)) a b
      = ((Real.exp (t * taxa betatgl k a b) : ℝ) : ℂ) := by
    intro a b ha hb'
    rw [semigrupo_apply, vecMulVec_apply, Pi.star_apply, ha, hb', star_one, mul_one, mul_one]
    congr 2
    ring
  have h1 := hP.dotProduct_mulVec_nonneg (Pi.single p 1 - Pi.single q 1)
  have h2 : star (Pi.single p 1 - Pi.single q 1 : ι → ℂ)
      ⬝ᵥ (semigrupo betatgl k (-t) (vecMulVec v (star v)) *ᵥ (Pi.single p 1 - Pi.single q 1))
      = ((2 - 2 * Real.exp (t * taxa betatgl k p q) : ℝ) : ℂ) := by
    have hs : star (Pi.single p 1 - Pi.single q 1 : ι → ℂ) = Pi.single p 1 - Pi.single q 1 := by
      rw [star_sub, ← Pi.single_star, ← Pi.single_star, star_one]
    rw [hs, Matrix.mulVec_sub, sub_dotProduct, dotProduct_sub, dotProduct_sub]
    simp only [Matrix.mulVec_single_one, single_one_dotProduct, Matrix.col_apply]
    rw [hent p p hvp hvp, hent p q hvp hvq, hent q p hvq hvp, hent q q hvq hvq,
      taxa_comm betatgl k q p]
    have t0 : ∀ a, taxa betatgl k a a = 0 := fun a => by simp [taxa]
    rw [t0, t0]
    push_cast
    simp
    ring
  rw [h2] at h1
  have h3 : (0 : ℝ) ≤ 2 - 2 * Real.exp (t * taxa betatgl k p q) := by exact_mod_cast h1
  have h4 : 1 < Real.exp (t * taxa betatgl k p q) := Real.one_lt_exp_iff.mpr (mul_pos ht hΓ)
  linarith

end Radical

/-! ## 5. A memória fixa e a entropia no salto da raiz -/

section Memoria

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- ★★ Com níveis todos distintos, o núcleo do gerador é o das matrizes diagonais: dimensão `n`. -/
theorem a_memoria_tem_dimensao_n (betatgl : ℝ) (hb : 0 < betatgl) (k : ι → ℝ)
    (hk : ∀ p, 0 ≤ k p) (hinj : Function.Injective k) :
    Module.finrank ℂ (LinearMap.ker (lindL 0 (saltoUnico betatgl k))) = Fintype.card ι := by
  have hr : LinearMap.ker (lindL 0 (saltoUnico betatgl k))
      = LinearMap.range (Matrix.diagonalLinearMap ι ℂ ℂ) := by
    ext ρ
    rw [LinearMap.mem_ker, lindL_apply, lind_do_salto_unico,
      o_atrator_e_a_jurisdicao betatgl k hb hk, LinearMap.mem_range]
    constructor
    · intro h
      refine ⟨fun p => ρ p p, ?_⟩
      ext p q
      by_cases hpq : p = q
      · subst hpq; simp
      · simp [hpq, h p q fun e => hpq (hinj e)]
    · rintro ⟨d, rfl⟩ p q hpq
      exact Matrix.diagonal_apply_ne _ fun e => hpq (by rw [e])
  rw [hr, LinearMap.finrank_range_of_inj Matrix.diagonal_injective, Module.finrank_fintype_fun_eq_card]

end Memoria

section Entropia

variable {ι : Type} [Fintype ι] [DecidableEq ι]

theorem o_salto_da_raiz_tem_balanco_nulo (betatgl : ℝ) (k : ι → ℝ) :
    balanco (saltoUnico betatgl k) = 0 :=
  os_saltos_autoadjuntos_tem_balanco_nulo _ fun _ => salto_adjunto betatgl k

/-- ★★★★ A ENTROPIA NÃO DECRESCE NO SALTO DA RAIZ: ao longo de toda solução que parte de um
    estado, a entropia de von Neumann não decresce. -/
theorem no_salto_da_raiz_a_entropia_nao_decresce [Nonempty ι] (betatgl : ℝ) (k : ι → ℝ)
    (ρ : ℝ → Matrix ι ι ℂ) (hρ : Solucao 0 (saltoUnico betatgl k) ρ) (h0 : (ρ 0).PosSemidef)
    (ht0 : trace (ρ 0) = 1) (s t : ℝ) (hs : 0 ≤ s) (hst : s ≤ t) :
    entropiaVN (ρ s) ≤ entropiaVN (ρ t) :=
  (a_seta_do_tempo_sse_balanco_nulo 0 (by simp) (saltoUnico betatgl k)).mpr
    (o_salto_da_raiz_tem_balanco_nulo betatgl k) ρ hρ h0 ht0 s t hs hst

/-- A leitura na base de `K`: fica só a coerência entre níveis iguais. -/
noncomputable def lido (k : ι → ℝ) (ρ : Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  Matrix.of fun p q => if k p = k q then ρ p q else 0

theorem o_semigrupo_vai_ao_lido (betatgl : ℝ) (hb : 0 < betatgl) (k : ι → ℝ)
    (hk : ∀ p, 0 ≤ k p) (ρ : Matrix ι ι ℂ) :
    Tendsto (fun t => semigrupo betatgl k t ρ) atTop (𝓝 (lido k ρ)) :=
  (o_limite_e_entrada_a_entrada atTop (fun t => semigrupo betatgl k t ρ) (lido k ρ)).mpr
    fun p q => o_semigrupo_vai_ao_atrator betatgl k hb hk ρ p q

theorem o_lido_e_positivo (k : ι → ℝ) (hk : ∀ p, 0 ≤ k p) {ρ : Matrix ι ι ℂ}
    (hρ : ρ.PosSemidef) : (lido k ρ).PosSemidef := by
  refine o_positivo_e_fechado _ _ ?_ (o_semigrupo_vai_ao_lido 1 one_pos k hk ρ)
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
  exact o_semigrupo_preserva_a_positividade 1 k t zero_le_one ht ρ hρ

/-- Um estado fiel tem piso: `ρ − ε·1 ≥ 0` com `ε > 0`. -/
theorem o_fiel_tem_piso {ρ : Matrix ι ι ℂ} (hρ : ρ.PosDef) :
    ∃ ε : ℝ, 0 < ε ∧ (ρ - (ε : ℂ) • (1 : Matrix ι ι ℂ)).PosSemidef := by
  rcases isEmpty_or_nonempty ι with hι | hι
  · refine ⟨1, one_pos, ?_⟩
    have : ρ - ((1 : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) = 0 := Subsingleton.elim _ _
    rw [this]
    exact Matrix.PosSemidef.zero
  · obtain ⟨i₀, hi₀⟩ := Finite.exists_min hρ.1.eigenvalues
    refine ⟨hρ.1.eigenvalues i₀, hρ.eigenvalues_pos i₀, ?_⟩
    have e : ρ - ((hρ.1.eigenvalues i₀ : ℝ) : ℂ) • (1 : Matrix ι ι ℂ)
        = base hρ.1 * diagonal (fun i => ((hρ.1.eigenvalues i - hρ.1.eigenvalues i₀ : ℝ) : ℂ))
          * (base hρ.1)ᴴ := by
      have h1 : diagonal (fun i => ((hρ.1.eigenvalues i - hρ.1.eigenvalues i₀ : ℝ) : ℂ))
          = dg hρ.1.eigenvalues - ((hρ.1.eigenvalues i₀ : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) := by
        ext i j
        by_cases hij : i = j <;> simp [dg, hij]
      rw [h1, Matrix.mul_sub, Matrix.sub_mul, ← na_base hρ.1, Matrix.mul_smul, Matrix.mul_one,
        Matrix.smul_mul, base_mul_adj]
    rw [e]
    refine Matrix.PosSemidef.mul_mul_conjTranspose_same ?_ _
    refine Matrix.PosSemidef.diagonal fun i => ?_
    change (0 : ℂ) ≤ ((hρ.1.eigenvalues i - hρ.1.eigenvalues i₀ : ℝ) : ℂ)
    exact_mod_cast sub_nonneg.mpr (hi₀ i)

theorem o_lido_e_fiel (k : ι → ℝ) (hk : ∀ p, 0 ≤ k p) {ρ : Matrix ι ι ℂ} (hρ : ρ.PosDef) :
    (lido k ρ).PosDef := by
  obtain ⟨ε, hε, hP⟩ := o_fiel_tem_piso hρ
  have h1 := o_lido_e_positivo k hk hP
  have e : lido k ρ = lido k (ρ - (ε : ℂ) • (1 : Matrix ι ι ℂ)) + (ε : ℂ) • 1 := by
    ext p q
    by_cases hpq : p = q
    · subst hpq; simp [lido]
    · by_cases hk' : k p = k q <;> simp [lido, hk', hpq]
  rw [e]
  refine Matrix.PosDef.posSemidef_add h1 (Matrix.PosDef.one.smul ?_)
  exact_mod_cast hε

/-- ★★★★ SPOHN NO SALTO DA RAIZ: de todo estado fiel, a entropia relativa ao estado lido na base de
    `K` não cresce, não é negativa e vai a zero. -/
theorem no_salto_da_raiz_a_entropia_ao_lido_vai_a_zero (betatgl : ℝ) (hb : 0 < betatgl)
    (k : ι → ℝ) (hk : ∀ p, 0 ≤ k p) (ρ : ℝ → Matrix ι ι ℂ)
    (hρ : Solucao 0 (saltoUnico betatgl k) ρ) (h0 : (ρ 0).PosDef) :
    (∀ s t, 0 ≤ s → s ≤ t →
        entropiaRelativa (ρ t) (lido k (ρ 0)) ≤ entropiaRelativa (ρ s) (lido k (ρ 0))) ∧
      (∀ t, 0 ≤ t → 0 ≤ entropiaRelativa (ρ t) (lido k (ρ 0))) ∧
      Tendsto (fun t => entropiaRelativa (ρ t) (lido k (ρ 0))) atTop (𝓝 0) := by
  have hf := o_lido_e_fiel k hk h0
  have hst : lind 0 (saltoUnico betatgl k) (lido k (ρ 0)) = 0 := by
    rw [lind_do_salto_unico, o_atrator_e_a_jurisdicao betatgl k hb hk]
    intro p q hpq
    simp [lido, hpq]
  have htr : trace (ρ 0) = trace (lido k (ρ 0)) := by
    unfold Matrix.trace
    exact Finset.sum_congr rfl fun p _ => by simp [lido]
  obtain ⟨h1, h2⟩ := o_lyapunov_de_spohn 0 (by simp) (saltoUnico betatgl k) _ hf hst ρ hρ
    h0.posSemidef htr
  refine ⟨h1, h2, ?_⟩
  have hsol : ∀ t, 0 ≤ t → ρ t = semigrupo betatgl k t (ρ 0) := fun t ht => by
    ext p q
    rw [a_lei_das_raizes betatgl hb.le k ρ hρ t ht p q, semigrupo_apply]
    congr 4
    unfold taxa
    ring
  refine no_proprio_estado_a_entropia_vai_a_zero hf ρ ?_ ?_ ?_
  · filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    exact o_lindblad_e_positivo 0 (by simp) _ ρ hρ h0.posSemidef t ht
  · filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    rw [TGLExt.OTracoDaSolucao.o_traco_de_uma_solucao_nao_se_move 0 _ ρ hρ t ht, htr]
  · refine (o_semigrupo_vai_ao_lido betatgl hb k hk (ρ 0)).congr' ?_
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    exact (hsol t ht).symm

end Entropia

end TGLExt.ALeiDasRaizes
