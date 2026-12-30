import Mathlib.Analysis.ODE.ExistUnique
import Mathlib.Analysis.SpecialFunctions.Exponential
import TGLExt.AConvergenciaAoUmAbsoluto
import TGLExt.OMeioDaContencao

/-!
# A costura da equação mestra: existência, unicidade e convergência

Sobre `OAtratorSemEsconderijo`, `OCorteEAPerdaControlada`, `AConvergenciaAoUmAbsoluto` e
`OMeioDaContencao`. A equação mestra é `σ' = lind H L σ`, entrada a entrada, em `[0, ∞)`.

* ★★ `a_equacao_linear_tem_no_maximo_uma_solucao`: para todo mapa linear `G` das matrizes nas
  matrizes, duas soluções de `σ' = G σ` em `[0, ∞)` com o mesmo valor inicial coincidem ali
  [KNOWN: Lindelöf 1894; Grönwall 1919]. ★★★ `a_equacao_mestra_tem_no_maximo_uma_solucao`: o caso
  `G = lind H L`, para todo Hamiltoniano e todos os saltos.
* ★★ `a_equacao_linear_tem_solucao`: a solução existe em todo tempo, `σ t = exp(t·G) ρ`.
  ★★★ `a_equacao_mestra_e_bem_posta`: existência e unicidade juntas para `lind H L`.
* ★★★ `toda_solucao_do_corte_e_o_transporte`: com `C² = C`, `Cᴴ = C` e `betatgl > 0`, toda solução
  do corte `√betatgl · C` é o transporte `fluxoDe` e tende à leitura `leituraDe C (σ 0)`.
* ★★ `os_dois_transportes_das_duas_leituras_coincidem`: `fluxoDasDuas = fluxo`.
* ★★★ `a_rotacao_amortecida_decai`: para `a' = −γ a + ω c`, `c' = −ω a` em `[0, ∞)`, com `γ > 0` e
  `ω ≠ 0`, a função `Q = 4ω²a² + γ²c² + (γ a − 2ω c)²` (`lyapunov`) cumpre
  `Q' = −2γ·(2ω²a² + (γ a − ω c)² + ω²c²)` e
  `(2ω² + γ²)·(2ω²a² + (γ a − ω c)² + ω²c²) − ω²·Q = γ²·(3ω²a² + (γ a − ω c)²) ≥ 0`, logo
  `Q(t) ≤ Q(0)·e^{−κ t}` com `κ = 2γω²/(2ω² + γ²)` [KNOWN: Lyapunov 1892].
* ★★★★ `o_psion_com_preco_converge`: com `betatgl > 0` e `ω ≠ 0`, toda solução do psíon com
  Hamiltoniano `(ω/2)·σ_x` e corte `√betatgl · Pz` tende a `tr σ(0)·½·1`: o traço não se move, a
  parte simétrica das coerências decai com `betatgl/2`, e a parte antissimétrica com a diferença das
  populações é a rotação amortecida com `γ = betatgl/2`.
  ★★★★ `o_psion_com_preco_e_bem_posto_e_converge`: de todo valor inicial parte uma solução, ela é
  a única em `[0, ∞)`, e tende a `tr ρ·½·1`.

A convergência ao centro em toda dimensão finita, com `H` e saltos autoadjuntos sem esconderijo,
é teorema em `AConvergenciaSemEsconderijo`; com saltos quaisquer, estado estacionário fiel e sem
esconderijo, a convergência a esse estado é teorema em `OConvergenciaDeFrigerio`
[KNOWN: Spohn 1977; Frigerio 1978], com taxa exponencial em `ATaxaDaConvergencia`. A taxa `κ/2` é
uma cota inferior da taxa de decaimento; a taxa do modo mais lento é a `lacuna` de
`OMeioDaContencao`, e a cota com a `lacuna` para toda solução não é tipada. A fronteira não é
tocada: [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ACosturaDaEquacaoMestra

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OGravitonEAImagemDaLeitura
open TGLExt.OAtratorSemEsconderijo TGLExt.OCorteEAPerdaControlada TGLExt.OMeioDaContencao
open TGLExt.AConvergenciaAoUmAbsoluto

/-! ## 1. Unicidade e existência para a equação linear -/

section Geral

variable {ι : Type*} [Fintype ι]

/-- A derivada de uma função com valores em `ι → ι → ℂ` (norma do máximo das entradas) é a
    derivada entrada a entrada. -/
private theorem derivada_por_entradas (x : ℝ → ι → ι → ℂ) (D : ι → ι → ℂ) (s : ℝ) :
    HasDerivAt x D s ↔ ∀ p q, HasDerivAt (fun r => x r p q) (D p q) s := by
  constructor
  · intro h p q
    exact hasDerivAt_pi.mp (hasDerivAt_pi.mp h p) q
  · intro h
    exact hasDerivAt_pi.mpr fun p => hasDerivAt_pi.mpr fun q => h p q

/-- Unicidade para `x' = A x` num espaço normado, com `A` linear contínuo. -/
private theorem unicidade_no_espaco_normado {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (A : E →L[ℝ] E) (x y : ℝ → E)
    (hx : ∀ s, 0 ≤ s → HasDerivAt x (A (x s)) s)
    (hy : ∀ s, 0 ≤ s → HasDerivAt y (A (y s)) s)
    (h0 : x 0 = y 0) (t : ℝ) (ht : 0 ≤ t) : x t = y t := by
  have h := ODE_solution_unique (v := fun _ z => A z) (a := 0) (b := t)
    (fun _ => A.lipschitz)
    (fun s hs => (hx s hs.1).continuousAt.continuousWithinAt)
    (fun s hs => (hx s hs.1).hasDerivWithinAt)
    (fun s hs => (hy s hs.1).continuousAt.continuousWithinAt)
    (fun s hs => (hy s hs.1).hasDerivWithinAt) h0
  exact h ⟨ht, le_rfl⟩

/-- Um mapa linear das matrizes nas matrizes, visto como linear contínuo sobre `ℝ` em
    `ι → ι → ℂ`. -/
private noncomputable def comoContinuo (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ) :
    (ι → ι → ℂ) →L[ℝ] (ι → ι → ℂ) :=
  (LinearMap.toContinuousLinearMap (G : (ι → ι → ℂ) →ₗ[ℂ] (ι → ι → ℂ))).restrictScalars ℝ

private theorem comoContinuo_apply (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ) (X : ι → ι → ℂ) :
    comoContinuo G X = G X := rfl

/-- ★★ UNICIDADE: duas soluções de `σ' = G σ` em `[0, ∞)`, com `G` linear e o mesmo valor
    inicial, coincidem em `[0, ∞)`. -/
theorem a_equacao_linear_tem_no_maximo_uma_solucao (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ)
    (σ τ : ℝ → Matrix ι ι ℂ)
    (hσ : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => σ r p q) (G (σ s) p q) s)
    (hτ : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => τ r p q) (G (τ s) p q) s)
    (h0 : σ 0 = τ 0) (t : ℝ) (ht : 0 ≤ t) : σ t = τ t :=
  unicidade_no_espaco_normado (comoContinuo G) σ τ
    (fun s hs => (derivada_por_entradas σ (comoContinuo G (σ s)) s).mpr (hσ s hs))
    (fun s hs => (derivada_por_entradas τ (comoContinuo G (τ s)) s).mpr (hτ s hs)) h0 t ht

/-- Existência para `x' = A x` num espaço de Banach: `x t = exp(t·A) ρ`. -/
private theorem existencia_no_espaco_normado {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] [CompleteSpace E] (A : E →L[ℝ] E) (ρ : E) :
    ∃ x : ℝ → E, x 0 = ρ ∧ ∀ s, HasDerivAt x (A (x s)) s := by
  refine ⟨fun t => NormedSpace.exp (t • A) ρ, ?_, fun s => ?_⟩
  · simp [NormedSpace.exp_zero]
  · have h1 : HasDerivAt (fun u : ℝ => NormedSpace.exp (u • A))
        (A * NormedSpace.exp (s • A)) s := hasDerivAt_exp_smul_const' A s
    have h := h1.clm_apply (hasDerivAt_const s ρ)
    simpa using h

/-- ★★ EXISTÊNCIA: `σ t = exp(t·G) ρ` parte de `ρ` e resolve `σ' = G σ` em todo tempo. -/
theorem a_equacao_linear_tem_solucao (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) :
    ∃ σ : ℝ → Matrix ι ι ℂ, σ 0 = ρ ∧
      ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => σ r p q) (G (σ s) p q) s := by
  obtain ⟨x, h0, hd⟩ := existencia_no_espaco_normado (comoContinuo G) ρ
  exact ⟨x, h0, fun s => (derivada_por_entradas x (comoContinuo G (x s)) s).mp (hd s)⟩

end Geral

/-! ## 2. A equação mestra e o corte -/

section Lindblad

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-- ★★★ A EQUAÇÃO MESTRA TEM NO MÁXIMO UMA SOLUÇÃO, para todo Hamiltoniano e todos os saltos. -/
theorem a_equacao_mestra_tem_no_maximo_uma_solucao (H : Matrix ι ι ℂ)
    (L : Fin m → Matrix ι ι ℂ) (σ τ : ℝ → Matrix ι ι ℂ)
    (hσ : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => σ r p q) (lind H L (σ s) p q) s)
    (hτ : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => τ r p q) (lind H L (τ s) p q) s)
    (h0 : σ 0 = τ 0) (t : ℝ) (ht : 0 ≤ t) : σ t = τ t :=
  a_equacao_linear_tem_no_maximo_uma_solucao (lindL H L) σ τ hσ hτ h0 t ht

/-- ★★★ A EQUAÇÃO MESTRA É BEM POSTA: de todo `ρ` parte uma solução em todo tempo, e toda solução
    em `[0, ∞)` com o mesmo valor inicial coincide com ela ali. -/
theorem a_equacao_mestra_e_bem_posta (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) :
    ∃ σ : ℝ → Matrix ι ι ℂ, σ 0 = ρ ∧
      (∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => σ r p q) (lind H L (σ s) p q) s) ∧
      ∀ τ : ℝ → Matrix ι ι ℂ,
        (∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => τ r p q) (lind H L (τ s) p q) s) →
        τ 0 = ρ → ∀ t, 0 ≤ t → τ t = σ t := by
  obtain ⟨σ, h0, hd⟩ := a_equacao_linear_tem_solucao (lindL H L) ρ
  exact ⟨σ, h0, hd, fun τ hτ hτ0 t ht =>
    a_equacao_mestra_tem_no_maximo_uma_solucao H L τ σ hτ (fun s _ p q => hd s p q)
      (hτ0.trans h0.symm) t ht⟩

/-- O gerador de um salto como mapa linear. -/
noncomputable def geradorL (L : Matrix ι ι ℂ) : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun := geradorDe L
  map_add' := geradorDe_add L
  map_smul' c ρ := by
    rw [geradorDe_smul]
    rfl

/-- ★★★ TODA SOLUÇÃO DO CORTE É O TRANSPORTE: com `C² = C`, `Cᴴ = C` e `betatgl > 0`, toda
    solução de `σ' = geradorDe (√betatgl · C) σ` em `[0, ∞)` é `fluxoDe` ali, e tende à leitura. -/
theorem toda_solucao_do_corte_e_o_transporte (C : Matrix ι ι ℂ) (hC : C * C = C)
    (hH : Cᴴ = C) (betatgl : ℝ) (hb : 0 < betatgl) (σ : ℝ → Matrix ι ι ℂ)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (geradorDe (saltoDoCorte betatgl C) (σ s) p q) s) :
    (∀ t, 0 ≤ t → σ t = fluxoDe C (Real.sqrt betatgl) 0 t (σ 0)) ∧
      ∀ p q, Tendsto (fun t => σ t p q) atTop (𝓝 (leituraDe C (σ 0) p q)) := by
  obtain ⟨h0, hd, -, hlim, -⟩ :=
    a_perda_controlada_converge_ao_atrator C hC hH betatgl hb (σ 0)
  have hu : ∀ t, 0 ≤ t → σ t = fluxoDe C (Real.sqrt betatgl) 0 t (σ 0) := fun t ht =>
    a_equacao_linear_tem_no_maximo_uma_solucao (geradorL (saltoDoCorte betatgl C)) σ
      (fun r => fluxoDe C (Real.sqrt betatgl) 0 r (σ 0)) hσ (fun s _ p q => hd s p q)
      h0.symm t ht
  refine ⟨hu, fun p q => (hlim p q).congr' ?_⟩
  filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
  rw [hu t ht]

end Lindblad

/-! ## 3. Os dois transportes das duas leituras -/

theorem mediaL_em_coordenadas (X : M2) : mediaL X = (trace X / 2) • (1 : M2) := by
  rw [mediaL_apply, umAbsoluto, smul_smul]
  congr 1
  ring

theorem C1L_em_coordenadas (X : M2) : C1L X = cz X • sz + cx X • sx := by
  rw [C1L_apply, leituraPz_eq, leituraPx_eq]
  ext i j
  cases i <;> cases j <;> simp [umAbsoluto, sz, sx, cz, cx, Matrix.trace] <;> ring

theorem C2L_em_coordenadas (X : M2) : C2L X = ca X • sa := by
  rw [C2L_apply, leituraPz_eq, leituraPx_eq]
  ext i j
  cases i <;> cases j <;> simp [umAbsoluto, sa, ca, Matrix.trace] <;> ring

/-- ★★ OS DOIS TRANSPORTES COINCIDEM: o transporte em coordenadas e o transporte pelas três
    partes são a mesma função. -/
theorem os_dois_transportes_das_duas_leituras_coincidem (betatgl t : ℝ) (ρ : M2) :
    fluxoDasDuas betatgl t ρ = fluxo betatgl t ρ := by
  rw [fluxoDasDuas, fluxo, mediaL_em_coordenadas, C1L_em_coordenadas, C2L_em_coordenadas]

/-! ## 4. A rotação amortecida -/

/-- A função de Lyapunov da rotação amortecida: `4ω²x² + γ²z² + (γ x − 2ω z)²`. -/
noncomputable def lyapunov (γ ω x z : ℝ) : ℝ :=
  4 * ω ^ 2 * (x * x) + γ ^ 2 * (z * z) + (γ * x - 2 * ω * z) * (γ * x - 2 * ω * z)

theorem lyapunov_nonneg (γ ω x z : ℝ) : 0 ≤ lyapunov γ ω x z :=
  add_nonneg (add_nonneg (mul_nonneg (by positivity) (mul_self_nonneg x))
    (mul_nonneg (sq_nonneg γ) (mul_self_nonneg z))) (mul_self_nonneg _)

/-- ★★★ A ROTAÇÃO AMORTECIDA DECAI: `Q(t) ≤ Q(0)·e^{−κ t}` com `κ = 2γω²/(2ω² + γ²)`. -/
theorem a_rotacao_amortecida_decai (γ ω : ℝ) (hγ : 0 < γ) (hω : ω ≠ 0) (a c : ℝ → ℝ)
    (ha : ∀ s, 0 ≤ s → HasDerivAt a (-γ * a s + ω * c s) s)
    (hc : ∀ s, 0 ≤ s → HasDerivAt c (-ω * a s) s) (t : ℝ) (ht : 0 ≤ t) :
    lyapunov γ ω (a t) (c t)
      ≤ lyapunov γ ω (a 0) (c 0)
        * Real.exp (-(2 * γ * ω ^ 2 / (2 * ω ^ 2 + γ ^ 2) * t)) := by
  have hω2 : 0 < ω ^ 2 := lt_of_le_of_ne (sq_nonneg ω) (Ne.symm (pow_ne_zero 2 hω))
  have hN : 0 < 2 * ω ^ 2 + γ ^ 2 := by positivity
  have hN' : 2 * ω ^ 2 + γ ^ 2 ≠ 0 := hN.ne'
  set κ : ℝ := 2 * γ * ω ^ 2 / (2 * ω ^ 2 + γ ^ 2) with hκ
  have hQd : ∀ s, 0 ≤ s → HasDerivAt (fun r => lyapunov γ ω (a r) (c r))
      (-(2 * γ) * (2 * ω ^ 2 * (a s * a s) + (γ * a s - ω * c s) * (γ * a s - ω * c s)
        + ω ^ 2 * (c s * c s))) s := by
    intro s hs
    unfold lyapunov
    have h1 := ((ha s hs).mul (ha s hs)).const_mul (4 * ω ^ 2)
    have h2 := ((hc s hs).mul (hc s hs)).const_mul (γ ^ 2)
    have h3 := ((ha s hs).const_mul γ).sub ((hc s hs).const_mul (2 * ω))
    refine ((h1.add h2).add (h3.mul h3)).congr_deriv ?_
    simp only [Pi.sub_apply]
    ring
  have hgd : ∀ s, 0 ≤ s → HasDerivAt (fun r => Real.exp (κ * r) * lyapunov γ ω (a r) (c r))
      (Real.exp (κ * s) * (κ * lyapunov γ ω (a s) (c s)
        + -(2 * γ) * (2 * ω ^ 2 * (a s * a s) + (γ * a s - ω * c s) * (γ * a s - ω * c s)
          + ω ^ 2 * (c s * c s)))) s := by
    intro s hs
    have he : HasDerivAt (fun r : ℝ => Real.exp (κ * r)) (Real.exp (κ * s) * κ) s := by
      have h := ((hasDerivAt_id s).const_mul κ).exp
      simpa using h
    refine (he.mul (hQd s hs)).congr_deriv ?_
    ring
  have hneg : ∀ s : ℝ, Real.exp (κ * s) * (κ * lyapunov γ ω (a s) (c s)
        + -(2 * γ) * (2 * ω ^ 2 * (a s * a s) + (γ * a s - ω * c s) * (γ * a s - ω * c s)
          + ω ^ 2 * (c s * c s))) ≤ 0 := by
    intro s
    refine mul_nonpos_of_nonneg_of_nonpos (Real.exp_pos _).le ?_
    have hid : κ * lyapunov γ ω (a s) (c s)
        + -(2 * γ) * (2 * ω ^ 2 * (a s * a s) + (γ * a s - ω * c s) * (γ * a s - ω * c s)
          + ω ^ 2 * (c s * c s))
        = -(2 * γ / (2 * ω ^ 2 + γ ^ 2)
          * (γ ^ 2 * (3 * ω ^ 2 * (a s * a s)
            + (γ * a s - ω * c s) * (γ * a s - ω * c s)))) := by
      rw [hκ, lyapunov]
      field_simp
      ring
    rw [hid, neg_nonpos]
    exact mul_nonneg (by positivity) (mul_nonneg (sq_nonneg γ)
      (add_nonneg (mul_nonneg (by positivity) (mul_self_nonneg _)) (mul_self_nonneg _)))
  have hanti : AntitoneOn (fun r => Real.exp (κ * r) * lyapunov γ ω (a r) (c r))
      (Set.Ici 0) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici 0)
      (fun s hs => (hgd s hs).continuousAt.continuousWithinAt) ?_ ?_
    · intro s hs
      rw [interior_Ici] at hs
      exact (hgd s (le_of_lt hs)).differentiableAt.differentiableWithinAt
    · intro s hs
      rw [interior_Ici] at hs
      rw [(hgd s (le_of_lt hs)).deriv]
      exact hneg s
  have h := hanti (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr ht) ht
  simp only [mul_zero, Real.exp_zero, one_mul] at h
  rw [Real.exp_neg, le_mul_inv_iff₀ (Real.exp_pos _)]
  linarith [h]

/-- ★★★ A ROTAÇÃO AMORTECIDA TENDE A ZERO: com `γ > 0` e `ω ≠ 0`, as duas coordenadas tendem a
    zero. -/
theorem a_rotacao_amortecida_tende_a_zero (γ ω : ℝ) (hγ : 0 < γ) (hω : ω ≠ 0) (a c : ℝ → ℝ)
    (ha : ∀ s, 0 ≤ s → HasDerivAt a (-γ * a s + ω * c s) s)
    (hc : ∀ s, 0 ≤ s → HasDerivAt c (-ω * a s) s) :
    Tendsto a atTop (𝓝 0) ∧ Tendsto c atTop (𝓝 0) := by
  have hω2 : 0 < ω ^ 2 := lt_of_le_of_ne (sq_nonneg ω) (Ne.symm (pow_ne_zero 2 hω))
  have hκ : 0 < 2 * γ * ω ^ 2 / (2 * ω ^ 2 + γ ^ 2) := by positivity
  have hup : Tendsto (fun t : ℝ => lyapunov γ ω (a 0) (c 0)
      * Real.exp (-(2 * γ * ω ^ 2 / (2 * ω ^ 2 + γ ^ 2) * t))) atTop (𝓝 0) := by
    have h := (Real.tendsto_exp_neg_atTop_nhds_zero.comp
      (tendsto_id.const_mul_atTop hκ)).const_mul (lyapunov γ ω (a 0) (c 0))
    rw [mul_zero] at h
    exact h
  have hQ : Tendsto (fun t => lyapunov γ ω (a t) (c t)) atTop (𝓝 0) := by
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hup ?_ ?_
    · exact Filter.Eventually.of_forall (fun t => lyapunov_nonneg γ ω (a t) (c t))
    · filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
      exact a_rotacao_amortecida_decai γ ω hγ hω a c ha hc t ht
  have hsq : ∀ (f : ℝ → ℝ) (k : ℝ), 0 < k →
      (∀ t, k * (f t) ^ 2 ≤ lyapunov γ ω (a t) (c t)) → Tendsto f atTop (𝓝 0) := by
    intro f k hk hle
    have hdiv : Tendsto (fun t => lyapunov γ ω (a t) (c t) / k) atTop (𝓝 0) := by
      have h := hQ.div_const k
      rw [zero_div] at h
      exact h
    have h1 : Tendsto (fun t => (f t) ^ 2) atTop (𝓝 0) := by
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hdiv
        (fun t => sq_nonneg _) (fun t => ?_)
      rw [le_div_iff₀ hk]
      linarith [hle t]
    have h2 := h1.sqrt
    simp only [Real.sqrt_sq_eq_abs, Real.sqrt_zero] at h2
    exact (tendsto_zero_iff_abs_tendsto_zero f).mpr h2
  refine ⟨hsq a (4 * ω ^ 2) (by positivity) (fun t => ?_),
    hsq c (γ ^ 2) (by positivity) (fun t => ?_)⟩
  · unfold lyapunov
    nlinarith [mul_nonneg (sq_nonneg γ) (mul_self_nonneg (c t)),
      mul_self_nonneg (γ * a t - 2 * ω * c t)]
  · unfold lyapunov
    nlinarith [mul_nonneg hω2.le (mul_self_nonneg (a t)),
      mul_self_nonneg (γ * a t - 2 * ω * c t)]

/-! ## 5. A rotação amortecida em `ℂ` -/

private theorem parte_real_da_derivada (f : ℝ → ℂ) (f' : ℂ) (s : ℝ) (h : HasDerivAt f f' s) :
    HasDerivAt (fun r => (f r).re) f'.re s :=
  (Complex.reCLM.hasFDerivAt (x := f s)).comp_hasDerivAt s h

private theorem parte_imaginaria_da_derivada (f : ℝ → ℂ) (f' : ℂ) (s : ℝ)
    (h : HasDerivAt f f' s) : HasDerivAt (fun r => (f r).im) f'.im s :=
  (Complex.imCLM.hasFDerivAt (x := f s)).comp_hasDerivAt s h

private theorem tende_a_zero_pelas_partes (f : ℝ → ℂ)
    (hr : Tendsto (fun t => (f t).re) atTop (𝓝 0))
    (hi : Tendsto (fun t => (f t).im) atTop (𝓝 0)) : Tendsto f atTop (𝓝 0) := by
  have h1 := (Complex.continuous_ofReal.tendsto 0).comp hr
  have h2 := ((Complex.continuous_ofReal.tendsto 0).comp hi).mul_const Complex.I
  have h := h1.add h2
  simp only [Complex.ofReal_zero, zero_mul, add_zero] at h
  refine Tendsto.congr (fun t => ?_) h
  simp only [Function.comp_apply]
  exact Complex.re_add_im (f t)

/-- A rotação amortecida com valores complexos: as partes real e imaginária são, cada uma, a
    rotação amortecida real. -/
theorem a_rotacao_amortecida_complexa (γ ω : ℝ) (hγ : 0 < γ) (hω : ω ≠ 0) (y w : ℝ → ℂ)
    (hy : ∀ s, 0 ≤ s → HasDerivAt y (((-γ : ℝ) : ℂ) * y s + ((ω : ℝ) : ℂ) * w s) s)
    (hw : ∀ s, 0 ≤ s → HasDerivAt w (((-ω : ℝ) : ℂ) * y s) s) :
    Tendsto y atTop (𝓝 0) ∧ Tendsto w atTop (𝓝 0) := by
  have hre := a_rotacao_amortecida_tende_a_zero γ ω hγ hω (fun r => (y r).re)
    (fun r => (w r).re)
    (fun s hs => by
      refine (parte_real_da_derivada y _ s (hy s hs)).congr_deriv ?_
      rw [Complex.add_re, Complex.re_ofReal_mul, Complex.re_ofReal_mul])
    (fun s hs => by
      refine (parte_real_da_derivada w _ s (hw s hs)).congr_deriv ?_
      rw [Complex.re_ofReal_mul])
  have him := a_rotacao_amortecida_tende_a_zero γ ω hγ hω (fun r => (y r).im)
    (fun r => (w r).im)
    (fun s hs => by
      refine (parte_imaginaria_da_derivada y _ s (hy s hs)).congr_deriv ?_
      rw [Complex.add_im, Complex.im_ofReal_mul, Complex.im_ofReal_mul])
    (fun s hs => by
      refine (parte_imaginaria_da_derivada w _ s (hw s hs)).congr_deriv ?_
      rw [Complex.im_ofReal_mul])
  exact ⟨tende_a_zero_pelas_partes y hre.1 him.1, tende_a_zero_pelas_partes w hre.2 him.2⟩

/-! ## 6. O psíon com Hamiltoniano e preço converge -/

/-- ★★★★ O PSÍON COM PREÇO CONVERGE: com `betatgl > 0` e `ω ≠ 0`, toda solução da equação mestra
    do psíon em `[0, ∞)` tende a `tr σ(0)·½·1`, entrada a entrada. -/
theorem o_psion_com_preco_converge (betatgl ω : ℝ) (hb : 0 < betatgl) (hω : ω ≠ 0)
    (σ : ℝ → Matrix Bool Bool ℂ)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lindPsion betatgl ω (σ s) p q) s) (p q : Bool) :
    Tendsto (fun t => σ t p q) atTop (𝓝 ((trace (σ 0) • umAbsoluto) p q)) := by
  have dff : ∀ s, 0 ≤ s → HasDerivAt (fun r => σ r false false)
      (-Complex.I * ((ω : ℂ) / 2) * (σ s true false - σ s false true)) s := fun s hs => by
    have h := hσ s hs false false
    rwa [lindPsion_ff betatgl ω hb.le] at h
  have dft : ∀ s, 0 ≤ s → HasDerivAt (fun r => σ r false true)
      (-Complex.I * ((ω : ℂ) / 2) * (σ s true true - σ s false false)
        - (betatgl : ℂ) / 2 * σ s false true) s := fun s hs => by
    have h := hσ s hs false true
    rwa [lindPsion_ft betatgl ω hb.le] at h
  have dtf : ∀ s, 0 ≤ s → HasDerivAt (fun r => σ r true false)
      (-Complex.I * ((ω : ℂ) / 2) * (σ s false false - σ s true true)
        - (betatgl : ℂ) / 2 * σ s true false) s := fun s hs => by
    have h := hσ s hs true false
    rwa [lindPsion_tf betatgl ω hb.le] at h
  have dtt : ∀ s, 0 ≤ s → HasDerivAt (fun r => σ r true true)
      (-Complex.I * ((ω : ℂ) / 2) * (σ s false true - σ s true false)) s := fun s hs => by
    have h := hσ s hs true true
    rwa [lindPsion_tt betatgl ω hb.le] at h
  have hT : ∀ t, 0 ≤ t →
      σ t false false + σ t true true = σ 0 false false + σ 0 true true := by
    intro t ht
    have h : σ t false false + σ t true true
        = ((Real.exp (0 * t) : ℝ) : ℂ) * (σ 0 false false + σ 0 true true) :=
      a_equacao_escalar 0 (fun r => σ r false false + σ r true true) (fun s hs => by
        refine ((dff s hs).add (dtt s hs)).congr_deriv ?_
        simp only [Complex.ofReal_zero, zero_mul]
        ring) t ht
    simpa using h
  have hU : Tendsto (fun t => σ t false true + σ t true false) atTop (𝓝 0) := by
    have hlim : Tendsto (fun t : ℝ => ((Real.exp (-(betatgl / 2 * t)) : ℝ) : ℂ)
        * (σ 0 false true + σ 0 true false)) atTop (𝓝 0) := by
      have h := (tende_exp (betatgl / 2) (by linarith)).mul_const
        (σ 0 false true + σ 0 true false)
      rwa [zero_mul] at h
    refine hlim.congr' ?_
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    have h : σ t false true + σ t true false
        = ((Real.exp (-(betatgl / 2) * t) : ℝ) : ℂ) * (σ 0 false true + σ 0 true false) :=
      a_equacao_escalar (-(betatgl / 2)) (fun r => σ r false true + σ r true false)
        (fun s hs => by
          refine ((dft s hs).add (dtf s hs)).congr_deriv ?_
          push_cast
          ring) t ht
    rw [h, neg_mul]
  obtain ⟨hY, hW⟩ := a_rotacao_amortecida_complexa (betatgl / 2) ω (by linarith) hω
    (fun r => -Complex.I * (σ r false true - σ r true false))
    (fun r => σ r false false - σ r true true)
    (fun s hs => by
      refine (((dft s hs).sub (dtf s hs)).const_mul (-Complex.I)).congr_deriv ?_
      push_cast
      linear_combination (-(ω : ℂ) * (σ s false false - σ s true true)) * Complex.I_sq)
    (fun s hs => by
      refine ((dff s hs).sub (dtt s hs)).congr_deriv ?_
      push_cast
      ring)
  have hV : Tendsto (fun t => σ t false true - σ t true false) atTop (𝓝 0) := by
    have h := hY.const_mul Complex.I
    rw [mul_zero] at h
    refine Tendsto.congr (fun t => ?_) h
    linear_combination (-(σ t false true - σ t true false)) * Complex.I_sq
  have eff : (trace (σ 0) • umAbsoluto) false false
      = (σ 0 false false + σ 0 true true) / 2 := by
    simp [umAbsoluto, Matrix.trace]
    ring
  have eft : (trace (σ 0) • umAbsoluto) false true = 0 := by
    simp [umAbsoluto]
  have etf : (trace (σ 0) • umAbsoluto) true false = 0 := by
    simp [umAbsoluto]
  have ett : (trace (σ 0) • umAbsoluto) true true
      = (σ 0 false false + σ 0 true true) / 2 := by
    simp [umAbsoluto, Matrix.trace]
    ring
  cases p <;> cases q
  · rw [eff]
    have h := (hW.const_add (σ 0 false false + σ 0 true true)).div_const 2
    rw [add_zero] at h
    refine h.congr' ?_
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    rw [← hT t ht]
    ring
  · rw [eft]
    have h := (hU.add hV).div_const 2
    simp only [add_zero, zero_div] at h
    refine Tendsto.congr (fun t => ?_) h
    ring
  · rw [etf]
    have h := (hU.sub hV).div_const 2
    simp only [sub_zero, zero_div] at h
    refine Tendsto.congr (fun t => ?_) h
    ring
  · rw [ett]
    have h := (hW.const_sub (σ 0 false false + σ 0 true true)).div_const 2
    rw [sub_zero] at h
    refine h.congr' ?_
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    rw [← hT t ht]
    ring

/-- ★★★ Com traço um, toda solução do psíon com preço tende ao Um Absoluto `½·1`. -/
theorem o_psion_com_preco_converge_ao_um_absoluto (betatgl ω : ℝ) (hb : 0 < betatgl)
    (hω : ω ≠ 0) (σ : ℝ → Matrix Bool Bool ℂ)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lindPsion betatgl ω (σ s) p q) s)
    (h1 : trace (σ 0) = 1) (p q : Bool) :
    Tendsto (fun t => σ t p q) atTop (𝓝 (umAbsoluto p q)) := by
  have h := o_psion_com_preco_converge betatgl ω hb hω σ hσ p q
  rwa [h1, one_smul] at h

/-- ★★★★ O PSÍON COM PREÇO É BEM POSTO E CONVERGE: de todo `ρ` parte uma solução em todo tempo,
    ela é a única em `[0, ∞)`, e tende a `tr ρ·½·1`. -/
theorem o_psion_com_preco_e_bem_posto_e_converge (betatgl ω : ℝ) (hb : 0 < betatgl)
    (hω : ω ≠ 0) (ρ : Matrix Bool Bool ℂ) :
    ∃ σ : ℝ → Matrix Bool Bool ℂ, σ 0 = ρ ∧
      (∀ (s : ℝ) (p q : Bool),
        HasDerivAt (fun r => σ r p q) (lindPsion betatgl ω (σ s) p q) s) ∧
      (∀ τ : ℝ → Matrix Bool Bool ℂ,
        (∀ s, 0 ≤ s → ∀ p q,
          HasDerivAt (fun r => τ r p q) (lindPsion betatgl ω (τ s) p q) s) →
        τ 0 = ρ → ∀ t, 0 ≤ t → τ t = σ t) ∧
      ∀ p q : Bool, Tendsto (fun t => σ t p q) atTop (𝓝 ((trace ρ • umAbsoluto) p q)) := by
  obtain ⟨σ, h0, hd, hu⟩ :=
    a_equacao_mestra_e_bem_posta (hamiltoniano ω) ![saltoDoCorte betatgl Pz] ρ
  refine ⟨σ, h0, hd, hu, fun p q => ?_⟩
  have h := o_psion_com_preco_converge betatgl ω hb hω σ (fun s _ p q => hd s p q) p q
  rwa [h0] at h

end TGLExt.ACosturaDaEquacaoMestra
