import TGLExt.AEquacaoDoCampoDaFronteira

/-!
# O sinal de Weyl: `ξ = 1/6`, `−ξR` e o termo cinético `−` andam juntos

A densidade de `ALagrangianaCompletaEmH4` usa o acoplamento conforme `ξ = 1/6` com o sinal negativo
`−ξR|Ψ|²`. Aqui se prova, nas métricas conformes à de Minkowski, `g = Ω²·η` com `(−,+,+,+)`, uma
identidade ponto a ponto e quando o seu resto some. Leitura [INPUT]: o resto nulo em todo `χ` é
a invariância de Weyl deste par de termos.

Com `Ψ = χ/Ω` e o escalar de Ricci `R = −6·Ω⁻³·□Ω` [KNOWN: Wald, 1984], que entra como definição
e não é calculado da métrica, a densidade `√−g·(s·g^{μν}∇_μΨ*∇_νΨ − ξR⟨Ψ, OΨ⟩)` é a densidade
plana de `χ`, menos `s` vezes uma divergência total, mais um resto
`(□Ω/Ω)·(s·|χ|² + 6ξ⟨χ, Oχ⟩)`.

* ★★★★ `a_identidade_de_weyl`: a identidade acima, ponto a ponto.
* ★★★ `o_resto_some_sse`: com `O = 1`, o resto some em todo `χ` ⇔ `s + 6ξ = 0`; com `ξ = 1/6` isso
  obriga `s = −1`.
* ★★★ PAREDE `weyl_pede_o_operador_um`: com `s = −1`, `ξ = 1/6` e `O` hermitiano, o resto some em
  todo `χ` ⇔ `O = 1`. Com outro `O` hermitiano o resto não some.

A massa `m²` e o termo `betatgl·K` não entram nesta conta. `AFronteira` não é tocada.
Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OSinalDeWeyl

open Matrix
open TGLExt.ALagrangianaCompletaEmH4 TGLExt.AEquacaoDoCampoDaFronteira
open scoped ContDiff

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- `□Ω = η^{μμ}∂_μ∂_μΩ`. -/
noncomputable def ondaPlana (v : Fin 4 → E) (Om : E → ℝ) (x : E) : ℝ :=
  ∑ μ, eta μ μ * d v μ (d v μ Om) x

/-- O escalar de Ricci de `Ω²·η`, `R = −6·Ω⁻³·□Ω` [KNOWN: Wald, 1984]: entra como definição. -/
noncomputable def curvaturaConforme (v : Fin 4 → E) (Om : E → ℝ) (x : E) : ℝ :=
  -6 * ondaPlana v Om x / Om x ^ 3

/-- `η^{μμ}·Re⟨∂_μu, ∂_μu⟩`. -/
noncomputable def cinetico (v : Fin 4 → E) (u : E → H4 → ℂ) (x : E) : ℝ :=
  ∑ μ, eta μ μ * prod (d v μ u x) (d v μ u x)

/-- A corrente `V_μ = |χ|²·Ω⁻¹·∂_μΩ`. -/
noncomputable def corrente (v : Fin 4 → E) (Om : E → ℝ) (chi : E → H4 → ℂ) (μ : Fin 4) (x : E) : ℝ :=
  prod (chi x) (chi x) * ((Om x)⁻¹ * d v μ Om x)

theorem d_da_inversa {Om : E → ℝ} (hO : Differentiable ℝ Om) (x : E)
    (h0 : Om x ≠ 0) : HasFDerivAt (fun y => (Om y)⁻¹) (-((Om x ^ 2)⁻¹) • fderiv ℝ Om x) x := by
  have h := (hasDerivAt_inv h0).comp_hasFDerivAt x (hO x).hasFDerivAt
  exact h

theorem d_do_reescalado (v : Fin 4 → E) (μ : Fin 4) {Om : E → ℝ} {chi : E → H4 → ℂ}
    (hO : Differentiable ℝ Om) (hc : Differentiable ℝ chi) (x : E) (h0 : Om x ≠ 0) :
    d v μ (fun y => (Om y)⁻¹ • chi y) x
      = (Om x)⁻¹ • d v μ chi x + (-(Om x ^ 2)⁻¹ * d v μ Om x) • chi x := by
  have h := ((d_da_inversa hO x h0).smul (hc x).hasFDerivAt).fderiv
  unfold d
  rw [show (fun y => (Om y)⁻¹ • chi y) = (fun y => (Om y)⁻¹) • chi from rfl, h]
  simp [ContinuousLinearMap.smulRight_apply]

theorem d_da_norma {chi : E → H4 → ℂ} (hc : Differentiable ℝ chi)
    (x : E) : HasFDerivAt (fun y => prod (chi y) (chi y))
      ((forma.precompR E (chi x) (fderiv ℝ chi x)) + forma.precompL E (fderiv ℝ chi x) (chi x)) x :=
  forma.hasFDerivAt_of_bilinear (hc x).hasFDerivAt (hc x).hasFDerivAt

theorem d_da_corrente (v : Fin 4 → E) (μ : Fin 4) {Om : E → ℝ} {chi : E → H4 → ℂ}
    (hO : ContDiff ℝ 2 Om) (hc : ContDiff ℝ 1 chi) (x : E) (h0 : Om x ≠ 0) :
    d v μ (corrente v Om chi μ) x
      = 2 * prod (chi x) (d v μ chi x) * ((Om x)⁻¹ * d v μ Om x)
        + prod (chi x) (chi x) * (-(Om x ^ 2)⁻¹ * d v μ Om x * d v μ Om x
          + (Om x)⁻¹ * d v μ (d v μ Om) x) := by
  have dO := hO.differentiable (by norm_num)
  have dc := hc.differentiable (by norm_num)
  have d2 : Differentiable ℝ (d v μ Om) := (d_lisa v μ (n := 1) hO).differentiable (by norm_num)
  have h := ((d_da_norma dc x).mul
    ((d_da_inversa dO x h0).mul (d2 x).hasFDerivAt)).fderiv
  have e : corrente v Om chi μ = (fun y => prod (chi y) (chi y)) *
    ((fun y => (Om y)⁻¹) * d v μ Om) := rfl
  conv_lhs => unfold d
  rw [e, h]
  have hpre : ((forma.precompR E (chi x) (fderiv ℝ chi x))
      + forma.precompL E (fderiv ℝ chi x) (chi x)) (v μ) = 2 * prod (chi x) (d v μ chi x) := by
    change prod (chi x) (d v μ chi x) + prod (d v μ chi x) (chi x) = _
    rw [prod_simetrico (d v μ chi x) (chi x)]
    ring
  rw [_root_.add_apply, _root_.smul_apply, _root_.smul_apply, hpre]
  change prod (chi x) (chi x) * ((Om x)⁻¹ * d v μ (d v μ Om) x
    + d v μ Om x * (-(Om x ^ 2)⁻¹ * d v μ Om x))
    + ((Om x)⁻¹ * d v μ Om x) * (2 * prod (chi x) (d v μ chi x)) = _
  ring

/-- ★★★★ A IDENTIDADE DE WEYL: com `g = Ω²η` e `Ψ = χ/Ω`, a densidade cinética mais o acoplamento
    a `R` é a densidade plana de `χ`, menos `s` vezes uma divergência total, mais o resto
    `(□Ω/Ω)·(s·|χ|² + 6ξ⟨χ, Oχ⟩)`. -/
theorem a_identidade_de_weyl (v : Fin 4 → E) {Om : E → ℝ} {chi : E → H4 → ℂ} (hO : ContDiff ℝ 2 Om)
    (hc : ContDiff ℝ 1 chi) (M : Matrix H4 H4 ℂ) (s xi : ℝ) (x : E) (h0 : Om x ≠ 0) :
    Om x ^ 4 * (s * ((Om x ^ 2)⁻¹ * cinetico v (fun y => (Om y)⁻¹ • chi y) x)
        - xi * curvaturaConforme v Om x * media M ((Om x)⁻¹ • chi x))
      = s * cinetico v chi x - s * ∑ μ, eta μ μ * d v μ (corrente v Om chi μ) x
        + ondaPlana v Om x / Om x * (s * prod (chi x) (chi x) + 6 * xi * media M (chi x)) := by
  have dO := hO.differentiable (by norm_num)
  have dc := hc.differentiable (by norm_num)
  have hm : media M ((Om x)⁻¹ • chi x) = (Om x ^ 2)⁻¹ * media M (chi x) := by
    have e : ∀ (c : ℝ) (u w : H4 → ℂ), prod (c • u) (c • w) = c ^ 2 * prod u w := fun c u w => by
      rw [← forma_apply, ← forma_apply, map_smul, map_smul, _root_.smul_apply, smul_eq_mul,
        smul_eq_mul]
      ring
    rw [media, mulVec_smul, e, inv_pow]
    rfl
  have hp : ∀ μ, prod (d v μ (fun y => (Om y)⁻¹ • chi y) x) (d v μ (fun y => (Om y)⁻¹ • chi y) x)
      = (Om x)⁻¹ ^ 2 * prod (d v μ chi x) (d v μ chi x)
        + 2 * ((Om x)⁻¹ * (-(Om x ^ 2)⁻¹ * d v μ Om x)) * prod (chi x) (d v μ chi x)
        + (-(Om x ^ 2)⁻¹ * d v μ Om x) ^ 2 * prod (chi x) (chi x) := by
    intro μ
    rw [d_do_reescalado v μ dO dc x h0, ← forma_apply]
    simp only [map_add, map_smul, _root_.add_apply, _root_.smul_apply, smul_eq_mul, forma_apply]
    rw [prod_simetrico (d v μ chi x) (chi x)]
    ring
  have key : Om x ^ 4 * (s * ((Om x ^ 2)⁻¹ * cinetico v (fun y => (Om y)⁻¹ • chi y) x))
      = s * cinetico v chi x - s * ∑ μ, eta μ μ * d v μ (corrente v Om chi μ) x
        + ondaPlana v Om x / Om x * (s * prod (chi x) (chi x)) := by
    simp only [cinetico, ondaPlana, Finset.mul_sum, Finset.sum_div, Finset.sum_mul,
      ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun μ _ => ?_
    rw [hp μ, d_da_corrente v μ hO hc x h0]
    field_simp
    ring
  rw [mul_sub, key, hm, curvaturaConforme]
  field_simp
  ring

/-- ★★★ OS DOIS SINAIS ANDAM JUNTOS: com `O = 1`, o resto some em todo `χ` se, e só se,
    `s + 6ξ = 0`. Com `ξ = 1/6`, o termo cinético tem de ser `−`. -/
theorem o_resto_some_sse (s xi : ℝ) :
    (∀ u : H4 → ℂ, s * prod u u + 6 * xi * media 1 u = 0) ↔ s + 6 * xi = 0 := by
  have e : ∀ u : H4 → ℂ, media 1 u = prod u u := fun u => by rw [media, one_mulVec]
  constructor
  · intro h
    have h1 := h (Pi.single (false, false) 1)
    have h2 : prod (Pi.single (false, false) 1 : H4 → ℂ) (Pi.single (false, false) 1) = 1 := by
      rw [prod, Finset.sum_eq_single (false, false)]
      · simp
      · intro i _ hi
        simp [Pi.single_eq_of_ne hi]
      · simp
    rw [e, h2] at h1
    linarith
  · intro h u
    rw [e, ← add_mul, h, zero_mul]

/-- ★★★ Com `ξ = 1/6` e `O = 1`, o resto some em todo `χ` se, e só se, `s = −1`. -/
theorem weyl_fixa_o_sinal_cinetico (s : ℝ) :
    (∀ u : H4 → ℂ, s * prod u u + 6 * (1 / 6) * media 1 u = 0) ↔ s = -1 := by
  rw [o_resto_some_sse]
  constructor <;> intro h <;> linarith

/-- ★★★ PAREDE: com `s = −1`, `ξ = 1/6` e `O` hermitiano, o resto some em todo `χ` se, e só se,
    `O = 1`. -/
theorem weyl_pede_o_operador_um {M : Matrix H4 H4 ℂ} (hM : M.IsHermitian) :
    (∀ u : H4 → ℂ, -1 * prod u u + 6 * (1 / 6) * media M u = 0) ↔ M = 1 := by
  constructor
  · intro h
    have h0 : ∀ u : H4 → ℂ, prod u ((M - 1) *ᵥ u) = 0 := fun u => by
      have h1 := h u
      have h2 : prod u ((M - 1) *ᵥ u) = media M u - prod u u := by
        rw [sub_mulVec, one_mulVec, ← forma_apply, map_sub]
        rfl
      rw [h2]
      linarith
    have hH : (M - 1).IsHermitian := hM.sub isHermitian_one
    -- polarização
    have h1 : ∀ u w : H4 → ℂ, prod u ((M - 1) *ᵥ w) = 0 := fun u w => by
      have h2 := h0 (u + w)
      rw [mulVec_add, ← forma_apply] at h2
      simp only [map_add, _root_.add_apply, forma_apply] at h2
      rw [h0 u, h0 w, o_hermitiano_passa hH w u] at h2
      linarith
    have h3 : ∀ w : H4 → ℂ, (M - 1) *ᵥ w = 0 := fun w => prod_definido _ (h1 _ w)
    have h4 : M - 1 = 0 := by
      ext i j
      have h5 := congrFun (h3 (Pi.single j 1)) i
      simpa using h5
    exact sub_eq_zero.mp h4
  · rintro rfl u
    rw [media, one_mulVec]
    ring

end TGLExt.OSinalDeWeyl
