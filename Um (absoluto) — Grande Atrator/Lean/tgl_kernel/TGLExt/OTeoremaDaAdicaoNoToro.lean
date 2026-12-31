import TGLExt.ALeiDeGrupoDaCurvaDoTraco

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# O teorema de adição de `℘` no toro (v421, candidato, 30/12/2026)

Fecha o [OPEN] `AdicaoNoToro` de `ALeiDeGrupoDaCurvaDoTraco`: o mapa do toro
`z ↦ (℘(z), ℘′(z)/2)` na curva do traço é homomorfismo onde está definido, sem hipótese.
O Mathlib v4.31 tem `℘`, a cúbica e o polo duplo, mas não o teorema de adição; aqui ele é
derivado.

Caminho (sem teoria de funções elípticas além do Mathlib):
1. A rede é contável; o complemento de uma rede (e de uma rede transladada) é conexo.
2. `℘″ = 6℘² − g₂/2`: derivar a cúbica onde `℘′ ≠ 0`; nos zeros de `℘′`, zeros isolados e
   continuidade (`℘′` não é identicamente zero: perto de `0`, `℘′ ≈ −2/z³`).
3. A abscissa do terceiro ponto da corda por `z` e `c − z` tem derivada zero; perto de `0` ela é
   uma fração contínua que vale `℘(c)` em `0`. Logo é `℘(c)` num aberto.
4. Identidade analítica: `(℘′(z) − ℘′(c − z))² = 4(℘(c) + ℘(z) + ℘(c − z))(℘(z) − ℘(c − z))²`
   em todo o complemento.
5. Abscissa da soma pela corda; ordenada da soma derivando a abscissa; abscissas iguais pelo
   limite da corda, que cai na tangente do Kimi.

Parede: no meio período `1/2` a ordenada morre e o dobro cai na rede, onde `℘` não é contínua.
-/

namespace TGLExt.OTeoremaDaAdicaoNoToro

open Filter Topology Set

variable (L : PeriodPair)

/-! ## 1. A rede é contável e o seu complemento é conexo -/

theorem rede_contavel : (L.lattice : Set ℂ).Countable :=
  countable_of_Lindelof_of_discrete (X := L.lattice)

theorem fora_da_rede_conexo : IsPreconnected (L.lattice : Set ℂ)ᶜ :=
  (Set.Countable.isConnected_compl_of_one_lt_rank (by simp) (rede_contavel L)).isPreconnected

theorem fora_da_rede_aberto : IsOpen (L.lattice : Set ℂ)ᶜ :=
  L.isClosed_lattice.isOpen_compl

theorem tem_derivada (z : ℂ) (hz : z ∉ L.lattice) :
    HasDerivAt L.weierstrassP (L.derivWeierstrassP z) z := by
  have h := ((L.analyticOnNhd_weierstrassP z hz).differentiableAt).hasDerivAt
  rwa [L.deriv_weierstrassP] at h

theorem tem_derivada_da_derivada (z : ℂ) (hz : z ∉ L.lattice) :
    HasDerivAt L.derivWeierstrassP (deriv L.derivWeierstrassP z) z :=
  ((L.analyticOnNhd_derivWeierstrassP z hz).differentiableAt).hasDerivAt

/-- Perto de `0`: `℘(z) = ℘₀(z) + 1/z²`, com `℘₀ = ℘[L − 0]` analítica em `0`. -/
theorem p_perto_de_zero (z : ℂ) :
    L.weierstrassP z = L.weierstrassPExcept 0 z + 1 / z ^ 2 := by
  have h := L.weierstrassPExcept_def (0 : L.lattice) z
  simp only [Submodule.coe_zero, sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true,
    zero_pow, div_zero, zero_sub] at h
  rw [h]
  ring

theorem dp_perto_de_zero (z : ℂ) :
    L.derivWeierstrassP z = L.derivWeierstrassPExcept 0 z - 2 / z ^ 3 := by
  have h := L.derivWeierstrassPExcept_def (0 : L.lattice) z
  simp only [Submodule.coe_zero, sub_zero] at h
  rw [h]
  ring

/-- Perto de `0`, fora de `0`, não há ponto da rede. -/
theorem perto_de_zero_fora_da_rede : ∀ᶠ z in 𝓝[≠] (0 : ℂ), z ∉ L.lattice := by
  have h := L.compl_lattice_sdiff_singleton_mem_nhds 0
  filter_upwards [nhdsWithin_le_nhds h, self_mem_nhdsWithin] with z hz hz0
  intro hl
  exact hz ⟨hl, hz0⟩

/-- `℘′` não é identicamente zero perto de `0`. -/
theorem existe_dp_nao_nulo : ∃ z, z ∉ L.lattice ∧ L.derivWeierstrassP z ≠ 0 := by
  have hk : Tendsto (L.derivWeierstrassPExcept 0) (𝓝[≠] 0) (𝓝 0) := by
    have := (L.analyticAt_derivWeierstrassPExcept 0).continuousAt.tendsto
    rw [L.derivWeierstrassPExcept_zero_zero] at this
    exact this.mono_left nhdsWithin_le_nhds
  have h1 : ∀ᶠ z in 𝓝[≠] (0 : ℂ), ‖L.derivWeierstrassPExcept 0 z‖ < 1 :=
    hk.norm.eventually (gt_mem_nhds (by norm_num))
  have h2 : ∀ᶠ z in 𝓝[≠] (0 : ℂ), ‖z‖ < 1 := by
    have : ∀ᶠ z in 𝓝 (0 : ℂ), ‖z‖ < 1 := by
      filter_upwards [Metric.ball_mem_nhds (0 : ℂ) one_pos] with z hz
      simpa using hz
    exact this.filter_mono nhdsWithin_le_nhds
  obtain ⟨z, hz, h1z, h2z, hz0⟩ := ((perto_de_zero_fora_da_rede L).and (h1.and
    (h2.and self_mem_nhdsWithin))).exists
  refine ⟨z, hz, fun h => ?_⟩
  rw [dp_perto_de_zero, sub_eq_zero] at h
  rw [h] at h1z
  have hz0' : z ≠ 0 := hz0
  have hn : ‖z‖ ^ 3 < 1 := by
    have := norm_nonneg z
    calc ‖z‖ ^ 3 ≤ ‖z‖ ^ 1 := pow_le_pow_of_le_one this h2z.le (by norm_num)
      _ < 1 := by simpa using h2z
  have hpos : 0 < ‖z‖ ^ 3 := by positivity
  rw [norm_div, norm_pow, Complex.norm_two] at h1z
  rw [div_lt_one hpos] at h1z
  linarith

/-! ## 2. A equação de segunda ordem: `℘″ = 6℘² − g₂/2` -/

theorem a_equacao_de_segunda_ordem (z : ℂ) (hz : z ∉ L.lattice) :
    deriv L.derivWeierstrassP z = 6 * L.weierstrassP z ^ 2 - L.g₂ / 2 := by
  -- onde `℘′ ≠ 0`, derivar a cúbica
  have hloc : ∀ u, u ∉ L.lattice → L.derivWeierstrassP u ≠ 0 →
      deriv L.derivWeierstrassP u = 6 * L.weierstrassP u ^ 2 - L.g₂ / 2 := by
    intro u hu hdu
    have h1 := (tem_derivada_da_derivada L u hu).pow 2
    have h2 := ((tem_derivada L u hu).pow 3).const_mul 4
    have h3 := (tem_derivada L u hu).const_mul L.g₂
    have hF := h1.sub ((h2.sub h3).sub_const L.g₃)
    have h0 : (L.derivWeierstrassP ^ 2 - fun x => ((fun y => 4 * (L.weierstrassP ^ 3) y) -
        fun y => L.g₂ * L.weierstrassP y) x - L.g₃) =ᶠ[𝓝 u] fun _ => 0 := by
      filter_upwards [(fora_da_rede_aberto L).mem_nhds hu] with x hx
      simp only [Pi.sub_apply, Pi.pow_apply]
      rw [L.derivWeierstrassP_sq x hx]
      ring
    have hd := hF.unique ((hasDerivAt_const u (0 : ℂ)).congr_of_eventuallyEq h0)
    norm_num at hd
    have : L.derivWeierstrassP u *
        (2 * deriv L.derivWeierstrassP u - (12 * L.weierstrassP u ^ 2 - L.g₂)) = 0 := by
      linear_combination hd
    rcases mul_eq_zero.mp this with h | h
    · exact absurd h hdu
    · linear_combination h / 2
  by_cases hdz : L.derivWeierstrassP z = 0
  · rcases (L.analyticOnNhd_derivWeierstrassP z hz).eventually_eq_zero_or_eventually_ne_zero
      with h | h
    · exfalso
      have hall :=
        (L.analyticOnNhd_derivWeierstrassP).eqOn_zero_of_preconnected_of_eventuallyEq_zero
        (fora_da_rede_conexo L) hz h
      obtain ⟨u, hu, hdu⟩ := existe_dp_nao_nulo L
      exact hdu (hall hu)
    · have hc : ContinuousAt (fun u => deriv L.derivWeierstrassP u -
          (6 * L.weierstrassP u ^ 2 - L.g₂ / 2)) z :=
        (((L.analyticOnNhd_derivWeierstrassP).deriv z hz).continuousAt).sub
          ((((L.analyticOnNhd_weierstrassP z hz).continuousAt).pow 2).const_mul 6 |>.sub
            continuousAt_const)
      have hev : ∀ᶠ u in 𝓝[≠] z, deriv L.derivWeierstrassP u -
          (6 * L.weierstrassP u ^ 2 - L.g₂ / 2) = 0 := by
        filter_upwards [h, nhdsWithin_le_nhds ((fora_da_rede_aberto L).mem_nhds hz)]
          with u hu hu'
        rw [hloc u hu' hu, sub_self]
      have ht := hc.tendsto.mono_left (nhdsWithin_le_nhds (s := {z}ᶜ))
      have ht0 : Tendsto (fun u => deriv L.derivWeierstrassP u -
          (6 * L.weierstrassP u ^ 2 - L.g₂ / 2)) (𝓝[≠] z) (𝓝 0) :=
        tendsto_const_nhds.congr' (hev.mono fun u hu => hu.symm)
      have := tendsto_nhds_unique ht ht0
      exact sub_eq_zero.mp this
  · exact hloc z hz hdz

theorem tem_derivada_segunda (z : ℂ) (hz : z ∉ L.lattice) :
    HasDerivAt L.derivWeierstrassP (6 * L.weierstrassP z ^ 2 - L.g₂ / 2) z := by
  rw [← a_equacao_de_segunda_ordem L z hz]
  exact tem_derivada_da_derivada L z hz


/-! ## 3. A corda pelos pontos `z` e `c − z` é constante -/

theorem tem_derivada_refletida (c z : ℂ) (hcz : c - z ∉ L.lattice) :
    HasDerivAt (fun u => L.weierstrassP (c - u)) (-L.derivWeierstrassP (c - z)) z := by
  have := (tem_derivada L (c - z) hcz).comp z ((hasDerivAt_id' z).const_sub c)
  exact this.congr_deriv (by ring)

theorem tem_derivada_segunda_refletida (c z : ℂ) (hcz : c - z ∉ L.lattice) :
    HasDerivAt (fun u => L.derivWeierstrassP (c - u))
      (-(6 * L.weierstrassP (c - z) ^ 2 - L.g₂ / 2)) z := by
  have := (tem_derivada_segunda L (c - z) hcz).comp z ((hasDerivAt_id' z).const_sub c)
  exact this.congr_deriv (by ring)

/-- A abscissa do terceiro ponto da corda por `z` e `c − z`: `λ²/4 − ℘(z) − ℘(c − z)`. -/
noncomputable def corda (c z : ℂ) : ℂ :=
  ((L.derivWeierstrassP z - L.derivWeierstrassP (c - z)) /
    (L.weierstrassP z - L.weierstrassP (c - z))) ^ 2 / 4 - L.weierstrassP z -
      L.weierstrassP (c - z)

/-- ★★★★ A CORDA NÃO SE MOVE: a derivada da abscissa do terceiro ponto é zero. -/
theorem a_corda_tem_derivada_nula (c z : ℂ) (hz : z ∉ L.lattice) (hcz : c - z ∉ L.lattice)
    (hx : L.weierstrassP z ≠ L.weierstrassP (c - z)) :
    HasDerivAt (corda L c) 0 z := by
  have hP1 := tem_derivada L z hz
  have hD1 := tem_derivada_segunda L z hz
  have hP2 := tem_derivada_refletida L c z hcz
  have hD2 := tem_derivada_segunda_refletida L c z hcz
  have hd : L.weierstrassP z - L.weierstrassP (c - z) ≠ 0 := sub_ne_zero.mpr hx
  have hF := ((((hD1.sub hD2).div (hP1.sub hP2) hd).pow 2).div_const 4 |>.sub hP1).sub hP2
  refine hF.congr_deriv ?_
  have h1 := L.derivWeierstrassP_sq z hz
  have h2 := L.derivWeierstrassP_sq (c - z) hcz
  simp only [Pi.sub_apply, Pi.div_apply]
  generalize L.weierstrassP z = x₁ at h1 hd ⊢
  generalize L.weierstrassP (c - z) = x₂ at h2 hd ⊢
  generalize L.derivWeierstrassP z = y₁ at h1 ⊢
  generalize L.derivWeierstrassP (c - z) = y₂ at h2 ⊢
  have hN : (6 * x₁ ^ 2 + 6 * x₂ ^ 2 - L.g₂) * (x₁ - x₂) - (y₁ ^ 2 - y₂ ^ 2) -
      2 * (x₁ - x₂) ^ 3 = 0 := by linear_combination (-1 : ℂ) * h1 + h2
  have hk : ((2 : ℕ) : ℂ) * ((y₁ - y₂) / (x₁ - x₂)) ^ (2 - 1) *
      (((6 * x₁ ^ 2 - L.g₂ / 2 - -(6 * x₂ ^ 2 - L.g₂ / 2)) * (x₁ - x₂) -
        (y₁ - y₂) * (y₁ - -y₂)) / (x₁ - x₂) ^ 2) / 4 - y₁ - -y₂ =
      (y₁ - y₂) * ((6 * x₁ ^ 2 + 6 * x₂ ^ 2 - L.g₂) * (x₁ - x₂) - (y₁ ^ 2 - y₂ ^ 2) -
        2 * (x₁ - x₂) ^ 3) / (2 * (x₁ - x₂) ^ 3) := by
    norm_num
    field_simp
    ring
  rw [hk, hN, mul_zero, zero_div]


/-- A conta perto de `0`: com `℘ = h + 1/u²`, `℘′ = k − 2/u³`, a abscissa da corda menos `p` é
uma fração cujo denominador vale `1` em `u = 0`. -/
theorem a_conta_perto_de_zero (u h k A B p : ℂ) (hu : u ≠ 0) (hQ : 1 + u ^ 2 * (h - A) ≠ 0) :
    (((k - 2 / u ^ 3) - B) / ((h + 1 / u ^ 2) - A)) ^ 2 / 4 - (h + 1 / u ^ 2) - A - p =
      (-u * (k - B) + u ^ 4 * (k - B) ^ 2 / 4 - 2 * (h - A) - u ^ 2 * (h - A) ^ 2 -
        (1 + u ^ 2 * (h - A)) ^ 2 * (h + A + p)) / (1 + u ^ 2 * (h - A)) ^ 2 := by
  have hd : (h + 1 / u ^ 2) - A = (1 + u ^ 2 * (h - A)) / u ^ 2 := by
    field_simp
    ring
  rw [hd]
  field_simp
  ring

/-- ★★★★ PERTO DE ZERO A CORDA CAI EM `℘(c)`: há um aberto onde `z`, `c − z` estão fora da rede,
`℘(z) ≠ ℘(c − z)` e a abscissa do terceiro ponto da corda é `℘(c)`. -/
theorem a_corda_perto_de_zero (c : ℂ) (hc : c ∉ L.lattice) :
    ∃ U : Set ℂ, IsOpen U ∧ U.Nonempty ∧ ∀ u ∈ U, u ∉ L.lattice ∧ c - u ∉ L.lattice ∧
      L.weierstrassP u ≠ L.weierstrassP (c - u) ∧ corda L c u = L.weierstrassP c := by
  obtain ⟨h, hh⟩ : ∃ h : ℂ → ℂ, h = L.weierstrassPExcept 0 := ⟨_, rfl⟩
  obtain ⟨k, hk⟩ : ∃ k : ℂ → ℂ, k = L.derivWeierstrassPExcept 0 := ⟨_, rfl⟩
  obtain ⟨A, hA⟩ : ∃ A : ℂ → ℂ, A = fun u => L.weierstrassP (c - u) := ⟨_, rfl⟩
  obtain ⟨B, hB⟩ : ∃ B : ℂ → ℂ, B = fun u => L.derivWeierstrassP (c - u) := ⟨_, rfl⟩
  have hc0 : c - 0 ∉ L.lattice := by simpa using hc
  have hhc : ContinuousAt h 0 := by
    rw [hh]; exact (L.analyticAt_weierstrassPExcept 0).continuousAt
  have hkc : ContinuousAt k 0 := by
    rw [hk]; exact (L.analyticAt_derivWeierstrassPExcept 0).continuousAt
  have hAc : ContinuousAt A 0 := by
    rw [hA]
    exact (L.analyticOnNhd_weierstrassP _ hc0).continuousAt.comp
      (continuousAt_const.sub continuousAt_id)
  have hBc : ContinuousAt B 0 := by
    rw [hB]
    exact (L.analyticOnNhd_derivWeierstrassP _ hc0).continuousAt.comp
      (continuousAt_const.sub continuousAt_id)
  have hh0 : h 0 = 0 := by rw [hh]; exact L.weierstrassPExcept_zero 0
  have hk0 : k 0 = 0 := by rw [hk]; exact L.derivWeierstrassPExcept_zero_zero
  have hA0 : A 0 = L.weierstrassP c := by rw [hA]; simp
  obtain ⟨Q, hQ⟩ : ∃ Q : ℂ → ℂ, Q = fun u => 1 + u ^ 2 * (h u - A u) := ⟨_, rfl⟩
  have hQc : ContinuousAt Q 0 := by rw [hQ]; fun_prop
  have hQ0 : Q 0 = 1 := by rw [hQ]; simp
  obtain ⟨E, hE⟩ : ∃ E : ℂ → ℂ, E = fun u => (-u * (k u - B u) + u ^ 4 * (k u - B u) ^ 2 / 4 -
      2 * (h u - A u) - u ^ 2 * (h u - A u) ^ 2 -
        Q u ^ 2 * (h u + A u + L.weierstrassP c)) / Q u ^ 2 := ⟨_, rfl⟩
  have hEc : ContinuousAt E 0 := by
    rw [hE]
    have hn : ContinuousAt (fun u => -u * (k u - B u) + u ^ 4 * (k u - B u) ^ 2 / 4 -
        2 * (h u - A u) - u ^ 2 * (h u - A u) ^ 2 -
          Q u ^ 2 * (h u + A u + L.weierstrassP c)) 0 := by fun_prop
    exact hn.div (hQc.pow 2) (by rw [hQ0]; norm_num)
  have hE0 : E 0 = 0 := by
    rw [hE]; simp only [hQ0, hh0, hk0, hA0]; ring
  have hgood : ∀ᶠ u in 𝓝[≠] (0 : ℂ), u ∉ L.lattice ∧ c - u ∉ L.lattice ∧ Q u ≠ 0 := by
    have h2 : ∀ᶠ u in 𝓝 (0 : ℂ), c - u ∉ L.lattice :=
      (continuousAt_const.sub continuousAt_id).preimage_mem_nhds
        ((fora_da_rede_aberto L).mem_nhds hc0)
    have h3 : ∀ᶠ u in 𝓝 (0 : ℂ), Q u ≠ 0 := hQc.eventually_ne (by rw [hQ0]; exact one_ne_zero)
    filter_upwards [perto_de_zero_fora_da_rede L, nhdsWithin_le_nhds h2,
      nhdsWithin_le_nhds h3] with u a b d
    exact ⟨a, b, d⟩
  obtain ⟨r, hr, hball⟩ := Metric.mem_nhdsWithin_iff.mp hgood
  have hn : ‖((r / 2 : ℝ) : ℂ)‖ = r / 2 := by
    rw [Complex.norm_real, Real.norm_of_nonneg (by positivity)]
  set U : Set ℂ := Metric.ball ((r / 2 : ℝ) : ℂ) (r / 2) with hUdef
  have hUsub : ∀ u ∈ U, u ∈ Metric.ball (0 : ℂ) r ∩ {0}ᶜ := by
    intro u hu
    rw [hUdef, Metric.mem_ball, dist_eq_norm] at hu
    refine ⟨?_, ?_⟩
    · rw [Metric.mem_ball, dist_zero_right]
      calc ‖u‖ = ‖(u - ((r / 2 : ℝ) : ℂ)) + ((r / 2 : ℝ) : ℂ)‖ := by rw [sub_add_cancel]
        _ ≤ ‖u - ((r / 2 : ℝ) : ℂ)‖ + ‖((r / 2 : ℝ) : ℂ)‖ := norm_add_le _ _
        _ < r := by rw [hn]; linarith
    · intro h0
      rw [Set.mem_singleton_iff] at h0
      rw [h0, zero_sub, norm_neg, hn] at hu
      linarith
  have hgoodU : ∀ u ∈ U, u ∉ L.lattice ∧ c - u ∉ L.lattice ∧ Q u ≠ 0 :=
    fun u hu => hball (hUsub u hu)
  have hrel : ∀ u ∈ U, L.weierstrassP u ≠ L.weierstrassP (c - u) ∧
      corda L c u - L.weierstrassP c = E u := by
    intro u hu
    obtain ⟨-, -, hQu⟩ := hgoodU u hu
    have hu0 : u ≠ 0 := (hUsub u hu).2
    have hQu' : 1 + u ^ 2 * (h u - A u) ≠ 0 := by rw [hQ] at hQu; exact hQu
    have hP : L.weierstrassP u = h u + 1 / u ^ 2 := by rw [hh]; exact p_perto_de_zero L u
    have hD : L.derivWeierstrassP u = k u - 2 / u ^ 3 := by rw [hk]; exact dp_perto_de_zero L u
    have hAu : L.weierstrassP (c - u) = A u := by rw [hA]
    have hBu : L.derivWeierstrassP (c - u) = B u := by rw [hB]
    refine ⟨fun heq => ?_, ?_⟩
    · have hdiff : L.weierstrassP u - L.weierstrassP (c - u) =
          (1 + u ^ 2 * (h u - A u)) / u ^ 2 := by
        rw [hP, hAu]; field_simp; ring
      rw [heq, sub_self] at hdiff
      exact hQu' ((div_eq_zero_iff.mp hdiff.symm).resolve_right (pow_ne_zero 2 hu0))
    · unfold corda
      rw [hP, hD, hAu, hBu, hE]
      simp only [hQ]
      exact a_conta_perto_de_zero u (h u) (k u) (A u) (B u) _ hu0 hQu'
  have hUo : IsOpen U := Metric.isOpen_ball
  have hUc : IsPreconnected U := (convex_ball _ _).isPreconnected
  have hder : ∀ u ∈ U, HasDerivAt (corda L c) 0 u := fun u hu =>
    a_corda_tem_derivada_nula L c u (hgoodU u hu).1 (hgoodU u hu).2.1 (hrel u hu).1
  have hu₀ : ((r / 2 : ℝ) : ℂ) ∈ U := Metric.mem_ball_self (by positivity)
  have hconst : ∀ u ∈ U, corda L c u = corda L c ((r / 2 : ℝ) : ℂ) := fun u hu =>
    hUo.is_const_of_deriv_eq_zero hUc
      (fun v hv => (hder v hv).differentiableAt.differentiableWithinAt)
      (fun v hv => (hder v hv).deriv) hu hu₀
  have hcl : (0 : ℂ) ∈ closure U := by
    rw [hUdef, closure_ball _ (by positivity : r / 2 ≠ 0), Metric.mem_closedBall, dist_eq_norm,
      zero_sub, norm_neg, hn]
  haveI := mem_closure_iff_nhdsWithin_neBot.mp hcl
  have hlim1 : Tendsto E (𝓝[U] 0) (𝓝 0) := by
    have := hEc.tendsto.mono_left (nhdsWithin_le_nhds (s := U))
    rwa [hE0] at this
  have hlim2 : Tendsto E (𝓝[U] 0)
      (𝓝 (corda L c ((r / 2 : ℝ) : ℂ) - L.weierstrassP c)) :=
    tendsto_const_nhds.congr' (eventually_nhdsWithin_of_forall fun u hu => by
      rw [← (hrel u hu).2, hconst u hu])
  have hval := tendsto_nhds_unique hlim2 hlim1
  refine ⟨U, hUo, ⟨_, hu₀⟩, fun u hu => ⟨(hgoodU u hu).1, (hgoodU u hu).2.1, (hrel u hu).1, ?_⟩⟩
  rw [hconst u hu]
  linear_combination hval

/-! ## 4. A identidade da corda em todo o toro -/

/-- ★★★★ A IDENTIDADE DA CORDA: para `c, z, c − z` fora da rede,
`(℘′(z) − ℘′(c − z))² = 4(℘(c) + ℘(z) + ℘(c − z))(℘(z) − ℘(c − z))²`. Vale perto de zero pela
corda constante, e em todo o complemento pela identidade analítica (o complemento de uma rede
transladada é conexo). -/
theorem a_identidade_da_corda (c : ℂ) (hc : c ∉ L.lattice) (z : ℂ) (hz : z ∉ L.lattice)
    (hcz : c - z ∉ L.lattice) :
    (L.derivWeierstrassP z - L.derivWeierstrassP (c - z)) ^ 2 =
      4 * (L.weierstrassP c + L.weierstrassP z + L.weierstrassP (c - z)) *
        (L.weierstrassP z - L.weierstrassP (c - z)) ^ 2 := by
  set V : Set ℂ := (L.lattice : Set ℂ)ᶜ ∩ (fun u => c - u) ⁻¹' (L.lattice : Set ℂ)ᶜ with hV
  have hVo : IsOpen V := (fora_da_rede_aberto L).inter
    ((fora_da_rede_aberto L).preimage (continuous_const.sub continuous_id))
  have hVc : IsPreconnected V := by
    have hS : ((L.lattice : Set ℂ) ∪ (fun u => c - u) ⁻¹' (L.lattice : Set ℂ)).Countable :=
      (rede_contavel L).union ((rede_contavel L).preimage (sub_right_injective))
    have hVS : V = ((L.lattice : Set ℂ) ∪ (fun u => c - u) ⁻¹' (L.lattice : Set ℂ))ᶜ := by
      rw [hV, Set.compl_union, Set.preimage_compl]
    rw [hVS]
    exact (hS.isConnected_compl_of_one_lt_rank (by simp)).isPreconnected
  set G : ℂ → ℂ := fun u => (L.derivWeierstrassP u - L.derivWeierstrassP (c - u)) ^ 2 -
    4 * (L.weierstrassP c + L.weierstrassP u + L.weierstrassP (c - u)) *
      (L.weierstrassP u - L.weierstrassP (c - u)) ^ 2 with hG
  have hGa : AnalyticOnNhd ℂ G V := by
    intro u hu
    have a1 : AnalyticAt ℂ L.weierstrassP u := L.analyticOnNhd_weierstrassP u hu.1
    have a2 : AnalyticAt ℂ L.derivWeierstrassP u := L.analyticOnNhd_derivWeierstrassP u hu.1
    have a3 : AnalyticAt ℂ (fun v => L.weierstrassP (c - v)) u :=
      (L.analyticOnNhd_weierstrassP _ hu.2).comp (analyticAt_const.sub analyticAt_id)
    have a4 : AnalyticAt ℂ (fun v => L.derivWeierstrassP (c - v)) u :=
      (L.analyticOnNhd_derivWeierstrassP _ hu.2).comp (analyticAt_const.sub analyticAt_id)
    have a5 : AnalyticAt ℂ (fun v => L.weierstrassP c + L.weierstrassP v +
        L.weierstrassP (c - v)) u := (analyticAt_const.add a1).add a3
    exact ((a2.sub a4).pow 2).sub ((analyticAt_const.mul a5).mul ((a1.sub a3).pow 2))
  obtain ⟨U, hUo, ⟨u₀, hu₀⟩, hU⟩ := a_corda_perto_de_zero L c hc
  have hGU : G =ᶠ[𝓝 u₀] 0 := by
    filter_upwards [hUo.mem_nhds hu₀] with u hu
    obtain ⟨-, -, hx, hcorda⟩ := hU u hu
    have hd : L.weierstrassP u - L.weierstrassP (c - u) ≠ 0 := sub_ne_zero.mpr hx
    unfold corda at hcorda
    simp only [hG, Pi.zero_apply]
    field_simp at hcorda
    linear_combination hcorda
  have hu₀V : u₀ ∈ V := ⟨(hU u₀ hu₀).1, (hU u₀ hu₀).2.1⟩
  have h0 := hGa.eqOn_zero_of_preconnected_of_eventuallyEq_zero hVc hu₀V hGU
    (show z ∈ V from ⟨hz, hcz⟩)
  simp only [hG, Pi.zero_apply] at h0
  linear_combination h0

/-- ★★★★ A ADIÇÃO NA ABSCISSA (forma sem divisão): para `z, w, z + w` fora da rede,
`(℘′(z) − ℘′(w))² = 4(℘(z + w) + ℘(z) + ℘(w))(℘(z) − ℘(w))²`. -/
theorem a_adicao_sem_divisao (z w : ℂ) (hz : z ∉ L.lattice) (hw : w ∉ L.lattice)
    (hzw : z + w ∉ L.lattice) :
    (L.derivWeierstrassP z - L.derivWeierstrassP w) ^ 2 =
      4 * (L.weierstrassP (z + w) + L.weierstrassP z + L.weierstrassP w) *
        (L.weierstrassP z - L.weierstrassP w) ^ 2 := by
  have := a_identidade_da_corda L (z + w) hzw z hz (by rwa [add_sub_cancel_left])
  rwa [add_sub_cancel_left] at this

/-! ## 5. A abscissa e a ordenada da soma -/

open TGLExt.ALeiDeGrupoDaCurvaDoTraco in
/-- ★★★★ A ADIÇÃO NA ABSCISSA: `℘(z + w) = λ²/4 − ℘(z) − ℘(w)`, com
`λ = (℘′(w) − ℘′(z))/(℘(w) − ℘(z))`. -/
theorem a_adicao_na_abscissa (z w : ℂ) (hz : z ∉ L.lattice) (hw : w ∉ L.lattice)
    (hzw : z + w ∉ L.lattice) (hx : L.weierstrassP z ≠ L.weierstrassP w) :
    L.weierstrassP (z + w) = terceiroXDaCorda ((L.derivWeierstrassP w - L.derivWeierstrassP z) /
      (L.weierstrassP w - L.weierstrassP z)) (L.weierstrassP z) (L.weierstrassP w) := by
  have hi := a_adicao_sem_divisao L z w hz hw hzw
  have hd : L.weierstrassP z - L.weierstrassP w ≠ 0 := sub_ne_zero.mpr hx
  have hd' : L.weierstrassP w - L.weierstrassP z ≠ 0 := sub_ne_zero.mpr (Ne.symm hx)
  have e : terceiroXDaCorda ((L.derivWeierstrassP w - L.derivWeierstrassP z) /
      (L.weierstrassP w - L.weierstrassP z)) (L.weierstrassP z) (L.weierstrassP w) -
        L.weierstrassP (z + w) =
      ((L.derivWeierstrassP z - L.derivWeierstrassP w) ^ 2 -
        4 * (L.weierstrassP (z + w) + L.weierstrassP z + L.weierstrassP w) *
          (L.weierstrassP z - L.weierstrassP w) ^ 2) /
        (4 * (L.weierstrassP z - L.weierstrassP w) ^ 2) := by
    unfold terceiroXDaCorda
    field_simp
    ring
  rw [hi, sub_self, zero_div] at e
  linear_combination -e

open TGLExt.ALeiDeGrupoDaCurvaDoTraco in
/-- ★★★★ A ADIÇÃO NA ORDENADA: `℘′(z + w) = −ℓ(℘(z + w))`, com `ℓ` a reta da corda. Sai de
derivar a abscissa em `z`, com `w` fixo. -/
theorem a_adicao_na_ordenada (z w : ℂ) (hz : z ∉ L.lattice) (hw : w ∉ L.lattice)
    (hzw : z + w ∉ L.lattice) (hx : L.weierstrassP z ≠ L.weierstrassP w) :
    L.derivWeierstrassP (z + w) = -retaDaCorda ((L.derivWeierstrassP w - L.derivWeierstrassP z) /
      (L.weierstrassP w - L.weierstrassP z)) (L.weierstrassP z) (L.derivWeierstrassP z)
        (L.weierstrassP (z + w)) := by
  have hO : ∀ᶠ u in 𝓝 z, u ∉ L.lattice ∧ u + w ∉ L.lattice ∧
      L.weierstrassP u ≠ L.weierstrassP w := by
    filter_upwards [(fora_da_rede_aberto L).mem_nhds hz,
      (continuousAt_id.add continuousAt_const).preimage_mem_nhds
        ((fora_da_rede_aberto L).mem_nhds hzw),
      ((L.analyticOnNhd_weierstrassP z hz).continuousAt).eventually_ne hx] with u a b d
    exact ⟨a, b, d⟩
  have hP1 := tem_derivada L z hz
  have hD1 := tem_derivada_segunda L z hz
  have hd : L.weierstrassP w - L.weierstrassP z ≠ 0 := sub_ne_zero.mpr (Ne.symm hx)
  have hR := (((((hasDerivAt_const z (L.derivWeierstrassP w)).sub hD1).div
    ((hasDerivAt_const z (L.weierstrassP w)).sub hP1) hd).pow 2).div_const 4 |>.sub
      hP1).sub_const (L.weierstrassP w)
  have hL : HasDerivAt (fun u => L.weierstrassP (u + w)) (L.derivWeierstrassP (z + w)) z := by
    have := (tem_derivada L (z + w) hzw).comp z ((hasDerivAt_id' z).add_const w)
    exact this.congr_deriv (by ring)
  have heq := hL.unique (hR.congr_of_eventuallyEq (by
    filter_upwards [hO] with u ⟨a, b, d⟩
    rw [a_adicao_na_abscissa L u w a hw b d]
    rfl))
  rw [heq, a_adicao_na_abscissa L z w hz hw hzw hx]
  have h1 := L.derivWeierstrassP_sq z hz
  have h2 := L.derivWeierstrassP_sq w hw
  simp only [Pi.sub_apply, Pi.div_apply]
  unfold retaDaCorda terceiroXDaCorda
  generalize L.weierstrassP z = x₁ at h1 hd ⊢
  generalize L.weierstrassP w = x₂ at h2 hd ⊢
  generalize L.derivWeierstrassP z = y₁ at h1 ⊢
  generalize L.derivWeierstrassP w = y₂ at h2 ⊢
  have hM : -(12 * x₁ ^ 2 - L.g₂) * (x₂ - x₁) + 2 * (y₂ - y₁) * y₁ + (y₂ - y₁) ^ 2 -
      4 * (x₂ - x₁) ^ 2 * (2 * x₁ + x₂) = 0 := by linear_combination h2 - h1
  rw [← sub_eq_zero]
  norm_num
  field_simp
  linear_combination (y₂ - y₁) * hM

/-! ## 6. Abscissas iguais: o dobro pelo limite -/

/-- Abscissas iguais forçam ordenadas iguais. -/
theorem abscissas_iguais_ordenadas_iguais (z w : ℂ) (hz : z ∉ L.lattice) (hw : w ∉ L.lattice)
    (hzw : z + w ∉ L.lattice) (hx : L.weierstrassP z = L.weierstrassP w) :
    L.derivWeierstrassP z = L.derivWeierstrassP w := by
  have hi := a_adicao_sem_divisao L z w hz hw hzw
  rw [hx, sub_self, zero_pow two_ne_zero, mul_zero] at hi
  exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp hi)

open TGLExt.ATangenteDaCubica TGLExt.ALeiDeGrupoDaCurvaDoTraco in
/-- ★★★★ O DOBRO PELO LIMITE: se `℘(z) = ℘(w)` e `℘′(w) ≠ 0`, a corda por `z` e `w′ → w` tende à
tangente do Kimi, e `(℘(z + w), ℘′(z + w))` é o dobro pela tangente. -/
theorem o_dobro_pelo_limite (z w : ℂ) (hz : z ∉ L.lattice) (hw : w ∉ L.lattice)
    (hzw : z + w ∉ L.lattice) (hyw : L.derivWeierstrassP w ≠ 0)
    (hx : L.weierstrassP z = L.weierstrassP w) :
    L.weierstrassP (z + w) =
        terceiroX L.g₂ (L.weierstrassP z) (L.derivWeierstrassP z) ∧
      L.derivWeierstrassP (z + w) =
        -retaTangente L.g₂ (L.weierstrassP z) (L.derivWeierstrassP z) (L.weierstrassP (z + w)) := by
  have hD := abscissas_iguais_ordenadas_iguais L z w hz hw hzw hx
  have hev : ∀ᶠ v in 𝓝[≠] w, v ∉ L.lattice ∧ z + v ∉ L.lattice ∧
      L.weierstrassP z ≠ L.weierstrassP v := by
    filter_upwards [nhdsWithin_le_nhds ((fora_da_rede_aberto L).mem_nhds hw),
      nhdsWithin_le_nhds ((continuousAt_const.add continuousAt_id).preimage_mem_nhds
        ((fora_da_rede_aberto L).mem_nhds hzw)),
      (tem_derivada L w hw).eventually_ne hyw] with v a b d
    exact ⟨a, b, by rw [hx]; exact Ne.symm d⟩
  set μ := (6 * L.weierstrassP w ^ 2 - L.g₂ / 2) / L.derivWeierstrassP w with hμdef
  have hlam : Tendsto (fun v => (L.derivWeierstrassP v - L.derivWeierstrassP z) /
      (L.weierstrassP v - L.weierstrassP z)) (𝓝[≠] w) (𝓝 μ) := by
    have h1 := hasDerivAt_iff_tendsto_slope.mp (tem_derivada_segunda L w hw)
    have h2 := hasDerivAt_iff_tendsto_slope.mp (tem_derivada L w hw)
    refine (h1.div h2 hyw).congr' ?_
    filter_upwards [self_mem_nhdsWithin] with v hv
    have hv' : v - w ≠ 0 := sub_ne_zero.mpr hv
    simp only [Pi.div_apply]
    rw [slope_def_field, slope_def_field, hx, hD, div_div_div_cancel_right₀ hv']
  have hPw : Tendsto L.weierstrassP (𝓝[≠] w) (𝓝 (L.weierstrassP w)) :=
    (L.analyticOnNhd_weierstrassP w hw).continuousAt.tendsto.mono_left nhdsWithin_le_nhds
  have hPzw : Tendsto (fun v => L.weierstrassP (z + v)) (𝓝[≠] w)
      (𝓝 (L.weierstrassP (z + w))) :=
    ((L.analyticOnNhd_weierstrassP _ hzw).continuousAt.comp
      (continuousAt_const.add continuousAt_id)).tendsto.mono_left nhdsWithin_le_nhds
  have hDzw : Tendsto (fun v => L.derivWeierstrassP (z + v)) (𝓝[≠] w)
      (𝓝 (L.derivWeierstrassP (z + w))) :=
    ((L.analyticOnNhd_derivWeierstrassP _ hzw).continuousAt.comp
      (continuousAt_const.add continuousAt_id)).tendsto.mono_left nhdsWithin_le_nhds
  have hX : L.weierstrassP (z + w) = μ ^ 2 / 4 - L.weierstrassP z - L.weierstrassP w := by
    refine tendsto_nhds_unique hPzw ((((hlam.pow 2).div_const 4).sub tendsto_const_nhds).sub
      hPw |>.congr' ?_)
    filter_upwards [hev] with v ⟨a, b, d⟩
    rw [a_adicao_na_abscissa L z v hz a b d]
    rfl
  have hY : L.derivWeierstrassP (z + w) =
      -(μ * (L.weierstrassP (z + w) - L.weierstrassP z) + L.derivWeierstrassP z) := by
    refine tendsto_nhds_unique hDzw (((hlam.mul (hPzw.sub tendsto_const_nhds)).add
      tendsto_const_nhds).neg |>.congr' ?_)
    filter_upwards [hev] with v ⟨a, b, d⟩
    rw [a_adicao_na_ordenada L z v hz a b d]
    rfl
  have hμ : μ = inclinacao L.g₂ (L.weierstrassP z) (L.derivWeierstrassP z) := by
    rw [hμdef, inclinacao, hx, hD]
    field_simp
    ring
  refine ⟨?_, ?_⟩
  · rw [hX, hμ, ← hx, terceiroX]
    ring
  · rw [hY, hμ, retaTangente]

/-! ## 7. A parede do meio período -/

/-- ★★★★ ONDE A ORDENADA MORRE: se `2z ∈ Λ`, então `℘′(z) = 0` (paridade e período). -/
theorem a_ordenada_morre_no_meio_periodo (z : ℂ) (h2 : 2 * z ∈ L.lattice) :
    L.derivWeierstrassP z = 0 := by
  have h := L.derivWeierstrassP_add_coe (-z) ⟨2 * z, h2⟩
  change L.derivWeierstrassP (-z + 2 * z) = L.derivWeierstrassP (-z) at h
  rw [show -z + 2 * z = z by ring, L.derivWeierstrassP_neg] at h
  linear_combination h / 2

/-! ## 8. O toro: a adição sem condição -/

section Toro

open TGLExt.OTracoEACurvaEliptica TGLExt.ATangenteDaCubica TGLExt.ALeiDeGrupoDaCurvaDoTraco
open WeierstrassCurve.Affine

/-- ★★★★ ABSCISSAS DIFERENTES: o ponto da soma é a corda refletida. -/
theorem a_soma_pela_corda_no_toro {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z w : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0)
    (hw : w ∉ (curva β hβ h0).lattice) (hyw : (curva β hβ h0).derivWeierstrassP w ≠ 0)
    (hzw : z + w ∉ (curva β hβ h0).lattice)
    (hyzw : (curva β hβ h0).derivWeierstrassP (z + w) ≠ 0)
    (hx : (curva β hβ h0).weierstrassP z ≠ (curva β hβ h0).weierstrassP w) :
    pontoDoToro hβ h0 (z + w) hzw hyzw =
      pontoDoToro hβ h0 z hz hy + pontoDoToro hβ h0 w hw hyw := by
  obtain ⟨h, hs⟩ := a_soma_e_a_corda _ _ _ _ _ _ (a_curva_de_dentro_e_cubica hβ h0 z hz)
    (a_curva_de_dentro_e_cubica hβ h0 w hw) hy hyw hx
  unfold pontoDoToro
  rw [hs]
  unfold ponto
  rw [Point.some.injEq]
  have ex := a_adicao_na_abscissa (curva β hβ h0) z w hz hw hzw hx
  have ey := a_adicao_na_ordenada (curva β hβ h0) z w hz hw hzw hx
  refine ⟨ex, ?_⟩
  rw [ey, ex]

/-- ★★★★ ABSCISSAS IGUAIS: os dois pontos coincidem e a soma é o dobro pela tangente do Kimi. -/
theorem a_soma_pelo_dobro_no_toro {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z w : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0)
    (hw : w ∉ (curva β hβ h0).lattice) (hyw : (curva β hβ h0).derivWeierstrassP w ≠ 0)
    (hzw : z + w ∉ (curva β hβ h0).lattice)
    (hyzw : (curva β hβ h0).derivWeierstrassP (z + w) ≠ 0)
    (hx : (curva β hβ h0).weierstrassP z = (curva β hβ h0).weierstrassP w) :
    pontoDoToro hβ h0 (z + w) hzw hyzw =
      pontoDoToro hβ h0 z hz hy + pontoDoToro hβ h0 w hw hyw := by
  have hD := abscissas_iguais_ordenadas_iguais (curva β hβ h0) z w hz hw hzw hx
  have hwz : pontoDoToro hβ h0 w hw hyw = pontoDoToro hβ h0 z hz hy := by
    unfold pontoDoToro ponto
    rw [Point.some.injEq]
    exact ⟨hx.symm, by rw [hD]⟩
  rw [hwz]
  obtain ⟨h', hs⟩ := o_dobro_e_a_tangente _ _ _ _ (a_curva_de_dentro_e_cubica hβ h0 z hz) hy
  obtain ⟨ex, ey⟩ := o_dobro_pelo_limite (curva β hβ h0) z w hz hw hzw hyw hx
  unfold pontoDoToro
  rw [hs]
  unfold ponto
  rw [Point.some.injEq]
  exact ⟨ex, by rw [ey, ex]⟩

/-- ★★★★★ A ADIÇÃO NO TORO, SEM CONDIÇÃO: o mapa `z ↦ (℘(z), ℘′(z)/2)` do toro na curva do traço
é homomorfismo onde está definido. Fecha o [OPEN] `AdicaoNoToro`. -/
theorem a_adicao_no_toro {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) : AdicaoNoToro hβ h0 := by
  intro z w hz hy hw hyw hzw hyzw
  by_cases hx : (curva β hβ h0).weierstrassP z = (curva β hβ h0).weierstrassP w
  · exact a_soma_pelo_dobro_no_toro hβ h0 z w hz hy hw hyw hzw hyzw hx
  · exact a_soma_pela_corda_no_toro hβ h0 z w hz hy hw hyw hzw hyzw hx

/-- ★★★★ O TORO LEVA A DIFERENÇA NA DIFERENÇA. -/
theorem o_toro_leva_a_diferenca {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z w : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0)
    (hw : w ∉ (curva β hβ h0).lattice) (hyw : (curva β hβ h0).derivWeierstrassP w ≠ 0)
    (hd : z - w ∉ (curva β hβ h0).lattice)
    (hyd : (curva β hβ h0).derivWeierstrassP (z - w) ≠ 0) :
    pontoDoToro hβ h0 (z - w) hd hyd =
      pontoDoToro hβ h0 z hz hy - pontoDoToro hβ h0 w hw hyw := by
  have h1 : z - w + w ∉ (curva β hβ h0).lattice := by rwa [sub_add_cancel]
  have h2 : (curva β hβ h0).derivWeierstrassP (z - w + w) ≠ 0 := by rwa [sub_add_cancel]
  have h := a_adicao_no_toro hβ h0 (z - w) w hd hyd hw hyw h1 h2
  have e : pontoDoToro hβ h0 (z - w + w) h1 h2 = pontoDoToro hβ h0 z hz hy := by
    unfold pontoDoToro ponto
    rw [Point.some.injEq, sub_add_cancel]
    exact ⟨rfl, rfl⟩
  rw [e] at h
  rw [h, add_sub_cancel_right]

/-- ★★★★ O MESMO PONTO: dois pontos do toro que dão o mesmo ponto da curva diferem por um
período ou por um lugar onde a ordenada morre. -/
theorem o_mesmo_ponto_difere_por_periodo_ou_ordenada_morta {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0)
    (z w : ℂ) (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0)
    (hw : w ∉ (curva β hβ h0).lattice) (hyw : (curva β hβ h0).derivWeierstrassP w ≠ 0)
    (he : pontoDoToro hβ h0 z hz hy = pontoDoToro hβ h0 w hw hyw) :
    z - w ∈ (curva β hβ h0).lattice ∨ (curva β hβ h0).derivWeierstrassP (z - w) = 0 := by
  by_contra hne
  push Not at hne
  have h := o_toro_leva_a_diferenca hβ h0 z w hz hy hw hyw hne.1 hne.2
  rw [he, sub_self] at h
  unfold pontoDoToro ponto at h
  cases h

/-- PAREDE: O MEIO PERÍODO. Em `z = 1/2` o toro sai do domínio do mapa: `1/2 ∉ Λ`, mas a ordenada
morre (`℘′(1/2) = 0`), e o dobro `1` cai na rede, onde `℘` não é contínua. A adição vale onde a
ordenada vive; no meio período o dobro é a parede. -/
theorem o_meio_periodo_e_a_parede {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) :
    (1 / 2 : ℂ) ∉ (curva β hβ h0).lattice ∧
      (curva β hβ h0).derivWeierstrassP (1 / 2) = 0 ∧
      2 * (1 / 2 : ℂ) ∈ (curva β hβ h0).lattice ∧
      ¬ ContinuousAt (curva β hβ h0).weierstrassP (2 * (1 / 2)) := by
  have h1 : 2 * (1 / 2 : ℂ) ∈ (curva β hβ h0).lattice := by
    rw [a_rede_da_curva]
    exact ⟨1, 0, by norm_num⟩
  refine ⟨?_, a_ordenada_morre_no_meio_periodo _ _ h1, h1,
    (curva β hβ h0).not_continuousAt_weierstrassP _ h1⟩
  rw [a_rede_da_curva]
  rintro ⟨m, n, h⟩
  have hre := congrArg Complex.re h
  simp [tau_re] at hre
  have h2 : ((2 * m : ℤ) : ℝ) = 1 := by push_cast; linarith
  have h3 : (2 * m : ℤ) = 1 := by exact_mod_cast h2
  omega

/-- ★★★★★ SÍNTESE: O TEOREMA DE ADIÇÃO NO TORO. A identidade da corda vale em todo o toro;
a soma na curva é a soma no toro (pela corda com abscissas diferentes, pela tangente do Kimi com
abscissas iguais); o toro leva a diferença na diferença; e o meio período, onde a ordenada morre,
tem o dobro na parede. -/
theorem o_teorema_da_adicao_no_toro {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) :
    (∀ z w : ℂ, z ∉ (curva β hβ h0).lattice → w ∉ (curva β hβ h0).lattice →
      z + w ∉ (curva β hβ h0).lattice →
      ((curva β hβ h0).derivWeierstrassP z - (curva β hβ h0).derivWeierstrassP w) ^ 2 =
        4 * ((curva β hβ h0).weierstrassP (z + w) + (curva β hβ h0).weierstrassP z +
          (curva β hβ h0).weierstrassP w) *
          ((curva β hβ h0).weierstrassP z - (curva β hβ h0).weierstrassP w) ^ 2) ∧
    AdicaoNoToro hβ h0 ∧
    ((1 / 2 : ℂ) ∉ (curva β hβ h0).lattice ∧
      (curva β hβ h0).derivWeierstrassP (1 / 2) = 0 ∧
      ¬ ContinuousAt (curva β hβ h0).weierstrassP (2 * (1 / 2))) :=
  ⟨a_adicao_sem_divisao _, a_adicao_no_toro hβ h0,
    (o_meio_periodo_e_a_parede hβ h0).1, (o_meio_periodo_e_a_parede hβ h0).2.1,
    (o_meio_periodo_e_a_parede hβ h0).2.2.2⟩

end Toro

end TGLExt.OTeoremaDaAdicaoNoToro
