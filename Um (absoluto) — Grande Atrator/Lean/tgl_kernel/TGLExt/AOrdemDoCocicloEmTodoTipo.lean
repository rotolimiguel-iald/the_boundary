import TGLExt.OEstadoPerturbadoPeloRelogio

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# As ordens do cociclo em álgebra de qualquer tipo

* `media` (definição): `∫₀ᵗ σ_r(x) dr` (`media_e_a_integral`).
* ★★★★ `a_primeira_ordem_do_coc`: `‖u_κ(t) − 1 + i∫₀ᵗσ_r(κ)dr‖ ≤ ‖κ‖²t²`, com resto quadrático explícito.
* `cociclos_proximos`, `fluxos_proximos`, `medias_proximas`: a dependência da perna de partida, em norma.
* ★★★★★ `a_ordem_entre_estados`: com `κ(s)`, `μ(s)`, `κ₀` e `X` relógios, se `κ(s), μ(s) → κ₀` e
  `p(s)⁻¹(κ(s) − μ(s)) → X`, então
  `p(s)⁻¹([Dω^{κ(s)}:Dω^{μ(s)}]_t − 1) → −i∫₀ᵗ σ^{κ₀}_r(X) dr`, para todo tempo modular `t`.

`a_ordem_do_cociclo_inteiro` prova o caso das matrizes; aqui não há matriz densidade. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.AOrdemDoCocicloEmTodoTipo

open Filter Topology Complex
open OCocicloEmTodoTipo OCocicloEmTodoTipo.Fluxo OEstadoPerturbadoPeloRelogio

noncomputable section

variable {A : Type*} [CStarAlgebra A] (F : Fluxo A)

/-! ## 1. A média do relógio ao longo do fluxo -/

/-- [DEF] A MÉDIA MODULAR `∫₀ᶻ σ_r(x) dr`: a primitiva inteira da órbita, nula na origem (zero se `x` não é inteiro). -/
def media (x : A) : ℂ → A := by
  classical exact if h : Differentiable ℂ (F.em x) then (primitiva h).choose else 0

variable {F} {x y : A}

theorem media_zero (h : F.Inteiro x) : media F x 0 = 0 := by
  unfold media; rw [dif_pos h.derivavel]; exact (primitiva h.derivavel).choose_spec.1

theorem media_deriv (h : F.Inteiro x) (z : ℂ) : HasDerivAt (media F x) (F.em x z) z := by
  unfold media; rw [dif_pos h.derivavel]; exact (primitiva h.derivavel).choose_spec.2 z

theorem media_unica (h : F.Inteiro x) {g : ℂ → A} (g0 : g 0 = 0) (hg : ∀ z, HasDerivAt g (F.em x z) z) :
    g = media F x := by
  funext z
  have h1 := constante_de_derivada_nula (f := fun z => g z - media F x z)
    (fun z => ((hg z).sub (media_deriv h z)).congr_deriv (sub_self _)) z
  simp only [g0, media_zero h, sub_zero] at h1
  exact sub_eq_zero.mp h1

/-- ★★ A média é a integral da órbita: `∫₀ᵗ σ_r(x) dr`. -/
theorem media_e_a_integral (h : F.Inteiro x) (t : ℝ) : media F x t = ∫ r in (0:ℝ)..t, F.σ r x := by
  have h1 := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := 0) (b := t) (f := fun r : ℝ => media F x r)
    (f' := fun r : ℝ => F.em x r) (fun r _ => na_reta (media_deriv h r))
    (h.derivavel.continuous.comp Complex.continuous_ofReal).continuousOn.intervalIntegrable
  simp only [Complex.ofReal_zero, media_zero h, sub_zero] at h1
  rw [← h1]
  exact intervalIntegral.integral_congr fun r _ => h.real r

theorem media_soma (h : F.Inteiro x) (hy : F.Inteiro y) (z : ℂ) :
    media F (x + y) z = media F x z + media F y z := by
  have o := h.orbita.add hy.orbita
  refine (congrFun (media_unica o.inteiro (g := fun z => media F x z + media F y z) ?_ ?_) z).symm
  · simp only [media_zero h, media_zero hy, add_zero]
  · intro z; rw [o.em_eq]; exact (media_deriv h z).add (media_deriv hy z)

theorem media_escala (c : ℂ) (h : F.Inteiro x) (z : ℂ) : media F (c • x) z = c • media F x z := by
  have o := h.orbita.smul c
  refine (congrFun (media_unica o.inteiro (g := fun z => c • media F x z) ?_ ?_) z).symm
  · simp only [media_zero h, smul_zero]
  · intro z; rw [o.em_eq]; exact (media_deriv h z).const_smul c

/-- Cota do valor médio na reta, a partir da origem. -/
theorem cota_da_reta {f f' : ℝ → A} {C : ℝ} (f0 : f 0 = 0) (hf : ∀ r, HasDerivAt f (f' r) r) (t : ℝ)
    (hC : ∀ r, |r| ≤ |t| → ‖f' r‖ ≤ C) : ‖f t‖ ≤ C * |t| := by
  have h1 := (convex_uIcc (0:ℝ) t).norm_image_sub_le_of_norm_hasDerivWithin_le (f := f) (f' := f') (C := C)
    (fun r _ => (hf r).hasDerivWithinAt) (fun r hr => hC r (by
      have := Set.abs_sub_left_of_mem_uIcc hr
      simpa using this)) Set.left_mem_uIcc Set.right_mem_uIcc
  rwa [f0, sub_zero, sub_zero, Real.norm_eq_abs] at h1

theorem media_cota (h : F.Inteiro x) (t : ℝ) : ‖media F x t‖ ≤ ‖x‖ * |t| :=
  cota_da_reta (f := fun r : ℝ => media F x r) (by simp [media_zero h]) (fun r => na_reta (media_deriv h r)) t
    fun r _ => by rw [h.real, F.norma]

/-- A média só depende da órbita: se é nula em todo tempo, o elemento é nulo. -/
theorem media_nula_sse (h : F.Inteiro x) : (∀ t : ℝ, media F x t = 0) ↔ x = 0 := by
  constructor
  · intro h0
    have h1 := na_reta (t := 0) (media_deriv h _)
    rw [show (fun s : ℝ => media F x s) = fun _ => 0 from funext h0, Complex.ofReal_zero, h.orbita.zero] at h1
    exact h1.unique (hasDerivAt_const _ _)
  · rintro rfl t
    have := media_cota h t
    rw [norm_zero, zero_mul] at this
    exact norm_le_zero_iff.mp this

/-! ## 2. A primeira ordem do cociclo, com resto quadrático -/

variable {κ μ : A}

theorem coef_real (h : F.Inteiro κ) (r : ℝ) : ‖coef F κ r‖ = ‖κ‖ := by
  unfold coef; rw [norm_smul, h.real, F.norma]; simp

/-- ★★★ `‖u_κ(t) − 1‖ ≤ ‖κ‖·|t|`. -/
theorem coc_perto_de_um (h : Relogio F κ) (t : ℝ) : ‖coc F κ t - 1‖ ≤ ‖κ‖ * |t| :=
  cota_da_reta (f := fun r : ℝ => coc F κ r - 1) (by simp [coc_zero h.inteiro])
    (fun r => (na_reta (coc_deriv h.inteiro r)).sub_const 1) t fun r _ => by
      rw [CStarRing.norm_mem_unitary_mul _ (coc_unitario h r), coef_real h.inteiro]

/-- ★★★★ A PRIMEIRA ORDEM DO COCICLO, COM RESTO QUADRÁTICO, em álgebra de qualquer tipo:
`‖u_κ(t) − 1 + i∫₀ᵗσ_r(κ)dr‖ ≤ ‖κ‖²·t²`. -/
theorem a_primeira_ordem_do_coc (h : Relogio F κ) (t : ℝ) :
    ‖coc F κ t - 1 + I • media F κ t‖ ≤ ‖κ‖ ^ 2 * t ^ 2 := by
  have h1 := cota_da_reta (f := fun r : ℝ => coc F κ r - 1 + I • media F κ r)
    (f' := fun r : ℝ => (coc F κ r - 1) * coef F κ r) (C := ‖κ‖ * |t| * ‖κ‖)
    (by simp [coc_zero h.inteiro, media_zero h.inteiro])
    (fun r => (((na_reta (coc_deriv h.inteiro r)).sub_const 1).add
      ((na_reta (media_deriv h.inteiro r)).const_smul I)).congr_deriv (by
        unfold coef; rw [sub_mul, one_mul, neg_smul, sub_neg_eq_add])) t
    fun r hr => (norm_mul_le _ _).trans (by
      rw [coef_real h.inteiro]
      gcongr
      exact (coc_perto_de_um h r).trans (by gcongr))
  refine h1.trans (le_of_eq ?_)
  rw [← sq_abs t]; ring

/-! ## 3. A dependência da perna de partida -/

/-- `‖u_κ(t) − u_μ(t)‖ ≤ ‖κ − μ‖·|t|`. -/
theorem cociclos_proximos (h : Relogio F κ) (hμ : Relogio F μ) (t : ℝ) :
    ‖coc F κ t - coc F μ t‖ ≤ ‖κ - μ‖ * |t| := by
  have h1 := coc_perto_de_um (hμ.perturba (h.menos hμ)) t
  rw [← o_cociclo_entre_estados h hμ] at h1
  have e : coc F κ t - coc F μ t = (entre F κ μ t - 1) * coc F μ t := by
    unfold entre
    rw [sub_mul, one_mul, mul_assoc, (Unitary.mem_iff.mp (coc_unitario hμ t)).1, mul_one]
  rw [e, CStarRing.norm_mul_mem_unitary _ (coc_unitario hμ t)]
  exact h1

/-- Os fluxos de dois relógios próximos são próximos: `‖σ^κ_t(x) − σ^μ_t(x)‖ ≤ 2‖κ − μ‖·|t|·‖x‖`. -/
theorem fluxos_proximos (h : Relogio F κ) (hμ : Relogio F μ) (t : ℝ) (x : A) :
    ‖(perturbado h).σ t x - (perturbado hμ).σ t x‖ ≤ 2 * (‖κ - μ‖ * |t|) * ‖x‖ := by
  rw [perturbado_apply, perturbado_apply]
  have e : coc F κ t * F.σ t x * star (coc F κ t) - coc F μ t * F.σ t x * star (coc F μ t) =
      (coc F κ t - coc F μ t) * F.σ t x * star (coc F κ t) + coc F μ t * (F.σ t x * star (coc F κ t - coc F μ t)) := by
    rw [star_sub]; noncomm_ring
  have uk := coc_unitario h t
  have um := coc_unitario hμ t
  have b := cociclos_proximos h hμ t
  rw [e]
  refine (norm_add_le _ _).trans ?_
  rw [CStarRing.norm_mul_mem_unitary _ (Unitary.star_mem uk), CStarRing.norm_mem_unitary_mul _ um]
  have b1 := (norm_mul_le (coc F κ t - coc F μ t) (F.σ t x)).trans
    (mul_le_mul_of_nonneg_right b (norm_nonneg _))
  have b2 := (norm_mul_le (F.σ t x) (star (coc F κ t - coc F μ t))).trans
    (mul_le_mul_of_nonneg_left ((norm_star _).le.trans b) (norm_nonneg _))
  rw [F.norma] at b1 b2
  linarith

theorem medias_proximas (h : Relogio F κ) (hμ : Relogio F μ) (hx : Relogio F x) (t : ℝ) :
    ‖media (perturbado h) x t - media (perturbado hμ) x t‖ ≤ 2 * ‖κ - μ‖ * ‖x‖ * t ^ 2 := by
  have hk := (h.perturba hx).inteiro
  have hm := (hμ.perturba hx).inteiro
  have h1 := cota_da_reta (f := fun r : ℝ => media (perturbado h) x r - media (perturbado hμ) x r)
    (C := 2 * (‖κ - μ‖ * |t|) * ‖x‖) (by simp [media_zero hk, media_zero hm])
    (fun r => (na_reta (media_deriv hk r)).sub (na_reta (media_deriv hm r))) t fun r hr => by
      rw [hk.real, hm.real]
      exact (fluxos_proximos h hμ r x).trans (by gcongr)
  refine h1.trans (le_of_eq ?_)
  rw [← sq_abs t]; ring

/-- ★★★★★ **A ORDEM DO COCICLO ENTRE DUAS PERNAS, EM ÁLGEBRA DE QUALQUER TIPO.** Se os relógios `κ(s)` e `μ(s)` tendem ao
mesmo `κ₀` e `p(s)⁻¹·(κ(s) − μ(s)) → X`, então, para TODO tempo modular `t`,
`p(s)⁻¹·([Dω^{κ(s)} : Dω^{μ(s)}]_t − 1) → −i·∫₀ᵗ σ^{κ₀}_r(X) dr`. -/
theorem a_ordem_entre_estados {ι : Type*} {l : Filter ι} {κ μ : ι → A} {κ0 X : A} {p : ι → ℝ}
    (hκ : ∀ s, Relogio F (κ s)) (hμ : ∀ s, Relogio F (μ s)) (h0 : Relogio F κ0) (hX : Relogio F X)
    (lκ : Tendsto κ l (𝓝 κ0)) (lμ : Tendsto μ l (𝓝 κ0)) (lX : Tendsto (fun s => (p s)⁻¹ • (κ s - μ s)) l (𝓝 X))
    (t : ℝ) :
    Tendsto (fun s => (p s)⁻¹ • (entre F (κ s) (μ s) t - 1)) l
      (𝓝 ((-I) • media (perturbado h0) X t)) := by
  set Y : ι → A := fun s => (p s)⁻¹ • (κ s - μ s) with hY
  have rY : ∀ s, Relogio F (Y s) := fun s => ((hκ s).menos (hμ s)).escala _
  have rd : ∀ s, Relogio F (κ s - μ s) := fun s => (hκ s).menos (hμ s)
  have ld : Tendsto (fun s => ‖κ s - μ s‖) l (𝓝 0) := by
    have := (lκ.sub lμ).norm; rwa [sub_self, norm_zero] at this
  have lm : Tendsto (fun s => ‖μ s - κ0‖) l (𝓝 0) := by
    have := (lμ.sub_const κ0).norm; rwa [sub_self, norm_zero] at this
  have lY : Tendsto (fun s => ‖Y s - X‖) l (𝓝 0) := by
    have := (lX.sub_const X).norm; rwa [sub_self, norm_zero] at this
  have lYn : Tendsto (fun s => ‖Y s‖) l (𝓝 ‖X‖) := lX.norm
  refine tendsto_iff_norm_sub_tendsto_zero.mpr (squeeze_zero (fun _ => norm_nonneg _) (g := fun s =>
    ‖Y s‖ * ‖κ s - μ s‖ * t ^ 2 + (2 * ‖μ s - κ0‖ * ‖Y s‖ * t ^ 2 + ‖Y s - X‖ * |t|)) (fun s => ?_) ?_)
  · have b1 := a_primeira_ordem_do_coc ((hμ s).perturba (rd s)) t
    have b2 := medias_proximas (hμ s) h0 (rY s) t
    have i0 := (h0.perturba (rY s)).inteiro
    have iX := (h0.perturba hX).inteiro
    have b3 := media_cota (F := perturbado h0) (h0.perturba ((rY s).menos hX)).inteiro t
    have e3 : media (perturbado h0) (Y s - X) t = media (perturbado h0) (Y s) t - media (perturbado h0) X t := by
      have := media_soma (h0.perturba ((rY s).menos hX)).inteiro iX (t:ℂ)
      rw [sub_add_cancel] at this
      rw [this, add_sub_cancel_right]
    rw [e3] at b3
    rw [← o_cociclo_entre_estados (hκ s) (hμ s)] at b1
    have e1 : media (perturbado (hμ s)) (Y s) t = (p s)⁻¹ • media (perturbado (hμ s)) (κ s - μ s) t := by
      have := media_escala (((p s)⁻¹ : ℝ) : ℂ) ((hμ s).perturba (rd s)).inteiro (t:ℂ)
      rwa [Complex.coe_smul, Complex.coe_smul] at this
    have e : (p s)⁻¹ • (entre F (κ s) (μ s) t - 1) - (-I) • media (perturbado h0) X t =
        (p s)⁻¹ • (entre F (κ s) (μ s) t - 1 + I • media (perturbado (hμ s)) (κ s - μ s) t) +
        ((-I) • (media (perturbado (hμ s)) (Y s) t - media (perturbado h0) (Y s) t) +
          (-I) • (media (perturbado h0) (Y s) t - media (perturbado h0) X t)) := by
      rw [e1, smul_add, smul_comm (p s)⁻¹ I]
      module
    rw [e]
    refine (norm_add_le _ _).trans (add_le_add ?_ ((norm_add_le _ _).trans (add_le_add ?_ ?_)))
    · rw [norm_smul]
      calc ‖(p s)⁻¹‖ * _ ≤ ‖(p s)⁻¹‖ * (‖κ s - μ s‖ ^ 2 * t ^ 2) := by gcongr
        _ = ‖Y s‖ * ‖κ s - μ s‖ * t ^ 2 := by simp only [hY, norm_smul]; ring
    · rw [norm_smul]; simpa using b2
    · rw [norm_smul]; simpa using b3
  · have : Tendsto (fun s => ‖Y s‖ * ‖κ s - μ s‖ * t ^ 2 + (2 * ‖μ s - κ0‖ * ‖Y s‖ * t ^ 2 + ‖Y s - X‖ * |t|)) l
        (𝓝 (‖X‖ * 0 * t ^ 2 + (2 * 0 * ‖X‖ * t ^ 2 + 0 * |t|))) :=
      ((lYn.mul ld).mul_const _).add ((((lm.const_mul 2).mul lYn).mul_const _).add (lY.mul_const _))
    simpa using this

/-- ★★★★ A MESMA ORDEM NO GERADOR: `p(s)⁻¹·(d/dt)₀[Dω^{κ(s)} : Dω^{μ(s)}]_t → −i·X`. -/
theorem a_ordem_no_gerador {ι : Type*} {l : Filter ι} {κ μ : ι → A} {X : A} {p : ι → ℝ}
    (hκ : ∀ s, Relogio F (κ s)) (hμ : ∀ s, Relogio F (μ s))
    (lX : Tendsto (fun s => (p s)⁻¹ • (κ s - μ s)) l (𝓝 X)) :
    Tendsto (fun s => (p s)⁻¹ • deriv (entre F (κ s) (μ s)) 0) l (𝓝 ((-I) • X)) := by
  have e : ∀ s, (p s)⁻¹ • deriv (entre F (κ s) (μ s)) 0 = (-I) • ((p s)⁻¹ • (κ s - μ s)) := fun s => by
    rw [(o_gerador_e_a_diferenca (hκ s) (hμ s)).deriv, smul_comm]
  simp only [e]
  exact lX.const_smul _

end

end TGLExt.AOrdemDoCocicloEmTodoTipo
