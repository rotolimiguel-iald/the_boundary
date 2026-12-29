import TGLExt.OsRelogiosInteirosDoVacuo

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# O tempo modular não é um relógio da álgebra   [TGLExt — v421]

`OSinalDoTempoNosRelogios` deixou uma pergunta: qual relógio é o tempo. Aqui ela é respondida dentro da álgebra, em
qualquer tipo, quando o que o fluxo modular deixa parado é só o múltiplo do Um (`Ergodico`): nenhum.

* ★★★ `ergodico_de_vetores`: basta que o vácuo seja o único vetor parado.
* ★★★ `o_fluxo_nao_estica_relogio`: `σ_t(x) = r·x` com `x ≠ 0` só para `|r| = 1`. O impulso de Lorentz estica a luz por
  `e^{±χ}`: ele não age assim em relógio nenhum da álgebra.
* ★★★★ `nenhum_relogio_gera_o_tempo`: se `σ_t = Ad e^{itκ}` com `κ` na álgebra, então o fluxo é parado.
* ★★★★ `so_o_um_tem_frequencia`: se `σ_t(x) = e^{μt}·x` com `x ≠ 0` inteiro, então `x` é múltiplo do Um (usa KMS).
* ★★★★★ `familia_finita_e_escalar`: todo espaço de dimensão finita de relógios que o tempo modular leva nele mesmo é
  feito de múltiplos do Um.
* ★★★★★ `nenhuma_familia_de_pernas_anda_com_o_tempo` (PAREDE): duas ou mais pernas independentes nunca são levadas nelas
  mesmas pelo tempo modular. As quatro pernas de uma tétrada, na álgebra, não carregam o tempo.

## Estatuto

Hipóteses dos enunciados: KMS, estado fiel e `Ergodico`. As três são teorema na cunha de Maxwell (módulo
`OTempoNaCunhaDeMaxwell`). O tempo aparece fora da álgebra, nos deslocamentos: `OSinalDoTempoSaiDoFluxo`. `AFronteira` não
se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.OTempoNaoEUmRelogio

open Complex Filter Topology
open OCocicloEmTodoTipo OCocicloEmTodoTipo.Fluxo OEstadoPerturbadoPeloRelogio ATorcaoEACurvaturaEmTodoTipo

noncomputable section

variable {A : Type*} [CStarAlgebra A] {F : Fluxo A} {ω : A →L[ℂ] ℂ}

/-- [DEF] O FLUXO É ERGÓDICO na álgebra: o que ele deixa parado é múltiplo do Um. -/
def Ergodico (F : Fluxo A) : Prop := ∀ x : A, (∀ t, F.σ t x = x) → ∃ c : ℂ, x = c • 1

/-- Num vácuo modular, se o vácuo é o único vetor parado (a menos de múltiplo), o fluxo é ergódico na álgebra. -/
theorem ergodico_de_vetores {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
    {N : VonNeumannAlgebra H} (V : OsRelogiosInteirosDoVacuo.VacuoModular N)
    (h : ∀ v : H, (∀ t, V.U t v = v) → ∃ c : ℂ, v = c • V.Ω) : Ergodico V.fluxo := by
  intro x hx
  obtain ⟨c, hc⟩ := h ((x : H →L[ℂ] H) V.Ω) fun t => by
    have h1 := congrArg (fun y : V.Alg => (y : H →L[ℂ] H) V.Ω) (hx t)
    have h2 : V.U t ((x : H →L[ℂ] H) (V.U (-t) V.Ω)) = (x : H →L[ℂ] H) V.Ω := h1
    rwa [V.fixo] at h2
  refine ⟨c, Subtype.ext (sub_eq_zero.mp (V.separador _ (sub_mem x.2 (c • (1 : V.Alg)).2) ?_))⟩
  show (x : H →L[ℂ] H) V.Ω - c • V.Ω = 0
  rw [hc, sub_self]

/-! ## 1. O fluxo não estica e não é gerado por dentro -/

/-- ★★★ O FLUXO NÃO ESTICA RELÓGIO: a única escala possível é de módulo 1. -/
theorem o_fluxo_nao_estica_relogio {t r : ℝ} {x : A} (hx : x ≠ 0) (h : F.σ t x = r • x) : |r| = 1 := by
  have h1 := F.norma t x
  rw [h, norm_smul, Real.norm_eq_abs] at h1
  exact mul_right_cancel₀ (norm_ne_zero_iff.mpr hx) (h1.trans (one_mul _).symm)

/-- ★★★★ **NENHUM RELÓGIO DA ÁLGEBRA GERA O TEMPO MODULAR**: se `σ_t(x) = e^{itκ} x e^{−itκ}` com `κ` na álgebra, então
`κ` é múltiplo do Um e o fluxo é parado. -/
theorem nenhum_relogio_gera_o_tempo (he : Ergodico F) (κ : A)
    (h : ∀ (t : ℝ) x, F.σ t x = NormedSpace.exp ((I * t) • κ) * x * NormedSpace.exp (-((I * t) • κ))) :
    (∃ c : ℂ, κ = c • 1) ∧ ∀ t x, F.σ t x = x := by
  have hu : ∀ t : ℝ, NormedSpace.exp ((I * t) • κ) * NormedSpace.exp (-((I * t) • κ)) = 1 := fun t => by
    letI : NormedAlgebra ℚ A := NormedAlgebra.restrictScalars ℚ ℂ A
    rw [← NormedSpace.exp_add_of_commute ((Commute.refl _).neg_right), add_neg_cancel, NormedSpace.exp_zero]
  have hκ : ∀ t, F.σ t κ = κ := fun t => by
    have hc : Commute κ (NormedSpace.exp ((I * t) • κ)) := ((Commute.refl κ).smul_right _).exp_right
    rw [h, ← hc.eq, mul_assoc, hu, mul_one]
  obtain ⟨c, hc⟩ := he κ hκ
  refine ⟨⟨c, hc⟩, fun t x => ?_⟩
  have hcom : Commute x (NormedSpace.exp ((I * t) • κ)) := by
    refine Commute.exp_right (Commute.smul_right ?_ _)
    rw [hc]; exact (Commute.one_right x).smul_right c
  rw [h, ← hcom.eq, mul_assoc, hu, mul_one]

/-! ## 2. A velocidade de um relógio -/

/-- [DEF] A VELOCIDADE do elemento no tempo modular: `δ(x) = d/dt σ_t(x)` em `t = 0`. -/
def velocidade (F : Fluxo A) (x : A) : A := deriv (F.em x) 0

/-- A órbita comuta com o fluxo: `σ_t(f(z)) = f(t + z)`. -/
theorem fluxo_da_orbita {x : A} {f : ℂ → A} (hf : F.Orbita x f) (t : ℝ) (z : ℂ) : F.σ t (f z) = f (t + z) := by
  have h1 : Differentiable ℂ fun z => F.linear t (f z) := (F.linear t).differentiable.comp hf.1
  have h2 : Differentiable ℂ fun z : ℂ => f (t + z) := hf.1.comp (by fun_prop)
  have h := iguais_na_reta h1 h2 fun s => by
    show F.σ t (f s) = f (t + s)
    rw [hf.2 s, ← F.soma, ← hf.2, ofReal_add]
  exact congrFun h z

/-- A derivada da órbita é a órbita da velocidade. -/
theorem orbita_da_velocidade {x : A} (hx : F.Inteiro x) : F.Orbita (velocidade F x) (deriv (F.em x)) := by
  have hd := hx.derivavel
  refine ⟨differentiableOn_univ.mp (hd.differentiableOn.deriv isOpen_univ), fun t => ?_⟩
  have h1 : HasDerivAt (fun z => F.linear t (F.em x z)) (F.linear t (velocidade F x)) 0 :=
    (F.linear t).hasFDerivAt.comp_hasDerivAt (0 : ℂ) (hd 0).hasDerivAt
  have h2 : HasDerivAt (fun z : ℂ => F.em x (t + z)) (deriv (F.em x) t) 0 := by
    have h3 : HasDerivAt (F.em x) (deriv (F.em x) t) ((t:ℂ) + 0) := by rw [add_zero]; exact (hd t).hasDerivAt
    exact h3.comp_const_add (t:ℂ) 0
  have e : (fun z => F.linear t (F.em x z)) = fun z : ℂ => F.em x (t + z) := funext fun z => fluxo_da_orbita hx.orbita t z
  rw [e] at h1
  exact h2.unique h1

theorem velocidade_soma {x y : A} (hx : F.Inteiro x) (hy : F.Inteiro y) :
    velocidade F (x + y) = velocidade F x + velocidade F y := by
  unfold velocidade
  rw [(hx.orbita.add hy.orbita).em_eq]
  exact deriv_fun_add (hx.derivavel 0) (hy.derivavel 0)

theorem velocidade_escala {x : A} (c : ℂ) (hx : F.Inteiro x) : velocidade F (c • x) = c • velocidade F x := by
  unfold velocidade
  rw [(hx.orbita.smul c).em_eq]
  exact deriv_fun_const_smul c (hx.derivavel 0)

/-- Se a velocidade é zero, o elemento está parado. -/
theorem parado_de_velocidade_nula {x : A} (hx : F.Inteiro x) (h : velocidade F x = 0) (t : ℝ) : F.σ t x = x := by
  have ho := orbita_da_velocidade hx
  have hz : F.Orbita (velocidade F x) fun _ => 0 := by
    rw [h]; exact ⟨differentiable_const _, fun t => (map_zero _).symm⟩
  have e := ho.unica hz
  have hc := constante_de_derivada_nula (f := F.em x) (fun z => by
    have := (hx.derivavel z).hasDerivAt
    rwa [congrFun e z] at this) t
  rw [← hx.real t, hc, hx.orbita.zero]

/-- A velocidade fica no espaço, se ele tem dimensão finita e o fluxo o leva nele mesmo. -/
theorem velocidade_mem (V : Submodule ℂ A) [FiniteDimensional ℂ V] (hσ : ∀ t, ∀ x ∈ V, F.σ t x ∈ V) {x : A}
    (hx : F.Inteiro x) (hV : x ∈ V) : velocidade F x ∈ V := by
  have h1 : HasDerivAt (fun s : ℝ => F.em x s) (velocidade F x) 0 := by
    have h0 : HasDerivAt (F.em x) (velocidade F x) ((0:ℝ):ℂ) := by rw [ofReal_zero]; exact (hx.derivavel 0).hasDerivAt
    have h3 := h0.scomp (0:ℝ) Complex.ofRealCLM.hasDerivAt
    rw [Complex.ofRealCLM_apply, ofReal_one, one_smul] at h3
    exact h3
  have h2 := hasDerivAt_iff_tendsto_slope_zero.mp h1
  refine (Submodule.closed_of_finiteDimensional V).mem_of_tendsto h2 (Eventually.of_forall fun s => ?_)
  rw [zero_add, hx.real s, hx.real 0, ← Complex.coe_smul]
  exact V.smul_mem _ (V.sub_mem (hσ s x hV) (hσ 0 x hV))

/-! ## 3. Só o Um tem frequência -/

/-- Se a velocidade é `μ·x`, a órbita é `e^{μz}·x`. -/
theorem orbita_exponencial {x : A} (hx : F.Inteiro x) {μ : ℂ} (h : velocidade F x = μ • x) (z : ℂ) :
    F.em x z = exp (μ * z) • x := by
  have e : deriv (F.em x) = fun z => μ • F.em x z := by
    refine (orbita_da_velocidade hx).unica ?_
    rw [h]; exact hx.orbita.smul μ
  have hd : ∀ z, HasDerivAt (fun z => exp (-(μ * z)) • F.em x z) 0 z := fun z => by
    have h1 : HasDerivAt (F.em x) (μ • F.em x z) z := by
      have := (hx.derivavel z).hasDerivAt
      rwa [congrFun e z] at this
    have h2 : HasDerivAt (fun z : ℂ => exp (-(μ * z))) (exp (-(μ * z)) * -(μ * 1)) z :=
      (((hasDerivAt_id z).const_mul μ).neg).cexp
    have h3 := h2.smul h1
    have e1 : exp (-(μ * z)) • μ • F.em x z + (exp (-(μ * z)) * -(μ * 1)) • F.em x z = 0 := by
      rw [smul_smul, ← add_smul]
      rw [show exp (-(μ * z)) * μ + exp (-(μ * z)) * -(μ * 1) = 0 by ring, zero_smul]
    rw [← e1]; exact h3
  have hc := constante_de_derivada_nula hd z
  simp only [mul_zero, neg_zero, Complex.exp_zero, one_smul] at hc
  rw [hx.orbita.zero] at hc
  nth_rewrite 2 [← hc]
  rw [smul_smul, ← Complex.exp_add, add_neg_cancel, Complex.exp_zero, one_smul]

/-- ★★★★ **SÓ O UM TEM FREQUÊNCIA**: num estado KMS fiel e ergódico, um elemento inteiro não nulo com `δ(x) = μ·x` é
múltiplo do Um. -/
theorem so_o_um_tem_frequencia (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F) {x : A} (hx : F.Inteiro x) (h0 : x ≠ 0)
    {μ : ℂ} (h : velocidade F x = μ • x) : ∃ c : ℂ, x = c • 1 := by
  have ho := orbita_exponencial hx h
  have hσ : ∀ t : ℝ, F.σ t x = exp (μ * t) • x := fun t => by rw [← hx.real t, ho]
  -- a frequência é imaginária
  have hn : ∀ t : ℝ, ‖exp (μ * t)‖ = 1 := fun t => by
    have h1 := F.norma t x
    rw [hσ, norm_smul] at h1
    exact mul_right_cancel₀ (norm_ne_zero_iff.mpr h0) (h1.trans (one_mul _).symm)
  have hre : μ.re = 0 := by
    have h1 := hn 1
    rw [Complex.norm_exp] at h1
    simpa using h1
  have hs : ∀ t : ℝ, star (exp (μ * t)) * exp (μ * t) = 1 := fun t => by
    rw [Complex.star_def, ← Complex.normSq_eq_conj_mul_self, Complex.normSq_eq_norm_sq, hn]; norm_num
  -- x*x e xx* estão parados
  obtain ⟨c, hc⟩ := he (star x * x) fun t => by
    rw [map_mul, map_star, hσ, star_smul, smul_mul_smul_comm, hs, one_smul]
  obtain ⟨c', hc'⟩ := he (x * star x) fun t => by
    rw [map_mul, map_star, hσ, star_smul, smul_mul_smul_comm, mul_comm (exp _), hs, one_smul]
  have hcc : c = c' := by
    have h1 : x * (star x * x) = (x * star x) * x := (mul_assoc _ _ _).symm
    rw [hc, hc', mul_smul_comm, smul_mul_assoc, mul_one, one_mul] at h1
    exact smul_left_injective ℂ h0 h1
  have hxx : star x * x ≠ 0 := fun h1 => h0 (CStarRing.star_mul_self_eq_zero_iff x |>.mp h1)
  have hc0 : c ≠ 0 := fun h1 => hxx (by rw [hc, h1, zero_smul])
  have hω : ω 1 ≠ 0 := fun h1 => by
    have h2 := hf 1 (by rw [star_one, one_mul]; exact h1)
    exact h0 (by rw [← mul_one x, h2, mul_zero])
  -- KMS fecha: e^{−iμ} = 1
  have hkms := hk x (star x) hx
  rw [ho, mul_smul_comm, map_smul, hc, hc', map_smul, map_smul, ← hcc, smul_eq_mul, smul_eq_mul] at hkms
  have h1 : exp (μ * -I) = 1 := (mul_right_cancel₀ (mul_ne_zero hc0 hω) (by rw [one_mul]; exact hkms.symm))
  have him : μ.im = 0 := by
    have h2 := congrArg norm h1
    rw [Complex.norm_exp, norm_one] at h2
    simpa using h2
  have hμ : μ = 0 := Complex.ext hre him
  exact he x fun t => by rw [hσ, hμ, zero_mul, Complex.exp_zero, one_smul]

/-! ## 4. Nenhuma família finita carrega o tempo -/

/-- ★★★★★ **FAMÍLIA FINITA É ESCALAR**: num estado KMS fiel e ergódico, todo espaço de dimensão finita de elementos inteiros
que o tempo modular leva nele mesmo é feito de múltiplos do Um. -/
theorem familia_finita_e_escalar (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F) (V : Submodule ℂ A)
    [FiniteDimensional ℂ V] (hI : ∀ x ∈ V, F.Inteiro x) (hσ : ∀ t, ∀ x ∈ V, F.σ t x ∈ V) :
    ∀ x ∈ V, ∃ c : ℂ, x = c • 1 := by
  let D : V →ₗ[ℂ] V :=
    { toFun := fun x => ⟨velocidade F x, velocidade_mem V hσ (hI x x.2) x.2⟩
      map_add' := fun x y => Subtype.ext (velocidade_soma (hI x x.2) (hI y y.2))
      map_smul' := fun c x => Subtype.ext (velocidade_escala c (hI x x.2)) }
  have hD : ∀ x : V, ((D x : V) : A) = velocidade F x := fun _ => rfl
  suffices h : D = 0 by
    intro x hx
    refine he x fun t => parado_de_velocidade_nula (hI x hx) ?_ t
    have h1 := hD ⟨x, hx⟩
    rw [h] at h1
    exact h1.symm
  by_contra hne
  let R : Submodule ℂ V := LinearMap.range D
  have hR : ∀ y ∈ R, D y ∈ R := fun y _ => ⟨y, rfl⟩
  haveI : Nontrivial R := by
    rw [Submodule.nontrivial_iff_ne_bot]
    exact fun h => hne (LinearMap.range_eq_bot.mp h)
  obtain ⟨μ, hμ⟩ := Module.End.exists_eigenvalue (D.restrict hR)
  obtain ⟨y, hy⟩ := hμ.exists_hasEigenvector
  have hy0 : ((y : V) : A) ≠ 0 := fun h => hy.2 (Subtype.ext (Subtype.ext h))
  have hy1 : velocidade F ((y : V) : A) = μ • ((y : V) : A) := by
    have h1 := congrArg (fun z : R => ((z : V) : A)) hy.apply_eq_smul
    exact h1
  obtain ⟨c, hc⟩ := so_o_um_tem_frequencia hk hf he (hI _ (y : V).2) hy0 hy1
  -- y = D x com y escalar: a órbita de x é x + z·y, limitada na reta
  obtain ⟨x, hx⟩ := y.2
  have hx1 : velocidade F (x : A) = ((y : V) : A) := by rw [← hD, hx]
  have hxI := hI x x.2
  have hyc : F.Orbita (velocidade F (x : A)) fun _ => ((y : V) : A) := by
    rw [hx1]
    refine ⟨differentiable_const _, fun t => ?_⟩
    rw [hc, map_smul, map_one]
  have e := (orbita_da_velocidade hxI).unica hyc
  have hd : ∀ z, HasDerivAt (fun z => F.em (x : A) z - z • ((y : V) : A)) 0 z := fun z => by
    have h1 := (hxI.derivavel z).hasDerivAt
    rw [congrFun e z] at h1
    have h2 := h1.sub ((hasDerivAt_id z).smul_const ((y : V) : A))
    rw [one_smul, sub_self] at h2
    exact h2
  have hl : ∀ t : ℝ, F.σ t (x : A) = (x : A) + (t:ℂ) • ((y : V) : A) := fun t => by
    have h1 := constante_de_derivada_nula hd t
    rw [zero_smul, sub_zero, hxI.orbita.zero, hxI.real] at h1
    exact sub_eq_iff_eq_add.mp h1
  have hb : ∀ t : ℝ, |t| * ‖((y : V) : A)‖ ≤ 2 * ‖(x : A)‖ := fun t => by
    have h1 : (t:ℂ) • ((y : V) : A) = F.σ t (x : A) - (x : A) := by rw [hl, add_sub_cancel_left]
    have h2 := norm_sub_le (F.σ t (x : A)) (x : A)
    rw [← h1, norm_smul, Complex.norm_real, Real.norm_eq_abs, F.norma] at h2
    linarith
  have hp : 0 < ‖((y : V) : A)‖ := norm_pos_iff.mpr hy0
  have h1 := hb ((2 * ‖(x : A)‖ + 1) / ‖((y : V) : A)‖)
  rw [abs_of_nonneg (by positivity), div_mul_cancel₀ _ hp.ne'] at h1
  linarith

variable {ι : Type} [Fintype ι]

theorem real_de_escalar {x : A} (hs : IsSelfAdjoint x) (h : ∃ c : ℂ, x = c • 1) : ∃ r : ℝ, x = r • 1 := by
  obtain ⟨c, hc⟩ := h
  refine ⟨c.re, ?_⟩
  have h1 : star x = (starRingEnd ℂ c) • 1 := by rw [hc, star_smul, star_one]; rfl
  have h2 : (2:ℂ) • x = (2:ℂ) • (c.re • (1 : A)) := by
    rw [two_smul]
    nth_rewrite 1 [← hs.star_eq]
    rw [h1, hc, ← add_smul, ← Complex.coe_smul c.re, smul_smul]
    congr 1
    rw [add_comm, Complex.add_conj]; push_cast; ring
  exact smul_right_injective A (two_ne_zero) h2

/-- ★★★★★ **PAREDE: NENHUMA FAMÍLIA DE PERNAS ANDA COM O TEMPO.** Num estado KMS fiel e ergódico, se o tempo modular leva as
pernas em combinações reais delas mesmas, então há no máximo uma perna. As quatro pernas de uma tétrada, tomadas na álgebra,
nunca são levadas umas nas outras pelo tempo modular, nem por impulso nem por rotação. -/
theorem nenhuma_familia_de_pernas_anda_com_o_tempo (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F) (L : Pernas F ι)
    (h : ∀ t a, F.σ t (L.P a) ∈ Submodule.span ℝ (Set.range L.P)) : Fintype.card ι ≤ 1 := by
  classical
  let V : Submodule ℂ A := Submodule.span ℂ (Set.range L.P)
  haveI : FiniteDimensional ℂ V := FiniteDimensional.span_of_finite ℂ (Set.finite_range _)
  have hr : ∀ x ∈ Submodule.span ℝ (Set.range L.P), x ∈ V := fun x hx =>
    Submodule.span_le_restrictScalars ℝ ℂ (Set.range L.P) hx
  have hI : ∀ x ∈ V, F.Inteiro x := fun x hx => by
    induction hx using Submodule.span_induction with
    | mem x hx => obtain ⟨a, rfl⟩ := hx; exact (L.rel a).inteiro
    | zero => exact ⟨fun _ => 0, differentiable_const _, fun _ => (map_zero _).symm⟩
    | add x y _ _ hx hy => exact (hx.orbita.add hy.orbita).inteiro
    | smul c x _ hx => exact (hx.orbita.smul c).inteiro
  have hσ : ∀ t, ∀ x ∈ V, F.σ t x ∈ V := fun t x hx => by
    induction hx using Submodule.span_induction with
    | mem x hx => obtain ⟨a, rfl⟩ := hx; exact hr _ (h t a)
    | zero => rw [map_zero]; exact V.zero_mem
    | add x y _ _ hx hy => rw [map_add]; exact V.add_mem hx hy
    | smul c x _ hx => rw [map_smul]; exact V.smul_mem c hx
  have hs := fun a => real_de_escalar (L.rel a).auto
    (familia_finita_e_escalar hk hf he V hI hσ _ (Submodule.subset_span ⟨a, rfl⟩))
  refine Fintype.card_le_one_iff.mpr fun a b => ?_
  by_contra hab
  obtain ⟨r, hr⟩ := hs a
  obtain ⟨s, hs⟩ := hs b
  have hz : L.relogio (s • Pi.single a 1 - r • Pi.single b 1) = 0 := by
    have e : ∀ i, L.relogio (Pi.single i 1) = L.P i := fun i => by
      unfold Pernas.relogio; rw [Fintype.linearCombination_apply_single, one_smul]
    rw [map_sub, map_smul, map_smul, e, e, hr, hs, smul_smul, smul_smul, mul_comm, sub_self]
  have h1 := congrFun (L.relogio_eq_zero.mp hz) a
  simp only [Pi.sub_apply, Pi.smul_apply, Pi.single_eq_same, Pi.single_eq_of_ne hab, smul_eq_mul, mul_one, mul_zero,
    sub_zero, Pi.zero_apply] at h1
  exact L.indep.ne_zero b (by rw [hs, h1, zero_smul])

/-- ★★★★ As quatro pernas de uma tétrada: em todo estado KMS fiel e ergódico, o tempo modular tira alguma delas do espaço das
quatro. -/
theorem alguma_perna_da_tetrada_sai (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F) (L : Pernas F (Fin 4)) :
    ∃ t a, F.σ t (L.P a) ∉ Submodule.span ℝ (Set.range L.P) := by
  by_contra h
  push Not at h
  have := nenhuma_familia_de_pernas_anda_com_o_tempo hk hf he L h
  simp at this

end

end TGLExt.OTempoNaoEUmRelogio
