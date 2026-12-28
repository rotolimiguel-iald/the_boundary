import TGLExt.OTomitaDeCadaEstado
import Mathlib.Analysis.InnerProductSpace.ProdL2

/-!
# A fronteira é o espaço do domínio: o resolvente `(1 + Δ_ψ)⁻¹` de TODO estado fiel

Fala do operador (28/12/2026): «A fronteira é o espaço do domínio».

Leitura tipada aqui. O operador modular `Δ_ψ = S_ψ* S̄_ψ` (de `OTomitaDeCadaEstado`) é ilimitado:
ele só está definido num DOMÍNIO `D(Δ_ψ)`, e é nesse domínio que a fronteira mora. O teorema de
von Neumann (para `T*T̄`, aqui com `T = S_ψ` antilinear) diz que o domínio é um espaço inteiro
de volta: há um operador LIMITADO `R_ψ = (1 + Δ_ψ)⁻¹`, definido no espaço todo, que leva o
espaço todo EXATAMENTE sobre o domínio. Tudo o que entra é levado à fronteira, e a fronteira é
exatamente o que o resolvente alcança.

## O que se prova (tudo geral, para qualquer álgebra de von Neumann `A ⊆ B(E)` e qualquer `ξ`)

1. ★★★★ `existe_resolvente` (von Neumann): para todo `v` há `a` no domínio com `(1 + Δ)a = v`.
   A prova é a projeção ortogonal REAL do par `(v, 0)` sobre o fecho do gráfico de `S_ψ` em
   `E ⊕ E` (`S_ψ` é antilinear, o gráfico é só um subespaço real).
2. ★★★ `unicidade`: a solução é única (positividade de `Δ`), sem hipótese sobre `ξ`.
3. ★★★★ `resolvente A ξ : E →L[ℂ] E`: o resolvente como operador limitado, com
   `o_resolvente_e_contracao` (`‖R‖ ≤ 1`), `o_resolvente_e_autoadjunto`,
   `o_resolvente_e_positivo` (`‖Rv‖² ≤ re⟨v, Rv⟩`), e `o_resolvente_e_o_resolvente_em_menos_um`
   (`−1 ∉ Sp(Δ_ψ)`).
4. ★★★★ `a_fronteira_e_o_espaco_do_dominio`: `range R_ψ = D(Δ_ψ)`.
5. ★★★ Com `ξ` cíclico e separador: `R_ψ` é injetivo, `1 − R_ψ` é injetivo (`Δ_ψ` não tem núcleo:
   `o_modular_nao_tem_nucleo`), e `R_ψ ξ = ½ ξ` (o vácuo é lido pela metade).
6. ★★★★ `o_espectro_pelo_resolvente`: `z ∈ Sp(Δ_ψ) ⟺ z ≠ −1 ∧ (1 + z)⁻¹ ∈ σ(R_ψ)`. O espectro
   do operador ilimitado é o espectro de um operador LIMITADO, o da Mathlib (`spectrum ℂ`).
7. ★★★★ `o_invariante_pelos_resolventes`: o invariante de Connes `S(A) = ⋂_ψ Sp(Δ_ψ)` é a
   interseção dos espectros (limitados) dos resolventes.

Língua jurídica: o domínio é a jurisdição do operador; fora dela ele não age. O resolvente é a
contenção (`‖R‖ ≤ 1`) que dá ao poder ilimitado `Δ` uma jurisdição sobre o espaço todo.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.AFronteiraEODominio

open TGLExt.OTomitaDeCadaEstado TGLExt.OFechoDeVonNeumann
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [CompleteSpace E]
variable (A : VonNeumannAlgebra E)

/-! ## 1. O domínio -/

/-- ★ O DOMÍNIO de `Δ_ψ`: os `η` que têm imagem pelo operador modular. É a fronteira. -/
def dominio (ξ : E) : Set E := {η | ∃ ζ : E, (η, ζ) ∈ grafoModular A ξ}

/-! ## 2. O gráfico de `Δ` é um subespaço complexo -/

theorem fecho_add {ξ : E} {p q : E × E} (hp : p ∈ closure (grafoS A ξ))
    (hq : q ∈ closure (grafoS A ξ)) : p + q ∈ closure (grafoS A ξ) := by
  refine map_mem_closure₂ (f := fun a b : E × E => a + b) continuous_add hp hq ?_
  rintro _ ⟨x, hx, rfl⟩ _ ⟨y, hy, rfl⟩
  refine ⟨x + y, add_mem hx hy, ?_⟩
  show (x ξ, star x ξ) + (y ξ, star y ξ) = ((x + y) ξ, star (x + y) ξ)
  simp [star_add]

/-- O fecho do gráfico de `S` é estável pela ação torcida `(a, b) ↦ (c a, c̄ b)`. -/
theorem fecho_smul {ξ : E} {p : E × E} (hp : p ∈ closure (grafoS A ξ)) (c : ℂ) :
    (c • p.1, starRingEnd ℂ c • p.2) ∈ closure (grafoS A ξ) := by
  refine map_mem_closure (f := fun q : E × E => (c • q.1, starRingEnd ℂ c • q.2))
    (by fun_prop) hp ?_
  rintro _ ⟨x, hx, rfl⟩
  refine ⟨c • x, A.toStarSubalgebra.smul_mem hx c, ?_⟩
  show (c • x ξ, starRingEnd ℂ c • star x ξ) = ((c • x) ξ, star (c • x) ξ)
  rw [star_smul, Complex.star_def]
  rfl

/-- O fecho do gráfico de `S` é estável pela troca (`S̄² = 1`). -/
theorem fecho_troca {ξ : E} {p : E × E} (hp : p ∈ closure (grafoS A ξ)) :
    (p.2, p.1) ∈ closure (grafoS A ξ) := by
  refine map_mem_closure (f := fun q : E × E => (q.2, q.1)) (by fun_prop) hp ?_
  rintro _ ⟨x, hx, rfl⟩
  refine ⟨star x, star_mem hx, ?_⟩
  show (star x ξ, x ξ) = (star x ξ, star (star x) ξ)
  rw [star_star]

theorem adj_add {ξ : E} {p q : E × E} (hp : p ∈ grafoAdj A ξ) (hq : q ∈ grafoAdj A ξ) :
    p + q ∈ grafoAdj A ξ := by
  intro x hx
  show ⟪star x ξ, p.1 + q.1⟫_ℂ = ⟪p.2 + q.2, x ξ⟫_ℂ
  rw [inner_add_right, inner_add_left, hp x hx, hq x hx]

theorem adj_smul {ξ : E} {p : E × E} (hp : p ∈ grafoAdj A ξ) (c : ℂ) :
    (starRingEnd ℂ c • p.1, c • p.2) ∈ grafoAdj A ξ := by
  intro x hx
  show ⟪star x ξ, starRingEnd ℂ c • p.1⟫_ℂ = ⟪c • p.2, x ξ⟫_ℂ
  rw [inner_smul_right, inner_smul_left, hp x hx]

theorem modular_add {ξ : E} {p q : E × E} (hp : p ∈ grafoModular A ξ)
    (hq : q ∈ grafoModular A ξ) : p + q ∈ grafoModular A ξ := by
  obtain ⟨θ, h1, h2⟩ := hp
  obtain ⟨θ', h1', h2'⟩ := hq
  exact ⟨θ + θ', fecho_add A h1 h1', adj_add A h2 h2'⟩

theorem modular_smul {ξ : E} {p : E × E} (hp : p ∈ grafoModular A ξ) (c : ℂ) :
    c • p ∈ grafoModular A ξ := by
  obtain ⟨θ, h1, h2⟩ := hp
  refine ⟨starRingEnd ℂ c • θ, fecho_smul A h1 c, ?_⟩
  have h := adj_smul A h2 c
  exact h

theorem modular_neg {ξ : E} {p : E × E} (hp : p ∈ grafoModular A ξ) :
    -p ∈ grafoModular A ξ := by
  have h := modular_smul A hp (-1)
  rwa [neg_one_smul] at h

theorem modular_sub {ξ : E} {p q : E × E} (hp : p ∈ grafoModular A ξ)
    (hq : q ∈ grafoModular A ξ) : p - q ∈ grafoModular A ξ := by
  rw [sub_eq_add_neg]
  exact modular_add A hp (modular_neg A hq)

/-! ## 3. Existência: a projeção real sobre o gráfico (von Neumann) -/

/-- O fecho do gráfico de `S` como subespaço REAL de `E ⊕ E` (norma L²). -/
noncomputable def grafoReal (ξ : E) :
    letI : InnerProductSpace ℝ E := InnerProductSpace.complexToReal
    Submodule ℝ (WithLp 2 (E × E)) :=
  letI : InnerProductSpace ℝ E := InnerProductSpace.complexToReal
  { carrier := {p | WithLp.ofLp p ∈ closure (grafoS A ξ)}
    add_mem' := fun {p q} hp hq => by
      show WithLp.ofLp p + WithLp.ofLp q ∈ closure (grafoS A ξ)
      exact fecho_add A hp hq
    zero_mem' := by
      show ((0 : E), (0 : E)) ∈ closure (grafoS A ξ)
      apply subset_closure
      exact ⟨0, zero_mem A, by simp⟩
    smul_mem' := fun r {p} hp => by
      show ((r : ℂ) • (WithLp.ofLp p).1, (r : ℂ) • (WithLp.ofLp p).2) ∈ closure (grafoS A ξ)
      have h := fecho_smul A hp (r : ℂ)
      rwa [Complex.conj_ofReal] at h }

/-- ★★★★ EXISTÊNCIA (von Neumann): para todo `v` há `a` e `θ = S̄a` com `S*θ = v − a`,
    isto é, `(1 + Δ_ψ) a = v`. -/
theorem existe_resolvente (ξ v : E) :
    ∃ a θ : E, (a, θ) ∈ closure (grafoS A ξ) ∧ (θ, v - a) ∈ grafoAdj A ξ := by
  letI : InnerProductSpace ℝ E := InnerProductSpace.complexToReal
  set K := grafoReal A ξ with hKdef
  have hK : IsClosed (K : Set (WithLp 2 (E × E))) :=
    isClosed_closure.preimage (WithLp.prod_continuous_ofLp 2 E E)
  haveI : CompleteSpace K := hK.completeSpace_coe
  set u : WithLp 2 (E × E) := WithLp.toLp 2 (v, (0 : E)) with hu
  set p := K.starProjection u with hp
  have hpK : WithLp.ofLp p ∈ closure (grafoS A ξ) := K.starProjection_apply_mem u
  refine ⟨(WithLp.ofLp p).1, (WithLp.ofLp p).2, hpK, ?_⟩
  intro x hx
  -- os dois testes de ortogonalidade: `x` e `i·x`
  have hw : ∀ c : ℂ, WithLp.toLp 2 ((c • x) ξ, star (c • x) ξ) ∈ K := fun c => by
    show ((c • x) ξ, star (c • x) ξ) ∈ closure (grafoS A ξ)
    exact subset_closure ⟨c • x, A.toStarSubalgebra.smul_mem hx c, rfl⟩
  have horto : ∀ c : ℂ,
      Complex.re ⟪v - (WithLp.ofLp p).1, c • x ξ⟫_ℂ +
        Complex.re ⟪(0 : E) - (WithLp.ofLp p).2, starRingEnd ℂ c • star x ξ⟫_ℂ = 0 := by
    intro c
    have h0 := K.starProjection_inner_eq_zero u _ (hw c)
    rw [WithLp.prod_inner_apply] at h0
    have e1 : star (c • x) ξ = starRingEnd ℂ c • star x ξ := by
      rw [star_smul, Complex.star_def]
      rfl
    simp only [WithLp.ofLp_sub, WithLp.ofLp_toLp, Prod.fst_sub, Prod.snd_sub, hu] at h0
    rw [e1] at h0
    exact h0
  have h1 := horto 1
  have hI := horto Complex.I
  simp only [one_smul, map_one, zero_sub, inner_neg_left, inner_smul_right,
    Complex.conj_I] at h1 hI
  apply Complex.ext
  · simp only [Complex.neg_re] at h1
    rw [← inner_conj_symm (star x ξ) ((WithLp.ofLp p).2), Complex.conj_re]
    linarith
  · simp only [Complex.neg_re, Complex.mul_re, Complex.I_re, Complex.I_im, zero_mul,
      one_mul, zero_sub, neg_mul, Complex.neg_im, neg_neg] at hI
    rw [← inner_conj_symm (star x ξ) ((WithLp.ofLp p).2), Complex.conj_im]
    linarith

/-! ## 4. Unicidade -/

/-- ★★★ UNICIDADE: `(1 + Δ) a = 0` só para `a = 0` (positividade), sem hipótese sobre `ξ`. -/
theorem nucleo_trivial {ξ a : E} (h : (a, -a) ∈ grafoModular A ξ) : a = 0 := by
  obtain ⟨θ, h1, h2⟩ := positividade A h
  rw [inner_neg_left, inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K] at h2
  have h3 : ‖θ‖ ^ 2 = -(‖a‖ ^ 2) := by exact_mod_cast h2
  have h4 : ‖a‖ ^ 2 = 0 := by nlinarith [sq_nonneg ‖θ‖, sq_nonneg ‖a‖]
  exact norm_eq_zero.mp (pow_eq_zero_iff (n := 2) (by norm_num) |>.mp h4)

theorem unicidade {ξ v a b : E} (ha : (a, v - a) ∈ grafoModular A ξ)
    (hb : (b, v - b) ∈ grafoModular A ξ) : a = b := by
  have h := modular_sub A ha hb
  have e : (a, v - a) - (b, v - b) = (a - b, -(a - b)) := by
    ext <;> simp
  rw [e] at h
  exact sub_eq_zero.mp (nucleo_trivial A h)

/-! ## 5. O resolvente como operador limitado -/

/-- A solução de `(1 + Δ) a = v`. -/
noncomputable def resolventeFn (ξ v : E) : E := Classical.choose (existe_resolvente A ξ v)

theorem resolventeFn_spec (ξ v : E) : (resolventeFn A ξ v, v - resolventeFn A ξ v) ∈ grafoModular A ξ := by
  obtain ⟨θ, h1, h2⟩ := Classical.choose_spec (existe_resolvente A ξ v)
  exact ⟨θ, h1, h2⟩

theorem resolventeFn_eq {ξ v a : E} (h : (a, v - a) ∈ grafoModular A ξ) :
    resolventeFn A ξ v = a :=
  unicidade A (resolventeFn_spec A ξ v) h

/-- A cota: `‖a‖² ≤ re⟨v, a⟩` para `(1 + Δ) a = v`. -/
theorem cota_quadratica {ξ v a : E} (h : (a, v - a) ∈ grafoModular A ξ) :
    ‖a‖ ^ 2 ≤ Complex.re ⟪v, a⟫_ℂ := by
  obtain ⟨θ, -, h2⟩ := positividade A h
  have e : ⟪v, a⟫_ℂ = ⟪a, a⟫_ℂ + ⟪θ, θ⟫_ℂ := by
    rw [h2, ← inner_add_left, add_sub_cancel]
  have ha : (⟪a, a⟫_ℂ).re = ‖a‖ ^ 2 := inner_self_eq_norm_sq (𝕜 := ℂ) a
  have hθ : (⟪θ, θ⟫_ℂ).re = ‖θ‖ ^ 2 := inner_self_eq_norm_sq (𝕜 := ℂ) θ
  rw [e, Complex.add_re, ha, hθ]
  nlinarith [sq_nonneg ‖θ‖]

theorem cota_norma {ξ v a : E} (h : (a, v - a) ∈ grafoModular A ξ) : ‖a‖ ≤ ‖v‖ := by
  have h1 := cota_quadratica A h
  have h2 : Complex.re ⟪v, a⟫_ℂ ≤ ‖v‖ * ‖a‖ :=
    (Complex.re_le_norm _).trans (norm_inner_le_norm (𝕜 := ℂ) v a)
  rcases (norm_nonneg a).eq_or_lt with h0 | h0
  · rw [← h0]
    exact norm_nonneg v
  · nlinarith

/-- O resolvente como aplicação linear. -/
noncomputable def resolventeLin (ξ : E) : E →ₗ[ℂ] E where
  toFun := resolventeFn A ξ
  map_add' v w := by
    apply resolventeFn_eq
    have h := modular_add A (resolventeFn_spec A ξ v) (resolventeFn_spec A ξ w)
    have e : (resolventeFn A ξ v, v - resolventeFn A ξ v) +
        (resolventeFn A ξ w, w - resolventeFn A ξ w) =
        (resolventeFn A ξ v + resolventeFn A ξ w,
          v + w - (resolventeFn A ξ v + resolventeFn A ξ w)) := by
      ext <;> simp; abel
    rwa [e] at h
  map_smul' c v := by
    apply resolventeFn_eq
    have h := modular_smul A (resolventeFn_spec A ξ v) c
    have e : c • (resolventeFn A ξ v, v - resolventeFn A ξ v) =
        (c • resolventeFn A ξ v, c • v - c • resolventeFn A ξ v) := by
      ext <;> simp [smul_sub]
    rwa [e] at h

/-- ★★★★ O RESOLVENTE `R_ψ = (1 + Δ_ψ)⁻¹`, limitado, definido no espaço todo. -/
noncomputable def resolvente (ξ : E) : E →L[ℂ] E :=
  (resolventeLin A ξ).mkContinuous 1 (fun v => by
    rw [one_mul]
    exact cota_norma A (resolventeFn_spec A ξ v))

theorem resolvente_apply (ξ v : E) : resolvente A ξ v = resolventeFn A ξ v := rfl

/-- ★★★ `(R v, v − R v)` está no gráfico: `(1 + Δ) R v = v`. -/
theorem resolvente_no_grafo (ξ v : E) :
    (resolvente A ξ v, v - resolvente A ξ v) ∈ grafoModular A ξ :=
  resolventeFn_spec A ξ v

/-- ★★★ `R (1 + Δ) = 1` no domínio. -/
theorem resolvente_do_grafo {ξ : E} {p : E × E} (hp : p ∈ grafoModular A ξ) :
    resolvente A ξ (p.1 + p.2) = p.1 := by
  apply resolventeFn_eq
  rw [add_sub_cancel_left]
  exact hp

/-- ★★★★ A FRONTEIRA É O ESPAÇO DO DOMÍNIO: a imagem do resolvente é exatamente o domínio de
    `Δ_ψ`. Tudo o que entra é levado à fronteira; a fronteira é o que o resolvente alcança. -/
theorem a_fronteira_e_o_espaco_do_dominio (ξ : E) :
    Set.range (resolvente A ξ) = dominio A ξ := by
  ext η
  constructor
  · rintro ⟨v, rfl⟩
    exact ⟨_, resolvente_no_grafo A ξ v⟩
  · rintro ⟨ζ, h⟩
    exact ⟨η + ζ, resolvente_do_grafo A h⟩

/-- ★★★ O resolvente é uma CONTRAÇÃO: `‖R_ψ‖ ≤ 1`. -/
theorem o_resolvente_e_contracao (ξ : E) : ‖resolvente A ξ‖ ≤ 1 :=
  LinearMap.mkContinuous_norm_le _ zero_le_one _

/-- ★★★ POSITIVIDADE: `‖R v‖² ≤ re⟨v, R v⟩`. -/
theorem o_resolvente_e_positivo (ξ v : E) :
    ‖resolvente A ξ v‖ ^ 2 ≤ Complex.re ⟪v, resolvente A ξ v⟫_ℂ :=
  cota_quadratica A (resolvente_no_grafo A ξ v)

/-- ★★★★ O resolvente é AUTO-ADJUNTO: `⟨R v, w⟩ = ⟨v, R w⟩`. -/
theorem simetria (ξ v w : E) :
    ⟪resolvente A ξ v, w⟫_ℂ = ⟪v, resolvente A ξ w⟫_ℂ := by
  obtain ⟨θa, ha1, ha2⟩ := resolvente_no_grafo A ξ v
  obtain ⟨θb, hb1, hb2⟩ := resolvente_no_grafo A ξ w
  set a := resolvente A ξ v
  set b := resolvente A ξ w
  -- ⟨θa, θb⟩ = ⟨w − b, a⟩ e ⟨θb, θa⟩ = ⟨v − a, b⟩
  have e1 : ⟪θa, θb⟫_ℂ = ⟪w - b, a⟫_ℂ := adjunta_no_fecho A ha1 hb2
  have e2 : ⟪θb, θa⟫_ℂ = ⟪v - a, b⟫_ℂ := adjunta_no_fecho A hb1 ha2
  have e3 : ⟪a, w⟫_ℂ = ⟪a, b⟫_ℂ + ⟪a, w - b⟫_ℂ := by
    rw [← inner_add_right, add_sub_cancel]
  have e4 : ⟪v, b⟫_ℂ = ⟪a, b⟫_ℂ + ⟪v - a, b⟫_ℂ := by
    rw [← inner_add_left, add_sub_cancel]
  have e5 : ⟪a, w - b⟫_ℂ = ⟪v - a, b⟫_ℂ := by
    rw [← inner_conj_symm, ← e1, ← e2, inner_conj_symm]
  rw [e3, e4, e5]

theorem o_resolvente_e_autoadjunto (ξ : E) : IsSelfAdjoint (resolvente A ξ) := by
  rw [ContinuousLinearMap.isSelfAdjoint_iff_isSymmetric]
  intro v w
  exact simetria A ξ v w

/-- ★★★ `R` é o resolvente de `Δ` no ponto `−1`: `−1 ∉ Sp(Δ_ψ)`. -/
theorem o_resolvente_e_o_resolvente_em_menos_um (ξ : E) : Resolvente A ξ (-1) := by
  refine ⟨resolvente A ξ, fun v => ?_, fun p hp => ?_⟩
  · have e : (-1 : ℂ) • resolvente A ξ v + v = v - resolvente A ξ v := by
      rw [neg_one_smul]; abel
    rw [e]
    exact resolvente_no_grafo A ξ v
  · rw [sub_eq_add_neg, ← neg_smul, neg_neg, one_smul, add_comm]
    exact resolvente_do_grafo A hp

theorem menos_um_fora_do_espectro (ξ : E) : (-1 : ℂ) ∉ espectroDe A ξ :=
  fun h => h (o_resolvente_e_o_resolvente_em_menos_um A ξ)

/-! ## 6. Com `ξ` cíclico e separador -/

/-- ★★★ `R_ψ` é injetivo. -/
theorem o_resolvente_e_injetivo {ξ : E} (hc : Ciclico A ξ) (hs : Separador A ξ) {v : E}
    (h : resolvente A ξ v = 0) : v = 0 := by
  have h1 := resolvente_no_grafo A ξ v
  rw [h, sub_zero] at h1
  have h0 : ((0 : E), (0 : E)) ∈ grafoModular A ξ := by
    have := modular_smul A h1 0
    rw [zero_smul] at this
    exact this
  exact o_modular_e_funcao A hc hs h1 h0

/-- ★★★★ `Δ_ψ` NÃO TEM NÚCLEO: `Δ a = 0 ⇒ a = 0` (`S̄a = 0` e `S̄² = 1`). -/
theorem o_modular_nao_tem_nucleo {ξ a : E} (hs : Separador A ξ)
    (h : (a, (0 : E)) ∈ grafoModular A ξ) : a = 0 := by
  obtain ⟨θ, h1, h2⟩ := positividade A h
  rw [inner_zero_left, inner_self_eq_zero] at h2
  subst h2
  exact o_operador_de_tomita_e_fechavel A hs (fecho_troca A h1)

/-- ★★★ `1 − R_ψ` é injetivo: `R v = v ⇒ v = 0`. -/
theorem um_menos_o_resolvente_e_injetivo {ξ : E} (hs : Separador A ξ) {v : E}
    (h : resolvente A ξ v = v) : v = 0 := by
  have h1 := resolvente_no_grafo A ξ v
  rw [h, sub_self] at h1
  exact o_modular_nao_tem_nucleo A hs h1

/-- ★★★ O VÁCUO É LIDO PELA METADE: `R_ψ ξ = ½ ξ` (porque `Δ_ψ ξ = ξ`). -/
theorem o_vacuo_pela_metade (ξ : E) : resolvente A ξ ξ = (1 / 2 : ℂ) • ξ := by
  apply resolventeFn_eq
  have h := modular_smul A (vetor_no_grafo A ξ) (1 / 2 : ℂ)
  have e : (1 / 2 : ℂ) • (ξ, (1 : ℂ) • ξ) = ((1 / 2 : ℂ) • ξ, ξ - (1 / 2 : ℂ) • ξ) := by
    ext
    · rfl
    · show (1 / 2 : ℂ) • (1 : ℂ) • ξ = ξ - (1 / 2 : ℂ) • ξ
      rw [one_smul]
      nth_rewrite 2 [← one_smul ℂ ξ]
      rw [← sub_smul]
      norm_num
  rwa [e] at h

/-! ## 7. O espectro do operador ilimitado é o espectro de um operador limitado -/

/-- As duas identidades do resolvente (para um resolvente `Rz` de `Δ` em `z`). -/
theorem identidade_esq {ξ : E} {z : ℂ} {Rz : E →L[ℂ] E}
    (h1 : ∀ v, (Rz v, z • Rz v + v) ∈ grafoModular A ξ) (v : E) :
    (1 + z) • resolvente A ξ (Rz v) = Rz v - resolvente A ξ v := by
  have e := resolvente_do_grafo A (h1 v)
  have e2 : Rz v + (z • Rz v + v) = (1 + z) • Rz v + v := by module
  dsimp only at e
  rw [e2, map_add, map_smul] at e
  rw [eq_sub_iff_add_eq]
  exact e

theorem identidade_dir {ξ : E} {z : ℂ} {Rz : E →L[ℂ] E}
    (h2 : ∀ p ∈ grafoModular A ξ, Rz (p.2 - z • p.1) = p.1) (v : E) :
    (1 + z) • Rz (resolvente A ξ v) = Rz v - resolvente A ξ v := by
  have e := h2 _ (resolvente_no_grafo A ξ v)
  dsimp only at e
  have e2 : v - resolvente A ξ v - z • resolvente A ξ v = v - (1 + z) • resolvente A ξ v := by
    module
  rw [e2, map_sub, map_smul] at e
  calc (1 + z) • Rz (resolvente A ξ v)
      = Rz v - (Rz v - (1 + z) • Rz (resolvente A ξ v)) := by abel
    _ = Rz v - resolvente A ξ v := by rw [e]

/-- Invertibilidade pelo ponto: um inverso pontual dos dois lados dá uma unidade. -/
theorem unidade_pelo_ponto {X C : E →L[ℂ] E} (h1 : ∀ v, X (C v) = v) (h2 : ∀ v, C (X v) = v) :
    IsUnit X :=
  isUnit_iff_exists.mpr ⟨C, ContinuousLinearMap.ext h1, ContinuousLinearMap.ext h2⟩

theorem algebraMap_apply' (μ : ℂ) (v : E) : (algebraMap ℂ (E →L[ℂ] E) μ) v = μ • v := by
  rw [Algebra.algebraMap_eq_smul_one]
  rfl

/-- ★★★★ O ESPECTRO PELO RESOLVENTE: `z ∈ Sp(Δ_ψ) ⟺ z ≠ −1 ∧ (1 + z)⁻¹ ∈ σ(R_ψ)`. -/
theorem o_espectro_pelo_resolvente (ξ : E) (z : ℂ) :
    z ∈ espectroDe A ξ ↔ z ≠ -1 ∧ (1 + z)⁻¹ ∈ spectrum ℂ (resolvente A ξ) := by
  constructor
  · intro hz
    have hz1 : z ≠ -1 := fun h => menos_um_fora_do_espectro A ξ (h ▸ hz)
    have hw : (1 + z) ≠ 0 := fun h0 => hz1 (by linear_combination h0)
    refine ⟨hz1, ?_⟩
    rw [spectrum.mem_iff]
    intro hu
    apply hz
    obtain ⟨B, hB1, hB2⟩ := isUnit_iff_exists.mp hu
    set μ := (1 + z)⁻¹ with hμ
    have hBv : ∀ v, (resolvente A ξ) (B v) = μ • B v - v := fun v => by
      have := congrArg (fun T : E →L[ℂ] E => T v) hB1
      simp only [mul_apply_eq_comp, sub_apply,
        algebraMap_apply', one_apply_eq_self] at this
      calc (resolvente A ξ) (B v) = μ • B v - (μ • B v - (resolvente A ξ) (B v)) := by abel
        _ = μ • B v - v := by rw [this]
    have hvB : ∀ v, B ((resolvente A ξ) v) = μ • B v - v := fun v => by
      have := congrArg (fun T : E →L[ℂ] E => T v) hB2
      simp only [mul_apply_eq_comp, sub_apply,
        algebraMap_apply', one_apply_eq_self, map_sub, map_smul] at this
      calc B ((resolvente A ξ) v) = μ • B v - (μ • B v - B ((resolvente A ξ) v)) := by abel
        _ = μ • B v - v := by rw [this]
    refine ⟨μ • ((resolvente A ξ) * B), fun v => ?_, fun p hp => ?_⟩
    · have hg := modular_smul A (resolvente_no_grafo A ξ (B v)) μ
      show (μ • (resolvente A ξ) (B v), z • μ • (resolvente A ξ) (B v) + v) ∈ grafoModular A ξ
      have e : z • μ • (resolvente A ξ) (B v) + v = μ • (B v - (resolvente A ξ) (B v)) := by
        rw [hBv]
        match_scalars
        · rw [hμ]; first | (field_simp; ring) | field_simp
        · rw [hμ]; first | (field_simp; ring) | field_simp
      rw [e]
      exact hg
    · show μ • (resolvente A ξ) (B (p.2 - z • p.1)) = p.1
      have e1 := resolvente_do_grafo A hp
      have e2 : p.2 - z • p.1 = (p.1 + p.2) - (1 + z) • p.1 := by module
      have hc : (resolvente A ξ) (B (p.2 - z • p.1)) = B ((resolvente A ξ) (p.2 - z • p.1)) := by rw [hBv, hvB]
      rw [hc, e2, map_sub (resolvente A ξ), map_smul (resolvente A ξ), e1, map_sub B, map_smul B, hvB p.1]
      match_scalars
      · rw [hμ]; first | (field_simp; ring) | field_simp
      · rw [hμ]; first | (field_simp; ring) | field_simp
  · rintro ⟨hz1, hμ⟩ ⟨Rz, h1, h2⟩
    have hw : (1 + z) ≠ 0 := fun h => hz1 (by linear_combination h)
    rw [spectrum.mem_iff] at hμ
    apply hμ
    have hl : ∀ v, (resolvente A ξ) (Rz v) = (1 + z)⁻¹ • (Rz v - (resolvente A ξ) v) := fun v => by
      rw [← identidade_esq A h1 v, smul_smul, inv_mul_cancel₀ hw, one_smul]
    have hr : ∀ v, Rz ((resolvente A ξ) v) = (1 + z)⁻¹ • (Rz v - (resolvente A ξ) v) := fun v => by
      rw [← identidade_dir A h2 v, smul_smul, inv_mul_cancel₀ hw, one_smul]
    refine unidade_pelo_ponto (C := (1 + z) • (1 + (1 + z) • Rz)) (fun v => ?_) (fun v => ?_)
    · simp only [sub_apply, algebraMap_apply', smul_apply,
        add_apply, one_apply_eq_self, map_add, map_smul, hl]
      match_scalars
      · first | (field_simp; ring) | field_simp
      · first | (field_simp; ring) | field_simp
      · first | (field_simp; ring) | field_simp
    · simp only [sub_apply, algebraMap_apply', smul_apply,
        add_apply, one_apply_eq_self, map_sub, map_smul, hr]
      match_scalars
      · first | (field_simp; ring) | field_simp
      · first | (field_simp; ring) | field_simp
      · first | (field_simp; ring) | field_simp

/-- ★★★★ O INVARIANTE DE CONNES PELOS RESOLVENTES: `S(A) = ⋂_ψ Sp(Δ_ψ)` é a interseção, sobre os
    estados fiéis, dos espectros LIMITADOS dos resolventes `(1 + Δ_ψ)⁻¹`, lidos por
    `z ↦ (1 + z)⁻¹`. -/
theorem o_invariante_pelos_resolventes :
    invarianteS A = {z | ∀ ξ : E, Ciclico A ξ → Separador A ξ →
      z ≠ -1 ∧ (1 + z)⁻¹ ∈ spectrum ℂ (resolvente A ξ)} := by
  ext z
  simp only [invarianteS, Set.mem_setOf_eq, o_espectro_pelo_resolvente]

/-- ★★★ Os pontos não nulos de `σ(R_ψ)` são os `(1 + z)⁻¹` com `z ∈ Sp(Δ_ψ)`. -/
theorem o_espectro_do_resolvente (ξ : E) {μ : ℂ} (hμ : μ ≠ 0) :
    μ ∈ spectrum ℂ (resolvente A ξ) ↔ μ⁻¹ - 1 ∈ espectroDe A ξ := by
  rw [o_espectro_pelo_resolvente]
  have e : 1 + (μ⁻¹ - 1) = μ⁻¹ := by ring
  rw [e, inv_inv]
  constructor
  · intro h
    refine ⟨?_, h⟩
    intro h'
    apply hμ
    have : μ⁻¹ = 0 := by linear_combination h'
    exact inv_eq_zero.mp this
  · exact fun h => h.2

/-! ## 8. Resumo -/

/-- ★★★★ A FRONTEIRA É O ESPAÇO DO DOMÍNIO. Para toda álgebra de von Neumann `A` e todo
    vetor `ξ` (estado `ψ = ⟨ξ, ·ξ⟩`), o resolvente `R_ψ = (1 + Δ_ψ)⁻¹` é um operador limitado do
    espaço todo, contração, auto-adjunto e positivo, cuja imagem é EXATAMENTE o domínio de
    `Δ_ψ`; o vácuo é lido pela metade; e o espectro do operador ilimitado `Δ_ψ` é o espectro do
    operador limitado `R_ψ` por `z ↦ (1 + z)⁻¹`. Com `ξ` cíclico e separador, `R_ψ` e `1 − R_ψ`
    são injetivos. -/
theorem a_fronteira_e_o_dominio (ξ : E) :
    Set.range (resolvente A ξ) = dominio A ξ ∧
    ‖resolvente A ξ‖ ≤ 1 ∧
    IsSelfAdjoint (resolvente A ξ) ∧
    (∀ v, ‖resolvente A ξ v‖ ^ 2 ≤ Complex.re ⟪v, resolvente A ξ v⟫_ℂ) ∧
    resolvente A ξ ξ = (1 / 2 : ℂ) • ξ ∧
    (-1 : ℂ) ∉ espectroDe A ξ ∧
    (∀ z, z ∈ espectroDe A ξ ↔ z ≠ -1 ∧ (1 + z)⁻¹ ∈ spectrum ℂ (resolvente A ξ)) ∧
    (Ciclico A ξ → Separador A ξ →
      (∀ v, resolvente A ξ v = 0 → v = 0) ∧ (∀ v, resolvente A ξ v = v → v = 0)) :=
  ⟨a_fronteira_e_o_espaco_do_dominio A ξ, o_resolvente_e_contracao A ξ,
    o_resolvente_e_autoadjunto A ξ, o_resolvente_e_positivo A ξ, o_vacuo_pela_metade A ξ,
    menos_um_fora_do_espectro A ξ, o_espectro_pelo_resolvente A ξ,
    fun hc hs => ⟨fun _ h => o_resolvente_e_injetivo A hc hs h,
      fun _ h => um_menos_o_resolvente_e_injetivo A hs h⟩⟩

end TGLExt.AFronteiraEODominio
