import TGLExt.OFechoDeVonNeumann

/-!
# Tomita de CADA estado fiel, sem teorema espectral: `S_ψ`, `Δ_ψ = S_ψ* S̄_ψ`, `Sp(Δ_ψ)`, e o
# invariante intrínseco de Connes `S(M) = ⋂_ψ Sp(Δ_ψ)`

Sobre `OFechoDeVonNeumann` (o bicomutante). Para uma álgebra de von Neumann qualquer `A ⊆ B(E)`
e um vetor `ξ` de `E`, o operador de Tomita e o operador modular de `ψ(x) = ⟨ξ, xξ⟩` são dados só
com operadores limitados e gráficos; a fechabilidade pede `ξ` separador, e a univocidade de `Δ_ψ`
pede `ξ` separador e cíclico. Com `A` em forma padrão, todo estado normal fiel de `A` é um tal `ψ`,
com `ξ` cíclico e separador [KNOWN: Haagerup, 1975]:

* `grafoS A ξ = {(xξ, x*ξ) : x ∈ A}`: o operador de Tomita `S_ψ`;
* `grafoAdj A ξ`: o gráfico do adjunto antilinear `S_ψ*` (pela definição de adjunto, sem
  decomposição polar);
* `grafoModular A ξ`: o gráfico de `Δ_ψ = S_ψ* S̄_ψ` (`S̄_ψ` = fecho do gráfico);
* `espectroDe A ξ = Sp(Δ_ψ)`: os `z` sem resolvente limitado (`R(Δ − z) = 1`, `(Δ − z)R = 1`);
* `invarianteS A = ⋂_ξ Sp(Δ_ξ)`: sobre os `ξ` cíclicos e separadores; com `A` em forma padrão
  é o invariante `S(A)` de Connes [KNOWN: Connes, 1973].

## O que se prova (tudo geral, para qualquer álgebra de von Neumann)

1. ★★★★ `o_operador_de_tomita_e_fechavel`: se `ξ` é separador, `S_ψ` é fechável (o fecho do
   gráfico é um gráfico). Usa o bicomutante: `ξ` separador para `A` é cíclico para `A′`
   (`ciclico_para_o_comutante`), e `A′ξ` está no domínio de `S_ψ*` (`comutante_no_adjunto`).
2. ★★★★ `o_modular_e_funcao`: com `ξ` cíclico e separador, `Δ_ψ` é um operador (unívoco).
3. ★★★ `positividade`: `⟨Δη, η⟩ = ‖S̄η‖² ≥ 0` no gráfico.
4. ★★★★ `autovetor_de_KMS`: um AUTO-OPERADOR KMS (`ψ(y x*) = z̄ ψ(x* y)` para todo `y`) dá um
   autovetor `Δ_ψ(xξ) = z·xξ`; e um autovetor não nulo está no espectro
   (`autovetor_no_espectro`). Em particular `1 ∈ Sp(Δ_ψ)` (`um_no_espectro`).
5. ★★★★ `o_criterio_dos_autooperadores` (critério de Weyl, sem teorema espectral): se para todo
   `ε > 0` há `x ∈ A` com `‖xξ‖ = 1` e `|⟨y*ξ, x*ξ⟩ − λ⟨xξ, yξ⟩| ≤ ε(‖yξ‖ + ‖y*ξ‖)` para todo
   `y ∈ A`, então `λ ∈ Sp(Δ_ψ)`.
6. ★★★★ `zero_no_espectro`: se `‖xξ‖²/‖x*ξ‖²` é ilimitado em `A`, então `0 ∈ Sp(Δ_ψ)`.

7. ★★★★ O auto-operador aproximado só depende do estado (`autooperador_so_depende_do_estado`),
   passa por isometrias do comutante (`autooperador_pelo_comutante`) e pela órbita unitária
   (`autooperador_transportado`: `x ↦ u x u*` para `uξ`, com `u ∈ A` unitário). O exato,
   `(x*ξ, λ·xξ)` no gráfico de `S*`, passa ainda por um `k ∈ A` auto-adjunto que comuta com `x`
   (`adjunto_pela_densidade`: o estado `ψ(k · k)`).

## O que fica aberto

[OPEN] O cociclo de Radon–Nikodym `(Dψ : Dω)_t = Δ_{ψ,ω}^{it} Δ_ω^{−it}` não é construído: ele
pede as potências imaginárias de um operador ilimitado (teorema de Stone, cálculo funcional
ilimitado), fora da Mathlib. O item 5 é uma condição suficiente para `λ ∈ Sp(Δ_ψ)` que fala só
de `A` e de `ξ`; a necessidade dela não é provada aqui.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OTomitaDeCadaEstado

open TGLExt.OFechoDeVonNeumann
open scoped InnerProductSpace

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [CompleteSpace E]
variable (A : VonNeumannAlgebra E)

/-! ## 1. Definições -/

/-- `ξ` é separador: `x ∈ A`, `xξ = 0` ⇒ `x = 0` (o estado `ψ` é fiel). -/
def Separador (ξ : E) : Prop := ∀ x ∈ A, x ξ = 0 → x = 0

/-- `ξ` é cíclico: só `0` é ortogonal a `Aξ`. -/
def Ciclico (ξ : E) : Prop := ∀ η : E, (∀ x ∈ A, ⟪η, x ξ⟫_ℂ = 0) → η = 0

/-- O gráfico do operador de Tomita `S_ψ : xξ ↦ x*ξ`. -/
def grafoS (ξ : E) : Set (E × E) := {p | ∃ x ∈ A, p = (x ξ, star x ξ)}

/-- O gráfico do adjunto antilinear `S_ψ*`: `(η, θ)` com `⟨S(xξ), η⟩ = ⟨θ, xξ⟩` para todo `x`. -/
def grafoAdj (ξ : E) : Set (E × E) := {q | ∀ x ∈ A, ⟪star x ξ, q.1⟫_ℂ = ⟪q.2, x ξ⟫_ℂ}

/-- ★ O gráfico do OPERADOR MODULAR `Δ_ψ = S_ψ* S̄_ψ`. -/
def grafoModular (ξ : E) : Set (E × E) :=
  {p | ∃ θ : E, (p.1, θ) ∈ closure (grafoS A ξ) ∧ (θ, p.2) ∈ grafoAdj A ξ}

/-- `z` tem resolvente limitado: `R` com `(Δ − z)R = 1` e `R(Δ − z) = 1`. -/
def Resolvente (ξ : E) (z : ℂ) : Prop :=
  ∃ R : E →L[ℂ] E, (∀ v, (R v, z • R v + v) ∈ grafoModular A ξ) ∧
    ∀ p ∈ grafoModular A ξ, R (p.2 - z • p.1) = p.1

/-- ★ O ESPECTRO MODULAR `Sp(Δ_ψ)` do estado `ψ = ⟨ξ, ·ξ⟩`. -/
def espectroDe (ξ : E) : Set ℂ := {z | ¬ Resolvente A ξ z}

/-- ★★ `invarianteS A = ⋂_ξ Sp(Δ_ξ)`, sobre os vetores cíclicos e separadores `ξ` de `E`. Com `A`
    em forma padrão, eles dão todos os estados normais fiéis e o conjunto é o invariante `S(A)`
    de Connes [KNOWN: Haagerup, 1975; Connes, 1973]. -/
def invarianteS : Set ℂ :=
  {z | ∀ ξ : E, Ciclico A ξ → Separador A ξ → z ∈ espectroDe A ξ}

/-- Um auto-operador aproximado de razão `λ` e erro `ε`. -/
def AutooperadorAproximado (ξ : E) (l ε : ℝ) (x : E →L[ℂ] E) : Prop :=
  x ∈ A ∧ ‖x ξ‖ = 1 ∧ ∀ y ∈ A,
    ‖⟪star y ξ, star x ξ⟫_ℂ - (l : ℂ) * ⟪x ξ, y ξ⟫_ℂ‖ ≤ ε * (‖y ξ‖ + ‖star y ξ‖)

/-! ## 2. O adjunto -/

theorem inner_star_esq (x : E →L[ℂ] E) (u w : E) : ⟪star x u, w⟫_ℂ = ⟪u, x w⟫_ℂ := by
  rw [ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_left]

theorem inner_star_dir (x : E →L[ℂ] E) (u w : E) : ⟪u, star x w⟫_ℂ = ⟪x u, w⟫_ℂ := by
  rw [ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_right]

/-- ★★★ A relação de adjunto passa ao fecho: `⟨S̄a, θ⟩ = ⟨ζ, a⟩` para `(a, S̄a)` no fecho do
    gráfico e `(θ, ζ)` no gráfico do adjunto. -/
theorem adjunta_no_fecho {ξ : E} {p q : E × E} (hp : p ∈ closure (grafoS A ξ))
    (hq : q ∈ grafoAdj A ξ) : ⟪p.2, q.1⟫_ℂ = ⟪q.2, p.1⟫_ℂ := by
  have hc : IsClosed {p : E × E | ⟪p.2, q.1⟫_ℂ = ⟪q.2, p.1⟫_ℂ} :=
    isClosed_eq (continuous_snd.inner continuous_const) (continuous_const.inner continuous_fst)
  have hs : grafoS A ξ ⊆ {p : E × E | ⟪p.2, q.1⟫_ℂ = ⟪q.2, p.1⟫_ℂ} := by
    rintro _ ⟨x, hx, rfl⟩
    exact hq x hx
  exact closure_minimal hs hc hp

/-- ★★★ POSITIVIDADE: no gráfico de `Δ`, `⟨θ, θ⟩ = ⟨Δη, η⟩` com `θ = S̄η`. -/
theorem positividade {ξ : E} {p : E × E} (hp : p ∈ grafoModular A ξ) :
    ∃ θ : E, (p.1, θ) ∈ closure (grafoS A ξ) ∧ ⟪θ, θ⟫_ℂ = ⟪p.2, p.1⟫_ℂ := by
  obtain ⟨θ, h1, h2⟩ := hp
  exact ⟨θ, h1, adjunta_no_fecho A h1 h2⟩

/-- `A′ξ` está no domínio do adjunto: `(y′ξ, y′*ξ)` está no gráfico de `S*`. -/
theorem comutante_no_adjunto {ξ : E} {y : E →L[ℂ] E} (hy : y ∈ A.commutant) :
    (y ξ, star y ξ) ∈ grafoAdj A ξ := by
  intro x hx
  show ⟪star x ξ, y ξ⟫_ℂ = ⟪star y ξ, x ξ⟫_ℂ
  rw [inner_star_esq, inner_star_esq]
  have h : x * y = y * x := (VonNeumannAlgebra.mem_commutant_iff.mp hy) x hx
  exact congrArg (fun T : E →L[ℂ] E => ⟪ξ, T ξ⟫_ℂ) h

/-! ## 3. Separador ⇒ cíclico para o comutante ⇒ `S` fechável -/

/-- ★★★★ Um vetor separador para `A` é cíclico para `A′` (pelo bicomutante). -/
theorem ciclico_para_o_comutante {ξ : E} (hs : Separador A ξ) :
    fechoOrbita A.commutant.toStarSubalgebra ξ = ⊤ := by
  set B := A.commutant.toStarSubalgebra with hB
  set K := fechoOrbita B ξ with hK
  have hP : K.starProjection ∈ Set.centralizer (B : Set (E →L[ℂ] E)) := by
    rw [Set.mem_centralizer_iff]
    intro a ha
    apply comuta_com_a_projecao K a (orbita_invariante B ξ ha)
    rw [← ContinuousLinearMap.star_eq_adjoint]
    exact orbita_invariante B ξ (star_mem ha)
  have hPA : K.starProjection ∈ A := by
    have e : (B : Set (E →L[ℂ] E)) = Set.centralizer (A : Set (E →L[ℂ] E)) :=
      VonNeumannAlgebra.coe_commutant A
    rw [e, A.centralizer_centralizer] at hP
    exact hP
  have hv : ξ ∈ K :=
    Submodule.le_topologicalClosure _ (⟨1, one_mem B, by simp⟩ : ξ ∈ orbita B ξ)
  have h1 : (1 : E →L[ℂ] E) - K.starProjection = 0 := by
    apply hs _ (sub_mem (one_mem A) hPA)
    show ξ - K.starProjection ξ = 0
    rw [Submodule.starProjection_eq_self_iff.mpr hv, sub_self]
  rw [eq_top_iff]
  intro u _
  have e : u = K.starProjection u := by
    have := congrArg (fun T : E →L[ℂ] E => T u) h1
    simp only [sub_apply, one_apply_eq_self, zero_apply] at this
    exact sub_eq_zero.mp this
  rw [e]
  exact K.starProjection_apply_mem u

/-- ★★★★ O OPERADOR DE TOMITA DE TODO ESTADO FIEL É FECHÁVEL: se `(0, ζ)` está no fecho do
    gráfico de `S_ψ`, então `ζ = 0`. -/
theorem o_operador_de_tomita_e_fechavel {ξ : E} (hs : Separador A ξ) {ζ : E}
    (h : ((0 : E), ζ) ∈ closure (grafoS A ξ)) : ζ = 0 := by
  have hle : fechoOrbita A.commutant.toStarSubalgebra ξ ≤ (ℂ ∙ ζ)ᗮ := by
    apply Submodule.topologicalClosure_minimal
    · intro u hu
      obtain ⟨y, hy, rfl⟩ := hu
      rw [Submodule.mem_orthogonal_singleton_iff_inner_right]
      have e : ⟪ζ, y ξ⟫_ℂ = ⟪star y ξ, (0 : E)⟫_ℂ := adjunta_no_fecho A h (comutante_no_adjunto A hy)
      rw [e, inner_zero_right]
    · exact Submodule.isClosed_orthogonal _
  have hz : ζ ∈ fechoOrbita A.commutant.toStarSubalgebra ξ := by
    rw [ciclico_para_o_comutante A hs]
    exact Submodule.mem_top
  have h0 := hle hz
  rw [Submodule.mem_orthogonal_singleton_iff_inner_right] at h0
  exact inner_self_eq_zero.mp h0

/-- O fecho do gráfico de `S` é fechado para a diferença. -/
theorem fecho_sub {ξ : E} {p q : E × E} (hp : p ∈ closure (grafoS A ξ))
    (hq : q ∈ closure (grafoS A ξ)) : p - q ∈ closure (grafoS A ξ) := by
  refine map_mem_closure₂ (f := fun a b : E × E => a - b) continuous_sub hp hq ?_
  rintro _ ⟨x, hx, rfl⟩ _ ⟨y, hy, rfl⟩
  refine ⟨x - y, sub_mem hx hy, ?_⟩
  show (x ξ, star x ξ) - (y ξ, star y ξ) = ((x - y) ξ, star (x - y) ξ)
  simp [star_sub]

/-- ★★★★ `Δ_ψ` É UM OPERADOR: com `ξ` cíclico e separador, o gráfico de `Δ_ψ` é unívoco. -/
theorem o_modular_e_funcao {ξ : E} (hc : Ciclico A ξ) (hs : Separador A ξ) {η ζ₁ ζ₂ : E}
    (h₁ : (η, ζ₁) ∈ grafoModular A ξ) (h₂ : (η, ζ₂) ∈ grafoModular A ξ) : ζ₁ = ζ₂ := by
  obtain ⟨θ₁, a₁, b₁⟩ := h₁
  obtain ⟨θ₂, a₂, b₂⟩ := h₂
  have hθ : θ₁ = θ₂ := by
    have hd := fecho_sub A a₁ a₂
    rw [Prod.mk_sub_mk, sub_self] at hd
    exact sub_eq_zero.mp (o_operador_de_tomita_e_fechavel A hs hd)
  subst hθ
  apply sub_eq_zero.mp
  apply hc
  intro x hx
  have e₁ : ⟪star x ξ, θ₁⟫_ℂ = ⟪ζ₁, x ξ⟫_ℂ := b₁ x hx
  have e₂ : ⟪star x ξ, θ₁⟫_ℂ = ⟪ζ₂, x ξ⟫_ℂ := b₂ x hx
  rw [inner_sub_left, ← e₁, ← e₂, sub_self]

/-! ## 4. Autovetores e espectro -/

/-- ★★★ Um autovetor não nulo de `Δ_ψ` dá um ponto do espectro. -/
theorem autovetor_no_espectro {ξ η : E} {z : ℂ} (h : (η, z • η) ∈ grafoModular A ξ)
    (hη : η ≠ 0) : z ∈ espectroDe A ξ := by
  rintro ⟨R, -, hR⟩
  apply hη
  have e := hR _ h
  dsimp only at e
  rw [sub_self, map_zero] at e
  exact e.symm

/-- `ξ` é autovetor de `Δ_ψ` com autovalor `1`. -/
theorem vetor_no_grafo (ξ : E) : (ξ, (1 : ℂ) • ξ) ∈ grafoModular A ξ := by
  refine ⟨ξ, subset_closure ⟨1, one_mem A, by rw [star_one]; rfl⟩, ?_⟩
  intro x _
  show ⟪star x ξ, ξ⟫_ℂ = ⟪(1 : ℂ) • ξ, x ξ⟫_ℂ
  rw [one_smul, inner_star_esq]

/-- ★★★ `1 ∈ Sp(Δ_ψ)`. -/
theorem um_no_espectro {ξ : E} (hξ : ξ ≠ 0) : (1 : ℂ) ∈ espectroDe A ξ :=
  autovetor_no_espectro A (vetor_no_grafo A ξ) hξ

/-- Um vetor separador não é nulo (num espaço não trivial). -/
theorem nao_nulo {ξ : E} (hs : Separador A ξ) {v : E} (hv : v ≠ 0) : ξ ≠ 0 := by
  rintro rfl
  apply hv
  have h1 : (1 : E →L[ℂ] E) = 0 := hs 1 (one_mem A) (map_zero _)
  exact congrArg (fun T : E →L[ℂ] E => T v) h1

/-- ★★★★ AUTO-OPERADOR KMS ⇒ AUTOVETOR: se `ψ(y x*) = z̄·ψ(x* y)` para todo `y ∈ A`, então
    `Δ_ψ(xξ) = z·xξ`. -/
theorem autovetor_de_KMS {ξ : E} {x : E →L[ℂ] E} (hx : x ∈ A) {z : ℂ}
    (h : ∀ y ∈ A, ⟪ξ, (y * star x) ξ⟫_ℂ = starRingEnd ℂ z * ⟪ξ, (star x * y) ξ⟫_ℂ) :
    (x ξ, z • x ξ) ∈ grafoModular A ξ := by
  refine ⟨star x ξ, subset_closure ⟨x, hx, rfl⟩, ?_⟩
  intro y hy
  show ⟪star y ξ, star x ξ⟫_ℂ = ⟪z • x ξ, y ξ⟫_ℂ
  rw [inner_star_esq, inner_smul_left, ← inner_star_dir x ξ (y ξ)]
  exact h y hy

/-- O gráfico do adjunto é estável por escalares reais. -/
theorem adj_smul_real {ξ θ ζ : E} (h : (θ, ζ) ∈ grafoAdj A ξ) (r : ℝ) :
    ((r : ℂ) • θ, (r : ℂ) • ζ) ∈ grafoAdj A ξ := by
  intro x hx
  have e : ⟪star x ξ, θ⟫_ℂ = ⟪ζ, x ξ⟫_ℂ := h x hx
  show ⟪star x ξ, (r : ℂ) • θ⟫_ℂ = ⟪(r : ℂ) • ζ, x ξ⟫_ℂ
  rw [inner_smul_right, inner_smul_left, Complex.conj_ofReal, e]

/-- ★★★ Se `x ∈ A`, `‖xξ‖ = 1` e `(x*ξ, λ·xξ)` está no gráfico de `S*` (auto-operador exato,
    normalizado), então `x` é auto-operador aproximado de razão `λ` para todo erro `ε ≥ 0`. -/
theorem autooperador_exato {ξ : E} {x : E →L[ℂ] E} (hx : x ∈ A) {l : ℝ} (hn : ‖x ξ‖ = 1)
    (h : (star x ξ, (l : ℂ) • x ξ) ∈ grafoAdj A ξ) {ε : ℝ} (hε : 0 ≤ ε) :
    AutooperadorAproximado A ξ l ε x := by
  refine ⟨hx, hn, fun y hy => ?_⟩
  have e : ⟪star y ξ, star x ξ⟫_ℂ = ⟪(l : ℂ) • x ξ, y ξ⟫_ℂ := h y hy
  rw [e, inner_smul_left, Complex.conj_ofReal, sub_self, norm_zero]
  exact mul_nonneg hε (by positivity)

/-! ## 5. O critério de Weyl pelos auto-operadores -/

/-- ★★★★ O CRITÉRIO DOS AUTO-OPERADORES (Weyl, sem teorema espectral): se para todo `ε > 0` há
    um auto-operador aproximado de razão `λ` (real) e erro `ε`, então `λ ∈ Sp(Δ_ψ)`. -/
theorem o_criterio_dos_autooperadores {ξ : E} {l : ℝ}
    (h : ∀ ε : ℝ, 0 < ε → ∃ x, AutooperadorAproximado A ξ l ε x) :
    (l : ℂ) ∈ espectroDe A ξ := by
  rintro ⟨R, hR1, -⟩
  obtain ⟨K, hK⟩ : ∃ K : ℝ, K = 2 * ‖R‖ + 1 + |l| * ‖R‖ ^ 2 := ⟨_, rfl⟩
  have hK0 : 0 < K := by rw [hK]; positivity
  have hK' : K ≠ 0 := hK0.ne'
  obtain ⟨x, hx, hn, happ⟩ := h (1 / (2 * K)) (div_pos one_pos (by linarith))
  obtain ⟨θ, h1, h2⟩ := hR1 (x ξ)
  have ha : ⟪star x ξ, θ⟫_ℂ = ⟪(l : ℂ) • R (x ξ) + x ξ, x ξ⟫_ℂ :=
    adjunta_no_fecho A (subset_closure ⟨x, hx, rfl⟩) h2
  have hθθ : ⟪θ, θ⟫_ℂ = ⟪(l : ℂ) • R (x ξ) + x ξ, R (x ξ)⟫_ℂ := adjunta_no_fecho A h1 h2
  have h1' : (R (x ξ), θ) ∈ closure (grafoS A ξ) := h1
  -- a cota aproximada passa ao fecho
  have hb : ‖⟪θ, star x ξ⟫_ℂ - (l : ℂ) * ⟪x ξ, R (x ξ)⟫_ℂ‖ ≤
      1 / (2 * K) * (‖R (x ξ)‖ + ‖θ‖) := by
    have hcl : IsClosed {p : E × E | ‖⟪p.2, star x ξ⟫_ℂ - (l : ℂ) * ⟪x ξ, p.1⟫_ℂ‖ ≤
        1 / (2 * K) * (‖p.1‖ + ‖p.2‖)} :=
      isClosed_le (by fun_prop) (by fun_prop)
    have hs : grafoS A ξ ⊆ {p : E × E | ‖⟪p.2, star x ξ⟫_ℂ - (l : ℂ) * ⟪x ξ, p.1⟫_ℂ‖ ≤
        1 / (2 * K) * (‖p.1‖ + ‖p.2‖)} := by
      rintro _ ⟨y, hy, rfl⟩
      exact happ y hy
    exact closure_minimal hs hcl h1'
  have hθ : ⟪θ, star x ξ⟫_ℂ = (l : ℂ) * ⟪x ξ, R (x ξ)⟫_ℂ + ⟪x ξ, x ξ⟫_ℂ := by
    rw [← inner_conj_symm θ (star x ξ), ha, inner_conj_symm, inner_add_right, inner_smul_right]
  have hηη : ⟪x ξ, x ξ⟫_ℂ = 1 := by
    rw [inner_self_eq_norm_sq_to_K, hn]
    norm_num
  rw [hθ, hηη, add_sub_cancel_left, norm_one] at hb
  have hw : ‖R (x ξ)‖ ≤ ‖R‖ := by
    have := R.le_opNorm (x ξ)
    rw [hn, mul_one] at this
    exact this
  have hθ2 : ‖θ‖ ^ 2 ≤ (|l| * ‖R‖ + 1) * ‖R‖ := by
    have e1 : ‖θ‖ ^ 2 = RCLike.re ⟪θ, θ⟫_ℂ := (inner_self_eq_norm_sq (𝕜 := ℂ) θ).symm
    have e2 : RCLike.re ⟪(l : ℂ) • R (x ξ) + x ξ, R (x ξ)⟫_ℂ ≤
        ‖⟪(l : ℂ) • R (x ξ) + x ξ, R (x ξ)⟫_ℂ‖ := RCLike.re_le_norm _
    have e3 := norm_inner_le_norm (𝕜 := ℂ) ((l : ℂ) • R (x ξ) + x ξ) (R (x ξ))
    have e4 : ‖(l : ℂ) • R (x ξ) + x ξ‖ ≤ |l| * ‖R (x ξ)‖ + 1 := by
      calc ‖(l : ℂ) • R (x ξ) + x ξ‖ ≤ ‖(l : ℂ) • R (x ξ)‖ + ‖x ξ‖ := norm_add_le _ _
        _ = |l| * ‖R (x ξ)‖ + 1 := by
          rw [norm_smul, Complex.norm_real, Real.norm_eq_abs, hn]
    rw [e1, hθθ]
    calc RCLike.re ⟪(l : ℂ) • R (x ξ) + x ξ, R (x ξ)⟫_ℂ
        ≤ ‖(l : ℂ) • R (x ξ) + x ξ‖ * ‖R (x ξ)‖ := e2.trans e3
      _ ≤ (|l| * ‖R (x ξ)‖ + 1) * ‖R (x ξ)‖ := mul_le_mul_of_nonneg_right e4 (norm_nonneg _)
      _ ≤ (|l| * ‖R‖ + 1) * ‖R‖ := by gcongr
  have hθ1 : ‖θ‖ ≤ 1 + (|l| * ‖R‖ + 1) * ‖R‖ := by
    nlinarith [norm_nonneg θ, sq_nonneg (‖θ‖ - 1)]
  have hsum : ‖R (x ξ)‖ + ‖θ‖ ≤ K := by rw [hK]; nlinarith
  have hmeio : 1 / (2 * K) * K = 1 / 2 := by
    rw [one_div, mul_inv, mul_assoc, inv_mul_cancel₀ hK', mul_one, one_div]
  have : (1 : ℝ) ≤ 1 / (2 * K) * K :=
    hb.trans (mul_le_mul_of_nonneg_left hsum (by positivity))
  rw [hmeio] at this
  norm_num at this

/-! ## 6. O zero do espectro -/

/-- ★★★★ O ZERO: se `‖xξ‖² / ‖x*ξ‖²` é ilimitado em `A`, então `0 ∈ Sp(Δ_ψ)`. -/
theorem zero_no_espectro {ξ : E}
    (h : ∀ C : ℝ, ∃ x ∈ A, C * ‖star x ξ‖ ^ 2 < ‖x ξ‖ ^ 2) : (0 : ℂ) ∈ espectroDe A ξ := by
  rintro ⟨R, hR1, -⟩
  obtain ⟨x, hx, hlt⟩ := h ‖R‖
  obtain ⟨θ, h1, h2⟩ := hR1 (x ξ)
  have ha : ⟪star x ξ, θ⟫_ℂ = ⟪(0 : ℂ) • R (x ξ) + x ξ, x ξ⟫_ℂ :=
    adjunta_no_fecho A (subset_closure ⟨x, hx, rfl⟩) h2
  have hθθ : ⟪θ, θ⟫_ℂ = ⟪(0 : ℂ) • R (x ξ) + x ξ, R (x ξ)⟫_ℂ := adjunta_no_fecho A h1 h2
  rw [zero_smul, zero_add] at ha hθθ
  have hθ : ‖θ‖ ^ 2 ≤ ‖R‖ * ‖x ξ‖ ^ 2 := by
    calc ‖θ‖ ^ 2 = RCLike.re ⟪θ, θ⟫_ℂ := (inner_self_eq_norm_sq (𝕜 := ℂ) θ).symm
      _ ≤ ‖⟪x ξ, R (x ξ)⟫_ℂ‖ := by rw [hθθ]; exact RCLike.re_le_norm _
      _ ≤ ‖x ξ‖ * ‖R (x ξ)‖ := norm_inner_le_norm _ _
      _ ≤ ‖x ξ‖ * (‖R‖ * ‖x ξ‖) := mul_le_mul_of_nonneg_left (R.le_opNorm _) (norm_nonneg _)
      _ = ‖R‖ * ‖x ξ‖ ^ 2 := by ring
  have hη : ‖x ξ‖ ^ 2 ≤ ‖star x ξ‖ * ‖θ‖ := by
    have e : ‖x ξ‖ ^ 2 = ‖⟪x ξ, x ξ⟫_ℂ‖ :=
      (inner_self_eq_norm_sq (𝕜 := ℂ) (x ξ)).symm.trans (inner_self_re_eq_norm (x ξ))
    rw [e, ← ha]
    exact norm_inner_le_norm _ _
  have hpos : 0 < ‖x ξ‖ ^ 2 := by
    have := mul_nonneg (norm_nonneg R) (sq_nonneg ‖star x ξ‖)
    linarith
  have h4 : (‖x ξ‖ ^ 2) ^ 2 ≤ ‖star x ξ‖ ^ 2 * (‖R‖ * ‖x ξ‖ ^ 2) := by
    calc (‖x ξ‖ ^ 2) ^ 2 ≤ (‖star x ξ‖ * ‖θ‖) ^ 2 := pow_le_pow_left₀ hpos.le hη 2
      _ = ‖star x ξ‖ ^ 2 * ‖θ‖ ^ 2 := by ring
      _ ≤ ‖star x ξ‖ ^ 2 * (‖R‖ * ‖x ξ‖ ^ 2) := mul_le_mul_of_nonneg_left hθ (sq_nonneg _)
  nlinarith [mul_lt_mul_of_pos_right hlt hpos]

/-! ## 7. O auto-operador anda: só depende do estado, passa pela órbita unitária e pelos
    operadores que comutam com ele -/

/-- Uma isometria (`u*u = 1`) preserva a norma. -/
theorem norma_da_isometria {u : E →L[ℂ] E} (h : star u * u = 1) (v : E) : ‖u v‖ = ‖v‖ := by
  have e : star u (u v) = v := congrArg (fun X : E →L[ℂ] E => X v) h
  rw [norm_eq_sqrt_re_inner (𝕜 := ℂ) (u v), norm_eq_sqrt_re_inner (𝕜 := ℂ) v,
    ← inner_star_esq u (u v) v, e]

/-- ★★★ O AUTO-OPERADOR SÓ DEPENDE DO ESTADO: se `⟨aξ, bξ⟩ = ⟨aη, bη⟩` para todos `a, b ∈ A`
    (o mesmo estado), os auto-operadores aproximados de `ξ` são os de `η`. -/
theorem autooperador_so_depende_do_estado {ξ η : E}
    (h : ∀ a ∈ A, ∀ b ∈ A, ⟪a ξ, b ξ⟫_ℂ = ⟪a η, b η⟫_ℂ) {l ε : ℝ} {x : E →L[ℂ] E}
    (hx : AutooperadorAproximado A ξ l ε x) : AutooperadorAproximado A η l ε x := by
  obtain ⟨hxA, hn, happ⟩ := hx
  have hN : ∀ a ∈ A, ‖a η‖ = ‖a ξ‖ := fun a ha => by
    rw [norm_eq_sqrt_re_inner (𝕜 := ℂ) (a η), norm_eq_sqrt_re_inner (𝕜 := ℂ) (a ξ), h a ha a ha]
  refine ⟨hxA, by rw [hN x hxA, hn], fun y hy => ?_⟩
  rw [hN y hy, hN (star y) (star_mem hy), ← h (star y) (star_mem hy) (star x) (star_mem hxA),
    ← h x hxA y hy]
  exact happ y hy

/-- ★★★ Uma isometria do comutante não muda o estado: para `w ∈ A′` com `w*w = 1`, os
    auto-operadores de `ξ` são os de `wξ`. -/
theorem autooperador_pelo_comutante {ξ : E} {w : E →L[ℂ] E} (hw : w ∈ A.commutant)
    (hw1 : star w * w = 1) {l ε : ℝ} {x : E →L[ℂ] E}
    (hx : AutooperadorAproximado A ξ l ε x) : AutooperadorAproximado A (w ξ) l ε x := by
  have ca : ∀ c ∈ A, c (w ξ) = w (c ξ) := fun c hc =>
    congrArg (fun T : E →L[ℂ] E => T ξ) ((VonNeumannAlgebra.mem_commutant_iff.mp hw) c hc)
  refine autooperador_so_depende_do_estado A (fun a ha b hb => ?_) hx
  have e : star w (w (a ξ)) = a ξ := congrArg (fun X : E →L[ℂ] E => X (a ξ)) hw1
  rw [ca a ha, ca b hb, ← inner_star_esq w (w (a ξ)) (b ξ), e]

/-- ★★★★ TRANSPORTE UNITÁRIO: se `x` é auto-operador de razão `λ` e erro `ε` para `ξ`, e
    `u ∈ A` é unitário, então `u x u*` é auto-operador de razão `λ` e erro `ε` para `uξ` (o
    estado `ψ ∘ Ad u*`). -/
theorem autooperador_transportado {ξ : E} {u : E →L[ℂ] E} (hu : u ∈ A)
    (hu1 : star u * u = 1) (hu2 : u * star u = 1) {l ε : ℝ} {x : E →L[ℂ] E}
    (hx : AutooperadorAproximado A ξ l ε x) :
    AutooperadorAproximado A (u ξ) l ε (u * x * star u) := by
  obtain ⟨hxA, hn, happ⟩ := hx
  have e1 : ∀ v, star u (u v) = v := fun v => congrArg (fun X : E →L[ℂ] E => X v) hu1
  have hu2' : star (star u) * star u = 1 := by rw [star_star]; exact hu2
  refine ⟨mul_mem (mul_mem hu hxA) (star_mem hu), ?_, fun y hy => ?_⟩
  · show ‖u (x (star u (u ξ)))‖ = 1
    rw [e1, norma_da_isometria hu1, hn]
  · have h := happ _ (mul_mem (mul_mem (star_mem hu) hy) hu)
    have s1 : star (u * x * star u) = u * star x * star u := by
      simp only [star_mul, star_star, mul_assoc]
    have s2 : star (star u * y * u) = star u * star y * u := by
      simp only [star_mul, star_star, mul_assoc]
    rw [s2] at h
    have a1 : (star u * star y * u) ξ = star u (star y (u ξ)) := rfl
    have a2 : (star u * y * u) ξ = star u (y (u ξ)) := rfl
    have a3 : (u * star x * star u) (u ξ) = u (star x ξ) := by
      show u (star x (star u (u ξ))) = _
      rw [e1]
    have a4 : (u * x * star u) (u ξ) = u (x ξ) := by
      show u (x (star u (u ξ))) = _
      rw [e1]
    have n1 : ‖star u (y (u ξ))‖ = ‖y (u ξ)‖ := norma_da_isometria hu2' _
    have n2 : ‖star u (star y (u ξ))‖ = ‖star y (u ξ)‖ := norma_da_isometria hu2' _
    have i1 : ⟪star u (star y (u ξ)), star x ξ⟫_ℂ = ⟪star y (u ξ), u (star x ξ)⟫_ℂ :=
      inner_star_esq u _ _
    have i2 : ⟪x ξ, star u (y (u ξ))⟫_ℂ = ⟪u (x ξ), y (u ξ)⟫_ℂ := inner_star_dir u _ _
    rw [a1, a2, n1, n2, i1, i2] at h
    rw [s1, a3, a4]
    exact h

/-- ★★★ TRANSPORTE POR UM OPERADOR QUE COMUTA: se `(x*ξ, λ·xξ)` está no gráfico de `S*` de `ξ`
    e `k ∈ A` é auto-adjunto e comuta com `x`, então `(x*(kξ), λ·x(kξ))` está no gráfico de
    `S*` de `kξ` (o estado `ψ(k · k)`). -/
theorem adjunto_pela_densidade {ξ : E} {x k : E →L[ℂ] E} {l : ℝ} (hk : k ∈ A)
    (hks : star k = k) (hxk : k * x = x * k)
    (h : (star x ξ, (l : ℂ) • x ξ) ∈ grafoAdj A ξ) :
    (star x (k ξ), (l : ℂ) • x (k ξ)) ∈ grafoAdj A (k ξ) := by
  have hxk' : star x * k = k * star x := by
    have e := congrArg star hxk
    rwa [star_mul, star_mul, hks] at e
  intro y hy
  have e : ⟪star (k * y * k) ξ, star x ξ⟫_ℂ = ⟪(l : ℂ) • x ξ, (k * y * k) ξ⟫_ℂ :=
    h (k * y * k) (mul_mem (mul_mem hk hy) hk)
  have s : star (k * y * k) = k * star y * k := by
    simp only [star_mul, hks, mul_assoc]
  rw [s] at e
  have a3 : (k * star y * k) ξ = k (star y (k ξ)) := rfl
  have a4 : (k * y * k) ξ = k (y (k ξ)) := rfl
  rw [a3, a4] at e
  show ⟪star y (k ξ), star x (k ξ)⟫_ℂ = ⟪(l : ℂ) • x (k ξ), y (k ξ)⟫_ℂ
  have a1 : star x (k ξ) = k (star x ξ) := congrArg (fun T : E →L[ℂ] E => T ξ) hxk'
  have a2 : x (k ξ) = k (x ξ) := (congrArg (fun T : E →L[ℂ] E => T ξ) hxk).symm
  have a5 : (l : ℂ) • k (x ξ) = k ((l : ℂ) • x ξ) := (map_smul k _ _).symm
  have i1 : ⟪star k (star y (k ξ)), star x ξ⟫_ℂ = ⟪star y (k ξ), k (star x ξ)⟫_ℂ :=
    inner_star_esq k _ _
  have i2 : ⟪(l : ℂ) • x ξ, star k (y (k ξ))⟫_ℂ = ⟪k ((l : ℂ) • x ξ), y (k ξ)⟫_ℂ :=
    inner_star_dir k _ _
  rw [hks] at i1 i2
  rw [a1, a2, a5, ← i1, ← i2]
  exact e

/-- ★★★ Um auto-operador exato não nulo, normalizado, é auto-operador aproximado de todo erro. -/
theorem autooperador_normalizado {ξ : E} {x : E →L[ℂ] E} (hx : x ∈ A) {l : ℝ}
    (h : (star x ξ, (l : ℂ) • x ξ) ∈ grafoAdj A ξ) (hne : x ξ ≠ 0) {ε : ℝ} (hε : 0 ≤ ε) :
    AutooperadorAproximado A ξ l ε (((‖x ξ‖⁻¹ : ℝ) : ℂ) • x) := by
  have hpos : 0 < ‖x ξ‖ := norm_pos_iff.mpr hne
  refine autooperador_exato A (A.toStarSubalgebra.smul_mem hx _) ?_ ?_ hε
  · show ‖((‖x ξ‖⁻¹ : ℝ) : ℂ) • x ξ‖ = 1
    rw [norm_smul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr hpos),
      inv_mul_cancel₀ hpos.ne']
  · have h' := adj_smul_real A h ‖x ξ‖⁻¹
    have e1 : star (((‖x ξ‖⁻¹ : ℝ) : ℂ) • x) = ((‖x ξ‖⁻¹ : ℝ) : ℂ) • star x := by
      rw [star_smul, Complex.star_def, Complex.conj_ofReal]
    rw [e1]
    show (((‖x ξ‖⁻¹ : ℝ) : ℂ) • star x ξ, (l : ℂ) • (((‖x ξ‖⁻¹ : ℝ) : ℂ) • x ξ)) ∈ grafoAdj A ξ
    rw [smul_comm]
    exact h'

/-! ## 8. Resumo -/

/-- ★★★★ TOMITA DE CADA ESTADO FIEL, SEM TEOREMA ESPECTRAL: com `E` não nulo, para todo vetor
    cíclico e separador `ξ` de uma álgebra de von Neumann `A`,
    (i) `S_ψ` é fechável; (ii) `Δ_ψ = S_ψ* S̄_ψ` é unívoco; (iii) `1 ∈ Sp(Δ_ψ)`;
    (iv) auto-operadores aproximados de razão `λ` para todo erro `ε > 0` põem `λ` no espectro;
    (v) razão `‖xξ‖/‖x*ξ‖` ilimitada põe `0` no espectro. -/
theorem o_tomita_de_cada_estado {ξ : E} (hc : Ciclico A ξ) (hs : Separador A ξ) {v : E}
    (hv : v ≠ 0) :
    (∀ ζ : E, ((0 : E), ζ) ∈ closure (grafoS A ξ) → ζ = 0) ∧
    (∀ η ζ₁ ζ₂ : E, (η, ζ₁) ∈ grafoModular A ξ → (η, ζ₂) ∈ grafoModular A ξ → ζ₁ = ζ₂) ∧
    (1 : ℂ) ∈ espectroDe A ξ ∧
    (∀ l : ℝ, (∀ ε : ℝ, 0 < ε → ∃ x, AutooperadorAproximado A ξ l ε x) →
      (l : ℂ) ∈ espectroDe A ξ) ∧
    ((∀ C : ℝ, ∃ x ∈ A, C * ‖star x ξ‖ ^ 2 < ‖x ξ‖ ^ 2) → (0 : ℂ) ∈ espectroDe A ξ) :=
  ⟨fun _ h => o_operador_de_tomita_e_fechavel A hs h,
   fun _ _ _ h₁ h₂ => o_modular_e_funcao A hc hs h₁ h₂,
   um_no_espectro A (nao_nulo A hs hv),
   fun _ h => o_criterio_dos_autooperadores A h,
   fun h => zero_no_espectro A h⟩

end TGLExt.OTomitaDeCadaEstado
