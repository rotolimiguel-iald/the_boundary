import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.Matrix.PosDef
import TGLExt.OParLigadoEOSuperoperadorDeLeitura

/-!
# O chão de Hilbert: o sinal do comutador e o fantasma

Leitura [ONTO]: «o chão do espectro é o chão de Hilbert» (`OChaoDoEspectro`). O texto «Haja Luz»
(Dia VI) diz: `[a, a†] = +1` dá espectro `{0, 1, 2, …}` e chão; `[a, a†] = −1` dá
`{−1, −2, …}` e nenhum chão, «a escolha do sinal do comutador é a escolha entre haver e não
haver». Este módulo tipa a afirmação e a corrige onde ela não vale.

Escada abstrata: `a, ad : M →ₗ[ℂ] M` com `[a, ad] = s` (`Comutador a ad s`), `N = ad ∘ a`.

* `N_desce` e `N_sobe`: `N (a x) = a (N x) − s·a x`, `N (ad x) = ad (N x) + s·ad x`.
* ★★ `a_escada_do_vacuo`: com `a Ω = 0`, `N (adⁿ Ω) = (s·n)·adⁿ Ω`.
* ★★ `a_norma_da_escada`: para toda forma `B` (sesquilinear à direita, sem pedir positividade)
  em que `ad` é o adjunto de `a`, `B(adⁿΩ, adⁿΩ) = sⁿ · n! · B(Ω, Ω)`.
* ★★★ `o_fantasma`: com `s = −1` e vácuo, a primeira excitação tem `N = −1` e
  `B(adΩ, adΩ) = −B(Ω, Ω)`: energia que desce sem fundo E norma negativa. É o «ghost» do texto.

No espaço de Hilbert (`B = ⟪·,·⟫`, positiva):

* ★★★ `o_chao_e_de_hilbert`: `⟪x, N x⟫ = ‖a x‖² ≥ 0` QUALQUER QUE SEJA o sinal do comutador.
  O chão vem da positividade do produto interno, não do sinal.
* ★★ `com_mais_um_o_vacuo_gera_os_naturais`: `s = 1`, `a Ω = 0`: `N (adⁿΩ) = n·adⁿΩ` e
  `‖adⁿΩ‖² = n!·‖Ω‖²`.
* ★★★ `os_degraus_sao_naturais`: `s = 1`, `x ≠ 0`, `N x = λ x` com `λ` real ⇒ `λ ∈ ℕ`.
* ★★★ `em_hilbert_menos_um_nao_tem_vacuo`: `s = −1` ⇒ `‖x‖ ≤ ‖a x‖`; `a x = 0` só para
  `x = 0`; e `⟪x, N x⟫ ≥ ‖x‖²` (o chão continua lá, em 1). O sinal −1 só troca quem desce.

A correção ao texto: o sinal do comutador NÃO escolhe sozinho entre haver e não haver chão.
Num espaço de Hilbert o chão existe sempre (é `X†X`); o que o sinal escolhe, havendo vácuo,
é se o espaço pode ser de Hilbert. O fantasma é a norma negativa.

Fiação: ★★ `o_chao_do_corte_e_o_mesmo`: o salto do kernel `L = saltoDe P 0 √(2·betatgl)` dá
`Lᴴ L = betatgl · (1 − reflexo P) = betatgl · K_∂`, positivo semidefinido: o `K = 1 − M` do
PsiBit tem o chão pela mesma razão que `N = a†a`.

O que NÃO está aqui: operadores não limitados com domínio (a escada é algébrica, num espaço
pré-Hilbert qualquer, que é o que o argumento usa); a soma das energias de ponto zero
(a «dívida de 10¹²⁰» do texto) não é tocada. `AFronteira` segue [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OChaoDeHilbert

open scoped InnerProductSpace ComplexConjugate

/-! ## 1. A escada algébrica -/

section Escada

variable {M : Type*} [AddCommGroup M] [Module ℂ M]

/-- O comutador `[a, ad] = s`. -/
def Comutador (a ad : M →ₗ[ℂ] M) (s : ℂ) : Prop := ∀ x, a (ad x) - ad (a x) = s • x

/-- O número `N = ad ∘ a`. -/
def numero (a ad : M →ₗ[ℂ] M) (x : M) : M := ad (a x)

theorem N_desce (a ad : M →ₗ[ℂ] M) (s : ℂ) (h : Comutador a ad s) (x : M) :
    numero a ad (a x) = a (numero a ad x) - s • a x := by
  unfold numero
  have := h (a x)
  rw [← this]
  abel

theorem N_sobe (a ad : M →ₗ[ℂ] M) (s : ℂ) (h : Comutador a ad s) (x : M) :
    numero a ad (ad x) = ad (numero a ad x) + s • ad x := by
  unfold numero
  have hx : a (ad x) = ad (a x) + s • x := by rw [← h x]; abel
  rw [hx, map_add, map_smul]

/-- ★★ A escada do vácuo: `N (adⁿ Ω) = (s·n)·adⁿ Ω`. -/
theorem a_escada_do_vacuo (a ad : M →ₗ[ℂ] M) (s : ℂ) (h : Comutador a ad s) (Ω : M)
    (hΩ : a Ω = 0) (n : ℕ) : numero a ad ((⇑ad)^[n] Ω) = (s * n) • (⇑ad)^[n] Ω := by
  induction n with
  | zero => simp [numero, hΩ]
  | succ n ih =>
    rw [Function.iterate_succ_apply', N_sobe a ad s h, ih, map_smul, ← add_smul]
    congr 1
    push_cast
    ring

/-- ★★ A norma da escada, para toda forma em que `ad` é o adjunto de `a`:
    `B(adⁿΩ, adⁿΩ) = sⁿ · n! · B(Ω, Ω)`. -/
theorem a_norma_da_escada (a ad : M →ₗ[ℂ] M) (s : ℂ) (h : Comutador a ad s)
    (B : M → M →ₗ[ℂ] ℂ) (hB : ∀ x y, B (ad x) y = B x (a y)) (Ω : M) (hΩ : a Ω = 0) (n : ℕ) :
    B ((⇑ad)^[n] Ω) ((⇑ad)^[n] Ω) = s ^ n * (n.factorial : ℂ) * B Ω Ω := by
  induction n with
  | zero => simp
  | succ n ih =>
    have hy : a (ad ((⇑ad)^[n] Ω)) = numero a ad ((⇑ad)^[n] Ω) + s • (⇑ad)^[n] Ω := by
      unfold numero; rw [← h ((⇑ad)^[n] Ω)]; abel
    rw [Function.iterate_succ_apply', hB, hy, map_add, map_smul, a_escada_do_vacuo a ad s h Ω hΩ n,
      map_smul, ih, smul_eq_mul, smul_eq_mul, Nat.factorial_succ]
    push_cast
    ring

/-- ★★★ O FANTASMA: com `[a, ad] = −1` e um vácuo, a primeira excitação tem `N = −1` e
    a forma lhe dá o negativo da norma do vácuo. -/
theorem o_fantasma (a ad : M →ₗ[ℂ] M) (h : Comutador a ad (-1))
    (B : M → M →ₗ[ℂ] ℂ) (hB : ∀ x y, B (ad x) y = B x (a y)) (Ω : M) (hΩ : a Ω = 0) :
    numero a ad (ad Ω) = (-1 : ℂ) • ad Ω ∧ B (ad Ω) (ad Ω) = - B Ω Ω := by
  constructor
  · have := a_escada_do_vacuo a ad (-1) h Ω hΩ 1
    simpa using this
  · have := a_norma_da_escada a ad (-1) h B hB Ω hΩ 1
    simpa using this

/-- Com `+1` a primeira excitação tem `N = 1` e a mesma norma do vácuo. -/
theorem com_mais_um_a_primeira_excitacao (a ad : M →ₗ[ℂ] M) (h : Comutador a ad 1)
    (B : M → M →ₗ[ℂ] ℂ) (hB : ∀ x y, B (ad x) y = B x (a y)) (Ω : M) (hΩ : a Ω = 0) :
    numero a ad (ad Ω) = ad Ω ∧ B (ad Ω) (ad Ω) = B Ω Ω := by
  constructor
  · have := a_escada_do_vacuo a ad 1 h Ω hΩ 1
    simpa using this
  · have := a_norma_da_escada a ad 1 h B hB Ω hΩ 1
    simpa using this

end Escada

/-! ## 2. No espaço de Hilbert o chão é da positividade -/

section Hilbert

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]

/-- `ad` é o adjunto formal de `a`. -/
def SaoAdjuntos (a ad : E →ₗ[ℂ] E) : Prop := ∀ x y, ⟪ad x, y⟫_ℂ = ⟪x, a y⟫_ℂ

/-- O produto interno como forma linear à direita. -/
noncomputable def formaInterna (x : E) : E →ₗ[ℂ] ℂ := innerₛₗ ℂ x

@[simp] theorem formaInterna_apply (x y : E) : formaInterna x y = ⟪x, y⟫_ℂ := by
  simp [formaInterna]

/-- ★★★ O CHÃO É DE HILBERT: `⟪x, N x⟫ = ‖a x‖²`, qualquer que seja o comutador. -/
theorem o_chao_e_de_hilbert (a ad : E →ₗ[ℂ] E) (h : SaoAdjuntos a ad) (x : E) :
    ⟪x, numero a ad x⟫_ℂ = ((‖a x‖ ^ 2 : ℝ) : ℂ) := by
  unfold numero
  rw [← inner_conj_symm, h, inner_self_eq_norm_sq_to_K]
  simp

theorem o_chao_e_nao_negativo (a ad : E →ₗ[ℂ] E) (h : SaoAdjuntos a ad) (x : E) :
    0 ≤ RCLike.re ⟪x, numero a ad x⟫_ℂ := by
  rw [o_chao_e_de_hilbert a ad h x]
  simp only [RCLike.re_to_complex, Complex.ofReal_re]
  positivity

/-- ★★ Com `+1` o vácuo gera os naturais: `N (adⁿΩ) = n·adⁿΩ` e `‖adⁿΩ‖² = n!·‖Ω‖²`. -/
theorem com_mais_um_o_vacuo_gera_os_naturais (a ad : E →ₗ[ℂ] E) (h : Comutador a ad 1)
    (hadj : SaoAdjuntos a ad) (Ω : E) (hΩ : a Ω = 0) (n : ℕ) :
    numero a ad ((⇑ad)^[n] Ω) = (n : ℂ) • (⇑ad)^[n] Ω ∧
      ‖(⇑ad)^[n] Ω‖ ^ 2 = (n.factorial : ℝ) * ‖Ω‖ ^ 2 := by
  constructor
  · simpa using a_escada_do_vacuo a ad 1 h Ω hΩ n
  · have hB := a_norma_da_escada a ad 1 h formaInterna
      (fun x y => by simpa using hadj x y) Ω hΩ n
    simp only [formaInterna_apply, one_pow, one_mul, inner_self_eq_norm_sq_to_K] at hB
    apply Complex.ofReal_injective
    push_cast at hB ⊢
    linear_combination hB

/-- ★★★ Em Hilbert, `−1` não tem vácuo: `‖x‖ ≤ ‖a x‖`, logo `a x = 0` só para `x = 0`, e o
    chão de `N` fica em `1`. -/
theorem em_hilbert_menos_um_nao_tem_vacuo (a ad : E →ₗ[ℂ] E) (h : Comutador a ad (-1))
    (hadj : SaoAdjuntos a ad) (x : E) :
    ‖ad x‖ ^ 2 = ‖a x‖ ^ 2 - ‖x‖ ^ 2 ∧ ‖x‖ ≤ ‖a x‖ ∧ (a x = 0 → x = 0) := by
  have key : ‖ad x‖ ^ 2 = ‖a x‖ ^ 2 - ‖x‖ ^ 2 := by
    have h1 : ⟪ad x, ad x⟫_ℂ = ⟪x, a (ad x)⟫_ℂ := hadj x (ad x)
    have h2 : a (ad x) = ad (a x) - x := by
      have := h x
      rw [neg_one_smul, sub_eq_iff_eq_add] at this
      rw [this]; abel
    rw [h2, inner_sub_right] at h1
    have h3 : ⟪x, ad (a x)⟫_ℂ = ((‖a x‖ ^ 2 : ℝ) : ℂ) := o_chao_e_de_hilbert a ad hadj x
    rw [h3, inner_self_eq_norm_sq_to_K, inner_self_eq_norm_sq_to_K] at h1
    apply Complex.ofReal_injective
    push_cast at h1 ⊢
    linear_combination h1
  have hle : ‖x‖ ≤ ‖a x‖ := by
    have : 0 ≤ ‖a x‖ ^ 2 - ‖x‖ ^ 2 := by rw [← key]; positivity
    nlinarith [norm_nonneg x, norm_nonneg (a x)]
  refine ⟨key, hle, fun hz => ?_⟩
  rw [hz, norm_zero] at hle
  exact norm_le_zero_iff.mp hle

/-- ★★★ Os degraus são naturais: com `[a, ad] = 1`, todo autovalor real de `N` (com autovetor
    não nulo) é um número natural. -/
theorem os_degraus_sao_naturais (a ad : E →ₗ[ℂ] E) (h : Comutador a ad 1)
    (hadj : SaoAdjuntos a ad) (x : E) (hx : x ≠ 0) (lam : ℝ)
    (hN : numero a ad x = (lam : ℂ) • x) : ∃ n : ℕ, lam = n := by
  -- descendo: aᵏ x tem autovalor lam − k e norma² = ∏_{j<k} (lam − j) · ‖x‖²
  have desce : ∀ k : ℕ, numero a ad ((⇑a)^[k] x) = ((lam - k : ℝ) : ℂ) • (⇑a)^[k] x ∧
      ‖(⇑a)^[k] x‖ ^ 2 = (∏ j ∈ Finset.range k, (lam - j)) * ‖x‖ ^ 2 := by
    intro k
    induction k with
    | zero => simpa using hN
    | succ k ih =>
      obtain ⟨hNk, hnk⟩ := ih
      constructor
      · rw [Function.iterate_succ_apply', N_desce a ad 1 h, hNk, map_smul]
        push_cast
        module
      · rw [Function.iterate_succ_apply', Finset.prod_range_succ]
        have hc := o_chao_e_de_hilbert a ad hadj ((⇑a)^[k] x)
        rw [hNk, inner_smul_right, inner_self_eq_norm_sq_to_K] at hc
        have hr : ‖a ((⇑a)^[k] x)‖ ^ 2 = (lam - k) * ‖(⇑a)^[k] x‖ ^ 2 := by
          apply Complex.ofReal_injective
          push_cast at hc ⊢
          linear_combination (-1 : ℂ) * hc
        rw [hr, hnk]
        ring
  have hx2 : 0 < ‖x‖ ^ 2 := by
    have := norm_pos_iff.mpr hx
    positivity
  have hl0 : 0 ≤ lam := by
    have h1 := (desce 1).2
    simp only [Finset.range_one, Finset.prod_singleton, Nat.cast_zero, sub_zero] at h1
    have h0 : 0 ≤ lam * ‖x‖ ^ 2 := by rw [← h1]; positivity
    by_contra hneg
    rw [not_le] at hneg
    have := mul_neg_of_neg_of_pos hneg hx2
    linarith
  by_contra hnat
  simp only [not_exists] at hnat
  have hn_le : (⌊lam⌋₊ : ℝ) ≤ lam := Nat.floor_le hl0
  have hn_lt : (⌊lam⌋₊ : ℝ) < lam := lt_of_le_of_ne hn_le (fun he => hnat ⌊lam⌋₊ he.symm)
  have hlt : lam < ⌊lam⌋₊ + 1 := Nat.lt_floor_add_one lam
  have hpos : 0 < ∏ j ∈ Finset.range (⌊lam⌋₊ + 1), (lam - j) := by
    apply Finset.prod_pos
    intro j hj
    have : (j : ℝ) ≤ ⌊lam⌋₊ := by exact_mod_cast Nat.lt_succ_iff.mp (Finset.mem_range.mp hj)
    linarith
  have hneg : ∏ j ∈ Finset.range (⌊lam⌋₊ + 2), (lam - j) < 0 := by
    rw [Finset.prod_range_succ]
    apply mul_neg_of_pos_of_neg hpos
    push_cast
    linarith
  have h2 := (desce (⌊lam⌋₊ + 2)).2
  have h3 : 0 ≤ (∏ j ∈ Finset.range (⌊lam⌋₊ + 2), (lam - j)) * ‖x‖ ^ 2 := by
    rw [← h2]; positivity
  have h4 := mul_neg_of_neg_of_pos hneg hx2
  linarith

end Hilbert

/-! ## 3. Fiação: o chão do corte é o mesmo -/

section Corte

open Matrix TGLExt.OGravitonEAImagemDaLeitura TGLExt.OParLigadoEOSuperoperadorDeLeitura
open scoped ComplexOrder

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- ★★ O CHÃO DO CORTE É O MESMO: o salto do kernel dá `Lᴴ L = betatgl · (1 − reflexo P)`
    (`= betatgl · K_∂`), e `Lᴴ L` é positivo semidefinido. -/
theorem o_chao_do_corte_e_o_mesmo (P : Matrix ι ι ℂ) (hP : P * P = P) (hH : Pᴴ = P)
    (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    (saltoDe P 0 (Real.sqrt (2 * betatgl)))ᴴ * saltoDe P 0 (Real.sqrt (2 * betatgl))
        = (betatgl : ℂ) • (1 - reflexo P) ∧
      ((saltoDe P 0 (Real.sqrt (2 * betatgl)))ᴴ *
        saltoDe P 0 (Real.sqrt (2 * betatgl))).PosSemidef := by
  refine ⟨?_, Matrix.posSemidef_conjTranspose_mul_self _⟩
  rw [o_salto_e_autoadjunto P hH, ← K_e_um_menos_o_reflexo]
  have hs : ((Real.sqrt (2 * betatgl) : ℝ) : ℂ) * ((Real.sqrt (2 * betatgl) : ℝ) : ℂ)
      = 2 * (betatgl : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt (by linarith)]
    simp
  have hQ : (1 - P) * (1 - P) = 1 - P := by
    simp only [Matrix.sub_mul, Matrix.mul_sub, Matrix.one_mul, Matrix.mul_one, hP]; abel
  unfold saltoDe
  simp only [Complex.ofReal_zero, zero_smul, zero_add, Matrix.smul_mul, Matrix.mul_smul, hQ,
    smul_smul, hs]
  module

end Corte

end TGLExt.OChaoDeHilbert
