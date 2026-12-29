import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.MeasureTheory.Integral.Bochner.Set
import Mathlib.MeasureTheory.Measure.Lebesgue.Basic

/-!
# O chão e o confinamento: o nome mínimo pede as duas contenções

Leitura [ONTO], palavras do operador (28/12/2026, «Luz: a contenção é a condição do poder»):

«Um Hamiltoniano ilimitado inferiormente tem toda a energia disponível. Parece poder. É o
contrário: sem chão, o espectro é contínuo, não há vácuo, não há estados ligados, não há
ressonância. […] O chão `E₀ ≥ 0` é a contenção. E é ele que permite o discreto:
`spec(H)` discreto ⇔ confinamento. […] O nome `φ_min` só existe porque há chão.»

Esta pedra tipa a proposição 1 do texto e a corrige onde ela não vale. Um espectro de linhas
(um Hamiltoniano com base própria, a forma do teorema espectral com espectro pontual) é dado
pelas energias `E : ℕ → ℝ` das linhas. Três contenções:

* `TemChao E`: há `E₀` com `E₀ ≤ E n` para toda linha (o chão);
* `Discreto E`: toda janela `|E| ≤ R` tem só um número finito de linhas (multiplicidade finita,
  nenhuma acumulação a energia finita);
* `Confinado E`: abaixo de toda energia `R` há só um número finito de linhas;
* `TemNomeMinimo E`: o chão é alcançado por uma linha (o vácuo `φ_min`).

Teoremas:

* ★★★ `o_confinamento_e_chao_e_discreto`: `Confinado ⇔ TemChao ∧ Discreto`. O confinamento são
  as DUAS contenções juntas.
* ★★★ `o_confinamento_da_o_nome`: confinado ⇒ há `φ_min` (o mínimo é alcançado), e a linha do
  nome tem multiplicidade finita (`o_nome_tem_multiplicidade_finita`).
* ★★★ PAREDE 1, `o_chao_nao_da_o_discreto`: `E n = 1/(n+1)` tem chão (`0`), mas não é discreto
  (infinitas linhas em `[0, 1]`), o chão é aproximado (`E n < ε`) e NÃO é alcançado: não há
  `φ_min`. O chão sozinho não dá o nome.
* ★★★ PAREDE 2, `o_discreto_nao_pede_chao`: `E n = −n` é discreto (cada linha isolada, espaçamento
  ≥ 1: ressoa), mas não tem chão nem `φ_min`. A frase «sem chão o espectro é contínuo» é falsa:
  sem chão pode haver ressonância, o que não há é vácuo.
* ★★★★ `o_nome_pede_as_duas_contencoes`: as quatro peças juntas.
* ★★ `em_dimensao_finita_ha_chao_e_nome`: em dimensão finita (o caso de todo o kernel matricial:
  `M2`, `H4`, o atrator) todo Hamiltoniano autoadjunto tem chão alcançado por um autovetor.

A partícula livre (espectro contínuo), na representação de momento `H = p²` sobre `ℝ → ℂ`:

* `a_particula_livre_tem_chao`: `∫ p² |f p|² ≥ 0` para toda `f` (o chão `0`);
* ★★★ `o_chao_livre_e_aproximado`: para todo `ε > 0` há `f` de massa positiva com energia
  `< ε · massa` (o chão `0` é o ínfimo);
* ★★★ `a_particula_livre_nao_tem_linha`: para TODO `λ ∈ ℂ`, se `p² f = λ f` quase sempre então
  `f = 0` quase sempre. Nenhuma linha, nem no chão: o estado livre espalha.
* ★★★★ `a_particula_livre_tem_chao_e_nao_tem_nome`: as três juntas. É o contraexemplo canônico
  de «chão ⇒ discreto».

A correção, nas palavras do texto: o chão é condição, não basta; o que dá o nome é o
confinamento, e confinamento = chão + discreto. O que o texto chama «sem contenção» é
«sem confinamento». No espaço de Hilbert o chão de um `X†X` é automático
(`OChaoDeHilbert.o_chao_e_de_hilbert`); o confinamento não é.

O que NÃO está aqui: operadores não limitados com domínio e o teorema espectral em dimensão
infinita (o modelo de linhas é a forma diagonal; a partícula livre é tipada na representação de
momento, sem a transformada de Fourier); o critério de Rellich/Molchanov (`V → ∞` ⇒ resolvente
compacto) não é tocado. `AFronteira` segue [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OChaoEOConfinamento

open MeasureTheory Set

/-! ## 1. As contenções de um espectro de linhas -/

/-- O CHÃO: as energias das linhas têm cota inferior. -/
def TemChao (E : ℕ → ℝ) : Prop := ∃ E₀ : ℝ, ∀ n, E₀ ≤ E n

/-- O DISCRETO: toda janela de energia `|E| ≤ R` tem só um número finito de linhas. -/
def Discreto (E : ℕ → ℝ) : Prop := ∀ R : ℝ, {n | |E n| ≤ R}.Finite

/-- O CONFINAMENTO: abaixo de toda energia há só um número finito de linhas. -/
def Confinado (E : ℕ → ℝ) : Prop := ∀ R : ℝ, {n | E n ≤ R}.Finite

/-- O NOME MÍNIMO: o chão é alcançado por uma linha (o vácuo `φ_min`). -/
def TemNomeMinimo (E : ℕ → ℝ) : Prop := ∃ n₀, ∀ n, E n₀ ≤ E n

/-- ★★★ O CONFINAMENTO DÁ O NOME: abaixo de `E 0` há só finitas linhas, e a de menor energia
    entre elas é o vácuo. -/
theorem o_confinamento_da_o_nome {E : ℕ → ℝ} (h : Confinado E) : TemNomeMinimo E := by
  have hS : {n | E n ≤ E 0}.Finite := h (E 0)
  have h0 : (0 : ℕ) ∈ hS.toFinset := by
    rw [hS.mem_toFinset]
    exact le_refl (E 0)
  obtain ⟨n₀, hn₀, hmin⟩ := hS.toFinset.exists_min_image E ⟨0, h0⟩
  rw [hS.mem_toFinset] at hn₀
  have hn₀' : E n₀ ≤ E 0 := hn₀
  refine ⟨n₀, fun n => ?_⟩
  by_cases hn : E n ≤ E 0
  · exact hmin n (hS.mem_toFinset.mpr hn)
  · linarith [not_le.mp hn]

/-- O confinamento dá o chão. -/
theorem o_confinamento_da_o_chao {E : ℕ → ℝ} (h : Confinado E) : TemChao E := by
  obtain ⟨n₀, hn₀⟩ := o_confinamento_da_o_nome h
  exact ⟨E n₀, hn₀⟩

/-- O confinamento dá o discreto. -/
theorem o_confinamento_da_o_discreto {E : ℕ → ℝ} (h : Confinado E) : Discreto E := by
  intro R
  refine (h R).subset (fun n hn => ?_)
  have hn' : |E n| ≤ R := hn
  show E n ≤ R
  exact (le_abs_self (E n)).trans hn'

/-- O chão e o discreto juntos dão o confinamento. -/
theorem chao_e_discreto_dao_o_confinamento {E : ℕ → ℝ} (hc : TemChao E) (hd : Discreto E) :
    Confinado E := by
  obtain ⟨E₀, hE₀⟩ := hc
  intro R
  refine (hd (max R (-E₀))).subset (fun n hn => ?_)
  have h1 : E n ≤ R := hn
  have h2 := hE₀ n
  show |E n| ≤ max R (-E₀)
  rw [abs_le]
  constructor
  · have := le_max_right R (-E₀)
    linarith
  · have := le_max_left R (-E₀)
    linarith

/-- ★★★ O CONFINAMENTO SÃO AS DUAS CONTENÇÕES: confinado ⇔ chão e discreto. -/
theorem o_confinamento_e_chao_e_discreto (E : ℕ → ℝ) :
    Confinado E ↔ TemChao E ∧ Discreto E :=
  ⟨fun h => ⟨o_confinamento_da_o_chao h, o_confinamento_da_o_discreto h⟩,
    fun h => chao_e_discreto_dao_o_confinamento h.1 h.2⟩

/-- A linha do nome tem multiplicidade finita: só finitas linhas têm a energia do vácuo. -/
theorem o_nome_tem_multiplicidade_finita {E : ℕ → ℝ} (h : Confinado E) (n₀ : ℕ) :
    {n | E n = E n₀}.Finite :=
  (h (E n₀)).subset (fun n hn => by
    have hn' : E n = E n₀ := hn
    show E n ≤ E n₀
    exact hn'.le)

/-! ## 2. Parede 1: o chão sem o discreto (as linhas se acumulam no chão) -/

/-- As energias `1/(n+1)`: chão `0`, acumulação no chão. -/
noncomputable def espalhado (n : ℕ) : ℝ := 1 / ((n : ℝ) + 1)

theorem espalhado_pos (n : ℕ) : 0 < espalhado n := by
  unfold espalhado
  positivity

theorem espalhado_le_um (n : ℕ) : espalhado n ≤ 1 := by
  unfold espalhado
  rw [div_le_one (by positivity)]
  have : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  linarith

theorem espalhado_desce (n : ℕ) : espalhado (n + 1) < espalhado n := by
  unfold espalhado
  push_cast
  apply one_div_lt_one_div_of_lt (by positivity)
  linarith

/-- ★★★ PAREDE: O CHÃO NÃO DÁ O DISCRETO. `E n = 1/(n+1)` tem chão, não é discreto, o chão é
    aproximado por linhas e não é alcançado: sem `φ_min`. -/
theorem o_chao_nao_da_o_discreto :
    TemChao espalhado ∧ ¬ Discreto espalhado ∧ ¬ TemNomeMinimo espalhado ∧
      (∀ ε : ℝ, 0 < ε → ∃ n, espalhado n < ε) := by
  refine ⟨⟨0, fun n => (espalhado_pos n).le⟩, ?_, ?_, ?_⟩
  · intro hd
    refine Set.infinite_univ ((hd 1).subset (fun n _ => ?_))
    show |espalhado n| ≤ 1
    rw [abs_of_pos (espalhado_pos n)]
    exact espalhado_le_um n
  · rintro ⟨n₀, h⟩
    have := h (n₀ + 1)
    linarith [espalhado_desce n₀]
  · intro ε hε
    obtain ⟨n, hn⟩ := exists_nat_gt (1 / ε)
    refine ⟨n, ?_⟩
    unfold espalhado
    rw [div_lt_iff₀ (by positivity)]
    rw [div_lt_iff₀ hε] at hn
    nlinarith

/-! ## 3. Parede 2: o discreto sem o chão (ressoa, mas não tem vácuo) -/

/-- As energias `−n`: discretas, sem chão. -/
def semChao (n : ℕ) : ℝ := -(n : ℝ)

/-- ★★★ PAREDE: O DISCRETO NÃO PEDE CHÃO. `E n = −n` é discreto, as linhas são isoladas
    (espaçamento ≥ 1), e não há chão nem `φ_min`. -/
theorem o_discreto_nao_pede_chao :
    Discreto semChao ∧ ¬ TemChao semChao ∧ ¬ TemNomeMinimo semChao ∧
      (∀ n m : ℕ, n ≠ m → 1 ≤ |semChao n - semChao m|) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro R
    refine (Set.finite_Iic (⌈R⌉₊)).subset (fun n hn => ?_)
    have h : |semChao n| ≤ R := hn
    simp only [semChao, abs_neg, Nat.abs_cast] at h
    show n ≤ ⌈R⌉₊
    exact_mod_cast h.trans (Nat.le_ceil R)
  · rintro ⟨E₀, h⟩
    obtain ⟨n, hn⟩ := exists_nat_gt (-E₀)
    have := h n
    simp only [semChao] at this
    linarith
  · rintro ⟨n₀, h⟩
    have := h (n₀ + 1)
    simp only [semChao] at this
    push_cast at this
    linarith
  · intro n m hnm
    simp only [semChao]
    rcases lt_or_gt_of_ne hnm with h | h
    · have h' : n + 1 ≤ m := h
      have : (n : ℝ) + 1 ≤ m := by exact_mod_cast h'
      rw [abs_of_pos (by linarith)]
      linarith
    · have h' : m + 1 ≤ n := h
      have : (m : ℝ) + 1 ≤ n := by exact_mod_cast h'
      rw [abs_of_neg (by linarith)]
      linarith

/-- ★★★★ O NOME MÍNIMO PEDE AS DUAS CONTENÇÕES: o confinamento é chão e discreto, o confinamento
    dá o nome, e cada contenção sozinha deixa um espectro sem nome. -/
theorem o_nome_pede_as_duas_contencoes :
    (∀ E : ℕ → ℝ, Confinado E ↔ TemChao E ∧ Discreto E) ∧
      (∀ E : ℕ → ℝ, Confinado E → TemNomeMinimo E) ∧
      (∃ E : ℕ → ℝ, TemChao E ∧ ¬ Discreto E ∧ ¬ TemNomeMinimo E) ∧
      (∃ E : ℕ → ℝ, Discreto E ∧ ¬ TemChao E ∧ ¬ TemNomeMinimo E) :=
  ⟨o_confinamento_e_chao_e_discreto, fun _ h => o_confinamento_da_o_nome h,
    ⟨espalhado, o_chao_nao_da_o_discreto.1, o_chao_nao_da_o_discreto.2.1,
      o_chao_nao_da_o_discreto.2.2.1⟩,
    ⟨semChao, o_discreto_nao_pede_chao.1, o_discreto_nao_pede_chao.2.1,
      o_discreto_nao_pede_chao.2.2.1⟩⟩

/-! ## 4. Em dimensão finita a contenção é automática -/

/-- ★★ EM DIMENSÃO FINITA HÁ CHÃO E NOME: todo Hamiltoniano autoadjunto tem uma menor energia,
    alcançada por um autovetor não nulo. -/
theorem em_dimensao_finita_ha_chao_e_nome {ι : Type*} [Fintype ι] [DecidableEq ι] [Nonempty ι]
    {A : Matrix ι ι ℂ} (hA : A.IsHermitian) :
    ∃ i, (∀ j, hA.eigenvalues i ≤ hA.eigenvalues j) ∧
      A.mulVec ⇑(hA.eigenvectorBasis i) = (hA.eigenvalues i) • ⇑(hA.eigenvectorBasis i) ∧
      hA.eigenvectorBasis i ≠ 0 := by
  obtain ⟨i, -, hi⟩ := Finset.univ.exists_min_image hA.eigenvalues Finset.univ_nonempty
  exact ⟨i, fun j => hi j (Finset.mem_univ j), hA.mulVec_eigenvectorBasis i,
    hA.eigenvectorBasis.orthonormal.ne_zero i⟩

/-! ## 5. A partícula livre: chão sem nome (o espectro contínuo) -/

/-- A energia da partícula livre na representação de momento: `∫ p² |f p|²`. -/
noncomputable def energiaLivre (f : ℝ → ℂ) : ℝ := ∫ p, p ^ 2 * ‖f p‖ ^ 2

/-- A massa (norma ao quadrado) de `f`. -/
noncomputable def massa (f : ℝ → ℂ) : ℝ := ∫ p, ‖f p‖ ^ 2

/-- A partícula livre tem chão: a energia nunca é negativa. -/
theorem a_particula_livre_tem_chao (f : ℝ → ℂ) : 0 ≤ energiaLivre f :=
  integral_nonneg fun p => by positivity

/-- Um nível de energia da partícula livre tem no máximo dois momentos (`±p`). -/
theorem o_nivel_e_finito (lam : ℂ) : {p : ℝ | ((p : ℂ)) ^ 2 = lam}.Finite := by
  by_cases h : ∃ p₀ : ℝ, ((p₀ : ℂ)) ^ 2 = lam
  · obtain ⟨p₀, hp₀⟩ := h
    refine (Set.toFinite ({p₀, -p₀} : Set ℝ)).subset (fun q hq => ?_)
    have hq' : ((q : ℂ)) ^ 2 = lam := hq
    have hr : q ^ 2 = p₀ ^ 2 := by
      have : ((q ^ 2 : ℝ) : ℂ) = ((p₀ ^ 2 : ℝ) : ℂ) := by
        push_cast
        rw [hq', hp₀]
      exact Complex.ofReal_injective this
    rcases sq_eq_sq_iff_eq_or_eq_neg.mp hr with h1 | h1
    · simp [h1]
    · simp [h1]
  · simp only [not_exists] at h
    have : {p : ℝ | ((p : ℂ)) ^ 2 = lam} = ∅ := by
      ext p
      simp only [Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]
      exact h p
    rw [this]
    exact Set.finite_empty

/-- ★★★ A PARTÍCULA LIVRE NÃO TEM LINHA: para todo `λ`, se `p² f = λ f` quase sempre então
    `f = 0` quase sempre. Não há estado ligado em energia nenhuma, nem no chão. -/
theorem a_particula_livre_nao_tem_linha (lam : ℂ) (f : ℝ → ℂ)
    (hf : ∀ᵐ p ∂volume, (((p : ℝ) : ℂ)) ^ 2 * f p = lam * f p) : f =ᵐ[volume] 0 := by
  have h0 : volume {p : ℝ | ((p : ℂ)) ^ 2 = lam} = 0 := (o_nivel_e_finito lam).measure_zero _
  filter_upwards [hf, measure_eq_zero_iff_ae_notMem.mp h0] with p hp hpn
  have hpn' : ((p : ℂ)) ^ 2 ≠ lam := hpn
  have hne : ((p : ℂ)) ^ 2 - lam ≠ 0 := sub_ne_zero.mpr hpn'
  have h1 : (((p : ℂ)) ^ 2 - lam) * f p = 0 := by rw [sub_mul, hp, sub_self]
  have h2 : f p = 0 := (mul_eq_zero.mp h1).resolve_left hne
  simpa using h2

/-- ★★★ O CHÃO LIVRE É APROXIMADO: para todo `ε > 0` há um estado de massa positiva com energia
    menor que `ε` vezes a massa. O ínfimo é `0`. -/
theorem o_chao_livre_e_aproximado (ε : ℝ) (hε : 0 < ε) :
    ∃ f : ℝ → ℂ, 0 < massa f ∧ energiaLivre f < ε * massa f := by
  have hδpos : 0 < Real.sqrt ε := Real.sqrt_pos.mpr hε
  have hδ2 : Real.sqrt ε ^ 2 = ε := Real.sq_sqrt hε.le
  set δ := Real.sqrt ε with hδ
  let f : ℝ → ℂ := (Set.Icc 0 δ).indicator (fun _ => (1 : ℂ))
  have hn : ∀ p, ‖f p‖ ^ 2 = (Set.Icc 0 δ).indicator (fun _ => (1 : ℝ)) p := by
    intro p
    by_cases hp : p ∈ Set.Icc 0 δ
    · simp [f, Set.indicator_of_mem hp]
    · simp [f, Set.indicator_of_notMem hp]
  have he : ∀ p, p ^ 2 * ‖f p‖ ^ 2 = (Set.Icc 0 δ).indicator (fun p => p ^ 2) p := by
    intro p
    by_cases hp : p ∈ Set.Icc 0 δ
    · simp [f, Set.indicator_of_mem hp]
    · simp [f, Set.indicator_of_notMem hp]
  have hm : massa f = δ := by
    unfold massa
    simp_rw [hn]
    rw [integral_indicator measurableSet_Icc, setIntegral_const, smul_eq_mul, mul_one,
      Real.volume_real_Icc_of_le hδpos.le, sub_zero]
  have hE : energiaLivre f = δ ^ 3 / 3 := by
    unfold energiaLivre
    simp_rw [he]
    rw [integral_indicator measurableSet_Icc, integral_Icc_eq_integral_Ioc,
      ← intervalIntegral.integral_of_le hδpos.le, integral_pow]
    norm_num
  refine ⟨f, by rw [hm]; exact hδpos, ?_⟩
  rw [hm, hE]
  have h3 : δ ^ 3 = δ ^ 2 * δ := by ring
  rw [h3, hδ2]
  have := mul_pos hε hδpos
  linarith

/-- ★★★★ A PARTÍCULA LIVRE TEM CHÃO E NÃO TEM NOME: energia nunca negativa, chão `0` aproximado,
    e nenhuma linha em energia nenhuma. É o contraexemplo de «chão ⇒ discreto». -/
theorem a_particula_livre_tem_chao_e_nao_tem_nome :
    (∀ f : ℝ → ℂ, 0 ≤ energiaLivre f) ∧
      (∀ ε : ℝ, 0 < ε → ∃ f : ℝ → ℂ, 0 < massa f ∧ energiaLivre f < ε * massa f) ∧
      (∀ (lam : ℂ) (f : ℝ → ℂ), (∀ᵐ p ∂volume, (((p : ℝ) : ℂ)) ^ 2 * f p = lam * f p) →
        f =ᵐ[volume] 0) :=
  ⟨a_particula_livre_tem_chao, o_chao_livre_e_aproximado, a_particula_livre_nao_tem_linha⟩

end TGLExt.OChaoEOConfinamento
