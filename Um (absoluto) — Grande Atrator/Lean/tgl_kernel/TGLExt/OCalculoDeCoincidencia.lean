import Mathlib

set_option autoImplicit false

/-!
# O cálculo de coincidência

Uma sopa de `n` letras tiradas ao acaso de um alfabeto de `a` letras forma uma oração dada com
chance `1 / aⁿ`, que tende a zero com o comprimento. Em testes independentes, com janelas de acaso
`w i ∈ [0, 1]` (a chance de o acaso passar no teste `i`), a chance de o acaso passar em todos é o
produto `∏ w i`: não sobe com um teste a mais, cai de fato se a janela é menor que um, fica abaixo
de `cᵏ` se toda janela fica abaixo de `c`, e tende a zero com o número de testes se `c < 1`. Um teste
ajustado ao dado tem janela um e não muda o produto: `k` parâmetros livres dão `k` testes de graça.

**Parede, em teorema.** `a_chance_do_acaso_nao_fixa_a_verdade`: para toda chance do acaso `p > 0` e
todo `t ∈ (0, 1)` há uma probabilidade prévia `π ∈ (0, 1)` com `π / (π + (1 − π)·p) = t`. O produto
das janelas mede a chance do acaso; não fixa a probabilidade de uma teoria ser verdadeira.

As janelas são entrada [INPUT], declaradas antes de cada teste; o módulo não traz número nem dado.
-/

namespace TGLExt.OCalculoDeCoincidencia

open Finset Filter Topology

/-- As sopas de `n` letras num alfabeto de `a` letras são `aⁿ`. -/
theorem as_sopas_sao_a_elevado_a_n (a n : ℕ) : Fintype.card (Fin n → Fin a) = a ^ n := by
  simp

/-- A fração das sopas que formam uma oração dada é `1 / aⁿ`. -/
theorem a_chance_da_oracao (a n : ℕ) (f : Fin n → Fin a) :
    ((Finset.univ.filter fun g : Fin n → Fin a => g = f).card : ℝ)
        / (Fintype.card (Fin n → Fin a) : ℝ) = 1 / (a : ℝ) ^ n := by
  simp [Finset.filter_eq']

/-- Com ao menos duas letras no alfabeto, a chance da oração tende a zero com o comprimento. -/
theorem a_sopa_nao_forma_oracao (a : ℕ) (ha : 2 ≤ a) :
    Tendsto (fun n : ℕ => 1 / (a : ℝ) ^ n) atTop (𝓝 0) := by
  have ha' : (2 : ℝ) ≤ a := by exact_mod_cast ha
  have h : Tendsto (fun n : ℕ => ((1 : ℝ) / a) ^ n) atTop (𝓝 0) := by
    apply tendsto_pow_atTop_nhds_zero_of_lt_one
    · have : (0 : ℝ) < a := by linarith
      positivity
    · rw [div_lt_one (by linarith)]
      linarith
  simpa [one_div, inv_pow] using h

variable {ι : Type*}

/-- A chance de o acaso passar em todos os testes de `s`: o produto das janelas. -/
def chanceDoAcaso (s : Finset ι) (w : ι → ℝ) : ℝ := ∏ i ∈ s, w i

theorem chance_nonneg (s : Finset ι) (w : ι → ℝ) (h0 : ∀ i ∈ s, 0 ≤ w i) :
    0 ≤ chanceDoAcaso s w :=
  Finset.prod_nonneg h0

theorem chance_le_um (s : Finset ι) (w : ι → ℝ) (h0 : ∀ i ∈ s, 0 ≤ w i)
    (h1 : ∀ i ∈ s, w i ≤ 1) : chanceDoAcaso s w ≤ 1 :=
  Finset.prod_le_one h0 h1

/-- Um teste a mais não sobe a chance do acaso. -/
theorem um_teste_a_mais_nao_sobe [DecidableEq ι] {s : Finset ι} {w : ι → ℝ} {j : ι}
    (hj : j ∉ s) (h1 : w j ≤ 1) (hs : ∀ i ∈ s, 0 ≤ w i) :
    chanceDoAcaso (insert j s) w ≤ chanceDoAcaso s w := by
  unfold chanceDoAcaso
  rw [Finset.prod_insert hj]
  exact mul_le_of_le_one_left (Finset.prod_nonneg hs) h1

/-- Um teste de janela menor que um abaixa de fato a chance do acaso. -/
theorem um_teste_com_janela_abaixa [DecidableEq ι] {s : Finset ι} {w : ι → ℝ} {j : ι}
    (hj : j ∉ s) (h1 : w j < 1) (hpos : 0 < chanceDoAcaso s w) :
    chanceDoAcaso (insert j s) w < chanceDoAcaso s w := by
  unfold chanceDoAcaso at *
  rw [Finset.prod_insert hj]
  exact mul_lt_of_lt_one_left hpos h1

/-- Com toda janela abaixo de `c`, a chance do acaso fica abaixo de `c` elevado ao número de testes. -/
theorem a_chance_cai_com_o_numero_de_testes (s : Finset ι) (w : ι → ℝ) (c : ℝ)
    (h0 : ∀ i ∈ s, 0 ≤ w i) (hc : ∀ i ∈ s, w i ≤ c) :
    chanceDoAcaso s w ≤ c ^ s.card := by
  unfold chanceDoAcaso
  calc ∏ i ∈ s, w i ≤ ∏ _i ∈ s, c := Finset.prod_le_prod h0 hc
    _ = c ^ s.card := by simp

/-- Com toda janela abaixo de `c < 1`, a chance do acaso tende a zero com o número de testes. -/
theorem a_chance_do_acaso_vai_a_zero (w : ℕ → ℝ) (c : ℝ) (hc0 : 0 ≤ c) (hc1 : c < 1)
    (h0 : ∀ i, 0 ≤ w i) (hc : ∀ i, w i ≤ c) :
    Tendsto (fun k : ℕ => chanceDoAcaso (Finset.range k) w) atTop (𝓝 0) := by
  refine squeeze_zero (fun k => chance_nonneg _ _ fun i _ => h0 i) (fun k => ?_)
    (tendsto_pow_atTop_nhds_zero_of_lt_one hc0 hc1)
  simpa using a_chance_cai_com_o_numero_de_testes (Finset.range k) w c (fun i _ => h0 i)
    (fun i _ => hc i)

/-- Um teste ajustado ao dado tem janela um e não muda a chance do acaso. -/
theorem o_teste_ajustado_nao_conta [DecidableEq ι] {s : Finset ι} {w : ι → ℝ} {j : ι}
    (hj : j ∉ s) (h : w j = 1) : chanceDoAcaso (insert j s) w = chanceDoAcaso s w := by
  unfold chanceDoAcaso
  rw [Finset.prod_insert hj, h, one_mul]

/-- `k` parâmetros livres dão `k` testes de graça: os testes de janela um não mudam o produto. -/
theorem os_parametros_livres_dao_testes_de_graca [DecidableEq ι] (s t : Finset ι) (w : ι → ℝ)
    (hd : Disjoint s t) (ht : ∀ i ∈ t, w i = 1) :
    chanceDoAcaso (s ∪ t) w = chanceDoAcaso s w := by
  unfold chanceDoAcaso
  rw [Finset.prod_union hd, Finset.prod_eq_one ht, mul_one]

/-- A parede: a chance do acaso não fixa a probabilidade de a teoria ser verdadeira. Para toda
chance do acaso `p > 0` e todo `t ∈ (0, 1)` há uma prévia `π ∈ (0, 1)` com posterior `t`. -/
theorem a_chance_do_acaso_nao_fixa_a_verdade (p t : ℝ) (hp0 : 0 < p) (ht0 : 0 < t)
    (ht1 : t < 1) :
    ∃ π : ℝ, 0 < π ∧ π < 1 ∧ π / (π + (1 - π) * p) = t := by
  have htp : 0 < t * p := mul_pos ht0 hp0
  have hD : 0 < 1 - t + t * p := by linarith
  have hDne : 1 - t + t * p ≠ 0 := hD.ne'
  have hpne : p ≠ 0 := hp0.ne'
  refine ⟨t * p / (1 - t + t * p), div_pos htp hD, ?_, ?_⟩
  · rw [div_lt_one hD]
    linarith
  · have hden : t * p / (1 - t + t * p) + (1 - t * p / (1 - t + t * p)) * p
        = p / (1 - t + t * p) := by
      field_simp
      ring
    rw [hden]
    field_simp

end TGLExt.OCalculoDeCoincidencia
