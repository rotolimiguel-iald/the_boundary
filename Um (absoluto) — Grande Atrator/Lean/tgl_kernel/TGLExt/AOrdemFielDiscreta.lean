import TGLExt.AOrdemFielEOsCortes

set_option autoImplicit false

/-!
# A ordem fiel discreta e a ponte com a coordenada

A versão discreta da ordem fiel, sem números reais: uma palavra `w` e uma lista `σ` de letras tais
que, se a fórmula tem Nome, algum Nome é `w` com as `k` primeiras letras de `σ` invertidas, para
algum `k ≤ |σ|` (`OrdemFielDiscreta φ w σ`).

* `com_a_ordem_fiel_discreta_bastam_os_cortes`:
  `OrdemFielDiscreta φ w σ → (SAT φ ↔ ∃ k ≤ |σ|, custoCNF φ (inverteAsPrimeiras w σ k) = 0)`.
* `sem_repeticao_bastam_n_mais_um_cortes`: com `σ` sem repetição, `k ≤ n`.
* `da_coordenada_fiel_a_lista_fiel`: de uma coordenada fiel `z` (`OrdemFiel`) sai a lista fiel
  `ordemDaCoordenada z` (as letras da maior coordenada para a menor).
* `da_lista_fiel_a_coordenada_fiel`, `coordenadaDaLista_interior`: de uma lista fiel sai a
  coordenada interior fiel `coordenadaDaLista σ`, `z i = 1 / (posição de i + 2)`.
* `a_lista_fiel_e_a_coordenada_fiel`: existe lista fiel se e somente se existe coordenada interior
  fiel; `a_lista_fiel_existe_sempre`: as duas existem para toda fórmula e toda palavra.

Os teoremas são de funções: a construção da lista e da coordenada a partir da fórmula usa o Nome.
`AFronteira` segue [OPEN].
-/

namespace TGLExt.AOrdemFielDiscreta

open TGLExt TGLExt.TraducaoTuring Cube418
open TGLExt.OComprimentoDaSelecaoDaTangente TGLExt.AOrdemFielEOsCortes

variable {n : ℕ}

/-! ## 1. A ordem fiel discreta -/

/-- A palavra `w` com as `k` primeiras letras de `σ` invertidas. -/
def inverteAsPrimeiras (w : Fin n → Bool) (σ : List (Fin n)) (k : ℕ) : Fin n → Bool :=
  fun i => if i ∈ σ.take k then !w i else w i

/-- [DEF] A lista `σ` é uma ordem fiel discreta para a fórmula, vista da palavra `w`: se a fórmula
tem Nome, algum Nome é `w` com as `k` primeiras letras de `σ` invertidas, para algum `k ≤ |σ|`. -/
def OrdemFielDiscreta (φ : CNF n) (w : Fin n → Bool) (σ : List (Fin n)) : Prop :=
  SAT φ → ∃ s : Fin n → Bool, custoCNF φ s = 0 ∧
    ∃ k, k ≤ σ.length ∧ s = inverteAsPrimeiras w σ k

/-- Com uma ordem fiel discreta, `|σ| + 1` conferências de custo decidem `SAT φ`. -/
theorem com_a_ordem_fiel_discreta_bastam_os_cortes (φ : CNF n) (w : Fin n → Bool)
    (σ : List (Fin n)) (h : OrdemFielDiscreta φ w σ) :
    SAT φ ↔ ∃ k, k ≤ σ.length ∧ custoCNF φ (inverteAsPrimeiras w σ k) = 0 := by
  constructor
  · intro hs
    obtain ⟨s, h0, k, hk, rfl⟩ := h hs
    exact ⟨k, hk, h0⟩
  · rintro ⟨k, -, hk⟩
    exact ⟨_, (custoCNF_zero_sse _ _).mp hk⟩

/-- Uma lista sem repetição tem no máximo `n` letras. -/
theorem comprimento_sem_repeticao (σ : List (Fin n)) (hσ : σ.Nodup) : σ.length ≤ n := by
  classical
  have h := Finset.card_le_univ σ.toFinset
  rw [List.toFinset_card_of_nodup hσ, Fintype.card_fin] at h
  exact h

/-- Com uma ordem fiel discreta sem repetição, bastam `n + 1` conferências de custo. -/
theorem sem_repeticao_bastam_n_mais_um_cortes (φ : CNF n) (w : Fin n → Bool)
    (σ : List (Fin n)) (hσ : σ.Nodup) (h : OrdemFielDiscreta φ w σ) :
    SAT φ ↔ ∃ k, k ≤ n ∧ custoCNF φ (inverteAsPrimeiras w σ k) = 0 := by
  rw [com_a_ordem_fiel_discreta_bastam_os_cortes φ w σ h]
  constructor
  · rintro ⟨k, hk, h0⟩
    exact ⟨k, hk.trans (comprimento_sem_repeticao σ hσ), h0⟩
  · rintro ⟨k, -, h0⟩
    by_cases hk : k ≤ σ.length
    · exact ⟨k, hk, h0⟩
    · have ht : σ.take k = σ.take σ.length := by
        rw [List.take_of_length_le (not_le.mp hk).le, List.take_length]
      have he : inverteAsPrimeiras w σ k = inverteAsPrimeiras w σ σ.length := by
        funext i
        simp only [inverteAsPrimeiras, ht]
      refine ⟨σ.length, le_rfl, ?_⟩
      rw [← he]
      exact h0

/-! ## 2. Da coordenada fiel à lista fiel -/

/-- As letras ordenadas da maior coordenada para a menor. -/
noncomputable def ordemDaCoordenada (z : Fin n → ℝ) : List (Fin n) :=
  (List.finRange n).mergeSort (fun a b => decide (z b ≤ z a))

theorem ordemDaCoordenada_perm (z : Fin n → ℝ) : (ordemDaCoordenada z).Perm (List.finRange n) :=
  List.mergeSort_perm _ _

theorem mem_ordemDaCoordenada (z : Fin n → ℝ) (i : Fin n) : i ∈ ordemDaCoordenada z :=
  (ordemDaCoordenada_perm z).mem_iff.mpr (List.mem_finRange i)

theorem ordemDaCoordenada_nodup (z : Fin n → ℝ) : (ordemDaCoordenada z).Nodup :=
  (ordemDaCoordenada_perm z).nodup_iff.mpr (List.nodup_finRange n)

theorem ordemDaCoordenada_ordenada (z : Fin n → ℝ) :
    (ordemDaCoordenada z).Pairwise (fun a b => z b ≤ z a) := by
  have h := List.pairwise_mergeSort (le := fun a b : Fin n => decide (z b ≤ z a))
    (fun a b c hab hbc => by
      simp only [decide_eq_true_eq] at hab hbc ⊢
      exact hbc.trans hab)
    (fun a b => by
      rcases le_total (z a) (z b) with hab | hab <;> simp [hab])
    (List.finRange n)
  exact h.imp (fun hab => by simpa using hab)

/-- Numa lista sem repetição em que nenhuma letra sem `p` vem antes de uma letra com `p`, as
letras com `p` são exatamente as primeiras `countP p`. -/
theorem as_primeiras_sao_as_marcadas {α : Type*} [DecidableEq α] (p : α → Bool) :
    ∀ (l : List α), l.Nodup → l.Pairwise (fun a b => p b = true → p a = true) →
      ∀ i ∈ l, (i ∈ l.take (l.countP p) ↔ p i = true)
  | [], _, _, i, hi => absurd hi List.not_mem_nil
  | a :: t, hnd, hpw, i, hi => by
    rw [List.nodup_cons] at hnd
    rw [List.pairwise_cons] at hpw
    by_cases hpa : p a = true
    · rw [List.countP_cons_of_pos hpa, List.take_succ_cons, List.mem_cons]
      rcases List.mem_cons.mp hi with rfl | hit
      · simp [hpa]
      · have hne : i ≠ a := fun h => hnd.1 (h ▸ hit)
        rw [as_primeiras_sao_as_marcadas p t hnd.2 hpw.2 i hit]
        simp [hne]
    · have hpa' : p a = false := by simpa using hpa
      have ht : ∀ b ∈ t, p b = false := by
        intro b hb
        by_contra hpb
        exact hpa (hpw.1 b hb (by simpa using hpb))
      have hc : t.countP p = 0 := List.countP_eq_zero.mpr (fun b hb => by simp [ht b hb])
      rw [List.countP_cons_of_neg (by simpa using hpa'), hc]
      simp only [List.take_zero, List.not_mem_nil, false_iff]
      rcases List.mem_cons.mp hi with rfl | hit
      · simp [hpa']
      · simp [ht i hit]

/-- ★ De uma coordenada fiel sai uma lista fiel: as letras da maior coordenada para a menor. -/
theorem da_coordenada_fiel_a_lista_fiel (φ : CNF n) (w : Fin n → Bool) (z : Fin n → ℝ)
    (h : OrdemFiel φ w z) : OrdemFielDiscreta φ w (ordemDaCoordenada z) := by
  classical
  intro hs
  obtain ⟨s, h0, hf⟩ := h hs
  set l := ordemDaCoordenada z with hl
  let p : Fin n → Bool := fun i => decide (w i ≠ s i)
  have hpw : l.Pairwise (fun a b => p b = true → p a = true) := by
    refine (ordemDaCoordenada_ordenada z).imp ?_
    intro a b hab hpb
    by_contra hpa
    have hb : w b ≠ s b := by simpa [p] using hpb
    have ha : w a = s a := by simpa [p] using hpa
    exact absurd hab (not_le.mpr (hf b a hb ha))
  refine ⟨s, h0, l.countP p, List.countP_le_length, ?_⟩
  funext i
  have key := as_primeiras_sao_as_marcadas p l (ordemDaCoordenada_nodup z) hpw i
    (mem_ordemDaCoordenada z i)
  show s i = if i ∈ l.take (l.countP p) then !w i else w i
  by_cases hi : w i = s i
  · have hn : i ∉ l.take (l.countP p) := by
      rw [key]; simp [p, hi]
    rw [if_neg hn, hi]
  · have hm : i ∈ l.take (l.countP p) := by
      rw [key]; simpa [p] using hi
    rw [if_pos hm]
    cases hw : w i <;> cases hs' : s i <;> simp_all

/-! ## 3. Da lista fiel à coordenada interior fiel -/

/-- A posição de cada letra: a primeira ocorrência em `σ`, e depois de `σ` as letras na ordem. -/
def posicao (σ : List (Fin n)) (i : Fin n) : ℕ := (σ ++ List.finRange n).idxOf i

/-- A coordenada da lista: `z i = 1 / (posição de i + 2)`. -/
noncomputable def coordenadaDaLista (σ : List (Fin n)) : Fin n → ℝ :=
  fun i => 1 / ((posicao σ i : ℝ) + 2)

theorem posicao_injetiva (σ : List (Fin n)) : Function.Injective (posicao σ) := by
  intro i j h
  exact (List.idxOf_inj (List.mem_append_right σ (List.mem_finRange i))).mp h

/-- A coordenada da lista é interior: valores em `(−1, 1)`, letras distintas com valores distintos. -/
theorem coordenadaDaLista_interior (σ : List (Fin n)) : CoordenadaInterior (coordenadaDaLista σ) := by
  refine ⟨fun j => ⟨?_, ?_⟩, ?_⟩
  · have hp : (0 : ℝ) < (posicao σ j : ℝ) + 2 := by positivity
    have : (0 : ℝ) < 1 / ((posicao σ j : ℝ) + 2) := one_div_pos.mpr hp
    show -1 < 1 / ((posicao σ j : ℝ) + 2)
    linarith
  · have hp : (1 : ℝ) < (posicao σ j : ℝ) + 2 := by
      have : (0 : ℝ) ≤ (posicao σ j : ℝ) := Nat.cast_nonneg _
      linarith
    show 1 / ((posicao σ j : ℝ) + 2) < 1
    rw [div_lt_one (by linarith)]
    exact hp
  · intro i j h
    simp only [coordenadaDaLista, one_div, inv_inj, add_left_inj, Nat.cast_inj] at h
    exact posicao_injetiva σ h

/-- As letras invertidas vêm antes das outras na posição. -/
theorem posicao_dos_cortes (σ : List (Fin n)) (k : ℕ) (i j : Fin n) (hi : i ∈ σ.take k)
    (hj : j ∉ σ.take k) : posicao σ i < posicao σ j := by
  have hsplit : σ ++ List.finRange n = σ.take k ++ (σ.drop k ++ List.finRange n) := by
    rw [← List.append_assoc, List.take_append_drop]
  unfold posicao
  rw [hsplit, List.idxOf_append_of_mem hi, List.idxOf_append_of_notMem hj]
  exact lt_of_lt_of_le (List.idxOf_lt_length_of_mem hi) (Nat.le_add_right _ _)

/-- ★ De uma lista fiel sai uma coordenada interior fiel. -/
theorem da_lista_fiel_a_coordenada_fiel (φ : CNF n) (w : Fin n → Bool) (σ : List (Fin n))
    (h : OrdemFielDiscreta φ w σ) : OrdemFiel φ w (coordenadaDaLista σ) := by
  intro hs
  obtain ⟨s, h0, k, -, rfl⟩ := h hs
  refine ⟨_, h0, fun i j hi hj => ?_⟩
  have hi' : i ∈ σ.take k := by
    by_contra hn
    exact hi (by simp [inverteAsPrimeiras, hn])
  have hj' : j ∉ σ.take k := by
    intro hm
    simp [inverteAsPrimeiras, hm] at hj
  have hlt : (posicao σ i : ℝ) + 2 < (posicao σ j : ℝ) + 2 := by
    have := posicao_dos_cortes σ k i j hi' hj'
    have : (posicao σ i : ℝ) < (posicao σ j : ℝ) := by exact_mod_cast this
    linarith
  have hpi : (0 : ℝ) < (posicao σ i : ℝ) + 2 := by positivity
  exact one_div_lt_one_div_of_lt hpi hlt

/-! ## 4. As duas formas da ordem fiel -/

/-- ★★ Existe lista fiel se e somente se existe coordenada interior fiel. -/
theorem a_lista_fiel_e_a_coordenada_fiel (φ : CNF n) (w : Fin n → Bool) :
    (∃ σ : List (Fin n), OrdemFielDiscreta φ w σ) ↔
      ∃ z : Fin n → ℝ, CoordenadaInterior z ∧ OrdemFiel φ w z :=
  ⟨fun ⟨σ, h⟩ => ⟨coordenadaDaLista σ, coordenadaDaLista_interior σ,
      da_lista_fiel_a_coordenada_fiel φ w σ h⟩,
    fun ⟨z, _, h⟩ => ⟨ordemDaCoordenada z, da_coordenada_fiel_a_lista_fiel φ w z h⟩⟩

/-- A lista fiel, sem repetição e com todas as letras, existe para toda fórmula e toda palavra
(construída do Nome). -/
theorem a_lista_fiel_existe_sempre (φ : CNF n) (w : Fin n → Bool) :
    ∃ σ : List (Fin n), σ.Nodup ∧ σ.length = n ∧ OrdemFielDiscreta φ w σ := by
  obtain ⟨z, -, hz⟩ := a_ordem_fiel_existe_sempre φ w
  refine ⟨ordemDaCoordenada z, ordemDaCoordenada_nodup z, ?_,
    da_coordenada_fiel_a_lista_fiel φ w z hz⟩
  rw [(ordemDaCoordenada_perm z).length_eq, List.length_finRange]

#print axioms com_a_ordem_fiel_discreta_bastam_os_cortes
#print axioms comprimento_sem_repeticao
#print axioms sem_repeticao_bastam_n_mais_um_cortes
#print axioms as_primeiras_sao_as_marcadas
#print axioms da_coordenada_fiel_a_lista_fiel
#print axioms coordenadaDaLista_interior
#print axioms posicao_dos_cortes
#print axioms da_lista_fiel_a_coordenada_fiel
#print axioms a_lista_fiel_e_a_coordenada_fiel
#print axioms a_lista_fiel_existe_sempre

end TGLExt.AOrdemFielDiscreta
