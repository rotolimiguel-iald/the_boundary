import TGLExt.Kimi.OComprimentoDaSelecaoDaTangente

set_option autoImplicit false

/-!
# A ordem fiel e os cortes

Uma coordenada é fiel a um Nome `s`, vista da palavra `w`, quando toda letra em que `w` discorda
de `s` fica acima de toda letra em que concorda.

* `o_nome_esta_entre_os_cortes`: dada uma coordenada fiel, o Nome é uma das `n + 1` palavras
  cortadas (inverter tudo, ou inverter as letras acima da coordenada de uma letra `m`).
* `com_a_ordem_fiel_bastam_n_mais_um_cortes`: se a coordenada é fiel a algum Nome sempre que a
  fórmula tem Nome, então `SAT φ ↔ ∃ m, custoCNF φ (cortada w z m) = 0`, com `m` em `n + 1` valores.
* `toda_palavra_tem_coordenada_fiel`, `a_ordem_fiel_existe_sempre`: para toda fórmula e toda
  palavra existe uma coordenada interior, injetiva e fiel; a construção usa o Nome.
* `a_cota_esta_na_ordem_nao_no_corte`: para toda fórmula e toda palavra existe uma coordenada
  interior tal que `n + 1` conferências de custo decidem `SAT φ`.

Os teoremas são de funções: nenhum constrói a coordenada a partir da fórmula, nem fala de máquina
de fita. `AFronteira` segue [OPEN].
-/

namespace TGLExt.AOrdemFielEOsCortes

open TGLExt TGLExt.TraducaoTuring Cube418
open TGLExt.OComprimentoDaSelecaoDaTangente

/-- A palavra cortada: `none` inverte todas as letras; `some m` inverte as letras cuja coordenada
passa da coordenada da letra `m`. -/
noncomputable def cortada {n : ℕ} (w : Fin n → Bool) (z : Fin n → ℝ) :
    Option (Fin n) → (Fin n → Bool)
  | none => fun i => !w i
  | some m => fun i => if z m < z i then !w i else w i

/-- Os cortes são `n + 1`. -/
theorem os_cortes_sao_n_mais_um (n : ℕ) : Fintype.card (Option (Fin n)) = n + 1 := by
  simp

/-- Dada uma coordenada fiel, o Nome é uma das `n + 1` palavras cortadas. -/
theorem o_nome_esta_entre_os_cortes {n : ℕ} (s w : Fin n → Bool) (z : Fin n → ℝ)
    (hfiel : ∀ i j, w i ≠ s i → w j = s j → z j < z i) :
    ∃ m : Option (Fin n), cortada w z m = s := by
  classical
  have key : ∀ a b : Bool, a ≠ b → (!a) = b := by decide
  by_cases hE : ∃ j, w j = s j
  · obtain ⟨j0, hj0⟩ := hE
    obtain ⟨m, hmE, hm⟩ :=
      Finset.exists_max_image (Finset.univ.filter (fun j => w j = s j)) z
        ⟨j0, Finset.mem_filter.mpr ⟨Finset.mem_univ j0, hj0⟩⟩
    have hms : w m = s m := (Finset.mem_filter.mp hmE).2
    refine ⟨some m, ?_⟩
    funext i
    show (if z m < z i then !w i else w i) = s i
    by_cases hi : w i = s i
    · have hle : z i ≤ z m := hm i (Finset.mem_filter.mpr ⟨Finset.mem_univ i, hi⟩)
      rw [if_neg (not_lt.mpr hle)]
      exact hi
    · rw [if_pos (hfiel i m hi hms)]
      exact key _ _ hi
  · refine ⟨none, ?_⟩
    funext i
    show (!w i) = s i
    exact key _ _ (fun h => hE ⟨i, h⟩)

/-- A coordenada é uma ordem fiel para a fórmula, vista da palavra `w`: se a fórmula tem Nome,
a coordenada é fiel a algum Nome dela. -/
def OrdemFiel {n : ℕ} (φ : CNF n) (w : Fin n → Bool) (z : Fin n → ℝ) : Prop :=
  SAT φ → ∃ s : Fin n → Bool, custoCNF φ s = 0 ∧ ∀ i j, w i ≠ s i → w j = s j → z j < z i

/-- Com uma ordem fiel, `n + 1` conferências de custo decidem `SAT φ`. -/
theorem com_a_ordem_fiel_bastam_n_mais_um_cortes {n : ℕ} (φ : CNF n) (w : Fin n → Bool)
    (z : Fin n → ℝ) (h : OrdemFiel φ w z) :
    SAT φ ↔ ∃ m : Option (Fin n), custoCNF φ (cortada w z m) = 0 := by
  constructor
  · intro hs
    obtain ⟨s, h0, hf⟩ := h hs
    obtain ⟨m, hm⟩ := o_nome_esta_entre_os_cortes s w z hf
    exact ⟨m, by rw [hm]; exact h0⟩
  · rintro ⟨m, hm⟩
    exact ⟨cortada w z m, (custoCNF_zero_sse _ _).mp hm⟩

/-- Para toda palavra e todo alvo existe uma coordenada interior, injetiva e fiel ao alvo. -/
theorem toda_palavra_tem_coordenada_fiel {n : ℕ} (s w : Fin n → Bool) :
    ∃ z : Fin n → ℝ, CoordenadaInterior z ∧
      ∀ i j, w i ≠ s i → w j = s j → z j < z i := by
  classical
  have hn : (0 : ℝ) ≤ (n : ℝ) := Nat.cast_nonneg n
  have hd : (0 : ℝ) < 2 * (n : ℝ) + 2 := by linarith
  have hc : (0 : ℝ) < (2 * (n : ℝ) + 2)⁻¹ := inv_pos.mpr hd
  have hi_le : ∀ i : Fin n, ((i : ℕ) : ℝ) + 1 ≤ (n : ℝ) := by
    intro i
    have h : (i : ℕ) + 1 ≤ n := i.is_lt
    exact_mod_cast h
  have hi_nn : ∀ i : Fin n, (0 : ℝ) ≤ ((i : ℕ) : ℝ) := fun i => Nat.cast_nonneg _
  obtain ⟨p, hD, hC⟩ : ∃ p : Fin n → ℝ,
      (∀ i, w i ≠ s i → p i = (n : ℝ) + 1 + ((i : ℕ) : ℝ) + 1) ∧
      (∀ i, w i = s i → p i = ((i : ℕ) : ℝ) + 1) := by
    refine ⟨fun i => (if w i ≠ s i then (n : ℝ) + 1 else 0) + ((i : ℕ) : ℝ) + 1, ?_, ?_⟩
    · intro i h
      show (if w i ≠ s i then (n : ℝ) + 1 else 0) + ((i : ℕ) : ℝ) + 1 = _
      rw [if_pos h]
    · intro i h
      show (if w i ≠ s i then (n : ℝ) + 1 else 0) + ((i : ℕ) : ℝ) + 1 = _
      rw [if_neg (not_not.mpr h)]
      ring
  have hp_lo : ∀ i, 0 < p i := by
    intro i
    by_cases h : w i = s i
    · rw [hC i h]; linarith [hi_nn i]
    · rw [hD i h]; linarith [hi_nn i]
  have hp_hi : ∀ i, p i < 2 * (n : ℝ) + 2 := by
    intro i
    by_cases h : w i = s i
    · rw [hC i h]; linarith [hi_le i]
    · rw [hD i h]; linarith [hi_le i]
  refine ⟨fun i => p i * (2 * (n : ℝ) + 2)⁻¹, ⟨fun i => ⟨?_, ?_⟩, ?_⟩, ?_⟩
  · have h0 : 0 < p i * (2 * (n : ℝ) + 2)⁻¹ := mul_pos (hp_lo i) hc
    show -1 < p i * (2 * (n : ℝ) + 2)⁻¹
    linarith
  · have h1 : p i * (2 * (n : ℝ) + 2)⁻¹ < (2 * (n : ℝ) + 2) * (2 * (n : ℝ) + 2)⁻¹ :=
      mul_lt_mul_of_pos_right (hp_hi i) hc
    rw [mul_inv_cancel₀ hd.ne'] at h1
    exact h1
  · intro a b hab
    have hpe : p a = p b := mul_left_injective₀ hc.ne' hab
    by_cases ha : w a = s a <;> by_cases hb : w b = s b
    · rw [hC a ha, hC b hb] at hpe
      have hab' : ((a : ℕ) : ℝ) = ((b : ℕ) : ℝ) := by linarith
      exact Fin.ext (by exact_mod_cast hab')
    · rw [hC a ha, hD b hb] at hpe
      linarith [hi_le a, hi_nn b]
    · rw [hD a ha, hC b hb] at hpe
      linarith [hi_le b, hi_nn a]
    · rw [hD a ha, hD b hb] at hpe
      have hab' : ((a : ℕ) : ℝ) = ((b : ℕ) : ℝ) := by linarith
      exact Fin.ext (by exact_mod_cast hab')
  · intro i j hi hj
    show p j * (2 * (n : ℝ) + 2)⁻¹ < p i * (2 * (n : ℝ) + 2)⁻¹
    apply mul_lt_mul_of_pos_right _ hc
    rw [hC j hj, hD i hi]
    linarith [hi_le j, hi_nn i]

/-- Para toda fórmula e toda palavra existe uma coordenada interior que é ordem fiel. -/
theorem a_ordem_fiel_existe_sempre {n : ℕ} (φ : CNF n) (w : Fin n → Bool) :
    ∃ z : Fin n → ℝ, CoordenadaInterior z ∧ OrdemFiel φ w z := by
  classical
  by_cases hs : SAT φ
  · obtain ⟨s, hsat⟩ := hs
    obtain ⟨z, hz, hf⟩ := toda_palavra_tem_coordenada_fiel s w
    exact ⟨z, hz, fun _ => ⟨s, (custoCNF_zero_sse _ _).mpr hsat, hf⟩⟩
  · obtain ⟨z, hz, -⟩ := toda_palavra_tem_coordenada_fiel w w
    exact ⟨z, hz, fun h => absurd h hs⟩

/-- Para toda fórmula e toda palavra existe uma coordenada interior tal que `n + 1`
conferências de custo decidem `SAT φ`. -/
theorem a_cota_esta_na_ordem_nao_no_corte {n : ℕ} (φ : CNF n) (w : Fin n → Bool) :
    ∃ z : Fin n → ℝ, CoordenadaInterior z ∧
      (SAT φ ↔ ∃ m : Option (Fin n), custoCNF φ (cortada w z m) = 0) := by
  obtain ⟨z, hz, hf⟩ := a_ordem_fiel_existe_sempre φ w
  exact ⟨z, hz, com_a_ordem_fiel_bastam_n_mais_um_cortes φ w z hf⟩

#print axioms os_cortes_sao_n_mais_um
#print axioms o_nome_esta_entre_os_cortes
#print axioms com_a_ordem_fiel_bastam_n_mais_um_cortes
#print axioms toda_palavra_tem_coordenada_fiel
#print axioms a_ordem_fiel_existe_sempre
#print axioms a_cota_esta_na_ordem_nao_no_corte

end TGLExt.AOrdemFielEOsCortes
