import TGLExt.Bloqueio418.Gradient

set_option autoImplicit false

/-!
# A média do custo e a cláusula vazia

`Cube418.occupancy` dá a soma do custo sobre o cubo: `∑ₓ custoCNF φ x = total φ`. Daí:

* `alguma_palavra_nao_passa_da_media`: há uma palavra com `custoCNF φ x · 2ⁿ ≤ total φ`;
* `sete_oitavos`: se cada cláusula proíbe no máximo um oitavo do cubo (`volume C · 8 ≤ 2ⁿ`), há uma
  palavra que viola no máximo um oitavo das cláusulas, `custoCNF φ x · 8 ≤ |φ|`
  [KNOWN: Johnson, 1974]. A metade pelas constantes é `OOtimoEOPerfeito.a_metade_e_garantida`.
* `o_volume_de_k_letras`: uma cláusula que traz `k` letras distintas proíbe no máximo `2ⁿ⁻ᵏ` palavras,
  `volume C · 2ᵏ ≤ 2ⁿ`; `o_volume_de_tres_lados`: três letras distintas, um oitavo do cubo.
* `a_clausula_vazia_custa_um` e `a_clausula_vazia_so_muda_o_modulo`: a cláusula vazia soma um ao custo
  de toda palavra, multiplica todo peso `(1 − t)^custo` pelo mesmo fator `1 − t` e não muda o
  estado normalizado.

**Parede.** A cota de sete oitavos não decide se há Nome: `o_otimo_nao_e_o_nome` (selado) e a cota
de Håstad (2001) [KNOWN] para a aproximação acima de sete oitavos. `AFronteira` segue [OPEN].
-/

namespace TGLExt.AMediaDoCustoEAClausulaVazia

open TGLExt TGLExt.TraducaoTuring Cube418 Finset

variable {n : ℕ}

/-- Alguma palavra não custa mais que a média: `custoCNF φ x · 2ⁿ ≤ total φ`. -/
theorem alguma_palavra_nao_passa_da_media (φ : CNF n) :
    ∃ x : Assignment n, custoCNF φ x * 2 ^ n ≤ total φ := by
  by_contra h
  push Not at h
  have hcard : Fintype.card (Assignment n) = 2 ^ n := by simp
  have hlt : ∑ _x : Assignment n, total φ < ∑ x : Assignment n, custoCNF φ x * 2 ^ n :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun x _ => h x)
  rw [← Finset.sum_mul, occupancy, Finset.sum_const, Finset.card_univ, hcard, smul_eq_mul,
    mul_comm] at hlt
  exact lt_irrefl _ hlt

/-- Se cada cláusula proíbe no máximo um oitavo do cubo, o total fica abaixo de `|φ| · 2ⁿ / 8`. -/
theorem o_total_de_tres_lados (φ : CNF n) (h : ∀ C ∈ φ, volume C * 8 ≤ 2 ^ n) :
    total φ * 8 ≤ φ.length * 2 ^ n := by
  induction φ with
  | nil => simp [total]
  | cons C φ ih =>
    have hC := h C (by simp)
    have hφ := ih (fun D hD => h D (by simp [hD]))
    simp only [total, List.map_cons, List.sum_cons, List.length_cons] at *
    linarith

/-- Sete oitavos: há uma palavra que viola no máximo um oitavo das cláusulas. -/
theorem sete_oitavos (φ : CNF n) (h : ∀ C ∈ φ, volume C * 8 ≤ 2 ^ n) :
    ∃ x : Assignment n, custoCNF φ x * 8 ≤ φ.length := by
  obtain ⟨x, hx⟩ := alguma_palavra_nao_passa_da_media φ
  refine ⟨x, ?_⟩
  have ht := o_total_de_tres_lados φ h
  have hpos : 0 < 2 ^ n := by positivity
  have hmul : custoCNF φ x * 8 * 2 ^ n ≤ φ.length * 2 ^ n := by
    have h8 := Nat.mul_le_mul_right 8 hx
    linarith
  exact Nat.le_of_mul_le_mul_right hmul hpos

/-- Uma cláusula que traz as letras de `S` proíbe no máximo `2ⁿ / 2^|S|` palavras. -/
theorem o_volume_de_k_letras (C : Clausula n) (S : Finset (Fin n))
    (hS : ∀ i ∈ S, ∃ l ∈ C, l.var = i) : volume C * 2 ^ S.card ≤ 2 ^ n := by
  have h1 : ∀ i ∈ S, (options C i).card ≤ 1 := by
    intro i hi
    obtain ⟨l, hl, rfl⟩ := hS i hi
    apply Finset.card_le_one.mpr
    intro a ha b hb
    simp only [options, mem_filter, mem_univ, true_and, List.all_eq_true] at ha hb
    have ha' := ha l hl
    have hb' := hb l hl
    simp at ha' hb'
    cases a <;> cases b <;> simp_all
  have h2 : ∀ i, (options C i).card ≤ 2 := fun i => by
    calc (options C i).card ≤ (univ : Finset Bool).card := Finset.card_le_univ _
      _ = 2 := by simp
  have hf : (univ.filter fun i : Fin n => i ∉ S) = Sᶜ := by
    ext i
    simp
  have hv : volume C ≤ 2 ^ (Sᶜ).card := by
    unfold volume
    calc ∏ i : Fin n, (options C i).card ≤ ∏ i : Fin n, (if i ∈ S then 1 else 2) := by
          apply Finset.prod_le_prod (fun i _ => Nat.zero_le _)
          intro i _
          split_ifs with hi
          · exact h1 i hi
          · exact h2 i
      _ = 2 ^ (Sᶜ).card := by
          rw [Finset.prod_ite, hf]
          simp
  have hc : (Sᶜ).card + S.card = n := by
    have hle := Finset.card_le_univ S
    rw [Finset.card_compl]
    simp only [Fintype.card_fin] at *
    omega
  calc volume C * 2 ^ S.card ≤ 2 ^ (Sᶜ).card * 2 ^ S.card := Nat.mul_le_mul_right _ hv
    _ = 2 ^ n := by rw [← pow_add, hc]

/-- Uma cláusula de três letras distintas proíbe no máximo um oitavo do cubo. -/
theorem o_volume_de_tres_lados (l₁ l₂ l₃ : Literal n) (h12 : l₁.var ≠ l₂.var)
    (h13 : l₁.var ≠ l₃.var) (h23 : l₂.var ≠ l₃.var) :
    volume [l₁, l₂, l₃] * 8 ≤ 2 ^ n := by
  have h := o_volume_de_k_letras [l₁, l₂, l₃] {l₁.var, l₂.var, l₃.var} (by
    intro i hi
    simp only [mem_insert, mem_singleton] at hi
    rcases hi with rfl | rfl | rfl
    · exact ⟨l₁, by simp, rfl⟩
    · exact ⟨l₂, by simp, rfl⟩
    · exact ⟨l₃, by simp, rfl⟩)
  have hc : ({l₁.var, l₂.var, l₃.var} : Finset (Fin n)).card = 3 :=
    Finset.card_eq_three.mpr ⟨_, _, _, h12, h13, h23, rfl⟩
  rw [hc] at h
  simpa using h

/-- A cláusula vazia soma um ao custo de toda palavra. -/
theorem a_clausula_vazia_custa_um (φ : CNF n) (x : Assignment n) :
    custoCNF (([] : Clausula n) :: φ) x = custoCNF φ x + 1 := by
  rw [custoCNF_cons]
  simp [satisfeita]

/-- A cláusula vazia multiplica todo peso pelo mesmo fator e não muda o estado normalizado. -/
theorem a_clausula_vazia_so_muda_o_modulo (φ : CNF n) (t : ℝ) (ht : t ≠ 1) (x : Assignment n) :
    (1 - t) ^ custoCNF (([] : Clausula n) :: φ) x
        / ∑ y : Assignment n, (1 - t) ^ custoCNF (([] : Clausula n) :: φ) y
      = (1 - t) ^ custoCNF φ x / ∑ y : Assignment n, (1 - t) ^ custoCNF φ y := by
  simp only [a_clausula_vazia_custa_um, pow_succ]
  rw [← Finset.sum_mul, mul_div_mul_right _ _ (sub_ne_zero.mpr (Ne.symm ht))]

end TGLExt.AMediaDoCustoEAClausulaVazia
