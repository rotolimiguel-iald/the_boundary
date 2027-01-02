import TGLExt.AOrdemFielEOsCortes

set_option autoImplicit false

/-!
# A média dos Nomes não é a ordem (v422, candidato, 31/12/2026)

Outra fonte natural da coordenada interior é o estado para onde a dinâmica leva: a parte nos Nomes
da onda presa, o Gibbs das cláusulas no limite, a decoerência que acaba nos Nomes. A coordenada que
se lê dele é a média dos Nomes: em cada letra, a fração dos Nomes que discordam da palavra de
partida (`mediaDosNomes`). Ela custa mais que um Nome (pede todos). Este módulo diz quando ela é
fiel e mostra que, em geral, não é.

**Teoremas.**

1. ★★ `a_media_com_um_nome_minimo_e_fiel`: se há um Nome cujas discordâncias com `w` estão nas de
   todo Nome, a média é ordem fiel (as letras dele pesam `1`, as outras menos).
   `com_um_nome_so_a_media_e_fiel`: com um Nome só, a média é fiel.
2. ★★★★ `a_media_dos_nomes_nao_e_a_ordem`: há uma fórmula de cinco letras e sete cláusulas
   (`formulaDaMedia`, oito Nomes) em que a média dos Nomes separa todas as letras (coordenada
   interior, contagens `5, 4, 3, 6, 2` de oito) e nenhum Nome é fiel a ela.
3. ★★★ `a_media_com_a_cauda_nao_e_a_ordem`: depois de `k ≥ 1` passos de betatgl, com a cauda
   `(1 − betatgl)ᵏ` na palavra de partida e o resto na média dos Nomes, a coordenada lida separa as
   letras e não é fiel na mesma fórmula. `com_um_nome_minimo_a_media_com_a_cauda_e_fiel`: com um
   Nome mínimo, ela é fiel em todo passo.

**A parede.** A média junta os Nomes; a ordem fiel é de UM Nome. A moda do Gibbs é o Nome
(`TGLExt.AParedeDosMultiplicadoresDaDecoerencia`, PR 43); a média não é a ordem. O passo de
betatgl leva o peso para os Nomes, mas não escolhe entre eles. `AFronteira` segue [OPEN].
-/

namespace TGLExt.AMediaDosNomes

open TGLExt.TraducaoTuring TGLExt.AOrdemFielEOsCortes TGLExt.OComprimentoDaSelecaoDaTangente

variable {n : ℕ}

/-! ## 1. A média dos Nomes -/

/-- [DEF] Os Nomes da fórmula. -/
def nomesDe (φ : CNF n) : Finset (Fin n → Bool) := Finset.univ.filter fun s => custoCNF φ s = 0

/-- [DEF] A média dos Nomes: a fração dos Nomes que discordam da palavra `w` na letra `i`. -/
noncomputable def mediaDosNomes (φ : CNF n) (w : Fin n → Bool) (i : Fin n) : ℝ :=
  (((nomesDe φ).filter fun s => s i ≠ w i).card : ℝ) / (nomesDe φ).card

theorem mediaDosNomes_nao_negativa (φ : CNF n) (w : Fin n → Bool) (i : Fin n) :
    0 ≤ mediaDosNomes φ w i := by
  unfold mediaDosNomes
  positivity

theorem mediaDosNomes_no_maximo_um (φ : CNF n) (w : Fin n → Bool) (i : Fin n) :
    mediaDosNomes φ w i ≤ 1 := by
  unfold mediaDosNomes
  apply div_le_one_of_le₀ _ (Nat.cast_nonneg _)
  exact_mod_cast Finset.card_filter_le _ _

theorem mem_nomesDe (φ : CNF n) (s : Fin n → Bool) : s ∈ nomesDe φ ↔ custoCNF φ s = 0 := by
  simp [nomesDe]

/-- A média dos Nomes mora em `[0, 1]`: abaixo de `1` em toda letra, ela é interior exatamente
quando separa as letras. -/
theorem a_media_e_interior_se_separa (φ : CNF n) (w : Fin n → Bool)
    (h : Function.Injective (mediaDosNomes φ w)) (hlt : ∀ i, mediaDosNomes φ w i < 1) :
    CoordenadaInterior (mediaDosNomes φ w) :=
  ⟨fun i => ⟨by linarith [mediaDosNomes_nao_negativa φ w i], hlt i⟩, h⟩

/-! ## 2. Com um Nome mínimo, a média é fiel -/

/-- ★★ COM UM NOME MÍNIMO, A MÉDIA É FIEL: se há um Nome `s` cujas discordâncias com `w` são
discordâncias de todo Nome, a média dos Nomes é uma ordem fiel (as letras de `s` pesam `1`, as
outras menos que `1`). -/
theorem a_media_com_um_nome_minimo_e_fiel (φ : CNF n) (w s : Fin n → Bool)
    (hs : custoCNF φ s = 0) (hmin : ∀ t, custoCNF φ t = 0 → ∀ i, w i ≠ s i → t i ≠ w i) :
    OrdemFiel φ w (mediaDosNomes φ w) := by
  intro _
  have hsN : s ∈ nomesDe φ := (mem_nomesDe φ s).mpr hs
  have hpos : (0 : ℝ) < (nomesDe φ).card := by exact_mod_cast Finset.card_pos.mpr ⟨s, hsN⟩
  refine ⟨s, hs, fun i j hi hj => ?_⟩
  have hzi : mediaDosNomes φ w i = 1 := by
    unfold mediaDosNomes
    rw [Finset.filter_true_of_mem (s := nomesDe φ)
      (fun t ht => hmin t ((mem_nomesDe φ t).mp ht) i hi)]
    exact div_self hpos.ne'
  have hlt : ((nomesDe φ).filter fun t => t j ≠ w j).card < (nomesDe φ).card := by
    apply Finset.card_lt_card
    refine Finset.filter_ssubset.mpr ⟨s, hsN, ?_⟩
    simp [hj]
  have hzj : mediaDosNomes φ w j < 1 := by
    unfold mediaDosNomes
    rw [div_lt_one hpos]
    exact_mod_cast hlt
  rw [hzi]
  exact hzj

/-- Com um Nome só, a média dos Nomes é fiel. -/
theorem com_um_nome_so_a_media_e_fiel (φ : CNF n) (w s : Fin n → Bool) (hs : custoCNF φ s = 0)
    (huni : ∀ t, custoCNF φ t = 0 → t = s) : OrdemFiel φ w (mediaDosNomes φ w) :=
  a_media_com_um_nome_minimo_e_fiel φ w s hs (fun t ht i hi => by
    rw [huni t ht]
    exact fun h => hi h.symm)

/-! ## 3. A parede: a média que separa as letras e não é fiel -/

/-- [DEF] A fórmula da média, em cinco letras e sete cláusulas. -/
def formulaDaMedia : CNF 5 :=
  [[⟨0, true⟩, ⟨3, true⟩],
   [⟨2, false⟩, ⟨3, true⟩],
   [⟨1, true⟩, ⟨2, true⟩, ⟨3, false⟩, ⟨4, true⟩],
   [⟨0, false⟩, ⟨1, false⟩, ⟨3, false⟩, ⟨4, true⟩],
   [⟨3, true⟩, ⟨4, false⟩],
   [⟨0, true⟩, ⟨4, false⟩],
   [⟨2, false⟩, ⟨4, false⟩]]

/-- Os oito Nomes da fórmula da média. -/
def osOitoNomes : List (Fin 5 → Bool) :=
  [![true, false, false, false, false],
   ![true, true, false, false, false],
   ![false, true, false, true, false],
   ![false, false, true, true, false],
   ![true, false, true, true, false],
   ![false, true, true, true, false],
   ![true, false, false, true, true],
   ![true, true, false, true, true]]

theorem os_nomes_em_bits : ∀ a b c d e : Bool,
    custoCNF formulaDaMedia ![a, b, c, d, e] = 0 ↔ ![a, b, c, d, e] ∈ osOitoNomes := by
  decide

theorem a_palavra_em_bits (s : Fin 5 → Bool) : s = ![s 0, s 1, s 2, s 3, s 4] := by
  funext i
  fin_cases i <;> rfl

theorem os_nomes_da_formula_da_media : nomesDe formulaDaMedia = osOitoNomes.toFinset := by
  ext s
  rw [nomesDe, Finset.mem_filter, List.mem_toFinset, a_palavra_em_bits s, os_nomes_em_bits]
  simp

/-- As contagens: quantos dos oito Nomes discordam da palavra toda falsa em cada letra. -/
def contagem : Fin 5 → ℕ := ![5, 4, 3, 6, 2]

theorem as_contagens : ∀ i : Fin 5,
    (osOitoNomes.toFinset.filter fun s => s i ≠ false).card = contagem i := by
  decide

theorem a_media_da_formula :
    mediaDosNomes formulaDaMedia (fun _ => false) = fun i => (contagem i : ℝ) / 8 := by
  funext i
  unfold mediaDosNomes
  rw [os_nomes_da_formula_da_media]
  have h8 : osOitoNomes.toFinset.card = 8 := by decide
  rw [h8]
  exact congrArg (fun x : ℕ => (x : ℝ) / 8) (as_contagens i)

theorem contagem_injetiva : Function.Injective contagem := by decide

/-- A média dos Nomes da fórmula da média separa as cinco letras: é coordenada interior. -/
theorem a_media_separa_as_letras :
    CoordenadaInterior (mediaDosNomes formulaDaMedia (fun _ => false)) := by
  apply a_media_e_interior_se_separa
  · rw [a_media_da_formula]
    intro i j h
    apply contagem_injetiva
    have h' : (contagem i : ℝ) = contagem j := by
      have := congrArg (fun x : ℝ => x * 8) h
      simpa using this
    exact_mod_cast h'
  · intro i
    rw [a_media_da_formula]
    have hi : contagem i < 8 := by revert i; decide
    have hi' : (contagem i : ℝ) < 8 := by exact_mod_cast hi
    show (contagem i : ℝ) / 8 < 1
    rw [div_lt_one (by norm_num)]
    exact hi'

theorem nao_cai (i j : Fin 5) (h : contagem i ≤ contagem j) :
    ¬ ((contagem j : ℝ) / 8 < (contagem i : ℝ) / 8) := by
  rw [div_lt_div_iff_of_pos_right (by norm_num), not_lt]
  exact_mod_cast h

/-- Nenhum Nome da fórmula da média é fiel à média: para cada Nome há uma letra em que ele
discorda de `w` com média menor que a de uma letra em que ele concorda. -/
theorem a_media_nao_e_fiel :
    ¬ OrdemFiel formulaDaMedia (fun _ => false) (mediaDosNomes formulaDaMedia (fun _ => false)) := by
  intro h
  have hsat : SAT formulaDaMedia :=
    ⟨![true, false, false, false, false], (custoCNF_zero_sse _ _).mp (by decide)⟩
  obtain ⟨s, hs, hf⟩ := h hsat
  rw [a_media_da_formula] at hf
  have hm : s ∈ osOitoNomes := by
    rw [a_palavra_em_bits s] at hs ⊢
    exact (os_nomes_em_bits _ _ _ _ _).mp hs
  simp only [osOitoNomes, List.mem_cons, List.not_mem_nil, or_false] at hm
  rcases hm with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl
  · exact nao_cai 0 3 (by decide) (hf 0 3 (by decide) (by decide))
  · exact nao_cai 0 3 (by decide) (hf 0 3 (by decide) (by decide))
  · exact nao_cai 1 0 (by decide) (hf 1 0 (by decide) (by decide))
  · exact nao_cai 2 0 (by decide) (hf 2 0 (by decide) (by decide))
  · exact nao_cai 2 1 (by decide) (hf 2 1 (by decide) (by decide))
  · exact nao_cai 1 0 (by decide) (hf 1 0 (by decide) (by decide))
  · exact nao_cai 4 1 (by decide) (hf 4 1 (by decide) (by decide))
  · exact nao_cai 4 2 (by decide) (hf 4 2 (by decide) (by decide))

/-- ★★★★ A MÉDIA DOS NOMES NÃO É A ORDEM: há uma fórmula (cinco letras, oito Nomes) em que a média
dos Nomes separa todas as letras (coordenada interior) e não é ordem fiel. A média de todos os
Nomes custa mais que um Nome e ainda assim não escolhe: a ordem fiel é de UM Nome. -/
theorem a_media_dos_nomes_nao_e_a_ordem :
    ∃ (φ : CNF 5) (w : Fin 5 → Bool),
      CoordenadaInterior (mediaDosNomes φ w) ∧ ¬ OrdemFiel φ w (mediaDosNomes φ w) :=
  ⟨formulaDaMedia, fun _ => false, a_media_separa_as_letras, a_media_nao_e_fiel⟩

/-! ## 4. A média com a cauda de betatgl -/

/-- A ordem fiel só vê a ordem da coordenada: multiplicar por uma constante positiva não muda nada. -/
theorem ordemFiel_escala (φ : CNF n) (w : Fin n → Bool) (z : Fin n → ℝ) (c : ℝ) (hc : 0 < c) :
    OrdemFiel φ w (fun i => c * z i) ↔ OrdemFiel φ w z := by
  unfold OrdemFiel
  constructor
  · intro h hs
    obtain ⟨s, hs0, hf⟩ := h hs
    exact ⟨s, hs0, fun i j hi hj => (mul_lt_mul_iff_right₀ hc).mp (hf i j hi hj)⟩
  · intro h hs
    obtain ⟨s, hs0, hf⟩ := h hs
    exact ⟨s, hs0, fun i j hi hj => (mul_lt_mul_iff_right₀ hc).mpr (hf i j hi hj)⟩

/-- [DEF] A média da mistura: peso `t` na palavra de partida `w` e peso `1 − t` na média dos Nomes.
A palavra de partida não discorda de si mesma em letra nenhuma. -/
noncomputable def mediaDaMistura (t : ℝ) (φ : CNF n) (w : Fin n → Bool) (i : Fin n) : ℝ :=
  t * (if w i ≠ w i then 1 else 0) + (1 - t) * mediaDosNomes φ w i

theorem mediaDaMistura_eq (t : ℝ) (φ : CNF n) (w : Fin n → Bool) :
    mediaDaMistura t φ w = fun i => (1 - t) * mediaDosNomes φ w i := by
  funext i
  simp [mediaDaMistura]

/-- ★★★ A MÉDIA COM A CAUDA DE BETATGL: depois de `k ≥ 1` passos, com a cauda `(1 − betatgl)ᵏ` na
palavra de partida e o resto na média dos Nomes, a coordenada lida separa as letras e NÃO é fiel na
fórmula da média. O passo de betatgl leva o peso para os Nomes, mas não escolhe entre eles. -/
theorem a_media_com_a_cauda_nao_e_a_ordem (betatgl : ℝ) (h0 : 0 < betatgl) (h1 : betatgl ≤ 1)
    (k : ℕ) (hk : 1 ≤ k) :
    CoordenadaInterior (mediaDaMistura ((1 - betatgl) ^ k) formulaDaMedia (fun _ => false)) ∧
      ¬ OrdemFiel formulaDaMedia (fun _ => false)
        (mediaDaMistura ((1 - betatgl) ^ k) formulaDaMedia (fun _ => false)) := by
  have hr0 : 0 ≤ 1 - betatgl := by linarith
  have hr1 : 1 - betatgl < 1 := by linarith
  have hp1 : (1 - betatgl) ^ k < 1 := pow_lt_one₀ hr0 hr1 (by omega)
  have hp0 : 0 ≤ (1 - betatgl) ^ k := pow_nonneg hr0 k
  have hc : 0 < 1 - (1 - betatgl) ^ k := by linarith
  have hc1 : 1 - (1 - betatgl) ^ k ≤ 1 := by linarith
  rw [mediaDaMistura_eq]
  refine ⟨⟨fun i => ⟨?_, ?_⟩, ?_⟩, ?_⟩
  · have := mediaDosNomes_nao_negativa formulaDaMedia (fun _ => false) i
    nlinarith
  · have h1' := (a_media_separa_as_letras.1 i).2
    have h0' := mediaDosNomes_nao_negativa formulaDaMedia (fun _ => false) i
    nlinarith
  · intro i j h
    exact a_media_separa_as_letras.2 (mul_left_cancel₀ hc.ne' h)
  · rw [ordemFiel_escala _ _ _ _ hc]
    exact a_media_nao_e_fiel

/-- ★★ Com um Nome mínimo, a média com a cauda de betatgl é fiel em todo passo `k ≥ 1`. -/
theorem com_um_nome_minimo_a_media_com_a_cauda_e_fiel (betatgl : ℝ) (h0 : 0 < betatgl)
    (h1 : betatgl ≤ 1) (k : ℕ) (hk : 1 ≤ k) (φ : CNF n) (w s : Fin n → Bool)
    (hs : custoCNF φ s = 0) (hmin : ∀ t, custoCNF φ t = 0 → ∀ i, w i ≠ s i → t i ≠ w i) :
    OrdemFiel φ w (mediaDaMistura ((1 - betatgl) ^ k) φ w) := by
  have hp1 : (1 - betatgl) ^ k < 1 := pow_lt_one₀ (by linarith) (by linarith) (by omega)
  have hc : 0 < 1 - (1 - betatgl) ^ k := by linarith
  rw [mediaDaMistura_eq, ordemFiel_escala _ _ _ _ hc]
  exact a_media_com_um_nome_minimo_e_fiel φ w s hs hmin

#print axioms mediaDosNomes_nao_negativa
#print axioms mediaDosNomes_no_maximo_um
#print axioms mem_nomesDe
#print axioms a_media_e_interior_se_separa
#print axioms a_media_com_um_nome_minimo_e_fiel
#print axioms com_um_nome_so_a_media_e_fiel
#print axioms os_nomes_em_bits
#print axioms a_palavra_em_bits
#print axioms os_nomes_da_formula_da_media
#print axioms as_contagens
#print axioms a_media_da_formula
#print axioms contagem_injetiva
#print axioms a_media_separa_as_letras
#print axioms nao_cai
#print axioms a_media_nao_e_fiel
#print axioms a_media_dos_nomes_nao_e_a_ordem
#print axioms ordemFiel_escala
#print axioms mediaDaMistura_eq
#print axioms a_media_com_a_cauda_nao_e_a_ordem
#print axioms com_um_nome_minimo_a_media_com_a_cauda_e_fiel

end TGLExt.AMediaDosNomes
