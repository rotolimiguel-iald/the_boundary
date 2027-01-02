import TGLExt.AOrdemFielDiscreta

set_option autoImplicit false

/-!
# O preço da ordem fiel em bits (v422, candidato, 31/12/2026)

A ordem fiel (`TGLExt.AOrdemFielEOsCortes.OrdemFiel`, e a lista de
`TGLExt.AOrdemFielDiscreta.OrdemFielDiscreta`) põe toda letra em que a palavra `w` discorda de um
Nome acima de toda letra em que concorda. Com ela, `n + 1` conferências decidem. Este módulo mede,
sem máquina e sem hipótese, **quanto a fonte da ordem precisa trazer da fórmula**.

**Teoremas.**

1. `toda_palavra_e_nome_unico`: toda palavra `s` é o Nome único da fórmula `formulaDoNome s`
   (uma cláusula unitária por letra).
2. ★★ `a_cobertura_custa_dois_a_n`: se cada palavra está entre os candidatos da dica que a leitura
   dá dela, `dicas · candidatos ≥ 2ⁿ`.
3. ★★★ `o_que_a_leitura_nao_traz_a_conferencia_paga`: uma leitura `R` da fórmula e uma conferência
   de no máximo `c` palavras por dica que sempre acha um Nome quando há Nome obrigam
   `|valores de R nas fórmulas de Nome único| · c ≥ 2ⁿ`.
4. ★★★★ `o_preco_da_ordem_em_bits`: todo produtor de ordens fiéis (palavra e coordenada) toma pelo
   menos `2ⁿ/(n+1)` valores distintos já nas fórmulas de Nome único: a ordem carrega pelo menos
   `n − log₂(n+1)` bits; é o Nome menos o corte. `o_preco_da_lista_em_bits`: o mesmo para listas
   de no máximo `L` letras, com `L + 1` no lugar de `n + 1`.
5. ★★★ `nenhuma_ordem_fixa_serve`: para `n ≥ 2`, nenhuma palavra e coordenada fixas (uma convenção
   que só vê o número de letras, como o eco) são fiéis a toda fórmula.
6. ★★★ `poucas_leituras_nao_dao_a_ordem`: uma regra que só lê uma leitura com menos de `2ⁿ/(n+1)`
   valores erra em alguma fórmula.
7. ★★★★ `fidelidade_vezes_conferencia`: a ordem quase fiel com `t` erros
   (`OrdemQuaseFiel`, o Nome a distância de Hamming `≤ t` de um corte) obriga
   `valores · (n + 1) · volume(n, t) ≥ 2ⁿ`. O que a coordenada erra, a conferência paga.

**A parede.** Nada aqui fala de tempo: uma fonte de tempo polinomial pode tomar `2ⁿ` valores. O
que fica provado é o tamanho do que a fonte tem de tirar da fórmula: quase todo o Nome. Na fita,
escrever a ordem fiel é `AFronteira` (`TGLExt.AConferenciaIncremental`,
`a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao`). `AFronteira` segue [OPEN].
-/

namespace TGLExt.OPrecoDaOrdemEmBits

open TGLExt.TraducaoTuring TGLExt.AOrdemFielEOsCortes TGLExt.AOrdemFielDiscreta

variable {n : ℕ}

/-! ## 1. A fórmula de um Nome -/

/-- [DEF] A fórmula que escreve a palavra `s`: uma cláusula unitária por letra. -/
def formulaDoNome (s : Fin n → Bool) : CNF n :=
  (List.finRange n).map fun i => [(⟨i, s i⟩ : Literal n)]

/-- A fórmula do Nome `s` tem exatamente um Nome: `s`. -/
theorem formulaDoNome_custo_zero (s x : Fin n → Bool) :
    custoCNF (formulaDoNome s) x = 0 ↔ x = s := by
  rw [custoCNF_zero_sse]
  constructor
  · intro h
    funext i
    have hi := h [⟨i, s i⟩] (List.mem_map.mpr ⟨i, List.mem_finRange i, rfl⟩)
    simpa [satisfeita, Literal.vale] using hi
  · rintro rfl C hC
    obtain ⟨i, -, rfl⟩ := List.mem_map.mp hC
    simp [satisfeita, Literal.vale]

theorem formulaDoNome_SAT (s : Fin n → Bool) : SAT (formulaDoNome s) :=
  ⟨s, (custoCNF_zero_sse _ _).mp ((formulaDoNome_custo_zero s s).mpr rfl)⟩

/-- ★ Toda palavra é o Nome único de alguma fórmula. -/
theorem toda_palavra_e_nome_unico (s : Fin n → Bool) :
    ∃ φ : CNF n, SAT φ ∧ ∀ x, custoCNF φ x = 0 ↔ x = s :=
  ⟨formulaDoNome s, formulaDoNome_SAT s, formulaDoNome_custo_zero s⟩

/-! ## 2. A cobertura -/

/-- ★★ A cobertura custa 2ⁿ: se cada palavra está entre os candidatos da dica que a leitura dá dela,
o número de dicas vezes o número de candidatos por dica é pelo menos `2 ^ n`. -/
theorem a_cobertura_custa_dois_a_n {H : Type*} [DecidableEq H] (leitura : (Fin n → Bool) → H)
    (candidatos : H → Finset (Fin n → Bool)) (c : ℕ) (hc : ∀ h, (candidatos h).card ≤ c)
    (hcobre : ∀ s, s ∈ candidatos (leitura s)) :
    2 ^ n ≤ (Finset.univ.image leitura).card * c := by
  classical
  have hsub : (Finset.univ : Finset (Fin n → Bool)) ⊆
      (Finset.univ.image leitura).biUnion candidatos := by
    intro s _
    exact Finset.mem_biUnion.mpr ⟨leitura s, Finset.mem_image_of_mem _ (Finset.mem_univ s),
      hcobre s⟩
  have h1 := Finset.card_le_card hsub
  have h2 := Finset.card_biUnion_le_card_mul (Finset.univ.image leitura) candidatos c
    (fun h _ => hc h)
  have hcard : (Finset.univ : Finset (Fin n → Bool)).card = 2 ^ n := by simp
  omega

/-- ★★★ O QUE A LEITURA NÃO TRAZ, A CONFERÊNCIA PAGA: uma leitura `R` da fórmula e uma conferência
que, a partir da dica `R φ`, testa no máximo `c` palavras e sempre acha um Nome quando há Nome.
Então, já nas fórmulas de Nome único, a leitura toma tantos valores que `valores · c ≥ 2ⁿ`. -/
theorem o_que_a_leitura_nao_traz_a_conferencia_paga {H : Type*} [DecidableEq H] (R : CNF n → H)
    (candidatos : H → Finset (Fin n → Bool)) (c : ℕ) (hc : ∀ h, (candidatos h).card ≤ c)
    (hacha : ∀ φ, SAT φ → ∃ s ∈ candidatos (R φ), custoCNF φ s = 0) :
    2 ^ n ≤ (Finset.univ.image (fun s => R (formulaDoNome s))).card * c := by
  apply a_cobertura_custa_dois_a_n (fun s => R (formulaDoNome s)) candidatos c hc
  intro s
  obtain ⟨t, ht, h0⟩ := hacha (formulaDoNome s) (formulaDoNome_SAT s)
  rw [(formulaDoNome_custo_zero s t).mp h0] at ht
  exact ht

/-! ## 3. O preço da ordem fiel em bits -/

/-- [DEF] Os candidatos de uma ordem `(w, z)`: as `n + 1` palavras cortadas. -/
noncomputable def osCortes (o : (Fin n → Bool) × (Fin n → ℝ)) : Finset (Fin n → Bool) :=
  Finset.univ.image (cortada o.1 o.2)

theorem osCortes_card (o : (Fin n → Bool) × (Fin n → ℝ)) : (osCortes o).card ≤ n + 1 := by
  calc (osCortes o).card ≤ (Finset.univ : Finset (Option (Fin n))).card := Finset.card_image_le
    _ = n + 1 := by simp

open Classical in
/-- ★★★★ O PREÇO DA ORDEM EM BITS: um produtor de ordens fiéis (palavra e coordenada) para toda
fórmula de `n` letras toma pelo menos `2ⁿ/(n+1)` valores distintos, já nas fórmulas de Nome único.
A ordem carrega pelo menos `n − log₂(n+1)` bits: é o Nome menos o corte. -/
theorem o_preco_da_ordem_em_bits (P : CNF n → (Fin n → Bool) × (Fin n → ℝ))
    (hP : ∀ φ, OrdemFiel φ (P φ).1 (P φ).2) :
    2 ^ n ≤ (Finset.univ.image (fun s => P (formulaDoNome s))).card * (n + 1) := by
  apply o_que_a_leitura_nao_traz_a_conferencia_paga P osCortes (n + 1) osCortes_card
  intro φ hs
  obtain ⟨t, ht0, hf⟩ := hP φ hs
  obtain ⟨m, hm⟩ := o_nome_esta_entre_os_cortes t _ _ hf
  exact ⟨t, Finset.mem_image.mpr ⟨m, Finset.mem_univ _, hm⟩, ht0⟩

/-- [DEF] Os candidatos de uma lista `(w, σ)` com no máximo `L` letras: as `L + 1` palavras
cortadas. -/
def osCortesDaLista (L : ℕ) (o : (Fin n → Bool) × List (Fin n)) : Finset (Fin n → Bool) :=
  (Finset.range (L + 1)).image (inverteAsPrimeiras o.1 o.2)

theorem osCortesDaLista_card (L : ℕ) (o : (Fin n → Bool) × List (Fin n)) :
    (osCortesDaLista L o).card ≤ L + 1 := by
  calc (osCortesDaLista L o).card ≤ (Finset.range (L + 1)).card := Finset.card_image_le
    _ = L + 1 := Finset.card_range _

open Classical in
/-- ★★★ O preço da lista em bits: um produtor de listas fiéis com no máximo `L` letras toma pelo
menos `2ⁿ/(L+1)` valores distintos nas fórmulas de Nome único. -/
theorem o_preco_da_lista_em_bits (L : ℕ) (P : CNF n → (Fin n → Bool) × List (Fin n))
    (hL : ∀ φ, (P φ).2.length ≤ L) (hP : ∀ φ, OrdemFielDiscreta φ (P φ).1 (P φ).2) :
    2 ^ n ≤ (Finset.univ.image (fun s => P (formulaDoNome s))).card * (L + 1) := by
  apply o_que_a_leitura_nao_traz_a_conferencia_paga P (osCortesDaLista L) (L + 1)
    (osCortesDaLista_card L)
  intro φ hs
  obtain ⟨t, ht0, k, hk, rfl⟩ := hP φ hs
  exact ⟨_, Finset.mem_image.mpr ⟨k, Finset.mem_range.mpr (Nat.lt_succ_of_le (hk.trans (hL φ))),
    rfl⟩, ht0⟩

/-- Para `n ≥ 2`, `n + 1 < 2ⁿ`. -/
theorem mais_um_abaixo_de_dois_a_n (hn : 2 ≤ n) : n + 1 < 2 ^ n := by
  induction n, hn using Nat.le_induction with
  | base => norm_num
  | succ k hk ih =>
    rw [pow_succ]
    omega

/-- ★★★ Nenhuma ordem fixa serve a toda fórmula: para `n ≥ 2`, toda palavra `w` e toda coordenada
`z` erram em alguma fórmula. Uma convenção que não lê a fórmula (só o número de letras, como o eco)
não dá a ordem fiel. -/
theorem nenhuma_ordem_fixa_serve (hn : 2 ≤ n) (w : Fin n → Bool) (z : Fin n → ℝ) :
    ∃ φ : CNF n, ¬ OrdemFiel φ w z := by
  classical
  by_contra h
  push Not at h
  have hb := o_preco_da_ordem_em_bits (fun _ => (w, z)) h
  have hcard : (Finset.univ.image (fun _ : Fin n → Bool => (w, z))).card = 1 := by
    rw [Finset.card_eq_one]
    exact ⟨(w, z), by
      ext o
      simp only [Finset.mem_image, Finset.mem_univ, true_and, Finset.mem_singleton]
      exact ⟨fun ⟨_, h⟩ => h.symm, fun h => ⟨fun _ => false, h.symm⟩⟩⟩
  rw [hcard, one_mul] at hb
  exact absurd hb (not_le.mpr (mais_um_abaixo_de_dois_a_n hn))

/-- ★★★ A parede das poucas leituras: se a leitura `R` toma menos de `2ⁿ/(n+1)` valores nas
fórmulas de Nome único, nenhuma regra que lê só `R φ` escreve uma ordem fiel para toda fórmula. -/
theorem poucas_leituras_nao_dao_a_ordem {H : Type*} [DecidableEq H] (R : CNF n → H)
    (hR : (Finset.univ.image (fun s => R (formulaDoNome s))).card * (n + 1) < 2 ^ n)
    (g : H → (Fin n → Bool) × (Fin n → ℝ)) :
    ∃ φ : CNF n, ¬ OrdemFiel φ (g (R φ)).1 (g (R φ)).2 := by
  by_contra h
  push Not at h
  have hb := o_que_a_leitura_nao_traz_a_conferencia_paga R (fun x => osCortes (g x)) (n + 1)
    (fun x => osCortes_card (g x)) (fun φ hs => by
      obtain ⟨t, ht0, hf⟩ := h φ hs
      obtain ⟨m, hm⟩ := o_nome_esta_entre_os_cortes t _ _ hf
      exact ⟨t, Finset.mem_image.mpr ⟨m, Finset.mem_univ _, hm⟩, ht0⟩)
  omega

/-! ## 5. A ordem quase fiel: o que a coordenada erra, a conferência paga -/

/-- [DEF] A bola de raio `t` em volta da palavra `y` (distância de Hamming). -/
def bola (y : Fin n → Bool) (t : ℕ) : Finset (Fin n → Bool) :=
  Finset.univ.filter fun x => hammingDist x y ≤ t

/-- [DEF] O volume da bola de raio `t` em `n` letras. -/
def volume (n t : ℕ) : ℕ := (bola (fun _ : Fin n => false) t).card

theorem hammingDist_xor (x y : Fin n → Bool) :
    hammingDist (fun i => xor (x i) (y i)) (fun _ => false) = hammingDist x y := by
  unfold hammingDist
  congr 1
  ext i
  simp only [Finset.mem_filter, Finset.mem_univ, true_and]
  cases x i <;> cases y i <;> simp

/-- Toda bola de raio `t` tem o mesmo volume. -/
theorem bola_card (y : Fin n → Bool) (t : ℕ) : (bola y t).card = volume n t := by
  unfold volume
  apply Finset.card_nbij' (fun x i => xor (x i) (y i)) (fun x i => xor (x i) (y i))
  · intro x hx
    simp only [bola, Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_setOf_eq] at hx ⊢
    rw [hammingDist_xor]
    exact hx
  · intro x hx
    simp only [bola, Finset.coe_filter, Finset.mem_univ, true_and, Set.mem_setOf_eq] at hx ⊢
    have h : hammingDist (fun i => xor (x i) (y i)) y = hammingDist x (fun _ => false) := by
      unfold hammingDist
      congr 1
      ext i
      simp only [Finset.mem_filter, Finset.mem_univ, true_and]
      cases x i <;> cases y i <;> simp
    rw [h]
    exact hx
  · intro x _
    funext i
    simp only [Bool.xor_assoc, Bool.xor_self, Bool.xor_false]
  · intro x _
    funext i
    simp only [Bool.xor_assoc, Bool.xor_self, Bool.xor_false]

/-- [DEF] Ordem quase fiel com `t` erros: se há Nome, algum Nome está a distância no máximo `t`
de uma das `n + 1` palavras cortadas. -/
def OrdemQuaseFiel (φ : CNF n) (w : Fin n → Bool) (z : Fin n → ℝ) (t : ℕ) : Prop :=
  SAT φ → ∃ s, custoCNF φ s = 0 ∧ ∃ m, hammingDist (cortada w z m) s ≤ t

/-- A ordem fiel é a ordem quase fiel sem erro. -/
theorem a_ordem_fiel_e_quase_fiel_sem_erro (φ : CNF n) (w : Fin n → Bool) (z : Fin n → ℝ)
    (h : OrdemFiel φ w z) : OrdemQuaseFiel φ w z 0 := by
  intro hs
  obtain ⟨s, hs0, hf⟩ := h hs
  obtain ⟨m, hm⟩ := o_nome_esta_entre_os_cortes s w z hf
  exact ⟨s, hs0, m, by rw [hm, hammingDist_self]⟩

/-- [DEF] Os candidatos da ordem com `t` erros: as bolas de raio `t` em volta dos cortes. -/
noncomputable def osCortesComErros (t : ℕ) (o : (Fin n → Bool) × (Fin n → ℝ)) :
    Finset (Fin n → Bool) :=
  (osCortes o).biUnion fun c => bola c t

theorem osCortesComErros_card (t : ℕ) (o : (Fin n → Bool) × (Fin n → ℝ)) :
    (osCortesComErros t o).card ≤ (n + 1) * volume n t := by
  calc (osCortesComErros t o).card ≤ (osCortes o).card * volume n t :=
        Finset.card_biUnion_le_card_mul _ _ _ (fun c _ => (bola_card c t).le)
    _ ≤ (n + 1) * volume n t := Nat.mul_le_mul_right _ (osCortes_card o)

open Classical in
/-- ★★★★ FIDELIDADE VEZES CONFERÊNCIA: um produtor de ordens quase fiéis com `t` erros toma, nas
fórmulas de Nome único, tantos valores que `valores · (n + 1) · volume(n, t) ≥ 2ⁿ`. O que a
coordenada erra, a conferência paga: cada erro admitido multiplica as palavras a conferir pelo
volume da bola e divide na mesma razão o que a leitura precisa trazer. -/
theorem fidelidade_vezes_conferencia (t : ℕ) (P : CNF n → (Fin n → Bool) × (Fin n → ℝ))
    (hP : ∀ φ, OrdemQuaseFiel φ (P φ).1 (P φ).2 t) :
    2 ^ n ≤ (Finset.univ.image (fun s => P (formulaDoNome s))).card * ((n + 1) * volume n t) := by
  apply o_que_a_leitura_nao_traz_a_conferencia_paga P (osCortesComErros t) _
    (osCortesComErros_card t)
  intro φ hs
  obtain ⟨s, hs0, m, hm⟩ := hP φ hs
  refine ⟨s, Finset.mem_biUnion.mpr ⟨cortada (P φ).1 (P φ).2 m,
    Finset.mem_image.mpr ⟨m, Finset.mem_univ _, rfl⟩, ?_⟩, hs0⟩
  simp only [bola, Finset.mem_filter, Finset.mem_univ, true_and]
  rw [hammingDist_comm]
  exact hm

#print axioms formulaDoNome_custo_zero
#print axioms formulaDoNome_SAT
#print axioms toda_palavra_e_nome_unico
#print axioms a_cobertura_custa_dois_a_n
#print axioms o_que_a_leitura_nao_traz_a_conferencia_paga
#print axioms osCortes_card
#print axioms o_preco_da_ordem_em_bits
#print axioms osCortesDaLista_card
#print axioms o_preco_da_lista_em_bits
#print axioms mais_um_abaixo_de_dois_a_n
#print axioms nenhuma_ordem_fixa_serve
#print axioms poucas_leituras_nao_dao_a_ordem
#print axioms hammingDist_xor
#print axioms bola_card
#print axioms a_ordem_fiel_e_quase_fiel_sem_erro
#print axioms osCortesComErros_card
#print axioms fidelidade_vezes_conferencia

end TGLExt.OPrecoDaOrdemEmBits
