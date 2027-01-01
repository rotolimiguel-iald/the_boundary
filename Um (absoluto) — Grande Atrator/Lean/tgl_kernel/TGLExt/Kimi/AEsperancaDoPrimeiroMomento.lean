import TGLExt.AEsperancaCondicionalEAOrdemFiel
import TGLExt.AEsperancaEOIf

set_option autoImplicit false

/-!
# A esperança do primeiro momento

Fórmula funcional para a falha condicional de uma cláusula, sua especialização ao viés uniforme e
sua ponte com a esperança condicional Booleana de `AEsperancaEOIf`. A fórmula da cláusula não
enumera atribuições: literais lidos e falsos simplesmente não contribuem para o produto.

A ponte usa a pergunta Booleana que distingue as extensões da leitura: seu lado verdadeiro é o
conjunto das palavras que concordam com a palavra lida fora da lista de letras livres. Não há
identificação com uma célula Booleana arbitrária.

A classe de baixa esperança e sua testemunha são objetos puramente funcionais. Nada aqui constrói
uma TM2, calcula uma fração na fita ou afirma `AFronteira`.
-/

noncomputable section

namespace TGLExt.Kimi.AEsperancaDoPrimeiroMomento

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AEsperancaCondicionalEAOrdemFiel

variable {n : ℕ}

/-- O indicador real da falha de uma cláusula. -/
def falhaDaClausula (C : Clausula n) (y : Fin n → Bool) : ℝ :=
  if satisfeita C y = true then 0 else 1

/-- O indicador real da falha de um literal. -/
def falhaDoLiteral (l : Literal n) (y : Fin n → Bool) : ℝ :=
  if l.vale y = true then 0 else 1

/-- A probabilidade de um literal falhar quando sua letra `true` tem viés `p`. -/
def probabilidadeDeFalha (p : Fin n → ℝ) (l : Literal n) : ℝ :=
  if l.pos then 1 - p l.var else p l.var

/-- Há um literal lido, fora das letras livres, que já satisfaz a cláusula. -/
def letraLidaSatisfaz (C : Clausula n) (L : List (Fin n)) (x : Fin n → Bool) : Bool :=
  C.any (fun l => decide (l.var ∉ L) && l.vale x)

/-- O produto das probabilidades de falha somente sobre os literais ainda livres. -/
def produtoDasFalhasLivres (p : Fin n → ℝ) (C : Clausula n) (L : List (Fin n)) : ℝ :=
  ((C.filter (fun l => l.var ∈ L)).map (probabilidadeDeFalha p)).prod

/-- O viés uniforme, com `true` e `false` igualmente prováveis. -/
def viesUniforme : Fin n → ℝ := fun _ => 1 / 2

theorem letraLidaSatisfaz_eq_true (C : Clausula n) (L : List (Fin n)) (x : Fin n → Bool) :
    letraLidaSatisfaz C L x = true ↔ ∃ l ∈ C, l.var ∉ L ∧ l.vale x = true := by
  unfold letraLidaSatisfaz
  rw [List.any_eq_true]
  simp only [Bool.and_eq_true, decide_eq_true_eq]

theorem falhaDaClausula_cons (l : Literal n) (C : Clausula n) (y : Fin n → Bool) :
    falhaDaClausula (l :: C) y = falhaDoLiteral l y * falhaDaClausula C y := by
  cases hl : l.vale y <;> cases hC : satisfeita C y <;>
    simp [falhaDaClausula, falhaDoLiteral, satisfeita, hl]

theorem satisfeita_update_fora (C : Clausula n) (i : Fin n)
    (hi : i ∉ C.map Literal.var) (y : Fin n → Bool) (b : Bool) :
    satisfeita C (Function.update y i b) = satisfeita C y := by
  induction C with
  | nil => rfl
  | cons l C ih =>
      have hli : l.var ≠ i := by
        intro h
        exact hi (by simp [h])
      have hiC : i ∉ C.map Literal.var := by
        intro h
        exact hi (by simp [h])
      have hl : l.vale (Function.update y i b) = l.vale y := by
        simp [Literal.vale, Function.update_of_ne hli]
      simp only [satisfeita, List.any_cons]
      rw [hl]
      have htail := ih hiC
      unfold satisfeita at htail
      rw [htail]

theorem falhaDaClausula_update_fora (C : Clausula n) (i : Fin n)
    (hi : i ∉ C.map Literal.var) (y : Fin n → Bool) (b : Bool) :
    falhaDaClausula C (Function.update y i b) = falhaDaClausula C y := by
  unfold falhaDaClausula
  rw [satisfeita_update_fora C i hi y b]

/-- Um fator invariante pelas letras livres sai da esperança. -/
theorem espLivre_mul_fator_invariante (p : Fin n → ℝ) (c : (Fin n → Bool) → ℝ)
    (f : (Fin n → Bool) → ℝ) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool),
      (∀ y i b, i ∈ L → c (Function.update y i b) = c y) →
        espLivre p (fun y => c y * f y) L x = c x * espLivre p f L x := by
  intro L
  induction L with
  | nil =>
      intro x _
      simp only [espLivre_nil]
  | cons i L ih =>
      intro x hc
      simp only [a_torre]
      rw [ih (Function.update x i true) (fun y j b hj => hc y j b (List.mem_cons_of_mem i hj)),
        ih (Function.update x i false) (fun y j b hj => hc y j b (List.mem_cons_of_mem i hj)),
        hc x i true (List.mem_cons_self), hc x i false (List.mem_cons_self)]
      ring

/-- Atualizar uma letra fora da lista não muda a esperança de um observável que não a lê. -/
theorem espLivre_update_fora (p : Fin n → ℝ) (f : (Fin n → Bool) → ℝ) (i : Fin n) (b : Bool)
    (hf : ∀ y, f (Function.update y i b) = f y) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool), i ∉ L →
      espLivre p f L (Function.update x i b) = espLivre p f L x := by
  intro L
  induction L with
  | nil =>
      intro x _
      simp only [espLivre_nil]
      exact hf x
  | cons j L ih =>
      intro x hi
      have hiL : i ∉ L := fun h => hi (List.mem_cons_of_mem j h)
      have hji : j ≠ i := by
        intro h
        cases h
        exact hi List.mem_cons_self
      simp only [a_torre]
      rw [← Function.update_comm hji true b x, ← Function.update_comm hji false b x,
        ih (Function.update x j true) hiL, ih (Function.update x j false) hiL]

/-- A falha de um literal livre fatora contra um observável que não lê sua variável. -/
theorem espLivre_falha_literal_mul (p : Fin n → ℝ) (l : Literal n) (f : (Fin n → Bool) → ℝ)
    (hf : ∀ y b, f (Function.update y l.var b) = f y) :
    ∀ (L : List (Fin n)), L.Nodup → l.var ∈ L → ∀ (x : Fin n → Bool),
      espLivre p (fun y => falhaDoLiteral l y * f y) L x =
        probabilidadeDeFalha p l * espLivre p f L x := by
  intro L
  induction L with
  | nil => simp
  | cons i L ih =>
      intro hL hl x
      obtain ⟨hiL, hLL⟩ := List.nodup_cons.mp hL
      by_cases hli : l.var = i
      · subst i
        have hinv (b : Bool) : ∀ y j a, j ∈ L →
            falhaDoLiteral l (Function.update y j a) = falhaDoLiteral l y := by
          intro y j a hj
          have hjl : j ≠ l.var := by
            intro h
            exact hiL (h ▸ hj)
          simp [falhaDoLiteral, Literal.vale, Function.update_of_ne (Ne.symm hjl)]
        have ht := espLivre_mul_fator_invariante p (falhaDoLiteral l) f L
          (Function.update x l.var true) (hinv true)
        have hf' := espLivre_mul_fator_invariante p (falhaDoLiteral l) f L
          (Function.update x l.var false) (hinv false)
        have hut := espLivre_update_fora p f l.var true (fun y => hf y true) L x hiL
        have huf := espLivre_update_fora p f l.var false (fun y => hf y false) L x hiL
        simp only [a_torre]
        rw [ht, hf', hut, huf]
        cases hpos : l.pos <;>
          simp [probabilidadeDeFalha, falhaDoLiteral, Literal.vale, hpos]
        all_goals exact Or.inl (by ring)
      · have hlL : l.var ∈ L := by
          rcases List.mem_cons.mp hl with h | h
          · exact False.elim (hli h)
          · exact h
        simp only [a_torre]
        rw [ih hLL hlL (Function.update x i true), ih hLL hlL (Function.update x i false)]
        ring

/-- Fórmula algébrica da falha condicional; nenhuma positividade é necessária para esta igualdade. -/
theorem a_formula_da_falha_da_clausula (p : Fin n → ℝ) (C : Clausula n)
    (hC : (C.map Literal.var).Nodup) (L : List (Fin n)) (hL : L.Nodup) (x : Fin n → Bool) :
    espLivre p (falhaDaClausula C) L x =
      if letraLidaSatisfaz C L x = true then 0 else produtoDasFalhasLivres p C L := by
  induction C with
  | nil =>
      clear hL
      have hum : espLivre p (fun _ : Fin n → Bool => (1 : ℝ)) L x = 1 := by
        induction L generalizing x with
        | nil => simp only [espLivre_nil]
        | cons i L ih =>
            rw [a_torre, ih, ih]
            ring
      have hfun : falhaDaClausula ([] : Clausula n) = fun _ => (1 : ℝ) := by
        funext y
        simp [falhaDaClausula, satisfeita]
      rw [hfun, hum]
      simp [letraLidaSatisfaz, produtoDasFalhasLivres]
  | cons l C ih =>
      have hC' : (l.var :: C.map Literal.var).Nodup := by simpa using hC
      obtain ⟨hlC, hCC⟩ := List.nodup_cons.mp hC'
      have hf : ∀ y b, falhaDaClausula C (Function.update y l.var b) = falhaDaClausula C y :=
        fun y b => falhaDaClausula_update_fora C l.var hlC y b
      have hfun : falhaDaClausula (l :: C) =
          fun y => falhaDoLiteral l y * falhaDaClausula C y := by
        funext y
        exact falhaDaClausula_cons l C y
      by_cases hl : l.var ∈ L
      · rw [hfun, espLivre_falha_literal_mul p l (falhaDaClausula C) hf L hL hl x, ih hCC]
        have hread : letraLidaSatisfaz (l :: C) L x = letraLidaSatisfaz C L x := by
          simp [letraLidaSatisfaz, hl]
        rw [hread]
        by_cases hr : letraLidaSatisfaz C L x = true <;>
          simp [hr, produtoDasFalhasLivres, hl]
      · have hinv : ∀ y j b, j ∈ L →
            falhaDoLiteral l (Function.update y j b) = falhaDoLiteral l y := by
          intro y j b hj
          have hjl : j ≠ l.var := by
            intro h
            exact hl (h ▸ hj)
          simp [falhaDoLiteral, Literal.vale, Function.update_of_ne (Ne.symm hjl)]
        rw [hfun, espLivre_mul_fator_invariante p (falhaDoLiteral l) (falhaDaClausula C) L x hinv]
        cases hv : l.vale x with
        | false =>
            have hread : letraLidaSatisfaz (l :: C) L x = letraLidaSatisfaz C L x := by
              simp [letraLidaSatisfaz, hv]
            rw [hread, ih hCC]
            by_cases hr : letraLidaSatisfaz C L x = true <;>
              simp [hr, falhaDoLiteral, hv, produtoDasFalhasLivres, hl]
        | true =>
            have hread : letraLidaSatisfaz (l :: C) L x = true :=
              (letraLidaSatisfaz_eq_true (l :: C) L x).mpr
                ⟨l, List.mem_cons_self, hl, hv⟩
            simp [falhaDoLiteral, hv, hread]

/-- A fórmula da falha com hipóteses explícitas de viés estritamente positivo e não degenerado. -/
theorem a_esperanca_condicional_da_falha_da_clausula (p : Fin n → ℝ)
    (hp : ∀ i, 0 < p i ∧ p i < 1) (C : Clausula n) (hC : (C.map Literal.var).Nodup)
    (L : List (Fin n)) (hL : L.Nodup) (x : Fin n → Bool) :
    espLivre p (fun y => if satisfeita C y = true then (0 : ℝ) else 1) L x =
      if letraLidaSatisfaz C L x = true then 0 else produtoDasFalhasLivres p C L := by
  have _hp := hp
  exact a_formula_da_falha_da_clausula p C hC L hL x

theorem probabilidadeDeFalha_uniforme (l : Literal n) :
    probabilidadeDeFalha (viesUniforme : Fin n → ℝ) l = (2 : ℝ)⁻¹ := by
  cases hpos : l.pos <;> norm_num [probabilidadeDeFalha, viesUniforme, hpos]

theorem produtoDasFalhasLivres_uniforme (C : Clausula n) (L : List (Fin n)) :
    produtoDasFalhasLivres (viesUniforme : Fin n → ℝ) C L =
      ((2 : ℝ) ^ (C.filter (fun l => l.var ∈ L)).length)⁻¹ := by
  unfold produtoDasFalhasLivres
  have hfun : probabilidadeDeFalha (viesUniforme : Fin n → ℝ) = fun _ => (2 : ℝ)⁻¹ := by
    funext l
    exact probabilidadeDeFalha_uniforme l
  rw [hfun, List.map_const', List.prod_replicate, inv_pow]

/-- Com `k` literais livres, a falha uniforme é `2⁻ᵏ`; um literal lido que satisfaz zera a falha. -/
theorem a_falha_no_vies_uniforme (C : Clausula n) (hC : (C.map Literal.var).Nodup)
    (L : List (Fin n)) (hL : L.Nodup) (x : Fin n → Bool) (k : ℕ)
    (hk : (C.filter (fun l => l.var ∈ L)).length = k) :
    espLivre viesUniforme (fun y => if satisfeita C y = true then (0 : ℝ) else 1) L x =
      if letraLidaSatisfaz C L x = true then 0 else ((2 : ℝ) ^ k)⁻¹ := by
  change espLivre viesUniforme (falhaDaClausula C) L x = _
  rw [a_formula_da_falha_da_clausula (viesUniforme : Fin n → ℝ) C hC L hL x,
    produtoDasFalhasLivres_uniforme, hk]

/-! ## A ponte com a esperança condicional dada por um `if` -/

/-- Os valores permitidos: todos nas letras livres e somente o valor lido nas demais. -/
def valoresDasExtensoes (L : List (Fin n)) (x : Fin n → Bool) : Fin n → Finset Bool :=
  fun j => if j ∈ L then Finset.univ else {x j}

/-- O conjunto finito das extensões da leitura `x` nas letras de `L`. -/
def extensoes (L : List (Fin n)) (x : Fin n → Bool) : Finset (Fin n → Bool) :=
  Fintype.piFinset (valoresDasExtensoes L x)

/-- Concordar com a palavra lida em toda letra que não é livre. -/
def concordaFora (L : List (Fin n)) (x y : Fin n → Bool) : Prop :=
  ∀ j, j ∉ L → y j = x j

/-- A pergunta Booleana cuja célula verdadeira é o conjunto das extensões. -/
def perguntaDasExtensoes (L : List (Fin n)) (x : Fin n → Bool) : (Fin n → Bool) → Bool := by
  classical
  exact fun y => decide (concordaFora L x y)

theorem card_extensoes_independe_da_leitura (L : List (Fin n)) (x y : Fin n → Bool) :
    (extensoes L x).card = (extensoes L y).card := by
  classical
  unfold extensoes
  rw [Fintype.card_piFinset, Fintype.card_piFinset]
  apply Finset.prod_congr rfl
  intro j _
  by_cases hj : j ∈ L <;> simp [valoresDasExtensoes, hj]

theorem card_extensoes_pos (L : List (Fin n)) (x : Fin n → Bool) : 0 < (extensoes L x).card := by
  apply Finset.card_pos.mpr
  refine ⟨x, Fintype.mem_piFinset.mpr ?_⟩
  intro j
  by_cases hj : j ∈ L <;> simp [valoresDasExtensoes, hj]

/-- A soma nas extensões é o cardinal vezes a esperança uniforme letra a letra. -/
theorem soma_extensoes_eq_card_mul_espLivre (f : (Fin n → Bool) → ℝ) :
    ∀ (L : List (Fin n)), L.Nodup → ∀ (x : Fin n → Bool),
      (∑ y ∈ extensoes L x, f y) =
        ((extensoes L x).card : ℝ) * espLivre viesUniforme f L x := by
  intro L
  induction L with
  | nil =>
      intro _ x
      have hv : valoresDasExtensoes ([] : List (Fin n)) x = fun j => {x j} := by
        funext j
        simp [valoresDasExtensoes]
      have he : extensoes ([] : List (Fin n)) x = {x} := by
        unfold extensoes
        rw [hv, Fintype.piFinset_singleton]
      rw [he]
      simp [espLivre_nil]
  | cons i L ih =>
      intro hL x
      obtain ⟨hiL, hLL⟩ := List.nodup_cons.mp hL
      have hvalores (b : Bool) :
          Function.update (valoresDasExtensoes (i :: L) x) i {b} =
            valoresDasExtensoes L (Function.update x i b) := by
        funext j
        by_cases hji : j = i
        · subst j
          simp [valoresDasExtensoes, hiL]
        · by_cases hjL : j ∈ L <;> simp [valoresDasExtensoes, hji, hjL]
      have hfibra (b : Bool) :
          {y ∈ extensoes (i :: L) x | y i = b} = extensoes L (Function.update x i b) := by
        unfold extensoes
        rw [← hvalores b]
        exact (Fintype.piFinset_update_singleton_eq_filter_piFinset_eq
          (valoresDasExtensoes (i :: L) x) i (by simp [valoresDasExtensoes])).symm
      have hsplit (g : (Fin n → Bool) → ℝ) :
          (∑ y ∈ extensoes (i :: L) x, g y) =
            (∑ y ∈ extensoes L (Function.update x i true), g y) +
              ∑ y ∈ extensoes L (Function.update x i false), g y := by
        have h := Finset.sum_fiberwise (extensoes (i :: L) x) (fun y => y i) g
        rw [Fintype.sum_bool, hfibra true, hfibra false] at h
        exact h.symm
      have hcard := hsplit (fun _ => (1 : ℝ))
      simp only [Finset.sum_const, nsmul_eq_mul, mul_one] at hcard
      rw [hsplit f, a_torre, ih hLL (Function.update x i true),
        ih hLL (Function.update x i false), hcard,
        card_extensoes_independe_da_leitura L (Function.update x i true)
          (Function.update x i false)]
      simp only [viesUniforme]
      ring

/-- `espLivre` uniforme é a média exata no conjunto das extensões. -/
theorem espLivre_eq_media_extensoes (f : (Fin n → Bool) → ℝ) (L : List (Fin n))
    (hL : L.Nodup) (x : Fin n → Bool) :
    espLivre viesUniforme f L x =
      (∑ y ∈ extensoes L x, f y) / ((extensoes L x).card : ℝ) := by
  have hc : ((extensoes L x).card : ℝ) ≠ 0 := by
    exact_mod_cast (card_extensoes_pos L x).ne'
  apply (eq_div_iff hc).mpr
  rw [mul_comm]
  exact (soma_extensoes_eq_card_mul_espLivre f L hL x).symm

theorem perguntaDasExtensoes_self (L : List (Fin n)) (x : Fin n → Bool) :
    perguntaDasExtensoes L x x = true := by
  simp [perguntaDasExtensoes, concordaFora]

theorem cela_da_pergunta_e_as_extensoes (L : List (Fin n)) (x : Fin n → Bool) :
    TGLExt.AEsperancaEOIf.cela (perguntaDasExtensoes L x) true = extensoes L x := by
  ext y
  rw [TGLExt.AEsperancaEOIf.mem_cela]
  have hquestion : perguntaDasExtensoes L x y = true ↔ concordaFora L x y := by
    simp [perguntaDasExtensoes]
  rw [hquestion]
  unfold extensoes
  rw [Fintype.mem_piFinset]
  constructor
  · intro h j
    by_cases hj : j ∈ L
    · simp [valoresDasExtensoes, hj]
    · simp [valoresDasExtensoes, hj, h j hj]
  · intro h j hj
    have hy := h j
    simpa [valoresDasExtensoes, hj] using hy

/-- Ponte exata: a célula verdadeira do `if` é precisamente o conjunto das extensões de `x`. -/
theorem a_ponte_espLivre_esperancaCondicional (f : (Fin n → Bool) → ℝ)
    (L : List (Fin n)) (hL : L.Nodup) (x : Fin n → Bool) :
    TGLExt.AEsperancaEOIf.esperancaCondicional (perguntaDasExtensoes L x) f x =
      espLivre viesUniforme f L x := by
  unfold TGLExt.AEsperancaEOIf.esperancaCondicional
  rw [perguntaDasExtensoes_self]
  unfold TGLExt.AEsperancaEOIf.mediaNaCela
  rw [cela_da_pergunta_e_as_extensoes]
  exact (espLivre_eq_media_extensoes f L hL x).symm

/-! ## A testemunha funcional na classe de baixa esperança -/

/-- A classe de fórmulas cuja esperança condicional do custo é menor que um. -/
def BaixaEsperanca (p : Fin n → ℝ) (φ : CNF n) (L : List (Fin n)) (x : Fin n → Bool) : Prop :=
  espLivre p (fun y => (custoCNF φ y : ℝ)) L x < 1

/-- A definição de baixa esperança equivale à cota sobre a soma das falhas cláusula a cláusula. -/
theorem a_baixa_esperanca_e_a_soma_das_falhas (p : Fin n → ℝ) (φ : CNF n)
    (L : List (Fin n)) (x : Fin n → Bool) :
    BaixaEsperanca p φ L x ↔
      (φ.map (fun C => espLivre p (falhaDaClausula C) L x)).sum < 1 := by
  unfold BaixaEsperanca
  rw [a_esperanca_do_custo_compoe_clausula_a_clausula]
  rfl

/-- A testemunha funcional: o caminho que sempre escolhe o ramo de menor esperança do custo. -/
def testemunhaDaBaixaEsperanca (p : Fin n → ℝ) (φ : CNF n) (L : List (Fin n))
    (x : Fin n → Bool) : Fin n → Bool :=
  caminhoBaixo p (fun y => (custoCNF φ y : ℝ)) L x

/-- Na classe de baixa esperança, a testemunha funcional tem custo zero. -/
theorem a_testemunha_funcional_da_baixa_esperanca (p : Fin n → ℝ)
    (hp : ∀ i, 0 ≤ p i ∧ p i ≤ 1) (φ : CNF n) (L : List (Fin n)) (x : Fin n → Bool)
    (h : BaixaEsperanca p φ L x) : custoCNF φ (testemunhaDaBaixaEsperanca p φ L x) = 0 := by
  exact abaixo_de_um_o_caminho_acha_o_nome p hp φ L x h

#print axioms a_esperanca_condicional_da_falha_da_clausula
#print axioms a_falha_no_vies_uniforme
#print axioms a_ponte_espLivre_esperancaCondicional
#print axioms a_testemunha_funcional_da_baixa_esperanca

end TGLExt.Kimi.AEsperancaDoPrimeiroMomento
