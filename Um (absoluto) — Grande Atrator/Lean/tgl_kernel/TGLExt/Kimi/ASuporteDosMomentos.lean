import TGLExt.Kimi.ATorreDosMomentos
import TGLExt.Kimi.AFracaoDiadicaDoCusto

set_option autoImplicit false

/-!
# O suporte dos momentos

Um momento de inclusão–exclusão indexado por um conjunto finito `D` de cláusulas é o indicador de
falha conjunta de todas elas. `suporteDasClausulas D` reúne canonicamente os literais que ocorrem
em alguma cláusula de `D`. Assim, o produto das falhas é exatamente a falha dessa única cláusula,
sem qualquer hipótese de independência ou de suportes disjuntos.

A união canônica não altera a semântica: repetições do mesmo par variável–sinal são irrelevantes
para `satisfeita`, e sinais complementares continuam presentes. A normalização de
`AFracaoDiadicaDoCusto` trata leituras, literais lidos e falsos, duplicatas e complementares; sua
contribuição usa o número de variáveis livres **distintas** do suporte.

Estas identidades removem somente um obstáculo algébrico na análise dos momentos. Elas não reduzem
o número de momentos, não constroem uma TM2 polinomial e não afirmam `AFronteira` nem `P = NP`.
-/

noncomputable section

namespace TGLExt.Kimi.ASuporteDosMomentos

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.ATorreDosMomentos
open TGLExt.Kimi.AFracaoDiadicaDoCusto

variable {n : ℕ}

/-- Igualdade decidível computável de literais, usada nos exemplos finitos. -/
local instance decEqLiteralComputavel (n : ℕ) : DecidableEq (Literal n)
  | ⟨i, b⟩, ⟨j, c⟩ =>
      if h : i = j ∧ b = c then
        isTrue (by obtain ⟨rfl, rfl⟩ := h; rfl)
      else
        isFalse (by intro heq; cases heq; exact h ⟨rfl, rfl⟩)

/-- Todos os pares variável–sinal, numa ordem canônica. -/
def literaisDoSuporte : List (Literal n) :=
  (List.finRange n).flatMap fun i => [⟨i, false⟩, ⟨i, true⟩]

/-- A união canônica dos literais das cláusulas de um conjunto finito. -/
def suporteDasClausulas (D : Finset (Clausula n)) : Clausula n :=
  literaisDoSuporte.filter fun l => decide (∃ C ∈ D, l ∈ C)

/-- A cláusula suporte de duas cláusulas é a união canônica de seus literais. -/
def clausulaSuporte (C E : Clausula n) : Clausula n :=
  suporteDasClausulas {C, E}

/-- O numerador diádico do momento é a contribuição normalizada de sua cláusula suporte. -/
def contribuicaoDoMomento (D : Finset (Clausula n)) (L : List (Fin n))
    (x : Fin n → Bool) : ℕ :=
  contribuicaoDaClausula (suporteDasClausulas D) L x

theorem mem_literaisDoSuporte (l : Literal n) : l ∈ (literaisDoSuporte : List (Literal n)) := by
  rcases l with ⟨i, pos⟩
  apply List.mem_flatMap.mpr
  refine ⟨i, List.mem_finRange i, ?_⟩
  cases pos <;> simp

/-- Um literal está no suporte exatamente quando ocorre em alguma cláusula de `D`. -/
theorem mem_suporteDasClausulas (D : Finset (Clausula n)) (l : Literal n) :
    l ∈ suporteDasClausulas D ↔ ∃ C ∈ D, l ∈ C := by
  simp only [suporteDasClausulas, List.mem_filter, decide_eq_true_eq]
  exact and_iff_right (mem_literaisDoSuporte l)

/-- A cláusula suporte é satisfeita exatamente quando alguma cláusula de `D` é satisfeita. -/
theorem satisfeita_suporteDasClausulas (D : Finset (Clausula n)) (y : Fin n → Bool) :
    satisfeita (suporteDasClausulas D) y = true ↔ ∃ C ∈ D, satisfeita C y = true := by
  constructor
  · intro h
    obtain ⟨l, hl, hly⟩ := List.any_eq_true.mp h
    obtain ⟨C, hCD, hlC⟩ := (mem_suporteDasClausulas D l).mp hl
    exact ⟨C, hCD, List.any_eq_true.mpr ⟨l, hlC, hly⟩⟩
  · rintro ⟨C, hCD, hC⟩
    obtain ⟨l, hlC, hly⟩ := List.any_eq_true.mp hC
    exact List.any_eq_true.mpr ⟨l, (mem_suporteDasClausulas D l).mpr ⟨C, hCD, hlC⟩, hly⟩

/-- O produto das falhas conjuntas é a falha da única cláusula suporte, ponto a ponto. -/
theorem o_produto_das_falhas_e_a_falha_do_suporte (D : Finset (Clausula n))
    (y : Fin n → Bool) :
    (∏ C ∈ D, falhaDaClausula C y) = falhaDaClausula (suporteDasClausulas D) y := by
  by_cases hs : satisfeita (suporteDasClausulas D) y = true
  · obtain ⟨C, hCD, hC⟩ := (satisfeita_suporteDasClausulas D y).mp hs
    rw [falhaDaClausula, if_pos hs]
    exact Finset.prod_eq_zero hCD (by simp [falhaDaClausula, hC])
  · rw [falhaDaClausula, if_neg hs]
    apply Finset.prod_eq_one
    intro C hCD
    have hC : satisfeita C y ≠ true := by
      intro hC
      exact hs ((satisfeita_suporteDasClausulas D y).mpr ⟨C, hCD, hC⟩)
    simp [falhaDaClausula, hC]

/-- Para qualquer viés, a esperança do momento é a esperança da falha do suporte. -/
theorem a_esperanca_do_momento_e_a_falha_do_suporte (p : Fin n → ℝ)
    (D : Finset (Clausula n)) (L : List (Fin n)) (x : Fin n → Bool) :
    espLivre p (fun y => ∏ C ∈ D, falhaDaClausula C y) L x =
      espLivre p (falhaDaClausula (suporteDasClausulas D)) L x := by
  have hfun : (fun y => ∏ C ∈ D, falhaDaClausula C y) =
      falhaDaClausula (suporteDasClausulas D) := by
    funext y
    exact o_produto_das_falhas_e_a_falha_do_suporte D y
  rw [hfun]

/-- No viés uniforme, o momento tem a contribuição diádica normalizada de seu suporte. -/
theorem a_contribuicao_do_momento (D : Finset (Clausula n)) (L : List (Fin n))
    (hL : L.Nodup) (x : Fin n → Bool) :
    espLivre viesUniforme (fun y => ∏ C ∈ D, falhaDaClausula C y) L x =
      (contribuicaoDoMomento D L x : ℝ) / ((2 ^ n : ℕ) : ℝ) := by
  rw [a_esperanca_do_momento_e_a_falha_do_suporte]
  exact a_contribuicao_da_clausula (suporteDasClausulas D) L hL x

/-- Forma explícita: fora dos casos inativos, o inverso é `2^k`, com `k` variáveis livres distintas. -/
theorem a_formula_diadica_do_momento (D : Finset (Clausula n)) (L : List (Fin n))
    (hL : L.Nodup) (x : Fin n → Bool) :
    espLivre viesUniforme (fun y => ∏ C ∈ D, falhaDaClausula C y) L x =
      if clausulaAtiva (suporteDasClausulas D) L x = true then
        ((2 : ℝ) ^ (variaveisLivres (suporteDasClausulas D) L).length)⁻¹
      else 0 := by
  rw [a_contribuicao_do_momento D L hL x]
  by_cases ha : clausulaAtiva (suporteDasClausulas D) L x = true
  · rw [if_pos ha, contribuicaoDoMomento, contribuicaoDaClausula, if_pos ha]
    exact (inverso_potencia_dois_eq_div n (variaveisLivres (suporteDasClausulas D) L).length
      (variaveisLivres_length_le (suporteDasClausulas D) L)).symm
  · simp [contribuicaoDoMomento, contribuicaoDaClausula, ha]

-- Suportes disjuntos: as duas letras permanecem no suporte.
example :
    suporteDasClausulas
        ({[(⟨0, true⟩ : Literal 2)], [(⟨1, false⟩ : Literal 2)]} : Finset (Clausula 2)) =
      [(⟨0, true⟩ : Literal 2), (⟨1, false⟩ : Literal 2)] := by decide

-- Sobreposição com o mesmo sinal: a ocorrência comum aparece uma só vez.
example :
    suporteDasClausulas
        ({[(⟨0, true⟩ : Literal 2)],
          [(⟨0, true⟩ : Literal 2), (⟨1, true⟩ : Literal 2)]} : Finset (Clausula 2)) =
      [(⟨0, true⟩ : Literal 2), (⟨1, true⟩ : Literal 2)] := by decide

-- Suportes complementares: ambos os sinais ficam disponíveis para a normalização.
example :
    suporteDasClausulas
        ({[(⟨0, true⟩ : Literal 2)], [(⟨0, false⟩ : Literal 2)]} : Finset (Clausula 2)) =
      [(⟨0, false⟩ : Literal 2), (⟨0, true⟩ : Literal 2)] := by decide

-- O conjunto vazio tem suporte vazio e, portanto, falha constante um.
example : suporteDasClausulas (∅ : Finset (Clausula 2)) = [] := by decide

local instance decEqClausulaClassica (n : ℕ) : DecidableEq (Clausula n) := Classical.decEq _

/-- A torre de inclusão–exclusão reescrita pelas contribuições diádicas dos suportes. -/
theorem a_esperanca_do_indicador_e_as_contribuicoes_dos_suportes (φ : CNF n)
    (L : List (Fin n)) (hL : L.Nodup) (x : Fin n → Bool) :
    espLivre viesUniforme (indicadorDoNome φ) L x =
      ∑ D ∈ φ.toFinset.powerset,
        (-1 : ℝ) ^ D.card *
          ((contribuicaoDoMomento D L x : ℝ) / ((2 ^ n : ℕ) : ℝ)) := by
  rw [a_esperanca_do_indicador_e_a_inclusao_exclusao]
  apply Finset.sum_congr rfl
  intro D _
  rw [a_contribuicao_do_momento D L hL x]

#print axioms o_produto_das_falhas_e_a_falha_do_suporte
#print axioms a_esperanca_do_momento_e_a_falha_do_suporte
#print axioms a_contribuicao_do_momento

end TGLExt.Kimi.ASuporteDosMomentos
