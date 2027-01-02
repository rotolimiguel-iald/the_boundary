import TGLExt.Kimi.AParidadeDoNomeUnico

set_option autoImplicit false

/-!
# A paridade das extensões de um prefixo

No nível das CNFs tipadas, fixar um prefixo equivale a acrescentar cláusulas unitárias.  Os três
resultados abaixo identificam a satisfazibilidade da fórmula estendida, preservam a promessa de no
máximo um Nome e transportam a correção do reconhecedor de paridade.  Nenhuma máquina ou fronteira
é introduzida.
-/

namespace TGLExt.Kimi.AParidadeDasExtensoes

open TGLExt TGLExt.TraducaoTuring
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.OLeitorDoNomeProprio TGLExt.ONomeProprioEAPlacaAjustada
open TGLExt.Kimi.AParidadeDoNomeUnico

/-- A atribuição `x` coincide com `u` em todas as posições já escritas. -/
def EstendePrefixo {n : ℕ} (u : List Bool) (x : Fin n → Bool) : Prop :=
  ∀ i : Fin n, (hi : i.val < u.length) → x i = u[i.val]'hi

/-- Cláusulas unitárias que fixam as letras endereçáveis do prefixo `u`. -/
def prefixoCNF {n : ℕ} (u : List Bool) : CNF n :=
  (List.finRange n).filterMap fun i =>
    if h : i.val < u.length then some [⟨i, u[i.val]⟩] else none

/-- As cláusulas do prefixo têm custo zero exatamente nas atribuições que o estendem. -/
theorem custo_prefixoCNF_zero {n : ℕ} (u : List Bool) (x : Fin n → Bool) :
    custoCNF (prefixoCNF u) x = 0 ↔ EstendePrefixo u x := by
  rw [custoCNF_zero_sse]
  constructor
  · intro h i hi
    have hmem : [⟨i, u[i.val]⟩] ∈ prefixoCNF u := by
      unfold prefixoCNF
      apply List.mem_filterMap.mpr
      exact ⟨i, List.mem_finRange i, by simp [hi]⟩
    have hC := h _ hmem
    simpa [satisfeita, Literal.vale] using hC
  · intro h C hC
    unfold prefixoCNF at hC
    obtain ⟨i, -, hiC⟩ := List.mem_filterMap.mp hC
    by_cases hi : i.val < u.length
    · simp [hi] at hiC
      subst C
      simpa [satisfeita, Literal.vale] using h i hi
    · simp [hi] at hiC

/-- Acrescentar o prefixo seleciona exatamente os Nomes de `φ` que estendem `u`. -/
theorem sat_com_prefixoCNF {n : ℕ} (φ : CNF n) (u : List Bool) :
    SAT (φ ++ prefixoCNF u) ↔ ∃ x, custoCNF φ x = 0 ∧ EstendePrefixo u x := by
  constructor
  · rintro ⟨x, hx⟩
    have hφ : custoCNF φ x = 0 := (custoCNF_zero_sse φ x).mpr fun C hC =>
      hx C (List.mem_append.mpr (Or.inl hC))
    have hp : custoCNF (prefixoCNF u) x = 0 :=
      (custoCNF_zero_sse (prefixoCNF u) x).mpr fun C hC =>
        hx C (List.mem_append.mpr (Or.inr hC))
    exact ⟨x, hφ, (custo_prefixoCNF_zero u x).mp hp⟩
  · rintro ⟨x, hφ, hp⟩
    refine ⟨x, ?_⟩
    have hφ' := (custoCNF_zero_sse φ x).mp hφ
    have hp' := (custoCNF_zero_sse (prefixoCNF u) x).mp
      ((custo_prefixoCNF_zero u x).mpr hp)
    intro C hC
    rcases List.mem_append.mp hC with hC | hC
    · exact hφ' C hC
    · exact hp' C hC

/-- A contagem de Nomes depende somente das cláusulas presentes, não de sua ordem. -/
private theorem nomes_eq_of_mem {n : ℕ} {φ ψ : CNF n}
    (h : ∀ C, C ∈ φ ↔ C ∈ ψ) : nomes φ = nomes ψ := by
  classical
  rw [← os_nomes_contam, ← os_nomes_contam]
  congr 1
  ext x
  simp only [osNomes, Finset.mem_filter, Finset.mem_univ, true_and, custoCNF_zero_sse]
  constructor
  · exact fun hx C hC => hx C ((h C).mpr hC)
  · exact fun hx C hC => hx C ((h C).mp hC)

/-- A ordem das duas partes de uma conjunção não altera a contagem de Nomes. -/
private theorem nomes_append_comm {n : ℕ} (φ ψ : CNF n) :
    nomes (φ ++ ψ) = nomes (ψ ++ φ) := by
  apply nomes_eq_of_mem
  intro C
  simp only [List.mem_append, or_comm]

/-- Indução nas cláusulas acrescentadas: cada nova cláusula só pode retirar Nomes. -/
private theorem nomes_append_le {n : ℕ} (φ ψ : CNF n) :
    nomes (φ ++ ψ) ≤ nomes φ := by
  induction ψ generalizing φ with
  | nil => simp
  | cons C ψ ih =>
      calc
        nomes (φ ++ C :: ψ) = nomes ((φ ++ [C]) ++ ψ) := by simp [List.append_assoc]
        _ ≤ nomes (φ ++ [C]) := ih (φ ++ [C])
        _ = nomes (C :: φ) := nomes_append_comm φ [C]
        _ ≤ nomes φ := com_mais_clausulas_ha_menos_nomes φ (C :: φ) (List.suffix_cons C φ)

/-- Cláusulas de prefixo não criam Nomes: a contagem da conjunção não passa a de `φ`. -/
theorem nomes_com_prefixoCNF {n : ℕ} (φ : CNF n) (u : List Bool) :
    nomes (φ ++ prefixoCNF u) ≤ nomes φ :=
  nomes_append_le φ (prefixoCNF u)

/-- Sob a promessa de no máximo um Nome, a paridade reconhece as extensões do prefixo. -/
theorem paridade_das_extensoes {n : ℕ} (φ : CNF n) (u : List Bool)
    (h : nomes φ ≤ 1) :
    reconhecedorDaParidade n (φ ++ prefixoCNF u) = true ↔
      ∃ x, custoCNF φ x = 0 ∧ EstendePrefixo u x := by
  exact (reconhecedor_da_paridade_correto _ ((nomes_com_prefixoCNF φ u).trans h)).trans
    (sat_com_prefixoCNF φ u)

#print axioms sat_com_prefixoCNF
#print axioms nomes_com_prefixoCNF
#print axioms paridade_das_extensoes

end TGLExt.Kimi.AParidadeDasExtensoes
