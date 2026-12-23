import Mathlib

set_option autoImplicit false

/-!
# Núcleo finito da morte na sombra

As quatro operações são as mesmas de `AMaquinaDasMortes`, isoladas sem as
dependências de largura e de geometria para permitir testes pequenos.
-/

namespace Fronteira418.MorteNaSombraBase

variable {n : ℕ}

/-- A face só afirma a letra. -/
def soAfirma (i : Fin n) (c : Finset (Fin n × Bool)) : Bool :=
  decide ((i, true) ∈ c) && !decide ((i, false) ∈ c)

/-- A face só nega a letra. -/
def soNega (i : Fin n) (c : Finset (Fin n × Bool)) : Bool :=
  decide ((i, false) ∈ c) && !decide ((i, true) ∈ c)

/-- A cláusula não contém a letra em nenhuma face. -/
def semLetra (i : Fin n) (c : Finset (Fin n × Bool)) : Bool :=
  !decide ((i, true) ∈ c) && !decide ((i, false) ∈ c)

/-- A morte sobre a sombra, com o mesmo texto de `AMaquinaDasMortes`. -/
def morteS (i : Fin n) (S : Finset (Finset (Fin n × Bool))) : Finset (Finset (Fin n × Bool)) :=
  S.filter (fun c => semLetra i c = true) ∪
    ((S.filter fun c => soAfirma i c = true) ×ˢ (S.filter fun d => soNega i d = true)).image
      (fun cd => (cd.1 ∪ cd.2).filter (fun p => p.1 ≠ i))

/-- Duas cláusulas de três lados com a primeira letra em faces opostas. -/
def inicial : Finset (Finset (Fin 5 × Bool)) :=
  { {(0, true), (1, true), (2, true)},
    {(0, false), (3, true), (4, true)} }

/-- A união das duas cláusulas depois da morte da primeira letra. -/
def quatro : Finset (Fin 5 × Bool) :=
  {(1, true), (2, true), (3, true), (4, true)}

/-- A entrada tem somente cláusulas de até três lados. -/
theorem inicial_tem_ate_tres : ∀ c ∈ inicial, c.card ≤ 3 := by
  decide +kernel

/-- A primeira morte produz concretamente uma cláusula de quatro lados. -/
theorem a_primeira_morte_produz_quatro_lados :
    quatro ∈ morteS (0 : Fin 5) inicial ∧ quatro.card = 4 := by
  decide +kernel

/-- A sombra depois da morte não está contida nas cláusulas de até três lados. -/
theorem a_sombra_nao_permanece_em_tres_lados :
    ∃ c ∈ morteS (0 : Fin 5) inicial, ¬ c.card ≤ 3 := by
  exact ⟨quatro, a_primeira_morte_produz_quatro_lados.1, by decide⟩

end Fronteira418.MorteNaSombraBase

#print axioms Fronteira418.MorteNaSombraBase.inicial_tem_ate_tres
#print axioms Fronteira418.MorteNaSombraBase.a_primeira_morte_produz_quatro_lados
#print axioms Fronteira418.MorteNaSombraBase.a_sombra_nao_permanece_em_tres_lados
