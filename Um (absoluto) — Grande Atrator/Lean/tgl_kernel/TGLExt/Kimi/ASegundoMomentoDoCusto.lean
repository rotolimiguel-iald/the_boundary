import TGLExt.Kimi.ATorreDosMomentos
import TGLExt.Kimi.ASuporteDosMomentos

set_option autoImplicit false

/-!
# O segundo momento do custo

O custo é a soma das falhas das cláusulas. Seu quadrado é, portanto, a soma sobre todos os pares
ordenados de cláusulas dos produtos das respectivas falhas, e a linearidade de `espLivre` leva essa
decomposição às esperanças condicionais. As somas percorrem a lista da fórmula, preservando assim
possíveis repetições de cláusulas exatamente como em `custoCNF`.
-/

noncomputable section

namespace TGLExt.Kimi.ASegundoMomentoDoCusto

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.ATorreDosMomentos

variable {n : ℕ}

/-- O segundo momento condicional do número de cláusulas violadas. -/
def segundoMomento (p : Fin n → ℝ) (φ : CNF n) (L : List (Fin n)) (x : Fin n → Bool) : ℝ :=
  espLivre p (fun y => ((custoCNF φ y : ℕ) : ℝ) ^ 2) L x

/-- O custo real é a soma, sobre a lista de cláusulas, dos indicadores reais de falha. -/
theorem o_custo_e_a_soma_das_falhas (φ : CNF n) (y : Fin n → Bool) :
    ((custoCNF φ y : ℕ) : ℝ) = (φ.map fun C => falhaDaClausula C y).sum := by
  induction φ with
  | nil => simp [custoCNF]
  | cons C φ ih =>
      rw [o_custo_soma_clausula_a_clausula, ih]
      simp [falhaDaClausula, add_comm]

private theorem soma_lista_mul (l : List ℝ) (a : ℝ) :
    l.sum * a = (l.map fun b => b * a).sum := by
  induction l with
  | nil => simp
  | cons b l ih => simp [add_mul, ih]

private theorem mul_soma_lista (a : ℝ) (l : List ℝ) :
    a * l.sum = (l.map fun b => a * b).sum := by
  induction l with
  | nil => simp
  | cons b l ih => simp [mul_add, ih]

/-- O quadrado do custo é a soma dupla dos produtos de falhas dos pares ordenados de cláusulas. -/
theorem o_quadrado_do_custo_e_a_soma_dos_pares (φ : CNF n) (y : Fin n → Bool) :
    ((custoCNF φ y : ℕ) : ℝ) ^ 2 =
      (φ.map fun C => (φ.map fun D => falhaDaClausula C y * falhaDaClausula D y).sum).sum := by
  rw [o_custo_e_a_soma_das_falhas]
  simp only [pow_two, soma_lista_mul, mul_soma_lista, List.map_map, Function.comp_def]
  simp only [mul_comm]

/-- A esperança condicional comuta com uma soma indexada por uma lista. -/
theorem espLivre_soma_lista {ι : Type*} (p : Fin n → ℝ) (l : List ι)
    (f : ι → (Fin n → Bool) → ℝ) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool),
      espLivre p (fun y => (l.map fun i => f i y).sum) L x =
        (l.map fun i => espLivre p (f i) L x).sum := by
  induction l with
  | nil =>
      intro L x
      simpa using a_esperanca_de_zero p L x
  | cons i l ih =>
      intro L x
      simp only [List.map_cons, List.sum_cons]
      rw [espLivre_adicao, ih]

/-- Decomposição do segundo momento pelas esperanças condicionais dos pares de falhas. -/
theorem a_decomposicao_do_segundo_momento (p : Fin n → ℝ) (φ : CNF n)
    (L : List (Fin n)) (x : Fin n → Bool) :
    segundoMomento p φ L x =
      (φ.map fun C => (φ.map fun D =>
        espLivre p (fun y => falhaDaClausula C y * falhaDaClausula D y) L x).sum).sum := by
  unfold segundoMomento
  calc
    espLivre p (fun y => ((custoCNF φ y : ℕ) : ℝ) ^ 2) L x =
        espLivre p (fun y =>
          (φ.map fun C => (φ.map fun D => falhaDaClausula C y * falhaDaClausula D y).sum).sum)
          L x := by
      congr 1
      funext y
      exact o_quadrado_do_custo_e_a_soma_dos_pares φ y
    _ = (φ.map fun C => espLivre p (fun y =>
          (φ.map fun D => falhaDaClausula C y * falhaDaClausula D y).sum) L x).sum :=
      espLivre_soma_lista p φ
        (fun C y => (φ.map fun D => falhaDaClausula C y * falhaDaClausula D y).sum) L x
    _ = _ := by
      apply congrArg List.sum
      apply List.map_congr_left
      intro C _
      exact espLivre_soma_lista p φ
        (fun D y => falhaDaClausula C y * falhaDaClausula D y) L x

#print axioms o_custo_e_a_soma_das_falhas
#print axioms o_quadrado_do_custo_e_a_soma_dos_pares
#print axioms a_decomposicao_do_segundo_momento

end TGLExt.Kimi.ASegundoMomentoDoCusto
