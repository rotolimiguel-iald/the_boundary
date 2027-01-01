import TGLExt.Kimi.AEsperancaDoPrimeiroMomento
import TGLExt.OACEAEsperancaCondicional

set_option autoImplicit false

/-!
# A torre dos momentos

O indicador do Nome é o produto, sobre as cláusulas distintas da fórmula, dos fatores
`1 - falhaDaClausula C`. A expansão desse produto é a inclusão–exclusão: um subconjunto `D` de
cláusulas contribui com `(-1)^D.card` vezes o indicador de que todas as cláusulas de `D` falham.
A linearidade de `espLivre` transporta essa identidade para a esperança condicional, e a soma pode
ser reagrupada pelo cardinal `d = 0, …, φ.toFinset.card` com `Finset.powersetCard`.

Usar `φ.toFinset` elimina repetições de cláusulas sem alterar o indicador. Cada esperança de uma
parcela é a esperança de um produto de falhas conjuntas; não se troca esse produto por um produto
de esperanças, pois cláusulas distintas podem compartilhar letras.

Estas são identidades funcionais exatas. Não constituem um algoritmo de fita de tempo polinomial,
não fazem afirmação de tempo de execução e não provam `AFronteira` nem uma afirmação `P = NP`.
A forma polinomial do indicador em termos do custo já está registrada em
`OACEAEsperancaCondicional.a_esperanca_e_polinomio_do_custo`; aqui se usa a expansão cláusula a
cláusula, sem atribuir complexidade computacional a nenhuma das duas formas.
-/

noncomputable section

namespace TGLExt.Kimi.ATorreDosMomentos

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento

variable {n : ℕ}

local instance : DecidableEq (Clausula n) := Classical.decEq _

/-- O indicador do Nome é o produto dos sucessos das cláusulas distintas. -/
theorem o_indicador_do_nome_e_o_produto_das_clausulas (φ : CNF n) (y : Fin n → Bool) :
    indicadorDoNome φ y = ∏ C ∈ φ.toFinset, (1 - falhaDaClausula C y) := by
  classical
  by_cases hzero : custoCNF φ y = 0
  · have hsat : ∀ C ∈ φ, satisfeita C y = true := (custoCNF_zero_sse φ y).mp hzero
    rw [indicadorDoNome, if_pos hzero]
    symm
    apply Finset.prod_eq_one
    intro C hC
    have hCφ : C ∈ φ := List.mem_toFinset.mp hC
    simp [falhaDaClausula, hsat C hCφ]
  · rw [indicadorDoNome, if_neg hzero]
    have hnsat : ¬ ∀ C ∈ φ, satisfeita C y = true := by
      intro hsat
      exact hzero ((custoCNF_zero_sse φ y).mpr hsat)
    push Not at hnsat
    obtain ⟨C, hCφ, hC⟩ := hnsat
    symm
    apply Finset.prod_eq_zero (i := C) (List.mem_toFinset.mpr hCφ)
    simp [falhaDaClausula, hC]

/-- Expansão puramente algébrica da inclusão–exclusão sobre todos os subconjuntos de cláusulas. -/
theorem o_indicador_do_nome_e_a_inclusao_exclusao (φ : CNF n) (y : Fin n → Bool) :
    indicadorDoNome φ y =
      ∑ D ∈ φ.toFinset.powerset,
        (-1 : ℝ) ^ D.card * ∏ C ∈ D, falhaDaClausula C y := by
  classical
  rw [o_indicador_do_nome_e_o_produto_das_clausulas]
  simpa using
    (Finset.prod_sub (fun _ : Clausula n => (1 : ℝ)) (fun C => falhaDaClausula C y) φ.toFinset)

/-- A esperança condicional comuta com a soma de dois observáveis. -/
theorem espLivre_adicao (p : Fin n → ℝ) (f g : (Fin n → Bool) → ℝ) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool),
      espLivre p (fun y => f y + g y) L x = espLivre p f L x + espLivre p g L x := by
  intro L x
  simpa using a_esperanca_e_linear p f g 1 1 L x

/-- A esperança condicional comuta com multiplicação por uma constante real. -/
theorem espLivre_multiplicacao_escalar (p : Fin n → ℝ) (a : ℝ) (f : (Fin n → Bool) → ℝ) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool),
      espLivre p (fun y => a * f y) L x = a * espLivre p f L x := by
  intro L x
  simpa using a_esperanca_e_linear p f (fun _ => 0) a 0 L x

/-- Linearidade da esperança condicional numa soma finita de observáveis. -/
theorem espLivre_soma_finita {ι : Type*} (p : Fin n → ℝ) (s : Finset ι)
    (f : ι → (Fin n → Bool) → ℝ) :
    ∀ (L : List (Fin n)) (x : Fin n → Bool),
      espLivre p (fun y => ∑ i ∈ s, f i y) L x = ∑ i ∈ s, espLivre p (f i) L x := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      intro L x
      simpa using a_esperanca_de_zero p L x
  | @insert i s hi ih =>
      intro L x
      simp only [Finset.sum_insert hi]
      rw [espLivre_adicao, ih]

/-- A esperança do indicador é a soma alternada das esperanças das falhas conjuntas. -/
theorem a_esperanca_do_indicador_e_a_inclusao_exclusao (p : Fin n → ℝ) (φ : CNF n)
    (L : List (Fin n)) (x : Fin n → Bool) :
    espLivre p (indicadorDoNome φ) L x =
      ∑ D ∈ φ.toFinset.powerset,
        (-1 : ℝ) ^ D.card *
          espLivre p (fun y => ∏ C ∈ D, falhaDaClausula C y) L x := by
  classical
  calc
    espLivre p (indicadorDoNome φ) L x =
        espLivre p (fun y => ∑ D ∈ φ.toFinset.powerset,
          (-1 : ℝ) ^ D.card * ∏ C ∈ D, falhaDaClausula C y) L x := by
      congr 1
      funext y
      exact o_indicador_do_nome_e_a_inclusao_exclusao φ y
    _ = ∑ D ∈ φ.toFinset.powerset,
          espLivre p (fun y => (-1 : ℝ) ^ D.card * ∏ C ∈ D, falhaDaClausula C y) L x :=
      espLivre_soma_finita p φ.toFinset.powerset
        (fun D y => (-1 : ℝ) ^ D.card * ∏ C ∈ D, falhaDaClausula C y) L x
    _ = _ := by
      apply Finset.sum_congr rfl
      intro D _
      exact espLivre_multiplicacao_escalar p ((-1 : ℝ) ^ D.card)
        (fun y => ∏ C ∈ D, falhaDaClausula C y) L x

/-- A mesma esperança, reagrupada pelo número `d` de cláusulas em cada subconjunto. -/
theorem a_esperanca_do_indicador_por_cardinalidade (p : Fin n → ℝ) (φ : CNF n)
    (L : List (Fin n)) (x : Fin n → Bool) :
    espLivre p (indicadorDoNome φ) L x =
      ∑ d ∈ Finset.range (φ.toFinset.card + 1),
        ∑ D ∈ Finset.powersetCard d φ.toFinset,
          (-1 : ℝ) ^ d * espLivre p (fun y => ∏ C ∈ D, falhaDaClausula C y) L x := by
  classical
  rw [a_esperanca_do_indicador_e_a_inclusao_exclusao, Finset.sum_powerset]
  apply Finset.sum_congr rfl
  intro d _
  apply Finset.sum_congr rfl
  intro D hD
  rw [(Finset.mem_powersetCard.mp hD).2]

#print axioms o_indicador_do_nome_e_o_produto_das_clausulas
#print axioms o_indicador_do_nome_e_a_inclusao_exclusao
#print axioms a_esperanca_do_indicador_e_a_inclusao_exclusao
#print axioms a_esperanca_do_indicador_por_cardinalidade

end TGLExt.Kimi.ATorreDosMomentos
