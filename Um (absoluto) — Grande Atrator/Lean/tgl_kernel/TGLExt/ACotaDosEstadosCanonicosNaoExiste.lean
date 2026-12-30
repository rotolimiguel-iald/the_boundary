import TGLExt.AsIgualdadesNaTabelaDoDecisor
import TGLExt.FamilyRecurrenceArithmetic
import TGLExt.TM2WordBudget

set_option autoImplicit false

/-!
# A cota polinomial dos estados do decisor canônico, como está escrita, não existe

`TGLExt.ODAGDaEliminacao` define a condição
`CotaPolinomialDosEstadosCompactadoCanonico`: um polinômio p tal que, para TODA fórmula crua f e
TODA lista vs de letras, o estado de `iteraSuporteCompactado vs (inicialSuporteCanonico
(paraCNF f))` tem tabela + raízes ≤ p(|fita de f|). Aqui ela é refutada.

A família: `igualdadesCruas k`, as 2k cláusulas (¬x₂ᵢ ∨ x₂ᵢ₊₁) e (x₂ᵢ ∨ ¬x₂ᵢ₊₁), i < k, na fita
crua. A fita tem (2k + 1)² + 1 símbolos, no máximo 9(k + 1)² + 1. Na lista das letras pares
(x₀, x₂, …, x₂ₖ₋₂), `AsIgualdadesNaTabelaDoDecisor` dá pelo menos 2ᵏ nomes na tabela. Nenhum
polinômio no tamanho da fita acompanha 2ᵏ.

* `paraCNF_igualdadesCruas`: a CNF da fita é `igualdadesEm` com xᵢ = Nome 2i, yᵢ = Nome 2i + 1.
* `fita_igualdadesCruas`: a fita da fórmula tem no máximo 9(k + 1)² símbolos.
* ★ `nao_ha_cota_polinomial_dos_estados_canonicos : ¬ CotaPolinomialDosEstadosCompactadoCanonico`.

Leitura: a condição quantifica sobre toda lista de letras; a ordem ruim já a derruba. O que
segue aberto é outra questão: se há uma ordem escolhida em tempo polinomial que mantenha a
tabela polinomial em toda fórmula (nas igualdades, x₀, y₀, x₁, y₁, … mantém). Uma tal ordem,
executada na fita com relógio polinomial, daria `AFronteira`
(`fronteiraDoCompactadoCanonico_e_fronteira`); nada aqui a fecha.
-/

namespace TGLExt.ACotaDosEstadosCanonicosNaoExiste

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao TGLExt.AsIgualdadesNaTabelaDoDecisor
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica

/-! ## 1. A família na fita crua -/

/-- O par de cláusulas da igualdade i: (¬x₂ᵢ ∨ x₂ᵢ₊₁) e (x₂ᵢ ∨ ¬x₂ᵢ₊₁). -/
def parCru (i : ℕ) : FormulaCrua :=
  [[(2 * i, false), (2 * i + 1, true)], [(2 * i, true), (2 * i + 1, false)]]

/-- As k igualdades na fita crua. -/
def igualdadesCruas (k : ℕ) : FormulaCrua := (List.range k).flatMap parCru

/-- A letra xᵢ na CNF da fita: o Nome 2i. -/
def XC (k : ℕ) (i : Fin k) : Fin (nomesDaFita (igualdadesCruas k)) :=
  comoNome _ (nomesDaFita_pos (igualdadesCruas k)) (2 * i.val)

/-- A letra yᵢ na CNF da fita: o Nome 2i + 1. -/
def YC (k : ℕ) (i : Fin k) : Fin (nomesDaFita (igualdadesCruas k)) :=
  comoNome _ (nomesDaFita_pos (igualdadesCruas k)) (2 * i.val + 1)

theorem flatMap_finRange {β : Type} (k : ℕ) (h : ℕ → List β) :
    (List.finRange k).flatMap (fun i => h i.val) = (List.range k).flatMap h := by
  have hm : (List.finRange k).map Fin.val = List.range k := by
    apply List.ext_getElem <;> simp
  rw [← hm, List.flatMap_map]

/-- A CNF da fita é a das igualdades com xᵢ = Nome 2i e yᵢ = Nome 2i + 1. -/
theorem paraCNF_igualdadesCruas (k : ℕ) :
    paraCNF (igualdadesCruas k) = igualdadesEm (XC k) (YC k) := by
  show ((List.range k).flatMap parCru).map (fun C => C.map fun p =>
      (⟨comoNome _ (nomesDaFita_pos (igualdadesCruas k)) p.1, p.2⟩ :
        Literal (nomesDaFita (igualdadesCruas k)))) = _
  rw [List.map_flatMap, ← flatMap_finRange]
  rfl

theorem indice_par (k : ℕ) (i : Fin k) : 2 * i.val + 1 < nomesDaFita (igualdadesCruas k) := by
  have hC : [(2 * i.val, true), (2 * i.val + 1, false)] ∈ igualdadesCruas k :=
    List.mem_flatMap.2 ⟨i.val, List.mem_range.2 i.isLt, by simp [parCru]⟩
  exact indice_na_fita (igualdadesCruas k) hC (p := (2 * i.val + 1, false)) (by simp)

theorem XC_val (k : ℕ) (i : Fin k) : (XC k i).val = 2 * i.val :=
  comoNome_val (nomesDaFita_pos (igualdadesCruas k)) (by have := indice_par k i; omega)

theorem YC_val (k : ℕ) (i : Fin k) : (YC k i).val = 2 * i.val + 1 :=
  comoNome_val (nomesDaFita_pos (igualdadesCruas k)) (indice_par k i)

theorem XC_inj (k : ℕ) : Function.Injective (XC k) := by
  intro i i' h
  have h' := congrArg Fin.val h
  rw [XC_val, XC_val] at h'
  exact Fin.ext (by omega)

theorem YC_inj (k : ℕ) : Function.Injective (YC k) := by
  intro i i' h
  have h' := congrArg Fin.val h
  rw [YC_val, YC_val] at h'
  exact Fin.ext (by omega)

theorem XC_ne_YC (k : ℕ) (i i' : Fin k) : XC k i ≠ YC k i' := by
  intro h
  have h' := congrArg Fin.val h
  rw [XC_val, YC_val] at h'
  omega

/-! ## 2. O tamanho da fita -/

theorem igualdadesCruas_succ (k : ℕ) :
    igualdadesCruas (k + 1) = igualdadesCruas k ++ parCru k := by
  simp only [igualdadesCruas]
  rw [List.range_succ, List.flatMap_append, List.flatMap_singleton]

theorem fita_passo (k : ℕ) :
    (codificaFormula (igualdadesCruas k ++ parCru k)).length =
      (codificaFormula (igualdadesCruas k)).length + (8 * k + 8) := by
  simp [codificaFormula, codificaClausula, codificaLiteral, parCru]
  omega

/-- A fita da fórmula tem no máximo 9(k + 1)² símbolos. -/
theorem fita_igualdadesCruas (k : ℕ) :
    (codificaFormula (igualdadesCruas k)).length ≤ 9 * (k + 1) ^ 2 := by
  induction k with
  | zero => simp [igualdadesCruas, codificaFormula]
  | succ k ih =>
      rw [igualdadesCruas_succ, fita_passo]
      nlinarith [ih]

theorem fita_entrada (k : ℕ) :
    (codificaSoFormula (igualdadesCruas k)).length ≤ 9 * (k + 1) ^ 2 + 1 := by
  have h : (codificaSoFormula (igualdadesCruas k)).length =
      (codificaFormula (igualdadesCruas k)).length + 1 := by
    simp [codificaSoFormula, codificaEntrada, codificaBits]
  have := fita_igualdadesCruas k
  omega

/-! ## 3. A refutação -/

/-- ★ Nenhum polinômio no tamanho da fita limita os estados do decisor canônico e compactado
para toda fórmula e toda lista de letras. -/
theorem nao_ha_cota_polinomial_dos_estados_canonicos :
    ¬ CotaPolinomialDosEstadosCompactadoCanonico := by
  rintro ⟨q, hq⟩
  let size : Polynomial ℕ := 9 * (Polynomial.X + 1) ^ 2 + 1
  obtain ⟨k, hk⟩ :=
    (TGLExt.BootstrapFamilyRecurrenceArithmetic.polynomial_eventually_le_two_pow
      (q.comp size + 1)).exists
  have upper : q.eval (9 * (k + 1) ^ 2 + 1) + 1 ≤ 2 ^ k := by
    simpa [size, Polynomial.eval_comp] using hk
  have hmono : q.eval (codificaSoFormula (igualdadesCruas k)).length ≤
      q.eval (9 * (k + 1) ^ 2 + 1) :=
    GoalPNP.WordBudget.eval_mono q (fita_entrada k)
  have hcota : (iteraSuporteCompactado ((List.finRange k).map (XC k))
        (inicialSuporteCanonico (paraCNF (igualdadesCruas k)))).estado.tabela.length +
      (iteraSuporteCompactado ((List.finRange k).map (XC k))
        (inicialSuporteCanonico (paraCNF (igualdadesCruas k)))).estado.raizes.length ≤
      q.eval (codificaSoFormula (igualdadesCruas k)).length :=
    hq (igualdadesCruas k) ((List.finRange k).map (XC k))
  have hlow := a_tabela_do_decisor_canonico_guarda_dois_a_k_nomes (XC k) (YC k)
    (XC_inj k) (YC_inj k) (XC_ne_YC k)
  rw [← paraCNF_igualdadesCruas] at hlow
  omega

end TGLExt.ACotaDosEstadosCanonicosNaoExiste
