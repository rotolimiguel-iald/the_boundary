import TGLExt.AsIgualdadesNaTabelaDoDecisor
import TGLExt.FamilyRecurrenceArithmetic
import TGLExt.TM2WordBudget

set_option autoImplicit false

/-!
# A cota das tabelas nos prefixos do decisor, na ordem natural, não existe

`TGLExt.ODAGDaEliminacao` (namespace `TGLExt.CotaRealDaEliminacao`) corrigiu a condição aberta
do relógio: em vez de toda lista de letras, só os prefixos que o decisor percorre de fato,
`(List.finRange (nomesDaFita f)).take k`, e só a tabela:
`CotaPolinomialDasTabelasNosPrefixos`. Ela equivale à forma com raízes
(`estados_prefixos_sse_tabelas`). Aqui ela é refutada.

A família: `igualdadesSeparadas k`, as 2k cláusulas (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ), i < k, com
xᵢ = Nome i e yᵢ = Nome k + i. A ordem natural do decisor elimina primeiro todas as x; no
prefixo de comprimento k, `AsIgualdadesNaTabelaDoDecisor` dá pelo menos 2ᵏ nomes na tabela.
A fita tem no máximo 9(k + 1)² + 1 símbolos.

* `prefixo_do_decisor`: o prefixo k da ordem natural é a lista x₀, …, xₖ₋₁.
* ★ `a_ordem_natural_guarda_dois_a_k_nomes`: no prefixo k, a tabela tem pelo menos 2ᵏ nomes.
* ★ `nao_ha_cota_polinomial_das_tabelas_nos_prefixos : ¬ CotaPolinomialDasTabelasNosPrefixos`.
* `nao_ha_cota_polinomial_dos_estados_nos_prefixos : ¬ CotaPolinomialDosEstadosNosPrefixos`.

Leitura: o decisor `decideSuporteCompactadoCanonico` elimina na ordem dos Nomes da fita; nessa
ordem, numa família 2-SAT, a tabela passa de todo polinômio no tamanho da fita. A ordem
x₀, y₀, x₁, y₁, … resolveria essa família, mas o decisor não a escolhe. Uma ordem escolhida pela
fórmula, em tempo polinomial, que mantenha a tabela polinomial em toda fórmula é outra
condição, não tipada aqui; `AFronteira` segue aberta.
-/

namespace TGLExt.ACotaNosPrefixosNaoExiste

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao TGLExt.AsIgualdadesNaTabelaDoDecisor
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica

/-! ## 1. A família com os nomes separados -/

/-- O par i: (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ), com xᵢ = Nome i e yᵢ = Nome k + i. -/
def parSeparado (k i : ℕ) : FormulaCrua :=
  [[(i, false), (k + i, true)], [(i, true), (k + i, false)]]

/-- As k igualdades com as x nos primeiros Nomes. -/
def igualdadesSeparadas (k : ℕ) : FormulaCrua := (List.range k).flatMap (parSeparado k)

/-- A letra xᵢ na CNF da fita: o Nome i. -/
def XSep (k : ℕ) (i : Fin k) : Fin (nomesDaFita (igualdadesSeparadas k)) :=
  comoNome _ (nomesDaFita_pos (igualdadesSeparadas k)) i.val

/-- A letra yᵢ na CNF da fita: o Nome k + i. -/
def YSep (k : ℕ) (i : Fin k) : Fin (nomesDaFita (igualdadesSeparadas k)) :=
  comoNome _ (nomesDaFita_pos (igualdadesSeparadas k)) (k + i.val)

theorem flatMap_finRange_separado {β : Type} (k : ℕ) (h : ℕ → List β) :
    (List.finRange k).flatMap (fun i => h i.val) = (List.range k).flatMap h := by
  have hm : (List.finRange k).map Fin.val = List.range k := by
    apply List.ext_getElem <;> simp
  rw [← hm, List.flatMap_map]

/-- A CNF da fita é a das igualdades com xᵢ = Nome i e yᵢ = Nome k + i. -/
theorem paraCNF_igualdadesSeparadas (k : ℕ) :
    paraCNF (igualdadesSeparadas k) = igualdadesEm (XSep k) (YSep k) := by
  show ((List.range k).flatMap (parSeparado k)).map (fun C => C.map fun p =>
      (⟨comoNome _ (nomesDaFita_pos (igualdadesSeparadas k)) p.1, p.2⟩ :
        Literal (nomesDaFita (igualdadesSeparadas k)))) = _
  rw [List.map_flatMap, ← flatMap_finRange_separado]
  rfl

theorem indice_YSep (k : ℕ) (i : Fin k) : k + i.val < nomesDaFita (igualdadesSeparadas k) := by
  have hC : [(i.val, true), (k + i.val, false)] ∈ igualdadesSeparadas k :=
    List.mem_flatMap.2 ⟨i.val, List.mem_range.2 i.isLt, by simp [parSeparado]⟩
  exact indice_na_fita (igualdadesSeparadas k) hC (p := (k + i.val, false)) (by simp)

theorem XSep_val (k : ℕ) (i : Fin k) : (XSep k i).val = i.val :=
  comoNome_val (nomesDaFita_pos (igualdadesSeparadas k)) (by have := indice_YSep k i; omega)

theorem YSep_val (k : ℕ) (i : Fin k) : (YSep k i).val = k + i.val :=
  comoNome_val (nomesDaFita_pos (igualdadesSeparadas k)) (indice_YSep k i)

theorem XSep_inj (k : ℕ) : Function.Injective (XSep k) := by
  intro i i' h
  have h' := congrArg Fin.val h
  rw [XSep_val, XSep_val] at h'
  exact Fin.ext h'

theorem YSep_inj (k : ℕ) : Function.Injective (YSep k) := by
  intro i i' h
  have h' := congrArg Fin.val h
  rw [YSep_val, YSep_val] at h'
  exact Fin.ext (by omega)

theorem XSep_ne_YSep (k : ℕ) (i i' : Fin k) : XSep k i ≠ YSep k i' := by
  intro h
  have h' := congrArg Fin.val h
  rw [XSep_val, YSep_val] at h'
  have hi := i.isLt
  omega

/-- Há pelo menos k Nomes na fita. -/
theorem k_le_nomesSeparadas (k : ℕ) : k ≤ nomesDaFita (igualdadesSeparadas k) := by
  rcases Nat.eq_zero_or_pos k with h | h
  · omega
  · have h0 := indice_YSep k ⟨0, h⟩
    exact Nat.le_of_lt (Nat.lt_of_le_of_lt (Nat.le_add_right k 0) h0)

/-- O prefixo k da ordem natural do decisor é a lista x₀, …, xₖ₋₁. -/
theorem prefixo_do_decisor (k : ℕ) :
    (List.finRange (nomesDaFita (igualdadesSeparadas k))).take k =
      (List.finRange k).map (XSep k) := by
  have hk := k_le_nomesSeparadas k
  apply List.ext_getElem
  · simp only [List.length_take, List.length_finRange, List.length_map]
    omega
  · intro j h1 h2
    apply Fin.ext
    simp [XSep_val]

/-! ## 2. O tamanho da fita -/

theorem parcial_succ (k j : ℕ) :
    (List.range (j + 1)).flatMap (parSeparado k) =
      (List.range j).flatMap (parSeparado k) ++ parSeparado k j := by
  rw [List.range_succ, List.flatMap_append, List.flatMap_singleton]

theorem fita_passo_separado (k j : ℕ) :
    (codificaFormula ((List.range j).flatMap (parSeparado k) ++ parSeparado k j)).length =
      (codificaFormula ((List.range j).flatMap (parSeparado k))).length + (4 * j + 2 * k + 6) := by
  simp [codificaFormula, codificaClausula, codificaLiteral, parSeparado]
  omega

theorem fita_parcial (k j : ℕ) :
    (codificaFormula ((List.range j).flatMap (parSeparado k))).length ≤
      j * (2 * k + 6) + 2 * j ^ 2 + 1 := by
  induction j with
  | zero => simp [codificaFormula]
  | succ j ih =>
      rw [parcial_succ, fita_passo_separado]
      nlinarith [ih]

/-- A fita de entrada da família tem no máximo 9(k + 1)² + 1 símbolos. -/
theorem fita_entrada_separada (k : ℕ) :
    (codificaSoFormula (igualdadesSeparadas k)).length ≤ 9 * (k + 1) ^ 2 + 1 := by
  have h1 : (codificaSoFormula (igualdadesSeparadas k)).length =
      (codificaFormula (igualdadesSeparadas k)).length + 1 := by
    simp [codificaSoFormula, codificaEntrada, codificaBits]
  have h2 : (codificaFormula (igualdadesSeparadas k)).length ≤
      k * (2 * k + 6) + 2 * k ^ 2 + 1 := fita_parcial k k
  rw [h1]
  nlinarith [h2, Nat.zero_le (k ^ 2), Nat.zero_le k]

/-! ## 3. A parede nos prefixos do decisor -/

/-- ★ No prefixo k da ordem natural, a tabela do decisor guarda pelo menos 2ᵏ nomes. -/
theorem a_ordem_natural_guarda_dois_a_k_nomes (k : ℕ) :
    2 ^ k ≤ (iteraSuporteCompactado
      ((List.finRange (nomesDaFita (igualdadesSeparadas k))).take k)
      (inicialSuporteCanonico (paraCNF (igualdadesSeparadas k)))).estado.tabela.length := by
  rw [prefixo_do_decisor, paraCNF_igualdadesSeparadas]
  exact a_tabela_do_decisor_canonico_guarda_dois_a_k_nomes (XSep k) (YSep k)
    (XSep_inj k) (YSep_inj k) (XSep_ne_YSep k)

/-- Cópia local (teste contra o ODAG anterior) da condição do Kimi. -/
def CotaPolinomialDasTabelasNosPrefixos : Prop :=
  ∃ p : Polynomial ℕ, ∀ (f : FormulaCrua) (k : ℕ), k ≤ nomesDaFita f →
    (iteraSuporteCompactado ((List.finRange (nomesDaFita f)).take k)
      (inicialSuporteCanonico (paraCNF f))).estado.tabela.length ≤
      p.eval (codificaSoFormula f).length

/-- ★ Nenhum polinômio no tamanho da fita limita as tabelas nos prefixos do decisor. -/
theorem nao_ha_cota_polinomial_das_tabelas_nos_prefixos :
    ¬ CotaPolinomialDasTabelasNosPrefixos := by
  rintro ⟨q, hq⟩
  let size : Polynomial ℕ := 9 * (Polynomial.X + 1) ^ 2 + 1
  obtain ⟨k, hk⟩ :=
    (TGLExt.BootstrapFamilyRecurrenceArithmetic.polynomial_eventually_le_two_pow
      (q.comp size + 1)).exists
  have upper : q.eval (9 * (k + 1) ^ 2 + 1) + 1 ≤ 2 ^ k := by
    simpa [size, Polynomial.eval_comp] using hk
  have hmono : q.eval (codificaSoFormula (igualdadesSeparadas k)).length ≤
      q.eval (9 * (k + 1) ^ 2 + 1) :=
    GoalPNP.WordBudget.eval_mono q (fita_entrada_separada k)
  have hcota := hq (igualdadesSeparadas k) k (k_le_nomesSeparadas k)
  have hlow := a_ordem_natural_guarda_dois_a_k_nomes k
  omega

end TGLExt.ACotaNosPrefixosNaoExiste
