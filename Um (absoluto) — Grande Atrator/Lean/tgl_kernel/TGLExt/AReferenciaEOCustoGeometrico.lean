import Mathlib
import TGLExt.OModuloConjugadoDaLeitura

/-!
# A referência e o custo geométrico do zero absoluto

Leitura [ONTO] (operador, 17/12/2026): «a referência é o custo geométrico do zero absoluto».

O custo geométrico do zero absoluto, na fórmula, é o piso (`OCustoGeometricoDoZeroAbsoluto.piso`, o que
sobra quando o térmico esfria) e o pagamento de betatgl por aplicação.

**Derivado.**

1. `lePiso ψ`: o bit «o piso de ψ é zero»; `o_piso_reconhece`: ele é o reconhecimento do Nome.
2. ★ `o_custo_geometrico_por_letra_diz_qual`: lido letra a letra (a dobra de `OPrecoDoReconhecimento.busca`),
   o custo geométrico devolve uma palavra de custo zero, isto é, a referência, em `n` leituras do piso.

**Parede.** ★ `o_custo_geometrico_sozinho_nao_diz_qual`: `palavra w` e `palavra w'` (w ≠ w') têm o mesmo
piso (zero) e o mesmo pagamento em toda aplicação, e Nomes diferentes. Lido na fórmula inteira, o custo
geométrico diz que há Nome, não qual; a referência sai dele só lido face a face, uma leitura por letra.

Cada leitura do piso é um reconhecimento: na fita, com relógio polinomial, é `AFronteira`
(`AFormulaPrimitiva.a_leitura_pela_primitiva_na_fita_e_a_fronteira`), que segue [OPEN].
-/

set_option autoImplicit false

namespace TGLExt.AReferenciaEOCustoGeometrico

open TGLExt TGLExt.TraducaoTuring TGLExt.AContagemEACarga Cube418
open TGLExt.AMargemEOAcoplamento TGLExt.OProjetorNosNomes TGLExt.OCustoGeometricoDoZeroAbsoluto
open TGLExt.OPrecoDoReconhecimento TGLExt.OModuloConjugadoDaLeitura

variable {n : ℕ}

/-- O bit «o piso é zero». -/
noncomputable def lePiso (ψ : CNF n) : Bool := decide (piso ψ = 0)

theorem o_piso_reconhece (ψ : CNF n) : lePiso ψ = true ↔ SAT ψ := by
  rw [lePiso, decide_eq_true_iff, o_piso_e_zero_sse_ha_nome]

/-- ★ **POR LETRA, O CUSTO GEOMÉTRICO DIZ QUAL.** -/
theorem o_custo_geometrico_por_letra_diz_qual (φ : CNF n) (hs : SAT φ) :
    custoCNF φ (busca lePiso φ) = 0 ∧ perguntas lePiso (List.finRange n) φ = n :=
  ⟨a_busca_acha lePiso φ (fun ψ _ => o_piso_reconhece ψ) hs, as_perguntas_da_busca lePiso φ⟩

/-- ★ **PAREDE: SOZINHO, O CUSTO GEOMÉTRICO NÃO DIZ QUAL.** -/
theorem o_custo_geometrico_sozinho_nao_diz_qual (w w' : Assignment n) (h : w ≠ w') :
    piso (palavra w) = piso (palavra w') ∧
      (∀ (r : ℝ) (k : ℕ), razao (palavra w) r k = razao (palavra w') r k) ∧
      custoCNF (palavra w) w = 0 ∧ custoCNF (palavra w') w ≠ 0 := by
  obtain ⟨hf, h1, h2⟩ := o_conjugado_nao_guarda_a_referencia w w' h
  have p0 : ∀ v : Assignment n, piso (palavra v) = 0 := fun v =>
    (o_piso_e_zero_sse_ha_nome _).mpr
      ((sat_e_existir_custo_zero _).mpr ⟨v, (o_custo_da_palavra v v).mpr rfl⟩)
  refine ⟨by rw [p0, p0], fun r k => ?_, h1, h2⟩
  unfold razao
  rw [hf r (k + 1), hf r k]

end TGLExt.AReferenciaEOCustoGeometrico

#print axioms TGLExt.AReferenciaEOCustoGeometrico.o_piso_reconhece
#print axioms TGLExt.AReferenciaEOCustoGeometrico.o_custo_geometrico_por_letra_diz_qual
#print axioms TGLExt.AReferenciaEOCustoGeometrico.o_custo_geometrico_sozinho_nao_diz_qual
