import TGLExt.OsBlocosNaOrdemLida

set_option autoImplicit false

/-!
# Os blocos de largura logarítmica na ordem lida

Com `N` o comprimento da fita: numa fórmula em blocos de letras disjuntas, se cada bloco tem até
`c·⌊log₂ N⌋` letras, toda tabela do decisor que pula, em todo prefixo da ordem lida, fica em
`N^c·(2N + 2)`.

* `dois_elevado_ao_log`: `2^(c·⌊log₂ N⌋) ≤ N^c`, para `N ≠ 0`.
* ★ `tabela_nos_blocos_log`: a cota `N^c·(2N + 2)` das tabelas na classe.
* ★ `cota_polinomial_nos_blocos_log c`: para cada `c`, a classe dos blocos de largura até `c·⌊log₂ N⌋`
  tem cota polinomial de grau `c + 1` em todos os prefixos da ordem lida.

A largura dos blocos cresce com o logaritmo da fita, e o decisor não recebe os blocos. Acima de
`O(log N)` letras por bloco a cota `2ʷ` deixa de ser polinomial; `AFronteira` em toda fórmula segue [OPEN].
-/

namespace TGLExt.OsBlocosDeLarguraLogaritmica

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao
open TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica TGLExt.ATetelestaiNaTM2
open TGLExt.APonteAoTM2
open TGLExt.AOrdemLidaDaFita TGLExt.OsBlocosNaOrdemLida
open TGLExt.RestricaoInternaCanonica (inicialDagCanonicoCompactado)

/-- `2^(c·⌊log₂ N⌋) ≤ N^c`, para `N ≠ 0`. -/
theorem dois_elevado_ao_log (c N : ℕ) (hN : N ≠ 0) : 2 ^ (c * Nat.log 2 N) ≤ N ^ c := by
  rw [mul_comm, pow_mul]
  exact Nat.pow_le_pow_left (Nat.pow_log_le_self 2 hN) c

/-- A fita de uma fórmula crua não é vazia. -/
theorem fita_positiva (f : FormulaCrua) : 0 < (codificaSoFormula f).length := by
  have hs : (codificaSoFormula f).length = (codificaFormula f).length + 1 := by
    simp [codificaSoFormula, codificaEntrada, codificaBits]
  omega

/-- A classe das fórmulas em blocos de letras disjuntas, cada bloco com até `c·⌊log₂ N⌋` letras, sendo `N`
o comprimento da fita. -/
def ClasseDosBlocosLog (c : ℕ) (f : FormulaCrua) : Prop :=
  ∃ bs : List (CNF (nomesDaFita f)), paraCNF f = bs.flatten ∧ BlocosDisjuntos bs ∧
    ∀ B ∈ bs, (ordemLida B).length ≤ c * Nat.log 2 (codificaSoFormula f).length

/-- ★ Na classe dos blocos de largura até `c·⌊log₂ N⌋`, toda tabela do decisor que pula, em todo prefixo da
ordem lida, fica em `N^c·(2N + 2)`. -/
theorem tabela_nos_blocos_log (c : ℕ) (f : FormulaCrua) (hf : ClasseDosBlocosLog c f) (m : ℕ) :
    (iteraPulando ((ordemLida (paraCNF f)).take m)
      (inicialDagCanonicoCompactado (dagFormula (paraCNF f)))).estado.tabela.length ≤
        (codificaSoFormula f).length ^ c * (2 * (codificaSoFormula f).length + 2) := by
  obtain ⟨bs, hfb, hd, hw⟩ := hf
  have h := tabela_nos_blocos (c * Nat.log 2 (codificaSoFormula f).length) bs hd hw m
  rw [← hfb] at h
  have ht := tamanho_le_fita f
  have hpow := dois_elevado_ao_log c (codificaSoFormula f).length (fita_positiva f).ne'
  refine le_trans h (Nat.mul_le_mul hpow ?_)
  omega

/-- ★ Para cada `c`, a classe dos blocos de largura até `c·⌊log₂ N⌋` tem cota polinomial, `X^c·(2X + 2)`, no
comprimento da fita, em todos os prefixos da ordem lida. -/
theorem cota_polinomial_nos_blocos_log (c : ℕ) : CotaPolinomialPulando (ClasseDosBlocosLog c) := by
  refine ⟨Polynomial.X ^ c * (Polynomial.C 2 * Polynomial.X + Polynomial.C 2), ?_⟩
  intro f hf m
  have e : (Polynomial.X ^ c * (Polynomial.C 2 * Polynomial.X + Polynomial.C 2) : Polynomial ℕ).eval
      (codificaSoFormula f).length =
        (codificaSoFormula f).length ^ c * (2 * (codificaSoFormula f).length + 2) := by
    simp
  rw [e]
  exact tabela_nos_blocos_log c f hf m

end TGLExt.OsBlocosDeLarguraLogaritmica
