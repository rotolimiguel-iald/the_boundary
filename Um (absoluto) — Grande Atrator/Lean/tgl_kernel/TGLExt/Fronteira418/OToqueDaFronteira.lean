import TGLExt.Fronteira418.OOperadorDaFronteira

set_option autoImplicit false

/-!
# O toque da fronteira: a observação inteira e o eco

Leitura [ONTO], recebida em 24/12/2026: a abertura angular é o passo da TGL; o toque é o
`atoDaFronteira`; o eco recursivo é observar de novo depois de mais um ato.

O que fica em teorema: a observação inteira já é estável no toque, e escrever um quando a
identidade foi preservada decide exatamente a presença do Nome. Isto é uma afirmação sobre a
observação, não uma TM2: a definição ainda menciona o feixe, cuja avaliação direta soma 2^n pesos.
-/

namespace Fronteira418.OperadorDaFronteira

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AMargemEOAcoplamento (feixe)

variable {n : ℕ}

/-- A observação inteira da fórmula no ato `k`. -/
noncomputable def observacao (c : TGLExt.TGLCoupling) (φ : CNF n) (k : ℕ) : ℕ :=
  ⌊feixe φ (passo c) k⌋₊

/-- O eco não muda a observação inteira depois do toque. -/
theorem o_eco_e_idempotente_depois_do_toque (c : TGLExt.TGLCoupling) (φ : CNF n) {k : ℕ}
    (hk : atoDaFronteira n c ≤ k) :
    observacao c φ (k + 1) = observacao c φ k := by
  have h0 : Identidade n (passo c) k := (o_ato_de_identidade c k).2 hk
  have h1 : Identidade n (passo c) (k + 1) :=
    (o_ato_de_identidade c (k + 1)).2 (by omega)
  unfold observacao
  rw [h1 φ, h0 φ]

/-- No ponto de toque, a escrita é um exatamente quando a identidade preservou um Nome. -/
noncomputable def escritaNoToque (c : TGLExt.TGLCoupling) (φ : CNF n) : Bool := by
  classical
  exact decide (1 ≤ feixe φ (passo c) (atoDaFronteira n c))

/-- A escrita no toque lê as duas faces sem erro: um se, e somente se, a fórmula tem Nome. -/
theorem a_escrita_no_toque_e_a_decisao (c : TGLExt.TGLCoupling) (φ : CNF n) :
    escritaNoToque c φ = true ↔ SAT φ := by
  classical
  simp only [escritaNoToque, decide_eq_true_iff]
  exact o_ato_tem_o_referencial c φ

#print axioms Fronteira418.OperadorDaFronteira.o_eco_e_idempotente_depois_do_toque
#print axioms Fronteira418.OperadorDaFronteira.a_escrita_no_toque_e_a_decisao

end Fronteira418.OperadorDaFronteira
