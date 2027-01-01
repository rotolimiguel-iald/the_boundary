import TGLExt.AConferenciaIncremental

set_option autoImplicit false

/-!
# O alvo do produtor da ordem fiel

`ProdutorDaOrdemFiel` reúne a função que recebe somente a fórmula e produz `(w, σ)`, a prova de que
todo par produzido é uma ordem fiel da fórmula e a realização dessa função por uma TM2 polinomial.

* `a_fronteira_de_um_produtor`: um habitante da estrutura fornece `AFronteira`.
* `o_produtor_da_ordem_fiel_e_a_fronteira`: a existência do produtor equivale a `AFronteira`.

A estrutura não contém um habitante. `AFronteira` segue [OPEN].
-/

namespace TGLExt.AOrdemFielNaFita

open Turing
open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica

/-- O produtor ausente: uma função fiel da fórmula à ordem e sua realização polinomial na fita. -/
structure ProdutorDaOrdemFiel where
  ordem : FormulaCrua → List Bool × List ℕ
  fiel : ∀ f, OrdemFielCrua f (ordem f).1 (ordem f).2
  polinomial : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaOrdem ordem)

/-- Os campos do produtor formam exatamente a hipótese `OrdemFielNaFita`. -/
def ProdutorDaOrdemFiel.paraOrdemFielNaFita (p : ProdutorDaOrdemFiel) : OrdemFielNaFita :=
  ⟨p.ordem, p.fiel, p.polinomial⟩

/-- Um produtor da ordem fiel fornece a fronteira pela conferência incremental. -/
theorem a_fronteira_de_um_produtor (p : ProdutorDaOrdemFiel) : AFronteira :=
  TGLExt.AConferenciaIncremental.a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao.mp
    p.paraOrdemFielNaFita

/-- A existência do produtor é suficiente para a fronteira. -/
theorem a_fronteira_se_existe_um_produtor (h : Nonempty ProdutorDaOrdemFiel) : AFronteira := by
  obtain ⟨p⟩ := h
  exact a_fronteira_de_um_produtor p

/-- A fronteira fornece o produtor pela volta já provada. -/
theorem existe_um_produtor_se_a_fronteira (h : AFronteira) : Nonempty ProdutorDaOrdemFiel := by
  obtain ⟨ordem, hfiel, hp⟩ :=
    TGLExt.AConferenciaIncremental.a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao.mpr h
  exact ⟨{ ordem := ordem, fiel := hfiel, polinomial := hp }⟩

/-- O alvo restante: existe um produtor da ordem fiel se, e somente se, vale a fronteira. -/
theorem o_produtor_da_ordem_fiel_e_a_fronteira : Nonempty ProdutorDaOrdemFiel ↔ AFronteira :=
  ⟨a_fronteira_se_existe_um_produtor, existe_um_produtor_se_a_fronteira⟩

#print axioms a_fronteira_de_um_produtor
#print axioms o_produtor_da_ordem_fiel_e_a_fronteira

end TGLExt.AOrdemFielNaFita
