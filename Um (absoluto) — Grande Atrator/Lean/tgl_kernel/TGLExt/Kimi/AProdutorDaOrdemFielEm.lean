import TGLExt.Kimi.AAlvoDoProdutorDaOrdemFiel

set_option autoImplicit false

/-!
# O produtor da ordem fiel restrito a uma classe

`ProdutorDaOrdemFielEm C` reúne uma função da fórmula à ordem, a fidelidade dessa ordem para as
fórmulas da classe `C` e a realização polinomial da mesma função por uma TM2.

A restrição de classes preserva literalmente a função `ordem` e sua realização na fita. Na classe
total, a estrutura é equivalente a `OrdemFielNaFita` e se converte em `ProdutorDaOrdemFiel`.
-/

namespace TGLExt.AOrdemFielNaFita

open Turing
open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica

/-- Produtor polinomial cuja fidelidade é exigida somente nas fórmulas da classe `C`. -/
structure ProdutorDaOrdemFielEm (C : FormulaCrua → Prop) where
  ordem : FormulaCrua → List Bool × List ℕ
  fiel : ∀ f, C f → OrdemFielCrua f (ordem f).1 (ordem f).2
  polinomial : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaOrdem ordem)

/-- Se `C` está contida em `D`, um produtor em `D` se restringe a `C` sem trocar ordem ou máquina. -/
theorem produtor_da_ordem_fiel_em_restricao {C D : FormulaCrua → Prop}
    (hCD : ∀ f, C f → D f) (h : Nonempty (ProdutorDaOrdemFielEm D)) :
    Nonempty (ProdutorDaOrdemFielEm C) := by
  obtain ⟨p⟩ := h
  exact ⟨{
    ordem := p.ordem
    fiel := fun f hf => p.fiel f (hCD f hf)
    polinomial := p.polinomial
  }⟩

/-- Na classe total, existir um produtor restrito equivale a `OrdemFielNaFita`. -/
theorem o_produtor_da_ordem_fiel_total_e_a_ordem_fiel_na_fita :
    Nonempty (ProdutorDaOrdemFielEm (fun _ => True)) ↔ OrdemFielNaFita := by
  constructor
  · rintro ⟨p⟩
    exact ⟨p.ordem, fun f => p.fiel f trivial, p.polinomial⟩
  · rintro ⟨ordem, fiel, polinomial⟩
    exact ⟨{
      ordem := ordem
      fiel := fun f _ => fiel f
      polinomial := polinomial
    }⟩

/-- Pela equivalência já estabelecida, o produtor na classe total equivale a `AFronteira`. -/
theorem o_produtor_da_ordem_fiel_total_e_a_fronteira :
    Nonempty (ProdutorDaOrdemFielEm (fun _ => True)) ↔ AFronteira :=
  Iff.trans o_produtor_da_ordem_fiel_total_e_a_ordem_fiel_na_fita
    TGLExt.AConferenciaIncremental.a_ordem_fiel_na_fita_e_a_fronteira_sem_condicao

/-- Na classe total, o produtor restrito se converte no produtor incondicional já existente. -/
def ProdutorDaOrdemFielEm.paraProdutorDaOrdemFiel
    (p : ProdutorDaOrdemFielEm (fun _ => True)) : ProdutorDaOrdemFiel where
  ordem := p.ordem
  fiel := fun f => p.fiel f trivial
  polinomial := p.polinomial

#print axioms produtor_da_ordem_fiel_em_restricao
#print axioms o_produtor_da_ordem_fiel_total_e_a_ordem_fiel_na_fita
#print axioms o_produtor_da_ordem_fiel_total_e_a_fronteira

end TGLExt.AOrdemFielNaFita
