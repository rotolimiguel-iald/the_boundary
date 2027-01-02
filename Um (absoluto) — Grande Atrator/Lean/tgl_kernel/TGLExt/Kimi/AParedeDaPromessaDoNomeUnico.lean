import TGLExt.Kimi.AParidadeDasExtensoesNaFita

set_option autoImplicit false

/-!
# A promessa da paridade das extensões não pode ser removida

A fórmula crua vazia tem uma extensão, mas sua CNF tipada tem largura um e, portanto, dois Nomes.
Sua paridade é zero. Logo o reconhecedor de extensões por paridade não é correto sem a hipótese de
no máximo um Nome. Este é um contraexemplo à ampliação ingênua, não uma refutação de `AFronteira`.
-/

namespace TGLExt.Kimi.AParedeDaPromessaDoNomeUnico

open TGLExt TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.Kimi.AEstimadorNaFita
open TGLExt.Kimi.AClasseDoNomeUnicoNaFita
open TGLExt.Kimi.AParidadeDasExtensoesNaFita

/-- A fórmula vazia tem a extensão vazia. -/
theorem formula_vazia_tem_extensao : Extensao (([] : FormulaCrua), []) := by
  exact ⟨[], rfl⟩

/-- A fórmula vazia tem dois Nomes tipados e está fora da promessa. -/
theorem formula_vazia_fora_da_promessa : ¬ NoMaximoUmNome ([] : FormulaCrua) := by
  unfold NoMaximoUmNome
  have h : nomes (paraCNF ([] : FormulaCrua)) = 2 := by decide +kernel
  omega

/-- A paridade da fórmula vazia com o prefixo vazio é falsa, apesar da extensão existir. -/
theorem paridade_da_formula_vazia_e_falsa :
    dParidadeExtensao (([] : FormulaCrua), []) = false := by
  decide +kernel

/-- O contraexemplo completo à retirada da promessa. -/
theorem a_promessa_nao_pode_sair :
    Extensao (([] : FormulaCrua), []) ∧
      dParidadeExtensao (([] : FormulaCrua), []) = false ∧
      ¬ NoMaximoUmNome ([] : FormulaCrua) :=
  ⟨formula_vazia_tem_extensao, paridade_da_formula_vazia_e_falsa,
    formula_vazia_fora_da_promessa⟩

#print axioms formula_vazia_tem_extensao
#print axioms formula_vazia_fora_da_promessa
#print axioms paridade_da_formula_vazia_e_falsa
#print axioms a_promessa_nao_pode_sair

end TGLExt.Kimi.AParedeDaPromessaDoNomeUnico
