import TGLExt.OACEAEsperancaCondicional
import TGLExt.Kimi.AFechamentoDoProdutorDaBaixaEsperanca

set_option autoImplicit false

/-!
# A energia local como estimador restrito

Na raiz, o numerador diádico `A f []` é exatamente a soma local `total (paraCNF f)`.  Na classe de
identificação exata, o critério local portanto fornece a cota exigida pelo produtor de baixa
esperança sempre que a fórmula crua é satisfazível.  O produtor resultante continua restrito: nas
fórmulas insatisfazíveis, a fidelidade da ordem é vazia e não se afirma a cota da raiz.
-/

noncomputable section

namespace TGLExt.Kimi.AEnergiaLocalComoEstimador

open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica TGLExt.AOrdemFielNaFita
open TGLExt.ADerivadaNoZeroELocal TGLExt.OACEAEsperancaCondicional
open Cube418
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.AFracaoDiadicaDoCusto
open TGLExt.Kimi.AProdutorDaBaixaEsperanca

/-- A classe crua da identificação exata: nenhuma atribuição viola mais de uma cláusula. -/
def C1 (f : FormulaCrua) : Prop :=
  ∀ x : Fin (nomesDaFita f) → Bool, custoCNF (paraCNF f) x ≤ 1

/-- No prefixo vazio, todas as extensões formam o universo das atribuições. -/
theorem extensoes_na_raiz (f : FormulaCrua) :
    extensoes (List.finRange (nomesDaFita f)) (atribuicaoDosBits []) = Finset.univ := by
  ext y
  simp [extensoes, valoresDasExtensoes]

/-- A ponte exata entre o numerador diádico na raiz e a energia local. -/
theorem A_vazio_eq_total (f : FormulaCrua) :
    A f [] = total (paraCNF f) := by
  have hfrac := a_fracao_diadica_do_custo f []
  simp only [List.length_nil, List.drop_zero] at hfrac
  have hmedia := espLivre_eq_media_extensoes
    (fun y => (custoCNF (paraCNF f) y : ℝ))
    (List.finRange (nomesDaFita f)) (List.nodup_finRange _) (atribuicaoDosBits [])
  rw [extensoes_na_raiz f] at hmedia
  simp only [Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at hmedia
  have hocc := occupancy (paraCNF f)
  have hoccR : (∑ x : Fin (nomesDaFita f) → Bool, (custoCNF (paraCNF f) x : ℝ)) =
      (total (paraCNF f) : ℝ) := by
    exact_mod_cast hocc
  rw [hoccR] at hmedia
  have hdiv : (A f [] : ℝ) / ((2 ^ nomesDaFita f : ℕ) : ℝ) =
      (total (paraCNF f) : ℝ) / ((2 ^ nomesDaFita f : ℕ) : ℝ) :=
    hfrac.symm.trans hmedia
  have hd : ((2 ^ nomesDaFita f : ℕ) : ℝ) ≠ 0 := by positivity
  have hmul := (div_eq_div_iff hd hd).mp hdiv
  have heq : (A f [] : ℝ) = (total (paraCNF f) : ℝ) := mul_right_cancel₀ hd hmul
  exact_mod_cast heq

/-- A satisfazibilidade crua e a da CNF tipada são a mesma proposição. -/
theorem satisfazivel_iff_sat_paraCNF (f : FormulaCrua) :
    satisfazivel f ↔ SAT (paraCNF f) :=
  (TGLExt.ATetelestaiNaTM2.satisfazivel_iff_satcru f).trans (sat_cru_sse_sat f)

/-- Na classe `C1`, toda fórmula crua satisfazível entra na classe do produtor de baixa esperança. -/
theorem a_raiz_e_baixa_na_identificacao_exata (f : FormulaCrua) (hf : C1 f)
    (hs : satisfazivel f) : A f [] < 2 ^ nomesDaFita f := by
  rw [A_vazio_eq_total]
  exact (onde_o_a_c_e_a_esperanca_a_energia_local_decide (paraCNF f) hf).2.mp
    ((satisfazivel_iff_sat_paraCNF f).mp hs)

/-- `comPar` é a fronteira precisa: é satisfazível, não pertence à identificação exata e seu teste
local estrito falha. -/
theorem comPar_marca_a_fronteira_da_identificacao :
    SAT ORelogioDoPareamento.comPar ∧
      ¬ (∀ x : Fin 2 → Bool, custoCNF ORelogioDoPareamento.comPar x ≤ 1) ∧
      ¬ total ORelogioDoPareamento.comPar < 2 ^ 2 := by
  refine ⟨ORelogioDoPareamento.com_par_tem_nome, by decide +kernel,
    fora_da_identificacao_a_energia_local_erra.2⟩

/-- O produtor de baixa esperança se restringe a `C1`: no caso satisfazível vale a cota da raiz;
no caso insatisfazível, `OrdemFielCrua` é vazia e a mesma ordem e a mesma máquina bastam. -/
theorem o_produtor_da_identificacao_exata :
    Nonempty (ProdutorDaOrdemFielEm C1) := by
  obtain ⟨p⟩ := o_produtor_da_baixa_esperanca
  refine ⟨{
    ordem := p.ordem
    fiel := ?_
    polinomial := p.polinomial }⟩
  intro f hf
  by_cases hs : satisfazivel f
  · exact p.fiel f (a_raiz_e_baixa_na_identificacao_exata f hf hs)
  · exact sem_nome_todo_par_e_ordem_fiel f hs (p.ordem f).1 (p.ordem f).2

#print axioms a_raiz_e_baixa_na_identificacao_exata
#print axioms o_produtor_da_identificacao_exata
#print axioms comPar_marca_a_fronteira_da_identificacao

end TGLExt.Kimi.AEnergiaLocalComoEstimador
