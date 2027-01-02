import TGLExt.Kimi.AParidadeDoNomeUnico
import TGLExt.Kimi.AEnergiaLocalComoEstimador
import TGLExt.Kimi.AEstimadorRestritoNaFita

set_option autoImplicit false

/-!
# A classe de no máximo um Nome na linguagem crua da fita

A contagem é feita na CNF tipada `paraCNF f`, cuja satisfazibilidade já foi identificada com a da
fórmula crua. Os teoremas abaixo transportam a decisão pela paridade para essa linguagem. Eles são
resultados funcionais sob a promessa de classe; não constroem uma TM2 nem afirmam `AFronteira`.
-/

namespace TGLExt.Kimi.AClasseDoNomeUnicoNaFita

open Turing
open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.Kimi.AParidadeDoNomeUnico
open TGLExt.Kimi.AEnergiaLocalComoEstimador
open TGLExt.Kimi.AEstimadorRestritoNaFita
open TGLExt.Kimi.AEstimadorNaFita

/-- A classe crua de E4(ii): a CNF tipada correspondente tem zero ou um Nome. -/
def NoMaximoUmNome (f : FormulaCrua) : Prop := nomes (paraCNF f) ≤ 1

/-- Na classe prometida, paridade um é exatamente a satisfazibilidade da fórmula na fita. -/
theorem paridade_um_sse_satisfazivel (f : FormulaCrua) (hf : NoMaximoUmNome f) :
    paridadeDoNome (paraCNF f) = 1 ↔ satisfazivel f :=
  (a_paridade_e_um_sse_sat (paraCNF f) hf).trans (satisfazivel_iff_sat_paraCNF f).symm

/-- Na mesma classe, paridade zero é exatamente a ausência de Nome na fita. -/
theorem paridade_zero_sse_nao_satisfazivel (f : FormulaCrua) (hf : NoMaximoUmNome f) :
    paridadeDoNome (paraCNF f) = 0 ↔ ¬ satisfazivel f :=
  (a_paridade_e_zero_sse_nao_sat (paraCNF f) hf).trans (not_congr (satisfazivel_iff_sat_paraCNF f)).symm

/-- A forma Booleana do reconhecedor de paridade, ainda sem uma máquina de tempo polinomial. -/
theorem reconhecedor_da_paridade_na_fita (f : FormulaCrua) (hf : NoMaximoUmNome f) :
    reconhecedorDaParidade (nomesDaFita f) (paraCNF f) = true ↔ satisfazivel f := by
  exact (reconhecedor_da_paridade_correto (paraCNF f) hf).trans
    (satisfazivel_iff_sat_paraCNF f).symm

/-- O alvo restrito de E4(ii): a mesma TM2 do estimador, com as três leis sob `NoMaximoUmNome`.
Nenhum habitante é introduzido por esta definição. -/
def AlvoDoEstimadorDoNomeUnico : Prop := Nonempty (EstimadorNaFitaEm NoMaximoUmNome)

/-- Se o alvo restrito for habitado, sua leitura na raiz decide exatamente as fórmulas da classe. -/
theorem raiz_do_estimador_do_nome_unico (E : EstimadorNaFitaEm NoMaximoUmNome)
    (f : FormulaCrua) (hf : NoMaximoUmNome f) : E.U f [] = decideSAT f :=
  estimador_na_raiz_decide_em E f hf

/-- Um decisor polinomial das extensões, correto na classe de no máximo um Nome, habita E4(ii). -/
theorem alvo_do_nome_unico_de_decisor_das_extensoes
    (d : FormulaCrua × List Bool → Bool)
    (D : TM2ComputableInPolyTime codificaEntrada (fun b : Bool => [b]) d)
    (hd : ∀ f u, NoMaximoUmNome f → (Extensao (f, u) ↔ d (f, u) = true)) :
    AlvoDoEstimadorDoNomeUnico :=
  ⟨estimadorEmDeDecisor NoMaximoUmNome d D hd⟩

#print axioms paridade_um_sse_satisfazivel
#print axioms paridade_zero_sse_nao_satisfazivel
#print axioms reconhecedor_da_paridade_na_fita
#print axioms raiz_do_estimador_do_nome_unico
#print axioms alvo_do_nome_unico_de_decisor_das_extensoes
#print AlvoDoEstimadorDoNomeUnico

end TGLExt.Kimi.AClasseDoNomeUnicoNaFita
