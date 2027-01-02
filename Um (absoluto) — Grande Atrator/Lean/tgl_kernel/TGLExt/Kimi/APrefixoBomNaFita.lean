import TGLExt.Kimi.AFechamentoDoProdutorDaBaixaEsperanca

set_option autoImplicit false

/-!
# Um prefixo bom na fita

Um prefixo bom é calculável em tempo polinomial e, em toda fórmula satisfazível, satisfaz a cota
diádica `A f p < 2 ^ nomesDaFita f`.  O laço de baixa esperança começa nesse prefixo, conserva a
cota e extrai uma palavra final suficientemente longa.  Essa palavra passa na verificadora, de modo
que a existência de um prefixo bom fornece `AFronteira`.  A estrutura é uma hipótese; nenhum
habitante é fornecido.
-/

noncomputable section

namespace TGLExt.Kimi.APrefixoBomNaFita

open Turing
open TGLExt TGLExt.TraducaoTuring TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.AConferenciaIncremental TGLExt.AOrdemFielNaFita
open TGLExt.Kimi.AFracaoDiadicaDoCusto
open TGLExt.Kimi.AEstimadorNaFita TGLExt.Kimi.AMaquinaDaFracaoDiadica
open TGLExt.Kimi.AProdutorDaBaixaEsperanca
open CLRS.Chapter34.Turing.PolyBuilder

/-- Um prefixo polinomial que satisfaz a cota diádica em toda fórmula satisfazível. -/
structure PrefixoBomNaFita where
  prefixo : FormulaCrua → List Bool
  polinomial : Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaBits prefixo)
  bom : ∀ f, satisfazivel f → A f (prefixo f) < 2 ^ nomesDaFita f

/-- A palavra obtida pelo laço de baixa esperança a partir do prefixo fornecido. -/
def leitorDoPrefixo (P : PrefixoBomNaFita) (f : FormulaCrua) : List Bool :=
  ((passoBaixo^[(codificaEntrada (f, P.prefixo f)).length + 1]) (f, P.prefixo f)).2

/-- O relógio a partir de qualquer prefixo ainda cobre todos os nomes da fita. -/
theorem nomes_le_relogio_do_prefixo (f : FormulaCrua) (p : List Bool) :
    nomesDaFita f ≤ (codificaEntrada (f, p)).length + 1 := by
  have hn := nomes_le_horizonte f
  have hc : (codificaSoFormula f).length ≤ (codificaEntrada (f, p)).length := by
    simp [codificaSoFormula, codificaEntrada, codificaBits]
  unfold horizonteDoNome at hn
  omega

/-- A palavra final é longa o bastante para conter todas as letras da fórmula. -/
theorem leitorDoPrefixo_length (P : PrefixoBomNaFita) (f : FormulaCrua) :
    nomesDaFita f ≤ (leitorDoPrefixo P f).length := by
  unfold leitorDoPrefixo
  rw [iterado_passoBaixo_length]
  have hn := nomes_le_relogio_do_prefixo f (P.prefixo f)
  omega

/-- A iteração a partir de um prefixo bom preserva a cota diádica. -/
theorem leitorDoPrefixo_baixo (P : PrefixoBomNaFita) (f : FormulaCrua)
    (hf : satisfazivel f) : Baixo f (leitorDoPrefixo P f) := by
  have hb : Baixo f (P.prefixo f) := P.bom f hf
  have h := baixo_iterado (f, P.prefixo f)
    ((codificaEntrada (f, P.prefixo f)).length + 1) hb
  rw [iterado_passoBaixo_fst] at h
  exact h

/-- Para uma fórmula satisfazível, a palavra extraída passa na verificadora. -/
theorem leitorDoPrefixo_certo (P : PrefixoBomNaFita) (f : FormulaCrua)
    (hf : satisfazivel f) : verificaNaFita f (leitorDoPrefixo P f) = true := by
  have hlen := leitorDoPrefixo_length P f
  exact verifica_de_custo_zero f (leitorDoPrefixo P f) hlen
    (custo_zero_depois f (leitorDoPrefixo P f) hlen (leitorDoPrefixo_baixo P f hf))

/-- A entrada fórmula–prefixo e a palavra final são calculadas em tempo polinomial. -/
theorem maquinaDoLeitorDoPrefixo (P : PrefixoBomNaFita) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaBits (leitorDoPrefixo P)) := by
  obtain ⟨PM⟩ := P.polinomial
  let PM' : TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaBits (P.prefixo f)) := trocaSaida PM (fun _ => rfl)
  let J := junta Fronteira418.formulaComoPalavra PM'
  let W : TM2ComputableInPolyTime codificaSoFormula codificaEntrada
      (fun f => (f, P.prefixo f)) :=
    trocaSaida J (fun f => by simp [codificaSoFormula, codificaEntrada, codificaBits])
  obtain ⟨M⟩ := maquinaDoCaminhoIterado
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch W M)
  let S := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch C
    (listMap_computableInPolyTime Fronteira418.bitParaSimbolo))
  exact ⟨trocaSaida S (fun f => by
    simp only [Function.comp_def, id_eq]
    exact bitParaSimbolo_bits (leitorDoPrefixo P f))⟩

/-- Um prefixo bom polinomial fornece um Nome na fita e, portanto, a fronteira. -/
theorem a_fronteira_de_um_prefixo_bom : Nonempty PrefixoBomNaFita → AFronteira := by
  rintro ⟨P⟩
  apply o_nome_na_fita_da_a_fronteira
  exact ⟨leitorDoPrefixo P, leitorDoPrefixo_certo P, maquinaDoLeitorDoPrefixo P⟩

#print axioms a_fronteira_de_um_prefixo_bom

end TGLExt.Kimi.APrefixoBomNaFita
