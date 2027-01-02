import TGLExt.Kimi.AProdutorDaBaixaEsperanca

set_option autoImplicit false

/-!
# Fechamento do produtor de baixa esperança

O laço genérico recebe `(f, [])` e executa `|codificaEntrada (f, [])| + 1` rodadas, exatamente o
`horizonteDoNome f`.  A saída é o prefixo produzido.  Sob `C f`, a recorrência mantém a cota baixa;
no horizonte, todas as variáveis foram lidas e a palavra final passa na verificadora.  O produtor
restrito devolve essa palavra com a lista de inversões vazia.  Nenhuma afirmação sobre a classe total,
`AFronteira` ou `P = NP` é feita.
-/

noncomputable section

namespace TGLExt.Kimi.AProdutorDaBaixaEsperanca

open Turing
open TGLExt TGLExt.TraducaoTuring TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.AConferenciaIncremental TGLExt.AOrdemFielNaFita
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.AFracaoDiadicaDoCusto
open TGLExt.Kimi.AMaquinaDaFracaoDiadica
open TGLExt.Kimi.AEstimadorNaFita
open CLRS.Chapter34.Turing.PolyBuilder

/-! ## O bit escolhido preserva a invariante -/

theorem testeBaixo_true (f : FormulaCrua) (p : List Bool) :
    testeBaixo f p = true ↔ Baixo f p := by
  simp [testeBaixo, Baixo]

/-- A escolha total retorna um filho baixo sempre que o prefixo atual é baixo. -/
theorem bitEscolhido_baixo (f : FormulaCrua) (p : List Bool) (h : Baixo f p) :
    Baixo f (p ++ [bitEscolhido f p]) := by
  cases hf : testeBaixo f (p ++ [false]) with
  | true =>
      have hlow := (testeBaixo_true f (p ++ [false])).mp hf
      simpa [bitEscolhido, hf] using hlow
  | false =>
      cases ht : testeBaixo f (p ++ [true]) with
      | true =>
          have hlow := (testeBaixo_true f (p ++ [true])).mp ht
          simpa [bitEscolhido, hf, ht] using hlow
      | false =>
          exfalso
          rcases existe_filho_baixo f p h with hlow | hlow
          · have htest := (testeBaixo_true f (p ++ [false])).mpr hlow
            simp [hf] at htest
          · have htest := (testeBaixo_true f (p ++ [true])).mpr hlow
            simp [ht] at htest

/-- Uma rodada preserva a fórmula e a cota baixa. -/
theorem baixo_passo (q : FormulaCrua × List Bool) (h : Baixo q.1 q.2) :
    Baixo (passoBaixo q).1 (passoBaixo q).2 :=
  bitEscolhido_baixo q.1 q.2 h

/-- A fórmula permanece inalterada por qualquer número de rodadas. -/
theorem iterado_passoBaixo_fst (q : FormulaCrua × List Bool) (k : ℕ) :
    ((passoBaixo^[k]) q).1 = q.1 := by
  induction k generalizing q with
  | zero => rfl
  | succ k ih =>
      rw [Function.iterate_succ_apply]
      exact ih (passoBaixo q)

/-- Cada iteração acrescenta uma posição ao prefixo. -/
theorem iterado_passoBaixo_length (q : FormulaCrua × List Bool) (k : ℕ) :
    ((passoBaixo^[k]) q).2.length = q.2.length + k := by
  induction k with
  | zero => simp
  | succ k ih =>
      rw [Function.iterate_succ_apply']
      simp only [passoBaixo, List.length_append, List.length_singleton]
      omega

/-- A cota baixa vale depois de qualquer número de rodadas a partir de qualquer estado baixo. -/
theorem baixo_iterado (q : FormulaCrua × List Bool) (k : ℕ) (h : Baixo q.1 q.2) :
    Baixo ((passoBaixo^[k]) q).1 ((passoBaixo^[k]) q).2 := by
  induction k generalizing q with
  | zero => exact h
  | succ k ih =>
      rw [Function.iterate_succ_apply]
      exact ih (passoBaixo q) (baixo_passo q h)

/-! ## Extração da palavra depois do laço -/

/-- Controle que apaga fórmula e divisória e copia a testemunha. -/
inductive ModoSaidaBaixa where
  | formula | bits
  deriving DecidableEq, Fintype

def acaoSaidaBaixa : ModoSaidaBaixa → Simbolo → Option Simbolo × ModoSaidaBaixa
  | .formula, .sep => (none, .bits)
  | .formula, _ => (none, .formula)
  | .bits, .zero => (some .zero, .bits)
  | .bits, .um => (some .um, .bits)
  | .bits, _ => (none, .bits)

def specSaidaBaixa : MapaComEstadoSpec ModoSaidaBaixa := ⟨.formula, acaoSaidaBaixa⟩

theorem saidaBaixa_correto (q : FormulaCrua × List Bool) :
    reescreveComEstado specSaidaBaixa (codificaEntrada q) = codificaBits q.2 := by
  rw [codificaEntrada_em_partes]
  change reescreveComEstadoDe specSaidaBaixa .formula _ = _
  rw [reescreve_pula specSaidaBaixa .formula (corpoDaFormula q.1) _ (fun x hx => by
    have hne : x ≠ Simbolo.sep := simbolos_do_corpo q.1 x hx
    cases x <;> first | rfl | exact absurd rfl hne)]
  rw [reescreve_um specSaidaBaixa .formula .bits Simbolo.sep _ rfl]
  simpa [reescreveComEstadoDe] using
    reescreve_copia specSaidaBaixa .bits (codificaBits q.2) [] (fun x hx => by
      rcases simbolos_dos_bits q.2 x hx with rfl | rfl <;> rfl)

/-- Extrai a palavra booleana de uma entrada fórmula–prefixo. -/
noncomputable def maquinaDoPrefixoBaixo :
    TM2ComputableInPolyTime codificaEntrada id (fun q => q.2) := by
  let S : TM2ComputableInPolyTime codificaEntrada id (fun q => codificaBits q.2) :=
    trocaSaida (naEntrada codificaEntrada (mapa specSaidaBaixa)) saidaBaixa_correto
  let M := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch S
    (listMap_computableInPolyTime simboloParaBit))
  exact trocaSaida M (fun q => by
    simp only [Function.comp_def, id_eq]
    exact simboloParaBit_codificaBits q.2)

/-- O laço genérico seguido da extração calcula a palavra depois do relógio da entrada. -/
theorem maquinaDoCaminhoIterado :
    Nonempty (TM2ComputableInPolyTime codificaEntrada id
      (fun q => ((passoBaixo^[(codificaEntrada q).length + 1]) q).2)) := by
  let L := Classical.choice (TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial
    maquinaDoPassoBaixo Simbolo.sep 1 passoBaixo_cresce)
  let M := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch L maquinaDoPrefixoBaixo)
  exact ⟨trocaSaida M (fun _ => rfl)⟩

/-! ## O leitor e sua correção na classe `C` -/

/-- A palavra obtida depois de exatamente `horizonteDoNome f` escolhas. -/
def leitorBaixo (f : FormulaCrua) : List Bool :=
  ((passoBaixo^[horizonteDoNome f]) (f, [])).2

/-- O relógio do laço genérico na raiz é exatamente o horizonte já existente. -/
theorem relogio_inicial (f : FormulaCrua) :
    (codificaEntrada (f, [])).length + 1 = horizonteDoNome f := rfl

/-- O leitor final é calculado por uma TM2 polinomial que recebe somente a fórmula. -/
theorem maquinaDoLeitorBaixo :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaBits leitorBaixo) := by
  obtain ⟨M⟩ := maquinaDoCaminhoIterado
  let M0 : TM2ComputableInPolyTime codificaSoFormula id leitorBaixo :=
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := fun f => by
        have h := M.outputsFun (f, [])
        rw [relogio_inicial] at h
        exact h }
  let S := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch M0
    (listMap_computableInPolyTime Fronteira418.bitParaSimbolo))
  exact ⟨trocaSaida S (fun f => by
    simp only [Function.comp_def, id_eq]
    exact bitParaSimbolo_bits (leitorBaixo f))⟩

/-- O comprimento final é exatamente o horizonte. -/
theorem leitorBaixo_length (f : FormulaCrua) :
    (leitorBaixo f).length = horizonteDoNome f := by
  have h := iterado_passoBaixo_length (f, []) (horizonteDoNome f)
  simpa [leitorBaixo] using h

/-- Sob `C f`, a palavra final ainda satisfaz a cota diádica. -/
theorem leitorBaixo_baixo (f : FormulaCrua) (hf : C f) : Baixo f (leitorBaixo f) := by
  have h := baixo_iterado (f, []) (horizonteDoNome f) hf
  rw [iterado_passoBaixo_fst] at h
  exact h

/-- O horizonte existente cobre todos os nomes da fita, inclusive para a fórmula vazia. -/
theorem nomes_le_horizonte (f : FormulaCrua) : nomesDaFita f ≤ horizonteDoNome f := by
  have hn : nomesDaFita f ≤ (codificaSoFormula f).length := by
    simp [nomesDaFita, codificaSoFormula, codificaEntrada, codificaBits]
  unfold horizonteDoNome
  omega

/-- Correção do leitor: sob a restrição `C`, a palavra final passa em `verificaNaFita`. -/
theorem leitorBaixo_certo (f : FormulaCrua) (hf : C f) :
    verificaNaFita f (leitorBaixo f) = true := by
  have hlen : nomesDaFita f ≤ (leitorBaixo f).length := by
    rw [leitorBaixo_length]
    exact nomes_le_horizonte f
  exact verifica_de_custo_zero f (leitorBaixo f) hlen
    (custo_zero_depois f (leitorBaixo f) hlen (leitorBaixo_baixo f hf))

/-- **E1 concluído:** um habitante real do produtor da ordem fiel na classe de baixa esperança.
A palavra é o Nome produzido e a lista de inversões é vazia; o teorema não diz respeito à classe total. -/
theorem o_produtor_da_baixa_esperanca : Nonempty (ProdutorDaOrdemFielEm C) := by
  refine ⟨{
    ordem := fun f => (leitorBaixo f, [])
    fiel := fun f hf => o_nome_e_ordem_fiel_com_a_lista_vazia f (leitorBaixo f)
      (fun _ => leitorBaixo_certo f hf)
    polinomial := ?_ }⟩
  obtain ⟨M⟩ := maquinaDoLeitorBaixo
  exact ⟨trocaSaida M (fun f => by
    simp [codificaOrdem, codificaIndices])⟩

#print axioms existe_filho_baixo
#print axioms maquinaDoLeitorBaixo
#print axioms o_produtor_da_baixa_esperanca

end TGLExt.Kimi.AProdutorDaBaixaEsperanca
