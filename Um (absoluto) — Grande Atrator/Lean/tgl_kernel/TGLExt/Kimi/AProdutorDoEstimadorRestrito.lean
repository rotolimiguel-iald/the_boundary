import TGLExt.Kimi.AEstimadorRestritoNaFita
import TGLExt.Kimi.AFechamentoDoProdutorDaBaixaEsperanca

set_option autoImplicit false

/-!
# O produtor da ordem fiel obtido de um estimador restrito

A rodada consulta o estimador nos dois filhos do prefixo, preferindo `false`, depois `true`, e usando
`false` como valor total fora da invariante.  Sob `C f` e `satisfazivel f`, a aceitação começa na
raiz e é preservada até `horizonteDoNome f`; a lei terminal transforma o prefixo final em um Nome.
A máquina recebe somente `codificaSoFormula` e escreve `codificaOrdem (palavra, [])`.
-/

noncomputable section

namespace TGLExt.Kimi.AProdutorDoEstimadorRestrito

open Turing
open TGLExt TGLExt.TraducaoTuring TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.AConferenciaIncremental TGLExt.AOrdemFielNaFita
open TGLExt.Kimi.AEstimadorNaFita
open TGLExt.Kimi.AEstimadorRestritoNaFita
open TGLExt.Kimi.AMaquinaDaFracaoDiadica
open TGLExt.Kimi.AProdutorDaBaixaEsperanca
open CLRS.Chapter34.Turing.PolyBuilder

/-- Prefere o filho `false` aceito; senão o filho `true` aceito; fora da invariante, usa `false`. -/
def bitEscolhidoPor {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (f : FormulaCrua) (p : List Bool) : Bool :=
  if E.U f (p ++ [false]) then false
  else if E.U f (p ++ [true]) then true else false

/-- O teste de um filho fixo é a composição do adaptador de filho com o estimador. -/
noncomputable def maquinaDoTesteDoFilhoPor {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (b : Bool) : TM2ComputableInPolyTime codificaEntrada Turing.TM2Comp.boolEncoding
      (fun q => E.U q.1 (q.2 ++ [b])) := by
  let M := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (maquinaDoFilho b) (Classical.choice E.polinomial))
  exact trocaSaida M (fun _ => rfl)

/-- As duas consultas alimentam seletores polinomiais e produzem o bit como símbolo da fita. -/
noncomputable def maquinaDoBitEscolhidoPor {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C) :
    TM2ComputableInPolyTime codificaEntrada id
      (fun q => [Fronteira418.bitParaSimbolo (bitEscolhidoPor E q.1 q.2)]) := by
  let I := Fronteira418.selecaoEntreMaquinas (maquinaDoTesteDoFilhoPor E true)
    (maquinaBitConstante true) (maquinaBitConstante false)
    Fronteira418.encodeSimbolo Fronteira418.decodeSimbolo Fronteira418.decode_encodeSimbolo
  let O := Fronteira418.selecaoEntreMaquinas (maquinaDoTesteDoFilhoPor E false)
    (maquinaBitConstante false) I
    Fronteira418.encodeSimbolo Fronteira418.decodeSimbolo Fronteira418.decode_encodeSimbolo
  exact trocaSaida O (fun q => by
    simp only [id_eq]
    cases hf : E.U q.1 (q.2 ++ [false]) <;>
      cases ht : E.U q.1 (q.2 ++ [true]) <;> simp [bitEscolhidoPor, hf, ht])

/-- Uma rodada conserva a fórmula e acrescenta o bit escolhido pelo estimador. -/
def passoEstimador {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (q : FormulaCrua × List Bool) : FormulaCrua × List Bool :=
  (q.1, q.2 ++ [bitEscolhidoPor E q.1 q.2])

/-- A rodada completa concatena a entrada preservada com o bit escolhido. -/
noncomputable def maquinaDoPassoEstimador {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C) :
    TM2ComputableInPolyTime codificaEntrada codificaEntrada (passoEstimador E) := by
  let J := junta (Fronteira418.identidadeComoPalavra codificaEntrada)
    (maquinaDoBitEscolhidoPor E)
  exact trocaSaida J (fun q => codificaEntrada_filho q (bitEscolhidoPor E q.1 q.2))

/-- Cada rodada aumenta a codificação em exatamente uma célula. -/
theorem passoEstimador_cresce {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (q : FormulaCrua × List Bool) :
    (codificaEntrada (passoEstimador E q)).length ≤ (codificaEntrada q).length + 1 := by
  unfold passoEstimador
  rw [← codificaEntrada_filho]
  simp

/-- Antes do horizonte, o bit total escolhido leva um prefixo aceito a um filho aceito. -/
theorem bitEscolhidoPor_aceito {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (f : FormulaCrua) (p : List Bool) (hf : C f) (hlen : p.length < horizonteDoNome f)
    (h : E.U f p = true) : E.U f (p ++ [bitEscolhidoPor E f p]) = true := by
  cases hfalse : E.U f (p ++ [false]) with
  | true => simp [bitEscolhidoPor, hfalse]
  | false =>
      cases htrue : E.U f (p ++ [true]) with
      | true => simp [bitEscolhidoPor, hfalse, htrue]
      | false =>
          exfalso
          rcases E.desce f p hf h hlen with hfilho | hfilho
          · simp [hfalse] at hfilho
          · simp [htrue] at hfilho

/-- A fórmula permanece inalterada por qualquer número de rodadas. -/
theorem iterado_passoEstimador_fst {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (q : FormulaCrua × List Bool) (k : ℕ) :
    (((passoEstimador E)^[k]) q).1 = q.1 := by
  induction k generalizing q with
  | zero => rfl
  | succ k ih =>
      rw [Function.iterate_succ_apply]
      exact ih (passoEstimador E q)

/-- Depois de `k` rodadas na raiz, o prefixo tem comprimento exatamente `k`. -/
theorem iterado_passoEstimador_length {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (q : FormulaCrua × List Bool) (k : ℕ) :
    (((passoEstimador E)^[k]) q).2.length = q.2.length + k := by
  induction k with
  | zero => simp
  | succ k ih =>
      rw [Function.iterate_succ_apply']
      simp only [passoEstimador, List.length_append, List.length_singleton]
      omega

/-- Enquanto o horizonte não é ultrapassado, as rodadas preservam a aceitação. -/
theorem aceito_iterado {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (q : FormulaCrua × List Bool) (hf : C q.1) :
    ∀ k : ℕ, q.2.length + k ≤ horizonteDoNome q.1 → E.U q.1 q.2 = true →
      E.U (((passoEstimador E)^[k]) q).1 (((passoEstimador E)^[k]) q).2 = true := by
  intro k
  induction k generalizing q with
  | zero => intro _ h; exact h
  | succ k ih =>
      intro hlen h
      rw [Function.iterate_succ_apply]
      apply ih (passoEstimador E q) hf
      · simp only [passoEstimador, List.length_append, List.length_singleton]
        omega
      · exact bitEscolhidoPor_aceito E q.1 q.2 hf (by omega) h

/-- Da raiz de uma fórmula satisfazível da classe, a aceitação vale até o horizonte. -/
theorem aceito_ate_horizonte {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (f : FormulaCrua) (hf : C f) (hs : satisfazivel f) (k : ℕ)
    (hk : k ≤ horizonteDoNome f) :
    E.U (((passoEstimador E)^[k]) (f, [])).1 (((passoEstimador E)^[k]) (f, [])).2 = true := by
  apply aceito_iterado E (f, []) hf k
  · simpa using hk
  · exact E.raiz f hf hs

/-- O laço genérico seguido da extração calcula a palavra depois do relógio da entrada. -/
theorem maquinaDoCaminhoIteradoPor {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C) :
    Nonempty (TM2ComputableInPolyTime codificaEntrada id
      (fun q => (((passoEstimador E)^[(codificaEntrada q).length + 1]) q).2)) := by
  let L := Classical.choice (TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial
    (maquinaDoPassoEstimador E) Simbolo.sep 1 (passoEstimador_cresce E))
  let M := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch L maquinaDoPrefixoBaixo)
  exact ⟨trocaSaida M (fun _ => rfl)⟩

/-- A palavra obtida depois de exatamente `horizonteDoNome f` escolhas. -/
def leitorDoEstimador {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (f : FormulaCrua) : List Bool :=
  (((passoEstimador E)^[horizonteDoNome f]) (f, [])).2

/-- O leitor final é calculado por uma TM2 polinomial que recebe somente a fórmula. -/
theorem maquinaDoLeitorDoEstimador {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaBits (leitorDoEstimador E)) := by
  obtain ⟨M⟩ := maquinaDoCaminhoIteradoPor E
  let M0 : TM2ComputableInPolyTime codificaSoFormula id (leitorDoEstimador E) :=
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
    exact bitParaSimbolo_bits (leitorDoEstimador E f))⟩

/-- O comprimento final é exatamente o horizonte. -/
theorem leitorDoEstimador_length {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (f : FormulaCrua) : (leitorDoEstimador E f).length = horizonteDoNome f := by
  have h := iterado_passoEstimador_length E (f, []) (horizonteDoNome f)
  simpa [leitorDoEstimador] using h

/-- Sob `C f` e satisfazibilidade, a lei terminal certifica a palavra final. -/
theorem leitorDoEstimador_certo {C : FormulaCrua → Prop} (E : EstimadorNaFitaEm C)
    (f : FormulaCrua) (hf : C f) (hs : satisfazivel f) :
    verificaNaFita f (leitorDoEstimador E f) = true := by
  apply E.terminal f (leitorDoEstimador E f) hf
  · rw [leitorDoEstimador_length]
  · have h := aceito_ate_horizonte E f hf hs (horizonteDoNome f) le_rfl
    rw [iterado_passoEstimador_fst] at h
    exact h

/-- Um estimador restrito produz polinomialmente uma ordem fiel na mesma classe restrita. -/
theorem o_produtor_do_estimador_restrito {C : FormulaCrua → Prop} :
    Nonempty (EstimadorNaFitaEm C) → Nonempty (ProdutorDaOrdemFielEm C) := by
  rintro ⟨E⟩
  refine ⟨{
    ordem := fun f => (leitorDoEstimador E f, [])
    fiel := fun f hf => o_nome_e_ordem_fiel_com_a_lista_vazia f (leitorDoEstimador E f)
      (fun hs => leitorDoEstimador_certo E f hf hs)
    polinomial := ?_ }⟩
  obtain ⟨M⟩ := maquinaDoLeitorDoEstimador E
  exact ⟨trocaSaida M (fun f => by
    simp [codificaOrdem, codificaIndices])⟩

#print axioms bitEscolhidoPor_aceito
#print axioms maquinaDoLeitorDoEstimador
#print axioms o_produtor_do_estimador_restrito

end TGLExt.Kimi.AProdutorDoEstimadorRestrito
