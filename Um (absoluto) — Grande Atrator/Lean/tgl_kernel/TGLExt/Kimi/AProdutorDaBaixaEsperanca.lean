import TGLExt.Kimi.AComparadorDaBaixaEsperanca
import TGLExt.Kimi.AProdutorDaOrdemFielEm
import TGLExt.Kimi.AEstimadorNaFita

set_option autoImplicit false

/-!
# O produtor da baixa esperança diádica

A classe crua exige somente que o numerador da esperança na raiz seja menor que o denominador.
O caminho escolhe, a cada rodada, um filho com a mesma cota.  Antes do fim das variáveis isso
segue da lei da torre; depois dele, a lista livre é vazia e a cota já fornece uma testemunha.
-/

noncomputable section

namespace TGLExt.Kimi.AProdutorDaBaixaEsperanca

open Turing
open TGLExt TGLExt.TraducaoTuring TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.AConferenciaIncremental TGLExt.AOrdemFielNaFita
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.AFracaoDiadicaDoCusto
open TGLExt.Kimi.AMaquinaDaFracaoDiadica
open TGLExt.Kimi.AEstimadorNaFita
open CLRS.Chapter34.Turing.PolyBuilder

/-- A classe restrita deste produtor: esperança média do custo estritamente abaixo de um. -/
def C (f : FormulaCrua) : Prop := A f [] < 2 ^ nomesDaFita f

/-- A cota diádica em um prefixo arbitrário. -/
def Baixo (f : FormulaCrua) (p : List Bool) : Prop := A f p < 2 ^ nomesDaFita f

theorem baixo_esperanca (f : FormulaCrua) (p : List Bool) (h : Baixo f p) :
    BaixaEsperanca viesUniforme (paraCNF f)
      ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p) :=
  a_baixa_esperanca_da_fracao f p h

/-- O primeiro nome ainda livre é exatamente a posição seguinte do prefixo. -/
theorem drop_finRange_cons (n k : ℕ) (h : k < n) :
    (List.finRange n).drop k = (⟨k, h⟩ : Fin n) :: (List.finRange n).drop (k + 1) := by
  rw [List.drop_eq_getElem_cons (by simpa using h)]
  congr 1
  apply Fin.ext
  simp

/-- Acrescentar um bit antes do horizonte das variáveis realiza a atualização da torre. -/
theorem atribuicao_append (n : ℕ) (p : List Bool) (h : p.length < n) (b : Bool) :
    Function.update (atribuicaoDosBits p) (⟨p.length, h⟩ : Fin n) b =
      atribuicaoDosBits (p ++ [b]) := by
  funext j
  by_cases hj : j.val = p.length
  · have hji : j = (⟨p.length, h⟩ : Fin n) := Fin.ext hj
    rw [hji]
    simp [atribuicaoDosBits]
  · have hne : j ≠ (⟨p.length, h⟩ : Fin n) := by
      intro hji
      exact hj (congrArg Fin.val hji)
    rw [Function.update_of_ne hne]
    unfold atribuicaoDosBits
    by_cases hjp : j.val < p.length
    · rw [List.getElem?_append_left hjp]
    · have hpn : p.length ≤ j.val := by omega
      have hjn : j.val ≠ p.length := hj
      have hp : p[j.val]? = none := List.getElem?_eq_none_iff.mpr (by omega)
      have hpa : (p ++ [b])[j.val]? = none :=
        List.getElem?_eq_none_iff.mpr (by simp only [List.length_append, List.length_singleton]; omega)
      rw [hp, hpa]

/-- Depois do fim das variáveis, acrescentar bits não altera a atribuição tipada. -/
theorem atribuicao_append_depois (n : ℕ) (p : List Bool) (h : n ≤ p.length) (b : Bool) :
    (atribuicaoDosBits (p ++ [b]) : Fin n → Bool) = atribuicaoDosBits p := by
  funext j
  simp only [atribuicaoDosBits]
  rw [List.getElem?_append_left (j.isLt.trans_le h)]

/-- Sem letras livres, a cota baixa é exatamente custo zero na atribuição do prefixo. -/
theorem custo_zero_depois (f : FormulaCrua) (p : List Bool)
    (hlen : nomesDaFita f ≤ p.length) (h : Baixo f p) :
    custoCNF (paraCNF f) (atribuicaoDosBits p) = 0 := by
  have hdrop : (List.finRange (nomesDaFita f)).drop p.length = [] :=
    List.drop_eq_nil_iff.mpr (by simpa using hlen)
  have hb := baixo_esperanca f p h
  unfold BaixaEsperanca at hb
  rw [hdrop, espLivre_nil] at hb
  have hnat : custoCNF (paraCNF f) (atribuicaoDosBits p) < 1 := by exact_mod_cast hb
  omega

/-- Sem letras livres, custo zero força o numerador diádico a ser zero. -/
theorem A_zero_depois (f : FormulaCrua) (p : List Bool)
    (hlen : nomesDaFita f ≤ p.length)
    (hc : custoCNF (paraCNF f) (atribuicaoDosBits p) = 0) : A f p = 0 := by
  have hdrop : (List.finRange (nomesDaFita f)).drop p.length = [] :=
    List.drop_eq_nil_iff.mpr (by simpa using hlen)
  have hf := a_fracao_diadica_do_custo f p
  rw [hdrop, espLivre_nil, hc] at hf
  simp only [Nat.cast_zero] at hf
  have hd : ((2 ^ nomesDaFita f : ℕ) : ℝ) ≠ 0 := by positivity
  have hz : (A f p : ℝ) = 0 := by
    rcases (div_eq_zero_iff).mp hf.symm with hA | hD
    · exact hA
    · exact False.elim (hd hD)
  exact_mod_cast hz

/-- Um prefixo baixo depois das variáveis conserva a cota em ambos os filhos. -/
theorem filhos_baixos_depois (f : FormulaCrua) (p : List Bool)
    (hlen : nomesDaFita f ≤ p.length) (h : Baixo f p) :
    Baixo f (p ++ [false]) ∧ Baixo f (p ++ [true]) := by
  have hc := custo_zero_depois f p hlen h
  have hzero : ∀ b : Bool, A f (p ++ [b]) = 0 := by
    intro b
    apply A_zero_depois f (p ++ [b]) (by simp only [List.length_append, List.length_singleton]; omega)
    rw [atribuicao_append_depois (nomesDaFita f) p hlen b]
    exact hc
  constructor
  · unfold Baixo
    rw [hzero false]
    positivity
  · unfold Baixo
    rw [hzero true]
    positivity

/-- Recorrência diádica: um prefixo baixo tem pelo menos um filho baixo, sem excluir prefixos
mais longos que a fórmula. -/
theorem existe_filho_baixo (f : FormulaCrua) (p : List Bool) (h : Baixo f p) :
    Baixo f (p ++ [false]) ∨ Baixo f (p ++ [true]) := by
  by_cases hlen : p.length < nomesDaFita f
  · by_cases hf : Baixo f (p ++ [false])
    · exact Or.inl hf
    · by_cases ht : Baixo f (p ++ [true])
      · exact Or.inr ht
      · exfalso
        have hb := baixo_esperanca f p h
        unfold BaixaEsperanca at hb
        have hAf : 2 ^ nomesDaFita f ≤ A f (p ++ [false]) := Nat.le_of_not_gt hf
        have hAt : 2 ^ nomesDaFita f ≤ A f (p ++ [true]) := Nat.le_of_not_gt ht
        have hEf : 1 ≤ espLivre viesUniforme (fun y => (custoCNF (paraCNF f) y : ℝ))
            ((List.finRange (nomesDaFita f)).drop (p ++ [false]).length)
            (atribuicaoDosBits (p ++ [false])) := by
          rw [a_fracao_diadica_do_custo]
          apply (le_div_iff₀ (by positivity)).mpr
          exact_mod_cast (by simpa using hAf)
        have hEt : 1 ≤ espLivre viesUniforme (fun y => (custoCNF (paraCNF f) y : ℝ))
            ((List.finRange (nomesDaFita f)).drop (p ++ [true]).length)
            (atribuicaoDosBits (p ++ [true])) := by
          rw [a_fracao_diadica_do_custo]
          apply (le_div_iff₀ (by positivity)).mpr
          exact_mod_cast (by simpa using hAt)
        simp only [List.length_append, List.length_singleton] at hEf hEt
        have hdrop := drop_finRange_cons (nomesDaFita f) p.length hlen
        have htower := a_torre viesUniforme (fun y => (custoCNF (paraCNF f) y : ℝ))
          (⟨p.length, hlen⟩ : Fin (nomesDaFita f))
          ((List.finRange (nomesDaFita f)).drop (p.length + 1)) (atribuicaoDosBits p)
        rw [← hdrop, atribuicao_append (nomesDaFita f) p hlen true,
          atribuicao_append (nomesDaFita f) p hlen false] at htower
        simp only [viesUniforme] at htower
        rw [htower] at hb
        norm_num at hb
        nlinarith
  · exact Or.inl (filhos_baixos_depois f p (by omega) h).1

open TGLExt.Kimi.AComparadorDaBaixaEsperanca

/-- Uma palavra longa o bastante e de custo zero passa na verificação crua. -/
theorem verifica_de_custo_zero (f : FormulaCrua) (p : List Bool)
    (hlen : nomesDaFita f ≤ p.length)
    (hc : custoCNF (paraCNF f) (atribuicaoDosBits p) = 0) : verificaNaFita f p = true := by
  unfold verificaNaFita
  rw [List.all_eq_true]
  intro D hD
  have hmem : paraClausula f D ∈ paraCNF f := List.mem_map.mpr ⟨D, hD, rfl⟩
  have hs : satisfeita (paraClausula f D) (atribuicaoDosBits p) = true :=
    (custo_zero_sse_toda_satisfeita _ _).mp hc _ hmem
  unfold satisfeita at hs
  rw [List.any_eq_true] at hs
  rw [List.any_eq_true]
  obtain ⟨l, hl, hvale⟩ := hs
  unfold paraClausula at hl
  obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hl
  refine ⟨r, hr, ?_⟩
  have hi := indice_na_fita f hD hr
  have hn : comoNome (nomesDaFita f) (nomesDaFita_pos f) r.1 = ⟨r.1, hi⟩ :=
    Fin.ext (comoNome_val (nomesDaFita_pos f) hi)
  have hip : r.1 < p.length := hi.trans_le hlen
  have hget : p[r.1]? = some p[r.1] := List.getElem?_eq_getElem hip
  simp [Literal.vale, atribuicaoDosBits, hn, hget] at hvale
  simpa [hget] using hvale

/-- O teste booleano da cota diádica. -/
def testeBaixo (f : FormulaCrua) (p : List Bool) : Bool := decide (A f p < 2 ^ nomesDaFita f)

/-- Preparação da entrada do comparador a partir do numerador já computado. -/
noncomputable def maquinaDaEntradaComparacao :
    TM2ComputableInPolyTime codificaEntrada entradaComparacao
      (fun q => (nomesDaFita q.1, numeradorFixo q.1 q.2)) := by
  let N := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (Classical.choice maquinaDoNumerador)
    (listMap_computableInPolyTime Fronteira418.bitParaSimbolo))
  let N' : TM2ComputableInPolyTime codificaEntrada id
      (fun q => codificaBits (numeradorFixo q.1 q.2)) :=
    trocaSaida N (fun q => by
      simp only [Function.comp_def, id_eq]
      exact bitParaSimbolo_bits _)
  let NS := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch N'
    (prefixo [Simbolo.sep]))
  exact trocaSaida (junta maquinaDosTicksIniciais NS) (fun q => by
    simp [entradaComparacao])

/-- Uma TM2 polinomial decide exatamente a cota `A < 2^n`. -/
theorem maquinaDoTesteBaixo :
    Nonempty (TM2ComputableInPolyTime codificaEntrada Turing.TM2Comp.boolEncoding
      (fun q => testeBaixo q.1 q.2)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDaEntradaComparacao (Classical.choice altoLivre_computaEmTempoPolinomial))
  exact ⟨trocaSaida C (fun q => by
    simp only [Function.comp_def]
    apply congrArg (fun b : Bool => [b])
    apply Bool.eq_iff_iff.mpr
    simp only [testeBaixo, decide_eq_true_eq]
    rw [← (numeradorFixo_correto q.1 q.2).2]
    exact (val_lt_pow_iff_altoLivre (nomesDaFita q.1) (numeradorFixo q.1 q.2)).symm)⟩

/-- Acrescentar um bit à testemunha é acrescentar sua célula ao final da entrada. -/
theorem codificaEntrada_filho (q : FormulaCrua × List Bool) (b : Bool) :
    codificaEntrada q ++ [Fronteira418.bitParaSimbolo b] =
      codificaEntrada (q.1, q.2 ++ [b]) := by
  cases b <;>
    simp [codificaEntrada, codificaBits, List.append_assoc, Fronteira418.bitParaSimbolo]

/-- Uma célula booleana constante, obtida da máquina já existente de `um`. -/
noncomputable def maquinaBitConstante (b : Bool) :
    TM2ComputableInPolyTime codificaEntrada id
      (fun _ => [Fronteira418.bitParaSimbolo b]) := by
  let M := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoUm (listMap_computableInPolyTime (fun _ => Fronteira418.bitParaSimbolo b)))
  exact trocaSaida M (fun _ => by cases b <;> rfl)

/-- O adaptador de entrada do filho escolhido pelo bit fixo `b`. -/
noncomputable def maquinaDoFilho (b : Bool) :
    TM2ComputableInPolyTime codificaEntrada codificaEntrada
      (fun q => (q.1, q.2 ++ [b])) := by
  let J := junta (Fronteira418.identidadeComoPalavra codificaEntrada) (maquinaBitConstante b)
  exact trocaSaida J (fun q => codificaEntrada_filho q b)

/-- O teste diádico de cada um dos dois filhos. -/
noncomputable def maquinaDoTesteDoFilho (b : Bool) :
    TM2ComputableInPolyTime codificaEntrada Turing.TM2Comp.boolEncoding
      (fun q => testeBaixo q.1 (q.2 ++ [b])) := by
  let M := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (maquinaDoFilho b) (Classical.choice maquinaDoTesteBaixo))
  exact trocaSaida M (fun _ => rfl)

/-- Prefere o filho falso baixo; senão prefere o verdadeiro baixo; fora da invariante, retorna
`false` como valor total arbitrário. -/
def bitEscolhido (f : FormulaCrua) (p : List Bool) : Bool :=
  if testeBaixo f (p ++ [false]) then false
  else if testeBaixo f (p ++ [true]) then true else false

/-- Os dois testes alimentam seletores polinomiais e produzem o bit como símbolo da fita. -/
noncomputable def maquinaDoBitEscolhido :
    TM2ComputableInPolyTime codificaEntrada id
      (fun q => [Fronteira418.bitParaSimbolo (bitEscolhido q.1 q.2)]) := by
  let I := Fronteira418.selecaoEntreMaquinas (maquinaDoTesteDoFilho true)
    (maquinaBitConstante true) (maquinaBitConstante false)
    Fronteira418.encodeSimbolo Fronteira418.decodeSimbolo Fronteira418.decode_encodeSimbolo
  let O := Fronteira418.selecaoEntreMaquinas (maquinaDoTesteDoFilho false)
    (maquinaBitConstante false) I
    Fronteira418.encodeSimbolo Fronteira418.decodeSimbolo Fronteira418.decode_encodeSimbolo
  exact trocaSaida O (fun q => by
    simp only [id_eq]
    cases hf : testeBaixo q.1 (q.2 ++ [false]) <;>
      cases ht : testeBaixo q.1 (q.2 ++ [true]) <;> simp [bitEscolhido, hf, ht])

/-- O passo conserva a fórmula e acrescenta exatamente o bit escolhido ao prefixo. -/
def passoBaixo (q : FormulaCrua × List Bool) : FormulaCrua × List Bool :=
  (q.1, q.2 ++ [bitEscolhido q.1 q.2])

/-- A rodada completa é a concatenação da entrada preservada com o bit escolhido. -/
noncomputable def maquinaDoPassoBaixo :
    TM2ComputableInPolyTime codificaEntrada codificaEntrada passoBaixo := by
  let J := junta (Fronteira418.identidadeComoPalavra codificaEntrada) maquinaDoBitEscolhido
  exact trocaSaida J (fun q => codificaEntrada_filho q (bitEscolhido q.1 q.2))

/-- Cada rodada aumenta a codificação em exatamente uma célula. -/
theorem passoBaixo_cresce (q : FormulaCrua × List Bool) :
    (codificaEntrada (passoBaixo q)).length ≤ (codificaEntrada q).length + 1 := by
  unfold passoBaixo
  rw [← codificaEntrada_filho]
  simp

end TGLExt.Kimi.AProdutorDaBaixaEsperanca
