import TGLExt.Kimi.AEspectroDaFormulaAfim
import TGLExt.AMaquinaDoEscalonado
import TGLExt.AConferenciaIncremental

set_option autoImplicit false

/-!
# A escrita da fita do espectro afim

Este módulo fixa uma transformação pura da fórmula crua para uma fita intermediária no alfabeto
`Simbolo`. Uma aplicação fixa de símbolos transforma essa fita exatamente em
`codificaEspectro (espectroDaFormulaAfim f)`.

A única obrigação de máquina deixada explicitamente aberta é `EscritorDaFitaEspectroAfim`: uma
TM2 polinomial que escreve a fita intermediária. O adaptador final e o mapa de alfabeto estão
construídos e verificados; nenhum decisor de `EAfim` nem `AFronteira` é afirmado aqui.
-/

namespace TGLExt.Kimi.AEscreverEspectroAfim

open Turing
open TGLExt TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.Kimi.AEspectroDaFormulaAfim
open TGLExt.AMaquinaDoEscalonado TGLExt.OSolverGF2 TGLExt.AMorteEARessurreicao
open TGLExt.AOrdemFielNaFita
open CLRS.Chapter34.Turing.PolyBuilder

/-- A célula de uma máscara unitária, indexada pela posição finita e pelo índice cru. -/
def celulaDaMascara {n : ℕ} (j : Fin n) (i : ℕ) : Simbolo :=
  if j.val = i then Simbolo.um else Simbolo.zero

/-- A máscara de largura `n` com apenas a coordenada crua `i` acesa. -/
def mascaraUnitariaNaFita (n i : ℕ) : List Simbolo :=
  (List.finRange n).map fun j => celulaDaMascara j i

/-- A máscara identicamente falsa usada pela equação inconsistente da cláusula vazia. -/
def mascaraNulaNaFita (n : ℕ) : List Simbolo :=
  (List.finRange n).map fun _ => Simbolo.zero

/-- O valor da equação na fita intermediária. -/
def valorNaFita (b : Bool) : Simbolo :=
  if b then Simbolo.litT else Simbolo.litF

/-- A fita de uma cláusula: nenhuma equação para tautologia, `0 = 1` para a vazia e a equação da
primeira letra nos demais casos. A largura é fornecida pela fórmula inteira. -/
def clausulaAfimNaFita (n : ℕ) (C : List (ℕ × Bool)) : List Simbolo :=
  if tautologicaBit C = true then []
  else match C with
    | [] => mascaraNulaNaFita n ++ [Simbolo.litT, Simbolo.sep]
    | p :: _ => mascaraUnitariaNaFita n p.1 ++ [valorNaFita p.2, Simbolo.sep]

/-- A transformação pura completa, antes da mudança fixa de alfabeto. -/
def fitaEspectroAfim (f : FormulaCrua) : List Simbolo :=
  f.flatMap (clausulaAfimNaFita (nomesDaFita f)) ++ [Simbolo.fimF]

/-- A mudança fixa de alfabeto. Os dois construtores não usados pela saída recebem imagens
totais e determinísticas; `tick` é preservado para futuras extensões da fita. -/
def paraSimboloE : Simbolo → SimboloE
  | .tick => .tick
  | .litT => .v1
  | .litF => .v0
  | .fimC => .sep
  | .fimF => .fim
  | .sep => .sep
  | .um => .b1
  | .zero => .b0

@[simp] theorem paraSimboloE_valorNaFita (b : Bool) :
    paraSimboloE (valorNaFita b) = simboloDeValor (valorDoSinal b = 1) := by
  cases b <;> rfl

/-- A máscara intermediária da primeira letra é exatamente a máscara unitária semântica. -/
theorem map_mascaraUnitariaNaFita (f : FormulaCrua) {C : List (ℕ × Bool)}
    (hC : C ∈ f) {p : ℕ × Bool} (hp : p ∈ C) :
    (mascaraUnitariaNaFita (nomesDaFita f) p.1).map paraSimboloE =
      codificaMascara (mascaraUnitaria (comoNome _ (nomesDaFita_pos f) p.1)) := by
  have hi : p.1 < nomesDaFita f := indice_na_fita f hC hp
  have hnome : (comoNome _ (nomesDaFita_pos f) p.1).val = p.1 :=
    comoNome_val (nomesDaFita_pos f) hi
  simp only [mascaraUnitariaNaFita, codificaMascara, List.map_map]
  apply List.map_congr_left
  intro j hj
  by_cases h : j = comoNome _ (nomesDaFita_pos f) p.1
  · subst j
    simp [celulaDaMascara, mascaraUnitaria, paraSimboloE, hnome]
  · have hval : j.val ≠ p.1 := by
      intro hv
      apply h
      apply Fin.ext
      rw [hnome]
      exact hv
    simp [celulaDaMascara, mascaraUnitaria, paraSimboloE, h, hval]

/-- A máscara nula intermediária é a codificação da função constantemente falsa. -/
theorem map_mascaraNulaNaFita (n : ℕ) :
    (mascaraNulaNaFita n).map paraSimboloE = codificaMascara (fun _ : Fin n => false) := by
  simp [mascaraNulaNaFita, codificaMascara, paraSimboloE]

/-- Exatidão equação por equação, preservando a ordem das cláusulas. -/
theorem map_clausulaAfimNaFita (f : FormulaCrua) {C : List (ℕ × Bool)} (hC : C ∈ f) :
    (clausulaAfimNaFita (nomesDaFita f) C).map paraSimboloE =
      (espectroDaClausula f C).flatMap codificaEquacao := by
  by_cases hT : tautologicaBit C = true
  · simp [clausulaAfimNaFita, espectroDaClausula, hT]
  · cases C with
    | nil =>
        simp [clausulaAfimNaFita, espectroDaClausula, hT, codificaEquacao,
          map_mascaraNulaNaFita, paraSimboloE, simboloDeValor]
    | cons p C =>
        have hp : p ∈ p :: C := by simp
        have hm := map_mascaraUnitariaNaFita f hC hp
        simp [clausulaAfimNaFita, espectroDaClausula, hT, codificaEquacao,
          List.map_append, hm, paraSimboloE]
        cases p.2 <;> rfl

/-- A transformação pura seguida do mapa fixo produz exatamente a fita exigida pelo escalonador. -/
theorem fitaEspectroAfim_correta (f : FormulaCrua) :
    (fitaEspectroAfim f).map paraSimboloE =
      codificaEspectro (espectroDaFormulaAfim f) := by
  simp only [fitaEspectroAfim, codificaEspectro, espectroDaFormulaAfim,
    List.map_append, List.map_flatMap, List.map_cons, List.map_nil]
  rw [List.flatMap_assoc]
  congr 1
  apply List.flatMap_congr
  intro C hC
  exact map_clausulaAfimNaFita f hC

/-- Cada cláusula emite no máximo uma equação. -/
theorem espectroDaFormulaAfim_length_le (f : FormulaCrua) :
    (espectroDaFormulaAfim f).length ≤ f.length := by
  rw [espectroDaFormulaAfim, List.length_flatMap]
  calc
    (f.map fun C => (espectroDaClausula f C).length).sum ≤
        (f.map fun _ => 1).sum := by
      apply List.sum_le_sum
      intro C hC
      by_cases hT : tautologicaBit C = true
      · simp [espectroDaClausula, hT]
      · cases C <;> simp [espectroDaClausula, hT]
    _ = f.length := by simp

/-- O comprimento exato da equação codificada não depende dos bits da máscara nem do valor. -/
theorem codificaEquacao_length {n : ℕ} (e : (Fin n → Bool) × ZMod 2) :
    (codificaEquacao e).length = n + 2 := by
  simp [codificaEquacao, codificaMascara]

/-- O comprimento exato da fita do espectro. -/
theorem codificaEspectro_length {n : ℕ} (S : Espectro2 n) :
    (codificaEspectro S).length = S.length * (n + 2) + 1 := by
  rw [codificaEspectro, List.length_append, List.length_flatMap]
  have hsum : (S.map fun e => (codificaEquacao e).length).sum = S.length * (n + 2) := by
    induction S with
    | nil => simp
    | cons e S ih =>
        simp only [List.map_cons, List.sum_cons, List.length_cons]
        rw [codificaEquacao_length, ih, Nat.add_mul]
        omega
  rw [hsum]
  simp

/-- O comprimento exato da fita intermediária, medido pelas equações retidas. -/
theorem fitaEspectroAfim_length (f : FormulaCrua) :
    (fitaEspectroAfim f).length =
      (espectroDaFormulaAfim f).length * (nomesDaFita f + 2) + 1 := by
  have h := congrArg List.length (fitaEspectroAfim_correta f)
  simpa only [List.length_map, codificaEspectro_length] using h

/-- A saída intermediária tem tamanho no máximo quadrático no comprimento da entrada crua. -/
theorem fitaEspectroAfim_length_le (f : FormulaCrua) :
    (fitaEspectroAfim f).length ≤ (codificaSoFormula f).length ^ 2 := by
  rw [fitaEspectroAfim_length]
  have hS := (espectroDaFormulaAfim_length_le f).trans (show f.length ≤ nomesDaFita f by
    rw [nomesDaFita, o_comprimento_da_fita_da_formula]
    omega)
  have hraw : (codificaSoFormula f).length = nomesDaFita f + 1 := by
    simp [codificaSoFormula, codificaEntrada, codificaBits, nomesDaFita]
  calc
    (espectroDaFormulaAfim f).length * (nomesDaFita f + 2) + 1 ≤
        nomesDaFita f * (nomesDaFita f + 2) + 1 :=
      Nat.add_le_add_right (Nat.mul_le_mul_right _ hS) 1
    _ = (nomesDaFita f + 1) ^ 2 := by ring
    _ = (codificaSoFormula f).length ^ 2 := by rw [hraw]

/-! ## Exemplos finitos das quatro situações de fronteira -/

/-- Tautologia: nenhuma equação, somente o terminador. -/
example : (fitaEspectroAfim [[(0, true), (0, false)]]).map paraSimboloE =
    [SimboloE.fim] := by decide

/-- Cláusula vazia: máscara nula de largura dois, valor um, separador e terminador. -/
example : (fitaEspectroAfim [[]]).map paraSimboloE =
    [SimboloE.b0, SimboloE.b0, SimboloE.v1, SimboloE.sep, SimboloE.fim] := by decide

/-- Letra repetida: uma única equação unitária, sem duplicação da equação. -/
example : (fitaEspectroAfim [[(0, true), (0, true)]]).map paraSimboloE =
    [SimboloE.b1, SimboloE.b0, SimboloE.b0, SimboloE.b0,
      SimboloE.v1, SimboloE.sep, SimboloE.fim] := by decide

/-- Múltiplas cláusulas: as equações e os sinais preservam a ordem da fórmula. -/
example : (fitaEspectroAfim [[(0, true)], [(0, false)]]).map paraSimboloE =
    [SimboloE.b1, SimboloE.b0, SimboloE.b0, SimboloE.b0, SimboloE.b0,
      SimboloE.v1, SimboloE.sep,
      SimboloE.b1, SimboloE.b0, SimboloE.b0, SimboloE.b0, SimboloE.b0,
      SimboloE.v0, SimboloE.sep, SimboloE.fim] := by decide

/-! ## O adaptador polinomial e a obrigação crua restante -/

noncomputable section

/-- O mapa fixo de alfabetos é uma TM2 de tempo linear, fornecida pelo `PolyBuilder`. -/
noncomputable def mapaDoEspectroAfim :
    TM2ComputableInPolyTime (id : List Simbolo → List Simbolo) id
      (List.map paraSimboloE) :=
  listMap_computableInPolyTime paraSimboloE

/-- Composição de um escritor da fita intermediária com o mapa fixo de alfabeto. -/
noncomputable def adaptadorEspectroAfim
    (M : TM2ComputableInPolyTime codificaSoFormula id fitaEspectroAfim) :
    TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaEspectro (espectroDaFormulaAfim f)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch M mapaDoEspectroAfim)
  exact trocaSaida C (fun f => by
    simp only [Function.comp_apply, id_eq]
    exact fitaEspectroAfim_correta f)

/-- A única obrigação genérica ainda necessária: escrever a fita intermediária em tempo
polinomial no comprimento de `codificaSoFormula`. -/
def EscritorDaFitaEspectroAfim : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula id fitaEspectroAfim)

/-- Fechamento exato do alvo a partir da obrigação crua explicitada acima. -/
theorem a_escrita_do_espectro_afim_da_fita (H : EscritorDaFitaEspectroAfim) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula id
      (fun f => codificaEspectro (espectroDaFormulaAfim f))) := by
  obtain ⟨M⟩ := H
  exact ⟨adaptadorEspectroAfim M⟩

#print axioms fitaEspectroAfim_correta
#print axioms fitaEspectroAfim_length_le
#print axioms a_escrita_do_espectro_afim_da_fita

end

end TGLExt.Kimi.AEscreverEspectroAfim
