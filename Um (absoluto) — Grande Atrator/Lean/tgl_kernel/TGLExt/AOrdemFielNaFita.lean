import TGLExt.Fronteira418.EquivalenciaDaRodada
import TGLExt.Fronteira418.PonteDecisorEscritor
import TGLExt.CLRSLean.Chapter_34.Section_34_4_NP_Completeness_Proofs.PolyBuilder.Macros

set_option autoImplicit false

/-!
# A ordem fiel na fita

A versão discreta da ordem fiel, na fórmula crua da fita: uma palavra `w` e uma lista `σ` de
letras tais que, se a fórmula `f` tem Nome, algum Nome é `w` com as `k` primeiras letras de `σ`
invertidas, uma de cada vez, para algum `k ≤ |σ|` (`OrdemFielCrua f w σ`). Sem repetição nas `k`
primeiras letras, é inverter exatamente essas letras (`inverteAsPrimeiras_sem_repeticao`).

* `com_a_ordem_fiel_a_conferencia_decide`: com uma ordem fiel, a conferência dos `|σ| + 1` cortes,
  `confereOsCortes f w σ`, é o bit `decideSAT f`.
* `o_nome_e_ordem_fiel_com_a_lista_vazia`: um Nome, com a lista vazia, é ordem fiel.
* `codificaOrdem_injetiva`, `codificaConferencia_injetiva`: as codificações da ordem
  (`codificaBits w ++ codificaIndices σ`) e da entrada da conferência (a cláusula de `σ` à frente da
  fórmula, e `w` como testemunha) são injetivas.
* `OrdemFielNaFita`: uma TM2 de tempo polinomial que recebe só a fórmula e escreve uma ordem fiel.
* `ConferenciaDosCortesNaFita`: uma TM2 de tempo polinomial que recebe a fórmula e a ordem e
  escreve `confereOsCortes f w σ` (`|σ| + 1` chamadas da verificadora).

Na fita:

* `a_fronteira_da_a_ordem_fiel_na_fita`: `AFronteira → OrdemFielNaFita` (o produtor do Nome
  `Fronteira418.produtorNome`, com a lista vazia).
* `a_ordem_fiel_e_a_conferencia_dao_a_fronteira`:
  `OrdemFielNaFita → ConferenciaDosCortesNaFita → AFronteira` (os filtros da ordem e do fim da
  fórmula, a cópia da fórmula, a concatenação de mesma entrada e a composição de TM2).
* `a_ordem_fiel_na_fita_e_a_fronteira`: dada a conferência,
  `OrdemFielNaFita ↔ AFronteira`.
* `a_ordem_fiel_na_fita_e_o_nome_na_fita`: dada a conferência, escrever a ordem fiel na fita
  equivale a escrever o Nome na fita (`Fronteira418.produtorNome`, `leitorDoSentido`).

`ConferenciaDosCortesNaFita` é a única peça de máquina que falta para a equivalência sem condição:
ela não fala de Nome, só de `|σ| + 1` verificações de palavras dadas. `AFronteira` segue [OPEN].
-/

namespace TGLExt.AOrdemFielNaFita

open Turing
open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica
open CLRS.Chapter34.Turing.PolyBuilder

/-! ## 0. Duas peças de composição -/

/-- Troca a codificação da saída quando as palavras de saída coincidem. -/
noncomputable def trocaSaida {α β β' Γ Δ : Type} {ea : α → List Γ} {eb : β → List Δ}
    {eb' : β' → List Δ} {f : α → β} {f' : α → β'}
    (C : TM2ComputableInPolyTime ea eb f) (h : ∀ a, eb (f a) = eb' (f' a)) :
    TM2ComputableInPolyTime ea eb' f' where
  tm := C.tm
  inputAlphabet := C.inputAlphabet
  outputAlphabet := C.outputAlphabet
  time := C.time
  outputsFun a := by
    rw [← h a]
    exact C.outputsFun a

/-- A concatenação de duas TM2 com a mesma entrada, no alfabeto `Simbolo`. -/
noncomputable def junta {α : Type} {ea : α → List Simbolo} {X Y : α → List Simbolo}
    (MX : TM2ComputableInPolyTime ea id X) (MY : TM2ComputableInPolyTime ea id Y) :
    TM2ComputableInPolyTime ea id (fun a : α => X a ++ Y a) :=
  fixedPairSameInputConcat_computableInPolyTime
    Fronteira418.encodeSimbolo Fronteira418.decodeSimbolo Fronteira418.decode_encodeSimbolo MX MY

/-! ## 1. A ordem fiel discreta na fórmula crua -/

/-- Inverte, a partir do índice `i`, as letras de `w` cujo índice está em `S`. -/
def inverteEm (S : List ℕ) : ℕ → List Bool → List Bool
  | _, [] => []
  | i, b :: w => (if i ∈ S then !b else b) :: inverteEm S (i + 1) w

/-- A palavra `w` com as `k` primeiras letras de `σ` invertidas, uma de cada vez. -/
def inverteAsPrimeiras (w : List Bool) (σ : List ℕ) (k : ℕ) : List Bool :=
  (σ.take k).foldl (fun v i => inverteEm [i] 0 v) w

theorem inverteEm_nil (i : ℕ) (w : List Bool) : inverteEm [] i w = w := by
  induction w generalizing i with
  | nil => rfl
  | cons b w ih => simp [inverteEm, ih]

/-- Sem letra invertida, a palavra cortada é a própria palavra. -/
theorem inverteAsPrimeiras_zero (w : List Bool) (σ : List ℕ) : inverteAsPrimeiras w σ 0 = w := by
  simp [inverteAsPrimeiras]

/-- Inverter `i` e depois as letras de `l`, com `i ∉ l`, é inverter as letras de `i :: l`. -/
theorem inverteEm_cons_de_fora (i : ℕ) (l : List ℕ) (hi : i ∉ l) (j : ℕ) (w : List Bool) :
    inverteEm l j (inverteEm [i] j w) = inverteEm (i :: l) j w := by
  induction w generalizing j with
  | nil => rfl
  | cons b w ih =>
    simp only [inverteEm, ih (j + 1), List.mem_cons]
    by_cases hj : j = i
    · subst hj
      simp [hi]
    · simp [hj]

/-- Sem repetição, inverter uma letra de cada vez é inverter o conjunto das letras. -/
theorem inverteUmaDeCada_sem_repeticao (l : List ℕ) (hl : l.Nodup) (w : List Bool) :
    l.foldl (fun v i => inverteEm [i] 0 v) w = inverteEm l 0 w := by
  induction l generalizing w with
  | nil => simp [inverteEm_nil]
  | cons i l ih =>
    rw [List.nodup_cons] at hl
    rw [List.foldl_cons, ih hl.2, inverteEm_cons_de_fora i l hl.1]

/-- Com as `k` primeiras letras de `σ` sem repetição, a palavra cortada inverte exatamente essas
letras. -/
theorem inverteAsPrimeiras_sem_repeticao (w : List Bool) (σ : List ℕ) (k : ℕ)
    (h : (σ.take k).Nodup) : inverteAsPrimeiras w σ k = inverteEm (σ.take k) 0 w :=
  inverteUmaDeCada_sem_repeticao _ h w

/-- [DEF] Ordem fiel discreta da fórmula crua `f`, vista da palavra `w`: se `f` tem Nome, algum
Nome é `w` com as `k` primeiras letras de `σ` invertidas, para algum `k ≤ |σ|`. -/
def OrdemFielCrua (f : FormulaCrua) (w : List Bool) (σ : List ℕ) : Prop :=
  satisfazivel f → ∃ k, k ≤ σ.length ∧ verificaNaFita f (inverteAsPrimeiras w σ k) = true

/-- [DEF] A conferência dos cortes: alguma das `|σ| + 1` palavras cortadas passa na verificadora. -/
def confereOsCortes (f : FormulaCrua) (w : List Bool) (σ : List ℕ) : Bool :=
  (List.range (σ.length + 1)).any fun k => verificaNaFita f (inverteAsPrimeiras w σ k)

theorem confereOsCortes_iff (f : FormulaCrua) (w : List Bool) (σ : List ℕ) :
    confereOsCortes f w σ = true ↔
      ∃ k, k ≤ σ.length ∧ verificaNaFita f (inverteAsPrimeiras w σ k) = true := by
  simp [confereOsCortes, List.any_eq_true, List.mem_range]

/-- Uma conferência que passa é Nome: a conferência nunca afirma Nome que não há. -/
theorem a_conferencia_que_passa_da_nome (f : FormulaCrua) (w : List Bool) (σ : List ℕ)
    (h : confereOsCortes f w σ = true) : satisfazivel f := by
  obtain ⟨k, -, hk⟩ := (confereOsCortes_iff f w σ).mp h
  exact ⟨_, hk⟩

/-- Com uma ordem fiel, as `|σ| + 1` conferências decidem: `confereOsCortes f w σ = decideSAT f`. -/
theorem com_a_ordem_fiel_a_conferencia_decide (f : FormulaCrua) (w : List Bool) (σ : List ℕ)
    (h : OrdemFielCrua f w σ) : confereOsCortes f w σ = decideSAT f := by
  classical
  apply Bool.eq_iff_iff.mpr
  rw [confereOsCortes_iff]
  unfold decideSAT
  simp only [decide_eq_true_eq]
  exact ⟨fun ⟨k, _, hk⟩ => ⟨_, hk⟩, fun hs => h hs⟩

/-- Um Nome, com a lista vazia, é ordem fiel: `k = 0` e a palavra cortada é o Nome. -/
theorem o_nome_e_ordem_fiel_com_a_lista_vazia (f : FormulaCrua) (w : List Bool)
    (hw : satisfazivel f → verificaNaFita f w = true) : OrdemFielCrua f w [] := by
  intro hs
  exact ⟨0, le_rfl, by rw [inverteAsPrimeiras_zero]; exact hw hs⟩

/-- Sem Nome, todo par é ordem fiel. -/
theorem sem_nome_todo_par_e_ordem_fiel (f : FormulaCrua) (hs : ¬ satisfazivel f)
    (w : List Bool) (σ : List ℕ) : OrdemFielCrua f w σ :=
  fun h => absurd h hs

/-! ## 2. As codificações -/

/-- [DEF] A lista das letras na fita: cada letra é o marcador `litT` seguido do índice em unário. -/
def codificaIndices (σ : List ℕ) : List Simbolo :=
  σ.flatMap fun i => codificaLiteral (i, true)

/-- [DEF] A ordem na fita: os bits de `w`, depois as letras de `σ`. -/
def codificaOrdem (o : List Bool × List ℕ) : List Simbolo :=
  codificaBits o.1 ++ codificaIndices o.2

/-- [DEF] A entrada da conferência: a cláusula das letras de `σ` à frente da fórmula, e `w` como
testemunha. -/
def codificaConferencia (p : FormulaCrua × (List Bool × List ℕ)) : List Simbolo :=
  codificaEntrada ((p.2.2.map fun i => (i, true)) :: p.1, p.2.1)

/-- O filtro dos bits: guarda `um` e `zero`, apaga o resto. -/
def corpoDosBits : LoopBody Simbolo Simbolo where
  emit s := match s with
    | .um => [.um]
    | .zero => [.zero]
    | _ => []
  cost _ := 1
  emit_length_le_cost s := by cases s <;> simp

/-- O filtro das letras: apaga `um` e `zero`, guarda o resto. -/
def corpoDasLetras : LoopBody Simbolo Simbolo where
  emit s := match s with
    | .um => []
    | .zero => []
    | s => [s]
  cost _ := 1
  emit_length_le_cost s := by cases s <;> simp

/-- O fim da fórmula: troca o terminador `fimF` pelo terminador de cláusula `fimC`, apaga o resto. -/
def corpoDoFim : LoopBody Simbolo Simbolo where
  emit s := match s with
    | .fimF => [.fimC]
    | _ => []
  cost _ := 1
  emit_length_le_cost s := by cases s <;> simp

theorem apaga_os_ticks (g : Simbolo → List Simbolo) (hg : g Simbolo.tick = []) (i : ℕ) :
    (List.replicate i Simbolo.tick).flatMap g = [] := by
  induction i with
  | zero => rfl
  | succ i ih => rw [List.replicate_succ, List.flatMap_cons, hg, ih, List.append_nil]

theorem guarda_os_ticks (g : Simbolo → List Simbolo) (hg : g Simbolo.tick = [Simbolo.tick])
    (i : ℕ) : (List.replicate i Simbolo.tick).flatMap g = List.replicate i Simbolo.tick := by
  induction i with
  | zero => rfl
  | succ i ih => rw [List.replicate_succ, List.flatMap_cons, hg, ih, List.singleton_append]

theorem codificaLiteral_eq (i : ℕ) (b : Bool) :
    codificaLiteral (i, b) = (if b then Simbolo.litT else Simbolo.litF) ::
      List.replicate i Simbolo.tick := rfl

theorem codificaIndices_cons (i : ℕ) (σ : List ℕ) :
    codificaIndices (i :: σ) = (Simbolo.litT :: List.replicate i Simbolo.tick) ++
      codificaIndices σ := rfl

/-- Na fórmula crua, só o terminador final é `fimF`: o filtro do fim escreve `[fimC]`. -/
theorem o_fim_da_formula (f : FormulaCrua) :
    (codificaSoFormula f).flatMap corpoDoFim.emit = [Simbolo.fimC] := by
  have hlit : ∀ p : ℕ × Bool, (codificaLiteral p).flatMap corpoDoFim.emit = [] := by
    rintro ⟨i, b⟩
    rw [codificaLiteral_eq, List.flatMap_cons, apaga_os_ticks corpoDoFim.emit rfl, List.append_nil]
    cases b <;> rfl
  have hcl : ∀ C : List (ℕ × Bool), (codificaClausula C).flatMap corpoDoFim.emit = [] := by
    intro C
    induction C with
    | nil => rfl
    | cons p C ih =>
      rw [codificaClausula, List.flatMap_cons, List.append_assoc, List.flatMap_append, hlit,
        List.nil_append]
      exact ih
  have hf : (f.flatMap codificaClausula).flatMap corpoDoFim.emit = [] := by
    induction f with
    | nil => rfl
    | cons C f ih => rw [List.flatMap_cons, List.flatMap_append, hcl, ih, List.append_nil]
  have he : codificaSoFormula f =
      (f.flatMap codificaClausula ++ [Simbolo.fimF]) ++ [Simbolo.sep] ++ [] := rfl
  rw [he, List.flatMap_append, List.flatMap_append, List.flatMap_append, hf]
  rfl

theorem dosBits_bits (w : List Bool) :
    (codificaBits w).flatMap corpoDosBits.emit = codificaBits w := by
  induction w with
  | nil => rfl
  | cons b w ih => cases b <;> simp_all [codificaBits, corpoDosBits]

theorem dasLetras_bits (w : List Bool) : (codificaBits w).flatMap corpoDasLetras.emit = [] := by
  induction w with
  | nil => rfl
  | cons b w ih => cases b <;> simp_all [codificaBits, corpoDasLetras]

theorem dosBits_indices (σ : List ℕ) : (codificaIndices σ).flatMap corpoDosBits.emit = [] := by
  induction σ with
  | nil => rfl
  | cons i σ ih =>
    rw [codificaIndices_cons, List.flatMap_append, List.flatMap_cons,
      apaga_os_ticks corpoDosBits.emit rfl, ih]
    rfl

theorem dasLetras_indices (σ : List ℕ) :
    (codificaIndices σ).flatMap corpoDasLetras.emit = codificaIndices σ := by
  induction σ with
  | nil => rfl
  | cons i σ ih =>
    rw [codificaIndices_cons, List.flatMap_append, List.flatMap_cons,
      guarda_os_ticks corpoDasLetras.emit rfl, ih]
    rfl

/-- O filtro dos bits lê `w` na ordem codificada. -/
theorem os_bits_da_ordem (o : List Bool × List ℕ) :
    (codificaOrdem o).flatMap corpoDosBits.emit = codificaBits o.1 := by
  simp [codificaOrdem, List.flatMap_append, dosBits_bits, dosBits_indices]

/-- O filtro das letras lê `σ` na ordem codificada. -/
theorem as_letras_da_ordem (o : List Bool × List ℕ) :
    (codificaOrdem o).flatMap corpoDasLetras.emit = codificaIndices o.2 := by
  simp [codificaOrdem, List.flatMap_append, dasLetras_bits, dasLetras_indices]

theorem codificaBits_injetiva : Function.Injective codificaBits := by
  intro w w' h
  have h' : codificaEntrada ([], w) = codificaEntrada ([], w') := by
    simp only [codificaEntrada, h]
  simpa using codificaEntrada_injetiva h'

theorem codificaIndices_injetiva : Function.Injective codificaIndices := by
  intro σ σ' h
  have h' : codificaEntrada ([σ.map fun i => (i, true)], []) =
      codificaEntrada ([σ'.map fun i => (i, true)], []) := by
    simp only [codificaEntrada, codificaFormula, codificaClausula, List.flatMap_cons,
      List.flatMap_nil, List.append_nil, List.flatMap_map]
    simp only [codificaIndices] at h
    rw [h]
  have h'' := codificaEntrada_injetiva h'
  simp only [Prod.mk.injEq, List.cons.injEq, and_true] at h''
  have hinj : Function.Injective (fun i : ℕ => (i, true)) := fun a b hab => by simpa using hab
  exact List.map_injective_iff.mpr hinj h''

/-- A codificação da ordem é injetiva: os dois filtros a decodificam. -/
theorem codificaOrdem_injetiva : Function.Injective codificaOrdem := by
  rintro ⟨w, σ⟩ ⟨w', σ'⟩ h
  have hb := os_bits_da_ordem (w, σ)
  have hl := as_letras_da_ordem (w, σ)
  rw [h, os_bits_da_ordem] at hb
  rw [h, as_letras_da_ordem] at hl
  exact Prod.ext (codificaBits_injetiva hb.symm) (codificaIndices_injetiva hl.symm)

/-- A codificação da entrada da conferência é injetiva. -/
theorem codificaConferencia_injetiva : Function.Injective codificaConferencia := by
  rintro ⟨f, w, σ⟩ ⟨f', w', σ'⟩ h
  have h' := codificaEntrada_injetiva h
  simp only [Prod.mk.injEq, List.cons.injEq] at h'
  obtain ⟨⟨hσ, hf⟩, hw⟩ := h'
  have hinj : Function.Injective (fun i : ℕ => (i, true)) := fun a b hab => by simpa using hab
  have hσ' : σ = σ' := List.map_injective_iff.mpr hinj hσ
  subst hf hw hσ'
  rfl

/-- A entrada da conferência é a cláusula das letras, a fórmula crua e os bits, nesta ordem. -/
theorem codificaConferencia_em_partes (f : FormulaCrua) (w : List Bool) (σ : List ℕ) :
    codificaConferencia (f, w, σ) =
      ((codificaIndices σ ++ [Simbolo.fimC]) ++ codificaSoFormula f) ++ codificaBits w := by
  simp [codificaConferencia, codificaEntrada, codificaFormula, codificaClausula, codificaSoFormula,
    codificaIndices, codificaBits, List.flatMap_map, List.append_assoc]

/-! ## 3. As hipóteses na fita -/

/-- [DEF] A ordem fiel na fita: uma TM2 de tempo polinomial que recebe só a fórmula e escreve uma
ordem fiel dela. -/
def OrdemFielNaFita : Prop :=
  ∃ ordem : FormulaCrua → List Bool × List ℕ,
    (∀ f, OrdemFielCrua f (ordem f).1 (ordem f).2) ∧
      Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaOrdem ordem)

/-- [DEF] A conferência dos cortes na fita: uma TM2 de tempo polinomial que recebe a fórmula e a
ordem e escreve o bit `confereOsCortes f w σ`. -/
def ConferenciaDosCortesNaFita : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaConferencia codificaSaida
    (fun p : FormulaCrua × (List Bool × List ℕ) => confereOsCortes p.1 p.2.1 p.2.2))

/-- [DEF] O Nome na fita: uma TM2 de tempo polinomial que recebe só a fórmula e escreve uma
palavra que passa na verificadora sempre que a fórmula tem Nome. -/
def NomeNaFita : Prop :=
  ∃ leitor : FormulaCrua → List Bool,
    (∀ f, satisfazivel f → verificaNaFita f (leitor f) = true) ∧
      Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaBits leitor)

/-! ## 4. As duas direções -/

/-- O Nome na fita dá a ordem fiel na fita: a palavra é o Nome e a lista é vazia. -/
theorem o_nome_na_fita_da_a_ordem_fiel (h : NomeNaFita) : OrdemFielNaFita := by
  obtain ⟨leitor, hcerto, ⟨N⟩⟩ := h
  refine ⟨fun f => (leitor f, []), fun f => o_nome_e_ordem_fiel_com_a_lista_vazia f _ (hcerto f),
    ⟨trocaSaida N (fun f => ?_)⟩⟩
  simp [codificaOrdem, codificaIndices]

/-- A fronteira dá o Nome na fita: o produtor do Nome da autorredução. -/
theorem a_fronteira_da_o_nome_na_fita (h : AFronteira) : NomeNaFita := by
  obtain ⟨M⟩ := Fronteira418.a_fronteira_equivale_a_rodada.mp h
  letI : Fintype (M.tm.Γ M.tm.k₁) := Fintype.ofEquiv Simbolo M.outputAlphabet.symm
  exact ⟨Fronteira418.leitorEstendido, Fronteira418.leitorEstendido_certo,
    ⟨Fronteira418.produtorNome M⟩⟩

/-- O Nome na fita dá a fronteira: a escrita da fórmula com o leitor, e a verificadora. -/
theorem o_nome_na_fita_da_a_fronteira (h : NomeNaFita) : AFronteira := by
  obtain ⟨leitor, hcerto, ⟨N⟩⟩ := h
  let N' : TM2ComputableInPolyTime codificaSoFormula id (fun f => codificaBits (leitor f)) :=
    trocaSaida N (fun _ => rfl)
  let J := junta Fronteira418.formulaComoPalavra N'
  let W : TM2ComputableInPolyTime codificaSoFormula codificaEntrada (fun f => (f, leitor f)) :=
    trocaSaida J (fun f => by simp [codificaSoFormula, codificaEntrada, codificaBits])
  exact Fronteira418.QWEN.a_escrita_e_a_fronteira.mp
    (Fronteira418.QWEN.a_escrita_do_leitor_fecha leitor hcerto W)

/-- ★ **A VOLTA**: a fronteira dá a ordem fiel na fita. -/
theorem a_fronteira_da_a_ordem_fiel_na_fita (h : AFronteira) : OrdemFielNaFita :=
  o_nome_na_fita_da_a_ordem_fiel (a_fronteira_da_o_nome_na_fita h)

/-- ★ **A IDA**: a ordem fiel na fita, com a conferência dos cortes na fita, dá a fronteira. -/
theorem a_ordem_fiel_e_a_conferencia_dao_a_fronteira (hO : OrdemFielNaFita)
    (hC : ConferenciaDosCortesNaFita) : AFronteira := by
  obtain ⟨ordem, hfiel, ⟨O⟩⟩ := hO
  obtain ⟨C⟩ := hC
  let O' : TM2ComputableInPolyTime codificaSoFormula id (fun f => codificaOrdem (ordem f)) :=
    trocaSaida O (fun _ => rfl)
  obtain ⟨B⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch O'
    (boundedLoop_computableInPolyTime corpoDosBits)
  obtain ⟨L⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch O'
    (boundedLoop_computableInPolyTime corpoDasLetras)
  let B' : TM2ComputableInPolyTime codificaSoFormula id (fun f => codificaBits (ordem f).1) :=
    trocaSaida B (fun f => by
      simp only [Function.comp_apply, id_eq]
      exact os_bits_da_ordem (ordem f))
  let L' : TM2ComputableInPolyTime codificaSoFormula id (fun f => codificaIndices (ordem f).2) :=
    trocaSaida L (fun f => by
      simp only [Function.comp_apply, id_eq]
      exact as_letras_da_ordem (ordem f))
  obtain ⟨K0⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch Fronteira418.formulaComoPalavra
    (boundedLoop_computableInPolyTime corpoDoFim)
  let K : TM2ComputableInPolyTime codificaSoFormula id (fun _ => [Simbolo.fimC]) :=
    trocaSaida K0 (fun f => by
      simp only [Function.comp_apply, id_eq]
      exact o_fim_da_formula f)
  let J := junta (junta (junta L' K) Fronteira418.formulaComoPalavra) B'
  let J' : TM2ComputableInPolyTime codificaSoFormula codificaConferencia (fun f => (f, ordem f)) :=
    trocaSaida J (fun f => by
      simp only [id_eq]
      exact (codificaConferencia_em_partes f (ordem f).1 (ordem f).2).symm)
  obtain ⟨D⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch J' C
  refine ⟨trocaSaida D (fun f => ?_)⟩
  simp only [Function.comp_apply]
  rw [com_a_ordem_fiel_a_conferencia_decide f _ _ (hfiel f)]

/-- ★★ **O FECHO**: dada a conferência dos cortes na fita, a ordem fiel na fita é a fronteira. -/
theorem a_ordem_fiel_na_fita_e_a_fronteira (hC : ConferenciaDosCortesNaFita) :
    OrdemFielNaFita ↔ AFronteira :=
  ⟨fun hO => a_ordem_fiel_e_a_conferencia_dao_a_fronteira hO hC,
    a_fronteira_da_a_ordem_fiel_na_fita⟩

/-- O Nome na fita é a fronteira, sem condição. -/
theorem o_nome_na_fita_e_a_fronteira : NomeNaFita ↔ AFronteira :=
  ⟨o_nome_na_fita_da_a_fronteira, a_fronteira_da_o_nome_na_fita⟩

/-- Dada a conferência, escrever a ordem fiel na fita é escrever o Nome na fita. -/
theorem a_ordem_fiel_na_fita_e_o_nome_na_fita (hC : ConferenciaDosCortesNaFita) :
    OrdemFielNaFita ↔ NomeNaFita :=
  (a_ordem_fiel_na_fita_e_a_fronteira hC).trans o_nome_na_fita_e_a_fronteira.symm

#print axioms inverteAsPrimeiras_zero
#print axioms inverteAsPrimeiras_sem_repeticao
#print axioms confereOsCortes_iff
#print axioms a_conferencia_que_passa_da_nome
#print axioms com_a_ordem_fiel_a_conferencia_decide
#print axioms o_nome_e_ordem_fiel_com_a_lista_vazia
#print axioms codificaOrdem_injetiva
#print axioms codificaConferencia_injetiva
#print axioms o_nome_na_fita_da_a_ordem_fiel
#print axioms a_fronteira_da_o_nome_na_fita
#print axioms o_nome_na_fita_da_a_fronteira
#print axioms a_fronteira_da_a_ordem_fiel_na_fita
#print axioms a_ordem_fiel_e_a_conferencia_dao_a_fronteira
#print axioms a_ordem_fiel_na_fita_e_a_fronteira
#print axioms o_nome_na_fita_e_a_fronteira
#print axioms a_ordem_fiel_na_fita_e_o_nome_na_fita

end TGLExt.AOrdemFielNaFita
