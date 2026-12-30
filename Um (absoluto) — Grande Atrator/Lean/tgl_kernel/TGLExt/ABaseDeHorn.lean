import TGLExt.ATetelestaiNaTM2

set_option autoImplicit false

/-!
# A propagação da unidade decide Horn na fórmula crua

Na fórmula crua da fita (`FormulaCrua`, `SATcru`, `decideSAT`, `codificaSoFormula`):

* `EHorn f`: toda cláusula tem no máximo um lado positivo, contado com repetição.
* `fixa i f`: saem as cláusulas que têm o lado `(i, true)`; das outras sai o lado `(i, false)`.
* `propaga f`: fixa a primeira unidade positiva `[(i, true)]`, se houver.
* `decideHornCom n f = !(temVazia (propaga^[n] f))` e `decideHorn f = decideHornCom |f| f`.

Prova-se:

* `satcru_fixa`: com `[(i, true)] ∈ f`, `SATcru (fixa i f) ↔ SATcru f`.
* `fixa_length_lt`: com `[(i, true)] ∈ f`, `|fixa i f| < |f|`.
* `sem_unidade_depois_dos_passos`: `unidade (propaga^[n] f) = none` para todo `n ≥ |f|`.
* `horn_sem_unidade_e_sem_vazia_tem_nome`: em Horn, sem unidade positiva e sem cláusula vazia, a
  leitura que põe todas as letras em falso satisfaz a fórmula.
* ★ `a_propagacao_decide_horn`: `EHorn f → |f| ≤ n → decideHornCom n f = decideSAT f`.
* `o_passo_nao_alonga_a_fita`: `|codificaSoFormula (propaga f)| ≤ |codificaSoFormula f|`.
* `eHornBit f = true ↔ EHorn f`.

A propagação da unidade decide as fórmulas de Horn [KNOWN: Dowling e Gallier, 1984]. Este módulo é
da função: não constrói máquina de fita. `AFronteira` não é tocada: [OPEN]. Sem sorry, sem axiom.
-/

namespace TGLExt.ABaseDeHorn

open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ATetelestaiNaTM2 (satisfazivel_iff_satcru)

/-! ## 1. As definições -/

/-- [DEF] Os lados positivos de uma cláusula, com repetição. -/
def positivos (C : List (ℕ × Bool)) : List (ℕ × Bool) := C.filter (fun p => p.2)

/-- [DEF] A classe de Horn: toda cláusula tem no máximo um lado positivo. -/
def EHorn (f : FormulaCrua) : Prop := ∀ C ∈ f, (positivos C).length ≤ 1

/-- [DEF] O bit da classe de Horn. -/
def eHornBit (f : FormulaCrua) : Bool := f.all (fun C => decide ((positivos C).length ≤ 1))

/-- `eHornBit f = true` exatamente quando `EHorn f`. -/
theorem eHornBit_eq_true (f : FormulaCrua) : eHornBit f = true ↔ EHorn f := by
  simp [eHornBit, EHorn]

/-- [DEF] A letra de uma unidade positiva: `[(i, true)] ↦ some i`; toda outra cláusula `↦ none`. -/
def unidadeDe : List (ℕ × Bool) → Option ℕ
  | [(i, true)] => some i
  | _ => none

/-- `unidadeDe C = some i` exatamente quando `C = [(i, true)]`. -/
theorem unidadeDe_eq_some {C : List (ℕ × Bool)} {i : ℕ} :
    unidadeDe C = some i ↔ C = [(i, true)] := by
  constructor
  · intro h
    match C, h with
    | [(j, true)], h =>
      have hj : j = i := by simpa [unidadeDe] using h
      rw [hj]
  · rintro rfl
    rfl

/-- [DEF] A letra da primeira unidade positiva da fórmula. -/
def unidade (f : FormulaCrua) : Option ℕ := f.findSome? unidadeDe

/-- [DEF] Fixa a letra `i` em verdadeiro: saem as cláusulas que têm `(i, true)`; das outras sai o
    lado `(i, false)`. -/
def fixa (i : ℕ) (f : FormulaCrua) : FormulaCrua :=
  (f.filter (fun C => decide ((i, true) ∉ C))).map
    (fun C => C.filter (fun p => decide (p ≠ (i, false))))

/-- [DEF] Um passo da propagação: fixa a primeira unidade positiva, se houver. -/
def propaga (f : FormulaCrua) : FormulaCrua :=
  match unidade f with
  | none => f
  | some i => fixa i f

/-- [DEF] A fórmula tem cláusula vazia. -/
def temVazia (f : FormulaCrua) : Bool := f.any (fun C => C.isEmpty)

/-- [DEF] O decisor de Horn com `n` passos. -/
def decideHornCom (n : ℕ) (f : FormulaCrua) : Bool := !(temVazia (propaga^[n] f))

/-- [DEF] O decisor de Horn: um passo por cláusula. -/
def decideHorn (f : FormulaCrua) : Bool := decideHornCom f.length f

/-! ## 2. A unidade -/

/-- A unidade lida está na fórmula. -/
theorem unidade_esta_na_formula {f : FormulaCrua} {i : ℕ} (h : unidade f = some i) :
    [(i, true)] ∈ f := by
  obtain ⟨C, hC, hCi⟩ := List.exists_of_findSome?_eq_some h
  rwa [unidadeDe_eq_some.mp hCi] at hC

/-- Sem unidade lida, nenhuma cláusula é unidade positiva. -/
theorem sem_unidade {f : FormulaCrua} (h : unidade f = none) (C : List (ℕ × Bool)) (hC : C ∈ f)
    (i : ℕ) : C ≠ [(i, true)] := by
  intro hCi
  have h1 : unidadeDe C = none := List.findSome?_eq_none_iff.mp h C hC
  rw [hCi] at h1
  simp [unidadeDe] at h1

/-! ## 3. Fixar uma unidade -/

/-- Com a unidade `[(i, true)]` na fórmula, fixar `i` não muda a satisfatibilidade crua. -/
theorem satcru_fixa {f : FormulaCrua} {i : ℕ} (h : [(i, true)] ∈ f) :
    SATcru (fixa i f) ↔ SATcru f := by
  constructor
  · rintro ⟨x, hx⟩
    refine ⟨fun j => if j = i then true else x j, ?_⟩
    intro C hC
    by_cases hi : (i, true) ∈ C
    · exact ⟨(i, true), hi, by simp⟩
    · have hD : C.filter (fun p => decide (p ≠ (i, false))) ∈ fixa i f :=
        List.mem_map.mpr ⟨C, List.mem_filter.mpr ⟨hC, by simpa using hi⟩, rfl⟩
      obtain ⟨p, hp, hxp⟩ := hx _ hD
      obtain ⟨hpC, hpne⟩ := List.mem_filter.mp hp
      have hpne' : p ≠ (i, false) := by simpa using hpne
      have hp1 : p.1 ≠ i := by
        intro h1
        rcases p with ⟨a, b⟩
        simp only at h1
        subst h1
        cases b
        · exact hpne' rfl
        · exact hi hpC
      exact ⟨p, hpC, by simp [hp1, hxp]⟩
  · rintro ⟨x, hx⟩
    have hxi : x i = true := by
      obtain ⟨p, hp, hxp⟩ := hx _ h
      rw [List.mem_singleton.mp hp] at hxp
      exact hxp
    refine ⟨x, ?_⟩
    intro D hD
    obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
    obtain ⟨hCf, -⟩ := List.mem_filter.mp hC
    obtain ⟨p, hp, hxp⟩ := hx C hCf
    refine ⟨p, List.mem_filter.mpr ⟨hp, ?_⟩, hxp⟩
    have : p ≠ (i, false) := by
      rintro rfl
      rw [hxi] at hxp
      exact Bool.noConfusion hxp
    simpa using this

/-- Com a unidade `[(i, true)]` na fórmula, fixar `i` tira pelo menos uma cláusula. -/
theorem fixa_length_lt {f : FormulaCrua} {i : ℕ} (h : [(i, true)] ∈ f) :
    (fixa i f).length < f.length := by
  unfold fixa
  rw [List.length_map]
  exact List.length_filter_lt_length_iff_exists.mpr ⟨[(i, true)], h, by simp⟩

/-- Fixar nunca aumenta o número de cláusulas. -/
theorem fixa_length_le (i : ℕ) (f : FormulaCrua) : (fixa i f).length ≤ f.length := by
  unfold fixa
  rw [List.length_map]
  exact List.length_filter_le _ _

/-- Fixar preserva a classe de Horn. -/
theorem eHorn_fixa {f : FormulaCrua} (h : EHorn f) (i : ℕ) : EHorn (fixa i f) := by
  intro D hD
  obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hD
  obtain ⟨hCf, -⟩ := List.mem_filter.mp hC
  exact le_trans (List.Sublist.length_le (List.Sublist.filter _ List.filter_sublist)) (h C hCf)

/-- Fixar preserva a cláusula vazia: `temVazia (fixa i f) = true` se `temVazia f = true`. -/
theorem temVazia_fixa {f : FormulaCrua} (i : ℕ) (h : temVazia f = true) :
    temVazia (fixa i f) = true := by
  unfold temVazia at h ⊢
  rw [List.any_eq_true] at h ⊢
  obtain ⟨C, hC, hCe⟩ := h
  have hCn : C = [] := List.isEmpty_iff.mp hCe
  subst hCn
  exact ⟨[], List.mem_map.mpr ⟨[], List.mem_filter.mpr ⟨hC, by simp⟩, rfl⟩, rfl⟩

/-! ## 4. O passo -/

/-- O passo não muda a satisfatibilidade crua. -/
theorem satcru_propaga (f : FormulaCrua) : SATcru (propaga f) ↔ SATcru f := by
  unfold propaga
  cases hu : unidade f with
  | none => exact Iff.rfl
  | some i => exact satcru_fixa (unidade_esta_na_formula hu)

/-- O passo preserva a classe de Horn. -/
theorem eHorn_propaga {f : FormulaCrua} (h : EHorn f) : EHorn (propaga f) := by
  unfold propaga
  cases unidade f with
  | none => exact h
  | some i => exact eHorn_fixa h i

/-- Sem unidade, o passo é a identidade. -/
theorem propaga_sem_unidade {f : FormulaCrua} (h : unidade f = none) : propaga f = f := by
  unfold propaga
  rw [h]

/-- Com unidade, o passo tira pelo menos uma cláusula. -/
theorem propaga_length_lt {f : FormulaCrua} (h : unidade f ≠ none) :
    (propaga f).length < f.length := by
  unfold propaga
  cases hu : unidade f with
  | none => exact absurd hu h
  | some i => exact fixa_length_lt (unidade_esta_na_formula hu)

/-- O passo nunca aumenta o número de cláusulas. -/
theorem propaga_length_le (f : FormulaCrua) : (propaga f).length ≤ f.length := by
  unfold propaga
  cases unidade f with
  | none => exact le_rfl
  | some i => exact fixa_length_le i f

/-- Os passos não mudam a satisfatibilidade crua. -/
theorem satcru_passos (n : ℕ) (f : FormulaCrua) : SATcru (propaga^[n] f) ↔ SATcru f := by
  induction n generalizing f with
  | zero => exact Iff.rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply]
    exact (ih (propaga f)).trans (satcru_propaga f)

/-- Os passos preservam a classe de Horn. -/
theorem eHorn_passos (n : ℕ) {f : FormulaCrua} (h : EHorn f) : EHorn (propaga^[n] f) := by
  induction n generalizing f with
  | zero => exact h
  | succ n ih =>
    rw [Function.iterate_succ_apply]
    exact ih (eHorn_propaga h)

/-- ★ Depois de `n ≥ |f|` passos não há unidade positiva. -/
theorem sem_unidade_depois_dos_passos (n : ℕ) (f : FormulaCrua) (hn : f.length ≤ n) :
    unidade (propaga^[n] f) = none := by
  induction n generalizing f with
  | zero =>
    have hf : f = [] := List.length_eq_zero_iff.mp (Nat.le_zero.mp hn)
    subst hf
    rfl
  | succ n ih =>
    rw [Function.iterate_succ_apply]
    by_cases hu : unidade f = none
    · rw [propaga_sem_unidade hu, Function.iterate_fixed (propaga_sem_unidade hu)]
      exact hu
    · exact ih (propaga f) (by have := propaga_length_lt hu; omega)

/-! ## 5. O ponto fixo -/

/-- Com cláusula vazia, a fórmula não é satisfazível. -/
theorem com_vazia_nao_tem_nome {f : FormulaCrua} (h : temVazia f = true) : ¬ SATcru f := by
  rintro ⟨x, hx⟩
  unfold temVazia at h
  rw [List.any_eq_true] at h
  obtain ⟨C, hC, hCe⟩ := h
  have hCn : C = [] := List.isEmpty_iff.mp hCe
  subst hCn
  obtain ⟨p, hp, -⟩ := hx [] hC
  exact absurd hp List.not_mem_nil

/-- ★ Em Horn, sem unidade positiva e sem cláusula vazia, a leitura de todas as letras em falso
    satisfaz a fórmula. -/
theorem horn_sem_unidade_e_sem_vazia_tem_nome {f : FormulaCrua} (hH : EHorn f)
    (hu : unidade f = none) (hv : temVazia f = false) : SATcru f := by
  refine ⟨fun _ => false, ?_⟩
  intro C hC
  have hpos := hH C hC
  have hne : C ≠ [] := by
    rintro rfl
    have : temVazia f = true := by
      unfold temVazia
      rw [List.any_eq_true]
      exact ⟨[], hC, rfl⟩
    rw [hv] at this
    exact Bool.noConfusion this
  match C, hC, hpos, hne with
  | [(i, b)], hC, _, _ =>
    cases b with
    | false => exact ⟨(i, false), by simp, rfl⟩
    | true => exact absurd rfl (sem_unidade hu _ hC i)
  | (i, b) :: (j, c) :: t, _, hpos, _ =>
    cases b with
    | false => exact ⟨(i, false), by simp, rfl⟩
    | true =>
      cases c with
      | false => exact ⟨(j, false), by simp, rfl⟩
      | true =>
        exfalso
        simp [positivos] at hpos

/-! ## 6. O decisor -/

/-- O bit SAT é verdadeiro exatamente quando a fórmula é cruamente satisfazível. -/
theorem decideSAT_eq_true_iff (f : FormulaCrua) : decideSAT f = true ↔ SATcru f := by
  classical
  rw [decideSAT, decide_eq_true_eq, satisfazivel_iff_satcru]

/-- ★★ A PROPAGAÇÃO DECIDE HORN: em toda fórmula de Horn, com `n ≥ |f|` passos, o decisor escreve
    o bit SAT. -/
theorem a_propagacao_decide_horn {f : FormulaCrua} (hH : EHorn f) {n : ℕ} (hn : f.length ≤ n) :
    decideHornCom n f = decideSAT f := by
  unfold decideHornCom
  cases hv : temVazia (propaga^[n] f) with
  | true =>
    have h1 : ¬ SATcru f := fun hs =>
      com_vazia_nao_tem_nome hv ((satcru_passos n f).mpr hs)
    have h2 : decideSAT f = false := by
      cases hd : decideSAT f with
      | false => rfl
      | true => exact absurd ((decideSAT_eq_true_iff f).mp hd) h1
    rw [h2]
    rfl
  | false =>
    have h1 : SATcru f := (satcru_passos n f).mp
      (horn_sem_unidade_e_sem_vazia_tem_nome (eHorn_passos n hH)
        (sem_unidade_depois_dos_passos n f hn) hv)
    rw [(decideSAT_eq_true_iff f).mpr h1]
    rfl

/-- Em toda fórmula de Horn, `decideHorn f = decideSAT f`. -/
theorem decideHorn_eq_decideSAT {f : FormulaCrua} (hH : EHorn f) : decideHorn f = decideSAT f :=
  a_propagacao_decide_horn hH le_rfl

/-! ## 7. A fita não cresce -/

/-- Os lados de `fixa i f`, em ordem, são sublista dos lados de `f`. -/
theorem fixa_flatten_sublist (i : ℕ) (f : FormulaCrua) :
    (fixa i f).flatten.Sublist f.flatten := by
  induction f with
  | nil => exact List.Sublist.refl _
  | cons C t ih =>
    have ih' : (fixa i t).flatten.Sublist t.flatten := ih
    by_cases hi : (i, true) ∈ C
    · have h1 : fixa i (C :: t) = fixa i t := by
        simp [fixa, hi]
      rw [h1, List.flatten_cons]
      exact ih'.trans (List.sublist_append_right _ _)
    · have h1 : fixa i (C :: t) =
          C.filter (fun p => decide (p ≠ (i, false))) :: fixa i t := by
        simp [fixa, hi]
      rw [h1, List.flatten_cons, List.flatten_cons]
      exact List.Sublist.append List.filter_sublist ih'

/-- O comprimento da fita da fórmula. -/
theorem comprimento_da_fita (f : FormulaCrua) :
    (codificaSoFormula f).length =
      (f.flatten.map Prod.fst).sum + f.flatten.length + f.length + 2 := by
  have := comprimento_exato f []
  simpa [codificaSoFormula] using this

/-- A fita da fórmula: as cláusulas, `fimF` e `sep`. -/
theorem fita_da_formula (f : FormulaCrua) :
    codificaSoFormula f = f.flatMap codificaClausula ++ [Simbolo.fimF, Simbolo.sep] := by
  simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits]

/-- As cláusulas cabem na fita: `|f| ≤ |codificaSoFormula f|`. -/
theorem clausulas_cabem_na_fita (f : FormulaCrua) : f.length ≤ (codificaSoFormula f).length := by
  have := comprimento_da_fita f
  omega

/-- Fixar não alonga a fita. -/
theorem fixa_nao_alonga_a_fita (i : ℕ) (f : FormulaCrua) :
    (codificaSoFormula (fixa i f)).length ≤ (codificaSoFormula f).length := by
  rw [comprimento_da_fita, comprimento_da_fita]
  have hs := fixa_flatten_sublist i f
  have h1 : ((fixa i f).flatten.map Prod.fst).sum ≤ (f.flatten.map Prod.fst).sum :=
    List.Sublist.sum_le_sum (hs.map Prod.fst) (fun a _ => Nat.zero_le a)
  have h2 := hs.length_le
  have h3 := fixa_length_le i f
  omega

/-- ★ O passo não alonga a fita: `|codificaSoFormula (propaga f)| ≤ |codificaSoFormula f|`. -/
theorem o_passo_nao_alonga_a_fita (f : FormulaCrua) :
    (codificaSoFormula (propaga f)).length ≤ (codificaSoFormula f).length := by
  unfold propaga
  cases unidade f with
  | none => exact le_rfl
  | some i => exact fixa_nao_alonga_a_fita i f

end TGLExt.ABaseDeHorn
