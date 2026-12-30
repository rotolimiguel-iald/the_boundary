import Mathlib.Combinatorics.Enumerative.Catalan.Basic
import Mathlib.Data.Sym.Sym2
import Mathlib.Data.Nat.Factorial.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

set_option autoImplicit false

namespace TGLExt.OsPasseiosDeWigner

open Finset

variable {α : Type*}

/-! ## Passeios, arestas e vértices -/

/-- As arestas (não orientadas) do passeio `x → l₁ → l₂ → ⋯`. -/
def arestas : α → List α → List (Sym2 α)
  | _, [] => []
  | x, y :: l => s(x, y) :: arestas y l

/-- O último vértice do passeio `x → l₁ → ⋯`. -/
def fim : α → List α → α
  | x, [] => x
  | _, y :: l => fim y l

@[simp] theorem arestas_nil (x : α) : arestas x [] = [] := rfl
@[simp] theorem arestas_cons (x y : α) (l : List α) :
    arestas x (y :: l) = s(x, y) :: arestas y l := rfl
@[simp] theorem fim_nil (x : α) : fim x [] = x := rfl
@[simp] theorem fim_cons (x y : α) (l : List α) : fim x (y :: l) = fim y l := rfl

theorem fim_append (x : α) (p q : List α) : fim x (p ++ q) = fim (fim x p) q := by
  induction p generalizing x with
  | nil => rfl
  | cons y p ih => exact ih y

theorem arestas_append (x : α) (p q : List α) :
    arestas x (p ++ q) = arestas x p ++ arestas (fim x p) q := by
  induction p generalizing x with
  | nil => rfl
  | cons y p ih => simp [ih]

theorem length_arestas (x : α) (l : List α) : (arestas x l).length = l.length := by
  induction l generalizing x with
  | nil => rfl
  | cons y l ih => simp [ih]

variable [DecidableEq α]

/-- Os vértices visitados pelo passeio. -/
def vert (x : α) (l : List α) : Finset α := insert x l.toFinset

/-- As arestas distintas que não são laços. -/
def arestasNL (x : α) (l : List α) : Finset (Sym2 α) :=
  (arestas x l).toFinset.filter (fun e => ¬ e.IsDiag)

theorem vert_cons (x y : α) (l : List α) : vert x (y :: l) = insert x (vert y l) := by
  simp [vert]

theorem mem_vert {x v : α} {l : List α} : v ∈ vert x l ↔ v = x ∨ v ∈ l := by
  simp [vert]

theorem mem_vert_self (x : α) (l : List α) : x ∈ vert x l := mem_insert_self _ _

theorem fim_mem_vert (x : α) (l : List α) : fim x l ∈ vert x l := by
  induction l generalizing x with
  | nil => exact mem_vert_self _ _
  | cons y l ih => rw [fim_cons, vert_cons]; exact mem_insert_of_mem (ih y)

omit [DecidableEq α] in
theorem fim_mem {x : α} {l : List α} (h : l ≠ []) : fim x l ∈ l := by
  induction l generalizing x with
  | nil => exact absurd rfl h
  | cons y l ih =>
    rw [fim_cons]
    rcases l with _ | ⟨z, l⟩
    · simp
    · exact List.mem_cons_of_mem _ (ih (List.cons_ne_nil _ _))

theorem vert_append (x : α) (p q : List α) :
    vert x (p ++ q) = vert x p ∪ vert (fim x p) q := by
  have h := fim_mem_vert x p
  ext v
  simp only [mem_vert, List.mem_append, mem_union] at h ⊢
  constructor
  · rintro (h1 | h1 | h1)
    · exact Or.inl (Or.inl h1)
    · exact Or.inl (Or.inr h1)
    · exact Or.inr (Or.inr h1)
  · rintro ((h1 | h1) | (h1 | h1))
    · exact Or.inl h1
    · exact Or.inr (Or.inl h1)
    · subst h1
      rcases h with h | h
      · exact Or.inl h
      · exact Or.inr (Or.inl h)
    · exact Or.inr (Or.inr h1)

theorem mem_vert_of_mem_arestas {x : α} {l : List α} {e : Sym2 α} (he : e ∈ arestas x l)
    {v : α} (hv : v ∈ e) : v ∈ vert x l := by
  induction l generalizing x with
  | nil => simp at he
  | cons y l ih =>
    rw [arestas_cons, List.mem_cons] at he
    rw [vert_cons]
    rcases he with rfl | he
    · rcases Sym2.mem_iff.mp hv with rfl | rfl
      · exact mem_insert_self _ _
      · exact mem_insert_of_mem (mem_vert_self _ _)
    · exact mem_insert_of_mem (ih he)

theorem mem_arestas_of_mem_arestasNL {x : α} {l : List α} {e : Sym2 α}
    (he : e ∈ arestasNL x l) : e ∈ arestas x l :=
  List.mem_toFinset.mp (mem_filter.mp he).1

theorem arestasNL_sub (x : α) (l : List α) : arestasNL x l ⊆ (arestas x l).toFinset :=
  filter_subset _ _

theorem arestasNL_nil (x : α) : arestasNL x ([] : List α) = ∅ := by
  simp [arestasNL]

theorem arestasNL_cons (x y : α) (l : List α) :
    arestasNL x (y :: l) = if x = y then arestasNL y l else insert s(x, y) (arestasNL y l) := by
  unfold arestasNL
  split_ifs with h
  · subst h
    ext e
    simp only [mem_filter, List.mem_toFinset, arestas_cons, List.mem_cons]
    constructor
    · rintro ⟨rfl | h1, h2⟩
      · exact absurd (Sym2.mk_isDiag_iff.mpr rfl) h2
      · exact ⟨h1, h2⟩
    · rintro ⟨h1, h2⟩
      exact ⟨Or.inr h1, h2⟩
  · ext e
    simp only [mem_filter, mem_insert, List.mem_toFinset, arestas_cons, List.mem_cons]
    constructor
    · rintro ⟨rfl | h1, h2⟩
      · exact Or.inl rfl
      · exact Or.inr ⟨h1, h2⟩
    · rintro (rfl | ⟨h1, h2⟩)
      · exact ⟨Or.inl rfl, by rwa [Sym2.mk_isDiag_iff]⟩
      · exact ⟨Or.inr h1, h2⟩

/-! ## A cota grossa: `#vértices ≤ #arestas distintas sem laços + 1` -/

/-- As extremidades das arestas de `F` estão em `S`. -/
def Fechado (S : Finset α) (F : Finset (Sym2 α)) : Prop := ∀ e ∈ F, ∀ v ∈ e, v ∈ S

theorem fechado_vert (x : α) (l : List α) : Fechado (vert x l) (arestasNL x l) :=
  fun _ he _ hv => mem_vert_of_mem_arestas (mem_arestas_of_mem_arestasNL he) hv

/-- Cada vértice novo entra por uma aresta nova: se `x ∈ S` e as extremidades das arestas de `F`
    estão em `S`, então `#(S ∪ vert x l) + #F ≤ #(F ∪ arestasNL x l) + #S`. -/
theorem cota_estendida (l : List α) : ∀ (x : α) (S : Finset α) (F : Finset (Sym2 α)),
    x ∈ S → Fechado S F →
    #(S ∪ vert x l) + #F ≤ #(F ∪ arestasNL x l) + #S := by
  induction l with
  | nil =>
    intro x S F hx _
    have h1 : S ∪ vert x [] = S := by
      ext v
      simp only [mem_union, mem_vert, List.not_mem_nil, or_false]
      constructor
      · rintro (h | rfl)
        · exact h
        · exact hx
      · exact Or.inl
    rw [h1, arestasNL_nil, union_empty, add_comm]
  | cons y l ih =>
    intro x S F hx hF
    rw [vert_cons, arestasNL_cons]
    by_cases hy : y ∈ S
    · have hS : S ∪ insert x (vert y l) = S ∪ vert y l := by
        ext v
        simp only [mem_union, mem_insert]
        constructor
        · rintro (h | rfl | h)
          · exact Or.inl h
          · exact Or.inl hx
          · exact Or.inr h
        · rintro (h | h)
          · exact Or.inl h
          · exact Or.inr (Or.inr h)
      rw [hS]
      split_ifs with hxy
      · exact ih y S F hy hF
      · have hF' : Fechado S (insert s(x, y) F) := by
          intro e he v hv
          rcases mem_insert.mp he with rfl | he
          · rcases Sym2.mem_iff.mp hv with rfl | rfl
            · exact hx
            · exact hy
          · exact hF e he v hv
        have h := ih y S (insert s(x, y) F) hy hF'
        have hc : #F ≤ #(insert s(x, y) F) := card_le_card (subset_insert _ _)
        have he : insert s(x, y) F ∪ arestasNL y l = F ∪ insert s(x, y) (arestasNL y l) := by
          ext
          simp only [mem_union, mem_insert]
          tauto
        rw [← he]
        omega
    · have hxy : x ≠ y := fun h => hy (h ▸ hx)
      rw [if_neg hxy]
      have hF' : Fechado (insert y S) (insert s(x, y) F) := by
        intro e he v hv
        rcases mem_insert.mp he with rfl | he
        · rcases Sym2.mem_iff.mp hv with rfl | rfl
          · exact mem_insert_of_mem hx
          · exact mem_insert_self _ _
        · exact mem_insert_of_mem (hF e he v hv)
      have h := ih y (insert y S) (insert s(x, y) F) (mem_insert_self _ _) hF'
      have hnot : s(x, y) ∉ F := fun h => hy (hF _ h y (Sym2.mem_mk_right x y))
      rw [card_insert_of_notMem hnot, card_insert_of_notMem hy] at h
      have hyv : y ∈ vert y l := mem_vert_self y l
      have hS : S ∪ insert x (vert y l) = insert y S ∪ vert y l := by
        ext v
        simp only [mem_union, mem_insert]
        constructor
        · rintro (h | rfl | h)
          · exact Or.inl (Or.inr h)
          · exact Or.inl (Or.inr hx)
          · exact Or.inr h
        · rintro ((rfl | h) | h)
          · exact Or.inr (Or.inr hyv)
          · exact Or.inl h
          · exact Or.inr (Or.inr h)
      have he : insert s(x, y) F ∪ arestasNL y l = F ∪ insert s(x, y) (arestasNL y l) := by
        ext
        simp only [mem_union, mem_insert]
        tauto
      rw [hS, ← he]
      omega

/-- ★★ A cota grossa de um passeio: `#vértices ≤ #arestas distintas (sem laços) + 1`. -/
theorem cota_um (x : α) (l : List α) : #(vert x l) ≤ #(arestasNL x l) + 1 := by
  have h := cota_estendida l x {x} ∅ (mem_singleton_self x) (by intro e he; simp at he)
  have h1 : ({x} : Finset α) ∪ vert x l = vert x l := by
    ext v
    simp only [mem_union, mem_singleton]
    constructor
    · rintro (rfl | h)
      · exact mem_vert_self _ _
      · exact h
    · exact Or.inr
  rw [h1, empty_union, card_empty, card_singleton] at h
  omega

/-- O passo da cadeia: se `#S ≤ #F + 1`, as extremidades das arestas de `F` estão em `S` e
    `x ∈ S`, então `S ∪ vert x l` e `F ∪ arestasNL x l` satisfazem a mesma cota e o mesmo fecho. -/
theorem cota_passo {S : Finset α} {F : Finset (Sym2 α)} (hS : #S ≤ #F + 1)
    (hF : Fechado S F) {x : α} (hx : x ∈ S) (l : List α) :
    #(S ∪ vert x l) ≤ #(F ∪ arestasNL x l) + 1 ∧ Fechado (S ∪ vert x l) (F ∪ arestasNL x l) := by
  refine ⟨?_, ?_⟩
  · have := cota_estendida l x S F hx hF
    omega
  · intro e he v hv
    rcases mem_union.mp he with he | he
    · exact mem_union_left _ (hF e he v hv)
    · exact mem_union_right _ (fechado_vert x l e he v hv)

/-- Três passeios, o segundo partindo de um vértice do primeiro e o terceiro de um vértice dos dois
    anteriores: `#vértices da união ≤ #arestas distintas sem laços da união + 1`. -/
theorem cota_tres {x₁ x₂ x₃ : α} {l₁ l₂ l₃ : List α} (h₂ : x₂ ∈ vert x₁ l₁)
    (h₃ : x₃ ∈ vert x₁ l₁ ∪ vert x₂ l₂) :
    #(vert x₁ l₁ ∪ vert x₂ l₂ ∪ vert x₃ l₃)
      ≤ #(arestasNL x₁ l₁ ∪ arestasNL x₂ l₂ ∪ arestasNL x₃ l₃) + 1 := by
  obtain ⟨a1, a2⟩ := cota_passo (cota_um x₁ l₁) (fechado_vert x₁ l₁) h₂ l₂
  exact (cota_passo a1 a2 h₃ l₃).1

/-- Dois passeios, o segundo partindo de um vértice do primeiro:
    `#vértices da união ≤ #arestas distintas sem laços da união + 1`. -/
theorem cota_dois {x₁ x₂ : α} {l₁ l₂ : List α} (h₂ : x₂ ∈ vert x₁ l₁) :
    #(vert x₁ l₁ ∪ vert x₂ l₂) ≤ #(arestasNL x₁ l₁ ∪ arestasNL x₂ l₂) + 1 :=
  (cota_passo (cota_um x₁ l₁) (fechado_vert x₁ l₁) h₂ l₂).1

/-! ## Passeios pares -/

/-- Uma lista de arestas é par se toda aresta aparece um número par de vezes. -/
def ParL (L : List (Sym2 α)) : Prop := ∀ e ∈ L, Even (L.count e)

instance (L : List (Sym2 α)) : Decidable (ParL L) := by
  unfold ParL
  infer_instance

theorem ParL.even_count {L : List (Sym2 α)} (h : ParL L) (e : Sym2 α) : Even (L.count e) := by
  by_cases he : e ∈ L
  · exact h e he
  · rw [List.count_eq_zero_of_not_mem he]
    exact ⟨0, rfl⟩

theorem parL_of_even_count {L : List (Sym2 α)} (h : ∀ e, Even (L.count e)) : ParL L :=
  fun e _ => h e

theorem dois_le_count {L : List (Sym2 α)} (h : ParL L) {e : Sym2 α} (he : e ∈ L) :
    2 ≤ L.count e := by
  obtain ⟨r, hr⟩ := h e he
  have := List.count_pos_iff.mpr he
  omega

/-- ★★ Numa lista par, `2 · #arestas distintas ≤ comprimento da lista`. -/
theorem dois_card_le_length {L : List (Sym2 α)} (h : ParL L) : 2 * #L.toFinset ≤ L.length := by
  rw [← List.sum_toFinset_count_eq_length, mul_comm, ← smul_eq_mul, ← sum_const]
  exact sum_le_sum fun e he => dois_le_count h (List.mem_toFinset.mp he)

theorem even_length {L : List (Sym2 α)} (h : ParL L) : Even L.length := by
  rw [← List.sum_toFinset_count_eq_length, even_iff_two_dvd]
  exact dvd_sum fun e he => even_iff_two_dvd.mp (h e (List.mem_toFinset.mp he))

theorem parL_append {L₁ L₂ : List (Sym2 α)} (h₁ : ParL L₁) (h₂ : ParL L₂) : ParL (L₁ ++ L₂) :=
  parL_of_even_count fun e => by
    rw [List.count_append]
    exact (h₁.even_count e).add (h₂.even_count e)

/-- ★★★ Um passeio par de comprimento `m` visita no máximo `m/2 + 1` vértices. -/
theorem cota_par {x : α} {l : List α} (h : ParL (arestas x l)) :
    2 * #(vert x l) ≤ l.length + 2 := by
  have h1 := cota_um x l
  have h2 := card_le_card (arestasNL_sub x l)
  have h3 := dois_card_le_length h
  rw [length_arestas] at h3
  omega

/-! ## O caso extremo: `#vértices = m/2 + 1` -/

theorem maximo_card_D {x : α} {l : List α} (h : ParL (arestas x l))
    (hm : 2 * #(vert x l) = l.length + 2) : 2 * #(arestas x l).toFinset = l.length := by
  have h1 := cota_um x l
  have h2 := card_le_card (arestasNL_sub x l)
  have h3 := dois_card_le_length h
  rw [length_arestas] at h3
  omega

theorem maximo_sem_lacos {x : α} {l : List α} (h : ParL (arestas x l))
    (hm : 2 * #(vert x l) = l.length + 2) : arestasNL x l = (arestas x l).toFinset := by
  apply eq_of_subset_of_card_le (arestasNL_sub x l)
  have h1 := cota_um x l
  have h3 := maximo_card_D h hm
  omega

theorem maximo_nao_laco {x : α} {l : List α} (h : ParL (arestas x l))
    (hm : 2 * #(vert x l) = l.length + 2) {e : Sym2 α} (he : e ∈ arestas x l) : ¬ e.IsDiag := by
  have : e ∈ arestasNL x l := by
    rw [maximo_sem_lacos h hm]
    exact List.mem_toFinset.mpr he
  exact (mem_filter.mp this).2

theorem maximo_conta_dois {x : α} {l : List α} (h : ParL (arestas x l))
    (hm : 2 * #(vert x l) = l.length + 2) {e : Sym2 α} (he : e ∈ arestas x l) :
    (arestas x l).count e = 2 := by
  have hD := maximo_card_D h hm
  have hs := List.sum_toFinset_count_eq_length (arestas x l)
  rw [length_arestas] at hs
  have hge : ∀ f ∈ (arestas x l).toFinset, 2 ≤ (arestas x l).count f :=
    fun f hf => dois_le_count h (List.mem_toFinset.mp hf)
  by_contra hne
  have hlt : 2 < (arestas x l).count e := by
    have := hge e (List.mem_toFinset.mpr he)
    omega
  have : ∑ _f ∈ (arestas x l).toFinset, 2 < ∑ f ∈ (arestas x l).toFinset, (arestas x l).count f :=
    sum_lt_sum hge ⟨e, List.mem_toFinset.mpr he, hlt⟩
  rw [sum_const, smul_eq_mul, hs] at this
  omega

/-- ★★★ No caso extremo nenhuma aresta sobra: se o passeio é par, `2·#vértices = comprimento + 2` e
    `F` está contido nas arestas distintas do passeio menos uma aresta `e₀` dele, então não vale
    `#vértices ≤ #F + 1`. -/
theorem sem_aresta_sobrando {x : α} {l : List α} (h : ParL (arestas x l))
    (hm : 2 * #(vert x l) = l.length + 2) {e₀ : Sym2 α} (he₀ : e₀ ∈ arestas x l)
    {F : Finset (Sym2 α)} (hF : F ⊆ (arestas x l).toFinset.erase e₀)
    (hV : #(vert x l) ≤ #F + 1) : False := by
  have h3 := maximo_card_D h hm
  have h4 := card_le_card hF
  rw [card_erase_of_mem (List.mem_toFinset.mpr he₀)] at h4
  have hpos : 0 < #(arestas x l).toFinset := card_pos.mpr ⟨e₀, List.mem_toFinset.mpr he₀⟩
  omega

/-! ## Cortes de um passeio -/

theorem separa_aresta {x : α} {l : List α} {e : Sym2 α} (he : e ∈ arestas x l) :
    ∃ p z q, l = p ++ z :: q ∧ e = s(fim x p, z) ∧ e ∉ arestas x p := by
  induction l generalizing x with
  | nil => simp at he
  | cons y l ih =>
    by_cases h : e = s(x, y)
    · exact ⟨[], y, l, rfl, h, by simp⟩
    · rw [arestas_cons, List.mem_cons] at he
      obtain ⟨p, z, q, rfl, h1, h2⟩ := ih (he.resolve_left h)
      refine ⟨y :: p, z, q, rfl, h1, ?_⟩
      rw [arestas_cons, List.mem_cons]
      push Not
      exact ⟨h, h2⟩

theorem separa_vertice {x v : α} {l : List α} (hv : v ∈ vert x l) :
    ∃ p q, l = p ++ q ∧ fim x p = v := by
  induction l generalizing x with
  | nil =>
    rw [mem_vert] at hv
    simp only [List.not_mem_nil, or_false] at hv
    exact ⟨[], [], rfl, hv.symm⟩
  | cons y l ih =>
    rw [vert_cons, mem_insert] at hv
    rcases hv with rfl | hv
    · exact ⟨[], y :: l, rfl, rfl⟩
    · obtain ⟨p, q, rfl, h⟩ := ih hv
      exact ⟨y :: p, q, rfl, h⟩

theorem primeira_ocorrencia {r : α} {l : List α} (h : r ∈ l) :
    ∃ u R, l = u ++ r :: R ∧ r ∉ u := by
  induction l with
  | nil => simp at h
  | cons y l ih =>
    by_cases hy : y = r
    · exact ⟨[], l, by simp [hy], by simp⟩
    · obtain ⟨u, R, rfl, hu⟩ := ih ((List.mem_cons.mp h).resolve_left (Ne.symm hy))
      exact ⟨y :: u, R, rfl, by simp [hu, Ne.symm hy]⟩

omit [DecidableEq α] in
theorem separa_unica {r : α} {q : List α} : ∀ {q' R R' : List α}, r ∉ q → r ∉ q' →
    q ++ r :: R = q' ++ r :: R' → q = q' ∧ R = R' := by
  induction q with
  | nil =>
    intro q' R R' _ h' h
    cases q' with
    | nil => simp at h; exact ⟨rfl, h⟩
    | cons y q' =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at h
      exact absurd (h.1 ▸ List.mem_cons_self) h'
  | cons y q ih =>
    intro q' R R' hq h' h
    cases q' with
    | nil =>
      simp only [List.nil_append, List.cons_append, List.cons.injEq] at h
      exact absurd (h.1 ▸ List.mem_cons_self) hq
    | cons y' q' =>
      simp only [List.cons_append, List.cons.injEq] at h
      obtain ⟨h1, h2⟩ := ih (fun hh => hq (List.mem_cons_of_mem _ hh))
        (fun hh => h' (List.mem_cons_of_mem _ hh)) h.2
      exact ⟨by rw [h.1, h1], h2⟩

/-! ## Listas de comprimento dado -/

/-- As listas de comprimento `n` com entradas em `S`. -/
def listas (S : Finset α) : ℕ → Finset (List α)
  | 0 => {[]}
  | n + 1 => (S ×ˢ listas S n).image (fun p => p.1 :: p.2)

theorem mem_listas {S : Finset α} {n : ℕ} {l : List α} :
    l ∈ listas S n ↔ l.length = n ∧ ∀ y ∈ l, y ∈ S := by
  induction n generalizing l with
  | zero =>
    cases l with
    | nil => simp [listas]
    | cons y l => simp [listas]
  | succ n ih =>
    cases l with
    | nil => simp [listas]
    | cons y l =>
      simp only [listas, mem_image, mem_product, Prod.exists, List.cons.injEq, List.length_cons,
        List.mem_cons, forall_eq_or_imp, ih]
      constructor
      · rintro ⟨a, b, ⟨ha, hb1, hb2⟩, rfl, rfl⟩
        exact ⟨by omega, ha, hb2⟩
      · rintro ⟨h1, h2, h3⟩
        exact ⟨y, l, ⟨h2, by omega, h3⟩, rfl, rfl⟩

theorem card_listas (S : Finset α) (n : ℕ) : #(listas S n) = #S ^ n := by
  induction n with
  | zero => simp [listas]
  | succ n ih =>
    rw [listas, card_image_of_injective, card_product, ih, pow_succ, mul_comm]
    rintro ⟨a, l⟩ ⟨b, l'⟩ h
    simp only [List.cons.injEq] at h
    rw [h.1, h.2]

/-! ## Os passeios de árvore -/

/-- Os passeios de árvore em `S` com raiz `r`: fechados, pares, de comprimento `2k`, com
    `k + 1` vértices (o máximo que `cota_par` permite a um passeio par de comprimento `2k`). -/
def arvores (S : Finset α) (r : α) (k : ℕ) : Finset (List α) :=
  (listas S (2 * k)).filter (fun l => fim r l = r ∧ ParL (arestas r l) ∧ #(vert r l) = k + 1)

theorem mem_arvores {S : Finset α} {r : α} {k : ℕ} {l : List α} :
    l ∈ arvores S r k ↔ (l.length = 2 * k ∧ ∀ y ∈ l, y ∈ S) ∧
      fim r l = r ∧ ParL (arestas r l) ∧ #(vert r l) = k + 1 := by
  rw [arvores, mem_filter, mem_listas]

/-- ★★★ O PRIMEIRO RETORNO: todo passeio de árvore de comprimento `2k + 2` é
    `r → a → T₁ → r → T₂`, com `a ∈ S ∖ {r}`, `T₁` um passeio de árvore em `S ∖ {r}` com raiz `a` e
    comprimento `2i` (volta a `a`), `T₂` um passeio de árvore em `S ∖ vert(a, T₁)` com raiz `r` e
    comprimento `2(k − i)`, e `i ≤ k`. -/
theorem decompoe {S : Finset α} {r : α} {k : ℕ} {l : List α} (hl : l ∈ arvores S r (k + 1)) :
    ∃ a q R, l = a :: (q ++ r :: R) ∧ a ∈ S.erase r ∧ ∃ i ∈ range (k + 1),
      q ∈ arvores (S.erase r) a i ∧ R ∈ arvores (S \ vert a q) r (k - i) := by
  obtain ⟨⟨hlen, hS⟩, hfim, hpar, hV⟩ := mem_arvores.mp hl
  have hm : 2 * #(vert r l) = l.length + 2 := by rw [hV, hlen]; ring
  have hne : l ≠ [] := by
    intro h
    rw [h] at hlen
    simp at hlen
  have hr : r ∈ l := hfim ▸ fim_mem hne
  obtain ⟨u, R, rfl, hu⟩ := primeira_ocorrencia hr
  rcases u with _ | ⟨a, u⟩
  · exfalso
    exact maximo_nao_laco hpar hm (e := s(r, r)) (by simp) (Sym2.mk_isDiag_iff.mpr rfl)
  have har : a ≠ r := fun h => hu (h ▸ List.mem_cons_self)
  have hru : r ∉ vert a u := by
    rw [mem_vert]
    rintro (h | h)
    · exact har h.symm
    · exact hu (List.mem_cons_of_mem _ h)
  -- `fim a u = a`
  have hb : fim a u = a := by
    by_contra hb
    obtain ⟨b, hbd⟩ : ∃ b, fim a u = b := ⟨_, rfl⟩
    rw [hbd] at hb
    have hbv : b ∈ vert a u := hbd ▸ fim_mem_vert a u
    have hrb : r ≠ b := fun h => hru (h ▸ hbv)
    have hL : arestas r ((a :: u) ++ r :: R)
        = s(r, a) :: (arestas a u ++ s(b, r) :: arestas r R) := by
      rw [arestas_append, arestas_cons, arestas_cons, fim_cons, hbd]
      rfl
    have he₀ : s(b, r) ∈ arestas r ((a :: u) ++ r :: R) := by
      rw [hL]
      simp
    have hc := maximo_conta_dois hpar hm he₀
    have hne1 : s(r, a) ≠ s(b, r) := by
      intro h
      rw [Sym2.eq_iff] at h
      rcases h with ⟨h1, _⟩ | ⟨_, h2⟩
      · exact hrb h1
      · exact hb h2.symm
    have hnu : s(b, r) ∉ arestas a u :=
      fun h => hru (mem_vert_of_mem_arestas h (Sym2.mem_mk_right b r))
    have hcR : (arestas r R).count s(b, r) = 1 := by
      rw [hL, List.count_cons_of_ne hne1, List.count_append, List.count_cons_self,
        List.count_eq_zero_of_not_mem hnu] at hc
      omega
    have hmemR : s(b, r) ∈ arestas r R := List.count_pos_iff.mp (by omega)
    obtain ⟨p, z, q, rfl, hez, hnp⟩ := separa_aresta hmemR
    have hAR : arestas r (p ++ z :: q) = arestas r p ++ s(b, r) :: arestas z q := by
      rw [arestas_append, arestas_cons, ← hez]
    have hnq : s(b, r) ∉ arestas z q := by
      intro h
      rw [hAR, List.count_append, List.count_cons_self, List.count_eq_zero_of_not_mem hnp] at hcR
      have := List.count_pos_iff.mpr h
      omega
    have hz : z = b ∨ z = r := by
      have : z ∈ s(b, r) := hez ▸ Sym2.mem_mk_right _ _
      exact Sym2.mem_iff.mp this
    apply sem_aresta_sobrando hpar hm he₀ (F := arestasNL r (a :: u) ∪ arestasNL r p ∪ arestasNL z q)
    · intro e he
      rw [mem_erase, List.mem_toFinset, hL, hAR]
      simp only [mem_union] at he
      rcases he with (he | he) | he
      · have h1 := mem_arestas_of_mem_arestasNL he
        rw [arestas_cons, List.mem_cons] at h1
        rcases h1 with rfl | h1
        · exact ⟨hne1, by simp⟩
        · exact ⟨fun h => hnu (h ▸ h1), by simp [h1]⟩
      · have h1 := mem_arestas_of_mem_arestasNL he
        exact ⟨fun h => hnp (h ▸ h1), by simp [h1]⟩
      · have h1 := mem_arestas_of_mem_arestasNL he
        exact ⟨fun h => hnq (h ▸ h1), by simp [h1]⟩
    · calc #(vert r ((a :: u) ++ r :: (p ++ z :: q)))
          ≤ #(vert r (a :: u) ∪ vert r p ∪ vert z q) := by
            apply card_le_card
            intro v hv
            simp only [mem_vert, List.mem_append, List.mem_cons, mem_union] at hv ⊢
            tauto
        _ ≤ _ := by
            apply cota_tres (mem_vert_self r _)
            rcases hz with rfl | rfl
            · exact mem_union_left _ (by rw [vert_cons]; exact mem_insert_of_mem hbv)
            · exact mem_union_left _ (mem_vert_self _ _)
  -- `Disjoint (vert a u) (vert r R)`
  have hL : arestas r ((a :: u) ++ r :: R) = s(r, a) :: (arestas a u ++ s(r, a) :: arestas r R) := by
    rw [arestas_append, arestas_cons, arestas_cons, fim_cons, hb, Sym2.eq_swap]
    rfl
  have he₀ : s(r, a) ∈ arestas r ((a :: u) ++ r :: R) := by
    rw [hL]
    simp
  have hc := maximo_conta_dois hpar hm he₀
  have hnu : s(r, a) ∉ arestas a u :=
    fun h => hru (mem_vert_of_mem_arestas h (Sym2.mem_mk_left r a))
  have hnR : s(r, a) ∉ arestas r R := by
    intro h
    rw [hL, List.count_cons_self, List.count_append, List.count_cons_self,
      List.count_eq_zero_of_not_mem hnu] at hc
    have := List.count_pos_iff.mpr h
    omega
  have hfR : fim r R = r := by
    rw [fim_append, fim_cons] at hfim
    exact hfim
  have hdisj : Disjoint (vert a u) (vert r R) := by
    rw [disjoint_left]
    intro v hv1 hv2
    obtain ⟨p, q, rfl, hpv⟩ := separa_vertice hv2
    have hAR : arestas r (p ++ q) = arestas r p ++ arestas v q := by rw [arestas_append, hpv]
    have hfq : fim v q = r := by
      rw [fim_append, hpv] at hfR
      exact hfR
    apply sem_aresta_sobrando hpar hm he₀ (F := arestasNL a u ∪ arestasNL v q ∪ arestasNL r p)
    · intro e he
      rw [mem_erase, List.mem_toFinset, hL, hAR]
      simp only [mem_union] at he
      rcases he with (he | he) | he
      · have h1 := mem_arestas_of_mem_arestasNL he
        exact ⟨fun h => hnu (h ▸ h1), by simp [h1]⟩
      · have h1 := mem_arestas_of_mem_arestasNL he
        refine ⟨fun h => hnR ?_, by simp [h1]⟩
        rw [hAR]
        exact List.mem_append_right _ (h ▸ h1)
      · have h1 := mem_arestas_of_mem_arestasNL he
        refine ⟨fun h => hnR ?_, by simp [h1]⟩
        rw [hAR]
        exact List.mem_append_left _ (h ▸ h1)
    · calc #(vert r ((a :: u) ++ r :: (p ++ q))) ≤ #(vert a u ∪ vert v q ∪ vert r p) := by
            apply card_le_card
            intro w hw
            simp only [mem_vert, List.mem_append, List.mem_cons, mem_union] at hw ⊢
            tauto
        _ ≤ _ := cota_tres hv1 (mem_union_right _ (hfq ▸ fim_mem_vert v q))
  -- `u ∈ arvores (S.erase r) a i`, `R ∈ arvores (S \ vert a u) r (k - i)`
  have hparu : ParL (arestas a u) := by
    intro e he
    have hv := Sym2.out_fst_mem e
    have h1 : s(r, a) ≠ e := fun h => hnu (h ▸ he)
    have h2 : e ∉ arestas r R := fun h =>
      disjoint_left.mp hdisj (mem_vert_of_mem_arestas he hv) (mem_vert_of_mem_arestas h hv)
    have := hpar e (by rw [hL]; simp [he])
    rwa [hL, List.count_cons_of_ne h1, List.count_append, List.count_cons_of_ne h1,
      List.count_eq_zero_of_not_mem h2, add_zero] at this
  have hparR : ParL (arestas r R) := by
    intro e he
    have hv := Sym2.out_fst_mem e
    have h1 : s(r, a) ≠ e := fun h => hnR (h ▸ he)
    have h2 : e ∉ arestas a u := fun h =>
      disjoint_left.mp hdisj (mem_vert_of_mem_arestas h hv) (mem_vert_of_mem_arestas he hv)
    have := hpar e (by rw [hL]; simp [he])
    rwa [hL, List.count_cons_of_ne h1, List.count_append, List.count_cons_of_ne h1,
      List.count_eq_zero_of_not_mem h2, zero_add] at this
  obtain ⟨i, hi⟩ := even_length hparu
  obtain ⟨j, hj⟩ := even_length hparR
  rw [length_arestas] at hi hj
  have hlen' : u.length + R.length + 2 = 2 * (k + 1) := by
    simp only [List.length_append, List.length_cons] at hlen
    omega
  have hij : i + j = k := by omega
  have hVu := cota_par hparu
  have hVR := cota_par hparR
  have hunion : vert r ((a :: u) ++ r :: R) = vert a u ∪ vert r R := by
    ext w
    simp only [mem_vert, List.mem_append, List.mem_cons, mem_union]
    tauto
  rw [hunion, card_union_of_disjoint hdisj] at hV
  have hcu : #(vert a u) = i + 1 := by omega
  have hcR : #(vert r R) = j + 1 := by omega
  refine ⟨a, u, R, rfl, mem_erase.mpr ⟨har, hS a (by simp)⟩, i, mem_range.mpr (by omega), ?_, ?_⟩
  · refine mem_arvores.mpr ⟨⟨by omega, fun y hy => mem_erase.mpr ⟨?_, hS y (by simp [hy])⟩⟩,
      hb, hparu, hcu⟩
    rintro rfl
    exact hu (List.mem_cons_of_mem _ hy)
  · refine mem_arvores.mpr ⟨⟨by omega, fun y hy => mem_sdiff.mpr ⟨hS y (by simp [hy]), ?_⟩⟩,
      hfR, hparR, by rw [hcR]; omega⟩
    exact fun h => disjoint_left.mp hdisj h (mem_vert.mpr (Or.inr hy))

/-- A colagem inversa: dois passeios de árvore disjuntos, ligados por `r — a`, formam um. -/
theorem cola {S : Finset α} {r a : α} {k i : ℕ} {q R : List α} (hr : r ∈ S) (ha : a ∈ S.erase r)
    (hi : i ∈ range (k + 1)) (hq : q ∈ arvores (S.erase r) a i)
    (hR : R ∈ arvores (S \ vert a q) r (k - i)) : a :: (q ++ r :: R) ∈ arvores S r (k + 1) := by
  obtain ⟨⟨hql, hqS⟩, hqf, hqp, hqV⟩ := mem_arvores.mp hq
  obtain ⟨⟨hRl, hRS⟩, hRf, hRp, hRV⟩ := mem_arvores.mp hR
  have hik := mem_range.mp hi
  have har := mem_erase.mp ha
  have hL : arestas r (a :: (q ++ r :: R)) = s(r, a) :: (arestas a q ++ s(r, a) :: arestas r R) := by
    rw [arestas_cons, arestas_append, arestas_cons, hqf, Sym2.eq_swap]
  have hrq : r ∉ vert a q := by
    intro h
    rcases mem_vert.mp h with h | h
    · exact har.1 h.symm
    · exact (mem_erase.mp (hqS r h)).1 rfl
  have hdisj : Disjoint (vert a q) (vert r R) := by
    rw [disjoint_right]
    intro v hv
    rcases mem_vert.mp hv with rfl | hv
    · exact hrq
    · exact (mem_sdiff.mp (hRS v hv)).2
  refine mem_arvores.mpr ⟨⟨?_, ?_⟩, ?_, ?_, ?_⟩
  · simp only [List.length_cons, List.length_append]
    omega
  · intro y hy
    simp only [List.mem_cons, List.mem_append] at hy
    rcases hy with rfl | hy | rfl | hy
    · exact har.2
    · exact (mem_erase.mp (hqS y hy)).2
    · exact hr
    · exact (mem_sdiff.mp (hRS y hy)).1
  · rw [fim_cons, fim_append, hqf, fim_cons, hRf]
  · apply parL_of_even_count
    intro e
    rw [hL]
    by_cases he : s(r, a) = e
    · subst he
      rw [List.count_cons_self, List.count_append, List.count_cons_self]
      obtain ⟨x, hx⟩ := hqp.even_count s(r, a)
      obtain ⟨y, hy⟩ := hRp.even_count s(r, a)
      exact ⟨x + y + 1, by omega⟩
    · rw [List.count_cons_of_ne he, List.count_append, List.count_cons_of_ne he]
      exact (hqp.even_count e).add (hRp.even_count e)
  · have hunion : vert r (a :: (q ++ r :: R)) = vert a q ∪ vert r R := by
      ext w
      simp only [mem_vert, List.mem_append, List.mem_cons, mem_union]
      tauto
    rw [hunion, card_union_of_disjoint hdisj, hqV, hRV]
    omega

theorem desc_add (a i j : ℕ) :
    a.descFactorial (i + j) = a.descFactorial i * (a - i).descFactorial j := by
  induction j with
  | zero => simp
  | succ j ih =>
    rw [← add_assoc, Nat.descFactorial_succ, ih, Nat.descFactorial_succ, Nat.sub_sub]
    ring

theorem desc_succ' (n k : ℕ) : n.descFactorial (k + 1) = n * (n - 1).descFactorial k := by
  rw [add_comm, desc_add, Nat.descFactorial_one]

/-- ★★★★ OS PASSEIOS DE ÁRVORE SÃO CONTADOS PELOS NÚMEROS DE CATALAN:
    `#árvores(S, r, k) = C_k · (|S| − 1)(|S| − 2)⋯(|S| − k)`, para `r ∈ S`. -/
theorem card_arvores (k : ℕ) : ∀ (S : Finset α) (r : α), r ∈ S →
    #(arvores S r k) = catalan k * (#S - 1).descFactorial k := by
  induction k using Nat.strong_induction_on with
  | _ k ih =>
  intro S r hr
  rcases k with _ | k
  · have h0 : arvores S r 0 = {[]} := by
      ext l
      rw [mem_arvores, mem_singleton]
      constructor
      · rintro ⟨⟨h, _⟩, _⟩
        exact List.length_eq_zero_iff.mp h
      · rintro rfl
        exact ⟨⟨rfl, by simp⟩, rfl, by simp [ParL], by simp [vert]⟩
    rw [h0, card_singleton, catalan_zero, Nat.descFactorial_zero]
  · let D := (S.erase r).sigma fun a => (range (k + 1)).sigma fun i =>
      (arvores (S.erase r) a i).sigma fun q => arvores (S \ vert a q) r (k - i)
    have hrq : ∀ {a : α} {i : ℕ} {q : List α}, q ∈ arvores (S.erase r) a i → r ∉ q := by
      intro a i q hq hh
      exact (mem_erase.mp ((mem_arvores.mp hq).1.2 r hh)).1 rfl
    have hD : #D = #(arvores S r (k + 1)) := by
      refine card_nbij (fun x => x.1 :: (x.2.2.1 ++ r :: x.2.2.2)) ?_ ?_ ?_
      · rintro ⟨a, i, q, R⟩ hx
        simp only [D, mem_coe, mem_sigma] at hx
        exact cola hr hx.1 hx.2.1 hx.2.2.1 hx.2.2.2
      · rintro ⟨a, i, q, R⟩ hx ⟨a', i', q', R'⟩ hx' h
        simp only [D, mem_coe, mem_sigma] at hx hx'
        simp only [List.cons.injEq] at h
        obtain ⟨rfl, h⟩ := h
        obtain ⟨rfl, rfl⟩ := separa_unica (hrq hx.2.2.1) (hrq hx'.2.2.1) h
        have h1 := (mem_arvores.mp hx.2.2.1).1.1
        have h2 := (mem_arvores.mp hx'.2.2.1).1.1
        have : i = i' := by omega
        subst this
        rfl
      · intro l hl
        obtain ⟨a, q, R, rfl, ha, i, hi, hq, hR⟩ := decompoe hl
        exact ⟨⟨a, i, q, R⟩, by simp only [D, mem_coe, mem_sigma]; exact ⟨ha, hi, hq, hR⟩, rfl⟩
    rw [← hD]
    simp only [D, card_sigma]
    have hinner : ∀ a ∈ S.erase r, ∀ i ∈ range (k + 1), ∀ q ∈ arvores (S.erase r) a i,
        #(arvores (S \ vert a q) r (k - i))
          = catalan (k - i) * (#S - 1 - 1 - i).descFactorial (k - i) := by
      intro a ha i hi q hq
      obtain ⟨⟨_, hqS⟩, _, _, hqV⟩ := mem_arvores.mp hq
      have hsub : vert a q ⊆ S := by
        intro v hv
        rcases mem_vert.mp hv with rfl | hv
        · exact (mem_erase.mp ha).2
        · exact (mem_erase.mp (hqS v hv)).2
      have hrv : r ∉ vert a q := by
        intro h
        rcases mem_vert.mp h with h | h
        · exact (mem_erase.mp ha).1 h.symm
        · exact hrq hq h
      rw [ih (k - i) (by have := mem_range.mp hi; omega) (S \ vert a q) r
        (mem_sdiff.mpr ⟨hr, hrv⟩), card_sdiff_of_subset hsub, hqV]
      congr 2
      omega
    have hmid : ∀ a ∈ S.erase r, ∀ i ∈ range (k + 1),
        #(arvores (S.erase r) a i) = catalan i * (#S - 1 - 1).descFactorial i := by
      intro a ha i hi
      rw [ih i (by have := mem_range.mp hi; omega) (S.erase r) a ha, card_erase_of_mem hr]
    rw [sum_congr rfl fun a ha => sum_congr rfl fun i hi =>
      (sum_congr rfl fun q hq => hinner a ha i hi q hq).trans (by rw [sum_const, smul_eq_mul, hmid a ha i hi])]
    rw [sum_const, card_erase_of_mem hr, smul_eq_mul]
    have hcat : catalan (k + 1) = ∑ i ∈ range (k + 1), catalan i * catalan (k - i) :=
      (catalan_succ k).trans (Fin.sum_univ_eq_sum_range (fun i => catalan i * catalan (k - i)) _)
    rw [hcat, desc_succ', sum_mul, mul_sum]
    apply sum_congr rfl
    intro i hi
    have h := desc_add (#S - 1 - 1) i (k - i)
    rw [show i + (k - i) = k by have := mem_range.mp hi; omega] at h
    rw [h]
    ring

/-- Somando sobre as raízes: `∑_r #árvores(α, r, k) = C_k · N(N − 1)⋯(N − k)`, com `N = |α|`. -/
theorem card_arvores_total [Fintype α] (k : ℕ) :
    ∑ r : α, #(arvores univ r k) = catalan k * (Fintype.card α).descFactorial (k + 1) := by
  rw [sum_congr rfl fun r _ => card_arvores k univ r (mem_univ r), sum_const, card_univ,
    smul_eq_mul, desc_succ']
  ring

/-! ## Poucos vértices: a cota do resto, polinomial em `|S|` de grau `t` -/

/-- ★★ Listas de comprimento `n` com entradas em `S` e no máximo `t` valores distintos:
    no máximo `(t + 1)ⁿ (|S| + 1)ᵗ` delas. -/
theorem card_poucos (S : Finset α) (n : ℕ) : ∀ t : ℕ,
    #((listas S n).filter fun l => #l.toFinset ≤ t) ≤ (t + 1) ^ n * (#S + 1) ^ t := by
  induction n with
  | zero =>
    intro t
    calc _ ≤ #(listas S 0) := card_filter_le _ _
      _ = 1 := by simp [listas]
      _ ≤ _ := by
          rw [pow_zero, one_mul]
          exact Nat.one_le_pow _ _ (Nat.succ_pos _)
  | succ n ih =>
    intro t
    have h1 : (listas S (n + 1)).filter (fun l => #l.toFinset ≤ t)
        ⊆ ((S ×ˢ listas S n).filter (fun p => #(insert p.1 p.2.toFinset) ≤ t)).image
          (fun p => p.1 :: p.2) := by
      intro l hl
      rw [mem_filter, listas, mem_image] at hl
      obtain ⟨⟨⟨a, l'⟩, hp, rfl⟩, hc⟩ := hl
      exact mem_image.mpr ⟨(a, l'), mem_filter.mpr ⟨hp, by simpa using hc⟩, rfl⟩
    refine (card_le_card h1).trans (card_image_le.trans ?_)
    rw [card_filter, sum_product, sum_comm]
    have hb : ∀ l ∈ listas S n, (∑ a ∈ S, if #(insert a l.toFinset) ≤ t then 1 else 0)
        ≤ (if #l.toFinset ≤ t then t else 0) + (if #l.toFinset + 1 ≤ t then #S else 0) := by
      intro l _
      rw [← card_filter]
      calc #(S.filter fun a => #(insert a l.toFinset) ≤ t)
          ≤ #((if #l.toFinset ≤ t then l.toFinset else ∅) ∪
              (if #l.toFinset + 1 ≤ t then S else ∅)) := by
            apply card_le_card
            intro a ha
            rw [mem_filter] at ha
            rw [mem_union]
            by_cases hal : a ∈ l.toFinset
            · left
              rw [insert_eq_of_mem hal] at ha
              rw [if_pos ha.2]
              exact hal
            · right
              rw [card_insert_of_notMem hal] at ha
              rw [if_pos ha.2]
              exact ha.1
        _ ≤ #(if #l.toFinset ≤ t then l.toFinset else ∅) +
              #(if #l.toFinset + 1 ≤ t then S else ∅) := card_union_le _ _
        _ ≤ _ := by
            apply add_le_add
            · split_ifs with h
              · exact h
              · simp
            · split_ifs <;> simp
    refine (sum_le_sum hb).trans ?_
    rw [sum_add_distrib, ← sum_filter, ← sum_filter, sum_const, sum_const, smul_eq_mul,
      smul_eq_mul]
    rcases t with _ | t
    · have h0 : (listas S n).filter (fun l => #l.toFinset + 1 ≤ 0) = ∅ := by
        ext l
        simp
      rw [h0, card_empty, mul_zero, zero_mul, add_zero]
      exact Nat.zero_le _
    · have e : (listas S n).filter (fun l => #l.toFinset + 1 ≤ t + 1)
          = (listas S n).filter (fun l => #l.toFinset ≤ t) := by
        ext l
        simp only [mem_filter]
        exact and_congr_right fun _ => by omega
      rw [e]
      have hA := ih (t + 1)
      have hB := ih t
      have hp : (t + 1) ^ n ≤ (t + 1 + 1) ^ n := Nat.pow_le_pow_left (by omega) n
      have hq : (#S + 1) ^ t * #S ≤ (#S + 1) ^ (t + 1) := by
        rw [pow_succ]
        exact Nat.mul_le_mul_left _ (by omega)
      calc #((listas S n).filter fun l => #l.toFinset ≤ t + 1) * (t + 1) +
            #((listas S n).filter fun l => #l.toFinset ≤ t) * #S
          ≤ (t + 1 + 1) ^ n * (#S + 1) ^ (t + 1) * (t + 1) +
            (t + 1) ^ n * (#S + 1) ^ t * #S := by gcongr
        _ ≤ (t + 1 + 1) ^ n * (#S + 1) ^ (t + 1) * (t + 1) +
            (t + 1 + 1) ^ n * (#S + 1) ^ (t + 1) := by
            have h3 : (t + 1) ^ n * (#S + 1) ^ t * #S ≤ (t + 1 + 1) ^ n * (#S + 1) ^ (t + 1) :=
              calc (t + 1) ^ n * (#S + 1) ^ t * #S = (t + 1) ^ n * ((#S + 1) ^ t * #S) := by ring
                _ ≤ (t + 1 + 1) ^ n * (#S + 1) ^ (t + 1) := Nat.mul_le_mul hp hq
            exact Nat.add_le_add_left h3 _
        _ = (t + 1 + 1) ^ (n + 1) * (#S + 1) ^ (t + 1) := by ring

omit [DecidableEq α] in
theorem card_filtro_produto {β : Type*} (s : Finset β) (L : Finset (List α))
    (p : β × List α → Prop) [DecidablePred p] :
    #((s ×ˢ L).filter p) = ∑ r ∈ s, #(L.filter fun l => p (r, l)) := by
  rw [card_filter, sum_product]
  exact sum_congr rfl fun r _ => (card_filter _ _).symm

/-! ## Concatenação par sem as duas partes pares: as listas partilham uma aresta -/

theorem partilha_aresta {L₁ L₂ : List (Sym2 α)} (hp : ParL (L₁ ++ L₂))
    (hn : ¬ (ParL L₁ ∧ ParL L₂)) : ∃ e ∈ L₁, e ∈ L₂ := by
  by_contra h
  push Not at h
  apply hn
  constructor
  · intro e he
    have := hp e (List.mem_append_left _ he)
    rwa [List.count_append, List.count_eq_zero_of_not_mem (h e he), add_zero] at this
  · intro e he
    have h' : e ∉ L₁ := fun h1 => h e h1 he
    have := hp e (List.mem_append_right _ he)
    rwa [List.count_append, List.count_eq_zero_of_not_mem h', zero_add] at this

/-- ★★★ Dois passeios, o segundo fechado, cuja concatenação de arestas é par sem que as duas partes
    o sejam, visitam juntos no máximo `(m₁ + m₂)/2 + 1` vértices. -/
theorem cota_covariancia {r₁ r₂ : α} {l₁ l₂ : List α} (hf₂ : fim r₂ l₂ = r₂)
    (hp : ParL (arestas r₁ l₁ ++ arestas r₂ l₂))
    (hn : ¬ (ParL (arestas r₁ l₁) ∧ ParL (arestas r₂ l₂))) :
    2 * #(vert r₁ l₁ ∪ vert r₂ l₂) ≤ l₁.length + l₂.length + 2 := by
  obtain ⟨e, he₁, he₂⟩ := partilha_aresta hp hn
  have hv := Sym2.out_fst_mem e
  have hv₁ := mem_vert_of_mem_arestas he₁ hv
  have hv₂ := mem_vert_of_mem_arestas he₂ hv
  obtain ⟨p, q, rfl, hpv⟩ := separa_vertice hv₂
  have hfq : fim e.out.1 q = r₂ := by
    rw [fim_append, hpv] at hf₂
    exact hf₂
  have hA : arestas r₂ (p ++ q) = arestas r₂ p ++ arestas e.out.1 q := by
    rw [arestas_append, hpv]
  have h3 := cota_tres (x₁ := r₁) (l₁ := l₁) (x₂ := e.out.1) (l₂ := q) (x₃ := r₂) (l₃ := p) hv₁
    (mem_union_right _ (hfq ▸ fim_mem_vert _ q))
  have hsub : vert r₁ l₁ ∪ vert r₂ (p ++ q) ⊆ vert r₁ l₁ ∪ vert e.out.1 q ∪ vert r₂ p := by
    rw [vert_append, hpv]
    intro w hw
    simp only [mem_union] at hw ⊢
    tauto
  have hE : arestasNL r₁ l₁ ∪ arestasNL e.out.1 q ∪ arestasNL r₂ p
      ⊆ (arestas r₁ l₁ ++ arestas r₂ (p ++ q)).toFinset := by
    intro f hf
    rw [List.mem_toFinset, hA]
    simp only [mem_union] at hf
    rcases hf with (hf | hf) | hf
    · have := mem_arestas_of_mem_arestasNL hf
      simp [this]
    · have := mem_arestas_of_mem_arestasNL hf
      simp [this]
    · have := mem_arestas_of_mem_arestasNL hf
      simp [this]
  have hD := dois_card_le_length hp
  rw [List.length_append, length_arestas, length_arestas] at hD
  have h4 := card_le_card hsub
  have h5 := card_le_card hE
  omega

/-! ## Os passeios fechados de `α` -/

section Fechados

variable [Fintype α]

/-- Os passeios fechados de comprimento `m`: raiz `r` e lista `l` com `fim r l = r`. -/
def fechados (m : ℕ) : Finset (α × List α) :=
  (univ ×ˢ listas univ m).filter fun w => fim w.1 w.2 = w.1

theorem mem_fechados {m : ℕ} {w : α × List α} :
    w ∈ fechados m ↔ w.2.length = m ∧ fim w.1 w.2 = w.1 := by
  simp [fechados, mem_listas]

theorem card_poucos_passeios (m t : ℕ) :
    #((univ ×ˢ listas (univ : Finset α) m).filter fun w => #(vert w.1 w.2) ≤ t)
      ≤ (t + 1) ^ (m + 1) * (Fintype.card α + 1) ^ t := by
  have h := card_poucos (univ : Finset α) (m + 1) t
  rw [card_univ] at h
  refine le_trans (card_le_card_of_injOn (fun w => w.1 :: w.2) ?_ ?_) h
  · intro w hw
    simp only [coe_filter, Set.mem_setOf_eq, mem_product, mem_univ, true_and] at hw
    simp only [coe_filter, Set.mem_setOf_eq]
    refine ⟨?_, ?_⟩
    · rw [listas, mem_image]
      exact ⟨w, mem_product.mpr ⟨mem_univ _, hw.1⟩, rfl⟩
    · simpa [vert] using hw.2
  · intro w _ w' _ h
    simp only [List.cons.injEq] at h
    exact Prod.ext h.1 h.2

/-- O número de passeios fechados pares de comprimento `m` (é `E tr(Xᵐ)`, `AMatrizDeSinais.esp_traco`, para `X` simétrica de sinais ±1 independentes e
    uniformes, diagonal inclusive, sem normalização). -/
def numPares (m : ℕ) : ℕ := #((fechados (α := α) m).filter fun w => ParL (arestas w.1 w.2))

/-- ★★★ Os momentos ímpares: não há passeio fechado par de comprimento ímpar. -/
theorem numPares_impar (k : ℕ) : numPares (α := α) (2 * k + 1) = 0 := by
  rw [numPares, card_eq_zero, filter_eq_empty_iff]
  intro w hw hp
  obtain ⟨r, hr⟩ := even_length hp
  rw [length_arestas, (mem_fechados.mp hw).1] at hr
  omega

theorem desc_le_pow_cota (N : ℕ) : ∀ k : ℕ,
    N ^ (k + 1) ≤ N.descFactorial (k + 1) + (k + 1) ^ 2 * N ^ k := by
  intro k
  induction k with
  | zero => simp
  | succ k ih =>
    have h1 : N * N.descFactorial (k + 1) ≤ N.descFactorial (k + 1 + 1) + (k + 1) * N ^ (k + 1) := by
      rw [Nat.descFactorial_succ N (k + 1)]
      have h2 : N.descFactorial (k + 1) ≤ N ^ (k + 1) := Nat.descFactorial_le_pow N (k + 1)
      have h3 : N ≤ (N - (k + 1)) + (k + 1) := by omega
      calc N * N.descFactorial (k + 1) ≤ ((N - (k + 1)) + (k + 1)) * N.descFactorial (k + 1) :=
            Nat.mul_le_mul_right _ h3
        _ = (N - (k + 1)) * N.descFactorial (k + 1) + (k + 1) * N.descFactorial (k + 1) := by ring
        _ ≤ (N - (k + 1)) * N.descFactorial (k + 1) + (k + 1) * N ^ (k + 1) := by gcongr
    calc N ^ (k + 1 + 1) = N * N ^ (k + 1) := by ring
      _ ≤ N * (N.descFactorial (k + 1) + (k + 1) ^ 2 * N ^ k) := Nat.mul_le_mul_left _ ih
      _ = N * N.descFactorial (k + 1) + (k + 1) ^ 2 * N ^ (k + 1) := by ring
      _ ≤ N.descFactorial (k + 1 + 1) + (k + 1) * N ^ (k + 1) + (k + 1) ^ 2 * N ^ (k + 1) := by
          gcongr
      _ ≤ N.descFactorial (k + 1 + 1) + (k + 1 + 1) ^ 2 * N ^ (k + 1) := by
          have : (k + 1) * N ^ (k + 1) + (k + 1) ^ 2 * N ^ (k + 1) ≤ (k + 1 + 1) ^ 2 * N ^ (k + 1) := by
            rw [← add_mul]
            exact Nat.mul_le_mul_right _ (by nlinarith)
          omega

/-- ★★★★ OS MOMENTOS PARES: o número de passeios fechados pares de comprimento `2k` em `N`
    vértices fica entre `C_k · N(N−1)⋯(N−k)` e esse número mais `(k+1)^{2k+1} (N+1)ᵏ`. -/
theorem numPares_par (k : ℕ) :
    catalan k * (Fintype.card α).descFactorial (k + 1) ≤ numPares (α := α) (2 * k) ∧
    numPares (α := α) (2 * k) ≤ catalan k * (Fintype.card α).descFactorial (k + 1)
      + (k + 1) ^ (2 * k + 1) * (Fintype.card α + 1) ^ k := by
  have hq : #(((fechados (α := α) (2 * k)).filter fun w => ParL (arestas w.1 w.2)).filter
      fun w => #(vert w.1 w.2) = k + 1) = ∑ r : α, #(arvores univ r k) := by
    rw [filter_filter, fechados, filter_filter, card_filtro_produto]
    exact sum_congr rfl fun r _ => congrArg card (filter_congr fun l _ => Iff.rfl)
  have hr : #(((fechados (α := α) (2 * k)).filter fun w => ParL (arestas w.1 w.2)).filter
      fun w => ¬ #(vert w.1 w.2) = k + 1) ≤ (k + 1) ^ (2 * k + 1) * (Fintype.card α + 1) ^ k := by
    refine le_trans (card_le_card ?_) (card_poucos_passeios (2 * k) k)
    intro w hw
    simp only [fechados, mem_filter] at hw ⊢
    refine ⟨hw.1.1.1, ?_⟩
    have := cota_par hw.1.2
    rw [(mem_listas.mp (mem_product.mp hw.1.1.1).2).1] at this
    omega
  have htot := card_filter_add_card_filter_not
    (s := (fechados (α := α) (2 * k)).filter fun w => ParL (arestas w.1 w.2))
    (fun w => #(vert w.1 w.2) = k + 1)
  rw [hq, card_arvores_total] at htot
  unfold numPares
  constructor <;> omega

/-- ★★★ Os pares `(w₁, w₂)` de passeios fechados de comprimento `m` cuja concatenação de arestas é
    par sem que as duas partes o sejam são no máximo `(m+2)^{2m+2} (N+1)^{m+1}`, com `N = |α|`. -/
theorem card_pares_ligados (m : ℕ) :
    #(((fechados (α := α) m) ×ˢ (fechados (α := α) m)).filter fun w =>
        ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2) ∧
        ¬ (ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2)))
      ≤ (m + 2) ^ (2 * m + 2) * (Fintype.card α + 1) ^ (m + 1) := by
  have h := card_poucos (univ : Finset α) (2 * m + 2) (m + 1)
  rw [card_univ] at h
  refine le_trans (card_le_card_of_injOn (fun w => (w.1.1 :: w.1.2) ++ (w.2.1 :: w.2.2)) ?_ ?_) h
  · intro w hw
    simp only [coe_filter, Set.mem_setOf_eq, mem_product, mem_fechados] at hw
    obtain ⟨⟨⟨h1, _⟩, ⟨h2, hf2⟩⟩, hp, hn⟩ := hw
    simp only [coe_filter, Set.mem_setOf_eq, mem_listas]
    refine ⟨⟨by simp [h1, h2]; ring, fun y _ => mem_univ y⟩, ?_⟩
    have := cota_covariancia hf2 hp hn
    rw [h1, h2] at this
    have e : ((w.1.1 :: w.1.2) ++ (w.2.1 :: w.2.2)).toFinset
        = vert w.1.1 w.1.2 ∪ vert w.2.1 w.2.2 := by
      ext v
      simp only [List.toFinset_append, List.toFinset_cons, vert, mem_union, mem_insert,
        List.mem_toFinset]
    rw [e]
    omega
  · intro w hw w' hw' h
    simp only [coe_filter, Set.mem_setOf_eq, mem_product, mem_fechados] at hw hw'
    have hlen : (w.1.1 :: w.1.2).length = (w'.1.1 :: w'.1.2).length := by
      simp [hw.1.1.1, hw'.1.1.1]
    obtain ⟨h1, h2⟩ := List.append_inj h hlen
    simp only [List.cons.injEq] at h1 h2
    exact Prod.ext (Prod.ext h1.1 h1.2) (Prod.ext h2.1 h2.2)

end Fechados

end TGLExt.OsPasseiosDeWigner
