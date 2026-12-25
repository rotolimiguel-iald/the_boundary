import TGLExt.AEliminacaoSemSimplificar

set_option autoImplicit false

/-!
# A eliminação canônica ainda guarda 2ᵏ nomes nas igualdades xᵢ ↔ yᵢ

Parede sobre a versão canônica do decisor do Kimi (`TGLExt.ODAGDaEliminacao`): depois da
crítica de `AEliminacaoSemSimplificar`, a eliminação passou a simplificar constantes e ramos
iguais (`eCanon`, `ouCanon`, `canon`, `eliminaListaCanonica`). A cláusula que crescia 2ⁿ
agora sai linear. Aqui se mostra que a simplificação não basta.

A fórmula das igualdades tem 2k letras, x₀ … xₖ₋₁ (as primeiras) e y₀ … yₖ₋₁ (as últimas), e
2k cláusulas de largura 2: (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ). É 2-SAT e satisfazível. Eliminando as
letras x na ordem em que vêm, cada palavra das x deixa o seu resíduo (as yᵢ fixadas) e nenhum
deles é constante nem igual a outro: a simplificação não acha o que dobrar.

* `restringe_comm`, `restringe_elimTodas`: a restrição comuta com a eliminação de outra letra.
* `canon_restringe_canon`: simplificar antes de restringir não muda o resultado simplificado;
  por isso `eliminaListaCanonica is d = canon (eliminaLista is d)` (lista não vazia).
* `residuo_em_canon`: se nenhuma face da eliminação é constante e as duas faces diferem
  (`Boa`), todo resíduo simplificado é subnome do DAG simplificado.
* `boa_igualdades`: nas igualdades, eliminando só letras x, a condição vale.
* ★ `a_eliminacao_canonica_das_igualdades_tem_dois_a_k_nomes`:
  `2 ^ k ≤ (tabela (eliminaListaCanonica (letrasX k) (dagFormula (igualdades k)))).length`.

Leitura: a condição aberta do Kimi, `CotaPolinomialDosEstadosCompactadoCanonico`, pede tabela
polinomial para TODA lista de letras eliminadas. No DAG por termos, a lista das letras x já a
nega, numa fórmula 2-SAT de 2k cláusulas. A mesma contagem para a tabela por IDs (com junção por
suporte e compactação) não está provada aqui. Não é cota inferior para SAT: outra ordem
(x₀, y₀, x₁, y₁, …) resolve as igualdades em tamanho linear; é parede da rota «eliminar na ordem
dada e simplificar». `AFronteira` segue aberta.
-/

namespace TGLExt.AsIgualdadesNaEliminacaoCanonica

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao TGLExt.AEliminacaoSemSimplificar
open IALD.LeitorDaFormula

variable {n : ℕ}

/-! ## 1. A restrição comuta com a restrição e com a eliminação de outra letra -/

theorem restringe_comm (i j : Fin n) (hij : i ≠ j) (b c : Bool) (d : Dag n) :
    restringe i b (restringe j c d) = restringe j c (restringe i b d) := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l =>
      by_cases hj : l.var = j
      · have hi : l.var ≠ i := fun h => hij (h.symm.trans hj)
        subst hj
        by_cases hc : c = l.pos <;> simp [restringe, hc, hi]
      · by_cases hi : l.var = i
        · subst hi
          by_cases hb : b = l.pos <;> simp [restringe, hb, hj]
        · simp [restringe, hi, hj]
  | e a c iha ihc => simp only [restringe, iha, ihc]
  | ou a c iha ihc => simp only [restringe, iha, ihc]

theorem restringe_elimina (i j : Fin n) (hij : i ≠ j) (b : Bool) (d : Dag n) :
    restringe i b (elimina j d) = elimina j (restringe i b d) := by
  simp only [elimina, restringe, restringe_comm i j hij]

/-- Eliminação com a primeira letra da lista por fora. -/
def elimTodas : List (Fin n) → Dag n → Dag n
  | [], d => d
  | i :: is, d => elimina i (elimTodas is d)

theorem elimTodas_append_single (l : List (Fin n)) (i : Fin n) (d : Dag n) :
    elimTodas (l ++ [i]) d = elimTodas l (elimina i d) := by
  induction l with
  | nil => rfl
  | cons a l ih => simp only [List.cons_append, elimTodas, ih]

theorem eliminaLista_eq_elimTodas (is : List (Fin n)) (d : Dag n) :
    eliminaLista is d = elimTodas is.reverse d := by
  induction is generalizing d with
  | nil => rfl
  | cons i is ih => simp only [eliminaLista, List.reverse_cons, elimTodas_append_single, ih]

theorem restringe_elimTodas (i : Fin n) (b : Bool) :
    ∀ (is : List (Fin n)), i ∉ is → ∀ d, restringe i b (elimTodas is d) = elimTodas is (restringe i b d)
  | [], _, _ => rfl
  | j :: is, h, d => by
      have hij : i ≠ j := by
        rintro rfl
        exact h (by simp)
      have h' : i ∉ is := fun e => h (by simp [e])
      simp only [elimTodas]
      rw [restringe_elimina i j hij, restringe_elimTodas i b is h' d]

theorem avalia_elimTodas (is : List (Fin n)) (d : Dag n) (x : Fin n → Bool) :
    avalia x (elimTodas is d) = true ↔ ∃ y, concordaFora is x y ∧ avalia y d = true := by
  have h := avalia_eliminaLista is.reverse d x
  rw [eliminaLista_eq_elimTodas, List.reverse_reverse] at h
  rw [h]
  simp only [concordaFora, List.mem_reverse]

/-! ## 2. Leitura da restrição de muitas letras -/

theorem avalia_restr (ρ : Fin n → Option Bool) (x : Fin n → Bool) (d : Dag n) :
    avalia x (restr ρ d) = avalia (fun v => (ρ v).getD (x v)) d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l =>
      rcases l with ⟨v, p⟩
      cases h : ρ v with
      | none => simp [restr, h, avalia, Literal.vale]
      | some c => cases c <;> cases p <;> simp [restr, h, avalia, Literal.vale]
  | e a c iha ihc => simp only [restr, avalia, iha, ihc]
  | ou a c iha ihc => simp only [restr, avalia, iha, ihc]

theorem restringe_restr (ρ : Fin n → Option Bool) (i : Fin n) (b : Bool) (hi : ρ i = none)
    (d : Dag n) : restringe i b (restr ρ d) = restr (Function.update ρ i (some b)) d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l =>
      by_cases hv : l.var = i
      · subst hv
        by_cases hb : b = l.pos <;> simp [restringe, restr, hi, hb]
      · cases h : ρ l.var with
        | none => simp [restringe, restr, h, hv]
        | some c =>
            by_cases hc : c = l.pos <;> simp [restringe, restr, h, hv, hc]
  | e a c iha ihc => simp only [restringe, restr, iha, ihc]
  | ou a c iha ihc => simp only [restringe, restr, iha, ihc]

/-! ## 3. As constantes e os ramos iguais da simplificação -/

theorem eCanon_falso_l (b : Dag n) : eCanon .falso b = .falso := by cases b <;> rfl
theorem eCanon_falso_r (a : Dag n) : eCanon a .falso = .falso := by cases a <;> rfl
theorem eCanon_verd_l (b : Dag n) : eCanon .verdadeiro b = b := by cases b <;> rfl
theorem eCanon_verd_r (a : Dag n) : eCanon a .verdadeiro = a := by cases a <;> rfl
theorem eCanon_self (a : Dag n) : eCanon a a = a := by cases a <;> simp [eCanon]

theorem eCanon_ne (a b : Dag n) (ha0 : a ≠ .falso) (ha1 : a ≠ .verdadeiro) (hb0 : b ≠ .falso)
    (hb1 : b ≠ .verdadeiro) (hab : a ≠ b) : eCanon a b = .e a b := by
  cases a <;> cases b <;> simp_all [eCanon]

theorem ouCanon_verd_l (b : Dag n) : ouCanon .verdadeiro b = .verdadeiro := by cases b <;> rfl
theorem ouCanon_verd_r (a : Dag n) : ouCanon a .verdadeiro = .verdadeiro := by cases a <;> rfl
theorem ouCanon_falso_l (b : Dag n) : ouCanon .falso b = b := by cases b <;> rfl
theorem ouCanon_falso_r (a : Dag n) : ouCanon a .falso = a := by cases a <;> rfl
theorem ouCanon_self (a : Dag n) : ouCanon a a = a := by cases a <;> simp [ouCanon]

theorem ouCanon_ne (a b : Dag n) (ha0 : a ≠ .falso) (ha1 : a ≠ .verdadeiro) (hb0 : b ≠ .falso)
    (hb1 : b ≠ .verdadeiro) (hab : a ≠ b) : ouCanon a b = .ou a b := by
  cases a <;> cases b <;> simp_all [ouCanon]

theorem canon_restringe_eCanon (i : Fin n) (b : Bool) (A B : Dag n) :
    canon (restringe i b (eCanon A B)) =
      eCanon (canon (restringe i b A)) (canon (restringe i b B)) := by
  by_cases hA0 : A = .falso
  · subst hA0
    simp only [eCanon_falso_l, restringe, canon]
  by_cases hB0 : B = .falso
  · subst hB0
    simp only [eCanon_falso_r, restringe, canon]
  by_cases hA1 : A = .verdadeiro
  · subst hA1
    simp only [eCanon_verd_l, restringe, canon]
  by_cases hB1 : B = .verdadeiro
  · subst hB1
    simp only [eCanon_verd_r, restringe, canon]
  by_cases hAB : A = B
  · subst hAB
    simp only [eCanon_self]
  rw [eCanon_ne A B hA0 hA1 hB0 hB1 hAB]
  rfl

theorem canon_restringe_ouCanon (i : Fin n) (b : Bool) (A B : Dag n) :
    canon (restringe i b (ouCanon A B)) =
      ouCanon (canon (restringe i b A)) (canon (restringe i b B)) := by
  by_cases hA1 : A = .verdadeiro
  · subst hA1
    simp only [ouCanon_verd_l, restringe, canon]
  by_cases hB1 : B = .verdadeiro
  · subst hB1
    simp only [ouCanon_verd_r, restringe, canon]
  by_cases hA0 : A = .falso
  · subst hA0
    simp only [ouCanon_falso_l, restringe, canon]
  by_cases hB0 : B = .falso
  · subst hB0
    simp only [ouCanon_falso_r, restringe, canon]
  by_cases hAB : A = B
  · subst hAB
    simp only [ouCanon_self]
  rw [ouCanon_ne A B hA0 hA1 hB0 hB1 hAB]
  rfl

/-- Simplificar antes de restringir não muda o resultado simplificado. -/
theorem canon_restringe_canon (i : Fin n) (b : Bool) (d : Dag n) :
    canon (restringe i b (canon d)) = canon (restringe i b d) := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l => rfl
  | e a c iha ihc =>
      show canon (restringe i b (eCanon (canon a) (canon c))) =
        eCanon (canon (restringe i b a)) (canon (restringe i b c))
      rw [canon_restringe_eCanon, iha, ihc]
  | ou a c iha ihc =>
      show canon (restringe i b (ouCanon (canon a) (canon c))) =
        ouCanon (canon (restringe i b a)) (canon (restringe i b c))
      rw [canon_restringe_ouCanon, iha, ihc]

theorem eliminaCanon_canon (i : Fin n) (d : Dag n) :
    eliminaCanon i (canon d) = eliminaCanon i d := by
  show ouCanon (canon (restringe i false (canon d))) (canon (restringe i true (canon d))) =
    ouCanon (canon (restringe i false d)) (canon (restringe i true d))
  rw [canon_restringe_canon, canon_restringe_canon]

theorem eliminaListaCanonica_de_canon :
    ∀ (is : List (Fin n)) (d : Dag n), eliminaListaCanonica is (canon d) = canon (eliminaLista is d)
  | [], _ => rfl
  | i :: is, d => by
      show eliminaListaCanonica is (eliminaCanon i (canon d)) = canon (eliminaLista is (elimina i d))
      rw [eliminaCanon_canon]
      exact eliminaListaCanonica_de_canon is (elimina i d)

/-- Com ao menos uma letra, simplificar a cada passo é simplificar no fim. -/
theorem eliminaListaCanonica_cons (i : Fin n) (is : List (Fin n)) (d : Dag n) :
    eliminaListaCanonica (i :: is) d = canon (eliminaLista (i :: is) d) :=
  eliminaListaCanonica_de_canon is (elimina i d)

/-! ## 4. Os resíduos ficam guardados quando nada dobra -/

/-- Leitura não constante. -/
def NC (t : Dag n) : Prop := ∃ x y : Fin n → Bool, avalia x t ≠ avalia y t

theorem NC_canon (t : Dag n) : NC (canon t) ↔ NC t := by
  simp only [NC, avalia_canon]

theorem ouCanon_nc (a b : Dag n) (ha : NC a) (hb : NC b) (hab : ∃ x, avalia x a ≠ avalia x b) :
    ouCanon a b = .ou a b := by
  apply ouCanon_ne
  · rintro rfl
    obtain ⟨x, y, h⟩ := ha
    exact h rfl
  · rintro rfl
    obtain ⟨x, y, h⟩ := ha
    exact h rfl
  · rintro rfl
    obtain ⟨x, y, h⟩ := hb
    exact h rfl
  · rintro rfl
    obtain ⟨x, y, h⟩ := hb
    exact h rfl
  · rintro rfl
    obtain ⟨x, h⟩ := hab
    exact h rfl

/-- Nenhuma face constante e as duas faces diferentes, em toda eliminação da lista. -/
def Boa : List (Fin n) → Dag n → Prop
  | [], _ => True
  | i :: is, d =>
      (NC (elimTodas is (restringe i false d)) ∧ NC (elimTodas is (restringe i true d)) ∧
        ∃ x, avalia x (elimTodas is (restringe i false d)) ≠
          avalia x (elimTodas is (restringe i true d))) ∧
      Boa is (restringe i false d) ∧ Boa is (restringe i true d)

theorem residuo_em_canon :
    ∀ (is : List (Fin n)), is.Nodup → ∀ (d : Dag n), Boa is d → ∀ σ : Fin n → Bool,
      canon (restr (marcaDe is σ) d) ∈ subDags (canon (elimTodas is d))
  | [], _, d, _, σ => by
      have hm : marcaDe ([] : List (Fin n)) σ = fun _ => none := by
        funext j
        simp [marcaDe]
      rw [hm, restr_none]
      exact mem_subDags _
  | i :: is, hnd, d, hb, σ => by
      have hi : i ∉ is := (List.nodup_cons.mp hnd).1
      have hnd' := (List.nodup_cons.mp hnd).2
      obtain ⟨⟨hn0, hn1, hdif⟩, hb0, hb1⟩ := hb
      have hcanon : canon (elimTodas (i :: is) d) =
          .ou (canon (elimTodas is (restringe i false d)))
            (canon (elimTodas is (restringe i true d))) := by
        show ouCanon (canon (restringe i false (elimTodas is d)))
          (canon (restringe i true (elimTodas is d))) = _
        rw [restringe_elimTodas i false is hi, restringe_elimTodas i true is hi]
        apply ouCanon_nc
        · exact (NC_canon _).2 hn0
        · exact (NC_canon _).2 hn1
        · obtain ⟨x, hx⟩ := hdif
          exact ⟨x, by simpa only [avalia_canon] using hx⟩
      have hρ : marcaDe is σ i = none := by simp [marcaDe, hi]
      have hupd : Function.update (marcaDe is σ) i (some (σ i)) = marcaDe (i :: is) σ := by
        funext j
        by_cases hj : j = i
        · subst hj
          simp [marcaDe]
        · simp [marcaDe, hj]
      have hbσ : Boa is (restringe i (σ i) d) := by
        cases σ i
        · exact hb0
        · exact hb1
      have ih := residuo_em_canon is hnd' (restringe i (σ i) d) hbσ σ
      rw [restr_restringe (marcaDe is σ) i (σ i) hρ, hupd] at ih
      have hchild : canon (elimTodas is (restringe i (σ i) d)) ∈
          subDags (canon (elimTodas (i :: is) d)) := by
        rw [hcanon]
        cases σ i
        · exact filho_ou_esq _ _
        · exact filho_ou_dir _ _
      exact sub_trans ih hchild

/-! ## 5. As igualdades xᵢ ↔ yᵢ -/

/-- A letra xᵢ: as primeiras k. -/
def xv (k : ℕ) (i : Fin k) : Fin (k + k) := Fin.castAdd k i

/-- A letra yᵢ: as últimas k. -/
def yv (k : ℕ) (i : Fin k) : Fin (k + k) := Fin.natAdd k i

theorem xv_injective (k : ℕ) : Function.Injective (xv k) := by
  intro i j h
  simp only [xv, Fin.ext_iff, Fin.coe_castAdd] at h
  exact Fin.ext h

theorem xv_ne_yv (k : ℕ) (i j : Fin k) : xv k i ≠ yv k j := by
  intro h
  have h' := congrArg Fin.val h
  simp only [xv, yv, Fin.coe_castAdd, Fin.coe_natAdd] at h'
  omega

/-- As 2k cláusulas (¬xᵢ ∨ yᵢ) e (xᵢ ∨ ¬yᵢ). -/
def igualdades (k : ℕ) : CNF (k + k) :=
  (List.finRange k).flatMap fun i =>
    [[(⟨xv k i, false⟩ : Literal (k + k)), ⟨yv k i, true⟩],
     [(⟨xv k i, true⟩ : Literal (k + k)), ⟨yv k i, false⟩]]

/-- As letras x, na ordem em que vêm. -/
def letrasX (k : ℕ) : List (Fin (k + k)) := (List.finRange k).map (xv k)

theorem avalia_igualdades (k : ℕ) (z : Fin (k + k) → Bool) :
    avalia z (dagFormula (igualdades k)) = true ↔ ∀ i, z (xv k i) = z (yv k i) := by
  rw [avalia_dagFormula]
  simp only [passes, List.all_eq_true]
  constructor
  · intro h i
    have h1 := h _ (List.mem_flatMap.2 ⟨i, List.mem_finRange i, by simp⟩ :
      [(⟨xv k i, false⟩ : Literal (k + k)), ⟨yv k i, true⟩] ∈ igualdades k)
    have h2 := h _ (List.mem_flatMap.2 ⟨i, List.mem_finRange i, by simp⟩ :
      [(⟨xv k i, true⟩ : Literal (k + k)), ⟨yv k i, false⟩] ∈ igualdades k)
    simp only [satisfeita, List.any_cons, List.any_nil, Literal.vale, Bool.or_false,
      Bool.or_eq_true, beq_iff_eq] at h1 h2
    cases hx : z (xv k i) <;> cases hy : z (yv k i) <;> simp_all
  · intro h C hC
    obtain ⟨i, -, hC⟩ := List.mem_flatMap.1 hC
    simp only [List.mem_cons, List.mem_singleton, List.not_mem_nil, or_false] at hC
    rcases hC with rfl | rfl <;>
      simp only [satisfeita, List.any_cons, List.any_nil, Literal.vale, h i] <;>
      cases z (yv k i) <;> rfl

/-- Leitura das igualdades com letras x fixadas e letras x eliminadas. -/
theorem avalia_elimTodas_igualdades (k : ℕ) (is : List (Fin (k + k)))
    (ρ : Fin (k + k) → Option Bool) (hy : ∀ j, ρ (yv k j) = none) (hyis : ∀ j, yv k j ∉ is)
    (hdis : ∀ v ∈ is, ρ v = none) (z : Fin (k + k) → Bool) :
    avalia z (elimTodas is (restr ρ (dagFormula (igualdades k)))) = true ↔
      ∀ j, (ρ (xv k j)).getD (z (xv k j)) = z (yv k j) ∨ xv k j ∈ is := by
  rw [avalia_elimTodas]
  simp only [avalia_restr, avalia_igualdades, hy, Option.getD_none]
  constructor
  · rintro ⟨w, hw, h⟩ j
    by_cases hj : xv k j ∈ is
    · exact Or.inr hj
    · left
      have h1 := h j
      rw [hw (xv k j) hj, hw (yv k j) (hyis j)] at h1
      exact h1
  · intro h
    refine ⟨Fin.append (fun j => if xv k j ∈ is then z (yv k j) else z (xv k j))
      (fun j => z (yv k j)), ?_, ?_⟩
    · intro v hv
      induction v using Fin.addCases with
      | left j =>
          have hx : Fin.castAdd k j ∉ is := hv
          simp only [Fin.append_left, xv, hx, ↓reduceIte]
      | right j =>
          simp only [Fin.append_right, yv]
    · intro j
      have hl : Fin.append (fun j => if xv k j ∈ is then z (yv k j) else z (xv k j))
          (fun j => z (yv k j)) (xv k j) = if xv k j ∈ is then z (yv k j) else z (xv k j) :=
        Fin.append_left _ _ j
      have hr : Fin.append (fun j => if xv k j ∈ is then z (yv k j) else z (xv k j))
          (fun j => z (yv k j)) (yv k j) = z (yv k j) := Fin.append_right _ _ j
      rw [hl, hr]
      rcases h j with h1 | h1
      · cases hρ : ρ (xv k j) with
        | none =>
            rw [hρ] at h1
            by_cases hj : xv k j ∈ is
            · simp [hj]
            · simpa [hj] using h1
        | some c =>
            rw [hρ] at h1
            simpa using h1
      · have hρ := hdis _ h1
        simp [hρ, h1]

theorem boa_igualdades (k : ℕ) :
    ∀ (is : List (Fin (k + k))), is.Nodup → (∀ v ∈ is, ∃ j, v = xv k j) →
      ∀ ρ : Fin (k + k) → Option Bool, (∀ j, ρ (yv k j) = none) → (∀ v ∈ is, ρ v = none) →
        Boa is (restr ρ (dagFormula (igualdades k)))
  | [], _, _, _, _, _ => trivial
  | i :: is, hnd, hx, ρ, hy, hdis => by
      obtain ⟨j0, rfl⟩ := hx _ (by simp)
      have hi : xv k j0 ∉ is := (List.nodup_cons.mp hnd).1
      have hnd' := (List.nodup_cons.mp hnd).2
      have hx' : ∀ v ∈ is, ∃ j, v = xv k j := fun v hv => hx v (by simp [hv])
      have hρ0 : ρ (xv k j0) = none := hdis _ (by simp)
      have hyis : ∀ j, yv k j ∉ is := by
        intro j hj
        obtain ⟨j', hj'⟩ := hx' _ hj
        exact xv_ne_yv k j' j hj'.symm
      -- a marcação com xⱼ₀ fixada em b
      have hyb : ∀ (b : Bool) j, Function.update ρ (xv k j0) (some b) (yv k j) = none := by
        intro b j
        rw [Function.update_of_ne (xv_ne_yv k j0 j).symm]
        exact hy j
      have hdisb : ∀ (b : Bool), ∀ v ∈ is, Function.update ρ (xv k j0) (some b) v = none := by
        intro b v hv
        have hne : v ≠ xv k j0 := by
          rintro rfl
          exact hi hv
        rw [Function.update_of_ne hne]
        exact hdis v (by simp [hv])
      have hsem := fun (b : Bool) (z : Fin (k + k) → Bool) =>
        avalia_elimTodas_igualdades k is (Function.update ρ (xv k j0) (some b)) (hyb b) hyis
          (hdisb b) z
      -- o ponto que satisfaz: cada yⱼ com o valor fixado de xⱼ (ou falso)
      let g : Bool → Fin k → Bool := fun b j => (Function.update ρ (xv k j0) (some b) (xv k j)).getD false
      have hgj0 : ∀ b, g b j0 = b := by
        intro b
        simp [g]
      have hsat : ∀ b, avalia (Fin.append (g b) (g b))
          (elimTodas is (restr (Function.update ρ (xv k j0) (some b)) (dagFormula (igualdades k)))) = true := by
        intro b
        rw [hsem]
        intro j
        left
        have hl : Fin.append (g b) (g b) (xv k j) = g b j := Fin.append_left _ _ j
        have hr : Fin.append (g b) (g b) (yv k j) = g b j := Fin.append_right _ _ j
        rw [hl, hr]
        cases h : Function.update ρ (xv k j0) (some b) (xv k j) with
        | none => simp [g, h]
        | some c => simp [g, h]
      have hfal : ∀ b, avalia (Fin.append (g (!b)) (g (!b)))
          (elimTodas is (restr (Function.update ρ (xv k j0) (some b)) (dagFormula (igualdades k)))) ≠ true := by
        intro b h
        rw [hsem] at h
        rcases h j0 with h1 | h1
        · have hr : Fin.append (g (!b)) (g (!b)) (yv k j0) = g (!b) j0 := Fin.append_right _ _ j0
          rw [hr, hgj0, Function.update_self] at h1
          cases b <;> simp at h1
        · exact hi h1
      have hR : ∀ b, restringe (xv k j0) b (restr ρ (dagFormula (igualdades k))) =
          restr (Function.update ρ (xv k j0) (some b)) (dagFormula (igualdades k)) :=
        fun b => restringe_restr ρ (xv k j0) b hρ0 _
      simp only [Boa, hR]
      refine ⟨⟨?_, ?_, ?_⟩, ?_, ?_⟩
      · exact ⟨Fin.append (g false) (g false), Fin.append (g (!false)) (g (!false)),
          fun h => hfal false (h ▸ hsat false)⟩
      · exact ⟨Fin.append (g true) (g true), Fin.append (g (!true)) (g (!true)),
          fun h => hfal true (h ▸ hsat true)⟩
      · refine ⟨Fin.append (g false) (g false), fun h => ?_⟩
        have h1 := hsat false
        rw [h] at h1
        exact hfal true (by simpa using h1)
      · exact boa_igualdades k is hnd' hx' _ (hyb false) (hdisb false)
      · exact boa_igualdades k is hnd' hx' _ (hyb true) (hdisb true)

/-! ## 6. A parede -/

/-- ★ Parede: eliminando as letras x na ordem em que vêm, com simplificação a cada passo, o DAG
das igualdades xᵢ ↔ yᵢ (2-SAT, 2k cláusulas) tem pelo menos 2ᵏ nomes únicos. -/
theorem a_eliminacao_canonica_das_igualdades_tem_dois_a_k_nomes (k : ℕ) :
    2 ^ k ≤ (ODAGDaEliminacao.tabela
      (eliminaListaCanonica (letrasX k) (dagFormula (igualdades k)))).length := by
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · show 1 ≤ _
    exact List.length_pos_of_mem (mem_subDags _)
  have hne : letrasX k ≠ [] := by
    intro h
    have h' := congrArg List.length h
    simp only [letrasX, List.length_map, List.length_finRange, List.length_nil] at h'
    omega
  have hT : eliminaListaCanonica (letrasX k) (dagFormula (igualdades k)) =
      canon (elimTodas (letrasX k).reverse (dagFormula (igualdades k))) := by
    obtain ⟨i, is, hl⟩ := List.exists_cons_of_ne_nil hne
    rw [hl, eliminaListaCanonica_cons, ← hl, eliminaLista_eq_elimTodas]
  have hnd : ((letrasX k).reverse).Nodup :=
    List.nodup_reverse.2 (List.Nodup.map (xv_injective k) (List.nodup_finRange k))
  have hmemx : ∀ v ∈ (letrasX k).reverse, ∃ j, v = xv k j := by
    intro v hv
    rw [List.mem_reverse] at hv
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hv
    exact ⟨j, rfl⟩
  have hxmem : ∀ j, xv k j ∈ (letrasX k).reverse := by
    intro j
    rw [List.mem_reverse]
    exact List.mem_map.2 ⟨j, List.mem_finRange j, rfl⟩
  have hynot : ∀ j, yv k j ∉ (letrasX k).reverse := by
    intro j hj
    obtain ⟨j', hj'⟩ := hmemx _ hj
    exact xv_ne_yv k j' j hj'.symm
  have hboa : Boa (letrasX k).reverse (dagFormula (igualdades k)) := by
    have h := boa_igualdades k (letrasX k).reverse hnd hmemx (fun _ => none) (fun _ => rfl)
      (fun _ _ => rfl)
    rwa [restr_none] at h
  let σ : (Fin k → Bool) → Fin (k + k) → Bool := fun τ => Fin.append τ (fun _ => false)
  let g : (Fin k → Bool) → Dag (k + k) := fun τ =>
    canon (restr (marcaDe (letrasX k).reverse (σ τ)) (dagFormula (igualdades k)))
  have hmx : ∀ τ j, marcaDe (letrasX k).reverse (σ τ) (xv k j) = some (τ j) := by
    intro τ j
    have e : marcaDe (letrasX k).reverse (σ τ) (xv k j) =
        if xv k j ∈ (letrasX k).reverse then some (σ τ (xv k j)) else none := rfl
    rw [e, if_pos (hxmem j)]
    exact congrArg some (Fin.append_left _ _ j)
  have hmy : ∀ τ j, marcaDe (letrasX k).reverse (σ τ) (yv k j) = none := by
    intro τ j
    have e : marcaDe (letrasX k).reverse (σ τ) (yv k j) =
        if yv k j ∈ (letrasX k).reverse then some (σ τ (yv k j)) else none := rfl
    rw [e, if_neg (hynot j)]
  have hval : ∀ τ (z : Fin (k + k) → Bool), avalia z (g τ) = true ↔ ∀ j, τ j = z (yv k j) := by
    intro τ z
    show avalia z (canon (restr (marcaDe (letrasX k).reverse (σ τ)) (dagFormula (igualdades k))))
      = true ↔ _
    rw [avalia_canon, avalia_restr, avalia_igualdades]
    simp only [hmx, hmy, Option.getD_some, Option.getD_none]
  have hinj : Function.Injective g := by
    intro τ τ' h
    funext j
    have h1 := (hval τ (Fin.append τ τ)).2 (fun i => (Fin.append_right τ τ i).symm)
    rw [h, hval] at h1
    exact ((h1 j).trans (Fin.append_right τ τ j)).symm
  have hsub : Finset.univ.image g ⊆
      (ODAGDaEliminacao.tabela (canon (elimTodas (letrasX k).reverse
        (dagFormula (igualdades k))))).toFinset := by
    intro d hd
    rcases Finset.mem_image.mp hd with ⟨τ, _, rfl⟩
    have h := residuo_em_canon (letrasX k).reverse hnd (dagFormula (igualdades k)) hboa (σ τ)
    rw [List.mem_toFinset]
    exact h
  have hcard : (Finset.univ.image g).card = 2 ^ k := by
    rw [Finset.card_image_of_injective _ hinj, Finset.card_univ, Fintype.card_fun,
      Fintype.card_bool, Fintype.card_fin]
  rw [hT]
  calc 2 ^ k = (Finset.univ.image g).card := hcard.symm
    _ ≤ (ODAGDaEliminacao.tabela (canon (elimTodas (letrasX k).reverse
          (dagFormula (igualdades k))))).toFinset.card := Finset.card_le_card hsub
    _ = (ODAGDaEliminacao.tabela (canon (elimTodas (letrasX k).reverse
          (dagFormula (igualdades k))))).length :=
        List.toFinset_card_of_nodup (tabela_nodup _)

end TGLExt.AsIgualdadesNaEliminacaoCanonica
