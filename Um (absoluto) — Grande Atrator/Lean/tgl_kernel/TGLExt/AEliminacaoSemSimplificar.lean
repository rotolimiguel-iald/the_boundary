import TGLExt.ODAGDaEliminacao

set_option autoImplicit false

/-!
# A eliminação sem simplificar constantes guarda 2ⁿ nomes numa cláusula só

Parede sobre o DAG da eliminação do Kimi (`TGLExt.ODAGDaEliminacao`). A restrição
`restringe` troca a letra por uma constante, mas não simplifica: `.ou .verdadeiro d` continua
um nó `ou`. Por isso as faces restritas da fórmula não colapsam, e cada palavra das letras já
eliminadas deixa um nome próprio na tabela.

Aqui se prova, para a fórmula de uma cláusula só, `x₀ ∨ x₁ ∨ … ∨ xₙ₋₁` (satisfazível, de
tamanho n): a tabela de nomes únicos do DAG que `decideDAG` lê tem pelo menos 2ⁿ nomes.

* `restr` é a restrição de muitas letras de uma vez; `restr_restringe` mostra que restringir
  uma letra a mais é atualizar a restrição.
* `restr_em_eliminaLista`: depois de eliminar as letras de uma lista sem repetição, toda
  restrição dessas letras é um subnome do DAG.
* `restr_injetiva`: na cláusula das letras positivas, restrições diferentes dão nomes diferentes.
* ★ `a_tabela_da_eliminacao_tem_dois_a_n_nomes`: `2 ^ n ≤ (tabela …).length`.

O que não se prova aqui: a mesma contagem para a tabela por IDs de `decideSuporte` (é a mesma
eliminação, com a junção por suporte antes; a medida vai na oficina, fora da cota). A parede
não é cota inferior para SAT: uma versão que simplifica constantes decide esta cláusula de
imediato. O que ela mostra é que o decisor, como está, não é a máquina polinomial de
`FronteiraDoSuporte`; com simplificação e canonização (OBDD) vale a cota conhecida do pombo
binário (Itsykson–Ovcharov 2024; Segerlind 2007), citada em `TGLExt.OPomboBinario`.
`AFronteira` segue aberta.
-/

namespace TGLExt.AEliminacaoSemSimplificar

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao

variable {n : ℕ}

/-- A folha de uma letra sob uma marcação: constante se a letra está marcada, a letra se não. -/
def folha (o : Option Bool) (l : Literal n) : Dag n :=
  match o with
  | some b => if b = l.pos then .verdadeiro else .falso
  | none => .letra l

@[simp] theorem folha_none (l : Literal n) : folha none l = .letra l := rfl

@[simp] theorem folha_some (b : Bool) (l : Literal n) :
    folha (some b) l = if b = l.pos then .verdadeiro else .falso := rfl

/-- Restrição de muitas letras de uma vez, sem simplificar, como `restringe`. -/
def restr (ρ : Fin n → Option Bool) : Dag n → Dag n
  | .falso => .falso
  | .verdadeiro => .verdadeiro
  | .letra l => folha (ρ l.var) l
  | .e a c => .e (restr ρ a) (restr ρ c)
  | .ou a c => .ou (restr ρ a) (restr ρ c)

/-- Sem marca nenhuma, a restrição não muda o DAG. -/
theorem restr_none (d : Dag n) : restr (fun _ => none) d = d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l => rfl
  | e a c iha ihc => simp only [restr, iha, ihc]
  | ou a c iha ihc => simp only [restr, iha, ihc]

/-- Restringir mais uma letra, ainda não marcada, é atualizar a marcação. -/
theorem restr_restringe (ρ : Fin n → Option Bool) (i : Fin n) (b : Bool) (hi : ρ i = none)
    (d : Dag n) : restr ρ (restringe i b d) = restr (Function.update ρ i (some b)) d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l =>
      by_cases h : l.var = i
      · subst h
        by_cases hb : b = l.pos
        · simp [restringe, restr, hb]
        · simp [restringe, restr, hb]
      · simp [restringe, restr, h, Function.update_apply]
  | e a c iha ihc => simp only [restringe, restr, iha, ihc]
  | ou a c iha ihc => simp only [restringe, restr, iha, ihc]

/-- O subnome de um subnome é subnome. -/
theorem sub_trans {x y : Dag n} (hxy : x ∈ subDags y) :
    ∀ {z : Dag n}, y ∈ subDags z → x ∈ subDags z := by
  intro z
  induction z with
  | falso =>
      intro h
      simp only [subDags, List.mem_singleton] at h
      subst h
      exact hxy
  | verdadeiro =>
      intro h
      simp only [subDags, List.mem_singleton] at h
      subst h
      exact hxy
  | letra l =>
      intro h
      simp only [subDags, List.mem_singleton] at h
      subst h
      exact hxy
  | e a b iha ihb =>
      intro h
      simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append] at h ⊢
      rcases h with h | h | h
      · subst h
        simpa only [subDags, List.mem_dedup, List.mem_cons, List.mem_append] using hxy
      · exact Or.inr (Or.inl (iha h))
      · exact Or.inr (Or.inr (ihb h))
  | ou a b iha ihb =>
      intro h
      simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append] at h ⊢
      rcases h with h | h | h
      · subst h
        simpa only [subDags, List.mem_dedup, List.mem_cons, List.mem_append] using hxy
      · exact Or.inr (Or.inl (iha h))
      · exact Or.inr (Or.inr (ihb h))

/-- A face da esquerda de um `ou` é subnome dele. -/
theorem filho_ou_esq (a b : Dag n) : a ∈ subDags (.ou a b) := by
  simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append]
  exact Or.inr (Or.inl (mem_subDags a))

/-- A face da direita de um `ou` é subnome dele. -/
theorem filho_ou_dir (a b : Dag n) : b ∈ subDags (.ou a b) := by
  simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append]
  exact Or.inr (Or.inr (mem_subDags b))

/-- O primeiro fator de um `e` é subnome dele. -/
theorem filho_e_esq (a b : Dag n) : a ∈ subDags (.e a b) := by
  simp only [subDags, List.mem_dedup, List.mem_cons, List.mem_append]
  exact Or.inr (Or.inl (mem_subDags a))

/-- A marcação das letras de uma lista pelos valores de uma palavra. -/
def marcaDe (is : List (Fin n)) (σ : Fin n → Bool) : Fin n → Option Bool :=
  fun j => if j ∈ is then some (σ j) else none

/-- Depois de eliminar as letras de uma lista sem repetição, toda restrição dessas letras
é um subnome do DAG: as duas faces de cada eliminação ficam guardadas. -/
theorem restr_em_eliminaLista :
    ∀ (is : List (Fin n)), is.Nodup → ∀ (d : Dag n) (σ : Fin n → Bool),
      restr (marcaDe is σ) d ∈ subDags (eliminaLista is d)
  | [], _, d, σ => by
      have hm : marcaDe ([] : List (Fin n)) σ = fun _ => none := by
        funext j
        simp [marcaDe]
      rw [hm, restr_none]
      exact mem_subDags d
  | i :: is, hnd, d, σ => by
      have hi : i ∉ is := (List.nodup_cons.mp hnd).1
      have ih := restr_em_eliminaLista is (List.nodup_cons.mp hnd).2 (elimina i d) σ
      have hρ : marcaDe is σ i = none := by simp [marcaDe, hi]
      have hupd : Function.update (marcaDe is σ) i (some (σ i)) = marcaDe (i :: is) σ := by
        funext j
        by_cases hj : j = i
        · subst hj
          simp [marcaDe]
        · simp [marcaDe, Function.update_of_ne hj, hj]
      have hel : restr (marcaDe is σ) (elimina i d) =
          .ou (restr (Function.update (marcaDe is σ) i (some false)) d)
            (restr (Function.update (marcaDe is σ) i (some true)) d) := by
        simp only [elimina, restr, restr_restringe (marcaDe is σ) i _ hρ]
      have key : restr (Function.update (marcaDe is σ) i (some (σ i))) d ∈
          subDags (restr (marcaDe is σ) (elimina i d)) := by
        rw [hel]
        cases σ i
        · exact filho_ou_esq _ _
        · exact filho_ou_dir _ _
      rw [hupd] at key
      show restr (marcaDe (i :: is) σ) d ∈ subDags (eliminaLista is (elimina i d))
      exact sub_trans key ih

/-- A cláusula das letras positivas: `x₀ ∨ x₁ ∨ … ∨ xₙ₋₁`. -/
def todasPositivas (n : ℕ) : Clausula n :=
  (List.finRange n).map (fun i => (⟨i, true⟩ : Literal n))

/-- A fórmula de uma cláusula só. -/
def umaClausula (n : ℕ) : CNF n := [todasPositivas n]

/-- Restrições iguais de uma cláusula dão folhas iguais em cada letra dela. -/
theorem folhas_iguais (ρ τ : Fin n → Option Bool) :
    ∀ (c : Clausula n), restr ρ (dagClausula c) = restr τ (dagClausula c) →
      ∀ l ∈ c, folha (ρ l.var) l = folha (τ l.var) l
  | [], _, l, hl => by simp at hl
  | l :: c, h, l', hl' => by
      simp only [dagClausula, restr, Dag.ou.injEq] at h
      rcases List.mem_cons.mp hl' with hl | hl
      · subst hl
        exact h.1
      · exact folhas_iguais ρ τ c h.2 l' hl

/-- Na fórmula de uma cláusula só, palavras diferentes deixam nomes diferentes. -/
theorem restr_injetiva :
    Function.Injective (fun σ : Fin n → Bool =>
      restr (fun j => some (σ j)) (dagFormula (umaClausula n))) := by
  intro σ τ h
  have h1 : restr (fun j => some (σ j)) (dagClausula (todasPositivas n)) =
      restr (fun j => some (τ j)) (dagClausula (todasPositivas n)) := by
    have h' := h
    simp only [umaClausula, dagFormula, restr] at h'
    exact (Dag.e.inj h').1
  funext i
  have hf := folhas_iguais (fun j => some (σ j)) (fun j => some (τ j)) (todasPositivas n) h1
    ⟨i, true⟩ (by simp [todasPositivas])
  clear h h1
  cases hs : σ i <;> cases ht : τ i <;> simp_all

/-- A cláusula das letras positivas é satisfazível (para n ≥ 1): o decisor responde sim. -/
theorem uma_clausula_tem_nome (n : ℕ) (hn : 0 < n) : SAT (umaClausula n) := by
  refine ⟨fun _ => true, ?_⟩
  intro C hC
  simp only [umaClausula, List.mem_singleton] at hC
  subst hC
  simp only [satisfeita, List.any_eq_true]
  exact ⟨⟨⟨0, hn⟩, true⟩, List.mem_map.2 ⟨⟨0, hn⟩, List.mem_finRange _, rfl⟩,
    by simp [Literal.vale]⟩

/-- ★ Parede: o DAG que `decideDAG` lê na fórmula de uma cláusula só tem pelo menos 2ⁿ nomes
únicos. A eliminação sem simplificar constantes é exponencial já numa cláusula satisfazível. -/
theorem a_tabela_da_eliminacao_tem_dois_a_n_nomes (n : ℕ) :
    2 ^ n ≤ (ODAGDaEliminacao.tabela
      (eliminaLista (List.finRange n) (dagFormula (umaClausula n)))).length := by
  set T := eliminaLista (List.finRange n) (dagFormula (umaClausula n)) with hT
  let g : (Fin n → Bool) → Dag n := fun σ =>
    restr (fun j => some (σ j)) (dagFormula (umaClausula n))
  have hsub : Finset.univ.image g ⊆ (ODAGDaEliminacao.tabela T).toFinset := by
    intro d hd
    rcases Finset.mem_image.mp hd with ⟨σ, _, rfl⟩
    have hm : marcaDe (List.finRange n) σ = fun j => some (σ j) := by
      funext j
      simp [marcaDe]
    have h := restr_em_eliminaLista (List.finRange n) (List.nodup_finRange n)
      (dagFormula (umaClausula n)) σ
    rw [hm] at h
    simpa [ODAGDaEliminacao.tabela, g, hT] using h
  have hcard : (Finset.univ.image g).card = 2 ^ n := by
    rw [Finset.card_image_of_injective _ restr_injetiva, Finset.card_univ, Fintype.card_fun,
      Fintype.card_bool, Fintype.card_fin]
  calc 2 ^ n = (Finset.univ.image g).card := hcard.symm
    _ ≤ (ODAGDaEliminacao.tabela T).toFinset.card := Finset.card_le_card hsub
    _ = (ODAGDaEliminacao.tabela T).length :=
        List.toFinset_card_of_nodup (tabela_nodup T)

end TGLExt.AEliminacaoSemSimplificar
