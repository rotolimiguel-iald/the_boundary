import TGLExt.OsBlocosNaOrdemLida

set_option autoImplicit false

/-!
# A janela na ordem lida: os blocos que se sobrepõem

Continuação de `OsBlocosNaOrdemLida`. Lá a cota 2ʷ vale para blocos de letras disjuntas, e a
prova conta o tamanho da árvore da eliminação. Aqui as cláusulas podem partilhar letras: basta
que cada cláusula caiba numa janela de w letras seguidas da ordem lida da fita
(`JanelaNaOrdemLida w`), e as janelas podem se sobrepor. A prova conta os nós distintos
(`subDags`), que é o que a tabela do decisor guarda.

* `tabela_limpa_le_subDags`, `tabela_iteraPulando_subDags`: a tabela do decisor que pula não passa
  do número de nós distintos da eliminação canônica do DAG ao longo da mesma lista.
* `canon_restringeLista_eliminaListaCanonica`: restringir letras de fora comuta com eliminar.
* ★ `cobertura`: todo nó da eliminação de P é a eliminação de um prefixo de P aplicada a uma
  restrição do resto de P pela palavra x, ou um nó de uma restrição de P inteira.
* `falso_fora_da_boa`, `igual_na_boa`: restringir Q no DAG da fórmula dá falso quando alguma
  cláusula inteira em Q cai; senão o resultado só depende das letras de Q que partilham cláusula
  com letras de fora de Q (a borda).
* `imagem_le` (por `card_imagem_le`): então cada fatia tem no máximo 2^|borda| + 1 nós distintos.
* `borda_da_janela`: na janela de largura w, a borda de um trecho da ordem lida tem até 2w letras.
* ★ `tabela_na_janela`: em toda fórmula de janela w e em todo prefixo da ordem lida, a tabela do
  decisor que pula fica em (2^(2w) + 1)·(2·tamanho do DAG + 1).
* ★ `cota_polinomial_na_janela w`: para cada w fixo, na classe da janela, a tabela do decisor que
  pula tem cota polinomial (linear) no tamanho da fita, em todos os prefixos da ordem lida.
* ★ `os_blocos_sao_janelas`: a classe dos blocos de largura w está dentro da classe da janela w.

Leitura: para cada w fixo, a tabela do decisor na ordem lida fica polinomial (linear) no tamanho
da fita em toda fórmula cujas cláusulas cabem em janelas de w letras seguidas da ordem lida da fita,
partilhando letras à vontade (cadeias, faixas). A cota cresce como 4ʷ com a largura; o tempo do decisor em
passos de uma máquina de fita não está aqui [OPEN], e `AFronteira` em toda fórmula segue [OPEN].
-/

namespace TGLExt.AJanelaNaOrdemLida

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao
open TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica TGLExt.ATetelestaiNaTM2
open TGLExt.APonteAoTM2
open TGLExt.AOrdemLidaDaFita
open TGLExt.OsBlocosNaOrdemLida
open TGLExt.RestricaoInternaCanonica (passoValidoCompactadoInterno inicialDagCanonicoCompactado)
open TGLExt.NodupCanonica (inicialDagCanonicoCompactado_nodup
  passoVariavelCanonicoInternoCompactado_nodup)
open TGLExt.EstadosLimposIsomorfos (LimpoEm limpo_inicialDagCanonicoCompactado
  limpo_passo_interno)
open TGLExt.CotaOrdemIntercalada (TemFolha usaVariavel_de_temFolha)
open TGLExt.RecorrenciaParDAG (eCanon_falso_l eCanon_falso_r ouCanon_verd_l ouCanon_verd_r
  ouCanon_falso_l ouCanon_falso_r ouCanon_self ouCanon_ne canon_restringe_ouCanon
  canon_restringe_canon)
open TGLExt.CanonNormalForma (canon_idem)
open TGLExt.TransporteForma (desenrolaID)
open TGLExt.IsoPorDesenrolamento (desenrolaID_inj)

section Geral

variable {n : ℕ}

/-! ## 1. A tabela do decisor que pula conta nós distintos -/

/-- Um estado limpo de d, sem repetição, não tem mais registros que os nós distintos de d. -/
theorem tabela_limpa_le_subDags {A : EstadoPendente n} (hv : ValidaID A.tabela)
    (hn : A.tabela.Nodup) {d : Dag n} (hA : LimpoEm A hv d) :
    A.tabela.length ≤ (subDags d).length := by
  obtain ⟨-, -, -, hsub⟩ := hA
  have hinj : Set.InjOn (desenrolaID A.tabela hv) (Finset.range A.tabela.length : Set ℕ) := by
    intro i hi j hj hij
    exact desenrolaID_inj A.tabela hv hn (Finset.mem_range.mp (Finset.mem_coe.mp hi))
      (Finset.mem_range.mp (Finset.mem_coe.mp hj)) hij
  have himg : (Finset.range A.tabela.length).image (desenrolaID A.tabela hv) ⊆
      (subDags d).toFinset := by
    intro t ht
    obtain ⟨i, hi, rfl⟩ := Finset.mem_image.mp ht
    exact List.mem_toFinset.mpr (hsub i (Finset.mem_range.mp hi))
  calc A.tabela.length = (Finset.range A.tabela.length).card := (Finset.card_range _).symm
    _ = ((Finset.range A.tabela.length).image (desenrolaID A.tabela hv)).card :=
        (Finset.card_image_of_injOn hinj).symm
    _ ≤ (subDags d).toFinset.card := Finset.card_le_card himg
    _ ≤ (subDags d).length := List.toFinset_card_le _

/-- Ao longo do decisor que pula, a tabela de um estado limpo e sem repetição num DAG canônico
fica no número de nós distintos da eliminação canônica desse DAG. -/
theorem tabela_iteraPulando_subDags (vs : List (Fin n)) : ∀ (S : EstadoValido n) (T : Dag n),
    canon T = T → S.estado.tabela.Nodup → LimpoEm S.estado S.valida T →
      (iteraPulando vs S).estado.tabela.length ≤
        (subDags (eliminaListaCanonica vs T)).length := by
  induction vs with
  | nil =>
      intro S T _ hn hS
      exact tabela_limpa_le_subDags S.valida hn hS
  | cons v vs ih =>
      intro S T hc hn hS
      obtain ⟨hRA, hfA, -⟩ := Classical.choose_spec hS
      have hany : (S.estado.raizes.any fun r => usaVariavel S.estado.tabela v r) =
          usaVariavel S.estado.tabela v (Classical.choose hS) := by
        have h1 := congrArg (fun l : List ℕ => l.any fun r => usaVariavel S.estado.tabela v r) hRA
        simp only [List.any_cons, List.any_nil, Bool.or_false] at h1
        exact h1
      show (iteraPulando vs (passoPulando S v)).estado.tabela.length ≤
        (subDags (eliminaListaCanonica vs (eliminaCanon v T))).length
      by_cases hu : usaVariavel S.estado.tabela v (Classical.choose hS) = true
      · have hstep : passoPulando S v = passoValidoCompactadoInterno S v := by
          unfold passoPulando
          rw [if_pos (hany.trans hu)]
        rw [hstep]
        exact ih _ _ (canon_idem (elimina v T))
          (passoVariavelCanonicoInternoCompactado_nodup S.estado S.valida v hn)
          (limpo_passo_interno S.valida hn hS v hu)
      · have hneg : ¬ (S.estado.raizes.any fun r => usaVariavel S.estado.tabela v r) = true := by
          rw [hany]
          exact hu
        have hstep : passoPulando S v = S := by
          unfold passoPulando
          rw [if_neg hneg]
        have hT : ¬ TemFolha v T := fun h =>
          hu (usaVariavel_de_temFolha S.estado.tabela S.valida v hfA h)
        rw [hstep, eliminaCanon_sem_folha v T hc hT]
        exact ih S T hc hn hS

/-! ## 2. Restringir uma lista de letras pela palavra x -/

/-- Restringe as letras de Q pelos valores da palavra x. -/
def restringeLista (x : Fin n → Bool) : List (Fin n) → Dag n → Dag n
  | [], d => d
  | v :: Q, d => restringe v (x v) (restringeLista x Q d)

theorem restringeLista_verdadeiro (x : Fin n → Bool) (Q : List (Fin n)) :
    restringeLista x Q (Dag.verdadeiro : Dag n) = .verdadeiro := by
  induction Q with
  | nil => rfl
  | cons v Q ih =>
      show restringe v (x v) (restringeLista x Q .verdadeiro) = .verdadeiro
      rw [ih]
      rfl

theorem restringeLista_e (x : Fin n → Bool) (Q : List (Fin n)) (a b : Dag n) :
    restringeLista x Q (Dag.e a b) = .e (restringeLista x Q a) (restringeLista x Q b) := by
  induction Q with
  | nil => rfl
  | cons v Q ih =>
      show restringe v (x v) (restringeLista x Q (.e a b)) =
        .e (restringe v (x v) (restringeLista x Q a)) (restringe v (x v) (restringeLista x Q b))
      rw [ih]
      rfl

theorem restringeLista_update (x : Fin n → Bool) (v : Fin n) (b : Bool) (d : Dag n) :
    ∀ Q : List (Fin n), v ∉ Q →
      restringeLista (Function.update x v b) Q d = restringeLista x Q d := by
  intro Q
  induction Q with
  | nil => intro _; rfl
  | cons u Q ih =>
      intro h
      have huv : u ≠ v := fun e => h (List.mem_cons.mpr (Or.inl e.symm))
      have hQ : v ∉ Q := fun hv => h (List.mem_cons.mpr (Or.inr hv))
      show restringe u (Function.update x v b u) (restringeLista (Function.update x v b) Q d) =
        restringe u (x u) (restringeLista x Q d)
      rw [Function.update_of_ne huv, ih hQ]

theorem temFolha_restringeLista (u : Fin n) (x : Fin n → Bool) :
    ∀ (Q : List (Fin n)) (d : Dag n), TemFolha u (restringeLista x Q d) →
      TemFolha u d ∧ u ∉ Q := by
  intro Q
  induction Q with
  | nil =>
      intro d h
      exact ⟨h, by simp⟩
  | cons v Q ih =>
      intro d h
      have h' : TemFolha u (restringe v (x v) (restringeLista x Q d)) := h
      obtain ⟨h1, h2⟩ := temFolha_restringe u v (x v) _ h'
      obtain ⟨h3, h4⟩ := ih d h1
      exact ⟨h3, fun hm => (List.mem_cons.mp hm).elim h2 h4⟩

theorem restringeLista_congr (x y : Fin n → Bool) (d : Dag n) :
    ∀ Q : List (Fin n), (∀ v ∈ Q, TemFolha v d → x v = y v) →
      restringeLista x Q d = restringeLista y Q d := by
  intro Q
  induction Q with
  | nil => intro _; rfl
  | cons u Q ih =>
      intro h
      have hQ := ih (fun v hv hf => h v (List.mem_cons.mpr (Or.inr hv)) hf)
      show restringe u (x u) (restringeLista x Q d) = restringe u (y u) (restringeLista y Q d)
      rw [hQ]
      by_cases hu : TemFolha u d
      · rw [h u (List.mem_cons.mpr (Or.inl rfl)) hu]
      · have hu' : ¬ TemFolha u (restringeLista y Q d) := fun h' =>
          hu (temFolha_restringeLista u y Q d h').1
        rw [restringe_sem_folha u (x u) _ hu', restringe_sem_folha u (y u) _ hu']

theorem avalia_restringeLista (x : Fin n → Bool) (d : Dag n) :
    ∀ (Q : List (Fin n)) (z : Fin n → Bool),
      avalia z (restringeLista x Q d) = avalia (fun v => if v ∈ Q then x v else z v) d := by
  intro Q
  induction Q with
  | nil =>
      intro z
      show avalia z d = avalia (fun v => if v ∈ ([] : List (Fin n)) then x v else z v) d
      congr 1
  | cons u Q ih =>
      intro z
      show avalia z (restringe u (x u) (restringeLista x Q d)) = _
      rw [avalia_restringe, ih]
      congr 1
      funext v
      by_cases hvQ : v ∈ Q
      · rw [if_pos hvQ, if_pos (List.mem_cons.mpr (Or.inr hvQ))]
      · by_cases hvu : v = u
        · rw [if_neg hvQ, if_pos (List.mem_cons.mpr (Or.inl hvu)), hvu, Function.update_self]
        · rw [if_neg hvQ, if_neg (fun h => (List.mem_cons.mp h).elim hvu hvQ),
            Function.update_of_ne hvu]

theorem tamanho_restringeLista (x : Fin n → Bool) (d : Dag n) :
    ∀ Q : List (Fin n), tamanho (restringeLista x Q d) ≤ tamanho d := by
  intro Q
  induction Q with
  | nil => exact le_rfl
  | cons v Q ih => exact le_trans (tamanho_restringe v (x v) _) ih

/-! ## 3. A eliminação comuta com a restrição das letras de fora -/

theorem restringe_comuta (u v : Fin n) (huv : u ≠ v) (b c : Bool) (d : Dag n) :
    restringe u b (restringe v c d) = restringe v c (restringe u b d) := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l =>
      by_cases hv : l.var = v
      · have hu : ¬ l.var = u := fun h => huv (h.symm.trans hv)
        by_cases hc : c = l.pos
        · simp only [restringe, if_pos hv, if_pos hc, if_neg hu]
        · simp only [restringe, if_pos hv, if_neg hc, if_neg hu]
      · by_cases hu : l.var = u
        · by_cases hb : b = l.pos
          · simp only [restringe, if_neg hv, if_pos hu, if_pos hb]
          · simp only [restringe, if_neg hv, if_pos hu, if_neg hb]
        · simp only [restringe, if_neg hv, if_neg hu]
  | e a a' iha iha' =>
      show Dag.e (restringe u b (restringe v c a)) (restringe u b (restringe v c a')) =
        Dag.e (restringe v c (restringe u b a)) (restringe v c (restringe u b a'))
      rw [iha, iha']
  | ou a a' iha iha' =>
      show Dag.ou (restringe u b (restringe v c a)) (restringe u b (restringe v c a')) =
        Dag.ou (restringe v c (restringe u b a)) (restringe v c (restringe u b a'))
      rw [iha, iha']

theorem canon_restringe_eliminaCanon (u v : Fin n) (huv : u ≠ v) (b : Bool) (d : Dag n) :
    canon (restringe u b (eliminaCanon v d)) = eliminaCanon v (canon (restringe u b d)) := by
  show canon (restringe u b (ouCanon (canon (restringe v false d)) (canon (restringe v true d)))) =
    ouCanon (canon (restringe v false (canon (restringe u b d))))
      (canon (restringe v true (canon (restringe u b d))))
  rw [canon_restringe_ouCanon]
  simp only [canon_restringe_canon]
  rw [restringe_comuta u v huv b false d, restringe_comuta u v huv b true d]

theorem canon_restringe_eliminaListaCanonica (u : Fin n) (b : Bool) :
    ∀ (P : List (Fin n)) (d : Dag n), u ∉ P →
      canon (restringe u b (eliminaListaCanonica P d)) =
        eliminaListaCanonica P (canon (restringe u b d)) := by
  intro P
  induction P with
  | nil => intro d _; rfl
  | cons v P ih =>
      intro d hu
      have huv : u ≠ v := fun e => hu (List.mem_cons.mpr (Or.inl e))
      have huP : u ∉ P := fun h => hu (List.mem_cons.mpr (Or.inr h))
      show canon (restringe u b (eliminaListaCanonica P (eliminaCanon v d))) =
        eliminaListaCanonica P (eliminaCanon v (canon (restringe u b d)))
      rw [ih (eliminaCanon v d) huP, canon_restringe_eliminaCanon u v huv b d]

theorem canon_eliminaListaCanonica (P : List (Fin n)) :
    ∀ d : Dag n, canon d = d → canon (eliminaListaCanonica P d) = eliminaListaCanonica P d := by
  induction P with
  | nil => intro d hc; exact hc
  | cons v P ih =>
      intro d _
      exact ih (eliminaCanon v d) (canon_idem (elimina v d))

theorem canon_restringeLista_canon (x : Fin n → Bool) (d : Dag n) :
    ∀ Q : List (Fin n), canon (restringeLista x Q (canon d)) = canon (restringeLista x Q d) := by
  intro Q
  induction Q with
  | nil => exact canon_idem d
  | cons v Q ih =>
      show canon (restringe v (x v) (restringeLista x Q (canon d))) =
        canon (restringe v (x v) (restringeLista x Q d))
      rw [← canon_restringe_canon v (x v) (restringeLista x Q (canon d)), ih,
        canon_restringe_canon]

theorem canon_restringeLista_eliminaListaCanonica (x : Fin n → Bool) (P : List (Fin n))
    (d : Dag n) (hc : canon d = d) :
    ∀ Q : List (Fin n), (∀ u ∈ Q, u ∉ P) →
      canon (restringeLista x Q (eliminaListaCanonica P d)) =
        eliminaListaCanonica P (canon (restringeLista x Q d)) := by
  intro Q
  induction Q with
  | nil =>
      intro _
      show canon (eliminaListaCanonica P d) = eliminaListaCanonica P (canon d)
      rw [hc]
      exact canon_eliminaListaCanonica P d hc
  | cons u Q ih =>
      intro hQ
      have huP : u ∉ P := hQ u (List.mem_cons.mpr (Or.inl rfl))
      have hQ' : ∀ u' ∈ Q, u' ∉ P := fun u' hu' => hQ u' (List.mem_cons.mpr (Or.inr hu'))
      show canon (restringe u (x u) (restringeLista x Q (eliminaListaCanonica P d))) =
        eliminaListaCanonica P (canon (restringe u (x u) (restringeLista x Q d)))
      rw [← canon_restringe_canon u (x u) (restringeLista x Q (eliminaListaCanonica P d)), ih hQ',
        canon_restringe_eliminaListaCanonica u (x u) P _ huP, canon_restringe_canon]

theorem canon_restringeLista_eliminaCanon (x : Fin n → Bool) (v : Fin n) (d : Dag n)
    (hc : canon d = d) (Q : List (Fin n)) (hv : v ∉ Q) :
    canon (restringeLista x Q (eliminaCanon v d)) =
      eliminaCanon v (canon (restringeLista x Q d)) :=
  canon_restringeLista_eliminaListaCanonica x [v] d hc Q (fun u hu h => hv (by
    have he : u = v := List.mem_singleton.mp h
    rw [← he]
    exact hu))

/-! ## 4. A cobertura dos nós da eliminação -/

theorem subDags_ouCanon (a b t : Dag n) (h : t ∈ subDags (ouCanon a b)) :
    t = ouCanon a b ∨ t ∈ subDags a ∨ t ∈ subDags b := by
  by_cases hA1 : a = .verdadeiro
  · subst hA1
    rw [ouCanon_verd_l] at h ⊢
    have h' : t ∈ [(Dag.verdadeiro : Dag n)] := h
    exact Or.inl (List.mem_singleton.mp h')
  by_cases hB1 : b = .verdadeiro
  · subst hB1
    rw [ouCanon_verd_r] at h ⊢
    have h' : t ∈ [(Dag.verdadeiro : Dag n)] := h
    exact Or.inl (List.mem_singleton.mp h')
  by_cases hA0 : a = .falso
  · subst hA0
    rw [ouCanon_falso_l] at h
    exact Or.inr (Or.inr h)
  by_cases hB0 : b = .falso
  · subst hB0
    rw [ouCanon_falso_r] at h
    exact Or.inr (Or.inl h)
  by_cases hAB : a = b
  · subst hAB
    rw [ouCanon_self] at h
    exact Or.inr (Or.inl h)
  rw [ouCanon_ne a b hA0 hA1 hB0 hB1 hAB] at h ⊢
  have h' : t ∈ (Dag.ou a b :: (subDags a ++ subDags b)).dedup := h
  rw [List.mem_dedup, List.mem_cons, List.mem_append] at h'
  exact h'

/-- ★ A cobertura: com P sem repetição, num DAG canônico, todo nó da eliminação canônica de P é a
eliminação de um prefixo de P aplicada a uma restrição do resto de P, ou um nó de uma restrição
de P inteira. -/
theorem cobertura : ∀ (P : List (Fin n)), P.Nodup → ∀ (d : Dag n), canon d = d →
    ∀ t ∈ subDags (eliminaListaCanonica P d),
      (∃ j, j ≤ P.length ∧ ∃ x : Fin n → Bool,
          t = eliminaListaCanonica (P.take j) (canon (restringeLista x (P.drop j) d))) ∨
        ∃ x : Fin n → Bool, t ∈ subDags (canon (restringeLista x P d)) := by
  intro P
  induction P with
  | nil =>
      intro _ d hc t ht
      right
      refine ⟨fun _ => false, ?_⟩
      show t ∈ subDags (canon d)
      rw [hc]
      exact ht
  | cons v P ih =>
      intro hP d hc t ht
      have hvP : v ∉ P := (List.nodup_cons.mp hP).1
      have hP' : P.Nodup := (List.nodup_cons.mp hP).2
      rcases ih hP' (eliminaCanon v d) (canon_idem (elimina v d)) t ht with
        ⟨j, hj, x, rfl⟩ | ⟨x, hx⟩
      · left
        refine ⟨j + 1, ?_, x, ?_⟩
        · show j + 1 ≤ P.length + 1
          omega
        · rw [canon_restringeLista_eliminaCanon x v d hc (P.drop j)
            (fun h => hvP (List.mem_of_mem_drop h))]
          rfl
      · rw [canon_restringeLista_eliminaCanon x v d hc P hvP] at hx
        have hx' : t ∈ subDags (ouCanon (canon (restringe v false (canon (restringeLista x P d))))
            (canon (restringe v true (canon (restringeLista x P d))))) := hx
        rcases subDags_ouCanon _ _ t hx' with h1 | h1 | h1
        · left
          refine ⟨1, ?_, x, ?_⟩
          · show 1 ≤ P.length + 1
            omega
          · rw [h1]
            rfl
        · right
          refine ⟨Function.update x v false, ?_⟩
          show t ∈ subDags (canon (restringe v (Function.update x v false v)
            (restringeLista (Function.update x v false) P d)))
          rw [restringeLista_update x v false d P hvP, Function.update_self]
          rw [canon_restringe_canon] at h1
          exact h1
        · right
          refine ⟨Function.update x v true, ?_⟩
          show t ∈ subDags (canon (restringe v (Function.update x v true v)
            (restringeLista (Function.update x v true) P d)))
          rw [restringeLista_update x v true d P hvP, Function.update_self]
          rw [canon_restringe_canon] at h1
          exact h1

/-! ## 5. Contar os nós -/

theorem subDags_length_le_tamanho (d : Dag n) : (subDags d).length ≤ tamanho d := by
  induction d with
  | falso => exact le_rfl
  | verdadeiro => exact le_rfl
  | letra l => exact le_rfl
  | e a b iha ihb =>
      have h1 := (List.dedup_sublist (Dag.e a b :: (subDags a ++ subDags b))).length_le
      have h2 : (subDags (Dag.e a b)).length =
          (List.dedup (Dag.e a b :: (subDags a ++ subDags b))).length := rfl
      simp only [List.length_cons, List.length_append] at h1
      show (subDags (Dag.e a b)).length ≤ tamanho a + tamanho b + 1
      omega
  | ou a b iha ihb =>
      have h1 := (List.dedup_sublist (Dag.ou a b :: (subDags a ++ subDags b))).length_le
      have h2 : (subDags (Dag.ou a b)).length =
          (List.dedup (Dag.ou a b :: (subDags a ++ subDags b))).length := rfl
      simp only [List.length_cons, List.length_append] at h1
      show (subDags (Dag.ou a b)).length ≤ tamanho a + tamanho b + 1
      omega

theorem card_biUnion_le_mul {α β : Type} [DecidableEq β] (s : Finset α) (t : α → Finset β)
    (K : ℕ) (h : ∀ a ∈ s, (t a).card ≤ K) : (s.biUnion t).card ≤ s.card * K :=
  calc (s.biUnion t).card ≤ ∑ a ∈ s, (t a).card := Finset.card_biUnion_le
    _ ≤ ∑ _a ∈ s, K := Finset.sum_le_sum h
    _ = s.card * K := by rw [Finset.sum_const, smul_eq_mul]

/-- Com P sem repetição, num DAG canônico, se cada fatia de restrições tem no máximo K nós
distintos, a eliminação de P tem no máximo (|P| + 1)·K + K·tamanho nós distintos. -/
theorem subDags_eliminacao_le (P : List (Fin n)) (hP : P.Nodup) (d : Dag n) (hc : canon d = d)
    (K : ℕ) (hK : ∀ j, j ≤ P.length →
      (Finset.univ.image fun x : Fin n → Bool =>
        eliminaListaCanonica (P.take j) (canon (restringeLista x (P.drop j) d))).card ≤ K) :
    (subDags (eliminaListaCanonica P d)).length ≤ (P.length + 1) * K + K * tamanho d := by
  have hnd : (subDags (eliminaListaCanonica P d)).Nodup := tabela_nodup _
  have hL : (Finset.univ.image fun x : Fin n → Bool => canon (restringeLista x P d)).card ≤ K :=
    hK 0 (Nat.zero_le _)
  have hsub : (subDags (eliminaListaCanonica P d)).toFinset ⊆
      ((Finset.range (P.length + 1)).biUnion fun j => Finset.univ.image fun x : Fin n → Bool =>
          eliminaListaCanonica (P.take j) (canon (restringeLista x (P.drop j) d))) ∪
        ((Finset.univ.image fun x : Fin n → Bool => canon (restringeLista x P d)).biUnion
          fun t => (subDags t).toFinset) := by
    intro t ht
    rcases cobertura P hP d hc t (List.mem_toFinset.mp ht) with ⟨j, hj, x, rfl⟩ | ⟨x, hx⟩
    · refine Finset.mem_union_left _
        (Finset.mem_biUnion.mpr ⟨j, Finset.mem_range.mpr (by omega), ?_⟩)
      exact Finset.mem_image.mpr ⟨x, Finset.mem_univ _, rfl⟩
    · refine Finset.mem_union_right _
        (Finset.mem_biUnion.mpr ⟨canon (restringeLista x P d), ?_, ?_⟩)
      · exact Finset.mem_image.mpr ⟨x, Finset.mem_univ _, rfl⟩
      · exact List.mem_toFinset.mpr hx
  have hA := card_biUnion_le_mul (Finset.range (P.length + 1))
    (fun j => Finset.univ.image fun x : Fin n → Bool =>
      eliminaListaCanonica (P.take j) (canon (restringeLista x (P.drop j) d))) K
    (fun j hj => hK j (by have := Finset.mem_range.mp hj; omega))
  have hB := card_biUnion_le_mul
    (Finset.univ.image fun x : Fin n → Bool => canon (restringeLista x P d))
    (fun t => (subDags t).toFinset) (tamanho d) (fun t ht => by
      obtain ⟨x, -, rfl⟩ := Finset.mem_image.mp ht
      calc ((subDags (canon (restringeLista x P d))).toFinset).card
          ≤ (subDags (canon (restringeLista x P d))).length := List.toFinset_card_le _
        _ ≤ tamanho (canon (restringeLista x P d)) := subDags_length_le_tamanho _
        _ ≤ tamanho (restringeLista x P d) := tamanho_canon _
        _ ≤ tamanho d := tamanho_restringeLista x d P)
  rw [Finset.card_range] at hA
  have hB' := Nat.mul_le_mul_right (tamanho d) hL
  have hS := (Finset.card_le_card hsub).trans (Finset.card_union_le _ _)
  rw [← List.toFinset_card_of_nodup hnd]
  omega

/-- Uma família de valores com um valor fixo fora de G e que, em G, só depende das letras de B,
tem no máximo 2^|B| + 1 valores. -/
theorem card_imagem_le {β : Type} [DecidableEq β] (φ : (Fin n → Bool) → β) (c : β)
    (G : (Fin n → Bool) → Prop) (B : List (Fin n))
    (h1 : ∀ x, ¬ G x → φ x = c)
    (h2 : ∀ x y, G x → G y → (∀ v ∈ B, x v = y v) → φ x = φ y) :
    (Finset.univ.image φ).card ≤ 2 ^ B.length + 1 := by
  have hsub : Finset.univ.image φ ⊆ insert c (Finset.univ.image fun ℓ : Fin B.length → Bool =>
      φ (Classical.epsilon fun x => G x ∧ ∀ i : Fin B.length, x (B[i.1]'i.2) = ℓ i)) := by
    intro t ht
    obtain ⟨x, -, rfl⟩ := Finset.mem_image.mp ht
    by_cases hG : G x
    · apply Finset.mem_insert_of_mem
      apply Finset.mem_image.mpr
      refine ⟨fun i => x (B[i.1]'i.2), Finset.mem_univ _, ?_⟩
      obtain ⟨hGy, hy⟩ := Classical.epsilon_spec
        (p := fun y => G y ∧ ∀ i : Fin B.length, y (B[i.1]'i.2) = x (B[i.1]'i.2))
        ⟨x, hG, fun _ => rfl⟩
      apply h2 _ _ hGy hG
      intro v hv
      obtain ⟨i, hi, rfl⟩ := List.mem_iff_getElem.mp hv
      exact hy ⟨i, hi⟩
    · rw [h1 x hG]
      exact Finset.mem_insert_self _ _
  calc (Finset.univ.image φ).card
      ≤ (insert c (Finset.univ.image fun ℓ : Fin B.length → Bool =>
          φ (Classical.epsilon fun x => G x ∧ ∀ i : Fin B.length, x (B[i.1]'i.2) = ℓ i))).card :=
        Finset.card_le_card hsub
    _ ≤ (Finset.univ.image fun ℓ : Fin B.length → Bool =>
          φ (Classical.epsilon fun x => G x ∧ ∀ i : Fin B.length, x (B[i.1]'i.2) = ℓ i)).card + 1 :=
        Finset.card_insert_le _ _
    _ ≤ (Finset.univ : Finset (Fin B.length → Bool)).card + 1 :=
        Nat.add_le_add_right Finset.card_image_le 1
    _ = 2 ^ B.length + 1 := by
        rw [Finset.card_univ, Fintype.card_fun, Fintype.card_bool, Fintype.card_fin]

/-! ## 6. A restrição do DAG da fórmula: falso, ou só a borda conta -/

/-- A palavra x satisfaz toda cláusula que tem todas as letras em Q. -/
def BoaEm (Q : List (Fin n)) (f : CNF n) (x : Fin n → Bool) : Prop :=
  ∀ C ∈ f, (∀ l ∈ C, l.var ∈ Q) → satisfeita C x = true

theorem boaEm_cauda {Q : List (Fin n)} {C : Clausula n} {f : CNF n} {x : Fin n → Bool}
    (h : BoaEm Q (C :: f) x) : BoaEm Q f x :=
  fun C' hC' hall => h C' (List.mem_cons.mpr (Or.inr hC')) hall

theorem sem_folha_cheia (x : Fin n → Bool) (Q : List (Fin n)) (C : Clausula n)
    (hall : ∀ l ∈ C, l.var ∈ Q) (u : Fin n) :
    ¬ TemFolha u (canon (restringeLista x Q (dagClausula C))) := by
  intro h
  obtain ⟨h1, h2⟩ := temFolha_restringeLista u x Q _ (temFolha_canon u _ h)
  obtain ⟨l, hl, he⟩ := folha_dagClausula u C h1
  exact h2 (he ▸ hall l hl)

theorem avalia_cheia (x z : Fin n → Bool) (Q : List (Fin n)) (C : Clausula n)
    (hall : ∀ l ∈ C, l.var ∈ Q) :
    avalia z (canon (restringeLista x Q (dagClausula C))) = satisfeita C x := by
  rw [avalia_canon, avalia_restringeLista, ← avalia_dagClausula x C]
  apply avalia_dagClausula_congr
  intro l hl
  show (if l.var ∈ Q then x l.var else z l.var) = x l.var
  exact if_pos (hall l hl)

theorem cheia_verdadeira (x : Fin n → Bool) (Q : List (Fin n)) (C : Clausula n)
    (hall : ∀ l ∈ C, l.var ∈ Q) (hs : satisfeita C x = true) :
    canon (restringeLista x Q (dagClausula C)) = .verdadeiro := by
  rcases constante_de_sem_letras _ (canon_idem _) (sem_folha_cheia x Q C hall) with h | h
  · exact h
  · have h2 := avalia_cheia x x Q C hall
    rw [h, hs] at h2
    change false = true at h2
    cases h2

theorem cheia_falsa (x : Fin n → Bool) (Q : List (Fin n)) (C : Clausula n)
    (hall : ∀ l ∈ C, l.var ∈ Q) (hs : satisfeita C x = false) :
    canon (restringeLista x Q (dagClausula C)) = .falso := by
  rcases constante_de_sem_letras _ (canon_idem _) (sem_folha_cheia x Q C hall) with h | h
  · have h2 := avalia_cheia x x Q C hall
    rw [h, hs] at h2
    change true = false at h2
    cases h2
  · exact h

/-- Fora das palavras boas, restringir Q no DAG da fórmula dá falso. -/
theorem falso_fora_da_boa (Q : List (Fin n)) (x : Fin n → Bool) :
    ∀ f : CNF n, ¬ BoaEm Q f x → canon (restringeLista x Q (dagFormula f)) = .falso := by
  intro f
  induction f with
  | nil =>
      intro hb
      exfalso
      apply hb
      intro C hC
      simp at hC
  | cons C f ih =>
      intro hb
      show canon (restringeLista x Q (Dag.e (dagClausula C) (dagFormula f))) = .falso
      rw [restringeLista_e]
      show eCanon (canon (restringeLista x Q (dagClausula C)))
        (canon (restringeLista x Q (dagFormula f))) = .falso
      by_cases hall : ∀ l ∈ C, l.var ∈ Q
      · cases hs : satisfeita C x with
        | false => rw [cheia_falsa x Q C hall hs, eCanon_falso_l]
        | true =>
            have hf : ¬ BoaEm Q f x := fun hf => hb (fun C' hC' hall' => by
              rcases List.mem_cons.mp hC' with rfl | h'
              · exact hs
              · exact hf C' h' hall')
            rw [ih hf, eCanon_falso_r]
      · have hf : ¬ BoaEm Q f x := fun hf => hb (fun C' hC' hall' => by
          rcases List.mem_cons.mp hC' with rfl | h'
          · exact absurd hall' hall
          · exact hf C' h' hall')
        rw [ih hf, eCanon_falso_r]

/-- Nas palavras boas, restringir Q no DAG da fórmula só depende das letras de Q que partilham
cláusula com letras de fora de Q. -/
theorem igual_na_boa (Q : List (Fin n)) (x y : Fin n → Bool) :
    ∀ f : CNF n, BoaEm Q f x → BoaEm Q f y →
      (∀ C ∈ f, (∃ l' ∈ C, l'.var ∉ Q) → ∀ l ∈ C, l.var ∈ Q → x l.var = y l.var) →
        canon (restringeLista x Q (dagFormula f)) = canon (restringeLista y Q (dagFormula f)) := by
  intro f
  induction f with
  | nil =>
      intro _ _ _
      show canon (restringeLista x Q .verdadeiro) = canon (restringeLista y Q .verdadeiro)
      rw [restringeLista_verdadeiro, restringeLista_verdadeiro]
  | cons C f ih =>
      intro hx hy hB
      show canon (restringeLista x Q (Dag.e (dagClausula C) (dagFormula f))) =
        canon (restringeLista y Q (Dag.e (dagClausula C) (dagFormula f)))
      rw [restringeLista_e, restringeLista_e]
      show eCanon (canon (restringeLista x Q (dagClausula C)))
          (canon (restringeLista x Q (dagFormula f))) =
        eCanon (canon (restringeLista y Q (dagClausula C)))
          (canon (restringeLista y Q (dagFormula f)))
      rw [ih (boaEm_cauda hx) (boaEm_cauda hy)
        (fun C' hC' => hB C' (List.mem_cons.mpr (Or.inr hC')))]
      have hC : C ∈ C :: f := List.mem_cons.mpr (Or.inl rfl)
      by_cases hall : ∀ l ∈ C, l.var ∈ Q
      · rw [cheia_verdadeira x Q C hall (hx C hC hall),
          cheia_verdadeira y Q C hall (hy C hC hall)]
      · have hex : ∃ l' ∈ C, l'.var ∉ Q := by
          by_contra hne
          exact hall (fun l hl => by
            by_contra h
            exact hne ⟨l, hl, h⟩)
        rw [restringeLista_congr x y (dagClausula C) Q (fun v hvQ hv => by
          obtain ⟨l, hl, rfl⟩ := folha_dagClausula v C hv
          exact hB C hC hex l hl hvQ)]

/-- Cada fatia de restrições do DAG da fórmula tem no máximo 2^|B| + 1 nós distintos, quando B
contém a borda de Q. -/
theorem imagem_le (f : CNF n) (Pj Q B : List (Fin n))
    (hB : ∀ C ∈ f, (∃ l' ∈ C, l'.var ∉ Q) → ∀ l ∈ C, l.var ∈ Q → l.var ∈ B) :
    (Finset.univ.image fun x : Fin n → Bool =>
      eliminaListaCanonica Pj (canon (restringeLista x Q (canon (dagFormula f))))).card ≤
        2 ^ B.length + 1 := by
  apply card_imagem_le _ Dag.falso (BoaEm Q f) B
  · intro x hx
    show eliminaListaCanonica Pj (canon (restringeLista x Q (canon (dagFormula f)))) = .falso
    rw [canon_restringeLista_canon, falso_fora_da_boa Q x f hx, eliminaListaCanonica_falso]
  · intro x y hx hy hxy
    show eliminaListaCanonica Pj (canon (restringeLista x Q (canon (dagFormula f)))) =
      eliminaListaCanonica Pj (canon (restringeLista y Q (canon (dagFormula f))))
    rw [canon_restringeLista_canon, canon_restringeLista_canon,
      igual_na_boa Q x y f hx hy (fun C hC hex l hl hlQ => hxy l.var (hB C hC hex l hl hlQ))]

/-! ## 7. Posições na ordem lida e a janela -/

/-- A posição de uma letra numa lista: o índice da primeira ocorrência. -/
def posicao (v : Fin n) : List (Fin n) → ℕ
  | [] => 0
  | a :: L => if a = v then 0 else posicao v L + 1

theorem posicao_cons_self (v : Fin n) (L : List (Fin n)) : posicao v (v :: L) = 0 := by
  show (if v = v then 0 else posicao v L + 1) = 0
  exact if_pos rfl

theorem posicao_cons_ne (u v : Fin n) (L : List (Fin n)) (h : u ≠ v) :
    posicao v (u :: L) = posicao v L + 1 := by
  show (if u = v then 0 else posicao v L + 1) = posicao v L + 1
  exact if_neg h

theorem mem_take_iff (v : Fin n) : ∀ (L : List (Fin n)) (b : ℕ),
    v ∈ L.take b ↔ v ∈ L ∧ posicao v L < b := by
  intro L
  induction L with
  | nil => intro b; simp
  | cons u L ih =>
      intro b
      cases b with
      | zero => simp
      | succ b =>
          show v ∈ u :: L.take b ↔ v ∈ u :: L ∧ posicao v (u :: L) < b + 1
          by_cases huv : u = v
          · subst huv
            rw [posicao_cons_self]
            exact ⟨fun _ => ⟨List.mem_cons.mpr (Or.inl rfl), Nat.succ_pos _⟩,
              fun _ => List.mem_cons.mpr (Or.inl rfl)⟩
          · rw [posicao_cons_ne u v L huv, List.mem_cons, List.mem_cons, ih b]
            have hvu : v ≠ u := fun h => huv h.symm
            constructor
            · rintro (h | ⟨h1, h2⟩)
              · exact absurd h hvu
              · exact ⟨Or.inr h1, by omega⟩
            · rintro ⟨h | h, h2⟩
              · exact absurd h hvu
              · exact Or.inr ⟨h, by omega⟩

/-- Numa lista sem repetição, o trecho das posições [a, b) é lido pela posição. -/
theorem mem_take_drop (v : Fin n) : ∀ (L : List (Fin n)), L.Nodup → ∀ (a b : ℕ),
    v ∈ (L.take b).drop a ↔ v ∈ L ∧ a ≤ posicao v L ∧ posicao v L < b := by
  intro L
  induction L with
  | nil => intro _ a b; simp
  | cons u L ih =>
      intro hn a b
      have hu : u ∉ L := (List.nodup_cons.mp hn).1
      have hL : L.Nodup := (List.nodup_cons.mp hn).2
      cases a with
      | zero =>
          rw [List.drop_zero, mem_take_iff]
          exact ⟨fun h => ⟨h.1, Nat.zero_le _, h.2⟩, fun h => ⟨h.1, h.2.2⟩⟩
      | succ a =>
          cases b with
          | zero => simp
          | succ b =>
              show v ∈ (L.take b).drop a ↔ v ∈ u :: L ∧ a + 1 ≤ posicao v (u :: L) ∧
                posicao v (u :: L) < b + 1
              rw [ih hL a b]
              by_cases huv : u = v
              · subst huv
                rw [posicao_cons_self]
                constructor
                · rintro ⟨h, -⟩
                  exact absurd h hu
                · rintro ⟨-, h, -⟩
                  omega
              · rw [posicao_cons_ne u v L huv, List.mem_cons]
                have hvu : v ≠ u := fun h => huv h.symm
                constructor
                · rintro ⟨h1, h2, h3⟩
                  exact ⟨Or.inr h1, by omega, by omega⟩
                · rintro ⟨h | h, h2, h3⟩
                  · exact absurd h hvu
                  · exact ⟨h, by omega, by omega⟩

/-- Toda cláusula cabe numa janela de w letras seguidas da ordem lida (as janelas podem se
sobrepor). -/
def JanelaNaOrdemLida (w : ℕ) (f : CNF n) : Prop :=
  ∀ C ∈ f, ∃ i, ∀ l ∈ C, l.var ∈ ((ordemLida f).take (i + w)).drop i

/-- A borda do trecho [j, m) da ordem lida, na janela w, está nas w primeiras e nas w últimas
posições do trecho. -/
theorem borda_da_janela (w : ℕ) (f : CNF n) (hw : JanelaNaOrdemLida w f) (m j : ℕ) :
    ∀ C ∈ f, (∃ l' ∈ C, l'.var ∉ ((ordemLida f).take m).drop j) → ∀ l ∈ C,
      l.var ∈ ((ordemLida f).take m).drop j →
        l.var ∈ ((ordemLida f).take (j + w)).drop j ++ ((ordemLida f).take m).drop (m - w) := by
  intro C hC hex l hl hlQ
  obtain ⟨l', hl', hl'Q⟩ := hex
  obtain ⟨i, hi⟩ := hw C hC
  have hL := nodup_ordemLida f
  obtain ⟨hm1, hj1, hm2⟩ := (mem_take_drop l.var (ordemLida f) hL j m).mp hlQ
  obtain ⟨-, hi1, hi2⟩ := (mem_take_drop l.var (ordemLida f) hL i (i + w)).mp (hi l hl)
  obtain ⟨hm3, hi3, hi4⟩ := (mem_take_drop l'.var (ordemLida f) hL i (i + w)).mp (hi l' hl')
  have h4 : ¬ (l'.var ∈ ordemLida f ∧ j ≤ posicao l'.var (ordemLida f) ∧
      posicao l'.var (ordemLida f) < m) := fun h =>
    hl'Q ((mem_take_drop l'.var (ordemLida f) hL j m).mpr h)
  apply List.mem_append.mpr
  by_cases hlt : posicao l'.var (ordemLida f) < j
  · left
    exact (mem_take_drop l.var (ordemLida f) hL j (j + w)).mpr ⟨hm1, hj1, by omega⟩
  · right
    have hge : m ≤ posicao l'.var (ordemLida f) := by
      by_contra hc
      exact h4 ⟨hm3, by omega, by omega⟩
    exact (mem_take_drop l.var (ordemLida f) hL (m - w) m).mpr ⟨hm1, by omega, hm2⟩

theorem length_primeiraOcorrencia_le :
    ∀ l : List (Fin n), (primeiraOcorrencia l).length ≤ l.length
  | [] => le_rfl
  | v :: l => by
      have h1 := List.length_filter_le (fun w => decide (w ≠ v)) (primeiraOcorrencia l)
      have h2 := length_primeiraOcorrencia_le l
      show ((primeiraOcorrencia l).filter fun w => decide (w ≠ v)).length + 1 ≤ l.length + 1
      omega

theorem length_le_tamanho_clausula : ∀ C : Clausula n, C.length ≤ tamanho (dagClausula C)
  | [] => Nat.zero_le _
  | l :: C => by
      have h := length_le_tamanho_clausula C
      show C.length + 1 ≤ 1 + tamanho (dagClausula C) + 1
      omega

theorem length_letras_le_tamanho :
    ∀ f : CNF n, (letrasDaFormula f).length ≤ tamanho (dagFormula f)
  | [] => Nat.zero_le _
  | C :: f => by
      have h1 := length_letras_le_tamanho f
      have h2 := length_le_tamanho_clausula C
      have h3 : letrasDaFormula (C :: f) = C.map Literal.var ++ letrasDaFormula f := by
        simp only [letrasDaFormula, List.flatMap_cons]
      rw [h3, List.length_append, List.length_map]
      show C.length + (letrasDaFormula f).length ≤
        tamanho (dagClausula C) + tamanho (dagFormula f) + 1
      omega

/-- ★ Em toda fórmula de janela w e em todo prefixo da ordem lida, a tabela do decisor que pula
fica em (2^(2w) + 1)·(2·tamanho do DAG + 1). -/
theorem tabela_na_janela (w : ℕ) (f : CNF n) (hw : JanelaNaOrdemLida w f) (m : ℕ) :
    (iteraPulando ((ordemLida f).take m)
      (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length ≤
        (2 ^ (2 * w) + 1) * (2 * tamanho (dagFormula f) + 1) := by
  have hP : ((ordemLida f).take m).Nodup := (nodup_ordemLida f).sublist (List.take_sublist _ _)
  have h1 := tabela_iteraPulando_subDags ((ordemLida f).take m) _ _ (canon_idem (dagFormula f))
    (inicialDagCanonicoCompactado_nodup _) (limpo_inicialDagCanonicoCompactado _)
  have h2 := subDags_eliminacao_le ((ordemLida f).take m) hP (canon (dagFormula f))
    (canon_idem _) (2 ^ (2 * w) + 1) (fun j _ => by
      have hb := imagem_le f (((ordemLida f).take m).take j) (((ordemLida f).take m).drop j)
        (((ordemLida f).take (j + w)).drop j ++ ((ordemLida f).take m).drop (m - w))
        (borda_da_janela w f hw m j)
      have hlen : (((ordemLida f).take (j + w)).drop j ++
          ((ordemLida f).take m).drop (m - w)).length ≤ 2 * w := by
        simp only [List.length_append, List.length_drop, List.length_take]
        omega
      have hpow := Nat.pow_le_pow_right (show 0 < 2 by norm_num) hlen
      omega)
  have ha : (ordemLida f).length ≤ (letrasDaFormula f).length :=
    length_primeiraOcorrencia_le _
  have hb : ((ordemLida f).take m).length ≤ (ordemLida f).length := by
    rw [List.length_take]
    omega
  have hc := length_letras_le_tamanho f
  have h4 := tamanho_canon (dagFormula f)
  have h5 : (((ordemLida f).take m).length + 1) * (2 ^ (2 * w) + 1) ≤
      (tamanho (dagFormula f) + 1) * (2 ^ (2 * w) + 1) :=
    Nat.mul_le_mul_right _ (by omega)
  have h6 : (2 ^ (2 * w) + 1) * tamanho (canon (dagFormula f)) ≤
      (2 ^ (2 * w) + 1) * tamanho (dagFormula f) := Nat.mul_le_mul_left _ h4
  calc (iteraPulando ((ordemLida f).take m)
        (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length
      ≤ (subDags (eliminaListaCanonica ((ordemLida f).take m) (canon (dagFormula f)))).length :=
        h1
    _ ≤ (((ordemLida f).take m).length + 1) * (2 ^ (2 * w) + 1) +
        (2 ^ (2 * w) + 1) * tamanho (canon (dagFormula f)) := h2
    _ ≤ (tamanho (dagFormula f) + 1) * (2 ^ (2 * w) + 1) +
        (2 ^ (2 * w) + 1) * tamanho (dagFormula f) := Nat.add_le_add h5 h6
    _ = (2 ^ (2 * w) + 1) * (2 * tamanho (dagFormula f) + 1) := by ring

/-! ## 8. Os blocos disjuntos são janelas -/

theorem posicao_lt_length (v : Fin n) : ∀ L : List (Fin n), v ∈ L → posicao v L < L.length := by
  intro L
  induction L with
  | nil => intro h; simp at h
  | cons u L ih =>
      intro h
      by_cases huv : u = v
      · subst huv
        rw [posicao_cons_self]
        exact Nat.succ_pos _
      · rw [posicao_cons_ne u v L huv]
        have hv : v ∈ L := (List.mem_cons.mp h).resolve_left (fun e => huv e.symm)
        have := ih hv
        show posicao v L + 1 < L.length + 1
        omega

theorem posicao_append_of_mem (v : Fin n) (L2 : List (Fin n)) :
    ∀ L1 : List (Fin n), v ∈ L1 → posicao v (L1 ++ L2) = posicao v L1 := by
  intro L1
  induction L1 with
  | nil => intro h; simp at h
  | cons u L1 ih =>
      intro h
      show posicao v (u :: (L1 ++ L2)) = posicao v (u :: L1)
      by_cases huv : u = v
      · subst huv
        rw [posicao_cons_self, posicao_cons_self]
      · rw [posicao_cons_ne u v _ huv, posicao_cons_ne u v _ huv,
          ih ((List.mem_cons.mp h).resolve_left (fun e => huv e.symm))]

theorem posicao_append_of_not_mem (v : Fin n) (L2 : List (Fin n)) :
    ∀ L1 : List (Fin n), v ∉ L1 → posicao v (L1 ++ L2) = L1.length + posicao v L2 := by
  intro L1
  induction L1 with
  | nil =>
      intro _
      show posicao v L2 = 0 + posicao v L2
      omega
  | cons u L1 ih =>
      intro h
      have huv : u ≠ v := fun e => h (List.mem_cons.mpr (Or.inl e.symm))
      have h1 : v ∉ L1 := fun hv => h (List.mem_cons.mpr (Or.inr hv))
      show posicao v (u :: (L1 ++ L2)) = (L1.length + 1) + posicao v L2
      rw [posicao_cons_ne u v _ huv, ih h1]
      omega

theorem janela_dos_blocos (w : ℕ) : ∀ bs : List (CNF n), BlocosDisjuntos bs →
    (∀ B ∈ bs, (ordemLida B).length ≤ w) → ∀ C ∈ bs.flatten,
      ∃ i, ∀ l ∈ C, l.var ∈ ((bs.flatMap ordemLida).take (i + w)).drop i := by
  intro bs
  induction bs with
  | nil =>
      intro _ _ C hC
      simp at hC
  | cons B bs ih =>
      intro hd hw C hC
      have hnd : ((B :: bs).flatMap ordemLida).Nodup := by
        rw [← ordemLida_flatten (B :: bs) hd]
        exact nodup_ordemLida _
      have hdR := disjunto_do_resto B bs hd
      have hM : (B :: bs).flatMap ordemLida = ordemLida B ++ bs.flatMap ordemLida := by
        simp only [List.flatMap_cons]
      rw [List.flatten_cons, List.mem_append] at hC
      rcases hC with hC | hC
      · refine ⟨0, fun l hl => ?_⟩
        have hv : l.var ∈ ordemLida B := (mem_ordemLida B l.var).mpr
          (List.mem_flatMap.mpr ⟨C, hC, List.mem_map.mpr ⟨l, hl, rfl⟩⟩)
        rw [mem_take_drop _ _ hnd, hM, posicao_append_of_mem _ _ _ hv]
        refine ⟨List.mem_append.mpr (Or.inl hv), Nat.zero_le _, ?_⟩
        have h1 := posicao_lt_length _ _ hv
        have h2 := hw B (List.mem_cons.mpr (Or.inl rfl))
        omega
      · have hd' : BlocosDisjuntos bs := (List.pairwise_cons.mp hd).2
        obtain ⟨i, hi⟩ := ih hd' (fun B' hB' => hw B' (List.mem_cons.mpr (Or.inr hB'))) C hC
        refine ⟨(ordemLida B).length + i, fun l hl => ?_⟩
        have hndR : (bs.flatMap ordemLida).Nodup := by
          rw [← ordemLida_flatten bs hd']
          exact nodup_ordemLida _
        obtain ⟨h1, h2, h3⟩ := (mem_take_drop _ _ hndR i (i + w)).mp (hi l hl)
        have hvR : l.var ∈ letrasDaFormula bs.flatten :=
          List.mem_flatMap.mpr ⟨C, hC, List.mem_map.mpr ⟨l, hl, rfl⟩⟩
        have hvB : l.var ∉ ordemLida B := fun h => hdR l.var ((mem_ordemLida B l.var).mp h) hvR
        rw [mem_take_drop _ _ hnd, hM, posicao_append_of_not_mem _ _ _ hvB]
        exact ⟨List.mem_append.mpr (Or.inr h1), by omega, by omega⟩

end Geral

/-! ## 9. A classe da janela na fita -/

/-- A classe das fórmulas cujas cláusulas cabem, cada uma, numa janela de w letras seguidas da
ordem lida da fita (as janelas podem se sobrepor). -/
def ClasseDaJanela (w : ℕ) (f : FormulaCrua) : Prop := JanelaNaOrdemLida w (paraCNF f)

/-- ★ Para cada largura w fixa, na classe da janela, a tabela do decisor que pula tem cota
polinomial (linear) no tamanho da fita, em todos os prefixos da ordem lida. -/
theorem cota_polinomial_na_janela (w : ℕ) : CotaPolinomialPulando (ClasseDaJanela w) := by
  refine ⟨Polynomial.C (4 * (2 ^ (2 * w) + 1)) * Polynomial.X + Polynomial.C (2 ^ (2 * w) + 1),
    ?_⟩
  intro f hf m
  have h := tabela_na_janela w (paraCNF f) hf m
  have ht := tamanho_le_fita f
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X]
  calc (iteraPulando ((ordemLida (paraCNF f)).take m)
        (inicialDagCanonicoCompactado (dagFormula (paraCNF f)))).estado.tabela.length
      ≤ (2 ^ (2 * w) + 1) * (2 * tamanho (dagFormula (paraCNF f)) + 1) := h
    _ ≤ (2 ^ (2 * w) + 1) * (2 * (2 * (codificaSoFormula f).length) + 1) :=
        Nat.mul_le_mul_left _ (by omega)
    _ = 4 * (2 ^ (2 * w) + 1) * (codificaSoFormula f).length + (2 ^ (2 * w) + 1) := by ring

/-- ★ A classe dos blocos de largura w está dentro da classe da janela w: a cota polinomial
da janela vale também na classe dos blocos disjuntos. -/
theorem os_blocos_sao_janelas (w : ℕ) (f : FormulaCrua) (hf : ClasseDosBlocos w f) :
    ClasseDaJanela w f := by
  obtain ⟨bs, hfb, hd, hw⟩ := hf
  show JanelaNaOrdemLida w (paraCNF f)
  rw [hfb]
  show ∀ C ∈ bs.flatten, ∃ i, ∀ l ∈ C, l.var ∈ ((ordemLida bs.flatten).take (i + w)).drop i
  intro C hC
  rw [ordemLida_flatten bs hd]
  exact janela_dos_blocos w bs hd hw C hC

end TGLExt.AJanelaNaOrdemLida
