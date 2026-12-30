import TGLExt.AOrdemLidaDaFita

set_option autoImplicit false

/-!
# Os blocos de largura limitada na ordem lida: a tabela do decisor fica polinomial

Continuação de `AOrdemLidaDaFita`. No decisor (restrição canônica por dentro, compactação), a
letra que nenhuma raiz usa é pulada (`passoPulando`). Com isso o estado fica sempre limpo, com uma
raiz só, e a tabela fica controlada pelo tamanho da eliminação canônica do DAG.

* ★ `decidePulando_e_sat`: o decisor que pula, na ordem lida da fita, é exatamente SAT em toda
  fórmula; `decidePulando_paraCNF`: na entrada crua é `decideSAT`.
* ★ `tabela_pulando_le_tamanho`: em toda fórmula e em toda lista de letras, a tabela do decisor
  que pula é no máximo o tamanho de `eliminaListaCanonica` do DAG ao longo da mesma lista.
* `colapso_do_bloco`: se as letras de um bloco B não aparecem no resto R, eliminar todas as
  letras de B do DAG canônico de B ++ R dá exatamente o DAG canônico de R, ou falso.
* ★ `tamanho_nos_blocos`: numa fórmula em blocos com letras disjuntas, cada bloco com no máximo
  w letras, toda eliminação de um prefixo da ordem lida tem tamanho ≤ 2ʷ·(tamanho do DAG + 2).
* ★ `tabela_nos_blocos`: a mesma cota vale para a tabela do decisor que pula, em todo prefixo.
* ★ `cota_polinomial_nos_blocos w`: para cada largura w fixa, a classe dos blocos de largura w
  tem cota polinomial no tamanho da fita, em todos os prefixos da ordem lida.

Leitura: para cada w fixo, a tabela do decisor na ordem lida fica polinomial no tamanho da fita em
toda fórmula cujos blocos de letras disjuntas têm até w letras (as igualdades são o caso w = 2).
Fora dessa classe a cota 2ʷ cresce com a largura; o tempo do decisor em passos de uma máquina de
fita não está aqui [OPEN], e `AFronteira` em toda fórmula segue [OPEN].
-/

namespace TGLExt.OsBlocosNaOrdemLida

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao
open TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica TGLExt.ATetelestaiNaTM2
open TGLExt.APonteAoTM2
open TGLExt.AOrdemLidaDaFita
open TGLExt.RestricaoInternaCanonica (passoValidoCompactadoInterno
  leituraPendente_passoVariavelCanonicoInternoCompactado inicialDagCanonicoCompactado
  leitura_inicialDagCanonicoCompactado)
open TGLExt.NodupCanonica (inicialDagCanonicoCompactado_nodup
  passoVariavelCanonicoInternoCompactado_nodup)
open TGLExt.EstadosLimposIsomorfos (LimpoEm limpo_inicialDagCanonicoCompactado
  limpo_passo_interno)
open TGLExt.CotaOrdemIntercalada (TemFolha usaVariavel_de_temFolha
  tabela_limpo_canon_le_tamanho)
open TGLExt.RecorrenciaParDAG (eCanon_falso_l eCanon_falso_r eCanon_verd_l eCanon_verd_r
  eCanon_self ouCanon_verd_l ouCanon_verd_r ouCanon_falso_l ouCanon_falso_r ouCanon_self
  eCanon_ne ouCanon_ne canon_restringe_eCanon canon_restringe_ouCanon)
open TGLExt.CanonNormalForma (canon_idem canon_eCanon canon_ouCanon)
open TGLExt.CotaInicialLimpa (pesoCNF tamanho_dagFormula)

section Geral

variable {n : ℕ}

/-! ## 1. O decisor que pula as letras ausentes -/

/-- Um passo do decisor, pulado quando nenhuma raiz usa a letra. -/
def passoPulando (s : EstadoValido n) (v : Fin n) : EstadoValido n :=
  if s.estado.raizes.any (fun r => usaVariavel s.estado.tabela v r) then
    passoValidoCompactadoInterno s v
  else s

/-- A iteração do passo que pula. -/
def iteraPulando : List (Fin n) → EstadoValido n → EstadoValido n
  | [], s => s
  | v :: vs, s => iteraPulando vs (passoPulando s v)

theorem leitura_sem_uso (s : EstadoValido n) (v : Fin n)
    (h : ∀ r ∈ s.estado.raizes, usaVariavel s.estado.tabela v r = false)
    (x : Fin n → Bool) (b : Bool) :
    leituraPendente s.estado (Function.update x v b) = leituraPendente s.estado x := by
  unfold leituraPendente avaliaPendente avaliaRaizesCom
  apply all_eq_of_pointwise
  intro r hr
  have hlt := s.estado.hb r hr
  show (avaliaID s.estado.tabela (Function.update x v b) (s.estado.tabela.length + 1) r).getD
      false = (avaliaID s.estado.tabela x (s.estado.tabela.length + 1) r).getD false
  rw [avaliaID_usaVariavel_false s.estado.tabela s.valida v r hlt (h r hr) x b _ (by omega)]

theorem leitura_passoPulando (s : EstadoValido n) (v : Fin n) (y : Fin n → Bool) :
    leituraPendente (passoPulando s v).estado y = true ↔
      ∃ b, leituraPendente s.estado (Function.update y v b) = true := by
  unfold passoPulando
  split
  · exact leituraPendente_passoVariavelCanonicoInternoCompactado s.estado s.valida v y
  · rename_i hn
    have h : ∀ r ∈ s.estado.raizes, usaVariavel s.estado.tabela v r = false := by
      intro r hr
      by_contra hc
      exact hn (List.any_eq_true.mpr ⟨r, hr, by simpa using hc⟩)
    constructor
    · intro hy
      refine ⟨y v, ?_⟩
      rw [Function.update_eq_self]
      exact hy
    · rintro ⟨b, hb⟩
      rwa [leitura_sem_uso s v h y b] at hb

theorem leitura_iteraPulando (vs : List (Fin n)) (s : EstadoValido n) (x : Fin n → Bool) :
    leituraPendente (iteraPulando vs s).estado x = true ↔
      ∃ y, concordaFora vs x y ∧ leituraPendente s.estado y = true := by
  induction vs generalizing s x with
  | nil =>
      constructor
      · intro h
        exact ⟨x, fun _ _ => rfl, h⟩
      · rintro ⟨y, h, hy⟩
        have hyx : y = x := funext fun i => h i (by simp)
        rw [hyx] at hy
        exact hy
  | cons i is ih =>
      show leituraPendente (iteraPulando is (passoPulando s i)).estado x = true ↔ _
      rw [ih]
      simp_rw [leitura_passoPulando]
      constructor
      · rintro ⟨y, hy, b, hb⟩
        refine ⟨Function.update y i b, ?_, hb⟩
        intro j hj
        simp only [List.mem_cons, not_or] at hj
        rw [Function.update_of_ne hj.1]
        exact hy j hj.2
      · rintro ⟨z, hz, hzav⟩
        refine ⟨Function.update z i (x i), ?_, z i, ?_⟩
        · intro j hj
          by_cases hji : j = i
          · rw [hji, Function.update_self]
          · rw [Function.update_of_ne hji]
            exact hz j (by simp [hji, hj])
        · rw [Function.update_idem, Function.update_eq_self]
          exact hzav

/-- O decisor que pula, na ordem lida da fita. -/
def decidePulando (f : CNF n) : Bool :=
  leituraPendente (iteraPulando (ordemLida f)
    (inicialDagCanonicoCompactado (dagFormula f))).estado (fun _ => false)

/-- ★ O decisor que pula, na ordem lida, é exatamente SAT, em toda fórmula. -/
theorem decidePulando_e_sat (f : CNF n) : decidePulando f = true ↔ SAT f := by
  unfold decidePulando
  rw [leitura_iteraPulando]
  constructor
  · rintro ⟨y, -, hy⟩
    exact (dagFormula_sat f).mp ⟨y, (leitura_inicialDagCanonicoCompactado _ y).mp hy⟩
  · intro h
    obtain ⟨y, hy⟩ := (dagFormula_sat f).mpr h
    refine ⟨fun i => if i ∈ ordemLida f then y i else false, ?_, ?_⟩
    · intro i hi
      show (if i ∈ ordemLida f then y i else false) = false
      exact if_neg hi
    · refine (leitura_inicialDagCanonicoCompactado _ _).mpr ?_
      have hc : ∀ v ∈ letrasDaFormula f,
          (fun i => if i ∈ ordemLida f then y i else false) v = y v := fun v hv => by
        show (if v ∈ ordemLida f then y v else false) = y v
        exact if_pos ((mem_ordemLida f v).mpr hv)
      exact (avalia_dagFormula_congr f _ y hc).trans hy

/-! ## 2. A tabela do decisor que pula é o tamanho da eliminação canônica -/

theorem restringe_sem_folha (v : Fin n) (b : Bool) (d : Dag n) (h : ¬ TemFolha v d) :
    restringe v b d = d := by
  induction d with
  | falso => rfl
  | verdadeiro => rfl
  | letra l =>
      have hl : l.var ≠ v := h
      simp only [restringe, if_neg hl]
  | e a c iha ihc =>
      have h' : ¬ TemFolha v a ∧ ¬ TemFolha v c := not_or.mp h
      show Dag.e (restringe v b a) (restringe v b c) = Dag.e a c
      rw [iha h'.1, ihc h'.2]
  | ou a c iha ihc =>
      have h' : ¬ TemFolha v a ∧ ¬ TemFolha v c := not_or.mp h
      show Dag.ou (restringe v b a) (restringe v b c) = Dag.ou a c
      rw [iha h'.1, ihc h'.2]

theorem eliminaCanon_sem_folha (v : Fin n) (d : Dag n) (hc : canon d = d)
    (h : ¬ TemFolha v d) : eliminaCanon v d = d := by
  show ouCanon (canon (restringe v false d)) (canon (restringe v true d)) = d
  rw [restringe_sem_folha v false d h, restringe_sem_folha v true d h, hc, ouCanon_self]

/-- Ao longo do decisor que pula, a tabela de um estado limpo fica no tamanho da eliminação
canônica do seu DAG. -/
theorem tabela_iteraPulando (vs : List (Fin n)) : ∀ (S : EstadoValido n) (T : Dag n),
    canon T = T → S.estado.tabela.Nodup → LimpoEm S.estado S.valida T →
      (iteraPulando vs S).estado.tabela.length ≤ tamanho (eliminaListaCanonica vs T) := by
  induction vs with
  | nil =>
      intro S T hc hn hS
      have hS' : LimpoEm S.estado S.valida (canon T) := by
        rw [hc]
        exact hS
      exact tabela_limpo_canon_le_tamanho T S.valida hn hS'
  | cons v vs ih =>
      intro S T hc hn hS
      obtain ⟨hRA, hfA, -⟩ := Classical.choose_spec hS
      have hany : (S.estado.raizes.any fun r => usaVariavel S.estado.tabela v r) =
          usaVariavel S.estado.tabela v (Classical.choose hS) := by
        have h1 := congrArg (fun l : List ℕ => l.any fun r => usaVariavel S.estado.tabela v r) hRA
        simp only [List.any_cons, List.any_nil, Bool.or_false] at h1
        exact h1
      show (iteraPulando vs (passoPulando S v)).estado.tabela.length ≤
        tamanho (eliminaListaCanonica vs (eliminaCanon v T))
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

/-- ★ Em toda fórmula e em toda lista de letras, a tabela do decisor que pula fica no tamanho da
eliminação canônica do DAG ao longo da mesma lista. -/
theorem tabela_pulando_le_tamanho (f : CNF n) (vs : List (Fin n)) :
    (iteraPulando vs (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length ≤
      tamanho (eliminaListaCanonica vs (canon (dagFormula f))) :=
  tabela_iteraPulando vs _ _ (canon_idem _) (inicialDagCanonicoCompactado_nodup _)
    (limpo_inicialDagCanonicoCompactado _)

/-! ## 3. Folhas: restringir, canonizar e eliminar não criam letras -/

theorem temFolha_restringe (u v : Fin n) (b : Bool) (d : Dag n)
    (h : TemFolha u (restringe v b d)) : TemFolha u d ∧ u ≠ v := by
  induction d with
  | falso => exact (h : False).elim
  | verdadeiro => exact (h : False).elim
  | letra l =>
      by_cases hl : l.var = v
      · by_cases hb : b = l.pos
        · simp only [restringe, if_pos hl, if_pos hb] at h
          exact (h : False).elim
        · simp only [restringe, if_pos hl, if_neg hb] at h
          exact (h : False).elim
      · simp only [restringe, if_neg hl] at h
        have he : l.var = u := h
        exact ⟨h, fun huv => hl (he.trans huv)⟩
  | e a c iha ihc =>
      rcases (h : TemFolha u (restringe v b a) ∨ TemFolha u (restringe v b c)) with h' | h'
      · exact ⟨Or.inl (iha h').1, (iha h').2⟩
      · exact ⟨Or.inr (ihc h').1, (ihc h').2⟩
  | ou a c iha ihc =>
      rcases (h : TemFolha u (restringe v b a) ∨ TemFolha u (restringe v b c)) with h' | h'
      · exact ⟨Or.inl (iha h').1, (iha h').2⟩
      · exact ⟨Or.inr (ihc h').1, (ihc h').2⟩

theorem temFolha_eCanon (u : Fin n) (a b : Dag n) (h : TemFolha u (eCanon a b)) :
    TemFolha u a ∨ TemFolha u b := by
  by_cases hA0 : a = .falso
  · subst hA0
    rw [eCanon_falso_l] at h
    exact (h : False).elim
  by_cases hB0 : b = .falso
  · subst hB0
    rw [eCanon_falso_r] at h
    exact (h : False).elim
  by_cases hA1 : a = .verdadeiro
  · subst hA1
    rw [eCanon_verd_l] at h
    exact Or.inr h
  by_cases hB1 : b = .verdadeiro
  · subst hB1
    rw [eCanon_verd_r] at h
    exact Or.inl h
  by_cases hAB : a = b
  · subst hAB
    rw [eCanon_self] at h
    exact Or.inl h
  rw [eCanon_ne a b hA0 hA1 hB0 hB1 hAB] at h
  exact h

theorem temFolha_ouCanon (u : Fin n) (a b : Dag n) (h : TemFolha u (ouCanon a b)) :
    TemFolha u a ∨ TemFolha u b := by
  by_cases hA1 : a = .verdadeiro
  · subst hA1
    rw [ouCanon_verd_l] at h
    exact (h : False).elim
  by_cases hB1 : b = .verdadeiro
  · subst hB1
    rw [ouCanon_verd_r] at h
    exact (h : False).elim
  by_cases hA0 : a = .falso
  · subst hA0
    rw [ouCanon_falso_l] at h
    exact Or.inr h
  by_cases hB0 : b = .falso
  · subst hB0
    rw [ouCanon_falso_r] at h
    exact Or.inl h
  by_cases hAB : a = b
  · subst hAB
    rw [ouCanon_self] at h
    exact Or.inl h
  rw [ouCanon_ne a b hA0 hA1 hB0 hB1 hAB] at h
  exact h

theorem temFolha_canon (u : Fin n) (d : Dag n) (h : TemFolha u (canon d)) : TemFolha u d := by
  induction d with
  | falso => exact h
  | verdadeiro => exact h
  | letra l => exact h
  | e a c iha ihc =>
      rcases temFolha_eCanon u (canon a) (canon c) h with h' | h'
      · exact Or.inl (iha h')
      · exact Or.inr (ihc h')
  | ou a c iha ihc =>
      rcases temFolha_ouCanon u (canon a) (canon c) h with h' | h'
      · exact Or.inl (iha h')
      · exact Or.inr (ihc h')

theorem temFolha_eliminaCanon (u v : Fin n) (d : Dag n) (h : TemFolha u (eliminaCanon v d)) :
    TemFolha u d ∧ u ≠ v := by
  have h' : TemFolha u (elimina v d) := temFolha_canon u _ h
  rcases (h' : TemFolha u (restringe v false d) ∨ TemFolha u (restringe v true d))
    with h'' | h''
  · exact temFolha_restringe u v false d h''
  · exact temFolha_restringe u v true d h''

theorem sem_folha_eliminaListaCanonica (u : Fin n) : ∀ (P : List (Fin n)) (d : Dag n),
    ¬ TemFolha u d → ¬ TemFolha u (eliminaListaCanonica P d)
  | [], _, h => h
  | v :: P, d, h =>
      sem_folha_eliminaListaCanonica u P _ fun h' => h (temFolha_eliminaCanon u v d h').1

theorem sem_folha_eliminada (u : Fin n) : ∀ (P : List (Fin n)), u ∈ P → ∀ (d : Dag n),
    ¬ TemFolha u (eliminaListaCanonica P d)
  | [], hu, _ => absurd hu (by simp)
  | v :: P, hu, d => by
      by_cases huP : u ∈ P
      · exact sem_folha_eliminada u P huP _
      · have huv : u = v := by
          rcases List.mem_cons.mp hu with h | h
          · exact h
          · exact absurd h huP
        subst huv
        exact sem_folha_eliminaListaCanonica u P _ fun h => (temFolha_eliminaCanon u u d h).2 rfl

theorem eliminaListaCanonica_falso (P : List (Fin n)) :
    eliminaListaCanonica P (Dag.falso : Dag n) = .falso := by
  induction P with
  | nil => rfl
  | cons v P ih =>
      show eliminaListaCanonica P (eliminaCanon v .falso) = .falso
      rw [eliminaCanon_sem_folha v .falso rfl id]
      exact ih

/-! ## 4. O colapso de um bloco -/

/-- As letras de c estão em V. -/
abbrev LetrasEm (V : Fin n → Prop) (c : Dag n) : Prop := ∀ u, TemFolha u c → V u

/-- Termos feitos do resto X por conjunções canônicas com termos nas letras V e disjunções. -/
inductive Forma (V : Fin n → Prop) (X : Dag n) : Dag n → Prop
  | base : Forma V X X
  | falso : Forma V X .falso
  | e {c F : Dag n} : canon c = c → LetrasEm V c → Forma V X F → Forma V X (eCanon c F)
  | ou {F G : Dag n} : Forma V X F → Forma V X G → Forma V X (ouCanon F G)

theorem canon_de_forma {V : Fin n → Prop} {X T : Dag n} (hX : canon X = X)
    (h : Forma V X T) : canon T = T := by
  induction h with
  | base => exact hX
  | falso => rfl
  | @e c F hc _ _ ihF => rw [canon_eCanon, hc, ihF]
  | @ou F G _ _ ihF ihG => rw [canon_ouCanon, ihF, ihG]

theorem forma_restringe {V : Fin n → Prop} {X : Dag n} (hX : canon X = X) (v : Fin n)
    (hXv : ¬ TemFolha v X) (b : Bool) {T : Dag n} (h : Forma V X T) :
    Forma V X (canon (restringe v b T)) := by
  induction h with
  | base =>
      rw [restringe_sem_folha v b X hXv, hX]
      exact Forma.base
  | falso => exact Forma.falso
  | @e c F _ hL _ ihF =>
      rw [canon_restringe_eCanon]
      exact Forma.e (canon_idem _)
        (fun u hu => hL u (temFolha_restringe u v b c (temFolha_canon u _ hu)).1) ihF
  | @ou F G _ _ ihF ihG =>
      rw [canon_restringe_ouCanon]
      exact Forma.ou ihF ihG

theorem forma_eliminaCanon {V : Fin n → Prop} {X : Dag n} (hX : canon X = X) (v : Fin n)
    (hXv : ¬ TemFolha v X) {T : Dag n} (h : Forma V X T) : Forma V X (eliminaCanon v T) := by
  show Forma V X (ouCanon (canon (restringe v false T)) (canon (restringe v true T)))
  exact Forma.ou (forma_restringe hX v hXv false h) (forma_restringe hX v hXv true h)

theorem forma_eliminaListaCanonica {V : Fin n → Prop} {X : Dag n} (hX : canon X = X)
    (hXV : ∀ u, V u → ¬ TemFolha u X) : ∀ (P : List (Fin n)), (∀ v ∈ P, V v) →
      ∀ (T : Dag n), Forma V X T → Forma V X (eliminaListaCanonica P T)
  | [], _, _, h => h
  | v :: P, hP, _, h =>
      forma_eliminaListaCanonica hX hXV P (fun u hu => hP u (by simp [hu])) _
        (forma_eliminaCanon hX v (hXV v (hP v (by simp))) h)

theorem constante_de_sem_letras (c : Dag n) :
    canon c = c → (∀ u, ¬ TemFolha u c) → c = .verdadeiro ∨ c = .falso := by
  induction c with
  | falso => intro _ _; exact Or.inr rfl
  | verdadeiro => intro _ _; exact Or.inl rfl
  | letra l => intro _ h; exact absurd (rfl : l.var = l.var) (h l.var)
  | e a b iha _ =>
      intro hc h
      exfalso
      have ha : ∀ u, ¬ TemFolha u a := fun u hu => h u (Or.inl hu)
      have hc' : eCanon (canon a) (canon b) = .e a b := hc
      have hta := tamanho_canon a
      have htb := tamanho_canon b
      by_cases hA0 : canon a = .falso
      · rw [hA0, eCanon_falso_l] at hc'
        cases hc'
      by_cases hB0 : canon b = .falso
      · rw [hB0, eCanon_falso_r] at hc'
        cases hc'
      by_cases hA1 : canon a = .verdadeiro
      · rw [hA1, eCanon_verd_l] at hc'
        have h2 := congrArg tamanho hc'
        simp only [tamanho] at h2
        omega
      by_cases hB1 : canon b = .verdadeiro
      · rw [hB1, eCanon_verd_r] at hc'
        have h2 := congrArg tamanho hc'
        simp only [tamanho] at h2
        omega
      by_cases hAB : canon a = canon b
      · rw [hAB, eCanon_self] at hc'
        have h2 := congrArg tamanho hc'
        simp only [tamanho] at h2
        omega
      rw [eCanon_ne _ _ hA0 hA1 hB0 hB1 hAB] at hc'
      obtain ⟨ha', -⟩ := Dag.e.inj hc'
      rcases iha ha' ha with h1 | h1
      · exact hA1 (ha'.trans h1)
      · exact hA0 (ha'.trans h1)
  | ou a b iha _ =>
      intro hc h
      exfalso
      have ha : ∀ u, ¬ TemFolha u a := fun u hu => h u (Or.inl hu)
      have hc' : ouCanon (canon a) (canon b) = .ou a b := hc
      have hta := tamanho_canon a
      have htb := tamanho_canon b
      by_cases hA1 : canon a = .verdadeiro
      · rw [hA1, ouCanon_verd_l] at hc'
        cases hc'
      by_cases hB1 : canon b = .verdadeiro
      · rw [hB1, ouCanon_verd_r] at hc'
        cases hc'
      by_cases hA0 : canon a = .falso
      · rw [hA0, ouCanon_falso_l] at hc'
        have h2 := congrArg tamanho hc'
        simp only [tamanho] at h2
        omega
      by_cases hB0 : canon b = .falso
      · rw [hB0, ouCanon_falso_r] at hc'
        have h2 := congrArg tamanho hc'
        simp only [tamanho] at h2
        omega
      by_cases hAB : canon a = canon b
      · rw [hAB, ouCanon_self] at hc'
        have h2 := congrArg tamanho hc'
        simp only [tamanho] at h2
        omega
      rw [ouCanon_ne _ _ hA0 hA1 hB0 hB1 hAB] at hc'
      obtain ⟨ha', -⟩ := Dag.ou.inj hc'
      rcases iha ha' ha with h1 | h1
      · exact hA1 (ha'.trans h1)
      · exact hA0 (ha'.trans h1)

theorem colapso_de_forma {V : Fin n → Prop} {X : Dag n} {T : Dag n} (h : Forma V X T) :
    (∀ u, V u → ¬ TemFolha u T) → T = X ∨ T = .falso := by
  induction h with
  | base => intro _; exact Or.inl rfl
  | falso => intro _; exact Or.inr rfl
  | @e c F hc hL _ ihF =>
      intro hT
      by_cases hc0 : c = .falso
      · rw [hc0, eCanon_falso_l]
        exact Or.inr rfl
      by_cases hF0 : F = .falso
      · rw [hF0, eCanon_falso_r]
        exact Or.inr rfl
      by_cases hc1 : c = .verdadeiro
      · rw [hc1, eCanon_verd_l] at hT ⊢
        exact ihF hT
      by_cases hF1 : F = .verdadeiro
      · rw [hF1, eCanon_verd_r] at hT ⊢
        rcases constante_de_sem_letras c hc (fun u hu => hT u (hL u hu) hu) with h1 | h1
        · exact absurd h1 hc1
        · exact Or.inr h1
      by_cases hcF : c = F
      · rw [hcF, eCanon_self] at hT ⊢
        exact ihF hT
      rw [eCanon_ne c F hc0 hc1 hF0 hF1 hcF] at hT
      exfalso
      rcases constante_de_sem_letras c hc (fun u hu => hT u (hL u hu) (Or.inl hu)) with h1 | h1
      · exact hc1 h1
      · exact hc0 h1
  | @ou F G _ _ ihF ihG =>
      intro hT
      by_cases hF1 : F = .verdadeiro
      · rw [hF1, ouCanon_verd_l]
        rcases ihF (fun u _ hu => by rw [hF1] at hu; exact (hu : False)) with h1 | h1
        · exact Or.inl (hF1.symm.trans h1)
        · rw [hF1] at h1
          cases h1
      by_cases hG1 : G = .verdadeiro
      · rw [hG1, ouCanon_verd_r]
        rcases ihG (fun u _ hu => by rw [hG1] at hu; exact (hu : False)) with h1 | h1
        · exact Or.inl (hG1.symm.trans h1)
        · rw [hG1] at h1
          cases h1
      by_cases hF0 : F = .falso
      · rw [hF0, ouCanon_falso_l] at hT ⊢
        exact ihG hT
      by_cases hG0 : G = .falso
      · rw [hG0, ouCanon_falso_r] at hT ⊢
        exact ihF hT
      by_cases hFG : F = G
      · rw [hFG, ouCanon_self] at hT ⊢
        exact ihG hT
      rw [ouCanon_ne F G hF0 hF1 hG0 hG1 hFG] at hT
      exfalso
      rcases ihF (fun u hu h' => hT u hu (Or.inl h')) with h1 | h1
      · rcases ihG (fun u hu h' => hT u hu (Or.inr h')) with h2 | h2
        · exact hFG (h1.trans h2.symm)
        · exact hG0 h2
      · exact hF0 h1

theorem letras_cauda (C : Clausula n) (f : CNF n) (v : Fin n) (hv : v ∈ letrasDaFormula f) :
    v ∈ letrasDaFormula (C :: f) := by
  obtain ⟨C', hC', hv'⟩ := List.mem_flatMap.mp hv
  exact List.mem_flatMap.mpr ⟨C', by simp [hC'], hv'⟩

theorem folha_dagClausula (u : Fin n) (C : Clausula n) (h : TemFolha u (dagClausula C)) :
    ∃ l ∈ C, l.var = u := by
  induction C with
  | nil => exact (h : False).elim
  | cons l C ih =>
      rcases (h : l.var = u ∨ TemFolha u (dagClausula C)) with h' | h'
      · exact ⟨l, by simp, h'⟩
      · obtain ⟨l', hl', he⟩ := ih h'
        exact ⟨l', by simp [hl'], he⟩

theorem folha_dagFormula (u : Fin n) (f : CNF n) (h : TemFolha u (dagFormula f)) :
    u ∈ letrasDaFormula f := by
  induction f with
  | nil => exact (h : False).elim
  | cons C f ih =>
      rcases (h : TemFolha u (dagClausula C) ∨ TemFolha u (dagFormula f)) with h' | h'
      · obtain ⟨l, hl, he⟩ := folha_dagClausula u C h'
        exact List.mem_flatMap.mpr ⟨C, by simp, List.mem_map.mpr ⟨l, hl, he⟩⟩
      · exact letras_cauda C f u (ih h')

theorem forma_inicial (B R : CNF n) :
    Forma (fun u => u ∈ letrasDaFormula B) (canon (dagFormula R))
      (canon (dagFormula (B ++ R))) := by
  induction B with
  | nil => exact Forma.base
  | cons C B ih =>
      show Forma _ _ (eCanon (canon (dagClausula C)) (canon (dagFormula (B ++ R))))
      refine Forma.e (canon_idem _) ?_ ?_
      · intro u hu
        obtain ⟨l, hl, he⟩ := folha_dagClausula u C (temFolha_canon u _ hu)
        exact List.mem_flatMap.mpr ⟨C, by simp, List.mem_map.mpr ⟨l, hl, he⟩⟩
      · have hmono : ∀ T, Forma (fun u => u ∈ letrasDaFormula B) (canon (dagFormula R)) T →
            Forma (fun u => u ∈ letrasDaFormula (C :: B)) (canon (dagFormula R)) T := by
          intro T hT
          induction hT with
          | base => exact Forma.base
          | falso => exact Forma.falso
          | @e c F hc hL _ ihF =>
              exact Forma.e hc (fun u hu => letras_cauda C B u (hL u hu)) ihF
          | @ou F G _ _ ihF ihG => exact Forma.ou ihF ihG
        exact hmono _ ih

/-- O colapso de um bloco: eliminar todas as letras de B do DAG canônico de B ++ R, quando
elas não aparecem em R, dá o DAG canônico de R ou falso. -/
theorem colapso_do_bloco (B R : CNF n)
    (hdisj : ∀ u ∈ letrasDaFormula B, u ∉ letrasDaFormula R) :
    eliminaListaCanonica (ordemLida B) (canon (dagFormula (B ++ R))) = canon (dagFormula R) ∨
      eliminaListaCanonica (ordemLida B) (canon (dagFormula (B ++ R))) = .falso := by
  have hX : canon (canon (dagFormula R)) = canon (dagFormula R) := canon_idem _
  have hXV : ∀ u, u ∈ letrasDaFormula B → ¬ TemFolha u (canon (dagFormula R)) :=
    fun u hu h => hdisj u hu (folha_dagFormula u R (temFolha_canon u _ h))
  have hF := forma_eliminaListaCanonica hX hXV (ordemLida B)
    (fun v hv => (mem_ordemLida B v).mp hv) _ (forma_inicial B R)
  exact colapso_de_forma hF fun u hu =>
    sem_folha_eliminada u (ordemLida B) ((mem_ordemLida B u).mpr hu) _

/-! ## 5. Fórmulas em blocos: a cota 2ʷ·(tamanho + 1) -/

theorem take_append_geral {α : Type} (l1 l2 : List α) (m : ℕ) :
    (l1 ++ l2).take m = l1.take m ++ l2.take (m - l1.length) := by
  induction l1 generalizing m with
  | nil => simp
  | cons a l1 ih =>
      cases m with
      | zero => simp
      | succ m =>
          show a :: (l1 ++ l2).take m = a :: (l1.take m ++ l2.take (m + 1 - (l1.length + 1)))
          rw [ih, Nat.add_sub_add_right]

theorem eliminaListaCanonica_append (P Q : List (Fin n)) (d : Dag n) :
    eliminaListaCanonica (P ++ Q) d = eliminaListaCanonica Q (eliminaListaCanonica P d) := by
  induction P generalizing d with
  | nil => rfl
  | cons v P ih => exact ih (eliminaCanon v d)

theorem primeiraOcorrencia_append (l1 l2 : List (Fin n)) (h : ∀ u ∈ l1, u ∉ l2) :
    primeiraOcorrencia (l1 ++ l2) = primeiraOcorrencia l1 ++ primeiraOcorrencia l2 := by
  induction l1 with
  | nil => rfl
  | cons v l1 ih =>
      have hv : v ∉ l2 := h v (by simp)
      have h2 : (primeiraOcorrencia l2).filter (fun w => decide (w ≠ v)) =
          primeiraOcorrencia l2 :=
        List.filter_eq_self.mpr fun a ha => decide_eq_true fun he =>
          hv (by rw [← he]; exact (mem_primeiraOcorrencia l2 a).mp ha)
      show v :: (primeiraOcorrencia (l1 ++ l2)).filter (fun w => decide (w ≠ v)) =
        v :: ((primeiraOcorrencia l1).filter (fun w => decide (w ≠ v)) ++ primeiraOcorrencia l2)
      rw [ih (fun u hu => h u (by simp [hu])), List.filter_append, h2]

theorem letras_append (B R : CNF n) :
    letrasDaFormula (B ++ R) = letrasDaFormula B ++ letrasDaFormula R := by
  simp only [letrasDaFormula, List.flatMap_append]

/-- Blocos com letras disjuntas, dois a dois. -/
abbrev BlocosDisjuntos (bs : List (CNF n)) : Prop :=
  bs.Pairwise fun B B' => ∀ u ∈ letrasDaFormula B, u ∉ letrasDaFormula B'

theorem letras_flatten (bs : List (CNF n)) (u : Fin n) (hu : u ∈ letrasDaFormula bs.flatten) :
    ∃ B ∈ bs, u ∈ letrasDaFormula B := by
  induction bs with
  | nil => exact absurd hu (by simp [letrasDaFormula])
  | cons B bs ih =>
      rw [List.flatten_cons, letras_append, List.mem_append] at hu
      rcases hu with hu | hu
      · exact ⟨B, by simp, hu⟩
      · obtain ⟨B', hB', hu'⟩ := ih hu
        exact ⟨B', by simp [hB'], hu'⟩

theorem disjunto_do_resto (B : CNF n) (bs : List (CNF n)) (h : BlocosDisjuntos (B :: bs)) :
    ∀ u ∈ letrasDaFormula B, u ∉ letrasDaFormula bs.flatten := by
  intro u hu hu'
  obtain ⟨B', hB', hu''⟩ := letras_flatten bs u hu'
  exact (List.pairwise_cons.mp h).1 B' hB' u hu hu''

theorem ordemLida_flatten (bs : List (CNF n)) (h : BlocosDisjuntos bs) :
    ordemLida bs.flatten = bs.flatMap ordemLida := by
  induction bs with
  | nil => rfl
  | cons B bs ih =>
      show primeiraOcorrencia (letrasDaFormula (B ++ bs.flatten)) =
        ordemLida B ++ bs.flatMap ordemLida
      rw [letras_append, primeiraOcorrencia_append _ _ (disjunto_do_resto B bs h)]
      exact congrArg (fun l => ordemLida B ++ l) (ih (List.pairwise_cons.mp h).2)

theorem tamanho_dagFormula_append_ge (B R : CNF n) :
    tamanho (dagFormula R) ≤ tamanho (dagFormula (B ++ R)) := by
  induction B with
  | nil => exact le_rfl
  | cons C B ih =>
      show tamanho (dagFormula R) ≤ tamanho (dagClausula C) + tamanho (dagFormula (B ++ R)) + 1
      omega

theorem tamanho_le_de_ou (T X : Dag n) (h : T = X ∨ T = .falso) :
    tamanho T ≤ tamanho X + 1 := by
  rcases h with h | h
  · rw [h]
    omega
  · rw [h]
    show 1 ≤ tamanho X + 1
    omega

/-- ★ Numa fórmula em blocos de letras disjuntas, cada bloco com até w letras, toda eliminação
canônica de um prefixo da ordem lida tem tamanho ≤ 2ʷ·(tamanho do DAG + 2). -/
theorem tamanho_nos_blocos (w : ℕ) : ∀ (bs : List (CNF n)), BlocosDisjuntos bs →
    (∀ B ∈ bs, (ordemLida B).length ≤ w) → ∀ (T : Dag n),
      (T = canon (dagFormula bs.flatten) ∨ T = .falso) → ∀ m : ℕ,
        tamanho (eliminaListaCanonica ((bs.flatMap ordemLida).take m) T) ≤
          2 ^ w * (tamanho (dagFormula bs.flatten) + 2) := by
  intro bs
  induction bs with
  | nil =>
      intro _ _ T hT m
      have hT' : tamanho T ≤ tamanho (dagFormula ([] : List (CNF n)).flatten) + 1 := by
        have h1 := tamanho_le_de_ou T _ hT
        have h2 := tamanho_canon (dagFormula ([] : List (CNF n)).flatten)
        omega
      have h3 : tamanho (dagFormula ([] : List (CNF n)).flatten) + 2 ≤
          2 ^ w * (tamanho (dagFormula ([] : List (CNF n)).flatten) + 2) :=
        Nat.le_mul_of_pos_left _ (by positivity)
      show tamanho (eliminaListaCanonica (List.take m []) T) ≤ _
      rw [List.take_nil]
      show tamanho T ≤ _
      omega
  | cons B bs ih =>
      intro hd hw T hT m
      have hB := hw B (by simp)
      have hdR := disjunto_do_resto B bs hd
      have hge := tamanho_dagFormula_append_ge B bs.flatten
      have hflat : (B :: bs).flatten = B ++ bs.flatten := List.flatten_cons
      rw [hflat] at hT ⊢
      rw [List.flatMap_cons, take_append_geral, eliminaListaCanonica_append]
      by_cases hm : m ≤ (ordemLida B).length
      · have h0 : m - (ordemLida B).length = 0 := by omega
        rw [h0, List.take_zero]
        show tamanho (eliminaListaCanonica ((ordemLida B).take m) T) ≤ _
        have h1 := tamanho_eliminaListaCanonica ((ordemLida B).take m) T
        have h2 := tamanho_le_de_ou T _ hT
        have h3 := tamanho_canon (dagFormula (B ++ bs.flatten))
        have hlen : ((ordemLida B).take m).length ≤ w := by
          rw [List.length_take]
          omega
        have hpow : 2 ^ ((ordemLida B).take m).length ≤ 2 ^ w :=
          Nat.pow_le_pow_right (by norm_num) hlen
        calc tamanho (eliminaListaCanonica ((ordemLida B).take m) T)
            ≤ 2 ^ ((ordemLida B).take m).length * (tamanho T + 1) := h1
          _ ≤ 2 ^ w * (tamanho (dagFormula (B ++ bs.flatten)) + 2) := by
              apply Nat.mul_le_mul hpow
              omega
      · rw [List.take_of_length_le (show (ordemLida B).length ≤ m by omega)]
        have hcol : eliminaListaCanonica (ordemLida B) T = canon (dagFormula bs.flatten) ∨
            eliminaListaCanonica (ordemLida B) T = .falso := by
          rcases hT with hT | hT
          · rw [hT]
            exact colapso_do_bloco B bs.flatten hdR
          · rw [hT, eliminaListaCanonica_falso]
            exact Or.inr rfl
        have hrec := ih (List.pairwise_cons.mp hd).2 (fun B' hB' => hw B' (by simp [hB']))
          _ hcol (m - (ordemLida B).length)
        refine le_trans hrec ?_
        apply Nat.mul_le_mul le_rfl
        omega

/-- ★ A mesma cota para a tabela do decisor que pula, em todo prefixo da ordem lida. -/
theorem tabela_nos_blocos (w : ℕ) (bs : List (CNF n)) (hd : BlocosDisjuntos bs)
    (hw : ∀ B ∈ bs, (ordemLida B).length ≤ w) (m : ℕ) :
    (iteraPulando ((ordemLida bs.flatten).take m)
      (inicialDagCanonicoCompactado (dagFormula bs.flatten))).estado.tabela.length ≤
        2 ^ w * (tamanho (dagFormula bs.flatten) + 2) := by
  have h1 := tabela_pulando_le_tamanho bs.flatten ((ordemLida bs.flatten).take m)
  rw [ordemLida_flatten bs hd] at h1 ⊢
  exact le_trans h1 (tamanho_nos_blocos w bs hd hw _ (Or.inl rfl) m)

end Geral

/-! ## 6. A classe dos blocos na fita -/

/-- Na entrada crua, o decisor que pula é `decideSAT`. -/
theorem decidePulando_paraCNF (f : FormulaCrua) : decidePulando (paraCNF f) = decideSAT f := by
  apply Bool.eq_iff_iff.mpr
  rw [decidePulando_e_sat]
  classical
  unfold decideSAT
  rw [decide_eq_true_eq]
  exact (sat_cru_sse_sat f).symm.trans (satisfazivel_iff_satcru f).symm

/-- A classe das fórmulas em blocos de letras disjuntas, cada bloco com até w letras. -/
def ClasseDosBlocos (w : ℕ) (f : FormulaCrua) : Prop :=
  ∃ bs : List (CNF (nomesDaFita f)), paraCNF f = bs.flatten ∧ BlocosDisjuntos bs ∧
    ∀ B ∈ bs, (ordemLida B).length ≤ w

/-- Cota polinomial das tabelas do decisor que pula, em todos os prefixos da ordem lida. -/
def CotaPolinomialPulando (C : FormulaCrua → Prop) : Prop :=
  ∃ p : Polynomial ℕ, ∀ f : FormulaCrua, C f → ∀ m : ℕ,
    (iteraPulando ((ordemLida (paraCNF f)).take m)
      (inicialDagCanonicoCompactado (dagFormula (paraCNF f)))).estado.tabela.length ≤
        p.eval (codificaSoFormula f).length

theorem fita_da_clausula (C : List (ℕ × Bool)) :
    C.length + 1 ≤ (codificaClausula C).length := by
  induction C with
  | nil => simp [codificaClausula]
  | cons p C ih =>
      simp only [codificaClausula, List.flatMap_cons, List.length_append, List.length_cons,
        List.length_nil] at ih ⊢
      have hl : 1 ≤ (codificaLiteral p).length := by simp [codificaLiteral]
      omega

theorem fita_da_formula (f : List (List (ℕ × Bool))) :
    (f.map List.length).sum + f.length + 1 ≤ (codificaFormula f).length := by
  induction f with
  | nil => simp [codificaFormula]
  | cons C f ih =>
      have hC := fita_da_clausula C
      simp only [codificaFormula, List.flatMap_cons, List.length_append, List.length_cons,
        List.length_nil, List.map_cons, List.sum_cons] at ih ⊢
      omega

/-- O DAG da fórmula cabe em duas vezes a fita. -/
theorem tamanho_le_fita (f : FormulaCrua) :
    tamanho (dagFormula (paraCNF f)) ≤ 2 * (codificaSoFormula f).length := by
  have hp : (paraCNF f).map List.length = f.map List.length := by
    unfold paraCNF
    rw [List.map_map]
    apply List.map_congr_left
    intro C _
    simp
  have hlen : (paraCNF f).length = f.length := by
    unfold paraCNF
    simp
  have hf := fita_da_formula f
  have hs : (codificaSoFormula f).length = (codificaFormula f).length + 1 := by
    simp [codificaSoFormula, codificaEntrada, codificaBits]
  rw [tamanho_dagFormula, hlen]
  unfold pesoCNF
  rw [hp]
  omega

/-- ★ Para cada largura w fixa, a classe dos blocos de largura w tem cota polinomial (linear)
no tamanho da fita, em todos os prefixos da ordem lida. -/
theorem cota_polinomial_nos_blocos (w : ℕ) : CotaPolinomialPulando (ClasseDosBlocos w) := by
  refine ⟨Polynomial.C (2 * 2 ^ w) * Polynomial.X + Polynomial.C (2 * 2 ^ w), ?_⟩
  intro f hf m
  obtain ⟨bs, hfb, hd, hw⟩ := hf
  have h := tabela_nos_blocos w bs hd hw m
  rw [← hfb] at h
  have ht := tamanho_le_fita f
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X]
  have hp : 2 ^ w * (tamanho (dagFormula (paraCNF f)) + 2) ≤
      2 * 2 ^ w * (codificaSoFormula f).length + 2 * 2 ^ w :=
    calc 2 ^ w * (tamanho (dagFormula (paraCNF f)) + 2)
        ≤ 2 ^ w * (2 * (codificaSoFormula f).length + 2) := Nat.mul_le_mul le_rfl (by omega)
      _ = 2 * 2 ^ w * (codificaSoFormula f).length + 2 * 2 ^ w := by ring
  exact le_trans h hp

end TGLExt.OsBlocosNaOrdemLida
