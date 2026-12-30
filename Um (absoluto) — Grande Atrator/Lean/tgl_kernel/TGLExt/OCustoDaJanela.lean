import TGLExt.AJanelaNaOrdemLida

set_option autoImplicit false

/-!
# A tabela do decisor que pula na janela w: cota por cima e cota por baixo

Numa fórmula de janela w, fixados o prefixo m da ordem lida e o corte j, as eliminações canônicas
das j primeiras letras do prefixo, aplicadas à restrição do trecho [j, m) por uma palavra x, com x
variando em todas as palavras, têm no máximo 2ʷ + 1 valores distintos. Daí, em todo prefixo da
ordem lida, a tabela do decisor que pula tem no máximo (2ʷ + 1)·(2·tamanho do DAG + 1) registros.
Por baixo, para k > 0, a escada de janela k + 1 e tamanho 20k + 5 tem pelo menos 2ᵏ registros no
prefixo k, e nenhum polinômio em (w + tamanho do DAG) limita a tabela na classe das janelas.

* `eliminacao_em_dois`: se P não tem repetição, D é canônico e toda restrição completa canônica de
  P em D é falso ou R, a eliminação canônica de P em D é falso ou R.
* `borda_do_prefixo`: numa fórmula de janela w, as letras de um prefixo da ordem lida que partilham
  cláusula com letras de fora do prefixo estão nas w últimas posições do prefixo.
* ★ `fatia_na_janela`: a cota de 2ʷ + 1 valores distintos por fatia, acima.
* ★ `tabela_na_janela_dois`: em toda fórmula de janela w e em todo prefixo da ordem lida, a tabela
  do decisor que pula tem no máximo (2ʷ + 1)·(2·tamanho do DAG + 1) registros.
* ★ `cota_polinomial_na_janela_dois`: para cada w fixo, na classe das fórmulas de janela w e em
  todo prefixo da ordem lida, a tabela do decisor que pula tem no máximo 4·(2ʷ + 1)·L + (2ʷ + 1)
  registros, sendo L o comprimento da codificação da fórmula; a cota é da tabela, não do tempo na
  fita.
* `folhas_na_eliminacao`: se P não tem repetição, D é canônico e nenhuma restrição completa
  canônica de P em D é verdadeiro, toda restrição completa canônica que não é falso é um sub-DAG da
  eliminação canônica de P em D.
* `tabela_iteraPulando_exata`: a partir de um estado limpo em T, com T canônico e tabela sem
  repetição, o comprimento da tabela depois de iteraPulando vs é o número de sub-DAGs distintos da
  eliminação canônica de vs em T.
* ★ `janela_escada`, `tamanho_escada`, `a_escada_guarda_dois_a_k`: a escada (lê x₀ … xₖ₋₁, lê
  y₀ … yₖ₋₁, pede xᵢ = yᵢ) tem janela k + 1 e DAG de tamanho 20k + 5; para k > 0, a tabela do
  decisor que pula no prefixo k da ordem lida tem pelo menos 2ᵏ registros.
* ★ `nao_ha_cota_polinomial_na_largura`: nenhum polinômio em (w + tamanho do DAG) limita a tabela
  do decisor que pula em toda fórmula de janela w e todo prefixo da ordem lida.
* ★ `o_custo_da_janela_e_dois_a_w`: a cota por cima e a escada, juntas.

As cotas são da tabela do decisor que pula, não do tempo na fita; `AFronteira` em toda fórmula
segue [OPEN].
-/

namespace TGLExt.OCustoDaJanela

open TGLExt TGLExt.TraducaoTuring TGLExt.ODAGDaEliminacao
open IALD.LeitorDaFormula
open TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica TGLExt.ATetelestaiNaTM2
open TGLExt.APonteAoTM2
open TGLExt.AOrdemLidaDaFita
open TGLExt.OsBlocosNaOrdemLida
open TGLExt.AJanelaNaOrdemLida
open TGLExt.RestricaoInternaCanonica (passoValidoCompactadoInterno inicialDagCanonicoCompactado)
open TGLExt.NodupCanonica (inicialDagCanonicoCompactado_nodup
  passoVariavelCanonicoInternoCompactado_nodup)
open TGLExt.EstadosLimposIsomorfos (LimpoEm limpo_inicialDagCanonicoCompactado
  limpo_passo_interno)
open TGLExt.CotaOrdemIntercalada (TemFolha usaVariavel_de_temFolha)
open TGLExt.RecorrenciaParDAG (ouCanon_verd_l ouCanon_verd_r ouCanon_falso_l ouCanon_falso_r
  ouCanon_self ouCanon_ne canon_restringe_canon)
open TGLExt.CanonNormalForma (canon_idem)

section Geral

variable {n : ℕ}

/-! ## 1. A eliminação em {falso, R} -/

theorem ouCanon_em_dois (R a b : Dag n) (ha : a = .falso ∨ a = R) (hb : b = .falso ∨ b = R) :
    ouCanon a b = .falso ∨ ouCanon a b = R := by
  rcases ha with ha | ha
  · rcases hb with hb | hb
    · rw [ha, hb]
      exact Or.inl (ouCanon_falso_l _)
    · rw [ha, hb]
      exact Or.inr (ouCanon_falso_l _)
  · rcases hb with hb | hb
    · rw [ha, hb]
      exact Or.inr (ouCanon_falso_r _)
    · rw [ha, hb]
      exact Or.inr (ouCanon_self _)

/-- Restringir as letras de P depois de eliminar v é a disjunção canônica das duas restrições
completas de v :: P. -/
theorem restringe_eliminaCanon_ou (u : Fin n → Bool) (v : Fin n) (P : List (Fin n)) (hvP : v ∉ P)
    (D : Dag n) (hc : canon D = D) :
    canon (restringeLista u P (eliminaCanon v D)) =
      ouCanon (canon (restringeLista (Function.update u v false) (v :: P) D))
        (canon (restringeLista (Function.update u v true) (v :: P) D)) := by
  rw [canon_restringeLista_eliminaCanon u v D hc P hvP]
  show ouCanon (canon (restringe v false (canon (restringeLista u P D))))
      (canon (restringe v true (canon (restringeLista u P D)))) =
    ouCanon (canon (restringe v (Function.update u v false v)
        (restringeLista (Function.update u v false) P D)))
      (canon (restringe v (Function.update u v true v)
        (restringeLista (Function.update u v true) P D)))
  rw [canon_restringe_canon, canon_restringe_canon, Function.update_self, Function.update_self,
    restringeLista_update u v false D P hvP, restringeLista_update u v true D P hvP]

/-- Se P não tem repetição, D é canônico e toda restrição completa canônica de P em D é falso ou R,
a eliminação canônica de P em D é falso ou R. -/
theorem eliminacao_em_dois (R : Dag n) : ∀ (P : List (Fin n)), P.Nodup → ∀ (D : Dag n),
    canon D = D →
    (∀ y : Fin n → Bool, canon (restringeLista y P D) = .falso ∨
      canon (restringeLista y P D) = R) →
    eliminaListaCanonica P D = .falso ∨ eliminaListaCanonica P D = R := by
  intro P
  induction P with
  | nil =>
      intro _ D hc h
      have h0 := h (fun _ => false)
      have e : restringeLista (fun _ => false) ([] : List (Fin n)) D = D := rfl
      rw [e, hc] at h0
      exact h0
  | cons v P ih =>
      intro hP D hc h
      have hvP : v ∉ P := (List.nodup_cons.mp hP).1
      have hP' : P.Nodup := (List.nodup_cons.mp hP).2
      show eliminaListaCanonica P (eliminaCanon v D) = .falso ∨
        eliminaListaCanonica P (eliminaCanon v D) = R
      apply ih hP' (eliminaCanon v D) (canon_idem (elimina v D))
      intro y
      rw [restringe_eliminaCanon_ou y v P hvP D hc]
      exact ouCanon_em_dois R _ _ (h _) (h _)

/-! ## 2. Juntar duas restrições -/

theorem restringeLista_append (z : Fin n → Bool) (L Q : List (Fin n)) (d : Dag n) :
    restringeLista z (L ++ Q) d = restringeLista z L (restringeLista z Q d) := by
  induction L with
  | nil => rfl
  | cons v L ih =>
      show restringe v (z v) (restringeLista z (L ++ Q) d) =
        restringe v (z v) (restringeLista z L (restringeLista z Q d))
      rw [ih]

theorem restringeLista_congr_mem (x y : Fin n → Bool) (d : Dag n) (Q : List (Fin n))
    (h : ∀ v ∈ Q, x v = y v) : restringeLista x Q d = restringeLista y Q d :=
  restringeLista_congr x y d Q (fun v hv _ => h v hv)

/-- A palavra que segue y nas letras de L e x nas outras. -/
def junta (L : List (Fin n)) (y x : Fin n → Bool) (v : Fin n) : Bool :=
  if v ∈ L then y v else x v

theorem junta_fora (L : List (Fin n)) (y x : Fin n → Bool) (v : Fin n) (h : v ∉ L) :
    junta L y x v = x v := by
  unfold junta
  exact if_neg h

theorem junta_dentro (L : List (Fin n)) (y x : Fin n → Bool) (v : Fin n) (h : v ∈ L) :
    junta L y x v = y v := by
  unfold junta
  exact if_pos h

/-- Se L e Q são disjuntas, a forma canônica de restringir L pela palavra y depois de restringir Q
pela palavra x é a de restringir L ++ Q pela palavra que junta as duas. -/
theorem canon_restringe_duas (L Q : List (Fin n)) (hLQ : ∀ v ∈ Q, v ∉ L)
    (x y : Fin n → Bool) (d : Dag n) :
    canon (restringeLista y L (canon (restringeLista x Q d))) =
      canon (restringeLista (junta L y x) (L ++ Q) d) := by
  rw [canon_restringeLista_canon, restringeLista_append,
    restringeLista_congr_mem (junta L y x) x d Q (fun v hv => junta_fora L y x v (hLQ v hv)),
    restringeLista_congr_mem (junta L y x) y _ L (fun v hv => junta_dentro L y x v hv)]

/-! ## 3. A borda de um prefixo da ordem lida -/

/-- Num prefixo da ordem lida, na janela w, as letras que partilham cláusula com letras de fora
estão nas w últimas posições do prefixo. -/
theorem borda_do_prefixo (w : ℕ) (f : CNF n) (hw : JanelaNaOrdemLida w f) (m : ℕ) :
    ∀ C ∈ f, (∃ l' ∈ C, l'.var ∉ (ordemLida f).take m) → ∀ l ∈ C,
      l.var ∈ (ordemLida f).take m → l.var ∈ ((ordemLida f).take m).drop (m - w) := by
  intro C hC hex l hl hlQ
  obtain ⟨l', hl', hl'Q⟩ := hex
  obtain ⟨i, hi⟩ := hw C hC
  have hL := nodup_ordemLida f
  obtain ⟨hm1, hm2⟩ := (mem_take_iff l.var (ordemLida f) m).mp hlQ
  obtain ⟨-, hi1, -⟩ := (mem_take_drop l.var (ordemLida f) hL i (i + w)).mp (hi l hl)
  obtain ⟨hm3, -, hi4⟩ := (mem_take_drop l'.var (ordemLida f) hL i (i + w)).mp (hi l' hl')
  have hge : m ≤ posicao l'.var (ordemLida f) := by
    by_contra hc
    exact hl'Q ((mem_take_iff l'.var (ordemLida f) m).mpr ⟨hm3, by omega⟩)
  exact (mem_take_drop l.var (ordemLida f) hL (m - w) m).mpr ⟨hm1, by omega, hm2⟩

/-! ## 4. A fatia da cobertura: 2ʷ + 1 -/

/-- ★ Em toda fórmula de janela w e para todos m e j, as eliminações canônicas das j primeiras letras
do prefixo m, aplicadas à restrição do trecho [j, m) por x, com x variando em todas as palavras,
têm no máximo 2ʷ + 1 valores distintos. -/
theorem fatia_na_janela (w : ℕ) (f : CNF n) (hw : JanelaNaOrdemLida w f) (m j : ℕ) :
    (Finset.univ.image fun x : Fin n → Bool =>
      eliminaListaCanonica (((ordemLida f).take m).take j)
        (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f))))).card ≤
      2 ^ w + 1 := by
  have hL := nodup_ordemLida f
  have hP : ((ordemLida f).take m).Nodup := hL.sublist (List.take_sublist _ _)
  have hPj : (((ordemLida f).take m).take j).Nodup := hP.sublist (List.take_sublist _ _)
  have hdis : ∀ v ∈ ((ordemLida f).take m).drop j, v ∉ ((ordemLida f).take m).take j := by
    intro v hv hv'
    have hP' : (((ordemLida f).take m).take j ++ ((ordemLida f).take m).drop j).Nodup := by
      rw [List.take_append_drop]
      exact hP
    exact List.disjoint_of_nodup_append hP' hv' hv
  by_cases hjw : j ≤ m - w
  · have hBQ : ∀ v ∈ ((ordemLida f).take m).drop (m - w), v ∈ ((ordemLida f).take m).drop j := by
      intro v hv
      obtain ⟨h1, h2, h3⟩ := (mem_take_drop v (ordemLida f) hL (m - w) m).mp hv
      exact (mem_take_drop v (ordemLida f) hL j m).mpr ⟨h1, by omega, h3⟩
    have hcomb : ∀ x y : Fin n → Bool,
        canon (restringeLista y (((ordemLida f).take m).take j)
          (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f))))) =
        canon (restringeLista (junta (((ordemLida f).take m).take j) y x) ((ordemLida f).take m)
          (dagFormula f)) := by
      intro x y
      rw [canon_restringe_duas _ _ hdis x y, List.take_append_drop, canon_restringeLista_canon]
    have hval : ∀ x : Fin n → Bool,
        eliminaListaCanonica (((ordemLida f).take m).take j)
          (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f)))) ≠
            .falso →
        ∃ y, BoaEm ((ordemLida f).take m) f (junta (((ordemLida f).take m).take j) y x) ∧
          eliminaListaCanonica (((ordemLida f).take m).take j)
            (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f)))) =
          canon (restringeLista (junta (((ordemLida f).take m).take j) y x) ((ordemLida f).take m)
            (dagFormula f)) := by
      intro x hne
      by_cases hex : ∃ y, BoaEm ((ordemLida f).take m) f
          (junta (((ordemLida f).take m).take j) y x)
      · obtain ⟨y0, hy0⟩ := hex
        refine ⟨y0, hy0, ?_⟩
        have hdois := eliminacao_em_dois
          (canon (restringeLista (junta (((ordemLida f).take m).take j) y0 x)
            ((ordemLida f).take m) (dagFormula f)))
          (((ordemLida f).take m).take j) hPj
          (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f))))
          (canon_idem _) (fun y => by
            rw [hcomb x y]
            by_cases hg : BoaEm ((ordemLida f).take m) f
                (junta (((ordemLida f).take m).take j) y x)
            · right
              apply igual_na_boa _ _ _ f hg hy0
              intro C hC hex' l hl hlQ
              have hb := borda_do_prefixo w f hw m C hC hex' l hl hlQ
              rw [junta_fora _ _ _ _ (hdis _ (hBQ _ hb)), junta_fora _ _ _ _ (hdis _ (hBQ _ hb))]
            · left
              exact falso_fora_da_boa _ _ f hg)
        rcases hdois with h | h
        · exact absurd h hne
        · exact h
      · exfalso
        apply hne
        have hdois := eliminacao_em_dois Dag.falso (((ordemLida f).take m).take j) hPj
          (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f))))
          (canon_idem _) (fun y => by
            left
            rw [hcomb x y]
            exact falso_fora_da_boa _ _ f (fun hg => hex ⟨y, hg⟩))
        exact hdois.elim id id
    have hcard := card_imagem_le
      (fun x : Fin n → Bool => eliminaListaCanonica (((ordemLida f).take m).take j)
        (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f)))))
      Dag.falso
      (fun x => eliminaListaCanonica (((ordemLida f).take m).take j)
        (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f)))) ≠
          .falso)
      (((ordemLida f).take m).drop (m - w))
      (fun x hx => by
        by_contra h
        exact hx h)
      (fun x x' hx hx' hxx' => by
        obtain ⟨y0, hy0, e0⟩ := hval x hx
        obtain ⟨y1, hy1, e1⟩ := hval x' hx'
        show eliminaListaCanonica (((ordemLida f).take m).take j)
            (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f)))) =
          eliminaListaCanonica (((ordemLida f).take m).take j)
            (canon (restringeLista x' (((ordemLida f).take m).drop j) (canon (dagFormula f))))
        rw [e0, e1]
        apply igual_na_boa _ _ _ f hy0 hy1
        intro C hC hex l hl hlQ
        have hb := borda_do_prefixo w f hw m C hC hex l hl hlQ
        rw [junta_fora _ _ _ _ (hdis _ (hBQ _ hb)), junta_fora _ _ _ _ (hdis _ (hBQ _ hb))]
        exact hxx' _ hb)
    have hlen : (((ordemLida f).take m).drop (m - w)).length ≤ w := by
      simp only [List.length_drop, List.length_take]
      omega
    have hpow := Nat.pow_le_pow_right (show 0 < 2 by norm_num) hlen
    omega
  · have hcard := card_imagem_le
      (fun x : Fin n → Bool => eliminaListaCanonica (((ordemLida f).take m).take j)
        (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f)))))
      Dag.falso (fun _ => True) (((ordemLida f).take m).drop j)
      (fun _ hx => absurd trivial hx)
      (fun x x' _ _ hxx' => by
        show eliminaListaCanonica (((ordemLida f).take m).take j)
            (canon (restringeLista x (((ordemLida f).take m).drop j) (canon (dagFormula f)))) =
          eliminaListaCanonica (((ordemLida f).take m).take j)
            (canon (restringeLista x' (((ordemLida f).take m).drop j) (canon (dagFormula f))))
        rw [restringeLista_congr_mem x x' _ _ hxx'])
    have hlen : (((ordemLida f).take m).drop j).length ≤ w := by
      simp only [List.length_drop, List.length_take]
      omega
    have hpow := Nat.pow_le_pow_right (show 0 < 2 by norm_num) hlen
    omega

/-! ## 5. A cota (2ʷ + 1)·(2·tamanho + 1) -/

/-- ★ Em toda fórmula de janela w e em todo prefixo da ordem lida, a tabela do decisor que pula
tem no máximo (2ʷ + 1)·(2·tamanho do DAG + 1) registros. -/
theorem tabela_na_janela_dois (w : ℕ) (f : CNF n) (hw : JanelaNaOrdemLida w f) (m : ℕ) :
    (iteraPulando ((ordemLida f).take m)
      (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length ≤
        (2 ^ w + 1) * (2 * tamanho (dagFormula f) + 1) := by
  have hP : ((ordemLida f).take m).Nodup := (nodup_ordemLida f).sublist (List.take_sublist _ _)
  have h1 := tabela_iteraPulando_subDags ((ordemLida f).take m) _ _ (canon_idem (dagFormula f))
    (inicialDagCanonicoCompactado_nodup _) (limpo_inicialDagCanonicoCompactado _)
  have h2 := subDags_eliminacao_le ((ordemLida f).take m) hP (canon (dagFormula f))
    (canon_idem _) (2 ^ w + 1) (fun j _ => fatia_na_janela w f hw m j)
  have ha : (ordemLida f).length ≤ (letrasDaFormula f).length :=
    length_primeiraOcorrencia_le _
  have hb : ((ordemLida f).take m).length ≤ (ordemLida f).length := by
    rw [List.length_take]
    omega
  have hc := length_letras_le_tamanho f
  have h4 := tamanho_canon (dagFormula f)
  have h5 : (((ordemLida f).take m).length + 1) * (2 ^ w + 1) ≤
      (tamanho (dagFormula f) + 1) * (2 ^ w + 1) :=
    Nat.mul_le_mul_right _ (by omega)
  have h6 : (2 ^ w + 1) * tamanho (canon (dagFormula f)) ≤
      (2 ^ w + 1) * tamanho (dagFormula f) := Nat.mul_le_mul_left _ h4
  calc (iteraPulando ((ordemLida f).take m)
        (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length
      ≤ (subDags (eliminaListaCanonica ((ordemLida f).take m) (canon (dagFormula f)))).length :=
        h1
    _ ≤ (((ordemLida f).take m).length + 1) * (2 ^ w + 1) +
        (2 ^ w + 1) * tamanho (canon (dagFormula f)) := h2
    _ ≤ (tamanho (dagFormula f) + 1) * (2 ^ w + 1) +
        (2 ^ w + 1) * tamanho (dagFormula f) := Nat.add_le_add h5 h6
    _ = (2 ^ w + 1) * (2 * tamanho (dagFormula f) + 1) := by ring

/-- (2ʷ + 1)·(2·T + 1) ≤ (2^(2·w) + 1)·(2·T + 1). -/
theorem a_cota_nova_nao_passa_da_antiga (w T : ℕ) :
    (2 ^ w + 1) * (2 * T + 1) ≤ (2 ^ (2 * w) + 1) * (2 * T + 1) := by
  apply Nat.mul_le_mul_right
  have := Nat.pow_le_pow_right (show 0 < 2 by norm_num) (show w ≤ 2 * w by omega)
  omega

/-! ## 6. A tabela e os sub-DAGs distintos da eliminação -/

theorem limpo_iteraPulando (vs : List (Fin n)) : ∀ (S : EstadoValido n) (T : Dag n),
    canon T = T → S.estado.tabela.Nodup → LimpoEm S.estado S.valida T →
      (iteraPulando vs S).estado.tabela.Nodup ∧
        LimpoEm (iteraPulando vs S).estado (iteraPulando vs S).valida
          (eliminaListaCanonica vs T) := by
  induction vs with
  | nil =>
      intro S T _ hn hS
      exact ⟨hn, hS⟩
  | cons v vs ih =>
      intro S T hc hn hS
      obtain ⟨hRA, hfA, -⟩ := Classical.choose_spec hS
      have hany : (S.estado.raizes.any fun r => usaVariavel S.estado.tabela v r) =
          usaVariavel S.estado.tabela v (Classical.choose hS) := by
        have h1 := congrArg (fun l : List ℕ => l.any fun r => usaVariavel S.estado.tabela v r) hRA
        simp only [List.any_cons, List.any_nil, Bool.or_false] at h1
        exact h1
      show (iteraPulando vs (passoPulando S v)).estado.tabela.Nodup ∧
        LimpoEm (iteraPulando vs (passoPulando S v)).estado
          (iteraPulando vs (passoPulando S v)).valida
          (eliminaListaCanonica vs (eliminaCanon v T))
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

/-- ★ Se T é canônico, a tabela inicial não tem repetição e o estado é limpo em T, o comprimento da
tabela depois de iteraPulando vs é exatamente o número de sub-DAGs distintos da eliminação
canônica de vs em T. -/
theorem tabela_iteraPulando_exata (vs : List (Fin n)) (S : EstadoValido n) (T : Dag n)
    (hc : canon T = T) (hn : S.estado.tabela.Nodup) (hS : LimpoEm S.estado S.valida T) :
    (iteraPulando vs S).estado.tabela.length = (subDags (eliminaListaCanonica vs T)).length := by
  apply le_antisymm (tabela_iteraPulando_subDags vs S T hc hn hS)
  obtain ⟨-, hL⟩ := limpo_iteraPulando vs S T hc hn hS
  obtain ⟨r, -, hF, -⟩ := hL
  exact TGLExt.AVarianteInternaNaOrdemNatural.tabela_le_de_forma _ (iteraPulando vs S).valida hF

/-! ## 7. As folhas da eliminação -/

theorem ouCanon_ne_verdadeiro (a b : Dag n) (ha : a ≠ .verdadeiro) (hb : b ≠ .verdadeiro) :
    ouCanon a b ≠ .verdadeiro := by
  by_cases ha0 : a = .falso
  · rw [ha0, ouCanon_falso_l]
    exact hb
  by_cases hb0 : b = .falso
  · rw [hb0, ouCanon_falso_r]
    exact ha
  by_cases hab : a = b
  · rw [hab, ouCanon_self]
    exact hb
  rw [ouCanon_ne a b ha0 ha hb0 hb hab]
  intro h
  cases h

theorem ouCanon_eq_falso (a b : Dag n) (h : ouCanon a b = .falso) : a = .falso ∧ b = .falso := by
  by_cases ha1 : a = .verdadeiro
  · exfalso
    rw [ha1, ouCanon_verd_l] at h
    cases h
  by_cases hb1 : b = .verdadeiro
  · exfalso
    rw [hb1, ouCanon_verd_r] at h
    cases h
  by_cases ha0 : a = .falso
  · rw [ha0, ouCanon_falso_l] at h
    exact ⟨ha0, h⟩
  by_cases hb0 : b = .falso
  · rw [hb0, ouCanon_falso_r] at h
    exact absurd h ha0
  by_cases hab : a = b
  · rw [hab, ouCanon_self] at h
    exact absurd h hb0
  rw [ouCanon_ne a b ha0 ha1 hb0 hb1 hab] at h
  cases h

theorem mem_subDags_ouCanon_l (a b : Dag n) (ha0 : a ≠ .falso) (ha1 : a ≠ .verdadeiro)
    (hb1 : b ≠ .verdadeiro) : a ∈ subDags (ouCanon a b) := by
  by_cases hb0 : b = .falso
  · rw [hb0, ouCanon_falso_r]
    exact mem_subDags a
  by_cases hab : a = b
  · rw [← hab, ouCanon_self]
    exact mem_subDags a
  rw [ouCanon_ne a b ha0 ha1 hb0 hb1 hab]
  show a ∈ (Dag.ou a b :: (subDags a ++ subDags b)).dedup
  rw [List.mem_dedup]
  exact List.mem_cons_of_mem _ (List.mem_append_left _ (mem_subDags a))

theorem mem_subDags_ouCanon_r (a b : Dag n) (hb0 : b ≠ .falso) (hb1 : b ≠ .verdadeiro)
    (ha1 : a ≠ .verdadeiro) : b ∈ subDags (ouCanon a b) := by
  by_cases ha0 : a = .falso
  · rw [ha0, ouCanon_falso_l]
    exact mem_subDags b
  by_cases hab : a = b
  · rw [hab, ouCanon_self]
    exact mem_subDags b
  rw [ouCanon_ne a b ha0 ha1 hb0 hb1 hab]
  show b ∈ (Dag.ou a b :: (subDags a ++ subDags b)).dedup
  rw [List.mem_dedup]
  exact List.mem_cons_of_mem _ (List.mem_append_right _ (mem_subDags b))

theorem subDags_trans {t s : Dag n} : ∀ {u : Dag n}, s ∈ subDags u → t ∈ subDags s →
    t ∈ subDags u := by
  intro u
  induction u with
  | falso =>
      intro hs ht
      have hs' : s ∈ [(Dag.falso : Dag n)] := hs
      rw [List.mem_singleton.mp hs'] at ht
      exact ht
  | verdadeiro =>
      intro hs ht
      have hs' : s ∈ [(Dag.verdadeiro : Dag n)] := hs
      rw [List.mem_singleton.mp hs'] at ht
      exact ht
  | letra l =>
      intro hs ht
      have hs' : s ∈ [(Dag.letra l : Dag n)] := hs
      rw [List.mem_singleton.mp hs'] at ht
      exact ht
  | e a b iha ihb =>
      intro hs ht
      have hs' : s ∈ (Dag.e a b :: (subDags a ++ subDags b)).dedup := hs
      rw [List.mem_dedup, List.mem_cons, List.mem_append] at hs'
      rcases hs' with h | h | h
      · rw [h] at ht
        exact ht
      · show t ∈ (Dag.e a b :: (subDags a ++ subDags b)).dedup
        rw [List.mem_dedup, List.mem_cons, List.mem_append]
        exact Or.inr (Or.inl (iha h ht))
      · show t ∈ (Dag.e a b :: (subDags a ++ subDags b)).dedup
        rw [List.mem_dedup, List.mem_cons, List.mem_append]
        exact Or.inr (Or.inr (ihb h ht))
  | ou a b iha ihb =>
      intro hs ht
      have hs' : s ∈ (Dag.ou a b :: (subDags a ++ subDags b)).dedup := hs
      rw [List.mem_dedup, List.mem_cons, List.mem_append] at hs'
      rcases hs' with h | h | h
      · rw [h] at ht
        exact ht
      · show t ∈ (Dag.ou a b :: (subDags a ++ subDags b)).dedup
        rw [List.mem_dedup, List.mem_cons, List.mem_append]
        exact Or.inr (Or.inl (iha h ht))
      · show t ∈ (Dag.ou a b :: (subDags a ++ subDags b)).dedup
        rw [List.mem_dedup, List.mem_cons, List.mem_append]
        exact Or.inr (Or.inr (ihb h ht))

/-- Se P não tem repetição, D é canônico e nenhuma restrição completa canônica de P em D é
verdadeiro, toda restrição completa canônica de P em D que não é falso é um sub-DAG da eliminação
canônica de P em D. -/
theorem folhas_na_eliminacao : ∀ (P : List (Fin n)), P.Nodup → ∀ (D : Dag n), canon D = D →
    (∀ y : Fin n → Bool, canon (restringeLista y P D) ≠ .verdadeiro) →
    ∀ y : Fin n → Bool, canon (restringeLista y P D) ≠ .falso →
      canon (restringeLista y P D) ∈ subDags (eliminaListaCanonica P D) := by
  intro P
  induction P with
  | nil =>
      intro _ D hc _ y _
      show canon D ∈ subDags D
      rw [hc]
      exact mem_subDags D
  | cons v P ih =>
      intro hP D hc hV y hy
      have hvP : v ∉ P := (List.nodup_cons.mp hP).1
      have hP' : P.Nodup := (List.nodup_cons.mp hP).2
      have hV' : ∀ y' : Fin n → Bool,
          canon (restringeLista y' P (eliminaCanon v D)) ≠ .verdadeiro := by
        intro y'
        rw [restringe_eliminaCanon_ou y' v P hvP D hc]
        exact ouCanon_ne_verdadeiro _ _ (hV _) (hV _)
      have hyb : canon (restringeLista (Function.update y v (y v)) (v :: P) D) ≠ .falso := by
        rw [Function.update_eq_self]
        exact hy
      have hy' : canon (restringeLista y P (eliminaCanon v D)) ≠ .falso := by
        rw [restringe_eliminaCanon_ou y v P hvP D hc]
        intro h
        obtain ⟨h0, h1⟩ := ouCanon_eq_falso _ _ h
        cases hb : y v with
        | false =>
            rw [hb] at hyb
            exact hyb h0
        | true =>
            rw [hb] at hyb
            exact hyb h1
      have hmem := ih hP' (eliminaCanon v D) (canon_idem (elimina v D)) hV' y hy'
      rw [restringe_eliminaCanon_ou y v P hvP D hc] at hmem
      show canon (restringeLista y (v :: P) D) ∈
        subDags (eliminaListaCanonica P (eliminaCanon v D))
      refine subDags_trans hmem ?_
      cases hb : y v with
      | false =>
          have e : Function.update y v false = y := by
            rw [← hb]
            exact Function.update_eq_self v y
          rw [e]
          exact mem_subDags_ouCanon_l _ _ hy (hV y) (hV _)
      | true =>
          have e : Function.update y v true = y := by
            rw [← hb]
            exact Function.update_eq_self v y
          rw [e]
          exact mem_subDags_ouCanon_r _ _ hy (hV y) (hV _)

/-- Se P não tem repetição, D é canônico, nenhuma restrição completa canônica de P em D é verdadeiro
e a ↦ canon (restringeLista (e a) P D) é injetiva e nunca falso, o número de índices é no máximo
o número de sub-DAGs distintos da eliminação canônica de P em D. -/
theorem muitas_folhas {ι : Type} [Fintype ι] (e : ι → (Fin n → Bool)) (P : List (Fin n))
    (hP : P.Nodup) (D : Dag n) (hc : canon D = D)
    (hV : ∀ y : Fin n → Bool, canon (restringeLista y P D) ≠ .verdadeiro)
    (hF : ∀ a, canon (restringeLista (e a) P D) ≠ .falso)
    (hinj : Function.Injective fun a => canon (restringeLista (e a) P D)) :
    Fintype.card ι ≤ (subDags (eliminaListaCanonica P D)).length := by
  calc Fintype.card ι = (Finset.univ.image fun a => canon (restringeLista (e a) P D)).card := by
        rw [Finset.card_image_of_injective _ hinj, Finset.card_univ]
    _ ≤ (subDags (eliminaListaCanonica P D)).toFinset.card := by
        apply Finset.card_le_card
        intro t ht
        obtain ⟨a, -, rfl⟩ := Finset.mem_image.mp ht
        exact List.mem_toFinset.mpr (folhas_na_eliminacao P hP D hc hV (e a) (hF a))
    _ ≤ (subDags (eliminaListaCanonica P D)).length := List.toFinset_card_le _

/-! ## 8. A primeira ocorrência de uma lista com repetições -/

theorem po_append (l1 l2 : List (Fin n)) :
    primeiraOcorrencia (l1 ++ l2) =
      primeiraOcorrencia l1 ++ (primeiraOcorrencia l2).filter (fun w => decide (w ∉ l1)) := by
  induction l1 with
  | nil =>
      have h : (primeiraOcorrencia l2).filter (fun w => decide (w ∉ ([] : List (Fin n)))) =
          primeiraOcorrencia l2 :=
        List.filter_eq_self.mpr fun a _ => decide_eq_true List.not_mem_nil
      show primeiraOcorrencia l2 =
        (primeiraOcorrencia l2).filter (fun w => decide (w ∉ ([] : List (Fin n))))
      exact h.symm
  | cons a l1 ih =>
      have h : ((primeiraOcorrencia l2).filter (fun w => decide (w ∉ l1))).filter
          (fun w => decide (w ≠ a)) =
          (primeiraOcorrencia l2).filter (fun w => decide (w ∉ a :: l1)) := by
        rw [List.filter_filter]
        apply List.filter_congr
        intro w _
        by_cases h1 : w = a
        · rw [h1]
          simp
        · by_cases h2 : w ∈ l1
          · simp [h1, h2]
          · simp [h1, h2]
      show a :: (primeiraOcorrencia (l1 ++ l2)).filter (fun w => decide (w ≠ a)) =
        a :: ((primeiraOcorrencia l1).filter (fun w => decide (w ≠ a)) ++
          (primeiraOcorrencia l2).filter (fun w => decide (w ∉ a :: l1)))
      rw [ih, List.filter_append, h]

theorem po_nodup : ∀ (l : List (Fin n)), l.Nodup → primeiraOcorrencia l = l
  | [], _ => rfl
  | a :: l, h => by
      have ha : a ∉ l := (List.nodup_cons.mp h).1
      have hf : (l.filter fun w => decide (w ≠ a)) = l :=
        List.filter_eq_self.mpr fun w hw => decide_eq_true fun he => ha (he ▸ hw)
      show a :: (primeiraOcorrencia l).filter (fun w => decide (w ≠ a)) = a :: l
      rw [po_nodup l (List.nodup_cons.mp h).2, hf]

theorem po_contido (l1 l2 : List (Fin n)) (h1 : l1.Nodup) (h2 : ∀ v ∈ l2, v ∈ l1) :
    primeiraOcorrencia (l1 ++ l2) = l1 := by
  rw [po_append, po_nodup l1 h1]
  have h : (primeiraOcorrencia l2).filter (fun w => decide (w ∉ l1)) = [] :=
    List.filter_eq_nil_iff.mpr fun a ha => by
      simp only [decide_eq_true_eq, not_not]
      exact h2 a ((mem_primeiraOcorrencia l2 a).mp ha)
  rw [h, List.append_nil]

theorem po_dobro (L : List (Fin n)) (h : L.Nodup) : primeiraOcorrencia (L ++ L) = L :=
  po_contido L L h (fun _ hv => hv)

/-- A posição do i-ésimo elemento de uma lista sem repetição é i. -/
theorem posicao_getElem : ∀ (L : List (Fin n)), L.Nodup → ∀ (i : ℕ) (h : i < L.length),
    posicao L[i] L = i
  | [], _, i, h => absurd h (Nat.not_lt_zero _)
  | a :: L, _, 0, _ => posicao_cons_self a L
  | a :: L, hn, i + 1, h => by
      have ha : a ∉ L := (List.nodup_cons.mp hn).1
      have hi : i < L.length := Nat.lt_of_succ_lt_succ h
      have hne : a ≠ L[i] := fun he => ha (by rw [he]; exact List.getElem_mem hi)
      show posicao L[i] (a :: L) = i + 1
      rw [posicao_cons_ne a L[i] L hne, posicao_getElem L (List.nodup_cons.mp hn).2 i hi]

end Geral

/-! ## 9. A escada: janela k + 1 e pelo menos 2ᵏ registros -/

/-- A letra xᵢ = i. -/
def xE (k : ℕ) (i : Fin k) : Fin (k + k) := ⟨i.val, Nat.lt_of_lt_of_le i.isLt (Nat.le_add_right k k)⟩

/-- A letra yᵢ = k + i. -/
def yE (k : ℕ) (i : Fin k) : Fin (k + k) := ⟨k + i.val, Nat.add_lt_add_left i.isLt k⟩

/-- As letras x, em ordem. -/
def xs (k : ℕ) : List (Fin (k + k)) := (List.finRange k).map (xE k)

/-- As letras y, em ordem. -/
def ys (k : ℕ) : List (Fin (k + k)) := (List.finRange k).map (yE k)

/-- A cláusula que lê as letras L em ordem, com as duas polaridades: sempre verdadeira se L não é
vazia. -/
def leitura {n : ℕ} (L : List (Fin n)) : Clausula n :=
  L.map (fun v => (⟨v, true⟩ : Literal n)) ++ L.map (fun v => (⟨v, false⟩ : Literal n))

/-- As igualdades xᵢ = yᵢ. -/
def paresE (k : ℕ) : CNF (k + k) :=
  TGLExt.AsIgualdadesNaTabelaDoDecisor.igualdadesEm (xE k) (yE k)

/-- [DEF] A escada: lê x₀ … xₖ₋₁, lê y₀ … yₖ₋₁, e pede xᵢ = yᵢ. -/
def escada (k : ℕ) : CNF (k + k) := leitura (xs k) :: leitura (ys k) :: paresE k

theorem xE_inj (k : ℕ) : Function.Injective (xE k) := by
  intro i j h
  have h1 : (xE k i).val = (xE k j).val := congrArg Fin.val h
  exact Fin.ext h1

theorem yE_inj (k : ℕ) : Function.Injective (yE k) := by
  intro i j h
  have h1 : k + i.val = k + j.val := congrArg Fin.val h
  exact Fin.ext (by omega)

theorem xE_ne_yE (k : ℕ) (i j : Fin k) : xE k i ≠ yE k j := by
  intro h
  have h1 : i.val = k + j.val := congrArg Fin.val h
  have h2 := i.isLt
  omega

theorem xE_mem (k : ℕ) (i : Fin k) : xE k i ∈ xs k :=
  List.mem_map.mpr ⟨i, List.mem_finRange i, rfl⟩

theorem yE_mem (k : ℕ) (i : Fin k) : yE k i ∈ ys k :=
  List.mem_map.mpr ⟨i, List.mem_finRange i, rfl⟩

theorem yE_nao_mem (k : ℕ) (i : Fin k) : yE k i ∉ xs k := by
  intro h
  obtain ⟨j, -, hj⟩ := List.mem_map.mp h
  exact xE_ne_yE k j i hj

theorem mem_xs (k : ℕ) (v : Fin (k + k)) (h : v ∈ xs k) : ∃ i, v = xE k i := by
  obtain ⟨i, -, hi⟩ := List.mem_map.mp h
  exact ⟨i, hi.symm⟩

theorem mem_ys (k : ℕ) (v : Fin (k + k)) (h : v ∈ ys k) : ∃ i, v = yE k i := by
  obtain ⟨i, -, hi⟩ := List.mem_map.mp h
  exact ⟨i, hi.symm⟩

theorem nodup_xs (k : ℕ) : (xs k).Nodup := List.Nodup.map (xE_inj k) (List.nodup_finRange k)

theorem nodup_ys (k : ℕ) : (ys k).Nodup := List.Nodup.map (yE_inj k) (List.nodup_finRange k)

theorem nodup_xs_ys (k : ℕ) : (xs k ++ ys k).Nodup :=
  List.Nodup.append (nodup_xs k) (nodup_ys k) (by
    intro v hx hy
    obtain ⟨i, rfl⟩ := mem_ys k v hy
    exact yE_nao_mem k i hx)

theorem length_xs (k : ℕ) : (xs k).length = k := by simp [xs]

theorem length_ys (k : ℕ) : (ys k).length = k := by simp [ys]

theorem length_leitura {n : ℕ} (L : List (Fin n)) : (leitura L).length = 2 * L.length := by
  simp only [leitura, List.length_append, List.length_map]
  omega

theorem vars_leitura {n : ℕ} (L : List (Fin n)) : (leitura L).map Literal.var = L ++ L := by
  simp [leitura, List.map_append, List.map_map, Function.comp_def]

theorem var_mem_leitura {n : ℕ} (L : List (Fin n)) (l : Literal n) (h : l ∈ leitura L) :
    l.var ∈ L := by
  rcases List.mem_append.mp h with h1 | h1
  · obtain ⟨v, hv, rfl⟩ := List.mem_map.mp h1
    exact hv
  · obtain ⟨v, hv, rfl⟩ := List.mem_map.mp h1
    exact hv

theorem leitura_satisfeita {n : ℕ} (L : List (Fin n)) (u : Fin n → Bool) (h : L ≠ []) :
    satisfeita (leitura L) u = true := by
  obtain ⟨v, hv⟩ := List.exists_mem_of_ne_nil L h
  unfold satisfeita
  rw [List.any_eq_true]
  cases hu : u v with
  | true =>
      refine ⟨⟨v, true⟩, List.mem_append_left _ (List.mem_map.mpr ⟨v, hv, rfl⟩), ?_⟩
      simp [Literal.vale, hu]
  | false =>
      refine ⟨⟨v, false⟩, List.mem_append_right _ (List.mem_map.mpr ⟨v, hv, rfl⟩), ?_⟩
      simp [Literal.vale, hu]

/-- Cada cláusula das igualdades só usa xᵢ e yᵢ, para um mesmo i. -/
theorem vars_par (k : ℕ) (C : Clausula (k + k)) (hC : C ∈ paresE k) :
    ∃ i, ∀ l ∈ C, l.var = xE k i ∨ l.var = yE k i := by
  obtain ⟨i, -, hCi⟩ := List.mem_flatMap.mp hC
  refine ⟨i, fun l hl => ?_⟩
  rcases List.mem_cons.mp hCi with hC1 | hC2
  · rw [hC1] at hl
    rcases List.mem_cons.mp hl with hl1 | hl2
    · rw [hl1]
      exact Or.inl rfl
    · rw [List.mem_singleton.mp hl2]
      exact Or.inr rfl
  · rw [List.mem_singleton.mp hC2] at hl
    rcases List.mem_cons.mp hl with hl1 | hl2
    · rw [hl1]
      exact Or.inl rfl
    · rw [List.mem_singleton.mp hl2]
      exact Or.inr rfl

theorem letras_pares (k : ℕ) (v : Fin (k + k)) (hv : v ∈ letrasDaFormula (paresE k)) :
    v ∈ xs k ++ ys k := by
  obtain ⟨C, hC, hvC⟩ := List.mem_flatMap.mp hv
  obtain ⟨l, hl, rfl⟩ := List.mem_map.mp hvC
  obtain ⟨i, hi⟩ := vars_par k C hC
  rcases hi l hl with h | h
  · rw [h]
    exact List.mem_append_left _ (xE_mem k i)
  · rw [h]
    exact List.mem_append_right _ (yE_mem k i)

theorem letras_escada (k : ℕ) : letrasDaFormula (escada k) =
    (xs k ++ xs k) ++ ((ys k ++ ys k) ++ letrasDaFormula (paresE k)) := by
  show (leitura (xs k)).map Literal.var ++
    ((leitura (ys k)).map Literal.var ++ letrasDaFormula (paresE k)) = _
  rw [vars_leitura, vars_leitura]

/-- A ordem lida da escada: as x, depois as y. -/
theorem ordemLida_escada (k : ℕ) : ordemLida (escada k) = xs k ++ ys k := by
  unfold ordemLida
  rw [letras_escada, po_append, po_dobro _ (nodup_xs k), po_append, po_dobro _ (nodup_ys k),
    List.filter_append]
  have h1 : (ys k).filter (fun w => decide (w ∉ xs k ++ xs k)) = ys k :=
    List.filter_eq_self.mpr fun v hv => decide_eq_true fun hm => by
      obtain ⟨j, rfl⟩ := mem_ys k v hv
      rcases List.mem_append.mp hm with h | h
      · exact yE_nao_mem k j h
      · exact yE_nao_mem k j h
  have h2 : ((primeiraOcorrencia (letrasDaFormula (paresE k))).filter
      (fun w => decide (w ∉ ys k ++ ys k))).filter (fun w => decide (w ∉ xs k ++ xs k)) = [] :=
    List.filter_eq_nil_iff.mpr fun v hv => by
      rw [List.mem_filter] at hv
      obtain ⟨hv1, hv2⟩ := hv
      have hv3 := letras_pares k v ((mem_primeiraOcorrencia _ v).mp hv1)
      simp only [decide_eq_true_eq] at hv2 ⊢
      intro hn
      rcases List.mem_append.mp hv3 with h | h
      · exact hn (List.mem_append_left _ h)
      · exact hv2 (List.mem_append_left _ h)
  rw [h1, h2, List.append_nil]

theorem posicao_xE (k : ℕ) (i : Fin k) : posicao (xE k i) (xs k ++ ys k) = i.val := by
  rw [posicao_append_of_mem _ _ _ (xE_mem k i)]
  have hlt : i.val < (xs k).length := by
    rw [length_xs]
    exact i.isLt
  have he : (xs k)[i.val]'hlt = xE k i := by simp [xs]
  rw [← he, posicao_getElem (xs k) (nodup_xs k) i.val hlt]

theorem posicao_yE (k : ℕ) (i : Fin k) : posicao (yE k i) (xs k ++ ys k) = k + i.val := by
  rw [posicao_append_of_not_mem _ _ _ (yE_nao_mem k i), length_xs]
  have hlt : i.val < (ys k).length := by
    rw [length_ys]
    exact i.isLt
  have he : (ys k)[i.val]'hlt = yE k i := by simp [ys]
  rw [← he, posicao_getElem (ys k) (nodup_ys k) i.val hlt]

/-- ★ A escada tem janela k + 1 na sua ordem lida. -/
theorem janela_escada (k : ℕ) : JanelaNaOrdemLida (k + 1) (escada k) := by
  intro C hC
  rw [ordemLida_escada]
  have hnd := nodup_xs_ys k
  rcases List.mem_cons.mp hC with h1 | hC'
  · refine ⟨0, fun l hl => ?_⟩
    rw [h1] at hl
    obtain ⟨i, hi⟩ := mem_xs k l.var (var_mem_leitura _ _ hl)
    rw [hi, mem_take_drop _ _ hnd, posicao_xE]
    have := i.isLt
    exact ⟨List.mem_append_left _ (xE_mem k i), Nat.zero_le _, by omega⟩
  rcases List.mem_cons.mp hC' with h2 | hC''
  · refine ⟨k, fun l hl => ?_⟩
    rw [h2] at hl
    obtain ⟨i, hi⟩ := mem_ys k l.var (var_mem_leitura _ _ hl)
    rw [hi, mem_take_drop _ _ hnd, posicao_yE]
    have := i.isLt
    exact ⟨List.mem_append_right _ (yE_mem k i), by omega, by omega⟩
  · obtain ⟨i, hi⟩ := vars_par k C hC''
    refine ⟨i.val, fun l hl => ?_⟩
    rcases hi l hl with h | h
    · rw [h, mem_take_drop _ _ hnd, posicao_xE]
      exact ⟨List.mem_append_left _ (xE_mem k i), le_rfl, by omega⟩
    · rw [h, mem_take_drop _ _ hnd, posicao_yE]
      have := i.isLt
      exact ⟨List.mem_append_right _ (yE_mem k i), by omega, by omega⟩

/-- Para k > 0, a escada é satisfeita por u se e só se u(xᵢ) = u(yᵢ) para todo i. -/
theorem passes_escada (k : ℕ) (hk : 0 < k) (u : Fin (k + k) → Bool) :
    passes (escada k) u = true ↔ ∀ i, u (xE k i) = u (yE k i) := by
  have hp := TGLExt.AsIgualdadesNaTabelaDoDecisor.avalia_igualdadesEm (xE k) (yE k) u
  rw [avalia_dagFormula] at hp
  have hx : xs k ≠ [] := List.ne_nil_of_mem (xE_mem k ⟨0, hk⟩)
  have hy : ys k ≠ [] := List.ne_nil_of_mem (yE_mem k ⟨0, hk⟩)
  show (satisfeita (leitura (xs k)) u && (satisfeita (leitura (ys k)) u &&
    passes (paresE k) u)) = true ↔ _
  rw [leitura_satisfeita _ u hx, leitura_satisfeita _ u hy, Bool.true_and, Bool.true_and]
  exact hp

theorem tamanho_escada (k : ℕ) : tamanho (dagFormula (escada k)) = 20 * k + 5 := by
  have hp : TGLExt.CotaInicialLimpa.pesoCNF (paresE k) = 4 * k :=
    TGLExt.CotaInicialLimpa.igualdadesEm_peso (xE k) (yE k)
  have hl : (paresE k).length = 2 * k :=
    TGLExt.CotaInicialLimpa.igualdadesEm_length (xE k) (yE k)
  have hpeso : TGLExt.CotaInicialLimpa.pesoCNF (escada k) =
      (leitura (xs k)).length + ((leitura (ys k)).length +
        TGLExt.CotaInicialLimpa.pesoCNF (paresE k)) := by
    simp only [TGLExt.CotaInicialLimpa.pesoCNF, escada, List.map_cons, List.sum_cons]
  have hlen : (escada k).length = 2 * k + 2 := by
    show (paresE k).length + 1 + 1 = 2 * k + 2
    omega
  rw [TGLExt.CotaInicialLimpa.tamanho_dagFormula, hpeso, hp, hlen, length_leitura,
    length_leitura, length_xs, length_ys]
  ring

/-- A palavra que dá a às x (e falso ao resto). -/
def palavraX (k : ℕ) (a : Fin k → Bool) (v : Fin (k + k)) : Bool :=
  if h : v.val < k then a ⟨v.val, h⟩ else false

/-- A palavra que dá b às y (e falso ao resto). -/
def palavraY (k : ℕ) (b : Fin k → Bool) (v : Fin (k + k)) : Bool :=
  if h : k ≤ v.val then b ⟨v.val - k, by have := v.isLt; omega⟩ else false

theorem palavraX_x (k : ℕ) (a : Fin k → Bool) (i : Fin k) : palavraX k a (xE k i) = a i := by
  unfold palavraX
  have h : (xE k i).val < k := i.isLt
  exact dif_pos h

theorem palavraY_y (k : ℕ) (b : Fin k → Bool) (i : Fin k) : palavraY k b (yE k i) = b i := by
  unfold palavraY
  have h : k ≤ (yE k i).val := Nat.le_add_right k i.val
  rw [dif_pos h]
  exact congrArg b (Fin.ext (by simp [yE]))

/-- ★ Para k > 0, no prefixo k da ordem lida da escada (as letras x), a tabela do decisor que pula
tem pelo menos 2ᵏ registros. -/
theorem a_escada_guarda_dois_a_k (k : ℕ) (hk : 0 < k) :
    2 ^ k ≤ (iteraPulando ((ordemLida (escada k)).take k)
      (inicialDagCanonicoCompactado (dagFormula (escada k)))).estado.tabela.length := by
  rw [tabela_iteraPulando_exata _ _ _ (canon_idem (dagFormula (escada k)))
    (inicialDagCanonicoCompactado_nodup _) (limpo_inicialDagCanonicoCompactado _),
    ordemLida_escada, List.take_left' (length_xs k)]
  have hsem : ∀ (y z : Fin (k + k) → Bool),
      avalia z (canon (restringeLista y (xs k) (canon (dagFormula (escada k))))) = true ↔
        ∀ i, y (xE k i) = z (yE k i) := by
    intro y z
    rw [avalia_canon, avalia_restringeLista, avalia_canon, avalia_dagFormula, passes_escada k hk]
    apply forall_congr'
    intro i
    show (if xE k i ∈ xs k then y (xE k i) else z (xE k i)) =
        (if yE k i ∈ xs k then y (yE k i) else z (yE k i)) ↔ _
    rw [if_pos (xE_mem k i), if_neg (yE_nao_mem k i)]
  have hV : ∀ y : Fin (k + k) → Bool,
      canon (restringeLista y (xs k) (canon (dagFormula (escada k)))) ≠ .verdadeiro := by
    intro y h
    have h0 : avalia (palavraY k (fun i => !(y (xE k i))))
        (canon (restringeLista y (xs k) (canon (dagFormula (escada k))))) = true :=
      (congrArg (avalia (palavraY k (fun i => !(y (xE k i))))) h).trans rfl
    have h1 : y (xE k ⟨0, hk⟩) = !(y (xE k ⟨0, hk⟩)) := by
      have h2 := (hsem y _).mp h0 ⟨0, hk⟩
      rw [palavraY_y] at h2
      exact h2
    cases hb : y (xE k ⟨0, hk⟩)
    · rw [hb] at h1
      exact absurd h1 (by decide)
    · rw [hb] at h1
      exact absurd h1 (by decide)
  have hT : ∀ a : Fin k → Bool, avalia (palavraY k a)
      (canon (restringeLista (palavraX k a) (xs k) (canon (dagFormula (escada k))))) = true :=
    fun a => (hsem (palavraX k a) (palavraY k a)).mpr (fun i => by
      rw [palavraX_x, palavraY_y])
  have hF : ∀ a : Fin k → Bool,
      canon (restringeLista (palavraX k a) (xs k) (canon (dagFormula (escada k)))) ≠ .falso := by
    intro a h
    have h1 := hT a
    rw [h] at h1
    change false = true at h1
    cases h1
  have hinj : Function.Injective fun a : Fin k → Bool =>
      canon (restringeLista (palavraX k a) (xs k) (canon (dagFormula (escada k)))) := by
    intro a a' h
    have h' : canon (restringeLista (palavraX k a) (xs k) (canon (dagFormula (escada k)))) =
        canon (restringeLista (palavraX k a') (xs k) (canon (dagFormula (escada k)))) := h
    have h2 : avalia (palavraY k a)
        (canon (restringeLista (palavraX k a') (xs k) (canon (dagFormula (escada k))))) = true := by
      rw [← h']
      exact hT a
    have h3 := (hsem (palavraX k a') (palavraY k a)).mp h2
    funext i
    have h4 := h3 i
    rw [palavraX_x, palavraY_y] at h4
    exact h4.symm
  have hc := muitas_folhas (palavraX k) (xs k) (nodup_xs k) (canon (dagFormula (escada k)))
    (canon_idem _) hV hF hinj
  rw [Fintype.card_fun, Fintype.card_bool, Fintype.card_fin] at hc
  exact hc

/-- ★ Nenhum polinômio p sobre ℕ satisfaz: para todo w, toda fórmula f de janela w e todo prefixo m
da ordem lida, o comprimento da tabela do decisor que pula é no máximo p(w + tamanho do DAG de f). -/
theorem nao_ha_cota_polinomial_na_largura :
    ¬ ∃ p : Polynomial ℕ, ∀ (w n : ℕ) (f : CNF n), JanelaNaOrdemLida w f → ∀ m : ℕ,
      (iteraPulando ((ordemLida f).take m)
        (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length ≤
        p.eval (w + tamanho (dagFormula f)) := by
  rintro ⟨p, hp⟩
  obtain ⟨k, hk, hk0⟩ := ((TGLExt.BootstrapFamilyRecurrenceArithmetic.polynomial_eventually_le_two_pow
      (p.comp (Polynomial.C 21 * Polynomial.X + Polynomial.C 6) + 1)).and
    (Filter.eventually_gt_atTop 0)).exists
  have h1 : p.eval (21 * k + 6) + 1 ≤ 2 ^ k := by simpa [Polynomial.eval_comp] using hk
  have h2 := hp (k + 1) (k + k) (escada k) (janela_escada k) k
  rw [tamanho_escada] at h2
  have h3 : k + 1 + (20 * k + 5) = 21 * k + 6 := by ring
  rw [h3] at h2
  have h4 := a_escada_guarda_dois_a_k k hk0
  omega

/-- ★ Por cima, a tabela do decisor que pula tem no máximo (2ʷ + 1)·(2·tamanho + 1) registros em
toda fórmula de janela w e em todo prefixo da ordem lida; por baixo, para k > 0, a escada de
janela k + 1 e tamanho 20k + 5 tem pelo menos 2ᵏ registros no prefixo k. -/
theorem o_custo_da_janela_e_dois_a_w :
    (∀ (w n : ℕ) (f : CNF n), JanelaNaOrdemLida w f → ∀ m : ℕ,
      (iteraPulando ((ordemLida f).take m)
        (inicialDagCanonicoCompactado (dagFormula f))).estado.tabela.length ≤
        (2 ^ w + 1) * (2 * tamanho (dagFormula f) + 1)) ∧
    (∀ k : ℕ, 0 < k → JanelaNaOrdemLida (k + 1) (escada k) ∧
      tamanho (dagFormula (escada k)) = 20 * k + 5 ∧
      2 ^ k ≤ (iteraPulando ((ordemLida (escada k)).take k)
        (inicialDagCanonicoCompactado (dagFormula (escada k)))).estado.tabela.length) :=
  ⟨fun w _ f hw m => tabela_na_janela_dois w f hw m,
    fun k hk => ⟨janela_escada k, tamanho_escada k, a_escada_guarda_dois_a_k k hk⟩⟩

/-! ## 10. Na fita -/

/-- ★ Para cada w fixo, na classe das fórmulas de janela w e em todo prefixo da ordem lida, a tabela
do decisor que pula tem no máximo 4·(2ʷ + 1)·L + (2ʷ + 1) registros, sendo L o comprimento da
codificação da fórmula: cota linear em L, da tabela, não do tempo na fita. -/
theorem cota_polinomial_na_janela_dois (w : ℕ) : CotaPolinomialPulando (ClasseDaJanela w) := by
  refine ⟨Polynomial.C (4 * (2 ^ w + 1)) * Polynomial.X + Polynomial.C (2 ^ w + 1), ?_⟩
  intro f hf m
  have h := tabela_na_janela_dois w (paraCNF f) hf m
  have ht := tamanho_le_fita f
  simp only [Polynomial.eval_add, Polynomial.eval_mul, Polynomial.eval_C, Polynomial.eval_X]
  calc (iteraPulando ((ordemLida (paraCNF f)).take m)
        (inicialDagCanonicoCompactado (dagFormula (paraCNF f)))).estado.tabela.length
      ≤ (2 ^ w + 1) * (2 * tamanho (dagFormula (paraCNF f)) + 1) := h
    _ ≤ (2 ^ w + 1) * (2 * (2 * (codificaSoFormula f).length) + 1) :=
        Nat.mul_le_mul_left _ (by omega)
    _ = 4 * (2 ^ w + 1) * (codificaSoFormula f).length + (2 ^ w + 1) := by ring

end TGLExt.OCustoDaJanela
