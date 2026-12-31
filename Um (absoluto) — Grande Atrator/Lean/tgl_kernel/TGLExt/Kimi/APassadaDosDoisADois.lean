import TGLExt.OSinalDadasAsPassadas

set_option autoImplicit false

/-!
# A corrente de letras novas para a expansão em duplas

Para `l₁,…,l_k`, a corrente usa `lᵢ∨sᵢ`, `¬sᵢ∨sᵢ₊₁` e `¬sᵢ∨lᵢ₊₁`. Se `lᵢ` falha,
`sᵢ` fica verdadeiro; a propagação e a segunda amarra forçam todos os lados posteriores. Assim a
corrente representa que nenhum par tem seus dois lados falsos. A construção da leitura usa apenas
atualizações em posições frescas e injetivas.
-/

namespace TGLExt.APassadaDosDoisADois

open Turing
open CLRS.Chapter34.Turing.PolyBuilder
open StateTransition
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas
open TGLExt.AOperacaoEOSinal TGLExt.OSinalDadasAsPassadas TGLExt.OLacoDoPomboDadoOPasso

/-- A corrente associada a uma cláusula, com posições novas dadas por `s`. -/
private def correnteDe (s : ℕ → ℕ) (pos : ℕ) : List (ℕ × Bool) → FormulaCrua
  | [] => []
  | [p] => [[p, (s pos, true)]]
  | p :: q :: C =>
      [[p, (s pos, true)],
       [(s pos, false), (s (pos + 1), true)],
       [(s pos, false), q]] ++ correnteDe s (pos + 1) (q :: C)

/-- Toda letra da cláusula é diferente de toda letra nova. -/
private def Frescos (s : ℕ → ℕ) (C : List (ℕ × Bool)) : Prop :=
  ∀ p ∈ C, ∀ n, p.1 ≠ s n

/-- O bit que registra se já houve uma falha, incluindo o lado atual. -/
private def atual (a : Bool) (x : ℕ → Bool) (p : ℕ × Bool) : Bool :=
  a || !decide (x p.1 = p.2)

/-- A leitura que preenche as posições novas pela propagação das falhas. -/
private def leituraCorrente (x : ℕ → Bool) (s : ℕ → ℕ) (a : Bool) (pos : ℕ) :
    List (ℕ × Bool) → ℕ → Bool
  | [] => x
  | p :: C =>
      Function.update (leituraCorrente x s (atual a x p) (pos + 1) C)
        (s pos) (atual a x p)

/-- Uma posição fresca não é alterada pelas atualizações da corrente. -/
private theorem leituraCorrente_fora (s : ℕ → ℕ) (x : ℕ → Bool) (a : Bool) (pos : ℕ)
    (C : List (ℕ × Bool)) (i : ℕ) (hi : ∀ n, i ≠ s n) :
    leituraCorrente x s a pos C i = x i := by
  induction C generalizing a pos with
  | nil => rfl
  | cons p C ih =>
      simp only [leituraCorrente]
      rw [Function.update_of_ne (hi pos)]
      exact ih (atual a x p) (pos + 1)

/-- Na cabeça da corrente, a posição nova contém exatamente o bit de falha atualizado. -/
private theorem leituraCorrente_atual (s : ℕ → ℕ) (x : ℕ → Bool) (a : Bool) (pos : ℕ)
    (p : ℕ × Bool) (C : List (ℕ × Bool)) :
    leituraCorrente x s a pos (p :: C) (s pos) = atual a x p := by
  simp [leituraCorrente]

/-- Na posição seguinte, a leitura contém a propagação do bit atual pelo próximo lado. -/
private theorem leituraCorrente_proximo (s : ℕ → ℕ) (hs : Function.Injective s)
    (x : ℕ → Bool) (a : Bool) (pos : ℕ) (p q : ℕ × Bool) (C : List (ℕ × Bool)) :
    leituraCorrente x s a pos (p :: q :: C) (s (pos + 1)) = atual (atual a x p) x q := by
  simp only [leituraCorrente]
  rw [Function.update_of_ne]
  · exact leituraCorrente_atual s x (atual a x p) (pos + 1) q C
  · intro h
    have := hs h
    omega

/-- Se a posição atual está marcada, todos os lados posteriores são cumpridos. -/
private theorem posteriores_de_marcado (s : ℕ → ℕ) (pos : ℕ) (p : ℕ × Bool)
    (C : List (ℕ × Bool)) (y : ℕ → Bool)
    (h : ENome (correnteDe s pos (p :: C)) y) (hs : y (s pos) = true) :
    ∀ q ∈ C, y q.1 = q.2 := by
  induction C generalizing pos p with
  | nil => simp
  | cons q C ih =>
      have hTail : ENome (correnteDe s (pos + 1) (q :: C)) y := by
        intro D hD
        exact h D (by simp [correnteDe, hD])
      have hNext : y (s (pos + 1)) = true := by
        obtain ⟨u, hu, huy⟩ := h [(s pos, false), (s (pos + 1), true)] (by simp [correnteDe])
        simp at hu
        rcases hu with rfl | rfl
        · rw [hs] at huy
          exact Bool.noConfusion huy
        · exact huy
      have hq : y q.1 = q.2 := by
        obtain ⟨u, hu, huy⟩ := h [(s pos, false), q] (by simp [correnteDe])
        simp at hu
        rcases hu with rfl | rfl
        · rw [hs] at huy
          exact Bool.noConfusion huy
        · exact huy
      intro r hr
      rcases List.mem_cons.mp hr with rfl | hr
      · exact hq
      · exact ih (pos + 1) q hTail hNext r hr

/-- Todo Nome da corrente é um Nome da expansão em duplas. -/
private theorem pares_de_corrente (s : ℕ → ℕ) (C : List (ℕ × Bool)) (pos : ℕ) (y : ℕ → Bool)
    (h : ENome (correnteDe s pos C) y) : ENome (doisADoisDe C) y := by
  induction C generalizing pos with
  | nil => simp [ENome, doisADoisDe]
  | cons p C ih =>
      cases C with
      | nil => simp [ENome, doisADoisDe]
      | cons q C =>
          have hTail : ENome (correnteDe s (pos + 1) (q :: C)) y := by
            intro D hD
            exact h D (by simp [correnteDe, hD])
          have hParesTail : ENome (doisADoisDe (q :: C)) y := ih (pos + 1) hTail
          intro D hD
          rcases List.mem_append.mp hD with hD | hD
          · obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hD
            by_cases hp : y p.1 = p.2
            · exact ⟨p, by simp, hp⟩
            · have hs : y (s pos) = true := by
                obtain ⟨u, hu, huy⟩ := h [p, (s pos, true)] (by simp [correnteDe])
                simp at hu
                rcases hu with rfl | rfl
                · exact absurd huy hp
                · exact huy
              exact ⟨r, by simp, posteriores_de_marcado s pos p (q :: C) y h hs r hr⟩
          · exact hParesTail D hD

/-- Uma falha anterior força todos os lados da cauda; uma falha atual tem o mesmo efeito pelas duplas. -/
private theorem cauda_cumprida (x : ℕ → Bool) (a : Bool) (p : ℕ × Bool) (C : List (ℕ × Bool))
    (hpairs : ENome (doisADoisDe (p :: C)) x)
    (hant : a = true → ∀ q ∈ C, x q.1 = q.2) (hAt : atual a x p = true) :
    ∀ q ∈ C, x q.1 = q.2 := by
  intro q hq
  by_cases ha : a = true
  · exact hant ha q hq
  · have hp : x p.1 ≠ p.2 := by
      intro hp
      have hf : atual a x p = false := by simp [atual, ha, hp]
      rw [hf] at hAt
      exact Bool.noConfusion hAt
    obtain ⟨u, hu, hux⟩ := hpairs [p, q] (by simp [doisADoisDe, hq])
    simp at hu
    rcases hu with rfl | rfl
    · exact absurd hux hp
    · exact hux

/-- Nenhum lado da corrente posterior usa a posição atual. -/
private theorem corrente_fora_da_posicao (s : ℕ → ℕ) (hs : Function.Injective s) :
    ∀ (C : List (ℕ × Bool)) (pos k : ℕ), k < pos + 1 → Frescos s C →
      ∀ D ∈ correnteDe s (pos + 1) C, ∀ p ∈ D, p.1 ≠ s k := by
  intro C
  induction C with
  | nil => simp [correnteDe]
  | cons p C ih =>
      intro pos k hk hfresh D hD
      cases C with
      | nil =>
          rw [List.mem_singleton.mp hD]
          intro r hr
          simp at hr
          rcases hr with rfl | rfl
          · exact hfresh r (by simp) k
          · intro heq
            have := hs heq
            omega
      | cons q C =>
          rcases List.mem_append.mp hD with hD | hD
          · simp at hD
            rcases hD with rfl | rfl | rfl
            · intro r hr
              simp at hr
              rcases hr with rfl | rfl
              · exact hfresh r (by simp) k
              · intro heq
                have := hs heq
                omega
            · intro r hr
              simp at hr
              rcases hr with rfl | rfl <;> intro heq <;> have := hs heq <;> omega
            · intro r hr
              simp at hr
              rcases hr with rfl | rfl
              · intro heq
                have := hs heq
                omega
              · exact hfresh r (by simp) k
          · exact ih (pos + 1) k (by omega) (fun r hr n => hfresh r (by simp [hr]) n) D hD

/-- `ENome` depende apenas dos valores dos lados presentes. -/
private theorem ENome_de_lados {f : FormulaCrua} {x y : ℕ → Bool}
    (h : ∀ p ∈ f.flatten, x p.1 = y p.1) (hx : ENome f x) : ENome f y := by
  intro C hC
  obtain ⟨p, hp, hpx⟩ := hx C hC
  refine ⟨p, hp, ?_⟩
  rw [← h p (List.mem_flatten.mpr ⟨C, hC, hp⟩)]
  exact hpx

/-- Todo Nome das duplas se estende a um Nome da corrente. -/
private theorem corrente_de_pares (s : ℕ → ℕ) (hs : Function.Injective s) (x : ℕ → Bool) :
    ∀ (C : List (ℕ × Bool)) (a : Bool) (pos : ℕ), Frescos s C →
      ENome (doisADoisDe C) x → (a = true → ∀ q ∈ C, x q.1 = q.2) →
      ENome (correnteDe s pos C) (leituraCorrente x s a pos C) := by
  intro C
  induction C with
  | nil => simp [ENome, correnteDe]
  | cons p C ih =>
      intro a pos hfresh hpairs hant
      cases C with
      | nil =>
          intro D hD
          rw [List.mem_singleton.mp hD]
          by_cases hp : x p.1 = p.2
          · refine ⟨p, by simp, ?_⟩
            rw [leituraCorrente_fora s x a pos [p] p.1 (hfresh p (by simp))]
            exact hp
          · refine ⟨(s pos, true), by simp, ?_⟩
            rw [leituraCorrente_atual]
            simp [atual, hp]
      | cons q C =>
          have hAtual : leituraCorrente x s a pos (p :: q :: C) (s pos) = atual a x p :=
            leituraCorrente_atual s x a pos p (q :: C)
          have hProx : leituraCorrente x s a pos (p :: q :: C) (s (pos + 1)) =
              atual (atual a x p) x q := leituraCorrente_proximo s hs x a pos p q C
          have hant' : a = true → ∀ r ∈ q :: C, x r.1 = r.2 := by
            intro ha r hr
            exact hant ha r (by simp [hr])
          have hAll : atual a x p = true → ∀ r ∈ q :: C, x r.1 = r.2 :=
            cauda_cumprida x a p (q :: C) hpairs hant'
          have hTailPairs : ENome (doisADoisDe (q :: C)) x := by
            intro D hD
            apply hpairs D
            simp only [doisADoisDe]
            exact List.mem_append.mpr (Or.inr hD)
          have hTailFresh : Frescos s (q :: C) := by
            intro r hr n
            exact hfresh r (by simp [hr]) n
          have hTail := ih (atual a x p) (pos + 1) hTailFresh hTailPairs hAll
          have hTail' : ENome (correnteDe s (pos + 1) (q :: C))
              (leituraCorrente x s a pos (p :: q :: C)) := by
            apply ENome_de_lados (f := correnteDe s (pos + 1) (q :: C)) (x :=
              leituraCorrente x s (atual a x p) (pos + 1) (q :: C)) ?_ hTail
            intro r hr
            change leituraCorrente x s (atual a x p) (pos + 1) (q :: C) r.1 =
              Function.update (leituraCorrente x s (atual a x p) (pos + 1) (q :: C))
                (s pos) (atual a x p) r.1
            rw [Function.update_of_ne]
            obtain ⟨E, hE, hrE⟩ := List.mem_flatten.mp hr
            exact corrente_fora_da_posicao s hs (q :: C) pos pos (by omega) hTailFresh E hE r hrE
          intro D hD
          rcases List.mem_append.mp hD with hD | hD
          · simp at hD
            rcases hD with rfl | rfl | rfl
            · by_cases hp : x p.1 = p.2
              · refine ⟨p, by simp, ?_⟩
                rw [leituraCorrente_fora s x a pos (p :: q :: C) p.1 (hfresh p (by simp))]
                exact hp
              · refine ⟨(s pos, true), by simp, ?_⟩
                rw [hAtual]
                simp [atual, hp]
            · by_cases hAt : atual a x p = true
              · refine ⟨(s (pos + 1), true), by simp, ?_⟩
                rw [hProx]
                have hprev : a = true ∨ ¬ x p.1 = p.2 := by simpa [atual] using hAt
                simp [atual]
                exact Or.inl hprev
              · refine ⟨(s pos, false), by simp, ?_⟩
                rw [hAtual]
                simp [hAt]
            · by_cases hAt : atual a x p = true
              · refine ⟨q, by simp, ?_⟩
                rw [leituraCorrente_fora s x a pos (p :: q :: C) q.1
                  (hfresh q (by simp))]
                exact hAll hAt q (by simp)
              · refine ⟨(s pos, false), by simp, ?_⟩
                rw [hAtual]
                simp [hAt]
          · exact hTail' D hD

/-- A corrente tem largura no máximo dois. -/
private theorem corrente_asSetas (s : ℕ → ℕ) (C : List (ℕ × Bool)) (pos : ℕ) :
    ∀ D ∈ correnteDe s pos C, D.length ≤ 2 := by
  induction C generalizing pos with
  | nil => simp [correnteDe]
  | cons p C ih =>
      cases C with
      | nil => simp [correnteDe]
      | cons q C =>
          intro D hD
          rcases List.mem_append.mp hD with hD | hD
          · simp at hD
            rcases hD with rfl | rfl | rfl <;> simp
          · exact ih (pos + 1) D hD

/-- Sob frescor e injetividade, a corrente e a expansão em duplas têm o mesmo sentido. -/
theorem corrente_mesmo_sentido (s : ℕ → ℕ) (hs : Function.Injective s) (C : List (ℕ × Bool))
    (pos : ℕ) (hfresh : Frescos s C) :
    SATcru (correnteDe s pos C) ↔ SATcru (doisADoisDe C) := by
  rw [satcru_sse_tem_nome, satcru_sse_tem_nome]
  constructor
  · rintro ⟨y, hy⟩
    exact ⟨y, pares_de_corrente s C pos y hy⟩
  · rintro ⟨x, hx⟩
    refine ⟨leituraCorrente x s false pos C, ?_⟩
    exact corrente_de_pares s hs x C false pos hfresh hx (by simp)

/-- A corrente produz somente cláusulas das setas. -/
theorem corrente_tem_asSetas (s : ℕ → ℕ) (C : List (ℕ × Bool)) (pos : ℕ) :
    AsSetas (correnteDe s pos C) := by
  exact corrente_asSetas s C pos

/-! ## A corrente global, com posições novas e disjuntas -/

/-- Uma letra de uma lista não supera a soma das letras da lista. -/
private theorem indice_le_soma (p : ℕ × Bool) :
    ∀ (l : List (ℕ × Bool)), p ∈ l → p.1 ≤ (l.map Prod.fst).sum := by
  intro l
  induction l with
  | nil => simp
  | cons q l ih =>
      intro hp
      simp only [List.map_cons, List.sum_cons]
      rcases List.mem_cons.mp hp with rfl | hp
      · omega
      · have := ih hp
        omega

/-- O índice de um lado é menor que o comprimento da fita da fórmula. -/
private theorem indice_menor_fita {f : FormulaCrua} {p : ℕ × Bool}
    (hp : p ∈ f.flatten) : p.1 < (codificaSoFormula f).length := by
  have hs := indice_le_soma p f.flatten hp
  rw [comprimento_da_fita]
  omega

/-- As posições novas começam depois de todos os índices que cabem na fita. -/
private def novas (f : FormulaCrua) (n : ℕ) : ℕ := (codificaSoFormula f).length + n

/-- A numeração das posições novas é injetiva. -/
private theorem novas_inj (f : FormulaCrua) : Function.Injective (novas f) := by
  intro a b h
  simp only [novas] at h
  omega

/-- Todas as letras originais são diferentes de todas as posições novas. -/
private theorem frescos_novas (f : FormulaCrua) :
    ∀ p ∈ f.flatten, ∀ n, p.1 ≠ novas f n := by
  intro p hp n h
  have := indice_menor_fita hp
  simp only [novas] at h
  omega

/-- As correntes das cláusulas, com posições globais crescentes. -/
private def correntesDe (s : ℕ → ℕ) (pos : ℕ) : FormulaCrua → FormulaCrua
  | [] => []
  | C :: f => correnteDe s pos C ++ correntesDe s (pos + C.length) f

/-- A forma global proposta para a passada dos lados dois a dois. -/
def comPares (f : FormulaCrua) : FormulaCrua := correntesDe (novas f) 0 f

/-- A leitura global: a corrente de uma cláusula é atualizada depois da leitura da cauda. -/
private def leituraCorrentes (x : ℕ → Bool) (s : ℕ → ℕ) (pos : ℕ) :
    FormulaCrua → ℕ → Bool
  | [] => x
  | C :: f =>
      leituraCorrente (leituraCorrentes x s (pos + C.length) f) s false pos C

/-- Um Nome de uma concatenação é exatamente um Nome de cada parte. -/
private theorem ENome_append {a b : FormulaCrua} {x : ℕ → Bool} :
    ENome (a ++ b) x ↔ ENome a x ∧ ENome b x := by
  constructor
  · intro h
    exact ⟨fun C hC => h C (List.mem_append.mpr (Or.inl hC)),
      fun C hC => h C (List.mem_append.mpr (Or.inr hC))⟩
  · rintro ⟨ha, hb⟩ C hC
    rcases List.mem_append.mp hC with hC | hC
    · exact ha C hC
    · exact hb C hC

/-- Um Nome da corrente global é um Nome de todos os pares, sem trocar a leitura. -/
private theorem correntes_para_pares (s : ℕ → ℕ) (x : ℕ → Bool) :
    ∀ (f : FormulaCrua) (pos : ℕ), ENome (correntesDe s pos f) x → ENome (doisADois f) x := by
  intro f
  induction f with
  | nil => intro pos h C hC; simp [doisADois] at hC
  | cons C f ih =>
      intro pos h
      change ENome (doisADoisDe C ++ doisADois f) x
      apply ENome_append.mpr
      constructor
      · apply pares_de_corrente s C pos x
        intro D hD
        exact h D (List.mem_append.mpr (Or.inl hD))
      · apply ih (pos + C.length)
        intro D hD
        exact h D (List.mem_append.mpr (Or.inr hD))

/-- Toda cláusula da corrente global tem no máximo dois lados. -/
private theorem correntes_asSetas (s : ℕ → ℕ) :
    ∀ (f : FormulaCrua) (pos : ℕ), AsSetas (correntesDe s pos f) := by
  intro f
  induction f with
  | nil => intro pos D hD; simp [correntesDe] at hD
  | cons C f ih =>
      intro pos D hD
      rcases List.mem_append.mp hD with hD | hD
      · exact corrente_asSetas s C pos D hD
      · exact ih (pos + C.length) D hD

/-- Uma posição que nunca é nova permanece fixa durante toda a leitura global. -/
private theorem leituraCorrentes_fora (s : ℕ → ℕ) (x : ℕ → Bool) :
    ∀ (f : FormulaCrua) (pos i : ℕ), (∀ n, i ≠ s n) →
      leituraCorrentes x s pos f i = x i := by
  intro f
  induction f with
  | nil => intros; rfl
  | cons C f ih =>
      intro pos i hi
      simp only [leituraCorrentes]
      rw [leituraCorrente_fora s _ false pos C i hi]
      exact ih (pos + C.length) i hi

/-- Todo lado de uma dupla pertence à cláusula original. -/
private theorem lado_de_doisADoisDe (C : List (ℕ × Bool)) :
    ∀ D ∈ doisADoisDe C, ∀ p ∈ D, p ∈ C := by
  induction C with
  | nil => simp [doisADoisDe]
  | cons q C ih =>
      intro D hD p hp
      rcases List.mem_append.mp hD with hD | hD
      · obtain ⟨r, hr, rfl⟩ := List.mem_map.mp hD
        simp at hp
        rcases hp with rfl | rfl
        · simp
        · exact List.mem_cons.mpr (Or.inr hr)
      · exact List.mem_cons.mpr (Or.inr (ih D hD p hp))

/-- Todo lado dos pares de uma fórmula pertence à fórmula original. -/
private theorem lado_de_doisADois {f : FormulaCrua} {p : ℕ × Bool}
    (hp : p ∈ (doisADois f).flatten) : p ∈ f.flatten := by
  obtain ⟨D, hD, hpD⟩ := List.mem_flatten.mp hp
  obtain ⟨C, hC, hD'⟩ := List.mem_flatMap.mp hD
  exact List.mem_flatten.mpr ⟨C, hC, lado_de_doisADoisDe C D hD' p hpD⟩

/-- Cada letra da corrente é original ou uma posição nova dentro do intervalo da cláusula. -/
private theorem corrente_indices (s : ℕ → ℕ) :
    ∀ (C : List (ℕ × Bool)) (pos : ℕ) (D : List (ℕ × Bool)),
      D ∈ correnteDe s pos C → ∀ p ∈ D,
        (∃ q ∈ C, p.1 = q.1) ∨
          ∃ k, pos ≤ k ∧ k < pos + C.length ∧ p.1 = s k := by
  intro C
  induction C with
  | nil => simp [correnteDe]
  | cons p C ih =>
      intro pos D hD r hr
      cases C with
      | nil =>
          rw [List.mem_singleton.mp hD] at hr
          simp at hr
          rcases hr with hr | hr
          · subst r
            exact Or.inl ⟨p, by simp, rfl⟩
          · subst r
            exact Or.inr ⟨pos, by simp, by simp, rfl⟩
      | cons q C =>
          rcases List.mem_append.mp hD with hD | hD
          · simp at hD
            rcases hD with rfl | rfl | rfl
            · simp at hr
              rcases hr with hr | hr
              · subst r
                exact Or.inl ⟨p, by simp, rfl⟩
              · subst r
                exact Or.inr ⟨pos, by simp, by simp, rfl⟩
            · simp at hr
              rcases hr with hr | hr
              · subst r
                exact Or.inr ⟨pos, by simp, by simp, rfl⟩
              · subst r
                refine Or.inr ⟨pos + 1, by omega, ?_, rfl⟩
                simp only [List.length_cons]
                omega
            · simp at hr
              rcases hr with hr | hr
              · subst r
                exact Or.inr ⟨pos, by simp, by simp, rfl⟩
              · subst r
                exact Or.inl ⟨q, by simp, rfl⟩
          · rcases ih (pos + 1) D hD r hr with h | h
            · obtain ⟨u, hu, hru⟩ := h
              exact Or.inl ⟨u, by simp [hu], hru⟩
            · obtain ⟨k, hk, hkC, hrk⟩ := h
              refine Or.inr ⟨k, by omega, ?_, hrk⟩
              simp only [List.length_cons] at hkC ⊢
              omega

/-- Cada letra da corrente global é original ou pertence ao intervalo de posições da fórmula. -/
private theorem correntes_indices (s : ℕ → ℕ) :
    ∀ (f : FormulaCrua) (pos : ℕ) (D : List (ℕ × Bool)),
      D ∈ correntesDe s pos f → ∀ p ∈ D,
        (∃ q ∈ f.flatten, p.1 = q.1) ∨
          ∃ k, pos ≤ k ∧ k < pos + (f.map (fun C => C.length)).sum ∧ p.1 = s k := by
  intro f
  induction f with
  | nil => simp [correntesDe]
  | cons C f ih =>
      intro pos D hD p hp
      rcases List.mem_append.mp hD with hD | hD
      · rcases corrente_indices s C pos D hD p hp with h | h
        · obtain ⟨q, hq, hpq⟩ := h
          exact Or.inl ⟨q, List.mem_flatten.mpr ⟨C, by simp, hq⟩, hpq⟩
        · obtain ⟨k, hk, hkC, hpk⟩ := h
          refine Or.inr ⟨k, hk, ?_, hpk⟩
          simp only [List.map_cons, List.sum_cons]
          omega
      · rcases ih (pos + C.length) D hD p hp with h | h
        · obtain ⟨q, hq, hpq⟩ := h
          exact Or.inl ⟨q, by
            simp only [List.flatten_cons]
            exact List.mem_append.mpr (Or.inr hq), hpq⟩
        · obtain ⟨k, hk, hkF, hpk⟩ := h
          refine Or.inr ⟨k, by omega, ?_, hpk⟩
          simp only [List.map_cons, List.sum_cons] at hkF ⊢
          omega

/-- Nenhuma letra de uma corrente iniciada em `pos` é uma posição nova anterior a `pos`. -/
private theorem correntes_fora_antes (s : ℕ → ℕ) (hs : Function.Injective s)
    (f : FormulaCrua) (pos : ℕ)
    (hF : ∀ p ∈ f.flatten, ∀ n, p.1 ≠ s n) :
    ∀ p ∈ (correntesDe s pos f).flatten, ∀ k, k < pos → p.1 ≠ s k := by
  intro p hp k hk
  obtain ⟨D, hD, hpD⟩ := List.mem_flatten.mp hp
  rcases correntes_indices s f pos D hD p hpD with h | h
  · obtain ⟨q, hq, hpq⟩ := h
    intro heq
    apply hF q hq k
    rw [← hpq]
    exact heq
  · obtain ⟨j, hj, hjTop, hpj⟩ := h
    intro heq
    have hjk : j = k := hs (hpj.symm.trans heq)
    omega

/-- A atualização das posições de uma cláusula preserva uma fórmula fora desse intervalo. -/
private theorem leituraCorrente_preserva (s : ℕ → ℕ) (x : ℕ → Bool) :
    ∀ (C : List (ℕ × Bool)) (target : FormulaCrua) (a : Bool) (pos : ℕ),
      (∀ p ∈ target.flatten, ∀ k, pos ≤ k → k < pos + C.length → p.1 ≠ s k) →
      ∀ p ∈ target.flatten, leituraCorrente x s a pos C p.1 = x p.1 := by
  intro C
  induction C with
  | nil => intros; rfl
  | cons q C ih =>
      intro target a pos h p hp
      simp only [leituraCorrente]
      have hne : p.1 ≠ s pos := h p hp pos le_rfl (by simp)
      rw [Function.update_of_ne hne]
      apply ih target (atual a x q) (pos + 1) ?_ p hp
      intro r hr k hk hkC
      apply h r hr k (by omega)
      simp only [List.length_cons] at hkC ⊢
      omega

/-- A leitura dos pares de uma cláusula depende apenas dos lados originais. -/
private theorem ENome_doisADoisDe_de_lados {C : List (ℕ × Bool)} {x y : ℕ → Bool}
    (h : ∀ p ∈ C, x p.1 = y p.1) (hx : ENome (doisADoisDe C) x) :
    ENome (doisADoisDe C) y := by
  apply ENome_de_lados ?_ hx
  intro p hp
  obtain ⟨D, hD, hpD⟩ := List.mem_flatten.mp hp
  exact h p (lado_de_doisADoisDe C D hD p hpD)

/-- A leitura dos pares de uma fórmula depende apenas dos lados originais. -/
private theorem ENome_doisADois_de_lados {f : FormulaCrua} {x y : ℕ → Bool}
    (h : ∀ p ∈ f.flatten, x p.1 = y p.1) (hx : ENome (doisADois f) x) :
    ENome (doisADois f) y := by
  apply ENome_de_lados ?_ hx
  intro p hp
  exact h p (lado_de_doisADois hp)

/-- Todo Nome dos pares se estende a um Nome da corrente global. -/
private theorem pares_para_correntes (s : ℕ → ℕ) (hs : Function.Injective s) :
    ∀ (f : FormulaCrua) (pos : ℕ) (x : ℕ → Bool),
      (∀ p ∈ f.flatten, ∀ n, p.1 ≠ s n) → ENome (doisADois f) x →
      ENome (correntesDe s pos f) (leituraCorrentes x s pos f) := by
  intro f
  induction f with
  | nil => intro pos x hF hx D hD; simp [correntesDe] at hD
  | cons C f ih =>
      intro pos x hF hx
      change ENome (doisADoisDe C ++ doisADois f) x at hx
      have hHeadX : ENome (doisADoisDe C) x := (ENome_append.mp hx).1
      have hTailX : ENome (doisADois f) x := (ENome_append.mp hx).2
      have hFtail : ∀ p ∈ f.flatten, ∀ n, p.1 ≠ s n := by
        intro p hp n
        apply hF p ?_ n
        simp only [List.flatten_cons]
        exact List.mem_append.mpr (Or.inr hp)
      have hOriginal : ∀ p ∈ (C :: f).flatten,
          leituraCorrentes x s (pos + C.length) f p.1 = x p.1 := by
        intro p hp
        exact leituraCorrentes_fora s x f (pos + C.length) p.1 (hF p hp)
      have hHeadX' : ENome (doisADoisDe C)
          (leituraCorrentes x s (pos + C.length) f) := by
        apply ENome_doisADoisDe_de_lados (x := x) ?_ hHeadX
        intro p hp
        symm
        exact hOriginal p (List.mem_flatten.mpr ⟨C, List.mem_cons_self, hp⟩)
      have hTailBefore := ih (pos + C.length) x hFtail hTailX
      have hPreserve : ∀ p ∈ (correntesDe s (pos + C.length) f).flatten,
          leituraCorrente (leituraCorrentes x s (pos + C.length) f) s false pos C p.1 =
            leituraCorrentes x s (pos + C.length) f p.1 := by
        apply leituraCorrente_preserva
        intro p hp k hk hkC
        exact correntes_fora_antes s hs f (pos + C.length) hFtail p hp k (by omega)
      have hTailAfter : ENome (correntesDe s (pos + C.length) f)
          (leituraCorrente (leituraCorrentes x s (pos + C.length) f) s false pos C) := by
        apply ENome_de_lados (x := leituraCorrentes x s (pos + C.length) f) ?_ hTailBefore
        intro p hp
        symm
        exact hPreserve p hp
      have hHead : ENome (correnteDe s pos C)
          (leituraCorrente (leituraCorrentes x s (pos + C.length) f) s false pos C) := by
        apply corrente_de_pares s hs (leituraCorrentes x s (pos + C.length) f)
          C false pos ?_ hHeadX' (by simp)
        intro p hp n
        exact hF p (List.mem_flatten.mpr ⟨C, List.mem_cons_self, hp⟩) n
      exact ENome_append.mpr ⟨hHead, hTailAfter⟩

/-- A forma global tem exatamente o mesmo sentido que os lados dois a dois. -/
theorem comPares_mesmo_sentido (f : FormulaCrua) :
    SATcru (comPares f) ↔ SATcru (doisADois f) := by
  rw [satcru_sse_tem_nome, satcru_sse_tem_nome]
  constructor
  · rintro ⟨y, hy⟩
    exact ⟨y, correntes_para_pares (novas f) y f 0 hy⟩
  · rintro ⟨x, hx⟩
    exact ⟨leituraCorrentes x (novas f) 0 f,
      pares_para_correntes (novas f) (novas_inj f) f 0 x (frescos_novas f) hx⟩

/-- A forma global contém somente cláusulas das setas. -/
theorem comPares_tem_asSetas (f : FormulaCrua) : AsSetas (comPares f) := by
  exact correntes_asSetas (novas f) f 0

/-! ## A preparação da base de frescor -/

/-- A palavra unária cujo comprimento é o da fita da fórmula. -/
private def palavraBase (f : FormulaCrua) : List Simbolo :=
  List.replicate (codificaSoFormula f).length Simbolo.tick

/-- A entrada da corrente: a base unária seguida de uma cópia da fórmula. -/
private def entradaBase (f : FormulaCrua) : List Simbolo :=
  palavraBase f ++ codificaSoFormula f

/-- Um corpo constante emite um tick por símbolo de qualquer palavra. -/
private theorem flatMap_tick (w : List Simbolo) :
    w.flatMap (corpoConstante [Simbolo.tick]).emit =
      List.replicate w.length Simbolo.tick := by
  induction w with
  | nil => rfl
  | cons s w ih =>
      simp only [List.flatMap_cons, corpoConstante] at ih ⊢
      rw [ih]
      rfl

/-- Um tick por símbolo da fita produz exatamente a palavra da base. -/
private theorem laco_palavraBase (f : FormulaCrua) :
    (codificaSoFormula f).flatMap (corpoConstante [Simbolo.tick]).emit = palavraBase f := by
  simpa [palavraBase] using flatMap_tick (codificaSoFormula f)

/-- A preparação da base e da cópia da fórmula tem TM2 polinomial. -/
noncomputable def entradaBase_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula id entradaBase := by
  let B := trocaEntrada
    (boundedLoop_computableInPolyTime (corpoConstante [Simbolo.tick])) codificaSoFormula
  let B' : TM2ComputableInPolyTime codificaSoFormula id palavraBase :=
    trocaSaida B (fun f => laco_palavraBase f)
  exact junta B' idFitaFormula

/-! ## A emissão global da corrente -/

/-- O marcador de um literal, já com seu sinal. -/
private def marcadorCorrente (b : Bool) : Simbolo := if b then .litT else .litF

/-- A cláusula principal de um lado na posição relativa `pos`. -/
private def codificaPrincipalCorrente (base pos i : ℕ) (b : Bool) : List Simbolo :=
  codificaClausula [(i, b), (base + pos, true)]

/-- As três cláusulas emitidas quando `q` segue `p` na mesma cláusula. -/
private def clausulasDuplasCorrente (base pos : ℕ) (p q : ℕ × Bool) : FormulaCrua :=
  [[p, (base + pos, true)],
   [(base + pos, false), (base + (pos + 1), true)],
   [(base + pos, false), q]]

/-- A palavra das três cláusulas de um lado não final. -/
private def codificaDuploCorrente (base pos : ℕ) (p q : ℕ × Bool) : List Simbolo :=
  (clausulasDuplasCorrente base pos p q).flatMap codificaClausula

/-- Os destinos possíveis depois de copiar e emitir o contador novo. -/
private inductive DestinoNovoCorrente : Type
  | principalFinal (proximo : Option Simbolo)
  | principalDuplo (c : Bool) (proximo : Option Simbolo)
  | amarraUmNeg (c : Bool) (proximo : Option Simbolo)
  | amarraUmPos (c : Bool) (proximo : Option Simbolo)
  | amarraDois (c : Bool) (proximo : Option Simbolo)
  deriving DecidableEq, Fintype

/-! Controle finito da carga da base, da leitura dos lados e das três emissões. -/
set_option synthInstance.maxSize 1000000 in
set_option maxRecDepth 10000 in
inductive CorrenteLabel : Type
  | cargaBase | incrementaBase | inicio
  | atual (b : Bool) | incrementaAtual (b : Bool)
  | seguinte (b c : Bool) | incrementaSeguinte (b c : Bool)
  | principal (b : Bool) (modo : Option Bool) (proximo : Option Simbolo)
  | ticksPrincipal (b : Bool) (modo : Option Bool) (proximo : Option Simbolo)
  | tickPrincipal (b : Bool) (modo : Option Bool) (proximo : Option Simbolo)
  | litNovoPrincipal (b : Bool) (modo : Option Bool) (proximo : Option Simbolo)
  | emiteNovo (destino : DestinoNovoCorrente)
  | guardaNovo (destino : DestinoNovoCorrente)
  | tickNovo (destino : DestinoNovoCorrente)
  | restauraNovo (destino : DestinoNovoCorrente)
  | incrementaRestauro (destino : DestinoNovoCorrente)
  | fimCPrincipalFinal (proximo : Option Simbolo)
  | avancaFinal (proximo : Option Simbolo)
  | despachaFinal (proximo : Option Simbolo)
  | fimCPrincipalDuplo (c : Bool) (proximo : Option Simbolo)
  | litFAmarraUm (c : Bool) (proximo : Option Simbolo)
  | positivoAmarraUm (c : Bool) (proximo : Option Simbolo)
  | avancaAmarraUm (c : Bool) (proximo : Option Simbolo)
  | fimCAmarraUm (c : Bool) (proximo : Option Simbolo)
  | negativoAmarraDois (c : Bool) (proximo : Option Simbolo)
  | voltaAmarraDois (c : Bool) (proximo : Option Simbolo)
  | avancaAmarraDois (c : Bool) (proximo : Option Simbolo)
  | ladoQ (c : Bool) (proximo : Option Simbolo)
  | ticksQ (c : Bool) (proximo : Option Simbolo)
  | tickQ (c : Bool) (proximo : Option Simbolo)
  | incrementaQ (c : Bool) (proximo : Option Simbolo)
  | fimCQ (c : Bool) (proximo : Option Simbolo)
  | depoisDuplo (c : Bool) (proximo : Option Simbolo)
  | finalF | finalSep | limpa | drena | fim
  deriving DecidableEq, Fintype

/-- O destino após a letra nova da cláusula principal. -/
private def destinoPrincipal (modo : Option Bool) (proximo : Option Simbolo) :
    DestinoNovoCorrente :=
  match modo with
  | none => .principalFinal proximo
  | some c => .principalDuplo c proximo

/-- O próximo rótulo depois de uma cópia emissora do índice novo. -/
private def depoisNovoCorrente (destino : DestinoNovoCorrente) : CorrenteLabel :=
  match destino with
  | .principalFinal proximo => .fimCPrincipalFinal proximo
  | .principalDuplo c proximo => .fimCPrincipalDuplo c proximo
  | .amarraUmNeg c proximo => .positivoAmarraUm c proximo
  | .amarraUmPos c proximo => .fimCAmarraUm c proximo
  | .amarraDois c proximo => .avancaAmarraDois c proximo

/-- Depois da cláusula principal, o próximo lado já lido ou o fim são despachados. -/
private def despachaDuploCorrente (c : Bool) (proximo : Option Simbolo) : CorrenteLabel :=
  match proximo with
  | some .litT => .seguinte c true
  | some .litF => .seguinte c false
  | _ => .principal c none proximo

/-- A corrente global com três contadores e uma fita de trabalho para cópia temporária. -/
def correnteProgram : Program Simbolo Simbolo where
  Label := CorrenteLabel
  main := .cargaBase
  op
    | .cargaBase => .popInput .limpa fun
        | .tick => .incrementaBase
        | .litT => .atual true
        | .litF => .atual false
        | .fimF => .finalF
        | _ => .inicio
    | .incrementaBase => .inc₃ .cargaBase
    | .inicio => .popInput .limpa fun
        | .litT => .atual true
        | .litF => .atual false
        | .fimF => .finalF
        | _ => .inicio
    | .atual b => .popInput (.principal b none none) fun
        | .tick => .incrementaAtual b
        | .litT => .seguinte b true
        | .litF => .seguinte b false
        | s => .principal b none (some s)
    | .incrementaAtual b => .inc₁ (.atual b)
    | .seguinte b c => .popInput (.principal b (some c) none) fun
        | .tick => .incrementaSeguinte b c
        | s => .principal b (some c) (some s)
    | .incrementaSeguinte b c => .inc₂ (.seguinte b c)
    | .principal b modo proximo => .pushOutput (marcadorCorrente b) (.ticksPrincipal b modo proximo)
    | .ticksPrincipal b modo proximo =>
        .dec₁ (.litNovoPrincipal b modo proximo) (.tickPrincipal b modo proximo)
    | .tickPrincipal b modo proximo => .pushOutput .tick (.ticksPrincipal b modo proximo)
    | .litNovoPrincipal _ modo proximo =>
        .pushOutput .litT (.emiteNovo (destinoPrincipal modo proximo))
    | .emiteNovo destino => .dec₃ (.restauraNovo destino) (.guardaNovo destino)
    | .guardaNovo destino => .pushWork₁ .tick (.tickNovo destino)
    | .tickNovo destino => .pushOutput .tick (.emiteNovo destino)
    | .restauraNovo destino => .popWork₁ (depoisNovoCorrente destino) (fun _ => .incrementaRestauro destino)
    | .incrementaRestauro destino => .inc₃ (.restauraNovo destino)
    | .fimCPrincipalFinal proximo => .pushOutput .fimC (.avancaFinal proximo)
    | .avancaFinal proximo => .inc₃ (.despachaFinal proximo)
    | .despachaFinal none => .jump .limpa
    | .despachaFinal (some .fimF) => .jump .finalF
    | .despachaFinal (some _) => .jump .inicio
    | .fimCPrincipalDuplo c proximo => .pushOutput .fimC (.litFAmarraUm c proximo)
    | .litFAmarraUm c proximo => .pushOutput .litF (.emiteNovo (.amarraUmNeg c proximo))
    | .positivoAmarraUm c proximo => .pushOutput .litT (.avancaAmarraUm c proximo)
    | .avancaAmarraUm c proximo => .inc₃ (.emiteNovo (.amarraUmPos c proximo))
    | .fimCAmarraUm c proximo => .pushOutput .fimC (.negativoAmarraDois c proximo)
    | .negativoAmarraDois c proximo => .pushOutput .litF (.voltaAmarraDois c proximo)
    | .voltaAmarraDois c proximo =>
        .dec₃ (.emiteNovo (.amarraDois c proximo)) (.emiteNovo (.amarraDois c proximo))
    | .avancaAmarraDois c proximo => .inc₃ (.ladoQ c proximo)
    | .ladoQ c proximo => .pushOutput (marcadorCorrente c) (.ticksQ c proximo)
    | .ticksQ c proximo => .dec₂ (.fimCQ c proximo) (.tickQ c proximo)
    | .tickQ c proximo => .pushOutput .tick (.incrementaQ c proximo)
    | .incrementaQ c proximo => .inc₁ (.ticksQ c proximo)
    | .fimCQ c proximo => .pushOutput .fimC (.depoisDuplo c proximo)
    | .depoisDuplo c proximo => .jump (despachaDuploCorrente c proximo)
    | .finalF => .pushOutput .fimF .finalSep
    | .finalSep => .pushOutput .sep .limpa
    | .limpa => .dec₃ .drena .limpa
    | .drena => .popInput .fim (fun _ => .drena)
    | .fim => .halt

/-- Configuração completa; a segunda fita e o segundo buffer permanecem vazios. -/
def correnteCfg (rotulo : CorrenteLabel) (entrada saida trabalho : List Simbolo)
    (c1 c2 c3 : List Unit) (buffer : Option Simbolo := none) (teste : Bool := false) :
    BuilderCfg correnteProgram :=
  { initialCfg correnteProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    work₁ := trabalho
    counter₁ := c1
    counter₂ := c2
    counter₃ := c3 }

private abbrev passoCorrente : Option (BuilderCfg correnteProgram) → Option (BuilderCfg correnteProgram) :=
  flip Option.bind (step correnteProgram)

private theorem corrente_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := by
  rw [Function.iterate_add_apply, hxy, hyz]

private def corrente_evals {c d : BuilderCfg correnteProgram} {n : ℕ}
    (h : passoCorrente^[n] (some c) = some d) :
    EvalsToInTime (step correnteProgram) c (some d) n :=
  ⟨⟨n, h⟩, le_rfl⟩

private theorem replicate_mais_um_corrente {α : Type} (n : ℕ) (a : α) (rest : List α) :
    List.replicate n a ++ a :: rest = List.replicate (n + 1) a ++ rest := by
  simp [List.replicate_succ', List.append_assoc]

/-! Semântica funcional total do controlador, com saída reversa. -/
mutual
  private def inicioCorrente (base pos : ℕ) (entrada saida : List Simbolo) : List Simbolo :=
    match entrada with
    | [] => saida
    | .litT :: rest => atualCorrente base pos true 0 rest saida
    | .litF :: rest => atualCorrente base pos false 0 rest saida
    | .fimF :: _ => Simbolo.sep :: Simbolo.fimF :: saida
    | _ :: rest => inicioCorrente base pos rest saida
  termination_by 10 * entrada.length
  decreasing_by
    all_goals first
      | omega
      | (simp only [List.length_cons]; omega)

  private def atualCorrente (base pos : ℕ) (b : Bool) (i : ℕ)
      (entrada saida : List Simbolo) : List Simbolo :=
    match entrada with
    | [] => finalCorrente base pos i b none [] saida
    | .tick :: rest => atualCorrente base pos b (i + 1) rest saida
    | .litT :: rest => seguinteCorrente base pos b i true 0 rest saida
    | .litF :: rest => seguinteCorrente base pos b i false 0 rest saida
    | s :: rest => finalCorrente base pos i b (some s) rest saida
  termination_by 10 * entrada.length + 4
  decreasing_by
    all_goals first
      | omega
      | (simp only [List.length_cons]; omega)

  private def seguinteCorrente (base pos : ℕ) (b : Bool) (i : ℕ) (c : Bool) (j : ℕ)
      (entrada saida : List Simbolo) : List Simbolo :=
    match entrada with
    | [] =>
        (codificaPrincipalCorrente base (pos + 1) j c).reverse ++
          (codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida
    | .tick :: rest => seguinteCorrente base pos b i c (j + 1) rest saida
    | s :: rest => duploCorrente base pos i j b c (some s) rest saida
  termination_by 10 * entrada.length + 3
  decreasing_by
    all_goals first
      | omega
      | (simp only [List.length_cons]; omega)

  private def finalCorrente (base pos i : ℕ) (b : Bool) (proximo : Option Simbolo)
      (rest saida : List Simbolo) : List Simbolo :=
    let saida' := (codificaPrincipalCorrente base pos i b).reverse ++ saida
    match proximo with
    | none => saida'
    | some .fimF => Simbolo.sep :: Simbolo.fimF :: saida'
    | some _ => inicioCorrente base (pos + 1) rest saida'
  termination_by 10 * rest.length + 1
  decreasing_by all_goals omega

  private def duploCorrente (base pos i j : ℕ) (b c : Bool) (proximo : Option Simbolo)
      (rest saida : List Simbolo) : List Simbolo :=
    let saida' := (codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida
    match proximo with
    | some .litT => seguinteCorrente base (pos + 1) c j true 0 rest saida'
    | some .litF => seguinteCorrente base (pos + 1) c j false 0 rest saida'
    | _ => finalCorrente base (pos + 1) j c proximo rest saida'
  termination_by 10 * rest.length + 4
  decreasing_by all_goals omega
end

/-- A carga da base consome somente o prefixo unário e passa ao controle da fórmula. -/
private def baseCorrente (base : ℕ) (entrada saida : List Simbolo) : List Simbolo :=
  match entrada with
  | [] => saida
  | .tick :: rest => baseCorrente (base + 1) rest saida
  | .litT :: rest => atualCorrente base 0 true 0 rest saida
  | .litF :: rest => atualCorrente base 0 false 0 rest saida
  | .fimF :: _ => Simbolo.sep :: Simbolo.fimF :: saida
  | _ :: rest => inicioCorrente base 0 rest saida
termination_by structural entrada

/-- A palavra reversa produzida pela máquina sobre qualquer entrada. -/
private def correnteNaEntrada (entrada : List Simbolo) : List Simbolo :=
  baseCorrente 0 entrada []

/-- A fita de uma fórmula não vazia separa a primeira cláusula. -/
private theorem fita_cons_corrente (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := by
  rw [fita_da_formula, fita_da_formula]
  simp [List.append_assoc]

/-- A codificação de uma cláusula não vazia separa o primeiro lado. -/
private theorem codificaClausula_cons_corrente (p : ℕ × Bool) (C : List (ℕ × Bool)) :
    codificaClausula (p :: C) = codificaLiteral p ++ codificaClausula C := by
  simp [codificaClausula, List.append_assoc]

/-- A leitura de ticks acumula exatamente o índice do lado atual. -/
private theorem atualCorrente_replicate (base pos i n : ℕ) (b : Bool)
    (rest saida : List Simbolo) :
    atualCorrente base pos b i (List.replicate n Simbolo.tick ++ rest) saida =
      atualCorrente base pos b (i + n) rest saida := by
  induction n generalizing i saida with
  | zero => simp
  | succ n ih =>
      simp only [List.replicate_succ, List.cons_append, atualCorrente]
      rw [ih]
      have h : i + 1 + n = i + (n + 1) := by omega
      rw [h]

/-- A leitura de ticks acumula exatamente o índice do segundo lado. -/
private theorem seguinteCorrente_replicate (base pos i j n : ℕ) (b c : Bool)
    (rest saida : List Simbolo) :
    seguinteCorrente base pos b i c j (List.replicate n Simbolo.tick ++ rest) saida =
      seguinteCorrente base pos b i c (j + n) rest saida := by
  induction n generalizing j saida with
  | zero => simp
  | succ n ih =>
      simp only [List.replicate_succ, List.cons_append, seguinteCorrente]
      rw [ih]
      have h : j + 1 + n = j + (n + 1) := by omega
      rw [h]

/-- Dois lados já lidos e os lados restantes produzem a corrente da cláusula inteira. -/
private theorem seguinteCorrente_lados (base pos i j : ℕ) (b c : Bool)
    (lados : List (ℕ × Bool)) (rest saida : List Simbolo) :
    seguinteCorrente base pos b i c j
        (lados.flatMap codificaLiteral ++ Simbolo.fimC :: rest) saida =
      (inicioCorrente base (pos + ((i, b) :: (j, c) :: lados).length) rest
        (((correnteDe (fun n => base + n) pos ((i, b) :: (j, c) :: lados)).flatMap
          codificaClausula).reverse ++ saida)) := by
  induction lados generalizing pos i j b c saida with
  | nil =>
      simp [seguinteCorrente, duploCorrente, finalCorrente, correnteDe,
        codificaDuploCorrente, clausulasDuplasCorrente, codificaPrincipalCorrente,
        List.reverse_append, List.append_assoc, Nat.add_comm, Nat.add_left_comm]
  | cons r lados ih =>
      rcases r with ⟨k, d⟩
      cases d <;>
        simp [List.flatMap_cons, codificaLiteral, List.cons_append, List.append_assoc,
          seguinteCorrente, duploCorrente]
      all_goals
        rw [seguinteCorrente_replicate]
        simp only [Nat.zero_add]
        rw [ih]
        simp [correnteDe, codificaDuploCorrente, clausulasDuplasCorrente,
          List.reverse_append, List.append_assoc, Nat.add_assoc, Nat.add_comm, Nat.add_left_comm]

/-- Uma cláusula inteira avança a posição por seu comprimento e acrescenta sua corrente reversa. -/
private theorem inicioCorrente_clausula (base pos : ℕ) (C : List (ℕ × Bool))
    (rest saida : List Simbolo) :
    inicioCorrente base pos (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) saida =
      (inicioCorrente base (pos + C.length) rest
        (((correnteDe (fun n => base + n) pos C).flatMap codificaClausula).reverse ++ saida)) := by
  cases C with
  | nil => simp [inicioCorrente, correnteDe]
  | cons p C =>
      rcases p with ⟨i, b⟩
      cases b <;>
        simp [List.flatMap_cons, codificaLiteral, List.cons_append, List.append_assoc,
          inicioCorrente]
      all_goals
        rw [atualCorrente_replicate]
        simp only [Nat.zero_add]
        cases C with
        | nil =>
            simp [atualCorrente, finalCorrente, correnteDe, codificaPrincipalCorrente]
        | cons q C =>
            rcases q with ⟨j, c⟩
            cases c <;>
              simp [List.flatMap_cons, codificaLiteral, List.cons_append, List.append_assoc,
                atualCorrente]
            all_goals
              rw [seguinteCorrente_replicate]
              simp only [Nat.zero_add]
              simpa using seguinteCorrente_lados base pos i j _ _ C rest saida

/-- A leitura da fita produz o reverso das correntes globais e dos marcadores finais. -/
private theorem inicioCorrente_formula (base pos : ℕ) (f : FormulaCrua) (saida : List Simbolo) :
    inicioCorrente base pos (codificaSoFormula f) saida =
      (((correntesDe (fun n => base + n) pos f).flatMap codificaClausula ++
        [Simbolo.fimF, Simbolo.sep]).reverse ++ saida) := by
  induction f generalizing pos saida with
  | nil => simp [fita_da_formula, inicioCorrente, correntesDe]
  | cons C f ih =>
      rw [fita_cons_corrente]
      have hfita : codificaClausula C ++ codificaSoFormula f =
          C.flatMap codificaLiteral ++ Simbolo.fimC :: codificaSoFormula f := by
        simp [codificaClausula, List.append_assoc]
      rw [hfita, inicioCorrente_clausula, ih]
      simp [correntesDe, List.flatMap_append, List.reverse_append, List.append_assoc]

/-- A base unária termina na posição inicial da fórmula, sem consumir seus símbolos duas vezes. -/
private theorem baseCorrente_replicate_formula (n base : ℕ) (f : FormulaCrua)
    (saida : List Simbolo) :
    baseCorrente base (List.replicate n Simbolo.tick ++ codificaSoFormula f) saida =
      inicioCorrente (base + n) 0 (codificaSoFormula f) saida := by
  induction n generalizing base saida with
  | zero =>
      simp only [List.replicate_zero, List.nil_append, Nat.add_zero]
      cases f with
      | nil => simp [fita_da_formula, baseCorrente, inicioCorrente]
      | cons C f =>
          rw [fita_cons_corrente]
          cases C with
          | nil => simp [codificaClausula, baseCorrente, inicioCorrente]
          | cons p C =>
              rw [codificaClausula_cons_corrente]
              rcases p with ⟨i, b⟩
              cases b <;> simp [codificaLiteral, baseCorrente, inicioCorrente, List.append_assoc]
  | succ n ih =>
      simp only [List.replicate_succ, List.cons_append, baseCorrente]
      rw [ih]
      have h : base + 1 + n = base + (n + 1) := by omega
      rw [h]

/-- A preparação seguida da corrente produz exatamente a fita reversa de `comPares`. -/
private theorem correnteNaEntrada_canonica (f : FormulaCrua) :
    correnteNaEntrada (entradaBase f) = (codificaSoFormula (comPares f)).reverse := by
  rw [correnteNaEntrada, entradaBase, palavraBase, baseCorrente_replicate_formula]
  simp only [Nat.zero_add]
  rw [inicioCorrente_formula, fita_da_formula (comPares f)]
  simp only [List.append_nil, comPares]
  have hnovas : (fun n => (codificaSoFormula f).length + n) = novas f := by
    funext n
    rfl
  rw [hnovas]

/-! Execução dos laços locais de emissão. -/

/-- O contador original vira ticks na saída e fica vazio. -/
private theorem principal_ticks_eval (b : Bool) (modo : Option Bool) (proximo : Option Simbolo)
    (i : ℕ) (rest saida : List Simbolo) (c2 c3 : List Unit)
    (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[2 * i + 1]
      (some (correnteCfg (.ticksPrincipal b modo proximo) rest saida []
        (List.replicate i ()) c2 c3 buffer teste)) =
      some (correnteCfg (.litNovoPrincipal b modo proximo) rest
        (List.replicate i Simbolo.tick ++ saida) [] [] c2 c3 buffer false) := by
  induction i generalizing saida teste with
  | zero => rfl
  | succ i ih =>
      have h2 : passoCorrente^[2]
          (some (correnteCfg (.ticksPrincipal b modo proximo) rest saida []
            (List.replicate (i + 1) ()) c2 c3 buffer teste)) =
          some (correnteCfg (.ticksPrincipal b modo proximo) rest (Simbolo.tick :: saida) []
            (List.replicate i ()) c2 c3 buffer true) := by
        simp only [List.replicate_succ]
        rfl
      have h := corrente_compor passoCorrente h2 (ih (Simbolo.tick :: saida) true)
      have hclock : (2 * i + 1) + 2 = 2 * (i + 1) + 1 := by omega
      rw [hclock] at h
      have ht := replicate_mais_um_corrente i Simbolo.tick saida
      rw [ht] at h
      exact h

/-- A emissão do índice novo o transfere temporariamente para `work₁`. -/
private theorem novo_emite_eval (destino : DestinoNovoCorrente) (u : ℕ)
    (rest saida trabalho : List Simbolo) (c1 c2 : List Unit)
    (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[3 * u + 1]
      (some (correnteCfg (.emiteNovo destino) rest saida trabalho c1 c2
        (List.replicate u ()) buffer teste)) =
      some (correnteCfg (.restauraNovo destino) rest
        (List.replicate u Simbolo.tick ++ saida) (List.replicate u Simbolo.tick ++ trabalho)
        c1 c2 [] buffer false) := by
  induction u generalizing saida trabalho teste with
  | zero => rfl
  | succ u ih =>
      have h3 : passoCorrente^[3]
          (some (correnteCfg (.emiteNovo destino) rest saida trabalho c1 c2
            (List.replicate (u + 1) ()) buffer teste)) =
          some (correnteCfg (.emiteNovo destino) rest (Simbolo.tick :: saida)
            (Simbolo.tick :: trabalho) c1 c2 (List.replicate u ()) buffer true) := by
        simp only [List.replicate_succ]
        rfl
      have h := corrente_compor passoCorrente h3
        (ih (Simbolo.tick :: saida) (Simbolo.tick :: trabalho) true)
      have hclock : (3 * u + 1) + 3 = 3 * (u + 1) + 1 := by omega
      rw [hclock] at h
      have ht := replicate_mais_um_corrente u Simbolo.tick saida
      have hw := replicate_mais_um_corrente u Simbolo.tick trabalho
      rw [ht, hw] at h
      exact h

/-- A restauração devolve todas as unidades ao terceiro contador e limpa o buffer. -/
private theorem novo_restaura_eval (destino : DestinoNovoCorrente) (u : ℕ)
    (rest saida : List Simbolo) (c1 c2 base3 : List Unit) (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[2 * u + 1]
      (some (correnteCfg (.restauraNovo destino) rest saida
        (List.replicate u Simbolo.tick) c1 c2 base3 buffer teste)) =
      some (correnteCfg (depoisNovoCorrente destino) rest saida [] c1 c2
        (List.replicate u () ++ base3) none teste) := by
  induction u generalizing base3 buffer with
  | zero => rfl
  | succ u ih =>
      have h2 : passoCorrente^[2]
          (some (correnteCfg (.restauraNovo destino) rest saida
            (List.replicate (u + 1) Simbolo.tick) c1 c2 base3 buffer teste)) =
          some (correnteCfg (.restauraNovo destino) rest saida
            (List.replicate u Simbolo.tick) c1 c2 (() :: base3) (some Simbolo.tick) teste) := by
        simp only [List.replicate_succ]
        rfl
      have h := corrente_compor passoCorrente h2 (ih (() :: base3) (some Simbolo.tick))
      have hclock : (2 * u + 1) + 2 = 2 * (u + 1) + 1 := by omega
      rw [hclock] at h
      have hc := replicate_mais_um_corrente u () base3
      rw [hc] at h
      exact h

/-- Copiar e emitir o índice novo preserva seu valor e deixa o trabalho vazio. -/
private theorem novo_copia_eval (destino : DestinoNovoCorrente) (u : ℕ)
    (rest saida : List Simbolo) (c1 c2 : List Unit) (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[5 * u + 2]
      (some (correnteCfg (.emiteNovo destino) rest saida [] c1 c2
        (List.replicate u ()) buffer teste)) =
      some (correnteCfg (depoisNovoCorrente destino) rest
        (List.replicate u Simbolo.tick ++ saida) [] c1 c2 (List.replicate u ()) none false) := by
  have hE := novo_emite_eval destino u rest saida [] c1 c2 buffer teste
  have hR := novo_restaura_eval destino u rest
    (List.replicate u Simbolo.tick ++ saida) c1 c2 [] buffer false
  simp only [List.append_nil] at hE hR
  have h := corrente_compor passoCorrente hE hR
  have hclock : (2 * u + 1) + (3 * u + 1) = 5 * u + 2 := by omega
  rw [hclock] at h
  exact h

/-- O segundo lado é emitido e transferido ao primeiro contador. -/
private theorem q_ticks_eval (c : Bool) (proximo : Option Simbolo) (j : ℕ)
    (rest saida : List Simbolo) (base1 c3 : List Unit) (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[3 * j + 1]
      (some (correnteCfg (.ticksQ c proximo) rest saida [] base1
        (List.replicate j ()) c3 buffer teste)) =
      some (correnteCfg (.fimCQ c proximo) rest
        (List.replicate j Simbolo.tick ++ saida) [] (List.replicate j () ++ base1) []
        c3 buffer false) := by
  induction j generalizing saida base1 teste with
  | zero => rfl
  | succ j ih =>
      have h3 : passoCorrente^[3]
          (some (correnteCfg (.ticksQ c proximo) rest saida [] base1
            (List.replicate (j + 1) ()) c3 buffer teste)) =
          some (correnteCfg (.ticksQ c proximo) rest (Simbolo.tick :: saida) []
            (() :: base1) (List.replicate j ()) c3 buffer true) := by
        simp only [List.replicate_succ]
        rfl
      have h := corrente_compor passoCorrente h3
        (ih (Simbolo.tick :: saida) (() :: base1) true)
      have hclock : (3 * j + 1) + 3 = 3 * (j + 1) + 1 := by omega
      rw [hclock] at h
      have ht := replicate_mais_um_corrente j Simbolo.tick saida
      have hc := replicate_mais_um_corrente j () base1
      rw [ht, hc] at h
      exact h

/-- A cláusula principal final é emitida e a posição global avança uma unidade. -/
private def principalFinal_bloco (base pos i : ℕ) (b : Bool) (proximo : Option Simbolo)
    (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
    EvalsToInTime (step correnteProgram)
      (correnteCfg (.principal b none proximo) rest saida []
        (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)
      (some (correnteCfg (.despachaFinal proximo) rest
        ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
        (List.replicate (base + pos + 1) ()) none false))
      (5 * (base + pos) + 2 * i + 7) := by
  have h1 : passoCorrente^[1]
      (some (correnteCfg (.principal b none proximo) rest saida []
        (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)) =
      some (correnteCfg (.ticksPrincipal b none proximo) rest (marcadorCorrente b :: saida) []
        (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste) := by rfl
  have h01 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _
    (corrente_evals h1) (corrente_evals (principal_ticks_eval b none proximo i rest
      (marcadorCorrente b :: saida) [] (List.replicate (base + pos) ()) buffer teste))
  have h2 : passoCorrente^[1]
      (some (correnteCfg (.litNovoPrincipal b none proximo) rest
        (List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida) [] [] []
        (List.replicate (base + pos) ()) buffer false)) =
      some (correnteCfg (.emiteNovo (.principalFinal proximo)) rest
        (Simbolo.litT :: List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] [] (List.replicate (base + pos) ()) buffer false) := by rfl
  have h02 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h01 (corrente_evals h2)
  have hC := corrente_evals (novo_copia_eval (.principalFinal proximo) (base + pos) rest
    (Simbolo.litT :: List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
    [] [] buffer false)
  simp only [depoisNovoCorrente] at hC
  have h03 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h02 hC
  have hE : passoCorrente^[2]
      (some (correnteCfg (.fimCPrincipalFinal proximo) rest
        (List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
          List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] [] (List.replicate (base + pos) ()) none false)) =
      some (correnteCfg (.despachaFinal proximo) rest
        (Simbolo.fimC :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
          List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] [] (() :: List.replicate (base + pos) ()) none false) := by rfl
  have h := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h03
    (by simpa [List.append_assoc] using corrente_evals hE)
  refine ⟨⟨h.steps, ?_⟩, ?_⟩
  · simpa [codificaPrincipalCorrente, codificaClausula, codificaLiteral, marcadorCorrente,
      List.reverse_append, List.reverse_replicate, List.replicate_succ, List.append_assoc] using
      h.evals_in_steps
  · apply h.steps_le_m.trans
    omega

/-- Um tick comuta com um bloco unário, preservando a continuação. -/
private theorem tick_replicate_cons_corrente (n : ℕ) (rest : List Simbolo) :
    Simbolo.tick :: (List.replicate n Simbolo.tick ++ rest) =
      List.replicate n Simbolo.tick ++ Simbolo.tick :: rest := by
  induction n with
  | zero => rfl
  | succ n ih =>
      simp only [List.replicate_succ, List.cons_append]
      rw [ih]

/-- As três cláusulas de um lado não final são emitidas sem perder o lado seguinte. -/
private def principalDuplo_bloco (base pos i j : ℕ) (b c : Bool) (proximo : Option Simbolo)
    (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
    EvalsToInTime (step correnteProgram)
      (correnteCfg (.principal b (some c) proximo) rest saida []
        (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ()) buffer teste)
      (some (correnteCfg (.depoisDuplo c proximo) rest
        ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
        (List.replicate j ()) [] (List.replicate (base + pos + 1) ()) none false))
      (20 * (base + pos) + 2 * i + 3 * j + 27) := by
  have h1 : passoCorrente^[1]
      (some (correnteCfg (.principal b (some c) proximo) rest saida []
        (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ()) buffer teste)) =
      some (correnteCfg (.ticksPrincipal b (some c) proximo) rest (marcadorCorrente b :: saida) []
        (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ()) buffer teste) := by rfl
  have h01 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _
    (corrente_evals h1) (corrente_evals (principal_ticks_eval b (some c) proximo i rest
      (marcadorCorrente b :: saida) (List.replicate j ()) (List.replicate (base + pos) ())
      buffer teste))
  have h2 : passoCorrente^[1]
      (some (correnteCfg (.litNovoPrincipal b (some c) proximo) rest
        (List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida) [] []
        (List.replicate j ()) (List.replicate (base + pos) ()) buffer false)) =
      some (correnteCfg (.emiteNovo (.principalDuplo c proximo)) rest
        (Simbolo.litT :: List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] (List.replicate j ()) (List.replicate (base + pos) ()) buffer false) := by rfl
  have h02 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h01 (corrente_evals h2)
  have hC1 := corrente_evals (novo_copia_eval (.principalDuplo c proximo) (base + pos) rest
    (Simbolo.litT :: List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
    [] (List.replicate j ()) buffer false)
  simp only [depoisNovoCorrente] at hC1
  have h03 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h02 hC1
  have hA : passoCorrente^[2]
      (some (correnteCfg (.fimCPrincipalDuplo c proximo) rest
        (List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
          List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] (List.replicate j ()) (List.replicate (base + pos) ()) none false)) =
      some (correnteCfg (.emiteNovo (.amarraUmNeg c proximo)) rest
        (Simbolo.litF :: Simbolo.fimC :: List.replicate (base + pos) Simbolo.tick ++
          Simbolo.litT :: List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] (List.replicate j ()) (List.replicate (base + pos) ()) none false) := by rfl
  have h04 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h03
    (by simpa [List.append_assoc] using corrente_evals hA)
  have hC2 := corrente_evals (novo_copia_eval (.amarraUmNeg c proximo) (base + pos) rest
    (Simbolo.litF :: Simbolo.fimC :: List.replicate (base + pos) Simbolo.tick ++
      Simbolo.litT :: List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
    [] (List.replicate j ()) none false)
  simp only [depoisNovoCorrente] at hC2
  have h05 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h04
    (by simpa [List.append_assoc] using hC2)
  have hB : passoCorrente^[2]
      (some (correnteCfg (.positivoAmarraUm c proximo) rest
        (List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
          List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
            List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] (List.replicate j ()) (List.replicate (base + pos) ()) none false)) =
      some (correnteCfg (.emiteNovo (.amarraUmPos c proximo)) rest
        (Simbolo.litT :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF ::
          Simbolo.fimC :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
            List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] (List.replicate j ()) (() :: List.replicate (base + pos) ()) none false) := by rfl
  have h06 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h05
    (by simpa [List.append_assoc] using corrente_evals hB)
  have hC3 := corrente_evals (novo_copia_eval (.amarraUmPos c proximo) (base + pos + 1) rest
    (Simbolo.litT :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF ::
      Simbolo.fimC :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
        List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
    [] (List.replicate j ()) none false)
  simp only [List.replicate_succ, depoisNovoCorrente] at hC3
  have h07 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h06
    (by simpa [List.append_assoc, List.replicate_succ] using hC3)
  have hD : passoCorrente^[3]
      (some (correnteCfg (.fimCAmarraUm c proximo) rest
        (List.replicate (base + pos + 1) Simbolo.tick ++ Simbolo.litT ::
          List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
            List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
              List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] (List.replicate j ()) (List.replicate (base + pos + 1) ()) none false)) =
      some (correnteCfg (.emiteNovo (.amarraDois c proximo)) rest
        (Simbolo.litF :: Simbolo.fimC :: List.replicate (base + pos + 1) Simbolo.tick ++
          Simbolo.litT :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF ::
            Simbolo.fimC :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
              List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] (List.replicate j ()) (List.replicate (base + pos) ()) none true) := by
    simp only [List.replicate_succ]
    rfl
  have h08 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h07
    (by simpa [List.append_assoc, List.replicate_succ] using corrente_evals hD)
  have hC4 := corrente_evals (novo_copia_eval (.amarraDois c proximo) (base + pos) rest
    (Simbolo.litF :: Simbolo.fimC :: List.replicate (base + pos + 1) Simbolo.tick ++
      Simbolo.litT :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF ::
        Simbolo.fimC :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
          List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
    [] (List.replicate j ()) none true)
  simp only [depoisNovoCorrente] at hC4
  have h09 := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h08
    (by simpa [List.append_assoc, List.replicate_succ] using hC4)
  have hE : passoCorrente^[2]
      (some (correnteCfg (.avancaAmarraDois c proximo) rest
        (List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
          List.replicate (base + pos + 1) Simbolo.tick ++ Simbolo.litT ::
            List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
              List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
                List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] (List.replicate j ()) (List.replicate (base + pos) ()) none false)) =
      some (correnteCfg (.ticksQ c proximo) rest
        (marcadorCorrente c :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF ::
          Simbolo.fimC :: List.replicate (base + pos + 1) Simbolo.tick ++ Simbolo.litT ::
            List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
              List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
                List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] [] (List.replicate j ()) (() :: List.replicate (base + pos) ()) none false) := by rfl
  have h0Q := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h09
    (by simpa [List.append_assoc, List.replicate_succ] using corrente_evals hE)
  have hQ := corrente_evals (q_ticks_eval c proximo j rest
    (marcadorCorrente c :: List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF ::
      Simbolo.fimC :: List.replicate (base + pos + 1) Simbolo.tick ++ Simbolo.litT ::
        List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
          List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
            List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
    [] (() :: List.replicate (base + pos) ()) none false)
  simp only [List.append_nil] at hQ
  have h0F := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h0Q
    (by simpa [List.append_assoc, List.replicate_succ] using hQ)
  have hF : passoCorrente^[1]
      (some (correnteCfg (.fimCQ c proximo) rest
        (List.replicate j Simbolo.tick ++ marcadorCorrente c ::
          List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
            List.replicate (base + pos + 1) Simbolo.tick ++ Simbolo.litT ::
              List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
                List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
                  List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] (List.replicate j ()) [] (() :: List.replicate (base + pos) ()) none false)) =
      some (correnteCfg (.depoisDuplo c proximo) rest
        (Simbolo.fimC :: List.replicate j Simbolo.tick ++ marcadorCorrente c ::
          List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
            List.replicate (base + pos + 1) Simbolo.tick ++ Simbolo.litT ::
              List.replicate (base + pos) Simbolo.tick ++ Simbolo.litF :: Simbolo.fimC ::
                List.replicate (base + pos) Simbolo.tick ++ Simbolo.litT ::
                  List.replicate i Simbolo.tick ++ marcadorCorrente b :: saida)
        [] (List.replicate j ()) [] (() :: List.replicate (base + pos) ()) none false) := by rfl
  have h := EvalsToInTime.trans (step correnteProgram) _ _ _ _ _ h0F
    (by simpa [List.append_assoc, List.replicate_succ] using corrente_evals hF)
  refine ⟨⟨h.steps, ?_⟩, ?_⟩
  · simp only [codificaDuploCorrente, clausulasDuplasCorrente]
    rw [← Nat.add_assoc base pos 1]
    simpa [codificaClausula, codificaLiteral, marcadorCorrente,
      List.reverse_append, List.reverse_replicate, List.replicate_succ,
      tick_replicate_cons_corrente, List.append_assoc] using h.evals_in_steps
  · apply h.steps_le_m.trans
    omega

/-! Limpeza e parada comum a todos os caminhos. -/

/-- A limpeza esvazia o terceiro contador e devolve o teste a falso. -/
private theorem limpa_corrente_eval (u : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[u + 1]
      (some (correnteCfg .limpa rest saida [] [] [] (List.replicate u ()) buffer teste)) =
      some (correnteCfg .drena rest saida [] [] [] [] buffer false) := by
  induction u generalizing teste with
  | zero => rfl
  | succ u ih =>
      have h1 : passoCorrente^[1]
          (some (correnteCfg .limpa rest saida [] [] [] (List.replicate (u + 1) ()) buffer teste)) =
          some (correnteCfg .limpa rest saida [] [] [] (List.replicate u ()) buffer true) := by
        simp only [List.replicate_succ]
        rfl
      exact corrente_compor passoCorrente h1 (ih true)

/-- A drenagem consome toda a entrada e limpa o primeiro buffer. -/
private theorem drena_corrente_eval (rest saida : List Simbolo) (buffer : Option Simbolo) :
    passoCorrente^[rest.length + 1]
      (some (correnteCfg .drena rest saida [] [] [] [] buffer false)) =
      some (correnteCfg .fim [] saida [] [] [] [] none false) := by
  induction rest generalizing buffer with
  | nil => rfl
  | cons s rest ih =>
      have h1 : passoCorrente^[1]
          (some (correnteCfg .drena (s :: rest) saida [] [] [] [] buffer false)) =
          some (correnteCfg .drena rest saida [] [] [] [] (some s) false) := by rfl
      have h := corrente_compor passoCorrente h1 (ih (some s))
      simpa using h

/-- A limpeza, a drenagem e o `halt` produzem uma configuração final legítima. -/
private def terminaCorrente_run (u : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    EvalsTo (step correnteProgram)
      (correnteCfg .limpa rest saida [] [] [] (List.replicate u ()) buffer teste)
      (some (haltCfg correnteProgram saida)) := by
  have hL := limpa_corrente_eval u rest saida buffer teste
  have hD := drena_corrente_eval rest saida buffer
  have hF : passoCorrente^[1]
      (some (correnteCfg .fim [] saida [] [] [] [] none false)) =
      some (haltCfg correnteProgram saida) := by
    simp [correnteCfg, correnteProgram, initialCfg, haltCfg, step, stepOp, flip]
  have h := corrente_compor passoCorrente (corrente_compor passoCorrente hL hD) hF
  exact ⟨_, h⟩

/-- Os dois marcadores finais são seguidos da limpeza e da parada. -/
private def finalFCorrente_run (u : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    EvalsTo (step correnteProgram)
      (correnteCfg .finalF rest saida [] [] [] (List.replicate u ()) buffer teste)
      (some (haltCfg correnteProgram (Simbolo.sep :: Simbolo.fimF :: saida))) := by
  have h2 : passoCorrente^[2]
      (some (correnteCfg .finalF rest saida [] [] [] (List.replicate u ()) buffer teste)) =
      some (correnteCfg .limpa rest (Simbolo.sep :: Simbolo.fimF :: saida) [] [] []
        (List.replicate u ()) buffer teste) := by rfl
  have h := EvalsTo.trans (step correnteProgram) _ _ _
    ⟨2, h2⟩ (terminaCorrente_run u rest (Simbolo.sep :: Simbolo.fimF :: saida) buffer teste)
  exact ⟨h.steps, h.evals_in_steps⟩

/-! Execução total do controlador, ainda separada da cota polinomial. -/
mutual
  private def inicioCorrente_run (base pos : ℕ) (entrada saida : List Simbolo)
      (buffer : Option Simbolo) (teste : Bool) :
      EvalsTo (step correnteProgram)
        (correnteCfg .inicio entrada saida [] [] [] (List.replicate (base + pos) ()) buffer teste)
        (some (haltCfg correnteProgram (inicioCorrente base pos entrada saida))) := by
    cases entrada with
    | nil =>
        have h1 : passoCorrente^[1]
            (some (correnteCfg .inicio [] saida [] [] []
              (List.replicate (base + pos) ()) buffer teste)) =
            some (correnteCfg .limpa [] saida [] [] []
              (List.replicate (base + pos) ()) none teste) := by rfl
        have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
          (terminaCorrente_run (base + pos) [] saida none teste)
        exact ⟨h.steps, by simpa [inicioCorrente] using h.evals_in_steps⟩
    | cons s rest =>
        cases s with
        | litT =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg .inicio (Simbolo.litT :: rest) saida [] [] []
                  (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg (.atual true) rest saida [] [] []
                  (List.replicate (base + pos) ()) (some Simbolo.litT) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (atualCorrente_run base pos true 0 rest saida (some Simbolo.litT) teste)
            exact ⟨h.steps, by simpa [inicioCorrente] using h.evals_in_steps⟩
        | litF =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg .inicio (Simbolo.litF :: rest) saida [] [] []
                  (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg (.atual false) rest saida [] [] []
                  (List.replicate (base + pos) ()) (some Simbolo.litF) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (atualCorrente_run base pos false 0 rest saida (some Simbolo.litF) teste)
            exact ⟨h.steps, by simpa [inicioCorrente] using h.evals_in_steps⟩
        | fimF =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg .inicio (Simbolo.fimF :: rest) saida [] [] []
                  (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg .finalF rest saida [] [] []
                  (List.replicate (base + pos) ()) (some Simbolo.fimF) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (finalFCorrente_run (base + pos) rest saida (some Simbolo.fimF) teste)
            exact ⟨h.steps, by simpa [inicioCorrente] using h.evals_in_steps⟩
        | zero =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg .inicio (Simbolo.zero :: rest) saida [] [] []
                  (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg .inicio rest saida [] [] []
                  (List.replicate (base + pos) ()) (some Simbolo.zero) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (inicioCorrente_run base pos rest saida (some Simbolo.zero) teste)
            exact ⟨h.steps, by simpa [inicioCorrente] using h.evals_in_steps⟩
        | um =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg .inicio (Simbolo.um :: rest) saida [] [] []
                  (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg .inicio rest saida [] [] []
                  (List.replicate (base + pos) ()) (some Simbolo.um) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (inicioCorrente_run base pos rest saida (some Simbolo.um) teste)
            exact ⟨h.steps, by simpa [inicioCorrente] using h.evals_in_steps⟩
        | tick =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg .inicio (Simbolo.tick :: rest) saida [] [] []
                  (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg .inicio rest saida [] [] []
                  (List.replicate (base + pos) ()) (some Simbolo.tick) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (inicioCorrente_run base pos rest saida (some Simbolo.tick) teste)
            exact ⟨h.steps, by simpa [inicioCorrente] using h.evals_in_steps⟩
        | fimC =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg .inicio (Simbolo.fimC :: rest) saida [] [] []
                  (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg .inicio rest saida [] [] []
                  (List.replicate (base + pos) ()) (some Simbolo.fimC) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (inicioCorrente_run base pos rest saida (some Simbolo.fimC) teste)
            exact ⟨h.steps, by simpa [inicioCorrente] using h.evals_in_steps⟩
        | sep =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg .inicio (Simbolo.sep :: rest) saida [] [] []
                  (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg .inicio rest saida [] [] []
                  (List.replicate (base + pos) ()) (some Simbolo.sep) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (inicioCorrente_run base pos rest saida (some Simbolo.sep) teste)
            exact ⟨h.steps, by simpa [inicioCorrente] using h.evals_in_steps⟩
  termination_by 10 * entrada.length
  decreasing_by
    all_goals first
      | omega
      | (simp only [List.length_cons]; omega)

  private def atualCorrente_run (base pos : ℕ) (b : Bool) (i : ℕ)
      (entrada saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
      EvalsTo (step correnteProgram)
        (correnteCfg (.atual b) entrada saida [] (List.replicate i ()) []
          (List.replicate (base + pos) ()) buffer teste)
        (some (haltCfg correnteProgram (atualCorrente base pos b i entrada saida))) := by
    cases entrada with
    | nil =>
        have h1 : passoCorrente^[1]
            (some (correnteCfg (.atual b) [] saida [] (List.replicate i ()) []
              (List.replicate (base + pos) ()) buffer teste)) =
            some (correnteCfg (.principal b none none) [] saida [] (List.replicate i ()) []
              (List.replicate (base + pos) ()) none teste) := by rfl
        have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
          (finalCorrente_run base pos i b none [] saida none teste)
        exact ⟨h.steps, by simpa [atualCorrente] using h.evals_in_steps⟩
    | cons s rest =>
        cases s with
        | tick =>
            have h2 : passoCorrente^[2]
                (some (correnteCfg (.atual b) (Simbolo.tick :: rest) saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg (.atual b) rest saida [] (List.replicate (i + 1) ()) []
                  (List.replicate (base + pos) ()) (some Simbolo.tick) teste) := by
              simp only [List.replicate_succ]
              rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨2, h2⟩
              (atualCorrente_run base pos b (i + 1) rest saida (some Simbolo.tick) teste)
            exact ⟨h.steps, by simpa [atualCorrente] using h.evals_in_steps⟩
        | litT =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.atual b) (Simbolo.litT :: rest) saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg (.seguinte b true) rest saida [] (List.replicate i ()) []
                  (List.replicate (base + pos) ()) (some Simbolo.litT) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (seguinteCorrente_run base pos b i true 0 rest saida (some Simbolo.litT) teste)
            exact ⟨h.steps, by simpa [atualCorrente] using h.evals_in_steps⟩
        | litF =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.atual b) (Simbolo.litF :: rest) saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg (.seguinte b false) rest saida [] (List.replicate i ()) []
                  (List.replicate (base + pos) ()) (some Simbolo.litF) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (seguinteCorrente_run base pos b i false 0 rest saida (some Simbolo.litF) teste)
            exact ⟨h.steps, by simpa [atualCorrente] using h.evals_in_steps⟩
        | zero =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.atual b) (Simbolo.zero :: rest) saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg (.principal b none (some Simbolo.zero)) rest saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) (some Simbolo.zero) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (finalCorrente_run base pos i b (some Simbolo.zero) rest saida (some Simbolo.zero) teste)
            exact ⟨h.steps, by simpa [atualCorrente] using h.evals_in_steps⟩
        | um =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.atual b) (Simbolo.um :: rest) saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg (.principal b none (some Simbolo.um)) rest saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) (some Simbolo.um) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (finalCorrente_run base pos i b (some Simbolo.um) rest saida (some Simbolo.um) teste)
            exact ⟨h.steps, by simpa [atualCorrente] using h.evals_in_steps⟩
        | fimC =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.atual b) (Simbolo.fimC :: rest) saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg (.principal b none (some Simbolo.fimC)) rest saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) (some Simbolo.fimC) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (finalCorrente_run base pos i b (some Simbolo.fimC) rest saida (some Simbolo.fimC) teste)
            exact ⟨h.steps, by simpa [atualCorrente] using h.evals_in_steps⟩
        | fimF =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.atual b) (Simbolo.fimF :: rest) saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg (.principal b none (some Simbolo.fimF)) rest saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) (some Simbolo.fimF) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (finalCorrente_run base pos i b (some Simbolo.fimF) rest saida (some Simbolo.fimF) teste)
            exact ⟨h.steps, by simpa [atualCorrente] using h.evals_in_steps⟩
        | sep =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.atual b) (Simbolo.sep :: rest) saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)) =
                some (correnteCfg (.principal b none (some Simbolo.sep)) rest saida []
                  (List.replicate i ()) [] (List.replicate (base + pos) ()) (some Simbolo.sep) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (finalCorrente_run base pos i b (some Simbolo.sep) rest saida (some Simbolo.sep) teste)
            exact ⟨h.steps, by simpa [atualCorrente] using h.evals_in_steps⟩
  termination_by 10 * entrada.length + 4
  decreasing_by
    all_goals first
      | omega
      | (simp only [List.length_cons]; omega)

  private def seguinteCorrente_run (base pos : ℕ) (b : Bool) (i : ℕ) (c : Bool) (j : ℕ)
      (entrada saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
      EvalsTo (step correnteProgram)
        (correnteCfg (.seguinte b c) entrada saida [] (List.replicate i ()) (List.replicate j ())
          (List.replicate (base + pos) ()) buffer teste)
        (some (haltCfg correnteProgram (seguinteCorrente base pos b i c j entrada saida))) := by
    cases entrada with
    | nil =>
        have h1 : passoCorrente^[1]
            (some (correnteCfg (.seguinte b c) [] saida [] (List.replicate i ())
              (List.replicate j ()) (List.replicate (base + pos) ()) buffer teste)) =
            some (correnteCfg (.principal b (some c) none) [] saida [] (List.replicate i ())
              (List.replicate j ()) (List.replicate (base + pos) ()) none teste) := by rfl
        have hB : EvalsTo (step correnteProgram)
            (correnteCfg (.principal b (some c) none) [] saida [] (List.replicate i ())
              (List.replicate j ()) (List.replicate (base + pos) ()) none teste)
            (some (correnteCfg (.depoisDuplo c none) []
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
              (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) := by
          let h0 := (principalDuplo_bloco base pos i j b c none [] saida none teste).toEvalsTo
          exact ⟨h0.steps, by simpa only [Nat.add_assoc] using h0.evals_in_steps⟩
        have h01 := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩ hB
        have h2 : passoCorrente^[1]
            (some (correnteCfg (.depoisDuplo c none) []
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
              (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) =
            some (correnteCfg (.principal c none none) []
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
              (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false) := by rfl
        have h02 := EvalsTo.trans (step correnteProgram) _ _ _ h01 ⟨1, h2⟩
        have hF := principalFinal_bloco base (pos + 1) j c none []
          ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false
        have h03 := EvalsTo.trans (step correnteProgram) _ _ _ h02 hF.toEvalsTo
        have hPassoT : passoCorrente^[1]
            (some (correnteCfg (.despachaFinal none) []
              ((codificaPrincipalCorrente base (pos + 1) j c).reverse ++
                (codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) [] [] []
              (List.replicate (base + (pos + 1) + 1) ()) none false)) =
            some (correnteCfg .limpa []
              ((codificaPrincipalCorrente base (pos + 1) j c).reverse ++
                (codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) [] [] []
              (List.replicate (base + (pos + 1) + 1) ()) none false) := by rfl
        have h04 := EvalsTo.trans (step correnteProgram) _ _ _ h03
          ⟨1, by simpa [List.append_assoc] using hPassoT⟩
        let hT0 := terminaCorrente_run (base + (pos + 1) + 1) []
          (((codificaPrincipalCorrente base (pos + 1) j c).reverse ++
            (codificaDuploCorrente base pos (i, b) (j, c)).reverse) ++ saida) none false
        have hT : EvalsTo (step correnteProgram)
            (correnteCfg .limpa []
              ((codificaPrincipalCorrente base (pos + 1) j c).reverse ++
                ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida)) [] [] []
              (List.replicate (base + (pos + 1) + 1) ()) none false)
            (some (haltCfg correnteProgram
              ((codificaPrincipalCorrente base (pos + 1) j c).reverse ++
                ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida)))) :=
          ⟨hT0.steps, by simpa [List.append_assoc] using hT0.evals_in_steps⟩
        have h := EvalsTo.trans (step correnteProgram) _ _ _ h04 hT
        exact ⟨h.steps, by simpa [seguinteCorrente, List.append_assoc] using h.evals_in_steps⟩
    | cons s rest =>
        cases s with
        | tick =>
            have h2 : passoCorrente^[2]
                (some (correnteCfg (.seguinte b c) (Simbolo.tick :: rest) saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  buffer teste)) =
                some (correnteCfg (.seguinte b c) rest saida [] (List.replicate i ())
                  (List.replicate (j + 1) ()) (List.replicate (base + pos) ())
                  (some Simbolo.tick) teste) := by
              simp only [List.replicate_succ]
              rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨2, h2⟩
              (seguinteCorrente_run base pos b i c (j + 1) rest saida (some Simbolo.tick) teste)
            exact ⟨h.steps, by simpa [seguinteCorrente] using h.evals_in_steps⟩
        | litT =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.seguinte b c) (Simbolo.litT :: rest) saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  buffer teste)) =
                some (correnteCfg (.principal b (some c) (some Simbolo.litT)) rest saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  (some Simbolo.litT) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (duploCorrente_run base pos i j b c (some Simbolo.litT) rest saida
                (some Simbolo.litT) teste)
            exact ⟨h.steps, by simpa [seguinteCorrente] using h.evals_in_steps⟩
        | litF =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.seguinte b c) (Simbolo.litF :: rest) saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  buffer teste)) =
                some (correnteCfg (.principal b (some c) (some Simbolo.litF)) rest saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  (some Simbolo.litF) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (duploCorrente_run base pos i j b c (some Simbolo.litF) rest saida
                (some Simbolo.litF) teste)
            exact ⟨h.steps, by simpa [seguinteCorrente] using h.evals_in_steps⟩
        | zero =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.seguinte b c) (Simbolo.zero :: rest) saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  buffer teste)) =
                some (correnteCfg (.principal b (some c) (some Simbolo.zero)) rest saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  (some Simbolo.zero) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (duploCorrente_run base pos i j b c (some Simbolo.zero) rest saida
                (some Simbolo.zero) teste)
            exact ⟨h.steps, by simpa [seguinteCorrente] using h.evals_in_steps⟩
        | um =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.seguinte b c) (Simbolo.um :: rest) saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  buffer teste)) =
                some (correnteCfg (.principal b (some c) (some Simbolo.um)) rest saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  (some Simbolo.um) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (duploCorrente_run base pos i j b c (some Simbolo.um) rest saida
                (some Simbolo.um) teste)
            exact ⟨h.steps, by simpa [seguinteCorrente] using h.evals_in_steps⟩
        | fimC =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.seguinte b c) (Simbolo.fimC :: rest) saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  buffer teste)) =
                some (correnteCfg (.principal b (some c) (some Simbolo.fimC)) rest saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  (some Simbolo.fimC) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (duploCorrente_run base pos i j b c (some Simbolo.fimC) rest saida
                (some Simbolo.fimC) teste)
            exact ⟨h.steps, by simpa [seguinteCorrente] using h.evals_in_steps⟩
        | fimF =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.seguinte b c) (Simbolo.fimF :: rest) saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  buffer teste)) =
                some (correnteCfg (.principal b (some c) (some Simbolo.fimF)) rest saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  (some Simbolo.fimF) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (duploCorrente_run base pos i j b c (some Simbolo.fimF) rest saida
                (some Simbolo.fimF) teste)
            exact ⟨h.steps, by simpa [seguinteCorrente] using h.evals_in_steps⟩
        | sep =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.seguinte b c) (Simbolo.sep :: rest) saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  buffer teste)) =
                some (correnteCfg (.principal b (some c) (some Simbolo.sep)) rest saida []
                  (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ())
                  (some Simbolo.sep) teste) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
              (duploCorrente_run base pos i j b c (some Simbolo.sep) rest saida
                (some Simbolo.sep) teste)
            exact ⟨h.steps, by simpa [seguinteCorrente] using h.evals_in_steps⟩
  termination_by 10 * entrada.length + 3
  decreasing_by
    all_goals first
      | omega
      | (simp only [List.length_cons]; omega)

  private def finalCorrente_run (base pos i : ℕ) (b : Bool) (proximo : Option Simbolo)
      (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
      EvalsTo (step correnteProgram)
        (correnteCfg (.principal b none proximo) rest saida [] (List.replicate i ()) []
          (List.replicate (base + pos) ()) buffer teste)
        (some (haltCfg correnteProgram (finalCorrente base pos i b proximo rest saida))) := by
    have hB : EvalsTo (step correnteProgram)
        (correnteCfg (.principal b none proximo) rest saida [] (List.replicate i ()) []
          (List.replicate (base + pos) ()) buffer teste)
        (some (correnteCfg (.despachaFinal proximo) rest
          ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
          (List.replicate (base + (pos + 1)) ()) none false)) := by
      let h0 := (principalFinal_bloco base pos i b proximo rest saida buffer teste).toEvalsTo
      exact ⟨h0.steps, by simpa only [Nat.add_assoc] using h0.evals_in_steps⟩
    cases proximo with
    | none =>
        have h1 : passoCorrente^[1]
            (some (correnteCfg (.despachaFinal none) rest
              ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
              (List.replicate (base + (pos + 1)) ()) none false)) =
            some (correnteCfg .limpa rest
              ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
              (List.replicate (base + (pos + 1)) ()) none false) := by rfl
        have h := EvalsTo.trans (step correnteProgram) _ _ _
          (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
          (terminaCorrente_run (base + (pos + 1)) rest
            ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false)
        exact ⟨h.steps, by simpa [finalCorrente] using h.evals_in_steps⟩
    | some s =>
        cases s with
        | fimF =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.despachaFinal (some Simbolo.fimF)) rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg .finalF rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (finalFCorrente_run (base + (pos + 1)) rest
                ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [finalCorrente] using h.evals_in_steps⟩
        | zero =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.despachaFinal (some Simbolo.zero)) rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg .inicio rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (inicioCorrente_run base (pos + 1) rest
                ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [finalCorrente] using h.evals_in_steps⟩
        | um =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.despachaFinal (some Simbolo.um)) rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg .inicio rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (inicioCorrente_run base (pos + 1) rest
                ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [finalCorrente] using h.evals_in_steps⟩
        | tick =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.despachaFinal (some Simbolo.tick)) rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg .inicio rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (inicioCorrente_run base (pos + 1) rest
                ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [finalCorrente] using h.evals_in_steps⟩
        | litT =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.despachaFinal (some Simbolo.litT)) rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg .inicio rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (inicioCorrente_run base (pos + 1) rest
                ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [finalCorrente] using h.evals_in_steps⟩
        | litF =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.despachaFinal (some Simbolo.litF)) rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg .inicio rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (inicioCorrente_run base (pos + 1) rest
                ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [finalCorrente] using h.evals_in_steps⟩
        | fimC =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.despachaFinal (some Simbolo.fimC)) rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg .inicio rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (inicioCorrente_run base (pos + 1) rest
                ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [finalCorrente] using h.evals_in_steps⟩
        | sep =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.despachaFinal (some Simbolo.sep)) rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg .inicio rest
                  ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
                  (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (inicioCorrente_run base (pos + 1) rest
                ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [finalCorrente] using h.evals_in_steps⟩
  termination_by 10 * rest.length + 1
  decreasing_by all_goals omega

  private def duploCorrente_run (base pos i j : ℕ) (b c : Bool) (proximo : Option Simbolo)
      (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
      EvalsTo (step correnteProgram)
        (correnteCfg (.principal b (some c) proximo) rest saida []
          (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ()) buffer teste)
        (some (haltCfg correnteProgram (duploCorrente base pos i j b c proximo rest saida))) := by
    have hB : EvalsTo (step correnteProgram)
        (correnteCfg (.principal b (some c) proximo) rest saida []
          (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ()) buffer teste)
        (some (correnteCfg (.depoisDuplo c proximo) rest
          ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
          (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) := by
      let h0 := (principalDuplo_bloco base pos i j b c proximo rest saida buffer teste).toEvalsTo
      exact ⟨h0.steps, by simpa only [Nat.add_assoc] using h0.evals_in_steps⟩
    cases proximo with
    | none =>
        have h1 : passoCorrente^[1]
            (some (correnteCfg (.depoisDuplo c none) rest
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
              (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) =
            some (correnteCfg (.principal c none none) rest
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
              (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false) := by rfl
        have h := EvalsTo.trans (step correnteProgram) _ _ _
          (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
          (finalCorrente_run base (pos + 1) j c none rest
            ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false)
        exact ⟨h.steps, by simpa [duploCorrente] using h.evals_in_steps⟩
    | some s =>
        cases s with
        | litT =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.depoisDuplo c (some Simbolo.litT)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg (.seguinte c true) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (seguinteCorrente_run base (pos + 1) c j true 0 rest
                ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [duploCorrente] using h.evals_in_steps⟩
        | litF =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.depoisDuplo c (some Simbolo.litF)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg (.seguinte c false) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (seguinteCorrente_run base (pos + 1) c j false 0 rest
                ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [duploCorrente] using h.evals_in_steps⟩
        | zero =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.depoisDuplo c (some Simbolo.zero)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg (.principal c none (some Simbolo.zero)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (finalCorrente_run base (pos + 1) j c (some Simbolo.zero) rest
                ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [duploCorrente] using h.evals_in_steps⟩
        | um =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.depoisDuplo c (some Simbolo.um)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg (.principal c none (some Simbolo.um)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (finalCorrente_run base (pos + 1) j c (some Simbolo.um) rest
                ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [duploCorrente] using h.evals_in_steps⟩
        | tick =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.depoisDuplo c (some Simbolo.tick)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg (.principal c none (some Simbolo.tick)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (finalCorrente_run base (pos + 1) j c (some Simbolo.tick) rest
                ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [duploCorrente] using h.evals_in_steps⟩
        | fimC =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.depoisDuplo c (some Simbolo.fimC)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg (.principal c none (some Simbolo.fimC)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (finalCorrente_run base (pos + 1) j c (some Simbolo.fimC) rest
                ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [duploCorrente] using h.evals_in_steps⟩
        | fimF =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.depoisDuplo c (some Simbolo.fimF)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg (.principal c none (some Simbolo.fimF)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (finalCorrente_run base (pos + 1) j c (some Simbolo.fimF) rest
                ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [duploCorrente] using h.evals_in_steps⟩
        | sep =>
            have h1 : passoCorrente^[1]
                (some (correnteCfg (.depoisDuplo c (some Simbolo.sep)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false)) =
                some (correnteCfg (.principal c none (some Simbolo.sep)) rest
                  ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
                  (List.replicate j ()) [] (List.replicate (base + (pos + 1)) ()) none false) := by rfl
            have h := EvalsTo.trans (step correnteProgram) _ _ _
              (EvalsTo.trans (step correnteProgram) _ _ _ hB ⟨1, h1⟩)
              (finalCorrente_run base (pos + 1) j c (some Simbolo.sep) rest
                ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false)
            exact ⟨h.steps, by simpa [duploCorrente] using h.evals_in_steps⟩
  termination_by 10 * rest.length + 4
  decreasing_by all_goals omega
end

/-- A carga da base executa a semântica total e termina com recursos limpos. -/
private def baseCorrente_run (base : ℕ) (entrada saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    EvalsTo (step correnteProgram)
      (correnteCfg .cargaBase entrada saida [] [] [] (List.replicate base ()) buffer teste)
      (some (haltCfg correnteProgram (baseCorrente base entrada saida))) := by
  cases entrada with
  | nil =>
      have h1 : passoCorrente^[1]
          (some (correnteCfg .cargaBase [] saida [] [] [] (List.replicate base ()) buffer teste)) =
          some (correnteCfg .limpa [] saida [] [] [] (List.replicate base ()) none teste) := by rfl
      have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
        (terminaCorrente_run base [] saida none teste)
      exact ⟨h.steps, by simpa [baseCorrente] using h.evals_in_steps⟩
  | cons s rest =>
      cases s with
      | tick =>
          have h2 : passoCorrente^[2]
              (some (correnteCfg .cargaBase (Simbolo.tick :: rest) saida [] [] []
                (List.replicate base ()) buffer teste)) =
              some (correnteCfg .cargaBase rest saida [] [] []
                (List.replicate (base + 1) ()) (some Simbolo.tick) teste) := by
            simp only [List.replicate_succ]
            rfl
          have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨2, h2⟩
            (baseCorrente_run (base + 1) rest saida (some Simbolo.tick) teste)
          exact ⟨h.steps, by simpa [baseCorrente] using h.evals_in_steps⟩
      | litT =>
          have h1 : passoCorrente^[1]
              (some (correnteCfg .cargaBase (Simbolo.litT :: rest) saida [] [] []
                (List.replicate base ()) buffer teste)) =
              some (correnteCfg (.atual true) rest saida [] [] []
                (List.replicate base ()) (some Simbolo.litT) teste) := by rfl
          have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
            (atualCorrente_run base 0 true 0 rest saida (some Simbolo.litT) teste)
          exact ⟨h.steps, by simpa [baseCorrente] using h.evals_in_steps⟩
      | litF =>
          have h1 : passoCorrente^[1]
              (some (correnteCfg .cargaBase (Simbolo.litF :: rest) saida [] [] []
                (List.replicate base ()) buffer teste)) =
              some (correnteCfg (.atual false) rest saida [] [] []
                (List.replicate base ()) (some Simbolo.litF) teste) := by rfl
          have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
            (atualCorrente_run base 0 false 0 rest saida (some Simbolo.litF) teste)
          exact ⟨h.steps, by simpa [baseCorrente] using h.evals_in_steps⟩
      | fimF =>
          have h1 : passoCorrente^[1]
              (some (correnteCfg .cargaBase (Simbolo.fimF :: rest) saida [] [] []
                (List.replicate base ()) buffer teste)) =
              some (correnteCfg .finalF rest saida [] [] []
                (List.replicate base ()) (some Simbolo.fimF) teste) := by rfl
          have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
            (finalFCorrente_run base rest saida (some Simbolo.fimF) teste)
          exact ⟨h.steps, by simpa [baseCorrente] using h.evals_in_steps⟩
      | zero =>
          have h1 : passoCorrente^[1]
              (some (correnteCfg .cargaBase (Simbolo.zero :: rest) saida [] [] []
                (List.replicate base ()) buffer teste)) =
              some (correnteCfg .inicio rest saida [] [] []
                (List.replicate base ()) (some Simbolo.zero) teste) := by rfl
          have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
            (inicioCorrente_run base 0 rest saida (some Simbolo.zero) teste)
          exact ⟨h.steps, by simpa [baseCorrente] using h.evals_in_steps⟩
      | um =>
          have h1 : passoCorrente^[1]
              (some (correnteCfg .cargaBase (Simbolo.um :: rest) saida [] [] []
                (List.replicate base ()) buffer teste)) =
              some (correnteCfg .inicio rest saida [] [] []
                (List.replicate base ()) (some Simbolo.um) teste) := by rfl
          have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
            (inicioCorrente_run base 0 rest saida (some Simbolo.um) teste)
          exact ⟨h.steps, by simpa [baseCorrente] using h.evals_in_steps⟩
      | fimC =>
          have h1 : passoCorrente^[1]
              (some (correnteCfg .cargaBase (Simbolo.fimC :: rest) saida [] [] []
                (List.replicate base ()) buffer teste)) =
              some (correnteCfg .inicio rest saida [] [] []
                (List.replicate base ()) (some Simbolo.fimC) teste) := by rfl
          have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
            (inicioCorrente_run base 0 rest saida (some Simbolo.fimC) teste)
          exact ⟨h.steps, by simpa [baseCorrente] using h.evals_in_steps⟩
      | sep =>
          have h1 : passoCorrente^[1]
              (some (correnteCfg .cargaBase (Simbolo.sep :: rest) saida [] [] []
                (List.replicate base ()) buffer teste)) =
              some (correnteCfg .inicio rest saida [] [] []
                (List.replicate base ()) (some Simbolo.sep) teste) := by rfl
          have h := EvalsTo.trans (step correnteProgram) _ _ _ ⟨1, h1⟩
            (inicioCorrente_run base 0 rest saida (some Simbolo.sep) teste)
          exact ⟨h.steps, by simpa [baseCorrente] using h.evals_in_steps⟩
termination_by structural entrada

/-- A execução completa desde `initialCfg`, antes do empacotamento temporal. -/
private def correnteNaEntrada_execucao (entrada : List Simbolo) :
    EvalsTo (step correnteProgram) (initialCfg correnteProgram entrada)
      (some (haltCfg correnteProgram (correnteNaEntrada entrada))) := by
  have h := baseCorrente_run 0 entrada [] none false
  exact ⟨h.steps, by
    simpa [correnteNaEntrada, correnteCfg, correnteProgram, initialCfg] using h.evals_in_steps⟩

/-- Passos exatos da limpeza, drenagem e parada. -/
private theorem terminaCorrente_steps (u : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    (terminaCorrente_run u rest saida buffer teste).steps = u + rest.length + 3 := by
  simp [terminaCorrente_run]
  omega

/-- Passos exatos da emissão dos marcadores finais seguida da parada. -/
private theorem finalFCorrente_steps (u : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    (finalFCorrente_run u rest saida buffer teste).steps = u + rest.length + 5 := by
  simp [finalFCorrente_run, EvalsTo.trans, terminaCorrente_steps]

/-- Envelope quadrático comum às execuções com orçamento `L`. -/
private def orcamentoCorrente (L n : ℕ) : ℕ := 1000 * (L + 1) * (n + 1) + 1000

/-- O envelope aumenta por uma parcela fixa quando a entrada tem um símbolo a mais. -/
private theorem orcamentoCorrente_succ (L n : ℕ) :
    orcamentoCorrente L (n + 1) = orcamentoCorrente L n + 1000 * (L + 1) := by
  simp only [orcamentoCorrente]
  ring

/-- A projeção temporal não altera o número de passos. -/
private theorem toEvalsTo_steps {σ : Type} {f : σ → Option σ} {a : σ} {b : Option σ} {m : ℕ}
    (h : EvalsToInTime f a b m) : h.toEvalsTo.steps = h.steps := rfl

/-- Um lookahead presente já consumiu um símbolo; o vazio não consumiu nenhum. -/
private def custoProximo : Option Simbolo → ℕ
  | none => 0
  | some _ => 1

/-! Cota da leitura no estado inicial, sem simplificar definições recursivas. -/
mutual
  private theorem inicioCorrente_steps_le (L base pos : ℕ) (entrada saida : List Simbolo)
      (buffer : Option Simbolo) (teste : Bool)
      (hL : base + pos + entrada.length ≤ L) :
      (inicioCorrente_run base pos entrada saida buffer teste).steps ≤
        orcamentoCorrente L entrada.length := by
    cases entrada with
    | nil =>
        rw [inicioCorrente_run]
        simp only [EvalsTo.trans, terminaCorrente_steps]
        simp only [List.length_nil, orcamentoCorrente, Nat.zero_add, Nat.mul_one]
        omega
    | cons s rest =>
        simp only [List.length_cons] at hL
        cases s with
        | litT =>
            have h := atualCorrente_steps_le L base pos true 0 rest saida (some Simbolo.litT) teste
              (by omega)
            rw [inicioCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | litF =>
            have h := atualCorrente_steps_le L base pos false 0 rest saida (some Simbolo.litF) teste
              (by omega)
            rw [inicioCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | fimF =>
            rw [inicioCorrente_run]
            simp only [EvalsTo.trans, finalFCorrente_steps, List.length_cons, orcamentoCorrente_succ]
            omega
        | zero =>
            have h := inicioCorrente_steps_le L base pos rest saida (some Simbolo.zero) teste (by omega)
            rw [inicioCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | um =>
            have h := inicioCorrente_steps_le L base pos rest saida (some Simbolo.um) teste (by omega)
            rw [inicioCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | tick =>
            have h := inicioCorrente_steps_le L base pos rest saida (some Simbolo.tick) teste (by omega)
            rw [inicioCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | fimC =>
            have h := inicioCorrente_steps_le L base pos rest saida (some Simbolo.fimC) teste (by omega)
            rw [inicioCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | sep =>
            have h := inicioCorrente_steps_le L base pos rest saida (some Simbolo.sep) teste (by omega)
            rw [inicioCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
  termination_by 10 * entrada.length
  decreasing_by
    all_goals
      simp_wf
      try subst entrada
      try simp only [List.length_cons]
      try omega

  private theorem atualCorrente_steps_le (L base pos : ℕ) (b : Bool) (i : ℕ)
      (entrada saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool)
      (hL : base + pos + i + entrada.length ≤ L) :
      (atualCorrente_run base pos b i entrada saida buffer teste).steps ≤
        orcamentoCorrente L entrada.length + 100 * (L + 1) := by
    cases entrada with
    | nil =>
        have h := finalCorrente_steps_le L base pos i b none [] saida none teste (by simp only [custoProximo]; omega)
        rw [atualCorrente_run]
        simp only [EvalsTo.trans, ]
        omega
    | cons s rest =>
        simp only [List.length_cons] at hL
        cases s with
        | tick =>
            have h := atualCorrente_steps_le L base pos b (i + 1) rest saida (some Simbolo.tick) teste
              (by omega)
            rw [atualCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | litT =>
            have h := seguinteCorrente_steps_le L base pos b i true 0 rest saida
              (some Simbolo.litT) teste (by omega)
            rw [atualCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | litF =>
            have h := seguinteCorrente_steps_le L base pos b i false 0 rest saida
              (some Simbolo.litF) teste (by omega)
            rw [atualCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | zero =>
            have h := finalCorrente_steps_le L base pos i b (some Simbolo.zero) rest saida
              (some Simbolo.zero) teste (by simp only [custoProximo]; omega)
            rw [atualCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | um =>
            have h := finalCorrente_steps_le L base pos i b (some Simbolo.um) rest saida
              (some Simbolo.um) teste (by simp only [custoProximo]; omega)
            rw [atualCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | fimC =>
            have h := finalCorrente_steps_le L base pos i b (some Simbolo.fimC) rest saida
              (some Simbolo.fimC) teste (by simp only [custoProximo]; omega)
            rw [atualCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | fimF =>
            have h := finalCorrente_steps_le L base pos i b (some Simbolo.fimF) rest saida
              (some Simbolo.fimF) teste (by simp only [custoProximo]; omega)
            rw [atualCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | sep =>
            have h := finalCorrente_steps_le L base pos i b (some Simbolo.sep) rest saida
              (some Simbolo.sep) teste (by simp only [custoProximo]; omega)
            rw [atualCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
  termination_by 10 * entrada.length + 4
  decreasing_by
    all_goals
      simp_wf
      try subst entrada
      try simp only [List.length_cons]
      try omega

  private theorem seguinteCorrente_steps_le (L base pos : ℕ) (b : Bool) (i : ℕ) (c : Bool) (j : ℕ)
      (entrada saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool)
      (hL : base + pos + i + j + entrada.length + 1 ≤ L) :
      (seguinteCorrente_run base pos b i c j entrada saida buffer teste).steps ≤
        orcamentoCorrente L entrada.length + 100 * (L + 1) := by
    cases entrada with
    | nil =>
        have hD := (principalDuplo_bloco base pos i j b c none [] saida none teste).steps_le_m
        have hF := (principalFinal_bloco base (pos + 1) j c none []
          ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false).steps_le_m
        rw [seguinteCorrente_run]
        simp only [EvalsTo.trans, terminaCorrente_steps]
        omega
    | cons s rest =>
        simp only [List.length_cons] at hL
        cases s with
        | tick =>
            have h := seguinteCorrente_steps_le L base pos b i c (j + 1) rest saida
              (some Simbolo.tick) teste (by omega)
            rw [seguinteCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | litT =>
            have h := duploCorrente_steps_le L base pos i j b c (some Simbolo.litT) rest saida
              (some Simbolo.litT) teste (by simp only [custoProximo]; omega)
            rw [seguinteCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | litF =>
            have h := duploCorrente_steps_le L base pos i j b c (some Simbolo.litF) rest saida
              (some Simbolo.litF) teste (by simp only [custoProximo]; omega)
            rw [seguinteCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | zero =>
            have h := duploCorrente_steps_le L base pos i j b c (some Simbolo.zero) rest saida
              (some Simbolo.zero) teste (by simp only [custoProximo]; omega)
            rw [seguinteCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | um =>
            have h := duploCorrente_steps_le L base pos i j b c (some Simbolo.um) rest saida
              (some Simbolo.um) teste (by simp only [custoProximo]; omega)
            rw [seguinteCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | fimC =>
            have h := duploCorrente_steps_le L base pos i j b c (some Simbolo.fimC) rest saida
              (some Simbolo.fimC) teste (by simp only [custoProximo]; omega)
            rw [seguinteCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | fimF =>
            have h := duploCorrente_steps_le L base pos i j b c (some Simbolo.fimF) rest saida
              (some Simbolo.fimF) teste (by simp only [custoProximo]; omega)
            rw [seguinteCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
        | sep =>
            have h := duploCorrente_steps_le L base pos i j b c (some Simbolo.sep) rest saida
              (some Simbolo.sep) teste (by simp only [custoProximo]; omega)
            rw [seguinteCorrente_run]
            simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
            omega
  termination_by 10 * entrada.length + 3
  decreasing_by
    all_goals
      simp_wf
      try subst entrada
      try simp only [List.length_cons]
      try omega

  private theorem finalCorrente_steps_le (L base pos i : ℕ) (b : Bool) (proximo : Option Simbolo)
      (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool)
      (hL : base + pos + i + rest.length + custoProximo proximo ≤ L) :
      (finalCorrente_run base pos i b proximo rest saida buffer teste).steps ≤
        orcamentoCorrente L rest.length + 50 * (L + 1) := by
    have hB := (principalFinal_bloco base pos i b proximo rest saida buffer teste).steps_le_m
    cases proximo with
    | none =>
        simp only [custoProximo] at hL
        rw [finalCorrente_run]
        simp only [EvalsTo.trans, terminaCorrente_steps]
        omega
    | some s =>
        simp only [custoProximo] at hL
        cases s with
        | fimF =>
            rw [finalCorrente_run]
            simp only [EvalsTo.trans, finalFCorrente_steps]
            omega
        | zero =>
            have h := inicioCorrente_steps_le L base (pos + 1) rest
              ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false (by omega)
            rw [finalCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | um =>
            have h := inicioCorrente_steps_le L base (pos + 1) rest
              ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false (by omega)
            rw [finalCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | tick =>
            have h := inicioCorrente_steps_le L base (pos + 1) rest
              ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false (by omega)
            rw [finalCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | litT =>
            have h := inicioCorrente_steps_le L base (pos + 1) rest
              ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false (by omega)
            rw [finalCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | litF =>
            have h := inicioCorrente_steps_le L base (pos + 1) rest
              ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false (by omega)
            rw [finalCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | fimC =>
            have h := inicioCorrente_steps_le L base (pos + 1) rest
              ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false (by omega)
            rw [finalCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | sep =>
            have h := inicioCorrente_steps_le L base (pos + 1) rest
              ((codificaPrincipalCorrente base pos i b).reverse ++ saida) none false (by omega)
            rw [finalCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
  termination_by 10 * rest.length + 1
  decreasing_by all_goals omega

  private theorem duploCorrente_steps_le (L base pos i j : ℕ) (b c : Bool)
      (proximo : Option Simbolo) (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool)
      (hL : base + pos + i + j + rest.length + 1 + custoProximo proximo ≤ L) :
      (duploCorrente_run base pos i j b c proximo rest saida buffer teste).steps ≤
        orcamentoCorrente L rest.length + 200 * (L + 1) := by
    have hD := (principalDuplo_bloco base pos i j b c proximo rest saida buffer teste).steps_le_m
    cases proximo with
    | none =>
        simp only [custoProximo] at hL
        have h := finalCorrente_steps_le L base (pos + 1) j c none rest
          ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false (by simp only [custoProximo]; omega)
        rw [duploCorrente_run]
        simp only [EvalsTo.trans, ]
        omega
    | some s =>
        simp only [custoProximo] at hL
        cases s with
        | litT =>
            have h := seguinteCorrente_steps_le L base (pos + 1) c j true 0 rest
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false (by omega)
            rw [duploCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | litF =>
            have h := seguinteCorrente_steps_le L base (pos + 1) c j false 0 rest
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false (by omega)
            rw [duploCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | zero =>
            have h := finalCorrente_steps_le L base (pos + 1) j c (some Simbolo.zero) rest
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false (by simp only [custoProximo]; omega)
            rw [duploCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | um =>
            have h := finalCorrente_steps_le L base (pos + 1) j c (some Simbolo.um) rest
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false (by simp only [custoProximo]; omega)
            rw [duploCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | tick =>
            have h := finalCorrente_steps_le L base (pos + 1) j c (some Simbolo.tick) rest
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false (by simp only [custoProximo]; omega)
            rw [duploCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | fimC =>
            have h := finalCorrente_steps_le L base (pos + 1) j c (some Simbolo.fimC) rest
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false (by simp only [custoProximo]; omega)
            rw [duploCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | fimF =>
            have h := finalCorrente_steps_le L base (pos + 1) j c (some Simbolo.fimF) rest
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false (by simp only [custoProximo]; omega)
            rw [duploCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
        | sep =>
            have h := finalCorrente_steps_le L base (pos + 1) j c (some Simbolo.sep) rest
              ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) none false (by simp only [custoProximo]; omega)
            rw [duploCorrente_run]
            simp only [EvalsTo.trans, ]
            omega
  termination_by 10 * rest.length + 4
  decreasing_by all_goals omega
end

/-- A carga da base também respeita o envelope quadrático. -/
private theorem baseCorrente_steps_le (L base : ℕ) (entrada saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) (hL : base + entrada.length ≤ L) :
    (baseCorrente_run base entrada saida buffer teste).steps ≤ orcamentoCorrente L entrada.length := by
  cases entrada with
  | nil =>
      rw [baseCorrente_run]
      simp only [EvalsTo.trans, terminaCorrente_steps]
      simp only [List.length_nil, orcamentoCorrente, Nat.zero_add, Nat.mul_one]
      omega
  | cons s rest =>
      simp only [List.length_cons] at hL
      cases s with
      | tick =>
          have h := baseCorrente_steps_le L (base + 1) rest saida (some Simbolo.tick) teste (by omega)
          rw [baseCorrente_run]
          simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
          omega
      | litT =>
          have h := atualCorrente_steps_le L base 0 true 0 rest saida (some Simbolo.litT) teste
            (by omega)
          rw [baseCorrente_run]
          simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
          omega
      | litF =>
          have h := atualCorrente_steps_le L base 0 false 0 rest saida (some Simbolo.litF) teste
            (by omega)
          rw [baseCorrente_run]
          simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
          omega
      | fimF =>
          rw [baseCorrente_run]
          simp only [EvalsTo.trans, finalFCorrente_steps, List.length_cons, orcamentoCorrente_succ]
          omega
      | zero =>
          have h := inicioCorrente_steps_le L base 0 rest saida (some Simbolo.zero) teste (by omega)
          rw [baseCorrente_run]
          simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
          omega
      | um =>
          have h := inicioCorrente_steps_le L base 0 rest saida (some Simbolo.um) teste (by omega)
          rw [baseCorrente_run]
          simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
          omega
      | fimC =>
          have h := inicioCorrente_steps_le L base 0 rest saida (some Simbolo.fimC) teste (by omega)
          rw [baseCorrente_run]
          simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
          omega
      | sep =>
          have h := inicioCorrente_steps_le L base 0 rest saida (some Simbolo.sep) teste (by omega)
          rw [baseCorrente_run]
          simp only [EvalsTo.trans, List.length_cons, orcamentoCorrente_succ]
          omega
termination_by structural entrada

/-- A execução total tem cota quadrática no comprimento da entrada. -/
private theorem correnteNaEntrada_steps_le (entrada : List Simbolo) :
    (correnteNaEntrada_execucao entrada).steps ≤ orcamentoCorrente entrada.length entrada.length := by
  exact baseCorrente_steps_le entrada.length 0 entrada [] none false (by simp)

/-- A corrente, ainda com a saída reversa, tem TM2 de tempo quadrático. -/
noncomputable def correnteReversa_computaEmTempoPolinomial :
    TM2ComputableInPolyTime id id correnteNaEntrada := by
  let tempo : Polynomial ℕ :=
    1000 * (Polynomial.X + 1) * (Polynomial.X + 1) + 1000
  refine
    { tm := compile correnteProgram
      inputAlphabet := Equiv.refl _
      outputAlphabet := Equiv.refl _
      time := tempo
      outputsFun := ?_ }
  intro entrada
  have hE : EvalsToInTime (step correnteProgram) (initialCfg correnteProgram entrada)
      (some (haltCfg correnteProgram (correnteNaEntrada entrada)))
      (orcamentoCorrente entrada.length entrada.length) :=
    ⟨correnteNaEntrada_execucao entrada, correnteNaEntrada_steps_le entrada⟩
  have h := compile_evalsToInTime correnteProgram hE
  simp only [compile, Equiv.refl, List.map_id]
  have hcompiled : Turing.TM2OutputsInTime (compile correnteProgram)
      entrada (some (correnteNaEntrada entrada))
      (orcamentoCorrente entrada.length entrada.length) := by
    unfold Turing.TM2OutputsInTime
    simp only [Option.map_some]
    rw [← encodeCfg_initialCfg, ← encodeCfg_haltCfg]
    exact h
  refine ⟨hcompiled.toEvalsTo, hcompiled.steps_le_m.trans ?_⟩
  simp [tempo, orcamentoCorrente, Polynomial.eval_add, Polynomial.eval_mul,
    Polynomial.eval_ofNat, Polynomial.eval_X]

/-- A forma global tem TM2 polinomial: prepara a base, emite a corrente e reverte a saída. -/
noncomputable def comPares_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula comPares := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaBase_computaEmTempoPolinomial correnteReversa_computaEmTempoPolinomial
  let C1 := Classical.choice C0
  let C2 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C1
    (reverse_computableInPolyTime (Γ := Simbolo))
  let C := Classical.choice C2
  exact trocaSaida C (fun f => by
    simp [Function.comp_def, correnteNaEntrada_canonica])

/-- A passada dos lados dois a dois existe com máquina polinomial e sentido exato. -/
theorem a_passada_dos_dois_a_dois : PassadaDosDoisADois := by
  exact ⟨comPares, ⟨comPares_computaEmTempoPolinomial⟩,
    comPares_tem_asSetas, comPares_mesmo_sentido⟩

#print axioms entradaBase_computaEmTempoPolinomial
#print axioms correnteNaEntrada_canonica
#print axioms correnteNaEntrada_steps_le
#print axioms correnteReversa_computaEmTempoPolinomial
#print axioms comPares_computaEmTempoPolinomial
#print axioms a_passada_dos_dois_a_dois
#print axioms corrente_mesmo_sentido
#print axioms corrente_tem_asSetas
#print axioms comPares_mesmo_sentido
#print axioms comPares_tem_asSetas

end TGLExt.APassadaDosDoisADois
