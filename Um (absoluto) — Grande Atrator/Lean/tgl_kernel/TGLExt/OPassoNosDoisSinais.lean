import TGLExt.OSinalDadasAsPassadas
import TGLExt.OCriterioDoSinal

set_option autoImplicit false

/-!
# O passo de propagação nos dois sinais

As duplas de uma cláusula filtrada já ocorrem na cláusula original, e a inversão comuta com a
formação das duplas. Logo o passo duplo preserva a condição de Horn renomeável. A invariância por
renomeação e `satcru_propaga` preservam SAT. Quando o número de cláusulas não diminui, não há
unidade em nenhum dos dois sinais e o passo duplo é a identidade.

Prova-se `o_passo_nos_dois_sinais_decide : OPassoNosDoisSinaisDecide` (em toda fórmula Horn
renomeável, `n ≥ |f|` passos nos dois sinais e o teste da cláusula vazia dão o bit SAT) e
`sem_os_dois_a_dois_o_passo_erra` (a fórmula das quatro cláusulas de dois lados sobre duas
letras não tem Nome, e o decisor responde verdadeiro com qualquer número de passos).
[KNOWN: Henschen e Wos, 1974.] São fatos da função: não constroem máquina de fita.
-/

namespace TGLExt.OPassoNosDoisSinais

open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas
open TGLExt.AOperacaoEOSinal TGLExt.OSinalDadasAsPassadas

/-- O lado com o sinal trocado. -/
private def inverteLado (p : ℕ × Bool) : ℕ × Bool := (p.1, !p.2)

/-- Inverter não muda o número de cláusulas. -/
private theorem inverte_length (f : FormulaCrua) : (inverte f).length = f.length := by
  simp [inverte]

/-- Inverter duas vezes devolve a fórmula original. -/
private theorem inverte_inverte (f : FormulaCrua) : inverte (inverte f) = f := by
  simp [inverte, List.map_map, Function.comp_def]

/-- Inverter é a renomeação pela leitura constante verdadeira. -/
private theorem satcru_inverte (f : FormulaCrua) : SATcru (inverte f) ↔ SATcru f := by
  simpa [inverte, renomeia] using
    (TGLExt.OCriterioDoSinal.renomear_nao_muda_o_sentido f (fun _ => true))

/-- A inversão comuta com a formação das duplas de uma cláusula. -/
private theorem doisADoisDe_inverte (C : List (ℕ × Bool)) :
    doisADoisDe (C.map inverteLado) = (doisADoisDe C).map (List.map inverteLado) := by
  induction C with
  | nil => rfl
  | cons p C ih =>
      simp [doisADoisDe, List.map_map, Function.comp_def, inverteLado, ih]

/-- A inversão comuta com a formação das duplas de uma fórmula. -/
private theorem doisADois_inverte (f : FormulaCrua) :
    doisADois (inverte f) = inverte (doisADois f) := by
  induction f with
  | nil => rfl
  | cons C f ih =>
      simp only [doisADois, inverte, List.map_cons, List.flatMap_cons,
        List.map_append]
      simp only [doisADois, inverte] at ih
      change (f.map (List.map inverteLado)).flatMap doisADoisDe =
        (f.flatMap doisADoisDe).map (List.map inverteLado) at ih
      change doisADoisDe (C.map inverteLado) ++
          (f.map (List.map inverteLado)).flatMap doisADoisDe =
        (doisADoisDe C).map (List.map inverteLado) ++
          (f.flatMap doisADoisDe).map (List.map inverteLado)
      rw [doisADoisDe_inverte, ih]

/-- Toda dupla de uma cláusula filtrada já é uma dupla da cláusula original. -/
private theorem mem_doisADoisDe_filter {C D : List (ℕ × Bool)} (p : ℕ × Bool → Bool)
    (h : D ∈ doisADoisDe (C.filter p)) : D ∈ doisADoisDe C := by
  induction C generalizing D with
  | nil => simp [doisADoisDe] at h
  | cons a C ih =>
      by_cases ha : p a
      · have hf : (a :: C).filter p = a :: C.filter p := by simp [List.filter, ha]
        rw [hf] at h
        simp only [doisADoisDe] at h ⊢
        rcases List.mem_append.mp h with h | h
        · obtain ⟨q, hq, rfl⟩ := List.mem_map.mp h
          exact List.mem_append.mpr (Or.inl (List.mem_map.mpr
            ⟨q, (List.mem_filter.mp hq).1, rfl⟩))
        · exact List.mem_append.mpr (Or.inr (ih h))
      · have hf : (a :: C).filter p = C.filter p := by simp [List.filter, ha]
        rw [hf] at h
        simp only [doisADoisDe]
        exact List.mem_append.mpr (Or.inr (ih h))

/-- Fixar uma letra preserva a condição de Horn renomeável. -/
private theorem hornRenomeavel_fixa (f : FormulaCrua) (i : ℕ)
    (h : HornRenomeavel f) : HornRenomeavel (fixa i f) := by
  obtain ⟨x, hx⟩ := (satcru_sse_tem_nome _).mp h
  apply (satcru_sse_tem_nome _).mpr
  refine ⟨x, ?_⟩
  intro D hD
  obtain ⟨E, hE, hD'⟩ := List.mem_flatMap.mp hD
  obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hE
  obtain ⟨hCf, -⟩ := List.mem_filter.mp hC
  exact hx D (List.mem_flatMap.mpr ⟨C, hCf, mem_doisADoisDe_filter _ hD'⟩)

/-- O passo positivo preserva a condição de Horn renomeável. -/
private theorem hornRenomeavel_propaga {f : FormulaCrua}
    (h : HornRenomeavel f) : HornRenomeavel (propaga f) := by
  unfold propaga
  cases unidade f with
  | none => exact h
  | some i => exact hornRenomeavel_fixa f i h

/-- A inversão preserva a condição de Horn renomeável. -/
private theorem hornRenomeavel_inverte {f : FormulaCrua}
    (h : HornRenomeavel f) : HornRenomeavel (inverte f) := by
  change SATcru (doisADois (inverte f))
  rw [doisADois_inverte]
  exact (satcru_inverte _).mpr h

/-- O passo duplo preserva a condição de Horn renomeável. -/
private theorem hornRenomeavel_propagaD {f : FormulaCrua}
    (h : HornRenomeavel f) : HornRenomeavel (propagaD f) := by
  exact hornRenomeavel_inverte
    (hornRenomeavel_propaga (hornRenomeavel_inverte (hornRenomeavel_propaga h)))

/-- O passo duplo preserva SAT. -/
private theorem satcru_propagaD (f : FormulaCrua) : SATcru (propagaD f) ↔ SATcru f := by
  unfold propagaD
  exact (satcru_inverte _).trans
    ((satcru_propaga _).trans ((satcru_inverte _).trans (satcru_propaga f)))

/-- O passo duplo não aumenta o número de cláusulas. -/
private theorem propagaD_length_le (f : FormulaCrua) : (propagaD f).length ≤ f.length := by
  unfold propagaD
  rw [inverte_length]
  calc
    (propaga (inverte (propaga f))).length ≤ (inverte (propaga f)).length := propaga_length_le _
    _ = (propaga f).length := inverte_length _
    _ ≤ f.length := propaga_length_le f

/-- Se o passo duplo preserva o comprimento, não há unidade positiva. -/
private theorem unidade_none_de_passoD_length_eq {f : FormulaCrua}
    (h : (propagaD f).length = f.length) : unidade f = none := by
  have hlen := h
  unfold propagaD at hlen
  rw [inverte_length] at hlen
  by_contra hu
  have hlt := propaga_length_lt hu
  have hle := propaga_length_le (inverte (propaga f))
  rw [inverte_length] at hle
  omega

/-- Se o passo duplo preserva o comprimento, não há unidade negativa. -/
private theorem unidade_inverte_none_de_passoD_length_eq {f : FormulaCrua}
    (h : (propagaD f).length = f.length) : unidade (inverte f) = none := by
  have hlen := h
  unfold propagaD at hlen
  rw [inverte_length] at hlen
  by_contra hv
  have hu := unidade_none_de_passoD_length_eq h
  have hf := propaga_sem_unidade hu
  have hlt := propaga_length_lt hv
  rw [inverte_length] at hlt
  rw [hf] at hlen
  omega

/-- Se o passo duplo preserva o comprimento, ele é a identidade. -/
private theorem propagaD_eq_of_length_eq {f : FormulaCrua}
    (h : (propagaD f).length = f.length) : propagaD f = f := by
  have hu := unidade_none_de_passoD_length_eq h
  have hv := unidade_inverte_none_de_passoD_length_eq h
  unfold propagaD
  rw [propaga_sem_unidade hu, propaga_sem_unidade hv, inverte_inverte]

/-- Os passos duplos preservam SAT. -/
private theorem satcru_passosD (n : ℕ) (f : FormulaCrua) :
    SATcru (propagaD^[n] f) ↔ SATcru f := by
  induction n generalizing f with
  | zero => exact Iff.rfl
  | succ n ih =>
      rw [Function.iterate_succ_apply]
      exact (ih (propagaD f)).trans (satcru_propagaD f)

/-- Os passos duplos preservam a condição de Horn renomeável. -/
private theorem hornRenomeavel_passosD (n : ℕ) {f : FormulaCrua}
    (h : HornRenomeavel f) : HornRenomeavel (propagaD^[n] f) := by
  induction n generalizing f with
  | zero => exact h
  | succ n ih =>
      rw [Function.iterate_succ_apply]
      exact ih (hornRenomeavel_propagaD h)

/-- Depois de `n ≥ |f|` passos duplos não há unidade em nenhum dos dois sinais. -/
private theorem sem_unidades_passosD (n : ℕ) (f : FormulaCrua) (hn : f.length ≤ n) :
    unidade (propagaD^[n] f) = none ∧ unidade (inverte (propagaD^[n] f)) = none := by
  induction n generalizing f with
  | zero =>
      have hf : f = [] := List.length_eq_zero_iff.mp (Nat.le_zero.mp hn)
      subst f
      exact ⟨rfl, rfl⟩
  | succ n ih =>
      rw [Function.iterate_succ_apply]
      by_cases hEq : (propagaD f).length = f.length
      · have hf := propagaD_eq_of_length_eq hEq
        rw [hf, Function.iterate_fixed hf]
        exact ⟨unidade_none_de_passoD_length_eq hEq, unidade_inverte_none_de_passoD_length_eq hEq⟩
      · exact ih (propagaD f) (by have := propagaD_length_le f; omega)

/-- No ponto fixo sem cláusula vazia, um Nome das duplas já é um Nome da fórmula. -/
private theorem satcru_de_sem_unidades {g : FormulaCrua} (hH : HornRenomeavel g)
    (hu : unidade g = none) (huI : unidade (inverte g) = none) (hv : temVazia g = false) :
    SATcru g := by
  obtain ⟨x, hx⟩ := (satcru_sse_tem_nome _).mp hH
  apply (satcru_sse_tem_nome _).mpr
  refine ⟨x, ?_⟩
  intro C hC
  cases C with
  | nil =>
      have h : temVazia g = true := by
        unfold temVazia
        rw [List.any_eq_true]
        exact ⟨[], hC, rfl⟩
      rw [hv] at h
      exact Bool.noConfusion h
  | cons p C =>
      cases C with
      | nil =>
          rcases p with ⟨i, b⟩
          cases b with
          | true => exact (sem_unidade hu _ hC i rfl).elim
          | false =>
              have hmem : [(i, true)] ∈ inverte g := by
                apply List.mem_map.mpr
                exact ⟨[(i, false)], hC, rfl⟩
              exact (sem_unidade huI _ hmem i rfl).elim
      | cons q C =>
          obtain ⟨s, hs, hsat⟩ := hx [p, q]
            (List.mem_flatMap.mpr ⟨p :: q :: C, hC, by simp [doisADoisDe]⟩)
          simp at hs
          rcases hs with rfl | rfl
          · exact ⟨s, by simp, hsat⟩
          · exact ⟨s, by simp, hsat⟩

/-- Em toda fórmula Horn renomeável, os passos nos dois sinais decidem SAT. -/
theorem o_passo_nos_dois_sinais_decide : OPassoNosDoisSinaisDecide := by
  intro f hH n hn
  have hu := sem_unidades_passosD n f hn
  have hHn := hornRenomeavel_passosD n hH
  unfold decideNosDoisSinaisCom
  cases hv : temVazia (propagaD^[n] f) with
  | true =>
      have hnsg := com_vazia_nao_tem_nome hv
      have hnsf : ¬ SATcru f := fun hs => hnsg ((satcru_passosD n f).mpr hs)
      have hd : decideSAT f = false := by
        cases hd : decideSAT f with
        | false => rfl
        | true => exact absurd ((decideSAT_eq_true_iff f).mp hd) hnsf
      rw [hd]
      rfl
  | false =>
      have hsg := satcru_de_sem_unidades hHn hu.1 hu.2 hv
      have hsf := (satcru_passosD n f).mp hsg
      rw [(decideSAT_eq_true_iff f).mpr hsf]
      rfl

/-- A fórmula de quatro cláusulas de dois lados é a parede do passo sem a condição das duplas. -/
theorem sem_os_dois_a_dois_o_passo_erra : SemOsDoisADoisOPassoErra := by
  have hSetas : AsSetas quatroDeDoisLados := by
    simp [AsSetas, quatroDeDoisLados]
  have hNoSat : ¬ SATcru quatroDeDoisLados := by
    rintro ⟨x, hx⟩
    have h1 := hx [(0, true), (1, true)] (by simp [quatroDeDoisLados])
    have h2 := hx [(0, true), (1, false)] (by simp [quatroDeDoisLados])
    have h3 := hx [(0, false), (1, true)] (by simp [quatroDeDoisLados])
    have h4 := hx [(0, false), (1, false)] (by simp [quatroDeDoisLados])
    simp at h1 h2 h3 h4
    cases h0 : x 0 <;> cases h1' : x 1 <;> simp_all
  have hDois : doisADois quatroDeDoisLados = quatroDeDoisLados := by rfl
  have hNoHR : ¬ HornRenomeavel quatroDeDoisLados := by
    intro h
    change SATcru (doisADois quatroDeDoisLados) at h
    rw [hDois] at h
    exact hNoSat h
  have hfix : propagaD quatroDeDoisLados = quatroDeDoisLados := by
    unfold propagaD
    rw [propaga_sem_unidade (by rfl : unidade quatroDeDoisLados = none)]
    rw [propaga_sem_unidade (by rfl : unidade (inverte quatroDeDoisLados) = none)]
    exact inverte_inverte _
  refine ⟨hSetas, hNoSat, hNoHR, ?_⟩
  intro n
  unfold decideNosDoisSinaisCom
  rw [Function.iterate_fixed hfix]
  rfl

end TGLExt.OPassoNosDoisSinais
