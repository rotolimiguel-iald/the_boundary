import TGLExt.Kimi.AClasseDoNomeUnicoNaFita

set_option autoImplicit false

/-!
# Vacuidade da classe crua de Nome único na fita

A codificação crua reserva coordenadas além de todos os índices que ocorrem na fórmula.  Em particular,
a última coordenada nunca é lida.  Todo Nome tipado pode então ser acompanhado por uma segunda palavra,
obtida pela inversão dessa coordenada.  Logo uma fórmula crua satisfazível não pode ter no máximo um
Nome na CNF tipada associada.
-/

namespace TGLExt.Kimi.AVacuidadeDoNomeUnicoNaFita

open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ADerivadaNoZeroELocal TGLExt.ONomeProprioEAPlacaAjustada
open TGLExt.Kimi.AEnergiaLocalComoEstimador
open TGLExt.Kimi.AClasseDoNomeUnicoNaFita

/-- Um membro de uma lista de naturais não passa da soma da lista. -/
private theorem membro_le_soma {l : List ℕ} {a : ℕ} (h : a ∈ l) : a ≤ l.sum := by
  induction l with
  | nil => simp at h
  | cons b l ih =>
      rw [List.sum_cons]
      rcases List.mem_cons.mp h with rfl | h'
      · omega
      · have := ih h'
        omega

/-- A fórmula exata do comprimento deixa duas unidades de margem além de cada índice escrito. -/
theorem indice_dois_menor_que_nomes_da_fita (f : FormulaCrua) {C : List (ℕ × Bool)}
    (hC : C ∈ f) {p : ℕ × Bool} (hp : p ∈ C) : p.1 + 2 < nomesDaFita f := by
  have hmem : p.1 ∈ f.flatten.map Prod.fst :=
    List.mem_map.mpr ⟨p, List.mem_flatten.mpr ⟨C, hC, hp⟩, rfl⟩
  have hs := membro_le_soma hmem
  have hpflat : p ∈ f.flatten := List.mem_flatten.mpr ⟨C, hC, hp⟩
  have hflat : 0 < f.flatten.length := List.length_pos_of_mem hpflat
  have hflen : 0 < f.length := List.length_pos_of_mem hC
  unfold nomesDaFita
  rw [o_comprimento_da_fita_da_formula]
  omega

/-- A classe crua de no máximo um Nome é vazia nas fórmulas satisfazíveis. -/
theorem nome_unico_cruo_impede_satisfazibilidade (f : FormulaCrua) :
    NoMaximoUmNome f → ¬ satisfazivel f := by
  classical
  intro hf hsat
  obtain ⟨x, hx⟩ := (satisfazivel_iff_sat_paraCNF f).mp hsat
  have hx0 : custoCNF (paraCNF f) x = 0 := (custoCNF_zero_sse (paraCNF f) x).mpr hx
  let ultimo : Fin (nomesDaFita f) := ⟨nomesDaFita f - 1, by
    have := nomesDaFita_pos f
    omega⟩
  let y : Fin (nomesDaFita f) → Bool := Function.update x ultimo (!x ultimo)
  have hy0 : custoCNF (paraCNF f) y = 0 := by
    rw [custoCNF_zero_sse]
    intro C' hC'
    unfold paraCNF at hC'
    obtain ⟨C, hC, rfl⟩ := List.mem_map.mp hC'
    have hCsat := hx
      (C.map fun p => (⟨comoNome _ (nomesDaFita_pos f) p.1, p.2⟩ :
        Literal (nomesDaFita f))) (List.mem_map.mpr ⟨C, hC, rfl⟩)
    unfold satisfeita at hCsat ⊢
    rw [List.any_eq_true] at hCsat ⊢
    obtain ⟨l, hl, hlv⟩ := hCsat
    obtain ⟨p, hp, rfl⟩ := List.mem_map.mp hl
    refine ⟨⟨comoNome _ (nomesDaFita_pos f) p.1, p.2⟩,
      List.mem_map.mpr ⟨p, hp, rfl⟩, ?_⟩
    simp only [Literal.vale, beq_iff_eq] at hlv ⊢
    have hi2 : p.1 + 2 < nomesDaFita f := indice_dois_menor_que_nomes_da_fita f hC hp
    have hnome : (comoNome _ (nomesDaFita_pos f) p.1).val = p.1 :=
      comoNome_val (nomesDaFita_pos f) (by omega)
    have hne : (comoNome _ (nomesDaFita_pos f) p.1) ≠ ultimo := by
      intro heq
      have hv := congrArg Fin.val heq
      change (comoNome _ (nomesDaFita_pos f) p.1).val = nomesDaFita f - 1 at hv
      rw [hnome] at hv
      omega
    change Function.update x ultimo (!x ultimo) (comoNome _ (nomesDaFita_pos f) p.1) = p.2
    rw [Function.update_of_ne hne]
    exact hlv
  have hxmem : x ∈ osNomes (paraCNF f) := by
    unfold osNomes
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ x, hx0⟩
  have hymem : y ∈ osNomes (paraCNF f) := by
    unfold osNomes
    exact Finset.mem_filter.mpr ⟨Finset.mem_univ y, hy0⟩
  have hcard : (osNomes (paraCNF f)).card ≤ 1 := by
    rw [os_nomes_contam]
    exact hf
  have hxy : x = y := Finset.card_le_one.mp hcard x hxmem y hymem
  have hyne : y ≠ x := by
    intro hyx
    have hlast := congrFun hyx ultimo
    change Function.update x ultimo (!x ultimo) ultimo = x ultimo at hlast
    rw [Function.update_self] at hlast
    cases hxb : x ultimo <;> simp [hxb] at hlast
  exact hyne hxy.symm

#print axioms indice_dois_menor_que_nomes_da_fita
#print axioms nome_unico_cruo_impede_satisfazibilidade

end TGLExt.Kimi.AVacuidadeDoNomeUnicoNaFita
