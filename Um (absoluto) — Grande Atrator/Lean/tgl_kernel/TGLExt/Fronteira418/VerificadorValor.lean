import TGLExt.Fronteira418.PombosCasaSemDiagonal

/-!
# O verificador da fita lê a testemunha pelo valor (peça de apoio do Qwen, v419; absorvida em 31/12/2026)

Origem: branch local `v419-pecas` do Qwen (22/12/2026), nunca enviada; o rascunho não fechava o
comentário de abertura e não compilava. Aqui, reescrito até teorema.

Duas peças mecânicas que todo transporte entre `satisfazivel` (lista de bits) e a máquina selada de
verificação precisa:

* ★ `verifica_truncada`: se todo índice lido pela fórmula é `< m`, truncar a testemunha em `m` não
  muda o veredito;
* ★ `verifica_estendida`: se todo índice lido é `< w.length`, alongar a testemunha depois do fim não
  muda o veredito.

Isto é, `verificaNaFita f bs` depende só dos bits nas posições que as letras de `f` nomeiam.

Sem sorry, sem axioma novo.
-/
set_option autoImplicit false
noncomputable section

namespace Fronteira418.VerificadorValor

open TGLExt.APonteAoTM2

/-- ★ Se todo índice lido por `f` é `< m`, truncar a testemunha em `m` não muda o veredito. -/
theorem verifica_truncada (f : List (List (ℕ × Bool))) (w : List Bool) (m : ℕ)
    (hm : ∀ C ∈ f, ∀ l ∈ C, l.1 < m) :
    verificaNaFita f w = verificaNaFita f (List.take m w) := by
  unfold verificaNaFita
  rw [Bool.eq_iff_iff]
  simp only [List.all_eq_true, List.any_eq_true]
  constructor
  · intro h C hC
    obtain ⟨l, hl, hv⟩ := h C hC
    refine ⟨l, hl, ?_⟩
    rw [List.getElem?_take_of_lt (hm C hC l hl)]
    exact hv
  · intro h C hC
    obtain ⟨l, hl, hv⟩ := h C hC
    refine ⟨l, hl, ?_⟩
    rw [List.getElem?_take_of_lt (hm C hC l hl)] at hv
    exact hv

/-- ★ Se todo índice lido por `f` é `< w.length`, alongar `w` não muda o veredito. -/
theorem verifica_estendida (f : List (List (ℕ × Bool))) (w v : List Bool)
    (hm : ∀ C ∈ f, ∀ l ∈ C, l.1 < w.length) :
    verificaNaFita f w = verificaNaFita f (w ++ v) := by
  unfold verificaNaFita
  rw [Bool.eq_iff_iff]
  simp only [List.all_eq_true, List.any_eq_true]
  constructor
  · intro h C hC
    obtain ⟨l, hl, hv⟩ := h C hC
    refine ⟨l, hl, ?_⟩
    rw [List.getElem?_append_left (hm C hC l hl)]
    exact hv
  · intro h C hC
    obtain ⟨l, hl, hv⟩ := h C hC
    refine ⟨l, hl, ?_⟩
    rw [List.getElem?_append_left (hm C hC l hl)] at hv
    exact hv

end Fronteira418.VerificadorValor

#print axioms Fronteira418.VerificadorValor.verifica_truncada
#print axioms Fronteira418.VerificadorValor.verifica_estendida
