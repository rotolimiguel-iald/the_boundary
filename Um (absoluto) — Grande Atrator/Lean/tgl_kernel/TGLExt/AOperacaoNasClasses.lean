import TGLExt.OSinalDadasAsPassadas

set_option autoImplicit false

/-!
# A conjunção em Horn e a disjunção no Horn dual

Duas testemunhas do mesmo sinal em uma cláusula de comprimento de sinal no máximo um são iguais.
Se uma das testemunhas tem o sinal oposto, ela já determina o valor da operação booleana.

Prova-se `em_horn_o_e_preserva : EmHornOEPreserva` (em Horn, o e de dois Nomes é Nome) e
`no_horn_dual_o_ou_preserva : NoHornDualOOuPreserva` (no Horn dual, o ou de dois Nomes é Nome).
[KNOWN: McKinsey, 1943.] São fatos da função: não constroem máquina de fita.
-/

namespace TGLExt.AOperacaoNasClasses

open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.ABaseDeHorn TGLExt.HornDadasAsPassadas
open TGLExt.AOperacaoEOSinal TGLExt.OSinalDadasAsPassadas

/-- Dois elementos de uma lista com no máximo um elemento são iguais. -/
private theorem iguais_de_lista_curta {α : Type} {l : List α} (hl : l.length ≤ 1)
    {a b : α} (ha : a ∈ l) (hb : b ∈ l) : a = b := by
  cases l with
  | nil => simp at ha
  | cons x xs =>
      cases xs with
      | nil =>
          have hax : a = x := by simpa using ha
          have hbx : b = x := by simpa using hb
          exact hax.trans hbx.symm
      | cons y ys => simp at hl

/-- Em uma fórmula de Horn, a conjunção de dois Nomes é um Nome. -/
theorem em_horn_o_e_preserva : EmHornOEPreserva := by
  intro f hH xs hxs C hC
  obtain ⟨p, hpC, hp⟩ := hxs 0 C hC
  obtain ⟨q, hqC, hq⟩ := hxs 1 C hC
  rcases p with ⟨i, bp⟩
  rcases q with ⟨j, bq⟩
  cases bp with
  | false =>
      refine ⟨(i, false), hpC, ?_⟩
      simp [aplica, oE, hp]
  | true =>
      cases bq with
      | false =>
          refine ⟨(j, false), hqC, ?_⟩
          simp [aplica, oE, hq]
      | true =>
          have hpPos : (i, true) ∈ positivos C := by
            simp [positivos, hpC]
          have hqPos : (j, true) ∈ positivos C := by
            simp [positivos, hqC]
          have hpq : (i, true) = (j, true) :=
            iguais_de_lista_curta (hH C hC) hpPos hqPos
          have hij : i = j := congrArg Prod.fst hpq
          subst j
          refine ⟨(i, true), hpC, ?_⟩
          simp [aplica, oE, hp, hq]

/-- Em uma fórmula de Horn dual, a disjunção de dois Nomes é um Nome. -/
theorem no_horn_dual_o_ou_preserva : NoHornDualOOuPreserva := by
  intro f hH xs hxs C hC
  obtain ⟨p, hpC, hp⟩ := hxs 0 C hC
  obtain ⟨q, hqC, hq⟩ := hxs 1 C hC
  rcases p with ⟨i, bp⟩
  rcases q with ⟨j, bq⟩
  cases bp with
  | true =>
      refine ⟨(i, true), hpC, ?_⟩
      simp [aplica, oOu, hp]
  | false =>
      cases bq with
      | true =>
          refine ⟨(j, true), hqC, ?_⟩
          simp [aplica, oOu, hq]
      | false =>
          have hpNeg : (i, false) ∈ negativos C := by
            simp [negativos, hpC]
          have hqNeg : (j, false) ∈ negativos C := by
            simp [negativos, hqC]
          have hpq : (i, false) = (j, false) :=
            iguais_de_lista_curta (hH C hC) hpNeg hqNeg
          have hij : i = j := congrArg Prod.fst hpq
          subst j
          refine ⟨(i, false), hpC, ?_⟩
          simp [aplica, oOu, hp, hq]

end TGLExt.AOperacaoNasClasses
