import TGLExt.OLacoDoPomboDadoOPasso

set_option autoImplicit false

/-!
# A ponte entre uma leitura total da contradição e a fronteira

`aceitaNoLaco` reconhece somente os BPHP canônicos. Este módulo não a apresenta
como detector geral: define o contrato de um detector total de UNSAT e prova que
esse contrato é equivalente a `AFronteira` pela negação booleana em TM2.
-/

namespace TGLExt.PonteDaContradicao

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso

/-- Um detector total e polinomial da contradição, não apenas nos BPHP canônicos. -/
def ContradicaoPolinomial : Prop :=
  ∃ C : FormulaCrua → Bool,
    (∀ f, C f = true ↔ ¬ satisfazivel f) ∧
      Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida C)

/-- A leitura da contradição, quando total e correta, é a negação do bit SAT. -/
theorem decideSAT_eq_not_do_predicado (C : FormulaCrua → Bool)
    (hC : ∀ f, C f = true ↔ ¬ satisfazivel f) (f : FormulaCrua) :
    decideSAT f = !(C f) := by
  classical
  by_cases hs : satisfazivel f
  · have hc : C f = false := by
      apply Bool.eq_false_iff.mpr
      intro h
      exact (hC f).mp h hs
    simp [decideSAT, hs, hc]
  · have hc : C f = true := (hC f).mpr hs
    simp [decideSAT, hs, hc]

/-- A fronteira equivale a um detector polinomial total da contradição. -/
theorem contradicaoPolinomial_e_fronteira :
    ContradicaoPolinomial ↔ AFronteira := by
  constructor
  · rintro ⟨C, hC, ⟨M⟩⟩
    obtain ⟨N⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch M
      (show TM2ComputableInPolyTime codificaSaida codificaSaida Bool.not from
        Turing.TM2Comp.notComputableInPolyTime)
    have hfun : Bool.not ∘ C = decideSAT := by
      funext f
      exact (decideSAT_eq_not_do_predicado C hC f).symm
    unfold AFronteira
    rw [← hfun]
    exact ⟨N⟩
  · rintro ⟨M⟩
    refine ⟨fun f => !(decideSAT f), ?_, ?_⟩
    · intro f
      classical
      by_cases hs : satisfazivel f <;> simp [decideSAT, hs]
    · obtain ⟨N⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch M
        (show TM2ComputableInPolyTime codificaSaida codificaSaida Bool.not from
          Turing.TM2Comp.notComputableInPolyTime)
      exact ⟨N⟩

/-- O aceite canônico implica contradição, mas esta é apenas a direção já provada. -/
theorem aceite_implica_contradicao {f : FormulaCrua} (h : aceitaNoLaco f = true) :
    ¬ satisfazivel f := by
  have hb := decideSAT_de_aceitaNoLaco h
  intro hs
  have ht : decideSAT f = true := by simp [decideSAT, hs]
  rw [hb] at ht
  contradiction

#print axioms decideSAT_eq_not_do_predicado
#print axioms contradicaoPolinomial_e_fronteira
#print axioms aceite_implica_contradicao

end TGLExt.PonteDaContradicao
