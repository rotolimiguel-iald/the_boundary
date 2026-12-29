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

/-- Uma cláusula com três literais, sempre satisfeita por conter os dois valores da variável 0. -/
def clausulaLocal : List (ℕ × Bool) := [(0, true), (0, false), (0, false)]

/-- Acrescenta a cláusula local sempre satisfeita no começo de uma fórmula crua. -/
def fugaLocal (f : FormulaCrua) : FormulaCrua := clausulaLocal :: f

/-- A fuga não pode ser aceita: sua primeira cláusula tem comprimento 3, enquanto toda cláusula
canônica aceita pelo laço tem comprimento par. -/
theorem aceitaNoLaco_fugaLocal (k : ℕ) : aceitaNoLaco (fugaLocal (pomboCruo k)) ≠ true := by
  intro h
  obtain ⟨j, hj⟩ := (aceitaNoLaco_eq_true_iff _).mp h
  have hmem : clausulaLocal ∈ pomboCruo j := by
    rw [hj]
    simp [fugaLocal]
  have hlen := clausulaCrua_mem_length hmem
  simp [clausulaLocal] at hlen
  omega

/-- A fórmula vazia não é aceita, pois toda fórmula canônica contém uma cláusula. -/
theorem aceitaNoLaco_vazio : aceitaNoLaco ([] : FormulaCrua) ≠ true := by
  intro h
  obtain ⟨k, hk⟩ := (aceitaNoLaco_eq_true_iff _).mp h
  have hmem := pomboCruo_tem_clausula k
  rw [hk] at hmem
  simp at hmem

/-- A fórmula vazia é satisfazível. -/
theorem satisfazivel_vazio : satisfazivel ([] : FormulaCrua) := ⟨[], rfl⟩

/-- A fuga preserva exatamente `SATcru`: a nova cláusula sempre tem um literal satisfeito, e uma
atribuição para a fuga também serve à fórmula original. -/
theorem satcru_fugaLocal_iff (f : FormulaCrua) : SATcru (fugaLocal f) ↔ SATcru f := by
  constructor
  · rintro ⟨x, hx⟩
    exact ⟨x, fun C hC => hx C (List.mem_cons_of_mem _ hC)⟩
  · rintro ⟨x, hx⟩
    refine ⟨x, ?_⟩
    intro C hC
    rcases List.mem_cons.mp hC with rfl | hC
    · cases h0 : x 0 with
      | false => exact ⟨(0, false), by simp [clausulaLocal], h0⟩
      | true => exact ⟨(0, true), by simp [clausulaLocal], h0⟩
    · exact hx C hC

/-- A fuga preserva exatamente a satisfatibilidade clássica. -/
theorem satisfazivel_fugaLocal_iff (f : FormulaCrua) :
    satisfazivel (fugaLocal f) ↔ satisfazivel f := by
  simpa only [TGLExt.ATetelestaiNaTM2.satisfazivel_iff_satcru] using satcru_fugaLocal_iff f

/-- A fuga não altera o bit SAT clássico. -/
theorem decideSAT_fugaLocal (f : FormulaCrua) :
    decideSAT (fugaLocal f) = decideSAT f := by
  classical
  unfold decideSAT
  exact decide_eq_decide.mpr (satisfazivel_fugaLocal_iff f)

/-- Em particular, a fuga de qualquer BPHP canônico continua insatisfazível. -/
theorem decideSAT_fugaLocal_pomboCruo (k : ℕ) :
    decideSAT (fugaLocal (pomboCruo k)) = false := by
  rw [decideSAT_fugaLocal, decideSAT_pomboCruo]

/-- Fora do aceite há tanto uma fórmula SAT quanto uma fórmula UNSAT. -/
theorem fora_do_aceite_ha_sat_e_unsat :
    ∃ f g : FormulaCrua,
      aceitaNoLaco f ≠ true ∧ aceitaNoLaco g ≠ true ∧ satisfazivel f ∧ ¬ satisfazivel g := by
  refine ⟨[], fugaLocal (pomboCruo 0), aceitaNoLaco_vazio, aceitaNoLaco_fugaLocal 0,
    satisfazivel_vazio, ?_⟩
  intro hs
  have ht : decideSAT (fugaLocal (pomboCruo 0)) = true := by simp [decideSAT, hs]
  rw [decideSAT_fugaLocal_pomboCruo] at ht
  contradiction

/-- Portanto `aceitaNoLaco` não é um detector total da contradição. -/
theorem aceitaNoLaco_nao_e_contradicao_total :
    ¬ (∀ f, aceitaNoLaco f = true ↔ ¬ satisfazivel f) := by
  intro htotal
  obtain ⟨f, g, hf, hg, hsat, hunsat⟩ := fora_do_aceite_ha_sat_e_unsat
  exact hg ((htotal g).mpr hunsat)

#print axioms decideSAT_eq_not_do_predicado
#print axioms contradicaoPolinomial_e_fronteira
#print axioms aceite_implica_contradicao
#print axioms aceitaNoLaco_fugaLocal
#print axioms aceitaNoLaco_vazio
#print axioms satisfazivel_vazio
#print axioms satcru_fugaLocal_iff
#print axioms satisfazivel_fugaLocal_iff
#print axioms decideSAT_fugaLocal
#print axioms decideSAT_fugaLocal_pomboCruo
#print axioms fora_do_aceite_ha_sat_e_unsat
#print axioms aceitaNoLaco_nao_e_contradicao_total

end TGLExt.PonteDaContradicao
