import TGLExt.AsClassesDeSchaefer

set_option autoImplicit false

/-!
# A classe afim por normalização crua

O normalizador deste módulo apaga cláusulas tautológicas e remove repetições literais em todas as
outras cláusulas. A preservação do sentido vale para toda fórmula crua, sem hipótese de classe.
Sob `EAfim`, cada cláusula restante tem comprimento zero ou um, logo a fórmula normalizada pertence
a `AsSetas`.

A parte pura não pressupõe que apagar repetições numa fita seja gratuito. O adaptador polinomial é
isolado explicitamente em `NormalizacaoCruaNaFita`; a composição com a máquina das setas depende
somente desse adaptador.
-/

namespace TGLExt.Kimi.AClasseAfimPorNormalizacao

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.OAtalhoNaFita TGLExt.AsClassesDeSchaefer

/-- Um literal cruo. -/
abbrev LiteralCruo := ℕ × Bool

/-- Uma cláusula crua. -/
abbrev ClausulaCrua := List LiteralCruo

/-- O complemento de um literal cruo. -/
def complemento (p : LiteralCruo) : LiteralCruo := (p.1, !p.2)

/-- Teste computável de tautologia: algum literal e seu complemento ocorrem na cláusula. -/
def clausulaTautologica (C : ClausulaCrua) : Bool :=
  C.any fun p => C.any fun q => decide (q = complemento p)

/-- O teste computável caracteriza exatamente `Tautologica`. -/
theorem clausulaTautologica_eq_true_iff (C : ClausulaCrua) :
    clausulaTautologica C = true ↔ Tautologica C := by
  simp only [clausulaTautologica, List.any_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨i, b⟩, hp, q, hq, hqp⟩
    cases b
    · have hq' : q = (i, true) := by simpa [complemento] using hqp
      subst q
      exact ⟨i, hq, hp⟩
    · have hq' : q = (i, false) := by simpa [complemento] using hqp
      subst q
      exact ⟨i, hp, hq⟩
  · rintro ⟨v, hvT, hvF⟩
    exact ⟨(v, true), hvT, (v, false), hvF, by simp [complemento]⟩

/-- A forma crua normalizada: primeiro apaga tautologias, depois deduplica cada cláusula restante. -/
def normaliza (f : FormulaCrua) : FormulaCrua :=
  (f.filter fun C => !clausulaTautologica C).map List.dedup

/-- As cláusulas normalizadas vêm exatamente das cláusulas não tautológicas da entrada. -/
theorem mem_normaliza {f : FormulaCrua} {D : ClausulaCrua} :
    D ∈ normaliza f ↔ ∃ C ∈ f, clausulaTautologica C = false ∧ D = C.dedup := by
  simp only [normaliza, List.mem_map, List.mem_filter]
  constructor
  · rintro ⟨C, ⟨hC, ht⟩, rfl⟩
    exact ⟨C, hC, by simpa using ht, rfl⟩
  · rintro ⟨C, hC, ht, rfl⟩
    exact ⟨C, ⟨hC, by simp [ht]⟩, rfl⟩

/-- Toda cláusula normalizada não tem repetições. -/
theorem nodup_da_normalizacao {f : FormulaCrua} {D : ClausulaCrua}
    (hD : D ∈ normaliza f) : D.Nodup := by
  obtain ⟨C, _, _, rfl⟩ := mem_normaliza.mp hD
  exact List.nodup_dedup C

/-- Uma lista sem repetições cujos elementos são todos iguais tem no máximo um elemento. -/
theorem length_le_one_of_nodup_of_forall_eq {C : ClausulaCrua} (hn : C.Nodup)
    (h : ∃ p, ∀ q ∈ C, q = p) : C.length ≤ 1 := by
  obtain ⟨p, hp⟩ := h
  cases C with
  | nil => simp
  | cons a t =>
      cases t with
      | nil => simp
      | cons b t =>
          have ha : a = p := hp a (by simp)
          have hb : b = p := hp b (by simp)
          have hab : a = b := ha.trans hb.symm
          have hna : a ∉ b :: t := (List.nodup_cons.mp hn).1
          exact False.elim (hna (by simp [hab]))

/-- A normalização preserva a satisfatibilidade de toda fórmula crua. -/
theorem satcru_normaliza (f : FormulaCrua) : SATcru (normaliza f) ↔ SATcru f := by
  constructor
  · rintro ⟨x, hx⟩
    refine ⟨x, fun C hC => ?_⟩
    by_cases ht : clausulaTautologica C = true
    · obtain ⟨v, hvT, hvF⟩ := (clausulaTautologica_eq_true_iff C).mp ht
      cases h : x v
      · exact ⟨(v, false), hvF, h⟩
      · exact ⟨(v, true), hvT, h⟩
    · have ht' : clausulaTautologica C = false := Bool.eq_false_of_not_eq_true ht
      obtain ⟨p, hp, hxp⟩ := hx C.dedup (mem_normaliza.mpr ⟨C, hC, ht', rfl⟩)
      exact ⟨p, List.mem_dedup.mp hp, hxp⟩
  · rintro ⟨x, hx⟩
    refine ⟨x, fun D hD => ?_⟩
    obtain ⟨C, hC, _, rfl⟩ := mem_normaliza.mp hD
    obtain ⟨p, hp, hxp⟩ := hx C hC
    exact ⟨p, List.mem_dedup.mpr hp, hxp⟩

/-- A normalização preserva o bit SAT de toda fórmula crua. -/
theorem decideSAT_normaliza (f : FormulaCrua) : decideSAT (normaliza f) = decideSAT f :=
  decideSAT_congr (satcru_normaliza f)

/-- Sob `EAfim`, cada cláusula normalizada tem comprimento zero ou um. -/
theorem normaliza_tem_clausulas_curtas {f : FormulaCrua} (hf : EAfim f) :
    ∀ D ∈ normaliza f, D.length ≤ 1 := by
  intro D hD
  obtain ⟨C, hC, ht, rfl⟩ := mem_normaliza.mp hD
  rcases hf C hC with hT | hall
  · have httrue := (clausulaTautologica_eq_true_iff C).mpr hT
    rw [ht] at httrue
    exact False.elim (Bool.noConfusion httrue)
  · obtain ⟨p, hp⟩ := hall
    exact length_le_one_of_nodup_of_forall_eq (List.nodup_dedup C)
      ⟨p, fun q hq => hp q (List.mem_dedup.mp hq)⟩

/-- A fórmula normalizada de uma fórmula afim pertence às setas. -/
theorem asSetas_normaliza {f : FormulaCrua} (hf : EAfim f) : AsSetas (normaliza f) := by
  intro D hD
  exact (normaliza_tem_clausulas_curtas hf D hD).trans (by decide)

/-- O adaptador de fita exigido: uma TM2 polinomial que escreve a fórmula crua normalizada. -/
def NormalizacaoCruaNaFita : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSoFormula normaliza)

/-- A leitura das setas depois da normalização. -/
def decideAfimPorNormalizacao (f : FormulaCrua) : Bool :=
  TGLExt.ALeituraDasSetas.leSetas (normaliza f)

/-- O decisor composto tem TM2 polinomial sempre que o normalizador tiver o adaptador de fita. -/
theorem maquina_afim_dada_normalizacao (h : NormalizacaoCruaNaFita) :
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida decideAfimPorNormalizacao) := by
  obtain ⟨N⟩ := h
  obtain ⟨M⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch N
    TGLExt.AMaquinaDasSetas.aMaquinaDasSetas
  exact ⟨M⟩

/-- O decisor composto é correto na classe afim; fora dela não há restrição. -/
theorem decideAfimPorNormalizacao_acerta {f : FormulaCrua} (hf : EAfim f) :
    decideAfimPorNormalizacao f = decideSAT f := by
  rw [decideAfimPorNormalizacao,
    TGLExt.ALeituraDasSetas.a_leitura_das_setas_le_o_sentido (normaliza f) (asSetas_normaliza hf),
    decideSAT_normaliza]

/-- A composição da normalização com a máquina das setas decide `EAfim` na fita. -/
theorem ea_fim_na_fita_dada_normalizacao (h : NormalizacaoCruaNaFita) : DecideNaFitaEm EAfim := by
  exact ⟨decideAfimPorNormalizacao, maquina_afim_dada_normalizacao h,
    fun _ hf => decideAfimPorNormalizacao_acerta hf⟩

/-! ## Testes finitos -/

/-- Tautologia com outro literal à mistura: a cláusula inteira é apagada. -/
example : normaliza [[(0, true), (0, false), (1, true)], [(2, true)]] = [[(2, true)]] := by
  decide

/-- Repetições do mesmo literal colapsam a uma unidade. -/
example : normaliza [[(2, true), (2, true), (2, true)]] = [[(2, true)]] := by
  decide

/-- A cláusula vazia não é apagada: ela continua a representar uma contradição. -/
example : normaliza [[]] = [[]] := by decide

/-- Tautologias, repetições, cláusula vazia e uma cláusula comum podem ocorrer juntas. -/
example :
    normaliza [[(0, true), (0, false)], [(2, true), (2, true)], [],
      [(0, true), (1, false)]] = [[(2, true)], [], [(0, true), (1, false)]] := by
  decide

/-- Uma cláusula não afim continua sujeita ao mesmo teorema geral de preservação. -/
example : decideSAT (normaliza [[(2, true), (3, true)]]) = decideSAT [[(2, true), (3, true)]] :=
  decideSAT_normaliza _

/-- A preservação também cobre uma fórmula não afim com repetições e cláusula vazia. -/
example :
    decideSAT (normaliza [[(2, true), (3, true)], [(2, true), (2, true)], []]) =
      decideSAT [[(2, true), (3, true)], [(2, true), (2, true)], []] :=
  decideSAT_normaliza _

#print axioms satcru_normaliza
#print axioms asSetas_normaliza
#print axioms ea_fim_na_fita_dada_normalizacao

end TGLExt.Kimi.AClasseAfimPorNormalizacao
