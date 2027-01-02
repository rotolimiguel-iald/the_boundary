import TGLExt.Kimi.AEstimadorNaFita

set_option autoImplicit false

/-!
# O estimador na fita restrito a uma classe

`EstimadorNaFitaEm C` conserva a função de prefixos e sua realização polinomial por TM2, mas exige
as três leis semânticas somente para fórmulas da classe `C`.  A restrição de classes preserva
literalmente esses dois componentes; na classe total, recupera-se exatamente `EstimadorNaFita`.
-/

noncomputable section

namespace TGLExt.Kimi.AEstimadorRestritoNaFita

open Turing
open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica
open TGLExt.Kimi.AEstimadorNaFita

/-- Um decisor polinomial de prefixos com autorredução exigida somente na classe `C`. -/
structure EstimadorNaFitaEm (C : FormulaCrua → Prop) where
  U : FormulaCrua → List Bool → Bool
  raiz : ∀ f, C f → satisfazivel f → U f [] = true
  desce : ∀ f u, C f → U f u = true → u.length < horizonteDoNome f →
    U f (u ++ [false]) = true ∨ U f (u ++ [true]) = true
  terminal : ∀ f u, C f → horizonteDoNome f ≤ u.length → U f u = true →
    verificaNaFita f u = true
  polinomial : Nonempty (TM2ComputableInPolyTime codificaEntrada codificaSaida
    (fun q => U q.1 q.2))

/-- Se `C` está contida em `D`, um estimador em `D` se restringe a `C` sem trocar `U` ou máquina. -/
theorem estimador_na_fita_em_restricao {C D : FormulaCrua → Prop}
    (hCD : ∀ f, C f → D f) (h : Nonempty (EstimadorNaFitaEm D)) :
    Nonempty (EstimadorNaFitaEm C) := by
  obtain ⟨E⟩ := h
  exact ⟨{
    U := E.U
    raiz := fun f hf => E.raiz f (hCD f hf)
    desce := fun f u hf => E.desce f u (hCD f hf)
    terminal := fun f u hf => E.terminal f u (hCD f hf)
    polinomial := E.polinomial
  }⟩

/-- Na classe total, existir um estimador restrito equivale a existir um estimador na fita. -/
theorem o_estimador_na_fita_total_e_o_estimador_na_fita :
    Nonempty (EstimadorNaFitaEm (fun _ => True)) ↔ Nonempty EstimadorNaFita := by
  constructor
  · rintro ⟨E⟩
    exact ⟨{
      U := E.U
      raiz := fun f => E.raiz f trivial
      desce := fun f u => E.desce f u trivial
      terminal := fun f u => E.terminal f u trivial
      polinomial := E.polinomial
    }⟩
  · rintro ⟨E⟩
    exact ⟨{
      U := E.U
      raiz := fun f _ => E.raiz f
      desce := fun f u _ => E.desce f u
      terminal := fun f u _ => E.terminal f u
      polinomial := E.polinomial
    }⟩

/-- Para uma fórmula da classe, um prefixo aceito com `r` posições restantes tem uma continuação
aceita de comprimento `r`. -/
theorem existe_sufixo_do_estimador_em {C : FormulaCrua → Prop}
    (E : EstimadorNaFitaEm C) (f : FormulaCrua) (hf : C f) :
    ∀ (r : ℕ) (u : List Bool), u.length + r = horizonteDoNome f → E.U f u = true →
      ∃ q : List Bool, q.length = r ∧ verificaNaFita f (u ++ q) = true := by
  intro r
  induction r with
  | zero =>
      intro u hlen hU
      refine ⟨[], rfl, ?_⟩
      simp only [List.append_nil]
      exact E.terminal f u hf (by omega) hU
  | succ r ih =>
      intro u hlen hU
      have hcurto : u.length < horizonteDoNome f := by omega
      rcases E.desce f u hf hU hcurto with hfalse | htrue
      · have hlen' : (u ++ [false]).length + r = horizonteDoNome f := by
          simp only [List.length_append, List.length_singleton]
          omega
        obtain ⟨q, hq, hv⟩ := ih (u ++ [false]) hlen' hfalse
        refine ⟨false :: q, by simp only [List.length_cons, hq], ?_⟩
        simpa only [List.cons_append, List.append_assoc, List.nil_append] using hv
      · have hlen' : (u ++ [true]).length + r = horizonteDoNome f := by
          simp only [List.length_append, List.length_singleton]
          omega
        obtain ⟨q, hq, hv⟩ := ih (u ++ [true]) hlen' htrue
        refine ⟨true :: q, by simp only [List.length_cons, hq], ?_⟩
        simpa only [List.cons_append, List.append_assoc, List.nil_append] using hv

/-- Na raiz, para uma fórmula da classe, o estimador é exatamente o decisor semântico de SAT. -/
theorem estimador_na_raiz_decide_em {C : FormulaCrua → Prop}
    (E : EstimadorNaFitaEm C) (f : FormulaCrua) (hf : C f) :
    E.U f [] = decideSAT f := by
  classical
  apply Bool.eq_iff_iff.mpr
  rw [decideSAT, decide_eq_true_eq]
  constructor
  · intro hU
    obtain ⟨q, -, hq⟩ := existe_sufixo_do_estimador_em E f hf (horizonteDoNome f) []
      (by simp) hU
    exact ⟨q, by simpa only [List.nil_append] using hq⟩
  · exact E.raiz f hf

/-- Um decisor polinomial da extensão, correto na classe `C`, fornece um estimador restrito. -/
def estimadorEmDeDecisor (C : FormulaCrua → Prop) (d : FormulaCrua × List Bool → Bool)
    (D : TM2ComputableInPolyTime codificaEntrada (fun b : Bool => [b]) d)
    (hd : ∀ f u, C f → (Extensao (f, u) ↔ d (f, u) = true)) : EstimadorNaFitaEm C where
  U f u := d (f, u)
  raiz f hf hs := by
    apply (hd f [] hf).mp
    obtain ⟨w, hw⟩ := hs
    exact ⟨w, by simpa only [List.nil_append] using hw⟩
  desce f u hf hU _ := by
    obtain ⟨q, hq⟩ := (hd f u hf).mpr hU
    cases q with
    | nil =>
        have hu : verificaNaFita f u = true := by simpa only [List.append_nil] using hq
        left
        apply (hd f (u ++ [false]) hf).mp
        exact ⟨[], by simpa only [List.append_nil] using verifica_prefixo_estende f u [false] hu⟩
    | cons b q =>
        cases b with
        | false =>
            left
            apply (hd f (u ++ [false]) hf).mp
            exact ⟨q, by simpa only [List.cons_append, List.append_assoc, List.nil_append] using hq⟩
        | true =>
            right
            apply (hd f (u ++ [true]) hf).mp
            exact ⟨q, by simpa only [List.cons_append, List.append_assoc, List.nil_append] using hq⟩
  terminal f u hf hN hU := by
    obtain ⟨q, hq⟩ := (hd f u hf).mpr hU
    exact verifica_de_sufixo_depois_do_horizonte f u q hN hq
  polinomial := ⟨D⟩

#print axioms estimador_na_fita_em_restricao
#print axioms o_estimador_na_fita_total_e_o_estimador_na_fita
#print axioms estimador_na_raiz_decide_em
#print axioms estimadorEmDeDecisor

end TGLExt.Kimi.AEstimadorRestritoNaFita
