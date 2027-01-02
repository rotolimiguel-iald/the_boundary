import TGLExt.PublicCookLevin
import TGLExt.AConferenciaIncremental
import TGLExt.Fronteira418.NCompleto

set_option autoImplicit false

/-!
# O estimador na fita

Um estimador responde a uma fórmula crua e a um prefixo binário.  As três leis
semânticas dizem que a raiz reconhece satisfazibilidade, que todo prefixo aceito
antes do horizonte tem um filho aceito e que todo prefixo aceito no horizonte já
é uma testemunha.  A última lei e a máquina polinomial fazem do estimador uma
forma equivalente de `AFronteira`.
-/

noncomputable section

namespace TGLExt.Kimi.AEstimadorNaFita

open Turing
open TGLExt.APonteAoTM2 TGLExt.PonteCookLevin TGLExt.AFronteiraNaLinguaClassica
open TGLExt.AConferenciaIncremental

/-- O horizonte é uma letra a mais que a escrita da fórmula sem testemunha. -/
def horizonteDoNome (f : FormulaCrua) : ℕ := (codificaSoFormula f).length + 1

/-- Um decisor polinomial de prefixos com autorredução até o horizonte. -/
structure EstimadorNaFita where
  U : FormulaCrua → List Bool → Bool
  raiz : ∀ f, satisfazivel f → U f [] = true
  desce : ∀ f u, U f u = true → u.length < horizonteDoNome f →
    U f (u ++ [false]) = true ∨ U f (u ++ [true]) = true
  terminal : ∀ f u, horizonteDoNome f ≤ u.length → U f u = true →
    verificaNaFita f u = true
  polinomial : Nonempty (TM2ComputableInPolyTime codificaEntrada codificaSaida
    (fun q => U q.1 q.2))

/-- Um prefixo aceito, com `r` posições restantes, tem uma continuação aceita de
comprimento `r`. -/
theorem existe_sufixo_do_estimador (E : EstimadorNaFita) (f : FormulaCrua) :
    ∀ (r : ℕ) (u : List Bool), u.length + r = horizonteDoNome f → E.U f u = true →
      ∃ q : List Bool, q.length = r ∧ verificaNaFita f (u ++ q) = true := by
  intro r
  induction r with
  | zero =>
      intro u hlen hU
      refine ⟨[], rfl, ?_⟩
      simp only [List.append_nil]
      exact E.terminal f u (by omega) hU
  | succ r ih =>
      intro u hlen hU
      have hcurto : u.length < horizonteDoNome f := by omega
      rcases E.desce f u hU hcurto with hfalse | htrue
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

/-- Na raiz, o estimador é exatamente o decisor semântico de SAT. -/
theorem estimador_na_raiz_decide (E : EstimadorNaFita) (f : FormulaCrua) :
    E.U f [] = decideSAT f := by
  classical
  apply Bool.eq_iff_iff.mpr
  rw [decideSAT, decide_eq_true_eq]
  constructor
  · intro hU
    obtain ⟨q, -, hq⟩ := existe_sufixo_do_estimador E f (horizonteDoNome f) []
      (by simp) hU
    exact ⟨q, by simpa only [List.nil_append] using hq⟩
  · exact E.raiz f

/-- A máquina do estimador, restrita ao prefixo vazio, fecha a fronteira. -/
theorem a_estimacao_da_a_fronteira : Nonempty EstimadorNaFita → AFronteira := by
  rintro ⟨E⟩
  obtain ⟨M⟩ := E.polinomial
  let M0 : TM2ComputableInPolyTime codificaSoFormula codificaSaida
      (fun f => E.U f []) :=
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := fun f => M.outputsFun (f, []) }
  exact ⟨TGLExt.AOrdemFielNaFita.trocaSaida M0 (fun f => by
    rw [estimador_na_raiz_decide E f])⟩

/-! ## A volta por uma extensão existencial -/

/-- Toda variável que ocorre na fórmula está estritamente antes do horizonte. -/
theorem indice_menor_horizonte (f : FormulaCrua) {C : List (ℕ × Bool)} (hC : C ∈ f)
    {p : ℕ × Bool} (hp : p ∈ C) : p.1 < horizonteDoNome f := by
  have hi := indice_na_fita f hC hp
  have hn : nomesDaFita f ≤ (codificaSoFormula f).length := by
    simp [nomesDaFita, codificaSoFormula, codificaEntrada, codificaBits]
  unfold horizonteDoNome
  omega

/-- Acrescentar letras preserva uma palavra que já satisfaz a fórmula. -/
theorem verifica_prefixo_estende (f : FormulaCrua) (p q : List Bool)
    (h : verificaNaFita f p = true) : verificaNaFita f (p ++ q) = true := by
  unfold verificaNaFita at h ⊢
  rw [List.all_eq_true] at h ⊢
  intro C hC
  have hC' := h C hC
  rw [List.any_eq_true] at hC' ⊢
  obtain ⟨l, hl, hbit⟩ := hC'
  refine ⟨l, hl, ?_⟩
  have hbit' : p[l.1]? = some l.2 := by simpa using hbit
  have hi : l.1 < p.length := (List.getElem?_eq_some_iff.mp hbit').1
  rw [List.getElem?_append_left hi]
  simpa using hbit

/-- Além do horizonte, um sufixo é irrelevante: a fórmula já lê só o prefixo. -/
theorem verifica_de_sufixo_depois_do_horizonte (f : FormulaCrua) (p q : List Bool)
    (hN : horizonteDoNome f ≤ p.length) (h : verificaNaFita f (p ++ q) = true) :
    verificaNaFita f p = true := by
  unfold verificaNaFita at h ⊢
  rw [List.all_eq_true] at h ⊢
  intro C hC
  have hC' := h C hC
  rw [List.any_eq_true] at hC' ⊢
  obtain ⟨l, hl, hbit⟩ := hC'
  refine ⟨l, hl, ?_⟩
  have hbit' : (p ++ q)[l.1]? = some l.2 := by simpa using hbit
  have hi : l.1 < p.length := (indice_menor_horizonte f hC hl).trans_le hN
  rw [List.getElem?_append_left hi] at hbit'
  simpa using hbit'

/-- Um sufixo pode ser cortado no horizonte sem perder nenhum literal que
sustenta uma cláusula. -/
theorem verifica_com_sufixo_curto (f : FormulaCrua) (p q : List Bool)
    (h : verificaNaFita f (p ++ q) = true) :
    verificaNaFita f (p ++ q.take (horizonteDoNome f)) = true := by
  unfold verificaNaFita at h ⊢
  rw [List.all_eq_true] at h ⊢
  intro C hC
  have hC' := h C hC
  rw [List.any_eq_true] at hC' ⊢
  obtain ⟨l, hl, hbit⟩ := hC'
  refine ⟨l, hl, ?_⟩
  have hbit' : (p ++ q)[l.1]? = some l.2 := by simpa using hbit
  have hi : l.1 < horizonteDoNome f := indice_menor_horizonte f hC hl
  by_cases hip : l.1 < p.length
  · rw [List.getElem?_append_left hip] at hbit' ⊢
    simpa using hbit'
  · have hple : p.length ≤ l.1 := by omega
    rw [List.getElem?_append_right hple] at hbit' ⊢
    have hj : l.1 - p.length < horizonteDoNome f := by omega
    rw [List.getElem?_take_of_lt hj]
    simpa using hbit'

/-- O sufixo cortado cabe na cota polinomial `X + 1` da consulta completa. -/
theorem comprimento_sufixo_curto (f : FormulaCrua) (p q : List Bool) :
    (q.take (horizonteDoNome f)).length ≤
      (Polynomial.X + 1).eval (codificaEntrada (f, p)).length := by
  simp only [Polynomial.eval_add, Polynomial.eval_X, Polynomial.eval_one]
  have htake : (q.take (horizonteDoNome f)).length ≤ horizonteDoNome f := by simp
  have hentrada : (codificaEntrada (f, p)).length =
      (codificaSoFormula f).length + p.length := by
    simp [codificaEntrada, codificaSoFormula, codificaBits, Nat.add_comm, Nat.add_assoc]
  rw [hentrada]
  unfold horizonteDoNome at htake ⊢
  omega

/-- A propriedade semântica do estimador: algum sufixo completa o prefixo em uma
palavra que passa na verificadora.  Não há restrição artificial sobre prefixos
maiores que o horizonte. -/
def Extensao (x : FormulaCrua × List Bool) : Prop :=
  ∃ q : List Bool, verificaNaFita x.1 (x.2 ++ q) = true

/-- O verificador da extensão, depois de apagar a segunda divisória na fita. -/
def respostaDaExtensao (z : (FormulaCrua × List Bool) × List Bool) : Bool :=
  verificaNaFita z.1.1 (z.1.2 ++ z.2)

/-- Um decisor polinomial da extensão cumpre as três leis do estimador. -/
def estimadorDeDecisor (d : FormulaCrua × List Bool → Bool)
    (D : TM2ComputableInPolyTime codificaEntrada (fun b : Bool => [b]) d)
    (hd : ∀ x, Extensao x ↔ d x = true) : EstimadorNaFita where
  U f u := d (f, u)
  raiz f hs := by
    apply (hd (f, [])).mp
    obtain ⟨w, hw⟩ := hs
    exact ⟨w, by simpa only [List.nil_append] using hw⟩
  desce f u hU _ := by
    obtain ⟨q, hq⟩ := (hd (f, u)).mpr hU
    cases q with
    | nil =>
        have hu : verificaNaFita f u = true := by simpa only [List.append_nil] using hq
        left
        apply (hd (f, u ++ [false])).mp
        exact ⟨[], by simpa only [List.append_nil] using verifica_prefixo_estende f u [false] hu⟩
    | cons b q =>
        cases b with
        | false =>
            left
            apply (hd (f, u ++ [false])).mp
            exact ⟨q, by simpa only [List.cons_append, List.append_assoc, List.nil_append] using hq⟩
        | true =>
            right
            apply (hd (f, u ++ [true])).mp
            exact ⟨q, by simpa only [List.cons_append, List.append_assoc, List.nil_append] using hq⟩
  terminal f u hN hU := by
    obtain ⟨q, hq⟩ := (hd (f, u)).mpr hU
    exact verifica_de_sufixo_depois_do_horizonte f u q hN hq
  polinomial := ⟨D⟩

/-! ## O adaptador da segunda divisória -/

/-- Três fases bastam: antes da primeira divisória, entre as duas, e depois da
segunda. -/
inductive ModoExtensao where
  | formula | prefixo | certificado
  deriving DecidableEq, Fintype

/-- Copia a primeira divisória, apaga a segunda e copia todo o resto. -/
def acaoExtensao : ModoExtensao → Simbolo → Option Simbolo × ModoExtensao
  | .formula, .sep => (some .sep, .prefixo)
  | .formula, x => (some x, .formula)
  | .prefixo, .sep => (none, .certificado)
  | .prefixo, x => (some x, .prefixo)
  | .certificado, x => (some x, .certificado)

/-- A especificação de estado finito do adaptador. -/
def specExtensao : MapaComEstadoSpec ModoExtensao := ⟨.formula, acaoExtensao⟩

/-- A entrada do verificador NP, escrita por trechos. -/
theorem fita_da_extensao (f : FormulaCrua) (p q : List Bool) :
    juntaNaFita codificaEntrada Simbolo.sep bitNaFita ((f, p), q) =
      corpoDaFormula f ++ Simbolo.sep ::
        (codificaBits p ++ Simbolo.sep :: codificaBits q) := by
  simp [juntaNaFita, codificaEntrada_em_partes, codificaBits, bitNaFita, List.append_assoc]

/-- O adaptador transforma a entrada e o certificado NP na consulta com a palavra
`p ++ q`. -/
theorem adaptador_da_extensao_correto (f : FormulaCrua) (p q : List Bool) :
    reescreveComEstado specExtensao
      (juntaNaFita codificaEntrada Simbolo.sep bitNaFita ((f, p), q)) =
        codificaEntrada (f, p ++ q) := by
  rw [fita_da_extensao, codificaEntrada_em_partes]
  show reescreveComEstadoDe specExtensao .formula _ = _
  rw [reescreve_copia specExtensao .formula (corpoDaFormula f) _ (fun x hx => by
    have hne := simbolos_do_corpo f x hx
    cases x <;> first | rfl | exact absurd rfl hne)]
  rw [reescreve_emite specExtensao .formula .prefixo Simbolo.sep Simbolo.sep _ rfl]
  rw [reescreve_copia specExtensao .prefixo (codificaBits p) _ (fun x hx => by
    rcases simbolos_dos_bits p x hx with rfl | rfl <;> rfl)]
  rw [reescreve_um specExtensao .prefixo .certificado Simbolo.sep _ rfl]
  rw [← List.append_nil (codificaBits q),
    reescreve_copia specExtensao .certificado _ _ (fun _ _ => rfl)]
  simp [codificaBits, reescreveComEstadoDe]

/-- O adaptador como TM2 polinomial sobre a entrada NP. -/
noncomputable def adaptadorDaExtensao :
    TM2ComputableInPolyTime
      (juntaNaFita codificaEntrada Simbolo.sep bitNaFita) codificaEntrada
      (fun z : (FormulaCrua × List Bool) × List Bool => (z.1.1, z.1.2 ++ z.2)) := by
  let A := naEntrada (juntaNaFita codificaEntrada Simbolo.sep bitNaFita)
    (mapa specExtensao)
  exact TGLExt.AOrdemFielNaFita.trocaSaida A (fun z => by
    simp only [id_eq]
    exact adaptador_da_extensao_correto z.1.1 z.1.2 z.2)

/-- A verificadora de extensões: adapta a fita e executa a verificadora já
fornecida para `verificaNaFita`. -/
noncomputable def verificadorDaExtensao :
    TM2ComputableInPolyTime
      (juntaNaFita codificaEntrada Simbolo.sep bitNaFita) (fun b : Bool => [b])
      respostaDaExtensao := by
  let C := TM2Comp.TM2ComputableInPolyTime.comp_scratch adaptadorDaExtensao
    (Classical.choice TGLExt.SimTM2.verificacao_tm2_polinomial)
  exact TGLExt.AOrdemFielNaFita.trocaSaida (Classical.choice C) (fun z => by
    simp only [Function.comp_apply, codificaSaida, respostaDaExtensao])

/-- A extensão de prefixos está em NP, com certificado limitado por `X + 1`. -/
theorem extensao_em_np : EmNP codificaEntrada Simbolo.sep bitNaFita Extensao := by
  refine ⟨respostaDaExtensao, Polynomial.X + 1, ⟨verificadorDaExtensao⟩, ?_⟩
  rintro ⟨f, p⟩
  constructor
  · rintro ⟨q, hq⟩
    refine ⟨q.take (horizonteDoNome f), comprimento_sufixo_curto f p q, ?_⟩
    exact verifica_com_sufixo_curto f p q hq
  · rintro ⟨q, -, hq⟩
    exact ⟨q, hq⟩

/-- A fronteira fornece um decisor polinomial para a extensão e, portanto, um
estimador na fita. -/
theorem a_fronteira_da_o_estimador (front : AFronteira) : Nonempty EstimadorNaFita := by
  obtain ⟨d, ⟨D⟩, hd⟩ :=
    GoalPNP.ClassicalFrontierBridge.NP_subset_P_of_frontier
      GoalPNP.PublicCookLevin.cookLevin front codificaEntrada Simbolo.sep bitNaFita
      Extensao extensao_em_np
  exact ⟨estimadorDeDecisor d D hd⟩

/-- E0: a existência do estimador na fita equivale exatamente à fronteira. -/
theorem o_estimador_na_fita_e_a_fronteira : Nonempty EstimadorNaFita ↔ AFronteira :=
  ⟨a_estimacao_da_a_fronteira, a_fronteira_da_o_estimador⟩

#print axioms a_estimacao_da_a_fronteira
#print axioms a_fronteira_da_o_estimador
#print axioms o_estimador_na_fita_e_a_fronteira

end TGLExt.Kimi.AEstimadorNaFita
