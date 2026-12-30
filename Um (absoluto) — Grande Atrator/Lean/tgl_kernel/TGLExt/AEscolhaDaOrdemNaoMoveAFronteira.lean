import TGLExt.OCustoDaJanela
import TGLExt.OAtalhoDoPomboNaoMoveAFronteira

set_option autoImplicit false

/-!
# A escolha da ordem não move a fronteira

Em `AJanelaNaOrdemLida` e `OCustoDaJanela`, o decisor que pula lê a ordem da própria fita (a
primeira ocorrência de cada letra); na janela w, a tabela dele tem, em todo prefixo da ordem lida,
no máximo (2ʷ + 1)·(2·tamanho do DAG + 1) registros, e, para k > 0, a escada de janela k + 1 tem
pelo menos 2ᵏ registros no prefixo k. Este módulo trata das fórmulas que têm alguma ordem de
janela w, mesmo que a ordem lida não dê janela w: para cada w, existe uma função que coincide com
o bit SAT em toda fórmula sem ordem de janela w e que uma TM2 calcula em tempo polinomial se e
somente se vale `AFronteira`.

* `TemOrdemDeJanela w f`: existe uma lista sem repetição dos índices em que cada cláusula cabe em w
  posições seguidas. A ordem só é afirmada como existente.
* `classe_tem_ordem`: toda fórmula da classe da janela w na ordem lida tem ordem de janela w (a
  ordem lida, nos índices, é a testemunha).
* `toda_formula_tem_janela`: toda fórmula está na classe da janela cuja largura é o comprimento da
  ordem lida (o número de letras distintas da fita).
* A **fuga larga** escreve à frente da fórmula a cláusula ¬x₀ ∨ x₀ ∨ x₁ ∨ … ∨ x_w, sempre
  verdadeira, o que preserva o bit SAT (`decideSAT_fugaLarga`); a cláusula tem w + 1 letras
  distintas, então nenhuma ordem dá janela w à fórmula resultante (`fugaLarga_escapa`). Na fita é
  empilhar uma palavra fixa: para cada w, uma máquina TM2 com cota de tempo 1
  (`maquinaDoPrefixo`, `escritorDaFugaLarga`).
* ★ `achar_a_ordem_nao_move_a_fronteira w`: `AFronteiraForaDe (TemOrdemDeJanela w) ↔ AFronteira`.
* ★ `a_classe_da_janela_nao_move_a_fronteira w`: o mesmo para a classe da janela na ordem lida.
* ★ `a_largura_e_o_preco`: toda fórmula está na classe da janela w para algum w; para cada w, a
  tabela do decisor que pula tem, na classe da janela w, cota polinomial no comprimento da
  codificação da fórmula; e, para cada w, `AFronteiraForaDe` da classe da janela na ordem lida e
  a de `TemOrdemDeJanela w` equivalem a `AFronteira`.

As cotas desta família são da tabela do decisor que pula, não do tempo na fita. Para este decisor,
nenhum polinômio em (w + tamanho do DAG) limita a tabela
(`OCustoDaJanela.nao_ha_cota_polinomial_na_largura`).

Literatura [KNOWN], não tipada aqui: para w ≥ 1, `TemOrdemDeJanela w f` equivale a dizer que o
grafo das letras que partilham cláusula tem largura de banda ≤ w − 1. Para w fixo, decidir isso é
polinomial (Saxe, 1980, programação dinâmica em n^O(w)); com w na entrada, é NP-completo
(Papadimitriou, 1976). `AFronteira` segue [OPEN].
-/

namespace TGLExt.AEscolhaDaOrdemNaoMoveAFronteira

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.AOrdemLidaDaFita
open TGLExt.OsBlocosNaOrdemLida (CotaPolinomialPulando)
open TGLExt.AJanelaNaOrdemLida (JanelaNaOrdemLida ClasseDaJanela)
open TGLExt.OAtalhoDoPomboNaoMoveAFronteira (AFronteiraForaDe a_fronteira_fora_do_atalho_por_fuga)

/-! ## 1. Ter uma ordem de janela w -/

/-- [DEF] A fórmula tem uma ordem de janela w: uma lista sem repetição dos índices em que cada cláusula cabe
em w posições seguidas. -/
def TemOrdemDeJanela (w : ℕ) (f : FormulaCrua) : Prop :=
  ∃ π : List ℕ, π.Nodup ∧ ∀ C ∈ f, ∃ i, ∀ p ∈ C, p.1 ∈ (π.take (i + w)).drop i

/-- A classe da janela na ordem lida tem ordem de janela w: a própria ordem lida, lida nos índices. -/
theorem classe_tem_ordem (w : ℕ) (f : FormulaCrua) (hf : ClasseDaJanela w f) :
    TemOrdemDeJanela w f := by
  refine ⟨(ordemLida (paraCNF f)).map Fin.val,
    List.Nodup.map Fin.val_injective (nodup_ordemLida _), ?_⟩
  intro C hC
  obtain ⟨i, hi⟩ := hf _ (List.mem_map_of_mem hC)
  refine ⟨i, fun p hp => ?_⟩
  have h1 := hi _ (List.mem_map_of_mem hp)
  have h2 := List.mem_map_of_mem (f := Fin.val) h1
  rw [List.map_drop, List.map_take] at h2
  rw [← comoNome_val (nomesDaFita_pos f) (indice_na_fita f hC hp)]
  exact h2

/-- Toda fórmula está na classe da janela cuja largura é o comprimento da ordem lida (o número das
suas letras distintas). -/
theorem toda_formula_tem_janela (f : FormulaCrua) :
    ClasseDaJanela (ordemLida (paraCNF f)).length f := by
  intro C hC
  refine ⟨0, fun l hl => ?_⟩
  rw [Nat.zero_add, List.take_length, List.drop_zero]
  exact (mem_ordemLida _ _).mpr (List.mem_flatMap.mpr ⟨C, hC, List.mem_map.mpr ⟨l, hl, rfl⟩⟩)

/-! ## 2. A fuga larga -/

/-- [DEF] A cláusula larga ¬x₀ ∨ x₀ ∨ x₁ ∨ … ∨ x_w: sempre verdadeira, com w + 1 letras distintas. -/
def clausulaLarga (w : ℕ) : List (ℕ × Bool) := (0, false) :: (List.range (w + 1)).map fun i => (i, true)

/-- [DEF] A fuga larga: escrever a cláusula larga à frente da fórmula. -/
def fugaLarga (w : ℕ) (f : FormulaCrua) : FormulaCrua := clausulaLarga w :: f

/-- Nenhuma ordem dá janela w à fuga larga: a cláusula larga tem w + 1 letras distintas e a janela tem no
máximo w posições. -/
theorem fugaLarga_escapa (w : ℕ) (f : FormulaCrua) : ¬ TemOrdemDeJanela w (fugaLarga w f) := by
  rintro ⟨π, -, hπ⟩
  obtain ⟨i, hi⟩ := hπ (clausulaLarga w) (List.mem_cons.mpr (Or.inl rfl))
  have hsub : Finset.range (w + 1) ⊆ ((π.take (i + w)).drop i).toFinset := by
    intro j hj
    rw [List.mem_toFinset]
    exact hi (j, true) (List.mem_cons.mpr (Or.inr (List.mem_map.mpr
      ⟨j, List.mem_range.mpr (Finset.mem_range.mp hj), rfl⟩)))
  have h1 := Finset.card_le_card hsub
  have h2 := List.toFinset_card_le ((π.take (i + w)).drop i)
  have h3 : ((π.take (i + w)).drop i).length ≤ w := by
    simp only [List.length_drop, List.length_take]
    omega
  rw [Finset.card_range] at h1
  omega

/-- A fuga larga preserva a satisfazibilidade. -/
theorem satcru_fugaLarga (w : ℕ) (f : FormulaCrua) : SATcru (fugaLarga w f) ↔ SATcru f := by
  unfold SATcru fugaLarga
  constructor
  · rintro ⟨x, hx⟩
    exact ⟨x, fun C hC => hx C (List.mem_cons.mpr (Or.inr hC))⟩
  · rintro ⟨x, hx⟩
    refine ⟨x, fun C hC => ?_⟩
    rcases List.mem_cons.mp hC with h | h
    · subst h
      cases hx0 : x 0 with
      | false => exact ⟨(0, false), List.mem_cons.mpr (Or.inl rfl), hx0⟩
      | true =>
          exact ⟨(0, true), List.mem_cons.mpr (Or.inr (List.mem_map.mpr
            ⟨0, List.mem_range.mpr (Nat.succ_pos w), rfl⟩)), hx0⟩
    · exact hx C h

/-- A fuga larga preserva o bit SAT. -/
theorem decideSAT_fugaLarga (w : ℕ) (f : FormulaCrua) : decideSAT (fugaLarga w f) = decideSAT f := by
  classical
  have h : satisfazivel (fugaLarga w f) ↔ satisfazivel f := by
    rw [TGLExt.ATetelestaiNaTM2.satisfazivel_iff_satcru,
      TGLExt.ATetelestaiNaTM2.satisfazivel_iff_satcru]
    exact satcru_fugaLarga w f
  unfold decideSAT
  by_cases hs : satisfazivel f
  · rw [decide_eq_true hs, decide_eq_true (h.mpr hs)]
  · rw [decide_eq_false hs, decide_eq_false (fun h' => hs (h.mp h'))]

/-! ## 3. Empilhar uma palavra fixa: um passo de TM2 -/

/-- Empilha as letras de u, a última primeiro, e segue com q: no fim a pilha começa por u. -/
def empilha : List Simbolo → TM2.Stmt (fun _ : Unit => Simbolo) Unit Unit →
    TM2.Stmt (fun _ : Unit => Simbolo) Unit Unit
  | [], q => q
  | a :: u, q => empilha u (.push () (fun _ => a) q)

theorem stepAux_empilha (u : List Simbolo) :
    ∀ (q : TM2.Stmt (fun _ : Unit => Simbolo) Unit Unit) (v : Unit)
      (S : ∀ _ : Unit, List Simbolo),
      TM2.stepAux (empilha u q) v S = TM2.stepAux q v (Function.update S () (u ++ S ())) := by
  induction u with
  | nil =>
      intro q v S
      show TM2.stepAux q v S = _
      rw [List.nil_append, Function.update_eq_self]
  | cons a u ih =>
      intro q v S
      show TM2.stepAux (empilha u (.push () (fun _ => a) q)) v S = _
      rw [ih]
      show TM2.stepAux q v (Function.update (Function.update S () (u ++ S ())) ()
          (a :: (Function.update S () (u ++ S ())) ())) = _
      rw [Function.update_self, Function.update_idem, List.cons_append]

/-- Entrada e saída na mesma pilha; um comando empilha a palavra u. -/
def maquinaDoPrefixo (u : List Simbolo) : FinTM2 where
  K := Unit
  k₀ := ()
  k₁ := ()
  Γ := fun _ => Simbolo
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
  σ := Unit
  initialState := ()
  Λ := Unit
  main := ()
  m _ := empilha u .halt

def maquinaDoPrefixo_run (u w : List Simbolo) :
    TM2OutputsInTime (maquinaDoPrefixo u) w (some (u ++ w)) 1 := by
  refine ⟨⟨1, ?_⟩, le_rfl⟩
  change some (TM2.stepAux (empilha u .halt) () (initList (maquinaDoPrefixo u) w).stk) =
    some (haltList (maquinaDoPrefixo u) (u ++ w))
  rw [stepAux_empilha]
  apply congrArg some
  apply (TM2.Cfg.mk.injEq ..).mpr
  refine ⟨rfl, rfl, funext ?_⟩
  intro k
  cases k
  rfl

/-- Na fita, uma cláusula à frente é a palavra dela à frente. -/
theorem codificaSoFormula_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := by
  simp only [codificaSoFormula, codificaEntrada, codificaFormula, List.flatMap_cons,
    List.append_assoc]

/-- A fuga larga na fita, com cota de tempo 1 (no máximo um passo). -/
noncomputable def escritorDaFugaLarga (w : ℕ) :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula (fugaLarga w) where
  tm := maquinaDoPrefixo (codificaClausula (clausulaLarga w))
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 1
  outputsFun := by
    intro f
    change TM2OutputsInTime (maquinaDoPrefixo (codificaClausula (clausulaLarga w)))
      ((codificaSoFormula f).map id) (some ((codificaSoFormula (fugaLarga w f)).map id)) _
    simp only [List.map_id_fun, Polynomial.eval_one]
    have h := maquinaDoPrefixo_run (codificaClausula (clausulaLarga w)) (codificaSoFormula f)
    rw [← codificaSoFormula_cons] at h
    exact h

/-! ## 4. As paredes -/

/-- ★ **ACHAR A ORDEM NÃO MOVE A FRONTEIRA**: existe uma função que coincide com o bit SAT em toda
fórmula sem ordem de janela w (nas que têm alguma, o valor é livre) e que uma TM2 calcula em tempo
polinomial se e somente se vale `AFronteira`. -/
theorem achar_a_ordem_nao_move_a_fronteira (w : ℕ) :
    AFronteiraForaDe (TemOrdemDeJanela w) ↔ AFronteira :=
  a_fronteira_fora_do_atalho_por_fuga _ (fugaLarga w) (escritorDaFugaLarga w)
    (decideSAT_fugaLarga w) (fugaLarga_escapa w)

/-- ★ O mesmo para a classe da janela na ordem lida. -/
theorem a_classe_da_janela_nao_move_a_fronteira (w : ℕ) :
    AFronteiraForaDe (ClasseDaJanela w) ↔ AFronteira :=
  a_fronteira_fora_do_atalho_por_fuga _ (fugaLarga w) (escritorDaFugaLarga w)
    (decideSAT_fugaLarga w) (fun f h => fugaLarga_escapa w f (classe_tem_ordem w _ h))

/-- ★ **A LARGURA É O PREÇO**: toda fórmula está na classe da janela w para algum w; para cada w, a
tabela do decisor que pula tem, na classe da janela w, cota polinomial no comprimento da
codificação da fórmula; e, para cada w, `AFronteiraForaDe` da classe da janela na ordem lida e a
de `TemOrdemDeJanela w` equivalem a `AFronteira`. -/
theorem a_largura_e_o_preco :
    (∀ f : FormulaCrua, ∃ w, ClasseDaJanela w f) ∧
    (∀ w, CotaPolinomialPulando (ClasseDaJanela w)) ∧
    (∀ w, AFronteiraForaDe (ClasseDaJanela w) ↔ AFronteira) ∧
    (∀ w, AFronteiraForaDe (TemOrdemDeJanela w) ↔ AFronteira) :=
  ⟨fun f => ⟨_, toda_formula_tem_janela f⟩, TGLExt.OCustoDaJanela.cota_polinomial_na_janela_dois,
    a_classe_da_janela_nao_move_a_fronteira, achar_a_ordem_nao_move_a_fronteira⟩

end TGLExt.AEscolhaDaOrdemNaoMoveAFronteira
