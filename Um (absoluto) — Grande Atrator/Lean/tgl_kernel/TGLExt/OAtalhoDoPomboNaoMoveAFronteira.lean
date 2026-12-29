import TGLExt.PomboBinarioNaFita
import TGLExt.CLRSLean.Chapter_34.Section_34_1_Polynomial_Time.Composition

set_option autoImplicit false

/-!
# O atalho do pombo não move a fronteira

O reconhecedor `reconhecePomboUniforme` de `TGLExt.PomboBinarioNaFita` lê `k` da primeira cláusula, compara a
fita com o pombo binário cru `pomboCruo k` sob um orçamento quadrático e, se reconhece, escreve `false`; fora do
atalho, `decideComPomboUniforme` devolve o bit abstrato `decideSAT`. O resto, o *fallback*, é medido por
`AFronteiraForaDe S`: uma máquina TM2 polinomial em toda entrada, que acerta o bit SAT fora de `S`.

Este módulo prova, sem hipótese, que esse resto é a fronteira inteira.

* A **fuga** escreve à frente da fórmula a cláusula sempre verdadeira `x₀ ∨ ¬x₀ ∨ ¬x₀`: preserva o bit SAT
  (`decideSAT_fuga`) e é uma máquina TM2 de um passo (`escritorDaFuga`).
* `AFronteiraForaDe S`: uma máquina TM2 polinomial que acerta o bit SAT em toda fórmula fora de `S`.
* ★ `a_fronteira_fora_do_atalho_por_fuga`: se uma redução polinomial que preserva SAT foge de `S`, então
  `AFronteiraForaDe S ↔ AFronteira`.
* ★ `nenhum_atalho_de_clausulas_pares_move_a_fronteira`: todo atalho que só aceita fórmulas de cláusulas de
  comprimento par deixa a fronteira intacta (a fuga tem comprimento 3).
* ★ `o_atalho_do_pombo_nao_move_a_fronteira`: o reconhecedor `reconhecePomboUniforme` é desse tipo (toda cláusula do
  pombo tem `2k` literais).
* ★ `nenhum_reconhecedor_das_variantes_do_pombo_move_a_fronteira`: o mesmo para todo atalho que só aceite
  variantes do pombo: as cláusulas de `pomboCruo k` em qualquer ordem, cada literal levado por um mapa qualquer
  `r : ℕ × Bool → ℕ × Bool` (o que inclui renomear letras e trocar polaridades) e os literais de cada cláusula
  em qualquer ordem; a prova usa só que toda cláusula tem comprimento par.

Leitura: para todo atalho `S` de cláusulas pares, `AFronteiraForaDe S ↔ AFronteira`; a correção e o orçamento
do reconhecedor estão em `TGLExt.PomboBinarioNaFita`.
Não é cota inferior de SAT; não prova nem refuta `AFronteira`. Estatuto da fronteira: [OPEN].
-/

namespace TGLExt.OAtalhoDoPomboNaoMoveAFronteira

open Turing
open TGLExt.PonteCookLevin
open TGLExt.APonteAoTM2
open TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita

/-! ## A fuga: uma cláusula sempre verdadeira à frente -/

/-- [DEF] A cláusula da fuga, `x₀ ∨ ¬x₀ ∨ ¬x₀`: sempre verdadeira, de comprimento ímpar. -/
def clausulaDaFuga : List (ℕ × Bool) := [(0, true), (0, false), (0, false)]

/-- [DEF] A fuga: escrever a cláusula sempre verdadeira à frente da fórmula. -/
def fuga (f : FormulaCrua) : FormulaCrua := clausulaDaFuga :: f

theorem clausulaDaFuga_length : clausulaDaFuga.length = 3 := rfl

/-- A fuga não muda quem tem Nome. -/
theorem satcru_fuga (f : FormulaCrua) : SATcru (fuga f) ↔ SATcru f := by
  unfold SATcru fuga
  constructor
  · rintro ⟨x, hx⟩
    exact ⟨x, fun C hC => hx C (List.mem_cons.mpr (Or.inr hC))⟩
  · rintro ⟨x, hx⟩
    refine ⟨x, fun C hC => ?_⟩
    rcases List.mem_cons.mp hC with h | h
    · subst h
      cases hx0 : x 0 with
      | false => exact ⟨(0, false), by simp [clausulaDaFuga], hx0⟩
      | true => exact ⟨(0, true), by simp [clausulaDaFuga], hx0⟩
    · exact hx C h

/-- A fuga preserva o bit SAT. -/
theorem decideSAT_fuga (f : FormulaCrua) : decideSAT (fuga f) = decideSAT f := by
  classical
  have h : satisfazivel (fuga f) ↔ satisfazivel f := by
    rw [TGLExt.ATetelestaiNaTM2.satisfazivel_iff_satcru,
      TGLExt.ATetelestaiNaTM2.satisfazivel_iff_satcru]
    exact satcru_fuga f
  unfold decideSAT
  by_cases hs : satisfazivel f
  · rw [decide_eq_true hs, decide_eq_true (h.mpr hs)]
  · rw [decide_eq_false hs, decide_eq_false (fun h' => hs (h.mp h'))]

/-- Na fita, a fuga é escrever quatro letras à frente. -/
theorem codificaSoFormula_fuga (f : FormulaCrua) :
    codificaSoFormula (fuga f) =
      Simbolo.litT :: Simbolo.litF :: Simbolo.litF :: Simbolo.fimC :: codificaSoFormula f := rfl

/-! ## A máquina da fuga: um passo de TM2 -/

/-- Entrada e saída na mesma pilha; um comando empilha as quatro letras da cláusula da fuga. -/
def maquinaDaFuga : FinTM2 where
  K := Unit
  k₀ := ()
  k₁ := ()
  Γ := fun _ => Simbolo
  Γk₀Fin := inferInstanceAs (Fintype Simbolo)
  σ := Unit
  initialState := ()
  Λ := Unit
  main := ()
  m _ := .push () (fun _ => .fimC) (.push () (fun _ => .litF)
    (.push () (fun _ => .litF) (.push () (fun _ => .litT) .halt)))

def maquinaDaFuga_run (w : List Simbolo) :
    TM2OutputsInTime maquinaDaFuga w
      (some (.litT :: .litF :: .litF :: .fimC :: w)) 1 := by
  refine ⟨⟨1, ?_⟩, le_rfl⟩
  change some (TM2.stepAux (maquinaDaFuga.m ()) () (initList maquinaDaFuga w).stk) =
    some (haltList maquinaDaFuga (.litT :: .litF :: .litF :: .fimC :: w))
  apply congrArg some
  apply (TM2.Cfg.mk.injEq ..).mpr
  refine ⟨rfl, rfl, funext ?_⟩
  intro k
  cases k
  rfl

/-- A fuga na fita, em tempo constante (um passo). -/
noncomputable def escritorDaFuga :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula fuga where
  tm := maquinaDaFuga
  inputAlphabet := Equiv.refl _
  outputAlphabet := Equiv.refl _
  time := 1
  outputsFun := by
    intro f
    change TM2OutputsInTime maquinaDaFuga ((codificaSoFormula f).map id)
      (some ((Simbolo.litT :: .litF :: .litF :: .fimC :: codificaSoFormula f).map id)) _
    simp only [List.map_id_fun, Polynomial.eval_one]
    exact maquinaDaFuga_run (codificaSoFormula f)

/-! ## A fronteira fora de um atalho -/

/-- [DEF] A fronteira fora do atalho `S`: uma máquina TM2 do Mathlib, polinomial, que escreve o bit SAT certo em
toda fórmula fora de `S` (dentro de `S` pode escrever qualquer coisa: lá o atalho responde). -/
def AFronteiraForaDe (S : FormulaCrua → Prop) : Prop :=
  ∃ g : FormulaCrua → Bool, (∀ f, ¬ S f → g f = decideSAT f) ∧
    Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida g)

/-- A fronteira inteira dá a fronteira fora de qualquer atalho. -/
theorem a_fronteira_fora_de_qualquer_atalho (S : FormulaCrua → Prop) :
    AFronteira → AFronteiraForaDe S := by
  rintro ⟨M⟩
  exact ⟨decideSAT, fun _ _ => rfl, ⟨M⟩⟩

/-- ★ **A FUGA DEVOLVE A FRONTEIRA**: se uma redução TM2 polinomial que preserva o bit SAT nunca cai no atalho
`S`, decidir fora de `S` já é decidir tudo: `AFronteiraForaDe S ↔ AFronteira`. -/
theorem a_fronteira_fora_do_atalho_por_fuga (S : FormulaCrua → Prop) (ρ : FormulaCrua → FormulaCrua)
    (hρ : TM2ComputableInPolyTime codificaSoFormula codificaSoFormula ρ)
    (hsat : ∀ f, decideSAT (ρ f) = decideSAT f) (hfora : ∀ f, ¬ S (ρ f)) :
    AFronteiraForaDe S ↔ AFronteira := by
  constructor
  · rintro ⟨g, hg, ⟨M⟩⟩
    obtain ⟨N⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch hρ M
    have heq : g ∘ ρ = decideSAT := by
      funext f
      show g (ρ f) = decideSAT f
      rw [hg (ρ f) (hfora f), hsat f]
    show Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida decideSAT)
    rw [← heq]
    exact ⟨N⟩
  · exact a_fronteira_fora_de_qualquer_atalho S

/-- ★ Todo atalho que nunca aceita uma fórmula começada pela cláusula da fuga deixa a fronteira intacta. -/
theorem a_fronteira_fora_do_atalho (S : FormulaCrua → Prop) (hS : ∀ f, ¬ S (fuga f)) :
    AFronteiraForaDe S ↔ AFronteira :=
  a_fronteira_fora_do_atalho_por_fuga S fuga escritorDaFuga decideSAT_fuga hS

/-! ## Atalhos de cláusulas pares -/

/-- [DEF] Um atalho de cláusulas pares: toda fórmula que ele aceita tem só cláusulas de comprimento par. -/
def AtalhoDeClausulasPares (S : FormulaCrua → Prop) : Prop :=
  ∀ f, S f → ∀ C ∈ f, C.length % 2 = 0

/-- A fuga escapa de todo atalho de cláusulas pares: a cláusula da fuga tem três literais. -/
theorem a_fuga_escapa_das_clausulas_pares {S : FormulaCrua → Prop}
    (hS : AtalhoDeClausulasPares S) (f : FormulaCrua) : ¬ S (fuga f) := by
  intro h
  have h3 := hS (fuga f) h clausulaDaFuga (by simp [fuga])
  rw [clausulaDaFuga_length] at h3
  exact absurd h3 (by decide)

/-- ★ **NENHUM ATALHO DE CLÁUSULAS PARES MOVE A FRONTEIRA.** -/
theorem nenhum_atalho_de_clausulas_pares_move_a_fronteira {S : FormulaCrua → Prop}
    (hS : AtalhoDeClausulasPares S) : AFronteiraForaDe S ↔ AFronteira :=
  a_fronteira_fora_do_atalho S (a_fuga_escapa_das_clausulas_pares hS)

/-- A união de dois atalhos de cláusulas pares é um atalho de cláusulas pares: juntar famílias não muda nada. -/
theorem AtalhoDeClausulasPares.uniao {S T : FormulaCrua → Prop}
    (hS : AtalhoDeClausulasPares S) (hT : AtalhoDeClausulasPares T) :
    AtalhoDeClausulasPares (fun f => S f ∨ T f) := by
  intro f hf
  rcases hf with h | h
  · exact hS f h
  · exact hT f h

/-! ## O reconhecedor uniforme do pombo -/

/-- O atalho `reconhecePomboUniforme` só aceita o pombo cru, e toda cláusula do pombo tem `2k` literais. -/
theorem o_atalho_do_pombo_tem_clausulas_pares :
    AtalhoDeClausulasPares (fun f => reconhecePomboUniforme f = some true) := by
  intro f hf C hC
  have hk := reconhecePomboUniforme_eq (f := f) hf
  rw [← hk] at hC
  rw [clausulaCrua_mem_length hC]
  exact Nat.mul_mod_right 2 _

/-- ★ **O ATALHO DO POMBO NÃO MOVE A FRONTEIRA**: há uma máquina TM2 polinomial em toda
entrada que acerta o bit SAT fora do que `reconhecePomboUniforme` aceita se e somente se `AFronteira`. -/
theorem o_atalho_do_pombo_nao_move_a_fronteira :
    AFronteiraForaDe (fun f => reconhecePomboUniforme f = some true) ↔ AFronteira :=
  nenhum_atalho_de_clausulas_pares_move_a_fronteira o_atalho_do_pombo_tem_clausulas_pares

/-- O atalho não vê o pombo com a fuga à frente, que continua sem Nome: o *fallback* recebe pombos. -/
theorem o_atalho_nao_ve_o_pombo_com_fuga (k : ℕ) :
    reconhecePomboUniforme (fuga (pomboCruo k)) ≠ some true ∧
      decideSAT (fuga (pomboCruo k)) = false :=
  ⟨a_fuga_escapa_das_clausulas_pares o_atalho_do_pombo_tem_clausulas_pares _,
    by rw [decideSAT_fuga, decideSAT_pomboCruo]⟩

/-! ## As variantes do pombo: renomeação, polaridade e ordem -/

/-- [DEF] Uma variante do pombo: as cláusulas de `pomboCruo k` em qualquer ordem, cada literal levado por um mapa
qualquer `r` (renomeação das letras e troca de polaridades) e os literais de cada cláusula em qualquer ordem. -/
def VarianteDoPombo (f : FormulaCrua) : Prop :=
  ∃ (k : ℕ) (r : ℕ × Bool → ℕ × Bool) (g : FormulaCrua),
    g.Perm (pomboCruo k) ∧ List.Forall₂ (fun C D => C.Perm (D.map r)) f g

/-- Toda fórmula está, cláusula a cláusula, na relação da variante consigo mesma (mapa identidade). -/
theorem forall₂_perm_map_id (l : FormulaCrua) :
    List.Forall₂ (fun C D => C.Perm (D.map id)) l l := by
  induction l with
  | nil => exact List.Forall₂.nil
  | cons C l ih =>
      refine List.Forall₂.cons ?_ ih
      show C.Perm (List.map id C)
      simp only [List.map_id]
      exact List.Perm.refl C

/-- O pombo cru é variante de si mesmo. -/
theorem pomboCruo_variante (k : ℕ) : VarianteDoPombo (pomboCruo k) := by
  exact ⟨k, id, pomboCruo k, List.Perm.refl _, forall₂_perm_map_id (pomboCruo k)⟩

/-- Num `Forall₂`, todo membro da esquerda tem um par na direita. -/
theorem existe_par_de_forall₂ {α β : Type} {R : α → β → Prop} {l₁ : List α} {l₂ : List β}
    (h : List.Forall₂ R l₁ l₂) : ∀ a ∈ l₁, ∃ b ∈ l₂, R a b := by
  induction h with
  | nil =>
      intro x hx
      simp at hx
  | @cons a b l₁ l₂ hab _ ih =>
      intro x hx
      rcases List.mem_cons.mp hx with h | h
      · subst h
        exact ⟨b, by simp, hab⟩
      · obtain ⟨y, hy, hR⟩ := ih x h
        exact ⟨y, List.mem_cons.mpr (Or.inr hy), hR⟩

/-- Toda variante do pombo tem só cláusulas de comprimento `2k`. -/
theorem as_variantes_do_pombo_tem_clausulas_pares : AtalhoDeClausulasPares VarianteDoPombo := by
  rintro f ⟨k, r, g, hg, hfg⟩ C hC
  obtain ⟨D, hD, hCD⟩ := existe_par_de_forall₂ hfg C hC
  have hCD' : C.Perm (D.map r) := hCD
  have hDk : D.length = 2 * k := clausulaCrua_mem_length (hg.mem_iff.mp hD)
  rw [hCD'.length_eq, List.length_map, hDk]
  exact Nat.mul_mod_right 2 _

/-- ★ **NENHUM RECONHECEDOR DAS VARIANTES DO POMBO MOVE A FRONTEIRA**: qualquer atalho que só aceite variantes do
pombo (`VarianteDoPombo`: qualquer mapa dos literais, qualquer ordem) deixa para o *fallback* exatamente `AFronteira`. -/
theorem nenhum_reconhecedor_das_variantes_do_pombo_move_a_fronteira (S : FormulaCrua → Prop)
    (hS : ∀ f, S f → VarianteDoPombo f) : AFronteiraForaDe S ↔ AFronteira :=
  nenhum_atalho_de_clausulas_pares_move_a_fronteira
    (fun f hf => as_variantes_do_pombo_tem_clausulas_pares f (hS f hf))

end TGLExt.OAtalhoDoPomboNaoMoveAFronteira
