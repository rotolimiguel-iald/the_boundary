import TGLExt.Kimi.AFracaoDiadicaDoCusto
import TGLExt.Kimi.APertencimentoUnario
import TGLExt.AConferenciaIncremental
import TGLExt.TM2IgualdadeUnaria
import TGLExt.TM2IgualdadeListas

set_option autoImplicit false

/-!
# O resumo de uma cláusula crua na fita

A entrada é uma cláusula crua `C` e um prefixo `p`, codificados como a fórmula de uma só cláusula
por `codificaEntrada ([C], p)`. A saída usa `TM2ProcuraCodigos.codigoResposta`: `none` vira
`[false]` e `some k` vira `true :: List.replicate k false`.

Este módulo trata somente do resumo de uma cláusula. Não constrói a máquina do numerador `A` inteiro
nem afirma `AFronteira`.
-/

namespace TGLExt.Kimi.AResumoDaClausulaNaFita

open Turing
open TGLExt TGLExt.TraducaoTuring TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.Kimi.AFracaoDiadicaDoCusto
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.AConferenciaIncremental
open TGLExt.AOrdemFielNaFita
open CLRS.Chapter34.Turing.PolyBuilder

abbrev LiteralCruo := ℕ × Bool

/-- O literal é lido exatamente quando seu índice está dentro do prefixo. -/
def literalLido (l : LiteralCruo) (p : List Bool) : Bool :=
  decide (l.1 < p.length)

/-- O literal lido satisfaz a cláusula quando o prefixo contém exatamente sua polaridade. -/
def literalSatisfaz (l : LiteralCruo) (p : List Bool) : Bool :=
  literalLido l p && decide (p[l.1]? = some l.2)

/-- Há duas polaridades da mesma variável na lista crua. -/
def complementarCruo (C : List LiteralCruo) : Bool :=
  C.any fun l => C.any fun m => decide (l.1 = m.1) && decide (l.2 ≠ m.2)

/-- Literais ainda livres; os lidos e falsos são descartados. -/
def livresCruos (C : List LiteralCruo) (p : List Bool) : List LiteralCruo :=
  C.filter fun l => !(literalLido l p)

/-- O resumo puro: inatividade ou o número de variáveis livres distintas. -/
def resumoCruo (C : List LiteralCruo) (p : List Bool) : Option ℕ :=
  if C.any (fun l => literalSatisfaz l p) = true then none
  else if complementarCruo (livresCruos C p) = true then none
  else some (((livresCruos C p).map Prod.fst).dedup.length)

/-- A entrada documentada, restrita à fórmula `[C]`. -/
def entradaResumo (q : List LiteralCruo × List Bool) : List Simbolo :=
  codificaEntrada ([q.1], q.2)

/-- A codificação de entrada é injetiva pela injetividade de `codificaEntrada`. -/
theorem entradaResumo_injetiva : Function.Injective entradaResumo := by
  rintro ⟨C, p⟩ ⟨D, q⟩ h
  have h' := codificaEntrada_injetiva h
  simp only [Prod.mk.injEq, List.cons.injEq] at h'
  exact Prod.ext h'.1.1 h'.2

/-- A saída `Option ℕ` já usada pela busca genérica de códigos. -/
def saidaResumo : Option ℕ → List Bool := TGLExt.TM2ProcuraCodigos.codigoResposta

@[simp] theorem saidaResumo_none : saidaResumo none = [false] := rfl
@[simp] theorem saidaResumo_some (k : ℕ) :
    saidaResumo (some k) = true :: List.replicate k false := rfl

/-! ## Testes puros, inclusive prefixos mais longos que a cláusula -/

example : resumoCruo [] [] = some 0 := rfl
example : resumoCruo [(0, true)] [true] = none := rfl
example : resumoCruo [(0, true)] [false] = some 0 := rfl
example : resumoCruo [(2, true), (2, true)] [false] = some 1 := rfl
example : resumoCruo [(1, true), (1, false)] [] = none := rfl
example : resumoCruo [(0, true), (1, false)] [false, true] = some 0 := rfl
example : resumoCruo [(0, true), (1, false), (2, true)] [false, true, false, true] =
    some 0 := rfl

theorem mem_drop_finRange (n k : ℕ) (j : Fin n) :
    j ∈ (List.finRange n).drop k ↔ k ≤ j.val := by
  constructor
  · intro h
    rw [List.mem_iff_getElem] at h
    obtain ⟨t, ht, hjt⟩ := h
    have hval := congrArg Fin.val hjt
    rw [List.getElem_drop, List.getElem_finRange] at hval
    change k + t = j.val at hval
    omega
  · intro hk
    rw [List.mem_iff_getElem]
    let t := j.val - k
    have ht : t < ((List.finRange n).drop k).length := by
      simp only [List.length_drop, List.length_finRange]
      dsimp [t]
      omega
    refine ⟨t, ht, ?_⟩
    rw [List.getElem_drop, List.getElem_finRange]
    apply Fin.ext
    change k + (j.val - k) = j.val
    omega

theorem length_eq_de_mem {α : Type} [DecidableEq α] (u v : List α)
    (hu : u.Nodup) (hv : v.Nodup) (hmem : ∀ x, x ∈ u ↔ x ∈ v) : u.length = v.length := by
  have hfin : u.toFinset = v.toFinset := by
    ext x
    simp only [List.mem_toFinset]
    exact hmem x
  have hc := congrArg Finset.card hfin
  rw [List.toFinset_card_of_nodup hu, List.toFinset_card_of_nodup hv] at hc
  exact hc

/-- O mesmo conversor usado por `paraClausula`, especializado à fórmula `[C]`. -/
def paraLiteralDaClausula (C : List LiteralCruo) (l : LiteralCruo) :
    Literal (nomesDaFita [C]) :=
  ⟨comoNome _ (nomesDaFita_pos [C]) l.1, l.2⟩

theorem paraClausula_singleton (C D : List LiteralCruo) :
    paraClausula [C] D = D.map (paraLiteralDaClausula C) := rfl

theorem mem_livresCruos (C : List LiteralCruo) (p : List Bool) (l : LiteralCruo) :
    l ∈ livresCruos C p ↔ l ∈ C ∧ p.length ≤ l.1 := by
  simp [livresCruos, literalLido, not_lt]

theorem paraLiteralDaClausula_mem_drop (C : List LiteralCruo) (p : List Bool)
    (l : LiteralCruo) (hl : l ∈ C) :
    (paraLiteralDaClausula C l).var ∈
        (List.finRange (nomesDaFita [C])).drop p.length ↔ p.length ≤ l.1 := by
  have hi : l.1 < nomesDaFita [C] := indice_na_fita [C] (by simp) hl
  change comoNome _ (nomesDaFita_pos [C]) l.1 ∈
    (List.finRange (nomesDaFita [C])).drop p.length ↔ _
  rw [mem_drop_finRange, comoNome_val (nomesDaFita_pos [C]) hi]

theorem mem_literaisLivres_para (C : List LiteralCruo) (p : List Bool)
    (lt : Literal (nomesDaFita [C])) :
    lt ∈ literaisLivres (paraClausula [C] C)
        ((List.finRange (nomesDaFita [C])).drop p.length) ↔
      ∃ l ∈ livresCruos C p, paraLiteralDaClausula C l = lt := by
  simp only [literaisLivres, List.mem_dedup, List.mem_filter, paraClausula_singleton,
    List.mem_map, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨l, hl, rfl⟩, hfree⟩
    refine ⟨l, (mem_livresCruos C p l).mpr ⟨hl, ?_⟩, rfl⟩
    exact (paraLiteralDaClausula_mem_drop C p l hl).mp hfree
  · rintro ⟨l, hl, rfl⟩
    have hlC := (mem_livresCruos C p l).mp hl
    exact ⟨⟨l, hlC.1, rfl⟩, (paraLiteralDaClausula_mem_drop C p l hlC.1).mpr hlC.2⟩

theorem paraLiteralDaClausula_var_val (C : List LiteralCruo) (l : LiteralCruo)
    (hl : l ∈ C) : (paraLiteralDaClausula C l).var.val = l.1 := by
  exact comoNome_val (nomesDaFita_pos [C]) (indice_na_fita [C] (by simp) hl)

theorem atribuicao_paraLiteral (C : List LiteralCruo) (p : List Bool)
    (l : LiteralCruo) (hl : l ∈ C) :
    atribuicaoDosBits p (paraLiteralDaClausula C l).var = p[l.1]?.getD false := by
  simp only [atribuicaoDosBits, paraLiteralDaClausula]
  rw [comoNome_val (nomesDaFita_pos [C]) (indice_na_fita [C] (by simp) hl)]

theorem literalSatisfaz_para (C : List LiteralCruo) (p : List Bool)
    (l : LiteralCruo) (hl : l ∈ C) :
    literalSatisfaz l p = (literalLido l p &&
      (paraLiteralDaClausula C l).vale (atribuicaoDosBits p)) := by
  by_cases h : l.1 < p.length
  · have hget : p[l.1]? = some p[l.1] := List.getElem?_eq_getElem h
    simp only [literalSatisfaz, literalLido, h, decide_true, Bool.true_and]
    rw [Literal.vale, atribuicao_paraLiteral C p l hl, hget]
    change decide (some p[l.1] = some l.2) = (p[l.1] == l.2)
    cases l.2 <;> cases p[l.1] <;> rfl
  · simp [literalSatisfaz, literalLido, h]

theorem letraLidaSatisfazCrua_eq_any (C : List LiteralCruo) (p : List Bool) :
    letraLidaSatisfazCrua [C] C ((List.finRange (nomesDaFita [C])).drop p.length)
        (atribuicaoDosBits p) = C.any (fun l => literalSatisfaz l p) := by
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro h
    obtain ⟨lt, hlt, hfree, hvale⟩ := (letraLidaSatisfaz_eq_true _ _ _).mp h
    rw [paraClausula_singleton, List.mem_map] at hlt
    obtain ⟨l, hl, rfl⟩ := hlt
    have hread : l.1 < p.length := by
      by_contra hn
      exact hfree ((paraLiteralDaClausula_mem_drop C p l hl).mpr (by omega))
    have hs : literalSatisfaz l p = true := by
      rw [literalSatisfaz_para C p l hl]
      simp [literalLido, hread, hvale]
    exact List.any_eq_true.mpr ⟨l, hl, hs⟩
  · intro h
    obtain ⟨l, hl, hs⟩ := List.any_eq_true.mp h
    have hs' := hs
    rw [literalSatisfaz_para C p l hl, Bool.and_eq_true] at hs'
    have hread : l.1 < p.length := by simpa [literalLido] using hs'.1
    apply (letraLidaSatisfaz_eq_true _ _ _).mpr
    refine ⟨paraLiteralDaClausula C l, ?_, ?_, hs'.2⟩
    · rw [paraClausula_singleton, List.mem_map]
      exact ⟨l, hl, rfl⟩
    · intro hfree
      have hle := (paraLiteralDaClausula_mem_drop C p l hl).mp hfree
      exact (Nat.not_lt_of_ge hle) hread

theorem complementoLivreCruo_eq (C : List LiteralCruo) (p : List Bool) :
    complementoLivreCruo [C] C ((List.finRange (nomesDaFita [C])).drop p.length) =
      complementarCruo (livresCruos C p) := by
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro h
    obtain ⟨lt, hlt, mt, hmt, hlL, hvar, hpos⟩ :=
      (complementoLivre_eq_true _ _).mp h
    rw [paraClausula_singleton, List.mem_map] at hlt hmt
    obtain ⟨l, hl, rfl⟩ := hlt
    obtain ⟨m, hm, rfl⟩ := hmt
    have hlel := (paraLiteralDaClausula_mem_drop C p l hl).mp hlL
    have hmL : (paraLiteralDaClausula C m).var ∈
        (List.finRange (nomesDaFita [C])).drop p.length := by
      rw [← hvar]
      exact hlL
    have hlem := (paraLiteralDaClausula_mem_drop C p m hm).mp hmL
    have hindex : l.1 = m.1 := by
      have hv := congrArg Fin.val hvar
      rw [paraLiteralDaClausula_var_val C l hl,
        paraLiteralDaClausula_var_val C m hm] at hv
      exact hv
    apply List.any_eq_true.mpr
    refine ⟨l, (mem_livresCruos C p l).mpr ⟨hl, hlel⟩, List.any_eq_true.mpr ?_⟩
    refine ⟨m, (mem_livresCruos C p m).mpr ⟨hm, hlem⟩, ?_⟩
    have hpos' : l.2 ≠ m.2 := hpos
    simp [hindex, hpos']
  · intro h
    obtain ⟨l, hlF, hmAny⟩ := List.any_eq_true.mp h
    obtain ⟨m, hmF, hcomp⟩ := List.any_eq_true.mp hmAny
    rw [Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hcomp
    have hindex : l.1 = m.1 := hcomp.1
    have hpos : l.2 ≠ m.2 := hcomp.2
    have hl := (mem_livresCruos C p l).mp hlF
    have hm := (mem_livresCruos C p m).mp hmF
    apply (complementoLivre_eq_true _ _).mpr
    refine ⟨paraLiteralDaClausula C l, ?_, paraLiteralDaClausula C m, ?_, ?_, ?_, ?_⟩
    · rw [paraClausula_singleton, List.mem_map]
      exact ⟨l, hl.1, rfl⟩
    · rw [paraClausula_singleton, List.mem_map]
      exact ⟨m, hm.1, rfl⟩
    · exact (paraLiteralDaClausula_mem_drop C p l hl.1).mpr hl.2
    · apply Fin.ext
      rw [paraLiteralDaClausula_var_val C l hl.1,
        paraLiteralDaClausula_var_val C m hm.1]
      exact hindex
    · exact hpos

theorem variaveisLivresCruas_length_eq (C : List LiteralCruo) (p : List Bool) :
    (variaveisLivresCruas [C] C ((List.finRange (nomesDaFita [C])).drop p.length)).length =
      ((livresCruos C p).map Prod.fst).dedup.length := by
  let F := livresCruos C p
  let V := variaveisLivresCruas [C] C ((List.finRange (nomesDaFita [C])).drop p.length)
  let u := V.map Fin.val
  let v := (F.map Prod.fst).dedup
  have hu : u.Nodup := by
    apply List.Nodup.map_on _ (List.nodup_dedup _)
    intro a _ b _ hab
    exact Fin.ext hab
  have hv : v.Nodup := List.nodup_dedup _
  have hmem : ∀ i, i ∈ u ↔ i ∈ v := by
    intro i
    constructor
    · intro hi
      obtain ⟨j, hj, hji⟩ := List.mem_map.mp hi
      obtain ⟨lt, hlt, hjlt⟩ := List.mem_map.mp (List.mem_dedup.mp hj)
      obtain ⟨l, hlF, hll⟩ := (mem_literaisLivres_para C p lt).mp hlt
      apply List.mem_dedup.mpr
      apply List.mem_map.mpr
      refine ⟨l, hlF, ?_⟩
      calc
        l.1 = (paraLiteralDaClausula C l).var.val :=
          (paraLiteralDaClausula_var_val C l (mem_livresCruos C p l |>.mp hlF).1).symm
        _ = lt.var.val := by rw [hll]
        _ = j.val := by rw [hjlt]
        _ = i := hji
    · intro hi
      obtain ⟨l, hlF, hli⟩ := List.mem_map.mp (List.mem_dedup.mp hi)
      apply List.mem_map.mpr
      refine ⟨(paraLiteralDaClausula C l).var, ?_, ?_⟩
      · apply List.mem_dedup.mpr
        apply List.mem_map.mpr
        exact ⟨paraLiteralDaClausula C l,
          (mem_literaisLivres_para C p _).mpr ⟨l, hlF, rfl⟩, rfl⟩
      · calc
          (paraLiteralDaClausula C l).var.val = l.1 :=
            paraLiteralDaClausula_var_val C l (mem_livresCruos C p l |>.mp hlF).1
          _ = i := hli
  calc
    V.length = u.length := by simp [u]
    _ = v.length := length_eq_de_mem u v hu hv hmem
    _ = _ := rfl

theorem resumoCruo_eq_normalizacao (C : List LiteralCruo) (p : List Bool) :
    resumoCruo C p =
      if clausulaAtivaCrua [C] C ((List.finRange (nomesDaFita [C])).drop p.length)
          (atribuicaoDosBits p) = true then
        some (variaveisLivresCruas [C] C
          ((List.finRange (nomesDaFita [C])).drop p.length)).length
      else none := by
  rw [resumoCruo, ← letraLidaSatisfazCrua_eq_any C p,
    ← complementoLivreCruo_eq C p, ← variaveisLivresCruas_length_eq C p]
  simp only [clausulaAtivaCrua, letraLidaSatisfazCrua, complementoLivreCruo,
    variaveisLivresCruas]
  unfold clausulaAtiva
  by_cases hr : letraLidaSatisfaz (paraClausula [C] C)
      ((List.finRange (nomesDaFita [C])).drop p.length) (atribuicaoDosBits p) = true
  · simp [hr]
  · have hr' : letraLidaSatisfaz (paraClausula [C] C)
        ((List.finRange (nomesDaFita [C])).drop p.length) (atribuicaoDosBits p) = false :=
      Bool.eq_false_of_not_eq_true hr
    by_cases hc : complementoLivre (paraClausula [C] C)
        ((List.finRange (nomesDaFita [C])).drop p.length) = true
    · simp [hr, hc]
    · have hc' : complementoLivre (paraClausula [C] C)
          ((List.finRange (nomesDaFita [C])).drop p.length) = false :=
        Bool.eq_false_of_not_eq_true hc
      simp [hr', hc']

/-- O resumo determina exatamente a contribuição da única cláusula a `A`. -/
theorem resumoCruo_contribuicao (C : List LiteralCruo) (p : List Bool) :
    A [C] p = match resumoCruo C p with
      | none => 0
      | some k => 2 ^ (nomesDaFita [C] - k) := by
  simp only [A, AEm, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Nat.add_zero]
  rw [resumoCruo_eq_normalizacao]
  simp only [contribuicaoDaClausulaCrua, contribuicaoDaClausula, clausulaAtivaCrua,
    variaveisLivresCruas]
  by_cases ha : clausulaAtiva (paraClausula [C] C)
      ((List.finRange (nomesDaFita [C])).drop p.length) (atribuicaoDosBits p) = true
  · simp [ha]
  · simp [ha]

/-! ## O estado da varredura polinomial -/

structure EstadoResumo where
  vistos : List LiteralCruo
  restantes : List LiteralCruo
  prefixo : List Bool
  inativa : Bool

def estadoInicial (C : List LiteralCruo) (p : List Bool) : EstadoResumo :=
  ⟨[], C, p, false⟩

def complementar (l : LiteralCruo) : LiteralCruo := (l.1, !l.2)

def adicionaVisto (lida duplicado complementarVisto : Bool) : Bool :=
  (!lida) && (!duplicado) && (!complementarVisto)

def passoComFlags (s : EstadoResumo) (lida satisfaz duplicado complementarVisto : Bool) :
    EstadoResumo :=
  match s.restantes with
  | [] => s
  | l :: C =>
      { vistos := if adicionaVisto lida duplicado complementarVisto = true then l :: s.vistos else s.vistos
        restantes := C
        prefixo := s.prefixo
        inativa := s.inativa || satisfaz || ((!lida) && complementarVisto) }

def passo (s : EstadoResumo) : EstadoResumo :=
  match s.restantes with
  | [] => s
  | l :: _ => passoComFlags s (literalLido l s.prefixo) (literalSatisfaz l s.prefixo)
      (decide (l ∈ s.vistos)) (decide (complementar l ∈ s.vistos))

def resumoEstado (s : EstadoResumo) : Option ℕ :=
  if s.inativa then none else some s.vistos.length

/-- Cada literal visto traz uma divisória própria para a adaptação à tabela de busca. -/
def codificaVistos (S : List LiteralCruo) : List Simbolo :=
  S.flatMap (fun l => codificaLiteral l ++ [Simbolo.sep]) ++ [Simbolo.fimC]

/-- A guarda vem primeiro; depois os vistos, os restantes e o prefixo preservado. -/
def codificaEstado (s : EstadoResumo) : List Simbolo :=
  Fronteira418.bitParaSimbolo s.inativa :: codificaVistos s.vistos ++
    codificaClausula s.restantes ++ [Simbolo.fimF, Simbolo.sep] ++ codificaBits s.prefixo

def codificaCabeca : Option LiteralCruo → List Simbolo
  | none => [Simbolo.fimC]
  | some l => codificaLiteral l

/-- No trabalho da rodada, a guarda e a cabeça são expostas antes do estado completo. -/
def codificaTrabalho (s : EstadoResumo) : List Simbolo :=
  [Fronteira418.bitParaSimbolo s.inativa] ++ codificaCabeca s.restantes.head? ++
    [Simbolo.sep] ++ codificaEstado s

theorem codificaEstado_inicial (C : List LiteralCruo) (p : List Bool) :
    codificaEstado (estadoInicial C p) =
      [Simbolo.zero, Simbolo.fimC] ++ entradaResumo (C, p) := by
  simp [codificaEstado, estadoInicial, codificaVistos, entradaResumo, codificaEntrada,
    codificaFormula, Fronteira418.bitParaSimbolo]

theorem codificaVistos_cons (l : LiteralCruo) (S : List LiteralCruo) :
    codificaVistos (l :: S) = codificaLiteral l ++ Simbolo.sep :: codificaVistos S := by
  simp [codificaVistos, List.append_assoc]

theorem passoComFlags_nao_cresce (s : EstadoResumo) (a b c d : Bool) :
    (codificaEstado (passoComFlags s a b c d)).length ≤ (codificaEstado s).length + 1 := by
  obtain ⟨S, C, p, inativa⟩ := s
  cases C with
  | nil => simp [passoComFlags]
  | cons l C =>
      cases h : adicionaVisto a c d with
      | false =>
          simp only [passoComFlags, h, Bool.false_eq_true, if_false]
          simp only [codificaEstado, codificaClausula, List.flatMap_cons, List.length_append,
            List.length_cons, List.length_nil]
          omega
      | true =>
          simp only [passoComFlags, h, if_true]
          simp only [codificaEstado]
          rw [codificaVistos_cons]
          simp only [codificaClausula, List.flatMap_cons, List.length_append,
            List.length_cons, List.length_nil]
          omega

theorem passo_nao_cresce (s : EstadoResumo) :
    (codificaEstado (passo s)).length ≤ (codificaEstado s).length + 1 := by
  unfold passo
  cases h : s.restantes with
  | nil => simp
  | cons l C => exact passoComFlags_nao_cresce _ _ _ _ _

theorem restantes_iterado (s : EstadoResumo) (t : ℕ) :
    (passo^[t] s).restantes = s.restantes.drop t := by
  induction t generalizing s with
  | zero => rfl
  | succ t ih =>
      rw [Function.iterate_succ_apply, ih]
      cases h : s.restantes with
      | nil => simp [passo, h, List.drop]
      | cons l C => simp [passo, passoComFlags, h, List.drop]

theorem codificaClausula_length_inferior (C : List LiteralCruo) :
    C.length ≤ (codificaClausula C).length := by
  have hflat : C.length ≤ (C.flatMap codificaLiteral).length := by
    induction C with
    | nil => rfl
    | cons l C ih =>
        rw [List.flatMap_cons, List.length_append]
        have hl : 1 ≤ (codificaLiteral l).length := by
          obtain ⟨i, b⟩ := l
          cases b <;> simp [codificaLiteral]
        simp only [List.length_cons]
        omega
  simp only [codificaClausula, List.length_append, List.length_cons, List.length_nil]
  omega

theorem estadoInicial_length_inferior (C : List LiteralCruo) (p : List Bool) :
    C.length ≤ (codificaEstado (estadoInicial C p)).length := by
  have h := codificaClausula_length_inferior C
  simp [codificaEstado, estadoInicial, codificaVistos, List.length_append]
  omega

theorem iterado_termina (C : List LiteralCruo) (p : List Bool) :
    (passo^[(codificaEstado (estadoInicial C p)).length + 1] (estadoInicial C p)).restantes = [] := by
  rw [restantes_iterado]
  apply List.drop_eq_nil_iff.mpr
  change C.length ≤ (codificaEstado (estadoInicial C p)).length + 1
  have h := estadoInicial_length_inferior C p
  omega

/-! ## Adaptadores de estado finito -/

theorem simbolos_codificaLiteral (l : LiteralCruo) (x : Simbolo) (hx : x ∈ codificaLiteral l) :
    x = Simbolo.litT ∨ x = Simbolo.litF ∨ x = Simbolo.tick := by
  obtain ⟨i, b⟩ := l
  rw [codificaLiteral_eq, List.mem_cons, List.mem_replicate] at hx
  rcases hx with rfl | ⟨_, rfl⟩
  · cases b <;> simp
  · exact Or.inr (Or.inr rfl)

theorem simbolos_corpoClausula (C : List LiteralCruo) (x : Simbolo)
    (hx : x ∈ C.flatMap codificaLiteral) : x ≠ Simbolo.fimC := by
  obtain ⟨l, _, hx⟩ := List.mem_flatMap.mp hx
  rcases simbolos_codificaLiteral l x hx with rfl | rfl | rfl <;> exact Simbolo.noConfusion

theorem simbolos_corpoVistos (S : List LiteralCruo) (x : Simbolo)
    (hx : x ∈ S.flatMap (fun l => codificaLiteral l ++ [Simbolo.sep])) : x ≠ Simbolo.fimC := by
  obtain ⟨l, _, hx⟩ := List.mem_flatMap.mp hx
  rw [List.mem_append, List.mem_singleton] at hx
  rcases hx with hx | rfl
  · rcases simbolos_codificaLiteral l x hx with rfl | rfl | rfl <;> exact Simbolo.noConfusion
  · exact Simbolo.noConfusion

inductive ModoCabeca where
  | guarda | vistos | inicio | ticks | ignora
  deriving DecidableEq, Fintype

def acaoCabeca : ModoCabeca → Simbolo → Option Simbolo × ModoCabeca
  | .guarda, _ => (none, .vistos)
  | .vistos, .fimC => (none, .inicio)
  | .vistos, _ => (none, .vistos)
  | .inicio, .litT => (some .litT, .ticks)
  | .inicio, .litF => (some .litF, .ticks)
  | .inicio, .fimC => (some .fimC, .ignora)
  | .inicio, _ => (none, .ignora)
  | .ticks, .tick => (some .tick, .ticks)
  | .ticks, _ => (none, .ignora)
  | .ignora, _ => (none, .ignora)

def specCabeca : MapaComEstadoSpec ModoCabeca := ⟨.guarda, acaoCabeca⟩

theorem cabeca_vistos (S : List LiteralCruo) (R : List Simbolo) :
    reescreveComEstadoDe specCabeca .vistos (codificaVistos S ++ R) =
      reescreveComEstadoDe specCabeca .inicio R := by
  induction S with
  | nil => exact reescreve_um specCabeca .vistos .inicio Simbolo.fimC R rfl
  | cons l S ih =>
      rw [codificaVistos_cons, List.append_assoc, List.cons_append,
        reescreve_pula specCabeca .vistos (codificaLiteral l) _ (fun x hx => by
          rcases simbolos_codificaLiteral l x hx with rfl | rfl | rfl <;> rfl),
        reescreve_um specCabeca ModoCabeca.vistos ModoCabeca.vistos Simbolo.sep
          (codificaVistos S ++ R) rfl]
      exact ih

theorem cabeca_ticks (x : Simbolo) (R : List Simbolo) (hx : x ≠ Simbolo.tick) :
    reescreveComEstadoDe specCabeca .ticks (x :: R) = [] := by
  rw [reescreve_um specCabeca .ticks .ignora x R (by cases x <;> first | rfl | exact absurd rfl hx),
    ← List.append_nil R, reescreve_pula specCabeca .ignora R [] (fun _ _ => rfl)]
  rfl

theorem cabeca_ticks_replicate (i : ℕ) (x : Simbolo) (R : List Simbolo)
    (hx : x ≠ Simbolo.tick) :
    reescreveComEstadoDe specCabeca .ticks (List.replicate i Simbolo.tick ++ x :: R) =
      List.replicate i Simbolo.tick := by
  induction i with
  | zero => exact cabeca_ticks x R hx
  | succ i ih =>
      rw [List.replicate_succ, List.cons_append,
        reescreve_emite specCabeca .ticks .ticks Simbolo.tick Simbolo.tick _ rfl]
      exact congrArg (List.cons Simbolo.tick) ih

theorem cabeca_literal (i : ℕ) (b : Bool) (x : Simbolo) (R : List Simbolo)
    (hx : x ≠ Simbolo.tick) :
    reescreveComEstadoDe specCabeca .inicio (codificaLiteral (i, b) ++ x :: R) =
      codificaLiteral (i, b) := by
  cases b with
  | false =>
      change reescreveComEstadoDe specCabeca .inicio
        (Simbolo.litF :: (List.replicate i Simbolo.tick ++ x :: R)) =
          Simbolo.litF :: List.replicate i Simbolo.tick
      rw [reescreve_emite specCabeca .inicio .ticks Simbolo.litF Simbolo.litF _ rfl,
        cabeca_ticks_replicate i x R hx]
  | true =>
      change reescreveComEstadoDe specCabeca .inicio
        (Simbolo.litT :: (List.replicate i Simbolo.tick ++ x :: R)) =
          Simbolo.litT :: List.replicate i Simbolo.tick
      rw [reescreve_emite specCabeca .inicio .ticks Simbolo.litT Simbolo.litT _ rfl,
        cabeca_ticks_replicate i x R hx]

theorem cabeca_correto (s : EstadoResumo) :
    reescreveComEstado specCabeca (codificaEstado s) = codificaCabeca s.restantes.head? := by
  obtain ⟨S, C, p, inativa⟩ := s
  simp only [codificaEstado, List.cons_append, List.nil_append, List.append_assoc]
  show reescreveComEstadoDe specCabeca .guarda _ = _
  rw [reescreve_um specCabeca .guarda .vistos _ _ rfl, cabeca_vistos]
  cases C with
  | nil =>
      simp only [codificaClausula, List.flatMap_nil, List.nil_append, List.head?_nil,
        codificaCabeca, List.singleton_append]
      rw [reescreve_emite specCabeca .inicio .ignora Simbolo.fimC Simbolo.fimC _ rfl,
        ← List.append_nil (Simbolo.fimF :: Simbolo.sep :: codificaBits p),
        reescreve_pula specCabeca .ignora _ [] (fun _ _ => rfl)]
      rfl
  | cons l C =>
      obtain ⟨i, b⟩ := l
      simp only [codificaClausula, List.flatMap_cons, List.append_assoc, List.head?_cons,
        codificaCabeca]
      cases C with
      | nil =>
          simp only [List.flatMap_nil, List.nil_append, List.cons_append]
          exact cabeca_literal i b Simbolo.fimC _ Simbolo.noConfusion
      | cons m C =>
          obtain ⟨j, c⟩ := m
          rw [List.flatMap_cons, codificaLiteral_eq j c]
          simp only [List.append_assoc, List.cons_append]
          cases c with
          | false =>
              simp only [Bool.false_eq_true, if_false]
              exact cabeca_literal i b Simbolo.litF _ Simbolo.noConfusion
          | true =>
              exact cabeca_literal i b Simbolo.litT _ Simbolo.noConfusion

/-- A guarda é simplesmente o primeiro símbolo. -/
theorem guarda_correto (s : EstadoResumo) :
    reescreveComEstado specG (codificaEstado s) = [Fronteira418.bitParaSimbolo s.inativa] := by
  obtain ⟨S, C, p, inativa⟩ := s
  simp only [codificaEstado, List.cons_append]
  show reescreveComEstadoDe specG .inicio _ = _
  rw [reescreve_emite specG .inicio .resto _ _ _ rfl,
    ← List.append_nil (codificaVistos S ++ codificaClausula C ++
      [Simbolo.fimF, Simbolo.sep] ++ codificaBits p),
    reescreve_pula specG .resto _ [] (fun _ _ => rfl)]
  rfl

noncomputable def maquinaDaGuarda :
    TM2ComputableInPolyTime codificaEstado id
      (fun s => [Fronteira418.bitParaSimbolo s.inativa]) :=
  trocaSaida (naEntrada codificaEstado (mapa specG)) guarda_correto

noncomputable def maquinaDaCabeca :
    TM2ComputableInPolyTime codificaEstado id (fun s => codificaCabeca s.restantes.head?) :=
  trocaSaida (naEntrada codificaEstado (mapa specCabeca)) cabeca_correto

noncomputable def maquinaDoTrabalho :
    TM2ComputableInPolyTime codificaEstado codificaTrabalho id := by
  let J := junta maquinaDaGuarda (junta maquinaDaCabeca
    (naEntrada codificaEstado (prefixo [Simbolo.sep])))
  exact trocaSaida J (fun s => by simp [codificaTrabalho, List.append_assoc])

noncomputable def inicializadorResumo :
    TM2ComputableInPolyTime entradaResumo codificaEstado
      (fun q => estadoInicial q.1 q.2) := by
  let M := naEntrada entradaResumo (prefixo [Simbolo.zero, Simbolo.fimC])
  exact trocaSaida M (fun q => by
    simp only [id_eq]
    exact (codificaEstado_inicial q.1 q.2).symm)

/-! ## Saída e a obrigação exata que falta -/

inductive ModoSaida where
  | inicio | vistos | ignora
  deriving DecidableEq, Fintype

def acaoSaida : ModoSaida → Simbolo → Option Simbolo × ModoSaida
  | .inicio, .zero => (some .um, .vistos)
  | .inicio, .um => (some .zero, .ignora)
  | .inicio, _ => (none, .ignora)
  | .vistos, .litT => (some .zero, .vistos)
  | .vistos, .litF => (some .zero, .vistos)
  | .vistos, .fimC => (none, .ignora)
  | .vistos, _ => (none, .vistos)
  | .ignora, _ => (none, .ignora)

def specSaida : MapaComEstadoSpec ModoSaida := ⟨.inicio, acaoSaida⟩

def saidaEmSimbolos (s : EstadoResumo) : List Simbolo :=
  if s.inativa then [Simbolo.zero]
  else Simbolo.um :: List.replicate s.vistos.length Simbolo.zero

theorem saida_vistos (S : List LiteralCruo) (R : List Simbolo) :
    reescreveComEstadoDe specSaida .vistos (codificaVistos S ++ R) =
      List.replicate S.length Simbolo.zero := by
  induction S with
  | nil =>
      simp only [codificaVistos, List.flatMap_nil, List.nil_append, List.length_nil,
        List.replicate_zero, List.singleton_append]
      rw [reescreve_um specSaida .vistos .ignora Simbolo.fimC R rfl,
        ← List.append_nil R, reescreve_pula specSaida .ignora R [] (fun _ _ => rfl)]
      rfl
  | cons l S ih =>
      obtain ⟨i, b⟩ := l
      rw [codificaVistos_cons, List.append_assoc, List.cons_append, codificaLiteral_eq]
      cases b with
      | false =>
          simp only [Bool.false_eq_true, if_false, List.cons_append]
          rw [reescreve_emite specSaida .vistos .vistos Simbolo.litF Simbolo.zero _ rfl,
            reescreve_pula specSaida .vistos (List.replicate i Simbolo.tick) _
              (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
            reescreve_um specSaida .vistos .vistos Simbolo.sep _ rfl, ih]
          rfl
      | true =>
          simp only [if_true, List.cons_append]
          rw [reescreve_emite specSaida .vistos .vistos Simbolo.litT Simbolo.zero _ rfl,
            reescreve_pula specSaida .vistos (List.replicate i Simbolo.tick) _
              (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
            reescreve_um specSaida .vistos .vistos Simbolo.sep _ rfl, ih]
          rfl

theorem saida_ignora (R : List Simbolo) :
    reescreveComEstadoDe specSaida .ignora R = [] := by
  induction R with
  | nil => rfl
  | cons x R ih =>
      rw [reescreveComEstadoDe]
      exact ih

theorem saida_correto (s : EstadoResumo) :
    reescreveComEstado specSaida (codificaEstado s) = saidaEmSimbolos s := by
  obtain ⟨S, C, p, inativa⟩ := s
  cases inativa with
  | false =>
      simp only [codificaEstado, Fronteira418.bitParaSimbolo, saidaEmSimbolos, Bool.false_eq_true,
        if_false]
      show reescreveComEstadoDe specSaida .inicio _ = _
      simp only [List.cons_append, List.append_assoc]
      rw [reescreve_emite specSaida .inicio .vistos Simbolo.zero Simbolo.um _ rfl]
      exact congrArg (List.cons Simbolo.um) (saida_vistos S _)
  | true =>
      simp only [codificaEstado, Fronteira418.bitParaSimbolo, saidaEmSimbolos, if_true]
      show reescreveComEstadoDe specSaida .inicio _ = _
      simp only [List.cons_append, List.append_assoc]
      rw [reescreve_emite specSaida .inicio .ignora Simbolo.um Simbolo.zero _ rfl,
        saida_ignora]

theorem mapa_saida_codificaOpcao (s : EstadoResumo) :
    (reescreveComEstado specSaida (codificaEstado s)).map simboloParaBit =
      saidaResumo (resumoEstado s) := by
  rw [saida_correto]
  obtain ⟨S, C, p, inativa⟩ := s
  cases inativa <;>
    simp [saidaEmSimbolos, resumoEstado, saidaResumo,
      TGLExt.TM2ProcuraCodigos.codigoResposta, simboloParaBit]

noncomputable def finalizadorResumo :
    TM2ComputableInPolyTime codificaEstado saidaResumo resumoEstado := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (naEntrada codificaEstado (mapa specSaida))
    (listMap_computableInPolyTime simboloParaBit))
  exact trocaSaida C mapa_saida_codificaOpcao

/-! ## Correção da rodada -/

/-- Os literais livres já processados e os ainda presentes na cauda. -/
def uniaoNormalizada (s : EstadoResumo) : List LiteralCruo :=
  s.vistos ++ livresCruos s.restantes s.prefixo

/-- O resumo da cauda, usando os vistos como acumulador. -/
def resumoParcial (s : EstadoResumo) : Option ℕ :=
  if s.inativa then none
  else if s.restantes.any (fun l => literalSatisfaz l s.prefixo) = true then none
  else if complementarCruo (uniaoNormalizada s) = true then none
  else some ((uniaoNormalizada s).map Prod.fst).dedup.length

theorem complementarCruo_eq_de_mem {C D : List LiteralCruo}
    (h : ∀ l, l ∈ C ↔ l ∈ D) : complementarCruo C = complementarCruo D := by
  apply Bool.eq_iff_iff.mpr
  simp only [complementarCruo, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · rintro ⟨l, hl, m, hm, hi, hp⟩
    exact ⟨l, (h l).mp hl, m, (h m).mp hm, hi, hp⟩
  · rintro ⟨l, hl, m, hm, hi, hp⟩
    exact ⟨l, (h l).mpr hl, m, (h m).mpr hm, hi, hp⟩

theorem length_dedup_map_fst_eq_de_mem {C D : List LiteralCruo}
    (h : ∀ l, l ∈ C ↔ l ∈ D) :
    (C.map Prod.fst).dedup.length = (D.map Prod.fst).dedup.length := by
  apply length_eq_de_mem _ _ (List.nodup_dedup _) (List.nodup_dedup _)
  intro i
  simp only [List.mem_dedup, List.mem_map]
  constructor
  · rintro ⟨l, hl, hi⟩
    exact ⟨l, (h l).mp hl, hi⟩
  · rintro ⟨l, hl, hi⟩
    exact ⟨l, (h l).mpr hl, hi⟩

theorem resumoParcial_eq_de_mem (s t : EstadoResumo)
    (hi : s.inativa = t.inativa)
    (ha : s.restantes.any (fun l => literalSatisfaz l s.prefixo) =
      t.restantes.any (fun l => literalSatisfaz l t.prefixo))
    (hm : ∀ l, l ∈ uniaoNormalizada s ↔ l ∈ uniaoNormalizada t) :
    resumoParcial s = resumoParcial t := by
  unfold resumoParcial
  rw [hi, ha, complementarCruo_eq_de_mem hm, length_dedup_map_fst_eq_de_mem hm]

theorem resumoParcial_inicial (C : List LiteralCruo) (p : List Bool) :
    resumoParcial (estadoInicial C p) = resumoCruo C p := rfl

theorem mem_uniao_lido (S : List LiteralCruo) (l : LiteralCruo) (C : List LiteralCruo)
    (p : List Bool) (hl : literalLido l p = true) (m : LiteralCruo) :
    m ∈ S ++ livresCruos C p ↔ m ∈ S ++ livresCruos (l :: C) p := by
  simp [livresCruos, hl]

theorem mem_uniao_duplicado (S : List LiteralCruo) (l : LiteralCruo) (C : List LiteralCruo)
    (p : List Bool) (hl : literalLido l p = false) (hd : l ∈ S) (m : LiteralCruo) :
    m ∈ S ++ livresCruos C p ↔ m ∈ S ++ livresCruos (l :: C) p := by
  simp only [livresCruos, List.filter_cons, hl, Bool.not_false, if_true, List.mem_append,
    List.mem_cons]
  constructor
  · intro h
    rcases h with h | h
    · exact Or.inl h
    · exact Or.inr (Or.inr h)
  · intro h
    rcases h with h | h | h
    · exact Or.inl h
    · subst m
      exact Or.inl hd
    · exact Or.inr h

theorem mem_uniao_novo (S : List LiteralCruo) (l : LiteralCruo) (C : List LiteralCruo)
    (p : List Bool) (hl : literalLido l p = false) (m : LiteralCruo) :
    m ∈ (l :: S) ++ livresCruos C p ↔ m ∈ S ++ livresCruos (l :: C) p := by
  simp only [livresCruos, List.filter_cons, hl, Bool.not_false, List.mem_append, List.mem_cons]
  aesop

theorem complementarCruo_de_par (C : List LiteralCruo) (l : LiteralCruo)
    (hl : l ∈ C) (hc : complementar l ∈ C) : complementarCruo C = true := by
  apply List.any_eq_true.mpr
  refine ⟨l, hl, List.any_eq_true.mpr ⟨complementar l, hc, ?_⟩⟩
  obtain ⟨i, b⟩ := l
  cases b <;> simp [complementar]

theorem resumoParcial_eq_none_de_complementar (S : List LiteralCruo) (l : LiteralCruo)
    (C : List LiteralCruo) (p : List Bool) (hl : literalLido l p = false)
    (hc : complementar l ∈ S) : resumoParcial ⟨S, l :: C, p, false⟩ = none := by
  have hcomp : complementarCruo (S ++ l :: livresCruos C p) = true := by
    apply complementarCruo_de_par _ l
    · simp
    · exact List.mem_append_left _ hc
  have hs : literalSatisfaz l p = false := by simp [literalSatisfaz, hl]
  by_cases htail : C.any (fun m => literalSatisfaz m p) = true
  · simp [resumoParcial, htail]
  · have hany : (l :: C).any (fun m => literalSatisfaz m p) = false := by
      simp [hs, htail]
    simp [resumoParcial, hany, uniaoNormalizada, livresCruos, hl]
    exact hcomp

theorem resumoParcial_passo (s : EstadoResumo) :
    resumoParcial (passo s) = resumoParcial s := by
  obtain ⟨S, C, p, inativa⟩ := s
  cases C with
  | nil => rfl
  | cons l C =>
      cases hin : inativa with
      | true => simp [passo, passoComFlags, resumoParcial]
      | false =>
          cases hs : literalSatisfaz l p with
          | true => simp [passo, passoComFlags, resumoParcial, hs]
          | false =>
              cases hl : literalLido l p with
              | true =>
                  apply resumoParcial_eq_de_mem
                  · simp [passo, passoComFlags, hl, hs, adicionaVisto]
                  · simp [passo, passoComFlags, hs]
                  · intro m
                    simpa [passo, passoComFlags, hl, hs, adicionaVisto, uniaoNormalizada] using
                      mem_uniao_lido S l C p hl m
              | false =>
                  cases hc : decide (complementar l ∈ S) with
                  | true =>
                      have hc' : complementar l ∈ S := by simpa using hc
                      calc
                        resumoParcial (passo ⟨S, l :: C, p, false⟩) = none := by
                          simp [passo, passoComFlags, resumoParcial, hl, hs, hc, adicionaVisto]
                        _ = resumoParcial ⟨S, l :: C, p, false⟩ :=
                          (resumoParcial_eq_none_de_complementar S l C p hl hc').symm
                  | false =>
                      cases hd : decide (l ∈ S) with
                      | true =>
                          apply resumoParcial_eq_de_mem
                          · simp [passo, passoComFlags, hl, hs, hc, hd, adicionaVisto]
                          · simp [passo, passoComFlags, hs]
                          · intro m
                            simpa [passo, passoComFlags, hl, hs, hc, hd, adicionaVisto,
                              uniaoNormalizada] using
                              mem_uniao_duplicado S l C p hl (by simpa using hd) m
                      | false =>
                          apply resumoParcial_eq_de_mem
                          · simp [passo, passoComFlags, hl, hs, hc, hd, adicionaVisto]
                          · simp [passo, passoComFlags, hs]
                          · intro m
                            simpa [passo, passoComFlags, hl, hs, hc, hd, adicionaVisto,
                              uniaoNormalizada] using mem_uniao_novo S l C p hl m

theorem eq_complementar_de_diferenca {l m : LiteralCruo}
    (hi : l.1 = m.1) (hp : l.2 ≠ m.2) : m = complementar l := by
  obtain ⟨i, b⟩ := l
  obtain ⟨j, c⟩ := m
  cases b <;> cases c <;> simp_all [complementar]

theorem nao_mem_var_de_flags (l : LiteralCruo) (S : List LiteralCruo)
    (hd : decide (l ∈ S) = false) (hc : decide (complementar l ∈ S) = false) :
    l.1 ∉ S.map Prod.fst := by
  intro hm
  obtain ⟨m, hmS, hmi⟩ := List.mem_map.mp hm
  have hi : l.1 = m.1 := hmi.symm
  by_cases hp : l.2 = m.2
  · have hlm : l = m := Prod.ext hi hp
    have htrue : decide (l ∈ S) = true := by simp [hlm, hmS]
    rw [hd] at htrue
    contradiction
  · have hm' : m = complementar l := eq_complementar_de_diferenca hi hp
    have hmem : complementar l ∈ S := hm' ▸ hmS
    have htrue : decide (complementar l ∈ S) = true := by simp [hmem]
    rw [hc] at htrue
    contradiction

def VistosDistintos (s : EstadoResumo) : Prop := (s.vistos.map Prod.fst).Nodup

theorem vistosDistintos_passo (s : EstadoResumo) (h : VistosDistintos s) :
    VistosDistintos (passo s) := by
  obtain ⟨S, C, p, inativa⟩ := s
  unfold VistosDistintos at h ⊢
  cases C with
  | nil => exact h
  | cons l C =>
      simp only [passo, passoComFlags]
      cases ha : adicionaVisto (literalLido l p) (decide (l ∈ S))
          (decide (complementar l ∈ S)) with
      | false => simpa [ha] using h
      | true =>
          have hflags : (literalLido l p = false ∧ decide (l ∈ S) = false) ∧
              decide (complementar l ∈ S) = false := by
            simpa [adicionaVisto, Bool.and_eq_true] using ha
          simp only [if_true, List.map_cons, List.nodup_cons]
          exact ⟨nao_mem_var_de_flags l S hflags.1.2 hflags.2, h⟩

theorem vistosDistintos_iterado (s : EstadoResumo) (h : VistosDistintos s) (t : ℕ) :
    VistosDistintos (passo^[t] s) := by
  induction t generalizing s with
  | zero => exact h
  | succ t ih =>
      rw [Function.iterate_succ_apply]
      exact ih (passo s) (vistosDistintos_passo s h)

theorem resumoParcial_iterado (s : EstadoResumo) (t : ℕ) :
    resumoParcial (passo^[t] s) = resumoParcial s := by
  induction t generalizing s with
  | zero => rfl
  | succ t ih =>
      rw [Function.iterate_succ_apply, ih, resumoParcial_passo]

theorem complementarCruo_cons_false (l : LiteralCruo) (S : List LiteralCruo)
    (hc : complementar l ∉ S) (hS : complementarCruo S = false) :
    complementarCruo (l :: S) = false := by
  apply Bool.eq_false_of_not_eq_true
  intro h
  obtain ⟨a, ha, hAny⟩ := List.any_eq_true.mp h
  obtain ⟨b, hb, hab⟩ := List.any_eq_true.mp hAny
  rw [Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq] at hab
  rw [List.mem_cons] at ha hb
  rcases ha with ha | ha
  · rcases hb with hb | hb
    · apply False.elim
      apply hab.2
      rw [ha, hb]
    · have hbc : b = complementar a := eq_complementar_de_diferenca hab.1 hab.2
      rw [ha] at hbc
      exact hc (hbc ▸ hb)
  · rcases hb with hb | hb
    · have hac : a = complementar b :=
        eq_complementar_de_diferenca hab.1.symm (Ne.symm hab.2)
      rw [hb] at hac
      exact hc (hac ▸ ha)
    · have htrue : complementarCruo S = true := by
        apply List.any_eq_true.mpr
        refine ⟨a, ha, List.any_eq_true.mpr ⟨b, hb, ?_⟩⟩
        rw [Bool.and_eq_true, decide_eq_true_eq, decide_eq_true_eq]
        exact hab
      rw [hS] at htrue
      contradiction

theorem complementarCruo_false_de_nodup_vars (S : List LiteralCruo)
    (h : (S.map Prod.fst).Nodup) : complementarCruo S = false := by
  induction S with
  | nil => rfl
  | cons l S ih =>
      rw [List.map_cons, List.nodup_cons] at h
      apply complementarCruo_cons_false
      · intro hc
        have hm : l.1 ∈ S.map Prod.fst :=
          List.mem_map.mpr ⟨complementar l, hc, rfl⟩
        exact h.1 hm
      · exact ih h.2

theorem resumoParcial_final (s : EstadoResumo) (hr : s.restantes = [])
    (hv : VistosDistintos s) : resumoParcial s = resumoEstado s := by
  obtain ⟨S, C, p, inativa⟩ := s
  change C = [] at hr
  subst C
  cases inativa with
  | false =>
      have hc := complementarCruo_false_de_nodup_vars S hv
      have hd : (S.map Prod.fst).dedup = S.map Prod.fst := List.dedup_eq_self.mpr hv
      simp [resumoParcial, resumoEstado, uniaoNormalizada, livresCruos, hc, hd]
  | true => simp [resumoParcial, resumoEstado]

/-! ## Pequenos adaptadores da rodada -/

def sinalEscolhido (forcar : Option Bool) (b : Bool) : Bool :=
  match forcar with
  | none => b
  | some c => c

def literalDoTrabalho (forcar : Option Bool) (s : EstadoResumo) : LiteralCruo :=
  match s.restantes.head? with
  | none => (0, sinalEscolhido forcar false)
  | some l => (l.1, sinalEscolhido forcar l.2)

inductive ModoLiteral where
  | guarda | inicio | ticks | ignora
  deriving DecidableEq, Fintype

def simboloDoSinal (b : Bool) : Simbolo := if b then Simbolo.litT else Simbolo.litF

def acaoLiteral (forcar : Option Bool) : ModoLiteral → Simbolo → Option Simbolo × ModoLiteral
  | .guarda, _ => (none, .inicio)
  | .inicio, .litT => (some (simboloDoSinal (sinalEscolhido forcar true)), .ticks)
  | .inicio, .litF => (some (simboloDoSinal (sinalEscolhido forcar false)), .ticks)
  | .inicio, .fimC => (some (simboloDoSinal (sinalEscolhido forcar false)), .ignora)
  | .inicio, _ => (none, .ignora)
  | .ticks, .tick => (some .tick, .ticks)
  | .ticks, _ => (none, .ignora)
  | .ignora, _ => (none, .ignora)

def specLiteral (forcar : Option Bool) : MapaComEstadoSpec ModoLiteral :=
  ⟨.guarda, acaoLiteral forcar⟩

theorem literal_ticks (forcar : Option Bool) (i : ℕ) (R : List Simbolo) :
    reescreveComEstadoDe (specLiteral forcar) .ticks
      (List.replicate i Simbolo.tick ++ Simbolo.sep :: R) = List.replicate i Simbolo.tick := by
  rw [reescreve_copia (specLiteral forcar) .ticks (List.replicate i Simbolo.tick) _
      (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
    reescreve_um (specLiteral forcar) .ticks .ignora Simbolo.sep R rfl,
    ← List.append_nil R, reescreve_pula (specLiteral forcar) .ignora R [] (fun _ _ => rfl)]
  simp [reescreveComEstadoDe]

theorem literal_some (forcar : Option Bool) (i : ℕ) (b : Bool) (R : List Simbolo) :
    reescreveComEstadoDe (specLiteral forcar) .inicio
      (codificaLiteral (i, b) ++ Simbolo.sep :: R) =
        codificaLiteral (i, sinalEscolhido forcar b) := by
  cases b with
  | false =>
      cases hs : sinalEscolhido forcar false with
      | false =>
          change reescreveComEstadoDe (specLiteral forcar) .inicio
            (Simbolo.litF :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
          rw [reescreve_emite (specLiteral forcar) .inicio .ticks Simbolo.litF Simbolo.litF _ (by simp [specLiteral, acaoLiteral, hs, simboloDoSinal]),
            literal_ticks]
          rfl
      | true =>
          change reescreveComEstadoDe (specLiteral forcar) .inicio
            (Simbolo.litF :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
          rw [reescreve_emite (specLiteral forcar) .inicio .ticks Simbolo.litF Simbolo.litT _ (by simp [specLiteral, acaoLiteral, hs, simboloDoSinal]),
            literal_ticks]
          rfl
  | true =>
      cases hs : sinalEscolhido forcar true with
      | false =>
          change reescreveComEstadoDe (specLiteral forcar) .inicio
            (Simbolo.litT :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
          rw [reescreve_emite (specLiteral forcar) .inicio .ticks Simbolo.litT Simbolo.litF _ (by simp [specLiteral, acaoLiteral, hs, simboloDoSinal]),
            literal_ticks]
          rfl
      | true =>
          change reescreveComEstadoDe (specLiteral forcar) .inicio
            (Simbolo.litT :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
          rw [reescreve_emite (specLiteral forcar) .inicio .ticks Simbolo.litT Simbolo.litT _ (by simp [specLiteral, acaoLiteral, hs, simboloDoSinal]),
            literal_ticks]
          rfl

theorem literal_none (forcar : Option Bool) (R : List Simbolo) :
    reescreveComEstadoDe (specLiteral forcar) .inicio (Simbolo.fimC :: R) =
      codificaLiteral (0, sinalEscolhido forcar false) := by
  cases hs : sinalEscolhido forcar false with
  | false =>
      rw [reescreve_emite (specLiteral forcar) .inicio .ignora Simbolo.fimC Simbolo.litF _ (by simp [specLiteral, acaoLiteral, hs, simboloDoSinal]),
        ← List.append_nil R, reescreve_pula (specLiteral forcar) .ignora R [] (fun _ _ => rfl)]
      rfl
  | true =>
      rw [reescreve_emite (specLiteral forcar) .inicio .ignora Simbolo.fimC Simbolo.litT _ (by simp [specLiteral, acaoLiteral, hs, simboloDoSinal]),
        ← List.append_nil R, reescreve_pula (specLiteral forcar) .ignora R [] (fun _ _ => rfl)]
      rfl

theorem literal_correto (forcar : Option Bool) (s : EstadoResumo) :
    reescreveComEstado (specLiteral forcar) (codificaTrabalho s) =
      codificaLiteral (literalDoTrabalho forcar s) := by
  obtain ⟨S, C, p, inativa⟩ := s
  simp only [codificaTrabalho, List.append_assoc, List.cons_append]
  show reescreveComEstadoDe (specLiteral forcar) .guarda _ = _
  rw [reescreve_um (specLiteral forcar) .guarda .inicio _ _ rfl]
  cases C with
  | nil => exact literal_none forcar _
  | cons l C =>
      obtain ⟨i, b⟩ := l
      exact literal_some forcar i b _

noncomputable def maquinaDoLiteral (forcar : Option Bool) :
    TM2ComputableInPolyTime codificaTrabalho id
      (fun s => codificaLiteral (literalDoTrabalho forcar s)) :=
  trocaSaida (naEntrada codificaTrabalho (mapa (specLiteral forcar))) (literal_correto forcar)

inductive ModoPrefixoTrabalho where
  | guarda | cabeca | ticks | separador | guardaOriginal | vistos | restantes | fimF
  | sepPrefixo | prefixo
  deriving DecidableEq, Fintype

def acaoPrefixoTrabalho : ModoPrefixoTrabalho → Simbolo → Option Simbolo × ModoPrefixoTrabalho
  | .guarda, _ => (none, .cabeca)
  | .cabeca, .litT => (none, .ticks)
  | .cabeca, .litF => (none, .ticks)
  | .cabeca, .fimC => (none, .separador)
  | .cabeca, _ => (none, .separador)
  | .ticks, .tick => (none, .ticks)
  | .ticks, _ => (none, .guardaOriginal)
  | .separador, _ => (none, .guardaOriginal)
  | .guardaOriginal, _ => (none, .vistos)
  | .vistos, .fimC => (none, .restantes)
  | .vistos, _ => (none, .vistos)
  | .restantes, .fimC => (none, .fimF)
  | .restantes, _ => (none, .restantes)
  | .fimF, _ => (none, .sepPrefixo)
  | .sepPrefixo, _ => (none, .prefixo)
  | .prefixo, x => (some x, .prefixo)

def specPrefixoTrabalho : MapaComEstadoSpec ModoPrefixoTrabalho :=
  ⟨.guarda, acaoPrefixoTrabalho⟩

theorem prefixo_copia (R : List Simbolo) :
    reescreveComEstadoDe specPrefixoTrabalho .prefixo R = R := by
  induction R with
  | nil => rfl
  | cons x R ih =>
      rw [reescreveComEstadoDe]
      exact congrArg (List.cons x) ih

theorem prefixo_vistos (S : List LiteralCruo) (R : List Simbolo) :
    reescreveComEstadoDe specPrefixoTrabalho .vistos (codificaVistos S ++ R) =
      reescreveComEstadoDe specPrefixoTrabalho .restantes R := by
  induction S with
  | nil =>
      simp only [codificaVistos, List.flatMap_nil, List.nil_append, List.singleton_append]
      exact reescreve_um specPrefixoTrabalho .vistos .restantes Simbolo.fimC R rfl
  | cons l S ih =>
      rw [codificaVistos_cons, List.append_assoc, List.cons_append,
        reescreve_pula specPrefixoTrabalho .vistos (codificaLiteral l) _ (fun x hx => by
          rcases simbolos_codificaLiteral l x hx with rfl | rfl | rfl <;> rfl),
        reescreve_um specPrefixoTrabalho .vistos .vistos Simbolo.sep _ rfl]
      exact ih

theorem prefixo_restantes (C : List LiteralCruo) (p : List Bool) :
    reescreveComEstadoDe specPrefixoTrabalho .restantes
      (codificaClausula C ++ ([Simbolo.fimF, Simbolo.sep] ++ codificaBits p)) = codificaBits p := by
  simp only [codificaClausula, List.append_assoc, List.cons_append, List.nil_append]
  rw [reescreve_pula specPrefixoTrabalho .restantes (C.flatMap codificaLiteral) _
      (fun x hx => by
        have h := simbolos_corpoClausula C x hx
        cases x <;> first | rfl | exact absurd rfl h),
    reescreve_um specPrefixoTrabalho .restantes .fimF Simbolo.fimC _ rfl,
    reescreve_um specPrefixoTrabalho .fimF .sepPrefixo Simbolo.fimF _ rfl,
    reescreve_um specPrefixoTrabalho .sepPrefixo .prefixo Simbolo.sep _ rfl,
    prefixo_copia]

theorem prefixo_depois_cabeca (S C : List LiteralCruo) (p : List Bool) (inativa : Bool) :
    reescreveComEstadoDe specPrefixoTrabalho .guardaOriginal
      (Fronteira418.bitParaSimbolo inativa :: (codificaVistos S ++
        (codificaClausula C ++ ([Simbolo.fimF, Simbolo.sep] ++ codificaBits p)))) = codificaBits p := by
  rw [reescreve_um specPrefixoTrabalho .guardaOriginal .vistos _ _ rfl,
    prefixo_vistos, prefixo_restantes]

theorem prefixo_literal (i : ℕ) (b : Bool) (R : List Simbolo) :
    reescreveComEstadoDe specPrefixoTrabalho .cabeca
      (codificaLiteral (i, b) ++ Simbolo.sep :: R) =
        reescreveComEstadoDe specPrefixoTrabalho .guardaOriginal R := by
  cases b with
  | false =>
      change reescreveComEstadoDe specPrefixoTrabalho .cabeca
        (Simbolo.litF :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
      rw [reescreve_um specPrefixoTrabalho .cabeca .ticks Simbolo.litF _ rfl,
        reescreve_pula specPrefixoTrabalho .ticks (List.replicate i Simbolo.tick) _
          (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
        reescreve_um specPrefixoTrabalho .ticks .guardaOriginal Simbolo.sep R rfl]
  | true =>
      change reescreveComEstadoDe specPrefixoTrabalho .cabeca
        (Simbolo.litT :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
      rw [reescreve_um specPrefixoTrabalho .cabeca .ticks Simbolo.litT _ rfl,
        reescreve_pula specPrefixoTrabalho .ticks (List.replicate i Simbolo.tick) _
          (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
        reescreve_um specPrefixoTrabalho .ticks .guardaOriginal Simbolo.sep R rfl]

theorem prefixoTrabalho_correto (s : EstadoResumo) :
    reescreveComEstado specPrefixoTrabalho (codificaTrabalho s) = codificaBits s.prefixo := by
  obtain ⟨S, C, p, inativa⟩ := s
  simp only [codificaTrabalho, List.append_assoc, List.cons_append]
  show reescreveComEstadoDe specPrefixoTrabalho .guarda _ = _
  rw [reescreve_um specPrefixoTrabalho .guarda .cabeca _ _ rfl]
  cases C with
  | nil =>
      simp only [List.head?_nil, codificaCabeca, List.cons_append, List.nil_append]
      rw [reescreve_um specPrefixoTrabalho .cabeca .separador Simbolo.fimC _ rfl,
        reescreve_um specPrefixoTrabalho .separador .guardaOriginal Simbolo.sep _ rfl]
      simp only [codificaEstado, List.append_assoc, List.cons_append, List.nil_append]
      exact prefixo_depois_cabeca S [] p inativa
  | cons l C =>
      obtain ⟨i, b⟩ := l
      simp only [List.head?_cons, codificaCabeca, List.nil_append]
      rw [prefixo_literal]
      simp only [codificaEstado, List.append_assoc, List.cons_append, List.nil_append]
      exact prefixo_depois_cabeca S ((i, b) :: C) p inativa

noncomputable def maquinaDoPrefixoTrabalho :
    TM2ComputableInPolyTime codificaTrabalho id (fun s => codificaBits s.prefixo) :=
  trocaSaida (naEntrada codificaTrabalho (mapa specPrefixoTrabalho)) prefixoTrabalho_correto

noncomputable def maquinaDoSufixoPrefixo :
    TM2ComputableInPolyTime codificaTrabalho id
      (fun s => [Simbolo.fimC, Simbolo.fimF, Simbolo.sep] ++ codificaBits s.prefixo) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoPrefixoTrabalho (prefixo [Simbolo.fimC, Simbolo.fimF, Simbolo.sep]))
  exact trocaSaida C (fun _ => rfl)

/-- A fórmula de um literal, usada pela verificadora para detectar satisfação lida. -/
def consultaSatisfaz (s : EstadoResumo) : FormulaCrua × List Bool :=
  ([[literalDoTrabalho none s]], s.prefixo)

/-- Dois sinais da mesma variável detectam exatamente se ela é lida pelo prefixo. -/
def consultaLida (s : EstadoResumo) : FormulaCrua × List Bool :=
  ([[literalDoTrabalho (some true) s, literalDoTrabalho (some false) s]], s.prefixo)

noncomputable def maquinaDaConsultaSatisfaz :
    TM2ComputableInPolyTime codificaTrabalho codificaEntrada consultaSatisfaz := by
  let J := junta (maquinaDoLiteral none) maquinaDoSufixoPrefixo
  exact trocaSaida J (fun s => by
    simp [consultaSatisfaz, codificaEntrada, codificaFormula, codificaClausula,
      List.append_assoc])

noncomputable def maquinaDaConsultaLida :
    TM2ComputableInPolyTime codificaTrabalho codificaEntrada consultaLida := by
  let J := junta (maquinaDoLiteral (some true))
    (junta (maquinaDoLiteral (some false)) maquinaDoSufixoPrefixo)
  exact trocaSaida J (fun s => by
    simp [consultaLida, codificaEntrada, codificaFormula, codificaClausula,
      List.append_assoc])

theorem verifica_literalSatisfaz (l : LiteralCruo) (p : List Bool) :
    verificaNaFita [[l]] p = literalSatisfaz l p := by
  obtain ⟨i, b⟩ := l
  by_cases h : i < p.length
  · have hget : p[i]? = some p[i] := List.getElem?_eq_getElem h
    cases b <;> cases hb : p[i] <;>
      simp [verificaNaFita, literalSatisfaz, literalLido, h, hb]
  · have hget : p[i]? = none := List.getElem?_eq_none_iff.mpr (by omega)
    simp [verificaNaFita, literalSatisfaz, literalLido, h]

theorem verifica_literalLido (i : ℕ) (b : Bool) (p : List Bool) :
    verificaNaFita [[(i, true), (i, false)]] p = literalLido (i, b) p := by
  by_cases h : i < p.length
  · have hget : p[i]? = some p[i] := List.getElem?_eq_getElem h
    cases b <;> cases hb : p[i] <;>
      simp [verificaNaFita, literalLido, h, hb]
  · have hget : p[i]? = none := List.getElem?_eq_none_iff.mpr (by omega)
    simp [verificaNaFita, literalLido, h]

theorem consultaSatisfaz_correta (s : EstadoResumo) :
    verificaNaFita (consultaSatisfaz s).1 s.prefixo =
      literalSatisfaz (literalDoTrabalho none s) s.prefixo := by
  exact verifica_literalSatisfaz _ _

theorem consultaLida_correta (s : EstadoResumo) :
    verificaNaFita (consultaLida s).1 s.prefixo =
      literalLido (literalDoTrabalho none s) s.prefixo := by
  obtain ⟨S, C, p, inativa⟩ := s
  cases C with
  | nil => exact verifica_literalLido 0 false p
  | cons l C =>
      obtain ⟨i, b⟩ := l
      exact verifica_literalLido i b p

noncomputable def maquinaDoFlagSatisfaz :
    TM2ComputableInPolyTime codificaTrabalho id
      (fun s => [Fronteira418.bitParaSimbolo
        (literalSatisfaz (literalDoTrabalho none s) s.prefixo)]) := by
  let V := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDaConsultaSatisfaz verificadoraEmLista)
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch V
    (listMap_computableInPolyTime Fronteira418.bitParaSimbolo))
  exact trocaSaida B (fun s => by
    simp only [Function.comp_def]
    change [Fronteira418.bitParaSimbolo (verificaNaFita (consultaSatisfaz s).1 s.prefixo)] = _
    rw [consultaSatisfaz_correta]
    rfl)

noncomputable def maquinaDoFlagLida :
    TM2ComputableInPolyTime codificaTrabalho id
      (fun s => [Fronteira418.bitParaSimbolo
        (literalLido (literalDoTrabalho none s) s.prefixo)]) := by
  let V := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDaConsultaLida verificadoraEmLista)
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch V
    (listMap_computableInPolyTime Fronteira418.bitParaSimbolo))
  exact trocaSaida B (fun s => by
    simp only [Function.comp_def]
    change [Fronteira418.bitParaSimbolo (verificaNaFita (consultaLida s).1 s.prefixo)] = _
    rw [consultaLida_correta]
    rfl)

/-! ## Busca de duplicados e complementares -/

abbrev SimboloBusca := TGLExt.TM2ProcuraCodigos.Simbolo Bool

def codigoBusca (l : LiteralCruo) : List Bool := l.2 :: List.replicate l.1 false

def buscaParaFita : SimboloBusca → Simbolo
  | .dado false => .zero
  | .dado true => .um
  | .fimRegistro => .fimC
  | .separador => .sep

def fitaParaBusca : Simbolo → SimboloBusca
  | .zero => .dado false
  | .um => .dado true
  | .fimC => .fimRegistro
  | .sep => .separador
  | _ => .dado false

theorem fitaParaBusca_buscaParaFita (x : SimboloBusca) :
    fitaParaBusca (buscaParaFita x) = x := by
  cases x with
  | dado b => cases b <;> rfl
  | fimRegistro => rfl
  | separador => rfl

def inverteSinal (inverte : Bool) (b : Bool) : Bool := if inverte then !b else b

def consultaDoTrabalho (inverte : Bool) (s : EstadoResumo) : LiteralCruo :=
  let l := literalDoTrabalho none s
  (l.1, inverteSinal inverte l.2)

def consultaQueryFita (inverte : Bool) (s : EstadoResumo) : List Simbolo :=
  List.replicate (consultaDoTrabalho inverte s).1 Simbolo.zero ++
    [Fronteira418.bitParaSimbolo (consultaDoTrabalho inverte s).2]

def tabelaVistos (S : List LiteralCruo) : List Simbolo :=
  S.flatMap fun l => [Fronteira418.bitParaSimbolo l.2] ++
    List.replicate l.1 Simbolo.zero ++ [Simbolo.fimC]

def consultaBuscaFita (inverte : Bool) (s : EstadoResumo) : List Simbolo :=
  consultaQueryFita inverte s ++ [Simbolo.fimC, Simbolo.sep] ++ tabelaVistos s.vistos

theorem codigoBusca_inj : Function.Injective codigoBusca := by
  rintro ⟨i, b⟩ ⟨j, c⟩ h
  have hb : b = c := (List.cons.inj h).1
  have ht : List.replicate i false = List.replicate j false := (List.cons.inj h).2
  have hi := congrArg List.length ht
  simp only [List.length_replicate] at hi
  subst i
  subst b
  rfl

theorem primeiroIndice_busca_isSome (S : List LiteralCruo) (l : LiteralCruo) :
    (TGLExt.TM2ProcuraCodigos.primeiroIndice (codigoBusca l)
      (S.map codigoBusca)).isSome = decide (l ∈ S) := by
  induction S with
  | nil => rfl
  | cons m S ih =>
      by_cases h : m = l
      · subst m
        simp [TGLExt.TM2ProcuraCodigos.primeiroIndice]
      · have hne : codigoBusca m ≠ codigoBusca l := fun he => h (codigoBusca_inj he)
        have h' : l ≠ m := Ne.symm h
        simp [TGLExt.TM2ProcuraCodigos.primeiroIndice, hne, h', ih]

inductive ModoConsulta where
  | guarda | inicio | ticks (b : Bool) | separador (b : Bool) | ignora
  deriving DecidableEq, Fintype

def acaoConsulta (inverte : Bool) : ModoConsulta → Simbolo → Option Simbolo × ModoConsulta
  | .guarda, _ => (none, .inicio)
  | .inicio, .litT => (none, .ticks (inverteSinal inverte true))
  | .inicio, .litF => (none, .ticks (inverteSinal inverte false))
  | .inicio, .fimC => (none, .separador (inverteSinal inverte false))
  | .inicio, _ => (none, .ignora)
  | .ticks b, .tick => (some .zero, .ticks b)
  | .ticks b, .sep => (some (Fronteira418.bitParaSimbolo b), .ignora)
  | .ticks _, _ => (none, .ignora)
  | .separador b, _ => (some (Fronteira418.bitParaSimbolo b), .ignora)
  | .ignora, _ => (none, .ignora)

def specConsulta (inverte : Bool) : MapaComEstadoSpec ModoConsulta :=
  ⟨.guarda, acaoConsulta inverte⟩

theorem consulta_ticks (inverte : Bool) (i : ℕ) (b : Bool) (R : List Simbolo) :
    reescreveComEstadoDe (specConsulta inverte) (.ticks b)
      (List.replicate i Simbolo.tick ++ Simbolo.sep :: R) =
        List.replicate i Simbolo.zero ++ [Fronteira418.bitParaSimbolo b] := by
  induction i with
  | zero =>
      simp only [List.replicate_zero, List.nil_append]
      rw [reescreve_emite (specConsulta inverte) (.ticks b) .ignora Simbolo.sep
          (Fronteira418.bitParaSimbolo b) R rfl,
        ← List.append_nil R, reescreve_pula (specConsulta inverte) .ignora R [] (fun _ _ => rfl)]
      rfl
  | succ i ih =>
      rw [List.replicate_succ, List.cons_append,
        reescreve_emite (specConsulta inverte) (.ticks b) (.ticks b) Simbolo.tick Simbolo.zero _ rfl]
      exact congrArg (List.cons Simbolo.zero) ih

theorem consulta_some (inverte : Bool) (i : ℕ) (b : Bool) (R : List Simbolo) :
    reescreveComEstadoDe (specConsulta inverte) .inicio
      (codificaLiteral (i, b) ++ Simbolo.sep :: R) =
        List.replicate i Simbolo.zero ++
          [Fronteira418.bitParaSimbolo (inverteSinal inverte b)] := by
  cases b with
  | false =>
      change reescreveComEstadoDe (specConsulta inverte) .inicio
        (Simbolo.litF :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
      rw [reescreve_um (specConsulta inverte) .inicio (.ticks (inverteSinal inverte false))
        Simbolo.litF _ rfl, consulta_ticks]
  | true =>
      change reescreveComEstadoDe (specConsulta inverte) .inicio
        (Simbolo.litT :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
      rw [reescreve_um (specConsulta inverte) .inicio (.ticks (inverteSinal inverte true))
        Simbolo.litT _ rfl, consulta_ticks]

theorem consulta_none (inverte : Bool) (R : List Simbolo) :
    reescreveComEstadoDe (specConsulta inverte) .inicio (Simbolo.fimC :: Simbolo.sep :: R) =
      [Fronteira418.bitParaSimbolo (inverteSinal inverte false)] := by
  rw [reescreve_um (specConsulta inverte) .inicio
      (.separador (inverteSinal inverte false)) Simbolo.fimC _ rfl,
    reescreve_emite (specConsulta inverte) (.separador (inverteSinal inverte false))
      .ignora Simbolo.sep (Fronteira418.bitParaSimbolo (inverteSinal inverte false)) R rfl,
    ← List.append_nil R, reescreve_pula (specConsulta inverte) .ignora R [] (fun _ _ => rfl)]
  rfl

theorem consultaQuery_correto (inverte : Bool) (s : EstadoResumo) :
    reescreveComEstado (specConsulta inverte) (codificaTrabalho s) =
      consultaQueryFita inverte s := by
  obtain ⟨S, C, p, inativa⟩ := s
  simp only [codificaTrabalho, List.append_assoc, List.cons_append]
  show reescreveComEstadoDe (specConsulta inverte) .guarda _ = _
  rw [reescreve_um (specConsulta inverte) .guarda .inicio _ _ rfl]
  cases C with
  | nil => exact consulta_none inverte _
  | cons l C =>
      obtain ⟨i, b⟩ := l
      exact consulta_some inverte i b _

noncomputable def maquinaDaConsultaQuery (inverte : Bool) :
    TM2ComputableInPolyTime codificaTrabalho id (consultaQueryFita inverte) :=
  trocaSaida (naEntrada codificaTrabalho (mapa (specConsulta inverte)))
    (consultaQuery_correto inverte)

inductive ModoTabela where
  | guarda | cabeca | ticks | separador | guardaOriginal | vistos | ignora
  deriving DecidableEq, Fintype

def acaoTabela : ModoTabela → Simbolo → Option Simbolo × ModoTabela
  | .guarda, _ => (none, .cabeca)
  | .cabeca, .litT => (none, .ticks)
  | .cabeca, .litF => (none, .ticks)
  | .cabeca, .fimC => (none, .separador)
  | .cabeca, _ => (none, .separador)
  | .ticks, .tick => (none, .ticks)
  | .ticks, _ => (none, .guardaOriginal)
  | .separador, _ => (none, .guardaOriginal)
  | .guardaOriginal, _ => (none, .vistos)
  | .vistos, .litT => (some .um, .vistos)
  | .vistos, .litF => (some .zero, .vistos)
  | .vistos, .tick => (some .zero, .vistos)
  | .vistos, .sep => (some .fimC, .vistos)
  | .vistos, .fimC => (none, .ignora)
  | .vistos, _ => (none, .vistos)
  | .ignora, _ => (none, .ignora)

def specTabela : MapaComEstadoSpec ModoTabela := ⟨.guarda, acaoTabela⟩

theorem tabela_ignora (R : List Simbolo) :
    reescreveComEstadoDe specTabela .ignora R = [] := by
  induction R with
  | nil => rfl
  | cons x R ih =>
      rw [reescreveComEstadoDe]
      exact ih

theorem tabela_ticks (i : ℕ) (R : List Simbolo) :
    reescreveComEstadoDe specTabela .vistos (List.replicate i Simbolo.tick ++ Simbolo.sep :: R) =
      List.replicate i Simbolo.zero ++ Simbolo.fimC :: reescreveComEstadoDe specTabela .vistos R := by
  induction i with
  | zero => rfl
  | succ i ih =>
      rw [List.replicate_succ, List.cons_append,
        reescreve_emite specTabela .vistos .vistos Simbolo.tick Simbolo.zero _ rfl]
      exact congrArg (List.cons Simbolo.zero) ih

theorem tabela_vistos (S : List LiteralCruo) (R : List Simbolo) :
    reescreveComEstadoDe specTabela .vistos (codificaVistos S ++ R) = tabelaVistos S := by
  induction S with
  | nil =>
      simp only [codificaVistos, tabelaVistos, List.flatMap_nil, List.nil_append,
        List.singleton_append]
      rw [reescreve_um specTabela .vistos .ignora Simbolo.fimC R rfl, tabela_ignora]
  | cons l S ih =>
      obtain ⟨i, b⟩ := l
      rw [codificaVistos_cons, List.append_assoc, List.cons_append, codificaLiteral_eq]
      cases b with
      | false =>
          simp only [Bool.false_eq_true, if_false, List.cons_append]
          rw [reescreve_emite specTabela .vistos .vistos Simbolo.litF Simbolo.zero _ rfl,
            tabela_ticks, ih]
          simp [tabelaVistos, List.append_assoc, Fronteira418.bitParaSimbolo]
      | true =>
          simp only [if_true, List.cons_append]
          rw [reescreve_emite specTabela .vistos .vistos Simbolo.litT Simbolo.um _ rfl,
            tabela_ticks, ih]
          simp [tabelaVistos, List.append_assoc, Fronteira418.bitParaSimbolo]

theorem tabela_literal (i : ℕ) (b : Bool) (R : List Simbolo) :
    reescreveComEstadoDe specTabela .cabeca (codificaLiteral (i, b) ++ Simbolo.sep :: R) =
      reescreveComEstadoDe specTabela .guardaOriginal R := by
  cases b with
  | false =>
      change reescreveComEstadoDe specTabela .cabeca
        (Simbolo.litF :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
      rw [reescreve_um specTabela .cabeca .ticks Simbolo.litF _ rfl,
        reescreve_pula specTabela .ticks (List.replicate i Simbolo.tick) _
          (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
        reescreve_um specTabela .ticks .guardaOriginal Simbolo.sep R rfl]
  | true =>
      change reescreveComEstadoDe specTabela .cabeca
        (Simbolo.litT :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
      rw [reescreve_um specTabela .cabeca .ticks Simbolo.litT _ rfl,
        reescreve_pula specTabela .ticks (List.replicate i Simbolo.tick) _
          (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
        reescreve_um specTabela .ticks .guardaOriginal Simbolo.sep R rfl]

theorem tabela_correto (s : EstadoResumo) :
    reescreveComEstado specTabela (codificaTrabalho s) = tabelaVistos s.vistos := by
  obtain ⟨S, C, p, inativa⟩ := s
  simp only [codificaTrabalho, List.append_assoc, List.cons_append]
  show reescreveComEstadoDe specTabela .guarda _ = _
  rw [reescreve_um specTabela .guarda .cabeca _ _ rfl]
  cases C with
  | nil =>
      simp only [List.head?_nil, codificaCabeca, List.cons_append, List.nil_append]
      rw [reescreve_um specTabela .cabeca .separador Simbolo.fimC _ rfl,
        reescreve_um specTabela .separador .guardaOriginal Simbolo.sep _ rfl]
      simp only [codificaEstado, List.append_assoc, List.cons_append, List.nil_append]
      rw [reescreve_um specTabela .guardaOriginal .vistos _ _ rfl]
      exact tabela_vistos S _
  | cons l C =>
      obtain ⟨i, b⟩ := l
      simp only [List.head?_cons, codificaCabeca, List.nil_append]
      rw [tabela_literal]
      simp only [codificaEstado, List.append_assoc, List.cons_append, List.nil_append]
      rw [reescreve_um specTabela .guardaOriginal .vistos _ _ rfl]
      exact tabela_vistos S _

noncomputable def maquinaDaTabela :
    TM2ComputableInPolyTime codificaTrabalho id (fun s => tabelaVistos s.vistos) :=
  trocaSaida (naEntrada codificaTrabalho (mapa specTabela)) tabela_correto

@[simp] theorem fitaParaBusca_bit (b : Bool) :
    fitaParaBusca (Fronteira418.bitParaSimbolo b) = .dado b := by
  cases b <;> rfl

@[simp] theorem fitaParaBusca_zero : fitaParaBusca Simbolo.zero = .dado false := rfl
@[simp] theorem fitaParaBusca_fimC : fitaParaBusca Simbolo.fimC = .fimRegistro := rfl
@[simp] theorem fitaParaBusca_sep : fitaParaBusca Simbolo.sep = .separador := rfl

theorem mapa_consultaQuery (inverte : Bool) (s : EstadoResumo) :
    (consultaQueryFita inverte s).map fitaParaBusca =
      TGLExt.TM2ProcuraCodigos.codigoLinha
        (codigoBusca (consultaDoTrabalho inverte s)).reverse := by
  simp [consultaQueryFita, codigoBusca, TGLExt.TM2ProcuraCodigos.codigoLinha,
    List.map_append, List.map_replicate, fitaParaBusca_bit]

theorem mapa_tabelaVistos (S : List LiteralCruo) :
    (tabelaVistos S).map fitaParaBusca =
      TGLExt.TM2ProcuraCodigos.codigoTabela (S.map codigoBusca) := by
  induction S with
  | nil => rfl
  | cons l S ih =>
      obtain ⟨i, b⟩ := l
      rw [show tabelaVistos ((i, b) :: S) =
          ([Fronteira418.bitParaSimbolo b] ++ List.replicate i Simbolo.zero ++ [Simbolo.fimC]) ++
            tabelaVistos S from rfl,
        show TGLExt.TM2ProcuraCodigos.codigoTabela (((i, b) :: S).map codigoBusca) =
          (TGLExt.TM2ProcuraCodigos.codigoLinha (codigoBusca (i, b)) ++
            [TGLExt.TM2ProcuraCodigos.Simbolo.fimRegistro]) ++
              TGLExt.TM2ProcuraCodigos.codigoTabela (S.map codigoBusca) from rfl]
      simp [TGLExt.TM2ProcuraCodigos.codigoLinha, codigoBusca, List.map_append,
        List.map_replicate, fitaParaBusca_bit, ih, List.append_assoc]

theorem mapa_consultaBusca (inverte : Bool) (s : EstadoResumo) :
    (consultaBuscaFita inverte s).map fitaParaBusca =
      TGLExt.TM2ProcuraCodigos.entradaBusca (codigoBusca (consultaDoTrabalho inverte s))
        (s.vistos.map codigoBusca) := by
  rw [consultaBuscaFita, List.map_append, List.map_append, mapa_consultaQuery,
    mapa_tabelaVistos]
  simp [TGLExt.TM2ProcuraCodigos.entradaBusca, fitaParaBusca]

noncomputable def maquinaDaEntradaBusca (inverte : Bool) :
    TM2ComputableInPolyTime codificaTrabalho
      (fun q : List Bool × List (List Bool) => TGLExt.TM2ProcuraCodigos.entradaBusca q.1 q.2)
      (fun s => (codigoBusca (consultaDoTrabalho inverte s), s.vistos.map codigoBusca)) := by
  let T := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDaTabela (prefixo [Simbolo.fimC, Simbolo.sep]))
  let J := junta (maquinaDaConsultaQuery inverte) T
  let M := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch J
    (listMap_computableInPolyTime fitaParaBusca))
  exact trocaSaida M (fun s => by
    simp only [Function.comp_def, id_eq]
    simpa only [consultaBuscaFita, List.append_assoc] using mapa_consultaBusca inverte s)

theorem consultaDoTrabalho_false (s : EstadoResumo) :
    consultaDoTrabalho false s = literalDoTrabalho none s := by
  rfl

theorem consultaDoTrabalho_true (s : EstadoResumo) :
    consultaDoTrabalho true s = complementar (literalDoTrabalho none s) := by
  obtain ⟨S, C, p, inativa⟩ := s
  cases C <;> simp [consultaDoTrabalho, literalDoTrabalho, complementar, inverteSinal]

noncomputable def maquinaDaBusca (inverte : Bool) :
    TM2ComputableInPolyTime codificaTrabalho id
      (fun s => [Fronteira418.bitParaSimbolo
        (decide (consultaDoTrabalho inverte s ∈ s.vistos))]) := by
  let A := maquinaDaEntradaBusca inverte
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch A
    (TGLExt.TM2ProcuraCodigos.primeiroIndice_computaEmTempoPolinomial Bool))
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch B
    primeiroBit_computaEmTempoPolinomial)
  let C' : TM2ComputableInPolyTime codificaTrabalho id
      (fun s => [(TGLExt.TM2ProcuraCodigos.primeiroIndice
        (codigoBusca (consultaDoTrabalho inverte s)) (s.vistos.map codigoBusca)).isSome]) :=
    trocaSaida C (fun _ => rfl)
  let D := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch C'
    (listMap_computableInPolyTime Fronteira418.bitParaSimbolo))
  exact trocaSaida D (fun s => by
    simp only [Function.comp_def]
    change [Fronteira418.bitParaSimbolo
      (TGLExt.TM2ProcuraCodigos.primeiroIndice (codigoBusca (consultaDoTrabalho inverte s))
        (s.vistos.map codigoBusca)).isSome] = _
    rw [primeiroIndice_busca_isSome]
    rfl)

/-! ## A atualização da rodada -/

def cabecaNaoVazia : Option LiteralCruo → Bool
  | none => false
  | some _ => true

def novaGuarda (lida satisfaz _ complementarVisto antiga : Bool) : Bool :=
  antiga || satisfaz || ((!lida) && complementarVisto)

def acrescimoVisto (adiciona : Bool) (l : LiteralCruo) : List Simbolo :=
  if adiciona then codificaLiteral l ++ [Simbolo.sep] else []

inductive ModoAtualiza where
  | inicio
  | lida (vazia : Bool)
  | satisfaz (vazia lida : Bool)
  | duplicado (vazia lida satisfaz : Bool)
  | complementar (vazia lida satisfaz duplicado : Bool)
  | guarda (vazia lida satisfaz duplicado complementar : Bool)
  | cabeca (vazia lida satisfaz duplicado complementar : Bool)
  | ticks (adiciona : Bool)
  | separador (adiciona : Bool)
  | originalGuarda | vistos | restantesInicio | restantesTicks | resto
  | vazioSeparador | vazioGuarda | vazio
  deriving DecidableEq, Fintype

def acaoAtualiza : ModoAtualiza → Simbolo → Option Simbolo × ModoAtualiza
  | .inicio, x => (none, .lida (x == Simbolo.um))
  | .lida vz, x => (none, .satisfaz vz (x == Simbolo.um))
  | .satisfaz vz a, x => (none, .duplicado vz a (x == Simbolo.um))
  | .duplicado vz a b, x => (none, .complementar vz a b (x == Simbolo.um))
  | .complementar vz a b c, x => (none, .guarda vz a b c (x == Simbolo.um))
  | .guarda vz a b c d, x =>
      (some (if vz then Fronteira418.bitParaSimbolo (novaGuarda a b c d (x == Simbolo.um))
        else x), .cabeca vz a b c d)
  | .cabeca _ a _ c d, .litT =>
      (if adicionaVisto a c d then some Simbolo.litT else none, .ticks (adicionaVisto a c d))
  | .cabeca _ a _ c d, .litF =>
      (if adicionaVisto a c d then some Simbolo.litF else none, .ticks (adicionaVisto a c d))
  | .cabeca _ _ _ _ _, .fimC => (none, .vazioSeparador)
  | .cabeca _ a _ c d, _ => (none, .ticks (adicionaVisto a c d))
  | .ticks adiciona, .tick => (if adiciona then some Simbolo.tick else none, .ticks adiciona)
  | .ticks adiciona, .sep => (if adiciona then some Simbolo.sep else none, .originalGuarda)
  | .ticks adiciona, _ => (none, .separador adiciona)
  | .separador adiciona, _ => (if adiciona then some Simbolo.sep else none, .originalGuarda)
  | .originalGuarda, _ => (none, .vistos)
  | .vistos, .fimC => (some .fimC, .restantesInicio)
  | .vistos, x => (some x, .vistos)
  | .restantesInicio, .litT => (none, .restantesTicks)
  | .restantesInicio, .litF => (none, .restantesTicks)
  | .restantesInicio, x => (some x, .resto)
  | .restantesTicks, .tick => (none, .restantesTicks)
  | .restantesTicks, x => (some x, .resto)
  | .resto, x => (some x, .resto)
  | .vazioSeparador, _ => (none, .vazioGuarda)
  | .vazioGuarda, _ => (none, .vazio)
  | .vazio, x => (some x, .vazio)

def specAtualiza : MapaComEstadoSpec ModoAtualiza := ⟨.inicio, acaoAtualiza⟩

theorem atualiza_cabecalho (vz a b c d : Bool) (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza .inicio
      ([Fronteira418.bitParaSimbolo vz, Fronteira418.bitParaSimbolo a,
        Fronteira418.bitParaSimbolo b, Fronteira418.bitParaSimbolo c,
        Fronteira418.bitParaSimbolo d] ++ R) =
      reescreveComEstadoDe specAtualiza (.guarda vz a b c d) R := by
  cases vz <;> cases a <;> cases b <;> cases c <;> cases d <;> rfl

theorem atualiza_cabecalho_cons (vz a b c d : Bool) (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza .inicio
      (Fronteira418.bitParaSimbolo vz :: Fronteira418.bitParaSimbolo a ::
        Fronteira418.bitParaSimbolo b :: Fronteira418.bitParaSimbolo c ::
          Fronteira418.bitParaSimbolo d :: R) =
      reescreveComEstadoDe specAtualiza (.guarda vz a b c d) R := by
  cases vz <;> cases a <;> cases b <;> cases c <;> cases d <;> rfl

theorem atualiza_guarda (vz a b c d antiga : Bool) (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza (.guarda vz a b c d)
      (Fronteira418.bitParaSimbolo antiga :: R) =
      (if vz then Fronteira418.bitParaSimbolo (novaGuarda a b c d antiga)
        else Fronteira418.bitParaSimbolo antiga) ::
        reescreveComEstadoDe specAtualiza (.cabeca vz a b c d) R := by
  cases vz <;> cases antiga <;> rfl

theorem atualiza_resto (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza .resto R = R := by
  induction R with
  | nil => rfl
  | cons x R ih =>
      rw [reescreveComEstadoDe]
      exact congrArg (List.cons x) ih

theorem atualiza_vazio (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza .vazio R = R := by
  induction R with
  | nil => rfl
  | cons x R ih =>
      rw [reescreveComEstadoDe]
      exact congrArg (List.cons x) ih

theorem atualiza_ticks (adiciona : Bool) (i : ℕ) (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza (.ticks adiciona)
      (List.replicate i Simbolo.tick ++ Simbolo.sep :: R) =
      (if adiciona then List.replicate i Simbolo.tick ++ [Simbolo.sep] else []) ++
        reescreveComEstadoDe specAtualiza .originalGuarda R := by
  cases adiciona with
  | false =>
      rw [reescreve_pula specAtualiza (.ticks false) (List.replicate i Simbolo.tick) _
        (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
        reescreve_um specAtualiza (.ticks false) .originalGuarda Simbolo.sep R rfl]
      simp
  | true =>
      simp only [if_true]
      rw [reescreve_copia specAtualiza (.ticks true) (List.replicate i Simbolo.tick) _
        (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
        reescreve_emite specAtualiza (.ticks true) .originalGuarda Simbolo.sep Simbolo.sep R rfl]
      simp [List.append_assoc]

theorem atualiza_some (vz a b c d : Bool) (l : LiteralCruo) (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza (.cabeca vz a b c d)
      (codificaLiteral l ++ Simbolo.sep :: R) =
      acrescimoVisto (adicionaVisto a c d) l ++
        reescreveComEstadoDe specAtualiza .originalGuarda R := by
  obtain ⟨i, b⟩ := l
  cases h : adicionaVisto a c d with
  | false =>
      cases b with
      | false =>
          change reescreveComEstadoDe specAtualiza (.cabeca vz a b c d)
            (Simbolo.litF :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
          rw [reescreve_um specAtualiza (.cabeca vz a b c d) (.ticks false) Simbolo.litF _
            (by simp [specAtualiza, acaoAtualiza, h]), atualiza_ticks]
          rfl
      | true =>
          change reescreveComEstadoDe specAtualiza (.cabeca vz a b c d)
            (Simbolo.litT :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
          rw [reescreve_um specAtualiza (.cabeca vz a b c d) (.ticks false) Simbolo.litT _
            (by simp [specAtualiza, acaoAtualiza, h]), atualiza_ticks]
          rfl
  | true =>
      cases b with
      | false =>
          change reescreveComEstadoDe specAtualiza (.cabeca vz a b c d)
            (Simbolo.litF :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
          rw [reescreve_emite specAtualiza (.cabeca vz a b c d) (.ticks true)
            Simbolo.litF Simbolo.litF _ (by simp [specAtualiza, acaoAtualiza, h]), atualiza_ticks]
          rfl
      | true =>
          change reescreveComEstadoDe specAtualiza (.cabeca vz a b c d)
            (Simbolo.litT :: (List.replicate i Simbolo.tick ++ Simbolo.sep :: R)) = _
          rw [reescreve_emite specAtualiza (.cabeca vz a b c d) (.ticks true)
            Simbolo.litT Simbolo.litT _ (by simp [specAtualiza, acaoAtualiza, h]), atualiza_ticks]
          rfl

theorem atualiza_vazio_cabeca (a b c d : Bool) (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza (.cabeca false a b c d)
      (Simbolo.fimC :: Simbolo.sep :: R) = reescreveComEstadoDe specAtualiza .vazioGuarda R := by
  rfl

theorem atualiza_vazio_guarda (antiga : Bool) (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza .vazioGuarda
      (Fronteira418.bitParaSimbolo antiga :: R) = R := by
  rw [reescreveComEstadoDe]
  exact atualiza_vazio R

theorem atualiza_vistos (S : List LiteralCruo) (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza .vistos (codificaVistos S ++ R) =
      codificaVistos S ++ reescreveComEstadoDe specAtualiza .restantesInicio R := by
  induction S with
  | nil =>
      simp only [codificaVistos, List.flatMap_nil, List.nil_append, List.singleton_append]
      rw [reescreve_emite specAtualiza .vistos .restantesInicio Simbolo.fimC Simbolo.fimC R rfl]
  | cons l S ih =>
      rw [codificaVistos_cons, List.append_assoc, List.cons_append,
        reescreve_copia specAtualiza .vistos (codificaLiteral l) _ (fun x hx => by
          rcases simbolos_codificaLiteral l x hx with rfl | rfl | rfl <;> rfl),
        reescreve_emite specAtualiza .vistos .vistos Simbolo.sep Simbolo.sep _ rfl, ih]
      simp [List.append_assoc]

theorem atualiza_restantesTicks_cauda (C : List LiteralCruo) (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza .restantesTicks
      (C.flatMap codificaLiteral ++ ([Simbolo.fimC] ++ R)) =
        C.flatMap codificaLiteral ++ ([Simbolo.fimC] ++ R) := by
  cases C with
  | nil =>
      simp only [List.flatMap_nil, List.nil_append, List.singleton_append]
      rw [reescreve_emite specAtualiza .restantesTicks .resto Simbolo.fimC Simbolo.fimC R rfl,
        atualiza_resto]
  | cons m C =>
      obtain ⟨j, c⟩ := m
      rw [List.flatMap_cons, codificaLiteral_eq j c]
      simp only [List.append_assoc, List.cons_append]
      cases c with
      | false =>
          simp only [Bool.false_eq_true, if_false]
          rw [reescreve_emite specAtualiza .restantesTicks .resto Simbolo.litF Simbolo.litF _ rfl,
            atualiza_resto]
      | true =>
          simp only [if_true]
          rw [reescreve_emite specAtualiza .restantesTicks .resto Simbolo.litT Simbolo.litT _ rfl,
            atualiza_resto]

theorem atualiza_restantes (l : LiteralCruo) (C : List LiteralCruo) (R : List Simbolo) :
    reescreveComEstadoDe specAtualiza .restantesInicio (codificaClausula (l :: C) ++ R) =
      codificaClausula C ++ R := by
  obtain ⟨i, b⟩ := l
  simp only [codificaClausula, List.flatMap_cons, List.append_assoc]
  cases b with
  | false =>
      change reescreveComEstadoDe specAtualiza .restantesInicio
        (Simbolo.litF :: (List.replicate i Simbolo.tick ++
          (C.flatMap codificaLiteral ++ ([Simbolo.fimC] ++ R)))) = _
      rw [reescreve_um specAtualiza .restantesInicio .restantesTicks Simbolo.litF _ rfl,
        reescreve_pula specAtualiza .restantesTicks (List.replicate i Simbolo.tick) _
          (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
        atualiza_restantesTicks_cauda]
  | true =>
      change reescreveComEstadoDe specAtualiza .restantesInicio
        (Simbolo.litT :: (List.replicate i Simbolo.tick ++
          (C.flatMap codificaLiteral ++ ([Simbolo.fimC] ++ R)))) = _
      rw [reescreve_um specAtualiza .restantesInicio .restantesTicks Simbolo.litT _ rfl,
        reescreve_pula specAtualiza .restantesTicks (List.replicate i Simbolo.tick) _
          (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
        atualiza_restantesTicks_cauda]

theorem acrescimoVisto_append (adiciona : Bool) (l : LiteralCruo) (S : List LiteralCruo) :
    acrescimoVisto adiciona l ++ codificaVistos S =
      codificaVistos (if adiciona then l :: S else S) := by
  cases adiciona with
  | false => rfl
  | true => simpa [acrescimoVisto] using (codificaVistos_cons l S).symm

theorem atualiza_originalGuarda (S : List LiteralCruo) (l : LiteralCruo) (C : List LiteralCruo)
    (p : List Bool) (antiga : Bool) :
    reescreveComEstadoDe specAtualiza .originalGuarda
      (Fronteira418.bitParaSimbolo antiga :: (codificaVistos S ++
        (codificaClausula (l :: C) ++ Simbolo.fimF :: Simbolo.sep :: codificaBits p))) =
      codificaVistos S ++ (codificaClausula C ++
        Simbolo.fimF :: Simbolo.sep :: codificaBits p) := by
  rw [reescreve_um specAtualiza .originalGuarda .vistos _ _ rfl,
    atualiza_vistos, atualiza_restantes]

/-- A entrada completa do adaptador: não-vazio, lida, satisfaz, duplicado e complementar. -/
def entradaAtualizacao (s : EstadoResumo) : List Simbolo :=
  [Fronteira418.bitParaSimbolo (cabecaNaoVazia s.restantes.head?),
    Fronteira418.bitParaSimbolo (literalLido (literalDoTrabalho none s) s.prefixo),
    Fronteira418.bitParaSimbolo (literalSatisfaz (literalDoTrabalho none s) s.prefixo),
    Fronteira418.bitParaSimbolo (decide (consultaDoTrabalho false s ∈ s.vistos)),
    Fronteira418.bitParaSimbolo (decide (consultaDoTrabalho true s ∈ s.vistos))] ++
      codificaTrabalho s

theorem atualizacao_correto (s : EstadoResumo) :
    reescreveComEstado specAtualiza (entradaAtualizacao s) = codificaEstado (passo s) := by
  obtain ⟨S, C, p, antiga⟩ := s
  cases C with
  | nil =>
      simp only [entradaAtualizacao, List.head?_nil, cabecaNaoVazia, codificaTrabalho,
        codificaCabeca, List.cons_append, List.nil_append]
      show reescreveComEstadoDe specAtualiza .inicio _ = _
      rw [atualiza_cabecalho_cons, atualiza_guarda]
      rw [atualiza_vazio_cabeca]
      simp only [codificaEstado, List.cons_append]
      rw [atualiza_vazio_guarda]
      simp only [Bool.false_eq_true, if_false]
      rfl
  | cons l C =>
      simp only [entradaAtualizacao, List.head?_cons, cabecaNaoVazia, literalDoTrabalho,
        sinalEscolhido, consultaDoTrabalho_false, consultaDoTrabalho_true, codificaTrabalho,
        codificaCabeca, List.append_assoc, List.cons_append, List.nil_append]
      show reescreveComEstadoDe specAtualiza .inicio _ = _
      rw [atualiza_cabecalho_cons, atualiza_guarda]
      simp only [if_true]
      rw [atualiza_some]
      simp only [codificaEstado, List.append_assoc, List.cons_append, List.nil_append]
      rw [atualiza_originalGuarda, ← List.append_assoc, acrescimoVisto_append]
      rfl

inductive ModoNaoVazio where
  | guarda | inicio | ignora
  deriving DecidableEq, Fintype

def acaoNaoVazio : ModoNaoVazio → Simbolo → Option Simbolo × ModoNaoVazio
  | .guarda, _ => (none, .inicio)
  | .inicio, .litT => (some .um, .ignora)
  | .inicio, .litF => (some .um, .ignora)
  | .inicio, .fimC => (some .zero, .ignora)
  | .inicio, _ => (some .zero, .ignora)
  | .ignora, _ => (none, .ignora)

def specNaoVazio : MapaComEstadoSpec ModoNaoVazio := ⟨.guarda, acaoNaoVazio⟩

theorem naoVazio_ignora (R : List Simbolo) :
    reescreveComEstadoDe specNaoVazio .ignora R = [] := by
  induction R with
  | nil => rfl
  | cons x R ih =>
      rw [reescreveComEstadoDe]
      exact ih

theorem naoVazio_correto (s : EstadoResumo) :
    reescreveComEstado specNaoVazio (codificaTrabalho s) =
      [Fronteira418.bitParaSimbolo (cabecaNaoVazia s.restantes.head?)] := by
  obtain ⟨S, C, p, inativa⟩ := s
  simp only [codificaTrabalho, List.append_assoc, List.cons_append]
  show reescreveComEstadoDe specNaoVazio .guarda _ = _
  rw [reescreve_um specNaoVazio .guarda .inicio _ _ rfl]
  cases C with
  | nil =>
      simp only [List.head?_nil, codificaCabeca, cabecaNaoVazia, List.cons_append,
        List.nil_append]
      rw [reescreve_emite specNaoVazio .inicio .ignora Simbolo.fimC Simbolo.zero _ rfl,
        naoVazio_ignora]
      rfl
  | cons l C =>
      obtain ⟨i, b⟩ := l
      simp only [List.head?_cons, codificaCabeca, cabecaNaoVazia]
      cases b with
      | false =>
          change reescreveComEstadoDe specNaoVazio .inicio
            (Simbolo.litF :: (List.replicate i Simbolo.tick ++ Simbolo.sep ::
              codificaEstado ⟨S, (i, false) :: C, p, inativa⟩)) = _
          rw [reescreve_emite specNaoVazio .inicio .ignora Simbolo.litF Simbolo.um _ rfl,
            ← List.append_nil (List.replicate i Simbolo.tick ++ Simbolo.sep ::
              codificaEstado ⟨S, (i, false) :: C, p, inativa⟩),
            reescreve_pula specNaoVazio .ignora _ [] (fun _ _ => rfl)]
          rfl
      | true =>
          change reescreveComEstadoDe specNaoVazio .inicio
            (Simbolo.litT :: (List.replicate i Simbolo.tick ++ Simbolo.sep ::
              codificaEstado ⟨S, (i, true) :: C, p, inativa⟩)) = _
          rw [reescreve_emite specNaoVazio .inicio .ignora Simbolo.litT Simbolo.um _ rfl,
            ← List.append_nil (List.replicate i Simbolo.tick ++ Simbolo.sep ::
              codificaEstado ⟨S, (i, true) :: C, p, inativa⟩),
            reescreve_pula specNaoVazio .ignora _ [] (fun _ _ => rfl)]
          rfl

noncomputable def maquinaNaoVazio :
    TM2ComputableInPolyTime codificaTrabalho id
      (fun s => [Fronteira418.bitParaSimbolo (cabecaNaoVazia s.restantes.head?)]) :=
  trocaSaida (naEntrada codificaTrabalho (mapa specNaoVazio)) naoVazio_correto

noncomputable def maquinaDaEntradaAtualizacao :
    TM2ComputableInPolyTime codificaTrabalho id entradaAtualizacao := by
  let I := Fronteira418.identidadeComoPalavra codificaTrabalho
  let F := junta maquinaDoFlagLida (junta maquinaDoFlagSatisfaz
    (junta (maquinaDaBusca false) (junta (maquinaDaBusca true) I)))
  let J := junta maquinaNaoVazio F
  exact trocaSaida J (fun s => by simp [entradaAtualizacao])

noncomputable def maquinaDaAtualizacao :
    TM2ComputableInPolyTime codificaTrabalho codificaEstado passo := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDaEntradaAtualizacao (mapa specAtualiza))
  exact trocaSaida C atualizacao_correto

/-- A rodada do estado acima, com a mesma codificação na entrada e saída. -/
def MaquinaDaRodadaResumo : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaEstado codificaEstado passo)

/-- A rodada é a composição da exposição do trabalho com a atualização acima. -/
noncomputable def maquinaDaRodadaResumo : MaquinaDaRodadaResumo := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoTrabalho maquinaDaAtualizacao)
  exact ⟨trocaSaida C (fun _ => rfl)⟩

/-- A obrigação semântica da rodada: depois do relógio genérico, o estado resume a cláusula inicial. -/
def CorretudeDaRodadaResumo : Prop :=
  ∀ (C : List LiteralCruo) (p : List Bool),
    resumoEstado (passo^[(codificaEstado (estadoInicial C p)).length + 1] (estadoInicial C p)) =
      resumoCruo C p

/-- A correção da rodada agora é fechada pela invariância parcial e pelos vistos distintos. -/
theorem corretudeDaRodadaResumo : CorretudeDaRodadaResumo := by
  intro C p
  calc
    resumoEstado (passo^[(codificaEstado (estadoInicial C p)).length + 1] (estadoInicial C p)) =
        resumoParcial (passo^[(codificaEstado (estadoInicial C p)).length + 1]
          (estadoInicial C p)) :=
      (resumoParcial_final _ (iterado_termina C p)
        (vistosDistintos_iterado (estadoInicial C p) (by
          simp [VistosDistintos, estadoInicial]) _)).symm
    _ = resumoParcial (estadoInicial C p) := resumoParcial_iterado _ _
    _ = resumoCruo C p := resumoParcial_inicial C p

/-- A implementação da rodada e sua correção, usadas pela montagem polinomial. -/
structure RodadaResumo where
  maquina : MaquinaDaRodadaResumo
  correta : CorretudeDaRodadaResumo

/-- As duas obrigações estão agora preenchidas. -/
noncomputable def rodadaResumo : RodadaResumo :=
  ⟨maquinaDaRodadaResumo, corretudeDaRodadaResumo⟩

/-- Com a rodada e sua correção, o inicializador, o laço polinomial e o finalizador fecham o resumo. -/
theorem resumo_com_rodada (R : RodadaResumo) :
    Nonempty (TM2ComputableInPolyTime entradaResumo saidaResumo
      (fun q => resumoCruo q.1 q.2)) := by
  obtain ⟨M⟩ := R.maquina
  obtain ⟨L⟩ := TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial
    M Simbolo.sep 1 passo_nao_cresce
  obtain ⟨C₁⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch inicializadorResumo L
  obtain ⟨C₂⟩ := TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ finalizadorResumo
  refine ⟨trocaSaida C₂ (fun q => ?_)⟩
  simp only [Function.comp_def]
  rw [R.correta q.1 q.2]

/-- A TM2 polinomial do resumo cruo, sobre `codificaEntrada ([C], p)` e `codigoResposta`. -/
theorem resumoDaClausulaNaFita :
    Nonempty (TM2ComputableInPolyTime entradaResumo saidaResumo
      (fun q => resumoCruo q.1 q.2)) :=
  resumo_com_rodada rodadaResumo

#print axioms entradaResumo_injetiva
#print axioms resumoCruo_contribuicao
#print axioms resumoDaClausulaNaFita

end TGLExt.Kimi.AResumoDaClausulaNaFita
