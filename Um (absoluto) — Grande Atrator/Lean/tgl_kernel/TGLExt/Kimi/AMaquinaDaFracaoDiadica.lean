import TGLExt.Kimi.AResumoDaClausulaNaFita
import TGLExt.Kimi.ALarguraDoAcumulador
import TGLExt.SubtracaoUnaria
import TGLExt.ARealimentacaoDaRodada
import TGLExt.Fronteira418.SelecaoEntreMaquinas

set_option autoImplicit false

/-!
# A máquina da fração diádica

O numerador é uma dobra de adições de potências de dois sobre os expoentes das cláusulas ativas.
A palavra é little-endian e seu valor é `TGLExt.ODecisorExaustivo.val`.  A largura é fixada no
início como `nomesDaFita f + f.length + 1`; o denominador não reduzido é `false^n ++ [true]`.
Este módulo não constrói o produtor de baixa esperança e não afirma `AFronteira`.
-/

noncomputable section

namespace TGLExt.Kimi.AMaquinaDaFracaoDiadica

open Turing
open TGLExt TGLExt.TraducaoTuring TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.AConferenciaIncremental TGLExt.AOrdemFielNaFita
open TGLExt.Kimi.AFracaoDiadicaDoCusto
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.AResumoDaClausulaNaFita
open TGLExt.Kimi.ALarguraDoAcumulador
open TGLExt.AAdicaoDePotenciaBinaria
open CLRS.Chapter34.Turing.PolyBuilder

/-! ## A dobra pura sobre as cláusulas ativas -/

/-- O expoente da contribuição de uma cláusula, ou ausência de contribuição. -/
def expoenteAtivo (n : ℕ) (C : List LiteralCruo) (p : List Bool) : Option ℕ :=
  match resumoCruo C p with
  | none => none
  | some k => some (n - k)

/-- Os expoentes ativos, na ordem em que as cláusulas cruas ocorrem. -/
def expoentesAtivos (n : ℕ) (f : FormulaCrua) (p : List Bool) : List ℕ :=
  f.filterMap fun C => expoenteAtivo n C p

/-- O numerador em largura fixa obtido pela dobra já verificada. -/
def numeradorPorDobra (f : FormulaCrua) (p : List Bool) : List Bool :=
  acumulaPotencias (nomesDaFita f) (expoentesAtivos (nomesDaFita f) f p)

/-- O denominador binário não reduzido `2^n`, também em little-endian. -/
def denominadorPorDobra (f : FormulaCrua) : List Bool :=
  List.replicate (nomesDaFita f) false ++ [true]

/-- A formação de pares usada pela conversão de uma cláusula crua. -/
def paraLiteralGlobal (f : FormulaCrua) (l : LiteralCruo) : Literal (nomesDaFita f) :=
  ⟨comoNome _ (nomesDaFita_pos f) l.1, l.2⟩

theorem paraClausula_global (f : FormulaCrua) (C : List LiteralCruo) :
    paraClausula f C = C.map (paraLiteralGlobal f) := rfl

theorem paraLiteralGlobal_mem_drop (f : FormulaCrua) (C : List LiteralCruo) (hC : C ∈ f)
    (p : List Bool) (l : LiteralCruo) (hl : l ∈ C) :
    (paraLiteralGlobal f l).var ∈ (List.finRange (nomesDaFita f)).drop p.length ↔
      p.length ≤ l.1 := by
  have hi : l.1 < nomesDaFita f := indice_na_fita f hC hl
  change comoNome _ (nomesDaFita_pos f) l.1 ∈
    (List.finRange (nomesDaFita f)).drop p.length ↔ _
  rw [mem_drop_finRange, comoNome_val (nomesDaFita_pos f) hi]

theorem mem_literaisLivres_global (f : FormulaCrua) (C : List LiteralCruo) (hC : C ∈ f)
    (p : List Bool) (lt : Literal (nomesDaFita f)) :
    lt ∈ literaisLivres (paraClausula f C)
        ((List.finRange (nomesDaFita f)).drop p.length) ↔
      ∃ l ∈ livresCruos C p, paraLiteralGlobal f l = lt := by
  simp only [literaisLivres, List.mem_dedup, List.mem_filter, paraClausula_global,
    List.mem_map, decide_eq_true_eq]
  constructor
  · rintro ⟨⟨l, hl, rfl⟩, hfree⟩
    refine ⟨l, (mem_livresCruos C p l).mpr ⟨hl, ?_⟩, rfl⟩
    exact (paraLiteralGlobal_mem_drop f C hC p l hl).mp hfree
  · rintro ⟨l, hl, rfl⟩
    have hlC := (mem_livresCruos C p l).mp hl
    exact ⟨⟨l, hlC.1, rfl⟩, (paraLiteralGlobal_mem_drop f C hC p l hlC.1).mpr hlC.2⟩

theorem paraLiteralGlobal_var_val (f : FormulaCrua) (C : List LiteralCruo) (hC : C ∈ f)
    (l : LiteralCruo) (hl : l ∈ C) : (paraLiteralGlobal f l).var.val = l.1 := by
  exact comoNome_val (nomesDaFita_pos f) (indice_na_fita f hC hl)

theorem atribuicao_paraLiteralGlobal (f : FormulaCrua) (C : List LiteralCruo) (hC : C ∈ f)
    (p : List Bool) (l : LiteralCruo) (hl : l ∈ C) :
    atribuicaoDosBits p (paraLiteralGlobal f l).var = p[l.1]?.getD false := by
  simp only [atribuicaoDosBits, paraLiteralGlobal]
  rw [comoNome_val (nomesDaFita_pos f) (indice_na_fita f hC hl)]

theorem literalSatisfaz_paraGlobal (f : FormulaCrua) (C : List LiteralCruo) (hC : C ∈ f)
    (p : List Bool) (l : LiteralCruo) (hl : l ∈ C) :
    literalSatisfaz l p = (literalLido l p &&
      (paraLiteralGlobal f l).vale (atribuicaoDosBits p)) := by
  by_cases h : l.1 < p.length
  · have hget : p[l.1]? = some p[l.1] := List.getElem?_eq_getElem h
    simp only [literalSatisfaz, literalLido, h, decide_true, Bool.true_and]
    rw [Literal.vale, atribuicao_paraLiteralGlobal f C hC p l hl, hget]
    change decide (some p[l.1] = some l.2) = (p[l.1] == l.2)
    cases l.2 <;> cases p[l.1] <;> rfl
  · simp [literalSatisfaz, literalLido, h]

theorem letraLidaSatisfazCrua_eq_any_global (f : FormulaCrua) (C : List LiteralCruo)
    (hC : C ∈ f) (p : List Bool) :
    letraLidaSatisfazCrua f C ((List.finRange (nomesDaFita f)).drop p.length)
        (atribuicaoDosBits p) = C.any (fun l => literalSatisfaz l p) := by
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro h
    obtain ⟨lt, hlt, hfree, hvale⟩ := (letraLidaSatisfaz_eq_true _ _ _).mp h
    rw [paraClausula_global, List.mem_map] at hlt
    obtain ⟨l, hl, rfl⟩ := hlt
    have hread : l.1 < p.length := by
      by_contra hn
      exact hfree ((paraLiteralGlobal_mem_drop f C hC p l hl).mpr (by omega))
    have hs : literalSatisfaz l p = true := by
      rw [literalSatisfaz_paraGlobal f C hC p l hl]
      simp [literalLido, hread, hvale]
    exact List.any_eq_true.mpr ⟨l, hl, hs⟩
  · intro h
    obtain ⟨l, hl, hs⟩ := List.any_eq_true.mp h
    have hs' := hs
    rw [literalSatisfaz_paraGlobal f C hC p l hl, Bool.and_eq_true] at hs'
    have hread : l.1 < p.length := by simpa [literalLido] using hs'.1
    apply (letraLidaSatisfaz_eq_true _ _ _).mpr
    refine ⟨paraLiteralGlobal f l, ?_, ?_, hs'.2⟩
    · rw [paraClausula_global, List.mem_map]
      exact ⟨l, hl, rfl⟩
    · intro hfree
      have hle := (paraLiteralGlobal_mem_drop f C hC p l hl).mp hfree
      exact (Nat.not_lt_of_ge hle) hread

theorem complementoLivreCruo_eq_global (f : FormulaCrua) (C : List LiteralCruo)
    (hC : C ∈ f) (p : List Bool) :
    complementoLivreCruo f C ((List.finRange (nomesDaFita f)).drop p.length) =
      complementarCruo (livresCruos C p) := by
  apply Bool.eq_iff_iff.mpr
  constructor
  · intro h
    obtain ⟨lt, hlt, mt, hmt, hlL, hvar, hpos⟩ := (complementoLivre_eq_true _ _).mp h
    rw [paraClausula_global, List.mem_map] at hlt hmt
    obtain ⟨l, hl, rfl⟩ := hlt
    obtain ⟨m, hm, rfl⟩ := hmt
    have hlel := (paraLiteralGlobal_mem_drop f C hC p l hl).mp hlL
    have hmL : (paraLiteralGlobal f m).var ∈
        (List.finRange (nomesDaFita f)).drop p.length := by
      rw [← hvar]
      exact hlL
    have hlem := (paraLiteralGlobal_mem_drop f C hC p m hm).mp hmL
    have hindex : l.1 = m.1 := by
      have hv := congrArg Fin.val hvar
      rw [paraLiteralGlobal_var_val f C hC l hl,
        paraLiteralGlobal_var_val f C hC m hm] at hv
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
    refine ⟨paraLiteralGlobal f l, ?_, paraLiteralGlobal f m, ?_, ?_, ?_, ?_⟩
    · rw [paraClausula_global, List.mem_map]
      exact ⟨l, hl.1, rfl⟩
    · rw [paraClausula_global, List.mem_map]
      exact ⟨m, hm.1, rfl⟩
    · exact (paraLiteralGlobal_mem_drop f C hC p l hl.1).mpr hl.2
    · apply Fin.ext
      rw [paraLiteralGlobal_var_val f C hC l hl.1,
        paraLiteralGlobal_var_val f C hC m hm.1]
      exact hindex
    · exact hpos

theorem variaveisLivresCruas_length_eq_global (f : FormulaCrua) (C : List LiteralCruo)
    (hC : C ∈ f) (p : List Bool) :
    (variaveisLivresCruas f C ((List.finRange (nomesDaFita f)).drop p.length)).length =
      ((livresCruos C p).map Prod.fst).dedup.length := by
  let F := livresCruos C p
  let V := variaveisLivresCruas f C ((List.finRange (nomesDaFita f)).drop p.length)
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
      obtain ⟨l, hlF, hll⟩ := (mem_literaisLivres_global f C hC p lt).mp hlt
      apply List.mem_dedup.mpr
      apply List.mem_map.mpr
      refine ⟨l, hlF, ?_⟩
      calc
        l.1 = (paraLiteralGlobal f l).var.val :=
          (paraLiteralGlobal_var_val f C hC l (mem_livresCruos C p l |>.mp hlF).1).symm
        _ = lt.var.val := by rw [hll]
        _ = j.val := by rw [hjlt]
        _ = i := hji
    · intro hi
      obtain ⟨l, hlF, hli⟩ := List.mem_map.mp (List.mem_dedup.mp hi)
      apply List.mem_map.mpr
      refine ⟨(paraLiteralGlobal f l).var, ?_, ?_⟩
      · apply List.mem_dedup.mpr
        apply List.mem_map.mpr
        exact ⟨paraLiteralGlobal f l,
          (mem_literaisLivres_global f C hC p _).mpr ⟨l, hlF, rfl⟩, rfl⟩
      · calc
          (paraLiteralGlobal f l).var.val = l.1 :=
            paraLiteralGlobal_var_val f C hC l (mem_livresCruos C p l |>.mp hlF).1
          _ = i := hli
  calc
    V.length = u.length := by simp [u]
    _ = v.length := length_eq_de_mem u v hu hv hmem
    _ = _ := rfl

/-- O resumo local também descreve a normalização com os índices da fórmula inteira. -/
theorem resumoCruo_eq_normalizacao_global (f : FormulaCrua) (C : List LiteralCruo)
    (hC : C ∈ f) (p : List Bool) :
    resumoCruo C p =
      if clausulaAtivaCrua f C ((List.finRange (nomesDaFita f)).drop p.length)
          (atribuicaoDosBits p) = true then
        some (variaveisLivresCruas f C
          ((List.finRange (nomesDaFita f)).drop p.length)).length
      else none := by
  rw [resumoCruo, ← letraLidaSatisfazCrua_eq_any_global f C hC p,
    ← complementoLivreCruo_eq_global f C hC p, ← variaveisLivresCruas_length_eq_global f C hC p]
  simp only [clausulaAtivaCrua, letraLidaSatisfazCrua, complementoLivreCruo,
    variaveisLivresCruas]
  unfold clausulaAtiva
  by_cases hr : letraLidaSatisfaz (paraClausula f C)
      ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p) = true
  · simp [hr]
  · have hr' : letraLidaSatisfaz (paraClausula f C)
        ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p) = false :=
      Bool.eq_false_of_not_eq_true hr
    by_cases hc : complementoLivre (paraClausula f C)
        ((List.finRange (nomesDaFita f)).drop p.length) = true
    · simp [hr, hc]
    · have hc' : complementoLivre (paraClausula f C)
          ((List.finRange (nomesDaFita f)).drop p.length) = false :=
        Bool.eq_false_of_not_eq_true hc
      simp [hr', hc']

/-- A contribuição global é determinada pelo mesmo resumo calculado pela máquina de cláusula. -/
theorem contribuicaoDaClausulaCrua_eq_resumo (f : FormulaCrua) (C : List LiteralCruo)
    (hC : C ∈ f) (p : List Bool) :
    contribuicaoDaClausulaCrua f C ((List.finRange (nomesDaFita f)).drop p.length)
        (atribuicaoDosBits p) =
      match resumoCruo C p with
      | none => 0
      | some k => 2 ^ (nomesDaFita f - k) := by
  rw [resumoCruo_eq_normalizacao_global f C hC p]
  simp only [contribuicaoDaClausulaCrua, contribuicaoDaClausula, clausulaAtivaCrua,
    variaveisLivresCruas]
  by_cases ha : clausulaAtiva (paraClausula f C)
      ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p) = true
  · simp [ha]
  · simp [ha]

theorem expoentesAtivos_le (f : FormulaCrua) (p : List Bool) :
    ∀ e ∈ expoentesAtivos (nomesDaFita f) f p, e ≤ nomesDaFita f := by
  intro e he
  simp only [expoentesAtivos, List.mem_filterMap] at he
  obtain ⟨C, hC, hexponent⟩ := he
  unfold expoenteAtivo at hexponent
  cases hr : resumoCruo C p with
  | none => simp [hr] at hexponent
  | some k =>
      simp only [hr, Option.some.injEq] at hexponent
      subst e
      apply Nat.sub_le

theorem soma_filterMap_expoenteAtivo (n : ℕ) (f : FormulaCrua) (p : List Bool) :
    (f.map fun C => match resumoCruo C p with
      | none => 0
      | some k => 2 ^ (n - k)).sum =
        ((expoentesAtivos n f p).map fun e => 2 ^ e).sum := by
  induction f with
  | nil => rfl
  | cons C f ih =>
      cases hr : resumoCruo C p <;>
        simp [expoentesAtivos, expoenteAtivo, hr, ih]

/-- A soma das potências dos expoentes ativos é exatamente o numerador `A`. -/
theorem soma_expoentesAtivos (f : FormulaCrua) (p : List Bool) :
    ((expoentesAtivos (nomesDaFita f) f p).map fun e => 2 ^ e).sum = A f p := by
  symm
  calc
    A f p = (f.map fun C => match resumoCruo C p with
        | none => 0
        | some k => 2 ^ (nomesDaFita f - k)).sum := by
      apply congrArg List.sum
      apply List.map_congr_left
      intro C hC
      exact contribuicaoDaClausulaCrua_eq_resumo f C hC p
    _ = ((expoentesAtivos (nomesDaFita f) f p).map fun e => 2 ^ e).sum :=
      soma_filterMap_expoenteAtivo _ _ _

/-- Correção e largura exatas da dobra pura sobre a lista filtrada de ativos. -/
theorem numeradorPorDobra_correto (f : FormulaCrua) (p : List Bool) :
    (numeradorPorDobra f p).length =
        nomesDaFita f + (expoentesAtivos (nomesDaFita f) f p).length + 1 ∧
      ODecisorExaustivo.val (numeradorPorDobra f p) = A f p := by
  refine ⟨acumulaPotencias_largura _ _, ?_⟩
  rw [numeradorPorDobra, (acumulaPotencias_correto _ _ (expoentesAtivos_le f p)).1,
    soma_expoentesAtivos]

/-! ## A dobra de largura fixa, incluindo as cláusulas inativas -/

/-- Uma cláusula inativa contribui zero; um expoente ativo contribui sua potência. -/
def contribuicaoDeOpcao : Option ℕ → ℕ
  | none => 0
  | some e => 2 ^ e

def somaOpcoes (opcoes : List (Option ℕ)) : ℕ :=
  (opcoes.map contribuicaoDeOpcao).sum

/-- Dobra sem subtipos, conveniente para a fita; a largura da palavra nunca muda. -/
def acumulaOpcoes : List (Option ℕ) → List Bool → List Bool
  | [], w => w
  | none :: restantes, w => acumulaOpcoes restantes w
  | some e :: restantes, w => acumulaOpcoes restantes (adicionaPotenciaBinaria e w)

theorem acumulaOpcoes_length (opcoes : List (Option ℕ)) (w : List Bool) :
    (acumulaOpcoes opcoes w).length = w.length := by
  induction opcoes generalizing w with
  | nil => rfl
  | cons o opcoes ih =>
      cases o with
      | none => exact ih w
      | some e =>
          rw [acumulaOpcoes, ih, adicionaPotenciaBinaria_length]

/-- Invariante com folga: todas as posições, inclusive `none`, entram na cota de largura. -/
theorem acumulaOpcoes_correto (n r : ℕ) (opcoes : List (Option ℕ)) (w : List Bool)
    (hlargura : n + r + opcoes.length + 1 ≤ w.length)
    (hcota : ODecisorExaustivo.val w ≤ r * 2 ^ n)
    (hexpoentes : ∀ e, some e ∈ opcoes → e ≤ n) :
    ODecisorExaustivo.val (acumulaOpcoes opcoes w) =
        ODecisorExaustivo.val w + somaOpcoes opcoes ∧
      ODecisorExaustivo.val (acumulaOpcoes opcoes w) ≤ (r + opcoes.length) * 2 ^ n := by
  induction opcoes generalizing r w with
  | nil =>
      refine ⟨?_, ?_⟩
      · simp [acumulaOpcoes, somaOpcoes]
      · simpa [acumulaOpcoes] using hcota
  | cons o opcoes ih =>
      have hrestantes : ∀ e, some e ∈ opcoes → e ≤ n := by
        intro e he
        exact hexpoentes e (by simp [he])
      cases o with
      | none =>
          have hnova_cota : ODecisorExaustivo.val w ≤ (r + 1) * 2 ^ n := by
            exact hcota.trans (Nat.mul_le_mul_right _ (by omega))
          have hproxima_largura : n + (r + 1) + opcoes.length + 1 ≤ w.length := by
            simp only [List.length_cons] at hlargura
            omega
          have hih := ih (r + 1) w hproxima_largura hnova_cota hrestantes
          simp only [acumulaOpcoes, somaOpcoes, List.map_cons, List.sum_cons,
            contribuicaoDeOpcao, Nat.zero_add]
          refine ⟨hih.1, ?_⟩
          simpa only [List.length_cons, show r + 1 + opcoes.length =
            r + (opcoes.length + 1) by omega] using hih.2
      | some e =>
          have he : e ≤ n := hexpoentes e (by simp)
          have hpotencia : 2 ^ e ≤ 2 ^ n := Nat.pow_le_pow_right (by omega) he
          have hproximo : ODecisorExaustivo.val w + 2 ^ e ≤ (r + 1) * 2 ^ n := by
            calc
              ODecisorExaustivo.val w + 2 ^ e ≤ r * 2 ^ n + 2 ^ n :=
                Nat.add_le_add hcota hpotencia
              _ = (r + 1) * 2 ^ n := by simp [Nat.add_mul]
          have hsem : SemEstouro e w := by
            unfold SemEstouro
            calc
              ODecisorExaustivo.val w + 2 ^ e ≤ (r + 1) * 2 ^ n := hproximo
              _ < 2 ^ (n + (r + 1) + 1) := mul_two_pow_lt (r + 1) n
              _ ≤ 2 ^ w.length := by
                apply Nat.pow_le_pow_right (by omega)
                simp only [List.length_cons] at hlargura
                omega
          have hnovo_valor : ODecisorExaustivo.val (adicionaPotenciaBinaria e w) =
              ODecisorExaustivo.val w + 2 ^ e := val_adicionaPotenciaBinaria e w hsem
          have hnova_cota : ODecisorExaustivo.val (adicionaPotenciaBinaria e w) ≤
              (r + 1) * 2 ^ n := by
            rw [hnovo_valor]
            exact hproximo
          have hproxima_largura : n + (r + 1) + opcoes.length + 1 ≤
              (adicionaPotenciaBinaria e w).length := by
            rw [adicionaPotenciaBinaria_length]
            simp only [List.length_cons] at hlargura
            omega
          have hih := ih (r + 1) (adicionaPotenciaBinaria e w) hproxima_largura
            hnova_cota hrestantes
          simp only [acumulaOpcoes, somaOpcoes, List.map_cons, List.sum_cons,
            contribuicaoDeOpcao]
          refine ⟨?_, ?_⟩
          · rw [hih.1, hnovo_valor, Nat.add_assoc]
            rfl
          · simpa only [List.length_cons, show r + 1 + opcoes.length =
              r + (opcoes.length + 1) by omega] using hih.2

/-- As opções, sem filtrar, preservam uma posição por cláusula crua. -/
def opcoesAtivas (n : ℕ) (f : FormulaCrua) (p : List Bool) : List (Option ℕ) :=
  f.map fun C => expoenteAtivo n C p

theorem soma_opcoesAtivas (f : FormulaCrua) (p : List Bool) :
    somaOpcoes (opcoesAtivas (nomesDaFita f) f p) = A f p := by
  symm
  calc
    A f p = (f.map fun C => contribuicaoDaClausulaCrua f C
        ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p)).sum := rfl
    _ = (f.map fun C => match resumoCruo C p with
        | none => 0
        | some k => 2 ^ (nomesDaFita f - k)).sum := by
      apply congrArg List.sum
      apply List.map_congr_left
      intro C hC
      exact contribuicaoDaClausulaCrua_eq_resumo f C hC p
    _ = somaOpcoes (opcoesAtivas (nomesDaFita f) f p) := by
      simp only [somaOpcoes, opcoesAtivas, contribuicaoDeOpcao, expoenteAtivo,
        List.map_map, Function.comp_def]
      apply congrArg List.sum
      apply List.map_congr_left
      intro C _
      cases resumoCruo C p <;> rfl

def larguraDaMaquina (f : FormulaCrua) : ℕ := nomesDaFita f + f.length + 1

/-- O numerador com a largura total fixada antes da varredura. -/
def numeradorFixo (f : FormulaCrua) (p : List Bool) : List Bool :=
  acumulaOpcoes (opcoesAtivas (nomesDaFita f) f p)
    (List.replicate (larguraDaMaquina f) false)

theorem numeradorFixo_correto (f : FormulaCrua) (p : List Bool) :
    (numeradorFixo f p).length = larguraDaMaquina f ∧
      ODecisorExaustivo.val (numeradorFixo f p) = A f p := by
  have hexpoentes : ∀ e, some e ∈ opcoesAtivas (nomesDaFita f) f p →
      e ≤ nomesDaFita f := by
    intro e he
    obtain ⟨C, hC, hexponent⟩ := List.mem_map.mp he
    apply expoentesAtivos_le f p e
    exact List.mem_filterMap.mpr ⟨C, hC, hexponent⟩
  have h := acumulaOpcoes_correto (nomesDaFita f) 0
    (opcoesAtivas (nomesDaFita f) f p) (List.replicate (larguraDaMaquina f) false)
    (by simp [larguraDaMaquina, opcoesAtivas])
    (by simp [ODecisorExaustivo.val_rep_false]) hexpoentes
  refine ⟨?_, ?_⟩
  · simp [numeradorFixo, acumulaOpcoes_length]
  · rw [numeradorFixo, h.1, ODecisorExaustivo.val_rep_false, Nat.zero_add,
      soma_opcoesAtivas]

/-! ## O estado da varredura sobre cláusulas cruas -/

structure EstadoFracao where
  n : ℕ
  restantes : FormulaCrua
  prefixo : List Bool
  acumulador : List Bool

/-- A cláusula exposta à rodada; a lista vazia é irrelevante quando não há cláusulas. -/
def clausulaAtual (s : EstadoFracao) : List LiteralCruo := s.restantes.head?.getD []

def resumoDoEstado (s : EstadoFracao) : Option ℕ := resumoCruo (clausulaAtual s) s.prefixo

/-- Nenhuma opção é gerada depois que a fórmula restante ficou vazia. -/
def opcoesDaRodada (s : EstadoFracao) : List (Option ℕ) :=
  match s.restantes with
  | [] => []
  | C :: _ => [expoenteAtivo s.n C s.prefixo]

/-- A rodada consome uma cláusula e realiza sua adição, ou é a identidade no estado terminal. -/
def passoFracao (s : EstadoFracao) : EstadoFracao :=
  { n := s.n
    restantes := s.restantes.tail
    prefixo := s.prefixo
    acumulador := acumulaOpcoes (opcoesDaRodada s) s.acumulador }

/-- `n`, fórmula restante, prefixo e acumulador, todos em campos delimitados. -/
def codificaEstadoFracao (s : EstadoFracao) : List Simbolo :=
  List.replicate s.n Simbolo.tick ++ (Simbolo.sep :: (codificaFormula s.restantes ++
    (Simbolo.sep :: (codificaBits s.prefixo ++ (Simbolo.sep :: codificaBits s.acumulador)))))

def estadoInicialFracao (q : FormulaCrua × List Bool) : EstadoFracao :=
  ⟨nomesDaFita q.1, q.1, q.2, List.replicate (larguraDaMaquina q.1) false⟩

theorem codificaFormula_tail_length (f : FormulaCrua) :
    (codificaFormula f.tail).length ≤ (codificaFormula f).length := by
  cases f with
  | nil => exact le_rfl
  | cons C f =>
      simp only [List.tail_cons, codificaFormula, List.flatMap_cons, List.length_append]
      omega

/-- O acumulador tem largura constante e a remoção da cláusula paga todo o restante da rodada. -/
theorem passoFracao_nao_cresce (s : EstadoFracao) :
    (codificaEstadoFracao (passoFracao s)).length ≤ (codificaEstadoFracao s).length := by
  have hacc := acumulaOpcoes_length (opcoesDaRodada s) s.acumulador
  have htail := codificaFormula_tail_length s.restantes
  simp only [codificaEstadoFracao, passoFracao, codificaBits, List.length_map,
    List.length_append, List.length_cons, List.length_replicate]
  omega

theorem restantes_iteradoFracao (s : EstadoFracao) (t : ℕ) :
    (passoFracao^[t] s).restantes = s.restantes.drop t := by
  induction t generalizing s with
  | zero => rfl
  | succ t ih =>
      rw [Function.iterate_succ_apply, ih]
      obtain ⟨n, R, p, w⟩ := s
      cases R <;> simp [passoFracao, List.drop]

theorem n_iteradoFracao (s : EstadoFracao) (t : ℕ) : (passoFracao^[t] s).n = s.n := by
  induction t generalizing s with
  | zero => rfl
  | succ t ih => rw [Function.iterate_succ_apply, ih]; rfl

theorem prefixo_iteradoFracao (s : EstadoFracao) (t : ℕ) :
    (passoFracao^[t] s).prefixo = s.prefixo := by
  induction t generalizing s with
  | zero => rfl
  | succ t ih => rw [Function.iterate_succ_apply, ih]; rfl

theorem iteradoFracao_vazio (s : EstadoFracao) (hr : s.restantes = []) (t : ℕ) :
    passoFracao^[t] s = s := by
  have hpass : passoFracao s = s := by
    obtain ⟨n, R, p, w⟩ := s
    change R = [] at hr
    subst R
    rfl
  induction t with
  | zero => rfl
  | succ t ih => rw [Function.iterate_succ_apply, hpass]; exact ih

theorem acumulaOpcoes_cons (o : Option ℕ) (opcoes : List (Option ℕ)) (w : List Bool) :
    acumulaOpcoes (o :: opcoes) w = acumulaOpcoes opcoes (acumulaOpcoes [o] w) := by
  cases o <;> rfl

/-- Depois de pelo menos `f.length` rodadas, todas e somente as opções de `f` foram dobradas. -/
theorem acumulador_iteradoFracao (s : EstadoFracao) (f : FormulaCrua)
    (hr : s.restantes = f) (t : ℕ) (ht : f.length ≤ t) :
    (passoFracao^[t] s).acumulador =
      acumulaOpcoes (opcoesAtivas s.n f s.prefixo) s.acumulador := by
  induction f generalizing s t with
  | nil =>
      rw [iteradoFracao_vazio s hr]
      rfl
  | cons C f ih =>
      cases t with
      | zero => simp at ht
      | succ t =>
          rw [Function.iterate_succ_apply]
          have hrpass : (passoFracao s).restantes = f := by
            simp [passoFracao, hr]
          have hih := ih (passoFracao s) hrpass t (by simp at ht; omega)
          simp only [opcoesAtivas, List.map_cons]
          rw [acumulaOpcoes_cons]
          simpa only [passoFracao, hr, List.tail_cons, opcoesDaRodada, opcoesAtivas] using hih

theorem codificaFormula_length_inferior (f : FormulaCrua) :
    f.length ≤ (codificaFormula f).length := by
  induction f with
  | nil => simp [codificaFormula]
  | cons C f ih =>
      simp only [codificaFormula, List.flatMap_cons, List.length_append, List.length_cons,
        List.length_nil] at ih ⊢
      have hC : 1 ≤ (codificaClausula C).length := by simp [codificaClausula]
      omega

theorem estadoInicialFracao_length_inferior (q : FormulaCrua × List Bool) :
    q.1.length ≤ (codificaEstadoFracao (estadoInicialFracao q)).length := by
  have h := codificaFormula_length_inferior q.1
  simp only [codificaEstadoFracao, estadoInicialFracao, List.length_append, List.length_cons,
    List.length_replicate]
  omega

/-- O laço genérico entrega exatamente o numerador fixo no campo do acumulador. -/
theorem acumulador_final (q : FormulaCrua × List Bool) :
    (passoFracao^[(codificaEstadoFracao (estadoInicialFracao q)).length + 1]
      (estadoInicialFracao q)).acumulador = numeradorFixo q.1 q.2 := by
  apply acumulador_iteradoFracao _ q.1 rfl
  have h := estadoInicialFracao_length_inferior q
  omega

theorem restantes_final (q : FormulaCrua × List Bool) :
    (passoFracao^[(codificaEstadoFracao (estadoInicialFracao q)).length + 1]
      (estadoInicialFracao q)).restantes = [] := by
  rw [restantes_iteradoFracao]
  apply List.drop_eq_nil_iff.mpr
  have h := estadoInicialFracao_length_inferior q
  exact h.trans (by omega)

example : numeradorFixo [] [] = [false, false] := by decide
example : ODecisorExaustivo.val (numeradorFixo [[(0, true)]] []) = 4 := by decide
example : ODecisorExaustivo.val (numeradorFixo [[(0, true)]] [true]) = 0 := by decide

/-! ## Extratores de estado finito -/

theorem reescreve_ignora_total {Mode : Type} (spec : MapaComEstadoSpec Mode) (m : Mode)
    (R : List Simbolo) (h : ∀ x, spec.action m x = (none, m)) :
    reescreveComEstadoDe spec m R = [] := by
  induction R with
  | nil => rfl
  | cons x R ih =>
      rw [reescreveComEstadoDe, h]
      exact ih

inductive ModoTicksN where
  | inicio | ignora
  deriving DecidableEq, Fintype

def acaoTicksN : ModoTicksN → Simbolo → Option Simbolo × ModoTicksN
  | .inicio, .tick => (some .tick, .inicio)
  | .inicio, _ => (none, .ignora)
  | .ignora, _ => (none, .ignora)

def specTicksN : MapaComEstadoSpec ModoTicksN := ⟨.inicio, acaoTicksN⟩

theorem ticksN_trecho (n : ℕ) (R : List Simbolo) :
    reescreveComEstadoDe specTicksN .inicio
      (List.replicate n Simbolo.tick ++ (Simbolo.sep :: R)) = List.replicate n Simbolo.tick := by
  rw [reescreve_copia specTicksN .inicio (List.replicate n Simbolo.tick) _
      (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
    reescreve_um specTicksN .inicio .ignora Simbolo.sep R rfl,
    reescreve_ignora_total _ _ _ (fun _ => rfl)]
  simp

theorem ticksN_correto (s : EstadoFracao) :
    reescreveComEstado specTicksN (codificaEstadoFracao s) = List.replicate s.n Simbolo.tick := by
  simpa only [reescreveComEstado, specTicksN, codificaEstadoFracao] using ticksN_trecho s.n
    (codificaFormula s.restantes ++ (Simbolo.sep :: (codificaBits s.prefixo ++
      (Simbolo.sep :: codificaBits s.acumulador))))

noncomputable def maquinaDosTicksN :
    TM2ComputableInPolyTime codificaEstadoFracao id (fun s => List.replicate s.n Simbolo.tick) :=
  trocaSaida (naEntrada codificaEstadoFracao (mapa specTicksN)) ticksN_correto

inductive ModoClausulaAtual where
  | inicio | primeira | ignora
  deriving DecidableEq, Fintype

def acaoClausulaAtual : ModoClausulaAtual → Simbolo → Option Simbolo × ModoClausulaAtual
  | .inicio, .sep => (none, .primeira)
  | .inicio, _ => (none, .inicio)
  | .primeira, .fimC => (some .fimC, .ignora)
  | .primeira, .fimF => (some .fimC, .ignora)
  | .primeira, x => (some x, .primeira)
  | .ignora, _ => (none, .ignora)

def specClausulaAtual : MapaComEstadoSpec ModoClausulaAtual := ⟨.inicio, acaoClausulaAtual⟩

theorem clausulaAtual_literais (C : List LiteralCruo) (R : List Simbolo) :
    reescreveComEstadoDe specClausulaAtual .primeira
      (C.flatMap codificaLiteral ++ Simbolo.fimC :: R) = codificaClausula C := by
  induction C with
  | nil =>
      rw [List.flatMap_nil, List.nil_append,
        reescreve_emite specClausulaAtual .primeira .ignora Simbolo.fimC Simbolo.fimC R rfl,
        reescreve_ignora_total _ _ _ (fun _ => rfl)]
      rfl
  | cons l C ih =>
      rw [List.flatMap_cons, List.append_assoc,
        reescreve_copia specClausulaAtual .primeira (codificaLiteral l) _ (fun x hx => by
          rcases simbolos_codificaLiteral l x hx with rfl | rfl | rfl <;> rfl), ih]
      simp [codificaClausula, List.append_assoc]

theorem clausulaAtual_formula (f : FormulaCrua) (R : List Simbolo) :
    reescreveComEstadoDe specClausulaAtual .primeira (codificaFormula f ++ R) =
      codificaClausula (f.head?.getD []) := by
  cases f with
  | nil =>
      simp only [codificaFormula, List.flatMap_nil, List.nil_append, List.singleton_append,
        List.head?_nil, Option.getD_none, codificaClausula, List.flatMap_nil]
      rw [reescreve_emite specClausulaAtual .primeira .ignora Simbolo.fimF Simbolo.fimC R rfl,
        reescreve_ignora_total _ _ _ (fun _ => rfl)]
  | cons C f =>
      simp only [codificaFormula, List.flatMap_cons, List.append_assoc, List.head?_cons,
        Option.getD_some]
      simpa only [codificaClausula, List.append_assoc, List.singleton_append] using
        clausulaAtual_literais C (f.flatMap codificaClausula ++ [Simbolo.fimF] ++ R)

theorem clausulaAtual_correto (s : EstadoFracao) :
    reescreveComEstado specClausulaAtual (codificaEstadoFracao s) =
      codificaClausula (clausulaAtual s) := by
  simp only [reescreveComEstado, codificaEstadoFracao]
  change reescreveComEstadoDe specClausulaAtual .inicio _ = _
  rw [reescreve_pula specClausulaAtual .inicio (List.replicate s.n Simbolo.tick) _
    (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl)]
  rw [reescreve_um specClausulaAtual .inicio .primeira Simbolo.sep _ rfl]
  exact clausulaAtual_formula s.restantes _

noncomputable def maquinaDaClausulaAtual :
    TM2ComputableInPolyTime codificaEstadoFracao id (fun s => codificaClausula (clausulaAtual s)) :=
  trocaSaida (naEntrada codificaEstadoFracao (mapa specClausulaAtual)) clausulaAtual_correto

inductive ModoPrefixoFracao where
  | inicio | formula | prefixo | ignora
  deriving DecidableEq, Fintype

def acaoPrefixoFracao : ModoPrefixoFracao → Simbolo → Option Simbolo × ModoPrefixoFracao
  | .inicio, .sep => (none, .formula)
  | .inicio, _ => (none, .inicio)
  | .formula, .sep => (none, .prefixo)
  | .formula, _ => (none, .formula)
  | .prefixo, .sep => (none, .ignora)
  | .prefixo, x => (some x, .prefixo)
  | .ignora, _ => (none, .ignora)

def specPrefixoFracao : MapaComEstadoSpec ModoPrefixoFracao := ⟨.inicio, acaoPrefixoFracao⟩

theorem prefixoFracao_trechos (n : ℕ) (f : FormulaCrua) (p w : List Bool) :
    reescreveComEstadoDe specPrefixoFracao .inicio
      (List.replicate n Simbolo.tick ++ (Simbolo.sep :: (codificaFormula f ++
        (Simbolo.sep :: (codificaBits p ++ (Simbolo.sep :: codificaBits w)))))) =
      codificaBits p := by
  rw [reescreve_pula specPrefixoFracao .inicio (List.replicate n Simbolo.tick) _
      (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
    reescreve_um specPrefixoFracao .inicio .formula Simbolo.sep _ rfl,
    reescreve_pula specPrefixoFracao .formula (codificaFormula f) _ (fun x hx => by
      have hne : x ≠ Simbolo.sep := simbolos_do_corpo f x hx
      cases x <;> first | rfl | exact absurd rfl hne),
    reescreve_um specPrefixoFracao .formula .prefixo Simbolo.sep _ rfl,
    reescreve_copia specPrefixoFracao .prefixo (codificaBits p) _ (fun x hx => by
      rcases simbolos_dos_bits p x hx with rfl | rfl <;> rfl),
    reescreve_um specPrefixoFracao .prefixo .ignora Simbolo.sep _ rfl,
    reescreve_ignora_total _ _ _ (fun _ => rfl)]
  simp

theorem prefixoFracao_correto (s : EstadoFracao) :
    reescreveComEstado specPrefixoFracao (codificaEstadoFracao s) = codificaBits s.prefixo := by
  simpa only [reescreveComEstado, specPrefixoFracao, codificaEstadoFracao] using
    prefixoFracao_trechos s.n s.restantes s.prefixo s.acumulador

noncomputable def maquinaDoPrefixoFracao :
    TM2ComputableInPolyTime codificaEstadoFracao id (fun s => codificaBits s.prefixo) :=
  trocaSaida (naEntrada codificaEstadoFracao (mapa specPrefixoFracao)) prefixoFracao_correto

inductive ModoAcumuladorFracao where
  | inicio | formula | prefixo | acumulador | ignora
  deriving DecidableEq, Fintype

def acaoAcumuladorFracao : ModoAcumuladorFracao → Simbolo → Option Simbolo × ModoAcumuladorFracao
  | .inicio, .sep => (none, .formula)
  | .inicio, _ => (none, .inicio)
  | .formula, .sep => (none, .prefixo)
  | .formula, _ => (none, .formula)
  | .prefixo, .sep => (none, .acumulador)
  | .prefixo, _ => (none, .prefixo)
  | .acumulador, .zero => (some .zero, .acumulador)
  | .acumulador, .um => (some .um, .acumulador)
  | .acumulador, _ => (none, .ignora)
  | .ignora, _ => (none, .ignora)

def specAcumuladorFracao : MapaComEstadoSpec ModoAcumuladorFracao :=
  ⟨.inicio, acaoAcumuladorFracao⟩

theorem acumuladorFracao_trechos (n : ℕ) (f : FormulaCrua) (p w : List Bool) :
    reescreveComEstadoDe specAcumuladorFracao .inicio
      (List.replicate n Simbolo.tick ++ (Simbolo.sep :: (codificaFormula f ++
        (Simbolo.sep :: (codificaBits p ++ (Simbolo.sep :: codificaBits w)))))) =
      codificaBits w := by
  rw [reescreve_pula specAcumuladorFracao .inicio (List.replicate n Simbolo.tick) _
      (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
    reescreve_um specAcumuladorFracao .inicio .formula Simbolo.sep _ rfl,
    reescreve_pula specAcumuladorFracao .formula (codificaFormula f) _ (fun x hx => by
      have hne : x ≠ Simbolo.sep := simbolos_do_corpo f x hx
      cases x <;> first | rfl | exact absurd rfl hne),
    reescreve_um specAcumuladorFracao .formula .prefixo Simbolo.sep _ rfl,
    reescreve_pula specAcumuladorFracao .prefixo (codificaBits p) _ (fun x hx => by
      have hne : x ≠ Simbolo.sep := by
        rcases simbolos_dos_bits p x hx with rfl | rfl <;> exact Simbolo.noConfusion
      cases x <;> first | rfl | exact absurd rfl hne),
    reescreve_um specAcumuladorFracao .prefixo .acumulador Simbolo.sep _ rfl]
  simpa [reescreveComEstadoDe] using reescreve_copia specAcumuladorFracao .acumulador (codificaBits w) [] (fun x hx => by
    rcases simbolos_dos_bits w x hx with rfl | rfl <;> rfl)

theorem acumuladorFracao_correto (s : EstadoFracao) :
    reescreveComEstado specAcumuladorFracao (codificaEstadoFracao s) =
      codificaBits s.acumulador := by
  simpa only [reescreveComEstado, specAcumuladorFracao, codificaEstadoFracao] using
    acumuladorFracao_trechos s.n s.restantes s.prefixo s.acumulador

noncomputable def maquinaDoAcumuladorAntigo :
    TM2ComputableInPolyTime codificaEstadoFracao id (fun s => codificaBits s.acumulador) :=
  trocaSaida (naEntrada codificaEstadoFracao (mapa specAcumuladorFracao)) acumuladorFracao_correto

/-- A entrada da máquina pronta de resumo para a cláusula corrente e o prefixo preservado. -/
noncomputable def maquinaDaEntradaResumo :
    TM2ComputableInPolyTime codificaEstadoFracao entradaResumo
      (fun s => (clausulaAtual s, s.prefixo)) := by
  let S := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoPrefixoFracao (prefixo [Simbolo.fimF, Simbolo.sep]))
  let J := junta maquinaDaClausulaAtual S
  exact trocaSaida J (fun s => by
    simp [entradaResumo, codificaEntrada, codificaFormula, List.append_assoc])

/-- A máquina existente é executada sem alterar sua codificação `Option ℕ`. -/
noncomputable def maquinaDoResumo :
    TM2ComputableInPolyTime codificaEstadoFracao saidaResumo resumoDoEstado := by
  let R := Classical.choice resumoDaClausulaNaFita
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDaEntradaResumo R)
  exact trocaSaida C (fun _ => rfl)

/-! ## Do resumo ao expoente e à adição -/

/-- O primeiro bit da resposta existente é exatamente a guarda `isSome`. -/
noncomputable def maquinaDaGuardaResumo :
    TM2ComputableInPolyTime codificaEstadoFracao Turing.TM2Comp.boolEncoding
      (fun s => (resumoDoEstado s).isSome) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoResumo primeiroBit_computaEmTempoPolinomial)
  exact trocaSaida C (fun _ => rfl)

/-- Ausência de cláusulas é tratada separadamente, pois a cláusula fictícia não deve contribuir. -/
def haClausulas (s : EstadoFracao) : Bool :=
  match s.restantes with
  | [] => false
  | _ :: _ => true

inductive ModoHaClausulas where
  | inicio | cabeca | ignora
  deriving DecidableEq, Fintype

def acaoHaClausulas : ModoHaClausulas → Simbolo → Option Simbolo × ModoHaClausulas
  | .inicio, .sep => (none, .cabeca)
  | .inicio, _ => (none, .inicio)
  | .cabeca, .fimF => (some .zero, .ignora)
  | .cabeca, _ => (some .um, .ignora)
  | .ignora, _ => (none, .ignora)

def specHaClausulas : MapaComEstadoSpec ModoHaClausulas := ⟨.inicio, acaoHaClausulas⟩

theorem haClausulas_formula (f : FormulaCrua) (R : List Simbolo) :
    reescreveComEstadoDe specHaClausulas .cabeca (codificaFormula f ++ R) =
      [Fronteira418.bitParaSimbolo (haClausulas ⟨0, f, [], []⟩)] := by
  cases f with
  | nil =>
      rw [show codificaFormula [] ++ R = Simbolo.fimF :: R from rfl,
        reescreve_emite specHaClausulas .cabeca .ignora Simbolo.fimF Simbolo.zero R rfl,
        reescreve_ignora_total _ _ _ (fun _ => rfl)]
      rfl
  | cons C f =>
      cases C with
      | nil =>
          rw [show codificaFormula ([] :: f) ++ R =
              Simbolo.fimC :: (codificaFormula f ++ R) from by
                simp [codificaFormula, codificaClausula, List.append_assoc],
            reescreve_emite specHaClausulas .cabeca .ignora Simbolo.fimC Simbolo.um _ rfl,
            reescreve_ignora_total _ _ _ (fun _ => rfl)]
          rfl
      | cons l C =>
          obtain ⟨i, b⟩ := l
          cases b with
          | false =>
              rw [show codificaFormula (((i, false) :: C) :: f) ++ R =
                  Simbolo.litF :: (List.replicate i Simbolo.tick ++
                    (C.flatMap codificaLiteral ++ [Simbolo.fimC]) ++
                      (f.flatMap codificaClausula ++ [Simbolo.fimF]) ++ R) from by
                    simp [codificaFormula, codificaClausula, codificaLiteral, List.append_assoc],
                reescreve_emite specHaClausulas .cabeca .ignora Simbolo.litF Simbolo.um _ rfl,
                reescreve_ignora_total _ _ _ (fun _ => rfl)]
              rfl
          | true =>
              rw [show codificaFormula (((i, true) :: C) :: f) ++ R =
                  Simbolo.litT :: (List.replicate i Simbolo.tick ++
                    (C.flatMap codificaLiteral ++ [Simbolo.fimC]) ++
                      (f.flatMap codificaClausula ++ [Simbolo.fimF]) ++ R) from by
                    simp [codificaFormula, codificaClausula, codificaLiteral, List.append_assoc],
                reescreve_emite specHaClausulas .cabeca .ignora Simbolo.litT Simbolo.um _ rfl,
                reescreve_ignora_total _ _ _ (fun _ => rfl)]
              rfl

theorem haClausulas_correto (s : EstadoFracao) :
    reescreveComEstado specHaClausulas (codificaEstadoFracao s) =
      [Fronteira418.bitParaSimbolo (haClausulas s)] := by
  simp only [reescreveComEstado, codificaEstadoFracao]
  change reescreveComEstadoDe specHaClausulas .inicio _ = _
  rw [reescreve_pula specHaClausulas .inicio (List.replicate s.n Simbolo.tick) _
    (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
    reescreve_um specHaClausulas .inicio .cabeca Simbolo.sep _ rfl]
  obtain ⟨n, f, p, w⟩ := s
  exact haClausulas_formula f _

noncomputable def maquinaHaClausulasSimbolos :
    TM2ComputableInPolyTime codificaEstadoFracao id
      (fun s => [Fronteira418.bitParaSimbolo (haClausulas s)]) :=
  trocaSaida (naEntrada codificaEstadoFracao (mapa specHaClausulas)) haClausulas_correto

noncomputable def maquinaHaClausulas :
    TM2ComputableInPolyTime codificaEstadoFracao Turing.TM2Comp.boolEncoding haClausulas := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaHaClausulasSimbolos (listMap_computableInPolyTime simboloParaBit))
  exact trocaSaida C (fun s => by
    simp only [Function.comp_def, id_eq]
    cases haClausulas s <;> rfl)

def kDoResumo : Option ℕ → ℕ
  | none => 0
  | some k => k

def ticksDoResumo (r : Option ℕ) : List Simbolo :=
  List.replicate (kDoResumo r) Simbolo.tick

def expoenteDoResumo (n : ℕ) (r : Option ℕ) : ℕ := n - kDoResumo r

inductive ModoTicksK where
  | marcador | ativo | ignora
  deriving DecidableEq, Fintype

def acaoTicksK : ModoTicksK → Simbolo → Option Simbolo × ModoTicksK
  | .marcador, .um => (none, .ativo)
  | .marcador, _ => (none, .ignora)
  | .ativo, .zero => (some .tick, .ativo)
  | .ativo, _ => (none, .ignora)
  | .ignora, _ => (none, .ignora)

def specTicksK : MapaComEstadoSpec ModoTicksK := ⟨.marcador, acaoTicksK⟩

theorem ticksK_ativo (k : ℕ) :
    reescreveComEstadoDe specTicksK .ativo (List.replicate k Simbolo.zero) =
      List.replicate k Simbolo.tick := by
  induction k with
  | zero => rfl
  | succ k ih =>
      rw [List.replicate_succ,
        reescreve_emite specTicksK .ativo .ativo Simbolo.zero Simbolo.tick _ rfl]
      exact congrArg (List.cons Simbolo.tick) ih

theorem ticksK_correto (r : Option ℕ) :
    reescreveComEstado specTicksK ((saidaResumo r).map Fronteira418.bitParaSimbolo) =
      ticksDoResumo r := by
  cases r with
  | none =>
      rw [saidaResumo_none]
      change reescreveComEstadoDe specTicksK .marcador [Simbolo.zero] = []
      rw [reescreve_um specTicksK .marcador .ignora Simbolo.zero [] rfl,
        reescreve_ignora_total _ _ _ (fun _ => rfl)]
  | some k =>
      rw [saidaResumo_some]
      simp only [List.map_cons, List.map_replicate, Fronteira418.bitParaSimbolo]
      change reescreveComEstadoDe specTicksK .marcador
        (Simbolo.um :: List.replicate k Simbolo.zero) = _
      rw [reescreve_um specTicksK .marcador .ativo Simbolo.um _ rfl, ticksK_ativo]
      rfl

noncomputable def maquinaDosTicksK :
    TM2ComputableInPolyTime codificaEstadoFracao id
      (fun s => ticksDoResumo (resumoDoEstado s)) := by
  let R : TM2ComputableInPolyTime codificaEstadoFracao id
      (fun s => saidaResumo (resumoDoEstado s)) := trocaSaida maquinaDoResumo (fun _ => rfl)
  let B := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    R (listMap_computableInPolyTime Fronteira418.bitParaSimbolo))
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch B (mapa specTicksK))
  exact trocaSaida C (fun s => by
    simp only [Function.comp_def, id_eq]
    exact ticksK_correto (resumoDoEstado s))

/-- A entrada canônica `k,sep,n` da subtração unária pronta. -/
def entradaSubtracao (s : EstadoFracao) : List Simbolo :=
  ticksDoResumo (resumoDoEstado s) ++ [Simbolo.sep] ++ List.replicate s.n Simbolo.tick

noncomputable def maquinaDaEntradaSubtracao :
    TM2ComputableInPolyTime codificaEstadoFracao id entradaSubtracao := by
  let S := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDosTicksN (prefixo [Simbolo.sep]))
  exact trocaSaida (junta maquinaDosTicksK S) (fun s => by
    simp only [Function.comp_def, id_eq, entradaSubtracao, List.append_assoc])

noncomputable def maquinaDoExpoente :
    TM2ComputableInPolyTime codificaEstadoFracao id
      (fun s => List.replicate (expoenteDoResumo s.n (resumoDoEstado s)) Simbolo.tick) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDaEntradaSubtracao TGLExt.SubtracaoUnaria.subtraiUnaria_computaEmTempoPolinomial)
  exact trocaSaida C (fun s => by
    simp only [Function.comp_def, id_eq]
    change TGLExt.SubtracaoUnaria.subtraiUnaria
      (List.replicate (kDoResumo (resumoDoEstado s)) Simbolo.tick ++ [Simbolo.sep] ++
        List.replicate s.n Simbolo.tick) = _
    rw [TGLExt.SubtracaoUnaria.subtraiUnaria_canonica]
    rfl)

/-- O candidato ativo; para `none` ele é calculado, mas depois descartado pela seleção. -/
def acumuladorCandidato (s : EstadoFracao) : List Bool :=
  adicionaPotenciaBinaria (expoenteDoResumo s.n (resumoDoEstado s)) s.acumulador

/-- A separadora intermediária vira o `none` da codificação de pares da adição. -/
def celulaAdicao : Simbolo → Option Simbolo
  | .sep => none
  | x => some x

def entradaAdicaoIntermediaria (s : EstadoFracao) : List Simbolo :=
  List.replicate (expoenteDoResumo s.n (resumoDoEstado s)) Simbolo.tick ++
    [Simbolo.sep] ++ codificaBits s.acumulador

noncomputable def maquinaDaEntradaAdicaoIntermediaria :
    TM2ComputableInPolyTime codificaEstadoFracao id entradaAdicaoIntermediaria := by
  let S := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoAcumuladorAntigo (prefixo [Simbolo.sep]))
  exact trocaSaida (junta maquinaDoExpoente S) (fun s => by
    simp only [Function.comp_def, id_eq, entradaAdicaoIntermediaria, List.append_assoc])

theorem mapa_entradaAdicao (s : EstadoFracao) :
    (entradaAdicaoIntermediaria s).map celulaAdicao =
      codificaEntradaAdicao
        (s.acumulador, List.replicate (expoenteDoResumo s.n (resumoDoEstado s)) ()) := by
  have hbits : (codificaBits s.acumulador).map celulaAdicao =
      (codificaBits s.acumulador).map some := by
    apply List.map_congr_left
    intro x hx
    rcases simbolos_dos_bits s.acumulador x hx with rfl | rfl <;> rfl
  simp only [entradaAdicaoIntermediaria, codificaEntradaAdicao, CLRS.Chapter34.pairEncoding,
    List.map_append, List.map_cons, List.map_nil, List.map_replicate, celulaAdicao, hbits,
    List.length_replicate]

noncomputable def maquinaDoAcumuladorCandidato :
    TM2ComputableInPolyTime codificaEstadoFracao codificaBits acumuladorCandidato := by
  let M := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDaEntradaAdicaoIntermediaria (listMap_computableInPolyTime celulaAdicao))
  let E : TM2ComputableInPolyTime codificaEstadoFracao codificaEntradaAdicao
      (fun s => (s.acumulador,
        List.replicate (expoenteDoResumo s.n (resumoDoEstado s)) ())) :=
    trocaSaida M mapa_entradaAdicao
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch E
    adicaoPotencia_computaEmTempoPolinomial)
  exact trocaSaida C (fun s => by
    simp only [Function.comp_def, List.length_replicate, acumuladorCandidato])

/-- A escolha que coincide exatamente com uma opção da dobra pura. -/
def acumuladorEscolhido (s : EstadoFracao) : List Bool :=
  if haClausulas s then
    if (resumoDoEstado s).isSome then acumuladorCandidato s else s.acumulador
  else s.acumulador

theorem acumuladorEscolhido_eq (s : EstadoFracao) :
    acumuladorEscolhido s = acumulaOpcoes (opcoesDaRodada s) s.acumulador := by
  obtain ⟨n, f, p, w⟩ := s
  cases f with
  | nil => rfl
  | cons C f =>
      cases hr : resumoCruo C p <;>
        simp [acumuladorEscolhido, haClausulas, resumoDoEstado, clausulaAtual, hr,
          acumuladorCandidato, expoenteDoResumo, kDoResumo, opcoesDaRodada,
          expoenteAtivo, acumulaOpcoes]

/-! ## A atualização completa do estado -/

/-- Tudo que antecede o acumulador no estado seguinte, inclusive sua última divisória. -/
def prefixoDoPasso (s : EstadoFracao) : List Simbolo :=
  List.replicate s.n Simbolo.tick ++ (Simbolo.sep :: (codificaFormula s.restantes.tail ++
    (Simbolo.sep :: (codificaBits s.prefixo ++ [Simbolo.sep]))))

inductive ModoPrefixoPasso where
  | inicio | primeira | restantes | prefixo | ignora
  deriving DecidableEq, Fintype

def acaoPrefixoPasso : ModoPrefixoPasso → Simbolo → Option Simbolo × ModoPrefixoPasso
  | .inicio, .tick => (some .tick, .inicio)
  | .inicio, .sep => (some .sep, .primeira)
  | .inicio, _ => (none, .ignora)
  | .primeira, .fimC => (none, .restantes)
  | .primeira, .fimF => (some .fimF, .restantes)
  | .primeira, _ => (none, .primeira)
  | .restantes, .sep => (some .sep, .prefixo)
  | .restantes, x => (some x, .restantes)
  | .prefixo, .sep => (some .sep, .ignora)
  | .prefixo, x => (some x, .prefixo)
  | .ignora, _ => (none, .ignora)

def specPrefixoPasso : MapaComEstadoSpec ModoPrefixoPasso := ⟨.inicio, acaoPrefixoPasso⟩

theorem prefixoPasso_literais (C : List LiteralCruo) (R : List Simbolo) :
    reescreveComEstadoDe specPrefixoPasso .primeira
      (C.flatMap codificaLiteral ++ Simbolo.fimC :: R) =
        reescreveComEstadoDe specPrefixoPasso .restantes R := by
  induction C with
  | nil =>
      rw [List.flatMap_nil, List.nil_append,
        reescreve_um specPrefixoPasso .primeira .restantes Simbolo.fimC R rfl]
  | cons l C ih =>
      rw [List.flatMap_cons, List.append_assoc,
        reescreve_pula specPrefixoPasso .primeira (codificaLiteral l) _ (fun x hx => by
          rcases simbolos_codificaLiteral l x hx with rfl | rfl | rfl <;> rfl), ih]

theorem prefixoPasso_formula (f : FormulaCrua) (R : List Simbolo) :
    reescreveComEstadoDe specPrefixoPasso .primeira (codificaFormula f ++ R) =
      reescreveComEstadoDe specPrefixoPasso .restantes (codificaFormula f.tail ++ R) := by
  cases f with
  | nil =>
      simp only [codificaFormula, List.flatMap_nil, List.nil_append, List.tail_nil,
        List.singleton_append]
      rw [reescreve_emite specPrefixoPasso .primeira .restantes Simbolo.fimF Simbolo.fimF R rfl]
      rfl
  | cons C f =>
      simp only [codificaFormula, List.flatMap_cons, List.append_assoc, List.tail_cons]
      simpa only [codificaClausula, List.append_assoc, List.singleton_append] using
        prefixoPasso_literais C (f.flatMap codificaClausula ++ [Simbolo.fimF] ++ R)

theorem prefixoPasso_restantes (f : FormulaCrua) (p w : List Bool) :
    reescreveComEstadoDe specPrefixoPasso .restantes
      (codificaFormula f ++ (Simbolo.sep :: (codificaBits p ++
        (Simbolo.sep :: codificaBits w)))) =
      codificaFormula f ++ (Simbolo.sep :: (codificaBits p ++ [Simbolo.sep])) := by
  rw [reescreve_copia specPrefixoPasso .restantes (codificaFormula f) _ (fun x hx => by
      have hne : x ≠ Simbolo.sep := simbolos_do_corpo f x hx
      cases x <;> first | rfl | exact absurd rfl hne),
    reescreve_emite specPrefixoPasso .restantes .prefixo Simbolo.sep Simbolo.sep _ rfl,
    reescreve_copia specPrefixoPasso .prefixo (codificaBits p) _ (fun x hx => by
      rcases simbolos_dos_bits p x hx with rfl | rfl <;> rfl),
    reescreve_emite specPrefixoPasso .prefixo .ignora Simbolo.sep Simbolo.sep _ rfl,
    reescreve_ignora_total _ _ _ (fun _ => rfl)]

theorem prefixoDoPasso_correto (s : EstadoFracao) :
    reescreveComEstado specPrefixoPasso (codificaEstadoFracao s) = prefixoDoPasso s := by
  simp only [reescreveComEstado, codificaEstadoFracao]
  change reescreveComEstadoDe specPrefixoPasso .inicio _ = _
  rw [reescreve_copia specPrefixoPasso .inicio (List.replicate s.n Simbolo.tick) _
      (fun x hx => by rw [(List.mem_replicate.mp hx).2]; rfl),
    reescreve_emite specPrefixoPasso .inicio .primeira Simbolo.sep Simbolo.sep _ rfl,
    prefixoPasso_formula, prefixoPasso_restantes]
  simp [prefixoDoPasso]

noncomputable def maquinaDoPrefixoDoPasso :
    TM2ComputableInPolyTime codificaEstadoFracao id prefixoDoPasso :=
  trocaSaida (naEntrada codificaEstadoFracao (mapa specPrefixoPasso)) prefixoDoPasso_correto

/-- Seleção interna: somente uma resposta `some` usa o resultado da adição. -/
noncomputable def maquinaDaEscolhaAtiva :
    TM2ComputableInPolyTime codificaEstadoFracao id
      (fun s => if (resumoDoEstado s).isSome then codificaBits (acumuladorCandidato s)
        else codificaBits s.acumulador) := by
  let T : TM2ComputableInPolyTime codificaEstadoFracao id
      (fun s => codificaBits (acumuladorCandidato s)) :=
    trocaSaida maquinaDoAcumuladorCandidato (fun _ => rfl)
  exact Fronteira418.selecaoEntreMaquinas maquinaDaGuardaResumo T maquinaDoAcumuladorAntigo
    Fronteira418.encodeSimbolo Fronteira418.decodeSimbolo Fronteira418.decode_encodeSimbolo

/-- Seleção externa: o estado terminal conserva o acumulador apesar da cláusula fictícia. -/
noncomputable def maquinaDoAcumuladorEscolhido :
    TM2ComputableInPolyTime codificaEstadoFracao id
      (fun s => codificaBits (acumuladorEscolhido s)) := by
  let C := Fronteira418.selecaoEntreMaquinas maquinaHaClausulas maquinaDaEscolhaAtiva
    maquinaDoAcumuladorAntigo Fronteira418.encodeSimbolo Fronteira418.decodeSimbolo
    Fronteira418.decode_encodeSimbolo
  exact trocaSaida C (fun s => by
    simp only [id_eq]
    cases h : haClausulas s <;> cases hr : (resumoDoEstado s).isSome <;>
      simp [acumuladorEscolhido, h, hr])

/-- Uma rodada real da máquina, com a mesma codificação na entrada e na saída. -/
noncomputable def maquinaDaRodadaFracao :
    TM2ComputableInPolyTime codificaEstadoFracao codificaEstadoFracao passoFracao := by
  let J := junta maquinaDoPrefixoDoPasso maquinaDoAcumuladorEscolhido
  exact trocaSaida J (fun s => by
    simp only [id_eq]
    rw [acumuladorEscolhido_eq]
    simp [prefixoDoPasso, codificaEstadoFracao, passoFracao, List.append_assoc])

/-! ## Inicialização, laço e saída do numerador -/

inductive ModoAteSep where
  | corpo | ignora
  deriving DecidableEq, Fintype

/-- Uma transdução por símbolo até a primeira divisória. -/
def specAteSep (emit : Simbolo → Option Simbolo) : MapaComEstadoSpec ModoAteSep where
  initial := .corpo
  action
    | .corpo, x => if x = Simbolo.sep then (none, .ignora) else (emit x, .corpo)
    | .ignora, _ => (none, .ignora)

theorem reescreveAteSep_lista (emit : Simbolo → Option Simbolo) (L R : List Simbolo)
    (hL : ∀ x ∈ L, x ≠ Simbolo.sep) :
    reescreveComEstadoDe (specAteSep emit) .corpo (L ++ (Simbolo.sep :: R)) =
      L.filterMap emit := by
  induction L with
  | nil =>
      rw [List.nil_append, reescreve_um (specAteSep emit) .corpo .ignora Simbolo.sep R rfl,
        reescreve_ignora_total _ _ _ (fun _ => rfl)]
      rfl
  | cons x L ih =>
      have hx : x ≠ Simbolo.sep := hL x (by simp)
      have htail : ∀ y ∈ L, y ≠ Simbolo.sep := fun y hy => hL y (by simp [hy])
      cases he : emit x with
      | none =>
          rw [List.cons_append, reescreve_um (specAteSep emit) .corpo .corpo x _
            (by simp [specAteSep, hx, he]), ih htail]
          simp [he]
      | some y =>
          rw [List.cons_append, reescreve_emite (specAteSep emit) .corpo .corpo x y _
            (by simp [specAteSep, hx, he]), ih htail]
          simp [he]

theorem reescreveAteSep_entrada (emit : Simbolo → Option Simbolo) (q : FormulaCrua × List Bool) :
    reescreveComEstado (specAteSep emit) (codificaEntrada q) =
      (codificaFormula q.1).filterMap emit := by
  rw [codificaEntrada_em_partes]
  change reescreveComEstadoDe (specAteSep emit) .corpo
    (codificaFormula q.1 ++ (Simbolo.sep :: codificaBits q.2)) = _
  exact reescreveAteSep_lista emit _ _ (fun x hx => simbolos_do_corpo q.1 x hx)

theorem filterMap_const_some (L : List Simbolo) (y : Simbolo) :
    L.filterMap (fun _ => some y) = List.replicate L.length y := by
  induction L with
  | nil => rfl
  | cons x L ih => simp [ih, List.replicate_succ]

/-- Um zero apenas no terminador de cada cláusula. -/
def zeroSeFimC (x : Simbolo) : Option Simbolo :=
  if x = Simbolo.fimC then some Simbolo.zero else none

theorem zeroSeFimC_literal (l : LiteralCruo) : (codificaLiteral l).filterMap zeroSeFimC = [] := by
  obtain ⟨i, b⟩ := l
  cases b <;> simp [codificaLiteral, zeroSeFimC]

theorem zeroSeFimC_literais (C : List LiteralCruo) :
    (C.flatMap codificaLiteral).filterMap zeroSeFimC = [] := by
  induction C with
  | nil => rfl
  | cons l C ih =>
      rw [List.flatMap_cons, List.filterMap_append, zeroSeFimC_literal, ih, List.nil_append]

theorem zeroSeFimC_clausula (C : List LiteralCruo) :
    (codificaClausula C).filterMap zeroSeFimC = [Simbolo.zero] := by
  unfold codificaClausula
  rw [List.filterMap_append, zeroSeFimC_literais]
  rfl

theorem codificaFormula_cons (C : List LiteralCruo) (f : FormulaCrua) :
    codificaFormula (C :: f) = codificaClausula C ++ codificaFormula f := by
  simp [codificaFormula, List.append_assoc]

theorem zeroSeFimC_formula (f : FormulaCrua) :
    (codificaFormula f).filterMap zeroSeFimC = List.replicate f.length Simbolo.zero := by
  induction f with
  | nil => rfl
  | cons C f ih =>
      rw [codificaFormula_cons, List.filterMap_append, zeroSeFimC_clausula, ih]
      simp [List.replicate_succ]

/-- `n` células unárias, uma por símbolo da fórmula original. -/
noncomputable def maquinaDosTicksIniciais :
    TM2ComputableInPolyTime codificaEntrada id
      (fun q => List.replicate (nomesDaFita q.1) Simbolo.tick) := by
  let M := naEntrada codificaEntrada (mapa (specAteSep (fun _ => some Simbolo.tick)))
  exact trocaSaida M (fun q => by
    simp only [id_eq]
    rw [reescreveAteSep_entrada, filterMap_const_some]
    rfl)

/-- `n` zeros para a parcela de largura vinda dos símbolos da fórmula. -/
noncomputable def maquinaDosZerosDaFormula :
    TM2ComputableInPolyTime codificaEntrada id
      (fun q => List.replicate (nomesDaFita q.1) Simbolo.zero) := by
  let M := naEntrada codificaEntrada (mapa (specAteSep (fun _ => some Simbolo.zero)))
  exact trocaSaida M (fun q => by
    simp only [id_eq]
    rw [reescreveAteSep_entrada, filterMap_const_some]
    rfl)

/-- Um zero adicional por cláusula. -/
noncomputable def maquinaDosZerosDasClausulas :
    TM2ComputableInPolyTime codificaEntrada id
      (fun q => List.replicate q.1.length Simbolo.zero) := by
  let M := naEntrada codificaEntrada (mapa (specAteSep zeroSeFimC))
  exact trocaSaida M (fun q => by
    simp only [id_eq]
    exact reescreveAteSep_entrada zeroSeFimC q |>.trans (zeroSeFimC_formula q.1))

theorem codificaBits_replicate_false (n : ℕ) :
    codificaBits (List.replicate n false) = List.replicate n Simbolo.zero := by
  simp [codificaBits, List.map_replicate]

theorem zeros_da_largura (n m : ℕ) :
    [Simbolo.zero] ++ (List.replicate n Simbolo.zero ++ List.replicate m Simbolo.zero) =
      List.replicate (n + m + 1) Simbolo.zero := by
  rw [← List.replicate_add, List.replicate_succ]
  rfl

/-- O inicializador usa apenas mapas, prefixos e concatenações de mesma entrada. -/
noncomputable def inicializadorFracao :
    TM2ComputableInPolyTime codificaEntrada codificaEstadoFracao estadoInicialFracao := by
  let Z := junta maquinaDosZerosDaFormula maquinaDosZerosDasClausulas
  let Z0 := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch Z
    (prefixo [Simbolo.zero]))
  let SZ := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch Z0
    (prefixo [Simbolo.sep]))
  let I := Fronteira418.identidadeComoPalavra codificaEntrada
  let SI := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch I
    (prefixo [Simbolo.sep]))
  let J := junta maquinaDosTicksIniciais (junta SI SZ)
  exact trocaSaida J (fun q => by
    simp only [Function.comp_def, id_eq]
    rw [zeros_da_largura]
    simp [codificaEstadoFracao, estadoInicialFracao, codificaEntrada,
      codificaBits_replicate_false, larguraDaMaquina, List.append_assoc])

theorem simboloParaBit_codificaBits (w : List Bool) :
    (codificaBits w).map simboloParaBit = w := by
  induction w with
  | nil => rfl
  | cons b w ih =>
      change simboloParaBit (if b then Simbolo.um else Simbolo.zero) ::
        (codificaBits w).map simboloParaBit = b :: w
      cases b <;> simp [simboloParaBit, ih]

/-- A saída booleana é exatamente a palavra little-endian armazenada no estado. -/
noncomputable def finalizadorFracao :
    TM2ComputableInPolyTime codificaEstadoFracao id (fun s => s.acumulador) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoAcumuladorAntigo (listMap_computableInPolyTime simboloParaBit))
  exact trocaSaida C (fun s => by
    simp only [Function.comp_def, id_eq]
    exact simboloParaBit_codificaBits s.acumulador)

/-- A máquina completa do numerador. O relógio é polinomial no comprimento de `codificaEntrada`:
a composição usa o relógio polinomial da realimentação, com crescimento de estado zero. -/
theorem maquinaDoNumerador :
    Nonempty (TM2ComputableInPolyTime codificaEntrada id
      (fun q => numeradorFixo q.1 q.2)) := by
  let L := Classical.choice
    (TGLExt.ARealimentacaoDaRodada.iterado_computaEmTempoPolinomial
      maquinaDaRodadaFracao Simbolo.sep 0 (fun s => by simpa using passoFracao_nao_cresce s))
  let C₁ := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch inicializadorFracao L)
  let C₂ := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ finalizadorFracao)
  exact ⟨trocaSaida C₂ (fun q => by
    simp only [Function.comp_def, id_eq]
    exact acumulador_final q)⟩

/-- Enunciado final: uma TM2 real calcula bits de largura fixa e valor exatamente `A f p`. -/
theorem maquinaDoNumerador_correta :
    Nonempty (TM2ComputableInPolyTime codificaEntrada id
      (fun q => numeradorFixo q.1 q.2)) ∧
    ∀ q : FormulaCrua × List Bool,
      (numeradorFixo q.1 q.2).length = larguraDaMaquina q.1 ∧
      ODecisorExaustivo.val (numeradorFixo q.1 q.2) = A q.1 q.2 :=
  ⟨maquinaDoNumerador, fun q => numeradorFixo_correto q.1 q.2⟩

/-! ## O denominador e o par diádico não reduzido -/

theorem val_denominadorPorDobra (f : FormulaCrua) :
    ODecisorExaustivo.val (denominadorPorDobra f) = 2 ^ nomesDaFita f := by
  unfold denominadorPorDobra
  induction nomesDaFita f with
  | zero => rfl
  | succ n ih =>
      rw [List.replicate_succ, List.cons_append]
      simp [ODecisorExaustivo.val, ih, pow_succ, Nat.mul_comm]

theorem denominadorPorDobra_length (f : FormulaCrua) :
    (denominadorPorDobra f).length = nomesDaFita f + 1 := by
  simp [denominadorPorDobra]

inductive ModoUmDeTicks where
  | inicio | ignora
  deriving DecidableEq, Fintype

def acaoUmDeTicks : ModoUmDeTicks → Simbolo → Option Simbolo × ModoUmDeTicks
  | .inicio, .tick => (some .um, .ignora)
  | .inicio, _ => (none, .ignora)
  | .ignora, _ => (none, .ignora)

def specUmDeTicks : MapaComEstadoSpec ModoUmDeTicks := ⟨.inicio, acaoUmDeTicks⟩

theorem umDeTicks_correto (n : ℕ) (hn : 0 < n) :
    reescreveComEstado specUmDeTicks (List.replicate n Simbolo.tick) = [Simbolo.um] := by
  cases n with
  | zero => omega
  | succ n =>
      rw [List.replicate_succ]
      change reescreveComEstadoDe specUmDeTicks .inicio
        (Simbolo.tick :: List.replicate n Simbolo.tick) = _
      rw [reescreve_emite specUmDeTicks .inicio .ignora Simbolo.tick Simbolo.um _ rfl,
        reescreve_ignora_total _ _ _ (fun _ => rfl)]

/-- Uma célula `um`, extraída do primeiro dos `n` ticks; `n` é sempre positivo. -/
noncomputable def maquinaDoUm :
    TM2ComputableInPolyTime codificaEntrada id (fun _ => [Simbolo.um]) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDosTicksIniciais (mapa specUmDeTicks))
  exact trocaSaida C (fun q => by
    simp only [Function.comp_def, id_eq]
    exact umDeTicks_correto _ (nomesDaFita_pos q.1))

/-- O denominador como palavra de símbolos, antes da decodificação booleana. -/
noncomputable def maquinaDoDenominadorSimbolos :
    TM2ComputableInPolyTime codificaEntrada id
      (fun q => List.replicate (nomesDaFita q.1) Simbolo.zero ++ [Simbolo.um]) := by
  exact trocaSaida (junta maquinaDosZerosDaFormula maquinaDoUm) (fun _ => rfl)

/-- A máquina do denominador emite `false^n ++ [true]`. -/
theorem maquinaDoDenominador :
    Nonempty (TM2ComputableInPolyTime codificaEntrada id
      (fun q => denominadorPorDobra q.1)) := by
  let C := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoDenominadorSimbolos (listMap_computableInPolyTime simboloParaBit))
  exact ⟨trocaSaida C (fun q => by
    simp only [Function.comp_def, id_eq]
    simp [denominadorPorDobra, List.map_replicate, simboloParaBit])⟩

theorem bitParaSimbolo_bits (w : List Bool) :
    w.map Fronteira418.bitParaSimbolo = codificaBits w := by
  unfold codificaBits
  apply List.map_congr_left
  intro b _
  cases b <;> rfl

/-- Numerador e denominador separados por `sep`; nenhum dos dois contém esse símbolo. -/
def codificaParDiadico (z : List Bool × List Bool) : List Simbolo :=
  codificaBits z.1 ++ (Simbolo.sep :: codificaBits z.2)

theorem codificaBits_denominador (f : FormulaCrua) :
    codificaBits (denominadorPorDobra f) =
      List.replicate (nomesDaFita f) Simbolo.zero ++ [Simbolo.um] := by
  simp [denominadorPorDobra, codificaBits, List.map_append, List.map_replicate]

/-- A máquina do par exato e deliberadamente não reduzido. -/
theorem maquinaDoParDiadico :
    Nonempty (TM2ComputableInPolyTime codificaEntrada codificaParDiadico
      (fun q => (numeradorFixo q.1 q.2, denominadorPorDobra q.1))) := by
  let N := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (Classical.choice maquinaDoNumerador)
    (listMap_computableInPolyTime Fronteira418.bitParaSimbolo))
  let N' : TM2ComputableInPolyTime codificaEntrada id
      (fun q => codificaBits (numeradorFixo q.1 q.2)) :=
    trocaSaida N (fun q => by
      simp only [Function.comp_def, id_eq]
      exact bitParaSimbolo_bits _)
  let D := Classical.choice (TM2Comp.TM2ComputableInPolyTime.comp_scratch
    maquinaDoDenominadorSimbolos (prefixo [Simbolo.sep]))
  let J := junta N' D
  exact ⟨trocaSaida J (fun q => by
    simp only [Function.comp_def, id_eq, codificaParDiadico, codificaBits_denominador,
      List.cons_append, List.nil_append])⟩

/-- Os valores decodificados do par são exatamente `A` e `2^n`. -/
theorem valoresDoParDiadico (f : FormulaCrua) (p : List Bool) :
    ODecisorExaustivo.val (numeradorFixo f p) = A f p ∧
      ODecisorExaustivo.val (denominadorPorDobra f) = 2 ^ nomesDaFita f :=
  ⟨(numeradorFixo_correto f p).2, val_denominadorPorDobra f⟩

/-- A esperança já provada é a razão entre os dois valores emitidos pela máquina. -/
theorem a_fracao_diadica_da_maquina (f : FormulaCrua) (p : List Bool) :
    espLivre viesUniforme (fun y => (custoCNF (paraCNF f) y : ℝ))
        ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p) =
      (ODecisorExaustivo.val (numeradorFixo f p) : ℝ) /
        (ODecisorExaustivo.val (denominadorPorDobra f) : ℝ) := by
  rw [a_fracao_diadica_do_custo, (numeradorFixo_correto f p).2, val_denominadorPorDobra]

#print axioms resumoCruo_eq_normalizacao_global
#print axioms soma_expoentesAtivos
#print axioms numeradorFixo_correto
#print axioms acumulador_final
#print axioms maquinaDaRodadaFracao
#print axioms maquinaDoNumerador
#print axioms maquinaDoParDiadico
#print axioms a_fracao_diadica_da_maquina

end TGLExt.Kimi.AMaquinaDaFracaoDiadica
