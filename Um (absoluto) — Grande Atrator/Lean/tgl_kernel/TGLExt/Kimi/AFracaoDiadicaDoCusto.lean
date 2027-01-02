import TGLExt.Kimi.AEsperancaDoPrimeiroMomento

set_option autoImplicit false

/-!
# A fração diádica do custo

Normalização funcional das cláusulas cruas. Literais lidos e verdadeiros, ou pares complementares
livres, tornam a cláusula inativa. Nos demais casos, literais lidos e falsos são descartados e os
literais livres são deduplicados. A fórmula do primeiro momento fornece então `2⁻ᵏ`, onde `k` é o
número de variáveis livres distintas. A soma comum tem denominador `2^n` e numerador natural.

Nada neste módulo constrói uma máquina, afirma tempo polinomial ou usa `AFronteira`.
-/

noncomputable section

namespace TGLExt.Kimi.AFracaoDiadicaDoCusto

open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento

variable {n : ℕ}

local instance decEqLiteral (n : ℕ) : DecidableEq (Literal n) := Classical.decEq _

/-- A atribuição lida dos bits; posições fora da palavra valem `false`. -/
def atribuicaoDosBits {n : ℕ} (bits : List Bool) : Fin n → Bool :=
  fun i => (bits[i.val]?).getD false

/-- A cláusula tipada correspondente a uma cláusula crua. -/
def paraClausula (f : FormulaCrua) (C : List (ℕ × Bool)) : Clausula (nomesDaFita f) :=
  C.map fun q => (⟨comoNome _ (nomesDaFita_pos f) q.1, q.2⟩ : Literal (nomesDaFita f))

/-- Há dois literais complementares na mesma variável livre. -/
def complementoLivre (C : Clausula n) (L : List (Fin n)) : Bool :=
  C.any fun l => C.any fun m =>
    decide (l.var ∈ L) && decide (l.var = m.var) && decide (l.pos ≠ m.pos)

theorem complementoLivre_eq_true (C : Clausula n) (L : List (Fin n)) :
    complementoLivre C L = true ↔
      ∃ l ∈ C, ∃ m ∈ C, l.var ∈ L ∧ l.var = m.var ∧ l.pos ≠ m.pos := by
  simp only [complementoLivre, List.any_eq_true, Bool.and_eq_true, decide_eq_true_eq]
  aesop

/-- Literais livres, sem cópias repetidas do mesmo par variável–sinal. -/
def literaisLivres (C : Clausula n) (L : List (Fin n)) : Clausula n :=
  (C.filter fun l => l.var ∈ L).dedup

/-- As variáveis livres distintas; seu comprimento é o expoente `k`. -/
def variaveisLivres (C : Clausula n) (L : List (Fin n)) : List (Fin n) :=
  ((literaisLivres C L).map Literal.var).dedup

/-- Uma cláusula ativa não foi satisfeita pela leitura nem por complementares livres. -/
def clausulaAtiva (C : Clausula n) (L : List (Fin n)) (x : Fin n → Bool) : Bool :=
  !(letraLidaSatisfaz C L x) && !(complementoLivre C L)

/-- A contribuição natural de uma cláusula ao numerador diádico. -/
def contribuicaoDaClausula (C : Clausula n) (L : List (Fin n)) (x : Fin n → Bool) : ℕ :=
  if clausulaAtiva C L x = true then 2 ^ (n - (variaveisLivres C L).length) else 0

/-- A falha após descartar casos inativos, literais lidos e falsos e duplicatas. -/
def falhaNormalizada (C : Clausula n) (L : List (Fin n)) (x y : Fin n → Bool) : ℝ :=
  if clausulaAtiva C L x = true then falhaDaClausula (literaisLivres C L) y else 0

/-- Versões cruas dos quatro conceitos da normalização. -/
def letraLidaSatisfazCrua (f : FormulaCrua) (C : List (ℕ × Bool))
    (L : List (Fin (nomesDaFita f))) (x : Fin (nomesDaFita f) → Bool) : Bool :=
  letraLidaSatisfaz (paraClausula f C) L x

def complementoLivreCruo (f : FormulaCrua) (C : List (ℕ × Bool))
    (L : List (Fin (nomesDaFita f))) : Bool :=
  complementoLivre (paraClausula f C) L

def variaveisLivresCruas (f : FormulaCrua) (C : List (ℕ × Bool))
    (L : List (Fin (nomesDaFita f))) : List (Fin (nomesDaFita f)) :=
  variaveisLivres (paraClausula f C) L

def clausulaAtivaCrua (f : FormulaCrua) (C : List (ℕ × Bool))
    (L : List (Fin (nomesDaFita f))) (x : Fin (nomesDaFita f) → Bool) : Bool :=
  clausulaAtiva (paraClausula f C) L x

def contribuicaoDaClausulaCrua (f : FormulaCrua) (C : List (ℕ × Bool))
    (L : List (Fin (nomesDaFita f))) (x : Fin (nomesDaFita f) → Bool) : ℕ :=
  contribuicaoDaClausula (paraClausula f C) L x

/-- O numerador para uma lista livre e uma leitura arbitrárias. -/
def AEm (f : FormulaCrua) (L : List (Fin (nomesDaFita f)))
    (x : Fin (nomesDaFita f) → Bool) : ℕ :=
  (f.map fun C => contribuicaoDaClausulaCrua f C L x).sum

/-- O numerador diádico da fórmula crua no prefixo `p`. -/
def A (f : FormulaCrua) (p : List Bool) : ℕ :=
  AEm f ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p)

theorem concorda_de_mem_extensoes {L : List (Fin n)} {x y : Fin n → Bool}
    (hy : y ∈ extensoes L x) : concordaFora L x y := by
  intro j hj
  change y ∈ Fintype.piFinset (valoresDasExtensoes L x) at hy
  have h := Fintype.mem_piFinset.mp hy j
  simpa [valoresDasExtensoes, hj] using h

/-- Fora dos casos inativos, a normalização preserva a falha em toda extensão da leitura. -/
theorem falhaDaClausula_eq_normalizada (C : Clausula n) (L : List (Fin n))
    (x y : Fin n → Bool) (hxy : concordaFora L x y) :
    falhaDaClausula C y = falhaNormalizada C L x y := by
  by_cases hr : letraLidaSatisfaz C L x = true
  · obtain ⟨l, hlC, hlL, hlx⟩ := (letraLidaSatisfaz_eq_true C L x).mp hr
    have hly : l.vale y = true := by
      have hyx := hxy l.var hlL
      simpa [Literal.vale, hyx] using hlx
    have hs : satisfeita C y = true := List.any_eq_true.mpr ⟨l, hlC, hly⟩
    simp [falhaNormalizada, clausulaAtiva, hr, falhaDaClausula, hs]
  · by_cases hc : complementoLivre C L = true
    · obtain ⟨l, hlC, m, hmC, hlL, hvar, hpos⟩ := (complementoLivre_eq_true C L).mp hc
      have hbool : ∀ a b c : Bool, b ≠ c → (a == b) = true ∨ (a == c) = true := by decide
      have hval : (y l.var == l.pos) = true ∨ (y m.var == m.pos) = true := by
        rw [← hvar]
        exact hbool _ _ _ hpos
      have hs : satisfeita C y = true := by
        apply List.any_eq_true.mpr
        rcases hval with h | h
        · exact ⟨l, hlC, h⟩
        · exact ⟨m, hmC, h⟩
      simp [falhaNormalizada, clausulaAtiva, hc, falhaDaClausula, hs]
    · have ha : clausulaAtiva C L x = true := by
        simp [clausulaAtiva, hr, hc]
      rw [falhaNormalizada, if_pos ha]
      unfold falhaDaClausula
      have hs : satisfeita C y = satisfeita (literaisLivres C L) y := by
        apply Bool.eq_iff_iff.mpr
        constructor
        · intro h
          obtain ⟨l, hlC, hly⟩ := List.any_eq_true.mp h
          apply List.any_eq_true.mpr
          by_cases hlL : l.var ∈ L
          · exact ⟨l, List.mem_dedup.mpr (List.mem_filter.mpr ⟨hlC, by simpa using hlL⟩), hly⟩
          · have hlx : l.vale x = true := by
              have hyx := hxy l.var hlL
              simpa [Literal.vale, hyx] using hly
            have hrt : letraLidaSatisfaz C L x = true :=
              (letraLidaSatisfaz_eq_true C L x).mpr ⟨l, hlC, hlL, hlx⟩
            exact False.elim (hr hrt)
        · intro h
          obtain ⟨l, hl, hly⟩ := List.any_eq_true.mp h
          have hlC : l ∈ C := (List.mem_filter.mp (List.mem_dedup.mp hl)).1
          exact List.any_eq_true.mpr ⟨l, hlC, hly⟩
      rw [hs]

/-- A normalização não altera a esperança uniforme da falha. -/
theorem espLivre_falha_eq_normalizada (C : Clausula n) (L : List (Fin n))
    (hL : L.Nodup) (x : Fin n → Bool) :
    espLivre viesUniforme (falhaDaClausula C) L x =
      espLivre viesUniforme (falhaNormalizada C L x) L x := by
  rw [espLivre_eq_media_extensoes _ L hL x, espLivre_eq_media_extensoes _ L hL x]
  apply congrArg (fun s : ℝ => s / ((extensoes L x).card : ℝ))
  apply Finset.sum_congr rfl
  intro y hy
  exact falhaDaClausula_eq_normalizada C L x y (concorda_de_mem_extensoes hy)

/-- Sem complementares livres, a deduplicação de pares torna as variáveis distintas. -/
theorem nodup_variaveis_dos_literaisLivres (C : Clausula n) (L : List (Fin n))
    (hc : complementoLivre C L = false) :
    ((literaisLivres C L).map Literal.var).Nodup := by
  apply List.Nodup.map_on _ (List.nodup_dedup _)
  intro l hl m hm hvar
  have hl' := List.mem_filter.mp (List.mem_dedup.mp hl)
  have hm' := List.mem_filter.mp (List.mem_dedup.mp hm)
  by_cases hpos : l.pos = m.pos
  · cases l
    cases m
    simp_all
  · have hct : complementoLivre C L = true :=
      (complementoLivre_eq_true C L).mpr
        ⟨l, hl'.1, m, hm'.1, by simpa using hl'.2, hvar, hpos⟩
    rw [hc] at hct
    contradiction

theorem filter_literaisLivres (C : Clausula n) (L : List (Fin n)) :
    (literaisLivres C L).filter (fun l => l.var ∈ L) = literaisLivres C L := by
  apply List.filter_eq_self.mpr
  intro l hl
  exact (List.mem_filter.mp (List.mem_dedup.mp hl)).2

theorem letraLidaSatisfaz_literaisLivres (C : Clausula n) (L : List (Fin n))
    (x : Fin n → Bool) : letraLidaSatisfaz (literaisLivres C L) L x = false := by
  rw [Bool.eq_false_iff]
  intro h
  obtain ⟨l, hl, hlL, _⟩ := (letraLidaSatisfaz_eq_true _ L x).mp h
  have hfree : l.var ∈ L := by
    simpa using (List.mem_filter.mp (List.mem_dedup.mp hl)).2
  exact hlL hfree

theorem length_literaisLivres_eq (C : Clausula n) (L : List (Fin n))
    (hc : complementoLivre C L = false) :
    (literaisLivres C L).length = (variaveisLivres C L).length := by
  unfold variaveisLivres
  rw [(nodup_variaveis_dos_literaisLivres C L hc).dedup, List.length_map]

theorem variaveisLivres_length_le (C : Clausula n) (L : List (Fin n)) :
    (variaveisLivres C L).length ≤ n := by
  simpa [variaveisLivres] using
    (List.nodup_dedup ((literaisLivres C L).map Literal.var)).length_le_card

/-- A identidade racional `2⁻ᵏ = 2^(n-k) / 2^n` para `k ≤ n`. -/
theorem inverso_potencia_dois_eq_div (n k : ℕ) (hk : k ≤ n) :
    ((2 : ℝ) ^ k)⁻¹ = ((2 ^ (n - k) : ℕ) : ℝ) / ((2 ^ n : ℕ) : ℝ) := by
  simp only [Nat.cast_pow, Nat.cast_ofNat]
  have hpow : (2 : ℝ) ^ n = (2 : ℝ) ^ (n - k) * (2 : ℝ) ^ k := by
    rw [← pow_add, Nat.sub_add_cancel hk]
  rw [hpow]
  have hk0 : (2 : ℝ) ^ k ≠ 0 := by positivity
  field_simp

/-- A esperança de cada cláusula é sua contribuição natural sobre `2^n`. -/
theorem a_contribuicao_da_clausula (C : Clausula n) (L : List (Fin n))
    (hL : L.Nodup) (x : Fin n → Bool) :
    espLivre viesUniforme (falhaDaClausula C) L x =
      (contribuicaoDaClausula C L x : ℝ) / ((2 ^ n : ℕ) : ℝ) := by
  rw [espLivre_falha_eq_normalizada C L hL x]
  by_cases ha : clausulaAtiva C L x = true
  · have hboth : letraLidaSatisfaz C L x = false ∧ complementoLivre C L = false := by
      simpa [clausulaAtiva] using ha
    have hnorm : falhaNormalizada C L x = falhaDaClausula (literaisLivres C L) := by
      funext y
      simp [falhaNormalizada, ha]
    rw [hnorm]
    change espLivre viesUniforme
      (fun y => if satisfeita (literaisLivres C L) y = true then (0 : ℝ) else 1) L x = _
    have hk : ((literaisLivres C L).filter (fun l => l.var ∈ L)).length =
        (variaveisLivres C L).length := by
      rw [filter_literaisLivres]
      exact length_literaisLivres_eq C L hboth.2
    rw [a_falha_no_vies_uniforme _ (nodup_variaveis_dos_literaisLivres C L hboth.2)
      L hL x _ hk, letraLidaSatisfaz_literaisLivres]
    simp only [Bool.false_eq_true, ↓reduceIte]
    rw [contribuicaoDaClausula, if_pos ha]
    exact inverso_potencia_dois_eq_div n _ (variaveisLivres_length_le C L)
  · have hnorm : falhaNormalizada C L x = fun _ => (0 : ℝ) := by
      funext y
      simp [falhaNormalizada, ha]
    rw [hnorm, a_esperanca_de_zero]
    simp [contribuicaoDaClausula, ha]

/-- A contribuição cláusula a cláusula escrita diretamente sobre a fórmula crua. -/
theorem a_contribuicao_da_clausula_crua (f : FormulaCrua) (C : List (ℕ × Bool))
    (L : List (Fin (nomesDaFita f))) (hL : L.Nodup) (x : Fin (nomesDaFita f) → Bool) :
    espLivre viesUniforme (falhaDaClausula (paraClausula f C)) L x =
      (contribuicaoDaClausulaCrua f C L x : ℝ) / ((2 ^ nomesDaFita f : ℕ) : ℝ) :=
  a_contribuicao_da_clausula _ L hL x

theorem soma_div_comum (f : FormulaCrua) (g : List (ℕ × Bool) → ℕ) (d : ℝ) :
    (f.map fun C => (g C : ℝ) / d).sum = (((f.map g).sum : ℕ) : ℝ) / d := by
  induction f with
  | nil => simp
  | cons C f ih => simp [ih, add_div]

/-- A fração diádica para qualquer lista livre sem repetições e qualquer leitura. -/
theorem a_fracao_diadica_em_lista (f : FormulaCrua) (L : List (Fin (nomesDaFita f)))
    (hL : L.Nodup) (x : Fin (nomesDaFita f) → Bool) :
    espLivre viesUniforme (fun y => (custoCNF (paraCNF f) y : ℝ)) L x =
      (AEm f L x : ℝ) / ((2 ^ nomesDaFita f : ℕ) : ℝ) := by
  rw [a_esperanca_do_custo_compoe_clausula_a_clausula]
  rw [show paraCNF f = f.map (paraClausula f) from rfl, List.map_map]
  simp only [Function.comp_def]
  have hmap : ∀ C ∈ f,
      espLivre viesUniforme
          (fun y => if satisfeita (paraClausula f C) y = true then (0 : ℝ) else 1) L x =
        (contribuicaoDaClausulaCrua f C L x : ℝ) / ((2 ^ nomesDaFita f : ℕ) : ℝ) := by
    intro C _
    exact a_contribuicao_da_clausula_crua f C L hL x
  rw [List.map_congr_left hmap]
  exact soma_div_comum f (fun C => contribuicaoDaClausulaCrua f C L x) _

/-- A fração diádica exata no prefixo, inclusive quando `p.length > nomesDaFita f`. -/
theorem a_fracao_diadica_do_custo (f : FormulaCrua) (p : List Bool) :
    espLivre viesUniforme (fun y => (custoCNF (paraCNF f) y : ℝ))
        ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p) =
      (A f p : ℝ) / ((2 ^ nomesDaFita f : ℕ) : ℝ) := by
  apply a_fracao_diadica_em_lista
  exact (List.drop_sublist p.length (List.finRange (nomesDaFita f))).nodup
    (List.nodup_finRange (nomesDaFita f))

/-- Se o numerador é menor que `2^n`, a esperança condicional do custo é baixa. -/
theorem a_baixa_esperanca_da_fracao (f : FormulaCrua) (p : List Bool)
    (hA : A f p < 2 ^ nomesDaFita f) :
    BaixaEsperanca viesUniforme (paraCNF f)
      ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p) := by
  unfold BaixaEsperanca
  rw [a_fracao_diadica_do_custo]
  apply (div_lt_one (by positivity)).mpr
  exact_mod_cast hA

/-- Sob a mesma cota natural, a testemunha funcional existente satisfaz a CNF. -/
theorem a_testemunha_da_fracao_diadica (f : FormulaCrua) (p : List Bool)
    (hA : A f p < 2 ^ nomesDaFita f) :
    custoCNF (paraCNF f)
      (testemunhaDaBaixaEsperanca viesUniforme (paraCNF f)
        ((List.finRange (nomesDaFita f)).drop p.length) (atribuicaoDosBits p)) = 0 := by
  apply a_testemunha_funcional_da_baixa_esperanca
  · intro i
    constructor <;> norm_num [viesUniforme]
  · exact a_baixa_esperanca_da_fracao f p hA

#print axioms a_contribuicao_da_clausula_crua
#print axioms a_fracao_diadica_do_custo
#print axioms a_testemunha_da_fracao_diadica

end TGLExt.Kimi.AFracaoDiadicaDoCusto
