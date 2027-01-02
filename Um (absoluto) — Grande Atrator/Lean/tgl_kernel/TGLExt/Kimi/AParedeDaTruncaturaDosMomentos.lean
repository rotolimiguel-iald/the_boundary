import TGLExt.Kimi.ASuporteDosMomentos

set_option autoImplicit false

/-!
# A parede exata da truncatura dos momentos

Para cada `m`, consideramos as `m` cláusulas unitárias negativas `[(i, false)]`, uma para cada
variável `i : Fin m`. O único Nome é a palavra toda falsa. Na palavra toda verdadeira, portanto,
o indicador do Nome é zero quando `m > 0`, enquanto toda falha conjunta vale um.

Assim, a truncatura no grau `d` é a soma binomial alternada
`∑ j = 0, ..., d, (-1)^j * choose m j`. Para `d < m`, essa soma é
`(-1)^d * choose (m - 1) d`, logo não é zero. Toda truncatura própria difere do indicador na palavra
toda verdadeira; a altura completa, ao contrário, coincide com ele pela torre já demonstrada.

O caso `m = 0` não tem truncatura própria: a fórmula vazia é satisfeita pela única palavra. A parede
abaixo não afirma nada sobre outros estimadores ou outras medidas, não é um resultado `AFronteira`
e não prova `P ≠ NP`.
-/

noncomputable section

namespace TGLExt.Kimi.AParedeDaTruncaturaDosMomentos

open TGLExt TGLExt.TraducaoTuring
open TGLExt.AEsperancaCondicionalEAOrdemFiel
open TGLExt.Kimi.AEsperancaDoPrimeiroMomento
open TGLExt.Kimi.ATorreDosMomentos

variable {m : ℕ}

/-- A cláusula unitária que exige que a variável `i` seja falsa. -/
def clausulaUnitariaNegativa (i : Fin m) : Clausula m :=
  [⟨i, false⟩]

/-- A fórmula com uma cláusula unitária negativa para cada variável. -/
def formulaUnitariasNegativas (m : ℕ) : CNF m :=
  (List.finRange m).map clausulaUnitariaNegativa

/-- A palavra em que todas as variáveis são verdadeiras. -/
def palavraTodaVerdadeira (m : ℕ) : Fin m → Bool :=
  fun _ => true

/-- A palavra em que todas as variáveis são falsas. -/
def palavraTodaFalsa (m : ℕ) : Fin m → Bool :=
  fun _ => false

/-- A mesma igualdade clássica de cláusulas usada na formulação da torre. -/
local instance decEqClausulaClassica (n : ℕ) : DecidableEq (Clausula n) := Classical.decEq _

/-- As cláusulas unitárias negativas de variáveis distintas são distintas. -/
theorem clausulaUnitariaNegativa_inj : Function.Injective (@clausulaUnitariaNegativa m) := by
  intro i j h
  have hm := congrArg (fun C : Clausula m => C.map Literal.var) h
  simpa [clausulaUnitariaNegativa] using hm

/-- Os membros da fórmula são exatamente as cláusulas unitárias negativas. -/
theorem mem_formulaUnitariasNegativas (C : Clausula m) :
    C ∈ formulaUnitariasNegativas m ↔ ∃ i, C = clausulaUnitariaNegativa i := by
  simp only [formulaUnitariasNegativas, List.mem_map, List.mem_finRange, true_and]
  constructor
  · rintro ⟨i, hi⟩
    exact ⟨i, hi.symm⟩
  · rintro ⟨i, rfl⟩
    exact ⟨i, rfl⟩

/-- A fórmula tem exatamente `m` cláusulas distintas. -/
theorem card_toFinset_formulaUnitariasNegativas (m : ℕ) :
    (formulaUnitariasNegativas m).toFinset.card = m := by
  have hnodup : (formulaUnitariasNegativas m).Nodup := by
    exact (List.nodup_finRange m).map clausulaUnitariaNegativa_inj
  rw [List.toFinset_card_of_nodup hnodup]
  simp [formulaUnitariasNegativas]

/-- Uma cláusula pertence ao `toFinset` exatamente quando é uma das unidades negativas. -/
theorem mem_toFinset_formulaUnitariasNegativas (C : Clausula m) :
    C ∈ (formulaUnitariasNegativas m).toFinset ↔ ∃ i, C = clausulaUnitariaNegativa i := by
  rw [List.mem_toFinset]
  exact mem_formulaUnitariasNegativas C

/-- Uma unidade negativa falha na palavra toda verdadeira. -/
theorem falha_clausulaUnitariaNegativa_na_palavraTodaVerdadeira (i : Fin m) :
    falhaDaClausula (clausulaUnitariaNegativa i) (palavraTodaVerdadeira m) = 1 := by
  simp [falhaDaClausula, clausulaUnitariaNegativa, satisfeita, Literal.vale,
    palavraTodaVerdadeira]

/-- Na palavra toda verdadeira, todo momento de toda subfamília vale um. -/
theorem momento_na_palavraTodaVerdadeira (D : Finset (Clausula m))
    (hD : D ⊆ (formulaUnitariasNegativas m).toFinset) :
    (∏ C ∈ D, falhaDaClausula C (palavraTodaVerdadeira m)) = 1 := by
  apply Finset.prod_eq_one
  intro C hCD
  obtain ⟨i, rfl⟩ := (mem_toFinset_formulaUnitariasNegativas C).mp (hD hCD)
  exact falha_clausulaUnitariaNegativa_na_palavraTodaVerdadeira i

/-- A palavra toda falsa satisfaz a fórmula. -/
theorem custo_na_palavraTodaFalsa (m : ℕ) :
    custoCNF (formulaUnitariasNegativas m) (palavraTodaFalsa m) = 0 := by
  apply (custoCNF_zero_sse _ _).mpr
  intro C hC
  obtain ⟨i, rfl⟩ := (mem_formulaUnitariasNegativas C).mp hC
  simp [clausulaUnitariaNegativa, satisfeita, Literal.vale, palavraTodaFalsa]

/-- A palavra toda falsa é o único Nome da fórmula. -/
theorem custo_zero_sse_palavraTodaFalsa (y : Fin m → Bool) :
    custoCNF (formulaUnitariasNegativas m) y = 0 ↔ y = palavraTodaFalsa m := by
  constructor
  · intro hy
    have hs := (custoCNF_zero_sse _ _).mp hy
    funext i
    have hi : clausulaUnitariaNegativa i ∈ formulaUnitariasNegativas m :=
      (mem_formulaUnitariasNegativas _).mpr ⟨i, rfl⟩
    have hsi := hs _ hi
    cases hyi : y i <;>
      simp [clausulaUnitariaNegativa, satisfeita, Literal.vale, hyi,
        palavraTodaFalsa] at hsi ⊢
  · intro hy
    rw [hy]
    exact custo_na_palavraTodaFalsa m

/-- Para `m > 0`, a palavra toda verdadeira não é um Nome e seu indicador é zero. -/
theorem indicador_na_palavraTodaVerdadeira (hm : 0 < m) :
    indicadorDoNome (formulaUnitariasNegativas m) (palavraTodaVerdadeira m) = 0 := by
  have hcusto : custoCNF (formulaUnitariasNegativas m) (palavraTodaVerdadeira m) ≠ 0 := by
    intro hc
    have hy := (custo_zero_sse_palavraTodaFalsa (palavraTodaVerdadeira m)).mp hc
    have hi := congrFun hy ⟨0, hm⟩
    simp [palavraTodaVerdadeira, palavraTodaFalsa] at hi
  simp [indicadorDoNome, hcusto]

/-- A soma binomial alternada até o grau `d`, em qualquer anel comutativo. -/
def somaBinomialAlternada (R : Type*) [CommRing R] (m d : ℕ) : R :=
  ∑ j ∈ Finset.range (d + 1), (-1 : R) ^ j * (m.choose j : R)

/-- A truncatura da torre de momentos até o grau `d`. -/
def truncaturaDaTorre (p : Fin m → ℝ) (φ : CNF m) (L : List (Fin m))
    (x : Fin m → Bool) (d : ℕ) : ℝ :=
  ∑ j ∈ Finset.range (d + 1),
    ∑ D ∈ Finset.powersetCard j φ.toFinset,
      (-1 : ℝ) ^ j * espLivre p (fun y => ∏ C ∈ D, falhaDaClausula C y) L x

/-- Sem letras livres, a truncatura da família é exatamente a soma binomial alternada. -/
theorem a_truncatura_da_familia_e_a_soma_binomial (p : Fin m → ℝ) (d : ℕ) :
    truncaturaDaTorre p (formulaUnitariasNegativas m) [] (palavraTodaVerdadeira m) d =
      somaBinomialAlternada ℝ m d := by
  unfold truncaturaDaTorre somaBinomialAlternada
  apply Finset.sum_congr rfl
  intro j _
  calc
    (∑ D ∈ Finset.powersetCard j (formulaUnitariasNegativas m).toFinset,
        (-1 : ℝ) ^ j *
          espLivre p (fun y => ∏ C ∈ D, falhaDaClausula C y) []
            (palavraTodaVerdadeira m)) =
        ∑ D ∈ Finset.powersetCard j (formulaUnitariasNegativas m).toFinset,
          (-1 : ℝ) ^ j := by
      apply Finset.sum_congr rfl
      intro D hD
      rw [espLivre_nil, momento_na_palavraTodaVerdadeira D
        (Finset.mem_powersetCard.mp hD).1, mul_one]
    _ = (-1 : ℝ) ^ j * (m.choose j : ℝ) := by
      simp [Finset.card_powersetCard, card_toFinset_formulaUnitariasNegativas, mul_comm]

/-- Identidade exata da soma binomial alternada própria. -/
theorem a_identidade_binomial_alternada {R : Type*} [CommRing R] (m d : ℕ) (h : d < m) :
    somaBinomialAlternada R m d = (-1 : R) ^ d * ((m - 1).choose d : R) := by
  induction d generalizing m with
  | zero => simp [somaBinomialAlternada]
  | succ d ih =>
      obtain ⟨k, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (by omega : m ≠ 0)
      rw [somaBinomialAlternada, Finset.sum_range_succ]
      have hi := ih (k + 1) (by omega)
      unfold somaBinomialAlternada at hi
      rw [hi]
      simp only [Nat.add_sub_cancel, pow_succ, Nat.choose_succ_succ]
      push_cast
      ring

/-- Cada soma binomial alternada própria é não nula nos reais. -/
theorem a_soma_binomial_alternada_propria_nao_nula (m d : ℕ) (h : d < m) :
    somaBinomialAlternada ℝ m d ≠ 0 := by
  rw [a_identidade_binomial_alternada (R := ℝ) m d h]
  apply mul_ne_zero
  · exact pow_ne_zero d (by norm_num : (-1 : ℝ) ≠ 0)
  · exact_mod_cast (Nat.choose_pos (by omega : d ≤ m - 1)).ne'

/-- A altura completa da torre é a esperança do indicador; aqui não há adaptador pendente. -/
theorem a_altura_completa_e_a_esperanca_do_indicador (p : Fin m → ℝ) :
    truncaturaDaTorre p (formulaUnitariasNegativas m) [] (palavraTodaVerdadeira m) m =
      espLivre p (indicadorDoNome (formulaUnitariasNegativas m)) []
        (palavraTodaVerdadeira m) := by
  symm
  simpa only [truncaturaDaTorre, card_toFinset_formulaUnitariasNegativas] using
    (a_esperanca_do_indicador_por_cardinalidade p (formulaUnitariasNegativas m) []
      (palavraTodaVerdadeira m))

/-- A soma completa é o indicador do Nome na palavra toda verdadeira, inclusive para `m = 0`. -/
theorem a_soma_completa_e_o_indicador (p : Fin m → ℝ) :
    somaBinomialAlternada ℝ m m =
      indicadorDoNome (formulaUnitariasNegativas m) (palavraTodaVerdadeira m) := by
  rw [← a_truncatura_da_familia_e_a_soma_binomial p m,
    a_altura_completa_e_a_esperanca_do_indicador, espLivre_nil]

/-- Toda truncatura própria difere do indicador na palavra toda verdadeira. -/
theorem a_truncatura_propria_difere_do_indicador (p : Fin m → ℝ) (d : ℕ) (h : d < m) :
    truncaturaDaTorre p (formulaUnitariasNegativas m) [] (palavraTodaVerdadeira m) d ≠
      indicadorDoNome (formulaUnitariasNegativas m) (palavraTodaVerdadeira m) := by
  rw [a_truncatura_da_familia_e_a_soma_binomial,
    indicador_na_palavraTodaVerdadeira (by omega : 0 < m)]
  exact a_soma_binomial_alternada_propria_nao_nula m d h

/-- A parede exata: todas as alturas próprias falham, e a altura completa é exata. -/
theorem a_parede_da_truncatura_dos_momentos (p : Fin m → ℝ) :
    (∀ d, d < m →
      truncaturaDaTorre p (formulaUnitariasNegativas m) [] (palavraTodaVerdadeira m) d ≠
        indicadorDoNome (formulaUnitariasNegativas m) (palavraTodaVerdadeira m)) ∧
    truncaturaDaTorre p (formulaUnitariasNegativas m) [] (palavraTodaVerdadeira m) m =
      indicadorDoNome (formulaUnitariasNegativas m) (palavraTodaVerdadeira m) := by
  refine ⟨fun d hd => a_truncatura_propria_difere_do_indicador p d hd, ?_⟩
  rw [a_truncatura_da_familia_e_a_soma_binomial, a_soma_completa_e_o_indicador p]

-- Instâncias inteiras computáveis: os três primeiros casos conferem sinais e valores não nulos.
example : somaBinomialAlternada ℤ 1 0 = 1 := by decide
example : somaBinomialAlternada ℤ 1 0 ≠ 0 := by decide
example : somaBinomialAlternada ℤ 2 0 = 1 := by decide
example : somaBinomialAlternada ℤ 2 1 = -1 := by decide
example : somaBinomialAlternada ℤ 2 1 ≠ 0 := by decide
example : somaBinomialAlternada ℤ 3 0 = 1 := by decide
example : somaBinomialAlternada ℤ 3 1 = -2 := by decide
example : somaBinomialAlternada ℤ 3 2 = 1 := by decide
example : somaBinomialAlternada ℤ 3 2 ≠ 0 := by decide

-- As alturas completas desses três casos são zero, como exige o indicador na palavra lida.
example : somaBinomialAlternada ℤ 1 1 = 0 := by decide
example : somaBinomialAlternada ℤ 2 2 = 0 := by decide
example : somaBinomialAlternada ℤ 3 3 = 0 := by decide

#print axioms a_truncatura_da_familia_e_a_soma_binomial
#print axioms a_identidade_binomial_alternada
#print axioms a_parede_da_truncatura_dos_momentos

end TGLExt.Kimi.AParedeDaTruncaturaDosMomentos
