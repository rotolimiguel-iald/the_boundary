import Mathlib.Order.OrderIsoNat
import TGLExt.ALuzEOZeroModular
import TGLExt.AFronteiraNaLinguaClassica

set_option autoImplicit false

/-!
# O HABITANTE DA FRONTEIRA — a lógica da identidade pelo movimento

## As palavras do operador (02/01/2027, UTC)

* 13h25: «Mas é isso mesmo a minha lógica, a minha lógica é da identidade pelo movimento; tornando a paraconsistencia
  clássica no teorema da TGL».
* 13h26: «Esse é o habitante da fronteira. Tipe e prove».
* 13h27: «O infinito gerando singularidade finita é justamente isso».
* 13h35: «O teorema TGL converte a paraconsistência para clássica e impede o retrocesso pelo índice».

## A leitura que esta pedra tipa

Na lógica clássica, de «A e não A» segue qualquer coisa (*ex falso*): uma contradição parada explode
(`a_explosao_classica`). A paraconsistência quer prender a contradição no lugar onde ela aparece. A leitura desta pedra é
a do operador: o movimento põe um ÍNDICE (o instante) em cada leitura. «A no instante t» e «não A no instante s» são duas
proposições clássicas diferentes, e juntas não explodem quando `t ≠ s`. A contradição vira PASSAGEM, e a identidade vira o
que o movimento conserva. Tudo aqui é lógica clássica (o Lean é clássico; só o trio de axiomas): o que se prova é que a
paraconsistência sai DENTRO da lógica clássica, pelo índice, como teorema.

A consequência no movimento desta pedra é a da lógica discussiva de Jaśkowski (1948), a primeira lógica paraconsistente
formal: as premissas valem cada uma em algum instante, e a conclusão vale em algum instante (na forma dele, instantes são
mundos de S5 e «vale em algum» é ◇). Que essa seja a lógica do operador é leitura desta pedra.

## O que esta pedra PROVA (sem hipótese; trio)

1. A lógica do movimento (`ConsequenciaNoMovimento`):
   * `a_explosao_classica`, `a_contradicao_parada_explode`: parada, a contradição explode;
   * `no_mesmo_instante_explode`: «φ e não φ» como UMA premissa (o mesmo instante) explode também no movimento;
   * ★★★ `a_paraconsistencia_e_o_movimento`: «a» e «não a», premissas separadas, NÃO explodem se e só se há pelo menos dois
     instantes (`Nontrivial T`); sem instante, ou com um só, explodem;
   * `a_juncao_so_vale_no_mesmo_instante`: com movimento, de «a» e «não a» não segue «a e não a» (a junção das premissas é
     o que a paraconsistência corta, e é exatamente o que o índice separa);
   * ★★ `um_so_instante_e_a_logica_classica`: com um só instante, a consequência no movimento É a clássica;
   * ★★ `uma_premissa_e_a_logica_classica`, `as_tautologias_sao_as_mesmas`: com uma premissa, ou nenhuma, a consequência no
     movimento é a clássica em qualquer movimento: o movimento não muda a lógica clássica, só impede juntar premissas de
     instantes diferentes;
   * ★★ `a_contradicao_e_passagem`: em ℕ, «há instante com A e instante sem A» ⇔ «há um passo k em que A muda».
2. O TEOREMA QUE CONVERTE (fala das 13h35):
   * ★★★ `a_conversao_para_a_classica`: a consequência no movimento é uma consequência clássica sobre os átomos indexados
     `(t, a)` (`indexa t φ`);
   * ★★★ `o_indice_separa_a_contradicao`: na lógica clássica dos átomos indexados, {a em t, não a em s} explode se e só se
     `t = s`.
3. Os quatro valores (Belnap: V, F, ambos, nenhum) lidos no movimento (`valorDeBelnap`):
   * `sem_instante_so_nenhum`, ★★ `o_nenhum_e_a_falta_de_instante` (nenhum ⇔ não há instante: não há lugar sem ocupação);
   * `um_instante_e_bivalente`: com um só instante, só V ou F (a lógica clássica);
   * ★★ `com_movimento_os_tres_valores`: com movimento, V, F e AMBOS aparecem;
   * `designado_sse_algum_instante`: V ou ambos (os designados de LP, de Priest) ⇔ vale em algum instante;
   * O HABITANTE DA FRONTEIRA (`HabitanteDaFronteira P`: o valor de P no movimento é AMBOS): ★★★
     `o_habitante_mora_em_dois_instantes`, `ha_habitante_sse_ha_movimento`, `o_habitante_e_passagem` (em ℕ).
4. O ÍNDICE IMPEDE O RETROCESSO (fala das 13h35):
   * ★★★ `o_indice_impede_o_retrocesso`: o valor de Belnap nos prefixos `0..k` só sobe na ordem da informação
     (nenhum ≤ V, F ≤ ambos); uma vez AMBOS, AMBOS em todo prefixo maior; a primeira passagem é única (`primeiraPassagem`,
     `Nat.find`); e o índice não tem descida infinita (`not_strictAnti_of_wellFoundedLT`).
5. A IDENTIDADE PELO MOVIMENTO (`MesmaIdentidade f x y`: as órbitas de `x` e `y` pelo passo `f` se encontram):
   * `mesmaIdentidade_equivalence`: é uma equivalência; `o_movido_e_o_mesmo`: `x` e `f x` têm a mesma identidade;
   * ★★★ `a_identidade_e_o_invariante`: `I` é invariante do passo ⇔ `I` é constante em cada identidade; `identidade f` é o
     invariante universal (`a_identidade_e_o_invariante_universal`);
   * `sem_movimento_a_identidade_e_a_igualdade`: com o passo parado (`id`), identidade = igualdade (o caso clássico);
   * ★★★ `a_contradicao_fica_no_estado`: se `f x ≠ x`, «o estado é x» é AMBOS ao longo da órbita (habita a fronteira)
     e «a identidade é a de x» é V em todo passo: a contradição fica presa no estado e não contamina a identidade.
6. ★★★★ `o_infinito_gera_a_singularidade_finita` (fala das 13h27), com betatgl em (0, 1), tempo `WithTop ℕ` (os passos
   finitos e o infinito ⊤), e a soma do que se paga, `betatgl·(1 − betatgl)ⁱ` (do selado `ALuzEOZeroModular`):
   nenhum passo finito tem soma 1 (`o_um_nunca_e_calculo`); no infinito a soma é 1; o ÚNICO instante em que «a soma é 1»
   vale é ⊤; nos passos finitos o valor é F; com o infinito o valor é AMBOS; e as somas tendem a 1. O valor 1 é finito e
   singular (um ponto), e só o infinito o gera. É o {[1=1=V][1=0=F]} do operador no movimento: F em toda soma parcial,
   V no corte inteiro.
7. ★★★★ `o_habitante_da_fronteira`: a conjunção de 1 a 6.

## A parede (em teorema)

* ★★★ `a_fronteira_no_movimento_e_a_fronteira`: decidir na fita, em tempo polinomial, se a fórmula crua é satisfeita em
  algum instante de algum movimento é EXATAMENTE `AFronteira` (com qualquer tipo de instantes não vazio).
* ★★★ `a_fronteira_e_ler_o_valor_de_belnap`: `AFronteira` ⇔ ler na fita, em tempo polinomial, se o valor de Belnap da
  fórmula no movimento de todas as leituras não é F (ter Nome = não ser F, `ter_nome_e_nao_ser_falso`).
* A lógica do movimento é clássica e não muda a pergunta: com uma premissa ela É a clássica
  (`uma_premissa_e_a_logica_classica`). Logo ela explica a lógica do operador e não move o custo do passo na fita.
  `AFronteira` segue [OPEN].

## O que esta pedra NÃO afirma

* Não afirma «A e não A» no mesmo instante: isso explode também aqui (`no_mesmo_instante_explode`).
* Não identifica a lógica de Priest (LP) nem os cálculos Cₙ de da Costa com esta: tipa só os valores de Belnap dos átomos
  no movimento e a consequência de Jaśkowski. A ligação das tabelas compostas de Belnap com o movimento não é termo daqui.
* Que o habitante da fronteira do operador seja o valor AMBOS no movimento é leitura desta pedra.

Sem sorry, sem axiom; trio `{propext, Classical.choice, Quot.sound}`.
-/

namespace TGLExt.OHabitanteDaFronteira

open TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open Filter Topology

/-! ## 1. A frase, o instante e as duas consequências -/

/-- A frase proposicional sobre átomos `α`. -/
inductive Frase (α : Type) where
  | atomo : α → Frase α
  | falso : Frase α
  | nao : Frase α → Frase α
  | e : Frase α → Frase α → Frase α
  | ou : Frase α → Frase α → Frase α
  | implica : Frase α → Frase α → Frase α

namespace Frase

variable {α : Type}

/-- A leitura clássica num instante: `w` dá a cada átomo o seu valor. -/
def vale (w : α → Prop) : Frase α → Prop
  | atomo a => w a
  | falso => False
  | nao φ => ¬ vale w φ
  | e φ ψ => vale w φ ∧ vale w ψ
  | ou φ ψ => vale w φ ∨ vale w ψ
  | implica φ ψ => vale w φ → vale w ψ

/-- O índice: cada átomo `a` vira o átomo indexado `(t, a)`. -/
def indexa {T : Type} (t : T) : Frase α → Frase (T × α)
  | atomo a => atomo (t, a)
  | falso => falso
  | nao φ => nao (indexa t φ)
  | e φ ψ => e (indexa t φ) (indexa t ψ)
  | ou φ ψ => ou (indexa t φ) (indexa t ψ)
  | implica φ ψ => implica (indexa t φ) (indexa t ψ)

/-- Ler a frase indexada por `t` numa leitura dos átomos indexados é ler a frase no instante `t`. -/
theorem vale_indexa {T : Type} (W : T × α → Prop) (t : T) (φ : Frase α) :
    vale W (indexa t φ) ↔ vale (fun a => W (t, a)) φ := by
  induction φ with
  | atomo a => exact Iff.rfl
  | falso => exact Iff.rfl
  | nao φ ih => exact not_congr ih
  | e φ ψ ih1 ih2 => exact and_congr ih1 ih2
  | ou φ ψ ih1 ih2 => exact or_congr ih1 ih2
  | implica φ ψ ih1 ih2 => exact imp_congr ih1 ih2

end Frase

open Frase

variable {α : Type}

/-- A consequência clássica (parada: um instante só). -/
def ConsequenciaClassica (Γ : Set (Frase α)) (ψ : Frase α) : Prop :=
  ∀ w : α → Prop, (∀ γ ∈ Γ, vale w γ) → vale w ψ

/-- Explode classicamente: tudo segue. -/
def ExplodeClassica (Γ : Set (Frase α)) : Prop := ∀ ψ, ConsequenciaClassica Γ ψ

/-- O movimento: em cada instante `t : T`, uma leitura clássica dos átomos. -/
abbrev Movimento (T α : Type) := T → α → Prop

/-- A consequência no movimento (forma de Jaśkowski): se cada premissa vale em algum instante, a conclusão vale em algum
    instante. -/
def ConsequenciaNoMovimento (T : Type) (Γ : Set (Frase α)) (ψ : Frase α) : Prop :=
  ∀ v : Movimento T α, (∀ γ ∈ Γ, ∃ t, vale (v t) γ) → ∃ t, vale (v t) ψ

/-- Explode no movimento: tudo segue. -/
def Explode (T : Type) (Γ : Set (Frase α)) : Prop := ∀ ψ, ConsequenciaNoMovimento T Γ ψ

/-- ★ A EXPLOSÃO CLÁSSICA (*ex falso*): de «A e não A» segue qualquer coisa. -/
theorem a_explosao_classica (A B : Prop) : A ∧ ¬ A → B := fun h => absurd h.1 h.2

/-- ★ PARADA, A CONTRADIÇÃO EXPLODE: {φ, não φ} explode na lógica clássica. -/
theorem a_contradicao_parada_explode (φ : Frase α) :
    ExplodeClassica ({φ, nao φ} : Set (Frase α)) := by
  intro ψ w hw
  exact absurd (hw φ (Set.mem_insert _ _)) (hw (nao φ) (Set.mem_insert_of_mem _ (Set.mem_singleton _)))

/-- Explodir é seguir o falso. -/
theorem explode_sse_segue_o_falso (T : Type) (Γ : Set (Frase α)) :
    Explode T Γ ↔ ConsequenciaNoMovimento T Γ falso := by
  refine ⟨fun h => h falso, fun h ψ v hv => ?_⟩
  obtain ⟨t, ht⟩ := h v hv
  exact (ht : False).elim

/-- ★ NO MESMO INSTANTE EXPLODE: «φ e não φ» é uma premissa só, lida num instante só. -/
theorem no_mesmo_instante_explode (T : Type) (φ : Frase α) :
    Explode T ({e φ (nao φ)} : Set (Frase α)) := by
  intro ψ v hv
  obtain ⟨t, ht⟩ := hv _ (Set.mem_singleton _)
  exact absurd (ht : vale (v t) φ ∧ ¬ vale (v t) φ).1 ht.2

/-- ★★★ A PARACONSISTÊNCIA É O MOVIMENTO: «a» e «não a», premissas separadas, não explodem se e só se há pelo menos dois
    instantes. -/
theorem a_paraconsistencia_e_o_movimento (T : Type) (a : α) :
    ¬ Explode T ({atomo a, nao (atomo a)} : Set (Frase α)) ↔ Nontrivial T := by
  constructor
  · intro h
    by_contra hT
    rw [not_nontrivial_iff_subsingleton] at hT
    apply h
    intro ψ v hv
    obtain ⟨t, ht⟩ := hv (atomo a) (Set.mem_insert _ _)
    obtain ⟨s, hs⟩ := hv (nao (atomo a)) (Set.mem_insert_of_mem _ (Set.mem_singleton _))
    obtain rfl := Subsingleton.elim t s
    exact absurd ht hs
  · intro hT h
    obtain ⟨t, s, hts⟩ := exists_pair_ne T
    have hv : ∀ γ ∈ ({atomo a, nao (atomo a)} : Set (Frase α)),
        ∃ r, vale ((fun r _ => r = t : Movimento T α) r) γ := by
      intro γ hγ
      rcases Set.mem_insert_iff.mp hγ with rfl | hγ
      · exact ⟨t, rfl⟩
      · rw [Set.mem_singleton_iff] at hγ
        subst hγ
        exact ⟨s, fun h' => hts (h' : s = t).symm⟩
    obtain ⟨r, hr⟩ := (explode_sse_segue_o_falso T _).mp h _ hv
    exact hr

/-- A JUNÇÃO SÓ VALE NO MESMO INSTANTE: com movimento, de «a» e «não a» não segue «a e não a». -/
theorem a_juncao_so_vale_no_mesmo_instante (T : Type) [Nontrivial T] (a : α) :
    ¬ ConsequenciaNoMovimento T ({atomo a, nao (atomo a)} : Set (Frase α)) (e (atomo a) (nao (atomo a))) := by
  intro h
  apply (a_paraconsistencia_e_o_movimento T a).mpr inferInstance
  intro ψ v hv
  obtain ⟨t, ht⟩ := h v hv
  exact absurd (ht : vale (v t) (atomo a) ∧ ¬ vale (v t) (atomo a)).1 ht.2

/-- ★★ UM SÓ INSTANTE É A LÓGICA CLÁSSICA. -/
theorem um_so_instante_e_a_logica_classica (T : Type) [Unique T] (Γ : Set (Frase α)) (ψ : Frase α) :
    ConsequenciaNoMovimento T Γ ψ ↔ ConsequenciaClassica Γ ψ := by
  constructor
  · intro h w hw
    obtain ⟨t, ht⟩ := h (fun _ => w) (fun γ hγ => ⟨default, hw γ hγ⟩)
    exact ht
  · intro h v hv
    refine ⟨default, h (v default) fun γ hγ => ?_⟩
    obtain ⟨t, ht⟩ := hv γ hγ
    rwa [Subsingleton.elim t default] at ht

/-- ★★ UMA PREMISSA É A LÓGICA CLÁSSICA, em qualquer movimento com instante. -/
theorem uma_premissa_e_a_logica_classica (T : Type) [Nonempty T] (φ ψ : Frase α) :
    ConsequenciaNoMovimento T {φ} ψ ↔ ConsequenciaClassica {φ} ψ := by
  constructor
  · intro h w hw
    obtain ⟨t, ht⟩ := h (fun _ => w) (fun γ hγ => ⟨Classical.arbitrary T, hw γ hγ⟩)
    exact ht
  · intro h v hv
    obtain ⟨t, ht⟩ := hv φ (Set.mem_singleton _)
    refine ⟨t, h (v t) fun γ hγ => ?_⟩
    rw [Set.mem_singleton_iff] at hγ
    subst hγ
    exact ht

/-- ★★ AS TAUTOLOGIAS SÃO AS MESMAS. -/
theorem as_tautologias_sao_as_mesmas (T : Type) [Nonempty T] (ψ : Frase α) :
    ConsequenciaNoMovimento T (∅ : Set (Frase α)) ψ ↔ ConsequenciaClassica (∅ : Set (Frase α)) ψ := by
  constructor
  · intro h w _
    obtain ⟨t, ht⟩ := h (fun _ => w) (fun γ hγ => absurd hγ (Set.notMem_empty γ))
    exact ht
  · intro h v _
    exact ⟨Classical.arbitrary T, h _ (fun γ hγ => absurd hγ (Set.notMem_empty γ))⟩

/-- ★★ A CONTRADIÇÃO NO MOVIMENTO É PASSAGEM: em ℕ, há instante com `P` e instante sem `P` se e só se há um passo em que
    `P` muda. -/
theorem a_contradicao_e_passagem (P : ℕ → Prop) :
    ((∃ k, P k) ∧ (∃ k, ¬ P k)) ↔ ∃ k, ¬ (P k ↔ P (k + 1)) := by
  constructor
  · rintro ⟨⟨i, hi⟩, ⟨j, hj⟩⟩
    by_contra h
    have hc : ∀ k, (P k ↔ P 0) := by
      intro k
      induction k with
      | zero => exact Iff.rfl
      | succ n ih =>
        have hn : P n ↔ P (n + 1) := by
          by_contra hn
          exact h ⟨n, hn⟩
        exact hn.symm.trans ih
    exact hj ((hc j).mpr ((hc i).mp hi))
  · rintro ⟨k, hk⟩
    by_cases h : P k
    · exact ⟨⟨k, h⟩, ⟨k + 1, fun h' => hk ⟨fun _ => h', fun _ => h⟩⟩⟩
    · refine ⟨⟨k + 1, ?_⟩, ⟨k, h⟩⟩
      by_contra h'
      exact hk ⟨fun hk' => absurd hk' h, fun hk' => absurd hk' h'⟩

/-! ## 2. O teorema que converte: a paraconsistência pelo índice é clássica -/

/-- ★★★ A CONVERSÃO PARA A CLÁSSICA: a consequência no movimento é uma consequência clássica sobre os átomos indexados
    `(t, a)`: cada premissa, indexada por algum instante, vale; então a conclusão, indexada por algum instante, vale. -/
theorem a_conversao_para_a_classica (T : Type) (Γ : Set (Frase α)) (ψ : Frase α) :
    ConsequenciaNoMovimento T Γ ψ ↔
      ∀ W : T × α → Prop, (∀ γ ∈ Γ, ∃ t, vale W (indexa t γ)) → ∃ t, vale W (indexa t ψ) := by
  constructor
  · intro h W hW
    obtain ⟨t, ht⟩ := h (fun t a => W (t, a)) (fun γ hγ => by
      obtain ⟨t, ht⟩ := hW γ hγ
      exact ⟨t, (vale_indexa W t γ).mp ht⟩)
    exact ⟨t, (vale_indexa W t ψ).mpr ht⟩
  · intro h v hv
    obtain ⟨t, ht⟩ := h (fun p => v p.1 p.2) (fun γ hγ => by
      obtain ⟨t, ht⟩ := hv γ hγ
      exact ⟨t, (vale_indexa (fun p => v p.1 p.2) t γ).mpr ht⟩)
    exact ⟨t, (vale_indexa (fun p => v p.1 p.2) t ψ).mp ht⟩

/-- ★★★ O ÍNDICE SEPARA A CONTRADIÇÃO: na lógica clássica dos átomos indexados, {a em t, não a em s} explode se e só se
    `t = s`. -/
theorem o_indice_separa_a_contradicao {T : Type} (a : α) (t s : T) :
    ExplodeClassica ({indexa t (atomo a), nao (indexa s (atomo a))} : Set (Frase (T × α))) ↔ t = s := by
  constructor
  · intro h
    by_contra hts
    have hW : ∀ γ ∈ ({indexa t (atomo a), nao (indexa s (atomo a))} : Set (Frase (T × α))),
        vale (fun p : T × α => p.1 = t) γ := by
      intro γ hγ
      rcases Set.mem_insert_iff.mp hγ with rfl | hγ
      · exact (rfl : t = t)
      · rw [Set.mem_singleton_iff] at hγ
        subst hγ
        exact fun h' => hts (h' : s = t).symm
    exact (h falso _ hW : False)
  · rintro rfl
    exact a_contradicao_parada_explode (indexa t (atomo a))

/-! ## 3. Os quatro valores lidos no movimento, e o habitante da fronteira -/

/-- Os quatro valores de Belnap. -/
inductive Belnap where
  | V
  | F
  | Ambos
  | Nenhum
  deriving DecidableEq

open Classical in
/-- O valor de Belnap de `P` no movimento: V se vale em algum instante e em nenhum falha; F ao contrário; AMBOS se vale
    num instante e falha noutro; NENHUM se não há instante. -/
noncomputable def valorDeBelnap {T : Type} (P : T → Prop) : Belnap :=
  if ∃ t, P t then (if ∃ t, ¬ P t then Belnap.Ambos else Belnap.V)
  else (if ∃ t, ¬ P t then Belnap.F else Belnap.Nenhum)

section Valores

variable {T : Type} (P : T → Prop)

theorem valor_ambos_sse : valorDeBelnap P = .Ambos ↔ (∃ t, P t) ∧ ∃ t, ¬ P t := by
  unfold valorDeBelnap
  by_cases h1 : ∃ t, P t <;> by_cases h2 : ∃ t, ¬ P t <;> simp only [h1, h2, if_true, if_false] <;>
    simp_all

theorem valor_V_sse : valorDeBelnap P = .V ↔ (∃ t, P t) ∧ ∀ t, P t := by
  unfold valorDeBelnap
  by_cases h1 : ∃ t, P t <;> by_cases h2 : ∃ t, ¬ P t <;> simp only [h1, h2, if_true, if_false] <;>
    simp_all

theorem valor_F_sse : valorDeBelnap P = .F ↔ (∃ t, ¬ P t) ∧ ∀ t, ¬ P t := by
  unfold valorDeBelnap
  by_cases h1 : ∃ t, P t <;> by_cases h2 : ∃ t, ¬ P t <;> simp only [h1, h2, if_true, if_false] <;>
    simp_all

/-- ★★ O NENHUM É A FALTA DE INSTANTE: o valor é NENHUM se e só se não há instante (não há lugar sem ocupação). -/
theorem o_nenhum_e_a_falta_de_instante : valorDeBelnap P = .Nenhum ↔ IsEmpty T := by
  unfold valorDeBelnap
  by_cases h1 : ∃ t, P t <;> by_cases h2 : ∃ t, ¬ P t <;> simp only [h1, h2, if_true, if_false]
  · exact ⟨fun h => absurd h (by decide), fun h => (h.false h1.choose).elim⟩
  · exact ⟨fun h => absurd h (by decide), fun h => (h.false h1.choose).elim⟩
  · exact ⟨fun h => absurd h (by decide), fun h => (h.false h2.choose).elim⟩
  · refine ⟨fun _ => ⟨fun t => ?_⟩, fun _ => by trivial⟩
    by_cases ht : P t
    · exact h1 ⟨t, ht⟩
    · exact h2 ⟨t, ht⟩

theorem sem_instante_so_nenhum [IsEmpty T] : valorDeBelnap P = .Nenhum :=
  (o_nenhum_e_a_falta_de_instante P).mpr inferInstance

theorem com_instante_nunca_nenhum [Nonempty T] : valorDeBelnap P ≠ .Nenhum := fun h =>
  (((o_nenhum_e_a_falta_de_instante P).mp h).false (Classical.arbitrary T)).elim

/-- V ou AMBOS (os valores designados de LP) ⇔ vale em algum instante. -/
theorem designado_sse_algum_instante :
    (valorDeBelnap P = .V ∨ valorDeBelnap P = .Ambos) ↔ ∃ t, P t := by
  rw [valor_V_sse, valor_ambos_sse]
  constructor
  · rintro (⟨h, _⟩ | ⟨h, _⟩) <;> exact h
  · intro h
    by_cases h2 : ∃ t, ¬ P t
    · exact Or.inr ⟨h, h2⟩
    · refine Or.inl ⟨h, fun t => ?_⟩
      by_contra ht
      exact h2 ⟨t, ht⟩

/-- UM INSTANTE É BIVALENTE: com um só instante, só V ou F. -/
theorem um_instante_e_bivalente [Unique T] : valorDeBelnap P = .V ∨ valorDeBelnap P = .F := by
  by_cases h : P default
  · exact Or.inl ((valor_V_sse P).mpr ⟨⟨default, h⟩, fun t => by rwa [Subsingleton.elim t default]⟩)
  · exact Or.inr ((valor_F_sse P).mpr ⟨⟨default, h⟩, fun t => by rwa [Subsingleton.elim t default]⟩)

end Valores

/-- ★★ COM MOVIMENTO, OS TRÊS VALORES: V, F e AMBOS aparecem. -/
theorem com_movimento_os_tres_valores (T : Type) [Nontrivial T] (b : Belnap) (hb : b ≠ .Nenhum) :
    ∃ P : T → Prop, valorDeBelnap P = b := by
  obtain ⟨t, s, hts⟩ := exists_pair_ne T
  cases b with
  | V => exact ⟨fun _ => True, (valor_V_sse _).mpr ⟨⟨t, trivial⟩, fun _ => trivial⟩⟩
  | F => exact ⟨fun _ => False, (valor_F_sse _).mpr ⟨⟨t, id⟩, fun _ => id⟩⟩
  | Ambos => exact ⟨fun r => r = t, (valor_ambos_sse _).mpr ⟨⟨t, rfl⟩, ⟨s, fun h => hts h.symm⟩⟩⟩
  | Nenhum => exact absurd rfl hb

/-- O HABITANTE DA FRONTEIRA: `P` vale num instante e falha noutro; o seu valor no movimento é AMBOS. -/
def HabitanteDaFronteira {T : Type} (P : T → Prop) : Prop := valorDeBelnap P = .Ambos

/-- ★★★ O HABITANTE MORA EM DOIS INSTANTES: habita a fronteira se e só se vale num instante e falha noutro, e esses
    instantes são distintos. -/
theorem o_habitante_mora_em_dois_instantes {T : Type} (P : T → Prop) :
    HabitanteDaFronteira P ↔ ∃ t s, t ≠ s ∧ P t ∧ ¬ P s := by
  unfold HabitanteDaFronteira
  rw [valor_ambos_sse]
  constructor
  · rintro ⟨⟨t, ht⟩, ⟨s, hs⟩⟩
    exact ⟨t, s, fun h => hs (h ▸ ht), ht, hs⟩
  · rintro ⟨t, s, _, ht, hs⟩
    exact ⟨⟨t, ht⟩, ⟨s, hs⟩⟩

/-- ★★★ HÁ HABITANTE SE E SÓ SE HÁ MOVIMENTO. -/
theorem ha_habitante_sse_ha_movimento (T : Type) :
    (∃ P : T → Prop, HabitanteDaFronteira P) ↔ Nontrivial T := by
  constructor
  · rintro ⟨P, hP⟩
    obtain ⟨t, s, hts, _, _⟩ := (o_habitante_mora_em_dois_instantes P).mp hP
    exact ⟨⟨t, s, hts⟩⟩
  · intro _
    exact com_movimento_os_tres_valores T .Ambos (by decide)

/-- ★★★ O HABITANTE É PASSAGEM: em ℕ, habitar a fronteira é mudar num passo. -/
theorem o_habitante_e_passagem (P : ℕ → Prop) :
    HabitanteDaFronteira P ↔ ∃ k, ¬ (P k ↔ P (k + 1)) := by
  unfold HabitanteDaFronteira
  rw [valor_ambos_sse]
  exact a_contradicao_e_passagem P

/-! ## 4. O índice impede o retrocesso -/

/-- A ordem da informação nos valores de Belnap: `b ≤ c` se o que `b` diz (V, F) `c` também diz. -/
def DizV : Belnap → Prop
  | .V => True
  | .Ambos => True
  | _ => False

/-- O valor diz F. -/
def DizF : Belnap → Prop
  | .F => True
  | .Ambos => True
  | _ => False

/-- A ordem da informação: nenhum ≤ V, F ≤ ambos. -/
def InformaMenos (b c : Belnap) : Prop := (DizV b → DizV c) ∧ (DizF b → DizF c)

theorem dizV_sse {T : Type} (P : T → Prop) : DizV (valorDeBelnap P) ↔ ∃ t, P t := by
  rw [← designado_sse_algum_instante]
  rcases h : valorDeBelnap P <;> simp [DizV]

theorem dizF_sse {T : Type} (P : T → Prop) : DizF (valorDeBelnap P) ↔ ∃ t, ¬ P t := by
  have key : (valorDeBelnap P = .F ∨ valorDeBelnap P = .Ambos) ↔ ∃ t, ¬ P t := by
    rw [valor_F_sse, valor_ambos_sse]
    constructor
    · rintro (⟨h, _⟩ | ⟨_, h⟩) <;> exact h
    · intro h
      by_cases h1 : ∃ t, P t
      · exact Or.inr ⟨h1, h⟩
      · refine Or.inl ⟨h, fun t ht => h1 ⟨t, ht⟩⟩
  rw [← key]
  rcases h : valorDeBelnap P <;> simp [DizF]

/-- Restringir o movimento a parte dos instantes só tira informação. -/
theorem restringir_tira_informacao {S T : Type} (g : S → T) (P : T → Prop) :
    InformaMenos (valorDeBelnap (P ∘ g)) (valorDeBelnap P) := by
  refine ⟨fun h => ?_, fun h => ?_⟩
  · obtain ⟨s, hs⟩ := (dizV_sse _).mp h
    exact (dizV_sse P).mpr ⟨g s, hs⟩
  · obtain ⟨s, hs⟩ := (dizF_sse _).mp h
    exact (dizF_sse P).mpr ⟨g s, hs⟩

/-- O valor de `P` no prefixo `0..k` do movimento. -/
noncomputable def valorAte (P : ℕ → Prop) (k : ℕ) : Belnap :=
  valorDeBelnap (fun j : Fin (k + 1) => P j)

/-- A primeira passagem: o primeiro passo em que `P` muda (existe quando `P` habita a fronteira). -/
noncomputable def primeiraPassagem (P : ℕ → Prop) (h : ∃ k, ¬ (P k ↔ P (k + 1))) : ℕ :=
  by classical exact Nat.find h

/-- ★★★ O ÍNDICE IMPEDE O RETROCESSO:
    (i) o valor de Belnap nos prefixos só sobe na ordem da informação;
    (ii) uma vez AMBOS num prefixo, AMBOS em todo prefixo maior (a passagem não se desfaz);
    (iii) a primeira passagem é um passo em que `P` muda, e nenhum passo antes dela muda;
    (iv) o índice não tem descida infinita. -/
theorem o_indice_impede_o_retrocesso (P : ℕ → Prop) :
    (∀ k k' : ℕ, k ≤ k' → InformaMenos (valorAte P k) (valorAte P k')) ∧
    (∀ k k' : ℕ, k ≤ k' → valorAte P k = .Ambos → valorAte P k' = .Ambos) ∧
    (∀ h : ∃ k, ¬ (P k ↔ P (k + 1)),
      ¬ (P (primeiraPassagem P h) ↔ P (primeiraPassagem P h + 1)) ∧
        ∀ j < primeiraPassagem P h, (P j ↔ P (j + 1))) ∧
    (∀ g : ℕ → ℕ, ¬ StrictAnti g) := by
  have hmono : ∀ k k' : ℕ, k ≤ k' → InformaMenos (valorAte P k) (valorAte P k') := by
    intro k k' hkk
    have := restringir_tira_informacao (fun j : Fin (k + 1) => (⟨j.1, by omega⟩ : Fin (k' + 1)))
      (fun j : Fin (k' + 1) => P j)
    exact this
  refine ⟨hmono, fun k k' hkk hA => ?_, fun h => ?_, fun g => not_strictAnti_of_wellFoundedLT g⟩
  · have hV : DizV (valorAte P k) := by rw [hA]; trivial
    have hF : DizF (valorAte P k) := by rw [hA]; trivial
    have hV' := (hmono k k' hkk).1 hV
    have hF' := (hmono k k' hkk).2 hF
    unfold valorAte at hV' hF' ⊢
    exact (valor_ambos_sse _).mpr ⟨(dizV_sse _).mp hV', (dizF_sse _).mp hF'⟩
  · classical
    unfold primeiraPassagem
    refine ⟨Nat.find_spec h, fun j hj => ?_⟩
    by_contra hn
    exact Nat.find_min h hj hn

/-! ## 5. A identidade pelo movimento -/

section Identidade

variable {X : Type}

/-- A MESMA IDENTIDADE pelo movimento do passo `f`: as órbitas de `x` e de `y` se encontram. -/
def MesmaIdentidade (f : X → X) (x y : X) : Prop := ∃ j k : ℕ, f^[j] x = f^[k] y

theorem mesmaIdentidade_equivalence (f : X → X) : Equivalence (MesmaIdentidade f) where
  refl _ := ⟨0, 0, rfl⟩
  symm := fun ⟨j, k, h⟩ => ⟨k, j, h.symm⟩
  trans := by
    rintro x y z ⟨a, b, h1⟩ ⟨c, d, h2⟩
    refine ⟨c + a, b + d, ?_⟩
    calc f^[c + a] x = f^[c] (f^[a] x) := Function.iterate_add_apply f c a x
      _ = f^[c] (f^[b] y) := by rw [h1]
      _ = f^[b] (f^[c] y) := by
          rw [← Function.iterate_add_apply, ← Function.iterate_add_apply, Nat.add_comm]
      _ = f^[b] (f^[d] z) := by rw [h2]
      _ = f^[b + d] z := (Function.iterate_add_apply f b d z).symm

/-- O MOVIDO É O MESMO: `x` e `f x` têm a mesma identidade. -/
theorem o_movido_e_o_mesmo (f : X → X) (x : X) : MesmaIdentidade f x (f x) := ⟨1, 0, rfl⟩

theorem iterado_invariante {Y : Type} (f : X → X) (I : X → Y) (hI : ∀ x, I (f x) = I x) (k : ℕ) (x : X) :
    I (f^[k] x) = I x := by
  induction k generalizing x with
  | zero => rfl
  | succ n ih => rw [Function.iterate_succ_apply, ih, hI]

/-- ★★★ A IDENTIDADE É O INVARIANTE DO MOVIMENTO: `I` é invariante do passo se e só se é constante em cada identidade. -/
theorem a_identidade_e_o_invariante {Y : Type} (f : X → X) (I : X → Y) :
    (∀ x, I (f x) = I x) ↔ ∀ x y, MesmaIdentidade f x y → I x = I y := by
  constructor
  · rintro hI x y ⟨j, k, h⟩
    rw [← iterado_invariante f I hI j x, h, iterado_invariante f I hI k y]
  · intro h x
    exact (h x (f x) (o_movido_e_o_mesmo f x)).symm

/-- O setoide do movimento. -/
def setoideDoMovimento (f : X → X) : Setoid X := ⟨MesmaIdentidade f, mesmaIdentidade_equivalence f⟩

/-- A identidade de `x` pelo movimento: a sua classe. -/
def identidade (f : X → X) (x : X) : Quotient (setoideDoMovimento f) := Quotient.mk _ x

/-- O MESMO E O OUTRO: o estado movido tem a identidade do estado, mesmo quando é outro estado. -/
theorem o_mesmo_e_o_outro (f : X → X) (x : X) : identidade f (f x) = identidade f x :=
  Quotient.sound ((mesmaIdentidade_equivalence f).symm (o_movido_e_o_mesmo f x))

/-- A IDENTIDADE É O INVARIANTE UNIVERSAL: ela mesma é invariante, e todo invariante passa por ela. -/
theorem a_identidade_e_o_invariante_universal {Y : Type} (f : X → X) (I : X → Y) (hI : ∀ x, I (f x) = I x) :
    (∀ x, identidade f (f x) = identidade f x) ∧
      ∃ g : Quotient (setoideDoMovimento f) → Y, ∀ x, g (identidade f x) = I x :=
  ⟨o_mesmo_e_o_outro f,
    ⟨Quotient.lift I (fun x y h => (a_identidade_e_o_invariante f I).mp hI x y h), fun _ => rfl⟩⟩

/-- SEM MOVIMENTO, A IDENTIDADE É A IGUALDADE: com o passo parado, volta a lógica clássica da igualdade. -/
theorem sem_movimento_a_identidade_e_a_igualdade (x y : X) : MesmaIdentidade id x y ↔ x = y := by
  constructor
  · rintro ⟨j, k, h⟩
    simpa [Function.iterate_id] using h
  · rintro rfl
    exact ⟨0, 0, rfl⟩

/-- ★★★ A CONTRADIÇÃO FICA NO ESTADO: se o passo move `x`, «o estado é x» habita a fronteira ao longo da órbita (vale
    no passo 0, falha no passo 1), e «a identidade é a de x» vale em todo passo (valor V). -/
theorem a_contradicao_fica_no_estado (f : X → X) (x : X) (h : f x ≠ x) :
    HabitanteDaFronteira (fun k : ℕ => f^[k] x = x) ∧
      valorDeBelnap (fun k : ℕ => MesmaIdentidade f x (f^[k] x)) = .V := by
  have hall : ∀ k : ℕ, MesmaIdentidade f x (f^[k] x) := fun k => ⟨k, 0, rfl⟩
  exact ⟨(valor_ambos_sse _).mpr ⟨⟨0, rfl⟩, ⟨1, h⟩⟩, (valor_V_sse _).mpr ⟨⟨0, hall 0⟩, hall⟩⟩

end Identidade

/-! ## 6. O infinito gera a singularidade finita -/

/-- A soma do que se paga até o instante: nos passos finitos, a soma parcial de `betatgl·(1 − betatgl)ⁱ`; no infinito
    (⊤), a soma inteira. -/
noncomputable def somaNoInstante (betatgl : ℝ) : WithTop ℕ → ℝ
  | none => ∑' i : ℕ, betatgl * (1 - betatgl) ^ i
  | some n => ∑ i ∈ Finset.range n, betatgl * (1 - betatgl) ^ i

theorem somaNoInstante_top (betatgl : ℝ) :
    somaNoInstante betatgl ⊤ = ∑' i : ℕ, betatgl * (1 - betatgl) ^ i := rfl

theorem somaNoInstante_coe (betatgl : ℝ) (n : ℕ) :
    somaNoInstante betatgl (n : WithTop ℕ) = ∑ i ∈ Finset.range n, betatgl * (1 - betatgl) ^ i := rfl

/-- ★★★★ O INFINITO GERA A SINGULARIDADE FINITA:
    (i) nenhum passo finito tem soma 1 ([1=0=F] em toda soma parcial);
    (ii) no infinito a soma é 1 ([1=1=V] no corte inteiro);
    (iii) o único instante em que «a soma é 1» vale é o infinito;
    (iv) só nos passos finitos, o valor é F;
    (v) com o infinito, «a soma é 1» habita a fronteira (AMBOS);
    (vi) as somas finitas tendem a 1. -/
theorem o_infinito_gera_a_singularidade_finita (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (∀ n : ℕ, somaNoInstante betatgl n ≠ 1) ∧
    somaNoInstante betatgl ⊤ = 1 ∧
    (∀ t : WithTop ℕ, somaNoInstante betatgl t = 1 ↔ t = ⊤) ∧
    valorDeBelnap (fun n : ℕ => somaNoInstante betatgl n = 1) = .F ∧
    HabitanteDaFronteira (fun t : WithTop ℕ => somaNoInstante betatgl t = 1) ∧
    Tendsto (fun n : ℕ => somaNoInstante betatgl n) atTop (𝓝 1) := by
  obtain ⟨hnunca, hsum⟩ := ALuzEOZeroModular.o_um_nunca_e_calculo betatgl hb0 hb1
  have hfin : ∀ n : ℕ, somaNoInstante betatgl n ≠ 1 := fun n h =>
    hnunca ⟨n, by rw [← somaNoInstante_coe]; exact h⟩
  have htop : somaNoInstante betatgl ⊤ = 1 := by rw [somaNoInstante_top]; exact hsum.tsum_eq
  have hiff : ∀ t : WithTop ℕ, somaNoInstante betatgl t = 1 ↔ t = ⊤ := by
    intro t
    induction t using WithTop.recTopCoe with
    | top => exact ⟨fun _ => rfl, fun _ => htop⟩
    | coe n => exact ⟨fun h => absurd h (hfin n), fun h => absurd h WithTop.coe_ne_top⟩
  refine ⟨hfin, htop, hiff, (valor_F_sse _).mpr ⟨⟨0, hfin 0⟩, hfin⟩,
    (valor_ambos_sse _).mpr ⟨⟨⊤, htop⟩, ⟨((0 : ℕ) : WithTop ℕ), hfin 0⟩⟩, ?_⟩
  have ht := hsum.tendsto_sum_nat
  simp only [← somaNoInstante_coe] at ht
  exact ht

/-! ## 7. O habitante da fronteira -/

/-- ★★★★ O HABITANTE DA FRONTEIRA — a lógica da identidade pelo movimento:
    (i) parada, a contradição explode;
    (ii) «a» e «não a» em premissas separadas não explodem se e só se há movimento;
    (iii) juntas num instante, explodem;
    (iv) a consequência no movimento é clássica nos átomos indexados, e o índice separa a contradição;
    (v) habitar a fronteira em ℕ é mudar num passo, e o índice impede o retrocesso (AMBOS não se desfaz nos prefixos);
    (vi) a identidade é o invariante do movimento;
    (vii) o infinito gera a singularidade finita. -/
theorem o_habitante_da_fronteira (T : Type) (a : α) (betatgl : ℝ) (hb0 : 0 < betatgl) (hb1 : betatgl < 1) :
    (∀ A B : Prop, A ∧ ¬ A → B) ∧
    (¬ Explode T ({atomo a, nao (atomo a)} : Set (Frase α)) ↔ Nontrivial T) ∧
    Explode T ({e (atomo a) (nao (atomo a))} : Set (Frase α)) ∧
    ((∀ Γ ψ, ConsequenciaNoMovimento T Γ ψ ↔
        ∀ W : T × α → Prop, (∀ γ ∈ Γ, ∃ t, vale W (indexa t γ)) → ∃ t, vale W (indexa t ψ)) ∧
      ∀ t s : T, ExplodeClassica ({indexa t (atomo a), nao (indexa s (atomo a))} : Set (Frase (T × α))) ↔ t = s) ∧
    (∀ P : ℕ → Prop, (HabitanteDaFronteira P ↔ ∃ k, ¬ (P k ↔ P (k + 1))) ∧
      ∀ k k' : ℕ, k ≤ k' → valorAte P k = .Ambos → valorAte P k' = .Ambos) ∧
    (∀ {X Y : Type} (f : X → X) (I : X → Y),
      (∀ x, I (f x) = I x) ↔ ∀ x y, MesmaIdentidade f x y → I x = I y) ∧
    ((∀ t : WithTop ℕ, somaNoInstante betatgl t = 1 ↔ t = ⊤) ∧
      HabitanteDaFronteira (fun t : WithTop ℕ => somaNoInstante betatgl t = 1)) := by
  obtain ⟨_, _, hiff, _, hhab, _⟩ := o_infinito_gera_a_singularidade_finita betatgl hb0 hb1
  exact ⟨a_explosao_classica, a_paraconsistencia_e_o_movimento T a, no_mesmo_instante_explode T (atomo a),
    ⟨a_conversao_para_a_classica T, o_indice_separa_a_contradicao a⟩,
    fun P => ⟨o_habitante_e_passagem P, (o_indice_impede_o_retrocesso P).2.1⟩,
    fun f I => a_identidade_e_o_invariante f I, ⟨hiff, hhab⟩⟩

/-! ## 8. A parede: a lógica do movimento não muda a pergunta da fita -/

/-- A fórmula crua satisfeita em algum instante de algum movimento: cada instante é uma testemunha na fita. -/
def SatisfazivelNoMovimento (T : Type) (f : List (List (ℕ × Bool))) : Prop :=
  ∃ v : T → List Bool, ∃ t, verificaNaFita f (v t) = true

theorem satisfazivel_no_movimento_sse (T : Type) [Nonempty T] (f : List (List (ℕ × Bool))) :
    SatisfazivelNoMovimento T f ↔ satisfazivel f := by
  constructor
  · rintro ⟨v, t, h⟩
    exact ⟨v t, h⟩
  · rintro ⟨bs, h⟩
    exact ⟨fun _ => bs, Classical.arbitrary T, h⟩

open Classical in
/-- A resposta na lógica do movimento: o bit «satisfeita em algum instante de algum movimento». -/
noncomputable def decideNoMovimento (T : Type) (f : List (List (ℕ × Bool))) : Bool :=
  decide (SatisfazivelNoMovimento T f)

theorem decideNoMovimento_eq_decideSAT (T : Type) [Nonempty T] : decideNoMovimento T = decideSAT := by
  funext f
  unfold decideNoMovimento decideSAT
  exact decide_eq_decide.mpr (satisfazivel_no_movimento_sse T f)

/-- A fronteira na lógica do movimento: uma máquina TM2 que, recebendo só a fórmula, escreve `decideNoMovimento T f` em
    tempo polinomial. -/
def AFronteiraNoMovimento (T : Type) : Prop :=
  Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida (decideNoMovimento T))

/-- ★★★ PAREDE: a fronteira na lógica do movimento é `AFronteira`. -/
theorem a_fronteira_no_movimento_e_a_fronteira (T : Type) [Nonempty T] :
    AFronteiraNoMovimento T ↔ AFronteira := by
  unfold AFronteiraNoMovimento AFronteira
  rw [decideNoMovimento_eq_decideSAT T]

/-- O valor de Belnap da fórmula crua no movimento de todas as leituras da fita. -/
noncomputable def valorNaFita (f : List (List (ℕ × Bool))) : Belnap :=
  valorDeBelnap (fun bs : List Bool => verificaNaFita f bs = true)

/-- TER NOME É NÃO SER FALSO: a fórmula tem Nome se e só se o seu valor no movimento das leituras não é F. -/
theorem ter_nome_e_nao_ser_falso (f : List (List (ℕ × Bool))) : satisfazivel f ↔ valorNaFita f ≠ .F := by
  unfold valorNaFita
  rw [Ne, valor_F_sse]
  constructor
  · rintro ⟨bs, h⟩ ⟨_, hall⟩
    exact hall bs h
  · intro h
    by_contra hs
    apply h
    have hall : ∀ bs : List Bool, ¬ verificaNaFita f bs = true := fun bs hb => hs ⟨bs, hb⟩
    exact ⟨⟨[], hall []⟩, hall⟩

/-- ★★★ PAREDE: `AFronteira` ⇔ ler na fita, em tempo polinomial, se o valor de Belnap da fórmula no movimento das
    leituras não é F. -/
theorem a_fronteira_e_ler_o_valor_de_belnap :
    AFronteira ↔
      Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida
        (fun f => decide (valorNaFita f ≠ .F))) := by
  have h : (fun f => decide (valorNaFita f ≠ .F)) = decideSAT := by
    funext f
    unfold decideSAT
    exact decide_eq_decide.mpr (ter_nome_e_nao_ser_falso f).symm
  unfold AFronteira
  rw [h]

end TGLExt.OHabitanteDaFronteira
