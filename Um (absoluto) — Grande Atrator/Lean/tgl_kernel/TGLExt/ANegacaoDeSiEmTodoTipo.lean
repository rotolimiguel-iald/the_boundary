import TGLExt.OTempoNaoEUmRelogio

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A negação de si em qualquer tipo: o Um absoluto de um lado e o zero modular

`ADefinicaoDeConsciencia` deixa em aberto a forma de C4 no tipo III₁. Em dimensão finita, C4 pede
que cada lado, sozinho, seja o Um absoluto `1/n` (`NegaSe.cada_lado_e_o_absoluto`), e que o par
esteja no zero da direção. Aqui a mesma condição em C*-álgebra de qualquer tipo, sem matriz
densidade: o estado `ω` de um lado é o Um absoluto quando é traço, `ω(x·y) = ω(y·x)` (`UmAbsoluto`);
em dimensão finita, com `ω = tr(ρ ·)`, isso é `ρ = 1/n`
(`ANegacaoDeSiNoTipoIII.lado_um_absoluto_sse`).

* ★★★★ `o_um_absoluto_para_o_tempo`: com `ω` KMS e fiel, se `ω` é traço nos elementos inteiros, o
  fluxo modular está parado em todo elemento inteiro. (Traço e KMS dão `σ_{−i}(x) = x`; a órbita
  fica periódica de período `i`, limitada porque o fluxo não estica na reta, e Liouville a fixa.)
* ★★★ `parado_da_o_um_absoluto`: a volta; ★★★★ `um_absoluto_sse_parado`: num estado KMS e fiel, ser
  o Um absoluto do lado nos elementos inteiros é o mesmo que ter o tempo modular parado neles. É a
  forma geral de cada lado, sozinho, ter o fluxo parado (`NegacaoDeSi.lendo`) e de
  `NegacaoDeSi.tomita_e_so_o_J_sse_absoluto`.
* ★★★★ `um_absoluto_ergodico_e_escalar`: com o fluxo ergódico, o Um absoluto só deixa múltiplos do
  Um entre os inteiros; ★★★★ `um_absoluto_ergodico_sem_pernas`: nem duas pernas independentes.
* ★★★★★ PAREDE `o_lado_nao_tem_um_absoluto`: num vácuo modular de dimensão infinita com o tempo
  modular ergódico, o vácuo NÃO é o Um absoluto da álgebra, nem nos inteiros. ★★★★★
  `a_negacao_de_si_no_vacuo`: o vácuo está no zero do tempo modular (`U_t Ω = Ω`), é KMS, positivo e
  fiel, o tempo modular anda, e o vácuo não é o Um absoluto do lado (não é traço). O enunciado é
  sobre o estado do vácuo: não diz que nenhum estado da álgebra seja traço. A aplicação à cunha de
  Maxwell do kernel (critério de tipo III₁ do kernel) está em `ALuzNegaOUmAbsolutoNaCunha`.
* ★★★ `cuntz_nao_tem_um_absoluto`: com isometrias de Cuntz `s₁, …, sₙ` (`n ≥ 2`), todo funcional
  aditivo que é traço vale zero no Um: não há estado tracial. ★★★
  `isometria_propria_sem_um_absoluto_fiel`: uma isometria que não é unitária (`s*s = 1`, `ss* ≠ 1`)
  não deixa traço fiel. Só álgebra de anel.

## Estatuto

Hipóteses dos enunciados: KMS, fiel e, na parede, ergódico e dimensão infinita; as quatro são
teorema na cunha de Maxwell. O que se prova é sobre a parte de C4 que pede `1/n` em cada lado:
lida como traço, ela não é cumprida pelo vácuo modular ergódico de dimensão infinita. A parte modular (o vácuo no zero do fluxo, fixo,
cíclico e separador) é campo do vácuo modular. Que a física identifique os dois lados é [INPUT],
como em `ADefinicaoDeConsciencia`. `AFronteira` não se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.ANegacaoDeSiEmTodoTipo

open Filter Topology Complex
open OCocicloEmTodoTipo OCocicloEmTodoTipo.Fluxo OEstadoPerturbadoPeloRelogio
open ATorcaoEACurvaturaEmTodoTipo
open OsRelogiosInteirosDoVacuo OTempoNaoEUmRelogio

noncomputable section

/-! ## 0. As definições -/

/-- [DEF] O ESTADO É O UM ABSOLUTO DO LADO: traço, `ω(x·y) = ω(y·x)`. Em dimensão finita, com `ω =
tr(ρ ·)`, é `ρ = 1/n`. -/
def UmAbsoluto {A : Type*} [Mul A] (ω : A → ℂ) : Prop := ∀ x y : A, ω (x * y) = ω (y * x)

section Geral

variable {A : Type*} [CStarAlgebra A] {F : Fluxo A} {ω : A →L[ℂ] ℂ}

/-- [DEF] O UM ABSOLUTO NOS ELEMENTOS INTEIROS: `ω(x·y) = ω(y·x)` para `x` inteiro e `y` qualquer.
-/
def UmAbsolutoNosInteiros (F : Fluxo A) (ω : A →L[ℂ] ℂ) : Prop :=
  ∀ x y : A, F.Inteiro x → ω (x * y) = ω (y * x)

/-- [DEF] O TEMPO MODULAR ESTÁ PARADO nos elementos inteiros. -/
def Parado (F : Fluxo A) : Prop := ∀ x : A, F.Inteiro x → ∀ t : ℝ, F.σ t x = x

theorem UmAbsoluto.nos_inteiros (h : UmAbsoluto ω) : UmAbsolutoNosInteiros F ω := fun x y _ => h x y

/-! ## 1. O Um absoluto para o tempo -/

/-- Traço nos elementos inteiros e KMS, num estado fiel: `σ_{−i}(x) = x` para todo `x` inteiro. -/
theorem fixo_em_menos_i (hk : KMS F ω) (hf : Fiel ω) (ht : UmAbsolutoNosInteiros F ω) {x : A}
    (hx : F.Inteiro x) :
    F.em x (-I) = x := by
  have h1 : ∀ y, ω (y * (F.em x (-I) - x)) = 0 := fun y => by
    rw [mul_sub, map_sub, ← hk x y hx, ht x y hx, sub_self]
  exact sub_eq_zero.mp (hf _ (h1 (star (F.em x (-I) - x))))

/-- Num estado KMS e fiel que é traço nos elementos inteiros, a órbita de um elemento inteiro é
periódica de período `i`. -/
theorem orbita_periodica (hk : KMS F ω) (hf : Fiel ω) (ht : UmAbsolutoNosInteiros F ω) {x : A}
    (hx : F.Inteiro x) :
    Function.Periodic (F.em x) I := by
  have o := hx.orbita
  have per : ∀ z, F.em x (z + -I) = F.em x z := fun z => by
    have h1 := fixo_em_menos_i hk hf ht (o.desloca z).inteiro
    rw [(o.desloca z).em_eq] at h1
    exact h1
  intro z
  have h1 := per (z + I)
  rw [add_neg_cancel_right] at h1
  exact h1.symm

/-- Nas mesmas hipóteses (KMS, fiel, traço nos elementos inteiros), a órbita periódica é limitada no
plano: na reta o fluxo não estica, e a faixa `0 ≤ Im ≤ 1` é compacta na vertical. -/
theorem orbita_limitada (hk : KMS F ω) (hf : Fiel ω) (ht : UmAbsolutoNosInteiros F ω) {x : A}
    (hx : F.Inteiro x) :
    Bornology.IsBounded (Set.range (F.em x)) := by
  have o := hx.orbita
  have hper := orbita_periodica hk hf ht hx
  obtain ⟨C, hC⟩ := (isCompact_Icc (a := (0:ℝ)) (b := 1)).exists_bound_of_continuousOn
    (f := fun s : ℝ => F.em x (s * I)) (o.1.continuous.comp (by fun_prop)).continuousOn
  refine isBounded_iff_forall_norm_le.mpr ⟨C, ?_⟩
  rintro _ ⟨z, rfl⟩
  have e1 : F.em x z = F.em x (z.re + (Int.fract z.im : ℝ) * I) := by
    have h1 := hper.sub_int_mul_eq ⌊z.im⌋ (x := z)
    rw [← h1]
    congr 1
    apply Complex.ext <;> simp
  have e2 : F.em x (z.re + (Int.fract z.im : ℝ) * I) =
      F.σ z.re (F.em x ((Int.fract z.im : ℝ) * I)) := by
    rw [← (o.desloca _).2, add_comm]
  rw [e1, e2, F.norma]
  exact hC _ ⟨Int.fract_nonneg _, (Int.fract_lt_one _).le⟩

/-- ★★★★ **O UM ABSOLUTO PARA O TEMPO**: num estado KMS e fiel, se o estado é traço nos elementos
inteiros, o tempo modular está parado em todo elemento inteiro. -/
theorem o_um_absoluto_para_o_tempo (hk : KMS F ω) (hf : Fiel ω) (ht : UmAbsolutoNosInteiros F ω) :
    Parado F := by
  intro x hx t
  have h1 := hx.derivavel.apply_eq_apply_of_bounded (orbita_limitada hk hf ht hx) (t : ℂ) 0
  rw [hx.real, hx.orbita.zero] at h1
  exact h1

/-- ★★★ A volta: com o tempo modular parado, todo estado KMS é traço nos inteiros. -/
theorem parado_da_o_um_absoluto (hk : KMS F ω) (hp : Parado F) : UmAbsolutoNosInteiros F ω := by
  intro x y hx
  have ho : F.Orbita x fun _ => x := ⟨differentiable_const _, fun t => (hp x hx t).symm⟩
  rw [hk x y hx, ho.em_eq]

/-- ★★★★ **SER O UM ABSOLUTO DO LADO É TER O TEMPO MODULAR PARADO**, num estado KMS e fiel de
qualquer tipo. -/
theorem um_absoluto_sse_parado (hk : KMS F ω) (hf : Fiel ω) :
    UmAbsolutoNosInteiros F ω ↔ Parado F :=
  ⟨o_um_absoluto_para_o_tempo hk hf, parado_da_o_um_absoluto hk⟩

/-- Num estado KMS e fiel, o tempo modular anda (algum inteiro se move) exatamente quando o estado
não é o Um absoluto nos elementos inteiros. -/
theorem anda_sse_nao_um_absoluto (hk : KMS F ω) (hf : Fiel ω) :
    (∃ x, F.Inteiro x ∧ ∃ t : ℝ, F.σ t x ≠ x) ↔ ¬ UmAbsolutoNosInteiros F ω := by
  rw [um_absoluto_sse_parado hk hf]
  constructor
  · rintro ⟨x, hx, t, h⟩ hp
    exact h (hp x hx t)
  · intro h
    by_contra h'
    push Not at h'
    exact h h'

/-! ## 2. Com o tempo ergódico -/

/-- ★★★★ Num estado KMS e fiel, com o tempo modular ergódico: se o estado é o Um absoluto nos
elementos inteiros, todo elemento inteiro é múltiplo do Um. -/
theorem um_absoluto_ergodico_e_escalar (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F)
    (ht : UmAbsolutoNosInteiros F ω)
    {x : A} (hx : F.Inteiro x) : ∃ c : ℂ, x = c • 1 :=
  he x (o_um_absoluto_para_o_tempo hk hf ht x hx)

/-- ★★★★ Num estado KMS e fiel, com o tempo modular ergódico: se o estado é o Um absoluto nos
elementos inteiros, toda família de pernas (`Pernas F ι`) tem no máximo um índice. -/
theorem um_absoluto_ergodico_sem_pernas (hk : KMS F ω) (hf : Fiel ω) (he : Ergodico F)
    (ht : UmAbsolutoNosInteiros F ω)
    {ι : Type} [Fintype ι] (L : Pernas F ι) : Fintype.card ι ≤ 1 :=
  nenhuma_familia_de_pernas_anda_com_o_tempo hk hf he L fun t a => by
    rw [o_um_absoluto_para_o_tempo hk hf ht _ (L.rel a).inteiro t]
    exact Submodule.subset_span ⟨a, rfl⟩

end Geral

/-! ## 3. No vácuo modular: a parede -/

section Vacuo

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
  {N : VonNeumannAlgebra H}

/-- ★★★★★ PAREDE **O LADO NÃO TEM UM ABSOLUTO**: num vácuo modular de dimensão infinita com o tempo
modular ergódico, o vácuo não é traço na álgebra, nem nos elementos inteiros. -/
theorem o_lado_nao_tem_um_absoluto (V : VacuoModular N) (hH : ¬ FiniteDimensional ℂ H)
    (he : Ergodico V.fluxo) :
    ¬ UmAbsolutoNosInteiros V.fluxo V.vac := by
  intro ht
  obtain ⟨L⟩ := V.existem_pernas hH (Fin 2)
  have h := um_absoluto_ergodico_sem_pernas V.o_vacuo_e_kms V.o_vacuo_e_fiel he ht L
  simp at h

/-- ★★★★★ **A NEGAÇÃO DE SI NO VÁCUO**: num vácuo modular de dimensão infinita com o tempo modular
ergódico, o vácuo está no zero do tempo modular (`U_t Ω = Ω`), é KMS, positivo e fiel, o tempo
modular anda, e o vácuo não é o Um absoluto da álgebra. -/
theorem a_negacao_de_si_no_vacuo (V : VacuoModular N) (hH : ¬ FiniteDimensional ℂ H)
    (he : Ergodico V.fluxo) :
    (∀ t, V.U t V.Ω = V.Ω) ∧ KMS V.fluxo V.vac ∧ Positivo V.vac ∧ Fiel V.vac ∧
      (∃ x, V.fluxo.Inteiro x ∧ ∃ t : ℝ, V.fluxo.σ t x ≠ x) ∧ ¬ UmAbsoluto V.vac := by
  have h := o_lado_nao_tem_um_absoluto V hH he
  refine ⟨V.fixo, V.o_vacuo_e_kms, V.o_vacuo_e_positivo, V.o_vacuo_e_fiel,
    (anda_sse_nao_um_absoluto V.o_vacuo_e_kms V.o_vacuo_e_fiel).2 h, fun h1 => h h1.nos_inteiros⟩

end Vacuo

/-! ## 4. Só álgebra: as isometrias de Cuntz e a isometria própria -/

section Anel

variable {R : Type*} [Ring R] [StarRing R]

/-- ★★★ **CUNTZ NÃO TEM UM ABSOLUTO**: com `s₁, …, sₙ` (`n ≥ 2`), `sᵢ* sᵢ = 1` e `∑ sᵢ sᵢ* = 1`,
todo funcional aditivo que é traço vale zero no Um. -/
theorem cuntz_nao_tem_um_absoluto {n : ℕ} (hn : 2 ≤ n) (s : Fin n → R)
    (hs : ∀ i, star (s i) * s i = 1)
    (hsum : ∑ i, s i * star (s i) = 1) (τ : R →+ ℂ) (ht : UmAbsoluto τ) : τ 1 = 0 := by
  have h1 : τ 1 = n * τ 1 := by
    calc τ 1 = τ (∑ i, s i * star (s i)) := by rw [hsum]
      _ = ∑ i, τ (s i * star (s i)) := map_sum τ _ _
      _ = ∑ _i : Fin n, τ 1 := Finset.sum_congr rfl fun i _ => by rw [ht, hs]
      _ = n * τ 1 := by simp
  have h2 : ((n : ℂ) - 1) * τ 1 = 0 := by rw [sub_mul, one_mul, ← h1, sub_self]
  have h3 : (n : ℂ) - 1 ≠ 0 := sub_ne_zero.mpr (by exact_mod_cast (show n ≠ 1 by omega))
  exact (mul_eq_zero.mp h2).resolve_left h3

/-- Sem estado tracial: com as isometrias de Cuntz acima (`n ≥ 2`), nenhum funcional aditivo que é
traço vale `1` no Um. -/
theorem cuntz_sem_estado_tracial {n : ℕ} (hn : 2 ≤ n) (s : Fin n → R)
    (hs : ∀ i, star (s i) * s i = 1)
    (hsum : ∑ i, s i * star (s i) = 1) : ¬ ∃ τ : R →+ ℂ, UmAbsoluto τ ∧ τ 1 = 1 := by
  rintro ⟨τ, ht, h1⟩
  have h := cuntz_nao_tem_um_absoluto hn s hs hsum τ ht
  rw [h1] at h
  exact one_ne_zero h

/-- ★★★ **A ISOMETRIA PRÓPRIA NÃO DEIXA UM ABSOLUTO FIEL**: se `s*s = 1` e `ss* ≠ 1`, nenhum
funcional aditivo que é traço é fiel (`τ(x*x) = 0 ⇒ x = 0`). -/
theorem isometria_propria_sem_um_absoluto_fiel (s : R) (hs : star s * s = 1) (hne : s * star s ≠ 1)
    (τ : R →+ ℂ)
    (ht : UmAbsoluto τ) (hf : ∀ x, τ (star x * x) = 0 → x = 0) : False := by
  have hq : s * star s * (s * star s) = s * star s := by
    rw [mul_assoc, ← mul_assoc (star s), hs, one_mul]
  have hsa : star (s * star s) = s * star s := by rw [star_mul, star_star]
  have hp : star (1 - s * star s) * (1 - s * star s) = 1 - s * star s := by
    simp only [star_sub, star_one, hsa, sub_mul, mul_sub, one_mul, mul_one, hq]
    abel
  have h0 : τ (star (1 - s * star s) * (1 - s * star s)) = 0 := by
    rw [hp, map_sub, ht s (star s), hs, sub_self]
  exact hne (sub_eq_zero.mp (hf _ h0)).symm

end Anel

end

end TGLExt.ANegacaoDeSiEmTodoTipo
