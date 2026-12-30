import TGLExt.OOperadorDeCompressaoDoRange
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Topology.Algebra.Monoid
import Mathlib.Analysis.SpecialFunctions.Pow.Deriv
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Complex.Arg

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A letra e o radical impresso (v421, candidato, 30/12/2026)

Fala do operador (30/12/2026): «Uma letra não tem obrigação de ter um número finito de passos. O
que ela tem obrigação é de ter radical impresso. Sem radical impresso, a letra é meramente
flutuação».

Em tipo, o radical é a raiz positiva (o selado `radical_is_the_unique_positive_factor`,
`TheFiveHalves`), e uma leitura tem o radical impresso quando é o seu próprio radical: `√x = x`.

**O que é teorema.**

1. ★★★★ `o_proprio_radical`: `√x = x` (com `x ≥ 0`) exatamente quando `x = 0` ou `x = 1`: os dois
   valores da letra são os únicos que são o próprio radical.
2. ★★★★ `a_letra_e_o_seu_proprio_radical`: numa leitura diagonal `e` com valores em `[0, 1]` (um
   efeito), `e` é uma letra (`e·e = e`) exatamente quando cada valor é o seu próprio radical.
3. ★★★★ `o_radical_do_passo`: o fator de compressão `a ≥ 0` tem um radical na álgebra da leitura,
   o fator `√a`, e é o único fator `b ≥ 0` com `b·b = a`; o radical comprime metade das nats; o
   radical do passo que comprime um nat inteiro é o fator `e^{−1/2} = 1/√e`.
4. ★★★★ `so_a_letra_e_o_todo_sao_o_proprio_radical`: entre os fatores de compressão, só a letra
   (`a = 0`, o fator é `p`) e o todo (`a = 1`, o fator é `1`) são o próprio radical.
5. ★★★★ `o_passo_imprime_so_o_radical`: com `0 < β ≤ 1`, o passo repetido sobre um efeito converge
   à parte em que o valor é `1`; o limite é sempre uma letra; o limite é o próprio efeito
   exatamente quando o efeito é letra.
6. ★★★★ `a_letra_nao_se_alcanca_em_passos_finitos`: com `0 < β < 1`, se algum valor fica abaixo de
   `1`, nenhum número finito de passos chega ao limite; e na leitura `p` o passo repetido nunca é
   `p` e converge a `p`.

Fala do operador (30/12/2026): «o número de Euler é um número de identidade … se não houver o
espaço onde a derivada do zero se anule, não é possível distinguir o 1 do zero, porque na derivada
do zero anulado emerge o zero modular».

7. ★★★★ `e_e_o_numero_da_identidade`: entre as bases `b > 0`, `bˣ` sai do zero com a derivada da
   identidade exatamente quando `b = e`; `o_passo_e_a_leitura_de_euler`: `(1 − β)^k = e^{−k·nats}`.
8. ★★★★ `o_um_e_o_zero_se_distinguem_pela_derivada`: com compressão, no `1` a derivada não é zero,
   não se anula em tempo finito, e vai a zero junto com a leitura no infinito: o zero só emerge
   onde a derivada se anula; `toda_leitura_da_identidade_e_a_de_euler`: taxa proporcional ao
   valor e `f(0) = 1` dão `f = e^{−Lt}`, que nunca toca o zero.
9. ★★★★ `a_raiz_de_e_e_o_radical_da_identidade` e `alfa_e_betatgl_lido_no_radical`: `√e` é o
   radical de `e`, `ln √e = 1/2`, o radical do passo de um nat é `1/√e`, e `α = β·e^{−1/2}`;
   `na_luz_a_derivada_da_composicao_se_anula`: a derivada da soma do corte é o barramento `1 − β`,
   que se anula exatamente na luz. Síntese: `o_numero_de_euler_liga_o_radical_ao_zero_modular`.

Fala do operador (30/12/2026): «só a face da meia-nat é insuficiente para operar a distinção, o
radical é o termo de compressão porque exige uma matriz de identidade quadrática referencial, o
passo».

10. ★★★★ `o_radical_exige_o_quadrado_de_referencia`: o radical do passo é ele mesmo um passo (o de
    `1 − √(1 − β)`), é o único fator `b ≥ 0` com quadrado igual ao passo, e nenhum escalar tem o
    passo como quadrado fora do traço; `a_meia_nat_no_passo_distingue`: o radical do passo de um
    nat é o passo de meia nat, que fixa a leitura e multiplica só o resto por `e^{−1/2}`. Síntese:
    `o_radical_e_o_termo_de_compressao`.

Fala do operador (30/12/2026): «o número de euler é uma identidade=conjugação».

11. ★★★★ `identidade_e_conjugacao`: `eᶻ·conj(eᶻ) = e^{2·Re z}`; é a identidade exatamente quando
    `z` é imaginário puro, e os números cujo produto pelo conjugado é a identidade são exatamente
    as fases `e^{iθ}`; `a_inversao_de_paridade_e_a_sua_fase`: o espelho é o fator `e^{iπ} = −1` e o
    seu radical é a fase `i`; `o_radical_de_um_nat_com_qualquer_fase`: `X = e^{−1/2 + iθ}` tem
    `X·conj X = e^{−1}`, o fator do passo de um nat; `a_decomposicao_polar_e_de_euler`: todo
    fator é módulo (radical) vezes fase (conjugação). Síntese:
    `o_numero_de_euler_e_identidade_e_conjugacao`.

**Paredes, em teorema.**

* ★★★★ `a_meia_nat_nao_e_fase`: a meia-nat não é conjugação: `e^{−1/2}·conj(e^{−1/2}) = e^{−1} ≠ 1`.

* ★★★★ `a_face_escalar_nao_e_passo` e `a_face_escalar_nao_distingue`: a meia-nat como face escalar
  (`c·1`) comprime a leitura e o resto pelo mesmo fator, não é passo fora do traço, e só deixa a
  leitura intacta em `c = 1`: sozinha, não distingue.

* ★★★★ `sem_radical_impresso_e_flutuacao`: se nenhum valor do efeito é `1` (nenhum ponto tem o
  radical impresso no valor da luz), o passo repetido apaga tudo: o limite é zero, e nada se
  imprime.
* ★★★★ `sem_compressao_o_um_tem_a_derivada_do_zero`: sem compressão (o traço) o `1` tem a derivada
  do zero em todo tempo, e o zero nunca emerge.

O que fica em teorema da ligação com o `√e` de betatgl: `√e` é o radical da identidade, o radical
do passo de um nat é `1/√e`, e `α` é betatgl lido nesse radical (itens 3 e 9). Com o item 10, o
radical de `e` só opera como raiz do passo de um nat (o quadrado de referência): aí ele fixa a
letra e comprime só o resto por `1/√e`; como face escalar, não distingue. `AFronteira` não se move
com este módulo.
-/

namespace TGLExt.ALetraEORadicalImpresso

open Filter Topology TGLExt.OOperadorDeCompressaoDoRange

/-! ## 1. O próprio radical -/

/-- ★★★★ Os dois valores da letra são os únicos que são o próprio radical. -/
theorem o_proprio_radical {x : ℝ} (hx : 0 ≤ x) : Real.sqrt x = x ↔ x = 0 ∨ x = 1 := by
  constructor
  · intro h
    have h2 : x * x = x := by
      have := Real.mul_self_sqrt hx
      rw [h] at this
      exact this
    have : x * (x - 1) = 0 := by ring_nf; linarith
    rcases mul_eq_zero.mp this with h0 | h1
    · exact Or.inl h0
    · exact Or.inr (by linarith)
  · rintro (rfl | rfl)
    · exact Real.sqrt_zero
    · exact Real.sqrt_one

/-- Uma leitura diagonal com valores em `[0, 1]`: um efeito. -/
def EhEfeito {ι : Type*} (e : ι → ℝ) : Prop := ∀ i, 0 ≤ e i ∧ e i ≤ 1

/-- ★★★★ Um efeito é letra exatamente quando cada valor é o seu próprio radical. -/
theorem a_letra_e_o_seu_proprio_radical {ι : Type*} {e : ι → ℝ} (he : EhEfeito e) :
    e * e = e ↔ ∀ i, Real.sqrt (e i) = e i := by
  constructor
  · intro h i
    rw [o_proprio_radical (he i).1]
    have hi : e i * e i = e i := congrFun h i
    have : e i * (e i - 1) = 0 := by ring_nf; linarith
    rcases mul_eq_zero.mp this with h0 | h1
    · exact Or.inl h0
    · exact Or.inr (by linarith)
  · intro h
    funext i
    have := (o_proprio_radical (he i).1).mp (h i)
    simp only [Pi.mul_apply]
    rcases this with h0 | h1
    · rw [h0, mul_zero]
    · rw [h1, mul_one]

/-! ## 2. O radical do passo -/

section Radical

variable {A : Type*} [Ring A] [Algebra ℝ A] {p : A}

/-- ★★★★ O RADICAL DO PASSO. Na álgebra da leitura, o fator `a ≥ 0` tem radical `fator p √a`, e
ele é o único fator `b ≥ 0` com `b·b = a`. -/
theorem o_radical_do_passo (hp : p * p = p) (hp1 : p ≠ 1) {a : ℝ} (ha : 0 ≤ a) :
    fator p (Real.sqrt a) * fator p (Real.sqrt a) = fator p a ∧
    ∀ b : ℝ, 0 ≤ b → fator p b * fator p b = fator p a → b = Real.sqrt a := by
  refine ⟨by rw [fator_mul hp, Real.mul_self_sqrt ha], fun b hb h => ?_⟩
  rw [fator_mul hp] at h
  have hba := o_fator_ve_o_numero hp1 h
  rw [← hba, Real.sqrt_mul_self hb]

/-- ★★★★ Só a letra e o todo são o próprio radical entre os fatores. -/
theorem so_a_letra_e_o_todo_sao_o_proprio_radical (hp : p * p = p) (hp1 : p ≠ 1) (a : ℝ) :
    fator p a * fator p a = fator p a ↔ a = 0 ∨ a = 1 := by
  rw [fator_mul hp]
  constructor
  · intro h
    have h' := o_fator_ve_o_numero hp1 h
    have : a * (a - 1) = 0 := by ring_nf; linarith
    rcases mul_eq_zero.mp this with h0 | h1
    · exact Or.inl h0
    · exact Or.inr (by linarith)
  · rintro (rfl | rfl) <;> norm_num

theorem o_fator_zero_e_a_letra (_ : True) : fator p 0 = p := fator_zero p

end Radical

/-- ★★★ O radical comprime metade: as nats do radical de um passo são a metade. -/
theorem as_nats_do_radical {β : ℝ} (hβ : β < 1) :
    nats (1 - Real.sqrt (1 - β)) = nats β / 2 := by
  unfold nats
  rw [sub_sub_cancel, Real.log_sqrt (by linarith)]
  ring

/-- ★★★★ O radical do passo de um nat inteiro é `e^{−1/2} = 1/√e`. -/
theorem o_radical_do_nat_e_um_sobre_raiz_de_e :
    nats (1 - Real.exp (-1)) = 1 ∧ Real.sqrt (Real.exp (-1)) = Real.exp (-(1 / 2)) ∧
    Real.exp (-(1 / 2)) = (Real.sqrt (Real.exp 1))⁻¹ := by
  refine ⟨?_, ?_, ?_⟩
  · have := nats_do_corte_da_compressao 1
    exact this
  · rw [show Real.exp (-1) = Real.exp (-(1 / 2)) * Real.exp (-(1 / 2)) by
      rw [← Real.exp_add]; norm_num]
    exact Real.sqrt_mul_self (Real.exp_pos _).le
  · rw [raiz_de_e trivial, ← Real.exp_neg]

/-! ## 3. O passo imprime só o radical -/

/-- A parte impressa de um efeito: o valor `1` onde o efeito vale `1`, e `0` no resto. -/
noncomputable def impresso {ι : Type*} (e : ι → ℝ) : ι → ℝ :=
  fun i => if e i = 1 then 1 else 0

theorem passo_aplicado {ι : Type*} (β : ℝ) (e : ι → ℝ) (k : ℕ) (i : ι) :
    (passo β e ^ k) i = ((1 - β) + β * e i) ^ k := by
  rw [Pi.pow_apply]
  simp [passo]

theorem o_valor_do_passo {β x : ℝ} (h0 : 0 < β) (h1 : β ≤ 1) (hx0 : 0 ≤ x) (hx1 : x < 1) :
    0 ≤ (1 - β) + β * x ∧ (1 - β) + β * x < 1 := by
  constructor <;> nlinarith

/-- ★★★★ O PASSO IMPRIME SÓ O RADICAL. Com `0 < β ≤ 1`, o passo repetido sobre um efeito converge
à parte impressa; ela é sempre letra; e é o próprio efeito exatamente quando o efeito é letra. -/
theorem o_passo_imprime_so_o_radical {ι : Type*} {β : ℝ} (h0 : 0 < β) (h1 : β ≤ 1)
    {e : ι → ℝ} (he : EhEfeito e) :
    Tendsto (fun k : ℕ => passo β e ^ k) atTop (𝓝 (impresso e)) ∧
    impresso e * impresso e = impresso e ∧
    (impresso e = e ↔ e * e = e) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [tendsto_pi_nhds]
    intro i
    simp only [passo_aplicado]
    unfold impresso
    by_cases hi : e i = 1
    · rw [if_pos hi, hi]
      simp
    · rw [if_neg hi]
      have hlt : e i < 1 := lt_of_le_of_ne (he i).2 hi
      obtain ⟨hμ0, hμ1⟩ := o_valor_do_passo h0 h1 (he i).1 hlt
      exact tendsto_pow_atTop_nhds_zero_of_lt_one hμ0 hμ1
  · funext i
    simp only [Pi.mul_apply, impresso]
    split_ifs <;> norm_num
  · constructor
    · intro h
      rw [← h]
      funext i
      simp only [Pi.mul_apply, impresso]
      split_ifs <;> norm_num
    · intro h
      funext i
      have hi : e i * e i = e i := congrFun h i
      unfold impresso
      by_cases h1' : e i = 1
      · rw [if_pos h1', h1']
      · rw [if_neg h1']
        have : e i * (e i - 1) = 0 := by ring_nf; linarith
        rcases mul_eq_zero.mp this with h0' | h1''
        · exact h0'.symm
        · exact absurd (by linarith) h1'

/-- PAREDE. Sem radical impresso no valor da luz, o passo repetido apaga tudo: nada se imprime. -/
theorem sem_radical_impresso_e_flutuacao {ι : Type*} {β : ℝ} (h0 : 0 < β) (h1 : β ≤ 1)
    {e : ι → ℝ} (he : EhEfeito e) (hflut : ∀ i, e i < 1) :
    impresso e = 0 ∧ Tendsto (fun k : ℕ => passo β e ^ k) atTop (𝓝 0) := by
  have himp : impresso e = 0 := by
    funext i
    simp only [impresso, Pi.zero_apply]
    rw [if_neg (hflut i).ne]
  refine ⟨himp, ?_⟩
  rw [← himp]
  exact (o_passo_imprime_so_o_radical h0 h1 he).1

/-- ★★★★ A letra não tem obrigação de passos finitos: com `0 < β < 1`, se algum valor fica abaixo
de `1`, nenhum número finito de passos chega à parte impressa. -/
theorem a_letra_nao_se_alcanca_em_passos_finitos {ι : Type*} {β : ℝ} (h0 : 0 < β) (h1 : β < 1)
    {e : ι → ℝ} (he : EhEfeito e) {i : ι} (hi : e i < 1) (k : ℕ) :
    passo β e ^ k ≠ impresso e := by
  intro h
  have := congrFun h i
  rw [passo_aplicado] at this
  simp only [impresso, if_neg hi.ne] at this
  have hμ : 0 < (1 - β) + β * e i := by nlinarith [(he i).1]
  exact (pow_pos hμ k).ne' this

/-- ★★★★ Na leitura `p`, o passo repetido nunca é `p` em passos finitos e converge a `p`. -/
theorem a_leitura_e_limite_e_nunca_passo_finito {A : Type*} [NormedRing A] [NormedAlgebra ℝ A]
    {p : A} (hp : p * p = p) (hp1 : p ≠ 1) {β : ℝ} (h0 : 0 < β) (h1 : β < 1) :
    (∀ k : ℕ, passo β p ^ k ≠ p) ∧ Tendsto (fun k : ℕ => passo β p ^ k) atTop (𝓝 p) := by
  refine ⟨fun k h => ?_, o_passo_repetido_converge_a_leitura hp ?_⟩
  · rw [passo_pow hp] at h
    have h' := (o_passo_ve_beta hp1).mp (h.trans (passo_um p).symm)
    exact (TGLExt.AConstanteDaLuzEOCorte.o_inteiro_nao_se_alcanca h1 k).ne h'
  · rw [abs_lt]
    constructor <;> linarith

/-! ## 4. Síntese -/

/-- ★★★★ A LETRA É O RADICAL IMPRESSO. Os valores da letra são os únicos que são o próprio
radical; um efeito é letra exatamente quando cada valor é o próprio radical; o passo repetido
imprime só a parte com valor `1`, e o que imprime é sempre letra; nenhum número finito de passos
chega lá quando há flutuação; e sem radical impresso no valor da luz o passo apaga tudo. -/
theorem a_letra_e_o_radical_impresso {ι : Type*} {β : ℝ} (h0 : 0 < β) (h1 : β < 1)
    {e : ι → ℝ} (he : EhEfeito e) :
    (e * e = e ↔ ∀ i, Real.sqrt (e i) = e i) ∧
    Tendsto (fun k : ℕ => passo β e ^ k) atTop (𝓝 (impresso e)) ∧
    impresso e * impresso e = impresso e ∧
    (∀ i, e i < 1 → ∀ k : ℕ, passo β e ^ k ≠ impresso e) ∧
    ((∀ i, e i < 1) → impresso e = 0) := by
  have hp := o_passo_imprime_so_o_radical h0 h1.le he
  exact ⟨a_letra_e_o_seu_proprio_radical he, hp.1, hp.2.1,
    fun i hi k => a_letra_nao_se_alcanca_em_passos_finitos h0 h1 he hi k,
    fun hf => (sem_radical_impresso_e_flutuacao h0 h1.le he hf).1⟩

/-! ## 5. O número de Euler é a identidade, e o zero modular emerge onde a derivada se anula

Fala do operador (30/12/2026): «eu não vejo dificuldade de ligar isso ao número de Euler,
principalmente porque o número de Euler é um número de identidade. O que ocorre é que se não houver
o espaço onde a derivada do zero se anule, não é possível distinguir o 1 do zero, porque na
derivada do zero anulado emerge o zero modular». -/

/-- A leitura contínua do resto com taxa `L` (nats por unidade de tempo): `x(t) = e^{−L·t}`. -/
noncomputable def leituraDeEuler (L t : ℝ) : ℝ := Real.exp (-(L * t))

theorem leituraDeEuler_zero (L : ℝ) : leituraDeEuler L 0 = 1 := by
  simp [leituraDeEuler]

theorem leituraDeEuler_pos (L t : ℝ) : 0 < leituraDeEuler L t := Real.exp_pos _

theorem a_derivada_da_leitura (L t : ℝ) :
    HasDerivAt (leituraDeEuler L) (-L * leituraDeEuler L t) t := by
  have h := ((hasDerivAt_id t).const_mul (-L)).exp
  have hf : leituraDeEuler L = fun y => Real.exp (-L * id y) := by
    funext y
    simp [leituraDeEuler, neg_mul]
  rw [hf]
  refine h.congr_deriv ?_
  simp only [id]
  ring

/-- ★★★★ O NÚMERO DE EULER É A IDENTIDADE: entre as bases `b > 0`, `x ↦ bˣ` sai do zero com a
derivada da identidade (`1`) exatamente quando `b = e`; e `eˣ` é a própria derivada. -/
theorem e_e_o_numero_da_identidade {b : ℝ} (hb : 0 < b) :
    (HasDerivAt (fun x : ℝ => b ^ x) 1 0 ↔ b = Real.exp 1) ∧
    ∀ x : ℝ, HasDerivAt Real.exp (Real.exp x) x := by
  refine ⟨?_, fun x => Real.hasDerivAt_exp x⟩
  have h := (Real.hasStrictDerivAt_const_rpow hb 0).hasDerivAt
  rw [Real.rpow_zero, one_mul] at h
  constructor
  · intro h1
    have hl : Real.log b = 1 := h.unique h1
    rw [← hl, Real.exp_log hb]
  · rintro rfl
    rw [Real.log_exp] at h
    exact h

/-- ★★★★ O PASSO É A LEITURA DE EULER: `k` passos de corte `β < 1` deixam o resto
`(1 − β)^k = e^{−k·nats(β)}`. -/
theorem o_passo_e_a_leitura_de_euler {β : ℝ} (hβ : β < 1) (k : ℕ) :
    (1 - β) ^ k = leituraDeEuler (nats β) k := by
  unfold leituraDeEuler nats
  rw [neg_mul, neg_neg, ← Real.rpow_natCast, Real.rpow_def_of_pos (by linarith), mul_comm]

/-- ★★★★ O 1 E O ZERO SE DISTINGUEM PELA DERIVADA. Com taxa `L > 0`: no `1` (em `t = 0`) a
derivada é `−L ≠ 0`; a leitura é positiva e a derivada não se anula em nenhum tempo finito; e as
duas vão a zero juntas no infinito: o zero só emerge onde a derivada se anula, como limite. -/
theorem o_um_e_o_zero_se_distinguem_pela_derivada {L : ℝ} (hL : 0 < L) :
    leituraDeEuler L 0 = 1 ∧ HasDerivAt (leituraDeEuler L) (-L) 0 ∧
    (∀ t, 0 < leituraDeEuler L t) ∧ (∀ t, -L * leituraDeEuler L t ≠ 0) ∧
    Tendsto (leituraDeEuler L) atTop (𝓝 0) ∧
    Tendsto (fun t => -L * leituraDeEuler L t) atTop (𝓝 0) := by
  have h0 : Tendsto (leituraDeEuler L) atTop (𝓝 0) := by
    unfold leituraDeEuler
    exact Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop hL)
  refine ⟨leituraDeEuler_zero L, ?_, leituraDeEuler_pos L, fun t => ?_, h0, ?_⟩
  · have := a_derivada_da_leitura L 0
    rwa [leituraDeEuler_zero, mul_one] at this
  · exact mul_ne_zero (neg_ne_zero.mpr hL.ne') (leituraDeEuler_pos L t).ne'
  · simpa using h0.const_mul (-L)

/-- ★★★★ A IDENTIDADE DE EULER NA LEITURA: a taxa `L = 1` é a única em que a derivada no `1` é a da
identidade (`−1`, a leitura é a própria derivada a menos do sinal); `L = 1` é o passo que comprime
um nat inteiro, o corte `1 − e^{−1}`. -/
theorem a_identidade_de_euler_na_leitura (L : ℝ) :
    (HasDerivAt (leituraDeEuler L) (-1) 0 ↔ L = 1) ∧ nats (1 - Real.exp (-1)) = 1 := by
  refine ⟨⟨fun h => ?_, fun h => ?_⟩, nats_do_corte_da_compressao 1⟩
  · have h' := a_derivada_da_leitura L 0
    rw [leituraDeEuler_zero, mul_one] at h'
    have := h'.unique h
    linarith
  · subst h
    have h' := a_derivada_da_leitura 1 0
    rwa [leituraDeEuler_zero, mul_one] at h'

/-- PAREDE. Sem compressão (`L = 0`, o traço) o `1` tem a derivada do zero em todo tempo e o zero
nunca emerge: não há onde distinguir o `1` do zero. -/
theorem sem_compressao_o_um_tem_a_derivada_do_zero :
    (∀ t, leituraDeEuler 0 t = 1 ∧ HasDerivAt (leituraDeEuler 0) 0 t) ∧
    ¬ Tendsto (leituraDeEuler 0) atTop (𝓝 0) := by
  have hc : leituraDeEuler 0 = fun _ => 1 := by
    funext t
    simp [leituraDeEuler]
  refine ⟨fun t => ⟨by rw [hc], by rw [hc]; exact hasDerivAt_const t 1⟩, fun h => ?_⟩
  rw [hc] at h
  have := tendsto_nhds_unique h tendsto_const_nhds
  norm_num at this

theorem nats_eq_zero_sse {β : ℝ} (hβ : β < 1) : nats β = 0 ↔ β = 0 := by
  unfold nats
  constructor
  · intro h
    have h' : Real.log (1 - β) = 0 := by linarith
    rcases Real.log_eq_zero.mp h' with h1 | h1 | h1 <;> linarith
  · rintro rfl
    simp

/-- ★★★★ TODA LEITURA DA IDENTIDADE É A DE EULER: se a taxa de variação de `f` é `−L` vezes o
próprio valor e `f(0) = 1`, então `f = e^{−L·t}`; em particular `f` nunca toca o zero. -/
theorem toda_leitura_da_identidade_e_a_de_euler {L : ℝ} {f : ℝ → ℝ}
    (hf : ∀ t, HasDerivAt f (-L * f t) t) (h0 : f 0 = 1) :
    (∀ t, f t = leituraDeEuler L t) ∧ ∀ t, f t ≠ 0 := by
  set g : ℝ → ℝ := fun t => f t * Real.exp (L * t) with hg
  have hgd : ∀ t, HasDerivAt g 0 t := by
    intro t
    have he : HasDerivAt (fun t => Real.exp (L * t)) (Real.exp (L * t) * L) t := by
      have := ((hasDerivAt_id t).const_mul L).exp
      simpa using this
    have := (hf t).mul he
    rw [show (0 : ℝ) = -L * f t * Real.exp (L * t) + f t * (Real.exp (L * t) * L) by ring]
    exact this
  have hconst : ∀ t, g t = g 0 := fun t =>
    is_const_of_deriv_eq_zero (fun x => (hgd x).differentiableAt) (fun x => (hgd x).deriv) t 0
  have hg0 : g 0 = 1 := by simp [hg, h0]
  have key : ∀ t, f t = leituraDeEuler L t := by
    intro t
    have h1 : f t * Real.exp (L * t) = 1 := by
      have := hconst t
      rw [hg0] at this
      exact this
    unfold leituraDeEuler
    rw [Real.exp_neg]
    exact eq_inv_of_mul_eq_one_left h1
  exact ⟨key, fun t => by rw [key t]; exact (leituraDeEuler_pos L t).ne'⟩

/-- ★★★★ `√e` É O RADICAL DA IDENTIDADE: `e^{1/2}` é o único `r > 0` com `r·r = e`, `ln √e = 1/2`,
e a leitura de Euler de um nat lida na metade do tempo é `1/√e`, o radical do passo de um nat. -/
theorem a_raiz_de_e_e_o_radical_da_identidade :
    Real.exp (1 / 2) * Real.exp (1 / 2) = Real.exp 1 ∧
    (∀ r : ℝ, 0 < r → r * r = Real.exp 1 → r = Real.exp (1 / 2)) ∧
    Real.log (Real.exp (1 / 2)) = 1 / 2 ∧
    leituraDeEuler 1 (1 / 2) = (Real.exp (1 / 2))⁻¹ ∧
    leituraDeEuler 1 (1 / 2) = Real.sqrt (leituraDeEuler 1 1) := by
  have hprod : Real.exp (1 / 2) * Real.exp (1 / 2) = Real.exp 1 := by
    rw [← Real.exp_add]; norm_num
  refine ⟨hprod, fun r hr h => ?_, Real.log_exp _, ?_, ?_⟩
  · have h1 := Real.sqrt_mul_self hr.le
    have h2 := Real.sqrt_mul_self (Real.exp_pos (1 / 2 : ℝ)).le
    rw [h, ← hprod, h2] at h1
    exact h1.symm
  · unfold leituraDeEuler
    rw [one_mul, Real.exp_neg]
  · unfold leituraDeEuler
    rw [one_mul, one_mul, show Real.exp (-1) = Real.exp (-(1 / 2)) * Real.exp (-(1 / 2)) by
      rw [← Real.exp_add]; norm_num]
    exact (Real.sqrt_mul_self (Real.exp_pos _).le).symm

/-- ★★★★ `α` É BETATGL LIDO NO RADICAL: com `β = α·√e`, `α = β·e^{−1/2}`, isto é, betatgl lido
pela leitura de Euler de um nat na metade do tempo; `ln(β/α) = 1/2`. -/
theorem alfa_e_betatgl_lido_no_radical {α : ℝ} (hα : 0 < α) :
    α = (α * Real.exp (1 / 2)) * leituraDeEuler 1 (1 / 2) ∧
    Real.log (α * Real.exp (1 / 2) / α) = 1 / 2 := by
  have k := meio_vezes_menos_meio
  refine ⟨?_, ?_⟩
  · unfold leituraDeEuler
    rw [one_mul, mul_assoc, k, mul_one]
  · rw [mul_div_cancel_left₀ _ hα.ne', Real.log_exp]

/-- ★★★★ NA LUZ A DERIVADA DA COMPOSIÇÃO SE ANULA: a soma do corte tem derivada `1 − β` no corte
que chega (o barramento); ela se anula exatamente na luz; e abaixo da luz é a leitura de Euler de
um passo, que só vai a zero quando as nats vão ao infinito. -/
theorem na_luz_a_derivada_da_composicao_se_anula (β γ : ℝ) :
    HasDerivAt (TGLExt.AConstanteDaLuzEOCorte.somaDoCorte β) (1 - β) γ ∧
    (1 - β = 0 ↔ β = 1) ∧ (β < 1 → 1 - β = leituraDeEuler (nats β) 1) := by
  refine ⟨?_, ⟨fun h => by linarith, fun h => by rw [h]; ring⟩, fun hβ => ?_⟩
  · have h := ((hasDerivAt_id γ).const_mul (1 - β)).add_const β
    have hf : TGLExt.AConstanteDaLuzEOCorte.somaDoCorte β = fun y => (1 - β) * id y + β := by
      funext y
      simp only [TGLExt.AConstanteDaLuzEOCorte.somaDoCorte, id]
      ring
    rw [hf]
    exact h.congr_deriv (mul_one _)
  · have := o_passo_e_a_leitura_de_euler hβ 1
    simpa using this

/-- ★★★★ SÍNTESE: O NÚMERO DE EULER LIGA O RADICAL AO ZERO MODULAR. `e` é a base da identidade; o
passo é a leitura de Euler nas suas nats; com compressão o `1` e o zero se distinguem pela
derivada, e o zero só emerge onde a derivada se anula; sem compressão (o traço) o `1` tem a
derivada do zero; toda leitura da identidade é a de Euler e nunca toca o zero; `√e` é o radical
da identidade; e `α` é betatgl lido no radical. -/
theorem o_numero_de_euler_liga_o_radical_ao_zero_modular {β α : ℝ} (h0 : 0 < β) (h1 : β < 1)
    (hα : 0 < α) :
    (HasDerivAt (fun x : ℝ => Real.exp 1 ^ x) 1 0) ∧
    (∀ k : ℕ, (1 - β) ^ k = leituraDeEuler (nats β) k) ∧
    (HasDerivAt (leituraDeEuler (nats β)) (-nats β) 0 ∧
      Tendsto (fun t => -nats β * leituraDeEuler (nats β) t) atTop (𝓝 0)) ∧
    ¬ Tendsto (leituraDeEuler 0) atTop (𝓝 0) ∧
    Real.log (Real.exp (1 / 2)) = 1 / 2 ∧
    α = (α * Real.exp (1 / 2)) * leituraDeEuler 1 (1 / 2) := by
  have hn := nats_pos h0 h1
  obtain ⟨_, hd, _, _, _, hd'⟩ := o_um_e_o_zero_se_distinguem_pela_derivada hn
  exact ⟨((e_e_o_numero_da_identidade (Real.exp_pos 1)).1).mpr rfl,
    o_passo_e_a_leitura_de_euler h1, ⟨hd, hd'⟩, sem_compressao_o_um_tem_a_derivada_do_zero.2,
    Real.log_exp _, (alfa_e_betatgl_lido_no_radical hα).1⟩

/-! ## 6. A meia-nat sozinha não distingue; o radical exige o passo como quadrado de referência

Fala do operador (30/12/2026): «só a face da meia-nat é insuficiente para operar a distinção, o
radical é o termo de compressão porque exige uma matriz de identidade quadrática referencial, o
passo». -/

section Referencia

variable {A : Type*} [Ring A] [Algebra ℝ A] {p : A}

theorem um_ne_zero_da_leitura (hp0 : p ≠ 0) : (1 : A) ≠ 0 := by
  intro h
  apply hp0
  rw [← mul_one p, h, mul_zero]

/-- A leitura não é escalar: uma leitura que não é `0` nem `1` não é múltiplo da identidade. -/
theorem a_leitura_nao_e_escalar (hp : p * p = p) (hp0 : p ≠ 0) (hp1 : p ≠ 1) (t : ℝ) :
    p ≠ t • (1 : A) := by
  intro h
  have h1 := um_ne_zero_da_leitura hp0
  have hsq : (t * t) • (1 : A) = t • (1 : A) := by
    rw [← h]
    calc (t * t) • (1 : A) = (t • (1 : A)) * (t • (1 : A)) := by
          rw [Algebra.smul_mul_assoc, one_mul, smul_smul]
      _ = p * p := by rw [h]
      _ = p := hp
  have htt : t * t = t := smul_left_injective ℝ h1 hsq
  have : t * (t - 1) = 0 := by ring_nf; linarith
  rcases mul_eq_zero.mp this with h0 | h0
  · exact hp0 (by rw [h, h0, zero_smul])
  · exact hp1 (by rw [h, show t = 1 by linarith, one_smul])

/-- PAREDE. A face escalar não é passo: um múltiplo da identidade só é passo no traço. -/
theorem a_face_escalar_nao_e_passo (hp : p * p = p) (hp0 : p ≠ 0) (hp1 : p ≠ 1) (β c : ℝ) :
    passo β p = c • (1 : A) ↔ β = 0 ∧ c = 1 := by
  have h1 := um_ne_zero_da_leitura hp0
  constructor
  · intro h
    have hb : β • p = (c - (1 - β)) • (1 : A) := by
      unfold passo at h
      rw [sub_smul, ← h]
      abel
    by_cases hβ : β = 0
    · refine ⟨hβ, ?_⟩
      rw [hβ, passo_zero] at h
      have : (1 : ℝ) • (1 : A) = c • (1 : A) := by rw [one_smul]; exact h
      exact (smul_left_injective ℝ h1 this).symm
    · exfalso
      apply a_leitura_nao_e_escalar hp hp0 hp1 ((c - (1 - β)) / β)
      rw [div_eq_inv_mul, mul_smul, ← hb, smul_smul, inv_mul_cancel₀ hβ, one_smul]
  · rintro ⟨rfl, rfl⟩
    rw [passo_zero, one_smul]

/-- ★★★★ A FACE ESCALAR NÃO DISTINGUE: `c·1` comprime a leitura e o resto pelo mesmo fator, e só
deixa a leitura intacta quando `c = 1`. -/
theorem a_face_escalar_nao_distingue (hp0 : p ≠ 0) (c : ℝ) :
    (c • (1 : A)) * p = c • p ∧ (c • (1 : A)) * (1 - p) = c • (1 - p) ∧
    (p * (c • (1 : A)) = p ↔ c = 1) := by
  refine ⟨by rw [Algebra.smul_mul_assoc, one_mul], by rw [Algebra.smul_mul_assoc, one_mul], ?_⟩
  rw [mul_smul_comm, mul_one]
  constructor
  · intro h
    have : c • p = (1 : ℝ) • p := by rw [one_smul]; exact h
    exact smul_left_injective ℝ hp0 this
  · rintro rfl
    rw [one_smul]

/-- ★★★★ O RADICAL EXIGE O QUADRADO DE REFERÊNCIA. Com `β ≤ 1`: o radical do passo é um passo (o
de `1 − √(1 − β)`); é o único fator `b ≥ 0` cujo quadrado é o passo; e nenhum escalar tem o passo
como quadrado fora do traço. -/
theorem o_radical_exige_o_quadrado_de_referencia (hp : p * p = p) (hp0 : p ≠ 0) (hp1 : p ≠ 1)
    {β : ℝ} (hβ : β ≤ 1) :
    passo (1 - Real.sqrt (1 - β)) p * passo (1 - Real.sqrt (1 - β)) p = passo β p ∧
    (∀ b : ℝ, 0 ≤ b → fator p b * fator p b = passo β p →
      fator p b = passo (1 - Real.sqrt (1 - β)) p) ∧
    (∀ c : ℝ, (c • (1 : A)) * (c • (1 : A)) = passo β p → β = 0) := by
  have hr : passo (1 - Real.sqrt (1 - β)) p = fator p (Real.sqrt (1 - β)) := by
    rw [passo_eq_fator, sub_sub_cancel]
  have hq : passo β p = fator p (1 - β) := passo_eq_fator β p
  have hrad := o_radical_do_passo hp hp1 (by linarith : (0 : ℝ) ≤ 1 - β)
  refine ⟨by rw [hr, hq]; exact hrad.1, fun b hb h => ?_, fun c h => ?_⟩
  · rw [hq] at h
    rw [hr, hrad.2 b hb h]
  · rw [Algebra.smul_mul_assoc, one_mul, smul_smul] at h
    exact ((a_face_escalar_nao_e_passo hp hp0 hp1 β (c * c)).mp h.symm).1

/-- ★★★★ A MEIA-NAT NO PASSO DISTINGUE. O radical do passo de um nat é o passo de meia nat: fixa
a leitura, multiplica o resto por `e^{−1/2}`, comprime exatamente meia nat e não é escalar; a
mesma meia-nat como face escalar, `e^{−1/2}·1`, comprime a leitura também. -/
theorem a_meia_nat_no_passo_distingue (hp : p * p = p) (hp0 : p ≠ 0) (hp1 : p ≠ 1) :
    passo (1 - Real.exp (-(1 / 2))) p * passo (1 - Real.exp (-(1 / 2))) p =
      passo (1 - Real.exp (-1)) p ∧
    nats (1 - Real.exp (-(1 / 2))) = 1 / 2 ∧
    p * passo (1 - Real.exp (-(1 / 2))) p = p ∧
    (∀ c : ℝ, passo (1 - Real.exp (-(1 / 2))) p ≠ c • (1 : A)) ∧
    p * (Real.exp (-(1 / 2)) • (1 : A)) ≠ p := by
  have he : Real.exp (-(1 / 2)) ≠ 1 := by
    intro h
    have := Real.exp_eq_one_iff (-(1 / 2) : ℝ) |>.mp h
    norm_num at this
  refine ⟨?_, nats_do_corte_da_compressao _, a_contencao_nao_ve_o_passo hp _, fun c h => ?_,
    fun h => he ((a_face_escalar_nao_distingue hp0 _).2.2.mp h)⟩
  · rw [passo_mul hp]
    congr 1
    unfold TGLExt.AConstanteDaLuzEOCorte.somaDoCorte
    rw [show Real.exp (-1) = Real.exp (-(1 / 2)) * Real.exp (-(1 / 2)) by
      rw [← Real.exp_add]; norm_num]
    ring
  · have := (a_face_escalar_nao_e_passo hp hp0 hp1 _ c).mp h
    have h0 : Real.exp (-(1 / 2)) = 1 := by linarith [this.1]
    exact he h0

/-- ★★★★ SÍNTESE: O RADICAL É O TERMO DE COMPRESSÃO. A face escalar da meia-nat comprime tudo pelo
mesmo fator e não é passo; o radical só existe como raiz do passo, o quadrado de referência, e ele
mesmo é um passo; e a meia-nat posta no passo fixa a leitura e comprime só o resto. -/
theorem o_radical_e_o_termo_de_compressao (hp : p * p = p) (hp0 : p ≠ 0) (hp1 : p ≠ 1) :
    (∀ β c : ℝ, passo β p = c • (1 : A) ↔ β = 0 ∧ c = 1) ∧
    (∀ β : ℝ, β ≤ 1 →
      passo (1 - Real.sqrt (1 - β)) p * passo (1 - Real.sqrt (1 - β)) p = passo β p) ∧
    (∀ β : ℝ, β ≤ 1 → ∀ c : ℝ, (c • (1 : A)) * (c • (1 : A)) = passo β p → β = 0) ∧
    p * passo (1 - Real.exp (-(1 / 2))) p = p ∧ p * (Real.exp (-(1 / 2)) • (1 : A)) ≠ p :=
  ⟨a_face_escalar_nao_e_passo hp hp0 hp1,
    fun _ hβ => (o_radical_exige_o_quadrado_de_referencia hp hp0 hp1 hβ).1,
    fun _ hβ => (o_radical_exige_o_quadrado_de_referencia hp hp0 hp1 hβ).2.2,
    (a_meia_nat_no_passo_distingue hp hp0 hp1).2.2.1,
    (a_meia_nat_no_passo_distingue hp hp0 hp1).2.2.2.2⟩

end Referencia

/-! ## 7. O número de Euler é identidade = conjugação

Fala do operador (30/12/2026): «exatamente e por isso o número de euler é uma
identidade=conjugação». -/

section Conjugacao

open ComplexConjugate

/-- ★★★★ O QUADRADO DE REFERÊNCIA É A CONJUGAÇÃO: `eᶻ` vezes o seu conjugado é `e^{2·Re z}`, real
e positivo: a conjugação apaga a fase e deixa só a compressão. -/
theorem exp_vezes_conjugado (z : ℂ) :
    Complex.exp z * conj (Complex.exp z) = ((Real.exp (2 * z.re) : ℝ) : ℂ) := by
  rw [← Complex.exp_conj, ← Complex.exp_add, Complex.add_conj, Complex.ofReal_exp]

/-- ★★★★ IDENTIDADE = CONJUGAÇÃO: `eᶻ·conj(eᶻ) = 1` exatamente quando `z` é imaginário puro; e os
números cujo produto pelo conjugado é a identidade são exatamente as fases `e^{iθ}`. -/
theorem identidade_e_conjugacao :
    (∀ z : ℂ, Complex.exp z * conj (Complex.exp z) = 1 ↔ z.re = 0) ∧
    (∀ w : ℂ, w * conj w = 1 ↔ ∃ θ : ℝ, Complex.exp (θ * Complex.I) = w) := by
  refine ⟨fun z => ?_, fun w => ?_⟩
  · rw [exp_vezes_conjugado]
    constructor
    · intro h
      have h' : Real.exp (2 * z.re) = 1 := by exact_mod_cast h
      have := (Real.exp_eq_one_iff _).mp h'
      linarith
    · intro h
      rw [h]
      simp
  · rw [← Complex.norm_eq_one_iff, Complex.mul_conj, Complex.normSq_eq_norm_sq]
    constructor
    · intro h
      have h' : ‖w‖ ^ 2 = 1 := by exact_mod_cast h
      exact (pow_eq_one_iff_of_nonneg (norm_nonneg w) two_ne_zero).mp h'
    · intro h
      rw [h]
      simp

/-- PAREDE. A meia-nat não é conjugação: `e^{−1/2}` vezes o seu conjugado é `e^{−1}`, não `1`. -/
theorem a_meia_nat_nao_e_fase :
    Complex.exp (-(1 / 2)) * conj (Complex.exp (-(1 / 2))) = ((Real.exp (-1) : ℝ) : ℂ) ∧
    Complex.exp (-(1 / 2)) * conj (Complex.exp (-(1 / 2))) ≠ 1 := by
  have h : Complex.exp (-(1 / 2)) * conj (Complex.exp (-(1 / 2))) =
      ((Real.exp (-1) : ℝ) : ℂ) := by
    rw [exp_vezes_conjugado]
    congr 2
    norm_num
  refine ⟨h, fun h1 => ?_⟩
  have := (identidade_e_conjugacao.1 (-(1 / 2))).mp h1
  norm_num at this

/-- ★★★★ `e^{iπ} = −1` É A INVERSÃO DE PARIDADE: o espelho da leitura é o fator `−1 = e^{iπ}`; o
radical do espelho é a fase `e^{iπ/2} = i`, e o produto de `i` pelo seu conjugado é a identidade.
-/
theorem a_inversao_de_paridade_e_a_sua_fase {A : Type*} [Ring A] [Algebra ℝ A] (p : A) :
    Complex.exp (Real.pi * Complex.I) = -1 ∧
    espelho p = fator p (Complex.exp (Real.pi * Complex.I)).re ∧
    Complex.exp (Real.pi / 2 * Complex.I) = Complex.I ∧
    Complex.I * Complex.I = -1 ∧ Complex.I * conj Complex.I = 1 := by
  have he : Complex.exp (Real.pi * Complex.I) = -1 := Complex.exp_pi_mul_I
  refine ⟨he, ?_, ?_, Complex.I_mul_I, ?_⟩
  · rw [he, espelho_eq_fator]
    simp
  · rw [Complex.exp_mul_I, Complex.cos_pi_div_two, Complex.sin_pi_div_two]
    simp
  · rw [Complex.conj_I]
    simp

/-- ★★★★ A DECOMPOSIÇÃO POLAR É DE EULER: todo `w ≠ 0` é `e^{ln‖w‖}·e^{i·arg w}`: um módulo
positivo (o radical, a compressão) vezes uma fase (a conjugação, cujo produto pelo conjugado é a
identidade). -/
theorem a_decomposicao_polar_e_de_euler {w : ℂ} (hw : w ≠ 0) :
    w = ((Real.exp (Real.log ‖w‖) : ℝ) : ℂ) * Complex.exp (Complex.arg w * Complex.I) ∧
    0 < Real.exp (Real.log ‖w‖) ∧
    Complex.exp (Complex.arg w * Complex.I) * conj (Complex.exp (Complex.arg w * Complex.I)) =
      1 := by
  refine ⟨?_, Real.exp_pos _, (identidade_e_conjugacao.2 _).mpr ⟨Complex.arg w, rfl⟩⟩
  rw [Real.exp_log (norm_pos_iff.mpr hw)]
  exact (Complex.norm_mul_exp_arg_mul_I w).symm

/-- ★★★★ O RADICAL DE UM NAT COM QUALQUER FASE: para todo `θ`, `X = e^{−1/2 + iθ}` tem módulo
`e^{−1/2} = 1/√e`, e `X·conj X = e^{−1}`, o fator do passo de um nat: a fase não muda o quadrado de
referência. -/
theorem o_radical_de_um_nat_com_qualquer_fase (θ : ℝ) :
    ‖Complex.exp (-(1 / 2) + θ * Complex.I)‖ = Real.exp (-(1 / 2)) ∧
    Complex.exp (-(1 / 2) + θ * Complex.I) * conj (Complex.exp (-(1 / 2) + θ * Complex.I)) =
      ((Real.exp (-1) : ℝ) : ℂ) := by
  have hre : (-(1 / 2) + θ * Complex.I : ℂ).re = -(1 / 2) := by simp
  refine ⟨by rw [Complex.norm_exp, hre], ?_⟩
  rw [exp_vezes_conjugado, hre]
  norm_num

/-- ★★★ `e` CONJUGA A SOMA NO PRODUTO: as nats somam onde os barramentos se multiplicam. -/
theorem e_conjuga_a_soma_no_produto {β γ : ℝ} (hβ : β < 1) (hγ : γ < 1) :
    1 - TGLExt.AConstanteDaLuzEOCorte.somaDoCorte β γ = Real.exp (-(nats β + nats γ)) ∧
    Real.exp (-(nats β + nats γ)) = Real.exp (-nats β) * Real.exp (-nats γ) := by
  refine ⟨?_, by rw [neg_add, Real.exp_add]⟩
  unfold TGLExt.AConstanteDaLuzEOCorte.somaDoCorte nats
  rw [neg_add, neg_neg, neg_neg, Real.exp_add, Real.exp_log (by linarith),
    Real.exp_log (by linarith)]
  ring

/-- ★★★★ SÍNTESE: O NÚMERO DE EULER É IDENTIDADE = CONJUGAÇÃO. Na fase (expoente imaginário) o
produto pelo conjugado é a identidade, e só ali; na compressão (expoente real) o produto pelo
conjugado é o quadrado de referência, e na meia-nat é o passo de um nat; `e^{iπ}` é a inversão de
paridade; todo fator é módulo vezes fase; e `e` leva a soma das nats no produto dos barramentos. -/
theorem o_numero_de_euler_e_identidade_e_conjugacao {β γ : ℝ} (hβ : β < 1) (hγ : γ < 1) :
    (∀ z : ℂ, Complex.exp z * conj (Complex.exp z) = 1 ↔ z.re = 0) ∧
    (∀ θ : ℝ, Complex.exp (-(1 / 2) + θ * Complex.I) *
      conj (Complex.exp (-(1 / 2) + θ * Complex.I)) = ((Real.exp (-1) : ℝ) : ℂ)) ∧
    Complex.exp (Real.pi * Complex.I) = -1 ∧
    (∀ w : ℂ, w ≠ 0 →
      w = ((Real.exp (Real.log ‖w‖) : ℝ) : ℂ) * Complex.exp (Complex.arg w * Complex.I)) ∧
    1 - TGLExt.AConstanteDaLuzEOCorte.somaDoCorte β γ = Real.exp (-nats β) * Real.exp (-nats γ) :=
  ⟨identidade_e_conjugacao.1, fun θ => (o_radical_de_um_nat_com_qualquer_fase θ).2,
    Complex.exp_pi_mul_I, fun _ hw => (a_decomposicao_polar_e_de_euler hw).1,
    (e_conjuga_a_soma_no_produto hβ hγ).1.trans (e_conjuga_a_soma_no_produto hβ hγ).2⟩

end Conjugacao

end TGLExt.ALetraEORadicalImpresso
