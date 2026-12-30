import TGLExt.OOperadorDeCompressaoDoRange
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Topology.Algebra.Monoid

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

**Parede, em teorema.**

* ★★★★ `sem_radical_impresso_e_flutuacao`: se nenhum valor do efeito é `1` (nenhum ponto tem o
  radical impresso no valor da luz), o passo repetido apaga tudo: o limite é zero, e nada se
  imprime.

A ligação entre o radical impresso da letra e o `√e` de betatgl é leitura: em teorema, o radical do
passo de um nat é `1/√e` (item 3), e o `√e` de betatgl acrescenta meia nat
(`AEmergenciaDeBetatgl.a_radicalizacao_entropica`). `AFronteira` não se move com este módulo.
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

end TGLExt.ALetraEORadicalImpresso
