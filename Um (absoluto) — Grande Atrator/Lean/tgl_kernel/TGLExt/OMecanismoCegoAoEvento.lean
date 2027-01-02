import TGLExt.OOperadorDeCompressaoDoRange

set_option autoImplicit false

/-!
# O mecanismo é betatgl, cego ao evento (v422, candidato, 31/12/2026)

Fala do operador (31/12): «O mecanismo não é bell; bell é o evento; o mecanismo é betatgl (compressão
do range)». E antes: o estado de Bell «não é um estado de flutuação com permanência, é só um instante
… que retira o campo da inércia impedindo o zero absoluto em tempo finito».

Aqui o mecanismo é o passo de compressão do range `passo β p = (1 − β)·1 + β·p`
(`TGLExt.OOperadorDeCompressaoDoRange`), com `p` a leitura (idempotente). O evento é qualquer estado
`x` em que o passo age. Tudo sem hipótese além de `p² = p`.

**Teoremas.**

1. ★★★★ `o_passo_age_em_todo_estado`: `k` passos agem em TODO estado pela mesma lei,
   `passoᵏ·x = p·x + (1 − β)ᵏ·(1 − p)·x`. A lei não lê o evento: o mecanismo é cego a ele.
2. ★★★★ `o_zero_nao_se_alcanca_em_passos_finitos`: com `β ≠ 1`, o que atravessa (a parte `(1 − p)·x`)
   é zero depois de `k` passos SE E SÓ SE já era zero antes. Nenhum número finito de passos leva ao
   zero o que não era zero. `o_resto_nunca_e_zero`: `(1 − β)ᵏ ≠ 0`.
3. ★★ `na_luz_o_que_atravessa_morre_num_ato`: em `β = 1` (a luz) o que atravessa morre num passo, e a
   luz não se inverte (`so_a_luz_nao_se_inverte`). Em `β = 0` nada acontece (`passo_zero`).
4. ★★ `o_mecanismo_nao_quebra_simetria`: toda simetria `g` da leitura (`g·p = p·g`) que fixa o estado
   fixa o estado depois de `k` passos. O mecanismo não escolhe.
5. ★★★ `a_taxa_da_inatingibilidade`, `o_prazo_exato`: `(1 − β)ᵏ ≤ ε ⇔ −ln ε ≤ k·nats β`; o prazo é
   exatamente `⌈−ln ε / nats β⌉` passos, com `nats β = −ln(1 − β)` por passo.
6. ★★★★★ `betatgl_e_o_mecanismo`: o fecho das seis.

**A parede.** O mecanismo leva tudo à leitura e não escolhe: chegar perto do zero custa
`−ln ε / nats β` passos, que é finito para cada `ε`, mas o zero não chega em passo finito
(fora da luz). Escolher UM Nome não vem do mecanismo; `AFronteira` segue [OPEN].
-/


namespace TGLExt.OMecanismoCegoAoEvento

open TGLExt.AConstanteDaLuzEOCorte TGLExt.OOperadorDeCompressaoDoRange

section Algebra

variable {A : Type*} [Ring A] [Algebra ℝ A] {p : A}

/-! ## 1. O mecanismo age em todo estado pela mesma lei -/

/-- ★★★★ O MECANISMO É CEGO AO EVENTO: `k` passos de betatgl agem em todo estado `x` pela mesma
lei, `x ↦ p·x + (1 − β)ᵏ·(1 − p)·x`. O fator depende só de `β` e de `k`, não do estado. -/
theorem o_passo_age_em_todo_estado (hp : p * p = p) (β : ℝ) (k : ℕ) (x : A) :
    passo β p ^ k * x = p * x + (1 - β) ^ k • ((1 - p) * x) := by
  rw [passo_pow hp]
  unfold passo corteRepetido
  rw [add_mul, smul_mul_assoc, smul_mul_assoc, one_mul, sub_sub_cancel, sub_mul, one_mul]
  module

/-- Na leitura, nenhum passo muda nada; no que atravessa, `k` passos multiplicam por `(1 − β)ᵏ`,
em todo estado. -/
theorem a_leitura_fica_e_o_que_atravessa_encolhe (hp : p * p = p) (β : ℝ) (k : ℕ) (x : A) :
    p * (passo β p ^ k * x) = p * x ∧
      (1 - p) * (passo β p ^ k * x) = (1 - β) ^ k • ((1 - p) * x) := by
  rw [o_passo_age_em_todo_estado hp]
  constructor
  · rw [mul_add, ← mul_assoc, hp, mul_smul_comm, ← mul_assoc, leitura_mul_resto hp, zero_mul,
      smul_zero, add_zero]
  · rw [mul_add, ← mul_assoc, resto_mul_leitura hp, zero_mul, zero_add, mul_smul_comm,
      ← mul_assoc, resto_mul_resto hp]

/-- Um escalar não nulo não anula nada. -/
theorem smul_eq_zero_iff_de_nao_nulo {c : ℝ} (hc : c ≠ 0) (y : A) : c • y = 0 ↔ y = 0 := by
  constructor
  · intro h
    have : c⁻¹ • (c • y) = y := by rw [smul_smul, inv_mul_cancel₀ hc, one_smul]
    rw [← this, h, smul_zero]
  · rintro rfl
    exact smul_zero c

/-- ★★★★ O ZERO NÃO SE ALCANÇA EM PASSOS FINITOS: fora da luz (`β ≠ 1`), o que atravessa só
fica zero depois de `k` passos se já era zero antes. -/
theorem o_zero_nao_se_alcanca_em_passos_finitos (hp : p * p = p) {β : ℝ} (hβ : β ≠ 1) (k : ℕ)
    (x : A) : (1 - p) * (passo β p ^ k * x) = 0 ↔ (1 - p) * x = 0 := by
  rw [(a_leitura_fica_e_o_que_atravessa_encolhe hp β k x).2]
  exact smul_eq_zero_iff_de_nao_nulo (pow_ne_zero k (sub_ne_zero.mpr (Ne.symm hβ))) _

/-- Na luz (`β = 1`) o que atravessa morre num ato: um passo e acabou, em todo estado. -/
theorem na_luz_o_que_atravessa_morre_num_ato (hp : p * p = p) (x : A) :
    (1 - p) * (passo 1 p * x) = 0 := by
  rw [← mul_assoc, o_barramento_carrega_o_passo hp, sub_self, zero_smul, zero_mul]

/-- ★★★ O MECANISMO NÃO QUEBRA SIMETRIA: toda simetria `g` da leitura (`g·p = p·g`) comuta com
o passo; um estado que ela fixa continua fixo depois de qualquer número de passos. -/
theorem o_mecanismo_nao_quebra_simetria (g : A) (hg : g * p = p * g) (β : ℝ) (k : ℕ) (x : A)
    (hx : g * x = x) : g * (passo β p ^ k * x) = passo β p ^ k * x := by
  have hc : Commute g (passo β p) := by
    unfold passo
    refine (Commute.add_right ?_ ?_)
    · exact (Commute.one_right g).smul_right _
    · exact (show Commute g p from hg).smul_right _
  rw [← mul_assoc, (hc.pow_right k).eq, mul_assoc, hx]

end Algebra

/-! ## 2. A taxa da inatingibilidade -/

/-- O resto do passo nunca é zero em passos finitos. -/
theorem o_resto_nunca_e_zero {β : ℝ} (h1 : β < 1) (k : ℕ) : 0 < (1 - β) ^ k :=
  pow_pos (by linarith) k

/-- ★★★★ A TAXA DA INATINGIBILIDADE: com `β < 1` e `0 < ε`, o resto fica abaixo de `ε`
exatamente quando `k` passos pagam `ln(1/ε)` nats: `(1 − β)ᵏ ≤ ε ⇔ −ln ε ≤ k·nats β`. -/
theorem a_taxa_da_inatingibilidade {β ε : ℝ} (h1 : β < 1) (hε : 0 < ε) (k : ℕ) :
    (1 - β) ^ k ≤ ε ↔ -Real.log ε ≤ k * nats β := by
  have hpos : 0 < (1 - β) ^ k := o_resto_nunca_e_zero h1 k
  rw [← Real.log_le_log_iff hpos hε, Real.log_pow]
  unfold nats
  constructor
  · intro h; linarith
  · intro h; linarith

/-- ★★★★ O PRAZO EXATO: para cada `ε > 0` há um primeiro número de passos, `⌈ln(1/ε)/nats β⌉`,
a partir do qual o resto fica abaixo de `ε`; antes dele, não. Para `ε` nenhum o prazo é zero passos
de resto nulo: o zero exige todos os passos. -/
theorem o_prazo_exato {β ε : ℝ} (h0 : 0 < β) (h1 : β < 1) (hε : 0 < ε) :
    ∀ k : ℕ, (1 - β) ^ k ≤ ε ↔ ⌈-Real.log ε / nats β⌉₊ ≤ k := by
  intro k
  have hn := nats_pos h0 h1
  rw [a_taxa_da_inatingibilidade h1 hε, Nat.ceil_le, div_le_iff₀ hn]

/-- ★★★★★ BETATGL É O MECANISMO. Numa álgebra real com uma leitura própria `p`:
(i) cego ao evento: `k` passos agem em todo estado pela mesma lei;
(ii) o zero não se alcança em passos finitos fora da luz;
(iii) na luz o que atravessa morre num ato, e a luz não se inverte;
(iv) em `β = 0` nada acontece;
(v) o mecanismo não quebra simetria da leitura;
(vi) a taxa: `(1 − β)ᵏ ≤ ε ⇔ −ln ε ≤ k·nats β`. -/
theorem betatgl_e_o_mecanismo {A : Type*} [Ring A] [Algebra ℝ A] {p : A} (hp : p * p = p)
    (hp1 : p ≠ 1) :
    (∀ (β : ℝ) (k : ℕ) (x : A), passo β p ^ k * x = p * x + (1 - β) ^ k • ((1 - p) * x)) ∧
    (∀ β : ℝ, β ≠ 1 → ∀ (k : ℕ) (x : A),
      (1 - p) * (passo β p ^ k * x) = 0 ↔ (1 - p) * x = 0) ∧
    ((∀ x : A, (1 - p) * (passo 1 p * x) = 0) ∧ ¬ IsUnit (passo 1 p)) ∧
    passo 0 p = 1 ∧
    (∀ (g : A), g * p = p * g → ∀ (β : ℝ) (k : ℕ) (x : A), g * x = x →
      g * (passo β p ^ k * x) = passo β p ^ k * x) ∧
    (∀ β ε : ℝ, β < 1 → 0 < ε → ∀ k : ℕ,
      (1 - β) ^ k ≤ ε ↔ -Real.log ε ≤ k * nats β) :=
  ⟨o_passo_age_em_todo_estado hp,
   fun _ hβ => o_zero_nao_se_alcanca_em_passos_finitos hp hβ,
   ⟨na_luz_o_que_atravessa_morre_num_ato hp,
    fun h => ((so_a_luz_nao_se_inverte hp hp1 1).mp h) rfl⟩,
   passo_zero p,
   fun g hg β k x hx => o_mecanismo_nao_quebra_simetria g hg β k x hx,
   fun _ _ h1 hε k => a_taxa_da_inatingibilidade h1 hε k⟩


#print axioms o_passo_age_em_todo_estado
#print axioms a_leitura_fica_e_o_que_atravessa_encolhe
#print axioms smul_eq_zero_iff_de_nao_nulo
#print axioms o_zero_nao_se_alcanca_em_passos_finitos
#print axioms na_luz_o_que_atravessa_morre_num_ato
#print axioms o_mecanismo_nao_quebra_simetria
#print axioms o_resto_nunca_e_zero
#print axioms a_taxa_da_inatingibilidade
#print axioms o_prazo_exato
#print axioms betatgl_e_o_mecanismo

end TGLExt.OMecanismoCegoAoEvento
