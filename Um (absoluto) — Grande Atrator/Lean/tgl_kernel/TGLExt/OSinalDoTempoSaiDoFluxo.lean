import TGLExt.OSinalDoTempoNosRelogios

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# O sinal do tempo sai do fluxo modular das cunhas

A covariância de um estado é positiva e nunca dá o sinal do tempo (`OSinalDoTempoNosRelogios`); e na álgebra nenhum relógio é
o tempo (`OTempoNaoEUmRelogio`). Leitura [INPUT]: neste módulo o dado é a matriz do impulso `impulsoNoEixo`, de Lorentz por
construção (`impulsoNoEixo_guarda_eta`); onde os comentários dizem fluxo modular da cunha, lê-se
essa matriz. Que ela é a ação do fluxo modular da cunha nos deslocamentos é teorema em
`OSinalDoTempoNasCunhasDaLuz`, para Maxwell livre no Minkowski plano [KNOWN: Bisognano e
Wichmann, 1975]. Aqui se prova que dessa ação saem o sinal, a forma a menos de escala, a reta do
tempo e a regra de transporte.

* ★★★★ `o_que_o_fluxo_estica_e_luz`: se uma forma `B` é guardada por `M` e `M v = r v` com `r² ≠ 1`, então `B(v,v) = 0`.
* ★★★★★ `uma_cunha_da_o_sinal`: uma forma guardada por UM instante (`χ ≠ 0`) do fluxo de UMA cunha tem `B_kk = −B_00` e
  nenhum termo cruzado entre o plano da cunha e a tela. Uma forma positiva nunca é guardada (`a_positiva_nao_e_guardada`).
* ★★★★★ `tres_cunhas_dao_a_metrica`: guardada pelas três cunhas do ponto ⇔ `B = c·η`. Nenhuma simetria de `B` é suposta.
* ★★★★★ `o_tempo_e_a_reta_que_as_tres_movem`: os deslocamentos que as três cunhas movem são a reta de `e_0`; e nenhum
  deslocamento fica parado nas três (`nenhum_deslocamento_fica_parado`).
* ★★★★ `a_energia_escolhe_o_sentido`: a energia não negativa escolhe a metade futura da reta.
* ★★★★★ `a_metrica_da_tetrada_sai_das_cunhas`: na moldura `E`, a forma guardada é `c·Eᵀ η E`; a reta do tempo é a da perna
  zero (`a_perna_zero_e_o_tempo`); trocar de observador muda a reta e não muda a métrica (`o_observador_nao_muda_a_metrica`).
* ★★★★★ `a_regra_de_transporte_sai_do_fluxo`: a conexão que guarda o que as cunhas guardam e tem 1ª ordem nula é uma só, a
  conexão de spin.
* ★★★★★ `os_dois_fluxos_escrevem_a_geometria`: em qualquer tipo, com essa regra o cociclo de Connes tem 1ª ordem nula e
  2ª ordem igual ao Riemann da métrica.

## Estatuto

A forma com os dois sinais é a única guardada pelos impulsos das três cunhas, a menos da escala
`c` (real qualquer, zero e negativo incluídos). Os impulsos são de Lorentz por construção: o
enunciado recupera `η` deles, não a deriva sem eles. Seguem de fora: a escala `c` (unidade), e QUAL campo de cunhas `E(x)` é o do mundo, que é
a lei de campo [OPEN]. `AFronteira` não se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.OSinalDoTempoSaiDoFluxo

open Matrix Filter Topology ChatgptAudit
open TGLExt.ATetradaEAConexaoDeSpin
open OCocicloEmTodoTipo ATorcaoEACurvaturaEmTodoTipo

noncomputable section

/-! ## 1. O que o fluxo estica é luz -/

section Geral

variable {ι : Type*} [Fintype ι] {M B : Matrix ι ι ℝ}

/-- Se `Mᵀ B M = B`, então `B(Mv, Mw) = B(v, w)`. -/
theorem guarda (h : Mᵀ * B * M = B) (v w : ι → ℝ) : (M *ᵥ v) ⬝ᵥ (B *ᵥ (M *ᵥ w)) = v ⬝ᵥ (B *ᵥ w) := by
  conv_rhs => rw [← h]
  rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec v, Matrix.vecMul_transpose]

/-- Dois deslocamentos esticados por `r` e `s` só se veem se `r·s = 1`. -/
theorem so_se_veem_os_inversos (h : Mᵀ * B * M = B) {v w : ι → ℝ} {r s : ℝ} (hv : M *ᵥ v = r • v)
    (hw : M *ᵥ w = s • w) (hrs : r * s ≠ 1) : v ⬝ᵥ (B *ᵥ w) = 0 := by
  have h1 := guarda h v w
  rw [hv, hw, Matrix.mulVec_smul, smul_dotProduct, dotProduct_smul, smul_eq_mul, smul_eq_mul, ← mul_assoc] at h1
  have h2 : (r * s - 1) * (v ⬝ᵥ (B *ᵥ w)) = 0 := by linarith
  exact (mul_eq_zero.mp h2).resolve_left (sub_ne_zero.mpr hrs)

/-- ★★★★ **O QUE O FLUXO ESTICA É LUZ**: numa forma guardada pelo fluxo, todo deslocamento esticado (`r² ≠ 1`) é nulo. -/
theorem o_que_o_fluxo_estica_e_luz (h : Mᵀ * B * M = B) {v : ι → ℝ} {r : ℝ} (hv : M *ᵥ v = r • v) (hr : r * r ≠ 1) :
    v ⬝ᵥ (B *ᵥ v) = 0 := so_se_veem_os_inversos h hv hv hr

/-- ★★★★ UMA FORMA POSITIVA NUNCA É GUARDADA por um fluxo que estica algum deslocamento. A covariância de um estado é
positiva: ela não é a forma do fluxo, em escala nenhuma. -/
theorem a_positiva_nao_e_guardada (hp : ∀ v : ι → ℝ, v ≠ 0 → 0 < v ⬝ᵥ (B *ᵥ v)) {v : ι → ℝ} {r : ℝ} (hv0 : v ≠ 0)
    (hv : M *ᵥ v = r • v) (hr : r * r ≠ 1) : Mᵀ * B * M ≠ B := fun h =>
  (hp v hv0).ne' (o_que_o_fluxo_estica_e_luz h hv hr)

end Geral

/-! ## 2. O impulso de uma cunha -/

/-- [DEF] O IMPULSO da cunha do eixo `i`, com rapidez `χ`: `cosh χ` e `senh χ` no plano `(0, i+1)`, o resto parado. -/
def impulsoNoEixo (i : Fin 3) (χ : ℝ) : Tensor4 := fun a b =>
  if a = b then (if a = 0 ∨ a = i.succ then Real.cosh χ else 1)
  else if (a = 0 ∧ b = i.succ) ∨ (a = i.succ ∧ b = 0) then Real.sinh χ else 0

/-- [DEF] A luz da cunha: `e_0 + e_k` e `e_0 − e_k`. -/
def luzMais (i : Fin 3) : Coordinate4 := Pi.single 0 1 + Pi.single i.succ 1

@[inherit_doc luzMais]
def luzMenos (i : Fin 3) : Coordinate4 := Pi.single 0 1 - Pi.single i.succ 1

theorem impulso_na_luzMais (i : Fin 3) (χ : ℝ) : impulsoNoEixo i χ *ᵥ luzMais i = Real.exp χ • luzMais i := by
  rw [← Real.cosh_add_sinh]
  ext a
  fin_cases i <;> fin_cases a <;>
    simp [impulsoNoEixo, luzMais, Matrix.mulVec, dotProduct, Fin.sum_univ_four]

theorem impulso_na_luzMenos (i : Fin 3) (χ : ℝ) : impulsoNoEixo i χ *ᵥ luzMenos i = Real.exp (-χ) • luzMenos i := by
  have e : Real.sinh χ = Real.cosh χ - Real.exp (-χ) := by rw [← Real.cosh_sub_sinh]; ring
  ext a
  fin_cases i <;> fin_cases a <;>
    simp [impulsoNoEixo, luzMenos, Matrix.mulVec, dotProduct, Fin.sum_univ_four, e] <;> ring

/-- A tela da cunha fica parada. -/
theorem impulso_na_tela (i : Fin 3) (χ : ℝ) {j : Fin 4} (h0 : j ≠ 0) (hi : j ≠ i.succ) :
    impulsoNoEixo i χ *ᵥ Pi.single j 1 = (1:ℝ) • Pi.single j 1 := by
  ext a
  fin_cases i <;> fin_cases j <;> first | exact absurd rfl h0 | exact absurd rfl hi | skip
  all_goals fin_cases a <;> simp [impulsoNoEixo]

/-- O impulso guarda `η`. -/
theorem impulsoNoEixo_guarda_eta (i : Fin 3) (χ : ℝ) : (impulsoNoEixo i χ)ᵀ * eta4 * impulsoNoEixo i χ = eta4 := by
  have h := Real.cosh_sq_sub_sinh_sq χ
  ext a b
  fin_cases i <;> fin_cases a <;> fin_cases b <;>
    simp [impulsoNoEixo, eta4, Matrix.mul_apply, Fin.sum_univ_four, Matrix.diagonal_apply] <;> nlinarith

theorem exp_ne {χ : ℝ} (hχ : χ ≠ 0) : Real.exp χ ≠ 1 := fun h => hχ (Real.exp_eq_one_iff χ |>.mp h)

theorem na_base (B : Tensor4) (a b : Fin 4) :
    (Pi.single a 1 : Fin 4 → ℝ) ⬝ᵥ (B *ᵥ Pi.single b 1) = B a b := by simp

/-! ## 3. Uma cunha dá o sinal -/

/-- ★★★★★ **UMA CUNHA DÁ O SINAL DO TEMPO.** Uma forma guardada pelo fluxo de uma cunha em um só instante `χ ≠ 0` tem sinais
opostos no plano da cunha, `B_kk = −B_00`, e nenhum termo entre o plano e a tela. -/
theorem uma_cunha_da_o_sinal {B : Tensor4} {i : Fin 3} {χ : ℝ} (hχ : χ ≠ 0)
    (h : (impulsoNoEixo i χ)ᵀ * B * impulsoNoEixo i χ = B) :
    B i.succ i.succ = -B 0 0 ∧ B i.succ 0 = -B 0 i.succ ∧
    ∀ j, j ≠ 0 → j ≠ i.succ → B 0 j = 0 ∧ B j 0 = 0 ∧ B i.succ j = 0 ∧ B j i.succ = 0 := by
  have nb : ∀ a b, (Pi.single a 1 : Fin 4 → ℝ) ⬝ᵥ (B *ᵥ Pi.single b 1) = B a b := na_base B
  have hp := impulso_na_luzMais i χ
  have hm := impulso_na_luzMenos i χ
  have e1 : Real.exp χ * Real.exp χ ≠ 1 := by
    rw [← Real.exp_add]; exact exp_ne (by simpa using hχ)
  have e2 : Real.exp (-χ) * Real.exp (-χ) ≠ 1 := by
    rw [← Real.exp_add]; exact exp_ne (by intro h; apply hχ; linarith)
  have pp := o_que_o_fluxo_estica_e_luz h hp e1
  have mm := o_que_o_fluxo_estica_e_luz h hm e2
  simp only [luzMais, luzMenos, Matrix.mulVec_add, Matrix.mulVec_sub, add_dotProduct, sub_dotProduct, dotProduct_add,
    dotProduct_sub, nb] at pp mm
  refine ⟨by linarith, by linarith, fun j h0 hi => ?_⟩
  have ht := impulso_na_tela i χ h0 hi
  have n1 := so_se_veem_os_inversos h hp ht (by rw [mul_one]; exact exp_ne hχ)
  have n2 := so_se_veem_os_inversos h hm ht (by rw [mul_one]; exact exp_ne (neg_ne_zero.mpr hχ))
  have n3 := so_se_veem_os_inversos h ht hp (by rw [one_mul]; exact exp_ne hχ)
  have n4 := so_se_veem_os_inversos h ht hm (by rw [one_mul]; exact exp_ne (neg_ne_zero.mpr hχ))
  simp only [luzMais, luzMenos, Matrix.mulVec_add, Matrix.mulVec_sub, add_dotProduct, sub_dotProduct, dotProduct_add,
    dotProduct_sub, nb] at n1 n2 n3 n4
  exact ⟨by linarith, by linarith, by linarith, by linarith⟩

/-- ★★★★ As duas direções de luz da cunha são nulas em toda forma guardada. -/
theorem a_luz_da_cunha {B : Tensor4} {i : Fin 3} {χ : ℝ} (hχ : χ ≠ 0) (h : (impulsoNoEixo i χ)ᵀ * B * impulsoNoEixo i χ = B) :
    luzMais i ⬝ᵥ (B *ᵥ luzMais i) = 0 ∧ luzMenos i ⬝ᵥ (B *ᵥ luzMenos i) = 0 := by
  constructor
  · refine o_que_o_fluxo_estica_e_luz h (impulso_na_luzMais i χ) ?_
    rw [← Real.exp_add]; exact exp_ne (by simpa using hχ)
  · refine o_que_o_fluxo_estica_e_luz h (impulso_na_luzMenos i χ) ?_
    rw [← Real.exp_add]; exact exp_ne (by intro h; apply hχ; linarith)

/-! ## 4. Três cunhas dão a métrica -/

/-- [DEF] `B` É GUARDADA PELAS TRÊS CUNHAS do ponto: pelo fluxo modular de cada uma, em todo instante. -/
def GuardadaPelasCunhas (B : Tensor4) : Prop := ∀ i χ, (impulsoNoEixo i χ)ᵀ * B * impulsoNoEixo i χ = B

/-- ★★★★★ TRÊS CUNHAS, UM INSTANTE DE CADA: a forma guardada é múltipla de `η`. Nenhuma simetria de `B` é suposta. -/
theorem um_instante_de_cada_cunha_basta {B : Tensor4}
    (h : ∀ i, ∃ χ : ℝ, χ ≠ 0 ∧ (impulsoNoEixo i χ)ᵀ * B * impulsoNoEixo i χ = B) : B = B 0 0 • eta4 := by
  obtain ⟨χ0, h0, g0⟩ := h 0
  obtain ⟨χ1, h1, g1⟩ := h 1
  obtain ⟨χ2, h2, g2⟩ := h 2
  obtain ⟨a0, b0, c0⟩ := uma_cunha_da_o_sinal h0 g0
  obtain ⟨a1, b1, c1⟩ := uma_cunha_da_o_sinal h1 g1
  obtain ⟨a2, b2, c2⟩ := uma_cunha_da_o_sinal h2 g2
  have c02 := c0 2 (by decide) (by decide)
  have c03 := c0 3 (by decide) (by decide)
  have c11 := c1 1 (by decide) (by decide)
  have c13 := c1 3 (by decide) (by decide)
  simp only [show Fin.succ (0 : Fin 3) = 1 from rfl, show Fin.succ (1 : Fin 3) = 2 from rfl,
    show Fin.succ (2 : Fin 3) = 3 from rfl] at a0 a1 a2 c02 c03 c11 c13
  ext a b
  fin_cases a <;> fin_cases b <;> simp [eta4, a0, a1, a2, c02, c03, c11, c13]

/-- ★★★★★ **TRÊS CUNHAS DÃO A MÉTRICA**: as formas guardadas pelos fluxos modulares das três cunhas são `c·η`. -/
theorem tres_cunhas_dao_a_metrica (B : Tensor4) : GuardadaPelasCunhas B ↔ ∃ c : ℝ, B = c • eta4 := by
  constructor
  · intro h
    exact ⟨B 0 0, um_instante_de_cada_cunha_basta fun i => ⟨1, one_ne_zero, h i 1⟩⟩
  · rintro ⟨c, rfl⟩ i χ
    rw [Matrix.mul_smul, Matrix.smul_mul, impulsoNoEixo_guarda_eta]

/-! ## 5. A reta do tempo -/

/-- [DEF] `v` É MOVIDO pela cunha `i`: `v = M_χ w − w`, para algum instante. -/
def Movido (i : Fin 3) (v : Coordinate4) : Prop := ∃ (χ : ℝ) (w : Coordinate4), v = impulsoNoEixo i χ *ᵥ w - w

/-- O que a cunha move é o plano dela. -/
theorem movido_sse (i : Fin 3) (v : Coordinate4) : Movido i v ↔ ∀ j, j ≠ 0 → j ≠ i.succ → v j = 0 := by
  constructor
  · rintro ⟨χ, w, rfl⟩ j h0 hi
    fin_cases i <;> fin_cases j <;> first | exact absurd rfl h0 | exact absurd rfl hi | skip
    all_goals simp [impulsoNoEixo, Matrix.mulVec, dotProduct]
  · intro h
    have e1 : Real.exp 1 - 1 ≠ 0 := sub_ne_zero.mpr (exp_ne one_ne_zero)
    have e2 : Real.exp (-1) - 1 ≠ 0 := sub_ne_zero.mpr (exp_ne (by norm_num))
    refine ⟨1, ((v 0 + v i.succ) / 2 / (Real.exp 1 - 1)) • luzMais i +
      ((v 0 - v i.succ) / 2 / (Real.exp (-1) - 1)) • luzMenos i, ?_⟩
    rw [Matrix.mulVec_add, Matrix.mulVec_smul, Matrix.mulVec_smul, impulso_na_luzMais, impulso_na_luzMenos]
    have k : ∀ (a b p q : ℝ) (n m : Coordinate4), a - 1 ≠ 0 → b - 1 ≠ 0 →
        (p / (a - 1)) • a • n + (q / (b - 1)) • b • m - ((p / (a - 1)) • n + (q / (b - 1)) • m) = p • n + q • m := by
      intro a b p q n m ha hb
      ext j
      simp only [Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
      field_simp
      ring
    rw [k _ _ _ _ _ _ e1 e2]
    ext j
    simp only [luzMais, luzMenos, Pi.add_apply, Pi.sub_apply, Pi.smul_apply, smul_eq_mul]
    by_cases h0 : j = 0
    · subst h0
      rw [Pi.single_eq_same, Pi.single_eq_of_ne (Fin.succ_ne_zero i).symm]; ring
    · by_cases hi : j = i.succ
      · subst hi
        rw [Pi.single_eq_same, Pi.single_eq_of_ne h0]; ring
      · rw [h j h0 hi, Pi.single_eq_of_ne h0, Pi.single_eq_of_ne hi]; ring

/-- ★★★★★ **O TEMPO É A RETA QUE AS TRÊS CUNHAS MOVEM**: um deslocamento é movido pelo fluxo modular das três se e só se é
múltiplo de `e_0`. -/
theorem o_tempo_e_a_reta_que_as_tres_movem (v : Coordinate4) : (∀ i, Movido i v) ↔ ∃ r : ℝ, v = r • Pi.single 0 1 := by
  constructor
  · intro h
    refine ⟨v 0, ?_⟩
    have h1 := (movido_sse 1 v).mp (h 1) 1 (by decide) (by decide)
    have h2 := (movido_sse 0 v).mp (h 0) 2 (by decide) (by decide)
    have h3 := (movido_sse 0 v).mp (h 0) 3 (by decide) (by decide)
    ext j
    fin_cases j <;> simp [h1, h2, h3]
  · rintro ⟨r, rfl⟩ i
    refine (movido_sse i _).mpr fun j h0 _ => ?_
    rw [Pi.smul_apply, Pi.single_eq_of_ne h0, smul_zero]

/-- ★★★★ **NENHUM DESLOCAMENTO FICA PARADO** nas três cunhas. Leitura [ONTO]: não há tempo
absoluto, há o tempo de cada moldura. -/
theorem nenhum_deslocamento_fica_parado {v : Coordinate4} (h : ∀ i, ∃ χ : ℝ, χ ≠ 0 ∧ impulsoNoEixo i χ *ᵥ v = v) : v = 0 := by
  have key : ∀ i : Fin 3, v 0 = 0 ∧ v i.succ = 0 := by
    intro i
    obtain ⟨χ, hχ, hv⟩ := h i
    have hv1 : impulsoNoEixo i χ *ᵥ v = (1:ℝ) • v := by rw [one_smul]; exact hv
    have n1 := so_se_veem_os_inversos (impulsoNoEixo_guarda_eta i χ) hv1 (impulso_na_luzMais i χ)
      (by rw [one_mul]; exact exp_ne hχ)
    have n2 := so_se_veem_os_inversos (impulsoNoEixo_guarda_eta i χ) hv1 (impulso_na_luzMenos i χ)
      (by rw [one_mul]; exact exp_ne (neg_ne_zero.mpr hχ))
    fin_cases i <;>
    · simp [luzMais, luzMenos, eta4, Matrix.mulVec_add, Matrix.mulVec_sub, dotProduct_add, dotProduct_sub] at n1 n2 ⊢
      constructor <;> linarith
  ext j
  have k0 := key 0
  have k1 := key 1
  have k2 := key 2
  fin_cases j
  · exact k0.1
  · exact k0.2
  · exact k1.2
  · exact k2.2

/-- ★★★★ **A ENERGIA ESCOLHE O SENTIDO**: um deslocamento `a` tem `η(a,p) ≥ 0` para toda luz futura `p` se e só se está no
cone futuro fechado. -/
theorem a_energia_escolhe_o_sentido (a : Coordinate4) :
    (∀ p : Coordinate4, p 0 = Real.sqrt (p 1 ^ 2 + p 2 ^ 2 + p 3 ^ 2) → 0 ≤ a ⬝ᵥ (eta4 *ᵥ p)) ↔
      Real.sqrt (a 1 ^ 2 + a 2 ^ 2 + a 3 ^ 2) ≤ a 0 := by
  have ex : ∀ p : Coordinate4, a ⬝ᵥ (eta4 *ᵥ p) = a 0 * p 0 - (a 1 * p 1 + a 2 * p 2 + a 3 * p 3) := fun p => by
    simp [eta4, Matrix.mulVec_diagonal, dotProduct, Fin.sum_univ_four]; ring
  set S := a 1 ^ 2 + a 2 ^ 2 + a 3 ^ 2 with hS
  have hS0 : 0 ≤ S := by positivity
  constructor
  · intro h
    rcases hS0.eq_or_lt with hz | hz
    · have h1 := h ![1, 1, 0, 0] (by simp)
      have a1 : a 1 = 0 := by nlinarith [sq_nonneg (a 1), sq_nonneg (a 2), sq_nonneg (a 3)]
      rw [ex] at h1
      rw [← hz, Real.sqrt_zero]
      simpa [a1] using h1
    · have h1 := h ![Real.sqrt S, a 1, a 2, a 3] (by simp [hS])
      rw [ex] at h1
      simp only [Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val] at h1
      have h2 : a 1 * a 1 + a 2 * a 2 + a 3 * a 3 = Real.sqrt S * Real.sqrt S := by
        rw [Real.mul_self_sqrt hS0, hS]; ring
      rw [h2, ← sub_mul] at h1
      have := nonneg_of_mul_nonneg_left h1 (Real.sqrt_pos.mpr hz)
      linarith
  · intro h p hp
    rw [ex, hp]
    set P := p 1 ^ 2 + p 2 ^ 2 + p 3 ^ 2 with hP
    have hP0 : 0 ≤ P := by positivity
    have cs : a 1 * p 1 + a 2 * p 2 + a 3 * p 3 ≤ Real.sqrt S * Real.sqrt P := by
      rw [← Real.sqrt_mul hS0]
      refine Real.le_sqrt_of_sq_le ?_
      rw [hS, hP]
      nlinarith [sq_nonneg (a 1 * p 2 - a 2 * p 1), sq_nonneg (a 1 * p 3 - a 3 * p 1),
        sq_nonneg (a 2 * p 3 - a 3 * p 2)]
    have := mul_le_mul_of_nonneg_right h (Real.sqrt_nonneg P)
    linarith

/-! ## 6. Na moldura do ponto -/

section Moldura

variable {E D : TensorField4} {x : Coordinate4}

/-- [DEF] O fluxo da cunha `i` na moldura do ponto, lido nas coordenadas: `D·Λ_i(χ)·E`. -/
def impulsoNaMoldura (E D : TensorField4) (x : Coordinate4) (i : Fin 3) (χ : ℝ) : Tensor4 := D x * impulsoNoEixo i χ * E x

/-- ★★★★★ **A MÉTRICA DA TÉTRADA SAI DAS CUNHAS**: as formas dos deslocamentos do ponto guardadas pelos fluxos modulares das
três cunhas da moldura `E` são exatamente `c·Eᵀ η E`. -/
theorem a_metrica_da_tetrada_sai_das_cunhas (hED : E x * D x = 1) (hDE : D x * E x = 1) (B : Tensor4) :
    (∀ i χ, (impulsoNaMoldura E D x i χ)ᵀ * B * impulsoNaMoldura E D x i χ = B) ↔
      ∃ c : ℝ, B = c • frameMetricField E x := by
  have hDt : (D x)ᵀ * (E x)ᵀ = 1 := by rw [← Matrix.transpose_mul, hED, Matrix.transpose_one]
  have hEt : (E x)ᵀ * (D x)ᵀ = 1 := by rw [← Matrix.transpose_mul, hDE, Matrix.transpose_one]
  have k : ∀ i χ, (D x)ᵀ * ((impulsoNaMoldura E D x i χ)ᵀ * B * impulsoNaMoldura E D x i χ) * D x =
      (impulsoNoEixo i χ)ᵀ * ((D x)ᵀ * B * D x) * impulsoNoEixo i χ := fun i χ => by
    unfold impulsoNaMoldura
    rw [Matrix.transpose_mul, Matrix.transpose_mul]
    calc _ = ((D x)ᵀ * (E x)ᵀ) * (impulsoNoEixo i χ)ᵀ * (D x)ᵀ * B * D x * impulsoNoEixo i χ * (E x * D x) := by noncomm_ring
      _ = _ := by rw [hDt, hED]; noncomm_ring
  have volta : ∀ X : Tensor4, (E x)ᵀ * ((D x)ᵀ * X * D x) * E x = X := fun X => by
    calc _ = ((E x)ᵀ * (D x)ᵀ) * X * (D x * E x) := by noncomm_ring
      _ = X := by rw [hEt, hDE, Matrix.one_mul, Matrix.mul_one]
  constructor
  · intro h
    obtain ⟨c, hc⟩ := (tres_cunhas_dao_a_metrica ((D x)ᵀ * B * D x)).mp fun i χ => by rw [← k, h]
    refine ⟨c, ?_⟩
    rw [← volta B, hc]
    unfold frameMetricField
    rw [Matrix.mul_smul, Matrix.smul_mul]
  · rintro ⟨c, rfl⟩ i χ
    have h1 : (D x)ᵀ * (c • frameMetricField E x) * D x = c • eta4 := by
      unfold frameMetricField
      rw [Matrix.mul_smul, Matrix.smul_mul]
      congr 1
      calc _ = ((D x)ᵀ * (E x)ᵀ) * eta4 * (E x * D x) := by noncomm_ring
        _ = eta4 := by rw [hDt, hED, Matrix.one_mul, Matrix.mul_one]
    rw [← volta ((impulsoNaMoldura E D x i χ)ᵀ * _ * _), k, h1, (tres_cunhas_dao_a_metrica _).mpr ⟨c, rfl⟩ i χ, ← h1,
      volta]

/-- ★★★★★ **A PERNA ZERO É O TEMPO**: os deslocamentos que as três cunhas da moldura movem são a reta da perna zero `D e_0`,
e nela a métrica vale `1`. -/
theorem a_perna_zero_e_o_tempo (hED : E x * D x = 1) (hDE : D x * E x = 1) (v : Coordinate4) :
    ((∀ i, ∃ (χ : ℝ) (w : Coordinate4), v = impulsoNaMoldura E D x i χ *ᵥ w - w) ↔
      ∃ r : ℝ, v = r • (D x *ᵥ Pi.single 0 1)) ∧
    (D x *ᵥ Pi.single 0 1) ⬝ᵥ (frameMetricField E x *ᵥ (D x *ᵥ Pi.single 0 1)) = 1 := by
  refine ⟨?_, ?_⟩
  · have k : ∀ i (χ : ℝ), (∃ w, v = impulsoNaMoldura E D x i χ *ᵥ w - w) ↔
        ∃ w, E x *ᵥ v = impulsoNoEixo i χ *ᵥ w - w := fun i χ => by
      constructor
      · rintro ⟨w, rfl⟩
        refine ⟨E x *ᵥ w, ?_⟩
        unfold impulsoNaMoldura
        rw [Matrix.mulVec_sub, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, ← Matrix.mul_assoc, ← Matrix.mul_assoc, hED,
          Matrix.one_mul]
      · rintro ⟨w, hw⟩
        refine ⟨D x *ᵥ w, ?_⟩
        have h1 := congrArg (D x *ᵥ ·) hw
        simp only [Matrix.mulVec_sub, Matrix.mulVec_mulVec, hDE, Matrix.one_mulVec] at h1
        unfold impulsoNaMoldura
        rw [h1, Matrix.mulVec_mulVec, Matrix.mul_assoc _ (E x), hED, Matrix.mul_one]
    have h1 := o_tempo_e_a_reta_que_as_tres_movem (E x *ᵥ v)
    unfold Movido at h1
    simp only [k]
    rw [h1]
    constructor
    · rintro ⟨r, hr⟩
      refine ⟨r, ?_⟩
      have h2 := congrArg (D x *ᵥ ·) hr
      simpa only [Matrix.mulVec_mulVec, hDE, Matrix.one_mulVec, Matrix.mulVec_smul] using h2
    · rintro ⟨r, rfl⟩
      exact ⟨r, by rw [Matrix.mulVec_smul, Matrix.mulVec_mulVec, hED, Matrix.one_mulVec]⟩
  · rw [OSinalDoTempoNosRelogios.moldura_na_direcao E D x hED 0]; simp [eta4]

/-- ★★★★ **O OBSERVADOR NÃO MUDA A MÉTRICA**: trocar a moldura por uma transformação de Lorentz muda a reta do tempo e deixa a métrica no lugar. Leitura [ONTO]: o tempo é do
observador; o sinal não é. -/
theorem o_observador_nao_muda_a_metrica (Λ : Tensor4) (hΛ : Λᵀ * eta4 * Λ = eta4) :
    frameMetricField (fun y => Λ * E y) x = frameMetricField E x := by
  unfold frameMetricField
  rw [Matrix.transpose_mul]
  calc _ = (E x)ᵀ * (Λᵀ * eta4 * Λ) * E x := by noncomm_ring
    _ = _ := by rw [hΛ]

end Moldura

/-! ## 7. A regra de transporte -/

/-- [DEF] A CONEXÃO GUARDA O QUE AS CUNHAS GUARDAM: o transporte `ω_μ` deixa parada, em 1ª ordem, toda forma que os fluxos
modulares das três cunhas deixam parada. -/
def GuardaOQueAsCunhasGuardam (U : Set Coordinate4) (ω : ConnectionField4) : Prop :=
  ∀ x ∈ U, ∀ μ, ∀ B, GuardadaPelasCunhas B → (ω x μ)ᵀ * B + B * ω x μ = 0

/-- ★★★★ Isto é exatamente ser de Lorentz (`DeLorentz`). Leitura [ONTO]: a exigência é lida como o
que os fluxos modulares pedem. -/
theorem guarda_sse_de_lorentz (U : Set Coordinate4) (ω : ConnectionField4) :
    GuardaOQueAsCunhasGuardam U ω ↔ DeLorentz U ω := by
  constructor
  · intro h x hx μ
    exact h x hx μ eta4 fun i χ => impulsoNoEixo_guarda_eta i χ
  · intro h x hx μ B hB
    obtain ⟨c, rfl⟩ := (tres_cunhas_dao_a_metrica B).mp hB
    rw [Matrix.mul_smul, Matrix.smul_mul, ← smul_add, h x hx μ, smul_zero]

variable {U : Set Coordinate4} {E D : TensorField4}

/-- ★★★★★ **A REGRA DE TRANSPORTE SAI DO FLUXO MODULAR**: há uma só conexão que guarda o que as cunhas guardam e tem 1ª ordem
nula, e ela é a conexão de spin da tétrada. -/
theorem a_regra_de_transporte_sai_do_fluxo (hU : IsOpen U) (hE : SmoothMatrixOn U E)
    (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (ω : ConnectionField4) :
    (GuardaOQueAsCunhasGuardam U ω ∧ ∀ x ∈ U, ∀ u w, torcao E ω x u w = 0) ↔
      ∀ x ∈ U, ω x = conexaoDeSpin E D x := by
  rw [guarda_sse_de_lorentz]
  have hS := a_conexao_de_spin_e_de_lorentz U hU E D hE hED hDE
  constructor
  · rintro ⟨hL, hT⟩ x hx
    have h1 := (torcao_nula_sse_levi_civita U hU E D ω hE hED hDE hL).mp hT x hx
    funext μ
    have h2 := congrFun h1 μ
    unfold conexaoAfim at h2
    unfold conexaoDeSpin
    rw [← h2, ← Matrix.mul_assoc, hED x hx, Matrix.one_mul, add_sub_cancel_left, Matrix.mul_assoc, hED x hx,
      Matrix.mul_one]
  · intro h
    have hL : DeLorentz U ω := fun x hx μ => by rw [h x hx]; exact hS x hx μ
    refine ⟨hL, (torcao_nula_sse_levi_civita U hU E D ω hE hED hDE hL).mpr fun x hx => ?_⟩
    rw [← conexaoAfim_de_spin E D x (hDE x hx)]
    funext μ
    unfold conexaoAfim
    rw [h x hx]

variable {A : Type*} [CStarAlgebra A] {F : Fluxo A} (L : Pernas F (Fin 4))

/-- ★★★★★ **OS DOIS FLUXOS ESCREVEM A GEOMETRIA**, em álgebra de qualquer tipo. O fluxo modular das cunhas nos deslocamentos diz
o que o transporte guarda; o cociclo de Connes diz a 1ª ordem. Juntos: a regra de transporte é uma só, e a 2ª ordem do cociclo
é a curvatura de Riemann da métrica `Eᵀ η E`, lida nas pernas. -/
theorem os_dois_fluxos_escrevem_a_geometria (hU : IsOpen U) (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D)
    (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (ω : ConnectionField4) (hω : SmoothConnectionOn U ω)
    (hG : GuardaOQueAsCunhasGuardam U ω)
    (h1 : ∀ x ∈ U, ∀ u w t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0) (𝓝 0)) :
    (∀ x ∈ U, ω x = conexaoDeSpin E D x) ∧
    ∀ x ∈ U, ∀ i j v t, Tendsto
      (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x (Pi.single i 1) (Pi.single j 1) v s t - 1)) (𝓝[≠] 0)
      (𝓝 (L.leitura (E x *ᵥ v) (E x *ᵥ (coordinateCurvature (frameLeviCivita E D) x i j *ᵥ v)) t)) := by
  have hT : ∀ x ∈ U, ∀ u w, torcao E ω x u w = 0 := fun x hx u w =>
    (a_primeira_ordem_nula_sse L E ω x u w (smooth_matrix_differentiableAt U hU E hE x hx)).mp (h1 x hx u w)
  have hs := (a_regra_de_transporte_sai_do_fluxo hU hE hED hDE ω).mp ⟨hG, hT⟩
  refine ⟨hs, fun x hx i j v t => ?_⟩
  have h2 := (a_segunda_ordem_e_a_curvatura L E ω x (Pi.single i 1) (Pi.single j 1) v
    (fun μ => smooth_matrix_differentiableAt U hU _ (hω μ) x hx) t).2.2
  have hc : curvatura ω x (Pi.single i 1) (Pi.single j 1) = coordinateCurvature (conexaoDeSpin E D) x i j := by
    rw [curvatura_base]
    have eq : Set.EqOn ω (conexaoDeSpin E D) U := hs
    have ej : ∀ k, tensorFieldJet (fun y => ω y k) x = tensorFieldJet (fun y => conexaoDeSpin E D y k) x := fun k =>
      tensorFieldJet_congr_on U hU _ _ (fun y hy => congrFun (eq hy) k) x hx
    unfold coordinateCurvature connectionFirstJet connectionCurvatureJet
    simp only [ej, eq hx]
  have h3 := (a_conexao_de_spin_da_tetrada U hU E D hE hD hED hDE).2.2.2 x hx i j
  rw [hc, Matrix.mulVec_mulVec, h3, ← Matrix.mulVec_mulVec] at h2
  exact h2

end

end TGLExt.OSinalDoTempoSaiDoFluxo
