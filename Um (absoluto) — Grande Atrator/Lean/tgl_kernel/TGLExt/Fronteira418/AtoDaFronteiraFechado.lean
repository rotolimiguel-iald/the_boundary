import TGLExt.Fronteira418.OOperadorDaFronteira

set_option autoImplicit false

/-!
# O ato da fronteira em forma fechada

`o_ato_da_fronteira_fechado`: para todo `n` e todo acoplamento, o ato da fronteira é
`⌊n·ln 2 / (−ln(1 − betatgl))⌋₊ + 1`; a busca (`Nat.find`) da definição sai da conta.
`o_referencial_e_exato_logaritmico`: o ato `k` tem o referencial se e só se `n·ln 2 < k·(−ln(1 − betatgl))`.

**Parede.** É conta de atos, não de passos de fita: nada aqui habita `AFronteira`, que segue [OPEN].
-/

namespace Fronteira418.OperadorDaFronteira

/-- Forma logarítmica da condição exata do referencial. -/
theorem o_referencial_e_exato_logaritmico (n : ℕ) (c : TGLExt.TGLCoupling) (k : ℕ) :
    Referencial n (passo c) k ↔
      (n : ℝ) * Real.log 2 < (k : ℝ) * (-Real.log (passo c)) := by
  rw [o_referencial_e_exato (passo_nao_negativo c) (passo_no_maximo_um c)]
  have h2 : (0 : ℝ) < 2 ^ n := by positivity
  have hp : 0 < passo c ^ k := pow_pos (passo_positivo c) _
  constructor
  · intro h
    have hl := Real.log_lt_log (mul_pos h2 hp) h
    rw [Real.log_one, Real.log_mul h2.ne' hp.ne', Real.log_pow, Real.log_pow] at hl
    linarith
  · intro h
    apply (Real.log_lt_log_iff (mul_pos h2 hp) zero_lt_one).mp
    rw [Real.log_one, Real.log_mul h2.ne' hp.ne', Real.log_pow, Real.log_pow]
    linarith

/-- O ato da fronteira é o sucessor do piso da razão entropia/perda logarítmica. -/
theorem o_ato_da_fronteira_fechado (n : ℕ) (c : TGLExt.TGLCoupling) :
    atoDaFronteira n c = ⌊((n : ℝ) * Real.log 2) / (-Real.log (passo c))⌋₊ + 1 := by
  let A : ℝ := ((n : ℝ) * Real.log 2) / (-Real.log (passo c))
  let K : ℕ := ⌊A⌋₊ + 1
  have hD : 0 < -Real.log (passo c) :=
    neg_pos.mpr (Real.log_neg (passo_positivo c) (passo_menor_que_um c))
  have hlog2 : 0 ≤ Real.log 2 := (Real.log_pos (by norm_num)).le
  have hA : 0 ≤ A := by
    exact div_nonneg (mul_nonneg (Nat.cast_nonneg n) hlog2) hD.le
  have hAD : (n : ℝ) * Real.log 2 = A * (-Real.log (passo c)) := by
    dsimp [A]
    symm
    exact div_mul_cancel₀ _ hD.ne'
  have hK : A < (K : ℝ) := by
    simpa [K] using Nat.lt_floor_add_one A
  have hKref : Referencial n (passo c) K := by
    apply (o_referencial_e_exato_logaritmico n c K).mpr
    have hm := mul_lt_mul_of_pos_right hK hD
    rw [← hAD] at hm
    exact hm
  have hprev : ¬ Referencial n (passo c) (K - 1) := by
    intro h
    have hl := (o_referencial_e_exato_logaritmico n c (K - 1)).mp h
    have hkm : K - 1 = ⌊A⌋₊ := by simp [K]
    rw [hkm] at hl
    have hm := mul_le_mul_of_nonneg_right (Nat.floor_le hA) hD.le
    linarith
  have hk := (o_ato_da_fronteira_e_unico (n := n) c K).mp
    ⟨hKref, hprev, by simp [K]⟩
  simpa [K, A] using hk.symm

end Fronteira418.OperadorDaFronteira
