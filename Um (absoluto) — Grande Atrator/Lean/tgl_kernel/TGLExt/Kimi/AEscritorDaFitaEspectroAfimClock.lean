import TGLExt.Kimi.AEscreverEspectroAfim

set_option autoImplicit false

namespace TGLExt.Kimi.AEscritorDaFitaEspectroAfimClock

/-- Cota quadrática da soma das quatro fases do escritor: carga, leitura, transferência e cláusulas. -/
theorem escrita_clock_bound (N k L : ℕ) (hN : N ≤ L) (hk : k ≤ L) :
    k * (12 * N + 12) + (N + 7) + ((k + 1) + (2 * k + 1 + (2 * N + 1))) ≤
      16 * L ^ 2 + 16 * L + 16 := by
  have hmul : N * k ≤ L ^ 2 := by
    simpa [pow_two] using Nat.mul_le_mul hN hk
  cases L with
  | zero =>
      have hN0 : N = 0 := Nat.le_zero.mp hN
      have hk0 : k = 0 := Nat.le_zero.mp hk
      subst N
      subst k
      simp
  | succ L =>
      have hsq : L + 1 ≤ (L + 1) ^ 2 := by nlinarith
      nlinarith

#print axioms escrita_clock_bound

end TGLExt.Kimi.AEscritorDaFitaEspectroAfimClock
