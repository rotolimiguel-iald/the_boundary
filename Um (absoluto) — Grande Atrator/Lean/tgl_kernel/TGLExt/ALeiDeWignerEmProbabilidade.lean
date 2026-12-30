import TGLExt.AMatrizDeSinais
import TGLExt.OSemicirculoDeWigner
import Mathlib.Analysis.Matrix.Spectrum
import Mathlib.MeasureTheory.Integral.Bochner.Basic
import Mathlib.Topology.ContinuousMap.Weierstrass

set_option autoImplicit false

namespace TGLExt.ALeiDeWignerEmProbabilidade

open Finset Filter Topology MeasureTheory TGLExt.OsPasseiosDeWigner TGLExt.AMatrizDeSinais
  TGLExt.OSemicirculoDeWigner

variable (N : ℕ)

/-! ## Os autovalores de X/√N e a medida espectral empírica -/

/-- A matriz normalizada `X/√N`. -/
noncomputable def normalizada (ε : Sorteio N) : Matrix (Fin N) (Fin N) ℝ :=
  (Real.sqrt N)⁻¹ • matriz N ε

theorem normalizada_hermitiana (ε : Sorteio N) : (normalizada N ε).IsHermitian := by
  unfold Matrix.IsHermitian
  ext i j
  simp [normalizada, Matrix.conjTranspose_apply, matriz_simetrica N ε j i]

/-- Os `N` autovalores reais de `X/√N`. -/
noncomputable def autovalores (ε : Sorteio N) : Fin N → ℝ :=
  (normalizada_hermitiana N ε).eigenvalues

/-- A MEDIDA ESPECTRAL EMPÍRICA: `μ_N = (1/N) Σᵢ δ_{λᵢ}`. -/
noncomputable def medidaEspectral (ε : Sorteio N) : Measure ℝ :=
  (N : ENNReal)⁻¹ • ∑ i, Measure.dirac (autovalores N ε i)

theorem integral_medidaEspectral (ε : Sorteio N) (f : ℝ → ℝ) :
    ∫ x, f x ∂(medidaEspectral N ε) = (∑ i, f (autovalores N ε i)) / N := by
  unfold medidaEspectral
  rw [integral_smul_measure, integral_finsetSum_measure
    (fun i _ => integrable_dirac enorm_lt_top)]
  simp only [integral_dirac, ENNReal.toReal_inv, ENNReal.toReal_natCast, smul_eq_mul]
  ring

/-- ★★★ O TRAÇO DAS POTÊNCIAS É A SOMA DAS POTÊNCIAS DOS AUTOVALORES (teorema espectral). -/
theorem traco_pow_autovalores (ε : Sorteio N) (m : ℕ) :
    ((normalizada N ε) ^ m).trace = ∑ i, autovalores N ε i ^ m := by
  have hA := normalizada_hermitiana N ε
  have hs := hA.spectral_theorem
  conv_lhs => rw [hs]
  rw [← map_pow, Unitary.conjStarAlgAut_apply, Matrix.diagonal_pow, Matrix.trace_mul_cycle,
    Unitary.coe_star_mul_self, Matrix.one_mul, Matrix.trace_diagonal]
  rfl

/-- ★★★ O momento empírico é o momento da medida espectral empírica. -/
theorem momento_e_integral (ε : Sorteio N) (m : ℕ) :
    momento N m ε = ∫ x, x ^ m ∂(medidaEspectral N ε) := by
  rw [integral_medidaEspectral, ← traco_pow_autovalores]
  rfl

/-! ## O semicírculo é o limite -/

/-- Os momentos do semicírculo de raio 2 (σ = 1) são os limites. -/
theorem momento_do_semicirculo (m : ℕ) :
    ∫ x in (-2 : ℝ)..2, x ^ m * semicirculo 1 x = momentoLimite m := by
  have e : (2 : ℝ) = 2 * 1 := by norm_num
  rcases Nat.even_or_odd m with ⟨k, hk⟩ | ⟨k, hk⟩
  · have hm : m = 2 * k := by omega
    subst hm
    rw [momentoLimite, if_pos (even_two_mul k), show 2 * k / 2 = k by omega, e,
      os_momentos_sao_catalan 1 one_pos k, one_pow, one_mul]
  · subst hk
    rw [momentoLimite, if_neg (Nat.not_even_iff_odd.mpr ⟨k, rfl⟩), e,
      os_momentos_impares_sao_zero 1 k]

/-- ★★★★ A LEI DO SEMICÍRCULO DE WIGNER EM PROBABILIDADE (pelos momentos).
    Para a matriz de Wigner de sinais ±1 e todo `m`, todo `δ > 0`:
    `P(|∫ xᵐ dμ_N − ∫ xᵐ ρ_sc| ≥ δ) → 0` quando `N → ∞`,
    onde `μ_N` é a medida espectral empírica de `X/√N` e `ρ_sc` o semicírculo de raio 2. -/
theorem a_lei_do_semicirculo_em_probabilidade (m : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun N => prob N (fun ε =>
      δ ≤ |∫ x, x ^ m ∂(medidaEspectral N ε) - ∫ x in (-2 : ℝ)..2, x ^ m * semicirculo 1 x|))
      atTop (𝓝 0) := by
  refine (momento_em_probabilidade m hδ).congr fun N => prob_congr N fun ε => ?_
  rw [momento_e_integral, momento_do_semicirculo]

/-- ★★★★ OS MOMENTOS ESPERADOS DA MEDIDA ESPECTRAL CONVERGEM AOS DO SEMICÍRCULO. -/
theorem os_momentos_esperados_convergem (m : ℕ) :
    Tendsto (fun N => esp N (fun ε => ∫ x, x ^ m ∂(medidaEspectral N ε))) atTop
      (𝓝 (∫ x in (-2 : ℝ)..2, x ^ m * semicirculo 1 x)) := by
  rw [momento_do_semicirculo]
  refine (esp_momento_converge m).congr fun N => ?_
  congr 1
  funext ε
  rw [momento_e_integral]

/-- ★★★★ A VARIÂNCIA DOS MOMENTOS DA MEDIDA ESPECTRAL VAI A ZERO. -/
theorem a_variancia_dos_momentos_vai_a_zero (m : ℕ) :
    Tendsto (fun N => var N (fun ε => ∫ x, x ^ m ∂(medidaEspectral N ε))) atTop (𝓝 0) := by
  refine (var_momento_converge m).congr fun N => ?_
  congr 1
  funext ε
  rw [momento_e_integral]

/-! ## Dos momentos às funções contínuas limitadas -/

theorem prob_ou (A B : Sorteio N → Prop) [DecidablePred A] [DecidablePred B] :
    prob N (fun ε => A ε ∨ B ε) ≤ prob N A + prob N B := by
  unfold prob
  rw [filter_or, ← add_div]
  have := card_pos' N
  gcongr
  exact_mod_cast card_union_le _ _

theorem prob_existe {ι : Type*} [DecidableEq ι] (s : Finset ι) (A : ι → Sorteio N → Prop)
    [∀ i, DecidablePred (A i)] :
    prob N (fun ε => ∃ i ∈ s, A i ε) ≤ ∑ i ∈ s, prob N (A i) := by
  induction s using Finset.induction_on with
  | empty => simp [prob]
  | insert a s ha ih =>
    calc prob N (fun ε => ∃ i ∈ insert a s, A i ε)
        ≤ prob N (fun ε => A a ε ∨ ∃ i ∈ s, A i ε) := prob_mono N fun ε h => by simpa using h
      _ ≤ prob N (A a) + prob N (fun ε => ∃ i ∈ s, A i ε) := prob_ou N _ _
      _ ≤ _ := by rw [sum_insert ha]; linarith

theorem continuous_semicirculo (σ : ℝ) : Continuous (semicirculo σ) := by
  unfold semicirculo
  exact (Real.continuous_sqrt.comp (by fun_prop)).div_const _

/-- O momento empírico de um polinômio é a combinação dos momentos. -/
theorem integral_polinomio (ε : Sorteio N) (p : Polynomial ℝ) :
    ∫ x, p.eval x ∂(medidaEspectral N ε)
      = ∑ i ∈ range (p.natDegree + 1), p.coeff i * momento N i ε := by
  simp only [integral_medidaEspectral, momento_e_integral, Polynomial.eval_eq_sum_range]
  rw [sum_comm, sum_div]
  apply sum_congr rfl
  intro i _
  rw [← mul_sum]
  ring

theorem integral_polinomio_semicirculo (p : Polynomial ℝ) :
    ∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x
      = ∑ i ∈ range (p.natDegree + 1), p.coeff i * momentoLimite i := by
  simp only [Polynomial.eval_eq_sum_range, sum_mul]
  have hc : ∀ i, Continuous fun x : ℝ => p.coeff i * x ^ i * semicirculo 1 x := fun i =>
    (by fun_prop : Continuous fun x : ℝ => p.coeff i * x ^ i).mul (continuous_semicirculo 1)
  rw [intervalIntegral.integral_finsetSum fun i _ => (hc i).intervalIntegrable _ _]
  apply sum_congr rfl
  intro i _
  rw [show (fun x => p.coeff i * x ^ i * semicirculo 1 x)
      = fun x => p.coeff i * (x ^ i * semicirculo 1 x) by funext x; ring,
    intervalIntegral.integral_const_mul, momento_do_semicirculo]

/-- ★★★★ POLINÔMIOS: `∫ p dμ_N → ∫ p ρ_sc` em probabilidade, para todo polinômio `p`. -/
theorem polinomio_em_probabilidade (p : Polynomial ℝ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun N => prob N (fun ε => δ ≤ |∫ x, p.eval x ∂(medidaEspectral N ε)
      - ∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x|)) atTop (𝓝 0) := by
  set s := range (p.natDegree + 1)
  set η : ℕ → ℝ := fun i => δ / ((p.natDegree + 1) * (|p.coeff i| + 1))
  have hη : ∀ i, 0 < η i := fun i => by positivity
  have hbound : ∀ N, prob N (fun ε => δ ≤ |∫ x, p.eval x ∂(medidaEspectral N ε)
      - ∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x|)
      ≤ ∑ i ∈ s, prob N (fun ε => η i ≤ |momento N i ε - momentoLimite i|) := by
    intro N
    refine (prob_mono N ?_).trans (prob_existe N s _)
    intro ε hε
    by_contra hcon
    push Not at hcon
    rw [integral_polinomio, integral_polinomio_semicirculo, ← sum_sub_distrib] at hε
    have hd : (0 : ℝ) < p.natDegree + 1 := by positivity
    have : |∑ i ∈ s, (p.coeff i * momento N i ε - p.coeff i * momentoLimite i)| < δ := by
      calc _ ≤ ∑ i ∈ s, |p.coeff i * momento N i ε - p.coeff i * momentoLimite i| :=
            abs_sum_le_sum_abs _ _
        _ = ∑ i ∈ s, |p.coeff i| * |momento N i ε - momentoLimite i| := by
            apply sum_congr rfl
            intro i _
            rw [← mul_sub, abs_mul]
        _ < ∑ _i ∈ s, δ / (p.natDegree + 1) := by
            apply sum_lt_sum_of_nonempty nonempty_range_add_one
            intro i hi
            have h1 := hcon i hi
            have h2 : 0 < |p.coeff i| + 1 := by positivity
            calc |p.coeff i| * |momento N i ε - momentoLimite i|
                ≤ (|p.coeff i| + 1) * |momento N i ε - momentoLimite i| := by
                  gcongr
                  linarith
              _ < (|p.coeff i| + 1) * η i := by gcongr
              _ = δ / (p.natDegree + 1) := by
                  simp only [η]
                  field_simp
        _ = δ := by
            rw [sum_const, card_range, nsmul_eq_mul]
            push_cast
            field_simp
    linarith
  apply squeeze_zero (fun N => prob_nonneg N _) hbound
  have := tendsto_finsetSum s (fun i _ => momento_em_probabilidade i (hη i))
  simpa using this

theorem cota_do_polinomio (p : Polynomial ℝ) {x : ℝ} (hx : 1 ≤ |x|) :
    |p.eval x| ≤ (∑ i ∈ range (p.natDegree + 1), |p.coeff i|) * |x| ^ p.natDegree := by
  rw [Polynomial.eval_eq_sum_range, sum_mul]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i hi => ?_)
  rw [abs_mul, abs_pow]
  exact mul_le_mul_of_nonneg_left
    (pow_le_pow_right₀ hx (by have := mem_range.mp hi; omega)) (abs_nonneg _)

/-- ★★★★ A LEI DO SEMICÍRCULO DE WIGNER EM PROBABILIDADE, PARA A MATRIZ SIMÉTRICA DE SINAIS ±1
    (diagonal incluída, medida uniforme): a medida espectral empírica `μ_N` de `X/√N` converge
    fracamente, em probabilidade, ao semicírculo `ρ_sc(x) = √(4 − x²)/(2π)` em `[−2, 2]`.
    Para toda `f : ℝ → ℝ` contínua e limitada e todo `δ > 0`:
    `P(|∫ f dμ_N − ∫ f ρ_sc| ≥ δ) → 0` quando `N → ∞`. -/
theorem a_medida_espectral_converge (f : ℝ → ℝ) (hf : Continuous f) {B : ℝ}
    (hB : ∀ x, |f x| ≤ B) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun N => prob N (fun ε => δ ≤ |∫ x, f x ∂(medidaEspectral N ε)
      - ∫ x in (-2 : ℝ)..2, f x * semicirculo 1 x|)) atTop (𝓝 0) := by
  set η := δ / 4 with hηdef
  have hη : 0 < η := by positivity
  obtain ⟨p, hp⟩ := exists_polynomial_near_of_continuousOn (-3) 3 f hf.continuousOn η hη
  set d := p.natDegree
  set A := ∑ i ∈ range (d + 1), |p.coeff i|
  have hB0 : 0 ≤ B := (abs_nonneg _).trans (hB 0)
  have hA0 : 0 ≤ A := sum_nonneg fun _ _ => abs_nonneg _
  -- escolhe j com (B + A)·3ᵈ·(C_j + 1)/9ʲ ≤ η e d ≤ 2j
  have hev : ∀ᶠ j in atTop, d ≤ 2 * j ∧ (B + A) * 3 ^ d * ((catalan j : ℝ) + 1) / 9 ^ j ≤ η := by
    have hT : Tendsto (fun j : ℕ => (B + A) * 3 ^ d * 2 * ((4 : ℝ) / 9) ^ j) atTop (𝓝 0) := by
      have := (tendsto_pow_atTop_nhds_zero_of_lt_one (by norm_num : (0 : ℝ) ≤ 4 / 9)
        (by norm_num)).const_mul ((B + A) * 3 ^ d * 2)
      simpa using this
    filter_upwards [eventually_ge_atTop d, hT.eventually (ge_mem_nhds hη)] with j hj1 hj2
    refine ⟨by omega, le_trans ?_ hj2⟩
    have hc : (catalan j : ℝ) + 1 ≤ 2 * 4 ^ j := by
      have h1 := catalan_cota_superior j
      have h2 : (1 : ℝ) ≤ 4 ^ j := one_le_pow₀ (by norm_num)
      have h3 : (catalan j : ℝ) ≤ ((j : ℝ) + 1) * catalan j := by
        have : (0 : ℝ) ≤ catalan j := Nat.cast_nonneg _
        nlinarith [(Nat.cast_nonneg j : (0 : ℝ) ≤ j)]
      linarith
    have h9 : (0 : ℝ) < 9 ^ j := by positivity
    rw [div_le_iff₀ h9, div_pow, mul_assoc ((B + A) * 3 ^ d * 2), div_mul_cancel₀ _ h9.ne']
    have : (0 : ℝ) ≤ (B + A) * 3 ^ d := by positivity
    nlinarith
  obtain ⟨j, hdj, hj⟩ := hev.exists
  set K := (B + A) * 3 ^ d / 9 ^ j
  have hK : 0 ≤ K := by positivity
  have hKC : K * ((catalan j : ℝ) + 1) ≤ η := by
    simp only [K]
    rw [div_mul_eq_mul_div]
    exact hj
  -- a cota pontual |f − p| ≤ η + K x^{2j}
  have hpt : ∀ x, |f x - p.eval x| ≤ η + K * x ^ (2 * j) := by
    intro x
    have hx2 : 0 ≤ x ^ (2 * j) := by rw [pow_mul]; exact pow_nonneg (sq_nonneg x) j
    by_cases hx : x ∈ Set.Icc (-3 : ℝ) 3
    · have := hp x hx
      rw [abs_sub_comm] at this
      nlinarith
    · have hx3 : 3 < |x| := by
        rw [Set.mem_Icc, not_and_or, not_le, not_le] at hx
        rcases hx with hx | hx
        · rw [abs_of_neg (by linarith)]; linarith
        · rw [abs_of_pos (by linarith)]; exact hx
      have hx1 : 1 ≤ |x| := by linarith
      have hpd : 1 ≤ |x| ^ d := one_le_pow₀ hx1
      have h1 : |f x - p.eval x| ≤ (B + A) * |x| ^ d := by
        calc |f x - p.eval x| ≤ |f x| + |p.eval x| := abs_sub _ _
          _ ≤ B + A * |x| ^ d := add_le_add (hB x) (cota_do_polinomio p hx1)
          _ ≤ (B + A) * |x| ^ d := by nlinarith
      have h2 : |x| ^ d * 3 ^ (2 * j - d) ≤ |x| ^ (2 * j) := by
        calc |x| ^ d * 3 ^ (2 * j - d) ≤ |x| ^ d * |x| ^ (2 * j - d) := by
              gcongr
          _ = |x| ^ (2 * j) := by rw [← pow_add]; congr 1; omega
      have h3 : (3 : ℝ) ^ d * 3 ^ (2 * j - d) = 9 ^ j := by
        rw [← pow_add, show d + (2 * j - d) = 2 * j by omega, pow_mul]
        norm_num
      have h4 : |x| ^ (2 * j) = x ^ (2 * j) := by rw [pow_mul, pow_mul, sq_abs]
      have h5 : (B + A) * |x| ^ d ≤ K * x ^ (2 * j) := by
        simp only [K]
        rw [← h4, div_mul_eq_mul_div, le_div_iff₀ (by positivity), ← h3]
        have : (0 : ℝ) ≤ B + A := by positivity
        calc (B + A) * |x| ^ d * (3 ^ d * 3 ^ (2 * j - d))
            = (B + A) * 3 ^ d * (|x| ^ d * 3 ^ (2 * j - d)) := by ring
          _ ≤ (B + A) * 3 ^ d * |x| ^ (2 * j) := by gcongr
      linarith
  -- o lado do semicírculo: |∫ f ρ − ∫ p ρ| ≤ η
  have hsc : |(∫ x in (-2 : ℝ)..2, f x * semicirculo 1 x)
      - ∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x| ≤ η := by
    have hfi : IntervalIntegrable (fun x => f x * semicirculo 1 x) MeasureSpace.volume (-2) 2 :=
      (hf.mul (continuous_semicirculo 1)).intervalIntegrable _ _
    have hpi : IntervalIntegrable (fun x => p.eval x * semicirculo 1 x) MeasureSpace.volume (-2) 2 :=
      ((Polynomial.continuous p).mul (continuous_semicirculo 1)).intervalIntegrable _ _
    rw [show (∫ x in (-2 : ℝ)..2, f x * semicirculo 1 x)
        - ∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x
        = ∫ x in (-2 : ℝ)..2, (f x * semicirculo 1 x - p.eval x * semicirculo 1 x) from
      (intervalIntegral.integral_sub hfi hpi).symm]
    have hm : ∫ x in (-2 : ℝ)..2, η * semicirculo 1 x = η := by
      have h1 := a_massa_e_um 1 one_pos
      norm_num at h1
      rw [intervalIntegral.integral_const_mul, h1, mul_one]
    rw [← hm, ← Real.norm_eq_abs]
    apply intervalIntegral.norm_integral_le_of_norm_le (by norm_num)
    · refine Eventually.of_forall fun x hx => ?_
      rw [Real.norm_eq_abs, ← sub_mul, abs_mul, abs_of_nonneg (a_densidade_nao_e_negativa 1 x)]
      have hx' : x ∈ Set.Icc (-3 : ℝ) 3 := ⟨by linarith [hx.1], by linarith [hx.2]⟩
      have := hp x hx'
      rw [abs_sub_comm] at this
      exact mul_le_mul_of_nonneg_right this.le (a_densidade_nao_e_negativa 1 x)
    · exact (continuous_const.mul (continuous_semicirculo 1)).intervalIntegrable _ _
  -- o lado empírico: |∫ f dμ − ∫ p dμ| ≤ η + K·m_{2j}
  have hemp : ∀ N, 1 ≤ N → ∀ ε : Sorteio N, |∫ x, f x ∂(medidaEspectral N ε)
      - ∫ x, p.eval x ∂(medidaEspectral N ε)| ≤ η + K * momento N (2 * j) ε := by
    intro N hN ε
    have hNpos : (0 : ℝ) < N := by exact_mod_cast hN
    rw [integral_medidaEspectral, integral_medidaEspectral, momento_e_integral,
      integral_medidaEspectral, ← sub_div, ← sum_sub_distrib, abs_div, abs_of_pos hNpos,
      div_le_iff₀ hNpos]
    calc |∑ i, (f (autovalores N ε i) - p.eval (autovalores N ε i))|
        ≤ ∑ i, |f (autovalores N ε i) - p.eval (autovalores N ε i)| := abs_sum_le_sum_abs _ _
      _ ≤ ∑ i, (η + K * autovalores N ε i ^ (2 * j)) := sum_le_sum fun i _ => hpt _
      _ = (η + K * ((∑ i, autovalores N ε i ^ (2 * j)) / N)) * N := by
          rw [sum_add_distrib, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_sum]
          field_simp
  -- a inclusão dos eventos
  have hbound : ∀ N, 1 ≤ N → prob N (fun ε => δ ≤ |∫ x, f x ∂(medidaEspectral N ε)
      - ∫ x in (-2 : ℝ)..2, f x * semicirculo 1 x|)
      ≤ prob N (fun ε => 1 ≤ |momento N (2 * j) ε - momentoLimite (2 * j)|)
        + prob N (fun ε => η ≤ |∫ x, p.eval x ∂(medidaEspectral N ε)
          - ∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x|) := by
    intro N hN
    refine (prob_mono N ?_).trans (prob_ou N _ _)
    intro ε hε
    by_contra hcon
    push Not at hcon
    obtain ⟨h1, h2⟩ := hcon
    have hL : momentoLimite (2 * j) = catalan j := by
      rw [momentoLimite, if_pos (even_two_mul j), show 2 * j / 2 = j by omega]
    rw [hL] at h1
    have hmj : momento N (2 * j) ε < catalan j + 1 := by
      have := (abs_lt.mp h1).2
      linarith
    have hE := hemp N hN ε
    have hKm : K * momento N (2 * j) ε ≤ K * ((catalan j : ℝ) + 1) :=
      mul_le_mul_of_nonneg_left hmj.le hK
    have htri : |∫ x, f x ∂(medidaEspectral N ε) - ∫ x in (-2 : ℝ)..2, f x * semicirculo 1 x|
        ≤ |∫ x, f x ∂(medidaEspectral N ε) - ∫ x, p.eval x ∂(medidaEspectral N ε)|
          + |∫ x, p.eval x ∂(medidaEspectral N ε) - ∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x|
          + |(∫ x in (-2 : ℝ)..2, f x * semicirculo 1 x)
              - ∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x| := by
      have := abs_sub_le (∫ x, f x ∂(medidaEspectral N ε)) (∫ x, p.eval x ∂(medidaEspectral N ε))
        (∫ x in (-2 : ℝ)..2, f x * semicirculo 1 x)
      have := abs_sub_le (∫ x, p.eval x ∂(medidaEspectral N ε))
        (∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x) (∫ x in (-2 : ℝ)..2, f x * semicirculo 1 x)
      rw [abs_sub_comm (∫ x in (-2 : ℝ)..2, p.eval x * semicirculo 1 x)] at this
      linarith
    have hKC : K * ((catalan j : ℝ) + 1) ≤ η := by
      simp only [K]
      rw [div_mul_eq_mul_div]
      exact hj
    linarith
  have hT := (momento_em_probabilidade (2 * j) one_pos).add (polinomio_em_probabilidade p hη)
  rw [add_zero] at hT
  exact squeeze_zero' (Eventually.of_forall fun N => prob_nonneg N _)
    ((eventually_ge_atTop 1).mono hbound) hT

end TGLExt.ALeiDeWignerEmProbabilidade
