import TGLExt.OCoeficienteDeEinsteinHilbert

set_option autoImplicit false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1600000

/-!
# O coeficiente de Einstein–Hilbert no universo de Einstein, e o corte
  [TGLExt; candidato da v421; só Mathlib e `OCoeficienteDeEinsteinHilbert`.]

## A pergunta

`OCoeficienteDeEinsteinHilbert` deixou o coeficiente de Einstein–Hilbert do produto com o triplo do par condicionado a
uma hipótese nomeada: o calor da variedade tem a expansão a₀/t² + a₂/t + O(1) (Seeley–DeWitt–Gilkey, KNOWN), e a
parede «todo valor é alcançado por um único corte Λ». Este módulo faz as duas coisas pedidas:

* **tira a hipótese** numa variedade de dimensão 4 curva, o universo estático de Einstein (euclidiano) S³ × S¹: a
  expansão do calor do Dirac sai em teorema do espectro, pela soma de Poisson (sem núcleo do calor, sem variedade);
* **prova a parede geral do corte**: para todo triplo e toda f, a ação espectral só vê D/Λ; nenhuma regra que leia a
  ação acerta o corte; mudar a escala de D alcança todo valor de Einstein–Hilbert no mesmo corte.

## O que este módulo prova (sem sorry, sem axiom)

**O círculo (comprimento 2π, Dirac −i d/dθ, autovalores n ∈ ℤ).** θ₁(t) = Σₙ e^{−tn²}, peso G(t) = Σₙ n² e^{−tn²}.

1. ★ `a_soma_de_poisson`: θ₁(t) = √(π/t)·θ₁(π²/t) (Mathlib, `Real.tsum_exp_neg_mul_int_sq`).
2. ★ `a_derivada_do_calor`: θ₁′(t) = −G(t) (derivada termo a termo, cota somável).
3. ★★ `a_derivada_da_soma_de_poisson`: θ₁(t)/(2√t) − √t·G(t) = √π·G(π²/t)·π²/t² (derivar a identidade de Poisson;
   a unicidade da derivada faz o resto).

**A esfera S³ (raio 1).** O Dirac de S³ tem autovalores ±(j + 3/2), multiplicidade (j + 1)(j + 2) [KNOWN: Trautman
1995; Bär 1996; Camporesi–Higuchi 1996]. Aqui: λ = k + ½ (k ∈ ℤ) com multiplicidade λ² − ¼ (`o_espectro_de_s3`: é o
mesmo espectro, ±½ com multiplicidade 0).

4. ★★ `o_calor_de_s3_pelo_circulo`: Σ_{λ ∈ ℤ+½} (λ² − ¼) e^{−tλ²} = (G(t/4) − θ₁(t/4))/4 − (G(t) − θ₁(t)/4)
   (os meios inteiros são os ímpares de ½ℤ: separação par/ímpar em ℤ).

**O universo de Einstein S³ × S¹.** D = D_{S³} ⊗ σ₁ + (−i∂_θ) ⊗ σ₂ no fibrado de spin de posto 4 = 2·2; D² = D_{S³}² +
(−∂²_θ), e o calor é θ(t) = 2·θ_{S³}(t)·θ₁(t) (`o_calor_do_universo_e_a_soma_dupla`: é a soma sobre o espectro
conjunto λ² + n²).

5. ★★ `a_formula_dual`: θ(t) = (π/t)(1/t − ½)·(2B − A)·A + (2π³/t³)·A·(G(π²/t) − 8G(4π²/t)), com A = θ₁(π²/t),
   B = θ₁(4π²/t). Exata, para todo t > 0.
6. ★★★ `o_calor_do_universo_de_einstein`: θ tem a expansão a₀ = π, a₂ = −π/2. **A hipótese nomeada sai em teorema.**
   (`o_coeficiente_e_o_de_gilkey`: é o valor de Gilkey, a₀ = 4·Vol/(4π)², a₂ = −(1/(48π²))∫R√g, Vol = 4π³, R = 6.)
7. ★★★ `o_coeficiente_no_universo_com_o_par`: o produto com o triplo do par em H4 tem a expansão
   (4π, −2π(1 + (h₀ − h₁)²)), sem hipótese. `o_sinal_e_fixado`: o coeficiente de Einstein–Hilbert é negativo para
   todo h (o sinal da gravidade que atrai, na convenção −(1/16πG)∫R√g).

**Parede geral: o corte não é fixado.**

8. ★★ `a_acao_espectral_so_ve_a_razao`: para todo espectro finito, toda f e todo s ≠ 0,
   Tr f(sD/(sΛ)) = Tr f(D/Λ). `o_corte_do_calor_so_ve_a_razao`: o mesmo no corte do calor, para todo θ.
9. ★★ `nenhuma_regra_le_o_corte_na_acao`: para toda regra R que leia a ação espectral (f ↦ Tr f(D/Λ)) e devolva um
   corte, e todo triplo finito, R erra em (D, Λ) ou em (2D, 2Λ). O corte não se lê da ação.
10. ★★ `o_calor_escalado`: D ↦ sD leva a expansão (a₀, a₂) em (a₀/s⁴, a₂/s²); `o_universo_de_raio_r`: o universo
    de raio r tem (πr⁴, −(π/2)r²).
11. ★★ `o_corte_nao_e_fixado`: com a₂ ≠ 0, em TODO corte Λ > 0, todo valor v do sinal de a₂ é o termo de
    Einstein–Hilbert de um único triplo da família sD. O triplo fixa a forma e o sinal; o valor (e com ele G) só se
    fixa com uma unidade de comprimento externa ao triplo.
12. ★ `o_corte_cancela_na_razao`: o que o triplo fixa sem corte é o adimensional a₂²/a₀ (o quadrado do termo de
    Einstein–Hilbert sobre o termo cosmológico); no universo de Einstein, π/4 (`a_razao_do_universo_de_einstein`).
13. ★ `betatgl_e_admissivel`: todo valor positivo, betatgl incluído, é o módulo do termo de Einstein–Hilbert do
    produto com o par num único corte, com o sinal fixado; o triplo não o escolhe.

## O que fica citado, e o que NÃO fica tipado

* O espectro do Dirac de S³ e de S¹ entra como definição (os autovalores e as multiplicidades acima), não como
  teorema: o kernel não tem variedade nem operador de Dirac numa variedade [KNOWN: Trautman, Bär, Camporesi–Higuchi].
  A fórmula dual é a de Chamseddine–Connes («The uncanny precision of the spectral action», CMP 293, 2010) no
  corte do calor.
* A expansão de Seeley–DeWitt–Gilkey para TODA variedade compacta de spin de dimensão 4 segue citada (KNOWN); aqui
  ela sai para S³ × S¹. Os momentos gerais f₂, f₄ de f não são tipados: só o corte do calor.
* A identificação do termo de Λ² com −(1/16πG)∫R√g é leitura física; por 9–11 ela não fixa G.
* Validade no kernel não é creditação; este módulo não muda o gate.
-/

namespace TGLExt.OCoeficienteNoUniversoDeEinstein

open TGLExt.OCoeficienteDeEinsteinHilbert
open Filter Topology

/-! ## 1. O círculo: o calor e o peso n² -/

/-- O termo do calor do círculo de comprimento 2π: e^{−t n²} (o Dirac −i d/dθ tem autovalores n ∈ ℤ). -/
noncomputable def termo (t : ℝ) (n : ℤ) : ℝ := Real.exp (-(t * (n : ℝ) ^ 2))

/-- O termo com o peso n²: n² e^{−t n²}. -/
noncomputable def termoPeso (t : ℝ) (n : ℤ) : ℝ := (n : ℝ) ^ 2 * termo t n

/-- O calor do círculo: θ₁(t) = Σₙ e^{−t n²}. -/
noncomputable def calorDoCirculo (t : ℝ) : ℝ := ∑' n : ℤ, termo t n

/-- O peso do círculo: G(t) = Σₙ n² e^{−t n²} = −θ₁′(t). -/
noncomputable def pesoDoCirculo (t : ℝ) : ℝ := ∑' n : ℤ, termoPeso t n

theorem termo_pos (t : ℝ) (n : ℤ) : 0 < termo t n := Real.exp_pos _

theorem termoPeso_nonneg (t : ℝ) (n : ℤ) : 0 ≤ termoPeso t n :=
  mul_nonneg (sq_nonneg _) (termo_pos t n).le

theorem termo_zero (t : ℝ) : termo t 0 = 1 := by simp [termo]

/-- Um inteiro não nulo tem quadrado ≥ 1. -/
theorem um_le_quadrado {n : ℤ} (hn : n ≠ 0) : (1 : ℝ) ≤ (n : ℝ) ^ 2 := by
  have h : (1 : ℝ) ≤ |(n : ℝ)| := by exact_mod_cast Int.one_le_abs hn
  exact (one_le_sq_iff_one_le_abs _).mpr h

/-- xᵏ e^{−x} ≤ k! para x ≥ 0. -/
theorem pow_mul_exp_neg_le (k : ℕ) {x : ℝ} (hx : 0 ≤ x) : x ^ k * Real.exp (-x) ≤ k.factorial := by
  have h := Real.pow_div_factorial_le_exp x hx k
  have hf : (0 : ℝ) < k.factorial := by exact_mod_cast Nat.factorial_pos k
  rw [div_le_iff₀ hf] at h
  have hpos : 0 < Real.exp (-x) := Real.exp_pos _
  calc x ^ k * Real.exp (-x) ≤ (Real.exp x * k.factorial) * Real.exp (-x) :=
        mul_le_mul_of_nonneg_right h hpos.le
    _ = k.factorial * (Real.exp x * Real.exp (-x)) := by ring
    _ = k.factorial := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero, mul_one]

/-- e^{−c/t} / tᵏ ≤ k!/cᵏ para c, t > 0. -/
theorem exp_neg_div_le (k : ℕ) {c t : ℝ} (hc : 0 < c) (ht : 0 < t) :
    Real.exp (-(c / t)) / t ^ k ≤ k.factorial / c ^ k := by
  have h := pow_mul_exp_neg_le k (div_pos hc ht).le
  rw [div_pow, div_mul_eq_mul_div, div_le_iff₀ (pow_pos ht k)] at h
  rw [div_le_div_iff₀ (pow_pos ht k) (pow_pos hc k)]
  linarith

/-- O peso é somável para c > 0: n² e^{−cn²} ≤ (2/c²)·(1/n²). -/
theorem somavel_peso {c : ℝ} (hc : 0 < c) : Summable (termoPeso c) := by
  have hs : Summable (fun n : ℤ => (2 / c ^ 2) * (1 / (n : ℝ) ^ 2)) :=
    (Real.summable_one_div_int_pow.mpr one_lt_two).mul_left _
  refine Summable.of_nonneg_of_le (fun n => termoPeso_nonneg c n) (fun n => ?_) hs
  by_cases hn : n = 0
  · subst hn
    simp [termoPeso]
  · have hn2 : 0 < (n : ℝ) ^ 2 := lt_of_lt_of_le one_pos (um_le_quadrado hn)
    have key : (c * (n : ℝ) ^ 2) ^ 2 * Real.exp (-(c * (n : ℝ) ^ 2)) ≤ 2 := by
      have h := pow_mul_exp_neg_le 2 (mul_pos hc hn2).le
      have h2 : ((Nat.factorial 2 : ℕ) : ℝ) = 2 := by norm_num [Nat.factorial]
      rwa [h2] at h
    have e1 : (2 / c ^ 2) * (1 / (n : ℝ) ^ 2) = 2 / (c ^ 2 * (n : ℝ) ^ 2) := by
      field_simp
    rw [e1, le_div_iff₀ (mul_pos (pow_pos hc 2) hn2)]
    calc termoPeso c n * (c ^ 2 * (n : ℝ) ^ 2)
        = (c * (n : ℝ) ^ 2) ^ 2 * Real.exp (-(c * (n : ℝ) ^ 2)) := by
          simp only [termoPeso, termo]; ring
      _ ≤ 2 := key

/-- O calor do círculo é somável para c > 0. -/
theorem somavel_termo {c : ℝ} (hc : 0 < c) : Summable (termo c) := by
  refine Summable.of_norm_bounded_eventually (somavel_peso hc) ?_
  filter_upwards [Filter.eventually_cofinite_ne 0] with n hn
  rw [Real.norm_eq_abs, abs_of_pos (termo_pos c n)]
  have h1 := um_le_quadrado hn
  have h2 := termo_pos c n
  unfold termoPeso
  nlinarith

/-! ## 2. A soma de Poisson e a sua derivada -/

/-- ★ A SOMA DE POISSON: θ₁(t) = √(π/t)·θ₁(π²/t). -/
theorem a_soma_de_poisson {t : ℝ} (ht : 0 < t) :
    calorDoCirculo t = Real.sqrt (Real.pi / t) * calorDoCirculo (Real.pi ^ 2 / t) := by
  have hπ := Real.pi_pos
  have h := Real.tsum_exp_neg_mul_int_sq (div_pos ht hπ)
  have e1 : ∀ n : ℤ, -Real.pi * (t / Real.pi) * (n : ℝ) ^ 2 = -(t * (n : ℝ) ^ 2) := by
    intro n
    field_simp
  have e2 : ∀ n : ℤ, -Real.pi / (t / Real.pi) * (n : ℝ) ^ 2 = -(Real.pi ^ 2 / t * (n : ℝ) ^ 2) := by
    intro n
    field_simp
  have e3 : (1 : ℝ) / (t / Real.pi) ^ (1 / 2 : ℝ) = Real.sqrt (Real.pi / t) := by
    rw [← Real.sqrt_eq_rpow, one_div, ← Real.sqrt_inv, inv_div]
  simp only [e1, e2, e3] at h
  exact h

/-- ★ A DERIVADA DO CALOR: θ₁′(t) = −G(t), termo a termo, com a cota somável n² e^{−(t/2)n²} em (t/2, ∞). -/
theorem a_derivada_do_calor {t : ℝ} (ht : 0 < t) : HasDerivAt calorDoCirculo (-pesoDoCirculo t) t := by
  have hmem : t ∈ Set.Ioi (t / 2) := by
    simp only [Set.mem_Ioi]
    linarith
  have hd : ∀ (n : ℤ) (y : ℝ), y ∈ Set.Ioi (t / 2) →
      HasDerivAt (fun z => termo z n) (-termoPeso y n) y := by
    intro n y _
    have h1 : HasDerivAt (fun z : ℝ => -(z * (n : ℝ) ^ 2)) (-(1 * (n : ℝ) ^ 2)) y :=
      ((hasDerivAt_id' (x := y)).mul_const ((n : ℝ) ^ 2)).neg
    have h2 := h1.exp
    show HasDerivAt (fun z => Real.exp (-(z * (n : ℝ) ^ 2))) (-termoPeso y n) y
    convert h2 using 1
    simp only [termoPeso, termo]
    ring
  have hb : ∀ (n : ℤ) (y : ℝ), y ∈ Set.Ioi (t / 2) → ‖-termoPeso y n‖ ≤ termoPeso (t / 2) n := by
    intro n y hy
    rw [norm_neg, Real.norm_eq_abs, abs_of_nonneg (termoPeso_nonneg y n)]
    apply mul_le_mul_of_nonneg_left _ (sq_nonneg _)
    apply Real.exp_le_exp.mpr
    have : t / 2 * (n : ℝ) ^ 2 ≤ y * (n : ℝ) ^ 2 :=
      mul_le_mul_of_nonneg_right (le_of_lt (Set.mem_Ioi.mp hy)) (sq_nonneg _)
    linarith
  have h := hasDerivAt_tsum_of_isPreconnected (g := fun n z => termo z n)
    (g' := fun n y => -termoPeso y n) (somavel_peso (half_pos ht)) isOpen_Ioi isPreconnected_Ioi
    hd hb hmem (somavel_termo ht) hmem
  have h' : HasDerivAt (fun z => ∑' n : ℤ, termo z n) (∑' n : ℤ, -termoPeso t n) t := h
  rw [tsum_neg] at h'
  exact h'

/-- ★★ A DERIVADA DA SOMA DE POISSON: θ₁(t)/(2√t) − √t·G(t) = √π·G(π²/t)·π²/t². Sai de derivar
    √t·θ₁(t) = √π·θ₁(π²/t) dos dois lados. -/
theorem a_derivada_da_soma_de_poisson {t : ℝ} (ht : 0 < t) :
    calorDoCirculo t / (2 * Real.sqrt t) - Real.sqrt t * pesoDoCirculo t
      = Real.sqrt Real.pi * (pesoDoCirculo (Real.pi ^ 2 / t) * (Real.pi ^ 2 / t ^ 2)) := by
  have hπ := Real.pi_pos
  have hagree : ∀ z : ℝ, 0 < z →
      Real.sqrt z * calorDoCirculo z = Real.sqrt Real.pi * calorDoCirculo (Real.pi ^ 2 / z) := by
    intro z hz
    rw [a_soma_de_poisson hz, ← mul_assoc, ← Real.sqrt_mul hz.le, mul_div_cancel₀ _ hz.ne']
  have hφ : HasDerivAt (fun z => Real.sqrt z * calorDoCirculo z)
      (1 / (2 * Real.sqrt t) * calorDoCirculo t + Real.sqrt t * (-pesoDoCirculo t)) t :=
    (Real.hasDerivAt_sqrt ht.ne').mul (a_derivada_do_calor ht)
  have hinv : HasDerivAt (fun z : ℝ => Real.pi ^ 2 / z) (-(Real.pi ^ 2) / t ^ 2) t := by
    have h := (hasDerivAt_inv ht.ne').const_mul (Real.pi ^ 2)
    have e : (fun z : ℝ => Real.pi ^ 2 / z) = (fun z : ℝ => Real.pi ^ 2 * z⁻¹) := by
      funext z
      rw [div_eq_mul_inv]
    rw [e]
    exact h.congr_deriv (by ring)
  have hs : 0 < Real.pi ^ 2 / t := div_pos (pow_pos hπ 2) ht
  have hψ : HasDerivAt (fun z => Real.sqrt Real.pi * calorDoCirculo (Real.pi ^ 2 / z))
      (Real.sqrt Real.pi * (-pesoDoCirculo (Real.pi ^ 2 / t) * (-(Real.pi ^ 2) / t ^ 2))) t :=
    ((a_derivada_do_calor hs).comp t hinv).const_mul (Real.sqrt Real.pi)
  have hev : (fun z => Real.sqrt z * calorDoCirculo z)
      =ᶠ[𝓝 t] (fun z => Real.sqrt Real.pi * calorDoCirculo (Real.pi ^ 2 / z)) := by
    filter_upwards [Ioi_mem_nhds ht] with z hz
    exact hagree z hz
  have huniq := (hψ.congr_of_eventuallyEq hev).unique hφ
  calc calorDoCirculo t / (2 * Real.sqrt t) - Real.sqrt t * pesoDoCirculo t
      = 1 / (2 * Real.sqrt t) * calorDoCirculo t + Real.sqrt t * (-pesoDoCirculo t) := by ring
    _ = Real.sqrt Real.pi * (-pesoDoCirculo (Real.pi ^ 2 / t) * (-(Real.pi ^ 2) / t ^ 2)) := huniq.symm
    _ = Real.sqrt Real.pi * (pesoDoCirculo (Real.pi ^ 2 / t) * (Real.pi ^ 2 / t ^ 2)) := by ring

/-! ## 3. A esfera S³: os meios inteiros pelo círculo -/

/-- O termo do Dirac de S³ (raio 1): autovalor λ = k + ½, multiplicidade λ² − ¼, peso e^{−tλ²}. -/
noncomputable def termoS3 (t : ℝ) (k : ℤ) : ℝ :=
  (((k : ℝ) + 1 / 2) ^ 2 - 1 / 4) * Real.exp (-(t * ((k : ℝ) + 1 / 2) ^ 2))

/-- O calor do Dirac de S³: θ_{S³}(t) = Tr e^{−tD²} = Σ_{λ ∈ ℤ+½} (λ² − ¼) e^{−tλ²}. -/
noncomputable def calorDeS3 (t : ℝ) : ℝ := ∑' k : ℤ, termoS3 t k

/-- ★ O ESPECTRO DE S³: os termos são os autovalores ±(j + 3/2) com multiplicidade (j + 1)(j + 2), e ±½ com
    multiplicidade 0. -/
theorem o_espectro_de_s3 (t : ℝ) (j : ℕ) :
    termoS3 t ((j : ℤ) + 1) = ((j : ℝ) + 1) * ((j : ℝ) + 2) * Real.exp (-(t * ((j : ℝ) + 3 / 2) ^ 2))
    ∧ termoS3 t (-((j : ℤ) + 2)) = ((j : ℝ) + 1) * ((j : ℝ) + 2) * Real.exp (-(t * ((j : ℝ) + 3 / 2) ^ 2))
    ∧ termoS3 t 0 = 0 ∧ termoS3 t (-1) = 0 := by
  have e1 : (((j : ℤ) + 1 : ℤ) : ℝ) + 1 / 2 = (j : ℝ) + 3 / 2 := by push_cast; ring
  have e2 : ((-((j : ℤ) + 2) : ℤ) : ℝ) + 1 / 2 = -((j : ℝ) + 3 / 2) := by push_cast; ring
  refine ⟨?_, ?_, ?_, ?_⟩
  · simp only [termoS3, e1]
    ring
  · simp only [termoS3, e2, neg_sq]
    ring
  · simp only [termoS3]
    norm_num
  · simp only [termoS3]
    norm_num

/-- A multiplicidade é não negativa: (k + ½)² − ¼ = k(k + 1) ≥ 0 em ℤ. -/
theorem termoS3_nonneg (t : ℝ) (k : ℤ) : 0 ≤ termoS3 t k := by
  have hk : (0 : ℝ) ≤ ((k : ℝ) + 1 / 2) ^ 2 - 1 / 4 := by
    have e : ((k : ℝ) + 1 / 2) ^ 2 - 1 / 4 = ((k * (k + 1) : ℤ) : ℝ) := by push_cast; ring
    rw [e]
    have : (0 : ℤ) ≤ k * (k + 1) := by
      rcases le_or_gt 0 k with h | h
      · exact mul_nonneg h (by omega)
      · have h1 : k + 1 ≤ 0 := by omega
        nlinarith
    exact_mod_cast this
  exact mul_nonneg hk (Real.exp_pos _).le

/-- Separação par/ímpar de uma soma em ℤ. -/
theorem hasSum_int_par_impar {f : ℤ → ℝ} {a b : ℝ} (he : HasSum (fun k : ℤ => f (2 * k)) a)
    (ho : HasSum (fun k : ℤ => f (2 * k + 1)) b) : HasSum f (a + b) := by
  have h2 : Function.Injective (fun k : ℤ => 2 * k) := mul_right_injective₀ two_ne_zero
  have h2' : Function.Injective (fun k : ℤ => 2 * k + 1) := (add_left_injective 1).comp h2
  refine (h2.hasSum_range_iff.2 he).add_isCompl ?_ (h2'.hasSum_range_iff.2 ho)
  simpa [Function.comp_def] using Int.isCompl_even_odd

/-- A função de ½ℤ que dá o termo do círculo em t/4: m ↦ ((m/2)² − ¼) e^{−t(m/2)²}. -/
noncomputable def termoMeio (t : ℝ) (m : ℤ) : ℝ := (termoPeso (t / 4) m - termo (t / 4) m) / 4

theorem somavel_termoMeio {t : ℝ} (ht : 0 < t) : HasSum (termoMeio t)
    ((pesoDoCirculo (t / 4) - calorDoCirculo (t / 4)) / 4) := by
  have ht4 : 0 < t / 4 := by linarith
  exact ((somavel_peso ht4).hasSum.sub (somavel_termo ht4).hasSum).div_const 4

theorem termoMeio_impar (t : ℝ) (k : ℤ) : termoMeio t (2 * k + 1) = termoS3 t k := by
  simp only [termoMeio, termoS3, termoPeso, termo]
  push_cast
  rw [show t / 4 * (2 * (k : ℝ) + 1) ^ 2 = t * ((k : ℝ) + 1 / 2) ^ 2 by ring]
  ring

theorem termoMeio_par (t : ℝ) (k : ℤ) : termoMeio t (2 * k) = termoPeso t k - termo t k / 4 := by
  simp only [termoMeio, termoPeso, termo]
  push_cast
  rw [show t / 4 * (2 * (k : ℝ)) ^ 2 = t * (k : ℝ) ^ 2 by ring]
  ring

/-- O calor de S³ é somável. -/
theorem hasSum_S3 {t : ℝ} (ht : 0 < t) : HasSum (termoS3 t) (calorDeS3 t) := by
  have hs : Summable (fun k : ℤ => termoMeio t (2 * k + 1)) :=
    (somavel_termoMeio ht).summable.comp_injective
      ((add_left_injective 1).comp (mul_right_injective₀ (two_ne_zero : (2 : ℤ) ≠ 0)))
  have hs' : Summable (termoS3 t) := by
    refine hs.congr (fun k => ?_)
    exact termoMeio_impar t k
  exact hs'.hasSum

/-- ★★ O CALOR DE S³ PELO CÍRCULO: θ_{S³}(t) = (G(t/4) − θ₁(t/4))/4 − (G(t) − θ₁(t)/4). -/
theorem o_calor_de_s3_pelo_circulo {t : ℝ} (ht : 0 < t) :
    calorDeS3 t = (pesoDoCirculo (t / 4) - calorDoCirculo (t / 4)) / 4
      - (pesoDoCirculo t - calorDoCirculo t / 4) := by
  have hpar : HasSum (fun k : ℤ => termoMeio t (2 * k)) (pesoDoCirculo t - calorDoCirculo t / 4) := by
    have h := (somavel_peso ht).hasSum.sub ((somavel_termo ht).hasSum.div_const 4)
    have e : (fun k : ℤ => termoMeio t (2 * k)) = (fun b => termoPeso t b - termo t b / 4) :=
      funext (termoMeio_par t)
    rw [e]
    exact h
  have himpar : HasSum (fun k : ℤ => termoMeio t (2 * k + 1)) (calorDeS3 t) := by
    have h := hasSum_S3 ht
    convert h using 1
    funext k
    exact termoMeio_impar t k
  have h := (hasSum_int_par_impar (f := termoMeio t) hpar himpar).unique (somavel_termoMeio ht)
  linarith

/-! ## 4. O universo de Einstein S³ × S¹: a fórmula dual -/

/-- O calor do Dirac do universo estático de Einstein (euclidiano) S³ × S¹ (raio 1, círculo 2π): posto 4 = 2·2,
    D² = D_{S³}² + (−∂²_θ), θ(t) = 2·θ_{S³}(t)·θ₁(t). -/
noncomputable def calorDoUniversoDeEinstein (t : ℝ) : ℝ := 2 * calorDeS3 t * calorDoCirculo t

/-- ★ O CALOR DO UNIVERSO É A SOMA DUPLA: θ(t) = Σ_{(k, n)} 2(λ² − ¼) e^{−t(λ² + n²)}, λ = k + ½ (o espectro
    conjunto de D²). -/
theorem o_calor_do_universo_e_a_soma_dupla {t : ℝ} (ht : 0 < t) :
    calorDoUniversoDeEinstein t = ∑' z : ℤ × ℤ, 2 * termoS3 t z.1 * termo t z.2 := by
  have h1 : Summable (fun k : ℤ => ‖termoS3 t k‖) :=
    (hasSum_S3 ht).summable.congr (fun k => by rw [Real.norm_eq_abs, abs_of_nonneg (termoS3_nonneg t k)])
  have h2 : Summable (fun n : ℤ => ‖termo t n‖) :=
    (somavel_termo ht).congr (fun n => by rw [Real.norm_eq_abs, abs_of_pos (termo_pos t n)])
  have h := tsum_mul_tsum_of_summable_norm h1 h2
  unfold calorDoUniversoDeEinstein calorDeS3 calorDoCirculo
  rw [mul_assoc, h, ← tsum_mul_left]
  congr 1
  funext z
  ring

/-- ★★ A FÓRMULA DUAL (exata, todo t > 0): com A = θ₁(π²/t), B = θ₁(4π²/t),
    θ(t) = (π/t)(1/t − ½)(2B − A)A + (2π³/t³)·A·(G(π²/t) − 8G(4π²/t)). -/
theorem a_formula_dual {t : ℝ} (ht : 0 < t) :
    calorDoUniversoDeEinstein t
      = Real.pi / t * (1 / t - 1 / 2)
          * ((2 * calorDoCirculo (4 * Real.pi ^ 2 / t) - calorDoCirculo (Real.pi ^ 2 / t))
            * calorDoCirculo (Real.pi ^ 2 / t))
        + 2 * Real.pi ^ 3 / t ^ 3 * calorDoCirculo (Real.pi ^ 2 / t)
          * (pesoDoCirculo (Real.pi ^ 2 / t) - 8 * pesoDoCirculo (4 * Real.pi ^ 2 / t)) := by
  have hπ0 := Real.pi_pos
  have ht4 : 0 < t / 4 := by linarith
  have hP0 := a_soma_de_poisson ht
  have hP1 := a_soma_de_poisson ht4
  have hD0 := a_derivada_da_soma_de_poisson ht
  have hD1 := a_derivada_da_soma_de_poisson ht4
  have hS := o_calor_de_s3_pelo_circulo ht
  have e4 : Real.pi ^ 2 / (t / 4) = 4 * Real.pi ^ 2 / t := by
    field_simp
  obtain ⟨p, hp, hpe⟩ : ∃ p, 0 < p ∧ Real.sqrt Real.pi = p := ⟨_, Real.sqrt_pos.mpr hπ0, rfl⟩
  have hpp : Real.pi = p ^ 2 := by rw [← hpe, Real.sq_sqrt hπ0.le]
  obtain ⟨a, ha, hae⟩ : ∃ a, 0 < a ∧ Real.sqrt t = a := ⟨_, Real.sqrt_pos.mpr ht, rfl⟩
  have hta : t = a ^ 2 := by rw [← hae, Real.sq_sqrt ht.le]
  have hs4 : Real.sqrt (t / 4) = a / 2 := by
    rw [Real.sqrt_div ht.le, hae, show (4 : ℝ) = 2 ^ 2 by norm_num, Real.sqrt_sq (by norm_num)]
  have hq0 : Real.sqrt (Real.pi / t) = p / a := by rw [Real.sqrt_div hπ0.le, hpe, hae]
  have hq1 : Real.sqrt (Real.pi / (t / 4)) = p / (a / 2) := by rw [Real.sqrt_div hπ0.le, hpe, hs4]
  rw [hq0] at hP0
  rw [hq1, e4] at hP1
  rw [hae, hpe] at hD0
  rw [hs4, hpe, e4] at hD1
  unfold calorDoUniversoDeEinstein
  rw [hS]
  generalize calorDoCirculo (Real.pi ^ 2 / t) = A at *
  generalize calorDoCirculo (4 * Real.pi ^ 2 / t) = B at *
  generalize pesoDoCirculo (Real.pi ^ 2 / t) = Gs at *
  generalize pesoDoCirculo (4 * Real.pi ^ 2 / t) = Gs4 at *
  generalize calorDoCirculo t = F0 at *
  generalize calorDoCirculo (t / 4) = F1 at *
  generalize pesoDoCirculo t = G0 at *
  generalize pesoDoCirculo (t / 4) = G1 at *
  have ha0 : a ≠ 0 := ha.ne'
  have hG0 : G0 = (F0 / (2 * a) - p * (Gs * (Real.pi ^ 2 / t ^ 2))) / a := by
    rw [eq_div_iff ha0]
    linarith
  have hG1 : G1 = (F1 / (2 * (a / 2)) - p * (Gs4 * (Real.pi ^ 2 / (t / 4) ^ 2))) / (a / 2) := by
    rw [eq_div_iff (div_pos ha two_pos).ne']
    linarith
  rw [hG0, hG1, hP0, hP1, hpp]
  subst hta
  field_simp
  ring

/-! ## 5. As cotas do lado dual -/

theorem um_le_calor {s : ℝ} (hs : 0 < s) : 1 ≤ calorDoCirculo s := by
  have h := (somavel_termo hs).le_tsum 0 (fun j _ => (termo_pos s j).le)
  rw [termo_zero] at h
  exact h

theorem peso_nonneg (s : ℝ) : 0 ≤ pesoDoCirculo s := tsum_nonneg (fun n => termoPeso_nonneg s n)

theorem termo_acima {s : ℝ} (hs : 1 ≤ s) {n : ℤ} (hn : n ≠ 0) :
    termo s n ≤ Real.exp (1 - s) * termo 1 n := by
  have h1 := um_le_quadrado hn
  simp only [termo]
  rw [← Real.exp_add]
  apply Real.exp_le_exp.mpr
  nlinarith [mul_nonneg (sub_nonneg.mpr hs) (sub_nonneg.mpr h1)]

/-- Para s ≥ 1: θ₁(s) ≤ 1 + e^{1−s}·θ₁(1). -/
theorem o_calor_acima {s : ℝ} (hs : 1 ≤ s) :
    calorDoCirculo s ≤ 1 + Real.exp (1 - s) * calorDoCirculo 1 := by
  have h1 : HasSum (fun n : ℤ => (if n = 0 then (1 : ℝ) else 0) + Real.exp (1 - s) * termo 1 n)
      (1 + Real.exp (1 - s) * calorDoCirculo 1) :=
    (hasSum_ite_eq 0 1).add ((somavel_termo one_pos).hasSum.mul_left _)
  refine hasSum_le (fun n => ?_) (somavel_termo (by linarith)).hasSum h1
  by_cases hn : n = 0
  · subst hn
    rw [if_pos rfl, termo_zero, termo_zero]
    have := Real.exp_pos (1 - s)
    linarith
  · rw [if_neg hn, zero_add]
    exact termo_acima hs hn

/-- Para s ≥ 1: G(s) ≤ e^{1−s}·G(1). -/
theorem o_peso_acima {s : ℝ} (hs : 1 ≤ s) : pesoDoCirculo s ≤ Real.exp (1 - s) * pesoDoCirculo 1 := by
  refine hasSum_le (fun n => ?_) (somavel_peso (by linarith)).hasSum
    ((somavel_peso one_pos).hasSum.mul_left _)
  by_cases hn : n = 0
  · subst hn
    simp [termoPeso]
  · calc termoPeso s n = (n : ℝ) ^ 2 * termo s n := rfl
      _ ≤ (n : ℝ) ^ 2 * (Real.exp (1 - s) * termo 1 n) :=
          mul_le_mul_of_nonneg_left (termo_acima hs hn) (sq_nonneg _)
      _ = Real.exp (1 - s) * termoPeso 1 n := by
          unfold termoPeso
          ring

/-! ## 6. A expansão: a hipótese nomeada sai em teorema -/

/-- ★★★ O CALOR DO UNIVERSO DE EINSTEIN: θ(t) = π/t² − (π/2)/t + O(1) perto de 0⁺. A hipótese `TemExpansao` de
    `o_coeficiente_do_produto` vale, em teorema, com a₀ = π e a₂ = −π/2. -/
theorem o_calor_do_universo_de_einstein :
    TemExpansao calorDoUniversoDeEinstein Real.pi (-(Real.pi / 2)) := by
  have hπ0 := Real.pi_pos
  have hπ3 := Real.pi_gt_three
  set K0 := calorDoCirculo 1 with hK0def
  set K2 := pesoDoCirculo 1 with hK2def
  have hK0 : 1 ≤ K0 := um_le_calor one_pos
  have hK2 : 0 ≤ K2 := peso_nonneg 1
  refine ⟨Real.pi * K0 * (2 + 3 * K0) * (Real.exp 1 * 2 / (Real.pi ^ 2) ^ 2)
      + 2 * Real.pi ^ 3 * ((1 + K0) * (9 * K2)) * (Real.exp 1 * 6 / (Real.pi ^ 2) ^ 3),
    1, one_pos, fun t ht ht1 => ?_⟩
  have hs1 : 1 ≤ Real.pi ^ 2 / t := by
    rw [le_div_iff₀ ht]
    nlinarith
  have hs4 : 1 ≤ 4 * Real.pi ^ 2 / t := by
    rw [le_div_iff₀ ht]
    nlinarith
  -- c = e^{1 − π²/t}
  set c := Real.exp (1 - Real.pi ^ 2 / t) with hcdef
  have hc0 : 0 < c := Real.exp_pos _
  have hc1 : c ≤ 1 := by
    rw [hcdef, Real.exp_le_one_iff]
    linarith
  have hc4 : Real.exp (1 - 4 * Real.pi ^ 2 / t) ≤ c := by
    apply Real.exp_le_exp.mpr
    have : Real.pi ^ 2 / t ≤ 4 * Real.pi ^ 2 / t := by
      apply div_le_div_of_nonneg_right _ ht.le
      nlinarith
    linarith
  have hce : c = Real.exp 1 * Real.exp (-(Real.pi ^ 2 / t)) := by
    rw [hcdef, ← Real.exp_add]
    congr 1
  -- the dual values
  set A := calorDoCirculo (Real.pi ^ 2 / t) with hAdef
  set B := calorDoCirculo (4 * Real.pi ^ 2 / t) with hBdef
  set Gs := pesoDoCirculo (Real.pi ^ 2 / t) with hGsdef
  set Gs4 := pesoDoCirculo (4 * Real.pi ^ 2 / t) with hGs4def
  have hA1 : 1 ≤ A := um_le_calor (div_pos (pow_pos hπ0 2) ht)
  have hB1 : 1 ≤ B := um_le_calor (div_pos (by positivity) ht)
  have hA2 : A ≤ 1 + c * K0 := o_calor_acima hs1
  have hB2 : B ≤ 1 + c * K0 := by
    have h := o_calor_acima hs4
    have : Real.exp (1 - 4 * Real.pi ^ 2 / t) * K0 ≤ c * K0 :=
      mul_le_mul_of_nonneg_right hc4 (by linarith)
    linarith
  have hGs0 : 0 ≤ Gs := peso_nonneg _
  have hGs40 : 0 ≤ Gs4 := peso_nonneg _
  have hGs : Gs ≤ c * K2 := o_peso_acima hs1
  have hGs4 : Gs4 ≤ c * K2 := by
    have h := o_peso_acima hs4
    have : Real.exp (1 - 4 * Real.pi ^ 2 / t) * K2 ≤ c * K2 := mul_le_mul_of_nonneg_right hc4 hK2
    linarith
  -- the error, exactly
  have hθ := a_formula_dual ht
  rw [← hAdef, ← hBdef, ← hGsdef, ← hGs4def] at hθ
  set W := Real.pi / t * (1 / t - 1 / 2) with hWdef
  set X := (2 * B - A) * A - 1 with hXdef
  set Y := A * (Gs - 8 * Gs4) with hYdef
  have herr : calorDoUniversoDeEinstein t - (Real.pi / t ^ 2 + -(Real.pi / 2) / t)
      = W * X + 2 * Real.pi ^ 3 / t ^ 3 * Y := by
    rw [hθ, hWdef, hXdef, hYdef]
    field_simp
    ring
  rw [herr]
  -- |W| ≤ π/t²
  have hW0 : 0 < W := by
    rw [hWdef]
    have : 0 < 1 / t - 1 / 2 := by
      have : 1 < 1 / t := by rw [lt_div_iff₀ ht]; linarith
      linarith
    exact mul_pos (div_pos hπ0 ht) this
  have hW1 : W ≤ Real.pi / t ^ 2 := by
    rw [hWdef]
    have h1 : 1 / t - 1 / 2 ≤ 1 / t := by linarith
    calc Real.pi / t * (1 / t - 1 / 2) ≤ Real.pi / t * (1 / t) :=
          mul_le_mul_of_nonneg_left h1 (div_pos hπ0 ht).le
      _ = Real.pi / t ^ 2 := by field_simp
  -- |X| ≤ c K0 (2 + 3 K0)
  have hX : |X| ≤ c * K0 * (2 + 3 * K0) := by
    rw [hXdef, abs_le]
    have hx0 : 0 ≤ A - 1 := by linarith
    have hy0 : 0 ≤ B - 1 := by linarith
    have hx1 : A - 1 ≤ c * K0 := by linarith
    have hy1 : B - 1 ≤ c * K0 := by linarith
    have hcK : c * K0 ≤ K0 := by nlinarith
    have hcK0 : 0 ≤ c * K0 := mul_nonneg hc0.le (by linarith)
    constructor
    · nlinarith [mul_le_mul hx1 hx1 hx0 hcK0, mul_le_mul_of_nonneg_left hcK hcK0, mul_nonneg hx0 hy0]
    · nlinarith [mul_le_mul hx1 hy1 hy0 hcK0, mul_le_mul_of_nonneg_left hcK hcK0,
        mul_nonneg hx0 hy0, mul_nonneg hx0 hx0]
  -- |Y| ≤ (1 + K0)·9 K2·c
  have hY : |Y| ≤ (1 + K0) * (9 * K2) * c := by
    rw [hYdef, abs_mul, abs_of_pos (by linarith : (0 : ℝ) < A)]
    have hg : |Gs - 8 * Gs4| ≤ 9 * (c * K2) := by
      rw [abs_le]
      have hcK2 : 0 ≤ c * K2 := mul_nonneg hc0.le hK2
      constructor <;> nlinarith
    have hA3 : A ≤ 1 + K0 := by nlinarith [mul_le_mul_of_nonneg_right hc1 (by linarith : (0:ℝ) ≤ K0)]
    calc A * |Gs - 8 * Gs4| ≤ (1 + K0) * (9 * (c * K2)) :=
          mul_le_mul hA3 hg (abs_nonneg _) (by linarith)
      _ = (1 + K0) * (9 * K2) * c := by ring
  -- c/t² and c/t³
  have hct2 : c / t ^ 2 ≤ Real.exp 1 * 2 / (Real.pi ^ 2) ^ 2 := by
    have h := exp_neg_div_le 2 (by positivity : 0 < Real.pi ^ 2) ht
    have h2 : ((Nat.factorial 2 : ℕ) : ℝ) = 2 := by norm_num [Nat.factorial]
    rw [h2] at h
    rw [hce, mul_div_assoc, mul_div_assoc]
    exact mul_le_mul_of_nonneg_left h (Real.exp_pos 1).le
  have hct3 : c / t ^ 3 ≤ Real.exp 1 * 6 / (Real.pi ^ 2) ^ 3 := by
    have h := exp_neg_div_le 3 (by positivity : 0 < Real.pi ^ 2) ht
    have h3 : ((Nat.factorial 3 : ℕ) : ℝ) = 6 := by norm_num [Nat.factorial]
    rw [h3] at h
    rw [hce, mul_div_assoc, mul_div_assoc]
    exact mul_le_mul_of_nonneg_left h (Real.exp_pos 1).le
  -- the two pieces
  have hpart1 : |W * X| ≤ Real.pi * K0 * (2 + 3 * K0) * (Real.exp 1 * 2 / (Real.pi ^ 2) ^ 2) := by
    rw [abs_mul, abs_of_pos hW0]
    calc W * |X| ≤ Real.pi / t ^ 2 * (c * K0 * (2 + 3 * K0)) :=
          mul_le_mul hW1 hX (abs_nonneg _) (by positivity)
      _ = Real.pi * K0 * (2 + 3 * K0) * (c / t ^ 2) := by ring
      _ ≤ Real.pi * K0 * (2 + 3 * K0) * (Real.exp 1 * 2 / (Real.pi ^ 2) ^ 2) :=
          mul_le_mul_of_nonneg_left hct2
            (mul_nonneg (mul_nonneg hπ0.le (by linarith)) (by linarith))
  have hpart2 : |2 * Real.pi ^ 3 / t ^ 3 * Y|
      ≤ 2 * Real.pi ^ 3 * ((1 + K0) * (9 * K2)) * (Real.exp 1 * 6 / (Real.pi ^ 2) ^ 3) := by
    have hq3 : (0 : ℝ) < 2 * Real.pi ^ 3 / t ^ 3 := div_pos (by positivity) (pow_pos ht 3)
    rw [abs_mul, abs_of_pos hq3]
    calc 2 * Real.pi ^ 3 / t ^ 3 * |Y| ≤ 2 * Real.pi ^ 3 / t ^ 3 * ((1 + K0) * (9 * K2) * c) :=
          mul_le_mul_of_nonneg_left hY hq3.le
      _ = 2 * Real.pi ^ 3 * ((1 + K0) * (9 * K2)) * (c / t ^ 3) := by ring
      _ ≤ 2 * Real.pi ^ 3 * ((1 + K0) * (9 * K2)) * (Real.exp 1 * 6 / (Real.pi ^ 2) ^ 3) :=
          mul_le_mul_of_nonneg_left hct3
            (mul_nonneg (by positivity) (mul_nonneg (by linarith) (by linarith)))
  calc |W * X + 2 * Real.pi ^ 3 / t ^ 3 * Y| ≤ |W * X| + |2 * Real.pi ^ 3 / t ^ 3 * Y| := abs_add_le _ _
    _ ≤ _ := add_le_add hpart1 hpart2

/-- ★ O COEFICIENTE É O DE GILKEY: com Vol(S³ × S¹) = 2π²·2π e R = 6, a₀ = 4·Vol/(4π)² = π e
    a₂ = −(1/(48π²))∫R√g = −π/2, o par que `o_calor_do_universo_de_einstein` deriva. -/
theorem o_coeficiente_e_o_de_gilkey :
    4 / (4 * Real.pi) ^ 2 * (2 * Real.pi ^ 2 * (2 * Real.pi)) = Real.pi
    ∧ -(1 / (48 * Real.pi ^ 2)) * (6 * (2 * Real.pi ^ 2 * (2 * Real.pi))) = -(Real.pi / 2) := by
  have := Real.pi_pos.ne'
  constructor
  · field_simp
    ring
  · field_simp
    ring

/-! ## 7. O produto com o triplo do par, sem hipótese -/

/-- O coeficiente de Einstein–Hilbert do produto do universo de Einstein com o triplo do par. -/
noncomputable def coeficienteDoPar (h : Fin 2 → ℝ) : ℝ := 4 * (-(Real.pi / 2)) - 2 * (h 0 - h 1) ^ 2 * Real.pi

/-- ★★★ O COEFICIENTE NO UNIVERSO COM O PAR: o calor do produto S³ × S¹ × F_par tem a expansão
    (4π, 4·(−π/2) − 2(h₀ − h₁)²π), em teorema, sem a hipótese do calor da variedade. -/
theorem o_coeficiente_no_universo_com_o_par (h : Fin 2 → ℝ) :
    TemExpansao (fun t => calorDoUniversoDeEinstein t * tracoDoCalor (espectroPar h) t)
      (4 * Real.pi) (coeficienteDoPar h) :=
  (no_produto_o_par_conta_quatro o_calor_do_universo_de_einstein 0 h).2

/-- ★ O SINAL É FIXADO: o coeficiente do par é −2π(1 + (h₀ − h₁)²) < 0 para todo h. -/
theorem o_sinal_e_fixado (h : Fin 2 → ℝ) :
    coeficienteDoPar h = -(2 * Real.pi * (1 + (h 0 - h 1) ^ 2)) ∧ coeficienteDoPar h < 0 := by
  have hπ := Real.pi_pos
  refine ⟨by unfold coeficienteDoPar; ring, ?_⟩
  unfold coeficienteDoPar
  nlinarith [sq_nonneg (h 0 - h 1), mul_nonneg (sq_nonneg (h 0 - h 1)) hπ.le]

/-! ## 8. Parede geral: o corte não é fixado -/

/-- ★★ A AÇÃO ESPECTRAL SÓ VÊ A RAZÃO: para todo espectro finito, toda f e todo s ≠ 0,
    Tr f(sD/(sΛ)) = Tr f(D/Λ). -/
theorem a_acao_espectral_so_ve_a_razao {N : ℕ} (f : ℝ → ℝ) (ev : Fin N → ℝ) {s : ℝ} (hs : s ≠ 0)
    (Λ : ℝ) : acaoEspectral f (fun k => s * ev k) (s * Λ) = acaoEspectral f ev Λ := by
  unfold acaoEspectral
  refine Finset.sum_congr rfl (fun k _ => ?_)
  rw [mul_div_mul_left _ _ hs]

/-- ★★ NENHUMA REGRA LÊ O CORTE NA AÇÃO: toda regra R que leia a ação espectral (f ↦ Tr f(D/Λ)) e devolva um
    corte erra, para todo triplo finito D e todo Λ > 0, em (D, Λ) ou em (2D, 2Λ). -/
theorem nenhuma_regra_le_o_corte_na_acao {N : ℕ} (R : ((ℝ → ℝ) → ℝ) → ℝ) (ev : Fin N → ℝ) {Λ : ℝ}
    (hΛ : 0 < Λ) :
    R (fun f => acaoEspectral f ev Λ) ≠ Λ
    ∨ R (fun f => acaoEspectral f (fun k => 2 * ev k) (2 * Λ)) ≠ 2 * Λ := by
  by_contra hcon
  simp only [not_or, ne_eq, not_not] at hcon
  obtain ⟨h1, h2⟩ := hcon
  have e : (fun f => acaoEspectral f (fun k => 2 * ev k) (2 * Λ)) = (fun f => acaoEspectral f ev Λ) := by
    funext f
    exact a_acao_espectral_so_ve_a_razao f ev two_ne_zero Λ
  rw [e, h1] at h2
  linarith

/-- ★ O CORTE DO CALOR SÓ VÊ A RAZÃO: para todo θ, o triplo sD (calor θ(s²t)) no corte sΛ tem a mesma ação que D
    no corte Λ. -/
theorem o_corte_do_calor_so_ve_a_razao (θ : ℝ → ℝ) {s Λ : ℝ} (hs : s ≠ 0) (hΛ : Λ ≠ 0) :
    (fun t => θ (s ^ 2 * t)) (1 / (s * Λ) ^ 2) = θ (1 / Λ ^ 2) := by
  show θ (s ^ 2 * (1 / (s * Λ) ^ 2)) = θ (1 / Λ ^ 2)
  congr 1
  field_simp

/-- ★★ O CALOR ESCALADO: D ↦ sD (s > 0) leva o calor θ(t) em θ(s²t) e a expansão (a₀, a₂) em (a₀/s⁴, a₂/s²). -/
theorem o_calor_escalado {θ : ℝ → ℝ} {a0 a2 : ℝ} (h : TemExpansao θ a0 a2) {s : ℝ} (hs : 0 < s) :
    TemExpansao (fun t => θ (s ^ 2 * t)) (a0 / s ^ 4) (a2 / s ^ 2) := by
  obtain ⟨C, δ, hδ, hC⟩ := h
  have hs2 : 0 < s ^ 2 := pow_pos hs 2
  refine ⟨C, δ / s ^ 2, div_pos hδ hs2, fun t ht htδ => ?_⟩
  have h1 : s ^ 2 * t < δ := by
    rw [lt_div_iff₀ hs2] at htδ
    linarith
  have h2 := hC (s ^ 2 * t) (mul_pos hs2 ht) h1
  have e : a0 / (s ^ 2 * t) ^ 2 + a2 / (s ^ 2 * t) = a0 / s ^ 4 / t ^ 2 + a2 / s ^ 2 / t := by
    field_simp
  rw [e] at h2
  exact h2

/-- ★★ O UNIVERSO DE RAIO r: D_r = D/r, calor θ(t/r²), expansão (πr⁴, −(π/2)r²). -/
theorem o_universo_de_raio_r {r : ℝ} (hr : 0 < r) :
    TemExpansao (fun t => calorDoUniversoDeEinstein ((1 / r) ^ 2 * t)) (Real.pi * r ^ 4)
      (-(Real.pi / 2) * r ^ 2) := by
  have h := o_calor_escalado o_calor_do_universo_de_einstein (one_div_pos.mpr hr)
  have e1 : Real.pi / (1 / r) ^ 4 = Real.pi * r ^ 4 := by field_simp
  have e2 : -(Real.pi / 2) / (1 / r) ^ 2 = -(Real.pi / 2) * r ^ 2 := by field_simp
  rw [e1, e2] at h
  exact h

/-- ★★ O CORTE NÃO É FIXADO: se o calor de D tem a expansão (a₀, a₂), então em TODO corte Λ > 0, todo valor v do
    sinal de a₂ é o termo de Einstein–Hilbert de um único triplo da família sD (s > 0). -/
theorem o_corte_nao_e_fixado {θ : ℝ → ℝ} {a0 a2 : ℝ} (h : TemExpansao θ a0 a2) {Λ v : ℝ} (hΛ : 0 < Λ)
    (hv : 0 < v / a2) :
    ∃! s : ℝ, 0 < s ∧ TemExpansao (fun t => θ (s ^ 2 * t)) (a0 / s ^ 4) (a2 / s ^ 2)
      ∧ a2 / s ^ 2 * Λ ^ 2 = v := by
  have ha2 : a2 ≠ 0 := by
    rintro rfl
    simp at hv
  have hq : 0 < a2 / v := by
    have : a2 / v = (v / a2)⁻¹ := by rw [inv_div]
    rw [this]
    exact inv_pos.mpr hv
  have hv0 : v ≠ 0 := by
    rintro rfl
    simp at hv
  set S := Λ * Real.sqrt (a2 / v) with hSdef
  have hS : 0 < S := mul_pos hΛ (Real.sqrt_pos.mpr hq)
  have hS2 : S ^ 2 = Λ ^ 2 * (a2 / v) := by rw [hSdef, mul_pow, Real.sq_sqrt hq.le]
  refine ⟨S, ⟨hS, o_calor_escalado h hS, ?_⟩, ?_⟩
  · rw [hS2]
    field_simp
  · rintro s ⟨hs, _, he⟩
    have hs2 : s ^ 2 = S ^ 2 := by
      rw [hS2]
      have hs0 : s ^ 2 ≠ 0 := pow_ne_zero 2 hs.ne'
      field_simp at he ⊢
      linarith
    exact (pow_left_inj₀ hs.le hS.le two_ne_zero).mp hs2

/-- ★ O CORTE CANCELA NA RAZÃO: o termo de Einstein–Hilbert a₂Λ² ao quadrado, sobre o termo cosmológico a₀Λ⁴, não
    depende do corte nem da escala de D: é o adimensional a₂²/a₀ que o triplo fixa. -/
theorem o_corte_cancela_na_razao {a0 a2 Λ s : ℝ} (hΛ : Λ ≠ 0) (hs : s ≠ 0) :
    (a2 * Λ ^ 2) ^ 2 / (a0 * Λ ^ 4) = a2 ^ 2 / a0
    ∧ (a2 / s ^ 2) ^ 2 / (a0 / s ^ 4) = a2 ^ 2 / a0 := by
  constructor
  · rcases eq_or_ne a0 0 with h0 | h0
    · simp [h0]
    · field_simp
  · rcases eq_or_ne a0 0 with h0 | h0
    · simp [h0]
    · field_simp

/-- ★ A RAZÃO DO UNIVERSO DE EINSTEIN: a₂²/a₀ = (π/2)²/π = π/4, em todo raio. -/
theorem a_razao_do_universo_de_einstein : (-(Real.pi / 2)) ^ 2 / Real.pi = Real.pi / 4 := by
  have := Real.pi_pos.ne'
  field_simp
  ring

/-- ★ BETATGL É ADMISSÍVEL: para todo betatgl > 0 e todo h, há um único corte Λ > 0 em que o termo de
    Einstein–Hilbert do produto do universo de Einstein com o par vale −betatgl (o sinal é o fixado); o triplo
    não escolhe o valor. -/
theorem betatgl_e_admissivel (h : Fin 2 → ℝ) {betatgl : ℝ} (hβ : 0 < betatgl) :
    ∃! Λ : ℝ, 0 < Λ ∧ coeficienteDoPar h * Λ ^ 2 = -betatgl := by
  have hc := (o_sinal_e_fixado h).2
  exact o_valor_nao_sai_do_triplo (div_pos_of_neg_of_neg (by linarith) hc)

end TGLExt.OCoeficienteNoUniversoDeEinstein
