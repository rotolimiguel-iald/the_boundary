import TGLExt.OTriploEspectralDoPar

set_option autoImplicit false
set_option linter.unusedSectionVars false
set_option maxHeartbeats 1600000

/-!
# O coeficiente de Einstein–Hilbert da ação espectral no triplo do par
  [TGLExt; candidato da v421; só Mathlib e `OTriploEspectralDoPar`.]

## A pergunta

A v419 deixou aberto, no triplo espectral do par, «o coeficiente de Einstein–Hilbert da ação espectral»
(`OTriploEspectralDoPar`, seção «O que NÃO fica tipado»: pede o fator de variedade M⁴ × F e depende dos momentos
de f; «α√e como coeficiente de EH» [OPEN]). A ação espectral é Tr f(D/Λ); o termo de Einstein–Hilbert é o de Λ², e
no traço do calor θ(t) = Tr e^{−tD²} é o termo de t⁻¹ perto de t = 0⁺ (com o corte do calor, f(u) = e^{−u}, a ação
no corte Λ é θ(1/Λ²), e t⁻¹ vira Λ²).

## O que este módulo prova (sem sorry, sem axiom)

**Os dois espectros, em teorema.**

1. ★ `o_espectro_do_sinal`: o Dirac do triplo do sinal, D = m(X⊗1 + 1⊗X), tem a base ortogonal de autovetores
   (`a_base_do_sinal_gera`, `a_base_do_sinal_e_ortogonal`) com autovalores 2m, 0, 0, −2m; Tr D² = 8m².
2. ★ `o_espectro_do_par`: o Dirac do triplo do par, D = [h, ·] com h = diag(h₀, h₁), é diagonal nas quatro unidades
   matriciais, com autovalores hᵢ − hⱼ; Tr D² = 2(h₀ − h₁)².

**O triplo finito sozinho.**

3. ★★ `o_triplo_finito_nao_tem_termo_de_einstein_hilbert`: para todo espectro finito, o traço do calor é limitado
   perto de 0⁺, e toda expansão a₀/t² + a₂/t + O(1) dele tem a₀ = a₂ = 0 (os coeficientes são únicos,
   `os_coeficientes_sao_unicos`). O triplo do par e o do sinal, sozinhos, não têm termo de Einstein–Hilbert.
4. ★ `a_acao_espectral_finita_nao_tem_lambda_dois`: para toda f contínua em 0, Tr f(D/Λ) → N·f(0) e
   Tr f(D/Λ)/Λ² → 0 quando Λ → ∞. Vale para todo f, não só para o corte do calor.

**O produto com uma variedade.**

5. ★ `o_quadrado_do_dirac_do_produto`: com D = D_M ⊗ 1 + γ_M ⊗ D_F, γ_M² = 1 e γ_M D_M = −D_M γ_M, vale
   D² = D_M² ⊗ 1 + 1 ⊗ D_F² (o termo cruzado se anula); por isso o calor do produto fatora
   (`o_calor_do_produto_fatora`).
6. ★★ `o_coeficiente_do_produto`: se o calor da variedade tem a expansão a₀/t² + a₂/t + O(1) [hipótese nomeada:
   o desenvolvimento de Seeley–DeWitt–Gilkey, KNOWN], o produto com um triplo finito de N estados e Tr D_F² = S tem a
   expansão N·a₀/t² + (N·a₂ − S·a₀)/t + O(1). O termo de Einstein–Hilbert do produto é N vezes o da variedade; o
   outro pedaço de t⁻¹, −S·a₀, é o volume vezes Tr D_F² (o termo de massa), não curvatura.
7. ★★ `no_produto_o_par_conta_quatro`: em H4, N = 4 nos dois triplos: o produto com o triplo do sinal tem
   (4a₀, 4a₂ − 8m²a₀), e o produto com o triplo do par tem (4a₀, 4a₂ − 2(h₀ − h₁)²a₀). O que o par põe no
   coeficiente de Einstein–Hilbert é a contagem dos seus quatro estados.
8. ★ `o_corte_do_calor_le_os_coeficientes`: no corte do calor, a ação no corte Λ é a₀Λ⁴ + a₂Λ² + O(1): o
   coeficiente de Λ² da ação espectral é o coeficiente de t⁻¹ do calor.

**Parede.**

9. ★★ `o_valor_nao_sai_do_triplo`: para todo coeficiente c ≠ 0 e todo valor v do mesmo sinal, há um único corte
   Λ > 0 com c·Λ² = v. O triplo fixa a forma (N vezes o da variedade) e não o valor: o valor de Einstein–Hilbert
   (e com ele G) vem do corte Λ e do momento de f. α√e é um valor admissível do coeficiente; o triplo não o fixa.

## O que fica citado, e o que NÃO fica tipado

* O coeficiente da variedade: para o Dirac de spin numa variedade riemanniana compacta de dimensão 4, com
  D² = ∇*∇ + R/4 (Lichnerowicz), a₂ = −(1/(48π²))∫R√g [KNOWN: Gilkey 1975; Chamseddine–Connes 1996]. Aqui entra só como
  a hipótese `TemExpansao θM a₀ a₂` de `o_coeficiente_do_produto`: o kernel não tem variedade nem núcleo do calor.
  Com N = 4, o termo de Einstein–Hilbert do produto é −(1/(12π²))·f₂Λ²∫R√g; a identificação com −(1/(16πG))∫R√g é
  leitura física, e por 9 não fixa G.
* Os momentos gerais f₂ = ∫₀^∞ f(u) du (para Tr f(D²/Λ²)) não são tipados: aqui só o corte do calor (f₂ = 1).
* A KO-dimensão 6 do Modelo Padrão não sai destes triplos (KO 1 e KO 0, `OTriploEspectralDoPar`).
* Validade no kernel não é creditação; este módulo não muda o gate.
-/

namespace TGLExt.OCoeficienteDeEinsteinHilbert

open TGLExt.OTriploEspectralDoPar
open scoped Matrix Kronecker
open Filter Topology

/-! ## 1. O espectro do triplo do sinal: uma base ortogonal de autovetores -/

/-- O autovetor de autovalor 2m (as duas letras em +). -/
def vMais : H := !![1, 1; 1, 1]

/-- O primeiro autovetor de autovalor 0. -/
def vMeio1 : H := !![1, -1; 1, -1]

/-- O segundo autovetor de autovalor 0. -/
def vMeio2 : H := !![1, 1; -1, -1]

/-- O autovetor de autovalor −2m (as duas letras em −). -/
def vMenos : H := !![1, -1; -1, 1]

@[simp] theorem vMais_00 : vMais 0 0 = 1 := by simp [vMais]
@[simp] theorem vMais_01 : vMais 0 1 = 1 := by simp [vMais]
@[simp] theorem vMais_10 : vMais 1 0 = 1 := by simp [vMais]
@[simp] theorem vMais_11 : vMais 1 1 = 1 := by simp [vMais]
@[simp] theorem vMeio1_00 : vMeio1 0 0 = 1 := by simp [vMeio1]
@[simp] theorem vMeio1_01 : vMeio1 0 1 = -1 := by simp [vMeio1]
@[simp] theorem vMeio1_10 : vMeio1 1 0 = 1 := by simp [vMeio1]
@[simp] theorem vMeio1_11 : vMeio1 1 1 = -1 := by simp [vMeio1]
@[simp] theorem vMeio2_00 : vMeio2 0 0 = 1 := by simp [vMeio2]
@[simp] theorem vMeio2_01 : vMeio2 0 1 = 1 := by simp [vMeio2]
@[simp] theorem vMeio2_10 : vMeio2 1 0 = -1 := by simp [vMeio2]
@[simp] theorem vMeio2_11 : vMeio2 1 1 = -1 := by simp [vMeio2]
@[simp] theorem vMenos_00 : vMenos 0 0 = 1 := by simp [vMenos]
@[simp] theorem vMenos_01 : vMenos 0 1 = -1 := by simp [vMenos]
@[simp] theorem vMenos_10 : vMenos 1 0 = -1 := by simp [vMenos]
@[simp] theorem vMenos_11 : vMenos 1 1 = 1 := by simp [vMenos]

theorem dirac_vMais (m : ℝ) : diracSinal m vMais = ((2 * m : ℝ) : ℂ) • vMais := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [diracSinal, Matrix.mul_apply, Fin.sum_univ_two, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff] <;> ring

theorem dirac_vMeio1 (m : ℝ) : diracSinal m vMeio1 = ((0 : ℝ) : ℂ) • vMeio1 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [diracSinal, Matrix.mul_apply, Fin.sum_univ_two, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff,
      -mul_eq_zero]

theorem dirac_vMeio2 (m : ℝ) : diracSinal m vMeio2 = ((0 : ℝ) : ℂ) • vMeio2 := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [diracSinal, Matrix.mul_apply, Fin.sum_univ_two, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff,
      -mul_eq_zero]

theorem dirac_vMenos (m : ℝ) : diracSinal m vMenos = ((-2 * m : ℝ) : ℂ) • vMenos := by
  ext i j
  fin_cases i <;> fin_cases j <;>
    simp [diracSinal, Matrix.mul_apply, Fin.sum_univ_two, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff] <;> ring

/-- A base dos quatro estados do sinal gera H4: todo ξ é a soma das suas quatro componentes. -/
theorem a_base_do_sinal_gera (ξ : H) :
    ξ = ((ξ 0 0 + ξ 0 1 + ξ 1 0 + ξ 1 1) / 4) • vMais + ((ξ 0 0 - ξ 0 1 + ξ 1 0 - ξ 1 1) / 4) • vMeio1
      + ((ξ 0 0 + ξ 0 1 - ξ 1 0 - ξ 1 1) / 4) • vMeio2 + ((ξ 0 0 - ξ 0 1 - ξ 1 0 + ξ 1 1) / 4) • vMenos := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp <;> ring

/-- A base dos quatro estados do sinal é ortogonal no produto de H4, ⟨ξ, η⟩ = tr(ξᴴη)/2, e cada estado tem
    norma ao quadrado 2. -/
theorem a_base_do_sinal_e_ortogonal :
    ip vMais vMeio1 = 0 ∧ ip vMais vMeio2 = 0 ∧ ip vMais vMenos = 0 ∧ ip vMeio1 vMeio2 = 0
    ∧ ip vMeio1 vMenos = 0 ∧ ip vMeio2 vMenos = 0
    ∧ ip vMais vMais = 2 ∧ ip vMeio1 vMeio1 = 2 ∧ ip vMeio2 vMeio2 = 2 ∧ ip vMenos vMenos = 2 := by
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;>
    simp [ip, Matrix.trace_fin_two, Matrix.mul_apply, Fin.sum_univ_two] <;> norm_num

/-- O espectro do triplo do sinal, com multiplicidade: 2m, 0, 0, −2m. -/
noncomputable def espectroSinal (m : ℝ) : Fin 4 → ℝ := ![2 * m, 0, 0, -2 * m]

/-- ★ O ESPECTRO DO SINAL: D = m(X⊗1 + 1⊗X) tem a base ortogonal (vMais, vMeio1, vMeio2, vMenos), que gera H4, com
    autovalores 2m, 0, 0, −2m. -/
theorem o_espectro_do_sinal (m : ℝ) :
    diracSinal m vMais = ((espectroSinal m 0 : ℝ) : ℂ) • vMais
    ∧ diracSinal m vMeio1 = ((espectroSinal m 1 : ℝ) : ℂ) • vMeio1
    ∧ diracSinal m vMeio2 = ((espectroSinal m 2 : ℝ) : ℂ) • vMeio2
    ∧ diracSinal m vMenos = ((espectroSinal m 3 : ℝ) : ℂ) • vMenos := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simpa [espectroSinal] using dirac_vMais m
  · simpa [espectroSinal] using dirac_vMeio1 m
  · simpa [espectroSinal] using dirac_vMeio2 m
  · simpa [espectroSinal] using dirac_vMenos m

/-! ## 2. O espectro do triplo do par: as unidades matriciais -/

/-- A unidade matricial Eᵢⱼ (o ket (i, j) em H4). -/
def unidade (i j : Fin 2) : H := fun a b => if a = i ∧ b = j then 1 else 0

/-- O Dirac do par, D = [h, ·] com h diagonal, é diagonal nas unidades: D Eᵢⱼ = (hᵢ − hⱼ) Eᵢⱼ. -/
theorem dirac_do_par_na_unidade (h : Fin 2 → ℝ) (i j : Fin 2) :
    diracD (hamDiag h) (unidade i j) = ((h i - h j : ℝ) : ℂ) • unidade i j := by
  ext a b
  rw [diracD_diag_apply]
  simp only [unidade, Matrix.smul_apply, smul_eq_mul]
  split_ifs with hab
  · obtain ⟨rfl, rfl⟩ := hab
    rfl
  · simp

/-- As unidades geram H4. -/
theorem as_unidades_geram (ξ : H) :
    ξ = ξ 0 0 • unidade 0 0 + ξ 0 1 • unidade 0 1 + ξ 1 0 • unidade 1 0 + ξ 1 1 • unidade 1 1 := by
  ext i j
  fin_cases i <;> fin_cases j <;> simp [unidade]

/-- O espectro do triplo do par, com multiplicidade: 0, h₀ − h₁, h₁ − h₀, 0. -/
noncomputable def espectroPar (h : Fin 2 → ℝ) : Fin 4 → ℝ := ![0, h 0 - h 1, h 1 - h 0, 0]

/-- ★ O ESPECTRO DO PAR: as quatro unidades, que geram H4, são autovetores de D = [h, ·] com autovalores
    0, h₀ − h₁, h₁ − h₀, 0. -/
theorem o_espectro_do_par (h : Fin 2 → ℝ) :
    diracD (hamDiag h) (unidade 0 0) = ((espectroPar h 0 : ℝ) : ℂ) • unidade 0 0
    ∧ diracD (hamDiag h) (unidade 0 1) = ((espectroPar h 1 : ℝ) : ℂ) • unidade 0 1
    ∧ diracD (hamDiag h) (unidade 1 0) = ((espectroPar h 2 : ℝ) : ℂ) • unidade 1 0
    ∧ diracD (hamDiag h) (unidade 1 1) = ((espectroPar h 3 : ℝ) : ℂ) • unidade 1 1 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · simpa [espectroPar] using dirac_do_par_na_unidade h 0 0
  · simpa [espectroPar] using dirac_do_par_na_unidade h 0 1
  · simpa [espectroPar] using dirac_do_par_na_unidade h 1 0
  · simpa [espectroPar] using dirac_do_par_na_unidade h 1 1

/-! ## 3. O traço do calor de um espectro finito -/

/-- O traço do calor de um triplo finito de espectro `ev` (com multiplicidade): θ(t) = Σₖ e^{−t·λₖ²} = Tr e^{−tD²}. -/
noncomputable def tracoDoCalor {N : ℕ} (ev : Fin N → ℝ) (t : ℝ) : ℝ :=
  ∑ k, Real.exp (-(t * ev k ^ 2))

/-- Tr D² = Σₖ λₖ². -/
noncomputable def tracoDoQuadrado {N : ℕ} (ev : Fin N → ℝ) : ℝ := ∑ k, ev k ^ 2

/-- Tr D⁴ = Σₖ λₖ⁴. -/
noncomputable def tracoDaQuarta {N : ℕ} (ev : Fin N → ℝ) : ℝ := ∑ k, ev k ^ 4

theorem tracoDoQuadrado_nonneg {N : ℕ} (ev : Fin N → ℝ) : 0 ≤ tracoDoQuadrado ev :=
  Finset.sum_nonneg (fun k _ => sq_nonneg _)

theorem tracoDaQuarta_nonneg {N : ℕ} (ev : Fin N → ℝ) : 0 ≤ tracoDaQuarta ev :=
  Finset.sum_nonneg (fun k _ => by positivity)

/-- O calor finito fica entre 0 e N para t ≥ 0. -/
theorem o_calor_finito_e_limitado {N : ℕ} (ev : Fin N → ℝ) {t : ℝ} (ht : 0 ≤ t) :
    0 ≤ tracoDoCalor ev t ∧ tracoDoCalor ev t ≤ N := by
  constructor
  · exact Finset.sum_nonneg (fun k _ => (Real.exp_pos _).le)
  · calc tracoDoCalor ev t ≤ ∑ _k : Fin N, (1 : ℝ) := by
          apply Finset.sum_le_sum
          intro k _
          have h0 : 0 ≤ t * ev k ^ 2 := mul_nonneg ht (sq_nonneg _)
          calc Real.exp (-(t * ev k ^ 2)) ≤ Real.exp 0 := Real.exp_le_exp.mpr (by linarith)
            _ = 1 := Real.exp_zero
      _ = N := by simp

/-- O calor finito perto do zero: θ(t) = N − t·Tr D² + O(t²), com o resto ≤ t²·Tr D⁴ quando t·Tr D² ≤ 1. -/
theorem o_calor_finito_perto_do_zero {N : ℕ} (ev : Fin N → ℝ) {t : ℝ} (ht : 0 ≤ t)
    (h1 : t * tracoDoQuadrado ev ≤ 1) :
    |tracoDoCalor ev t - (N - t * tracoDoQuadrado ev)| ≤ t ^ 2 * tracoDaQuarta ev := by
  have hk : ∀ k, |Real.exp (-(t * ev k ^ 2)) - 1 - (-(t * ev k ^ 2))| ≤ (t * ev k ^ 2) ^ 2 := by
    intro k
    have h0 : 0 ≤ t * ev k ^ 2 := mul_nonneg ht (sq_nonneg _)
    have hle : t * ev k ^ 2 ≤ t * tracoDoQuadrado ev := by
      apply mul_le_mul_of_nonneg_left _ ht
      exact Finset.single_le_sum (f := fun k => ev k ^ 2) (fun i _ => sq_nonneg _) (Finset.mem_univ k)
    have habs : |(-(t * ev k ^ 2))| ≤ 1 := by
      rw [abs_neg, abs_of_nonneg h0]
      linarith
    have := Real.abs_exp_sub_one_sub_id_le habs
    rwa [neg_sq] at this
  have hsum : tracoDoCalor ev t - (N - t * tracoDoQuadrado ev)
      = ∑ k, (Real.exp (-(t * ev k ^ 2)) - 1 - (-(t * ev k ^ 2))) := by
    have e1 : ∑ k, (Real.exp (-(t * ev k ^ 2)) - 1 - (-(t * ev k ^ 2)))
        = ∑ k, Real.exp (-(t * ev k ^ 2)) - ∑ _k : Fin N, (1 : ℝ) + t * ∑ k, ev k ^ 2 := by
      rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl (fun k _ => by ring)
    rw [e1]
    simp only [tracoDoCalor, tracoDoQuadrado, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one]
    ring
  rw [hsum]
  calc |∑ k, (Real.exp (-(t * ev k ^ 2)) - 1 - (-(t * ev k ^ 2)))|
      ≤ ∑ k, |Real.exp (-(t * ev k ^ 2)) - 1 - (-(t * ev k ^ 2))| := Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ k, (t * ev k ^ 2) ^ 2 := Finset.sum_le_sum (fun k _ => hk k)
    _ = t ^ 2 * tracoDaQuarta ev := by
      rw [tracoDaQuarta, Finset.mul_sum]
      exact Finset.sum_congr rfl (fun k _ => by ring)

/-! ## 4. A expansão perto de 0⁺ e a unicidade dos coeficientes -/

/-- θ tem, perto de 0⁺, a expansão a₀/t² + a₂/t + O(1). O coeficiente de t⁻¹ é o de Einstein–Hilbert. -/
def TemExpansao (θ : ℝ → ℝ) (a0 a2 : ℝ) : Prop :=
  ∃ C δ : ℝ, 0 < δ ∧ ∀ t, 0 < t → t < δ → |θ t - (a0 / t ^ 2 + a2 / t)| ≤ C

/-- t vai a zero pela direita. -/
theorem t_vai_a_zero : Tendsto (fun t : ℝ => t) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
  tendsto_id.mono_left nhdsWithin_le_nhds

/-- Um resto limitado perto de 0⁺, vezes t, vai a zero. -/
theorem limitado_vezes_t {r : ℝ → ℝ} {C δ : ℝ} (hδ : 0 < δ)
    (hr : ∀ t, 0 < t → t < δ → |r t| ≤ C) :
    Tendsto (fun t => t * r t) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
  have hev : ∀ᶠ t in 𝓝[>] (0 : ℝ), ‖t * r t‖ ≤ C * t := by
    filter_upwards [Ioo_mem_nhdsGT hδ] with t ht
    rw [Real.norm_eq_abs, abs_mul, abs_of_pos ht.1, mul_comm]
    exact mul_le_mul_of_nonneg_right (hr t ht.1 ht.2) ht.1.le
  have hg : Tendsto (fun t : ℝ => C * t) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    simpa using t_vai_a_zero.const_mul C
  exact squeeze_zero_norm' hev hg

/-- ★ OS COEFICIENTES SÃO ÚNICOS: se θ tem as expansões (a₀, a₂) e (b₀, b₂) perto de 0⁺, então a₀ = b₀ e a₂ = b₂. -/
theorem os_coeficientes_sao_unicos {θ : ℝ → ℝ} {a0 a2 b0 b2 : ℝ}
    (ha : TemExpansao θ a0 a2) (hb : TemExpansao θ b0 b2) : a0 = b0 ∧ a2 = b2 := by
  obtain ⟨C1, δ1, hδ1, h1⟩ := ha
  obtain ⟨C2, δ2, hδ2, h2⟩ := hb
  have hδ : 0 < min δ1 δ2 := lt_min hδ1 hδ2
  have hr : ∀ t, 0 < t → t < min δ1 δ2 → |(a0 - b0) / t ^ 2 + (a2 - b2) / t| ≤ C1 + C2 := by
    intro t ht htδ
    have e : (a0 - b0) / t ^ 2 + (a2 - b2) / t
        = (θ t - (b0 / t ^ 2 + b2 / t)) + -(θ t - (a0 / t ^ 2 + a2 / t)) := by ring
    rw [e]
    calc |(θ t - (b0 / t ^ 2 + b2 / t)) + -(θ t - (a0 / t ^ 2 + a2 / t))|
        ≤ |θ t - (b0 / t ^ 2 + b2 / t)| + |-(θ t - (a0 / t ^ 2 + a2 / t))| := abs_add_le _ _
      _ = |θ t - (b0 / t ^ 2 + b2 / t)| + |θ t - (a0 / t ^ 2 + a2 / t)| := by rw [abs_neg]
      _ ≤ C2 + C1 := add_le_add (h2 t ht (lt_of_lt_of_le htδ (min_le_right _ _)))
          (h1 t ht (lt_of_lt_of_le htδ (min_le_left _ _)))
      _ = C1 + C2 := add_comm _ _
  -- primeiro: a₀ = b₀
  have t1 : Tendsto (fun t => t * (t * ((a0 - b0) / t ^ 2 + (a2 - b2) / t))) (𝓝[>] (0 : ℝ)) (𝓝 0) := by
    apply limitado_vezes_t (C := min δ1 δ2 * (C1 + C2)) hδ
    intro t ht htδ
    show |t * ((a0 - b0) / t ^ 2 + (a2 - b2) / t)| ≤ min δ1 δ2 * (C1 + C2)
    rw [abs_mul, abs_of_pos ht]
    exact mul_le_mul htδ.le (hr t ht htδ) (abs_nonneg _) hδ.le
  have e1 : (fun t => t * (t * ((a0 - b0) / t ^ 2 + (a2 - b2) / t))) =ᶠ[𝓝[>] (0 : ℝ)]
      (fun t => (a0 - b0) + (a2 - b2) * t) := by
    filter_upwards [self_mem_nhdsWithin] with t ht
    have ht0 : t ≠ 0 := (show (0 : ℝ) < t from ht).ne'
    field
  have t2 : Tendsto (fun t : ℝ => (a0 - b0) + (a2 - b2) * t) (𝓝[>] (0 : ℝ)) (𝓝 ((a0 - b0) + (a2 - b2) * 0)) :=
    tendsto_const_nhds.add (t_vai_a_zero.const_mul (a2 - b2))
  have hd0 : a0 - b0 = 0 := by
    have := tendsto_nhds_unique (t1.congr' e1) t2
    linarith
  -- depois: a₂ = b₂
  have t3 : Tendsto (fun t => t * ((a0 - b0) / t ^ 2 + (a2 - b2) / t)) (𝓝[>] (0 : ℝ)) (𝓝 0) :=
    limitado_vezes_t hδ hr
  have e3 : (fun t => t * ((a0 - b0) / t ^ 2 + (a2 - b2) / t)) =ᶠ[𝓝[>] (0 : ℝ)] (fun _ => a2 - b2) := by
    filter_upwards [self_mem_nhdsWithin] with t ht
    have ht0 : t ≠ 0 := (show (0 : ℝ) < t from ht).ne'
    rw [hd0]
    field
  have hd2 : a2 - b2 = 0 := (tendsto_nhds_unique (t3.congr' e3) tendsto_const_nhds).symm
  exact ⟨by linarith, by linarith⟩

/-! ## 5. O triplo finito sozinho não tem termo de Einstein–Hilbert -/

/-- O calor finito tem a expansão nula: é limitado perto de 0⁺. -/
theorem o_calor_finito_tem_expansao_nula {N : ℕ} (ev : Fin N → ℝ) : TemExpansao (tracoDoCalor ev) 0 0 := by
  refine ⟨N, 1, one_pos, fun t ht _ => ?_⟩
  have h := o_calor_finito_e_limitado ev ht.le
  rw [zero_div, zero_div, add_zero, sub_zero, abs_of_nonneg h.1]
  exact h.2

/-- ★★ O TRIPLO FINITO NÃO TEM TERMO DE EINSTEIN–HILBERT: toda expansão a₀/t² + a₂/t + O(1) do calor de um
    espectro finito tem a₀ = 0 e a₂ = 0. Vale para o triplo do par e para o do sinal. -/
theorem o_triplo_finito_nao_tem_termo_de_einstein_hilbert {N : ℕ} (ev : Fin N → ℝ) {a0 a2 : ℝ}
    (h : TemExpansao (tracoDoCalor ev) a0 a2) : a0 = 0 ∧ a2 = 0 :=
  os_coeficientes_sao_unicos h (o_calor_finito_tem_expansao_nula ev)

/-- A ação espectral de um triplo finito: Tr f(D/Λ) = Σₖ f(λₖ/Λ). -/
noncomputable def acaoEspectral {N : ℕ} (f : ℝ → ℝ) (ev : Fin N → ℝ) (Λ : ℝ) : ℝ := ∑ k, f (ev k / Λ)

/-- ★ A AÇÃO ESPECTRAL FINITA NÃO TEM Λ²: para toda f contínua em 0, Tr f(D/Λ) → N·f(0) e Tr f(D/Λ)/Λ² → 0. -/
theorem a_acao_espectral_finita_nao_tem_lambda_dois {N : ℕ} (f : ℝ → ℝ) (hf : ContinuousAt f 0)
    (ev : Fin N → ℝ) :
    Tendsto (acaoEspectral f ev) atTop (𝓝 (N * f 0))
    ∧ Tendsto (fun Λ => acaoEspectral f ev Λ / Λ ^ 2) atTop (𝓝 0) := by
  have hk : ∀ k ∈ (Finset.univ : Finset (Fin N)),
      Tendsto (fun Λ : ℝ => f (ev k / Λ)) atTop (𝓝 (f 0)) := by
    intro k _
    have h0 : Tendsto (fun Λ : ℝ => ev k / Λ) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
    exact hf.tendsto.comp h0
  have hs := tendsto_finsetSum (Finset.univ : Finset (Fin N)) hk
  have h1 : Tendsto (fun Λ => acaoEspectral f ev Λ) atTop (𝓝 (N * f 0)) := by
    simp only [acaoEspectral]
    simpa using hs
  exact ⟨h1, h1.div_atTop (tendsto_pow_atTop two_ne_zero)⟩

/-! ## 6. O produto com uma variedade -/

/-- ★ O QUADRADO DO DIRAC DO PRODUTO: com D = D_M ⊗ 1 + γ ⊗ D_F, γ² = 1 e γD_M = −D_Mγ, o termo cruzado se anula e
    D² = D_M² ⊗ 1 + 1 ⊗ D_F². -/
theorem o_quadrado_do_dirac_do_produto {n p : Type*} [Fintype n] [DecidableEq n] [Fintype p] [DecidableEq p]
    (DM γ : Matrix n n ℂ) (DF : Matrix p p ℂ) (hγ : γ * γ = 1) (hanti : γ * DM + DM * γ = 0) :
    (DM ⊗ₖ (1 : Matrix p p ℂ) + γ ⊗ₖ DF) * (DM ⊗ₖ (1 : Matrix p p ℂ) + γ ⊗ₖ DF)
      = (DM * DM) ⊗ₖ (1 : Matrix p p ℂ) + (1 : Matrix n n ℂ) ⊗ₖ (DF * DF) := by
  have hc : (DM * γ) ⊗ₖ DF + (γ * DM) ⊗ₖ DF = 0 := by
    rw [← Matrix.add_kronecker, add_comm (DM * γ), hanti, Matrix.zero_kronecker]
  simp only [Matrix.add_mul, Matrix.mul_add, ← Matrix.mul_kronecker_mul, Matrix.mul_one, Matrix.one_mul, hγ]
  calc _ = (DM * DM) ⊗ₖ (1 : Matrix p p ℂ) + ((DM * γ) ⊗ₖ DF + (γ * DM) ⊗ₖ DF)
          + (1 : Matrix n n ℂ) ⊗ₖ (DF * DF) := by abel
    _ = _ := by rw [hc, add_zero]

/-- ★ O CALOR DO PRODUTO FATORA: com D² = D_M² ⊗ 1 + 1 ⊗ D_F², os autovalores de D² são μᵢ² + λⱼ², e o calor do
    produto é o produto dos calores. -/
theorem o_calor_do_produto_fatora {N P : ℕ} (μ : Fin N → ℝ) (ev : Fin P → ℝ) (t : ℝ) :
    ∑ i, ∑ j, Real.exp (-(t * (μ i ^ 2 + ev j ^ 2))) = tracoDoCalor μ t * tracoDoCalor ev t := by
  rw [tracoDoCalor, tracoDoCalor, Finset.sum_mul_sum]
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
  rw [← Real.exp_add]
  congr 1
  ring

/-- ★★ O COEFICIENTE DO PRODUTO: se o calor da variedade tem a expansão (a₀, a₂) [hipótese nomeada: Seeley–DeWitt–
    Gilkey, KNOWN], o produto com um triplo finito de N estados e Tr D_F² = S tem a expansão (N·a₀, N·a₂ − S·a₀). -/
theorem o_coeficiente_do_produto {θM : ℝ → ℝ} {a0 a2 : ℝ} (hM : TemExpansao θM a0 a2) {N : ℕ}
    (ev : Fin N → ℝ) :
    TemExpansao (fun t => θM t * tracoDoCalor ev t) (N * a0) (N * a2 - tracoDoQuadrado ev * a0) := by
  obtain ⟨C, δ, hδ, hC⟩ := hM
  have hS := tracoDoQuadrado_nonneg ev
  have hQ := tracoDaQuarta_nonneg ev
  refine ⟨|tracoDoQuadrado ev * a2| + (|a0| + |a2|) * tracoDaQuarta ev + |C| * N,
    min δ (min 1 (1 / (tracoDoQuadrado ev + 1))),
    lt_min hδ (lt_min one_pos (div_pos one_pos (by linarith))), ?_⟩
  intro t ht htδ
  have htδ1 : t < δ := lt_of_lt_of_le htδ (min_le_left _ _)
  have ht1 : t < 1 := lt_of_lt_of_le htδ ((min_le_right _ _).trans (min_le_left _ _))
  have htS : t * tracoDoQuadrado ev ≤ 1 := by
    have h' : t < 1 / (tracoDoQuadrado ev + 1) :=
      lt_of_lt_of_le htδ ((min_le_right _ _).trans (min_le_right _ _))
    rw [lt_div_iff₀ (by linarith)] at h'
    nlinarith
  have ht0 : t ≠ 0 := ht.ne'
  have hrM : |θM t - (a0 / t ^ 2 + a2 / t)| ≤ C := hC t ht htδ1
  have hrF : |tracoDoCalor ev t - (N - t * tracoDoQuadrado ev)| ≤ t ^ 2 * tracoDaQuarta ev :=
    o_calor_finito_perto_do_zero ev ht.le htS
  have hF := o_calor_finito_e_limitado ev ht.le
  have key : θM t * tracoDoCalor ev t - (↑N * a0 / t ^ 2 + (↑N * a2 - tracoDoQuadrado ev * a0) / t)
      = -(tracoDoQuadrado ev * a2)
        + (a0 / t ^ 2 + a2 / t) * (tracoDoCalor ev t - (N - t * tracoDoQuadrado ev))
        + (θM t - (a0 / t ^ 2 + a2 / t)) * tracoDoCalor ev t := by
    field
  show |θM t * tracoDoCalor ev t - (↑N * a0 / t ^ 2 + (↑N * a2 - tracoDoQuadrado ev * a0) / t)| ≤ _
  rw [key]
  have hA : |a0 / t ^ 2 + a2 / t| ≤ |a0| / t ^ 2 + |a2| / t := by
    calc |a0 / t ^ 2 + a2 / t| ≤ |a0 / t ^ 2| + |a2 / t| := abs_add_le _ _
      _ = |a0| / t ^ 2 + |a2| / t := by
        rw [abs_div, abs_div, abs_of_pos (pow_pos ht 2), abs_of_pos ht]
  have h2 : |(a0 / t ^ 2 + a2 / t) * (tracoDoCalor ev t - (N - t * tracoDoQuadrado ev))|
      ≤ (|a0| + |a2|) * tracoDaQuarta ev := by
    rw [abs_mul]
    calc |a0 / t ^ 2 + a2 / t| * |tracoDoCalor ev t - (N - t * tracoDoQuadrado ev)|
        ≤ (|a0| / t ^ 2 + |a2| / t) * (t ^ 2 * tracoDaQuarta ev) :=
          mul_le_mul hA hrF (abs_nonneg _)
            (add_nonneg (div_nonneg (abs_nonneg _) (pow_pos ht 2).le) (div_nonneg (abs_nonneg _) ht.le))
      _ = |a0| * tracoDaQuarta ev + |a2| * t * tracoDaQuarta ev := by
          field
      _ ≤ (|a0| + |a2|) * tracoDaQuarta ev := by
          have := mul_nonneg (mul_nonneg (abs_nonneg a2) hQ) (sub_nonneg.mpr ht1.le)
          nlinarith
  have h3 : |(θM t - (a0 / t ^ 2 + a2 / t)) * tracoDoCalor ev t| ≤ |C| * N := by
    rw [abs_mul, abs_of_nonneg hF.1]
    exact mul_le_mul (hrM.trans (le_abs_self C)) hF.2 hF.1 (abs_nonneg C)
  calc |-(tracoDoQuadrado ev * a2)
        + (a0 / t ^ 2 + a2 / t) * (tracoDoCalor ev t - (N - t * tracoDoQuadrado ev))
        + (θM t - (a0 / t ^ 2 + a2 / t)) * tracoDoCalor ev t|
      ≤ |-(tracoDoQuadrado ev * a2)
          + (a0 / t ^ 2 + a2 / t) * (tracoDoCalor ev t - (N - t * tracoDoQuadrado ev))|
        + |(θM t - (a0 / t ^ 2 + a2 / t)) * tracoDoCalor ev t| := abs_add_le _ _
    _ ≤ |-(tracoDoQuadrado ev * a2)|
          + |(a0 / t ^ 2 + a2 / t) * (tracoDoCalor ev t - (N - t * tracoDoQuadrado ev))|
        + |(θM t - (a0 / t ^ 2 + a2 / t)) * tracoDoCalor ev t| :=
          add_le_add_right (abs_add_le _ _) _
    _ ≤ |tracoDoQuadrado ev * a2| + (|a0| + |a2|) * tracoDaQuarta ev + |C| * N := by
          rw [abs_neg]
          linarith

/-- Tr D² do triplo do sinal: 8m². -/
theorem tracoDoQuadrado_sinal (m : ℝ) : tracoDoQuadrado (espectroSinal m) = 8 * m ^ 2 := by
  simp [tracoDoQuadrado, espectroSinal, Fin.sum_univ_four]
  ring

/-- Tr D² do triplo do par: 2(h₀ − h₁)². -/
theorem tracoDoQuadrado_par (h : Fin 2 → ℝ) : tracoDoQuadrado (espectroPar h) = 2 * (h 0 - h 1) ^ 2 := by
  simp [tracoDoQuadrado, espectroPar, Fin.sum_univ_four]
  ring

/-- ★★ NO PRODUTO, O PAR CONTA QUATRO: em H4 (N = 4), o produto da variedade com o triplo do sinal tem a expansão
    (4a₀, 4a₂ − 8m²a₀), e com o triplo do par, (4a₀, 4a₂ − 2(h₀ − h₁)²a₀). O termo de Einstein–Hilbert do produto é
    4 vezes o da variedade. -/
theorem no_produto_o_par_conta_quatro {θM : ℝ → ℝ} {a0 a2 : ℝ} (hM : TemExpansao θM a0 a2) (m : ℝ)
    (h : Fin 2 → ℝ) :
    TemExpansao (fun t => θM t * tracoDoCalor (espectroSinal m) t) (4 * a0) (4 * a2 - 8 * m ^ 2 * a0)
    ∧ TemExpansao (fun t => θM t * tracoDoCalor (espectroPar h) t) (4 * a0)
        (4 * a2 - 2 * (h 0 - h 1) ^ 2 * a0) := by
  constructor
  · have hp := o_coeficiente_do_produto hM (espectroSinal m)
    rw [tracoDoQuadrado_sinal] at hp
    exact_mod_cast hp
  · have hp := o_coeficiente_do_produto hM (espectroPar h)
    rw [tracoDoQuadrado_par] at hp
    exact_mod_cast hp

/-- ★ O CORTE DO CALOR LÊ OS COEFICIENTES: com f(u) = e^{−u}, a ação no corte Λ é θ(1/Λ²); se θ tem a expansão
    (a₀, a₂), a ação no corte é a₀Λ⁴ + a₂Λ² + O(1) para Λ grande: o coeficiente de Λ² é a₂. -/
theorem o_corte_do_calor_le_os_coeficientes {θ : ℝ → ℝ} {a0 a2 : ℝ} (h : TemExpansao θ a0 a2) :
    ∃ C Λ₀ : ℝ, ∀ Λ, Λ₀ < Λ → |θ (1 / Λ ^ 2) - (a0 * Λ ^ 4 + a2 * Λ ^ 2)| ≤ C := by
  obtain ⟨C, δ, hδ, hC⟩ := h
  refine ⟨C, 1 / δ + 1, fun Λ hΛ => ?_⟩
  have hΛ1 : 1 < Λ := by
    have : 0 < 1 / δ := div_pos one_pos hδ
    linarith
  have hΛ0 : 0 < Λ := by linarith
  have hsq : Λ < Λ ^ 2 := by nlinarith [mul_pos hΛ0 (sub_pos.mpr hΛ1)]
  have ht : 0 < 1 / Λ ^ 2 := div_pos one_pos (pow_pos hΛ0 2)
  have htδ : 1 / Λ ^ 2 < δ := by
    rw [div_lt_iff₀ (pow_pos hΛ0 2)]
    have h1 : 1 / δ < Λ := by linarith
    rw [div_lt_iff₀ hδ] at h1
    nlinarith [mul_lt_mul_of_pos_left hsq hδ]
  have hb := hC (1 / Λ ^ 2) ht htδ
  have hΛne : Λ ≠ 0 := hΛ0.ne'
  have e : a0 / (1 / Λ ^ 2) ^ 2 + a2 / (1 / Λ ^ 2) = a0 * Λ ^ 4 + a2 * Λ ^ 2 := by
    field
  rwa [e] at hb

/-! ## 7. Parede: o valor não sai do triplo -/

/-- ★★ O VALOR NÃO SAI DO TRIPLO: para todo coeficiente c ≠ 0 e todo valor v do mesmo sinal (v/c > 0), há um único
    corte Λ > 0 com c·Λ² = v. O triplo fixa a forma do coeficiente de Einstein–Hilbert (4 vezes o da variedade); o valor
    vem do corte. -/
theorem o_valor_nao_sai_do_triplo {c v : ℝ} (hcv : 0 < v / c) : ∃! Λ : ℝ, 0 < Λ ∧ c * Λ ^ 2 = v := by
  have hc : c ≠ 0 := by
    rintro rfl
    simp at hcv
  refine ⟨Real.sqrt (v / c), ⟨Real.sqrt_pos.mpr hcv, ?_⟩, ?_⟩
  · rw [Real.sq_sqrt hcv.le]
    field
  · rintro Λ ⟨hΛ, he⟩
    have h2 : Λ ^ 2 = v / c := by
      rw [eq_div_iff hc]
      linarith
    rw [← h2, Real.sqrt_sq hΛ.le]

/-- ★★ A PAREDE NO PRODUTO DO PAR: com o termo de Einstein–Hilbert da variedade c ≠ 0, o termo do produto, 4c·Λ²,
    alcança todo valor v do mesmo sinal de c, e cada valor num único corte. -/
theorem a_parede_no_produto_do_par {c v : ℝ} (hcv : 0 < v / c) : ∃! Λ : ℝ, 0 < Λ ∧ (4 * c) * Λ ^ 2 = v := by
  have h4 : 0 < v / (4 * c) := by
    rw [mul_comm, ← div_div]
    exact div_pos hcv (by norm_num)
  exact o_valor_nao_sai_do_triplo h4

end TGLExt.OCoeficienteDeEinsteinHilbert
