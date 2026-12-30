import TGLExt.OCorteEAPerdaControlada

/-!
# O preço da contenção: sem corte não há atrator único, nos extremos a lacuna some, o máximo está no meio

Leitura [ONTO]: se `betatgl → 0`, a leitura é grátis, sem custo, sem corte efetivo: o sistema não
se contém e não colapsa. Se `betatgl → ∞`, a leitura é instantânea e o sistema colapsa antes de ter
estrutura. O poder está no valor finito de `betatgl`: a contenção calibrada.

Sobre `OCorteEAPerdaControlada` e `OAtratorSemEsconderijo`: um psíon com Hamiltoniano
`H = (ω/2)·σ_x` (a rotação que mistura os dois setores do bit) e um corte, `L = √betatgl · Pz`
(`saltoDoCorte`, `Pz² = Pz`). O Lindblad é `lindPsion betatgl ω`.

* `lindPsion_ff`, `lindPsion_ft`, `lindPsion_tf`, `lindPsion_tt`: o gerador em entradas. O corte
  apaga a coerência com a taxa `γ = betatgl/2`; o Hamiltoniano gira com a frequência `ω`.
* ★★★ `o_espectro_do_psion`: com `ω ≠ 0`, todo autovalor `μ` do Lindblad é `0`, `−γ`, ou raiz de
  `μ² + γ μ + ω² = 0`. ★★ `o_modo_e_autovetor`: cada raiz tem o seu modo explícito `modo ω μ`, não
  nulo para `ω ≠ 0`.
* `taxaLenta γ ω`: `γ/2` se `γ ≤ 2ω`, `(γ − √(γ² − 4ω²))/2` se `γ > 2ω` (regime de Zeno). Com
  `lacuna betatgl ω = taxaLenta (betatgl/2) ω`, `betatgl > 0` e `ω > 0`
  (★★★ `a_parte_real_das_raizes`, ★★ `a_lacuna_e_atingida`, ★★★ `a_lacuna_e_a_taxa_do_atrator`):
  todo autovetor de autovalor não nulo decai pelo menos com a lacuna, e há um que decai exatamente
  com ela.

Os três regimes:

* ★★★ `sem_preco_nao_ha_atrator` (`betatgl = 0`, `ω ≠ 0`): dois estacionários distintos de traço um
  (`½·1` e `Px`) e um modo de autovalor `iω` (parte real zero), que não decai.
* ★★★ `com_preco_o_atrator_e_unico` (`betatgl > 0`, `ω ≠ 0`): o único estacionário de traço um é
  `½·1` (o comutante de `{H, L}` é trivial, critério de `OAtratorSemEsconderijo`); com `ω > 0` a
  lacuna é positiva (`a_lacuna_e_positiva`).
* ★★★ `nos_extremos_a_lacuna_some` (`ω > 0`): `lacuna → 0` quando `betatgl → 0⁺` e quando
  `betatgl → ∞` (no regime de Zeno a lacuna é ≤ `4ω²/betatgl`).
* ★★★★ `a_potencia_vive_no_meio` (`ω > 0`): `lacuna ≤ ω` para todo `betatgl ≥ 0`, com igualdade só
  em `betatgl = 4ω`.

No extremo de cima os teoremas dão congelamento (efeito Zeno): a leitura forte demais prende o
estado no setor lido, e a rotação que levaria ao atrator tem taxa `≈ ω²/γ → 0`. Para todo `betatgl`
finito positivo e `ω ≠ 0` o estacionário de traço um existe e é único; o que some nos extremos é a
lacuna.

PAREDE: ★★★ `o_otimo_nao_escolhe_o_valor`: para todo `b > 0` há `ω > 0` (`ω = b/4`) cujo ótimo é
`b`. O teorema fixa a razão `betatgl/ω = 4`, não o número: que `betatgl = α·√e` seja o ótimo não
sai deste teorema; pediria a frequência interna `ω = betatgl/4`.

A convergência de toda solução ao atrator é teorema em `ACosturaDaEquacaoMestra` (o psíon) e em
`AConvergenciaSemEsconderijo` (dimensão finita, `H` e saltos autoadjuntos); a taxa exponencial
está em `ATaxaDaConvergencia`. [OPEN]: a solução da equação mestra pela base de modos e a lacuna
em dimensão maior que dois. A fronteira não é
tocada: [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OMeioDaContencao

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OGravitonEAImagemDaLeitura
open TGLExt.OAtratorSemEsconderijo TGLExt.OCorteEAPerdaControlada

/-! ## 1. O psíon com rotação e um corte -/

/-- O Hamiltoniano do psíon: `H = (ω/2)·σ_x`. -/
noncomputable def hamiltoniano (ω : ℝ) : Matrix Bool Bool ℂ := ((ω / 2 : ℝ) : ℂ) • sx

theorem hamiltoniano_herm (ω : ℝ) : (hamiltoniano ω)ᴴ = hamiltoniano ω := by
  ext i j
  cases i <;> cases j <;> simp [hamiltoniano, sx, conjTranspose_apply]

/-- O Lindblad do psíon: a rotação `H` e o corte `√betatgl · P_z`. -/
noncomputable def lindPsion (betatgl ω : ℝ) (X : Matrix Bool Bool ℂ) : Matrix Bool Bool ℂ :=
  lind (hamiltoniano ω) ![saltoDoCorte betatgl Pz] X

theorem lindPsion_eq (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (X : Matrix Bool Bool ℂ) :
    lindPsion betatgl ω X = (-Complex.I) • (hamiltoniano ω * X - X * hamiltoniano ω)
      + (betatgl : ℂ) • (Pz * X * Pz - (1 / 2 : ℂ) • (Pz * X + X * Pz)) := by
  simp only [lindPsion, lind, Fin.sum_univ_one, Matrix.cons_val_zero, saltoDoCorte]
  rw [o_gerador_do_corte Pz Pz_herm, Pz_idem, Real.sq_sqrt hb]

theorem lindPsion_ff (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (X : Matrix Bool Bool ℂ) :
    lindPsion betatgl ω X false false
      = -Complex.I * ((ω : ℂ) / 2) * (X true false - X false true) := by
  rw [lindPsion_eq betatgl ω hb]
  simp [hamiltoniano, sx, Pz, Matrix.mul_apply, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff]
  ring

theorem lindPsion_ft (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (X : Matrix Bool Bool ℂ) :
    lindPsion betatgl ω X false true
      = -Complex.I * ((ω : ℂ) / 2) * (X true true - X false false)
        - (betatgl : ℂ) / 2 * X false true := by
  rw [lindPsion_eq betatgl ω hb]
  simp [hamiltoniano, sx, Pz, Matrix.mul_apply, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff]
  ring

theorem lindPsion_tf (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (X : Matrix Bool Bool ℂ) :
    lindPsion betatgl ω X true false
      = -Complex.I * ((ω : ℂ) / 2) * (X false false - X true true)
        - (betatgl : ℂ) / 2 * X true false := by
  rw [lindPsion_eq betatgl ω hb]
  simp [hamiltoniano, sx, Pz, Matrix.mul_apply, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff]
  ring

theorem lindPsion_tt (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (X : Matrix Bool Bool ℂ) :
    lindPsion betatgl ω X true true
      = -Complex.I * ((ω : ℂ) / 2) * (X false true - X true false) := by
  rw [lindPsion_eq betatgl ω hb]
  simp [hamiltoniano, sx, Pz, Matrix.mul_apply, -mul_eq_mul_left_iff, -mul_eq_mul_right_iff]
  ring

/-! ## 2. O espectro do Lindblad do psíon -/

/-- O modo de um autovalor `μ` do bloco que gira. -/
noncomputable def modo (ω : ℝ) (μ : ℂ) : Matrix Bool Bool ℂ :=
  Matrix.of (fun i j => if i = j then (if i = false then Complex.I * ω else -(Complex.I * ω))
    else (if i = false then μ else -μ))

theorem modo_ff (ω : ℝ) (μ : ℂ) : modo ω μ false false = Complex.I * ω := rfl
theorem modo_ft (ω : ℝ) (μ : ℂ) : modo ω μ false true = μ := rfl
theorem modo_tf (ω : ℝ) (μ : ℂ) : modo ω μ true false = -μ := rfl
theorem modo_tt (ω : ℝ) (μ : ℂ) : modo ω μ true true = -(Complex.I * ω) := rfl

theorem modo_ne_zero (ω : ℝ) (hω : ω ≠ 0) (μ : ℂ) : modo ω μ ≠ 0 := by
  intro h
  have h1 := congrFun (congrFun h false) false
  rw [modo_ff, Matrix.zero_apply] at h1
  have h2 : (ω : ℂ) = 0 := (mul_eq_zero.mp h1).resolve_left Complex.I_ne_zero
  exact hω (Complex.ofReal_eq_zero.mp h2)

/-- ★★ O MODO É AUTOVETOR: se `μ² + (betatgl/2)·μ + ω² = 0`, o Lindblad leva o modo em `μ` vezes
    ele mesmo. -/
theorem o_modo_e_autovetor (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (μ : ℂ)
    (hμ : μ ^ 2 + (betatgl : ℂ) / 2 * μ + (ω : ℂ) ^ 2 = 0) :
    lindPsion betatgl ω (modo ω μ) = μ • modo ω μ := by
  ext i j
  cases i <;> cases j
  · rw [lindPsion_ff _ _ hb, Matrix.smul_apply, smul_eq_mul, modo_ff, modo_ft, modo_tf]
    ring
  · rw [lindPsion_ft _ _ hb, Matrix.smul_apply, smul_eq_mul, modo_ff, modo_ft, modo_tt]
    linear_combination (-1 : ℂ) * hμ + (ω : ℂ) ^ 2 * Complex.I_sq
  · rw [lindPsion_tf _ _ hb, Matrix.smul_apply, smul_eq_mul, modo_ff, modo_tf, modo_tt]
    linear_combination hμ - (ω : ℂ) ^ 2 * Complex.I_sq
  · rw [lindPsion_tt _ _ hb, Matrix.smul_apply, smul_eq_mul, modo_ft, modo_tf, modo_tt]
    ring

/-- ★★★ O ESPECTRO DO PSÍON: todo autovalor do Lindblad é `0`, `−betatgl/2`, ou raiz de
    `μ² + (betatgl/2)·μ + ω² = 0`. -/
theorem o_espectro_do_psion (betatgl ω : ℝ) (hb : 0 ≤ betatgl) (hω : ω ≠ 0) (μ : ℂ)
    (X : Matrix Bool Bool ℂ) (hX : X ≠ 0) (h : lindPsion betatgl ω X = μ • X) :
    μ = 0 ∨ μ = -((betatgl : ℂ) / 2) ∨ μ ^ 2 + (betatgl : ℂ) / 2 * μ + (ω : ℂ) ^ 2 = 0 := by
  have eff := congrFun (congrFun h false) false
  have eft := congrFun (congrFun h false) true
  have etf := congrFun (congrFun h true) false
  have ett := congrFun (congrFun h true) true
  rw [lindPsion_ff _ _ hb, Matrix.smul_apply, smul_eq_mul] at eff
  rw [lindPsion_ft _ _ hb, Matrix.smul_apply, smul_eq_mul] at eft
  rw [lindPsion_tf _ _ hb, Matrix.smul_apply, smul_eq_mul] at etf
  rw [lindPsion_tt _ _ hb, Matrix.smul_apply, smul_eq_mul] at ett
  have hτ : μ * (X false false + X true true) = 0 := by linear_combination -eff - ett
  have hw : (μ + (betatgl : ℂ) / 2) * (X false true + X true false) = 0 := by
    linear_combination -eft - etf
  have hu : μ * (X false false - X true true)
      = Complex.I * ω * (X false true - X true false) := by
    linear_combination -eff + ett
  have hv : (μ + (betatgl : ℂ) / 2) * (X false true - X true false)
      = Complex.I * ω * (X false false - X true true) := by
    linear_combination -eft + etf
  by_cases hμ0 : μ = 0
  · exact Or.inl hμ0
  by_cases hμγ : μ = -((betatgl : ℂ) / 2)
  · exact Or.inr (Or.inl hμγ)
  refine Or.inr (Or.inr ?_)
  have h1 : X false false + X true true = 0 := (mul_eq_zero.mp hτ).resolve_left hμ0
  have hγ0 : μ + (betatgl : ℂ) / 2 ≠ 0 := by
    intro h0
    apply hμγ
    linear_combination h0
  have h2 : X false true + X true false = 0 := (mul_eq_zero.mp hw).resolve_left hγ0
  have h3 : (μ ^ 2 + (betatgl : ℂ) / 2 * μ + (ω : ℂ) ^ 2) * (X false true - X true false) = 0 := by
    linear_combination μ * hv + Complex.I * (ω : ℂ) * hu
      + (ω : ℂ) ^ 2 * (X false true - X true false) * Complex.I_sq
  by_contra hq
  have hbc : X false true - X true false = 0 := (mul_eq_zero.mp h3).resolve_left hq
  have hIω : Complex.I * (ω : ℂ) ≠ 0 :=
    mul_ne_zero Complex.I_ne_zero (Complex.ofReal_ne_zero.mpr hω)
  have had : X false false - X true true = 0 := by
    have h4 : Complex.I * (ω : ℂ) * (X false false - X true true) = 0 := by
      rw [← hv, hbc, mul_zero]
    exact (mul_eq_zero.mp h4).resolve_left hIω
  apply hX
  ext i j
  cases i <;> cases j <;> simp only [Matrix.zero_apply]
  · linear_combination (h1 + had) / 2
  · linear_combination (h2 + hbc) / 2
  · linear_combination (h2 - hbc) / 2
  · linear_combination (h1 - had) / 2

/-! ## 3. A lacuna -/

/-- A taxa mais lenta: `γ/2` abaixo de `2ω`, `(γ − √(γ² − 4ω²))/2` acima (Zeno). -/
noncomputable def taxaLenta (γ ω : ℝ) : ℝ :=
  if γ ≤ 2 * ω then γ / 2 else (γ - Real.sqrt (γ ^ 2 - 4 * ω ^ 2)) / 2

/-- A LACUNA do psíon com o corte `√betatgl · P_z`. -/
noncomputable def lacuna (betatgl ω : ℝ) : ℝ := taxaLenta (betatgl / 2) ω

theorem taxaLenta_le_metade (γ ω : ℝ) : taxaLenta γ ω ≤ γ / 2 := by
  unfold taxaLenta
  split_ifs
  · exact le_rfl
  · have := Real.sqrt_nonneg (γ ^ 2 - 4 * ω ^ 2)
    linarith

theorem raiz_menor (γ ω : ℝ) (hγ : 0 ≤ γ) : Real.sqrt (γ ^ 2 - 4 * ω ^ 2) ≤ γ := by
  calc Real.sqrt (γ ^ 2 - 4 * ω ^ 2) ≤ Real.sqrt (γ ^ 2) :=
        Real.sqrt_le_sqrt (by nlinarith [sq_nonneg ω])
    _ = γ := Real.sqrt_sq hγ

theorem taxaLenta_nonneg (γ ω : ℝ) (hγ : 0 ≤ γ) : 0 ≤ taxaLenta γ ω := by
  unfold taxaLenta
  split_ifs
  · linarith
  · have := raiz_menor γ ω hγ
    linarith

theorem taxaLenta_pos (γ ω : ℝ) (hγ : 0 < γ) (hω : 0 < ω) : 0 < taxaLenta γ ω := by
  unfold taxaLenta
  split_ifs with h
  · linarith
  · have h' : 2 * ω < γ := not_le.mp h
    have h4 : 0 < 4 * ω ^ 2 := by have := pow_pos hω 2; linarith
    have hp : 0 < (γ - 2 * ω) * (γ + 2 * ω) := mul_pos (by linarith) (by linarith)
    have hlt : Real.sqrt (γ ^ 2 - 4 * ω ^ 2) < γ := by
      calc Real.sqrt (γ ^ 2 - 4 * ω ^ 2) < Real.sqrt (γ ^ 2) :=
            Real.sqrt_lt_sqrt (by nlinarith) (by linarith)
        _ = γ := Real.sqrt_sq hγ.le
    linarith

/-- ★★★ A PARTE REAL DAS RAÍZES: toda raiz de `μ² + γ μ + ω² = 0` tem `Re μ ≤ −taxaLenta γ ω`. -/
theorem a_parte_real_das_raizes (γ ω : ℝ) (hγ : 0 ≤ γ) (hω : 0 < ω) (μ : ℂ)
    (hμ : μ ^ 2 + (γ : ℂ) * μ + (ω : ℂ) ^ 2 = 0) : μ.re ≤ -taxaLenta γ ω := by
  have hre := congrArg Complex.re hμ
  have him := congrArg Complex.im hμ
  simp only [sq, Complex.add_re, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
    Complex.zero_re, Complex.add_im, Complex.mul_im, Complex.zero_im] at hre him
  have hy : μ.im * (2 * μ.re + γ) = 0 := by linear_combination him
  rcases mul_eq_zero.mp hy with h0 | h0
  · have hq : (2 * μ.re + γ) ^ 2 = γ ^ 2 - 4 * ω ^ 2 := by
      linear_combination 4 * hre + 4 * μ.im * h0
    unfold taxaLenta
    split_ifs with hc
    · have hp : 0 ≤ (2 * ω - γ) * (2 * ω + γ) := mul_nonneg (by linarith) (by linarith)
      have h5 : (2 * μ.re + γ) ^ 2 ≤ 0 := by
        rw [hq]
        nlinarith
      have h6 : (2 * μ.re + γ) ^ 2 = 0 := le_antisymm h5 (sq_nonneg _)
      have h7 : 2 * μ.re + γ = 0 := (pow_eq_zero_iff two_ne_zero).mp h6
      linarith
    · have hD : 2 * μ.re + γ ≤ Real.sqrt (γ ^ 2 - 4 * ω ^ 2) := by
        rw [← hq, Real.sqrt_sq_eq_abs]
        exact le_abs_self _
      linarith
  · have hle := taxaLenta_le_metade γ ω
    linarith

/-- ★★ A LACUNA É ATINGIDA: há uma raiz com `Re μ = −taxaLenta γ ω`. -/
theorem a_lacuna_e_atingida (γ ω : ℝ) (hγ : 0 ≤ γ) (hω : 0 < ω) :
    ∃ μ : ℂ, μ ^ 2 + (γ : ℂ) * μ + (ω : ℂ) ^ 2 = 0 ∧ μ.re = -taxaLenta γ ω := by
  unfold taxaLenta
  split_ifs with h
  · have hp : 0 ≤ (2 * ω - γ) * (2 * ω + γ) := mul_nonneg (by linarith) (by linarith)
    have hD : Real.sqrt (4 * ω ^ 2 - γ ^ 2) ^ 2 = 4 * ω ^ 2 - γ ^ 2 :=
      Real.sq_sqrt (by nlinarith)
    generalize Real.sqrt (4 * ω ^ 2 - γ ^ 2) = S at hD
    refine ⟨⟨-γ / 2, S / 2⟩, ?_, ?_⟩
    · apply Complex.ext
      · simp only [sq, Complex.add_re, Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im,
          Complex.zero_re]
        linear_combination (-1 / 4 : ℝ) * hD
      · simp only [sq, Complex.add_im, Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im,
          Complex.zero_im]
        ring
    · show -γ / 2 = -(γ / 2)
      ring
  · have h' : 2 * ω < γ := not_le.mp h
    have hp : 0 < (γ - 2 * ω) * (γ + 2 * ω) := mul_pos (by linarith) (by linarith)
    have hD : Real.sqrt (γ ^ 2 - 4 * ω ^ 2) ^ 2 = γ ^ 2 - 4 * ω ^ 2 :=
      Real.sq_sqrt (by nlinarith)
    refine ⟨(((-γ + Real.sqrt (γ ^ 2 - 4 * ω ^ 2)) / 2 : ℝ) : ℂ), ?_, ?_⟩
    · have h1 : ((-γ + Real.sqrt (γ ^ 2 - 4 * ω ^ 2)) / 2) ^ 2
          + γ * ((-γ + Real.sqrt (γ ^ 2 - 4 * ω ^ 2)) / 2) + ω ^ 2 = 0 := by
        linear_combination hD / 4
      exact_mod_cast h1
    · rw [Complex.ofReal_re]
      ring

/-! ## 4. Os três regimes -/

/-- O psíon tem a luz como estacionário em todo `betatgl`. -/
theorem a_luz_e_estacionaria_no_psion (betatgl ω : ℝ) (hb : 0 ≤ betatgl) :
    lindPsion betatgl ω umAbsoluto = 0 := by
  rw [lindPsion_eq betatgl ω hb]
  simp only [umAbsoluto, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_one, Matrix.one_mul,
    Pz_idem]
  module

theorem Px_eq : Px = (1 / 2 : ℂ) • (1 + sx) := by
  ext i j
  cases i <;> cases j <;> simp [Px, sx]

theorem sx_comuta_com_Px : sx * Px = Px * sx := by
  ext i j
  cases i <;> cases j <;> simp [Px, sx, Matrix.mul_apply]

/-- ★★★ SEM PREÇO NÃO HÁ ATRATOR: com `betatgl = 0`, `½·1` e `P_x` são dois estacionários distintos
    de traço um, e o modo de autovalor `iω` não decai (parte real zero). -/
theorem sem_preco_nao_ha_atrator (ω : ℝ) (hω : ω ≠ 0) :
    lindPsion 0 ω umAbsoluto = 0 ∧ lindPsion 0 ω Px = 0 ∧ trace Px = 1 ∧
      Px ≠ umAbsoluto ∧
      lindPsion 0 ω (modo ω (Complex.I * ω)) = (Complex.I * ω) • modo ω (Complex.I * ω) ∧
      modo ω (Complex.I * ω) ≠ 0 ∧ (Complex.I * (ω : ℂ)).re = 0 := by
  refine ⟨a_luz_e_estacionaria_no_psion 0 ω le_rfl, ?_, ?_, ?_, ?_, modo_ne_zero ω hω _, ?_⟩
  · rw [lindPsion_eq 0 ω le_rfl]
    have h : hamiltoniano ω * Px - Px * hamiltoniano ω = 0 := by
      simp only [hamiltoniano, Matrix.smul_mul, Matrix.mul_smul, sx_comuta_com_Px, sub_self]
    rw [h]
    simp
  · norm_num [Px, Matrix.trace, Fintype.sum_bool]
  · intro h
    have h1 := congrFun (congrFun h false) true
    simp [Px, umAbsoluto] at h1
  · apply o_modo_e_autovetor 0 ω le_rfl
    push_cast
    linear_combination (ω : ℂ) ^ 2 * Complex.I_sq
  · simp

/-- ★★★ COM PREÇO FINITO O ATRATOR É ÚNICO: com `betatgl > 0` e `ω ≠ 0`, o único estacionário de
    traço um é `½·1`: o comutante de `{H, L}` é trivial. -/
theorem com_preco_o_atrator_e_unico (betatgl ω : ℝ) (hb : 0 < betatgl) (hω : ω ≠ 0)
    (σ : Matrix Bool Bool ℂ) (hσ : lindPsion betatgl ω σ = 0) (hσt : trace σ = 1) :
    σ = umAbsoluto := by
  refine (o_atrator_e_unico_sse_nao_ha_esconderijo (hamiltoniano ω) (hamiltoniano_herm ω)
    ![saltoDoCorte betatgl Pz] umAbsoluto umAbsoluto_posDef umAbsoluto_traco
    (a_luz_e_estacionaria_no_psion betatgl ω hb.le)).mpr ?_ σ hσ hσt
  intro X hX
  obtain ⟨hXH, hXL⟩ := hX
  have h0 := (hXL 0).1
  simp only [Matrix.cons_val_zero, saltoDoCorte, Matrix.mul_smul, Matrix.smul_mul] at h0
  have hs : ((Real.sqrt betatgl : ℝ) : ℂ) ≠ 0 :=
    Complex.ofReal_ne_zero.mpr (Real.sqrt_pos.mpr hb).ne'
  have hz : X * Pz = Pz * X := smul_right_injective _ hs h0
  have hsx : X * sx = sx * X := by
    simp only [hamiltoniano, Matrix.mul_smul, Matrix.smul_mul] at hXH
    have hw : ((ω / 2 : ℝ) : ℂ) ≠ 0 := by
      have : ω / 2 ≠ 0 := div_ne_zero hω two_ne_zero
      exact_mod_cast this
    exact smul_right_injective _ hw hXH
  have hx : X * Px = Px * X := by
    rw [Px_eq, Matrix.mul_smul, Matrix.smul_mul, Matrix.mul_add, Matrix.add_mul, Matrix.mul_one,
      Matrix.one_mul, hsx]
  exact duas_leituras_sem_esconderijo X hz hx

/-- A lacuna é positiva com preço positivo. -/
theorem a_lacuna_e_positiva (betatgl ω : ℝ) (hb : 0 < betatgl) (hω : 0 < ω) :
    0 < lacuna betatgl ω :=
  taxaLenta_pos _ _ (by linarith) hω

/-- ★★★ A LACUNA É A TAXA DO ATRATOR: com `betatgl > 0` e `ω > 0`, todo autovetor de autovalor não
    nulo decai pelo menos com a lacuna, e há um autovetor que decai exatamente com ela. -/
theorem a_lacuna_e_a_taxa_do_atrator (betatgl ω : ℝ) (hb : 0 < betatgl) (hω : 0 < ω) :
    (∀ (μ : ℂ) (X : Matrix Bool Bool ℂ), X ≠ 0 → lindPsion betatgl ω X = μ • X → μ ≠ 0 →
        μ.re ≤ -lacuna betatgl ω) ∧
      (∃ (μ : ℂ) (X : Matrix Bool Bool ℂ), X ≠ 0 ∧ lindPsion betatgl ω X = μ • X ∧
        μ.re = -lacuna betatgl ω) := by
  have hc : (((betatgl / 2 : ℝ)) : ℂ) = (betatgl : ℂ) / 2 := by simp
  constructor
  · intro μ X hX h hμ0
    rcases o_espectro_do_psion betatgl ω hb.le hω.ne' μ X hX h with h1 | h1 | h1
    · exact absurd h1 hμ0
    · have hre : μ.re = -(betatgl / 2) := by
        rw [h1, ← hc, Complex.neg_re, Complex.ofReal_re]
      have hle := taxaLenta_le_metade (betatgl / 2) ω
      unfold lacuna
      linarith
    · rw [← hc] at h1
      exact a_parte_real_das_raizes (betatgl / 2) ω (by linarith) hω μ h1
  · obtain ⟨μ, hμ, hre⟩ := a_lacuna_e_atingida (betatgl / 2) ω (by linarith) hω
    rw [hc] at hμ
    exact ⟨μ, modo ω μ, modo_ne_zero ω hω.ne' μ, o_modo_e_autovetor betatgl ω hb.le μ hμ, hre⟩

/-- ★★★ NOS EXTREMOS A LACUNA SOME: `lacuna → 0` quando `betatgl → 0⁺` e quando `betatgl → ∞`. -/
theorem nos_extremos_a_lacuna_some (ω : ℝ) (hω : 0 < ω) :
    Tendsto (fun b => lacuna b ω) (𝓝[>] 0) (𝓝 0) ∧
      Tendsto (fun b => lacuna b ω) atTop (𝓝 0) := by
  constructor
  · have h1 : Tendsto (fun b : ℝ => b / 4) (𝓝[>] 0) (𝓝 0) := by
      have h : Tendsto (fun b : ℝ => b / 4) (𝓝 0) (𝓝 (0 / 4)) := tendsto_id.div_const 4
      rw [zero_div] at h
      exact tendsto_nhdsWithin_of_tendsto_nhds h
    refine h1.congr' ?_
    filter_upwards [Ioo_mem_nhdsGT (by linarith : (0 : ℝ) < 4 * ω)] with b hb
    unfold lacuna taxaLenta
    rw [if_pos (by linarith [hb.2])]
    ring
  · have hup : Tendsto (fun b : ℝ => 4 * ω ^ 2 / b) atTop (𝓝 0) :=
      Tendsto.const_div_atTop tendsto_id _
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds hup ?_ ?_
    · filter_upwards [eventually_ge_atTop 0] with b hb
      exact taxaLenta_nonneg _ ω (by linarith)
    · filter_upwards [eventually_gt_atTop (4 * ω)] with b hb
      unfold lacuna taxaLenta
      rw [if_neg (not_le.mpr (by linarith))]
      have hS := Real.sqrt_nonneg ((b / 2) ^ 2 - 4 * ω ^ 2)
      have hp : 0 < (b / 2 - 2 * ω) * (b / 2 + 2 * ω) := mul_pos (by linarith) (by linarith)
      have hD : Real.sqrt ((b / 2) ^ 2 - 4 * ω ^ 2) ^ 2 = (b / 2) ^ 2 - 4 * ω ^ 2 :=
        Real.sq_sqrt (by nlinarith)
      have hSγ := raiz_menor (b / 2) ω (by linarith)
      rw [le_div_iff₀ (by linarith)]
      nlinarith [mul_nonneg hS (sub_nonneg.mpr hSγ), hD]

/-- ★★★★ A POTÊNCIA VIVE NO MEIO: `lacuna ≤ ω` para todo `betatgl ≥ 0`, e a igualdade vale
    exatamente em `betatgl = 4ω`. -/
theorem a_potencia_vive_no_meio (ω : ℝ) (hω : 0 < ω) :
    (∀ b : ℝ, 0 ≤ b → lacuna b ω ≤ ω) ∧ lacuna (4 * ω) ω = ω ∧
      (∀ b : ℝ, 0 ≤ b → b ≠ 4 * ω → lacuna b ω < ω) := by
  have hlt : ∀ b : ℝ, 0 ≤ b → b ≠ 4 * ω → lacuna b ω < ω := by
    intro b hb hne
    unfold lacuna taxaLenta
    split_ifs with h
    · have : b < 4 * ω := lt_of_le_of_ne (by linarith) hne
      linarith
    · have h2 : 2 * ω < b / 2 := not_le.mp h
      have hp : 0 < ω * (b / 2 - 2 * ω) := mul_pos hω (by linarith)
      have hk : b / 2 - 2 * ω < Real.sqrt ((b / 2) ^ 2 - 4 * ω ^ 2) := by
        calc b / 2 - 2 * ω = Real.sqrt ((b / 2 - 2 * ω) ^ 2) :=
              (Real.sqrt_sq (by linarith)).symm
          _ < Real.sqrt ((b / 2) ^ 2 - 4 * ω ^ 2) :=
              Real.sqrt_lt_sqrt (sq_nonneg _) (by nlinarith)
      linarith
  have heq : lacuna (4 * ω) ω = ω := by
    unfold lacuna taxaLenta
    rw [if_pos (by linarith)]
    ring
  refine ⟨fun b hb => ?_, heq, hlt⟩
  by_cases h : b = 4 * ω
  · rw [h, heq]
  · exact (hlt b hb h).le

/-- ★★★ PAREDE: O ÓTIMO NÃO ESCOLHE O VALOR. Para todo `b > 0` há uma frequência `ω > 0` cujo
    ótimo é exatamente `b`: o teorema fixa a razão `betatgl/ω = 4`, não o número `betatgl`. -/
theorem o_otimo_nao_escolhe_o_valor (b : ℝ) (hb : 0 < b) :
    ∃ ω : ℝ, 0 < ω ∧ lacuna b ω = ω ∧ ∀ b' : ℝ, 0 ≤ b' → b' ≠ b → lacuna b' ω < ω := by
  refine ⟨b / 4, by linarith, ?_, ?_⟩
  · have h := (a_potencia_vive_no_meio (b / 4) (by linarith)).2.1
    rwa [show 4 * (b / 4) = b by ring] at h
  · intro b' hb' hne
    have h := (a_potencia_vive_no_meio (b / 4) (by linarith)).2.2 b' hb'
    rw [show 4 * (b / 4) = b by ring] at h
    exact h hne

/-- ★★★★ O PREÇO DA CONTENÇÃO, junto, para `ω > 0`: com `betatgl = 0`, `Px` é estacionário de traço
    um distinto de `½·1`; com `betatgl > 0`, o único estacionário de traço um é `½·1` e a lacuna é
    positiva; a lacuna tende a zero nos dois extremos; o máximo `ω` é atingido só em
    `betatgl = 4ω`. -/
theorem o_preco_da_contencao (ω : ℝ) (hω : 0 < ω) :
    (lindPsion 0 ω Px = 0 ∧ Px ≠ umAbsoluto ∧ trace Px = 1) ∧
      (∀ b : ℝ, 0 < b → ∀ σ : Matrix Bool Bool ℂ, lindPsion b ω σ = 0 → trace σ = 1 →
        σ = umAbsoluto) ∧
      (∀ b : ℝ, 0 < b → 0 < lacuna b ω) ∧
      Tendsto (fun b => lacuna b ω) (𝓝[>] 0) (𝓝 0) ∧
      Tendsto (fun b => lacuna b ω) atTop (𝓝 0) ∧
      lacuna (4 * ω) ω = ω ∧ (∀ b : ℝ, 0 ≤ b → b ≠ 4 * ω → lacuna b ω < ω) := by
  obtain ⟨_, h2, h3, h4, _⟩ := sem_preco_nao_ha_atrator ω hω.ne'
  exact ⟨⟨h2, h4, h3⟩, fun b hb σ hσ hσt => com_preco_o_atrator_e_unico b ω hb hω.ne' σ hσ hσt,
    fun b hb => a_lacuna_e_positiva b ω hb hω, (nos_extremos_a_lacuna_some ω hω).1,
    (nos_extremos_a_lacuna_some ω hω).2, (a_potencia_vive_no_meio ω hω).2.1,
    (a_potencia_vive_no_meio ω hω).2.2⟩

end TGLExt.OMeioDaContencao
