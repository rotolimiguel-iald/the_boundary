import TGLExt.OAtratorSemEsconderijo

/-!
# A convergência ao Um Absoluto (o psíon com as duas leituras)

O gerador das duas leituras do psíon, `lind 0 (duasLeituras betatgl)` (a leitura do bit `Pz` e a
leitura da fase `Px`, com a taxa `betatgl`), e o estado `½·1` (`umAbsoluto`).

As duas leituras comutam: `leituraDe Pz (leituraDe Px X) = leituraDe Px (leituraDe Pz X) = tr X·½·1`.
Com `T X = tr X·½·1`, `C₁ X = leituraDe Pz X + leituraDe Px X − 2·T X` e
`C₂ X = X − leituraDe Pz X − leituraDe Px X + T X`, todo `X` é `T X + C₁ X + C₂ X`, e o gerador
age em cada parte por um número: `0`, `−betatgl`, `−2·betatgl`.

* `as_leituras_comutam`: as duas leituras comutam, e a composta é `T`.
* ★★ `os_modos_e_as_taxas`: `lind (T X) = 0`, `lind (C₁ X) = −betatgl·C₁ X`,
  `lind (C₂ X) = −2·betatgl·C₂ X`.
* ★★ `o_fluxo_das_duas_leituras`: `fluxo t ρ = T ρ + e^{−betatgl·t}·C₁ ρ + e^{−2·betatgl·t}·C₂ ρ`
  começa em `ρ` e tem derivada `lind (fluxo t ρ)` em todo tempo.
* `o_fluxo_e_o_transporte_de_uma_leitura_e_da_outra`: `fluxo t = transporte Pz t ∘ transporte Px t`,
  com o transporte de uma leitura do kernel (`AMaquinaEOGeradorImpresso.transporte`).
* ★★★ `toda_solucao_e_o_fluxo`: uma curva `σ` com `σ' = lind σ` em todo `t ≥ 0` é `fluxo t (σ 0)`
  em todo `t ≥ 0`.
* ★★★ `o_um_absoluto_atrai`: com `betatgl > 0`, toda solução tende a `tr σ(0)·½·1`, entrada a
  entrada; com traço um (`o_um_absoluto_atrai_o_estado`), ao Um Absoluto `½·1`.
* ★★ `a_taxa_da_convergencia`: `σ(t) − tr σ(0)·½·1 = e^{−betatgl·t}·C₁ σ(0) + e^{−2·betatgl·t}·C₂ σ(0)`.
* ★★ `a_taxa_e_exatamente_betatgl`: no estado do bit, `fluxo t Pz = ½·1 + e^{−betatgl·t}·(Pz − ½·1)`:
  a taxa mais lenta é `betatgl` e é atingida.

O que NÃO está aqui: o caso geral (um gerador de Lindblad qualquer, com estado estacionário fiel e
comutante trivial, converge ao estado), que é teorema em `OConvergenciaDeFrigerio`
[KNOWN: Spohn 1977; Frigerio 1978]; a dimensão infinita. Leitura [ONTO]: `Pz` e `Px` como as duas leituras do psíon (o bit e a fase).
`AFronteira` segue [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false

namespace TGLExt.AConvergenciaAoUmAbsoluto

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OGravitonEAImagemDaLeitura
open TGLExt.AMaquinaEOGeradorImpresso TGLExt.OAtratorSemEsconderijo

/-! ## 1. A leitura é linear -/

section Linear

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

theorem leituraDe_add (P X Y : Matrix ι ι ℂ) :
    leituraDe P (X + Y) = leituraDe P X + leituraDe P Y := by
  unfold leituraDe
  simp only [Matrix.mul_add, Matrix.add_mul]
  abel

theorem leituraDe_sub (P X Y : Matrix ι ι ℂ) :
    leituraDe P (X - Y) = leituraDe P X - leituraDe P Y := by
  have h := leituraDe_add P (X - Y) Y
  rw [sub_add_cancel] at h
  rw [h]
  abel

theorem leituraDe_smul (P X : Matrix ι ι ℂ) (c : ℂ) :
    leituraDe P (c • X) = c • leituraDe P X := by
  unfold leituraDe
  simp only [Matrix.mul_smul, Matrix.smul_mul, smul_add]

end Linear

/-! ## 2. As duas leituras em `M2` -/

/-- A leitura do bit apaga as coerências. -/
theorem leituraPz_eq (X : M2) :
    leituraDe Pz X = Matrix.of (fun i j => if i = j then X i j else 0) := by
  ext i j
  cases i <;> cases j <;>
    simp [leituraDe, Pz, Matrix.mul_apply, Matrix.sub_apply, Matrix.one_apply]

/-- A leitura da fase: a média da diagonal na diagonal, a média das coerências fora dela. -/
theorem leituraPx_eq (X : M2) :
    leituraDe Px X = Matrix.of (fun i j => if i = j then (X false false + X true true) / 2
      else (X false true + X true false) / 2) := by
  ext i j
  cases i <;> cases j <;>
    simp [leituraDe, Px, Matrix.mul_apply, Matrix.sub_apply, Matrix.one_apply] <;>
    ring

theorem traco_leituraPz (X : M2) : trace (leituraDe Pz X) = trace X := by
  rw [leituraPz_eq]
  simp [Matrix.trace]

theorem traco_leituraPx (X : M2) : trace (leituraDe Px X) = trace X := by
  rw [leituraPx_eq]
  simp [Matrix.trace]
  ring

theorem leituraPz_um : leituraDe Pz umAbsoluto = umAbsoluto := by
  rw [leituraPz_eq]
  ext i j
  cases i <;> cases j <;> simp [umAbsoluto]

theorem leituraPx_um : leituraDe Px umAbsoluto = umAbsoluto := by
  rw [leituraPx_eq]
  ext i j
  cases i <;> cases j <;> simp [umAbsoluto]


/-- A leitura do bit depois da da fase: a média do traço. -/
theorem leituraPz_leituraPx (X : M2) : leituraDe Pz (leituraDe Px X) = trace X • umAbsoluto := by
  rw [leituraPz_eq, leituraPx_eq]
  ext i j
  cases i <;> cases j <;> simp [umAbsoluto, Matrix.trace] <;> ring

/-- A leitura da fase depois da do bit: a média do traço. -/
theorem leituraPx_leituraPz (X : M2) : leituraDe Px (leituraDe Pz X) = trace X • umAbsoluto := by
  rw [leituraPx_eq, leituraPz_eq]
  ext i j
  cases i <;> cases j <;> simp [umAbsoluto, Matrix.trace] <;> ring

/-- ★ As duas leituras comutam, e a composta é `X ↦ tr X·½·1`. -/
theorem as_leituras_comutam (X : M2) :
    leituraDe Pz (leituraDe Px X) = leituraDe Px (leituraDe Pz X) ∧
      leituraDe Pz (leituraDe Px X) = trace X • umAbsoluto :=
  ⟨(leituraPz_leituraPx X).trans (leituraPx_leituraPz X).symm, leituraPz_leituraPx X⟩

theorem idemPz (X : M2) : leituraDe Pz (leituraDe Pz X) = leituraDe Pz X :=
  a_leitura_pelos_cantos_e_idempotente Pz Pz_idem X

theorem idemPx (X : M2) : leituraDe Px (leituraDe Px X) = leituraDe Px X :=
  a_leitura_pelos_cantos_e_idempotente Px Px_idem X


/-! ## 3. As três partes e o gerador -/

/-- A leitura como mapa linear. -/
noncomputable def leituraL (P : M2) : M2 →ₗ[ℂ] M2 where
  toFun := leituraDe P
  map_add' X Y := leituraDe_add P X Y
  map_smul' c X := by simp [leituraDe_smul]

/-- `T X = tr X·½·1`. -/
noncomputable def mediaL : M2 →ₗ[ℂ] M2 where
  toFun X := trace X • umAbsoluto
  map_add' X Y := by simp [Matrix.trace_add, add_smul]
  map_smul' c X := by simp [Matrix.trace_smul, smul_smul]

/-- `C₁ X = leituraDe Pz X + leituraDe Px X − 2·T X`. -/
noncomputable def C1L : M2 →ₗ[ℂ] M2 := leituraL Pz + leituraL Px - (2 : ℂ) • mediaL

/-- `C₂ X = X − leituraDe Pz X − leituraDe Px X + T X`. -/
noncomputable def C2L : M2 →ₗ[ℂ] M2 := LinearMap.id - leituraL Pz - leituraL Px + mediaL

theorem mediaL_apply (X : M2) : mediaL X = trace X • umAbsoluto := rfl

theorem C1L_apply (X : M2) :
    C1L X = leituraDe Pz X + leituraDe Px X - (2 : ℂ) • (trace X • umAbsoluto) := rfl

theorem C2L_apply (X : M2) :
    C2L X = X - leituraDe Pz X - leituraDe Px X + trace X • umAbsoluto := rfl

/-- Todo `X` é a soma das três partes. -/
theorem a_decomposicao (X : M2) : X = mediaL X + C1L X + C2L X := by
  rw [mediaL_apply, C1L_apply, C2L_apply]
  module

/-- O gerador das duas leituras é `betatgl·(leituraDe Pz − 1) + betatgl·(leituraDe Px − 1)`. -/
theorem lind_das_duas (betatgl : ℝ) (hb : 0 ≤ betatgl) (X : M2) :
    lind 0 (duasLeituras betatgl) X
      = (betatgl : ℂ) • (leituraDe Pz X - X) + (betatgl : ℂ) • (leituraDe Px X - X) := by
  rw [lind_das_duas_leituras, o_gerador_impresso_e_a_leitura_com_a_taxa Pz Pz_idem Pz_herm betatgl hb,
    o_gerador_impresso_e_a_leitura_com_a_taxa Px Px_idem Px_herm betatgl hb]

/-- ★★ Os modos e as taxas: `0` na média do traço, `−betatgl` em `C₁`, `−2·betatgl` em `C₂`. -/
theorem os_modos_e_as_taxas (betatgl : ℝ) (hb : 0 ≤ betatgl) (X : M2) :
    lind 0 (duasLeituras betatgl) (mediaL X) = 0 ∧
      lind 0 (duasLeituras betatgl) (C1L X) = (-(betatgl : ℂ)) • C1L X ∧
      lind 0 (duasLeituras betatgl) (C2L X) = (-(2 * betatgl : ℂ)) • C2L X := by
  refine ⟨?_, ?_, ?_⟩
  · rw [lind_das_duas betatgl hb, mediaL_apply]
    simp only [leituraDe_smul, leituraPz_um, leituraPx_um, sub_self, smul_zero, add_zero]
  · rw [lind_das_duas betatgl hb, C1L_apply]
    simp only [leituraDe_add, leituraDe_sub, leituraDe_smul, idemPz, idemPx, leituraPz_leituraPx,
      leituraPx_leituraPz, leituraPz_um, leituraPx_um]
    module
  · rw [lind_das_duas betatgl hb, C2L_apply]
    simp only [leituraDe_add, leituraDe_sub, leituraDe_smul, idemPz, idemPx, leituraPz_leituraPx,
      leituraPx_leituraPz, leituraPz_um, leituraPx_um]
    module

/-- As partes do gerador: a média do traço não se move, `C₁` com `−betatgl`, `C₂` com `−2·betatgl`. -/
theorem as_partes_do_gerador (betatgl : ℝ) (hb : 0 ≤ betatgl) (X : M2) :
    mediaL (lind 0 (duasLeituras betatgl) X) = 0 ∧
      C1L (lind 0 (duasLeituras betatgl) X) = (-(betatgl : ℂ)) • C1L X ∧
      C2L (lind 0 (duasLeituras betatgl) X) = (-(2 * betatgl : ℂ)) • C2L X := by
  have htr : trace (lind 0 (duasLeituras betatgl) X) = 0 := by
    rw [lind_das_duas betatgl hb]
    simp only [Matrix.trace_add, Matrix.trace_smul, Matrix.trace_sub, traco_leituraPz,
      traco_leituraPx, sub_self, smul_zero, add_zero]
  refine ⟨?_, ?_, ?_⟩
  · rw [mediaL_apply, htr, zero_smul]
  · rw [C1L_apply, htr, zero_smul, smul_zero, lind_das_duas betatgl hb, C1L_apply]
    simp only [leituraDe_add, leituraDe_sub, leituraDe_smul, idemPz, idemPx, leituraPz_leituraPx,
      leituraPx_leituraPz]
    module
  · rw [C2L_apply, htr, zero_smul, lind_das_duas betatgl hb, C2L_apply]
    simp only [leituraDe_add, leituraDe_sub, leituraDe_smul, idemPz, idemPx, leituraPz_leituraPx,
      leituraPx_leituraPz, sub_self, smul_zero, add_zero]
    module

/-! ## 4. O fluxo das duas leituras -/

/-- `fluxo t ρ = T ρ + e^{−betatgl·t}·C₁ ρ + e^{−2·betatgl·t}·C₂ ρ`. -/
noncomputable def fluxo (betatgl t : ℝ) (ρ : M2) : M2 :=
  mediaL ρ + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • C1L ρ
    + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) • C2L ρ

theorem fluxo_no_zero (betatgl : ℝ) (ρ : M2) : fluxo betatgl 0 ρ = ρ := by
  simp only [fluxo, mul_zero, neg_zero, Real.exp_zero, Complex.ofReal_one, one_smul]
  exact (a_decomposicao ρ).symm

theorem fluxo_apply (betatgl t : ℝ) (ρ : M2) (p q : Bool) :
    fluxo betatgl t ρ p q = mediaL ρ p q + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) * C1L ρ p q
      + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) * C2L ρ p q := by
  simp only [fluxo, Matrix.add_apply, Matrix.smul_apply, smul_eq_mul]

theorem derivada_da_exponencial (c t : ℝ) :
    HasDerivAt (fun s : ℝ => ((Real.exp (-(c * s)) : ℝ) : ℂ))
      (((Real.exp (-(c * t)) * -c : ℝ)) : ℂ) t := by
  have h0 : HasDerivAt (fun s : ℝ => -(c * s)) (-c) t := by
    have h := ((hasDerivAt_id t).const_mul c).neg
    rw [mul_one] at h
    exact h
  exact (h0.exp).ofReal_comp

/-- ★★ O fluxo das duas leituras começa em `ρ` e tem derivada `lind (fluxo t ρ)` em todo tempo. -/
theorem o_fluxo_das_duas_leituras (betatgl : ℝ) (hb : 0 ≤ betatgl) (ρ : M2) :
    fluxo betatgl 0 ρ = ρ ∧
      ∀ (t : ℝ) (p q : Bool), HasDerivAt (fun s => fluxo betatgl s ρ p q)
        (lind 0 (duasLeituras betatgl) (fluxo betatgl t ρ) p q) t := by
  refine ⟨fluxo_no_zero betatgl ρ, fun t p q => ?_⟩
  obtain ⟨hT, h1, h2⟩ := os_modos_e_as_taxas betatgl hb ρ
  have hval : lind 0 (duasLeituras betatgl) (fluxo betatgl t ρ)
      = ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • ((-(betatgl : ℂ)) • C1L ρ)
        + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) • ((-(2 * betatgl : ℂ)) • C2L ρ) := by
    rw [← lindL_apply, fluxo, map_add, map_add, map_smul, map_smul]
    simp only [lindL_apply]
    rw [hT, h1, h2, zero_add]
  have e : (fun s => fluxo betatgl s ρ p q) = fun s => mediaL ρ p q
      + ((Real.exp (-(betatgl * s)) : ℝ) : ℂ) * C1L ρ p q
      + ((Real.exp (-(2 * betatgl * s)) : ℝ) : ℂ) * C2L ρ p q := by
    funext s
    exact fluxo_apply betatgl s ρ p q
  have h := (((derivada_da_exponencial betatgl t).mul_const (C1L ρ p q)).const_add
    (mediaL ρ p q)).add ((derivada_da_exponencial (2 * betatgl) t).mul_const (C2L ρ p q))
  rw [e, hval]
  refine h.congr_deriv ?_
  simp only [Matrix.add_apply, Matrix.smul_apply, smul_eq_mul, Complex.ofReal_mul,
    Complex.ofReal_neg, Complex.ofReal_ofNat]
  ring

/-- O fluxo é o transporte de uma leitura seguido do transporte da outra (o do kernel). -/
theorem o_fluxo_e_o_transporte_de_uma_leitura_e_da_outra (betatgl : ℝ) (hb : 0 ≤ betatgl)
    (t : ℝ) (ρ : M2) :
    fluxo betatgl t ρ = transporte Pz betatgl t (transporte Px betatgl t ρ) := by
  have hq : (0 - Real.sqrt (2 * betatgl)) ^ 2 / 2 = betatgl := by
    rw [zero_sub, neg_sq, Real.sq_sqrt (by linarith)]
    ring
  have hE : ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ)
      = ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) * ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) := by
    rw [← Complex.ofReal_mul, ← Real.exp_add]
    congr 2
    ring
  have hT : ∀ X : M2, transporte Pz betatgl t X
      = leituraDe Pz X + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • (X - leituraDe Pz X) := by
    intro X
    simp only [transporte, fluxoDe, hq, mul_comm t betatgl]
  have hX : ∀ X : M2, transporte Px betatgl t X
      = leituraDe Px X + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • (X - leituraDe Px X) := by
    intro X
    simp only [transporte, fluxoDe, hq, mul_comm t betatgl]
  rw [hT, hX, fluxo, mediaL_apply, C1L_apply, C2L_apply, hE]
  simp only [leituraDe_add, leituraDe_sub, leituraDe_smul, leituraPz_leituraPx]
  module

/-! ## 5. Toda solução é o fluxo, e o Um Absoluto atrai -/

/-- A entrada da imagem por um mapa linear, pela base das matrizes elementares. -/
theorem entrada_da_imagem (F : M2 →ₗ[ℂ] M2) (X : M2) (p q : Bool) :
    F X p q = ∑ i, ∑ j, X i j * F (Matrix.single i j 1) p q := by
  conv_lhs => rw [Matrix.matrix_eq_sum_single X]
  simp only [map_sum, Matrix.sum_apply]
  refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
  rw [show Matrix.single i j (X i j) = X i j • Matrix.single i j (1 : ℂ) by
    rw [Matrix.smul_single, smul_eq_mul, mul_one], map_smul, Matrix.smul_apply, smul_eq_mul]

/-- A derivada passa pelos mapas lineares, entrada a entrada. -/
theorem derivada_da_imagem (F : M2 →ₗ[ℂ] M2) (σ : ℝ → M2) (D : M2) (t : ℝ)
    (h : ∀ p q, HasDerivAt (fun s => σ s p q) (D p q) t) (p q : Bool) :
    HasDerivAt (fun s => F (σ s) p q) (F D p q) t := by
  have e : (fun s => F (σ s) p q) = fun s => ∑ i, ∑ j, σ s i j * F (Matrix.single i j 1) p q := by
    funext s
    exact entrada_da_imagem F (σ s) p q
  rw [e, entrada_da_imagem F D p q]
  refine HasDerivAt.fun_sum (fun i _ => HasDerivAt.fun_sum (fun j _ => ?_))
  exact (h i j).mul_const _

/-- Uma função com `f' = λ·f` em `[0, ∞)` é `e^{λ t}·f 0` ali. -/
theorem a_equacao_escalar (lam : ℝ) (f : ℝ → ℂ)
    (hf : ∀ s, 0 ≤ s → HasDerivAt f ((lam : ℂ) * f s) s) (t : ℝ) (ht : 0 ≤ t) :
    f t = ((Real.exp (lam * t) : ℝ) : ℂ) * f 0 := by
  have hgd : ∀ s, 0 ≤ s →
      HasDerivAt (fun r => ((Real.exp (-(lam * r)) : ℝ) : ℂ) * f r) 0 s := by
    intro s hs
    refine ((derivada_da_exponencial lam s).mul (hf s hs)).congr_deriv ?_
    simp only [Complex.ofReal_mul, Complex.ofReal_neg]
    ring
  have hcont : ContinuousOn (fun r => ((Real.exp (-(lam * r)) : ℝ) : ℂ) * f r) (Set.Icc 0 t) :=
    fun s hs => (hgd s hs.1).continuousAt.continuousWithinAt
  have hderiv : ∀ x ∈ Set.Ico (0 : ℝ) t,
      HasDerivWithinAt (fun r => ((Real.exp (-(lam * r)) : ℝ) : ℂ) * f r) 0 (Set.Ici x) x :=
    fun x hx => (hgd x hx.1).hasDerivWithinAt
  have hc := constant_of_has_deriv_right_zero hcont hderiv t ⟨ht, le_refl t⟩
  simp only [mul_zero, neg_zero, Real.exp_zero, Complex.ofReal_one, one_mul] at hc
  have hexp : ((Real.exp (lam * t) : ℝ) : ℂ) * ((Real.exp (-(lam * t)) : ℝ) : ℂ) = 1 := by
    rw [← Complex.ofReal_mul, ← Real.exp_add, add_neg_cancel, Real.exp_zero, Complex.ofReal_one]
  calc f t = (((Real.exp (lam * t) : ℝ) : ℂ) * ((Real.exp (-(lam * t)) : ℝ) : ℂ)) * f t := by
        rw [hexp, one_mul]
    _ = ((Real.exp (lam * t) : ℝ) : ℂ) * (((Real.exp (-(lam * t)) : ℝ) : ℂ) * f t) := by ring
    _ = ((Real.exp (lam * t) : ℝ) : ℂ) * f 0 := by rw [hc]

/-- ★★★ Toda solução é o fluxo: `σ' = lind σ` em `[0, ∞)` dá `σ t = fluxo t (σ 0)` ali. -/
theorem toda_solucao_e_o_fluxo (betatgl : ℝ) (hb : 0 ≤ betatgl) (σ : ℝ → M2)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lind 0 (duasLeituras betatgl) (σ s) p q) s)
    (t : ℝ) (ht : 0 ≤ t) : σ t = fluxo betatgl t (σ 0) := by
  have hM : ∀ p q, mediaL (σ t) p q = mediaL (σ 0) p q := by
    intro p q
    have h := a_equacao_escalar 0 (fun s => mediaL (σ s) p q) (fun s hs => by
      have hd := derivada_da_imagem mediaL σ _ s (hσ s hs) p q
      rw [(as_partes_do_gerador betatgl hb (σ s)).1] at hd
      simpa using hd) t ht
    simpa using h
  have h1 : ∀ p q, C1L (σ t) p q = ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) * C1L (σ 0) p q := by
    intro p q
    have h := a_equacao_escalar (-betatgl) (fun s => C1L (σ s) p q) (fun s hs => by
      have hd := derivada_da_imagem C1L σ _ s (hσ s hs) p q
      rw [(as_partes_do_gerador betatgl hb (σ s)).2.1, Matrix.smul_apply, smul_eq_mul] at hd
      refine hd.congr_deriv ?_
      simp only [Complex.ofReal_neg]) t ht
    rw [neg_mul] at h
    exact h
  have h2 : ∀ p q, C2L (σ t) p q = ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) * C2L (σ 0) p q := by
    intro p q
    have h := a_equacao_escalar (-(2 * betatgl)) (fun s => C2L (σ s) p q) (fun s hs => by
      have hd := derivada_da_imagem C2L σ _ s (hσ s hs) p q
      rw [(as_partes_do_gerador betatgl hb (σ s)).2.2, Matrix.smul_apply, smul_eq_mul] at hd
      refine hd.congr_deriv ?_
      simp only [Complex.ofReal_neg, Complex.ofReal_mul, Complex.ofReal_ofNat]) t ht
    rw [neg_mul] at h
    exact h
  ext p q
  rw [fluxo_apply, ← hM p q, ← h1 p q, ← h2 p q]
  conv_lhs => rw [a_decomposicao (σ t)]
  simp only [Matrix.add_apply]

/-- O fluxo tende à média do traço, entrada a entrada. -/
theorem o_fluxo_converge (betatgl : ℝ) (hb : 0 < betatgl) (ρ : M2) (p q : Bool) :
    Tendsto (fun t => fluxo betatgl t ρ p q) atTop (𝓝 (mediaL ρ p q)) := by
  have e1 : Tendsto (fun t : ℝ => Real.exp (-(betatgl * t))) atTop (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop hb)
  have h2b : 0 < 2 * betatgl := by linarith
  have e2 : Tendsto (fun t : ℝ => Real.exp (-(2 * betatgl * t))) atTop (𝓝 0) :=
    Real.tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop h2b)
  have c1 := (Complex.continuous_ofReal.tendsto 0).comp e1
  have c2 := (Complex.continuous_ofReal.tendsto 0).comp e2
  have h := ((c1.mul_const (C1L ρ p q)).const_add (mediaL ρ p q)).add (c2.mul_const (C2L ρ p q))
  simp only [Complex.ofReal_zero, zero_mul, add_zero] at h
  refine Tendsto.congr (fun t => ?_) h
  exact (fluxo_apply betatgl t ρ p q).symm

/-- ★★★ O UM ABSOLUTO ATRAI: com `betatgl > 0`, toda solução tende a `tr σ(0)·½·1`. -/
theorem o_um_absoluto_atrai (betatgl : ℝ) (hb : 0 < betatgl) (σ : ℝ → M2)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lind 0 (duasLeituras betatgl) (σ s) p q) s) (p q : Bool) :
    Tendsto (fun t => σ t p q) atTop (𝓝 ((trace (σ 0) • umAbsoluto) p q)) := by
  have hf : Tendsto (fun t => fluxo betatgl t (σ 0) p q) atTop
      (𝓝 ((trace (σ 0) • umAbsoluto) p q)) := o_fluxo_converge betatgl hb (σ 0) p q
  refine hf.congr' ?_
  filter_upwards [Filter.eventually_ge_atTop 0] with t ht
  rw [toda_solucao_e_o_fluxo betatgl hb.le σ hσ t ht]

/-- ★★★ Com traço um, toda solução tende ao Um Absoluto `½·1`. -/
theorem o_um_absoluto_atrai_o_estado (betatgl : ℝ) (hb : 0 < betatgl) (σ : ℝ → M2)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lind 0 (duasLeituras betatgl) (σ s) p q) s)
    (h1 : trace (σ 0) = 1) (p q : Bool) :
    Tendsto (fun t => σ t p q) atTop (𝓝 (umAbsoluto p q)) := by
  have h := o_um_absoluto_atrai betatgl hb σ hσ p q
  rwa [h1, one_smul] at h

/-- ★★ A taxa da convergência: o que falta é `e^{−betatgl·t}·C₁ σ(0) + e^{−2·betatgl·t}·C₂ σ(0)`. -/
theorem a_taxa_da_convergencia (betatgl : ℝ) (hb : 0 ≤ betatgl) (σ : ℝ → M2)
    (hσ : ∀ s, 0 ≤ s → ∀ p q,
      HasDerivAt (fun r => σ r p q) (lind 0 (duasLeituras betatgl) (σ s) p q) s)
    (t : ℝ) (ht : 0 ≤ t) :
    σ t - trace (σ 0) • umAbsoluto = ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • C1L (σ 0)
      + ((Real.exp (-(2 * betatgl * t)) : ℝ) : ℂ) • C2L (σ 0) := by
  rw [toda_solucao_e_o_fluxo betatgl hb σ hσ t ht, fluxo, mediaL_apply]
  abel

/-- ★★ A taxa é exatamente `betatgl`: no estado do bit, `fluxo t Pz = ½·1 + e^{−betatgl·t}·(Pz − ½·1)`. -/
theorem a_taxa_e_exatamente_betatgl (betatgl t : ℝ) :
    fluxo betatgl t Pz = umAbsoluto + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • (Pz - umAbsoluto) := by
  have htr : trace Pz = 1 := by simp [Pz, Matrix.trace]
  have hz : leituraDe Pz Pz = Pz := by
    rw [leituraPz_eq]
    ext i j
    cases i <;> cases j <;> simp [Pz]
  have hx : leituraDe Px Pz = umAbsoluto := by
    rw [leituraPx_eq]
    ext i j
    cases i <;> cases j <;> simp [Pz, umAbsoluto]
  rw [fluxo, mediaL_apply, C1L_apply, C2L_apply, htr, hz, hx, one_smul]
  module

end TGLExt.AConvergenciaAoUmAbsoluto
