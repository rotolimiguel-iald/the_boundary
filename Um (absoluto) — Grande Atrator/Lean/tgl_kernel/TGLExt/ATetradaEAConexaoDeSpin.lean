import TGLExt.GeneralMetricEinstein

set_option autoImplicit false

/-!
# A tétrada e a conexão de spin   [TGLExt — v421]

O lado geométrico, só com definições do kernel (`tensorFieldJet`, `coordinateCurvature`, `frameMetricField`,
`frameLeviCivita`): uma tétrada `E = (e^a_μ)` com inversa `D` e uma conexão `ω_μ{}^a{}_b` em índices de moldura.

* `torcao E ω x u w`: a torção de Cartan `T = dE + ω∧E`; `curvatura ω x u w`: a curvatura `R = dω + ω∧ω`. Nos eixos,
  `curvatura_base` é a `coordinateCurvature` do kernel.
* ★★ `a_torcao_e_a_antissimetria`: `T` é a parte antissimétrica de `Γ = D(∂E + ωE)`.
* ★★★ `a_curvatura_afim`: `Riem(Γ) = D·R(ω)·E`.
* ★★★ `torcao_nula_sse_levi_civita`: entre as conexões de Lorentz, `T = 0` se e só se `Γ` é a de Levi-Civita de
  `g = Eᵀ η E`.
* ★★★ `a_conexao_de_spin_da_tetrada`: ela existe, é suave, é de Lorentz, tem `T = 0`, e a sua curvatura é o Riemann da
  métrica.

Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.ATetradaEAConexaoDeSpin

open Matrix Filter Topology ChatgptAudit

noncomputable section

/-! ## 1. Derivadas ao longo de uma direção -/

/-- [DEF] `∂_u A = Σ_μ u^μ ∂_μ A`. -/
def aoLongo (A : TensorField4) (x u : Coordinate4) : Tensor4 := ∑ μ, u μ • tensorFieldJet A x μ

/-- [DEF] `ω_u(y) = Σ_μ u^μ ω_μ(y)`. -/
def conexaoEm (ω : ConnectionField4) (u : Coordinate4) : TensorField4 := fun y => ∑ μ, u μ • ω y μ

/-- [DEF] A TORÇÃO DE CARTAN `T(u,w) = (∂_u E + ω_u E)w − (∂_w E + ω_w E)u`, em componentes de moldura
(`T^a_{μν} = ∂_μ e^a_ν − ∂_ν e^a_μ + ω_μ{}^a{}_b e^b_ν − ω_ν{}^a{}_b e^b_μ`). -/
def torcao (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) : Coordinate4 :=
  (aoLongo E x u + conexaoEm ω u x * E x) *ᵥ w - (aoLongo E x w + conexaoEm ω w x * E x) *ᵥ u

/-- [DEF] A CURVATURA `R(u,w) = ∂_u ω_w − ∂_w ω_u + [ω_u, ω_w]`, matriz nos índices de moldura. -/
def curvatura (ω : ConnectionField4) (x u w : Coordinate4) : Tensor4 :=
  aoLongo (conexaoEm ω w) x u - aoLongo (conexaoEm ω u) x w +
    conexaoEm ω u x * conexaoEm ω w x - conexaoEm ω w x * conexaoEm ω u x

theorem aoLongo_base (A : TensorField4) (x : Coordinate4) (i : Fin 4) :
    aoLongo A x (Pi.single i 1) = tensorFieldJet A x i := by
  unfold aoLongo
  simp [Pi.single_apply]

theorem conexaoEm_base (ω : ConnectionField4) (i : Fin 4) :
    conexaoEm ω (Pi.single i 1) = fun y => ω y i := by
  funext y
  unfold conexaoEm
  simp [Pi.single_apply]

theorem torcao_base (E : TensorField4) (ω : ConnectionField4) (x : Coordinate4) (i j : Fin 4) :
    torcao E ω x (Pi.single i 1) (Pi.single j 1) = fun a =>
      (tensorFieldJet E x i + ω x i * E x) a j - (tensorFieldJet E x j + ω x j * E x) a i := by
  funext a
  unfold torcao
  rw [aoLongo_base, aoLongo_base, conexaoEm_base, conexaoEm_base]
  simp only [mulVec_single_one, Pi.sub_apply, Matrix.col_apply]

/-- ★ Nas direções coordenadas, `curvatura` é a `coordinateCurvature` do kernel. -/
theorem curvatura_base (ω : ConnectionField4) (x : Coordinate4) (i j : Fin 4) :
    curvatura ω x (Pi.single i 1) (Pi.single j 1) = coordinateCurvature ω x i j := by
  unfold curvatura coordinateCurvature connectionCurvatureJet connectionFirstJet
  rw [conexaoEm_base, conexaoEm_base, aoLongo_base, aoLongo_base]

/-- A torção é linear nas duas direções: basta a base. -/
theorem torcao_expandida (E : TensorField4) (ω : ConnectionField4) (x u w : Coordinate4) :
    torcao E ω x u w = ∑ i, ∑ j, (u i * w j) • torcao E ω x (Pi.single i 1) (Pi.single j 1) := by
  have h1 : ∀ u w : Coordinate4, (aoLongo E x u + conexaoEm ω u x * E x) *ᵥ w =
      ∑ i, ∑ j, (u i * w j) • fun a => (tensorFieldJet E x i + ω x i * E x) a j := by
    intro u w
    funext a
    simp only [aoLongo, conexaoEm, Finset.sum_mul, Matrix.smul_mul, ← Finset.sum_add_distrib, ← smul_add,
      Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Matrix.mulVec, dotProduct, Matrix.sum_apply, Matrix.smul_apply]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  simp only [torcao_base]
  unfold torcao
  rw [h1 u w, h1 w u]
  funext a
  simp only [Pi.sub_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul]
  rw [Finset.sum_comm (f := fun i j => w i * u j * _), ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun j _ => by ring

theorem torcao_nula_sse_base (E : TensorField4) (ω : ConnectionField4) (x : Coordinate4) :
    (∀ u w, torcao E ω x u w = 0) ↔
      ∀ i j a, (tensorFieldJet E x i + ω x i * E x) a j = (tensorFieldJet E x j + ω x j * E x) a i := by
  constructor
  · intro h i j a
    have := congrFun (h (Pi.single i 1) (Pi.single j 1)) a
    rw [torcao_base] at this
    exact sub_eq_zero.mp this
  · intro h u w
    rw [torcao_expandida]
    refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => ?_
    have : torcao E ω x (Pi.single i 1) (Pi.single j 1) = 0 := by
      rw [torcao_base]; funext a; exact sub_eq_zero.mpr (h i j a)
    rw [this, smul_zero]

/-! ## 2. A conexão afim da tétrada -/

/-- [DEF] A conexão afim `Γ_μ = E⁻¹(∂_μ E + ω_μ E)` da tétrada `E` (inversa `D`) e da conexão de spin `ω`. -/
def conexaoAfim (E D : TensorField4) (ω : ConnectionField4) : ConnectionField4 :=
  fun x i => D x * (tensorFieldJet E x i + ω x i * E x)

/-- ★★ A torção de Cartan é a parte antissimétrica de `Γ`, lida na moldura. -/
theorem a_torcao_e_a_antissimetria (E D : TensorField4) (ω : ConnectionField4) (x : Coordinate4)
    (hED : E x * D x = 1) (i j : Fin 4) :
    torcao E ω x (Pi.single i 1) (Pi.single j 1) =
      E x *ᵥ fun l => conexaoAfim E D ω x i l j - conexaoAfim E D ω x j l i := by
  have h : ∀ i, E x * conexaoAfim E D ω x i = tensorFieldJet E x i + ω x i * E x := by
    intro i; unfold conexaoAfim; rw [← Matrix.mul_assoc, hED, Matrix.one_mul]
  rw [torcao_base]
  funext a
  rw [← h i, ← h j]
  simp only [Matrix.mul_apply, Matrix.mulVec, dotProduct, mul_sub, Finset.sum_sub_distrib]

theorem suave_conexaoAfim (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4) (ω : ConnectionField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hω : SmoothConnectionOn U ω) :
    SmoothConnectionOn U (conexaoAfim E D ω) := fun i =>
  SmoothMatrixOn.mul U _ _ hD (SmoothMatrixOn.add U _ _ (tensorFieldJet_smooth U hU E hE i)
    (SmoothMatrixOn.mul U _ _ (hω i) hE))

theorem derivada_da_inversa (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (x : Coordinate4) (hx : x ∈ U) (i : Fin 4) :
    tensorFieldJet D x i = -(D x * tensorFieldJet E x i * D x) := by
  have h1 : tensorFieldJet (fun y => D y * E y) x i = 0 := by
    have : tensorFieldJet (fun y => D y * E y) x = tensorFieldJet (fun _ => (1 : Tensor4)) x :=
      tensorFieldJet_congr_on U hU _ _ (fun y hy => hDE y hy) x hx
    rw [this]
    ext a b
    simp [tensorFieldJet, coordinatePartial]
  rw [tensorFieldJet_mul D E x (smooth_matrix_differentiableAt U hU D hD x hx)
    (smooth_matrix_differentiableAt U hU E hE x hx)] at h1
  have h2 : tensorFieldJet D x i * E x = -(D x * tensorFieldJet E x i) := eq_neg_of_add_eq_zero_left h1
  calc tensorFieldJet D x i = tensorFieldJet D x i * (E x * D x) := by rw [hED x hx, Matrix.mul_one]
    _ = _ := by rw [← Matrix.mul_assoc, h2, Matrix.neg_mul]

/-- ★★★ A CURVATURA DA CONEXÃO AFIM É A DA CONEXÃO DE SPIN: `Riem(Γ)_{ij} = E⁻¹ R(ω)_{ij} E`. -/
theorem a_curvatura_afim (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4) (ω : ConnectionField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hω : SmoothConnectionOn U ω)
    (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (x : Coordinate4) (hx : x ∈ U)
    (i j : Fin 4) :
    coordinateCurvature (conexaoAfim E D ω) x i j = D x * coordinateCurvature ω x i j * E x := by
  have df := fun (A : TensorField4) (hA : SmoothMatrixOn U A) => smooth_matrix_differentiableAt U hU A hA x hx
  have key : ∀ i j, connectionFirstJet (conexaoAfim E D ω) x i j +
      conexaoAfim E D ω x i * conexaoAfim E D ω x j =
      D x * (tensorFieldJet (fun y => tensorFieldJet E y j) x i + connectionFirstJet ω x i j * E x +
        ω x j * tensorFieldJet E x i + ω x i * tensorFieldJet E x j + ω x i * ω x j * E x) := by
    intro i j
    have sJ := tensorFieldJet_smooth U hU E hE j
    have sP := SmoothMatrixOn.mul U _ _ (hω j) hE
    have e : connectionFirstJet (conexaoAfim E D ω) x i j =
        tensorFieldJet D x i * (tensorFieldJet E x j + ω x j * E x) +
        D x * (tensorFieldJet (fun y => tensorFieldJet E y j) x i +
          (connectionFirstJet ω x i j * E x + ω x j * tensorFieldJet E x i)) := by
      unfold connectionFirstJet conexaoAfim
      rw [tensorFieldJet_mul D (fun y => tensorFieldJet E y j + ω y j * E y) x (df D hD)
        (df _ (SmoothMatrixOn.add U _ _ sJ sP)) i]
      rw [congrFun (tensorFieldJet_add (fun y => tensorFieldJet E y j) (fun y => ω y j * E y) x (df _ sJ) (df _ sP)) i]
      rw [Pi.add_apply, tensorFieldJet_mul (fun y => ω y j) E x (df _ (hω j)) (df E hE) i]
    rw [e, derivada_da_inversa U hU E D hE hD hED hDE x hx i]
    have c : conexaoAfim E D ω x i * conexaoAfim E D ω x j =
        D x * tensorFieldJet E x i * D x * (tensorFieldJet E x j + ω x j * E x) +
        D x * ω x i * (E x * D x) * (tensorFieldJet E x j + ω x j * E x) := by
      unfold conexaoAfim; noncomm_ring
    rw [c, hED x hx]
    noncomm_ring
  have h1 : coordinateCurvature (conexaoAfim E D ω) x i j =
      (connectionFirstJet (conexaoAfim E D ω) x i j + conexaoAfim E D ω x i * conexaoAfim E D ω x j) -
      (connectionFirstJet (conexaoAfim E D ω) x j i + conexaoAfim E D ω x j * conexaoAfim E D ω x i) := by
    unfold coordinateCurvature connectionCurvatureJet; abel
  rw [h1, key, key, tensorFieldJet_commute U hU E hE x hx i j]
  unfold coordinateCurvature connectionCurvatureJet
  noncomm_ring

/-! ## 3. Compatibilidade com a métrica e a conexão de Levi-Civita -/

/-- [DEF] `ω` é de Lorentz: `ω_μᵀ η + η ω_μ = 0`. -/
def DeLorentz (U : Set Coordinate4) (ω : ConnectionField4) : Prop :=
  ∀ x ∈ U, ∀ i, (ω x i)ᵀ * eta4 + eta4 * ω x i = 0

/-- A derivada da métrica da tétrada: `∂_i(Eᵀ η E) = (∂_i E)ᵀ η E + Eᵀ η ∂_i E`. -/
theorem derivada_da_metrica (U : Set Coordinate4) (hU : IsOpen U) (E : TensorField4)
    (hE : SmoothMatrixOn U E) (x : Coordinate4) (hx : x ∈ U) (i : Fin 4) :
    tensorFieldJet (frameMetricField E) x i =
      (tensorFieldJet E x i)ᵀ * eta4 * E x + (E x)ᵀ * eta4 * tensorFieldJet E x i := by
  have dE := smooth_matrix_differentiableAt U hU E hE x hx
  have dC : ∀ a b, DifferentiableAt ℝ (fun _ : Coordinate4 => eta4 a b) x := fun a b => differentiableAt_const _
  have c0 : tensorFieldJet (fun _ : Coordinate4 => eta4) x i = 0 := by
    ext a b; simp [tensorFieldJet, coordinatePartial]
  have dT : ∀ a b, DifferentiableAt ℝ (fun y => (E y)ᵀ a b) x := fun a b => dE b a
  have dTe : ∀ a b, DifferentiableAt ℝ (fun y => ((E y)ᵀ * eta4) a b) x := by
    intro a b
    simp only [Matrix.mul_apply]
    exact DifferentiableAt.fun_sum fun k _ => (dT a k).mul (dC k b)
  change tensorFieldJet (fun y => ((E y)ᵀ * eta4) * E y) x i = _
  rw [tensorFieldJet_mul (fun y => (E y)ᵀ * eta4) E x dTe dE i,
    tensorFieldJet_mul (fun y => (E y)ᵀ) (fun _ => eta4) x dT dC i, c0, tensorFieldJet_transpose,
    Matrix.mul_zero, add_zero]

/-- ★★ Com `ω` de Lorentz, `Γ` preserva a métrica `g = Eᵀ η E`. -/
theorem a_conexao_afim_guarda_a_metrica (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1) (hL : DeLorentz U ω) :
    MetricCompatibleOn U (frameMetricField E) (conexaoAfim E D ω) := by
  intro x hx i
  have hg := derivada_da_metrica U hU E hE x hx i
  have hG : E x * conexaoAfim E D ω x i = tensorFieldJet E x i + ω x i * E x := by
    unfold conexaoAfim; rw [← Matrix.mul_assoc, hED x hx, Matrix.one_mul]
  have hGt : (conexaoAfim E D ω x i)ᵀ * (E x)ᵀ = (tensorFieldJet E x i)ᵀ + (E x)ᵀ * (ω x i)ᵀ := by
    rw [← Matrix.transpose_mul, hG, Matrix.transpose_add, Matrix.transpose_mul]
  have e1 : (conexaoAfim E D ω x i)ᵀ * frameMetricField E x =
      ((tensorFieldJet E x i)ᵀ + (E x)ᵀ * (ω x i)ᵀ) * eta4 * E x := by
    unfold frameMetricField; rw [← hGt]; noncomm_ring
  have e2 : frameMetricField E x * conexaoAfim E D ω x i =
      (E x)ᵀ * eta4 * (tensorFieldJet E x i + ω x i * E x) := by
    unfold frameMetricField; rw [← hG]; noncomm_ring
  unfold covariantTensorJet
  rw [hg, e1, e2]
  have z : (E x)ᵀ * ((ω x i)ᵀ * eta4 + eta4 * ω x i) * E x = 0 := by
    rw [hL x hx i, Matrix.mul_zero, Matrix.zero_mul]
  calc _ = -((E x)ᵀ * ((ω x i)ᵀ * eta4 + eta4 * ω x i) * E x) := by noncomm_ring
    _ = 0 := by rw [z, neg_zero]

/-- ★★ UNICIDADE DE LEVI-CIVITA: uma conexão que guarda a métrica e não tem torção é a de Levi-Civita. -/
theorem levi_civita_e_unica (g gInv : Tensor4) (dg Γ : Fin 4 → Tensor4) (hs : gᵀ = g) (hl : gInv * g = 1)
    (hm : ∀ i, covariantTensorJet g dg Γ i = 0) (ht : ∀ i j l, Γ i l j = Γ j l i) :
    Γ = leviCivitaJet gInv dg := by
  have hL : ∀ i, g * Γ i = lowerChristoffelJet dg i := by
    intro i
    have sym : ∀ i a b, (g * Γ i) a b = (g * Γ b) a i := by
      intro i a b
      simp only [Matrix.mul_apply]
      exact Finset.sum_congr rfl fun l _ => by rw [ht]
    have cmp : ∀ i a b, dg i a b = (g * Γ i) b a + (g * Γ i) a b := by
      intro i a b
      have h := hm i
      unfold covariantTensorJet at h
      rw [sub_sub, sub_eq_zero] at h
      rw [h, Matrix.add_apply]
      congr 1
      have : (Γ i)ᵀ * g = (g * Γ i)ᵀ := by rw [Matrix.transpose_mul, hs]
      rw [this, Matrix.transpose_apply]
    ext a b
    unfold lowerChristoffelJet
    rw [cmp i a b, cmp b i a, cmp a i b, sym b i a, sym i b a, sym i a b]
    ring
  funext i
  unfold leviCivitaJet
  rw [← hL i, ← Matrix.mul_assoc, hl, Matrix.one_mul]

/-- ★★★ TORÇÃO NULA ⇔ LEVI-CIVITA: para `ω` de Lorentz, a torção de Cartan da tétrada é zero em `U` se e só se
`Γ` é a conexão de Levi-Civita da métrica `Eᵀ η E`. -/
theorem torcao_nula_sse_levi_civita (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (hL : DeLorentz U ω) :
    (∀ x ∈ U, ∀ u w, torcao E ω x u w = 0) ↔ ∀ x ∈ U, conexaoAfim E D ω x = frameLeviCivita E D x := by
  have hm := a_conexao_afim_guarda_a_metrica U hU E D ω hE hED hL
  constructor
  · intro h x hx
    refine levi_civita_e_unica (frameMetricField E x) (inverseFrameMetricField D x) _ _
      (frame_metric_symmetric E x) (inverse_frame_metric_left E D x (hED x hx) (hDE x hx)) (hm x hx) ?_
    intro i j l
    have hb := (torcao_nula_sse_base E ω x).mp (h x hx)
    unfold conexaoAfim
    simp only [Matrix.mul_apply (M := D x)]
    exact Finset.sum_congr rfl fun k _ => by rw [hb i j k]
  · intro h x hx u w
    rw [torcao_expandida]
    refine Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => ?_
    have z : (fun l => conexaoAfim E D ω x i l j - conexaoAfim E D ω x j l i) = 0 := by
      funext l
      rw [h x hx]
      exact sub_eq_zero.mpr (levi_civita_field_torsion_free U hU _ _ (fun y _ => frame_metric_symmetric E y) x hx i j l)
    rw [a_torcao_e_a_antissimetria E D ω x (hED x hx) i j, z, Matrix.mulVec_zero, smul_zero]

/-- [DEF] A CONEXÃO DE SPIN DA TÉTRADA: `ω_μ = (E Γ_μ − ∂_μ E) E⁻¹`, com `Γ` a de Levi-Civita. -/
def conexaoDeSpin (E D : TensorField4) : ConnectionField4 :=
  fun x i => (E x * frameLeviCivita E D x i - tensorFieldJet E x i) * D x

theorem conexaoAfim_de_spin (E D : TensorField4) (x : Coordinate4) (hDE : D x * E x = 1) :
    conexaoAfim E D (conexaoDeSpin E D) x = frameLeviCivita E D x := by
  funext i
  unfold conexaoAfim conexaoDeSpin
  rw [Matrix.mul_assoc _ (D x) (E x), hDE, Matrix.mul_one, add_sub_cancel, ← Matrix.mul_assoc, hDE, Matrix.one_mul]

theorem suave_conexaoDeSpin (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) : SmoothConnectionOn U (conexaoDeSpin E D) := fun i =>
  SmoothMatrixOn.mul U _ _ (SmoothMatrixOn.sub U _ _
    (SmoothMatrixOn.mul U _ _ hE (levi_civita_field_smooth U hU _ _ (frame_metric_smooth U E hE)
      (inverse_frame_metric_smooth U D hD) i)) (tensorFieldJet_smooth U hU E hE i)) hD

/-- ★★ A conexão de spin da tétrada é de Lorentz. -/
theorem a_conexao_de_spin_e_de_lorentz (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) :
    DeLorentz U (conexaoDeSpin E D) := by
  intro x hx i
  have hm := levi_civita_field_metric_compatible U hU (frameMetricField E) (inverseFrameMetricField D)
    (fun y _ => frame_metric_symmetric E y) (fun y hy => inverse_frame_metric_left E D y (hED y hy) (hDE y hy))
    (fun y hy => inverse_frame_metric_right E D y (hED y hy) (hDE y hy)) x hx i
  have hg := derivada_da_metrica U hU E hE x hx i
  change covariantTensorJet (frameMetricField E x) (tensorFieldJet (frameMetricField E) x)
    (frameLeviCivita E D x) i = 0 at hm
  unfold covariantTensorJet at hm
  rw [hg] at hm
  set Γ := frameLeviCivita E D x i
  set J := tensorFieldJet E x i
  have hS : conexaoDeSpin E D x i = (E x * Γ - J) * D x := rfl
  have ht : (D x)ᵀ * (E x)ᵀ = 1 := by rw [← Matrix.transpose_mul, hED x hx, Matrix.transpose_one]
  have k : (D x)ᵀ * (Jᵀ * eta4 * E x + (E x)ᵀ * eta4 * J - Γᵀ * frameMetricField E x -
      frameMetricField E x * Γ) * D x = 0 := by rw [hm, Matrix.mul_zero, Matrix.zero_mul]
  have k2 : (D x)ᵀ * (Jᵀ * eta4 * E x + (E x)ᵀ * eta4 * J - Γᵀ * frameMetricField E x -
      frameMetricField E x * Γ) * D x =
      (D x)ᵀ * Jᵀ * eta4 * (E x * D x) + ((D x)ᵀ * (E x)ᵀ) * eta4 * J * D x -
      (D x)ᵀ * Γᵀ * (E x)ᵀ * eta4 * (E x * D x) - ((D x)ᵀ * (E x)ᵀ) * eta4 * E x * Γ * D x := by
    unfold frameMetricField; noncomm_ring
  rw [k2, hED x hx, ht] at k
  rw [hS, Matrix.transpose_mul, Matrix.transpose_sub, Matrix.transpose_mul]
  calc _ = -((D x)ᵀ * Jᵀ * eta4 * 1 + 1 * eta4 * J * D x - (D x)ᵀ * Γᵀ * (E x)ᵀ * eta4 * 1 -
      1 * eta4 * E x * Γ * D x) := by noncomm_ring
    _ = 0 := by rw [k, neg_zero]

/-- ★★★ Para toda tétrada suave: a conexão de spin existe, é de Lorentz, não tem torção, e a curvatura dela lida
na tétrada é a de Riemann da métrica `Eᵀ η E`. -/
theorem a_conexao_de_spin_da_tetrada (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) :
    SmoothConnectionOn U (conexaoDeSpin E D) ∧ DeLorentz U (conexaoDeSpin E D) ∧
    (∀ x ∈ U, ∀ u w, torcao E (conexaoDeSpin E D) x u w = 0) ∧
    ∀ x ∈ U, ∀ i j, coordinateCurvature (conexaoDeSpin E D) x i j * E x =
      E x * coordinateCurvature (frameLeviCivita E D) x i j := by
  have hS := suave_conexaoDeSpin U hU E D hE hD
  have hL := a_conexao_de_spin_e_de_lorentz U hU E D hE hED hDE
  refine ⟨hS, hL, ?_, ?_⟩
  · exact (torcao_nula_sse_levi_civita U hU E D _ hE hED hDE hL).mpr
      fun x hx => conexaoAfim_de_spin E D x (hDE x hx)
  · intro x hx i j
    have h1 := a_curvatura_afim U hU E D _ hE hD hS hED hDE x hx i j
    have h2 : coordinateCurvature (conexaoAfim E D (conexaoDeSpin E D)) x i j =
        coordinateCurvature (frameLeviCivita E D) x i j := by
      have eq : Set.EqOn (conexaoAfim E D (conexaoDeSpin E D)) (frameLeviCivita E D) U :=
        fun y hy => conexaoAfim_de_spin E D y (hDE y hy)
      unfold coordinateCurvature connectionFirstJet
      have ej : ∀ k, tensorFieldJet (fun y => conexaoAfim E D (conexaoDeSpin E D) y k) x =
          tensorFieldJet (fun y => frameLeviCivita E D y k) x := fun k =>
        tensorFieldJet_congr_on U hU _ _ (fun y hy => congrFun (eq hy) k) x hx
      unfold connectionCurvatureJet
      simp only [ej, eq hx]
    rw [← h2, h1, Matrix.mul_assoc (D x), ← Matrix.mul_assoc (E x), hED x hx, Matrix.one_mul]

end

end TGLExt.ATetradaEAConexaoDeSpin
