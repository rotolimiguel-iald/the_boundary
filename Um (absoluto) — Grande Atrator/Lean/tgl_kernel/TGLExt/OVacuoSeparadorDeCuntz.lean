import TGLExt.OFatorDeCuntz

/-!
# O vácuo de Cuntz é separador; o comutante é cíclico; o calibre normaliza `M`

Pedido (27/12/2026, noite): tirar o III_½ da condicional. A primeira pedra é provar, sem
hipótese, que o vácuo `Ω` da representação GNS do estado KMS de Cuntz (`OGNSDeCuntz`) é
SEPARADOR para o fecho de von Neumann `M` (`OFatorDeCuntz` deixava isso em aberto).

## O que se prova

1. ★★★★ O VÁCUO É SEPARADOR (`o_vacuo_e_separador`): `X ∈ M` e `XΩ = 0` implicam `X = 0`.
   A prova usa só a relação KMS no fecho (`kms_em_M`): se `XΩ = 0`, então para todo monômio
   `a` também `(S_a)* X` mata `Ω`, e a relação KMS dá `⟨S_aΩ, X S_yΩ⟩ = 0` para todos `a, y`.
2. ★★★ O ESTADO É FIEL EM `M` (`o_estado_e_fiel`): `⟨Ω, X*X Ω⟩ = 0` com `X ∈ M` dá `X = 0`.
3. ★★★★ O VÁCUO É CÍCLICO PARA O COMUTANTE (`o_vacuo_e_ciclico_para_o_comutante`):
   o fecho de `M′Ω` é o espaço inteiro. A projeção sobre esse fecho comuta com `M′`, logo
   mora em `M″ = M`; `1 − P` mata `Ω`; pelo item 1, `P = 1`.
4. ★★★ O CALIBRE NORMALIZA `M` (`o_calibre_preserva_M`): `U_t X U_{−t} ∈ M` para todo `X ∈ M`
   e todo `t`. É o que torna `t ↦ U_{−t}·U_t` um grupo de automorfismos de `M` (o candidato a
   grupo modular, identificado em `OTomitaDeCuntz`).

Tudo sem `sorry` e sem axioma além do trio.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OVacuoSeparadorDeCuntz

open TGLExt.OTipoIIIDeCuntz TGLExt.OEstadoKMSDeCuntz TGLExt.OFechoDeVonNeumann
open TGLExt.OGNSDeCuntz TGLExt.OFatorDeCuntz
open scoped InnerProductSpace

/-! ## 1. O vácuo é separador -/

/-- Se `X ∈ M` mata o vácuo, a relação KMS zera `⟨Ω, X S_yΩ⟩`. -/
theorem kms_no_nucleo {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M) (h0 : X vacuo = 0) (y : Mono) :
    ⟪vacuo, X (vec y)⟫_ℂ = 0 := by
  have h := kms_em_M hX y
  unfold funcKMS at h
  rw [h0, inner_zero_right, mul_zero, sub_zero, opM_vacuo] at h
  exact (mul_eq_zero.mp h).resolve_left (pow_ne_zero _ two_ne_zero)

/-- ★★★★ O VÁCUO É SEPARADOR PARA `M`. -/
theorem o_vacuo_e_separador {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M) (h0 : X vacuo = 0) :
    X = 0 := by
  apply ext_vec
  intro m
  show X (vec m) = 0
  apply ext_vec_inner
  intro a
  rw [inner_zero_right]
  have hT : star (opM a) * X ∈ M := mul_mem (star_mem (opM_mem a)) hX
  have hT0 : (star (opM a) * X) vacuo = 0 := by
    show star (opM a) (X vacuo) = 0
    rw [h0, map_zero]
  have h := kms_no_nucleo hT hT0 m
  rw [← opM_vacuo a, ← ContinuousLinearMap.adjoint_inner_right,
    ← ContinuousLinearMap.star_eq_adjoint]
  exact h

/-- ★★★ O ESTADO KMS É FIEL EM `M`. -/
theorem o_estado_e_fiel {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M)
    (h : ⟪vacuo, (star X * X) vacuo⟫_ℂ = 0) : X = 0 := by
  apply o_vacuo_e_separador hX
  have e : ⟪vacuo, (star X * X) vacuo⟫_ℂ = ⟪X vacuo, X vacuo⟫_ℂ := by
    show ⟪vacuo, star X (X vacuo)⟫_ℂ = _
    rw [ContinuousLinearMap.star_eq_adjoint, ContinuousLinearMap.adjoint_inner_right]
  rw [e] at h
  exact inner_self_eq_zero.mp h

/-! ## 2. O vácuo é cíclico para o comutante -/

/-- ★★★★ O VÁCUO É CÍCLICO PARA `M′`: o fecho de `M′Ω` é o espaço inteiro. -/
theorem o_vacuo_e_ciclico_para_o_comutante :
    fechoOrbita M.commutant.toStarSubalgebra vacuo = ⊤ := by
  set A := M.commutant.toStarSubalgebra with hA
  set K := fechoOrbita A vacuo with hK
  have hP : K.starProjection ∈ Set.centralizer (A : Set (HGNS →L[ℂ] HGNS)) := by
    rw [Set.mem_centralizer_iff]
    intro a ha
    apply comuta_com_a_projecao K a (orbita_invariante A vacuo ha)
    rw [← ContinuousLinearMap.star_eq_adjoint]
    exact orbita_invariante A vacuo (star_mem ha)
  have hPM : K.starProjection ∈ M := by
    have e : (A : Set (HGNS →L[ℂ] HGNS)) = Set.centralizer (M : Set (HGNS →L[ℂ] HGNS)) :=
      VonNeumannAlgebra.coe_commutant M
    rw [e, M.centralizer_centralizer] at hP
    exact hP
  have hv : vacuo ∈ K :=
    Submodule.le_topologicalClosure _ (⟨1, one_mem A, by simp⟩ : vacuo ∈ orbita A vacuo)
  have h1 : (1 : HGNS →L[ℂ] HGNS) - K.starProjection = 0 := by
    apply o_vacuo_e_separador (sub_mem (one_mem M) hPM)
    show vacuo - K.starProjection vacuo = 0
    rw [Submodule.starProjection_eq_self_iff.mpr hv, sub_self]
  rw [eq_top_iff]
  intro u _
  have e : u = K.starProjection u := by
    have := congrArg (fun T : HGNS →L[ℂ] HGNS => T u) h1
    simp only [sub_apply, one_apply_eq_self, zero_apply] at this
    exact sub_eq_zero.mp this
  rw [e]
  exact K.starProjection_apply_mem u

/-! ## 3. O calibre normaliza `M` -/

/-- Os geradores. -/
abbrev geradores : Set (HGNS →L[ℂ] HGNS) := {S false, S true}

theorem mem_M_iff {x : HGNS →L[ℂ] HGNS} :
    x ∈ M ↔ ∀ y ∈ (comutante geradores : Set (HGNS →L[ℂ] HGNS)), y * x = x * y := by
  show x ∈ (fecho geradores : Set (HGNS →L[ℂ] HGNS)) ↔ _
  rw [coe_fecho, ← coe_comutante]
  exact Set.mem_centralizer_iff

theorem mem_comutante_iff {y : HGNS →L[ℂ] HGNS} :
    y ∈ (comutante geradores : Set (HGNS →L[ℂ] HGNS)) ↔
      ∀ b : Bool, S b * y = y * S b ∧ star (S b) * y = y * star (S b) := by
  rw [coe_comutante, Set.mem_centralizer_iff]
  constructor
  · intro h b
    refine ⟨h _ (Or.inl (by cases b <;> simp)), h _ (Or.inr ?_)⟩
    rw [Set.mem_star, star_star]
    cases b <;> simp
  · intro h g hg
    rcases hg with hg | hg
    · rcases hg with rfl | rfl
      · exact (h false).1
      · exact (h true).1
    · rw [Set.mem_star] at hg
      rcases hg with hg | hg
      · rw [← star_star g, hg]
        exact (h false).2
      · rw [← star_star g, hg]
        exact (h true).2

/-- Conjugar por um par inverso `V, W` que leva `g` num múltiplo de `g` preserva a comutação
    com `g`. -/
theorem comuta_conjugado {V W g z : HGNS →L[ℂ] HGNS} {c : ℂ} (hVW : V * W = 1)
    (hWV : W * V = 1) (hg : V * g * W = c • g) (hz : g * z = z * g) :
    g * (W * z * V) = (W * z * V) * g := by
  calc g * (W * z * V) = (W * V) * g * (W * V) * (W * z * V) := by
        rw [hWV, one_mul, mul_one]
    _ = W * (V * g * W) * (V * W) * z * V := by noncomm_ring
    _ = W * (c • g) * z * V := by rw [hVW, mul_one]
    _ = c • (W * (g * z) * V) := by
        rw [mul_smul_comm, smul_mul_assoc, smul_mul_assoc, mul_assoc W g z]
    _ = c • (W * (z * g) * V) := by rw [hz]
    _ = W * z * (c • g) * V := by
        rw [mul_smul_comm, smul_mul_assoc, mul_assoc W z g]
    _ = W * z * (V * g * W) * V := by rw [hg]
    _ = (W * z * V) * g * (W * V) := by noncomm_ring
    _ = (W * z * V) * g := by rw [hWV, mul_one]

theorem U_inv (t : ℝ) : U t * U (-t) = 1 := by rw [U_mul, add_neg_cancel, U_zero]

theorem U_inv' (t : ℝ) : U (-t) * U t = 1 := by rw [U_mul, neg_add_cancel, U_zero]

/-- `U_t S_b U_{−t} = 2^{it} S_b`. -/
theorem U_S_U (t : ℝ) (b : Bool) : U t * S b * U (-t) = cal t • S b := by
  rw [U_S, smul_mul_assoc, mul_assoc, U_inv, mul_one]

/-- `U_t S_b* U_{−t} = conj(2^{it}) S_b*`. -/
theorem U_Sstar_U (t : ℝ) (b : Bool) :
    U t * star (S b) * U (-t) = starRingEnd ℂ (cal t) • star (S b) := by
  have h := congrArg star (U_S_U t b)
  rw [star_mul, star_mul, U_unitario, neg_neg, U_unitario, star_smul, ← mul_assoc] at h
  rw [h]
  rfl

/-- O conjugado de um elemento do comutante dos geradores ainda está nele. -/
theorem conj_comutante (t : ℝ) {y : HGNS →L[ℂ] HGNS}
    (hy : y ∈ (comutante geradores : Set (HGNS →L[ℂ] HGNS))) :
    U (-t) * y * U t ∈ (comutante geradores : Set (HGNS →L[ℂ] HGNS)) := by
  rw [mem_comutante_iff] at hy ⊢
  intro b
  exact ⟨comuta_conjugado (U_inv t) (U_inv' t) (U_S_U t b) (hy b).1,
    comuta_conjugado (U_inv t) (U_inv' t) (U_Sstar_U t b) (hy b).2⟩

/-- ★★★ O CALIBRE NORMALIZA `M`: `U_t X U_{−t} ∈ M`. -/
theorem o_calibre_preserva_M (t : ℝ) {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M) :
    U t * X * U (-t) ∈ M := by
  rw [mem_M_iff] at hX ⊢
  intro y hy
  have hc := hX _ (conj_comutante t hy)
  calc y * (U t * X * U (-t)) = (U t * U (-t)) * y * (U t * X * U (-t)) := by
        rw [U_inv, one_mul]
    _ = U t * (U (-t) * y * U t) * X * U (-t) := by noncomm_ring
    _ = U t * X * (U (-t) * y * U t) * U (-t) := by
        rw [mul_assoc (U t) (U (-t) * y * U t) X, hc, ← mul_assoc]
    _ = (U t * X * U (-t)) * y * (U t * U (-t)) := by noncomm_ring
    _ = (U t * X * U (-t)) * y := by rw [U_inv, mul_one]

/-- ★★★★ O VÁCUO DE CUNTZ: separador para `M`, fiel, cíclico para `M′`; e o calibre
    normaliza `M`. -/
theorem o_vacuo_de_cuntz :
    (∀ X ∈ M, X vacuo = 0 → X = 0) ∧
    (∀ X ∈ M, ⟪vacuo, (star X * X) vacuo⟫_ℂ = 0 → X = 0) ∧
    fechoOrbita M.commutant.toStarSubalgebra vacuo = ⊤ ∧
    (∀ (t : ℝ), ∀ X ∈ M, U t * X * U (-t) ∈ M) :=
  ⟨fun _ hX h0 => o_vacuo_e_separador hX h0, fun _ hX h => o_estado_e_fiel hX h,
    o_vacuo_e_ciclico_para_o_comutante, fun t _ hX => o_calibre_preserva_M t hX⟩

end TGLExt.OVacuoSeparadorDeCuntz
