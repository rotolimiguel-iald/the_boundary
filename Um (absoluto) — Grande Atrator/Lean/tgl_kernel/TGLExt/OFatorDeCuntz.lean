import TGLExt.OGNSDeCuntz

/-!
# O fecho de von Neumann de Cuntz é um fator; o grupo de calibre e o espectro `{2ᵏ}`

Com o fecho construído (`OFechoDeVonNeumann`) e a representação GNS do estado
KMS de Cuntz (`OGNSDeCuntz`), aqui se prova que o fecho é um fator e se calcula o espectro do
grupo de calibre.

## O que se prova

1. A RELAÇÃO KMS PASSA AO FECHO (`kms_em_M`): para todo `X ∈ M` e todo monômio `y`,
   `2^{|ν|}⟨Ω, X S_μS_ν* Ω⟩ = 2^{|μ|}⟨Ω, S_μS_ν* X Ω⟩`. Vale na ⋆-álgebra por linearidade e passa
   ao fecho pelo teorema do bicomutante na forma fraca.
2. UNICIDADE KMS COM VALOR COMPLEXO (`kmsc_multiplo`): todo funcional KMS que zera em `0` é
   múltiplo do estado KMS. É o `o_estado_kms_e_unico` aplicado às partes real e imaginária.
3. ★★★★ `M` É UM FATOR (`o_fator`, `o_centro_e_trivial`): `M ∩ M′ = ℂ·1`. Se `z ∈ M ∩ M′`,
   então `o ↦ ⟨Ω, z·op(o) Ω⟩` é KMS, logo vale `⟨Ω, zΩ⟩·ω`, e pela ciclicidade `z = ⟨Ω, zΩ⟩·1`.
4. O GRUPO DE CALIBRE `U_t`, com `U_t (S_μ S_ν* Ω) = 2^{it(|μ|−|ν|)} S_μ S_ν* Ω`. É unitário e
   é grupo (`U_zero`, `U_mul`, `U_unitario`), fixa o vácuo (`U_vacuo`) e implementa o calibre:
   `U_t S_b = 2^{it} S_b U_t` (`U_S`). É isométrico porque `ω(x* y) ≠ 0` força o mesmo
   desnível `|μ| − |ν|` (`gram_lag`).
5. ★★★ O ESPECTRO PONTUAL DO CALIBRE É `{2ᵏ : k ∈ ℤ}` (`o_espectro_pontual`): existe
   `ξ ≠ 0` com `U_t ξ = x^{it} ξ` para todo `t` se e só se `x = 2ᵏ`.
6. ★★ O PERÍODO: `U_{2π/ln 2} = 1` (`o_periodo`).
7. ★★★ A RAZÃO DO ESPECTRO (`o_invariante_de_connes`): o único `0 < q < 1` cujas potências dão
   esse espectro é `q = 1/2`. O enunciado é sobre o calibre; a leitura como invariante de Connes
   é condicional (parede).

## Parede

- Tomita–Takesaki em dimensão infinita não está no Mathlib. Neste módulo não se identifica `U_t`
  com o grupo modular `Δ_Ω^{it}` nem se prova que `Ω` é separador para `M` (ω fiel em `M`): a
  separação está em `OVacuoSeparadorDeCuntz`, e a ação de `U_{−t}` nos autoespaços do operador
  modular, em `OTomitaDeCuntz`.
- O teorema de Connes `S(M) = Sp(Δ_ω)` (estado com centralizador fator) também não está.
- Portanto “`M` é do tipo III_½” fica CONDICIONAL: dado que `S(M) ∖ {0}` é o espectro pontual
  do calibre, `o_invariante_de_connes` dá `λ = 1/2`. O que está provado sem condição: `M` é
  fator, o calibre tem espectro pontual `{2ᵏ}` e `U_{2π/ln 2} = 1`.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OFatorDeCuntz

open TGLExt.OTipoIIIDeCuntz TGLExt.OEstadoKMSDeCuntz TGLExt.OFechoDeVonNeumann
open TGLExt.OGNSDeCuntz
open scoped InnerProductSpace ComplexOrder
open UniformSpace

/-! ## 1. A relação KMS passa ao fecho -/

theorem zero_de_eps {z : ℂ} (h : ∀ ε : ℝ, 0 < ε → ‖z‖ < ε) : z = 0 := by
  by_contra hz
  exact lt_irrefl _ (h ‖z‖ (norm_pos_iff.mpr hz))

/-- O defeito KMS de `T` no monômio `y`. -/
noncomputable def funcKMS (y : Mono) (T : HGNS →L[ℂ] HGNS) : ℂ :=
  (2 : ℂ) ^ y.2.length * ⟪vacuo, T (opM y vacuo)⟫_ℂ -
    (2 : ℂ) ^ y.1.length * ⟪ContinuousLinearMap.adjoint (opM y) vacuo, T vacuo⟫_ℂ

theorem funcKMS_opM (x y : Mono) : funcKMS y (opM x) = 0 := by
  have h := congrArg (fun r : ℝ => (r : ℂ)) (kms_nos_monomios x y)
  simp only [Complex.ofReal_mul, Complex.ofReal_pow, Complex.ofReal_ofNat] at h
  unfold funcKMS
  rw [ContinuousLinearMap.adjoint_inner_left, estado_do_produto, estado_do_produto, h, sub_self]

theorem funcKMS_zero (y : Mono) : funcKMS y 0 = 0 := by
  simp [funcKMS]

theorem funcKMS_add (y : Mono) (T T' : HGNS →L[ℂ] HGNS) :
    funcKMS y (T + T') = funcKMS y T + funcKMS y T' := by
  simp only [funcKMS, add_apply, inner_add_right]
  ring

theorem funcKMS_smul (y : Mono) (c : ℂ) (T : HGNS →L[ℂ] HGNS) :
    funcKMS y (c • T) = c * funcKMS y T := by
  simp only [funcKMS, smul_apply, inner_smul_right]
  ring

theorem funcKMS_alg (y : Mono) {T : HGNS →L[ℂ] HGNS} (hT : T ∈ algCuntz) : funcKMS y T = 0 := by
  have hT' : T ∈ Submodule.span ℂ (Set.range opM) := hT
  clear hT
  induction hT' using Submodule.span_induction with
  | mem x hx =>
    obtain ⟨m, rfl⟩ := hx
    exact funcKMS_opM m y
  | zero => exact funcKMS_zero y
  | add x z _ _ hx hz => rw [funcKMS_add, hx, hz, add_zero]
  | smul c x _ hx => rw [funcKMS_smul, hx, mul_zero]

/-- ★★★ A RELAÇÃO KMS VALE EM TODO O FECHO `M`. -/
theorem kms_em_M {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M) (y : Mono) : funcKMS y X = 0 := by
  rw [← o_fecho_da_algebra_de_cuntz] at hX
  have hF := (o_teorema_do_bicomutante algCuntz X).2.mp hX
  apply zero_de_eps
  intro ε hε
  have hA := norm_nonneg ((2 : ℂ) ^ y.2.length)
  have hB := norm_nonneg ((2 : ℂ) ^ y.1.length)
  obtain ⟨c, hc0, hcA⟩ : ∃ c : ℝ, 0 < c ∧ ‖(2 : ℂ) ^ y.2.length‖ + ‖(2 : ℂ) ^ y.1.length‖ < c :=
    ⟨‖(2 : ℂ) ^ y.2.length‖ + ‖(2 : ℂ) ^ y.1.length‖ + 1, by linarith, by linarith⟩
  obtain ⟨a, ha, hav⟩ := hF 2 ![opM y vacuo, vacuo]
    ![vacuo, ContinuousLinearMap.adjoint (opM y) vacuo] (ε / c) (div_pos hε hc0)
  have h0 := hav 0
  have h1 := hav 1
  simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at h0 h1
  have hFa : funcKMS y a = 0 := funcKMS_alg y ha
  have e : funcKMS y X =
      -((2 : ℂ) ^ y.2.length * ⟪vacuo, a (opM y vacuo) - X (opM y vacuo)⟫_ℂ) +
        (2 : ℂ) ^ y.1.length *
          ⟪ContinuousLinearMap.adjoint (opM y) vacuo, a vacuo - X vacuo⟫_ℂ := by
    unfold funcKMS at hFa ⊢
    simp only [inner_sub_right]
    linear_combination hFa
  rw [e]
  calc ‖-((2 : ℂ) ^ y.2.length * ⟪vacuo, a (opM y vacuo) - X (opM y vacuo)⟫_ℂ) +
        (2 : ℂ) ^ y.1.length *
          ⟪ContinuousLinearMap.adjoint (opM y) vacuo, a vacuo - X vacuo⟫_ℂ‖
      ≤ ‖(2 : ℂ) ^ y.2.length‖ * ‖⟪vacuo, a (opM y vacuo) - X (opM y vacuo)⟫_ℂ‖ +
        ‖(2 : ℂ) ^ y.1.length‖ *
          ‖⟪ContinuousLinearMap.adjoint (opM y) vacuo, a vacuo - X vacuo⟫_ℂ‖ := by
        refine (norm_add_le _ _).trans (le_of_eq ?_)
        rw [norm_neg, norm_mul, norm_mul]
    _ ≤ ‖(2 : ℂ) ^ y.2.length‖ * (ε / c) + ‖(2 : ℂ) ^ y.1.length‖ * (ε / c) :=
        add_le_add (mul_le_mul_of_nonneg_left h0.le hA) (mul_le_mul_of_nonneg_left h1.le hB)
    _ = (‖(2 : ℂ) ^ y.2.length‖ + ‖(2 : ℂ) ^ y.1.length‖) * (ε / c) := by ring
    _ < c * (ε / c) := mul_lt_mul_of_pos_right hcA (div_pos hε hc0)
    _ = ε := mul_div_cancel₀ ε hc0.ne'

/-! ## 2. Unicidade KMS com valor complexo -/

/-- Todo funcional KMS real que zera em `0` é múltiplo do estado KMS. -/
theorem kms_multiplo (φ : Option Mono → ℝ) (h0 : φ none = 0) (hk : KMS φ) (o : Option Mono) :
    φ o = φ (some ([], [])) * estadoKMS o := by
  have hu := o_estado_kms_e_unico (fun o => φ o + (1 - φ (some ([], []))) * estadoKMS o)
    (by
      show φ none + (1 - φ (some ([], []))) * estadoKMS none = 0
      rw [h0]
      simp [estadoKMS])
    (by
      show φ (some ([], [])) + (1 - φ (some ([], []))) * estadoKMS (some ([], [])) = 1
      rw [estadoKMS_um]
      ring)
    (fun x y => by
      show (2 : ℝ) ^ y.2.length *
          (φ (produto x y) + (1 - φ (some ([], []))) * estadoKMS (produto x y)) =
        (2 : ℝ) ^ y.1.length *
          (φ (produto y x) + (1 - φ (some ([], []))) * estadoKMS (produto y x))
      linear_combination hk x y + (1 - φ (some ([], []))) * kms_nos_monomios x y)
  have h : φ o + (1 - φ (some ([], []))) * estadoKMS o = estadoKMS o := congrFun hu o
  linear_combination h

/-- A relação KMS com valor complexo. -/
def KMSc (ψ : Option Mono → ℂ) : Prop :=
  ∀ x y : Mono, (2 : ℂ) ^ y.2.length * ψ (produto x y) = (2 : ℂ) ^ y.1.length * ψ (produto y x)

theorem re_pow_mul (n : ℕ) (z : ℂ) : ((2 : ℂ) ^ n * z).re = (2 : ℝ) ^ n * z.re := by
  rw [show (2 : ℂ) ^ n = (((2 : ℝ) ^ n : ℝ) : ℂ) by norm_num, Complex.re_ofReal_mul]

theorem im_pow_mul (n : ℕ) (z : ℂ) : ((2 : ℂ) ^ n * z).im = (2 : ℝ) ^ n * z.im := by
  rw [show (2 : ℂ) ^ n = (((2 : ℝ) ^ n : ℝ) : ℂ) by norm_num, Complex.im_ofReal_mul]

/-- ★★★ Todo funcional KMS complexo que zera em `0` é `ψ(1)·ω`. -/
theorem kmsc_multiplo (ψ : Option Mono → ℂ) (h0 : ψ none = 0) (hk : KMSc ψ) (o : Option Mono) :
    ψ o = ψ (some ([], [])) * (estadoKMS o : ℂ) := by
  have hre : (ψ o).re = (ψ (some ([], []))).re * estadoKMS o :=
    kms_multiplo (fun o => (ψ o).re)
      (by
        show (ψ none).re = 0
        rw [h0, Complex.zero_re])
      (fun x y => by
        show (2 : ℝ) ^ y.2.length * (ψ (produto x y)).re =
          (2 : ℝ) ^ y.1.length * (ψ (produto y x)).re
        rw [← re_pow_mul, ← re_pow_mul, hk x y]) o
  have him : (ψ o).im = (ψ (some ([], []))).im * estadoKMS o :=
    kms_multiplo (fun o => (ψ o).im)
      (by
        show (ψ none).im = 0
        rw [h0, Complex.zero_im])
      (fun x y => by
        show (2 : ℝ) ^ y.2.length * (ψ (produto x y)).im =
          (2 : ℝ) ^ y.1.length * (ψ (produto y x)).im
        rw [← im_pow_mul, ← im_pow_mul, hk x y]) o
  apply Complex.ext
  · rw [Complex.re_mul_ofReal]
    exact hre
  · rw [Complex.im_mul_ofReal]
    exact him

/-! ## 3. `M` é um fator -/

/-- O funcional `ψ_z(o) = ⟨Ω, z·op(o) Ω⟩`. -/
noncomputable def psi (z : HGNS →L[ℂ] HGNS) (o : Option Mono) : ℂ :=
  ⟪vacuo, z (opO o vacuo)⟫_ℂ

theorem psi_none (z : HGNS →L[ℂ] HGNS) : psi z none = 0 := by
  simp [psi, opO]

theorem psi_kms {z : HGNS →L[ℂ] HGNS} (hzM : z ∈ M) (hz : z ∈ M.commutant) : KMSc (psi z) := by
  intro x y
  have hc : opM y * z = z * opM y :=
    (VonNeumannAlgebra.mem_commutant_iff.mp hz) (opM y) (opM_mem y)
  have hK : (2 : ℂ) ^ y.2.length * ⟪vacuo, (z * (opM x * opM y)) vacuo⟫_ℂ -
      (2 : ℂ) ^ y.1.length * ⟪vacuo, (opM y * (z * opM x)) vacuo⟫_ℂ = 0 := by
    have h := kms_em_M (mul_mem hzM (opM_mem x)) y
    unfold funcKMS at h
    rw [ContinuousLinearMap.adjoint_inner_left] at h
    exact h
  have e1 : psi z (produto x y) = ⟪vacuo, (z * (opM x * opM y)) vacuo⟫_ℂ := by
    rw [opM_mul]
    rfl
  have e2 : psi z (produto y x) = ⟪vacuo, (opM y * (z * opM x)) vacuo⟫_ℂ := by
    rw [← mul_assoc, hc, mul_assoc, opM_mul]
    rfl
  rw [e1, e2]
  linear_combination hK

/-- Dois vetores com os mesmos produtos contra os monômios (à esquerda) são iguais. -/
theorem ext_vec_inner {u u' : HGNS} (h : ∀ x, ⟪vec x, u⟫_ℂ = ⟪vec x, u'⟫_ℂ) : u = u' :=
  ext_inner_vec fun x => by rw [← inner_conj_symm, h, inner_conj_symm]

/-- ★★★★ `M` É UM FATOR: todo `z ∈ M ∩ M′` é o escalar `⟨Ω, zΩ⟩`. -/
theorem o_fator {z : HGNS →L[ℂ] HGNS} (hzM : z ∈ M) (hz : z ∈ M.commutant) :
    z = ⟪vacuo, z vacuo⟫_ℂ • (1 : HGNS →L[ℂ] HGNS) := by
  have hpsi : ∀ o, psi z o = ⟪vacuo, z vacuo⟫_ℂ * (estadoKMS o : ℂ) := by
    intro o
    rw [kmsc_multiplo (psi z) (psi_none z) (psi_kms hzM hz) o]
    congr 1
    show ⟪vacuo, z (opM ([], []) vacuo)⟫_ℂ = _
    rw [opM_um]
    rfl
  have key : ∀ a m : Mono, ⟪vec a, z (vec m)⟫_ℂ = ⟪vacuo, z vacuo⟫_ℂ * ⟪vec a, vec m⟫_ℂ := by
    intro a m
    have hc : opM (a.2, a.1) * z = z * opM (a.2, a.1) :=
      (VonNeumannAlgebra.mem_commutant_iff.mp hz) _ (opM_mem _)
    have e : ⟪vec a, z (vec m)⟫_ℂ = psi z (produto (a.2, a.1) m) := by
      rw [← opM_vacuo a, ← opM_vacuo m, ← ContinuousLinearMap.adjoint_inner_right,
        ← ContinuousLinearMap.star_eq_adjoint, star_opM]
      show ⟪vacuo, (opM (a.2, a.1) * z * opM m) vacuo⟫_ℂ = _
      rw [hc, mul_assoc, opM_mul]
      rfl
    rw [e, hpsi, inner_vec]
    rfl
  apply ext_vec
  intro m
  apply ext_vec_inner
  intro a
  rw [key]
  show _ = ⟪vec a, ⟪vacuo, z vacuo⟫_ℂ • vec m⟫_ℂ
  rw [inner_smul_right]

/-- ★★★★ O CENTRO DE `M` É TRIVIAL: `M ∩ M′ = ℂ·1`. -/
theorem o_centro_e_trivial :
    (M : Set (HGNS →L[ℂ] HGNS)) ∩ (M.commutant : Set (HGNS →L[ℂ] HGNS)) =
      Set.range (fun c : ℂ => c • (1 : HGNS →L[ℂ] HGNS)) := by
  ext z
  constructor
  · rintro ⟨hzM, hz⟩
    exact ⟨_, (o_fator hzM hz).symm⟩
  · rintro ⟨c, rfl⟩
    refine ⟨M.toStarSubalgebra.smul_mem (one_mem _) c, ?_⟩
    show c • (1 : HGNS →L[ℂ] HGNS) ∈ M.commutant
    rw [VonNeumannAlgebra.mem_commutant_iff]
    intro g _
    rw [mul_smul_comm, mul_one, smul_mul_assoc, one_mul]

/-! ## 4. O grupo de calibre -/

/-- O desnível `|μ| − |ν|` do monômio `S_μ S_ν*`. -/
def lag (m : Mono) : ℤ := m.1.length - m.2.length

/-- ★ `ω(x* y) ≠ 0` força o mesmo desnível. -/
theorem estadoKMS_ne {o : Option Mono} (h : estadoKMS o ≠ 0) : ∃ μ, o = some (μ, μ) := by
  rcases o with _ | ⟨μ, ν⟩
  · exact absurd rfl h
  · by_cases e : μ = ν
    · exact ⟨μ, by rw [e]⟩
    · exact absurd (by simp [estadoKMS, e]) h

theorem gram_lag {x y : Mono} (h : gram x y ≠ 0) : lag x = lag y := by
  obtain ⟨μ, ν⟩ := x
  obtain ⟨α, β⟩ := y
  have h' : estadoKMS (produto (ν, μ) (α, β)) ≠ 0 := fun e => h (by
    simp only [gram]
    rw [e]
    simp)
  rcases hc : contr μ α with _ | (t | t)
  · rw [produto_de_none hc] at h'
    exact absurd rfl h'
  · obtain rfl := (contr_inl μ α t).mp hc
    rw [produto_de_inl hc] at h'
    obtain ⟨w, hw⟩ := estadoKMS_ne h'
    simp only [Option.some.injEq, Prod.mk.injEq] at hw
    obtain ⟨h1, h2⟩ := hw
    subst h2
    subst h1
    simp only [lag, List.length_append]
    push_cast
    ring
  · obtain ⟨_, rfl⟩ := (contr_inr μ α t).mp hc
    rw [produto_de_inr hc] at h'
    obtain ⟨w, hw⟩ := estadoKMS_ne h'
    simp only [Option.some.injEq, Prod.mk.injEq] at hw
    obtain ⟨h1, h2⟩ := hw
    subst h1
    subst h2
    simp only [lag, List.length_append]
    push_cast
    ring

/-- A fase `2^{it(|μ|−|ν|)} = e^{i t (|μ|−|ν|) ln 2}`. -/
noncomputable def fase (t : ℝ) (m : Mono) : ℂ :=
  Complex.exp (((t * (lag m : ℝ) * Real.log 2 : ℝ) : ℂ) * Complex.I)

/-- `2^{it} = e^{i t ln 2}`. -/
noncomputable def cal (t : ℝ) : ℂ := Complex.exp (((t * Real.log 2 : ℝ) : ℂ) * Complex.I)

theorem norm_fase (t : ℝ) (m : Mono) : ‖fase t m‖ = 1 := Complex.norm_exp_ofReal_mul_I _

theorem star_fase_mul (t : ℝ) (m : Mono) : starRingEnd ℂ (fase t m) * fase t m = 1 := by
  rw [Complex.conj_mul', norm_fase]
  norm_num

theorem fase_add (s t : ℝ) (m : Mono) : fase (s + t) m = fase s m * fase t m := by
  unfold fase
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem fase_zero (m : Mono) : fase 0 m = 1 := by
  simp [fase]

theorem fase_cons (t : ℝ) (b : Bool) (α β : List Bool) :
    fase t (b :: α, β) = cal t * fase t (α, β) := by
  unfold fase cal
  rw [← Complex.exp_add]
  congr 1
  simp only [lag, List.length_cons]
  push_cast
  ring

theorem fase_vacuo (t : ℝ) : fase t ([], []) = 1 := by
  simp [fase, lag]

/-- O calibre nas combinações finitas. -/
noncomputable def faseF (t : ℝ) : (Mono →₀ ℂ) →ₗ[ℂ] (Mono →₀ ℂ) :=
  Finsupp.linearCombination ℂ (fun m => Finsupp.single m (fase t m))

theorem faseF_single (t : ℝ) (m : Mono) (a : ℂ) :
    faseF t (Finsupp.single m a) = Finsupp.single m (a * fase t m) := by
  rw [faseF, Finsupp.linearCombination_single, Finsupp.smul_single, smul_eq_mul]

theorem ipF_add_right (c d d' : Mono →₀ ℂ) : ipF c (d + d') = ipF c d + ipF c d' := by
  rw [← ipF_conj c (d + d'), ipF_add_left, map_add, ipF_conj, ipF_conj]

theorem ipF_fase (t : ℝ) (p q : Mono →₀ ℂ) : ipF (faseF t p) (faseF t q) = ipF p q := by
  induction p using Finsupp.induction_linear with
  | zero => simp [ipF]
  | add p p' hp hp' => rw [map_add, ipF_add_left, ipF_add_left, hp, hp']
  | single x a =>
    induction q using Finsupp.induction_linear with
    | zero => simp [ipF]
    | add q q' hq hq' => rw [map_add, ipF_add_right, ipF_add_right, hq, hq']
    | single y b =>
      rw [faseF_single, faseF_single, ipF_single, ipF_single]
      by_cases hg : gram x y = 0
      · rw [hg, mul_zero, mul_zero]
      · have e : fase t x = fase t y := by
          unfold fase
          rw [gram_lag hg]
        rw [star_mul', e]
        have hs : starRingEnd ℂ (fase t y) * fase t y = 1 := star_fase_mul t y
        rw [starRingEnd_apply] at hs
        linear_combination (star a * b * gram x y) * hs

noncomputable def faseL (t : ℝ) : PreGNS →ₗ[ℂ] PreGNS :=
  toPre.toLinearMap ∘ₗ faseF t ∘ₗ toPre.symm.toLinearMap

theorem norm_faseL (t : ℝ) (p : PreGNS) : ‖faseL t p‖ = ‖p‖ := by
  have h : ⟪faseL t p, faseL t p⟫_ℂ = ⟪p, p⟫_ℂ := by
    show ipF (faseF t p) (faseF t p) = ipF p p
    rw [ipF_fase]
  rw [norm_eq_sqrt_re_inner (𝕜 := ℂ), norm_eq_sqrt_re_inner (𝕜 := ℂ), h]

noncomputable def faseC (t : ℝ) : PreGNS →L[ℂ] PreGNS :=
  (faseL t).mkContinuous 1 (fun p => le_of_eq (by rw [norm_faseL, one_mul]))

/-- ★ O GRUPO DE CALIBRE `U_t` no espaço de Hilbert. -/
noncomputable def U (t : ℝ) : HGNS →L[ℂ] HGNS := (faseC t).completion

theorem U_emb (t : ℝ) (p : Mono →₀ ℂ) : U t (emb p) = emb (faseF t p) := by
  unfold U emb
  rw [ContinuousLinearMap.completion_apply_coe]
  rfl

theorem U_vec (t : ℝ) (m : Mono) : U t (vec m) = fase t m • vec m := by
  rw [vec, U_emb, faseF_single, one_mul, ← emb_smul, Finsupp.smul_single_one]

theorem inner_U (t : ℝ) (u w : HGNS) : ⟪U t u, U t w⟫_ℂ = ⟪u, w⟫_ℂ := by
  induction u, w using Completion.induction_on₂ with
  | hp => apply isClosed_eq <;> fun_prop
  | ih p q =>
    show ⟪U t (emb p), U t (emb q)⟫_ℂ = ⟪emb p, emb q⟫_ℂ
    rw [U_emb, U_emb, inner_emb, inner_emb, ipF_fase]

theorem U_zero : U 0 = 1 :=
  ext_vec fun m => by
    rw [U_vec, fase_zero, one_smul]
    rfl

theorem U_mul (s t : ℝ) : U s * U t = U (s + t) :=
  ext_vec fun m => by
    show U s (U t (vec m)) = U (s + t) (vec m)
    rw [U_vec, map_smul, U_vec, U_vec, smul_smul, fase_add, mul_comm (fase s m)]

theorem U_isometria (t : ℝ) : star (U t) * U t = 1 := by
  ext u
  apply ext_inner_left ℂ
  intro w
  rw [ContinuousLinearMap.star_eq_adjoint]
  show ⟪w, ContinuousLinearMap.adjoint (U t) (U t u)⟫_ℂ = ⟪w, (1 : HGNS →L[ℂ] HGNS) u⟫_ℂ
  rw [ContinuousLinearMap.adjoint_inner_right, inner_U]
  rfl

/-- ★★ `U_t` é unitário: `U_t* = U_{−t}`. -/
theorem U_unitario (t : ℝ) : star (U t) = U (-t) := by
  calc star (U t) = star (U t) * (U t * U (-t)) := by rw [U_mul, add_neg_cancel, U_zero, mul_one]
    _ = (star (U t) * U t) * U (-t) := by rw [mul_assoc]
    _ = U (-t) := by rw [U_isometria, one_mul]

/-- ★★ O calibre fixa o vácuo. -/
theorem U_vacuo (t : ℝ) : U t vacuo = vacuo := by
  rw [vacuo, U_vec, fase_vacuo, one_smul]

/-- ★★★ O calibre implementa `S_b ↦ 2^{it} S_b`: `U_t S_b = 2^{it} S_b U_t`. -/
theorem U_S (t : ℝ) (b : Bool) : U t * S b = cal t • (S b * U t) := by
  apply ext_vec
  rintro ⟨α, β⟩
  show U t (S b (vec (α, β))) = cal t • S b (U t (vec (α, β)))
  rw [S_vec, U_vec, U_vec, map_smul, S_vec, smul_smul, fase_cons]

/-! ## 5. O espectro pontual do calibre é `{2ᵏ}` -/

theorem fase_conj_mul (t l : ℝ) (m : Mono) :
    starRingEnd ℂ (fase t m) * Complex.exp (((t * l : ℝ) : ℂ) * Complex.I) =
      Complex.exp (((t * (l - (lag m : ℝ) * Real.log 2) : ℝ) : ℂ) * Complex.I) := by
  unfold fase
  rw [← Complex.exp_conj, ← Complex.exp_add]
  congr 1
  simp only [map_mul, Complex.conj_ofReal, Complex.conj_I]
  push_cast
  ring

theorem gram_diag (m : Mono) : gram m m = (((2 : ℝ) ^ (-(m.2.length : ℤ)) : ℝ) : ℂ) := by
  obtain ⟨μ, ν⟩ := m
  have hc : contr μ μ = some (Sum.inl []) := (contr_inl μ μ []).mpr (List.append_nil μ).symm
  simp only [gram]
  rw [produto_de_inl hc, List.append_nil, kms_diag]

theorem vec_ne_zero (m : Mono) : vec m ≠ 0 := by
  intro h
  have h2 : ⟪vec m, vec m⟫_ℂ = 0 := by rw [h, inner_zero_left]
  rw [inner_vec, gram_diag] at h2
  exact (zpow_pos (two_pos : (0 : ℝ) < 2) _).ne' (Complex.ofReal_eq_zero.mp h2)

theorem existe_lag (k : ℤ) : ∃ m : Mono, lag m = k := by
  obtain ⟨n, rfl | rfl⟩ := Int.eq_nat_or_neg k
  · exact ⟨(List.replicate n false, []), by simp [lag]⟩
  · exact ⟨([], List.replicate n false), by simp [lag]⟩

/-- ★★★ O ESPECTRO DO CALIBRE: há `ξ ≠ 0` com `U_t ξ = e^{itl} ξ` para todo `t` se e só se
    `l = k·ln 2` com `k` inteiro. -/
theorem o_espectro_do_calibre (l : ℝ) :
    (∃ ξ : HGNS, ξ ≠ 0 ∧ ∀ t : ℝ, U t ξ = Complex.exp (((t * l : ℝ) : ℂ) * Complex.I) • ξ) ↔
      ∃ k : ℤ, l = k * Real.log 2 := by
  constructor
  · rintro ⟨ξ, hξ, heig⟩
    obtain ⟨m, hm⟩ : ∃ m, ⟪vec m, ξ⟫_ℂ ≠ 0 := by
      by_contra hcon
      apply hξ
      apply ext_vec_inner
      intro x
      rw [inner_zero_right]
      by_contra hx
      exact hcon ⟨x, hx⟩
    refine ⟨lag m, ?_⟩
    by_contra hne
    have ha : l - (lag m : ℝ) * Real.log 2 ≠ 0 := sub_ne_zero.mpr hne
    have key := inner_U (Real.pi / (l - (lag m : ℝ) * Real.log 2)) (vec m) ξ
    rw [U_vec, heig, inner_smul_left, inner_smul_right, ← mul_assoc, fase_conj_mul,
      div_mul_cancel₀ _ ha, Complex.exp_pi_mul_I] at key
    exact hm (by linear_combination (-1 / 2 : ℂ) * key)
  · rintro ⟨k, hk⟩
    obtain ⟨m, hm⟩ := existe_lag k
    refine ⟨vec m, vec_ne_zero m, fun t => ?_⟩
    rw [U_vec, hk]
    unfold fase
    rw [hm, mul_assoc t]

theorem log_eq_iff {x : ℝ} (hx : 0 < x) (k : ℤ) : Real.log x = k * Real.log 2 ↔ x = 2 ^ k := by
  constructor
  · intro h
    rw [← Real.exp_log hx, ← Real.exp_log (zpow_pos (two_pos : (0 : ℝ) < 2) k), Real.log_zpow, h]
  · rintro rfl
    exact Real.log_zpow 2 k

/-- ★★★ O ESPECTRO PONTUAL DO CALIBRE É `{2ᵏ : k ∈ ℤ}`. -/
theorem o_espectro_pontual (x : ℝ) (hx : 0 < x) :
    (∃ ξ : HGNS, ξ ≠ 0 ∧
        ∀ t : ℝ, U t ξ = Complex.exp (((t * Real.log x : ℝ) : ℂ) * Complex.I) • ξ) ↔
      ∃ k : ℤ, x = 2 ^ k := by
  rw [o_espectro_do_calibre]
  exact exists_congr fun k => log_eq_iff hx k

theorem fase_periodo (m : Mono) : fase (2 * Real.pi / Real.log 2) m = 1 := by
  have h2 : Real.log 2 ≠ 0 := (Real.log_pos one_lt_two).ne'
  have e : 2 * Real.pi / Real.log 2 * (lag m : ℝ) * Real.log 2 = (lag m : ℝ) * (2 * Real.pi) := by
    calc 2 * Real.pi / Real.log 2 * (lag m : ℝ) * Real.log 2
        = (lag m : ℝ) * (2 * Real.pi / Real.log 2 * Real.log 2) := by ring
      _ = (lag m : ℝ) * (2 * Real.pi) := by rw [div_mul_cancel₀ _ h2]
  have e2 : (((lag m : ℝ) * (2 * Real.pi) : ℝ) : ℂ) * Complex.I =
      (lag m : ℂ) * (2 * Real.pi * Complex.I) := by
    push_cast
    ring
  unfold fase
  rw [e, e2]
  exact Complex.exp_int_mul_two_pi_mul_I (lag m)

/-- ★★ O PERÍODO DO CALIBRE: `U_{2π/ln 2} = 1`. -/
theorem o_periodo : U (2 * Real.pi / Real.log 2) = 1 :=
  ext_vec fun m => by
    rw [U_vec, fase_periodo]
    exact one_smul ℂ (vec m)

/-! ## 6. O invariante e a parede -/

theorem potencias_de_dois :
    Set.range (fun k : ℤ => (2 : ℝ) ^ k) = Set.range (fun k : ℤ => (1 / 2 : ℝ) ^ k) := by
  ext x
  constructor
  · rintro ⟨k, rfl⟩
    exact ⟨-k, by
      show (1 / 2 : ℝ) ^ (-k) = 2 ^ k
      rw [one_div, inv_zpow', neg_neg]⟩
  · rintro ⟨k, rfl⟩
    exact ⟨-k, by
      show (2 : ℝ) ^ (-k) = (1 / 2) ^ k
      rw [one_div, inv_zpow']⟩

/-- ★★★ A RAZÃO DO ESPECTRO: se o espectro pontual do calibre é `{qᵏ}` com `0 < q < 1`, então
    `q = 1/2`. Nem `S(M)` nem o grupo modular entram no enunciado. Com a ação do calibre nos
    autoespaços do operador modular (`OTomitaDeCuntz`, cujo `Δ` é o `Δ_ω` pela unicidade da
    decomposição polar [KNOWN]) e `S(M) = Sp(Δ_ω)` quando o centralizador de `ω` é fator
    [KNOWN: Connes, 1973, cap. 3], condição que `o_centralizador_e_fator` (em
    `OCentralizadorDeCuntz`) dá para este `ω`, a leitura é `λ = 1/2`, tipo III_½; `S(M)` não é
    tipado [OPEN]. -/
theorem o_invariante_de_connes (q : ℝ) (hq0 : 0 < q) (hq1 : q < 1)
    (h : ∀ x : ℝ, 0 < x →
      ((∃ ξ : HGNS, ξ ≠ 0 ∧
          ∀ t : ℝ, U t ξ = Complex.exp (((t * Real.log x : ℝ) : ℂ) * Complex.I) • ξ) ↔
        ∃ k : ℤ, x = q ^ k)) :
    q = 1 / 2 := by
  apply o_invariante_lambda q hq1
  rw [← potencias_de_dois]
  ext x
  constructor
  · rintro ⟨k, rfl⟩
    have hx : (0 : ℝ) < q ^ k := zpow_pos hq0 k
    obtain ⟨j, hj⟩ := (o_espectro_pontual _ hx).mp ((h _ hx).mpr ⟨k, rfl⟩)
    exact ⟨j, hj.symm⟩
  · rintro ⟨k, rfl⟩
    have hx : (0 : ℝ) < 2 ^ k := zpow_pos (two_pos : (0 : ℝ) < 2) k
    obtain ⟨j, hj⟩ := (h _ hx).mp ((o_espectro_pontual _ hx).mpr ⟨k, rfl⟩)
    exact ⟨j, hj.symm⟩

/-- ★★★★ O FATOR DE CUNTZ: `M`, o fecho de von Neumann das isometrias de Cuntz na representação
    GNS do estado KMS, é um fator; o grupo de calibre `U_t` é unitário, fixa o vácuo e implementa
    `S_b ↦ 2^{it} S_b`; o seu espectro pontual é `{2ᵏ}` e `U_{2π/ln 2} = 1`. Que o único
    `0 < q < 1` que gera esse espectro é `q = 1/2` está em `o_invariante_de_connes`, fora desta
    conjunção. -/
theorem o_fator_de_cuntz :
    ((M : Set (HGNS →L[ℂ] HGNS)) ∩ (M.commutant : Set (HGNS →L[ℂ] HGNS)) =
      Set.range (fun c : ℂ => c • (1 : HGNS →L[ℂ] HGNS))) ∧
    U 0 = 1 ∧ (∀ s t : ℝ, U s * U t = U (s + t)) ∧ (∀ t : ℝ, star (U t) = U (-t)) ∧
    (∀ t : ℝ, U t vacuo = vacuo) ∧ (∀ (t : ℝ) (b : Bool), U t * S b = cal t • (S b * U t)) ∧
    (∀ x : ℝ, 0 < x →
      ((∃ ξ : HGNS, ξ ≠ 0 ∧
          ∀ t : ℝ, U t ξ = Complex.exp (((t * Real.log x : ℝ) : ℂ) * Complex.I) • ξ) ↔
        ∃ k : ℤ, x = 2 ^ k)) ∧
    U (2 * Real.pi / Real.log 2) = 1 :=
  ⟨o_centro_e_trivial, U_zero, U_mul, U_unitario, U_vacuo, U_S, o_espectro_pontual, o_periodo⟩

end TGLExt.OFatorDeCuntz
