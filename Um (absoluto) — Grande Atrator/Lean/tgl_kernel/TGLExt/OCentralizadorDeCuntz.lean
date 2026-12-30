import TGLExt.OTomitaDeCuntz

/-!
# O centralizador de Cuntz e o espectro de Connes `Γ(σ^ω)`

Em `OTomitaDeCuntz`, `HipoteseDeConnes S` é a igualdade `S = espectroModular`, lida como
`S(M) = Sp(Δ_ω)` para ESTE par `(M, ω)`.
Aqui se calculam, sem hipótese, o centralizador de `ω` e o espectro de Connes `Γ(σ^ω)` [REAL], e a
parede passa a ser o teorema geral de Connes, que vale para todo fator de tipo III e não fala de
Cuntz [KNOWN: Connes, 1973, cap. 3].

## O que se prova

1. O centralizador `M_ω` (os pontos fixos de `σ_t = Ad U_{−t}`, o grupo modular lido em
   `OTomitaDeCuntz`) e os graus
   `M_k` (subespaços espectrais: `U_t x U_t* = 2^{ikt} x`), com `M_j M_k ⊆ M_{j+k}`,
   `M_k* = M_{−k}`, `S_μ ∈ M_{|μ|}`, `S_μ S_ν* ∈ M_{|μ|−|ν|}` (`grau_mul`, `grau_star`,
   `grau_opM`). Um `x ∈ M_k` leva `Ω` ao autoespaço de `Δ` de autovalor `2^{−k}`
   (`grau_e_autovetor`).
2. ★★★ `ω` é um TRAÇO no núcleo: `ω(X S_μS_ν*) = ω(S_μS_ν* X)` para `|μ| = |ν|` e todo
   `X ∈ M` (`traco`, pela relação KMS no fecho). As unidades matriciais `S_μS_ν*`
   (`unidades`, `opM_diag_soma`).
3. ★★★★ O NÚCLEO TEM COMUTANTE RELATIVO TRIVIAL NO CENTRALIZADOR (`o_nucleo_e_trivial`): se
   `z ∈ M_ω` comuta com todo `S_μS_ν*` de `|μ| = |ν|`, então `z = ω(z)·1`. Em particular
   ★★★★ `o_centralizador_e_fator`: o centro de `M_ω` é `ℂ·1`.
4. ★★★★ LIGAÇÃO (`ligacao`): para `f ∈ M_ω` não nulo e `e ≠ 0`, existe `b ∈ M_ω` com
   `e b f ≠ 0` (a projeção sobre o fecho de `M_ω f H` mora em `M`, comuta com o calibre e
   com o núcleo, logo é `1`).
5. ★★★★ TODO PROJETOR VÊ TODOS OS GRAUS (`todo_grau`): para `e ∈ M_ω` não nulo e todo
   `k ∈ ℤ`, existe `x ∈ M_k` com `e x e ≠ 0`.
6. ★★★★ O ESPECTRO DE CONNES É O ESPECTRO INTEIRO (`o_espectro_de_connes`):
   `Γ(σ^ω) = Sp(σ^ω) = ℤ·ln 2` (em unidades de `ln 2`), e o invariante `{0} ∪ exp Γ` é
   `Sp(Δ) = {0} ∪ {2ᵏ}` (`o_invariante_e_o_espectro_modular`).

## A parede que sobra

`HipoteseDeConnesGeral S : S = {0} ∪ exp Γ(σ^ω)`, para um conjunto `S`. Com `S = S(M)`, é o
teorema de Connes para fatores de tipo III, `S(M) ∖ {0} = exp Γ(M)`, com `Γ(M) = Γ(σ^φ)` para
QUALQUER estado normal fiel `φ` [KNOWN: Connes, 1973, cap. 3]. A independência de `φ` vem do
cociclo de Radon–Nikodym `(Dψ : Dφ)_t`, e o cociclo pede Tomita para cada `ψ` (operador fechado
não limitado, decomposição polar), o que a Mathlib não tem. Dela sai `HipoteseDeConnes`
(`hipotese_de_connes_da_geral`) e, com `S = S(M)`, a leitura III_½
(`o_tipo_III_meio_dado_connes_geral`); `S(M)` não é tipado [OPEN].
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OCentralizadorDeCuntz

open TGLExt.OTipoIIIDeCuntz TGLExt.OFechoDeVonNeumann
open TGLExt.OEstadoKMSDeCuntz hiding diag
open TGLExt.OGNSDeCuntz hiding P P_vec
open TGLExt.OFatorDeCuntz TGLExt.OCalculoDoCalibre
open TGLExt.OVacuoSeparadorDeCuntz TGLExt.OConjugacaoModularDeCuntz TGLExt.OTomitaDeCuntz
open scoped InnerProductSpace ComplexOrder

/-! ## 1. Os graus do grupo modular -/

theorem calF_add (t : ℝ) (j k : ℤ) : calF t (j + k) = calF t j * calF t k := by
  unfold calF
  rw [← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem calF_zero (t : ℝ) : calF t 0 = 1 := by
  simp [calF]

theorem calF_neg_mul (t : ℝ) (k : ℤ) : calF t (-k) * calF t k = 1 := by
  rw [← calF_add, neg_add_cancel, calF_zero]

theorem cal_eq (t : ℝ) : cal t = calF t 1 := by
  unfold cal calF
  congr 3
  push_cast
  ring

theorem star_calF_neg (t : ℝ) (k : ℤ) : star (calF (-t) k) = calF t k := by
  unfold calF
  rw [Complex.star_def, ← Complex.exp_conj]
  congr 1
  simp only [map_mul, Complex.conj_ofReal, Complex.conj_I]
  push_cast
  ring

/-- O grau `k`: `x ∈ M` com `U_t x = 2^{ikt} x U_t` (o subespaço espectral do grupo modular). -/
def Grau (k : ℤ) (x : HGNS →L[ℂ] HGNS) : Prop :=
  x ∈ M ∧ ∀ t : ℝ, U t * x = calF t k • (x * U t)

/-- ★ O CENTRALIZADOR `M_ω`: os pontos fixos do grupo modular. -/
def Centralizador (x : HGNS →L[ℂ] HGNS) : Prop := x ∈ M ∧ ∀ t : ℝ, U t * x = x * U t

theorem centralizador_iff {x : HGNS →L[ℂ] HGNS} : Centralizador x ↔ Grau 0 x := by
  unfold Centralizador Grau
  simp only [calF_zero, one_smul]

theorem comuta_U {x : HGNS →L[ℂ] HGNS} (hx : Centralizador x) (t : ℝ) : U t * x = x * U t :=
  hx.2 t

theorem grau_mul {j k : ℤ} {x y : HGNS →L[ℂ] HGNS} (hx : Grau j x) (hy : Grau k y) :
    Grau (j + k) (x * y) := by
  refine ⟨mul_mem hx.1 hy.1, fun t => ?_⟩
  rw [calF_add]
  calc U t * (x * y) = (U t * x) * y := (mul_assoc _ _ _).symm
    _ = (calF t j • (x * U t)) * y := by rw [hx.2 t]
    _ = calF t j • (x * (U t * y)) := by rw [smul_mul_assoc, mul_assoc]
    _ = calF t j • (x * (calF t k • (y * U t))) := by rw [hy.2 t]
    _ = (calF t j * calF t k) • (x * y * U t) := by
        rw [mul_smul_comm, smul_smul, mul_assoc]

theorem grau_star {k : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau k x) : Grau (-k) (star x) := by
  refine ⟨star_mem hx.1, fun t => ?_⟩
  have h := congrArg star (hx.2 (-t))
  rw [star_mul, star_smul, star_mul, U_unitario, neg_neg, star_calF_neg] at h
  rw [h, smul_smul, calF_neg_mul, one_smul]

theorem grau_um : Grau 0 (1 : HGNS →L[ℂ] HGNS) :=
  ⟨one_mem _, fun t => by rw [calF_zero, one_smul, mul_one, one_mul]⟩

theorem grau_S (b : Bool) : Grau 1 (S b) :=
  ⟨S_mem b, fun t => by rw [U_S, cal_eq]⟩

theorem grau_Sw (μ : List Bool) : Grau μ.length (Sw μ) := by
  induction μ with
  | nil => exact grau_um
  | cons b μ ih =>
    have h := grau_mul (grau_S b) ih
    have e : (1 : ℤ) + (μ.length : ℤ) = ((b :: μ).length : ℤ) := by
      rw [List.length_cons]
      push_cast
      ring
    rw [e] at h
    exact h

theorem grau_opM (m : Mono) : Grau (lag m) (opM m) := by
  have h := grau_mul (grau_Sw m.1) (grau_star (grau_Sw m.2))
  have e : (m.1.length : ℤ) + -(m.2.length : ℤ) = lag m := by
    unfold lag
    ring
  rw [e] at h
  exact h

theorem centralizador_mul {x y : HGNS →L[ℂ] HGNS} (hx : Centralizador x) (hy : Centralizador y) :
    Centralizador (x * y) := by
  rw [centralizador_iff] at hx hy ⊢
  have h := grau_mul hx hy
  rwa [add_zero] at h

theorem centralizador_star {x : HGNS →L[ℂ] HGNS} (hx : Centralizador x) :
    Centralizador (star x) := by
  rw [centralizador_iff] at hx ⊢
  have h := grau_star hx
  rwa [neg_zero] at h

theorem centralizador_um : Centralizador (1 : HGNS →L[ℂ] HGNS) :=
  centralizador_iff.mpr grau_um

/-- Os monômios do núcleo (`|μ| = |ν|`) estão no centralizador. -/
theorem opM_centralizador {m : Mono} (hm : m.1.length = m.2.length) : Centralizador (opM m) := by
  rw [centralizador_iff]
  have h := grau_opM m
  have e : lag m = 0 := by
    unfold lag
    rw [hm, sub_self]
  rwa [e] at h

/-! ## 2. Os graus e os autovalores de `Δ` -/

/-- Um autovetor do calibre com caráter `2^{ikt}` só tem componentes de desnível `k`. -/
theorem componente_de_autovetor {u : HGNS} {k : ℤ} (hu : ∀ t, U t u = calF t k • u) {m : Mono}
    (hm : lag m ≠ k) : ⟪vec m, u⟫_ℂ = 0 := by
  have hl : ((k - lag m : ℤ) : ℝ) ≠ 0 := Int.cast_ne_zero.mpr (sub_ne_zero.mpr (Ne.symm hm))
  have h2 : Real.log 2 ≠ 0 := (Real.log_pos one_lt_two).ne'
  set t : ℝ := Real.pi / (((k - lag m : ℤ) : ℝ) * Real.log 2) with ht
  have hc : starRingEnd ℂ (calF t (lag m)) * calF t k = -1 := by
    have e1 : starRingEnd ℂ (calF t (lag m)) = calF t (-lag m) := by
      rw [← calF_conj t (-lag m), neg_neg]
      rfl
    rw [e1, ← calF_add]
    unfold calF
    have : t * (((-lag m + k : ℤ) : ℝ)) * Real.log 2 = Real.pi := by
      rw [ht, show (-lag m + k : ℤ) = k - lag m by ring]
      field_simp
    rw [this, Complex.exp_pi_mul_I]
  have h := inner_U t (vec m) u
  rw [U_vec, hu, inner_smul_left, inner_smul_right, ← mul_assoc] at h
  have hf : fase t m = calF t (lag m) := rfl
  rw [hf, hc] at h
  linear_combination (-1 / 2 : ℂ) * h

/-- ★★★ Um elemento de grau `k` leva o vácuo ao autoespaço `H_k` do calibre. -/
theorem grau_no_autoespaco {k : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau k x) :
    P k (x vacuo) = x vacuo := by
  have hu : ∀ t, U t (x vacuo) = calF t k • x vacuo := fun t => by
    have h : (U t * x) vacuo = (calF t k • (x * U t)) vacuo := by rw [hx.2 t]
    calc U t (x vacuo) = (U t * x) vacuo := rfl
      _ = (calF t k • (x * U t)) vacuo := h
      _ = calF t k • x (U t vacuo) := rfl
      _ = calF t k • x vacuo := by rw [U_vacuo]
  apply ext_vec_inner
  intro m
  rw [← inner_P, P_vec]
  split_ifs with h
  · rfl
  · rw [inner_zero_left, componente_de_autovetor hu h]

/-- ★★★★ Um `x ∈ M_k` leva `Ω` a um autovetor de `Δ^{1/2}` de autovalor `2^{−k/2}`
    (autovalor `2^{−k}` de `Δ`). -/
theorem grau_e_autovetor {k : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau k x) :
    (x vacuo, ((dR k : ℝ) : ℂ) • x vacuo) ∈ grafoDelta ∧ dR k * dR k = (2 : ℝ) ^ (-k) :=
  ⟨autovetor_Delta (grau_no_autoespaco hx), dR_quadrado k⟩

/-! ## 3. O traço e as unidades matriciais -/

/-- O estado vetorial `ω(X) = ⟨Ω, XΩ⟩`. -/
noncomputable def estado (X : HGNS →L[ℂ] HGNS) : ℂ := ⟪vacuo, X vacuo⟫_ℂ

theorem estado_um : estado 1 = 1 := by
  show ⟪vacuo, vec ([], [])⟫_ℂ = 1
  rw [inner_vacuo_vec, estadoKMS_um, Complex.ofReal_one]

/-- ★★★ `ω` É UM TRAÇO NO NÚCLEO: `ω(X S_μS_ν*) = ω(S_μS_ν* X)` para `|μ| = |ν|`, `X ∈ M`. -/
theorem traco {X : HGNS →L[ℂ] HGNS} (hX : X ∈ M) {y : Mono} (hy : y.1.length = y.2.length) :
    estado (X * opM y) = estado (opM y * X) := by
  have h := kms_em_M hX y
  unfold funcKMS at h
  rw [hy, ContinuousLinearMap.adjoint_inner_left, ← mul_sub] at h
  exact sub_eq_zero.mp ((mul_eq_zero.mp h).resolve_left (pow_ne_zero _ two_ne_zero))

/-- `S_ν* S_α = [ν = α]` para palavras de mesmo comprimento. -/
theorem iso_comp (ν : List Bool) : ∀ α : List Bool, ν.length = α.length →
    star (Sw ν) * Sw α = if ν = α then 1 else 0 := by
  induction ν with
  | nil =>
    intro α h
    cases α with
    | nil => simp [Sw]
    | cons c α => simp at h
  | cons b ν ih =>
    intro α h
    cases α with
    | nil => simp at h
    | cons c α =>
      have hl : ν.length = α.length := by simpa using h
      have e : star (Sw (b :: ν)) * Sw (c :: α) = star (Sw ν) * (star (S b) * S c) * Sw α := by
        simp only [Sw, star_mul, mul_assoc]
      rw [e, cuntz_iso]
      by_cases hbc : b = c
      · subst hbc
        rw [if_pos rfl, mul_one, ih α hl]
        simp
      · rw [if_neg hbc, mul_zero, zero_mul]
        simp [hbc]

/-- As unidades matriciais: `(S_μS_ν*)(S_αS_β*) = [ν = α] S_μS_β*` se `|ν| = |α|`. -/
theorem unidades {μ ν α β : List Bool} (h : ν.length = α.length) :
    opM (μ, ν) * opM (α, β) = if ν = α then opM (μ, β) else 0 := by
  have e : opM (μ, ν) * opM (α, β) = Sw μ * (star (Sw ν) * Sw α) * star (Sw β) := by
    simp only [opM, mul_assoc]
  rw [e, iso_comp ν α h]
  split_ifs <;> simp [opM]

/-- `S_μS_μ* = S_{μ0}S_{μ0}* + S_{μ1}S_{μ1}*` (a relação de Cuntz no fim da palavra). -/
theorem opM_diag_soma (μ : List Bool) :
    opM (μ, μ) = opM (μ ++ [false], μ ++ [false]) + opM (μ ++ [true], μ ++ [true]) := by
  simp only [opM, Sw_append, star_mul]
  have h1 : Sw [false] = S false := by simp [Sw]
  have h2 : Sw [true] = S true := by simp [Sw]
  rw [h1, h2]
  calc Sw μ * star (Sw μ)
      = Sw μ * (S false * star (S false) + S true * star (S true)) * star (Sw μ) := by
        rw [cuntz_soma, mul_one]
    _ = _ := by noncomm_ring

/-! ## 4. O núcleo tem comutante relativo trivial -/

/-- `z` comuta com o núcleo (os monômios `S_μS_ν*` de `|μ| = |ν|`). -/
def ComutaComNucleo (z : HGNS →L[ℂ] HGNS) : Prop :=
  ∀ m : Mono, m.1.length = m.2.length → opM m * z = z * opM m

section Nucleo

variable {z : HGNS →L[ℂ] HGNS} (hz : z ∈ M) (hA : ComutaComNucleo z)
include hz hA

theorem fora_da_diagonal {μ ν : List Bool} (hl : μ.length = ν.length) :
    estado (opM (μ, ν) * z) = if μ = ν then estado (opM (ν, ν) * z) else 0 := by
  have h1 : opM (μ, ν) * opM (ν, ν) = opM (μ, ν) := by
    rw [unidades (μ := μ) (ν := ν) (α := ν) (β := ν) rfl, if_pos rfl]
  have h2 : opM (ν, ν) * opM (μ, ν) = if ν = μ then opM (ν, ν) else 0 :=
    unidades (μ := ν) (ν := ν) (α := μ) (β := ν) hl.symm
  calc estado (opM (μ, ν) * z) = estado (opM (μ, ν) * opM (ν, ν) * z) := by rw [h1]
    _ = estado ((opM (μ, ν) * z) * opM (ν, ν)) := by
        rw [mul_assoc, hA (ν, ν) rfl, ← mul_assoc]
    _ = estado (opM (ν, ν) * (opM (μ, ν) * z)) := traco (mul_mem (opM_mem _) hz) rfl
    _ = if μ = ν then estado (opM (ν, ν) * z) else 0 := by
        rw [← mul_assoc, h2]
        by_cases h : ν = μ
        · rw [if_pos h, if_pos h.symm]
        · rw [if_neg h, if_neg (fun e => h e.symm), zero_mul]
          simp [estado]

theorem diagonal_igual {μ ν : List Bool} (hl : μ.length = ν.length) :
    estado (opM (μ, μ) * z) = estado (opM (ν, ν) * z) := by
  have h1 : opM (μ, ν) * opM (ν, μ) = opM (μ, μ) := by
    rw [unidades (μ := μ) (ν := ν) (α := ν) (β := μ) rfl, if_pos rfl]
  have h2 : opM (ν, μ) * opM (μ, ν) = opM (ν, ν) := by
    rw [unidades (μ := ν) (ν := μ) (α := μ) (β := ν) rfl, if_pos rfl]
  calc estado (opM (μ, μ) * z) = estado (opM (μ, ν) * opM (ν, μ) * z) := by rw [h1]
    _ = estado ((opM (μ, ν) * z) * opM (ν, μ)) := by
        rw [mul_assoc, hA (ν, μ) hl.symm, ← mul_assoc]
    _ = estado (opM (ν, μ) * (opM (μ, ν) * z)) := traco (mul_mem (opM_mem _) hz) hl.symm
    _ = estado (opM (ν, ν) * z) := by rw [← mul_assoc, h2]

/-- `2^{|μ|} ω(S_μS_μ* z) = ω(z)`. -/
theorem diagonal_valor : ∀ (n : ℕ) (μ : List Bool), μ.length = n →
    (2 : ℂ) ^ n * estado (opM (μ, μ) * z) = estado z := by
  intro n
  induction n with
  | zero =>
    intro μ hμ
    cases μ with
    | nil => rw [opM_um, one_mul, pow_zero, one_mul]
    | cons b μ => simp at hμ
  | succ n ih =>
    intro μ hμ
    have hρ : (List.replicate n false).length = n := List.length_replicate
    have e0 := diagonal_igual hz hA (μ := μ) (ν := List.replicate n false ++ [false])
      (by simp [hμ])
    have e1 := diagonal_igual hz hA (μ := μ) (ν := List.replicate n false ++ [true])
      (by simp [hμ])
    have hs : estado (opM (List.replicate n false, List.replicate n false) * z) =
        estado (opM (List.replicate n false ++ [false], List.replicate n false ++ [false]) * z) +
        estado (opM (List.replicate n false ++ [true], List.replicate n false ++ [true]) * z) := by
      rw [opM_diag_soma (List.replicate n false), add_mul]
      simp only [estado, add_apply, inner_add_right]
    have h := ih (List.replicate n false) hρ
    rw [hs, ← e0, ← e1] at h
    rw [pow_succ]
    linear_combination h

/-- `2^{|μ|} ω(S_νS_μ* z) = [ν = μ] ω(z)` para `|μ| = |ν|`. -/
theorem formula {μ ν : List Bool} (hl : μ.length = ν.length) :
    (2 : ℂ) ^ μ.length * estado (opM (ν, μ) * z) = if ν = μ then estado z else 0 := by
  rw [fora_da_diagonal hz hA hl.symm]
  split_ifs
  · exact diagonal_valor hz hA μ.length μ rfl
  · rw [mul_zero]

end Nucleo

theorem inner_vec_z (z : HGNS →L[ℂ] HGNS) (μ ν : List Bool) :
    ⟪vec (μ, ν), z vacuo⟫_ℂ = estado (opM (ν, μ) * z) := by
  rw [← opM_vacuo, ← ContinuousLinearMap.adjoint_inner_right,
    ← ContinuousLinearMap.star_eq_adjoint, star_opM]
  rfl

theorem comuta_um : ComutaComNucleo (1 : HGNS →L[ℂ] HGNS) := fun _ _ => by
  rw [one_mul, mul_one]

/-- ★★★★ O NÚCLEO TEM COMUTANTE RELATIVO TRIVIAL NO CENTRALIZADOR: se `z ∈ M` é fixo pelo
    calibre e comuta com todo `S_μS_ν*` de `|μ| = |ν|`, então `z = ω(z)·1`. -/
theorem o_nucleo_e_trivial {z : HGNS →L[ℂ] HGNS} (hz : z ∈ M) (hU : ∀ t, U t * z = z * U t)
    (hA : ComutaComNucleo z) : z = estado z • 1 := by
  have hfix : ∀ t, U t (z vacuo) = calF t 0 • z vacuo := fun t => by
    rw [calF_zero, one_smul]
    show (U t * z) vacuo = z vacuo
    rw [hU t]
    show z (U t vacuo) = z vacuo
    rw [U_vacuo]
  have hfixΩ : ∀ t, U t vacuo = calF t 0 • vacuo := fun t => by
    rw [calF_zero, one_smul, U_vacuo]
  have hv : z vacuo = estado z • vacuo := by
    apply ext_vec_inner
    rintro ⟨μ, ν⟩
    rw [inner_smul_right]
    by_cases hl : μ.length = ν.length
    · have e1 := formula hz hA hl
      have e2 := formula (one_mem M) comuta_um hl
      have h1 : ⟪vec (μ, ν), vacuo⟫_ℂ = estado (opM (ν, μ) * 1) := inner_vec_z 1 μ ν
      rw [inner_vec_z, h1]
      apply mul_left_cancel₀ (pow_ne_zero μ.length (two_ne_zero : (2 : ℂ) ≠ 0))
      rw [e1, mul_left_comm, e2, estado_um]
      split_ifs <;> simp
    · have hm : lag (μ, ν) ≠ 0 := by
        unfold lag
        simp only
        omega
      rw [componente_de_autovetor hfix hm, componente_de_autovetor hfixΩ hm, mul_zero]
  have hmem : z - estado z • (1 : HGNS →L[ℂ] HGNS) ∈ M :=
    sub_mem hz (M.toStarSubalgebra.smul_mem (one_mem _) (estado z))
  have h0 : (z - estado z • (1 : HGNS →L[ℂ] HGNS)) vacuo = 0 := by
    show z vacuo - estado z • vacuo = 0
    rw [hv, sub_self]
  exact sub_eq_zero.mp (o_vacuo_e_separador hmem h0)

/-- ★★★★ O CENTRALIZADOR É UM FATOR: o centro de `M_ω` é `ℂ·1`. -/
theorem o_centralizador_e_fator {z : HGNS →L[ℂ] HGNS} (hz : Centralizador z)
    (hc : ∀ a, Centralizador a → a * z = z * a) : z = estado z • 1 :=
  o_nucleo_e_trivial hz.1 (comuta_U hz) (fun _ hm => hc _ (opM_centralizador hm))

/-! ## 5. A ligação: `e M_ω f ≠ 0` -/

/-- Os vetores `b f ξ`, com `b ∈ M_ω`. -/
noncomputable def geradoresK (f : HGNS →L[ℂ] HGNS) : Set HGNS :=
  {v | ∃ b, Centralizador b ∧ ∃ ξ, v = b (f ξ)}

/-- O fecho de `M_ω f H`. -/
noncomputable abbrev K (f : HGNS →L[ℂ] HGNS) : Submodule ℂ HGNS :=
  (Submodule.span ℂ (geradoresK f)).topologicalClosure

theorem gerador_mem (f : HGNS →L[ℂ] HGNS) {v : HGNS} (hv : v ∈ geradoresK f) : v ∈ K f :=
  Submodule.le_topologicalClosure _ (Submodule.subset_span hv)

theorem K_invariante (f : HGNS →L[ℂ] HGNS) {T : HGNS →L[ℂ] HGNS}
    (hT : ∀ v ∈ geradoresK f, T v ∈ K f) : ∀ u ∈ K f, T u ∈ K f := by
  have h : K f ≤ (K f).comap (T : HGNS →ₗ[ℂ] HGNS) := by
    apply Submodule.topologicalClosure_minimal
    · rw [Submodule.span_le]
      exact fun v hv => hT v hv
    · exact (Submodule.isClosed_topologicalClosure _).preimage T.continuous
  exact fun u hu => h hu

theorem K_anula (f : HGNS →L[ℂ] HGNS) {e : HGNS →L[ℂ] HGNS}
    (h : ∀ v ∈ geradoresK f, e v = 0) : ∀ u ∈ K f, e u = 0 := by
  have hle : K f ≤ LinearMap.ker (e : HGNS →ₗ[ℂ] HGNS) := by
    apply Submodule.topologicalClosure_minimal
    · rw [Submodule.span_le]
      exact fun v hv => h v hv
    · exact ContinuousLinearMap.isClosed_ker e
  exact fun u hu => hle hu

/-- ★★★★ LIGAÇÃO: se `f ∈ M_ω` e `e` não são nulos, existe `b ∈ M_ω` com `e b f ≠ 0`. -/
theorem ligacao {e f : HGNS →L[ℂ] HGNS} (hf : Centralizador f) (hf0 : f ≠ 0) (he0 : e ≠ 0) :
    ∃ b, Centralizador b ∧ e * b * f ≠ 0 := by
  by_contra hno
  push Not at hno
  set p := (K f).starProjection with hp
  have comuta : ∀ T : HGNS →L[ℂ] HGNS, (∀ v ∈ geradoresK f, T v ∈ K f) →
      (∀ v ∈ geradoresK f, star T v ∈ K f) → T * p = p * T := by
    intro T h1 h2
    apply comuta_com_a_projecao (K f) T (K_invariante f h1)
    rw [← ContinuousLinearMap.star_eq_adjoint]
    exact K_invariante f h2
  have gerComuta : ∀ y : HGNS →L[ℂ] HGNS, (∀ b, Centralizador b → b * y = y * b) →
      ∀ v ∈ geradoresK f, y v ∈ K f := by
    rintro y hy _ ⟨b, hb, ξ, rfl⟩
    have h1 : b (y (f ξ)) = y (b (f ξ)) :=
      congrArg (fun X : HGNS →L[ℂ] HGNS => X (f ξ)) (hy b hb)
    have h2 : f (y ξ) = y (f ξ) := congrArg (fun X : HGNS →L[ℂ] HGNS => X ξ) (hy f hf)
    exact gerador_mem f ⟨b, hb, y ξ, by rw [h2, h1]⟩
  have gerCentral : ∀ a, Centralizador a → ∀ v ∈ geradoresK f, a v ∈ K f := by
    rintro a ha _ ⟨b, hb, ξ, rfl⟩
    exact gerador_mem f ⟨a * b, centralizador_mul ha hb, ξ, rfl⟩
  -- `p ∈ M`: comuta com `M′`
  have hpM : p ∈ M := by
    have hP : p ∈ Set.centralizer (M.commutant : Set (HGNS →L[ℂ] HGNS)) := by
      rw [Set.mem_centralizer_iff]
      intro y hy
      have hy' : ∀ b, Centralizador b → b * y = y * b := fun b hb =>
        (VonNeumannAlgebra.mem_commutant_iff.mp hy) b hb.1
      have hys : ∀ b, Centralizador b → b * star y = star y * b := fun b hb =>
        (VonNeumannAlgebra.mem_commutant_iff.mp (star_mem hy)) b hb.1
      exact comuta y (gerComuta y hy') (gerComuta (star y) hys)
    rw [VonNeumannAlgebra.coe_commutant, M.centralizer_centralizer] at hP
    exact hP
  -- `p` comuta com o calibre
  have hpU : ∀ t, U t * p = p * U t := fun t => by
    apply comuta (U t) (gerComuta (U t) (fun b hb => (comuta_U hb t).symm))
    rw [U_unitario]
    exact gerComuta (U (-t)) (fun b hb => (comuta_U hb (-t)).symm)
  -- `p` comuta com o núcleo
  have hpA : ComutaComNucleo p := fun m hm =>
    comuta (opM m) (gerCentral _ (opM_centralizador hm))
      (gerCentral _ (centralizador_star (opM_centralizador hm)))
  have hc := o_nucleo_e_trivial hpM hpU hpA
  have hfK : ∀ ξ, f ξ ∈ K f := fun ξ => gerador_mem f ⟨1, centralizador_um, ξ, rfl⟩
  have hpf : ∀ ξ, p (f ξ) = f ξ := fun ξ => Submodule.starProjection_eq_self_iff.mpr (hfK ξ)
  have hc1 : estado p = 1 := by
    by_contra hne
    apply hf0
    ext ξ
    have h := hpf ξ
    rw [hc] at h
    change estado p • f ξ = f ξ at h
    have h' : (estado p - 1) • f ξ = 0 := by
      rw [sub_smul, one_smul]
      exact sub_eq_zero.mpr h
    exact (smul_eq_zero.mp h').resolve_left (sub_ne_zero.mpr hne)
  have hp1 : p = 1 := by
    rw [hc, hc1, one_smul]
  apply he0
  ext u
  have hu : u ∈ K f := by
    have h := (K f).starProjection_apply_mem u
    rw [← hp, hp1] at h
    exact h
  refine K_anula f (e := e) ?_ u hu
  rintro _ ⟨b, hb, ξ, rfl⟩
  show (e * b * f) ξ = 0
  rw [hno b hb]
  rfl

/-! ## 6. Todo projetor do centralizador vê todos os graus -/

theorem isometria_Sw (n : ℕ) :
    star (Sw (List.replicate n false)) * Sw (List.replicate n false) = 1 := by
  rw [iso_comp _ _ rfl, if_pos rfl]

theorem grau_replicate (n : ℕ) : Grau n (Sw (List.replicate n false)) := by
  have h := grau_Sw (List.replicate n false)
  rwa [List.length_replicate] at h

/-- ★★★★ TODO ELEMENTO NÃO NULO DO CENTRALIZADOR VÊ TODOS OS GRAUS: para `e ∈ M_ω`, `e ≠ 0`,
    e todo `k ∈ ℤ`, existe `x ∈ M_k` com `e x e ≠ 0`. -/
theorem todo_grau {e : HGNS →L[ℂ] HGNS} (he : Centralizador e) (he0 : e ≠ 0) (k : ℤ) :
    ∃ x, Grau k x ∧ e * x * e ≠ 0 := by
  obtain ⟨n, rfl | rfl⟩ := Int.eq_nat_or_neg k
  all_goals
    have hs := grau_replicate n
    have hss := isometria_Sw n
    have hf : Centralizador (Sw (List.replicate n false) * e * star (Sw (List.replicate n false)))
        := by
      rw [centralizador_iff] at he ⊢
      have h := grau_mul (grau_mul hs he) (grau_star hs)
      rwa [add_zero, add_neg_cancel] at h
    have hf0 : Sw (List.replicate n false) * e * star (Sw (List.replicate n false)) ≠ 0 := by
      intro h0
      apply he0
      calc e = star (Sw (List.replicate n false)) * Sw (List.replicate n false) * e *
            (star (Sw (List.replicate n false)) * Sw (List.replicate n false)) := by
            rw [hss, one_mul, mul_one]
        _ = star (Sw (List.replicate n false)) *
            (Sw (List.replicate n false) * e * star (Sw (List.replicate n false))) *
            Sw (List.replicate n false) := by simp only [mul_assoc]
        _ = 0 := by rw [h0, mul_zero, zero_mul]
  · obtain ⟨b, hb, hb0⟩ := ligacao hf hf0 he0
    refine ⟨b * Sw (List.replicate n false), ?_, ?_⟩
    · have h := grau_mul (centralizador_iff.mp hb) hs
      rwa [zero_add] at h
    · intro h
      apply hb0
      calc e * b * (Sw (List.replicate n false) * e * star (Sw (List.replicate n false)))
          = (e * (b * Sw (List.replicate n false)) * e) * star (Sw (List.replicate n false)) := by
            simp only [mul_assoc]
        _ = 0 := by rw [h, zero_mul]
  · obtain ⟨b, hb, hb0⟩ := ligacao he he0 hf0
    refine ⟨star (Sw (List.replicate n false)) * b, ?_, ?_⟩
    · have h := grau_mul (grau_star hs) (centralizador_iff.mp hb)
      rwa [add_zero] at h
    · intro h
      apply hb0
      calc Sw (List.replicate n false) * e * star (Sw (List.replicate n false)) * b * e
          = Sw (List.replicate n false) * (e * (star (Sw (List.replicate n false)) * b) * e) := by
            simp only [mul_assoc]
        _ = 0 := by rw [h, mul_zero]

/-! ## 7. O espectro de Connes -/

/-- O espectro de Arveson do grupo modular restrito a `eMe`, em unidades de `ln 2` (a ação é
    periódica, de período `2π/ln 2`): os graus `k` com `e M_k e ≠ 0`. -/
def espectroReduzido (e : HGNS →L[ℂ] HGNS) : Set ℤ := {k | ∃ x, Grau k x ∧ e * x * e ≠ 0}

/-- O espectro de Arveson do grupo modular `σ^ω`. -/
noncomputable def espectroDeArveson : Set ℤ := espectroReduzido 1

/-- ★ O ESPECTRO DE CONNES `Γ(σ^ω)`: a interseção dos espectros reduzidos sobre os projetores
    não nulos do centralizador. -/
def espectroDeConnes : Set ℤ :=
  {k | ∀ e : HGNS →L[ℂ] HGNS, Centralizador e → e * e = e → star e = e → e ≠ 0 →
    k ∈ espectroReduzido e}

/-- ★★★★ O ESPECTRO DE CONNES É O ESPECTRO INTEIRO: `Γ(σ^ω) = Sp(σ^ω) = ℤ·ln 2`. -/
theorem o_espectro_de_connes : espectroDeConnes = Set.univ ∧ espectroDeArveson = Set.univ := by
  constructor
  · ext k
    simp only [Set.mem_univ, iff_true]
    intro e he _ _ he0
    exact todo_grau he he0 k
  · ext k
    simp only [Set.mem_univ, iff_true]
    have h10 : (1 : HGNS →L[ℂ] HGNS) ≠ 0 := fun h =>
      vec_ne_zero ([], []) (congrArg (fun T : HGNS →L[ℂ] HGNS => T vacuo) h)
    obtain ⟨x, hx, hx0⟩ := todo_grau centralizador_um h10 k
    exact ⟨x, hx, hx0⟩

/-- O invariante `{0} ∪ exp Γ`, lido nos autovalores `2^{−k}` de `Δ` (`grau_e_autovetor`). -/
def invarianteDeConnes : Set ℂ := {0} ∪ {z | ∃ k ∈ espectroDeConnes, z = potDois (-k)}

/-- ★★★★ `{0} ∪ exp Γ(σ^ω) = Sp(Δ) = {0} ∪ {2ᵏ}`. -/
theorem o_invariante_e_o_espectro_modular : invarianteDeConnes = espectroModular := by
  rw [o_espectro_modular_de_cuntz, invarianteDeConnes, o_espectro_de_connes.1]
  ext z
  simp only [Set.mem_union, Set.mem_singleton_iff, Set.mem_setOf_eq, Set.mem_univ, true_and,
    Set.mem_range]
  constructor
  · rintro (h | ⟨k, rfl⟩)
    · exact Or.inl h
    · exact Or.inr ⟨-k, rfl⟩
  · rintro (h | ⟨k, rfl⟩)
    · exact Or.inl h
    · exact Or.inr ⟨-k, by rw [neg_neg]⟩

/-! ## 8. A parede que sobra: o teorema geral de Connes -/

/-- A igualdade `S = {0} ∪ exp Γ(σ^ω)`, para um conjunto `S ⊆ ℂ`. Leitura: `S = S(M)`, com o
    teorema de Connes para um fator de tipo III, `S(M) = {0} ∪ exp Γ(M)` e `Γ(M) = Γ(σ^φ)` para
    QUALQUER estado normal fiel `φ`, aqui com `φ = ω` [KNOWN: Connes, 1973, cap. 3]. A independência
    de `φ` é o cociclo de Radon–Nikodym `(Dψ : Dφ)_t`, que pede Tomita para cada `ψ`, fora da
    Mathlib; `S(M)` não é tipado [OPEN]. -/
def HipoteseDeConnesGeral (S : Set ℂ) : Prop := S = invarianteDeConnes

/-- A hipótese de `OTomitaDeCuntz`, própria do par `(M, ω)`, sai da geral. -/
theorem hipotese_de_connes_da_geral (S : Set ℂ) (h : HipoteseDeConnesGeral S) :
    HipoteseDeConnes S := by
  unfold HipoteseDeConnes
  rw [← o_invariante_e_o_espectro_modular]
  exact h

/-- Para um conjunto `S ⊆ ℂ` com `S = {0} ∪ exp Γ(σ^ω)`: `S = {0} ∪ {2ᵏ}` e, para `q ∈ (0, 1)`,
    `S ∖ {0} = {qᵏ} ⇔ q = 1/2` [REAL]. Com `S = S(M)` e o teorema de Connes, é o tipo III_½ de `M`;
    `S(M)` não é tipado [OPEN]. -/
theorem o_tipo_III_meio_dado_connes_geral (S : Set ℂ) (hS : HipoteseDeConnesGeral S) :
    S = {0} ∪ Set.range potDois ∧
    ∀ q : ℝ, 0 < q → q < 1 →
      (S \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2) :=
  o_tipo_III_meio_dado_connes S (hipotese_de_connes_da_geral S hS)

/-- ★★★★ O CENTRALIZADOR DE CUNTZ E O ESPECTRO DE CONNES, SEM CONDIÇÃO:
    (i) o centro do centralizador `M_ω` é trivial;
    (ii) todo `e ∈ M_ω` não nulo vê todos os graus;
    (iii) `Γ(σ^ω) = Sp(σ^ω) = ℤ·ln 2`;
    (iv) `{0} ∪ exp Γ(σ^ω) = Sp(Δ) = {0} ∪ {2ᵏ}`. -/
theorem o_centralizador_de_cuntz :
    (∀ z, Centralizador z → (∀ a, Centralizador a → a * z = z * a) → z = estado z • 1) ∧
    (∀ e, Centralizador e → e ≠ 0 → ∀ k : ℤ, ∃ x, Grau k x ∧ e * x * e ≠ 0) ∧
    espectroDeConnes = Set.univ ∧ espectroDeArveson = Set.univ ∧
    invarianteDeConnes = {0} ∪ Set.range potDois :=
  ⟨fun _ hz hc => o_centralizador_e_fator hz hc, fun _ he he0 k => todo_grau he he0 k,
    o_espectro_de_connes.1, o_espectro_de_connes.2,
    o_invariante_e_o_espectro_modular.trans o_espectro_modular_de_cuntz⟩

end TGLExt.OCentralizadorDeCuntz
