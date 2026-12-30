import TGLExt.OInvarianteDeConnesDeCuntz

/-!
# O cociclo no centralizador: todo estado `ω(k* · k)` com `k` no centralizador `M_ω` tem
# auto-operadores aproximados de toda razão `2ʲ` (o deslocamento de Cuntz `ρⁿ`)

Sobre `OInvarianteDeConnesDeCuntz`, em que `HipoteseDoCociclo` é a hipótese nomeada e os
auto-operadores aproximados valem no vácuo, nos estados com `k S_{μ₀} = c S_{μ₀}`, na órbita
unitária e pelas isometrias do comutante (`ACotaDoCocicloNoResolvente` lê a hipótese no
resolvente). Este módulo prova-os em todo o centralizador `M_ω`.

## A ideia (sem cociclo, sem `Δ_ψ^{it}`)

* O deslocamento de Cuntz `ρ(z) = S₀ z S₀* + S₁ z S₁*` é um `*`-endomorfismo unital de `M`
  (`rho_mul`, `star_rho`, `rho_one`) que preserva o grau do calibre (`grau_rho`), e
  `ρⁿ(z)` COMUTA com todo monômio `S_γ S_δ*` com `|γ| = |δ| ≤ n` (`rho_iter_comuta`).
* `x_n = ρⁿ(S_α)` é isometria de grau `|α|`, auto-operador EXATO do vácuo de razão `2^{−|α|}`
  (`adjunto_do_grau`, para todo elemento de grau fixo, não só monômios).
* O ESPELHO: para `x` de grau `j`, `xΩ = x♮Ω` com `x♮ = d_j⁻¹ · J x* J ∈ M′`
  (`star_do_grau`, `espelho_vacuo`); logo `[x, k]Ω = (x − x♮)(kΩ)` para todo `k ∈ M`
  (`comutador_no_vacuo`): o comutador só depende do VETOR `kΩ`.
* `x_n − x_n♮` anula os vetores `S_γS_δ*Ω`, `|γ| = |δ| ≤ n`, e é uniformemente limitado; por
  densidade, `(x_n − x_n♮)η → 0` para todo `η` do autoespaço `H₀ = ran P₀` (`anula_no_autoespaco`).
* O DESVIO (quadro geral): se `x` é auto-operador exato de `ξ₀` e `ξ = kξ₀`, o defeito de `x`
  no estado de `ξ` é medido por `‖[x, k]ξ₀‖` e `‖[x*, k]ξ₀‖` (`o_desvio`).

## O que se prova

* ★★★★★ `o_cociclo_no_centralizador`: se `k ∈ M` e `kΩ ∈ H₀` (`kΩ ≠ 0`), o estado de `kΩ`
  tem, para todo `j ∈ ℤ` e todo `ε > 0`, um auto-operador aproximado de razão `2ʲ`.
* ★★★★★ `a_parede_vale_em_todo_o_centralizador`: o mesmo para `ξ = w u k Ω` com `k` no
  centralizador `M_ω` (`k ≠ 0`), `u ∈ M` unitário, `w ∈ M′` isometria; e
  `{0} ∪ {2ᵏ} ⊆ Sp(Δ_ψ)` para todos esses estados `ψ = ω(k* u* · u k)`.
* ★★★★ `a_parede_do_cociclo_fica_fora_do_centralizador`: a `HipoteseDoCociclo` equivale à
  `HipoteseDoCocicloForaDoCentralizador`, a mesma afirmação só para os vetores fiéis que NÃO
  se escrevem `w u k Ω` com `k ∈ M_ω`.
* ★★★★ `o_tipo_III_meio_dada_a_parede_fora`: com ela, `S(M) = {0} ∪ {2ᵏ}` e `λ = 1/2`.

[OPEN]: `HipoteseDoCocicloForaDoCentralizador`, os vetores fiéis que não se escrevem `w u k Ω`
com `k ∈ M_ω`; o transporte para eles é o cociclo de Connes [KNOWN: Connes, 1973], não tipado.
O tipo III_½ é a leitura de `S(M) = {0} ∪ {2ᵏ}` na classificação de Connes [KNOWN: Connes, 1973];
o tipo não é tipado. `AFronteira` não é tocada: [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OCocicloNoCentralizador

open TGLExt.OTipoIIIDeCuntz TGLExt.OFechoDeVonNeumann
open TGLExt.OEstadoKMSDeCuntz hiding diag
open TGLExt.OGNSDeCuntz hiding P P_vec
open TGLExt.OFatorDeCuntz TGLExt.OCalculoDoCalibre
open TGLExt.OVacuoSeparadorDeCuntz TGLExt.OConjugacaoModularDeCuntz TGLExt.OTomitaDeCuntz
open TGLExt.OCentralizadorDeCuntz TGLExt.OTomitaDeCadaEstado TGLExt.OInvarianteDeConnesDeCuntz
open scoped InnerProductSpace ComplexOrder

/-! ## 1. O desvio, no quadro geral -/

section Geral

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [CompleteSpace E]
variable (A : VonNeumannAlgebra E)

/-- ★★★★ O DESVIO: se `x` é auto-operador EXATO de razão `l` para `ξ₀` e `k ∈ A`, então no
    estado de `ξ = kξ₀` o defeito de `x` é medido pelos comutadores `[x*, k]ξ₀` e `[x, k]ξ₀`. -/
theorem o_desvio {ξ0 : E} {x k : E →L[ℂ] E} (hk : k ∈ A) {l : ℝ}
    (h : (star x ξ0, (l : ℂ) • x ξ0) ∈ grafoAdj A ξ0) {y : E →L[ℂ] E} (hy : y ∈ A) :
    ‖⟪star y (k ξ0), star x (k ξ0)⟫_ℂ - (l : ℂ) * ⟪x (k ξ0), y (k ξ0)⟫_ℂ‖ ≤
      ‖star y (k ξ0)‖ * ‖(star x * k - k * star x) ξ0‖ +
        |l| * (‖(x * k - k * x) ξ0‖ * ‖y (k ξ0)‖) := by
  have e : ⟪star (star k * y * k) ξ0, star x ξ0⟫_ℂ =
      ⟪(l : ℂ) • x ξ0, (star k * y * k) ξ0⟫_ℂ :=
    h (star k * y * k) (mul_mem (mul_mem (star_mem hk) hy) hk)
  have s : star (star k * y * k) = star k * star y * k := by
    simp only [star_mul, star_star, mul_assoc]
  rw [s] at e
  have a3 : (star k * star y * k) ξ0 = star k (star y (k ξ0)) := rfl
  have a4 : (star k * y * k) ξ0 = star k (y (k ξ0)) := rfl
  rw [a3, a4, inner_star_esq k, inner_star_dir k, map_smul, inner_smul_left,
    Complex.conj_ofReal] at e
  have h1 : star x (k ξ0) = k (star x ξ0) + (star x * k - k * star x) ξ0 := by
    rw [sub_apply]
    show star x (k ξ0) = k (star x ξ0) + (star x (k ξ0) - k (star x ξ0))
    abel
  have h2 : x (k ξ0) = k (x ξ0) + (x * k - k * x) ξ0 := by
    rw [sub_apply]
    show x (k ξ0) = k (x ξ0) + (x (k ξ0) - k (x ξ0))
    abel
  have key : ⟪star y (k ξ0), star x (k ξ0)⟫_ℂ - (l : ℂ) * ⟪x (k ξ0), y (k ξ0)⟫_ℂ =
      ⟪star y (k ξ0), (star x * k - k * star x) ξ0⟫_ℂ -
        (l : ℂ) * ⟪(x * k - k * x) ξ0, y (k ξ0)⟫_ℂ := by
    rw [h1, h2, inner_add_right, inner_add_left, e]
    ring
  rw [key]
  calc _ ≤ ‖⟪star y (k ξ0), (star x * k - k * star x) ξ0⟫_ℂ‖ +
        ‖(l : ℂ) * ⟪(x * k - k * x) ξ0, y (k ξ0)⟫_ℂ‖ := norm_sub_le _ _
    _ ≤ _ := by
      rw [norm_mul, Complex.norm_real, Real.norm_eq_abs]
      exact add_le_add (norm_inner_le_norm _ _)
        (mul_le_mul_of_nonneg_left (norm_inner_le_norm _ _) (abs_nonneg l))

/-- ★★★ DO DESVIO AO AUTO-OPERADOR: um `x` com defeito `δ` e `δ ≤ ε‖xξ‖`, normalizado, é
    auto-operador aproximado de erro `ε`. -/
theorem autooperador_do_desvio {ξ : E} {x : E →L[ℂ] E} (hx : x ∈ A) {l ε δ : ℝ}
    (hpos : 0 < ‖x ξ‖)
    (hδ : ∀ y ∈ A, ‖⟪star y ξ, star x ξ⟫_ℂ - (l : ℂ) * ⟪x ξ, y ξ⟫_ℂ‖ ≤
      δ * (‖y ξ‖ + ‖star y ξ‖))
    (hδε : δ ≤ ε * ‖x ξ‖) :
    AutooperadorAproximado A ξ l ε (((‖x ξ‖⁻¹ : ℝ) : ℂ) • x) := by
  have hc0 : 0 < ‖x ξ‖⁻¹ := inv_pos.mpr hpos
  refine ⟨A.toStarSubalgebra.smul_mem hx _, ?_, fun y hy => ?_⟩
  · show ‖((‖x ξ‖⁻¹ : ℝ) : ℂ) • x ξ‖ = 1
    rw [norm_smul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hc0,
      inv_mul_cancel₀ hpos.ne']
  · have e1 : star (((‖x ξ‖⁻¹ : ℝ) : ℂ) • x) = ((‖x ξ‖⁻¹ : ℝ) : ℂ) • star x := by
      rw [star_smul, Complex.star_def, Complex.conj_ofReal]
    rw [e1]
    show ‖⟪star y ξ, ((‖x ξ‖⁻¹ : ℝ) : ℂ) • star x ξ⟫_ℂ -
        (l : ℂ) * ⟪((‖x ξ‖⁻¹ : ℝ) : ℂ) • x ξ, y ξ⟫_ℂ‖ ≤ ε * (‖y ξ‖ + ‖star y ξ‖)
    rw [inner_smul_right, inner_smul_left, Complex.conj_ofReal]
    have e2 : ((‖x ξ‖⁻¹ : ℝ) : ℂ) * ⟪star y ξ, star x ξ⟫_ℂ -
        (l : ℂ) * (((‖x ξ‖⁻¹ : ℝ) : ℂ) * ⟪x ξ, y ξ⟫_ℂ) =
        ((‖x ξ‖⁻¹ : ℝ) : ℂ) * (⟪star y ξ, star x ξ⟫_ℂ - (l : ℂ) * ⟪x ξ, y ξ⟫_ℂ) := by ring
    rw [e2, norm_mul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos hc0]
    have hy' := hδ y hy
    have hn : 0 ≤ ‖y ξ‖ + ‖star y ξ‖ := by positivity
    have hδc : δ * ‖x ξ‖⁻¹ ≤ ε := by
      rw [← div_eq_mul_inv, div_le_iff₀ hpos]
      exact hδε
    calc ‖x ξ‖⁻¹ * ‖⟪star y ξ, star x ξ⟫_ℂ - (l : ℂ) * ⟪x ξ, y ξ⟫_ℂ‖ ≤
          ‖x ξ‖⁻¹ * (δ * (‖y ξ‖ + ‖star y ξ‖)) := mul_le_mul_of_nonneg_left hy' hc0.le
      _ = (δ * ‖x ξ‖⁻¹) * (‖y ξ‖ + ‖star y ξ‖) := by ring
      _ ≤ ε * (‖y ξ‖ + ‖star y ξ‖) := mul_le_mul_of_nonneg_right hδc hn

/-- O adjunto de uma isometria é contração. -/
theorem contracao_da_coisometria {u : E →L[ℂ] E} (h : star u * u = 1) (w : E) :
    ‖star u w‖ ≤ ‖w‖ := by
  have h1 : ‖star u w‖ ^ 2 = RCLike.re ⟪w, u (star u w)⟫_ℂ := by
    rw [← inner_self_eq_norm_sq (𝕜 := ℂ), inner_star_esq]
  have h2 : RCLike.re ⟪w, u (star u w)⟫_ℂ ≤ ‖w‖ * ‖u (star u w)‖ := re_inner_le_norm _ _
  rw [norma_da_isometria h] at h2
  nlinarith [norm_nonneg (star u w), norm_nonneg w]

end Geral

/-! ## 2. O grau: auto-operador exato do vácuo e o espelho no comutante -/

/-- ★★★ Para `x` de grau `j`: `x*Ω = d_j · J(xΩ)`. -/
theorem star_do_grau {j : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau j x) :
    star x vacuo = ((dR j : ℝ) : ℂ) • J (x vacuo) := by
  obtain ⟨η, h1, h2⟩ := tomita_M hx.1
  have hP : P j (x vacuo) = x vacuo := grau_no_autoespaco hx
  have hη : P j η = η := by
    apply T_injetivo
    have e : T (P j η) = P j (T η) :=
      congrArg (fun X : HGNS →L[ℂ] HGNS => X η) (diag_comuta_P limT j)
    rw [e, h1, hP]
  have hT : T η = ((tR j : ℝ) : ℂ) • η := diag_autoespaco limT hη
  have hB : B η = ((bR j : ℝ) : ℂ) • η := diag_autoespaco limB hη
  rw [← h2, ← h1, hB, hT, J_smul, J_smul, Complex.conj_ofReal, Complex.conj_ofReal, smul_smul,
    ← Complex.ofReal_mul, bR]

/-- ★★★★ TODO ELEMENTO DE GRAU `j` É AUTO-OPERADOR EXATO DO VÁCUO, de razão `2^{−j}`:
    `(x*Ω, 2^{−j} xΩ)` está no gráfico de `S*` (não só os monômios). -/
theorem adjunto_do_grau {j : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau j x) :
    (star x vacuo, (((2 : ℝ) ^ (-j) : ℝ) : ℂ) • x vacuo) ∈ grafoAdj M vacuo := by
  intro y hy
  obtain ⟨η0, h1, h2⟩ := tomita_M hy
  have hP : P j (x vacuo) = x vacuo := grau_no_autoespaco hx
  have hBx : B (x vacuo) = ((bR j : ℝ) : ℂ) • x vacuo := diag_autoespaco limB hP
  have hTx : T (x vacuo) = ((tR j : ℝ) : ℂ) • x vacuo := diag_autoespaco limT hP
  show ⟪star y vacuo, star x vacuo⟫_ℂ = ⟪(((2 : ℝ) ^ (-j) : ℝ) : ℂ) • x vacuo, y vacuo⟫_ℂ
  rw [← h2, ← h1, star_do_grau hx, inner_smul_right, inner_J, inner_smul_left,
    Complex.conj_ofReal, ← inner_B, ← inner_T, hBx, hTx, inner_smul_left, inner_smul_left,
    Complex.conj_ofReal, Complex.conj_ofReal]
  have key : dR j * bR j = (2 : ℝ) ^ (-j) * tR j := by
    rw [bR, ← mul_assoc, dR_quadrado]
  have key' : ((dR j : ℝ) : ℂ) * ((bR j : ℝ) : ℂ) =
      (((2 : ℝ) ^ (-j) : ℝ) : ℂ) * ((tR j : ℝ) : ℂ) := by
    rw [← Complex.ofReal_mul, ← Complex.ofReal_mul, key]
  rw [← mul_assoc, ← mul_assoc, key']

/-- O ESPELHO de `x` de grau `j`: `x♮ = d_j⁻¹ · J x* J`. -/
noncomputable def espelho (j : ℤ) (x : HGNS →L[ℂ] HGNS) : HGNS →L[ℂ] HGNS :=
  (((dR j)⁻¹ : ℝ) : ℂ) • conjJ (star x)

theorem espelho_comutante (j : ℤ) {x : HGNS →L[ℂ] HGNS} (hx : x ∈ M) :
    espelho j x ∈ M.commutant :=
  M.commutant.toStarSubalgebra.smul_mem (J_M_J_no_comutante (star_mem hx)) _

/-- ★★★ `x♮ Ω = x Ω`: o vetor de `x` é o de um operador do comutante. -/
theorem espelho_vacuo {j : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau j x) :
    espelho j x vacuo = x vacuo := by
  show (((dR j)⁻¹ : ℝ) : ℂ) • J (star x (J vacuo)) = x vacuo
  rw [J_vacuo, star_do_grau hx, J_smul, Complex.conj_ofReal, J_J, smul_smul,
    ← Complex.ofReal_mul, inv_mul_cancel₀ (dR_pos j).ne', Complex.ofReal_one, one_smul]

theorem norma_do_espelho (j : ℤ) (x : HGNS →L[ℂ] HGNS) (w : HGNS) :
    ‖espelho j x w‖ = (dR j)⁻¹ * ‖star x (J w)‖ := by
  show ‖(((dR j)⁻¹ : ℝ) : ℂ) • J (star x (J w))‖ = _
  rw [norm_smul, Complex.norm_real, Real.norm_eq_abs, abs_of_pos (inv_pos.mpr (dR_pos j)),
    norm_J]

/-- ★★★★ O COMUTADOR SÓ DEPENDE DO VETOR: `[x, k]Ω = (x − x♮)(kΩ)` para todo `k ∈ M`. -/
theorem comutador_no_vacuo {j : ℤ} {x k : HGNS →L[ℂ] HGNS} (hx : Grau j x) (hk : k ∈ M) :
    (x * k - k * x) vacuo = (x - espelho j x) (k vacuo) := by
  have hc : k * espelho j x = espelho j x * k :=
    (VonNeumannAlgebra.mem_commutant_iff.mp (espelho_comutante j hx.1)) k hk
  rw [sub_apply, sub_apply]
  show x (k vacuo) - k (x vacuo) = x (k vacuo) - espelho j x (k vacuo)
  congr 1
  rw [← espelho_vacuo hx]
  exact congrArg (fun X : HGNS →L[ℂ] HGNS => X vacuo) hc

/-- `x − x♮` anula `S_γS_δ*Ω` quando `x` comuta com `S_γS_δ*`. -/
theorem anula_vec {j : ℤ} {x : HGNS →L[ℂ] HGNS} (hx : Grau j x) {m : Mono}
    (hc : x * opM m = opM m * x) : (x - espelho j x) (vec m) = 0 := by
  have hc' : opM m * espelho j x = espelho j x * opM m :=
    (VonNeumannAlgebra.mem_commutant_iff.mp (espelho_comutante j hx.1)) (opM m) (opM_mem m)
  rw [← opM_vacuo, sub_apply]
  have e1 : x (opM m vacuo) = opM m (x vacuo) :=
    congrArg (fun X : HGNS →L[ℂ] HGNS => X vacuo) hc
  have e2 : espelho j x (opM m vacuo) = opM m (espelho j x vacuo) :=
    (congrArg (fun X : HGNS →L[ℂ] HGNS => X vacuo) hc').symm
  rw [e1, e2, espelho_vacuo hx, sub_self]

/-! ## 3. O deslocamento de Cuntz -/

/-- O deslocamento `ρ(z) = S₀ z S₀* + S₁ z S₁*`. -/
noncomputable def rho (z : HGNS →L[ℂ] HGNS) : HGNS →L[ℂ] HGNS :=
  S false * z * star (S false) + S true * z * star (S true)

theorem Sstar_S_mul (c d : Bool) (X : HGNS →L[ℂ] HGNS) :
    star (S c) * (S d * X) = if c = d then X else 0 := by
  rw [← mul_assoc, cuntz_iso]
  split_ifs <;> simp

theorem rho_S (z : HGNS →L[ℂ] HGNS) (b : Bool) : rho z * S b = S b * z := by
  unfold rho
  simp only [add_mul, mul_assoc, cuntz_iso]
  cases b <;> simp

theorem rho_mul (a b : HGNS →L[ℂ] HGNS) : rho a * rho b = rho (a * b) := by
  unfold rho
  simp only [add_mul, mul_add, mul_assoc, Sstar_S_mul]
  simp

theorem rho_one : rho 1 = 1 := by
  unfold rho
  simp only [mul_one]
  exact cuntz_soma

theorem star_rho (z : HGNS →L[ℂ] HGNS) : star (rho z) = rho (star z) := by
  unfold rho
  simp only [star_add, star_mul, star_star, mul_assoc]

theorem rho_mem {z : HGNS →L[ℂ] HGNS} (hz : z ∈ M) : rho z ∈ M :=
  add_mem (mul_mem (mul_mem (S_mem _) hz) (star_mem (S_mem _)))
    (mul_mem (mul_mem (S_mem _) hz) (star_mem (S_mem _)))

theorem grau_add {j : ℤ} {a b : HGNS →L[ℂ] HGNS} (ha : Grau j a) (hb : Grau j b) :
    Grau j (a + b) :=
  ⟨add_mem ha.1 hb.1, fun t => by rw [mul_add, ha.2 t, hb.2 t, add_mul, smul_add]⟩

theorem grau_conj {j : ℤ} {z : HGNS →L[ℂ] HGNS} (hz : Grau j z) (b : Bool) :
    Grau j (S b * z * star (S b)) := by
  have h := grau_mul (grau_mul (grau_S b) hz) (grau_star (grau_S b))
  have e : (1 : ℤ) + j + -1 = j := by ring
  rw [e] at h
  exact h

/-- ★★★ O deslocamento preserva o grau do calibre. -/
theorem grau_rho {j : ℤ} {z : HGNS →L[ℂ] HGNS} (hz : Grau j z) : Grau j (rho z) :=
  grau_add (grau_conj hz false) (grau_conj hz true)

theorem grau_rho_iter {j : ℤ} {z : HGNS →L[ℂ] HGNS} (hz : Grau j z) :
    ∀ n : ℕ, Grau j (rho^[n] z)
  | 0 => hz
  | n + 1 => by
    rw [Function.iterate_succ_apply']
    exact grau_rho (grau_rho_iter hz n)

theorem star_rho_iter (z : HGNS →L[ℂ] HGNS) : ∀ n : ℕ, star (rho^[n] z) = rho^[n] (star z)
  | 0 => rfl
  | n + 1 => by
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', star_rho, star_rho_iter z n]

theorem rho_iter_mul (a b : HGNS →L[ℂ] HGNS) :
    ∀ n : ℕ, rho^[n] a * rho^[n] b = rho^[n] (a * b)
  | 0 => rfl
  | n + 1 => by
    rw [Function.iterate_succ_apply', Function.iterate_succ_apply', Function.iterate_succ_apply',
      rho_mul, rho_iter_mul a b n]

/-- ★★★ `ρⁿ(S_α)` é isometria. -/
theorem isometria_rho_iter (α : List Bool) (n : ℕ) :
    star (rho^[n] (Sw α)) * rho^[n] (Sw α) = 1 := by
  rw [star_rho_iter, rho_iter_mul]
  have h := iso_comp α α rfl
  rw [if_pos rfl] at h
  rw [h]
  exact Function.iterate_fixed rho_one n

theorem rho_iter_S (w : HGNS →L[ℂ] HGNS) :
    ∀ γ : List Bool, rho^[γ.length] w * Sw γ = Sw γ * w
  | [] => by
    show w * (1 : HGNS →L[ℂ] HGNS) = 1 * w
    rw [mul_one, one_mul]
  | b :: γ => by
    show rho^[γ.length + 1] w * (S b * Sw γ) = (S b * Sw γ) * w
    rw [Function.iterate_succ_apply', ← mul_assoc, rho_S, mul_assoc, rho_iter_S w γ, ← mul_assoc]

theorem Sstar_rho_iter (w : HGNS →L[ℂ] HGNS) (δ : List Bool) :
    star (Sw δ) * rho^[δ.length] w = w * star (Sw δ) := by
  have h := congrArg star (rho_iter_S (star w) δ)
  rw [star_mul, star_mul, star_rho_iter, star_star] at h
  exact h

/-- ★★★★ `ρⁿ(z)` COMUTA com todo monômio do centralizador `S_γS_δ*`, `|γ| = |δ| ≤ n`. -/
theorem rho_iter_comuta (z : HGNS →L[ℂ] HGNS) {n : ℕ} {m : Mono}
    (hl : m.1.length = m.2.length) (hn : m.1.length ≤ n) :
    rho^[n] z * opM m = opM m * rho^[n] z := by
  obtain ⟨d, rfl⟩ : ∃ d, n = m.1.length + d := ⟨n - m.1.length, by omega⟩
  rw [Function.iterate_add_apply]
  unfold opM
  rw [← mul_assoc, rho_iter_S (rho^[d] z) m.1, mul_assoc, mul_assoc, hl,
    Sstar_rho_iter (rho^[d] z) m.2]

theorem lag_zero_iff (m : Mono) : lag m = 0 ↔ m.1.length = m.2.length := by
  unfold lag
  omega

/-- A comutação com os monômios de grau `0` passa ao adjunto. -/
theorem comuta_star {x : HGNS →L[ℂ] HGNS} {n : ℕ}
    (h : ∀ m : Mono, lag m = 0 → m.1.length ≤ n → x * opM m = opM m * x)
    (m : Mono) (hm : lag m = 0) (hn : m.1.length ≤ n) :
    star x * opM m = opM m * star x := by
  have hl : m.1.length = m.2.length := (lag_zero_iff m).mp hm
  have ht : lag ((m.2, m.1) : Mono) = 0 := (lag_zero_iff _).mpr hl.symm
  have e := congrArg star (h (m.2, m.1) ht (by simp only; omega))
  rw [star_mul, star_mul, star_opM] at e
  exact e.symm

/-! ## 4. A densidade no autoespaço `H₀` -/

theorem contracao_P (k : ℤ) (u : HGNS) : ‖P k u‖ ≤ ‖u‖ := by
  have hidem : P k (P k u) = P k u := congrArg (fun X : HGNS →L[ℂ] HGNS => X u) (P_idem k)
  have h1 : ‖P k u‖ ^ 2 = RCLike.re ⟪u, P k u⟫_ℂ := by
    rw [← inner_self_eq_norm_sq (𝕜 := ℂ), inner_P, hidem]
  have h2 : RCLike.re ⟪u, P k u⟫_ℂ ≤ ‖u‖ * ‖P k u‖ := re_inner_le_norm _ _
  nlinarith [norm_nonneg (P k u), norm_nonneg u]

/-- Num vetor de suporte finito, `Y_n` anula `P₀(emb q)` a partir de algum `N`. -/
theorem anula_no_finito (Y : ℕ → HGNS →L[ℂ] HGNS)
    (hY : ∀ n (m : Mono), lag m = 0 → m.1.length ≤ n → Y n (vec m) = 0) (q : Mono →₀ ℂ) :
    ∃ N : ℕ, ∀ n, N ≤ n → Y n (P 0 (emb q)) = 0 := by
  induction q using Finsupp.induction_linear with
  | zero => exact ⟨0, fun n _ => by rw [emb_zero, map_zero, map_zero]⟩
  | add f g hf hg =>
    obtain ⟨N1, h1⟩ := hf
    obtain ⟨N2, h2⟩ := hg
    exact ⟨max N1 N2, fun n hn => by
      rw [emb_add, map_add, map_add, h1 n (le_of_max_le_left hn), h2 n (le_of_max_le_right hn),
        add_zero]⟩
  | single m a =>
    refine ⟨m.1.length, fun n hn => ?_⟩
    have e : emb (Finsupp.single m a) = a • vec m := by
      show emb (Finsupp.single m a) = a • emb (Finsupp.single m 1)
      rw [← emb_smul, Finsupp.smul_single_one]
    rw [e, map_smul, P_vec, map_smul]
    split_ifs with h
    · rw [hY n m h hn, smul_zero]
    · rw [map_zero, smul_zero]

/-- ★★★★ A DENSIDADE: se `Y_n` anula os monômios de grau `0` de tamanho `≤ n` e é
    uniformemente limitado, `Y_n η → 0` para todo `η ∈ H₀`. -/
theorem anula_no_autoespaco (Y : ℕ → HGNS →L[ℂ] HGNS)
    (hY : ∀ n (m : Mono), lag m = 0 → m.1.length ≤ n → Y n (vec m) = 0)
    {C : ℝ} (hC0 : 0 ≤ C) (hC : ∀ n w, ‖Y n w‖ ≤ C * ‖w‖) {η : HGNS} (hη : P 0 η = η)
    {δ : ℝ} (hδ : 0 < δ) :
    ∃ N : ℕ, ∀ n, N ≤ n → ‖Y n η‖ ≤ δ := by
  obtain ⟨_, ⟨q, rfl⟩, hq⟩ := emb_denso.exists_dist_lt η (show 0 < δ / (C + 1) by positivity)
  rw [dist_eq_norm] at hq
  obtain ⟨N, hN⟩ := anula_no_finito Y hY q
  refine ⟨N, fun n hn => ?_⟩
  have e : η = P 0 (η - emb q) + P 0 (emb q) := by
    rw [map_sub, hη, sub_add_cancel]
  rw [e, map_add, hN n hn, add_zero]
  calc ‖Y n (P 0 (η - emb q))‖ ≤ C * ‖P 0 (η - emb q)‖ := hC n _
    _ ≤ C * ‖η - emb q‖ := mul_le_mul_of_nonneg_left (contracao_P 0 _) hC0
    _ ≤ C * (δ / (C + 1)) := mul_le_mul_of_nonneg_left hq.le hC0
    _ ≤ δ := by
      rw [mul_div_assoc', div_le_iff₀ (by positivity)]
      nlinarith

/-! ## 5. A máquina -/

/-- ★★★★★ A MÁQUINA: uma sequência `X_n` de grau `g`, uniformemente limitada (com o adjunto),
    comutando com os monômios de grau `0` de tamanho `≤ n`, e com `‖X_n w‖ + ‖(X_n − X_n♮)w‖`
    limitado por baixo, dá auto-operadores aproximados de razão `2^{−g}` a todo estado `kΩ`
    com `kΩ ∈ H₀`. -/
theorem maquina {g : ℤ} (X : ℕ → HGNS →L[ℂ] HGNS) (hX : ∀ n, Grau g (X n))
    (hcomm : ∀ n (m : Mono), lag m = 0 → m.1.length ≤ n → X n * opM m = opM m * X n)
    {C : ℝ} (hC0 : 0 ≤ C) (hC : ∀ n w, ‖X n w‖ ≤ C * ‖w‖ ∧ ‖star (X n) w‖ ≤ C * ‖w‖)
    {c0 : ℝ} (hc0 : 0 < c0)
    (hlow : ∀ n w, c0 * ‖w‖ ≤ ‖X n w‖ + ‖(X n - espelho g (X n)) w‖)
    {k : HGNS →L[ℂ] HGNS} (hk : k ∈ M) (hk0 : P 0 (k vacuo) = k vacuo) (hne : k vacuo ≠ 0)
    {ε : ℝ} (hε : 0 < ε) :
    ∃ x, AutooperadorAproximado M (k vacuo) ((2 : ℝ) ^ (-g)) ε x := by
  set ξ := k vacuo with hξ
  have hν : 0 < ‖ξ‖ := norm_pos_iff.mpr hne
  set l : ℝ := (2 : ℝ) ^ (-g) with hl
  have hl0 : 0 < l := zpow_pos two_pos _
  set C' : ℝ := C + ((dR g)⁻¹ + (dR (-g))⁻¹) * C with hC'
  have hdg : 0 < (dR g)⁻¹ := inv_pos.mpr (dR_pos g)
  have hdg' : 0 < (dR (-g))⁻¹ := inv_pos.mpr (dR_pos (-g))
  have hC'0 : 0 ≤ C' := by positivity
  -- os dois defeitos
  have hY : ∀ n (m : Mono), lag m = 0 → m.1.length ≤ n →
      (X n - espelho g (X n)) (vec m) = 0 :=
    fun n m hm hn => anula_vec (hX n) (hcomm n m hm hn)
  have hY' : ∀ n (m : Mono), lag m = 0 → m.1.length ≤ n →
      (star (X n) - espelho (-g) (star (X n))) (vec m) = 0 :=
    fun n m hm hn => anula_vec (grau_star (hX n)) (comuta_star (hcomm n) m hm hn)
  have hYC : ∀ n w, ‖(X n - espelho g (X n)) w‖ ≤ C' * ‖w‖ := fun n w => by
    rw [sub_apply]
    have h1 := (hC n w).1
    have h2 : ‖espelho g (X n) w‖ ≤ (dR g)⁻¹ * (C * ‖w‖) := by
      rw [norma_do_espelho]
      have := (hC n (J w)).2
      rw [norm_J] at this
      exact mul_le_mul_of_nonneg_left this hdg.le
    calc ‖X n w - espelho g (X n) w‖ ≤ ‖X n w‖ + ‖espelho g (X n) w‖ := norm_sub_le _ _
      _ ≤ C * ‖w‖ + (dR g)⁻¹ * (C * ‖w‖) := add_le_add h1 h2
      _ ≤ C' * ‖w‖ := by
        rw [hC']
        have : 0 ≤ (dR (-g))⁻¹ * C * ‖w‖ := by positivity
        nlinarith
  have hYC' : ∀ n w, ‖(star (X n) - espelho (-g) (star (X n))) w‖ ≤ C' * ‖w‖ := fun n w => by
    rw [sub_apply]
    have h1 := (hC n w).2
    have h2 : ‖espelho (-g) (star (X n)) w‖ ≤ (dR (-g))⁻¹ * (C * ‖w‖) := by
      rw [norma_do_espelho, star_star]
      have := (hC n (J w)).1
      rw [norm_J] at this
      exact mul_le_mul_of_nonneg_left this hdg'.le
    calc ‖star (X n) w - espelho (-g) (star (X n)) w‖ ≤
          ‖star (X n) w‖ + ‖espelho (-g) (star (X n)) w‖ := norm_sub_le _ _
      _ ≤ C * ‖w‖ + (dR (-g))⁻¹ * (C * ‖w‖) := add_le_add h1 h2
      _ ≤ C' * ‖w‖ := by
        rw [hC']
        have : 0 ≤ (dR g)⁻¹ * C * ‖w‖ := by positivity
        nlinarith
  -- a escolha de δ
  set δ : ℝ := min (c0 * ‖ξ‖ / 2) (ε * (c0 * ‖ξ‖ / 2) / (1 + l)) with hδ
  have hδ0 : 0 < δ := lt_min (by positivity) (by positivity)
  obtain ⟨N1, hN1⟩ := anula_no_autoespaco _ hY hC'0 hYC hk0 hδ0
  obtain ⟨N2, hN2⟩ := anula_no_autoespaco _ hY' hC'0 hYC' hk0 hδ0
  set n := max N1 N2
  have hc2 : ‖(X n * k - k * X n) vacuo‖ ≤ δ := by
    rw [comutador_no_vacuo (hX n) hk]
    exact hN1 n (le_max_left _ _)
  have hc1 : ‖(star (X n) * k - k * star (X n)) vacuo‖ ≤ δ := by
    rw [comutador_no_vacuo (grau_star (hX n)) hk]
    exact hN2 n (le_max_right _ _)
  -- a cota de baixo
  have hlow' : c0 * ‖ξ‖ / 2 ≤ ‖X n ξ‖ := by
    have h := hlow n ξ
    have h' : ‖(X n - espelho g (X n)) ξ‖ ≤ δ := hN1 n (le_max_left _ _)
    have hδ1 : δ ≤ c0 * ‖ξ‖ / 2 := min_le_left _ _
    linarith
  have hpos : 0 < ‖X n ξ‖ := lt_of_lt_of_le (by positivity) hlow'
  have hadj : (star (X n) vacuo, (l : ℂ) • X n vacuo) ∈ grafoAdj M vacuo := adjunto_do_grau (hX n)
  refine ⟨_, autooperador_do_desvio M (hX n).1 (δ := (1 + l) * δ) hpos (fun y hy => ?_) ?_⟩
  · have h := o_desvio M hk hadj hy
    rw [abs_of_pos hl0] at h
    have hn1 : 0 ≤ ‖star y ξ‖ := norm_nonneg _
    have hn2 : 0 ≤ ‖y ξ‖ := norm_nonneg _
    calc _ ≤ ‖star y ξ‖ * ‖(star (X n) * k - k * star (X n)) vacuo‖ +
          l * (‖(X n * k - k * X n) vacuo‖ * ‖y ξ‖) := h
      _ ≤ ‖star y ξ‖ * δ + l * (δ * ‖y ξ‖) := by
          gcongr
      _ ≤ (1 + l) * δ * (‖y ξ‖ + ‖star y ξ‖) := by
          nlinarith [mul_nonneg hl0.le (mul_nonneg hδ0.le hn1), mul_nonneg hδ0.le hn2]
  · have hδ2 : δ ≤ ε * (c0 * ‖ξ‖ / 2) / (1 + l) := min_le_right _ _
    have h1l : 0 < 1 + l := by linarith
    calc (1 + l) * δ ≤ (1 + l) * (ε * (c0 * ‖ξ‖ / 2) / (1 + l)) :=
          mul_le_mul_of_nonneg_left hδ2 h1l.le
      _ = ε * (c0 * ‖ξ‖ / 2) := by field_simp
      _ ≤ ε * ‖X n ξ‖ := mul_le_mul_of_nonneg_left hlow' hε.le

/-! ## 6. O cociclo no centralizador -/

theorem grau_palavra (a : ℕ) : Grau (a : ℤ) (Sw (List.replicate a false)) := by
  have h := grau_Sw (List.replicate a false)
  rwa [List.length_replicate] at h

/-- ★★★★★ O COCICLO NO CENTRALIZADOR: se `k ∈ M` e `kΩ ∈ H₀` (o autoespaço de grau `0`,
    isto é, `Δ_ω(kΩ) = kΩ`), `kΩ ≠ 0`, então o estado de `kΩ` tem, para todo `j ∈ ℤ` e todo
    `ε > 0`, um auto-operador aproximado de razão `2ʲ`: `ρⁿ(S₀ʲ)*` (`j ≥ 0`) ou `ρⁿ(S₀^{−j})`
    (`j ≤ 0`), normalizado, com `n` grande. -/
theorem o_cociclo_no_centralizador {k : HGNS →L[ℂ] HGNS} (hk : k ∈ M)
    (hk0 : P 0 (k vacuo) = k vacuo) (hne : k vacuo ≠ 0) (j : ℤ) (ε : ℝ) (hε : 0 < ε) :
    ∃ x, AutooperadorAproximado M (k vacuo) ((2 : ℝ) ^ j) ε x := by
  obtain ⟨a, rfl | rfl⟩ := Int.eq_nat_or_neg j
  · -- razão 2ᵃ: as coisometrias ρⁿ(S_α)*, de grau −a
    have hg : ∀ n, Grau (-(a : ℤ)) (star (rho^[n] (Sw (List.replicate a false)))) :=
      fun n => grau_star (grau_rho_iter (grau_palavra a) n)
    have h := maquina (g := -(a : ℤ)) (fun n => star (rho^[n] (Sw (List.replicate a false))))
      hg (fun n m hm hn => comuta_star (fun m' hm' hn' =>
        rho_iter_comuta _ ((lag_zero_iff m').mp hm') hn') m hm hn)
      zero_le_one
      (fun n w => ⟨by rw [one_mul]; exact contracao_da_coisometria (isometria_rho_iter _ n) w, by
        rw [star_star, norma_da_isometria (isometria_rho_iter _ n), one_mul]⟩)
      (inv_pos.mpr (dR_pos (-(a : ℤ))))
      (fun n w => by
        have e : espelho (-(a : ℤ)) (star (rho^[n] (Sw (List.replicate a false)))) w =
            star (rho^[n] (Sw (List.replicate a false))) w -
              (star (rho^[n] (Sw (List.replicate a false))) -
                espelho (-(a : ℤ)) (star (rho^[n] (Sw (List.replicate a false))))) w := by
          rw [sub_apply]
          abel
        have hn := norma_do_espelho (-(a : ℤ)) (star (rho^[n] (Sw (List.replicate a false)))) w
        rw [star_star, norma_da_isometria (isometria_rho_iter _ n), norm_J] at hn
        rw [← hn, e]
        exact norm_sub_le _ _)
      hk hk0 hne hε
    rw [neg_neg] at h
    exact h
  · -- razão 2^{−a}: as isometrias ρⁿ(S_α), de grau a
    exact maquina (g := (a : ℤ)) (fun n => rho^[n] (Sw (List.replicate a false)))
      (fun n => grau_rho_iter (grau_palavra a) n)
      (fun n m hm hn => rho_iter_comuta _ ((lag_zero_iff m).mp hm) hn)
      zero_le_one
      (fun n w => ⟨by rw [norma_da_isometria (isometria_rho_iter _ n), one_mul],
        by rw [one_mul]; exact contracao_da_coisometria (isometria_rho_iter _ n) w⟩)
      one_pos
      (fun n w => by
        rw [norma_da_isometria (isometria_rho_iter _ n), one_mul]
        exact le_add_of_nonneg_right (norm_nonneg _))
      hk hk0 hne hε

/-- ★★★★★ A PAREDE VALE EM TODO O CENTRALIZADOR: para `k` no centralizador `M_ω`, `k ≠ 0`,
    `u ∈ M` unitário e `w ∈ M′` isometria, o estado de `ξ = w u k Ω`, isto é
    `ψ = ω(k* u* · u k)`, tem auto-operadores aproximados de toda razão `2ʲ`; logo
    `{0} ∪ {2ᵏ} ⊆ Sp(Δ_ψ)`. -/
theorem a_parede_vale_em_todo_o_centralizador {k u w : HGNS →L[ℂ] HGNS} (hk : Centralizador k)
    (hk0 : k ≠ 0) (hu : u ∈ M) (hu1 : star u * u = 1) (hu2 : u * star u = 1)
    (hw : w ∈ M.commutant) (hw1 : star w * w = 1) :
    (∀ j : ℤ, ∀ ε : ℝ, 0 < ε →
      ∃ x, AutooperadorAproximado M (w (u (k vacuo))) ((2 : ℝ) ^ j) ε x) ∧
    {0} ∪ Set.range potDois ⊆ espectroDe M (w (u (k vacuo))) := by
  have hkv : k vacuo ≠ 0 := fun h0 => hk0 (separador_vacuo k hk.1 h0)
  have hP : P 0 (k vacuo) = k vacuo := grau_no_autoespaco (centralizador_iff.mp hk)
  have hA : ∀ j : ℤ, ∀ ε : ℝ, 0 < ε →
      ∃ x, AutooperadorAproximado M (w (u (k vacuo))) ((2 : ℝ) ^ j) ε x := by
    intro j ε hε
    obtain ⟨x, hx⟩ := o_cociclo_no_centralizador hk.1 hP hkv j ε hε
    exact ⟨_, autooperador_pelo_comutante M hw hw1 (autooperador_transportado M hu hu1 hu2 hx)⟩
  have hxi : w (u (k vacuo)) ≠ 0 := by
    intro h0
    apply hkv
    have n1 := norma_da_isometria hw1 (u (k vacuo))
    have n2 := norma_da_isometria hu1 (k vacuo)
    rw [h0, norm_zero] at n1
    rw [← norm_eq_zero, ← n2, ← n1]
  refine ⟨hA, ?_⟩
  rintro z (h0 | ⟨j, rfl⟩)
  · rw [Set.mem_singleton_iff] at h0
    subst h0
    exact zero_em_todo_estado hxi
  · exact o_criterio_dos_autooperadores M (hA j)

/-! ## 7. A hipótese fora do centralizador -/

/-- Os vetores da família do centralizador: `ξ = w u k Ω`, `k ∈ M_ω`, `u ∈ M` unitário,
    `w ∈ M′` isometria (os estados `ω(k* u* · u k)`). -/
def NoCentralizador (ξ : HGNS) : Prop :=
  ∃ w u k : HGNS →L[ℂ] HGNS, w ∈ M.commutant ∧ star w * w = 1 ∧ u ∈ M ∧
    star u * u = 1 ∧ u * star u = 1 ∧ Centralizador k ∧ ξ = w (u (k vacuo))

/-- PAREDE [OPEN], como hipótese: a `HipoteseDoCociclo` só para os vetores fiéis FORA da
    família do centralizador. -/
def HipoteseDoCocicloForaDoCentralizador : Prop :=
  ∀ ξ : HGNS, Ciclico M ξ → Separador M ξ → ¬ NoCentralizador ξ →
    ∀ k : ℤ, ∀ ε : ℝ, 0 < ε → ∃ x, AutooperadorAproximado M ξ ((2 : ℝ) ^ k) ε x

/-- ★★★★ A PAREDE DO COCICLO FICA FORA DO CENTRALIZADOR: `HipoteseDoCociclo` equivale à
    mesma afirmação restrita aos vetores fiéis fora da família `NoCentralizador`. -/
theorem a_parede_do_cociclo_fica_fora_do_centralizador :
    HipoteseDoCociclo ↔ HipoteseDoCocicloForaDoCentralizador := by
  constructor
  · intro h ξ hc hs _
    exact h ξ hc hs
  · intro h ξ hc hs
    by_cases hN : NoCentralizador ξ
    · obtain ⟨w, u, k, hw, hw1, hu, hu1, hu2, hk, rfl⟩ := hN
      have hξ : w (u (k vacuo)) ≠ 0 := nao_nulo M hs vacuo_ne
      have hk0 : k ≠ 0 := by
        rintro rfl
        apply hξ
        rw [zero_apply, map_zero, map_zero]
      exact (a_parede_vale_em_todo_o_centralizador hk hk0 hu hu1 hu2 hw hw1).1
    · exact h ξ hc hs hN

/-- ★★★★ O INVARIANTE DADA A HIPÓTESE FORA DO CENTRALIZADOR: `S(M) = {0} ∪ {2ᵏ}`, e o único
    `q ∈ (0, 1)` cujas potências inteiras são `S(M)` sem o `0` é `1/2` (tipo III_½ na
    classificação de Connes [KNOWN: Connes, 1973]; o tipo não é tipado). -/
theorem o_tipo_III_meio_dada_a_parede_fora (h : HipoteseDoCocicloForaDoCentralizador) :
    invarianteS M = {0} ∪ Set.range potDois ∧
    ∀ q : ℝ, 0 < q → q < 1 →
      (invarianteS M \ {0} = Set.range (fun k : ℤ => ((q ^ k : ℝ) : ℂ)) ↔ q = 1 / 2) :=
  o_tipo_III_meio_dado_o_cociclo (a_parede_do_cociclo_fica_fora_do_centralizador.mpr h)

/-- ★★★★★ O COCICLO NO CENTRALIZADOR, EM SÍNTESE:
    (i) todo elemento de grau `j` é auto-operador exato do vácuo, de razão `2^{−j}`;
    (ii) `ρⁿ(S_α)` é isometria que comuta com os monômios de grau `0` de tamanho `≤ n`;
    (iii) todo estado `ω(k* u* · u k)` com `k ∈ M_ω` tem auto-operadores de toda razão `2ʲ`;
    (iv) a `HipoteseDoCociclo` equivale à hipótese fora do centralizador, e esta dá
    `S(M) = {0} ∪ {2ᵏ}`. -/
theorem o_cociclo_no_centralizador_em_sintese :
    (∀ j : ℤ, ∀ x : HGNS →L[ℂ] HGNS, Grau j x →
      (star x vacuo, (((2 : ℝ) ^ (-j) : ℝ) : ℂ) • x vacuo) ∈ grafoAdj M vacuo) ∧
    (∀ (α : List Bool) (n : ℕ), star (rho^[n] (Sw α)) * rho^[n] (Sw α) = 1 ∧
      ∀ m : Mono, lag m = 0 → m.1.length ≤ n →
        rho^[n] (Sw α) * opM m = opM m * rho^[n] (Sw α)) ∧
    (∀ k u w : HGNS →L[ℂ] HGNS, Centralizador k → k ≠ 0 → u ∈ M → star u * u = 1 →
      u * star u = 1 → w ∈ M.commutant → star w * w = 1 →
      {0} ∪ Set.range potDois ⊆ espectroDe M (w (u (k vacuo)))) ∧
    (HipoteseDoCociclo ↔ HipoteseDoCocicloForaDoCentralizador) ∧
    (HipoteseDoCocicloForaDoCentralizador → invarianteS M = {0} ∪ Set.range potDois) :=
  ⟨fun _ _ hx => adjunto_do_grau hx,
   fun α n => ⟨isometria_rho_iter α n,
     fun m hm hn => rho_iter_comuta _ ((lag_zero_iff m).mp hm) hn⟩,
   fun _ _ _ hk hk0 hu hu1 hu2 hw hw1 =>
     (a_parede_vale_em_todo_o_centralizador hk hk0 hu hu1 hu2 hw hw1).2,
   a_parede_do_cociclo_fica_fora_do_centralizador,
   fun h => (o_tipo_III_meio_dada_a_parede_fora h).1⟩

end TGLExt.OCocicloNoCentralizador
