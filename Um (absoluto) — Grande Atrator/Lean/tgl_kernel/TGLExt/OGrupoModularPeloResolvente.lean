import TGLExt.AFronteiraEODominio
import Mathlib.Analysis.CStarAlgebra.ContinuousLinearMap
import Mathlib.Analysis.CStarAlgebra.ContinuousFunctionalCalculus.Basic
import Mathlib.Analysis.CStarAlgebra.ContinuousFunctionalCalculus.Isometric
import Mathlib.Analysis.CStarAlgebra.ContinuousFunctionalCalculus.Instances
import Mathlib.Analysis.CStarAlgebra.Spectrum
import Mathlib.Analysis.Normed.Operator.Extend
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Bounds

/-!
# O grupo modular `Δ_ψ^{it}` de TODO estado fiel, construído PELO DOMÍNIO (o resolvente)

Continuação de `AFronteiraEODominio` («a fronteira é o espaço do domínio»). Em
`OTomitaDeCadaEstado` e `OInvarianteDeConnesDeCuntz` a parede do cociclo de Connes tinha um motivo
declarado: `(Dψ : Dω)_t = Δ_{ψ,ω}^{it} Δ_ω^{−it}` pede as potências imaginárias `Δ_ψ^{it}` de um
operador ILIMITADO (teorema de Stone, cálculo funcional ilimitado, fora da Mathlib).

Aqui `Δ_ψ^{it}` é construído SEM teorema espectral ilimitado, só pelo resolvente limitado
`R = (1 + Δ_ψ)⁻¹` e pelo cálculo funcional contínuo (limitado) da Mathlib:

* `Δ = R⁻¹ − 1`, logo `Δ^{it} = f_t(R)` com `f_t(r) = ((1 − r)/r)^{it}`. A função `f_t` não é
  contínua nas pontas `0` e `1` do espectro de `R` (lá moram `Δ = ∞` e `Δ = 0`), por isso
  `f_t(R)` não existe direto;
* a JANELA `g(r) = r(1 − r)` mata as duas pontas: `h_t = f_t · g` é contínua em `σ(R)`, e
  `h_t(R)` existe;
* `|f_t| = 1` dá `‖h_t(R) η‖ = ‖g(R) η‖`: a aplicação `g(R)η ↦ h_t(R)η` é uma isometria na
  imagem de `g(R)`, que é DENSA (`g(R) = R(1 − R)` é injetivo e auto-adjunto: `R` e `1 − R` não
  têm núcleo, `AFronteiraEODominio`); ela se estende a todo o espaço: é `U_t = Δ_ψ^{it}`.

## O que se prova (para toda álgebra de von Neumann e todo `ξ` cíclico e separador)

1. ★★★★ `o_grupo_na_janela`: `U_t (g(R) η) = h_t(R) η` (a definição pelo domínio).
2. ★★★★ `o_grupo_no_zero` (`U_0 = 1`) e `a_lei_do_grupo` (`U_{s+t} = U_s U_t`).
3. ★★★★ `o_grupo_e_unitario`: `U_t* U_t = 1 = U_t U_t*`, e `U_t* = U_{−t}`.
4. ★★★★ `continuidade_forte`: `t ↦ U_t v` é contínua (`‖h_t(R) − h_s(R)‖ ≤ 6|t − s|`, a janela
   segura o logaritmo: `cota_do_log`). É um grupo unitário fortemente contínuo a um parâmetro.
5. ★★★ `o_grupo_comuta_com_o_resolvente`: `U_t R = R U_t`.

O que isso faz com a parede: o motivo «falta `Δ_ψ^{it}`» deixa de existir; o grupo modular de
cada estado fiel está construído. O que resta do cociclo de Connes é o teorema de Tomita
(`U_t A U_t* = A`) e o cociclo em `A` (ver `ACotaDoCocicloNoResolvente`).
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OGrupoModularPeloResolvente

open TGLExt.OTomitaDeCadaEstado TGLExt.OFechoDeVonNeumann TGLExt.AFronteiraEODominio
open scoped InnerProductSpace
open Filter Topology

/-! ## 1. As funções: a fase, a janela e a fase na janela -/

/-- `log Δ` lido no resolvente: `log((1 − r)/r) = log|1 − r| − log|r|`. -/
noncomputable def logRazao (x : ℝ) : ℝ := Real.log |1 - x| - Real.log |x|

/-- A FASE `f_t(r) = ((1 − r)/r)^{it} = exp(i t log((1 − r)/r))`. -/
noncomputable def fase (t : ℝ) (z : ℂ) : ℂ := Complex.exp (((t * logRazao z.re : ℝ) : ℂ) * Complex.I)

/-- A JANELA `g(r) = r(1 − r)`: mata as duas pontas do espectro do resolvente. -/
def janela (z : ℂ) : ℂ := z * (1 - z)

/-- A fase na janela: `h_t = f_t · g`. -/
noncomputable def faseNaJanela (t : ℝ) (z : ℂ) : ℂ := fase t z * janela z

theorem norma_da_fase (t : ℝ) (z : ℂ) : ‖fase t z‖ = 1 := Complex.norm_exp_ofReal_mul_I _

theorem fase_zero (z : ℂ) : fase 0 z = 1 := by simp [fase]

theorem fase_add (s t : ℝ) (z : ℂ) : fase (s + t) z = fase s z * fase t z := by
  rw [fase, fase, fase, ← Complex.exp_add]
  congr 1
  push_cast
  ring

theorem estrela_da_fase (t : ℝ) (z : ℂ) : star (fase t z) = fase (-t) z := by
  rw [fase, fase, Complex.star_def, ← Complex.exp_conj]
  congr 1
  rw [map_mul, Complex.conj_ofReal, Complex.conj_I]
  push_cast
  ring

theorem fase_vezes_estrela (t : ℝ) (z : ℂ) : star (fase t z) * fase t z = 1 := by
  rw [estrela_da_fase, ← fase_add, neg_add_cancel, fase_zero]

theorem norma_na_janela (t : ℝ) (z : ℂ) : ‖faseNaJanela t z‖ = ‖janela z‖ := by
  rw [faseNaJanela, norm_mul, norma_da_fase, one_mul]

theorem janela_no_zero : faseNaJanela 0 = janela := by
  funext z
  rw [faseNaJanela, fase_zero, one_mul]

theorem janela_produto (s t : ℝ) (z : ℂ) :
    faseNaJanela s z * faseNaJanela t z = faseNaJanela (s + t) z * janela z := by
  rw [faseNaJanela, faseNaJanela, faseNaJanela, fase_add]
  ring

theorem janela_estrela (t : ℝ) (z : ℂ) :
    star (faseNaJanela t z) * faseNaJanela t z = star (janela z) * janela z := by
  rw [faseNaJanela, star_mul', mul_mul_mul_comm, fase_vezes_estrela, one_mul]

theorem continuous_janela : Continuous janela := by
  unfold janela
  fun_prop

/-- ★★★ A fase na janela é contínua em todo ponto real (as pontas `0` e `1` são mortas pela
    janela; fora delas o logaritmo é contínuo). -/
theorem continua_no_real (t : ℝ) {z : ℂ} (hz : z = (z.re : ℂ)) :
    ContinuousAt (faseNaJanela t) z := by
  by_cases hp : janela z = 0
  · have h0 : faseNaJanela t z = 0 := by rw [faseNaJanela, hp, mul_zero]
    rw [ContinuousAt, h0, tendsto_zero_iff_norm_tendsto_zero]
    simp_rw [norma_na_janela]
    have hj : Tendsto janela (𝓝 z) (𝓝 0) := by
      have := continuous_janela.tendsto z
      rwa [hp] at this
    simpa using hj.norm
  · have hz0 : z.re ≠ 0 := by
      intro h
      apply hp
      rw [hz, h]
      simp [janela]
    have hz1 : 1 - z.re ≠ 0 := by
      intro h
      apply hp
      have : z.re = 1 := by linarith
      rw [hz, this]
      simp [janela]
    have ha0 : |z.re| ≠ 0 := abs_ne_zero.mpr hz0
    have ha1 : |1 - z.re| ≠ 0 := abs_ne_zero.mpr hz1
    have hl : ContinuousAt (fun w : ℂ => logRazao w.re) z := by
      unfold logRazao
      have c1 : ContinuousAt (fun w : ℂ => Real.log |1 - w.re|) z :=
        ContinuousAt.log (f := fun w : ℂ => |1 - w.re|) (by fun_prop) ha1
      have c2 : ContinuousAt (fun w : ℂ => Real.log |w.re|) z :=
        ContinuousAt.log (f := fun w : ℂ => |w.re|) (by fun_prop) ha0
      exact c1.sub c2
    have hf : ContinuousAt (fase t) z := by
      unfold fase
      have : ContinuousAt (fun w : ℂ => ((t * logRazao w.re : ℝ) : ℂ)) z :=
        Complex.continuous_ofReal.continuousAt.comp (continuousAt_const.mul hl)
      exact Complex.continuous_exp.continuousAt.comp (this.mul continuousAt_const)
    exact hf.mul continuous_janela.continuousAt

/-- `|y log y| ≤ 2` para `0 ≤ y ≤ 2`. -/
theorem cota_ylogy {y : ℝ} (hy0 : 0 ≤ y) (hy : y ≤ 2) : |y * Real.log y| ≤ 2 := by
  rcases hy0.eq_or_lt with h | h
  · rw [← h]
    simp
  rcases le_or_gt y 1 with h1 | h1
  · have := Real.abs_log_mul_self_lt y h h1
    rw [mul_comm]
    linarith
  · have hl0 : 0 ≤ Real.log y := Real.log_nonneg h1.le
    have hl1 : Real.log y ≤ y - 1 := Real.log_le_sub_one_of_pos h
    rw [abs_of_nonneg (mul_nonneg hy0 hl0)]
    nlinarith

/-- ★★★ A janela segura o logaritmo: `|r(1 − r) log((1 − r)/r)| ≤ 6` para `|r| ≤ 1`. -/
theorem cota_do_log {x : ℝ} (hx : |x| ≤ 1) : |x * (1 - x) * logRazao x| ≤ 6 := by
  unfold logRazao
  have hx' := abs_le.mp hx
  have h1x : |1 - x| ≤ 2 := abs_le.mpr ⟨by linarith, by linarith⟩
  set L1 := Real.log |1 - x| with hL1
  set L0 := Real.log |x| with hL0
  have e : x * (1 - x) * (L1 - L0) = x * ((1 - x) * L1) - (1 - x) * (x * L0) := by ring
  have a1 : abs ((1 - x) * L1) ≤ 2 := by
    have := cota_ylogy (abs_nonneg (1 - x)) h1x
    rw [abs_mul] at this ⊢
    rwa [abs_abs] at this
  have a2 : abs (x * L0) ≤ 2 := by
    have := cota_ylogy (abs_nonneg x) (by linarith)
    rw [abs_mul] at this ⊢
    rwa [abs_abs] at this
  rw [e]
  have t1 := norm_sub_le (x * ((1 - x) * L1)) ((1 - x) * (x * L0))
  simp only [Real.norm_eq_abs] at t1
  calc abs (x * ((1 - x) * L1) - (1 - x) * (x * L0))
      ≤ abs (x * ((1 - x) * L1)) + abs ((1 - x) * (x * L0)) := t1
    _ = abs x * abs ((1 - x) * L1) + abs (1 - x) * abs (x * L0) := by
        rw [abs_mul x ((1 - x) * L1), abs_mul (1 - x) (x * L0)]
    _ ≤ 1 * 2 + 2 * 2 := by gcongr
    _ = 6 := by norm_num

/-- ★★★ A fase na janela é lipschitziana em `t`, uniformemente em `|r| ≤ 1`. -/
theorem cota_da_diferenca (s t : ℝ) {x : ℝ} (hx : |x| ≤ 1) :
    ‖faseNaJanela t (x : ℂ) - faseNaJanela s (x : ℂ)‖ ≤ 6 * |t - s| := by
  have hf : fase t (x : ℂ) = fase s (x : ℂ) * fase (t - s) (x : ℂ) := by
    rw [← fase_add]
    congr 1
    ring
  have e1 : faseNaJanela t (x : ℂ) - faseNaJanela s (x : ℂ) =
      fase s (x : ℂ) * ((fase (t - s) (x : ℂ) - 1) * janela (x : ℂ)) := by
    rw [faseNaJanela, faseNaJanela, hf]
    ring
  have hj : ‖janela (x : ℂ)‖ = |x * (1 - x)| := by
    rw [janela, show (x : ℂ) * (1 - (x : ℂ)) = ((x * (1 - x) : ℝ) : ℂ) by push_cast; ring,
      Complex.norm_real, Real.norm_eq_abs]
  have hexp : ‖fase (t - s) (x : ℂ) - 1‖ ≤ |(t - s) * logRazao x| := by
    rw [fase, Complex.ofReal_re, mul_comm _ Complex.I]
    have := Real.norm_exp_I_mul_ofReal_sub_one_le (x := (t - s) * logRazao x)
    rwa [Real.norm_eq_abs] at this
  rw [e1, norm_mul, norma_da_fase, one_mul, norm_mul, hj]
  calc ‖fase (t - s) (x : ℂ) - 1‖ * |x * (1 - x)| ≤ |(t - s) * logRazao x| * |x * (1 - x)| :=
        mul_le_mul_of_nonneg_right hexp (abs_nonneg _)
    _ = |t - s| * |x * (1 - x) * logRazao x| := by
        rw [abs_mul, abs_mul (x * (1 - x))]
        ring
    _ ≤ |t - s| * 6 := mul_le_mul_of_nonneg_left (cota_do_log hx) (abs_nonneg _)
    _ = 6 * |t - s| := by ring

/-! ## 2. O resolvente e a janela -/

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E] [CompleteSpace E]

section Resolvente

variable (A : VonNeumannAlgebra E) (ξ : E)

instance normal_do_resolvente : IsStarNormal (resolvente A ξ) :=
  (o_resolvente_e_autoadjunto A ξ).isStarNormal

theorem espectro_real {z : ℂ} (hz : z ∈ spectrum ℂ (resolvente A ξ)) : z = (z.re : ℂ) :=
  (o_resolvente_e_autoadjunto A ξ).mem_spectrum_eq_re hz

theorem continua_no_espectro (t : ℝ) :
    ContinuousOn (faseNaJanela t) (spectrum ℂ (resolvente A ξ)) :=
  fun _ hz => (continua_no_real t (espectro_real A ξ hz)).continuousWithinAt

theorem janela_continua_no_espectro :
    ContinuousOn janela (spectrum ℂ (resolvente A ξ)) := continuous_janela.continuousOn

/-- O operador da janela `g(R)`. -/
noncomputable def opJanela : E →L[ℂ] E := cfc janela (resolvente A ξ)

/-- O operador da fase na janela `h_t(R)`. -/
noncomputable def opFase (t : ℝ) : E →L[ℂ] E := cfc (faseNaJanela t) (resolvente A ξ)

/-- `g(R) = R (1 − R)`. -/
theorem opJanela_eq : opJanela A ξ = resolvente A ξ * (1 - resolvente A ξ) := by
  rw [opJanela, show janela = fun z : ℂ => z * (1 - z) from rfl,
    cfc_mul (fun z : ℂ => z) (fun z : ℂ => 1 - z) (resolvente A ξ),
    cfc_sub (fun _ : ℂ => (1 : ℂ)) (fun z : ℂ => z) (resolvente A ξ), cfc_id' ℂ (resolvente A ξ),
    cfc_const_one ℂ (resolvente A ξ)]

theorem opJanela_zero (hc : Ciclico A ξ) (hs : Separador A ξ) {v : E}
    (h : opJanela A ξ v = 0) : v = 0 := by
  rw [opJanela_eq] at h
  have h1 : (1 - resolvente A ξ) v = 0 := o_resolvente_e_injetivo A hc hs h
  have h2 : resolvente A ξ v = v := by
    have : v - resolvente A ξ v = 0 := h1
    exact (sub_eq_zero.mp this).symm
  exact um_menos_o_resolvente_e_injetivo A hs h2

theorem opJanela_injetivo (hc : Ciclico A ξ) (hs : Separador A ξ) :
    Function.Injective (opJanela A ξ) := fun v w h =>
  sub_eq_zero.mp (opJanela_zero A ξ hc hs (by rw [map_sub, h, sub_self]))

theorem opJanela_autoadjunto : IsSelfAdjoint (opJanela A ξ) := by
  have hR := o_resolvente_e_autoadjunto A ξ
  rw [opJanela_eq, IsSelfAdjoint, star_mul, star_sub, star_one, hR.star_eq]
  noncomm_ring

/-- ★★★ Um operador auto-adjunto sem núcleo tem imagem densa. -/
theorem imagem_densa {T : E →L[ℂ] E} (hT : IsSelfAdjoint T) (hinj : ∀ v, T v = 0 → v = 0) :
    DenseRange T := by
  have hker : LinearMap.ker (T : E →ₗ[ℂ] E) = ⊥ := LinearMap.ker_eq_bot'.mpr hinj
  have ho : (LinearMap.range (T : E →ₗ[ℂ] E))ᗮ = ⊥ := by
    have e := ContinuousLinearMap.orthogonal_range T
    rw [← ContinuousLinearMap.star_eq_adjoint, hT.star_eq] at e
    rw [e]
    exact hker
  have hcl := Submodule.topologicalClosure_eq_top_iff.mpr ho
  have hd : Dense ((LinearMap.range (T : E →ₗ[ℂ] E) : Submodule ℂ E) : Set E) :=
    Submodule.dense_iff_topologicalClosure_eq_top.mpr hcl
  rw [DenseRange]
  convert hd using 1
  ext v
  simp

/-- Dois operadores contínuos que coincidem numa imagem densa são iguais. -/
theorem igual_no_denso {X Y T : E →L[ℂ] E} (hT : DenseRange T) (h : ∀ η, X (T η) = Y (T η)) :
    X = Y :=
  ContinuousLinearMap.coeFn_injective (hT.equalizer X.continuous Y.continuous (funext h))

/-- ★★★ A FASE NA JANELA PRESERVA A NORMA DA JANELA: `‖h_t(R) η‖ = ‖g(R) η‖` (porque
    `|f_t| = 1`). -/
theorem norma_da_fase_na_janela (t : ℝ) (η : E) :
    ‖opFase A ξ t η‖ = ‖opJanela A ξ η‖ := by
  have hc := continua_no_espectro A ξ t
  have hj := janela_continua_no_espectro A ξ
  have hcs : ContinuousOn (fun z => star (faseNaJanela t z)) (spectrum ℂ (resolvente A ξ)) :=
    Complex.continuous_conj.comp_continuousOn hc
  have hjs : ContinuousOn (fun z => star (janela z)) (spectrum ℂ (resolvente A ξ)) :=
    Complex.continuous_conj.comp_continuousOn hj
  have key : star (opFase A ξ t) * opFase A ξ t = star (opJanela A ξ) * opJanela A ξ := by
    rw [opFase, opJanela, ← cfc_star, ← cfc_star,
      ← cfc_mul (fun z => star (faseNaJanela t z)) (faseNaJanela t) _ hcs hc,
      ← cfc_mul (fun z => star (janela z)) janela _ hjs hj]
    congr 1
    funext z
    exact janela_estrela t z
  have q : ∀ X : E →L[ℂ] E, ‖X η‖ ^ 2 = Complex.re ⟪(star X * X) η, η⟫_ℂ := fun X => by
    rw [mul_apply_eq_comp, inner_star_esq]
    exact (inner_self_eq_norm_sq (𝕜 := ℂ) (X η)).symm
  have h2 : ‖opFase A ξ t η‖ ^ 2 = ‖opJanela A ξ η‖ ^ 2 := by rw [q, q, key]
  exact (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp h2

/-- O espectro do resolvente está no disco unitário. -/
theorem norma_no_espectro {z : ℂ} (hz : z ∈ spectrum ℂ (resolvente A ξ)) : ‖z‖ ≤ 1 := by
  rcases subsingleton_or_nontrivial E with hE | hE
  · exfalso
    haveI : Subsingleton (E →L[ℂ] E) :=
      ⟨fun f g => ContinuousLinearMap.ext fun v => Subsingleton.elim _ _⟩
    exact (spectrum.mem_iff.mp hz) (isUnit_of_subsingleton _)
  · exact (spectrum.norm_le_norm_of_mem hz).trans (o_resolvente_e_contracao A ξ)

/-- ★★★ `‖h_t(R) − h_s(R)‖ ≤ 6|t − s|`. -/
theorem cota_do_operador (s t : ℝ) : ‖opFase A ξ t - opFase A ξ s‖ ≤ 6 * |t - s| := by
  rw [opFase, opFase, ← cfc_sub (faseNaJanela t) (faseNaJanela s) _
    (continua_no_espectro A ξ t) (continua_no_espectro A ξ s)]
  apply norm_cfc_le (by positivity)
  intro z hz
  have hzr := espectro_real A ξ hz
  have hx : |z.re| ≤ 1 := by
    have := norma_no_espectro A ξ hz
    rw [hzr, Complex.norm_real, Real.norm_eq_abs] at this
    exact this
  rw [hzr]
  exact cota_da_diferenca s t hx

/-- A imagem da janela (densa). -/
noncomputable abbrev imagemJanela : Submodule ℂ E :=
  LinearMap.range (opJanela A ξ : E →ₗ[ℂ] E)

end Resolvente

/-! ## 3. O grupo modular, pela extensão da janela -/

section Grupo

variable {A : VonNeumannAlgebra E} {ξ : E}
variable (hc : Ciclico A ξ) (hs : Separador A ξ)

/-- A imagem da janela como cópia de `E` (a janela é injetiva). -/
noncomputable def copia : E ≃ₗ[ℂ] imagemJanela A ξ :=
  LinearEquiv.ofInjective (opJanela A ξ : E →ₗ[ℂ] E) (opJanela_injetivo A ξ hc hs)

theorem copia_coe (η : E) : ((copia hc hs η : imagemJanela A ξ) : E) = opJanela A ξ η :=
  LinearEquiv.ofInjective_apply _ _

/-- A fase na janela lida na imagem da janela: `g(R)η ↦ h_t(R)η`, isometria. -/
noncomputable def naJanela (t : ℝ) : imagemJanela A ξ →L[ℂ] E :=
  LinearMap.mkContinuous ((opFase A ξ t : E →ₗ[ℂ] E) ∘ₗ (copia hc hs).symm.toLinearMap) 1
    (fun w => by
      rw [one_mul]
      apply le_of_eq
      have e : (w : E) = opJanela A ξ ((copia hc hs).symm w) := by
        rw [← copia_coe hc hs, LinearEquiv.apply_symm_apply]
      show ‖opFase A ξ t ((copia hc hs).symm w)‖ = ‖(w : E)‖
      rw [e, norma_da_fase_na_janela])

include hc hs in
theorem densa : DenseRange (imagemJanela A ξ).subtypeL := by
  have hd := imagem_densa (opJanela_autoadjunto A ξ)
    (fun v h => opJanela_zero A ξ hc hs h)
  rw [DenseRange] at hd ⊢
  convert hd using 1
  ext v
  simp

theorem uniforme : IsUniformInducing (imagemJanela A ξ).subtypeL :=
  isUniformInducing_val _

/-- ★★★★ O GRUPO MODULAR `U_t = Δ_ψ^{it}`, construído pelo domínio: a extensão da isometria
    `g(R)η ↦ h_t(R)η` da imagem (densa) da janela a todo o espaço. -/
noncomputable def grupoModular (t : ℝ) : E →L[ℂ] E :=
  (naJanela hc hs t).extend (imagemJanela A ξ).subtypeL

/-- ★★★★ A DEFINIÇÃO PELO DOMÍNIO: `U_t (g(R) η) = h_t(R) η`. -/
theorem o_grupo_na_janela (t : ℝ) (η : E) :
    grupoModular hc hs t (opJanela A ξ η) = opFase A ξ t η := by
  have e : opJanela A ξ η = (imagemJanela A ξ).subtypeL (copia hc hs η) := (copia_coe hc hs η).symm
  have h := ContinuousLinearMap.extend_eq (naJanela hc hs t) (densa hc hs)
    (uniforme (A := A) (ξ := ξ)) (copia hc hs η)
  rw [e]
  refine h.trans ?_
  show opFase A ξ t ((copia hc hs).symm (copia hc hs η)) = _
  rw [LinearEquiv.symm_apply_apply]

/-- A janela comuta com a fase na janela e com o resolvente. -/
theorem comuta_fase (t : ℝ) (η : E) :
    opFase A ξ t (opJanela A ξ η) = opJanela A ξ (opFase A ξ t η) := by
  have h := (cfc_commute_cfc (faseNaJanela t) janela (resolvente A ξ)).eq
  exact congrArg (fun X : E →L[ℂ] E => X η) h

theorem comuta_resolvente_fase (t : ℝ) (η : E) :
    resolvente A ξ (opFase A ξ t η) = opFase A ξ t (resolvente A ξ η) := by
  have h := (cfc_commute_cfc (fun z : ℂ => z) (faseNaJanela t) (resolvente A ξ)).eq
  rw [cfc_id' ℂ (resolvente A ξ)] at h
  exact congrArg (fun X : E →L[ℂ] E => X η) h

theorem comuta_resolvente_janela (η : E) :
    resolvente A ξ (opJanela A ξ η) = opJanela A ξ (resolvente A ξ η) := by
  have h := (cfc_commute_cfc (fun z : ℂ => z) janela (resolvente A ξ)).eq
  rw [cfc_id' ℂ (resolvente A ξ)] at h
  exact congrArg (fun X : E →L[ℂ] E => X η) h

include hc hs in
/-- A janela ao quadrado também tem imagem densa. -/
theorem densa_quadrado : DenseRange (opJanela A ξ * opJanela A ξ) := by
  have hG := opJanela_autoadjunto A ξ
  refine imagem_densa ?_ (fun v h => opJanela_zero A ξ hc hs (opJanela_zero A ξ hc hs h))
  rw [IsSelfAdjoint, star_mul, hG.star_eq]

/-- ★★★★ `U_0 = 1`. -/
theorem o_grupo_no_zero : grupoModular hc hs 0 = 1 := by
  refine igual_no_denso (imagem_densa (opJanela_autoadjunto A ξ)
    (fun v h => opJanela_zero A ξ hc hs h)) (fun η => ?_)
  rw [o_grupo_na_janela, opFase, janela_no_zero, one_apply_eq_self]
  rfl

/-- ★★★★ A LEI DO GRUPO: `U_{s+t} = U_s U_t`. -/
theorem a_lei_do_grupo (s t : ℝ) :
    grupoModular hc hs (s + t) = grupoModular hc hs s * grupoModular hc hs t := by
  refine igual_no_denso (densa_quadrado hc hs) (fun η => ?_)
  have hcs := continua_no_espectro A ξ s
  have hct := continua_no_espectro A ξ t
  have hcst := continua_no_espectro A ξ (s + t)
  have hj := janela_continua_no_espectro A ξ
  show grupoModular hc hs (s + t) (opJanela A ξ (opJanela A ξ η)) =
    grupoModular hc hs s (grupoModular hc hs t (opJanela A ξ (opJanela A ξ η)))
  rw [o_grupo_na_janela hc hs (s + t) (opJanela A ξ η),
    o_grupo_na_janela hc hs t (opJanela A ξ η), comuta_fase t η, o_grupo_na_janela hc hs s]
  have e1 : opFase A ξ s (opFase A ξ t η) =
      cfc (fun z => faseNaJanela s z * faseNaJanela t z) (resolvente A ξ) η := by
    rw [cfc_mul (faseNaJanela s) (faseNaJanela t) _ hcs hct]
    rfl
  have e2 : opFase A ξ (s + t) (opJanela A ξ η) =
      cfc (fun z => faseNaJanela (s + t) z * janela z) (resolvente A ξ) η := by
    rw [cfc_mul (faseNaJanela (s + t)) janela _ hcst hj]
    rfl
  rw [e1, e2]
  congr 2
  funext z
  exact (janela_produto s t z).symm

/-- ★★★ `U_t` é uma isometria. -/
theorem isometria (t : ℝ) (v : E) : ‖grupoModular hc hs t v‖ = ‖v‖ := by
  have hd := imagem_densa (opJanela_autoadjunto A ξ) (fun v h => opJanela_zero A ξ hc hs h)
  refine hd.induction_on v (isClosed_eq (by fun_prop) continuous_norm) (fun η => ?_)
  rw [o_grupo_na_janela, norma_da_fase_na_janela]

/-- ★★★★ O GRUPO MODULAR É UNITÁRIO: `U_t* U_t = 1`, `U_t* = U_{−t}`, `U_t U_t* = 1`. -/
theorem o_grupo_e_unitario (t : ℝ) :
    star (grupoModular hc hs t) * grupoModular hc hs t = 1 ∧
    star (grupoModular hc hs t) = grupoModular hc hs (-t) ∧
    grupoModular hc hs t * star (grupoModular hc hs t) = 1 := by
  have h1 : star (grupoModular hc hs t) * grupoModular hc hs t = 1 := by
    have := (ContinuousLinearMap.norm_map_iff_adjoint_comp_self (grupoModular hc hs t)).mp
      (isometria hc hs t)
    rw [ContinuousLinearMap.star_eq_adjoint]
    exact this
  have hinv : grupoModular hc hs t * grupoModular hc hs (-t) = 1 := by
    rw [← a_lei_do_grupo, add_neg_cancel, o_grupo_no_zero]
  have h2 : star (grupoModular hc hs t) = grupoModular hc hs (-t) := by
    calc star (grupoModular hc hs t)
        = star (grupoModular hc hs t) * (grupoModular hc hs t * grupoModular hc hs (-t)) := by
          rw [hinv, mul_one]
      _ = grupoModular hc hs (-t) := by rw [← mul_assoc, h1, one_mul]
  exact ⟨h1, h2, by rw [h2, hinv]⟩

/-- ★★★ O grupo modular comuta com o resolvente: `U_t R = R U_t`. -/
theorem o_grupo_comuta_com_o_resolvente (t : ℝ) :
    resolvente A ξ * grupoModular hc hs t = grupoModular hc hs t * resolvente A ξ := by
  refine igual_no_denso (imagem_densa (opJanela_autoadjunto A ξ)
    (fun v h => opJanela_zero A ξ hc hs h)) (fun η => ?_)
  show resolvente A ξ (grupoModular hc hs t (opJanela A ξ η)) =
    grupoModular hc hs t (resolvente A ξ (opJanela A ξ η))
  rw [o_grupo_na_janela, comuta_resolvente_janela, o_grupo_na_janela, comuta_resolvente_fase]

/-- ★★★★ CONTINUIDADE FORTE: `t ↦ U_t v` é contínua para todo `v` (o grupo é um grupo unitário
    fortemente contínuo a um parâmetro, o objeto do teorema de Stone). -/
theorem continuidade_forte (v : E) : Continuous fun t : ℝ => grupoModular hc hs t v := by
  have hd := imagem_densa (opJanela_autoadjunto A ξ) (fun v h => opJanela_zero A ξ hc hs h)
  rw [Metric.continuous_iff]
  intro s ε hε
  obtain ⟨w, ⟨η, rfl⟩, hw⟩ := Metric.mem_closure_iff.mp (hd v) (ε / 3) (by positivity)
  have hpos : 0 < 6 * ‖η‖ + 1 := by positivity
  refine ⟨ε / (3 * (6 * ‖η‖ + 1)), by positivity, fun t ht => ?_⟩
  rw [Real.dist_eq] at ht
  have i1 : dist (grupoModular hc hs t v) (grupoModular hc hs t (opJanela A ξ η)) =
      dist v (opJanela A ξ η) := by
    rw [dist_eq_norm, dist_eq_norm, ← map_sub, isometria]
  have i3 : dist (grupoModular hc hs s (opJanela A ξ η)) (grupoModular hc hs s v) =
      dist v (opJanela A ξ η) := by
    rw [dist_comm, dist_eq_norm, dist_eq_norm, ← map_sub, isometria]
  have i2 : dist (grupoModular hc hs t (opJanela A ξ η)) (grupoModular hc hs s (opJanela A ξ η)) ≤
      6 * |t - s| * ‖η‖ := by
    rw [o_grupo_na_janela, o_grupo_na_janela, dist_eq_norm, ← sub_apply]
    calc ‖(opFase A ξ t - opFase A ξ s) η‖ ≤ ‖opFase A ξ t - opFase A ξ s‖ * ‖η‖ :=
          (opFase A ξ t - opFase A ξ s).le_opNorm η
      _ ≤ 6 * |t - s| * ‖η‖ :=
          mul_le_mul_of_nonneg_right (cota_do_operador A ξ s t) (norm_nonneg _)
  have i4 : 6 * |t - s| * ‖η‖ < ε / 3 := by
    have h5 : (6 * ‖η‖ + 1) * |t - s| < ε / 3 := by
      calc (6 * ‖η‖ + 1) * |t - s| < (6 * ‖η‖ + 1) * (ε / (3 * (6 * ‖η‖ + 1))) :=
            mul_lt_mul_of_pos_left ht hpos
        _ = ε / 3 := by field_simp
    nlinarith [abs_nonneg (t - s), norm_nonneg η]
  calc dist (grupoModular hc hs t v) (grupoModular hc hs s v)
      ≤ dist (grupoModular hc hs t v) (grupoModular hc hs t (opJanela A ξ η)) +
        dist (grupoModular hc hs t (opJanela A ξ η)) (grupoModular hc hs s (opJanela A ξ η)) +
        dist (grupoModular hc hs s (opJanela A ξ η)) (grupoModular hc hs s v) :=
        dist_triangle4 _ _ _ _
    _ < ε / 3 + ε / 3 + ε / 3 := by
        rw [i1, i3]
        linarith
    _ = ε := by ring

/-- ★★★★ O GRUPO MODULAR DE TODO ESTADO FIEL, PELO DOMÍNIO. Para toda álgebra de von Neumann
    `A` e todo `ξ` cíclico e separador, há uma família `U_t` (`= Δ_ψ^{it}`) de operadores
    limitados com `U_t (g(R)η) = h_t(R)η` na imagem da janela, `U_0 = 1`, `U_{s+t} = U_s U_t`,
    unitária com `U_t* = U_{−t}`, fortemente contínua, que comuta com o resolvente
    `R = (1 + Δ_ψ)⁻¹`. -/
theorem o_grupo_modular_pelo_dominio :
    (∀ t η, grupoModular hc hs t (opJanela A ξ η) = opFase A ξ t η) ∧
    grupoModular hc hs 0 = 1 ∧
    (∀ s t, grupoModular hc hs (s + t) = grupoModular hc hs s * grupoModular hc hs t) ∧
    (∀ t, star (grupoModular hc hs t) * grupoModular hc hs t = 1 ∧
      star (grupoModular hc hs t) = grupoModular hc hs (-t) ∧
      grupoModular hc hs t * star (grupoModular hc hs t) = 1) ∧
    (∀ v, Continuous fun t : ℝ => grupoModular hc hs t v) ∧
    (∀ t, resolvente A ξ * grupoModular hc hs t = grupoModular hc hs t * resolvente A ξ) :=
  ⟨o_grupo_na_janela hc hs, o_grupo_no_zero hc hs, a_lei_do_grupo hc hs,
    o_grupo_e_unitario hc hs, continuidade_forte hc hs, o_grupo_comuta_com_o_resolvente hc hs⟩

end Grupo

end TGLExt.OGrupoModularPeloResolvente
