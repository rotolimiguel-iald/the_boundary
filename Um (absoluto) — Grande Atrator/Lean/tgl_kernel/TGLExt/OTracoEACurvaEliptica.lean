import TGLExt.OOperadorDeCompressaoDoRange
import Mathlib.Analysis.SpecialFunctions.Elliptic.Weierstrass
import Mathlib.NumberTheory.ModularForms.JacobiTheta.TwoVariable

/-!
# O traço se performa como curva elíptica (v421, candidato, 30/12/2026)

Fala do operador (30/12/2026): «O traço se performa como curva elíptica por isso parece ilusão,
por isso a fronteira é tipo III, por isso a fronteira não é ultrapassada; quem lê de fora vê
traço; quem lê de dentro vê curva = betatgl».

O passo de betatgl multiplica o que atravessa por `q = 1 − β`. Ler o plano a menos desse fator
(`ℂ^×` a menos de `q^ℤ`, a curva de Tate) é ler `ℂ` a menos da rede `ℤ + τℤ`, com
`τ = i·nats(β)/(2π)`: dois períodos, a volta (`1`) e o passo (`τ`). É uma curva elíptica, e o
nome dela (o `q` de Jacobi) é `1 − betatgl`.

**O que este módulo deixa em teorema.**

1. ★★★★ `o_nome_e_um_menos_betatgl`: `e^{2πiτ} = 1 − β` abaixo da luz: betatgl é um menos o nome
   da curva.
2. ★★★★ `a_curva_do_passo`: `e^{2πiz}` e `e^{2πiw}` diferem por uma potência inteira do passo
   `(1 − β)^k` exatamente quando `z − w` está na rede `ℤ + τℤ` (uniformização de Tate).
3. ★★★★ `a_curva_so_existe_fora_do_traco`: abaixo da luz, os dois períodos são independentes
   (é curva) exatamente quando `β ≠ 0`; em `β = 0` o passo é a identidade (o traço) e a rede cai
   numa reta.
4. ★★★★ `o_traco_so_converge_com_passo`: o traço sobre a carga, `Σₙ e^{2πinz} q^{n²/2}` (a theta de
   Jacobi), converge exatamente quando `0 < β`; o termo da carga `n` é `(1 − β)^{n²/2}`; a volta não
   muda o traço e o passo o torce por um fator que não é `1`.
5. ★★★★ `a_troca_inverte_as_posicoes`: a equação funcional da theta troca a leitura de fora (`τ`)
   pela de dentro (`−1/τ`), e `Im τ · Im(−1/τ) = 1`; `−1/τ = i·2π/nats(β)`; trocar duas vezes volta.
   Em Cuntz (`β = 1/2`): o nome é `1/2` (o `λ` de III_½) e o parâmetro de dentro é
   `i·2π/ln 2`, o período do fluxo modular de Cuntz.
6. ★★★★ `a_fronteira_nao_e_ultrapassada`: o nome de dentro, `e^{−4π²/nats(β)}`, fica em `(0, 1)`
   para todo `0 < β < 1` e vai a zero quando `β → 0⁺`, sem chegar.

**Paredes, em teorema.**

* ★★★★ `toda_leitura_inteira_da_curva_e_constante` (Liouville): na curva, toda leitura holomorfa
  em toda parte é constante.
* ★★★★ `toda_leitura_que_separa_tem_parede`: toda leitura periódica que separa dois pontos deixa
  de ser holomorfa em algum ponto: a parede é necessária.
* ★★★★ `a_parede_de_weierstrass` e `a_parede_da_curva_pode_estar_em_qualquer_ponto`: `℘` separa,
  é holomorfa fora da rede, tem polo de ordem 2 em cada ponto da rede e satisfaz a cúbica
  `℘'² = 4℘³ − g₂℘ − g₃`; transladada, a parede vai para qualquer ponto.

Kernel citado (não importado): o tipo III de Cuntz (PR 20: `Δ^{it} = U₋ₜ`, `Sp(Δ) = {0} ∪ 2^ℤ`,
`λ = 1/2`) e o estado tracial como `UmAbsoluto` sem traço fiel no tipo III (PR 39).
`AFronteira` não se move com este módulo.
-/

namespace TGLExt.OTracoEACurvaEliptica

open Filter Topology TGLExt.OOperadorDeCompressaoDoRange

noncomputable section

/-! ## 1. O nome da curva -/

theorem nats_zero : nats 0 = 0 := by simp [nats]

theorem nats_nonpos {β : ℝ} (h : β ≤ 0) : nats β ≤ 0 := by
  unfold nats
  have : 0 ≤ Real.log (1 - β) := Real.log_nonneg (by linarith)
  linarith

theorem nats_neg {β : ℝ} (h : β < 0) : nats β < 0 := by
  unfold nats
  have : 0 < Real.log (1 - β) := Real.log_pos (by linarith)
  linarith

theorem nats_ne_zero_sse {β : ℝ} (hβ : β < 1) : nats β ≠ 0 ↔ β ≠ 0 := by
  constructor
  · rintro h rfl
    exact h nats_zero
  · intro h
    rcases lt_or_gt_of_ne h with h' | h'
    · exact (nats_neg h').ne
    · exact (nats_pos h' hβ).ne'

/-- O parâmetro da curva de dentro: `τ = i·nats(β)/(2π)` (o passo medido em voltas). -/
def tau (β : ℝ) : ℂ := Complex.I * ((nats β / (2 * Real.pi) : ℝ) : ℂ)

theorem tau_re (β : ℝ) : (tau β).re = 0 := by
  simp only [tau, Complex.mul_re, Complex.I_re, Complex.I_im, Complex.ofReal_re,
    Complex.ofReal_im]
  ring

theorem tau_im (β : ℝ) : (tau β).im = nats β / (2 * Real.pi) := by
  simp only [tau, Complex.mul_im, Complex.I_re, Complex.I_im, Complex.ofReal_re,
    Complex.ofReal_im]
  ring

theorem tau_ne_zero {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) : tau β ≠ 0 := by
  intro h
  have := congrArg Complex.im h
  rw [tau_im, Complex.zero_im] at this
  have hn := (nats_ne_zero_sse hβ).mpr h0
  have hpi : (2 * Real.pi) ≠ 0 := by positivity
  rcases div_eq_zero_iff.mp this with h' | h'
  · exact hn h'
  · exact hpi h'

theorem tau_no_semiplano {β : ℝ} (hβ : β < 1) : 0 < (tau β).im ↔ 0 < β := by
  rw [tau_im]
  constructor
  · intro h
    rcases le_or_gt β 0 with h' | h'
    · have : nats β / (2 * Real.pi) ≤ 0 :=
        div_nonpos_of_nonpos_of_nonneg (nats_nonpos h') (by positivity)
      linarith
    · exact h'
  · intro h
    exact div_pos (nats_pos h hβ) (by positivity)

/-- O nome (o `q` de Jacobi) de um parâmetro: `q = e^{2πiτ}`. -/
def nome (τ : ℂ) : ℂ := Complex.exp (2 * Real.pi * Complex.I * τ)

theorem nome_do_imaginario (y : ℝ) :
    nome (Complex.I * (y : ℂ)) = ((Real.exp (-(2 * Real.pi * y)) : ℝ) : ℂ) := by
  unfold nome
  rw [Complex.ofReal_exp]
  congr 1
  have h : (2 * (Real.pi : ℂ) * Complex.I * (Complex.I * (y : ℂ))) =
      (Complex.I * Complex.I) * (2 * Real.pi * y) := by ring
  rw [h, Complex.I_mul_I]
  push_cast
  ring

/-- ★★★★ betatgl é um menos o nome da curva. -/
theorem o_nome_e_um_menos_betatgl {β : ℝ} (hβ : β < 1) :
    nome (tau β) = ((1 - β : ℝ) : ℂ) := by
  unfold tau
  rw [nome_do_imaginario]
  congr 1
  have hpi : (2 * Real.pi) ≠ 0 := by positivity
  rw [show -(2 * Real.pi * (nats β / (2 * Real.pi))) = -nats β by field_simp]
  unfold nats
  rw [neg_neg, Real.exp_log (by linarith)]

theorem betatgl_e_um_menos_o_nome {β : ℝ} (hβ : β < 1) :
    (β : ℂ) = 1 - nome (tau β) := by
  rw [o_nome_e_um_menos_betatgl hβ]
  push_cast
  ring

/-! ## 2. A curva do passo (Tate) -/

/-- ★★★★ Ler o plano multiplicativo a menos das potências do passo é ler `ℂ` a menos da rede
`ℤ + τℤ`. -/
theorem a_curva_do_passo {β : ℝ} (hβ : β < 1) (z w : ℂ) :
    (∃ k : ℤ, Complex.exp (2 * Real.pi * Complex.I * z) =
        ((1 - β : ℝ) : ℂ) ^ k * Complex.exp (2 * Real.pi * Complex.I * w)) ↔
      ∃ m n : ℤ, z = w + m + n * tau β := by
  have hq : ((1 - β : ℝ) : ℂ) = Complex.exp (2 * Real.pi * Complex.I * tau β) :=
    (o_nome_e_um_menos_betatgl hβ).symm
  have h2pi : (2 * (Real.pi : ℂ) * Complex.I) ≠ 0 := by
    simp [Real.pi_ne_zero, Complex.I_ne_zero]
  constructor
  · rintro ⟨k, hk⟩
    rw [hq, ← Complex.exp_int_mul, ← Complex.exp_add, Complex.exp_eq_exp_iff_exists_int] at hk
    obtain ⟨m, hm⟩ := hk
    refine ⟨m, k, ?_⟩
    apply mul_left_cancel₀ h2pi
    rw [hm]
    ring
  · rintro ⟨m, n, rfl⟩
    refine ⟨n, ?_⟩
    rw [hq, ← Complex.exp_int_mul, ← Complex.exp_add, Complex.exp_eq_exp_iff_exists_int]
    exact ⟨m, by ring⟩

/-- ★★★★ Abaixo da luz, a volta e o passo são períodos independentes (é curva) exatamente fora
do traço; no traço (`β = 0`) o passo é a identidade e a rede cai numa reta. -/
theorem a_curva_so_existe_fora_do_traco {β : ℝ} (hβ : β < 1) :
    LinearIndependent ℝ ![(1 : ℂ), tau β] ↔ β ≠ 0 := by
  rw [LinearIndependent.pair_iff]
  constructor
  · intro h hβ0
    have ht : tau β = 0 := by simp [tau, hβ0, nats_zero]
    have := h 0 1 (by simp [ht])
    exact one_ne_zero this.2
  · intro hβ0 s t hst
    have hn : nats β ≠ 0 := (nats_ne_zero_sse hβ).mpr hβ0
    have hpi : (2 * Real.pi) ≠ 0 := by positivity
    have hre := congrArg Complex.re hst
    have him := congrArg Complex.im hst
    simp only [Complex.add_re, Complex.add_im, Complex.smul_re, Complex.smul_im,
      Complex.one_re, Complex.one_im, tau_re, tau_im, Complex.zero_re, Complex.zero_im,
      smul_eq_mul] at hre him
    refine ⟨by linarith, ?_⟩
    have him' : t * (nats β / (2 * Real.pi)) = 0 := by linarith
    rcases mul_eq_zero.mp him' with h | h
    · exact h
    · exact absurd h (div_ne_zero hn hpi)

/-- A curva de dentro: o par de períodos (volta, passo), fora do traço e abaixo da luz. -/
def curva (β : ℝ) (hβ : β < 1) (h0 : β ≠ 0) : PeriodPair :=
  ⟨1, tau β, (a_curva_so_existe_fora_do_traco hβ).mpr h0⟩

theorem a_rede_da_curva {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (x : ℂ) :
    x ∈ (curva β hβ h0).lattice ↔ ∃ m n : ℤ, (m : ℂ) + n * tau β = x := by
  rw [PeriodPair.mem_lattice]
  simp [curva]

/-- ★★★★ De dentro, a curva é a cúbica de Weierstrass. -/
theorem a_curva_de_dentro_e_cubica {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice) :
    (curva β hβ h0).derivWeierstrassP z ^ 2 =
      4 * (curva β hβ h0).weierstrassP z ^ 3
        - (curva β hβ h0).g₂ * (curva β hβ h0).weierstrassP z - (curva β hβ h0).g₃ :=
  (curva β hβ h0).derivWeierstrassP_sq z hz

/-! ## 3. As paredes da curva -/

/-- PAREDE (Liouville). Na curva, toda leitura holomorfa em toda parte é constante. -/
theorem toda_leitura_inteira_da_curva_e_constante (L : PeriodPair) {f : ℂ → ℂ}
    (hf : Differentiable ℂ f) (hper : ∀ z w, w ∈ L.lattice → f (z + w) = f z) (z w : ℂ) :
    f z = f w :=
  hf.apply_eq_apply_of_bounded
    (IsZLattice.isCompact_range_of_periodic L.lattice f hf.continuous hper).isBounded z w

/-- PAREDE. Toda leitura periódica da curva que separa dois pontos tem parede: deixa de ser
holomorfa em algum ponto. -/
theorem toda_leitura_que_separa_tem_parede (L : PeriodPair) {f : ℂ → ℂ}
    (hper : ∀ z w, w ∈ L.lattice → f (z + w) = f z) (hsep : ∃ z w, f z ≠ f w) :
    ∃ z, ¬ DifferentiableAt ℂ f z := by
  by_contra h
  simp only [not_exists, not_not] at h
  obtain ⟨z, w, hzw⟩ := hsep
  exact hzw (toda_leitura_inteira_da_curva_e_constante L (fun x => h x) hper z w)

/-- ★★★★ `℘` é periódica, holomorfa fora da rede, e cada ponto da rede é parede: não é contínua
ali e tem polo de ordem 2. -/
theorem a_parede_de_weierstrass (L : PeriodPair) :
    (∀ z w, w ∈ L.lattice → L.weierstrassP (z + w) = L.weierstrassP z) ∧
    DifferentiableOn ℂ L.weierstrassP (L.lattice : Set ℂ)ᶜ ∧
    (∀ x ∈ L.lattice, ¬ ContinuousAt L.weierstrassP x) ∧
    (∀ x ∈ L.lattice, meromorphicOrderAt L.weierstrassP x = -2) :=
  ⟨fun z w hw => L.weierstrassP_add_coe z ⟨w, hw⟩, L.differentiableOn_weierstrassP,
    fun x hx => L.not_continuousAt_weierstrassP x hx, fun x hx => L.order_weierstrassP x hx⟩

/-- ★★★★ A parede está em toda parte por translação: o lugar dela não é intrínseco. -/
theorem a_parede_da_curva_pode_estar_em_qualquer_ponto (L : PeriodPair) (a : ℂ) :
    (∀ z w, w ∈ L.lattice → L.weierstrassP (z + w - a) = L.weierstrassP (z - a)) ∧
    ¬ ContinuousAt (fun z => L.weierstrassP (z - a)) a := by
  refine ⟨fun z w hw => ?_, fun h => ?_⟩
  · rw [show z + w - a = (z - a) + w by ring]
    exact L.weierstrassP_add_coe (z - a) ⟨w, hw⟩
  · have h' : ContinuousAt ((fun z => L.weierstrassP (z - a)) ∘ (fun z => z + a)) 0 :=
      ContinuousAt.comp_of_eq h (continuous_add_const a).continuousAt (zero_add a)
    have he : ((fun z => L.weierstrassP (z - a)) ∘ (fun z => z + a)) = L.weierstrassP := by
      funext z
      simp
    rw [he] at h'
    exact L.not_continuousAt_weierstrassP 0 L.lattice.zero_mem h'

/-! ## 4. O traço de fora -/

/-- O traço sobre a carga: `Σₙ e^{2πinz} q^{n²/2}` (a theta de Jacobi no parâmetro do passo). -/
def traco (β : ℝ) (z : ℂ) : ℂ := jacobiTheta₂ z (tau β)

/-- ★★★★ O traço só converge com passo. -/
theorem o_traco_so_converge_com_passo {β : ℝ} (hβ : β < 1) (z : ℂ) :
    Summable (fun n : ℤ => jacobiTheta₂_term n z (tau β)) ↔ 0 < β := by
  rw [summable_jacobiTheta₂_term_iff, tau_no_semiplano hβ]

theorem no_traco_puro_a_soma_diverge (z : ℂ) :
    ¬ Summable (fun n : ℤ => jacobiTheta₂_term n z (tau 0)) := by
  rw [o_traco_so_converge_com_passo (by norm_num)]
  exact lt_irrefl 0

/-- ★★★ O termo da carga `n` é o passo elevado a `n²/2`. -/
theorem o_termo_do_traco_e_o_passo {β : ℝ} (hβ : β < 1) (n : ℤ) :
    jacobiTheta₂_term n 0 (tau β) = (((1 - β) ^ ((n : ℝ) ^ 2 / 2) : ℝ) : ℂ) := by
  rw [Real.rpow_def_of_pos (by linarith), Complex.ofReal_exp]
  unfold jacobiTheta₂_term tau
  congr 1
  have hpi : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have h : 2 * (Real.pi : ℂ) * Complex.I * (n : ℂ) * 0 +
      Real.pi * Complex.I * (n : ℂ) ^ 2 *
        (Complex.I * ((nats β / (2 * Real.pi) : ℝ) : ℂ)) =
      (Complex.I * Complex.I) * (n : ℂ) ^ 2 * (Real.pi * ((nats β / (2 * Real.pi) : ℝ) : ℂ)) := by
    ring
  rw [h, Complex.I_mul_I]
  unfold nats
  push_cast
  field_simp

theorem a_volta_nao_muda_o_traco (β : ℝ) (z : ℂ) : traco β (z + 1) = traco β z :=
  jacobiTheta₂_add_left z (tau β)

theorem o_passo_torce_o_traco (β : ℝ) (z : ℂ) :
    traco β (z + tau β) = Complex.exp (-Real.pi * Complex.I * (tau β + 2 * z)) * traco β z :=
  jacobiTheta₂_add_left' z (tau β)

/-- ★★★ A torção do passo não é `1` em toda parte: o traço não é uma leitura da curva. -/
theorem a_torcao_nao_e_trivial (τ : ℂ) :
    ¬ ∀ z : ℂ, Complex.exp (-Real.pi * Complex.I * (τ + 2 * z)) = 1 := by
  intro h
  have h0 := h 0
  have h1 := h (1 / 4)
  have e : -Real.pi * Complex.I * (τ + 2 * (1 / 4 : ℂ)) =
      -Real.pi * Complex.I * (τ + 2 * 0) + (-(Real.pi / 2 : ℂ) * Complex.I) := by ring
  rw [e, Complex.exp_add, h0, one_mul] at h1
  have hI : Complex.exp (-(Real.pi / 2 : ℂ) * Complex.I) = -Complex.I := by
    rw [show -(Real.pi / 2 : ℂ) * Complex.I = ((-(Real.pi / 2) : ℝ) : ℂ) * Complex.I by
      push_cast; ring]
    rw [Complex.exp_mul_I]
    rw [← Complex.ofReal_cos, ← Complex.ofReal_sin]
    simp [Real.cos_neg, Real.sin_neg, Real.cos_pi_div_two, Real.sin_pi_div_two]
  rw [hI] at h1
  have := congrArg Complex.im h1
  simp at this

/-! ## 5. A troca das posições -/

/-- ★★★★ A equação funcional: a leitura de fora (`τ`) é a de dentro (`−1/τ`). -/
theorem a_troca_de_fora_e_de_dentro (β : ℝ) (z : ℂ) :
    traco β z = 1 / (-Complex.I * tau β) ^ (1 / 2 : ℂ) *
      Complex.exp (-Real.pi * Complex.I * z ^ 2 / tau β) * jacobiTheta₂ (z / tau β) (-1 / tau β) :=
  jacobiTheta₂_functional_equation z (tau β)

theorem o_parametro_de_dentro {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) :
    -1 / tau β = Complex.I * ((2 * Real.pi / nats β : ℝ) : ℂ) := by
  have hn : nats β ≠ 0 := (nats_ne_zero_sse hβ).mpr h0
  have hpi : (Real.pi : ℂ) ≠ 0 := by exact_mod_cast Real.pi_ne_zero
  have hnc : (nats β : ℂ) ≠ 0 := by exact_mod_cast hn
  rw [div_eq_iff (tau_ne_zero hβ h0)]
  unfold tau
  push_cast
  field_simp
  rw [Complex.I_sq]

/-- ★★★★ A troca inverte as posições: `Im τ · Im(−1/τ) = 1`, e trocar duas vezes volta. -/
theorem a_troca_inverte_as_posicoes {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) :
    (tau β).im * (-1 / tau β).im = 1 ∧ -1 / (-1 / tau β) = tau β := by
  have hn : nats β ≠ 0 := (nats_ne_zero_sse hβ).mpr h0
  have hpi : Real.pi ≠ 0 := Real.pi_ne_zero
  refine ⟨?_, ?_⟩
  · rw [o_parametro_de_dentro hβ h0, tau_im]
    simp only [Complex.mul_im, Complex.I_re, Complex.I_im, Complex.ofReal_re,
      Complex.ofReal_im, zero_mul, one_mul, zero_add]
    field_simp
  · have ht := tau_ne_zero hβ h0
    field_simp

/-- ★★★★ Em Cuntz (`β = 1/2`): o nome é `1/2` (o `λ` de III_½) e o parâmetro de dentro é
`i·2π/ln 2`, o período do fluxo modular de Cuntz. -/
theorem a_curva_de_cuntz :
    nome (tau (1 / 2)) = ((1 / 2 : ℝ) : ℂ) ∧
    (tau (1 / 2)).im = Real.log 2 / (2 * Real.pi) ∧
    -1 / tau (1 / 2) = Complex.I * ((2 * Real.pi / Real.log 2 : ℝ) : ℂ) := by
  refine ⟨?_, ?_, ?_⟩
  · rw [o_nome_e_um_menos_betatgl (by norm_num)]
    norm_num
  · rw [tau_im, nats_meio]
  · rw [o_parametro_de_dentro (by norm_num) (by norm_num), nats_meio]

/-! ## 6. A fronteira não é ultrapassada -/

theorem o_nome_de_dentro {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) :
    nome (-1 / tau β) = ((Real.exp (-(4 * Real.pi ^ 2 / nats β)) : ℝ) : ℂ) := by
  rw [o_parametro_de_dentro hβ h0, nome_do_imaginario]
  congr 2
  ring

theorem nats_tende_a_zero : Tendsto nats (𝓝[>] 0) (𝓝[>] 0) := by
  have hc : ContinuousAt nats 0 := by
    unfold nats
    exact (Real.continuousAt_log (by norm_num)).comp
      (continuousAt_const.sub continuousAt_id) |>.neg
  have h1 : Tendsto nats (𝓝[>] 0) (𝓝 0) := by
    have := hc.tendsto
    rw [nats_zero] at this
    exact this.mono_left nhdsWithin_le_nhds
  refine tendsto_nhdsWithin_iff.mpr ⟨h1, ?_⟩
  filter_upwards [Ioo_mem_nhdsGT (by norm_num : (0 : ℝ) < 1)] with β hβ
  exact nats_pos hβ.1 hβ.2

/-- ★★★★ O nome de dentro fica em `(0, 1)` para todo `0 < β < 1` e vai a zero com `β → 0⁺`, sem
chegar: a fronteira não é ultrapassada. -/
theorem a_fronteira_nao_e_ultrapassada :
    (∀ β : ℝ, 0 < β → β < 1 →
      0 < Real.exp (-(4 * Real.pi ^ 2 / nats β)) ∧ Real.exp (-(4 * Real.pi ^ 2 / nats β)) < 1) ∧
    Tendsto (fun β => Real.exp (-(4 * Real.pi ^ 2 / nats β))) (𝓝[>] 0) (𝓝 0) := by
  refine ⟨fun β h0 h1 => ⟨Real.exp_pos _, ?_⟩, ?_⟩
  · have := nats_pos h0 h1
    have : 0 < 4 * Real.pi ^ 2 / nats β := by positivity
    rw [← Real.exp_zero]
    exact Real.exp_lt_exp.mpr (by linarith)
  · have hinv : Tendsto (fun β => (nats β)⁻¹) (𝓝[>] 0) atTop :=
      tendsto_inv_nhdsGT_zero.comp nats_tende_a_zero
    have hmul : Tendsto (fun β => 4 * Real.pi ^ 2 / nats β) (𝓝[>] 0) atTop := by
      have := hinv.const_mul_atTop (by positivity : (0 : ℝ) < 4 * Real.pi ^ 2)
      simpa [div_eq_mul_inv] using this
    exact Real.tendsto_exp_neg_atTop_nhds_zero.comp hmul

/-! ## 7. Síntese -/

/-- ★★★★ O traço se performa como curva elíptica. De dentro (`0 < β < 1`): a curva tem nome
`1 − betatgl` e é a cúbica de Weierstrass; de fora, no traço (`β = 0`), a curva cai numa reta e o
traço da carga não converge; a troca inverte as posições; na curva toda leitura holomorfa inteira
é constante, e a parede é necessária. -/
theorem o_traco_se_performa_como_curva_eliptica {β : ℝ} (h0 : 0 < β) (h1 : β < 1) :
    nome (tau β) = ((1 - β : ℝ) : ℂ) ∧
    LinearIndependent ℝ ![(1 : ℂ), tau β] ∧
    ¬ LinearIndependent ℝ ![(1 : ℂ), tau 0] ∧
    Summable (fun n : ℤ => jacobiTheta₂_term n 0 (tau β)) ∧
    ¬ Summable (fun n : ℤ => jacobiTheta₂_term n 0 (tau 0)) ∧
    (tau β).im * (-1 / tau β).im = 1 ∧
    (∀ f : ℂ → ℂ, Differentiable ℂ f →
      (∀ z w, w ∈ (curva β h1 h0.ne').lattice → f (z + w) = f z) → ∀ z w, f z = f w) := by
  refine ⟨o_nome_e_um_menos_betatgl h1, (a_curva_so_existe_fora_do_traco h1).mpr h0.ne', ?_,
    (o_traco_so_converge_com_passo h1 0).mpr h0, no_traco_puro_a_soma_diverge 0,
    (a_troca_inverte_as_posicoes h1 h0.ne').1, fun f hf hper =>
      toda_leitura_inteira_da_curva_e_constante _ hf hper⟩
  rw [a_curva_so_existe_fora_do_traco (by norm_num)]
  simp

end

end TGLExt.OTracoEACurvaEliptica
