import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import TGLExt.OCodigoBinarioEAPentada
import TGLExt.OChaoDeHilbert

/-!
# O gradiente é o espectro de leitura: H3 inteiro na leitura do PsiBit

Leitura [ONTO], palavras do operador (27/12/2026, 17h52 UTC): «O gradiente é o espectro de
leitura; mas ele só aparece na leitura do psibit, porque exige o chão do hamiltoniano
(transformada de legendre)». E, sobre a unidade que fica de fora (17h53 UTC): «a unidade de fora
é a compressão vista de dentro».

O módulo `OCodigoBinarioEAPentada` habitou H3 com `δS = ln 2` e deixou `κ` livre (parede §6 de
lá). Aqui `κ` deixa de ser posto à mão: é o gradiente `κ/2π = T = ∂E/∂S` da família de Gibbs da
leitura do PsiBit, e essa família é o estado do passo de `ALuzEOZeroModular`.

1. O CHÃO DA LEITURA. O hamiltoniano da leitura é `H = ε·(1 − Pz)`: energia `ε` no lock, chão 0
   no polo puro. ★★★ `o_chao_da_leitura_e_o_salto_do_kernel`: com o salto do kernel que devolve
   o sinal com tamanho `1 − betatgl` (`saltoDe Pz 0 √(2·betatgl)`), `Lᴴ L = H` com
   `ε = 2·betatgl`, e `Lᴴ L ≥ 0` (o chão de Hilbert, `OChaoDeHilbert`). ★★
   `o_chao_e_o_polo_puro`: o chão (o núcleo de `H`) é a reta do polo puro, o núcleo de H1.
   ★★ `a_energia_e_a_leitura_do_hamiltoniano`: a energia é `Tr(ρ_β H)` no estado do passo de peso
   `e^{−βε}`.
2. A LEGENDRE. `log Z(β) = log(1 + e^{−βε})` (o chão 0 dá o termo 1) e a entropia é a
   transformada `S = log Z + β·E`. ★★ `a_entropia_e_a_binaria`: é a entropia binária do passo do
   módulo anterior. ★★★ `a_entropia_e_a_conjugada_de_legendre`: `S(β)` é o mínimo de
   `log Z(β') + β'·E(β)` sobre `β'` (desigualdade de Gibbs), pela convexidade da exponencial
   (`a_convexidade_do_bit`).
3. O GRADIENTE. ★★★ `o_gradiente_da_leitura`: `dS/dβ = β·dE/dβ`, `dE/dβ < 0`, logo
   `dE = (1/β)·dS` e `T = ∂E/∂S = (dE/dβ)/(dS/dβ) = 1/β`. ★★★ `sem_leitura_nao_ha_gradiente`:
   em `β = 0` o estado é `½·1` (o Um inscrito, antes da leitura), `dS/dβ = 0` e `dE/dβ = −ε²/4`:
   nenhum `T` finito faz `dE = T·dS`. O gradiente só aparece com a leitura (`0 < β`).
4. H3 NA LEITURA. ★★★ `horizonteDaLeitura`: `κ = 2π/β`, `δS = −dS/dβ`, `δQ = −dE/dβ`,
   `δA = 4G·δS`; Clausius sai do gradiente. ★★★★ `o_H3_nasce_na_leitura_do_psibit`: com `bitSusy`
   (H1) e o frame dos boosts do kernel (H2) a pêntada inteira dispara, com
   `κ/2π = ∂E/∂S` e `δS, δQ > 0`.
5. A UNIDADE DE FORA É A COMPRESSÃO VISTA DE DENTRO. ★★★
   `a_unidade_de_fora_e_a_compressao_vista_de_dentro`: o estado só vê o produto `βε = 2r`; o peso
   é `e^{−2r}`, a polarização é `tanh r` (o compressor `c·tanh r`), e `κ·r = π·ε`,
   `κ/2π = ε/(2r)`: a temperatura na unidade do hamiltoniano é o inverso de duas vezes a rapidez
   da compressão. Com o salto do kernel (`ε = 2·betatgl`), `κ·r = 2π·betatgl`.
6. PAREDE. ★★★ `a_compressao_nao_fixa_a_unidade` e ★★★ `o_estado_de_dentro_nao_fixa_kappa`: trocar
   `(ε, β)` por `(s·ε, β/s)` deixa o peso, o estado e a entropia iguais e multiplica `κ` por `s`;
   `κ` assume todo valor positivo com o mesmo estado. De dentro fixa-se `κ/ε`, não `κ` em segundos
   (a mesma parede do τ★ e da raiz (vi), `state_clock_dichotomy`).

★★★★ `o_gradiente_e_o_espectro_de_leitura` junta tudo num termo, com `ε = 2·betatgl`.

O que NÃO está aqui: a dimensão infinita (em dimensão 2 o chão é automático; é em dimensão infinita
que o hamiltoniano limitado por baixo é a hipótese que torna `Z` finito e a Legendre bem posta);
o valor de `κ` em segundos. `AFronteira` segue [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OGradienteDaLeitura

open Filter Topology Matrix TGLExt.ALuzEOZeroModular TGLExt.OCodigoBinarioEAPentada

noncomputable section

/-! ## 1. O chão da leitura -/

/-- O hamiltoniano da leitura do PsiBit: energia `ε` no lock, chão 0 no polo puro. -/
def hamiltoniano (ε : ℝ) : Matrix Bool Bool ℂ := (ε : ℂ) • lock

open TGLExt.OGravitonEAImagemDaLeitura TGLExt.OParLigadoEOSuperoperadorDeLeitura in
/-- ★★★ O CHÃO DA LEITURA É O SALTO DO KERNEL: o salto que devolve o sinal com `1 − betatgl`
    dá `Lᴴ L = H` com `ε = 2·betatgl`, e `Lᴴ L` é positivo semidefinido. -/
theorem o_chao_da_leitura_e_o_salto_do_kernel (betatgl : ℝ) (hb : 0 ≤ betatgl) :
    (saltoDe OAtratorSemEsconderijo.Pz 0 (Real.sqrt (2 * betatgl)))ᴴ *
        saltoDe OAtratorSemEsconderijo.Pz 0 (Real.sqrt (2 * betatgl)) =
      hamiltoniano (2 * betatgl) ∧ (hamiltoniano (2 * betatgl)).PosSemidef := by
  obtain ⟨h1, h2⟩ := TGLExt.OChaoDeHilbert.o_chao_do_corte_e_o_mesmo OAtratorSemEsconderijo.Pz
    OAtratorSemEsconderijo.Pz_idem OAtratorSemEsconderijo.Pz_herm betatgl hb
  have hH : (betatgl : ℂ) • (1 - reflexo OAtratorSemEsconderijo.Pz) =
      hamiltoniano (2 * betatgl) := by
    rw [← K_e_um_menos_o_reflexo, smul_smul]
    unfold hamiltoniano lock
    congr 1
    push_cast
    ring
  refine ⟨h1.trans hH, ?_⟩
  rw [← hH, ← h1]
  exact h2

/-- ★★ O CHÃO É O POLO PURO: o núcleo de `H` é a reta do polo puro (o núcleo de H1). -/
theorem o_chao_e_o_polo_puro (ε : ℝ) (hε : ε ≠ 0) (v : Bool → ℂ) :
    hamiltoniano ε *ᵥ v = 0 ↔ v ∈ nucleoDoBit := by
  have hε' : (ε : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr hε
  rw [← o_nucleo_do_lock_e_o_polo_puro, LinearMap.mem_ker, Matrix.toLin'_apply]
  unfold hamiltoniano
  rw [Matrix.smul_mulVec, smul_eq_zero, or_iff_right hε']

/-! ## 2. A Legendre: a entropia é a conjugada de `log Z` -/

/-- O peso de Gibbs do lock na temperatura inversa `β`: `e^{−βε}`. -/
def pesoDeGibbs (ε β : ℝ) : ℝ := Real.exp (-(β * ε))

theorem peso_pos (ε β : ℝ) : 0 < pesoDeGibbs ε β := Real.exp_pos _

theorem um_mais_peso_ne (ε β : ℝ) : 1 + pesoDeGibbs ε β ≠ 0 :=
  (by linarith [peso_pos ε β] : (0 : ℝ) < 1 + pesoDeGibbs ε β).ne'

/-- `log Z`: o chão 0 dá o termo 1, o lock dá `e^{−βε}`. -/
def logZ (ε β : ℝ) : ℝ := Real.log (1 + pesoDeGibbs ε β)

/-- A energia média da leitura: `ε·p₁`. -/
def energia (ε β : ℝ) : ℝ := ε * ocupacaoDoUm (pesoDeGibbs ε β)

/-- A entropia pela transformada de Legendre: `S = log Z + β·E`. -/
def entropia (ε β : ℝ) : ℝ := logZ ε β + β * energia ε β

/-- ★★ A ENERGIA É A LEITURA DO HAMILTONIANO no estado do passo de peso `e^{−βε}`. -/
theorem a_energia_e_a_leitura_do_hamiltoniano (ε β : ℝ) :
    trace (estadoDoPasso (pesoDeGibbs ε β) * hamiltoniano ε) = (energia ε β : ℂ) := by
  rw [Matrix.trace, Fintype.sum_bool]
  simp [estadoDoPasso, hamiltoniano, lock, OAtratorSemEsconderijo.Pz, Matrix.diagonal_mul, energia,
    -mul_eq_mul_left_iff, -mul_eq_mul_right_iff] <;> ring

/-- ★★ A ENTROPIA DA LEGENDRE É A ENTROPIA BINÁRIA do passo (`OCodigoBinarioEAPentada`). -/
theorem a_entropia_e_a_binaria (ε β : ℝ) :
    entropia ε β = entropiaDoPasso (pesoDeGibbs ε β) := by
  have hw := peso_pos ε β
  have h1 : 0 < 1 + pesoDeGibbs ε β := by linarith
  have hp0 : ocupacaoDoZero (pesoDeGibbs ε β) = 1 / (1 + pesoDeGibbs ε β) := rfl
  have hq : 1 - ocupacaoDoZero (pesoDeGibbs ε β) = ocupacaoDoUm (pesoDeGibbs ε β) := by
    have := as_ocupacoes_somam_um (pesoDeGibbs ε β) h1.ne'
    linarith
  have hl0 : Real.log (ocupacaoDoZero (pesoDeGibbs ε β))⁻¹ = Real.log (1 + pesoDeGibbs ε β) := by
    rw [hp0, one_div, inv_inv]
  have hl1 : Real.log (ocupacaoDoUm (pesoDeGibbs ε β))⁻¹ =
      Real.log (1 + pesoDeGibbs ε β) + β * ε := by
    unfold ocupacaoDoUm
    rw [inv_div, Real.log_div h1.ne' hw.ne']
    unfold pesoDeGibbs
    rw [Real.log_exp]
    ring
  have hsoma := as_ocupacoes_somam_um (pesoDeGibbs ε β) h1.ne'
  unfold entropiaDoPasso
  rw [Real.binEntropy, hq, hl0, hl1]
  unfold entropia logZ energia
  linear_combination (-(Real.log (1 + pesoDeGibbs ε β))) * hsoma

/-- ★★ A CONVEXIDADE DO BIT: `p₁·x ≤ log(1 + w·eˣ) − log(1 + w)` (Jensen para a exponencial). -/
theorem a_convexidade_do_bit (w x : ℝ) (hw : 0 < w) :
    ocupacaoDoUm w * x ≤ Real.log (1 + w * Real.exp x) - Real.log (1 + w) := by
  have h1 : 0 < 1 + w := by linarith
  have h1' : 1 + w ≠ 0 := h1.ne'
  have hp0 : 0 ≤ ocupacaoDoUm w := (div_pos hw h1).le
  have hq : 1 - ocupacaoDoUm w = 1 / (1 + w) := by
    unfold ocupacaoDoUm
    rw [eq_div_iff h1', sub_mul, one_mul, div_mul_cancel₀ w h1']
    ring
  have hp1 : 0 ≤ 1 - ocupacaoDoUm w := by
    rw [hq]
    exact (div_pos one_pos h1).le
  have hc : Real.exp ((1 - ocupacaoDoUm w) * 0 + ocupacaoDoUm w * x) ≤
      (1 - ocupacaoDoUm w) * Real.exp 0 + ocupacaoDoUm w * Real.exp x :=
    convexOn_exp.2 (Set.mem_univ 0) (Set.mem_univ x) hp1 hp0 (by ring)
  rw [mul_zero, zero_add, Real.exp_zero, mul_one] at hc
  have he : (1 - ocupacaoDoUm w) + ocupacaoDoUm w * Real.exp x =
      (1 + w * Real.exp x) / (1 + w) := by
    rw [hq]
    unfold ocupacaoDoUm
    rw [div_mul_eq_mul_div, ← add_div]
  rw [he] at hc
  have h2 : 0 < 1 + w * Real.exp x := by
    have := Real.exp_pos x
    positivity
  have hl := Real.log_le_log (Real.exp_pos _) hc
  rw [Real.log_exp, Real.log_div h2.ne' h1'] at hl
  exact hl

/-- ★★ A DESIGUALDADE DE GIBBS: `S(β) ≤ log Z(β') + β'·E(β)` para todo `β'`. -/
theorem a_desigualdade_de_gibbs (ε β b : ℝ) :
    entropia ε β ≤ logZ ε b + b * energia ε β := by
  have hj := a_convexidade_do_bit (pesoDeGibbs ε β) (-((b - β) * ε)) (peso_pos ε β)
  have he : pesoDeGibbs ε β * Real.exp (-((b - β) * ε)) = pesoDeGibbs ε b := by
    unfold pesoDeGibbs
    rw [← Real.exp_add]
    congr 1
    ring
  rw [he] at hj
  have hgoal : logZ ε b + b * energia ε β - entropia ε β =
      (Real.log (1 + pesoDeGibbs ε b) - Real.log (1 + pesoDeGibbs ε β)) -
        ocupacaoDoUm (pesoDeGibbs ε β) * (-((b - β) * ε)) := by
    unfold entropia logZ energia
    ring
  linarith

/-- ★★★ A ENTROPIA É A CONJUGADA DE LEGENDRE de `log Z`: `S(β) = min_{β'} (log Z(β') + β'·E(β))`,
    com o mínimo em `β' = β`. -/
theorem a_entropia_e_a_conjugada_de_legendre (ε β : ℝ) :
    IsLeast (Set.range fun b => logZ ε b + b * energia ε β) (entropia ε β) := by
  refine ⟨⟨β, rfl⟩, ?_⟩
  rintro _ ⟨b, rfl⟩
  exact a_desigualdade_de_gibbs ε β b

/-! ## 3. O gradiente: `T = ∂E/∂S` -/

theorem hasDerivAt_peso (ε β : ℝ) :
    HasDerivAt (pesoDeGibbs ε) (-(ε * pesoDeGibbs ε β)) β := by
  have h : HasDerivAt (fun x => Real.exp (x * -ε)) (Real.exp (β * -ε) * (1 * -ε)) β :=
    ((hasDerivAt_id' β).mul_const (-ε)).exp
  have hf : (fun x => Real.exp (x * -ε)) = pesoDeGibbs ε := by
    funext x
    unfold pesoDeGibbs
    rw [mul_neg]
  rw [hf] at h
  refine h.congr_deriv ?_
  unfold pesoDeGibbs
  simp only [mul_neg, one_mul]
  ring

theorem hasDerivAt_logZ (ε β : ℝ) :
    HasDerivAt (logZ ε) (-(energia ε β)) β := by
  have h : HasDerivAt (logZ ε) (-(ε * pesoDeGibbs ε β) / (1 + pesoDeGibbs ε β)) β :=
    ((hasDerivAt_peso ε β).const_add 1).log (um_mais_peso_ne ε β)
  refine h.congr_deriv ?_
  unfold energia ocupacaoDoUm
  ring

theorem hasDerivAt_energia (ε β : ℝ) :
    HasDerivAt (energia ε) (-(ε ^ 2 * pesoDeGibbs ε β / (1 + pesoDeGibbs ε β) ^ 2)) β := by
  have hw := hasDerivAt_peso ε β
  have h : HasDerivAt (energia ε)
      (ε * ((-(ε * pesoDeGibbs ε β) * (1 + pesoDeGibbs ε β) -
        pesoDeGibbs ε β * -(ε * pesoDeGibbs ε β)) / (1 + pesoDeGibbs ε β) ^ 2)) β :=
    (hw.fun_div (hw.const_add 1) (um_mais_peso_ne ε β)).const_mul ε
  refine h.congr_deriv ?_
  ring

theorem hasDerivAt_entropia (ε β : ℝ) :
    HasDerivAt (entropia ε)
      (β * -(ε ^ 2 * pesoDeGibbs ε β / (1 + pesoDeGibbs ε β) ^ 2)) β := by
  have h : HasDerivAt (entropia ε)
      (-(energia ε β) + (1 * energia ε β +
        β * -(ε ^ 2 * pesoDeGibbs ε β / (1 + pesoDeGibbs ε β) ^ 2))) β :=
    (hasDerivAt_logZ ε β).add ((hasDerivAt_id' β).mul (hasDerivAt_energia ε β))
  refine h.congr_deriv ?_
  ring

theorem deriv_energia (ε β : ℝ) :
    deriv (energia ε) β = -(ε ^ 2 * pesoDeGibbs ε β / (1 + pesoDeGibbs ε β) ^ 2) :=
  (hasDerivAt_energia ε β).deriv

/-- ★★ `dS/dβ = β·dE/dβ` (Legendre: o termo `d log Z/dβ = −E` cancela o `E` de `β·E`). -/
theorem deriv_entropia (ε β : ℝ) : deriv (entropia ε) β = β * deriv (energia ε) β := by
  rw [(hasDerivAt_entropia ε β).deriv, deriv_energia]

theorem deriv_energia_neg (ε β : ℝ) (hε : ε ≠ 0) : deriv (energia ε) β < 0 := by
  have hε2 : 0 < ε ^ 2 := lt_of_le_of_ne (sq_nonneg ε) (Ne.symm (pow_ne_zero 2 hε))
  have hw := peso_pos ε β
  have h1 : 0 < 1 + pesoDeGibbs ε β := by linarith
  have hx : 0 < ε ^ 2 * pesoDeGibbs ε β / (1 + pesoDeGibbs ε β) ^ 2 :=
    div_pos (mul_pos hε2 hw) (pow_pos h1 2)
  rw [deriv_energia]
  linarith

/-- ★★★ O GRADIENTE DA LEITURA: `dS/dβ = β·dE/dβ`, `dE/dβ < 0`, `dE = (1/β)·dS` e
    `T = ∂E/∂S = (dE/dβ)/(dS/dβ) = 1/β`. -/
theorem o_gradiente_da_leitura (ε β : ℝ) (hε : ε ≠ 0) (hβ : β ≠ 0) :
    deriv (entropia ε) β = β * deriv (energia ε) β ∧ deriv (energia ε) β < 0 ∧
      deriv (energia ε) β = (1 / β) * deriv (entropia ε) β ∧
      deriv (energia ε) β / deriv (entropia ε) β = 1 / β := by
  have hS := deriv_entropia ε β
  have hE := deriv_energia_neg ε β hε
  have hE' : deriv (energia ε) β ≠ 0 := hE.ne
  refine ⟨hS, hE, ?_, ?_⟩
  · rw [hS, ← mul_assoc, one_div_mul_cancel hβ, one_mul]
  · rw [hS, mul_comm, ← div_div, div_self hE']

/-- ★★★ SEM LEITURA NÃO HÁ GRADIENTE: em `β = 0` o estado é o Um inscrito `½·1`, `dS/dβ = 0` e
    `dE/dβ = −ε²/4`; nenhum `T` faz `dE = T·dS`. -/
theorem sem_leitura_nao_ha_gradiente (ε : ℝ) (hε : ε ≠ 0) :
    estadoDoPasso (pesoDeGibbs ε 0) = OAtratorSemEsconderijo.umAbsoluto ∧
      deriv (entropia ε) 0 = 0 ∧ deriv (energia ε) 0 = -(ε ^ 2 / 4) ∧
      ¬ ∃ T : ℝ, deriv (energia ε) 0 = T * deriv (entropia ε) 0 := by
  have h0 : pesoDeGibbs ε 0 = 1 := by
    unfold pesoDeGibbs
    simp
  have hS : deriv (entropia ε) 0 = 0 := by rw [deriv_entropia, zero_mul]
  have hE : deriv (energia ε) 0 = -(ε ^ 2 / 4) := by
    rw [deriv_energia, h0]
    norm_num
  refine ⟨by rw [h0]; exact o_polo_constante_e_o_um_inscrito, hS, hE, ?_⟩
  rintro ⟨T, hT⟩
  rw [hS, mul_zero, hE] at hT
  have hε2 : 0 < ε ^ 2 := lt_of_le_of_ne (sq_nonneg ε) (Ne.symm (pow_ne_zero 2 hε))
  linarith

/-! ## 4. H3 na leitura do PsiBit -/

theorem kappa_sobre_dois_pi {β : ℝ} (hβ : β ≠ 0) :
    2 * Real.pi / β / (2 * Real.pi) = 1 / β := by
  have h2π : 2 * Real.pi ≠ 0 := by positivity
  rw [div_div, mul_comm β, ← div_div, div_self h2π]

/-- ★★★ H3 NA LEITURA: `κ = 2π/β`, `δS = −dS/dβ`, `δQ = −dE/dβ`, `δA = 4G·δS`; Clausius sai do
    gradiente `dS/dβ = β·dE/dβ`. -/
def horizonteDaLeitura (ε β G : ℝ) (hβ : β ≠ 0) (hG : 0 < G) : HorizonEquilibriumData where
  kappa := 2 * Real.pi / β
  G := G
  G_pos := hG
  dA := 4 * G * -deriv (entropia ε) β
  dS := -deriv (entropia ε) β
  dQ := -deriv (energia ε) β
  area_entropy := by
    have h4 : (4 : ℝ) * G ≠ 0 := mul_ne_zero four_ne_zero hG.ne'
    exact (mul_div_cancel_left₀ _ h4).symm
  clausius := by
    rw [deriv_entropia, kappa_sobre_dois_pi hβ, mul_neg, ← mul_assoc, one_div_mul_cancel hβ,
      one_mul]

/-- ★★★★ H3 NASCE NA LEITURA DO PSIBIT: com H1 = `bitSusy`, H2 = o frame dos boosts do kernel e
    H3 = `horizonteDaLeitura`, a pêntada inteira dispara; `κ/2π = ∂E/∂S`, `δS > 0`, `δQ > 0`. -/
theorem o_H3_nasce_na_leitura_do_psibit (ε β G : ℝ) (hε : ε ≠ 0) (hβ : 0 < β) (hG : 0 < G) :
    ((0 < tracoDoBit.tau bitSusy.ker ∧ tracoDoBit.tau bitSusy.ker < ⊤) ∧
      tracoDoBit.tau bitSusy.ker / tracoDoBit.tau bitSusy.ker = 1 ∧
      (modularFrame⁻¹ * modularFrame = 1 ∧ LorentzByCongruence (solderMetric4 modularFrame⁻¹)) ∧
      (horizonteDaLeitura ε β G hβ.ne' hG).dQ = (horizonteDaLeitura ε β G hβ.ne' hG).kappa *
        (horizonteDaLeitura ε β G hβ.ne' hG).dA /
          (8 * Real.pi * (horizonteDaLeitura ε β G hβ.ne' hG).G)) ∧
    (horizonteDaLeitura ε β G hβ.ne' hG).kappa / (2 * Real.pi) =
      deriv (energia ε) β / deriv (entropia ε) β ∧
    0 < (horizonteDaLeitura ε β G hβ.ne' hG).dS ∧ 0 < (horizonteDaLeitura ε β G hβ.ne' hG).dQ := by
  have hE := deriv_energia_neg ε β hε
  refine ⟨emergence_master_full_triad bitSusy modularFrame modularFrame_det_isUnit
    (horizonteDaLeitura ε β G hβ.ne' hG), ?_, ?_, ?_⟩
  · show 2 * Real.pi / β / (2 * Real.pi) = deriv (energia ε) β / deriv (entropia ε) β
    rw [kappa_sobre_dois_pi hβ.ne', (o_gradiente_da_leitura ε β hε hβ.ne').2.2.2]
  · show 0 < -deriv (entropia ε) β
    rw [deriv_entropia]
    have := mul_neg_of_pos_of_neg hβ hE
    linarith
  · show 0 < -deriv (energia ε) β
    linarith

/-! ## 5. A unidade de fora é a compressão vista de dentro -/

/-- ★★★ A UNIDADE DE FORA É A COMPRESSÃO VISTA DE DENTRO: com `r = βε/2`, o peso é `e^{−2r}`, a
    polarização é `tanh r` (o compressor), e `κ·r = π·ε`, `κ/2π = ε/(2r)`. -/
theorem a_unidade_de_fora_e_a_compressao_vista_de_dentro (ε β c : ℝ) :
    pesoDeGibbs ε β = Real.exp (-(2 * (β * ε / 2))) ∧
      polarizacao (pesoDeGibbs ε β) = Real.tanh (β * ε / 2) ∧
      comprime c (β * ε / 2) = c * polarizacao (pesoDeGibbs ε β) ∧
      (β ≠ 0 → 2 * Real.pi / β * (β * ε / 2) = Real.pi * ε) ∧
      (β ≠ 0 → ε ≠ 0 → 2 * Real.pi / β / (2 * Real.pi) = ε / (2 * (β * ε / 2))) := by
  have h1 : pesoDeGibbs ε β = Real.exp (-(2 * (β * ε / 2))) := by
    unfold pesoDeGibbs
    rw [show 2 * (β * ε / 2) = β * ε by ring]
  have h2 : polarizacao (pesoDeGibbs ε β) = Real.tanh (β * ε / 2) := by
    rw [h1]
    exact a_polarizacao_e_o_compressor _
  refine ⟨h1, h2, ?_, fun hβ => ?_, fun hβ hε => ?_⟩
  · unfold comprime
    rw [h2]
  · rw [div_mul_eq_mul_div, div_eq_iff hβ]
    ring
  · rw [kappa_sobre_dois_pi hβ, show 2 * (β * ε / 2) = β * ε by ring, mul_comm β ε, ← div_div,
      div_self hε]

/-! ## 6. Parede: o estado de dentro não fixa a unidade -/

/-- ★★★ A COMPRESSÃO NÃO FIXA A UNIDADE: `(ε, β) ↦ (s·ε, β/s)` deixa o peso e a entropia iguais,
    multiplica a energia e `κ` por `s`. -/
theorem a_compressao_nao_fixa_a_unidade (ε β s : ℝ) (hs : s ≠ 0) :
    pesoDeGibbs (s * ε) (β / s) = pesoDeGibbs ε β ∧
      entropia (s * ε) (β / s) = entropia ε β ∧
      energia (s * ε) (β / s) = s * energia ε β ∧
      2 * Real.pi / (β / s) = s * (2 * Real.pi / β) := by
  have hp : pesoDeGibbs (s * ε) (β / s) = pesoDeGibbs ε β := by
    unfold pesoDeGibbs
    rw [div_mul_eq_mul_div, mul_div_assoc, mul_div_cancel_left₀ ε hs]
  have hE : energia (s * ε) (β / s) = s * energia ε β := by
    unfold energia
    rw [hp]
    ring
  refine ⟨hp, ?_, hE, ?_⟩
  · unfold entropia logZ
    rw [hp, hE, div_mul_eq_mul_div, mul_div_assoc, mul_div_cancel_left₀ _ hs]
  · rw [div_div_eq_mul_div]
    ring

/-- ★★★ O ESTADO DE DENTRO NÃO FIXA κ: com o mesmo peso e a mesma entropia, `κ` assume todo valor
    positivo. -/
theorem o_estado_de_dentro_nao_fixa_kappa (ε β : ℝ) (hβ : 0 < β) (k : ℝ) (hk : 0 < k) :
    ∃ s : ℝ, 0 < s ∧ pesoDeGibbs (s * ε) (β / s) = pesoDeGibbs ε β ∧
      entropia (s * ε) (β / s) = entropia ε β ∧ 2 * Real.pi / (β / s) = k := by
  have hβ' : β ≠ 0 := hβ.ne'
  have h2π : 2 * Real.pi ≠ 0 := by positivity
  have hs : 0 < k * β / (2 * Real.pi) := by positivity
  obtain ⟨hp, hS, -, hk'⟩ := a_compressao_nao_fixa_a_unidade ε β (k * β / (2 * Real.pi)) hs.ne'
  refine ⟨k * β / (2 * Real.pi), hs, hp, hS, ?_⟩
  rw [hk', div_mul_div_comm, div_eq_iff (mul_ne_zero h2π hβ')]
  ring

/-! ## 7. Num termo -/

open TGLExt.OGravitonEAImagemDaLeitura in
/-- ★★★★ O GRADIENTE É O ESPECTRO DE LEITURA: (i) o chão do hamiltoniano da leitura é o salto do
    kernel, `Lᴴ L = H ≥ 0` com `ε = 2·betatgl`, e o chão é o polo puro; (ii) a entropia é a
    conjugada de Legendre de `log Z`; (iii) `T = ∂E/∂S = 1/β`; (iv) sem leitura (`½·1`) não há
    gradiente; (v) H3 nasce na leitura e a pêntada dispara com `κ/2π = ∂E/∂S`; (vi) a unidade de
    fora é a compressão vista de dentro, `tanh r` = polarização e `κ·r = 2π·betatgl`; (vii) parede:
    o estado de dentro não fixa `κ`. -/
theorem o_gradiente_e_o_espectro_de_leitura (betatgl β G : ℝ) (hb : 0 < betatgl) (hβ : 0 < β)
    (hG : 0 < G) :
    ((saltoDe OAtratorSemEsconderijo.Pz 0 (Real.sqrt (2 * betatgl)))ᴴ *
        saltoDe OAtratorSemEsconderijo.Pz 0 (Real.sqrt (2 * betatgl)) =
      hamiltoniano (2 * betatgl) ∧ (hamiltoniano (2 * betatgl)).PosSemidef ∧
      ∀ v : Bool → ℂ, hamiltoniano (2 * betatgl) *ᵥ v = 0 ↔ v ∈ nucleoDoBit) ∧
    IsLeast (Set.range fun b => logZ (2 * betatgl) b + b * energia (2 * betatgl) β)
      (entropia (2 * betatgl) β) ∧
    deriv (energia (2 * betatgl)) β / deriv (entropia (2 * betatgl)) β = 1 / β ∧
    (¬ ∃ T : ℝ, deriv (energia (2 * betatgl)) 0 = T * deriv (entropia (2 * betatgl)) 0) ∧
    ((0 < tracoDoBit.tau bitSusy.ker ∧ tracoDoBit.tau bitSusy.ker < ⊤) ∧
      tracoDoBit.tau bitSusy.ker / tracoDoBit.tau bitSusy.ker = 1 ∧
      (modularFrame⁻¹ * modularFrame = 1 ∧ LorentzByCongruence (solderMetric4 modularFrame⁻¹)) ∧
      (horizonteDaLeitura (2 * betatgl) β G hβ.ne' hG).dQ =
        (horizonteDaLeitura (2 * betatgl) β G hβ.ne' hG).kappa *
          (horizonteDaLeitura (2 * betatgl) β G hβ.ne' hG).dA /
            (8 * Real.pi * (horizonteDaLeitura (2 * betatgl) β G hβ.ne' hG).G)) ∧
    (polarizacao (pesoDeGibbs (2 * betatgl) β) = Real.tanh (β * (2 * betatgl) / 2) ∧
      (horizonteDaLeitura (2 * betatgl) β G hβ.ne' hG).kappa * (β * (2 * betatgl) / 2) =
        Real.pi * (2 * betatgl)) ∧
    (∀ k : ℝ, 0 < k → ∃ s : ℝ, 0 < s ∧
      pesoDeGibbs (s * (2 * betatgl)) (β / s) = pesoDeGibbs (2 * betatgl) β ∧
      entropia (s * (2 * betatgl)) (β / s) = entropia (2 * betatgl) β ∧
      2 * Real.pi / (β / s) = k) := by
  have hε : 2 * betatgl ≠ 0 := by positivity
  obtain ⟨hL, hpsd⟩ := o_chao_da_leitura_e_o_salto_do_kernel betatgl hb.le
  obtain ⟨hpent, -, -, -⟩ := o_H3_nasce_na_leitura_do_psibit (2 * betatgl) β G hε hβ hG
  obtain ⟨-, hpol, -, hkr, -⟩ :=
    a_unidade_de_fora_e_a_compressao_vista_de_dentro (2 * betatgl) β 1
  exact ⟨⟨hL, hpsd, o_chao_e_o_polo_puro (2 * betatgl) hε⟩,
    a_entropia_e_a_conjugada_de_legendre (2 * betatgl) β,
    (o_gradiente_da_leitura (2 * betatgl) β hε hβ.ne').2.2.2,
    (sem_leitura_nao_ha_gradiente (2 * betatgl) hε).2.2.2, hpent, ⟨hpol, hkr hβ.ne'⟩,
    fun k hk => o_estado_de_dentro_nao_fixa_kappa (2 * betatgl) β hβ k hk⟩

end

end TGLExt.OGradienteDaLeitura
