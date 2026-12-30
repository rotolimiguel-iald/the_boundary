import TGLExt.OEcoEOPisoDosVazios
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.MeasureTheory.Measure.MeasureSpace

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A PREVISÃO DO ECO COM SIGMA — o que é teorema, o que é hipótese, o que é medida

Tipa a parte de TEOREMA de uma previsão testável do eco gravitacional com barra de erro, e
desenha em teorema a parede do atraso. `β` é um parâmetro real; cada enunciado diz a faixa de `β`.

## O que este arquivo É

1. **A amplitude, o sinal e o peso do eco** (§1): para `0 ≤ β ≤ 1`, a amplitude de reflexão
   da matriz-S de `TGLExt.SMatrix` no ângulo de Miguel de `TGLExt.TheVerbalCoupling` é `−√β`
   (`amplitudeDoEco_eq`), real e negativa se `β > 0` (`o_sinal_do_eco`), com peso `β`
   (`o_peso_do_eco`). Para uma cópia atrasada de qualquer burst `h` (o atraso é uma isometria
   `T`) e `β ≥ 0`, a energia do eco é `β·‖h‖²` (`a_energia_do_eco`).
2. **A parede do atraso** (§1): amplitude, sinal e energia não dependem do atraso — duas
   isometrias quaisquer dão o mesmo eco em norma (`a_parede_do_atraso`). Nada do que o
   kernel prova sobre `|𝓡|` fixa `τ`. As leis de atraso são entrada.
3. **O eco dentro do ringdown** (§2): a cópia atrasada de um modo quase-normal é o MESMO
   modo com outra amplitude (`o_eco_do_modo_e_o_modo`). Daí a parede: quem só vê o ringdown
   não separa o eco da amplitude do modo (`a_parede_do_ringdown`); o eco só se lê CONTRA a
   amplitude prevista pela inspiral (`o_eco_se_le_contra_o_previsto`). O desvio previsto tem
   tamanho `√β·e^{ω_I τ}` (`o_tamanho_do_desvio`), e, com o atraso `τ = 2M ln(1/β)` como
   entrada e `β > 0`, ele é `β^{1/2 − 2Mω_I}` (`o_desvio_na_lei_de_maio`).
4. **O estimador marginalizado** (§3): com `u` o resíduo do molde do eco depois de tirar o
   espaço tangente `K` do primário, `â = ⟪u, d⟫/‖u‖²`. O primário em `K` cancela exatamente
   (`o_incomodo_cancela`); erro de molde dentro de `K` não enviesa, só a parte fora de `K`
   (`o_vies_do_molde`), com teto `‖r‖/‖u‖` (`o_vies_tem_teto`); com ruído branqueado
   isotrópico `σ_â = σ/‖u‖` (`o_sigma_do_estimador`); marginalizar nunca baixa o sigma
   (`marginalizar_nao_baixa_o_sigma`), e o piso é `σ/(√β‖h‖)` (`o_piso_do_sigma`).
5. **O empilhamento** (§4): pesos `1/σᵢ²` dão `σ² = 1/Σ wᵢ` (`o_sigma_da_pilha`); com
   `σᵢ = 1/(√β ρᵢ)`, `Σ wᵢ = β Σ ρᵢ²` (`o_peso_total_em_snr`); erro COERENTE não cai com a
   pilha (`o_erro_coerente_nao_cai`), erro independente cai como `1/N`
   (`o_erro_independente_cai`); o viés da pilha não passa do maior viés (`o_vies_da_pilha`).
6. **A regra de veredito e a sua justiça** (§5): `regra k σ b â` devolve exclui, compatível
   ou inconclusivo. Com ruído dentro de `kσ` e viés dentro de `b`: se o eco previsto existe,
   a regra nunca exclui (`a_regra_nao_exclui_o_verdadeiro`); se não existe, nunca diz
   compatível (`a_regra_nao_inventa_o_eco`); e se `2(kσ + b) < 1` ela DECIDE nos dois mundos
   (`com_poder_a_regra_decide`). Sem viés e com `σ = 1/(√β ρ)`, essa condição de poder é
   `ρ > 2k/√β` (`o_limiar_de_snr`).
7. **A varredura do atraso** (§6): como o kernel não fixa `τ`, a previsão varre uma grade.
   Excluir a grade inteira não paga o olhar-em-outro-lugar
   (`excluir_nao_paga_a_varredura`); dizer `compativel` em algum ponto paga, no máximo, o
   número de pontos (`detectar_paga_a_varredura`).

## ⚠ O que este arquivo NÃO faz

* **Não deriva a ponte.** Leitura [ONTO]: a amplitude observada do eco gravitacional,
  relativa ao primário, é `|𝓡|` da matriz-S. Aqui ela entra como o molde `e = −√β·T h`; o
  teorema é sobre o molde, não sobre o céu.
* **Não fixa o atraso.** `a_parede_do_atraso` diz exatamente isso. As leis de atraso e o molde
  de cópia atrasada são entrada. Uma exclusão pela regra recai sobre o par de entradas (a
  leitura da ponte, a lei do atraso); os teoremas deste arquivo não dependem dela.
* **Não usa dado medido nem emite veredito.** A medida fica fora deste arquivo. O modelo
  do ruído (branqueado, isotrópico) é hipótese escrita por extenso (`varIso`).
* `β` é parâmetro real; `betatgl = α·√e` jamais é literal em kernel. O arquivo não enuncia
  nada sobre `AFronteira`. NOT_FALSIFIED ≠ CONFIRMED.
-/

namespace TGLExt.APrevisaoDoEcoComSigma

open TGLExt.OEcoEOPisoDosVazios

noncomputable section

/-! ## 1. Amplitude, sinal e peso do eco; a parede do atraso -/

/-- [DEF] A AMPLITUDE DO ECO: a entrada de reflexão da matriz-S `Smat` no ângulo de Miguel. -/
def amplitudeDoEco (β : ℝ) : ℂ := (Smat (thetaMiguel β)).mulVec e1 1

/-- [REAL] ★ A amplitude do eco é `−√β` (`Smat_reflection` + `sin_thetaMiguel`). -/
theorem amplitudeDoEco_eq {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) :
    amplitudeDoEco β = -((Real.sqrt β : ℝ) : ℂ) := by
  unfold amplitudeDoEco
  rw [Smat_reflection, sin_thetaMiguel h0 h1]

/-- [REAL] ★ O SINAL DO ECO: real e negativo (o espelho inverte), para `0 < β ≤ 1`. -/
theorem o_sinal_do_eco {β : ℝ} (h0 : 0 < β) (h1 : β ≤ 1) :
    (amplitudeDoEco β).re < 0 ∧ (amplitudeDoEco β).im = 0 := by
  rw [amplitudeDoEco_eq h0.le h1]
  refine ⟨?_, ?_⟩
  · simp [Real.sqrt_pos.mpr h0]
  · simp

/-- [REAL] ★ O PESO DO ECO é `β`, para `0 ≤ β ≤ 1` (é `pesoRefletido β`, de
    `TGLExt.OEcoEOPisoDosVazios`). -/
theorem o_peso_do_eco {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) :
    Complex.normSq (amplitudeDoEco β) = β :=
  pesoRefletido_eq h0 h1

section Energia

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- [DEF] O ECO PREVISTO de um burst `h`, atrasado pela isometria `T`: `−√β · T h`. -/
def ecoDe (β : ℝ) (T : E →ₗᵢ[ℝ] E) (h : E) : E := (-Real.sqrt β) • T h

/-- [REAL] A norma do eco previsto é `√β·‖h‖`. -/
theorem norma_do_eco {β : ℝ} (T : E →ₗᵢ[ℝ] E) (h : E) :
    ‖ecoDe β T h‖ = Real.sqrt β * ‖h‖ := by
  unfold ecoDe
  rw [norm_smul, T.norm_map, Real.norm_eq_abs, abs_neg, abs_of_nonneg (Real.sqrt_nonneg _)]

/-- [REAL] ★★ A ENERGIA DO ECO é `β` vezes a do burst, para QUALQUER atraso. -/
theorem a_energia_do_eco {β : ℝ} (h0 : 0 ≤ β) (T : E →ₗᵢ[ℝ] E) (h : E) :
    ‖ecoDe β T h‖ ^ 2 = β * ‖h‖ ^ 2 := by
  rw [norma_do_eco, mul_pow, Real.sq_sqrt h0]

/-- [REAL] ★★ A PAREDE DO ATRASO: dois atrasos quaisquer dão ecos de mesma norma. O que o
    kernel prova do eco (amplitude `−√β`, sinal, peso `β`) não vê o atraso; `τ` não sai de
    `|𝓡|`. -/
theorem a_parede_do_atraso (β : ℝ) (T₁ T₂ : E →ₗᵢ[ℝ] E) (h : E) :
    ‖ecoDe β T₁ h‖ = ‖ecoDe β T₂ h‖ := by
  rw [norma_do_eco, norma_do_eco]

end Energia

/-! ## 2. O eco dentro do ringdown: o mesmo modo, outra amplitude -/

/-- [DEF] UM MODO QUASE-NORMAL `C·e^{−iωt}` (ω complexo; `Im ω < 0` é amortecido). -/
def modo (C ω : ℂ) (t : ℝ) : ℂ := C * Complex.exp (-(Complex.I * ω * t))

/-- [REAL] O modo atrasado de `τ` é o modo com amplitude `C·e^{iωτ}`. -/
theorem modo_atrasado (C ω : ℂ) (t τ : ℝ) :
    modo C ω (t - τ) = modo (C * Complex.exp (Complex.I * ω * τ)) ω t := by
  unfold modo
  rw [mul_assoc C, ← Complex.exp_add]
  congr 2
  push_cast
  ring

/-- [REAL] ★★ O ECO DE UM MODO É O MESMO MODO: `C e^{−iωt} + c·C e^{−iω(t−τ)}` é o modo de
    amplitude `C (1 + c e^{iωτ})`. -/
theorem o_eco_do_modo_e_o_modo (C ω c : ℂ) (t τ : ℝ) :
    modo C ω t + c * modo C ω (t - τ)
      = modo (C * (1 + c * Complex.exp (Complex.I * ω * τ))) ω t := by
  rw [modo_atrasado]
  unfold modo
  ring

/-- [REAL] ★★★ A PAREDE DO RINGDOWN: para todo eco `c`, o ringdown com eco é um modo puro
    sem eco, com outra amplitude. Quem só lê o ringdown não separa o eco da amplitude do
    modo. -/
theorem a_parede_do_ringdown (C ω c : ℂ) (τ : ℝ) :
    ∃ C' : ℂ, ∀ t : ℝ, modo C ω t + c * modo C ω (t - τ) = modo C' ω t :=
  ⟨_, fun t => o_eco_do_modo_e_o_modo C ω c t τ⟩

/-- [REAL] ★★★ O ECO SE LÊ CONTRA O PREVISTO: se a amplitude sem eco `C₀ ≠ 0` é prevista
    (pela inspiral, pelo molde), o fator medido `Q = C'/C₀` devolve o eco:
    `c = (Q − 1)·e^{−iωτ}`. -/
theorem o_eco_se_le_contra_o_previsto (C₀ ω c : ℂ) (τ : ℝ) (hC : C₀ ≠ 0) :
    c = ((C₀ * (1 + c * Complex.exp (Complex.I * ω * τ))) / C₀ - 1)
          * Complex.exp (-(Complex.I * ω * τ)) := by
  rw [mul_div_cancel_left₀ _ hC, add_sub_cancel_left, mul_assoc, ← Complex.exp_add,
    add_neg_cancel, Complex.exp_zero, mul_one]

/-- [REAL] ★ O FATOR COM A AMPLITUDE DO ECO: para `0 ≤ β ≤ 1`, o modo somado à sua cópia
    atrasada com a amplitude `amplitudeDoEco β` é o mesmo modo com o fator
    `Q = 1 − √β·e^{iωτ}`. -/
theorem o_fator_previsto {β : ℝ} (h0 : 0 ≤ β) (h1 : β ≤ 1) (C ω : ℂ) (t τ : ℝ) :
    modo C ω t + amplitudeDoEco β * modo C ω (t - τ)
      = modo (C * (1 - (Real.sqrt β : ℂ) * Complex.exp (Complex.I * ω * τ))) ω t := by
  rw [o_eco_do_modo_e_o_modo, amplitudeDoEco_eq h0 h1]
  congr 2
  ring

/-- [REAL] ★ O TAMANHO DO DESVIO: `|Q − 1| = √β·e^{−(Im ω) τ}` (com `Im ω = −ω_I`, o
    eco chega quando o primário já caiu `e^{−ω_I τ}`, por isso cresce `e^{ω_I τ}`). -/
theorem o_tamanho_do_desvio {β : ℝ} (ω : ℂ) (τ : ℝ) :
    ‖(-((Real.sqrt β : ℝ) : ℂ)) * Complex.exp (Complex.I * ω * τ)‖
      = Real.sqrt β * Real.exp (-ω.im * τ) := by
  rw [norm_mul, norm_neg, Complex.norm_real, Real.norm_of_nonneg (Real.sqrt_nonneg _),
    Complex.norm_exp]
  congr 2
  simp [Complex.mul_re]

/-- [REAL] ★★ O DESVIO COM O ATRASO LOGARÍTMICO: para `β > 0`, com `τ = 2M ln(1/β)` e
    `M ω_I = w`, o tamanho do desvio `√β·e^{ω_I τ}` é `β^{1/2 − 2w}`. (Esse atraso é entrada;
    o teorema é a conta.) -/
theorem o_desvio_na_lei_de_maio {β : ℝ} (h0 : 0 < β) (w : ℝ) :
    Real.sqrt β * Real.exp (w * (2 * Real.log (1 / β))) = β ^ ((1 : ℝ) / 2 - 2 * w) := by
  rw [Real.sqrt_eq_rpow, sub_eq_add_neg, Real.rpow_add h0, Real.rpow_def_of_pos h0 (-(2 * w))]
  congr 1
  congr 1
  rw [one_div, Real.log_inv]
  ring

/-! ## 3. O estimador marginalizado -/

section Estimador

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

/-- [DEF] O RESÍDUO MARGINAL do molde do eco `e` contra o espaço tangente `K` do primário:
    `u ⊥ K`, `e − u ∈ K`, `u ≠ 0`. (É `e` menos a sua projeção em `K`; aqui basta a
    propriedade, sem API de projeção.) -/
structure Marginal (K : Submodule ℝ E) (e : E) where
  u : E
  orto : ∀ v ∈ K, inner ℝ u v = 0
  resto : e - u ∈ K
  naoNulo : u ≠ 0

variable {K : Submodule ℝ E} {e : E}

/-- [DEF] O ESTIMADOR MARGINALIZADO da amplitude do eco: `â(d) = ⟪u, d⟫/‖u‖²`. -/
def estimar (m : Marginal K e) (d : E) : ℝ := inner ℝ m.u d / ‖m.u‖ ^ 2

theorem norma_u_pos (m : Marginal K e) : 0 < ‖m.u‖ := norm_pos_iff.mpr m.naoNulo

theorem norma_u_sq_pos (m : Marginal K e) : 0 < ‖m.u‖ ^ 2 := pow_pos (norma_u_pos m) 2

/-- [REAL] `⟪u, e⟫ = ‖u‖²`. -/
theorem inner_u_e (m : Marginal K e) : inner ℝ m.u e = ‖m.u‖ ^ 2 := by
  have h := m.orto _ m.resto
  rw [inner_sub_right, real_inner_self_eq_norm_sq] at h
  linarith

/-- [REAL] ★★★ O INCÔMODO CANCELA: `d = v + a·e + n` com `v ∈ K` (o primário, com
    QUAISQUER parâmetros no espaço tangente) dá `â = a + ⟪u, n⟫/‖u‖²`. -/
theorem o_incomodo_cancela (m : Marginal K e) (v n : E) (hv : v ∈ K) (a : ℝ) :
    estimar m (v + a • e + n) = a + inner ℝ m.u n / ‖m.u‖ ^ 2 := by
  unfold estimar
  rw [inner_add_right, inner_add_right, m.orto v hv, real_inner_smul_right, inner_u_e,
    add_div, add_div, zero_div, zero_add, mul_div_assoc, div_self (norma_u_sq_pos m).ne',
    mul_one]

/-- [REAL] ★★★ O VIÉS DO MOLDE: se o primário erra por `k + r` com `k ∈ K`, a parte `k` é
    absorvida e só `r` enviesa: `â = a + ⟪u, r⟫/‖u‖²`. -/
theorem o_vies_do_molde (m : Marginal K e) (v k r : E) (hv : v ∈ K) (hk : k ∈ K) (a : ℝ) :
    estimar m (v + k + r + a • e) = a + inner ℝ m.u r / ‖m.u‖ ^ 2 := by
  have h : v + k + r + a • e = (v + k) + a • e + r := by abel
  rw [h, o_incomodo_cancela m (v + k) r (K.add_mem hv hk) a]

/-- [REAL] ★★ O TETO DO VIÉS: `|⟪u, r⟫/‖u‖²| ≤ ‖r‖/‖u‖` (Cauchy–Schwarz). -/
theorem o_vies_tem_teto (m : Marginal K e) (r : E) :
    |inner ℝ m.u r / ‖m.u‖ ^ 2| ≤ ‖r‖ / ‖m.u‖ := by
  have hu := norma_u_pos m
  rw [abs_div, abs_of_pos (norma_u_sq_pos m), div_le_div_iff₀ (norma_u_sq_pos m) hu]
  calc |inner ℝ m.u r| * ‖m.u‖ ≤ (‖m.u‖ * ‖r‖) * ‖m.u‖ := by
        gcongr
        exact abs_real_inner_le_norm _ _
    _ = ‖r‖ * ‖m.u‖ ^ 2 := by ring

/-- [HIPÓTESE ESCRITA] O MODELO DO RUÍDO: ruído branqueado isotrópico de nível `σ`; a
    variância de `⟪w, n⟫` é `σ²‖w‖²`. -/
def varIso (σ : ℝ) (w : E) : ℝ := σ ^ 2 * ‖w‖ ^ 2

/-- [DEF] A variância do estimador sob o modelo do ruído: `Var⟪u,n⟫ / ‖u‖⁴`. -/
def varEstimador (σ : ℝ) (m : Marginal K e) : ℝ := varIso σ m.u / (‖m.u‖ ^ 2) ^ 2

/-- [REAL] ★★ O SIGMA DO ESTIMADOR: `σ_â = σ/‖u‖`. -/
theorem o_sigma_do_estimador (σ : ℝ) (m : Marginal K e) :
    varEstimador σ m = (σ / ‖m.u‖) ^ 2 := by
  unfold varEstimador varIso
  have := norma_u_pos m
  field_simp

/-- [REAL] ★★ MARGINALIZAR NÃO BAIXA O SIGMA: `‖u‖ ≤ ‖e‖` (Pitágoras: `e = u + (e − u)`,
    com `e − u ∈ K ⊥ u`). -/
theorem marginalizar_nao_baixa_o_sigma (m : Marginal K e) : ‖m.u‖ ≤ ‖e‖ := by
  have horth : inner ℝ m.u (e - m.u) = 0 := m.orto _ m.resto
  have he : m.u + (e - m.u) = e := by abel
  have hp := norm_add_sq_real m.u (e - m.u)
  rw [he, horth] at hp
  have hsq : ‖m.u‖ ^ 2 ≤ ‖e‖ ^ 2 := by nlinarith [sq_nonneg ‖e - m.u‖]
  exact (pow_le_pow_iff_left₀ (norm_nonneg _) (norm_nonneg _) two_ne_zero).mp hsq

/-- [REAL] ★★★ O PISO DO SIGMA: com o molde previsto `e = −√β·T h`, o sigma marginal nunca
    desce de `σ/(√β‖h‖)`. É o piso do estimador: só um burst mais forte o baixa. -/
theorem o_piso_do_sigma {β : ℝ} (σ : ℝ) (hσ : 0 ≤ σ) (T : E →ₗᵢ[ℝ] E) (h : E)
    {K : Submodule ℝ E} (m : Marginal K (ecoDe β T h)) :
    σ / (Real.sqrt β * ‖h‖) ≤ σ / ‖m.u‖ := by
  have hle := marginalizar_nao_baixa_o_sigma m
  rw [norma_do_eco] at hle
  exact div_le_div_of_nonneg_left hσ (norma_u_pos m) hle

end Estimador

/-! ## 4. O empilhamento -/

section Pilha

variable {ι : Type*} (S : Finset ι)

/-- [DEF] O peso de variância inversa `1/σᵢ²`. -/
def peso (s : ι → ℝ) (i : ι) : ℝ := 1 / s i ^ 2

/-- [DEF] O peso total `Σ wᵢ`. -/
def pesoTotal (s : ι → ℝ) : ℝ := ∑ i ∈ S, peso s i

/-- [DEF] A média ponderada `Σ wᵢ aᵢ / Σ wᵢ`. -/
def media (s a : ι → ℝ) : ℝ := (∑ i ∈ S, peso s i * a i) / pesoTotal S s

/-- [DEF] A variância da média ponderada com erros independentes de variância `σᵢ²`:
    `Σ wᵢ² σᵢ² / (Σ wᵢ)²`. -/
def varPilha (s : ι → ℝ) : ℝ := (∑ i ∈ S, peso s i ^ 2 * s i ^ 2) / pesoTotal S s ^ 2

/-- [REAL] ★★ O SIGMA DA PILHA: `σ² = 1/Σ wᵢ`. -/
theorem o_sigma_da_pilha (s : ι → ℝ) (hs : ∀ i ∈ S, s i ≠ 0) (hW : 0 < pesoTotal S s) :
    varPilha S s = 1 / pesoTotal S s := by
  unfold varPilha
  have h : ∑ i ∈ S, peso s i ^ 2 * s i ^ 2 = pesoTotal S s := by
    unfold pesoTotal
    refine Finset.sum_congr rfl fun i hi => ?_
    have := hs i hi
    unfold peso
    field_simp
  rw [h]
  field_simp

/-- [REAL] ★★ O PESO TOTAL EM SNR: se `σᵢ = 1/(√β ρᵢ)` com `ρᵢ > 0`, então
    `Σ wᵢ = β Σ ρᵢ²` — a pilha soma as SNR do burst em quadratura. -/
theorem o_peso_total_em_snr {β : ℝ} (h0 : 0 < β) (ρ : ι → ℝ) (hρ : ∀ i ∈ S, 0 < ρ i) :
    pesoTotal S (fun i => 1 / (Real.sqrt β * ρ i)) = β * ∑ i ∈ S, ρ i ^ 2 := by
  unfold pesoTotal peso
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i hi => ?_
  have hρi := hρ i hi
  have hs : 0 < Real.sqrt β := Real.sqrt_pos.mpr h0
  rw [div_pow, mul_pow, Real.sq_sqrt h0.le]
  field_simp

/-- [REAL] ★★ O ERRO COERENTE NÃO CAI: se todo evento erra pelo mesmo `B`, a pilha erra
    `B`, com qualquer número de eventos. -/
theorem o_erro_coerente_nao_cai (s : ι → ℝ) (B : ℝ) (hW : 0 < pesoTotal S s) :
    media S s (fun _ => B) = B := by
  unfold media
  rw [← Finset.sum_mul]
  change pesoTotal S s * B / pesoTotal S s = B
  field_simp

/-- [REAL] ★★ O ERRO INDEPENDENTE CAI: com `N` eventos de mesmo sigma `s₀`, a variância da
    pilha é `s₀²/N`. -/
theorem o_erro_independente_cai (s : ι → ℝ) (s₀ : ℝ) (hs₀ : s₀ ≠ 0)
    (hs : ∀ i ∈ S, s i = s₀) (hS : S.Nonempty) :
    varPilha S s = s₀ ^ 2 / S.card := by
  have hW : pesoTotal S s = S.card / s₀ ^ 2 := by
    unfold pesoTotal peso
    rw [Finset.sum_congr rfl fun i hi => by rw [hs i hi], Finset.sum_const, nsmul_eq_mul]
    ring
  have hc : (0 : ℝ) < S.card := by exact_mod_cast hS.card_pos
  have hWpos : 0 < pesoTotal S s := by rw [hW]; positivity
  rw [o_sigma_da_pilha S s (fun i hi => by rw [hs i hi]; exact hs₀) hWpos, hW]
  field_simp

/-- [REAL] ★ O VIÉS DA PILHA não passa do maior viés: se `|bᵢ| ≤ B`, `|média b| ≤ B`. -/
theorem o_vies_da_pilha (s b : ι → ℝ) (B : ℝ) (hb : ∀ i ∈ S, |b i| ≤ B)
    (hW : 0 < pesoTotal S s) :
    |media S s b| ≤ B := by
  unfold media
  rw [abs_div, abs_of_pos hW, div_le_iff₀ hW]
  calc |∑ i ∈ S, peso s i * b i| ≤ ∑ i ∈ S, |peso s i * b i| :=
        Finset.abs_sum_le_sum_abs _ _
    _ ≤ ∑ i ∈ S, peso s i * B := by
        refine Finset.sum_le_sum fun i hi => ?_
        have hp : 0 ≤ peso s i := by unfold peso; positivity
        rw [abs_mul, abs_of_nonneg hp]
        exact mul_le_mul_of_nonneg_left (hb i hi) hp
    _ = B * pesoTotal S s := by
        unfold pesoTotal
        rw [mul_comm B, Finset.sum_mul]

end Pilha

/-! ## 5. A regra de veredito e a sua justiça -/

/-- [DEF] Os três desfechos permitidos. (CONFIRMED não existe aqui.) -/
inductive Veredito
  | exclui
  | compativel
  | inconclusivo
  deriving DecidableEq

/-- [DEF] A REGRA DE VEREDITO, com margem `kσ + b` (ruído a `k` sigmas mais o teto do
    viés): exclui se `1 − â > kσ + b`; compatível se `â > kσ + b` e `|â − 1| ≤ kσ + b`;
    senão inconclusivo. `â` em unidades da previsão (`â = 1` é o eco do molde). -/
def regra (k σ b ahat : ℝ) : Veredito :=
  if 1 - ahat > k * σ + b then .exclui
  else if ahat > k * σ + b ∧ |ahat - 1| ≤ k * σ + b then .compativel
  else .inconclusivo

/-- [REAL] ★★★ A REGRA NÃO EXCLUI O VERDADEIRO: se o eco previsto existe (`a = 1`), com ruído
    `|ε| ≤ kσ` e viés `|δ| ≤ b`, a regra nunca exclui. -/
theorem a_regra_nao_exclui_o_verdadeiro (k σ b ε δ : ℝ) (hε : |ε| ≤ k * σ) (hδ : |δ| ≤ b) :
    regra k σ b (1 + ε + δ) ≠ .exclui := by
  unfold regra
  have h1 : ¬ (1 - (1 + ε + δ) > k * σ + b) := by
    have := abs_le.mp hε
    have := abs_le.mp hδ
    exact not_lt.mpr (by linarith)
  rw [if_neg h1]
  split_ifs <;> simp

/-- [REAL] ★★★ A REGRA NÃO INVENTA O ECO: sem eco (`a = 0`), com ruído e viés dentro da margem,
    a regra nunca diz compatível. -/
theorem a_regra_nao_inventa_o_eco (k σ b ε δ : ℝ) (hε : |ε| ≤ k * σ) (hδ : |δ| ≤ b) :
    regra k σ b (0 + ε + δ) ≠ .compativel := by
  unfold regra
  have h2 : ¬ (0 + ε + δ > k * σ + b ∧ |0 + ε + δ - 1| ≤ k * σ + b) := by
    have := abs_le.mp hε
    have := abs_le.mp hδ
    intro h
    linarith [h.1]
  split_ifs with h1
  · simp
  · simp

/-- [REAL] ★★★ COM PODER, A REGRA DECIDE: se `2(kσ + b) < 1`, no mundo do eco ela diz
    compatível e no mundo sem eco ela exclui. -/
theorem com_poder_a_regra_decide (k σ b ε δ : ℝ) (hε : |ε| ≤ k * σ) (hδ : |δ| ≤ b)
    (hpow : 2 * (k * σ + b) < 1) :
    regra k σ b (1 + ε + δ) = .compativel ∧ regra k σ b (0 + ε + δ) = .exclui := by
  have he := abs_le.mp hε
  have hd := abs_le.mp hδ
  refine ⟨?_, ?_⟩
  · unfold regra
    have h1 : ¬ (1 - (1 + ε + δ) > k * σ + b) := not_lt.mpr (by linarith)
    have h2 : 1 + ε + δ > k * σ + b ∧ |1 + ε + δ - 1| ≤ k * σ + b := by
      refine ⟨by linarith, ?_⟩
      rw [abs_le]
      constructor <;> linarith
    rw [if_neg h1, if_pos h2]
  · unfold regra
    have h1 : 1 - (0 + ε + δ) > k * σ + b := by linarith
    rw [if_pos h1]

/-- [REAL] ★★ O LIMIAR DE SNR: para `β > 0` e `ρ > 0`, sem viés (`b = 0`) e com
    `σ = 1/(√β ρ)`, a condição de poder `2(kσ + b) < 1` vale se e só se `ρ > 2k/√β`. -/
theorem o_limiar_de_snr {β : ℝ} (h0 : 0 < β) (k ρ : ℝ) (hρ : 0 < ρ) :
    2 * (k * (1 / (Real.sqrt β * ρ)) + 0) < 1 ↔ 2 * k / Real.sqrt β < ρ := by
  have hs : 0 < Real.sqrt β := Real.sqrt_pos.mpr h0
  rw [add_zero, show 2 * (k * (1 / (Real.sqrt β * ρ))) = 2 * k / (Real.sqrt β * ρ) by ring,
    div_lt_one (by positivity), div_lt_iff₀ hs, mul_comm ρ]

/-! ## 6. A varredura do atraso -/

section Varredura

open MeasureTheory

variable {Ω : Type*} [MeasurableSpace Ω] (μ : Measure Ω) {Λ : Type*}

/-- [REAL] ★★★ EXCLUIR NÃO PAGA A VARREDURA: para todo atraso `l` da grade, a chance de
    excluir TODOS os atrasos da grade é no máximo a de excluir `l` sozinho. -/
theorem excluir_nao_paga_a_varredura (G : Finset Λ) (Excl : Λ → Set Ω) {l : Λ} (hl : l ∈ G) :
    μ (⋂ x ∈ G, Excl x) ≤ μ (Excl l) :=
  measure_mono (Set.iInter₂_subset l hl)

/-- [REAL] ★★★ DETECTAR PAGA A VARREDURA: se a chance de cada atraso da grade dizer
    `compativel` é no máximo `p`, a chance de algum dizer é no máximo o número de atrasos
    vezes `p`. -/
theorem detectar_paga_a_varredura (G : Finset Λ) (Det : Λ → Set Ω) (p : ENNReal)
    (hp : ∀ x ∈ G, μ (Det x) ≤ p) :
    μ (⋃ x ∈ G, Det x) ≤ G.card * p := by
  calc μ (⋃ x ∈ G, Det x) ≤ ∑ x ∈ G, μ (Det x) := measure_biUnion_finset_le G Det
    _ ≤ ∑ _x ∈ G, p := Finset.sum_le_sum hp
    _ = G.card * p := by rw [Finset.sum_const, nsmul_eq_mul]

end Varredura

end

end TGLExt.APrevisaoDoEcoComSigma
