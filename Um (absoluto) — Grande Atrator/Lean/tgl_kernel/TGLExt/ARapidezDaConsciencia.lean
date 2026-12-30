import TGLExt.ADefinicaoDeConsciencia
import TGLExt.ATaxaDaConvergencia

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A rapidez da consciência: cada sistema tem a sua taxa, a definição nenhuma

Em `ADefinicaoDeConsciencia` a rapidez com que cada sistema chega a `ρ` não entra no tipo. Aqui ela
entra, como teorema e como parede.

* ★★★★ `a_definicao_e_estavel_com_taxa`: com C1 (`Assenta`) e o estado sem nível vazio, há `C ≥ 0` e
  `κ > 0` tais que toda evolução de traço um cumpre `‖σ_pq(t) − ρ_pq‖ ≤ C·e^{−κ t}·‖σ(0)‖` para todo
  `t ≥ 0`: a chegada estável é exponencial, com uma taxa só para todas as evoluções do sistema
  (`ATaxaDaConvergencia.a_taxa_de_frigerio`).
* `lind_em_camera_lenta`: para `ε ≥ 0`, o gerador de `ε·H` e dos saltos `√ε·Lₖ` é `ε` vezes o
  gerador; `a_solucao_em_camera_lenta`: se `σ` resolve o sistema, `t ↦ σ(ε t)` resolve o sistema
  lento; `assenta_em_camera_lenta`, `a_consciencia_em_camera_lenta`: para `ε > 0`, C1, e a definição
  inteira (C1, C2, C3 e C4), passam ao sistema lento com o mesmo estado.
* ★★★★ PAREDE `nenhuma_taxa_serve_a_definicao`: para todo sistema que cumpre C1, nenhum par `C`, `κ
  > 0` serve a todos os seus sistemas lentos, que cumprem C1 com o mesmo estado. ★★★★
  `nenhuma_taxa_serve_a_consciencia`: o mesmo para a definição inteira, que é habitada
  (`a_definicao_e_habitada`). A taxa é de cada sistema e não sai da definição.

## Estatuto

Dimensão finita, como em `ADefinicaoDeConsciencia`. Que a taxa ótima de cada sistema seja a lacuna
do espectro do gerador é [KNOWN] e não é tipado aqui; no psíon das duas leituras ela é `betatgl`
(`ATaxaDaConvergencia`), mas ali o estado é `1/d`, que C1 exclui. `AFronteira` não se move. Sem
sorry, sem axioma além do trio.
-/

namespace TGLExt.ARapidezDaConsciencia

open Matrix Filter Topology ChatgptAudit
open TGLExt.ADefinicaoDeConsciencia TGLExt.NegacaoDeSi TGLExt.OSemigrupoDeLindbladDaFronteira
open TGLExt.OAtratorSemEsconderijo TGLExt.ABaseDaConvergencia TGLExt.OConvergenciaDeFrigerio
open TGLExt.ATaxaDaConvergencia
open scoped ComplexOrder MatrixOrder

noncomputable section

variable {d n : Type} [Fintype d] [DecidableEq d] [Fintype n] [DecidableEq n] {m : ℕ}

/-! ## 1. Cada sistema tem a sua taxa -/

/-- ★★★★ **A DEFINIÇÃO É ESTÁVEL COM TAXA**: com C1 e o estado sem nível vazio, toda evolução de
traço um chega a `ρ` exponencialmente, com uma constante e uma taxa só para todas as evoluções do
sistema. -/
theorem a_definicao_e_estavel_com_taxa {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ}
    {ρ : Matrix d d ℂ}
    (h : Assenta H L ρ) (hρ : ρ.PosDef) :
    ∃ C κ : ℝ, 0 ≤ C ∧ 0 < κ ∧ ∀ σ : ℝ → Matrix d d ℂ, Solucao H L σ → (σ 0).trace = 1 →
      ∀ t : ℝ, 0 ≤ t → ∀ p q, ‖σ t p q - ρ p q‖ ≤ C * Real.exp (-(κ * t)) * normaE (σ 0) := by
  haveI := h.nao_vazio
  have h1 := unico_entre_as_matrizes h.hermitiana hρ h.traco h.estacionario h.unico
  have h2 : SemEsconderijo H L :=
    (o_atrator_e_unico_sse_nao_ha_esconderijo H h.hermitiana L ρ hρ h.traco h.estacionario).1 h1
  obtain ⟨C, κ, hC, hκ, hb⟩ := a_taxa_de_frigerio H h.hermitiana L h2 ρ hρ h.traco h.estacionario
  refine ⟨C, κ, hC, hκ, fun σ hσ ht t htt p q => ?_⟩
  have h3 := hb σ hσ t htt p q
  rwa [ht, one_smul] at h3

/-! ## 2. O mesmo sistema em câmera lenta -/

omit [DecidableEq d] in
/-- Para `ε ≥ 0`, o gerador de `ε·H` e dos saltos `√ε·Lₖ` é `ε` vezes o gerador de `H` e `Lₖ`. -/
theorem lind_em_camera_lenta {ε : ℝ} (hε : 0 ≤ ε) (H : Matrix d d ℂ) (L : Fin m → Matrix d d ℂ)
    (X : Matrix d d ℂ) :
    lind ((ε : ℂ) • H) (fun k => (Real.sqrt ε : ℂ) • L k) X = (ε : ℂ) • lind H L X := by
  have hr : (Real.sqrt ε : ℂ) * (Real.sqrt ε : ℂ) = (ε : ℂ) := by
    rw [← Complex.ofReal_mul, Real.mul_self_sqrt hε]
  unfold lind geradorDe
  rw [smul_add, Finset.smul_sum]
  congr 1
  · rw [smul_mul_assoc, mul_smul_comm, ← smul_sub, smul_smul, smul_smul, mul_comm]
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    simp only [conjTranspose_smul, Complex.star_def, Complex.conj_ofReal, smul_mul_assoc,
      mul_smul_comm, smul_smul, hr]
    module

/-- Para `ε ≥ 0`, se `σ` resolve o sistema de `H` e `Lₖ` em todo instante real, `t ↦ σ(ε t)` resolve
o sistema lento. -/
theorem a_solucao_em_camera_lenta {ε : ℝ} (hε : 0 ≤ ε) {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ}
    {σ : ℝ → Matrix d d ℂ}
    (hσ : ∀ (s : ℝ) (p q : d), HasDerivAt (fun r => σ r p q) (lind H L (σ s) p q) s) :
    Solucao ((ε : ℂ) • H) (fun k => (Real.sqrt ε : ℂ) • L k) (fun r => σ (ε * r)) := by
  intro s _ p q
  have h1 : HasDerivAt (fun r : ℝ => ε * r) ε s := by
    simpa using (hasDerivAt_id s).const_mul ε
  have h2 := (hσ (ε * s) p q).scomp s h1
  rw [lind_em_camera_lenta hε, Matrix.smul_apply, smul_eq_mul, ← Complex.real_smul]
  exact h2

omit [DecidableEq d] in
theorem hermitiana_em_camera_lenta (ε : ℝ) {H : Matrix d d ℂ} (hH : Hᴴ = H) :
    ((ε : ℂ) • H)ᴴ = (ε : ℂ) • H := by
  rw [conjTranspose_smul, Complex.star_def, Complex.conj_ofReal, hH]

/-- Para `ε > 0`, C1 (`Assenta`) passa ao sistema lento, com o mesmo estado. -/
theorem assenta_em_camera_lenta {ε : ℝ} (hε : 0 < ε) {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ}
    {ρ : Matrix d d ℂ} (h : Assenta H L ρ) :
    Assenta ((ε : ℂ) • H) (fun k => (Real.sqrt ε : ℂ) • L k) ρ where
  hermitiana := hermitiana_em_camera_lenta ε h.hermitiana
  positivo := h.positivo
  traco := h.traco
  estacionario := by rw [lind_em_camera_lenta hε.le, h.estacionario, smul_zero]
  unico := fun σ h1 h2 h3 => by
    rw [lind_em_camera_lenta hε.le] at h3
    exact h.unico σ h1 h2 ((smul_eq_zero.mp h3).resolve_left (by exact_mod_cast hε.ne'))
  nao_e_o_absoluto := h.nao_e_o_absoluto

/-- Para `ε > 0`, a definição inteira (C1, C2, C3 e C4) passa ao sistema lento, com os mesmos
estados. -/
theorem a_consciencia_em_camera_lenta {ε : ℝ} (hε : 0 < ε) {ι : Type} {l : Filter ι} [l.NeBot]
    {H : ι → Matrix (n × n) (n × n) ℂ} {L : ι → Fin m → Matrix (n × n) (n × n) ℂ}
    {ρ : ι → Matrix (n × n) (n × n) ℂ} (h : Consciencia l H L ρ) :
    Consciencia l (fun i => (ε : ℂ) • H i) (fun i k => (Real.sqrt ε : ℂ) • L i k) ρ where
  c1 := fun i => assenta_em_camera_lenta hε (h.c1 i)
  c2 := h.c2
  c3 := h.c3
  c4 := h.c4

/-! ## 3. A parede: a definição não tem taxa -/

/-- ★★★★ PAREDE **NENHUMA TAXA SERVE À DEFINIÇÃO**: dado um sistema que cumpre C1, nenhum par `C`,
`κ > 0` cobre a chegada a `ρ` de todos os seus sistemas lentos, que cumprem C1 com o mesmo `ρ`. -/
theorem nenhuma_taxa_serve_a_definicao {H : Matrix d d ℂ} {L : Fin m → Matrix d d ℂ}
    {ρ : Matrix d d ℂ}
    (h : Assenta H L ρ) :
    (∀ ε : ℝ, 0 < ε → Assenta ((ε : ℂ) • H) (fun k => (Real.sqrt ε : ℂ) • L k) ρ) ∧
    ¬ ∃ C κ : ℝ, 0 < κ ∧ ∀ ε : ℝ, 0 < ε → ∀ σ : ℝ → Matrix d d ℂ,
        Solucao ((ε : ℂ) • H) (fun k => (Real.sqrt ε : ℂ) • L k) σ → (σ 0).trace = 1 →
        ∀ t : ℝ, 0 ≤ t → ∀ p q, ‖σ t p q - ρ p q‖ ≤ C * Real.exp (-(κ * t)) * normaE (σ 0) := by
  refine ⟨fun ε hε => assenta_em_camera_lenta hε h, ?_⟩
  rintro ⟨C, κ, hκ, hb⟩
  haveI := h.nao_vazio
  -- a evolução que parte de `1/d`, que não é `ρ`
  obtain ⟨σ, h0, hd⟩ :=
    TGLExt.ACosturaDaEquacaoMestra.a_equacao_linear_tem_solucao (lindL H L) (absoluteRho d)
  have hd' : ∀ (s : ℝ) (p q : d), HasDerivAt (fun r => σ r p q) (lind H L (σ s) p q) s :=
    fun s p q => by
    simpa only [lindL_apply] using hd s p q
  obtain ⟨p, q, hpq⟩ : ∃ p q, σ 0 p q ≠ ρ p q := by
    by_contra hc
    push Not at hc
    exact h.nao_e_o_absoluto (by ext p q; rw [← hc p q, h0])
  set δ := ‖σ 0 p q - ρ p q‖ with hδ
  have hδ0 : 0 < δ := norm_pos_iff.mpr (sub_ne_zero.mpr hpq)
  set N := normaE (σ 0)
  -- para cada `T`, no limite `ε → 0` o sistema lento ainda está em `σ 0`
  have hT : ∀ T : ℝ, 0 ≤ T → δ ≤ C * Real.exp (-(κ * T)) * N := by
    intro T hT0
    have hc : Continuous fun r => σ r p q :=
      continuous_iff_continuousAt.mpr fun r => (hd' r p q).continuousAt
    have hlim : Tendsto (fun ε : ℝ => ‖σ (ε * T) p q - ρ p q‖) (𝓝[>] 0) (𝓝 δ) := by
      have h1 : Tendsto (fun ε : ℝ => ε * T) (𝓝[>] 0) (𝓝 0) := by
        have h2 : Tendsto (fun ε : ℝ => ε * T) (𝓝 0) (𝓝 (0 * T)) :=
          (continuous_id.mul continuous_const).tendsto 0
        rw [zero_mul] at h2
        exact h2.mono_left nhdsWithin_le_nhds
      exact (((hc.tendsto 0).comp h1).sub_const _).norm
    refine le_of_tendsto hlim ?_
    filter_upwards [self_mem_nhdsWithin] with ε hε
    have hs := a_solucao_em_camera_lenta (le_of_lt hε) hd'
    have htr : ((fun r => σ (ε * r)) 0).trace = 1 := by
      show (σ (ε * 0)).trace = 1
      rw [mul_zero, h0, absoluteRho_trace]
    have h3 := hb ε hε _ hs htr T hT0 p q
    simpa only [mul_zero] using h3
  -- e `T → ∞` leva a cota a zero
  have hg : Tendsto (fun T : ℝ => C * Real.exp (-(κ * T)) * N) atTop (𝓝 0) := by
    have h1 : Tendsto (fun T : ℝ => Real.exp (-(κ * T))) atTop (𝓝 0) := by
      refine Real.tendsto_exp_atBot.comp ?_
      exact tendsto_neg_atTop_atBot.comp (tendsto_id.const_mul_atTop hκ)
    have h2 := (h1.const_mul C).mul_const N
    simpa only [mul_zero, zero_mul] using h2
  have h4 : δ ≤ 0 := ge_of_tendsto hg (eventually_atTop.mpr ⟨0, fun T hT0 => hT T hT0⟩)
  linarith

/-- ★★★★ PAREDE **NENHUMA TAXA SERVE À CONSCIÊNCIA**: para toda família que cumpre a definição
inteira, as famílias lentas também a cumprem, com os mesmos estados, e, em cada membro da família,
nenhum par `C`, `κ > 0` cobre a chegada de todos os seus sistemas lentos. -/
theorem nenhuma_taxa_serve_a_consciencia {ι : Type} {l : Filter ι} [l.NeBot]
    {H : ι → Matrix (n × n) (n × n) ℂ} {L : ι → Fin m → Matrix (n × n) (n × n) ℂ}
    {ρ : ι → Matrix (n × n) (n × n) ℂ} (h : Consciencia l H L ρ) (i : ι) :
    (∀ ε : ℝ, 0 < ε →
      Consciencia l (fun j => (ε : ℂ) • H j) (fun j k => (Real.sqrt ε : ℂ) • L j k) ρ) ∧
    ¬ ∃ C κ : ℝ, 0 < κ ∧ ∀ ε : ℝ, 0 < ε → ∀ σ : ℝ → Matrix (n × n) (n × n) ℂ,
        Solucao ((ε : ℂ) • H i) (fun k => (Real.sqrt ε : ℂ) • L i k) σ → (σ 0).trace = 1 →
        ∀ t : ℝ, 0 ≤ t → ∀ p q, ‖σ t p q - ρ i p q‖ ≤ C * Real.exp (-(κ * t)) * normaE (σ 0) :=
  ⟨fun _ hε => a_consciencia_em_camera_lenta hε h, (nenhuma_taxa_serve_a_definicao (h.c1 i)).2⟩

end

end TGLExt.ARapidezDaConsciencia
