import TGLExt.AEntropiaRelativa
import TGLExt.APositividadeDoLindblad
import TGLExt.Ergodicity
import TGLExt.OTracoDaSolucao

/-!
# O Lyapunov de Spohn: a entropia relativa ao atrator só desce

Usa o traço da solução (`TGLExt.OTracoDaSolucao`) e a convergência com estado fiel
(`TGLExt.OConvergenciaDeFrigerio`), que diz para onde toda solução vai quando não há esconderijo.
Aqui se prova que a entropia relativa a um estacionário fiel não cresce ao longo da solução.

* ★★★ `kadison_schwarz_no_tempo`: `tr(X(T)ᴴX(T) ρ(0)) ≤ tr(X(0)ᴴX(0) ρ(T))`.
* ★★★★ `a_entropia_entre_duas_solucoes_nao_cresce`: `S(ρ(t)‖σ(t))` não cresce, com `H`
  autoadjunto, saltos QUAISQUER, `ρ(0) ≥ 0` e `σ(0) > 0`.
* ★★★★ `o_lyapunov_de_spohn`: com `σ` estacionário fiel, `ρ(0) ≥ 0` e `tr ρ(0) = tr σ`,
  `S(ρ(t)‖σ)` não cresce e não é negativa [KNOWN: Spohn 1978; Lindblad 1975].
* ★★★★ `a_producao_de_entropia_nao_e_negativa`: `Re tr(𝓛(ρ)(log ρ − log σ)) ≤ 0` em todo `ρ`
  positivo definido, com `σ` estacionário fiel.
* ★★★★ `a_entropia_vai_a_zero_sse_nao_ha_esconderijo`: com `σ` estacionário fiel de traço um, a
  entropia relativa a `σ` vai a zero em toda solução que parte de um estado SE E SOMENTE SE não
  há esconderijo; ★★★ `o_lyapunov_so_para_no_atrator`.
* ★★★★ `a_seta_do_tempo_sse_balanco_nulo`: a entropia de von Neumann não decresce em toda solução
  que parte de um estado SE E SOMENTE SE `∑ (LLᴴ − LᴴL) = 0`. PAREDE: com balanço não nulo ela
  desce em alguma solução; o que não cresce, com estacionário fiel, é a entropia RELATIVA.

Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OLyapunovDeSpohn

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OAtratorSemEsconderijo
open TGLExt.ABaseDaConvergencia TGLExt.ANormaPesadaDoEstadoFiel TGLExt.OConvergenciaDeFrigerio
open TGLExt.OsSaltosNaoAutoadjuntos TGLExt.APositividadeDoLindblad TGLExt.AEntropiaRelativa
open scoped ComplexOrder

variable {ι : Type} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-! ## 1. Kadison–Schwarz no tempo -/

/-- ★★★ `tr(X(T)ᴴX(T) ρ(0)) ≤ tr(X(0)ᴴX(0) ρ(T))`, para todo Hamiltoniano autoadjunto e todos os
    saltos, ao longo de uma solução positiva `ρ`. -/
theorem kadison_schwarz_no_tempo (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (ρ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ) (h0 : (ρ 0).PosSemidef) (X : ℝ → Matrix ι ι ℂ)
    (hX : ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => X r p q) (lindDual H L (X s) p q) s)
    (T : ℝ) (hT : 0 ≤ T) :
    (trace ((X T)ᴴ * X T * ρ 0)).re ≤ (trace ((X 0)ᴴ * X 0 * ρ T)).re := by
  let A : ℝ → Matrix ι ι ℂ := fun s => X (T - s)
  have hA : ∀ s p q, HasDerivAt (fun r => A r p q) ((-(lindDual H L (A s))) p q) s := by
    intro s p q
    have h := (hX (T - s) p q).comp_const_sub T s
    simpa [A] using h
  have hd : ∀ s, 0 ≤ s → HasDerivAt (fun r => (trace ((A r)ᴴ * A r * ρ r)).re)
      (∑ k, normaP (ρ s) (L k * A s - A s * L k)) s := by
    intro s hs
    have h1 := deriva_produto (fun r => (A r)ᴴ) A (-(lindDual H L (A s)))ᴴ (-(lindDual H L (A s))) s
      (deriva_adjunto A _ s (hA s)) (hA s)
    have h2 := deriva_produto (fun r => (A r)ᴴ * A r) ρ _ (lind H L (ρ s)) s h1 (hρ s hs)
    have h3 := deriva_parte_real _ _ s (deriva_traco _ _ s h2)
    refine h3.congr_deriv ?_
    have hsq := a_dissipacao_e_um_quadrado H L (A s)
    rw [o_dual_guarda_o_adjunto H hH L] at hsq
    have e : trace (((-(lindDual H L (A s)))ᴴ * A s + (A s)ᴴ * -(lindDual H L (A s))) * ρ s
        + (A s)ᴴ * A s * lind H L (ρ s))
        = trace ((∑ k, (L k * A s - A s * L k)ᴴ * (L k * A s - A s * L k)) * ρ s) := by
      rw [← hsq, Matrix.trace_add, o_dual_e_o_transposto_pelo_traco, ← Matrix.trace_add,
        ← Matrix.add_mul]
      congr 2
      rw [conjTranspose_neg, Matrix.neg_mul, Matrix.mul_neg]
      abel
    rw [e, Matrix.sum_mul, Matrix.trace_sum, Complex.re_sum]
    rfl
  have hmono : MonotoneOn (fun r => (trace ((A r)ᴴ * A r * ρ r)).re) (Set.Icc 0 T) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 T)
      (fun s hs => (hd s hs.1).continuousAt.continuousWithinAt) ?_ ?_
    · intro s hs
      rw [interior_Icc] at hs
      exact (hd s hs.1.le).differentiableAt.differentiableWithinAt
    · intro s hs
      rw [interior_Icc] at hs
      rw [(hd s hs.1.le).deriv]
      exact Finset.sum_nonneg fun k _ => normaP_nonneg
        (o_lindblad_e_positivo H hH L ρ hρ h0 s hs.1.le) _
  have h := hmono ⟨le_rfl, hT⟩ ⟨hT, le_rfl⟩ hT
  simpa [A] using h

/-! ## 2. A entropia relativa não cresce -/

theorem a_solucao_no_tempo_deslocado (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (ρ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ) (a : ℝ) (ha : 0 ≤ a) :
    Solucao H L (fun r => ρ (a + r)) := fun s hs p q =>
  (hρ (a + s) (add_nonneg ha hs) p q).comp_const_add a s

theorem do_zero_ao_tempo (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (ρ σ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ) (hσ : Solucao H L σ)
    (h0 : (ρ 0).PosSemidef) (hs0 : (σ 0).PosDef) (T : ℝ) (hT : 0 ≤ T) :
    entropiaRelativa (ρ T) (σ T) ≤ entropiaRelativa (ρ 0) (σ 0) := by
  refine o_criterio_das_sondas h0 hs0 (o_lindblad_e_positivo H hH L ρ hρ h0 T hT)
    (o_fiel_continua_fiel H hH L σ hσ hs0 T hT)
    (TGLExt.OTracoDaSolucao.o_traco_de_uma_solucao_nao_se_move H L ρ hρ T hT) fun t ht X₀ => ?_
  obtain ⟨X, hX0, hXd, -⟩ := a_imagem_de_heisenberg_e_bem_posta H L X₀
  have hXa : ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => (X r)ᴴ p q)
      (lindDual H L (X s)ᴴ p q) s := by
    intro s p q
    rw [o_dual_guarda_o_adjunto H hH L]
    exact deriva_adjunto X _ s (hXd s) p q
  have h1 : trace (X₀ᴴ * ρ T) = trace ((X T)ᴴ * ρ 0) := by
    have h := a_dualidade_das_imagens H L ρ hρ (fun r => (X r)ᴴ) hXa T hT
    rw [Matrix.trace_mul_comm, Matrix.trace_mul_comm (X T)ᴴ, ← h, hX0]
  have h2 := kadison_schwarz_no_tempo H hH L ρ hρ h0 X hXd T hT
  have h3 := kadison_schwarz_no_tempo H hH L σ hσ hs0.posSemidef (fun r => (X r)ᴴ) hXa T hT
  simp only [conjTranspose_conjTranspose] at h3
  rw [hX0] at h2 h3
  refine ⟨X T, ?_⟩
  unfold sonda
  rw [h1]
  have h4 := mul_le_mul_of_nonneg_left h2 ht
  linarith

/-- ★★★★ ENTRE DUAS SOLUÇÕES A ENTROPIA RELATIVA NÃO CRESCE: `H` autoadjunto, saltos quaisquer,
    `ρ(0) ≥ 0` e `σ(0) > 0`. -/
theorem a_entropia_entre_duas_solucoes_nao_cresce (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (ρ σ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ)
    (hσ : Solucao H L σ) (h0 : (ρ 0).PosSemidef) (hs0 : (σ 0).PosDef) (s t : ℝ) (hs : 0 ≤ s)
    (hst : s ≤ t) : entropiaRelativa (ρ t) (σ t) ≤ entropiaRelativa (ρ s) (σ s) := by
  have h := do_zero_ao_tempo H hH L (fun r => ρ (s + r)) (fun r => σ (s + r))
    (a_solucao_no_tempo_deslocado H L ρ hρ s hs) (a_solucao_no_tempo_deslocado H L σ hσ s hs)
    (by simpa using o_lindblad_e_positivo H hH L ρ hρ h0 s hs)
    (by simpa using o_fiel_continua_fiel H hH L σ hσ hs0 s hs) (t - s) (sub_nonneg.mpr hst)
  simpa using h

theorem o_estacionario_e_solucao (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (σ : Matrix ι ι ℂ) (hst : lind H L σ = 0) : Solucao H L (fun _ => σ) := by
  intro s _ p q
  rw [hst]
  exact deriva_constante σ s p q

/-- ★★★★ O LYAPUNOV DE SPOHN [KNOWN: Spohn 1978; Lindblad 1975]: com `σ` estacionário fiel, `H`
    autoadjunto, saltos quaisquer, `ρ(0) ≥ 0` e `tr ρ(0) = tr σ`, `t ↦ S(ρ(t)‖σ)` não cresce em
    `[0, ∞)` e não é negativa. -/
theorem o_lyapunov_de_spohn (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (σ : Matrix ι ι ℂ) (hσ : σ.PosDef) (hst : lind H L σ = 0) (ρ : ℝ → Matrix ι ι ℂ)
    (hρ : Solucao H L ρ) (h0 : (ρ 0).PosSemidef) (ht0 : trace (ρ 0) = trace σ) :
    (∀ s t, 0 ≤ s → s ≤ t → entropiaRelativa (ρ t) σ ≤ entropiaRelativa (ρ s) σ) ∧
      ∀ t, 0 ≤ t → 0 ≤ entropiaRelativa (ρ t) σ := by
  refine ⟨fun s t hs hst' => a_entropia_entre_duas_solucoes_nao_cresce H hH L ρ (fun _ => σ) hρ
    (o_estacionario_e_solucao H L σ hst) h0 hσ s t hs hst', fun t ht => ?_⟩
  exact a_entropia_relativa_nao_e_negativa (o_lindblad_e_positivo H hH L ρ hρ h0 t ht) hσ
    ((TGLExt.OTracoDaSolucao.o_traco_de_uma_solucao_nao_se_move H L ρ hρ t ht).trans ht0)

/-! ## 3. A desigualdade de Spohn no gerador: a produção de entropia não é negativa -/

/-- A identidade dos três estados. -/
theorem os_tres_estados (r ρ σ : Matrix ι ι ℂ) :
    entropiaRelativa r σ - entropiaRelativa ρ σ - entropiaRelativa r ρ
      = (trace ((r - ρ) * (logRho ρ - logRho σ))).re := by
  unfold entropiaRelativa ModularRemainderDensity.relativeEntropy
  simp only [Matrix.mul_sub, Matrix.sub_mul, Matrix.trace_sub, Complex.sub_re]
  ring

/-- ★★★★ A DESIGUALDADE DE SPOHN: `Re tr(𝓛(ρ)·(log ρ − log σ)) ≤ 0` em todo estado fiel `ρ`, com
    `σ` estacionário fiel. A produção de entropia `−Re tr(𝓛(ρ)(log ρ − log σ))` não é negativa. -/
theorem a_producao_de_entropia_nao_e_negativa (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (σ : Matrix ι ι ℂ) (hσ : σ.PosDef) (hst : lind H L σ = 0)
    (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) :
    (trace (lind H L ρ * (logRho ρ - logRho σ))).re ≤ 0 := by
  obtain ⟨r, hr0, hrd, -⟩ := TGLExt.ACosturaDaEquacaoMestra.a_equacao_mestra_e_bem_posta H L ρ
  have hr : Solucao H L r := fun s _ p q => hrd s p q
  let f : ℝ → ℝ := fun t => (trace ((r t - ρ) * (logRho ρ - logRho σ))).re
  have hle : ∀ t, 0 ≤ t → f t ≤ 0 := by
    intro t ht
    have h1 := do_zero_ao_tempo H hH L r (fun _ => σ) hr (o_estacionario_e_solucao H L σ hst)
      (hr0 ▸ hρ.posSemidef) hσ t ht
    have h2 := a_entropia_relativa_nao_e_negativa
      (o_lindblad_e_positivo H hH L r hr (hr0 ▸ hρ.posSemidef) t ht) hρ
      ((TGLExt.OTracoDaSolucao.o_traco_de_uma_solucao_nao_se_move H L r hr t ht).trans (by rw [hr0]))
    have h3 := os_tres_estados (r t) ρ σ
    rw [hr0] at h1
    change (trace ((r t - ρ) * (logRho ρ - logRho σ))).re ≤ 0
    linarith
  have hf : HasDerivAt f (trace (lind H L ρ * (logRho ρ - logRho σ))).re 0 := by
    have h1 : ∀ p q, HasDerivAt (fun s => (r s - ρ) p q) (lind H L ρ p q) 0 := by
      intro p q
      have h := (hrd 0 p q).sub_const (ρ p q)
      rwa [hr0] at h
    exact deriva_parte_real _ _ 0 (deriva_traco_contra (fun s => r s - ρ) _ _ 0 h1)
  have hf0 : f 0 = 0 := by simp [f, hr0]
  have hlim := (hasDerivWithinAt_iff_tendsto_slope' (Set.self_notMem_Ioi)).mp
    (hf.hasDerivWithinAt (s := Set.Ioi 0))
  refine le_of_tendsto hlim ?_
  filter_upwards [self_mem_nhdsWithin] with t ht
  have ht' : (0 : ℝ) < t := ht
  rw [slope_def_field, hf0, sub_zero, sub_zero]
  exact div_nonpos_of_nonpos_of_nonneg (hle t ht'.le) ht'.le

/-! ## 4. O atrator -/

/-- ★★★★ SEM ESCONDERIJO A ENTROPIA RELATIVA VAI A ZERO: com `σ` estacionário fiel de traço um e
    comutante trivial, todo estado perde toda a entropia relativa ao atrator. -/
theorem a_entropia_ao_atrator_vai_a_zero (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (σ : Matrix ι ι ℂ) (hσ : σ.PosDef)
    (hσt : trace σ = 1) (hst : lind H L σ = 0) (ρ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ)
    (h0 : (ρ 0).PosSemidef) (ht0 : trace (ρ 0) = 1) :
    Tendsto (fun t => entropiaRelativa (ρ t) σ) atTop (𝓝 0) := by
  refine no_proprio_estado_a_entropia_vai_a_zero hσ ρ ?_ ?_ ?_
  · filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    exact o_lindblad_e_positivo H hH L ρ hρ h0 t ht
  · filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    rw [TGLExt.OTracoDaSolucao.o_traco_de_uma_solucao_nao_se_move H L ρ hρ t ht, ht0, hσt]
  · refine (o_limite_e_entrada_a_entrada atTop ρ σ).mpr fun p q => ?_
    have h := frigerio_spohn H hH L hS σ hσ hσt hst ρ hρ p q
    rwa [ht0, one_smul] at h

/-- ★★★ O Lyapunov é estrito: sem esconderijo, a entropia relativa só fica parada se o estado já
    é o atrator. -/
theorem o_lyapunov_so_para_no_atrator (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (σ : Matrix ι ι ℂ) (hσ : σ.PosDef)
    (hσt : trace σ = 1) (hst : lind H L σ = 0) (ρ : ℝ → Matrix ι ι ℂ) (hρ : Solucao H L ρ)
    (h0 : (ρ 0).PosSemidef) (ht0 : trace (ρ 0) = 1)
    (hpar : ∀ t, 0 ≤ t → entropiaRelativa (ρ t) σ = entropiaRelativa (ρ 0) σ) : ρ 0 = σ := by
  have h1 := a_entropia_ao_atrator_vai_a_zero H hH L hS σ hσ hσt hst ρ hρ h0 ht0
  have h2 : Tendsto (fun t => entropiaRelativa (ρ t) σ) atTop (𝓝 (entropiaRelativa (ρ 0) σ)) := by
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    exact (hpar t ht).symm
  exact (a_entropia_relativa_so_se_anula_no_proprio h0 hσ (ht0.trans hσt.symm)).mp
    (tendsto_nhds_unique h2 h1)

/-- O comutante é fechado pelo adjunto. -/
theorem o_comutante_tem_o_adjunto (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (X : Matrix ι ι ℂ) (hX : NoComutante H L X) : NoComutante H L Xᴴ := by
  have key : ∀ A B : Matrix ι ι ℂ, A * B = B * A → Bᴴ * Aᴴ = Aᴴ * Bᴴ := by
    intro A B h
    have := congrArg conjTranspose h
    simpa only [conjTranspose_mul] using this
  refine ⟨?_, fun k => ⟨?_, ?_⟩⟩
  · have := key _ _ hX.1
    rw [hH] at this
    exact this.symm
  · have := key _ _ (hX.2 k).2
    rw [conjTranspose_conjTranspose] at this
    exact this.symm
  · have := key _ _ (hX.2 k).1
    exact this.symm

/-- O gerador guarda o adjunto quando `H` é autoadjunto. -/
theorem o_gerador_guarda_o_adjunto (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) : lind H L ρᴴ = (lind H L ρ)ᴴ := by
  have hhalf : star (1 / 2 : ℂ) = 1 / 2 := by
    rw [star_div₀, star_one, star_ofNat]
  unfold lind geradorDe
  simp only [conjTranspose_add, conjTranspose_sum, conjTranspose_smul, conjTranspose_sub,
    conjTranspose_mul, conjTranspose_conjTranspose, hH, star_neg, Complex.star_def, Complex.conj_I,
    hhalf, Matrix.mul_assoc]
  congr 1
  · module
  · refine Finset.sum_congr rfl (fun k _ => ?_)
    module

/-- ★★ O esconderijo dá outros estacionários positivos: `X σ Xᴴ` é estacionário para todo `X` no
    comutante. -/
theorem o_escondido_carrega_um_estacionario (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (σ : Matrix ι ι ℂ) (hσ : σᴴ = σ) (hst : lind H L σ = 0)
    (X : Matrix ι ι ℂ) (hX : NoComutante H L X) : lind H L (X * σ * Xᴴ) = 0 := by
  have h1 : lind H L (σ * Xᴴ) = 0 := by
    have h := o_gerador_guarda_o_adjunto H hH L (X * σ)
    rw [conjTranspose_mul, hσ, o_comutante_leva_estacionario_em_estacionario H L X σ hX, hst,
      Matrix.mul_zero, conjTranspose_zero] at h
    exact h
  rw [Matrix.mul_assoc, o_comutante_leva_estacionario_em_estacionario H L X _ hX, h1,
    Matrix.mul_zero]

/-- ★★★★ O CRITÉRIO DO LYAPUNOV: com `σ` estacionário fiel de traço um, a entropia relativa a `σ`
    vai a zero a partir de TODO estado se e somente se não há esconderijo. -/
theorem a_entropia_vai_a_zero_sse_nao_ha_esconderijo (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (σ : Matrix ι ι ℂ) (hσ : σ.PosDef) (hσt : trace σ = 1)
    (hst : lind H L σ = 0) :
    (∀ ρ : ℝ → Matrix ι ι ℂ, Solucao H L ρ → (ρ 0).PosSemidef → trace (ρ 0) = 1 →
      Tendsto (fun t => entropiaRelativa (ρ t) σ) atTop (𝓝 0)) ↔ SemEsconderijo H L := by
  refine ⟨fun hconv X hX => ?_, fun hS ρ hρ h0 ht0 =>
    a_entropia_ao_atrator_vai_a_zero H hH L hS σ hσ hσt hst ρ hρ h0 ht0⟩
  have key : ∀ Y : Matrix ι ι ℂ, NoComutante H L Y → ∃ c : ℂ, Y * σ * Yᴴ = c • σ := by
    intro Y hY
    have hZ : (Y * σ * Yᴴ).PosSemidef := hσ.posSemidef.mul_mul_conjTranspose_same Y
    have hZst := o_escondido_carrega_um_estacionario H hH L σ hσ.1 hst Y hY
    refine ⟨trace (Y * σ * Yᴴ), ?_⟩
    by_cases hc : trace (Y * σ * Yᴴ) = 0
    · rw [hc, zero_smul]
      exact hZ.trace_eq_zero_iff.mp hc
    · have hcpos := hZ.trace_nonneg
      set c := trace (Y * σ * Yᴴ) with hcdef
      have hr : (c⁻¹ • (Y * σ * Yᴴ)).PosSemidef := hZ.smul (inv_nonneg.mpr hcpos)
      have hrt : trace (c⁻¹ • (Y * σ * Yᴴ)) = 1 := by
        rw [Matrix.trace_smul, smul_eq_mul, ← hcdef, inv_mul_cancel₀ hc]
      have hrst : lind H L (c⁻¹ • (Y * σ * Yᴴ)) = 0 := by
        rw [← lindL_apply, map_smul, lindL_apply, hZst, smul_zero]
      have h1 := hconv _ (o_estacionario_e_solucao H L _ hrst) hr hrt
      have h2 := (a_entropia_relativa_so_se_anula_no_proprio hr hσ (hrt.trans hσt.symm)).mp
        (tendsto_nhds_unique tendsto_const_nhds h1)
      have h3 : c • (c⁻¹ • (Y * σ * Yᴴ)) = c • σ := by rw [h2]
      rwa [smul_smul, mul_inv_cancel₀ hc, one_smul] at h3
  obtain ⟨c0, h0⟩ := key X hX
  have hX1 : NoComutante H L (1 + X) := by
    refine ⟨by rw [Matrix.add_mul, Matrix.mul_add, hX.1]; simp, fun k => ⟨?_, ?_⟩⟩
    · rw [Matrix.add_mul, Matrix.mul_add, (hX.2 k).1]; simp
    · rw [Matrix.add_mul, Matrix.mul_add, (hX.2 k).2]; simp
  have hX2 : NoComutante H L (1 + Complex.I • X) := by
    refine ⟨by rw [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, hX.1]; simp,
      fun k => ⟨?_, ?_⟩⟩
    · rw [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, (hX.2 k).1]; simp
    · rw [Matrix.add_mul, Matrix.mul_add, Matrix.smul_mul, (hX.2 k).2]; simp
  obtain ⟨c1, h1⟩ := key _ hX1
  obtain ⟨c2, h2⟩ := key _ hX2
  have e1 : X * σ + σ * Xᴴ = (c1 - 1 - c0) • σ := by
    have h : (1 + X) * σ * (1 + X)ᴴ = σ + (X * σ + σ * Xᴴ) + X * σ * Xᴴ := by
      rw [conjTranspose_add, conjTranspose_one]
      simp only [Matrix.add_mul, Matrix.mul_add, Matrix.one_mul, Matrix.mul_one]
      abel
    rw [h1, h0] at h
    have h' : X * σ + σ * Xᴴ = c1 • σ - σ - c0 • σ := by rw [h]; abel
    rw [h']; module
  have e2 : Complex.I • (X * σ - σ * Xᴴ) = (c2 - 1 - c0) • σ := by
    have h : (1 + Complex.I • X) * σ * (1 + Complex.I • X)ᴴ
        = σ + Complex.I • (X * σ - σ * Xᴴ) + X * σ * Xᴴ := by
      rw [conjTranspose_add, conjTranspose_one, conjTranspose_smul, Complex.star_def,
        Complex.conj_I]
      simp only [Matrix.add_mul, Matrix.mul_add, Matrix.one_mul, Matrix.mul_one, Matrix.smul_mul,
        Matrix.mul_smul, smul_sub, smul_add]
      rw [smul_smul (-Complex.I) Complex.I,
        show (-Complex.I * Complex.I : ℂ) = 1 by rw [neg_mul, Complex.I_mul_I, neg_neg]]
      module
    rw [h2, h0] at h
    have h' : Complex.I • (X * σ - σ * Xᴴ) = c2 • σ - σ - c0 • σ := by rw [h]; abel
    rw [h']; module
  have e3 : X * σ - σ * Xᴴ = (-Complex.I * (c2 - 1 - c0)) • σ := by
    have h := congrArg (fun M => (-Complex.I) • M) e2
    simp only [smul_smul] at h
    rwa [show (-Complex.I * Complex.I : ℂ) = 1 by rw [neg_mul, Complex.I_mul_I, neg_neg],
      one_smul] at h
  have e4 : X * σ = ((1 / 2 : ℂ) * ((c1 - 1 - c0) + -Complex.I * (c2 - 1 - c0))) • σ := by
    have h : X * σ = (1 / 2 : ℂ) • ((X * σ + σ * Xᴴ) + (X * σ - σ * Xᴴ)) := by module
    rw [h, e1, e3]; module
  refine ⟨_, sub_eq_zero.mp ((hσ.isUnit.mul_left_eq_zero).mp (?_ :
    (X - ((1 / 2 : ℂ) * ((c1 - 1 - c0) + -Complex.I * (c2 - 1 - c0))) • 1) * σ = 0))⟩
  rw [Matrix.sub_mul, Matrix.smul_mul, Matrix.one_mul, ← e4, sub_self]

/-! ## 5. A seta do tempo: a entropia de von Neumann -/

/-- A entropia de von Neumann `−Re tr(ρ log ρ)`: a parte real de `ModularRemainderDensity.entropy`. -/
noncomputable def entropiaVN (ρ : Matrix ι ι ℂ) : ℝ := (ModularRemainderDensity.entropy ρ).re

open scoped Matrix.Norms.L2Operator in
theorem o_log_do_um : logRho (1 : Matrix ι ι ℂ) = 0 := by
  unfold logRho
  exact CFC.log_one

theorem a_entropia_e_a_relativa_ao_um (ρ : Matrix ι ι ℂ) :
    entropiaRelativa ρ 1 = -entropiaVN ρ := by
  unfold entropiaRelativa entropiaVN ModularRemainderDensity.relativeEntropy
    ModularRemainderDensity.entropy
  rw [o_log_do_um, sub_zero, Complex.neg_re, neg_neg]

/-- A entropia relativa ao centro: `S(ρ‖1/n) = log n · tr ρ − S(ρ)`. -/
theorem a_entropia_relativa_ao_centro [Nonempty ι] (ρ : Matrix ι ι ℂ) :
    entropiaRelativa ρ (centro ι)
      = Real.log (Fintype.card ι) * (trace ρ).re - entropiaVN ρ := by
  have hn : (0 : ℝ) < Fintype.card ι := Nat.cast_pos.mpr Fintype.card_pos
  have hc : centro ι = rhoD (fun _ : ι => ((Fintype.card ι : ℝ))⁻¹) := by
    ext i j
    by_cases hij : i = j <;> simp [centro, rhoD, hij]
  have hl : logRho (centro ι) = ((-Real.log (Fintype.card ι) : ℝ) : ℂ) • (1 : Matrix ι ι ℂ) := by
    rw [hc, logRho_diagonal _ (fun _ => inv_pos.mpr hn), Real.log_inv]
    ext i j
    by_cases hij : i = j <;> simp [hij]
  unfold entropiaRelativa entropiaVN ModularRemainderDensity.relativeEntropy
    ModularRemainderDensity.entropy
  rw [hl, Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.mul_one, Matrix.trace_smul,
    smul_eq_mul, Complex.sub_re, Complex.re_ofReal_mul, Complex.neg_re]
  ring

/-- ★★★★ A ENTROPIA DE VON NEUMANN E O BALANÇO DOS CORTES: com `H` autoadjunto, a entropia de von
    Neumann não decresce ao longo de toda solução que parte de um estado se e somente se
    `∑ (L Lᴴ − Lᴴ L) = 0`. Leitura [ONTO]: a seta do tempo é o balanço dos cortes. -/
theorem a_seta_do_tempo_sse_balanco_nulo [Nonempty ι] (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) :
    (∀ ρ : ℝ → Matrix ι ι ℂ, Solucao H L ρ → (ρ 0).PosSemidef → trace (ρ 0) = 1 →
      ∀ s t, 0 ≤ s → s ≤ t → entropiaVN (ρ s) ≤ entropiaVN (ρ t)) ↔ balanco L = 0 := by
  constructor
  · intro hseta
    obtain ⟨ρ, h0, hd, -⟩ :=
      TGLExt.ACosturaDaEquacaoMestra.a_equacao_mestra_e_bem_posta H L (centro ι)
    have hρ : Solucao H L ρ := fun s _ p q => hd s p q
    have hc : (centro ι).PosDef := o_centro_e_fiel
    have hpar : ∀ t, 0 ≤ t → ρ t = centro ι := by
      intro t ht
      have h1 := hseta ρ hρ (h0 ▸ hc.posSemidef) (h0 ▸ o_traco_do_centro) 0 t le_rfl ht
      have hP := o_lindblad_e_positivo H hH L ρ hρ (h0 ▸ hc.posSemidef) t ht
      have hT : trace (ρ t) = trace (centro ι) := by
        rw [TGLExt.OTracoDaSolucao.o_traco_de_uma_solucao_nao_se_move H L ρ hρ t ht, h0]
      have h2 := a_entropia_relativa_nao_e_negativa hP hc hT
      have h3 : entropiaRelativa (centro ι) (centro ι) = 0 :=
        (a_entropia_relativa_so_se_anula_no_proprio hc.posSemidef hc rfl).mpr rfl
      rw [h0] at h1
      rw [a_entropia_relativa_ao_centro] at h2 h3
      refine (a_entropia_relativa_so_se_anula_no_proprio hP hc hT).mp ?_
      rw [a_entropia_relativa_ao_centro]
      rw [hT] at h2 ⊢
      linarith
    refine (o_centro_e_estacionario_sse_balanco_nulo H L).mp ?_
    refine o_limite_de_uma_solucao_e_estacionario H L ρ hρ (centro ι) fun p q => ?_
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [eventually_ge_atTop (0 : ℝ)] with t ht
    rw [hpar t ht]
  · intro hB ρ hρ h0 _ s t hs hst
    have h1 : lind H L (1 : Matrix ι ι ℂ) = 0 := by rw [lind_da_identidade, hB]
    have h := a_entropia_entre_duas_solucoes_nao_cresce H hH L ρ (fun _ => 1) hρ
      (o_estacionario_e_solucao H L 1 h1) h0 Matrix.PosDef.one s t hs hst
    rw [a_entropia_e_a_relativa_ao_um, a_entropia_e_a_relativa_ao_um] at h
    linarith

end TGLExt.OLyapunovDeSpohn
