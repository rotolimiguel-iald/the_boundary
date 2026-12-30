import TGLExt.OConvergenciaDeFrigerio

/-!
# A taxa da convergência: exponencial e uniforme para cada gerador, nenhuma taxa universal

`AConvergenciaSemEsconderijo` e `OConvergenciaDeFrigerio` dão a convergência sem dizer quão
depressa. Aqui a taxa.

* `normaE`: a norma do máximo das entradas. `inicioDaBase ρ p q = E_pq − tr(E_pq ρ)·1`: uma
  família finita que gera as matrizes de média nula no estado; `decomposicao_na_base`: toda `X`
  de média nula é `∑ X_pq · inicioDaBase ρ p q`.
* `a_combinacao_de_solucoes`: a imagem de Heisenberg é linear (combinação de soluções é solução).
* ★★★ `a_meia_vida_uniforme`: com `H = Hᴴ`, saltos QUAISQUER, `ρ` fiel de traço um estacionário e
  sem esconderijo, há UM `T > 0` que serve para TODA solução de média nula:
  `normaP ρ (X T) ≤ ½ · normaP ρ (X 0)`. (Cada solução que parte da família tende a zero, e a
  família é finita.)
* ★★★ `a_norma_pesada_decai_exponencialmente`: há `κ > 0` com
  `normaP ρ (X t) ≤ 2·e^{−κ t}·normaP ρ (X 0)` para toda solução de média nula e todo `t ≥ 0`.
* ★★★ `a_taxa_nas_entradas`: há `K` e `κ > 0` com `‖X t‖ ≤ K·e^{−κ t}·‖X 0‖` (média nula).
* ★★★★ `a_taxa_de_frigerio`: na imagem de Schrödinger, há `C` e `κ > 0` com
  `‖σ_pq(t) − (tr σ(0)·ρ)_pq‖ ≤ C·e^{−κ t}·‖σ(0)‖` para TODA solução e todo `t ≥ 0`: a
  convergência de Frigerio–Spohn é exponencial, com taxa uniforme nas soluções.
* ★★★ PAREDE `a_taxa_das_duas_leituras_e_otima`: no psíon com as duas leituras (sem esconderijo,
  `½·1` fiel e estacionário), toda cota `K·e^{−κ t}` do desvio do bit pede `κ ≤ betatgl`; e o
  desvio é `½·e^{−betatgl·t}` (`o_desvio_do_bit`, por
  `AConvergenciaAoUmAbsoluto.a_taxa_e_exatamente_betatgl`): a taxa ótima é `betatgl`.
* ★★★ PAREDE `nao_ha_taxa_universal`: nenhum par `K`, `κ > 0` serve para todos os `betatgl > 0`.
  A taxa existe para cada gerador e depende dele; não sai só das hipóteses de estado fiel e de
  ausência de esconderijo. Que a taxa ótima seja a lacuna do espectro do gerador é [KNOWN] e não
  é tipado aqui.

Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ATaxaDaConvergencia

open Matrix Filter Topology
open TGLExt.OSemigrupoDeLindbladDaFronteira TGLExt.OAtratorSemEsconderijo
open TGLExt.ABaseDaConvergencia TGLExt.ANormaPesadaDoEstadoFiel TGLExt.OConvergenciaDeFrigerio
open TGLExt.AConvergenciaAoUmAbsoluto
open scoped ComplexOrder

/-! ## 1. A norma das entradas e a base de média nula -/

section Base

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-- A norma do máximo das entradas. -/
noncomputable def normaE (X : ι → ι → ℂ) : ℝ := ‖X‖

theorem normaE_nonneg (X : ι → ι → ℂ) : 0 ≤ normaE X := norm_nonneg _

theorem entrada_le_normaE (X : ι → ι → ℂ) (p q : ι) : ‖X p q‖ ≤ normaE X :=
  entrada_menor_que_norma X p q

theorem normaE_le_de_entradas (X : ι → ι → ℂ) (r : ℝ) (hr : 0 ≤ r)
    (h : ∀ p q, ‖X p q‖ ≤ r) : normaE X ≤ r :=
  (pi_norm_le_iff_of_nonneg hr).mpr fun p => (pi_norm_le_iff_of_nonneg hr).mpr fun q => h p q

/-- `|tr(A B)| ≤ n²·‖A‖·‖B‖`. -/
theorem traco_do_produto_limitado (A B : Matrix ι ι ℂ) :
    ‖trace (A * B)‖ ≤ (Fintype.card ι : ℝ) ^ 2 * normaE A * normaE B := by
  have e : trace (A * B) = ∑ a, ∑ b, A a b * B b a := by
    simp only [Matrix.trace, Matrix.diag, Matrix.mul_apply]
  rw [e]
  calc ‖∑ a, ∑ b, A a b * B b a‖ ≤ ∑ a, ‖∑ b, A a b * B b a‖ := norm_sum_le _ _
    _ ≤ ∑ a, ∑ b, ‖A a b * B b a‖ := Finset.sum_le_sum (fun a _ => norm_sum_le _ _)
    _ ≤ ∑ _a : ι, ∑ _b : ι, normaE A * normaE B := by
        refine Finset.sum_le_sum (fun a _ => Finset.sum_le_sum (fun b _ => ?_))
        rw [norm_mul]
        exact mul_le_mul (entrada_le_normaE A a b) (entrada_le_normaE B b a) (norm_nonneg _)
          (normaE_nonneg A)
    _ = (Fintype.card ι : ℝ) ^ 2 * normaE A * normaE B := by
        simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
        ring

/-- O início da base: `E_pq − tr(E_pq ρ)·1`. -/
noncomputable def inicioDaBase (ρ : Matrix ι ι ℂ) (p q : ι) : Matrix ι ι ℂ :=
  Matrix.single p q 1 - trace (Matrix.single p q (1 : ℂ) * ρ) • (1 : Matrix ι ι ℂ)

theorem media_do_inicioDaBase (ρ : Matrix ι ι ℂ) (hρt : trace ρ = 1) (p q : ι) :
    trace (inicioDaBase ρ p q * ρ) = 0 := by
  simp only [inicioDaBase, Matrix.sub_mul, Matrix.trace_sub, Matrix.smul_mul, Matrix.one_mul,
    Matrix.trace_smul, hρt, smul_eq_mul, mul_one, sub_self]

/-- Toda `X` de média nula no estado é `∑ X_pq · inicioDaBase ρ p q`. -/
theorem decomposicao_na_base (ρ X : Matrix ι ι ℂ) (h : trace (X * ρ) = 0) :
    ∑ k : ι × ι, X k.1 k.2 • inicioDaBase ρ k.1 k.2 = X := by
  have hX : ∑ k : ι × ι, X k.1 k.2 • Matrix.single k.1 k.2 (1 : ℂ) = X := by
    rw [Fintype.sum_prod_type]
    conv_rhs => rw [Matrix.matrix_eq_sum_single X]
    simp only [Matrix.smul_single, smul_eq_mul, mul_one]
  have hsum : ∑ k : ι × ι, X k.1 k.2 • inicioDaBase ρ k.1 k.2
      = ∑ k : ι × ι, X k.1 k.2 • Matrix.single k.1 k.2 (1 : ℂ)
        - trace ((∑ k : ι × ι, X k.1 k.2 • Matrix.single k.1 k.2 (1 : ℂ)) * ρ)
          • (1 : Matrix ι ι ℂ) := by
    simp only [inicioDaBase, smul_sub, Finset.sum_sub_distrib, smul_smul, Matrix.sum_mul,
      Matrix.trace_sum, Matrix.smul_mul, Matrix.trace_smul, smul_eq_mul, Finset.sum_smul]
  rw [hsum, hX, h, zero_smul, sub_zero]

/-- A imagem de Heisenberg é linear: uma combinação de soluções é solução. -/
theorem a_combinacao_de_solucoes (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    {κ : Type*} [Fintype κ] (c : κ → ℂ) (Y : κ → ℝ → Matrix ι ι ℂ)
    (hY : ∀ k, SolucaoDual H L (Y k)) : SolucaoDual H L (fun r => ∑ k, c k • Y k r) := by
  intro s hs p q
  have h : HasDerivAt (fun r => ∑ k, c k * Y k r p q)
      (∑ k, c k * lindDual H L (Y k s) p q) s :=
    HasDerivAt.fun_sum (fun k _ => (hY k s hs p q).const_mul (c k))
  have e1 : (fun r => (∑ k, c k • Y k r) p q) = fun r => ∑ k, c k * Y k r p q := by
    funext r
    simp [Matrix.sum_apply, Matrix.smul_apply]
  have e2 : lindDual H L (∑ k, c k • Y k s) p q = ∑ k, c k * lindDual H L (Y k s) p q := by
    have hl : lindDual H L (∑ k, c k • Y k s) = ∑ k, c k • lindDual H L (Y k s) := by
      change lindDualL H L (∑ k, c k • Y k s) = ∑ k, c k • lindDualL H L (Y k s)
      rw [map_sum]
      simp only [map_smul]
    rw [hl]
    simp [Matrix.sum_apply, Matrix.smul_apply]
  rw [e1, e2]
  exact h

/-- As soluções da base: para cada `(p, q)`, a solução de Heisenberg que parte de
    `inicioDaBase ρ p q`, em todo tempo. -/
theorem as_solucoes_da_base (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) :
    ∃ Y : ι × ι → ℝ → Matrix ι ι ℂ, ∀ k, Y k 0 = inicioDaBase ρ k.1 k.2 ∧
      ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => Y k r p q) (lindDual H L (Y k s) p q) s := by
  choose Y hY0 hYd _ using fun k : ι × ι =>
    a_imagem_de_heisenberg_e_bem_posta H L (inicioDaBase ρ k.1 k.2)
  exact ⟨Y, fun k => ⟨hY0 k, hYd k⟩⟩

/-- Toda solução de média nula é a combinação das soluções da base, com as entradas do início. -/
theorem a_solucao_e_a_combinacao (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ)
    (ρ : Matrix ι ι ℂ) (Y : ι × ι → ℝ → Matrix ι ι ℂ)
    (hY : ∀ k, Y k 0 = inicioDaBase ρ k.1 k.2 ∧
      ∀ (s : ℝ) (p q : ι), HasDerivAt (fun r => Y k r p q) (lindDual H L (Y k s) p q) s)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) (h0 : trace (X 0 * ρ) = 0)
    (t : ℝ) (ht : 0 ≤ t) : X t = ∑ k : ι × ι, X 0 k.1 k.2 • Y k t := by
  have hZ : SolucaoDual H L (fun r => ∑ k : ι × ι, X 0 k.1 k.2 • Y k r) :=
    a_combinacao_de_solucoes H L (fun k => X 0 k.1 k.2) Y (fun k s _ p q => (hY k).2 s p q)
  have hZ0 : (∑ k : ι × ι, X 0 k.1 k.2 • Y k 0) = X 0 := by
    simp only [fun k => (hY k).1]
    exact decomposicao_na_base ρ (X 0) h0
  exact TGLExt.ACosturaDaEquacaoMestra.a_equacao_linear_tem_no_maximo_uma_solucao
    (lindDualL H L) X (fun r => ∑ k : ι × ι, X 0 k.1 k.2 • Y k r)
    (fun s hs p q => hX s hs p q) (fun s hs p q => hZ s hs p q) hZ0.symm t ht

/-- A cota pela base: `‖X t‖ ≤ ‖X 0‖ · ∑ₖ ‖Y k t‖`. -/
theorem a_cota_pela_base (Y : ι × ι → ℝ → Matrix ι ι ℂ) (X : ℝ → Matrix ι ι ℂ) (t : ℝ)
    (hXt : X t = ∑ k : ι × ι, X 0 k.1 k.2 • Y k t) :
    normaE (X t) ≤ normaE (X 0) * ∑ k : ι × ι, normaE (Y k t) := by
  have hnn : 0 ≤ normaE (X 0) * ∑ k : ι × ι, normaE (Y k t) :=
    mul_nonneg (normaE_nonneg _) (Finset.sum_nonneg (fun k _ => normaE_nonneg _))
  refine normaE_le_de_entradas (X t) _ hnn (fun a b => ?_)
  have e : X t a b = ∑ k : ι × ι, X 0 k.1 k.2 * Y k t a b := by
    rw [hXt]
    simp [Matrix.sum_apply, Matrix.smul_apply]
  rw [e, Finset.mul_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum (fun k _ => ?_))
  rw [norm_mul]
  exact mul_le_mul (entrada_le_normaE _ _ _) (entrada_le_normaE _ _ _) (norm_nonneg _)
    (normaE_nonneg _)

end Base

/-! ## 2. A meia-vida uniforme e a taxa exponencial -/

section Taxa

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-- ★★★ A MEIA-VIDA UNIFORME: há um só `T > 0` que reduz à metade a norma pesada de TODA solução
    de Heisenberg de média nula no estado. -/
theorem a_meia_vida_uniforme (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hρt : trace ρ = 1)
    (hst : lind H L ρ = 0) :
    ∃ T : ℝ, 0 < T ∧ ∀ X : ℝ → Matrix ι ι ℂ, SolucaoDual H L X → trace (X 0 * ρ) = 0 →
      normaP ρ (X T) ≤ (1 / 2) * normaP ρ (X 0) := by
  obtain ⟨c, M, hc, hcM⟩ := a_norma_pesada_e_equivalente hρ
  set M' : ℝ := max M 0 with hM'def
  have hM' : ∀ X : ι → ι → ℂ, normaP ρ X ≤ M' * normaE X ^ 2 := fun X =>
    (hcM X).2.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (sq_nonneg _))
  obtain ⟨Y, hY⟩ := as_solucoes_da_base H L ρ
  have hYsol : ∀ k, SolucaoDual H L (Y k) := fun k s _ p q => (hY k).2 s p q
  have hYlim : ∀ k, Tendsto (fun t => normaE (Y k t)) atTop (𝓝 0) := by
    intro k
    have h0 : trace (Y k 0 * ρ) = 0 := by rw [(hY k).1]; exact media_do_inicioDaBase ρ hρt _ _
    have hT : Tendsto (fun t => (Y k t : ι → ι → ℂ)) atTop (𝓝 (0 : ι → ι → ℂ)) :=
      (o_limite_e_entrada_a_entrada atTop (fun t => (Y k t : ι → ι → ℂ)) 0).mpr
        (fun p q => a_media_nula_tende_a_zero H hH L hS ρ hρ hρt hst (Y k) (hYsol k) h0 p q)
    exact tendsto_zero_iff_norm_tendsto_zero.mp hT
  have hε : Tendsto (fun t => ∑ k : ι × ι, normaE (Y k t)) atTop (𝓝 0) := by
    have h := tendsto_finsetSum (Finset.univ : Finset (ι × ι)) (fun k _ => hYlim k)
    simpa using h
  have hf : Tendsto (fun t => M' * (∑ k : ι × ι, normaE (Y k t)) ^ 2) atTop (𝓝 0) := by
    have h := (hε.pow 2).const_mul M'
    simpa using h
  obtain ⟨T₀, hT₀⟩ := eventually_atTop.mp ((tendsto_order.1 hf).2 (c / 2) (half_pos hc))
  refine ⟨max T₀ 1, lt_of_lt_of_le one_pos (le_max_right _ _), fun X hX h0 => ?_⟩
  set T : ℝ := max T₀ 1
  set ε : ℝ := ∑ k : ι × ι, normaE (Y k T)
  have hT0 : 0 ≤ T := le_trans zero_le_one (le_max_right _ _)
  have hb : normaE (X T) ≤ normaE (X 0) * ε :=
    a_cota_pela_base Y X T (a_solucao_e_a_combinacao H L ρ Y hY X hX h0 T hT0)
  have h1 : normaP ρ (X T) ≤ M' * normaE (X T) ^ 2 := hM' _
  have h2 : normaE (X T) ^ 2 ≤ (normaE (X 0) * ε) ^ 2 :=
    pow_le_pow_left₀ (normaE_nonneg _) hb 2
  have h3 : M' * ε ^ 2 < c / 2 := hT₀ T (le_max_left _ _)
  have h4 : c * normaE (X 0) ^ 2 ≤ normaP ρ (X 0) := (hcM _).1
  calc normaP ρ (X T) ≤ M' * (normaE (X 0) * ε) ^ 2 :=
        h1.trans (mul_le_mul_of_nonneg_left h2 (le_max_right _ _))
    _ = (M' * ε ^ 2) * normaE (X 0) ^ 2 := by ring
    _ ≤ (c / 2) * normaE (X 0) ^ 2 := mul_le_mul_of_nonneg_right h3.le (sq_nonneg _)
    _ = (1 / 2) * (c * normaE (X 0) ^ 2) := by ring
    _ ≤ (1 / 2) * normaP ρ (X 0) := by linarith

/-- A meia-vida iterada: `normaP ρ (X (n·T)) ≤ (½)ⁿ · normaP ρ (X 0)`. -/
theorem a_meia_vida_iterada (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ)
    (hst : lind H L ρ = 0) (T : ℝ) (hT : 0 < T)
    (hmeia : ∀ X : ℝ → Matrix ι ι ℂ, SolucaoDual H L X → trace (X 0 * ρ) = 0 →
      normaP ρ (X T) ≤ (1 / 2) * normaP ρ (X 0))
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) (h0 : trace (X 0 * ρ) = 0) (n : ℕ) :
    normaP ρ (X (n * T)) ≤ (1 / 2) ^ n * normaP ρ (X 0) := by
  induction n with
  | zero => simp
  | succ n ih =>
    have ha : 0 ≤ (n : ℝ) * T := mul_nonneg (Nat.cast_nonneg n) hT.le
    have hX' : SolucaoDual H L (fun r => X (n * T + r)) := a_solucao_deslocada H L X hX _ ha
    have h0' : trace (X (n * T + 0) * ρ) = 0 := by
      rw [add_zero, a_media_no_estado_se_conserva H L ρ hst X hX _ ha, h0]
    have h := hmeia (fun r => X (n * T + r)) hX' h0'
    simp only [add_zero] at h
    have e : ((n + 1 : ℕ) : ℝ) * T = n * T + T := by push_cast; ring
    rw [e]
    calc normaP ρ (X (n * T + T)) ≤ (1 / 2) * normaP ρ (X (n * T)) := h
      _ ≤ (1 / 2) * ((1 / 2) ^ n * normaP ρ (X 0)) := by linarith
      _ = (1 / 2) ^ (n + 1) * normaP ρ (X 0) := by ring

/-- `(½)ⁿ ≤ 2·e^{−(ln 2/T)·t}` quando `n = ⌊t/T⌋`. -/
theorem metade_na_potencia (T t : ℝ) :
    (1 / 2 : ℝ) ^ (⌊t / T⌋₊) ≤ 2 * Real.exp (-((Real.log 2 / T) * t)) := by
  set n := ⌊t / T⌋₊
  have hn : t / T < n + 1 := Nat.lt_floor_add_one (t / T)
  have hl : 0 < Real.log 2 := Real.log_pos one_lt_two
  have e1 : (1 / 2 : ℝ) ^ n = Real.exp (-(n * Real.log 2)) := by
    rw [Real.exp_neg, Real.exp_nat_mul, Real.exp_log two_pos, one_div, inv_pow]
  have e2 : 2 * Real.exp (-((Real.log 2 / T) * t))
      = Real.exp (Real.log 2 + -((Real.log 2 / T) * t)) := by
    rw [Real.exp_add, Real.exp_log two_pos]
  rw [e1, e2, Real.exp_le_exp]
  have h3 : (Real.log 2 / T) * t = Real.log 2 * (t / T) := by ring
  rw [h3]
  nlinarith [mul_lt_mul_of_pos_left hn hl]

/-- ★★★ A NORMA PESADA DECAI EXPONENCIALMENTE: há `κ > 0` com
    `normaP ρ (X t) ≤ 2·e^{−κ t}·normaP ρ (X 0)` para toda solução de média nula. -/
theorem a_norma_pesada_decai_exponencialmente (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef)
    (hρt : trace ρ = 1) (hst : lind H L ρ = 0) :
    ∃ κ : ℝ, 0 < κ ∧ ∀ X : ℝ → Matrix ι ι ℂ, SolucaoDual H L X → trace (X 0 * ρ) = 0 →
      ∀ t, 0 ≤ t → normaP ρ (X t) ≤ 2 * Real.exp (-(κ * t)) * normaP ρ (X 0) := by
  obtain ⟨T, hT, hmeia⟩ := a_meia_vida_uniforme H hH L hS ρ hρ hρt hst
  refine ⟨Real.log 2 / T, div_pos (Real.log_pos one_lt_two) hT, fun X hX h0 t ht => ?_⟩
  set n := ⌊t / T⌋₊
  have hnT : (n : ℝ) * T ≤ t := (le_div_iff₀ hT).mp (Nat.floor_le (div_nonneg ht hT.le))
  have hmono := (a_norma_pesada_nao_cresce_e_tem_limite H hH L ρ hρ.posSemidef hst X hX).1
    (n * T) t (mul_nonneg (Nat.cast_nonneg n) hT.le) hnT
  have hit := a_meia_vida_iterada H L ρ hst T hT hmeia X hX h0 n
  have hpot := metade_na_potencia T t
  have hnn := normaP_nonneg hρ.posSemidef (X 0)
  calc normaP ρ (X t) ≤ (1 / 2) ^ n * normaP ρ (X 0) := hmono.trans hit
    _ ≤ 2 * Real.exp (-((Real.log 2 / T) * t)) * normaP ρ (X 0) :=
        mul_le_mul_of_nonneg_right hpot hnn

/-- ★★★ A TAXA NAS ENTRADAS: há `K` e `κ > 0` com `‖X t‖ ≤ K·e^{−κ t}·‖X 0‖` para toda solução de
    Heisenberg de média nula no estado e todo `t ≥ 0`. -/
theorem a_taxa_nas_entradas (H : Matrix ι ι ℂ) (hH : Hᴴ = H)
    (L : Fin m → Matrix ι ι ℂ) (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef)
    (hρt : trace ρ = 1) (hst : lind H L ρ = 0) :
    ∃ K κ : ℝ, 0 ≤ K ∧ 0 < κ ∧ ∀ X : ℝ → Matrix ι ι ℂ, SolucaoDual H L X →
      trace (X 0 * ρ) = 0 → ∀ t, 0 ≤ t → normaE (X t) ≤ K * Real.exp (-(κ * t)) * normaE (X 0) := by
  obtain ⟨κ, hκ, hdec⟩ := a_norma_pesada_decai_exponencialmente H hH L hS ρ hρ hρt hst
  obtain ⟨c, M, hc, hcM⟩ := a_norma_pesada_e_equivalente hρ
  set M' : ℝ := max M 0
  have hM'0 : 0 ≤ M' := le_max_right _ _
  have hM' : ∀ X : ι → ι → ℂ, normaP ρ X ≤ M' * normaE X ^ 2 := fun X =>
    (hcM X).2.trans (mul_le_mul_of_nonneg_right (le_max_left _ _) (sq_nonneg _))
  refine ⟨Real.sqrt (2 * M' / c), κ / 2, Real.sqrt_nonneg _, half_pos hκ,
    fun X hX h0 t ht => ?_⟩
  have hK2 : Real.sqrt (2 * M' / c) ^ 2 = 2 * M' / c :=
    Real.sq_sqrt (div_nonneg (mul_nonneg zero_le_two hM'0) hc.le)
  have hE : Real.exp (-(κ / 2 * t)) ^ 2 = Real.exp (-(κ * t)) := by
    rw [sq, ← Real.exp_add]
    congr 1
    ring
  have hsq : normaE (X t) ^ 2
      ≤ (Real.sqrt (2 * M' / c) * Real.exp (-(κ / 2 * t)) * normaE (X 0)) ^ 2 := by
    rw [mul_pow, mul_pow, hK2, hE]
    have h1 : c * normaE (X t) ^ 2 ≤ normaP ρ (X t) := (hcM _).1
    have h2 := hdec X hX h0 t ht
    have h3 : normaP ρ (X 0) ≤ M' * normaE (X 0) ^ 2 := hM' _
    have hexp := Real.exp_pos (-(κ * t))
    have h4 : c * normaE (X t) ^ 2 ≤ 2 * Real.exp (-(κ * t)) * (M' * normaE (X 0) ^ 2) :=
      h1.trans (h2.trans (mul_le_mul_of_nonneg_left h3 (by positivity)))
    rw [div_mul_eq_mul_div, div_mul_eq_mul_div, le_div_iff₀ hc]
    nlinarith
  have hR : 0 ≤ Real.sqrt (2 * M' / c) * Real.exp (-(κ / 2 * t)) * normaE (X 0) :=
    mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) (Real.exp_pos _).le) (normaE_nonneg _)
  exact (pow_le_pow_iff_left₀ (normaE_nonneg _) hR two_ne_zero).mp hsq

end Taxa

/-! ## 3. A taxa na imagem de Schrödinger -/

section Schrodinger

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

theorem normaE_do_inicio (ρ : Matrix ι ι ℂ) (q p : ι) :
    normaE (Matrix.single q p (1 : ℂ) - ρ p q • (1 : Matrix ι ι ℂ)) ≤ 1 + normaE ρ := by
  refine normaE_le_de_entradas _ _ (add_nonneg zero_le_one (normaE_nonneg _)) (fun a b => ?_)
  have hs : ‖Matrix.single q p (1 : ℂ) a b‖ ≤ 1 := by
    rw [Matrix.single_apply]
    split_ifs <;> simp
  have h1 : ‖(1 : Matrix ι ι ℂ) a b‖ ≤ 1 := by
    rw [Matrix.one_apply]
    split_ifs <;> simp
  rw [Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  calc ‖Matrix.single q p (1 : ℂ) a b - ρ p q * (1 : Matrix ι ι ℂ) a b‖
      ≤ ‖Matrix.single q p (1 : ℂ) a b‖ + ‖ρ p q * (1 : Matrix ι ι ℂ) a b‖ := norm_sub_le _ _
    _ ≤ 1 + normaE ρ * 1 := by
        rw [norm_mul]
        exact add_le_add hs (mul_le_mul (entrada_le_normaE ρ p q) h1 (norm_nonneg _)
          (normaE_nonneg _))
    _ = 1 + normaE ρ := by ring

/-- ★★★★ A TAXA DE FRIGERIO: com `H = Hᴴ`, saltos QUAISQUER, `ρ` fiel de traço um estacionário e
    sem esconderijo, há `C` e `κ > 0` tais que TODA solução de `σ' = lind σ` cumpre
    `‖σ_pq(t) − (tr σ(0)·ρ)_pq‖ ≤ C·e^{−κ t}·‖σ(0)‖` em todo `t ≥ 0`. -/
theorem a_taxa_de_frigerio (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hS : SemEsconderijo H L) (ρ : Matrix ι ι ℂ) (hρ : ρ.PosDef) (hρt : trace ρ = 1)
    (hst : lind H L ρ = 0) :
    ∃ C κ : ℝ, 0 ≤ C ∧ 0 < κ ∧ ∀ σ : ℝ → Matrix ι ι ℂ, Solucao H L σ → ∀ t, 0 ≤ t → ∀ p q,
      ‖σ t p q - (trace (σ 0) • ρ) p q‖ ≤ C * Real.exp (-(κ * t)) * normaE (σ 0) := by
  obtain ⟨K, κ, hK, hκ, htaxa⟩ := a_taxa_nas_entradas H hH L hS ρ hρ hρt hst
  refine ⟨(Fintype.card ι : ℝ) ^ 2 * K * (1 + normaE ρ), κ,
    mul_nonneg (mul_nonneg (sq_nonneg _) hK) (add_nonneg zero_le_one (normaE_nonneg _)), hκ,
    fun σ hσ t ht p q => ?_⟩
  obtain ⟨X, hX0, hXd, -⟩ := a_imagem_de_heisenberg_e_bem_posta H L (Matrix.single q p (1 : ℂ))
  have hX : SolucaoDual H L X := fun s _ p' q' => hXd s p' q'
  have hc : trace (X 0 * ρ) = ρ p q := by
    rw [hX0, Matrix.trace_single_mul, one_smul]
  set W : ℝ → Matrix ι ι ℂ := fun r => X r - ρ p q • (1 : Matrix ι ι ℂ) with hWdef
  have hW : SolucaoDual H L W := by
    intro s hs p' q'
    have h := (hX s hs p' q').sub_const ((ρ p q • (1 : Matrix ι ι ℂ)) p' q')
    have heq : lindDual H L (W s) = lindDual H L (X s) := by
      change lindDualL H L (X s - ρ p q • 1) = lindDualL H L (X s)
      rw [map_sub, map_smul]
      simp only [lindDualL_apply, lind_um_dual_da_identidade, smul_zero, sub_zero]
    simpa only [W, Matrix.sub_apply, heq] using h
  have hW0 : trace (W 0 * ρ) = 0 := by
    simp only [W, Matrix.sub_mul, Matrix.trace_sub, Matrix.smul_mul, Matrix.one_mul,
      Matrix.trace_smul, hρt, smul_eq_mul, mul_one, hc, sub_self]
  have hent : σ t p q = trace (σ 0 * X t) := by
    rw [← a_dualidade_das_imagens H L σ hσ X hXd t ht, hX0, Matrix.trace_mul_single]
    simp
  have hdif : σ t p q - (trace (σ 0) • ρ) p q = trace (σ 0 * W t) := by
    rw [hent]
    simp only [W, Matrix.mul_sub, Matrix.trace_sub, Matrix.mul_smul, Matrix.mul_one,
      Matrix.trace_smul, Matrix.smul_apply, smul_eq_mul]
    ring
  have hWt := htaxa W hW hW0 t ht
  have hW0n : normaE (W 0) ≤ 1 + normaE ρ := by
    simp only [W, hX0]
    exact normaE_do_inicio ρ q p
  rw [hdif]
  calc ‖trace (σ 0 * W t)‖ ≤ (Fintype.card ι : ℝ) ^ 2 * normaE (σ 0) * normaE (W t) :=
        traco_do_produto_limitado _ _
    _ ≤ (Fintype.card ι : ℝ) ^ 2 * normaE (σ 0) * (K * Real.exp (-(κ * t)) * (1 + normaE ρ)) := by
        refine mul_le_mul_of_nonneg_left (hWt.trans ?_)
          (mul_nonneg (sq_nonneg _) (normaE_nonneg _))
        exact mul_le_mul_of_nonneg_left hW0n (mul_nonneg hK (Real.exp_pos _).le)
    _ = (Fintype.card ι : ℝ) ^ 2 * K * (1 + normaE ρ) * Real.exp (-(κ * t)) * normaE (σ 0) := by
        ring

end Schrodinger

/-! ## 4. PAREDE: a taxa é do gerador; nenhuma taxa universal -/

/-- As duas leituras não têm esconderijo (`betatgl > 0`). -/
theorem duas_leituras_sem_esconderijo' (betatgl : ℝ) (hb : 0 < betatgl) :
    SemEsconderijo (0 : M2) (duasLeituras betatgl) := by
  intro X hX
  obtain ⟨_, hXL⟩ := hX
  have h0 := (hXL 0).1
  have h1 := (hXL 1).1
  simp only [duasLeituras, Matrix.cons_val_zero, Matrix.cons_val_one,
    Matrix.cons_val_fin_one] at h0 h1
  exact duas_leituras_sem_esconderijo X
    (comuta_com_o_par_do_salto Pz X _ (o_salto_nao_e_nulo betatgl hb) h0)
    (comuta_com_o_par_do_salto Px X _ (o_salto_nao_e_nulo betatgl hb) h1)

/-- O fluxo do bit está na classe do teorema: é solução, parte de um estado de traço um, e o
    gerador tem `½·1` fiel, de traço um, estacionário, sem esconderijo. -/
theorem o_fluxo_do_bit_esta_na_classe (betatgl : ℝ) (hb : 0 < betatgl) :
    Solucao (0 : M2) (duasLeituras betatgl) (fun t => fluxo betatgl t Pz) ∧
      fluxo betatgl 0 Pz = Pz ∧ trace Pz = 1 ∧ umAbsoluto.PosDef ∧ trace umAbsoluto = 1 ∧
      lind 0 (duasLeituras betatgl) umAbsoluto = 0 ∧ SemEsconderijo (0 : M2) (duasLeituras betatgl) := by
  obtain ⟨h0, hd⟩ := o_fluxo_das_duas_leituras betatgl hb.le Pz
  exact ⟨fun s _ p q => hd s p q, h0, by simp [Pz, Matrix.trace], umAbsoluto_posDef,
    umAbsoluto_traco, umAbsoluto_estacionario betatgl, duas_leituras_sem_esconderijo' betatgl hb⟩

/-- O desvio do bit: `fluxo t Pz − ½·1` tem, na entrada do bit, `½·e^{−betatgl·t}`. -/
theorem o_desvio_do_bit (betatgl t : ℝ) :
    ‖fluxo betatgl t Pz false false - umAbsoluto false false‖
      = (1 / 2) * Real.exp (-(betatgl * t)) := by
  rw [a_taxa_e_exatamente_betatgl]
  have e : (umAbsoluto + ((Real.exp (-(betatgl * t)) : ℝ) : ℂ) • (Pz - umAbsoluto)) false false
      - umAbsoluto false false = (((1 / 2) * Real.exp (-(betatgl * t)) : ℝ) : ℂ) := by
    simp only [Matrix.add_apply, Matrix.smul_apply, Matrix.sub_apply, smul_eq_mul, umAbsoluto, Pz,
      Matrix.of_apply, Matrix.one_apply_eq, and_self, if_true]
    push_cast
    ring
  rw [e, Complex.norm_real, Real.norm_eq_abs, abs_of_nonneg (by positivity)]

/-- ★★★ PAREDE: A TAXA DAS DUAS LEITURAS É ÓTIMA EM `betatgl`. Toda cota `K·e^{−κ t}` do desvio
    do bit pede `κ ≤ betatgl`. -/
theorem a_taxa_das_duas_leituras_e_otima (betatgl K κ : ℝ)
    (h : ∀ t, 0 ≤ t → ‖fluxo betatgl t Pz false false - umAbsoluto false false‖
      ≤ K * Real.exp (-(κ * t))) : κ ≤ betatgl := by
  by_contra hlt'
  have hlt : betatgl < κ := not_le.mp hlt'
  have hlim : Tendsto (fun t => K * Real.exp (-((κ - betatgl) * t))) atTop (𝓝 0) := by
    have h1 := Real.tendsto_exp_neg_atTop_nhds_zero.comp
      (tendsto_id.const_mul_atTop (sub_pos.mpr hlt))
    have h2 := h1.const_mul K
    simpa [Function.comp_def] using h2
  obtain ⟨t0, ht0⟩ := eventually_atTop.mp ((tendsto_order.1 hlim).2 (1 / 2) (by norm_num))
  set t := max t0 0
  have h1 := h t (le_max_right _ _)
  rw [o_desvio_do_bit] at h1
  have h2 := ht0 t (le_max_left _ _)
  have e : K * Real.exp (-(κ * t))
      = K * Real.exp (-((κ - betatgl) * t)) * Real.exp (-(betatgl * t)) := by
    have : -(κ * t) = -((κ - betatgl) * t) + -(betatgl * t) := by ring
    rw [this, Real.exp_add]
    ring
  rw [e] at h1
  have hpos := Real.exp_pos (-(betatgl * t))
  nlinarith [mul_lt_mul_of_pos_right h2 hpos]

/-- ★★★ PAREDE: NÃO HÁ TAXA UNIVERSAL. Nenhum par `K`, `κ > 0` serve para todos os `betatgl > 0`:
    a taxa da convergência depende do gerador; não sai só das hipóteses de estado fiel e de
    ausência de esconderijo. -/
theorem nao_ha_taxa_universal :
    ¬ ∃ K κ : ℝ, 0 < κ ∧ ∀ betatgl : ℝ, 0 < betatgl → ∀ t, 0 ≤ t →
      ‖fluxo betatgl t Pz false false - umAbsoluto false false‖ ≤ K * Real.exp (-(κ * t)) := by
  rintro ⟨K, κ, hκ, h⟩
  have := a_taxa_das_duas_leituras_e_otima (κ / 2) K κ (h (κ / 2) (half_pos hκ))
  linarith

end TGLExt.ATaxaDaConvergencia
