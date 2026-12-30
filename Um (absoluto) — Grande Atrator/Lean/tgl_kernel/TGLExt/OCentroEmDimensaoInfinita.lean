import Mathlib.Analysis.SpecialFunctions.Exponential
import Mathlib.Analysis.Normed.Module.FiniteDimension
import TGLExt.OsSaltosNaoAutoadjuntos

/-!
# O centro em dimensão infinita: o que cai, e o traço que foge

O teorema de `AConvergenciaSemEsconderijo` (e o de `OConvergenciaDeFrigerio`) vale em índice
finito. Aqui, em teorema, o que acontece com cada peça num exemplo de índice infinito: o salto `S`
nas funções `ℕ → ℂ` (sem norma; `Sᴴ` é o adjunto na base, `a_matriz_do_adjunto`).

* ★★ `nenhum_multiplo_da_identidade_tem_traco_um`: com índice infinito, `c·1` só tem diagonal
  somável com `c = 0`; nenhum `c·1` tem traço um. O alvo `(tr σ(0)/n)·1` não existe.
* ★★ `a_pureza_do_centro` e `o_centro_some_na_norma`: em dimensão `n`, `‖centro‖²_HS = 1/n → 0`
  com o traço fixo em um: o centro some da norma de Hilbert–Schmidt sem perder o traço.
* ★★ `o_balanco_tem_traco_nulo`: em dimensão finita, `tr(∑ (L Lᴴ − Lᴴ L)) = 0` sempre.
  ★★★ `o_balanco_do_salto_tem_traco_menos_um`: em `ℓ(ℕ)` o deslocamento `S` (o salto) é isometria
  (`SᴴS = 1`), `SSᴴ − SᴴS = −|0⟩⟨0|`, de traço `−1`: impossível em dimensão finita. Que esse
  traço seja o índice de Fredholm de `S` é [KNOWN] e não é tipado aqui.
* ★★★ `o_salto_sem_esconderijo`: quem comuta com `S` e com `Sᴴ` é escalar na base. Só com `S`
  há esconderijo (`so_com_o_salto_ha_esconderijo`): o adjunto conta, como em `NoComutante`.
* ★★ `o_gerador_do_salto_na_diagonal`: `S D_p Sᴴ − ½(SᴴS D_p + D_p SᴴS) = D_{p'}`, com
  `p'₀ = −p₀`, `p'ₙ₊₁ = pₙ − pₙ₊₁`: na diagonal, a equação mestra do salto é a cadeia
  `CadeiaDoSalto`.
* ★★★★ PAREDE `sem_esconderijo_o_traco_foge`: a solução de Poisson `pₙ(t) = e^{−t} tⁿ/n!` parte de
  `|0⟩⟨0|`, resolve a cadeia, guarda o traço um em todo tempo, e cada entrada tende a `0`; o limite
  entrada a entrada é `0`, que não é estado; e a cadeia não tem estado estacionário
  (`nao_ha_estado_estacionario`). Neste exemplo de índice infinito, a ausência de esconderijo
  não dá estado limite.
* ★★ `o_passo_de_bolzano_pede_dimensao_finita` (Riesz): a bola fechada é compacta ⇔ dimensão
  finita. O passo de `OLimiteInvariante` e de `o_limite_pesado_e_invariante` (órbita limitada tem
  subsequência convergente) usa essa compacidade.

O que fica [KNOWN, não tipado]: com um estado estacionário fiel e NORMAL numa álgebra de von
Neumann, a convergência volta em forma fraca (Frigerio 1978; Frigerio–Verri 1982). `AFronteira`
não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.OCentroEmDimensaoInfinita

open Matrix Filter Topology
open TGLExt.ABaseDaConvergencia TGLExt.OsSaltosNaoAutoadjuntos

/-! ## 1. O alvo das folhas não existe em índice infinito -/

/-- Em índice infinito, `c·1` só tem diagonal somável com `c = 0`. -/
theorem a_diagonal_de_c_vezes_um (ι : Type*) [Infinite ι] (c : ℂ) :
    Summable (fun _ : ι => c) ↔ c = 0 :=
  summable_const_iff c

/-- ★★ Em índice infinito, nenhum `c·1` tem traço um. -/
theorem nenhum_multiplo_da_identidade_tem_traco_um (ι : Type*) [Infinite ι] (c : ℂ) :
    ¬ HasSum (fun _ : ι => c) 1 := by
  intro h
  have hc : c = 0 := (summable_const_iff c).mp h.summable
  subst hc
  exact one_ne_zero (h.unique hasSum_zero)

/-- ★★ A pureza do centro: em dimensão `n`, `‖centro‖²_HS = 1/n`. -/
theorem a_pureza_do_centro (n : ℕ) (hn : 0 < n) : normaHS (centro (Fin n)) = 1 / n := by
  have hn' : (n : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr hn.ne'
  have e : ∀ p q : Fin n, Complex.normSq (centro (Fin n) p q)
      = if p = q then ((n : ℝ) ^ 2)⁻¹ else 0 := by
    intro p q
    by_cases h : p = q
    · subst h
      simp [centro, Complex.normSq_natCast, sq]
    · simp [centro, h]
  simp only [normaHS, e, Finset.sum_ite_eq, Finset.mem_univ, if_true, Finset.sum_const,
    Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

/-- ★★ O centro some da norma: `‖centro (Fin (n+1))‖²_HS → 0`, com o traço sempre um. -/
theorem o_centro_some_na_norma :
    Tendsto (fun n : ℕ => normaHS (centro (Fin (n + 1)))) atTop (𝓝 0) ∧
      ∀ n : ℕ, trace (centro (Fin (n + 1))) = 1 := by
  refine ⟨?_, fun n => o_traco_do_centro⟩
  have h : Tendsto (fun n : ℕ => 1 / ((n : ℝ) + 1)) atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat
  refine h.congr (fun n => ?_)
  rw [a_pureza_do_centro (n + 1) n.succ_pos]
  push_cast
  ring

/-! ## 2. O balanço: traço nulo em dimensão finita, traço `−1` no deslocamento -/

/-- ★★ Em dimensão finita o balanço dos cortes tem traço nulo. -/
theorem o_balanco_tem_traco_nulo {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (L : Fin m → Matrix ι ι ℂ) : trace (balanco L) = 0 := by
  simp only [balanco, Matrix.trace_sum, Matrix.trace_sub, Matrix.trace_mul_comm (L _), sub_self,
    Finset.sum_const_zero]

/-- O salto que desloca, em `ℓ(ℕ)`: `(S f) 0 = 0`, `(S f)(n+1) = f n`. -/
def salto : (ℕ → ℂ) →ₗ[ℂ] (ℕ → ℂ) where
  toFun f n := if n = 0 then 0 else f (n - 1)
  map_add' f g := by
    funext n
    by_cases h : n = 0 <;> simp [h]
  map_smul' c f := by
    funext n
    by_cases h : n = 0 <;> simp [h]

/-- O adjunto do salto: `(Sᴴ f) n = f (n+1)`. -/
def saltoAdj : (ℕ → ℂ) →ₗ[ℂ] (ℕ → ℂ) where
  toFun f n := f (n + 1)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

/-- A base: `eₙ`. -/
def base (n : ℕ) : ℕ → ℂ := fun k => if k = n then 1 else 0

theorem salto_base (n : ℕ) : salto (base n) = base (n + 1) := by
  funext k
  rcases k with _ | k <;> simp [salto, base]

theorem saltoAdj_base_zero : saltoAdj (base 0) = 0 := by
  funext k
  simp [saltoAdj, base]

theorem saltoAdj_base_succ (n : ℕ) : saltoAdj (base (n + 1)) = base n := by
  funext k
  simp [saltoAdj, base]

/-- A matriz de `Sᴴ` é a transposta (real) da de `S`: `⟨eₘ, S eₙ⟩ = ⟨eₙ, Sᴴ eₘ⟩`. -/
theorem a_matriz_do_adjunto (m n : ℕ) : salto (base n) m = saltoAdj (base m) n := by
  rw [salto_base]
  simp [saltoAdj, base, eq_comm]

/-- O salto é isometria: `SᴴS = 1`. -/
theorem o_salto_e_isometria (f : ℕ → ℂ) : saltoAdj (salto f) = f := by
  funext n
  simp [salto, saltoAdj]

/-- `SSᴴ − SᴴS = −|0⟩⟨0|`. -/
theorem o_balanco_do_salto (f : ℕ → ℂ) :
    salto (saltoAdj f) - saltoAdj (salto f) = -(f 0 • base 0) := by
  funext n
  rcases n with _ | n <;> simp [salto, saltoAdj, base]

/-- ★★★ O balanço do salto tem traço `−1`: `∑ₙ ⟨eₙ, (SSᴴ − SᴴS) eₙ⟩ = −1`. Em dimensão finita o
    traço do balanço é sempre `0` (`o_balanco_tem_traco_nulo`). -/
theorem o_balanco_do_salto_tem_traco_menos_um :
    HasSum (fun n => (salto (saltoAdj (base n)) - saltoAdj (salto (base n))) n) (-1) := by
  have e : (fun n => (salto (saltoAdj (base n)) - saltoAdj (salto (base n))) n)
      = fun n => if n = 0 then (-1 : ℂ) else 0 := by
    funext n
    rw [o_balanco_do_salto]
    rcases n with _ | n <;> simp [base]
  rw [e]
  exact hasSum_ite_eq 0 (-1 : ℂ)

/-- ★★★ O SALTO SEM ESCONDERIJO: quem comuta com `S` e com `Sᴴ` é escalar na base. -/
theorem o_salto_sem_esconderijo (T : (ℕ → ℂ) →ₗ[ℂ] (ℕ → ℂ))
    (h1 : ∀ f, T (salto f) = salto (T f)) (h2 : ∀ f, T (saltoAdj f) = saltoAdj (T f)) :
    ∃ c : ℂ, ∀ n, T (base n) = c • base n := by
  refine ⟨T (base 0) 0, fun n => ?_⟩
  induction n with
  | zero =>
    have hz : saltoAdj (T (base 0)) = 0 := by rw [← h2, saltoAdj_base_zero, map_zero]
    funext k
    rcases k with _ | k
    · simp [base]
    · have h := congrFun hz k
      simp only [saltoAdj, LinearMap.coe_mk, AddHom.coe_mk, Pi.zero_apply] at h
      simp [base, h]
  | succ n ih => rw [← salto_base, h1, ih, map_smul, salto_base]

/-- Só com `S` há esconderijo: `S` comuta consigo e não é escalar. -/
theorem so_com_o_salto_ha_esconderijo :
    (∀ f, salto (salto f) = salto (salto f)) ∧ ¬ ∃ c : ℂ, ∀ n, salto (base n) = c • base n := by
  refine ⟨fun _ => rfl, ?_⟩
  rintro ⟨c, hc⟩
  have h := congrFun (hc 0) 1
  rw [salto_base] at h
  simp [base] at h

/-! ## 3. A equação mestra do salto na diagonal: a cadeia, e o traço que foge -/

/-- A multiplicação por `p`. -/
def diagonalDe (p : ℕ → ℂ) : (ℕ → ℂ) →ₗ[ℂ] (ℕ → ℂ) where
  toFun f n := p n * f n
  map_add' f g := by
    funext n
    simp [mul_add]
  map_smul' c f := by
    funext n
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    ring

/-- A derivada da cadeia: `p'₀ = −p₀`, `p'ₙ₊₁ = pₙ − pₙ₊₁`. -/
def derivaDaCadeia (p : ℕ → ℂ) : ℕ → ℂ := fun n => if n = 0 then -p 0 else p (n - 1) - p n

/-- ★★ O gerador de Lindblad do salto, na diagonal:
    `S D_p Sᴴ − ½·(SᴴS D_p + D_p SᴴS) = D_{p'}`. -/
theorem o_gerador_do_salto_na_diagonal (p : ℕ → ℂ) (f : ℕ → ℂ) :
    salto (diagonalDe p (saltoAdj f))
      - (1 / 2 : ℂ) • (saltoAdj (salto (diagonalDe p f)) + diagonalDe p (saltoAdj (salto f)))
      = diagonalDe (derivaDaCadeia p) f := by
  funext n
  rcases n with _ | n <;> simp [salto, saltoAdj, diagonalDe, derivaDaCadeia] <;> ring

/-- `p` resolve a cadeia do salto em `[0, ∞)`. -/
def CadeiaDoSalto (p : ℝ → ℕ → ℝ) : Prop :=
  ∀ t, 0 ≤ t → ∀ n, HasDerivAt (fun s => p s n) (if n = 0 then -p t 0 else p t (n - 1) - p t n) t

/-- A solução de Poisson: `pₙ(t) = e^{−t} tⁿ/n!`. -/
noncomputable def poisson (t : ℝ) (n : ℕ) : ℝ := Real.exp (-t) * t ^ n / n.factorial

theorem poisson_no_zero (n : ℕ) : poisson 0 n = if n = 0 then 1 else 0 := by
  rcases n with _ | n <;> simp [poisson]

theorem poisson_nonneg (t : ℝ) (ht : 0 ≤ t) (n : ℕ) : 0 ≤ poisson t n := by
  unfold poisson
  positivity

/-- A solução de Poisson resolve a cadeia (em todo tempo). -/
theorem a_poisson_resolve_a_cadeia : CadeiaDoSalto poisson := by
  intro t _ n
  have he : HasDerivAt (fun s => Real.exp (-s)) (-Real.exp (-t)) t := by
    have h := (hasDerivAt_neg t).exp
    simpa using h
  rcases n with _ | n
  · have e : (fun s => poisson s 0) = fun s => Real.exp (-s) := by
      funext s
      simp [poisson]
    rw [e]
    simpa [poisson] using he
  · have hp : HasDerivAt (fun s : ℝ => s ^ (n + 1)) (((n + 1 : ℕ) : ℝ) * t ^ n) t := by
      have h := hasDerivAt_pow (n + 1) t
      simpa using h
    have h := (he.mul hp).div_const ((n + 1).factorial : ℝ)
    have e : (fun s => poisson s (n + 1))
        = fun s => Real.exp (-s) * s ^ (n + 1) / ((n + 1).factorial : ℝ) := by
      funext s
      rfl
    rw [e]
    refine h.congr_deriv ?_
    simp only [poisson, Nat.add_eq_zero_iff, one_ne_zero, and_false, if_false,
      Nat.add_sub_cancel, Nat.factorial_succ, Nat.cast_mul]
    have hf : (n.factorial : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (Nat.factorial_ne_zero n)
    have hn1 : ((n + 1 : ℕ) : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr n.succ_ne_zero
    field_simp
    push_cast
    ring

/-- A solução de Poisson guarda o traço: `∑ₙ pₙ(t) = 1` em todo tempo. -/
theorem a_poisson_soma_um (t : ℝ) : HasSum (fun n => poisson t n) 1 := by
  have h := (NormedSpace.expSeries_div_hasSum_exp t).mul_left (Real.exp (-t))
  have e : (fun n => poisson t n) = fun n => Real.exp (-t) * (t ^ n / (n.factorial : ℝ)) := by
    funext n
    simp only [poisson]
    ring
  have e2 : Real.exp (-t) * NormedSpace.exp t = 1 := by
    rw [← congrFun Real.exp_eq_exp_ℝ t, ← Real.exp_add, neg_add_cancel, Real.exp_zero]
  rw [e2] at h
  rw [e]
  exact h

/-- Cada nível esvazia: `pₙ(t) → 0`. -/
theorem cada_nivel_esvazia (n : ℕ) : Tendsto (fun t => poisson t n) atTop (𝓝 0) := by
  have h := (Real.tendsto_pow_mul_exp_neg_atTop_nhds_zero n).div_const (n.factorial : ℝ)
  rw [zero_div] at h
  refine h.congr (fun t => ?_)
  simp only [poisson]
  ring

/-- A massa de todo começo finito esvazia: `∑_{n<N} pₙ(t) → 0`, e o total é sempre um. -/
theorem a_massa_foge_ao_infinito (N : ℕ) :
    Tendsto (fun t => ∑ n ∈ Finset.range N, poisson t n) atTop (𝓝 0) := by
  have h := tendsto_finsetSum (Finset.range N) (fun n _ => cada_nivel_esvazia n)
  simpa using h

/-- A cadeia não tem estado estacionário: derivada nula obriga `q = 0`. -/
theorem nao_ha_estado_estacionario (q : ℕ → ℝ)
    (h : ∀ n, (if n = 0 then -q 0 else q (n - 1) - q n) = 0) : ∀ n, q n = 0 := by
  intro n
  induction n with
  | zero =>
    have h0 := h 0
    simp only [if_true] at h0
    linarith
  | succ n ih =>
    have h1 := h (n + 1)
    simp only [Nat.add_eq_zero_iff, one_ne_zero, and_false, if_false, Nat.add_sub_cancel] at h1
    linarith

/-- O limite entrada a entrada da solução de Poisson é `0`, que não é estado. -/
theorem o_limite_nao_e_estado (q : ℕ → ℝ)
    (hq : ∀ n, Tendsto (fun t => poisson t n) atTop (𝓝 (q n))) : q = 0 ∧ ¬ HasSum q 1 := by
  have h0 : q = 0 := funext fun n => tendsto_nhds_unique (hq n) (cada_nivel_esvazia n)
  refine ⟨h0, fun h => ?_⟩
  rw [h0] at h
  exact one_ne_zero (h.unique hasSum_zero)

/-- ★★★★ PAREDE: SEM ESCONDERIJO, O TRAÇO FOGE. Nas funções `ℕ → ℂ`, com o salto `S`: quem comuta
    com `S` e `Sᴴ` é escalar na base; a solução de Poisson resolve a cadeia (a equação mestra do
    salto na diagonal), parte de `|0⟩⟨0|`, guarda o traço um em todo tempo, e cada entrada tende
    a `0`; nenhuma sequência de soma um é o limite entrada a entrada, e a cadeia não tem estado
    estacionário de soma um. -/
theorem sem_esconderijo_o_traco_foge :
    (∀ T : (ℕ → ℂ) →ₗ[ℂ] (ℕ → ℂ), (∀ f, T (salto f) = salto (T f)) →
        (∀ f, T (saltoAdj f) = saltoAdj (T f)) → ∃ c : ℂ, ∀ n, T (base n) = c • base n) ∧
      CadeiaDoSalto poisson ∧ (∀ n, poisson 0 n = if n = 0 then 1 else 0) ∧
      (∀ t, HasSum (fun n => poisson t n) 1) ∧
      (∀ n, Tendsto (fun t => poisson t n) atTop (𝓝 0)) ∧
      (¬ ∃ q : ℕ → ℝ, HasSum q 1 ∧ ∀ n, Tendsto (fun t => poisson t n) atTop (𝓝 (q n))) ∧
      ¬ ∃ q : ℕ → ℝ, HasSum q 1 ∧ ∀ n, (if n = 0 then -q 0 else q (n - 1) - q n) = 0 := by
  refine ⟨o_salto_sem_esconderijo, a_poisson_resolve_a_cadeia, poisson_no_zero, a_poisson_soma_um,
    cada_nivel_esvazia, ?_, ?_⟩
  · rintro ⟨q, hq1, hq⟩
    exact (o_limite_nao_e_estado q hq).2 hq1
  · rintro ⟨q, hq1, hq⟩
    have h0 : q = 0 := funext (nao_ha_estado_estacionario q hq)
    rw [h0] at hq1
    exact one_ne_zero (hq1.unique hasSum_zero)

/-! ## 4. O passo de Bolzano pede dimensão finita -/

/-- ★★ (Riesz) A bola fechada é compacta se e somente se a dimensão é finita. O passo de
    `OLimiteInvariante` (órbita limitada tem subsequência convergente) usa essa compacidade. -/
theorem o_passo_de_bolzano_pede_dimensao_finita (E : Type*) [NormedAddCommGroup E]
    [NormedSpace ℂ E] : IsCompact (Metric.closedBall (0 : E) 1) ↔ FiniteDimensional ℂ E := by
  constructor
  · intro h
    exact FiniteDimensional.of_isCompact_closedBall₀ ℂ zero_lt_one h
  · intro h
    haveI : ProperSpace E := FiniteDimensional.proper ℂ E
    exact isCompact_closedBall 0 1

end TGLExt.OCentroEmDimensaoInfinita
