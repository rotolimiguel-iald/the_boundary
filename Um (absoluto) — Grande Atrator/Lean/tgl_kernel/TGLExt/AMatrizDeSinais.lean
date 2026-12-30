import TGLExt.OsPasseiosDeWigner
import Mathlib.LinearAlgebra.Matrix.Trace
import Mathlib.Analysis.SpecificLimits.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt

set_option autoImplicit false

namespace TGLExt.AMatrizDeSinais

open Finset Filter Topology TGLExt.OsPasseiosDeWigner

variable (N : ℕ)

/-! ## O ensemble: um sinal ±1 por aresta não orientada -/

/-- O espaço amostral: um sinal por aresta não orientada `{i, j}` (inclusive os laços `{i, i}`).
    A medida é a uniforme: os sinais são independentes e cada um vale ±1 com probabilidade ½. -/
abbrev Sorteio := Sym2 (Fin N) → Bool

/-- `true ↦ 1`, `false ↦ −1`. -/
def sinal (b : Bool) : ℝ := if b then 1 else -1

/-- A matriz de Wigner de sinais: `X_{ij} = X_{ji} = ±1`. -/
def matriz (ε : Sorteio N) : Matrix (Fin N) (Fin N) ℝ := fun i j => sinal (ε s(i, j))

theorem matriz_simetrica (ε : Sorteio N) (i j : Fin N) : matriz N ε i j = matriz N ε j i := by
  simp [matriz, Sym2.eq_swap]

theorem matriz_sinal (ε : Sorteio N) (i j : Fin N) : matriz N ε i j = 1 ∨ matriz N ε i j = -1 := by
  unfold matriz sinal
  split_ifs <;> simp

/-- A esperança sob a medida uniforme. -/
noncomputable def esp (f : Sorteio N → ℝ) : ℝ := (∑ ε, f ε) / Fintype.card (Sorteio N)

/-- A variância. -/
noncomputable def var (f : Sorteio N → ℝ) : ℝ := esp N (fun ε => (f ε - esp N f) ^ 2)

/-- A probabilidade de um evento sob a medida uniforme. -/
noncomputable def prob (A : Sorteio N → Prop) [DecidablePred A] : ℝ :=
  #(univ.filter A) / Fintype.card (Sorteio N)

theorem card_pos' : (0 : ℝ) < Fintype.card (Sorteio N) := by
  exact_mod_cast Fintype.card_pos

theorem prob_nonneg (A : Sorteio N → Prop) [DecidablePred A] : 0 ≤ prob N A := by
  unfold prob
  have := card_pos' N
  positivity

theorem prob_mono {A B : Sorteio N → Prop} [DecidablePred A] [DecidablePred B]
    (h : ∀ ε, A ε → B ε) : prob N A ≤ prob N B := by
  unfold prob
  have := card_pos' N
  gcongr
  exact h _

theorem prob_congr {A B : Sorteio N → Prop} [DecidablePred A] [DecidablePred B]
    (h : ∀ ε, A ε ↔ B ε) : prob N A = prob N B := by
  unfold prob
  rw [filter_congr fun ε _ => h ε]

theorem esp_soma {ι : Type*} (s : Finset ι) (f : ι → Sorteio N → ℝ) :
    esp N (fun ε => ∑ i ∈ s, f i ε) = ∑ i ∈ s, esp N (f i) := by
  unfold esp
  rw [sum_comm, sum_div]

theorem esp_div (f : Sorteio N → ℝ) (c : ℝ) : esp N (fun ε => f ε / c) = esp N f / c := by
  unfold esp
  rw [← sum_div, div_right_comm]

theorem var_div (f : Sorteio N → ℝ) (c : ℝ) : var N (fun ε => f ε / c) = var N f / c ^ 2 := by
  unfold var
  rw [esp_div]
  have : (fun ε => (f ε / c - esp N f / c) ^ 2) = fun ε => (f ε - esp N f) ^ 2 / c ^ 2 := by
    funext ε
    rw [← sub_div, div_pow]
  rw [this, esp_div]

theorem var_eq (f : Sorteio N → ℝ) : var N f = esp N (fun ε => f ε ^ 2) - esp N f ^ 2 := by
  unfold var esp
  have hc := (card_pos' N).ne'
  set c := (Fintype.card (Sorteio N) : ℝ)
  set μ := (∑ ε, f ε) / c
  have hμ : ∑ ε, f ε = μ * c := by
    simp only [μ]
    field_simp
  have : ∑ ε, (f ε - μ) ^ 2 = ∑ ε, f ε ^ 2 - 2 * μ * ∑ ε, f ε + c * μ ^ 2 := by
    have e : ∀ ε, (f ε - μ) ^ 2 = f ε ^ 2 - 2 * μ * f ε + μ ^ 2 := fun ε => by ring
    simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum, sum_const, card_univ,
      nsmul_eq_mul]
    ring
  rw [this, hμ]
  field_simp
  ring

/-- ★★ DESIGUALDADE DE CHEBYSHEV na medida uniforme. -/
theorem chebyshev (f : Sorteio N → ℝ) {δ : ℝ} (hδ : 0 < δ) :
    prob N (fun ε => δ ≤ |f ε - esp N f|) ≤ var N f / δ ^ 2 := by
  unfold prob var
  have hc := card_pos' N
  set μ := esp N f
  set A := univ.filter fun ε => δ ≤ |f ε - μ|
  have h1 : (#A : ℝ) * δ ^ 2 ≤ ∑ ε, (f ε - μ) ^ 2 := by
    calc (#A : ℝ) * δ ^ 2 = ∑ _ε ∈ A, δ ^ 2 := by rw [sum_const, nsmul_eq_mul]
      _ ≤ ∑ ε ∈ A, (f ε - μ) ^ 2 := by
          apply sum_le_sum
          intro ε hε
          rw [mem_filter] at hε
          rw [← sq_abs (f ε - μ)]
          exact pow_le_pow_left₀ hδ.le hε.2 2
      _ ≤ ∑ ε, (f ε - μ) ^ 2 :=
          sum_le_sum_of_subset_of_nonneg (filter_subset _ _) (fun _ _ _ => sq_nonneg _)
  unfold esp
  have hδ2 : 0 < δ ^ 2 := by positivity
  rw [div_div, le_div_iff₀ (by positivity)]
  calc (#A : ℝ) / Fintype.card (Sorteio N) * (Fintype.card (Sorteio N) * δ ^ 2)
      = #A * δ ^ 2 := by field_simp
    _ ≤ _ := h1

/-! ## Os traços: `E tr(Xᵐ)` é o número de passeios fechados pares -/

/-- O peso de um passeio: o produto das entradas ao longo dele. -/
def peso (M : Matrix (Fin N) (Fin N) ℝ) : Fin N → List (Fin N) → ℝ
  | _, [] => 1
  | x, y :: l => M x y * peso M y l

theorem soma_listas_succ {β : Type*} [AddCommMonoid β] (n : ℕ) (f : List (Fin N) → β) :
    ∑ l ∈ listas (univ : Finset (Fin N)) (n + 1), f l = ∑ z, ∑ l ∈ listas univ n, f (z :: l) := by
  rw [listas, sum_image, sum_product]
  rintro ⟨a, l⟩ _ ⟨b, l'⟩ _ h
  simp only [List.cons.injEq] at h
  rw [h.1, h.2]

/-- As entradas de `Mᵐ` como soma sobre os passeios. -/
theorem pow_apply (M : Matrix (Fin N) (Fin N) ℝ) (m : ℕ) : ∀ x y : Fin N,
    (M ^ m) x y = ∑ l ∈ listas univ m, if fim x l = y then peso N M x l else 0 := by
  induction m with
  | zero =>
    intro x y
    simp [listas, Matrix.one_apply, peso]
  | succ m ih =>
    intro x y
    rw [pow_succ', Matrix.mul_apply, soma_listas_succ]
    apply sum_congr rfl
    intro z _
    rw [ih z y, mul_sum]
    apply sum_congr rfl
    intro l _
    simp only [fim_cons, peso]
    split_ifs <;> simp

/-- ★★ O traço de `Mᵐ` é a soma dos pesos dos passeios fechados de comprimento `m`. -/
theorem traco_pow (M : Matrix (Fin N) (Fin N) ℝ) (m : ℕ) :
    (M ^ m).trace = ∑ w ∈ fechados (α := Fin N) m, peso N M w.1 w.2 := by
  simp only [Matrix.trace, Matrix.diag]
  rw [fechados, sum_filter, sum_product]
  exact sum_congr rfl fun x _ => pow_apply N M m x x

theorem peso_matriz (ε : Sorteio N) (x : Fin N) (l : List (Fin N)) :
    peso N (matriz N ε) x l = ((arestas x l).map fun e => sinal (ε e)).prod := by
  induction l generalizing x with
  | nil => rfl
  | cons y l ih => simp only [peso, arestas_cons, List.map_cons, List.prod_cons, ih, matriz]

theorem sinal_sq (b : Bool) : sinal b ^ 2 = 1 := by
  cases b <;> simp [sinal]

theorem sinal_not (b : Bool) : sinal (!b) = - sinal b := by
  cases b <;> simp [sinal]

/-- Virar o sinal de uma aresta. -/
def vira (e₀ : Sym2 (Fin N)) (ε : Sorteio N) : Sorteio N := Function.update ε e₀ (!ε e₀)

theorem vira_involutiva (e₀ : Sym2 (Fin N)) : Function.Involutive (vira N e₀) := by
  intro ε
  funext e
  by_cases h : e = e₀
  · subst h
    simp [vira]
  · simp [vira, Function.update_of_ne h]

theorem prod_vira (e₀ : Sym2 (Fin N)) (ε : Sorteio N) (L : List (Sym2 (Fin N))) :
    (L.map fun e => sinal (vira N e₀ ε e)).prod
      = (-1) ^ L.count e₀ * (L.map fun e => sinal (ε e)).prod := by
  induction L with
  | nil => simp
  | cons e L ih =>
    simp only [List.map_cons, List.prod_cons, ih]
    by_cases h : e = e₀
    · subst h
      simp only [vira, Function.update_self, sinal_not, List.count_cons_self, pow_succ]
      ring
    · rw [List.count_cons_of_ne h]
      simp only [vira, Function.update_of_ne h]
      ring

/-- ★★★ A ESPERANÇA DE UM PRODUTO DE SINAIS: 1 se toda aresta aparece um número par de vezes,
    0 caso contrário. -/
theorem esp_prod (L : List (Sym2 (Fin N))) :
    esp N (fun ε => (L.map fun e => sinal (ε e)).prod) = if ParL L then 1 else 0 := by
  unfold esp
  have hc := (card_pos' N).ne'
  split_ifs with h
  · have h1 : ∀ ε : Sorteio N, (L.map fun e => sinal (ε e)).prod = 1 := by
      intro ε
      rw [Finset.prod_list_map_count]
      apply prod_eq_one
      intro e he
      obtain ⟨r, hr⟩ := h e (List.mem_toFinset.mp he)
      rw [hr, ← two_mul, pow_mul, sinal_sq, one_pow]
    simp only [h1, sum_const, card_univ, nsmul_eq_mul, mul_one]
    exact div_self hc
  · simp only [ParL, not_forall] at h
    obtain ⟨e₀, _, hodd⟩ := h
    have hodd' : Odd (L.count e₀) := Nat.not_even_iff_odd.mp hodd
    have hs := Equiv.sum_comp (Function.Involutive.toPerm (vira N e₀) (vira_involutiva N e₀))
      (fun ε => (L.map fun e => sinal (ε e)).prod)
    simp only [Function.Involutive.coe_toPerm, prod_vira, hodd'.neg_one_pow, neg_one_mul,
      sum_neg_distrib] at hs
    have : ∑ ε : Sorteio N, (L.map fun e => sinal (ε e)).prod = 0 := by linarith
    rw [this, zero_div]

/-- ★★★★ `E tr(Xᵐ)` = número de passeios fechados pares de comprimento `m`. -/
theorem esp_traco (m : ℕ) :
    esp N (fun ε => ((matriz N ε) ^ m).trace) = numPares (α := Fin N) m := by
  have : (fun ε => ((matriz N ε) ^ m).trace)
      = fun ε => ∑ w ∈ fechados (α := Fin N) m, ((arestas w.1 w.2).map fun e => sinal (ε e)).prod := by
    funext ε
    rw [traco_pow]
    exact sum_congr rfl fun w _ => peso_matriz N ε w.1 w.2
  rw [this, esp_soma]
  simp only [esp_prod]
  rw [sum_boole, numPares]

theorem esp_traco_sq (m : ℕ) :
    esp N (fun ε => ((matriz N ε) ^ m).trace ^ 2) =
      #(((fechados (α := Fin N) m) ×ˢ (fechados m)).filter fun w =>
        ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2)) := by
  have : (fun ε => ((matriz N ε) ^ m).trace ^ 2) = fun ε =>
      ∑ w ∈ (fechados (α := Fin N) m) ×ˢ (fechados m),
        ((arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2).map fun e => sinal (ε e)).prod := by
    funext ε
    rw [traco_pow, sq, sum_mul_sum, ← sum_product']
    apply sum_congr rfl
    intro w _
    rw [peso_matriz, peso_matriz, List.map_append, List.prod_append]
  rw [this, esp_soma]
  simp only [esp_prod]
  rw [sum_boole]

/-- ★★★★ A VARIÂNCIA DO TRAÇO conta os pares de passeios correlacionados. -/
theorem var_traco (m : ℕ) :
    var N (fun ε => ((matriz N ε) ^ m).trace) =
      #(((fechados (α := Fin N) m) ×ˢ (fechados m)).filter fun w =>
        ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2) ∧
        ¬ (ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2))) := by
  rw [var_eq, esp_traco_sq, esp_traco]
  set F := fechados (α := Fin N) m
  have hP : ((numPares (α := Fin N) m : ℕ) : ℝ) ^ 2
      = #((F ×ˢ F).filter fun w => ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2)) := by
    rw [numPares, sq, ← Nat.cast_mul, ← card_product, ← filter_product]
  have hsplit := card_filter_add_card_filter_not
    (s := (F ×ˢ F).filter fun w => ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2))
    (fun w => ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2))
  rw [filter_filter, filter_filter] at hsplit
  have hboth : ((F ×ˢ F).filter fun w => ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2) ∧
      (ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2)))
      = (F ×ˢ F).filter fun w => ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2) := by
    apply filter_congr
    intro w _
    exact ⟨fun h => h.2, fun h => ⟨parL_append h.1 h.2, h⟩⟩
  rw [hboth] at hsplit
  rw [hP, ← hsplit]
  push_cast
  ring

/-! ## O momento normalizado `(1/N) tr((X/√N)ᵐ)` -/

/-- O `m`-ésimo momento empírico: `(1/N) tr((X/√N)ᵐ)`. -/
noncomputable def momento (m : ℕ) (ε : Sorteio N) : ℝ :=
  ((((Real.sqrt N)⁻¹ • matriz N ε) ^ m).trace) / N

theorem momento_eq (m : ℕ) (ε : Sorteio N) :
    momento N m ε = ((matriz N ε) ^ m).trace / (Real.sqrt N ^ m * N) := by
  unfold momento
  rw [smul_pow, Matrix.trace_smul, smul_eq_mul, inv_pow, inv_mul_eq_div, div_div]

theorem esp_momento (m : ℕ) :
    esp N (momento N m) = numPares (α := Fin N) m / (Real.sqrt N ^ m * N) := by
  have : momento N m = fun ε => ((matriz N ε) ^ m).trace / (Real.sqrt N ^ m * N) := by
    funext ε
    exact momento_eq N m ε
  rw [this, esp_div, esp_traco]

theorem var_momento (m : ℕ) :
    var N (momento N m) = #(((fechados (α := Fin N) m) ×ˢ (fechados m)).filter fun w =>
        ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2) ∧
        ¬ (ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2))) / (N : ℝ) ^ (m + 2) := by
  have : momento N m = fun ε => ((matriz N ε) ^ m).trace / (Real.sqrt N ^ m * N) := by
    funext ε
    exact momento_eq N m ε
  rw [this, var_div, var_traco, mul_pow, ← pow_mul, mul_comm m 2, pow_mul,
    Real.sq_sqrt (Nat.cast_nonneg N), ← pow_add]

/-- O limite do `m`-ésimo momento: o número de Catalan `C_k` se `m = 2k`, zero se `m` é ímpar. -/
def momentoLimite (m : ℕ) : ℝ := if Even m then catalan (m / 2) else 0

/-- A constante da esperança. -/
def cE (m : ℕ) : ℝ := catalan (m / 2) * (m / 2 + 1 : ℕ) ^ 2 + ((m / 2 + 1 : ℕ) : ℝ) ^ (m + 1) * 2 ^ (m / 2)

/-- A constante da variância. -/
def cV (m : ℕ) : ℝ := ((m + 2 : ℕ) : ℝ) ^ (2 * m + 2) * 2 ^ (m + 1)

theorem cE_nonneg (m : ℕ) : 0 ≤ cE m := by
  unfold cE
  positivity

theorem cV_nonneg (m : ℕ) : 0 ≤ cV m := by
  unfold cV
  positivity

/-- ★★★★ OS MOMENTOS ESPERADOS: para todo `m` e todo `N ≥ 1`,
    `|E[(1/N) tr((X/√N)ᵐ)] − limite| ≤ cE(m)/N`. -/
theorem esp_momento_cota (m : ℕ) (hN : 1 ≤ N) :
    |esp N (momento N m) - momentoLimite m| ≤ cE m / N := by
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  rcases Nat.even_or_odd m with ⟨k, hk⟩ | ⟨k, hk⟩
  · have hm : m = 2 * k := by omega
    subst hm
    have hk2 : 2 * k / 2 = k := by omega
    have hL : momentoLimite (2 * k) = catalan k := by
      rw [momentoLimite, if_pos (even_two_mul k), hk2]
    rw [hL, esp_momento, pow_mul, Real.sq_sqrt (Nat.cast_nonneg N), ← pow_succ]
    obtain ⟨h1, h2⟩ := numPares_par (α := Fin N) k
    rw [Fintype.card_fin] at h1 h2
    have h3 := Nat.descFactorial_le_pow N (k + 1)
    have h4 := desc_le_pow_cota N k
    set P := numPares (α := Fin N) (2 * k)
    set D := N.descFactorial (k + 1)
    have h1' : (catalan k : ℝ) * D ≤ P := by exact_mod_cast h1
    have h2' : (P : ℝ) ≤ catalan k * D + ((k + 1 : ℕ) : ℝ) ^ (2 * k + 1) * ((N : ℝ) + 1) ^ k := by
      exact_mod_cast h2
    have h3' : (D : ℝ) ≤ (N : ℝ) ^ (k + 1) := by exact_mod_cast h3
    have h4' : (N : ℝ) ^ (k + 1) ≤ D + ((k + 1 : ℕ) : ℝ) ^ 2 * (N : ℝ) ^ k := by exact_mod_cast h4
    have h5 : ((N : ℝ) + 1) ^ k ≤ 2 ^ k * (N : ℝ) ^ k := by
      rw [← mul_pow]
      exact pow_le_pow_left₀ (by linarith) (by linarith) k
    have hC : (0 : ℝ) ≤ catalan k := Nat.cast_nonneg _
    have hA : (0 : ℝ) ≤ ((k + 1 : ℕ) : ℝ) ^ (2 * k + 1) := by positivity
    have hNk : (0 : ℝ) < (N : ℝ) ^ k := by positivity
    have hup : (P : ℝ) - catalan k * (N : ℝ) ^ (k + 1) ≤ cE (2 * k) * (N : ℝ) ^ k := by
      have e1 : (catalan k : ℝ) * D ≤ catalan k * (N : ℝ) ^ (k + 1) :=
        mul_le_mul_of_nonneg_left h3' hC
      have e2 : ((k + 1 : ℕ) : ℝ) ^ (2 * k + 1) * ((N : ℝ) + 1) ^ k
          ≤ ((k + 1 : ℕ) : ℝ) ^ (2 * k + 1) * (2 ^ k * (N : ℝ) ^ k) :=
        mul_le_mul_of_nonneg_left h5 hA
      have e3 : (0 : ℝ) ≤ catalan k * ((k + 1 : ℕ) : ℝ) ^ 2 * (N : ℝ) ^ k := by positivity
      unfold cE
      rw [hk2]
      nlinarith
    have hlow : -(cE (2 * k) * (N : ℝ) ^ k) ≤ (P : ℝ) - catalan k * (N : ℝ) ^ (k + 1) := by
      have e1 : (catalan k : ℝ) * (N : ℝ) ^ (k + 1)
          ≤ catalan k * D + catalan k * (((k + 1 : ℕ) : ℝ) ^ 2 * (N : ℝ) ^ k) := by
        rw [← mul_add]
        exact mul_le_mul_of_nonneg_left h4' hC
      have e3 : (0 : ℝ) ≤ ((k + 1 : ℕ) : ℝ) ^ (2 * k + 1) * 2 ^ k * (N : ℝ) ^ k := by positivity
      unfold cE
      rw [hk2]
      nlinarith
    have hpow : (0 : ℝ) < (N : ℝ) ^ (k + 1) := by positivity
    rw [show (P : ℝ) / (N : ℝ) ^ (k + 1) - catalan k
        = ((P : ℝ) - catalan k * (N : ℝ) ^ (k + 1)) / (N : ℝ) ^ (k + 1) by field_simp,
      abs_div, abs_of_pos hpow, div_le_div_iff₀ hpow hNpos]
    have habs : |(P : ℝ) - catalan k * (N : ℝ) ^ (k + 1)| ≤ cE (2 * k) * (N : ℝ) ^ k :=
      abs_le.mpr ⟨hlow, hup⟩
    calc |(P : ℝ) - catalan k * (N : ℝ) ^ (k + 1)| * N ≤ cE (2 * k) * (N : ℝ) ^ k * N :=
          mul_le_mul_of_nonneg_right habs hNpos.le
      _ = cE (2 * k) * (N : ℝ) ^ (k + 1) := by ring
  · have hm : m = 2 * k + 1 := hk
    subst hm
    have hL : momentoLimite (2 * k + 1) = 0 := by
      rw [momentoLimite, if_neg (Nat.not_even_iff_odd.mpr ⟨k, rfl⟩)]
    rw [hL, esp_momento, numPares_impar]
    simp only [Nat.cast_zero, zero_div, sub_zero, abs_zero]
    exact div_nonneg (cE_nonneg _) hNpos.le

/-- ★★★★ A VARIÂNCIA DO MOMENTO: para todo `m` e todo `N ≥ 1`,
    `Var[(1/N) tr((X/√N)ᵐ)] ≤ cV(m)/N`. -/
theorem var_momento_cota (m : ℕ) (hN : 1 ≤ N) : var N (momento N m) ≤ cV m / N := by
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  rw [var_momento]
  have h := card_pares_ligados (α := Fin N) m
  rw [Fintype.card_fin] at h
  have h' : (#(((fechados (α := Fin N) m) ×ˢ (fechados m)).filter fun w =>
        ParL (arestas w.1.1 w.1.2 ++ arestas w.2.1 w.2.2) ∧
        ¬ (ParL (arestas w.1.1 w.1.2) ∧ ParL (arestas w.2.1 w.2.2))) : ℝ)
      ≤ ((m + 2 : ℕ) : ℝ) ^ (2 * m + 2) * ((N : ℝ) + 1) ^ (m + 1) := by exact_mod_cast h
  have h5 : ((N : ℝ) + 1) ^ (m + 1) ≤ 2 ^ (m + 1) * (N : ℝ) ^ (m + 1) := by
    rw [← mul_pow]
    exact pow_le_pow_left₀ (by linarith) (by linarith) (m + 1)
  have hA : (0 : ℝ) ≤ ((m + 2 : ℕ) : ℝ) ^ (2 * m + 2) := by positivity
  have hpow : (0 : ℝ) < (N : ℝ) ^ (m + 2) := by positivity
  rw [div_le_div_iff₀ hpow hNpos]
  unfold cV
  calc _ ≤ ((m + 2 : ℕ) : ℝ) ^ (2 * m + 2) * (2 ^ (m + 1) * (N : ℝ) ^ (m + 1)) * N :=
        mul_le_mul_of_nonneg_right (h'.trans (mul_le_mul_of_nonneg_left h5 hA)) hNpos.le
    _ = _ := by ring

/-- ★★★★ A COTA DE DESVIO: para todo `m`, todo `δ > 0` e `N ≥ max 1 (2 cE(m)/δ)`,
    `P(|(1/N) tr((X/√N)ᵐ) − limite| ≥ δ) ≤ 4 cV(m) / (δ² N)`. -/
theorem prob_desvio (m : ℕ) {δ : ℝ} (hδ : 0 < δ) (hN : 1 ≤ N) (hNδ : 2 * cE m / δ ≤ N) :
    prob N (fun ε => δ ≤ |momento N m ε - momentoLimite m|) ≤ 4 * cV m / (δ ^ 2 * N) := by
  have hN' : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hNpos : (0 : ℝ) < N := by linarith
  have hE := esp_momento_cota N m hN
  have hE2 : cE m / N ≤ δ / 2 := by
    rw [div_le_iff₀ hNpos]
    rw [div_le_iff₀ hδ] at hNδ
    linarith
  calc prob N (fun ε => δ ≤ |momento N m ε - momentoLimite m|)
      ≤ prob N (fun ε => δ / 2 ≤ |momento N m ε - esp N (momento N m)|) := by
        apply prob_mono
        intro ε hε
        have := abs_sub_le (momento N m ε) (esp N (momento N m)) (momentoLimite m)
        linarith
    _ ≤ var N (momento N m) / (δ / 2) ^ 2 := chebyshev N _ (by linarith)
    _ ≤ (cV m / N) / (δ / 2) ^ 2 :=
        (div_le_div_iff_of_pos_right (by positivity)).mpr (var_momento_cota N m hN)
    _ = 4 * cV m / (δ ^ 2 * N) := by field_simp; ring

/-- ★★★★ OS MOMENTOS EMPÍRICOS CONVERGEM EM PROBABILIDADE:
    `P(|(1/N) tr((X/√N)ᵐ) − limite| ≥ δ) → 0` quando `N → ∞`, para todo `m` e todo `δ > 0`. -/
theorem momento_em_probabilidade (m : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    Tendsto (fun N => prob N (fun ε => δ ≤ |momento N m ε - momentoLimite m|)) atTop (𝓝 0) := by
  apply squeeze_zero' (Eventually.of_forall fun N => prob_nonneg N _) _
    (tendsto_const_div_atTop_nhds_zero_nat (4 * cV m / δ ^ 2))
  filter_upwards [eventually_ge_atTop (max 1 ⌈2 * cE m / δ⌉₊)] with N hN
  have h1 : 1 ≤ N := le_of_max_le_left hN
  have h2 : 2 * cE m / δ ≤ N := (Nat.le_ceil _).trans (by exact_mod_cast le_of_max_le_right hN)
  rw [div_div]
  exact prob_desvio N m hδ h1 h2

/-- ★★★★ OS MOMENTOS ESPERADOS CONVERGEM: `E[(1/N) tr((X/√N)ᵐ)] → C_{m/2}` (zero se ímpar). -/
theorem esp_momento_converge (m : ℕ) :
    Tendsto (fun N => esp N (momento N m)) atTop (𝓝 (momentoLimite m)) := by
  rw [tendsto_iff_norm_sub_tendsto_zero]
  apply squeeze_zero' (Eventually.of_forall fun N => norm_nonneg _) _
    (tendsto_const_div_atTop_nhds_zero_nat (cE m))
  filter_upwards [eventually_ge_atTop 1] with N hN
  rw [Real.norm_eq_abs]
  exact esp_momento_cota N m hN

/-- ★★★★ A VARIÂNCIA VAI A ZERO. -/
theorem var_momento_converge (m : ℕ) :
    Tendsto (fun N => var N (momento N m)) atTop (𝓝 0) := by
  apply squeeze_zero' _ _ (tendsto_const_div_atTop_nhds_zero_nat (cV m))
  · exact Eventually.of_forall fun N => by
      unfold var esp
      have := card_pos' N
      positivity
  · filter_upwards [eventually_ge_atTop 1] with N hN
    exact var_momento_cota N m hN

end TGLExt.AMatrizDeSinais
