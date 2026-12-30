/-
# Positividade do funcional diagonal nos monômios de Bost–Connes

Positividade do funcional `ω(μ_m μ_n*) = [m = n]·n^{-β}` sobre combinações finitas
`a = Σ cᵢ μ_{mᵢ} μ_{nᵢ}*`: `ω(a* a) ≥ 0` para `β > 1` e índices positivos [REAL]. O valor `n^{-β}` é o da
dinâmica de escala [KNOWN]; em `OSistemaDeBostConnes.o_peso_do_alcance` a condição KMS no gerador é
hipótese, e em `AClassificacaoKMSDeBostConnes` a invariância pela fase, a relação KMS nos geradores e o
valor 1 na unidade dão a unicidade na escala.

A prova usa a ação nos índices da base [KNOWN: a representação canônica na escala]: `μ_n` leva `ε_k`
a `ε_{n·k}` e `μ_n*` leva `ε_k` a `ε_{k/n}` quando `n ∣ k` e a zero quando não. O monômio `μ_m μ_n*` é a
função parcial `k ↦ m·(k/n)` (`age`; `produto` é a composição dessas ações,
`AClassificacaoKMSDeBostConnes.o_produto_e_a_composicao`; operadores num espaço de Hilbert não são
tipados [OPEN]), e o peso de Gibbs `k^{-β}` soma
sobre a órbita (`forma`). Duas coisas se provam:

* a forma de Gibbs é semidefinida positiva — soma de quadrados nas fibras da ação
  (`a_forma_e_positiva`, `β > 1`), pelo mesmo argumento de `OEstadoKMSDeCuntz.forma_de_gram`, aqui com
  alvo arbitrário (`forma_de_gram`);
* a forma de Gibbs é o estado vezes a partição: `forma β x y = ω(x* y)·Z(β)` (`a_forma_e_o_estado`,
  `β > 0`, índices positivos), com `ω(m,n) = [m = n]·n^{-β}`
  definido aqui (`estado`) e `Z(β) = Σ k^{-β}` (`particao`).
  Esse elo passa por uma identidade de gcd/lcm (`o_gcd_e_o_lcm`): quando as razões `m/n`
  coincidem, o produto dos monômios cai na diagonal e o degrau é o `lcm` dos denominadores.

Disso sai, para `β > 1` e índices positivos, ★★★★ `o_estado_de_bost_connes_e_positivo` (na reta) e
★★★★ `o_estado_e_positivo_em_C` (com coeficientes complexos, pela hermiticidade do núcleo).

Fora deste módulo: a relação KMS nos geradores e a unicidade na escala, em
`AClassificacaoKMSDeBostConnes`; o produto cruzado `C*(ℚ/ℤ) ⋊ ℕ^×` com a parte comutativa `e(r)` [OPEN];
a classificação KMS [KNOWN: Bost e Connes, 1995]: estado KMS_β único para `0 < β ≤ 1`; para `β > 1`, os
estados extremos são permutados livre e transitivamente por `Gal(ℚ^ab/ℚ)`.
-/
import TGLExt.OSistemaDeBostConnes

namespace TGLExt.OPositividadeDeBostConnes

open scoped ComplexOrder

noncomputable section

/-! ## A escala, os monômios e a ação na base -/

/-- Um monômio da escala: `(m, n)` lê `μ_m μ_n*`. -/
abbrev Mono := ℕ × ℕ

/-- O adjunto troca os dois lados: `(μ_m μ_n*)* = μ_n μ_m*`. -/
def adjunto (x : Mono) : Mono := (x.2, x.1)

/-- O produto de dois monômios, por definição: com `d = gcd(n, a)`,
    `(μ_m μ_n*)(μ_a μ_b*) = μ_{m·(a/d)} μ_{b·(n/d)}*`, segundo a relação `μ_n* μ_a = μ_{a/d} μ_{n/d}*`
    [KNOWN: Bost e Connes, 1995]; nas ações dos índices é a composição
    (`AClassificacaoKMSDeBostConnes.o_produto_e_a_composicao`). -/
def produto (x y : Mono) : Mono :=
  (x.1 * (y.1 / Nat.gcd x.2 y.1), y.2 * (x.2 / Nat.gcd x.2 y.1))

/-- Onde o monômio leva o vetor de base `ε_k`: `μ_m μ_n* ε_k = ε_{m·(k/n)}` se `n ∣ k`, e `0`
    se não divide. `none` é o zero. -/
def age (x : Mono) (k : ℕ) : Option ℕ :=
  if x.2 ∣ k then some (x.1 * (k / x.2)) else none

/-- O núcleo da forma no passo `k`: `⟨x ε_k, y ε_k⟩`, que é 1 quando os dois caem no mesmo
    vetor de base e 0 quando caem em vetores diferentes ou no zero. -/
def nucleo (x y : Mono) (k : ℕ) : ℝ :=
  if age x k = age y k ∧ age x k ≠ none then 1 else 0

/-- O peso de Gibbs do passo `k` na escala: `k^{-β}`. No passo 0 o peso é zero para `β > 0`
    (`peso_zero`). -/
def peso (β : ℝ) (k : ℕ) : ℝ := (k : ℝ) ^ (-β)

/-- A partição: `Z(β) = Σ k^{-β}`; para `β > 1` é a série da zeta (`OSistemaDeBostConnes`), e a
    igualdade `particao β = ζ(β)` não é enunciada aqui. -/
def particao (β : ℝ) : ℝ := ∑' k : ℕ, peso β k

/-- A forma de Gibbs do par de monômios: `Σ_k k^{-β} ⟨x ε_k, y ε_k⟩`. -/
def forma (β : ℝ) (x y : Mono) : ℝ := ∑' k : ℕ, peso β k * nucleo x y k

/-- O estado nos monômios: `ω(μ_m μ_n*) = [m = n]·n^{-β}`. -/
def estado (β : ℝ) (x : Mono) : ℝ := if x.1 = x.2 then peso β x.1 else 0

/-! ## Duas contas com a parte real -/

theorem re_mul_ofReal (z : ℂ) (r : ℝ) : (z * (r : ℂ)).re = z.re * r := by
  rw [Complex.mul_re, Complex.ofReal_re, Complex.ofReal_im, mul_zero, sub_zero]

theorem im_mul_ofReal (z : ℂ) (r : ℝ) : (z * (r : ℂ)).im = z.im * r := by
  rw [Complex.mul_im, Complex.ofReal_re, Complex.ofReal_im, mul_zero, zero_add]

theorem im_star_mul (z w : ℂ) : (star z * w).im = -((star w * z).im) := by
  have h : star w * z = star (star z * w) := by rw [star_mul, star_star]
  rw [h, Complex.star_def, Complex.conj_im, neg_neg]

/-! ## O peso -/

theorem peso_zero {β : ℝ} (hβ : 0 < β) : peso β 0 = 0 := by
  simp only [peso]
  rw [Nat.cast_zero, Real.zero_rpow (neg_ne_zero.mpr (ne_of_gt hβ))]

theorem peso_um (β : ℝ) : peso β 1 = 1 := by
  simp only [peso]
  rw [Nat.cast_one, Real.one_rpow]

theorem peso_nonneg (β : ℝ) (k : ℕ) : 0 ≤ peso β k :=
  Real.rpow_nonneg (Nat.cast_nonneg k) _

theorem peso_mul (β : ℝ) (m k : ℕ) : peso β (m * k) = peso β m * peso β k := by
  simp only [peso]
  rw [Nat.cast_mul, Real.mul_rpow (Nat.cast_nonneg m) (Nat.cast_nonneg k)]

theorem peso_eq_inv (β : ℝ) (k : ℕ) : peso β k = ((k : ℝ) ^ β)⁻¹ := by
  simp only [peso]
  rw [Real.rpow_neg (Nat.cast_nonneg k)]

/-- Acima de um a partição converge (é o mesmo limiar de `OSistemaDeBostConnes`). -/
theorem peso_somavel {β : ℝ} (hβ : 1 < β) : Summable (peso β) :=
  (Real.summable_nat_rpow_inv.mpr hβ).congr fun k => (peso_eq_inv β k).symm

theorem particao_pos {β : ℝ} (hβ : 1 < β) : 0 < particao β :=
  (peso_somavel hβ).tsum_pos (fun k => peso_nonneg β k) 1 (by rw [peso_um]; norm_num)

/-! ## O núcleo -/

theorem nucleo_nonneg (x y : Mono) (k : ℕ) : 0 ≤ nucleo x y k := by
  simp only [nucleo]; split_ifs <;> norm_num

theorem nucleo_le_um (x y : Mono) (k : ℕ) : nucleo x y k ≤ 1 := by
  simp only [nucleo]; split_ifs <;> norm_num

theorem nucleo_simetrico (x y : Mono) (k : ℕ) : nucleo y x k = nucleo x y k := by
  simp only [nucleo]
  by_cases h : age x k = age y k
  · by_cases hn : age x k = none
    · rw [if_neg (fun hc => hc.2 (h.symm.trans hn)), if_neg (fun hc => hc.2 hn)]
    · rw [if_pos ⟨h.symm, fun hc => hn (h.trans hc)⟩, if_pos ⟨h, hn⟩]
  · rw [if_neg (fun hc => h hc.1.symm), if_neg (fun hc => h hc.1)]

theorem forma_somavel {β : ℝ} (hβ : 1 < β) (x y : Mono) :
    Summable (fun k => peso β k * nucleo x y k) := by
  refine Summable.of_nonneg_of_le
    (fun k => mul_nonneg (peso_nonneg β k) (nucleo_nonneg x y k)) (fun k => ?_) (peso_somavel hβ)
  calc peso β k * nucleo x y k ≤ peso β k * 1 :=
        mul_le_mul_of_nonneg_left (nucleo_le_um x y k) (peso_nonneg β k)
    _ = peso β k := mul_one _

theorem forma_simetrica (β : ℝ) (x y : Mono) : forma β y x = forma β x y :=
  tsum_congr fun k => by rw [nucleo_simetrico]

/-! ## A forma de Gram: soma de quadrados nas fibras

    O mesmo argumento de `OEstadoKMSDeCuntz.forma_de_gram`, com alvo arbitrário:
    no Nome de Cuntz o alvo é uma palavra (`List Bool`), aqui é um degrau da escala (`ℕ`). -/

/-- A fibra: a soma dos coeficientes que caem no mesmo lugar. -/
def fibra {N : ℕ} {V : Type} [DecidableEq V] (A : Fin N → Option V) (c : Fin N → ℂ)
    (v : Option V) : ℂ :=
  ∑ j ∈ Finset.univ.filter (fun j => A j = v), c j

/-- ★★★ A FORMA DE GRAM: `0 ≤ Σ c̄ᵢ cⱼ [Aᵢ = Aⱼ ≠ none]` (soma de quadrados nas fibras). -/
theorem forma_de_gram {N : ℕ} {V : Type} [DecidableEq V] (A : Fin N → Option V) (c : Fin N → ℂ)
    (K : Fin N → Fin N → ℝ)
    (hK : ∀ i j, K i j = if A i = A j ∧ A i ≠ none then (1 : ℝ) else 0) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j * ((K i j : ℝ) : ℂ) := by
  classical
  have h1 : ∀ i, ∑ j, star (c i) * c j * ((K i j : ℝ) : ℂ)
      = if A i ≠ none then star (c i) * fibra A c (A i) else 0 := by
    intro i
    by_cases hi : A i = none
    · refine (Finset.sum_eq_zero fun j _ => ?_).trans (if_neg (not_not.mpr hi)).symm
      rw [hK i j, if_neg (fun h => h.2 hi), Complex.ofReal_zero, mul_zero]
    · rw [if_pos (show A i ≠ none from hi)]
      simp only [fibra, Finset.sum_filter, Finset.mul_sum]
      refine Finset.sum_congr rfl fun j _ => ?_
      by_cases hj : A j = A i
      · rw [hK i j, if_pos (show A i = A j ∧ A i ≠ none from ⟨hj.symm, hi⟩), Complex.ofReal_one,
          mul_one, if_pos hj]
      · rw [hK i j, if_neg (show ¬ (A i = A j ∧ A i ≠ none) from fun h => hj h.1.symm),
          Complex.ofReal_zero, mul_zero, if_neg hj, mul_zero]
  rw [Finset.sum_congr rfl fun i _ => h1 i]
  rw [← Finset.sum_fiberwise_of_maps_to (s := Finset.univ) (g := A) (t := Finset.univ.image A)
    (fun i _ => Finset.mem_image_of_mem A (Finset.mem_univ i))]
  refine Finset.sum_nonneg fun v _ => ?_
  have h2 : ∑ i ∈ Finset.univ.filter (fun i => A i = v),
      (if A i ≠ none then star (c i) * fibra A c (A i) else 0)
      = if v ≠ none then star (fibra A c v) * fibra A c v else 0 := by
    by_cases hv : v = none
    · rw [if_neg (show ¬ (v ≠ none) from not_not.mpr hv)]
      refine Finset.sum_eq_zero fun i hi => ?_
      rw [(Finset.mem_filter.mp hi).2, if_neg (show ¬ (v ≠ none) from not_not.mpr hv)]
    · rw [if_pos (show v ≠ none from hv)]
      rw [show fibra A c v = ∑ j ∈ Finset.univ.filter (fun j => A j = v), c j from rfl, star_sum,
        Finset.sum_mul]
      refine Finset.sum_congr rfl fun i hi => ?_
      rw [(Finset.mem_filter.mp hi).2, if_pos (show v ≠ none from hv)]
      rfl
  rw [h2]
  split_ifs
  · exact star_mul_self_nonneg _
  · exact le_refl 0

/-- A mesma forma, lida na reta: como o núcleo é real, a parte real carrega tudo. -/
theorem gram_real {N : ℕ} (x : Fin N → Mono) (c : Fin N → ℂ) (k : ℕ) :
    0 ≤ ∑ i, ∑ j, (star (c i) * c j).re * nucleo (x i) (x j) k := by
  have h := forma_de_gram (fun i => age (x i) k) c (fun i j => nucleo (x i) (x j) k)
    (fun _ _ => rfl)
  have h2 : (∑ i, ∑ j, star (c i) * c j * ((nucleo (x i) (x j) k : ℝ) : ℂ)).re
      = ∑ i, ∑ j, (star (c i) * c j).re * nucleo (x i) (x j) k := by
    simp only [Complex.re_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
      re_mul_ofReal _ (nucleo (x i) (x j) k)
  rw [← h2]
  simpa using (Complex.le_def.mp h).1

/-- ★★★★ A FORMA DE GIBBS É SEMIDEFINIDA POSITIVA: para `β > 1` e toda combinação finita de
    monômios, `Σ Re(c̄ᵢcⱼ)·forma(xᵢ, xⱼ) ≥ 0`. Cada passo da escala dá um quadrado (a forma de Gram),
    e o peso de Gibbs é não negativo em todo passo. -/
theorem a_forma_e_positiva {N : ℕ} {β : ℝ} (hβ : 1 < β) (x : Fin N → Mono) (c : Fin N → ℂ) :
    0 ≤ ∑ i, ∑ j, (star (c i) * c j).re * forma β (x i) (x j) := by
  have hcomb : HasSum
      (fun k => ∑ i, ∑ j, (star (c i) * c j).re * (peso β k * nucleo (x i) (x j) k))
      (∑ i, ∑ j, (star (c i) * c j).re * forma β (x i) (x j)) :=
    hasSum_sum fun i _ => hasSum_sum fun j _ =>
      ((forma_somavel hβ (x i) (x j)).hasSum).mul_left _
  rw [← hcomb.tsum_eq]
  refine tsum_nonneg fun k => ?_
  calc (0 : ℝ) ≤ peso β k * ∑ i, ∑ j, (star (c i) * c j).re * nucleo (x i) (x j) k :=
        mul_nonneg (peso_nonneg β k) (gram_real x c k)
    _ = ∑ i, ∑ j, (star (c i) * c j).re * (peso β k * nucleo (x i) (x j) k) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by ring

/-! ## O que a forma vale: a razão e o lcm -/

theorem nucleo_eq_um_iff {x y : Mono} {k : ℕ} :
    (age x k = age y k ∧ age x k ≠ none) ↔
      (x.2 ∣ k ∧ y.2 ∣ k ∧ x.1 * (k / x.2) = y.1 * (k / y.2)) := by
  simp only [age]
  constructor
  · rintro ⟨heq, hne⟩
    by_cases hx : x.2 ∣ k
    · rw [if_pos hx] at heq
      by_cases hy : y.2 ∣ k
      · rw [if_pos hy] at heq
        exact ⟨hx, hy, Option.some.inj heq⟩
      · rw [if_neg hy] at heq
        exact absurd heq (by simp)
    · rw [if_neg hx] at hne
      exact absurd rfl hne
  · rintro ⟨hx, hy, h⟩
    rw [if_pos hx, if_pos hy, h]
    exact ⟨rfl, by simp⟩

/-- Na escala, dois monômios caem no mesmo degrau se e só se têm a mesma razão. -/
theorem a_razao_decide {m n a b s t : ℕ} (hb : 0 < b) (hs : 0 < s) (h : n * s = b * t) :
    (m * s = a * t) ↔ (m * b = a * n) := by
  constructor
  · intro he
    refine Nat.eq_of_mul_eq_mul_right hs ?_
    calc m * b * s = m * s * b := by ring
      _ = a * t * b := by rw [he]
      _ = a * (b * t) := by ring
      _ = a * (n * s) := by rw [h]
      _ = a * n * s := by ring
  · intro he
    refine Nat.eq_of_mul_eq_mul_right hb ?_
    calc m * s * b = m * b * s := by ring
      _ = a * n * s := by rw [he]
      _ = a * (n * s) := by ring
      _ = a * (b * t) := by rw [h]
      _ = a * t * b := by ring

theorem a_razao_no_passo {x y : Mono} (hx : 0 < x.2) (hy : 0 < y.2) {k : ℕ} (hk : 0 < k)
    (hdx : x.2 ∣ k) (hdy : y.2 ∣ k) :
    (x.1 * (k / x.2) = y.1 * (k / y.2)) ↔ x.1 * y.2 = y.1 * x.2 := by
  obtain ⟨s, hs⟩ := hdx
  obtain ⟨t, ht⟩ := hdy
  have hs0 : 0 < s := by
    rcases Nat.eq_zero_or_pos s with rfl | h
    · rw [Nat.mul_zero] at hs; omega
    · exact h
  have hks : k / x.2 = s := by rw [hs, Nat.mul_div_cancel_left s hx]
  have hkt : k / y.2 = t := by rw [ht, Nat.mul_div_cancel_left t hy]
  rw [hks, hkt]
  exact a_razao_decide hy hs0 (by rw [← hs, ← ht])

theorem lcm_pos {m n : ℕ} (hm : 0 < m) (hn : 0 < n) : 0 < Nat.lcm m n := by
  rcases Nat.eq_zero_or_pos (Nat.lcm m n) with h | h
  · have h1 := Nat.gcd_mul_lcm m n
    rw [h, Nat.mul_zero] at h1
    have h2 := Nat.mul_pos hm hn
    omega
  · exact h

theorem gcd_pos {m a : ℕ} (hm : 0 < m) : 0 < Nat.gcd m a := by
  rcases Nat.eq_zero_or_pos (Nat.gcd m a) with h | h
  · exact absurd (Nat.eq_zero_of_zero_dvd (h ▸ Nat.gcd_dvd_left m a)) (by omega)
  · exact h

/-- O núcleo em forma fechada: só a razão e o lcm dos denominadores. -/
theorem o_nucleo_e_a_razao {x y : Mono} (hx : 0 < x.2) (hy : 0 < y.2) {k : ℕ} (hk : 0 < k) :
    nucleo x y k = if x.1 * y.2 = y.1 * x.2 ∧ Nat.lcm x.2 y.2 ∣ k then 1 else 0 := by
  simp only [nucleo]
  refine if_congr ?_ rfl rfl
  rw [nucleo_eq_um_iff]
  constructor
  · rintro ⟨hdx, hdy, heq⟩
    exact ⟨(a_razao_no_passo hx hy hk hdx hdy).mp heq, Nat.lcm_dvd hdx hdy⟩
  · rintro ⟨hr, hl⟩
    have hdx : x.2 ∣ k := dvd_trans (Nat.dvd_lcm_left _ _) hl
    have hdy : y.2 ∣ k := dvd_trans (Nat.dvd_lcm_right _ _) hl
    exact ⟨hdx, hdy, (a_razao_no_passo hx hy hk hdx hdy).mpr hr⟩

/-- A soma do peso sobre os múltiplos de `N` é o peso de `N` vezes a partição inteira. -/
theorem a_soma_sobre_os_multiplos (β : ℝ) {N : ℕ} (hN : 0 < N) :
    ∑' k : ℕ, peso β k * (if N ∣ k then (1 : ℝ) else 0) = peso β N * particao β := by
  have hinj : Function.Injective (fun j : ℕ => N * j) := fun a b hab =>
    Nat.eq_of_mul_eq_mul_left hN hab
  have hsupp : Function.support (fun k : ℕ => peso β k * (if N ∣ k then (1 : ℝ) else 0))
      ⊆ Set.range (fun j : ℕ => N * j) := by
    intro k hk
    by_cases hd : N ∣ k
    · obtain ⟨j, rfl⟩ := hd
      exact ⟨j, rfl⟩
    · exact absurd (by simp [hd] : peso β k * (if N ∣ k then (1 : ℝ) else 0) = 0) hk
  have hval : ∀ j : ℕ, peso β (N * j) * (if N ∣ N * j then (1 : ℝ) else 0)
      = peso β N * peso β j := by
    intro j
    rw [if_pos ⟨j, rfl⟩, mul_one, peso_mul]
  rw [← hinj.tsum_eq hsupp]
  refine (tsum_congr hval).trans ?_
  exact tsum_mul_left

/-- ★★★ A FORMA EM FORMA FECHADA: fora da razão comum ela é zero; na razão comum é o degrau
    do `lcm` vezes a partição. -/
theorem a_forma_e_a_razao {β : ℝ} (hβ : 0 < β) {x y : Mono} (hx : 0 < x.2) (hy : 0 < y.2) :
    forma β x y
      = if x.1 * y.2 = y.1 * x.2 then peso β (Nat.lcm x.2 y.2) * particao β else 0 := by
  simp only [forma]
  by_cases hr : x.1 * y.2 = y.1 * x.2
  · rw [if_pos hr, ← a_soma_sobre_os_multiplos β (lcm_pos hx hy)]
    refine tsum_congr fun k => ?_
    rcases Nat.eq_zero_or_pos k with rfl | hk
    · rw [peso_zero hβ, zero_mul, zero_mul]
    · rw [o_nucleo_e_a_razao hx hy hk, if_congr (and_iff_right hr) rfl rfl]
  · have hz : ∀ k : ℕ, peso β k * nucleo x y k = 0 := by
      intro k
      rcases Nat.eq_zero_or_pos k with rfl | hk
      · rw [peso_zero hβ, zero_mul]
      · rw [o_nucleo_e_a_razao hx hy hk, if_neg (fun hc => hr hc.1), mul_zero]
    rw [if_neg hr]
    exact (tsum_congr hz).trans tsum_zero

/-! ## O elo: a forma de Gibbs é o estado em x*·y vezes a partição -/

/-- Quando as razões coincidem, `gcd(m, a)·lcm(n, b) = n·a`. É a identidade que faz o produto
    dos monômios cair exatamente no degrau do `lcm`. -/
theorem o_gcd_e_o_lcm {m n a b : ℕ} (hn : 0 < n) (h : m * b = a * n) :
    Nat.gcd m a * Nat.lcm n b = n * a := by
  have hg : 0 < Nat.gcd n b := gcd_pos hn
  have hstep : Nat.gcd m a * b = a * Nat.gcd n b := by
    calc Nat.gcd m a * b = Nat.gcd (m * b) (a * b) := (Nat.gcd_mul_right m b a).symm
      _ = Nat.gcd (a * n) (a * b) := by rw [h]
      _ = a * Nat.gcd n b := Nat.gcd_mul_left a n b
  refine Nat.eq_of_mul_eq_mul_right hg ?_
  calc Nat.gcd m a * Nat.lcm n b * Nat.gcd n b
      = Nat.gcd m a * (Nat.gcd n b * Nat.lcm n b) := by ring
    _ = Nat.gcd m a * (n * b) := by rw [Nat.gcd_mul_lcm]
    _ = Nat.gcd m a * b * n := by ring
    _ = a * Nat.gcd n b * n := by rw [hstep]
    _ = n * a * Nat.gcd n b := by ring

/-- O estado no produto `x* y`, em forma fechada. -/
theorem o_produto_do_adjunto (β : ℝ) {x y : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) :
    estado β (produto (adjunto x) y)
      = if x.1 * y.2 = y.1 * x.2 then peso β (Nat.lcm x.2 y.2) else 0 := by
  have hd : 0 < Nat.gcd x.1 y.1 := gcd_pos hx1
  have hdm : Nat.gcd x.1 y.1 ∣ x.1 := Nat.gcd_dvd_left _ _
  have hda : Nat.gcd x.1 y.1 ∣ y.1 := Nat.gcd_dvd_right _ _
  have hA : (x.2 * (y.1 / Nat.gcd x.1 y.1) = y.2 * (x.1 / Nat.gcd x.1 y.1))
      ↔ x.1 * y.2 = y.1 * x.2 := by
    constructor
    · intro h
      have h2 : x.2 * y.1 = y.2 * x.1 := by
        calc x.2 * y.1 = x.2 * (y.1 / Nat.gcd x.1 y.1 * Nat.gcd x.1 y.1) := by
              rw [Nat.div_mul_cancel hda]
          _ = x.2 * (y.1 / Nat.gcd x.1 y.1) * Nat.gcd x.1 y.1 := by ring
          _ = y.2 * (x.1 / Nat.gcd x.1 y.1) * Nat.gcd x.1 y.1 := by rw [h]
          _ = y.2 * (x.1 / Nat.gcd x.1 y.1 * Nat.gcd x.1 y.1) := by ring
          _ = y.2 * x.1 := by rw [Nat.div_mul_cancel hdm]
      calc x.1 * y.2 = y.2 * x.1 := by ring
        _ = x.2 * y.1 := h2.symm
        _ = y.1 * x.2 := by ring
    · intro h
      refine Nat.eq_of_mul_eq_mul_right hd ?_
      calc x.2 * (y.1 / Nat.gcd x.1 y.1) * Nat.gcd x.1 y.1
          = x.2 * (y.1 / Nat.gcd x.1 y.1 * Nat.gcd x.1 y.1) := by ring
        _ = x.2 * y.1 := by rw [Nat.div_mul_cancel hda]
        _ = y.1 * x.2 := by ring
        _ = x.1 * y.2 := h.symm
        _ = y.2 * x.1 := by ring
        _ = y.2 * (x.1 / Nat.gcd x.1 y.1 * Nat.gcd x.1 y.1) := by rw [Nat.div_mul_cancel hdm]
        _ = y.2 * (x.1 / Nat.gcd x.1 y.1) * Nat.gcd x.1 y.1 := by ring
  have hB : x.1 * y.2 = y.1 * x.2 → x.2 * (y.1 / Nat.gcd x.1 y.1) = Nat.lcm x.2 y.2 := by
    intro h
    refine Nat.eq_of_mul_eq_mul_left hd ?_
    calc Nat.gcd x.1 y.1 * (x.2 * (y.1 / Nat.gcd x.1 y.1))
        = x.2 * (Nat.gcd x.1 y.1 * (y.1 / Nat.gcd x.1 y.1)) := by ring
      _ = x.2 * y.1 := by rw [Nat.mul_div_cancel' hda]
      _ = Nat.gcd x.1 y.1 * Nat.lcm x.2 y.2 := (o_gcd_e_o_lcm hx2 h).symm
  simp only [estado, produto, adjunto]
  by_cases hr : x.1 * y.2 = y.1 * x.2
  · rw [if_pos (hA.mpr hr), if_pos hr, hB hr]
  · rw [if_neg (fun hc => hr (hA.mp hc)), if_neg hr]

/-- ★★★★ A FORMA DE GIBBS É O ESTADO VEZES A PARTIÇÃO: `Σ_k k^{-β} ⟨x ε_k, y ε_k⟩ = ω(x* y)·Z(β)`,
    para `β > 0` e índices positivos; para `β > 1`, `Z(β) > 0` e a positividade da forma passa a
    `estado`. -/
theorem a_forma_e_o_estado {β : ℝ} (hβ : 0 < β) {x y : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2)
    (hy2 : 0 < y.2) : forma β x y = estado β (produto (adjunto x) y) * particao β := by
  rw [a_forma_e_a_razao hβ hx2 hy2, o_produto_do_adjunto β hx1 hx2]
  by_cases hr : x.1 * y.2 = y.1 * x.2
  · rw [if_pos hr, if_pos hr]
  · rw [if_neg hr, if_neg hr, zero_mul]

/-- O alcance de um monômio: `ω(x* x) = n^{-β}`, o peso do denominador. -/
theorem o_estado_do_alcance (β : ℝ) {x : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2) :
    estado β (produto (adjunto x) x) = peso β x.2 := by
  rw [o_produto_do_adjunto β hx1 hx2, if_pos rfl, Nat.lcm_self]

/-- O estado é hermitiano nos monômios: `ω(x* y) = ω(y* x)`. -/
theorem o_estado_e_hermitiano (β : ℝ) {x y : Mono} (hx1 : 0 < x.1) (hx2 : 0 < x.2)
    (hy1 : 0 < y.1) (hy2 : 0 < y.2) :
    estado β (produto (adjunto y) x) = estado β (produto (adjunto x) y) := by
  rw [o_produto_do_adjunto β hy1 hy2, o_produto_do_adjunto β hx1 hx2, Nat.lcm_comm y.2 x.2]
  exact if_congr eq_comm rfl rfl

/-! ## A positividade do estado -/

/-- ★★★★ POSITIVIDADE DO FUNCIONAL DIAGONAL: para `β > 1`, índices positivos e coeficientes
    complexos, `0 ≤ Σ Re(c̄ᵢcⱼ)·estado β (xᵢ* xⱼ)`, com `estado β (m,n) = [m = n]·n^{-β}` [REAL]. A
    relação KMS não entra no enunciado; a unicidade sob ela, com a invariância pela fase e o valor 1
    na unidade, está em `AClassificacaoKMSDeBostConnes`. -/
theorem o_estado_de_bost_connes_e_positivo {N : ℕ} {β : ℝ} (hβ : 1 < β) (x : Fin N → Mono)
    (hx1 : ∀ i, 0 < (x i).1) (hx2 : ∀ i, 0 < (x i).2) (c : Fin N → ℂ) :
    0 ≤ ∑ i, ∑ j, (star (c i) * c j).re * estado β (produto (adjunto (x i)) (x j)) := by
  have hβ0 : 0 < β := by linarith
  have hZ : 0 < particao β := particao_pos hβ
  have h := a_forma_e_positiva hβ x c
  have heq : ∑ i, ∑ j, (star (c i) * c j).re * forma β (x i) (x j)
      = (∑ i, ∑ j, (star (c i) * c j).re
        * estado β (produto (adjunto (x i)) (x j))) * particao β := by
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [a_forma_e_o_estado hβ0 (hx1 i) (hx2 i) (hx2 j)]
    ring
  rw [heq] at h
  have hdiv := div_nonneg h (le_of_lt hZ)
  rwa [mul_div_assoc, div_self (ne_of_gt hZ), mul_one] at hdiv

/-- A forma quadrática do estado é real: a parte imaginária some, porque o núcleo é
    hermitiano. Logo a desigualdade na reta é a desigualdade inteira. -/
theorem a_forma_do_estado_e_real {N : ℕ} (β : ℝ) (x : Fin N → Mono)
    (hx1 : ∀ i, 0 < (x i).1) (hx2 : ∀ i, 0 < (x i).2) (c : Fin N → ℂ) :
    ∑ i, ∑ j, star (c i) * c j * ((estado β (produto (adjunto (x i)) (x j)) : ℝ) : ℂ)
      = ((∑ i, ∑ j, (star (c i) * c j).re
          * estado β (produto (adjunto (x i)) (x j)) : ℝ) : ℂ) := by
  refine Complex.ext ?_ ?_
  · rw [Complex.ofReal_re]
    simp only [Complex.re_sum]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
      re_mul_ofReal _ (estado β (produto (adjunto (x i)) (x j)))
  · rw [Complex.ofReal_im]
    simp only [Complex.im_sum]
    have hanti : ∀ i j, (star (c i) * c j).im * estado β (produto (adjunto (x i)) (x j))
        = -((star (c j) * c i).im * estado β (produto (adjunto (x j)) (x i))) := by
      intro i j
      rw [o_estado_e_hermitiano β (hx1 j) (hx2 j) (hx1 i) (hx2 i), im_star_mul (c i) (c j)]
      ring
    have hval : ∀ i j, (star (c i) * c j
        * ((estado β (produto (adjunto (x i)) (x j)) : ℝ) : ℂ)).im
        = (star (c i) * c j).im * estado β (produto (adjunto (x i)) (x j)) :=
      fun i j => im_mul_ofReal _ _
    rw [Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => hval i j]
    have h1 : ∑ i, ∑ j, (star (c i) * c j).im * estado β (produto (adjunto (x i)) (x j))
        = ∑ i, ∑ j, -((star (c i) * c j).im
            * estado β (produto (adjunto (x i)) (x j))) := by
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => hanti j i
    have h2 : ∑ i, ∑ j, -((star (c i) * c j).im
        * estado β (produto (adjunto (x i)) (x j)))
        = -∑ i, ∑ j, (star (c i) * c j).im
            * estado β (produto (adjunto (x i)) (x j)) := by simp
    have h3 := h1.trans h2
    linarith

/-- ★★★★ A POSITIVIDADE INTEIRA, com coeficientes complexos, para `β > 1`: `ω(a* a) ≥ 0` em ℂ. -/
theorem o_estado_e_positivo_em_C {N : ℕ} {β : ℝ} (hβ : 1 < β) (x : Fin N → Mono)
    (hx1 : ∀ i, 0 < (x i).1) (hx2 : ∀ i, 0 < (x i).2) (c : Fin N → ℂ) :
    0 ≤ ∑ i, ∑ j, star (c i) * c j * ((estado β (produto (adjunto (x i)) (x j)) : ℝ) : ℂ) := by
  rw [a_forma_do_estado_e_real β x hx1 hx2 c]
  exact Complex.zero_le_real.mpr (o_estado_de_bost_connes_e_positivo hβ x hx1 hx2 c)

/-! ## O elo com o Nome -/

/-- `estado 1 (2, 2) = 1/2`: o valor do funcional diagonal em `μ₂ μ₂*` para `β = 1` [REAL]. Leitura
    [ONTO]: o meio do Nome de Cuntz. -/
theorem o_elo_com_o_nome : estado 1 (2, 2) = 1 / 2 := by
  have h : peso 1 2 = 1 / 2 := by
    rw [peso_eq_inv, Real.rpow_one]
    norm_num
  simpa [estado] using h

/-- ★★★★ Reunião, para `β > 1` e índices positivos: `estado` é semidefinido positivo nos monômios;
    `forma β y z` é `estado β (y* z)` vezes a partição; `estado β (y* y) = y.2^{-β}`;
    `particao β > 0`. -/
theorem a_positividade_de_bost_connes {N : ℕ} {β : ℝ} (hβ : 1 < β) (x : Fin N → Mono)
    (hx1 : ∀ i, 0 < (x i).1) (hx2 : ∀ i, 0 < (x i).2) (c : Fin N → ℂ) :
    (0 ≤ ∑ i, ∑ j, star (c i) * c j
        * ((estado β (produto (adjunto (x i)) (x j)) : ℝ) : ℂ))
    ∧ (∀ y z : Mono, 0 < y.1 → 0 < y.2 → 0 < z.2 →
        forma β y z = estado β (produto (adjunto y) z) * particao β)
    ∧ (∀ y : Mono, 0 < y.1 → 0 < y.2 → estado β (produto (adjunto y) y) = peso β y.2)
    ∧ 0 < particao β :=
  ⟨o_estado_e_positivo_em_C hβ x hx1 hx2 c,
    fun y z hy1 hy2 hz2 => a_forma_e_o_estado (by linarith) hy1 hy2 hz2,
    fun y hy1 hy2 => o_estado_do_alcance β hy1 hy2,
    particao_pos hβ⟩

end

end TGLExt.OPositividadeDeBostConnes
