import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.FiniteDimensional.Basic
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas
import Mathlib.Algebra.BigOperators.Fin

/-!
# O segundo número de Betti do toro: β₂ = 1

Pedido do operador (27/12/2026, 19h41 UTC): «Consegue tipar o que falta no mathlib». A Mathlib tem
a homologia singular definida, mas não a calcula para o toro. Aqui se monta o complexo de cadeias
cúbico do toro discreto `ℤ/n × ℤ/n` (n² vértices, 2n² arestas, n² quadrados), com coeficientes em
ℚ, e se calcula.

* 2-cadeias: um coeficiente por quadrado `(i, j)` (cantos `(i,j)`, `(i+1,j)`, `(i+1,j+1)`, `(i,j+1)`).
* 1-cadeias: arestas horizontais `h(i,j)` de `(i,j)` a `(i+1,j)` e verticais `v(i,j)` de `(i,j)` a
  `(i,j+1)`.
* `∂₂(quadrado) = h(i,j) + v(i+1,j) − h(i,j+1) − v(i,j)`; `∂₁(aresta) = fim − início`.

## O que se prova

* `o_bordo_do_bordo_e_zero`: `∂₁ ∘ ∂₂ = 0` (é um complexo).
* ★★★ `os_ciclos_de_dimensao_dois`: `∂₂ c = 0 ⇔ c é constante`.
* ★★★★ `betti_dois_do_toro`: `dim ker ∂₂ = 1`. Como não há 3-células, `H₂ = ker ∂₂`, e β₂ = 1.
* ★★★ `os_dois_lacos_sao_independentes`: os dois laços (a volta horizontal e a vertical) são ciclos,
  e nenhuma combinação não nula deles é bordo: β₁ ≥ 2.

* ★★★ `a_imagem_do_bordo_um`: a imagem de ∂₁ são as 0-cadeias de soma zero (o toro é conexo).
* ★★★★ `os_numeros_de_betti_do_toro`: β₀ = 1, β₁ = 2 e β₂ = 1 exatos, pelos postos de ∂₁ e ∂₂
  (n² − 1 cada) e pelo teorema do posto; a característica de Euler é 1 − 2 + 1 = 0 = V − A + F.

## Parede

A invariância por subdivisão (que os números não dependem de n nem da triangulação) não está
tipada: é o teorema de invariância da homologia, fora da Mathlib para este caso. Aqui os números
valem para todo n ≥ 1, o que é a forma discreta dessa invariância.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ABettiDoToro

variable (n : ℕ) [NeZero n]

/-- Os vértices (e os quadrados, pelo canto inferior esquerdo) do toro discreto. -/
abbrev Vert : Type := ZMod n × ZMod n

/-- O bordo das 2-cadeias: `(coeficiente das horizontais, coeficiente das verticais)`. -/
def bordo2 : (Vert n → ℚ) →ₗ[ℚ] (Vert n → ℚ) × (Vert n → ℚ) where
  toFun c := (fun p => c p - c (p.1, p.2 - 1), fun p => c (p.1 - 1, p.2) - c p)
  map_add' c d := by
    refine Prod.ext (funext fun p => ?_) (funext fun p => ?_)
    · simp only [Prod.fst_add, Pi.add_apply]
      ring
    · simp only [Prod.snd_add, Pi.add_apply]
      ring
  map_smul' r c := by
    refine Prod.ext (funext fun p => ?_) (funext fun p => ?_)
    · simp only [Prod.smul_fst, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
      ring
    · simp only [Prod.smul_snd, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
      ring

theorem bordo2_fst (c : Vert n → ℚ) (p : Vert n) :
    (bordo2 n c).1 p = c p - c (p.1, p.2 - 1) := rfl

theorem bordo2_snd (c : Vert n → ℚ) (p : Vert n) :
    (bordo2 n c).2 p = c (p.1 - 1, p.2) - c p := rfl

/-- O bordo das 1-cadeias: fim menos início. -/
def bordo1 (e : (Vert n → ℚ) × (Vert n → ℚ)) : Vert n → ℚ :=
  fun p => e.1 (p.1 - 1, p.2) - e.1 p + e.2 (p.1, p.2 - 1) - e.2 p

/-- ★★ O BORDO DO BORDO É ZERO. -/
theorem o_bordo_do_bordo_e_zero (c : Vert n → ℚ) : bordo1 n (bordo2 n c) = 0 := by
  funext p
  simp only [bordo1, bordo2_fst, bordo2_snd, Pi.zero_apply]
  ring

/-- ★★★ OS CICLOS DE DIMENSÃO DOIS são as cadeias constantes. -/
theorem os_ciclos_de_dimensao_dois (c : Vert n → ℚ) : bordo2 n c = 0 ↔ ∀ p, c p = c 0 := by
  constructor
  · intro h
    have hh : ∀ i j : ZMod n, c (i, j) = c (i, j - 1) := fun i j => by
      have := congrFun (congrArg Prod.fst h) (i, j)
      rw [bordo2_fst] at this
      simpa [sub_eq_zero] using this
    have hv : ∀ i j : ZMod n, c (i - 1, j) = c (i, j) := fun i j => by
      have := congrFun (congrArg Prod.snd h) (i, j)
      rw [bordo2_snd] at this
      simpa [sub_eq_zero] using this
    have h2 : ∀ (i j : ZMod n) (k : ℕ), c (i, j) = c (i, j - k) := by
      intro i j k
      induction k with
      | zero => simp
      | succ k ih => rw [ih, hh i (j - k), Nat.cast_succ, sub_sub]
    have h1 : ∀ (i : ZMod n) (k : ℕ), c (i, 0) = c (i - k, 0) := by
      intro i k
      induction k with
      | zero => simp
      | succ k ih => rw [ih, ← hv (i - k) 0, Nat.cast_succ, sub_sub]
    rintro ⟨i, j⟩
    rw [h2 i j j.val, ZMod.natCast_zmod_val, sub_self, h1 i i.val, ZMod.natCast_zmod_val,
      sub_self]
    rfl
  · intro h
    refine Prod.ext (funext fun p => ?_) (funext fun p => ?_)
    · rw [bordo2_fst, h p, h (p.1, p.2 - 1), sub_self]
      rfl
    · rw [bordo2_snd, h p, h (p.1 - 1, p.2), sub_self]
      rfl

/-- A 2-cadeia fundamental: todos os quadrados com coeficiente 1. -/
def fundamental : Vert n → ℚ := fun _ => 1

theorem o_nucleo_e_a_reta_fundamental :
    LinearMap.ker (bordo2 n) = Submodule.span ℚ {fundamental n} := by
  ext c
  rw [LinearMap.mem_ker, os_ciclos_de_dimensao_dois, Submodule.mem_span_singleton]
  constructor
  · intro h
    exact ⟨c 0, funext fun p => by simp [fundamental, h p]⟩
  · rintro ⟨a, rfl⟩ p
    simp [fundamental]

/-- ★★★★ β₂ DO TORO É 1: o núcleo de `∂₂` (= `H₂`, sem 3-células) tem dimensão 1. -/
theorem betti_dois_do_toro : Module.finrank ℚ (LinearMap.ker (bordo2 n)) = 1 := by
  rw [o_nucleo_e_a_reta_fundamental, finrank_span_singleton]
  intro h
  have := congrFun h 0
  simp [fundamental] at this

/-- A volta horizontal: as arestas horizontais da linha 0. -/
def lacoA : (Vert n → ℚ) × (Vert n → ℚ) := (fun p => if p.2 = 0 then 1 else 0, 0)

/-- A volta vertical: as arestas verticais da coluna 0. -/
def lacoB : (Vert n → ℚ) × (Vert n → ℚ) := (0, fun p => if p.1 = 0 then 1 else 0)

theorem lacoA_e_ciclo : bordo1 n (lacoA n) = 0 := by
  funext p
  simp [bordo1, lacoA]

theorem lacoB_e_ciclo : bordo1 n (lacoB n) = 0 := by
  funext p
  simp [bordo1, lacoB]

/-- O fluxo pela coluna 0 (cociclo que lê a volta horizontal). -/
def fluxoA (e : (Vert n → ℚ) × (Vert n → ℚ)) : ℚ := ∑ j : ZMod n, e.1 (0, j)

/-- O fluxo pela linha 0 (cociclo que lê a volta vertical). -/
def fluxoB (e : (Vert n → ℚ) × (Vert n → ℚ)) : ℚ := ∑ i : ZMod n, e.2 (i, 0)

theorem fluxoA_do_bordo (c : Vert n → ℚ) : fluxoA n (bordo2 n c) = 0 := by
  simp only [fluxoA, bordo2_fst, Finset.sum_sub_distrib]
  rw [sub_eq_zero]
  exact (Equiv.sum_comp (Equiv.subRight (1 : ZMod n)) (fun j => c (0, j))).symm

theorem fluxoB_do_bordo (c : Vert n → ℚ) : fluxoB n (bordo2 n c) = 0 := by
  simp only [fluxoB, bordo2_snd, Finset.sum_sub_distrib]
  rw [sub_eq_zero]
  exact Equiv.sum_comp (Equiv.subRight (1 : ZMod n)) (fun i => c (i, 0))

/-- ★★★ OS DOS LAÇOS SÃO INDEPENDENTES: `x·A + y·B` só é bordo se `x = y = 0`. -/
theorem os_dois_lacos_sao_independentes (x y : ℚ) (c : Vert n → ℚ)
    (h : bordo2 n c = x • lacoA n + y • lacoB n) : x = 0 ∧ y = 0 := by
  have hA := fluxoA_do_bordo n c
  have hB := fluxoB_do_bordo n c
  rw [h] at hA hB
  simp [fluxoA, fluxoB, lacoA, lacoB] at hA hB
  exact ⟨hA, hB⟩

/-- ★★★★ O TORO TEM β₂ = 1 E DUAS VOLTAS INDEPENDENTES.
    (i) `∂₁ ∘ ∂₂ = 0`; (ii) os 2-ciclos são as constantes, e `dim H₂ = 1`;
    (iii) as duas voltas são ciclos, e nenhuma combinação não nula delas é bordo. -/
theorem o_toro_discreto :
    (∀ c, bordo1 n (bordo2 n c) = 0) ∧
    (∀ c, bordo2 n c = 0 ↔ ∀ p, c p = c 0) ∧
    Module.finrank ℚ (LinearMap.ker (bordo2 n)) = 1 ∧
    bordo1 n (lacoA n) = 0 ∧ bordo1 n (lacoB n) = 0 ∧
    (∀ (x y : ℚ) (c : Vert n → ℚ), bordo2 n c = x • lacoA n + y • lacoB n → x = 0 ∧ y = 0) :=
  ⟨o_bordo_do_bordo_e_zero n, os_ciclos_de_dimensao_dois n, betti_dois_do_toro n,
    lacoA_e_ciclo n, lacoB_e_ciclo n, os_dois_lacos_sao_independentes n⟩

/-! ## β₁ = 2 e β₀ = 1 exatos -/

/-- `∂₁` como mapa linear. -/
def bordo1L : (Vert n → ℚ) × (Vert n → ℚ) →ₗ[ℚ] (Vert n → ℚ) where
  toFun := bordo1 n
  map_add' e f := by
    funext p
    simp only [bordo1, Prod.fst_add, Prod.snd_add, Pi.add_apply]
    ring
  map_smul' r e := by
    funext p
    simp only [bordo1, Prod.smul_fst, Prod.smul_snd, Pi.smul_apply, smul_eq_mul, RingHom.id_apply]
    ring

theorem bordo1L_apply (e : (Vert n → ℚ) × (Vert n → ℚ)) : bordo1L n e = bordo1 n e := rfl

/-- A soma dos coeficientes de uma 0-cadeia. -/
def somaL : (Vert n → ℚ) →ₗ[ℚ] ℚ where
  toFun f := ∑ p, f p
  map_add' f g := by simp only [Pi.add_apply, Finset.sum_add_distrib]
  map_smul' r f := by simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.mul_sum]

/-- A 0-cadeia de um vértice. -/
def delta (p : Vert n) : Vert n → ℚ := Pi.single p 1

theorem delta_apply (p q : Vert n) : delta n p q = if q = p then 1 else 0 :=
  Pi.single_apply _ _ _

theorem bordo_da_horizontal (i j : ZMod n) :
    bordo1L n (delta n (i, j), 0) = delta n (i + 1, j) - delta n (i, j) := by
  funext p
  obtain ⟨a, b⟩ := p
  have e : a - 1 = i ↔ a = i + 1 := sub_eq_iff_eq_add
  simp [bordo1L_apply, bordo1, delta_apply, e]

theorem bordo_da_vertical (i j : ZMod n) :
    bordo1L n (0, delta n (i, j)) = delta n (i, j + 1) - delta n (i, j) := by
  funext p
  obtain ⟨a, b⟩ := p
  have e : b - 1 = j ↔ b = j + 1 := sub_eq_iff_eq_add
  simp [bordo1L_apply, bordo1, delta_apply, e]

/-- Todo vértice se liga ao vértice 0 por um caminho: `δ_p − δ_0` é bordo. -/
theorem os_vertices_se_ligam (p : Vert n) :
    delta n p - delta n 0 ∈ LinearMap.range (bordo1L n) := by
  have hh : ∀ k : ℕ, delta n ((k : ZMod n), 0) - delta n 0 ∈ LinearMap.range (bordo1L n) := by
    intro k
    induction k with
    | zero =>
      rw [show (((0 : ℕ) : ZMod n), (0 : ZMod n)) = (0 : Vert n) by simp, sub_self]
      exact zero_mem _
    | succ k ih =>
      have e : delta n (((k + 1 : ℕ) : ZMod n), 0) - delta n 0
          = (delta n ((k : ZMod n) + 1, 0) - delta n ((k : ZMod n), 0))
            + (delta n ((k : ZMod n), 0) - delta n 0) := by
        push_cast
        abel
      rw [e]
      exact add_mem (LinearMap.mem_range.mpr ⟨_, bordo_da_horizontal n _ _⟩) ih
  have hv : ∀ (i : ZMod n) (k : ℕ),
      delta n (i, (k : ZMod n)) - delta n (i, 0) ∈ LinearMap.range (bordo1L n) := by
    intro i k
    induction k with
    | zero =>
      rw [Nat.cast_zero, sub_self]
      exact zero_mem _
    | succ k ih =>
      have e : delta n (i, ((k + 1 : ℕ) : ZMod n)) - delta n (i, 0)
          = (delta n (i, (k : ZMod n) + 1) - delta n (i, (k : ZMod n)))
            + (delta n (i, (k : ZMod n)) - delta n (i, 0)) := by
        push_cast
        abel
      rw [e]
      exact add_mem (LinearMap.mem_range.mpr ⟨_, bordo_da_vertical n _ _⟩) ih
  obtain ⟨i, j⟩ := p
  have e : delta n (i, j) - delta n 0
      = (delta n (i, ((j.val : ℕ) : ZMod n)) - delta n (i, 0))
        + (delta n (((i.val : ℕ) : ZMod n), 0) - delta n 0) := by
    rw [ZMod.natCast_zmod_val, ZMod.natCast_zmod_val]
    abel
  rw [e]
  exact add_mem (hv i j.val) (hh i.val)

/-- ★★★ A IMAGEM DO BORDO UM são as 0-cadeias de soma zero. -/
theorem a_imagem_do_bordo_um : LinearMap.range (bordo1L n) = LinearMap.ker (somaL n) := by
  apply le_antisymm
  · rintro f ⟨e, rfl⟩
    rw [LinearMap.mem_ker]
    show ∑ p, bordo1 n e p = 0
    simp only [bordo1]
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have h1 : ∑ p : Vert n, e.1 (p.1 - 1, p.2) = ∑ p, e.1 p :=
      Equiv.sum_comp (Equiv.prodCongr (Equiv.subRight 1) (Equiv.refl _)) e.1
    have h2 : ∑ p : Vert n, e.2 (p.1, p.2 - 1) = ∑ p, e.2 p :=
      Equiv.sum_comp (Equiv.prodCongr (Equiv.refl _) (Equiv.subRight 1)) e.2
    rw [h1, h2]
    ring
  · intro f hf
    rw [LinearMap.mem_ker] at hf
    have hs : ∑ p, f p = 0 := hf
    have e : f = ∑ p, f p • (delta n p - delta n 0) := by
      rw [show (∑ p, f p • (delta n p - delta n 0))
          = (∑ p, f p • delta n p) - (∑ p, f p) • delta n 0 by
        simp only [smul_sub, Finset.sum_sub_distrib, Finset.sum_smul]]
      rw [hs, zero_smul, sub_zero]
      funext q
      simp [Finset.sum_apply, delta_apply]
    rw [e]
    exact Submodule.sum_mem _ fun p _ => Submodule.smul_mem _ _ (os_vertices_se_ligam n p)

theorem a_imagem_de_bordo2_e_ciclo :
    LinearMap.range (bordo2 n) ≤ LinearMap.ker (bordo1L n) := by
  rintro _ ⟨c, rfl⟩
  exact LinearMap.mem_ker.mpr (o_bordo_do_bordo_e_zero n c)

theorem finrank_das_cadeias : Module.finrank ℚ (Vert n → ℚ) = n * n := by
  rw [Module.finrank_fintype_fun_eq_card, Fintype.card_prod, ZMod.card]

/-- ★★★★ OS NÚMEROS DE BETTI DO TORO: β₀ = 1, β₁ = 2, β₂ = 1. -/
theorem os_numeros_de_betti_do_toro :
    Module.finrank ℚ ((Vert n → ℚ) ⧸ LinearMap.range (bordo1L n)) = 1 ∧
    Module.finrank ℚ (LinearMap.ker (bordo1L n) ⧸
      (LinearMap.range (bordo2 n)).comap (LinearMap.ker (bordo1L n)).subtype) = 2 ∧
    Module.finrank ℚ (LinearMap.ker (bordo2 n)) = 1 := by
  have hN : 0 < n * n := Nat.mul_pos (NeZero.pos n) (NeZero.pos n)
  have hC := finrank_das_cadeias n
  have hC1 : Module.finrank ℚ ((Vert n → ℚ) × (Vert n → ℚ)) = n * n + n * n := by
    rw [Module.finrank_prod, hC]
  have r1 := LinearMap.finrank_range_add_finrank_ker (bordo1L n)
  have r2 := LinearMap.finrank_range_add_finrank_ker (bordo2 n)
  have rS := LinearMap.finrank_range_add_finrank_ker (somaL n)
  have hS : Module.finrank ℚ (LinearMap.range (somaL n)) = 1 := by
    have htop : LinearMap.range (somaL n) = ⊤ := by
      rw [LinearMap.range_eq_top]
      intro r
      exact ⟨r • delta n 0, by simp [somaL, delta_apply]⟩
    rw [htop, finrank_top, Module.finrank_self]
  have hk2 := betti_dois_do_toro n
  have heq : Module.finrank ℚ (LinearMap.range (bordo1L n))
      = Module.finrank ℚ (LinearMap.ker (somaL n)) := by rw [a_imagem_do_bordo_um]
  have hq1 := Submodule.finrank_quotient_add_finrank
    ((LinearMap.range (bordo2 n)).comap (LinearMap.ker (bordo1L n)).subtype)
  have hcomap : Module.finrank ℚ
      ((LinearMap.range (bordo2 n)).comap (LinearMap.ker (bordo1L n)).subtype)
      = Module.finrank ℚ (LinearMap.range (bordo2 n)) :=
    (Submodule.comapSubtypeEquivOfLe (a_imagem_de_bordo2_e_ciclo n)).finrank_eq
  have hq0 := Submodule.finrank_quotient_add_finrank (LinearMap.range (bordo1L n))
  generalize n * n = N at hN hC hC1
  refine ⟨?_, ?_, hk2⟩
  · omega
  · omega

/-- ★★★ A CARACTERÍSTICA DE EULER: β₀ − β₁ + β₂ = V − A + F (= 0). -/
theorem a_caracteristica_de_euler :
    (Module.finrank ℚ ((Vert n → ℚ) ⧸ LinearMap.range (bordo1L n)) : ℤ)
      - Module.finrank ℚ (LinearMap.ker (bordo1L n) ⧸
          (LinearMap.range (bordo2 n)).comap (LinearMap.ker (bordo1L n)).subtype)
      + Module.finrank ℚ (LinearMap.ker (bordo2 n))
    = (Module.finrank ℚ (Vert n → ℚ) : ℤ) - Module.finrank ℚ ((Vert n → ℚ) × (Vert n → ℚ))
      + Module.finrank ℚ (Vert n → ℚ) := by
  obtain ⟨h0, h1, h2⟩ := os_numeros_de_betti_do_toro n
  rw [h0, h1, h2, Module.finrank_prod, finrank_das_cadeias]
  push_cast
  ring

end TGLExt.ABettiDoToro
