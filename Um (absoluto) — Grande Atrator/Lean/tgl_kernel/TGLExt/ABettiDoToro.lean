import Mathlib.Data.ZMod.Basic
import Mathlib.LinearAlgebra.FiniteDimensional.Basic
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

## Parede

β₁ = 2 exatamente (a cota superior) e β₀ = 1 pedem o posto de ∂₁ e de ∂₂ (n² − 1 cada), que não se
calcula aqui. A invariância por subdivisão (que o número não depende de n nem da triangulação)
também não: é o teorema de invariância da homologia, fora da Mathlib para este caso.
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

end TGLExt.ABettiDoToro
