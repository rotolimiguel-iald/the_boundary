/-
  A VARIAÇÃO DE RICCI E DO VOLUME
  ===============================
  Como `√|det g|` e a contração da variação de Ricci respondem quando a métrica varia,
  `g ↦ g + t·h`, com um coeficiente `F(x)` VARIÁVEL na frente da curvatura. Em
  `AEquacaoDeEinsteinDaTGL` o coeficiente é `F = 1/(2κ²) − (1/6)⟨Ψ, OΨ⟩ + A·betatgl·ψ(w)`.

  A primeira variação de Levi-Civita, de Ricci e do escalar está em `MetricRicciVariation` e
  `MetricEinsteinVariation`. Aqui entram, em teorema:

  * ★ `jacobi`: `(det A)′ = det A · tr(A⁻¹A′)` num ponto de um caminho com entradas deriváveis e
    `det A ≠ 0` nele.
  * ★★ `a_derivada_do_volume`: `∂_k√|g| = √|g|·Γ^a_{ka}`, para `g` lisa, simétrica e não degenerada
    em toda a carta (`Metrica`).
  * ★★★ `palatini_jato`: `g^{bj}δR_{bj} = ∇_k V^k`, com `V^k = g^{bj}C^k_{jb} − g^{bk}C^a_{ab}`, para
    QUALQUER variação `C` de uma conexão `Γ` sem torção.
  * ★★★★ `palatini_com_coeficiente`: para `F` lisa, `g` em `Metrica` e `h` lisa e simétrica,
      `√|g|·F·g^{ij}δR_{ij} = √|g|·(h^{ij} − g^{ij}tr h)∇_i∇_jF + ∂_k(fluxo^k)`.
    O coeficiente variável não sai de graça: sobra a Hessiana de `F`, e nada mais.

  [KNOWN]: identidade de Palatini, fórmula de Jacobi e a forma com `F` variável, que é a das teorias
  escalar-tensoriais (Brans e Dicke, 1961). Aqui as três são teorema para a curvatura do kernel.
  Sem sorry, sem hipótese nomeada nova. `AFronteira` não é tocada.
-/
import TGLExt.MetricEinsteinVariation
import TGLExt.GeometricEinsteinReconstruction
import Mathlib.LinearAlgebra.Matrix.Charpoly.Coeff
import Mathlib.Analysis.Calculus.Deriv.Abs
import Mathlib.Analysis.Calculus.Deriv.Polynomial
import Mathlib.Analysis.SpecialFunctions.Sqrt

set_option autoImplicit false

namespace TGLExt.AVariacaoDeRicciEDoVolume

open Matrix Set
open scoped ContDiff
open ChatgptAudit ChatgptAudit.CurvedConnection ChatgptAudit.MetricVariation

/-! ## 1. As identidades nos jatos (álgebra pura, em qualquer dimensão) -/

section Jatos

variable {ι : Type*} [Fintype ι]

/-- Troca de índices numa soma quádrupla. -/
theorem troca4 (f : ι → ι → ι → ι → ℝ) (σ : ι × ι × ι × ι ≃ ι × ι × ι × ι) (g : ι → ι → ι → ι → ℝ)
    (h : ∀ x, f x.1 x.2.1 x.2.2.1 x.2.2.2 = g (σ x).1 (σ x).2.1 (σ x).2.2.1 (σ x).2.2.2) :
    ∑ a, ∑ b, ∑ c, ∑ d, f a b c d = ∑ a, ∑ b, ∑ c, ∑ d, g a b c d := by
  have e : ∀ f : ι → ι → ι → ι → ℝ, ∑ a, ∑ b, ∑ c, ∑ d, f a b c d
      = ∑ x : ι × ι × ι × ι, f x.1 x.2.1 x.2.2.1 x.2.2.2 := fun f => by
    simp only [Fintype.sum_prod_type]
  rw [e, e]
  exact Fintype.sum_equiv σ _ _ h

/-- Troca de índices numa soma tripla. -/
theorem troca3 (f : ι → ι → ι → ℝ) (σ : ι × ι × ι ≃ ι × ι × ι) (g : ι → ι → ι → ℝ)
    (h : ∀ x, f x.1 x.2.1 x.2.2 = g (σ x).1 (σ x).2.1 (σ x).2.2) :
    ∑ a, ∑ b, ∑ c, f a b c = ∑ a, ∑ b, ∑ c, g a b c := by
  have e : ∀ f : ι → ι → ι → ℝ, ∑ a, ∑ b, ∑ c, f a b c
      = ∑ x : ι × ι × ι, f x.1 x.2.1 x.2.2 := fun f => by
    simp only [Fintype.sum_prod_type]
  rw [e, e]
  exact Fintype.sum_equiv σ _ _ h

/-- ★★★ A IDENTIDADE DE PALATINI NOS JATOS: a contração da variação de Ricci é a divergência do
    vetor `V^k = g^{bj}C^k_{jb} − g^{bk}C^a_{ab}`, para qualquer variação `C` de uma conexão `Γ`
    sem torção. -/
theorem palatini_jato (G : Matrix ι ι ℝ) (Γ C : ι → Matrix ι ι ℝ) (dC : ι → ι → Matrix ι ι ℝ)
    (ht : ∀ i l j, Γ i l j = Γ j l i) :
    ∑ b, ∑ j, G b j * ∑ a, (dC a j - dC j a + Γ a * C j + C a * Γ j - Γ j * C a - C j * Γ a) a b
      = ∑ k, (∑ b, ∑ j, ((-(Γ k) * G - G * (Γ k)ᵀ) b j * C j k b + G b j * dC k j k b)
          - ∑ b, ((-(Γ k) * G - G * (Γ k)ᵀ) b k * ∑ a, C a a b + G b k * ∑ a, dC k a a b))
        + ∑ k, (∑ a, Γ k a a) * (∑ b, ∑ j, G b j * C j k b - ∑ b, G b k * ∑ a, C a a b) := by
  have t1 : ∑ b, ∑ j, ∑ a, G b j * dC a j a b = ∑ k, ∑ b, ∑ j, G b j * dC k j k b :=
    troca3 _ ⟨fun x => (x.2.2, x.1, x.2.1), fun x => (x.2.1, x.2.2, x.1), fun _ => rfl, fun _ => rfl⟩
      _ fun _ => rfl
  have t2 : ∑ b, ∑ j, ∑ a, G b j * dC j a a b = ∑ k, ∑ b, ∑ a, G b k * dC k a a b :=
    troca3 _ ⟨fun x => (x.2.1, x.1, x.2.2), fun x => (x.2.1, x.1, x.2.2), fun _ => rfl, fun _ => rfl⟩
      _ fun _ => rfl
  have t3 : ∑ b, ∑ j, ∑ a, ∑ m, G b j * (Γ a a m * C j m b)
      = ∑ k, ∑ b, ∑ j, ∑ a, Γ k a a * (G b j * C j k b) :=
    troca4 _ ⟨fun x => (x.2.2.2, x.1, x.2.1, x.2.2.1), fun x => (x.2.1, x.2.2.1, x.2.2.2, x.1),
      fun _ => rfl, fun _ => rfl⟩ _ fun x => by
        change G x.1 x.2.1 * (Γ x.2.2.1 x.2.2.1 x.2.2.2 * _)
          = Γ x.2.2.2 x.2.2.1 x.2.2.1 * (G x.1 x.2.1 * C x.2.1 x.2.2.2 x.1)
        rw [ht x.2.2.1]; ring
  have t4 : ∑ b, ∑ j, ∑ a, ∑ m, G b j * (C a a m * Γ j m b)
      = ∑ k, ∑ b, ∑ a, ∑ m, Γ k b m * G m k * C a a b :=
    troca4 _ ⟨fun x => (x.2.1, x.2.2.2, x.2.2.1, x.1), fun x => (x.2.2.2, x.1, x.2.2.1, x.2.1),
      fun _ => rfl, fun _ => rfl⟩ _ fun x => by
        change G x.1 x.2.1 * (C x.2.2.1 x.2.2.1 x.2.2.2 * Γ x.2.1 x.2.2.2 x.1)
          = Γ x.2.1 x.2.2.2 x.1 * G x.1 x.2.1 * C x.2.2.1 x.2.2.1 x.2.2.2
        ring
  have t5 : ∑ b, ∑ j, ∑ a, ∑ m, G b j * (Γ j a m * C a m b)
      = ∑ k, ∑ b, ∑ j, ∑ m, G b m * Γ k j m * C j k b :=
    troca4 _ ⟨fun x => (x.2.2.2, x.1, x.2.2.1, x.2.1), fun x => (x.2.1, x.2.2.2, x.2.2.1, x.1),
      fun _ => rfl, fun _ => rfl⟩ _ fun x => by
        change G x.1 x.2.1 * (Γ x.2.1 x.2.2.1 x.2.2.2 * _)
          = G x.1 x.2.1 * Γ x.2.2.2 x.2.2.1 x.2.1 * C x.2.2.1 x.2.2.2 x.1
        rw [ht x.2.1, mul_assoc]
  have t6 : ∑ b, ∑ j, ∑ a, ∑ m, G b j * (C j a m * Γ a m b)
      = ∑ k, ∑ b, ∑ j, ∑ m, Γ k b m * G m j * C j k b :=
    troca4 _ ⟨fun x => (x.2.2.1, x.2.2.2, x.2.1, x.1), fun x => (x.2.2.2, x.2.2.1, x.1, x.2.1),
      fun _ => rfl, fun _ => rfl⟩ _ fun x => by
        change G x.1 x.2.1 * (C x.2.1 x.2.2.1 x.2.2.2 * Γ x.2.2.1 x.2.2.2 x.1)
          = Γ x.2.2.1 x.2.2.2 x.1 * G x.1 x.2.1 * C x.2.1 x.2.2.1 x.2.2.2
        ring
  have t7 : ∑ k, ∑ b, ∑ a, ∑ m, G b m * Γ k k m * C a a b
      = ∑ k, ∑ b, ∑ c, ∑ a, Γ k a a * (G b k * C c c b) :=
    troca4 _ ⟨fun x => (x.2.2.2, x.2.1, x.2.2.1, x.1), fun x => (x.2.2.2, x.2.1, x.2.2.1, x.1),
      fun _ => rfl, fun _ => rfl⟩ _ fun x => by
        change G x.2.1 x.2.2.2 * Γ x.1 x.1 x.2.2.2 * C x.2.2.1 x.2.2.1 x.2.1
          = Γ x.2.2.2 x.1 x.1 * (G x.2.1 x.2.2.2 * C x.2.2.1 x.2.2.1 x.2.1)
        rw [ht x.1, mul_comm (G _ _), mul_assoc]
  simp only [neg_mul, Matrix.sub_apply, Matrix.add_apply, Matrix.neg_apply, Matrix.mul_apply,
    Matrix.transpose_apply, Finset.mul_sum,
    Finset.sum_mul, mul_add, mul_sub, sub_mul, Finset.sum_add_distrib,
    Finset.sum_sub_distrib, Finset.sum_neg_distrib] at t1 t2 t3 t4 t5 t6 t7 ⊢
  linarith

/-- ★★ A divergência de `H^{kj}∂_jF`: a derivada covariante de `H` e a Hessiana covariante de `F`. -/
theorem divergencia_do_gradiente (H : Matrix ι ι ℝ) (Γ X : ι → Matrix ι ι ℝ) (dF : ι → ℝ)
    (ddF : ι → ι → ℝ) (ht : ∀ i l j, Γ i l j = Γ j l i) :
    ∑ k, (∑ j, ((-(Γ k) * H - H * (Γ k)ᵀ + X k) k j * dF j + H k j * ddF k j)
        + (∑ a, Γ k a a) * ∑ j, H k j * dF j)
      = ∑ k, ∑ j, X k k j * dF j + ∑ k, ∑ j, H k j * (ddF k j - ∑ m, Γ k m j * dF m) := by
  have t1 : ∑ k, ∑ j, ∑ m, Γ k k m * H m j * dF j = ∑ k, ∑ j, ∑ a, Γ k a a * (H k j * dF j) :=
    troca3 _ ⟨fun x => (x.2.2, x.2.1, x.1), fun x => (x.2.2, x.2.1, x.1), fun _ => rfl, fun _ => rfl⟩
      _ fun x => by
        change Γ x.1 x.1 x.2.2 * H x.2.2 x.2.1 * dF x.2.1 = Γ x.2.2 x.1 x.1 * (H x.2.2 x.2.1 * dF x.2.1)
        rw [ht x.1, mul_assoc]
  have t2 : ∑ k, ∑ j, ∑ m, H k m * Γ k j m * dF j = ∑ k, ∑ j, ∑ m, H k j * (Γ k m j * dF m) :=
    troca3 _ ⟨fun x => (x.1, x.2.2, x.2.1), fun x => (x.1, x.2.2, x.2.1), fun _ => rfl, fun _ => rfl⟩
      _ fun x => mul_assoc _ _ _
  simp only [neg_mul, Matrix.sub_apply, Matrix.add_apply, Matrix.neg_apply, Matrix.mul_apply,
    Matrix.transpose_apply, Finset.mul_sum, Finset.sum_mul, mul_sub, sub_mul, add_mul,
    Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_neg_distrib] at t1 t2 ⊢
  linarith

/-- ★★ O vetor de Palatini lido na métrica: com `C` = variação de Levi-Civita e `D_i = ∇_i h`,
    `V^k = ∇_j h^{jk} − g^{kl}∂_l tr h`. -/
theorem o_vetor_de_palatini (G : Matrix ι ι ℝ) (D : ι → Matrix ι ι ℝ) (hG : Gᵀ = G)
    (hD : ∀ i, (D i)ᵀ = D i) (C : ι → Matrix ι ι ℝ)
    (hC : ∀ i a b, C i a b = ∑ l, G a l * ((D i l b + D b i l - D l b i) / 2)) (k : ι) :
    ∑ b, ∑ j, G b j * C j k b - ∑ b, G b k * ∑ a, C a a b
      = ∑ j, (G * D j * G - trace (G * D j) • G) k j := by
  have hs : ∀ a b, G a b = G b a := fun a b => congrFun (congrFun hG b) a
  have ds : ∀ i a b, D i a b = D i b a := fun i a b => congrFun (congrFun (hD i) b) a
  -- `∑_a C^a_{ab} = ½ g^{al}D_b h_{al}`
  have h1 : ∀ b, ∑ a, C a a b = 1 / 2 * ∑ a, ∑ l, G a l * D b l a := by
    intro b
    have e : ∑ a, ∑ l, G a l * D a l b = ∑ a, ∑ l, G a l * D l b a := by
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun l _ => by
        rw [hs l a, ds l a b]
    simp only [hC]
    have : ∀ a l, G a l * ((D a l b + D b a l - D l b a) / 2)
        = 1 / 2 * (G a l * D a l b) - 1 / 2 * (G a l * D l b a) + 1 / 2 * (G a l * D b l a) :=
      fun a l => by rw [ds b a l]; ring
    simp only [this, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
    linarith
  have h2 : ∑ b, ∑ j, G b j * C j k b
      = ∑ j, ∑ b, ∑ l, G k l * D j l b * G b j - 1 / 2 * ∑ l, G k l * ∑ a, ∑ m, G a m * D l m a := by
    have a1 : ∑ b, ∑ j, ∑ l, G b j * (G k l * D j l b) = ∑ j, ∑ b, ∑ l, G k l * D j l b * G b j :=
      troca3 _ ⟨fun x => (x.2.1, x.1, x.2.2), fun x => (x.2.1, x.1, x.2.2), fun _ => rfl,
        fun _ => rfl⟩ _ fun x => mul_comm _ _
    have a2 : ∑ b, ∑ j, ∑ l, G b j * (G k l * D b j l) = ∑ j, ∑ b, ∑ l, G k l * D j l b * G b j :=
      troca3 _ (Equiv.refl _) _ fun x => by
        change G x.1 x.2.1 * (G k x.2.2 * D x.1 x.2.1 x.2.2)
          = G k x.2.2 * D x.1 x.2.2 x.2.1 * G x.2.1 x.1
        rw [hs x.2.1, ds x.1 x.2.1]; ring
    have a3 : ∑ b, ∑ j, ∑ l, G b j * (G k l * D l b j) = ∑ l, ∑ a, ∑ m, G k l * (G a m * D l m a) :=
      troca3 _ ⟨fun x => (x.2.2, x.1, x.2.1), fun x => (x.2.1, x.2.2, x.1), fun _ => rfl,
        fun _ => rfl⟩ _ fun x => by
        change G x.1 x.2.1 * (G k x.2.2 * D x.2.2 x.1 x.2.1)
          = G k x.2.2 * (G x.1 x.2.1 * D x.2.2 x.2.1 x.1)
        rw [ds x.2.2 x.1]; ring
    have : ∀ b j l, G b j * (G k l * ((D j l b + D b j l - D l b j) / 2))
        = 1 / 2 * (G b j * (G k l * D j l b)) + 1 / 2 * (G b j * (G k l * D b j l))
          - 1 / 2 * (G b j * (G k l * D l b j)) := fun b j l => by ring
    simp only [hC, Finset.mul_sum, this, Finset.sum_add_distrib,
      Finset.sum_sub_distrib]
    simp only [← Finset.mul_sum] at a1 a2 a3 ⊢
    linarith
  have h3 : ∑ b, G b k * ∑ a, C a a b = 1 / 2 * ∑ l, G k l * ∑ a, ∑ m, G a m * D l m a := by
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun b _ => by rw [h1, hs b k]; ring
  rw [h2, h3]
  simp only [Matrix.sub_apply, Matrix.smul_apply, Matrix.mul_apply, Matrix.trace, Matrix.diag,
    smul_eq_mul, Finset.sum_sub_distrib, Finset.sum_mul, Finset.mul_sum]
  have h4 : ∀ l a m, G k l * (G a m * D l m a) = G a m * D l m a * G k l := fun _ _ _ => mul_comm _ _
  simp only [h4]
  simp only [← Finset.mul_sum]
  ring

/-! ## 2. O determinante -/

variable [DecidableEq ι]

/-- A derivada do determinante ao longo de uma reta. -/
theorem det_em_linha (A B : Matrix ι ι ℝ) (hA : A.det ≠ 0) :
    HasDerivAt (fun t : ℝ => (A + t • B).det) (A.det * trace (A⁻¹ * B)) 0 := by
  have hu : IsUnit A.det := isUnit_iff_ne_zero.mpr hA
  have e : (fun t : ℝ => (A + t • B).det)
      = fun t => A.det * (1 + trace (A⁻¹ * B) * t + (((det (1 + (Polynomial.X : Polynomial ℝ)
        • (A⁻¹ * B).map Polynomial.C)).divX.divX.eval t) * t ^ 2)) := by
    funext t
    rw [← Matrix.det_one_add_smul, ← det_mul, mul_add, mul_one, mul_smul_comm, ← mul_assoc,
      mul_nonsing_inv _ hu, one_mul]
  rw [e]
  have h1 : HasDerivAt (fun t : ℝ => 1 + trace (A⁻¹ * B) * t) (trace (A⁻¹ * B)) 0 := by
    simpa using (HasDerivAt.const_mul (trace (A⁻¹ * B)) (hasDerivAt_id (0 : ℝ))).const_add 1
  have h2 := (Polynomial.hasDerivAt (det (1 + (Polynomial.X : Polynomial ℝ)
        • (A⁻¹ * B).map Polynomial.C)).divX.divX (0 : ℝ)).mul (hasDerivAt_pow 2 (0 : ℝ))
  have h3 := (h1.add h2).const_mul A.det
  refine h3.congr_deriv ?_
  simp

/-- ★ JACOBI AO LONGO DE UM CAMINHO: `(det A)′ = det A · tr(A⁻¹A′)`. -/
theorem jacobi {A : ℝ → Matrix ι ι ℝ} {A' : Matrix ι ι ℝ} {t : ℝ}
    (h : ∀ i j, HasDerivAt (fun s => A s i j) (A' i j) t) (hA : (A t).det ≠ 0) :
    HasDerivAt (fun s => (A s).det) ((A t).det * trace ((A t)⁻¹ * A')) t := by
  -- o determinante como função das entradas
  let D : (ι → ι → ℝ) → ℝ := fun M => det (Matrix.of M)
  have hD : Differentiable ℝ D := by
    have : D = fun M => ∑ σ : Equiv.Perm ι, ((Equiv.Perm.sign σ : ℤ) : ℝ) * ∏ i, M (σ i) i :=
      funext fun M => det_apply' _
    rw [this]
    fun_prop
  have hpath : ∀ (P : ℝ → ι → ι → ℝ) (P' : ι → ι → ℝ) (s : ℝ),
      (∀ i j, HasDerivAt (fun r => P r i j) (P' i j) s) →
      HasDerivAt (fun r => D (P r)) (fderiv ℝ D (P s) P') s := fun P P' s hP =>
    (hD (P s)).hasFDerivAt.comp_hasDerivAt s
      (hasDerivAt_pi.mpr fun i => hasDerivAt_pi.mpr fun j => hP i j)
  have h1 := hpath (fun s i j => A s i j) (fun i j => A' i j) t h
  have h2 := hpath (fun s i j => (A t + s • A') i j) (fun i j => A' i j) 0 fun i j => by
    have : HasDerivAt (fun r : ℝ => A t i j + r * A' i j) (A' i j) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (A' i j)).const_add (A t i j)
    exact this
  have h3 := h2.unique (det_em_linha (A t) A' hA)
  have h4 : (fun i j => (A t + (0 : ℝ) • A') i j) = fun i j => A t i j := by
    funext i j; simp
  rw [h4] at h3
  rw [h3] at h1
  exact h1

end Jatos

/-! ## 3. O volume -/

/-- `√|det g|`. -/
noncomputable def raiz (g : TensorField4) (x : Coordinate4) : ℝ := √|(g x).det|

/-- A métrica inversa. -/
noncomputable def inversa (g : TensorField4) : TensorField4 := fun y => (g y)⁻¹

/-- A conexão de Levi-Civita da métrica. -/
noncomputable def lc (g : TensorField4) : ConnectionField4 := leviCivitaField g (inversa g)

theorem det_liso {A : TensorField4} (hA : SmoothMatrixOn univ A) :
    ContDiffOn ℝ ∞ (fun x => (A x).det) univ := by
  simp_rw [Matrix.det_apply']
  unfold SmoothMatrixOn at hA
  fun_prop

theorem adj_lisa {A : TensorField4} (hA : SmoothMatrixOn univ A) :
    SmoothMatrixOn univ (fun x => (A x).adjugate) := by
  intro i j
  simp_rw [Matrix.adjugate_apply]
  refine det_liso (A := fun x => (A x).updateRow j (Pi.single i 1)) fun a b => ?_
  by_cases he : a = j
  · simp only [Matrix.updateRow_apply, he, if_true]
    exact contDiffOn_const
  · simp only [Matrix.updateRow_apply, he, if_false]
    exact hA a b

/-- Métrica lisa, simétrica e não degenerada em todo o domínio (uma carta inteira). -/
structure Metrica (g : TensorField4) : Prop where
  lisa : SmoothMatrixOn univ g
  sim : ∀ x, (g x)ᵀ = g x
  reg : ∀ x, (g x).det ≠ 0

namespace Metrica
variable {g : TensorField4}

theorem un (hg : Metrica g) (x : Coordinate4) : IsUnit (g x) :=
  (isUnit_iff_isUnit_det _).mpr (isUnit_iff_ne_zero.mpr (hg.reg x))

theorem esq (hg : Metrica g) (x : Coordinate4) : (g x)⁻¹ * g x = 1 :=
  nonsing_inv_mul _ (isUnit_iff_ne_zero.mpr (hg.reg x))

theorem dir (hg : Metrica g) (x : Coordinate4) : g x * (g x)⁻¹ = 1 :=
  mul_nonsing_inv _ (isUnit_iff_ne_zero.mpr (hg.reg x))

theorem inv_sim (hg : Metrica g) (x : Coordinate4) : ((g x)⁻¹)ᵀ = (g x)⁻¹ :=
  inverse_symmetric_of_symmetric _ _ (hg.sim x) (hg.esq x)

theorem inv_lisa (hg : Metrica g) : SmoothMatrixOn univ (inversa g) := by
  have hd := (det_liso hg.lisa).inv fun x _ => hg.reg x
  have ha := adj_lisa hg.lisa
  intro i j
  simpa only [inversa, Matrix.inv_def, Ring.inverse_eq_inv', Matrix.smul_apply, smul_eq_mul] using
    hd.mul (ha i j)

theorem lc_lisa (hg : Metrica g) : SmoothConnectionOn univ (lc g) :=
  levi_civita_field_smooth univ isOpen_univ g (inversa g) hg.lisa hg.inv_lisa

theorem lc_torcao (hg : Metrica g) (x : Coordinate4) (i l j : Fin 4) :
    lc g x i l j = lc g x j l i :=
  levi_civita_field_torsion_free univ isOpen_univ g (inversa g) (fun x _ => hg.sim x) x (mem_univ x) i j l

theorem lc_compativel (hg : Metrica g) : MetricCompatibleOn univ g (lc g) :=
  levi_civita_field_metric_compatible univ isOpen_univ g (inversa g) (fun x _ => hg.sim x)
    (fun x _ => hg.esq x) fun x _ => hg.dir x

/-- `∂_k g = Γ_kᵀ g + g Γ_k`. -/
theorem jato (hg : Metrica g) (x : Coordinate4) (k : Fin 4) :
    tensorFieldJet g x k = (lc g x k)ᵀ * g x + g x * lc g x k :=
  metric_compatibility_formula univ g (lc g) hg.lc_compativel x (mem_univ x) k

/-- `∂_k g⁻¹ = −Γ_k g⁻¹ − g⁻¹Γ_kᵀ`. -/
theorem jato_inv (hg : Metrica g) (x : Coordinate4) (k : Fin 4) :
    tensorFieldJet (inversa g) x k = -lc g x k * inversa g x - inversa g x * (lc g x k)ᵀ :=
  inverse_metric_derivative univ isOpen_univ g (inversa g) (lc g) hg.lisa hg.inv_lisa hg.lc_compativel
    (fun x _ => hg.esq x) (fun x _ => hg.dir x) x (mem_univ x) k

end Metrica

/-- A derivada parcial como derivada ao longo da reta coordenada. -/
theorem parcial {f : Coordinate4 → ℝ} {x : Coordinate4} (hf : DifferentiableAt ℝ f x) (k : Fin 4) :
    HasDerivAt (fun s : ℝ => f (x + s • Pi.single k 1)) (coordinatePartial f x k) 0 := by
  have h1 : HasDerivAt (fun s : ℝ => x + s • (Pi.single k 1 : Coordinate4)) (Pi.single k 1) 0 := by
    simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (Pi.single k 1 : Coordinate4)).const_add x
  have h2 : HasFDerivAt f (fderiv ℝ f x) (x + (0 : ℝ) • (Pi.single k 1 : Coordinate4)) := by
    simpa using hf.hasFDerivAt
  exact h2.comp_hasDerivAt 0 h1

/-- E a volta: a derivada na reta é a derivada parcial. -/
theorem parcial_eq {f : Coordinate4 → ℝ} {x : Coordinate4} (hf : DifferentiableAt ℝ f x) {k : Fin 4}
    {c : ℝ} (h : HasDerivAt (fun s : ℝ => f (x + s • Pi.single k 1)) c 0) :
    coordinatePartial f x k = c := (parcial hf k).unique h

/-- `(√|d|)′ = ½√|d|·(d′/d)`. -/
theorem raiz_do_modulo {d : ℝ → ℝ} {T t : ℝ} (h : HasDerivAt d (d t * T) t) (h0 : d t ≠ 0) :
    HasDerivAt (fun s => √|d s|) (1 / 2 * √|d t| * T) t := by
  have h1 : HasDerivAt (fun s => √|d s|) ((SignType.sign (d t) : ℝ) * (d t * T) / (2 * √|d t|)) t :=
    ((hasDerivAt_abs h0).comp t h).sqrt (abs_ne_zero.mpr h0)
  refine h1.congr_deriv ?_
  have hp : 0 < √|d t| := Real.sqrt_pos.mpr (abs_pos.mpr h0)
  have hs : ((SignType.sign (d t) : ℝ)) * d t = √|d t| * √|d t| := by
    rw [Real.mul_self_sqrt (abs_nonneg _), sign_mul_self]
  field_simp
  linear_combination T * hs

theorem Metrica.raiz_lisa {g : TensorField4} (hg : Metrica g) : ContDiff ℝ ∞ (raiz g) := by
  rw [contDiff_iff_contDiffAt]
  intro x
  have h1 : ContDiffAt ℝ ∞ (fun y => (g y).det) x :=
    (det_liso hg.lisa).contDiffAt Filter.univ_mem
  have h2 : ContDiffAt ℝ ∞ (fun y => |(g y).det|) x :=
    ContDiffAt.comp (g := fun y : ℝ => |y|) x (contDiffAt_abs (hg.reg x)) h1
  exact h2.sqrt (abs_ne_zero.mpr (hg.reg x))

theorem Metrica.raiz_pos {g : TensorField4} (hg : Metrica g) (x : Coordinate4) : 0 < raiz g x :=
  Real.sqrt_pos.mpr (abs_pos.mpr (hg.reg x))

/-- Campos lisos: as entradas são diferenciáveis. -/
theorem dif {A : TensorField4} (hA : SmoothMatrixOn univ A) (x : Coordinate4) (a b : Fin 4) :
    DifferentiableAt ℝ (fun y => A y a b) x :=
  smooth_matrix_differentiableAt univ isOpen_univ A hA x (mem_univ x) a b

/-- ★★ A DERIVADA DO VOLUME: `∂_k√|g| = √|g|·Γ^a_{ka}`. -/
theorem a_derivada_do_volume {g : TensorField4} (hg : Metrica g) (x : Coordinate4) (k : Fin 4) :
    coordinatePartial (raiz g) x k = raiz g x * ∑ a, lc g x k a a := by
  have hx : x + (0 : ℝ) • (Pi.single k 1 : Coordinate4) = x := by simp
  refine parcial_eq (hg.raiz_lisa.differentiable (by simp) x) ?_
  have h1 := jacobi (A := fun s : ℝ => g (x + s • Pi.single k 1)) (A' := tensorFieldJet g x k) (t := 0)
    (fun i j => parcial (dif hg.lisa x i j) k) (by rw [hx]; exact hg.reg x)
  have h2 := raiz_do_modulo h1 (by rw [hx]; exact hg.reg x)
  refine h2.congr_deriv ?_
  have ht : trace ((g x)⁻¹ * tensorFieldJet g x k) = 2 * trace (lc g x k) := by
    rw [hg.jato, mul_add, trace_add, ← mul_assoc, ← mul_assoc, hg.esq, one_mul, trace_mul_comm,
      ← mul_assoc, hg.dir, one_mul, trace_transpose]
    ring
  rw [hx, ht]
  simp only [raiz, trace, diag]
  ring

/-- ★★ A VARIAÇÃO DO VOLUME: `δ√|g| = ½√|g|·tr(g⁻¹h)`. -/
theorem a_variacao_do_volume {g : TensorField4} (hg : Metrica g) (h : TensorField4)
    (x : Coordinate4) :
    HasDerivAt (fun t => raiz (metricPerturbation g h t) x)
      (1 / 2 * raiz g x * trace ((g x)⁻¹ * h x)) 0 := by
  have h1 := raiz_do_modulo (d := fun t : ℝ => (g x + t • h x).det) (t := 0)
    (T := trace ((g x)⁻¹ * h x))
    (by simpa using det_em_linha (g x) (h x) (hg.reg x)) (by simpa using hg.reg x)
  simpa [raiz, metricPerturbation] using h1

/-! ## 4. O vetor de Palatini e a Hessiana -/

/-- A variação da conexão. -/
noncomputable def dlc (g h : TensorField4) : ConnectionField4 := metricConnectionVariation g h

/-- `∇_k h`. -/
noncomputable def cov (g h : TensorField4) (x : Coordinate4) (k : Fin 4) : Tensor4 :=
  covariantTensorJet (h x) (tensorFieldJet h x) (lc g x) k

/-- `V^k = g^{bj}δΓ^k_{jb} − g^{bk}δΓ^a_{ab}`. -/
noncomputable def vetor (g h : TensorField4) (x : Coordinate4) (k : Fin 4) : ℝ :=
  ∑ b, ∑ j, inversa g x b j * dlc g h x j k b - ∑ b, inversa g x b k * ∑ a, dlc g h x a a b

/-- `h^{ij} − g^{ij} tr h`. -/
noncomputable def reverso (g h : TensorField4) (x : Coordinate4) : Tensor4 :=
  inversa g x * h x * inversa g x - trace (inversa g x * h x) • inversa g x

/-- A Hessiana covariante `∇_k∇_jF = ∂_k∂_jF − Γ^m_{kj}∂_mF`. -/
noncomputable def hess (g : TensorField4) (F : Coordinate4 → ℝ) (x : Coordinate4) : Tensor4 :=
  fun k j => coordinatePartial (fun y => coordinatePartial F y j) x k
    - ∑ m, lc g x k m j * coordinatePartial F x m

/-- O fluxo que a integração por partes joga na borda. -/
noncomputable def fluxo (g h : TensorField4) (F : Coordinate4 → ℝ) (x : Coordinate4) (k : Fin 4) : ℝ :=
  raiz g x * (F x * vetor g h x k - ∑ j, reverso g h x k j * coordinatePartial F x j)

/-- A variação da conexão em derivadas covariantes: `δΓ^a_{ib} = ½g^{al}(∇_ih_{lb} + ∇_bh_{il} − ∇_lh_{bi})`. -/
theorem a_variacao_da_conexao {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hs : ∀ x, (h x)ᵀ = h x) (x : Coordinate4) (i a b : Fin 4) :
    dlc g h x i a b
      = ∑ l, inversa g x a l * ((cov g h x i l b + cov g h x b i l - cov g h x l b i) / 2) := by
  have hh : ∀ a b, h x a b = h x b a := fun a b => congrFun (congrFun (hs x) b) a
  have e : dlc g h x i = inversa g x * (lowerChristoffelJet (tensorFieldJet h x) i - h x * lc g x i) := by
    unfold dlc
    rw [metric_connection_variation_formula]
    change -(g x)⁻¹ * h x * lc g x i + _ = (g x)⁻¹ * _
    noncomm_ring
  rw [e, Matrix.mul_apply]
  refine Finset.sum_congr rfl fun l _ => ?_
  congr 1
  simp only [cov, covariantTensorJet, lowerChristoffelJet, Matrix.sub_apply, Matrix.mul_apply,
    Matrix.transpose_apply]
  have e1 : ∑ m, h x l m * lc g x i m b = ∑ m, lc g x b m i * h x m l :=
    Finset.sum_congr rfl fun m _ => by rw [hg.lc_torcao x i m b, hh l m, mul_comm]
  have e2 : ∑ m, lc g x i m l * h x m b = ∑ m, h x b m * lc g x l m i :=
    Finset.sum_congr rfl fun m _ => by rw [hg.lc_torcao x i m l, hh m b, mul_comm]
  have e3 : ∑ m, h x i m * lc g x b m l = ∑ m, lc g x l m b * h x m i :=
    Finset.sum_congr rfl fun m _ => by rw [hg.lc_torcao x b m l, hh i m, mul_comm]
  have e4 : tensorFieldJet h x l i b = tensorFieldJet h x l b i :=
    congrFun (congrFun (tensorFieldJet_symmetric_on univ isOpen_univ h (fun x _ => hs x) x
      (mem_univ x) l) b) i
  rw [e1, e2, e3, e4]
  ring

theorem cov_sim {g h : TensorField4} (hs : ∀ x, (h x)ᵀ = h x) (x : Coordinate4) (k : Fin 4) :
    (cov g h x k)ᵀ = cov g h x k := by
  have h1 := tensorFieldJet_symmetric_on univ isOpen_univ h (fun x _ => hs x) x (mem_univ x) k
  simp only [cov, covariantTensorJet, transpose_sub, transpose_mul, transpose_transpose, h1, hs x]
  abel

/-- ★★ O vetor de Palatini lido em `h`. -/
theorem o_vetor {g : TensorField4} (hg : Metrica g) {h : TensorField4} (hs : ∀ x, (h x)ᵀ = h x)
    (x : Coordinate4) (k : Fin 4) :
    vetor g h x k = ∑ j, (inversa g x * cov g h x j * inversa g x
      - trace (inversa g x * cov g h x j) • inversa g x) k j :=
  o_vetor_de_palatini (inversa g x) (cov g h x) (hg.inv_sim x) (fun i => cov_sim hs x i) (dlc g h x)
    (fun i a b => a_variacao_da_conexao hg hs x i a b) k

/-! ## 5. As derivadas dos campos -/

theorem dlc_lisa {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) : SmoothConnectionOn univ (dlc g h) := by
  intro i
  have h1 : SmoothMatrixOn univ (fun x => lowerChristoffelJet (tensorFieldJet g x) i) :=
    MetricRicci.lower_metric_jet_smooth univ isOpen_univ g hg.lisa i
  have h2 : SmoothMatrixOn univ (fun x => lowerChristoffelJet (tensorFieldJet h x) i) :=
    MetricRicci.lower_metric_jet_smooth univ isOpen_univ h hh i
  have h3 : SmoothMatrixOn univ (fun x => -(inversa g x * h x * inversa g x)) := fun a b =>
    (SmoothMatrixOn.mul univ _ _ (SmoothMatrixOn.mul univ _ _ hg.inv_lisa hh) hg.inv_lisa a b).neg
  exact SmoothMatrixOn.add univ _ _ (SmoothMatrixOn.mul univ _ _ h3 h1)
    (SmoothMatrixOn.mul univ _ _ hg.inv_lisa h2)

theorem traco_liso {A : TensorField4} (hA : SmoothMatrixOn univ A) :
    ContDiffOn ℝ ∞ (fun x => trace (A x)) univ :=
  ContDiffOn.sum fun i _ => hA i i

theorem reverso_liso {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) : SmoothMatrixOn univ (reverso g h) := fun a b =>
  (SmoothMatrixOn.mul univ _ _ (SmoothMatrixOn.mul univ _ _ hg.inv_lisa hh) hg.inv_lisa a b).sub
    ((traco_liso (SmoothMatrixOn.mul univ _ _ hg.inv_lisa hh)).mul (hg.inv_lisa a b))

/-- `∂_k(h^{ij} − g^{ij}tr h)`: a parte da conexão e a derivada covariante. -/
theorem a_derivada_do_reverso {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) (x : Coordinate4) (k : Fin 4) :
    tensorFieldJet (reverso g h) x k
      = -(lc g x k) * reverso g h x - reverso g h x * (lc g x k)ᵀ
        + (inversa g x * cov g h x k * inversa g x - trace (inversa g x * cov g h x k) • inversa g x) := by
  have hGh := SmoothMatrixOn.mul univ _ _ hg.inv_lisa hh
  have hGhG := SmoothMatrixOn.mul univ _ _ hGh hg.inv_lisa
  have dh : tensorFieldJet h x k = cov g h x k + (lc g x k)ᵀ * h x + h x * lc g x k := by
    simp only [cov, covariantTensorJet]; abel
  have e1 : tensorFieldJet (fun y => inversa g y * h y) x k
      = tensorFieldJet (inversa g) x k * h x + inversa g x * tensorFieldJet h x k := by
    rw [tensorFieldJet_mul _ _ x (dif hg.inv_lisa x) (dif hh x)]
  have e2 : tensorFieldJet (fun y => inversa g y * h y * inversa g y) x k
      = tensorFieldJet (fun y => inversa g y * h y) x k * inversa g x
        + inversa g x * h x * tensorFieldJet (inversa g) x k := by
    rw [tensorFieldJet_mul _ _ x (dif hGh x) (dif hg.inv_lisa x)]
  have e3 : coordinatePartial (fun y => trace (inversa g y * h y)) x k = trace (inversa g x * cov g h x k) := by
    rw [coordinatePartial_trace _ x (dif hGh x), e1, hg.jato_inv, dh]
    simp only [sub_mul, mul_add, neg_mul, trace_add, trace_sub, trace_neg]
    have a1 : trace (inversa g x * (h x * lc g x k)) = trace (lc g x k * inversa g x * h x) := by
      rw [← mul_assoc, trace_mul_comm, mul_assoc]
    rw [a1, mul_assoc (inversa g x)]
    ring
  have e4 : tensorFieldJet (reverso g h) x k
      = tensorFieldJet (fun y => inversa g y * h y * inversa g y) x k
        - (trace (inversa g x * cov g h x k) • inversa g x
          + trace (inversa g x * h x) • tensorFieldJet (inversa g) x k) := by
    ext a b
    have h1 := parcial (dif hGhG x a b) k
    have dt : DifferentiableAt ℝ (fun y => trace (inversa g y * h y)) x :=
      ((traco_liso hGh).differentiableOn (by simp)).differentiableAt Filter.univ_mem
    have h2 := (parcial dt k).mul (parcial (dif hg.inv_lisa x a b) k)
    have h3 := parcial_eq (dif (reverso_liso hg hh) x a b) (h1.sub h2)
    change coordinatePartial _ x k = _
    rw [h3, e3]
    simp [tensorFieldJet]
  rw [e4, e2, e1, hg.jato_inv, dh]
  simp only [reverso, mul_sub, sub_mul, mul_add, add_mul, neg_mul, mul_neg, smul_mul_assoc,
    mul_smul_comm, smul_sub, smul_neg, mul_assoc]
  abel

theorem vetor_liso {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) (k : Fin 4) : ContDiffOn ℝ ∞ (fun x => vetor g h x k) univ :=
  (ContDiffOn.sum fun b _ => ContDiffOn.sum fun j _ =>
    (hg.inv_lisa b j).mul (dlc_lisa hg hh j k b)).sub
    (ContDiffOn.sum fun b _ => (hg.inv_lisa b k).mul
      (ContDiffOn.sum fun a _ => dlc_lisa hg hh a a b))

theorem parcial_lisa {F : Coordinate4 → ℝ} (hF : ContDiff ℝ ∞ F) (j : Fin 4) :
    ContDiff ℝ ∞ (fun x => coordinatePartial F x j) :=
  (hF.fderiv_right (by simp)).clm_apply contDiff_const

theorem fluxo_liso {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) {F : Coordinate4 → ℝ} (hF : ContDiff ℝ ∞ F) (k : Fin 4) :
    ContDiff ℝ ∞ (fun x => fluxo g h F x k) := by
  refine hg.raiz_lisa.mul ((hF.mul (contDiffOn_univ.mp (vetor_liso hg hh k))).sub
    (ContDiff.sum fun j _ => ?_))
  exact (contDiffOn_univ.mp (reverso_liso hg hh k j)).mul (parcial_lisa hF j)

/-- ★★★★ PALATINI COM COEFICIENTE VARIÁVEL: para qualquer `F` lisa,
    `∂_k fluxo^k = √|g|·(F·g^{ij}δR_{ij} − (h^{kj} − g^{kj}tr h)∇_k∇_jF)`. -/
theorem palatini_com_coeficiente {g : TensorField4} (hg : Metrica g) {h : TensorField4}
    (hh : SmoothMatrixOn univ h) (hs : ∀ x, (h x)ᵀ = h x) {F : Coordinate4 → ℝ}
    (hF : ContDiff ℝ ∞ F) (x : Coordinate4) :
    ∑ k, coordinatePartial (fun y => fluxo g h F y k) x k
      = raiz g x * (F x * ∑ b, ∑ j, inversa g x b j * ricciVariation (lc g) (dlc g h) x b j
          - ∑ k, ∑ j, reverso g h x k j * hess g F x k j) := by
  have hC := dlc_lisa hg hh
  -- a derivada do vetor
  have hV : ∀ k, coordinatePartial (fun y => vetor g h y k) x k
      = ∑ b, ∑ j, ((-(lc g x k) * inversa g x - inversa g x * (lc g x k)ᵀ) b j * dlc g h x j k b
            + inversa g x b j * connectionFirstJet (dlc g h) x k j k b)
        - ∑ b, ((-(lc g x k) * inversa g x - inversa g x * (lc g x k)ᵀ) b k * ∑ a, dlc g h x a a b
            + inversa g x b k * ∑ a, connectionFirstJet (dlc g h) x k a a b) := by
    intro k
    refine parcial_eq ((vetor_liso hg hh k).differentiableOn (by simp) |>.differentiableAt
      Filter.univ_mem) ?_
    have hG : ∀ a b, HasDerivAt (fun s : ℝ => inversa g (x + s • Pi.single k 1) a b)
        ((-(lc g x k) * inversa g x - inversa g x * (lc g x k)ᵀ) a b) 0 := fun a b => by
      rw [← hg.jato_inv]; exact parcial (dif hg.inv_lisa x a b) k
    have hD : ∀ j a b, HasDerivAt (fun s : ℝ => dlc g h (x + s • Pi.single k 1) j a b)
        (connectionFirstJet (dlc g h) x k j a b) 0 := fun j a b => parcial (dif (hC j) x a b) k
    have h1 := (HasDerivAt.fun_sum (u := Finset.univ) fun b _ =>
      HasDerivAt.fun_sum (u := Finset.univ) fun j _ => (hG b j).mul (hD j k b)).sub
      (HasDerivAt.fun_sum (u := Finset.univ) fun b _ => (hG b k).mul
        (HasDerivAt.fun_sum (u := Finset.univ) fun a _ => hD a a b))
    simp only [zero_smul, add_zero] at h1
    exact h1
  have hP := palatini_jato (inversa g x) (lc g x) (dlc g h x)
    (connectionFirstJet (dlc g h) x) (fun i l j => hg.lc_torcao x i l j)
  simp only [← hV] at hP
  -- a derivada do fluxo
  have hf : ∀ k, coordinatePartial (fun y => fluxo g h F y k) x k
      = raiz g x * (∑ a, lc g x k a a)
          * (F x * vetor g h x k - ∑ j, reverso g h x k j * coordinatePartial F x j)
        + raiz g x * (coordinatePartial F x k * vetor g h x k
            + F x * coordinatePartial (fun y => vetor g h y k) x k
            - ∑ j, (tensorFieldJet (reverso g h) x k k j * coordinatePartial F x j
                + reverso g h x k j * coordinatePartial (fun y => coordinatePartial F y j) x k)) := by
    intro k
    refine parcial_eq ((fluxo_liso hg hh hF k).differentiable (by simp) x) ?_
    have h0 := parcial (hg.raiz_lisa.differentiable (by simp) x) k
    have h1 := parcial (hF.differentiable (by simp) x) k
    have h2 := parcial ((vetor_liso hg hh k).differentiableOn (by simp) |>.differentiableAt
      Filter.univ_mem : DifferentiableAt ℝ (fun y => vetor g h y k) x) k
    have h3 := HasDerivAt.fun_sum (u := Finset.univ) fun j _ =>
      (parcial (dif (reverso_liso hg hh) x k j) k).mul
        (parcial ((parcial_lisa hF j).differentiable (by simp) x) k)
    have h4 := h0.mul ((h1.mul h2).sub h3)
    rw [a_derivada_do_volume hg] at h4
    simp only [Pi.sub_apply, Pi.mul_apply, zero_smul, add_zero] at h4
    exact h4
  have hR : ∑ b, ∑ j, inversa g x b j * ricciVariation (lc g) (dlc g h) x b j
      = ∑ k, coordinatePartial (fun y => vetor g h y k) x k
        + ∑ k, (∑ a, lc g x k a a) * vetor g h x k := hP
  have hD := divergencia_do_gradiente (reverso g h x) (lc g x)
    (fun k => inversa g x * cov g h x k * inversa g x - trace (inversa g x * cov g h x k) • inversa g x)
    (coordinatePartial F x) (fun k j => coordinatePartial (fun y => coordinatePartial F y j) x k)
    (fun i l j => hg.lc_torcao x i l j)
  simp only [← a_derivada_do_reverso hg hh] at hD
  -- `X_k^{kj}∂_jF = V^k∂_kF`, por simetria
  have hX : ∑ k, ∑ j, (inversa g x * cov g h x k * inversa g x
        - trace (inversa g x * cov g h x k) • inversa g x) k j * coordinatePartial F x j
      = ∑ k, coordinatePartial F x k * vetor g h x k := by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [o_vetor hg hs, Finset.mul_sum]
    refine Finset.sum_congr rfl fun k _ => ?_
    have hsim : (inversa g x * cov g h x k * inversa g x - trace (inversa g x * cov g h x k) • inversa g x)ᵀ
        = inversa g x * cov g h x k * inversa g x - trace (inversa g x * cov g h x k) • inversa g x := by
      have hi : (inversa g x)ᵀ = inversa g x := hg.inv_sim x
      simp only [transpose_sub, transpose_mul, transpose_smul, hi, cov_sim hs x k, mul_assoc]
    rw [mul_comm]
    congr 1
    exact congrFun (congrFun hsim j) k
  rw [hX] at hD
  have hH : ∑ k, ∑ j, reverso g h x k j * hess g F x k j
      = ∑ k, ∑ j, reverso g h x k j * (coordinatePartial (fun y => coordinatePartial F y j) x k
          - ∑ m, lc g x k m j * coordinatePartial F x m) := rfl
  rw [hH, hR]
  have hk : ∀ k, coordinatePartial (fun y => fluxo g h F y k) x k
      = raiz g x * (F x * (coordinatePartial (fun y => vetor g h y k) x k
            + (∑ a, lc g x k a a) * vetor g h x k) + coordinatePartial F x k * vetor g h x k
          - (∑ j, (tensorFieldJet (reverso g h) x k k j * coordinatePartial F x j
              + reverso g h x k j * coordinatePartial (fun y => coordinatePartial F y j) x k)
            + (∑ a, lc g x k a a) * ∑ j, reverso g h x k j * coordinatePartial F x j)) := fun k => by
    rw [hf]; ring
  rw [Finset.sum_congr rfl fun k _ => hk k, ← Finset.mul_sum, Finset.sum_sub_distrib,
    Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_add_distrib, hD]
  ring

end TGLExt.AVariacaoDeRicciEDoVolume
