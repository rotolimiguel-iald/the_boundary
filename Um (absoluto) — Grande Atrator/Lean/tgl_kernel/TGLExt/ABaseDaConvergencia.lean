import Mathlib.Analysis.ODE.Gronwall
import TGLExt.ACosturaDaEquacaoMestra

/-!
# A base da convergência sem esconderijo

Sobre `OAtratorSemEsconderijo` (`lind`, `NoComutante`), em matrizes de índice finito.

* `normaHS X = ∑ p q, |X p q|²`, o quadrado da norma de Hilbert–Schmidt:
  `normaHS X = tr(X · Xᴴ) = tr(Xᴴ · X)`, `normaHS X = 0 ↔ X = 0` e `|X p q|² ≤ normaHS X`.
* `comutadorL H`: o mapa linear `X ↦ H * X − X * H`.
* `SemEsconderijo H L`: toda matriz que comuta com `H`, com os saltos e com os adjuntos dos
  saltos é múltipla de `1`.
* `Solucao H L σ`: `σ' = lind H L σ` em `[0, ∞)`, entrada a entrada.
* ★ `a_imagem_linear_deriva`: se `σ` tem derivada `D` em `s`, entrada a entrada, então `A ∘ σ`
  tem derivada `A D`, para todo mapa linear `A` das matrizes nas matrizes.
* ★ `a_norma_acompanha_as_entradas`, `o_traco_acompanha_as_entradas`: `normaHS` e o traço são
  contínuos para a convergência entrada a entrada.
* ★★ `as_solucoes_acompanham_os_inicios`: se os valores iniciais de uma família de soluções de
  `σ' = G σ` em `[0, ∞)` tendem ao valor inicial de uma solução `z`, então em cada tempo `s ≥ 0`
  a família tende a `z s`: `dist (x s) (z s) ≤ dist (x 0) (z 0) · e^{‖G‖ s}`
  [KNOWN: Grönwall 1919].

Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ABaseDaConvergencia

open Matrix Filter Topology
open TGLExt.OAtratorSemEsconderijo

/-! ## 1. A norma de Hilbert–Schmidt e o comutador -/

section Norma

variable {ι : Type*} [Fintype ι]

/-- O quadrado da norma de Hilbert–Schmidt: `∑ p q, |X p q|²`. -/
noncomputable def normaHS (X : Matrix ι ι ℂ) : ℝ := ∑ p, ∑ q, Complex.normSq (X p q)

theorem normaHS_nonneg (X : Matrix ι ι ℂ) : 0 ≤ normaHS X :=
  Finset.sum_nonneg fun _ _ => Finset.sum_nonneg fun _ _ => Complex.normSq_nonneg _

/-- Cada entrada é dominada pela norma: `|X p q|² ≤ normaHS X`. -/
theorem a_entrada_e_menor_que_a_norma (X : Matrix ι ι ℂ) (p q : ι) :
    Complex.normSq (X p q) ≤ normaHS X := by
  have h1 : Complex.normSq (X p q) ≤ ∑ q', Complex.normSq (X p q') :=
    Finset.single_le_sum (f := fun q' => Complex.normSq (X p q'))
      (fun q' _ => Complex.normSq_nonneg _) (Finset.mem_univ q)
  have h2 : (∑ q', Complex.normSq (X p q')) ≤ normaHS X :=
    Finset.single_le_sum (f := fun p' => ∑ q', Complex.normSq (X p' q'))
      (fun p' _ => Finset.sum_nonneg fun q' _ => Complex.normSq_nonneg _) (Finset.mem_univ p)
  exact h1.trans h2

/-- `normaHS X = 0` exatamente quando `X = 0`. -/
theorem normaHS_eq_zero (X : Matrix ι ι ℂ) : normaHS X = 0 ↔ X = 0 := by
  constructor
  · intro h
    ext p q
    have h1 := a_entrada_e_menor_que_a_norma X p q
    rw [h] at h1
    exact Complex.normSq_eq_zero.mp (le_antisymm h1 (Complex.normSq_nonneg _))
  · rintro rfl
    simp [normaHS]

/-- `normaHS X = tr(X · Xᴴ)`. -/
theorem normaHS_eq_traco (X : Matrix ι ι ℂ) : ((normaHS X : ℝ) : ℂ) = trace (X * Xᴴ) := by
  simp only [normaHS, Matrix.trace, Matrix.diag_apply, Matrix.mul_apply,
    Matrix.conjTranspose_apply, Complex.ofReal_sum]
  refine Finset.sum_congr rfl fun p _ => Finset.sum_congr rfl fun q _ => ?_
  exact (Complex.mul_conj (X p q)).symm

/-- `normaHS X = tr(Xᴴ · X)`. -/
theorem normaHS_eq_traco_adjunto (X : Matrix ι ι ℂ) :
    ((normaHS X : ℝ) : ℂ) = trace (Xᴴ * X) := by
  rw [normaHS_eq_traco, Matrix.trace_mul_comm]

/-- O comutador com `H` como mapa linear: `X ↦ H * X − X * H`. -/
noncomputable def comutadorL (H : Matrix ι ι ℂ) : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun X := H * X - X * H
  map_add' X Y := by
    simp only [Matrix.mul_add, Matrix.add_mul]
    abel
  map_smul' c X := by
    simp only [Matrix.mul_smul, Matrix.smul_mul, RingHom.id_apply, smul_sub]

theorem comutadorL_apply (H X : Matrix ι ι ℂ) : comutadorL H X = H * X - X * H := rfl

/-- `normaHS` é contínua para a convergência entrada a entrada. -/
theorem a_norma_acompanha_as_entradas {α : Type*} (l : Filter α) (x : α → Matrix ι ι ℂ)
    (Z : Matrix ι ι ℂ) (h : ∀ p q, Tendsto (fun a => x a p q) l (𝓝 (Z p q))) :
    Tendsto (fun a => normaHS (x a)) l (𝓝 (normaHS Z)) := by
  unfold normaHS
  refine tendsto_finsetSum _ fun p _ => tendsto_finsetSum _ fun q _ => ?_
  exact (Complex.continuous_normSq.tendsto (Z p q)).comp (h p q)

/-- O traço é contínuo para a convergência entrada a entrada. -/
theorem o_traco_acompanha_as_entradas {α : Type*} (l : Filter α) (x : α → Matrix ι ι ℂ)
    (Z : Matrix ι ι ℂ) (h : ∀ p q, Tendsto (fun a => x a p q) l (𝓝 (Z p q))) :
    Tendsto (fun a => trace (x a)) l (𝓝 (trace Z)) := by
  unfold Matrix.trace
  exact tendsto_finsetSum _ fun p _ => h p p

end Norma

/-! ## 2. As pontes de análise -/

section Analise

variable {ι : Type*} [Fintype ι]

/-- Um mapa linear das matrizes nas matrizes, visto como linear contínuo sobre `ℝ` em
    `ι → ι → ℂ` (norma do máximo das entradas). -/
noncomputable def continuoDe (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ) :
    (ι → ι → ℂ) →L[ℝ] (ι → ι → ℂ) :=
  (LinearMap.toContinuousLinearMap (G : (ι → ι → ℂ) →ₗ[ℂ] (ι → ι → ℂ))).restrictScalars ℝ

theorem continuoDe_apply (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ) (X : ι → ι → ℂ) :
    continuoDe G X = G X := rfl

/-- A derivada de uma função com valores em `ι → ι → ℂ` é a derivada entrada a entrada. -/
theorem a_derivada_e_entrada_a_entrada (x : ℝ → ι → ι → ℂ) (D : ι → ι → ℂ) (s : ℝ) :
    HasDerivAt x D s ↔ ∀ p q, HasDerivAt (fun r => x r p q) (D p q) s := by
  constructor
  · intro h p q
    exact hasDerivAt_pi.mp (hasDerivAt_pi.mp h p) q
  · intro h
    exact hasDerivAt_pi.mpr fun p => hasDerivAt_pi.mpr fun q => h p q

/-- A convergência em `ι → ι → ℂ` é a convergência entrada a entrada. -/
theorem o_limite_e_entrada_a_entrada {α : Type*} (l : Filter α) (x : α → ι → ι → ℂ)
    (Z : ι → ι → ℂ) :
    Tendsto x l (𝓝 Z) ↔ ∀ p q, Tendsto (fun a => x a p q) l (𝓝 (Z p q)) := by
  constructor
  · intro h p q
    exact tendsto_pi_nhds.mp (tendsto_pi_nhds.mp h p) q
  · intro h
    exact tendsto_pi_nhds.mpr fun p => tendsto_pi_nhds.mpr fun q => h p q

/-- ★ A IMAGEM LINEAR DERIVA: se `x` tem derivada `D` em `s`, entrada a entrada, então
    `r ↦ A (x r)` tem derivada `A D` em `s`, entrada a entrada. -/
theorem a_imagem_linear_deriva (A : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ)
    (x : ℝ → Matrix ι ι ℂ) (D : Matrix ι ι ℂ) (s : ℝ)
    (hx : ∀ p q, HasDerivAt (fun r => x r p q) (D p q) s) (p q : ι) :
    HasDerivAt (fun r => A (x r) p q) (A D p q) s := by
  have h := ((continuoDe A).hasFDerivAt (x := x s)).comp_hasDerivAt s
    ((a_derivada_e_entrada_a_entrada x D s).mpr hx)
  exact (a_derivada_e_entrada_a_entrada (fun r => continuoDe A (x r)) (continuoDe A D) s).mp
    h p q

/-- A distância entre duas soluções de `x' = A x` é controlada pela distância inicial. -/
private theorem distancia_no_espaco_normado {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] (A : E →L[ℝ] E) (x y : ℝ → E)
    (hx : ∀ s, 0 ≤ s → HasDerivAt x (A (x s)) s)
    (hy : ∀ s, 0 ≤ s → HasDerivAt y (A (y s)) s) (t : ℝ) (ht : 0 ≤ t) :
    dist (x t) (y t) ≤ dist (x 0) (y 0) * Real.exp (‖A‖₊ * t) := by
  have h := dist_le_of_trajectories_ODE (v := fun _ z => A z) (K := ‖A‖₊) (a := 0) (b := t)
    (δ := dist (x 0) (y 0)) (fun _ => A.lipschitz)
    (fun s hs => (hx s hs.1).continuousAt.continuousWithinAt)
    (fun s hs => (hx s hs.1).hasDerivWithinAt)
    (fun s hs => (hy s hs.1).continuousAt.continuousWithinAt)
    (fun s hs => (hy s hs.1).hasDerivWithinAt) le_rfl t ⟨ht, le_rfl⟩
  rwa [sub_zero] at h

/-- Num espaço normado: se os valores iniciais tendem ao de `z`, os valores em `s` tendem a
    `z s`. -/
private theorem acompanham_no_espaco_normado {E : Type*} [NormedAddCommGroup E]
    [NormedSpace ℝ E] {α : Type*} (l : Filter α) (A : E →L[ℝ] E) (x : α → ℝ → E) (z : ℝ → E)
    (hx : ∀ a s, 0 ≤ s → HasDerivAt (x a) (A (x a s)) s)
    (hz : ∀ s, 0 ≤ s → HasDerivAt z (A (z s)) s)
    (h0 : Tendsto (fun a => x a 0) l (𝓝 (z 0))) (s : ℝ) (hs : 0 ≤ s) :
    Tendsto (fun a => x a s) l (𝓝 (z s)) := by
  have hd0 : Tendsto (fun a => dist (x a 0) (z 0)) l (𝓝 0) :=
    tendsto_iff_dist_tendsto_zero.mp h0
  have hb : ∀ a, dist (x a s) (z s) ≤ dist (x a 0) (z 0) * Real.exp (‖A‖₊ * s) := fun a =>
    distancia_no_espaco_normado A (x a) z (hx a) hz s hs
  have hlim : Tendsto (fun a => dist (x a 0) (z 0) * Real.exp (‖A‖₊ * s)) l (𝓝 0) := by
    have h := hd0.mul_const (Real.exp (‖A‖₊ * s))
    rwa [zero_mul] at h
  exact tendsto_iff_dist_tendsto_zero.mpr (squeeze_zero (fun _ => dist_nonneg) hb hlim)

/-- ★★ AS SOLUÇÕES ACOMPANHAM OS INÍCIOS: se os valores iniciais de uma família de soluções
    de `σ' = G σ` em `[0, ∞)` tendem, entrada a entrada, ao valor inicial da solução `z`,
    então em cada tempo `s ≥ 0` a família tende a `z s`, entrada a entrada. -/
theorem as_solucoes_acompanham_os_inicios {α : Type*} (l : Filter α)
    (G : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ) (x : α → ℝ → Matrix ι ι ℂ) (z : ℝ → Matrix ι ι ℂ)
    (hx : ∀ a s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => x a r p q) (G (x a s) p q) s)
    (hz : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => z r p q) (G (z s) p q) s)
    (h0 : ∀ p q, Tendsto (fun a => x a 0 p q) l (𝓝 (z 0 p q)))
    (s : ℝ) (hs : 0 ≤ s) (p q : ι) :
    Tendsto (fun a => x a s p q) l (𝓝 (z s p q)) :=
  (o_limite_e_entrada_a_entrada l (fun a => x a s) (z s)).mp
    (acompanham_no_espaco_normado l (continuoDe G) x z
      (fun a r hr =>
        (a_derivada_e_entrada_a_entrada (x a) (continuoDe G (x a r)) r).mpr (hx a r hr))
      (fun r hr => (a_derivada_e_entrada_a_entrada z (continuoDe G (z r)) r).mpr (hz r hr))
      ((o_limite_e_entrada_a_entrada l (fun a => x a 0) (z 0)).mpr h0) s hs) p q

end Analise

/-! ## 3. Sem esconderijo e solução -/

section Lindblad

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}

/-- Sem esconderijo: o comutante de `H`, dos saltos e dos adjuntos dos saltos é `ℂ · 1`. -/
def SemEsconderijo (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) : Prop :=
  ∀ X : Matrix ι ι ℂ, NoComutante H L X → ∃ c : ℂ, X = c • (1 : Matrix ι ι ℂ)

/-- `σ` resolve a equação mestra `σ' = lind H L σ` em `[0, ∞)`, entrada a entrada. -/
def Solucao (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) (σ : ℝ → Matrix ι ι ℂ) : Prop :=
  ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => σ r p q) (lind H L (σ s) p q) s

end Lindblad

end TGLExt.ABaseDaConvergencia
