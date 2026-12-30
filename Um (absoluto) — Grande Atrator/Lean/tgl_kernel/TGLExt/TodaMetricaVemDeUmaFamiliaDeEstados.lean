import TGLExt.AConexaoSaiDosEstados

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# Toda métrica vem de uma família de estados

`AConexaoSaiDosEstados` leva cada família de relógios a uma métrica. Aqui está a volta, sem perda e
sem equação a resolver. Leitura [INPUT/ONTO]: que os `relogiosDe g` sejam relógios de estados é
leitura; os enunciados são sobre a aplicação `relogiosDe g : ℝ⁴ → ℝ^Indice` e a forma `forma`:
`um_modo` (`d(a cos θ)² + d(a sen θ)² − da² = a² dθ²`) dá, para cada componente de `g`, três relógios de sinal `±1`.

* `Indice` (finito), `forma` (diagonal `±1`), `relogiosDe g`: definições explícitas.
* ★★★★★ `a_metrica_dos_relogios`: toda métrica suave simétrica, de qualquer assinatura, é exatamente a dessa família.
* ★★★★★ `toda_geometria_sai_de_uma_familia`: para `g` invertível, a conexão e a curvatura dos
  estados são as de Levi-Civita de `g`.
* ★★★★★ `a_geometria_da_tetrada_sai_de_uma_familia`: o mesmo com a `frameLeviCivita` do kernel, para toda tétrada suave.

## Estatuto

A família existe e é explícita, mas não é única. Qual delas é a dos estados do mundo segue [OPEN]. `AFronteira` não se
move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados

open Matrix Filter Topology ChatgptAudit
open TGLExt.ATetradaEAConexaoDeSpin TGLExt.ALeiDeCampoPelasDuasOrdens TGLExt.AConexaoSaiDosEstados

open scoped ContDiff

noncomputable section

/-! ## 1. Os relógios de uma métrica -/

/-- [DEF] O índice dos relógios: o par `(μ, ν)`, dois sinais e três relógios (`a cos θ`, `a sen θ`, `a`). -/
abbrev Indice : Type := (Fin 4 × Fin 4) × Bool × Bool × Fin 3

/-- [DEF] O sinal `±1`. -/
def sinal (b : Bool) : ℝ := if b then 1 else -1

/-- [DEF] A fase linear `θ = y^μ ± y^ν`. -/
def fase (p : Fin 4 × Fin 4) (b : Bool) (y : Coordinate4) : ℝ := y p.1 + sinal b * y p.2

/-- [DEF] A amplitude `a = (± g_{μν}/4 ± 1)/2`. -/
def amplitude (g : TensorField4) (p : Fin 4 × Fin 4) (b e : Bool) (y : Coordinate4) : ℝ :=
  (sinal b / 4 * g y p.1 p.2 + sinal e) / 2

/-- [DEF] OS RELÓGIOS DA MÉTRICA `g`. -/
def relogiosDe (g : TensorField4) (y : Coordinate4) : Indice → ℝ := fun q =>
  ![amplitude g q.1 q.2.1 q.2.2.1 y * Real.cos (fase q.1 q.2.1 y),
    amplitude g q.1 q.2.1 q.2.2.1 y * Real.sin (fase q.1 q.2.1 y), amplitude g q.1 q.2.1 q.2.2.1 y] q.2.2.2

/-- [DEF] A forma no espaço dos relógios: diagonal, com sinais constantes. -/
def forma : Matrix Indice Indice ℝ := Matrix.diagonal fun q => sinal q.2.2.1 * ![1, 1, -1] q.2.2.2

theorem forma_simetrica : formaᵀ = forma := Matrix.diagonal_transpose _

theorem sinal_quadrado (b : Bool) : sinal b * sinal b = 1 := by cases b <;> simp [sinal]

/-- A forma tem inverso: nenhum relógio é invisível. -/
theorem forma_quadrado : forma * forma = 1 := by
  unfold forma
  rw [Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  funext ⟨p, b, e, k⟩
  fin_cases k <;> cases e <;> simp [sinal]

section Suavidade

variable {U : Set Coordinate4} {g : TensorField4} (hg : SmoothMatrixOn U g)

theorem fase_suave (p : Fin 4 × Fin 4) (b : Bool) : ContDiff ℝ ∞ (fase p b) := by
  unfold fase
  exact (contDiff_apply ℝ ℝ p.1).add (contDiff_const.mul (contDiff_apply ℝ ℝ p.2))

include hg in
theorem amplitude_suave (p : Fin 4 × Fin 4) (b e : Bool) : ContDiffOn ℝ ∞ (amplitude g p b e) U := by
  unfold amplitude
  exact ((contDiffOn_const.mul (hg p.1 p.2)).add contDiffOn_const).div_const _

include hg in
theorem relogios_suaves (q : Indice) : ContDiffOn ℝ ∞ (fun y => relogiosDe g y q) U := by
  obtain ⟨p, b, e, k⟩ := q
  have ha := amplitude_suave hg p b e
  have hf := (fase_suave p b).contDiffOn (s := U)
  fin_cases k
  · exact ha.mul (Real.contDiff_cos.comp_contDiffOn hf)
  · exact ha.mul (Real.contDiff_sin.comp_contDiffOn hf)
  · exact ha

end Suavidade

theorem fase_derivada (p : Fin 4 × Fin 4) (b : Bool) (x : Coordinate4) (i : Fin 4) :
    coordinatePartial (fase p b) x i = (if p.1 = i then 1 else 0) + sinal b * (if p.2 = i then 1 else 0) := by
  have h : HasFDerivAt (fase p b) ((ContinuousLinearMap.proj p.1 : Coordinate4 →L[ℝ] ℝ) +
      sinal b • (ContinuousLinearMap.proj p.2 : Coordinate4 →L[ℝ] ℝ)) x := by
    exact (hasFDerivAt_apply p.1 x).add ((hasFDerivAt_apply p.2 x).const_mul (sinal b))
  unfold coordinatePartial
  rw [h.fderiv]
  simp [Pi.single_apply]

/-- ★★ A IDENTIDADE DE UM MODO: `d(a cos θ)² + d(a sen θ)² − da² = a² dθ²`, para toda amplitude. -/
theorem um_modo (a θ : Coordinate4 → ℝ) (x : Coordinate4) (ha : DifferentiableAt ℝ a x) (hθ : DifferentiableAt ℝ θ x)
    (i j : Fin 4) :
    coordinatePartial (fun y => a y * Real.cos (θ y)) x i * coordinatePartial (fun y => a y * Real.cos (θ y)) x j +
      coordinatePartial (fun y => a y * Real.sin (θ y)) x i * coordinatePartial (fun y => a y * Real.sin (θ y)) x j -
      coordinatePartial a x i * coordinatePartial a x j =
      a x ^ 2 * (coordinatePartial θ x i * coordinatePartial θ x j) := by
  have hc : ∀ i, coordinatePartial (fun y => a y * Real.cos (θ y)) x i =
      coordinatePartial a x i * Real.cos (θ x) - a x * (Real.sin (θ x) * coordinatePartial θ x i) := by
    intro i
    rw [coordinatePartial_mul _ _ x ha hθ.cos]
    unfold coordinatePartial
    rw [hθ.hasFDerivAt.cos.fderiv]
    simp
    ring
  have hs : ∀ i, coordinatePartial (fun y => a y * Real.sin (θ y)) x i =
      coordinatePartial a x i * Real.sin (θ x) + a x * (Real.cos (θ x) * coordinatePartial θ x i) := by
    intro i
    rw [coordinatePartial_mul _ _ x ha hθ.sin]
    unfold coordinatePartial
    rw [hθ.hasFDerivAt.sin.fderiv]
    simp
  rw [hc, hc, hs, hs]
  linear_combination (coordinatePartial a x i * coordinatePartial a x j +
    a x ^ 2 * (coordinatePartial θ x i * coordinatePartial θ x j)) * Real.sin_sq_add_cos_sq (θ x)

/-- ★★★★★ **TODA MÉTRICA VEM DE UMA FAMÍLIA GLOBAL DE ESTADOS**: para toda métrica simétrica lisa `g` no aberto (de qualquer
assinatura), a métrica lida dos relógios `relogiosDe g` é `g`, exatamente. -/
theorem a_metrica_dos_relogios (U : Set Coordinate4) (hU : IsOpen U) (g : TensorField4) (hg : SmoothMatrixOn U g)
    (hs : ∀ x ∈ U, (g x)ᵀ = g x) (x : Coordinate4) (hx : x ∈ U) : metrica forma (relogiosDe g) x = g x := by
  ext i j
  have e1 : metrica forma (relogiosDe g) x i j = ∑ q : Indice, sinal q.2.2.1 * ![1, 1, -1] q.2.2.2 *
      (tangente (relogiosDe g) x q i * tangente (relogiosDe g) x q j) := by
    unfold metrica forma
    rw [Matrix.mul_apply]
    refine Finset.sum_congr rfl fun q _ => ?_
    rw [Matrix.mul_diagonal, Matrix.transpose_apply]
    ring
  have e2 : ∀ p b e, ∑ k : Fin 3, sinal e * ![1, 1, -1] k *
      (tangente (relogiosDe g) x (p, b, e, k) i * tangente (relogiosDe g) x (p, b, e, k) j) =
      sinal e * (amplitude g p b e x ^ 2 * (coordinatePartial (fase p b) x i * coordinatePartial (fase p b) x j)) := by
    intro p b e
    have ha := ((amplitude_suave hg p b e).differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)
    have hf := (fase_suave p b).differentiable (by simp) x
    rw [← um_modo _ _ x ha hf i j, Fin.sum_univ_three]
    show sinal e * 1 * (coordinatePartial (fun y => amplitude g p b e y * Real.cos (fase p b y)) x i *
        coordinatePartial (fun y => amplitude g p b e y * Real.cos (fase p b y)) x j) +
      sinal e * 1 * (coordinatePartial (fun y => amplitude g p b e y * Real.sin (fase p b y)) x i *
        coordinatePartial (fun y => amplitude g p b e y * Real.sin (fase p b y)) x j) +
      sinal e * (-1) * (coordinatePartial (fun y => amplitude g p b e y) x i *
        coordinatePartial (fun y => amplitude g p b e y) x j) = _
    ring
  rw [e1, Fintype.sum_prod_type]
  simp only [Fintype.sum_prod_type (γ := ℝ), e2]
  have hsym : g x j i = g x i j := congrFun (congrFun (hs x hx) i) j
  have e3 : ∀ p : Fin 4 × Fin 4, ∑ b : Bool, ∑ e : Bool, sinal e * (amplitude g p b e x ^ 2 *
      (coordinatePartial (fase p b) x i * coordinatePartial (fase p b) x j)) =
      g x p.1 p.2 / 2 * ((if p.1 = i then 1 else 0) * (if p.2 = j then 1 else 0) +
        (if p.2 = i then 1 else 0) * (if p.1 = j then 1 else 0)) := by
    intro p
    simp only [Fintype.sum_bool, fase_derivada, amplitude, sinal]
    simp only [if_true, if_false, Bool.false_eq_true]
    ring
  have e4 := fun m k => e3 (m, k)
  simp only [e4, mul_add, Finset.sum_add_distrib]
  have k1 : ∑ m : Fin 4, ∑ k : Fin 4, g x m k / 2 * ((if m = i then (1:ℝ) else 0) * (if k = j then 1 else 0)) =
      g x i j / 2 := by
    simp
  have k2 : ∑ m : Fin 4, ∑ k : Fin 4, g x m k / 2 * ((if k = i then (1:ℝ) else 0) * (if m = j then 1 else 0)) =
      g x i j / 2 := by
    rw [← hsym, Finset.sum_comm]
    simp
  rw [k1, k2, add_halves]

/-! ## 2. A geometria inteira sai da família -/

/-- ★★★★★ **TODA GEOMETRIA SAI DE UMA FAMÍLIA GLOBAL DE ESTADOS**: para toda métrica simétrica lisa invertível, a regra do
relógio mais próximo nos relógios `relogiosDe g` dá a conexão de Levi-Civita de `g`, e a sua curvatura é o Riemann de `g`. -/
theorem toda_geometria_sai_de_uma_familia (U : Set Coordinate4) (hU : IsOpen U) (g G : TensorField4)
    (hg : SmoothMatrixOn U g) (hs : ∀ x ∈ U, (g x)ᵀ = g x) (hGg : ∀ x ∈ U, G x * g x = 1) (x : Coordinate4)
    (hx : x ∈ U) :
    conexaoDosEstados forma (relogiosDe g) G x = leviCivitaField g G x ∧
    ∀ i j, coordinateCurvature (conexaoDosEstados forma (relogiosDe g) G) x i j =
      coordinateCurvature (leviCivitaField g G) x i j := by
  have hm := a_metrica_dos_relogios U hU g hg hs
  have hGm : ∀ y ∈ U, G y * metrica forma (relogiosDe g) y = 1 := fun y hy => by rw [hm y hy]; exact hGg y hy
  have h : ∀ y ∈ U, conexaoDosEstados forma (relogiosDe g) G y = leviCivitaField g G y := by
    intro y hy
    rw [a_conexao_sai_dos_estados hU forma forma_simetrica (relogios_suaves hg) hGm hy]
    unfold leviCivitaField
    rw [tensorFieldJet_congr_on U hU _ _ hm y hy]
  exact ⟨h x hx, curvatura_so_ve_o_aberto U hU _ _ h x hx⟩

/-- ★★★★★ O MESMO PARA A TÉTRADA DE LORENTZ: a conexão dos estados é a `frameLeviCivita` do kernel. -/
theorem a_geometria_da_tetrada_sai_de_uma_familia (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (x : Coordinate4)
    (hx : x ∈ U) :
    conexaoDosEstados forma (relogiosDe (frameMetricField E)) (inverseFrameMetricField D) x = frameLeviCivita E D x ∧
    ∀ i j, coordinateCurvature (conexaoDosEstados forma (relogiosDe (frameMetricField E)) (inverseFrameMetricField D))
      x i j = coordinateCurvature (frameLeviCivita E D) x i j :=
  toda_geometria_sai_de_uma_familia U hU _ _ (frame_metric_smooth U E hE) (fun y _ => frame_metric_symmetric E y)
    (fun y hy => inverse_frame_metric_left E D y (hED y hy) (hDE y hy)) x hx

end

end TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados
