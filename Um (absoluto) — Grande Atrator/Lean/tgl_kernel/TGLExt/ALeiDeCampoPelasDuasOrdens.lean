import TGLExt.ATorcaoEACurvaturaPeloCociclo
import TGLExt.GeometricEinsteinReconstruction

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A lei de campo pelas duas ordens do cociclo

Com `ATorcaoEACurvaturaPeloCociclo`: se a 1ª ordem é nula, a 2ª ordem é o tensor de Riemann da
métrica; e, com a hipótese do equilíbrio nas direções de luz e a fonte simétrica e conservada,
vale a equação de Einstein com uma constante `Λ`.

* ★★★★ `a_primeira_ordem_nula_sse_levi_civita`: entre as conexões de Lorentz, a 1ª ordem é nula se e só se a conexão é a de
  Levi-Civita de `g = Eᵀ η E`.
* ★★★★★ `a_segunda_ordem_e_riemann`: com a 1ª ordem nula, a 2ª ordem é o tensor de Riemann da métrica.
* ★★★★ `toda_tetrada_tem_a_primeira_ordem_nula`: toda tétrada suave invertível tem essa conexão.
* ★★★★★ `a_lei_de_campo_pelas_duas_ordens`: 1ª ordem nula e traço da 2ª ordem em equilíbrio com a
  matéria nas direções de luz, com a fonte simétrica e conservada, dão `G + Λ g = κ T` com a
  mesma constante `Λ` em todo o aberto conexo (o enunciado é de existência de `Λ`). O equilíbrio
  nas direções de luz é hipótese do teorema (a 1ª lei modular no ponto); a passagem do cone nulo
  a Einstein é a de `TGLExt.GeometricEinsteinReconstruction`.
* ★★★ `leituraDePauli`: a leitura é habitada em `M₂(ℂ)`, e lá `det K(E v) = g(v, v)`; a direção é de luz se e só se o
  relógio é singular (`a_luz_e_o_relogio_singular`).

Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.ALeiDeCampoPelasDuasOrdens

open Matrix Filter Topology ChatgptAudit
open TGLExt.OCocicloDeConnesEmOrdens TGLExt.ATetradaEAConexaoDeSpin TGLExt.ATorcaoEACurvaturaPeloCociclo

noncomputable section

/-! ## 1. Suavidade no aberto dá derivada no ponto -/

theorem derivavel_da_tetrada (U : Set Coordinate4) (hU : IsOpen U) (E : TensorField4) (hE : SmoothMatrixOn U E)
    (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) : DifferentiableAt ℝ (fun y => E y i j) x :=
  ((hE i j).differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)

theorem derivavel_da_conexao (U : Set Coordinate4) (hU : IsOpen U) (ω : ConnectionField4)
    (hω : SmoothConnectionOn U ω) (x : Coordinate4) (hx : x ∈ U) (μ i j : Fin 4) :
    DifferentiableAt ℝ (fun y => ω y μ i j) x :=
  ((hω μ i j).differentiableOn (by simp)).differentiableAt (hU.mem_nhds hx)

theorem curvatura_so_ve_o_aberto (U : Set Coordinate4) (hU : IsOpen U) (Γ Γ' : ConnectionField4)
    (h : ∀ y ∈ U, Γ y = Γ' y) (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) :
    coordinateCurvature Γ x i j = coordinateCurvature Γ' x i j := by
  unfold coordinateCurvature connectionFirstJet
  have ej : ∀ k, tensorFieldJet (fun y => Γ y k) x = tensorFieldJet (fun y => Γ' y k) x := fun k =>
    tensorFieldJet_congr_on U hU _ _ (fun y hy => congrFun (h y hy) k) x hx
  unfold connectionCurvatureJet
  simp only [ej, h x hx]

variable {n : Type} [Fintype n] [DecidableEq n] (L : Leitura n)

/-! ## 2. Primeira ordem nula: a geometria é a de Riemann -/

open scoped Matrix.Norms.Operator

/-- [DEF] A PRIMEIRA ORDEM NULA no aberto `U`: em todo ponto e todo plano, o cociclo do paralelogramo não tem primeira
ordem. -/
def PrimeiraOrdemNula (U : Set Coordinate4) (E : TensorField4) (ω : ConnectionField4) : Prop :=
  ∀ x ∈ U, ∀ u w, HasDerivAt (fun s => gerador (cocicloDoParalelogramo L E ω x u w s)) 0 0

/-- ★★★★ PRIMEIRA ORDEM NULA ⇔ LEVI-CIVITA: entre as conexões de Lorentz, a primeira ordem do cociclo é nula exatamente
quando a conexão afim é a de Levi-Civita da métrica `g = Eᵀ η E`. -/
theorem a_primeira_ordem_nula_sse_levi_civita (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) (hL : DeLorentz U ω) :
    PrimeiraOrdemNula L U E ω ↔ ∀ x ∈ U, conexaoAfim E D ω x = frameLeviCivita E D x := by
  rw [← torcao_nula_sse_levi_civita U hU E D ω hE hED hDE hL]
  exact forall₂_congr fun x hx => forall₂_congr fun u w =>
    a_primeira_ordem_nula_sse L E ω x u w (derivavel_da_tetrada U hU E hE x hx)

/-- ★★★★★ **COM PRIMEIRA ORDEM NULA, A SEGUNDA ORDEM É O TENSOR DE RIEMANN DA MÉTRICA**: no plano `(i,j)`,
`gerador/s² → −Σ_a (E·(Riem_{ij} v))^a P_a`, com `Riem` a curvatura da conexão de Levi-Civita de `g = Eᵀ η E`. -/
theorem a_segunda_ordem_e_riemann (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hω : SmoothConnectionOn U ω)
    (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (hL : DeLorentz U ω)
    (h1 : PrimeiraOrdemNula L U E ω) (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) (v : Coordinate4) :
    Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x (Pi.single i 1) (Pi.single j 1) v s))
      (𝓝[≠] 0) (𝓝 (-(L.relogio (E x *ᵥ (coordinateCurvature (frameLeviCivita E D) x i j *ᵥ v))))) := by
  have hLC := (a_primeira_ordem_nula_sse_levi_civita L U hU E D ω hE hED hDE hL).mp h1
  have hc := a_curvatura_afim U hU E D ω hE hD hω hED hDE x hx i j
  rw [curvatura_so_ve_o_aberto U hU _ _ hLC x hx] at hc
  have h2 := (a_segunda_ordem_e_a_curvatura L E ω x (Pi.single i 1) (Pi.single j 1) v
    (derivavel_da_conexao U hU ω hω x hx)).2.2
  have e : curvatura ω x (Pi.single i 1) (Pi.single j 1) *ᵥ (E x *ᵥ v) =
      E x *ᵥ (coordinateCurvature (frameLeviCivita E D) x i j *ᵥ v) := by
    rw [hc, curvatura_base, Matrix.mulVec_mulVec, Matrix.mulVec_mulVec, Matrix.mul_assoc (D x),
      ← Matrix.mul_assoc (E x), hED x hx, Matrix.one_mul]
  rwa [e] at h2

/-- ★★★★ TODA TÉTRADA TEM ESSA CONEXÃO: a conexão de spin da tétrada é suave, de Lorentz e tem a primeira ordem nula. -/
theorem toda_tetrada_tem_a_primeira_ordem_nula (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hED : ∀ x ∈ U, E x * D x = 1)
    (hDE : ∀ x ∈ U, D x * E x = 1) :
    SmoothConnectionOn U (conexaoDeSpin E D) ∧ DeLorentz U (conexaoDeSpin E D) ∧
      PrimeiraOrdemNula L U E (conexaoDeSpin E D) := by
  obtain ⟨a, b, c, -⟩ := a_conexao_de_spin_da_tetrada U hU E D hE hD hED hDE
  exact ⟨a, b, fun x hx u w =>
    (a_primeira_ordem_nula_sse L E _ x u w (derivavel_da_tetrada U hU E hE x hx)).mpr (c x hx u w)⟩

/-! ## 3. A lei de campo pelas duas ordens -/

/-- [DEF] `Q` É A LEITURA DA SEGUNDA ORDEM: no plano `(i,j)`, a segunda ordem do cociclo da perna `v` é o relógio de
`−E(Q_{ij} v)`. -/
def SegundaOrdemLida (U : Set Coordinate4) (E : TensorField4) (ω : ConnectionField4)
    (Q : Coordinate4 → Fin 4 → Fin 4 → Tensor4) : Prop :=
  ∀ x ∈ U, ∀ i j v, Tendsto
    (fun s : ℝ => (s ^ 2)⁻¹ • gerador (cocicloDaVolta L E ω x (Pi.single i 1) (Pi.single j 1) v s))
    (𝓝[≠] 0) (𝓝 (-(L.relogio (E x *ᵥ (Q x i j *ᵥ v)))))

/-- [DEF] O traço da segunda ordem: `Ric_{bj} = Σ_a (Q_{aj})^a{}_b`. -/
def tracoDaSegundaOrdem (Q : Coordinate4 → Fin 4 → Fin 4 → Tensor4) (x : Coordinate4) : Tensor4 :=
  fun b j => ∑ a, Q x a j a b

theorem a_leitura_e_riemann (U : Set Coordinate4) (hU : IsOpen U) (E D : TensorField4)
    (ω : ConnectionField4) (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D) (hω : SmoothConnectionOn U ω)
    (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1) (hL : DeLorentz U ω)
    (h1 : PrimeiraOrdemNula L U E ω) (Q : Coordinate4 → Fin 4 → Fin 4 → Tensor4)
    (hQ : SegundaOrdemLida L U E ω Q) (x : Coordinate4) (hx : x ∈ U) (i j : Fin 4) :
    Q x i j = coordinateCurvature (frameLeviCivita E D) x i j := by
  refine Matrix.ext_of_mulVec_single fun k => ?_
  have e := L.relogio_injetivo (neg_injective (tendsto_nhds_unique (hQ x hx i j (Pi.single k 1))
    (a_segunda_ordem_e_riemann L U hU E D ω hE hD hω hED hDE hL h1 x hx i j (Pi.single k 1))))
  have e2 := congrArg (fun z => D x *ᵥ z) e
  simpa only [Matrix.mulVec_mulVec, ← Matrix.mul_assoc, hDE x hx, Matrix.one_mul] using e2

/-- ★★★★★ **A LEI DE CAMPO PELAS DUAS ORDENS DO COCICLO.** Se a primeira ordem é nula e o traço da
segunda ordem equilibra o fluxo de matéria em toda direção de luz (a primeira lei modular no
ponto, hipótese), com a fonte simétrica e conservada, então existe uma constante `Λ` com
`G + Λ g = κ T` em todo o aberto conexo. -/
theorem a_lei_de_campo_pelas_duas_ordens (U : Set Coordinate4) (hU : IsOpen U) (hconn : IsPreconnected U)
    (E D T : TensorField4) (ω : ConnectionField4) (κ : ℝ) (hE : SmoothMatrixOn U E) (hD : SmoothMatrixOn U D)
    (hω : SmoothConnectionOn U ω) (hED : ∀ x ∈ U, E x * D x = 1) (hDE : ∀ x ∈ U, D x * E x = 1)
    (hL : DeLorentz U ω) (h1 : PrimeiraOrdemNula L U E ω) (Q : Coordinate4 → Fin 4 → Fin 4 → Tensor4)
    (hQ : SegundaOrdemLida L U E ω Q) (hT : ∀ i j, DifferentiableOn ℝ (fun x => T x i j) U)
    (hsT : ∀ x ∈ U, (T x)ᵀ = T x)
    (hb : ∀ x ∈ U, ∀ v, tensorQuad (frameMetricField E x) v = 0 →
      tensorQuad (tracoDaSegundaOrdem Q x) v = κ * tensorQuad (T x) v)
    (hdT : ∀ x ∈ U, ∀ j, tensorFieldDivergence (inverseFrameMetricField D) (frameLeviCivita E D) T x j = 0) :
    ∃ Λ : ℝ, ∀ x ∈ U, frameEinsteinTensor E D x + Λ • frameMetricField E x = κ • T x := by
  refine geometric_einstein_equation_from_ricci_null_balance U hU hconn E D T κ hED hDE hE hD hT hsT ?_ hdT
  intro x hx v hv
  have hR : tracoDaSegundaOrdem Q x = coordinateRicci (frameLeviCivita E D) x := by
    funext b j
    exact Finset.sum_congr rfl fun a _ => by
      rw [a_leitura_e_riemann L U hU E D ω hE hD hω hED hDE hL h1 Q hQ x hx a j]
  have h := hb x hx v hv
  rw [hR] at h
  unfold tensorQuad at h ⊢
  rw [Matrix.sub_mulVec, dotProduct_sub, Matrix.smul_mulVec, dotProduct_smul, h, smul_eq_mul, sub_self]

/-! ## 4. A leitura de Pauli: o determinante do relógio é a métrica -/

/-- [DEF] As quatro pernas de Pauli em `M₂(ℂ)`: `1, σ₁, σ₂, σ₃`. -/
def pernasDePauli : Fin 4 → Matrix (Fin 2) (Fin 2) ℂ :=
  ![1, !![0, 1; 1, 0], !![0, -Complex.I; Complex.I, 0], !![1, 0; 0, -1]]

theorem soma_de_pauli (c : Coordinate4) : ∑ a, c a • pernasDePauli a =
    !![(c 0 + c 3 : ℂ), c 1 - c 2 * Complex.I; c 1 + c 2 * Complex.I, c 0 - c 3] := by
  rw [Fin.sum_univ_four]
  ext i j
  fin_cases i <;> fin_cases j <;> simp [pernasDePauli, sub_eq_add_neg]

/-- [DEF] A LEITURA DE PAULI, um termo de `Leitura`: a estrutura é habitada. -/
def leituraDePauli : Leitura (Fin 2) where
  P := pernasDePauli
  herm := by
    intro a
    fin_cases a <;> · unfold Matrix.IsHermitian; ext i j; fin_cases i <;> fin_cases j <;> simp [pernasDePauli]
  indep := by
    rw [Fintype.linearIndependent_iff]
    intro c h
    rw [soma_de_pauli] at h
    have h00 := congrFun (congrFun h 0) 0
    have h01 := congrFun (congrFun h 0) 1
    have h11 := congrFun (congrFun h 1) 1
    simp only [Matrix.of_apply, Matrix.cons_val', Matrix.cons_val_zero, Matrix.cons_val_one,
      Matrix.cons_val_fin_one, Matrix.zero_apply] at h00 h01 h11
    have r00 := congrArg Complex.re h00
    have r01 := congrArg Complex.re h01
    have i01 := congrArg Complex.im h01
    have r11 := congrArg Complex.re h11
    simp at r00 r01 i01 r11
    intro a
    fin_cases a
    · show c 0 = 0; linarith
    · exact r01
    · exact i01
    · show c 3 = 0; linarith

/-- ★★★ O DETERMINANTE DO RELÓGIO É A MÉTRICA: na leitura de Pauli, `det K(E v) = g_x(v,v)`. -/
theorem o_determinante_do_relogio_e_a_metrica (E : TensorField4) (x v : Coordinate4) :
    (leituraDePauli.relogio (E x *ᵥ v)).det = (tensorQuad (frameMetricField E x) v : ℂ) := by
  have h : ∀ c : Coordinate4, (leituraDePauli.relogio c).det = ((c 0) ^ 2 - (c 1) ^ 2 - (c 2) ^ 2 - (c 3) ^ 2 : ℝ) := by
    intro c
    rw [Leitura.relogio_apply]
    change (∑ a, c a • pernasDePauli a).det = _
    rw [soma_de_pauli, Matrix.det_fin_two_of]
    push_cast
    linear_combination (c 2 : ℂ) ^ 2 * Complex.I_sq
  rw [h]
  congr 1
  have q : tensorQuad (frameMetricField E x) v = tensorQuad eta4 (E x *ᵥ v) := by
    unfold tensorQuad frameMetricField
    rw [← Matrix.mulVec_mulVec, ← Matrix.mulVec_mulVec, Matrix.mulVec_transpose, dotProduct_comm v,
      ← Matrix.dotProduct_mulVec, dotProduct_comm]
  rw [q]
  unfold tensorQuad eta4
  simp only [Matrix.mulVec_diagonal, dotProduct, Fin.sum_univ_four]
  simp
  ring

/-- ★★★ LUZ ⇔ RELÓGIO SEM INVERSO: a perna é nula para a métrica se e só se o seu relógio de Pauli é singular. -/
theorem a_luz_e_o_relogio_singular (E : TensorField4) (x v : Coordinate4) :
    tensorQuad (frameMetricField E x) v = 0 ↔ ¬ IsUnit (leituraDePauli.relogio (E x *ᵥ v)) := by
  rw [Matrix.isUnit_iff_isUnit_det, o_determinante_do_relogio_e_a_metrica, isUnit_iff_ne_zero, not_not]
  exact Complex.ofReal_eq_zero.symm

end

end TGLExt.ALeiDeCampoPelasDuasOrdens
