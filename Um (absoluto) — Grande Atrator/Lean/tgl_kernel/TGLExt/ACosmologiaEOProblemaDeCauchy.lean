import TGLExt.OClausiusLocalEALeiNoPonto

/-!
# A cosmologia e o problema de Cauchy: FLRW plano em teorema, de Sitter como solução global curva,
# e a existência (e unicidade) da métrica para toda densidade dada no tempo cósmico

Pedido (29/12/2026): «evolua e avance tudo que for possível»; parede (3) da v421 (PR 29,
`OClausiusLocalEALeiNoPonto`): «existência para fonte dada (Cauchy) [OPEN]»; até aqui a única
solução global no kernel era o vácuo plano (`o_vacuo_plano_e_solucao_global`).

## O que se prova (no registro gravitacional do kernel, com a conexão de Levi-Civita do kernel)

1. ★★★ `ricci_FLRW`, `einstein_FLRW`: para a métrica de FLRW plana `g = diag(1, −e^{2h}, −e^{2h}, −e^{2h})`
   (assinatura `(+,−,−,−)` do kernel, `h = log a` suave), o Ricci e o Einstein do kernel
   (`coordinateRicci`, `geometricEinsteinTensor`, a partir de `leviCivitaField`) SÃO
   `Ric = diag(−3(h'' + h'²), A(h'' + 3h'²), …)` e `G = diag(3h'², −A(2h'' + 3h'²), …)`, `A = e^{2h}`.
2. ★★★ `registroFLRW`: o registro gravitacional (probabilidades + respostas) com essa métrica e a
   fonte de fluido perfeito `T = diag(ρ, Ap, Ap, Ap)`; `a_lei_no_registro`: a lei de campo do kernel
   `G + a·g = c·T` vale num ponto ⇔ as duas equações de Friedmann
   `3h'² + a = cρ`, `−(2h'' + 3h'²) − a = cp` (`c = 2π/η`; `Λ = −a` na convenção `(+,−,−,−)`).
3. ★★★★ `o_universo_de_de_sitter_e_solucao_global`: `h(t) = Ht`, fonte nula, `a = −3H²`: a lei de
   campo GLOBAL vale com constante única, a H3 nomeada vale, e o espaço é CURVO (`Ric = −3H²·g ≠ 0`
   para `H ≠ 0`). Segunda solução global do kernel, a primeira curva.
4. ★★★★★ `o_problema_de_cauchy_na_cosmologia`: para TODA densidade `ρ(t)` suave dada no tempo
   cósmico com `cρ − a > 0`, e todo `h₀`, a métrica `h = h₀ + ∫₀ᵗ √((cρ − a)/3)` é suave, expande,
   e o seu registro, com a pressão que a conservação pede (`p = −ρ − ρ'/(3h')`), satisfaz a lei de
   campo global (constante única) e a H3 nomeada; e é a ÚNICA FLRW plana que expande com
   `h(0) = h₀` e essa densidade (`a_solucao_cosmologica_e_unica`).

## A parede que resta (mais fina)

Existência para fonte dada FORA do setor homogêneo e isotrópico: é o teorema de Choquet-Bruhat
(problema de Cauchy local em calibre harmônico, EDP hiperbólica quasilinear), fora da Mathlib; global
em geral é falso (teoremas de singularidade). Aqui a densidade é dada no tempo cósmico; amarrada a
`a` por uma equação de estado, a mesma conta dá o big bang (fora deste módulo). AFronteira não se move.
-/

set_option autoImplicit false
set_option maxHeartbeats 4000000

namespace TGLExt.ACosmologiaEOProblemaDeCauchy

open Matrix Filter Topology Set TGLExt ChatgptAudit
open ChatgptAudit.GeneralMetric ChatgptAudit.GeneralClausius ChatgptAudit.GravitationalRecord
open ChatgptAudit.ChartGluing ChatgptAudit.SmoothAtlasGluing ChatgptAudit.TopologicalGluing
open ChatgptAudit.UnifiedRecorded ChatgptAudit.Micro021 ChatgptAudit.F23CurvedFieldLigand
open ChatgptAudit.GeneralSourceEinstein
open ChatgptAudit.Flow019 ChatgptAudit.Flow020
open ChatgptAudit.AngularTensorCodec ChatgptAudit.FiniteCoordinates
open ChatgptAudit.FiniteResponseRecord ChatgptAudit.FullSourceResponse ChatgptAudit.SignedCoverage
open TGLExt.OClausiusLocalEALeiNoPonto
open scoped ContDiff

noncomputable section

/-! ## 1. A métrica de FLRW plana e o seu Ricci -/

/-- `A(t) = e^{2h(t)}`. -/
def fatorA (h : ℝ → ℝ) (t : ℝ) : ℝ := Real.exp (2 * h t)

theorem fatorA_pos (h : ℝ → ℝ) (t : ℝ) : 0 < fatorA h t := Real.exp_pos _

theorem deriv_fatorA {h : ℝ → ℝ} (hh : Differentiable ℝ h) (t : ℝ) :
    deriv (fatorA h) t = 2 * deriv h t * fatorA h t := by
  have e : HasDerivAt (fatorA h) (Real.exp (2 * h t) * (2 * deriv h t)) t :=
    ((hh t).hasDerivAt.const_mul 2).exp
  rw [e.deriv, fatorA]
  ring

def metricaFLRW (h : ℝ → ℝ) : TensorField4 := fun x =>
  Matrix.diagonal ![1, -fatorA h (x 0), -fatorA h (x 0), -fatorA h (x 0)]

def inversaFLRW (h : ℝ → ℝ) : TensorField4 := fun x =>
  Matrix.diagonal ![1, -(fatorA h (x 0))⁻¹, -(fatorA h (x 0))⁻¹, -(fatorA h (x 0))⁻¹]

theorem inversa_mul (h : ℝ → ℝ) (x : Coordinate4) : inversaFLRW h x * metricaFLRW h x = 1 := by
  have hA := (fatorA_pos h (x 0)).ne'
  rw [inversaFLRW, metricaFLRW, Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  funext i
  fin_cases i <;> simp [hA]

theorem mul_inversa (h : ℝ → ℝ) (x : Coordinate4) : metricaFLRW h x * inversaFLRW h x = 1 := by
  have hA := (fatorA_pos h (x 0)).ne'
  rw [inversaFLRW, metricaFLRW, Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  funext i
  fin_cases i <;> simp [hA]


/-! A derivada parcial de uma função do tempo. -/

theorem parcial_radial (F : ℝ → ℝ) (hF : Differentiable ℝ F) (x : Coordinate4) (i : Fin 4) :
    coordinatePartial (fun y => F (y 0)) x i = if i = 0 then deriv F (x 0) else 0 := by
  have hd : HasFDerivAt (fun y : Coordinate4 => F (y 0))
      (deriv F (x 0) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 0) x :=
    (hF (x 0)).hasDerivAt.comp_hasFDerivAt x (hasFDerivAt_apply 0 x)
  unfold coordinatePartial
  rw [hd.fderiv]
  simp only [_root_.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]
  by_cases hi : i = 0
  · subst hi
    simp
  · rw [if_neg hi, Pi.single_apply, if_neg (Ne.symm hi), mul_zero]

/-- Os coeficientes da métrica. -/
def indE (p q : Fin 4) : ℝ := if p = q ∧ p ≠ 0 then -1 else 0
def ind0 (p q : Fin 4) : ℝ := if p = q ∧ p = 0 then 1 else 0

theorem metrica_apply (h : ℝ → ℝ) (y : Coordinate4) (p q : Fin 4) :
    metricaFLRW h y p q = indE p q * fatorA h (y 0) + ind0 p q := by
  fin_cases p <;> fin_cases q <;> simp [metricaFLRW, indE, ind0]

theorem inversa_apply (h : ℝ → ℝ) (y : Coordinate4) (p q : Fin 4) :
    inversaFLRW h y p q = indE p q * (fatorA h (y 0))⁻¹ + ind0 p q := by
  fin_cases p <;> fin_cases q <;> simp [inversaFLRW, indE, ind0]

theorem jato_FLRW {h : ℝ → ℝ} (hh : Differentiable ℝ h) (x : Coordinate4) (i p q : Fin 4) :
    tensorFieldJet (metricaFLRW h) x i p q =
      if i = 0 then indE p q * (2 * deriv h (x 0) * fatorA h (x 0)) else 0 := by
  have hA : Differentiable ℝ (fatorA h) := fun t => ((hh t).const_mul 2).exp
  show coordinatePartial (fun y => metricaFLRW h y p q) x i = _
  have e : (fun y : Coordinate4 => metricaFLRW h y p q) =
      fun y => (fun t => indE p q * fatorA h t + ind0 p q) (y 0) := by
    funext y
    exact metrica_apply h y p q
  rw [e, parcial_radial _ ((hA.const_mul _).add_const _) x i]
  split_ifs
  · rw [deriv_add_const, deriv_const_mul _ (hA _), deriv_fatorA hh]
  · rfl

/-- Os coeficientes da conexão: `Γ^p_{jq} = α u + β u A`. -/
def coefA (j p q : Fin 4) : ℝ := if p ≠ 0 ∧ ((j = 0 ∧ p = q) ∨ (q = 0 ∧ j = p)) then 1 else 0
def coefB (j p q : Fin 4) : ℝ := if p = 0 ∧ j = q ∧ q ≠ 0 then 1 else 0

theorem gama_FLRW {h : ℝ → ℝ} (hh : Differentiable ℝ h) (y : Coordinate4) (j p q : Fin 4) :
    leviCivitaField (metricaFLRW h) (inversaFLRW h) y j p q =
      coefA j p q * deriv h (y 0) + coefB j p q * (deriv h (y 0) * fatorA h (y 0)) := by
  have hA := (fatorA_pos h (y 0)).ne'
  unfold leviCivitaField leviCivitaJet lowerChristoffelJet
  rw [inversaFLRW, Matrix.diagonal_mul]
  simp only [jato_FLRW hh]
  fin_cases j <;> fin_cases p <;> fin_cases q <;>
    simp [coefA, coefB, indE] <;> field_simp


/-- A conexão de FLRW, num instante, em função de `u = h'`, `A`. -/
def conexaoM (u A : ℝ) (i : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of fun p q => coefA i p q * u + coefB i p q * (u * A)

/-- A derivada da conexão, em função de `u = h'`, `w = h''`, `A`. -/
def jatoM (u w A : ℝ) (i j : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of fun p q => if i = 0 then coefA j p q * w + coefB j p q * (w * A + u * (2 * u * A)) else 0

theorem conexao_FLRW {h : ℝ → ℝ} (hh : Differentiable ℝ h) (x : Coordinate4) :
    leviCivitaField (metricaFLRW h) (inversaFLRW h) x =
      conexaoM (deriv h (x 0)) (fatorA h (x 0)) := by
  funext i
  ext p q
  rw [gama_FLRW hh]
  rfl

theorem jato_da_conexao {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (x : Coordinate4) :
    connectionFirstJet (leviCivitaField (metricaFLRW h) (inversaFLRW h)) x =
      jatoM (deriv h (x 0)) (deriv (deriv h) (x 0)) (fatorA h (x 0)) := by
  have hd : Differentiable ℝ h := hh.differentiable (by simp)
  have hd' : Differentiable ℝ (deriv h) :=
    (contDiff_infty_iff_deriv.mp hh).2.differentiable (by simp)
  have hA : Differentiable ℝ (fatorA h) := fun t => ((hd t).const_mul 2).exp
  funext i j
  ext p q
  show coordinatePartial (fun y => leviCivitaField (metricaFLRW h) (inversaFLRW h) y j p q) x i = _
  have e : (fun y : Coordinate4 => leviCivitaField (metricaFLRW h) (inversaFLRW h) y j p q) =
      fun y => (fun t => coefA j p q * deriv h t + coefB j p q * (deriv h t * fatorA h t)) (y 0) := by
    funext y
    exact gama_FLRW hd y j p q
  have hF : Differentiable ℝ (fun t => coefA j p q * deriv h t + coefB j p q * (deriv h t * fatorA h t)) :=
    (hd'.const_mul _).add ((hd'.mul hA).const_mul _)
  rw [e, parcial_radial _ hF x i]
  simp only [jatoM, Matrix.of_apply]
  split_ifs
  · have h1 : HasDerivAt (fun t => coefA j p q * deriv h t + coefB j p q * (deriv h t * fatorA h t))
        (coefA j p q * deriv (deriv h) (x 0) + coefB j p q * (deriv (deriv h) (x 0) * fatorA h (x 0) +
          deriv h (x 0) * deriv (fatorA h) (x 0))) (x 0) :=
      (((hd' (x 0)).hasDerivAt).const_mul _).add
        ((((hd' (x 0)).hasDerivAt).mul (hA (x 0)).hasDerivAt).const_mul _)
    rw [h1.deriv, deriv_fatorA hd]
  · rfl

/-- ★ O tensor de Ricci de FLRW plano, na álgebra. -/
theorem ricci_algebra (u w A : ℝ) :
    (fun b j => ∑ a, (jatoM u w A a j - jatoM u w A j a + conexaoM u A a * conexaoM u A j - conexaoM u A j * conexaoM u A a) a b) =
      Matrix.diagonal ![-3 * (w + u ^ 2), A * (w + 3 * u ^ 2), A * (w + 3 * u ^ 2),
        A * (w + 3 * u ^ 2)] := by
  ext b j
  fin_cases b <;> fin_cases j <;>
    simp [Fin.sum_univ_four, Matrix.mul_apply, conexaoM, jatoM, coefA, coefB] <;> ring

theorem ricci_FLRW {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (x : Coordinate4) :
    coordinateRicci (leviCivitaField (metricaFLRW h) (inversaFLRW h)) x =
      Matrix.diagonal ![-3 * (deriv (deriv h) (x 0) + deriv h (x 0) ^ 2),
        fatorA h (x 0) * (deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2),
        fatorA h (x 0) * (deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2),
        fatorA h (x 0) * (deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2)] := by
  have hd : Differentiable ℝ h := hh.differentiable (by simp)
  rw [← ricci_algebra]
  unfold coordinateRicci coordinateCurvature connectionCurvatureJet
  rw [jato_da_conexao hh, conexao_FLRW hd]

theorem escalar_FLRW {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (x : Coordinate4) :
    coordinateScalarCurvature (inversaFLRW h) (leviCivitaField (metricaFLRW h) (inversaFLRW h)) x =
      -6 * deriv (deriv h) (x 0) - 12 * deriv h (x 0) ^ 2 := by
  have hA := (fatorA_pos h (x 0)).ne'
  unfold coordinateScalarCurvature
  rw [ricci_FLRW hh]
  simp [Fin.sum_univ_four, inversaFLRW]
  field_simp
  ring

/-- ★★ O TENSOR DE EINSTEIN DE FLRW PLANO: `G = diag(3h'², −A(2h'' + 3h'²), …)`. -/
theorem einstein_FLRW {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (x : Coordinate4) :
    geometricEinsteinTensor (metricaFLRW h) (inversaFLRW h)
        (leviCivitaField (metricaFLRW h) (inversaFLRW h)) x =
      Matrix.diagonal ![3 * deriv h (x 0) ^ 2,
        -(fatorA h (x 0) * (2 * deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2)),
        -(fatorA h (x 0) * (2 * deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2)),
        -(fatorA h (x 0) * (2 * deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2))] := by
  unfold geometricEinsteinTensor
  rw [ricci_FLRW hh, escalar_FLRW hh]
  ext p q
  fin_cases p <;> fin_cases q <;> simp [metricaFLRW] <;> ring

/-! ## 2. O setor de Friedmann (análise real) -/

/-- A taxa de Hubble que a densidade pede: `u = √((cρ − a)/3)`. -/
def hubble (c a : ℝ) (ρ : ℝ → ℝ) (t : ℝ) : ℝ := Real.sqrt ((c * ρ t - a) / 3)

/-- A pressão que a conservação pede: `p = −ρ − ρ'/(3u)`. -/
def pressao (c a : ℝ) (ρ : ℝ → ℝ) (t : ℝ) : ℝ := -ρ t - deriv ρ t / (3 * hubble c a ρ t)

/-- A solução: `h(t) = h₀ + ∫₀ᵗ u`. -/
def solucao (c a : ℝ) (ρ : ℝ → ℝ) (h0 : ℝ) (t : ℝ) : ℝ :=
  h0 + ∫ s in (0 : ℝ)..t, hubble c a ρ s

section Friedmann
variable {c a : ℝ} {ρ : ℝ → ℝ}

theorem hubble_pos (hpos : ∀ t, 0 < c * ρ t - a) (t : ℝ) : 0 < hubble c a ρ t :=
  Real.sqrt_pos.mpr (div_pos (hpos t) (by norm_num))

theorem hubble_sq (hpos : ∀ t, 0 < c * ρ t - a) (t : ℝ) :
    hubble c a ρ t ^ 2 = (c * ρ t - a) / 3 :=
  Real.sq_sqrt (div_pos (hpos t) (by norm_num)).le

theorem hubble_suave (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) :
    ContDiff ℝ ∞ (hubble c a ρ) :=
  ContDiff.sqrt (((contDiff_const.mul hρ).sub contDiff_const).div_const 3)
    (fun t => (div_pos (hpos t) (by norm_num)).ne')

theorem deriv_hubble (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) (t : ℝ) :
    deriv (hubble c a ρ) t = c * deriv ρ t / (6 * hubble c a ρ t) := by
  have hd : Differentiable ℝ ρ := hρ.differentiable (by simp)
  have h1 : HasDerivAt (fun s => (c * ρ s - a) / 3) (c * deriv ρ t / 3) t :=
    ((((hd t).hasDerivAt).const_mul c).sub_const a).div_const 3
  have h2 := h1.sqrt (div_pos (hpos t) (by norm_num)).ne'
  have e : (fun s => Real.sqrt ((c * ρ s - a) / 3)) = hubble c a ρ := rfl
  rw [e] at h2
  rw [h2.deriv]
  unfold hubble
  field_simp
  ring

theorem deriv_solucao (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) (h0 : ℝ) :
    deriv (solucao c a ρ h0) = hubble c a ρ := by
  funext t
  have hcont : Continuous (hubble c a ρ) := (hubble_suave hρ hpos).continuous
  exact ((hcont.integral_hasStrictDerivAt 0 t).hasDerivAt.const_add h0).deriv

theorem solucao_diferenciavel (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) (h0 : ℝ) :
    Differentiable ℝ (solucao c a ρ h0) := fun t =>
  ((((hubble_suave hρ hpos).continuous.integral_hasStrictDerivAt 0 t).hasDerivAt).const_add
    h0).differentiableAt

theorem solucao_suave (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) (h0 : ℝ) :
    ContDiff ℝ ∞ (solucao c a ρ h0) :=
  contDiff_infty_iff_deriv.mpr ⟨solucao_diferenciavel hρ hpos h0, by
    rw [deriv_solucao hρ hpos h0]
    exact hubble_suave hρ hpos⟩

theorem solucao_zero (h0 : ℝ) : solucao c a ρ h0 0 = h0 := by
  simp [solucao]

/-- ★★★ AS DUAS EQUAÇÕES DE FRIEDMANN valem para a solução, com a pressão da conservação. -/
theorem friedmann_da_solucao (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a)
    (h0 : ℝ) (t : ℝ) :
    3 * deriv (solucao c a ρ h0) t ^ 2 + a = c * ρ t ∧
      -(2 * deriv (deriv (solucao c a ρ h0)) t + 3 * deriv (solucao c a ρ h0) t ^ 2) - a =
        c * pressao c a ρ t := by
  rw [deriv_solucao hρ hpos h0, deriv_hubble hρ hpos, hubble_sq hpos]
  have hu := (hubble_pos hpos t).ne'
  refine ⟨by ring, ?_⟩
  unfold pressao
  field_simp
  ring

/-- ★★★ UNICIDADE ENTRE OS QUE EXPANDEM: quem tem `h(0) = h₀`, `h' > 0` e a primeira equação de
    Friedmann com a mesma densidade é a solução. -/
theorem unicidade (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) {h0 : ℝ} {k : ℝ → ℝ}
    (hk : Differentiable ℝ k) (hk0 : k 0 = h0) (hkpos : ∀ t, 0 < deriv k t)
    (hk1 : ∀ t, 3 * deriv k t ^ 2 + a = c * ρ t) : k = solucao c a ρ h0 := by
  have hdk : ∀ t, deriv k t = hubble c a ρ t := fun t => by
    unfold hubble
    rw [show (c * ρ t - a) / 3 = deriv k t ^ 2 by linarith [hk1 t], Real.sqrt_sq (hkpos t).le]
  have hdif : Differentiable ℝ (fun t => k t - solucao c a ρ h0 t) :=
    hk.sub (solucao_diferenciavel hρ hpos h0)
  have hder : ∀ t, deriv (fun t => k t - solucao c a ρ h0 t) t = 0 := fun t => by
    show deriv (k - solucao c a ρ h0) t = 0
    rw [((hk t).hasDerivAt.sub (solucao_diferenciavel hρ hpos h0 t).hasDerivAt).deriv, hdk,
      deriv_solucao hρ hpos h0, sub_self]
  funext t
  have h := is_const_of_deriv_eq_zero hdif hder t 0
  simp only [hk0, solucao_zero, sub_self] at h
  linarith

end Friedmann

theorem metricInverse_FLRW (h : ℝ → ℝ) : metricInverse (metricaFLRW h) = inversaFLRW h := by
  funext x
  exact Matrix.inv_eq_left_inv (inversa_mul h x)

/-! ## 3. A moldura, o registro, as telas -/

def molduraFLRW (h : ℝ → ℝ) : TensorField4 := fun x =>
  Matrix.diagonal ![1, Real.exp (h (x 0)), Real.exp (h (x 0)), Real.exp (h (x 0))]

def molduraInvFLRW (h : ℝ → ℝ) : TensorField4 := fun x =>
  Matrix.diagonal ![1, Real.exp (-h (x 0)), Real.exp (-h (x 0)), Real.exp (-h (x 0))]

theorem moldura_mul (h : ℝ → ℝ) (x : Coordinate4) : molduraFLRW h x * molduraInvFLRW h x = 1 := by
  rw [molduraFLRW, molduraInvFLRW, Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  funext i
  fin_cases i <;> simp [← Real.exp_add]

theorem moldura_mul' (h : ℝ → ℝ) (x : Coordinate4) : molduraInvFLRW h x * molduraFLRW h x = 1 := by
  rw [molduraFLRW, molduraInvFLRW, Matrix.diagonal_mul_diagonal, ← Matrix.diagonal_one]
  congr 1
  funext i
  fin_cases i <;> simp [← Real.exp_add]

theorem exp_sq (s : ℝ) : Real.exp s * Real.exp s = Real.exp (2 * s) := by
  rw [← Real.exp_add, two_mul]

theorem exp_neg_sq (s : ℝ) : Real.exp (-s) * Real.exp (-s) = (Real.exp (2 * s))⁻¹ := by
  rw [← Real.exp_add, ← Real.exp_neg]
  ring_nf

/-- ★ A métrica de FLRW é a da moldura `E = diag(1, eʰ, eʰ, eʰ)`: `g = Eᵀ η E`. -/
theorem metrica_da_moldura (h : ℝ → ℝ) : frameMetricField (molduraFLRW h) = metricaFLRW h := by
  funext x
  rw [frameMetricField, molduraFLRW, metricaFLRW, eta4, Matrix.diagonal_transpose,
    Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
  congr 1
  funext i
  fin_cases i <;> simp [fatorA, ← exp_sq]

theorem inversa_da_moldura (h : ℝ → ℝ) :
    inverseFrameMetricField (molduraInvFLRW h) = inversaFLRW h := by
  funext x
  rw [inverseFrameMetricField, molduraInvFLRW, inversaFLRW, eta4, Matrix.diagonal_transpose,
    Matrix.diagonal_mul_diagonal, Matrix.diagonal_mul_diagonal]
  congr 1
  funext i
  fin_cases i <;> simp [fatorA, ← exp_neg_sq]

theorem lorentz_FLRW (h : ℝ → ℝ) (x : Coordinate4) : LorentzByCongruence (metricaFLRW h x) := by
  refine ⟨molduraFLRW h x, ?_, (congrFun (metrica_da_moldura h) x).symm⟩
  rw [molduraFLRW, Matrix.det_diagonal, isUnit_iff_ne_zero]
  simp [Fin.prod_univ_four, Real.exp_ne_zero]

theorem metrica_simetrica (h : ℝ → ℝ) (x : Coordinate4) : (metricaFLRW h x)ᵀ = metricaFLRW h x :=
  Matrix.diagonal_transpose _

theorem radial_suave {F : ℝ → ℝ} (hF : ContDiff ℝ ∞ F) :
    ContDiffOn ℝ ∞ (fun x : Coordinate4 => F (x 0)) univ :=
  (hF.comp (contDiff_apply ℝ ℝ (0 : Fin 4))).contDiffOn

theorem moldura_suave {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) : SmoothMatrixOn univ (molduraFLRW h) := by
  intro p q
  have e : (fun x : Coordinate4 => molduraFLRW h x p q) = fun x =>
      (fun t => ind0 p q + (if p = q ∧ p ≠ 0 then 1 else 0) * Real.exp (h t)) (x 0) := by
    funext x
    fin_cases p <;> fin_cases q <;> simp [molduraFLRW, ind0]
  rw [e]
  exact radial_suave (contDiff_const.add (contDiff_const.mul (Real.contDiff_exp.comp hh)))

theorem molduraInv_suave {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) :
    SmoothMatrixOn univ (molduraInvFLRW h) := by
  intro p q
  have e : (fun x : Coordinate4 => molduraInvFLRW h x p q) = fun x =>
      (fun t => ind0 p q + (if p = q ∧ p ≠ 0 then 1 else 0) * Real.exp (-h t)) (x 0) := by
    funext x
    fin_cases p <;> fin_cases q <;> simp [molduraInvFLRW, ind0]
  rw [e]
  exact radial_suave (contDiff_const.add (contDiff_const.mul (Real.contDiff_exp.comp hh.neg)))

theorem metrica_suave {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) : SmoothMatrixOn univ (metricaFLRW h) := by
  rw [← metrica_da_moldura]
  exact frame_metric_smooth univ _ (moldura_suave hh)

theorem inversa_suave {h : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) : SmoothMatrixOn univ (inversaFLRW h) := by
  rw [← inversa_da_moldura]
  exact inverse_frame_metric_smooth univ _ (molduraInv_suave hh)

/-- A fonte de fluido perfeito em repouso: `T = diag(ρ, Ap, Ap, Ap)`. -/
def fonteFLRW (h ρ p : ℝ → ℝ) : TensorField4 := fun x =>
  Matrix.diagonal ![ρ (x 0), fatorA h (x 0) * p (x 0), fatorA h (x 0) * p (x 0),
    fatorA h (x 0) * p (x 0)]

theorem fonte_simetrica (h ρ p : ℝ → ℝ) (x : Coordinate4) : (fonteFLRW h ρ p x)ᵀ = fonteFLRW h ρ p x :=
  Matrix.diagonal_transpose _

theorem fonte_suave {h ρ p : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (hρ : ContDiff ℝ ∞ ρ)
    (hp : ContDiff ℝ ∞ p) : SmoothMatrixOn univ (fonteFLRW h ρ p) := by
  intro j k
  have e : (fun x : Coordinate4 => fonteFLRW h ρ p x j k) = fun x =>
      (fun t => ind0 j k * ρ t + (if j = k ∧ j ≠ 0 then 1 else 0) * (fatorA h t * p t)) (x 0) := by
    funext x
    fin_cases j <;> fin_cases k <;> simp [fonteFLRW, ind0]
  rw [e]
  have hA : ContDiff ℝ ∞ (fatorA h) := Real.contDiff_exp.comp (contDiff_const.mul hh)
  exact radial_suave ((contDiff_const.mul hρ).add (contDiff_const.mul (hA.mul hp)))

theorem quad_suave {U : Set Coordinate4} {F : TensorField4} (hF : SmoothMatrixOn U F)
    (v : Coordinate4) : ContDiffOn ℝ ∞ (fun x => tensorQuad (F x) v) U := by
  unfold tensorQuad
  simp only [dotProduct, Matrix.mulVec]
  apply ContDiffOn.sum
  intro j _
  apply ContDiffOn.mul contDiffOn_const
  apply ContDiffOn.sum
  intro k _
  exact (hF j k).mul contDiffOn_const

/-- As respostas que codificam a fonte (as amostras da forma quadrática de `T` revertido no traço). -/
def respostasFLRW (h ρ p : ℝ → ℝ) (x : Coordinate4) : ResponseSamples :=
  sampleResponse (fun d => -Real.pi *
    tensorQuad (traceReverse (metricaFLRW h x) (inversaFLRW h x) (fonteFLRW h ρ p x)) d)

/-- ★★ O REGISTRO GRAVITACIONAL DE FLRW: métrica `g` em probabilidades, fonte `T` em respostas. -/
def registroFLRW (h ρ p : ℝ → ℝ) (hh : ContDiff ℝ ∞ h) (hρ : ContDiff ℝ ∞ ρ)
    (hp : ContDiff ℝ ∞ p) : GravitationalResponseRecord (univ : Set Coordinate4) where
  metric := encodeLorentzRecord univ (metricaFLRW h) (metrica_suave hh)
    (fun x _ => lorentz_FLRW h x)
  responses := respostasFLRW h ρ p
  smooth_responses := fun i => by
    have hF := trace_reverse_field_smooth univ (metricaFLRW h) (inversaFLRW h) (fonteFLRW h ρ p)
      (metrica_suave hh) (inversa_suave hh) (fonte_suave hh hρ hp)
    exact contDiffOn_const.mul (quad_suave hF (probeDirections i))

variable {h ρ p : ℝ → ℝ} (hh : ContDiff ℝ ∞ h) (hρ : ContDiff ℝ ∞ ρ) (hp : ContDiff ℝ ∞ p)

theorem registro_metrica : recordMetric (registroFLRW h ρ p hh hρ hp) = metricaFLRW h :=
  decode_encoded_record univ (metricaFLRW h) (metrica_suave hh)

theorem registro_fonte (x : Coordinate4) :
    recordSource (registroFLRW h ρ p hh hρ hp) x = fonteFLRW h ρ p x := by
  show decodeSource (recordMetric (registroFLRW h ρ p hh hρ hp) x)
    (metricInverse (recordMetric (registroFLRW h ρ p hh hρ hp)) x) (respostasFLRW h ρ p x) = _
  rw [registro_metrica, metricInverse_FLRW]
  have e : normalizedSamples (respostasFLRW h ρ p x) = sampleResponse
      (tensorQuad (traceReverse (metricaFLRW h x) (inversaFLRW h x) (fonteFLRW h ρ p x))) := by
    unfold respostasFLRW
    rw [normalized_sample_response]
    congr 1
    funext d
    field_simp [Real.pi_ne_zero]
  unfold decodeSource
  rw [e, decode_quadratic_response _ (trace_reverse_symmetric _ _ _ (metrica_simetrica h x)
    (fonte_simetrica h ρ p x)), trace_reverse_involutive _ _ _ (inversa_mul h x)]

/-- As telas de equilíbrio do registro (pela moldura, como no vácuo plano). -/
def telasFLRW : MetricScreenFamily (univ : Set Coordinate4)
    (recordMetric (registroFLRW h ρ p hh hρ hp)) := by
  rw [registro_metrica, ← metrica_da_moldura]
  intro q hq v hv hn
  rw [metrica_da_moldura, metricInverse_FLRW, ← inversa_da_moldura, ← metrica_da_moldura]
  exact localEquilibriumScreen univ isOpen_univ (molduraFLRW h) (molduraInvFLRW h)
    (fun x _ => moldura_mul h x) (fun x _ => moldura_mul' h x) (moldura_suave hh)
    (molduraInv_suave hh) q v hq hv hn

/-! ## 4. A lei de campo do kernel é Friedmann -/

/-- ★★★ A LEI DE CAMPO NO REGISTRO DE FLRW É FRIEDMANN: `G + a·g = c·T` num ponto ⇔
    `3h'² + a = cρ` e `−(2h'' + 3h'²) − a = cp` no instante do ponto. -/
theorem a_lei_no_registro (c a : ℝ) (x : Coordinate4) :
    recordEinstein (registroFLRW h ρ p hh hρ hp) x + a • recordMetric (registroFLRW h ρ p hh hρ hp) x =
        c • recordSource (registroFLRW h ρ p hh hρ hp) x ↔
      3 * deriv h (x 0) ^ 2 + a = c * ρ (x 0) ∧
        -(2 * deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2) - a = c * p (x 0) := by
  have hA := (fatorA_pos h (x 0)).ne'
  unfold recordEinstein
  rw [registro_fonte, registro_metrica, metricInverse_FLRW, einstein_FLRW hh]
  constructor
  · intro H
    have h00 := congrArg (fun M : Matrix (Fin 4) (Fin 4) ℝ => M 0 0) H
    have h11 := congrArg (fun M : Matrix (Fin 4) (Fin 4) ℝ => M 1 1) H
    simp [metricaFLRW, fonteFLRW] at h00 h11
    refine ⟨by linarith, ?_⟩
    have h11' : fatorA h (x 0) * (-(2 * deriv (deriv h) (x 0) + 3 * deriv h (x 0) ^ 2) - a -
        c * p (x 0)) = 0 := by linear_combination h11
    rcases mul_eq_zero.mp h11' with h0 | h0
    · exact absurd h0 hA
    · linarith
  · rintro ⟨h1, h2⟩
    ext j k
    fin_cases j <;> fin_cases k <;> simp [metricaFLRW, fonteFLRW] <;>
      first | linarith | linear_combination fatorA h (x 0) * h2

/-- ★★★ A LEI GLOBAL DE FLRW: se as equações de Friedmann valem em todo instante com a constante
    `a`, a lei de campo global do kernel vale com constante ÚNICA, e a H3 nomeada vale. -/
theorem a_lei_global_FLRW {eta : ℝ} (heta : eta ≠ 0) (a : ℝ)
    (hF : ∀ t, 3 * deriv h t ^ 2 + a = (2 * Real.pi / eta) * ρ t ∧
      -(2 * deriv (deriv h) t + 3 * deriv h t ^ 2) - a = (2 * Real.pi / eta) * p t) :
    (∃! a' : ℝ, ∀ i x, x ∈ (fun _ : Unit => (univ : Set Coordinate4)) i →
      recordEinstein ((fun _ : Unit => registroFLRW h ρ p hh hρ hp) i) x +
        a' • recordMetric ((fun _ : Unit => registroFLRW h ρ p hh hρ hp) i) x =
        (2 * Real.pi / eta) • recordSource ((fun _ : Unit => registroFLRW h ρ p hh hρ hp) i) x) ∧
    NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => registroFLRW h ρ p hh hρ hp) (fun _ => telasFLRW hh hρ hp) := by
  have hlaw : ∀ x : Coordinate4, recordEinstein (registroFLRW h ρ p hh hρ hp) x +
      a • recordMetric (registroFLRW h ρ p hh hρ hp) x =
      (2 * Real.pi / eta) • recordSource (registroFLRW h ρ p hh hρ hp) x :=
    fun x => (a_lei_no_registro hh hρ hp _ a x).2 (hF (x 0))
  refine ⟨⟨a, fun _ x _ => hlaw x, fun a' ha' => ?_⟩, ?_⟩
  · have h1 := ((a_lei_no_registro hh hρ hp _ a' 0).1 (ha' () 0 (mem_univ _))).1
    have h2 := (hF ((0 : Coordinate4) 0)).1
    linarith
  · refine (a_h3_nomeada_sse_a_lei_no_ponto eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => isOpen_univ) (fun _ => registroFLRW h ρ p hh hρ hp)
      (fun _ => telasFLRW hh hρ hp)).2 ?_
    intro _ x _
    exact lei_no_ponto_de_einstein heta _ x a (hlaw x)

end

/-! ## 5. De Sitter: a primeira solução global curva -/

theorem contDiff_linear (H : ℝ) : ContDiff ℝ ∞ (fun t : ℝ => H * t) := contDiff_const.mul contDiff_id

theorem deriv_linear (H : ℝ) : deriv (fun t : ℝ => H * t) = fun _ => H := by
  funext t
  simp

/-- ★★★★ O UNIVERSO DE DE SITTER É SOLUÇÃO GLOBAL: `h(t) = Ht`, fonte nula, constante `a = −3H²`
    (`Λ = 3H²`): a lei de campo global vale com constante única e a H3 nomeada vale; e o espaço é
    curvo: `Ric = −3H²·g`, não nulo para `H ≠ 0`. -/
theorem o_universo_de_de_sitter_e_solucao_global (H : ℝ) {eta : ℝ} (heta : eta ≠ 0) :
    ((∃! a' : ℝ, ∀ i x, x ∈ (fun _ : Unit => (univ : Set Coordinate4)) i →
      recordEinstein ((fun _ : Unit => registroFLRW (fun t => H * t) (fun _ => 0) (fun _ => 0)
        (contDiff_linear H) contDiff_const contDiff_const) i) x +
        a' • recordMetric ((fun _ : Unit => registroFLRW (fun t => H * t) (fun _ => 0) (fun _ => 0)
          (contDiff_linear H) contDiff_const contDiff_const) i) x =
        (2 * Real.pi / eta) • recordSource ((fun _ : Unit => registroFLRW (fun t => H * t)
          (fun _ => 0) (fun _ => 0) (contDiff_linear H) contDiff_const contDiff_const) i) x) ∧
    NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => registroFLRW (fun t => H * t) (fun _ => 0) (fun _ => 0) (contDiff_linear H)
        contDiff_const contDiff_const)
      (fun _ => telasFLRW (contDiff_linear H) contDiff_const contDiff_const)) ∧
    (∀ x : Coordinate4, coordinateRicci (leviCivitaField (metricaFLRW (fun t => H * t))
      (inversaFLRW (fun t => H * t))) x = (-3 * H ^ 2) • metricaFLRW (fun t => H * t) x) ∧
    (H ≠ 0 → ∀ x : Coordinate4, coordinateRicci (leviCivitaField (metricaFLRW (fun t => H * t))
      (inversaFLRW (fun t => H * t))) x ≠ 0) := by
  have hR : ∀ x : Coordinate4, coordinateRicci (leviCivitaField (metricaFLRW (fun t => H * t))
      (inversaFLRW (fun t => H * t))) x = (-3 * H ^ 2) • metricaFLRW (fun t => H * t) x := by
    intro x
    rw [ricci_FLRW (contDiff_linear H), deriv_linear]
    simp only [deriv_const]
    ext j k
    fin_cases j <;> fin_cases k <;> simp [metricaFLRW] <;> ring
  refine ⟨a_lei_global_FLRW (contDiff_linear H) contDiff_const contDiff_const heta (-3 * H ^ 2)
    (fun t => ?_), hR, fun hH x h0 => ?_⟩
  · rw [deriv_linear]
    simp only [deriv_const]
    constructor <;> ring
  · have e := congrArg (fun M : Matrix (Fin 4) (Fin 4) ℝ => M 0 0) (hR x)
    rw [h0] at e
    simp [metricaFLRW] at e
    exact hH e

/-! ## 6. O problema de Cauchy no setor cosmológico -/

theorem pressao_suave {c a : ℝ} {ρ : ℝ → ℝ} (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < c * ρ t - a) :
    ContDiff ℝ ∞ (pressao c a ρ) :=
  hρ.neg.sub (((contDiff_infty_iff_deriv.mp hρ).2).div (contDiff_const.mul (hubble_suave hρ hpos))
    (fun t => (mul_pos three_pos (hubble_pos hpos t)).ne'))

/-- ★★★★★ O PROBLEMA DE CAUCHY NA COSMOLOGIA: para toda densidade `ρ(t)` suave, dada no tempo
    cósmico, com `cρ − a > 0` (`c = 2π/η`), e todo `h₀`, a métrica `h = h₀ + ∫₀ᵗ √((cρ − a)/3)`
    é suave, começa em `h₀`, expande, e o seu registro, com a pressão que a conservação pede,
    satisfaz a lei de campo global do kernel com constante única e a H3 nomeada. -/
theorem o_problema_de_cauchy_na_cosmologia {eta : ℝ} (heta : eta ≠ 0) (a : ℝ) {ρ : ℝ → ℝ}
    (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < (2 * Real.pi / eta) * ρ t - a) (h0 : ℝ) :
    solucao (2 * Real.pi / eta) a ρ h0 0 = h0 ∧
    (∀ t, 0 < deriv (solucao (2 * Real.pi / eta) a ρ h0) t) ∧
    ((∃! a' : ℝ, ∀ i x, x ∈ (fun _ : Unit => (univ : Set Coordinate4)) i →
      recordEinstein ((fun _ : Unit => registroFLRW (solucao (2 * Real.pi / eta) a ρ h0) ρ
        (pressao (2 * Real.pi / eta) a ρ) (solucao_suave hρ hpos h0) hρ (pressao_suave hρ hpos)) i) x +
        a' • recordMetric ((fun _ : Unit => registroFLRW (solucao (2 * Real.pi / eta) a ρ h0) ρ
          (pressao (2 * Real.pi / eta) a ρ) (solucao_suave hρ hpos h0) hρ
          (pressao_suave hρ hpos)) i) x =
        (2 * Real.pi / eta) • recordSource ((fun _ : Unit => registroFLRW
          (solucao (2 * Real.pi / eta) a ρ h0) ρ (pressao (2 * Real.pi / eta) a ρ)
          (solucao_suave hρ hpos h0) hρ (pressao_suave hρ hpos)) i) x) ∧
    NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => registroFLRW (solucao (2 * Real.pi / eta) a ρ h0) ρ (pressao (2 * Real.pi / eta) a ρ)
        (solucao_suave hρ hpos h0) hρ (pressao_suave hρ hpos))
      (fun _ => telasFLRW (solucao_suave hρ hpos h0) hρ (pressao_suave hρ hpos))) := by
  refine ⟨solucao_zero h0, fun t => ?_, a_lei_global_FLRW _ _ _ heta a
    (fun t => friedmann_da_solucao hρ hpos h0 t)⟩
  rw [deriv_solucao hρ hpos h0]
  exact hubble_pos hpos t

/-- ★★★★ A SOLUÇÃO COSMOLÓGICA É ÚNICA: toda FLRW plana suave que expande, começa em `h₀` e cujo
    registro (com a densidade `ρ` e qualquer pressão) satisfaz a lei de campo com a constante `a`
    é a solução de `o_problema_de_cauchy_na_cosmologia`. -/
theorem a_solucao_cosmologica_e_unica {eta : ℝ} (a : ℝ) {ρ p k : ℝ → ℝ} (hρ : ContDiff ℝ ∞ ρ)
    (hp : ContDiff ℝ ∞ p) (hk : ContDiff ℝ ∞ k)
    (hpos : ∀ t, 0 < (2 * Real.pi / eta) * ρ t - a) {h0 : ℝ} (hk0 : k 0 = h0)
    (hexp : ∀ t, 0 < deriv k t)
    (hlaw : ∀ x : Coordinate4, recordEinstein (registroFLRW k ρ p hk hρ hp) x +
      a • recordMetric (registroFLRW k ρ p hk hρ hp) x =
      (2 * Real.pi / eta) • recordSource (registroFLRW k ρ p hk hρ hp) x) :
    k = solucao (2 * Real.pi / eta) a ρ h0 := by
  refine unicidade hρ hpos (hk.differentiable (by simp)) hk0 hexp (fun t => ?_)
  have := ((a_lei_no_registro hk hρ hp _ a (fun _ => t)).1 (hlaw (fun _ => t))).1
  simpa using this

/-! ## 7. Síntese -/

/-- ★★★★★ A COSMOLOGIA E O PROBLEMA DE CAUCHY, EM SÍNTESE:
    (i) o Einstein do kernel para FLRW plano é `diag(3h'², −A(2h'' + 3h'²), …)`;
    (ii) de Sitter é solução global curva (constante única, H3 nomeada, `Ric = −3H²·g`);
    (iii) para toda densidade `ρ(t)` com `cρ − a > 0` e todo `h₀` há solução global que expande,
    com a pressão da conservação, e ela é única entre as que expandem. -/
theorem a_cosmologia_em_sintese {eta : ℝ} (heta : eta ≠ 0) :
    (∀ (k : ℝ → ℝ), ContDiff ℝ ∞ k → ∀ x : Coordinate4,
      geometricEinsteinTensor (metricaFLRW k) (inversaFLRW k)
          (leviCivitaField (metricaFLRW k) (inversaFLRW k)) x =
        Matrix.diagonal ![3 * deriv k (x 0) ^ 2,
          -(fatorA k (x 0) * (2 * deriv (deriv k) (x 0) + 3 * deriv k (x 0) ^ 2)),
          -(fatorA k (x 0) * (2 * deriv (deriv k) (x 0) + 3 * deriv k (x 0) ^ 2)),
          -(fatorA k (x 0) * (2 * deriv (deriv k) (x 0) + 3 * deriv k (x 0) ^ 2))]) ∧
    (∀ H : ℝ, H ≠ 0 → ∀ x : Coordinate4, coordinateRicci (leviCivitaField
      (metricaFLRW (fun t => H * t)) (inversaFLRW (fun t => H * t))) x ≠ 0) ∧
    (∀ (a : ℝ) (ρ : ℝ → ℝ) (hρ : ContDiff ℝ ∞ ρ) (hpos : ∀ t, 0 < (2 * Real.pi / eta) * ρ t - a)
      (h0 : ℝ), ∃! k : ℝ → ℝ, ∃ hk : ContDiff ℝ ∞ k, k 0 = h0 ∧ (∀ t, 0 < deriv k t) ∧
        ∀ x : Coordinate4, recordEinstein (registroFLRW k ρ (pressao (2 * Real.pi / eta) a ρ) hk hρ
          (pressao_suave hρ hpos)) x + a • recordMetric (registroFLRW k ρ
            (pressao (2 * Real.pi / eta) a ρ) hk hρ (pressao_suave hρ hpos)) x =
          (2 * Real.pi / eta) • recordSource (registroFLRW k ρ (pressao (2 * Real.pi / eta) a ρ) hk
            hρ (pressao_suave hρ hpos)) x) := by
  refine ⟨fun k hk x => einstein_FLRW hk x,
    fun H hH => ((o_universo_de_de_sitter_e_solucao_global H heta).2.2 hH), ?_⟩
  intro a ρ hρ hpos h0
  refine ⟨solucao (2 * Real.pi / eta) a ρ h0, ⟨solucao_suave hρ hpos h0, solucao_zero h0,
    fun t => ?_, fun x => ?_⟩, ?_⟩
  · rw [deriv_solucao hρ hpos h0]
    exact hubble_pos hpos t
  · exact (a_lei_no_registro _ hρ _ _ a x).2 (friedmann_da_solucao hρ hpos h0 (x 0))
  · rintro k ⟨hk, hk0, hexp, hlaw⟩
    exact a_solucao_cosmologica_e_unica a hρ (pressao_suave hρ hpos) hk hpos hk0 hexp hlaw

end TGLExt.ACosmologiaEOProblemaDeCauchy
