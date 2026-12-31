import TGLExt.Kimi.ATangenteDoTracoElitico

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A lei de grupo da curva do traço: a corda, a tangente e o toro (v421, candidato, 30/12/2026)

Continua `OTracoEACurvaEliptica` (o traço se performa como curva elíptica, nome `q = 1 − betatgl`)
e os módulos do Kimi (`ATangenteDaCubica`, `ATangenteDoTracoElitico`: o dobro pela tangente).

**Teoremas.**

1. ★★★★ `a_corda_corta_em_tres`: na cúbica `y² = 4x³ − g₂x − g₃`, a reta por dois pontos de
   abscissas distintas corta a cúbica em `4(X − x₁)(X − x₂)(X − x₃)`, com `x₃ = λ²/4 − x₁ − x₂`;
   `o_terceiro_ponto_da_corda_esta_na_curva`.
2. ★★★★ O grupo: `curvaW g₂ g₃` é a curva de Weierstrass `Y² = X³ − (g₂/4)X − g₃/4` (`Y = y/2`) do
   Mathlib, cujos pontos formam grupo abeliano (`AddCommGroup`, associatividade pelo grupo de
   classes). `a_soma_e_a_corda`: a soma do grupo é a corda refletida; `o_dobro_e_a_tangente`: o
   dobro do grupo é exatamente a regra da tangente do Kimi.
3. ★★★★ O toro: `pontoDoToro` leva `z ∉ Λ` (com `℘′(z) ≠ 0`) a `(℘(z), ℘′(z)/2)`;
   `o_toro_e_periodico` (cai em `ℂ/Λ`), `o_oposto_no_toro` (`−z ↦ −P`),
   `o_dobro_no_toro_e_a_tangente_do_kimi`.

**Paredes, em teorema.**

* ★★★★ `o_x_nao_separa_z_de_menos_z`: `℘(−z) = ℘(z)`, mas os pontos são opostos e distintos: a
  abscissa lê o quadrado; quem separa é a derivada `℘′`.
* ★★★★ `o_zero_do_grupo_e_a_parede`: o zero do grupo é o ponto no infinito, e em todo ponto da rede
  `℘` não é contínua: o zero do toro cai na parede de Weierstrass.
* [OPEN] `AdicaoNoToro`: que o mapa do toro seja homomorfismo (o teorema de adição de `℘`) não
  está no Mathlib v4.31 nem é derivado aqui; `a_adicao_no_toro_e_a_formula_da_corda` mostra que
  ela é exatamente a fórmula clássica `℘(z + w) = λ²/4 − ℘(z) − ℘(w)`. O isomorfismo `ℂ/Λ ≅ E`
  segue condicional a ela.

`AFronteira` segue [OPEN] e não se move com este módulo.
-/

namespace TGLExt.ALeiDeGrupoDaCurvaDoTraco

open TGLExt.OTracoEACurvaEliptica TGLExt.ATangenteDaCubica TGLExt.ATangenteDoTracoElitico
open WeierstrassCurve.Affine

/-! ## 1. A corda -/

/-- A reta de inclinação `λ` pelo ponto `(x₁, y₁)`. -/
def retaDaCorda (lam x₁ y₁ X : ℂ) : ℂ := lam * (X - x₁) + y₁

/-- A abscissa residual da corda. -/
noncomputable def terceiroXDaCorda (lam x₁ x₂ : ℂ) : ℂ := lam ^ 2 / 4 - x₁ - x₂

/-- ★★★★ A CORDA CORTA EM TRÊS: com `y₂ = y₁ + λ(x₂ − x₁)` e `x₁ ≠ x₂`, a cúbica menos o quadrado
da reta é `4(X − x₁)(X − x₂)(X − x₃)`. -/
theorem a_corda_corta_em_tres (g₂ g₃ x₁ y₁ x₂ y₂ lam X : ℂ) (hx : x₁ ≠ x₂)
    (h₁ : y₁ ^ 2 = 4 * x₁ ^ 3 - g₂ * x₁ - g₃) (h₂ : y₂ ^ 2 = 4 * x₂ ^ 3 - g₂ * x₂ - g₃)
    (hl : y₂ = y₁ + lam * (x₂ - x₁)) :
    4 * X ^ 3 - g₂ * X - g₃ - retaDaCorda lam x₁ y₁ X ^ 2 =
      4 * (X - x₁) * (X - x₂) * (X - terceiroXDaCorda lam x₁ x₂) := by
  have hd : x₂ - x₁ ≠ 0 := sub_ne_zero.mpr (Ne.symm hx)
  subst hl
  refine mul_left_cancel₀ hd ?_
  simp only [retaDaCorda, terceiroXDaCorda]
  linear_combination (X - x₂) * h₁ - (X - x₁) * h₂

/-- ★★★★ O terceiro ponto da corda está na curva. -/
theorem o_terceiro_ponto_da_corda_esta_na_curva (g₂ g₃ x₁ y₁ x₂ y₂ lam : ℂ) (hx : x₁ ≠ x₂)
    (h₁ : y₁ ^ 2 = 4 * x₁ ^ 3 - g₂ * x₁ - g₃) (h₂ : y₂ ^ 2 = 4 * x₂ ^ 3 - g₂ * x₂ - g₃)
    (hl : y₂ = y₁ + lam * (x₂ - x₁)) :
    retaDaCorda lam x₁ y₁ (terceiroXDaCorda lam x₁ x₂) ^ 2 =
      4 * terceiroXDaCorda lam x₁ x₂ ^ 3 - g₂ * terceiroXDaCorda lam x₁ x₂ - g₃ := by
  have h := a_corda_corta_em_tres g₂ g₃ x₁ y₁ x₂ y₂ lam (terceiroXDaCorda lam x₁ x₂) hx h₁ h₂ hl
  rw [sub_self, mul_zero] at h
  linear_combination -h

/-! ## 2. O grupo -/

/-- A curva de Weierstrass do Mathlib para `y² = 4x³ − g₂x − g₃`, na ordenada `Y = y/2`. -/
noncomputable def curvaW (g₂ g₃ : ℂ) : WeierstrassCurve ℂ := ⟨0, 0, 0, -g₂ / 4, -g₃ / 4⟩

theorem equacao_sse (g₂ g₃ x y : ℂ) :
    (curvaW g₂ g₃).toAffine.Equation x (y / 2) ↔ y ^ 2 = 4 * x ^ 3 - g₂ * x - g₃ := by
  rw [equation_iff]
  simp only [curvaW]
  constructor
  · intro h
    linear_combination 4 * h
  · intro h
    linear_combination h / 4

theorem nao_singular (g₂ g₃ x y : ℂ) (h : y ^ 2 = 4 * x ^ 3 - g₂ * x - g₃) (hy : y ≠ 0) :
    (curvaW g₂ g₃).toAffine.Nonsingular x (y / 2) := by
  rw [nonsingular_iff']
  refine ⟨(equacao_sse g₂ g₃ x y).mpr h, Or.inr ?_⟩
  simp only [curvaW]
  intro h0
  apply hy
  linear_combination h0

/-- O ponto do grupo dado por `(x, y)` na cúbica, com `y ≠ 0`. -/
noncomputable def ponto (g₂ g₃ x y : ℂ) (h : y ^ 2 = 4 * x ^ 3 - g₂ * x - g₃) (hy : y ≠ 0) :
    (curvaW g₂ g₃).toAffine.Point :=
  .some x (y / 2) (nao_singular g₂ g₃ x y h hy)

/-- ★★★★ O GRUPO: os pontos da curva formam grupo abeliano; o zero é o ponto no infinito e o
oposto de `(x, y)` é `(x, −y)`. -/
theorem os_pontos_formam_grupo (g₂ g₃ : ℂ) (P Q R : (curvaW g₂ g₃).toAffine.Point) :
    P + Q + R = P + (Q + R) ∧ P + Q = Q + P ∧ P + 0 = P ∧ P + -P = 0 :=
  ⟨add_assoc P Q R, add_comm P Q, add_zero P, add_neg_cancel P⟩

theorem o_oposto_e_o_reflexo (g₂ g₃ x y : ℂ) (h : y ^ 2 = 4 * x ^ 3 - g₂ * x - g₃) (hy : y ≠ 0) :
    -ponto g₂ g₃ x y h hy =
      ponto g₂ g₃ x (-y) (by rw [neg_sq]; exact h) (neg_ne_zero.mpr hy) := by
  rw [ponto, ponto, Point.neg_some, Point.some.injEq]
  refine ⟨rfl, ?_⟩
  simp only [negY, curvaW]
  ring

/-- ★★★★ A SOMA É A CORDA: para `x₁ ≠ x₂`, a soma do grupo é o terceiro ponto da corda refletido,
`(x₃, −ℓ(x₃))`, com `λ = (y₂ − y₁)/(x₂ − x₁)`. -/
theorem a_soma_e_a_corda (g₂ g₃ x₁ y₁ x₂ y₂ : ℂ) (h₁ : y₁ ^ 2 = 4 * x₁ ^ 3 - g₂ * x₁ - g₃)
    (h₂ : y₂ ^ 2 = 4 * x₂ ^ 3 - g₂ * x₂ - g₃) (hy₁ : y₁ ≠ 0) (hy₂ : y₂ ≠ 0) (hx : x₁ ≠ x₂) :
    ∃ h, ponto g₂ g₃ x₁ y₁ h₁ hy₁ + ponto g₂ g₃ x₂ y₂ h₂ hy₂ =
      .some (terceiroXDaCorda ((y₂ - y₁) / (x₂ - x₁)) x₁ x₂)
        (-retaDaCorda ((y₂ - y₁) / (x₂ - x₁)) x₁ y₁
          (terceiroXDaCorda ((y₂ - y₁) / (x₂ - x₁)) x₁ x₂) / 2) h := by
  have hd : x₁ - x₂ ≠ 0 := sub_ne_zero.mpr hx
  have hd' : x₂ - x₁ ≠ 0 := sub_ne_zero.mpr (Ne.symm hx)
  unfold ponto
  rw [Point.add_of_X_ne hx]
  refine ⟨?_, ?_⟩
  · have e1 : (curvaW g₂ g₃).toAffine.addX x₁ x₂
        ((curvaW g₂ g₃).toAffine.slope x₁ x₂ (y₁ / 2) (y₂ / 2)) =
        terceiroXDaCorda ((y₂ - y₁) / (x₂ - x₁)) x₁ x₂ := by
      rw [slope_of_X_ne hx]
      simp only [addX, curvaW, terceiroXDaCorda]
      field_simp
      ring
    have e2 : (curvaW g₂ g₃).toAffine.addY x₁ x₂ (y₁ / 2)
        ((curvaW g₂ g₃).toAffine.slope x₁ x₂ (y₁ / 2) (y₂ / 2)) =
        -retaDaCorda ((y₂ - y₁) / (x₂ - x₁)) x₁ y₁
          (terceiroXDaCorda ((y₂ - y₁) / (x₂ - x₁)) x₁ x₂) / 2 := by
      rw [slope_of_X_ne hx]
      simp only [addY, negY, negAddY, addX, curvaW, retaDaCorda, terceiroXDaCorda]
      field_simp
      ring
    have hn := nonsingular_add (nao_singular g₂ g₃ x₁ y₁ h₁ hy₁) (nao_singular g₂ g₃ x₂ y₂ h₂ hy₂)
      (fun hxy => hx hxy.1)
    rw [e1, e2] at hn
    exact hn
  · simp only [Point.some.injEq]
    rw [slope_of_X_ne hx]
    constructor
    · simp only [addX, curvaW, terceiroXDaCorda]
      field_simp
      ring
    · simp only [addY, negY, negAddY, addX, curvaW, retaDaCorda, terceiroXDaCorda]
      field_simp
      ring

/-- ★★★★ O DOBRO É A TANGENTE: o dobro do grupo é o ponto da tangente do Kimi refletido,
`(terceiroX, −retaTangente(terceiroX))`. -/
theorem o_dobro_e_a_tangente (g₂ g₃ x y : ℂ) (h : y ^ 2 = 4 * x ^ 3 - g₂ * x - g₃) (hy : y ≠ 0) :
    ∃ h', ponto g₂ g₃ x y h hy + ponto g₂ g₃ x y h hy =
      .some (terceiroX g₂ x y) (-retaTangente g₂ x y (terceiroX g₂ x y) / 2) h' := by
  have hY : y / 2 ≠ (curvaW g₂ g₃).toAffine.negY x (y / 2) := by
    simp only [negY, curvaW]
    intro h0
    apply hy
    linear_combination h0
  have hsl : (curvaW g₂ g₃).toAffine.slope x x (y / 2) (y / 2) =
      inclinacao g₂ x y / 2 := by
    rw [slope_of_Y_ne rfl hY]
    simp only [negY, curvaW]
    rw [show y / 2 - (-(y / 2) - 0 * x - 0) = y by ring]
    simp only [inclinacao]
    field_simp
    ring
  have e1 : (curvaW g₂ g₃).toAffine.addX x x
      ((curvaW g₂ g₃).toAffine.slope x x (y / 2) (y / 2)) = terceiroX g₂ x y := by
    rw [hsl]
    simp only [addX, curvaW, terceiroX]
    ring
  have e2 : (curvaW g₂ g₃).toAffine.addY x x (y / 2)
      ((curvaW g₂ g₃).toAffine.slope x x (y / 2) (y / 2)) =
      -retaTangente g₂ x y (terceiroX g₂ x y) / 2 := by
    rw [hsl]
    simp only [addY, negY, negAddY, addX, curvaW, retaTangente, terceiroX]
    ring
  unfold ponto
  rw [Point.add_self_of_Y_ne hY]
  have hn := nonsingular_add (nao_singular g₂ g₃ x y h hy) (nao_singular g₂ g₃ x y h hy)
    (fun hxy => hY hxy.2)
  rw [e1, e2] at hn
  refine ⟨hn, ?_⟩
  simp only [Point.some.injEq]
  exact ⟨e1, e2⟩

/-! ## 3. O toro -/

/-- O ponto do toro: `z ↦ (℘(z), ℘′(z)/2)` na curva do traço, para `z ∉ Λ` e `℘′(z) ≠ 0`. -/
noncomputable def pontoDoToro {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0) :
    (curvaW (curva β hβ h0).g₂ (curva β hβ h0).g₃).toAffine.Point :=
  ponto _ _ _ _ (a_curva_de_dentro_e_cubica hβ h0 z hz) hy

/-- ★★★★ O TORO É PERIÓDICO: `z` e `z + l` (`l ∈ Λ`) dão o mesmo ponto: o mapa cai em `ℂ/Λ`. -/
theorem o_toro_e_periodico {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ)
    (l : (curva β hβ h0).lattice)
    (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0)
    (hz' : z + l ∉ (curva β hβ h0).lattice)
    (hy' : (curva β hβ h0).derivWeierstrassP (z + l) ≠ 0) :
    pontoDoToro hβ h0 (z + l) hz' hy' = pontoDoToro hβ h0 z hz hy := by
  simp only [pontoDoToro, ponto, Point.some.injEq]
  exact ⟨(curva β hβ h0).weierstrassP_add_coe z l,
    by rw [(curva β hβ h0).derivWeierstrassP_add_coe z l]⟩

/-- ★★★★ O OPOSTO NO TORO: `−z` vai no oposto do ponto de `z`. -/
theorem o_oposto_no_toro {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0)
    (hz' : -z ∉ (curva β hβ h0).lattice)
    (hy' : (curva β hβ h0).derivWeierstrassP (-z) ≠ 0) :
    pontoDoToro hβ h0 (-z) hz' hy' = -pontoDoToro hβ h0 z hz hy := by
  rw [pontoDoToro, pontoDoToro, ponto, ponto, Point.neg_some, Point.some.injEq]
  refine ⟨(curva β hβ h0).weierstrassP_neg z, ?_⟩
  simp only [negY, curvaW]
  rw [(curva β hβ h0).derivWeierstrassP_neg z]
  ring

/-- ★★★★ O DOBRO NO TORO É A TANGENTE DO KIMI: o dobro do ponto de `z` é o
`dobroPelaTangente` de `ATangenteDoTracoElitico`. -/
theorem o_dobro_no_toro_e_a_tangente_do_kimi {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0) :
    ∃ h', pontoDoToro hβ h0 z hz hy + pontoDoToro hβ h0 z hz hy =
      .some (dobroPelaTangente hβ h0 z).1 ((dobroPelaTangente hβ h0 z).2 / 2) h' := by
  obtain ⟨h', e⟩ := o_dobro_e_a_tangente _ _ _ _ (a_curva_de_dentro_e_cubica hβ h0 z hz) hy
  refine ⟨?_, ?_⟩
  · simpa only [dobroPelaTangente, residualDaCurva, neg_div] using h'
  · rw [pontoDoToro, e]
    simp only [dobroPelaTangente, residualDaCurva, neg_div]

/-- PAREDE. A ABSCISSA NÃO SEPARA `z` DE `−z`: `℘(−z) = ℘(z)`, mas os pontos são opostos e, com
`℘′(z) ≠ 0`, distintos. Quem separa é a derivada. -/
theorem o_x_nao_separa_z_de_menos_z {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) (z : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0)
    (hz' : -z ∉ (curva β hβ h0).lattice)
    (hy' : (curva β hβ h0).derivWeierstrassP (-z) ≠ 0) :
    (curva β hβ h0).weierstrassP (-z) = (curva β hβ h0).weierstrassP z ∧
    pontoDoToro hβ h0 (-z) hz' hy' ≠ pontoDoToro hβ h0 z hz hy := by
  refine ⟨(curva β hβ h0).weierstrassP_neg z, fun he => hy ?_⟩
  simp only [pontoDoToro, ponto, Point.some.injEq] at he
  rw [(curva β hβ h0).derivWeierstrassP_neg z] at he
  linear_combination -he.2

/-- PAREDE. O ZERO DO GRUPO É A PAREDE: o zero é o ponto no infinito, nenhum ponto afim; e em todo
ponto da rede (onde o toro tem o seu zero) `℘` não é contínua. -/
theorem o_zero_do_grupo_e_a_parede {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) :
    (∀ (x y : ℂ) (h : (curvaW (curva β hβ h0).g₂ (curva β hβ h0).g₃).toAffine.Nonsingular x y),
      (0 : (curvaW (curva β hβ h0).g₂ (curva β hβ h0).g₃).toAffine.Point) ≠ .some x y h) ∧
    ∀ l ∈ (curva β hβ h0).lattice, ¬ ContinuousAt (curva β hβ h0).weierstrassP l :=
  ⟨(fun _ _ _ h => by cases h), fun l hl =>
    (curva β hβ h0).not_continuousAt_weierstrassP l hl⟩

/-- [OPEN] A ADIÇÃO NO TORO: o mapa do toro é homomorfismo onde está definido. É o teorema de
adição de `℘`; não está no Mathlib v4.31 e não é derivado aqui. -/
def AdicaoNoToro {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) : Prop :=
  ∀ (z w : ℂ) (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0)
    (hw : w ∉ (curva β hβ h0).lattice) (hyw : (curva β hβ h0).derivWeierstrassP w ≠ 0)
    (hzw : z + w ∉ (curva β hβ h0).lattice)
    (hyzw : (curva β hβ h0).derivWeierstrassP (z + w) ≠ 0),
    pontoDoToro hβ h0 (z + w) hzw hyzw = pontoDoToro hβ h0 z hz hy + pontoDoToro hβ h0 w hw hyw

/-- A adição no toro é exatamente a fórmula clássica da corda:
`℘(z + w) = λ²/4 − ℘(z) − ℘(w)`, com `λ = (℘′(w) − ℘′(z))/(℘(w) − ℘(z))`. -/
theorem a_adicao_no_toro_e_a_formula_da_corda {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0)
    (hA : AdicaoNoToro hβ h0) (z w : ℂ)
    (hz : z ∉ (curva β hβ h0).lattice) (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0)
    (hw : w ∉ (curva β hβ h0).lattice) (hyw : (curva β hβ h0).derivWeierstrassP w ≠ 0)
    (hzw : z + w ∉ (curva β hβ h0).lattice)
    (hyzw : (curva β hβ h0).derivWeierstrassP (z + w) ≠ 0)
    (hx : (curva β hβ h0).weierstrassP z ≠ (curva β hβ h0).weierstrassP w) :
    (curva β hβ h0).weierstrassP (z + w) =
      terceiroXDaCorda (((curva β hβ h0).derivWeierstrassP w -
          (curva β hβ h0).derivWeierstrassP z) /
        ((curva β hβ h0).weierstrassP w - (curva β hβ h0).weierstrassP z))
        ((curva β hβ h0).weierstrassP z) ((curva β hβ h0).weierstrassP w) := by
  have e := hA z w hz hy hw hyw hzw hyzw
  obtain ⟨h, hs⟩ := a_soma_e_a_corda _ _ _ _ _ _ (a_curva_de_dentro_e_cubica hβ h0 z hz)
    (a_curva_de_dentro_e_cubica hβ h0 w hw) hy hyw hx
  unfold pontoDoToro at e
  rw [hs] at e
  simp only [ponto, Point.some.injEq] at e
  exact e.1

/-- ★★★★ SÍNTESE: A LEI DE GRUPO DA CURVA DO TRAÇO. A corda corta a cúbica em três; os pontos
formam grupo abeliano cuja soma é a corda refletida e cujo dobro é a tangente do Kimi; o toro cai
em `ℂ/Λ`, leva o oposto no oposto e o dobro na tangente; a abscissa não separa `z` de `−z`; o zero
do grupo está na parede de `℘`. A adição no toro (`AdicaoNoToro`) segue [OPEN]. -/
theorem a_lei_de_grupo_da_curva_do_traco {β : ℝ} (hβ : β < 1) (h0 : β ≠ 0) :
    (∀ P Q R : (curvaW (curva β hβ h0).g₂ (curva β hβ h0).g₃).toAffine.Point,
      P + Q + R = P + (Q + R) ∧ P + Q = Q + P ∧ P + 0 = P ∧ P + -P = 0) ∧
    (∀ (z : ℂ) (hz : z ∉ (curva β hβ h0).lattice)
      (hy : (curva β hβ h0).derivWeierstrassP z ≠ 0),
      ∃ h', pontoDoToro hβ h0 z hz hy + pontoDoToro hβ h0 z hz hy =
        .some (dobroPelaTangente hβ h0 z).1 ((dobroPelaTangente hβ h0 z).2 / 2) h') ∧
    (∀ l ∈ (curva β hβ h0).lattice, ¬ ContinuousAt (curva β hβ h0).weierstrassP l) :=
  ⟨os_pontos_formam_grupo _ _, o_dobro_no_toro_e_a_tangente_do_kimi hβ h0,
    (o_zero_do_grupo_e_a_parede hβ h0).2⟩

end TGLExt.ALeiDeGrupoDaCurvaDoTraco
