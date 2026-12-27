import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Analysis.Complex.RealDeriv
import Mathlib.Analysis.Calculus.FDeriv.Symmetric
import Mathlib.Analysis.Calculus.FDeriv.Mul

/-!
# A fase local e a luz

Leitura [ONTO]: a luz é o preço da liberdade de fase local. O texto «Haja Luz» (Dia I) faz o
gesto de Weyl: exigir que a fase `α` do campo `ψ` seja livre ponto a ponto obriga a existir um
campo `A` que absorve o gradiente da fase; esse campo não pode ter massa, e o seu invariante
mínimo é `F = dA`. Este módulo tipa os três passos com derivadas de verdade (Mathlib), num
espaço real normado `E` qualquer (o espaço-tempo, sem métrica para estas três afirmações).

* `fase α y = exp(−i α(y))`.
* ★★★ `a_derivada_covariante_carrega_a_fase`: com `ψ' = fase α · ψ` e `A' = A − (1/e)·dα`,
  `D'ψ' = fase α · Dψ`, onde `Dψ(v) = dψ(v) − i e A(v) ψ`. O termo ilegítimo `−i dα ψ` é
  absorvido.
* ★★★ `o_campo_nao_ve_a_fase`: `F(A)(u, w) = dA(u)(w) − dA(w)(u)` não muda sob
  `A ↦ A − (1/e)·dα` (a segunda derivada de `α` é simétrica: `second_derivative_symmetric`).
* ★★★ `a_massa_da_luz_e_zero`: se `m²·B(A − dα, A − dα) = m²·B(A, A)` para toda fase `α`
  (com `B` simétrica e algum covetor `u` com `B(u, u) ≠ 0`), então `m = 0`. O termo de massa
  não é invariante porque `A` sofre um deslocamento, não uma rotação.

O que NÃO está aqui: a contagem das duas polarizações e o cone (ver `ABirefringenciaDoVacuo`);
a quantização; a dinâmica `−¼ F²` como única Lagrangiana quadrática de segunda ordem (não
tipada). Que este `A` seja o fóton da natureza é leitura. `AFronteira` segue [OPEN]. Sem sorry,
sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.AFaseLocalEALuz

open Complex

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- A fase local: `exp(−i α(y))`. -/
noncomputable def fase (α : E → ℝ) (y : E) : ℂ := Complex.exp (-Complex.I * (α y : ℂ))

theorem fase_tem_derivada (α : E → ℝ) (α' : E →L[ℝ] ℝ) (x : E) (hα : HasFDerivAt α α' x) :
    HasFDerivAt (fase α) (fase α x • ((-Complex.I) • (Complex.ofRealCLM.comp α'))) x := by
  have h1 : HasFDerivAt (fun y => ((α y : ℝ) : ℂ)) (Complex.ofRealCLM.comp α') x :=
    Complex.ofRealCLM.hasFDerivAt.comp x hα
  have h2 := (h1.const_mul (-Complex.I)).cexp
  exact h2

/-- ★★★ A DERIVADA COVARIANTE CARREGA A FASE: `D'ψ' = fase · Dψ`. -/
theorem a_derivada_covariante_carrega_a_fase (ψ : E → ℂ) (ψ' : E →L[ℝ] ℂ) (α : E → ℝ)
    (α' : E →L[ℝ] ℝ) (x : E) (hψ : HasFDerivAt ψ ψ' x) (hα : HasFDerivAt α α' x)
    (e : ℝ) (he : e ≠ 0) (Ax : E →L[ℝ] ℝ) (v : E) :
    fderiv ℝ (fun y => fase α y * ψ y) x v
        - Complex.I * e * ((Ax v - (1 / e) * α' v : ℝ) : ℂ) * (fase α x * ψ x)
      = fase α x * (ψ' v - Complex.I * e * (Ax v : ℂ) * ψ x) := by
  have hprod : HasFDerivAt (fun y => fase α y * ψ y) _ x :=
    (fase_tem_derivada α α' x hα).mul hψ
  rw [hprod.fderiv]
  simp only [add_apply, smul_apply, ContinuousLinearMap.comp_apply, Complex.ofRealCLM_apply,
    smul_eq_mul]
  have he' : (e : ℂ) ≠ 0 := Complex.ofReal_ne_zero.mpr he
  have hee : (e : ℂ) * (1 / (e : ℂ)) = 1 := by field_simp
  push_cast
  linear_combination (Complex.I * (α' v : ℂ) * fase α x * ψ x) * hee

/-- O campo `F(u, w) = dA(u)(w) − dA(w)(u)` de uma derivada `dA`. -/
noncomputable def campo (dA : E →L[ℝ] E →L[ℝ] ℝ) (u w : E) : ℝ := dA u w - dA w u

/-- ★★★ O CAMPO NÃO VÊ A FASE: com `A' = A − (1/e)·dα`, a derivada de `A'` é
    `dA − (1/e)·d²α` e o campo é o mesmo. -/
theorem o_campo_nao_ve_a_fase (A : E → E →L[ℝ] ℝ) (dA : E →L[ℝ] E →L[ℝ] ℝ) (α : E → ℝ)
    (α' : E → E →L[ℝ] ℝ) (α'' : E →L[ℝ] E →L[ℝ] ℝ) (x : E) (e : ℝ)
    (hA : HasFDerivAt A dA x) (hα1 : ∀ y, HasFDerivAt α (α' y) y)
    (hα2 : HasFDerivAt α' α'' x) :
    HasFDerivAt (fun y => A y - (1 / e) • α' y) (dA - (1 / e) • α'') x ∧
      ∀ u w, campo (dA - (1 / e) • α'') u w = campo dA u w := by
  refine ⟨hA.sub (hα2.const_smul (1 / e)), fun u w => ?_⟩
  have hs := second_derivative_symmetric hα1 hα2 u w
  simp only [campo, sub_apply, smul_apply, smul_eq_mul,
    hs]
  ring

/-- ★★★ A MASSA DA LUZ É ZERO: um termo de massa `m²·B(A, A)` invariante sob toda fase local
    obriga `m = 0`. -/
theorem a_massa_da_luz_e_zero (B : (E →L[ℝ] ℝ) →ₗ[ℝ] (E →L[ℝ] ℝ) →ₗ[ℝ] ℝ)
    (hB : ∀ p q, B p q = B q p) (u : E →L[ℝ] ℝ) (hu : B u u ≠ 0) (m : ℝ)
    (Ax : E →L[ℝ] ℝ) (x : E)
    (hinv : ∀ (α : E → ℝ) (α' : E →L[ℝ] ℝ), HasFDerivAt α α' x →
      m ^ 2 * B (Ax - α') (Ax - α') = m ^ 2 * B Ax Ax) : m = 0 := by
  have h1 := hinv u u u.hasFDerivAt
  have h2 := hinv (fun y => -u y) (-u) (u.hasFDerivAt.neg)
  simp only [map_sub, LinearMap.sub_apply, sub_neg_eq_add, map_add, LinearMap.add_apply,
    hB u Ax] at h1 h2
  have h3 : m ^ 2 * (2 * B u u) = 0 := by linarith
  have h4 : m ^ 2 = 0 := by
    rcases mul_eq_zero.mp h3 with h | h
    · exact h
    · exfalso; apply hu; linarith
  exact pow_eq_zero_iff (two_ne_zero) |>.mp h4

end TGLExt.AFaseLocalEALuz
