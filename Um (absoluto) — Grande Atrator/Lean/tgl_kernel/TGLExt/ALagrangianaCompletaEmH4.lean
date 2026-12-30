import TGLExt.ALagrangianaLisaEmH4

/-!
# A Lagrangiana lisa completa da TGL em H4

Leitura [INPUT]: que esta densidade é a Lagrangiana da teoria é entrada; os teoremas são sobre a
função assim montada. As constantes e os operadores (`κ`, `betatgl`, as massas, `O`, `K`, as
matrizes de Dirac, `V`) são campos livres de uma estrutura, e os valores dos campos e das suas
derivadas num ponto são variáveis independentes. Com `Ψ` em H4 = ℂ² ⊗ ℂ², moldura inversa `e` e
assinatura `(−,+,+,+)`:

`ℒ = ℒ_matéria + ℒ_campo + ℒ_grav + ℒ_modular`

* `LMateria = ψ̄(iγ^μD_μ − m)ψ − ¼F² − ½|Dφ|² − V(φ)`
* `LCampo = −¼Φ² − g^{μν}Re⟨∇_μΨ, ∇_νΨ⟩ − m_Ψ²|Ψ|² − betatgl·⟨Ψ, KΨ⟩`
* `LGrav = (1/(2κ²) − (1/6)·⟨Ψ, OΨ⟩)·R`
* `LModular = ℒ_ΛCDM·betatgl·(1+w)²/√((1+w)² + 4·betatgl²)`
* e a radicalização `g = √|ℒ_φ|` com o piso: `geometria = (ℒ_φᴴℒ_φ + betatgl²·1)^{1/4}`, em que
  `ℒ_φ = −(m_Ψ²·1 + (R/6)·O + betatgl·K)` é o operador que a Lagrangiana do campo lê em `Ψ`.
  Ela é função da Lagrangiana, não uma parcela dela.

Teoremas:
* ★★★★ `as_quatro_propriedades`: para `betatgl > 0`, o termo modular é real-analítico, vale `0`,
  tem derivada `0` e curvatura `1/betatgl` em `w = −1`, e para `w ≠ −1` dista de `|1+w|` no
  máximo `2·betatgl²/|1+w|`.
  ★★★ `o_piso_sai_da_curvatura`: na família `(1+w)²/√((1+w)²+s²)`, com `s > 0`, a curvatura em
  `w = −1` é `1/betatgl` se e só se `s = 2·betatgl`. Leitura [INPUT]: a família e a curvatura
  pedida são entradas.
* ★★★★ `a_lagrangiana_completa_e_lisa`, ★★★ `a_densidade_completa_e_lisa`, ★★★★ `a_geometria_e_lisa`.
* ★★★★ `o_coeficiente_de_ricci` (com `|Ψ| = 1` e `‖O‖ < 3/κ²`), ★★★ `o_coeficiente_sem_normalizar`
  (enquanto `‖O‖·|Ψ|² < 3/κ²`).
* ★★★★ `a_distancia_a_bruta`: a lisa difere da bruta por no máximo `|ℒ_ΛCDM|·betatgl²`.
* ★★★ `em_de_sitter_puro`, `o_calibre`, `a_mesma_assinatura`; ★★★★ `a_lagrangiana_da_TGL_em_H4`.

PAREDES: `a_bruta_tem_ponta`; `com_gradiente_a_tensao_some` (se `∂_μΨ_ν` é simétrico em `μ` e `ν`,
como quando `Ψ_ν` é um gradiente, `Φ = 0`); o corte `‖O‖ < 3/κ²` é hipótese
(`H4_nao_da_o_corte`).

`R` entra como campo próprio: a sua expressão pela métrica e a variação em `g_{μν}` não são tipadas
aqui. `AFronteira` não é tocada. Sem sorry, sem axiom.
-/

set_option autoImplicit false
set_option linter.unusedSectionVars false

namespace TGLExt.ALagrangianaCompletaEmH4

open Matrix Filter Topology
open TGLExt.ASuavizacaoPeloPiso TGLExt.ARaizQuartaLisa TGLExt.ALagrangianaLisaEmH4
open scoped ComplexOrder MatrixOrder Matrix.Norms.L2Operator ContDiff

/-! ## 1. O termo modular: as quatro propriedades ao mesmo tempo -/

/-- `(1+w)²/√((1+w)² + (2·betatgl)²)`. -/
noncomputable def modular (betatgl w : ℝ) : ℝ := psi (2 * betatgl) w

theorem a_distancia_ao_modulo {betatgl : ℝ} (hb : 0 < betatgl) (w : ℝ) :
    0 ≤ |1 + w| - modular betatgl w ∧ |1 + w| - modular betatgl w ≤ betatgl ∧
      |1 + w| * (|1 + w| - modular betatgl w) ≤ 2 * betatgl ^ 2 := by
  have h2 : 0 < 2 * betatgl := by positivity
  set x := 1 + w with hx
  set r := raizComPiso (2 * betatgl) x with hr
  have hr0 : 0 < r := raizComPiso_pos h2 x
  have hsq : r ^ 2 = |x| ^ 2 + (2 * betatgl) ^ 2 := by rw [sq_abs]; exact raizComPiso_sq x
  have hle : |x| ≤ r := o_modulo_fica_abaixo x
  have ha := abs_nonneg x
  have e : |x| - modular betatgl w = |x| * (r - |x|) / r := by
    change |x| - x ^ 2 / r = _
    rw [← sq_abs]
    field_simp
  have hrb : 2 * betatgl ≤ r := by nlinarith
  have hd : 0 ≤ r - |x| := sub_nonneg.mpr hle
  -- `(r − |x|)(r + |x|) = 4·betatgl²`
  have hp : (r - |x|) * (r + |x|) = 4 * betatgl ^ 2 := by nlinarith
  rw [e]
  refine ⟨by positivity, ?_, ?_⟩
  · rw [div_le_iff₀ hr0]
    nlinarith [mul_nonneg hd (sub_nonneg.mpr hle), mul_nonneg ha hd]
  · rw [← mul_div_assoc, div_le_iff₀ hr0]
    nlinarith [mul_nonneg ha hd, mul_nonneg (mul_nonneg ha hd) hd, mul_nonneg ha (sub_nonneg.mpr hle)]

/-- ★★★★ AS QUATRO PROPRIEDADES JUNTAS: para `betatgl > 0`, real-analítica; valor `0`, derivada
    `0` e curvatura `1/betatgl` em `w = −1`; e para `w ≠ −1` dista de `|1+w|` no máximo
    `2·betatgl²/|1+w|`. -/
theorem as_quatro_propriedades {betatgl : ℝ} (hb : 0 < betatgl) :
    ContDiff ℝ ω (modular betatgl) ∧ modular betatgl (-1) = 0 ∧
      deriv (modular betatgl) (-1) = 0 ∧ deriv (deriv (modular betatgl)) (-1) = 1 / betatgl ∧
      ∀ w, w ≠ -1 → |(|1 + w| - modular betatgl w)| ≤ 2 * betatgl ^ 2 / |1 + w| := by
  have h2 : 0 < 2 * betatgl := by positivity
  obtain ⟨h, h0, h1, hs, -⟩ := a_suavizacao_que_recupera_o_modulo h2
  refine ⟨h, h0, h1, ?_, fun w hw => ?_⟩
  · change deriv (deriv (psi (2 * betatgl))) (-1) = _
    rw [hs]
    field_simp
  · obtain ⟨a, -, c⟩ := a_distancia_ao_modulo hb w
    have hx : 0 < |1 + w| := abs_pos.mpr fun h => hw (by linarith)
    rw [abs_of_nonneg a, le_div_iff₀ hx, mul_comm]
    exact c

/-- ★★★ NA FAMÍLIA `(1+w)²/√((1+w)²+s²)`, com `betatgl > 0` e `s > 0`, a curvatura em `w = −1` é
    `1/betatgl` se e só se `s = 2·betatgl`. -/
theorem o_piso_sai_da_curvatura {betatgl s : ℝ} (hb : 0 < betatgl) (hs : 0 < s) :
    deriv (deriv (psi s)) (-1) = 1 / betatgl ↔ s = 2 * betatgl := by
  rw [(a_suavizacao_que_recupera_o_modulo hs).2.2.2.1, div_eq_div_iff hs.ne' hb.ne']
  constructor <;> intro h <;> linarith

/-! ## 2. Os campos num ponto -/

/-- Os índices do espaço de Hilbert do Psibit. -/
abbrev H4 : Type := Bool × Bool

/-- A métrica de Minkowski `(−, +, +, +)`. -/
def eta : Matrix (Fin 4) (Fin 4) ℝ := diagonal ![-1, 1, 1, 1]

/-- Os valores dos campos e das suas derivadas num ponto do espaço-tempo. `N` é o número de
    componentes do campo de calibre e `d` o do escalar de Higgs. -/
structure Campos (N d : ℕ) where
  /-- a moldura inversa `e^μ_a` -/
  e : Matrix (Fin 4) (Fin 4) ℝ
  /-- o escalar de Ricci -/
  R : ℝ
  /-- `ℒ_ΛCDM` -/
  lcdm : ℝ
  /-- a equação de estado efetiva `w` -/
  w : ℝ
  /-- o campo de fronteira `Ψ`, em H4 -/
  Psi : H4 → ℂ
  /-- `∇_μ Ψ` -/
  dPsi : Fin 4 → H4 → ℂ
  /-- `∂_μ Ψ_ν`, do potencial luminodinâmico -/
  A : Fin 4 → Fin 4 → ℝ
  /-- o espinor da matéria -/
  chi : Fin 4 → ℂ
  /-- `D_μ` do espinor -/
  dchi : Fin 4 → Fin 4 → ℂ
  /-- a curvatura do campo de calibre -/
  F : Fin N → Fin 4 → Fin 4 → ℝ
  /-- o escalar de Higgs -/
  h : Fin d → ℝ
  /-- `D_μ` do Higgs -/
  dh : Fin 4 → Fin d → ℝ

/-- As constantes e os operadores fixos da ação. -/
structure Acao (d : ℕ) where
  /-- a constante gravitacional, `κ² = 8πG` -/
  kappa : ℝ
  /-- o acoplamento da TGL -/
  betatgl : ℝ
  /-- a massa do campo de fronteira -/
  mPsi : ℝ
  /-- a massa do espinor -/
  mchi : ℝ
  /-- o operador limitado que lê `|Ψ|²` -/
  O : Matrix H4 H4 ℂ
  /-- o gerador modular da fronteira -/
  K : Matrix H4 H4 ℂ
  /-- as matrizes de Dirac -/
  gam : Fin 4 → Matrix (Fin 4) (Fin 4) ℂ
  /-- a matriz do conjugado de Dirac -/
  gam0 : Matrix (Fin 4) (Fin 4) ℂ
  /-- o potencial do Higgs -/
  V : (Fin d → ℝ) → ℝ

variable {N d : ℕ}

/-- A métrica inversa `g^{μν} = e^μ_a η^{ab} e^ν_b`. -/
def gInv (q : Campos N d) (μ ν : Fin 4) : ℝ := ∑ a, q.e μ a * eta a a * q.e ν a

/-- `√−g = 1/|det e|`. -/
noncomputable def raizG (q : Campos N d) : ℝ := |q.e.det|⁻¹

/-- `Re⟨u, v⟩` em H4. -/
def prod (u v : H4 → ℂ) : ℝ := ∑ i, (star (u i) * v i).re

/-- `Re⟨u, M u⟩`. -/
def media (M : Matrix H4 H4 ℂ) (u : H4 → ℂ) : ℝ := prod u (M *ᵥ u)

/-- `Φ_{μν} = ∂_μΨ_ν − ∂_νΨ_μ`. -/
def Phi (q : Campos N d) (μ ν : Fin 4) : ℝ := q.A μ ν - q.A ν μ

/-- `T_{μν} T^{μν}`. -/
def quadrado (q : Campos N d) (T : Fin 4 → Fin 4 → ℝ) : ℝ :=
  ∑ μ, ∑ ν, ∑ μ', ∑ ν', gInv q μ μ' * gInv q ν ν' * T μ ν * T μ' ν'

/-! ## 3. Os setores -/

/-- `ψ̄(iγ^μ D_μ − m)ψ − ¼F² − ½|Dφ|² − V(φ)`. -/
noncomputable def LMateria (a : Acao d) (q : Campos N d) : ℝ :=
  (star q.chi ⬝ᵥ (a.gam0 *ᵥ
      (∑ μ, ∑ b, ((q.e μ b : ℝ) : ℂ) • (Complex.I • (a.gam b *ᵥ q.dchi μ))
        - ((a.mchi : ℝ) : ℂ) • q.chi))).re
    - 1 / 4 * ∑ c, quadrado q (q.F c)
    - 1 / 2 * ∑ μ, ∑ ν, gInv q μ ν * ∑ j, q.dh μ j * q.dh ν j - a.V q.h

/-- `−¼Φ² − g^{μν}Re⟨∇_μΨ, ∇_νΨ⟩ − m²|Ψ|² − betatgl·⟨Ψ, KΨ⟩`. -/
noncomputable def LCampo (a : Acao d) (q : Campos N d) : ℝ :=
  -(1 / 4) * quadrado q (Phi q) - ∑ μ, ∑ ν, gInv q μ ν * prod (q.dPsi μ) (q.dPsi ν)
    - a.mPsi ^ 2 * prod q.Psi q.Psi - a.betatgl * media a.K q.Psi

/-- `R/(2κ²) − (1/6)·R·⟨Ψ, OΨ⟩`. -/
noncomputable def LGrav (a : Acao d) (q : Campos N d) : ℝ :=
  (1 / (2 * a.kappa ^ 2) - 1 / 6 * media a.O q.Psi) * q.R

/-- `ℒ_ΛCDM·betatgl·|1+w|`, com o módulo suavizado. -/
noncomputable def LModular (a : Acao d) (q : Campos N d) : ℝ :=
  q.lcdm * a.betatgl * modular a.betatgl q.w

/-- A LAGRANGIANA LISA COMPLETA EM H4. -/
noncomputable def lagrangiana (a : Acao d) (q : Campos N d) : ℝ :=
  LMateria a q + LCampo a q + LGrav a q + LModular a q

/-- A densidade `√−g·ℒ`. -/
noncomputable def densidade (a : Acao d) (q : Campos N d) : ℝ := raizG q * lagrangiana a q

/-- O operador da Lagrangiana do campo em H4: `ℒ_φ = −(m²·1 + (R/6)·O + betatgl·K)`. -/
noncomputable def operadorDoCampo (a : Acao d) (q : Campos N d) : Matrix H4 H4 ℂ :=
  -(((a.mPsi ^ 2 : ℝ) : ℂ) • (1 : Matrix H4 H4 ℂ) + ((q.R / 6 : ℝ) : ℂ) • a.O
    + ((a.betatgl : ℝ) : ℂ) • a.K)

/-- A radicalização `g = √|ℒ_φ|` com o piso: `(ℒ_φᴴℒ_φ + betatgl²·1)^{1/4}`. -/
noncomputable def geometria (a : Acao d) (q : Campos N d) : Matrix H4 H4 ℂ :=
  radicalizacao a.betatgl (operadorDoCampo a q)

/-- ★★ O operador é a parte da Lagrangiana que se lê em `Ψ`:
    `⟨Ψ, ℒ_φ Ψ⟩ = −m²|Ψ|² − (R/6)⟨Ψ, OΨ⟩ − betatgl·⟨Ψ, KΨ⟩`. -/
theorem o_operador_e_a_parte_lida (a : Acao d) (q : Campos N d) :
    media (operadorDoCampo a q) q.Psi
      = -(a.mPsi ^ 2 * prod q.Psi q.Psi) - q.R / 6 * media a.O q.Psi
        - a.betatgl * media a.K q.Psi := by
  simp only [media, prod, operadorDoCampo, neg_mulVec, add_mulVec, smul_mulVec, one_mulVec,
    Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Pi.neg_apply, Pi.add_apply, Pi.smul_apply, smul_eq_mul, Complex.mul_re,
    Complex.neg_re, Complex.neg_im, Complex.add_re, Complex.add_im, Complex.ofReal_re,
    Complex.ofReal_im, Complex.mul_im]
  ring

/-! ## 4. A lisura -/

/-- Campos `C^n` ao longo de `E`. -/
structure Liso {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] (n : WithTop ℕ∞)
    (q : E → Campos N d) : Prop where
  e : ∀ i j, ContDiff ℝ n fun x => (q x).e i j
  R : ContDiff ℝ n fun x => (q x).R
  lcdm : ContDiff ℝ n fun x => (q x).lcdm
  w : ContDiff ℝ n fun x => (q x).w
  Psi : ∀ i, ContDiff ℝ n fun x => (q x).Psi i
  dPsi : ∀ μ i, ContDiff ℝ n fun x => (q x).dPsi μ i
  A : ∀ μ ν, ContDiff ℝ n fun x => (q x).A μ ν
  chi : ∀ i, ContDiff ℝ n fun x => (q x).chi i
  dchi : ∀ μ i, ContDiff ℝ n fun x => (q x).dchi μ i
  F : ∀ c μ ν, ContDiff ℝ n fun x => (q x).F c μ ν
  h : ContDiff ℝ n fun x => (q x).h
  dh : ∀ μ j, ContDiff ℝ n fun x => (q x).dh μ j

section Lisura

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {n : WithTop ℕ∞}

theorem re_liso {f : E → ℂ} (hf : ContDiff ℝ n f) : ContDiff ℝ n fun x => (f x).re :=
  Complex.reCLM.contDiff.comp hf

theorem star_liso {f : E → ℂ} (hf : ContDiff ℝ n f) : ContDiff ℝ n fun x => star (f x) :=
  Complex.conjCLE.contDiff.comp hf

theorem ofReal_liso {f : E → ℝ} (hf : ContDiff ℝ n f) : ContDiff ℝ n fun x => ((f x : ℝ) : ℂ) :=
  Complex.ofRealCLM.contDiff.comp hf

theorem prod_liso {u v : E → H4 → ℂ} (hu : ∀ i, ContDiff ℝ n fun x => u x i)
    (hv : ∀ i, ContDiff ℝ n fun x => v x i) : ContDiff ℝ n fun x => prod (u x) (v x) :=
  ContDiff.sum fun i _ => re_liso ((star_liso (hu i)).mul (hv i))

theorem media_liso (M : Matrix H4 H4 ℂ) {u : E → H4 → ℂ} (hu : ∀ i, ContDiff ℝ n fun x => u x i) :
    ContDiff ℝ n fun x => media M (u x) :=
  prod_liso hu fun i => by
    simp only [mulVec, dotProduct]
    exact ContDiff.sum fun j _ => contDiff_const.mul (hu j)

theorem gInv_liso {q : E → Campos N d} (hq : Liso n q) (μ ν : Fin 4) :
    ContDiff ℝ n fun x => gInv (q x) μ ν :=
  ContDiff.sum fun a _ => ((hq.e μ a).mul contDiff_const).mul (hq.e ν a)

theorem quadrado_liso {q : E → Campos N d} (hq : Liso n q) {T : E → Fin 4 → Fin 4 → ℝ}
    (hT : ∀ μ ν, ContDiff ℝ n fun x => T x μ ν) :
    ContDiff ℝ n fun x => quadrado (q x) (T x) :=
  ContDiff.sum fun μ _ => ContDiff.sum fun ν _ => ContDiff.sum fun μ' _ => ContDiff.sum fun ν' _ =>
    (((gInv_liso hq μ μ').mul (gInv_liso hq ν ν')).mul (hT μ ν)).mul (hT μ' ν')

theorem materia_lisa (a : Acao d) (hV : ContDiff ℝ n a.V) {q : E → Campos N d} (hq : Liso n q) :
    ContDiff ℝ n fun x => LMateria a (q x) := by
  have h1 : ∀ i, ContDiff ℝ n fun x => ((∑ μ, ∑ b, (((q x).e μ b : ℝ) : ℂ)
      • (Complex.I • (a.gam b *ᵥ (q x).dchi μ)) - ((a.mchi : ℝ) : ℂ) • (q x).chi) : Fin 4 → ℂ) i := by
    intro i
    simp only [Pi.sub_apply, Finset.sum_apply, Pi.smul_apply, smul_eq_mul, mulVec, dotProduct]
    exact (ContDiff.sum fun μ _ => ContDiff.sum fun b _ => (ofReal_liso (hq.e μ b)).mul
      (contDiff_const.mul (ContDiff.sum fun j _ => contDiff_const.mul (hq.dchi μ j)))).sub
      (contDiff_const.mul (hq.chi i))
  refine (((re_liso (ContDiff.sum fun i _ => (star_liso (hq.chi i)).mul
    (ContDiff.sum fun j _ => contDiff_const.mul (h1 j)))).sub
    (contDiff_const.mul (ContDiff.sum fun c _ => quadrado_liso hq (hq.F c)))).sub
    (contDiff_const.mul (ContDiff.sum fun μ _ => ContDiff.sum fun ν _ => (gInv_liso hq μ ν).mul
      (ContDiff.sum fun j _ => (hq.dh μ j).mul (hq.dh ν j))))).sub (hV.comp hq.h)

theorem campo_liso (a : Acao d) {q : E → Campos N d} (hq : Liso n q) :
    ContDiff ℝ n fun x => LCampo a (q x) :=
  (((contDiff_const.mul (quadrado_liso hq fun μ ν => (hq.A μ ν).sub (hq.A ν μ))).sub
    (ContDiff.sum fun μ _ => ContDiff.sum fun ν _ => (gInv_liso hq μ ν).mul
      (prod_liso (hq.dPsi μ) (hq.dPsi ν)))).sub
    (contDiff_const.mul (prod_liso hq.Psi hq.Psi))).sub (contDiff_const.mul (media_liso a.K hq.Psi))

theorem grav_lisa (a : Acao d) {q : E → Campos N d} (hq : Liso n q) :
    ContDiff ℝ n fun x => LGrav a (q x) :=
  (contDiff_const.sub (contDiff_const.mul (media_liso a.O hq.Psi))).mul hq.R

theorem modular_lisa (a : Acao d) (hb : 0 < a.betatgl) {q : E → Campos N d} (hq : Liso n q) :
    ContDiff ℝ n fun x => LModular a (q x) :=
  (hq.lcdm.mul contDiff_const).mul
    (((as_quatro_propriedades hb).1.of_le le_top).comp hq.w)

/-- ★★★★ A LAGRANGIANA COMPLETA É LISA: com `betatgl > 0` e `V` de classe `C^n`, ao longo de campos
    `C^n` (também `n = ∞` e `n = ω`) ela é `C^n`. -/
theorem a_lagrangiana_completa_e_lisa (a : Acao d) (hb : 0 < a.betatgl) (hV : ContDiff ℝ n a.V)
    {q : E → Campos N d} (hq : Liso n q) : ContDiff ℝ n fun x => lagrangiana a (q x) :=
  (((materia_lisa a hV hq).add (campo_liso a hq)).add (grav_lisa a hq)).add (modular_lisa a hb hq)

/-- ★★★ E a densidade `√−g·ℒ` também, onde a moldura é invertível. -/
theorem a_densidade_completa_e_lisa (a : Acao d) (hb : 0 < a.betatgl) (hV : ContDiff ℝ n a.V)
    {q : E → Campos N d} (hq : Liso n q) (he : ∀ x, (q x).e.det ≠ 0) :
    ContDiff ℝ n fun x => densidade a (q x) := by
  have hdet : ContDiff ℝ n fun x => (q x).e.det := by
    simp only [det_apply']
    exact ContDiff.sum fun σ _ => contDiff_const.mul (contDiff_prod fun i _ => hq.e _ _)
  refine ContDiff.mul (contDiff_iff_contDiffAt.mpr fun x => ?_)
    (a_lagrangiana_completa_e_lisa a hb hV hq)
  have habs : ContDiffAt ℝ n (fun y : ℝ => |y|) (q x).e.det := by
    have h1 : (fun y : ℝ => |y|) = fun y => Real.sqrt (y ^ 2) :=
      funext fun y => (Real.sqrt_sq_eq_abs y).symm
    rw [h1]
    exact ContDiffAt.comp (g := Real.sqrt) _ (Real.contDiffAt_sqrt (pow_ne_zero 2 (he x)))
      (contDiff_id.pow 2).contDiffAt
  exact (ContDiffAt.comp (g := fun y : ℝ => |y|) x habs hdet.contDiffAt).inv
    (abs_ne_zero.mpr (he x))

/-- ★★★★ A GEOMETRIA `g = √|ℒ_φ|` É LISA E TEM PISO: para `betatgl > 0`, ao longo de campos `C^n`
    a radicalização é `C^n`, e em todo ponto `g ≥ √betatgl·1`. -/
theorem a_geometria_e_lisa (a : Acao d) (hb : 0 < a.betatgl) {q : E → Campos N d}
    (hq : Liso n q) : ContDiff ℝ n (fun x => geometria a (q x)) ∧
      ∀ x, (geometria a (q x) - ((Real.sqrt a.betatgl : ℝ) : ℂ) • 1).PosSemidef := by
  refine ⟨((a_radicalizacao_e_lisa hb).of_le le_top).comp ?_, fun x => o_piso_da_radicalizacao hb _⟩
  have h1 : ContDiff ℝ n fun x => ((((q x).R / 6 : ℝ)) : ℂ) • a.O :=
    (ofReal_liso (hq.R.div_const 6)).smul contDiff_const
  exact ((contDiff_const.add h1).add contDiff_const).neg

end Lisura

/-! ## 5. A gravidade fica positiva -/

/-- O estado puro de um vetor de H4: `|Ψ⟩⟨Ψ|`. -/
def puro (u : H4 → ℂ) : Matrix H4 H4 ℂ := vecMulVec u (star u)

/-- `⟨Ψ, OΨ⟩ = Tr(ρO)` com `ρ = |Ψ⟩⟨Ψ|`. -/
theorem a_media_e_a_leitura (M : Matrix H4 H4 ℂ) (u : H4 → ℂ) :
    media M u = leitura M (puro u) := by
  rw [leitura, puro, vecMulVec_mul, trace_vecMulVec, dotProduct_comm, ← dotProduct_mulVec]
  simp [media, prod, dotProduct, Complex.re_sum]

/-- Um vetor de norma um dá um estado. -/
theorem o_puro_e_estado {u : H4 → ℂ} (hu : prod u u = 1) : Estado (puro u) := by
  refine ⟨posSemidef_vecMulVec_self_star u, ?_⟩
  rw [puro, trace_vecMulVec, dotProduct_comm]
  refine Complex.ext ?_ ?_
  · rw [Complex.one_re, ← hu]
    simp [prod, dotProduct, Complex.re_sum]
  · rw [Complex.one_im]
    simp only [dotProduct, Complex.im_sum, Pi.star_apply, Complex.star_def, Complex.mul_im,
      Complex.conj_re, Complex.conj_im]
    exact Finset.sum_eq_zero fun i _ => by ring

/-- ★★★★ O COEFICIENTE DE RICCI É POSITIVO: com `κ > 0`, `O ≥ 0`, `‖O‖ < 3/κ²` e `|Ψ| = 1`, o
    coeficiente do escalar de Ricci na Lagrangiana é `F_eff` do estado puro de `Ψ`, é positivo, e
    não passa de `1/(2κ²)`. -/
theorem o_coeficiente_de_ricci (a : Acao d) (hκ : 0 < a.kappa) (hO : a.O.PosSemidef)
    (hc : ‖a.O‖ < 3 / a.kappa ^ 2) (q : Campos N d) (hq : prod q.Psi q.Psi = 1) :
    LGrav a q = fEff a.kappa a.O (puro q.Psi) * q.R ∧ 0 < fEff a.kappa a.O (puro q.Psi) ∧
      fEff a.kappa a.O (puro q.Psi) ≤ 1 / (2 * a.kappa ^ 2) := by
  refine ⟨by rw [LGrav, a_media_e_a_leitura, fEff],
    (o_corte_e_a_norma hκ hO).mpr hc _ (o_puro_e_estado hq), ?_⟩
  have := a_leitura_do_positivo hO (o_puro_e_estado hq).1
  unfold fEff
  linarith

/-- `⟨Ψ, OΨ⟩ ≤ ‖O‖·|Ψ|²`. -/
theorem a_cota_da_media {M : Matrix H4 H4 ℂ} (hM : M.IsHermitian) (u : H4 → ℂ) :
    media M u ≤ ‖M‖ * prod u u := by
  have h1 := a_leitura_pela_norma hM (posSemidef_vecMulVec_self_star u)
  have h2 : (trace (vecMulVec u (star u))).re = prod u u := by
    rw [trace_vecMulVec, dotProduct_comm]
    simp [prod, dotProduct, Complex.re_sum]
  rw [h2] at h1
  rw [a_media_e_a_leitura]
  exact h1

/-- ★★★ SEM NORMALIZAR `Ψ`: com `κ > 0` e `O` hermitiano, o coeficiente de Ricci é positivo
    enquanto `‖O‖·|Ψ|² < 3/κ²`. É a região aberta em que as variações livres de `Ψ` cabem. -/
theorem o_coeficiente_sem_normalizar (a : Acao d) (hκ : 0 < a.kappa) (hO : a.O.IsHermitian)
    (q : Campos N d) (hc : ‖a.O‖ * prod q.Psi q.Psi < 3 / a.kappa ^ 2) :
    0 < 1 / (2 * a.kappa ^ 2) - 1 / 6 * media a.O q.Psi := by
  have h1 := a_cota_da_media hO q.Psi
  have h2 : 1 / (2 * a.kappa ^ 2) = 1 / 6 * (3 / a.kappa ^ 2) := by field_simp; norm_num
  rw [h2]
  linarith

/-! ## 6. De Sitter, e a distância à Lagrangiana bruta -/

/-- A Lagrangiana bruta, com a ponta `|1+w|`. -/
noncomputable def lagrangianaBruta (a : Acao d) (q : Campos N d) : ℝ :=
  LMateria a q + LCampo a q + LGrav a q + q.lcdm * a.betatgl * |1 + q.w|

/-- ★★★★ A SUAVIZAÇÃO É DE SEGUNDA ORDEM: para `betatgl > 0`, em todo ponto a Lagrangiana lisa
    difere da bruta por no máximo `|ℒ_ΛCDM|·betatgl²`. -/
theorem a_distancia_a_bruta (a : Acao d) (hb : 0 < a.betatgl) (q : Campos N d) :
    |lagrangiana a q - lagrangianaBruta a q| ≤ |q.lcdm| * a.betatgl ^ 2 := by
  obtain ⟨h0, h1, -⟩ := a_distancia_ao_modulo hb q.w
  have e : lagrangiana a q - lagrangianaBruta a q
      = -(q.lcdm * (a.betatgl * (|1 + q.w| - modular a.betatgl q.w))) := by
    unfold lagrangiana lagrangianaBruta LModular
    ring
  rw [e, abs_neg, abs_mul, abs_of_nonneg (mul_nonneg hb.le h0), sq]
  exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h1 hb.le) (abs_nonneg _)

/-- ★★★ EM `w = −1`, para `betatgl > 0`, o termo modular é nulo, a lisa e a bruta são iguais, e a
    derivada da lisa em `w` é nula. -/
theorem em_de_sitter_puro (a : Acao d) (hb : 0 < a.betatgl) (q : Campos N d) (hw : q.w = -1) :
    LModular a q = 0 ∧ lagrangiana a q = lagrangianaBruta a q ∧
      HasDerivAt (fun w : ℝ => lagrangiana a { q with w := w }) 0 (-1) := by
  obtain ⟨hl, h0, h1, -, -⟩ := as_quatro_propriedades hb
  have hz : LModular a q = 0 := by rw [LModular, hw, h0, mul_zero]
  refine ⟨hz, ?_, ?_⟩
  · unfold lagrangiana lagrangianaBruta
    rw [hz, hw]
    simp
  · have hd := ((hl.differentiable (by simp)) (-1)).hasDerivAt
    rw [h1] at hd
    have h2 := (hd.const_mul (q.lcdm * a.betatgl)).const_add
      (LMateria a q + LCampo a q + LGrav a q)
    rw [mul_zero] at h2
    exact h2

/-- ★★★ PAREDE: para `betatgl > 0` e `ℒ_ΛCDM ≠ 0`, a bruta não é derivável em `w` no ponto
    `w = −1`. -/
theorem a_bruta_tem_ponta (a : Acao d) (hb : 0 < a.betatgl) (q : Campos N d) (hl : q.lcdm ≠ 0) :
    ¬ DifferentiableAt ℝ (fun w : ℝ => lagrangianaBruta a { q with w := w }) (-1) := by
  intro h
  refine o_modulo_nao_deriva_em_de_sitter ?_
  have h1 := (h.sub_const (LMateria a q + LCampo a q + LGrav a q)).const_mul
    (q.lcdm * a.betatgl)⁻¹
  refine h1.congr_of_eventuallyEq (Eventually.of_forall fun w => ?_)
  have hn : q.lcdm * a.betatgl ≠ 0 := mul_ne_zero hl hb.ne'
  change |1 + w| = (q.lcdm * a.betatgl)⁻¹ * (LMateria a q + LCampo a q + LGrav a q
    + q.lcdm * a.betatgl * |1 + w| - (LMateria a q + LCampo a q + LGrav a q))
  field_simp
  ring

/-! ## 7. O calibre luminodinâmico -/

/-- ★★★ O CALIBRE: somar a `∂_μΨ_ν` uma parcela simétrica em `μ` e `ν` (a derivada de um gradiente
    `∂_νλ` é uma Hessiana, simétrica) não muda a Lagrangiana. -/
theorem o_calibre (a : Acao d) (q : Campos N d) (S : Fin 4 → Fin 4 → ℝ) (hS : ∀ μ ν, S μ ν = S ν μ) :
    lagrangiana a { q with A := fun μ ν => q.A μ ν + S μ ν } = lagrangiana a q := by
  have h : Phi { q with A := fun μ ν => q.A μ ν + S μ ν } = Phi q := by
    funext μ ν
    simp only [Phi]
    rw [hS μ ν]
    ring
  unfold lagrangiana LCampo
  rw [h]
  rfl

/-- ★★ PAREDE: se `∂_μΨ_ν` é simétrico em `μ` e `ν`, como quando `Ψ_ν` é um gradiente, a tensão
    `Φ` é nula. -/
theorem com_gradiente_a_tensao_some (q : Campos N d) (hA : ∀ μ ν, q.A μ ν = q.A ν μ) :
    Phi q = 0 := by
  funext μ ν
  simp [Phi, hA μ ν]

/-! ## 8. O sinal cinético: uma só assinatura -/

/-- ★★★ A MESMA ASSINATURA: na moldura de repouso e com derivada só no tempo, `−g^{μν}∇Ψ*∇Ψ` e
    `−½g^{μν}Dφ·Dφ` da matéria são as duas não negativas. Com `+g^{μν}∇Ψ*∇Ψ` o campo de fronteira
    teria energia cinética de sinal oposto ao da matéria. -/
theorem a_mesma_assinatura (q : Campos N d) (he : q.e = 1) (hP : ∀ μ, μ ≠ 0 → q.dPsi μ = 0)
    (hh : ∀ μ, μ ≠ 0 → q.dh μ = 0) :
    -∑ μ, ∑ ν, gInv q μ ν * prod (q.dPsi μ) (q.dPsi ν) = prod (q.dPsi 0) (q.dPsi 0) ∧
      0 ≤ prod (q.dPsi 0) (q.dPsi 0) ∧
      -(1 / 2) * ∑ μ, ∑ ν, gInv q μ ν * ∑ j, q.dh μ j * q.dh ν j
        = 1 / 2 * ∑ j, q.dh 0 j ^ 2 ∧ 0 ≤ 1 / 2 * ∑ j, q.dh 0 j ^ 2 := by
  have g0 : gInv q 0 0 = -1 := by simp [gInv, he, eta, Matrix.one_apply]
  have p0 : ∀ u : H4 → ℂ, prod 0 u = 0 := fun u => by simp [prod]
  have p1 : ∀ u : H4 → ℂ, prod u 0 = 0 := fun u => by simp [prod]
  refine ⟨?_, ?_, ?_, by positivity⟩
  · simp [Fin.sum_univ_four, hP 1 (by decide), hP 2 (by decide), hP 3 (by decide), p0, p1, g0]
  · refine Finset.sum_nonneg fun i _ => ?_
    simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im]
    nlinarith [mul_self_nonneg (q.dPsi 0 i).re, mul_self_nonneg (q.dPsi 0 i).im]
  · simp [Fin.sum_univ_four, hh 1 (by decide), hh 2 (by decide), hh 3 (by decide), g0, sq]

/-! ## 9. A síntese -/

/-- ★★★★ A LAGRANGIANA LISA COMPLETA DA TGL EM H4. Com `betatgl > 0`, `κ > 0`, o potencial `V`
    real-analítico e o corte `0 ≤ O`, `‖O‖ < 3/κ²`, em todos os campos reais-analíticos com moldura
    invertível e `|Ψ| = 1`:
    a densidade `√−g·ℒ` e a geometria `g = √|ℒ_φ|` são real-analíticas; o coeficiente de Ricci é
    positivo; e a distância à Lagrangiana bruta é no máximo `|ℒ_ΛCDM|·betatgl²`. -/
theorem a_lagrangiana_da_TGL_em_H4 {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]
    (a : Acao d) (hκ : 0 < a.kappa) (hb : 0 < a.betatgl) (hV : ContDiff ℝ ω a.V)
    (hO : a.O.PosSemidef) (hc : ‖a.O‖ < 3 / a.kappa ^ 2) {q : E → Campos N d} (hq : Liso ω q)
    (he : ∀ x, (q x).e.det ≠ 0) (hn : ∀ x, prod (q x).Psi (q x).Psi = 1) :
    ContDiff ℝ ω (fun x => densidade a (q x)) ∧ ContDiff ℝ ω (fun x => geometria a (q x)) ∧
      (∀ x, 0 < fEff a.kappa a.O (puro (q x).Psi)) ∧
      ∀ x, |lagrangiana a (q x) - lagrangianaBruta a (q x)| ≤ |(q x).lcdm| * a.betatgl ^ 2 :=
  ⟨a_densidade_completa_e_lisa a hb hV hq he, (a_geometria_e_lisa a hb hq).1,
    fun x => (o_coeficiente_de_ricci a hκ hO hc (q x) (hn x)).2.1,
    fun x => a_distancia_a_bruta a hb (q x)⟩

end TGLExt.ALagrangianaCompletaEmH4
