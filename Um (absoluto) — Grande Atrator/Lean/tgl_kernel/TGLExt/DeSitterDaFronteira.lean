/-
  DE SITTER DA FRONTEIRA
  ======================
  Em `OVinculoDaFronteira`, o vácuo com `|Ψ| = 1` cumpre `G_{ij} = −Λ·g_{ij}` com
  `Λ = κ²/(1 − κ²/3)·(m² + betatgl·k)`, `k` o autovalor de `K` em `Ψ`. Aqui uma solução é exibida.

  * ★★ `ricci_de_sitter`, `einstein_de_sitter`: na métrica `g = diag(−1, e^{2Ht}, e^{2Ht}, e^{2Ht})`,
    `Ric = 3H²·g`, `R = 12H²`, `G = −3H²·g`.
  * ★★★★ `a_fronteira_expande_em_de_sitter`: `O = 1`, `V(0) = 0`, `K` hermitiana, `κ² ≠ 3`,
    `Ku = k·u`, `|u| = 1`, `A = 0` e `B = 0`. O campo parado em `u` sobre a métrica de taxa `H` é
    estacionário, em `Ψ` (na esfera) e em `g`, ⇔
      `3H² = κ²/(1 − κ²/3)·(m² + betatgl·k)`.
  * ★★★ `a_taxa_da_fronteira`: sem massa e com `κ² < 3`, uma taxa `H > 0` cumpre a condição ⇔ `k > 0`
    e `H = √(κ²·betatgl·k/(3(1 − κ²/3)))`.
  * ★★★ `a_parede_do_sinal`: sem massa e com `κ² < 3`, no autovalor `k < 0` nenhuma taxa `H` serve; em
    `k = 0` só `H = 0`, o espaço plano.

  Leitura [INPUT]: `K` é uma matriz hermitiana qualquer; que ela seja o gerador modular é entrada. Com
  `m = 0`, a constante é `κ²·betatgl·k/(1 − κ²/3)`, e a solução exibida é a métrica de de Sitter no
  fatiamento plano, em toda a carta ℝ⁴. O autovalor `k` e o valor de `κ` nas unidades de `Ψ` não
  saem daqui: nenhum número é previsto. [KNOWN]: a métrica de de Sitter e o seu tensor de Einstein.
  Sem sorry, sem hipótese nomeada nova. `AFronteira` não é tocada.
-/
import TGLExt.OVinculoDaFronteira

set_option autoImplicit false

namespace TGLExt.DeSitterDaFronteira

open Matrix MeasureTheory
open Set (univ mem_univ)
open scoped ContDiff
open ChatgptAudit
open TGLExt.AVariacaoDeRicciEDoVolume TGLExt.AVariacaoNaMetrica TGLExt.ALagrangianaCompletaEmH4
  TGLExt.AEquacaoDeEinsteinDaTGL TGLExt.OVinculoDaFronteira
open TGLExt.ACurvaturaLidaEmPsi (base)
open TGLExt.AEquacaoDoCampoDaFronteira (comPsi)

variable {N m : ℕ}

/-! ## 1. A métrica, a conexão e a curvatura -/

/-- `e^{2Ht}`, com `t = x⁰`. -/
noncomputable def fator (H : ℝ) (x : Coordinate4) : ℝ := Real.exp (2 * H * x 0)

theorem fator_pos (H : ℝ) (x : Coordinate4) : 0 < fator H x := Real.exp_pos _

/-- A métrica de de Sitter no fatiamento plano, assinatura `(−,+,+,+)`. -/
noncomputable def deSitter (H : ℝ) : TensorField4 := fun x =>
  diagonal ![-1, fator H x, fator H x, fator H x]

theorem inversa_deSitter (H : ℝ) (x : Coordinate4) :
    inversa (deSitter H) x = diagonal ![-1, (fator H x)⁻¹, (fator H x)⁻¹, (fator H x)⁻¹] := by
  have hA := (fator_pos H x).ne'
  refine Matrix.inv_eq_left_inv ?_
  rw [deSitter, diagonal_mul_diagonal, ← diagonal_one]
  congr 1
  funext i
  fin_cases i <;> simp [hA]

/-- `∂_i(b·e^{2Ht} + c)`. -/
theorem parcial_fator (H b c : ℝ) (x : Coordinate4) (i : Fin 4) :
    coordinatePartial (fun y => b * fator H y + c) x i = if i = 0 then 2 * H * (b * fator H x) else 0 := by
  have h0 : HasFDerivAt (fun y : Coordinate4 => 2 * H * y 0)
      ((2 * H) • ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin 4 => ℝ) 0) x :=
    (hasFDerivAt_apply 0 x).const_mul _
  have hd := ((h0.exp).const_mul b).add_const c
  unfold coordinatePartial fator
  rw [hd.fderiv]
  simp only [_root_.smul_apply, ContinuousLinearMap.proj_apply, smul_eq_mul]
  by_cases hi : i = 0
  · subst hi
    simp
    ring
  · rw [if_neg hi, Pi.single_apply, if_neg (Ne.symm hi)]
    ring

/-- A parte da métrica que leva o fator, e a que não leva. -/
def indE (p q : Fin 4) : ℝ := if p = q ∧ p ≠ 0 then 1 else 0
def ind0 (p q : Fin 4) : ℝ := if p = q ∧ p = 0 then -1 else 0

theorem deSitter_apply (H : ℝ) (y : Coordinate4) (p q : Fin 4) :
    deSitter H y p q = indE p q * fator H y + ind0 p q := by
  fin_cases p <;> fin_cases q <;> simp [deSitter, indE, ind0]

theorem jato_deSitter (H : ℝ) (x : Coordinate4) (i p q : Fin 4) :
    tensorFieldJet (deSitter H) x i p q = if i = 0 then 2 * H * (indE p q * fator H x) else 0 := by
  show coordinatePartial (fun y => deSitter H y p q) x i = _
  rw [show (fun y => deSitter H y p q) = fun y => indE p q * fator H y + ind0 p q from
    funext fun y => deSitter_apply H y p q, parcial_fator]

/-- Os coeficientes da conexão: `Γ^p_{jq} = H·α + H·β·e^{2Ht}`. -/
def coefA (j p q : Fin 4) : ℝ := if p ≠ 0 ∧ ((j = 0 ∧ p = q) ∨ (q = 0 ∧ j = p)) then 1 else 0
def coefB (j p q : Fin 4) : ℝ := if p = 0 ∧ j = q ∧ q ≠ 0 then 1 else 0

theorem gama_deSitter (H : ℝ) (y : Coordinate4) (j p q : Fin 4) :
    lc (deSitter H) y j p q = (H * coefB j p q) * fator H y + H * coefA j p q := by
  have hA := (fator_pos H y).ne'
  unfold lc leviCivitaField leviCivitaJet lowerChristoffelJet
  rw [inversa_deSitter, diagonal_mul]
  simp only [jato_deSitter]
  fin_cases j <;> fin_cases p <;> fin_cases q <;> simp [coefA, coefB, indE] <;> field_simp

/-- A conexão e o seu jato num ponto. -/
def conexaoM (H A : ℝ) (i : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of fun p q => (H * coefB i p q) * A + H * coefA i p q
def jatoM (H A : ℝ) (i j : Fin 4) : Matrix (Fin 4) (Fin 4) ℝ :=
  Matrix.of fun p q => if i = 0 then 2 * H * ((H * coefB j p q) * A) else 0

theorem conexao_deSitter (H : ℝ) (x : Coordinate4) :
    lc (deSitter H) x = conexaoM H (fator H x) := by
  funext i
  ext p q
  rw [gama_deSitter]
  rfl

theorem jato_da_conexao (H : ℝ) (x : Coordinate4) :
    connectionFirstJet (lc (deSitter H)) x = jatoM H (fator H x) := by
  funext i j
  ext p q
  show coordinatePartial (fun y => lc (deSitter H) y j p q) x i = _
  rw [show (fun y => lc (deSitter H) y j p q) = _ from funext fun y => gama_deSitter H y j p q,
    parcial_fator]
  rfl

theorem ricci_algebra (H A : ℝ) (b j : Fin 4) :
    ∑ a, (jatoM H A a j - jatoM H A j a + conexaoM H A a * conexaoM H A j
      - conexaoM H A j * conexaoM H A a) a b
      = diagonal ![-(3 * H ^ 2), 3 * H ^ 2 * A, 3 * H ^ 2 * A, 3 * H ^ 2 * A] b j := by
  fin_cases b <;> fin_cases j <;>
    simp [Fin.sum_univ_four, Matrix.mul_apply, conexaoM, jatoM, coefA, coefB]
  all_goals ring

/-- ★★ `Ric = 3H²·g`. -/
theorem ricci_de_sitter (H : ℝ) (x : Coordinate4) :
    coordinateRicci (lc (deSitter H)) x = (3 * H ^ 2) • deSitter H x := by
  ext b j
  have h := ricci_algebra H (fator H x) b j
  rw [← jato_da_conexao, ← conexao_deSitter] at h
  refine h.trans ?_
  fin_cases b <;> fin_cases j <;> simp [deSitter]

/-- ★★ `R = 12H²`. -/
theorem escalar_de_sitter (H : ℝ) (x : Coordinate4) : escalar (deSitter H) x = 12 * H ^ 2 := by
  have hA := (fator_pos H x).ne'
  unfold escalar coordinateScalarCurvature
  rw [ricci_de_sitter, inversa_deSitter]
  simp [Fin.sum_univ_four, deSitter]
  field_simp
  ring

/-- ★★ `G = −3H²·g`. -/
theorem einstein_de_sitter (H : ℝ) (x : Coordinate4) :
    einstein (deSitter H) x = -(3 * H ^ 2) • deSitter H x := by
  have : einstein (deSitter H) x = coordinateRicci (lc (deSitter H)) x
      - (escalar (deSitter H) x / 2) • deSitter H x := rfl
  rw [this, ricci_de_sitter, escalar_de_sitter]
  module

/-! ## 2. Os campos parados em `u` sobre de Sitter -/

/-- A fronteira parada em `u`, sobre a métrica de taxa `H`: os outros setores são nulos, `w = −1`, e o
    escalar `R` do campo é o da métrica. -/
noncomputable def parada (N m : ℕ) (H : ℝ) (u : H4 → ℂ) (x : Coordinate4) : Campos N m where
  e := diagonal ![1, Real.exp (-(H * x 0)), Real.exp (-(H * x 0)), Real.exp (-(H * x 0))]
  R := escalar (deSitter H) x
  lcdm := 0
  w := -1
  Psi := u
  dPsi := 0
  A := 0
  chi := 0
  dchi := 0
  F := 0
  h := 0
  dh := 0

theorem parada_det (H : ℝ) (u : H4 → ℂ) (x : Coordinate4) : (parada N m H u x).e.det ≠ 0 := by
  simp [parada, det_diagonal, Fin.prod_univ_four, Real.exp_ne_zero]

theorem parada_lisa (H : ℝ) (u : H4 → ℂ) : Liso ∞ (parada N m H u) where
  e := fun i j => by
    have h : ContDiff ℝ ∞ fun x : Coordinate4 => Real.exp (-(H * x 0)) :=
      ((contDiff_const.mul (contDiff_apply ℝ ℝ 0)).neg).exp
    fin_cases i <;> fin_cases j <;> simp [parada, h, contDiff_const]
  R := by simp only [parada, escalar_de_sitter]; exact contDiff_const
  lcdm := contDiff_const
  w := contDiff_const
  Psi := fun _ => contDiff_const
  dPsi := fun _ _ => contDiff_const
  A := fun _ _ => contDiff_const
  chi := fun _ => contDiff_const
  dchi := fun _ _ => contDiff_const
  F := fun _ _ _ => contDiff_const
  h := contDiff_const
  dh := fun _ _ => contDiff_const

theorem a_metrica_da_parada (H : ℝ) (u : H4 → ℂ) :
    deSitter H = metricaDe fun y => (parada N m H u y).e := by
  funext x
  have h1 : Real.exp (-(H * x 0)) * Real.exp (-(H * x 0)) * fator H x = 1 := by
    rw [fator, ← Real.exp_add, ← Real.exp_add, ← Real.exp_zero]
    congr 1
    ring
  refine (Matrix.inv_eq_left_inv ?_).symm
  simp only [parada, eta, diagonal_transpose, deSitter, diagonal_mul_diagonal, ← diagonal_one]
  congr 1
  funext i
  fin_cases i <;> simp <;> linarith

/-- ★★★★ A FRONTEIRA EXPANDE EM DE SITTER: com `O = 1`, `V(0) = 0`, `Ku = k·u` e `|u| = 1`, a fronteira
    parada em `u` sobre a métrica de taxa `H` é estacionária, em `Ψ` na esfera e em `g`, ⇔
    `3H² = κ²/(1 − κ²/3)·(m² + betatgl·k)`. -/
theorem a_fronteira_expande_em_de_sitter {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hκ3 : a.kappa ^ 2 ≠ 3) (hV : ContDiff ℝ ∞ a.V) (hV0 : a.V 0 = 0) (hO : a.O = 1)
    (hK : a.K.IsHermitian) {u : H4 → ℂ} (hu : prod u u = 1) {k : ℝ} (hk : a.K *ᵥ u = k • u) (H : ℝ) :
    (EstacionarioNaEsfera (fun Phi' x => densidade a (comPsi base (parada N m H u) Phi' x))
        (fun _ => u) ∧
      Estacionaria (fun x => rigidez a 0 (parada N m H u x)) (fun x => resto a 0 (parada N m H u x))
        (deSitter H)) ↔
      3 * H ^ 2 = a.kappa ^ 2 / (1 - a.kappa ^ 2 / 3) * (a.mPsi ^ 2 + a.betatgl * k) := by
  have hm : media a.K u = k := by
    change AEquacaoDoCampoDaFronteira.forma u (a.K *ᵥ u) = k
    rw [hk, map_smul, AEquacaoDoCampoDaFronteira.forma_apply, hu, smul_eq_mul, mul_one]
  rw [o_vacuo_com_vinculo (B := fun _ => 0) hb hκ hκ3 hV hO hK contDiff_const (parada_lisa H u)
    (parada_det H u) (a_metrica_da_parada (N := N) (m := m) H u) hu (fun _ => rfl) (fun _ => rfl)
    (fun _ _ => rfl) (fun x => by ext i j; simp [Phi, parada]) (fun _ => rfl) (fun _ => hV0)
    (fun _ => rfl), hm]
  simp only [einstein_de_sitter, hk, true_and]
  constructor
  · intro h
    have h1 := congrFun (congrFun (h 0) 0) 0
    simp [deSitter] at h1
    linarith
  · intro h x
    rw [h]

/-- ★★★ A TAXA DA FRONTEIRA: sem massa e com `κ² < 3`, a taxa `H > 0` serve ⇔ `k > 0` e
    `H = √(κ²·betatgl·k/(3(1 − κ²/3)))`. -/
theorem a_taxa_da_fronteira {κ betatgl k H : ℝ} (hκ : 0 < κ) (hκ3 : κ ^ 2 < 3) (hb : 0 < betatgl)
    (hH : 0 < H) :
    3 * H ^ 2 = κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k) ↔
      0 < k ∧ H = √(κ ^ 2 * betatgl * k / (3 * (1 - κ ^ 2 / 3))) := by
  have h1 : 0 < 1 - κ ^ 2 / 3 := by linarith
  have h2 : 0 < κ ^ 2 / (1 - κ ^ 2 / 3) := div_pos (pow_pos hκ 2) h1
  have e : κ ^ 2 * betatgl * k / (3 * (1 - κ ^ 2 / 3))
      = κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k) / 3 := by
    field_simp
    ring
  rw [e]
  constructor
  · intro h
    have hp : 0 < κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k) := h ▸ by positivity
    refine ⟨?_, ?_⟩
    · have h3 := (mul_pos_iff_of_pos_left h2).mp hp
      rw [zero_pow two_ne_zero, zero_add] at h3
      exact (mul_pos_iff_of_pos_left hb).mp h3
    · rw [← h, mul_div_cancel_left₀ _ three_ne_zero, Real.sqrt_sq hH.le]
  · rintro ⟨hk, h⟩
    rw [h, Real.sq_sqrt (by positivity)]
    ring

/-- ★★★ A PAREDE DO SINAL: sem massa e com `κ² < 3`, no autovalor negativo nenhuma taxa serve, e em `k = 0`
    só serve `H = 0`, o espaço plano. -/
theorem a_parede_do_sinal {κ betatgl : ℝ} (hκ : 0 < κ) (hκ3 : κ ^ 2 < 3) (hb : 0 < betatgl) :
    (∀ k < 0, ∀ H : ℝ, 3 * H ^ 2 ≠ κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k)) ∧
      ∀ H : ℝ, 3 * H ^ 2 = κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * 0) ↔ H = 0 := by
  have h1 : 0 < 1 - κ ^ 2 / 3 := by linarith
  have h2 : 0 < κ ^ 2 / (1 - κ ^ 2 / 3) := div_pos (pow_pos hκ 2) h1
  refine ⟨fun k hk H h => ?_, fun H => by simp⟩
  have h3 : κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k) < 0 := by
    rw [zero_pow two_ne_zero, zero_add]
    exact mul_neg_of_pos_of_neg h2 (mul_neg_of_pos_of_neg hb hk)
  nlinarith [sq_nonneg H]

end TGLExt.DeSitterDaFronteira
