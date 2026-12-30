/-
  A EQUAÇÃO DE EINSTEIN DA TGL
  ============================
  A Lagrangiana lisa completa em H4, variada NA MÉTRICA, com `R` = escalar de Ricci da própria
  métrica. Leitura [INPUT]: que esta densidade é a Lagrangiana da teoria é entrada. Os campos `q` e
  as suas derivadas são funções dadas do ponto, que não mudam com a métrica; `ℒ_ΛCDM = A·R + B` é
  hipótese, com `A` e `B` funções do ponto; o espinor está desligado.

  * ★★ `a_densidade_e_a_mesma`: com a moldura invertível, `R` lido da métrica, `ℒ_ΛCDM = A·R + B` e o
    espinor desligado, `√−g·ℒ` de `ALagrangianaCompletaEmH4` é `√|g|·(F·R + ℓ(g⁻¹))`.
  * ★★★★ `a_equacao_de_einstein_da_TGL`: a métrica torna a ação estacionária ⇔ em todo ponto
      `F·G_{ij} + g_{ij}□F − ∇_i∇_jF = ½·T_{ij}`,
      `F = 1/(2κ²) − (1/6)⟨Ψ, OΨ⟩ + A·betatgl·ψ(w)`,
    com `T` = calibre + Higgs + `Φ` + `Ψ` + modular, cada um escrito. `A` é o quanto de `R` há dentro
    de `ℒ_ΛCDM = A·R + B`: com `A = 0`, `F = 1/(2κ²) − (1/6)⟨Ψ, OΨ⟩`; com `A = 1/(2κ²)` o termo
    modular também pesa na rigidez. Em `w = −1` os dois casos coincidem
    (`em_de_sitter_o_modular_nao_pesa`). Hipóteses: `betatgl > 0`, `V`, `A`, `B` e os campos lisos,
    e `g` em `Metrica`.
  * ★★★★ `einstein_com_G_efetivo`: com `A = 0`, onde `⟨Ψ, OΨ⟩ = o` é constante e `κ²·o ≠ 3`, a
    equação é a de Einstein, `G_{ij} = κ²/(1 − κ²·o/3)·T_{ij}`: com `κ² = 8πG`, o acoplamento é
    `G/(1 − 2κ²ξ·o)`, com `ξ = 1/6`.
  * ★★★ `o_vacuo_da_fronteira`: com `A = 0`, `⟨Ψ, OΨ⟩ = o` constante, `κ²·o ≠ 3`, `dPsi = 0`, `F = 0`,
    `dh = 0` e `Φ = 0`, a métrica é estacionária ⇔ `G_{ij} = −Λ·g_{ij}`, com
    `Λ = κ²·U/(1 − κ²·o/3)` e `U = V + m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩ − B·betatgl·ψ(w)` calculados em
    cada ponto. Que `Λ` seja constante não é enunciado.

  PAREDE ★★★★ `so_o_G_efetivo_sse_a_hessiana_e_nula`: num ponto em que a equação vale,
  `F·G = ½·T` (Einstein só com o acoplamento efetivo) vale ⇔ `∇_i∇_jF = 0` nesse ponto. Com `F` variável o termo `g□F − ∇∇F` não pode ser omitido, e
  `a_parede_do_termo_omitido` dá o caso concreto: espaço plano, `O = 1`, `Ψ = x¹·e₀`.

  Fora daqui, dito às claras: o setor do espinor lê a moldura, e não só a métrica, e a variação dele não
  é tipada; `|Ψ| = 1` como vínculo traria um multiplicador. [KNOWN]: a forma da equação é a das teorias
  escalar-tensoriais. Sem sorry, sem hipótese nomeada nova. `AFronteira` não é tocada.
-/
import TGLExt.AVariacaoNaMetrica
import TGLExt.AEquacaoDoCampoDaFronteira

set_option autoImplicit false

namespace TGLExt.AEquacaoDeEinsteinDaTGL

open Matrix MeasureTheory Filter Topology
open Set (univ mem_univ)
open scoped ContDiff
open ChatgptAudit ChatgptAudit.CurvedConnection ChatgptAudit.MetricVariation
open TGLExt.AVariacaoDeRicciEDoVolume TGLExt.AVariacaoNaMetrica TGLExt.ALagrangianaCompletaEmH4

variable {N d : ℕ}

/-! ## 1. A métrica da moldura -/

/-- `g = (e·η·eᵀ)⁻¹`. -/
noncomputable def metricaDe (e : TensorField4) : TensorField4 := fun x => (e x * eta * (e x)ᵀ)⁻¹

theorem eta_det : eta.det = -1 := by
  simp [eta, det_diagonal, Fin.prod_univ_four]

theorem a_inversa_da_moldura (q : Campos N d) (μ ν : Fin 4) :
    gInv q μ ν = (q.e * eta * q.eᵀ) μ ν := by
  have h : ∀ a, (q.e * eta) μ a = q.e μ a * eta a a := fun a => by
    simp only [eta, Matrix.mul_diagonal, Matrix.diagonal_apply_eq]
  rw [Matrix.mul_apply]
  simp only [gInv, h, Matrix.transpose_apply]

theorem det_da_moldura (e : Tensor4) : (e * eta * eᵀ).det = -e.det ^ 2 := by
  rw [det_mul, det_mul, det_transpose, eta_det]; ring

theorem inversa_da_metricaDe {e : TensorField4} (he : ∀ x, (e x).det ≠ 0) (x : Coordinate4) :
    inversa (metricaDe e) x = e x * eta * (e x)ᵀ := by
  refine nonsing_inv_nonsing_inv _ (isUnit_iff_ne_zero.mpr ?_)
  rw [det_da_moldura]
  exact neg_ne_zero.mpr (pow_ne_zero 2 (he x))

/-- ★ Uma moldura lisa e invertível dá uma métrica lisa, simétrica e não degenerada. -/
theorem a_metrica_da_moldura {e : TensorField4} (hl : SmoothMatrixOn univ e)
    (he : ∀ x, (e x).det ≠ 0) : Metrica (metricaDe e) := by
  have hη : SmoothMatrixOn univ (fun _ : Coordinate4 => eta) := fun _ _ => contDiffOn_const
  have hG := SmoothMatrixOn.mul univ _ _ (SmoothMatrixOn.mul univ _ _ hl hη)
    (SmoothMatrixOn.transpose univ _ hl)
  have hd : ∀ x, (e x * eta * (e x)ᵀ).det ≠ 0 := fun x => by
    rw [det_da_moldura]; exact neg_ne_zero.mpr (pow_ne_zero 2 (he x))
  refine ⟨?_, fun x => ?_, fun x => ?_⟩
  · have h1 := (det_liso hG).inv fun x _ => hd x
    have h2 := adj_lisa hG
    intro i j
    simpa only [metricaDe, Matrix.inv_def, Ring.inverse_eq_inv', Matrix.smul_apply, smul_eq_mul]
      using h1.mul (h2 i j)
  · have hηt : etaᵀ = eta := diagonal_transpose _
    rw [metricaDe, transpose_nonsing_inv, transpose_mul, transpose_mul, transpose_transpose, hηt,
      mul_assoc]
  · rw [metricaDe, det_nonsing_inv]
    exact (isUnit_iff_ne_zero.mpr (hd x)).ringInverse.ne_zero

/-- ★★ `√|det g| = 1/|det e|`: o volume da métrica é o da moldura. -/
theorem o_volume_da_moldura {e : TensorField4} (x : Coordinate4) :
    raiz (metricaDe e) x = |(e x).det|⁻¹ := by
  rw [raiz, metricaDe, det_nonsing_inv, det_da_moldura, Ring.inverse_eq_inv', abs_inv, abs_neg,
    abs_pow, Real.sqrt_inv, Real.sqrt_sq (abs_nonneg _)]

/-! ## 2. Os setores que leem a métrica pela inversa -/

/-- `G^{μμ'}G^{νν'}T_{μν}T_{μ'ν'}`. -/
def quad (G T : Entradas) : ℝ := ∑ μ, ∑ ν, ∑ μ', ∑ ν', G μ μ' * G ν ν' * T μ ν * T μ' ν'

/-- `F = 1/(2κ²) − (1/6)⟨Ψ, OΨ⟩ + A·betatgl·ψ(w)`. -/
noncomputable def rigidez (a : Acao d) (A : ℝ) (q : Campos N d) : ℝ :=
  1 / (2 * a.kappa ^ 2) - 1 / 6 * media a.O q.Psi + A * (a.betatgl * modular a.betatgl q.w)

/-- O que na Lagrangiana não tem derivada segunda da métrica, como função de `g⁻¹`. -/
noncomputable def resto (a : Acao d) (B : ℝ) (q : Campos N d) (G : Entradas) : ℝ :=
  -(1 / 4) * ∑ c, quad G (q.F c) - 1 / 2 * ∑ μ, ∑ ν, G μ ν * ∑ j, q.dh μ j * q.dh ν j - a.V q.h
    - 1 / 4 * quad G (Phi q) - ∑ μ, ∑ ν, G μ ν * prod (q.dPsi μ) (q.dPsi ν)
    - a.mPsi ^ 2 * prod q.Psi q.Psi - a.betatgl * media a.K q.Psi
    + B * (a.betatgl * modular a.betatgl q.w)

/-- ★★ A Lagrangiana completa, com o espinor desligado e `ℒ_ΛCDM = A·R + B`, é `F·R + ℓ(g⁻¹)`. -/
theorem a_lagrangiana_na_metrica (a : Acao d) (A B : ℝ) (q : Campos N d) (hχ : q.chi = 0)
    (hL : q.lcdm = A * q.R + B) :
    lagrangiana a q = rigidez a A q * q.R + resto a B q (gInv q) := by
  have h0 : ∀ v : Fin 4 → ℂ, (star q.chi ⬝ᵥ v).re = 0 := fun v => by simp [hχ]
  simp only [lagrangiana, LMateria, LCampo, LGrav, LModular, rigidez, resto, h0, hL, quad, quadrado]
  ring

/-- ★★ A DENSIDADE É A MESMA: na métrica da moldura, com `R` o escalar de Ricci dela. -/
theorem a_densidade_e_a_mesma (a : Acao d) (A B : Coordinate4 → ℝ) (q : Coordinate4 → Campos N d)
    (he : ∀ x, (q x).e.det ≠ 0) (hχ : ∀ x, (q x).chi = 0)
    (hL : ∀ x, (q x).lcdm = A x * (q x).R + B x)
    (hR : ∀ x, (q x).R = escalar (metricaDe fun y => (q y).e) x) (x : Coordinate4) :
    densidade a (q x) = dens (fun y => rigidez a (A y) (q y)) (fun y => resto a (B y) (q y))
      (metricaDe fun y => (q y).e) x := by
  have hG : gInv (q x) = fun i j => inversa (metricaDe fun y => (q y).e) x i j := by
    funext i j
    rw [a_inversa_da_moldura, inversa_da_metricaDe (e := fun y => (q y).e) he x]
  rw [densidade, a_lagrangiana_na_metrica a (A x) (B x) (q x) (hχ x) (hL x), dens,
    o_volume_da_moldura, raizG, hR x, hG]

/-! ## 3. O gradiente em `g⁻¹` e o tensor de energia -/

/-- `∑ G^{νν'}(T_{αν}T_{βν'} + T_{να}T_{ν'β})`: para `T` antissimétrico é `2·T_{αν}T_β{}^ν`. -/
def tensao (G T : Entradas) : Tensor4 :=
  fun α β => ∑ ν, ∑ ν', G ν ν' * (T α ν * T β ν' + T ν α * T ν' β)

theorem tensao_antissimetrica (G T : Entradas) (hT : ∀ μ ν, T μ ν = -T ν μ) (α β : Fin 4) :
    tensao G T α β = 2 * ∑ ν, ∑ ν', G ν ν' * (T α ν * T β ν') := by
  simp only [tensao, Finset.mul_sum]
  refine Finset.sum_congr rfl fun ν _ => Finset.sum_congr rfl fun ν' _ => ?_
  rw [hT ν α, hT ν' β]; ring

theorem tensao_simetrica {G T : Entradas} (hG : ∀ μ ν, G μ ν = G ν μ) :
    (tensao G T)ᵀ = tensao G T := by
  ext α β
  simp only [tensao, transpose_apply]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun ν _ => Finset.sum_congr rfl fun ν' _ => ?_
  rw [hG ν' ν]; ring

/-- A derivada de `quad` numa direção `M`. -/
theorem quad_deriva (G T : Entradas) (M : Tensor4) :
    HasDerivAt (fun t : ℝ => quad (fun i j => G i j + t * M i j) T) (contr M (tensao G T)) 0 := by
  have h1 : ∀ i j, HasDerivAt (fun t : ℝ => G i j + t * M i j) (M i j) 0 := fun i j => by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (M i j)).const_add (G i j)
  have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun μ _ =>
    HasDerivAt.fun_sum (u := Finset.univ) fun ν _ =>
    HasDerivAt.fun_sum (u := Finset.univ) fun μ' _ =>
    HasDerivAt.fun_sum (u := Finset.univ) fun ν' _ =>
      (((h1 μ μ').mul (h1 ν ν')).mul_const (T μ ν)).mul_const (T μ' ν')
  refine h2.congr_deriv ?_
  simp only [zero_mul, add_zero]
  have e : ∀ μ ν μ' ν', (M μ μ' * G ν ν' + G μ μ' * M ν ν') * T μ ν * T μ' ν'
      = M μ μ' * (G ν ν' * (T μ ν * T μ' ν')) + M ν ν' * (G μ μ' * (T μ ν * T μ' ν')) :=
    fun _ _ _ _ => by ring
  simp only [e, Finset.sum_add_distrib, contr, tensao, mul_add, Finset.mul_sum]
  congr 1
  · exact troca4 _ ⟨fun x => (x.1, x.2.2.1, x.2.1, x.2.2.2), fun x => (x.1, x.2.2.1, x.2.1, x.2.2.2),
      fun _ => rfl, fun _ => rfl⟩ _ fun _ => rfl
  · exact troca4 _ ⟨fun x => (x.2.1, x.2.2.2, x.1, x.2.2.1), fun x => (x.2.2.1, x.1, x.2.2.2, x.2.1),
      fun _ => rfl, fun _ => rfl⟩ _ fun _ => rfl

/-- `D_μh·D_νh`. -/
def higgs (q : Campos N d) : Tensor4 := fun μ ν => ∑ j, q.dh μ j * q.dh ν j

/-- `Re⟨∇_μΨ, ∇_νΨ⟩`. -/
def onda (q : Campos N d) : Tensor4 := fun μ ν => prod (q.dPsi μ) (q.dPsi ν)

/-- `∂ℓ/∂g⁻¹`. -/
noncomputable def gradiente (q : Campos N d) (G : Entradas) : Tensor4 :=
  (-(1 / 4) : ℝ) • ∑ c, tensao G (q.F c) - (1 / 2 : ℝ) • higgs q
    - (1 / 4 : ℝ) • tensao G (Phi q) - onda q

theorem prod_troca (u v : H4 → ℂ) : prod u v = prod v u := by
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im]
  ring

theorem gradiente_simetrico (q : Campos N d) {G : Entradas} (hG : ∀ μ ν, G μ ν = G ν μ) :
    (gradiente q G)ᵀ = gradiente q G := by
  have h1 : ∀ T : Entradas, ∀ i j, tensao G T j i = tensao G T i j := fun T i j =>
    congrFun (congrFun (tensao_simetrica (T := T) hG) i) j
  ext i j
  simp only [gradiente, transpose_apply, Matrix.sub_apply, Matrix.smul_apply, Matrix.sum_apply, h1,
    smul_eq_mul, higgs, onda]
  rw [prod_troca (q.dPsi j), Finset.sum_congr rfl fun k _ => mul_comm (q.dh j k) (q.dh i k)]

theorem resto_deriva (a : Acao d) (B : ℝ) (q : Campos N d) (G : Entradas) (M : Tensor4) :
    HasDerivAt (fun t : ℝ => resto a B q fun i j => G i j + t * M i j)
      (contr M (gradiente q G)) 0 := by
  have h1 : ∀ i j, HasDerivAt (fun t : ℝ => G i j + t * M i j) (M i j) 0 := fun i j => by
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (M i j)).const_add (G i j)
  have lin : ∀ S : Tensor4, HasDerivAt (fun t : ℝ => ∑ μ, ∑ ν, (G μ ν + t * M μ ν) * S μ ν)
      (contr M S) 0 := fun S => HasDerivAt.fun_sum (u := Finset.univ) fun μ _ =>
    HasDerivAt.fun_sum (u := Finset.univ) fun ν _ => (h1 μ ν).mul_const (S μ ν)
  have hc : HasDerivAt (fun t : ℝ => ∑ c, quad (fun i j => G i j + t * M i j) (q.F c))
      (∑ c, contr M (tensao G (q.F c))) 0 := HasDerivAt.fun_sum fun c _ => quad_deriva G (q.F c) M
  have h2 := (((((((hc.const_mul (-(1 / 4) : ℝ)).sub
    ((lin (higgs q)).const_mul (1 / 2))).sub_const (a.V q.h)).sub
    ((quad_deriva G (Phi q) M).const_mul (1 / 4))).sub
    (lin (onda q))).sub_const (a.mPsi ^ 2 * prod q.Psi q.Psi)).sub_const
    (a.betatgl * media a.K q.Psi)).add_const (B * (a.betatgl * modular a.betatgl q.w))
  refine h2.congr_deriv ?_
  have hs : contr M (∑ c, tensao G (q.F c)) = ∑ c, contr M (tensao G (q.F c)) := by
    simp only [contr, Matrix.sum_apply, Finset.mul_sum]
    symm
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_comm
  rw [gradiente, contr_sub, contr_sub, contr_sub, contr_smul, contr_smul, contr_smul, hs]

/-! ## 4. A lisura conjunta em `(x, g⁻¹)` -/

theorem entrada_lisa (μ ν : Fin 4) :
    ContDiff ℝ ∞ fun p : Coordinate4 × Entradas => p.2 μ ν :=
  (contDiff_apply_apply ℝ ℝ μ ν).comp contDiff_snd

theorem quad_liso {T : Coordinate4 → Entradas} (hT : ∀ μ ν, ContDiff ℝ ∞ fun x => T x μ ν) :
    ContDiff ℝ ∞ fun p : Coordinate4 × Entradas => quad p.2 (T p.1) :=
  ContDiff.sum fun μ _ => ContDiff.sum fun ν _ => ContDiff.sum fun μ' _ => ContDiff.sum fun ν' _ =>
    (((entrada_lisa μ μ').mul (entrada_lisa ν ν')).mul ((hT μ ν).comp contDiff_fst)).mul
      ((hT μ' ν').comp contDiff_fst)

theorem modular_liso {a : Acao d} (hb : 0 < a.betatgl) {q : Coordinate4 → Campos N d}
    (hq : Liso ∞ q) : ContDiff ℝ ∞ fun x => a.betatgl * modular a.betatgl (q x).w :=
  contDiff_const.mul (((as_quatro_propriedades hb).1.of_le le_top).comp hq.w)

theorem rigidez_lisa {a : Acao d} (hb : 0 < a.betatgl) {A : Coordinate4 → ℝ} (hA : ContDiff ℝ ∞ A)
    {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) :
    ContDiff ℝ ∞ fun x => rigidez a (A x) (q x) :=
  (contDiff_const.sub (contDiff_const.mul (media_liso a.O hq.Psi))).add
    (hA.mul (modular_liso hb hq))

theorem resto_liso {a : Acao d} (hb : 0 < a.betatgl) (hV : ContDiff ℝ ∞ a.V) {B : Coordinate4 → ℝ}
    (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) :
    ContDiff ℝ ∞ fun p : Coordinate4 × Entradas => resto a (B p.1) (q p.1) p.2 := by
  have f : ∀ {u : Coordinate4 → ℝ}, ContDiff ℝ ∞ u →
      ContDiff ℝ ∞ fun p : Coordinate4 × Entradas => u p.1 := fun hu => hu.comp contDiff_fst
  exact (((((((contDiff_const.mul (ContDiff.sum fun c _ => quad_liso (hq.F c))).sub
    (contDiff_const.mul (ContDiff.sum fun μ _ => ContDiff.sum fun ν _ => (entrada_lisa μ ν).mul
      (f (ContDiff.sum fun j _ => (hq.dh μ j).mul (hq.dh ν j)))))).sub (f (hV.comp hq.h))).sub
    (contDiff_const.mul (quad_liso fun μ ν => (hq.A μ ν).sub (hq.A ν μ)))).sub
    (ContDiff.sum fun μ _ => ContDiff.sum fun ν _ => (entrada_lisa μ ν).mul
      (f (prod_liso (hq.dPsi μ) (hq.dPsi ν))))).sub
    (contDiff_const.mul (f (prod_liso hq.Psi hq.Psi)))).sub
    (contDiff_const.mul (f (media_liso a.K hq.Psi)))).add (f (hB.mul (modular_liso hb hq)))

/-- ★★ Os setores da TGL têm gradiente em `g⁻¹`. -/
theorem o_gradiente {a : Acao d} (hb : 0 < a.betatgl) (hV : ContDiff ℝ ∞ a.V) {B : Coordinate4 → ℝ}
    (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) {g : TensorField4}
    (hg : Metrica g) :
    Gradiente (fun x => resto a (B x) (q x)) g fun x => gradiente (q x) (inversa g x) := by
  have hs : ∀ x μ ν, inversa g x μ ν = inversa g x ν μ := fun x μ ν =>
    congrFun (congrFun (hg.inv_sim x) ν) μ
  have cG : ∀ μ ν, Continuous fun x => inversa g x μ ν := fun μ ν =>
    (contDiffOn_univ.mp (hg.inv_lisa μ ν)).continuous
  have ct : ∀ {T : Coordinate4 → Entradas}, (∀ μ ν, ContDiff ℝ ∞ fun x => T x μ ν) → ∀ i j,
      Continuous fun x => tensao (inversa g x) (T x) i j := fun hT i j =>
    continuous_finsetSum _ fun ν _ => continuous_finsetSum _ fun ν' _ => (cG ν ν').mul
      (((hT i ν).continuous.mul (hT j ν').continuous).add
        ((hT ν i).continuous.mul (hT ν' j).continuous))
  refine ⟨resto_liso hb hV hB hq, fun x => gradiente_simetrico _ (hs x), fun i j => ?_,
    fun x M _ => resto_deriva a (B x) (q x) (inversa g x) M⟩
  simp only [gradiente, Matrix.sub_apply, Matrix.smul_apply, Matrix.sum_apply, smul_eq_mul]
  exact (((continuous_const.mul (continuous_finsetSum _ fun c _ => ct (hq.F c) i j)).sub
    (continuous_const.mul (continuous_finsetSum _ fun k _ =>
      (hq.dh i k).continuous.mul (hq.dh j k).continuous))).sub
    (continuous_const.mul (ct (fun μ ν => (hq.A μ ν).sub (hq.A ν μ)) i j))).sub
    (prod_liso (hq.dPsi i) (hq.dPsi j)).continuous

/-! ## 5. O tensor de energia de cada setor -/

/-- Calibre: `F_{iν}F_j{}^ν − ¼g_{ij}F²`, somado nas componentes. -/
noncomputable def TCalibre (q : Campos N d) (g G : Tensor4) : Tensor4 :=
  (1 / 2 : ℝ) • ∑ c, tensao G (q.F c) - (1 / 4 * ∑ c, quad G (q.F c)) • g

/-- Higgs: `D_ih·D_jh − g_{ij}(½|Dh|² + V)`. -/
noncomputable def THiggs (a : Acao d) (q : Campos N d) (g G : Tensor4) : Tensor4 :=
  higgs q - (1 / 2 * contr G (higgs q) + a.V q.h) • g

/-- O potencial luminodinâmico: `Φ_{iν}Φ_j{}^ν − ¼g_{ij}Φ²`. -/
noncomputable def TPhi (q : Campos N d) (g G : Tensor4) : Tensor4 :=
  (1 / 2 : ℝ) • tensao G (Phi q) - (1 / 4 * quad G (Phi q)) • g

/-- O campo de fronteira: `2Re⟨∇_iΨ, ∇_jΨ⟩ − g_{ij}(|∇Ψ|² + m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩)`. -/
noncomputable def TPsi (a : Acao d) (q : Campos N d) (g G : Tensor4) : Tensor4 :=
  (2 : ℝ) • onda q
    - (contr G (onda q) + a.mPsi ^ 2 * prod q.Psi q.Psi + a.betatgl * media a.K q.Psi) • g

/-- O termo modular: `B·betatgl·ψ(w)·g_{ij}`. -/
noncomputable def TModular (a : Acao d) (B : ℝ) (q : Campos N d) (g : Tensor4) : Tensor4 :=
  (B * (a.betatgl * modular a.betatgl q.w)) • g

/-- O tensor de energia total. -/
noncomputable def TTotal (a : Acao d) (B : ℝ) (q : Campos N d) (g G : Tensor4) : Tensor4 :=
  TCalibre q g G + THiggs a q g G + TPhi q g G + TPsi a q g G + TModular a B q g

/-- ★★★ O TENSOR DE ENERGIA É A SOMA DOS SETORES. -/
theorem os_setores (a : Acao d) (B : Coordinate4 → ℝ) (q : Coordinate4 → Campos N d)
    (g : TensorField4) (x : Coordinate4) :
    energia (fun y => resto a (B y) (q y)) g (fun y => gradiente (q y) (inversa g y)) x
      = TTotal a (B x) (q x) (g x) (inversa g x) := by
  have h1 : ∑ μ, ∑ ν, inversa g x μ ν * ∑ j, (q x).dh μ j * (q x).dh ν j
      = contr (inversa g x) (higgs (q x)) := rfl
  have h2 : ∑ μ, ∑ ν, inversa g x μ ν * prod ((q x).dPsi μ) ((q x).dPsi ν)
      = contr (inversa g x) (onda (q x)) := rfl
  simp only [energia, TTotal, TCalibre, THiggs, TPhi, TPsi, TModular, gradiente, resto, h1, h2]
  module

/-! ## 6. A equação -/

/-- ★★★★ A EQUAÇÃO DE EINSTEIN DA TGL: para `betatgl > 0`, `V`, `A`, `B` e os campos lisos e `g` em
    `Metrica`, a métrica torna estacionário o funcional `∫√|g|·(F·R + ℓ)` se, e só se, em todo
    ponto `F·G_{ij} + g_{ij}□F − ∇_i∇_jF = ½·T_{ij}`, com
    `F = 1/(2κ²) − (1/6)⟨Ψ, OΨ⟩ + A·betatgl·ψ(w)`. Os campos são funções dadas do ponto. -/
theorem a_equacao_de_einstein_da_TGL {a : Acao d} (hb : 0 < a.betatgl) (hV : ContDiff ℝ ∞ a.V)
    {A B : Coordinate4 → ℝ} (hA : ContDiff ℝ ∞ A) (hB : ContDiff ℝ ∞ B)
    {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) {g : TensorField4} (hg : Metrica g) :
    Estacionaria (fun x => rigidez a (A x) (q x)) (fun x => resto a (B x) (q x)) g ↔
      ∀ x, rigidez a (A x) (q x) • einstein g x
          + caixa g (fun y => rigidez a (A y) (q y)) x • g x
          - hess g (fun y => rigidez a (A y) (q y)) x
        = (1 / 2 : ℝ) • TTotal a (B x) (q x) (g x) (inversa g x) := by
  rw [a_equacao_da_metrica hg (rigidez_lisa hb hA hq) (o_gradiente hb hV hB hq hg)]
  exact forall_congr' fun x => by rw [os_setores]

/-- ★★★★ DA LAGRANGIANA COMPLETA À EQUAÇÃO: com a métrica da moldura, `R` o escalar de Ricci dela,
    `ℒ_ΛCDM = A·R + B` e o espinor desligado, a densidade é a da Lagrangiana lisa completa, e a métrica
    a torna estacionária se, e só se, vale a equação de Einstein da TGL. -/
theorem da_lagrangiana_a_equacao {a : Acao d} (hb : 0 < a.betatgl) (hV : ContDiff ℝ ∞ a.V)
    {A B : Coordinate4 → ℝ} (hA : ContDiff ℝ ∞ A) (hB : ContDiff ℝ ∞ B)
    {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) (he : ∀ x, (q x).e.det ≠ 0)
    (hχ : ∀ x, (q x).chi = 0) (hL : ∀ x, (q x).lcdm = A x * (q x).R + B x)
    {g : TensorField4} (hge : g = metricaDe fun y => (q y).e) (hR : ∀ x, (q x).R = escalar g x) :
    (∀ x, densidade a (q x)
        = dens (fun y => rigidez a (A y) (q y)) (fun y => resto a (B y) (q y)) g x) ∧
      (Estacionaria (fun x => rigidez a (A x) (q x)) (fun x => resto a (B x) (q x)) g ↔
        ∀ x, rigidez a (A x) (q x) • einstein g x
            + caixa g (fun y => rigidez a (A y) (q y)) x • g x
            - hess g (fun y => rigidez a (A y) (q y)) x
          = (1 / 2 : ℝ) • TTotal a (B x) (q x) (g x) (inversa g x)) := by
  subst hge
  exact ⟨a_densidade_e_a_mesma a A B q he hχ hL hR, a_equacao_de_einstein_da_TGL hb hV hA hB hq
    (a_metrica_da_moldura (fun i j => (hq.e i j).contDiffOn) he)⟩

/-! ## 7. Onde o coeficiente é constante: Einstein com `G_eff` -/

theorem hess_constante (g : TensorField4) (c : ℝ) (x : Coordinate4) :
    hess g (fun _ => c) x = 0 := by
  ext i j
  simp [hess, coordinatePartial]

theorem caixa_constante (g : TensorField4) (c : ℝ) (x : Coordinate4) :
    caixa g (fun _ => c) x = 0 := by
  simp [caixa, hess_constante, contr]

/-- ★★★★ EINSTEIN COM `G_eff`: com `A = 0`, onde `⟨Ψ, OΨ⟩ = o` é constante e `κ²o ≠ 3`, a métrica é
    estacionária se, e só se, `G_{ij} = κ²/(1 − κ²o/3)·T_{ij}`. -/
theorem einstein_com_G_efetivo {a : Acao d} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hV : ContDiff ℝ ∞ a.V) {B : Coordinate4 → ℝ} (hB : ContDiff ℝ ∞ B)
    {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) {g : TensorField4} (hg : Metrica g) {o : ℝ}
    (ho : ∀ x, media a.O (q x).Psi = o) (h3 : a.kappa ^ 2 * o ≠ 3) :
    Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g ↔
      ∀ x, einstein g x = (a.kappa ^ 2 / (1 - a.kappa ^ 2 * o / 3))
        • TTotal a (B x) (q x) (g x) (inversa g x) := by
  have hr : (fun x => rigidez a 0 (q x)) = fun _ => 1 / (2 * a.kappa ^ 2) - 1 / 6 * o :=
    funext fun x => by rw [rigidez, ho x]; ring
  have h1 := a_equacao_de_einstein_da_TGL (A := fun _ => 0) hb hV contDiff_const hB hq hg
  rw [h1]
  refine forall_congr' fun x => ?_
  have hx : rigidez a 0 (q x) = 1 / (2 * a.kappa ^ 2) - 1 / 6 * o := congrFun hr x
  have hd : 1 - a.kappa ^ 2 * o / 3 ≠ 0 := fun h => h3 (by linarith)
  have hc : (1 / (2 * a.kappa ^ 2) - 1 / 6 * o) * (2 * (a.kappa ^ 2 / (1 - a.kappa ^ 2 * o / 3)))
      = 1 := by
    have : 3 - a.kappa ^ 2 * o ≠ 0 := fun h => h3 (by linarith)
    field_simp
    ring
  rw [hr, hess_constante, caixa_constante, zero_smul, add_zero, sub_zero, hx]
  constructor
  · intro h
    have h2 := congrArg (fun M => (2 * (a.kappa ^ 2 / (1 - a.kappa ^ 2 * o / 3))) • M) h
    simp only [smul_smul] at h2
    rw [mul_comm _ (1 / (2 * a.kappa ^ 2) - 1 / 6 * o), hc, one_smul] at h2
    rw [h2]
    congr 1
    ring
  · intro h
    rw [h, smul_smul]
    congr 1
    linarith

/-- ★★ O ACOPLAMENTO NEGATIVO REDUZ A RIGIDEZ E AUMENTA `G`: com `0 ≤ o` e `κ²o < 3`,
    `κ² ≤ κ²/(1 − κ²o/3)`, com igualdade só em `o = 0`. -/
theorem o_G_efetivo_cresce {κ o : ℝ} (hκ : 0 < κ) (ho : 0 ≤ o) (h3 : κ ^ 2 * o < 3) :
    κ ^ 2 ≤ κ ^ 2 / (1 - κ ^ 2 * o / 3) ∧ (κ ^ 2 / (1 - κ ^ 2 * o / 3) = κ ^ 2 ↔ o = 0) := by
  have hk : 0 < κ ^ 2 := by positivity
  have hd : 0 < 1 - κ ^ 2 * o / 3 := by linarith
  constructor
  · rw [le_div_iff₀ hd]
    nlinarith [mul_nonneg hk.le (mul_nonneg hk.le ho)]
  · rw [div_eq_iff hd.ne']
    constructor
    · intro h
      have : κ ^ 2 * (κ ^ 2 * o) = 0 := by linarith
      simpa [hκ.ne'] using this
    · rintro rfl; ring

/-- ★★★ O VÁCUO DA FRONTEIRA: com `A = 0`, `⟨Ψ, OΨ⟩ = o` constante, `κ²o ≠ 3`, `dPsi = 0`, `F = 0`,
    `dh = 0` e `Φ = 0`, a métrica é estacionária se, e só se, `G_{ij} = −Λ·g_{ij}` em todo ponto,
    com `Λ = κ²·U/(1 − κ²o/3)` e `U = V + m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩ − B·betatgl·ψ(w)` calculados no
    ponto. Que `Λ` seja constante não é enunciado. -/
theorem o_vacuo_da_fronteira {a : Acao d} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hV : ContDiff ℝ ∞ a.V) {B : Coordinate4 → ℝ} (hB : ContDiff ℝ ∞ B)
    {q : Coordinate4 → Campos N d} (hq : Liso ∞ q) {g : TensorField4} (hg : Metrica g) {o : ℝ}
    (ho : ∀ x, media a.O (q x).Psi = o) (h3 : a.kappa ^ 2 * o ≠ 3)
    (h1 : ∀ x c, (q x).F c = 0) (h2 : ∀ x, (q x).dh = 0) (h4 : ∀ x, Phi (q x) = 0)
    (h5 : ∀ x, (q x).dPsi = 0) :
    Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g ↔
      ∀ x, einstein g x = -(a.kappa ^ 2 / (1 - a.kappa ^ 2 * o / 3)
        * (a.V (q x).h + a.mPsi ^ 2 * prod (q x).Psi (q x).Psi + a.betatgl * media a.K (q x).Psi
          - B x * (a.betatgl * modular a.betatgl (q x).w))) • g x := by
  rw [einstein_com_G_efetivo hb hκ hV hB hq hg ho h3]
  refine forall_congr' fun x => ?_
  have t0 : ∀ G : Entradas, tensao G 0 = 0 := fun G => by ext i j; simp [tensao]
  have q0 : ∀ G : Entradas, quad G 0 = 0 := fun G => by simp [quad]
  have e1 : higgs (q x) = 0 := by ext i j; simp [higgs, h2 x]
  have e2 : onda (q x) = 0 := by ext i j; simp [onda, h5 x, prod]
  have c0 : ∀ G : Tensor4, contr G 0 = 0 := fun G => by simp [contr]
  have hT : TTotal a (B x) (q x) (g x) (inversa g x)
      = (-(a.V (q x).h + a.mPsi ^ 2 * prod (q x).Psi (q x).Psi + a.betatgl * media a.K (q x).Psi
          - B x * (a.betatgl * modular a.betatgl (q x).w))) • g x := by
    simp only [TTotal, TCalibre, THiggs, TPhi, TPsi, TModular, h1 x, h4 x, e1, e2, t0, q0, c0,
      Finset.sum_const_zero]
    module
  rw [hT, smul_smul, mul_neg]

/-- ★★★ EM DE SITTER PURO (`w = −1`) o termo modular não pesa: nem na rigidez, nem no tensor de
    energia, qualquer que seja o quanto de `R` há em `ℒ_ΛCDM`. -/
theorem em_de_sitter_o_modular_nao_pesa {a : Acao d} (hb : 0 < a.betatgl) (A B : ℝ)
    (q : Campos N d) (hw : q.w = -1) (g : Tensor4) :
    rigidez a A q = rigidez a 0 q ∧ TModular a B q g = 0 := by
  have h0 : modular a.betatgl (-1) = 0 := (as_quatro_propriedades hb).2.1
  constructor
  · simp [rigidez, hw, h0]
  · simp [TModular, hw, h0]

/-! ## 8. O traço e a parede -/

theorem contr_inversa_metrica {g : TensorField4} (hg : Metrica g) (x : Coordinate4) :
    contr (inversa g x) (g x) = 4 := by
  rw [contr_traco, hg.sim, show inversa g x * g x = 1 from hg.esq x, trace_one]
  simp

/-- ★★ O TRAÇO: sobre as soluções, `3·□F − F·R = ½·T^i{}_i`. -/
theorem o_traco {g : TensorField4} (hg : Metrica g) {F : Coordinate4 → ℝ} {T : Tensor4}
    {x : Coordinate4} (h : F x • einstein g x + caixa g F x • g x - hess g F x = (1 / 2 : ℝ) • T) :
    3 * caixa g F x - F x * escalar g x = 1 / 2 * contr (inversa g x) T := by
  have h1 := congrArg (contr (inversa g x)) h
  have h2 : contr (inversa g x) (einstein g x) = -escalar g x := by
    have : einstein g x = coordinateRicci (lc g) x - (escalar g x / 2) • g x := rfl
    rw [this, contr_sub, contr_smul, contr_inversa_metrica hg]
    change escalar g x - _ = _
    ring
  rw [contr_sub, contr_add, contr_smul, contr_smul, contr_smul, h2, contr_inversa_metrica hg] at h1
  change _ - caixa g F x = _ at h1
  linarith

/-- PAREDE ★★★★ SÓ O `G_eff` NÃO BASTA: sobre as soluções, `F·G = ½T` (a equação de Einstein só com o
    acoplamento efetivo) vale num ponto se, e só se, a Hessiana de `F` é nula nele. -/
theorem so_o_G_efetivo_sse_a_hessiana_e_nula {g : TensorField4} (hg : Metrica g)
    {F : Coordinate4 → ℝ} {T : Tensor4} {x : Coordinate4}
    (h : F x • einstein g x + caixa g F x • g x - hess g F x = (1 / 2 : ℝ) • T) :
    F x • einstein g x = (1 / 2 : ℝ) • T ↔ hess g F x = 0 := by
  constructor
  · intro h1
    have h2 : hess g F x = caixa g F x • g x := by
      rw [← h1, add_sub_assoc] at h
      exact (sub_eq_zero.mp (by simpa using h)).symm
    have h3 : caixa g F x = 0 := by
      have h4 := congrArg (contr (inversa g x)) h2
      rw [contr_smul, contr_inversa_metrica hg] at h4
      change caixa g F x = _ at h4
      linarith
    rw [h2, h3, zero_smul]
  · intro h1
    have h2 : caixa g F x = 0 := by simp [caixa, h1, contr]
    rw [h1, h2, zero_smul, add_zero, sub_zero] at h
    exact h

/-- O campo de fronteira da parede: `Ψ(x) = x¹·e₀`. -/
def psiLinear (x : Coordinate4) : H4 → ℂ := fun i => if i = (false, false) then ((x 1 : ℝ) : ℂ) else 0

/-- PAREDE ★★★ O TERMO QUE NÃO PODE SER OMITIDO: no espaço plano, com `O = 1` e `Ψ = x¹·e₀`, o tensor
    de Einstein é nulo e mesmo assim `F·G + g□F − ∇∇F ≠ F·G` em todo ponto. -/
theorem a_parede_do_termo_omitido (κ : ℝ) (x : Coordinate4) :
    let F : Coordinate4 → ℝ := fun y => 1 / (2 * κ ^ 2) - 1 / 6 * media 1 (psiLinear y)
    einstein (fun _ => eta) x = 0 ∧
      F x • einstein (fun _ => eta) x + caixa (fun _ => eta) F x • eta - hess (fun _ => eta) F x
        ≠ F x • einstein (fun _ => eta) x := by
  intro F
  have hF : F = fun y => 1 / (2 * κ ^ 2) - 1 / 6 * (y 1) ^ 2 := by
    funext y
    have : media 1 (psiLinear y) = (y 1) ^ 2 := by
      rw [media, one_mulVec, prod, Finset.sum_eq_single (false, false)]
      · simp [psiLinear, sq]
      · intro i _ hi; simp [psiLinear, hi]
      · simp
    simp only [F, this]
  have hz : ∀ i, lowerChristoffelJet (0 : Fin 4 → Tensor4) i = 0 := fun i => by
    ext a b; simp [lowerChristoffelJet]
  have hl : lc (fun _ => eta) = 0 := by
    funext y i
    simp only [lc, leviCivitaField, leviCivitaJet]
    rw [constant_metric_jet, hz, mul_zero]
    rfl
  have hj : connectionFirstJet (0 : ConnectionField4) x = 0 := by
    funext i j
    ext a b
    simp [connectionFirstJet, tensorFieldJet, coordinatePartial]
  have hE : einstein (fun _ => eta) x = 0 := by
    have hr : coordinateRicci (0 : ConnectionField4) x = 0 := by
      ext b j
      simp [coordinateRicci, coordinateCurvature, connectionCurvatureJet, hj]
    simp only [einstein, geometricEinsteinTensor, coordinateScalarCurvature, hl, hr]
    simp
  refine ⟨hE, ?_⟩
  have hx : ∀ (y : Coordinate4) (k : Fin 4),
      HasDerivAt (fun s : ℝ => (y + s • (Pi.single k 1 : Coordinate4)) 1) (if k = 1 then 1 else 0) 0 := by
    intro y k
    have e : (fun s : ℝ => (y + s • (Pi.single k 1 : Coordinate4)) 1)
        = fun s => y 1 + s * (if k = 1 then 1 else 0) := by
      funext s
      by_cases hk : k = 1
      · subst hk; simp
      · simp [hk, Ne.symm hk]
    rw [e]
    simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (if k = 1 then (1 : ℝ) else 0)).const_add (y 1)
  have p1 : ∀ y j, coordinatePartial F y j = -(1 / 3) * y 1 * (if j = 1 then 1 else 0) := by
    intro y j
    rw [hF]
    refine parcial_eq (by fun_prop) ?_
    have := (((hx y j).pow 2).const_mul (1 / 6)).const_sub (1 / (2 * κ ^ 2))
    refine this.congr_deriv ?_
    by_cases hj1 : j = 1
    · simp [hj1]; ring
    · simp [hj1]
  have p2 : ∀ k j, coordinatePartial (fun y => coordinatePartial F y j) x k
      = -(1 / 3) * (if k = 1 then 1 else 0) * (if j = 1 then 1 else 0) := by
    intro k j
    simp only [p1]
    refine parcial_eq (by fun_prop) ?_
    exact ((hx x k).const_mul (-(1 / 3))).mul_const _
  have hH : ∀ k j, hess (fun _ => eta) F x k j
      = -(1 / 3) * (if k = 1 then 1 else 0) * (if j = 1 then 1 else 0) := by
    intro k j
    simp only [hess, p2, hl]
    simp
  have hi : inversa (fun _ => eta) x = eta := by
    refine inv_eq_left_inv ?_
    rw [eta, diagonal_mul_diagonal, ← diagonal_one]
    congr 1
    funext i
    fin_cases i <;> simp
  have hc : caixa (fun _ => eta) F x = -(1 / 3) := by
    rw [caixa, hi, contr]
    simp only [hH]
    simp [eta]
  intro h
  have h1 := congrFun (congrFun h 0) 0
  rw [hE, hc] at h1
  simp only [Matrix.sub_apply, Matrix.add_apply, Matrix.smul_apply, hH] at h1
  simp [eta] at h1

end TGLExt.AEquacaoDeEinsteinDaTGL
