/-
  A CURVATURA LIDA EM Ψ
  =====================
  As duas equações juntas: a de `Ψ` (`AEquacaoDoCampoDaFronteira`), que é a da densidade da
  Lagrangiana lisa completa em H4, e a da métrica (`AEquacaoDeEinsteinDaTGL`), que é a do funcional
  `F·R + ℓ` com `A = 0`. Os dois são a mesma densidade quando o espinor está desligado e
  `ℒ_ΛCDM = B` (`a_densidade_e_a_mesma`).

  * ★★ `a_caixa_e_a_divergencia`: o `□` da equação da métrica e o da equação de `Ψ` são o mesmo:
      `(1/√|g|)·∂_k(√|g|·g^{kj}∂_jF) = g^{ij}∇_i∇_jF`.
  * ★★ `o_calibre_nao_tem_traco`: em quatro dimensões os setores de calibre e `Φ` não entram no traço.
  * ★★★★ `a_curvatura_lida`: com `ξ = 1/6`, `O = 1` (o caso de `OSinalDeWeyl`), `K` hermitiana e
    `A = 0`, sobre as soluções das duas equações,
      `R = 2κ²·( m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩ + ½|Dh|² + 2V − 2B·betatgl·ψ(w) )`.
    Os termos cinéticos de `Ψ` e o próprio `R·|Ψ|²` se cancelam: a fórmula não tem derivadas de `Ψ`.
  * ★★★★ `a_curvatura_e_betatgl_vezes_a_leitura`: nas mesmas condições, com `m = 0`, `dh = 0`,
    `V(h) = 0` e `w = −1`,
      `R = 2κ²·betatgl·⟨Ψ, KΨ⟩`.
    A curvatura escalar é `2κ²·betatgl` vezes o valor de `K` em `Ψ`; onde ele é nulo, `R = 0`.
    Leitura [INPUT]: `K` é uma matriz hermitiana qualquer; que ela seja o gerador modular é entrada.

  PAREDE ★★★ `com_Psi_constante_a_curvatura_some`: nas mesmas condições (com massa qualquer),
  `dPsi = 0` em todo ponto e `Ψ ≠ 0` no ponto obrigam `R = 0` e `m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩ = 0` nele.
  Com variações livres de `Ψ`, a constante de `o_vacuo_da_fronteira` é então nula nesse caso; o caso
  com o vínculo `|Ψ| = 1` na ação, com o seu multiplicador, está em `OVinculoDaFronteira`.

  [KNOWN]: que o acoplamento conforme `1/6` cancela o traço do campo sem massa. O termo que sobra é o
  de `K`, com `betatgl`. As variações de `Ψ` e de `g` são livres, e em cada uma os outros campos
  ficam parados. Sem sorry, sem hipótese nomeada nova. `AFronteira` não é tocada.
-/
import TGLExt.AEquacaoDeEinsteinDaTGL

set_option autoImplicit false

namespace TGLExt.ACurvaturaLidaEmPsi

open Matrix MeasureTheory Filter Topology
open Set (univ mem_univ)
open scoped ContDiff
open ChatgptAudit
open TGLExt.AVariacaoDeRicciEDoVolume TGLExt.AVariacaoNaMetrica TGLExt.ALagrangianaCompletaEmH4
  TGLExt.AEquacaoDeEinsteinDaTGL
open TGLExt.AEquacaoDoCampoDaFronteira (d d_lisa forma forma_apply comPsi peso)

variable {N m : ℕ}

/-- As direções coordenadas. -/
def base (k : Fin 4) : Coordinate4 := Pi.single k 1

/-- ★★ O MESMO `□`: `∂_k(√|g|·g^{kj}∂_jF) = √|g|·g^{ij}∇_i∇_jF`. -/
theorem a_caixa_e_a_divergencia {g : TensorField4} (hg : Metrica g) {F : Coordinate4 → ℝ}
    (hF : ContDiff ℝ ∞ F) (x : Coordinate4) :
    ∑ k, coordinatePartial (fun y => ∑ j, raiz g y * inversa g y k j * coordinatePartial F y j) x k
      = raiz g x * caixa g F x := by
  have h1 : ∀ k, coordinatePartial
      (fun y => ∑ j, raiz g y * inversa g y k j * coordinatePartial F y j) x k
      = raiz g x * (∑ j, ((-(lc g x k) * inversa g x - inversa g x * (lc g x k)ᵀ + 0) k j
            * coordinatePartial F x j
          + inversa g x k j * coordinatePartial (fun y => coordinatePartial F y j) x k)
        + (∑ a, lc g x k a a) * ∑ j, inversa g x k j * coordinatePartial F x j) := by
    intro k
    have cG : ∀ j, ContDiff ℝ ∞ fun y => inversa g y k j := fun j =>
      contDiffOn_univ.mp (hg.inv_lisa k j)
    have hd : Differentiable ℝ
        fun y => ∑ j, raiz g y * inversa g y k j * coordinatePartial F y j :=
      (ContDiff.sum fun j _ => (hg.raiz_lisa.mul (cG j)).mul (parcial_lisa hF j)).differentiable
        (by simp)
    refine parcial_eq (hd x) ?_
    have h0 := parcial (hg.raiz_lisa.differentiable (by simp) x) k
    have h2 := HasDerivAt.fun_sum (u := Finset.univ) fun j _ =>
      (h0.mul (parcial (dif hg.inv_lisa x k j) k)).mul
        (parcial ((parcial_lisa hF j).differentiable (by simp) x) k)
    rw [a_derivada_do_volume hg] at h2
    simp only [Pi.mul_apply, zero_smul, add_zero] at h2
    refine h2.congr_deriv ?_
    rw [add_zero, ← hg.jato_inv]
    generalize ∑ a, lc g x k a a = S
    rw [Finset.mul_sum _ _ S, ← Finset.sum_add_distrib, Finset.mul_sum]
    refine Finset.sum_congr rfl fun j _ => ?_
    simp only [tensorFieldJet]
    ring
  have h2 := divergencia_do_gradiente (inversa g x) (lc g x) (fun _ => 0) (coordinatePartial F x)
    (fun k j => coordinatePartial (fun y => coordinatePartial F y j) x k)
    (fun i l j => hg.lc_torcao x i l j)
  rw [Finset.sum_congr rfl fun k _ => h1 k, ← Finset.mul_sum, h2]
  simp [caixa, contr, hess]

/-- A regra do produto para `Re⟨u, w⟩`. -/
theorem prod_deriva {u w : Coordinate4 → H4 → ℂ} {x : Coordinate4} (hu : DifferentiableAt ℝ u x)
    (hw : DifferentiableAt ℝ w x) (k : Fin 4) :
    coordinatePartial (fun y => prod (u y) (w y)) x k
      = prod (d base k u x) (w x) + prod (u x) (d base k w x) := by
  have h := (forma.hasFDerivAt_of_bilinear hu.hasFDerivAt hw.hasFDerivAt).fderiv
  have e : (fun y => prod (u y) (w y)) = fun y => forma (u y) (w y) := rfl
  rw [e, coordinatePartial, h]
  simp only [_root_.add_apply, ContinuousLinearMap.precompR_apply,
    ContinuousLinearMap.precompL_apply, forma_apply]
  rw [add_comm]
  rfl

/-- ★★★ O `□` DA RIGIDEZ, com `O = 1`: `□(c − |Ψ|²/6) = −(1/3)·(⟨Ψ, □Ψ⟩ + g^{ij}⟨∂_iΨ, ∂_jΨ⟩)`. -/
theorem a_caixa_da_rigidez {q : Coordinate4 → Campos N m} (hq : ∀ i j, ContDiff ℝ ∞ fun x => (q x).e i j)
    (he : ∀ x, (q x).e.det ≠ 0) {g : TensorField4} (hge : g = metricaDe fun y => (q y).e)
    {Psi : Coordinate4 → H4 → ℂ} (hP : ContDiff ℝ ∞ Psi) (c : ℝ) (x : Coordinate4) :
    caixa g (fun y => c - 1 / 6 * prod (Psi y) (Psi y)) x
      = -(1 / 3) * (prod (Psi x) (AEquacaoDoCampoDaFronteira.onda base q Psi x)
          + ∑ i, ∑ j, inversa g x i j * prod (d base i Psi x) (d base j Psi x)) := by
  have hg : Metrica g := hge ▸ a_metrica_da_moldura (fun i j => (hq i j).contDiffOn) he
  have hw : ∀ y i j, raiz g y * inversa g y i j = peso q i j y := fun y i j => by
    subst hge
    rw [peso, o_volume_da_moldura, inversa_da_metricaDe (e := fun y => (q y).e) he y, raizG,
      a_inversa_da_moldura]
  have hF : ContDiff ℝ ∞ fun y => c - 1 / 6 * prod (Psi y) (Psi y) :=
    contDiff_const.sub (contDiff_const.mul (prod_liso (fun i => contDiff_pi.mp hP i)
      fun i => contDiff_pi.mp hP i))
  have dP : Differentiable ℝ Psi := hP.differentiable (by simp)
  have dpp : Differentiable ℝ fun y => prod (Psi y) (Psi y) :=
    (prod_liso (fun i => contDiff_pi.mp hP i) fun i => contDiff_pi.mp hP i : ContDiff ℝ ∞ _).differentiable
      (by simp)
  have h1 : ∀ y j, coordinatePartial (fun y => c - 1 / 6 * prod (Psi y) (Psi y)) y j
      = -(1 / 3) * prod (Psi y) (d base j Psi y) := by
    intro y j
    refine parcial_eq (hF.differentiable (by simp) y) ?_
    refine (((parcial (dpp y) j).const_mul (1 / 6)).const_sub c).congr_deriv ?_
    rw [prod_deriva (dP y) (dP y), prod_troca (d base j Psi y)]
    ring
  -- o fluxo `W^k = √|g|·g^{kj}∂_jΨ`
  have hW : ∀ k, ContDiff ℝ ∞ fun y => ∑ j, peso q k j y • d base j Psi y := fun k =>
    ContDiff.sum fun j _ => ContDiff.smul
      (by simpa only [hw] using hg.raiz_lisa.mul (contDiffOn_univ.mp (hg.inv_lisa k j)))
      (d_lisa base j (n := ∞) (by simpa using hP))
  have lin : ∀ (u : H4 → ℂ) (c : Fin 4 → ℝ) (w : Fin 4 → H4 → ℂ),
      prod u (∑ j, c j • w j) = ∑ j, c j * prod u (w j) := fun u c w => by
    change forma u _ = ∑ j, c j * forma u (w j)
    rw [map_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [map_smul, smul_eq_mul]
  have h2 : ∀ k, (fun y => ∑ j, raiz g y * inversa g y k j
      * coordinatePartial (fun y => c - 1 / 6 * prod (Psi y) (Psi y)) y j)
      = fun y => -(1 / 3) * prod (Psi y) (∑ j, peso q k j y • d base j Psi y) := by
    intro k
    funext y
    rw [lin, Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by rw [h1, hw]; ring
  have h3 := a_caixa_e_a_divergencia hg hF x
  simp only [h2] at h3
  have h4 : ∀ k, coordinatePartial
      (fun y => -(1 / 3) * prod (Psi y) (∑ j, peso q k j y • d base j Psi y)) x k
      = -(1 / 3) * (∑ j, peso q k j x * prod (d base k Psi x) (d base j Psi x)
          + prod (Psi x) (d base k (fun y => ∑ j, peso q k j y • d base j Psi y) x)) := by
    intro k
    have dW := (hW k).differentiable (by simp) x
    have dp : DifferentiableAt ℝ
        (fun y => prod (Psi y) (∑ j, peso q k j y • d base j Psi y)) x :=
      (forma.hasFDerivAt_of_bilinear (dP x).hasFDerivAt dW.hasFDerivAt).differentiableAt
    refine parcial_eq (dp.const_mul _) (((parcial dp k).const_mul _).congr_deriv ?_)
    rw [prod_deriva (dP x) dW, lin]
  have hr := hg.raiz_pos x
  have h5 : prod (Psi x) (AEquacaoDoCampoDaFronteira.onda base q Psi x)
      = (raiz g x)⁻¹ * ∑ k, prod (Psi x) (d base k (fun y => ∑ j, peso q k j y • d base j Psi y) x) := by
    have hv : raizG (q x) = raiz g x := by subst hge; rw [o_volume_da_moldura, raizG]
    unfold AEquacaoDoCampoDaFronteira.onda AEquacaoDoCampoDaFronteira.caixa
    rw [hv]
    change forma _ _ = _ * ∑ k, forma _ _
    rw [map_smul, map_sum, smul_eq_mul]
  rw [Finset.sum_congr rfl fun k _ => h4 k, ← Finset.mul_sum, Finset.sum_add_distrib] at h3
  have h6 : ∑ k, ∑ j, peso q k j x * prod (d base k Psi x) (d base j Psi x)
      = raiz g x * ∑ i, ∑ j, inversa g x i j * prod (d base i Psi x) (d base j Psi x) := by
    simp only [Finset.mul_sum, ← hw, mul_assoc]
  rw [h6] at h3
  rw [h5]
  generalize caixa g (fun y => c - 1 / 6 * prod (Psi y) (Psi y)) x = Y at h3 ⊢
  field_simp
  linarith

/-! ## O traço -/

theorem contr_tensao (G T : Entradas) : contr G (tensao G T) = 2 * quad G T := by
  have h1 : ∑ α, ∑ β, ∑ ν, ∑ ν', G α β * (G ν ν' * (T α ν * T β ν')) = quad G T :=
    troca4 _ ⟨fun x => (x.1, x.2.2.1, x.2.1, x.2.2.2), fun x => (x.1, x.2.2.1, x.2.1, x.2.2.2),
      fun _ => rfl, fun _ => rfl⟩ _ fun x => by
        change _ = G x.1 x.2.1 * G x.2.2.1 x.2.2.2 * T x.1 x.2.2.1 * T x.2.1 x.2.2.2
        ring
  have h2 : ∑ α, ∑ β, ∑ ν, ∑ ν', G α β * (G ν ν' * (T ν α * T ν' β)) = quad G T :=
    troca4 _ ⟨fun x => (x.2.2.1, x.1, x.2.2.2, x.2.1), fun x => (x.2.1, x.2.2.2, x.1, x.2.2.1),
      fun _ => rfl, fun _ => rfl⟩ _ fun x => by
        change _ = G x.2.2.1 x.2.2.2 * G x.1 x.2.1 * T x.2.2.1 x.1 * T x.2.2.2 x.2.1
        ring
  simp only [contr, tensao, mul_add, Finset.mul_sum, Finset.sum_add_distrib, h1, h2]
  ring

theorem contr_soma {n : ℕ} (G : Tensor4) (T : Fin n → Tensor4) :
    contr G (∑ c, T c) = ∑ c, contr G (T c) := by
  simp only [contr, Matrix.sum_apply, Finset.mul_sum]
  symm
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_comm

/-- ★★ EM QUATRO DIMENSÕES O CALIBRE NÃO TEM TRAÇO: nem o do modelo, nem o de `Φ`. -/
theorem o_calibre_nao_tem_traco {g : TensorField4} (hg : Metrica g) (q : Campos N m)
    (x : Coordinate4) :
    contr (inversa g x) (TCalibre q (g x) (inversa g x)) = 0 ∧
      contr (inversa g x) (TPhi q (g x) (inversa g x)) = 0 := by
  constructor
  · rw [TCalibre, contr_sub, contr_smul, contr_smul, contr_inversa_metrica hg, contr_soma,
      Finset.sum_congr rfl fun c _ => contr_tensao _ _, ← Finset.mul_sum]
    ring
  · rw [TPhi, contr_sub, contr_smul, contr_smul, contr_inversa_metrica hg, contr_tensao]
    ring

/-- ★★ O traço do tensor de energia total. -/
theorem o_traco_total {g : TensorField4} (hg : Metrica g) (a : Acao m) (B : ℝ) (q : Campos N m)
    (x : Coordinate4) :
    contr (inversa g x) (TTotal a B q (g x) (inversa g x))
      = -contr (inversa g x) (higgs q) - 4 * a.V q.h - 2 * contr (inversa g x) (onda q)
        - 4 * (a.mPsi ^ 2 * prod q.Psi q.Psi + a.betatgl * media a.K q.Psi)
        + 4 * (B * (a.betatgl * modular a.betatgl q.w)) := by
  obtain ⟨h1, h2⟩ := o_calibre_nao_tem_traco hg q x
  rw [TTotal, contr_add, contr_add, contr_add, contr_add, h1, h2, THiggs, TPsi, TModular, contr_sub,
    contr_sub, contr_smul, contr_smul, contr_smul, contr_smul, contr_inversa_metrica hg]
  ring

/-! ## As duas equações juntas -/

/-- ★★ A equação de `Ψ`, com `O = 1`, lida em `Ψ`:
    `⟨Ψ, □Ψ⟩ = m²|Ψ|² + (R/6)|Ψ|² + betatgl·⟨Ψ, KΨ⟩`. -/
theorem a_equacao_de_Psi_lida {a : Acao m} (hO : a.O = 1) (hK : a.K.IsHermitian)
    {q : Coordinate4 → Campos N m} (hq : Liso ∞ q) (he : ∀ x, (q x).e.det ≠ 0)
    {g : TensorField4} (hR : ∀ x, (q x).R = escalar g x)
    (hs1 : AEquacaoDoCampoDaFronteira.Estacionario volume
      (fun Phi' x => densidade a (comPsi base q Phi' x)) fun y => (q y).Psi) (x : Coordinate4) :
    prod (q x).Psi (AEquacaoDoCampoDaFronteira.onda base q (fun y => (q y).Psi) x)
      = a.mPsi ^ 2 * prod (q x).Psi (q x).Psi + escalar g x / 6 * prod (q x).Psi (q x).Psi
        + a.betatgl * media a.K (q x).Psi := by
  have hP : ContDiff ℝ ∞ fun y => (q y).Psi := contDiff_pi.mpr hq.Psi
  have e1 := (AEquacaoDoCampoDaFronteira.a_equacao_da_TGL volume a (by rw [hO]; exact isHermitian_one)
    hK base (fun i j => (hq.e i j).of_le (WithTop.coe_le_coe.mpr (show (1 : ℕ∞) ≤ ⊤ from le_top)))
    hq.R.continuous he
    (hP.of_le (WithTop.coe_le_coe.mpr (show (2 : ℕ∞) ≤ ⊤ from le_top)))).mp hs1 x
  set W := AEquacaoDoCampoDaFronteira.onda base q (fun y => (q y).Psi) x with hWd
  have hW : W = (a.mPsi ^ 2) • (q x).Psi + (escalar g x / 6) • (q x).Psi
      + a.betatgl • (a.K *ᵥ (q x).Psi) := by
    rw [hO, one_mulVec, hR x] at e1
    have h : ∀ (c : ℝ) (u : H4 → ℂ), ((c : ℝ) : ℂ) • u = c • u := fun c u => by
      funext i; simp
    rw [h, h, h] at e1
    rw [← e1]
    abel
  change forma _ W = a.mPsi ^ 2 * forma _ _ + escalar g x / 6 * forma _ _ + a.betatgl * forma _ _
  rw [hW, map_add, map_add, map_smul, map_smul, map_smul]
  rfl

/-- ★★★★ A CURVATURA LIDA EM `Ψ`: com `ξ = 1/6`, `O = 1`, `K` hermitiana e `A = 0`, se `Ψ` torna
    estacionária a ação da densidade completa e a métrica torna estacionário o funcional `F·R + ℓ`,
    então em todo ponto
    `R = 2κ²·(m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩ + ½|Dh|² + 2V − 2B·betatgl·ψ(w))`. -/
theorem a_curvatura_lida {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hV : ContDiff ℝ ∞ a.V) (hO : a.O = 1) (hK : a.K.IsHermitian) {B : Coordinate4 → ℝ}
    (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N m} (hq : Liso ∞ q)
    (he : ∀ x, (q x).e.det ≠ 0) (hdP : ∀ x μ, (q x).dPsi μ = d base μ (fun y => (q y).Psi) x)
    {g : TensorField4} (hge : g = metricaDe fun y => (q y).e) (hR : ∀ x, (q x).R = escalar g x)
    (hs1 : AEquacaoDoCampoDaFronteira.Estacionario volume
      (fun Phi' x => densidade a (comPsi base q Phi' x)) fun y => (q y).Psi)
    (hs2 : Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g)
    (x : Coordinate4) :
    escalar g x = 2 * a.kappa ^ 2 * (a.mPsi ^ 2 * prod (q x).Psi (q x).Psi
      + a.betatgl * media a.K (q x).Psi + 1 / 2 * contr (inversa g x) (higgs (q x))
      + 2 * a.V (q x).h - 2 * (B x * (a.betatgl * modular a.betatgl (q x).w))) := by
  have hg : Metrica g := hge ▸ a_metrica_da_moldura (fun i j => (hq.e i j).contDiffOn) he
  have hP : ContDiff ℝ ∞ fun y => (q y).Psi := contDiff_pi.mpr hq.Psi
  set W := AEquacaoDoCampoDaFronteira.onda base q (fun y => (q y).Psi) x with hWd
  have e2 : prod (q x).Psi W = _ := a_equacao_de_Psi_lida hO hK hq he hR hs1 x
  -- a rigidez e o seu `□`
  have hr : (fun x => rigidez a 0 (q x))
      = fun y => 1 / (2 * a.kappa ^ 2) - 1 / 6 * prod (q y).Psi (q y).Psi := by
    funext y
    simp only [rigidez, hO, media, one_mulVec, zero_mul, add_zero]
  have e3 := a_caixa_da_rigidez hq.e he hge hP (1 / (2 * a.kappa ^ 2)) x
  have e4 : ∑ i, ∑ j, inversa g x i j * prod (d base i (fun y => (q y).Psi) x)
      (d base j (fun y => (q y).Psi) x) = contr (inversa g x) (onda (q x)) := by
    simp only [contr, onda, hdP]
  -- o traço da equação da métrica
  have e5 := (a_equacao_de_einstein_da_TGL (A := fun _ => 0) hb hV contDiff_const hB hq hg).mp hs2 x
  have e6 := o_traco (F := fun x => rigidez a 0 (q x)) hg e5
  rw [hr, o_traco_total hg, e3, e4, ← hWd, e2] at e6
  have hx : rigidez a 0 (q x) = 1 / (2 * a.kappa ^ 2) - 1 / 6 * prod (q x).Psi (q x).Psi :=
    congrFun hr x
  have e7 : 1 / (2 * a.kappa ^ 2) * escalar g x = a.mPsi ^ 2 * prod (q x).Psi (q x).Psi
      + a.betatgl * media a.K (q x).Psi + 1 / 2 * contr (inversa g x) (higgs (q x))
      + 2 * a.V (q x).h - 2 * (B x * (a.betatgl * modular a.betatgl (q x).w)) := by
    rw [hx] at e6
    linear_combination -e6
  rw [← e7]
  field_simp

/-- ★★★★ `R = 2κ²·betatgl·⟨Ψ, KΨ⟩`: nas condições de `a_curvatura_lida`, com `m = 0`, `dh = 0`,
    `V(h) = 0` e `w = −1`. Leitura [INPUT]: `K` é uma matriz hermitiana qualquer; que ela seja o
    gerador modular é entrada. -/
theorem a_curvatura_e_betatgl_vezes_a_leitura {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hV : ContDiff ℝ ∞ a.V) (hO : a.O = 1) (hK : a.K.IsHermitian) (hm : a.mPsi = 0)
    {B : Coordinate4 → ℝ} (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N m} (hq : Liso ∞ q)
    (he : ∀ x, (q x).e.det ≠ 0) (hdP : ∀ x μ, (q x).dPsi μ = d base μ (fun y => (q y).Psi) x)
    (hh : ∀ x, (q x).dh = 0) (hV0 : ∀ x, a.V (q x).h = 0) (hw : ∀ x, (q x).w = -1)
    {g : TensorField4} (hge : g = metricaDe fun y => (q y).e) (hR : ∀ x, (q x).R = escalar g x)
    (hs1 : AEquacaoDoCampoDaFronteira.Estacionario volume
      (fun Phi' x => densidade a (comPsi base q Phi' x)) fun y => (q y).Psi)
    (hs2 : Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g)
    (x : Coordinate4) :
    escalar g x = 2 * a.kappa ^ 2 * (a.betatgl * media a.K (q x).Psi) := by
  have h1 : higgs (q x) = 0 := by ext i j; simp [higgs, hh x]
  rw [a_curvatura_lida hb hκ hV hO hK hB hq he hdP hge hR hs1 hs2 x, hm, hV0 x, hw x, h1,
    (as_quatro_propriedades hb).2.1]
  simp [contr]

/-- PAREDE ★★★ COM `Ψ` CONSTANTE A CURVATURA SOME: nas mesmas condições (com massa qualquer), se
    `dPsi = 0` em todo ponto e `Ψ ≠ 0` no ponto, as duas equações juntas obrigam `R = 0` e
    `m²|Ψ|² + betatgl·⟨Ψ, KΨ⟩ = 0` nele. Com variações livres de `Ψ`, a constante de
    `o_vacuo_da_fronteira` é nula nesse caso; o caso com um vínculo na ação, como `|Ψ| = 1`, está
    em `OVinculoDaFronteira`. -/
theorem com_Psi_constante_a_curvatura_some {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hV : ContDiff ℝ ∞ a.V) (hO : a.O = 1) (hK : a.K.IsHermitian) {B : Coordinate4 → ℝ}
    (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N m} (hq : Liso ∞ q)
    (he : ∀ x, (q x).e.det ≠ 0) (hdP : ∀ x μ, (q x).dPsi μ = d base μ (fun y => (q y).Psi) x)
    (hh : ∀ x, (q x).dh = 0) (hV0 : ∀ x, a.V (q x).h = 0) (hw : ∀ x, (q x).w = -1)
    {g : TensorField4} (hge : g = metricaDe fun y => (q y).e) (hR : ∀ x, (q x).R = escalar g x)
    (hs1 : AEquacaoDoCampoDaFronteira.Estacionario volume
      (fun Phi' x => densidade a (comPsi base q Phi' x)) fun y => (q y).Psi)
    (hs2 : Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g)
    (h0 : ∀ x, (q x).dPsi = 0) (x : Coordinate4) (hx : (q x).Psi ≠ 0) :
    escalar g x = 0 ∧ a.mPsi ^ 2 * prod (q x).Psi (q x).Psi + a.betatgl * media a.K (q x).Psi = 0 := by
  have h1 : higgs (q x) = 0 := by ext i j; simp [higgs, hh x]
  have e1 := a_curvatura_lida hb hκ hV hO hK hB hq he hdP hge hR hs1 hs2 x
  rw [hV0 x, hw x, h1, (as_quatro_propriedades hb).2.1] at e1
  have c0 : contr (inversa g x) 0 = 0 := by simp [contr]
  rw [c0] at e1
  have e2 := a_equacao_de_Psi_lida hO hK hq he hR hs1 x
  have hz : AEquacaoDoCampoDaFronteira.onda base q (fun y => (q y).Psi) x = 0 := by
    have hd : ∀ ν y, d base ν (fun y => (q y).Psi) y = 0 := fun ν y => by rw [← hdP, h0]; rfl
    unfold AEquacaoDoCampoDaFronteira.onda AEquacaoDoCampoDaFronteira.caixa
    simp only [hd, smul_zero, Finset.sum_const_zero]
    simp [d]
  have h2 : prod (q x).Psi (0 : H4 → ℂ) = 0 := by simp [prod]
  rw [hz, h2] at e2
  have hp : 0 < prod (q x).Psi (q x).Psi := by
    refine lt_of_le_of_ne ?_ fun h => hx (AEquacaoDoCampoDaFronteira.prod_definido _ h.symm)
    refine Finset.sum_nonneg fun i _ => ?_
    simp only [Complex.star_def, Complex.mul_re, Complex.conj_re, Complex.conj_im]
    nlinarith [mul_self_nonneg ((q x).Psi i).re, mul_self_nonneg ((q x).Psi i).im]
  set U := a.mPsi ^ 2 * prod (q x).Psi (q x).Psi + a.betatgl * media a.K (q x).Psi with hU
  have e3 : escalar g x = 2 * a.kappa ^ 2 * U := by rw [e1, hU]; ring
  have e4 : U * (1 + a.kappa ^ 2 * prod (q x).Psi (q x).Psi / 3) = 0 := by
    rw [e3] at e2
    linear_combination -e2
  have h3 : 0 < 1 + a.kappa ^ 2 * prod (q x).Psi (q x).Psi / 3 := by positivity
  have h4 : U = 0 := (mul_eq_zero.mp e4).resolve_right h3.ne'
  exact ⟨by rw [e3, h4, mul_zero], h4⟩

end TGLExt.ACurvaturaLidaEmPsi
