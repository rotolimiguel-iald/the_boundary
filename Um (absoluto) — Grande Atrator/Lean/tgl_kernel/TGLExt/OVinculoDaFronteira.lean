/-
  O VÍNCULO DA FRONTEIRA: |Ψ| = 1
  ===============================
  Em `ACurvaturaLidaEmPsi`, com variações livres, `Ψ` constante obriga `R = 0`. Aqui entra o vínculo
  `|Ψ| = 1`: só se varia ao longo da esfera, `⟨Ψ, η⟩ = 0`. Leitura [INPUT]: o vínculo é entrada.

  * ★★★ `o_principio_na_esfera` e ★★★★ `o_multiplicador`: estacionário na esfera ⇔ existe `lam(x)` com
      `(□ − m² − (R/6)·O)Ψ = betatgl·KΨ + lam·Ψ`.
    O multiplicador não é posto à mão: sai do princípio. Hipóteses: `|Ψ| = 1`, `O` e `K` hermitianas,
    a moldura `C¹` e invertível, `R` contínuo e `Ψ` lisa.
  * ★★★★ `o_vacuo_com_vinculo`: com `O = 1`, `K` hermitiana, `κ² ≠ 3`, `A = 0`, `Ψ = u` constante de
    norma um, sem os outros setores e em `w = −1`, `Ψ` (na esfera) e a métrica são estacionários ⇔
      `K u = ⟨u, Ku⟩·u`   e   `G_{ij} + Λ·g_{ij} = 0`,   `Λ = κ²/(1 − κ²/3)·(m² + betatgl·⟨u, Ku⟩)`.
    Nesse caso `u` é um autovetor de `K`, e `Λ` é lida no autovalor. Leitura [INPUT]: `K` é uma matriz
    hermitiana qualquer; que ela seja o gerador modular é entrada.
  * ★★★ `sem_massa_a_constante_e_betatgl_vezes_o_autovalor`: a aritmética do caso `m = 0`: com
    `κ > 0`, `κ² ≠ 3` e `betatgl > 0`, a expressão de `Λ` com `⟨u, Ku⟩ = k` é
    `κ²·betatgl·k/(1 − κ²/3)`, e é zero ⇔ `k = 0`.
  * ★★★ `o_espelho_inverte_o_autovalor`, `o_par_de_sinais_opostos`: uma conjugação `J u = U·ū` com
    `KU = −U·K̄` leva o autovalor `k` a `−k`, e com ele o sinal da parte de `K` em `Λ`; as
    expressões de `Λ` em `k` e em `−k` somam só o termo de massa.
  * ★★★ `a_curvatura_com_vinculo`: com `O = 1`, `κ² ≠ 3`, `A = 0`, `|Ψ| = 1`, `dh = 0`, `V(h) = 0` e
    `w = −1`, sobre as soluções da equação da métrica,
      `R = 2κ²/(1 − κ²/3)·(|∇Ψ|² + 2m² + 2betatgl·⟨Ψ, KΨ⟩)`.

  O que NÃO sai daqui: qual autovalor `k` a natureza escolhe. O valor de `Λ` depende dele e de `κ`.
  [KNOWN]: variação sobre uma esfera se faz nas direções tangentes. O espinor está desligado. Sem sorry,
  sem hipótese nomeada nova. `AFronteira` não é tocada.
-/
import TGLExt.ACurvaturaLidaEmPsi

set_option autoImplicit false

namespace TGLExt.OVinculoDaFronteira

open Matrix MeasureTheory Filter Topology
open Set (univ mem_univ)
open scoped ContDiff
open ChatgptAudit
open TGLExt.AVariacaoDeRicciEDoVolume TGLExt.AVariacaoNaMetrica TGLExt.ALagrangianaCompletaEmH4
  TGLExt.AEquacaoDeEinsteinDaTGL TGLExt.ACurvaturaLidaEmPsi
open TGLExt.AEquacaoDoCampoDaFronteira (d d_lisa ell variacao forma forma_apply comPsi peso potencial
  peso_simetrico raizG_pos raizG_lisa prod_definido)

variable {N m : ℕ}

/-! ## 1. O princípio na esfera -/

/-- `Ψ` é estacionário na esfera: a variação se anula nas direções tangentes, `⟨Ψ, η⟩ = 0`. -/
def EstacionarioNaEsfera (L : (Coordinate4 → H4 → ℂ) → Coordinate4 → ℝ)
    (Psi : Coordinate4 → H4 → ℂ) : Prop :=
  ∀ eta : Coordinate4 → H4 → ℂ, ContDiff ℝ ∞ eta → HasCompactSupport eta →
    (∀ x, prod (Psi x) (eta x) = 0) → HasDerivAt (variacao volume L Psi eta) 0 0

/-- ★★★ O PRINCÍPIO NA ESFERA: com `|Ψ| = 1`, estacionário nas direções tangentes ⇔ o lado de
    Euler–Lagrange é um múltiplo de `Ψ` em todo ponto. -/
theorem o_principio_na_esfera (s : ℝ) (a : Fin 4 → Fin 4 → Coordinate4 → ℝ)
    (ha : ∀ μ ν x, a μ ν x = a ν μ x) (hac : ∀ μ ν, ContDiff ℝ 1 (a μ ν))
    (P : Coordinate4 → (H4 → ℂ) →L[ℝ] (H4 → ℂ)) (hPc : Continuous P)
    (hP : ∀ x u w, forma u (P x w) = forma w (P x u)) {Psi : Coordinate4 → H4 → ℂ}
    (h1 : ContDiff ℝ ∞ Psi) (hn : ∀ x, prod (Psi x) (Psi x) = 1) :
    EstacionarioNaEsfera (ell base s a forma P) Psi ↔
      ∀ x, s • AEquacaoDoCampoDaFronteira.caixa base a Psi x + P x (Psi x)
        = (forma (Psi x) (s • AEquacaoDoCampoDaFronteira.caixa base a Psi x + P x (Psi x))) • Psi x := by
  have h2 : ContDiff ℝ 2 Psi := h1.of_le (WithTop.coe_le_coe.mpr (show (2 : ℕ∞) ≤ ⊤ from le_top))
  have fs : ∀ u w, forma u w = forma w u := fun u w => prod_troca u w
  set Z : Coordinate4 → H4 → ℂ :=
    fun x => s • AEquacaoDoCampoDaFronteira.caixa base a Psi x + P x (Psi x) with hZ
  have cZ : Continuous Z := by
    have hW : ∀ μ, ContDiff ℝ 1 fun y => ∑ ν, a μ ν y • d base ν Psi y := fun μ =>
      ContDiff.sum fun ν _ => (hac μ ν).smul (d_lisa base ν (n := 1) h2)
    have cc : Continuous (AEquacaoDoCampoDaFronteira.caixa base a Psi) :=
      continuous_finsetSum _ fun μ _ => (d_lisa base μ (n := 0) (by simpa using hW μ)).continuous
    exact (cc.const_smul s).add (hPc.clm_apply h2.continuous)
  have var : ∀ eta, ContDiff ℝ ∞ eta → HasCompactSupport eta →
      HasDerivAt (variacao volume (ell base s a forma P) Psi eta)
        (-2 * ∫ x, forma (eta x) (Z x)) 0 := fun eta he hc =>
    AEquacaoDoCampoDaFronteira.a_primeira_variacao volume base s a ha hac forma fs P hPc hP h2 he hc
  constructor
  · intro h
    -- a parte tangente do lado de Euler–Lagrange
    have key : ∀ (u : H4 → ℂ) (x : Coordinate4), forma u (Z x - forma (Psi x) (Z x) • Psi x) = 0 := by
      intro u
      have cf : Continuous fun x => forma u (Z x - forma (Psi x) (Z x) • Psi x) :=
        (forma u).continuous.comp (cZ.sub (((forma.continuous.comp h1.continuous).clm_apply cZ).smul
          h1.continuous))
      have hae : ∀ᵐ x ∂(volume : Measure Coordinate4),
          forma u (Z x - forma (Psi x) (Z x) • Psi x) = 0 := by
        refine ae_eq_zero_of_integral_contDiff_smul_eq_zero cf.locallyIntegrable fun g hg hgc => ?_
        have ht : ContDiff ℝ ∞ fun x => u - forma (Psi x) u • Psi x :=
          contDiff_const.sub (((forma.contDiff.comp h1).clm_apply contDiff_const).smul h1)
        have hc : HasCompactSupport fun x => g x • (u - forma (Psi x) u • Psi x) := hgc.smul_right
        have h0 : -2 * ∫ x, forma (g x • (u - forma (Psi x) u • Psi x)) (Z x) = 0 :=
          (var _ (hg.smul ht) hc).unique (h _ (hg.smul ht) hc fun x => by
          change forma (Psi x) (g x • (u - forma (Psi x) u • Psi x)) = 0
          rw [map_smul, map_sub, map_smul, forma_apply (Psi x) (Psi x), hn x]
          simp)
        have h3 : ∫ x, forma (g x • (u - forma (Psi x) u • Psi x)) (Z x) = 0 := by
          simpa only [neg_mul, neg_eq_zero, mul_eq_zero, OfNat.ofNat_ne_zero, false_or] using h0
        rw [← h3]
        refine integral_congr_ae (Eventually.of_forall fun x => ?_)
        simp only [map_smul, map_sub, _root_.smul_apply, _root_.sub_apply, smul_eq_mul]
        rw [fs u (Psi x)]
        ring
      exact fun x => congrFun ((Continuous.ae_eq_iff_eq volume cf continuous_const).mp hae) x
    exact fun x => sub_eq_zero.mp (prod_definido _ (key _ x))
  · intro h eta he hc ht
    refine (var eta he hc).congr_deriv ?_
    have : ∀ x, forma (eta x) (Z x) = 0 := fun x => by
      rw [show Z x = _ from h x, map_smul, fs (eta x) (Psi x), forma_apply (Psi x) (eta x), ht x,
        smul_zero]
    simp [this]

/-- ★★★★ O MULTIPLICADOR SAI DO PRINCÍPIO: com `|Ψ| = 1`, `Ψ` torna estacionária na esfera a ação da
    Lagrangiana lisa completa ⇔ `(□ − m² − (R/6)·O)Ψ − betatgl·KΨ` é múltiplo de `Ψ` em todo ponto. -/
theorem o_multiplicador (a : Acao m) (hO : a.O.IsHermitian) (hK : a.K.IsHermitian)
    {q : Coordinate4 → Campos N m} (hq : ∀ i j, ContDiff ℝ 1 fun x => (q x).e i j)
    (hR : Continuous fun x => (q x).R) (he : ∀ x, (q x).e.det ≠ 0) {Psi : Coordinate4 → H4 → ℂ}
    (hP : ContDiff ℝ ∞ Psi) (hn : ∀ x, prod (Psi x) (Psi x) = 1) :
    EstacionarioNaEsfera (fun Phi' x => densidade a (comPsi base q Phi' x)) Psi ↔
      ∃ lam : Coordinate4 → ℝ, ∀ x, AEquacaoDoCampoDaFronteira.onda base q Psi x
          + operadorDoCampo a (q x) *ᵥ Psi x = lam x • Psi x := by
  have h1 : ∀ eta, variacao volume (fun Phi' x => densidade a (comPsi base q Phi' x)) Psi eta
      = variacao volume (ell base (-1) (peso q) forma (potencial a q)) Psi eta := by
    intro eta
    funext t
    unfold variacao
    refine integral_congr_ae (Eventually.of_forall fun x => ?_)
    simp only [AEquacaoDoCampoDaFronteira.a_densidade_se_separa]
    ring
  have h2 : EstacionarioNaEsfera (fun Phi' x => densidade a (comPsi base q Phi' x)) Psi ↔
      EstacionarioNaEsfera (ell base (-1) (peso q) forma (potencial a q)) Psi := by
    simp only [EstacionarioNaEsfera, h1]
  have hH := fun x => AEquacaoDoCampoDaFronteira.o_operador_e_hermitiano a hO hK (q x)
  have hw : ∀ μ ν, ContDiff ℝ 1 (peso q μ ν) := fun μ ν => (raizG_lisa hq he).mul
    (ContDiff.sum fun b _ => ((hq μ b).mul contDiff_const).mul (hq ν b))
  have hc : Continuous fun x => operadorDoCampo a (q x) := by
    unfold operadorDoCampo
    have : Continuous fun x => (((q x).R / 6 : ℝ) : ℂ) :=
      Complex.continuous_ofReal.comp (hR.div_const 6)
    exact ((continuous_const.add (this.smul continuous_const)).add continuous_const).neg
  have hPc : Continuous (potencial a q) := by
    unfold potencial
    exact (raizG_lisa (n := 1) hq he).continuous.smul
      (AEquacaoDoCampoDaFronteira.aplica.continuous.comp hc.neg)
  have hPs : ∀ x u w, forma u (potencial a q x w) = forma w (potencial a q x u) := by
    intro x u w
    simp only [potencial, _root_.smul_apply, map_smul, map_neg, _root_.neg_apply, smul_eq_mul]
    congr 2
    exact AEquacaoDoCampoDaFronteira.o_hermitiano_passa (hH x) u w
  rw [h2, o_principio_na_esfera (-1) (peso q) (peso_simetrico q) hw (potencial a q) hPc hPs hP hn]
  -- `Z = −√−g·(□Ψ + ℒ_φΨ)`
  have hZ : ∀ x, (-1 : ℝ) • AEquacaoDoCampoDaFronteira.caixa base (peso q) Psi x
      + potencial a q x (Psi x) = (-raizG (q x)) • (AEquacaoDoCampoDaFronteira.onda base q Psi x
          + operadorDoCampo a (q x) *ᵥ Psi x) := by
    intro x
    have hv := (raizG_pos (he x)).ne'
    have e1 : AEquacaoDoCampoDaFronteira.caixa base (peso q) Psi x
        = raizG (q x) • AEquacaoDoCampoDaFronteira.onda base q Psi x := by
      rw [AEquacaoDoCampoDaFronteira.onda, smul_smul, mul_inv_cancel₀ hv, one_smul]
    have e2 : potencial a q x (Psi x)
        = -(raizG (q x) • (operadorDoCampo a (q x) *ᵥ Psi x)) := by
      simp only [potencial, _root_.smul_apply, map_neg, _root_.neg_apply,
        AEquacaoDoCampoDaFronteira.aplica_apply, smul_neg]
    rw [e1, e2, neg_one_smul, neg_smul, smul_add, neg_add]
  constructor
  · intro h
    refine ⟨fun x => forma (Psi x) (AEquacaoDoCampoDaFronteira.onda base q Psi x
      + operadorDoCampo a (q x) *ᵥ Psi x), fun x => ?_⟩
    have h3 := h x
    rw [hZ x, map_smul, smul_eq_mul, mul_smul] at h3
    exact smul_right_injective _ (neg_ne_zero.mpr (raizG_pos (he x)).ne') h3
  · rintro ⟨lam, h⟩ x
    rw [hZ x, h x, map_smul, map_smul, forma_apply, hn x]
    simp [smul_smul]

/-! ## 2. O vácuo com o vínculo -/

/-- ★★★★ O VÁCUO DA FRONTEIRA COM O VÍNCULO: com `O = 1`, `K` hermitiana, `κ² ≠ 3`, `A = 0`, `Ψ = u`
    constante de norma um, os outros setores parados e `w = −1`, `Ψ` é estacionário na esfera e a
    métrica é estacionária ⇔ `u` é autovetor de `K` e `G_{ij} = −Λ·g_{ij}` com
    `Λ = κ²/(1 − κ²/3)·(m² + betatgl·⟨u, Ku⟩)`. -/
theorem o_vacuo_com_vinculo {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hκ3 : a.kappa ^ 2 ≠ 3) (hV : ContDiff ℝ ∞ a.V) (hO : a.O = 1) (hK : a.K.IsHermitian)
    {B : Coordinate4 → ℝ} (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N m} (hq : Liso ∞ q)
    (he : ∀ x, (q x).e.det ≠ 0) {g : TensorField4} (hge : g = metricaDe fun y => (q y).e)
    {u : H4 → ℂ} (hu : prod u u = 1) (hPsi : ∀ x, (q x).Psi = u) (hdP : ∀ x, (q x).dPsi = 0)
    (hF : ∀ x c, (q x).F c = 0) (hA : ∀ x, Phi (q x) = 0) (hh : ∀ x, (q x).dh = 0)
    (hV0 : ∀ x, a.V (q x).h = 0) (hw : ∀ x, (q x).w = -1) :
    (EstacionarioNaEsfera (fun Phi' x => densidade a (comPsi base q Phi' x)) (fun _ => u) ∧
        Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g) ↔
      a.K *ᵥ u = media a.K u • u ∧
        ∀ x, einstein g x = -(a.kappa ^ 2 / (1 - a.kappa ^ 2 / 3)
          * (a.mPsi ^ 2 + a.betatgl * media a.K u)) • g x := by
  have hg : Metrica g := hge ▸ a_metrica_da_moldura (fun i j => (hq.e i j).contDiffOn) he
  refine and_congr ?_ ?_
  · rw [o_multiplicador a (by rw [hO]; exact isHermitian_one) hK
      (fun i j => (hq.e i j).of_le (WithTop.coe_le_coe.mpr (show (1 : ℕ∞) ≤ ⊤ from le_top)))
      hq.R.continuous he contDiff_const fun _ => hu]
    have hz : ∀ x, AEquacaoDoCampoDaFronteira.onda base q (fun _ => u) x = 0 := by
      intro x
      have hd : ∀ ν y, d base ν (fun _ : Coordinate4 => u) y = 0 := fun ν y => by simp [d]
      unfold AEquacaoDoCampoDaFronteira.onda AEquacaoDoCampoDaFronteira.caixa
      simp only [hd, smul_zero, Finset.sum_const_zero]
      simp [d]
    have hop : ∀ x, operadorDoCampo a (q x) *ᵥ u
        = -((a.mPsi ^ 2 + (q x).R / 6) • u + a.betatgl • (a.K *ᵥ u)) := by
      intro x
      have h : ∀ (c : ℝ) (v : H4 → ℂ), ((c : ℝ) : ℂ) • v = c • v := fun c v => by
        funext i; simp
      rw [operadorDoCampo, neg_mulVec, add_mulVec, add_mulVec, smul_mulVec, smul_mulVec, smul_mulVec,
        hO, one_mulVec, h, h, h, add_smul]
    simp only [hz, hop, zero_add]
    constructor
    · rintro ⟨lam, h⟩
      -- `Ku = c·u`, e `c = ⟨u, Ku⟩`
      set c : ℝ := -(a.betatgl⁻¹ * (lam 0 + (a.mPsi ^ 2 + (q 0).R / 6))) with hc
      have h1 : a.betatgl • (a.K *ᵥ u) = (-(lam 0 + (a.mPsi ^ 2 + (q 0).R / 6))) • u := by
        have h2 : a.betatgl • (a.K *ᵥ u)
            = -(-((a.mPsi ^ 2 + (q 0).R / 6) • u + a.betatgl • (a.K *ᵥ u)))
              - (a.mPsi ^ 2 + (q 0).R / 6) • u := by abel
        rw [h2, h 0]
        module
      have h3 : a.K *ᵥ u = c • u := by
        have := congrArg (fun v => a.betatgl⁻¹ • v) h1
        simp only [smul_smul] at this
        rw [inv_mul_cancel₀ hb.ne', one_smul, mul_neg] at this
        exact this
      have h4 : media a.K u = c := by
        change forma u (a.K *ᵥ u) = c
        rw [h3, map_smul, forma_apply, hu, smul_eq_mul, mul_one]
      rw [h4]
      exact h3
    · intro h
      refine ⟨fun x => -(a.mPsi ^ 2 + (q x).R / 6 + a.betatgl * media a.K u), fun x => ?_⟩
      rw [h, smul_smul, ← add_smul, neg_smul]
  · have ho : ∀ x, media a.O (q x).Psi = 1 := fun x => by
      rw [hPsi, hO, media, one_mulVec, hu]
    have h1 := o_vacuo_da_fronteira hb hκ hV hB hq hg ho (by rwa [mul_one]) hF hh hA hdP
    rw [h1]
    refine forall_congr' fun x => ?_
    rw [hV0 x, hw x, hPsi x, hu, (as_quatro_propriedades hb).2.1]
    simp only [mul_one, zero_add, mul_zero, sub_zero]

/-- ★★★ A ARITMÉTICA DO CASO SEM MASSA: com `κ > 0`, `κ² ≠ 3` e `betatgl > 0`,
    `κ²/(1 − κ²/3)·(0² + betatgl·k) = κ²·betatgl·k/(1 − κ²/3)`, e esse número é zero ⇔ `k = 0`.
    É a constante `Λ` de `o_vacuo_com_vinculo` com `m = 0` e `⟨u, Ku⟩ = k`. -/
theorem sem_massa_a_constante_e_betatgl_vezes_o_autovalor {κ betatgl k : ℝ} (hκ : 0 < κ)
    (hκ3 : κ ^ 2 ≠ 3) (hb : 0 < betatgl) :
    κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k)
        = κ ^ 2 * betatgl * k / (1 - κ ^ 2 / 3) ∧
      (κ ^ 2 / (1 - κ ^ 2 / 3) * ((0 : ℝ) ^ 2 + betatgl * k) = 0 ↔ k = 0) := by
  have h1 : 1 - κ ^ 2 / 3 ≠ 0 := fun h => hκ3 (by linarith)
  refine ⟨by ring, ?_⟩
  have h2 : κ ^ 2 / (1 - κ ^ 2 / 3) ≠ 0 := div_ne_zero (pow_ne_zero 2 hκ.ne') h1
  rw [mul_eq_zero, or_iff_right h2]
  simp [hb.ne']

/-- ★★★ O ESPELHO TROCA O SINAL DA CONSTANTE: se `J u = U·ū` inverte `K`
    (`KU = −U·K̄`, isto é, `JKJ = −K`), então `J` leva um autovetor de autovalor real `k` a um de
    autovalor `−k`. -/
theorem o_espelho_inverte_o_autovalor {K U : Matrix H4 H4 ℂ} (h : K * U = -(U * K.map star))
    {u : H4 → ℂ} {k : ℝ} (hu : K *ᵥ u = k • u) :
    K *ᵥ (U *ᵥ star u) = (-k) • (U *ᵥ star u) := by
  have h1 : K.map star *ᵥ star u = k • star u := by
    have h2 : K.map star *ᵥ star u = star (K *ᵥ u) := by
      funext i
      simp [mulVec, dotProduct, star_sum]
    rw [h2, hu]
    funext i
    simp
  rw [mulVec_mulVec, h, neg_mulVec, ← mulVec_mulVec, h1, mulVec_smul, neg_smul]

/-- ★★ O par `k`, `−k` tem constantes que somam só o termo de massa; sem massa elas se cancelam. -/
theorem o_par_de_sinais_opostos (κ betatgl M k : ℝ) :
    κ ^ 2 / (1 - κ ^ 2 / 3) * (M ^ 2 + betatgl * k)
        + κ ^ 2 / (1 - κ ^ 2 / 3) * (M ^ 2 + betatgl * -k)
      = 2 * (κ ^ 2 / (1 - κ ^ 2 / 3) * M ^ 2) := by
  ring

/-! ## 3. A curvatura com o vínculo -/

theorem o_traco_de_einstein {g : TensorField4} (hg : Metrica g) (x : Coordinate4) :
    contr (inversa g x) (einstein g x) = -escalar g x := by
  have : einstein g x = coordinateRicci (lc g) x - (escalar g x / 2) • g x := rfl
  rw [this, contr_sub, contr_smul, contr_inversa_metrica hg]
  change escalar g x - _ = _
  ring

/-- ★★★ A CURVATURA COM O VÍNCULO: com `O = 1`, `|Ψ| = 1`, sem Higgs e em `w = −1`, sobre as soluções da
    equação da métrica `R = 2κ²/(1 − κ²/3)·(|∇Ψ|² + 2m² + 2betatgl·⟨Ψ, KΨ⟩)`. -/
theorem a_curvatura_com_vinculo {a : Acao m} (hb : 0 < a.betatgl) (hκ : 0 < a.kappa)
    (hκ3 : a.kappa ^ 2 ≠ 3) (hV : ContDiff ℝ ∞ a.V) (hO : a.O = 1) {B : Coordinate4 → ℝ}
    (hB : ContDiff ℝ ∞ B) {q : Coordinate4 → Campos N m} (hq : Liso ∞ q) {g : TensorField4}
    (hg : Metrica g) (hn : ∀ x, prod (q x).Psi (q x).Psi = 1) (hh : ∀ x, (q x).dh = 0)
    (hV0 : ∀ x, a.V (q x).h = 0) (hw : ∀ x, (q x).w = -1)
    (hs : Estacionaria (fun x => rigidez a 0 (q x)) (fun x => resto a (B x) (q x)) g)
    (x : Coordinate4) :
    escalar g x = 2 * a.kappa ^ 2 / (1 - a.kappa ^ 2 / 3)
      * (contr (inversa g x) (onda (q x)) + 2 * a.mPsi ^ 2
        + 2 * (a.betatgl * media a.K (q x).Psi)) := by
  have ho : ∀ x, media a.O (q x).Psi = 1 := fun x => by rw [hO, media, one_mulVec, hn]
  have h1 := (einstein_com_G_efetivo hb hκ hV hB hq hg ho (by rwa [mul_one])).mp hs x
  have h2 := congrArg (contr (inversa g x)) h1
  have h3 : higgs (q x) = 0 := by ext i j; simp [higgs, hh x]
  have c0 : contr (inversa g x) 0 = 0 := by simp [contr]
  rw [o_traco_de_einstein hg, contr_smul, o_traco_total hg, h3, c0, hV0 x, hn x, hw x,
    (as_quatro_propriedades hb).2.1, mul_one] at h2
  rw [← neg_neg (escalar g x), h2]
  ring

end TGLExt.OVinculoDaFronteira
