import TGLExt.ACinematicaDoAtlasCurvo
import TGLExt.LiganteLeiCampoCurvoTestemunha

/-!
# O Clausius local é a lei de campo no ponto

Caso curvo da ponte com Einstein. Sobre `ACinematicaDoAtlasCurvo` e `LiganteLeiCampoCurvoTestemunha`.
Em `ACinematicaDoAtlasCurvo.namedAtlasH3_da_covariancia_local`, a H3 nomeada no atlas curvo segue de
duas hipóteses: a covariância local do predicado de Clausius sob a ação do grupo das cunhas,
transportada pela moldura do registro em cada ponto, e a H3 nas duas direções nulas de base de cada
ponto. Este módulo caracteriza a primeira hipótese e o par. Onde se usa o balanço nulo, as cartas são
abertas.

1. Em cada tela `(i, x, d)` do atlas, o predicado de Clausius (a lei de área da H3) equivale ao
   balanço nulo `η·Ric(d, d) = 2π·T(d, d)`, isto é, a `Q(d, d) = 0` para o tensor
   `Q = η·Ric − 2π·T` do ponto (`clausius_na_tela_sse_balanco`).
2. A covariância local é tudo ou nada em cada ponto: ela vale se e só se, em cada ponto, o balanço
   vale em toda direção nula do ponto ou não vale em nenhuma (`a_covariancia_local_sse_tudo_ou_nada`).
3. Valer em toda direção nula do ponto é a lei de campo no ponto: `Q = c·g` para algum número `c`
   (`tudo_no_ponto_sse_lei_no_ponto`, pela rigidez do cone nulo). Logo a covariância local é, ponto a
   ponto, a lei de campo ou a recusa de Clausius em toda direção
   (`a_covariancia_local_e_a_lei_no_ponto`).
4. As duas hipóteses de `ACinematicaDoAtlasCurvo`, juntas, são exatamente a H3 nomeada
   (`as_duas_hipoteses_sao_a_h3`), e a H3 nomeada é exatamente a lei de campo em todo ponto
   (`a_h3_nomeada_sse_a_lei_no_ponto`); com `η ≠ 0`, a fonte conservada e o domínio aberto e conexo, a lei
   em todo ponto é Einstein com uma constante cosmológica na carta, e de volta
   (`a_lei_no_ponto_sse_einstein`); com `η ≠ 0`, no atlas suave selecionado e conexo, de cartas abertas
   e conexas e fonte conservada, a H3 nomeada é Einstein com uma única constante, e de volta
   (`a_h3_nomeada_sse_a_lei_de_campo_global`).
   O vácuo plano é uma solução global (`o_vacuo_plano_e_solucao_global`).
5. Parede (`o_feixe_de_luz`): um feixe de luz (poeira nula `T = k ⊗ k`, `k = (1, −1, 0, 0)`) no
   espaço plano, com a métrica do vácuo e a fonte conservada. Clausius vale em todo ponto na direção
   do próprio feixe e falha em todo ponto na direção `(1, 0, 1, 0)`; a covariância local, a H3 nomeada
   e a lei de campo falham. A métrica é a do vácuo, onde as
   três valem: a covariância local não é consequência da métrica; depende da fonte.

Estatuto: [REAL] o compilado. O que está provado são equivalências: a covariância local é, em cada
ponto, a lei de campo no ponto (com `η ≠ 0`, Einstein com o termo em `g` livre no ponto) ou a falha do
balanço em toda direção nula do ponto; junto com a H3 nas direções de base, é a lei de campo em todo
ponto. [OPEN]: a covariância local do predicado de Clausius; a dinâmica do caso curvo (uma rede de
cunhas num espaço-tempo curvo, com Bisognano–Wichmann e KMS); a solução global da lei de campo
fora da classe homogênea e isotrópica (o vácuo plano é o caso trivial; a classe de FLRW plana está
em `TGLExt.ACosmologiaEOProblemaDeCauchy`).
-/
set_option autoImplicit false
set_option maxHeartbeats 2400000

namespace TGLExt.OClausiusLocalEALeiNoPonto

open Matrix Filter Topology Set TGLExt ChatgptAudit
open ChatgptAudit.GeneralMetric ChatgptAudit.GeneralClausius ChatgptAudit.GravitationalRecord
open ChatgptAudit.ChartGluing ChatgptAudit.SmoothAtlasGluing ChatgptAudit.TopologicalGluing
open ChatgptAudit.UnifiedRecorded ChatgptAudit.Micro021 ChatgptAudit.F23CurvedFieldLigand
open ChatgptAudit.GeneralSourceEinstein
open F1Fecho.OrbitalSpatial ChatgptAudit.WignerOrbit016 ChatgptAudit.WignerRapidityMeasure016
open TGLExt.QuedaSemGeometria TGLExt.ACinematicaDoAtlasCurvo
open ChatgptAudit.Flow019 ChatgptAudit.Flow020
open ChatgptAudit.AngularTensorCodec ChatgptAudit.FiniteCoordinates
open ChatgptAudit.FiniteResponseRecord ChatgptAudit.FullSourceResponse ChatgptAudit.SignedCoverage

noncomputable section

/-! ## 0. Contas na forma quadrática -/

theorem tq_smul_sub_smul (a b : ℝ) (A B : Tensor4) (v : Coordinate4) :
    tensorQuad (a • A - b • B) v = a * tensorQuad A v - b * tensorQuad B v := by
  simp only [tensorQuad, Matrix.sub_mulVec, Matrix.smul_mulVec, dotProduct_sub, dotProduct_smul,
    smul_eq_mul]

theorem tq_smul_vetor (A : Tensor4) (c : ℝ) (v : Coordinate4) :
    tensorQuad A (c • v) = c * c * tensorQuad A v := by
  simp only [tensorQuad, Matrix.mulVec_smul, dotProduct_smul, smul_dotProduct, smul_eq_mul]
  ring

theorem tq_smul_tensor (A : Tensor4) (c : ℝ) (v : Coordinate4) :
    tensorQuad (c • A) v = c * tensorQuad A v := by
  simp only [tensorQuad, Matrix.smul_mulVec, dotProduct_smul, smul_eq_mul]

theorem tq_zero_vetor (A : Tensor4) : tensorQuad A 0 = 0 := by
  simp [tensorQuad]

/-! ## 1. Clausius numa tela é o balanço nulo -/

/-- O tensor do balanço de Clausius num ponto: `Q = η·Ric − 2π·T`. -/
def balancoNulo {U : Set Coordinate4} (eta : ℝ) (R : GravitationalResponseRecord U)
    (x : Coordinate4) : Tensor4 :=
  eta • coordinateRicci (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) x -
    (2 * Real.pi) • recordSource R x

variable {ι : Type}

/-- [KERNEL] ★★ CLAUSIUS NUMA TELA É O BALANÇO NULO: na tela `(i, x, d)` do atlas, o predicado de
    Clausius da H3 nomeada vale se e só se `Q(d, d) = 0`, com `Q = η·Ric − 2π·T` no ponto `x`. -/
theorem clausius_na_tela_sse_balanco' (eta : ℝ) (U : ι → Set Coordinate4)
    (hopenU : ∀ i, IsOpen (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i)))
    (i : ι) (x : Coordinate4) (hx : x ∈ U i) (d : Coordinate4) (hv : d ≠ 0)
    (hn : tensorQuad (recordMetric (R i) x) d = 0) :
    H3Pred eta U R screens ⟨(i, x, d), hx, hv, hn⟩ ↔
      tensorQuad (balancoNulo eta (R i) x) d = 0 := by
  show Tendsto (fun t => microscopicAreaError (unifiedPreparation (R i) x d) eta
      (inducedArea (recordMetric (R i)) (screens i x hx d hv hn).curve
        (screens i x hx d hv hn).screen.vectors) t / t ^ 2) (𝓝[<] (0 : ℝ)) (𝓝 0) ↔ _
  rw [unified_area_matching_iff (R i) x d eta _]
  have hLor := record_metric_lorentz (R i)
  have hg := record_metric_smooth (R i)
  have hgi := constructed_metric_inverse_smooth (U i) (recordMetric (R i)) hg hLor
  have hGc := levi_civita_field_smooth (U i) (hopenU i) _ _ hg hgi
  have ht := levi_civita_field_torsion_free (U i) (hopenU i) (recordMetric (R i))
    (metricInverse (recordMetric (R i))) (record_metric_symmetric (R i)) x hx
  refine (general_source_area_matching_iff_ricci (screens i x hx d hv hn) (recordSource (R i)) eta
    (hopenU i) hg hGc ht (hLor x hx) (record_source_symmetric (R i) x hx) hn).trans ?_
  unfold balancoNulo
  rw [tq_smul_sub_smul]
  constructor
  · intro h
    linarith
  · intro h
    linarith

/-- [KERNEL] ★★ A mesma equivalência, para toda tela `p` do índice da H3. -/
theorem clausius_na_tela_sse_balanco (eta : ℝ) (U : ι → Set Coordinate4)
    (hopenU : ∀ i, IsOpen (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) (p : H3Index U R) :
    H3Pred eta U R screens p ↔ tensorQuad (balancoNulo eta (R p.1.1) p.1.2.1) p.1.2.2 = 0 :=
  clausius_na_tela_sse_balanco' eta U hopenU R screens p.1.1 p.1.2.1 p.2.1 p.1.2.2 p.2.2.1 p.2.2.2

/-! ## 2. A covariância local é tudo ou nada em cada ponto -/

/-- A hipótese de `ACinematicaDoAtlasCurvo.namedAtlasH3_da_covariancia_local`: o predicado de Clausius
    é covariante sob a ação local do grupo das cunhas, transportada pela moldura do registro. -/
def CovarianciaLocal (eta : ℝ) (U : ι → Set Coordinate4) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) : Prop :=
  ∀ (f : ι → Coordinate4 → generatedLorentz) (w : H3Index U R),
    H3Pred eta U R screens w → H3Pred eta U R screens (f • w)

/-- Tudo ou nada no ponto `x`: o balanço vale em toda direção nula de `x`, ou em nenhuma. -/
def TudoOuNada {U : Set Coordinate4} (eta : ℝ) (R : GravitationalResponseRecord U)
    (x : Coordinate4) : Prop :=
  (∀ d : Coordinate4, d ≠ 0 → tensorQuad (recordMetric R x) d = 0 →
      tensorQuad (balancoNulo eta R x) d = 0) ∨
    (∀ d : Coordinate4, d ≠ 0 → tensorQuad (recordMetric R x) d = 0 →
      tensorQuad (balancoNulo eta R x) d ≠ 0)

theorem inv_mulVec_lorentz (L : LorentzGrp) (v : Fin 4 → ℝ) :
    (L⁻¹).val *ᵥ (L.val *ᵥ v) = v := by
  rw [Matrix.mulVec_mulVec, ← lorentzGrp_mul_val, inv_mul_cancel, lorentzGrp_one_val,
    Matrix.one_mulVec]

/-- [KERNEL] ★★ DUAS DIREÇÕES NULAS DO MESMO PONTO DIFEREM PELO GRUPO DAS CUNHAS, A MENOS DO SINAL:
    se `e` é inversível e `d₀` e `d` são nulas e não nulas para `eᵀ η e`, então `d = σ·e⁻¹ L e d₀` com `L` no grupo das
    cunhas e `σ = ±1`. -/
theorem transporte_entre_nulas (e : Matrix (Fin 4) (Fin 4) ℝ) (he : IsUnit e.det)
    (d₀ d : Coordinate4) (h0ne : d₀ ≠ 0) (h0 : tensorQuad (eᵀ * eta4 * e) d₀ = 0)
    (hne : d ≠ 0) (h : tensorQuad (eᵀ * eta4 * e) d = 0) :
    ∃ L : LorentzGrp, L ∈ generatedLorentz ∧ ∃ σ : ℝ, (σ = 1 ∨ σ = -1) ∧
      d = σ • (e⁻¹ *ᵥ (L.val *ᵥ (e *ᵥ d₀))) := by
  have nz : ∀ v : Coordinate4, v ≠ 0 → e *ᵥ v ≠ 0 := by
    intro v hv hz
    exact hv (Matrix.eq_zero_of_mulVec_eq_zero he.ne_zero hz)
  have nul : ∀ v : Coordinate4, tensorQuad (eᵀ * eta4 * e) v = 0 → tensorQuad eta4 (e *ᵥ v) = 0 := by
    intro v hv
    rw [← tensorQuad_congruence]
    exact hv
  obtain ⟨σ₀, hσ₀, L₀, hL₀, hd₀⟩ := transitivo_nas_nulas _ (nul d₀ h0) (nz d₀ h0ne)
  obtain ⟨σ, hσ, L, hL, hd⟩ := transitivo_nas_nulas _ (nul d h) (nz d hne)
  refine ⟨L * L₀⁻¹, generatedLorentz.mul_mem hL (generatedLorentz.inv_mem hL₀), σ * σ₀, ?_, ?_⟩
  · rcases hσ with rfl | rfl <;> rcases hσ₀ with rfl | rfl <;> norm_num
  · have hsq : σ₀ * σ₀ = 1 := by rcases hσ₀ with rfl | rfl <;> norm_num
    have key : (L * L₀⁻¹).val *ᵥ (e *ᵥ d₀) = σ₀ • (L.val *ᵥ nulaBase) := by
      rw [← hd₀, lorentzGrp_mul_val, ← Matrix.mulVec_mulVec, inv_mulVec_lorentz,
        Matrix.mulVec_smul]
    have hed : e *ᵥ d = (σ * σ₀) • ((L * L₀⁻¹).val *ᵥ (e *ᵥ d₀)) := by
      rw [key, ← hd, Matrix.mulVec_smul, smul_smul]
      rw [show σ * σ₀ * σ₀ = σ by rw [mul_assoc, hsq, mul_one]]
    calc d = e⁻¹ *ᵥ (e *ᵥ d) := (inv_mulVec_cancel he d).symm
      _ = (σ * σ₀) • (e⁻¹ *ᵥ ((L * L₀⁻¹).val *ᵥ (e *ᵥ d₀))) := by
        rw [hed, Matrix.mulVec_smul]

/-- A covariância local, lida no vetor: o balanço passa de `d` a `e⁻¹ L e d`. -/
theorem covariancia_no_vetor {eta : ℝ} {U : ι → Set Coordinate4} (hopenU : ∀ i, IsOpen (U i))
    {R : ∀ i, GravitationalResponseRecord (U i)}
    {screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))}
    (hcov : CovarianciaLocal eta U R screens) (i : ι) (x : Coordinate4) (hx : x ∈ U i)
    (L : LorentzGrp) (hL : L ∈ generatedLorentz) (d : Coordinate4) (hv : d ≠ 0)
    (hn : tensorQuad (recordMetric (R i) x) d = 0)
    (hB : tensorQuad (balancoNulo eta (R i) x) d = 0) :
    tensorQuad (balancoNulo eta (R i) x)
      ((moldura (R i) x)⁻¹ *ᵥ (L.val *ᵥ (moldura (R i) x *ᵥ d))) = 0 := by
  let w : H3Index U R := ⟨(i, x, d), hx, hv, hn⟩
  let f : ι → Coordinate4 → generatedLorentz := fun _ _ => ⟨L, hL⟩
  have hw : H3Pred eta U R screens w :=
    (clausius_na_tela_sse_balanco' eta U hopenU R screens i x hx d hv hn).2 hB
  exact (clausius_na_tela_sse_balanco eta U hopenU R screens (f • w)).1 (hcov f w hw)

/-- [KERNEL] ★★★ A COVARIÂNCIA LOCAL É TUDO OU NADA: o predicado de Clausius é covariante sob a ação
    local do grupo das cunhas se e só se, em cada ponto de cada carta, o balanço nulo vale em toda
    direção nula do ponto ou não vale em nenhuma. -/
theorem a_covariancia_local_sse_tudo_ou_nada (eta : ℝ) (U : ι → Set Coordinate4)
    (hopenU : ∀ i, IsOpen (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) :
    CovarianciaLocal eta U R screens ↔ ∀ i x, x ∈ U i → TudoOuNada eta (R i) x := by
  constructor
  · intro hcov i x hx
    by_cases h : ∃ d₀ : Coordinate4, d₀ ≠ 0 ∧ tensorQuad (recordMetric (R i) x) d₀ = 0 ∧
        tensorQuad (balancoNulo eta (R i) x) d₀ = 0
    · left
      obtain ⟨d₀, h0ne, h0n, h0B⟩ := h
      intro d hne hn
      obtain ⟨he, hg⟩ := moldura_spec (R i) hx
      have h0n' : tensorQuad ((moldura (R i) x)ᵀ * eta4 * moldura (R i) x) d₀ = 0 := by
        rw [← hg]
        exact h0n
      have hn' : tensorQuad ((moldura (R i) x)ᵀ * eta4 * moldura (R i) x) d = 0 := by
        rw [← hg]
        exact hn
      obtain ⟨L, hL, σ, hσ, hd⟩ := transporte_entre_nulas _ he d₀ d h0ne h0n' hne hn'
      have hc := covariancia_no_vetor hopenU hcov i x hx L hL d₀ h0ne h0n h0B
      rw [hd, tq_smul_vetor, hc, mul_zero]
    · right
      intro d hne hn hB
      exact h ⟨d, hne, hn, hB⟩
  · intro hall f w hw
    have hB : tensorQuad (balancoNulo eta (R w.1.1) w.1.2.1) w.1.2.2 = 0 :=
      (clausius_na_tela_sse_balanco eta U hopenU R screens w).1 hw
    refine (clausius_na_tela_sse_balanco eta U hopenU R screens (f • w)).2 ?_
    rcases hall w.1.1 w.1.2.1 w.2.1 with hT | hN
    · exact hT _ (f • w).2.2.1 (f • w).2.2.2
    · exact absurd hB (hN w.1.2.2 w.2.2.1 w.2.2.2)

/-! ## 3. Tudo no ponto é a lei de campo no ponto -/

/-- O tensor do balanço é simétrico (Ricci de Levi-Civita e a fonte do registro são simétricos). -/
theorem balanco_simetrico (eta : ℝ) {U : Set Coordinate4} (hU : IsOpen U)
    (R : GravitationalResponseRecord U) {x : Coordinate4} (hx : x ∈ U) :
    (balancoNulo eta R x)ᵀ = balancoNulo eta R x := by
  have hLor := record_metric_lorentz R
  have hg := record_metric_smooth R
  have hgi := constructed_metric_inverse_smooth U (recordMetric R) hg hLor
  have hG := levi_civita_field_smooth U hU _ _ hg hgi
  have hm : MetricCompatibleOn U (recordMetric R)
      (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) :=
    levi_civita_field_metric_compatible U hU (recordMetric R) (metricInverse (recordMetric R))
      (record_metric_symmetric R)
      (fun y hy => constructed_metric_inverse_left (recordMetric R) y (hLor y hy))
      (fun y hy => constructed_metric_inverse_right (recordMetric R) y (hLor y hy))
  have ht := levi_civita_field_torsion_free U hU (recordMetric R) (metricInverse (recordMetric R))
    (record_metric_symmetric R)
  have hric := coordinate_ricci_symmetric U hU (recordMetric R) (metricInverse (recordMetric R))
    (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) hg hG hm ht x hx
    (record_metric_symmetric R x hx) (constructed_metric_inverse_left (recordMetric R) x (hLor x hx))
  have hT := record_source_symmetric R x hx
  unfold balancoNulo
  rw [Matrix.transpose_sub, Matrix.transpose_smul, Matrix.transpose_smul, hric, hT]

/-- [KERNEL] ★★★ TUDO NO PONTO É A LEI DE CAMPO NO PONTO: o balanço nulo vale em toda direção nula do
    ponto `x` se e só se `η·Ric − 2π·T = c·g` em `x` para algum número `c` (com `η ≠ 0`, a equação de
    Einstein no ponto, com o termo em `g` livre). É a rigidez do cone nulo de uma métrica de Lorentz. -/
theorem tudo_no_ponto_sse_lei_no_ponto (eta : ℝ) {U : Set Coordinate4} (hU : IsOpen U)
    (R : GravitationalResponseRecord U) {x : Coordinate4} (hx : x ∈ U) :
    (∀ d : Coordinate4, d ≠ 0 → tensorQuad (recordMetric R x) d = 0 →
        tensorQuad (balancoNulo eta R x) d = 0) ↔
      ∃ c : ℝ, balancoNulo eta R x = c • recordMetric R x := by
  constructor
  · intro h
    refine lorentz_tensor_null_rigidity (balancoNulo eta R x) (recordMetric R x)
      (balanco_simetrico eta hU R hx) (record_metric_lorentz R x hx) ?_
    intro v hv
    by_cases h0 : v = 0
    · rw [h0]
      exact tq_zero_vetor _
    · exact h v h0 hv
  · rintro ⟨c, hc⟩ d _ hn
    rw [hc, tq_smul_tensor, hn, mul_zero]

/-- [KERNEL] ★★★ A COVARIÂNCIA LOCAL É A LEI DE CAMPO NO PONTO: o predicado de Clausius é covariante
    sob a ação local do grupo das cunhas se e só se, em cada ponto de cada carta, vale a lei de campo
    no ponto (`η·Ric − 2π·T = c·g`) ou o balanço falha em toda direção nula do ponto. -/
theorem a_covariancia_local_e_a_lei_no_ponto (eta : ℝ) (U : ι → Set Coordinate4)
    (hopenU : ∀ i, IsOpen (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) :
    CovarianciaLocal eta U R screens ↔ ∀ i x, x ∈ U i →
      (∃ c : ℝ, balancoNulo eta (R i) x = c • recordMetric (R i) x) ∨
      (∀ d : Coordinate4, d ≠ 0 → tensorQuad (recordMetric (R i) x) d = 0 →
        tensorQuad (balancoNulo eta (R i) x) d ≠ 0) := by
  rw [a_covariancia_local_sse_tudo_ou_nada eta U hopenU R screens]
  refine forall_congr' (fun i => forall_congr' (fun x => forall_congr' (fun hx => ?_)))
  unfold TudoOuNada
  rw [tudo_no_ponto_sse_lei_no_ponto eta (hopenU i) (R i) hx]

/-! ## 4. As duas hipóteses são a H3, e a H3 é a lei de campo -/

/-- [KERNEL] ★★★ AS DUAS HIPÓTESES SÃO A H3: a covariância local e a H3 nas direções nulas de base de
    cada ponto, juntas, são exatamente a H3 nomeada no atlas inteiro. -/
theorem as_duas_hipoteses_sao_a_h3 (eta : ℝ) (U : ι → Set Coordinate4)
    (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) :
    (CovarianciaLocal eta U R screens ∧ ∀ b ∈ baseNula U R, H3Pred eta U R screens b) ↔
      NamedAtlasH3 eta U R screens := by
  constructor
  · rintro ⟨hcov, hbase⟩
    exact namedAtlasH3_da_covariancia_local U R screens hcov hbase
  · intro h
    have hall := (namedAtlasH3_iff_all_indices eta U R screens).1 h
    exact ⟨fun f w _ => hall (f • w), fun b _ => hall b⟩

/-- [KERNEL] ★★★ A H3 NOMEADA É A LEI DE CAMPO EM TODO PONTO: a H3 nomeada vale no atlas se e só se,
    em cada ponto de cada carta, `η·Ric − 2π·T = c·g` para algum número `c`. -/
theorem a_h3_nomeada_sse_a_lei_no_ponto (eta : ℝ) (U : ι → Set Coordinate4)
    (hopenU : ∀ i, IsOpen (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i))) :
    NamedAtlasH3 eta U R screens ↔
      ∀ i x, x ∈ U i → ∃ c : ℝ, balancoNulo eta (R i) x = c • recordMetric (R i) x := by
  rw [namedAtlasH3_iff_all_indices]
  constructor
  · intro h i x hx
    refine (tudo_no_ponto_sse_lei_no_ponto eta (hopenU i) (R i) hx).1 ?_
    intro d hv hn
    exact (clausius_na_tela_sse_balanco' eta U hopenU R screens i x hx d hv hn).1
      (h ⟨(i, x, d), hx, hv, hn⟩)
  · intro h p
    obtain ⟨⟨i, x, d⟩, hx, hv, hn⟩ := p
    exact (clausius_na_tela_sse_balanco' eta U hopenU R screens i x hx d hv hn).2
      ((tudo_no_ponto_sse_lei_no_ponto eta (hopenU i) (R i) hx).2 (h i x hx) d hv hn)

/-- [KERNEL] ★★ DE EINSTEIN À LEI NO PONTO: se `G + a·g = (2π/η)·T` no ponto (com `η ≠ 0`), então
    `η·Ric − 2π·T = η·(s/2 − a)·g`, com `s` a curvatura escalar. -/
theorem lei_no_ponto_de_einstein {eta : ℝ} (heta : eta ≠ 0) {U : Set Coordinate4}
    (R : GravitationalResponseRecord U) (x : Coordinate4) (a : ℝ)
    (h : recordEinstein R x + a • recordMetric R x = (2 * Real.pi / eta) • recordSource R x) :
    ∃ c : ℝ, balancoNulo eta R x = c • recordMetric R x := by
  refine ⟨eta * (coordinateScalarCurvature (metricInverse (recordMetric R))
    (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) x / 2 - a), ?_⟩
  ext j k
  have hjk := congrArg (fun M : Matrix (Fin 4) (Fin 4) ℝ => M j k) h
  simp only [recordEinstein, geometricEinsteinTensor, Matrix.add_apply, Matrix.sub_apply,
    Matrix.smul_apply, smul_eq_mul] at hjk
  simp only [balancoNulo, Matrix.sub_apply, Matrix.smul_apply, smul_eq_mul]
  have hk : eta * (2 * Real.pi / eta) = 2 * Real.pi := by field_simp
  linear_combination eta * hjk + (recordSource R x j k) * hk

/-- [KERNEL] ★★★ A LEI NO PONTO É EINSTEIN NA CARTA: com `η ≠ 0`, a fonte conservada e o domínio
    aberto e conexo, a lei de campo em todo ponto (`η·Ric − 2π·T = c(x)·g`) equivale a Einstein com
    uma única constante cosmológica `a` na carta: `G + a·g = (2π/η)·T`. -/
theorem a_lei_no_ponto_sse_einstein {eta : ℝ} (heta : eta ≠ 0) {U : Set Coordinate4} (hU : IsOpen U)
    (hconn : IsPreconnected U) (R : GravitationalResponseRecord U)
    (hd : ∀ x ∈ U, ∀ j, tensorFieldDivergence (metricInverse (recordMetric R))
      (leviCivitaField (recordMetric R) (metricInverse (recordMetric R))) (recordSource R) x j = 0) :
    (∀ x ∈ U, ∃ c : ℝ, balancoNulo eta R x = c • recordMetric R x) ↔
      ∃ a : ℝ, ∀ x ∈ U,
        recordEinstein R x + a • recordMetric R x = (2 * Real.pi / eta) • recordSource R x := by
  constructor
  · intro h
    have hLor := record_metric_lorentz R
    have hT : ∀ i j, DifferentiableOn ℝ (fun x => recordSource R x i j) U :=
      fun i j => (record_source_smooth R i j).differentiableOn (by simp)
    refine metric_only_einstein_equation U hU hconn (recordMetric R) (recordSource R)
      (2 * Real.pi / eta) hLor (record_metric_smooth R) hT (record_source_symmetric R) ?_ hd
    intro x hx v hv
    obtain ⟨c, hc⟩ := h x hx
    have hq : tensorQuad (balancoNulo eta R x) v = 0 := by
      rw [hc, tq_smul_tensor, hv, mul_zero]
    unfold balancoNulo at hq
    rw [tq_smul_sub_smul] at hq
    rw [tensorQuad_sub_smul]
    field_simp
    linarith
  · rintro ⟨a, ha⟩ x hx
    exact lei_no_ponto_de_einstein heta R x a (ha x hx)

/-- [KERNEL] ★★★ A H3 NOMEADA É A LEI DE CAMPO GLOBAL: com `η ≠ 0`, num atlas suave
    selecionado e conexo, com as cartas abertas e conexas e a fonte conservada, a H3 nomeada vale se e só se vale Einstein com uma
    única constante cosmológica em todo o atlas. -/
theorem a_h3_nomeada_sse_a_lei_de_campo_global {X : Type} [TopologicalSpace X] [PreconnectedSpace X]
    {eta : ℝ} (heta : eta ≠ 0) (U : ι → Set Coordinate4) (hopenU : ∀ i, IsOpen (U i))
    (hconnU : ∀ i, IsPreconnected (U i)) (R : ∀ i, GravitationalResponseRecord (U i))
    (screens : ∀ i, MetricScreenFamily (U i) (recordMetric (R i)))
    (conserved : ∀ i, ∀ x ∈ U i, ∀ j,
      tensorFieldDivergence (metricInverse (recordMetric (R i)))
        (leviCivitaField (recordMetric (R i)) (metricInverse (recordMetric (R i))))
        (recordSource (R i)) x j = 0)
    (anchor : ι) (S : ι → Set X) (hopenS : ∀ i, IsOpen (S i))
    (hcover : ∀ x, ∃ i, x ∈ S i) (hne : ∀ i, (S i).Nonempty)
    (chart : ∀ i, S i ≃ₜ U i)
    (htransitions : ∀ i j p (_hi : p ∈ S i) (hj : p ∈ S j),
      ∃ D : SmoothRecordTransition U R S chart i j, (chart j ⟨p, hj⟩).val ∈ D.source) :
    NamedAtlasH3 eta U R screens ↔
      ∃! a : ℝ, ∀ i x, x ∈ U i →
        recordEinstein (R i) x + a • recordMetric (R i) x =
          (2 * Real.pi / eta) • recordSource (R i) x := by
  constructor
  · intro harea
    let C : ι → AreaChart eta := fun i => {
      domain := U i
      open_domain := hopenU i
      connected_domain := hconnU i
      record := R i
      screens := screens i
      conserved := conserved i
      area := by
        intro x hx v hv hn
        exact harea i x hx v hv hn
    }
    have htransC : ∀ i j p (_hi : p ∈ S i) (hj : p ∈ S j),
        ∃ D : SmoothRecordTransition (fun i => (C i).domain)
          (fun i => (C i).record) S chart i j,
          (chart j ⟨p, hj⟩).val ∈ D.source := by
      intro i j p hi hj
      simpa only [C] using htransitions i j p hi hj
    have hfield := connected_smooth_atlas_einstein eta heta C anchor S hopenS hcover hne chart htransC
    simpa only [C] using hfield
  · rintro ⟨a, ha, -⟩
    refine (a_h3_nomeada_sse_a_lei_no_ponto eta U hopenU R screens).2 ?_
    intro i x hx
    exact lei_no_ponto_de_einstein heta (R i) x a (ha i x hx)

/-- [KERNEL] ★ O VÁCUO PLANO É UMA SOLUÇÃO GLOBAL: no atlas plano de uma carta, com fonte nula, a H3
    nomeada vale (para todo `η`) e a lei de campo global vale com uma única constante, para todo
    `G > 0` (as duas metades de `AuditF23Flat`). -/
theorem o_vacuo_plano_e_solucao_global (G : ℝ) (hG : 0 < G) :
    (∀ eta : ℝ, NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
      (fun _ => AuditF23Flat.flatRecordS 0) (fun _ => AuditF23Flat.flatScreensS 0)) ∧
    ∃! a : ℝ, ∀ i x, x ∈ (fun _ : Unit => (univ : Set Coordinate4)) i →
      recordEinstein ((fun _ : Unit => AuditF23Flat.flatRecordS 0) i) x +
        a • recordMetric ((fun _ : Unit => AuditF23Flat.flatRecordS 0) i) x =
        (8 * Real.pi * G) • recordSource ((fun _ : Unit => AuditF23Flat.flatRecordS 0) i) x :=
  ⟨fun eta => AuditF23Flat.vacuum_h3 eta, AuditF23Flat.s7_f23_hypotheses_jointly_satisfiable G hG⟩

/-! ## 5. Parede: o feixe de luz -/

/-- As amostras do feixe de luz: decodificam em `k ⊗ k` com `k = (1, −1, 0, 0)`. -/
def sLuz : ResponseSamples :=
  fun i => if i = 0 ∨ i = 1 ∨ i = 5 ∨ i = 6 ∨ i = 7 ∨ i = 8 then -Real.pi else 0

/-- O tensor do feixe: poeira nula ao longo do eixo `x`, `T = k ⊗ k`, `k = (1, −1, 0, 0)`. -/
def feixe : Tensor4 := !![1, -1, 0, 0; -1, 1, 0, 0; 0, 0, 0, 0; 0, 0, 0, 0]

/-- A direção transversa `(1, 0, 1, 0)`: nula, e fora do feixe. -/
def dirTransversa : Coordinate4 := ![1, 0, 1, 0]

theorem sLuz_decoded : decodeResponse (normalizedSamples sLuz) = feixe := by
  ext a b
  fin_cases a <;> fin_cases b <;> simp [decodeResponse, normalizedSamples, sLuz, feixe] <;> norm_num

theorem eta4_mul_feixe : eta4 * feixe = !![1, -1, 0, 0; 1, -1, 0, 0; 0, 0, 0, 0; 0, 0, 0, 0] := by
  ext a b
  fin_cases a <;> fin_cases b <;> simp [eta4, feixe, Matrix.diagonal_mul]

theorem traco_do_feixe : Matrix.trace (eta4 * feixe) = 0 := by
  rw [eta4_mul_feixe]
  simp [Matrix.trace, Matrix.diag, Fin.sum_univ_four]

theorem metrica_plana (s : ResponseSamples) (x : Coordinate4) :
    recordMetric (AuditF23Flat.flatRecordS s) x = eta4 := by
  rw [AuditF23Flat.flat_record_metric]
  simp [frameMetricField, flatSolder]

theorem fonte_do_feixe (x : Coordinate4) : recordSource (AuditF23Flat.flatRecordS sLuz) x = feixe := by
  rw [AuditF23Flat.flat_record_source]
  try dsimp only
  rw [sLuz_decoded, AuditF23Flat.flat_g0, AuditF23Flat.flat_gi0]
  unfold traceReverse
  rw [traco_do_feixe]
  simp

theorem balanco_do_feixe (eta : ℝ) (x : Coordinate4) :
    balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x = (-(2 * Real.pi)) • feixe := by
  unfold balancoNulo
  rw [AuditF23Flat.flat_ricci_rec, fonte_do_feixe, smul_zero, zero_sub, neg_smul]

theorem tq_feixe (v : Coordinate4) : tensorQuad feixe v = (v 0 - v 1) ^ 2 := by
  simp [tensorQuad, feixe, Matrix.mulVec, dotProduct, Fin.sum_univ_four]
  ring

theorem dirTransversa_ne : dirTransversa ≠ 0 := by
  intro h
  have := congrFun h 0
  simp [dirTransversa] at this

theorem dirTransversa_nula : tensorQuad eta4 dirTransversa = 0 := by
  simp [tensorQuad, eta4, dirTransversa, Matrix.mulVec, dotProduct, Fin.sum_univ_four,
    Matrix.diagonal_apply]

/-- [KERNEL] ★★★ PAREDE — O FEIXE DE LUZ: no espaço plano, com a métrica do vácuo e um feixe de luz
    como fonte (`T = k ⊗ k`, conservada): (1) a métrica é a mesma do vácuo; (2) Clausius vale em todo
    ponto na direção do próprio feixe, `(1, 1, 0, 0)`; (3) Clausius falha em todo ponto na direção
    `(1, 0, 1, 0)`; (4) a covariância local falha; (5) a H3 nomeada falha; (6) a lei de campo falha
    em todo ponto. Vale para todo `η`. A métrica é a do vácuo, onde as três valem
    (`o_vacuo_plano_e_solucao_global` e, para a covariância, `as_duas_hipoteses_sao_a_h3`): a
    covariância local não é consequência da métrica. -/
theorem o_feixe_de_luz (eta : ℝ) :
    (∀ x ∈ (univ : Set Coordinate4), ∀ j,
      tensorFieldDivergence (metricInverse (recordMetric (AuditF23Flat.flatRecordS sLuz)))
        (leviCivitaField (recordMetric (AuditF23Flat.flatRecordS sLuz))
          (metricInverse (recordMetric (AuditF23Flat.flatRecordS sLuz))))
        (recordSource (AuditF23Flat.flatRecordS sLuz)) x j = 0) ∧
    recordMetric (AuditF23Flat.flatRecordS sLuz) = recordMetric (AuditF23Flat.flatRecordS 0) ∧
    (∀ x, tensorQuad (balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x)
      horizonControlDirection = 0) ∧
    (∀ x, tensorQuad (balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x) dirTransversa ≠ 0) ∧
    ¬ CovarianciaLocal eta (fun _ : Unit => (univ : Set Coordinate4))
        (fun _ => AuditF23Flat.flatRecordS sLuz) (fun _ => AuditF23Flat.flatScreensS sLuz) ∧
    ¬ NamedAtlasH3 eta (fun _ : Unit => (univ : Set Coordinate4))
        (fun _ => AuditF23Flat.flatRecordS sLuz) (fun _ => AuditF23Flat.flatScreensS sLuz) ∧
    ∀ x, ¬ ∃ c : ℝ, balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x =
      c • recordMetric (AuditF23Flat.flatRecordS sLuz) x := by
  have hpi : (2 * Real.pi) ≠ 0 := by positivity
  have h2 : ∀ x, tensorQuad (balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x)
      horizonControlDirection = 0 := by
    intro x
    rw [balanco_do_feixe, tq_smul_tensor, tq_feixe]
    simp [horizonControlDirection]
  have h3 : ∀ x, tensorQuad (balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x) dirTransversa ≠ 0 := by
    intro x
    rw [balanco_do_feixe, tq_smul_tensor, tq_feixe]
    simp [dirTransversa, hpi]
  have h6 : ∀ x, ¬ ∃ c : ℝ, balancoNulo eta (AuditF23Flat.flatRecordS sLuz) x =
      c • recordMetric (AuditF23Flat.flatRecordS sLuz) x := by
    rintro x ⟨c, hc⟩
    apply h3 x
    rw [hc, tq_smul_tensor, metrica_plana, dirTransversa_nula, mul_zero]
  have hopen : ∀ _ : Unit, IsOpen (univ : Set Coordinate4) := fun _ => isOpen_univ
  refine ⟨AuditF23Flat.flat_conserved sLuz, ?_, h2, h3, ?_, ?_, h6⟩
  · funext x
    rw [metrica_plana, metrica_plana]
  · intro hcov
    have ht := (a_covariancia_local_sse_tudo_ou_nada eta (fun _ : Unit => (univ : Set Coordinate4))
      hopen (fun _ => AuditF23Flat.flatRecordS sLuz) (fun _ => AuditF23Flat.flatScreensS sLuz)).1
      hcov () 0 (mem_univ _)
    have hnT : tensorQuad (recordMetric (AuditF23Flat.flatRecordS sLuz) 0) dirTransversa = 0 := by
      rw [metrica_plana]
      exact dirTransversa_nula
    have hnH : tensorQuad (recordMetric (AuditF23Flat.flatRecordS sLuz) 0)
        horizonControlDirection = 0 := by
      rw [metrica_plana]
      exact AuditF23Flat.tq_eta4_hcd
    rcases ht with hT | hN
    · exact h3 0 (hT dirTransversa dirTransversa_ne hnT)
    · exact hN horizonControlDirection AuditF23Flat.hcd_ne hnH (h2 0)
  · intro h
    have hl := (a_h3_nomeada_sse_a_lei_no_ponto eta (fun _ : Unit => (univ : Set Coordinate4))
      hopen (fun _ => AuditF23Flat.flatRecordS sLuz) (fun _ => AuditF23Flat.flatScreensS sLuz)).1
      h () 0 (mem_univ _)
    exact h6 0 hl

end

end TGLExt.OClausiusLocalEALeiNoPonto
