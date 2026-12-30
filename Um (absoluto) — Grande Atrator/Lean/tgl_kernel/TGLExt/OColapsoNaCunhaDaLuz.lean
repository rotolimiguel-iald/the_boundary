import TGLExt.OFluxoDaCunhaDaLuzNaoEPeriodico
import TGLExt.ALuzEASimetriaCPT
import TGLExt.TipoIIIControles
import TGLExt.GenericAntilinearAdjoint
import TGLExt.V351ResolventImaginaryIntertwining
import TGLExt.F1Fecho394.ScreenGeometricReflectionR4
import TGLExt.F1Fecho394.CanonicalJBoostR3

/-!
# O colapso na cunha da luz

A cunha direita do campo livre de Maxwell, com o vácuo `Ω`, cumpre o critério do núcleo contínuo
`Vinculo.IsTypeIII1` (`Vinculo.Controles.a_luz_na_cunha_cumpre_o_criterio_do_nucleo`); que o
critério dê o tipo III₁ de Connes é [KNOWN: Connes e Takesaki, 1977], citado e não formalizado.
O fluxo modular do par é o impulso `fockFlow.U t = gamma (B0 (-(2π t)))` e a conjugação é
`canonicalFockJ` (`F1Fecho.PhysicalFockNet.pair_tomita`) [KNOWN: Bisognano e Wichmann, 1975]. O
que o relógio deixa parado na álgebra é múltiplo de `1`
(`Vinculo.Controles.marca_do_estado_na_lingua_do_criterio`), e é múltiplo de `1` todo `z` da
álgebra com `ω(z† a) = ω(a z†)` para todo `a` dela (`Vinculo.WedgeFactor.vacuum_trace_scalar`).
Aqui a hipótese é só a do espelho, `J (a† Ω) = a Ω`.

* Cálculo funcional num autovetor (`o_calculo_funcional_no_autovetor`): se `a` é autoadjunto e
  `a ξ = r • ξ` com `r` real, então `cfc f a ξ = f r • ξ` para toda `f` contínua; é o caso geral
  da conta em `r = ½` de `Vinculo.WedgeFactor.vacuum_trace_scalar`.
* O ponto fixo do espelho é ponto fixo do relógio
  (`o_ponto_fixo_do_espelho_e_ponto_fixo_do_relogio`): numa realização do grafo de Tomita, com
  resolvente `R = (1 + Δ)⁻¹`, se `(ξ, J ξ)` está no grafo, isto é `S ξ = J ξ`, então `R ξ = ½ ξ`
  e o fluxo lido pela realização fixa `ξ`.
* Numa `CunhaErgodica`, com `ω(x) = ⟪Ω, x Ω⟫`: toda aplicação `E` da álgebra nela mesma, com
  imagem que o fluxo não move e com `ω(E x) = ω(x)`, é `E x = ω(x) • 1`
  (`o_colapso_e_o_estado`), e no vácuo é a projeção sobre a reta do vácuo
  (`o_colapso_no_vacuo_e_a_projecao_sobre_o_vacuo`); dada uma realização de Tomita do par cujo
  fluxo percorre o da cunha, `J (a† Ω) = a Ω` obriga `a = c • 1`
  (`o_espelho_sozinho_so_devolve_o_escalar`).
* Na cunha da luz (`o_colapso_e_linguagem_a_palavra_como_ser`): o critério do tipo; o par de
  Tomita `(J, impulso)`; numa partícula, `J` é o meio giro de helicidade composto com a reflexão
  `Theta`, que inverte as translações
  (`na_cunha_da_luz_o_espelho_e_o_meio_giro_com_a_reflexao`); as duas equivalências (o relógio só
  não move o escalar; `J (a† Ω) = a Ω` só no escalar); a forma de todo colapso; e a não
  periodicidade do impulso. `na_cunha_da_luz_a_abertura_nao_fecha` dá um elemento da cunha com
  `J (a† Ω) ≠ a Ω`.
* No par finito de `TGLExt.ALuzEASimetriaCPT`, com `c ≠ s`, o projetor `P0` não é escalar, o
  relógio não o move e o espelho sozinho o devolve
  (`no_par_finito_ha_palavra_parada_nao_escalar`).

Limites: o campo é o de Maxwell livre no espaço-tempo plano e a cunha é a direita; um colapso é
aqui só as três condições de `Colapso`, sem linearidade nem positividade entre as hipóteses.
Outras cunhas, o caso curvo e outros estados seguem [OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false

namespace TGLExt.OColapsoNaCunhaDaLuz

open TGLExt.OPrecoPorTermoDaLuz TGLExt.ACunhaErgodicaDaLuz

section calculo

variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- Com `a` autoadjunto, `a ξ = r • ξ` e `r` real: `cfc f a ξ = f r • ξ` para toda `f : ℂ → ℂ`
    contínua. Sai de `TGLV350.Regular.complex_cfc_selfadjoint_intertwines` com o entrelaçador
    `y ↦ ⟪ξ, y⟫ • ξ`. -/
theorem o_calculo_funcional_no_autovetor (a : H →L[ℂ] H) (ha : IsSelfAdjoint a) (r : ℝ)
    (ξ : H) (hξ : a ξ = (r : ℂ) • ξ) (f : ℂ → ℂ) (hf : Continuous f) :
    cfc f a ξ = f r • ξ := by
  by_cases h0 : ξ = 0
  · rw [h0, map_zero, smul_zero]
  let L : H →L[ℂ] H := InnerProductSpace.rankOne ℂ ξ ξ
  let Q : H →L[ℂ] H := algebraMap ℂ (H →L[ℂ] H) (r : ℂ)
  have hQ : IsSelfAdjoint Q := by
    change star (algebraMap ℂ (H →L[ℂ] H) (r : ℂ)) = _
    rw [← algebraMap_star_comm]
    simp [Q]
  have hL : a * L = L * Q := by
    ext1 y
    change a ((inner ℂ ξ y) • ξ) = (inner ℂ ξ ((r : ℂ) • y)) • ξ
    rw [map_smul, hξ, inner_smul_right, smul_smul]
    congr 1
    ring
  have hp : cfc f Q = algebraMap ℂ (H →L[ℂ] H) (f r) := by
    change cfc f (algebraMap ℂ (H →L[ℂ] H) (r : ℂ)) = _
    rw [cfc_algebraMap]
  have he := congrArg (fun B : H →L[ℂ] H => B ξ)
    (TGLV350.Regular.complex_cfc_selfadjoint_intertwines a Q L ha hQ hL f hf)
  rw [hp] at he
  change cfc f a ((inner ℂ ξ ξ) • ξ) = (inner ℂ ξ (f r • ξ)) • ξ at he
  rw [map_smul, inner_smul_right] at he
  apply smul_right_injective H (inner_self_ne_zero.mpr h0 : inner ℂ ξ ξ ≠ 0)
  calc
    _ = (f r * inner ℂ ξ ξ) • ξ := he
    _ = _ := by
      dsimp only
      rw [smul_smul, mul_comm]

end calculo

section espelho

open ORDEM016.D6 TGLV350.Regular

variable {H : Type} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]

/-- A função de fase amortecida em `x = ½`: `x (1 − x) · exp(i t log((1 − x)/x)) = ¼`. -/
theorem a_fase_no_meio (t : ℝ) : resolventPhaseFunction t (1 / 2) = 1 / 4 := by
  simp [resolventPhaseFunction, resolventDamping, ChatgptAudit.modularPhase]
  norm_num

/-- Numa realização `A` do grafo `G`, se `(ξ, J ξ) ∈ G`, então `R ξ = ½ ξ`: `ξ` é autovetor do
    resolvente `R = (1 + Δ)⁻¹` no autovalor de `Δ = 1`. -/
theorem o_ponto_fixo_do_espelho_e_autovetor_do_resolvente {G : Set (H × H)}
    (A : ModularGraphRealization G) {ξ : H} (h : (ξ, A.J ξ) ∈ G) :
    A.R ξ = ((1 / 2 : ℝ) : ℂ) • ξ := by
  have hRsa : IsSelfAdjoint A.R := IsSelfAdjoint.of_nonneg A.nonneg
  have hdn : 0 ≤ resolventDampingOperator A.R :=
    resolventDampingOperator_nonneg A.R A.nonneg A.le_one
  set D : H →L[ℂ] H := CFC.sqrt (resolventDampingOperator A.R) with hDdef
  have hDsa : IsSelfAdjoint D := IsSelfAdjoint.of_nonneg (CFC.sqrt_nonneg _)
  have hDD : D * D = resolventDampingOperator A.R := CFC.sqrt_mul_sqrt_self _ hdn
  have hcomm : Commute D A.R := by
    have h1 : Commute (resolventDampingOperator A.R) A.R :=
      (Commute.refl A.R).mul_left ((Commute.one_left A.R).sub_left (Commute.refl A.R))
    exact h1.cfcₙ_nnreal _
  have hpar : ∀ x : H, inner ℂ (x - A.R x) ξ = inner ℂ (D x) ξ := by
    intro x
    obtain ⟨sx, hsx, hadj⟩ := A.resolvent_mem x
    have e : sx = A.J (D x) := A.graph_functional _ _ _ hsx (A.polar_regularized x)
    have h2 := hadj ξ (A.J ξ) h
    rw [e, ChatgptAudit.Continuous050.antiunitary_inner_conj] at h2
    rw [h2]
    exact inner_conj_symm (D x) ξ
  have hD : D ξ = ξ - A.R ξ := by
    apply ext_inner_left ℂ
    intro x
    have h1 : inner ℂ x (D ξ) = inner ℂ (D x) ξ := by
      rw [← ContinuousLinearMap.adjoint_inner_left, ← ContinuousLinearMap.star_eq_adjoint,
        hDsa.star_eq]
    have h2 : inner ℂ x (ξ - A.R ξ) = inner ℂ (x - A.R x) ξ := by
      rw [inner_sub_right, inner_sub_left, ← ContinuousLinearMap.adjoint_inner_left A.R,
        ← ContinuousLinearMap.star_eq_adjoint, hRsa.star_eq]
    rw [h1, h2, hpar x]
  have hRη : A.R (ξ - A.R ξ) = (ξ - A.R ξ) - A.R (ξ - A.R ξ) := by
    have e1 : D (D ξ) = A.R (ξ - A.R ξ) := by
      have e0 : D (D ξ) = (D * D) ξ := rfl
      rw [e0, hDD]
      rfl
    have e2 : D (D ξ) = (ξ - A.R ξ) - A.R (ξ - A.R ξ) := by
      have e0 : D (A.R ξ) = A.R (D ξ) := congrArg (fun T : H →L[ℂ] H => T ξ) hcomm.eq
      calc D (D ξ) = D (ξ - A.R ξ) := by rw [hD]
        _ = D ξ - D (A.R ξ) := map_sub D ξ (A.R ξ)
        _ = D ξ - A.R (D ξ) := by rw [e0]
        _ = (ξ - A.R ξ) - A.R (ξ - A.R ξ) := by rw [hD]
    exact e1.symm.trans e2
  have hw : ((1 : H →L[ℂ] H) - A.R) (A.R ξ - (ξ - A.R ξ)) = ((1 : H →L[ℂ] H) - A.R) 0 := by
    rw [map_zero]
    change (A.R ξ - (ξ - A.R ξ)) - A.R (A.R ξ - (ξ - A.R ξ)) = 0
    rw [map_sub] at hRη
    rw [map_sub, map_sub]
    refine Eq.trans ?_ (sub_eq_zero.mpr hRη)
    abel
  have hw0 : A.R ξ - (ξ - A.R ξ) = 0 := A.complement_injective hw
  have h2 : (2 : ℂ) • A.R ξ = ξ := by
    rw [two_smul]
    exact eq_sub_iff_add_eq.mp (sub_eq_zero.mp hw0)
  have e : (((1 / 2 : ℝ) : ℂ) * 2) = 1 := by
    push_cast
    norm_num
  calc A.R ξ = (((1 / 2 : ℝ) : ℂ) * 2) • A.R ξ := by rw [e, one_smul]
    _ = ((1 / 2 : ℝ) : ℂ) • ξ := by rw [mul_smul, h2]

/-- Numa realização `A` do grafo `G`, com um fluxo que cumpre
    `flow t (R (1 − R) x) = cfc (fase t) R x`: se `(ξ, J ξ) ∈ G`, então `flow t ξ = ξ` para todo
    `t`. -/
theorem o_ponto_fixo_do_espelho_e_ponto_fixo_do_relogio {G : Set (H × H)}
    (A : ModularGraphRealization G) (flow : ℝ → H ≃ₗᵢ[ℂ] H)
    (hflow : ∀ t x, flow t (resolventDampingOperator A.R x) = resolventPhaseOperator A.R t x)
    {ξ : H} (h : (ξ, A.J ξ) ∈ G) (t : ℝ) : flow t ξ = ξ := by
  have hRsa : IsSelfAdjoint A.R := IsSelfAdjoint.of_nonneg A.nonneg
  have hR := o_ponto_fixo_do_espelho_e_autovetor_do_resolvente A h
  have hfase : resolventPhaseOperator A.R t ξ = (1 / 4 : ℂ) • ξ := by
    unfold resolventPhaseOperator
    rw [o_calculo_funcional_no_autovetor A.R hRsa (1 / 2) ξ hR
      (fun z : ℂ => resolventPhaseFunction t z.re)
      ((resolventPhaseFunction_continuous t).comp Complex.continuous_re)]
    have e : (((1 / 2 : ℝ) : ℂ)).re = 1 / 2 := Complex.ofReal_re _
    change resolventPhaseFunction t (((1 / 2 : ℝ) : ℂ)).re • ξ = _
    rw [e, a_fase_no_meio]
  have hdamp : resolventDampingOperator A.R ξ = (1 / 4 : ℂ) • ξ := by
    change A.R (ξ - A.R ξ) = _
    rw [map_sub, hR, map_smul, hR, smul_smul, ← sub_smul]
    norm_num
  have h3 := hflow t ξ
  rw [hdamp, hfase, map_smul] at h3
  exact smul_right_injective H (by norm_num : (1 / 4 : ℂ) ≠ 0) h3

end espelho

section cunha

variable (C : CunhaErgodica)

/-- Palavra parada: elemento que a conjugação pelo fluxo da cunha não move,
    `V(s) x V(s)⁻¹ = x` para todo `s`. -/
def Parada (x : C.H →L[ℂ] C.H) : Prop := ∀ s : ℝ, (C.V s).conjStarAlgEquiv x = x

/-- O estado do vácuo: `ω(x) = ⟪Ω, x Ω⟫`. -/
noncomputable def estado (x : C.H →L[ℂ] C.H) : ℂ := inner ℂ C.Ω (x C.Ω)

/-- `ω(c • 1) = c`. -/
theorem estado_do_escalar (c : ℂ) : estado C (c • (1 : C.H →L[ℂ] C.H)) = c := by
  simp [estado, inner_self_eq_norm_sq_to_K, C.Ω_norm]

/-- `c • 1` está na álgebra da cunha. -/
theorem o_escalar_esta_na_algebra (c : ℂ) : c • (1 : C.H →L[ℂ] C.H) ∈ C.M :=
  C.M.toStarSubalgebra.smul_mem (one_mem _) c

/-- O fluxo não move `c • 1`. -/
theorem o_escalar_e_palavra_parada (c : ℂ) : Parada C (c • (1 : C.H →L[ℂ] C.H)) := by
  intro s
  simp

/-- Se `x` está na álgebra e o fluxo não o move, então `x = c • 1`. -/
theorem as_palavras_paradas_sao_escalares {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M)
    (h : Parada C x) : ∃ c : ℂ, x = c • (1 : C.H →L[ℂ] C.H) :=
  C.sem_operador_proprio x hx (fun _ => 1) (fun _ => by simp) (fun s => by rw [h s, one_smul])

/-- Se `x` está na álgebra e o fluxo não o move, então `x = ω(x) • 1`. -/
theorem a_palavra_parada_e_o_seu_valor {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M) (h : Parada C x) :
    x = estado C x • (1 : C.H →L[ℂ] C.H) := by
  obtain ⟨c, rfl⟩ := as_palavras_paradas_sao_escalares C hx h
  rw [estado_do_escalar]

/-- Colapso: aplicação `E` com `E x` na álgebra, `E x` parada e `ω(E x) = ω(x)`, para todo `x`
    da álgebra. -/
structure Colapso (E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)) : Prop where
  na_algebra : ∀ x ∈ C.M, E x ∈ C.M
  parada : ∀ x ∈ C.M, Parada C (E x)
  guarda_o_estado : ∀ x ∈ C.M, estado C (E x) = estado C x

/-- Todo colapso é o estado: `E x = ω(x) • 1` para `x` na álgebra. -/
theorem o_colapso_e_o_estado {E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)} (hE : Colapso C E)
    {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M) : E x = estado C x • (1 : C.H →L[ℂ] C.H) := by
  have h := a_palavra_parada_e_o_seu_valor C (hE.na_algebra x hx) (hE.parada x hx)
  rwa [hE.guarda_o_estado x hx] at h

/-- `x ↦ ω(x) • 1` é um colapso. -/
theorem o_estado_e_um_colapso : Colapso C (fun x => estado C x • (1 : C.H →L[ℂ] C.H)) where
  na_algebra := fun _ _ => o_escalar_esta_na_algebra C _
  parada := fun _ _ => o_escalar_e_palavra_parada C _
  guarda_o_estado := fun _ _ => estado_do_escalar C _

/-- Dois colapsos coincidem na álgebra. -/
theorem o_colapso_e_unico {E F : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)} (hE : Colapso C E)
    (hF : Colapso C F) {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M) : E x = F x := by
  rw [o_colapso_e_o_estado C hE hx, o_colapso_e_o_estado C hF hx]

/-- Para `x` na álgebra: `E x = x` se e só se `x = c • 1`. -/
theorem o_colapso_so_guarda_o_escalar {E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)}
    (hE : Colapso C E) {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M) :
    E x = x ↔ ∃ c : ℂ, x = c • (1 : C.H →L[ℂ] C.H) := by
  constructor
  · intro h
    exact ⟨estado C x, h.symm.trans (o_colapso_e_o_estado C hE hx)⟩
  · rintro ⟨c, rfl⟩
    rw [o_colapso_e_o_estado C hE hx, estado_do_escalar]

/-- `E 1 = 1`. -/
theorem o_colapso_guarda_o_um {E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)} (hE : Colapso C E) :
    E 1 = 1 :=
  (o_colapso_so_guarda_o_escalar C hE (one_mem _)).2 ⟨1, (one_smul ℂ _).symm⟩

/-- `E (E x) = E x` para `x` na álgebra. -/
theorem o_colapso_relido_nao_acrescenta {E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)}
    (hE : Colapso C E) {x : C.H →L[ℂ] C.H} (hx : x ∈ C.M) : E (E x) = E x :=
  (o_colapso_so_guarda_o_escalar C hE (hE.na_algebra x hx)).2
    ⟨estado C x, o_colapso_e_o_estado C hE hx⟩

/-- No vácuo, todo colapso é a projeção ortogonal sobre a reta do vácuo:
    `(E x) Ω = ⟪Ω, x Ω⟫ • Ω = P_Ω (x Ω)`. -/
theorem o_colapso_no_vacuo_e_a_projecao_sobre_o_vacuo
    {E : (C.H →L[ℂ] C.H) → (C.H →L[ℂ] C.H)} (hE : Colapso C E) {x : C.H →L[ℂ] C.H}
    (hx : x ∈ C.M) : (E x) C.Ω = (ℂ ∙ C.Ω).starProjection (x C.Ω) := by
  rw [o_colapso_e_o_estado C hE hx, Submodule.starProjection_unit_singleton ℂ C.Ω_norm]
  rfl

/-- Dada uma realização de Tomita do par `(M, Ω)` com conjugação `J` e fluxo `flow`, e dado que
    todo `V(s)` é algum `flow t`: se `a` está na álgebra e `J (a† Ω) = a Ω`, então `a = c • 1`. -/
theorem o_espelho_sozinho_so_devolve_o_escalar (J : C.H ≃ₛₗᵢ[starRingEnd ℂ] C.H)
    (flow : ℝ → C.H ≃ₗᵢ[ℂ] C.H)
    (hT : ORDEM016.D6.PairTomitaAnalyticRealizationMeasured C.M.toStarSubalgebra C.Ω J flow)
    (hV : ∀ s : ℝ, ∃ t : ℝ, flow t = C.V s)
    {a : C.H →L[ℂ] C.H} (ha : a ∈ C.M) (h : J ((star a) C.Ω) = a C.Ω) :
    ∃ c : ℂ, a = c • (1 : C.H →L[ℂ] C.H) := by
  obtain ⟨A, hJ, hF⟩ := hT
  have hsa : star a ∈ C.M := star_mem ha
  have hG : ((star a) C.Ω, A.J ((star a) C.Ω)) ∈
      closure (ORDEM016.D6.pairTomitaGraph C.M.toStarSubalgebra C.Ω) := by
    rw [hJ, h]
    exact subset_closure ⟨star a, hsa, by rw [star_star]⟩
  have hfix : ∀ s : ℝ, C.V s ((star a) C.Ω) = (star a) C.Ω := by
    intro s
    obtain ⟨t, ht⟩ := hV s
    rw [← ht]
    exact o_ponto_fixo_do_espelho_e_ponto_fixo_do_relogio A flow hF hG t
  have hmem := C.sem_autovetor ((star a) C.Ω) (fun _ => 1) (fun _ => by simp)
    (fun s => by rw [hfix s, one_smul])
  obtain ⟨c, hc⟩ := Submodule.mem_span_singleton.mp hmem
  have h0 : (star a - c • (1 : C.H →L[ℂ] C.H)) C.Ω = 0 := by
    change (star a) C.Ω - c • C.Ω = 0
    rw [hc, sub_self]
  have h1 := C.separating _ (sub_mem hsa (o_escalar_esta_na_algebra C c)) h0
  have h2 : star a = c • (1 : C.H →L[ℂ] C.H) := sub_eq_zero.mp h1
  have h3 := congrArg star h2
  rw [star_star, star_smul, star_one] at h3
  exact ⟨star c, h3⟩

/-- Se `J Ω = Ω`, então `J ((c • 1)† Ω) = (c • 1) Ω`. -/
theorem o_espelho_devolve_o_escalar (J : C.H ≃ₛₗᵢ[starRingEnd ℂ] C.H) (hJ : J C.Ω = C.Ω)
    (c : ℂ) :
    J ((star (c • (1 : C.H →L[ℂ] C.H))) C.Ω) = (c • (1 : C.H →L[ℂ] C.H)) C.Ω := by
  rw [star_smul, star_one]
  change J (star c • C.Ω) = c • C.Ω
  rw [map_smulₛₗ, hJ]
  simp

end cunha

section luz

open F1Rede.BosonicFock F1Fecho.Antilinear TGLExt.ImportedSQ
open F1Fecho.PhysicalFockNet (net pair_tomita wedge_nonabelian)
open F1Fecho.CanonicalFockRegular (fockFlow)
open F1Fecho.CanonicalFockModularCoreInputR1 (physicalFockCertificate)
open F1Fecho.OrbitalScreen (helicityUnitary halfTurn Theta)
open F1Rede.CanonicalWedge (Jcandidate)
open TGL.SpecificAQFT (rightWedge)

/-- A cunha ergódica da luz é a rede física na cunha direita: a mesma álgebra, o mesmo vácuo, o
    fluxo `V(s) = gamma (B0 s)`, e o relógio do critério é `fockFlow.U t = V(-(2π t))`. -/
theorem a_cunha_da_luz_e_a_da_rede :
    (aCunhaDaLuz.M : VonNeumannAlgebra F) = net rightWedge ∧ (aCunhaDaLuz.Ω : F) = vacuum ∧
      (∀ s : ℝ, (aCunhaDaLuz.V s : F ≃ₗᵢ[ℂ] F) = gamma (B0 s)) ∧
      ∀ t : ℝ, (fockFlow.U t : F ≃ₗᵢ[ℂ] F) = aCunhaDaLuz.V (-(2 * Real.pi * t)) :=
  ⟨rfl, rfl, fun _ => rfl, fun _ => rfl⟩

/-- Para `a` na álgebra da cunha direita: `J (a† Ω) = a Ω` se e só se `a = c • 1`, com
    `J = canonicalFockJ`. -/
theorem na_cunha_da_luz_o_espelho_sozinho_so_devolve_o_escalar (a : F →L[ℂ] F)
    (ha : a ∈ net rightWedge) :
    canonicalFockJ ((star a) vacuum) = a vacuum ↔ ∃ c : ℂ, a = c • (1 : F →L[ℂ] F) := by
  constructor
  · intro h
    have hV : ∀ s : ℝ, ∃ t : ℝ,
        (fun t : ℝ => gamma (B0 (-(2 * Real.pi * t)))) t = aCunhaDaLuz.V s := by
      intro s
      refine ⟨-(s / (2 * Real.pi)), ?_⟩
      have e : -(2 * Real.pi * -(s / (2 * Real.pi))) = s := by
        field_simp
      show gamma (B0 (-(2 * Real.pi * -(s / (2 * Real.pi))))) = gamma (B0 s)
      rw [e]
    exact o_espelho_sozinho_so_devolve_o_escalar aCunhaDaLuz canonicalFockJ
      (fun t => gamma (B0 (-(2 * Real.pi * t)))) pair_tomita hV ha h
  · rintro ⟨c, rfl⟩
    exact o_espelho_devolve_o_escalar aCunhaDaLuz canonicalFockJ canonicalFockJ_vacuum c

/-- Existe `a` na álgebra da cunha direita com `J (a† Ω) ≠ a Ω`. -/
theorem na_cunha_da_luz_a_abertura_nao_fecha :
    ∃ a ∈ net rightWedge, canonicalFockJ ((star a) vacuum) ≠ a vacuum := by
  obtain ⟨a, ha, b, _, hab⟩ := wedge_nonabelian
  refine ⟨a, ha, fun h => hab ?_⟩
  obtain ⟨c, rfl⟩ := (na_cunha_da_luz_o_espelho_sozinho_so_devolve_o_escalar a ha).1 h
  simp

/-- Para `x` na álgebra da cunha direita: o relógio do critério não move `x`, isto é
    `fockFlow.U t x (fockFlow.U t)⁻¹ = x` para todo `t`, se e só se `x = c • 1`. -/
theorem na_cunha_da_luz_o_relogio_so_para_no_escalar (x : F →L[ℂ] F)
    (hx : x ∈ net rightWedge) :
    (∀ t : ℝ, (fockFlow.U t).conjStarAlgEquiv x = x) ↔ ∃ c : ℂ, x = c • (1 : F →L[ℂ] F) := by
  constructor
  · exact Vinculo.Controles.marca_do_estado_na_lingua_do_criterio x hx
  · rintro ⟨c, rfl⟩ t
    exact o_escalar_e_palavra_parada aCunhaDaLuz c (-(2 * Real.pi * t))

/-- Na cunha da luz, todo colapso, no vácuo, é o projetor `PFmic` do certificado físico:
    `(E x) Ω = PFmic (x Ω)`. -/
theorem na_cunha_da_luz_o_colapso_no_vacuo_e_o_projetor_do_vacuo
    {E : (F →L[ℂ] F) → (F →L[ℂ] F)} (hE : Colapso aCunhaDaLuz E) {x : F →L[ℂ] F}
    (hx : x ∈ net rightWedge) :
    (E x) vacuum = TGLExt.QGReaderUVLock.PFmic physicalFockCertificate (x vacuum) :=
  o_colapso_no_vacuo_e_a_projecao_sobre_o_vacuo aCunhaDaLuz hE hx

/-- Numa partícula, `J` é o meio giro de helicidade composto com a reflexão `Theta`; `Theta`
    inverte as translações; e o `J` de uma partícula comuta com o impulso. -/
theorem na_cunha_da_luz_o_espelho_e_o_meio_giro_com_a_reflexao :
    (∀ x : H1, canonicalFockJ (oneParticle x) =
      oneParticle (helicityUnitary halfTurn (Theta x))) ∧
    (∀ (a : Fin 4 → ℝ) (x : H1), Theta (U1 a x) = U1 (-a) (Theta x)) ∧
    ∀ (s : ℝ) (x : H1), Jcandidate (B0 s x) = B0 s (Jcandidate x) :=
  ⟨fun x => by
      rw [canonicalFockJ_oneParticle, F1Fecho.OrbitalScreen.Jcandidate_eq_helicity_halfTurn_Theta],
    F1Fecho.OrbitalScreen.Theta_U1, F1Fecho.CanonicalJBoost.Jcandidate_boost⟩

/-- Na cunha direita do campo livre de Maxwell, com o vácuo: a álgebra cumpre
    `Vinculo.IsTypeIII1`; `(J, impulso)` é o par de Tomita; numa partícula, `J` é o meio giro
    de helicidade composto com `Theta`; o relógio só não move `c • 1`; `J (a† Ω) = a Ω` só para
    `a = c • 1`; todo colapso é `E x = ⟪Ω, x Ω⟫ • 1`; e o impulso `gamma (B0 T)` não é a
    identidade para nenhum `T ≠ 0`. -/
theorem o_colapso_e_linguagem_a_palavra_como_ser :
    Vinculo.IsTypeIII1 (net rightWedge) ∧
    ORDEM016.D6.PairTomitaAnalyticRealizationMeasured (net rightWedge).toStarSubalgebra vacuum
      canonicalFockJ (fun t => gamma (B0 (-(2 * Real.pi * t)))) ∧
    (∀ x : H1, canonicalFockJ (oneParticle x) =
      oneParticle (helicityUnitary halfTurn (Theta x))) ∧
    (∀ x ∈ net rightWedge,
      (∀ t : ℝ, (fockFlow.U t).conjStarAlgEquiv x = x) ↔ ∃ c : ℂ, x = c • (1 : F →L[ℂ] F)) ∧
    (∀ a ∈ net rightWedge,
      canonicalFockJ ((star a) vacuum) = a vacuum ↔ ∃ c : ℂ, a = c • (1 : F →L[ℂ] F)) ∧
    (∀ E : (F →L[ℂ] F) → (F →L[ℂ] F), Colapso aCunhaDaLuz E →
      ∀ x ∈ net rightWedge, E x = inner ℂ vacuum (x vacuum) • (1 : F →L[ℂ] F)) ∧
    ¬ ∃ T : ℝ, T ≠ 0 ∧ ∀ ψ : F, gamma (B0 T) ψ = ψ :=
  ⟨Vinculo.Controles.a_luz_na_cunha_cumpre_o_criterio_do_nucleo, pair_tomita,
    na_cunha_da_luz_o_espelho_e_o_meio_giro_com_a_reflexao.1,
    na_cunha_da_luz_o_relogio_so_para_no_escalar,
    na_cunha_da_luz_o_espelho_sozinho_so_devolve_o_escalar,
    fun _ hE _ hx => o_colapso_e_o_estado aCunhaDaLuz hE hx,
    TGLExt.OFluxoDaCunhaDaLuzNaoEPeriodico.o_fluxo_da_cunha_da_luz_nao_e_periodico⟩

end luz

section par

open TGLExt.ALuzEASimetriaCPT Matrix

/-- No par finito `par c s` com `0 < c`, `0 < s` e `c ≠ s`: `Δ^{1/2}` fixa `P0 · par`, o
    espelho devolve `P0`, isto é `jota (P0† · par) = P0 · par`, e `P0` não é múltiplo de `1`. -/
theorem no_par_finito_ha_palavra_parada_nao_escalar (c s : ℝ) (hc : 0 < c) (hs : 0 < s)
    (hcs : c ≠ s) :
    meioDelta c s (P0 * par c s) = P0 * par c s ∧ jota (P0ᴴ * par c s) = P0 * par c s ∧
      ¬ ∃ z : ℂ, P0 = z • (1 : V) := by
  have hfix : meioDelta c s (P0 * par c s) = P0 * par c s :=
    (as_palavras_do_colapso_sao_o_centralizador c s hc hs hcs P0).2 ⟨by simp [P0], by simp [P0]⟩
  refine ⟨hfix, ?_, ?_⟩
  · rw [← o_tomita_do_par c s hc hs P0, jota_involutivo]
    exact hfix
  · rintro ⟨z, hz⟩
    have h0 : z = 1 := by
      have := congrFun (congrFun hz 0) 0
      simpa [P0] using this.symm
    have h1 : z = 0 := by
      have := congrFun (congrFun hz 1) 1
      simpa [P0] using this.symm
    exact one_ne_zero (h0.symm.trans h1)

end par

end TGLExt.OColapsoNaCunhaDaLuz
