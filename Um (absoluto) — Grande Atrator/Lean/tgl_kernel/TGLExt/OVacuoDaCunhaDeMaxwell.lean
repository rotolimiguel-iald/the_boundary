import TGLExt.OsRelogiosInteirosDoVacuo
import TGLExt.Classificacao

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A cunha de Maxwell do kernel escreve torção e curvatura pelo cociclo

O vácuo da luz na cunha direita, `F1Fecho.PhysicalFockNet.net rightWedge`, com o vácuo de Fock, os boosts `Δ^{it}` e a
condição KMS do kernel (`vacuum_bw_kms`), entra como `VacuoModular` e recebe tudo o que vale em qualquer tipo.

* `vacuoDaCunha` (definição): cada campo é um teorema do kernel, nenhum é hipótese.
* ★★★★★ `o_vacuo_da_luz_escreve_toda_geometria`: a álgebra é de tipo III₁ pelo critério do kernel
  (`Vinculo.IsTypeIII1`, núcleo contínuo com centro escalar), o estado é KMS, positivo e fiel, e há pernas dele, fixas,
  com as quais toda métrica suave sai de uma família de estados do vácuo da luz, com torção zero na 1ª ordem e a
  curvatura de Riemann na 2ª ordem do cociclo de Connes.
* ★★★★★ `a_torcao_e_a_curvatura_na_cunha`: para toda tétrada e toda conexão deriváveis no ponto, as duas ordens na cunha.

## Estatuto

`IsTypeIII1` é o critério do núcleo; a ligação de Connes–Takesaki entre ele e a definição por `S(M)` é [KNOWN], não
formalizada. Os relógios das pernas existem na álgebra da cunha e são escolhidos: qual família de estados a natureza usa
(qual campo é a métrica) segue [OPEN]. `AFronteira` não se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.OVacuoDaCunhaDeMaxwell

open Matrix Filter Topology ChatgptAudit
open TGLExt.ImportedSQ TGL.SpecificAQFT F1Rede.BosonicFock F1Fecho.PhysicalFockNet F1Fecho.CanonicalFockRegular
open TGLExt.ATetradaEAConexaoDeSpin TGLExt.AConexaoSaiDosEstados TGLExt.TodaMetricaVemDeUmaFamiliaDeEstados
open TGLExt.ATorcaoEACurvaturaPeloCociclo (caminho volta)
open OCocicloEmTodoTipo OEstadoPerturbadoPeloRelogio ATorcaoEACurvaturaEmTodoTipo OsRelogiosInteirosDoVacuo

noncomputable section

/-- [DEF] O VÁCUO DA CUNHA DE MAXWELL como vácuo modular: todos os campos são teoremas do kernel. -/
def vacuoDaCunha : VacuoModular (net rightWedge) where
  U := fockFlow.U
  soma s t v := by rw [fockFlow.add]; rfl
  forte := fockFlow.strong
  preserva t x hx := by
    have hid : net rightWedge = M := net_wedge_eq
    rw [hid] at hx ⊢
    have h := (F1Fecho.CanonicalFockFaithfulWeight.boost_normalizes t x).mpr hx
    have e : F1Fecho.RegularCovariantCore.automorphism fockFlow t x =
        ((fockFlow.U t).toContinuousLinearEquiv : F →L[ℂ] F) * x *
          ((fockFlow.U (-t)).toContinuousLinearEquiv : F →L[ℂ] F) := by
      ext1 v
      have h1 := F1Fecho.RegularCovariantCore.boostIso_neg fockFlow t
      show fockFlow.U t (x ((fockFlow.U t).symm v)) = fockFlow.U t (x (fockFlow.U (-t) v))
      rw [show fockFlow.U (-t) = (fockFlow.U t).symm from h1]
    rwa [e] at h
  Ω := vacuum
  fixo t := gamma_vacuum _
  um := vacuum_norm
  ciclico := by
    refine vacuum_cyclic.mono ?_
    intro v hv
    induction hv using Submodule.span_induction with
    | mem v hv => obtain ⟨x, hx, rfl⟩ := hv; exact ⟨x, hx, rfl⟩
    | zero => exact ⟨0, zero_mem _, rfl⟩
    | add v w _ _ hv hw =>
      obtain ⟨x, hx, rfl⟩ := hv; obtain ⟨y, hy, rfl⟩ := hw
      exact ⟨x + y, add_mem hx hy, rfl⟩
    | smul c v _ hv =>
      obtain ⟨x, hx, rfl⟩ := hv
      exact ⟨c • x, (net rightWedge).toStarSubalgebra.smul_mem hx c, rfl⟩
  separador := vacuum_separating
  kms x hx y hy := by
    obtain ⟨G, h1, h2, h3, h4⟩ := vacuum_bw_kms x hx y hy
    refine ⟨G, h1, h2, fun t => ?_, fun t => ?_⟩
    · rw [h3 t]
      show inner ℂ _ (gamma (B0 (2 * Real.pi * t)) _) = inner ℂ _ (gamma (B0 (-(2 * Real.pi * -t))) _)
      rw [show -(2 * Real.pi * -t) = 2 * Real.pi * t by ring]
    · have h := h4 t
      rw [Complex.ofReal_one, one_mul] at h
      rw [h]
      show inner ℂ _ (gamma (B0 (2 * Real.pi * -t)) _) = inner ℂ _ (gamma (B0 (-(2 * Real.pi * t))) _)
      rw [show 2 * Real.pi * -t = -(2 * Real.pi * t) by ring]

/-- ★★★★★ **O VÁCUO DA LUZ ESCREVE TODA GEOMETRIA.** A álgebra da cunha direita cumpre
`Vinculo.IsTypeIII1`; o estado do vácuo é KMS, positivo e fiel; e há pernas `L`, fixas, tais que
para toda métrica `g` lisa, simétrica e invertível num aberto a métrica dos relógios
`relogiosDe g` é `g`, a conexão dos estados é a de Levi-Civita, a 1ª ordem do paralelogramo é nula
e a 2ª ordem da volta é a leitura da curvatura de Riemann de `g`. O teorema vale para toda métrica
e não escolhe nenhuma. -/
theorem o_vacuo_da_luz_escreve_toda_geometria :
    Vinculo.IsTypeIII1 (net rightWedge) ∧
    KMS vacuoDaCunha.fluxo vacuoDaCunha.vac ∧ Positivo vacuoDaCunha.vac ∧ Fiel vacuoDaCunha.vac ∧
    ∃ L : Pernas vacuoDaCunha.fluxo Indice, ∀ (U : Set Coordinate4) (_ : IsOpen U) (g G : TensorField4)
      (_ : SmoothMatrixOn U g) (_ : SmoothMatrixOn U G) (_ : ∀ x ∈ U, (g x)ᵀ = g x) (_ : ∀ x ∈ U, G x * g x = 1)
      (x : Coordinate4) (_ : x ∈ U),
      metrica forma (relogiosDe g) x = g x ∧
      conexaoDosEstados forma (relogiosDe g) G x = leviCivitaField g G x ∧
      (∀ u w t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramoDaFamilia L (relogiosDe g) x u w s t - 1))
        (𝓝[≠] 0) (𝓝 0)) ∧
      ∀ i j v t, Tendsto (fun s : ℝ => (s ^ 2)⁻¹ •
          (cocicloDaVoltaDaFamilia L forma (relogiosDe g) G x (Pi.single i 1) (Pi.single j 1) v s t - 1)) (𝓝[≠] 0)
        (𝓝 (L.leitura (tangente (relogiosDe g) x *ᵥ v)
          (tangente (relogiosDe g) x *ᵥ (coordinateCurvature (leviCivitaField g G) x i j *ᵥ v)) t)) :=
  ⟨Vinculo.maxwell_right_wedge_type_III1, vacuoDaCunha.o_vacuo_e_kms, vacuoDaCunha.o_vacuo_e_positivo,
    vacuoDaCunha.o_vacuo_e_fiel, vacuoDaCunha.o_vacuo_escreve_toda_geometria infinite_dimensional⟩

/-- ★★★★★ **TORÇÃO NA 1ª ORDEM E CURVATURA NA 2ª, NA CUNHA DE MAXWELL**: há quatro pernas do vácuo da luz com as quais, para
toda tétrada `E` e toda conexão `ω` deriváveis no ponto, o cociclo de Connes tem 1ª ordem `T(u,w)` e 2ª ordem `R(u,w)e_v`,
em todo tempo modular. -/
theorem a_torcao_e_a_curvatura_na_cunha :
    ∃ L : Pernas vacuoDaCunha.fluxo (Fin 4), ∀ (E : TensorField4) (ω : ConnectionField4) (x : Coordinate4)
      (_ : ∀ i j, DifferentiableAt ℝ (fun y => E y i j) x) (_ : ∀ μ i j, DifferentiableAt ℝ (fun y => ω y μ i j) x)
      (u w v : Coordinate4) (t : ℝ),
      Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0)
        (𝓝 (L.leitura (E x *ᵥ (u + w)) (torcao E ω x u w) t)) ∧
      Tendsto (fun s : ℝ => s⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0) (𝓝 0) ∧
      Tendsto (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x u w v s t - 1)) (𝓝[≠] 0)
        (𝓝 (L.leitura (E x *ᵥ v) (curvatura ω x u w *ᵥ (E x *ᵥ v)) t)) := by
  obtain ⟨L⟩ := vacuoDaCunha.existem_pernas infinite_dimensional (Fin 4)
  exact ⟨L, fun E ω x hE hω u w v t => ⟨(a_primeira_ordem_e_a_torcao L E ω x u w hE t).2,
    (a_segunda_ordem_e_a_curvatura L E ω x u w v hω t).2⟩⟩

end

end TGLExt.OVacuoDaCunhaDeMaxwell
