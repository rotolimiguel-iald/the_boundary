import TGLExt.OVacuoDaCunhaDeMaxwell
import TGLExt.OTempoNaoEUmRelogio
import TGLExt.OSinalDoTempoNasCunhasDaLuz
import TGLExt.OUmEOUnicoAutovetorDaLuz

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# Qual relógio é o tempo, na cunha de Maxwell do kernel

O ponto que `OSinalDoTempoNosRelogios` deixa em aberto, qual relógio é o tempo, decidido com os
objetos do kernel e sem hipótese: a álgebra da cunha da luz
(`net rightWedge`), o vácuo de Fock, o fluxo modular de cada cunha e as translações.

* ★★★★ `ergodico_na_cunha`: o que o tempo modular deixa parado na álgebra da cunha é múltiplo do Um.
* ★★★★★ `nenhum_relogio_da_cunha_e_o_tempo`: nenhum elemento da álgebra gera o tempo modular.
* ★★★★★ `nenhuma_tetrada_da_cunha_anda_com_o_tempo`: em toda tétrada de relógios da cunha, o tempo modular tira alguma perna do
  espaço das quatro.
* ★★★★★ `qual_relogio_e_o_tempo`: o tempo não é um relógio da álgebra; é a perna `Λ e_0` que os fluxos modulares das três cunhas
  da moldura leem nos deslocamentos; e a forma com os dois sinais é a única que esses fluxos guardam, a menos da escala.
* ★★★★★ `a_geometria_sai_dos_dois_fluxos_na_cunha`: há quatro pernas do vácuo da luz com as quais, para toda tétrada suave, a
  conexão que guarda o que as cunhas guardam e tem 1ª ordem nula é a de spin, e a 2ª ordem do cociclo é o Riemann.

## Estatuto

Maxwell livre no Minkowski plano. Leitura [INPUT]: num espaço curvo, as cunhas são lidas no espaço
tangente, na moldura `E(x)`; que o fluxo modular de uma região de um espaço curvo aja assim nos
deslocamentos não é provado aqui. Qual campo de molduras é
o do mundo é a lei de campo e segue [OPEN]. A escala `c` é a unidade. `AFronteira` não se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.OTempoNaCunhaDeMaxwell

open Matrix Filter Topology ChatgptAudit
open TGLExt.ImportedSQ TGL.SpecificAQFT F1Rede.BosonicFock F1Fecho.PhysicalFockNet F1Fecho.CanonicalFockRegular
open F1Fecho.MaxwellGlobal F1Fecho.MaxwellLocalization
open F1Fecho.OrbitalSpatial F1Fecho.SpacetimeLorentz TGLExt.CunhasCovariantes F1Rede.BosonicFockGroupActions
open TGLExt.ATetradaEAConexaoDeSpin
open OCocicloEmTodoTipo ATorcaoEACurvaturaEmTodoTipo OsRelogiosInteirosDoVacuo OVacuoDaCunhaDeMaxwell
open OTempoNaoEUmRelogio OSinalDoTempoSaiDoFluxo OSinalDoTempoNasCunhasDaLuz

noncomputable section

/-! ## 1. Dentro da álgebra da cunha não há tempo -/

/-- O vácuo é o único autovetor do tempo modular da cunha. -/
theorem so_o_vacuo_tem_frequencia (v : F) (h : ∀ t, ∃ c : ℂ, vacuoDaCunha.U t v = c • v) :
    ∃ c : ℂ, v = c • vacuoDaCunha.Ω := by
  refine OUmEOUnicoAutovetorDaLuz.o_um_e_o_unico_autovetor_da_luz v fun s => ?_
  obtain ⟨c, hc⟩ := h (-(s / (2 * Real.pi)))
  refine ⟨c, ?_⟩
  have h1 : gamma (B0 (-(2 * Real.pi * -(s / (2 * Real.pi))))) v = c • v := hc
  rwa [show -(2 * Real.pi * -(s / (2 * Real.pi))) = s by field_simp] at h1

/-- ★★★★ **O TEMPO MODULAR DA CUNHA É ERGÓDICO**: o que ele deixa parado na álgebra é múltiplo do Um. -/
theorem ergodico_na_cunha : Ergodico vacuoDaCunha.fluxo :=
  ergodico_de_vetores vacuoDaCunha fun v h => so_o_vacuo_tem_frequencia v fun t => ⟨1, by rw [h, one_smul]⟩

/-- ★★★★ SÓ O UM TEM FREQUÊNCIA na álgebra da cunha: não há relógio que gire com fase própria no tempo modular. -/
theorem so_o_um_tem_frequencia_na_cunha {x : vacuoDaCunha.Alg} (hx : vacuoDaCunha.fluxo.Inteiro x) (h0 : x ≠ 0) {μ : ℂ}
    (h : velocidade vacuoDaCunha.fluxo x = μ • x) : ∃ c : ℂ, x = c • 1 :=
  so_o_um_tem_frequencia vacuoDaCunha.o_vacuo_e_kms vacuoDaCunha.o_vacuo_e_fiel ergodico_na_cunha hx h0 h

/-- O tempo modular da cunha anda: algum elemento da álgebra se move. -/
theorem o_tempo_da_cunha_anda : ¬ ∀ t x, vacuoDaCunha.fluxo.σ t x = x := by
  intro h
  refine infinite_dimensional ?_
  have hs : (Submodule.span ℂ {vacuoDaCunha.Ω}) = ⊤ := by
    rw [eq_top_iff]
    intro v _
    have h1 : v ∈ closure {v : F | ∃ x ∈ net rightWedge, x vacuoDaCunha.Ω = v} := vacuoDaCunha.ciclico v
    refine closure_minimal ?_ (Submodule.span ℂ {vacuoDaCunha.Ω}).closed_of_finiteDimensional h1
    rintro w ⟨x, hx, rfl⟩
    obtain ⟨c, hc⟩ := ergodico_na_cunha ⟨x, hx⟩ fun t => h t _
    have h2 : x vacuoDaCunha.Ω = c • vacuoDaCunha.Ω :=
      congrArg (fun y : vacuoDaCunha.Alg => (y : F →L[ℂ] F) vacuoDaCunha.Ω) hc
    show x vacuoDaCunha.Ω ∈ Submodule.span ℂ {vacuoDaCunha.Ω}
    rw [h2]
    exact Submodule.smul_mem _ c (Submodule.mem_span_singleton_self _)
  exact Module.finite_def.mpr (hs ▸ Submodule.fg_span_singleton _)

/-- [DEF] O relógio `κ` da álgebra GERA O TEMPO modular do vácuo `V`: `σ_t(x) = e^{itκ} x e^{−itκ}` para todo `t` e todo `x`. -/
def GeraOTempo {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H] {N : VonNeumannAlgebra H}
    (V : VacuoModular N) (κ : V.Alg) : Prop :=
  ∀ (t : ℝ) x, V.fluxo.σ t x =
    NormedSpace.exp ((Complex.I * t) • κ) * x * NormedSpace.exp (-((Complex.I * t) • κ))

/-- Num vácuo ergódico, um relógio que gerasse o tempo o pararia. -/
theorem o_gerador_para_o_tempo {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
    {N : VonNeumannAlgebra H} (V : VacuoModular N) (he : Ergodico V.fluxo) {κ : V.Alg} (h : GeraOTempo V κ) :
    ∀ t x, V.fluxo.σ t x = x :=
  (nenhum_relogio_gera_o_tempo he κ h).2

/-- ★★★★★ **NENHUM RELÓGIO DA CUNHA É O TEMPO**: nenhum elemento `κ` da álgebra gera o tempo modular do vácuo da luz. -/
theorem nenhum_relogio_da_cunha_e_o_tempo : ¬ ∃ κ : vacuoDaCunha.Alg, GeraOTempo vacuoDaCunha κ := fun ⟨_, h⟩ =>
  o_tempo_da_cunha_anda (o_gerador_para_o_tempo vacuoDaCunha ergodico_na_cunha h)

/-- ★★★★★ **NENHUMA TÉTRADA DA CUNHA ANDA COM O TEMPO**: quatro relógios independentes do vácuo da luz nunca são levados neles
mesmos pelo tempo modular. -/
theorem nenhuma_tetrada_da_cunha_anda_com_o_tempo (L : Pernas vacuoDaCunha.fluxo (Fin 4)) :
    ∃ t a, vacuoDaCunha.fluxo.σ t (L.P a) ∉ Submodule.span ℝ (Set.range L.P) :=
  alguma_perna_da_tetrada_sai vacuoDaCunha.o_vacuo_e_kms vacuoDaCunha.o_vacuo_e_fiel ergodico_na_cunha L

/-! ## 2. O tempo é o que os fluxos das cunhas leem -/

/-- ★★★★★ **QUAL RELÓGIO É O TEMPO.** No vácuo da luz do kernel, sem hipótese:
1. nenhum elemento da álgebra da cunha gera o tempo modular;
2. nenhuma família finita de dois ou mais relógios independentes da álgebra é levada nela mesma pelo tempo modular;
3. nos deslocamentos, o tempo é a perna `Λ e_0`, a única reta que os fluxos modulares das três cunhas da moldura `Λ` leem;
4. as formas guardadas pelos fluxos modulares das cunhas de um ponto são `c·η`: o sinal do tempo vem delas. -/
theorem qual_relogio_e_o_tempo :
    (¬ ∃ κ : vacuoDaCunha.Alg, GeraOTempo vacuoDaCunha κ) ∧
    (∀ (ι : Type) [Fintype ι] (L : Pernas vacuoDaCunha.fluxo ι),
      (∀ t a, vacuoDaCunha.fluxo.σ t (L.P a) ∈ Submodule.span ℝ (Set.range L.P)) → Fintype.card ι ≤ 1) ∧
    (∀ (Λ : generatedLorentz) (v : Fin 4 → ℝ),
      (∀ i, ∃ (t : ℝ) (x y : Spacetime), ∀ ψ,
        fluxoDaCunha (cunhaDaMoldura Λ x i) t ((fluxoDaCunha (cunhaDaMoldura Λ y i) t).symm ψ) = UF v ψ) ↔
        ∃ r : ℝ, v = r • (Λ.val.val *ᵥ Pi.single 0 1)) ∧
    ∀ (x : Spacetime) (B : Tensor4), GuardadaPelosFluxosModulares x B ↔ ∃ c : ℝ, B = c • eta4 :=
  ⟨nenhum_relogio_da_cunha_e_o_tempo,
    fun _ _ L h => nenhuma_familia_de_pernas_anda_com_o_tempo vacuoDaCunha.o_vacuo_e_kms vacuoDaCunha.o_vacuo_e_fiel
      ergodico_na_cunha L h,
    o_tempo_e_o_que_as_tres_cunhas_leem, a_metrica_sai_dos_fluxos_modulares⟩

/-! ## 3. Os dois fluxos na cunha -/

/-- ★★★★★ **A GEOMETRIA SAI DOS DOIS FLUXOS, NA CUNHA DE MAXWELL**: há quatro pernas do vácuo da luz com as quais, para toda tétrada
suave e toda conexão suave que guarda o que as cunhas guardam e tem 1ª ordem do cociclo nula, a conexão é a de spin e a 2ª ordem
do cociclo de Connes é o Riemann da métrica `Eᵀ η E`, em todo tempo modular. -/
theorem a_geometria_sai_dos_dois_fluxos_na_cunha :
    ∃ L : Pernas vacuoDaCunha.fluxo (Fin 4), ∀ (U : Set Coordinate4) (_ : IsOpen U) (E D : TensorField4)
      (_ : SmoothMatrixOn U E) (_ : SmoothMatrixOn U D) (_ : ∀ x ∈ U, E x * D x = 1) (_ : ∀ x ∈ U, D x * E x = 1)
      (ω : ConnectionField4) (_ : SmoothConnectionOn U ω) (_ : GuardaOQueAsCunhasGuardam U ω)
      (_ : ∀ x ∈ U, ∀ u w t, Tendsto (fun s : ℝ => s⁻¹ • (cocicloDoParalelogramo L E ω x u w s t - 1)) (𝓝[≠] 0) (𝓝 0)),
      (∀ x ∈ U, ω x = conexaoDeSpin E D x) ∧
      ∀ x ∈ U, ∀ i j v t, Tendsto
        (fun s : ℝ => (s ^ 2)⁻¹ • (cocicloDaVolta L E ω x (Pi.single i 1) (Pi.single j 1) v s t - 1)) (𝓝[≠] 0)
        (𝓝 (L.leitura (E x *ᵥ v) (E x *ᵥ (coordinateCurvature (frameLeviCivita E D) x i j *ᵥ v)) t)) := by
  obtain ⟨L⟩ := vacuoDaCunha.existem_pernas infinite_dimensional (Fin 4)
  exact ⟨L, fun U hU E D hE hD hED hDE ω hω hG h1 => os_dois_fluxos_escrevem_a_geometria L hU hE hD hED hDE ω hω hG h1⟩

end

end TGLExt.OTempoNaCunhaDeMaxwell
