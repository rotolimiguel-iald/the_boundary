import TGLExt.ACunhaErgodicaDaLuz
import TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico

/-!
# O fluxo da cunha da luz não é periódico

`TGLExt.ACunhaErgodicaDaLuz.aCunhaDaLuz` é a cunha ergódica da luz física
(`aCunhaDoFock physicalFockCertificate`), e `TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico` prova que
nenhuma `CunhaErgodica` tem fluxo periódico. Juntos, sem hipótese:

* `o_fluxo_da_cunha_da_luz_nao_e_periodico`: `V(T) ≠ 1` para todo `T ≠ 0`.
* `o_grupo_modular_da_cunha_da_luz_nao_e_periodico`: `Δ(t) ≠ 1` para todo `t ≠ 0`.
* `a_cunha_da_luz_nao_cabe_no_calibre_de_cuntz`: nenhuma injeção linear do espaço da cunha da luz
  no GNS de Cuntz entrelaça o fluxo com o calibre `U(κs)`, para nenhum `κ`.
* `ha_cunha_ergodica_de_fluxo_aperiodico`: existe `CunhaErgodica` com
  `FluxoAperiodicoForaDeCuntz`.

A álgebra desta cunha cumpre o critério do núcleo contínuo
(`Vinculo.Controles.a_luz_na_cunha_cumpre_o_criterio_do_nucleo`); que o critério dê o tipo III₁ de
Connes é [KNOWN: Connes e Takesaki, 1977], citado e não formalizado. `AFronteira` não é tocada:
[OPEN]. Sem sorry, sem axiom.
-/

set_option autoImplicit false

namespace TGLExt.OFluxoDaCunhaDaLuzNaoEPeriodico

open TGLExt.OPrecoPorTermoDaLuz TGLExt.ACunhaErgodicaDaLuz
open TGLExt.OFluxoDaCunhaErgodicaNaoEPeriodico

/-- O fluxo da cunha da luz não tem período: `V(T) ≠ 1` para todo `T ≠ 0`. -/
theorem o_fluxo_da_cunha_da_luz_nao_e_periodico :
    ¬ ∃ T : ℝ, T ≠ 0 ∧ ∀ ψ : aCunhaDaLuz.H, aCunhaDaLuz.V T ψ = ψ :=
  o_fluxo_da_cunha_ergodica_nao_e_periodico aCunhaDaLuz

/-- O grupo modular da cunha da luz não tem período: `Δ(t) ≠ 1` para todo `t ≠ 0`. -/
theorem o_grupo_modular_da_cunha_da_luz_nao_e_periodico :
    ¬ ∃ t : ℝ, t ≠ 0 ∧ ∀ ψ : aCunhaDaLuz.H, aCunhaDaLuz.Δ t ψ = ψ :=
  o_grupo_modular_da_cunha_ergodica_nao_e_periodico aCunhaDaLuz

/-- Nenhuma injeção linear do espaço da cunha da luz no GNS de Cuntz entrelaça o fluxo com o
    calibre `U(κs)`. -/
theorem a_cunha_da_luz_nao_cabe_no_calibre_de_cuntz
    (W : aCunhaDaLuz.H →ₗ[ℂ] TGLExt.OGNSDeCuntz.HGNS) (hW : Function.Injective W) (κ : ℝ) :
    ¬ ∀ (s : ℝ) (ψ : aCunhaDaLuz.H),
      W (aCunhaDaLuz.V s ψ) = TGLExt.OFatorDeCuntz.U (κ * s) (W ψ) :=
  fun hint => nenhuma_cunha_ergodica_no_calibre_de_cuntz aCunhaDaLuz W hW κ hint

/-- Existe cunha ergódica com `FluxoAperiodicoForaDeCuntz`: a da luz. -/
theorem ha_cunha_ergodica_de_fluxo_aperiodico :
    ∃ C : CunhaErgodica, FluxoAperiodicoForaDeCuntz C :=
  ⟨aCunhaDaLuz, toda_cunha_ergodica_e_aperiodica aCunhaDaLuz⟩

end TGLExt.OFluxoDaCunhaDaLuzNaoEPeriodico
