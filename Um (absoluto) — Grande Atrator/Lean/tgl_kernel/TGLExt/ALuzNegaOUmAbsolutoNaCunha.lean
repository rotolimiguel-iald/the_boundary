import TGLExt.ANegacaoDeSiEmTodoTipo
import TGLExt.OTempoNaCunhaDeMaxwell

set_option autoImplicit false
set_option linter.unusedSectionVars false

/-!
# A luz nega o posto de Um absoluto na cunha de Maxwell do kernel (critério de tipo III₁)

`ANegacaoDeSiEmTodoTipo` prova, em qualquer tipo, que num vácuo modular ergódico de dimensão
infinita o estado do lado não é o Um absoluto (traço). Aqui as hipóteses saem do kernel, sem
hipótese a mais: a álgebra da cunha direita da luz (`net rightWedge`), de tipo III₁ pelo critério do
kernel, o vácuo de Fock e os boosts.

* ★★★★★ `a_luz_nega_o_um_absoluto_na_cunha`: a álgebra da cunha cumpre o critério de tipo III₁ do
  kernel (`Vinculo.IsTypeIII1`); o vácuo da luz está no zero do tempo modular (`U_t Ω = Ω`) e todo
  vetor parado é múltiplo dele; é KMS, positivo e fiel; o tempo modular é ergódico e anda; e o
  estado do vácuo na cunha NÃO é o Um absoluto (não é traço, nem nos elementos inteiros).
* ★★★★★ `a_forma_de_c4_na_cunha_da_luz`: lida como traço, a condição de lado de C4 (`1/n`) não é
  cumprida pelo vácuo na cunha da luz; a parte modular (o vácuo no zero do tempo modular, fixo,
  cíclico e separador) vale ali sem hipótese. O enunciado é sobre o estado do vácuo: não diz que
  nenhum estado da álgebra da cunha seja traço.

## Estatuto

Maxwell livre no Minkowski plano. `IsTypeIII1` é o critério do núcleo do kernel; a ligação de
Connes–Takesaki com a definição por `S(M)` é [KNOWN], não formalizada (como em
`OVacuoDaCunhaDeMaxwell`). Leitura [ONTO]: a luz nega o posto de Um absoluto que ela é, para ocupar
o posto de zero modular. `AFronteira` não se move. Sem sorry, sem axioma além do trio.
-/

namespace TGLExt.ALuzNegaOUmAbsolutoNaCunha

open TGLExt.ImportedSQ TGL.SpecificAQFT F1Rede.BosonicFock F1Fecho.PhysicalFockNet
open F1Fecho.CanonicalFockRegular
open OCocicloEmTodoTipo OEstadoPerturbadoPeloRelogio OsRelogiosInteirosDoVacuo
open OVacuoDaCunhaDeMaxwell
open OTempoNaoEUmRelogio OTempoNaCunhaDeMaxwell ANegacaoDeSiEmTodoTipo

noncomputable section

/-- ★★★★★ **A LUZ NEGA O POSTO DE UM ABSOLUTO NA CUNHA**, sem hipótese: a álgebra da cunha da luz
cumpre o critério de tipo III₁ do kernel (`Vinculo.IsTypeIII1`); o vácuo está no zero do tempo
modular e todo vetor parado é múltiplo dele; é KMS, positivo e fiel; o tempo modular é ergódico e
anda; e o estado do vácuo na cunha não é o Um absoluto (não é traço, nem nos elementos inteiros). -/
theorem a_luz_nega_o_um_absoluto_na_cunha :
    Vinculo.IsTypeIII1 (net rightWedge) ∧
    (∀ t, vacuoDaCunha.U t vacuoDaCunha.Ω = vacuoDaCunha.Ω) ∧
    (∀ v, (∀ t, vacuoDaCunha.U t v = v) → ∃ c : ℂ, v = c • vacuoDaCunha.Ω) ∧
    KMS vacuoDaCunha.fluxo vacuoDaCunha.vac ∧ Positivo vacuoDaCunha.vac ∧ Fiel vacuoDaCunha.vac ∧
    Ergodico vacuoDaCunha.fluxo ∧
    (∃ x, vacuoDaCunha.fluxo.Inteiro x ∧ ∃ t : ℝ, vacuoDaCunha.fluxo.σ t x ≠ x) ∧
    ¬ UmAbsolutoNosInteiros vacuoDaCunha.fluxo vacuoDaCunha.vac ∧
    ¬ UmAbsoluto vacuoDaCunha.vac := by
  have hH : ¬ FiniteDimensional ℂ F := F1Rede.BosonicFock.infinite_dimensional
  have h := a_negacao_de_si_no_vacuo vacuoDaCunha hH ergodico_na_cunha
  exact ⟨Vinculo.maxwell_right_wedge_type_III1, vacuoDaCunha.fixo,
    fun v hv => so_o_vacuo_tem_frequencia v fun t => ⟨1, by rw [hv, one_smul]⟩,
    vacuoDaCunha.o_vacuo_e_kms, vacuoDaCunha.o_vacuo_e_positivo, vacuoDaCunha.o_vacuo_e_fiel,
    ergodico_na_cunha,
    h.2.2.2.2.1,
    o_lado_nao_tem_um_absoluto vacuoDaCunha hH ergodico_na_cunha,
    h.2.2.2.2.2⟩

/-- ★★★★★ **A FORMA DE C4 NA CUNHA DA LUZ**: o estado do vácuo na cunha não é traço nos elementos
inteiros (lida como traço, a condição de lado de C4 não é cumprida pelo vácuo), e o vácuo, fixo,
cíclico e separador, está no zero do tempo modular. -/
theorem a_forma_de_c4_na_cunha_da_luz :
    ¬ UmAbsolutoNosInteiros vacuoDaCunha.fluxo vacuoDaCunha.vac ∧
    (∀ t, vacuoDaCunha.U t vacuoDaCunha.Ω = vacuoDaCunha.Ω) ∧
    Dense {v | ∃ x ∈ net rightWedge, x vacuoDaCunha.Ω = v} ∧
    (∀ x ∈ net rightWedge, x vacuoDaCunha.Ω = 0 → x = 0) :=
  ⟨o_lado_nao_tem_um_absoluto vacuoDaCunha F1Rede.BosonicFock.infinite_dimensional
      ergodico_na_cunha,
    vacuoDaCunha.fixo, vacuoDaCunha.ciclico, vacuoDaCunha.separador⟩

end

end TGLExt.ALuzNegaOUmAbsolutoNaCunha
