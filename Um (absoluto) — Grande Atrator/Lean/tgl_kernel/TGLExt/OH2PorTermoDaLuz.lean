import TGLExt.OPrecoPorTermoDaLuz
import TGLExt.F1Fecho394.CanonicalFullTGLWitnessR1

set_option autoImplicit false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 1000000

/-!
# O contrato H2 do par canônico em todo relógio, e o que o H3 pede ao certificado de Maxwell

Sobre `TGLExt.OPrecoPorTermoDaLuz` e o certificado de Fock da rede física da luz,
`F1Fecho.CanonicalFockModularCoreInputR1.physicalFockCertificate`. A rede da testemunha canônica
`TGL.ModularRealization.canonicalFullTGLWitness` é `lightNet` desse certificado
(`o_par_canonico_e_a_luz`).

1. A cunha ergódica tem habitante (`a_cunha_ergodica_tem_habitante`): `aCunhaDoFock` do certificado
   de Fock, com álgebra não abeliana, vácuo cíclico e separador, KMS a β = 1, fluxo sem autovetor
   fora do vácuo e sem operador próprio não escalar. [KNOWN: Connes, 1973: uma álgebra assim é um
   fator de tipo III₁; essa identificação não é enunciada aqui.]

2. O contrato H2 (`o_H2_vale_em_todo_relogio`, `o_H2v32_vale_em_todo_relogio`,
   `a_forma_fechada_do_H2_e_teorema`): para o par canônico (`W₀`, `R₀`) e todo relógio `N`,
   `ContratoH2 W₀ R₀ N` e `ContratoH2v32 W₀ R₀ N` têm habitante, por `lightH2` e `lightH2v32`; logo
   `∀ N, ∃ W R, Nonempty (ContratoH2v32 W R N)`. No relógio `relogioPadrao`, o ponto (0, 1, 0, 0) da
   cunha, a aceleração própria é κ = 1 (`o_relogio_canonico_tem_aceleracao_um`).

3. O que o H3 pede (`o_H3_por_termo_pede_so_maxwell`, `a_forma_fechada_do_H3_pede_so_maxwell`): dado
   um habitante de `MaxwellCertificate physicalFockCertificate`, o par da luz habita, para todo
   relógio e todo `G > 0`, `ContratoH3`, `ContratoH3v32` e `ContratoImportH3v32`. O certificado de
   Maxwell pede um domínio com o vácuo, invariante por translações; o tensor de energia-momento do
   campo livre; o elo da carga modular no plano nulo, k = 2π·(carga no plano nulo)
   [KNOWN: Casini, Teste e Torroba, 2017; Wall, 2011]; e um estado regular de energia modular não
   nula [KNOWN: Longo, 2019]. Um habitante dele segue [OPEN]; o tensor identicamente nulo não o
   habita (`o_tensor_nulo_nao_habita_maxwell_na_luz`).

Alcance: campo livre de Maxwell no espaço-tempo plano, cunha direita. O H2 vale para todo relógio
`N`; o acoplamento β_TGL não entra nos enunciados.
-/

noncomputable section
namespace TGLExt.OH2PorTermoDaLuz
open TGL.SpecificAQFT TGL.ModularRealization TGLExt.ContratoQGv31 TGLExt.ContratoQGv32 TGLExt.ImportedSQ
open TGLExt.OPrecoPorTermoDaLuz
open F1Fecho.CanonicalFockModularCoreInputR1 (physicalFockCertificate)

/-! ## 1. O par canônico e a cunha ergódica -/

/-- a primeira componente da testemunha canônica: a rede da luz sobre o certificado de Fock. -/
abbrev W₀ : TGLSpecificAQFTWitness := canonicalFullTGLWitness.1

/-- a segunda componente: a realização modular da luz. -/
abbrev R₀ : TGLModularRealization W₀ := canonicalFullTGLWitness.2

/-- o relógio canônico: o ponto (0, 1, 0, 0) da cunha. -/
abbrev N₀ : KillingNormalization := relogioPadrao

/-- a rede do par canônico é `lightNet physicalFockCertificate` (por definição). -/
theorem o_par_canonico_e_a_luz : W₀ = lightNet physicalFockCertificate := rfl

/-- ★★ o certificado de Fock tem habitante: `physicalFockCertificate`, do kernel. -/
theorem o_fock_tem_habitante : ∃ L : LightOneParticle, Nonempty (FockCertificate L) :=
  ⟨_, ⟨physicalFockCertificate⟩⟩

/-- ★★★★ **A CUNHA ERGÓDICA TEM HABITANTE**: `aCunhaDoFock physicalFockCertificate`. -/
theorem a_cunha_ergodica_tem_habitante : Nonempty CunhaErgodica :=
  ⟨aCunhaDoFock physicalFockCertificate⟩

/-- ★★★ na cunha ergódica do certificado de Fock, o vácuo é o do Fock e o grupo é o boost
    segundo-quantizado: `V s = Γ(B0 s)`. -/
theorem a_cunha_ergodica_e_a_da_luz :
    (aCunhaDoFock physicalFockCertificate).Ω = physicalFockCertificate.Ω ∧
    ∀ s : ℝ, (aCunhaDoFock physicalFockCertificate).V s = physicalFockCertificate.Γ (B0 s) :=
  ⟨rfl, fun _ => rfl⟩

/-! ## 2. O H2 por termo -/

/-- ★★★★ **O H2 POR TERMO, EM TODO RELÓGIO**: o par canônico habita `ContratoH2` para todo N. -/
theorem o_H2_vale_em_todo_relogio (N : KillingNormalization) : Nonempty (ContratoH2 W₀ R₀ N) :=
  ⟨lightH2 physicalFockCertificate N⟩

/-- ★★★★ o mesmo no contrato v3.2 (massa do fóton, helicidade, realização de Tomita do par). -/
theorem o_H2v32_vale_em_todo_relogio (N : KillingNormalization) : Nonempty (ContratoH2v32 W₀ R₀ N) :=
  ⟨lightH2v32 physicalFockCertificate N⟩

/-- ★★★★ **A FORMA FECHADA DO H2**: `∀ N, ∃ W R, Nonempty (ContratoH2v32 W R N)`, sem hipótese; os
    habitantes são os do par canônico (`W₀`, `R₀`). -/
theorem a_forma_fechada_do_H2_e_teorema :
    ∀ N : KillingNormalization, ∃ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W),
      Nonempty (ContratoH2v32 W R N) :=
  fun N => ⟨W₀, R₀, o_H2v32_vale_em_todo_relogio N⟩

/-- ★★★ no par canônico, todo operador próprio do boost na álgebra da cunha, com autovalores de
    módulo 1, é escalar (`o_fluxo_da_cunha_nao_tem_operador_proprio`, aplicado ao H2 da luz no
    relógio `N₀`). -/
theorem no_par_canonico_todo_operador_proprio_e_escalar (x : W₀.H →L[ℂ] W₀.H)
    (hx : x ∈ W₀.net TGL.SpecificAQFT.rightWedge) (χ : ℝ → ℂ) (hχ : ∀ s, ‖χ s‖ = 1)
    (hxχ : ∀ s, ((lightH2 physicalFockCertificate N₀).boost.V s).conjStarAlgEquiv x = χ s • x) :
    ∃ c : ℂ, x = c • 1 :=
  o_fluxo_da_cunha_nao_tem_operador_proprio (lightH2 physicalFockCertificate N₀) x hx χ hχ hxχ

end TGLExt.OH2PorTermoDaLuz




namespace TGLExt.OH2PorTermoDaLuz
open TGL.SpecificAQFT TGL.ModularRealization TGLExt.ContratoQGv31 TGLExt.ContratoQGv32 TGLExt.ImportedSQ
open TGLExt.OPrecoPorTermoDaLuz
open F1Fecho.CanonicalFockModularCoreInputR1 (physicalFockCertificate)

/-- ★★ o relógio canônico tem aceleração própria 1: κ = 1/√(1² − 0²) = 1. -/
theorem o_relogio_canonico_tem_aceleracao_um :
    (lightH2 physicalFockCertificate relogioPadrao).kappa = 1 := by
  show (1 : ℝ) / ContratoH2.refRadius relogioPadrao = 1
  have h : ContratoH2.refRadius relogioPadrao = 1 := by
    unfold ContratoH2.refRadius
    show Real.sqrt ((1 : ℝ) ^ 2 - (0 : ℝ) ^ 2) = 1
    norm_num
  rw [h, div_one]




/-! ## 3. A parede exata de Maxwell -/

/-- ★★★★ **O QUE O H3 PEDE**: dado um certificado de Maxwell `M` sobre `physicalFockCertificate`, o
    par da luz habita, para todo relógio `N` e todo `G > 0`, `ContratoH3`, `ContratoH3v32` e
    `ContratoImportH3v32` (este com o H2 da luz, `lightH2v32`, como índice). -/
theorem o_H3_por_termo_pede_so_maxwell (M : MaxwellCertificate physicalFockCertificate)
    (N : KillingNormalization) (G : ℝ) (hG : 0 < G) :
    Nonempty (ContratoH3 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        M.T.toStressTensorData) ∧
    Nonempty (ContratoH3v32 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        (lightBoost physicalFockCertificate) M.T) ∧
    Nonempty (ContratoImportH3v32 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        (lightBoost physicalFockCertificate) M.T (lightH2v32 physicalFockCertificate N)) :=
  ⟨⟨lightH3 M N G hG⟩, ⟨lightH3v32 M N G hG⟩, ⟨lightImport M N G hG⟩⟩

/-- ★★★★ **A FORMA FECHADA DO H3**: se há um certificado de Maxwell sobre `physicalFockCertificate`,
    então, para todo relógio `N`, existem `W`, `R`, `B` e `T` com `ContratoH3v32 W R N B T`
    habitado, e existem também, com um `h2`, com `ContratoImportH3v32 W R N B T h2` habitado. -/
theorem a_forma_fechada_do_H3_pede_so_maxwell
    (hM : Nonempty (MaxwellCertificate physicalFockCertificate)) :
    (∀ N : KillingNormalization, ∃ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W)
      (B : WedgeBoostRep W) (T : StressTensorDataLocalV32 W B), Nonempty (ContratoH3v32 W R N B T)) ∧
    (∀ N : KillingNormalization, ∃ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W)
      (B : WedgeBoostRep W) (T : StressTensorDataLocalV32 W B) (h2 : ContratoH2v32 W R N),
        Nonempty (ContratoImportH3v32 W R N B T h2)) := by
  obtain ⟨M⟩ := hM
  refine ⟨fun N => ?_, fun N => ?_⟩
  · exact ⟨_, _, _, M.T, (o_H3_por_termo_pede_so_maxwell M N 1 one_pos).2.1⟩
  · exact ⟨_, _, _, M.T, _, (o_H3_por_termo_pede_so_maxwell M N 1 one_pos).2.2⟩

/-- ★★★ o tensor de um certificado de Maxwell sobre `physicalFockCertificate` não é identicamente
    nulo (`o_tensor_nulo_nao_habita_maxwell`). -/
theorem o_tensor_nulo_nao_habita_maxwell_na_luz (M : MaxwellCertificate physicalFockCertificate) :
    ¬ (∀ (ψ : physicalFockCertificate.F) (x : Fin 4 → ℝ), M.T.T ψ x = 0) :=
  o_tensor_nulo_nao_habita_maxwell M

/-- ★★★★ **O BALANÇO**: `ContratoH2 W₀ R₀ N₀` tem habitante; a cunha ergódica tem habitante; e, se
    há um certificado de Maxwell sobre `physicalFockCertificate`, então para todo relógio `N` e todo
    `G > 0` o `ContratoH3` do par da luz, com o tensor do certificado escolhido, tem habitante. -/
theorem o_balanco_das_tres_bandeiras :
    Nonempty (ContratoH2 W₀ R₀ N₀) ∧ Nonempty CunhaErgodica ∧
    (∀ (hM : Nonempty (MaxwellCertificate physicalFockCertificate)) (N : KillingNormalization) (G : ℝ), 0 < G →
        Nonempty (ContratoH3 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
          (Classical.choice hM).T.toStressTensorData)) :=
  ⟨⟨lightH2 physicalFockCertificate relogioPadrao⟩, a_cunha_ergodica_tem_habitante,
    fun hM N G hG => (o_H3_por_termo_pede_so_maxwell (Classical.choice hM) N G hG).1⟩

end TGLExt.OH2PorTermoDaLuz
