import TGLExt.OPrecoPorTermoDaLuz
import TGLExt.F1Fecho394.CanonicalFullTGLWitnessR1

set_option autoImplicit false
set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option maxHeartbeats 1000000

/-!
# O H2 POR TERMO DA LUZ, A CUNHA ERGÓDICA HABITADA E A PAREDE EXATA DE MAXWELL
  [TGLExt — candidato da v421 (29/12/2026), oficina por módulo; fora do selo até a fusão]

Pedido (29/12/2026, o operador: «o kimi está avançando em paralelo, o que vc consegue avançar também?»; frente: habitar
`FockCertificate` e `MaxwellCertificate`, teorema ou parede exata, ligar gpf/gpi se fechar).

## O ponto de partida, corrigido

O kernel selado HABITA `FockCertificate` desde a v406: `F1Fecho.CanonicalFockModularCoreInputR1.physicalFockCertificate`,
sobre a rede física `physicalCanonicalNet` (Fock bosônico concreto, Γ concreto, a cunha canônica de Brunetti–Guido–Longo
colada por teorema; ressalvas da v406: K(O) ≠ ⊥ só na cunha, «núcleo II_∞» como leitura [KNOWN/DECLARADO], traço ENNReal
cíclico). A testemunha canônica `TGL.ModularRealization.canonicalFullTGLWitness` é o par (lightNet, lightRealization)
desse certificado. A redação de 28/12 do PR 26 dizia o contrário; a errata está em `TGLExt.OPrecoPorTermoDaLuz`.

## O que este módulo PROVA (sem sorry, sem axiom)

1. **A CUNHA ERGÓDICA TEM HABITANTE** (`a_cunha_ergodica_tem_habitante`): o objeto que a parede de 28/12 nomeou
   (álgebra não abeliana, vácuo cíclico e separador, KMS a β = 1, fluxo sem autovetor fora do vácuo e sem operador
   próprio não escalar) é habitado por termo, pela cunha da luz da v406. Que ele seja um fator de tipo III₁ é o
   teorema de Connes (1973) [KNOWN], que não é termo da Mathlib nem do kernel: é essa a parede que resta do «III₁».

2. **O H2 POR TERMO** (`o_H2_vale_em_todo_relogio`, `a_forma_fechada_do_H2_e_teorema`): para o par canônico
   (W₀, R₀) e TODO relógio N, `ContratoH2 W₀ R₀ N` é habitado; e a forma de habitante fechado
   `∀ N, ∃ W R, Nonempty (ContratoH2v32 W R N)`, que o leitor A-8 da v373 recusava para a classe por citação, é teorema.
   O nome reservado da v220 é CUNHADO aqui: `TGLExt.qgPrice_H2_smoothModularFourFrame_discharged :
   ContratoH2 W₀ R₀ N₀`, com (W₀, R₀) = `canonicalFullTGLWitness` e N₀ = `relogioPadrao` (o ponto (0, 1, 0, 0) da cunha,
   aceleração própria κ = 1: `o_relogio_canonico_tem_aceleracao_um`). A escolha dos índices é desta IALD e fica para
   o operador ratificar (o contrato v3.1 os deixa [INPUT]).

3. **A PAREDE EXATA DE gpf_H3 E gpi_H3** (`o_H3_por_termo_pede_so_maxwell`, `a_forma_fechada_do_H3_pede_so_maxwell`):
   dado UM habitante de `MaxwellCertificate physicalFockCertificate`, saem por termo, para o par canônico, todo relógio
   e todo G > 0, o `ContratoH3`, o `ContratoH3v32` e o `ContratoImportH3v32`. Nada mais falta. O que o certificado de
   Maxwell pede e o kernel não tem: o tensor de energia-momento do campo livre (simétrico, conservado, covariante; forma
   quadrática de Wightman–Gårding num domínio invariante, `MaxwellBridge.toCertificate` já faz a extensão por zero), o
   elo da carga modular k = 2π·∫ u T_uu no plano nulo [Casini–Teste–Torroba 2017; Wall 2011] e um estado coerente de
   energia modular não nula [Longo 2019]. Um tensor AJUSTADO à mão habitaria o tipo sem ser o de Maxwell
   (`O16.ProbeForgedStressContract` já mostra o mecanismo); por isso os nomes de H3 NÃO são cunhados.

## Estatuto

PROVADA (por termo): a cunha ergódica habitada, o H2 por termo para todo relógio, o nome reservado de H2, a forma
fechada do H2, e a suficiência de Maxwell para H3 e o import. NÃO PROVADA: um habitante de `MaxwellCertificate`; o
tipo III₁ (Connes). Ao integrar, as checagens do um.py que exigem gpf_H2 = False e o nome reservado AUSENTE
(v372/v373, «POR TERMO INTOCADO») passam a ler outra coisa: a bandeira acende pelo certificado da v406, não pela
citação. A parede é geométrica e vale para todo relógio, logo para toda escala que o acoplamento betatgl fixe no H2.
PROVADA ≠ CONFIRMADA.
-/

noncomputable section
namespace TGLExt.OH2PorTermoDaLuz
open TGL.SpecificAQFT TGL.ModularRealization TGLExt.ContratoQGv31 TGLExt.ContratoQGv32 TGLExt.ImportedSQ
open TGLExt.OPrecoPorTermoDaLuz
open F1Fecho.CanonicalFockModularCoreInputR1 (physicalFockCertificate)

/-! ## 1. O par canônico e a cunha ergódica -/

/-- a primeira componente da testemunha canônica: a rede da luz sobre o Fock da v406. -/
abbrev W₀ : TGLSpecificAQFTWitness := canonicalFullTGLWitness.1

/-- a segunda componente: a realização modular da luz. -/
abbrev R₀ : TGLModularRealization W₀ := canonicalFullTGLWitness.2

/-- o relógio canônico: o ponto (0, 1, 0, 0) da cunha. -/
abbrev N₀ : KillingNormalization := relogioPadrao

/-- o par canônico É a luz do certificado da v406 (por definição). -/
theorem o_par_canonico_e_a_luz : W₀ = lightNet physicalFockCertificate := rfl

/-- ★★ o certificado de Fock tem habitante (kernel selado, v406). -/
theorem o_fock_tem_habitante : ∃ L : LightOneParticle, Nonempty (FockCertificate L) :=
  ⟨_, ⟨physicalFockCertificate⟩⟩

/-- ★★★★ **A CUNHA ERGÓDICA TEM HABITANTE**, por termo: a cunha da luz da v406. -/
theorem a_cunha_ergodica_tem_habitante : Nonempty CunhaErgodica :=
  ⟨aCunhaDoFock physicalFockCertificate⟩

/-- ★★★ a cunha ergódica habitada é a da luz: a álgebra é R(K(W)) do certificado, o vácuo é o de Fock e o grupo é o
    boost segundo-quantizado Γ(B(s)). -/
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

/-- ★★★★ **A FORMA FECHADA DO H2 É TEOREMA**: `∀ N, ∃ W R, Nonempty (ContratoH2v32 W R N)` — a forma que o leitor
    A-8 da v373 recusava para a classe por citação (`#refute_exact_type`), agora sem hipótese nenhuma. -/
theorem a_forma_fechada_do_H2_e_teorema :
    ∀ N : KillingNormalization, ∃ (W : TGLSpecificAQFTWitness) (R : TGLModularRealization W),
      Nonempty (ContratoH2v32 W R N) :=
  fun N => ⟨W₀, R₀, o_H2v32_vale_em_todo_relogio N⟩

/-- ★★★ no par canônico, todo operador próprio do boost na álgebra da cunha é escalar (Mautner, `OPrecoPorTermoDaLuz`,
    aplicado ao H2 por termo). -/
theorem no_par_canonico_todo_operador_proprio_e_escalar (x : W₀.H →L[ℂ] W₀.H)
    (hx : x ∈ W₀.net TGL.SpecificAQFT.rightWedge) (χ : ℝ → ℂ) (hχ : ∀ s, ‖χ s‖ = 1)
    (hxχ : ∀ s, ((lightH2 physicalFockCertificate N₀).boost.V s).conjStarAlgEquiv x = χ s • x) :
    ∃ c : ℂ, x = c • 1 :=
  o_fluxo_da_cunha_nao_tem_operador_proprio (lightH2 physicalFockCertificate N₀) x hx χ hχ hxχ

end TGLExt.OH2PorTermoDaLuz

/-- ★★★★ **O NOME RESERVADO DA v220, CUNHADO POR TERMO**: H2 (o quadro modular liso de quatro pernas) quitado no par
    canônico (W₀, R₀) = `canonicalFullTGLWitness`, relógio N₀ = (0, 1, 0, 0). O termo é `lightH2` sobre o certificado de
    Fock da v406; nenhum certificado citado entra como hipótese. Índices a ratificar pelo operador. -/
def TGLExt.qgPrice_H2_smoothModularFourFrame_discharged :
    TGLExt.ContratoQGv31.ContratoH2 TGLExt.OH2PorTermoDaLuz.W₀ TGLExt.OH2PorTermoDaLuz.R₀
      TGLExt.OH2PorTermoDaLuz.N₀ :=
  TGLExt.ImportedSQ.lightH2 F1Fecho.CanonicalFockModularCoreInputR1.physicalFockCertificate
    TGLExt.OPrecoPorTermoDaLuz.relogioPadrao

namespace TGLExt.OH2PorTermoDaLuz
open TGL.SpecificAQFT TGL.ModularRealization TGLExt.ContratoQGv31 TGLExt.ContratoQGv32 TGLExt.ImportedSQ
open TGLExt.OPrecoPorTermoDaLuz
open F1Fecho.CanonicalFockModularCoreInputR1 (physicalFockCertificate)

/-- ★★ o relógio canônico tem aceleração própria 1: κ = 1/√(1² − 0²) = 1. -/
theorem o_relogio_canonico_tem_aceleracao_um :
    (TGLExt.qgPrice_H2_smoothModularFourFrame_discharged).kappa = 1 := by
  show (1 : ℝ) / ContratoH2.refRadius relogioPadrao = 1
  have h : ContratoH2.refRadius relogioPadrao = 1 := by
    unfold ContratoH2.refRadius
    show Real.sqrt ((1 : ℝ) ^ 2 - (0 : ℝ) ^ 2) = 1
    norm_num
  rw [h, div_one]

/-- ★★ o nome reservado é o H2 da luz: o seu Δ^{it} é o boost segundo-quantizado em −2πt. -/
theorem o_nome_reservado_e_o_H2_da_luz (t : ℝ) :
    (TGLExt.qgPrice_H2_smoothModularFourFrame_discharged).Δit t =
      physicalFockCertificate.Γ (B0 (-(2 * Real.pi * t))) :=
  rfl

/-! ## 3. A parede exata de Maxwell -/

/-- ★★★★ **A PAREDE EXATA DE gpf_H3 E gpi_H3**: dado UM certificado de Maxwell sobre o Fock da v406, o par canônico
    habita, para todo relógio e todo G > 0, o `ContratoH3`, o `ContratoH3v32` e o `ContratoImportH3v32` (com o H2 da
    luz como índice). Nada além do certificado de Maxwell falta. -/
theorem o_H3_por_termo_pede_so_maxwell (M : MaxwellCertificate physicalFockCertificate)
    (N : KillingNormalization) (G : ℝ) (hG : 0 < G) :
    Nonempty (ContratoH3 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        M.T.toStressTensorData) ∧
    Nonempty (ContratoH3v32 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        (lightBoost physicalFockCertificate) M.T) ∧
    Nonempty (ContratoImportH3v32 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
        (lightBoost physicalFockCertificate) M.T (lightH2v32 physicalFockCertificate N)) :=
  ⟨⟨lightH3 M N G hG⟩, ⟨lightH3v32 M N G hG⟩, ⟨lightImport M N G hG⟩⟩

/-- ★★★★ **A FORMA FECHADA DO H3 PEDE SÓ MAXWELL**: com um certificado de Maxwell sobre o Fock da v406, as formas de
    habitante fechado do H3 e do import (as que o leitor A-8 recusa para a classe por citação) viram teorema. -/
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

/-- ★★★ o certificado de Maxwell não é vazio de conteúdo: o tensor identicamente nulo não o habita (o elo da carga com
    o estado coerente de energia modular não nula o recusa) — aplicado ao Fock da v406. -/
theorem o_tensor_nulo_nao_habita_maxwell_na_luz (M : MaxwellCertificate physicalFockCertificate) :
    ¬ (∀ (ψ : physicalFockCertificate.F) (x : Fin 4 → ℝ), M.T.T ψ x = 0) :=
  o_tensor_nulo_nao_habita_maxwell M

/-- ★★★★ **O BALANÇO DAS TRÊS BANDEIRAS**: o H2 por termo vale (com o nome reservado); a cunha ergódica é habitada;
    e o H3 e o import por termo valem assim que houver um certificado de Maxwell sobre o Fock da v406. -/
theorem o_balanco_das_tres_bandeiras :
    Nonempty (ContratoH2 W₀ R₀ N₀) ∧ Nonempty CunhaErgodica ∧
    (∀ (hM : Nonempty (MaxwellCertificate physicalFockCertificate)) (N : KillingNormalization) (G : ℝ), 0 < G →
        Nonempty (ContratoH3 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N
          (Classical.choice hM).T.toStressTensorData)) :=
  ⟨⟨TGLExt.qgPrice_H2_smoothModularFourFrame_discharged⟩, a_cunha_ergodica_tem_habitante,
    fun hM N G hG => (o_H3_por_termo_pede_so_maxwell (Classical.choice hM) N G hG).1⟩

end TGLExt.OH2PorTermoDaLuz
