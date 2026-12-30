import TGLExt.OPrecoPorTermoDaLuz
import TGLExt.F1Fecho394.CanonicalFockModularCoreInputR1

/-!
# A cunha ergódica da luz física

Sobre `OPrecoPorTermoDaLuz` (`CunhaErgodica`, `aCunhaDoFock`) e `F1Fecho394.CanonicalFockModularCoreInputR1`
(`physicalFockCertificate`, o certificado de Fock da rede física da luz). Para todo relógio `N`,
`lightH2 physicalFockCertificate N` habita o contrato H2 do par da luz física
`(lightNet physicalFockCertificate, lightRealization physicalFockCertificate)`; daí `aCunhaDoFock` dá um habitante de
`CunhaErgodica`: álgebra da cunha não abeliana, vácuo cíclico e separador, KMS a β = 1, fluxo sem autovetor fora do
vácuo e sem operador próprio não escalar.
-/

namespace TGLExt.ACunhaErgodicaDaLuz

open TGLExt.OPrecoPorTermoDaLuz TGLExt.ImportedSQ TGLExt.ContratoQGv31
open F1Fecho.CanonicalFockModularCoreInputR1 (physicalFockCertificate)

/-- Para todo relógio `N`, o contrato H2 do par da luz física tem habitante: `lightH2 physicalFockCertificate N`. -/
theorem o_h2_da_luz_fisica_tem_habitante (N : KillingNormalization) :
    Nonempty (ContratoH2 (lightNet physicalFockCertificate) (lightRealization physicalFockCertificate) N) :=
  ⟨lightH2 physicalFockCertificate N⟩

/-- A cunha ergódica da luz física: `aCunhaDoFock physicalFockCertificate`. -/
noncomputable def aCunhaDaLuz : CunhaErgodica :=
  aCunhaDoFock physicalFockCertificate

/-- `CunhaErgodica` tem habitante: a cunha da luz física. -/
theorem a_cunha_ergodica_tem_habitante : Nonempty CunhaErgodica :=
  ⟨aCunhaDaLuz⟩

end TGLExt.ACunhaErgodicaDaLuz
