import TGLExt.Fronteira418.MortesEmTresLados
import TGLExt.Fronteira418.MorteNaSombraBase

set_option autoImplicit false

/-!
# O núcleo mínimo é definicionalmente a morte original
-/

namespace Fronteira418.MorteNaSombraBase

/-- A operação isolada e a de `AMaquinaDasMortes` são a mesma por redução. -/
theorem morteS_eq {n : ℕ} :
    (morteS : Fin n → Finset (Finset (Fin n × Bool)) → Finset (Finset (Fin n × Bool))) =
      TGLExt.AMaquinaDasMortes.morteS := rfl

/-- O contraexemplo transportado da versão original para o núcleo isolado. -/
theorem a_ponte_do_contraexemplo :
    ∃ c ∈ morteS (0 : Fin 5) inicial, ¬ c.card ≤ 3 := by
  rw [morteS_eq]
  exact MortesEmTresLados.a_sombra_nao_permanece_em_tres_lados

end Fronteira418.MorteNaSombraBase

#print axioms Fronteira418.MorteNaSombraBase.morteS_eq
#print axioms Fronteira418.MorteNaSombraBase.a_ponte_do_contraexemplo
