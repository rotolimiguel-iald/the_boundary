import TGLExt.Posto
import TGLExt.OProjetorNosNomes
import TGLExt.Fronteira418.QWEN.PombosFechamento

set_option autoImplicit false

/-!
# O posto de Hilbert e a queda por gradiente

O espaço de Hilbert entra como campo de gradiente, não como uma casa adicional. O posto normalizado
é um estado puro de rank um. A condição operacional é a queda estrita do custo: quando ela existe,
o chão é alcançado em no máximo o custo inicial, logo em no máximo `|φ|` quedas. No pombo `5/4`,
nenhuma execução pode entregar custo zero, porque a fórmula original não tem Nome.
-/

namespace TGLExt.OComprimentoDaQuedaPorGradiente

open TGLExt TGLExt.TraducaoTuring Cube418 Matrix
open TGLExt.Posto TGLExt.OProjetorNosNomes TGLExt.ADerivadaNoZeroELocal
open Fronteira418.QWEN

/-- A transição desce estritamente o custo sempre que ainda não está no chão. -/
def QuedaEstrita {n : ℕ} (φ : CNF n) (passo : Assignment n → Assignment n) : Prop :=
  ∀ w, 0 < custoCNF φ w → custoCNF φ (passo w) < custoCNF φ w

/-- Um gradiente com posto: um estado normalizado e uma transição de queda estrita. -/
structure GradienteComPosto {n : ℕ} (φ : CNF n) where
  vetor : Assignment n → ℂ
  normalizado : star vetor ⬝ᵥ vetor = 1
  passo : Assignment n → Assignment n
  queda : QuedaEstrita φ passo

/-- O posto normalizado usado pelo gradiente tem rank um. -/
theorem o_posto_do_gradiente_e_um {n : ℕ} {φ : CNF n} (G : GradienteComPosto φ) :
    (vecMulVec G.vetor (star G.vetor)).rank = 1 := by
  exact (rankOne_density_normalized G.vetor G.normalizado).2.2.2

/-- Uma queda estrita encontra o chão em no máximo o custo inicial. -/
theorem a_queda_encontra_o_chao {n : ℕ} (φ : CNF n) (passo : Assignment n → Assignment n)
    (hQ : QuedaEstrita φ passo) (w : Assignment n) :
    ∃ k ≤ custoCNF φ w, custoCNF φ (passo^[k] w) = 0 := by
  generalize hC : custoCNF φ w = c
  induction c using Nat.strong_induction_on generalizing w with
  | h c ih =>
      by_cases hc : c = 0
      · subst c
        exact ⟨0, by simp, by simp_all⟩
      · have hpos : 0 < custoCNF φ w := by omega
        have hlt : custoCNF φ (passo w) < c := by
          have h := hQ w hpos
          omega
        obtain ⟨k, hk, hz⟩ := ih (custoCNF φ (passo w)) hlt (passo w) rfl
        refine ⟨k + 1, by omega, ?_⟩
        rw [Function.iterate_succ_apply]
        exact hz

/-- O prazo é no máximo o número de cláusulas da fórmula. -/
theorem a_queda_tem_prazo_linear {n : ℕ} (φ : CNF n) (passo : Assignment n → Assignment n)
    (hQ : QuedaEstrita φ passo) (w : Assignment n) :
    ∃ k ≤ φ.length, custoCNF φ (passo^[k] w) = 0 := by
  obtain ⟨k, hk, hz⟩ := a_queda_encontra_o_chao φ passo hQ w
  exact ⟨k, hk.trans (o_custo_cabe φ w), hz⟩

/-- Um gradiente com posto encontra o chão dentro do prazo linear. -/
theorem o_gradiente_com_posto_encontra_o_chao {n : ℕ} {φ : CNF n}
    (G : GradienteComPosto φ) (w : Assignment n) :
    ∃ k ≤ φ.length, custoCNF φ (G.passo^[k] w) = 0 := by
  exact a_queda_tem_prazo_linear φ G.passo G.queda w

/-- No pombo cinco por quatro, nenhuma queda pode entregar custo zero. -/
theorem no_pombo_o_gradiente_nao_entrega_zero
    (G : GradienteComPosto (phpVerdadeira 5 4)) (w : Assignment 20) (k : ℕ) :
    custoCNF (phpVerdadeira 5 4) (G.passo^[k] w) ≠ 0 := by
  intro hz
  have hs : SAT (phpVerdadeira 5 4) :=
    ⟨G.passo^[k] w, (custoCNF_zero_sse _ _).mp hz⟩
  exact (phpVerdadeira_sem_nome (by norm_num)) hs

#print axioms o_posto_do_gradiente_e_um
#print axioms a_queda_encontra_o_chao
#print axioms a_queda_tem_prazo_linear
#print axioms o_gradiente_com_posto_encontra_o_chao
#print axioms no_pombo_o_gradiente_nao_entrega_zero

end TGLExt.OComprimentoDaQuedaPorGradiente
