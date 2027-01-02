import TGLExt.Kimi.AAlvoTipadoDoNomeUnico
import TGLExt.Kimi.APlacaDoAlvoTipado

set_option autoImplicit false

/-!
# O reconhecedor da raiz tipada

O reconhecedor da raiz recebe apenas uma fórmula tipada. O alvo tipado com prefixos fornece esse
reconhecedor pela consulta com prefixo vazio, reutilizando a mesma TM2. A função canônica de paridade
também fornece o alvo quando acompanhada de uma realização polinomial. A aplicação à placa usa apenas
a correção do reconhecedor, sem computabilidade da placa e sem qualquer fronteira.
-/

namespace TGLExt.Kimi.AReconhecedorDaRaizTipada

open Turing
open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.OLeitorDoNomeProprio TGLExt.ONomeProprioEAPlacaAjustada
open TGLExt.Kimi.AAlvoTipadoDoNomeUnico
open TGLExt.Kimi.AParidadeDoNomeUnico
open TGLExt.Kimi.APlacaDoAlvoTipado

/-- O alvo computacional na raiz: uma TM2 polinomial reconhece `SAT` na classe tipada prometida. -/
def AlvoDaRaizTipada : Prop :=
  ∃ R : FormulaTipada → Bool,
    Nonempty (TM2ComputableInPolyTime
      (fun φ => codificaSoFormula (aFormulaNaFita φ.2)) (fun b : Bool => [b]) R) ∧
    ∀ φ, NoMaximoUmNomeTipado φ → (R φ = true ↔ SAT φ.2)

/-- A restrição do alvo tipado ao prefixo vazio fornece um reconhecedor polinomial da raiz. -/
theorem alvo_da_raiz_tipada_do_alvo_tipado (h : AlvoTipadoDoNomeUnico) : AlvoDaRaizTipada := by
  rcases h with ⟨d, ⟨D⟩, hd⟩
  refine ⟨fun φ => Rtipado d φ.1 φ.2, ⟨?_⟩, ?_⟩
  · exact
      { tm := D.tm
        inputAlphabet := D.inputAlphabet
        outputAlphabet := D.outputAlphabet
        time := D.time
        outputsFun := fun φ => (maquinaRtipado d D φ.1).outputsFun φ.2 }
  · intro φ hφ
    exact Rtipado_correto d hd φ.1 φ.2 hφ

/-- Uma TM2 polinomial da paridade na raiz fornece o alvo pela correção com prefixo vazio. -/
theorem alvo_da_raiz_tipada_de_tm2_da_paridade
    (h : Nonempty (TM2ComputableInPolyTime
      (fun φ : FormulaTipada => codificaSoFormula (aFormulaNaFita φ.2)) (fun b : Bool => [b])
      (fun φ : FormulaTipada => reconhecedorDaParidade φ.1 φ.2))) : AlvoDaRaizTipada := by
  refine ⟨fun φ : FormulaTipada => reconhecedorDaParidade φ.1 φ.2, h, ?_⟩
  intro φ hφ
  exact reconhecedor_da_paridade_correto φ.2 hφ

/-- O reconhecedor existencial escolhido de uma prova do alvo da raiz. -/
noncomputable def reconhecedorDaRaiz (h : AlvoDaRaizTipada) : FormulaTipada → Bool := by
  unfold AlvoDaRaizTipada at h
  exact Classical.choose h

/-- A correção do reconhecedor existencial escolhido. -/
theorem reconhecedorDaRaiz_correto (h : AlvoDaRaizTipada) :
    ∀ φ, NoMaximoUmNomeTipado φ → (reconhecedorDaRaiz h φ = true ↔ SAT φ.2) := by
  unfold AlvoDaRaizTipada at h
  exact (Classical.choose_spec h).2

/-- O reconhecedor da raiz se aplica diretamente ao reconhecimento do posto até um. -/
theorem placa_do_alvo_da_raiz_tipada {n : ℕ} (h : AlvoDaRaizTipada)
    (Φ : Finset (CNF n)) (t : ℕ) (ht : Φ.card * 13 ^ t < 16 ^ t) :
    ∃ placa : (k : ℕ) → Fin t → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i,
        custoCNF φ
          (fun l => reconhecedorDaRaiz h
            ⟨n + k * (n + 1),
              [⟨letraDaFormula k l, true⟩] :: comTabela φ (placa k i)⟩) = 0) := by
  apply reconhecer_o_posto_ate_um_basta
    (fun m ψ => reconhecedorDaRaiz h ⟨m, ψ⟩) _ Φ t ht
  intro m ψ hψ
  exact reconhecedorDaRaiz_correto h ⟨m, ψ⟩ hψ

#print axioms alvo_da_raiz_tipada_do_alvo_tipado
#print axioms alvo_da_raiz_tipada_de_tm2_da_paridade
#print axioms placa_do_alvo_da_raiz_tipada

end TGLExt.Kimi.AReconhecedorDaRaizTipada
