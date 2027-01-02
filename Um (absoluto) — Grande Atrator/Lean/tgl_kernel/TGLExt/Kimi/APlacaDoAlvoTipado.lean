import TGLExt.Kimi.AAlvoTipadoDoNomeUnico
import TGLExt.OLeitorDoNomeProprio

set_option autoImplicit false

/-!
# A placa obtida do alvo tipado

Um decisor fornecido pelo alvo tipado se restringe ao prefixo vazio e reconhece o posto até um em
cada dimensão.  A máquina da restrição reutiliza literalmente a máquina original.  O teorema da placa
é a aplicação funcional de `reconhecer_o_posto_ate_um_basta`; não afirma computabilidade da placa nem
qualquer fronteira.
-/

namespace TGLExt.Kimi.APlacaDoAlvoTipado

open Turing
open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.OLeitorDoNomeProprio TGLExt.ONomeProprioEAPlacaAjustada
open TGLExt.Kimi.AAlvoTipadoDoNomeUnico
open TGLExt.Kimi.AParidadeDasExtensoes

/-- O reconhecedor de uma CNF tipada obtido pela consulta com prefixo vazio. -/
def Rtipado (d : FormulaTipada × List Bool → Bool) (m : ℕ) (ψ : CNF m) : Bool :=
  d (⟨m, ψ⟩, [])

/-- A máquina do alvo, especializada à dimensão `m` e ao prefixo vazio. -/
def maquinaRtipado (d : FormulaTipada × List Bool → Bool)
    (D : TM2ComputableInPolyTime codificaEntradaTipada (fun b : Bool => [b]) d) (m : ℕ) :
    TM2ComputableInPolyTime (codificaSoFormula ∘ fun ψ : CNF m => aFormulaNaFita ψ)
      (fun b : Bool => [b]) (Rtipado d m) where
  tm := D.tm
  inputAlphabet := D.inputAlphabet
  outputAlphabet := D.outputAlphabet
  time := D.time
  outputsFun ψ := D.outputsFun (⟨m, ψ⟩, [])

/-- No posto até um, a consulta com prefixo vazio reconhece exatamente `SAT`. -/
theorem Rtipado_correto (d : FormulaTipada × List Bool → Bool)
    (hd : ∀ φ u, NoMaximoUmNomeTipado φ →
      (SAT (φ.2 ++ prefixoCNF u) ↔ d (φ, u) = true))
    (m : ℕ) (ψ : CNF m) (hψ : nomes ψ ≤ 1) :
    Rtipado d m ψ = true ↔ SAT ψ := by
  have hp : prefixoCNF (n := m) ([] : List Bool) = [] := by
    unfold prefixoCNF
    rw [List.filterMap_eq_nil_iff]
    intro i _
    simp
  simpa only [Rtipado, hp, List.append_nil] using (hd ⟨m, ψ⟩ [] hψ).symm

/-- O decisor tipado escolhido de uma prova do alvo. -/
noncomputable def decisorDoAlvo (h : AlvoTipadoDoNomeUnico) : FormulaTipada × List Bool → Bool :=
  Classical.choose h

/-- A realização polinomial escolhida da prova do alvo. -/
noncomputable def realizacaoDoDecisorDoAlvo (h : AlvoTipadoDoNomeUnico) :
    TM2ComputableInPolyTime codificaEntradaTipada (fun b : Bool => [b]) (decisorDoAlvo h) :=
  Classical.choice (Classical.choose_spec h).1

/-- A correção do decisor escolhido da prova do alvo. -/
theorem decisorDoAlvo_correto (h : AlvoTipadoDoNomeUnico) :
    ∀ φ u, NoMaximoUmNomeTipado φ →
      (SAT (φ.2 ++ prefixoCNF u) ↔ decisorDoAlvo h (φ, u) = true) :=
  (Classical.choose_spec h).2

/-- O alvo tipado fornece a placa existencial do reconhecimento do posto até um. -/
theorem placa_do_alvo_tipado {n : ℕ} (h : AlvoTipadoDoNomeUnico)
    (Φ : Finset (CNF n)) (t : ℕ) (ht : Φ.card * 13 ^ t < 16 ^ t) :
    ∃ placa : (k : ℕ) → Fin t → Tabela n k,
      ∀ φ ∈ Φ, (SAT φ ↔ ∃ k ≤ n + 2, ∃ i,
        custoCNF φ
          (fun l => Rtipado (decisorDoAlvo h) _
            ([⟨letraDaFormula k l, true⟩] :: comTabela φ (placa k i))) = 0) := by
  exact reconhecer_o_posto_ate_um_basta (Rtipado (decisorDoAlvo h))
    (Rtipado_correto (decisorDoAlvo h) (decisorDoAlvo_correto h)) Φ t ht

#print axioms maquinaRtipado
#print axioms Rtipado_correto
#print axioms placa_do_alvo_tipado

end TGLExt.Kimi.APlacaDoAlvoTipado
