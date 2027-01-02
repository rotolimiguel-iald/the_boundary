import TGLExt.Kimi.AParidadeDasExtensoes
import TGLExt.Kimi.AClasseDoNomeUnicoNaFita

set_option autoImplicit false

/-!
# O alvo tipado do Nome único

A dimensão da CNF faz parte da entrada.  A correção da paridade vale sob a promessa de no máximo um
Nome, e o exemplo em zero letras mostra que essa promessa tipada não é vazia.  A realização polinomial
por TM2 permanece uma hipótese: nenhum habitante do alvo computacional é introduzido.
-/

namespace TGLExt.Kimi.AAlvoTipadoDoNomeUnico

open Turing
open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.Kimi.AParidadeDoNomeUnico
open TGLExt.Kimi.AParidadeDasExtensoes

/-- Uma fórmula tipada carrega explicitamente sua dimensão. -/
abbrev FormulaTipada := Σ n : ℕ, CNF n

/-- A codificação tipada usa a fórmula crua correspondente, sem perder a dimensão no tipo. -/
def codificaEntradaTipada (q : FormulaTipada × List Bool) : List Simbolo :=
  codificaEntrada (aFormulaNaFita q.1.2, q.2)

/-- A promessa tipada de no máximo um Nome. -/
def NoMaximoUmNomeTipado (φ : FormulaTipada) : Prop := nomes φ.2 ≤ 1

/-- A paridade da fórmula tipada com as cláusulas do prefixo. -/
def dParidadeTipada (q : FormulaTipada × List Bool) : Bool :=
  reconhecedorDaParidade q.1.1 (q.1.2 ++ prefixoCNF q.2)

/-- Sob a promessa, a paridade tipada decide a satisfazibilidade com o prefixo. -/
theorem paridade_tipada_das_extensoes (φ : FormulaTipada) (u : List Bool)
    (hφ : NoMaximoUmNomeTipado φ) :
    SAT (φ.2 ++ prefixoCNF u) ↔ dParidadeTipada (φ, u) = true := by
  unfold dParidadeTipada
  exact (sat_com_prefixoCNF φ.2 u).trans (paridade_das_extensoes φ.2 u hφ).symm

/-- O alvo computacional tipado: alguma função polinomial é correta na classe prometida. -/
def AlvoTipadoDoNomeUnico : Prop :=
  ∃ d : FormulaTipada × List Bool → Bool,
    Nonempty (TM2ComputableInPolyTime codificaEntradaTipada (fun b : Bool => [b]) d) ∧
    ∀ φ u, NoMaximoUmNomeTipado φ →
      (SAT (φ.2 ++ prefixoCNF u) ↔ d (φ, u) = true)

/-- A fórmula vazia em zero letras, com sua dimensão explícita. -/
abbrev formulaVaziaZeroTipada : FormulaTipada := ⟨0, []⟩

/-- Exemplo concreto não vacuo da promessa e da decisão positiva pela paridade. -/
theorem exemplo_nao_vacuo_do_nome_unico_tipado :
    NoMaximoUmNomeTipado formulaVaziaZeroTipada ∧
      SAT (formulaVaziaZeroTipada.2 ++ prefixoCNF (n := 0) []) ∧
      dParidadeTipada (formulaVaziaZeroTipada, []) = true := by
  have hprom : NoMaximoUmNomeTipado formulaVaziaZeroTipada := by
    change nomes ([] : CNF 0) ≤ 1
    exact exemplo_formula_vazia.1.le
  have hsat : SAT (formulaVaziaZeroTipada.2 ++ prefixoCNF (n := 0) []) := by
    change SAT (([] : CNF 0) ++ prefixoCNF (n := 0) [])
    simpa [prefixoCNF] using exemplo_formula_vazia.2.2
  exact ⟨hprom, hsat, (paridade_tipada_das_extensoes formulaVaziaZeroTipada [] hprom).mp hsat⟩

/-- Uma realização polinomial da função canônica fornece o alvo, sem supor que ela exista. -/
theorem alvo_tipado_de_tm2_da_paridade
    (h : Nonempty (TM2ComputableInPolyTime codificaEntradaTipada (fun b : Bool => [b])
      dParidadeTipada)) : AlvoTipadoDoNomeUnico := by
  exact ⟨dParidadeTipada, h, fun φ u hφ => paridade_tipada_das_extensoes φ u hφ⟩

#print axioms paridade_tipada_das_extensoes
#print axioms exemplo_nao_vacuo_do_nome_unico_tipado
#print axioms alvo_tipado_de_tm2_da_paridade

end TGLExt.Kimi.AAlvoTipadoDoNomeUnico
