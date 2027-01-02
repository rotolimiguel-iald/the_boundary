import TGLExt.Kimi.ASemanticaDaPlacaUniforme

set_option autoImplicit false

/-!
# A decisão por placa uniforme

A decisão funcional percorre as alturas `0, ..., nomesDaFita f + 2` e as quatro tabelas de cada
altura. Sua correção é a forma Booleana da semântica da placa uniforme. Uma realização polinomial é
mantida como hipótese explícita: somente sob essa hipótese a troca da função de saída fornece
`AFronteira`.
-/

namespace TGLExt.Kimi.ADecisaoPorPlacaUniforme

open Turing
open TGLExt TGLExt.TraducaoTuring
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.ADerivadaNoZeroELocal
open TGLExt.Kimi.APlacaUniformeNaFita
open TGLExt.Kimi.AReconhecedorDaRaizTipada
open TGLExt.Kimi.ASemanticaDaPlacaUniforme

/-- A disjunção das verificações de todas as consultas da placa até a altura `n + 2`. -/
noncomputable def decidePorPlaca (U : PlacaUniformeNaFita) (H : AlvoDaRaizTipada) (f : FormulaCrua) : Bool :=
  (List.range (nomesDaFita f + 3)).any fun k =>
    (List.finRange 4).any fun i =>
      verificaNaFita f (aAtribuicaoNaFita (fun l => reconhecedorDaRaiz H
        ⟨nomesDaFita f + k * (nomesDaFita f + 1),
          [⟨TGLExt.OLeitorDoNomeProprio.letraDaFormula k l, true⟩] ::
            TGLExt.OLeitorDoNomeProprio.comTabela (paraCNF f) (U.P f k i)⟩))

/-- A varredura Booleana responde `true` exatamente nas fórmulas cruas satisfazíveis. -/
theorem decidePorPlaca_eq_true (U : PlacaUniformeNaFita) (H : AlvoDaRaizTipada)
    (f : FormulaCrua) : decidePorPlaca U H f = true ↔ satisfazivel f := by
  rw [semantica_da_placa_uniforme U H f]
  simp only [decidePorPlaca, List.any_eq_true, List.mem_range, List.mem_finRange,
    true_and, Nat.lt_succ_iff]

/-- A decisão pela placa coincide Booleanamente com o decisor clássico da satisfazibilidade. -/
theorem decidePorPlaca_eq_decideSAT (U : PlacaUniformeNaFita) (H : AlvoDaRaizTipada)
    (f : FormulaCrua) : decidePorPlaca U H f = decideSAT f := by
  classical
  apply Bool.eq_iff_iff.mpr
  rw [decidePorPlaca_eq_true]
  change satisfazivel f ↔ decide (satisfazivel f) = true
  exact decide_eq_true_iff.symm

/-- A realização polinomial da decisão por placa permanece uma hipótese, não um habitante construído. -/
def MaquinaDaDecisaoPorPlaca (U : PlacaUniformeNaFita) (H : AlvoDaRaizTipada) : Prop :=
  Nonempty (TM2ComputableInPolyTime codificaSoFormula codificaSaida (decidePorPlaca U H))

/-- Se a decisão por placa tiver uma TM2 polinomial, a troca de saída fornece `AFronteira`. -/
theorem a_fronteira_da_decisao_por_placa (U : PlacaUniformeNaFita) (H : AlvoDaRaizTipada)
    (hM : MaquinaDaDecisaoPorPlaca U H) : AFronteira := by
  obtain ⟨M⟩ := hM
  refine ⟨TGLExt.AOrdemFielNaFita.trocaSaida M (fun f => ?_)⟩
  rw [decidePorPlaca_eq_decideSAT]

#print axioms decidePorPlaca_eq_true
#print axioms decidePorPlaca_eq_decideSAT
#print axioms a_fronteira_da_decisao_por_placa

end TGLExt.Kimi.ADecisaoPorPlacaUniforme
