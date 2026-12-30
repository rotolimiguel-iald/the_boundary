import TGLExt.CaudaDaFormula
import TGLExt.ContadorProposto
import TGLExt.OAtalhoDoPomboNaoMoveAFronteira

set_option autoImplicit false

/-!
# O reconhecedor do pombo na fita

Uma máquina de Turing padrão (TM2), em tempo polinomial, recebe na fita só a fórmula,
`codificaSoFormula f`, e escreve `codificaSaida (aceitaNoLaco f)`, em que
`aceitaNoLaco f = true ↔ ∃ k, pomboCruo k = f`.

* `o_passo_do_pombo_tem_maquina`: existe a TM2 de tempo polinomial do passo,
  `codificaPomboSerial s ↦ codificaPomboSerial (passoPomboSerial s)`. É
  `TGLExt.OLacoDoPomboDadoOPasso.a_maquina_do_passo_dada_a_cauda` com a TM2 da cauda da fórmula de
  `TGLExt.CaudaDaFormula`.
* `o_reconhecedor_do_pombo_tem_maquina`: existe a TM2 de tempo polinomial
  `codificaSoFormula f ↦ codificaSaida (aceitaNoLaco f)`: o estado inicial, com o valor proposto
  de `k` de `TGLExt.ContadorProposto`, o laço do passo e a leitura do aceite.
* `o_reconhecedor_do_pombo_na_fita`: existe `aceita : FormulaCrua → Bool` com TM2 de tempo
  polinomial nessa entrada e nessa saída, tal que `aceita f = true ↔ ∃ k, pomboCruo k = f` e
  `aceita f = true → decideSAT f = false`.
* `o_reconhecedor_do_pombo_nao_move_a_fronteira`:
  `AFronteiraForaDe (fun f => aceitaNoLaco f = true) ↔ AFronteira`. Uma TM2 de tempo polinomial
  que escreva `decideSAT f` em toda fórmula que o reconhecedor não aceita existe se e só se
  `AFronteira`.

## Parede

O reconhecimento é por igualdade literal com `pomboCruo k`: uma fórmula do pombo com as variáveis
renomeadas ou as cláusulas em outra ordem não é aceita, e `aceita f = false` não diz que `f` é
satisfatível. É o reconhecimento de uma família de fórmulas, não um decisor de SAT; não é termo de
`AFronteira`, que segue [OPEN], e não a move (`o_reconhecedor_do_pombo_nao_move_a_fronteira`).
-/

namespace TGLExt.OReconhecedorDoPomboNaFita

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.OLacoDoPomboDadoOPasso
open TGLExt.OAtalhoDoPomboNaoMoveAFronteira

/-- Existe a TM2 de tempo polinomial do passo, com `codificaPomboSerial` na entrada e na saída. -/
theorem o_passo_do_pombo_tem_maquina : Nonempty MaquinaDoPasso :=
  a_maquina_do_passo_dada_a_cauda TGLExt.CaudaDaFormula.caudaDaFormula_computaEmTempoPolinomial

/-- Existe a TM2 de tempo polinomial que leva `codificaSoFormula f` a
`codificaSaida (aceitaNoLaco f)`. -/
theorem o_reconhecedor_do_pombo_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) :=
  o_reconhecedor_do_pombo_dadas_a_cauda_e_o_valor_proposto
    TGLExt.CaudaDaFormula.caudaDaFormula_computaEmTempoPolinomial
    TGLExt.ContadorProposto.contadorProposto_computaEmTempoPolinomial

/-- O reconhecedor do pombo na fita: uma função `aceita` com TM2 de tempo polinomial, entrada
`codificaSoFormula f` e saída `codificaSaida (aceita f)`, que vale `true` exatamente nas fórmulas
`pomboCruo k`; nelas `decideSAT` é `false`. -/
theorem o_reconhecedor_do_pombo_na_fita :
    ∃ aceita : FormulaCrua → Bool,
      Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceita) ∧
        (∀ f, aceita f = true ↔ ∃ k, pomboCruo k = f) ∧
        (∀ f, aceita f = true → decideSAT f = false) :=
  ⟨aceitaNoLaco, o_reconhecedor_do_pombo_tem_maquina, aceitaNoLaco_eq_true_iff,
    fun _ h => decideSAT_de_aceitaNoLaco h⟩

/-- O reconhecedor na fita não move a fronteira: uma TM2 de tempo polinomial que escreva
`decideSAT f` em toda fórmula `f` com `aceitaNoLaco f ≠ true` existe se e só se `AFronteira`. -/
theorem o_reconhecedor_do_pombo_nao_move_a_fronteira :
    AFronteiraForaDe (fun f => aceitaNoLaco f = true) ↔ AFronteira :=
  nenhum_reconhecedor_das_variantes_do_pombo_move_a_fronteira _ (fun f hf => by
    obtain ⟨k, rfl⟩ := (aceitaNoLaco_eq_true_iff f).mp hf
    exact pomboCruo_variante k)

end TGLExt.OReconhecedorDoPomboNaFita
