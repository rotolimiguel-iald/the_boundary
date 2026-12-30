import TGLExt.PomboBinarioNaFita
import TGLExt.ARealimentacaoDaRodada

set_option autoImplicit false

/-!
# O laço do pombo, dado o passo; o passo, dada a cauda da fórmula

`passoPomboSerial : EstadoPomboSerial → EstadoPomboSerial` e `codificaPomboSerial` são os de
`TGLExt.PomboBinarioNaFita`.

## O que se prova sem máquina

* O passo ou deixa o estado igual a menos do status, que fica `pronto`, ou consome a cabeça da
  fórmula, desconta o custo da célula e avança os contadores (`passo_formas`).
* `passoPomboSerial s = aplicaVeredito (vereditoPombo s) s (avancoPombo s)` (`passo_eq_aplica`):
  `vereditoPombo` decide entre ficar, ficar `pronto` com uma resposta e avançar; `avancoPombo` é o
  avanço definido em todo estado, com subtração truncada e `List.tail`.
* O veredito é uma tabela de seis sinais (`tabelaDoVeredito`, `vereditoPombo_eq_tabela_do_sinal`):
  o status `andando`, `2^k ≤ q - 1`, a fórmula vazia, `global < 1 + 2k`, `2^k ≤ global` e um sinal
  de igualdade da cabeça da fórmula com a cláusula esperada. A tabela só lê o sinal da igualdade no
  estado `andando`, com `2^k ≤ global` e a fórmula com cabeça; fora desses estados o valor do sinal
  é livre (`SinalDeIgualdadeServe`). Serve o bit da comparação `bitComparacaoPombo s`, que é a
  igualdade lida da preparação opcional `preparaComparacaoPombo s`, com `false` na ausência
  (`o_bit_da_comparacao_serve`).
* Todo estado fica `pronto` em no máximo `|resto| + 1` passos (`pronto_em_resto_mais_um`) e em
  `|codificaPomboSerial s| + 1` passos (`pronto_no_combustivel_da_fita`).
* A resposta booleana de qualquer iterado é a do estado de partida (`resposta_do_iterado`), e um
  aceite a partir do estado inicial dá `pomboCruo k = f` e `decideSAT f = false`
  (`o_aceite_certifica_o_pombo`).
* Com a folga `2^k + |resto|·(1 + 2k) ≤ global` (`Folga`), todo iterado tem a leitura do estado de
  partida (`leitura_do_iterado_com_folga`). Na fórmula canônica,
  `2^k + |pomboCruo k|·(1 + 2k) ≤ 3·|codificaSoFormula (pomboCruo k)|`
  (`custo_canonico_le_tres_fitas`); logo todo orçamento inicial
  `g ≥ 3·|codificaSoFormula (pomboCruo k)|` dá a folga e termina no aceite
  (`o_pombo_canonico_e_aceito`). O orçamento uniforme cumpre essa cota
  (`tres_fitas_le_orcamento_uniforme`).
* `|codificaPomboSerial (passoPomboSerial s)| ≤ |codificaPomboSerial s| + 1`
  (`codificaPomboSerial_passo_le`).
* Com o estado inicial `estadoInicialDaFormula f` (orçamento `3·|codificaSoFormula f|`, `k` igual
  à metade do comprimento da primeira cláusula, `q = 1`, `p = i = 0`) e
  `|codificaPomboSerial (estadoInicialDaFormula f)| + 1` passos,
  `aceitaNoLaco f = true ↔ ∃ k, pomboCruo k = f` (`aceitaNoLaco_eq_true_iff`), e o aceite dá
  `decideSAT f = false` (`decideSAT_de_aceitaNoLaco`).

## O que se prova com máquina

As máquinas são TM2 de tempo polinomial (`Turing.TM2ComputableInPolyTime`), por composição das
máquinas de `TGLExt.PomboBinarioNaFita` com os laços `boundedLoop_computableInPolyTime` e
`nestedLoop_computableInPolyTime`, a concatenação de mesma entrada
`fixedPairSameInputConcat_computableInPolyTime` e a composição `comp_scratch`.

* Dada `M : MaquinaDoPasso`, uma TM2 de tempo polinomial que computa `passoPomboSerial` com
  `codificaPomboSerial` na entrada e na saída: o controlador com `n` marcas para com
  `codificaPomboSerial (passoPomboSerial^[n + 1] s)` (`laco_do_pombo_run`, `relogio_do_pombo_le`).
* Os seis sinais do veredito têm máquina com entrada `codificaPomboSerial s`: o status
  (`o_sinal_do_status_tem_maquina`), o fim dos pombos `2^k ≤ q - 1`
  (`o_sinal_do_fim_dos_pombos_tem_maquina`), a fórmula vazia
  (`o_sinal_da_formula_vazia_tem_maquina`), a falta de orçamento `global < 1 + 2k`
  (`o_sinal_da_falta_de_orcamento_tem_maquina`), a disponibilidade `2^k ≤ global`
  (`disponibilidadePombo_eq_sinal`) e o bit da comparação (`o_sinal_da_comparacao_tem_maquina`).
  O fim dos pombos e a falta de orçamento saem da TM2 do desconto
  `descontaGlobalPombo_computaEmTempoPolinomial`, aplicada a um estado auxiliar escrito na fita:
  `q - 1` é o desconto do estado com `global := q` e `k := 0` (`fita_de_estadoDoFim`), e
  `global < 1 + 2k` é o desconto vazio do estado com uma marca a mais no orçamento
  (`sinal_da_falta_de_orcamento`).
* A escolha por um sinal (`a_escolha_tem_maquina`): dadas a TM2 do sinal de `b` e as TM2 de duas
  palavras `X` e `Y`, com a mesma entrada, existe a TM2 de `if b then X else Y`. Sai do laço
  aninhado: com a chave `none` na frente da palavra posta em `some`, o par (`none`, `some x`)
  escreve `x` e os outros pares não escrevem (`mascara_saida`, `a_mascara_tem_maquina`); a negação
  de um sinal tem máquina (`a_negacao_tem_maquina`).
* O orçamento descontado (`o_orcamento_descontado_tem_maquina`) e os três contadores seguintes
  (`os_contadores_seguintes_tem_maquina`: os sinais `i + 1 < 2^k` e `p + 1 < q`, três palavras e
  duas escolhas, `contadoresSeguintes_eq`) têm máquina.
* A fita do passo é a escolha, pelos seis sinais, entre a fita do estado, o corpo do estado com um
  status `pronto` e a fita do avanço (`fitaDoPasso`, `fitaDoPasso_eq`). Dada a TM2 da cauda da
  fórmula, `codificaPomboSerial s ↦ codificaSoFormula s.resto.tail`, existe `MaquinaDoPasso`
  (`a_maquina_do_passo_dada_a_cauda`).
* A leitura do aceite tem máquina, `codificaPomboSerial s ↦ codificaSaida (statusAceita s.status)`
  (`a_leitura_do_aceite_tem_maquina`). Dadas `M : MaquinaDoPasso` e a TM2 do estado inicial
  `codificaSoFormula f ↦ codificaPomboSerial (estadoInicialDaFormula f)`, existe a TM2
  `codificaSoFormula f ↦ codificaSaida (aceitaNoLaco f)`
  (`o_reconhecedor_do_pombo_dadas_duas_maquinas`). A fita do estado inicial são cinco palavras
  (`fita_do_estado_inicial`); dada a TM2 do valor proposto de `k`, existe a do estado inicial
  (`a_maquina_do_estado_inicial_dada_uma_maquina`). Logo, dadas as TM2 da cauda da fórmula e do
  valor proposto de `k`, existe a TM2 do reconhecedor
  (`o_reconhecedor_do_pombo_dadas_a_cauda_e_o_valor_proposto`).

## Parede

Este módulo não constrói as TM2 da cauda da fórmula e do valor proposto de `k`: são varreduras com
posição (o corte depois do primeiro `fimC`; a contagem aos pares até o primeiro `fimC`), que os
laços sem posição usados aqui não fazem. Elas estão em `TGLExt.CaudaDaFormula` e
`TGLExt.ContadorProposto`, e o enunciado sem hipótese em `TGLExt.OReconhecedorDoPomboNaFita`. O
reconhecimento é por igualdade literal com `pomboCruo k`: uma fórmula com as variáveis renomeadas ou
as cláusulas em outra ordem não é aceita. Não é termo de `AFronteira`, que segue aberta.
-/

namespace TGLExt.OLacoDoPomboDadoOPasso

open Turing
open TGLExt.PonteCookLevin TGLExt.APonteAoTM2 TGLExt.AFronteiraNaLinguaClassica
open TGLExt.PomboBinarioNaFita TGLExt.ARealimentacaoDaRodada
open CLRS.Chapter34.Turing.PolyBuilder

section Passo

/-- As duas formas do passo: só o status muda e fica `pronto`, ou a cabeça da fórmula é consumida,
o custo da célula é descontado e os contadores avançam. -/
theorem passo_formas (s : EstadoPomboSerial) :
    (∃ r, passoPomboSerial s = { s with status := .pronto r }) ∨
      (∃ C rest, s.resto = C :: rest ∧ custoCelulaPomboGlobal s.k ≤ s.global ∧
        passoPomboSerial s =
          { global := s.global - custoCelulaPomboGlobal s.k
            k := s.k
            q := (proximoEstadoPomboNumerico s.k s.q s.p s.i).1
            p := (proximoEstadoPomboNumerico s.k s.q s.p s.i).2.1
            i := (proximoEstadoPomboNumerico s.k s.q s.p s.i).2.2
            resto := rest
            status := .andando }) := by
  cases hs : s.status with
  | pronto r =>
      left
      refine ⟨r, ?_⟩
      rw [passoPomboSerial_pronto s r hs]
      cases s
      dsimp only at hs
      subst hs
      rfl
  | andando =>
      by_cases hq : 2 ^ s.k + 1 ≤ s.q
      · left
        exact ⟨some (decide (s.resto = [])), by simp [passoPomboSerial, hs, hq]⟩
      · cases hr : s.resto with
        | nil =>
            left
            exact ⟨some false, by simp [passoPomboSerial, hs, hq, hr]⟩
        | cons C rest =>
            by_cases hg : s.global < custoCelulaPomboGlobal s.k
            · left
              exact ⟨none, by simp [passoPomboSerial, hs, hq, hr, hg]⟩
            · cases hc : casaNumericaLimitada s.k s.global s.i with
              | none =>
                  left
                  exact ⟨none, by simp [passoPomboSerial, hs, hq, hr, hg, hc]⟩
              | some casa =>
                  by_cases hC : C = clausulaCrua s.k s.p s.q casa
                  · right
                    exact ⟨C, rest, rfl, Nat.le_of_not_lt hg,
                      by simp [passoPomboSerial, hs, hq, hr, hg, hc, hC]⟩
                  · left
                    exact ⟨some false, by simp [passoPomboSerial, hs, hq, hr, hg, hc, hC]⟩

/-- A leitura de um estado `pronto` é a resposta que ele carrega. -/
theorem leitura_de_pronto (s : EstadoPomboSerial) (r : Option Bool)
    (h : s.status = .pronto r) : semanticaPomboSerial s = r := by
  simp [semanticaPomboSerial, h]

/-- Um estado `pronto` não muda mais. -/
theorem iterado_de_pronto (s : EstadoPomboSerial) (r : Option Bool)
    (h : s.status = .pronto r) (n : ℕ) : passoPomboSerial^[n] s = s :=
  Function.iterate_fixed (passoPomboSerial_pronto s r h) n

/-- O passo ou termina em `pronto` ou consome uma cláusula. -/
theorem passo_pronto_ou_consome (s : EstadoPomboSerial) :
    (∃ r, (passoPomboSerial s).status = .pronto r) ∨
      (passoPomboSerial s).resto.length + 1 = s.resto.length := by
  rcases passo_formas s with ⟨r, h⟩ | ⟨C, rest, hr, -, h⟩
  · left
    exact ⟨r, by simp [h]⟩
  · right
    simp [h, hr]

/-- Todo estado fica `pronto` em no máximo `|resto| + 1` passos. -/
theorem pronto_em_resto_mais_um : ∀ (n : ℕ) (s : EstadoPomboSerial), s.resto.length ≤ n →
    ∃ r, (passoPomboSerial^[n + 1] s).status = .pronto r := by
  intro n
  induction n with
  | zero =>
      intro s hn
      rcases passo_pronto_ou_consome s with h | h
      · simpa using h
      · omega
  | succ n ih =>
      intro s hn
      rw [Function.iterate_succ_apply]
      rcases passo_pronto_ou_consome s with ⟨r, hr⟩ | h
      · exact ⟨r, by rw [iterado_de_pronto _ r hr]; exact hr⟩
      · exact ih (passoPomboSerial s) (by omega)

/-- A resposta booleana de um iterado é a do estado de partida. -/
theorem resposta_do_iterado (n : ℕ) : ∀ (s : EstadoPomboSerial) (b : Bool),
    semanticaPomboSerial (passoPomboSerial^[n] s) = some b →
      semanticaPomboSerial s = some b := by
  induction n with
  | zero =>
      intro s b h
      simpa using h
  | succ n ih =>
      intro s b h
      rw [Function.iterate_succ_apply] at h
      exact passoPomboSerial_sound (ih (passoPomboSerial s) b h)

/-- Um aceite a partir do estado inicial dá a fórmula canônica, que não tem atribuição. -/
theorem o_aceite_certifica_o_pombo {global k n : ℕ} {f : FormulaCrua}
    (h : (passoPomboSerial^[n] (estadoPomboSerialInicial global k f)).status =
      .pronto (some true)) :
    pomboCruo k = f ∧ decideSAT f = false := by
  have hf : pomboCruo k = f :=
    estadoPomboSerialInicial_sound
      (resposta_do_iterado n _ true (leitura_de_pronto _ _ h))
  exact ⟨hf, by rw [← hf]; exact decideSAT_pomboCruo k⟩

end Passo

section Veredito

/-- O veredito do passo: o estado fica como está, fica `pronto` com a resposta `r`, ou avança. -/
inductive VereditoPombo : Type
  | fica
  | pronto (r : Option Bool)
  | avanca

/-- O veredito de um estado: os testes de `passoPomboSerial`, com a saturação da casa escrita como
`¬ 2 ^ s.k ≤ s.global`. -/
def vereditoPombo (s : EstadoPomboSerial) : VereditoPombo :=
  match s.status with
  | .pronto _ => .fica
  | .andando =>
      if 2 ^ s.k + 1 ≤ s.q then
        .pronto (some (decide (s.resto = [])))
      else
        match s.resto with
        | [] => .pronto (some false)
        | C :: _ =>
            if s.global < custoCelulaPomboGlobal s.k then
              .pronto none
            else if 2 ^ s.k ≤ s.global then
              if C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i) then .avanca
              else .pronto (some false)
            else
              .pronto none

/-- O avanço, definido em todo estado: desconta o custo da célula (subtração truncada), avança os
contadores e retira a cabeça da fórmula (`List.tail`). -/
def avancoPombo (s : EstadoPomboSerial) : EstadoPomboSerial :=
  { global := s.global - custoCelulaPomboGlobal s.k
    k := s.k
    q := (proximoEstadoPomboNumerico s.k s.q s.p s.i).1
    p := (proximoEstadoPomboNumerico s.k s.q s.p s.i).2.1
    i := (proximoEstadoPomboNumerico s.k s.q s.p s.i).2.2
    resto := s.resto.tail
    status := .andando }

/-- A aplicação do veredito ao estado `s` e ao seu avanço `a`. -/
def aplicaVeredito : VereditoPombo → EstadoPomboSerial → EstadoPomboSerial → EstadoPomboSerial
  | .fica, s, _ => s
  | .pronto r, s, _ => { s with status := .pronto r }
  | .avanca, _, a => a

/-- Sem `2 ^ k ≤ B`, a casa limitada satura. -/
theorem casaNumericaLimitada_none_de_estouro {k B i : ℕ} (h : ¬ 2 ^ k ≤ B) :
    casaNumericaLimitada k B i = none := by
  have hmin : min (2 ^ k) (B + 1) = B + 1 := by
    apply min_eq_right
    omega
  unfold casaNumericaLimitada
  rw [if_pos]
  rw [potenciaLimitada_eq_min]
  exact hmin

/-- O passo é o veredito aplicado ao estado e ao avanço. -/
theorem passo_eq_aplica (s : EstadoPomboSerial) :
    passoPomboSerial s = aplicaVeredito (vereditoPombo s) s (avancoPombo s) := by
  cases hs : s.status with
  | pronto r =>
      rw [passoPomboSerial_pronto s r hs]
      simp [vereditoPombo, hs, aplicaVeredito]
  | andando =>
      by_cases hq : 2 ^ s.k + 1 ≤ s.q
      · simp [passoPomboSerial, vereditoPombo, aplicaVeredito, hs, hq]
      · cases hr : s.resto with
        | nil => simp [passoPomboSerial, vereditoPombo, aplicaVeredito, hs, hq, hr]
        | cons C rest =>
            by_cases hg : s.global < custoCelulaPomboGlobal s.k
            · simp [passoPomboSerial, vereditoPombo, aplicaVeredito, hs, hq, hr, hg]
            · by_cases hpow : 2 ^ s.k ≤ s.global
              · have hc : casaNumericaLimitada s.k s.global s.i = some (casaNumerica s.k s.i) :=
                  casaNumericaLimitada_some hpow
                by_cases hC : C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)
                · simp [passoPomboSerial, vereditoPombo, aplicaVeredito, avancoPombo, hs, hq, hr,
                    hg, hpow, hc, hC]
                · simp [passoPomboSerial, vereditoPombo, aplicaVeredito, hs, hq, hr, hg, hpow,
                    hc, hC]
              · have hc : casaNumericaLimitada s.k s.global s.i = none :=
                  casaNumericaLimitada_none_de_estouro hpow
                simp [passoPomboSerial, vereditoPombo, aplicaVeredito, hs, hq, hr, hg, hpow, hc]

end Veredito

section Sinais

/-- O status `andando` como bit. -/
def statusAndando : StatusPomboSerial → Bool
  | .andando => true
  | .pronto _ => false

/-- A tabela do veredito em seis sinais: o status `andando`, o fim dos pombos, a fórmula vazia, a
falta de orçamento, a potência dentro do orçamento e a igualdade da cabeça com a cláusula
esperada. -/
def tabelaDoVeredito (andando fim vazia semOrcamento disponivel igual : Bool) : VereditoPombo :=
  if andando then
    if fim then .pronto (some vazia)
    else if vazia then .pronto (some false)
    else if semOrcamento then .pronto none
    else if disponivel then (if igual then .avanca else .pronto (some false))
    else .pronto none
  else .fica

/-- `2 ^ k + 1 ≤ q` é `2 ^ k ≤ q - 1`, com a subtração truncada. -/
theorem fim_dos_pombos_iff (k q : ℕ) : 2 ^ k + 1 ≤ q ↔ 2 ^ k ≤ q - 1 := by
  have h : 1 ≤ 2 ^ k := Nat.one_le_two_pow
  omega

/-- O veredito é a tabela dos seis sinais. O sinal da igualdade só é lido no estado `andando`, com
a potência dentro do orçamento e a fórmula com cabeça; fora disso o seu valor é livre. -/
theorem vereditoPombo_eq_tabela (s : EstadoPomboSerial) (igual : Bool)
    (h : s.status = .andando → 2 ^ s.k ≤ s.global → ∀ C rest, s.resto = C :: rest →
      (igual = true ↔ C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))) :
    vereditoPombo s =
      tabelaDoVeredito (statusAndando s.status) (decide (2 ^ s.k + 1 ≤ s.q))
        (decide (s.resto = [])) (decide (s.global < custoCelulaPomboGlobal s.k))
        (decide (2 ^ s.k ≤ s.global)) igual := by
  cases hs : s.status with
  | pronto r => simp [vereditoPombo, hs, tabelaDoVeredito, statusAndando]
  | andando =>
      by_cases hq : 2 ^ s.k + 1 ≤ s.q
      · simp [vereditoPombo, hs, tabelaDoVeredito, statusAndando, hq]
      · cases hr : s.resto with
        | nil => simp [vereditoPombo, hs, tabelaDoVeredito, statusAndando, hq, hr]
        | cons C rest =>
            by_cases hg : s.global < custoCelulaPomboGlobal s.k
            · simp [vereditoPombo, hs, tabelaDoVeredito, statusAndando, hq, hr, hg]
            · by_cases hpow : 2 ^ s.k ≤ s.global
              · have hi := h hs hpow C rest hr
                by_cases hC : C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)
                · have hig : igual = true := hi.mpr hC
                  simp [vereditoPombo, hs, tabelaDoVeredito, statusAndando, hq, hr, hg, hpow,
                    hC, hig]
                · have hig : igual = false := by
                    cases hb : igual with
                    | false => rfl
                    | true => exact absurd (hi.mp hb) hC
                  simp [vereditoPombo, hs, tabelaDoVeredito, statusAndando, hq, hr, hg, hpow,
                    hC, hig]
              · simp [vereditoPombo, hs, tabelaDoVeredito, statusAndando, hq, hr, hg, hpow]

/-- Um sinal de igualdade serve à tabela quando, no estado `andando`, com `2 ^ k ≤ global` e a
fórmula com cabeça `C`, vale `true` exatamente se `C` é a cláusula esperada. Nos outros estados o
valor é livre. -/
def SinalDeIgualdadeServe (igual : EstadoPomboSerial → Bool) : Prop :=
  ∀ s : EstadoPomboSerial, s.status = .andando → 2 ^ s.k ≤ s.global →
    ∀ C rest, s.resto = C :: rest →
      (igual s = true ↔ C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))

/-- O veredito pela tabela, com qualquer sinal de igualdade que serve. -/
theorem vereditoPombo_eq_tabela_do_sinal (igual : EstadoPomboSerial → Bool)
    (higual : SinalDeIgualdadeServe igual) (s : EstadoPomboSerial) :
    vereditoPombo s =
      tabelaDoVeredito (statusAndando s.status) (decide (2 ^ s.k ≤ s.q - 1))
        (decide (s.resto = [])) (decide (s.global < custoCelulaPomboGlobal s.k))
        (decide (2 ^ s.k ≤ s.global)) (igual s) := by
  have hfim : decide (2 ^ s.k ≤ s.q - 1) = decide (2 ^ s.k + 1 ≤ s.q) :=
    decide_eq_decide.mpr (fim_dos_pombos_iff s.k s.q).symm
  rw [hfim]
  exact vereditoPombo_eq_tabela s (igual s) (higual s)

/-- O bit da comparação `bitComparacaoPombo`, a igualdade lida da preparação opcional com `false`
na ausência, serve: onde a preparação é `none`, a tabela não lê o sinal. -/
theorem o_bit_da_comparacao_serve : SinalDeIgualdadeServe bitComparacaoPombo := by
  intro s hs hpow C rest hr
  rw [bitComparacaoPombo_andando s C rest hs hr hpow]
  exact decide_eq_true_iff

/-- O sinal de um bit: `um` ou `zero`. -/
def sinal (b : Bool) : Simbolo := if b then Simbolo.um else Simbolo.zero

/-- O sinal do status, lido do status codificado: inverte os dois símbolos e testa se o primeiro
é `um`. -/
theorem sinal_do_status (st : StatusPomboSerial) :
    primeiroSinal sinalPositivo Simbolo.zero (codificaStatusPombo st).reverse =
      [sinal (statusAndando st)] := by
  cases st with
  | andando => rfl
  | pronto r =>
      cases r with
      | none => rfl
      | some b => cases b <;> rfl

/-- O teste do símbolo `fimF`. -/
def ehFimF : Simbolo → Bool
  | .fimF => true
  | _ => false

/-- O sinal da fórmula vazia: o primeiro símbolo da fita da fórmula é `fimF` se e só se a fórmula
é vazia. -/
theorem sinal_da_formula_vazia (f : FormulaCrua) :
    primeiroSinal ehFimF Simbolo.zero (codificaSoFormula f) = [sinal (decide (f = []))] := by
  cases f with
  | nil => rfl
  | cons C rest =>
      cases C with
      | nil =>
          simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaClausula,
            codificaBits, primeiroSinal, ehFimF, sinal]
      | cons l C' =>
          obtain ⟨n, b⟩ := l
          cases b <;>
            simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaClausula,
              codificaLiteral, codificaBits, primeiroSinal, ehFimF, sinal]

/-- A disponibilidade da casa é o sinal de `2 ^ s.k ≤ s.global`. -/
theorem disponibilidadePombo_eq_sinal (s : EstadoPomboSerial) :
    disponibilidadePombo s = [sinal (decide (2 ^ s.k ≤ s.global))] := by
  by_cases h : 2 ^ s.k ≤ s.global <;> simp [disponibilidadePombo, sinal, h]

end Sinais

section Folga

/-- Folga do orçamento: a potência e o custo das cláusulas que restam cabem no orçamento. -/
def Folga (s : EstadoPomboSerial) : Prop :=
  2 ^ s.k + s.resto.length * custoCelulaPomboGlobal s.k ≤ s.global

/-- Com folga, a potência cabe no orçamento. -/
theorem potencia_le_de_folga {s : EstadoPomboSerial} (hF : Folga s) : 2 ^ s.k ≤ s.global := by
  unfold Folga at hF
  omega

/-- O passo preserva a folga. -/
theorem folga_passo (s : EstadoPomboSerial) (hF : Folga s) : Folga (passoPomboSerial s) := by
  rcases passo_formas s with ⟨r, h⟩ | ⟨C, rest, hr, hcusto, h⟩
  · rw [h]
    exact hF
  · rw [h]
    unfold Folga at hF ⊢
    rw [hr] at hF
    simp only [List.length_cons] at hF
    have e : (rest.length + 1) * custoCelulaPomboGlobal s.k =
        rest.length * custoCelulaPomboGlobal s.k + custoCelulaPomboGlobal s.k :=
      Nat.succ_mul _ _
    dsimp only
    omega

/-- Com folga, a leitura de todo iterado é a do estado de partida. -/
theorem leitura_do_iterado_com_folga (n : ℕ) : ∀ (s : EstadoPomboSerial), Folga s →
    semanticaPomboSerial (passoPomboSerial^[n] s) = semanticaPomboSerial s := by
  induction n with
  | zero =>
      intro s _
      rfl
  | succ n ih =>
      intro s hF
      rw [Function.iterate_succ_apply, ih (passoPomboSerial s) (folga_passo s hF)]
      exact passoPomboSerial_semantica_of_potencia_le s (potencia_le_de_folga hF)

/-- O orçamento numérico da fórmula canônica é o custo de todas as suas cláusulas. -/
theorem orcamentoPomboNumerico_eq (k : ℕ) :
    orcamentoPomboNumerico k = (pomboCruo k).length * custoCelulaPomboGlobal k := by
  unfold orcamentoPomboNumerico
  rw [somaIndicesPombo_eq_sum, pomboCruo_length]

/-- Na fórmula canônica, a potência e o custo de todas as cláusulas cabem em três fitas. -/
theorem custo_canonico_le_tres_fitas (k : ℕ) :
    2 ^ k + (pomboCruo k).length * custoCelulaPomboGlobal k ≤
      3 * (codificaSoFormula (pomboCruo k)).length := by
  have hl := pomboCruo_length_le_fita k
  have hflat := pomboCruo_flatten_le_fita k
  rw [pomboCruo_flatten_length k] at hflat
  have hS : 2 ^ k ≤ (List.range (2 ^ k + 1)).sum := by
    rw [List.range_succ]
    simp
  have hum : 1 ≤ 2 ^ k := Nat.one_le_two_pow
  have hpow : 2 ^ k ≤ (pomboCruo k).length := by
    rw [pomboCruo_length k]
    exact Nat.le_mul_of_pos_left _ (by omega)
  have hmul : (pomboCruo k).length * custoCelulaPomboGlobal k =
      (pomboCruo k).length + (pomboCruo k).length * (2 * k) := by
    unfold custoCelulaPomboGlobal
    ring
  omega

/-- Todo orçamento de pelo menos três fitas dá folga ao estado inicial da fórmula canônica. -/
theorem folga_inicial_canonica (k g : ℕ)
    (hg : 3 * (codificaSoFormula (pomboCruo k)).length ≤ g) :
    Folga (estadoPomboSerialInicial g k (pomboCruo k)) := by
  have h := custo_canonico_le_tres_fitas k
  show 2 ^ k + (pomboCruo k).length * custoCelulaPomboGlobal k ≤ g
  omega

/-- Com orçamento de pelo menos três fitas, a leitura do estado inicial canônico é o aceite. -/
theorem leitura_inicial_canonica (k g : ℕ)
    (hg : 3 * (codificaSoFormula (pomboCruo k)).length ≤ g) :
    semanticaPomboSerial (estadoPomboSerialInicial g k (pomboCruo k)) = some true := by
  have h := custo_canonico_le_tres_fitas k
  have horc : orcamentoPomboNumerico k ≤ g := by
    rw [orcamentoPomboNumerico_eq]
    exact le_trans (Nat.le_add_left _ _) (le_trans h hg)
  have hc := comparaPomboNumerico_monotono horc (comparaPomboNumerico_canonico k)
  simpa [estadoPomboSerialInicial, semanticaPomboSerial] using hc

/-- A fórmula canônica, com orçamento de pelo menos três fitas, termina no aceite. -/
theorem o_pombo_canonico_e_aceito (k g n : ℕ)
    (hg : 3 * (codificaSoFormula (pomboCruo k)).length ≤ g) (hn : (pomboCruo k).length ≤ n) :
    (passoPomboSerial^[n + 1] (estadoPomboSerialInicial g k (pomboCruo k))).status =
      .pronto (some true) := by
  obtain ⟨r, hr⟩ := pronto_em_resto_mais_um n (estadoPomboSerialInicial g k (pomboCruo k)) hn
  have hsem := leitura_do_iterado_com_folga (n + 1) _ (folga_inicial_canonica k g hg)
  rw [leitura_de_pronto _ r hr, leitura_inicial_canonica k g hg] at hsem
  rw [hr, hsem]

/-- O orçamento uniforme tem pelo menos três fitas. -/
theorem tres_fitas_le_orcamento_uniforme (f : FormulaCrua) :
    3 * (codificaSoFormula f).length ≤ orcamentoUniformePombo f := by
  have hsq : (codificaSoFormula f).length ≤ (codificaSoFormula f).length ^ 2 :=
    Nat.le_self_pow (by norm_num) _
  unfold orcamentoUniformePombo
  omega

end Folga

section Tamanho

/-- O número de cláusulas não passa do comprimento da fita da fórmula. -/
theorem comprimento_le_fita (f : FormulaCrua) : f.length ≤ (codificaSoFormula f).length := by
  have hfita := TGLExt.PonteCookLevin.o_comprimento_da_fita_da_formula f
  have henc : (codificaSoFormula f).length = (codificaFormula f).length + 1 := by
    simp [codificaSoFormula, codificaEntrada, codificaBits]
  omega

/-- A fita de uma fórmula com cabeça é a fita da cabeça seguida da fita da cauda. -/
theorem codificaSoFormula_cons_length (C : List (ℕ × Bool)) (rest : FormulaCrua) :
    (codificaSoFormula (C :: rest)).length =
      (codificaClausula C).length + (codificaSoFormula rest).length := by
  simp [codificaSoFormula, codificaEntrada, codificaFormula, codificaBits]

/-- O comprimento da fita do estado: os cinco contadores, a fórmula e o status. -/
theorem codificaPomboSerial_length (s : EstadoPomboSerial) :
    (codificaPomboSerial s).length =
      s.global + s.k + s.q + s.p + s.i + (codificaSoFormula s.resto).length + 7 := by
  simp [codificaPomboSerial, codificaContadorPombo]
  omega

/-- O avanço dos contadores soma no máximo um. -/
theorem proximo_soma_le (k q p i : ℕ) :
    (proximoEstadoPomboNumerico k q p i).1 + (proximoEstadoPomboNumerico k q p i).2.1 +
      (proximoEstadoPomboNumerico k q p i).2.2 ≤ q + p + i + 1 := by
  unfold proximoEstadoPomboNumerico
  split_ifs <;> dsimp only <;> omega

/-- O passo aumenta a fita do estado em no máximo um símbolo. -/
theorem codificaPomboSerial_passo_le (s : EstadoPomboSerial) :
    (codificaPomboSerial (passoPomboSerial s)).length ≤ (codificaPomboSerial s).length + 1 := by
  rcases passo_formas s with ⟨r, h⟩ | ⟨C, rest, hr, hcusto, h⟩
  · rw [h, codificaPomboSerial_length, codificaPomboSerial_length]
    dsimp only
    omega
  · have hprox := proximo_soma_le s.k s.q s.p s.i
    have hrest := codificaSoFormula_cons_length C rest
    rw [h, codificaPomboSerial_length, codificaPomboSerial_length, hr, hrest]
    dsimp only
    omega

/-- O número de cláusulas que restam não passa do comprimento da fita do estado. -/
theorem resto_le_fita (s : EstadoPomboSerial) :
    s.resto.length ≤ (codificaPomboSerial s).length := by
  have h1 := comprimento_le_fita s.resto
  have h2 := codificaPomboSerial_length s
  omega

/-- Com `|codificaPomboSerial s|` passos e mais um, o estado está `pronto`. -/
theorem pronto_no_combustivel_da_fita (s : EstadoPomboSerial) :
    ∃ r, (passoPomboSerial^[(codificaPomboSerial s).length + 1] s).status = .pronto r :=
  pronto_em_resto_mais_um _ s (resto_le_fita s)

end Tamanho

section Aceite

/-- O status de aceite: `pronto (some true)`. -/
def statusAceita : StatusPomboSerial → Bool
  | .pronto (some true) => true
  | _ => false

/-- `statusAceita st = true` se e só se `st = .pronto (some true)`. -/
theorem statusAceita_eq_true_iff (st : StatusPomboSerial) :
    statusAceita st = true ↔ st = .pronto (some true) := by
  cases st with
  | andando => simp [statusAceita]
  | pronto r =>
      cases r with
      | none => simp [statusAceita]
      | some b => cases b <;> simp [statusAceita]

/-- Orçamento linear: três vezes o comprimento da fita da fórmula. -/
def orcamentoLinear (f : FormulaCrua) : ℕ := 3 * (codificaSoFormula f).length

/-- O estado inicial que a fórmula determina: orçamento linear, `k` igual à metade do comprimento
da primeira cláusula (`0` na fórmula vazia), `q = 1`, `p = i = 0`, a fórmula inteira e o status
`andando`. -/
def estadoInicialDaFormula (f : FormulaCrua) : EstadoPomboSerial :=
  estadoPomboSerialInicial (orcamentoLinear f) (candidatoK f) f

/-- O estado depois de `|codificaPomboSerial (estadoInicialDaFormula f)| + 1` passos. -/
def estadoFinalDoLaco (f : FormulaCrua) : EstadoPomboSerial :=
  passoPomboSerial^[(codificaPomboSerial (estadoInicialDaFormula f)).length + 1]
    (estadoInicialDaFormula f)

/-- O bit do laço: o estado final está no aceite. -/
def aceitaNoLaco (f : FormulaCrua) : Bool := statusAceita (estadoFinalDoLaco f).status

/-- O laço aceita exatamente as fórmulas canônicas. -/
theorem aceitaNoLaco_eq_true_iff (f : FormulaCrua) :
    aceitaNoLaco f = true ↔ ∃ k, pomboCruo k = f := by
  unfold aceitaNoLaco estadoFinalDoLaco
  rw [statusAceita_eq_true_iff]
  constructor
  · intro h
    unfold estadoInicialDaFormula at h
    exact ⟨candidatoK f, (o_aceite_certifica_o_pombo h).1⟩
  · rintro ⟨k, rfl⟩
    have e : estadoInicialDaFormula (pomboCruo k) =
        estadoPomboSerialInicial (orcamentoLinear (pomboCruo k)) k (pomboCruo k) := by
      unfold estadoInicialDaFormula
      rw [candidatoK_pomboCruo]
    rw [e]
    exact o_pombo_canonico_e_aceito k (orcamentoLinear (pomboCruo k)) _ (le_refl _)
      (resto_le_fita (estadoPomboSerialInicial (orcamentoLinear (pomboCruo k)) k (pomboCruo k)))

/-- Quando o laço aceita, o bit clássico é `false`. -/
theorem decideSAT_de_aceitaNoLaco {f : FormulaCrua} (h : aceitaNoLaco f = true) :
    decideSAT f = false := by
  obtain ⟨k, hk⟩ := (aceitaNoLaco_eq_true_iff f).mp h
  rw [← hk]
  exact decideSAT_pomboCruo k

end Aceite

section Maquina

/-- A máquina do passo: TM2 em tempo polinomial que computa `passoPomboSerial`, com
`codificaPomboSerial` na entrada e na saída. -/
abbrev MaquinaDoPasso := MaquinaDaRodada codificaPomboSerial passoPomboSerial

/-- Dada a máquina do passo, o controlador, com `n` marcas e a fita de `s`, para com a fita de
`passoPomboSerial^[n + 1] s` na saída em no máximo `relogio M n s` passos. -/
noncomputable def laco_do_pombo_run (M : MaquinaDoPasso) [Fintype (M.tm.Γ M.tm.k₁)]
    (n : ℕ) (s : EstadoPomboSerial) :
    StateTransition.EvalsToInTime
      (Fronteira418.machine M.tm Simbolo.sep M.inputAlphabet.invFun (releitura M)).step
      (Fronteira418.entryLoop M.tm (marcas M Simbolo.sep n)
        (List.map M.inputAlphabet.invFun (codificaPomboSerial s)))
      (some (Turing.haltList
        (Fronteira418.machine M.tm Simbolo.sep M.inputAlphabet.invFun (releitura M))
        (List.map M.outputAlphabet.invFun
          (codificaPomboSerial (passoPomboSerial^[n + 1] s)))))
      (relogio M n s) :=
  laco_run M Simbolo.sep n s

/-- Com no máximo `|codificaPomboSerial s|` marcas, o relógio do laço é limitado pelo polinômio
`limite M` em `2·|codificaPomboSerial s|`. -/
theorem relogio_do_pombo_le (M : MaquinaDoPasso) (n : ℕ) (s : EstadoPomboSerial)
    (hn : n ≤ (codificaPomboSerial s).length) :
    relogio M n s ≤ (limite M).eval ((1 + 1) * (codificaPomboSerial s).length) :=
  relogio_le_limite M 1 codificaPomboSerial_passo_le n s hn

/-- Troca a codificação da saída quando as palavras de saída coincidem. -/
noncomputable def trocaSaida {α β β' Γ Δ : Type} {ea : α → List Γ} {eb : β → List Δ}
    {eb' : β' → List Δ} {f : α → β} {f' : α → β'}
    (C : Turing.TM2ComputableInPolyTime ea eb f) (h : ∀ a, eb (f a) = eb' (f' a)) :
    Turing.TM2ComputableInPolyTime ea eb' f' where
  tm := C.tm
  inputAlphabet := C.inputAlphabet
  outputAlphabet := C.outputAlphabet
  time := C.time
  outputsFun a := by
    rw [← h a]
    exact C.outputsFun a

/-- O teste do símbolo `litT`. -/
def ehLitT : Simbolo → Bool
  | .litT => true
  | _ => false

/-- O bit de um sinal: `um ↦ [true]`, os outros símbolos `↦ [false]`. -/
def bitDoSinal : Simbolo → List Bool
  | .um => [true]
  | _ => [false]

/-- O corpo local que troca cada sinal pelo seu bit. -/
def corpoDoBit : LoopBody Simbolo Bool where
  emit := bitDoSinal
  cost _ := 1
  emit_length_le_cost := by
    intro x
    cases x <;> exact Nat.le_refl 1

/-- O bit do aceite lido do status codificado: inverte os dois símbolos, testa se o primeiro é
`litT` e troca o sinal pelo bit. -/
theorem leitura_do_status (st : StatusPomboSerial) :
    (primeiroSinal ehLitT Simbolo.zero (codificaStatusPombo st).reverse).flatMap bitDoSinal =
      codificaSaida (statusAceita st) := by
  cases st with
  | andando => rfl
  | pronto r =>
      cases r with
      | none => rfl
      | some b => cases b <;> rfl

/-- A leitura do aceite tem TM2 de tempo polinomial: com entrada `codificaPomboSerial s`, escreve
`codificaSaida (statusAceita s.status)`. -/
theorem a_leitura_do_aceite_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial codificaSaida
      (fun s : EstadoPomboSerial => statusAceita s.status)) := by
  obtain ⟨C₁⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaStatusPombo_computaEmTempoPolinomial (reverse_computableInPolyTime (Γ := Simbolo))
  obtain ⟨C₂⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁
    (primeiroSinal_computaEmTempoPolinomial ehLitT Simbolo.zero)
  obtain ⟨C₃⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₂
    (boundedLoop_computableInPolyTime corpoDoBit)
  refine ⟨trocaSaida C₃ (fun s => ?_)⟩
  simp only [Function.comp_apply, id_eq, projetaStatusPombo]
  exact leitura_do_status s.status

/-- O sinal do status tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`. -/
theorem o_sinal_do_status_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (statusAndando s.status)])) := by
  obtain ⟨C₁⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaStatusPombo_computaEmTempoPolinomial (reverse_computableInPolyTime (Γ := Simbolo))
  obtain ⟨C₂⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁
    (primeiroSinal_computaEmTempoPolinomial sinalPositivo Simbolo.zero)
  refine ⟨trocaSaida C₂ (fun s => ?_)⟩
  simp only [Function.comp_apply, id_eq, projetaStatusPombo]
  exact sinal_do_status s.status

/-- O sinal da fórmula vazia tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`. -/
theorem o_sinal_da_formula_vazia_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.resto = []))])) := by
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    projetaFormulaPombo_computaEmTempoPolinomial
    (primeiroSinal_computaEmTempoPolinomial ehFimF Simbolo.zero)
  refine ⟨trocaSaida C (fun s => ?_)⟩
  simp only [Function.comp_apply, id_eq, projetaFormulaPombo]
  exact sinal_da_formula_vazia s.resto

/-- O corpo local que troca cada bit pelo seu sinal. -/
def corpoDoSinal : LoopBody Bool Simbolo where
  emit b := [sinal b]
  cost _ := 1
  emit_length_le_cost _ := Nat.le_refl 1

/-- O sinal do bit da comparação tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`:
a TM2 do bit composta com a troca do bit pelo sinal. -/
theorem o_sinal_da_comparacao_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (bitComparacaoPombo s)])) := by
  let B : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [bitComparacaoPombo s]) :=
    trocaSaida bitComparacaoPombo_computaEmTempoPolinomial (fun _ => rfl)
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch B
    (boundedLoop_computableInPolyTime corpoDoSinal)
  refine ⟨trocaSaida C (fun s => ?_)⟩
  simp [corpoDoSinal]

/-- A entrada de uma TM2 sobre listas, lida por uma codificação. -/
noncomputable def trocaEntrada {α β Γ Δ : Type} {eb : β → List Δ} {g : List Γ → β}
    (C : Turing.TM2ComputableInPolyTime (id : List Γ → List Γ) eb g) (ea : α → List Γ) :
    Turing.TM2ComputableInPolyTime ea eb (fun a : α => g (ea a)) where
  tm := C.tm
  inputAlphabet := C.inputAlphabet
  outputAlphabet := C.outputAlphabet
  time := C.time
  outputsFun a := C.outputsFun (ea a)

/-- A cópia da fita da fórmula. -/
noncomputable def idFitaFormula :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f : FormulaCrua => codificaSoFormula f) :=
  trocaEntrada (scanCopy_computableInPolyTime (Γ := Simbolo)) codificaSoFormula

/-- O detector do primeiro símbolo com o teste constante `false` escreve sempre `[zero]`. -/
theorem primeiroSinal_constante {Γ : Type} (w : List Γ) :
    primeiroSinal (fun _ : Γ => false) Simbolo.zero w = [Simbolo.zero] := by
  cases w <;> rfl

/-- O corpo local que troca cada símbolo por uma palavra fixa. -/
def corpoConstante (w : List Simbolo) : LoopBody Simbolo Simbolo where
  emit _ := w
  cost _ := w.length
  emit_length_le_cost _ := Nat.le_refl _

/-- Dada a TM2 que copia a fita de uma codificação, toda palavra fixa tem TM2 de tempo polinomial
com essa fita na entrada. -/
theorem a_constante_tem_maquina {α : Type} {ea : α → List Simbolo}
    (I : Turing.TM2ComputableInPolyTime ea id (fun a : α => ea a)) (w : List Simbolo) :
    Nonempty (Turing.TM2ComputableInPolyTime ea id (fun _ : α => w)) := by
  obtain ⟨C₁⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch I
    (primeiroSinal_computaEmTempoPolinomial (fun _ : Simbolo => false) Simbolo.zero)
  obtain ⟨C₂⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁
    (boundedLoop_computableInPolyTime (corpoConstante w))
  refine ⟨trocaSaida C₂ (fun a => ?_)⟩
  simp only [Function.comp_apply, id_eq, primeiroSinal_constante]
  simp [corpoConstante]

/-- O orçamento descontado na fita: `global - (1 + 2k)` marcas e o separador. -/
def orcamentoDescontado (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (s.global - custoCelulaPomboGlobal s.k)

/-- Os três contadores seguintes na fita, cada um com o seu separador. -/
def contadoresSeguintes (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (proximoEstadoPomboNumerico s.k s.q s.p s.i).1 ++
    (codificaContadorPombo (proximoEstadoPomboNumerico s.k s.q s.p s.i).2.1 ++
      codificaContadorPombo (proximoEstadoPomboNumerico s.k s.q s.p s.i).2.2)

/-- A fita da cauda da fórmula. -/
def caudaDaFormula (s : EstadoPomboSerial) : List Simbolo := codificaSoFormula s.resto.tail

/-- O contador `k` do estado na fita, com o separador. -/
theorem contador_k_eq (s : EstadoPomboSerial) :
    projetaContadorPombo 1 s ++ [Simbolo.sep] = codificaContadorPombo s.k :=
  rfl

/-- A fita do avanço em cinco palavras: o orçamento descontado, o contador `k`, os três contadores
seguintes, a cauda da fórmula e o status `andando`. -/
theorem fita_do_avanco (s : EstadoPomboSerial) :
    codificaPomboSerial (avancoPombo s) =
      orcamentoDescontado s ++ ((projetaContadorPombo 1 s ++ [Simbolo.sep]) ++
        (contadoresSeguintes s ++ (caudaDaFormula s ++ [Simbolo.um, Simbolo.um]))) := by
  rw [contador_k_eq]
  simp [codificaPomboSerial, avancoPombo, orcamentoDescontado, contadoresSeguintes,
    caudaDaFormula, codificaStatusPombo, List.append_assoc]

/-- Dadas as TM2 de tempo polinomial de três palavras (o orçamento descontado, os três contadores
seguintes e a cauda da fórmula), existe a TM2 do avanço. -/
theorem a_maquina_do_avanco_dadas_tres_maquinas
    (W₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id orcamentoDescontado)
    (W₂ : Turing.TM2ComputableInPolyTime codificaPomboSerial id contadoresSeguintes)
    (W₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id caudaDaFormula) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial
      avancoPombo) := by
  obtain ⟨Ksep⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.sep]
  obtain ⟨Kst⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial
    [Simbolo.um, Simbolo.um]
  let E₄ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par W₃ Kst
  let E₃ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par W₂ E₄
  let E₂ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    (projetaContadorPombo_computaEmTempoPolinomial 1) Ksep
  let E₁ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par E₂ E₃
  let E₀ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par W₁ E₁
  exact ⟨trocaSaida E₀ (fun s => (fita_do_avanco s).symm)⟩

/-- O corpo local que escreve três marcas por símbolo. -/
def corpoTriplo : LoopBody Simbolo Simbolo where
  emit _ := [Simbolo.tick, Simbolo.tick, Simbolo.tick]
  cost _ := 3
  emit_length_le_cost _ := Nat.le_refl _

/-- Três marcas por símbolo são `3·|w|` marcas. -/
theorem flatMap_triplo (w : List Simbolo) :
    w.flatMap corpoTriplo.emit = List.replicate (3 * w.length) Simbolo.tick := by
  induction w with
  | nil => rfl
  | cons a w ih =>
      rw [List.flatMap_cons, ih, List.length_cons,
        show 3 * (w.length + 1) = 3 + 3 * w.length by omega, List.replicate_add]
      rfl

/-- O valor proposto de `k` na fita, com o separador: a metade do comprimento da primeira
cláusula. -/
def contadorProposto (f : FormulaCrua) : List Simbolo := codificaContadorPombo (candidatoK f)

/-- A fita do estado inicial em cinco palavras: o orçamento linear, o valor proposto de `k`, os
contadores `q = 1`, `p = 0` e `i = 0`, a fita da fórmula e o status `andando`. -/
theorem fita_do_estado_inicial (f : FormulaCrua) :
    codificaPomboSerial (estadoInicialDaFormula f) =
      ((codificaSoFormula f).flatMap corpoTriplo.emit ++ [Simbolo.sep]) ++
        (contadorProposto f ++
          ([Simbolo.tick, Simbolo.sep, Simbolo.sep, Simbolo.sep] ++
            (codificaSoFormula f ++ [Simbolo.um, Simbolo.um]))) := by
  rw [flatMap_triplo]
  simp [codificaPomboSerial, estadoInicialDaFormula, estadoPomboSerialInicial, orcamentoLinear,
    contadorProposto, codificaContadorPombo, codificaStatusPombo, List.append_assoc]

/-- Dada a TM2 de tempo polinomial do valor proposto de `k`, existe a TM2 do estado inicial. -/
theorem a_maquina_do_estado_inicial_dada_uma_maquina
    (Wk : Turing.TM2ComputableInPolyTime codificaSoFormula id contadorProposto) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaPomboSerial
      estadoInicialDaFormula) := by
  obtain ⟨B⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch idFitaFormula
    (boundedLoop_computableInPolyTime corpoTriplo)
  obtain ⟨Ksep⟩ := a_constante_tem_maquina idFitaFormula [Simbolo.sep]
  obtain ⟨Kmeio⟩ := a_constante_tem_maquina idFitaFormula
    [Simbolo.tick, Simbolo.sep, Simbolo.sep, Simbolo.sep]
  obtain ⟨Kst⟩ := a_constante_tem_maquina idFitaFormula [Simbolo.um, Simbolo.um]
  let F₄ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par idFitaFormula Kst
  let F₃ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par Kmeio F₄
  let F₂ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par Wk F₃
  let F₁ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par B Ksep
  let F₀ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par F₁ F₂
  refine ⟨trocaSaida F₀ (fun f => ?_)⟩
  simp only [Function.comp_apply, id_eq]
  exact (fita_do_estado_inicial f).symm

/-- Dadas a máquina do passo e a TM2 do estado inicial, existe uma TM2 de tempo polinomial que
leva `codificaSoFormula f` a `codificaSaida (aceitaNoLaco f)`: o estado inicial, o laço de
`|codificaPomboSerial (estadoInicialDaFormula f)| + 1` iterações e a leitura do aceite. -/
theorem o_reconhecedor_do_pombo_dadas_duas_maquinas
    (M : MaquinaDoPasso)
    (I : Turing.TM2ComputableInPolyTime codificaSoFormula codificaPomboSerial
      estadoInicialDaFormula) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := by
  obtain ⟨R⟩ := a_leitura_do_aceite_tem_maquina
  obtain ⟨L⟩ := iterado_computaEmTempoPolinomial M Simbolo.sep 1 codificaPomboSerial_passo_le
  obtain ⟨C₁⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch I L
  obtain ⟨C₂⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ R
  exact ⟨trocaSaida C₂ (fun a => by
    simp only [Function.comp_apply, aceitaNoLaco, estadoFinalDoLaco])⟩

end Maquina

section Composicao

/-- O contador `global` do estado descontado, com o separador, é o orçamento descontado. -/
theorem orcamentoDescontado_eq (s : EstadoPomboSerial) :
    projetaContadorPombo 0 (descontaGlobalPombo s) ++ [Simbolo.sep] = orcamentoDescontado s :=
  rfl

/-- O orçamento descontado tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`: a TM2 do
desconto composta com a projeção do contador `global`, e o separador. -/
theorem o_orcamento_descontado_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id orcamentoDescontado) := by
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    descontaGlobalPombo_computaEmTempoPolinomial (projetaContadorPombo_computaEmTempoPolinomial 0)
  obtain ⟨Ksep⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.sep]
  let D := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par C Ksep
  exact ⟨trocaSaida D (fun s => orcamentoDescontado_eq s)⟩

/-- O estado com uma marca a mais no orçamento. -/
def maisUmNoOrcamento (s : EstadoPomboSerial) : EstadoPomboSerial :=
  { s with global := s.global + 1 }

/-- A fita do estado com uma marca a mais no orçamento é uma marca e a fita do estado. -/
theorem fita_de_maisUmNoOrcamento (s : EstadoPomboSerial) :
    [Simbolo.tick] ++ codificaPomboSerial s = codificaPomboSerial (maisUmNoOrcamento s) := by
  simp [codificaPomboSerial, codificaContadorPombo, maisUmNoOrcamento, List.replicate_succ]

/-- O sinal da falta de orçamento: `(global + 1) - (1 + 2k)` é zero se e só se
`global < 1 + 2k`. -/
theorem sinal_da_falta_de_orcamento (s : EstadoPomboSerial) :
    primeiroSinal (fun _ : Simbolo => false) Simbolo.um
        (projetaContadorPombo 0 (descontaGlobalPombo (maisUmNoOrcamento s))) =
      [sinal (decide (s.global < custoCelulaPomboGlobal s.k))] := by
  have h : projetaContadorPombo 0 (descontaGlobalPombo (maisUmNoOrcamento s)) =
      List.replicate (s.global + 1 - custoCelulaPomboGlobal s.k) Simbolo.tick := rfl
  rw [h]
  by_cases hg : s.global < custoCelulaPomboGlobal s.k
  · have h0 : s.global + 1 - custoCelulaPomboGlobal s.k = 0 := by omega
    simp [h0, primeiroSinal, sinal, hg]
  · obtain ⟨n, hn⟩ : ∃ n, s.global + 1 - custoCelulaPomboGlobal s.k = n + 1 :=
      ⟨s.global - custoCelulaPomboGlobal s.k, by omega⟩
    simp [hn, List.replicate_succ, primeiroSinal, sinal, hg]

/-- O sinal da falta de orçamento tem TM2 de tempo polinomial com entrada
`codificaPomboSerial s`. -/
theorem o_sinal_da_falta_de_orcamento_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial =>
        [sinal (decide (s.global < custoCelulaPomboGlobal s.k))])) := by
  obtain ⟨Kt⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.tick]
  let D := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    Kt idFitaEstado_computaEmTempoPolinomial
  let E : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial
      maisUmNoOrcamento := trocaSaida D (fun s => fita_de_maisUmNoOrcamento s)
  obtain ⟨C₁⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch E
    descontaGlobalPombo_computaEmTempoPolinomial
  obtain ⟨C₂⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁
    (projetaContadorPombo_computaEmTempoPolinomial 0)
  obtain ⟨C₃⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₂
    (primeiroSinal_computaEmTempoPolinomial (fun _ : Simbolo => false) Simbolo.um)
  refine ⟨trocaSaida C₃ (fun s => ?_)⟩
  simp only [Function.comp_apply, id_eq]
  exact sinal_da_falta_de_orcamento s

/-- A palavra fixa que fecha a fita de um estado com `k`, `q`, `p` e `i` nulos, a fórmula vazia e o
status `andando`, depois do contador `global`. -/
def fechoNulo : List Simbolo :=
  [Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.fimF, Simbolo.sep,
    Simbolo.um, Simbolo.um]

/-- A palavra fixa que fecha a fita de um estado com `q`, `p` e `i` nulos, a fórmula vazia e o
status `andando`, depois do contador `k`. -/
def fechoDepoisDeK : List Simbolo :=
  [Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.fimF, Simbolo.sep, Simbolo.um,
    Simbolo.um]

/-- O estado auxiliar com `global := q` e `k := 0`. -/
def estadoDeQ (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨s.q, 0, 0, 0, 0, [], .andando⟩

/-- A fita do estado auxiliar: o contador `q` e a palavra fixa. -/
theorem fita_de_estadoDeQ (s : EstadoPomboSerial) :
    projetaContadorPombo 2 s ++ fechoNulo = codificaPomboSerial (estadoDeQ s) := by
  have hq : projetaContadorPombo 2 s = List.replicate s.q Simbolo.tick := rfl
  rw [hq]
  simp [estadoDeQ, fechoNulo, codificaPomboSerial, codificaContadorPombo, codificaStatusPombo,
    codificaSoFormula, codificaEntrada, codificaFormula, codificaBits]

/-- O estado com `global := q - 1` e o `k` do estado: a sua disponibilidade é o fim dos pombos. -/
def estadoDoFim (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨s.q - 1, s.k, 0, 0, 0, [], .andando⟩

/-- A fita do estado do fim: `q - 1` marcas, tiradas pelo desconto do estado auxiliar, o separador,
o contador `k` e a palavra fixa. -/
theorem fita_de_estadoDoFim (s : EstadoPomboSerial) :
    projetaContadorPombo 0 (descontaGlobalPombo (estadoDeQ s)) ++
        ([Simbolo.sep] ++ (projetaContadorPombo 1 s ++ fechoDepoisDeK)) =
      codificaPomboSerial (estadoDoFim s) := by
  have h0 : projetaContadorPombo 0 (descontaGlobalPombo (estadoDeQ s)) =
      List.replicate (s.q - 1) Simbolo.tick := rfl
  have hk : projetaContadorPombo 1 s = List.replicate s.k Simbolo.tick := rfl
  rw [h0, hk]
  simp [estadoDoFim, fechoDepoisDeK, codificaPomboSerial, codificaContadorPombo,
    codificaStatusPombo, codificaSoFormula, codificaEntrada, codificaFormula, codificaBits]

/-- O sinal do fim dos pombos tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`. -/
theorem o_sinal_do_fim_dos_pombos_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))])) := by
  obtain ⟨K₉⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial fechoNulo
  let D₁ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    (projetaContadorPombo_computaEmTempoPolinomial 2) K₉
  let E₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial estadoDeQ :=
    trocaSaida D₁ (fun s => fita_de_estadoDeQ s)
  obtain ⟨C₁⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch E₁
    descontaGlobalPombo_computaEmTempoPolinomial
  obtain ⟨C₂⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁
    (projetaContadorPombo_computaEmTempoPolinomial 0)
  obtain ⟨Ksep⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.sep]
  obtain ⟨K₈⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial fechoDepoisDeK
  let D₄ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    (projetaContadorPombo_computaEmTempoPolinomial 1) K₈
  let D₃ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par Ksep D₄
  let D₂ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par C₂ D₃
  let E₂ : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial estadoDoFim :=
    trocaSaida D₂ (fun s => fita_de_estadoDoFim s)
  obtain ⟨C₃⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch E₂
    disponibilidadePombo_computaEmTempoPolinomial
  refine ⟨trocaSaida C₃ (fun s => ?_)⟩
  simp only [Function.comp_apply, id_eq]
  exact disponibilidadePombo_eq_sinal (estadoDoFim s)

end Composicao

section Escolha

/-- A concatenação de duas TM2 com a mesma entrada, no alfabeto `Simbolo`. -/
noncomputable def junta {α : Type} {ea : α → List Simbolo} {X Y : α → List Simbolo}
    (MX : Turing.TM2ComputableInPolyTime ea id X) (MY : Turing.TM2ComputableInPolyTime ea id Y) :
    Turing.TM2ComputableInPolyTime ea id (fun a : α => X a ++ Y a) :=
  fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par MX MY

/-- A chave de um sinal: `none` no sinal `um`, a palavra vazia nos outros símbolos. -/
def chaveDoSinal : Simbolo → List (Option Simbolo)
  | .um => [none]
  | _ => []

/-- O corpo local que troca o sinal pela chave. -/
def corpoDaChave : LoopBody Simbolo (Option Simbolo) where
  emit := chaveDoSinal
  cost _ := 1
  emit_length_le_cost := by
    intro x
    cases x <;> decide

/-- O corpo local que põe cada símbolo dentro de `some`. -/
def corpoSome : LoopBody Simbolo (Option Simbolo) where
  emit x := [some x]
  cost _ := 1
  emit_length_le_cost _ := Nat.le_refl 1

/-- A escrita da máscara num par de símbolos: o par (`none`, `some x`) escreve `x`; os outros
pares não escrevem. -/
def escritaDaMascara : Option Simbolo × Option Simbolo → List Simbolo
  | (none, some x) => [x]
  | _ => []

/-- O corpo do laço aninhado da máscara. -/
def corpoDaMascara : LoopBody (Option Simbolo × Option Simbolo) Simbolo where
  emit := escritaDaMascara
  cost _ := 1
  emit_length_le_cost := by
    rintro ⟨a, b⟩
    cases a <;> cases b <;> simp [escritaDaMascara]

/-- Um `flatMap` de palavras vazias é vazio. -/
theorem flatMap_nulo {α β : Type} (L : List α) (f : α → List β) (h : ∀ a ∈ L, f a = []) :
    L.flatMap f = [] := by
  induction L with
  | nil => rfl
  | cons a L ih =>
      rw [List.flatMap_cons, h a (by simp), ih (fun b hb => h b (by simp [hb]))]
      rfl

/-- Cada símbolo dentro de `some`, em toda a palavra. -/
theorem flatMap_some (w : List Simbolo) : w.flatMap corpoSome.emit = w.map some := by
  induction w with
  | nil => rfl
  | cons x w ih =>
      rw [List.flatMap_cons, ih]
      rfl

/-- A linha da chave: diante de `none`, a palavra dentro de `some` é escrita inteira. -/
theorem linha_de_none (X : List Simbolo) :
    (X.map some).flatMap (fun inner => corpoDaMascara.emit (none, inner)) = X := by
  induction X with
  | nil => rfl
  | cons x X ih =>
      rw [List.map_cons, List.flatMap_cons, ih]
      rfl

/-- A saída do laço aninhado da máscara: com a chave na frente, a palavra; sem a chave, a palavra
vazia. -/
theorem mascara_saida (b : Bool) (X : List Simbolo) :
    nestedLoopOutput corpoDaMascara ((if b then [none] else []) ++ X.map some) =
      if b then X else [] := by
  cases b
  · show (X.map some).flatMap
        (fun outer => (X.map some).flatMap
          (fun inner => corpoDaMascara.emit (outer, inner))) = []
    apply flatMap_nulo
    intro y hy
    obtain ⟨x, _, rfl⟩ := List.mem_map.mp hy
    apply flatMap_nulo
    intro z _
    cases z <;> rfl
  · show (none :: X.map some).flatMap
        (fun outer => (none :: X.map some).flatMap
          (fun inner => corpoDaMascara.emit (outer, inner))) = X
    rw [List.flatMap_cons]
    have hresto : (X.map some).flatMap
        (fun outer => (none :: X.map some).flatMap
          (fun inner => corpoDaMascara.emit (outer, inner))) = [] := by
      apply flatMap_nulo
      intro y hy
      obtain ⟨x, _, rfl⟩ := List.mem_map.mp hy
      apply flatMap_nulo
      intro z _
      cases z <;> rfl
    rw [hresto, List.append_nil]
    show corpoDaMascara.emit (none, none) ++ (X.map some).flatMap
        (fun inner => corpoDaMascara.emit (none, inner)) = X
    rw [linha_de_none]
    rfl

/-- A máscara: dadas a TM2 do sinal de `b` e a TM2 de uma palavra, com a mesma entrada, existe a
TM2 que escreve a palavra quando `b` e a palavra vazia quando não. -/
theorem a_mascara_tem_maquina {α : Type} {ea : α → List Simbolo} {b : α → Bool}
    {X : α → List Simbolo}
    (B : Turing.TM2ComputableInPolyTime ea id (fun a : α => [sinal (b a)]))
    (M : Turing.TM2ComputableInPolyTime ea id X) :
    Nonempty (Turing.TM2ComputableInPolyTime ea id (fun a : α => if b a then X a else [])) := by
  obtain ⟨B'⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch B
    (boundedLoop_computableInPolyTime corpoDaChave)
  obtain ⟨M'⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch M
    (boundedLoop_computableInPolyTime corpoSome)
  let D := fixedPairSameInputConcat_computableInPolyTime
    opcaoSimboloClausulaPar opcaoSimboloClausulaDePar opcaoSimboloClausulaDePar_par B' M'
  obtain ⟨N⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch D
    (nestedLoop_computableInPolyTime corpoDaMascara)
  refine ⟨trocaSaida N (fun a => ?_)⟩
  simp only [Function.comp_apply, id_eq]
  have h1 : [sinal (b a)].flatMap corpoDaChave.emit = if b a then [none] else [] := by
    cases b a <;> rfl
  rw [h1, flatMap_some]
  exact mascara_saida (b a) (X a)

/-- O corpo local que nega um sinal. -/
def corpoDaNegacao : LoopBody Simbolo Simbolo where
  emit x := [sinal (!sinalPositivo x)]
  cost _ := 1
  emit_length_le_cost _ := Nat.le_refl 1

/-- A negação de um sinal tem TM2 de tempo polinomial com a mesma entrada. -/
theorem a_negacao_tem_maquina {α : Type} {ea : α → List Simbolo} {b : α → Bool}
    (B : Turing.TM2ComputableInPolyTime ea id (fun a : α => [sinal (b a)])) :
    Nonempty (Turing.TM2ComputableInPolyTime ea id (fun a : α => [sinal (!b a)])) := by
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch B
    (boundedLoop_computableInPolyTime corpoDaNegacao)
  refine ⟨trocaSaida C (fun a => ?_)⟩
  simp only [Function.comp_apply, id_eq]
  cases b a <;> rfl

/-- A escolha por um sinal: dadas a TM2 do sinal de `b` e as TM2 de duas palavras, com a mesma
entrada, existe a TM2 que escreve a primeira palavra quando `b` e a segunda quando não. -/
theorem a_escolha_tem_maquina {α : Type} {ea : α → List Simbolo} {b : α → Bool}
    {X Y : α → List Simbolo}
    (B : Turing.TM2ComputableInPolyTime ea id (fun a : α => [sinal (b a)]))
    (MX : Turing.TM2ComputableInPolyTime ea id X)
    (MY : Turing.TM2ComputableInPolyTime ea id Y) :
    Nonempty (Turing.TM2ComputableInPolyTime ea id
      (fun a : α => if b a then X a else Y a)) := by
  obtain ⟨NB⟩ := a_negacao_tem_maquina B
  obtain ⟨PX⟩ := a_mascara_tem_maquina B MX
  obtain ⟨PY⟩ := a_mascara_tem_maquina NB MY
  refine ⟨trocaSaida (junta PX PY) (fun a => ?_)⟩
  simp only [id_eq]
  cases b a <;> simp

end Escolha

section Seguintes

/-- A negação de `m ≤ n` é `n < m`. -/
theorem nao_decide_le (m n : ℕ) : (!decide (m ≤ n)) = decide (n < m) := by
  by_cases h : m ≤ n
  · have h' : ¬ n < m := Nat.not_lt.mpr h
    simp [h, h']
  · have h' : n < m := Nat.lt_of_not_le h
    simp [h, h']

/-- O estado auxiliar com `global := i + 1` e o `k` do estado: a sua disponibilidade é
`2 ^ k ≤ i + 1`. -/
def estadoDaCasaSeguinte (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨s.i + 1, s.k, 0, 0, 0, [], .andando⟩

/-- A fita do estado da casa seguinte. -/
theorem fita_de_estadoDaCasaSeguinte (s : EstadoPomboSerial) :
    [Simbolo.tick] ++ (projetaContadorPombo 4 s ++ ([Simbolo.sep] ++
        (projetaContadorPombo 1 s ++ fechoDepoisDeK))) =
      codificaPomboSerial (estadoDaCasaSeguinte s) := by
  have h4 : projetaContadorPombo 4 s = List.replicate s.i Simbolo.tick := rfl
  have hk : projetaContadorPombo 1 s = List.replicate s.k Simbolo.tick := rfl
  rw [h4, hk]
  simp [estadoDaCasaSeguinte, fechoDepoisDeK, codificaPomboSerial, codificaContadorPombo,
    codificaStatusPombo, codificaSoFormula, codificaEntrada, codificaFormula, codificaBits,
    List.replicate_succ]

/-- O sinal de `i + 1 < 2 ^ k` tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`. -/
theorem o_sinal_da_casa_seguinte_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.i + 1 < 2 ^ s.k))])) := by
  obtain ⟨Kt⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.tick]
  obtain ⟨Ksep⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.sep]
  obtain ⟨K₈⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial fechoDepoisDeK
  let D := junta Kt (junta (projetaContadorPombo_computaEmTempoPolinomial 4) (junta Ksep
    (junta (projetaContadorPombo_computaEmTempoPolinomial 1) K₈)))
  let E : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial
      estadoDaCasaSeguinte := trocaSaida D (fun s => fita_de_estadoDaCasaSeguinte s)
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch E
    disponibilidadePombo_computaEmTempoPolinomial
  let C' : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.i + 1))]) :=
    trocaSaida C (fun s => disponibilidadePombo_eq_sinal (estadoDaCasaSeguinte s))
  obtain ⟨N⟩ := a_negacao_tem_maquina C'
  refine ⟨trocaSaida N (fun s => ?_)⟩
  simp only [id_eq]
  rw [nao_decide_le]

/-- O corpo local que escreve duas marcas por símbolo. -/
def corpoDuplo : LoopBody Simbolo Simbolo where
  emit _ := [Simbolo.tick, Simbolo.tick]
  cost _ := 2
  emit_length_le_cost _ := Nat.le_refl _

/-- Duas marcas por marca são `2·n` marcas. -/
theorem flatMap_duplo (n : ℕ) :
    (List.replicate n Simbolo.tick).flatMap corpoDuplo.emit =
      List.replicate (2 * n) Simbolo.tick := by
  induction n with
  | zero => rfl
  | succ n ih =>
      rw [List.replicate_succ, List.flatMap_cons, ih,
        show 2 * (n + 1) = 2 + 2 * n by omega, List.replicate_add]
      rfl

/-- O estado auxiliar com `global := 2q` e `k := p + 1`: o desconto dele deixa `2q - (2p + 3)`
marcas, e há alguma se e só se `p + 1 < q`. -/
def estadoDoPomboSeguinte (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨2 * s.q, s.p + 1, 0, 0, 0, [], .andando⟩

/-- A fita do estado do pombo seguinte. -/
theorem fita_de_estadoDoPomboSeguinte (s : EstadoPomboSerial) :
    (projetaContadorPombo 2 s).flatMap corpoDuplo.emit ++ ([Simbolo.sep] ++ ([Simbolo.tick] ++
        (projetaContadorPombo 3 s ++ fechoDepoisDeK))) =
      codificaPomboSerial (estadoDoPomboSeguinte s) := by
  have h2 : projetaContadorPombo 2 s = List.replicate s.q Simbolo.tick := rfl
  have h3 : projetaContadorPombo 3 s = List.replicate s.p Simbolo.tick := rfl
  rw [h2, h3, flatMap_duplo]
  simp [estadoDoPomboSeguinte, fechoDepoisDeK, codificaPomboSerial, codificaContadorPombo,
    codificaStatusPombo, codificaSoFormula, codificaEntrada, codificaFormula, codificaBits,
    List.replicate_succ]

/-- O sinal de `p + 1 < q`, lido do desconto do estado auxiliar. -/
theorem sinal_do_pombo_seguinte (s : EstadoPomboSerial) :
    primeiroSinal (fun _ : Simbolo => true) Simbolo.zero
        (projetaContadorPombo 0 (descontaGlobalPombo (estadoDoPomboSeguinte s))) =
      [sinal (decide (s.p + 1 < s.q))] := by
  have h : projetaContadorPombo 0 (descontaGlobalPombo (estadoDoPomboSeguinte s)) =
      List.replicate (2 * s.q - (1 + 2 * (s.p + 1))) Simbolo.tick := rfl
  rw [h]
  by_cases hp : s.p + 1 < s.q
  · obtain ⟨n, hn⟩ : ∃ n, 2 * s.q - (1 + 2 * (s.p + 1)) = n + 1 :=
      ⟨2 * s.q - (1 + 2 * (s.p + 1)) - 1, by omega⟩
    simp [hn, List.replicate_succ, primeiroSinal, sinal, hp]
  · have h0 : 2 * s.q - (1 + 2 * (s.p + 1)) = 0 := by omega
    simp [h0, primeiroSinal, sinal, hp]

/-- O sinal de `p + 1 < q` tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`. -/
theorem o_sinal_do_pombo_seguinte_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.p + 1 < s.q))])) := by
  obtain ⟨Dq⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    (projetaContadorPombo_computaEmTempoPolinomial 2)
    (boundedLoop_computableInPolyTime corpoDuplo)
  obtain ⟨Kt⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.tick]
  obtain ⟨Ksep⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.sep]
  obtain ⟨K₈⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial fechoDepoisDeK
  let D := junta Dq (junta Ksep (junta Kt
    (junta (projetaContadorPombo_computaEmTempoPolinomial 3) K₈)))
  let E : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial
      estadoDoPomboSeguinte := trocaSaida D (fun s => fita_de_estadoDoPomboSeguinte s)
  obtain ⟨C₁⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch E
    descontaGlobalPombo_computaEmTempoPolinomial
  obtain ⟨C₂⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁
    (projetaContadorPombo_computaEmTempoPolinomial 0)
  obtain ⟨C₃⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₂
    (primeiroSinal_computaEmTempoPolinomial (fun _ : Simbolo => true) Simbolo.zero)
  refine ⟨trocaSaida C₃ (fun s => ?_)⟩
  simp only [Function.comp_apply, id_eq]
  exact sinal_do_pombo_seguinte s

/-- Os três contadores seguintes quando a casa avança: `q`, `p` e `i + 1`. -/
def seguintesNaCasa (s : EstadoPomboSerial) : List Simbolo :=
  projetaContadorPombo 2 s ++ ([Simbolo.sep] ++ (projetaContadorPombo 3 s ++ ([Simbolo.sep] ++
    ([Simbolo.tick] ++ (projetaContadorPombo 4 s ++ [Simbolo.sep])))))

/-- Os três contadores seguintes quando o pombo avança: `q`, `p + 1` e `0`. -/
def seguintesNoPombo (s : EstadoPomboSerial) : List Simbolo :=
  projetaContadorPombo 2 s ++ ([Simbolo.sep] ++ ([Simbolo.tick] ++
    (projetaContadorPombo 3 s ++ [Simbolo.sep, Simbolo.sep])))

/-- Os três contadores seguintes quando o par avança: `q + 1`, `0` e `0`. -/
def seguintesNoPar (s : EstadoPomboSerial) : List Simbolo :=
  [Simbolo.tick] ++ (projetaContadorPombo 2 s ++ [Simbolo.sep, Simbolo.sep, Simbolo.sep])

/-- Os três contadores seguintes são a escolha, pelos dois sinais, entre as três palavras. -/
theorem contadoresSeguintes_eq (s : EstadoPomboSerial) :
    (if decide (s.i + 1 < 2 ^ s.k) then seguintesNaCasa s
      else if decide (s.p + 1 < s.q) then seguintesNoPombo s else seguintesNoPar s) =
      contadoresSeguintes s := by
  have h2 : projetaContadorPombo 2 s = List.replicate s.q Simbolo.tick := rfl
  have h3 : projetaContadorPombo 3 s = List.replicate s.p Simbolo.tick := rfl
  have h4 : projetaContadorPombo 4 s = List.replicate s.i Simbolo.tick := rfl
  by_cases ha : s.i + 1 < 2 ^ s.k
  · simp [contadoresSeguintes, proximoEstadoPomboNumerico, ha, seguintesNaCasa, h2, h3, h4,
      codificaContadorPombo, List.replicate_succ]
  · by_cases hb : s.p + 1 < s.q
    · simp [contadoresSeguintes, proximoEstadoPomboNumerico, ha, hb, seguintesNoPombo, h2, h3,
        codificaContadorPombo, List.replicate_succ]
    · simp [contadoresSeguintes, proximoEstadoPomboNumerico, ha, hb, seguintesNoPar, h2,
        codificaContadorPombo, List.replicate_succ]

/-- Os três contadores seguintes têm TM2 de tempo polinomial com entrada `codificaPomboSerial s`:
os dois sinais, as três palavras e duas escolhas. -/
theorem os_contadores_seguintes_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id contadoresSeguintes) := by
  obtain ⟨Sa⟩ := o_sinal_da_casa_seguinte_tem_maquina
  obtain ⟨Sb⟩ := o_sinal_do_pombo_seguinte_tem_maquina
  obtain ⟨Ksep⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.sep]
  obtain ⟨Kt⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.tick]
  obtain ⟨K₂⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial
    [Simbolo.sep, Simbolo.sep]
  obtain ⟨K₃⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial
    [Simbolo.sep, Simbolo.sep, Simbolo.sep]
  let P₂ := projetaContadorPombo_computaEmTempoPolinomial 2
  let P₃ := projetaContadorPombo_computaEmTempoPolinomial 3
  let P₄ := projetaContadorPombo_computaEmTempoPolinomial 4
  let MA : Turing.TM2ComputableInPolyTime codificaPomboSerial id seguintesNaCasa :=
    trocaSaida (junta P₂ (junta Ksep (junta P₃ (junta Ksep (junta Kt (junta P₄ Ksep))))))
      (fun _ => rfl)
  let MB : Turing.TM2ComputableInPolyTime codificaPomboSerial id seguintesNoPombo :=
    trocaSaida (junta P₂ (junta Ksep (junta Kt (junta P₃ K₂)))) (fun _ => rfl)
  let MC : Turing.TM2ComputableInPolyTime codificaPomboSerial id seguintesNoPar :=
    trocaSaida (junta Kt (junta P₂ K₃)) (fun _ => rfl)
  obtain ⟨E₁⟩ := a_escolha_tem_maquina Sb MB MC
  obtain ⟨E₂⟩ := a_escolha_tem_maquina Sa MA E₁
  exact ⟨trocaSaida E₂ (fun s => contadoresSeguintes_eq s)⟩

end Seguintes

section PassoPorEscolha

/-- A fita do estado sem o status: os cinco contadores, cada um com o separador, e a fita da
fórmula. -/
def corpoDoEstado (s : EstadoPomboSerial) : List Simbolo :=
  projetaContadorPombo 0 s ++ ([Simbolo.sep] ++ (projetaContadorPombo 1 s ++ ([Simbolo.sep] ++
    (projetaContadorPombo 2 s ++ ([Simbolo.sep] ++ (projetaContadorPombo 3 s ++ ([Simbolo.sep] ++
      (projetaContadorPombo 4 s ++ ([Simbolo.sep] ++ projetaFormulaPombo s)))))))))

/-- A fita do estado com outro status é o corpo do estado e o status codificado. -/
theorem fita_com_status (s : EstadoPomboSerial) (st : StatusPomboSerial) :
    corpoDoEstado s ++ codificaStatusPombo st =
      codificaPomboSerial { s with status := st } := by
  have h0 : projetaContadorPombo 0 s = List.replicate s.global Simbolo.tick := rfl
  have h1 : projetaContadorPombo 1 s = List.replicate s.k Simbolo.tick := rfl
  have h2 : projetaContadorPombo 2 s = List.replicate s.q Simbolo.tick := rfl
  have h3 : projetaContadorPombo 3 s = List.replicate s.p Simbolo.tick := rfl
  have h4 : projetaContadorPombo 4 s = List.replicate s.i Simbolo.tick := rfl
  simp [corpoDoEstado, codificaPomboSerial, codificaContadorPombo, projetaFormulaPombo, h0, h1,
    h2, h3, h4, List.append_assoc]

/-- O corpo do estado tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`. -/
theorem o_corpo_do_estado_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id corpoDoEstado) := by
  obtain ⟨Ksep⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial [Simbolo.sep]
  exact ⟨trocaSaida
    (junta (projetaContadorPombo_computaEmTempoPolinomial 0) (junta Ksep
      (junta (projetaContadorPombo_computaEmTempoPolinomial 1) (junta Ksep
        (junta (projetaContadorPombo_computaEmTempoPolinomial 2) (junta Ksep
          (junta (projetaContadorPombo_computaEmTempoPolinomial 3) (junta Ksep
            (junta (projetaContadorPombo_computaEmTempoPolinomial 4) (junta Ksep
              projetaFormulaPombo_computaEmTempoPolinomial))))))))))
    (fun _ => rfl)⟩

/-- A fita do veredito `pronto` aplicado: o corpo do estado e o status `pronto` codificado. -/
theorem fita_de_pronto (s a : EstadoPomboSerial) (r : Option Bool) :
    codificaPomboSerial (aplicaVeredito (.pronto r) s a) =
      corpoDoEstado s ++ codificaStatusPombo (.pronto r) :=
  (fita_com_status s (.pronto r)).symm

/-- O veredito `fica` devolve o estado. -/
theorem aplica_fica (s a : EstadoPomboSerial) : aplicaVeredito .fica s a = s := rfl

/-- O veredito `avanca` devolve o avanço. -/
theorem aplica_avanca (s a : EstadoPomboSerial) : aplicaVeredito .avanca s a = a := rfl

/-- A fita do veredito da tabela aplicado ao estado e ao avanço, como escolhas aninhadas pelos seis
sinais. -/
theorem fita_da_aplicacao (a f v o d e : Bool) (s : EstadoPomboSerial) :
    (if a then
        if f then
          (if v then corpoDoEstado s ++ [Simbolo.zero, Simbolo.litT]
            else corpoDoEstado s ++ [Simbolo.zero, Simbolo.litF])
        else if v then corpoDoEstado s ++ [Simbolo.zero, Simbolo.litF]
        else if o then corpoDoEstado s ++ [Simbolo.um, Simbolo.zero]
        else if d then
          (if e then codificaPomboSerial (avancoPombo s)
            else corpoDoEstado s ++ [Simbolo.zero, Simbolo.litF])
        else corpoDoEstado s ++ [Simbolo.um, Simbolo.zero]
      else codificaPomboSerial s) =
      codificaPomboSerial (aplicaVeredito (tabelaDoVeredito a f v o d e) s (avancoPombo s)) := by
  cases a <;> cases f <;> cases v <;> cases o <;> cases d <;> cases e <;>
    simp [tabelaDoVeredito, fita_de_pronto, aplica_fica, aplica_avanca, codificaStatusPombo]

/-- A fita do passo, como escolhas aninhadas pelos seis sinais do estado. -/
def fitaDoPasso (s : EstadoPomboSerial) : List Simbolo :=
  if statusAndando s.status then
    if decide (2 ^ s.k ≤ s.q - 1) then
      (if decide (s.resto = []) then corpoDoEstado s ++ [Simbolo.zero, Simbolo.litT]
        else corpoDoEstado s ++ [Simbolo.zero, Simbolo.litF])
    else if decide (s.resto = []) then corpoDoEstado s ++ [Simbolo.zero, Simbolo.litF]
    else if decide (s.global < custoCelulaPomboGlobal s.k) then
      corpoDoEstado s ++ [Simbolo.um, Simbolo.zero]
    else if decide (2 ^ s.k ≤ s.global) then
      (if bitComparacaoPombo s then codificaPomboSerial (avancoPombo s)
        else corpoDoEstado s ++ [Simbolo.zero, Simbolo.litF])
    else corpoDoEstado s ++ [Simbolo.um, Simbolo.zero]
  else codificaPomboSerial s

/-- A fita do passo é a fita de `passoPomboSerial s`. -/
theorem fitaDoPasso_eq (s : EstadoPomboSerial) :
    fitaDoPasso s = codificaPomboSerial (passoPomboSerial s) := by
  rw [passo_eq_aplica,
    vereditoPombo_eq_tabela_do_sinal bitComparacaoPombo o_bit_da_comparacao_serve]
  exact fita_da_aplicacao _ _ _ _ _ _ s

/-- Dada a TM2 de tempo polinomial da cauda da fórmula, existe a máquina do passo: os seis sinais,
o orçamento descontado e os três contadores seguintes têm máquina por composição, e a fita do passo
é a escolha, pelos sinais, entre a fita do estado, o corpo do estado com um status `pronto` e a
fita do avanço. -/
theorem a_maquina_do_passo_dada_a_cauda
    (W₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id caudaDaFormula) :
    Nonempty MaquinaDoPasso := by
  obtain ⟨S₀⟩ := o_sinal_do_status_tem_maquina
  obtain ⟨S₁⟩ := o_sinal_do_fim_dos_pombos_tem_maquina
  obtain ⟨S₂⟩ := o_sinal_da_formula_vazia_tem_maquina
  obtain ⟨S₃⟩ := o_sinal_da_falta_de_orcamento_tem_maquina
  let S₄ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.global))]) :=
    trocaSaida disponibilidadePombo_computaEmTempoPolinomial
      (fun s => disponibilidadePombo_eq_sinal s)
  obtain ⟨S₅⟩ := o_sinal_da_comparacao_tem_maquina
  obtain ⟨W₁⟩ := o_orcamento_descontado_tem_maquina
  obtain ⟨W₂⟩ := os_contadores_seguintes_tem_maquina
  obtain ⟨A⟩ := a_maquina_do_avanco_dadas_tres_maquinas W₁ W₂ W₃
  let A' : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => codificaPomboSerial (avancoPombo s)) :=
    trocaSaida A (fun _ => rfl)
  obtain ⟨Kc⟩ := o_corpo_do_estado_tem_maquina
  obtain ⟨KT⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial
    [Simbolo.zero, Simbolo.litT]
  obtain ⟨KF⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial
    [Simbolo.zero, Simbolo.litF]
  obtain ⟨KN⟩ := a_constante_tem_maquina idFitaEstado_computaEmTempoPolinomial
    [Simbolo.um, Simbolo.zero]
  let PT := junta Kc KT
  let PF := junta Kc KF
  let PN := junta Kc KN
  obtain ⟨E₁⟩ := a_escolha_tem_maquina S₅ A' PF
  obtain ⟨E₂⟩ := a_escolha_tem_maquina S₄ E₁ PN
  obtain ⟨E₃⟩ := a_escolha_tem_maquina S₃ PN E₂
  obtain ⟨E₄⟩ := a_escolha_tem_maquina S₂ PF E₃
  obtain ⟨E₅⟩ := a_escolha_tem_maquina S₂ PT PF
  obtain ⟨E₆⟩ := a_escolha_tem_maquina S₁ E₅ E₄
  obtain ⟨E₇⟩ := a_escolha_tem_maquina S₀ E₆ idFitaEstado_computaEmTempoPolinomial
  exact ⟨trocaSaida E₇ (fun s => fitaDoPasso_eq s)⟩

/-- Dadas as TM2 de tempo polinomial da cauda da fórmula e do valor proposto de `k`, existe uma TM2
de tempo polinomial que leva `codificaSoFormula f` a `codificaSaida (aceitaNoLaco f)`. -/
theorem o_reconhecedor_do_pombo_dadas_a_cauda_e_o_valor_proposto
    (W₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id caudaDaFormula)
    (Wk : Turing.TM2ComputableInPolyTime codificaSoFormula id contadorProposto) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := by
  obtain ⟨M⟩ := a_maquina_do_passo_dada_a_cauda W₃
  obtain ⟨I⟩ := a_maquina_do_estado_inicial_dada_uma_maquina Wk
  exact o_reconhecedor_do_pombo_dadas_duas_maquinas M I

end PassoPorEscolha

section OitoMaquinas

/-! ## O reconhecedor dadas oito máquinas

O mesmo reconhecedor, dadas oito máquinas de tempo polinomial: os sinais do fim dos pombos e da
falta de orçamento, a tabela do veredito, o orçamento descontado, os contadores seguintes, a cauda
da fórmula, o seletor e o valor proposto de `k`. -/

/-- O veredito num símbolo. -/
def codificaVeredito : VereditoPombo → List Simbolo
  | .fica => [.sep]
  | .pronto none => [.zero]
  | .pronto (some false) => [.litF]
  | .pronto (some true) => [.litT]
  | .avanca => [.um]

/-- A entrada do seletor: o veredito, o estado e o avanço. -/
def codificaEscolha (x : VereditoPombo × EstadoPomboSerial × EstadoPomboSerial) : List Simbolo :=
  codificaVeredito x.1 ++ (codificaPomboSerial x.2.1 ++ codificaPomboSerial x.2.2)

/-- O seletor aplica o veredito ao estado e ao avanço. -/
def escolhe (x : VereditoPombo × EstadoPomboSerial × EstadoPomboSerial) : EstadoPomboSerial :=
  aplicaVeredito x.1 x.2.1 x.2.2

/-- A palavra da cabeça da fórmula: a codificação da primeira cláusula, ou a palavra vazia. -/
def cabecaTotal (s : EstadoPomboSerial) : List Simbolo :=
  match s.resto with
  | [] => []
  | C :: _ => codificaClausula C

/-- O veredito pelos seis sinais definidos em todo estado; o último é a igualdade, como palavras,
da cabeça da fórmula com a cláusula esperada do estado escolhido. -/
theorem vereditoPombo_eq_tabela_das_palavras (s : EstadoPomboSerial) :
    vereditoPombo s =
      tabelaDoVeredito (statusAndando s.status) (decide (2 ^ s.k ≤ s.q - 1))
        (decide (s.resto = [])) (decide (s.global < custoCelulaPomboGlobal s.k))
        (decide (2 ^ s.k ≤ s.global))
        (decide (cabecaTotal s = clausulaEsperadaEscolhida s)) := by
  have hfim : decide (2 ^ s.k ≤ s.q - 1) = decide (2 ^ s.k + 1 ≤ s.q) :=
    decide_eq_decide.mpr (fim_dos_pombos_iff s.k s.q).symm
  rw [hfim]
  apply vereditoPombo_eq_tabela
  intro _ hpow C rest hr
  have hcab : cabecaTotal s = codificaClausula C := by
    simp [cabecaTotal, hr]
  rw [decide_eq_true_iff, clausulaEsperadaEscolhida_real hpow, hcab]
  exact ⟨fun h => codificaClausula_injetiva h, fun h => congrArg codificaClausula h⟩

/-- A igualdade, como palavras, da cabeça da fórmula com a cláusula esperada do estado escolhido
serve; é definida em todo estado, sem opção. -/
theorem a_igualdade_das_palavras_serve :
    SinalDeIgualdadeServe
      (fun s : EstadoPomboSerial => decide (cabecaTotal s = clausulaEsperadaEscolhida s)) := by
  intro s _ hpow C rest hr
  show decide (cabecaTotal s = clausulaEsperadaEscolhida s) = true ↔ _
  have hcab : cabecaTotal s = codificaClausula C := by
    simp [cabecaTotal, hr]
  rw [decide_eq_true_iff, clausulaEsperadaEscolhida_real hpow, hcab]
  exact ⟨fun h => codificaClausula_injetiva h, fun h => congrArg codificaClausula h⟩

/-- O teste `sinalPositivo` lê o bit do sinal. -/
theorem sinalPositivo_sinal (b : Bool) : sinalPositivo (sinal b) = b := by
  cases b <;> rfl

/-- A tabela do veredito na fita: seis sinais dão o símbolo do veredito. -/
def tabelaNaFita : List Simbolo → List Simbolo
  | a :: f :: v :: o :: d :: e :: _ =>
      codificaVeredito (tabelaDoVeredito (sinalPositivo a) (sinalPositivo f) (sinalPositivo v)
        (sinalPositivo o) (sinalPositivo d) (sinalPositivo e))
  | _ => [Simbolo.sep]

/-- A tabela na fita, nos seis sinais. -/
theorem tabelaNaFita_sinais (a f v o d e : Bool) :
    tabelaNaFita [sinal a, sinal f, sinal v, sinal o, sinal d, sinal e] =
      codificaVeredito (tabelaDoVeredito a f v o d e) := by
  simp [tabelaNaFita, sinalPositivo_sinal]

/-- Dadas as TM2 de tempo polinomial do veredito, do avanço e do seletor, existe a máquina do
passo. -/
theorem a_maquina_do_passo_dadas_tres_maquinas
    (V : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaVeredito vereditoPombo)
    (A : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial avancoPombo)
    (S : Turing.TM2ComputableInPolyTime codificaEscolha codificaPomboSerial escolhe) :
    Nonempty MaquinaDoPasso := by
  let V' : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => codificaVeredito (vereditoPombo s)) :=
    trocaSaida V (fun _ => rfl)
  let A' : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => codificaPomboSerial (avancoPombo s)) :=
    trocaSaida A (fun _ => rfl)
  let D₁ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par
    idFitaEstado_computaEmTempoPolinomial A'
  let D := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par V' D₁
  let D' : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaEscolha
      (fun s : EstadoPomboSerial => (vereditoPombo s, s, avancoPombo s)) :=
    trocaSaida D (fun _ => rfl)
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch D' S
  exact ⟨trocaSaida C (fun s => (congrArg codificaPomboSerial (passo_eq_aplica s)).symm)⟩

/-- Dadas as TM2 de tempo polinomial de três sinais (o fim dos pombos, a falta de orçamento e um
sinal de igualdade que serve) e a da tabela na fita, existe a TM2 do veredito. Os sinais do status,
da fórmula vazia e da disponibilidade têm máquina. -/
theorem a_maquina_do_veredito_dado_um_sinal_que_serve
    (igual : EstadoPomboSerial → Bool) (higual : SinalDeIgualdadeServe igual)
    (S₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))]))
    (S₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.global < custoCelulaPomboGlobal s.k))]))
    (S₅ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (igual s)]))
    (T : Turing.TM2ComputableInPolyTime id id tabelaNaFita) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial codificaVeredito
      vereditoPombo) := by
  obtain ⟨S₀⟩ := o_sinal_do_status_tem_maquina
  obtain ⟨S₂⟩ := o_sinal_da_formula_vazia_tem_maquina
  let S₄ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.global))]) :=
    trocaSaida disponibilidadePombo_computaEmTempoPolinomial
      (fun s => disponibilidadePombo_eq_sinal s)
  let D₄ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par S₄ S₅
  let D₃ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par S₃ D₄
  let D₂ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par S₂ D₃
  let D₁ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par S₁ D₂
  let D₀ := fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par S₀ D₁
  obtain ⟨C⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch D₀ T
  refine ⟨trocaSaida C (fun s => ?_)⟩
  simp only [Function.comp_apply, id_eq, List.cons_append, List.nil_append]
  rw [tabelaNaFita_sinais, vereditoPombo_eq_tabela_do_sinal igual higual]

/-- O mesmo com a igualdade das duas palavras no lugar do sinal. -/
theorem a_maquina_do_veredito_dadas_quatro_maquinas
    (S₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))]))
    (S₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.global < custoCelulaPomboGlobal s.k))]))
    (S₅ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial =>
        [sinal (decide (cabecaTotal s = clausulaEsperadaEscolhida s))]))
    (T : Turing.TM2ComputableInPolyTime id id tabelaNaFita) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial codificaVeredito
      vereditoPombo) :=
  a_maquina_do_veredito_dado_um_sinal_que_serve _ a_igualdade_das_palavras_serve S₁ S₃ S₅ T

/-- Dadas as seis TM2 de tempo polinomial (três sinais, a tabela na fita, o avanço e o seletor),
existe a máquina do passo. -/
theorem a_maquina_do_passo_dadas_seis_maquinas
    (S₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))]))
    (S₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.global < custoCelulaPomboGlobal s.k))]))
    (S₅ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial =>
        [sinal (decide (cabecaTotal s = clausulaEsperadaEscolhida s))]))
    (T : Turing.TM2ComputableInPolyTime id id tabelaNaFita)
    (A : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial avancoPombo)
    (S : Turing.TM2ComputableInPolyTime codificaEscolha codificaPomboSerial escolhe) :
    Nonempty MaquinaDoPasso := by
  obtain ⟨V⟩ := a_maquina_do_veredito_dadas_quatro_maquinas S₁ S₃ S₅ T
  exact a_maquina_do_passo_dadas_tres_maquinas V A S

/-- Dadas a máquina do passo, a TM2 do estado inicial e a TM2 da leitura do aceite, existe uma TM2
de tempo polinomial que leva `codificaSoFormula f` a `codificaSaida (aceitaNoLaco f)`. -/
theorem o_reconhecedor_do_pombo_dadas_tres_maquinas
    (M : MaquinaDoPasso)
    (I : Turing.TM2ComputableInPolyTime codificaSoFormula codificaPomboSerial
      estadoInicialDaFormula)
    (R : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaSaida
      (fun s : EstadoPomboSerial => statusAceita s.status)) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := by
  obtain ⟨L⟩ := iterado_computaEmTempoPolinomial M Simbolo.sep 1 codificaPomboSerial_passo_le
  obtain ⟨C₁⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch I L
  obtain ⟨C₂⟩ := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C₁ R
  exact ⟨trocaSaida C₂ (fun a => by
    simp only [Function.comp_apply, aceitaNoLaco, estadoFinalDoLaco])⟩

/-- Dadas as quatro TM2 de tempo polinomial (veredito, avanço, seletor e estado inicial), existe
uma TM2 de tempo polinomial que leva `codificaSoFormula f` a `codificaSaida (aceitaNoLaco f)`. -/
theorem o_reconhecedor_do_pombo_dadas_quatro_maquinas
    (V : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaVeredito vereditoPombo)
    (A : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial avancoPombo)
    (S : Turing.TM2ComputableInPolyTime codificaEscolha codificaPomboSerial escolhe)
    (I : Turing.TM2ComputableInPolyTime codificaSoFormula codificaPomboSerial
      estadoInicialDaFormula) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := by
  obtain ⟨M⟩ := a_maquina_do_passo_dadas_tres_maquinas V A S
  exact o_reconhecedor_do_pombo_dadas_duas_maquinas M I

/-- Dadas as sete TM2 de tempo polinomial (três sinais, a tabela na fita, o avanço, o seletor e o
estado inicial), existe uma TM2 de tempo polinomial que leva `codificaSoFormula f` a
`codificaSaida (aceitaNoLaco f)`. -/
theorem o_reconhecedor_do_pombo_dadas_sete_maquinas
    (S₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))]))
    (S₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.global < custoCelulaPomboGlobal s.k))]))
    (S₅ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial =>
        [sinal (decide (cabecaTotal s = clausulaEsperadaEscolhida s))]))
    (T : Turing.TM2ComputableInPolyTime id id tabelaNaFita)
    (A : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial avancoPombo)
    (S : Turing.TM2ComputableInPolyTime codificaEscolha codificaPomboSerial escolhe)
    (I : Turing.TM2ComputableInPolyTime codificaSoFormula codificaPomboSerial
      estadoInicialDaFormula) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := by
  obtain ⟨M⟩ := a_maquina_do_passo_dadas_seis_maquinas S₁ S₃ S₅ T A S
  exact o_reconhecedor_do_pombo_dadas_duas_maquinas M I

/-- Dadas as nove TM2 de tempo polinomial (três sinais, a tabela na fita, as três palavras do
avanço, o seletor e o valor proposto de `k`), existe uma TM2 de tempo polinomial que leva
`codificaSoFormula f` a `codificaSaida (aceitaNoLaco f)`. -/
theorem o_reconhecedor_do_pombo_dadas_nove_maquinas
    (S₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))]))
    (S₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.global < custoCelulaPomboGlobal s.k))]))
    (S₅ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial =>
        [sinal (decide (cabecaTotal s = clausulaEsperadaEscolhida s))]))
    (T : Turing.TM2ComputableInPolyTime id id tabelaNaFita)
    (W₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id orcamentoDescontado)
    (W₂ : Turing.TM2ComputableInPolyTime codificaPomboSerial id contadoresSeguintes)
    (W₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id caudaDaFormula)
    (S : Turing.TM2ComputableInPolyTime codificaEscolha codificaPomboSerial escolhe)
    (Wk : Turing.TM2ComputableInPolyTime codificaSoFormula id contadorProposto) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := by
  obtain ⟨A⟩ := a_maquina_do_avanco_dadas_tres_maquinas W₁ W₂ W₃
  obtain ⟨I⟩ := a_maquina_do_estado_inicial_dada_uma_maquina Wk
  exact o_reconhecedor_do_pombo_dadas_sete_maquinas S₁ S₃ S₅ T A S I

/-- O reconhecedor com qualquer sinal de igualdade que serve no lugar da igualdade das duas
palavras. -/
theorem o_reconhecedor_do_pombo_dado_um_sinal_que_serve
    (igual : EstadoPomboSerial → Bool) (higual : SinalDeIgualdadeServe igual)
    (S₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))]))
    (S₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.global < custoCelulaPomboGlobal s.k))]))
    (S₅ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (igual s)]))
    (T : Turing.TM2ComputableInPolyTime id id tabelaNaFita)
    (W₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id orcamentoDescontado)
    (W₂ : Turing.TM2ComputableInPolyTime codificaPomboSerial id contadoresSeguintes)
    (W₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id caudaDaFormula)
    (S : Turing.TM2ComputableInPolyTime codificaEscolha codificaPomboSerial escolhe)
    (Wk : Turing.TM2ComputableInPolyTime codificaSoFormula id contadorProposto) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := by
  obtain ⟨V⟩ := a_maquina_do_veredito_dado_um_sinal_que_serve igual higual S₁ S₃ S₅ T
  obtain ⟨A⟩ := a_maquina_do_avanco_dadas_tres_maquinas W₁ W₂ W₃
  obtain ⟨I⟩ := a_maquina_do_estado_inicial_dada_uma_maquina Wk
  exact o_reconhecedor_do_pombo_dadas_quatro_maquinas V A S I

/-- Com o sinal do bit da comparação, bastam oito TM2 de tempo polinomial: dois sinais, a tabela na
fita, três palavras do avanço, o seletor e o valor proposto de `k`. -/
theorem o_reconhecedor_do_pombo_dadas_oito_maquinas
    (S₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))]))
    (S₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.global < custoCelulaPomboGlobal s.k))]))
    (T : Turing.TM2ComputableInPolyTime id id tabelaNaFita)
    (W₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id orcamentoDescontado)
    (W₂ : Turing.TM2ComputableInPolyTime codificaPomboSerial id contadoresSeguintes)
    (W₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id caudaDaFormula)
    (S : Turing.TM2ComputableInPolyTime codificaEscolha codificaPomboSerial escolhe)
    (Wk : Turing.TM2ComputableInPolyTime codificaSoFormula id contadorProposto) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := by
  obtain ⟨S₅⟩ := o_sinal_da_comparacao_tem_maquina
  exact o_reconhecedor_do_pombo_dado_um_sinal_que_serve _ o_bit_da_comparacao_serve
    S₁ S₃ S₅ T W₁ W₂ W₃ S Wk

end OitoMaquinas

end TGLExt.OLacoDoPomboDadoOPasso
