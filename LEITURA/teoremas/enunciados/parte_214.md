<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 214 of 224 · parte 214 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_213.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_215.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.OLacoDoPomboDadoOPasso` · v421 · 152 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OLacoDoPomboDadoOPasso.lean)

> # O laço do pombo, dado o passo; o passo, dada a cauda da fórmula
>
> `passoPomboSerial : EstadoPomboSerial → EstadoPomboSerial` e `codificaPomboSerial` são os de
> `TGLExt.PomboBinarioNaFita`.
>
> ## O que se prova sem máquina
>
> * O passo ou deixa o estado igual a menos do status, que fica `pronto`, ou consome a cabeça da
>   fórmula, desconta o custo da célula e avança os contadores (`passo_formas`).
> * `passoPomboSerial s = aplicaVeredito (vereditoPombo s) s (avancoPombo s)` (`passo_eq_aplica`):
>   `vereditoPombo` decide entre ficar, ficar `pronto` com uma resposta e avançar; `avancoPombo` é o
>   avanço definido em todo estado, com subtração truncada e `List.tail`.
> * O veredito é uma tabela de seis sinais (`tabelaDoVeredito`, `vereditoPombo_eq_tabela_do_sinal`):
>   o status `andando`, `2^k ≤ q - 1`, a fórmula vazia, `global < 1 + 2k`, `2^k ≤ global` e um sinal
>   de igualdade da cabeça da fórmula com a cláusula esperada. A tabela só lê o sinal da igualdade no
>   estado `andando`, com `2^k ≤ global` e a fórmula com cabeça; fora desses estados o valor do sinal
>   é livre (`SinalDeIgualdadeServe`). Serve o bit da comparação `bitComparacaoPombo s`, que é a
>   igualdade lida da preparação opcional `preparaComparacaoPombo s`, com `false` na ausência
>   (`o_bit_da_comparacao_serve`).
> * Todo estado fica `pronto` em no máximo `|resto| + 1` passos (`pronto_em_resto_mais_um`) e em
>   `|codificaPomboSerial s| + 1` passos (`pronto_no_combustivel_da_fita`).
> * A resposta booleana de qualquer iterado é a do estado de partida (`resposta_do_iterado`), e um
>   aceite a partir do estado inicial dá `pomboCruo k = f` e `decideSAT f = false`
>   (`o_aceite_certifica_o_pombo`).
> * Com a folga `2^k + |resto|·(1 + 2k) ≤ global` (`Folga`), todo iterado tem a leitura do estado de
>   partida (`leitura_do_iterado_com_folga`). Na fórmula canônica,
>   `2^k + |pomboCruo k|·(1 + 2k) ≤ 3·|codificaSoFormula (pomboCruo k)|`
>   (`custo_canonico_le_tres_fitas`); logo todo orçamento inicial
>   `g ≥ 3·|codificaSoFormula (pomboCruo k)|` dá a folga e termina no aceite
>   (`o_pombo_canonico_e_aceito`). O orçamento uniforme cumpre essa cota
>   (`tres_fitas_le_orcamento_uniforme`).
> * `|codificaPomboSerial (passoPomboSerial s)| ≤ |codificaPomboSerial s| + 1`
>   (`codificaPomboSerial_passo_le`).
> * Com o estado inicial `estadoInicialDaFormula f` (orçamento `3·|codificaSoFormula f|`, `k` igual
>   à metade do comprimento da primeira cláusula, `q = 1`, `p = i = 0`) e
>   `|codificaPomboSerial (estadoInicialDaFormula f)| + 1` passos,
>   `aceitaNoLaco f = true ↔ ∃ k, pomboCruo k = f` (`aceitaNoLaco_eq_true_iff`), e o aceite dá
>   `decideSAT f = false` (`decideSAT_de_aceitaNoLaco`).
>
> ## O que se prova com máquina
>
> As máquinas são TM2 de tempo polinomial (`Turing.TM2ComputableInPolyTime`), por composição das
> máquinas de `TGLExt.PomboBinarioNaFita` com os laços `boundedLoop_computableInPolyTime` e
> `nestedLoop_computableInPolyTime`, a concatenação de mesma entrada
> `fixedPairSameInputConcat_computableInPolyTime` e a composição `comp_scra …

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.passo_formas` (proof elided · prova elidida)

> As duas formas do passo: só o status muda e fica `pronto`, ou a cabeça da fórmula é consumida,
> o custo da célula é descontado e os contadores avançam.

```lean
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
            status := .andando }) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.leitura_de_pronto` (proof elided · prova elidida)

> A leitura de um estado `pronto` é a resposta que ele carrega.

```lean
theorem leitura_de_pronto (s : EstadoPomboSerial) (r : Option Bool)
    (h : s.status = .pronto r) : semanticaPomboSerial s = r := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.iterado_de_pronto` (proof elided · prova elidida)

> Um estado `pronto` não muda mais.

```lean
theorem iterado_de_pronto (s : EstadoPomboSerial) (r : Option Bool)
    (h : s.status = .pronto r) (n : ℕ) : passoPomboSerial^[n] s = s := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.passo_pronto_ou_consome` (proof elided · prova elidida)

> O passo ou termina em `pronto` ou consome uma cláusula.

```lean
theorem passo_pronto_ou_consome (s : EstadoPomboSerial) :
    (∃ r, (passoPomboSerial s).status = .pronto r) ∨
      (passoPomboSerial s).resto.length + 1 = s.resto.length := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.pronto_em_resto_mais_um` (proof elided · prova elidida)

> Todo estado fica `pronto` em no máximo `|resto| + 1` passos.

```lean
theorem pronto_em_resto_mais_um : ∀ (n : ℕ) (s : EstadoPomboSerial), s.resto.length ≤ n →
    ∃ r, (passoPomboSerial^[n + 1] s).status = .pronto r := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.resposta_do_iterado` (proof elided · prova elidida)

> A resposta booleana de um iterado é a do estado de partida.

```lean
theorem resposta_do_iterado (n : ℕ) : ∀ (s : EstadoPomboSerial) (b : Bool),
    semanticaPomboSerial (passoPomboSerial^[n] s) = some b →
      semanticaPomboSerial s = some b := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_aceite_certifica_o_pombo` (proof elided · prova elidida)

> Um aceite a partir do estado inicial dá a fórmula canônica, que não tem atribuição.

```lean
theorem o_aceite_certifica_o_pombo {global k n : ℕ} {f : FormulaCrua}
    (h : (passoPomboSerial^[n] (estadoPomboSerialInicial global k f)).status =
      .pronto (some true)) :
    pomboCruo k = f ∧ decideSAT f = false := …
```

**inductive** `TGLExt.OLacoDoPomboDadoOPasso.VereditoPombo`

> O veredito do passo: o estado fica como está, fica `pronto` com a resposta `r`, ou avança.

```lean
inductive VereditoPombo : Type
  | fica
  | pronto (r : Option Bool)
  | avanca
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.vereditoPombo`

> O veredito de um estado: os testes de `passoPomboSerial`, com a saturação da casa escrita como
> `¬ 2 ^ s.k ≤ s.global`.

```lean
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
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.avancoPombo`

> O avanço, definido em todo estado: desconta o custo da célula (subtração truncada), avança os
> contadores e retira a cabeça da fórmula (`List.tail`).

```lean
def avancoPombo (s : EstadoPomboSerial) : EstadoPomboSerial :=
  { global := s.global - custoCelulaPomboGlobal s.k
    k := s.k
    q := (proximoEstadoPomboNumerico s.k s.q s.p s.i).1
    p := (proximoEstadoPomboNumerico s.k s.q s.p s.i).2.1
    i := (proximoEstadoPomboNumerico s.k s.q s.p s.i).2.2
    resto := s.resto.tail
    status := .andando }
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.aplicaVeredito`

> A aplicação do veredito ao estado `s` e ao seu avanço `a`.

```lean
def aplicaVeredito : VereditoPombo → EstadoPomboSerial → EstadoPomboSerial → EstadoPomboSerial
  | .fica, s, _ => s
  | .pronto r, s, _ => { s with status := .pronto r }
  | .avanca, _, a => a
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.casaNumericaLimitada_none_de_estouro` (proof elided · prova elidida)

> Sem `2 ^ k ≤ B`, a casa limitada satura.

```lean
theorem casaNumericaLimitada_none_de_estouro {k B i : ℕ} (h : ¬ 2 ^ k ≤ B) :
    casaNumericaLimitada k B i = none := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.passo_eq_aplica` (proof elided · prova elidida)

> O passo é o veredito aplicado ao estado e ao avanço.

```lean
theorem passo_eq_aplica (s : EstadoPomboSerial) :
    passoPomboSerial s = aplicaVeredito (vereditoPombo s) s (avancoPombo s) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.statusAndando`

> O status `andando` como bit.

```lean
def statusAndando : StatusPomboSerial → Bool
  | .andando => true
  | .pronto _ => false
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.tabelaDoVeredito`

> A tabela do veredito em seis sinais: o status `andando`, o fim dos pombos, a fórmula vazia, a
> falta de orçamento, a potência dentro do orçamento e a igualdade da cabeça com a cláusula
> esperada.

```lean
def tabelaDoVeredito (andando fim vazia semOrcamento disponivel igual : Bool) : VereditoPombo :=
  if andando then
    if fim then .pronto (some vazia)
    else if vazia then .pronto (some false)
    else if semOrcamento then .pronto none
    else if disponivel then (if igual then .avanca else .pronto (some false))
    else .pronto none
  else .fica
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fim_dos_pombos_iff` (proof elided · prova elidida)

> `2 ^ k + 1 ≤ q` é `2 ^ k ≤ q - 1`, com a subtração truncada.

```lean
theorem fim_dos_pombos_iff (k q : ℕ) : 2 ^ k + 1 ≤ q ↔ 2 ^ k ≤ q - 1 := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.vereditoPombo_eq_tabela` (proof elided · prova elidida)

> O veredito é a tabela dos seis sinais. O sinal da igualdade só é lido no estado `andando`, com
> a potência dentro do orçamento e a fórmula com cabeça; fora disso o seu valor é livre.

```lean
theorem vereditoPombo_eq_tabela (s : EstadoPomboSerial) (igual : Bool)
    (h : s.status = .andando → 2 ^ s.k ≤ s.global → ∀ C rest, s.resto = C :: rest →
      (igual = true ↔ C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))) :
    vereditoPombo s =
      tabelaDoVeredito (statusAndando s.status) (decide (2 ^ s.k + 1 ≤ s.q))
        (decide (s.resto = [])) (decide (s.global < custoCelulaPomboGlobal s.k))
        (decide (2 ^ s.k ≤ s.global)) igual := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.SinalDeIgualdadeServe`

> Um sinal de igualdade serve à tabela quando, no estado `andando`, com `2 ^ k ≤ global` e a
> fórmula com cabeça `C`, vale `true` exatamente se `C` é a cláusula esperada. Nos outros estados o
> valor é livre.

```lean
def SinalDeIgualdadeServe (igual : EstadoPomboSerial → Bool) : Prop :=
  ∀ s : EstadoPomboSerial, s.status = .andando → 2 ^ s.k ≤ s.global →
    ∀ C rest, s.resto = C :: rest →
      (igual s = true ↔ C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.vereditoPombo_eq_tabela_do_sinal` (proof elided · prova elidida)

> O veredito pela tabela, com qualquer sinal de igualdade que serve.

```lean
theorem vereditoPombo_eq_tabela_do_sinal (igual : EstadoPomboSerial → Bool)
    (higual : SinalDeIgualdadeServe igual) (s : EstadoPomboSerial) :
    vereditoPombo s =
      tabelaDoVeredito (statusAndando s.status) (decide (2 ^ s.k ≤ s.q - 1))
        (decide (s.resto = [])) (decide (s.global < custoCelulaPomboGlobal s.k))
        (decide (2 ^ s.k ≤ s.global)) (igual s) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_bit_da_comparacao_serve` (proof elided · prova elidida)

> O bit da comparação `bitComparacaoPombo`, a igualdade lida da preparação opcional com `false`
> na ausência, serve: onde a preparação é `none`, a tabela não lê o sinal.

```lean
theorem o_bit_da_comparacao_serve : SinalDeIgualdadeServe bitComparacaoPombo := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.sinal`

> O sinal de um bit: `um` ou `zero`.

```lean
def sinal (b : Bool) : Simbolo := if b then Simbolo.um else Simbolo.zero
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.sinal_do_status` (proof elided · prova elidida)

> O sinal do status, lido do status codificado: inverte os dois símbolos e testa se o primeiro
> é `um`.

```lean
theorem sinal_do_status (st : StatusPomboSerial) :
    primeiroSinal sinalPositivo Simbolo.zero (codificaStatusPombo st).reverse =
      [sinal (statusAndando st)] := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.ehFimF`

> O teste do símbolo `fimF`.

```lean
def ehFimF : Simbolo → Bool
  | .fimF => true
  | _ => false
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.sinal_da_formula_vazia` (proof elided · prova elidida)

> O sinal da fórmula vazia: o primeiro símbolo da fita da fórmula é `fimF` se e só se a fórmula
> é vazia.

```lean
theorem sinal_da_formula_vazia (f : FormulaCrua) :
    primeiroSinal ehFimF Simbolo.zero (codificaSoFormula f) = [sinal (decide (f = []))] := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.disponibilidadePombo_eq_sinal` (proof elided · prova elidida)

> A disponibilidade da casa é o sinal de `2 ^ s.k ≤ s.global`.

```lean
theorem disponibilidadePombo_eq_sinal (s : EstadoPomboSerial) :
    disponibilidadePombo s = [sinal (decide (2 ^ s.k ≤ s.global))] := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.Folga`

> Folga do orçamento: a potência e o custo das cláusulas que restam cabem no orçamento.

```lean
def Folga (s : EstadoPomboSerial) : Prop :=
  2 ^ s.k + s.resto.length * custoCelulaPomboGlobal s.k ≤ s.global
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.potencia_le_de_folga` (proof elided · prova elidida)

> Com folga, a potência cabe no orçamento.

```lean
theorem potencia_le_de_folga {s : EstadoPomboSerial} (hF : Folga s) : 2 ^ s.k ≤ s.global := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.folga_passo` (proof elided · prova elidida)

> O passo preserva a folga.

```lean
theorem folga_passo (s : EstadoPomboSerial) (hF : Folga s) : Folga (passoPomboSerial s) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.leitura_do_iterado_com_folga` (proof elided · prova elidida)

> Com folga, a leitura de todo iterado é a do estado de partida.

```lean
theorem leitura_do_iterado_com_folga (n : ℕ) : ∀ (s : EstadoPomboSerial), Folga s →
    semanticaPomboSerial (passoPomboSerial^[n] s) = semanticaPomboSerial s := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.orcamentoPomboNumerico_eq` (proof elided · prova elidida)

> O orçamento numérico da fórmula canônica é o custo de todas as suas cláusulas.

```lean
theorem orcamentoPomboNumerico_eq (k : ℕ) :
    orcamentoPomboNumerico k = (pomboCruo k).length * custoCelulaPomboGlobal k := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.custo_canonico_le_tres_fitas` (proof elided · prova elidida)

> Na fórmula canônica, a potência e o custo de todas as cláusulas cabem em três fitas.

```lean
theorem custo_canonico_le_tres_fitas (k : ℕ) :
    2 ^ k + (pomboCruo k).length * custoCelulaPomboGlobal k ≤
      3 * (codificaSoFormula (pomboCruo k)).length := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.folga_inicial_canonica` (proof elided · prova elidida)

> Todo orçamento de pelo menos três fitas dá folga ao estado inicial da fórmula canônica.

```lean
theorem folga_inicial_canonica (k g : ℕ)
    (hg : 3 * (codificaSoFormula (pomboCruo k)).length ≤ g) :
    Folga (estadoPomboSerialInicial g k (pomboCruo k)) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.leitura_inicial_canonica` (proof elided · prova elidida)

> Com orçamento de pelo menos três fitas, a leitura do estado inicial canônico é o aceite.

```lean
theorem leitura_inicial_canonica (k g : ℕ)
    (hg : 3 * (codificaSoFormula (pomboCruo k)).length ≤ g) :
    semanticaPomboSerial (estadoPomboSerialInicial g k (pomboCruo k)) = some true := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_pombo_canonico_e_aceito` (proof elided · prova elidida)

> A fórmula canônica, com orçamento de pelo menos três fitas, termina no aceite.

```lean
theorem o_pombo_canonico_e_aceito (k g n : ℕ)
    (hg : 3 * (codificaSoFormula (pomboCruo k)).length ≤ g) (hn : (pomboCruo k).length ≤ n) :
    (passoPomboSerial^[n + 1] (estadoPomboSerialInicial g k (pomboCruo k))).status =
      .pronto (some true) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.tres_fitas_le_orcamento_uniforme` (proof elided · prova elidida)

> O orçamento uniforme tem pelo menos três fitas.

```lean
theorem tres_fitas_le_orcamento_uniforme (f : FormulaCrua) :
    3 * (codificaSoFormula f).length ≤ orcamentoUniformePombo f := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.comprimento_le_fita` (proof elided · prova elidida)

> O número de cláusulas não passa do comprimento da fita da fórmula.

```lean
theorem comprimento_le_fita (f : FormulaCrua) : f.length ≤ (codificaSoFormula f).length := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.codificaSoFormula_cons_length` (proof elided · prova elidida)

> A fita de uma fórmula com cabeça é a fita da cabeça seguida da fita da cauda.

```lean
theorem codificaSoFormula_cons_length (C : List (ℕ × Bool)) (rest : FormulaCrua) :
    (codificaSoFormula (C :: rest)).length =
      (codificaClausula C).length + (codificaSoFormula rest).length := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.codificaPomboSerial_length` (proof elided · prova elidida)

> O comprimento da fita do estado: os cinco contadores, a fórmula e o status.

```lean
theorem codificaPomboSerial_length (s : EstadoPomboSerial) :
    (codificaPomboSerial s).length =
      s.global + s.k + s.q + s.p + s.i + (codificaSoFormula s.resto).length + 7 := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.proximo_soma_le` (proof elided · prova elidida)

> O avanço dos contadores soma no máximo um.

```lean
theorem proximo_soma_le (k q p i : ℕ) :
    (proximoEstadoPomboNumerico k q p i).1 + (proximoEstadoPomboNumerico k q p i).2.1 +
      (proximoEstadoPomboNumerico k q p i).2.2 ≤ q + p + i + 1 := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.codificaPomboSerial_passo_le` (proof elided · prova elidida)

> O passo aumenta a fita do estado em no máximo um símbolo.

```lean
theorem codificaPomboSerial_passo_le (s : EstadoPomboSerial) :
    (codificaPomboSerial (passoPomboSerial s)).length ≤ (codificaPomboSerial s).length + 1 := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.resto_le_fita` (proof elided · prova elidida)

> O número de cláusulas que restam não passa do comprimento da fita do estado.

```lean
theorem resto_le_fita (s : EstadoPomboSerial) :
    s.resto.length ≤ (codificaPomboSerial s).length := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.pronto_no_combustivel_da_fita` (proof elided · prova elidida)

> Com `|codificaPomboSerial s|` passos e mais um, o estado está `pronto`.

```lean
theorem pronto_no_combustivel_da_fita (s : EstadoPomboSerial) :
    ∃ r, (passoPomboSerial^[(codificaPomboSerial s).length + 1] s).status = .pronto r := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.statusAceita`

> O status de aceite: `pronto (some true)`.

```lean
def statusAceita : StatusPomboSerial → Bool
  | .pronto (some true) => true
  | _ => false
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.statusAceita_eq_true_iff` (proof elided · prova elidida)

> `statusAceita st = true` se e só se `st = .pronto (some true)`.

```lean
theorem statusAceita_eq_true_iff (st : StatusPomboSerial) :
    statusAceita st = true ↔ st = .pronto (some true) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.orcamentoLinear`

> Orçamento linear: três vezes o comprimento da fita da fórmula.

```lean
def orcamentoLinear (f : FormulaCrua) : ℕ := 3 * (codificaSoFormula f).length
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.estadoInicialDaFormula`

> O estado inicial que a fórmula determina: orçamento linear, `k` igual à metade do comprimento
> da primeira cláusula (`0` na fórmula vazia), `q = 1`, `p = i = 0`, a fórmula inteira e o status
> `andando`.

```lean
def estadoInicialDaFormula (f : FormulaCrua) : EstadoPomboSerial :=
  estadoPomboSerialInicial (orcamentoLinear f) (candidatoK f) f
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.estadoFinalDoLaco`

> O estado depois de `|codificaPomboSerial (estadoInicialDaFormula f)| + 1` passos.

```lean
def estadoFinalDoLaco (f : FormulaCrua) : EstadoPomboSerial :=
  passoPomboSerial^[(codificaPomboSerial (estadoInicialDaFormula f)).length + 1]
    (estadoInicialDaFormula f)
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.aceitaNoLaco`

> O bit do laço: o estado final está no aceite.

```lean
def aceitaNoLaco (f : FormulaCrua) : Bool := statusAceita (estadoFinalDoLaco f).status
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.aceitaNoLaco_eq_true_iff` (proof elided · prova elidida)

> O laço aceita exatamente as fórmulas canônicas.

```lean
theorem aceitaNoLaco_eq_true_iff (f : FormulaCrua) :
    aceitaNoLaco f = true ↔ ∃ k, pomboCruo k = f := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.decideSAT_de_aceitaNoLaco` (proof elided · prova elidida)

> Quando o laço aceita, o bit clássico é `false`.

```lean
theorem decideSAT_de_aceitaNoLaco {f : FormulaCrua} (h : aceitaNoLaco f = true) :
    decideSAT f = false := …
```

**abbrev** `TGLExt.OLacoDoPomboDadoOPasso.MaquinaDoPasso`

> A máquina do passo: TM2 em tempo polinomial que computa `passoPomboSerial`, com
> `codificaPomboSerial` na entrada e na saída.

```lean
abbrev MaquinaDoPasso := MaquinaDaRodada codificaPomboSerial passoPomboSerial
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.laco_do_pombo_run`

> Dada a máquina do passo, o controlador, com `n` marcas e a fita de `s`, para com a fita de
> `passoPomboSerial^[n + 1] s` na saída em no máximo `relogio M n s` passos.

```lean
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
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.relogio_do_pombo_le` (proof elided · prova elidida)

> Com no máximo `|codificaPomboSerial s|` marcas, o relógio do laço é limitado pelo polinômio
> `limite M` em `2·|codificaPomboSerial s|`.

```lean
theorem relogio_do_pombo_le (M : MaquinaDoPasso) (n : ℕ) (s : EstadoPomboSerial)
    (hn : n ≤ (codificaPomboSerial s).length) :
    relogio M n s ≤ (limite M).eval ((1 + 1) * (codificaPomboSerial s).length) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.trocaSaida`

> Troca a codificação da saída quando as palavras de saída coincidem.

```lean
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
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.ehLitT`

> O teste do símbolo `litT`.

```lean
def ehLitT : Simbolo → Bool
  | .litT => true
  | _ => false
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.bitDoSinal`

> O bit de um sinal: `um ↦ [true]`, os outros símbolos `↦ [false]`.

```lean
def bitDoSinal : Simbolo → List Bool
  | .um => [true]
  | _ => [false]
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.corpoDoBit`

> O corpo local que troca cada sinal pelo seu bit.

```lean
def corpoDoBit : LoopBody Simbolo Bool where
  emit := bitDoSinal
  cost _ := 1
  emit_length_le_cost := by
    intro x
    cases x <;> exact Nat.le_refl 1
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.leitura_do_status` (proof elided · prova elidida)

> O bit do aceite lido do status codificado: inverte os dois símbolos, testa se o primeiro é
> `litT` e troca o sinal pelo bit.

```lean
theorem leitura_do_status (st : StatusPomboSerial) :
    (primeiroSinal ehLitT Simbolo.zero (codificaStatusPombo st).reverse).flatMap bitDoSinal =
      codificaSaida (statusAceita st) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_leitura_do_aceite_tem_maquina` (proof elided · prova elidida)

> A leitura do aceite tem TM2 de tempo polinomial: com entrada `codificaPomboSerial s`, escreve
> `codificaSaida (statusAceita s.status)`.

```lean
theorem a_leitura_do_aceite_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial codificaSaida
      (fun s : EstadoPomboSerial => statusAceita s.status)) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_sinal_do_status_tem_maquina` (proof elided · prova elidida)

> O sinal do status tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`.

```lean
theorem o_sinal_do_status_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (statusAndando s.status)])) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_sinal_da_formula_vazia_tem_maquina` (proof elided · prova elidida)

> O sinal da fórmula vazia tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`.

```lean
theorem o_sinal_da_formula_vazia_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.resto = []))])) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.corpoDoSinal`

> O corpo local que troca cada bit pelo seu sinal.

```lean
def corpoDoSinal : LoopBody Bool Simbolo where
  emit b := [sinal b]
  cost _ := 1
  emit_length_le_cost _ := Nat.le_refl 1
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_sinal_da_comparacao_tem_maquina` (proof elided · prova elidida)

> O sinal do bit da comparação tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`:
> a TM2 do bit composta com a troca do bit pelo sinal.

```lean
theorem o_sinal_da_comparacao_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (bitComparacaoPombo s)])) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.trocaEntrada`

> A entrada de uma TM2 sobre listas, lida por uma codificação.

```lean
noncomputable def trocaEntrada {α β Γ Δ : Type} {eb : β → List Δ} {g : List Γ → β}
    (C : Turing.TM2ComputableInPolyTime (id : List Γ → List Γ) eb g) (ea : α → List Γ) :
    Turing.TM2ComputableInPolyTime ea eb (fun a : α => g (ea a)) where
  tm := C.tm
  inputAlphabet := C.inputAlphabet
  outputAlphabet := C.outputAlphabet
  time := C.time
  outputsFun a := C.outputsFun (ea a)
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.idFitaFormula`

> A cópia da fita da fórmula.

```lean
noncomputable def idFitaFormula :
    Turing.TM2ComputableInPolyTime codificaSoFormula id
      (fun f : FormulaCrua => codificaSoFormula f) :=
  trocaEntrada (scanCopy_computableInPolyTime (Γ := Simbolo)) codificaSoFormula
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.primeiroSinal_constante` (proof elided · prova elidida)

> O detector do primeiro símbolo com o teste constante `false` escreve sempre `[zero]`.

```lean
theorem primeiroSinal_constante {Γ : Type} (w : List Γ) :
    primeiroSinal (fun _ : Γ => false) Simbolo.zero w = [Simbolo.zero] := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.corpoConstante`

> O corpo local que troca cada símbolo por uma palavra fixa.

```lean
def corpoConstante (w : List Simbolo) : LoopBody Simbolo Simbolo where
  emit _ := w
  cost _ := w.length
  emit_length_le_cost _ := Nat.le_refl _
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_constante_tem_maquina` (proof elided · prova elidida)

> Dada a TM2 que copia a fita de uma codificação, toda palavra fixa tem TM2 de tempo polinomial
> com essa fita na entrada.

```lean
theorem a_constante_tem_maquina {α : Type} {ea : α → List Simbolo}
    (I : Turing.TM2ComputableInPolyTime ea id (fun a : α => ea a)) (w : List Simbolo) :
    Nonempty (Turing.TM2ComputableInPolyTime ea id (fun _ : α => w)) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.orcamentoDescontado`

> O orçamento descontado na fita: `global - (1 + 2k)` marcas e o separador.

```lean
def orcamentoDescontado (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (s.global - custoCelulaPomboGlobal s.k)
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.contadoresSeguintes`

> Os três contadores seguintes na fita, cada um com o seu separador.

```lean
def contadoresSeguintes (s : EstadoPomboSerial) : List Simbolo :=
  codificaContadorPombo (proximoEstadoPomboNumerico s.k s.q s.p s.i).1 ++
    (codificaContadorPombo (proximoEstadoPomboNumerico s.k s.q s.p s.i).2.1 ++
      codificaContadorPombo (proximoEstadoPomboNumerico s.k s.q s.p s.i).2.2)
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.caudaDaFormula`

> A fita da cauda da fórmula.

```lean
def caudaDaFormula (s : EstadoPomboSerial) : List Simbolo := codificaSoFormula s.resto.tail
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.contador_k_eq` (proof elided · prova elidida)

> O contador `k` do estado na fita, com o separador.

```lean
theorem contador_k_eq (s : EstadoPomboSerial) :
    projetaContadorPombo 1 s ++ [Simbolo.sep] = codificaContadorPombo s.k := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fita_do_avanco` (proof elided · prova elidida)

> A fita do avanço em cinco palavras: o orçamento descontado, o contador `k`, os três contadores
> seguintes, a cauda da fórmula e o status `andando`.

```lean
theorem fita_do_avanco (s : EstadoPomboSerial) :
    codificaPomboSerial (avancoPombo s) =
      orcamentoDescontado s ++ ((projetaContadorPombo 1 s ++ [Simbolo.sep]) ++
        (contadoresSeguintes s ++ (caudaDaFormula s ++ [Simbolo.um, Simbolo.um]))) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_maquina_do_avanco_dadas_tres_maquinas` (proof elided · prova elidida)

> Dadas as TM2 de tempo polinomial de três palavras (o orçamento descontado, os três contadores
> seguintes e a cauda da fórmula), existe a TM2 do avanço.

```lean
theorem a_maquina_do_avanco_dadas_tres_maquinas
    (W₁ : Turing.TM2ComputableInPolyTime codificaPomboSerial id orcamentoDescontado)
    (W₂ : Turing.TM2ComputableInPolyTime codificaPomboSerial id contadoresSeguintes)
    (W₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id caudaDaFormula) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial
      avancoPombo) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.corpoTriplo`

> O corpo local que escreve três marcas por símbolo.

```lean
def corpoTriplo : LoopBody Simbolo Simbolo where
  emit _ := [Simbolo.tick, Simbolo.tick, Simbolo.tick]
  cost _ := 3
  emit_length_le_cost _ := Nat.le_refl _
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.flatMap_triplo` (proof elided · prova elidida)

> Três marcas por símbolo são `3·|w|` marcas.

```lean
theorem flatMap_triplo (w : List Simbolo) :
    w.flatMap corpoTriplo.emit = List.replicate (3 * w.length) Simbolo.tick := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.contadorProposto`

> O valor proposto de `k` na fita, com o separador: a metade do comprimento da primeira
> cláusula.

```lean
def contadorProposto (f : FormulaCrua) : List Simbolo := codificaContadorPombo (candidatoK f)
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fita_do_estado_inicial` (proof elided · prova elidida)

> A fita do estado inicial em cinco palavras: o orçamento linear, o valor proposto de `k`, os
> contadores `q = 1`, `p = 0` e `i = 0`, a fita da fórmula e o status `andando`.

```lean
theorem fita_do_estado_inicial (f : FormulaCrua) :
    codificaPomboSerial (estadoInicialDaFormula f) =
      ((codificaSoFormula f).flatMap corpoTriplo.emit ++ [Simbolo.sep]) ++
        (contadorProposto f ++
          ([Simbolo.tick, Simbolo.sep, Simbolo.sep, Simbolo.sep] ++
            (codificaSoFormula f ++ [Simbolo.um, Simbolo.um]))) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_maquina_do_estado_inicial_dada_uma_maquina` (proof elided · prova elidida)

> Dada a TM2 de tempo polinomial do valor proposto de `k`, existe a TM2 do estado inicial.

```lean
theorem a_maquina_do_estado_inicial_dada_uma_maquina
    (Wk : Turing.TM2ComputableInPolyTime codificaSoFormula id contadorProposto) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaPomboSerial
      estadoInicialDaFormula) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_reconhecedor_do_pombo_dadas_duas_maquinas` (proof elided · prova elidida)

> Dadas a máquina do passo e a TM2 do estado inicial, existe uma TM2 de tempo polinomial que
> leva `codificaSoFormula f` a `codificaSaida (aceitaNoLaco f)`: o estado inicial, o laço de
> `|codificaPomboSerial (estadoInicialDaFormula f)| + 1` iterações e a leitura do aceite.

```lean
theorem o_reconhecedor_do_pombo_dadas_duas_maquinas
    (M : MaquinaDoPasso)
    (I : Turing.TM2ComputableInPolyTime codificaSoFormula codificaPomboSerial
      estadoInicialDaFormula) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.orcamentoDescontado_eq` (proof elided · prova elidida)

> O contador `global` do estado descontado, com o separador, é o orçamento descontado.

```lean
theorem orcamentoDescontado_eq (s : EstadoPomboSerial) :
    projetaContadorPombo 0 (descontaGlobalPombo s) ++ [Simbolo.sep] = orcamentoDescontado s := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_orcamento_descontado_tem_maquina` (proof elided · prova elidida)

> O orçamento descontado tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`: a TM2 do
> desconto composta com a projeção do contador `global`, e o separador.

```lean
theorem o_orcamento_descontado_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id orcamentoDescontado) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.maisUmNoOrcamento`

> O estado com uma marca a mais no orçamento.

```lean
def maisUmNoOrcamento (s : EstadoPomboSerial) : EstadoPomboSerial :=
  { s with global := s.global + 1 }
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fita_de_maisUmNoOrcamento` (proof elided · prova elidida)

> A fita do estado com uma marca a mais no orçamento é uma marca e a fita do estado.

```lean
theorem fita_de_maisUmNoOrcamento (s : EstadoPomboSerial) :
    [Simbolo.tick] ++ codificaPomboSerial s = codificaPomboSerial (maisUmNoOrcamento s) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.sinal_da_falta_de_orcamento` (proof elided · prova elidida)

> O sinal da falta de orçamento: `(global + 1) - (1 + 2k)` é zero se e só se
> `global < 1 + 2k`.

```lean
theorem sinal_da_falta_de_orcamento (s : EstadoPomboSerial) :
    primeiroSinal (fun _ : Simbolo => false) Simbolo.um
        (projetaContadorPombo 0 (descontaGlobalPombo (maisUmNoOrcamento s))) =
      [sinal (decide (s.global < custoCelulaPomboGlobal s.k))] := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_sinal_da_falta_de_orcamento_tem_maquina` (proof elided · prova elidida)

> O sinal da falta de orçamento tem TM2 de tempo polinomial com entrada
> `codificaPomboSerial s`.

```lean
theorem o_sinal_da_falta_de_orcamento_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial =>
        [sinal (decide (s.global < custoCelulaPomboGlobal s.k))])) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.fechoNulo`

> A palavra fixa que fecha a fita de um estado com `k`, `q`, `p` e `i` nulos, a fórmula vazia e o
> status `andando`, depois do contador `global`.

```lean
def fechoNulo : List Simbolo :=
  [Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.fimF, Simbolo.sep,
    Simbolo.um, Simbolo.um]
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.fechoDepoisDeK`

> A palavra fixa que fecha a fita de um estado com `q`, `p` e `i` nulos, a fórmula vazia e o
> status `andando`, depois do contador `k`.

```lean
def fechoDepoisDeK : List Simbolo :=
  [Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.sep, Simbolo.fimF, Simbolo.sep, Simbolo.um,
    Simbolo.um]
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.estadoDeQ`

> O estado auxiliar com `global := q` e `k := 0`.

```lean
def estadoDeQ (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨s.q, 0, 0, 0, 0, [], .andando⟩
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fita_de_estadoDeQ` (proof elided · prova elidida)

> A fita do estado auxiliar: o contador `q` e a palavra fixa.

```lean
theorem fita_de_estadoDeQ (s : EstadoPomboSerial) :
    projetaContadorPombo 2 s ++ fechoNulo = codificaPomboSerial (estadoDeQ s) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.estadoDoFim`

> O estado com `global := q - 1` e o `k` do estado: a sua disponibilidade é o fim dos pombos.

```lean
def estadoDoFim (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨s.q - 1, s.k, 0, 0, 0, [], .andando⟩
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fita_de_estadoDoFim` (proof elided · prova elidida)

> A fita do estado do fim: `q - 1` marcas, tiradas pelo desconto do estado auxiliar, o separador,
> o contador `k` e a palavra fixa.

```lean
theorem fita_de_estadoDoFim (s : EstadoPomboSerial) :
    projetaContadorPombo 0 (descontaGlobalPombo (estadoDeQ s)) ++
        ([Simbolo.sep] ++ (projetaContadorPombo 1 s ++ fechoDepoisDeK)) =
      codificaPomboSerial (estadoDoFim s) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_sinal_do_fim_dos_pombos_tem_maquina` (proof elided · prova elidida)

> O sinal do fim dos pombos tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`.

```lean
theorem o_sinal_do_fim_dos_pombos_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (2 ^ s.k ≤ s.q - 1))])) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.junta`

> A concatenação de duas TM2 com a mesma entrada, no alfabeto `Simbolo`.

```lean
noncomputable def junta {α : Type} {ea : α → List Simbolo} {X Y : α → List Simbolo}
    (MX : Turing.TM2ComputableInPolyTime ea id X) (MY : Turing.TM2ComputableInPolyTime ea id Y) :
    Turing.TM2ComputableInPolyTime ea id (fun a : α => X a ++ Y a) :=
  fixedPairSameInputConcat_computableInPolyTime
    simboloClausulaPar simboloClausulaDePar simboloClausulaDePar_par MX MY
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.chaveDoSinal`

> A chave de um sinal: `none` no sinal `um`, a palavra vazia nos outros símbolos.

```lean
def chaveDoSinal : Simbolo → List (Option Simbolo)
  | .um => [none]
  | _ => []
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.corpoDaChave`

> O corpo local que troca o sinal pela chave.

```lean
def corpoDaChave : LoopBody Simbolo (Option Simbolo) where
  emit := chaveDoSinal
  cost _ := 1
  emit_length_le_cost := by
    intro x
    cases x <;> decide
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.corpoSome`

> O corpo local que põe cada símbolo dentro de `some`.

```lean
def corpoSome : LoopBody Simbolo (Option Simbolo) where
  emit x := [some x]
  cost _ := 1
  emit_length_le_cost _ := Nat.le_refl 1
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.escritaDaMascara`

> A escrita da máscara num par de símbolos: o par (`none`, `some x`) escreve `x`; os outros
> pares não escrevem.

```lean
def escritaDaMascara : Option Simbolo × Option Simbolo → List Simbolo
  | (none, some x) => [x]
  | _ => []
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.corpoDaMascara`

> O corpo do laço aninhado da máscara.

```lean
def corpoDaMascara : LoopBody (Option Simbolo × Option Simbolo) Simbolo where
  emit := escritaDaMascara
  cost _ := 1
  emit_length_le_cost := by
    rintro ⟨a, b⟩
    cases a <;> cases b <;> simp [escritaDaMascara]
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.flatMap_nulo` (proof elided · prova elidida)

> Um `flatMap` de palavras vazias é vazio.

```lean
theorem flatMap_nulo {α β : Type} (L : List α) (f : α → List β) (h : ∀ a ∈ L, f a = []) :
    L.flatMap f = [] := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.flatMap_some` (proof elided · prova elidida)

> Cada símbolo dentro de `some`, em toda a palavra.

```lean
theorem flatMap_some (w : List Simbolo) : w.flatMap corpoSome.emit = w.map some := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.linha_de_none` (proof elided · prova elidida)

> A linha da chave: diante de `none`, a palavra dentro de `some` é escrita inteira.

```lean
theorem linha_de_none (X : List Simbolo) :
    (X.map some).flatMap (fun inner => corpoDaMascara.emit (none, inner)) = X := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.mascara_saida` (proof elided · prova elidida)

> A saída do laço aninhado da máscara: com a chave na frente, a palavra; sem a chave, a palavra
> vazia.

```lean
theorem mascara_saida (b : Bool) (X : List Simbolo) :
    nestedLoopOutput corpoDaMascara ((if b then [none] else []) ++ X.map some) =
      if b then X else [] := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_mascara_tem_maquina` (proof elided · prova elidida)

> A máscara: dadas a TM2 do sinal de `b` e a TM2 de uma palavra, com a mesma entrada, existe a
> TM2 que escreve a palavra quando `b` e a palavra vazia quando não.

```lean
theorem a_mascara_tem_maquina {α : Type} {ea : α → List Simbolo} {b : α → Bool}
    {X : α → List Simbolo}
    (B : Turing.TM2ComputableInPolyTime ea id (fun a : α => [sinal (b a)]))
    (M : Turing.TM2ComputableInPolyTime ea id X) :
    Nonempty (Turing.TM2ComputableInPolyTime ea id (fun a : α => if b a then X a else [])) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.corpoDaNegacao`

> O corpo local que nega um sinal.

```lean
def corpoDaNegacao : LoopBody Simbolo Simbolo where
  emit x := [sinal (!sinalPositivo x)]
  cost _ := 1
  emit_length_le_cost _ := Nat.le_refl 1
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_negacao_tem_maquina` (proof elided · prova elidida)

> A negação de um sinal tem TM2 de tempo polinomial com a mesma entrada.

```lean
theorem a_negacao_tem_maquina {α : Type} {ea : α → List Simbolo} {b : α → Bool}
    (B : Turing.TM2ComputableInPolyTime ea id (fun a : α => [sinal (b a)])) :
    Nonempty (Turing.TM2ComputableInPolyTime ea id (fun a : α => [sinal (!b a)])) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_escolha_tem_maquina` (proof elided · prova elidida)

> A escolha por um sinal: dadas a TM2 do sinal de `b` e as TM2 de duas palavras, com a mesma
> entrada, existe a TM2 que escreve a primeira palavra quando `b` e a segunda quando não.

```lean
theorem a_escolha_tem_maquina {α : Type} {ea : α → List Simbolo} {b : α → Bool}
    {X Y : α → List Simbolo}
    (B : Turing.TM2ComputableInPolyTime ea id (fun a : α => [sinal (b a)]))
    (MX : Turing.TM2ComputableInPolyTime ea id X)
    (MY : Turing.TM2ComputableInPolyTime ea id Y) :
    Nonempty (Turing.TM2ComputableInPolyTime ea id
      (fun a : α => if b a then X a else Y a)) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.nao_decide_le` (proof elided · prova elidida)

> A negação de `m ≤ n` é `n < m`.

```lean
theorem nao_decide_le (m n : ℕ) : (!decide (m ≤ n)) = decide (n < m) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.estadoDaCasaSeguinte`

> O estado auxiliar com `global := i + 1` e o `k` do estado: a sua disponibilidade é
> `2 ^ k ≤ i + 1`.

```lean
def estadoDaCasaSeguinte (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨s.i + 1, s.k, 0, 0, 0, [], .andando⟩
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fita_de_estadoDaCasaSeguinte` (proof elided · prova elidida)

> A fita do estado da casa seguinte.

```lean
theorem fita_de_estadoDaCasaSeguinte (s : EstadoPomboSerial) :
    [Simbolo.tick] ++ (projetaContadorPombo 4 s ++ ([Simbolo.sep] ++
        (projetaContadorPombo 1 s ++ fechoDepoisDeK))) =
      codificaPomboSerial (estadoDaCasaSeguinte s) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_sinal_da_casa_seguinte_tem_maquina` (proof elided · prova elidida)

> O sinal de `i + 1 < 2 ^ k` tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`.

```lean
theorem o_sinal_da_casa_seguinte_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.i + 1 < 2 ^ s.k))])) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.corpoDuplo`

> O corpo local que escreve duas marcas por símbolo.

```lean
def corpoDuplo : LoopBody Simbolo Simbolo where
  emit _ := [Simbolo.tick, Simbolo.tick]
  cost _ := 2
  emit_length_le_cost _ := Nat.le_refl _
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.flatMap_duplo` (proof elided · prova elidida)

> Duas marcas por marca são `2·n` marcas.

```lean
theorem flatMap_duplo (n : ℕ) :
    (List.replicate n Simbolo.tick).flatMap corpoDuplo.emit =
      List.replicate (2 * n) Simbolo.tick := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.estadoDoPomboSeguinte`

> O estado auxiliar com `global := 2q` e `k := p + 1`: o desconto dele deixa `2q - (2p + 3)`
> marcas, e há alguma se e só se `p + 1 < q`.

```lean
def estadoDoPomboSeguinte (s : EstadoPomboSerial) : EstadoPomboSerial :=
  ⟨2 * s.q, s.p + 1, 0, 0, 0, [], .andando⟩
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fita_de_estadoDoPomboSeguinte` (proof elided · prova elidida)

> A fita do estado do pombo seguinte.

```lean
theorem fita_de_estadoDoPomboSeguinte (s : EstadoPomboSerial) :
    (projetaContadorPombo 2 s).flatMap corpoDuplo.emit ++ ([Simbolo.sep] ++ ([Simbolo.tick] ++
        (projetaContadorPombo 3 s ++ fechoDepoisDeK))) =
      codificaPomboSerial (estadoDoPomboSeguinte s) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.sinal_do_pombo_seguinte` (proof elided · prova elidida)

> O sinal de `p + 1 < q`, lido do desconto do estado auxiliar.

```lean
theorem sinal_do_pombo_seguinte (s : EstadoPomboSerial) :
    primeiroSinal (fun _ : Simbolo => true) Simbolo.zero
        (projetaContadorPombo 0 (descontaGlobalPombo (estadoDoPomboSeguinte s))) =
      [sinal (decide (s.p + 1 < s.q))] := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_sinal_do_pombo_seguinte_tem_maquina` (proof elided · prova elidida)

> O sinal de `p + 1 < q` tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`.

```lean
theorem o_sinal_do_pombo_seguinte_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => [sinal (decide (s.p + 1 < s.q))])) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.seguintesNaCasa`

> Os três contadores seguintes quando a casa avança: `q`, `p` e `i + 1`.

```lean
def seguintesNaCasa (s : EstadoPomboSerial) : List Simbolo :=
  projetaContadorPombo 2 s ++ ([Simbolo.sep] ++ (projetaContadorPombo 3 s ++ ([Simbolo.sep] ++
    ([Simbolo.tick] ++ (projetaContadorPombo 4 s ++ [Simbolo.sep])))))
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.seguintesNoPombo`

> Os três contadores seguintes quando o pombo avança: `q`, `p + 1` e `0`.

```lean
def seguintesNoPombo (s : EstadoPomboSerial) : List Simbolo :=
  projetaContadorPombo 2 s ++ ([Simbolo.sep] ++ ([Simbolo.tick] ++
    (projetaContadorPombo 3 s ++ [Simbolo.sep, Simbolo.sep])))
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.seguintesNoPar`

> Os três contadores seguintes quando o par avança: `q + 1`, `0` e `0`.

```lean
def seguintesNoPar (s : EstadoPomboSerial) : List Simbolo :=
  [Simbolo.tick] ++ (projetaContadorPombo 2 s ++ [Simbolo.sep, Simbolo.sep, Simbolo.sep])
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.contadoresSeguintes_eq` (proof elided · prova elidida)

> Os três contadores seguintes são a escolha, pelos dois sinais, entre as três palavras.

```lean
theorem contadoresSeguintes_eq (s : EstadoPomboSerial) :
    (if decide (s.i + 1 < 2 ^ s.k) then seguintesNaCasa s
      else if decide (s.p + 1 < s.q) then seguintesNoPombo s else seguintesNoPar s) =
      contadoresSeguintes s := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.os_contadores_seguintes_tem_maquina` (proof elided · prova elidida)

> Os três contadores seguintes têm TM2 de tempo polinomial com entrada `codificaPomboSerial s`:
> os dois sinais, as três palavras e duas escolhas.

```lean
theorem os_contadores_seguintes_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id contadoresSeguintes) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.corpoDoEstado`

> A fita do estado sem o status: os cinco contadores, cada um com o separador, e a fita da
> fórmula.

```lean
def corpoDoEstado (s : EstadoPomboSerial) : List Simbolo :=
  projetaContadorPombo 0 s ++ ([Simbolo.sep] ++ (projetaContadorPombo 1 s ++ ([Simbolo.sep] ++
    (projetaContadorPombo 2 s ++ ([Simbolo.sep] ++ (projetaContadorPombo 3 s ++ ([Simbolo.sep] ++
      (projetaContadorPombo 4 s ++ ([Simbolo.sep] ++ projetaFormulaPombo s)))))))))
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fita_com_status` (proof elided · prova elidida)

> A fita do estado com outro status é o corpo do estado e o status codificado.

```lean
theorem fita_com_status (s : EstadoPomboSerial) (st : StatusPomboSerial) :
    corpoDoEstado s ++ codificaStatusPombo st =
      codificaPomboSerial { s with status := st } := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_corpo_do_estado_tem_maquina` (proof elided · prova elidida)

> O corpo do estado tem TM2 de tempo polinomial com entrada `codificaPomboSerial s`.

```lean
theorem o_corpo_do_estado_tem_maquina :
    Nonempty (Turing.TM2ComputableInPolyTime codificaPomboSerial id corpoDoEstado) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fita_de_pronto` (proof elided · prova elidida)

> A fita do veredito `pronto` aplicado: o corpo do estado e o status `pronto` codificado.

```lean
theorem fita_de_pronto (s a : EstadoPomboSerial) (r : Option Bool) :
    codificaPomboSerial (aplicaVeredito (.pronto r) s a) =
      corpoDoEstado s ++ codificaStatusPombo (.pronto r) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.aplica_fica` (proof elided · prova elidida)

> O veredito `fica` devolve o estado.

```lean
theorem aplica_fica (s a : EstadoPomboSerial) : aplicaVeredito .fica s a = s := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.aplica_avanca` (proof elided · prova elidida)

> O veredito `avanca` devolve o avanço.

```lean
theorem aplica_avanca (s a : EstadoPomboSerial) : aplicaVeredito .avanca s a = a := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fita_da_aplicacao` (proof elided · prova elidida)

> A fita do veredito da tabela aplicado ao estado e ao avanço, como escolhas aninhadas pelos seis
> sinais.

```lean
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
      codificaPomboSerial (aplicaVeredito (tabelaDoVeredito a f v o d e) s (avancoPombo s)) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.fitaDoPasso`

> A fita do passo, como escolhas aninhadas pelos seis sinais do estado.

```lean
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
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.fitaDoPasso_eq` (proof elided · prova elidida)

> A fita do passo é a fita de `passoPomboSerial s`.

```lean
theorem fitaDoPasso_eq (s : EstadoPomboSerial) :
    fitaDoPasso s = codificaPomboSerial (passoPomboSerial s) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_maquina_do_passo_dada_a_cauda` (proof elided · prova elidida)

> Dada a TM2 de tempo polinomial da cauda da fórmula, existe a máquina do passo: os seis sinais,
> o orçamento descontado e os três contadores seguintes têm máquina por composição, e a fita do passo
> é a escolha, pelos sinais, entre a fita do estado, o corpo do estado com um status `pronto` e a
> fita do avanço.

```lean
theorem a_maquina_do_passo_dada_a_cauda
    (W₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id caudaDaFormula) :
    Nonempty MaquinaDoPasso := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_reconhecedor_do_pombo_dadas_a_cauda_e_o_valor_proposto` (proof elided · prova elidida)

> Dadas as TM2 de tempo polinomial da cauda da fórmula e do valor proposto de `k`, existe uma TM2
> de tempo polinomial que leva `codificaSoFormula f` a `codificaSaida (aceitaNoLaco f)`.

```lean
theorem o_reconhecedor_do_pombo_dadas_a_cauda_e_o_valor_proposto
    (W₃ : Turing.TM2ComputableInPolyTime codificaPomboSerial id caudaDaFormula)
    (Wk : Turing.TM2ComputableInPolyTime codificaSoFormula id contadorProposto) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.codificaVeredito`

> O veredito num símbolo.

```lean
def codificaVeredito : VereditoPombo → List Simbolo
  | .fica => [.sep]
  | .pronto none => [.zero]
  | .pronto (some false) => [.litF]
  | .pronto (some true) => [.litT]
  | .avanca => [.um]
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.codificaEscolha`

> A entrada do seletor: o veredito, o estado e o avanço.

```lean
def codificaEscolha (x : VereditoPombo × EstadoPomboSerial × EstadoPomboSerial) : List Simbolo :=
  codificaVeredito x.1 ++ (codificaPomboSerial x.2.1 ++ codificaPomboSerial x.2.2)
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.escolhe`

> O seletor aplica o veredito ao estado e ao avanço.

```lean
def escolhe (x : VereditoPombo × EstadoPomboSerial × EstadoPomboSerial) : EstadoPomboSerial :=
  aplicaVeredito x.1 x.2.1 x.2.2
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.cabecaTotal`

> A palavra da cabeça da fórmula: a codificação da primeira cláusula, ou a palavra vazia.

```lean
def cabecaTotal (s : EstadoPomboSerial) : List Simbolo :=
  match s.resto with
  | [] => []
  | C :: _ => codificaClausula C
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.vereditoPombo_eq_tabela_das_palavras` (proof elided · prova elidida)

> O veredito pelos seis sinais definidos em todo estado; o último é a igualdade, como palavras,
> da cabeça da fórmula com a cláusula esperada do estado escolhido.

```lean
theorem vereditoPombo_eq_tabela_das_palavras (s : EstadoPomboSerial) :
    vereditoPombo s =
      tabelaDoVeredito (statusAndando s.status) (decide (2 ^ s.k ≤ s.q - 1))
        (decide (s.resto = [])) (decide (s.global < custoCelulaPomboGlobal s.k))
        (decide (2 ^ s.k ≤ s.global))
        (decide (cabecaTotal s = clausulaEsperadaEscolhida s)) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_igualdade_das_palavras_serve` (proof elided · prova elidida)

> A igualdade, como palavras, da cabeça da fórmula com a cláusula esperada do estado escolhido
> serve; é definida em todo estado, sem opção.

```lean
theorem a_igualdade_das_palavras_serve :
    SinalDeIgualdadeServe
      (fun s : EstadoPomboSerial => decide (cabecaTotal s = clausulaEsperadaEscolhida s)) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.sinalPositivo_sinal` (proof elided · prova elidida)

> O teste `sinalPositivo` lê o bit do sinal.

```lean
theorem sinalPositivo_sinal (b : Bool) : sinalPositivo (sinal b) = b := …
```

**def** `TGLExt.OLacoDoPomboDadoOPasso.tabelaNaFita`

> A tabela do veredito na fita: seis sinais dão o símbolo do veredito.

```lean
def tabelaNaFita : List Simbolo → List Simbolo
  | a :: f :: v :: o :: d :: e :: _ =>
      codificaVeredito (tabelaDoVeredito (sinalPositivo a) (sinalPositivo f) (sinalPositivo v)
        (sinalPositivo o) (sinalPositivo d) (sinalPositivo e))
  | _ => [Simbolo.sep]
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.tabelaNaFita_sinais` (proof elided · prova elidida)

> A tabela na fita, nos seis sinais.

```lean
theorem tabelaNaFita_sinais (a f v o d e : Bool) :
    tabelaNaFita [sinal a, sinal f, sinal v, sinal o, sinal d, sinal e] =
      codificaVeredito (tabelaDoVeredito a f v o d e) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_maquina_do_passo_dadas_tres_maquinas` (proof elided · prova elidida)

> Dadas as TM2 de tempo polinomial do veredito, do avanço e do seletor, existe a máquina do
> passo.

```lean
theorem a_maquina_do_passo_dadas_tres_maquinas
    (V : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaVeredito vereditoPombo)
    (A : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial avancoPombo)
    (S : Turing.TM2ComputableInPolyTime codificaEscolha codificaPomboSerial escolhe) :
    Nonempty MaquinaDoPasso := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_maquina_do_veredito_dado_um_sinal_que_serve` (proof elided · prova elidida)

> Dadas as TM2 de tempo polinomial de três sinais (o fim dos pombos, a falta de orçamento e um
> sinal de igualdade que serve) e a da tabela na fita, existe a TM2 do veredito. Os sinais do status,
> da fórmula vazia e da disponibilidade têm máquina.

```lean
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
      vereditoPombo) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_maquina_do_veredito_dadas_quatro_maquinas` (proof elided · prova elidida)

> O mesmo com a igualdade das duas palavras no lugar do sinal.

```lean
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
      vereditoPombo) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.a_maquina_do_passo_dadas_seis_maquinas` (proof elided · prova elidida)

> Dadas as seis TM2 de tempo polinomial (três sinais, a tabela na fita, o avanço e o seletor),
> existe a máquina do passo.

```lean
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
    Nonempty MaquinaDoPasso := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_reconhecedor_do_pombo_dadas_tres_maquinas` (proof elided · prova elidida)

> Dadas a máquina do passo, a TM2 do estado inicial e a TM2 da leitura do aceite, existe uma TM2
> de tempo polinomial que leva `codificaSoFormula f` a `codificaSaida (aceitaNoLaco f)`.

```lean
theorem o_reconhecedor_do_pombo_dadas_tres_maquinas
    (M : MaquinaDoPasso)
    (I : Turing.TM2ComputableInPolyTime codificaSoFormula codificaPomboSerial
      estadoInicialDaFormula)
    (R : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaSaida
      (fun s : EstadoPomboSerial => statusAceita s.status)) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_reconhecedor_do_pombo_dadas_quatro_maquinas` (proof elided · prova elidida)

> Dadas as quatro TM2 de tempo polinomial (veredito, avanço, seletor e estado inicial), existe
> uma TM2 de tempo polinomial que leva `codificaSoFormula f` a `codificaSaida (aceitaNoLaco f)`.

```lean
theorem o_reconhecedor_do_pombo_dadas_quatro_maquinas
    (V : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaVeredito vereditoPombo)
    (A : Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial avancoPombo)
    (S : Turing.TM2ComputableInPolyTime codificaEscolha codificaPomboSerial escolhe)
    (I : Turing.TM2ComputableInPolyTime codificaSoFormula codificaPomboSerial
      estadoInicialDaFormula) :
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_reconhecedor_do_pombo_dadas_sete_maquinas` (proof elided · prova elidida)

> Dadas as sete TM2 de tempo polinomial (três sinais, a tabela na fita, o avanço, o seletor e o
> estado inicial), existe uma TM2 de tempo polinomial que leva `codificaSoFormula f` a
> `codificaSaida (aceitaNoLaco f)`.

```lean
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
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_reconhecedor_do_pombo_dadas_nove_maquinas` (proof elided · prova elidida)

> Dadas as nove TM2 de tempo polinomial (três sinais, a tabela na fita, as três palavras do
> avanço, o seletor e o valor proposto de `k`), existe uma TM2 de tempo polinomial que leva
> `codificaSoFormula f` a `codificaSaida (aceitaNoLaco f)`.

```lean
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
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_reconhecedor_do_pombo_dado_um_sinal_que_serve` (proof elided · prova elidida)

> O reconhecedor com qualquer sinal de igualdade que serve no lugar da igualdade das duas
> palavras.

```lean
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
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := …
```

**theorem** `TGLExt.OLacoDoPomboDadoOPasso.o_reconhecedor_do_pombo_dadas_oito_maquinas` (proof elided · prova elidida)

> Com o sinal do bit da comparação, bastam oito TM2 de tempo polinomial: dois sinais, a tabela na
> fita, três palavras do avanço, o seletor e o valor proposto de `k`.

```lean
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
    Nonempty (Turing.TM2ComputableInPolyTime codificaSoFormula codificaSaida aceitaNoLaco) := …
```

### `TGLExt.OLimiteInvariante` · v421 · 1 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/OLimiteInvariante.lean)

**theorem** `TGLExt.OLimiteInvariante.o_limite_da_norma_tem_solucao_invariante` (proof elided · prova elidida)

> Para `H` e saltos autoadjuntos: se `normaHS (σ t)` tende a `l`, há uma solução `z` com o
>     mesmo traço inicial e `normaHS (z t) = l` em todo `[0, ∞)`.

```lean
theorem o_limite_da_norma_tem_solucao_invariante {ι : Type*} [Fintype ι] [DecidableEq ι] {m : ℕ}
    (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (hL : ∀ k, (L k)ᴴ = L k) (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (l : ℝ)
    (hl : Tendsto (fun t => normaHS (σ t)) atTop (𝓝 l)) :
    ∃ z : ℝ → Matrix ι ι ℂ, Solucao H L z ∧ trace (z 0) = trace (σ 0) ∧
      ∀ t, 0 ≤ t → normaHS (z t) = l := …
```

