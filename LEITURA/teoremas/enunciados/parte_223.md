<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 223 of 224 · parte 223 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_222.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_224.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

**def** `TGLExt.PomboBinarioNaFita.casaPositivaBool`

> Positividade da palavra de bits: `true` só em `some (_ :: _)`; `none` e `some []` dão `false`.

```lean
def casaPositivaBool : Option (List Bool) → Bool
  | some (_ :: _) => true
  | _ => false
```

**theorem** `TGLExt.PomboBinarioNaFita.casaPositivaSinal_eq` (proof elided · prova elidida)

> O sinal da casa: `[Simbolo.um]` se `casaPositivaBool r` e `[Simbolo.zero]` senão.

```lean
theorem casaPositivaSinal_eq (r : Option (List Bool)) :
    casaPositivaSinal r = [if casaPositivaBool r then Simbolo.um else Simbolo.zero] := …
```

**theorem** `TGLExt.PomboBinarioNaFita.contadorZeroSinal_projeta` (proof elided · prova elidida)

> No contador projetado do campo `campo`: `[Simbolo.um]` se ele é zero e `[Simbolo.zero]` senão.

```lean
theorem contadorZeroSinal_projeta (campo : Fin 5) (s : EstadoPomboSerial) :
    contadorZeroSinal (projetaContadorPombo campo s) =
      [if contadorPombo campo s = 0 then Simbolo.um else Simbolo.zero] := …
```

**theorem** `TGLExt.PomboBinarioNaFita.contadorPositivoSinal_projeta` (proof elided · prova elidida)

> No contador projetado do campo `campo`: `[Simbolo.zero]` se ele é zero e `[Simbolo.um]` senão.

```lean
theorem contadorPositivoSinal_projeta (campo : Fin 5) (s : EstadoPomboSerial) :
    contadorPositivoSinal (projetaContadorPombo campo s) =
      [if contadorPombo campo s = 0 then Simbolo.zero else Simbolo.um] := …
```

**theorem** `TGLExt.PomboBinarioNaFita.contadorZeroSinal_k` (proof elided · prova elidida)

> O sinal de `s.k = 0`.

```lean
theorem contadorZeroSinal_k (s : EstadoPomboSerial) :
    contadorZeroSinal (projetaContadorPombo 1 s) =
      [if s.k = 0 then Simbolo.um else Simbolo.zero] := …
```

**theorem** `TGLExt.PomboBinarioNaFita.contadorPositivoSinal_global` (proof elided · prova elidida)

> O sinal de `s.global > 0`.

```lean
theorem contadorPositivoSinal_global (s : EstadoPomboSerial) :
    contadorPositivoSinal (projetaContadorPombo 0 s) =
      [if s.global = 0 then Simbolo.zero else Simbolo.um] := …
```

**def** `TGLExt.PomboBinarioNaFita.disponibilidadePombo`

> A disponibilidade da casa no estado `s`: `[Simbolo.um]` se `2 ^ s.k ≤ s.global` (a casa numérica
> limitada não satura) e `[Simbolo.zero]` senão.

```lean
def disponibilidadePombo (s : EstadoPomboSerial) : List Simbolo :=
  if 2 ^ s.k ≤ s.global then [Simbolo.um] else [Simbolo.zero]
```

**theorem** `TGLExt.PomboBinarioNaFita.disponibilidadeTres_tresSinais` (proof elided · prova elidida)

> Em todo estado `s`, o teste dos três sinais devolve a disponibilidade da casa, também quando
> `s.k = 0` e a casa é `some []`.

```lean
theorem disponibilidadeTres_tresSinais (s : EstadoPomboSerial) :
    disponibilidadeTres (tresSinaisPombo s) = disponibilidadePombo s := …
```

**def** `TGLExt.PomboBinarioNaFita.disponibilidadePombo_computaEmTempoPolinomial`

> TM2 de tempo polinomial que, com entrada `codificaPomboSerial s`, escreve `disponibilidadePombo s`:
> os três sinais compostos com o teste.

```lean
noncomputable def disponibilidadePombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id disponibilidadePombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    tresSinaisPombo_computaEmTempoPolinomial disponibilidadeTres_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, disponibilidadeTres_tresSinais] using h
```

**def** `TGLExt.PomboBinarioNaFita.idFitaEstado_computaEmTempoPolinomial`

> Cópia da fita original do estado, com o mesmo alfabeto intermediário `id`.

```lean
noncomputable def idFitaEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => codificaPomboSerial s) := by
  let I := scanCopy_computableInPolyTime (Γ := Simbolo)
  refine
    { tm := I.tm
      inputAlphabet := I.inputAlphabet
      outputAlphabet := I.outputAlphabet
      time := I.time
      outputsFun := ?_ }
  intro s
  simpa using I.outputsFun (codificaPomboSerial s)
```

**inductive** `TGLExt.PomboBinarioNaFita.SelecaoEstadoLabel`

> Controle da seleção entre estado real e estado seguro derivado.

```lean
inductive SelecaoEstadoLabel : Type
  | inicio | copia | emite (s : Simbolo)
  | padrao0 | padrao1 | padrao2 | pula (j : Fin 2)
  | fim | invalido
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.selecaoEstadoProgram`

> No ramo saturado, `tick,sep,sep` codifica `global=1,k=0`; depois dois
> contadores originais são descartados antes de copiar o sufixo comum.

```lean
def selecaoEstadoProgram : Program Simbolo Simbolo where
  Label := SelecaoEstadoLabel
  main := .inicio
  op
    | .inicio => .popInput .invalido fun
        | .um => .copia
        | .zero => .padrao0
        | _ => .invalido
    | .copia => .popInput .fim (fun s => .emite s)
    | .emite s => .pushOutput s .copia
    | .padrao0 => .pushOutput .tick .padrao1
    | .padrao1 => .pushOutput .sep .padrao2
    | .padrao2 => .pushOutput .sep (.pula 0)
    | .pula j => .popInput .invalido fun s =>
        if s = .sep then if j = 0 then .pula 1 else .copia else .pula j
    | .fim => .halt
    | .invalido => .halt
```

**def** `TGLExt.PomboBinarioNaFita.selecaoEstadoCfg`

> Configuração da seleção.

```lean
def selecaoEstadoCfg (rotulo : SelecaoEstadoLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg selecaoEstadoProgram :=
  { initialCfg selecaoEstadoProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.PomboBinarioNaFita.selecaoEstado_compor` (proof elided · prova elidida)

```lean
private theorem selecaoEstado_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.selecaoEstado_copia_eval` (proof elided · prova elidida)

> Cópia de uma palavra para a saída reversa.

```lean
private theorem selecaoEstado_copia_eval (entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step selecaoEstadoProgram))^[2 * entrada.length + 1]
      (some (selecaoEstadoCfg .copia entrada saida buffer)) =
      some (selecaoEstadoCfg .fim [] (entrada.reverse ++ saida) none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.selecaoEstado_pula_eval` (proof elided · prova elidida)

> Descarte de um dos dois primeiros contadores no ramo seguro.

```lean
private theorem selecaoEstado_pula_eval (atual : Fin 2) (n : ℕ)
    (rest saida : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step selecaoEstadoProgram))^[n + 1]
      (some (selecaoEstadoCfg (.pula atual) (codificaContadorPombo n ++ rest) saida buffer)) =
      some (selecaoEstadoCfg (if atual = 0 then .pula 1 else .copia) rest saida
        (some Simbolo.sep)) := …
```

**def** `TGLExt.PomboBinarioNaFita.selecaoEstadoReversaSteps`

> Passos exatos da seleção, antes da reversão.

```lean
def selecaoEstadoReversaSteps (s : EstadoPomboSerial) : ℕ :=
  if 2 ^ s.k ≤ s.global then
    2 * (codificaPomboSerial s).length + 3
  else
    let resto := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
      codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
    2 * resto.length + s.global + s.k + 8
```

**def** `TGLExt.PomboBinarioNaFita.selecaoEstadoReversa_run`

> Execução da seleção do estado real ou seguro, com saída reversa.

```lean
def selecaoEstadoReversa_run (s : EstadoPomboSerial) :
    EvalsToInTime (step selecaoEstadoProgram)
      (initialCfg selecaoEstadoProgram (disponibilidadePombo s ++ codificaPomboSerial s))
      (some (haltCfg selecaoEstadoProgram (codificaPomboSerial (estadoOuPadrao s)).reverse))
      (selecaoEstadoReversaSteps s) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.selecaoEstadoReversaSteps_le` (proof elided · prova elidida)

> Cota linear da seleção direta, incluindo o estado seguro.

```lean
theorem selecaoEstadoReversaSteps_le (s : EstadoPomboSerial) :
    selecaoEstadoReversaSteps s ≤ 2 * (codificaPomboSerial s).length + 4 := …
```

**def** `TGLExt.PomboBinarioNaFita.selecaoEstadoReversa_computaEmTempoPolinomial`

> Seleção direta com saída reversa e relógio `2X+4`.

```lean
noncomputable def selecaoEstadoReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun s : EstadoPomboSerial => disponibilidadePombo s ++ codificaPomboSerial s) id
      (fun s => (codificaPomboSerial (estadoOuPadrao s)).reverse) := …
```

**def** `TGLExt.PomboBinarioNaFita.selecaoEstado_computaEmTempoPolinomial`

> Seleção total do estado, já na ordem canônica.

```lean
noncomputable def selecaoEstado_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => codificaPomboSerial (estadoOuPadrao s)) := …
```

**def** `TGLExt.PomboBinarioNaFita.selecaoEstadoTipada_computaEmTempoPolinomial`

> A mesma seleção, tipada pela prova interna de disponibilidade.

```lean
noncomputable def selecaoEstadoTipada_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial
      (fun e : EstadoCasaDisponivel => codificaPomboSerial e.1) estadoOuPadraoDisponivel := by
  let M := selecaoEstado_computaEmTempoPolinomial
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  simpa [estadoOuPadraoDisponivel] using M.outputsFun s
```

**def** `TGLExt.PomboBinarioNaFita.clausulaEsperadaEscolhida`

> Cláusula produzida pelo estado real ou pelo estado seguro selecionado.

```lean
def clausulaEsperadaEscolhida (s : EstadoPomboSerial) : List Simbolo :=
  codificaClausula (clausulaCrua (estadoOuPadrao s).k (estadoOuPadrao s).p
    (estadoOuPadrao s).q (casaNumerica (estadoOuPadrao s).k (estadoOuPadrao s).i))
```

**def** `TGLExt.PomboBinarioNaFita.clausulaEsperadaEscolhida_computaEmTempoPolinomial`

> Execução da cláusula esperada sobre o estado escolhido, sem prova externa.

```lean
noncomputable def clausulaEsperadaEscolhida_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id clausulaEsperadaEscolhida := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    selecaoEstadoTipada_computaEmTempoPolinomial
    clausulaEsperadaDeEstado_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, clausulaEsperadaEscolhida, estadoOuPadraoDisponivel] using h
```

**def** `TGLExt.PomboBinarioNaFita.codificaOpcaoClausula`

> Codec não ambíguo da cláusula opcional: `none=[none]`, enquanto
> `some []=[none,none]`.

```lean
def codificaOpcaoClausula : Option (List Simbolo) → List (Option Simbolo)
  | none => [none]
  | some w => w.map some ++ [none, none]
```

**def** `TGLExt.PomboBinarioNaFita.clausulaEsperadaTotal`

> Resultado total: a cláusula ideal no ramo disponível e `none` no saturado.

```lean
def clausulaEsperadaTotal (s : EstadoPomboSerial) : Option (List Simbolo) :=
  if 2 ^ s.k ≤ s.global then
    some (codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)))
  else none
```

**inductive** `TGLExt.PomboBinarioNaFita.PosClausulaLabel`

> Controle do pós-processador que descarta a saída do estado seguro.

```lean
inductive PosClausulaLabel : Type
  | inicio | copia | emite (s : Simbolo) | drena | marca | marcaFinal | fim | invalido
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.posClausulaProgram`

> O ramo `zero` drena toda a cláusula segura; o ramo `um` copia a real.
> Ambos emitem um delimitador final antes de `halt`.

```lean
def posClausulaProgram : Program Simbolo (Option Simbolo) where
  Label := PosClausulaLabel
  main := .inicio
  op
    | .inicio => .popInput .invalido fun
        | .um => .copia
        | .zero => .drena
        | _ => .invalido
    | .copia => .popInput .marca (fun s => .emite s)
    | .emite s => .pushOutput (some s) .copia
    | .drena => .popInput .marcaFinal (fun _ => .drena)
    | .marca => .pushOutput none .marcaFinal
    | .marcaFinal => .pushOutput none .fim
    | .fim => .halt
    | .invalido => .halt
```

**def** `TGLExt.PomboBinarioNaFita.posClausulaCfg`

> Configuração do pós-processador.

```lean
def posClausulaCfg (rotulo : PosClausulaLabel) (entrada : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo := none) :
    BuilderCfg posClausulaProgram :=
  { initialCfg posClausulaProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.PomboBinarioNaFita.posClausula_compor` (proof elided · prova elidida)

```lean
private theorem posClausula_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.posClausula_copia_eval` (proof elided · prova elidida)

> Cópia da cláusula real para `Option Simbolo`, em ordem reversa.

```lean
private theorem posClausula_copia_eval (entrada : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo) :
    (flip Option.bind (step posClausulaProgram))^[2 * entrada.length + 1]
      (some (posClausulaCfg .copia entrada saida buffer)) =
      some (posClausulaCfg .marca [] ((entrada.map some).reverse ++ saida) none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.posClausula_drena_eval` (proof elided · prova elidida)

> Drenagem completa da cláusula do estado seguro.

```lean
private theorem posClausula_drena_eval (entrada : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option Simbolo) :
    (flip Option.bind (step posClausulaProgram))^[entrada.length + 1]
      (some (posClausulaCfg .drena entrada saida buffer)) =
      some (posClausulaCfg .marcaFinal [] saida none) := …
```

**def** `TGLExt.PomboBinarioNaFita.posClausulaSteps`

> Passos exatos do pós-processador antes da reversão.

```lean
def posClausulaSteps (b : Bool) (w : List Simbolo) : ℕ :=
  if b then 2 * w.length + 5 else w.length + 4
```

**def** `TGLExt.PomboBinarioNaFita.posClausula_run`

> Execução total: preserva a cláusula real ou descarta a segura.

```lean
def posClausula_run (b : Bool) (w : List Simbolo) :
    EvalsToInTime (step posClausulaProgram)
      (initialCfg posClausulaProgram ([if b then Simbolo.um else Simbolo.zero] ++ w))
      (some (haltCfg posClausulaProgram
        (if b then (codificaOpcaoClausula (some w)).reverse else codificaOpcaoClausula none)))
      (posClausulaSteps b w) := …
```

**def** `TGLExt.PomboBinarioNaFita.posClausulaReversa_computaEmTempoPolinomial`

> Pós-processador direto com relógio `2X+4`.

```lean
noncomputable def posClausulaReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime
      (fun p : Bool × List Simbolo => [if p.1 then Simbolo.um else Simbolo.zero] ++ p.2) id
      (fun p => if p.1 then (codificaOpcaoClausula (some p.2)).reverse
        else codificaOpcaoClausula none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.clausulaEsperadaEscolhida_real` (proof elided · prova elidida)

> No ramo disponível, a seleção não altera o estado nem a cláusula.

```lean
theorem clausulaEsperadaEscolhida_real {s : EstadoPomboSerial}
    (hpow : 2 ^ s.k ≤ s.global) :
    clausulaEsperadaEscolhida s =
      codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.clausulaEsperadaTotal_of_none` (proof elided · prova elidida)

> A condição usada pela máquina é equivalente à saturação da casa original.

```lean
theorem clausulaEsperadaTotal_of_none {s : EstadoPomboSerial}
    (hc : casaNumericaLimitada s.k s.global s.i = none) : clausulaEsperadaTotal s = none := …
```

**theorem** `TGLExt.PomboBinarioNaFita.clausulaEsperadaTotal_of_some` (proof elided · prova elidida)

> No caso disponível, a resposta total é exatamente a cláusula ideal.

```lean
theorem clausulaEsperadaTotal_of_some {s : EstadoPomboSerial} {casa : List Bool}
    (hc : casaNumericaLimitada s.k s.global s.i = some casa) :
    clausulaEsperadaTotal s =
      some (codificaClausula (clausulaCrua s.k s.p s.q (casaNumerica s.k s.i))) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.codificaOpcaoClausula_none_ne_some_nil` (proof elided · prova elidida)

> O codec distingue explicitamente saturação de uma cláusula vazia presente.

```lean
theorem codificaOpcaoClausula_none_ne_some_nil :
    codificaOpcaoClausula none ≠ codificaOpcaoClausula (some []) := …
```

**def** `TGLExt.PomboBinarioNaFita.clausulaEsperadaTotal_computaEmTempoPolinomial`

> Totalização polinomial da cláusula esperada sobre todo estado serializado.

```lean
noncomputable def clausulaEsperadaTotal_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => codificaOpcaoClausula (clausulaEsperadaTotal s)) := …
```

**def** `TGLExt.PomboBinarioNaFita.codificaParFitasComparacao`

> Entrada delimitada das duas fitas no caso apto; é literalmente o codec público
> da presença do par, portanto `none` nunca é usado como dado interno.

```lean
def codificaParFitasComparacao (fitas : List Simbolo × List Simbolo) :
    List (Option Simbolo) :=
  codificaPreparacaoComparacao (some fitas)
```

**def** `TGLExt.PomboBinarioNaFita.uneFitasComparacao_computaEmTempoPolinomial`

> União operacional apta: preserva exatamente as duas fitas e seus delimitadores.
> A cópia já verificada fornece execução, limpeza de recursos e relógio polinomial.

```lean
noncomputable def uneFitasComparacao_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaParFitasComparacao id
      (fun fitas : List Simbolo × List Simbolo =>
        codificaPreparacaoComparacao (some fitas)) := by
  let I := scanCopy_computableInPolyTime (Γ := Option Simbolo)
  refine
    { tm := I.tm
      inputAlphabet := I.inputAlphabet
      outputAlphabet := I.outputAlphabet
      time := I.time
      outputsFun := ?_ }
  intro fitas
  simpa [codificaParFitasComparacao] using
    I.outputsFun (codificaParFitasComparacao fitas)
```

**def** `TGLExt.PomboBinarioNaFita.opcaoSimboloClausulaPar`

> O nono par de frames representa o delimitador `none`; os outros oito são os
> símbolos concretos.  Assim as três saídas podem compartilhar o mesmo alfabeto.

```lean
def opcaoSimboloClausulaPar : Option Simbolo → UnaryFrameSym × UnaryFrameSym
  | some s => simboloClausulaPar s
  | none => (.frameEnd, .frameEnd)
```

**def** `TGLExt.PomboBinarioNaFita.opcaoSimboloClausulaDePar`

```lean
def opcaoSimboloClausulaDePar : UnaryFrameSym → UnaryFrameSym → Option Simbolo
  | .frameEnd, .frameEnd => none
  | a, b => some (simboloClausulaDePar a b)
```

**theorem** `TGLExt.PomboBinarioNaFita.opcaoSimboloClausulaDePar_par` (proof elided · prova elidida)

```lean
@[simp] theorem opcaoSimboloClausulaDePar_par (x : Option Simbolo) :
    opcaoSimboloClausulaDePar
      (opcaoSimboloClausulaPar x).1 (opcaoSimboloClausulaPar x).2 = x := …
```

**abbrev** `TGLExt.PomboBinarioNaFita.EntradaFusaoPreparacao`

> Os três dados necessários para a decisão local, sem decodificar a fita original.

```lean
abbrev EntradaFusaoPreparacao :=
  (StatusPomboSerial × Option (List (ℕ × Bool) × FormulaCrua)) × Option (List Simbolo)
```

**def** `TGLExt.PomboBinarioNaFita.entradaFusaoPreparacao`

```lean
def entradaFusaoPreparacao (s : EstadoPomboSerial) : EntradaFusaoPreparacao :=
  ((s.status, separaCabecaFormula s.resto), clausulaEsperadaTotal s)
```

**def** `TGLExt.PomboBinarioNaFita.codificaEntradaFusaoPreparacao`

```lean
def codificaEntradaFusaoPreparacao (x : EntradaFusaoPreparacao) : List (Option Simbolo) :=
  (codificaStatusPombo x.1.1).map some ++
    codificaSeparacaoCabeca x.1.2 ++ codificaOpcaoClausula x.2
```

**def** `TGLExt.PomboBinarioNaFita.fundePreparacao`

> A fusão só produz um par no estado andando, com cabeça e casa disponíveis.

```lean
def fundePreparacao (x : EntradaFusaoPreparacao) :
    Option (List Simbolo × List Simbolo) :=
  match x.1.1, x.1.2, x.2 with
  | .andando, some (C, _), some esperada => some (codificaClausula C, esperada)
  | _, _, _ => none
```

**theorem** `TGLExt.PomboBinarioNaFita.fundePreparacao_entrada` (proof elided · prova elidida)

> A tripla calculada pelas máquinas existentes tem exatamente a semântica da
> preparação pura, inclusive nos três casos de ausência.

```lean
theorem fundePreparacao_entrada (s : EstadoPomboSerial) :
    fundePreparacao (entradaFusaoPreparacao s) = preparaComparacaoPombo s := …
```

**def** `TGLExt.PomboBinarioNaFita.elevaStatusPomboBody`

> Levantamento símbolo a símbolo do status para o alfabeto opcional.

```lean
def elevaStatusPomboBody : LoopBody Simbolo (Option Simbolo) where
  emit s := [some s]
  cost _ := 1
  emit_length_le_cost _ := by simp
```

**def** `TGLExt.PomboBinarioNaFita.projetaStatusPomboOpcional_computaEmTempoPolinomial`

```lean
noncomputable def projetaStatusPomboOpcional_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s : EstadoPomboSerial => (projetaStatusPombo s).map some) := …
```

**def** `TGLExt.PomboBinarioNaFita.entradaFusaoPreparacao_computaEmTempoPolinomial`

> Concatenação de status, cabeça/cauda e cláusula esperada total sobre a mesma entrada
> serializada, com saída no codec `codificaEntradaFusaoPreparacao`.

```lean
noncomputable def entradaFusaoPreparacao_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaEntradaFusaoPreparacao
      entradaFusaoPreparacao := …
```

**inductive** `TGLExt.PomboBinarioNaFita.FusaoPreparacaoLabel`

> Controle da fusão das três fitas já preparadas.  A cabeça e a cláusula
> esperada ficam em recursos auxiliares até que a presença das duas esteja
> confirmada; assim nenhum prefixo precisa ser apagado da saída.

```lean
inductive FusaoPreparacaoLabel : Type
  | statusZero | statusUm
  | inicioCabeca | leCabeca | guardaCabeca (s : Simbolo)
  | drenaCauda
  | inicioEsperada | posPrimeiroNoneEsperada
  | leEsperada | guardaEsperada (s : Simbolo) | fechaEsperada
  | restauraCabeca | emiteCabeca | emiteCabecaSimbolo (s : Option Simbolo)
  | marcaCabeca
  | restauraEsperada | emiteEsperada | emiteEsperadaSimbolo (s : Option Simbolo)
  | marcaEsperada
  | drenaRejeicao | limpaCabecaAusencia | emiteAusencia
  | fim | invalido
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.fusaoPreparacaoProgram`

> A saída nasce reversa.  No ramo apto, a ordem das emissões é cabeça,
> separador, cláusula esperada e separador final.

```lean
def fusaoPreparacaoProgram : Program (Option Simbolo) (Option Simbolo) where …
```

**def** `TGLExt.PomboBinarioNaFita.fusaoPreparacaoCfg`

> Configuração explícita da fusão; as duas fitas de trabalho guardam as duas
> palavras até a decisão de presença.

```lean
def fusaoPreparacaoCfg (rotulo : FusaoPreparacaoLabel)
    (entrada saida trabalho₁ trabalho₂ : List (Option Simbolo))
    (buffer₁ buffer₂ : Option (Option Simbolo) := none) :
    BuilderCfg fusaoPreparacaoProgram :=
  { initialCfg fusaoPreparacaoProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂ }
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_compor` (proof elided · prova elidida)

```lean
private theorem fusaoPreparacao_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_drenaRejeicao_eval` (proof elided · prova elidida)

> Drenagem de uma rejeição antes de qualquer alocação auxiliar.

```lean
private theorem fusaoPreparacao_drenaRejeicao_eval
    (entrada : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[entrada.length + 1]
      (some (fusaoPreparacaoCfg .drenaRejeicao entrada [] [] [] buffer)) =
      some (fusaoPreparacaoCfg .emiteAusencia [] [] [] [] none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_rejeicao_halt_eval` (proof elided · prova elidida)

> Rejeição completa, inclusive emissão de `[none]` e parada limpa.

```lean
private theorem fusaoPreparacao_rejeicao_halt_eval
    (entrada : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[entrada.length + 3]
      (some (fusaoPreparacaoCfg .drenaRejeicao entrada [] [] [] buffer)) =
      some (haltCfg fusaoPreparacaoProgram [none]) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_limpaCabeca_eval` (proof elided · prova elidida)

> Limpeza da cabeça guardada quando a cláusula esperada está ausente.

```lean
private theorem fusaoPreparacao_limpaCabeca_eval
    (trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[trabalho.length + 1]
      (some (fusaoPreparacaoCfg .limpaCabecaAusencia [] [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .emiteAusencia [] [] [] [] none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_ausenciaComCabeca_halt_eval` (proof elided · prova elidida)

> Saturação: a cabeça é descartada e nunca reaparece como fita padrão.

```lean
private theorem fusaoPreparacao_ausenciaComCabeca_halt_eval
    (trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[trabalho.length + 3]
      (some (fusaoPreparacaoCfg .limpaCabecaAusencia [] [] trabalho [] buffer)) =
      some (haltCfg fusaoPreparacaoProgram [none]) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_cabeca_eval` (proof elided · prova elidida)

> Guarda a cabeça até o primeiro delimitador, sem emitir qualquer prefixo.

```lean
private theorem fusaoPreparacao_cabeca_eval (atual : List Simbolo)
    (rest trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * atual.length + 1]
      (some (fusaoPreparacaoCfg .leCabeca
        (atual.map some ++ none :: rest) [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .drenaCauda rest []
        ((atual.map some).reverse ++ trabalho) [] (some none)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_cabecaInicial_eval` (proof elided · prova elidida)

> Início de uma cabeça concretamente não vazia; depois do primeiro símbolo o
> estado de continuação interpreta o `none` seguinte como delimitador.

```lean
private theorem fusaoPreparacao_cabecaInicial_eval (a : Simbolo)
    (atual : List Simbolo) (rest trabalho : List (Option Simbolo))
    (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * (atual.length + 1) + 1]
      (some (fusaoPreparacaoCfg .inicioCabeca
        ((some a :: atual.map some) ++ none :: rest) [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .drenaCauda rest []
        ((some a :: atual.map some).reverse ++ trabalho) [] (some none)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_cabecaCodificada_eval` (proof elided · prova elidida)

> Versão usada pela fusão: toda cláusula codificada termina em `fimC`, mesmo
> quando seu corpo de literais é vazio.

```lean
private theorem fusaoPreparacao_cabecaCodificada_eval (corpo : List Simbolo)
    (rest trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * (corpo.length + 1) + 1]
      (some (fusaoPreparacaoCfg .inicioCabeca
        ((corpo ++ [Simbolo.fimC]).map some ++ none :: rest) [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .drenaCauda rest []
        (((corpo ++ [Simbolo.fimC]).map some).reverse ++ trabalho) [] (some none)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_cauda_eval` (proof elided · prova elidida)

> Drena toda a cauda da fórmula e para exatamente no início da opção.

```lean
private theorem fusaoPreparacao_cauda_eval (cauda : List Simbolo)
    (rest trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[cauda.length + 1]
      (some (fusaoPreparacaoCfg .drenaCauda
        (cauda.map some ++ none :: rest) [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .inicioEsperada rest [] trabalho [] (some none)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_esperadaCauda_eval` (proof elided · prova elidida)

> Lê o sufixo de uma cláusula presente depois do primeiro símbolo.

```lean
private theorem fusaoPreparacao_esperadaCauda_eval (esperada : List Simbolo)
    (trabalho₁ trabalho₂ : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * esperada.length + 2]
      (some (fusaoPreparacaoCfg .leEsperada
        (esperada.map some ++ [none, none]) [] trabalho₁ trabalho₂ buffer)) =
      some (fusaoPreparacaoCfg .restauraCabeca [] [] trabalho₁
        ((esperada.map some).reverse ++ trabalho₂) (some none)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_esperadaSome_eval` (proof elided · prova elidida)

> Lê qualquer cláusula presente, inclusive a palavra vazia `[none,none]`.

```lean
private theorem fusaoPreparacao_esperadaSome_eval (esperada : List Simbolo)
    (trabalho₁ trabalho₂ : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * esperada.length + 2]
      (some (fusaoPreparacaoCfg .inicioEsperada
        (esperada.map some ++ [none, none]) [] trabalho₁ trabalho₂ buffer)) =
      some (fusaoPreparacaoCfg .restauraCabeca [] [] trabalho₁
        ((esperada.map some).reverse ++ trabalho₂) (some none)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_esperadaNone_eval` (proof elided · prova elidida)

> Um único `none`, seguido do fim da entrada, significa saturação.

```lean
private theorem fusaoPreparacao_esperadaNone_eval
    (trabalho : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2]
      (some (fusaoPreparacaoCfg .inicioEsperada [none] [] trabalho [] buffer)) =
      some (fusaoPreparacaoCfg .limpaCabecaAusencia [] [] trabalho [] none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_restauraCabeca_eval` (proof elided · prova elidida)

> Restaura a cabeça na ordem original e esvazia `work₁`.

```lean
private theorem fusaoPreparacao_restauraCabeca_eval
    (trabalho entrada trabalho₂ : List (Option Simbolo))
    (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[trabalho.length + 1]
      (some (fusaoPreparacaoCfg .restauraCabeca entrada [] trabalho trabalho₂ buffer)) =
      some (fusaoPreparacaoCfg .emiteCabeca (trabalho.reverse ++ entrada) [] []
        trabalho₂ none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_emiteCabeca_eval` (proof elided · prova elidida)

> Emite a cabeça na ordem de leitura, portanto reversa na pilha de saída.

```lean
private theorem fusaoPreparacao_emiteCabeca_eval
    (entrada saida trabalho₂ : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * entrada.length + 1]
      (some (fusaoPreparacaoCfg .emiteCabeca entrada saida [] trabalho₂ buffer)) =
      some (fusaoPreparacaoCfg .marcaCabeca [] (entrada.reverse ++ saida) []
        trabalho₂ none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_restauraEsperada_eval` (proof elided · prova elidida)

> Restaura a cláusula esperada e esvazia `work₂`.

```lean
private theorem fusaoPreparacao_restauraEsperada_eval
    (trabalho entrada saida : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[trabalho.length + 1]
      (some (fusaoPreparacaoCfg .restauraEsperada entrada saida [] trabalho none buffer)) =
      some (fusaoPreparacaoCfg .emiteEsperada (trabalho.reverse ++ entrada) saida [] []
        none none) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fusaoPreparacao_emiteEsperada_eval` (proof elided · prova elidida)

> Emite a cláusula esperada depois do separador já colocado na saída.

```lean
private theorem fusaoPreparacao_emiteEsperada_eval
    (entrada saida : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step fusaoPreparacaoProgram))^[2 * entrada.length + 1]
      (some (fusaoPreparacaoCfg .emiteEsperada entrada saida [] [] buffer none)) =
      some (fusaoPreparacaoCfg .marcaEsperada [] (entrada.reverse ++ saida) [] []
        none none) := …
```

**def** `TGLExt.PomboBinarioNaFita.fundePreparacaoReversaSteps`

> Relógio exato da máquina reversa sobre cada uma das quatro formas semânticas.

```lean
def fundePreparacaoReversaSteps (x : EntradaFusaoPreparacao) : ℕ :=
  match x.1.1, x.1.2, x.2 with
  | .andando, some (C, resto), some esperada =>
      5 * (codificaClausula C).length + (codificaSoFormula resto).length +
        5 * esperada.length + 13
  | .andando, some (C, resto), none =>
      3 * (codificaClausula C).length + (codificaSoFormula resto).length + 9
  | _, _, _ => (codificaEntradaFusaoPreparacao x).length + 3
```

**def** `TGLExt.PomboBinarioNaFita.fundePreparacaoReversa_run`

> Execução completa da fusão, com distinção explícita entre ausência e cláusula
> vazia presente e com todos os recursos auxiliares limpos no `halt`.

```lean
def fundePreparacaoReversa_run (x : EntradaFusaoPreparacao) :
    EvalsToInTime (step fusaoPreparacaoProgram)
      (initialCfg fusaoPreparacaoProgram (codificaEntradaFusaoPreparacao x))
      (some (haltCfg fusaoPreparacaoProgram
        (codificaPreparacaoComparacao (fundePreparacao x)).reverse))
      (fundePreparacaoReversaSteps x) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.fundePreparacaoReversaSteps_le` (proof elided · prova elidida)

> Cota linear uniforme; em particular, a saturação não esconde custo não
> contabilizado na limpeza da cabeça.

```lean
theorem fundePreparacaoReversaSteps_le (x : EntradaFusaoPreparacao) :
    fundePreparacaoReversaSteps x ≤
      5 * (codificaEntradaFusaoPreparacao x).length + 13 := …
```

**def** `TGLExt.PomboBinarioNaFita.fundePreparacaoReversa_computaEmTempoPolinomial`

> Controlador TM2 polinomial da fusão, antes da reversão da palavra de saída.

```lean
noncomputable def fundePreparacaoReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaFusaoPreparacao id
      (fun x => (codificaPreparacaoComparacao (fundePreparacao x)).reverse) := …
```

**def** `TGLExt.PomboBinarioNaFita.fundePreparacao_computaEmTempoPolinomial`

> Fusão tipada no codec canônico, já na ordem pública.

```lean
noncomputable def fundePreparacao_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaEntradaFusaoPreparacao id
      (fun x => codificaPreparacaoComparacao (fundePreparacao x)) := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    fundePreparacaoReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Option Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro x
  have h := M.outputsFun x
  simpa [Function.comp_def] using h
```

**def** `TGLExt.PomboBinarioNaFita.preparaComparacaoPombo_computaEmTempoPolinomial`

> TM2 de tempo polinomial de `codificaPomboSerial s` a
> `codificaPreparacaoComparacao (preparaComparacaoPombo s)`: a composição da entrada da fusão com a
> fusão.

```lean
noncomputable def preparaComparacaoPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      saidaPreparacaoComparacaoPombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaFusaoPreparacao_computaEmTempoPolinomial
    fundePreparacao_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, saidaPreparacaoComparacaoPombo,
    fundePreparacao_entrada] using h
```

**def** `TGLExt.PomboBinarioNaFita.decidePreparacaoComparacao`

> A ausência de preparação é um bit falso, nunca a igualdade vazia.

```lean
def decidePreparacaoComparacao : Option (List Simbolo × List Simbolo) → Bool
  | none => false
  | some p => decide (p.1 = p.2)
```

**def** `TGLExt.PomboBinarioNaFita.bitComparacaoPombo`

> O bit da comparação no estado `s`: a igualdade das duas palavras de `preparaComparacaoPombo s`, e
> `false` na ausência.

```lean
def bitComparacaoPombo (s : EstadoPomboSerial) : Bool :=
  decidePreparacaoComparacao (preparaComparacaoPombo s)
```

**def** `TGLExt.PomboBinarioNaFita.parComparacaoPreparacao`

> Entrada tipada do comparador; o par distinguível `[zero],[]` é usado só na
> ausência e tem comparação falsa.

```lean
def parComparacaoPreparacao : Option (List Simbolo × List Simbolo) →
    List Simbolo × List Simbolo
  | none => ([Simbolo.zero], [])
  | some p => p
```

**inductive** `TGLExt.PomboBinarioNaFita.AdaptaComparacaoLabel`

> Controle da adaptadora entre o codec da opção e o codec do comparador.

```lean
inductive AdaptaComparacaoLabel : Type
  | inicio | aposPrimeiroNone
  | emiteXs (s : Simbolo) | xs | separador
  | separadorXsVazio (s : Simbolo) | emitePrimeiroYs (s : Simbolo)
  | ys | emiteYs (s : Simbolo)
  | ausenciaZero | ausenciaNone | vazioVazio
  | limpaFinal | fim | invalido
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.adaptaComparacaoProgram`

> No caso presente, copia os dois blocos e o separador, mas não o delimitador
> final.  Os três primeiros estados distinguem ausência, `some([],[])` e
> `some([],y::ys)` sem confundir o primeiro `none` com uma fita vazia presente.

```lean
def adaptaComparacaoProgram : Program (Option Simbolo) (Option Simbolo) where …
```

**def** `TGLExt.PomboBinarioNaFita.adaptaComparacaoCfg`

> Configuração sem recursos auxiliares; apenas a pilha de saída é relevante.

```lean
def adaptaComparacaoCfg (rotulo : AdaptaComparacaoLabel)
    (entrada saida : List (Option Simbolo))
    (buffer : Option (Option Simbolo) := none) : BuilderCfg adaptaComparacaoProgram :=
  { initialCfg adaptaComparacaoProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.PomboBinarioNaFita.adaptaComparacao_compor` (proof elided · prova elidida)

```lean
private theorem adaptaComparacao_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.adaptaComparacao_xs_eval` (proof elided · prova elidida)

> Continuação da primeira fita, incluindo a emissão do separador.

```lean
private theorem adaptaComparacao_xs_eval (xs : List Simbolo)
    (rest saida : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step adaptaComparacaoProgram))^[2 * xs.length + 2]
      (some (adaptaComparacaoCfg .xs (xs.map some ++ none :: rest) saida buffer)) =
      some (adaptaComparacaoCfg .ys rest
        (none :: (xs.map some).reverse ++ saida) (some none)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.adaptaComparacao_ys_eval` (proof elided · prova elidida)

> Segunda fita: o `none` final é consumido, mas não copiado.

```lean
private theorem adaptaComparacao_ys_eval (ys : List Simbolo)
    (saida : List (Option Simbolo)) (buffer : Option (Option Simbolo)) :
    (flip Option.bind (step adaptaComparacaoProgram))^[2 * ys.length + 1]
      (some (adaptaComparacaoCfg .ys (ys.map some ++ [none]) saida buffer)) =
      some (adaptaComparacaoCfg .limpaFinal []
        ((ys.map some).reverse ++ saida) (some none)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.adaptaComparacao_limpaFinal_eval` (proof elided · prova elidida)

> A leitura do fim da entrada limpa o buffer antes da parada.

```lean
private theorem adaptaComparacao_limpaFinal_eval (saida : List (Option Simbolo)) :
    (flip Option.bind (step adaptaComparacaoProgram))^[2]
      (some (adaptaComparacaoCfg .limpaFinal [] saida (some none))) =
      some (haltCfg adaptaComparacaoProgram saida) := …
```

**def** `TGLExt.PomboBinarioNaFita.adaptaComparacaoReversaSteps`

> Relógio exato da adaptadora antes da reversão da saída.

```lean
def adaptaComparacaoReversaSteps : Option (List Simbolo × List Simbolo) → ℕ
  | none => 5
  | some (xs, ys) => 2 * xs.length + 2 * ys.length + 5
```

**def** `TGLExt.PomboBinarioNaFita.adaptaComparacaoReversa_run`

> Execução total da adaptadora, incluindo todos os casos de fita vazia.

```lean
def adaptaComparacaoReversa_run (r : Option (List Simbolo × List Simbolo)) :
    EvalsToInTime (step adaptaComparacaoProgram)
      (initialCfg adaptaComparacaoProgram (codificaPreparacaoComparacao r))
      (some (haltCfg adaptaComparacaoProgram
        (Fronteira418.parListas Simbolo (parComparacaoPreparacao r).1
          (parComparacaoPreparacao r).2).reverse))
      (adaptaComparacaoReversaSteps r) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.adaptaComparacaoReversaSteps_le` (proof elided · prova elidida)

> Cota linear uniforme da adaptadora, inclusive no ramo de ausência.

```lean
theorem adaptaComparacaoReversaSteps_le (r : Option (List Simbolo × List Simbolo)) :
    adaptaComparacaoReversaSteps r ≤
      2 * (codificaPreparacaoComparacao r).length + 3 := …
```

**def** `TGLExt.PomboBinarioNaFita.adaptaComparacaoReversa_computaEmTempoPolinomial`

> Adaptadora reversa polinomial, com relógio `2N+3`.

```lean
noncomputable def adaptaComparacaoReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPreparacaoComparacao id
      (fun r => (Fronteira418.parListas Simbolo (parComparacaoPreparacao r).1
        (parComparacaoPreparacao r).2).reverse) := …
```

**def** `TGLExt.PomboBinarioNaFita.adaptaComparacao_computaEmTempoPolinomial`

> Adaptadora tipada, já na ordem exigida por `comparadorFita_TM2`.

```lean
noncomputable def adaptaComparacao_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPreparacaoComparacao
      (fun p : List Simbolo × List Simbolo => Fronteira418.parListas Simbolo p.1 p.2)
      parComparacaoPreparacao := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    adaptaComparacaoReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Option Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro r
  have h := M.outputsFun r
  simpa [Function.comp_def] using h
```

**theorem** `TGLExt.PomboBinarioNaFita.decide_parComparacaoPreparacao` (proof elided · prova elidida)

> A entrada substituta da ausência é efetivamente desigual.

```lean
theorem decide_parComparacaoPreparacao (r : Option (List Simbolo × List Simbolo)) :
    decide ((parComparacaoPreparacao r).1 = (parComparacaoPreparacao r).2) =
      decidePreparacaoComparacao r := …
```

**def** `TGLExt.PomboBinarioNaFita.decidePreparacaoComparacao_computaEmTempoPolinomial`

> Comparação polinomial diretamente sobre a preparação opcional.

```lean
noncomputable def decidePreparacaoComparacao_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPreparacaoComparacao
      (fun b : Bool => [b]) decidePreparacaoComparacao := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    adaptaComparacao_computaEmTempoPolinomial Fronteira418.comparadorFita_TM2
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro r
  have h := M.outputsFun r
  simpa [Function.comp_def, decide_parComparacaoPreparacao] using h
```

**def** `TGLExt.PomboBinarioNaFita.preparaComparacaoPomboTipada_computaEmTempoPolinomial`

> A preparação pública retipada pela sua opção, sem construir outra máquina.

```lean
noncomputable def preparaComparacaoPomboTipada_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPreparacaoComparacao
      preparaComparacaoPombo := by
  let M := preparaComparacaoPombo_computaEmTempoPolinomial
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  simpa [saidaPreparacaoComparacaoPombo] using M.outputsFun s
```

**def** `TGLExt.PomboBinarioNaFita.bitComparacaoPombo_computaEmTempoPolinomial`

> Composição total: estado serializado, preparação, adaptação e comparador.

```lean
noncomputable def bitComparacaoPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial (fun b : Bool => [b])
      bitComparacaoPombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    preparaComparacaoPomboTipada_computaEmTempoPolinomial
    decidePreparacaoComparacao_computaEmTempoPolinomial
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def, bitComparacaoPombo] using h
```

**theorem** `TGLExt.PomboBinarioNaFita.bitComparacaoPombo_andando` (proof elided · prova elidida)

> No caso apto, o bit compara exatamente a cabeça crua com a cláusula ideal.

```lean
theorem bitComparacaoPombo_andando (s : EstadoPomboSerial)
    (C : List (ℕ × Bool)) (rest : FormulaCrua)
    (hs : s.status = .andando) (hr : s.resto = C :: rest)
    (hpow : 2 ^ s.k ≤ s.global) :
    bitComparacaoPombo s =
      decide (C = clausulaCrua s.k s.p s.q (casaNumerica s.k s.i)) := …
```

**def** `TGLExt.PomboBinarioNaFita.passoPomboSerialComBit`

> Transição parametrizada apenas pelo bit da igualdade.  Todas as demais guardas
> permanecem literais: término em `q`, fórmula vazia, orçamento e saturação.

```lean
def passoPomboSerialComBit (s : EstadoPomboSerial) (b : Bool) : EstadoPomboSerial := …
```

**theorem** `TGLExt.PomboBinarioNaFita.potencia_le_de_casaNumericaLimitada_some` (proof elided · prova elidida)

> A casa disponível força o orçamento de potência exigido pelo comparador.

```lean
theorem potencia_le_de_casaNumericaLimitada_some {k global i : ℕ} {casa : List Bool}
    (hc : casaNumericaLimitada k global i = some casa) : 2 ^ k ≤ global := …
```

**theorem** `TGLExt.PomboBinarioNaFita.passoPomboSerialComBit_bit` (proof elided · prova elidida)

> Com o bit da comparação `bitComparacaoPombo s`, a transição com bit é `passoPomboSerial s`, em
> todo estado.

```lean
theorem passoPomboSerialComBit_bit (s : EstadoPomboSerial) :
    passoPomboSerialComBit s (bitComparacaoPombo s) = passoPomboSerial s := …
```

**def** `TGLExt.PomboBinarioNaFita.descontaGlobalPombo`

> O desconto do custo da célula no orçamento: `s` com `global := s.global - (1 + 2 * s.k)`,
> subtração truncada; `k`, `q`, `p`, `i`, a fórmula e o status ficam iguais.

```lean
def descontaGlobalPombo (s : EstadoPomboSerial) : EstadoPomboSerial :=
  { s with global := s.global - custoCelulaPomboGlobal s.k }
```

**inductive** `TGLExt.PomboBinarioNaFita.DescontaGlobalLabel`

> Controle da reescrita do contador global.  Os dois contadores iniciais ficam
> temporariamente nas fitas de trabalho e o sufixo do estado é copiado intacto.

```lean
inductive DescontaGlobalLabel : Type
  | leGlobal | guardaGlobal
  | leK | guardaK | descontaUm | descontaDois | descontaFinal
  | emiteGlobal | emiteGlobalSimbolo (s : Simbolo) | marcaGlobal
  | emiteK | emiteKSimbolo (s : Simbolo) | marcaK
  | copiaResto | copiaRestoSimbolo (s : Simbolo)
  | fim | invalido
  deriving DecidableEq, Fintype
```

**def** `TGLExt.PomboBinarioNaFita.descontaGlobalProgram`

> Cada tick de `k` remove até dois ticks de `global`; o separador de `k`
> remove mais um.  A saturação em zero implementa exatamente a subtração natural.

```lean
def descontaGlobalProgram : Program Simbolo Simbolo where …
```

**def** `TGLExt.PomboBinarioNaFita.descontaGlobalCfg`

> Configuração explícita da etapa de desconto.

```lean
def descontaGlobalCfg (rotulo : DescontaGlobalLabel) (entrada saida : List Simbolo)
    (trabalho₁ trabalho₂ : List Simbolo) (buffer₁ buffer₂ : Option Simbolo := none) :
    BuilderCfg descontaGlobalProgram :=
  { initialCfg descontaGlobalProgram entrada with
    label := some rotulo
    buffer₁ := buffer₁
    buffer₂ := buffer₂
    output := saida
    work₁ := trabalho₁
    work₂ := trabalho₂ }
```

**theorem** `TGLExt.PomboBinarioNaFita.descontaGlobal_compor` (proof elided · prova elidida)

```lean
private theorem descontaGlobal_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**theorem** `TGLExt.PomboBinarioNaFita.descontaGlobal_leGlobal_eval` (proof elided · prova elidida)

> Guarda o contador global até o primeiro separador.

```lean
private theorem descontaGlobal_leGlobal_eval (g : ℕ) (rest saida trabalho : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step descontaGlobalProgram))^[2 * g + 1]
      (some (descontaGlobalCfg .leGlobal (codificaContadorPombo g ++ rest)
        saida trabalho [] buffer)) =
      some (descontaGlobalCfg .leK rest saida
        ((List.replicate g Simbolo.tick).reverse ++ trabalho) [] (some Simbolo.sep)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.descontaGlobal_emiteGlobal_eval` (proof elided · prova elidida)

> Emite o global restante e seu separador, esvaziando `work₁`.

```lean
private theorem descontaGlobal_emiteGlobal_eval (trabalho entrada saida trabalho₂ : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step descontaGlobalProgram))^[2 * trabalho.length + 2]
      (some (descontaGlobalCfg .emiteGlobal entrada saida trabalho trabalho₂ buffer)) =
      some (descontaGlobalCfg .emiteK entrada
        (Simbolo.sep :: trabalho.reverse ++ saida) [] trabalho₂) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.descontaGlobal_descontaEmite_eval` (proof elided · prova elidida)

> Desconta `1+2*k` e já emite o novo global.  A composição com a emissão evita
> expulsar um buffer intermediário dependente da saturação.

```lean
private theorem descontaGlobal_descontaEmite_eval (k g : ℕ)
    (rest saida trabalho₂ : List Simbolo) (buffer : Option Simbolo) :
    (flip Option.bind (step descontaGlobalProgram))^[
      4 * k + 2 + (2 * (g - (1 + 2 * k)) + 2)]
      (some (descontaGlobalCfg .leK (codificaContadorPombo k ++ rest)
        saida (List.replicate g Simbolo.tick) trabalho₂ buffer)) =
      some (descontaGlobalCfg .emiteK rest
        (Simbolo.sep :: (List.replicate (g - (1 + 2 * k)) Simbolo.tick).reverse ++ saida)
        [] ((List.replicate k Simbolo.tick).reverse ++ trabalho₂)) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.descontaGlobal_emiteK_eval` (proof elided · prova elidida)

> Emite `k` e seu separador, esvaziando `work₂`.

```lean
private theorem descontaGlobal_emiteK_eval (trabalho entrada saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step descontaGlobalProgram))^[2 * trabalho.length + 2]
      (some (descontaGlobalCfg .emiteK entrada saida [] trabalho none buffer)) =
      some (descontaGlobalCfg .copiaResto entrada
        (Simbolo.sep :: trabalho.reverse ++ saida) [] []) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.descontaGlobal_copiaResto_eval` (proof elided · prova elidida)

> Copia `q,p,i`, a fórmula e o status sem qualquer alteração.

```lean
private theorem descontaGlobal_copiaResto_eval (rest saida : List Simbolo)
    (buffer : Option Simbolo) :
    (flip Option.bind (step descontaGlobalProgram))^[2 * rest.length + 1]
      (some (descontaGlobalCfg .copiaResto rest saida [] [] buffer)) =
      some (descontaGlobalCfg .fim [] (rest.reverse ++ saida) [] []) := …
```

**def** `TGLExt.PomboBinarioNaFita.descontaGlobalReversaSteps`

> Relógio exato da reescrita reversa, com `R` igual ao sufixo após `global,k`.

```lean
def descontaGlobalReversaSteps (s : EstadoPomboSerial) : ℕ :=
  let R := codificaContadorPombo s.q ++ codificaContadorPombo s.p ++
    codificaContadorPombo s.i ++ codificaSoFormula s.resto ++ codificaStatusPombo s.status
  2 * s.global + 6 * s.k + 2 * (s.global - custoCelulaPomboGlobal s.k) +
    2 * R.length + 9
```

**def** `TGLExt.PomboBinarioNaFita.descontaGlobalReversa_run`

> Execução completa do desconto, ainda com a palavra de saída reversa.

```lean
def descontaGlobalReversa_run (s : EstadoPomboSerial) :
    EvalsToInTime (step descontaGlobalProgram)
      (initialCfg descontaGlobalProgram (codificaPomboSerial s))
      (some (haltCfg descontaGlobalProgram
        (codificaPomboSerial (descontaGlobalPombo s)).reverse))
      (descontaGlobalReversaSteps s) := …
```

**theorem** `TGLExt.PomboBinarioNaFita.descontaGlobalReversaSteps_le` (proof elided · prova elidida)

> Cota linear no tamanho do estado serializado.

```lean
theorem descontaGlobalReversaSteps_le (s : EstadoPomboSerial) :
    descontaGlobalReversaSteps s ≤ 6 * (codificaPomboSerial s).length + 9 := …
```

**def** `TGLExt.PomboBinarioNaFita.descontaGlobalReversa_computaEmTempoPolinomial`

> TM2 de tempo polinomial que, com entrada `codificaPomboSerial s`, escreve a fita de
> `descontaGlobalPombo s` reversa, em no máximo `6·|codificaPomboSerial s| + 9` passos.

```lean
noncomputable def descontaGlobalReversa_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial id
      (fun s => (codificaPomboSerial (descontaGlobalPombo s)).reverse) := …
```

**def** `TGLExt.PomboBinarioNaFita.descontaGlobalPombo_computaEmTempoPolinomial`

> TM2 de tempo polinomial de `codificaPomboSerial s` a
> `codificaPomboSerial (descontaGlobalPombo s)`: a máquina direta, que devolve a fita reversa,
> composta com a inversão.

```lean
noncomputable def descontaGlobalPombo_computaEmTempoPolinomial :
    Turing.TM2ComputableInPolyTime codificaPomboSerial codificaPomboSerial
      descontaGlobalPombo := by
  let composed := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    descontaGlobalReversa_computaEmTempoPolinomial
    (reverse_computableInPolyTime (Γ := Simbolo))
  let M := Classical.choice composed
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro s
  have h := M.outputsFun s
  simpa [Function.comp_def] using h
```

