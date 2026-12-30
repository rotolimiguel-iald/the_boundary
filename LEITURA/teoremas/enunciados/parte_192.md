<!-- LEITURA · gerado por tools/custodia_g1/leitura_ia.py; não editar · selo v421 -->
# The statements of the kernel · os enunciados do kernel — part 192 of 224 · parte 192 de 224

Every declaration of every module: its docstring and its STATEMENT, with the proof elided (`:= …`). The kernel proves; here you read what it proves. Textual reading of the .lean sources (the audited list is the proof manifest). · Cada declaração com a docstring e o enunciado; a prova elidida.

- previous · anterior: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_191.md · next · seguinte: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/teoremas/enunciados/parte_193.md · the guide · o guia: https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/LEITURA/LEIA_PRIMEIRO.md

---

### `TGLExt.APassadaDoFiltro` · v421 · 39 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDoFiltro.lean)

> # A passada do filtro marcado
>
> A entrada contém as cláusulas e os lados em ordem reversa. A saída começa com `sep` e `fimF`.
> Um bloco marcado `um` é descartado. Em um bloco `fimC`, o terminador é emitido; cada lado marcado
> `zero` é omitido e cada lado restante tem seus ticks emitidos antes da cabeça. Como `pushOutput`
> acrescenta à esquerda, a saída final já é a fita canônica da fórmula filtrada.
>
> Prova-se `filtro_run`: de `formulaMarcada (o, f)`, a máquina para com a fita de
> `propagaCom o f` na saída em no máximo `3 · |formulaMarcada (o, f)| + 4` passos; daí
> `a_passada_do_filtro : PassadaDoFiltro`.

**inductive** `TGLExt.APassadaDoFiltro.FiltroLabel`

> Controle finito; apenas cabeças e símbolos já lidos aparecem nos rótulos.

```lean
inductive FiltroLabel : Type
  | empurraSep | empurraFimF | inicio | emiteFimC
  | ticks (cabeca : Simbolo) | emiteTick (cabeca : Simbolo)
  | emiteCabeca (cabeca proximo : Simbolo) | emiteCabecaFinal (cabeca : Simbolo)
  | pendente (proximo : Simbolo) | pulaZero | descarta | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.APassadaDoFiltro.despacha`

> O símbolo já lido determina a próxima fase sem devolver nada à entrada.

```lean
private def despacha : Simbolo → FiltroLabel
  | .zero => .pulaZero
  | .um => .descarta
  | .litT => .ticks .litT
  | .litF => .ticks .litF
  | .fimC => .emiteFimC
  | _ => .inicio
```

**def** `TGLExt.APassadaDoFiltro.filtroProgram`

> Programa reversor do filtro, sem trabalho e sem contadores.

```lean
def filtroProgram : Program Simbolo Simbolo where
  Label := FiltroLabel
  main := .empurraSep
  op
    | .empurraSep => .pushOutput .sep .empurraFimF
    | .empurraFimF => .pushOutput .fimF .inicio
    | .inicio => .popInput .fim (fun s => despacha s)
    | .emiteFimC => .pushOutput .fimC .inicio
    | .ticks cabeca => .popInput (.emiteCabecaFinal cabeca) fun
        | .tick => .emiteTick cabeca
        | s => .emiteCabeca cabeca s
    | .emiteTick cabeca => .pushOutput .tick (.ticks cabeca)
    | .emiteCabeca cabeca proximo => .pushOutput cabeca (.pendente proximo)
    | .emiteCabecaFinal cabeca => .pushOutput cabeca .fim
    | .pendente proximo => .jump (despacha proximo)
    | .pulaZero => .popInput .fim fun
        | .tick => .pulaZero
        | s => despacha s
    | .descarta => .popInput .fim fun
        | .fimC => .emiteFimC
        | _ => .descarta
    | .fim => .halt
```

**def** `TGLExt.APassadaDoFiltro.filtroCfg`

> Configuração sem trabalho nem contadores, com entrada, saída e buffer explícitos.

```lean
def filtroCfg (rotulo : FiltroLabel) (entrada saida : List Simbolo)
    (buffer : Option Simbolo := none) : BuilderCfg filtroProgram :=
  { initialCfg filtroProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    output := saida }
```

**theorem** `TGLExt.APassadaDoFiltro.filtro_compor` (proof elided · prova elidida)

```lean
private theorem filtro_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.APassadaDoFiltro.filtro_evals`

```lean
private def filtro_evals {c d : BuilderCfg filtroProgram} {n : ℕ}
    (h : (flip Option.bind (step filtroProgram))^[n] (some c) = some d) :
    EvalsToInTime (step filtroProgram) c (some d) n :=
  ⟨⟨n, h⟩, le_rfl⟩
```

**def** `TGLExt.APassadaDoFiltro.filtroInicio`

```lean
  private def filtroInicio : List Simbolo → List Simbolo → List Simbolo
    | [], saida => saida
    | s :: rest, saida =>
        match s with
        | .zero => filtroZero rest saida
        | .um => filtroDescarta rest saida
        | .litT => filtroTicks .litT rest saida
        | .litF => filtroTicks .litF rest saida
        | .fimC => filtroInicio rest (Simbolo.fimC :: saida)
        | _ => filtroInicio rest saida
```

**def** `TGLExt.APassadaDoFiltro.filtroTicks`

```lean
  private def filtroTicks (cabeca : Simbolo) : List Simbolo → List Simbolo → List Simbolo
    | [], saida => cabeca :: saida
    | s :: rest, saida =>
        match s with
        | .tick => filtroTicks cabeca rest (Simbolo.tick :: saida)
        | .zero => filtroZero rest (cabeca :: saida)
        | .um => filtroDescarta rest (cabeca :: saida)
        | .litT => filtroTicks .litT rest (cabeca :: saida)
        | .litF => filtroTicks .litF rest (cabeca :: saida)
        | .fimC => filtroInicio rest (Simbolo.fimC :: cabeca :: saida)
        | _ => filtroInicio rest (cabeca :: saida)
```

**def** `TGLExt.APassadaDoFiltro.filtroZero`

```lean
  private def filtroZero : List Simbolo → List Simbolo → List Simbolo
    | [], saida => saida
    | s :: rest, saida =>
        match s with
        | .tick => filtroZero rest saida
        | .zero => filtroZero rest saida
        | .um => filtroDescarta rest saida
        | .litT => filtroTicks .litT rest saida
        | .litF => filtroTicks .litF rest saida
        | .fimC => filtroInicio rest (Simbolo.fimC :: saida)
        | _ => filtroInicio rest saida
```

**def** `TGLExt.APassadaDoFiltro.filtroDescarta`

```lean
  private def filtroDescarta : List Simbolo → List Simbolo → List Simbolo
    | [], saida => saida
    | s :: rest, saida =>
        match s with
        | .fimC => filtroInicio rest (Simbolo.fimC :: saida)
        | _ => filtroDescarta rest saida
```

**def** `filtroNaFita`

> A função total da máquina, incluindo os dois símbolos iniciais da saída.

```lean
private def filtroNaFita (entrada : List Simbolo) : List Simbolo :=
  filtroInicio entrada [Simbolo.fimF, Simbolo.sep]
```

**def** `filtroInicio_run`

```lean
  private def filtroInicio_run (entrada saida : List Simbolo) (buffer : Option Simbolo) :
      EvalsToInTime (step filtroProgram)
        (filtroCfg .inicio entrada saida buffer)
        (some (haltCfg filtroProgram (filtroInicio entrada saida)))
        (3 * entrada.length + 2) := …
```

**def** `filtroTicks_run`

```lean
  private def filtroTicks_run (cabeca : Simbolo) (entrada saida : List Simbolo)
      (buffer : Option Simbolo) :
      EvalsToInTime (step filtroProgram)
        (filtroCfg (.ticks cabeca) entrada saida buffer)
        (some (haltCfg filtroProgram (filtroTicks cabeca entrada saida)))
        (3 * entrada.length + 4) := …
```

**def** `filtroZero_run`

```lean
  private def filtroZero_run (entrada saida : List Simbolo) (buffer : Option Simbolo) :
      EvalsToInTime (step filtroProgram)
        (filtroCfg .pulaZero entrada saida buffer)
        (some (haltCfg filtroProgram (filtroZero entrada saida)))
        (3 * entrada.length + 2) := …
```

**def** `filtroDescarta_run`

```lean
  private def filtroDescarta_run (entrada saida : List Simbolo) (buffer : Option Simbolo) :
      EvalsToInTime (step filtroProgram)
        (filtroCfg .descarta entrada saida buffer)
        (some (haltCfg filtroProgram (filtroDescarta entrada saida)))
        (3 * entrada.length + 2) := …
```

**def** `filtroNaFita_run`

> Execução total da função da fita, com cota linear `3N+4`.

```lean
private def filtroNaFita_run (entrada : List Simbolo) :
    EvalsToInTime (step filtroProgram)
      (initialCfg filtroProgram entrada)
      (some (haltCfg filtroProgram (filtroNaFita entrada)))
      (3 * entrada.length + 4) := by
  have h2 : (flip Option.bind (step filtroProgram))^[2]
      (some (initialCfg filtroProgram entrada)) =
      some (filtroCfg .inicio entrada [Simbolo.fimF, Simbolo.sep] none) := by rfl
  have h := EvalsToInTime.trans (step filtroProgram) _ _ _ _ _
    (filtro_evals h2) (filtroInicio_run entrada [Simbolo.fimF, Simbolo.sep] none)
  exact ⟨⟨h.steps, by simpa [filtroNaFita] using h.evals_in_steps⟩,
    by simpa using h.steps_le_m⟩
```

**def** `codificaLadoFiltrado`

> Um lado omitido tem codificação vazia; outro lado conserva sua codificação canônica.

```lean
private def codificaLadoFiltrado (o : Option ℕ) (p : ℕ × Bool) : List Simbolo :=
  if caiOLado o p then [] else codificaLiteral p
```

**def** `codificaClausulaFiltrada`

> Uma cláusula que cai tem codificação vazia; outra tem seus lados filtrados.

```lean
private def codificaClausulaFiltrada (o : Option ℕ) (C : List (ℕ × Bool)) : List Simbolo :=
  if caiAClausula o C then []
  else codificaClausula (C.filter (fun p => !(caiOLado o p)))
```

**def** `CabecaNaoTick`

> A cabeça da continuação não é um tick.

```lean
private def CabecaNaoTick : List Simbolo → Prop
  | [] => True
  | s :: _ => s ≠ Simbolo.tick
```

**def** `CabecaBloco`

> A continuação está vazia ou começa por um marcador de bloco.

```lean
private def CabecaBloco : List Simbolo → Prop
  | [] => True
  | s :: _ => s = Simbolo.fimC ∨ s = Simbolo.um
```

**theorem** `cabecaBloco_naoTick` (proof elided · prova elidida)

```lean
private theorem cabecaBloco_naoTick (rest : List Simbolo) (h : CabecaBloco rest) :
    CabecaNaoTick rest := …
```

**theorem** `filtroTicks_replicate` (proof elided · prova elidida)

> Após ticks, a fase de cabeça emite a cabeça e retoma a continuação.

```lean
private theorem filtroTicks_replicate (cabeca : Simbolo) (i : ℕ) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    filtroTicks cabeca (List.replicate i Simbolo.tick ++ rest) saida =
      filtroInicio rest (cabeca :: List.replicate i Simbolo.tick ++ saida) := …
```

**theorem** `filtroZero_replicate` (proof elided · prova elidida)

> Após os ticks de `zero`, nada é emitido e a continuação é retomada.

```lean
private theorem filtroZero_replicate (i : ℕ) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    filtroZero (List.replicate i Simbolo.tick ++ rest) saida = filtroInicio rest saida := …
```

**theorem** `filtro_lado` (proof elided · prova elidida)

> Um lado marcado acrescenta exatamente sua codificação filtrada à saída.

```lean
private theorem filtro_lado (o : Option ℕ) (p : ℕ × Bool) (rest saida : List Simbolo)
    (h : CabecaNaoTick rest) :
    filtroInicio (ladoMarcado o p ++ rest) saida =
      filtroInicio rest (codificaLadoFiltrado o p ++ saida) := …
```

**theorem** `cabecaNaoTick_lados` (proof elided · prova elidida)

> Uma lista de lados seguida de blocos nunca começa por tick.

```lean
private theorem cabecaNaoTick_lados (o : Option ℕ) (lados : List (ℕ × Bool))
    (rest : List Simbolo) (h : CabecaBloco rest) :
    CabecaNaoTick (lados.flatMap (ladoMarcado o) ++ rest) := …
```

**theorem** `filtro_lados` (proof elided · prova elidida)

> Processar lados em uma ordem acrescenta suas codificações na ordem reversa.

```lean
private theorem filtro_lados (o : Option ℕ) (lados : List (ℕ × Bool))
    (rest saida : List Simbolo) (h : CabecaBloco rest) :
    filtroInicio (lados.flatMap (ladoMarcado o) ++ rest) saida =
      filtroInicio rest (lados.reverse.flatMap (codificaLadoFiltrado o) ++ saida) := …
```

**theorem** `fimC_fora_ladoMarcado` (proof elided · prova elidida)

> Um lado marcado não contém `fimC`.

```lean
private theorem fimC_fora_ladoMarcado (o : Option ℕ) (p : ℕ × Bool) :
    Simbolo.fimC ∉ ladoMarcado o p := …
```

**theorem** `fimC_fora_lados` (proof elided · prova elidida)

> Uma lista de lados marcados não contém `fimC`.

```lean
private theorem fimC_fora_lados (o : Option ℕ) (lados : List (ℕ × Bool)) :
    Simbolo.fimC ∉ lados.flatMap (ladoMarcado o) := …
```

**theorem** `filtroDescarta_resto` (proof elided · prova elidida)

> Na fronteira de um bloco descartado, `descarta` e `inicio` coincidem.

```lean
private theorem filtroDescarta_resto (rest saida : List Simbolo) (h : CabecaBloco rest) :
    filtroDescarta rest saida = filtroInicio rest saida := …
```

**theorem** `filtroDescarta_semFimC` (proof elided · prova elidida)

> Descartar uma palavra sem `fimC` leva à continuação da fórmula.

```lean
private theorem filtroDescarta_semFimC (xs rest saida : List Simbolo)
    (hC : Simbolo.fimC ∉ xs) (hrest : filtroDescarta rest saida = filtroInicio rest saida) :
    filtroDescarta (xs ++ rest) saida = filtroInicio rest saida := …
```

**theorem** `codificaCorpoFiltrado` (proof elided · prova elidida)

> O corpo filtrado pela máquina é o corpo filtrado pela definição de `propagaCom`.

```lean
private theorem codificaCorpoFiltrado (o : Option ℕ) (C : List (ℕ × Bool)) :
    C.flatMap (codificaLadoFiltrado o) =
      (C.filter (fun p => !(caiOLado o p))).flatMap codificaLiteral := …
```

**theorem** `filtro_clausula` (proof elided · prova elidida)

> Um bloco marcado acrescenta exatamente sua cláusula filtrada à saída.

```lean
private theorem filtro_clausula (o : Option ℕ) (C : List (ℕ × Bool))
    (rest saida : List Simbolo) (h : CabecaBloco rest) :
    filtroInicio (clausulaMarcada o C ++ rest) saida =
      filtroInicio rest (codificaClausulaFiltrada o C ++ saida) := …
```

**theorem** `cabecaBloco_blocos` (proof elided · prova elidida)

> Uma sequência reversa de blocos tem uma continuação vazia ou marcada.

```lean
private theorem cabecaBloco_blocos (o : Option ℕ) (f : FormulaCrua) :
    CabecaBloco (f.reverse.flatMap (clausulaMarcada o)) := …
```

**theorem** `filtro_formula` (proof elided · prova elidida)

> A varredura dos blocos produz a fórmula filtrada antes da saída já acumulada.

```lean
private theorem filtro_formula (o : Option ℕ) (f : FormulaCrua) (saida : List Simbolo) :
    filtroInicio (f.reverse.flatMap (clausulaMarcada o)) saida =
      f.flatMap (codificaClausulaFiltrada o) ++ saida := …
```

**theorem** `flatMap_codificaClausulaFiltrada` (proof elided · prova elidida)

> A codificação por blocos coincide com a codificação de `propagaCom`.

```lean
private theorem flatMap_codificaClausulaFiltrada (o : Option ℕ) (f : FormulaCrua) :
    f.flatMap (codificaClausulaFiltrada o) = (propagaCom o f).flatMap codificaClausula := …
```

**theorem** `filtroNaFita_canonica` (proof elided · prova elidida)

> Na entrada marcada canônica, a função da máquina é a fita da fórmula filtrada.

```lean
private theorem filtroNaFita_canonica (p : Option ℕ × FormulaCrua) :
    filtroNaFita (formulaMarcada p) = codificaSoFormula (propagaCom p.1 p.2) := …
```

**def** `filtro_run`

> Execução da passada em todo par tipado, com recursos limpos e cota linear.

```lean
def filtro_run (p : Option ℕ × FormulaCrua) :
    EvalsToInTime (step filtroProgram)
      (initialCfg filtroProgram (formulaMarcada p))
      (some (haltCfg filtroProgram (codificaSoFormula (propagaCom p.1 p.2))))
      (3 * (formulaMarcada p).length + 4) := by
  have h := filtroNaFita_run (formulaMarcada p)
  rw [filtroNaFita_canonica] at h
  exact h
```

**def** `filtro_computaEmTempoPolinomial`

> A passada do filtro tem TM2 de tempo polinomial, com relógio `3N+4`.

```lean
noncomputable def filtro_computaEmTempoPolinomial :
    TM2ComputableInPolyTime formulaMarcada codificaSoFormula
      (fun p : Option ℕ × FormulaCrua => propagaCom p.1 p.2) := …
```

**theorem** `a_passada_do_filtro` (proof elided · prova elidida)

> A passada da fórmula marcada à fita de `propagaCom o f` existe.

```lean
theorem a_passada_do_filtro : PassadaDoFiltro := …
```

### `TGLExt.APassadaDoInverso` · v421 · 11 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDoInverso.lean)

> # A passada da inversão
>
> Um laço local troca `litT` e `litF` e preserva os demais símbolos. Cada símbolo é emitido uma vez,
> com custo um. A comutação com os codecs mostra que o resultado é a fita da fórmula invertida.
>
> Prova-se `a_passada_do_inverso : PassadaDoInverso`: uma TM2 de tempo polinomial leva a fita da
> fórmula à fita de `inverte f`.

**def** `TGLExt.APassadaDoInverso.inverteSimbolo`

> A troca dos dois marcadores de literal; todos os demais símbolos ficam iguais.

```lean
private def inverteSimbolo : Simbolo → Simbolo
  | .litT => .litF
  | .litF => .litT
  | s => s
```

**abbrev** `TGLExt.APassadaDoInverso.inverteLado`

> O lado com a polaridade trocada.

```lean
private abbrev inverteLado (p : ℕ × Bool) : ℕ × Bool := (p.1, !p.2)
```

**def** `TGLExt.APassadaDoInverso.inversoBody`

> Corpo local do laço: uma emissão por símbolo e custo unitário.

```lean
private def inversoBody : LoopBody Simbolo Simbolo where
  emit s := [inverteSimbolo s]
  cost _ := 1
  emit_length_le_cost := by
    intro s
    cases s <;> rfl
```

**theorem** `TGLExt.APassadaDoInverso.flatMap_inverteSimbolo` (proof elided · prova elidida)

> Emitir um símbolo por item é o mapa local correspondente.

```lean
private theorem flatMap_inverteSimbolo (w : List Simbolo) :
    w.flatMap (fun s => [inverteSimbolo s]) = w.map inverteSimbolo := …
```

**theorem** `TGLExt.APassadaDoInverso.map_codificaLiteral` (proof elided · prova elidida)

> O mapa local troca a polaridade codificada de um literal.

```lean
private theorem map_codificaLiteral (p : ℕ × Bool) :
    (codificaLiteral p).map inverteSimbolo = codificaLiteral (inverteLado p) := …
```

**theorem** `TGLExt.APassadaDoInverso.map_codificaClausula` (proof elided · prova elidida)

> O mapa local comuta com a codificação de uma cláusula.

```lean
private theorem map_codificaClausula (C : List (ℕ × Bool)) :
    (codificaClausula C).map inverteSimbolo = codificaClausula (C.map inverteLado) := …
```

**theorem** `TGLExt.APassadaDoInverso.fita_cons` (proof elided · prova elidida)

> A fita de uma fórmula não vazia é a primeira cláusula seguida da fita da cauda.

```lean
private theorem fita_cons (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := …
```

**theorem** `TGLExt.APassadaDoInverso.map_codificaSoFormula_inverte` (proof elided · prova elidida)

> O mapa local comuta com a codificação da fórmula invertida.

```lean
private theorem map_codificaSoFormula_inverte (f : FormulaCrua) :
    (codificaSoFormula f).map inverteSimbolo = codificaSoFormula (inverte f) := …
```

**theorem** `TGLExt.APassadaDoInverso.laco_inverte_fita` (proof elided · prova elidida)

> O laço local leva a fita de `f` à fita de `inverte f`.

```lean
private theorem laco_inverte_fita (f : FormulaCrua) :
    (codificaSoFormula f).flatMap inversoBody.emit = codificaSoFormula (inverte f) := …
```

**def** `TGLExt.APassadaDoInverso.inverso_computaEmTempoPolinomial`

> A inversão tem TM2 de tempo polinomial, herdando o relógio linear do laço local.

```lean
noncomputable def inverso_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula inverte := by
  let M := boundedLoop_computableInPolyTime inversoBody
  refine
    { tm := M.tm
      inputAlphabet := M.inputAlphabet
      outputAlphabet := M.outputAlphabet
      time := M.time
      outputsFun := ?_ }
  intro f
  have h := M.outputsFun (codificaSoFormula f)
  rw [laco_inverte_fita] at h
  exact h
```

**theorem** `TGLExt.APassadaDoInverso.a_passada_do_inverso` (proof elided · prova elidida)

> A passada da fita da fórmula à fita da fórmula invertida existe.

```lean
theorem a_passada_do_inverso : PassadaDoInverso := …
```

### `TGLExt.APassadaDosDoisADois` · v421 · 110 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APassadaDosDoisADois.lean)

> # A corrente de letras novas para a expansão em duplas
>
> Para `l₁,…,l_k`, a corrente usa `lᵢ∨sᵢ`, `¬sᵢ∨sᵢ₊₁` e `¬sᵢ∨lᵢ₊₁`. Se `lᵢ` falha,
> `sᵢ` fica verdadeiro; a propagação e a segunda amarra forçam todos os lados posteriores. Assim a
> corrente representa que nenhum par tem seus dois lados falsos. A construção da leitura usa apenas
> atualizações em posições frescas e injetivas.
>
> Prova-se `a_passada_dos_dois_a_dois : PassadaDosDoisADois`: uma TM2 de tempo polinomial leva a
> fita da fórmula à fita de `comPares f`, que só tem cláusulas de até dois lados
> (`comPares_tem_asSetas`) e tem o mesmo sentido de `doisADois f` (`comPares_mesmo_sentido`).

**def** `TGLExt.APassadaDosDoisADois.correnteDe`

> A corrente associada a uma cláusula, com posições novas dadas por `s`.

```lean
private def correnteDe (s : ℕ → ℕ) (pos : ℕ) : List (ℕ × Bool) → FormulaCrua
  | [] => []
  | [p] => [[p, (s pos, true)]]
  | p :: q :: C =>
      [[p, (s pos, true)],
       [(s pos, false), (s (pos + 1), true)],
       [(s pos, false), q]] ++ correnteDe s (pos + 1) (q :: C)
```

**def** `TGLExt.APassadaDosDoisADois.Frescos`

> Toda letra da cláusula é diferente de toda letra nova.

```lean
private def Frescos (s : ℕ → ℕ) (C : List (ℕ × Bool)) : Prop :=
  ∀ p ∈ C, ∀ n, p.1 ≠ s n
```

**def** `TGLExt.APassadaDosDoisADois.atual`

> O bit que registra se já houve uma falha, incluindo o lado atual.

```lean
private def atual (a : Bool) (x : ℕ → Bool) (p : ℕ × Bool) : Bool :=
  a || !decide (x p.1 = p.2)
```

**def** `TGLExt.APassadaDosDoisADois.leituraCorrente`

> A leitura que preenche as posições novas pela propagação das falhas.

```lean
private def leituraCorrente (x : ℕ → Bool) (s : ℕ → ℕ) (a : Bool) (pos : ℕ) :
    List (ℕ × Bool) → ℕ → Bool
  | [] => x
  | p :: C =>
      Function.update (leituraCorrente x s (atual a x p) (pos + 1) C)
        (s pos) (atual a x p)
```

**theorem** `TGLExt.APassadaDosDoisADois.leituraCorrente_fora` (proof elided · prova elidida)

> Uma posição fresca não é alterada pelas atualizações da corrente.

```lean
private theorem leituraCorrente_fora (s : ℕ → ℕ) (x : ℕ → Bool) (a : Bool) (pos : ℕ)
    (C : List (ℕ × Bool)) (i : ℕ) (hi : ∀ n, i ≠ s n) :
    leituraCorrente x s a pos C i = x i := …
```

**theorem** `TGLExt.APassadaDosDoisADois.leituraCorrente_atual` (proof elided · prova elidida)

> Na cabeça da corrente, a posição nova contém exatamente o bit de falha atualizado.

```lean
private theorem leituraCorrente_atual (s : ℕ → ℕ) (x : ℕ → Bool) (a : Bool) (pos : ℕ)
    (p : ℕ × Bool) (C : List (ℕ × Bool)) :
    leituraCorrente x s a pos (p :: C) (s pos) = atual a x p := …
```

**theorem** `TGLExt.APassadaDosDoisADois.leituraCorrente_proximo` (proof elided · prova elidida)

> Na posição seguinte, a leitura contém a propagação do bit atual pelo próximo lado.

```lean
private theorem leituraCorrente_proximo (s : ℕ → ℕ) (hs : Function.Injective s)
    (x : ℕ → Bool) (a : Bool) (pos : ℕ) (p q : ℕ × Bool) (C : List (ℕ × Bool)) :
    leituraCorrente x s a pos (p :: q :: C) (s (pos + 1)) = atual (atual a x p) x q := …
```

**theorem** `TGLExt.APassadaDosDoisADois.posteriores_de_marcado` (proof elided · prova elidida)

> Se a posição atual está marcada, todos os lados posteriores são cumpridos.

```lean
private theorem posteriores_de_marcado (s : ℕ → ℕ) (pos : ℕ) (p : ℕ × Bool)
    (C : List (ℕ × Bool)) (y : ℕ → Bool)
    (h : ENome (correnteDe s pos (p :: C)) y) (hs : y (s pos) = true) :
    ∀ q ∈ C, y q.1 = q.2 := …
```

**theorem** `TGLExt.APassadaDosDoisADois.pares_de_corrente` (proof elided · prova elidida)

> Todo Nome da corrente é um Nome da expansão em duplas.

```lean
private theorem pares_de_corrente (s : ℕ → ℕ) (C : List (ℕ × Bool)) (pos : ℕ) (y : ℕ → Bool)
    (h : ENome (correnteDe s pos C) y) : ENome (doisADoisDe C) y := …
```

**theorem** `TGLExt.APassadaDosDoisADois.cauda_cumprida` (proof elided · prova elidida)

> Uma falha anterior força todos os lados da cauda; uma falha atual tem o mesmo efeito pelas duplas.

```lean
private theorem cauda_cumprida (x : ℕ → Bool) (a : Bool) (p : ℕ × Bool) (C : List (ℕ × Bool))
    (hpairs : ENome (doisADoisDe (p :: C)) x)
    (hant : a = true → ∀ q ∈ C, x q.1 = q.2) (hAt : atual a x p = true) :
    ∀ q ∈ C, x q.1 = q.2 := …
```

**theorem** `TGLExt.APassadaDosDoisADois.corrente_fora_da_posicao` (proof elided · prova elidida)

> Nenhum lado da corrente posterior usa a posição atual.

```lean
private theorem corrente_fora_da_posicao (s : ℕ → ℕ) (hs : Function.Injective s) :
    ∀ (C : List (ℕ × Bool)) (pos k : ℕ), k < pos + 1 → Frescos s C →
      ∀ D ∈ correnteDe s (pos + 1) C, ∀ p ∈ D, p.1 ≠ s k := …
```

**theorem** `TGLExt.APassadaDosDoisADois.ENome_de_lados` (proof elided · prova elidida)

> `ENome` depende apenas dos valores dos lados presentes.

```lean
private theorem ENome_de_lados {f : FormulaCrua} {x y : ℕ → Bool}
    (h : ∀ p ∈ f.flatten, x p.1 = y p.1) (hx : ENome f x) : ENome f y := …
```

**theorem** `TGLExt.APassadaDosDoisADois.corrente_de_pares` (proof elided · prova elidida)

> Todo Nome das duplas se estende a um Nome da corrente.

```lean
private theorem corrente_de_pares (s : ℕ → ℕ) (hs : Function.Injective s) (x : ℕ → Bool) :
    ∀ (C : List (ℕ × Bool)) (a : Bool) (pos : ℕ), Frescos s C →
      ENome (doisADoisDe C) x → (a = true → ∀ q ∈ C, x q.1 = q.2) →
      ENome (correnteDe s pos C) (leituraCorrente x s a pos C) := …
```

**theorem** `TGLExt.APassadaDosDoisADois.corrente_asSetas` (proof elided · prova elidida)

> A corrente tem largura no máximo dois.

```lean
private theorem corrente_asSetas (s : ℕ → ℕ) (C : List (ℕ × Bool)) (pos : ℕ) :
    ∀ D ∈ correnteDe s pos C, D.length ≤ 2 := …
```

**theorem** `TGLExt.APassadaDosDoisADois.corrente_mesmo_sentido` (proof elided · prova elidida)

> Sob frescor e injetividade, a corrente e a expansão em duplas têm o mesmo sentido.

```lean
theorem corrente_mesmo_sentido (s : ℕ → ℕ) (hs : Function.Injective s) (C : List (ℕ × Bool))
    (pos : ℕ) (hfresh : Frescos s C) :
    SATcru (correnteDe s pos C) ↔ SATcru (doisADoisDe C) := …
```

**theorem** `TGLExt.APassadaDosDoisADois.corrente_tem_asSetas` (proof elided · prova elidida)

> A corrente produz somente cláusulas das setas.

```lean
theorem corrente_tem_asSetas (s : ℕ → ℕ) (C : List (ℕ × Bool)) (pos : ℕ) :
    AsSetas (correnteDe s pos C) := …
```

**theorem** `TGLExt.APassadaDosDoisADois.indice_le_soma` (proof elided · prova elidida)

> Uma letra de uma lista não supera a soma das letras da lista.

```lean
private theorem indice_le_soma (p : ℕ × Bool) :
    ∀ (l : List (ℕ × Bool)), p ∈ l → p.1 ≤ (l.map Prod.fst).sum := …
```

**theorem** `TGLExt.APassadaDosDoisADois.indice_menor_fita` (proof elided · prova elidida)

> O índice de um lado é menor que o comprimento da fita da fórmula.

```lean
private theorem indice_menor_fita {f : FormulaCrua} {p : ℕ × Bool}
    (hp : p ∈ f.flatten) : p.1 < (codificaSoFormula f).length := …
```

**def** `TGLExt.APassadaDosDoisADois.novas`

> As posições novas começam depois de todos os índices que cabem na fita.

```lean
private def novas (f : FormulaCrua) (n : ℕ) : ℕ := (codificaSoFormula f).length + n
```

**theorem** `TGLExt.APassadaDosDoisADois.novas_inj` (proof elided · prova elidida)

> A numeração das posições novas é injetiva.

```lean
private theorem novas_inj (f : FormulaCrua) : Function.Injective (novas f) := …
```

**theorem** `TGLExt.APassadaDosDoisADois.frescos_novas` (proof elided · prova elidida)

> Todas as letras originais são diferentes de todas as posições novas.

```lean
private theorem frescos_novas (f : FormulaCrua) :
    ∀ p ∈ f.flatten, ∀ n, p.1 ≠ novas f n := …
```

**def** `TGLExt.APassadaDosDoisADois.correntesDe`

> As correntes das cláusulas, com posições globais crescentes.

```lean
private def correntesDe (s : ℕ → ℕ) (pos : ℕ) : FormulaCrua → FormulaCrua
  | [] => []
  | C :: f => correnteDe s pos C ++ correntesDe s (pos + C.length) f
```

**def** `TGLExt.APassadaDosDoisADois.comPares`

> A forma global proposta para a passada dos lados dois a dois.

```lean
def comPares (f : FormulaCrua) : FormulaCrua := correntesDe (novas f) 0 f
```

**def** `TGLExt.APassadaDosDoisADois.leituraCorrentes`

> A leitura global: a corrente de uma cláusula é atualizada depois da leitura da cauda.

```lean
private def leituraCorrentes (x : ℕ → Bool) (s : ℕ → ℕ) (pos : ℕ) :
    FormulaCrua → ℕ → Bool
  | [] => x
  | C :: f =>
      leituraCorrente (leituraCorrentes x s (pos + C.length) f) s false pos C
```

**theorem** `TGLExt.APassadaDosDoisADois.ENome_append` (proof elided · prova elidida)

> Um Nome de uma concatenação é exatamente um Nome de cada parte.

```lean
private theorem ENome_append {a b : FormulaCrua} {x : ℕ → Bool} :
    ENome (a ++ b) x ↔ ENome a x ∧ ENome b x := …
```

**theorem** `TGLExt.APassadaDosDoisADois.correntes_para_pares` (proof elided · prova elidida)

> Um Nome da corrente global é um Nome de todos os pares, sem trocar a leitura.

```lean
private theorem correntes_para_pares (s : ℕ → ℕ) (x : ℕ → Bool) :
    ∀ (f : FormulaCrua) (pos : ℕ), ENome (correntesDe s pos f) x → ENome (doisADois f) x := …
```

**theorem** `TGLExt.APassadaDosDoisADois.correntes_asSetas` (proof elided · prova elidida)

> Toda cláusula da corrente global tem no máximo dois lados.

```lean
private theorem correntes_asSetas (s : ℕ → ℕ) :
    ∀ (f : FormulaCrua) (pos : ℕ), AsSetas (correntesDe s pos f) := …
```

**theorem** `TGLExt.APassadaDosDoisADois.leituraCorrentes_fora` (proof elided · prova elidida)

> Uma posição que nunca é nova permanece fixa durante toda a leitura global.

```lean
private theorem leituraCorrentes_fora (s : ℕ → ℕ) (x : ℕ → Bool) :
    ∀ (f : FormulaCrua) (pos i : ℕ), (∀ n, i ≠ s n) →
      leituraCorrentes x s pos f i = x i := …
```

**theorem** `TGLExt.APassadaDosDoisADois.lado_de_doisADoisDe` (proof elided · prova elidida)

> Todo lado de uma dupla pertence à cláusula original.

```lean
private theorem lado_de_doisADoisDe (C : List (ℕ × Bool)) :
    ∀ D ∈ doisADoisDe C, ∀ p ∈ D, p ∈ C := …
```

**theorem** `TGLExt.APassadaDosDoisADois.lado_de_doisADois` (proof elided · prova elidida)

> Todo lado dos pares de uma fórmula pertence à fórmula original.

```lean
private theorem lado_de_doisADois {f : FormulaCrua} {p : ℕ × Bool}
    (hp : p ∈ (doisADois f).flatten) : p ∈ f.flatten := …
```

**theorem** `TGLExt.APassadaDosDoisADois.corrente_indices` (proof elided · prova elidida)

> Cada letra da corrente é original ou uma posição nova dentro do intervalo da cláusula.

```lean
private theorem corrente_indices (s : ℕ → ℕ) :
    ∀ (C : List (ℕ × Bool)) (pos : ℕ) (D : List (ℕ × Bool)),
      D ∈ correnteDe s pos C → ∀ p ∈ D,
        (∃ q ∈ C, p.1 = q.1) ∨
          ∃ k, pos ≤ k ∧ k < pos + C.length ∧ p.1 = s k := …
```

**theorem** `TGLExt.APassadaDosDoisADois.correntes_indices` (proof elided · prova elidida)

> Cada letra da corrente global é original ou pertence ao intervalo de posições da fórmula.

```lean
private theorem correntes_indices (s : ℕ → ℕ) :
    ∀ (f : FormulaCrua) (pos : ℕ) (D : List (ℕ × Bool)),
      D ∈ correntesDe s pos f → ∀ p ∈ D,
        (∃ q ∈ f.flatten, p.1 = q.1) ∨
          ∃ k, pos ≤ k ∧ k < pos + (f.map (fun C => C.length)).sum ∧ p.1 = s k := …
```

**theorem** `TGLExt.APassadaDosDoisADois.correntes_fora_antes` (proof elided · prova elidida)

> Nenhuma letra de uma corrente iniciada em `pos` é uma posição nova anterior a `pos`.

```lean
private theorem correntes_fora_antes (s : ℕ → ℕ) (hs : Function.Injective s)
    (f : FormulaCrua) (pos : ℕ)
    (hF : ∀ p ∈ f.flatten, ∀ n, p.1 ≠ s n) :
    ∀ p ∈ (correntesDe s pos f).flatten, ∀ k, k < pos → p.1 ≠ s k := …
```

**theorem** `TGLExt.APassadaDosDoisADois.leituraCorrente_preserva` (proof elided · prova elidida)

> A atualização das posições de uma cláusula preserva uma fórmula fora desse intervalo.

```lean
private theorem leituraCorrente_preserva (s : ℕ → ℕ) (x : ℕ → Bool) :
    ∀ (C : List (ℕ × Bool)) (target : FormulaCrua) (a : Bool) (pos : ℕ),
      (∀ p ∈ target.flatten, ∀ k, pos ≤ k → k < pos + C.length → p.1 ≠ s k) →
      ∀ p ∈ target.flatten, leituraCorrente x s a pos C p.1 = x p.1 := …
```

**theorem** `TGLExt.APassadaDosDoisADois.ENome_doisADoisDe_de_lados` (proof elided · prova elidida)

> A leitura dos pares de uma cláusula depende apenas dos lados originais.

```lean
private theorem ENome_doisADoisDe_de_lados {C : List (ℕ × Bool)} {x y : ℕ → Bool}
    (h : ∀ p ∈ C, x p.1 = y p.1) (hx : ENome (doisADoisDe C) x) :
    ENome (doisADoisDe C) y := …
```

**theorem** `TGLExt.APassadaDosDoisADois.ENome_doisADois_de_lados` (proof elided · prova elidida)

> A leitura dos pares de uma fórmula depende apenas dos lados originais.

```lean
private theorem ENome_doisADois_de_lados {f : FormulaCrua} {x y : ℕ → Bool}
    (h : ∀ p ∈ f.flatten, x p.1 = y p.1) (hx : ENome (doisADois f) x) :
    ENome (doisADois f) y := …
```

**theorem** `TGLExt.APassadaDosDoisADois.pares_para_correntes` (proof elided · prova elidida)

> Todo Nome dos pares se estende a um Nome da corrente global.

```lean
private theorem pares_para_correntes (s : ℕ → ℕ) (hs : Function.Injective s) :
    ∀ (f : FormulaCrua) (pos : ℕ) (x : ℕ → Bool),
      (∀ p ∈ f.flatten, ∀ n, p.1 ≠ s n) → ENome (doisADois f) x →
      ENome (correntesDe s pos f) (leituraCorrentes x s pos f) := …
```

**theorem** `TGLExt.APassadaDosDoisADois.comPares_mesmo_sentido` (proof elided · prova elidida)

> A forma global tem exatamente o mesmo sentido que os lados dois a dois.

```lean
theorem comPares_mesmo_sentido (f : FormulaCrua) :
    SATcru (comPares f) ↔ SATcru (doisADois f) := …
```

**theorem** `TGLExt.APassadaDosDoisADois.comPares_tem_asSetas` (proof elided · prova elidida)

> A forma global contém somente cláusulas das setas.

```lean
theorem comPares_tem_asSetas (f : FormulaCrua) : AsSetas (comPares f) := …
```

**def** `TGLExt.APassadaDosDoisADois.palavraBase`

> A palavra unária cujo comprimento é o da fita da fórmula.

```lean
private def palavraBase (f : FormulaCrua) : List Simbolo :=
  List.replicate (codificaSoFormula f).length Simbolo.tick
```

**def** `TGLExt.APassadaDosDoisADois.entradaBase`

> A entrada da corrente: a base unária seguida de uma cópia da fórmula.

```lean
private def entradaBase (f : FormulaCrua) : List Simbolo :=
  palavraBase f ++ codificaSoFormula f
```

**theorem** `TGLExt.APassadaDosDoisADois.flatMap_tick` (proof elided · prova elidida)

> Um corpo constante emite um tick por símbolo de qualquer palavra.

```lean
private theorem flatMap_tick (w : List Simbolo) :
    w.flatMap (corpoConstante [Simbolo.tick]).emit =
      List.replicate w.length Simbolo.tick := …
```

**theorem** `TGLExt.APassadaDosDoisADois.laco_palavraBase` (proof elided · prova elidida)

> Um tick por símbolo da fita produz exatamente a palavra da base.

```lean
private theorem laco_palavraBase (f : FormulaCrua) :
    (codificaSoFormula f).flatMap (corpoConstante [Simbolo.tick]).emit = palavraBase f := …
```

**def** `TGLExt.APassadaDosDoisADois.entradaBase_computaEmTempoPolinomial`

> A preparação da base e da cópia da fórmula tem TM2 polinomial.

```lean
noncomputable def entradaBase_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula id entradaBase := by
  let B := trocaEntrada
    (boundedLoop_computableInPolyTime (corpoConstante [Simbolo.tick])) codificaSoFormula
  let B' : TM2ComputableInPolyTime codificaSoFormula id palavraBase :=
    trocaSaida B (fun f => laco_palavraBase f)
  exact junta B' idFitaFormula
```

**def** `TGLExt.APassadaDosDoisADois.marcadorCorrente`

> O marcador de um literal, já com seu sinal.

```lean
private def marcadorCorrente (b : Bool) : Simbolo := if b then .litT else .litF
```

**def** `TGLExt.APassadaDosDoisADois.codificaPrincipalCorrente`

> A cláusula principal de um lado na posição relativa `pos`.

```lean
private def codificaPrincipalCorrente (base pos i : ℕ) (b : Bool) : List Simbolo :=
  codificaClausula [(i, b), (base + pos, true)]
```

**def** `TGLExt.APassadaDosDoisADois.clausulasDuplasCorrente`

> As três cláusulas emitidas quando `q` segue `p` na mesma cláusula.

```lean
private def clausulasDuplasCorrente (base pos : ℕ) (p q : ℕ × Bool) : FormulaCrua :=
  [[p, (base + pos, true)],
   [(base + pos, false), (base + (pos + 1), true)],
   [(base + pos, false), q]]
```

**def** `TGLExt.APassadaDosDoisADois.codificaDuploCorrente`

> A palavra das três cláusulas de um lado não final.

```lean
private def codificaDuploCorrente (base pos : ℕ) (p q : ℕ × Bool) : List Simbolo :=
  (clausulasDuplasCorrente base pos p q).flatMap codificaClausula
```

**inductive** `TGLExt.APassadaDosDoisADois.DestinoNovoCorrente`

> Os destinos possíveis depois de copiar e emitir o contador novo.

```lean
private inductive DestinoNovoCorrente : Type
  | principalFinal (proximo : Option Simbolo)
  | principalDuplo (c : Bool) (proximo : Option Simbolo)
  | amarraUmNeg (c : Bool) (proximo : Option Simbolo)
  | amarraUmPos (c : Bool) (proximo : Option Simbolo)
  | amarraDois (c : Bool) (proximo : Option Simbolo)
  deriving DecidableEq, Fintype
```

**inductive** `TGLExt.APassadaDosDoisADois.CorrenteLabel`

```lean
inductive CorrenteLabel : Type
  | cargaBase | incrementaBase | inicio
  | atual (b : Bool) | incrementaAtual (b : Bool)
  | seguinte (b c : Bool) | incrementaSeguinte (b c : Bool)
  | principal (b : Bool) (modo : Option Bool) (proximo : Option Simbolo)
  | ticksPrincipal (b : Bool) (modo : Option Bool) (proximo : Option Simbolo)
  | tickPrincipal (b : Bool) (modo : Option Bool) (proximo : Option Simbolo)
  | litNovoPrincipal (b : Bool) (modo : Option Bool) (proximo : Option Simbolo)
  | emiteNovo (destino : DestinoNovoCorrente)
  | guardaNovo (destino : DestinoNovoCorrente)
  | tickNovo (destino : DestinoNovoCorrente)
  | restauraNovo (destino : DestinoNovoCorrente)
  | incrementaRestauro (destino : DestinoNovoCorrente)
  | fimCPrincipalFinal (proximo : Option Simbolo)
  | avancaFinal (proximo : Option Simbolo)
  | despachaFinal (proximo : Option Simbolo)
  | fimCPrincipalDuplo (c : Bool) (proximo : Option Simbolo)
  | litFAmarraUm (c : Bool) (proximo : Option Simbolo)
  | positivoAmarraUm (c : Bool) (proximo : Option Simbolo)
  | avancaAmarraUm (c : Bool) (proximo : Option Simbolo)
  | fimCAmarraUm (c : Bool) (proximo : Option Simbolo)
  | negativoAmarraDois (c : Bool) (proximo : Option Simbolo)
  | voltaAmarraDois (c : Bool) (proximo : Option Simbolo)
  | avancaAmarraDois (c : Bool) (proximo : Option Simbolo)
  | ladoQ (c : Bool) (proximo : Option Simbolo)
  | ticksQ (c : Bool) (proximo : Option Simbolo)
  | tickQ (c : Bool) (proximo : Option Simbolo)
  | incrementaQ (c : Bool) (proximo : Option Simbolo)
  | fimCQ (c : Bool) (proximo : Option Simbolo)
  | depoisDuplo (c : Bool) (proximo : Option Simbolo)
  | finalF | finalSep | limpa | drena | fim
  deriving DecidableEq, Fintype
```

**def** `TGLExt.APassadaDosDoisADois.destinoPrincipal`

> O destino após a letra nova da cláusula principal.

```lean
private def destinoPrincipal (modo : Option Bool) (proximo : Option Simbolo) :
    DestinoNovoCorrente :=
  match modo with
  | none => .principalFinal proximo
  | some c => .principalDuplo c proximo
```

**def** `TGLExt.APassadaDosDoisADois.depoisNovoCorrente`

> O próximo rótulo depois de uma cópia emissora do índice novo.

```lean
private def depoisNovoCorrente (destino : DestinoNovoCorrente) : CorrenteLabel :=
  match destino with
  | .principalFinal proximo => .fimCPrincipalFinal proximo
  | .principalDuplo c proximo => .fimCPrincipalDuplo c proximo
  | .amarraUmNeg c proximo => .positivoAmarraUm c proximo
  | .amarraUmPos c proximo => .fimCAmarraUm c proximo
  | .amarraDois c proximo => .avancaAmarraDois c proximo
```

**def** `TGLExt.APassadaDosDoisADois.despachaDuploCorrente`

> Depois da cláusula principal, o próximo lado já lido ou o fim são despachados.

```lean
private def despachaDuploCorrente (c : Bool) (proximo : Option Simbolo) : CorrenteLabel :=
  match proximo with
  | some .litT => .seguinte c true
  | some .litF => .seguinte c false
  | _ => .principal c none proximo
```

**def** `TGLExt.APassadaDosDoisADois.correnteProgram`

> A corrente global com três contadores e uma fita de trabalho para cópia temporária.

```lean
def correnteProgram : Program Simbolo Simbolo where …
```

**def** `TGLExt.APassadaDosDoisADois.correnteCfg`

> Configuração completa; a segunda fita e o segundo buffer permanecem vazios.

```lean
def correnteCfg (rotulo : CorrenteLabel) (entrada saida trabalho : List Simbolo)
    (c1 c2 c3 : List Unit) (buffer : Option Simbolo := none) (teste : Bool := false) :
    BuilderCfg correnteProgram :=
  { initialCfg correnteProgram entrada with
    label := some rotulo
    buffer₁ := buffer
    test := teste
    output := saida
    work₁ := trabalho
    counter₁ := c1
    counter₂ := c2
    counter₃ := c3 }
```

**abbrev** `TGLExt.APassadaDosDoisADois.passoCorrente`

```lean
private abbrev passoCorrente : Option (BuilderCfg correnteProgram) → Option (BuilderCfg correnteProgram) :=
  flip Option.bind (step correnteProgram)
```

**theorem** `TGLExt.APassadaDosDoisADois.corrente_compor` (proof elided · prova elidida)

```lean
private theorem corrente_compor {α : Type} (F : Option α → Option α)
    {n m : ℕ} {x y z : Option α}
    (hxy : F^[n] x = y) (hyz : F^[m] y = z) : F^[m + n] x = z := …
```

**def** `TGLExt.APassadaDosDoisADois.corrente_evals`

```lean
private def corrente_evals {c d : BuilderCfg correnteProgram} {n : ℕ}
    (h : passoCorrente^[n] (some c) = some d) :
    EvalsToInTime (step correnteProgram) c (some d) n :=
  ⟨⟨n, h⟩, le_rfl⟩
```

**theorem** `TGLExt.APassadaDosDoisADois.replicate_mais_um_corrente` (proof elided · prova elidida)

```lean
private theorem replicate_mais_um_corrente {α : Type} (n : ℕ) (a : α) (rest : List α) :
    List.replicate n a ++ a :: rest = List.replicate (n + 1) a ++ rest := …
```

**def** `TGLExt.APassadaDosDoisADois.inicioCorrente`

```lean
  private def inicioCorrente (base pos : ℕ) (entrada saida : List Simbolo) : List Simbolo :=
    match entrada with
    | [] => saida
    | .litT :: rest => atualCorrente base pos true 0 rest saida
    | .litF :: rest => atualCorrente base pos false 0 rest saida
    | .fimF :: _ => Simbolo.sep :: Simbolo.fimF :: saida
    | _ :: rest => inicioCorrente base pos rest saida
```

**def** `TGLExt.APassadaDosDoisADois.atualCorrente`

```lean
  private def atualCorrente (base pos : ℕ) (b : Bool) (i : ℕ)
      (entrada saida : List Simbolo) : List Simbolo :=
    match entrada with
    | [] => finalCorrente base pos i b none [] saida
    | .tick :: rest => atualCorrente base pos b (i + 1) rest saida
    | .litT :: rest => seguinteCorrente base pos b i true 0 rest saida
    | .litF :: rest => seguinteCorrente base pos b i false 0 rest saida
    | s :: rest => finalCorrente base pos i b (some s) rest saida
```

**def** `TGLExt.APassadaDosDoisADois.seguinteCorrente`

```lean
  private def seguinteCorrente (base pos : ℕ) (b : Bool) (i : ℕ) (c : Bool) (j : ℕ)
      (entrada saida : List Simbolo) : List Simbolo :=
    match entrada with
    | [] =>
        (codificaPrincipalCorrente base (pos + 1) j c).reverse ++
          (codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida
    | .tick :: rest => seguinteCorrente base pos b i c (j + 1) rest saida
    | s :: rest => duploCorrente base pos i j b c (some s) rest saida
```

**def** `TGLExt.APassadaDosDoisADois.finalCorrente`

```lean
  private def finalCorrente (base pos i : ℕ) (b : Bool) (proximo : Option Simbolo)
      (rest saida : List Simbolo) : List Simbolo :=
    let saida' := (codificaPrincipalCorrente base pos i b).reverse ++ saida
    match proximo with
    | none => saida'
    | some .fimF => Simbolo.sep :: Simbolo.fimF :: saida'
    | some _ => inicioCorrente base (pos + 1) rest saida'
```

**def** `TGLExt.APassadaDosDoisADois.duploCorrente`

```lean
  private def duploCorrente (base pos i j : ℕ) (b c : Bool) (proximo : Option Simbolo)
      (rest saida : List Simbolo) : List Simbolo :=
    let saida' := (codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida
    match proximo with
    | some .litT => seguinteCorrente base (pos + 1) c j true 0 rest saida'
    | some .litF => seguinteCorrente base (pos + 1) c j false 0 rest saida'
    | _ => finalCorrente base (pos + 1) j c proximo rest saida'
```

**def** `baseCorrente`

> A carga da base consome somente o prefixo unário e passa ao controle da fórmula.

```lean
private def baseCorrente (base : ℕ) (entrada saida : List Simbolo) : List Simbolo :=
  match entrada with
  | [] => saida
  | .tick :: rest => baseCorrente (base + 1) rest saida
  | .litT :: rest => atualCorrente base 0 true 0 rest saida
  | .litF :: rest => atualCorrente base 0 false 0 rest saida
  | .fimF :: _ => Simbolo.sep :: Simbolo.fimF :: saida
  | _ :: rest => inicioCorrente base 0 rest saida
```

**def** `correnteNaEntrada`

> A palavra reversa produzida pela máquina sobre qualquer entrada.

```lean
private def correnteNaEntrada (entrada : List Simbolo) : List Simbolo :=
  baseCorrente 0 entrada []
```

**theorem** `fita_cons_corrente` (proof elided · prova elidida)

> A fita de uma fórmula não vazia separa a primeira cláusula.

```lean
private theorem fita_cons_corrente (C : List (ℕ × Bool)) (f : FormulaCrua) :
    codificaSoFormula (C :: f) = codificaClausula C ++ codificaSoFormula f := …
```

**theorem** `codificaClausula_cons_corrente` (proof elided · prova elidida)

> A codificação de uma cláusula não vazia separa o primeiro lado.

```lean
private theorem codificaClausula_cons_corrente (p : ℕ × Bool) (C : List (ℕ × Bool)) :
    codificaClausula (p :: C) = codificaLiteral p ++ codificaClausula C := …
```

**theorem** `atualCorrente_replicate` (proof elided · prova elidida)

> A leitura de ticks acumula exatamente o índice do lado atual.

```lean
private theorem atualCorrente_replicate (base pos i n : ℕ) (b : Bool)
    (rest saida : List Simbolo) :
    atualCorrente base pos b i (List.replicate n Simbolo.tick ++ rest) saida =
      atualCorrente base pos b (i + n) rest saida := …
```

**theorem** `seguinteCorrente_replicate` (proof elided · prova elidida)

> A leitura de ticks acumula exatamente o índice do segundo lado.

```lean
private theorem seguinteCorrente_replicate (base pos i j n : ℕ) (b c : Bool)
    (rest saida : List Simbolo) :
    seguinteCorrente base pos b i c j (List.replicate n Simbolo.tick ++ rest) saida =
      seguinteCorrente base pos b i c (j + n) rest saida := …
```

**theorem** `seguinteCorrente_lados` (proof elided · prova elidida)

> Dois lados já lidos e os lados restantes produzem a corrente da cláusula inteira.

```lean
private theorem seguinteCorrente_lados (base pos i j : ℕ) (b c : Bool)
    (lados : List (ℕ × Bool)) (rest saida : List Simbolo) :
    seguinteCorrente base pos b i c j
        (lados.flatMap codificaLiteral ++ Simbolo.fimC :: rest) saida =
      (inicioCorrente base (pos + ((i, b) :: (j, c) :: lados).length) rest
        (((correnteDe (fun n => base + n) pos ((i, b) :: (j, c) :: lados)).flatMap
          codificaClausula).reverse ++ saida)) := …
```

**theorem** `inicioCorrente_clausula` (proof elided · prova elidida)

> Uma cláusula inteira avança a posição por seu comprimento e acrescenta sua corrente reversa.

```lean
private theorem inicioCorrente_clausula (base pos : ℕ) (C : List (ℕ × Bool))
    (rest saida : List Simbolo) :
    inicioCorrente base pos (C.flatMap codificaLiteral ++ Simbolo.fimC :: rest) saida =
      (inicioCorrente base (pos + C.length) rest
        (((correnteDe (fun n => base + n) pos C).flatMap codificaClausula).reverse ++ saida)) := …
```

**theorem** `inicioCorrente_formula` (proof elided · prova elidida)

> A leitura da fita produz o reverso das correntes globais e dos marcadores finais.

```lean
private theorem inicioCorrente_formula (base pos : ℕ) (f : FormulaCrua) (saida : List Simbolo) :
    inicioCorrente base pos (codificaSoFormula f) saida =
      (((correntesDe (fun n => base + n) pos f).flatMap codificaClausula ++
        [Simbolo.fimF, Simbolo.sep]).reverse ++ saida) := …
```

**theorem** `baseCorrente_replicate_formula` (proof elided · prova elidida)

> A base unária termina na posição inicial da fórmula, sem consumir seus símbolos duas vezes.

```lean
private theorem baseCorrente_replicate_formula (n base : ℕ) (f : FormulaCrua)
    (saida : List Simbolo) :
    baseCorrente base (List.replicate n Simbolo.tick ++ codificaSoFormula f) saida =
      inicioCorrente (base + n) 0 (codificaSoFormula f) saida := …
```

**theorem** `correnteNaEntrada_canonica` (proof elided · prova elidida)

> A preparação seguida da corrente produz exatamente a fita reversa de `comPares`.

```lean
private theorem correnteNaEntrada_canonica (f : FormulaCrua) :
    correnteNaEntrada (entradaBase f) = (codificaSoFormula (comPares f)).reverse := …
```

**theorem** `principal_ticks_eval` (proof elided · prova elidida)

> O contador original vira ticks na saída e fica vazio.

```lean
private theorem principal_ticks_eval (b : Bool) (modo : Option Bool) (proximo : Option Simbolo)
    (i : ℕ) (rest saida : List Simbolo) (c2 c3 : List Unit)
    (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[2 * i + 1]
      (some (correnteCfg (.ticksPrincipal b modo proximo) rest saida []
        (List.replicate i ()) c2 c3 buffer teste)) =
      some (correnteCfg (.litNovoPrincipal b modo proximo) rest
        (List.replicate i Simbolo.tick ++ saida) [] [] c2 c3 buffer false) := …
```

**theorem** `novo_emite_eval` (proof elided · prova elidida)

> A emissão do índice novo o transfere temporariamente para `work₁`.

```lean
private theorem novo_emite_eval (destino : DestinoNovoCorrente) (u : ℕ)
    (rest saida trabalho : List Simbolo) (c1 c2 : List Unit)
    (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[3 * u + 1]
      (some (correnteCfg (.emiteNovo destino) rest saida trabalho c1 c2
        (List.replicate u ()) buffer teste)) =
      some (correnteCfg (.restauraNovo destino) rest
        (List.replicate u Simbolo.tick ++ saida) (List.replicate u Simbolo.tick ++ trabalho)
        c1 c2 [] buffer false) := …
```

**theorem** `novo_restaura_eval` (proof elided · prova elidida)

> A restauração devolve todas as unidades ao terceiro contador e limpa o buffer.

```lean
private theorem novo_restaura_eval (destino : DestinoNovoCorrente) (u : ℕ)
    (rest saida : List Simbolo) (c1 c2 base3 : List Unit) (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[2 * u + 1]
      (some (correnteCfg (.restauraNovo destino) rest saida
        (List.replicate u Simbolo.tick) c1 c2 base3 buffer teste)) =
      some (correnteCfg (depoisNovoCorrente destino) rest saida [] c1 c2
        (List.replicate u () ++ base3) none teste) := …
```

**theorem** `novo_copia_eval` (proof elided · prova elidida)

> Copiar e emitir o índice novo preserva seu valor e deixa o trabalho vazio.

```lean
private theorem novo_copia_eval (destino : DestinoNovoCorrente) (u : ℕ)
    (rest saida : List Simbolo) (c1 c2 : List Unit) (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[5 * u + 2]
      (some (correnteCfg (.emiteNovo destino) rest saida [] c1 c2
        (List.replicate u ()) buffer teste)) =
      some (correnteCfg (depoisNovoCorrente destino) rest
        (List.replicate u Simbolo.tick ++ saida) [] c1 c2 (List.replicate u ()) none false) := …
```

**theorem** `q_ticks_eval` (proof elided · prova elidida)

> O segundo lado é emitido e transferido ao primeiro contador.

```lean
private theorem q_ticks_eval (c : Bool) (proximo : Option Simbolo) (j : ℕ)
    (rest saida : List Simbolo) (base1 c3 : List Unit) (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[3 * j + 1]
      (some (correnteCfg (.ticksQ c proximo) rest saida [] base1
        (List.replicate j ()) c3 buffer teste)) =
      some (correnteCfg (.fimCQ c proximo) rest
        (List.replicate j Simbolo.tick ++ saida) [] (List.replicate j () ++ base1) []
        c3 buffer false) := …
```

**def** `principalFinal_bloco`

> A cláusula principal final é emitida e a posição global avança uma unidade.

```lean
private def principalFinal_bloco (base pos i : ℕ) (b : Bool) (proximo : Option Simbolo)
    (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
    EvalsToInTime (step correnteProgram)
      (correnteCfg (.principal b none proximo) rest saida []
        (List.replicate i ()) [] (List.replicate (base + pos) ()) buffer teste)
      (some (correnteCfg (.despachaFinal proximo) rest
        ((codificaPrincipalCorrente base pos i b).reverse ++ saida) [] [] []
        (List.replicate (base + pos + 1) ()) none false))
      (5 * (base + pos) + 2 * i + 7) := …
```

**theorem** `tick_replicate_cons_corrente` (proof elided · prova elidida)

> Um tick comuta com um bloco unário, preservando a continuação.

```lean
private theorem tick_replicate_cons_corrente (n : ℕ) (rest : List Simbolo) :
    Simbolo.tick :: (List.replicate n Simbolo.tick ++ rest) =
      List.replicate n Simbolo.tick ++ Simbolo.tick :: rest := …
```

**def** `principalDuplo_bloco`

> As três cláusulas de um lado não final são emitidas sem perder o lado seguinte.

```lean
private def principalDuplo_bloco (base pos i j : ℕ) (b c : Bool) (proximo : Option Simbolo)
    (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
    EvalsToInTime (step correnteProgram)
      (correnteCfg (.principal b (some c) proximo) rest saida []
        (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ()) buffer teste)
      (some (correnteCfg (.depoisDuplo c proximo) rest
        ((codificaDuploCorrente base pos (i, b) (j, c)).reverse ++ saida) []
        (List.replicate j ()) [] (List.replicate (base + pos + 1) ()) none false))
      (20 * (base + pos) + 2 * i + 3 * j + 27) := …
```

**theorem** `limpa_corrente_eval` (proof elided · prova elidida)

> A limpeza esvazia o terceiro contador e devolve o teste a falso.

```lean
private theorem limpa_corrente_eval (u : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    passoCorrente^[u + 1]
      (some (correnteCfg .limpa rest saida [] [] [] (List.replicate u ()) buffer teste)) =
      some (correnteCfg .drena rest saida [] [] [] [] buffer false) := …
```

**theorem** `drena_corrente_eval` (proof elided · prova elidida)

> A drenagem consome toda a entrada e limpa o primeiro buffer.

```lean
private theorem drena_corrente_eval (rest saida : List Simbolo) (buffer : Option Simbolo) :
    passoCorrente^[rest.length + 1]
      (some (correnteCfg .drena rest saida [] [] [] [] buffer false)) =
      some (correnteCfg .fim [] saida [] [] [] [] none false) := …
```

**def** `terminaCorrente_run`

> A limpeza, a drenagem e o `halt` produzem uma configuração final legítima.

```lean
private def terminaCorrente_run (u : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    EvalsTo (step correnteProgram)
      (correnteCfg .limpa rest saida [] [] [] (List.replicate u ()) buffer teste)
      (some (haltCfg correnteProgram saida)) := by
  have hL := limpa_corrente_eval u rest saida buffer teste
  have hD := drena_corrente_eval rest saida buffer
  have hF : passoCorrente^[1]
      (some (correnteCfg .fim [] saida [] [] [] [] none false)) =
      some (haltCfg correnteProgram saida) := by
    simp [correnteCfg, correnteProgram, initialCfg, haltCfg, step, stepOp, flip]
  have h := corrente_compor passoCorrente (corrente_compor passoCorrente hL hD) hF
  exact ⟨_, h⟩
```

**def** `finalFCorrente_run`

> Os dois marcadores finais são seguidos da limpeza e da parada.

```lean
private def finalFCorrente_run (u : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    EvalsTo (step correnteProgram)
      (correnteCfg .finalF rest saida [] [] [] (List.replicate u ()) buffer teste)
      (some (haltCfg correnteProgram (Simbolo.sep :: Simbolo.fimF :: saida))) := by
  have h2 : passoCorrente^[2]
      (some (correnteCfg .finalF rest saida [] [] [] (List.replicate u ()) buffer teste)) =
      some (correnteCfg .limpa rest (Simbolo.sep :: Simbolo.fimF :: saida) [] [] []
        (List.replicate u ()) buffer teste) := by rfl
  have h := EvalsTo.trans (step correnteProgram) _ _ _
    ⟨2, h2⟩ (terminaCorrente_run u rest (Simbolo.sep :: Simbolo.fimF :: saida) buffer teste)
  exact ⟨h.steps, h.evals_in_steps⟩
```

**def** `inicioCorrente_run`

```lean
  private def inicioCorrente_run (base pos : ℕ) (entrada saida : List Simbolo)
      (buffer : Option Simbolo) (teste : Bool) :
      EvalsTo (step correnteProgram)
        (correnteCfg .inicio entrada saida [] [] [] (List.replicate (base + pos) ()) buffer teste)
        (some (haltCfg correnteProgram (inicioCorrente base pos entrada saida))) := …
```

**def** `atualCorrente_run`

```lean
  private def atualCorrente_run (base pos : ℕ) (b : Bool) (i : ℕ)
      (entrada saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
      EvalsTo (step correnteProgram)
        (correnteCfg (.atual b) entrada saida [] (List.replicate i ()) []
          (List.replicate (base + pos) ()) buffer teste)
        (some (haltCfg correnteProgram (atualCorrente base pos b i entrada saida))) := …
```

**def** `seguinteCorrente_run`

```lean
  private def seguinteCorrente_run (base pos : ℕ) (b : Bool) (i : ℕ) (c : Bool) (j : ℕ)
      (entrada saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
      EvalsTo (step correnteProgram)
        (correnteCfg (.seguinte b c) entrada saida [] (List.replicate i ()) (List.replicate j ())
          (List.replicate (base + pos) ()) buffer teste)
        (some (haltCfg correnteProgram (seguinteCorrente base pos b i c j entrada saida))) := …
```

**def** `finalCorrente_run`

```lean
  private def finalCorrente_run (base pos i : ℕ) (b : Bool) (proximo : Option Simbolo)
      (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
      EvalsTo (step correnteProgram)
        (correnteCfg (.principal b none proximo) rest saida [] (List.replicate i ()) []
          (List.replicate (base + pos) ()) buffer teste)
        (some (haltCfg correnteProgram (finalCorrente base pos i b proximo rest saida))) := …
```

**def** `duploCorrente_run`

```lean
  private def duploCorrente_run (base pos i j : ℕ) (b c : Bool) (proximo : Option Simbolo)
      (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool) :
      EvalsTo (step correnteProgram)
        (correnteCfg (.principal b (some c) proximo) rest saida []
          (List.replicate i ()) (List.replicate j ()) (List.replicate (base + pos) ()) buffer teste)
        (some (haltCfg correnteProgram (duploCorrente base pos i j b c proximo rest saida))) := …
```

**def** `baseCorrente_run`

> A carga da base executa a semântica total e termina com recursos limpos.

```lean
private def baseCorrente_run (base : ℕ) (entrada saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    EvalsTo (step correnteProgram)
      (correnteCfg .cargaBase entrada saida [] [] [] (List.replicate base ()) buffer teste)
      (some (haltCfg correnteProgram (baseCorrente base entrada saida))) := …
```

**def** `correnteNaEntrada_execucao`

> A execução completa desde `initialCfg`, antes do empacotamento temporal.

```lean
private def correnteNaEntrada_execucao (entrada : List Simbolo) :
    EvalsTo (step correnteProgram) (initialCfg correnteProgram entrada)
      (some (haltCfg correnteProgram (correnteNaEntrada entrada))) := by
  have h := baseCorrente_run 0 entrada [] none false
  exact ⟨h.steps, by
    simpa [correnteNaEntrada, correnteCfg, correnteProgram, initialCfg] using h.evals_in_steps⟩
```

**theorem** `terminaCorrente_steps` (proof elided · prova elidida)

> Passos exatos da limpeza, drenagem e parada.

```lean
private theorem terminaCorrente_steps (u : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    (terminaCorrente_run u rest saida buffer teste).steps = u + rest.length + 3 := …
```

**theorem** `finalFCorrente_steps` (proof elided · prova elidida)

> Passos exatos da emissão dos marcadores finais seguida da parada.

```lean
private theorem finalFCorrente_steps (u : ℕ) (rest saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) :
    (finalFCorrente_run u rest saida buffer teste).steps = u + rest.length + 5 := …
```

**def** `orcamentoCorrente`

> Envelope quadrático comum às execuções com orçamento `L`.

```lean
private def orcamentoCorrente (L n : ℕ) : ℕ := 1000 * (L + 1) * (n + 1) + 1000
```

**theorem** `orcamentoCorrente_succ` (proof elided · prova elidida)

> O envelope aumenta por uma parcela fixa quando a entrada tem um símbolo a mais.

```lean
private theorem orcamentoCorrente_succ (L n : ℕ) :
    orcamentoCorrente L (n + 1) = orcamentoCorrente L n + 1000 * (L + 1) := …
```

**theorem** `toEvalsTo_steps` (proof elided · prova elidida)

> A projeção temporal não altera o número de passos.

```lean
private theorem toEvalsTo_steps {σ : Type} {f : σ → Option σ} {a : σ} {b : Option σ} {m : ℕ}
    (h : EvalsToInTime f a b m) : h.toEvalsTo.steps = h.steps := …
```

**def** `custoProximo`

> Um lookahead presente já consumiu um símbolo; o vazio não consumiu nenhum.

```lean
private def custoProximo : Option Simbolo → ℕ
  | none => 0
  | some _ => 1
```

**theorem** `inicioCorrente_steps_le` (proof elided · prova elidida)

```lean
  private theorem inicioCorrente_steps_le (L base pos : ℕ) (entrada saida : List Simbolo)
      (buffer : Option Simbolo) (teste : Bool)
      (hL : base + pos + entrada.length ≤ L) :
      (inicioCorrente_run base pos entrada saida buffer teste).steps ≤
        orcamentoCorrente L entrada.length := …
```

**theorem** `atualCorrente_steps_le` (proof elided · prova elidida)

```lean
  private theorem atualCorrente_steps_le (L base pos : ℕ) (b : Bool) (i : ℕ)
      (entrada saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool)
      (hL : base + pos + i + entrada.length ≤ L) :
      (atualCorrente_run base pos b i entrada saida buffer teste).steps ≤
        orcamentoCorrente L entrada.length + 100 * (L + 1) := …
```

**theorem** `seguinteCorrente_steps_le` (proof elided · prova elidida)

```lean
  private theorem seguinteCorrente_steps_le (L base pos : ℕ) (b : Bool) (i : ℕ) (c : Bool) (j : ℕ)
      (entrada saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool)
      (hL : base + pos + i + j + entrada.length + 1 ≤ L) :
      (seguinteCorrente_run base pos b i c j entrada saida buffer teste).steps ≤
        orcamentoCorrente L entrada.length + 100 * (L + 1) := …
```

**theorem** `finalCorrente_steps_le` (proof elided · prova elidida)

```lean
  private theorem finalCorrente_steps_le (L base pos i : ℕ) (b : Bool) (proximo : Option Simbolo)
      (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool)
      (hL : base + pos + i + rest.length + custoProximo proximo ≤ L) :
      (finalCorrente_run base pos i b proximo rest saida buffer teste).steps ≤
        orcamentoCorrente L rest.length + 50 * (L + 1) := …
```

**theorem** `duploCorrente_steps_le` (proof elided · prova elidida)

```lean
  private theorem duploCorrente_steps_le (L base pos i j : ℕ) (b c : Bool)
      (proximo : Option Simbolo) (rest saida : List Simbolo) (buffer : Option Simbolo) (teste : Bool)
      (hL : base + pos + i + j + rest.length + 1 + custoProximo proximo ≤ L) :
      (duploCorrente_run base pos i j b c proximo rest saida buffer teste).steps ≤
        orcamentoCorrente L rest.length + 200 * (L + 1) := …
```

**theorem** `baseCorrente_steps_le` (proof elided · prova elidida)

> A carga da base também respeita o envelope quadrático.

```lean
private theorem baseCorrente_steps_le (L base : ℕ) (entrada saida : List Simbolo)
    (buffer : Option Simbolo) (teste : Bool) (hL : base + entrada.length ≤ L) :
    (baseCorrente_run base entrada saida buffer teste).steps ≤ orcamentoCorrente L entrada.length := …
```

**theorem** `correnteNaEntrada_steps_le` (proof elided · prova elidida)

> A execução total tem cota quadrática no comprimento da entrada.

```lean
private theorem correnteNaEntrada_steps_le (entrada : List Simbolo) :
    (correnteNaEntrada_execucao entrada).steps ≤ orcamentoCorrente entrada.length entrada.length := …
```

**def** `correnteReversa_computaEmTempoPolinomial`

> A corrente, ainda com a saída reversa, tem TM2 de tempo quadrático.

```lean
noncomputable def correnteReversa_computaEmTempoPolinomial :
    TM2ComputableInPolyTime id id correnteNaEntrada := …
```

**def** `comPares_computaEmTempoPolinomial`

> A forma global tem TM2 polinomial: prepara a base, emite a corrente e reverte a saída.

```lean
noncomputable def comPares_computaEmTempoPolinomial :
    TM2ComputableInPolyTime codificaSoFormula codificaSoFormula comPares := by
  let C0 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch
    entradaBase_computaEmTempoPolinomial correnteReversa_computaEmTempoPolinomial
  let C1 := Classical.choice C0
  let C2 := Turing.TM2Comp.TM2ComputableInPolyTime.comp_scratch C1
    (reverse_computableInPolyTime (Γ := Simbolo))
  let C := Classical.choice C2
  exact trocaSaida C (fun f => by
    simp [Function.comp_def, correnteNaEntrada_canonica])
```

**theorem** `a_passada_dos_dois_a_dois` (proof elided · prova elidida)

> A passada dos lados dois a dois existe com máquina polinomial e sentido exato.

```lean
theorem a_passada_dos_dois_a_dois : PassadaDosDoisADois := …
```

### `TGLExt.APositividadeDoLindblad` · v421 · 24 declarations · [raw](https://raw.githubusercontent.com/rotolimiguel-iald/the_boundary/main/Um%20%28absoluto%29%20%E2%80%94%20Grande%20Atrator/Lean/tgl_kernel/TGLExt/APositividadeDoLindblad.lean)

> # O semigrupo de Lindblad é positivo: `H` autoadjunto, saltos quaisquer
>
> A positividade da equação mestra em geral: o estado segue estado. Com `G = −iH − ½ ∑ LᴴL` o
> gerador é `ρ ↦ Gρ + ρGᴴ + ∑ LρLᴴ`. Somado a `μ⁻¹·GρGᴴ + μ·ρ` ele é a soma de congruências, logo
> um mapa positivo; a exponencial de um mapa positivo é positiva; o deslocamento por `μ` sai como
> um número positivo; e `μ → ∞` devolve o gerador. A equação mestra e a imagem de Heisenberg vêm de
> `TGLExt.ABaseDaConvergencia` e `TGLExt.ANormaPesadaDoEstadoFiel`.
>
> * ★★★ `a_exponencial_da_forma_e_positiva`: `exp(t·𝓜)` leva positivo em positivo em `t ≥ 0`.
> * ★★★★ `o_lindblad_e_positivo`: toda solução de `σ' = lind σ` que parte de um positivo fica positiva
>   [KNOWN: Gorini–Kossakowski–Sudarshan 1976; Lindblad 1976].
> * ★★★ `o_heisenberg_e_positivo`: a imagem dual também.
> * ★★★ `o_fiel_continua_fiel`: positivo definido em `0` ⇒ positivo definido em todo `t ≥ 0`.
>
> Dimensão finita. `AFronteira` não é tocada. Sem sorry, sem axiom.

**theorem** `TGLExt.APositividadeDoLindblad.a_serie_da_exponencial` (proof elided · prova elidida)

```lean
theorem a_serie_da_exponencial (P : E →L[ℝ] E) (t : ℝ) (x : E) :
    HasSum (fun n : ℕ => ((n.factorial : ℝ)⁻¹ * t ^ n) • (P ^ n) x)
      (NormedSpace.exp (t • P) x) := …
```

**theorem** `TGLExt.APositividadeDoLindblad.a_exponencial_deslocada` (proof elided · prova elidida)

```lean
theorem a_exponencial_deslocada (A : E →L[ℝ] E) (t μ : ℝ) (x : E) :
    NormedSpace.exp (t • A) x
      = Real.exp (-(t * μ)) • (NormedSpace.exp (t • (A + μ • ContinuousLinearMap.id ℝ E)) x) := …
```

**theorem** `TGLExt.APositividadeDoLindblad.a_exponencial_no_limite` (proof elided · prova elidida)

```lean
theorem a_exponencial_no_limite (A C : E →L[ℝ] E) (t : ℝ) (x : E) :
    Tendsto (fun μ : ℝ => NormedSpace.exp (t • (A + μ⁻¹ • C)) x) atTop
      (𝓝 (NormedSpace.exp (t • A) x)) := …
```

**theorem** `TGLExt.APositividadeDoLindblad.a_exponencial_resolve` (proof elided · prova elidida)

```lean
theorem a_exponencial_resolve (A : E →L[ℝ] E) (x : E) :
    NormedSpace.exp ((0 : ℝ) • A) x = x ∧
      ∀ s : ℝ, HasDerivAt (fun r : ℝ => NormedSpace.exp (r • A) x)
        (A (NormedSpace.exp (s • A) x)) s := …
```

**theorem** `TGLExt.APositividadeDoLindblad.o_positivo_e_fechado` (proof elided · prova elidida)

```lean
theorem o_positivo_e_fechado {α : Type*} {l : Filter α} [l.NeBot] (x : α → Matrix ι ι ℂ)
    (Z : Matrix ι ι ℂ) (hx : ∀ᶠ a in l, (x a).PosSemidef) (h : Tendsto x l (𝓝 Z)) :
    Z.PosSemidef := …
```

**def** `TGLExt.APositividadeDoLindblad.Positivo`

> Um mapa das matrizes que leva positivo em positivo.

```lean
def Positivo (P : (ι → ι → ℂ) →L[ℝ] (ι → ι → ℂ)) : Prop :=
  ∀ ρ : Matrix ι ι ℂ, ρ.PosSemidef → Matrix.PosSemidef (P ρ : Matrix ι ι ℂ)
```

**theorem** `TGLExt.APositividadeDoLindblad.potencia_positiva` (proof elided · prova elidida)

```lean
theorem potencia_positiva {P : (ι → ι → ℂ) →L[ℝ] (ι → ι → ℂ)} (hP : Positivo P) (n : ℕ) :
    Positivo (P ^ n) := …
```

**theorem** `TGLExt.APositividadeDoLindblad.a_exponencial_de_um_positivo` (proof elided · prova elidida)

> ★ A exponencial de um mapa positivo é positiva.

```lean
theorem a_exponencial_de_um_positivo {P : (ι → ι → ℂ) →L[ℝ] (ι → ι → ℂ)} (hP : Positivo P)
    (t : ℝ) (ht : 0 ≤ t) : Positivo (NormedSpace.exp (t • P)) := …
```

**def** `TGLExt.APositividadeDoLindblad.forma`

> `ρ ↦ G ρ + ρ Gᴴ + ∑ₖ A k ρ (A k)ᴴ`.

```lean
noncomputable def forma (G : Matrix ι ι ℂ) (A : Fin m → Matrix ι ι ℂ) :
    Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun ρ := G * ρ + ρ * Gᴴ + ∑ k, A k * ρ * (A k)ᴴ
  map_add' ρ σ := by
    simp only [Matrix.mul_add, Matrix.add_mul, Finset.sum_add_distrib]
    abel
  map_smul' c ρ := by
    simp only [Matrix.mul_smul, Matrix.smul_mul, RingHom.id_apply, ← Finset.smul_sum, smul_add]
```

**theorem** `TGLExt.APositividadeDoLindblad.forma_apply` (proof elided · prova elidida)

```lean
theorem forma_apply (G : Matrix ι ι ℂ) (A : Fin m → Matrix ι ι ℂ) (ρ : Matrix ι ι ℂ) :
    forma G A ρ = G * ρ + ρ * Gᴴ + ∑ k, A k * ρ * (A k)ᴴ := …
```

**def** `TGLExt.APositividadeDoLindblad.cerco`

> `ρ ↦ G ρ Gᴴ`.

```lean
noncomputable def cerco (G : Matrix ι ι ℂ) : Matrix ι ι ℂ →ₗ[ℂ] Matrix ι ι ℂ where
  toFun ρ := G * ρ * Gᴴ
  map_add' ρ σ := by simp only [Matrix.mul_add, Matrix.add_mul]
  map_smul' c ρ := by simp only [Matrix.mul_smul, Matrix.smul_mul, RingHom.id_apply]
```

**theorem** `TGLExt.APositividadeDoLindblad.cerco_apply` (proof elided · prova elidida)

```lean
theorem cerco_apply (G ρ : Matrix ι ι ℂ) : cerco G ρ = G * ρ * Gᴴ := …
```

**theorem** `TGLExt.APositividadeDoLindblad.o_gerador_mais_o_passo_e_positivo` (proof elided · prova elidida)

> ★ A conta do passo: `𝓜 + μ⁻¹·GρGᴴ + μ·ρ = μ⁻¹·(G+μ)ρ(G+μ)ᴴ + ∑ AρAᴴ`, que é positivo.

```lean
theorem o_gerador_mais_o_passo_e_positivo (G : Matrix ι ι ℂ) (A : Fin m → Matrix ι ι ℂ)
    (μ : ℝ) (hμ : 0 < μ) :
    Positivo (continuoDe (forma G A) + μ⁻¹ • continuoDe (cerco G)
      + μ • ContinuousLinearMap.id ℝ (ι → ι → ℂ)) := …
```

**theorem** `TGLExt.APositividadeDoLindblad.a_exponencial_da_forma_e_positiva` (proof elided · prova elidida)

> ★★★ `exp(t·𝓜)` leva positivo em positivo, para todo `G` e todos os `A k`, em `t ≥ 0`.

```lean
theorem a_exponencial_da_forma_e_positiva (G : Matrix ι ι ℂ) (A : Fin m → Matrix ι ι ℂ)
    (t : ℝ) (ht : 0 ≤ t) : Positivo (NormedSpace.exp (t • continuoDe (forma G A))) := …
```

**theorem** `TGLExt.APositividadeDoLindblad.a_solucao_da_forma_e_positiva` (proof elided · prova elidida)

> ★★★ Toda solução de `x' = 𝓜 x` em `[0, ∞)` que parte de um positivo fica positiva.

```lean
theorem a_solucao_da_forma_e_positiva (G : Matrix ι ι ℂ) (A : Fin m → Matrix ι ι ℂ)
    (x : ℝ → Matrix ι ι ℂ)
    (hx : ∀ s, 0 ≤ s → ∀ p q, HasDerivAt (fun r => x r p q) (forma G A (x s) p q) s)
    (h0 : (x 0).PosSemidef) (t : ℝ) (ht : 0 ≤ t) : (x t).PosSemidef := …
```

**def** `TGLExt.APositividadeDoLindblad.deriva`

> `G = −iH − ½ ∑ LᴴL`.

```lean
noncomputable def deriva (H : Matrix ι ι ℂ) (L : Fin m → Matrix ι ι ℂ) : Matrix ι ι ℂ :=
  (-Complex.I) • H - (1 / 2 : ℂ) • ∑ k, (L k)ᴴ * L k
```

**theorem** `TGLExt.APositividadeDoLindblad.deriva_adj` (proof elided · prova elidida)

```lean
theorem deriva_adj (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ) :
    (deriva H L)ᴴ = Complex.I • H - (1 / 2 : ℂ) • ∑ k, (L k)ᴴ * L k := …
```

**theorem** `TGLExt.APositividadeDoLindblad.o_lindblad_tem_a_forma` (proof elided · prova elidida)

```lean
theorem o_lindblad_tem_a_forma (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ) :
    lindL H L = forma (deriva H L) L := …
```

**theorem** `TGLExt.APositividadeDoLindblad.o_dual_tem_a_forma` (proof elided · prova elidida)

```lean
theorem o_dual_tem_a_forma (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ) :
    lindDualL H L = forma (deriva H L)ᴴ (fun k => (L k)ᴴ) := …
```

**theorem** `TGLExt.APositividadeDoLindblad.o_lindblad_e_positivo` (proof elided · prova elidida)

> ★★★★ O LINDBLAD É POSITIVO [KNOWN: Gorini–Kossakowski–Sudarshan 1976; Lindblad 1976]: com `H`
>     autoadjunto e saltos quaisquer, toda solução de `σ' = lind H L σ` que parte de um positivo é
>     positiva em todo `t ≥ 0`.

```lean
theorem o_lindblad_e_positivo (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (h0 : (σ 0).PosSemidef) (t : ℝ) (ht : 0 ≤ t) :
    (σ t).PosSemidef := …
```

**theorem** `TGLExt.APositividadeDoLindblad.o_heisenberg_e_positivo` (proof elided · prova elidida)

> ★★★ A imagem de Heisenberg também é positiva.

```lean
theorem o_heisenberg_e_positivo (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (X : ℝ → Matrix ι ι ℂ) (hX : SolucaoDual H L X) (h0 : (X 0).PosSemidef) (t : ℝ)
    (ht : 0 ≤ t) : (X t).PosSemidef := …
```

**theorem** `TGLExt.APositividadeDoLindblad.traco_contra_o_vetor` (proof elided · prova elidida)

> O traço de `σ` contra a projeção `v vᴴ` é a forma quadrática.

```lean
theorem traco_contra_o_vetor (σ : Matrix ι ι ℂ) (v : ι → ℂ) :
    trace (σ * vecMulVec v (star v)) = star v ⬝ᵥ (σ *ᵥ v) := …
```

**theorem** `TGLExt.APositividadeDoLindblad.todo_positivo_e_um_quadrado` (proof elided · prova elidida)

> Todo positivo é um quadrado `CᴴC`.

```lean
theorem todo_positivo_e_um_quadrado {X : Matrix ι ι ℂ} (hX : X.PosSemidef) :
    ∃ C : Matrix ι ι ℂ, X = Cᴴ * C := …
```

**theorem** `TGLExt.APositividadeDoLindblad.o_fiel_continua_fiel` (proof elided · prova elidida)

> ★★★ O FIEL CONTINUA FIEL: se `σ(0)` é positivo definido, `σ(t)` é positivo definido em todo
>     `t ≥ 0`.

```lean
theorem o_fiel_continua_fiel (H : Matrix ι ι ℂ) (hH : Hᴴ = H) (L : Fin m → Matrix ι ι ℂ)
    (σ : ℝ → Matrix ι ι ℂ) (hσ : Solucao H L σ) (h0 : (σ 0).PosDef) (t : ℝ) (ht : 0 ≤ t) :
    (σ t).PosDef := …
```

